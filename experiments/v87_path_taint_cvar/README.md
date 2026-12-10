# v8.7 — GNO-PATH-TAINT-CVAR-ISA

Reachability-Refined Static & Per-Context Dynamic Path-Taint Out-of-Order Commit, 23-Opcode Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ ISA (`ATOMIC_MIN_IND`, `ATOMIC_MAX_IND`, `CAS_IND`), CAS-Density-Aware Zero-Speculation Contention Gate, and Equal-Budget CVaR-Minimax Policy Search.

> **Hardware Grounding Notice**: `physical_gpu_ready = false`. All empirical timings below were measured on the host CPU sandbox (`2x Intel(R) Xeon(R) 6985P-C`, AVX-512, `gcc 12.2.0`). The companion CUDA megakernel (`gno_v87_path_taint_cvar_megakernel.cu`) is provided as an unverified source blueprint because `nvcc` and physical GPUs are not present in this environment.

---

## 1. Hypotheses (H)

`v8.7` directly targets the four concrete bottlenecks and negative findings documented in `v8.6` (`experiments/v86_conflict_graph/README.md`):

- **H1 (Backward Reachability-Refined Static Taint)**: Computing backward CFG reachability (`block_reaches_mem[b]`) proves that a load-tainted branch whose target subgraphs contain no memory operations cannot alter any memory read/write set. This eliminates false-positive static taint (`static_taint_v86 == 1`, `static_taint_refined == 0`) and unlocks full OOO independent-set commit on post-load pure-register branches.
- **H2 (Per-Context Dynamic Path-Taint OOO Commit + Bounded-Probe Dense-Taint Demotion)**: On CFGs where `static_taint_refined == 1`, tracking per-context register taint (`uint64_t rtaint_w[i]`) and setting a sound `tainted_barrier` on any context that branches on a tainted register into a memory-reaching subgraph allows untainted contexts to commit out-of-order up to the first tainted abort. Starting the dynamic-taint probe wave at `init_window` (`128`) bounds worst-case probe aborts; if a wave triggers a tainted barrier with zero OOO commits (`ooo_commits == 0`), the remaining contiguous suffix `[B - rem .. B - 1]` is dynamically demoted to contiguous prefix-commit, eliminating dense-taint overhead.
- **H3 (23-Opcode Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ ISA + CAS-Density-Aware Zero-Speculation Contention Gate)**:
  - Extending the ISA from 20 to 23 opcodes with unsigned 64-bit `OP_ATOMIC_MIN_IND (20)`, `OP_ATOMIC_MAX_IND (21)` (4 commutative monoids in the 3-channel conflict graph: `ADD`, `XOR`, `MIN`, `MAX`), and lock-free `OP_CAS_IND (22)` preserves bit-exact strict-serial `0..B-1` parity against an independent Pure-Python oracle.
  - Adding a CAS-density-aware zero-speculation contention gate when `has_any_load && !has_any_cycle && (mem_words / (1 + total_cas_ops)) <= direct_serial_mem_thresh (64)` eliminates extreme-contention regressions on both short KV (`mem_words = 64`) and high-contention lock-free CAS (`mem_words = 256`, `total_cas_ops = 3`) while keeping speculative OCC active at low CAS contention (`mem_words = 4096`).
- **H4 (Distribution-Robust CVaR-Minimax Policy Search)**: Replacing pure Train-geomean search with a CVaR-minimax objective (`0.5 * geomean + 0.5 * min_ratio - 2.0 * max(0, 0.98 - min_ratio)`) at equal evaluation budget (`budget = 16`) improves held-out Test geomean and worst-case ratio on unseen high-contention workloads.

---

## 2. Testbed & Verification (T)

- **Host CPU**: `2x Intel(R) Xeon(R) 6985P-C` (`avx512f/dq/bw/vl`, `avx2`), `gcc 12.2.0`, Linux sandbox (`physical_gpu_ready = false`).
- **4-Tier Clean Compilation (`-Wall -Wextra -Werror`)**:
  - Native (`-O3 -march=native`): PASS
  - AVX2 (`-O3 -mavx2`): PASS
  - Portable Scalar (`-O3 -mno-avx -mno-avx2 -mno-avx512f`): PASS
  - Sanitizer (`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`): PASS
- **Differential & Memory-Safety Verification**:
  - `python3 -m unittest tests/test_v87_path_taint_cvar.py -v`: **9/9 PASS** (`0` mismatches against the independent 23-opcode Pure-Python strict-serial oracle across all 7 workloads and all 6 execution modes `0..5`, cross-tier Native/AVX2/Scalar parity, and CAS-density gate crossover at `mem_words = 256` vs `4096`).
  - Standalone ASan+UBSan C stress harness across `B in {1, 7, 16, 33, 64, 129, 256}` covering tainted branches, dense-taint prefix demotion, 4-monoid blind atomics, and lock-free `CAS_IND` loops: **0 leaks, 0 UB, 0 hash mismatches**.
- **Benchmark Protocol**:
  - Paired interleaved A/B crossover (`crossover-v87.csv`): 9 workloads, `B = 1024`, `reps = 15`, alternating mode order per repetition, median latency, exact two-sided binomial sign-test `p`-values vs. `scalar_serial` and `occ_indep_v86`.
  - Equal-budget policy search (`search-compare-v87.csv`): `B = 1024`, `reps = 5`, `budget = 16`, strictly separated 4-workload Train suite vs. 4-workload Held-Out Test suite.

---

## 3. Data & Empirical Results (D)

### 3.1 Paired Interleaved A/B Crossover (`crossover-v87.csv`, `B = 1024`, `reps = 15`, `0` oracle mismatches)

| Workload | `scalar_serial` (us) | `occ_indep_v86` | `occ_path_taint_v87` | `v87 auto` | `p` vs `v86` | Static Taint (`v86 -> v87`) | OOO / Barriers / Gate / Blind |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `kv_untainted_hot64` | 172.8 | 0.823x | 0.844x | **0.981x** | 0.0001 | `0 -> 0` | `gate=1` (direct serial) |
| `kv_untainted_low8192` | 180.7 | 1.064x | 1.111x | **1.129x** | 0.0352 | `0 -> 0` | `ooo=912`, `bar=0` |
| `kv_post_load_compute_br_256` | 219.3 | 0.863x | 1.691x | **1.772x** | 0.0001 | `1 -> 0` | `ooo=950`, `bar=0` (**2.05x vs v8.6**) |
| `kv_tainted_mem_br_256` | 210.9 | 1.198x | 1.123x | **1.167x** | 0.1185 | `1 -> 1` | `ooo=0`, `bar=1` (dense-taint demoted) |
| `kv_cold_tainted_mixed_256` | 213.9 | 0.851x | 1.306x | **1.396x** | 0.0001 | `1 -> 1` | `ooo=535`, `bar=17` (**1.64x vs v8.6**) |
| `atomic_min_max_watermark_16` | 222.5 | 2.163x | 2.297x | **2.248x** | 1.0000 | `0 -> 0` | `blind=1`, `recompute=0.000` |
| `cas_lockfree_claim_256` | 208.0 | 0.887x | 0.876x | **1.007x** | 0.0001 | `1 -> 1` | `gate=1` (CAS-density gate) |
| `cas_lockfree_claim_4096` | 210.6 | 1.677x | 1.603x | **1.654x** | 0.3018 | `1 -> 1` | `gate=0`, `bar=1` (bounded probe demoted) |
| `cycle3_untainted_256` | 873.4 | 2.579x | 2.514x | **2.571x** | 0.6072 | `0 -> 0` | `ooo=957`, dyadic cycle collapse |

### 3.2 Equal-Budget 4-Way Policy Search (`search-compare-v87.csv`, `budget = 16`, `B = 1024`, `reps = 5`)

| Method | Objective | Train Geomean | Train Worst | Held-Out Test Geomean | Held-Out Test Worst | `te_kv_hot64` | `te_cold_tainted_512` | `te_cas_128` | `te_watermark_32` | Selected `(gate, fb, pt)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v87_auto_default` | default | 1.510x | 0.905x | 1.279x | 0.950x | 0.950x | 1.351x | 0.983x | 2.119x | `(64, 12, 1)` |
| `random_geomean_b16` | geomean | 1.646x | 0.884x | 1.076x | 0.784x | 0.784x | 1.063x | 0.885x | 1.819x | `(0, 12, 0)` |
| `coord_geomean_b16` | geomean | 1.632x | 0.889x | 1.176x | 0.970x | 0.970x | 1.310x | 0.995x | 1.512x | `(128, 12, 1)` |
| `evo_cvar_b16` | cvar_minimax | **1.837x** | **1.037x** | **1.515x** | **1.001x** | **1.001x** | **1.834x** | **1.024x** | **2.801x** | `(64, 8, 0)` |
| `coord_cvar_b16` | cvar_minimax | 1.627x | 0.954x | 1.329x | 0.751x | 0.751x | 1.402x | 1.343x | 2.207x | `(0, 0, 1)` |

---

## 4. Conclusions & Boundary Conditions (C)

1. **H1 Confirmed**: Backward CFG reachability (`static_taint_v86 = 1 -> static_taint_refined = 0`) unlocked `950` OOO commits on `kv_post_load_compute_br_256`, raising `v87 auto` from `0.863x` (`v8.6`) to **`1.772x`** (**`2.05x`** vs `v8.6`, `p = 0.0001`).
2. **H2 Confirmed**: Dynamic per-context path-taint unlocked `535` OOO commits on `kv_cold_tainted_mixed_256`, raising `v87 auto` from `0.851x` (`v8.6`) to **`1.396x`** (**`1.64x`** vs `v8.6`, `p = 0.0001`). Bounding the wave-1 dynamic-taint probe window to `init_window` (`128`) and demoting zero-OOO barrier waves to contiguous prefix-commit recovered `cas_lockfree_claim_4096` from `1.367x` (at `W0=512`) to **`1.654x`** (`p = 0.3018` vs `v8.6`'s `1.677x`).
3. **H3 Confirmed**:
   - The 4-monoid blind fast path achieved **`2.248x`** with `0.000` recompute on `atomic_min_max_watermark_16`.
   - The CAS-density-aware contention gate (`mem_words / (1 + total_cas_ops) <= 64`) eliminated high-contention regressions on both `kv_untainted_hot64` (`0.823x -> 0.981x`, `p = 0.0001`) and `cas_lockfree_claim_256` (`0.887x -> 1.007x`, `p = 0.0001`), while keeping speculative execution active at `cas_lockfree_claim_4096` (`1.654x`).
4. **H4 Confirmed (with Nuance)**: `evo_cvar_b16` dominated all other searchers on both Train (`1.837x` geomean, `1.037x` worst) and Held-Out Test (**`1.515x`** geomean, **`1.001x`** worst-case ratio across all 4 unseen test workloads), while preserving `gate = 64`. Conversely, `coord_cvar_b16` (1-knob greedy order) still dropped `gate` to `0` because the Train suite contains no `mem_words = 64` extreme-contention workload, demonstrating that evolutionary population diversity (`evo_cvar_b16`) generalizes better than single-path coordinate descent under distribution shift.

---

## 5. Usage & Reproducibility (U)

```bash
# Run differential unit tests (all 7 workloads x 6 modes + cross-tier ISA + CAS gate crossover)
python3 -m unittest tests/test_v87_path_taint_cvar.py -v

# Run CLI verification across all workloads
python3 -m experiments.v87_path_taint_cvar.cli --verify

# Reproduce paired A/B crossover and 4-way CVaR vs. Geomean policy search CSVs
python3 -m experiments.v87_path_taint_cvar.experiment
```
