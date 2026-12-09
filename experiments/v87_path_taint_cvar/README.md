# v8.7 — GNO-PATH-TAINT-CVAR-ISA

Reachability-Refined Static & Per-Context Dynamic Path-Taint Out-of-Order Commit, 23-Opcode Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ ISA (`ATOMIC_MIN_IND`, `ATOMIC_MAX_IND`, `CAS_IND`), Zero-Speculation Contention Gate, and Equal-Budget CVaR-Minimax Policy Search.

> **Hardware Grounding Notice**: `physical_gpu_ready = false`. All empirical timings below were measured on the host CPU sandbox (`2x Intel(R) Xeon(R) 6985P-C`, AVX-512, `gcc 12.2.0`). The companion CUDA megakernel (`gno_v87_path_taint_cvar_megakernel.cu`) is provided as an unverified source blueprint because `nvcc` and physical GPUs are not present in this environment.

---

## 1. Hypotheses (H)

`v8.7` directly targets the four concrete bottlenecks and negative findings documented in `v8.6` (`experiments/v86_conflict_graph/README.md`):

- **H1 (Backward Reachability-Refined Static Taint)**: Computing backward CFG reachability (`block_reaches_mem[b]`) proves that a load-tainted branch whose target subgraphs contain no memory operations cannot alter any memory read/write set. This eliminates false-positive static taint (`static_taint_v86 == 1`, `static_taint_refined == 0`) and unlocks full OOO independent-set commit on post-load pure-register branches.
- **H2 (Per-Context Dynamic Path-Taint OOO Commit + Adaptive Dense-Taint Demotion)**: On CFGs where `static_taint_refined == 1`, tracking per-context register taint (`uint64_t rtaint_w[i]`) and setting a sound `tainted_barrier` on any context that branches on a tainted register into a memory-reaching subgraph allows untainted contexts to commit out-of-order up to the first tainted abort. If a wave triggers a tainted barrier with zero OOO commits (`ooo_commits == 0`), the remaining contexts form a contiguous suffix `[B - rem .. B - 1]` and are dynamically demoted to contiguous prefix-commit, eliminating dense-taint overhead.
- **H3 (23-Opcode Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ ISA + Zero-Speculation Contention Gate)**:
  - Extending the ISA from 20 to 23 opcodes with unsigned 64-bit `OP_ATOMIC_MIN_IND (20)`, `OP_ATOMIC_MAX_IND (21)` (4 commutative monoids in the 3-channel conflict graph: `ADD`, `XOR`, `MIN`, `MAX`), and lock-free `OP_CAS_IND (22)` preserves bit-exact strict-serial `0..B-1` parity against an independent Pure-Python oracle.
  - Adding a zero-speculation contention gate (`direct_serial_mem_thresh = 64`) when `has_any_load && !has_any_cycle && mem_words <= thresh` eliminates `v8.6`'s extreme-contention short-KV regression (`0.808x -> ~1.00x`).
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
  - `python3 -m unittest tests/test_v87_path_taint_cvar.py -v`: **8/8 PASS** (`0` mismatches against the independent 23-opcode Pure-Python strict-serial oracle across all 7 workloads and all 6 execution modes `0..5`, plus cross-tier Native/AVX2/Scalar parity).
  - Standalone ASan+UBSan C stress harness across `B in {1, 7, 16, 33, 64, 129, 256}` covering tainted branches, dense-taint prefix demotion, 4-monoid blind atomics, and lock-free `CAS_IND` loops: **0 leaks, 0 UB, 0 hash mismatches**.
- **Benchmark Protocol**:
  - Paired interleaved A/B crossover (`crossover-v87.csv`): `B = 1024`, `reps = 15`, alternating mode order per repetition, median latency, exact two-sided binomial sign-test `p`-values vs. `scalar_serial` and `occ_indep_v86`.
  - Equal-budget policy search (`search-compare-v87.csv`): `B = 1024`, `reps = 5`, `budget = 16`, strictly separated 4-workload Train suite vs. 4-workload Held-Out Test suite.

---

## 3. Data & Empirical Results (D)

### 3.1 Paired Interleaved A/B Crossover (`crossover-v87.csv`, `B = 1024`, `reps = 15`, `0` oracle mismatches)

| Workload | `scalar_serial` (us) | `occ_indep_v86` | `occ_path_taint_v87` | `v87 auto` | `p` vs `v86` | Static Taint (`v86 -> v87`) | OOO / Barriers / Gate / Blind |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `kv_untainted_hot64` | 177.6 | 0.808x | 0.832x | **1.006x** | 0.0001 | `0 -> 0` | `gate=1` (direct serial) |
| `kv_untainted_low8192` | 182.7 | 1.032x | 1.073x | **1.087x** | 0.6072 | `0 -> 0` | `ooo=912`, `bar=0` |
| `kv_post_load_compute_br_256` | 221.4 | 0.831x | 1.612x | **1.710x** | 0.0001 | `1 -> 0` | `ooo=950`, `bar=0` (**2.06x vs v8.6**) |
| `kv_tainted_mem_br_256` | 220.4 | 1.206x | 1.196x | **1.230x** | 0.1185 | `1 -> 1` | `ooo=0`, `bar=1` (dense-taint demoted) |
| `kv_cold_tainted_mixed_256` | 222.4 | 0.874x | 1.331x | **1.407x** | 0.0001 | `1 -> 1` | `ooo=535`, `bar=17` (**1.61x vs v8.6**) |
| `atomic_min_max_watermark_16` | 226.9 | 2.180x | 2.237x | **2.223x** | 1.0000 | `0 -> 0` | `blind=1`, `recompute=0.000` |
| `cas_lockfree_claim_256` | 215.2 | 0.875x | 0.875x | **0.871x** | 0.6072 | `1 -> 1` | `ooo=0`, `bar=1` (negative finding) |
| `cycle3_untainted_256` | 894.7 | 2.479x | 2.420x | **2.494x** | 0.6072 | `0 -> 0` | `ooo=957`, dyadic cycle collapse |

### 3.2 Equal-Budget 4-Way Policy Search (`search-compare-v87.csv`, `budget = 16`, `B = 1024`, `reps = 5`)

| Method | Objective | Train Geomean | Train Worst | Held-Out Test Geomean | Held-Out Test Worst | `te_kv_hot64` | `te_cold_tainted_512` | `te_cas_128` | `te_watermark_32` | Selected `(gate, fb, pt)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v87_auto_default` | default | 1.4258x | 0.8939x | 1.1735x | 0.8496x | 0.9391x | 1.1647x | 0.8496x | 2.0405x | `(64, 12, 1)` |
| `random_geomean_b16` | geomean | 1.6059x | 0.9049x | 1.1390x | 0.8434x | 0.8434x | 1.1023x | 0.9080x | 1.9935x | `(0, 12, 0)` |
| `coord_geomean_b16` | geomean | **1.9128x** | **1.0732x** | 1.2205x | 0.8645x | 0.8645x | 1.1357x | **0.9194x** | **2.4584x** | `(32, 12, 0)` |
| `evo_cvar_b16` | cvar_minimax | 1.5641x | 0.8704x | **1.3021x** | **0.9190x** | **0.9846x** | 1.4834x | 0.9190x | 2.1418x | `(64, 8, 0)` |
| `coord_cvar_b16` | cvar_minimax | 1.8496x | 1.0630x | 1.2575x | 0.8710x | 0.8710x | **1.5521x** | 0.8844x | 2.0917x | `(32, 8, 0)` |

---

## 4. Conclusions & Honest Negative Findings (C)

1. **H1 Confirmed**: Backward CFG reachability (`static_taint_v86 = 1 -> static_taint_refined = 0`) unlocked `950` OOO commits on `kv_post_load_compute_br_256`, raising `v87 auto` from `0.831x` (`v8.6`) to **`1.710x`** (`2.06x` vs `v8.6`, `p = 0.0001`).
2. **H2 Confirmed (with Adaptive Demotion)**: Dynamic per-context path-taint unlocked `535` OOO commits on `kv_cold_tainted_mixed_256`, raising `v87 auto` from `0.874x` (`v8.6`) to **`1.407x`** (`1.61x` vs `v8.6`, `p = 0.0001`). Adding single-wave dense-taint demotion recovered `kv_tainted_mem_br_256` from `0.976x` (before demotion) to **`1.230x`** (`bar = 1`), matching/beating `v8.6` (`1.206x`).
3. **H3 Partially Confirmed (Honest Negative Finding on `CAS_IND`)**:
   - The 4-monoid blind fast path achieved **`2.223x`** with `0.000` recompute on `atomic_min_max_watermark_16`.
   - The zero-speculation contention gate eliminated `v8.6`'s extreme-contention short-KV regression (`0.808x -> 1.006x`, `p = 0.0001`).
   - **Negative Finding**: `cas_lockfree_claim_256` remains at **`0.871x`** vs `scalar_serial`. Because each context executes three `OP_CAS_IND` + `OP_LOAD_IND` operations on `reg[1]` plus a load-tainted branch inside short non-affine blocks, speculative wave setup + first-wave abort overhead outweighs vectorized affine fusion at `mem_words = 256`. Extending the contention gate to account for CAS density (or `mem_words / cas_ops_per_ctx`) is a clear target for future work.
4. **H4 Confirmed (with Nuance)**: Both CVaR-minimax searchers (`evo_cvar_b16`: `1.3021x` test geomean / `0.9190x` worst-case; `coord_cvar_b16`: `1.2575x` / `0.8710x`) outperformed both geomean searchers (`coord_geomean_b16`: `1.2205x` / `0.8645x`; `random_geomean_b16`: `1.1390x` / `0.8434x`) on held-out Test geomean and worst-case ratio. Notably, `coord_geomean_b16` achieved the highest Train geomean (`1.9128x`) by lowering `direct_serial_mem_thresh` to `32`, which directly degraded unseen `te_kv_hot64` (`0.8645x`), whereas `evo_cvar_b16` preserved `gate = 64` (`0.9846x` on `te_kv_hot64`).

---

## 5. Usage & Reproducibility (U)

```bash
# Run differential unit tests (all 7 workloads x 6 modes + cross-tier ISA parity)
python3 -m unittest tests/test_v87_path_taint_cvar.py -v

# Run CLI verification across all workloads
python3 -m experiments.v87_path_taint_cvar.cli --verify

# Reproduce paired A/B crossover and 4-way CVaR vs. Geomean policy search CSVs
python3 -m experiments.v87_path_taint_cvar.experiment
```
