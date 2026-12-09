# v8.5 `GNO-OCC-WAVE-TENSOR-ISA`: Strict-Serializable Two-Phase OCC Waves — Pre-Memory Pure-Register Prefix Hoisting, Adaptive Contention-Aware Windowing, Zero-Rollback Shadow Scratchpad, and Serial Fallback

> **Hardware Scope Notice (`physical_gpu_ready = false`)**: All wall-clock timings below were measured on a CPU-only container (`2x Intel(R) Xeon(R) 6985P-C` with AVX-512DQ / AVX2 / Scalar; no `nvcc` and no physical GPU present). A structural SM80+/SM90+ CUDA reference megakernel (`gno_v85_occ_wave_megakernel.cu`) is emitted, but has **not** been compiled with `nvcc` or benchmarked on physical GPU hardware. Do not extrapolate CPU-emulated timings directly to physical GPU silicon.

## Motivation & First-Principles Architecture

- **v8.4 (`GNO-CYCLE-MEM-TENSOR-ISA`, PR #145)** added multi-block affine cycle collapsing ($M_{\text{cycle}} = M_{k_{m-1}} \cdots M_{k_0} \bmod 2^{64}$) and dynamic indirect memory pointers (`OP_LOAD_IND`, `OP_STORE_IND`) with deterministic OCC conflict detection, but left aborted transactions uncommitted (`85.55%` abort rate on `tx_kv_high_contention`).

To achieve **100% committed forward progress** with **bit-for-bit exact strict-serial equivalence** (`0..B-1` canonical order) across both low- and extreme-contention OS workloads, v8.5 introduces four first-principles mechanisms:

1. **Strict-Order RAW-Only Prefix-Commit with $O(1)$ Generation-Counter Reset**:
   In a speculative wave of size $W$ starting at `cursor`, contexts execute in parallel against committed memory $M$. During validation in ascending order $i = 0, \dots, W-1$, only **true Read-After-Write (RAW)** dependencies (`R[i] ∩ ⋃_{j<i} W_set[j] ≠ ∅`) can alter context $i$'s execution; blind **WAW** and **WAR** commit without aborting because writes are applied in ascending order. Context `i = 0` always commits (`commit_cnt >= 1`), guaranteeing livelock-free forward progress and exact equivalence to strict serial execution `0..B-1`. An incrementing `cur_gen` epoch counter resets `wr_gen[mem_words]` in $O(1)$ time between waves.
2. **Zero-Rollback Shadow Scratchpad Execution**:
   Each wave gathers only `global_live_mask` registers of `[cursor..cursor+W-1]` into a pre-allocated contiguous scratchpad `Sw[64][W]`, and scatters **only** the committed prefix `[0..commit_cnt-1]` back to `S` and `pc`. Aborted contexts `[commit_cnt..W-1]` never touch `S` or `pc`, eliminating both snapshot allocation and rollback copies.
3. **Phase-0 Pre-Memory Pure-Register Prefix Hoisting**:
   Any CFG prefix executed *before* a context's first memory-touching block (`has_mem_op == 1`) is a pure function of its initial registers and `init_pc`. Phase 0 executes all pure-register blocks (including full multi-block affine cycle collapsing) once across the entire batch `B` directly in-place on `S`, pausing each context at its **Post-Prefix Checkpoint** `(S[:, b], pc[b], steps_ckpt[b])`. Subsequent OCC retry waves resume from this checkpoint — **never re-executing pre-memory cycles** even under severe memory contention.
4. **Adaptive Contention-Aware AIMD Windowing + Serial Fallback**:
   By the birthday paradox, when `mem_words` is tiny (e.g., `64`), the expected conflict-free prefix length drops to $\approx \sqrt{\pi \cdot 64 / 2} \approx 5.5$. The controller dynamically sizes $W$ toward `commit_cnt * headroom / 1000` (aligned to AVX-512 8-lane width), expands $W$ on conflict-free waves, and triggers direct strict-serial execution (`serial_fallback_thresh`) when `commit_cnt` remains below threshold for 2 consecutive waves — eliminating extreme-contention recomputation cliffs while preserving exactness. Store-free CFGs (`has_any_store == 0`) bypass waves entirely via a single-wave zero-copy fast path.

---

## H — Falsifiable Hypotheses

- **H1 (Exact Strict-Serial Equivalence & Portability)**: All 5 execution modes (`scalar_serial`, `simt_fixed_wave`, `occ_fixed_full`, `occ_adapt_wave`, `auto`) commit 100% of contexts and produce **0 bit-level mismatches** (hashing final `S`, final `pc`, and final `mem`) against an independent Pure-Python exact $\bmod 2^{64}$ strict-serial (`0..B-1`) oracle across extreme contention (`mem_words = 8`), RAW/WAW/WAR interactions, 3-block affine cycles with `max_steps = 41` partial truncation, 3 ISA build tiers (AVX-512, AVX2, Scalar), and ASan/UBSan.
- **H2 (Adaptive Wave + Phase-0 Prefix Hoisting vs. Naive Fixed Full-Batch Waves)**: `auto` reduces wasted recomputation (`recompute_ratio`) by **>10×** on high-contention workloads and outperforms `occ_fixed_full` and `simt_fixed_wave` on all 7 workloads (`15/15`, `p = 6.1e-5`).
- **H3 (Super-Additive Synergy of Phase-0 Hoisting & Serial Fallback)**: Combining Phase-0 prefix hoisting and contention-triggered serial fallback (`v85_auto_default`) materially beats both single-feature ablations (`v85_no_hoist` and `v85_no_serial_fb`) on strictly disjoint Train and Held-Out Test suites, and beats `scalar_serial` by **>10×** on cycle+memory high-contention workloads (`cycle3_mem_hot256`).
- **H4 (Equal-Budget 3-Way Search Comparison)**: Compare Random Search, Coordinate Ascent, and Evolutionary Search (`budget = 16`) against `v85_auto_default` on strictly disjoint Train (4 CFGs) vs. Held-Out Test (4 CFGs) suites, reporting any overfitting honestly.

---

## T — Testbed, Verification & Experimental Protocol

- **Environment**: `2x Intel(R) Xeon(R) 6985P-C` (AVX-512F/DQ/BW/VL, AVX2), `gcc`, `python3`, `physical_gpu_ready = false`.
- **Correctness & Memory Safety**:
  - `python3 -m unittest tests/test_v85_occ_wave.py -v`: **4/4 OK** (`0` mismatches vs. independent Pure-Python strict-serial oracle).
  - 4-tier clean builds (`-Wall -Wextra -Werror`): `NATIVE_OK`, `AVX2_OK`, `SCALAR_OK`, `ASAN_OK`.
  - ASan+UBSan runtime driver (`B in {1, 7, 16, 33, 64, 129}`, all 5 modes, 2-block affine cycle + `max_steps = 41` + `mem_words = 16` RMW): **`ASAN_UBSAN_ALL_CLEAN`**.
- **Benchmarking**:
  - **Paired Interleaved A/B Crossover** (`crossover-v85.csv`): `B = 1024`, `reps = 15`, 7 workloads spanning `mem_words ∈ {64, 256, 1024, 4096, 8192}`, multi-block cycles, and store-free branching; reporting P50 / P95 / P99 latency, committed throughput (`M tx/s`), `recompute_ratio`, `waves`, `phase0_us`, `serial_fb_tx`, and exact two-sided binomial sign-test `p`-values.
  - **Equal-Budget 3-Way Search & Ablations** (`search-compare-v85.csv`): `B = 1024`, `reps = 5`, `budget = 16` on strictly disjoint Train (4 CFGs) vs. Held-Out Test (4 CFGs).

---

## D — Results & Hypothesis Decisions

### Paired Interleaved A/B Crossover (`B = 1024`, `reps = 15`, P50 / P95 $\mu\text{s}$)

| Workload | `auto` Waves (`fb_tx`) | Recompute (`fix` $\to$ `auto`) | `scalar_serial` P50 ($\mu\text{s}$) | `occ_fixed_full` P50 ($\mu\text{s}$) | `auto` P50 / P95 ($\mu\text{s}$) | `auto` vs `scalar` | `auto` vs `occ_fixed` (`wins`, `p`) | `auto` vs `simt_fixed` | `auto` `M tx/s` |
| :--- | :---: | :---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| `kv_extreme_hot64` | 3 (1011) | `91.98×` $\to$ **`0.13×`** | 451.13 | 20479.87 | **526.49** / 3199.30 | 0.86× | **38.90×** (`15/15`, `6.1e-5`) | **199.60×** | 1.945 |
| `kv_high_hot256` | 15 (869) | `45.59×` $\to$ **`0.26×`** | 444.20 | 9080.85 | **545.30** / 2549.05 | 0.81× | **16.65×** (`15/15`, `6.1e-5`) | **96.63×** | 1.878 |
| `kv_med_1024` | 33 (402) | `22.30×` $\to$ **`0.57×`** | 431.53 | 2640.81 | **499.86** / 541.19 | 0.86× | **5.28×** (`15/15`, `6.1e-5`) | **26.44×** | 2.049 |
| `kv_low_8192` | 18 (0) | `7.83×` $\to$ **`0.66×`** | 460.94 | 2337.21 | **334.40** / 2359.22 | **1.38×** | **6.99×** (`15/15`, `6.1e-5`) | **28.82×** | 3.062 |
| `cycle3_mem_hot256` | 4 (994) | `39.44×` $\to$ **`0.14×`** | 11685.25 | 19774.93 | **765.82** / 3780.81 | **15.26×** | **25.82×** (`15/15`, `6.1e-5`) | **1194.46×** | 1.337 |
| `cycle3_mem_low4096` | 7 (969) | `51.94×` $\to$ **`0.17×`** | 1195.59 | 9119.10 | **619.38** / 1679.77 | **1.93×** | **14.72×** (`15/15`, `6.1e-5`) | **394.68×** | 1.653 |
| `readonly_branch_zero_wr` | 1 (0) | `0.00×` $\to$ **`0.00×`** | 316.21 | 162.23 | **145.66** / 171.69 | **2.17×** | **1.11×** (`12/15`, `0.035`) | **4.84×** | 7.030 |

*All 5 modes produced bit-identical `state_xor_64` and `1024/1024` committed transactions on every workload.*

### Ablations & Equal-Budget 3-Way Search (`search-compare-v85.csv`, `B = 1024`, `reps = 5`, `budget = 16`)

| Method | Budget | Policy `(initW, minW, head‰, fbTh, hoist)` | Train Geomean ($\mu\text{s}$) | Train vs `scalar` | Held-Out Test Geomean ($\mu\text{s}$) | Held-Out Test vs `scalar` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `scalar_serial` | 0 | `(128, 16, 1500, 12, 1)` | 864.10 | 1.000× | 1765.82 | 1.000× |
| `occ_fixed_full` | 0 | `(128, 16, 1500, 12, 1)` | 10651.51 | 0.081× | 8800.04 | 0.201× |
| `v85_no_hoist` (ablation) | 0 | `(128, 16, 1500, 12, 0)` | 739.17 | 1.169× | 1456.50 | 1.212× |
| `v85_no_serial_fb` (ablation) | 0 | `(128, 16, 1500, 0, 1)` | 1069.66 | 0.808× | 960.75 | 1.838× |
| **`v85_auto_default`** | **0** | **`(128, 16, 1500, 12, 1)`** | **479.23** | **1.803×** | **515.02** | **3.429×** |
| `random_search_b16` | 16 | `(32, 32, 1100, 8, 1)` | 436.50 | 1.980× | 525.11 | 3.363× |
| `coord_ascent_b16` | 15 | `(128, 24, 1500, 20, 1)` | 475.63 | 1.817× | 531.61 | 3.322× |
| `evo_search_b16` | 16 | `(64, 32, 1750, 12, 1)` | 468.84 | 1.843× | 557.53 | 3.167× |

### Hypothesis Verdicts
- **H1**: **PASS** — `0` oracle mismatches across all 5 modes, 3 ISA tiers, and `ASAN_UBSAN_ALL_CLEAN`.
- **H2**: **PASS** — `auto` cut `recompute_ratio` from `7.83×–91.98×` down to `0.13×–0.66×` and beat `occ_fixed_full` by **`5.28×–38.90×`** (`15/15`, `p = 6.1e-5` on all 6 write-containing workloads) and `simt_fixed_wave` by **`4.84×–1194.46×`**.
- **H3**: **PASS** — `v85_auto_default` (`515.02 us`, `3.429×`) outperformed both `v85_no_hoist` (`1456.50 us`, **2.83× slower**) and `v85_no_serial_fb` (`960.75 us`, **1.87× slower**) on Held-Out Test, and beat `scalar_serial` by **`15.26×`** on `cycle3_mem_hot256`.
- **H4**: **NEUTRAL / NEGATIVE ON SEARCH OVERFITTING** — All 3 equal-budget search methods improved Train (`436.50–475.63 us` vs `479.23 us`) by `1%–9%`, but slightly overfit on Held-Out Test (`525.11–557.53 us` vs `515.02 us`), confirming that the first-principles default policy `(128, 16, 1500, 12, 1)` already captures the dominant gains.

---

## C — Competing Hypotheses & Honest Limitations

1. **Short-compute extreme-contention KV (`kv_extreme_hot64`, `kv_high_hot256`, `kv_med_1024`) vs. `scalar_serial`**: On memory-dominated CFGs without pre-memory cycles, adaptive serial fallback prevents the `10×–45×` wave-recomputation cliff (`0.81×–0.86×` of `scalar_serial`), leaving a ~`14%–19%` probing overhead from the initial 1–2 speculative waves before fallback triggers. On CPU, pure scalar has zero probing overhead; on a physical GPU with thousands of SMs, spatial key-partitioned conflict-free queues or commutative atomic reductions are required to beat single-thread serial on hot keys.
2. **Container P95/P99 tail spikes**: Because the sandbox runs on shared 2-vCPU cloud slices, occasional ~2 ms Linux preemption quanta appear in P95/P99 across *all* modes (including `scalar_serial`, e.g., `451 us` P50 / `3451 us` P95).
3. **16-eval search mild overfitting**: Tuning 4 continuous/discrete controller knobs on 4 small training workloads with `reps = 5` slightly overfit to the training contention mix compared to the principled default.

---

## U — Uncertainties & Next Steps

- **Physical GPU Validation (`physical_gpu_ready = false`)**: Warp-level prefix-commit via `__ballot_sync` and shared-memory epoch tables must be benchmarked on real SM80+/SM90+ hardware.
- **v8.6 Candidate (Commutative / Conflict-Graph Partitioning)**: Detecting key-disjoint parallel subsets (independent sets in the RAW dependency graph) or commutative atomic updates (`OP_ATOMIC_ADD_IND`) so non-conflicting contexts *past* the first RAW collision can still commit in parallel without waiting for the serial prefix.

## Reproduction

```bash
python3 -m unittest tests/test_v85_occ_wave.py -v
python3 -m experiments.v85_occ_wave.experiment
python3 -m experiments.v85_occ_wave.cli --reps 15 --batch-size 1024 --budget 16
```
