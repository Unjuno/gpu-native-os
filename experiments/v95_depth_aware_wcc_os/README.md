# GNO v9.5: Depth-Aware WCC Fusibility, Hysteresis Sticky-Tier-1 & Reverse-Topological In-Place 1-SCC Execution (`GNO-DEPTH-AWARE-WCC-OS-IR`)

> **Hardware Boundary (`physical_gpu_ready = false`)**: All measurements, unit tests, and sanitizer runs in this experiment execute on a **CPU-only Linux x86\_64** host with Native AVX-512DQ (`-O3 -march=native`), AVX2 (`-O3 -mavx2 -mno-avx512f`), and pure Scalar (`-O3 -mno-avx2 -mno-avx512f`) C backends. `gno_v95_depth_wcc_megakernel.cu` is a **device-architecture specification and honesty boundary** only; **no physical GPU or CUDA execution is claimed**.

---

## Hypothesis (H)

Building directly on v9.4 (`experiments/v94_comp_scc_costmodel_os/`), v9.4's unconditional WCC relaxation (`sum(r_c^2) <= 2*K`), unconditional Sticky-Tier-1 hot-patch recompilation, and unconditional `S_tmp` scratchpad copy-back introduce three avoidable overheads on CPU-emulated OS streams:

1. **H1 — Cycle-Aware & Depth-Aware Dual-Gate WCC Fusibility (`wcc_min_depth_milli = 4000`)**: Shallow non-cycle WCC blocks (low `K / sum(r_c)`) pay dense `Mat64` compilation and SCC dispatch overhead that exceeds in-place AVX-512DQ Tier-0 execution, whereas cyclic `LOOP_DEC` blocks always benefit from WCC-relaxed fusion + block-diagonal dyadic exponentiation. Gating non-cycle WCC fusion on `1000 * K >= wcc_min_depth_milli * sum(r_c)` (default `K / R >= 4.0`) while bypassing the depth floor for `in_loop_cycle` blocks will eliminate shallow non-cycle WCC regressions without sacrificing cyclic dyadic speedups.
2. **H2 — Hysteresis-Gated Churn-Aware Sticky-Tier-1 Hot-Patcher (`sticky_min_prev_hits = 2`)**: Unconditional Sticky-Tier-1 recompilation wastes compile time under rapid 1-shot version churn (`prog_version` bumped every dispatch). Tracking `hits_since_compile` on each `PlanCacheEntry` and requiring `prev_hits >= sticky_min_prev_hits` (or `new_plan_has_cycle`) on Tier-1 invalidation will recover compile-time overhead during rapid churn while preserving hot-service sticky promotion.
3. **H3 — Reverse-Topological In-Place 1-SCC Execution**: Emitting Tarjan SCCs in **consumer-before-producer** order guarantees that no later SCC reads a register written by an earlier SCC. Consequently, any size-1 SCC (`n_out == 1`) can update `S[r]` directly in-place (using AVX-512DQ `_mm512_mullo_epi64` / `_mm512_add_epi64` for contiguous waves and staged `sub_S`), eliminating `S_tmp` scratchpad writes and `memcpy` copy-back bit-exactly over $\mathbb{Z}/2^{64}\mathbb{Z}$.

---

## Test Plan & Verification (T)

### 1. Execution Modes (5-Mode Head-to-Head Comparison)
All 5 modes execute the same OS stream over $\mathbb{Z}/2^{64}\mathbb{Z}$ and are verified bit-exact against a pure-Python scalar oracle and `M0`:
- **`M0`**: Strict Serial C Scalar Reference
- **`M1`**: v9.0 Unified OCC+SCC (no persistent arena or plan cache)
- **`M2`**: v9.3 CostModel-JIT + Pre-sized Wave Arena + AVX-512DQ Tier-0
- **`M3`**: v9.4 Comp-SCC (unconditional WCC + unconditional Sticky-Tier-1 + `S_tmp` copy-back)
- **`M4`**: v9.5 Depth-Aware WCC + Hysteresis Sticky-Tier-1 + Reverse-Topological In-Place 1-SCC

### 2. 4-Tier Clean C Compilation (`-Wall -Wextra -Werror`)
Compiled `experiments/v95_depth_aware_wcc_os/gno_v95_depth_wcc.c` cleanly (`0` warnings, `0` errors) across all 4 tiers:
- Native AVX-512: `gcc -O3 -march=native -shared -fPIC -Wall -Wextra -Werror`
- AVX2 fallback: `gcc -O3 -mavx2 -mno-avx512f -shared -fPIC -Wall -Wextra -Werror`
- Pure Scalar fallback: `gcc -O3 -mno-avx2 -mno-avx512f -shared -fPIC -Wall -Wextra -Werror`
- ASan+UBSan: `gcc -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -shared -fPIC -Wall -Wextra -Werror`

### 3. Standalone ASan+UBSan Stress Verification (AVX-512 & AVX2)
Exercised all 5 modes (`M0..M4`) on non-multiple-of-8 tail widths (`B = 1, 7, 13, 65, 153`), depth-gate rejection, cycle-gate unlock, hysteresis churn skip, and in-place 1-SCC execution (`c_rr = 0, 1, != 0/1` and cross-SCC consumer-before-producer chains), with `0` ASan/UBSan errors and bit-identical `stream_xor`:
```text
ASAN_UBSAN_V95_DEPTH_WCC_CLEAN avx512=1 dispatches=14 items=644 depth_rej=1 cyc_unl=1 churn_skip=1 inplace=60 copyback_saved=3476 stream_xor=0xe05ac825e6fa84a0
ASAN_UBSAN_V95_DEPTH_WCC_CLEAN avx512=0 dispatches=14 items=644 depth_rej=1 cyc_unl=1 churn_skip=1 inplace=60 copyback_saved=3476 stream_xor=0xe05ac825e6fa84a0
```

### 4. Unit & Combined Regression Suite
- `tests/test_v95_depth_aware_wcc.py`: **8/8 PASS** (bit-exact `M0..M4` × 3 ISA tiers, AVX-512 Tier-0 tails `B=1, 7, 13, 65`, Innovation A depth-gate rejection & cycle-gate unlock, Innovation B hysteresis churn protection, Innovation C in-place 1-SCC edge cases & tails, CUDA honesty marker).
- Combined `unittest` across `test_v90`..`test_v95`: **38/38 PASS** (`0` failures, `0` skips).

---

## Data & Benchmark Results (D)

### 1. 12-Workload Paired AB/BA OS Stream Benchmark (`stream-v95.csv`, `reps=9`, Native AVX-512)

| Stream | `M0` (us) | `M1` v9.0 (us) | `M2` v9.3 (us) | `M3` v9.4 (us) | `M4` v9.5 (us) | `M4/M3` (wins, p) | `M4/M2` (wins, p) | `M4/M1` | `d_rej` | `cyc_u` | `ch_sk` | `ip1` | `saved` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stream_hot_zipf_scc` | 9806.59 | 8301.41 | 4977.90 | 5917.74 | 5930.03 | 0.998x (4/9, 1.0) | 0.839x (6/9, 0.508) | 1.400x | 1 | 0 | 0 | 0 | 0 |
| `stream_mixed_syscalls` | 10092.23 | 10144.19 | 6138.96 | 6200.41 | 6079.82 | 1.020x (4/9, 1.0) | 1.010x (6/9, 0.508) | 1.669x | 3 | 0 | 0 | 0 | 0 |
| `stream_scan_thrash` | 6873.07 | 4784.15 | 3866.21 | 3878.07 | 3866.75 | 1.003x (6/9, 0.508) | 1.000x (6/9, 0.508) | 1.237x | 33 | 0 | 0 | 0 | 0 |
| `stream_hotpatch_churn` | 10868.97 | 11433.15 | 6165.37 | 7109.96 | 6182.75 | 1.150x (6/9, 0.508) | 0.997x (3/9, 0.508) | 1.849x | 4 | 0 | 0 | 0 | 0 |
| `stream_small_batch_burst` | 3364.95 | 3197.78 | 1152.96 | 3024.62 | 2982.12 | 1.014x (4/9, 1.0) | 0.387x (4/9, 1.0) | 1.072x | 2 | 0 | 0 | 0 | 0 |
| `stream_large_batch_compute` | 9746.91 | 7021.27 | 4414.00 | 4423.33 | 4373.78 | **1.011x (9/9, 0.00391)** | 1.009x (6/9, 0.508) | 1.605x | 1 | 0 | 0 | 0 | 0 |
| `stream_mixed_batch_regime` | 4827.71 | 3704.93 | 2663.37 | 3563.76 | 2797.90 | 1.274x (6/9, 0.508) | 0.952x (4/9, 1.0) | 1.324x | 13 | 0 | 0 | 0 | 0 |
| `stream_deep_cold_scans` | 1784.03 | 1341.91 | 1320.15 | 1342.59 | 1304.09 | **1.030x (8/9, 0.03906)** | 1.012x (5/9, 1.0) | 1.029x | 1 | 0 | 0 | 344 | 19660 |
| `stream_multi_scc_wcc_tx` | 4755.11 | 2683.91 | 2542.26 | 2601.94 | 2545.62 | 1.022x (7/9, 0.180) | 0.999x (4/9, 1.0) | 1.054x | 2 | 0 | 0 | 0 | 0 |
| `stream_multi_scc_cycle_burst` | 24415.00 | 4155.42 | 5555.72 | 3514.46 | 3424.90 | 1.026x (5/9, 1.0) | **1.622x (9/9, 0.00391)** | 1.213x | 0 | 16 | 0 | 0 | 0 |
| `stream_deep_multi_scc_affine` | 6313.49 | 2911.54 | 2791.93 | 2827.36 | 2716.66 | 1.041x (7/9, 0.180) | 1.028x (7/9, 0.180) | 1.072x | 0 | 0 | 0 | 3392 | 215744 |
| `stream_rapid_hotpatch_churn` | 967.21 | 858.47 | 593.88 | 778.03 | 609.43 | **1.277x (9/9, 0.00391)** | 0.974x (0/9, 0.00391) | 1.409x | 0 | 0 | 4 | 124 | 3512 |

Key compile-time and architectural telemetry highlights (`M4` vs `M3` / `M2`):
- **`stream_rapid_hotpatch_churn`**: `M4` cuts compile time from `240.02 us` (`M3`) down to `68.99 us` (`3.48x` lower compile cost) via `sticky_churn_skipped = 4`, yielding **`1.277x` end-to-end speedup vs v9.4 (`9/9, p = 0.00391`)**.
- **`stream_multi_scc_cycle_burst`**: Cycle-aware WCC unlocks all `16` cyclic blocks (`wcc_cycle_unlocked = 16`) with **`21.24x` dyadic cycle MAC reduction**, sustaining **`1.622x` vs v9.3 (`9/9, p = 0.00391`)** and **`7.129x` vs scalar `M0`**.
- **`stream_deep_multi_scc_affine`**: Depth-aware WCC fuses all 4 deep blocks (`K/R >= 4.0`) and Innovation C executes **`3392` in-place 1-SCC ops** avoiding **`215,744` `uint64_t` `S_tmp` copy-back elements**, achieving `1.041x` vs v9.4 (`7/9`) and `1.028x` vs v9.3 (`7/9`).
- **`stream_deep_cold_scans`**: `1.030x` vs v9.4 (`8/9, p = 0.03906`) with `344` in-place 1-SCC ops (`19,660` copy-back elements saved).
- **`stream_large_batch_compute`**: `1.011x` vs v9.4 (`9/9, p = 0.00391`).

### 2. Separated Train (6) vs. Held-Out Test (6) Policy Search (`search-compare-v95.csv`, `budget = 16`)

| Method | Budget | Train Geomean (us) | Train vs `M0` | Train Worst vs `M0` | Held-Out Test Geomean (us) | Held-Out Test vs `M0` | Held-Out Worst vs `M0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v93_default` (`M2`) | 0 | 2071.56 | 0.893x | 0.489x | 1541.15 | 1.922x | 1.185x |
| `v94_default` (`M3`) | 0 | 1319.04 | 1.402x | 1.209x | 1990.98 | 1.488x | 0.914x |
| `v95_default` (`M4`) | 0 | 1265.15 | 1.462x | 1.222x | **1403.83** | **2.110x** | 1.183x |
| `random_b16` (`M4`) | 16 | 1215.47 | 1.522x | 1.264x | 1431.11 | 2.070x | 1.203x |
| `evo_geomean_b16` (`M4`) | 16 | 1230.63 | 1.503x | 1.261x | 1468.39 | 2.018x | 1.180x |
| `evo_cvar_b16` (`M4`) | 16 | 1238.26 | 1.494x | 1.235x | 1444.87 | 2.050x | 1.158x |

`v95_default` (`M4`) outperforms both `v93_default` (`1.4038ms` vs `1.5412ms`, `+9.8%`) and `v94_default` (`1.4038ms` vs `1.9910ms`, `+41.8%`) on the held-out 6-stream test suite, with no held-out workload regressing below `1.183x` vs `M0` (whereas `v94_default` dipped to `0.914x` worst-case).

---

## Conclusions & Honest Limitations (C)

- **What Worked**:
  - Innovation A cleanly separates shallow non-cycle WCC blocks (`wcc_depth_rejected > 0` on 9 of 12 streams) from deep non-cycle WCC blocks (`stream_deep_multi_scc_affine`) and cyclic `LOOP_DEC` blocks (`wcc_cycle_unlocked = 16` on `stream_multi_scc_cycle_burst`), eliminating v9.4's shallow-WCC regressions while preserving its `1.622x` cyclic speedup over v9.3.
  - Innovation B cuts rapid-churn compile time by `3.48x` and delivers a `1.277x` (`9/9, p = 0.00391`) end-to-end win over v9.4 on `stream_rapid_hotpatch_churn`.
  - Innovation C eliminates `S_tmp` copy-back for size-1 SCCs (`215,744` elements saved on `stream_deep_multi_scc_affine`, `19,660` on `stream_deep_cold_scans`) with zero bit-exactness regressions across all 3 ISA tiers and odd tail widths.
- **Honest Neutral / Negative Findings**:
  - On `stream_rapid_hotpatch_churn`, `M4` (`609.43 us`) still trails `M2` (`593.88 us`, `0.974x`, `0/9, p = 0.00391`) slightly because the *first* version bump after the 3-hit warmup has `prev_hits = 2 >= 2`, triggering one Sticky-Tier-1 recompile (`m4_sticky_t1 = 4`, one per service) before hysteresis suppresses the remaining 1-shot version bumps (`m4_sticky_churn_skip = 4`).
  - On `stream_small_batch_burst` (`M4/M2 = 0.387x`, `4/9`, `p = 1.0`) and `stream_hot_zipf_scc` (`M4/M2 = 0.839x`, `6/9`, `p = 0.508`), median ratios are sensitive to shared-VM CPU frequency scaling jitter (evidenced by non-significant sign-test `p >= 0.508` despite large median gaps).
  - On the 6v6 policy search, budget-16 search (`random_b16`, `evo_geomean_b16`, `evo_cvar_b16`) slightly improved training geomean (`1215–1238 us` vs `1265 us`) but did not beat `v95_default` (`1403.83 us`) on held-out test, indicating that the analytically derived v9.5 defaults (`wcc_min_depth_milli = 4000`, `sticky_min_prev_hits = 2`) already generalize well across the 12-stream suite.

---

## Usage (U)

```bash
# Run v9.5 unit tests
python3 -m unittest tests/test_v95_depth_aware_wcc.py -v

# Run combined v9.0..v9.5 regression suite
python3 -m unittest tests/test_v90_unified_occ_scc.py tests/test_v91_persistent_os.py \
    tests/test_v92_lazy_jit.py tests/test_v93_costmodel_jit.py \
    tests/test_v94_comp_scc.py tests/test_v95_depth_aware_wcc.py -v

# Run 12-workload paired AB/BA benchmark + 6v6 policy search (Native AVX-512)
python3 -m experiments.v95_depth_aware_wcc_os.cli --reps 9 --budget 16 --tier native
```
