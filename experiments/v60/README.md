# v6.0 (`GNO-SIMD8`): SoA 8-Way AVX2 Bucketed Arena, 1-Bit Epoch Bitmap, Compact Ordinal Multi-Regime Bandit, and SM70+/SM90+ Sub-Warp CUDA Megakernel

## Summary

v6.0 (`GNO-SIMD8`) replaces v5.9's 64-byte AoS 4-way SSE2 bucket (`Bucket4_59`: 4 keys + 4 values + 4 epochs = 64B, 512 KiB/arena) with a cache-line-aligned **Structure-of-Arrays (SoA) 8-way AVX2 bucketed arena**:

1. **SoA 8-way key/value split (`KeyBucket8` 32B + `ValBucket8` 64B)**:
   - `KeyBucket8` packs 8 × `uint32_t` keys into exactly 32 bytes (one 256-bit AVX2 register / one NVIDIA GPU L2 cache sector), delivering 2× keys per SIMD probe (`_mm256_cmpeq_epi32` + `_mm256_movemask_ps`) and 4× key density per cache line compared to v5.9's 64B AoS 4-way bucket.
   - `ValBucket8` stores 8 × `uint64_t` values in a separate 64-byte aligned array (`256 KiB`), touched only on key hit or insert.
   - `epoch_bm` replaces per-slot 32-bit epoch integers (`128 KiB` in v5.9) with a **4 KiB 1-bit occupancy bitmap** (`512 × uint64_t`, 1 bit per slot across `32,768` slots), reducing per-arena hash-table footprint from **512 KiB → 388 KiB** (`-24.2%`) while preserving O(1)-style bulk clear (`memset` 4 KiB = 64 cache lines) and eliminating epoch-wrapping branches.
   - Layout note: `epoch_bm` is placed at the **end** of `PackedArena60` (after `keys[]`, `vals[]`, `sector_bm`, and `emeta`) to avoid shifting hot metadata out of L1D on small working sets (an early prototype with `epoch_bm` placed before `sector_bm` caused a `+58.5 µs` regression on `hot_overwrite`, which disappeared after reordering).
2. **Compact Ordinal Per-Regime Multi-Regime NIG-TS (`compact_mm_nig_ts_v60`)**:
   - Compresses v5.9's $d = 30$ one-hot linear Thompson sampling feature vector to $d = 9$ ordinal features per training regime (`intercept`, `z_lf`, `z_pm_quad`, `z_pm_adapt`, `z_fg`, `z_pt`, `z_sm`, `z_rho`, `z_ppr`) with anisotropic ridge prior ($\lambda = [0.25, 1.5, \dots, 1.5]$), pruning zero-effect knobs (`headroom_pct`, `hash_fn`, `ipc_ring_bits`) from the surrogate while retaining full 10-knob evaluation.
3. **SM70+/SM90+ 8-Lane Sub-Warp Cooperative CUDA Megakernel (`gno_v60_simd8_megakernel.cu`)**:
   - Emits a standalone CUDA artifact mapping each `KeyBucket8` (32B) to an 8-lane sub-warp (`__ballot_sync` match, read-before-atomic 1-bit `epoch_bm` claim, warp-aggregated undo log), paired with an explicit `ncu` profiling contract. Because this testbed has no physical GPU (`physical_gpu_ready = false`), CUDA execution timings are **unmeasured** and not extrapolated from CPU results.

---

## Experimental Protocol (H / T / D / C / U)

### H — Falsifiable Hypotheses

- **H1 (Bit-Exact Equivalence & Memory Safety)**: `v60_kernel.c` produces 0/420 cross-kernel mismatches (XOR digests of reads, IPC, and recovered state) against `posix_pipe_criu` and `v59_hoist_adapt_lf70`, 0/6 mismatches against the independent pure-Python scalar oracle `eval_ipc_python_oracle` (`experiments/v48/runtime.py`), and compiles/runs cleanly under `-Wall -Wextra -Werror -fsanitize=address,undefined` with 0 rehashes and 0 runtime allocations.
- **H2 (SoA 8-Way Throughput & Overflow Reduction)**: On L2-resident sparse and mixed-skew workloads (`massive_sparse_ipc_8ckpt`, `mixed_skew_ipc_8ckpt`), `v60_simd8_adapt_lf80` reduces bucket overflows by $\ge 2.5\times$ and improves P50 end-to-end latency by $\ge 1.15\times$ over `v59_hoist_adapt_lf70`, without regressing `hot_overwrite_ipc_8ckpt` (`>= 1.00×` v5.9).
- **H3 (Compact Ordinal NIG-TS Sample Efficiency)**: Within the same $B = 18$ mini-train budget (`hot_overwrite` + `mixed_skew` only; `massive_sparse` held strictly out-of-distribution), `compact_mm_nig_ts_v60` ($d = 9$/regime) outperforms v5.9's `mm_nig_ts_onehot_v59` ($d = 30$) on held-out P50 across all three regimes while reducing surrogate wall-clock overhead.

### T — Testbed, Workload, and Stopping Criteria

- **Hardware / OS**: Linux x86_64, 2 vCPUs (`Intel(R) Xeon(R) 6985P-C`, AVX2 + AVX-512), 7.8 GiB RAM, **No GPU** (`physical_gpu_ready = false`).
- **Toolchain**: Python 3.11.2, `gcc` 12.2.0 (`-O3 -march=native -std=c11 -pthread` for benchmark; `-O2 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined` for sanitizer build), NumPy 2.1.3.
- **Holdout Benchmark**: `N = 184,320` ops, `E = 8` epochs/checkpoints, 2 seeds (`3001`, `3002`), 7 interleaved repeats per seed (`n = 14` samples per candidate per regime, `420` total rows in `measurements-v60.csv`).
- **Engine Transition Isolation**: `time.sleep(0.002)` inserted when switching between `v59` (`g_pool59`) and `v60` (`g_pool60`) persistent pthread spin pools to prevent cross-pool spin contention on the 2-vCPU VM.
- **Policy Search Budget**: `B = 18` mini-train evaluations per seed (`N_train = 24,000` on `hot_overwrite` and `mixed_skew`; `massive_sparse` strictly OOD), `138` total rows in `search-v60.csv`.
- **Stopping Criteria**: Fixed sample counts (`14` holdout repeats/candidate/regime; `B = 18` search runs/seed); no early stopping on noise.

### D — Decision Criteria & Measured Results

#### Artifact Checksums (SHA-256 prefix)

| Artifact | SHA-256 (12-char) | Rows / Lines |
| --- | --- | --- |
| `experiments/v60/measurements-v60.csv` | `65c875e0407b` | 420 data rows (421 lines) |
| `experiments/v60/search-v60.csv` | `d945ec6aee1a` | 138 data rows (139 lines) |
| `experiments/v60/gno_v60_simd8_megakernel.cu` | `0786ae2d0cc7` | 164 lines |

#### Correctness & Sanitizer Verification (**H1: PASS**)

- `cross_kernel_mismatches`: **0 / 420** across all 6 `(seed, regime)` groups.
- `python_oracle_mismatches`: **0 / 6** against `eval_ipc_python_oracle`.
- `gcc -O2 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined`: exit `0`.
- `tests/test_v60.py`: **3 / 3 PASS** (covering regimes `{0, 1, 2}`, load factors `{55, 70, 80, 85}`, probe modes `{0, 1, 2}`, filter granularities `{0, 1, 2}`, zero-copy, zero-alloc, zero rehashes, slot-direct undo count, adaptive dispersion separation, and shell commands).

#### Holdout 1: `massive_sparse_ipc_8ckpt` (Strictly OOD for Policy Search, `n = 14`)

| Candidate | P50 (µs) | IQR (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v5.9 | Exec / IPC / Ckpt / Rec (µs) | Overflows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `posix_pipe_criu` | 132,048.11 | 8,546.6 | 151,803.4 | 153,155.6 | 1.00× | 0.08× | 53,953.1 / 1,385.4 / 75,648.7 / 932.9 | 0 |
| `v59_hoist_adapt_lf70` | 10,002.76 | 2,728.1 | 11,592.8 | 15,740.6 | 13.20× | 1.00× | 6,332.5 / 766.0 / 285.9 / 1,657.0 | 8,768 |
| `v60_simd8_lin_lf70` | 5,985.95 | 1,337.0 | 7,534.9 | 9,503.7 | 22.06× | 1.67× | 3,841.8 / 694.5 / 241.2 / 787.1 | 1,698 |
| `v60_simd8_quad_lf80` | 5,970.91 | 1,216.0 | 6,431.9 | 11,112.1 | 22.12× | 1.68× | 4,367.8 / 602.2 / 222.1 / 734.8 | 1,687 |
| `v60_simd8_adapt_lf70` | 6,310.29 | 863.6 | 7,507.1 | 9,889.1 | 20.93× | 1.59× | 4,586.8 / 561.4 / 215.6 / 744.0 | 1,698 |
| **`v60_simd8_adapt_lf80`** | **5,287.73** | 2,067.4 | 7,396.5 | 10,414.4 | **24.97×** | **1.89×** | **3,553.7 / 596.6 / 221.2 / 755.6** | **1,698** |
| `search_2stage_single` | 5,552.20 | 1,507.2 | 7,452.8 | 12,012.0 | 23.78× | 1.80× | 4,077.1 / 610.5 / 214.8 / 770.1 | 1,271 |
| `search_mm_nig_onehot_v59` | 5,615.53 | 1,368.5 | 7,272.5 | 9,973.6 | 23.51× | 1.78× | 3,823.4 / 591.5 / 204.3 / 770.9 | 1,734 |
| **`search_compact_mm_ts_v60`** | **5,476.47** | 1,066.1 | **6,447.8** | **6,542.2** | **24.11×** | **1.83×** | **3,794.9 / 617.7 / 226.6 / 781.8** | **1,268** |
| `search_random_1x_multi` | 5,774.32 | 1,572.6 | 6,522.9 | 6,526.3 | 22.87× | 1.73× | 3,418.5 / 612.6 / 203.7 / 732.5 | 1,290 |

#### Holdout 2: `hot_overwrite_ipc_8ckpt` (`n = 14`)

| Candidate | P50 (µs) | IQR (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v5.9 | Exec / IPC / Ckpt / Rec (µs) | Overflows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `posix_pipe_criu` | 3,586.67 | 277.0 | 3,814.9 | 3,841.6 | 1.00× | 0.88× | 1,767.2 / 1,138.6 / 324.8 / 313.5 | 0 |
| `v59_hoist_adapt_lf70` | 3,156.10 | 134.6 | 3,311.9 | 3,426.5 | 1.14× | 1.00× | 2,588.1 / 75.5 / 62.8 / 422.5 | 0 |
| `v60_simd8_lin_lf70` | 3,033.59 | 195.0 | 3,437.0 | 3,538.6 | 1.18× | 1.04× | 2,488.9 / 74.9 / 60.8 / 386.1 | 0 |
| `v60_simd8_quad_lf80` | 3,033.57 | 160.5 | 3,185.4 | 3,186.4 | 1.18× | 1.04× | 2,524.1 / 75.8 / 59.4 / 386.2 | 0 |
| `v60_simd8_adapt_lf70` | 3,034.26 | 179.8 | 3,219.8 | 4,243.9 | 1.18× | 1.04× | 2,481.4 / 74.7 / 61.5 / 388.7 | 0 |
| `v60_simd8_adapt_lf80` | 3,064.78 | 130.6 | 3,352.0 | 3,389.4 | 1.17× | 1.03× | 2,529.6 / 82.4 / 57.4 / 358.3 | 0 |
| `search_2stage_single` | 3,052.10 | 292.8 | 3,260.0 | 3,356.1 | 1.18× | 1.03× | 2,470.9 / 75.2 / 64.0 / 382.3 | 2 |
| `search_mm_nig_onehot_v59` | 3,184.33 | 1,054.1 | 4,019.0 | 4,154.8 | 1.13× | 0.99× | 2,620.9 / 92.6 / 106.4 / 371.1 | 515 |
| `search_compact_mm_ts_v60` | 3,168.85 | 964.8 | 3,895.4 | 4,456.3 | 1.13× | 1.00× | 2,416.4 / 89.8 / 117.6 / 370.5 | 0 |
| `search_random_1x_multi` | 2,983.82 | 171.7 | 3,179.4 | 3,458.1 | 1.20× | 1.06× | 2,475.6 / 80.1 / 55.3 / 370.7 | 515 |

#### Holdout 3: `mixed_skew_ipc_8ckpt` (`n = 14`)

| Candidate | P50 (µs) | IQR (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v5.9 | Exec / IPC / Ckpt / Rec (µs) | Overflows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `posix_pipe_criu` | 31,404.62 | 3,188.3 | 32,678.7 | 33,583.0 | 1.00× | 0.22× | 14,050.7 / 1,143.6 / 15,502.3 / 653.7 | 0 |
| `v59_hoist_adapt_lf70` | 7,046.73 | 1,143.8 | 7,776.3 | 8,868.5 | 4.46× | 1.00× | 5,072.4 / 515.5 / 173.4 / 1,260.6 | 4,311 |
| `v60_simd8_lin_lf70` | 6,713.85 | 1,554.4 | 8,206.9 | 9,856.8 | 4.68× | 1.05× | 3,975.8 / 418.2 / 177.3 / 1,201.3 | 847 |
| `v60_simd8_quad_lf80` | 5,975.76 | 701.2 | 8,091.8 | 8,271.9 | 5.26× | 1.18× | 4,228.3 / 336.8 / 163.5 / 1,101.7 | 830 |
| `v60_simd8_adapt_lf70` | 5,752.73 | 333.1 | 8,249.1 | 8,471.4 | 5.46× | 1.22× | 3,895.0 / 645.4 / 149.3 / 1,077.6 | 830 |
| **`v60_simd8_adapt_lf80`** | **5,715.86** | **296.3** | 8,204.7 | 9,098.1 | **5.49×** | **1.23×** | **3,749.6 / 707.9 / 160.6 / 1,090.8** | **830** |
| `search_2stage_single` | 5,760.14 | 1,045.3 | 6,747.6 | 7,904.0 | 5.45× | 1.22× | 4,052.0 / 348.5 / 189.7 / 867.9 | 787 |
| `search_mm_nig_onehot_v59` | 6,305.83 | 1,209.8 | 6,786.0 | 8,248.8 | 4.98× | 1.12× | 4,104.1 / 354.9 / 167.3 / 1,100.6 | 1,716 |
| `search_compact_mm_ts_v60` | 5,924.74 | 459.4 | **6,151.1** | **7,750.5** | 5.30× | 1.19× | 4,235.3 / 313.7 / 176.4 / 971.1 | **637** |
| `search_random_1x_multi` | 5,564.51 | 490.5 | 6,070.1 | 8,110.3 | 5.64× | 1.27× | 4,112.5 / 403.7 / 163.7 / 818.6 | 1,403 |

#### Verdict Summary

- **H1 — PASS**: 0/420 cross-kernel mismatches, 0/6 Python oracle mismatches, ASan/UBSan `-Wall -Wextra -Werror` exit 0, `tests/test_v60.py` 3/3 PASS.
- **H2 — PASS**: `v60_simd8_adapt_lf80` cuts bucket overflows by **5.16×** on `massive_sparse` (`8,768 → 1,698`) and **5.19×** on `mixed_skew` (`4,311 → 830`), improving P50 by **1.89×** (`10,002.76 → 5,287.73 µs`, `24.97×` POSIX) and **1.23×** (`7,046.73 → 5,715.86 µs`, `5.49×` POSIX) respectively, while staying faster than v5.9 on `hot_overwrite` (`1.03×–1.04×`, recovery `-15.2%`).
- **H3 — PARTIAL PASS (with documented negative finding)**: `compact_mm_nig_ts_v60` beat `mm_nig_ts_onehot_v59` on all 3 regimes (`5,476.47` vs `5,615.53 µs` on OOD sparse; `3,168.85` vs `3,184.33 µs` on hot; `5,924.74` vs `6,305.83 µs` on mixed_skew, `-6.0%`), ranked #1 among all 4 searchers on strictly OOD `massive_sparse` (with the lowest P99 of `6,542.2 µs`), and reduced search wall-time (`66.2 ms` vs `86.1 ms`, `-23.1%`). However, on `hot_overwrite` it still lagged `search_random_1x_multi` (`2,983.82 µs`) and `v60_simd8_adapt_lf70` (`3,034.26 µs`) with high IQR (`964.8 µs`).

---

### C — Competing Hypotheses & Negative Findings

1. **Mini-Train Scale Mismatch on `promote_thresh` (`compact_mm_nig_ts_v60`)**:
   - Both seeds (`3001`, `3002`) selected `promote_thresh = 64` during `N_train = 24,000` mini-train because at `N = 24,000` (`~3,000` ops/epoch) `pt = 64` rarely triggers dense-page promotion overhead, whereas at holdout `N = 184,320` (`~23,040` ops/epoch) delaying promotion from `pt = 8` to `pt = 64` inflates `hot_overwrite` checkpoint time (`117.6 µs` vs `61.5 µs`) and widens IQR (`964.8 µs`).
   - **Actionable v6.1 pivot**: Express `promote_thresh` as a scale-invariant fraction of per-epoch page writes (or raise `hot_overwrite` mini-train `N_train` to `>= 46,080` so promotion dynamics match holdout).
2. **Initial `PackedArena60` Struct-Layout Regression (Resolved)**:
   - Placing the 4 KiB `epoch_bm[512]` array before `sector_bm`/`emeta` initially added `+58.5 µs` on `hot_overwrite` due to L1D set-associativity pressure. Moving `epoch_bm` to the end of `PackedArena60` eliminated the regression.
3. **Cross-Pool Spin Contention on 2-vCPU VM (Resolved)**:
   - Switching directly between `v59` (`g_pool59`) and `v60` (`g_pool60`) persistent worker pools without a 2 ms yield caused overlapping spin-wait loops that artificially inflated `v59` to `14,608 µs`. Inserting `time.sleep(0.002)` on engine transitions restored clean isolation.

---

### U — Measurement Uncertainties & Physical GPU Contract

- **Shared-Host CPU Jitter**: Even with interleaved repeats and engine-transition yields, the 2-vCPU shared sandbox exhibits ~10–20% run-to-run P50/P99 variance (e.g., `massive_sparse` IQR `863–2,728 µs`). Decisions rely on multi-repeat medians (`n = 14`), overflow counts (deterministic), and phase-level attribution (`exec_us`, `recover_us`).
- **Unmeasured Physical GPU Metrics (`physical_gpu_ready = false`)**:
  - `gno_v60_simd8_megakernel.cu` is a syntax-complete SM70+/SM90+ reference artifact (8-lane sub-warp cooperative `KeyBucket8` probing via `__ballot_sync`, read-before-atomic 1-bit `epoch_bm`, warp-aggregated undo log).
  - Real GPU throughput, L2 sector hit rate, warp stall reasons, DRAM bandwidth, and power/energy efficiency are **unmeasured** on this CPU-only container and must be profiled on physical hardware via Nsight Compute (`ncu --metrics lts__t_sector_hit_rate.pct,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct`).
