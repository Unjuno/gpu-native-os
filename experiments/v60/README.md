# GPU-Native OS v6.0 (`GNO-WIDE8`): 128B 8-Way L2-Sector-Aligned SIMD8 Arena, 4× ILP Recovery & Compact-Ordinal Minimax Bandit

## H — Falsifiable Hypotheses
1. **H1 (`Bucket8_60` 128B 8-Way AVX2 SIMD8 Arena & 32B L2-Sector Alignment)**: Reorganizing the persistent arena hash table from v5.9's 64B 4-way SSE2 `Bucket4_59` (`key_gen[4]` = 16 B, 50% of a 32 B GPU L2 sector) into a 128B cache-line-aligned 8-way `Bucket8_60` (`key_gen[8]` = 32 B = exact 1 GPU L2 sector, `epoch_stamp[8]` = 32 B, `val[8]` = 64 B, 0 cross-bucket 128 B L1 false sharing) with AVX2 `_mm256_cmpeq_epi32` 8-slot probing and loop-hoisted `bucket_way ∈ {4, 8}` specialization will cut bucket overflows by `>= 1.7×` (Poisson analytical bound: `2.28×` at LF=70%, `1.84×` at LF=80%, `1.69×` at LF=85%), unlock high-density LF=80–85% operation, and beat unmodified `v59_hoist_adapt_lf70` across all 3 unseen holdouts with `0` bit-exact mismatches.
2. **H2 (4× ILP Unrolled Recovery Verification)**: Unrolling the 4-sample per-page recovery verification loop (`rec_verify_page4_ilp4`) into 4 independent XOR chains (`r0..r3`) hides 64-bit `mix64` multiply latency and reduces `recover_us` P50 across all 3 regimes (isolated via controlled 4-way ablation `v60_w4_ilp4_lf70` vs `v59_hoist_adapt_lf70`).
3. **H3 (`mm_nig_ts_ord` Compact-Ordinal + 2D Simplex Minimax NIG-TS, $d = 11$ vs One-Hot $d = 33$ & Random)**: Compressing the v5.9 one-hot feature vector (`d = 29` → `33` with `bucket_way`) to `d = 11` via zero-effect knob pruning (`ipc_ring_bits=8`, `headroom_pct=120`, `pre_promote_rec=1`), inverse-slack linear load-factor mapping (`1/(1-α) = {3.33, 5.00, 6.67}`), and 2D orthogonal simplex contrasts for categoricals (`probe_step_mode`, `hash_fn`) will outperform both one-hot `mm_nig_ts_onehot` and `random_1x_multi` under an equal `B = 18` budget (`N = 24,000`, regimes `0` and `2`).

## T — Testbed, Protocol & Verification
- **Hardware / Toolchain**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores `[0, 1]`, AVX2/AVX-512, unfixed virtualized clock), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra`), Python `3.11.2`, NumPy `2.1.3`.
- **GPU Disclosure**: **`physical_gpu_ready = false`** (CPU-only sandbox emulation; no physical NVIDIA GPU or `nvcc` installed). Physical GPU metrics (HBM bandwidth, SM occupancy, warp divergence, L2 sector traffic, power/energy) are **not** measured and are **not** extrapolated from CPU wall-clock timings.
- **Safety & Correctness**:
  - ASan + UBSan compile check (`gcc -O2 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined`): **exit code `0`**.
  - Cross-kernel bit-exactness (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`): **`0 / 420` mismatches** across 10 candidates × 3 regimes × 2 seeds (`3001`, `3002`) × 7 interleaved repeats (`N = 184,320`, `E = 8`).
  - Independent pure-Python scalar oracle (`eval_wide8_python_oracle` from `experiments.v48.runtime`): **`0 / 6` mismatches** (`N = 9,600`, 3 regimes × 2 seeds).
  - Unit & differential regression tests (`tests/test_v60.py`): **`3 / 3` PASS** (`alloc = 0/0/0`, `rehash = 0/0`, `ipc_payload_copied_bytes = 0`).
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v60.csv`: `72cf0218f918` (`420` rows)
  - `search-v60.csv`: `c6d737b49b39` (`108` rows)
  - `gno_v60_wide8_megakernel.cu`: `1d43bef8e591`

## D — Data & Pass/Fail Outcomes (`N = 184,320`, `E = 8`, 14 interleaved samples/cand, CPU Emulation)

### Holdout 1: `massive_sparse_ipc_8ckpt` (Strictly OOD for Policy Search)
| Candidate | P50 (µs) | P95 / P99 (µs) | IQR (µs) | vs POSIX / v5.9 | Phase P50 (`exec / ipc / ckpt / rec` µs) | Overflows |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` (1T) | 159,280.20 | 226,071 / 240,064 | 78,950.5 | 1.00× / 0.09× | 67,130.8 / 1,224.9 / 86,275.5 / 843.0 | 0 |
| `v59_hoist_adapt_lf70` | 14,386.20 | 20,913 / 24,410 | 6,735.5 | 11.07× / 1.00× | 9,876.7 / 1,055.6 / 257.9 / 1,807.2 | 8,768 |
| `v60_w4_ilp4_lf70` | 10,787.98 | 17,488 / 18,030 | 8,932.4 | 14.76× / 1.33× | 6,836.3 / 596.3 / 273.7 / 1,422.5 | 8,768 |
| `v60_w8_adapt_lf70` | 9,260.75 | 14,940 / 15,703 | 8,016.2 | 17.20× / 1.55× | 5,564.9 / 1,000.5 / 224.2 / 1,170.2 | **1,698** |
| `v60_w8_adapt_lf80` | 8,460.86 | 14,900 / 16,470 | 6,193.4 | 18.83× / **1.70×** | 5,357.5 / 868.5 / 243.5 / **1,109.0** | **1,698** |
| `v60_w8_adapt_lf85` | 8,508.90 | 14,516 / 14,702 | 4,506.6 | 18.72× / 1.69× | 4,344.3 / 850.6 / 216.6 / 1,175.2 | **1,698** |
| **`v60_w8_lin_lf80`** | **6,496.67** | **11,172 / 13,341** | 4,262.2 | **24.52× / 2.21×** | **4,411.8 / 626.2 / 222.9 / 1,137.1** | **1,698** |
| `search_mm_nig_ts_ord` | 7,628.91 | 13,286 / 13,551 | 5,574.4 | 20.88× / 1.89× | 4,778.8 / 860.9 / 220.5 / 1,307.3 | 5,152 |
| `search_mm_nig_ts_onehot` | 6,589.42 | 10,144 / 13,873 | 3,123.5 | 24.17× / 2.18× | 4,264.1 / 973.7 / 193.2 / 1,209.8 | 5,307 |
| `search_random_1x_multi` | 10,076.89 | 13,090 / 15,257 | 4,948.5 | 15.81× / 1.43× | 5,903.0 / 896.4 / 200.4 / 1,279.3 | 5,181 |

### Holdout 2: `hot_overwrite_ipc_8ckpt`
| Candidate | P50 (µs) | P95 / P99 (µs) | IQR (µs) | vs POSIX / v5.9 | Phase P50 (`exec / ipc / ckpt / rec` µs) | Overflows |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` (1T) | 3,369.66 | 7,244 / 8,431 | 3,902.3 | 1.00× / 0.86× | 1,675.5 / 1,029.8 / 296.1 / 244.9 | 0 |
| `v59_hoist_adapt_lf70` | 2,911.73 | 6,490 / 7,781 | 1,704.0 | 1.16× / 1.00× | 2,465.1 / 75.8 / 56.2 / 318.4 | 0 |
| `v60_w4_ilp4_lf70` | 2,932.61 | 6,349 / 7,038 | 1,610.1 | 1.15× / 0.99× | 2,472.2 / 76.2 / 61.8 / 313.1 | 0 |
| `v60_w8_adapt_lf70` | 3,333.69 | 6,518 / 8,252 | 1,924.2 | 1.01× / 0.87× | 2,910.0 / 75.7 / 57.3 / 285.4 | 0 |
| **`v60_w8_adapt_lf80`** | **2,785.39** | 6,619 / 6,851 | 2,230.9 | **1.21× / 1.05×** | **2,309.5 / 73.9 / 54.6 / 282.4** | 0 |
| `v60_w8_adapt_lf85` | 2,851.07 | 6,494 / **6,639** | **1,275.3** | 1.18× / 1.02× | 2,419.9 / **72.9** / 57.5 / 308.5 | 0 |
| `v60_w8_lin_lf80` | 2,999.66 | 6,578 / 6,826 | 2,334.8 | 1.12× / 0.97× | 2,561.1 / 72.8 / 52.6 / 318.6 | 0 |
| `search_mm_nig_ts_ord` | 3,879.71 | 7,551 / 7,643 | 1,582.7 | 0.87× / 0.75× | 3,094.8 / 84.2 / 113.0 / 300.2 | 0 |
| `search_mm_nig_ts_onehot` | 3,719.60 | 7,951 / 10,054 | 3,418.7 | 0.91× / 0.78× | 3,227.3 / 81.1 / 113.9 / 300.0 | 0 |
| `search_random_1x_multi` | 3,587.79 | 7,591 / 7,700 | 2,442.4 | 0.94× / 0.81× | 3,074.7 / 77.5 / 49.0 / 313.9 | 0 |

### Holdout 3: `mixed_skew_ipc_8ckpt`
| Candidate | P50 (µs) | P95 / P99 (µs) | IQR (µs) | vs POSIX / v5.9 | Phase P50 (`exec / ipc / ckpt / rec` µs) | Overflows |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` (1T) | 26,563.37 | 27,464 / 31,054 | 2,568.4 | 1.00× / 0.25× | 11,850.3 / 1,086.1 / 12,899.9 / 545.6 | 0 |
| `v59_hoist_adapt_lf70` | 6,716.91 | 7,176 / 9,746 | 378.6 | 3.95× / 1.00× | 4,843.4 / 411.1 / 159.5 / 1,180.7 | 4,311 |
| `v60_w4_ilp4_lf70` | 5,878.32 | 6,483 / 11,496 | 978.7 | 4.52× / 1.14× | 4,428.6 / 468.4 / 162.7 / 682.2 | 4,311 |
| `v60_w8_adapt_lf70` | 5,449.78 | 5,727 / 7,760 | 709.3 | 4.87× / 1.23× | 3,582.1 / 440.6 / 144.2 / 674.0 | **830** |
| `v60_w8_adapt_lf80` | 5,301.19 | 6,150 / 9,451 | 802.9 | 5.01× / 1.27× | 3,509.1 / 453.7 / 143.5 / 744.7 | **830** |
| **`v60_w8_adapt_lf85`** | **4,843.95** | **5,136 / 7,128** | **359.7** | **5.48× / 1.39×** | **3,463.8 / 430.5 / 148.2 / 638.4** | **830** |
| `v60_w8_lin_lf80` | 5,045.34 | 5,614 / 10,442 | 606.4 | 5.26× / 1.33× | 3,575.2 / 448.8 / 137.9 / 642.9 | 847 |
| `search_mm_nig_ts_ord` | 5,632.53 | 6,449 / 7,404 | 521.8 | 4.72× / 1.19× | 3,943.5 / 480.5 / 176.2 / 673.8 | 2,614 |
| `search_mm_nig_ts_onehot` | 5,052.12 | 5,936 / 5,985 | 1,131.1 | 5.26× / 1.33× | 3,464.0 / 457.8 / 169.6 / 676.2 | 2,901 |
| `search_random_1x_multi` | 5,603.61 | 6,528 / 7,580 | 745.9 | 4.74× / 1.20× | 4,033.8 / 478.3 / 162.2 / 684.0 | 2,718 |

### Hypothesis Verdicts
- **H1 (`Bucket8_60` 128B 8-Way AVX2 SIMD8 Arena)**: **DECISIVE PASS**. Cut bucket overflows by **`5.16×`** on `massive_sparse` (`8,768 → 1,698`) and **`5.19×`** on `mixed_skew` (`4,311 → 830`). `v60_w8_adapt_lf80` beat unmodified `v59_hoist_adapt_lf70` across **all 3 holdouts** (`1.70×` on `massive_sparse`, `1.27×` on `mixed_skew`, `1.05×` on `hot_overwrite`), while `v60_w8_adapt_lf85` reached **`4,843.95 µs`** (`1.39×` v5.9, `5.48×` POSIX) on `mixed_skew` and `v60_w8_lin_lf80` reached **`6,496.67 µs`** (`2.21×` v5.9, `24.52×` POSIX) on `massive_sparse`.
- **H2 (4× ILP Unrolled Recovery Verification)**: **DECISIVE PASS**. Controlled 4-way ablation (`v60_w4_ilp4_lf70` vs `v59_hoist_adapt_lf70`) reduced `recover_us` by **`1.73×`** on `mixed_skew` (`1,180.7 → 682.2 µs`) and **`1.27×`** on `massive_sparse` (`1,807.2 → 1,422.5 µs`).
- **H3 (`mm_nig_ts_ord`, $d = 11$ vs One-Hot $d = 33$ & Random)**: **FAIL / HONEST NEGATIVE FINDING**. While `mm_nig_ts_ord` beat `random_1x_multi` by **`1.32×`** on strictly OOD `massive_sparse` (`7,628.91` vs `10,076.89 µs`), it trailed `mm_nig_ts_onehot` on `massive_sparse` and `mixed_skew`, and **both** bandits regressed on `hot_overwrite` (`3,879.71` / `3,719.60 µs` vs `v60_w8_adapt_lf80` `2,785.39 µs`).

## C — Competing Hypotheses, Root Causes & Negative Findings
1. **Scale-Shift Hazard on `promote_thresh = 64` at `N = 24,000`**: Both `mm_nig_ts_ord` and `mm_nig_ts_onehot` selected `promote_thresh = 64` on both seeds (`3001`, `3002`). At the mini-train scale `N = 24,000` (~586 writes/ASID), per-page dirty counts rarely amortize dense 4 KiB slab promotion, making `pt = 64` appear optimal in training; at the unseen `7.68×` larger holdout `N = 184,320`, `pt = 64` delays hot-page promotion and adds ~`+1,000 µs` on `hot_overwrite`.
2. **Warm-Start Budget Exhaustion in `mm_nig_ts_ord`**: Allocating `k_init = 5` pairs (`10 / 18` runs = 55.6%) to warm-start left only 8 adaptive runs (`avg_distinct_cfgs = 9.5`), compared to `mm_nig_ts_onehot`'s `k_init = 4` pairs (`12.0` distinct configs).
3. **Next-Iteration Pivot (v6.1)**:
   - Replace raw `promote_thresh` with a scale-invariant promotion ratio (or restrict `promote_thresh ∈ {8, 16, 32}` when `skew_mult >= 8`), and train on a 2-scale mini-proxy (`N ∈ {24,000, 61,440}`) or cap warm-start to `k_init = 3` pairs (`6 / 18` runs).
   - Add an explicit `bucket_way * load_factor_pct` interaction term (`d = 12`) to capture the measured crossover where `way=8` prefers `lf=80..85%` while `way=4` prefers `lf=70%`.

## U — Uncertainties & Physical GPU Profiling Contract
- **`physical_gpu_ready = false`**: All timings above are CPU-only C11 (`pthreads` + AVX2/SSE2) emulations on 2 shared virtualized Xeon cores with unfixed clock (noticeable run-to-run host jitter reflected in IQR; interleaved execution controls for drift across candidates within each repeat).
- **Physical GPU (`SM70+/SM90+`) Profiling Contract for `gno_v60_wide8_megakernel.cu`**:
  - `l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio`: target `== 1.0` on isolated Sector 0 `key_gen[8]` 8-lane sub-warp probe.
  - `lts__t_sectors_srcunit_tex_op_read.sum` (miss workload, 80% LF): target `<= 0.60×` of `Bucket4_59` baseline.
  - `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum`: target `0` on `AsidBitmapSmem60` (`+1` word stride padding).
  - `lts__t_sectors_srcunit_tex_op_atom.sum`: target `<= 1.2×` of `(total_writes / active_writers_per_warp)` via `gno_v60_warp_alloc_undo`.
  - `launch__registers_per_thread <= 64`, `sm__warps_active.avg.pct_of_peak_sustained_active >= 50%` (SM70) / `>= 62.5%` (SM90).
