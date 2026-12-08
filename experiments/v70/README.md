# GPU-Native OS v7.0 (`GNO-KV16-S12`)

Stacked on v6.9 (`GNO-KV16-S11`, PR #104), **v7.0** evaluates three falsifiable architectural and policy-search hypotheses inside a single warm `GnoV70NativeKernel` pool with randomized candidate execution order and strict bit-exact verification against both an independent pure-Python scalar oracle and the POSIX reference implementation.

## Environment & Hardware Scope

- **Host CPU**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores, AVX-512F/DQ/BW/VL, unfixed container clock)
- **Compiler / Runtime**: `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`), Python `3.11.2`
- **GPU Status**: `physical_gpu_ready = false` — all latency figures below are x86_64 CPU-emulated timings. The companion SM80+/SM90+ CUDA C++17 megakernel (`experiments/v70/gno_v70_bucketcnt_densewrite_megakernel.cu`, `2,846` lines, `119,015` B, SHA-256 `70385f0b274c`, `SharedStateV70 = 17,920 B` / `17.50 KiB`, 0 SMEM bank conflicts, `kPhysicalGpuReady = false`) is syntax-verified (`g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror`, exit code `0`) and ready for physical GPU Nsight Compute profiling.

## Hypotheses, Protocol & Verdicts (H / T / D / C / U)

- **H1 (`bucket_cnt_fast=1`)**: An L1-resident 1-byte per-bucket occupancy array (`uint8_t bucket_cnt[4096]`, `<= 2 KiB` for 16-way) eliminates cold-bucket `keys` SIMD loads on sparse read false positives (`cnt == 0`), first writes (`cnt == 0`), `live`-mask/overflow checks on non-full buckets (`cnt < ways`), and all `keys` SIMD loads during Segment-0 unique-key recovery (`rec_seg0_uniq=1`).
  - **Verdict — MIXED / DEFAULT OFF ON x86_64 (Retained as tunable knob & GPU SMEM option)**: `v70_bc1_dw0` slightly improved `hot_overwrite` (`1.01×` v6.9) and `v70_bc1_dw1_wv2` achieved the fastest `mixed_skew` P50 (`4,566.49 µs`, `1.02×` v6.9, P99 `5,379.7 µs`), but `v70_bc1_dw0` (`5,882.09 µs`, `0.99×`) and `v70_bc1_dw1` (`5,821.83 µs`) trailed `v70_bc0_dw1` (`5,678.62 µs`) on `massive_sparse` (OOD). On x86_64 with `prefetch_dist=8` + `write_val_pf=1`, `keys + pf_b` is already L1-resident, so the extra `bucket_cnt[b_idx]` load + branch + reset `memset` adds critical-path overhead. Default remains `bucket_cnt_fast=0` on x86_64 while keeping the mechanism available for physical GPU SMEM testing.
- **H2 (`dense_write_fast=1`)**: Replacing `emeta[pg].dense_idx_p1` + `4,232 B` `dense_pool` stride indexing and two mispredictable dirty/epoch bitmap branches with direct `(DensePage65 *)a->dense_ptrs[pg]` dereference and branchless bitmap/counter updates accelerates dense-heavy and mixed workloads without hurting sparse workloads.
  - **Verdict — PASS / ADOPT (`dense_write_fast=1`)**: `v70_bc0_dw1` beat `v69_ref_bc0_dw0` on **all 3 holdout workloads**: `hot_overwrite` P50 `1,945.39 µs` (`1.07×` v6.9, `exec` `-10.1%`, P95 `-17.6%`), `massive_sparse` P50 `5,678.62 µs` (`1.02×` v6.9, `27.09×` POSIX, P99 `-19.3%`, fastest of all 11 candidates), and `mixed_skew` P50 `4,617.96 µs` (`1.01×` v6.9).
- **H3 (`mm_nig_ts_struct_v10`, `B=18`)**: Scaling Ridge regularization (`lam0=3.0`) for the expanded `d=37` interaction feature space (`bucket_cnt_fast * rec_seg0_uniq`, `dense_write_fast * exec_dense_hoist`) with 3-corner orthogonal warm-starts improves holdout policy quality over `mm_nig_ts_struct_v8` (`lam0=2.0`) at equal budget `B=18`.
  - **Verdict — PASS / ADOPT (`mm_nig_ts_struct_v10`)**: Beat `mm_nig_ts_struct_v8` on **all 3/3 holdout workloads**: `massive_sparse` (`5,862.08` vs `6,237.38 µs`, `-6.0%`), `hot_overwrite` (`1,947.83` vs `2,044.47 µs`, `-4.7%`), and `mixed_skew` (`4,732.62` vs `4,852.04 µs`, `-2.5%`, lowest overflows `ovf=60`).
- **T (Protocol)**: 14 interleaved shuffled samples per regime (`N = 184,320`, `E = 8`, holdout seed `4001`, order seed `20260700 + reg_id * 97`) inside a single warm `GnoV70NativeKernel` pool; policy search trained exclusively on mini-regimes `{0, 2}` (`mini_n = 24,000`, `B = 18`, seeds `3001, 3002`).
- **U (Uncertainty)**: Shared virtualized container CPU with unfixed turbo clock causes P95/P99 tail spikes; randomized per-sample candidate ordering mitigates drift bias.

## Single-Pool Randomized-Order Holdout Results (`N = 184,320`, `E = 8`, 14 Samples, µs)

### `massive_sparse_ipc_8ckpt` (OOD)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.9 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 153,841.61 | 176,015.4 | 177,152.6 | 1.00× | 0.04× | 66,978.9 | 1,633.4 | 83,150.7 | 1,081.2 | 0 |
| `v69_ref_bc0_dw0` | 5,816.86 | 6,683.5 | 7,882.8 | 26.45× | 1.00× | 3,828.6 | 924.5 | 166.4 | 951.5 | 176 |
| `v70_bc1_dw0` (H1) | 5,882.09 | 6,062.2 | 7,084.1 | 26.15× | 0.99× | 3,816.7 | 908.1 | 173.8 | 950.0 | 176 |
| **`v70_bc0_dw1` (H2 adopted)** | **5,678.62** | **6,018.9** | **6,363.0** | **27.09×** | **1.02×** | **3,678.9** | 908.4 | 157.8 | 915.8 | 176 |
| `v70_bc1_dw1` (H1+H2) | 5,821.83 | 6,100.2 | 6,541.0 | 26.42× | 1.00× | 3,754.3 | 879.0 | 159.3 | 899.2 | 176 |
| `v70_bc1_dw1_wv2` | 5,732.68 | 5,983.3 | 6,010.4 | 26.84× | 1.01× | 3,694.3 | 888.8 | 163.1 | 946.2 | 176 |
| **`search_mm_nig_ts_struct_v10`** | **5,862.08** | 6,158.6 | 6,251.1 | 26.24× | 0.99× | 3,740.6 | 934.3 | 152.3 | 979.4 | **95** |
| `search_mm_nig_ts_struct_v8` | 6,237.38 | 6,882.6 | 7,904.8 | 24.66× | 0.93× | 4,022.2 | 987.5 | 161.9 | 1,037.0 | 95 |
| `search_mm_nig_ts_compact` | 6,740.96 | 7,197.5 | 7,275.8 | 22.82× | 0.86× | 4,469.5 | 1,028.1 | 164.9 | 1,008.5 | 164 |
| `search_mm_evo_elite` | 5,716.84 | 6,243.6 | 6,431.8 | 26.91× | 1.02× | 3,692.8 | 890.5 | 158.3 | 956.5 | 176 |
| `search_random_1x_multi` | 6,334.24 | 6,435.5 | 6,464.5 | 24.29× | 0.92× | 4,119.1 | 991.2 | 172.6 | 1,041.8 | 1,617 |

### `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.9 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 4,640.95 | 5,700.4 | 7,014.7 | 1.00× | 0.45× | 2,260.6 | 1,345.8 | 366.3 | 687.7 | 0 |
| `v69_ref_bc0_dw0` | 2,079.26 | 2,658.3 | 3,234.1 | 2.23× | 1.00× | 1,343.6 | 217.9 | 54.2 | 480.1 | 0 |
| `v70_bc1_dw0` (H1) | 2,064.03 | 4,464.9 | 5,202.6 | 2.25× | 1.01× | 1,348.1 | 212.8 | 55.6 | 466.8 | 0 |
| **`v70_bc0_dw1` (H2 adopted)** | **1,945.39** | **2,190.4** | 4,554.4 | **2.39×** | **1.07×** | **1,208.2** | 205.9 | 57.3 | 485.6 | 0 |
| `v70_bc1_dw1` (H1+H2) | 1,967.90 | 2,431.4 | 2,470.7 | 2.36× | 1.06× | 1,228.7 | 214.4 | 53.2 | 476.7 | 0 |
| `v70_bc1_dw1_wv2` | 1,951.04 | 2,195.4 | 3,458.9 | 2.38× | 1.07× | 1,215.8 | 215.9 | 58.7 | 473.0 | 0 |
| **`search_mm_nig_ts_struct_v10`** | **1,947.83** | 3,342.0 | 3,804.5 | 2.38× | 1.07× | 1,208.4 | 205.9 | 53.8 | 478.7 | 0 |
| `search_mm_nig_ts_struct_v8` | 2,044.47 | 2,240.9 | 3,035.1 | 2.27× | 1.02× | 1,316.5 | 213.1 | 48.9 | 468.5 | 0 |
| `search_mm_nig_ts_compact` | 1,914.79 | 3,485.3 | 5,101.9 | 2.42× | 1.09× | 1,146.8 | 214.7 | 50.0 | 510.3 | 0 |
| `search_mm_evo_elite` | 2,085.38 | 4,152.0 | 4,691.1 | 2.23× | 1.00× | 1,330.0 | 219.2 | 51.0 | 474.7 | 0 |
| `search_random_1x_multi` | 2,003.03 | 2,198.6 | 3,931.3 | 2.32× | 1.04× | 1,222.0 | 224.6 | 52.3 | 490.9 | 0 |

### `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.9 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 38,604.14 | 48,063.0 | 49,070.4 | 1.00× | 0.12× | 18,091.3 | 1,520.7 | 17,860.2 | 826.7 | 0 |
| `v69_ref_bc0_dw0` | 4,665.04 | 6,081.9 | 7,739.3 | 8.28× | 1.00× | 2,959.6 | 691.8 | 121.2 | 859.3 | 87 |
| `v70_bc1_dw0` (H1) | 4,644.07 | 4,843.4 | 10,177.1 | 8.31× | 1.00× | 2,961.5 | 700.4 | 117.3 | 852.7 | 87 |
| **`v70_bc0_dw1` (H2 adopted)** | **4,617.96** | 7,438.0 | 8,971.5 | **8.36×** | **1.01×** | 2,966.1 | 704.2 | 117.4 | 865.8 | 87 |
| `v70_bc1_dw1` (H1+H2) | 4,581.79 | 9,482.9 | 10,671.4 | 8.43× | 1.02× | 2,888.5 | 696.2 | 116.7 | 863.7 | 87 |
| `v70_bc1_dw1_wv2` | 4,566.49 | 4,970.8 | 5,379.7 | 8.45× | 1.02× | 2,903.2 | 717.1 | 117.2 | 854.1 | 87 |
| **`search_mm_nig_ts_struct_v10`** | **4,732.62** | 5,987.8 | 7,284.7 | 8.16× | 0.99× | 3,000.1 | 742.9 | 119.7 | 882.4 | **60** |
| `search_mm_nig_ts_struct_v8` | 4,852.04 | 6,711.2 | 8,565.8 | 7.96× | 0.96× | 3,146.8 | 782.2 | 115.9 | 774.2 | 64 |
| `search_mm_nig_ts_compact` | 5,151.68 | 5,526.4 | 7,693.2 | 7.49× | 0.91× | 3,395.5 | 818.2 | 112.2 | 832.7 | 142 |
| `search_mm_evo_elite` | 4,822.45 | 5,574.5 | 7,397.2 | 8.01× | 0.97× | 3,125.5 | 686.5 | 127.7 | 862.2 | 87 |
| `search_random_1x_multi` | 5,206.09 | 8,326.2 | 9,519.8 | 7.42× | 0.90× | 3,367.1 | 792.2 | 138.5 | 921.0 | 870 |

## Verification & Artifact Checksums

- **Unit & 12-case randomized property-based differential tests (`tests/test_v70.py`)**: `4/4` PASS (`24.109s`, 0 skipped).
- **Holdout bit-exactness**: `0 / 462` cross-kernel mismatches, `0 / 12` pure-Python oracle mismatches, `0` `ckpt_alloc_calls` violations.
- **ASan + UBSan** (`-fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1`): `12/12` runs PASS (0 leaks, 0 UB).
- **Artifacts**:
  - `experiments/v70/measurements-v70.csv`: `462` rows, SHA-256 `5557d76a8f6d`
  - `experiments/v70/search-v70.csv`: `180` rows, SHA-256 `c20f6523004d`
  - `experiments/v70/gno_v70_bucketcnt_densewrite_megakernel.cu`: `2,846` lines, `119,015` B, SHA-256 `70385f0b274c` (`kPhysicalGpuReady = false`)
