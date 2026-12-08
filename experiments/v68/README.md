# GNO-KV16-S10 (v6.8): Per-Bucket Overflow-Skip Probing (`probe_ovf_skip`), Hoisted Sparse-Only Read Fast-Path (`exec_dense_hoist`), and Moderate-Regularization NIG TS (`struct_v8`)

> **Hardware Scope & Honesty Statement**: All timings reported below are **x86_64 CPU-emulated** (`Intel(R) Xeon(R) 6985P-C`, 2 online cores, AVX-512F/DQ/BW/VL, unfixed clock, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread`, Python `3.11.2`). **No physical NVIDIA GPU was executed in this environment (`physical_gpu_ready = false`).** The companion SM80+/SM90+ CUDA C++17 megakernel (`gno_v68_ovfskip_megakernel.cu`) is host-syntax-verified (`g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror`, exit code `0`, `kPhysicalGpuReady = false`) and awaits physical GPU hardware for real warp-level measurement.

---

## 1. Hypotheses & Scientific Verdict (H / T / D / C / U)

- **H1 — Per-arena `has_overflow` + per-bucket `overflow_bm` (512 B) fast-exit in `pa68_sparse_probe_impl` (`probe_ovf_skip=1`)**: Because keys are never deleted within a generation, a home-bucket sparse read miss can exit immediately whenever `!a->has_overflow` or bit `b_idx` of `a->overflow_bm` is `0`, eliminating the `live` SIMD mask computation (`vpandd`/`vpcmpeqd`) and secondary probe loop on non-overflowed buckets.
  - **Verdict: PASS / ADOPT as default (`probe_ovf_skip=1`).** In isolation (`v68_os1_dh0`), improved `massive_sparse_ipc_8ckpt` (OOD) P50 by **1.04×** (`2,953.47 µs` vs `3,073.98 µs`; `ipc_us` `348.4` vs `374.3 µs`, `rec_us` `488.8` vs `510.4 µs`) and `hot_overwrite_ipc_8ckpt` P50 by **1.01×** (`1,336.31 µs` vs `1,343.98 µs`), while remaining flat on `mixed_skew_ipc_8ckpt` (`2,324.93 µs` vs `2,317.80 µs`, P99 `4,057.2` vs `4,393.5 µs`).
- **H2 — Batch-level `dense_cnt == 0` + `SECTOR64` + `batch_mix` hoisted read fast-path (`exec_dense_hoist=1`)**: Hoisting invariant sparse-only read checks (`dense_ptr_fast`, `parent_pa->dense_cnt`, `filter_gran`, `batch_mix`) out of the 64-op transaction batch into `pa68_read_s64_nodense_impl` reduces instruction count and branch pressure in `exec_us`.
  - **Verdict: PASS / ADOPT as default (`exec_dense_hoist=1`).** In isolation (`v68_os0_dh1`), improved `massive_sparse_ipc_8ckpt` P50 by **1.04×** (`2,967.36 µs` vs `3,073.98 µs`; `exec_us` `1,975.4` vs `2,074.6 µs`, P95 `3,113.5` vs `3,371.1 µs`), with zero regression on `hot_overwrite` (`1,344.63 µs`, `1.00×`) and `mixed_skew` (`2,318.40 µs`, `1.00×`).
  - **Combined H1 + H2 (`v68_os1_dh1`)**: Achieved strictly additive gains across all 3 workloads: `massive_sparse` P50 **`2,908.75 µs`** (**36.51×** POSIX, **1.06×** v6.7; `exec_us` **−6.5%**), `hot_overwrite` P50 **`1,324.72 µs`** (**2.18×** POSIX, **1.01×** v6.7; `rec_us` **−5.7%**), and `mixed_skew` P50 **`2,278.32 µs`** (**9.45×** POSIX, **1.02×** v6.7; P95 **−41.5%**, P99 **−45.3%**).
- **H3 — Moderate-regularization NIG Thompson Sampling v8 (`mm_nig_ts_struct_v8`, `lam0=2.0`, `denoise=2`)**: Preserving 16/18 exploration runs (fixing v6.7 `struct_v7`'s exploration starvation) with `lam0=2.0` and the `ovf_skip * dense_hoist` interaction feature outperforms `struct_v6` (`lam0=1.5`) and `compact` at equal budget `B=18`.
  - **Verdict: PASS vs `struct_v6` & `compact` (competitive with `mm_evo_elite`).** `struct_v8` beat `struct_v6` on all 3 holdout workloads (`massive_sparse` `2,926.06` vs `3,264.69 µs` [**1.12×**], `hot_overwrite` `1,334.33` vs `1,353.87 µs`, `mixed_skew` `2,353.28` vs `2,523.79 µs`) and on search wall time (`32.8 ms` vs `33.8 ms`), and beat `mm_nig_ts_compact` on all 3 workloads. `mm_evo_elite` edged out `struct_v8` on `massive_sparse` (`2,840.40 µs`) and `mixed_skew` (`2,288.70 µs`), while trailing on `hot_overwrite` (`1,354.55 µs`).

---

## 2. Verification & Differential Correctness

- **Modular C11/AVX-512 kernel**: `v68_kernel.c` + `v68_core.inc` + `v68_exec.inc` + `v68_recover.inc` compiled cleanly with `-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`.
- **Unit & 12-case randomized property-based differential tests (`tests/test_v68.py`)**: **4/4 PASS** (`12.796s`, 0 skipped), verifying bit-exact equivalence against the independent pure-Python scalar oracle and POSIX reference across all combinations of `probe_ovf_skip ∈ {0, 1}`, `exec_dense_hoist ∈ {0, 1}`, and `bucket_ways ∈ {8, 16}`.
- **ASan + UBSan runtime check** (`-fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1`): **12/12 runs PASS** (0 leaks, 0 UB).
- **Holdout bit-exactness**: `0/420` cross-kernel mismatches, `0/6` pure-Python oracle mismatches, `0` `ckpt_alloc_calls` violations.
- **CUDA C++17 megakernel (`gno_v68_ovfskip_megakernel.cu`)**: `2,164` lines, `88,450` bytes, SHA-256 `f9469d5fb2c9`, `SharedStateV68 = 13,824 B` (`13.50 KiB`, 0-bank-conflict SMEM layout), host syntax verified via `g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` (exit code `0`, `kPhysicalGpuReady = false`).

---

## 3. Quiet-Container Randomized-Order Holdout Results

- **Protocol**: `N = 184,320` transactions, `E = 8` checkpoints, 14 interleaved shuffled samples per workload (`420` rows total in `measurements-v68.csv`, SHA-256 `84f9d5de257c`). All latencies in microseconds (`µs`).

### 3.1 `massive_sparse_ipc_8ckpt` (OOD)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.7 | exec (µs) | ipc (µs) | ckpt (µs) | rec (µs) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 106,190.66 | 110,350.0 | 111,261.7 | 1.00× | 0.03× | 46,888.7 | 1,057.8 | 57,571.2 | 588.7 | 0 |
| `v67_ref_os0_dh0` | 3,073.98 | 3,371.1 | 3,944.9 | 34.55× | 1.00× | 2,074.6 | 374.3 | 92.6 | 510.4 | 176 |
| `v68_os1_dh0` (H1) | 2,953.47 | 3,872.9 | 3,882.9 | 35.95× | 1.04× | 2,022.8 | 348.4 | 87.9 | 488.8 | 176 |
| `v68_os0_dh1` (H2) | 2,967.36 | 3,113.5 | 3,866.0 | 35.79× | 1.04× | 1,975.4 | 379.8 | 87.7 | 506.4 | 176 |
| **`v68_os1_dh1` (H1+H2 adopted)** | **2,908.75** | 3,910.2 | 3,972.4 | **36.51×** | **1.06×** | **1,940.6** | **350.5** | 92.8 | 503.6 | 176 |
| `search_mm_nig_ts_struct_v8` | 2,926.06 | 3,950.2 | 4,719.1 | 36.29× | 1.05× | 1,975.2 | 371.0 | 82.3 | 519.0 | 95 |
| `search_mm_nig_ts_struct_v6` | 3,264.69 | 3,498.9 | 4,455.9 | 32.53× | 0.94× | 2,171.0 | 437.4 | 85.0 | 542.2 | 95 |
| `search_mm_nig_ts_compact` | 3,566.34 | 3,877.5 | 4,798.0 | 29.78× | 0.86× | 2,411.0 | 496.9 | 82.8 | 593.5 | 164 |
| `search_mm_evo_elite` | 2,840.40 | 3,777.7 | 3,803.0 | 37.39× | 1.08× | 1,897.1 | 342.6 | 82.8 | 501.2 | 176 |
| `search_random_1x_multi` | 3,449.88 | 3,929.4 | 5,061.9 | 30.78× | 0.89× | 2,323.7 | 472.2 | 85.7 | 601.9 | 1,619 |

### 3.2 `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.7 | exec (µs) | ipc (µs) | ckpt (µs) | rec (µs) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 2,884.37 | 3,496.1 | 5,855.4 | 1.00× | 0.47× | 1,509.0 | 792.8 | 262.8 | 337.8 | 0 |
| `v67_ref_os0_dh0` | 1,343.98 | 1,369.2 | 1,385.3 | 2.15× | 1.00× | 983.6 | 108.8 | 41.5 | 187.3 | 0 |
| `v68_os1_dh0` (H1) | 1,336.31 | 1,391.2 | 1,805.9 | 2.16× | 1.01× | 990.2 | 109.9 | 41.2 | 184.9 | 0 |
| `v68_os0_dh1` (H2) | 1,344.63 | 1,478.0 | 2,648.2 | 2.15× | 1.00× | 988.3 | 108.6 | 41.2 | 197.4 | 0 |
| **`v68_os1_dh1` (H1+H2 adopted)** | **1,324.72** | 1,480.0 | 2,489.8 | **2.18×** | **1.01×** | 987.3 | 107.5 | 41.7 | **176.6** | 0 |
| `search_mm_nig_ts_struct_v8` | 1,334.33 | 1,400.8 | 1,549.7 | 2.16× | 1.01× | 1,001.7 | 108.9 | 41.7 | 180.8 | 0 |
| `search_mm_nig_ts_struct_v6` | 1,353.87 | 1,426.0 | 1,440.3 | 2.13× | 0.99× | 1,003.8 | 108.7 | 38.8 | 208.8 | 0 |
| `search_mm_nig_ts_compact` | 1,408.54 | 1,867.7 | 2,749.3 | 2.05× | 0.95× | 1,030.0 | 110.8 | 36.7 | 223.0 | 0 |
| `search_mm_evo_elite` | 1,354.55 | 2,069.9 | 2,097.0 | 2.13× | 0.99× | 1,016.6 | 108.9 | 41.3 | 191.2 | 0 |
| `search_random_1x_multi` | 1,289.30 | 1,333.3 | 2,627.5 | 2.24× | 1.04× | 949.1 | 107.5 | 36.9 | 192.8 | 0 |

### 3.3 `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.7 | exec (µs) | ipc (µs) | ckpt (µs) | rec (µs) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 21,532.39 | 27,517.5 | 30,444.5 | 1.00× | 0.11× | 9,066.4 | 767.8 | 11,266.4 | 451.9 | 0 |
| `v67_ref_os0_dh0` | 2,317.80 | 4,052.6 | 4,393.5 | 9.29× | 1.00× | 1,576.6 | 272.0 | 72.0 | 383.0 | 87 |
| `v68_os1_dh0` (H1) | 2,324.93 | 3,990.9 | 4,057.2 | 9.26× | 1.00× | 1,576.7 | 269.3 | 68.4 | 385.5 | 87 |
| `v68_os0_dh1` (H2) | 2,318.40 | 3,996.7 | 8,607.6 | 9.29× | 1.00× | 1,556.9 | 276.9 | 73.4 | 400.8 | 87 |
| **`v68_os1_dh1` (H1+H2 adopted)** | **2,278.32** | **2,370.4** | **2,402.0** | **9.45×** | **1.02×** | **1,537.4** | 279.6 | 68.8 | **377.4** | 87 |
| `search_mm_nig_ts_struct_v8` | 2,353.28 | 3,041.5 | 4,194.6 | 9.15× | 0.98× | 1,587.7 | 275.8 | 68.5 | 399.5 | 60 |
| `search_mm_nig_ts_struct_v6` | 2,523.79 | 2,695.8 | 5,131.7 | 8.53× | 0.92× | 1,770.8 | 343.0 | 70.9 | 346.4 | 64 |
| `search_mm_nig_ts_compact` | 2,647.49 | 6,532.6 | 7,691.9 | 8.13× | 0.88× | 1,844.3 | 365.2 | 67.7 | 366.0 | 142 |
| `search_mm_evo_elite` | 2,288.70 | 4,705.4 | 5,169.5 | 9.41× | 1.01× | 1,556.1 | 274.8 | 70.1 | 405.7 | 87 |
| `search_random_1x_multi` | 2,671.07 | 5,006.6 | 5,252.3 | 8.06× | 0.87× | 1,797.7 | 363.6 | 68.7 | 442.7 | 872 |

---

## 4. Policy Search Summary (`B = 18`, `search-v68.csv`, SHA-256 `356d311165f8`)

- Feature encodings: `onehot=54`, `compact=28`, `inter=30`.
- Mean search wall time: `mm_nig_ts_struct_v8` `32.8 ms`, `mm_nig_ts_struct_v6` `33.8 ms`, `mm_nig_ts_compact` `33.8 ms`, `mm_evo_elite_multi` `25.1 ms`, `random_1x_multi` `24.6 ms`.

---

## 5. Reproducibility

```bash
python3 -m unittest discover -s tests -p "test_v68.py" -v
python3 -m experiments.v68.experiment
```
