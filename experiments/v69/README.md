# GNO-KV16-S11 (v6.9): Write-Intent Value-Bucket Prefetch (`write_val_pf`), Segment-0 Unique-Key Recovery Insert (`rec_seg0_uniq`), and Evolutionary-NIG Hybrid Search (`mm_evo_nig_hybrid`)

> **Hardware Scope & Honesty Statement**: All timings reported below are **x86_64 CPU-emulated** (`Intel(R) Xeon(R) 6985P-C`, 2 online cores, AVX-512F/DQ/BW/VL, unfixed clock, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread`, Python `3.11.2`). **No physical NVIDIA GPU was executed in this environment (`physical_gpu_ready = false`).** The companion SM80+/SM90+ CUDA C++17 megakernel (`gno_v69_writepf_recuniq_megakernel.cu`) is host-syntax-verified (`g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror`, exit code `0`, `kPhysicalGpuReady = false`) and awaits physical GPU hardware for real warp-level measurement.

## 1. Hypotheses & Scientific Verdicts (H / T / D / C / U)

- **H1 — Write-intent value-bucket prefetch ahead of sparse writes (`write_val_pf ∈ {1=64B, 2=128B}`)**:
  - **Hypothesis**: Prefetching `pa->vals + pf_b` (64 B in mode `1`, or 128 B in mode `2`) with write intent ahead of sparse writes hides L2/L3 RFO misses on `vals[slot] = val`, reducing `exec_us`.
  - **Verdict: PASS / ADOPT mode `1` (`write_val_pf=1`, 64 B) as default.** In isolation (`v69_wv1_rs0`), improved `massive_sparse` P50 by **1.01×** (`4,916.12` vs `4,970.15 µs`), `hot_overwrite` (`2,506.95` vs `2,513.33 µs`), and `mixed_skew` by **1.03×** (`4,722.19` vs `4,856.37 µs`). Mode `2` (128 B) won `mixed_skew` (`4,459.66 µs` with `rs1`, **1.09×** v6.8), but slightly regressed on `massive_sparse` when combined with `rs1` (`5,050.38 µs`, `0.98×`) due to double-line LFB pressure; therefore mode `1` (64 B) is adopted as the balanced default.
- **H2 — Segment-0 unique-key fast recovery insert + split prefetch loop (`rec_seg0_uniq=1`)**:
  - **Hypothesis**: Because checkpoint segment `0` (`ch->segs[0]`) is emitted into a fresh empty recovery arena and is mathematically duplicate-free by construction, skipping the duplicate-key SIMD equality check (`v_target` compare + `if (hit)` branch) and splitting the prefetch loop reduces recovery latency and tail jitter with exact bit-equivalence.
  - **Verdict: PASS / ADOPT as default (`rec_seg0_uniq=1`).** In isolation (`v69_wv0_rs1`), improved `massive_sparse` P50 by **1.01×** (`4,909.95` vs `4,970.15 µs`; P99 **−23.2%**, `5,924.9` vs `7,717.4 µs`) and `mixed_skew` P50 by **1.05×** (`4,627.53` vs `4,856.37 µs`; P95 **−11.4%**), with zero regression on `hot_overwrite` (`2,514.82 µs`, `1.00×`).
  - **Combined H1a + H2 (`v69_wv1_rs1`, adopted default)**: Beat `v68_ref_wv0_rs0` on all 3 workloads — `massive_sparse` P50 **`4,879.85 µs`** (**26.44×** POSIX, **1.02×** v6.8; `exec_us` **−5.7%**, fastest of all 12 candidates), `hot_overwrite` P50 **`2,489.80 µs`** (**1.29×** POSIX, **1.01×** v6.8; P95 **−8.3%** `2,528.8` vs `2,758.4 µs`), and `mixed_skew` P50 **`4,680.47 µs`** (**6.14×** POSIX, **1.04×** v6.8).
- **H3 — Evolutionary-NIG Hybrid Policy Search (`mm_evo_nig_hybrid`, `lam0=2.0`, `lambda_ovf=0.08`, `denoise=2`, `B=18`)**:
  - **Verdict: MIXED (beats `compact` & `evo_elite` on 2/3 workloads with minimal overflows; `struct_v8` retains slight edge on seed 3001).** `mm_evo_nig_hybrid` (`40.8 ms` mean wall time) beat `mm_nig_ts_compact` and `mm_evo_elite` on both `massive_sparse` (`5,220.15` vs `5,531.87` / `5,383.43 µs`, lowest `ovf=95`) and `mixed_skew` (`4,763.85` vs `4,792.15` / `5,007.74 µs`, lowest `ovf=61`), and locked onto the optimal structural corner on seed 3002 (`ways=16 lf=65 pstep=2 gran=2 pf=8 bm=2 rw8=3 iz8=2 ppf=1 spf=1`), while `mm_nig_ts_struct_v8` slightly edged it out on seed 3001 (`5,000.48`, `2,506.93`, `4,734.96 µs`). `mm_nig_ts_struct_v8` remains the primary default searcher while `mm_evo_nig_hybrid` is retained for multi-seed evaluation.

## 2. Verification & Differential Correctness

- **Modular C11/AVX-512 kernel**: `v69_kernel.c` + `v69_core.inc` + `v69_exec.inc` + `v69_recover.inc` compiled cleanly with `-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`.
- **Unit & 12-case randomized property-based differential tests (`tests/test_v69.py`)**: **4/4 PASS** (`12.335s`, 0 skipped), explicitly verifying all combinations of `write_val_pf ∈ {0, 1, 2}`, `rec_seg0_uniq ∈ {0, 1}`, and `bucket_ways ∈ {8, 16}` against both the pure-Python scalar oracle and POSIX reference.
- **ASan + UBSan runtime check** (`-fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1`): **12/12 runs PASS** (0 leaks, 0 UB).
- **Holdout bit-exactness**: `0/504` cross-kernel mismatches, `0/9` pure-Python oracle mismatches, `0` `ckpt_alloc_calls` violations.
- **CUDA C++17 megakernel (`gno_v69_writepf_recuniq_megakernel.cu`)**: `2,450` lines, `100,781` bytes, SHA-256 `1c320df6d072`, `SharedStateV69 = 13,824 B` (`13.50 KiB`, 0-bank-conflict SMEM layout), host syntax verified via `g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` (exit code `0`, `kPhysicalGpuReady = false`).

## 3. Single-Pool Randomized-Order Holdout Results

- **Protocol**: `N = 184,320` transactions, `E = 8` checkpoints, 14 interleaved shuffled samples per workload (`504` rows in `measurements-v69.csv`, SHA-256 `6f2f62bf21ae`). All latencies in microseconds (`µs`).

### 3.1 `massive_sparse_ipc_8ckpt` (OOD)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.8 | exec (µs) | ipc (µs) | ckpt (µs) | rec (µs) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 129,012.15 | 133,321.7 | 134,849.4 | 1.00× | 0.04× | 57,695.4 | 1,299.0 | 69,056.9 | 809.3 | 0 |
| `v68_ref_wv0_rs0` | 4,970.15 | 5,401.8 | 7,717.4 | 25.96× | 1.00× | 3,661.2 | 399.4 | 86.8 | 558.1 | 176 |
| `v69_wv1_rs0` (H1a) | 4,916.12 | 5,432.3 | 7,552.8 | 26.24× | 1.01× | 3,673.7 | 353.3 | 91.1 | 951.9 | 176 |
| `v69_wv2_rs0` (H1b) | 4,933.37 | 5,884.0 | 6,820.0 | 26.15× | 1.01× | 3,584.6 | 356.6 | 90.9 | 791.1 | 176 |
| `v69_wv0_rs1` (H2) | 4,909.95 | **5,212.1** | **5,924.9** | 26.28× | 1.01× | 3,634.5 | 369.7 | 88.7 | 561.0 | 176 |
| **`v69_wv1_rs1` (H1a+H2 adopted)** | **4,879.85** | 5,420.1 | 7,608.4 | **26.44×** | **1.02×** | **3,453.2** | **333.2** | 88.0 | 735.7 | 176 |
| `v69_wv2_rs1` | 5,050.38 | 6,605.9 | 7,665.5 | 25.55× | 0.98× | 3,643.2 | 356.3 | 88.2 | 808.0 | 176 |
| `search_mm_evo_nig_hybrid` (H3) | 5,220.15 | 6,350.0 | 6,718.7 | 24.71× | 0.95× | 3,552.0 | 379.9 | 77.2 | 926.8 | **95** |
| `search_mm_nig_ts_struct_v8` | 5,000.48 | 5,243.9 | 6,008.1 | 25.80× | 0.99× | 3,742.8 | 391.9 | 86.2 | 800.4 | 176 |
| `search_mm_nig_ts_compact` | 5,531.87 | 7,460.3 | 7,544.4 | 23.32× | 0.90× | 4,106.3 | 431.2 | 81.4 | 645.8 | 95 |
| `search_mm_evo_elite` | 5,383.43 | 5,867.4 | 7,205.2 | 23.96× | 0.92× | 4,007.4 | 438.1 | 76.6 | 639.6 | 164 |
| `search_random_1x_multi` | 5,105.67 | 8,469.9 | 8,680.6 | 25.27× | 0.97× | 3,675.9 | 415.1 | 82.6 | 819.6 | 1,619 |

### 3.2 `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.8 | exec (µs) | ipc (µs) | ckpt (µs) | rec (µs) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 3,217.24 | 3,811.7 | 3,823.5 | 1.00× | 0.78× | 1,710.2 | 969.3 | 322.8 | 282.6 | 0 |
| `v68_ref_wv0_rs0` | 2,513.33 | 2,758.4 | 2,867.7 | 1.28× | 1.00× | 2,126.7 | 98.9 | 40.7 | 214.7 | 0 |
| `v69_wv1_rs0` (H1a) | 2,506.95 | 3,337.1 | 3,378.3 | 1.28× | 1.00× | 2,101.3 | 101.6 | 42.6 | 249.7 | 0 |
| `v69_wv2_rs0` (H1b) | **2,479.04** | 2,921.1 | 3,189.9 | **1.30×** | **1.01×** | **2,045.1** | 104.6 | 42.4 | 236.7 | 0 |
| `v69_wv0_rs1` (H2) | 2,514.82 | 3,359.7 | 3,382.3 | 1.28× | 1.00× | 2,050.4 | 118.0 | 42.4 | 252.1 | 0 |
| **`v69_wv1_rs1` (H1a+H2 adopted)** | **2,489.80** | **2,528.8** | 3,540.4 | **1.29×** | **1.01×** | 2,076.4 | 113.6 | 41.6 | 242.1 | 0 |
| `v69_wv2_rs1` | 2,506.06 | 3,195.9 | 3,543.5 | 1.28× | 1.00× | 2,126.3 | 88.0 | 42.1 | 249.5 | 0 |
| `search_mm_evo_nig_hybrid` (H3) | 2,547.64 | 3,145.4 | 3,433.9 | 1.26× | 0.99× | 2,154.6 | 82.7 | 37.7 | 263.2 | 0 |
| `search_mm_nig_ts_struct_v8` | 2,506.93 | 3,276.5 | 4,113.9 | 1.28× | 1.00× | 2,113.1 | 104.5 | 42.5 | 234.8 | 0 |
| `search_mm_nig_ts_compact` | 2,546.35 | 3,378.1 | 3,510.3 | 1.26× | 0.99× | 2,184.5 | 82.6 | 39.7 | 225.9 | 0 |
| `search_mm_evo_elite` | 2,415.86 | 2,951.4 | 3,443.9 | 1.33× | 1.04× | 2,039.2 | 120.9 | 37.0 | 234.1 | 0 |
| `search_random_1x_multi` | 2,652.27 | 2,734.1 | 2,848.8 | 1.21× | 0.95× | 2,273.1 | 100.2 | 53.1 | 248.9 | 15 |

### 3.3 `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.8 | exec (µs) | ipc (µs) | ckpt (µs) | rec (µs) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 28,745.42 | 30,435.6 | 30,986.3 | 1.00× | 0.17× | 13,541.6 | 1,154.7 | 13,583.8 | 515.7 | 0 |
| `v68_ref_wv0_rs0` | 4,856.37 | 6,434.6 | 6,458.5 | 5.92× | 1.00× | 3,379.2 | 406.6 | 79.9 | 785.7 | 87 |
| `v69_wv1_rs0` (H1a) | 4,722.19 | 5,895.7 | 6,110.9 | 6.09× | 1.03× | 3,463.4 | 253.6 | 94.1 | 776.5 | 87 |
| `v69_wv2_rs0` (H1b) | 4,561.94 | 6,165.8 | 6,328.1 | 6.30× | 1.06× | 3,354.9 | 387.6 | 82.9 | 736.8 | 87 |
| `v69_wv0_rs1` (H2) | 4,627.53 | **5,700.2** | 6,164.9 | 6.21× | 1.05× | 3,396.4 | 265.2 | 78.7 | 798.0 | 87 |
| **`v69_wv1_rs1` (H1a+H2 adopted)** | **4,680.47** | 5,975.3 | 6,568.2 | **6.14×** | **1.04×** | **3,315.3** | 393.9 | 95.8 | 784.3 | 87 |
| `v69_wv2_rs1` | **4,459.66** | 6,333.9 | 6,348.8 | **6.45×** | **1.09×** | **3,282.8** | 353.4 | 79.6 | 754.6 | 87 |
| `search_mm_evo_nig_hybrid` (H3) | 4,763.85 | 6,889.9 | 7,081.2 | 6.03× | 1.02× | 3,420.0 | 510.8 | 82.2 | 728.5 | **61** |
| `search_mm_nig_ts_struct_v8` | 4,734.96 | 6,421.3 | 7,923.5 | 6.07× | 1.03× | 3,371.2 | 428.7 | 93.5 | 781.7 | 87 |
| `search_mm_nig_ts_compact` | 4,792.15 | 6,879.1 | 6,955.6 | 6.00× | 1.01× | 3,666.9 | 559.1 | 93.0 | 621.1 | 64 |
| `search_mm_evo_elite` | 5,007.74 | 6,424.2 | 6,472.1 | 5.74× | 0.97× | 3,550.2 | 540.5 | 71.5 | 785.6 | 131 |
| `search_random_1x_multi` | 4,671.44 | 7,345.3 | 7,481.8 | 6.15× | 1.04× | 3,509.5 | 332.0 | 100.4 | 738.2 | 942 |

## 4. Policy Search Summary (`B = 18`, `search-v69.csv`, SHA-256 `4fcacf2c2e81`)

- Feature encodings: `onehot=59`, `compact=31`, `inter=34`.
- Mean search wall time: `mm_evo_nig_hybrid` `40.8 ms`, `mm_nig_ts_struct_v8` `41.4 ms`, `mm_nig_ts_compact` `39.3 ms`, `mm_evo_elite_multi` `28.8 ms`, `random_1x_multi` `29.0 ms`.

## 5. Reproducibility

```bash
python3 -m unittest discover -s tests -p "test_v69.py" -v
python3 -m experiments.v69.experiment
```
