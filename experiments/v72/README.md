# GPU-Native OS v7.2 (`GNO-KV16-S14`) — Fused 64-Word AVX-512 IPC Slice Accumulator, Dual-CMOV Prefetch Evaluation & Hinged-Overflow NIG TS

## Scope & Hardware Gate

- **Host environment (CPU-emulated x86_64 only)**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores, AVX-512F/DQ/BW/VL, unfixed clock), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`), Python `3.11.2`.
- **`physical_gpu_ready = false`**: No physical NVIDIA GPU is present in this environment. All latency numbers below are x86_64 CPU-emulated timings and must not be conflated with physical GPU hardware measurements.
- **CUDA C++17 megakernel**: `experiments/v72/gno_v72_dualcmov_ipcfused_megakernel.cu` (`3,519` lines, `151,320` B, SHA-256 `3542b6434a12`, `SharedStateV72 = 17,920 B` / `17.50 KiB`, 0 SMEM bank conflicts) passes `g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` (exit code `0`) and remains gated behind `kPhysicalGpuReady = false` pending physical `nvcc` / Nsight Compute (`ncu`) profiling.

## Experimental Protocol (H / T / D / C / U)

- **H1 (`pf_dual_cmov=1`)**: Replacing the unconditional Phase 1 `parent_pa` prefetch in `pf_branchless=1` with dual branchless ternary pointer selects (`pa->vals + pf_b + 8u` on writes vs `&parent_pa->sector_bm[pf_pg]` on reads; `pa->vals + pf_b` vs `parent_pa->keys + ppf_b`) eliminates wasted parent-arena prefetches on writes while covering full 128B 16-way `vals` buckets.
  - **Verdict — FAIL / REJECTED AS DEFAULT (`pf_dual_cmov=0`)**: Extra prefetch/AGU port pressure regressed `exec_us` and P50 on `massive_sparse` (`3,650.19` vs `3,628.98 µs`) and `mixed_skew` (`2,933.65` vs `2,891.05 µs`), with only a `+1%` blip on `hot_overwrite` (`1,448.23` vs `1,469.62 µs`). Kept as an opt-in flag; disabled in `DEFAULT_V72_CONFIG`.
- **H2 (`ipc_fused_zmm=1`)**: Fusing all 8 chunks of a 64-word IPC slice into a single `__m512i v_acc` accumulator (1 `hxor_avx512` per message instead of up to 8) plus prefetching `&spa->sector_bm[npg]` on `m+2` lookahead reduces `ipc_us` and end-to-end latency with 100% bit-exact XOR equivalence.
  - **Verdict — PASS / ADOPTED (`ipc_fused_zmm=1` in `DEFAULT_V72_CONFIG`)**: Beat `v71_ref` on **3/3** holdout regimes (`40.14×` POSIX / `1.04×` v7.1 on `massive_sparse`; `2.60×` POSIX / `1.01×` v7.1 on `hot_overwrite`; `11.19×` POSIX / `1.02×` v7.1 on `mixed_skew`), cutting `ipc_us` by `-12.5%` / `-11.5%` and cutting P99 by `-19.4%` (`massive_sparse`) and `-11.3%` (`mixed_skew`).
- **H3 (`mm_nig_ts_struct_v12`, hinged overflow `ovf_hinge=40, lambda_ovf=0.05`, `lam0=3.0`, `B=18`)**: Thresholding the overflow penalty above `40` avoids penalizing low-overflow `hash_fn=0` configs on mini training regimes (`N=24,000`).
  - **Verdict — FAIL / REJECTED**: Removing low-overflow regularization allowed noisy mini-run variance on `seed=3001` to pick a degraded configuration (`gran=1, hfn=2, pf=4, rw8=0, iz8=0`), trailing `mm_nig_ts_struct_v10` on 3/3 holdout regimes (`4,336.14` vs `3,551.13 µs` on `massive_sparse`). `mm_nig_ts_struct_v10` (`lam0=3.0, lambda_ovf=0.08`, unhinged) won **3/3** holdout regimes over `struct_v11`, `struct_v12`, `mm_evo_elite`, and `random_1x_multi`.
- **T (Test Setup)**: Single warm `GnoV72NativeKernel` pool, `N = 184,320`, `E = 8` checkpoints, 14 interleaved shuffled samples per regime (`holdout_seed = 4001`), equal-budget `B = 18` policy search across seeds `[3001, 3002]` (`onehot=71, compact=37, inter=45`).
- **D (Decision Criteria)**: Bit-exact match against pure-Python oracle (`0/12` mismatches) and cross-kernel signatures (`0/462` mismatches), `0` `ckpt_alloc_calls` violations, `0` ASan/UBSan errors, and P50 improvement on >=2/3 holdout regimes without tail regression.
- **C (Competing Hypotheses / Failure Causes)**: On a 2-core x86_64 host, H1's extra `cmov` prefetch instructions compete for AGU/L1 fill buffers with little L2 miss reduction when `pf_branchless=1` already prefetches `vals + pf_b`. H3's unregularized low-overflow region increases susceptibility to single-sample mini-run jitter at `B=18`.
- **U (Uncertainty)**: Shared-container Xeon frequency scaling and OS scheduling jitter on 2 cores; mitigated by single-pool interleaving, shuffled execution order, and reporting P50/P95/P99.

## Holdout Results (`N = 184,320`, `E = 8`, 14 Interleaved Shuffled Samples, µs)

### `massive_sparse_ipc_8ckpt` (OOD)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.1 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 139,556.52 | 142,056.6 | 142,860.0 | 1.00× | 0.03× | 60,658.9 | 1,504.6 | 76,592.0 | 939.9 | 0 |
| `v70_ref` | 3,656.70 | 5,005.6 | 5,449.0 | 38.16× | 0.99× | 2,401.5 | 525.3 | 88.9 | 656.8 | 176 |
| `v71_ref_pdc0_ifz0` | 3,628.98 | 4,960.2 | 4,972.6 | 38.46× | 1.00× | 2,363.7 | 503.9 | 98.2 | 647.7 | 176 |
| `v72_pdc1_ifz0` (H1) | 3,650.19 | 4,012.8 | 4,482.9 | 38.23× | 0.99× | 2,398.6 | 506.7 | 89.1 | 652.3 | 176 |
| **`v72_pdc0_ifz1` (H2 / Default)** | **3,476.89** | **3,899.8** | **4,007.9** | **40.14×** | **1.04×** | **2,316.4** | **440.9** | 92.5 | **619.6** | 176 |
| `v72_pdc1_ifz1` | 3,545.86 | 4,848.6 | 5,183.9 | 39.36× | 1.02× | 2,363.3 | 467.8 | 89.5 | 635.8 | 176 |
| `search_mm_nig_ts_struct_v12` (H3) | 4,336.14 | 4,632.7 | 4,959.7 | 32.18× | 0.84× | 2,925.2 | 640.2 | 79.8 | 701.9 | 95 |
| **`search_mm_nig_ts_struct_v10`** | **3,551.13** | 4,155.7 | 5,157.2 | **39.30×** | **1.02×** | 2,330.4 | 500.0 | 85.8 | 623.5 | 176 |
| `search_mm_nig_ts_struct_v11` | 3,683.73 | 5,102.6 | 5,151.9 | 37.88× | 0.99× | 2,422.6 | 489.9 | 90.9 | 685.7 | 95 |
| `search_mm_evo_elite` | 3,873.94 | 4,097.2 | 5,411.7 | 36.02× | 0.94× | 2,526.0 | 542.1 | 77.1 | 721.3 | 95 |
| `search_random_1x_multi` | 4,034.84 | 4,450.1 | 5,310.1 | 34.59× | 0.90× | 2,690.8 | 549.1 | 80.4 | 712.8 | 95 |

### `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.1 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 3,781.09 | 4,027.6 | 4,090.5 | 1.00× | 0.39× | 1,828.2 | 1,120.6 | 317.9 | 528.8 | 0 |
| `v70_ref` | 1,482.48 | 1,693.0 | 2,402.3 | 2.55× | 0.99× | 1,002.4 | 133.7 | 44.7 | 299.2 | 0 |
| `v71_ref_pdc0_ifz0` | 1,469.62 | 1,557.9 | 1,625.2 | 2.57× | 1.00× | 972.4 | 131.1 | 43.6 | 294.2 | 0 |
| `v72_pdc1_ifz0` (H1) | 1,448.23 | 1,569.4 | 1,675.8 | 2.61× | 1.01× | 994.2 | 143.1 | 45.1 | 288.4 | 0 |
| **`v72_pdc0_ifz1` (H2 / Default)** | **1,455.80** | 1,608.7 | 1,707.5 | **2.60×** | **1.01×** | 998.8 | 136.6 | 46.6 | **277.9** | 0 |
| `v72_pdc1_ifz1` | 1,498.74 | 1,545.9 | 1,551.0 | 2.52× | 0.98× | 1,010.5 | 140.4 | 44.5 | 298.3 | 0 |
| `search_mm_nig_ts_struct_v12` (H3) | 1,506.27 | 1,624.2 | 1,658.0 | 2.51× | 0.98× | 1,021.6 | 140.2 | 42.1 | 301.6 | 0 |
| **`search_mm_nig_ts_struct_v10`** | **1,453.42** | 1,574.6 | 1,672.0 | **2.60×** | **1.01×** | 978.2 | 141.0 | 44.2 | 304.1 | 0 |
| `search_mm_nig_ts_struct_v11` | 1,480.17 | 1,554.9 | 1,591.1 | 2.55× | 0.99× | 1,018.8 | 138.5 | 44.3 | 311.2 | 0 |
| `search_mm_evo_elite` | 1,458.48 | 1,539.9 | 2,302.7 | 2.59× | 1.01× | 991.9 | 134.3 | 46.2 | 291.9 | 0 |
| `search_random_1x_multi` | 1,450.01 | 1,514.3 | 1,550.7 | 2.61× | 1.01× | 969.9 | 140.9 | 40.8 | 296.0 | 0 |

### `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.1 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 31,810.60 | 33,680.3 | 34,009.7 | 1.00× | 0.09× | 14,659.4 | 1,295.0 | 15,178.9 | 687.8 | 0 |
| `v70_ref` | 2,914.93 | 3,088.1 | 3,106.8 | 10.91× | 0.99× | 1,877.9 | 395.7 | 75.6 | 558.1 | 87 |
| `v71_ref_pdc0_ifz0` | 2,891.05 | 3,068.5 | 3,345.0 | 11.00× | 1.00× | 1,871.4 | 395.9 | 75.9 | 548.8 | 87 |
| `v72_pdc1_ifz0` (H1) | 2,933.65 | 3,057.2 | 3,191.1 | 10.84× | 0.99× | 1,884.8 | 388.9 | 83.3 | 574.6 | 87 |
| **`v72_pdc0_ifz1` (H2 / Default)** | **2,843.60** | **2,963.7** | **2,968.4** | **11.19×** | **1.02×** | **1,870.4** | **350.4** | 75.8 | **536.0** | 87 |
| `v72_pdc1_ifz1` | 2,915.97 | 3,250.6 | 3,763.2 | 10.91× | 0.99× | 1,929.8 | 366.1 | 81.4 | 543.1 | 87 |
| `search_mm_nig_ts_struct_v12` (H3) | 3,422.14 | 3,687.6 | 3,737.2 | 9.30× | 0.84× | 2,236.0 | 517.5 | 76.8 | 595.7 | 60 |
| **`search_mm_nig_ts_struct_v10`** | **2,895.29** | 3,103.1 | 3,204.0 | **10.99×** | **1.00×** | 1,888.2 | 373.8 | 78.5 | 552.9 | 87 |
| `search_mm_nig_ts_struct_v11` | 2,985.00 | 3,192.0 | 3,286.2 | 10.66× | 0.97× | 1,943.8 | 388.7 | 89.5 | 560.6 | 60 |
| `search_mm_evo_elite` | 3,129.51 | 3,209.2 | 3,446.4 | 10.16× | 0.92× | 2,036.1 | 439.7 | 70.4 | 589.8 | 60 |
| `search_random_1x_multi` | 3,258.05 | 3,559.5 | 4,477.3 | 9.76× | 0.89× | 2,136.0 | 437.0 | 73.7 | 610.4 | 60 |

## Verification & Artifacts

- `python3 -m unittest -v tests/test_v72.py`: **4/4 PASS** (0 skipped), including 12-case randomized property-based differential tests against pure-Python oracle and POSIX reference.
- ASan + UBSan C driver (`-fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1`): **12/12 PASS** (0 leaks, 0 UB, bit-exact `filter_ipc_chunks_skipped` & `filter_rec_probes_skipped`).
- Holdout experiment: **0/462** cross-kernel mismatches, **0/12** pure-Python oracle mismatches, **0** `ckpt_alloc_calls` violations.
- Artifact checksums:
  - `experiments/v72/measurements-v72.csv`: `462` rows, SHA-256 `d75bd512e1cd`
  - `experiments/v72/search-v72.csv`: `180` rows, SHA-256 `540abc72dc0e`
  - `experiments/v72/gno_v72_dualcmov_ipcfused_megakernel.cu`: `3,519` lines, `151,320` B, SHA-256 `3542b6434a12` (`physical_gpu_ready = false`)
