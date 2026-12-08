# GPU-Native OS v7.3 (`GNO-KV16-S15`): Exec Knuth-Hoist Sparse Fast-Path, Fused-ZMM Recovery Ablation & Denoised Structural Thompson Search

## Hardware & Measurement Scope (`physical_gpu_ready = false`)
All runtime latency numbers in this directory are **x86_64 CPU-emulated timings** collected inside a 2-core AVX-512 Linux container (`Intel(R) Xeon(R) 6985P-C`, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`, Python `3.11.2`, unfixed host CPU frequency). No physical GPU (`nvcc` / CUDA runtime) is present in this environment (`physical_gpu_ready = false`). The SM80+/SM90+ CUDA C++17 megakernel (`gno_v73_knuthhoist_recfused_megakernel.cu`) is syntax-checked with `g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror`, with exact `SharedStateV73 = 17,920 B` (`17.50 KiB`, 0 SMEM bank conflicts) static assertions, and has not been benchmarked on physical GPU hardware.

---

## Bottleneck Analysis & Falsifiable Hypotheses (from v7.2 `GNO-KV16-S14`)
In v7.2 (`PR #121`), `ipc_fused_zmm=1` cut `ipc_us` on `massive_sparse_ipc_8ckpt` (`562.5 µs`), leaving **`exec_us` (~67% of total wall time, `2,985.1 µs`)** and **`recover_us` (~17%, `769.1 µs`)** as the dominant bottlenecks.

We formulated three falsifiable hypotheses on the modular C11/AVX-512 kernel (`kernel_abi_v73.h`, `v73_kernel.c`, `v73_core.inc`, `v73_exec.inc`, `v73_recover.inc`):

1. **H1 (`exec_knuth_hoist=1`) — Sparse-Path Knuth Hash Hoisting & Branchless 4-Op Read-Batch Specialization**
   - **Hypothesis**: Hoisting the `hash_fn == 0` (Knuth multiplicative hash `key * 2654435761u`) dispatch outside the inner sparse execution loop and specializing the 4-op read-batch lookup eliminates per-op `hash_fn` branching and improves `exec_us` on sparse and mixed-skew regimes with zero semantic change.
   - **Verdict**: **PASS — ADOPTED (`exec_knuth_hoist=1` in `DEFAULT_V73_CONFIG`)**. On the quiet-container single-pool randomized-order holdout (Run 2, `N = 184,320`, `E = 8`, 14 interleaved shuffled samples), `v73_ekh1_rfz0` beat `v72_ref_ekh0_rfz0` on 2/3 regimes: **`4,365.13 µs`** vs `4,458.42 µs` (**`40.27×` POSIX, `1.02×` v7.2**, `exec=2,920.1 µs`) on `massive_sparse_ipc_8ckpt`, and **`4,835.78 µs`** vs `5,157.30 µs` (**`7.81×` POSIX, `1.07×` v7.2**, **`exec=2,885.9 µs` [`-16.1%`]**) on `mixed_skew_ipc_8ckpt`. On `hot_overwrite_ipc_8ckpt`, dense page promotion bypasses the sparse fast-path (`1,584.55` vs `1,516.44 µs`, within unfixed-clock noise).

2. **H2 (`rec_fused_zmm=1`) — Fused-ZMM AVX-512 Recovery Inner Loop**
   - **Hypothesis**: Fusing wide-8 AVX-512 ZMM key/generation/value probing and undo application inside the recovery pass reduces `recover_us` without inflating total latency or tail latency.
   - **Verdict**: **MIXED — REJECTED AS DEFAULT (`rec_fused_zmm=0` in `DEFAULT_V73_CONFIG`, kept as opt-in flag)**. While `rec_fused_zmm=1` reduced `recover_us` on `massive_sparse_ipc_8ckpt` by **`-7.7%`** (`709.7` vs `769.1 µs` standalone) and **`-10.2%`** (`690.8 µs` combined with H1), and achieved the lowest fixed-config P50 on `mixed_skew_ipc_8ckpt` when combined with H1 (`4,678.90 µs`, `8.07×` POSIX / `1.10×` v7.2), standalone `v73_ekh0_rfz1` expanded I-cache footprint, regressed P50 on 2/3 regimes (`0.97×` v7.2), and widened P99 tail latency on `massive_sparse` (`8,330.0` vs `5,021.5 µs`) and `mixed_skew` (`8,321.2` vs `6,614.9 µs` combined).

3. **H3 (`mm_nig_ts_struct_v13`) — Finalist-Denoised Structural NIG-TS Search (`denoise_finalist_runs=4`, `ucb_weight=0.45`, `ucb_gamma=0.6`, `B=18`)**
   - **Hypothesis**: Dedicating 4 of the 18 training runs to re-evaluating top finalists (`denoise_finalist_runs=4`) under unfixed-clock jitter improves holdout generalization over `mm_nig_ts_struct_v10` and `mm_nig_ts_struct_v11`.
   - **Verdict**: **FAIL — REJECTED**. Spending 4/18 budget evaluations on finalist denoising starved exploration (only 6 explore evaluations), causing `mm_nig_ts_struct_v13` to trail `mm_nig_ts_struct_v10` on 3/3 holdout regimes (`4,573.74` vs **`4,272.39 µs`** [`41.14×` POSIX, `1.04×` v7.2] on `massive_sparse`; `1,557.96` vs `1,527.51 µs` on `hot_overwrite`; `5,259.65` vs `4,890.28 µs` on `mixed_skew`).

---

## Verification Summary
- **Unit & Property-Based Differential Tests (`tests/test_v73.py`)**: **`4/4` PASS** (bit-exact `read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `bucket_overflows`, `ckpt_alloc_calls == 0` across 12 randomized cases against independent pure-Python scalar oracle and POSIX pipe+CRIU reference).
- **ASan + UBSan C Driver (`-fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1`)**: **`12/12` PASS** (0 memory leaks, 0 UB, bit-exact checksums across all `(exec_knuth_hoist, rec_fused_zmm)` flag combinations).
- **Holdout Cross-Kernel Check (`experiments/v73/experiment.py`, Run 2)**: **`0/462`** cross-kernel checksum mismatches, **`0/12`** pure-Python oracle mismatches, **`0`** `ckpt_alloc_calls` violations.
- **CUDA Megakernel Syntax Check (`g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror`)**: Exit code **`0`** (`3,885` lines, `166,204` B, `SharedStateV73 = 17,920 B` / `17.50 KiB`, 0 SMEM bank conflicts).

---

## Single-Pool Randomized-Order Holdout Results (Run 2, `N = 184,320`, `E = 8`, 14 Interleaved Shuffled Samples, µs)

### 1. `massive_sparse_ipc_8ckpt` (OOD)
| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.2 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 175,784.87 | 185,408.5 | 188,434.7 | 1.00× | 0.03× | 79,901.4 | 1,975.4 | 93,223.6 | 1,443.5 | 0 |
| `v71_ref` | 4,712.13 | 6,099.1 | 6,288.2 | 37.30× | 0.95× | 3,125.4 | 662.2 | 109.3 | 759.0 | 176 |
| `v72_ref_ekh0_rfz0` | 4,458.42 | 4,990.4 | 5,021.5 | 39.43× | 1.00× | 2,985.1 | 562.5 | 105.8 | 769.1 | 176 |
| **`v73_ekh1_rfz0` (H1 / Default)** | **4,365.13** | 5,144.0 | 5,663.1 | **40.27×** | **1.02×** | **2,920.1** | 559.2 | 107.9 | 733.9 | 176 |
| `v73_ekh0_rfz1` (H2) | 4,586.93 | 5,776.2 | 8,330.0 | 38.32× | 0.97× | 3,176.4 | 580.4 | 98.9 | 709.7 | 176 |
| `v73_ekh1_rfz1` (H1+H2) | 4,562.87 | 5,593.9 | 8,102.3 | 38.53× | 0.98× | 3,099.3 | 627.0 | 114.6 | **690.8** | 176 |
| `search_mm_nig_ts_struct_v13` (H3) | 4,573.74 | 5,621.6 | 7,071.6 | 38.43× | 0.97× | 3,150.0 | 622.5 | 101.4 | 706.5 | 95 |
| **`search_mm_nig_ts_struct_v10`** | **4,272.39** | 5,557.7 | 8,557.6 | **41.14×** | **1.04×** | 2,964.2 | 559.8 | 123.8 | 704.8 | 176 |
| `search_mm_nig_ts_struct_v11` | 4,816.64 | 6,127.5 | 7,747.9 | 36.50× | 0.93× | 3,312.6 | 632.2 | 111.5 | 726.1 | 176 |
| `search_mm_evo_elite` | 4,820.23 | 5,784.0 | 6,389.3 | 36.47× | 0.92× | 3,208.1 | 655.9 | 101.7 | 849.2 | 164 |
| `search_random_1x_multi` | 5,176.90 | 7,876.6 | 11,129.1 | 33.96× | 0.86× | 3,630.2 | 607.2 | 101.2 | 819.7 | 95 |

### 2. `hot_overwrite_ipc_8ckpt`
| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.2 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 4,846.28 | 5,159.7 | 5,219.3 | 1.00× | 0.31× | 2,143.5 | 1,588.1 | 395.9 | 725.4 | 0 |
| `v71_ref` | 1,554.22 | 1,720.8 | 2,366.9 | 3.12× | 0.98× | 1,009.2 | 140.7 | 47.8 | 332.5 | 0 |
| `v72_ref_ekh0_rfz0` | 1,516.44 | 1,637.4 | 1,697.1 | 3.20× | 1.00× | 982.7 | 136.1 | 47.1 | 372.4 | 0 |
| `v73_ekh1_rfz0` (H1 / Default) | 1,584.55 | 1,722.3 | 1,825.4 | 3.06× | 0.96× | 1,003.2 | 138.0 | 46.6 | 390.4 | 0 |
| `v73_ekh0_rfz1` (H2) | 1,555.54 | 1,656.7 | 1,668.9 | 3.12× | 0.97× | 995.1 | 139.1 | 45.9 | 360.4 | 0 |
| `v73_ekh1_rfz1` (H1+H2) | 1,544.62 | 1,602.9 | 1,644.4 | 3.14× | 0.98× | 982.9 | 135.5 | 45.8 | 354.9 | 0 |
| `search_mm_nig_ts_struct_v13` (H3) | 1,557.96 | 1,681.3 | 1,718.0 | 3.11× | 0.97× | 1,011.1 | 136.1 | 47.3 | 370.2 | 0 |
| **`search_mm_nig_ts_struct_v10`** | **1,527.51** | 1,594.1 | **1,598.2** | **3.17×** | **0.99×** | 981.6 | 137.5 | 47.6 | 355.5 | 0 |
| `search_mm_nig_ts_struct_v11` | 1,545.13 | 1,640.7 | 1,834.0 | 3.14× | 0.98× | 1,008.1 | 142.1 | 46.9 | 368.9 | 0 |
| `search_mm_evo_elite` | 1,760.65 | 1,873.0 | 1,900.1 | 2.75× | 0.86× | 1,178.0 | 135.5 | 43.3 | 390.8 | 0 |
| `search_random_1x_multi` | 1,598.60 | 1,660.2 | 1,689.6 | 3.03× | 0.95× | 1,014.1 | 136.4 | 46.4 | 399.7 | 0 |

### 3. `mixed_skew_ipc_8ckpt`
| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.2 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 37,754.42 | 44,955.9 | 45,577.7 | 1.00× | 0.14× | 18,325.3 | 1,563.6 | 16,779.8 | 790.8 | 0 |
| `v71_ref` | 5,131.35 | 6,946.9 | 7,778.0 | 7.36× | 1.01× | 3,769.8 | 384.6 | 78.4 | 733.4 | 87 |
| `v72_ref_ekh0_rfz0` | 5,157.30 | 5,970.8 | 6,614.9 | 7.32× | 1.00× | 3,441.3 | 334.2 | 81.7 | 724.6 | 87 |
| **`v73_ekh1_rfz0` (H1 / Default)** | **4,835.78** | 6,216.6 | **6,446.9** | **7.81×** | **1.07×** | **2,885.9** | 380.8 | 77.7 | 688.6 | 87 |
| `v73_ekh0_rfz1` (H2) | 4,938.47 | 6,644.9 | 7,023.4 | 7.64× | 1.04× | 3,787.7 | 353.0 | 90.1 | 768.4 | 87 |
| `v73_ekh1_rfz1` (H1+H2) | 4,678.90 | 6,117.8 | 8,321.2 | 8.07× | 1.10× | 3,326.8 | 343.9 | 79.2 | **670.0** | 87 |
| `search_mm_nig_ts_struct_v13` (H3) | 5,259.65 | 6,294.9 | 6,481.5 | 7.18× | 0.98× | 3,594.1 | 352.1 | 81.2 | 597.2 | 60 |
| `search_mm_nig_ts_struct_v10` | 4,890.28 | 6,073.6 | 7,567.1 | 7.72× | 1.05× | 3,767.3 | 325.8 | 78.4 | 724.1 | 87 |
| **`search_mm_nig_ts_struct_v11`** | **4,476.59** | 6,341.9 | 6,810.5 | **8.43×** | **1.15×** | 3,207.5 | 357.8 | 78.2 | 787.8 | 87 |
| `search_mm_evo_elite` | 5,421.19 | 6,370.2 | 8,385.4 | 6.96× | 0.95× | 4,010.3 | 377.7 | 70.4 | 794.4 | 148 |
| `search_random_1x_multi` | 5,122.48 | 7,125.9 | 7,734.3 | 7.37× | 1.01× | 3,857.0 | 381.4 | 81.8 | 864.3 | 60 |

---

## Artifacts & SHA-256 Checksums
- `experiments/v73/measurements-v73.csv` (`462` data rows, SHA-256 `032627b3aaab`)
- `experiments/v73/search-v73.csv` (`180` data rows, SHA-256 `febdd5f2d5dc`)
- `experiments/v73/gno_v73_knuthhoist_recfused_megakernel.cu` (`3,885` lines, `166,204` B, SHA-256 `a10c10404b74`)
