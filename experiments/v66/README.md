# GPU-Native OS v6.6 (`GNO-KV16-S8`)

**Register-Resident Any-Block 8-Wide ZMM Recovery (`rec_wide8=3`) + Split-Phase Prefetch Execution Loops (`exec_split_pf=1`) + Physics-Informed Interaction Bandit (`mm_nig_ts_struct_v6`)**

> **Hardware Scope & Honesty Notice (`physical_gpu_ready = false`)**: All latency and throughput measurements in this directory were collected on an x86_64 host CPU (`Intel(R) Xeon(R) 6985P-C`, 2 online cores, AVX-512F/DQ/BW/VL, unfixed clock) running the C11/AVX-512 emulation kernel (`v66_kernel.c`). The SM80+/SM90+ CUDA C++17 megakernel (`gno_v66_regzmm_megakernel.cu`) is offline-emitted and syntax-verified (`g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror`), with `kPhysicalGpuReady = false`; physical GPU `ncu` profiling remains pending hardware access.

## 1. Hypotheses (H/T/D/C/U)

| ID | Hypothesis | Mechanism | Falsification Criterion |
|---|---|---|---|
| **H1** | `rec_wide8=3` eliminates v6.5's stack store-to-load stalls (`k8[8]/v8[8]`) during any-block 8-wide ZMM recovery. | Pairwise page loop (`k += 2`) with zero-branch clean-pair fast path (`!(any_bm & (3ULL << k))`) and register-only YMM→ZMM fusing (`_mm512_inserti64x4`) in `rec_2pages_8sample_ymm_avx512`. | Fails if `v66_rw3_spf0` does not reduce `rec_us` or total P50 vs `v65_ref_rw2_spf0` across sparse/mixed regimes. |
| **H2** | `exec_split_pf=1` removes ~500K dynamic prefetch bounds branches per run in Phase 0 and Phase 1. | Split each 64-op transaction batch into `[base, pf_end)` (unconditional prefetch) + `[pf_end, end)` (drain tail, zero prefetch branch), hoisting `p1_parent_pf` and `parent_pa->bucket_mask >= 63u` out of the inner loop. | Fails if `v66_rw2_spf1` does not reduce `exec_us` vs `v65_ref_rw2_spf0`. |
| **H3** | `mm_nig_ts_struct_v6` (`d=26`) improves equal-budget (`B=18`) multi-regime policy search over `mm_nig_ts_struct_v5` (`d=24`). | Adds 2 physics-informed interaction features (`bm_dual * pf_on` and `rw_reg * iz8`) to the compact ordinal/contrast encoding while keeping stratified orthogonal warm starts, median aggregation, and worst-regime finalist denoising. | Fails if `struct_v6` does not improve holdout P50 or overflow control vs `struct_v5` at `B=18`. |

## 2. Correctness & Memory Safety Verification

- **Unit & 12-Case Randomized Property-Based Differential Tests** (`tests/test_v66.py`): `4/4` PASS (`14.989s`), covering all `rec_wide8 ∈ {0,1,2,3} × exec_split_pf ∈ {0,1}` modes across all 3 regimes plus 12 randomized configurations against the independent pure-Python scalar oracle (`eval_kv16s8_python_oracle`).
- **ASan + UBSan Runtime Verification**: `gcc -O2 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined` with `ASAN_OPTIONS=detect_leaks=1` — **12/12 runs PASS** (0 leaks, 0 UB, 0 out-of-bounds).
- **Holdout Cross-Kernel Integrity**: `0 / 420` cross-kernel bit-exact mismatches (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `committed_writes`, `aborted_writes`, `fault_cnt`, `cap_fault_cnt`, `ipc_msgs_committed`, `ipc_msgs_aborted`), `0 / 6` pure-Python oracle mismatches, `0` `ckpt_alloc_calls` violations.

## 3. Single-Pool Unconfounded Holdout Results (`N = 184,320`, `E = 8`, 14 Interleaved Samples)

### 3.1 `massive_sparse_ipc_8ckpt` (Out-of-Distribution Holdout)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.5 Ref | `exec_us` | `ipc_us` | `ckpt_us` | `rec_us` | `ovf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 163,091.01 | 167,318.5 | 167,321.7 | 1.00× | 0.04× | 76,198.8 | 1,814.6 | 83,509.0 | 1,230.6 | 0 |
| `v65_ref_rw2_spf0` | 5,809.47 | 6,467.1 | 12,231.6 | 28.07× | 1.00× | 4,106.9 | 697.7 | 181.0 | 836.7 | 176 |
| `v66_rw3_spf0` (H1) | 4,555.66 | 4,730.6 | 5,882.8 | 35.80× | 1.28× | 3,185.9 | 521.0 | 116.5 | 685.7 | 176 |
| `v66_rw2_spf1` (H2) | 4,016.07 | 4,219.8 | 5,013.7 | 40.61× | 1.45× | 2,772.7 | 472.9 | 90.5 | 673.5 | 176 |
| **`v66_rw3_spf1` (H1+H2)** | **3,736.91** | **4,232.2** | **4,321.7** | **43.64×** | **1.55×** | **2,544.6** | **450.7** | **85.8** | **643.6** | **176** |
| `search_mm_nig_ts_struct_v6` | 3,934.02 | 4,116.6 | 4,326.2 | 41.46× | 1.48× | 2,666.3 | 487.2 | 84.6 | 667.8 | 95 |
| `search_mm_nig_ts_struct_v5` | 4,134.81 | 4,451.8 | 4,485.6 | 39.44× | 1.41× | 2,839.6 | 511.2 | 81.0 | 686.2 | 1,819 |
| `search_mm_nig_ts_compact` | 3,683.47 | 3,879.1 | 4,534.4 | 44.28× | 1.58× | 2,472.0 | 475.2 | 73.8 | 641.0 | 176 |
| `search_mm_evo_elite` | 4,515.77 | 4,747.8 | 5,110.1 | 36.12× | 1.29× | 3,061.7 | 523.4 | 84.9 | 787.4 | 95 |
| `search_random_1x_multi` | 3,626.81 | 3,911.4 | 7,924.6 | 44.97× | 1.60× | 2,417.4 | 532.6 | 82.5 | 625.3 | 1,619 |

### 3.2 `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.5 Ref | `exec_us` | `ipc_us` | `ckpt_us` | `rec_us` | `ovf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 3,987.73 | 4,346.4 | 4,430.5 | 1.00× | 0.37× | 1,814.3 | 1,257.2 | 348.7 | 589.0 | 0 |
| `v65_ref_rw2_spf0` | 1,466.84 | 1,524.5 | 1,530.9 | 2.72× | 1.00× | 1,096.7 | 115.4 | 45.2 | 191.6 | 0 |
| `v66_rw3_spf0` (H1) | 1,519.46 | 1,621.7 | 2,461.0 | 2.62× | 0.97× | 1,090.0 | 112.1 | 43.7 | 281.4 | 0 |
| `v66_rw2_spf1` (H2) | 1,518.66 | 1,537.2 | 1,620.5 | 2.63× | 0.97× | 1,026.3 | 115.3 | 43.3 | 321.2 | 0 |
| `v66_rw3_spf1` (H1+H2) | 1,503.33 | 1,614.7 | 1,657.9 | 2.65× | 0.98× | 1,036.5 | 115.5 | 43.8 | 324.8 | 0 |
| `search_mm_nig_ts_struct_v6` | 1,558.07 | 1,628.7 | 1,690.6 | 2.56× | 0.94× | 1,065.1 | 117.1 | 43.0 | 345.2 | 0 |
| `search_mm_nig_ts_struct_v5` | 1,588.80 | 1,667.1 | 1,669.7 | 2.51× | 0.92× | 1,050.4 | 118.9 | 42.6 | 365.9 | 0 |
| `search_mm_nig_ts_compact` | 1,676.93 | 1,717.2 | 1,725.9 | 2.38× | 0.87× | 1,154.0 | 116.8 | 52.7 | 351.2 | 0 |
| `search_mm_evo_elite` | 1,603.14 | 1,709.4 | 1,820.2 | 2.49× | 0.91× | 1,090.3 | 116.5 | 40.7 | 356.3 | 0 |
| `search_random_1x_multi` | 1,625.92 | 1,816.6 | 2,332.7 | 2.45× | 0.90× | 1,113.1 | 118.3 | 41.1 | 337.0 | 0 |

### 3.3 `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.5 Ref | `exec_us` | `ipc_us` | `ckpt_us` | `rec_us` | `ovf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 37,970.32 | 65,620.3 | 80,134.9 | 1.00× | 0.12× | 18,355.8 | 1,528.4 | 17,360.6 | 744.8 | 0 |
| `v65_ref_rw2_spf0` | 4,634.33 | 6,687.6 | 8,781.9 | 8.19× | 1.00× | 3,180.5 | 356.0 | 122.2 | 562.6 | 87 |
| `v66_rw3_spf0` (H1) | 4,481.89 | 7,441.3 | 8,741.3 | 8.47× | 1.03× | 3,287.0 | 308.9 | 90.9 | 531.2 | 87 |
| `v66_rw2_spf1` (H2) | 4,318.39 | 5,903.5 | 7,447.6 | 8.79× | 1.07× | 3,091.5 | 285.6 | 72.4 | 573.3 | 87 |
| **`v66_rw3_spf1` (H1+H2)** | **3,975.17** | **7,397.7** | **7,856.6** | **9.55×** | **1.17×** | **2,775.2** | **299.8** | **72.4** | **572.6** | **87** |
| `search_mm_nig_ts_struct_v6` | 5,205.70 | 7,326.6 | 8,013.0 | 7.29× | 0.89× | 3,581.4 | 323.7 | 72.2 | 605.9 | 60 |
| `search_mm_nig_ts_struct_v5` | 4,796.69 | 8,330.0 | 8,438.0 | 7.92× | 0.97× | 3,344.6 | 363.2 | 71.2 | 642.9 | 838 |
| `search_mm_nig_ts_compact` | 4,390.36 | 7,631.5 | 8,998.0 | 8.65× | 1.06× | 3,175.8 | 326.5 | 76.1 | 696.0 | 87 |
| `search_mm_evo_elite` | 4,881.23 | 9,743.0 | 14,822.8 | 7.78× | 0.95× | 3,350.3 | 401.9 | 73.2 | 722.5 | 60 |
| `search_random_1x_multi` | 5,071.04 | 8,202.2 | 9,027.0 | 7.49× | 0.91× | 3,682.4 | 364.9 | 68.6 | 562.0 | 872 |

## 4. Honest Assessment of Wins, Trade-offs & Limitations

- **Adopted Wins (`v66_rw3_spf1`)**: Combining `rec_wide8=3` + `exec_split_pf=1` delivered **1.55×** over `v65_ref` on OOD `massive_sparse` (`5,809.47 → 3,736.91 µs`, `43.64×` POSIX, P99 reduced `-64.7%` from `12,231.6 → 4,321.7 µs`) and **1.17×** on `mixed_skew` (`4,634.33 → 3,975.17 µs`, `9.55×` POSIX).
- **Mixed / Negative Finding on `hot_overwrite`**: `exec_split_pf=1` reduced `exec_us` by `-5.5%` to `-6.4%` (`1,096.7 → 1,026.3–1,036.5 µs`), but total P50 was `0.98×` vs `v65_ref` (`1,503.33` vs `1,466.84 µs`) because `rec_us` drifted upward across later candidates in the interleaved loop (including `v66_rw2_spf1`, which runs identical `rec_wide8=2` code as `v65_ref`) under unfixed host DVFS/turbo frequency scaling. Randomizing candidate order within each sample is a clear harness improvement for v6.7.
- **Policy Search (`struct_v6` vs `struct_v5`, `B=18`)**: `mm_nig_ts_struct_v6` beat `struct_v5` on `massive_sparse` (`3,934.02` vs `4,134.81 µs`, `-4.9%`, **95 vs 1,819 overflows**) and `hot_overwrite` (`1,558.07` vs `1,588.80 µs`, `-1.9%`), and converged directly onto `(ways=16, pstep=2, gran=2, pf=8, bm=2, rw8=3, iz8=1, ppf=1, spf=1)` on seed 3001. On `mixed_skew`, `struct_v6` had lower overflows (`60` vs `838`) and lower P99 (`8,013.0` vs `8,438.0 µs`) than `struct_v5`, but higher P50 (`5,205.70` vs `4,796.69 µs`), indicating that `B=18` with `d=26` remains under-sampled on high-variance skewed workloads.

## 5. Artifacts & Reproducibility

- `experiments/v66/measurements-v66.csv`: `420` rows, SHA-256 `a4a4a773b114`
- `experiments/v66/search-v66.csv`: `180` rows, SHA-256 `95a901b338df`
- `experiments/v66/gno_v66_regzmm_megakernel.cu`: `1,683` lines, `68,297` bytes, SHA-256 `f15f296b8aba` (`kPhysicalGpuReady = false`)

```bash
PYTHONPATH=. python3 -m unittest tests/test_v66.py -v
PYTHONPATH=. python3 experiments/v66/experiment.py
```
