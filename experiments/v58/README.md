# GPU-Native OS v5.8 (`GNO-SPLIT`): Hybrid SoA `sector_bm` + 8B `ExecMeta58` + L1 `dense_bm` Guard + Adaptive SIMD4 Probing

## H — Falsifiable Hypotheses
1. **H1 (Hybrid SoA `sector_bm` 8 KiB + 8B `ExecMeta58` + 128B L1 `dense_bm` Guard)**: Splitting `sector_bm[1024]` back into a dedicated 8 KiB contiguous SoA array (8 pages / 64B cache line) while keeping `{dirty_cnt, epoch_cnt, dense_idx_p1}` fused in an 8B `ExecMeta58` struct (8 KiB) and guarding sparse reads/IPC with the 128B L1-resident `dense_bm` bitmap eliminates v5.7's `massive_sparse` AoS regression and beats unmodified v5.7 (`v57_fuse_quad_lf80`) across all three unseen holdout regimes.
2. **H2 (Runtime Adaptive Probing `probe_step_mode = 2`)**: Using Phase-0 active-page dispersion (`avg_active_pages < 640`) with zero regime oracle automatically selects linear probing (`b+1`, hardware prefetch friendly) on `massive_sparse` (`aq = 0`) and triangular quadratic probing (`b+step`, anti-clustering) on `hot_overwrite` and `mixed_skew` (`aq = 30`), matching or beating fixed linear and fixed quadratic probing across regimes.
3. **H3 (Equal-Budget 18-Run Policy Search over v5.8 Space)**: Comparing `mo_thompson_1x`, `mo_thompson_2stage`, and `random_1x` trained on `mixed_skew` (`N = 46,080`) evaluates generalization across unseen `N = 184,320` holdouts (`massive_sparse`, `hot_overwrite`, `mixed_skew`).

## T — Testbed, Protocol & Verification
- **Hardware / Toolchain**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores, AVX-512/SSE2, 2 MiB private L2, unfixed clock), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`, `physical_gpu_ready = false` (CPU-only sandbox; CUDA megakernel `gno_v58_split_megakernel.cu` emitted for offline inspection only, never timed as physical GPU).
- **Safety & Correctness**:
  - ASan + UBSan compile check on standalone `v58_kernel.c` with `-Wall -Wextra -Werror`: exit code `0`.
  - Cross-kernel bit-exactness (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`): **`0 / 462` mismatches** across all 11 candidates × 3 regimes × 2 seeds × 7 repeats (`N = 184,320`, `E = 8`).
  - Independent pure-Python scalar oracle (`eval_split_python_oracle` from `experiments.v48.runtime`): **`0 / 6` mismatches** (`N = 9,600`, 3 regimes × 2 seeds).
- **Benchmark Protocol**:
  - Policy search train split: `mixed_skew`, `N = 46,080`, `seed + 100`, 18-run equal budget per method (`mo_thompson_1x`, `mo_thompson_2stage`, `random_1x`).
  - Unseen holdout split: `N = 184,320`, `E = 8` checkpoints, seeds `2801` and `2802`, 7 interleaved repeats per seed (**14 samples/candidate**).
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v58.csv`: `af45409d827a` (`462` rows)
  - `search-v58.csv`: `f4081e483a36` (`102` rows)
  - `gno_v58_split_megakernel.cu`: `885d064057be`

## D — Data & Pass/Fail Outcomes (`N = 184,320`, `E = 8`, 14 samples/cand)

### Holdout 1: `massive_sparse_ipc_8ckpt`
| Candidate | P50 (µs) | IQR (µs) | vs v5.6 / v5.7 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 106,928.91 | 15,295.0 | 0.07× / 0.07× | 44,790.3 / 1,188.0 / 60,844.8 / 751.3 |
| `v55_unified_pf0` | 8,098.34 | 391.3 | 0.87× / 0.94× | 5,060.5 / 1,285.1 / 218.1 / 1,503.2 |
| `v56_simd4_lf70` | **7,072.65** | 437.3 | **1.00× / 1.08×** | 4,428.7 / 1,131.9 / 208.0 / 1,307.9 |
| `v57_fuse_quad_lf80` | 7,609.38 | 501.3 | 0.93× / 1.00× | 4,828.3 / 1,205.4 / 241.9 / 1,331.1 |
| `v58_split_lin_lf70` | 7,339.65 | 364.2 | 0.96× / 1.04× | 4,644.7 / 1,151.6 / 227.0 / 1,323.7 |
| `v58_split_quad_lf80` | 7,369.93 | 438.2 | 0.96× / 1.03× | 4,662.3 / 1,203.4 / 216.9 / 1,278.6 |
| `v58_split_adapt_lf70` | 7,280.74 | 598.7 | 0.97× / 1.05× | 4,676.5 / 1,185.1 / 215.7 / **1,261.7** |
| `v58_split_adapt_lf80` | **7,207.84** | 358.5 | **0.98× / 1.06×** | 4,586.4 / 1,156.2 / 227.1 / 1,265.5 |
| `search_mo_thompson_1x` | 7,533.54 | 312.4 | 0.94× / 1.01× | 4,645.2 / 1,290.7 / 218.6 / 1,323.3 |
| `search_mo_thompson_2stage` | 7,696.98 | 354.0 | 0.92× / 0.99× | 4,778.7 / 1,379.0 / 208.9 / 1,336.6 |
| `search_random_1x` | 7,450.60 | 189.2 | 0.95× / 1.02× | 4,720.9 / 1,239.7 / 214.1 / 1,273.5 |

### Holdout 2: `hot_overwrite_ipc_8ckpt`
| Candidate | P50 (µs) | IQR (µs) | vs v5.6 / v5.7 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 3,583.38 | 102.2 | 0.56× / 0.56× | 1,828.0 / 1,026.3 / 306.6 / 420.8 |
| `v55_unified_pf0` | 1,986.43 | 89.5 | 1.00× / 1.00× | 1,327.1 / 172.8 / 66.1 / 414.0 |
| `v56_simd4_lf70` | 1,990.17 | 50.7 | 1.00× / 1.00× | 1,364.6 / 154.5 / 61.5 / 415.2 |
| `v57_fuse_quad_lf80` | 1,991.96 | 100.6 | 1.00× / 1.00× | 1,353.2 / 167.5 / 61.6 / 415.7 |
| `v58_split_lin_lf70` | 1,980.51 | 64.4 | 1.00× / 1.01× | 1,313.8 / 175.0 / 59.7 / 405.3 |
| `v58_split_quad_lf80` | 1,959.10 | 54.3 | 1.02× / 1.02× | 1,327.9 / 169.1 / 59.9 / **404.2** |
| `v58_split_adapt_lf70` | **1,958.09** | 37.5 | **1.02× / 1.02×** | **1,316.0** / 172.0 / 59.0 / 412.4 |
| `v58_split_adapt_lf80` | 1,983.91 | 139.4 | 1.00× / 1.00× | 1,327.6 / 172.8 / 58.9 / 418.4 |
| `search_mo_thompson_1x` | 2,002.82 | 67.1 | 0.99× / 0.99× | 1,334.6 / 180.0 / 60.7 / 416.4 |
| `search_mo_thompson_2stage` | 2,197.95 | 570.4 | 0.91× / 0.91× | 1,507.0 / 175.4 / 87.1 / 437.7 |
| `search_random_1x` | 2,206.54 | 359.7 | 0.90× / 0.90× | 1,518.9 / 167.1 / 97.7 / 427.4 |

### Holdout 3: `mixed_skew_ipc_8ckpt`
| Candidate | P50 (µs) | IQR (µs) | vs v5.6 / v5.7 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 26,232.78 | 1,582.3 | 0.21× / 0.23× | 11,817.6 / 1,054.7 / 12,842.1 / 505.3 |
| `v55_unified_pf0` | 6,131.09 | 436.1 | 0.90× / 0.97× | 3,965.9 / 972.9 / 156.5 / 1,079.4 |
| `v56_simd4_lf70` | **5,515.98** | 310.8 | **1.00× / 1.08×** | 3,532.4 / 834.4 / 160.3 / 1,019.7 |
| `v57_fuse_quad_lf80` | 5,965.45 | 377.9 | 0.92× / 1.00× | 3,771.0 / 882.2 / 175.0 / 1,035.1 |
| `v58_split_lin_lf70` | 5,589.14 | 258.9 | 0.99× / 1.07× | **3,530.8** / 874.9 / 166.0 / 994.6 |
| `v58_split_quad_lf80` | 5,582.83 | 272.3 | 0.99× / 1.07× | 3,543.7 / 902.5 / 159.5 / 995.9 |
| `v58_split_adapt_lf70` | **5,552.64** | 202.2 | **0.99× / 1.07×** | 3,584.3 / 852.4 / 167.6 / **983.8** |
| `v58_split_adapt_lf80` | 5,604.42 | 221.2 | 0.98× / 1.06× | 3,633.6 / 843.6 / 154.4 / 1,003.0 |
| `search_mo_thompson_1x` | 5,599.72 | 284.6 | 0.99× / 1.07× | 3,651.1 / 951.7 / 167.5 / 858.5 |
| `search_mo_thompson_2stage` | 5,819.26 | 652.9 | 0.95× / 1.03× | 3,671.8 / 980.4 / 164.1 / 960.7 |
| `search_random_1x` | 5,692.15 | 329.5 | 0.97× / 1.05× | 3,592.0 / 931.9 / 183.9 / 910.0 |

### Hypothesis Verdicts
- **H1 (Hybrid SoA `sector_bm` + 8B `ExecMeta58` vs v5.7)**: **PASS vs v5.7 across ALL 3 regimes** (`1.06×` on `massive_sparse`, `1.02×` on `hot_overwrite`, `1.07×` on `mixed_skew`) and **PASS vs v5.6 on `hot_overwrite` (`1.02×`) + recovery phase (`-3.5%` on both `massive_sparse` and `mixed_skew`)**, while still trailing v5.6 by `-1.9%` on `massive_sparse` total and `-0.7%` on `mixed_skew` total.
- **H2 (Runtime Adaptive Probing `probe_step_mode = 2`)**: **PASS**. Zero-oracle Phase-0 dispersion achieved `100%` regime separation (`aq = 0` on `massive_sparse`, `aq = 30` on `hot_overwrite` and `mixed_skew`) and `v58_split_adapt_lf70` / `lf80` outperformed or matched both fixed linear and fixed quadratic probing across all 3 regimes.
- **H3 (Single-Regime Policy Search Generalization)**: **NEGATIVE FINDING / PARTIAL**. Training solely on `mixed_skew` caused `mo_thompson_2stage` (`seed=2802`) and `random_1x` (`seed=2802`) to pick `promote_thresh = 64`, which disabled dense promotion on `hot_overwrite` (`64`-word hot slices) and regressed `hot_overwrite` by `+10%` (`2,197.95 µs` vs `1,958.09 µs`).

## C — Competing Hypotheses, Trade-Offs & Negative Findings
1. **Why v5.6 Still Edged Out v5.8 by `~135 µs` (`1.9%`) on `massive_sparse` `exec`**:
   - In `v58_kernel.c`, `pa58_exec_put` and `pa58_sparse_probe_direct` dispatched `if (a->use_quad) ..._impl(..., 1); else ..._impl(..., 0);` where `_impl` was marked `__attribute__((always_inline))`. That duplicated the full SSE2 bucket-probe loop twice inside `exec_phase0_v58` and `exec_phase1_v58`, increasing L1 I-cache pressure and adding a per-operation `use_quad` branch.
   - **Next-iteration design implication (v5.9)**: Move `use_quad` dispatch **outside** the `for (base = 0; base < n; ...)` transaction loop (specializing `exec_phase1_loop<QUAD>` once per ASID instead of per-op), eliminating both per-op branching and inner-loop I-cache bloat.
2. **Single-Regime Search Overfitting (`promote_thresh = 64`)**:
   - Single-regime training (`mixed_skew` only) cannot penalize high `promote_thresh` values that starve `hot_overwrite`. Next-iteration search should evaluate a tiny 2-regime mini-train proxy (`mixed_skew` + `hot_overwrite` at `N = 19,200`) under the same wall-clock budget.

## U — Uncertainties & Unmeasured Metrics
- **`physical_gpu_ready = false`**: All timings are CPU-only C11 (`pthreads` + SSE2) emulations in a 2-core unfixed-clock Xeon container.
- **Unmeasured physical GPU metrics**: SM occupancy, warp divergence, global memory coalescing efficiency, L2/HBM bandwidth saturation, PCIe/NVLink transfer overhead, and energy (J/op) remain unmeasured until evaluated on real CUDA hardware using `gno_v58_split_megakernel.cu`.
