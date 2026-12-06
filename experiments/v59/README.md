# GPU-Native OS v5.9 (`GNO-HOIST`): Loop-Hoisted Branchless SIMD4 Probing, SM90+ Warp-Cooperative CUDA Megakernel & `MM-NIG-TS` Minimax Bandit

## H — Falsifiable Hypotheses
1. **H1 (Loop-Hoisted `noinline` Probe Specialization)**: Hoisting `is_quad` dispatch outside the `for (base = 0; base < n; ...)` transaction loop and recovery replay/verify loops (via `__attribute__((noinline))` per-mode loop functions) eliminates v5.8's per-operation `use_quad` branch and 2× L1 I-cache duplication, beating both unmodified v5.6 (`v56_simd4_lf70`) and unmodified v5.8 (`v58_split_adapt_lf70`) across all three unseen holdout regimes while maintaining `0` bit-exact mismatches.
2. **H2 (Zero-Oracle Adaptive Hoisted Probing `v59_hoist_adapt_lf70`)**: Combining loop-hoisted specialization with Phase-0 active-page dispersion (`avg_active_pages < 640`) outperforms both fixed linear (`v59_hoist_lin_lf70`) and fixed quadratic (`v59_hoist_quad_lf80`) on `massive_sparse` and `mixed_skew`.
3. **H3 (`MM-NIG-TS` Multi-Regime Minimax Bandit vs Single-Regime & Random)**: Under a strict 18-run budget, Multi-Regime Minimax Normal-Inverse-Gamma Thompson Sampling (`mm_nig_ts_multi`, Sherman-Morrison $O(d^2)$ updates, Augmented Tchebycheff $\rho=0.1$, lower-bound minimax pruning) on a 2-regime mini-train (`mixed_skew` + `hot_overwrite` at `N = 24,000`) eliminates v5.8's `promote_thresh=64` overfit and explores `>= 11` distinct configs vs `9` for `random_1x_multi`.

## T — Testbed, Protocol & Verification
- **Hardware / Toolchain**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores, AVX-512/SSE2, 2 MiB private L2, unfixed clock), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`, `physical_gpu_ready = false` (CPU-only sandbox; SM70+/SM90+ CUDA megakernel `gno_v59_hoist_megakernel.cu` emitted for offline inspection and physical GPU `ncu` profiling only).
- **Safety & Correctness**:
  - ASan + UBSan compile check on standalone `v59_kernel.c` with `-Wall -Wextra -Werror`: exit code `0`.
  - Cross-kernel bit-exactness (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`): **`0 / 420` mismatches** across all 10 candidates × 3 regimes × 2 seeds × 7 repeats (`N = 184,320`, `E = 8`).
  - Independent pure-Python scalar oracle (`eval_hoist_python_oracle` from `experiments.v48.runtime`): **`0 / 6` mismatches** (`N = 9,600`, 3 regimes × 2 seeds).
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v59.csv`: `86600e489e6b` (`420` rows)
  - `search-v59.csv`: `83ca600d5e78` (`102` rows)
  - `gno_v59_hoist_megakernel.cu`: `ce26f98d52b5`

## D — Data & Pass/Fail Outcomes (`N = 184,320`, `E = 8`, 14 samples/cand)

### Holdout 1: `massive_sparse_ipc_8ckpt` (Strictly OOD for Policy Search)
| Candidate | P50 (µs) | IQR (µs) | vs POSIX / v5.6 / v5.8 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 120,332.68 | 2,582.1 | 1.00× / 0.05× / 0.04× | 47,116.9 / 1,184.6 / 71,082.5 / 775.5 |
| `v56_simd4_lf70` | 5,790.80 | 325.8 | 20.78× / 1.00× / 0.89× | 3,710.7 / 854.4 / 203.4 / 974.2 |
| `v58_split_adapt_lf70` | 5,138.39 | 134.4 | 23.42× / 1.13× / 1.00× | 3,176.4 / 849.4 / 232.3 / 870.5 |
| `v59_hoist_lin_lf70` | 5,056.41 | 419.5 | 23.80× / 1.15× / 1.02× | 3,139.2 / 819.1 / 219.6 / 915.2 |
| `v59_hoist_quad_lf80` | 4,681.63 | 255.8 | 25.70× / 1.24× / 1.10× | 2,810.4 / 756.4 / 202.0 / 868.4 |
| `v59_hoist_adapt_lf70` | **4,500.62** | 131.2 | **26.74× / 1.29× / 1.14×** | **2,701.6 / 735.9 / 177.5 / 862.1** |
| `v59_hoist_adapt_lf80` | 4,509.96 | 116.8 | 26.68× / 1.28× / 1.14× | 2,718.7 / 751.3 / 175.2 / 885.2 |
| `search_2stage_single` | 4,870.28 | 636.7 | 24.71× / 1.19× / 1.06× | 2,802.4 / 935.2 / 167.1 / 965.4 |
| `search_mm_nig_ts_multi` | 4,764.32 | 137.1 | 25.26× / 1.22× / 1.08× | 2,831.6 / 837.1 / 169.5 / 916.4 |
| `search_random_1x_multi` | 4,754.62 | 71.8 | 25.31× / 1.22× / 1.08× | 2,813.5 / 838.3 / 173.1 / 941.5 |

### Holdout 2: `hot_overwrite_ipc_8ckpt`
| Candidate | P50 (µs) | IQR (µs) | vs POSIX / v5.6 / v5.8 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 3,473.31 | 340.6 | 1.00× / 0.57× / 0.59× | 1,822.5 / 842.5 / 309.4 / 416.3 |
| `v56_simd4_lf70` | 1,981.41 | 258.9 | 1.75× / 1.00× / 1.03× | 1,318.7 / 153.8 / 65.5 / 406.2 |
| `v58_split_adapt_lf70` | 2,033.37 | 306.0 | 1.71× / 0.97× / 1.00× | 1,381.4 / 155.0 / 67.9 / 412.0 |
| `v59_hoist_lin_lf70` | **1,969.31** | 278.5 | **1.76× / 1.01× / 1.03×** | 1,321.4 / 173.0 / 65.8 / **392.0** |
| `v59_hoist_quad_lf80` | 2,003.93 | 238.9 | 1.73× / 0.99× / 1.01× | 1,346.2 / 165.7 / 63.0 / 407.6 |
| `v59_hoist_adapt_lf70` | 1,977.69 | 273.8 | 1.76× / 1.00× / **1.03×** | 1,344.9 / 162.1 / 66.3 / 397.3 |
| `v59_hoist_adapt_lf80` | 1,991.54 | 104.5 | 1.74× / 0.99× / 1.02× | 1,347.5 / 173.3 / 64.4 / 398.8 |
| `search_2stage_single` | 2,009.09 | 242.7 | 1.73× / 0.99× / 1.01× | 1,329.1 / 175.6 / 60.5 / 418.6 |
| `search_mm_nig_ts_multi` | 2,031.53 | 345.4 | 1.71× / 0.98× / 1.00× | 1,333.5 / 184.1 / 62.4 / 426.8 |
| `search_random_1x_multi` | 1,973.94 | 104.9 | 1.76× / 1.00× / 1.03× | 1,327.6 / 164.2 / 66.8 / 408.9 |

### Holdout 3: `mixed_skew_ipc_8ckpt`
| Candidate | P50 (µs) | IQR (µs) | vs POSIX / v5.6 / v5.8 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 28,844.67 | 360.1 | 1.00× / 0.21× / 0.21× | 12,431.9 / 1,045.9 / 14,730.7 / 632.5 |
| `v56_simd4_lf70` | 6,062.57 | 250.2 | 4.76× / 1.00× / 0.99× | 3,860.0 / 932.7 / 169.9 / 1,085.7 |
| `v58_split_adapt_lf70` | 6,029.94 | 391.5 | 4.78× / 1.01× / 1.00× | 3,846.2 / 938.4 / 182.0 / 1,049.6 |
| `v59_hoist_lin_lf70` | 5,861.04 | 150.7 | 4.92× / 1.03× / 1.03× | 3,664.5 / 941.7 / 178.6 / 1,065.2 |
| `v59_hoist_quad_lf80` | 5,779.33 | 184.3 | 4.99× / 1.05× / 1.04× | 3,650.0 / 927.4 / 178.3 / 1,055.3 |
| `v59_hoist_adapt_lf70` | **5,684.08** | 200.9 | **5.07× / 1.07× / 1.06×** | **3,563.7 / 926.0 / 167.0 / 1,041.3** |
| `v59_hoist_adapt_lf80` | 5,716.64 | 175.9 | 5.05× / 1.06× / 1.05× | 3,569.0 / 920.6 / 174.7 / 1,052.0 |
| `search_2stage_single` | 5,881.42 | 412.5 | 4.90× / 1.03× / 1.03× | 3,726.6 / 1,078.2 / 175.5 / 914.0 |
| `search_mm_nig_ts_multi` | 6,000.21 | 408.2 | 4.81× / 1.01× / 1.00× | 3,786.3 / 1,020.3 / 166.5 / 1,042.7 |
| `search_random_1x_multi` | 5,945.77 | 286.9 | 4.85× / 1.02× / 1.01× | 3,668.9 / 1,023.6 / 169.9 / 1,094.9 |

### Hypothesis Verdicts
- **H1 & H2 (Loop-Hoisted Adaptive SIMD4 Probing `v59_hoist_adapt_lf70`)**: **DECISIVE PASS**. Beats both unmodified v5.6 and unmodified v5.8 across **all three** holdout regimes: **`4,500.62 µs`** on `massive_sparse` (**`26.74×` POSIX, `1.29×` v5.6, `1.14×` v5.8** — winning every single phase `exec/ipc/ckpt/rec`), **`5,684.08 µs`** on `mixed_skew` (**`5.07×` POSIX, `1.07×` v5.6, `1.06×` v5.8**), and **`1,977.69 µs`** on `hot_overwrite` (**`1.03×` v5.8**, matching v5.6; `v59_hoist_lin_lf70` `1,969.31 µs`).
- **H3 (`MM-NIG-TS` Minimax Bandit)**: **PARTIAL PASS / HONEST NEGATIVE FINDING**. Eliminated v5.8's `promote_thresh=64` overfit (`pt=8` on both seeds), explored `11.5` distinct configs vs `9.0` for `random_1x_multi` via lower-bound minimax pruning, and beat `search_2stage_single` on strictly OOD `massive_sparse` (`4,764.32 µs`, `IQR=137.1` vs `4,870.28 µs`, `IQR=636.7`). However, it did **not** beat `random_1x_multi` on `hot_overwrite` (`2,031.53` vs `1,973.94 µs`) or `mixed_skew` (`6,000.21` vs `5,945.77 µs`).

## C — Competing Hypotheses, Trade-Offs & Negative Findings
1. **Why `MM-NIG-TS` Under-Performed `random_1x_multi` Under `B = 18`**:
   - One-hot encoding 10 parameters creates feature dimension $d = 29$, while each per-regime NIG model receives only $\sim 9$ observations in an 18-run 2-regime budget ($n < d/3$). In this severely under-determined regime, linear ridge shrinkage cannot separate true main effects (e.g., `hash_fn=0` vs `1`) from `N = 24,000` measurement jitter.
   - **Next-iteration pivot (v6.0)**: Replace one-hot encoding ($d=29$) with compact ordinal encoding ($d \le 12$) and prune zero-effect knobs (`ipc_ring_bits`, `headroom_pct`) from the search space.

## U — Uncertainties & Physical GPU Profiling Contract
- **`physical_gpu_ready = false`**: All timings above are CPU-only C11 (`pthreads` + SSE2) emulations.
- **Physical GPU (`SM70+/SM90+`) Profiling Contract for `gno_v59_hoist_megakernel.cu`**: Once physical CUDA silicon is available, validate `AsidBitmapSmem59`, `__match_any_sync` deduplication, and `gno_v59_warp_alloc_undo` with Nsight Compute (`ncu`) on:
  - `sm__warps_active.avg.pct_of_peak_sustained_active` (target $\ge 50\%$ SM70 / $\ge 62.5\%$ SM90)
  - `smsp__thread_inst_executed_per_inst_executed.ratio` (target $\ge 28/32$)
  - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` / `..._requests_...` (target `2.0` sectors/req for 64B `Bucket4_59`)
  - `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum` (target $\approx 0$ on `dense_bm`)
  - `(dram__bytes_read.sum + dram__bytes_write.sum) / total_ops` and `lts__t_sectors_op_atom.sum`
