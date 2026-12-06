# GPU-Native OS v5.9 (`GNO-HOIST`): Loop-Hoisted Branchless SIMD4 Probing + Hybrid SoA-HotSplit + Multi-Regime Bandit

## H — Falsifiable Hypotheses
1. **H1 (Loop-Hoisted `noinline` Probe Specialization)**: Hoisting `use_quad` dispatch outside the Phase-0, Phase-1, and Recovery loops (eliminating v5.8's per-op `if (a->use_quad)` branch and 2× L1 I-cache code duplication) recovers `>= 3%` over unmodified v5.8 (`v58_split_adapt_lf70`) on `massive_sparse` while simultaneously beating unmodified v5.6 (`v56_simd4_lf70`) and v5.8 on `hot_overwrite` and `mixed_skew`.
2. **H2 (Multi-Regime Mini-Train Policy Search `mo_thompson_2stage_multi`)**: Replacing single-regime training (`mixed_skew` `N=46,080`) with a 2-regime minimax mini-train proxy (`mixed_skew` + `hot_overwrite` at `N=24,000` each) eliminates v5.8's `+10%` `hot_overwrite` regression (`promote_thresh=64` overfit) without leaking `massive_sparse` or `N=184,320` holdouts.

## T — Testbed, Protocol & Verification
- **Hardware / Toolchain**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores, AVX-512/SSE2, 2 MiB private L2, unfixed clock), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`, `physical_gpu_ready = false` (CPU-only sandbox; CUDA megakernel `gno_v59_hoist_megakernel.cu` emitted for offline inspection only, never timed as physical GPU).
- **Safety & Correctness**:
  - ASan + UBSan compile check on standalone `v59_kernel.c` with `-Wall -Wextra -Werror`: exit code `0`.
  - Cross-kernel bit-exactness (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`): **`0 / 378` mismatches** across all 9 candidates × 3 regimes × 2 seeds × 7 repeats (`N = 184,320`, `E = 8`).
  - Independent pure-Python scalar oracle (`eval_hoist_python_oracle` from `experiments.v48.runtime`): **`0 / 6` mismatches** (`N = 9,600`, 3 regimes × 2 seeds).
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v59.csv`: `936901066fa4` (`378` rows)
  - `search-v59.csv`: `b1a0f760d3dc` (`96` rows)
  - `gno_v59_hoist_megakernel.cu`: `9c4e929a24b4`

## D — Data & Pass/Fail Outcomes (`N = 184,320`, `E = 8`, 14 samples/cand)

### Holdout 1: `massive_sparse_ipc_8ckpt`
| Candidate | P50 (µs) | IQR (µs) | vs v5.6 / v5.8 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 146,321.07 | 1,780.6 | 0.05× / 0.06× | 61,105.1 / 1,547.7 / 82,889.6 / 1,149.2 |
| `v56_simd4_lf70` | **7,791.58** | 170.3 | 1.00× / 1.05× | 5,069.9 / 1,161.5 / 240.0 / 1,338.5 |
| `v58_split_adapt_lf70` | 8,155.83 | 302.4 | 0.96× / 1.00× | 5,137.8 / 1,280.3 / 258.9 / 1,350.3 |
| `v59_hoist_lin_lf70` | 7,948.69 | 231.2 | 0.98× / 1.03× | 5,080.9 / 1,211.7 / 258.9 / 1,408.8 |
| `v59_hoist_adapt_lf70` | **7,792.53** | 169.7 | **1.00× / 1.05×** | **4,932.3** / 1,216.9 / 245.9 / 1,380.7 |
| `v59_hoist_adapt_lf80` | 7,811.99 | 223.4 | 1.00× / 1.04× | 4,983.0 / 1,194.3 / 240.3 / 1,391.8 |
| `search_2stage_single` | 8,417.73 | 399.6 | 0.93× / 0.97× | 5,267.9 / 1,381.5 / 239.4 / 1,479.0 |
| `search_2stage_multi` | 8,530.62 | 899.6 | 0.91× / 0.96× | 5,286.2 / 1,447.2 / 238.3 / 1,464.7 |
| `search_random_multi` | 8,246.84 | 264.8 | 0.94× / 0.99× | 5,183.8 / 1,398.9 / 238.8 / 1,434.2 |

### Holdout 2: `hot_overwrite_ipc_8ckpt`
| Candidate | P50 (µs) | IQR (µs) | vs v5.6 / v5.8 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 3,932.03 | 332.1 | 0.58× / 0.58× | 2,034.0 / 1,009.7 / 320.1 / 557.9 |
| `v56_simd4_lf70` | 2,283.21 | 98.0 | 1.00× / 1.00× | 1,516.4 / 198.0 / 84.2 / 476.9 |
| `v58_split_adapt_lf70` | 2,284.32 | 101.7 | 1.00× / 1.00× | 1,503.8 / 212.2 / 72.6 / 489.5 |
| `v59_hoist_lin_lf70` | 2,201.85 | 101.7 | 1.04× / 1.04× | 1,436.1 / 211.9 / 72.8 / 484.1 |
| `v59_hoist_adapt_lf70` | **2,224.67** | 90.5 | **1.03× / 1.03×** | 1,487.2 / 204.3 / 75.3 / 467.5 |
| `v59_hoist_adapt_lf80` | 2,241.03 | 105.5 | 1.02× / 1.02× | 1,458.8 / 212.8 / 71.9 / 483.3 |
| `search_2stage_single` | 2,220.52 | 99.3 | 1.03× / 1.03× | 1,431.0 / 227.3 / 71.8 / 466.1 |
| `search_2stage_multi` | **2,189.34** | 70.5 | **1.04× / 1.04×** | **1,421.5** / 210.6 / 72.3 / 468.1 |
| `search_random_multi` | 2,269.44 | 50.4 | 1.01× / 1.01× | 1,482.8 / 217.3 / 82.5 / 474.3 |

### Holdout 3: `mixed_skew_ipc_8ckpt`
| Candidate | P50 (µs) | IQR (µs) | vs v5.6 / v5.8 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 33,783.92 | 928.4 | 0.18× / 0.18× | 14,950.4 / 1,214.5 / 16,916.1 / 720.9 |
| `v56_simd4_lf70` | 6,169.71 | 129.4 | 1.00× / 0.99× | 3,938.6 / 912.6 / 165.8 / 1,097.9 |
| `v58_split_adapt_lf70` | 6,130.65 | 187.2 | 1.01× / 1.00× | 4,014.6 / 926.7 / 120.6 / 1,085.8 |
| `v59_hoist_lin_lf70` | 6,011.49 | 288.7 | 1.03× / 1.02× | 3,924.6 / 903.1 / 115.2 / 1,072.0 |
| `v59_hoist_adapt_lf70` | **6,009.04** | 294.7 | **1.03× / 1.02×** | **3,857.5** / 907.9 / 116.6 / 1,074.3 |
| `v59_hoist_adapt_lf80` | **5,984.22** | 468.3 | **1.03× / 1.02×** | 3,938.0 / 865.1 / 114.0 / 1,072.4 |
| `search_2stage_single` | 6,087.03 | 474.4 | 1.01× / 1.01× | 3,980.2 / 1,001.6 / 113.4 / 1,054.8 |
| `search_2stage_multi` | 6,225.06 | 755.0 | 0.99× / 0.98× | 4,060.3 / 1,004.3 / 121.5 / 1,027.6 |
| `search_random_multi` | 6,034.12 | 340.8 | 1.02× / 1.02× | 3,948.7 / 988.0 / 125.9 / 1,014.1 |

### Hypothesis Verdicts
- **H1 (Loop-Hoisted Specialization)**: **PASS**. `v59_hoist_adapt_lf70` beat unmodified v5.8 across **all 3** holdouts (`1.05×` on `massive_sparse`, `1.03×` on `hot_overwrite`, `1.02×` on `mixed_skew`), recovered `363.3 µs` on `massive_sparse` (matching v5.6's `7,791.58 µs` at `7,792.53 µs` while beating v5.6's `exec` by `-2.7%`), and beat unmodified v5.6 on both `hot_overwrite` (`1.03×`) and `mixed_skew` (`1.03×`, `v59_hoist_adapt_lf80` `#1` at `5,984.22 µs`).
- **H2 (2-Regime Mini-Train Policy Search)**: **PARTIAL / MIXED**. `search_2stage_multi` eliminated the `hot_overwrite` overfit (`#1` fastest at `2,189.34 µs`, `1.04×` v5.6/v5.8, never choosing `promote_thresh=64`), but selected `load_factor_pct=55` and `probe_step_mode=1`, which underperformed fixed `v59_hoist_adapt_lf70` on unseen `massive_sparse` (`8,530.62` vs `7,792.53 µs`).

## C — Competing Hypotheses, Negative Findings & v6.0 Architectural Roadmap
1. **Why Independent Per-Parameter Thompson Sampling Underperformed on `massive_sparse`**:
   - Per-parameter independent marginals ignore cross-parameter interactions (`load_factor_pct=55` + `probe_step_mode=1`) and spend 2 runs per config even when the first regime already proves domination.
   - **v6.0 Search Target (`MM-NIG-TS`)**: Conjugate Normal-Inverse-Gamma (NIG) linear bandit with Sherman-Morrison $O(d^2)$ rank-1 updates, log-ratio regime-invariant loss, Augmented Tchebycheff scalarization ($\rho = 0.1$), and lower-bound single-regime pruning gate to explore 11–13 configs within the strict 18-run budget.
2. **v6.0 Physical CUDA SM70+/SM90+ Megakernel Blueprint**:
   - **4-lane sub-warp cooperative `Bucket4` probes** (`sub_lane = lane & 3`, single 16B `uint4` `__ldg` per lane → 100% 64B 2-sector utilization, 4 regs/lane instead of 16).
   - **8,320 B SMEM `AsidBitmapSmem`** (`uint32_t sector_bm[2048]` + `uint32_t dense_bm[32]` mapped 1-to-1 across 32 SMEM banks, monotonic OR-cache flushed sparsely in $O(K_{\text{dirty}})$, with SM90 TMA `cp.async.bulk` double-buffered ASID switching).
   - **Warp-aggregated per-SM undo allocation** (`__ballot_sync` + single leader `atomicAdd`, up to 32× L2 atomic reduction) + intra-warp `__match_any_sync` serialization + 64-bit `ExecMeta` WAL CAS.

## U — Uncertainties & Unmeasured Metrics
- **`physical_gpu_ready = false`**: All timings are CPU-only C11 (`pthreads` + SSE2) emulations in a 2-core unfixed-clock Xeon container.
- **Unmeasured physical GPU metrics**: `sm__warps_active.avg.pct_of_peak_sustained_active`, `smsp__thread_inst_executed_per_inst_executed.ratio`, `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`, `lts__t_sector_hit_rate.pct`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum`, `dram__bytes_{read,write}.sum`, and energy (J/op) remain unmeasured until profiled with Nsight Compute (`ncu`) on real SM70+/SM90+ hardware.
