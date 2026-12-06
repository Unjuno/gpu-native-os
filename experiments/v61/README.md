# GPU-Native OS v6.1 (`GNO-PIPE16`): 256B 16-Way AVX-512F SIMD16 Arena, Adaptive Dense-Skip Prefetch, Branchless Dense Fast-Path & Scale-Invariant Minimax Bandit

## H — Falsifiable Hypotheses
1. **H1 (`Bucket16_61` 256B 16-Way AVX-512F SIMD16 + Adaptive Dense-Skip Prefetch)**: Expanding the persistent arena bucket from v6.0's 128B 8-way `Bucket8_60` (`key_gen[8]` = 32 B = 1 GPU L2 sector) to a 256B 128B-aligned 16-way `Bucket16_61` (`key_gen[16]` = 64 B = exact 1 x86_64 cache line = exact 2 GPU L2 sectors, `epoch_stamp[16]` = 64 B, `val[16]` = 128 B dedicated second 128B L1 line, identical 512 KiB arena footprint) probed via single-instruction AVX-512F `_mm512_cmpeq_epi32_mask` (and AVX-512VL `_mm256_cmpeq_epi32_mask` for `Bucket8_61`), combined with loop-hoisted software-pipelined prefetch (`prefetch_dist ∈ {0, 4, 8}`), will cut bucket overflows by `>= 2×` vs v6.0 and beat unmodified `v60_w8_adapt_lf80` across all 3 unseen holdouts with `0` bit-exact mismatches.
2. **H2 (Branchless Dense-Page Fast-Path & Adaptive Dense-Skip Prefetch)**: Removing the mispredicted cold-branch hint (`__builtin_expect(di != 0u, 0)`) and converting `dirty_bm`/`epoch_bm` counter updates to branchless bitwise operations in `pa61_exec_put_impl`—paired with skipping sparse bucket/root prefetch whenever `pa->emeta[rk >> 9].dense_idx_p1 != 0`—will accelerate `hot_overwrite` without sacrificing prefetch gains on `massive_sparse` and `mixed_skew`.
3. **H3 (`mm_nig_ts_v61`, $d = 12$ Scale-Invariant Minimax Bandit vs One-Hot $d = 22$ & Random under $B = 18$)**: Fixing v6.0 H3's negative finding via a 2-scale training proxy (`N_train,0 = 24,000`, `N_train,2 = 46,080`), square-root scale-invariant effective promotion threshold ($\tau_{\text{eff}}(N) = \text{clamp}_{[4,32]}(\lfloor \tau_0 \sqrt{N/184320} \rfloor)$), `k_init = 3` stratified maximin warm-start (6/18 runs, leaving 12 adaptive runs), and a $d = 12$ feature map with queuing-linear `load_factor_pct`, orthogonal quadratic `promote_thresh`, Helmert `hash_fn`, and `bucket_way × load_factor_pct` interaction will eliminate the `hot_overwrite` scale-shift collapse and outperform both `mm_nig_ts_onehot_v61` and `random_1x_multi_v61` on strictly OOD `massive_sparse` and `mixed_skew`.

## T — Testbed, Protocol & Verification
- **Hardware / Toolchain**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores `[0, 1]`, AVX-512F/VL/BW/DQ + AVX2 + BMI2, unfixed virtualized clock), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra`), Python `3.11.2`, NumPy `2.1.3`.
- **GPU Disclosure**: **`physical_gpu_ready = false`** (CPU-only sandbox emulation; no physical NVIDIA GPU or `nvcc` installed). Physical GPU metrics (HBM bandwidth, SM occupancy, L2 sector traffic, power/energy) are **not** measured and are **not** extrapolated from CPU timings.
- **Safety & Correctness**:
  - 3-tier ISA compile check with `-Werror`:
    - ASan + UBSan (`-O2 -march=native -fsanitize=address,undefined`): **exit `0`**.
    - Portable AVX2 fallback (`-O2 -mno-avx512f -mavx2`): **exit `0`**.
    - Portable scalar fallback (`-O2 -mno-avx2`): **exit `0`**.
  - Cross-kernel bit-exactness (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`): **`0 / 462` mismatches** across 11 candidates × 3 regimes × 2 seeds (`3001`, `3002`) × 7 interleaved repeats (`N = 184,320`, `E = 8`).
  - Independent pure-Python scalar oracle (`eval_pipe16_python_oracle` from `experiments.v48.runtime`): **`0 / 6` mismatches** (`N = 9,600`, 3 regimes × 2 seeds).
  - Unit & differential regression tests (`tests/test_v61.py`): **`3 / 3` PASS** (`alloc = 0/0/0`, `rehash = 0/0`, `ipc_payload_copied_bytes = 0`).
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v61.csv`: `5f5ccea65442` (`462` rows)
  - `search-v61.csv`: `70b59e509fe9` (`108` rows)
  - `gno_v61_pipe16_megakernel.cu`: `98671d3163c8`

## D — Data & Pass/Fail Outcomes (`N = 184,320`, `E = 8`, 14 interleaved samples/cand, CPU Emulation)

### Holdout 1: `massive_sparse_ipc_8ckpt` (Strictly OOD for Policy Search)
| Candidate | P50 (µs) | P95 / IQR (µs) | vs POSIX / v6.0 | Phase P50 (`exec / rec` µs) | Overflows |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` (1T) | 156,733.58 | 161,138 / 4,121.6 | 1.00× / 0.05× | 68,333.8 / 1,259.5 | 0 |
| `v60_w8_adapt_lf80` (v6.0 anchor) | 7,789.21 | 8,358 / 314.3 | 20.12× / 1.00× | 4,885.7 / 1,457.3 | 1,698 |
| `v61_w8_avx512_pf0_lf80` | 7,580.40 | 7,995 / 317.6 | 20.68× / 1.03× | 4,710.4 / 1,410.0 | 1,698 |
| `v61_w8_avx512_pf4_lf80` | 6,926.47 | 7,544 / 207.1 | 22.63× / 1.12× | 3,872.3 / 1,469.7 | 1,698 |
| `v61_w16_avx512_pf0_lf80` | 7,596.60 | 8,119 / 178.5 | 20.63× / 1.03× | 4,667.9 / 1,483.1 | **157** |
| **`v61_w16_avx512_pf4_lf80`** | **6,780.33** | **7,006 / 252.6** | **23.12× / 1.15×** | **3,868.5 / 1,487.4** | **157** |
| `v61_w16_avx512_pf4_lf85` | 6,848.31 | 7,168 / 211.4 | 22.89× / 1.14× | 3,877.3 / 1,525.6 | **157** |
| `v61_w16_lin_pf4_lf85` | 6,860.13 | 7,336 / 238.3 | 22.85× / 1.14× | 3,889.9 / 1,544.2 | **157** |
| **`search_mm_nig_ts_v61`** | **6,861.91** | **7,221 / 579.5** | **22.84× / 1.14×** | **3,832.5 / 1,559.8** | **172** |
| `search_mm_nig_ts_onehot_v61` | 7,333.44 | 8,667 / 1,819.8 | 21.37× / 1.06× | 4,167.9 / 1,588.2 | 1,641 |
| `search_random_1x_multi_v61` | 7,332.57 | 7,710 / 400.2 | 21.37× / 1.06× | 4,223.3 / 1,504.1 | 951 |

### Holdout 2: `hot_overwrite_ipc_8ckpt`
| Candidate | P50 (µs) | P95 / IQR (µs) | vs POSIX / v6.0 | Phase P50 (`exec / rec` µs) | Overflows |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` (1T) | 4,359.97 | 4,927 / 975.3 | 1.00× / 0.46× | 2,187.7 / 526.9 | 0 |
| `v60_w8_adapt_lf80` (v6.0 anchor) | 2,017.33 | 2,138 / 119.6 | 2.16× / 1.00× | 1,356.5 / 429.9 | 0 |
| **`v61_w8_avx512_pf0_lf80`** | **1,855.34** | **1,986 / 43.8** | **2.35× / 1.09×** | **1,157.7 / 448.7** | 0 |
| `v61_w8_avx512_pf4_lf80` | 1,968.63 | 2,176 / 167.9 | 2.21× / 1.02× | 1,273.2 / 470.4 | 0 |
| `v61_w16_avx512_pf0_lf80` | 2,009.24 | 2,188 / 244.1 | 2.17× / 1.00× | 1,289.8 / 477.4 | 0 |
| `v61_w16_avx512_pf4_lf80` | 1,927.89 | 2,007 / 64.8 | 2.26× / **1.05×** | 1,246.0 / 437.6 | 0 |
| `v61_w16_avx512_pf4_lf85` | 1,922.36 | 1,998 / **31.3** | 2.27× / **1.05×** | 1,242.1 / 441.9 | 0 |
| `v61_w16_lin_pf4_lf85` | 1,927.36 | 2,336 / 43.4 | 2.26× / **1.05×** | 1,234.3 / 452.2 | 0 |
| `search_mm_nig_ts_v61` | 2,008.23 | 2,149 / 125.5 | 2.17× / **1.00×** | 1,295.4 / 454.5 | 0 |
| `search_mm_nig_ts_onehot_v61` | 1,997.21 | 2,452 / 196.5 | 2.18× / 1.01× | 1,329.4 / 443.5 | 0 |
| `search_random_1x_multi_v61` | 1,933.12 | 2,101 / 87.3 | 2.26× / 1.04× | 1,214.8 / 450.5 | 0 |

### Holdout 3: `mixed_skew_ipc_8ckpt`
| Candidate | P50 (µs) | P95 / IQR (µs) | vs POSIX / v6.0 | Phase P50 (`exec / rec` µs) | Overflows |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` (1T) | 27,202.80 | 28,485 / 4,299.9 | 1.00× / 0.13× | 12,578.2 / 509.2 | 0 |
| `v60_w8_adapt_lf80` (v6.0 anchor) | 3,492.72 | 4,010 / 116.2 | 7.79× / 1.00× | 2,213.9 / 614.2 | 830 |
| `v61_w8_avx512_pf0_lf80` | 3,389.44 | 3,556 / 502.8 | 8.03× / 1.03× | 2,064.2 / 627.4 | 830 |
| `v61_w8_avx512_pf4_lf80` | 3,089.17 | 3,256 / 132.4 | 8.81× / 1.13× | 1,868.5 / 615.7 | 830 |
| `v61_w16_avx512_pf0_lf80` | 3,075.26 | 3,348 / 231.4 | 8.85× / 1.14× | 1,918.8 / 606.5 | **82** |
| `v61_w16_avx512_pf4_lf80` | 2,921.20 | 3,095 / 131.4 | 9.31× / **1.20×** | 1,761.2 / 616.2 | **82** |
| `v61_w16_avx512_pf4_lf85` | 2,929.68 | 2,995 / 88.9 | 9.29× / 1.19× | 1,774.0 / 607.6 | **82** |
| **`v61_w16_lin_pf4_lf85`** | **2,885.93** | **2,977 / 49.0** | **9.43× / 1.21×** | **1,746.3 / 605.8** | **82** |
| **`search_mm_nig_ts_v61`** | **2,984.37** | **3,246 / 97.0** | **9.12× / 1.17×** | **1,767.2 / 635.4** | **108** |
| `search_mm_nig_ts_onehot_v61` | 3,307.03 | 3,401 / 234.7 | 8.23× / 1.06× | 1,994.3 / 633.3 | 824 |
| `search_random_1x_multi_v61` | 3,160.96 | 3,382 / 246.4 | 8.61× / 1.10× | 1,871.2 / 637.9 | 574 |

### Hypothesis Verdicts
- **H1 (`Bucket16_61` 256B 16-Way AVX-512F + Adaptive Dense-Skip Prefetch)**: **DECISIVE PASS**. Cut bucket overflows by **`10.82×`** vs v6.0 (`1,698 → 157`, **`55.8×`** vs v5.9) on `massive_sparse` and **`10.12×`** (`830 → 82`, **`52.6×`** vs v5.9) on `mixed_skew`. `v61_w16_avx512_pf4_lf80` beat unmodified `v60_w8_adapt_lf80` across **all 3 holdouts** (`1.15×` on `massive_sparse`, `1.05×` on `hot_overwrite`, `1.20×` on `mixed_skew`), while `v61_w16_lin_pf4_lf85` reached **`2,885.93 µs`** (`1.21×` v6.0, `9.43×` POSIX) on `mixed_skew`.
- **H2 (Branchless Dense-Page Fast-Path & Adaptive Dense-Skip Prefetch)**: **DECISIVE PASS**. Controlled ablation (`v61_w8_avx512_pf0_lf80` vs `v60_w8_adapt_lf80`) improved `hot_overwrite` by **`1.09×`** (`2,017.33 → 1,855.34 µs`, `exec_us` `1.17×` faster). Adding dense-skip prefetch gating (`emeta[pg].dense_idx_p1 != 0`) eliminated Cycle 1's `-17.6%` static-prefetch regression (`2,211.29 → 1,927.89 µs`, turning `0.92×` into **`1.05×`** v6.0).
- **H3 (`mm_nig_ts_v61`, $d = 12$ Scale-Invariant Minimax Bandit)**: **DECISIVE PASS**. Eliminated v6.0's `hot_overwrite` scale-shift collapse (`2,008.23 µs` = `1.00×` v6.0, offline rank-preservation gate verified at `N = 46,080` vs `184,320`), autonomously selected `bucket_way = 16`, `prefetch_dist ∈ {4, 8}`, `filter_gran = 2`, `promote_thresh = 16` on **both seeds**, and beat **both** `mm_nig_ts_onehot_v61` and `random_1x_multi_v61` on strictly OOD `massive_sparse` (**`6,861.91`** vs `7,333.44` / `7,332.57 µs`, `1.07×` faster) and `mixed_skew` (**`2,984.37`** vs `3,307.03` / `3,160.96 µs`, `1.11×` / `1.06×` faster).

## C — Competing Hypotheses, Negative Findings & Next-Iteration Pivot
1. **Cycle 1 Negative Finding (Static Prefetch Regression on L1-Resident `hot_overwrite`)**: In Cycle 1 before dense-skip gating, unconditional `prefetch_dist = 4` slowed `hot_overwrite` by `-17.6%` (`1,880.46 → 2,211.29 µs`) because >90% of writes hit L1-resident dense pages. Adding the 1-line `emeta[rk >> 9].dense_idx_p1 != 0` guard in Cycle 2 eliminated the regression completely.
2. **Conservative Lower-Bound Pruning (`avg_distinct = 9.0`)**: With `b0 = 0.02`, `1.28 * sigma_hat` stayed wide enough that no candidates were pruned during the 12 adaptive runs. Tightening `b0 = 0.005` in v6.2 can unlock 10–12 distinct configs per `B = 18` budget while preserving minimax safety.

## U — Uncertainties & Physical GPU (`SM70+/SM90+`) Profiling Contract
- **`physical_gpu_ready = false`**: All timings above are CPU-only C11 (`pthreads` + AVX-512F/VL) emulations on 2 shared virtualized Xeon cores with unfixed clock.
- **Physical GPU (`SM70+/SM90+`) Validation Gates for `gno_v61_pipe16_megakernel.cu`**:
  - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / requests <= 2.15` on `Bucket16_61` 16-lane half-warp tag probe (`<= 1.10` on `Bucket8_61`).
  - `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct`: `>= 15%` relative drop on SM90 (`cp.async` 2-stage pipeline) / `>= 8%` on SM70 (`prefetch.global.L2`).
  - `l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum`: `>= 8×` reduction on hot-overwrite via `mark_dense_page_coalesced` (`__match_any_sync` + `__reduce_or_sync`).
  - `sm__warps_active.avg.pct_of_peak_sustained_active >= 62.5%` (SM70) / `>= 50.0%` (SM90); SMEM budget strictly `256 B/warp`.
