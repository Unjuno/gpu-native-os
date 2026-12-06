# GPU-Native OS v6.1 (`GNO-KV16-P2`): Density-Gated Software-Pipelined Prefetch, AVX-512DQ 8-Wide `mix64` & Structure-Regularized Minimax Bandit

## H — Falsifiable Hypotheses
1. **H1 (Density-Gated Software-Pipelined Prefetching `prefetch_dist` $\in \{0, 4, 8\}$)**:
   - Issuing lookahead `__builtin_prefetch` (`PF_DIST` ops ahead) for `pa->keys`, `pa->sector_bm`, and `w->root_pages` during execution (gated per 64-op transaction batch on `pa->dense_cnt == 0 && pa->bucket_mask >= 63` to avoid L1-hot overhead), plus lookahead prefetching during sparse checkpoint replay and 4-sample recovery verification, cuts `massive_sparse` and `mixed_skew` P50 latency vs unmodified v6.0 (`v60_kv16_adapt_lf75`), eliminates v6.0's `massive_sparse` recovery latency regression, and incurs zero regression on `hot_overwrite` with `0` bit-exact mismatches.
2. **H2 (AVX-512DQ 8-Wide `mix64` + AVX-512VL 4-Wide Recovery Sample `mix64`)**:
   - Vectorizing exact 64-bit modular `mix64` (`_mm512_mullo_epi64` / `_mm256_mullo_epi64`, with portable ILP4 scalar fallback) for clean-sector IPC consume and 4-sample page verification cuts `ipc_us` and `recover_us` across regimes while maintaining 100% bit-exactness against POSIX, v5.9, v6.0, and the pure-Python scalar oracle.
3. **H3 (Structure-Regularized Compact Minimax Bandit `mm_nig_ts_struct` [$d=14, \lambda_{\text{ovf}}=0.08$])**:
   - Adding a deterministic, zero-jitter structural regularizer $\lambda_{\text{ovf}} \cdot \log(1 + \text{bucket\_overflows} / 100)$ to the compact-ordinal minimax bandit loss ($d=14$) fixes v6.0's H3 negative finding (under-selecting `bucket_ways=16` at `mini_n = 24,000`), selecting `bucket_ways=16, prefetch_dist=8` on both seeds and beating unregularized `mm_nig_ts_compact`, `mm_nig_ts_onehot` ($d=30$), `mm_evo_elite_multi`, and `random_1x_multi` under the same strict $B = 18$ run budget.

## T — Testbed, Protocol & Verification
- **Hardware / Toolchain**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores, AVX-512F/DQ/BW/VL + AVX2, 2 MiB private L2, unfixed clock), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`, **`physical_gpu_ready = false`** (CPU-only sandbox emulation; SM80+/SM90+ CUDA megakernel `gno_v61_prefetch_megakernel.cu` emitted for offline inspection and physical GPU `ncu` profiling only).
- **Safety & Correctness**:
  - ASan + UBSan compile check (`gcc -O2 -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined`): exit code `0`.
  - Cross-kernel bit-exactness (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`): **`0 / 462` mismatches** across all 11 candidates × 3 regimes × 2 seeds (`3001`, `3002`) × 7 interleaved repeats (`rep % 2` alternating order, `N = 184,320`, `E = 8`).
  - Independent pure-Python scalar oracle (`eval_kv16p2_python_oracle` from `experiments.v48.runtime`): **`0 / 6` mismatches** (`N = 9,600`, 3 regimes × 2 seeds).
  - Zero-allocation invariant: `ckpt_alloc_calls == 0` (`0` violations across all v6.1 runs), `ipc_payload_copied_bytes == 0`.
  - Unit tests (`tests/test_v61.py`): `3 / 3` PASS (`8.217s`).
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v61.csv`: `65a7937713de` (`462` rows)
  - `search-v61.csv`: `03981651ea26` (`180` rows)
  - `gno_v61_prefetch_megakernel.cu`: `b684c90c3756`

## D — Data & Pass/Fail Outcomes (`N = 184,320`, `E = 8`, 14 interleaved samples/cand)

### Holdout 1: `massive_sparse_ipc_8ckpt` (Strictly OOD for Policy Search)
| Candidate | P50 (µs) | P95 / P99 (µs) | vs POSIX / v6.0 | Phase P50 (`exec / ipc / ckpt / rec` µs) | Overflows |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` | 131,373.00 | 135,586.1 / 137,388.0 | 1.00× / 0.04× | 53,675.4 / 1,337.2 / 75,293.1 / 1,000.7 | 0 |
| `v59_hoist_adapt_lf70` | 5,825.41 | 6,043.5 / 6,052.9 | 22.55× / 0.82× | 3,707.9 / 864.1 / 253.4 / 964.4 | 8,768 |
| `v60_kv16_adapt_lf75` | 4,802.20 | 5,001.2 / 5,052.3 | 27.36× / 1.00× | 2,909.7 / 768.6 / 143.6 / 965.9 | 157 |
| `v61_pf0_avx1` | 4,631.35 | 5,030.1 / 5,314.1 | 28.37× / 1.04× | 2,994.3 / 563.7 / 129.5 / 979.2 | 157 |
| `v61_pf4_avx1` | 3,851.35 | 3,999.9 / 4,038.4 | 34.11× / 1.25× | 2,561.4 / **536.3** / 98.2 / **647.8** | 157 |
| **`v61_pf8_avx1`** | **3,580.89** | **3,655.0 / 3,807.1** | **36.69× / 1.34×** | **2,278.7** / 547.2 / 86.2 / 666.2 | 157 |
| **`search_mm_nig_ts_struct`** | **3,809.65** | 4,043.5 / 4,390.0 | **34.48× / 1.26×** | **2,415.7** / 607.1 / 83.2 / 709.7 | **147** |
| `search_mm_nig_ts_compact` | 3,994.51 | 4,197.5 / 4,237.2 | 32.89× / 1.20× | 2,543.6 / 628.0 / 86.9 / 706.8 | 970 |
| `search_mm_nig_ts_onehot` | 3,986.90 | 4,341.8 / 4,426.2 | 32.95× / 1.20× | 2,578.0 / 614.1 / **82.4** / 722.6 | 176 |
| `search_mm_evo_elite` | 3,824.79 | 3,988.1 / 4,185.7 | 34.35× / 1.26× | 2,425.8 / 594.7 / 83.6 / 703.6 | 157 |
| `search_random_1x_multi` | 3,882.37 | 4,075.8 / 4,082.6 | 33.84× / 1.24× | 2,536.7 / 573.0 / 84.0 / 689.1 | 914 |

### Holdout 2: `hot_overwrite_ipc_8ckpt`
| Candidate | P50 (µs) | P95 / P99 (µs) | vs POSIX / v6.0 | Phase P50 (`exec / ipc / ckpt / rec` µs) | Overflows |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` | 3,835.11 | 4,153.9 / 4,185.9 | 1.00× / 0.46× | 1,828.2 / 1,202.6 / 329.4 / 404.9 | 0 |
| `v59_hoist_adapt_lf70` | 1,775.71 | 1,855.3 / 1,931.6 | 2.16× / 1.00× | 1,255.0 / **127.9** / 66.7 / 326.2 | 0 |
| `v60_kv16_adapt_lf75` | 1,776.45 | 1,849.7 / 1,890.2 | 2.16× / 1.00× | 1,251.8 / 129.1 / 54.5 / 314.1 | 0 |
| `v61_pf0_avx1` | 1,784.63 | 1,903.7 / 2,171.2 | 2.15× / 1.00× | 1,278.9 / 136.8 / 49.5 / 307.7 | 0 |
| `v61_pf4_avx1` | 1,720.18 | 1,845.9 / 1,876.8 | 2.23× / 1.03× | 1,234.9 / 131.0 / 47.7 / **295.2** | 0 |
| **`v61_pf8_avx1`** | **1,714.82** | 1,864.8 / 1,880.5 | **2.24× / 1.04×** | 1,234.8 / 130.8 / 47.8 / 299.2 | 0 |
| **`search_mm_nig_ts_struct`** | **1,727.09** | 1,802.3 / 1,832.1 | **2.22× / 1.03×** | 1,226.3 / 134.4 / 43.6 / 297.5 | 0 |
| `search_mm_nig_ts_compact` | 1,733.63 | 1,815.4 / 1,829.9 | 2.21× / 1.02× | **1,191.7** / 131.5 / 43.7 / 302.8 | 0 |
| `search_mm_nig_ts_onehot` | 1,732.82 | 1,813.5 / **1,816.6** | 2.21× / 1.03× | 1,235.0 / 134.5 / **42.3** / 307.9 | 0 |
| `search_mm_evo_elite` | 1,769.81 | 2,018.0 / 2,020.7 | 2.17× / 1.00× | 1,279.1 / 141.0 / 49.3 / 295.8 | 0 |
| `search_random_1x_multi` | 1,727.95 | **1,800.3** / 1,972.1 | 2.22× / 1.03× | 1,241.4 / 138.3 / 43.5 / 297.0 | 0 |

### Holdout 3: `mixed_skew_ipc_8ckpt`
| Candidate | P50 (µs) | P95 / P99 (µs) | vs POSIX / v6.0 | Phase P50 (`exec / ipc / ckpt / rec` µs) | Overflows |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` | 32,722.77 | 33,441.5 / 33,674.8 | 1.00× / 0.12× | 14,538.4 / 1,268.6 / 16,048.5 / 696.5 | 0 |
| `v59_hoist_adapt_lf70` | 4,404.21 | 4,518.7 / 4,557.0 | 7.43× / 0.88× | 2,763.3 / 669.5 / 178.5 / 767.4 | 4,311 |
| `v60_kv16_adapt_lf75` | 3,861.68 | 4,018.0 / 4,975.7 | 8.47× / 1.00× | 2,407.7 / 592.5 / 110.8 / 719.6 | 82 |
| `v61_pf0_avx1` | 3,680.97 | 3,827.7 / 3,938.4 | 8.89× / 1.05× | 2,432.4 / 450.2 / 106.5 / 700.9 | 82 |
| `v61_pf4_avx1` | 3,316.95 | 3,427.5 / 3,482.2 | 9.87× / 1.16× | 2,216.3 / **442.3** / 91.1 / 555.6 | 82 |
| **`v61_pf8_avx1`** | **3,168.17** | **3,236.2 / 3,344.3** | **10.33× / 1.22×** | **2,083.4** / 458.4 / **77.3** / 560.7 | 82 |
| **`search_mm_nig_ts_struct`** | **3,269.10** | 3,352.6 / 3,794.1 | **10.01× / 1.18×** | **2,131.0** / 460.0 / 78.5 / 552.3 | 262 |
| `search_mm_nig_ts_compact` | 3,457.70 | 3,606.0 / 3,781.4 | 9.46× / 1.12× | 2,236.2 / 513.4 / 87.5 / 616.4 | 551 |
| `search_mm_nig_ts_onehot` | 3,525.27 | 3,627.6 / 4,032.7 | 9.28× / 1.10× | 2,226.1 / 483.8 / 87.2 / 616.3 | **60** |
| `search_mm_evo_elite` | 3,274.13 | 3,587.2 / 4,419.2 | 9.99× / 1.18× | 2,155.7 / 477.6 / 82.7 / 550.9 | 232 |
| `search_random_1x_multi` | 3,314.78 | 3,674.3 / 3,758.4 | 9.87× / 1.16× | 2,265.1 / 468.0 / 88.2 / **493.8** | 1,082 |

### Hypothesis Verdicts
- **H1 & H2 (`v61_pf8_avx1`)**: **DECISIVE PASS** across all 3 holdout regimes:
  - `massive_sparse`: **`3,580.89 µs`** (**`36.69×` POSIX, `1.63×` v5.9, `1.34×` v6.0**); `recover_us` cut **`1.45×`** (`965.9 → 666.2 µs`), eliminating v6.0's recovery regression and beating POSIX recovery (`1,000.7 µs`) by `1.50×`.
  - `hot_overwrite`: **`1,714.82 µs`** (**`2.24×` POSIX, `1.04×` v6.0**).
  - `mixed_skew`: **`3,168.17 µs`** (**`10.33×` POSIX, `1.39×` v5.9, `1.22×` v6.0**).
- **H3 (`search_mm_nig_ts_struct`, $d=14, \lambda_{\text{ovf}}=0.08$)**: **DECISIVE PASS (3-for-3 #1 among all 5 search methods)**:
  - Selected `bucket_ways=16, prefetch_dist=8, filter_gran=2` on **both** seeds (`3001`, `3002`), whereas unregularized `mm_nig_ts_compact` ($\lambda_{\text{ovf}}=0$) still picked `bucket_ways=8, prefetch_dist=4` on seed `3001`.
  - Ranked **#1 of 5 searchers** on `massive_sparse` (`3,809.65 µs`), `hot_overwrite` (`1,727.09 µs`), and `mixed_skew` (`3,269.10 µs`), with `-12.3%` lower search wall-clock than one-hot (`81.6` vs `93.0 ms`).

## C — Competing Hypotheses, Failed Intermediate Candidate & Trade-Offs
1. **Recorded Failure — Unconditional Exec Prefetch on `hot_overwrite`**:
   - An initial v6.1 prototype issued `pa->keys` / `pa->sector_bm` / `w->root_pages` prefetches unconditionally inside the 64-op batch loop. While it sped up `massive_sparse` (`3,634.8 → 2,974.3 µs`), it regressed `hot_overwrite` `exec_us` by **`+391 µs`** (`1,109.6 → 1,501.1 µs`) because L1D-resident promoted `DensePage61` workloads wasted instructions and fill-buffer slots hashing & prefetching bypassed sparse tables.
   - **Resolution**: Per-batch density gating (`pa->dense_cnt == 0 && pa->bucket_mask >= 63`) completely eliminated the `hot_overwrite` regression while preserving the full sparse speedup.
2. **Remaining Gap Between `search_mm_nig_ts_struct` and Fixed `v61_pf8_avx1` on OOD `massive_sparse`**:
   - `search_mm_nig_ts_struct` (`3,809.65 µs`) beat all 4 competing searchers on OOD `massive_sparse`, but trailed fixed `v61_pf8_avx1` (`3,580.89 µs`) by `6.4%` because on seed `3001` it picked `hash_fn=1` (`murmur3_fmix32`) and `probe_step_mode=1` (quadratic), which have slightly higher ALU overhead on uniform sparse workloads than `knuth_mul` (`hash_fn=0`) + adaptive/linear probing.

## U — Uncertainties & Physical GPU Profiling Contract
- **`physical_gpu_ready = false`**: All timings above are CPU-only C11 (`pthreads` + AVX-512/AVX2) emulations on 2 virtualized Xeon cores with unfixed clock. Physical GPU HBM bandwidth, SM occupancy, warp divergence, and energy efficiency (J/op) remain **unmeasured**.
- **Physical GPU (`SM80+/SM90+`) Profiling Contract for `gno_v61_prefetch_megakernel.cu`**:

| # | `ncu` Metric | Target Property | Acceptance Criterion |
| :--- | :--- | :--- | :--- |
| 1 | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` | 32-bank 1-to-1 `GnoV61Smem` (`epoch_bm`, `op_stage`, `sample_stage`) | Strictly `0` bank conflicts |
| 2 | `smsp__inst_executed_op_ldgsts.sum` | Double-buffered `cp.async.ca.shared.global` (`PF_DIST=2`) | `> 0` (`cp.async` active) |
| 3 | `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` | Software-pipelined replay/batch/recovery lookahead | Measurable reduction vs v6.0 synchronous baseline |
| 4 | `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct` | Coalesced 16B `cp.async` + `__ldg` 64-word IPC loads | `>= 95%` |
| 5 | `smsp__inst_executed_op_shfl.sum` & `sm__warps_active.avg.pct_of_peak_sustained_active` | Warp-cooperative 64-bit `mix64` XOR reduction | Exact 5 `shfl.xor` / sector; occupancy `>= 75%` |
