# GPU-Native OS v6.2 (`GNO-KV16-S4`): `dense_cnt`-Gated Direct Dense-Page Pointers, IPC Lookahead Prefetch, AVX-512VL Mixed-Page Recovery & Finalist-Denoised Structural Bandit

## H — Falsifiable Hypotheses
1. **H1 (`dense_cnt`-Gated Direct `dense_ptrs[1024]` + IPC `m+2` Lookahead Prefetch + AVX-512VL Mixed-Page 4-Sample Recovery)**:
   - Replacing multi-level `dense_bm -> emeta -> dense_pool` indirection on promoted hot pages with a `dense_cnt`-gated direct pointer table `dense_ptrs[1024]` (skipping the 8 KiB table entirely when `dense_cnt == 0`), adding `m+2` 512B lookahead prefetching to `exec_ipc_consume`, and vectorizing mixed-page 4-sample recovery `mix64` via AVX-512VL (`_mm256_mullo_epi64`) improves `ipc_us`, `recover_us`, and total P50 latency vs unmodified v6.1 (`v61_pf8_avx1`) with `0` bit-exact mismatches.
2. **H2 (Deferred 8-Wide AVX-512DQ Batched Read-Key `mix64` [`batch_read_mix`])**:
   - Buffering read keys per 64-op transaction batch and hashing them in 8-wide AVX-512DQ (`_mm512_mullo_epi64`) at batch commit (bit-exact by XOR commutativity/associativity) amortizes read-path `mix64` ALU overhead on sparse/mixed regimes; ablated explicitly against `batch_read_mix=0` to test whether L1-hot workloads pay buffering overhead.
3. **H3 (Finalist-Denoised Structural Bandit `mm_nig_ts_struct_v2` [$d=16, \lambda_{\text{ovf}}=0.08$, 2-run finalist denoising inside $B=18$])**:
   - Reserving 2 of the 18 runs for finalist denoising prevents single-run jitter from derailing `mm_nig_ts_struct` in the expanded 12-knob search space ($d=16$ compact vs $d=34$ one-hot), yielding consistent selection of `bucket_ways=16, prefetch_dist=8, dense_ptr_fast=1` across seeds and beating v6.1's un-denoised `mm_nig_ts_struct`.

## T — Testbed, Protocol & Verification
- **Hardware / Toolchain**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores, AVX-512F/DQ/BW/VL + AVX2, 2 MiB private L2, unfixed clock), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`, **`physical_gpu_ready = false`** (CPU-only sandbox emulation; SM80+/SM90+ CUDA megakernel `gno_v62_batchmix_megakernel.cu` emitted for offline inspection and physical GPU `ncu` profiling only).
- **Safety & Correctness**:
  - ASan + UBSan compile check (`gcc -O2 -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined`): exit code `0`.
  - Cross-kernel bit-exactness (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`): **`0 / 420` mismatches** across all 10 candidates × 3 regimes × 2 seeds (`3001`, `3002`) × 7 interleaved repeats (`N = 184,320`, `E = 8`).
  - Independent pure-Python scalar oracle (`eval_kv16s4_python_oracle` from `experiments.v48.runtime`): **`0 / 6` mismatches** (`N = 9,600`, 3 regimes × 2 seeds).
  - Zero-allocation invariant: `ckpt_alloc_calls == 0` (`0` violations), `ipc_payload_copied_bytes == 0`.
  - Unit tests (`tests/test_v62.py`): `3 / 3` PASS (`7.453s`).
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v62.csv`: `70be036ccce4` (`420` rows)
  - `search-v62.csv`: `a0b73d349d7f` (`180` rows)
  - `gno_v62_batchmix_megakernel.cu`: `eb0dd6675b3a`

## D — Data & Pass/Fail Outcomes (`N = 184,320`, `E = 8`, 14 interleaved samples/cand)

### Holdout 1: `massive_sparse_ipc_8ckpt` (Strictly OOD for Policy Search)
| Candidate | P50 (µs) | P95 / P99 (µs) | vs POSIX / v6.1 | Phase P50 (`exec / ipc / ckpt / rec` µs) | Overflows |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` | 132,751.94 | 134,003.6 / 134,735.0 | 1.00× / 0.03× | 54,474.0 / 1,334.0 / 75,674.6 / 960.5 | 0 |
| `v60_kv16_adapt_lf75` | 6,099.36 | 6,524.1 / 6,951.8 | 21.76× / 0.66× | 3,877.5 / 868.6 / 150.3 / 1,086.1 | 157 |
| `v61_pf8_avx1` | 4,030.73 | 4,246.0 / 4,357.3 | 32.93× / 1.00× | 2,568.6 / 631.2 / 147.0 / 698.8 | 157 |
| `v62_dp1_bm0` | 4,079.63 | 4,284.9 / 4,380.8 | 32.54× / 0.99× | 2,653.0 / 621.1 / 137.0 / 677.5 | 157 |
| **`v62_dp1_bm1`** | **3,916.49** | 4,279.7 / 4,314.8 | **33.90× / 1.03×** | 2,578.4 / **567.9** / 108.0 / **651.0** | 157 |
| **`search_mm_nig_ts_struct_v2`** | **3,986.82** | 4,179.4 / **4,258.4** | **33.30× / 1.01×** | 2,571.3 / 594.8 / 82.6 / 691.5 | **144** |
| `search_mm_nig_ts_struct` | 4,290.34 | 4,524.2 / 4,529.3 | 30.94× / 0.94× | 2,699.9 / 673.0 / 84.7 / 745.3 | 965 |
| `search_mm_nig_ts_compact` | **3,740.70** | **3,968.7** / 4,271.2 | **35.49× / 1.08×** | **2,457.2** / 557.7 / 84.0 / 669.9 | 938 |
| `search_mm_evo_elite` | 3,833.19 | 4,120.6 / 4,258.8 | 34.63× / 1.05× | 2,510.9 / 571.0 / **81.4** / 689.7 | 185 |
| `search_random_1x_multi` | 4,090.95 | 4,170.6 / 4,424.8 | 32.45× / 0.99× | 2,627.7 / 627.9 / 87.7 / 696.0 | 185 |

### Holdout 2: `hot_overwrite_ipc_8ckpt`
| Candidate | P50 (µs) | P95 / P99 (µs) | vs POSIX / v6.1 | Phase P50 (`exec / ipc / ckpt / rec` µs) | Overflows |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` | 3,886.68 | 4,084.8 / 4,140.4 | 1.00× / 0.47× | 1,817.7 / 1,171.3 / 350.4 / 464.7 | 0 |
| `v60_kv16_adapt_lf75` | 1,833.36 | 1,888.9 / 1,931.4 | 2.12× / 0.99× | 1,309.6 / 135.2 / 54.0 / 309.6 | 0 |
| `v61_pf8_avx1` | 1,823.10 | 1,888.8 / 2,732.4 | 2.13× / 1.00× | 1,317.3 / 133.9 / 53.4 / 308.4 | 0 |
| **`v62_dp1_bm0`** | **1,813.23** | 1,915.8 / 3,078.0 | **2.14× / 1.01×** | 1,324.7 / **133.1** / 50.4 / 320.0 | 0 |
| `v62_dp1_bm1` | 1,883.05 | 1,941.0 / 1,949.8 | 2.06× / 0.97× | 1,374.6 / 135.3 / 49.8 / 310.4 | 0 |
| **`search_mm_nig_ts_struct_v2`** | **1,806.70** | **1,860.5 / 1,892.0** | **2.15× / 1.01×** | 1,302.3 / 136.2 / 44.3 / 308.2 | 0 |
| `search_mm_nig_ts_struct` | 1,829.25 | 1,922.6 / 2,163.1 | 2.12× / 1.00× | 1,304.2 / 145.3 / **42.0** / 324.5 | 0 |
| `search_mm_nig_ts_compact` | 1,808.06 | 2,029.3 / 2,073.6 | 2.15× / 1.01× | **1,301.8** / 139.0 / 45.5 / 316.4 | 0 |
| `search_mm_evo_elite` | 1,813.90 | 1,892.1 / 4,221.4 | 2.14× / 1.01× | 1,309.6 / 133.4 / 46.7 / **306.2** | 0 |
| `search_random_1x_multi` | 1,825.34 | 1,907.6 / 2,011.3 | 2.13× / 1.00× | 1,321.8 / 136.0 / 44.5 / 323.3 | 0 |

### Holdout 3: `mixed_skew_ipc_8ckpt`
| Candidate | P50 (µs) | P95 / P99 (µs) | vs POSIX / v6.1 | Phase P50 (`exec / ipc / ckpt / rec` µs) | Overflows |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `posix_pipe_criu` | 32,086.94 | 32,835.6 / 33,112.6 | 1.00× / 0.11× | 14,045.7 / 1,198.6 / 16,006.6 / 715.6 | 0 |
| `v60_kv16_adapt_lf75` | 4,064.33 | 4,292.9 / 4,320.7 | 7.89× / 0.85× | 2,582.7 / 613.3 / 115.8 / 756.5 | 82 |
| `v61_pf8_avx1` | 3,469.71 | 3,678.1 / 3,806.3 | 9.25× / 1.00× | 2,248.2 / 482.7 / 124.6 / 591.8 | 82 |
| `v62_dp1_bm0` | 3,405.06 | 3,642.3 / 3,735.1 | 9.42× / 1.02× | 2,237.8 / 463.3 / 108.3 / 583.4 | 82 |
| **`v62_dp1_bm1`** | **3,357.82** | 3,642.9 / 3,987.5 | **9.56× / 1.03×** | 2,243.2 / 443.2 / 90.5 / 581.1 | 82 |
| `search_mm_nig_ts_struct_v2` | 3,407.83 | 3,473.6 / 3,601.3 | 9.42× / 1.02× | 2,263.8 / 480.4 / 92.8 / 558.3 | **96** |
| `search_mm_nig_ts_struct` | 3,492.04 | 3,874.2 / 3,900.1 | 9.19× / 0.99× | 2,298.5 / 514.3 / 88.8 / 587.4 | 586 |
| `search_mm_nig_ts_compact` | 3,309.77 | 3,638.2 / 3,739.2 | 9.69× / 1.05× | 2,200.3 / **433.8** / **77.9** / 588.8 | 436 |
| **`search_mm_evo_elite`** | **3,282.10** | **3,407.6 / 3,434.9** | **9.78× / 1.06×** | **2,162.2** / 461.7 / 85.2 / 548.3 | 253 |
| `search_random_1x_multi` | 3,420.51 | 3,579.4 / 4,649.6 | 9.38× / 1.01× | 2,315.9 / 483.8 / 83.0 / **520.8** | 191 |

### Hypothesis Verdicts
- **H1 & H2 (`v62_dp1_bm1` / `v62_dp1_bm0`)**: **PARTIAL PASS / REGIME-SPECIFIC TRADE-OFF**:
  - `v62_dp1_bm1` beat unmodified v6.1 on `massive_sparse` (`3,916.49` vs `4,030.73 µs`, **`33.90×` POSIX, `1.03×` v6.1**) and `mixed_skew` (`3,357.82` vs `3,469.71 µs`, **`9.56×` POSIX, `1.03×` v6.1**), cutting `ipc_us` (`-10%`) and `recover_us` (`-6.8%`).
  - However, `batch_read_mix=1` regressed `hot_overwrite` (`1,883.05` vs `1,813.23 µs` for `v62_dp1_bm0`), showing `batch_read_mix` should be density-gated (`pa->dense_cnt == 0`) just like `prefetch_dist` in v6.1.
- **H3 (`search_mm_nig_ts_struct_v2` vs `search_mm_nig_ts_struct`)**: **PASS vs v6.1 `struct`, MIXED vs `mm_evo_elite`**:
  - `mm_nig_ts_struct_v2` selected **`ways=16, pf=8, dp=1, bm=0, pstep=2`** consistently on **both** seeds (`3001`, `3002`), decisively beating v6.1's un-denoised `mm_nig_ts_struct` on all 3 holdout regimes (`3,986.82` vs `4,290.34 µs` on `massive_sparse` with `6.7×` fewer overflows; `1,806.70` vs `1,829.25 µs` on `hot_overwrite`, #1 overall with P99 `1,892.0 µs`; `3,407.83` vs `3,492.04 µs` on `mixed_skew`).
  - `mm_evo_elite` also converged to `ways=16, pf=8, dp=1, bm=0, pstep=2` on both seeds and beat `struct_v2` on `massive_sparse` (`3,833.19`) and `mixed_skew` (`3,282.10`), though with a `2.23×` wider P99 tail on `hot_overwrite` (`4,221.4` vs `1,892.0 µs`).

## C — Competing Hypotheses & Recorded Failed Intermediate Candidates
1. **Recorded Failure 1 — Un-Gated `dense_ptrs[1024]` on `massive_sparse`**:
   - Accessing the 8 KiB `dense_ptrs[1024]` table unconditionally on `massive_sparse` (where `dense_cnt == 0`) polluted L1D and added `+83 µs`. Gating on `if (pa->dense_cnt != 0u)` eliminated the pollution.
2. **Recorded Failure 2 — Over-Aggressive `exec` Prefetching (`pa->vals` + `parent_pa->sector_bm`)**:
   - Adding 2 extra prefetches per op inside the `exec` loop saturated L1 fill buffers and regressed `exec_us` by `+47–74 µs`. Removing them while keeping `exec_ipc_consume`'s `m+2` prefetch yielded net wins.
3. **Next-Iteration Pivot (v6.3)**:
   - Density-gate `batch_read_mix` on `pa->dense_cnt == 0` so a single kernel captures both `v62_dp1_bm1`'s sparse/mixed gain and `v62_dp1_bm0`'s `hot_overwrite` gain, and combine `mm_evo_elite`'s elitist crossover with `mm_nig_ts_struct_v2`'s structural regularizer + finalist denoising.

## U — Uncertainties & Physical GPU Profiling Contract
- **`physical_gpu_ready = false`**: All timings above are CPU-only C11 (`pthreads` + AVX-512/AVX2) emulations on 2 virtualized Xeon cores with unfixed clock. Physical GPU HBM bandwidth, SM occupancy, warp divergence, and energy efficiency (J/op) remain **unmeasured**.
- **Physical GPU (`SM80+/SM90+`) Profiling Contract for `gno_v62_batchmix_megakernel.cu`**:

| # | `ncu` Metric | Target Property | Acceptance Criterion |
| :--- | :--- | :--- | :--- |
| 1 | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum` | `SharedStateV62` (`dense_ptrs`, `key_pipe`, `read_keys`) | Strictly `0` bank conflicts |
| 2 | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / requests` | Coalesced 128B `KeyBucket16` `cp.async` & dense fast-track | `<= 1.25` |
| 3 | `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` | 2-stage `cp.async` + `dense_ptrs[1024]` | Reduction vs v6.1 on `hot_overwrite` & `mixed_skew` |
| 4 | `smsp__inst_executed_pipe_alu.sum` | Deferred 32-lane `mix64_dev` waves (2 waves/64-op batch) | `>= 95%` active lane predication |
| 5 | `sm__warps_active.avg.pct_of_peak_sustained_active` & local loads | 11 KiB SMEM/CTA occupancy & zero register spills | Occupancy `>= 50%`, `0` local mem spills |
