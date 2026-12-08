# GPU-Native OS v7.1 (`GNO-DPTR16`)

**Branch**: `research/v71-dense-ptr-recpf-loc-search` (stacked on `research/v70-dense-hot-recfast-huber-irls`, PR #109)  
**Hardware Disclosure**: **`physical_gpu_ready = false`** — all runtime measurements below were collected on a CPU-only Linux sandbox (2-vCPU Intel Xeon 6985P-C, AVX-512F/DQ/BW/VL, no physical GPU). `gno_v71_dptr16_megakernel.cu` (`SHA-256: 6f9c91ebd5f8`) is an unexecuted SM80+/SM90+ CUDA blueprint for future physical-GPU validation.

## Experimental Protocol

### H — Falsifiable Hypotheses
- **H1 (`dense_ptr_mode = 1` vs `0`)**: Replacing `dense_slot[pg]` + `dense_pool[di - 1u]` (non-power-of-2 `imul $4232`) with a 64B-aligned `DensePage71` (`4,288 B`, `posix_memalign(64)`) and direct `DensePage71 *dense_ptr[1024]` table (sparsely reset via `dense_list[]`, touching 0 bytes when `dense_cnt == 0`) plus cold-outlined `pa71_dense_mark_epoch_cold` and zero-hot-path-instruction `dense_epoch_fast_hits` derivation reduces `hot_overwrite` latency enough to achieve parity with or beat `posix_pipe_criu`, with zero regression on sparse regimes and bit-exact integer/telemetry parity.
- **H2 (`rec_pf_decoupled_mode = 1, 2` vs `0`)**: Decoupling recovery prefetching from `prefetch_mode == GNO_GT_PF_OFF`—issuing Phase-A `PREFETCHW` on `key_gen[]` + `val[]` (newest segment) and read-only `PREFETCHT1` on `key_gen[]` (older segments) for `total_recs >= 1024`, and evaluating the 4-offset `m4` sector-mask fast-skip before `do_pf_b` in Phase-B—reduces `recover_us` on sparse/skew regimes without hurting `hot_overwrite`.
- **H3 (`oa_df_sh_loc_v71_multi`, equal-op `460,800` ops/seed)**: Replacing v7.0's failed global linear Huber-IRLS extrapolation (`d=19` vs `N=24`) with 3-stage Orthogonal-Array screening (`8 × 3 × 7,680`) + greedy 1-flip coordinate refinement (`8 × 3 × 7,680`) + high-fidelity ABBA verification with same-arm spike rejection (`2 × 3 × 15,360`, `tau_spike = 0.35`) recovers optimal configurations without over-extrapolation and beats `co_mm_ts_phys_v71_multi` and `random_1x_multi` at equal op budget.

### T — Testbed, Verification & Samples
- **Host**: Linux x86_64, Intel Xeon 6985P-C (2 vCPUs, AVX-512F/DQ), GCC `-O3 -march=native -Wall -Wextra -Werror`, `physical_gpu_ready = false`.
- **Correctness & Sanitizer Matrix**:
  - **3-target strict builds (`-Wall -Wextra -Werror`)**: Native `48/48 PASS`, Portable (`-O2 -mno-avx512f -mno-avx512dq`) `48/48 PASS`, ASan+UBSan (`-O1 -g -Dalways_inline= -fsanitize=address,undefined`) `48/48 PASS`.
  - **Formal Verification (`experiments/v71/formal_verify.py`)**: **14/14 invariants `(a)–(n)` PASS** (`6.719s` in `experiment.py`). Invariant `(n)` verified 5,000 randomized `PackedArena71` sequences (`500` pool saturations, `5,684` TX aborts, `4,500` sparse resets, `500` saturated resets, `1,000` replays, `3/3` negative controls caught), `40` live C-kernel differential checks (`18/18` `dense_epoch_fast_hits` parity checks between `dp=0` and `dp=1`), and `20/20` Stage-2 coordinate refinement monotonicity + clean/1-spike recovery proofs (vs `20/20` failures of v7.0 global linear Huber-IRLS on the same non-additive surface).
  - **Unit Tests (`tests/test_v71.py`)**: **4/4 OK (`1.406s`)**.
- **Search & Holdout**: Equal-op search (`460,800` ops/seed, seeds `3401, 3402`); 16-candidate ABBA holdout (`N = 184,320`, `E = 8`, seeds `3401, 3402`, 14 samples/candidate); `cross_kernel_mismatches = 0/672`, `python_oracle_mismatches = 0/36`.
- **Checksums (SHA-256 prefix)**: `sparse=61beaab71d50`, `hot=ba0a6f020b3b`, `skew=04d70e841e78`, `search=a1d32a1fd162` (288 rows), `cu=6f9c91ebd5f8`.

### D — Measured Results & Pass/Fail Decisions

#### Holdout Latency P50 (µs, `N = 184,320`, `E = 8`, 14 ABBA samples/cand, `physical_gpu_ready = false`)

| Candidate | `massive_sparse` (µs) | `hot_overwrite` (µs) | `mixed_skew` (µs) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `posix_pipe_criu` | 140,006.79 | 2,712.38 | 32,827.95 | Minimal-CPU POSIX baseline |
| `v60` | 12,236.91 | 3,196.76 | 7,969.34 | Historical v6.0 baseline |
| `v65` | 9,373.34 | 2,862.80 | 6,903.28 | Split-SoA B16 baseline |
| `v68` | 9,291.80 | 2,959.19 | 6,628.73 | Compact undo + rec_b16 |
| `v69_d1_i1_b16` | 8,129.78 | 3,051.98 | 6,561.87 | Dense-opt + IPC inc-hash |
| `v70_dh1_rf1_b16` | 7,792.43 | 2,947.27 | 6,481.26 | Cross-pool v7.0 baseline |
| `v71_dp0_rpf0_b16` | 7,405.89 | 2,794.90 | 5,834.78 | Same-pool v7.0 baseline (`dp=0, rpf=0`) |
| `v71_dp1_rpf0_b16` | 5,991.02 | 2,687.66 | 5,065.49 | H1 only (`1.01×` vs POSIX on `hot_overwrite`) |
| `v71_dp0_rpf1_b16` | 5,227.35 | 2,585.35 | 4,530.90 | H2a only (`rec_us: 1,122.8 -> 1,052.9 µs` sparse) |
| **`v71_dp1_rpf1_b16`** | **5,004.42** | **2,561.45** | **4,445.45** | **v7.1 default: `27.98× / 1.06× / 7.38×` vs POSIX; `1.48× / 1.09× / 1.31×` vs `dp0_rpf0`; `1.56× / 1.15× / 1.46×` vs `v70`** |
| `v71_dp1_rpf2_b16` | 4,886.54 | 2,567.05 | 4,458.05 | H1 + H2ab (`rec_us` slightly slower on `mixed_skew`: `979.1` vs `918.3 µs`) |
| `v71_dp1_rpf1_adapt` | 5,346.38 | 2,593.78 | 4,792.68 | Adaptive B4/B16 |
| `search_oa_df_sh_loc_v71` | 4,776.27 | 2,571.75 | 4,456.70 | Equal-op `460,800` (`2.60 ms` wall, 16 cfgs) |
| `search_oa_df_sh_v69` | 4,768.27 | 2,543.41 | 4,400.55 | Equal-op `460,800` (`3.30 ms` wall, 8 cfgs) |
| `search_co_mm_ts_phys_v71` | 6,669.11 | 2,668.88 | 5,627.99 | Equal-op `460,800` (`11.98 ms` wall, 18 cfgs) |
| `search_random_1x` | 7,527.79 | 3,780.79 | 6,654.22 | Equal-op `460,800` (`0.19 ms` wall, 10 cfgs) |

- **H1 (`dense_ptr_mode = 1`) — PASS**: First-ever win over `posix_pipe_criu` on `hot_overwrite` (`2,687.66` vs `2,712.38 µs` alone; `2,561.45` vs `2,712.38 µs` [`1.06×` vs POSIX] combined with `rpf=1`), plus `1.15×` on `mixed_skew` and `1.24×` on `massive_sparse` vs same-pool `dp0_rpf0`, with exact `dense_epoch_fast_hits` parity and `0` mismatches.
- **H2 (`rec_pf_decoupled_mode = 1` default; `2` ablation) — PASS (`mode=1`), NEUTRAL/MIXED (`mode=2`)**: `rpf=1` reduced `recover_us` on `massive_sparse` (`1,122.8 -> 1,046.9 µs`) and `mixed_skew` (`1,063.7 -> 918.3 µs`) while issuing `1,081` / `574` decoupled Phase-A batches (`8,216` / `4,362` prefetched `val[]` lines). `rpf=2` slightly improved `massive_sparse` total (`4,886.54 µs`) but slightly increased `mixed_skew` `recover_us` (`979.1` vs `918.3 µs`), so `rec_pf_decoupled_mode = 1` is retained as the default.
- **H3 (`oa_df_sh_loc_v71_multi`) — PARTIAL PASS / TIE vs `oa_df_sh_v69_multi`**: Decisively fixed v7.0's Huber-IRLS over-extrapolation failure, beating `co_mm_ts_phys_v71_multi` and `random_1x_multi` across all 3 regimes at lower optimizer wall-clock overhead (`2.60 ms` vs `3.30 ms` for `v69`, `11.98 ms` for `co_mm_ts`) and 2× config coverage (`16` vs `8`).

### C — Competing Hypotheses & Honest Limitations
- **Why `oa_df_sh_v69_multi` slightly edged `oa_df_sh_loc_v71_multi` (`2,543.41` vs `2,571.75 µs` hot; `4,400.55` vs `4,456.70 µs` skew)**: On `seed=3401`, `oa_df_sh_loc_v71_multi`'s Stage-2 coordinate flip evaluated `dp=0` vs `dp=1` at `N=7,680` ops (single rep), where a ~4% binary knob effect was masked by single-replicate scheduling noise; `oa_df_sh_v69_multi` evaluated at `N=15,360` ops and hit `dp=1, rpf=1` on both seeds. Future v7.2 search should pair low-fidelity screening with paired ABBA flips on high-leverage binary knobs.
- **Cross-pool vs Same-pool**: `v70_dh1_rf1_b16` runs in its own worker pool (`GnoV70NativeKernel`) while `v71_dp0_rpf0_b16` shares `GnoV71NativeKernel`'s pool; both baselines are reported side-by-side.

### U — Measurement Uncertainties & Physical GPU Contract
- 2-vCPU cloud VM scheduling introduces IQR variance (e.g., `massive_sparse` IQR `848–1,877 µs`), mitigated by 14-sample interleaved ABBA ordering and median/P95 reporting.
- Physical GPU throughput, L2/DRAM bandwidth, warp divergence, and power/energy remain unmeasured (`physical_gpu_ready = false`) until `gno_v71_dptr16_megakernel.cu` is profiled on SM80+/SM90+ hardware with `ncu` and NVML.
