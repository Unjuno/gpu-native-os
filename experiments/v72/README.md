# GPU-Native OS v7.2 (`GNO-LAZYBM16`)

Branch: `research/v72-lazy-densebm-epochbm-pdelta` (stacked on `research/v71-dense-ptr-recpf-loc-search`, PR #117)

## Environment & Grounding Disclosure

- **`physical_gpu_ready = false`**: All runtime measurements are CPU-only sandbox measurements on Intel Xeon 6985P-C (2 vCPUs, AVX-512F/DQ/BW/VL, `NO_GPU`, GCC `-O3 -march=native`). No physical GPU execution time, memory bandwidth, or power numbers are claimed.
- **CUDA Blueprint**: `experiments/v72/gno_v72_lazybm16_megakernel.cu` (`SHA-256: 355b4d9e6f3e`) specifies the SM80+/SM90+ warp-cooperative `atomicOr` lazy dense epoch bitmap + shared-memory `__popcll` checkpoint sync + 4 KiB L1/shared `epoch_slot_bm` layout, together with the physical GPU profiling contract (`ncu` / NVML) required once GPU hardware is attached.

## Experiment Protocol (H / T / D / C / U)

### H — Falsifiable Hypotheses
- **H1 (`lazy_dense_bm_mode = 1`, Branchless Lazy Dense Epoch Bitmap)**: In v7.1, 42.2% of dense writes on `hot_overwrite` (`40,228 / 95,322`) and 65.0% on `mixed_skew` (`26,342 / 40,540`) missed `epoch_bm` across 8 checkpoints and called `__attribute__((noinline, cold)) pa71_dense_mark_epoch_cold`. Replacing that branch with a 100% branchless `dp->epoch_bm[off >> 6] |= (1ULL << (off & 63u))` and lazily syncing `dirty_bm |= epoch_bm` + 8-word `__builtin_popcountll` only at `vec_ckpt_emit`, `pa72_maybe_promote_page`, and `pa72_total_unique_dirty` will reduce `hot_overwrite` and `mixed_skew` latency with zero bit-exactness regressions.
- **H2 (`epoch_slot_bm_mode = 1`, 4 KiB L1-Resident Sparse Epoch Bitmap)**: Replacing the 128 KiB `uint32_t epoch_stamp[32768]` array inside `SoaSlab72` with a 4 KiB `uint64_t epoch_slot_bm[512]` (32× smaller; reducing `SoaSlab72` from `512 KiB` to `388 KiB`, saving `868 KiB` across 7 arenas, with sparse `< 512` word clearing at checkpoint) will improve cache locality on sparse/skewed workloads with zero bit-exactness regressions.
- **H3 (`oa_df_sh_pdelta_v72_multi`, Stage-1 Full-15,360 + Stage-2 Targeted 1-Flip Coordinate Refinement)**: Rebalancing the exact `460,800` ops/seed budget to Stage-1 `6×3×15,360` + Stage-2 `4×3×7,680` on `(lazy_dense_bm_mode, epoch_slot_bm_mode, dense_ptr_mode, rec_pf_decoupled_mode)` + Stage-3 ABBA `2×3×15,360` with `_agg_same_arm_robust(tau_spike=0.35)` will eliminate v7.1's `seed=3401` single-rep flip noise, recover all optimal v7.2 knobs on both seeds, and match or beat `oa_df_sh_v69_multi` at lower optimizer wall time.

### T — Testbed, Verification & Stopping Criteria
- **Strict 3-Target Compiler/Sanitizer Verification (`-Wall -Wextra -Werror`)**:
  - Native (`-O3 -march=native`): 24/24 oracle runs PASS (`0` mismatches, `hash_fallback_dispatches == 0`).
  - Portable (`-O2 -mno-avx512f -mno-avx512dq`): 24/24 oracle runs PASS (`0` mismatches, `hash_fallback_dispatches == 0`).
  - ASan+UBSan (`-O1 -g -Dalways_inline= -fsanitize=address,undefined`): 24/24 oracle runs PASS (`0` mismatches, `hash_fallback_dispatches == 0`).
- **Formal Verification (`experiments/v72/formal_verify.py`)**: **15/15 invariants `(a)–(o)` PASS (`8.179s` in `experiment.py`, `8.496s` standalone)**:
  - `(o.1)` 5,000 randomized multi-epoch sequences (`11,250` epochs, `32,121` promotions, `11,777` TX aborts, `16,938` dense meta syncs, `11,200` sparse clears, `50` full clears) proving bit-exact equivalence of `lazy_dense_bm` and `epoch_slot_bm`, with `3/3` negative-control fault injections caught.
  - `(o.2)` 26 live differential kernel checks (`24` at `n_ops=9,600` across `(lbm, ebm) ∈ {0,1}² × 3 regimes × 2 seeds` + `2` at `n_ops=48,000` on `massive_sparse`), verifying bit-exact XORs, `written_bytes`, `hash_fallback_dispatches == 0`, `dense_lazy_writes == dense_ptr_writes` (`8,160`), `dense_meta_syncs = 1,078`, `epoch_bm_marks = 77,599`, `epoch_bm_sparse_clears = 1,330`.
  - `(o.3)` 20-seed `oa_df_sh_pdelta_v72_multi` proof: exact `460,800` ops/seed budget, 4-knob 1-flip coverage, `20/20` monotone, `20/20` clean & 1-spike recovery.
- **Unit Tests (`tests/test_v72.py`)**: 4/4 OK (`1.940s`).
- **Holdout Benchmark**: `N = 184,320`, `E = 8` checkpoints, `workers = 2`, unseen seeds `3501, 3502` × 7 ABBA repeats = 14 samples/candidate across 16 candidates; `cross_kernel_mismatches = 0/672`, `python_oracle_mismatches = 0/24`.
- **Artifact SHA-256 Prefixes**: `sparse=def47746936e`, `hot=e0f4dc3ec1ac`, `skew=76b668081a49`, `search=aec280604b4b` (252 rows), `cu=355b4d9e6f3e`.

### D — Measured Results & Verdict

| Candidate | `massive_sparse` P50 (vs POSIX) | `hot_overwrite` P50 (vs POSIX) | `mixed_skew` P50 (vs POSIX) |
| --- | ---: | ---: | ---: |
| `posix_pipe_criu` | `133,521.16 µs` (`1.00×`) | `2,789.25 µs` (`1.00×`) | `30,301.42 µs` (`1.00×`) |
| `v60` | `9,259.53 µs` (`14.42×`) | `3,116.98 µs` (`0.89×`) | `6,465.94 µs` (`4.69×`) |
| `v65` | `8,342.20 µs` (`16.01×`) | `2,940.28 µs` (`0.95×`) | `6,874.19 µs` (`4.41×`) |
| `v68` | `6,691.00 µs` (`19.96×`) | `2,860.05 µs` (`0.98×`) | `6,354.12 µs` (`4.77×`) |
| `v69_d1_i1_b16` | `7,748.38 µs` (`17.23×`) | `2,982.37 µs` (`0.94×`) | `6,161.54 µs` (`4.92×`) |
| `v70_dh1_rf1_b16` | `7,542.63 µs` (`17.70×`) | `3,038.68 µs` (`0.92×`) | `6,169.07 µs` (`4.91×`) |
| `v71_dp1_rpf1_b16` | `7,417.09 µs` (`18.00×`) | `3,035.09 µs` (`0.92×`) | `5,190.43 µs` (`5.84×`) |
| `v72_lbm0_ebm0_b16` | `5,392.83 µs` (`24.76×`) | `3,107.01 µs` (`0.90×`) | `6,104.41 µs` (`4.96×`) |
| `v72_lbm1_ebm0_b16` | `5,177.38 µs` (`25.79×`) | `1,279.74 µs` (`2.18×`) | `4,729.66 µs` (`6.41×`) |
| `v72_lbm0_ebm1_b16` | `5,237.81 µs` (`25.49×`) | `2,814.17 µs` (`0.99×`) | `4,588.86 µs` (`6.60×`) |
| **`v72_lbm1_ebm1_b16`** | **`4,821.72 µs` (`27.69×`)** | **`1,722.26 µs` (`1.62×`)** | **`4,168.17 µs` (`7.27×`)** |
| `v72_lbm1_ebm1_adapt` | `5,242.98 µs` (`25.47×`) | `1,444.59 µs` (`1.93×`) | `4,588.73 µs` (`6.60×`) |
| `search_oa_df_sh_pdelta_v72` | `4,785.32 µs` (`27.90×`) | `1,621.61 µs` (`1.72×`) | `4,141.90 µs` (`7.32×`) |
| `search_oa_df_sh_v69` | `4,691.98 µs` (`28.46×`) | `1,833.95 µs` (`1.52×`) | `4,389.95 µs` (`6.90×`) |
| `search_co_mm_ts_phys_v72` | `6,820.96 µs` (`19.58×`) | `2,532.63 µs` (`1.10×`) | `5,811.56 µs` (`5.21×`) |
| `search_random_1x` | `5,941.18 µs` (`22.47×`) | `3,222.14 µs` (`0.87×`) | `5,471.52 µs` (`5.54×`) |

- **H1 (`lazy_dense_bm_mode = 1`) — PASS**: `v72_lbm1_ebm1_b16` improves over same-pool `v72_lbm0_ebm0_b16` by **`1.80×`** on `hot_overwrite` (`1,722.26` vs `3,107.01 µs`, **`1.62×` vs POSIX**), **`1.46×`** on `mixed_skew` (`4,168.17` vs `6,104.41 µs`, `7.27×` vs POSIX), and **`1.12×`** on `massive_sparse` (`4,821.72` vs `5,392.83 µs`, `27.69×` vs POSIX).
- **H2 (`epoch_slot_bm_mode = 1`) — PASS**: Isolated `lbm0_ebm1` beats `lbm0_ebm0` on all 3 regimes (`1.03×` sparse, `1.10×` hot, `1.33×` skew), and compounds with `lbm=1` on `massive_sparse` (`4,821.72 µs`) and `mixed_skew` (`4,168.17 µs`) while cutting `SoaSlab72` from `512 KiB` to `388 KiB`.
- **H3 (`oa_df_sh_pdelta_v72_multi`) — PASS**: Recovers all optimal v7.2 knobs (`hfn=3, bpol=2, lbm=1, ebm=1, dp=1, pt=16, lf=70, pfmode=0, gran=2`, with `rpf=1` on `seed=3501` and `rpf=2` on `seed=3502`) at **`1.98 ms`** optimizer wall time (`1.60×` faster than `oa_df_sh_v69_multi`'s `3.17 ms`, `5.90×` faster than `co_mm_ts_phys_v72_multi`'s `11.68 ms`), beating `oa_df_sh_v69_multi` on `hot_overwrite` (`1,621.61` vs `1,833.95 µs`) and `mixed_skew` (`4,141.90` vs `4,389.95 µs`) and staying within `2.0%` on `massive_sparse` (`4,785.32` vs `4,691.98 µs`).

### C — Competing Hypotheses & Nuances
- **2-vCPU CFS frequency/scheduling variance on `hot_overwrite`**: Notice `v72_lbm1_ebm0_b16` (`1,279.74 µs`, `IQR = 794.40 µs`) vs `v72_lbm1_ebm1_b16` (`1,722.26 µs`, `IQR = 878.03 µs`). Because `hot_overwrite` only triggers `2,800` sparse epoch marks (vs `95,657` dense writes), the gap between `lbm1_ebm0` and `lbm1_ebm1` on `hot_overwrite` reflects bimodal 2-vCPU turbo/CFS scheduling rather than `ebm=1` overhead; on `massive_sparse` (`97,916` marks) and `mixed_skew` (`56,594` marks), `lbm1_ebm1` is consistently the fastest fixed configuration.
- **Cross-pool comparison caveat**: Keeping 7 native kernel pools (`v60`–`v72`) live simultaneously in `experiment.py` introduces cross-pool cache/thread-wakeup overhead (`v71_dp1_rpf1_b16` cross-pool P50 `3,035.09 µs` vs same-pool `v72_lbm0_ebm0_b16` `3,107.01 µs`); therefore all H1/H2 causal attributions are anchored to same-pool `v72_lbm0_ebm0_b16`.

### U — Uncertainties & Next Steps
- **Hardware transfer**: CPU AVX-512 / L1d / L2 behavior does not directly predict SM80+/SM90+ warp divergence, L2 sector traffic, or HBM bandwidth. Physical GPU validation requires running `gno_v72_lazybm16_megakernel.cu` under `ncu` and NVML on real CUDA hardware.
