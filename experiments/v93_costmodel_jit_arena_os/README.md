# v9.3 — GNO-COSTMODEL-JIT-ARENA-OS-IR (Bilinear Cost-Model 2-Tier Lazy JIT + Pre-Sized WaveArena + AVX-512DQ SoA Tier-0)

> **Execution Environment & Honesty Boundary**: All benchmarks and verification tests in this directory were executed on a CPU-only Linux x86_64 host (`Intel(R) Xeon(R) 6985P-C`, AVX-512F/VL/DQ, `gcc 12.2.0`, Python `3.11.2`). The accompanying CUDA specification (`gno_v93_costmodel_jit_megakernel.cu`) is an unexecuted device-side blueprint explicitly marked `physical_gpu_ready = false`. CPU-emulated timings must not be conflated with physical GPU throughput.

## Hypothesis (H)

Directly addressing the two empirical bottlenecks identified in `v9.2` (`cold_scc_batch_thresh = 512` deferring SCC on medium batches `B = 128..256`, and incremental `WaveArena` reallocating 5 times on mixed-batch streams), combining three targeted mechanisms:

1. **Innovation A — Bilinear `(B * K_affine)` Cost-Model 2-Tier Lazy JIT Gate**:
   - During `scan_block_metadata`, compute `K_affine` (`affine_instr_count`, total affine instructions in fusible runs satisfying `K >= min_blk_instr_for_fuse` and `r^2 <= 2K`) in $O(N)$ time with zero `Mat64` allocation.
   - In Mode `M4` (`GNO_V93_MODE_M4_V93_COSTMODEL_JIT`), compile directly to Tier-1 on a cold miss iff `(B >= cold_scc_min_b && (uint64_t)B * (uint64_t)K_affine >= cold_scc_bk_thresh)` (defaults: `cold_scc_min_b = 64`, `cold_scc_bk_thresh = 2048`); otherwise compile Tier-0 (zero `Mat64`, zero Tarjan SCC).
   - On L2->L1 promotion (`hit_count >= promote_hits`) or when a cached Tier-0 plan is hit with a qualifying `(B, K_affine)` pair, upgrade in-place to Tier-1.
2. **Innovation B — Single-Pass `max_B` Pre-Sized `WaveArena`**:
   - Before the dispatch loop in Mode `M4`, scan `cmds[0..n_cmds-1]` in $O(n_{\text{cmds}})$ to compute `max_B` and call `ensure_wave_arena` once, eliminating mid-stream `malloc`/`free` churn (`workspace_allocs: 5 -> 1` on `stream_mixed_batch_regime`, `2 -> 1` on `stream_deep_cold_scans`).
3. **Innovation C — AVX-512DQ Vectorized Tier-0 / Unfused SoA Execution**:
   - Vectorize `exec_unfused_segment_soa` with AVX-512DQ (`GNO_V93_HAS_AVX512`) for `OP_ADD`, `OP_SUB`, `OP_ADDI`, `OP_MULI`, `OP_MAC`, `OP_LOADI`, `OP_XOR`, `OP_XORI`, `OP_AND`, `OP_ANDI`, and `OP_OR` with portable scalar tails for non-multiple-of-8 batch sizes.

will:
- Eliminate mid-stream `WaveArena` reallocations (`workspace_allocs == 1` across all streams) and remove the significant `v9.2` regression on `stream_mixed_batch_regime`,
- Outperform `v9.1` eager (`M2`) and `v9.2` fixed-`B` lazy (`M3`) on unseen Held-Out Test generalization without policy overfitting,
- Preserve **bit-exact $\mathbb{Z}/2^{64}\mathbb{Z}$ equivalence** (`0` mismatches) against an independent Pure-Python serial multi-program stream oracle across all 5 modes, 3 ISA tiers, non-multiple-of-8 batch tails (`B = 1, 7, 13, 65`), and live version-epoch hot-patches.

## Test Protocol (T)

- **Controlled Modes** (all bit-identical in $\mathbb{Z}/2^{64}\mathbb{Z}$):
  - `M0_SCALAR_SERIAL` (`0`): Strict serial C scalar reference.
  - `M1_V86_COLD_NOCACHE` (`1`): `v8.6` cold baseline (monolithic `Mat64`, global taint, per-dispatch alloc/free).
  - `M2_V91_EAGER_L1L2` (`2`): `v9.1` eager L1/L2 + incremental `WaveArena` + fixed OCC windows (strongest prior eager baseline).
  - `M3_V92_FIXED_B_LAZY` (`3`): `v9.2` fixed-`B` lazy tiered JIT (`B < 512`) + incremental `WaveArena` + batch-conditioned OCC window.
  - `M4_V93_COSTMODEL_JIT` (`4`): `v9.3` bilinear `(B * K_affine)` cost-model lazy JIT + `max_B` pre-sized `WaveArena` + AVX-512DQ SoA Tier-0 + batch-conditioned OCC window.
- **Verification**:
  - 4-tier clean compilation (`-Wall -Wextra -Werror`): Native AVX-512 (`-O3 -march=native`), AVX2 (`-O3 -mavx2 -mno-avx512f`), Scalar (`-O3 -mno-avx -mno-avx2 -mno-avx512f`), and standalone ASan+UBSan (`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`).
  - Standalone ASan+UBSan C stress driver exercising non-multiple-of-8 tails (`B=1, 7, 13, 65`), bilinear `(B * K_affine)` gating, Tier-0->Tier-1 upgrades, `max_B` pre-sized `WaveArena`, and hot-patch invalidation on both `-march=native` (`avx512=1`) and `-mavx2 -mno-avx512f` (`avx512=0`): both exited cleanly (`ASAN_UBSAN_V93_COSTMODEL_JIT_CLEAN`, `allocs=1 t0=3 upg=3 dir=2 inv=1 xor=0x298f9a73011dbaa0`).
  - Combined unit tests (`python3 -m unittest tests/test_v93_costmodel_jit.py tests/test_v92_lazy_jit.py -v`): **`12/12` PASS** (`0` mismatches against `pure_python_stream_oracle`).
- **Benchmarking**:
  - Paired interleaved AB/BA benchmark (`reps=9`, 8 streams: 7 from `v9.2` plus `stream_deep_cold_scans`, exact two-sided binomial sign-test `p`-values) saved in `stream-v93.csv`.
  - Strictly separated Train (4 streams, `B=64..192`) vs. Held-Out Test (4 unseen streams including `stream_deep_cold_scans`, `stream_mixed_batch_regime`, `stream_hotpatch_churn`, and `stream_large_batch_compute`) 6-method equal-budget (`budget=16`) policy search saved in `search-compare-v93.csv`.

## Data (D)

### 1. Paired AB/BA Multi-Program OS Stream Benchmark (`stream-v93.csv`, CPU-emulated, `reps=9`, Native AVX-512)

| Stream | Dispatches (`B`) | `M0` Scalar (us) | `M1` v8.6 Cold (us) | `M2` v9.1 Eager (us) | `M3` v9.2 Lazy (us) | `M4` v9.3 CostModel (us) | `M4/M1` (wins, p) | `M4/M2` (wins, p) | `M4/M3` (wins, p) | `M2/M3/M4` Allocs | `M4` `t0/upg/dir` | Inv |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | ---: |
| `stream_hot_zipf_scc` | 64 (`256`) | 4952.86 | 4166.77 | 2725.22 | 2687.61 | **2674.91** | **1.558×** (9/9, p=0.00391) | 1.019× (6/9, p=0.50781) | 1.005× (4/9, p=1.0) | `1/1/1` | `4/4/0` | 0 |
| `stream_mixed_syscalls` | 64 (`256`) | 4553.06 | 3372.70 | 2710.86 | **2697.70** | 2707.26 | **1.246×** (9/9, p=0.00391) | 1.001× (5/9, p=1.0) | 0.996× (4/9, p=1.0) | `1/1/1` | `8/8/0` | 0 |
| `stream_scan_thrash` | 72 (`128`) | 2026.17 | 1685.43 | 1513.13 | **1426.95** | 1470.55 | **1.146×** (8/9, p=0.03906) | 1.029× (5/9, p=1.0) | 0.970× (3/9, p=0.50781) | `1/1/1` | `36/4/0` | 0 |
| `stream_hotpatch_churn` | 64 (`256`) | 4371.53 | 2974.90 | **2678.36** | 2716.84 | 2724.45 | **1.092×** (9/9, p=0.00391) | 0.983× (1/9, p=0.03906) | 0.997× (4/9, p=1.0) | `1/1/1` | `16/16/0` | **12** |
| `stream_small_batch_burst` | 96 (`64`) | 1299.11 | 1070.21 | **899.25** | 1034.89 | 903.35 | **1.185×** (9/9, p=0.00391) | 0.995× (3/9, p=0.50781) | 1.146× (7/9, p=0.17969) | `1/1/1` | `4/4/0` | 0 |
| `stream_large_batch_compute` | 24 (`1024`) | 9831.27 | 7706.53 | 4425.58 | **4387.59** | 4412.75 | **1.746×** (9/9, p=0.00391) | 1.003× (7/9, p=0.17969) | 0.994× (4/9, p=1.0) | `1/1/1` | `4/4/0` | 0 |
| `stream_mixed_batch_regime` | 36 (`64..1024`) | 5150.20 | 3851.46 | **2692.74** | 2818.79 | 2727.94 | **1.412×** (9/9, p=0.00391) | 0.987× (4/9, p=1.0) | 1.033× (7/9, p=0.17969) | **`5/5/1`** | `16/4/0` | 0 |
| `stream_deep_cold_scans` | 50 (`32..256`) | 1775.57 | 1358.78 | **1214.84** | 1279.73 | 1281.52 | **1.060×** (9/9, p=0.00391) | 0.948× (4/9, p=1.0) | 0.999× (4/9, p=1.0) | **`2/2/1`** | `15/3/13` | 0 |

### 2. Separated Train (4) vs. Held-Out Test (4) Policy Search (`search-compare-v93.csv`, `budget=16`)

Selected policy tuple for `M4`: `(cold_scc_bk_thresh, cold_scc_min_b, init_w_permille, indep_w_permille, indep_shrink, headroom, l1_cap, l2_cap, promote_hits)`.

| Method | Budget | Selected Policy | Train Geomean (us / vs M0) | Train Worst vs M0 | Held-Out Test Geomean (us / vs M0) | Held-Out Worst vs M0 |
| --- | ---: | --- | --- | ---: | --- | ---: |
| `v91_eager_default` (`M2`) | 0 | `M2_default` | `1127.29 us` (`1.292×`) | `1.214×` | `1665.81 us` (`1.616×`) | **`1.189×`** |
| `v92_lazy_default` (`M3`) | 0 | `M3_default` | `1135.71 us` (`1.282×`) | `1.186×` | `1609.32 us` (`1.673×`) | `1.152×` |
| `v93_costmodel_default` (`M4`) | 0 | `(2048, 64, 500, 1000, 400, 1500, 4, 16, 2)` | `1111.72 us` (`1.310×`) | `1.206×` | **`1603.67 us` (`1.679×`)** | `1.183×` |
| `random_b16` (`M4`) | 16 | `(2048, 32, 500, 750, 350, 1300, 8, 12, 3)` | `1081.92 us` (`1.346×`) | `1.228×` | `1646.15 us` (`1.636×`) | `1.179×` |
| `evo_geomean_b16` (`M4`) | 16 | `(2048, 128, 350, 750, 500, 1300, 8, 12, 3)` | **`1079.02 us` (`1.350×`)** | **`1.233×`** | `1609.57 us` (`1.673×`) | `1.150×` |
| `evo_cvar_b16` (`M4`) | 16 | `(2048, 128, 350, 750, 500, 1800, 8, 16, 2)` | `1086.40 us` (`1.340×`) | `1.210×` | `1695.00 us` (`1.589×`) | `1.165×` |

## Conclusions & Honest Trade-Offs (C)

1. **`max_B` Pre-Sized `WaveArena` eliminated mid-stream reallocations and closed the `v9.2` mixed-batch regression**: `M4` reduced `workspace_allocs` from `5 -> 1` on `stream_mixed_batch_regime` and `2 -> 1` on `stream_deep_cold_scans`. On `stream_mixed_batch_regime`, `M4` (`2727.94 us`) improved over `M3` (`2818.79 us`, `1.033×`, `7/9`) and closed the gap to `M2` (`2692.74 us`, `0.987×`, `4/9`, `p=1.0`), eliminating the statistically significant `0/9 (p=0.00391)` regression observed in `v9.2`.
2. **`v93_costmodel_default` (`M4`) achieved the strongest Held-Out Test generalization**: Across the 4 unseen Held-Out Test streams (`search-compare-v93.csv`), `v93_costmodel_default` reached **`1603.67 us` (`1.679×` vs `M0`, worst `1.183×`)**, outperforming `v91_eager_default` (`1.616×`), `v92_lazy_default` (`1.673×`, worst `1.152×`), and all 3 `budget=16` search methods (`random_b16` `1.636×`, `evo_geomean_b16` `1.673×`, `evo_cvar_b16` `1.589×`), with zero regressions below `1.15×`.
3. **`M4` consistently beats `M0` and `M1` (`v8.6`) across all 8 streams**: `M4` achieved `1.378×`–`2.228×` over `M0` and `1.060×`–`1.746×` over `M1` (`8/9`–`9/9`, `p <= 0.03906` on all 8 streams) with `0` bit-exact mismatches across all 3 ISA tiers and non-multiple-of-8 batch tails.
4. **Honest neutral/negative findings**:
   - **Legacy `r^2 <= 2K` fusibility filter**: In the 7 legacy `v9.2` program templates (`build_scc_wcc_tx_prog` with `r=12, K=24`; `build_scc_chain_tx_prog` with `r=11, K=25`; `build_cold_oneshot_prog` with `r=8, K=12`), `r^2 > 2K`, so `K_affine = 0` under the strict fusible-run guard. Consequently, on those 7 streams `M4` defers them to Tier-0 on first miss and promotes on `hit_count >= 2` (`t0/upg/dir = 4/4/0` on `stream_large_batch_compute`), whereas compact-subspace fusible programs (`r=4, K=16..48`) in `stream_deep_cold_scans` actively exercise both Tier-0 (`15`) and direct Tier-1 (`13`).
   - **`M4` vs `M2` (`v9.1` eager)**: Statistically tied on 7 of 8 streams (`0.948×`–`1.029×`, `p >= 0.17969`), and slightly slower on `stream_hotpatch_churn` (`0.983×`, `1/9`, `p=0.03906`) because 4 version-epoch hot-patches incur 16 two-stage Tier-0->Tier-1 transitions instead of direct Tier-1 compilation.
   - **`M4` vs `M3` (`v9.2` fixed-`B`)**: Faster on `stream_small_batch_burst` (`1.146×`, `7/9`, `p=0.17969`) and `stream_mixed_batch_regime` (`1.033×`, `7/9`, `p=0.17969`), and statistically tied on the remaining 6 streams (`0.970×`–`1.005×`, `p >= 0.50781`). On `stream_deep_cold_scans`, `M4` (`1281.52 us`) and `M3` (`1279.73 us`) tied (`0.999×`, `4/9`, `p=1.0`) because on this AVX-512 host, both AVX-512DQ Tier-0 and compact 4-register Tarjan SCC are fast relative to OCC transaction commit overhead.

## Unknowns & Next Steps (U)

- **Physical GPU validation**: `gno_v93_costmodel_jit_megakernel.cu` (`physical_gpu_ready = false`) has not been compiled with `nvcc` or benchmarked on physical GPU hardware.
- **Per-SCC fusibility relaxation**: Relaxing the block-level `r^2 <= 2K` pre-check to a per-connected-component check (`sum(r_c^2) <= 2K`) would allow disconnected 2-lane affine clusters (such as `build_scc_wcc_tx_prog`, 6 independent 2×2 SCCs with `sum(r_c^2) = 24 <= 48`) to fuse into Tier-1 SCCs and report non-zero `K_affine`.
