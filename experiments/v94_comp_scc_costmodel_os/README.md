# v9.4 — GNO-COMP-SCC-COSTMODEL-OS-IR (Component-Decomposed WCC SCC + Block-Diagonal Dyadic Cycles + Sticky-Tier-1 Hot-Patch)

> **Execution Environment & Honesty Boundary**: All benchmarks and verification tests in this directory were executed on a CPU-only Linux x86_64 host (`Intel(R) Xeon(R) 6985P-C`, AVX-512F/VL/DQ, `gcc 12.2.0`, Python `3.11.2`). The accompanying CUDA specification (`gno_v94_comp_scc_megakernel.cu`) is an unexecuted device-side blueprint explicitly marked `physical_gpu_ready = false`. CPU-emulated timings must not be conflated with physical GPU throughput.

## Hypothesis (H)

Directly addressing the three structural bottlenecks identified in `v9.3` (monolithic `r^2 <= 2K` rejecting disconnected multi-SCC affine clusters, monolithic $O((\sum_c d_c)^3)$ active-subspace dyadic cycle squaring, and two-stage Tier-0->Tier-1 churn on hot-patched Tier-1 services), combining three targeted mechanisms on top of `v9.3` (`M3`):

1. **Innovation A — $O(K)$ Zero-Alloc Register-Graph WCC Fusibility Relaxation (`sum_c r_c^2 <= 2K`)**:
   - In both `scan_block_metadata` and `compile_block_segments_tier1`, compute weakly connected components (WCCs) over registers `0..62` (strictly excluding constant lane `63` so `LOADI`/`ADDI`/`MULI` never spuriously merge components) using a stack-allocated 64-byte Union-Find (`uint8_t parent[64]`).
   - Fuse an affine run iff `K >= min_blk_instr_for_fuse && (sum_c r_c^2) * 1000 <= wcc_cost_budget_milli * K` (default `wcc_cost_budget_milli = 2000`, i.e., $\sum_c r_c^2 \le 2K$), allowing disconnected multi-SCC clusters (e.g., 6 independent 2×2 SCCs with `r=12, K=24`, where `r^2 = 144 > 48` fails `M3` but `sum(r_c^2) = 24 <= 48` passes `M4`) to fuse and report non-zero `K_affine`, while still rejecting chained single-component clusters (`r=11, K=25, r^2=121 > 50`).
2. **Innovation B — Block-Diagonal WCC Dyadic Cycle Exponentiation ($O(\sum_c d_c^3)$ vs $O((\sum_c d_c)^3)$)**:
   - In `ensure_cycle_powers`, partition active cycle registers `0..62` into WCCs (including constant lane `63` as the homogeneous coordinate in each component's $(d_c+1) \times (d_c+1)$ affine block) and square each component independently in $\mathbb{Z}/2^{64}\mathbb{Z}$, producing bit-exact identical dyadic powers $M^{2^p}$ with substantially fewer scalar MACs.
3. **Innovation C — Invalidation-Aware Sticky-Tier-1 Hot-Patch Fast-Recompile (`enable_sticky_tier1_hotpatch = 1`)**:
   - When a `(prog_id, prog_version)` version invalidation evicts an existing cache entry that was already `tier == 1` (L1 or L2), immediately compile the replacement `(prog_id, new_version)` directly to Tier-1 if `K_affine > 0` and `B >= cold_scc_min_b`, while maintaining `0` stale hits.

will:
- Unlock immediate Tier-1 dyadic exponentiation and large squaring MAC reductions on multi-SCC affine `LOOP_DEC` cycles (`stream_multi_scc_cycle_burst`),
- Improve unseen Held-Out Test generalization over `v9.3` (`M3`) without policy overfitting,
- Preserve **bit-exact $\mathbb{Z}/2^{64}\mathbb{Z}$ equivalence** (`0` mismatches) against an independent Pure-Python serial multi-program stream oracle across all 5 modes (`M0..M4`), 3 ISA tiers, non-multiple-of-8 batch tails (`B = 1, 7, 13, 65`), and live version-epoch hot-patches.

## Test Protocol (T)

- **Controlled Modes** (all bit-identical in $\mathbb{Z}/2^{64}\mathbb{Z}$):
  - `M0_SCALAR_SERIAL` (`0`): Strict serial C scalar reference.
  - `M1_V86_COLD_NOCACHE` (`1`): `v8.6` cold baseline (monolithic `Mat64`, global taint, per-dispatch alloc/free).
  - `M2_V91_EAGER_L1L2` (`2`): `v9.1` eager L1/L2 + incremental `WaveArena` + fixed OCC windows.
  - `M3_V93_COSTMODEL_JIT` (`3`): `v9.3` baseline (monolithic `r^2 <= 2K` bilinear `(B * K_affine)` cost-model JIT + `max_B` pre-sized `WaveArena` + AVX-512DQ SoA Tier-0).
  - `M4_V94_COMP_SCC` (`4`): `v9.4` full (`M3` + Innovations A, B, and C).
- **Verification**:
  - 4-tier clean C compilation (`-Wall -Wextra -Werror`): Native AVX-512 (`-O3 -march=native`), AVX2 (`-O3 -mavx2 -mno-avx512f`), Scalar (`-O3 -mno-avx -mno-avx2 -mno-avx512f`), and ASan+UBSan (`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`).
  - Standalone ASan+UBSan C stress runs on both Native AVX-512 (`avx512=1`) and AVX2 (`avx512=0`) exercising non-multiple-of-8 tails (`B=1, 7, 13, 65`), WCC fusibility relaxation, WCC block-diagonal cycle squaring, and sticky-Tier-1 invalidation: both exited cleanly (`ASAN_UBSAN_V94_COMP_SCC_CLEAN`, `allocs=1 wcc_f=3 sticky=1 inv=2 mac_mono=9360 mac_wcc=360 xor=0x261fc96ba45c882b`).
  - Combined unit and regression test suite (`python3 -m unittest tests/test_v90_unified_occ_scc.py tests/test_v91_persistent_os.py tests/test_v92_lazy_jit.py tests/test_v93_costmodel_jit.py tests/test_v94_comp_scc.py -v`): **`30/30` PASS** (`0` mismatches against `pure_python_stream_oracle`).
- **Benchmarking**:
  - Paired interleaved AB/BA benchmark (`reps=9`, Native AVX-512, 10 streams: 8 from `v9.3` plus `stream_multi_scc_wcc_tx` and `stream_multi_scc_cycle_burst`, exact two-sided binomial sign-test `p`-values) saved in `stream-v94.csv`.
  - Strictly separated Train (5 streams) vs. Held-Out Test (5 unseen streams) 6-method equal-budget (`budget=16`) policy search saved in `search-compare-v94.csv`.

## Data (D)

### 1. Paired AB/BA Multi-Program OS Stream Benchmark (`stream-v94.csv`, CPU-emulated, `reps=9`, Native AVX-512)

| Stream | Dispatches (`B`) | `M0` Scalar (us) | `M1` v8.6 Cold (us) | `M2` v9.1 Eager (us) | `M3` v9.3 CostModel (us) | `M4` v9.4 CompSCC (us) | `M4/M1` (wins, p) | `M4/M2` (wins, p) | `M4/M3` (wins, p) | `M4` `wcc_f` / `sticky` / `mac_red` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `stream_hot_zipf_scc` | 64 (`256`) | 4953.91 | 4199.89 | 2723.51 | **2720.92** | 2754.16 | **1.525×** (9/9, p=0.00391) | 0.989× (2/9, p=0.17969) | 0.988× (2/9, p=0.17969) | `1 / 0 / 1.0×` |
| `stream_mixed_syscalls` | 64 (`256`) | 4654.38 | 3498.48 | **2717.56** | 2769.07 | 2776.55 | **1.260×** (9/9, p=0.00391) | 0.979× (1/9, p=0.03906) | 0.997× (4/9, p=1.0) | `3 / 0 / 1.0×` |
| `stream_scan_thrash` | 72 (`128`) | 2105.86 | 1659.96 | 1557.70 | **1476.85** | 1540.63 | **1.077×** (9/9, p=0.00391) | 1.011× (4/9, p=1.0) | 0.959× (1/9, p=0.03906) | `1 / 0 / 1.0×` |
| `stream_hotpatch_churn` | 64 (`256`) | 4465.56 | 2981.17 | **2708.31** | 2727.96 | 2853.24 | **1.045×** (8/9, p=0.03906) | 0.949× (0/9, p=0.00391) | 0.956× (2/9, p=0.17969) | `4 / 3 / 1.0×` |
| `stream_small_batch_burst` | 96 (`64`) | 1450.56 | 1131.92 | **946.70** | 953.80 | 972.37 | **1.164×** (9/9, p=0.00391) | 0.974× (0/9, p=0.00391) | 0.981× (1/9, p=0.03906) | `2 / 0 / 1.0×` |
| `stream_large_batch_compute` | 24 (`1024`) | 9922.80 | 8194.36 | 4666.80 | **4658.64** | 4753.86 | **1.724×** (9/9, p=0.00391) | 0.982× (3/9, p=0.50781) | 0.980× (5/9, p=1.0) | `1 / 0 / 1.0×` |
| `stream_mixed_batch_regime` | 36 (`64..1024`) | 4811.19 | 3515.95 | 2541.12 | **2481.10** | 2524.03 | **1.393×** (9/9, p=0.00391) | 1.007× (5/9, p=1.0) | 0.983× (1/9, p=0.03906) | `5 / 0 / 1.0×` |
| `stream_deep_cold_scans` | 50 (`32..256`) | 1783.46 | 1382.26 | 1382.53 | 1320.28 | **1319.77** | 1.047× (5/9, p=1.0) | 1.048× (6/9, p=0.50781) | 1.000× (3/9, p=0.50781) | `1 / 0 / 1.0×` |
| `stream_multi_scc_wcc_tx` | 64 (`256`) | 4727.43 | 2571.56 | **2485.06** | 2507.42 | 2560.92 | **1.004×** (8/9, p=0.03906) | 0.970× (2/9, p=0.17969) | 0.979× (3/9, p=0.50781) | `4 / 0 / 1.0×` |
| `stream_multi_scc_cycle_burst` | 48 (`256`) | 25790.01 | 7470.74 | **3665.01** | 5977.05 | 3736.77 | **1.999×** (9/9, p=0.00391) | 0.981× (4/9, p=1.0) | **1.600×** (9/9, p=0.00391) | `16 / 0 / 21.24×` |

All 10 streams maintained `workspace_allocs == 1` in `M3` and `M4` (vs `5` in `M2` on `stream_mixed_batch_regime` and `2` on `stream_deep_cold_scans`) and `0` bit-exact mismatches across all 5 modes.

### 2. Separated Train (5) vs. Held-Out Test (5) Policy Search (`search-compare-v94.csv`, `budget=16`)

Selected policy tuple for `M4`: `(cold_scc_bk_thresh, cold_scc_min_b, wcc_cost_budget_milli, enable_sticky_tier1_hotpatch, init_w_permille, indep_w_permille, indep_shrink, headroom, l1_cap, l2_cap, promote_hits)`.

| Method | Budget | Selected Policy | Train Geomean (us / vs M0) | Train Worst vs M0 | Held-Out Test Geomean (us / vs M0) | Held-Out Worst vs M0 |
| --- | ---: | --- | --- | ---: | --- | ---: |
| `v91_eager_default` (`M2`) | 0 | `M2_default` | `1227.53 us` (`1.377×`) | **`1.174×`** | **`1641.80 us` (`2.244×`)** | **`1.196×`** |
| `v93_costmodel_default` (`M3`) | 0 | `M3_default` | **`1224.91 us` (`1.380×`)** | `1.160×` | `1862.70 us` (`1.978×`) | `1.190×` |
| `v94_comp_scc_default` (`M4`) | 0 | `(2048, 64, 2000, 1, 500, 1000, 400, 1500, 4, 16, 2)` | `1257.46 us` (`1.344×`) | `1.166×` | `1740.36 us` (`2.117×`) | `1.130×` |
| `random_b16` (`M4`) | 16 | `(3072, 64, 2000, 0, 750, 1000, 350, 1800, 4, 24, 2)` | `1240.12 us` (`1.363×`) | `1.166×` | `1903.24 us` (`1.936×`) | `1.086×` |
| `evo_geomean_b16` (`M4`) | 16 | `(4096, 32, 2000, 0, 500, 750, 400, 1800, 8, 12, 2)` | `1279.40 us` (`1.321×`) | `1.131×` | `1842.45 us` (`1.999×`) | `1.100×` |
| `evo_cvar_b16` (`M4`) | 16 | `(3072, 32, 2000, 1, 750, 750, 500, 1800, 4, 12, 3)` | `1305.30 us` (`1.295×`) | `1.088×` | `1856.04 us` (`1.985×`) | `1.076×` |

## Conclusions & Honest Trade-Offs (C)

1. **Major win on multi-SCC affine `LOOP_DEC` cycles (`stream_multi_scc_cycle_burst`)**: `M4` achieved **`3736.77 us` vs `M3`'s `5977.05 us` (`1.600×`, `9/9`, `p = 0.00391`)**, **`6.902×` over `M0`**, and **`1.999×` over `M1` (`9/9`)**. WCC fusibility unlocked `K_affine > 0` for all 16 multi-SCC cycle programs (`wcc_f = 16`, `dir = 16`) so the bilinear cost model compiled them directly to Tier-1 for $O(\log T)$ dyadic exponentiation, while block-diagonal WCC squaring reduced cycle-power MACs by **`21.24×`** (`252,288` monolithic MACs -> `11,880` WCC MACs).
2. **`v94_comp_scc_default` (`M4`) beats `v93_costmodel_default` (`M3`) and all search baselines on Held-Out Test**: Across the 5 unseen Held-Out Test streams (`search-compare-v94.csv`), `v94_comp_scc_default` reached **`1740.36 us` (`2.117×` vs `M0`)**, outperforming `v93_costmodel_default` (`1862.70 us`, `1.978×`), `random_b16` (`1.936×`), `evo_geomean_b16` (`1.999×`), and `evo_cvar_b16` (`1.985×`).
3. **Honest negative/neutral finding — single-pass WCC fusion vs in-place AVX-512DQ SoA**:
   - On single-pass multi-SCC blocks (`stream_multi_scc_wcc_tx`, `stream_hotpatch_churn`, `stream_small_batch_burst`, `stream_scan_thrash`), `M4` was `1.2%`–`5.1%` slower than `M2`/`M3` (`0.949×`–`0.989×`).
   - Root cause verified directly in `stream-v94.csv`: fusing a single-pass `r=12, K=24` (`K/r = 2.0`) disconnected cluster incurs ~`5 us`/program `Mat64`+Tarjan compile overhead (`m4_compile_us = 24.33 us` vs `m3_compile_us = 5.16 us` on `stream_multi_scc_wcc_tx`, and `59.06 us` vs `38.11 us` on `stream_hotpatch_churn`) plus `S_tmp` staging copies in `apply_scc_contiguous`, whereas `M3` rejected `r^2 = 144 > 48` and executed the 24 instructions in-place via AVX-512DQ `exec_unfused_segment_soa` with zero `S_tmp` copy-back.
   - Similarly, on `stream_multi_scc_cycle_burst`, `M2` (`3665.01 us`) and `M4` (`3736.77 us`) are statistically tied (`0.981×`, `4/9`, `p = 1.0`), because `M2` eagerly compiles cycles without paying the `Mat64` segment-fusion cost on the loop body (`m2_compile_us = 427.90 us` vs `m4_compile_us = 525.03 us`). On Held-Out Test, `v91_eager_default` (`M2`, `1641.80 us`, `2.244×`) led `v94_comp_scc_default` (`1740.36 us`, `2.117×`) due to this same single-pass `K/r = 2` fusion overhead on `stream_hotpatch_churn`.
4. **Telemetry & Bit-Exactness Verified**:
   - Innovation A fused `1`–`16` WCC-relaxed runs per stream (`wcc_f`) while keeping chained 11-reg clusters rejected.
   - Innovation B reduced dyadic cycle squaring MACs by `21.24×` on `stream_multi_scc_cycle_burst` (and exact `26.0×` / `20.0×` in unit tests on 6×2×2 and 5×3×3 cycles).
   - Innovation C triggered `3` sticky-Tier-1 hot-patch recompiles on `stream_hotpatch_churn` (and `3/3` in unit tests at `B=64` where `B * K_affine < 2048` would otherwise drop back to Tier-0) with `0` stale hits.

## Unknowns & Next Steps (U)

- **Physical GPU validation**: `gno_v94_comp_scc_megakernel.cu` (`physical_gpu_ready = false`) has not been compiled with `nvcc` or benchmarked on physical GPU hardware.
- **Cycle-aware & depth-aware WCC fusion gate (`v9.5` candidate)**: Restricting WCC segment fusion (`sum_c r_c^2 <= budget * K`) to deeper affine runs (`K / sum_c r_c >= 4`, where matrix-vector contraction strictly beats in-place AVX-512DQ SoA) while still using WCC `K_affine` to trigger direct Tier-1 dyadic `LOOP_DEC` compilation would capture the full `1.600×` multi-SCC cycle speedup and `21.24×` MAC reduction without paying the single-pass `K/r = 2` `Mat64`+`S_tmp` compile/copy overhead.
