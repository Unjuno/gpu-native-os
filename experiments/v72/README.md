# GPU-Native OS v7.2 (`GNO-TELEM16`)

Stacked on v7.1 (`GNO-COMPACT16`, PR #111 / `research/v71-compact16-simdhaz-epochbm`), `GNO-TELEM16` extends branchless 16-lane SIMD R/W partitioning to Phase-0 producers, eliminates duplicate scalar hashing in Recovery Phase-A replay, and introduces strictly runtime-observed Phase-0 telemetry-driven per-ASID granularity adaptation—resolving the static-config Pareto conflict between sparse and hot-overwrite workloads without regime IDs.

## Hypotheses (H)

- **H1 (`p0_simd_rw_mode = 1` — Phase-0 Branchless 16-Lane SIMD R/W Split + 8-Wide `sector_bm` Gather)**: Applying `simd_rwhaz_partition64_v72` and an inline 8-wide AVX-512/AVX2 `sector_bm` fast-path read gather to Gen-1 Phase-0 ASIDs (gated on `pa->active_pages >= 64` after warmup, `parent_pa == NULL`) will reduce total wall time on `mixed_skew` and `massive_sparse` by `>= 3%` with zero overhead on `hot_overwrite` and `0` oracle mismatches. Maps 1-to-1 to CUDA Gen-1 producer warp `__ballot_sync` + `__match_any_sync`.
- **H2a (`ipc_rec_batch_mode = 2` — Dirty-Sector IPC Batch Hash + Prefetch)**: Batch-hashing 8/16 contiguous keys per dirty sector in `exec_phase1_ipc_impl` with upfront bucket prefetches will hide L2/L3 bucket misses on sparse IPC reads.
- **H2b (`ipc_rec_batch_mode = 1` — Recovery Phase-A 32-Key Chunked Zero-Duplicate-Hash Replay)**: Computing `hash_bucket_batch_v72` once per 32 checkpoint records and passing prehashed bucket indices into `pa72_rec_put_prehashed_impl` will eliminate duplicate scalar hashes in recovery replay.
- **H3 (`telem_adapt_mode = 1` — Phase-0 Runtime Telemetry-Driven Per-ASID Dynamic Granularity)**: Inspecting strictly runtime-observed Phase-0 parent telemetry (`parent_pa->dense_cnt > 0 && parent_sparse_pages < 32`) at Phase-1 entry to dynamically halve `promote_thresh` (`16 -> 8`) for hot-dense working sets (while keeping recovery `rec_pth` unchanged) will reduce `hot_overwrite` wall time with zero regression on `mixed_skew` or `massive_sparse`.

## Testbed & Verification (T)

- **Hardware / Execution Mode**: Intel Xeon 6985P-C (2 vCPUs, AVX-512F/DQ/BW/VL), KVM Linux container, `gcc -O3 -march=native`, `physical_gpu_ready = false`. CUDA reference megakernel (`experiments/v72/gno_v72_telem16_megakernel.cu`) is structural only and was not executed on physical GPU hardware.
- **4-Tier Strict Compilation (`-Wall -Wextra -Werror`)**:
  - AVX-512 native (`293.5 KB` `.so`, `9.99s` cold compile): **PASS**
  - AVX2 (`-mno-avx512f`, `297.6 KB`, `10.00s`): **PASS**
  - Scalar (`-mno-avx2 -mno-avx512f`, `341.6 KB`, `11.77s`): **PASS**
  - AVX-512 + ASan/UBSan: **PASS**
- **Bit-Exactness & Telemetry Invariants**:
  - `tests/test_v72.py`: **2/2 PASS (10.29s)** — **216/216** Pure-Python scalar oracle assertions across all 8 `(p0_simd_rw_mode, ipc_rec_batch_mode, telem_adapt_mode)` combinations × 3 regimes (`0` mismatches), H2a bit-exactness, multi-worker (`w=2`) parity, and exact telemetry counter bounds (`telem_hot_asids == 0` on `massive_sparse`, `== 15` on `hot_overwrite`; `p0_simd_rw_batches == 0` on `hot_overwrite`).
  - `experiments/v72/experiment.py`: **36/36** oracle checks PASS (`0` mismatches).
- **Benchmark Protocol**: Paired interleaved randomized order per seed (`N = 184,320`, `E = 8`, `n = 16`, seeds `4701..4716`), single-active-pool `close()` hygiene, both `workers = 1` (`measurements-v72-w1.csv`, 297 rows) and `workers = 2` (`measurements-v72.csv`, 297 rows).

## Results & Verdicts (D)

### Adopted Defaults (`experiments/v72/runtime.py`)
- `p0_simd_rw_mode = 1` (**H1 ADOPTED — STRONG PASS**)
- `ipc_rec_batch_mode = 1` (**H2b ADOPTED — `rec_chunk_only`; H2a FALSIFIED on CPU -> OFF**)
- `telem_adapt_mode = 1` (**H3 ADOPTED — PASS on `hot_overwrite` with zero sparse regression**)

### 1. Pure Microarchitectural Ablation (`workers = 1`, `measurements-v72-w1.csv`)

| Regime | Candidate | Median Total (us) | Paired Delta vs `v71_equiv` [95% CI] | Wins | Wilcoxon `p` | vs POSIX |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `mixed_skew` | `posix_pipe_criu` | 20,980.6 | — | — | — | 1.00× |
| `mixed_skew` | `v71_equiv` | 3,220.1 | baseline (`exec 2,134.9`, `ipc 321.1`, `rec 609.9`) | — | — | 6.52× |
| `mixed_skew` | `v72_h1_p0simd` | 3,065.0 | **-5.21%** [-6.89%, -3.55%] | 16/16 | 0.00048 | 6.85× |
| `mixed_skew` | `v72_h2b_rec` | 3,203.8 | -0.61% [-1.44%, +0.08%] | 11/16 | 0.33876 | 6.55× |
| `mixed_skew` | `v72_h2ab_ipc` | 3,328.4 | **+3.60%** [+1.38%, +4.24%] (**FAIL**) | 2/16 | 0.01215 | 6.30× |
| `mixed_skew` | `v72_h3_telem` | 3,204.3 | -0.31% [-1.27%, +0.38%] | 9/16 | 0.51805 | 6.55× |
| `mixed_skew` | **`v72_h12b3` (ADOPTED)** | **3,072.5** | **-4.96%** [-6.33%, -3.87%] | **16/16** | **0.00048** | **6.83×** |
| `massive_sparse` | `posix_pipe_criu` | 103,056.6 | — | — | — | 1.00× |
| `massive_sparse` | `v71_equiv` | 3,816.9 | baseline (`exec 2,331.4`, `ipc 364.7`, `rec 945.7`) | — | — | 27.00× |
| `massive_sparse` | `v72_h1_p0simd` | 3,590.6 | **-6.29%** [-7.17%, -4.26%] | 16/16 | 0.00048 | 28.70× |
| `massive_sparse` | `v72_h2b_rec` | 3,819.0 | +0.48% [-1.81%, +2.85%] (`rec 931.8`) | 8/16 | 0.66028 | 26.99× |
| `massive_sparse` | `v72_h2ab_ipc` | 3,942.4 | **+3.21%** [+1.22%, +5.14%] (**FAIL**) | 1/16 | 0.00071 | 26.14× |
| `massive_sparse` | `v72_h3_telem` | 3,867.5 | -0.02% [-1.81%, +2.02%] | 8/16 | 0.77611 | 26.65× |
| `massive_sparse` | **`v72_h12b3` (ADOPTED)** | **3,584.3** | **-6.33%** [-7.04%, -4.80%] (`rec 926.2`) | **15/16** | **0.00774** | **28.75×** |
| `hot_overwrite` | `posix_pipe_criu` | 1,782.0 | — | — | — | 1.00× |
| `hot_overwrite` | `v71_equiv` | 1,718.0 | baseline (`exec 1,286.0`, `ipc 113.6`, `rec 226.6`) | — | — | 1.04× |
| `hot_overwrite` | `v72_h1_p0simd` | 1,724.0 | +0.51% [-0.65%, +2.11%] | 7/16 | 0.62326 | 1.03× |
| `hot_overwrite` | `v72_h2b_rec` | 1,745.6 | +1.06% [+0.03%, +2.54%] | 4/16 | 0.08323 | 1.02× |
| `hot_overwrite` | `v72_h3_telem` | 1,686.6 | **-1.68%** [-3.36%, -0.76%] | **15/16** | **0.00058** | 1.06× |
| `hot_overwrite` | **`v72_h12b3` (ADOPTED)** | **1,679.5** | **-2.17%** [-4.27%, -1.82%] | **14/16** | **0.00663** | **1.06×** |

### 2. Multi-Worker Deployment (`workers = 2`, `measurements-v72.csv`)

| Regime | Candidate | Median Total (us) | Paired Delta vs `v71_equiv` [95% CI] | Wins | Wilcoxon `p` | vs POSIX |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `mixed_skew` | `posix_pipe_criu` | 21,912.3 | — | — | — | 1.00× |
| `mixed_skew` | `v71_equiv` | 2,240.6 | baseline | — | — | 9.78× |
| `mixed_skew` | **`v72_h12b3` (ADOPTED)** | **2,114.7** | **-4.93%** [-8.16%, -2.47%] | **13/16** | **0.00147** | **10.36×** |
| `massive_sparse` | `posix_pipe_criu` | 109,972.4 | — | — | — | 1.00× |
| `massive_sparse` | `v71_equiv` | 2,686.7 | baseline | — | — | 40.93× |
| `massive_sparse` | **`v72_h12b3` (ADOPTED)** | **2,541.3** | **-5.24%** [-7.82%, -4.49%] | **16/16** | **0.00048** | **43.27×** |
| `hot_overwrite` | `posix_pipe_criu` | 1,725.3 | — | — | — | 1.00× |
| `hot_overwrite` | `v71_equiv` | 1,071.5 | baseline | — | — | 1.61× |
| `hot_overwrite` | `v72_h3_telem` | 1,057.0 | -1.84% [-3.62%, +1.24%] | 10/16 | 0.39355 | 1.63× |
| `hot_overwrite` | **`v72_h12b3` (ADOPTED)** | **1,062.8** | -1.18% [-3.26%, +0.87%] | 10/16 | 0.20520 | **1.62×** |

## Competing Hypotheses & Negative Findings (C)

- **H2a (`ipc_rec_batch_mode = 2`, dirty-sector IPC batch probe) — FALSIFIED on CPU**: Regressed `mixed_skew` by `+3.60%` w=1 (`p = 0.01215`) and `massive_sparse` by `+3.21%` w=1 (`p = 0.00071`) / `+4.66%` w=2 (`p = 0.00176`) because `spa->bucket_mem` is L2-resident on x86_64, so 8-key stack marshaling + software prefetches add overhead without hiding DRAM latency. Disabled by default (`ipc_rec_batch_mode = 1` runs H2b only).
- **H3 in Recovery (Initial Prototype Finding)**: Lowering `promote_thresh` inside `recover_asid_v72` in an initial prototype hurt `hot_overwrite` recovery (`+38 us`) because one-pass compacted replay does not amortize extra 4 KB parent-page copies. Restricting H3 to `exec_phase1_v72` turned `v72_h3_telem` into a clean `-1.68%` (`15/16`, `p = 0.00058`) win on `hot_overwrite`.

## Uncertainties (U)

- All latency measurements are CPU-emulated (`physical_gpu_ready = false`). Physical GPU warp occupancy, HBM bandwidth, and coalescing gains for `gno_v72_telem16_megakernel.cu` remain unmeasured until evaluated on physical NVIDIA GPU hardware.
- `w = 2` runs on shared KVM containers exhibit occasional OS scheduling noise, so `w = 1` paired interleaved measurements provide the cleanest microarchitectural signal.
