# v9.1 — GNO-PERSISTENT-OS-KERNEL-IR (Persistent WaveArena + Scan-Resistant L1/L2 Plan Cache + Version-Epoch Hot-Patching)

> **Execution Environment & Honesty Boundary**: All benchmarks and tests in this directory were executed on a CPU-only Linux x86_64 host (`Intel(R) Xeon(R) 6985P-C`, AVX-512F/VL/DQ, `gcc 12.2.0`, Python `3.11.2`). The accompanying CUDA specification (`gno_v91_persistent_os_megakernel.cu`) is an unexecuted device-side architecture specification explicitly marked `physical_gpu_ready = false`. CPU-emulated timings must not be conflated with physical GPU throughput.

---

## Hypothesis (H)

Unifying `v9.0`'s flat-slab SCC + flow-sensitive taint execution engine inside a **persistent multi-program OS command-buffer stream kernel** with:

1. A **persistent `WaveArena`** (allocated once per stream and reused across all dispatches without per-dispatch `calloc`/`free`),
2. A **2-hit scan-resistant L1/L2 compiled-SCC+taint plan cache** (`l1_cap=4`, `l2_cap=16`, `promote_hits=2`), and
3. **Exact `(prog_id, prog_version)` epoch invalidation** for live OS service hot-patching,

will:
- Eliminate per-dispatch workspace allocation (`workspace_allocs: N -> 1`) and redundant CFG/SCC/taint recompilation on repeated OS service dispatches,
- Protect hot OS services from eviction under one-shot scan bursts where a flat small LRU cache thrashes,
- Preserve **bit-exact $\mathbb{Z}/2^{64}\mathbb{Z}$ equivalence** (`0` mismatches) against an independent Pure-Python serial multi-program stream oracle across all modes, ISA tiers, and live hot-patch epochs.

---

## Test Protocol (T)

- **Controlled Modes** (all bit-identical in $\mathbb{Z}/2^{64}\mathbb{Z}$):
  - `M0_SCALAR_SERIAL`: Strict serial C scalar reference.
  - `M1_V86_COLD_NOCACHE`: `v8.6` baseline (cold compile + global taint + monolithic `Mat64` + per-dispatch workspace alloc/free).
  - `M2_V90_COLD_NOCACHE`: `v9.0` baseline (cold compile + flat-slab SCC + flow-sensitive taint + per-dispatch workspace alloc/free).
  - `M3_V91_FLAT_LRU`: Persistent `WaveArena` + flat 4-slot LRU cache (`l1_cap=4, l2_cap=0, promote_hits=1`, no scan resistance).
  - `M4_V91_L1L2_SR`: Persistent `WaveArena` + 2-hit scan-resistant L1(`4`)+L2(`16`) plan cache + exact version-epoch hot-patch invalidation.
- **Verification**:
  - 4-tier clean compilation (`-Wall -Wextra -Werror`): Native AVX-512 (`-O3 -march=native`), AVX2 (`-O3 -mavx2 -mno-avx512f`), Portable Scalar (`-O3 -mno-avx -mno-avx2 -mno-avx512f`), and ASan+UBSan (`-fsanitize=address,undefined`).
  - Independent Pure-Python bit-exact stream oracle (`pure_python_stream_oracle`) verified across all 5 modes × 3 ISA tiers × 5 stream classes (`tests/test_v91_persistent_os.py`, `16/16` combined tests passing with `v9.0` and `v8.6`).
  - Standalone ASan+UBSan runtime stress driver exercising variable batch sizes (`B=17..131`), scan bursts, and version-epoch hot-patches on both `-march=native` and `-mno-avx512f` (`ASAN_UBSAN_V91_PERSISTENT_OS_CLEAN`).
- **Benchmarking**:
  - Paired interleaved AB/BA benchmark (`reps=9`, pre-marshaled `PreparedStream`, exact two-sided binomial sign-test `p`-values) saved in `stream-v91.csv`.
  - Strictly separated Train (4 streams) vs. Held-Out Test (4 unseen streams with different seeds, batch sizes, memory footprints, and hot-patch churn) equal-budget (`budget=16`) policy search saved in `search-compare-v91.csv`.

---

## Data (D)

### 1. Paired AB/BA Multi-Program OS Stream Benchmark (`stream-v91.csv`, CPU-emulated, `reps=9`, Native AVX-512)

| Stream | Dispatches (`B`) | `M0` Scalar (us) | `M1` v8.6 Cold (us) | `M2` v9.0 Cold (us) | `M3` Flat LRU (us) | `M4` L1+L2 SR (us) | `M4/M2` (wins, p) | `M4/M3` | `M2->M4` Allocs | `M3` vs `M4` Hits/Misses | Inv |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: |
| `stream_hot_zipf_scc` | 64 (`256`) | 4905.12 | 4223.12 | 5747.83 | 2774.53 | **2588.52** | **2.221×** (9/9, p=0.00391) | 1.072× | `64 -> 1` | `60+0/4` vs `56+4/4` | 0 |
| `stream_mixed_syscalls` | 64 (`256`) | 8734.16 | 7806.58 | 5256.49 | 7117.94 | **4891.82** | **1.075×** (8/9, p=0.03906) | **1.455×** | `64 -> 1` | `33+0/31` vs `31+25/8` | 0 |
| `stream_scan_thrash` | 72 (`128`) | 4162.91 | **3026.72** | 3687.12 | 3735.34 | 3560.67 | 1.036× (7/9, p=0.17969) | **1.049×** (8/9, p=0.03906) | `72 -> 1` | `4+0/68` vs `32+4/36` | 0 |
| `stream_hotpatch_churn` | 64 (`256`) | 4473.73 | 3110.54 | 2863.86 | **2692.61** | 2704.92 | **1.059×** (8/9, p=0.03906) | 0.995× | `64 -> 1` | `48+0/16` vs `32+16/16` | **12** |
| `stream_small_batch_burst` | 96 (`64`) | 1220.25 | 1085.01 | 1163.94 | 911.90 | **892.54** | **1.304×** (9/9, p=0.00391) | **1.022×** (8/9, p=0.03906) | `96 -> 1` | `92+0/4` vs `88+4/4` | 0 |
| `stream_large_batch_compute` | 24 (`1024`) | 9574.59 | 7355.53 | 6778.60 | 4229.53 | **4193.57** | **1.616×** (8/9, p=0.03906) | 1.009× | `24 -> 1` | `20+0/4` vs `16+4/4` | 0 |

Compile-time reduction (`M2 -> M4`):
- `stream_small_batch_burst`: `111.07 us -> 4.38 us` (`25.4×`)
- `stream_hot_zipf_scc`: `317.16 us -> 39.11 us` (`8.1×`)
- `stream_mixed_syscalls`: `118.07 us -> 27.45 us` (`4.3×` vs `M2`, `6.6×` vs `M3` flat LRU `181.56 us`)
- `stream_hotpatch_churn`: `107.72 us -> 24.61 us` (`4.4×`, with `12` exact version-epoch invalidations and `0` stale executions)
- `stream_scan_thrash`: `93.41 us -> 62.03 us` (`M3` flat LRU hit rate `5.6%` (`4/72`) vs `M4` `50.0%` (`36/72`, i.e., `100%` of re-invocable hot dispatches)).

### 2. Separated Train (4) vs. Held-Out Test (4) Policy Search (`search-compare-v91.csv`, `budget=16`)

| Method | Budget | Selected Policy `(init_w, shrink, headroom, gather_amp, l1, l2, promote)` | Train Geomean (us / vs M0) | Held-Out Test Geomean (us / vs M0) | Held-Out Worst vs M0 |
| --- | ---: | --- | --- | --- | ---: |
| `v90_cold_default` (`M2`) | 0 | `M2_default` | `1948.10 us` (`1.013×`) | `1852.90 us` (`2.008×`) | `1.306×` |
| `v91_auto_default` (`M4`) | 0 | `(128, 400, 1500, 2500, 4, 16, 2)` | `1187.90 us` (`1.662×`) | `1504.40 us` (`2.473×`) | **`2.129×`** |
| `random_b16` (`M4`) | 16 | `(128, 500, 1800, 1800, 4, 24, 2)` | `1126.50 us` (`1.752×`) | **`1452.10 us` (`2.562×`)** | `2.085×` |
| `evo_geomean_b16` (`M4`) | 16 | `(64, 400, 1300, 2500, 4, 16, 2)` | **`1079.30 us` (`1.829×`)** | `1791.60 us` (`2.077×`) | `0.883×` |

---

## Conclusions & Honest Trade-Offs (C)

1. **Persistent `WaveArena` is a major win even in large-batch compute-bound regimes**: On `stream_large_batch_compute (B=1024)`, where compile time is only ~`45 us`, eliminating 24 per-dispatch `calloc`/`free` cycles (`workspace_allocs: 24 -> 1`) still delivered **`1.616×` (`6778.6 -> 4193.6 us`, 8/9)** by avoiding repeated OS page zeroing and TLB/cache churn.
2. **2-hit scan-resistant L1+L2 plan caching protects hot services**: Under `stream_mixed_syscalls` (8 services > 4-slot L1), `M4` beat `M3` flat LRU by **`1.455×`** (`7117.9 -> 4891.8 us`, misses `31 -> 8`). Under `stream_scan_thrash`, `M4` raised cache hit rate from `5.6%` (`M3`) to `50.0%` (`100%` of hot re-dispatches, `8/9` paired wins over `M3`, `p=0.03906`).
3. **Honest negative/neutral findings**:
   - **Cold one-shot scan overhead (`stream_scan_thrash`)**: `M1` (`v8.6` monolithic `Mat64`, `3026.7 us`) was faster than `M4` (`3560.7 us`, `0.850×`) on `stream_scan_thrash` because 32 of 72 dispatches are one-shot cold programs (`B=128`) that pay SCC decomposition cost once without reuse. A future adaptive front-end that bypasses SCC decomposition on first-seen cold programs (compiling SCC only upon L2->L1 promotion!) is a clean, directly testable next step (`v9.2`).
   - **Policy search overfitting (`evo_geomean_b16`)**: `evo_geomean_b16` achieved the best Train geomean (`1079.3 us`, `1.829×`) by shrinking `init_window=64, headroom=1300` to fit small-batch Train streams (`B=64..192`), but regressed on unseen Held-Out Test (`1791.6 us`, worst `0.883×`) due to batch-size shift (`B=512`). By contrast, `v91_auto_default` generalized robustly (`2.473×` geomean, **`2.129×` worst-case**, +23.2% faster than `v90_cold_default`) and `random_b16` achieved `2.562×` by retaining `init_window=128` and expanding `l2_cap=24`.

---

## Unknowns & Next Steps (U)

- **Physical GPU validation**: `gno_v91_persistent_os_megakernel.cu` (`physical_gpu_ready = false`) has not been compiled with `nvcc` or measured on real GPU hardware (persistent SM resident arena vs. global memory traffic, warp-level L1/L2 plan lookup, and device-side ring-buffer latency remain unmeasured).
- **Tiered JIT / Lazy SCC Compilation (`v9.2` candidate)**: Because `M1` beat `M4` on one-shot cold programs (`stream_scan_thrash`), a natural next experiment is **2-tier lazy compilation**: execute first-seen cold programs in fast monolithic/direct mode (zero SCC analysis cost) and only run flat-slab SCC + flow-sensitive taint compilation upon L2→L1 promotion (2nd hit).
- **Batch-size-conditioned policy search**: Conditioning `init_window` on `B` (e.g., `init_window = clamp(B / 2, 32, 256)`) rather than a fixed constant would prevent the small-batch Train -> large-batch Test overfitting observed in `evo_geomean_b16`.
