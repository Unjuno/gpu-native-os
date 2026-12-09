# Experiment v8.8: GNO-SCC-FUSED-CACHE-IR (Fused Indexed SCC Gather-Apply-Scatter + Per-Segment LRU Bucket-Matrix Cache)

## Status & Scope Disclaimer
- **Execution Environment**: CPU-only Linux x86_64 sandbox (`Intel(R) Xeon(R) 6985P-C`, 2 vCPUs, AVX-512F/VL/DQ, `gcc 12.2.0`, Python `3.11.2`).
- **`physical_gpu_ready = false`**: No NVIDIA GPU or `nvcc` is present in this environment. All timings are CPU-emulated AVX-512/portable benchmarks. `gno_v88_scc_fused_cache_megakernel.cu` is an architecture-aligned CUDA reference skeleton (`__shfl_sync` / shared-memory indexed SCC apply + persistent global-memory bucket-matrix cache) that has not been compiled or profiled on physical GPU hardware.

---

## H — Hypothesis (Falsifiable, Attacking v8.7's Measured Bottleneck)

In `v8.7` (`GNO-SCC-CACHED-CFG-IR`), caching the SCC dyadic power basis cut compile-time overhead by `22.7×` (`98.4%` fewer basis multiplications at `E=64`), exposing via Amdahl's Law that **83%–94% of total wall time** was now spent inside `exec_us`:
1. **Intermediate `S_sub` staging-buffer copy traffic**: In `v8.7`, every bucket or dyadic pass gathered `S` into a contiguous `S_sub` staging buffer (`k_sub × d` words), ran SCC apply on `S_sub`, and scattered `S_sub` back into `S`.
2. **Repeated non-power-of-two bucket-matrix composition**: Across `E` epochs, whenever a segment used `scc_bucket`, every unique bucket `T_u` re-composed $M^{T_u}$ from the cached dyadic basis $M^{2^p}$ via `scc_mat_mul`, even when the same `T_u` recurred across epochs.

`v8.8` introduces two orthogonal, independently ablatable optimizations:
- **Fused Indexed In-Place Gather-Apply-Scatter (`apply_scc_triangular_indexed_v88`)**: Applies each SCC block directly to indexed lane rows of `S` in reverse topological order using AVX-512 `_mm512_i32gather_epi64` / `_mm512_i32scatter_epi64` (with a portable scalar tail), eliminating the `S_sub` staging buffer copy.
- **Per-Segment LRU Bucket-Matrix Cache (`BucketCache88`, capacity 32)**: Lazily caches composed SCC block-triangular matrices $M^{T_u}$ per segment across epochs, and updates the 4-tier cost model's `extra_muls` term to charge only uncached unique `T_u`.

### Falsifiable Predictions
- **H1 (Bucket-Matrix LRU Cache)**: Reduces bucket-composition `scc_mat_mul` calls by `>= 90%` across `E=16` epochs and achieves `>= 1.25×` end-to-end speedup on `mono_dyncfg_e16` and `>= 1.15×` on `chain_dyncfg_e16` over `v8.7`, with `0` oracle mismatches.
- **H2 (Fused Indexed Gather-Apply-Scatter)**: Eliminating `S_sub` staging copies yields `>= 1.10×` speedup on DAG topologies (`pipelines`, `wcc`, `fanout`) over `v8.7`, with `0` oracle mismatches.
- **H3 (Equal-Budget 3-Way Policy Search)**: Under an equal `budget=24` Train evaluation budget (`random_search_b24`, `coord_ascent_b24`, `evo_search_b24`), at least one calibrated 4-tier policy achieves `>= 0.94` geometric mean vs. the 4-tier fused-cached oracle and `100%` (`14/14`) non-regression on the unseen Held-Out Test split.
- **H4 (Honest Boundary)**: On `E=1` cold workloads (`pipelines_dyncfg_e1_cold`) or uniform-only workloads (`pipelines_uniform_only_e16`), bucket-matrix caching yields `0` cache hits (`~1.00×` or slight cold-insert overhead), and any speedup or regression comes strictly from fused gather-apply-scatter.

---

## T — Test & Verification Protocol

1. **Sanitizer & Dual-Target Build**:
   - Compiled `experiments/v88/gno_v88_scc_fused_cache.c` cleanly with `-O2 -Wall -Wextra -Werror -fsanitize=address,undefined` on both **portable** (`-mno-avx512f`) and **AVX-512DQ** (`-march=native`) targets (`0` warnings, `0` ASan/UBSan errors).
2. **Independent Pure-Python Bit-Exact Scalar Oracle (`tests/test_v88.py`)**:
   - `4/4` `v8.8` tests PASS + `40/40` regression tests across `tests/test_v80.py`–`tests/test_v87.py` PASS (**`44/44` total PASS**, `0` bit-exact mismatches in $\mathbb{Z}/2^{64}\mathbb{Z}$).
   - Verified across all 8 runtime modes (`direct_div`, `simt_pred`, `v87_cached`, `v88_bucket_only`, `v88_fused_only`, `v88_full`, `scc_dyadic_fused`, `scc_bucket_fused`), 5 topologies, `branch_skip` (`pred_reg`), non-power-of-two batch sizes (`B = 19, 27, 33`), and `B = 256 / 1024` bucket-cache hit invariants.
3. **Paired AB/BA Benchmarks & Equal-Budget 3-Way Search**:
   - Command: `python3 -m experiments.v88.cli --batch 1024 --reps 7 --cal-reps 5 --budget 24`
   - Outputs: `experiments/v88/ablation-v88.csv` and `experiments/v88/search-comparison-v88.csv`.
   - Strict **Train (16 workloads)** vs. **Held-Out Test (14 unseen workloads)** split for all policy search methods.

---

## D — Data & Empirical Results (CPU-Emulated, `B = 1024`, `reps = 7`)

### 1. 4-Way Ablation (`ablation-v88.csv`)

| Program | E | `v8.7` (us) | `BucketOnly` (us, vs v8.7) | `FusedOnly` (us, vs v8.7) | `v8.8 Full` (us, vs v8.7) | Bucket Muls (`v8.7 -> v8.8`) | Hits | `v8.8 Full` Gops/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pipelines_dyncfg_e16` | 16 | 15,931.85 | 15,480.34 (1.029×) | 14,185.29 (1.123×) | **13,804.93 (1.154×)** | 224 -> 14 (-93.8%) | 30 | 254.76 |
| `wcc_dyncfg_e16` | 16 | 13,005.06 | 12,740.54 (1.021×) | 10,584.67 (1.229×) | **10,268.10 (1.267×)** | 224 -> 14 (-93.8%) | 30 | 278.34 |
| `fanout_dyncfg_e16` | 16 | 18,648.19 | 17,707.93 (1.053×) | 17,477.49 (1.067×) | **16,821.19 (1.109×)** | 224 -> 14 (-93.8%) | 30 | 239.74 |
| `chain_dyncfg_e16` | 16 | 35,730.61 | **31,183.72 (1.146×)** | 37,549.98 (**0.952×**) | 32,779.32 (1.090×) | 224 -> 14 (-93.8%) | 30 | 122.45 |
| `mono_dyncfg_e16` | 16 | 50,101.03 | 42,925.53 (1.167×) | 48,743.37 (1.028×) | **40,688.39 (1.231×)** | 224 -> 14 (-93.8%) | 30 | 77.08 |
| `branch_skip_dyncfg_e16` | 16 | 5,511.70 | 4,974.71 (1.108×) | 4,813.60 (1.145×) | **4,298.82 (1.282×)** | 205 -> 15 (-92.7%) | 41 | 164.92 |
| `mono_short_barrier_heavy_e16` | 16 | 2,569.48 | 2,565.51 (1.002×) | 2,571.39 (0.999×) | 2,563.95 (1.002×) | 0 -> 0 | 0 | 3.60 |
| `pipelines_uniform_only_e16` | 16 | 11,047.47 | 10,967.79 (1.007×) | 9,812.01 (1.126×) | **9,771.14 (1.131×)** | 0 -> 0 | 0 | 141.23 |
| `pipelines_dyncfg_e1_cold` | 1 | 1,193.60 | 1,295.03 (**0.922×**) | **1,004.66 (1.188×)** | 1,041.64 (1.146×) | 14 -> 14 (0%) | 0 | 212.81 |

### 2. Equal-Budget 3-Way Policy Search (`search-comparison-v88.csv`, `budget = 24`)

| Method | Split | Policy `(c_simt, c_dyad, c_bkt, c_mul, b_max)` | No-Regress | Near-Oracle | Gmean vs Direct (Min) | Gmean vs 4-Tier Oracle (Min) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `v87_cached_baseline` | Train (16) | `(125, 600, 200, 200, 32)` | 16/16 | 11/16 | 36.537× (3.642×) | 0.858 (0.545) |
| `v87_cached_baseline` | Held-Out (14) | `(125, 600, 200, 200, 32)` | 14/14 | 6/14 | 24.869× (2.131×) | 0.774 (0.499) |
| `v88_bucket_only` | Held-Out (14) | `(125, 600, 200, 200, 32)` | 14/14 | 9/14 | 27.776× (2.050×) | 0.864 (0.551) |
| `v88_fused_only` | Held-Out (14) | `(125, 600, 200, 200, 32)` | 14/14 | 11/14 | 30.209× (3.494×) | 0.940 (0.553) |
| `v88_full_default` | Held-Out (14) | `(125, 600, 200, 200, 32)` | 14/14 | 13/14 | 31.307× (2.972×) | 0.974 (0.547) |
| `random_search_b24` | Held-Out (14) | `(80, 300, 200, 200, 48)` | 14/14 | 11/14 | 29.242× (2.737×) | 0.910 (0.549) |
| **`coord_ascent_b24`** | **Train (16)** | **`(160, 600, 200, 200, 48)`** | **16/16** | **14/16** | **42.353× (3.430×)** | **0.994 (0.866)** |
| **`coord_ascent_b24`** | **Held-Out (14)** | **`(160, 600, 200, 200, 48)`** | **14/14** | **14/14** | **32.211× (2.976×)** | **1.002 (0.930)** |
| `evo_search_b24` | Held-Out (14) | `(80, 300, 200, 200, 48)` | 14/14 | 8/14 | 27.452× (2.552×) | 0.854 (0.507) |

---

## C — Conclusions & Honest Boundaries

- **H1 (Partially Confirmed)**: Bucket-matrix LRU caching reduced bucket composition multiplications by **92.7%–93.8%** (`224 -> 14`, `205 -> 15`), exceeding the `90%` target. End-to-end speedups reached **`1.231×`** on `mono_dyncfg_e16` (`1.167×` bucket-only, narrowly shy of `1.25×`) and **`1.146×`** bucket-only (`1.090×` full) on `chain_dyncfg_e16`.
- **H2 (Partially Confirmed + Key Negative Finding)**: Fused indexed gather-apply-scatter delivered strong standalone speedups on `wcc_dyncfg_e16` (`1.229×`, full `1.267×`, `278.34 Gops/s`), `branch_skip_dyncfg_e16` (`1.145×`, full `1.282×`), `pipelines_uniform_only_e16` (`1.126×`), and `pipelines_dyncfg_e16` (`1.123×`, full `1.154×`), and `1.067×` (full `1.109×`) on `fanout_dyncfg_e16`.
  - **Negative/Boundary Finding on `chain_dyncfg_e16`**: `v88_fused_only` regressed to **`0.952×`** (`35,730.6 -> 37,550.0 us`). On a 16-SCC chain of small 4×4 blocks (`k_scc = 4`), issuing 16 sequential AVX-512 hardware `_mm512_i32gather_epi64` / `_mm512_i32scatter_epi64` passes per step incurs higher gather/scatter latency than copying once into a contiguous `S_sub` buffer and running contiguous SIMD across all 16 SCCs.
- **H3 (Confirmed)**: `coord_ascent_b24` `(160, 600, 200, 200, 48)` achieved **`14/14` non-regression**, **`14/14` near-oracle**, **`32.211×`** gmean vs. `direct_div` (+29.5% over `v8.7`'s `24.869×`), and **`1.002` gmean vs. 4-tier oracle (`min 0.930`)** on Held-Out Test, cleanly outperforming `random_search_b24` (`0.910`) and `evo_search_b24` (`0.854`), both of which overfitted on `c_simt=80, c_dyadic_step=300`.
- **H4 (Confirmed)**: On `E=1` cold ticks (`pipelines_dyncfg_e1_cold`), bucket-cache insertion overhead caused `v88_bucket_only` to run at `0.922×` (`0` hits), while fused apply lifted `v88_full` to `1.146×`. On `pipelines_uniform_only_e16`, `bucket_only` was neutral (`1.007×`, `0` hits) while `fused_only` yielded `1.126×`.

---

## U — Unresolved Issues & Next Iteration (`v8.9`)

1. **SCC-Granularity-Aware Gather Dispatch (`v8.9` candidate)**: The `chain_dyncfg_e16` `0.952×` regression directly points to an adaptive dispatch rule: use fused indexed gather-apply-scatter when average SCC block size is large or SCC count is low (`n_scc <= threshold` or `avg_scc_size >= threshold`), and fall back to single-copy contiguous `S_sub` staging when many tiny SCCs (`k_scc <= 4`) are chained sequentially.
2. **Cold-Epoch Lazy Cache Insertion**: Avoid copying bucket matrices into `BucketCache88` on the first occurrence of a bucket `T_u` (or gate caching behind `epoch > 0` / frequency >= 2) to eliminate the `0.922×` `E=1` cold-tick overhead.
3. **Physical GPU Bring-Up**: `gno_v88_scc_fused_cache_megakernel.cu` remains uncompiled/unmeasured on NVIDIA hardware (`physical_gpu_ready = false`).
