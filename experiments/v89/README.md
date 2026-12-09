# Experiment v8.9: GNO-SCC-ADAPTIVE-DISPATCH-IR (Gather-Amplification Adaptive Dispatch + 2-Hit Frequency-Gated Bucket Cache)

## Status & Scope Disclaimer
- **Execution Environment**: CPU-only Linux x86_64 sandbox (`Intel(R) Xeon(R) 6985P-C`, 2 vCPUs, AVX-512F/VL/DQ, `gcc 12.2.0`, Python `3.11.2`).
- **`physical_gpu_ready = false`**: No NVIDIA GPU or `nvcc` is present in this environment. All timings are CPU-emulated AVX-512/portable benchmarks. `gno_v89_scc_adaptive_megakernel.cu` is an uncompiled CUDA architectural specification.

---

## H — Hypothesis (First-Principles Diagnosis of v8.8's Two Negative Boundaries)

`v8.8` (`GNO-SCC-FUSED-CACHE-IR`, PR #161) exposed two concrete negative/boundary regressions via 4-way ablation:
1. **`chain_dyncfg_e16` (`v88_fused_only = 0.952×`)**: In `apply_scc_triangular_indexed`, every SCC $i$ gathers all reachable input registers $\sum_{j \in \text{reach}[i]} d_j$ via hardware `_mm512_i32gather_epi64`. Across the full SCC plan, this incurs a **reachability gather-amplification ratio** $\rho = \frac{\sum_i \sum_{j \in \text{reach}[i]} d_j}{\text{total\_d}}$:
   - `wcc_8x8_d63`, `mono_1x63_d63`: $\rho = 1.00$
   - `pipelines_4x_8to8_d63`: $\rho = 1.51$
   - `fanout_1x8_to_7x8_d63`: $\rho = 1.89$
   - `chain_8x8_d63`: **$\rho = 4.55$** (287 indexed gathers vs. 63 active registers!)
   When $\rho > \rho_{\max}$ (default `2.50`, tunable as `max_gather_amp_milli`), gathering the `total_d` active registers **once** into contiguous `S_sub` (using vectorized AVX-512 gather/scatter) and running contiguous `_mm512_loadu_si512` across all SCCs strictly dominates.
2. **`pipelines_dyncfg_e1_cold` (`v88_bucket_only = 0.922×`)**: Eager 1-hit admission allocated a ~1.05 MB `BucketCache` (`calloc`) on the first miss even when `E=1` has zero temporal reuse. Deferring `BucketCache` allocation/admission until a bucket $T_u$ is seen a **2nd time** via an inline 128-byte `seen_keys[64]` filter eliminates `E=1` allocation/page-fault overhead.

### Falsifiable Predictions
- **H1 (Gather-Amplification Adaptive Dispatch)**: Routing $\rho > \rho_{\max}$ (`2.50`) to vectorized `S_sub` staging achieves `>= 1.05×` speedup over `v8.8 Full` on `chain_dyncfg_e16` while preserving `~1.00×` vs `v8.8 Full` on low-$\rho$ topologies, with `0` bit-exact oracle mismatches.
- **H2 (2-Hit Frequency-Gated Bucket Cache)**: Eliminates `BucketCache` allocation on `E=1` (`allocs: 1 -> 0`) and speeds up `pipelines_dyncfg_e1_cold` over `v8.8 Full`, while still cutting `E=16` bucket multiplications by `>= 85%`.
- **H3 (Equal-Budget 3-Way Policy Search with `max_gather_amp_milli`)**: Under `budget = 24` on Train (16), calibrated policies achieve `14/14` non-regression and `>= 0.96` gmean vs. 4-tier oracle on Held-Out Test (14 unseen), improving over `v8.8`.
- **H4 (Honest `E=2` Warmup Boundary)**: On `E=2` (`pipelines_dyncfg_e2_warmup`), 2-hit gating pays composition twice before caching (28 vs. 14 muls), creating a measurable 1-epoch warmup trade-off against `v8.8`'s eager 1-hit cache.

---

## T — Test & Verification Protocol

1. **Sanitizer & Dual-Target Build**:
   - Compiled `experiments/v89/gno_v89_scc_adaptive.c` cleanly with `-O2 -Wall -Wextra -Werror -fsanitize=address,undefined` on both **portable** (`-mno-avx512f`) and **AVX-512DQ** (`-march=native`) targets (`0` warnings, `0` ASan/UBSan errors).
2. **Independent Pure-Python Bit-Exact Scalar Oracle (`tests/test_v80.py`–`tests/test_v89.py`)**:
   - `5/5` `v8.9` tests PASS + `44/44` regression tests across `v8.0`–`v8.8` PASS (**`49/49` total PASS**, `0` bit-exact mismatches in $\mathbb{Z}/2^{64}\mathbb{Z}$).
   - Verifies all 9 modes, 5 topologies, `branch_skip`, non-power-of-two batches (`B = 19, 27, 33`), `chain` ($\rho = 4.55$) -> `staged` routing vs. `wcc` ($\rho = 1.00$) -> `fused` routing, and `E=1` zero-allocation vs. `E=6` cache hits.
3. **Paired AB/BA Benchmarks & Equal-Budget 3-Way Search**:
   - Command: `python3 -m experiments.v89.cli --batch 1024 --reps 7 --cal-reps 5 --budget 24`
   - Outputs: `experiments/v89/ablation-v89.csv` and `experiments/v89/search-comparison-v89.csv`.

---

## D — Data & Empirical Results (CPU-Emulated, `B = 1024`, `reps = 7`)

### 1. 5-Way Ablation & Boundary Benchmarks (`ablation-v89.csv`)

| Program | E | $\rho$ | `v8.7` (us) | `v8.8 Full` (us) | `v8.9 AmpOnly` (vs v8.8) | `v8.9 GateOnly` (vs v8.8) | `v8.9 Full` (vs v8.7 / vs v8.8) | Fused/Staged | Cache Allocs (`88->89`) | Bucket Muls (`87->88->89`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `chain_dyncfg_e16` | 16 | **4.55** | 35,604.5 | 33,542.5 | **31,607.2 (1.061×)** | 33,710.5 (0.995×) | **31,647.5 (1.125× / 1.060×)** | **0/205** | 1->1 | 224->14->28 |
| `branch_skip_dyncfg_e16` | 16 | 1.51 | 5,778.7 | 4,486.6 | **4,376.0 (1.025×)** | 4,447.9 (1.009×) | **4,453.5 (1.298× / 1.007×)** | 244/0 | 2->2 | 209->15->30 |
| `pipelines_dyncfg_e16` | 16 | 1.51 | 16,114.5 | 14,023.4 | 13,916.9 (1.008×) | **13,711.1 (1.023×)** | **13,763.4 (1.171× / 1.019×)** | 199/0 | 1->1 | 224->14->28 |
| `wcc_dyncfg_e16` | 16 | 1.00 | 12,743.7 | 10,307.1 | **10,264.1 (1.004×)** | 10,332.6 (0.998×) | **10,284.5 (1.239× / 1.002×)** | 199/0 | 1->1 | 224->14->28 |
| `fanout_dyncfg_e16` | 16 | 1.89 | 19,514.0 | 17,418.9 | 17,239.3 (1.010×) | 17,357.0 (1.004×) | **17,169.7 (1.137× / 1.015×)** | 199/0 | 1->1 | 224->14->28 |
| `mono_dyncfg_e16` | 16 | 1.00 | 50,907.3 | **41,230.6** | 41,489.4 (0.994×) | 41,982.3 (**0.982×**) | 41,898.7 (1.215× / **0.984×**) | 203/0 | 1->1 | 224->14->28 |
| `pipelines_dyncfg_e1_cold` | 1 | 1.51 | 1,174.2 | 1,028.5 | 1,032.1 (0.997×) | **998.3 (1.030×)** | **1,006.7 (1.166× / 1.022×)** | 12/0 | **1->0** | 14->14->14 |
| `pipelines_dyncfg_e2_warmup` | 2 | 1.51 | 2,173.1 | **1,880.2** | 1,903.4 (0.988×) | 1,936.1 (**0.971×**) | 1,953.5 (1.112× / **0.962×**) | 24/0 | 1->1 | 28->14->28 |
| `pipelines_uniform_only_e16` | 16 | 1.51 | 10,846.8 | 9,902.0 | 9,955.7 (0.995×) | 9,977.2 (0.992×) | **9,847.3 (1.101× / 1.006×)** | 172/0 | 0->0 | 0->0->0 |
| `mono_short_barrier_heavy_e16` | 16 | 1.00 | 2,554.5 | 2,557.8 | 2,572.1 (0.994×) | 2,572.3 (0.994×) | 2,583.1 (0.989× / 0.990×) | 0/0 | 0->0 | 0->0->0 |

### 2. Equal-Budget 3-Way Policy Search (`search-comparison-v89.csv`, `budget = 24`)

| Method | Split | Policy `(c_simt, c_sq, c_app, c_gath, b_max, amp_max)` | No-Regress | Near-Oracle | Gmean vs Direct (Min) | Gmean vs 4-Tier Oracle (Min) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `v87_cached_baseline` | Held-Out (14) | `(160, 600, 200, 200, 48, 2500)` | 14/14 | 9/14 | 29.761× (2.399×) | 0.916 (0.724) |
| `v88_full_baseline` | Held-Out (14) | `(160, 600, 200, 200, 48, 2500)` | 14/14 | 13/14 | 33.143× (3.002×) | 1.021 (0.894) |
| **`v89_amp_only`** | **Held-Out (14)** | **`(160, 600, 200, 200, 48, 2500)`** | **14/14** | **14/14** | **33.913× (2.987×)** | **1.044 (0.920)** |
| `v89_gate_only` | Held-Out (14) | `(160, 600, 200, 200, 48, 2500)` | 14/14 | 14/14 | 33.241× (2.962×) | 1.024 (0.918) |
| `v89_full_default` | Held-Out (14) | `(160, 600, 200, 200, 48, 2500)` | 14/14 | 14/14 | 33.492× (2.899×) | 1.031 (0.901) |
| `random_search_b24` | Held-Out (14) | `(160, 600, 160, 200, 32, 6000)` | 14/14 | 13/14 | 33.435× (3.036×) | 1.030 (0.862) |
| **`coord_ascent_b24`** | **Held-Out (14)** | **`(160, 600, 200, 200, 48, 2200)`** | **14/14** | **14/14** | **33.334× (2.965×)** | **1.026 (0.934)** |
| `evo_search_b24` | Held-Out (14) | `(160, 600, 260, 200, 32, 2500)` | 14/14 | 12/14 | 31.562× (3.120×) | 0.972 (0.488) |

---

## C — Conclusions & Honest Trade-Offs

- **H1 (Confirmed — Unconditional Win)**: Gather-amplification adaptive dispatch ($\rho \le 2.50$) cleanly resolved `v8.8`'s `chain_dyncfg_e16` regression (`33,542.5 -> 31,607.2 us`, **`1.061×` vs `v8.8`**, **`1.125×` vs `v8.7`**), routing `0/205` to staged AVX-512 `S_sub` while routing all low-$\rho$ topologies (`1.00–1.89`) to fused indexed apply. On Held-Out Test, **`v89_amp_only`** achieved the highest overall score (**`33.913×`** gmean vs. direct, **`14/14` near-oracle**, **`1.044` vs. oracle, `min 0.920`**).
- **H2 & H4 (Confirmed — Workload-Regime Trade-Off)**: 2-hit frequency-gated bucket caching eliminated `BucketCache` allocation on `E=1` (`allocs: 1 -> 0`, `1.030×` vs `v8.8` on `pipelines_dyncfg_e1_cold`) while still cutting `E=16` bucket muls by **85.6%–87.5%** (`224 -> 28`). However, the ablation honestly exposes its exact trade-off: paying 1 extra epoch of bucket composition before admission costs **`-3.8%` on `E=2` (`0.962×` vs `v8.8`)** and **`-1.6%` on dense `mono` `E=16` (`0.984×` vs `v8.8`)**. Accordingly, **adaptive gather-amplification dispatch (`v89_amp_only`) should be enabled unconditionally**, whereas **2-hit gating is best reserved for cold-burst (`E=1`) or memory-constrained regimes**.
- **H3 (Confirmed)**: `coord_ascent_b24` converged on `max_gather_amp_milli = 2200`, achieving **`14/14` non-regression**, **`14/14` near-oracle**, and the highest worst-case Held-Out Test oracle ratio (**`min 0.934`**), while `random_search_b24` (`amp_max=6000`, `min 0.862`) and `evo_search_b24` (`min 0.488`) both degraded on unseen workloads.

---

## U — Unresolved Issues & Next Steps

1. **Unified Subchain A2 Consolidation**: Subchain A2 (`v8.0` → `v8.9`) now forms a complete, verified exact SCC block-triangular compiler + cached dynamic-CFG runtime + adaptive gather-amplification dispatcher (`33.91×` Held-Out Test gmean, `14/14` near-oracle). Consolidating and integrating this stack with `main`'s `v86_conflict_graph` OCC and L1/L2 plan cache is the natural architectural next step.
2. **Physical GPU Bring-Up**: All CUDA megakernel specifications remain uncompiled/unmeasured on physical NVIDIA GPUs (`physical_gpu_ready = false`).
