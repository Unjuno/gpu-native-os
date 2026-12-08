# GPU-Native OS v8.5 (`GNO-SPATIAL-PARTITION-SCHED`)
**Persistent Lock-Free 2-Worker Spatial Partitioning, Dynamic Atomic Work-Stealing, Exact Mod-2⁶⁴ Oracle Equivalence & O(1) Granularity/Skew Router**

## Hardware & Verification Honesty
- **Host / Container**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online vCPUs — SMT sibling pair `cpu 0` / `cpu 1`, `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`), `gcc` (`-O3 -march=native -pthread`), `Python 3.11.2`, `numpy 2.1.3`.
- **GPU Status**: `physical_gpu_ready = false`. All latency numbers below are **CPU-emulated** on 2 SMT vCPUs; no physical GPU timings are fabricated or extrapolated.
- **Bit-Exactness**: `0` oracle mismatches across all 12 workloads (Train + Unseen Holdout) and all 3 execution policies (`single_worker_1w == spatial_2w_static == spatial_2w_work_steal == pure-Python mod-2^64 oracle`), plus adversarial edge-value & odd-actor-count tests (`tests/test_v85.py`).

## H — Hypotheses
- **H1 (Micro-Wave Negative / Granularity Crossover)**: On tiny micro-waves (`N <= 64`, `steps <= 8`), persistent 2-worker epoch dispatch overhead exceeds compute time, so `single_worker_1w` strictly beats both `spatial_2w_static` and `spatial_2w_work_steal`.
- **H2 (Skew Resilience via Atomic Work-Stealing)**: On actor-cost-skewed waves (e.g., 80/20 prefix/suffix bursts, linear ramps, 90/10 tail spikes), static 50/50 spatial partitioning suffers severe load imbalance (`1.45×–1.85×`), whereas lock-free atomic chunk claiming (`spatial_2w_work_steal`) collapses imbalance to `~1.00×–1.04×` and delivers `1.8×–3.5×` lower latency than `spatial_2w_static`.
- **H3 (O(1) Train-Calibrated Router on Unseen Holdout)**: Calibrating `(W*, IMB*)` strictly on the 6-workload Train set yields an $O(1)$ router (`auto_spatial_router`) that beats all three static policies in geometric mean latency on the 6 strictly disjoint Unseen Holdout workloads with `< 10%` max regret.

## T — Experimental Design & Artifacts
- **Kernel**: `experiments/v85/gno_v85_spatial_sched.c` — C11 `_Alignas(64)` cache-line-isolated persistent worker pool, CPU affinity pinning (`cpu 0` / `cpu 1`), short-spin + `sched_yield()` backoff (eliminating Linux `nanosleep` hrtimer-slack cliffs discovered during development), AVX-512DQ 8-lane mod-$2^{64}$ actor evaluator with scalar fallback.
- **Harness**: `experiments/v85/spatial_sched_experiment.py` — 6 Train regimes → calibrated `(W* = 656,996.4, IMB* = 1.225)` → 6 strictly disjoint Unseen Holdout regimes (`5` trials × workload-scaled `repeats`, P50/P95, load imbalance, atomic claims).
- **Tests**: `tests/test_v85.py` — 3 unit tests covering bit-exactness across all 5 patterns, adversarial 64-bit edge values + odd actor counts + zero-step actors, and work-stealing imbalance reduction + micro-wave routing.
- **Raw Data & Checksums**:
  - `experiments/v85/spatial-sched-v85.csv` — SHA-256 (12-hex): `2b7f5d7c9ef2`

## D — Measured Data (CPU-Emulated, 2 SMT vCPUs)
### Unseen Holdout Summary (`6` Disjoint Regimes)
| Policy | Unseen Holdout GeoMean P50 (µs) | vs. `auto_spatial_router` |
|---|---:|---:|
| **`auto_spatial_router` (v8.5)** | **97.96** | **1.00× (Best)** |
| `single_worker_1w` | 101.95 | 1.04× slower |
| `spatial_2w_work_steal` | 151.26 | 1.54× slower |
| `spatial_2w_static` | 219.38 | 2.24× slower |

- **Router Regret on Unseen Holdout**: Median regret **`2.51%`**, Max regret **`7.18%`**, `0` oracle mismatches.

### Per-Workload Breakdown (P50 µs & Load Imbalance)
| Split | Workload | `1W` (µs) | `2W_static` (µs / imb) | `2W_steal` (µs / imb) | `ws / static` | Oracle Best | Auto Pick (Regret) |
|---|---|---:|---:|---:|---:|---|---|
| train | `train_neg_micro_wave_16` | **0.07** | 1.46 / 1.000 | 1.87 / 2.000 | 0.78× | `1W` | `1W` (0.00%) |
| train | `train_neg_small_wave_64` | **0.73** | 1.91 / 1.000 | 8.74 / 1.750 | 0.22× | `1W` | `1W` (0.00%) |
| train | `train_balanced_medium` | **124.10** | 139.26 / 1.000 | 124.35 / 1.000 | 1.12× | `1W` | `1W` (0.00%) |
| train | `train_balanced_heavy` | 431.85 | **377.79** / 1.000 | 421.93 / 1.000 | 0.90× | `2W_static` | `2W_static` (0.00%) |
| train | `train_skew_prefix_80_20` | **303.53** | 883.45 / 1.761 | 309.84 / 1.000 | **2.85×** | `1W` | `1W` (0.00%) |
| train | `train_skew_ramp` | 538.58 | 1,839.72 / 1.451 | **519.74** / 1.028 | **3.54×** | `2W_steal` | `2W_steal` (0.00%) |
| holdout | `holdout_neg_micro_wave_32` | **0.13** | 1.69 / 1.000 | 1.95 / 2.000 | 0.87× | `1W` | `1W` (0.00%) |
| holdout | `holdout_checkerboard_balanced` | 447.76 | **393.28** / 1.000 | 420.73 / 1.000 | 0.93× | `2W_static` | `2W_static` (0.00%) |
| holdout | `holdout_balanced_large` | 689.09 | 617.51 / 1.000 | **588.05** / 1.000 | 1.05× | `2W_steal` | `2W_static` (5.01%) |
| holdout | `holdout_skew_suffix_80_20` | 303.48 | 599.34 / 1.761 | **283.30** / 1.015 | **2.12×** | `2W_steal` | `1W` (7.12%) |
| holdout | `holdout_bimodal_front_burst` | 366.84 | 934.68 / 1.846 | **342.27** / 1.035 | **2.73×** | `2W_steal` | `1W` (7.18%) |
| holdout | `holdout_tail_spike_90_10` | **252.89** | 484.63 / 1.719 | 255.77 / 1.035 | **1.89×** | `1W` | `1W` (0.00%) |

## C — Conclusions & Honest Negative Findings
1. **H1 Confirmed (Micro-Wave Negative Preserved)**: On `holdout_neg_micro_wave_32`, `1W` (`0.13 µs`) beats `2W_static` (`1.69 µs`) and `2W_steal` (`1.95 µs`) by `13×–15×`. `auto_spatial_router` cleanly routes micro-waves to `1W` (`0.00%` regret).
2. **H2 Confirmed (Work-Stealing Eliminates Skew Stalls)**: Across all 5 skewed workloads, `spatial_2w_work_steal` cuts load imbalance from `1.451–1.846` down to `1.000–1.035` and accelerates execution by **`1.89×–3.54×`** over `spatial_2w_static`.
3. **Honest SMT Architectural Ceiling (Key First-Principles Discovery)**: On this 2-vCPU Xeon 6985P-C container, logical CPUs 0 and 1 are SMT hyperthread siblings sharing AVX-512 execution ports (`1.47×` scalar integer 2T ceiling; `1.12×–1.17×` AVX-512 2T ceiling). Additionally, unpinned busy-spinning with `nanosleep` fallback caused a `4.6×–7.0×` hrtimer-slack collapse before we introduced CPU affinity pinning and spin-yield backoff.
4. **H3 Confirmed**: `auto_spatial_router` achieves the lowest Unseen Holdout GeoMean (`97.96 µs`), outperforming all static policies with `2.51%` median / `7.18%` max regret.

## U — Unresolved / Next Frontiers
- Evaluate the same persistent lock-free atomic work-stealing wavefront scheduler on **multi-SM physical GPUs** (CUDA persistent CTA work-stealing queues) and **independent physical CPU cores** once `physical_gpu_ready = true` hardware is attached.
- Update the master release harness (`v8.6`) to audit `v6.1`–`v8.5` end-to-end.
