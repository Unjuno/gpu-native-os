# v6.6 — GNO-HEAVY-LPT-66 (Disjoint Heavy-Hitter LPT Shard Placement + O(K_dirty) Sparse KV-Hash + Zero-Contention Worker Dispatch)

## 1. H / T / D / C / U Summary

- **H (Hypothesis)**:
  1. Calibrating a tiny single-owner **Heavy-Hitter LPT (Longest-Processing-Time) Routing Table** ($H \le 32$) strictly on a **disjoint training trace** (`seed=42`, `ood=False`, `16,384` ops) will collapse OOD holdout (`seed=9001`, `ood=True`, `184,320` ops) 2-shard load imbalance from `0.7330` (`hot_overwrite`) and `0.8023` (`mixed_skew`) down to `< 0.55`, accelerating both skewed regimes by `>= 1.35x` over v6.5 `2w` while maintaining `0/N` bit-exactness against the independent Pure-Python XOR oracle.
  2. Replacing v6.5's full-table `O(n_buckets)` `kv_hash` scan with **`O(K_dirty)` sparse `dirty_list` + 4-bit `bucket_dirty` reduction** and dual-stream `K=8` prefetch (`buckets[b]` + `bucket_dirty[b]`) will simultaneously improve `massive_sparse` and `read_heavy_kv` over v6.5 `2w`.
- **T (Test Protocol)**:
  - Hardware: `Intel(R) Xeon(R) 6985P-C` (`2` physical CPU cores, Linux `6.12.105+`, `gcc 12.2.0`, `execution_domain = cpu_emulated_x86_64`, `physical_gpu_ready = false`).
  - Workload: `N = 184,320` ops across 4 pure-KV regimes (`massive_sparse`, `hot_overwrite`, `mixed_skew`, `read_heavy_kv`), 15 interleaved trials × 4 variants (`posix_1w`, `v65_hash_2w`, `v66_lpt_1w`, `v66_lpt_2w`) = `240` oracle-verified trials.
  - Correctness & Memory Safety: `tests/test_v66.py` verifies disjoint LPT load balance (`max_shard_frac < 0.56` on skewed regimes), `0/N` bit-exactness against `eval_v65_xor_oracle` across `1w/2w/4w`, and ASan/UBSan (`-Wall -Wextra -Werror`) exit `0`.
- **D (Decision)**: **PASS across all 4 regimes**
  - `hot_overwrite`: OOD `max_shard_frac` collapsed **`0.7330 -> 0.5070`** (26 calibrated keys); **`1,078.18 us`** (**`170.96 Mops/s`**, `5.85 ns/op`), **`1.431x`** faster than v6.5 `2w`, **`1.678x`** vs `1w`, **`1.55x`** vs `posix_1w`.
  - `mixed_skew`: OOD `max_shard_frac` collapsed **`0.8023 -> 0.5287`** (15 calibrated keys); **`1,230.54 us`** (**`149.79 Mops/s`**, `6.68 ns/op`), **`1.543x`** faster than v6.5 `2w`, **`1.622x`** vs `1w`, **`2.76x`** vs `posix_1w`.
  - `read_heavy_kv`: **`1,825.69 us`** (**`100.96 Mops/s`**, `9.91 ns/op`), **`1.030x`** vs v6.5 `2w`, **`1.826x`** vs `1w`, **`2.99x`** vs `posix_1w`.
  - `massive_sparse`: **`3,028.86 us`** (**`60.85 Mops/s`**, `16.43 ns/op`), **`1.048x`** vs v6.5 `2w`, **`1.922x`** vs `1w` (96.1% parallel efficiency), **`2.61x`** vs `posix_1w`.
  - Verification: **`0/240`** oracle mismatches; ASan/UBSan exit `0`.
- **C (Competing Causes, Ablated Failure & Honest Scope Limits)**:
  - **Recorded Negative Ablation (Busy-Spin Oversubscription)**: An initial v6.6 draft using a 4,000-iteration atomic spin-barrier across a 3-worker pool on a 2-core CPU caused idle threads (`tid >= n_shards`) to steal CPU cycles, degrading `massive_sparse` to `5,543.40 us` and `hot_overwrite` to `1,897.83 us`. Replacing broadcast spin with **zero-contention per-worker condvar dispatch** waking strictly `n_shards - 1` workers immediately recovered full 2-core scaling across all 4 regimes.
  - **Stationarity assumption**: Disjoint LPT calibration assumes the top-$H$ heavy-hitter key IDs overlap between calibration and holdout windows. Under rapid key-ID churn (non-stationary heavy hitters), periodic online Space-Saving re-calibration + epoch migration is required.
  - **Pre-sharding assumption**: As in v6.5, producer-side per-shard ring routing is performed outside the timed kernel loop.
- **U (Uncertainty)**:
  - Measured strictly on 2-core x86-64 CPU emulation (`physical_gpu_ready = false`). The SM90 CUDA megakernel (`experiments/v66/gno_v66_heavy_lpt_megakernel.cu`) is an uncompiled architectural blueprint on this CPU-only host (`g++ -fsyntax-only -std=c++17` verified) and requires `nvcc`/`ncu` verification on physical GPU silicon.

## 2. Measured Results (`N = 184,320`, 15 Interleaved Trials)

| Regime | Variant | Median (us) | Throughput (Mops/s) | vs v6.5 2w / vs POSIX |
| :--- | :--- | ---: | ---: | ---: |
| `hot_overwrite` (`0.733 -> 0.507`) | `v65_hash_2w` | 1,543.30 | 119.43 | 1.000x / 1.08x |
| `hot_overwrite` (`0.733 -> 0.507`) | `v66_lpt_2w` | **1,078.18** | **170.96** | **1.431x / 1.55x** |
| `mixed_skew` (`0.802 -> 0.529`) | `v65_hash_2w` | 1,898.87 | 97.07 | 1.000x / 1.79x |
| `mixed_skew` (`0.802 -> 0.529`) | `v66_lpt_2w` | **1,230.54** | **149.79** | **1.543x / 2.76x** |
| `read_heavy_kv` (`0.502`) | `v65_hash_2w` | 1,879.90 | 98.05 | 1.000x / 2.90x |
| `read_heavy_kv` (`0.502`) | `v66_lpt_2w` | **1,825.69** | **100.96** | **1.030x / 2.99x** |
| `massive_sparse` (`0.500`) | `v65_hash_2w` | 3,175.15 | 58.05 | 1.000x / 2.49x |
| `massive_sparse` (`0.500`) | `v66_lpt_2w` | **3,028.86** | **60.85** | **1.048x / 2.61x** |

## 3. Artifact Provenance (SHA-256 Prefixes)

- `experiments/v66/v66_kernel.c`: `595b202a2b3e`
- `experiments/v66/gno_v66_heavy_lpt_megakernel.cu`: `0ada22d712e7`
- `experiments/v66/measurements-v66.csv`: `6dc44f9af1cd`
- `experiments/v66/summary-v66.json`: generated by `PYTHONPATH=. python3 experiments/v66/experiment.py`
