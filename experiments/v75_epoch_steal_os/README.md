# v7.5 `GNO-EPOCH-STEAL-OS`: Zero-Copy Dual-Generation CoW Slab & Lock-Free Cross-ASID Work-Stealing

## Overview
`v7.5` directly attacks the two remaining bottlenecks exposed by `v7.4` (`GNO-UNIFIED-OS`):
1. **Per-Tick Slab Compaction `memcpy` Overhead**: Replaces `v7.4`'s sparse CoW copy + tick-commit compaction (`1.08–4.37 MiB` copied over 16 ticks) with a **Zero-Copy Dual-Generation Per-Page CoW Slab** that fuses `load(gen) -> compute IR -> store(gen ^ 1)` into a single pass (`0 B` CoW/compaction `memcpy`) and commits or rolls back faulting ASIDs in $O(1)$ via generation-bit flips.
2. **Skewed Multi-ASID Straggler Imbalance**: Replaces single-thread / static-ASID execution with a **Lock-Free Cross-ASID Page-Tile Work-Stealing Scheduler** (`atomic_fetch_add` over flattened `(asid, page)` tiles with batch granularity `B ∈ {1, 4, 16, 64}` and an atomic spin-epoch barrier mirroring CUDA cooperative `grid.sync()`).

## Structured Experiment Record (H / T / D / C / U)
- **H (Hypothesis)**:
  - **H1**: Eliminating CoW/compaction `memcpy` via a dual-generation per-page slab reduces `os_sparse_service` P50 latency by `>1.5×` over `v7.4` while cutting peak memory slightly (`snap_dir` removed) and preserving exact 64-bit semantics.
  - **H2**: On skewed nonlinear OS workloads (`os_skewed_straggler_nl`, unseen `holdout_bursty_skew`), static per-ASID 2T partitioning stalls near `1.0×` due to the straggler ASID, whereas lock-free cross-ASID work-stealing (`B ∈ {4, 16}`) achieves `>1.7×` speedup on a 2-CPU host while exposing the expected 2T thread-launch crossover on tiny `23 µs` sparse workloads.
  - **H3**: Over the 14-config discrete runtime space `(mode, batch, avx512)`, `ucb1_bandit` and `evo_es` outperform `random` search on strictly unseen holdout latency under a 10-evaluation budget.
- **T (Test & Verification)**:
  - **Formal (SymPy)**: Proved `dual_gen_disjoint: True`, `affine_collapse_exact: True`, `rollback_noninterference: True` (with stdlib fallback for minimal CI).
  - **Independent Pure-Python Oracle**: `0 / 5` mismatches across all modes on skewed, unsorted active pages with nonlinear `mix64` and 2 fault ticks.
  - **Cross-Mode Differential Check**: `0 / 336` mismatches across 4 profiles × 7 configs × 12 samples.
  - **4-Mutant Kill Suite**: `4 / 4` killed (`MUTANT_GEN_CORRUPT`, `MUTANT_SKIP_FAULT_ROLLBACK`, `MUTANT_BAD_AFFINE_COMPOSE`, `MUTANT_BAD_SIMD_LANE`).
  - **Sanitizers**: Standalone C driver compiled with `gcc -O1 -g -fsanitize=address,undefined -Wall -Wextra -Werror -pthread -mavx512f -mavx512dq` passed cleanly (`0` errors).
- **D (Data — 16 ticks, 2T host, 12 samples/cell, `physical_gpu_ready = false`)**:

| Profile | Config | P50 (µs) | P95 (µs) | Speedup vs M0 | Peak Mem (B) | Memcpy (B) | Atomics |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `os_sparse_service` | `M0_v74_compact_1t` | 55.20 | 58.78 | 1.00× | 73,728 | 1,081,344 | 0 |
| `os_sparse_service` | `M1_epoch_zerocopy_1t` | **23.19** | 23.81 | **2.38×** | 71,680 | **0** | 0 |
| `os_sparse_service` | `M2_static_asid_2t` | 254.69 | 5,998.68 | 0.22× | 71,680 | 0 | 0 |
| `os_sparse_service` | `M3_steal_2t_b16` | 109.28 | 118.67 | 0.51× | 71,680 | 0 | 96 |
| `os_mixed_dense_nl` | `M0_v74_compact_1t` | 2,646.73 | 2,750.42 | 1.00× | 270,336 | 4,065,280 | 0 |
| `os_mixed_dense_nl` | `M2_static_asid_2t` | **1,436.96** | 1,558.36 | **1.84×** | 268,288 | 0 | 0 |
| `os_mixed_dense_nl` | `M3_steal_2t_b1` | 2,026.48 | 2,062.69 | 1.31× | 268,288 | 0 | 4,128 |
| `os_mixed_dense_nl` | `M3_steal_2t_b64` | 1,449.93 | 1,543.90 | 1.83× | 268,288 | 0 | 96 |
| `os_skewed_straggler_nl` | `M0_v74_compact_1t` | 5,789.98 | 5,861.86 | 1.00× | 286,720 | 4,368,384 | 0 |
| `os_skewed_straggler_nl` | `M2_static_asid_2t` | 5,762.77 | 6,053.42 | 1.00× | 284,672 | 0 | 0 |
| `os_skewed_straggler_nl` | `M3_steal_2t_b4` | **3,111.52** | 3,232.30 | **1.86×** | 284,672 | **0** | 1,120 |
| `holdout_bursty_skew` | `M0_v74_compact_1t` | 5,293.85 | 5,380.55 | 1.00× | 262,144 | 3,901,440 | 0 |
| `holdout_bursty_skew` | `M2_static_asid_2t` | 5,338.41 | 13,064.33 | 0.99× | 260,096 | 0 | 0 |
| `holdout_bursty_skew` | `M3_steal_2t_b16` | **2,766.45** | 2,836.73 | **1.91×** | 260,096 | **0** | 288 |

**Search-Method Comparison (Budget=10, 3 trials, Train → Strictly Unseen Holdout)**:

| Algorithm | Mean Train (µs) | Mean Unseen Holdout (µs) | Example Discovered Config |
| :--- | ---: | ---: | :--- |
| `ucb1_bandit` | **1,786.07** | **3,117.95** | `M3_steal_2t_b64_avx1` |
| `evo_es` | 2,074.00 | 3,681.89 | `M3_steal_2t_b64_avx1` |
| `random` | 1,791.42 | 4,421.93 | `M3_steal_2t_b16_avx1` |

- **C (Conclusion & Negative / Crossover Findings)**:
  - **H1 PASS**: Dual-generation zero-copy slab cuts `os_sparse_service` P50 by **`2.38×`** (`55.20 µs → 23.19 µs`) while eliminating `1.08–4.37 MiB` of CoW/compaction `memcpy` (`→ 0 B`).
  - **H2 PASS + Honest Crossover**: On skewed straggler workloads, static-ASID 2T stalls at `0.99×–1.00×`, while lock-free cross-ASID stealing achieves **`1.86×`** (`os_skewed_straggler_nl`, `B=4`) and **`1.91×`** (`holdout_bursty_skew`, `B=16`) — reaching ~95% of 2-core linear scaling. Conversely, on tiny `23 µs` `os_sparse_service`, spawning a 2nd thread incurs `0.18×–0.51×` overhead, confirming that work-volume gating must keep ultra-short ticks single-threaded.
  - **H3 PASS**: On strictly unseen holdout, `ucb1_bandit` (`3,117.95 µs`) > `evo_es` (`3,681.89 µs`) > `random` (`4,421.93 µs`).
- **U (Uncertainty & Hardware Boundary)**:
  - **`physical_gpu_ready = false`**: All timings were measured on an `x86_64` 2-CPU container (`gcc 12.2.0`, `Python 3.11.2`). Multi-core scaling is bounded by `2` hardware CPUs, and physical GPU metrics (SM occupancy, cooperative grid launch overhead, HBM bandwidth, J/op) remain **unmeasured**. `gno_v75_epoch_steal_os.cu` provides the cooperative-groups CUDA blueprint ready for physical GPU validation.

## Reproducibility & Checksums
- `measurements_summary-v75.csv` SHA-256 prefix: `2a9fa4b10475` (28 rows)
- `search_holdout-v75.csv` SHA-256 prefix: `d056a0424558` (3 rows)
- `gno_v75_epoch_steal_os.cu` SHA-256 prefix: `0245cdca3d9b`

```bash
PYTHONPATH=. python3 -m unittest tests/test_v75_epoch_steal_os.py -v
PYTHONPATH=. python3 -m experiments.v75_epoch_steal_os.cli
```
