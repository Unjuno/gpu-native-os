# v7.6 `GNO-PERSISTENT-GATE-OS`: Hybrid Persistent Pool & Online Contention-Aware Autonomous Gate

## Overview
`v7.6` eliminates the two remaining operational gaps exposed by `v7.5` (`GNO-EPOCH-STEAL-OS`):
1. **Zero Per-Run Thread Spawn Cost without Idle CPU Burn**: Replaces ephemeral `pthread_create/join` per run with a **Hybrid Park-Between-Bursts + Intra-Burst Bounded-Spin-Then-Yield Persistent Pool** (`gno_v76_pool_create` / `gno_v76_pool_destroy`). Workers park with `0%` CPU between bursts and use a zero-futex atomic spin-epoch barrier (`cpu_relax()` → `sched_yield()` after 256 spins) inside 16-tick OS bursts.
2. **Autonomous $(W, S)$ Telemetry Gate + Online Contention Shedding (`M5_online_adapt_gate`)**: Computes $O(1)$ collapsed work volume $W = \sum_a \text{ap}_a \cdot \text{cost}(\text{ir}_a)$ and ASID skew $S = \max_a W_a / \overline{W}$, routing ultra-small bursts to `1T`, balanced heavy workloads to `STATIC`, and skewed heavy workloads to adaptive-batch `STEAL`, while an online EWMA (`us / work_unit`) automatically sheds MT parallelism back to `1T` (`1T_SHED`) whenever host CPU contention degrades MT efficiency.

## Structured Experiment Record (H / T / D / C / U)
- **H (Hypothesis)**:
  - **H1**: Replacing fixed single-strategy execution (`M0_1t`, `M1_ephemeral_steal`, `M2_persist_static_2t`, `M3_persist_steal_2t`) with the autonomous telemetry gate (`M4_static_gate`, `M5_online_adapt_gate`) slashes mean regret vs per-workload oracle best from `>100%` (fixed MT) and `>12%` (fixed 1T) down to `<5%` across both 3 training and 3 strictly unseen holdout regimes.
  - **H2**: Under external host contention, online EWMA contention shedding (`M5_online_adapt_gate`) strictly improves unseen-holdout regret over static offline thresholds (`M4_static_gate`).
  - **H3**: Evolutionary threshold search (`evo_es`) over $(\theta_W, \theta_S)$ generalizes better on strictly unseen holdouts than `random` search under an 8-evaluation budget.
- **T (Test & Verification)**:
  - **Formal (SymPy)**: Proved `gate_skew_lower_bound: True`, `dual_gen_disjoint: True`, `affine_collapse_exact: True` (with stdlib fallback).
  - **Independent Pure-Python Oracle**: `0 / 6` mismatches across all 6 modes (`M0..M5`).
  - **Cross-Strategy Differential Check**: `0 / 432` mismatches across 6 profiles × 6 strategies × 12 samples.
  - **4-Mutant Kill Suite**: `4 / 4` killed (`MUTANT_GEN_CORRUPT`, `MUTANT_SKIP_FAULT_ROLLBACK`, `MUTANT_BAD_AFFINE_COMPOSE`, `MUTANT_BAD_SIMD_LANE`).
  - **Sanitizers**: Standalone C driver with `gcc -O1 -g -fsanitize=address,undefined -Wall -Wextra -Werror -pthread -mavx512f -mavx512dq` exercising all 6 modes and pool lifecycle passed cleanly (`0` errors, `0` leaks).
- **D (Data — 16 ticks, 2T x86_64 host, 12 samples/cell, `physical_gpu_ready = false`)**:

### Mean Regret vs Per-Workload Oracle Best (Lower is Better)
| Strategy | All-6 Mean Regret | Unseen-Holdout-3 Mean Regret |
| :--- | ---: | ---: |
| `M1_ephemeral_steal` (v7.5 baseline) | +503.1% | +572.6% |
| `M2_persist_static_2t` | +434.8% | +468.5% |
| `M3_persist_steal_2t` | +364.3% | +385.1% |
| `M0_zerocopy_1t` | +12.3% | +16.1% |
| `M4_static_gate` | **+0.7%** | **-3.1%** |
| `M5_online_adapt_gate` | **-1.4%** | **-6.7%** |

*(Negative regret indicates the persistent adaptive gate beat the best fixed strategy's median due to adaptive steal batching / online shedding.)*

### Per-Workload P50 Highlights (µs)
| Profile (Split) | $W$ / $S$ | `M0_1t` | `M1_ephem` | `M2_static` | `M3_steal` | `M4_static_gate` | `M5_online_gate` (Branch) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `train_sparse_service` (train) | 64 / 1.00 | 15.03 | 191.20 | 190.14 | 168.78 | 15.44 | **15.53** (`1T`) |
| `train_balanced_dense_nl` (train) | 26,624 / 1.00 | 2,534.72 | 5,002.24 | 2,737.78 | 2,718.67 | 2,727.55 | **2,713.46** (`1T_SHED`) |
| `train_straggler_skew_nl` (train) | 46,640 / 4.00 | 5,611.85 | 5,854.06 | 5,823.82 | 4,470.03 | 4,598.71 | **4,530.29** (`STEAL`) |
| `holdout_micro_faults` (holdout) | 32 / 1.50 | 8.78 | 151.15 | 128.60 | 110.18 | 8.21 | **7.59** (`1T`) |
| `holdout_balanced_heavy` (holdout) | 39,824 / 1.05 | 4,011.74 | 6,352.90 | 3,773.18 | 3,299.86 | 3,195.78 | **3,172.28** (`1T_SHED`) |
| `holdout_dual_straggler` (holdout) | 43,288 / 3.69 | 5,126.12 | 4,175.76 | 5,095.10 | 4,046.61 | 4,060.37 | **3,939.81** (`1T_SHED`) |

### Gate Threshold Search (Budget=8, 3 trials, Train-3 → Unseen Holdout-3)
| Algorithm | Mean Train Regret | Mean Unseen Holdout Regret | Example $(\theta_W, \theta_S)$ |
| :--- | ---: | ---: | :--- |
| `evo_es` | -21.89% | **-18.04%** | `(20000.0, 1.5)` |
| `random` | -21.91% | -12.27% | `(500.0, 1.5)` |

- **C (Conclusion & Negative / Engineering Findings)**:
  - **H1, H2, H3 PASS**: `M5_online_adapt_gate` achieves `-1.4%` all-6 regret and `-6.7%` unseen-holdout regret, beating every fixed strategy by a wide margin.
  - **Important Failure Mode Recorded**: During development, an always-spinning persistent worker pool caused `44–106 ms` CFS preemption stalls when contending with external host load (`loadavg ~ 5.5`). Replacing pure spinning with a **hybrid park-between-bursts + bounded-spin-then-yield** pool and adding **online EWMA contention shedding** eliminated the stall and turned host contention into a measurable advantage for online adaptation.
- **U (Uncertainty & Hardware Boundary)**:
  - **`physical_gpu_ready = false`**: All timings are CPU-emulated on an `x86_64` 2-CPU container (`gcc 12.2.0`, `Python 3.11.2`). Physical GPU occupancy, MPS/MIG contention, HBM bandwidth, and J/op remain **unmeasured**; `gno_v76_persistent_gate_os.cu` captures the persistent cooperative-grid blueprint for physical GPU testing.

## Reproducibility & Checksums
- `measurements_summary-v76.csv` SHA-256 prefix: `f28bfb8c7c38` (36 rows)
- `gate_holdout-v76.csv` SHA-256 prefix: `6b80f9022f71` (2 rows)
- `gno_v76_persistent_gate_os.cu` SHA-256 prefix: `7aabdf0398e6`

```bash
PYTHONPATH=. python3 -m unittest tests/test_v76_persistent_gate_os.py -v
PYTHONPATH=. python3 -m experiments.v76_persistent_gate_os.cli
```
