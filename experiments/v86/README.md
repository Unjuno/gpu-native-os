# GPU-Native OS v8.6 (`GNO-V86-GATED-COALESCER-BIDIR-SLAB-OS`)

## Overview
v8.6 directly addresses the two remaining bottlenecks measured in v8.5:
1. **Online Cardinality-Gated Streaming Coalescer (`CHECKPOINT_GATE`)**: Combines a zero-extra-cost Pass-0 dead-`SNAPSHOT` count with an `O(1)` 4-window strided L1 checkpoint pre-probe (`4 x 64 = 256` ops at `0%/25%/50%/75%` offsets in a 512-slot stack hash set). Rejects `cold_unique_32k` in `77.88 us` (`17.66x` faster compile rejection, `3.60x` faster 1-shot E2E vs `FULL`), while catching `delayed_hot_32k` (where naive `PREFIX_ABORT` falsely aborts), `zipf_hot_65k`, and `churn_24ep`.
2. **Hysteretic Bidirectional Zero-Malloc Ping-Pong Slab Arena (`SHRINK_LOAD_PCT = 12%`)**: Extends v8.5's pre-allocated ping-pong slab arena with downward geometric shrink (`live <= 12%` -> target `<= 25%` load, strict hysteresis gap vs `60%` growth). Reclaims active KV footprint by **`8.0x`** (`544.03 -> 68.03 KiB`) on `burst_drain_hot` with **`0` heap allocations during execution**, **`0` dropped inserts**, and **`0` shrinks (`1.28x` faster than naive `35%` shrink thrashing)** on `oscillate_thrash_control`.

## Measured Results (`execution_domain = cpu_emulated_x86_64`, `physical_gpu_ready = false`)
- **Verification**: `248 / 248` independent Pure-Python oracle checks (`0` mismatches, including `80 / 80` adversarial 18-op TX/crash holdouts across `S in {1, 4}` and all 4 coalescing modes), ASan/UBSan (`-Wall -Wextra -Werror`) PASS, `make host_verify` PASS, `tests/test_v86.py` 3/3 PASS.
- **Part A1 (`checkpoint_gate` vs `full` / `prefix_abort` / `off`)**:
  - `cold_unique_32k`: `633.28 us` 1-shot E2E (`3.60x` vs `full` `2,279.09 us`, `aborted_cold = true`).
  - `delayed_hot_32k`: `275.02 us` 1-shot E2E (`1.37x` vs `off` `377.87 us`, `1.58x` vs `prefix_abort` `434.80 us`, `86.72%` op reduction).
  - `zipf_hot_65k`: `976.02 us` 1-shot E2E (`1.04x` vs `off` `1,010.59 us`, `88.92%` op reduction).
  - `churn_24ep`: `224.76 us` exec (`3.60x` vs `off` `808.04 us`, `56.85%` op reduction, `25/25` `SNAPSHOT`s elided).
- **Part A2 (`burst_drain_hot` & `oscillate_thrash_control`)**:
  - `burst_drain_hot`: `544.03 -> 68.03 KiB` (**`8.0x`** active KV reclaim), `1,345.39 us` vs `1,314.59 us` (`0.977x`, honest `2.3%` drain-rehash overhead), `0` heap allocs, `cuda_device_growth_supported = true`.
  - `oscillate_thrash_control`: `shrink=12%` has `0` shrinks (`560.77 us`) vs naive `shrink=35%` (`716.77 us`, `grow=5`, `shrink=2`, `scrub=1`, **`1.28x`** slower).
- **Part C (Joint E2E Meta-Search, 8 Disjoint OOD Regimes, 16 configs, `B = 24`, 5 seeds, OOD Oracle `3,721.31 us`)**:
  - Static `checkpoint_rh80_sh12` (`4,012.69 us`) beats static `off_rh80_sh0` (`14,285.98 us`, `3.56x`) and static `full_rh80_sh0` (`4,208.13 us`, `1.05x`).
  - `evolutionary_es`: `3,853.64 us` (`+3.56%` regret); `random_search`: `3,854.54 us` (`+3.58%`); `bayesian_gp_ei` = `ucb1_bandit`: `3,860.77 us` (`+3.75%`, zero seed variance).

## Reproducing
```bash
PYTHONPATH=. python3 -m unittest tests/test_v86.py -v
PYTHONPATH=. python3 -m experiments.v86.experiment
cd experiments/v86 && make host_verify && make clean
# On NVIDIA GPU hardware (SM80/SM90):
cd experiments/v86 && make sm80 && ./gno_v86_sm80_bench
```
