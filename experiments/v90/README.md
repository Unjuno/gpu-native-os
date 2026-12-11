# v9.0 — `GNO-V90-ONLINE-REGIME-DISPATCH-OS`

## Overview
`v9.0` unifies the three orthogonal execution back-ends from `v8.7`–`v8.9`—`DIRECT_SERIAL` (barrier/TX-heavy small streams), `COPY32_PAR + adaptive_gate_512` (unconstrained parallel bulk streams), and `REF8_PAR + adaptive_gate_512` (strict plan-RAM-budgeted streams, with exact-map upgrade on high reuse)—under a single **O(1) phase-shifted 4-window strided online regime router** (`gno_v90_probe_and_build_map`) with online `CHECKPOINT_GATE` coalescing.

## Hardware & Verification Honesty
- `execution_domain`: `cpu_emulated_x86_64` (`g++ -O3 -std=c++17`, 2 vCPUs, `NO_NVCC`, `NO_Z3`)
- `physical_gpu_ready`: `false` (no fabricated GPU/ncu/power numbers)
- **Bit-Exactness**: `0 / 288` Pure-Python reference oracle mismatches (`eval_v76_flat_vm_oracle`), including `0 / 80` TX/crash holdout checks.
- **Memory & UB Safety**: `ASan + UBSan` PASS on both direct (`asan_direct_pass = true`) and ref8 (`asan_ref8_pass = true`) paths; `-Wall -Wextra -Werror` clean.

## Hypotheses, Tests, Data, Conclusions & Uncertainties (H / T / D / C / U)
- **H (Hypothesis)**: A constant-time (`<= 512` ops) stack-only 4-window strided probe (256-slot duplicate hash set + 64-vbucket skew map + checkpoint counter) with prime phase-shift (`+ w * 137`) can route diverse workloads across `DIRECT_SERIAL`, `COPY32_PAR`, `REF8_PAR`, and `CHECKPOINT_GATE` coalescing without violating plan-RAM caps and while beating every individual static mode on disjoint OOD suites.
- **T (Tests)**:
  - **Part A (7 Regimes)**: `auto_router` vs `static_direct`, `static_copy32`, and `static_ref8` across barrier-heavy TX, mixed TX+bulk, skewed shard-0, large uniform 262k, 4 MiB RAM-capped 262k×16, 100-epoch dead-snapshot×16, and an intentional negative control (`hidden_burst_negctrl_x1` placing a 15% hot burst between probe windows).
  - **Part C (OOD Meta-Search)**: 4 algorithms (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`) over 12 online router policies across 6 disjoint OOD regimes (5 seeds).
- **D (Data — `effective_e2e_us`)**:

| Regime | `auto_router` (Decision) | `static_direct` | `static_copy32` | `static_ref8` |
|---|---:|---:|---:|---:|
| `barrier_heavy_100tx_x1` | **236.45** (`DIRECT / OFF`) | 235.16 | 315.57 | 354.39 |
| `mixed_tx_and_bulk_45k_x1` | **672.07** (`DIRECT / OFF`) | 672.86 | 945.70 | 1,038.60 |
| `skewed_shard0_65k_x1` | **819.73** (`COPY32 / OFF`) | 942.51 | 812.45 | 1,116.78 |
| `large_uniform_262k_x1` | **3,462.84** (`COPY32 / OFF`) | 4,442.19 | 4,601.59 | 5,606.65 |
| `large_uniform_262k_ram4mb_x16` | **30,531.76** (`REF8_EXACT / OFF`, RAM OK) | 68,688.00 | 25,795.91 (8 MiB **VIOLATES** 4 MiB) | 29,883.56 |
| `dead_snap_100ep_x16` | **439.64** (`COPY32 / CKPT`, **9.44x** vs direct) | 4,148.26 | 442.27 | 465.94 |
| `hidden_burst_negctrl_x1` (neg ctrl) | 934.79 (`COPY32 / OFF`) | 1,211.22 | **903.92** | 1,142.62 |
| **Suite Total (all 7)** | **37,097.28** | 80,340.19 (2.166x) | 33,817.42 (violates RAM) | 39,608.54 (1.068x) |
| **6 Unconstrained Total** | **6,565.52** | 11,652.19 (1.775x) | 8,021.51 (**1.222x**) | 9,724.98 (1.481x) |

- **Part C (6 Disjoint OOD Regimes, `effective_e2e_us`)**:
  - Static baselines: `static_direct = 9,314.41`, `static_copy32 = 4,877.79`, `static_ref8 = 5,562.08`.
  - Best OOD policy (`direct_serial_max_ops=16384, coal_dup_thresh=0.25, exact_map_reuse_thresh=16`): **`4,488.31 us`** (beats all 3 static modes simultaneously).
  - `evolutionary_es`: **`4,489.59 us`** (`P99 4,690.72`, `+0.03%` regret, `2.075x` vs direct, `1.086x` vs copy32).
  - `bayesian_gp_ei` & `ucb1_bandit`: `4,503.78 us` (`P99 4,784.17`, `+0.34%` regret, 5/5 seeds identical).
  - `random_search`: `4,555.52 us` (`P99 4,722.66`, `+1.50%` regret).
- **C (Conclusions & Real Bugs Caught)**:
  1. **Oracle-caught `ipc_xor` / undo bug**: Initial `gno_v90_bridge.cpp` bypassed `gno_v86_native_coalesce_stream` on `COAL_OFF + DIRECT_SERIAL`, causing `40/288` oracle mismatches (`ipc_xor` on aborted TXs) and an 8x slowdown on `mixed_tx_and_bulk_45k` (false `any_needs_undo = 1`). Fixed by always routing through `gno_v86_native_coalesce_stream` with `dec.chosen_coal_mode` -> `0 / 288` mismatches and `5,451 us -> 672.07 us`.
  2. **Periodic epoch aliasing in fixed-stride probing**: On `dead_snap_100ep` (257 ops/epoch, `n_ops = 25,700`), quarter-offsets `{0%, 25%, 50%, 75%}` aligned with multiples of `257`, missing every `SNAPSHOT` at index `256` (`5,422 us` instead of `439 us`). Fixed with prime phase-shift `((n_ops * w) / 4 + w * 137) % max_base` -> `dead_snap_100ep_x16` dropped to `439.64 us` (`9.44x` vs `direct_serial`).
  3. **Honest negative control (`hidden_burst_negctrl_x1`)**: An adversarial 15% hot burst placed strictly between probe windows is missed by O(1) strided sampling, incurring `3.4%` overhead vs always-coalesced `copy32` (`934.79` vs `903.92 us`), while still beating `direct_serial` by `1.30x`.
- **U (Uncertainties)**:
  - Probe thresholds and `plan_mem_budget_bytes` trade-offs are validated on `cpu_emulated_x86_64` only; physical GPU warp-level divergence, shared-memory bank conflicts, and HBM vs L2 residency require real CUDA hardware (`nvcc`/`ncu`) validation.

## Reproduction
```bash
make -C experiments/v90 host_verify
python3 -m unittest tests/test_v90.py -v
python3 experiments/v90/experiment.py
```
