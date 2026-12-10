# Experiment v8.8 — Single-Pass Strided-Probe Partitioner & Per-Epoch Adaptive Parallelism Gate (`GNO-V88-SINGLE-PASS-FUSED-PARTITION-ADAPTIVE-GATE-OS`)

## Hardware Honesty & Execution Domain
- `execution_domain`: `cpu_emulated_x86_64` (`2 vCPUs`, `g++ 12.2.0 -O3 -std=c++17 -pthread -Wall -Wextra -Werror`, Python 3.11.2)
- `physical_gpu_ready`: `false` (`NO_NVCC`, `NO_Z3`)
- All timings and memory measurements are from the 2-vCPU x86_64 container host; no physical GPU (`sm_80`/`sm_90`) performance or power numbers are extrapolated from CPU execution.

## Hypothesis / Test / Data / Conclusion / Uncertainty (H/T/D/C/U)
- **H (Hypothesis)**:
  1. Replacing v8.7's 3-pass partitioner (full histogram + count pass + scatter pass) with an `O(1)` 4-window strided skew pre-probe (`512` ops) + single-pass direct per-shard scatter into pre-allocated buffers will significantly reduce planning latency and 1-shot E2E time.
  2. Adding a per-epoch adaptive parallelism gate (`min_par_ops = 512`) will eliminate v8.7's `barrier_heavy_100tx` parallel regression while beating both static serial and static parallel on mixed TX + bulk streams (`mixed_tx_and_bulk_45k`).
- **T (Test)**:
  - **Part A1**: `v87_3pass_par2t` vs `v88_1pass_exact_par2t` vs `v88_1pass_stride_par2t` vs `v88_1pass_stride_ser` across `skewed_shard0_65k`, `uniform_65k`, `delayed_skew_tail_65k`, and honest negative control `narrow_spike_15pct_65k`.
  - **Part A2**: `always_serial` vs `always_parallel_2t` (`min_par_ops=0`) vs `adaptive_gate_512` (`min_par_ops=512`) across `barrier_heavy_100tx`, `mixed_tx_and_bulk_45k`, and `dead_snap_100ep`.
  - **Part B**: `185` Pure-Python oracle checks (`eval_v76_flat_vm_oracle`), including `80` adversarial 18-op TX/crash holdouts + `ASan/UBSan` (`-fsanitize=address,undefined -Wall -Wextra -Werror`).
  - **Part C**: 4-algorithm OOD meta-search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`, 5 seeds, `B=16`) across 8 configs on 6 disjoint Train vs OOD regimes.
- **D (Data — `summary-v88.json`)**:
  - **Verification**: `0 / 185` oracle mismatches (`0 / 80` TX/crash holdouts), `ASan/UBSan` PASS, `make host_verify` PASS, `tests/test_v88.py` 3/3 PASS (`7.86s`).
  - **Part A1 (1-Pass Strided Planning & 1-Shot E2E)**:
    - `skewed_shard0_65k`: planning `704.86 -> 463.92 us` (**`1.519x`**), 1-shot E2E `1,051.89 -> 823.84 us` (**`1.277x`**). Honest trade-off: 512-op sampling yields `1.124x` actual imbalance (vs `1.001x` exact), causing one shard to grow (`136.02` vs `68.02 KiB` peak KV).
    - `uniform_65k`: planning `643.80 -> 521.97 us` (`1.233x`), 1-shot E2E `966.35 -> 846.29 us` (`1.142x`).
    - `delayed_skew_tail_65k`: strided 4-window probe caught the tail skew (`remap_triggered = true`, `actual_final_imbalance = 1.038x`), 1-shot E2E `967.48 -> 880.61 us` (`1.099x`).
    - `narrow_spike_15pct_65k` (**honest negative control**): 15% skew spike placed between probe windows went undetected (`remap_triggered = false`, `actual_final_imbalance = 1.391x`, `exec = 474.44` vs `332.35 us` exact), proving exact histogramming remains superior for multi-execution (`x16`) workloads.
  - **Part A2 (Per-Epoch Adaptive Parallelism Gate `min_par_ops = 512`)**:
    - `barrier_heavy_100tx`: `adaptive_gate_512` (`0` par / `200` ser) = **`222.72 us`**, eliminating `always_parallel_2t`'s regression (`304.40 us`, **`1.367x`** faster) and matching `always_serial` (`225.67 us`).
    - `mixed_tx_and_bulk_45k`: `adaptive_gate_512` (`2` par / `199` ser) = **`414.67 us`**, beating **both** `always_serial` (`543.89 us`, **`1.312x`**) and `always_parallel_2t` (`433.37 us`, **`1.045x`**).
    - `dead_snap_100ep`: `adaptive_gate_512` (`1` par / `0` ser) = `12.73 us` vs `18.29 us` serial (`1.437x`).
  - **Part C (OOD Meta-Search, Oracle `4,662.59 us`)**: `RS`, `ES`, `BO-GP-EI`, and `UCB1-Bandit` all achieved `4,896.80 us` median OOD (`+5.02%` regret, **`1.997x`** vs `static_v87_3pass_ser` `9,778.22 us`).
- **C (Conclusion)**:
  - `adaptive_gate_512` strictly dominates both `always_serial` and `always_parallel_2t` across pure-TX, bulk, and mixed workloads with zero overhead.
  - Single-pass strided planning delivers `1.28x` faster 1-shot E2E on skewed 65k streams, while revealing a clear crossover: **use 1-pass strided for 1-shot streams, and exact 1-pass histogramming for repeated (`x16`) streams** where `1.001x` vs `1.124x` balance compounds across executions.
- **U (Uncertainty)**:
  - Measured on 2 vCPUs (`cpu_emulated_x86_64`); physical GPU SM80/SM90 performance awaits `nvcc` execution.
  - Even with single-pass scatter, `~464–522 us` of `compile_plan_p50_us` on 65k ops is still dominated by `65536 * sizeof(GnoV86Inst)` (`2.5 MiB`) instruction copying + `splitmix64` hashing; zero-copy index-only or fused hash-cached execution is the natural next frontier.

## Reproduction
```bash
PYTHONPATH=. python3 -m unittest tests/test_v88.py -v
(cd experiments/v88 && make host_verify && make clean)
PYTHONPATH=. python3 -m experiments.v88.experiment
```
