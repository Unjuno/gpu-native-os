# Experiment v8.7 — Skew-Aware LPT-64 Virtual-Bucket Remap & Partitioned Epoch-Parallel OS (`GNO-V87-SKEW-AWARE-SHARD-PARALLEL-OS`)

## Hardware Honesty & Execution Domain
- `execution_domain`: `cpu_emulated_x86_64` (2 vCPUs, `g++ 12.2.0 -O3 -std=c++17 -pthread -Wall -Wextra -Werror`, Python 3.11.2)
- `physical_gpu_ready`: `false` (`NO_NVCC`, `NO_Z3`)
- All latency, speedup, and memory numbers below are measured on the 2-vCPU x86_64 container host. Physical GPU (`sm_80`/`sm_90`) kernel latency and power are **not** extrapolated from CPU measurements; standalone `.cu` source generation (`make host_verify`) is verified on host and ready for `nvcc` compilation on physical GPU hardware.

## Hypothesis / Test / Data / Conclusion / Uncertainty (H/T/D/C/U)
- **H (Hypothesis)**: Under adversarial key-hash skew (90% of keys hitting static shard 0, `3.60x` imbalance), static shard partitioning stalls parallel execution on the straggler shard and bloats its KV slab by `4x`. A 64-vbucket LPT greedy bin-packing remap (`GnoV87ShardMap`, 64-byte L1 table) paired with 2-pass epoch partitioning and a persistent 2-thread atomic `SpinWorker` will restore `1.00x` balance, unlock ~`2x` parallel execution speedup on 2 vCPUs, and collapse dead-`SNAPSHOT` epochs into a single parallel wave — while small barrier-heavy epochs (`barrier_heavy_100tx`) will degrade under parallelization and require `min_par_ops` serial fallback.
- **T (Test)**:
  - **Part A1**: 4 variants (`static_serial`, `static_parallel_2t`, `lpt64_serial`, `lpt64_parallel_2t`) on `skewed_shard0_65k` (65,536 ops), `uniform_65k` (65,536 ops), and `small_stream_2k` (2,048 ops).
  - **Part A2**: `barrier_heavy_100tx` (200 real `TX_BEGIN`/`TX_COMMIT` epochs, honest negative control) vs `dead_snap_100ep` (100 dead `SNAPSHOT`s with `CHECKPOINT_GATE` elision).
  - **Part B**: Bit-exactness verification against independent Pure-Python oracle (`eval_v76_flat_vm_oracle`) across 178 checks (including 80 adversarial TX/crash holdouts) + ASan/UBSan (`-fsanitize=address,undefined`) on TX and skew workloads.
  - **Part C**: 4-algorithm OOD meta-search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`, 5 seeds each) across 8 configurations and 6 disjoint Train vs OOD Holdout regimes.
- **D (Data — `summary-v87.json`)**:
  - **Verification**: `0 / 178` oracle mismatches (`0 / 80` TX/crash holdouts), ASan/UBSan PASS, `make host_verify` PASS, `tests/test_v87.py` 3/3 PASS. Also caught and fixed a transaction-boundary resize starvation bug via deferred `gno_v86_maybe_rehash` on `TX_COMMIT`/`TX_ABORT`/`SNAPSHOT`/`CRASH_RECOVER`.
  - **Part A1 (`skewed_shard0_65k`)**: `static_imbalance = 3.599x -> final_imbalance = 1.000x`, `max_shard_peak_kv = 272.02 -> 68.02 KiB` (`4.00x` per-shard peak KV reduction), `exec_p50 = 741.76 us` (`static_serial`) / `677.43 us` (`static_parallel_2t`) -> **`333.82 us`** (`lpt64_parallel_2t`, **`2.222x`** vs `static_serial`, **`2.029x`** vs `static_parallel_2t`, `P99 = 337.64 us`).
  - **Part A1 (`uniform_65k` & `small_stream_2k`)**: `uniform_65k` `lpt64_parallel_2t` = `349.25 us` (`2.091x` vs serial `730.13 us`, `0.980x` vs `static_parallel_2t` `342.40 us`, `remap_triggered = false`); `small_stream_2k` = `9.84 us` (`1.946x` vs serial `19.15 us`).
  - **Part A2 (`barrier_heavy_100tx` vs `dead_snap_100ep`)**:
    - `barrier_heavy_100tx` (200 epochs, honest negative control): `coal_off_serial` `239.01 us` vs `coal_off_parallel_2t` `353.96 us` (`0.675x` — spin-barrier overhead hurts tiny 128-op epochs).
    - `dead_snap_100ep` (100 dead `SNAPSHOT`s): `checkpoint_gate_parallel_2t` collapses `100 -> 1` epoch (`100` snapshots elided, `92.0%` op reduction), `exec_p50 = 306.00 us -> 10.24 us` (**`29.88x`** vs serial, `P99 = 10.67 us`).
  - **Part C (OOD Meta-Search, Oracle `6,367.26 us`)**: `RS`, `ES`, `BO-GP-EI`, and `UCB1-Bandit` all achieved `6,385.00 us` median OOD (`+0.28%` regret, **`2.271x`** vs `static_off_static_ser` `14,502.31 us`; `RS`/`BO-GP-EI`/`UCB1-Bandit` hit `6,385.00 us` on 5/5 seeds).
- **C (Conclusion)**: LPT-64 virtual-bucket remapping eliminates both straggler stall and `4x` per-shard KV slab bloat under adversarial skew, while `CHECKPOINT_GATE` dead-`SNAPSHOT` elision turns fragmented 100-epoch streams into a single parallel wave. Conversely, real barrier-heavy streams with tiny epochs (`128` ops/epoch) must remain serial via `min_par_ops` gating.
- **U (Uncertainty)**:
  - Measured strictly on 2 vCPUs (`cpu_emulated_x86_64`); physical GPU SM/block-level scaling (`S = 4..32` shards, cooperative grid barriers) awaits `nvcc` execution on real SM80/SM90 silicon.
  - Under `1`-shot workloads, the 2-pass epoch partitioner (`~831 us` on 65k ops) dominates E2E time (`1,165.06 us` vs `1,562.01 us`); amortizing or fusing partitioning with online ingestion is a clear next target.

## Reproduction
```bash
PYTHONPATH=. python3 -m unittest tests/test_v87.py -v
(cd experiments/v87 && make host_verify && make clean)
PYTHONPATH=. python3 -m experiments.v87.experiment
```
