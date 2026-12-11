# Experiment v8.9 — Zero-Copy 8-Byte Hash-Cached Index Partitioner & Direct-Serial Crossover (`GNO-V89-ZERO-COPY-HASH-CACHED-PARTITION-OS`)

## Hardware Honesty & Execution Domain
- `execution_domain`: `cpu_emulated_x86_64` (`2 vCPUs`, `g++ 12.2.0 -O3 -std=c++17 -pthread -Wall -Wextra -Werror`, Python 3.11.2)
- `physical_gpu_ready`: `false` (`NO_NVCC`, `NO_Z3`)
- All timings and memory metrics are measured strictly on the 2-vCPU x86_64 container host; no physical GPU (`sm_80`/`sm_90`) metrics are extrapolated.

## Hypothesis / Test / Data / Conclusion / Uncertainty (H/T/D/C/U)
- **H (Hypothesis — PARTIALLY FALSIFIED ON SPEED, CONFIRMED ON 4x PLAN-RAM)**:
  Replacing v8.8's 32-byte `GnoV86Inst` per-shard copy with an 8-byte zero-copy `GnoV89Ref {uint32_t idx; uint32_t h32;}` (4.0x lower scatter memory + zero `splitmix64(k)` calls during lookup/prefetch) was hypothesized to accelerate both planning and execution. We also tested honestly against a zero-plan `direct_serial_0plan` baseline (no strawman).
- **T (Test)**:
  - **Part A1**: `direct_serial_0plan` vs `v88_copy40_1p_par` (32-byte value copy) vs `v89_ref8_stride_par` vs `v89_ref8_exact_par` on `skewed_shard0_65k`, `uniform_65k`, `mixed_tx_and_bulk_45k`, and large-DRAM stress `large_uniform_262k` (262,144 ops = 8 MiB stream).
  - **Part B**: `176` Pure-Python oracle checks (`eval_v76_flat_vm_oracle`), including `80` adversarial 18-op TX/crash holdouts + `ASan/UBSan` (`-fsanitize=address,undefined -Wall -Wextra -Werror`).
  - **Part C**: 4-algorithm OOD meta-search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`, 5 seeds, `B=16`) across 8 configs on 6 disjoint Train vs OOD regimes.
- **D (Data — `summary-v89.json`)**:
  - **Verification**: `0 / 176` oracle mismatches (`0 / 80` TX/crash holdouts), `ASan/UBSan` PASS, `make host_verify` PASS, `tests/test_v89.py` 3/3 PASS (`5.37s`).
  - **Honest Falsification (`v89_ref8` vs `v88_copy32`)**:
    - `plan_scatter_kib` dropped by **exact `4.00x`** (`2,048 -> 512 KiB` on 65k; `8,192 -> 2,048 KiB` on 262k).
    - **HOWEVER**, `v89_ref8_stride_par` was **slower** than 32-byte contiguous copy (`v88_copy40_1p_par`) on all 1-shot workloads:
      - `skewed_shard0_65k`: 1-shot E2E `965.30` vs `879.41 us` (`0.911x`).
      - `uniform_65k`: 1-shot E2E `938.46` vs `845.50 us` (`0.901x`).
      - `large_uniform_262k`: 1-shot E2E `4,586.36` vs **`3,477.02 us`** (`0.758x`; exec `1,723.56` vs `1,425.59 us`).
    - **Root Cause**: Eliminating 4-cycle `splitmix64(k)` is hidden by out-of-order execution, whereas indirect reads `base_ops[rf.idx]` across an 8 MiB array degrade L2 spatial locality vs contiguous per-shard 32-byte streams.
  - **Honest 1-Shot vs `x16` Crossover vs `direct_serial_0plan`**:
    - `mixed_tx_and_bulk_45k` (1-shot): **`direct_serial_0plan` wins** (`672.36` vs `833.61 us` copy32).
    - `skewed_shard0_65k` / `uniform_65k` (1-shot): `v88_copy40_1p_par` beats `direct_serial_0plan` (`879.41` vs `939.24 us`; `845.50` vs `903.36 us`).
    - `large_uniform_262k`: `v88_copy40_1p_par` beats `direct_serial_0plan` by **`1.63x`** on 1-shot E2E (`3,477.02` vs `5,672.57 us`) and **`3.18x`** on `x16` (`24,860.81` vs `79,031.22 us` — superlinear on 2 vCPUs due to per-shard L2/L3 cache locality!).
  - **Part C (OOD Meta-Search, Oracle `4,348.95 us`)**: `BO-GP-EI` and `UCB1-Bandit` reached `4,538.36 us` (`+4.36%` regret, 0 variance across 5/5 seeds, **`2.037x`** vs `static_off_direct_ser` `9,244.39 us`), automatically selecting `direct_ser` for 1-shot small/barrier streams, `copy40_par` for 1-shot bulk, and `ref8_par` for repeated `x16` streams.
- **C (Conclusion)**:
  - Keep **32-byte contiguous per-shard copy (`copy32`)** as the default high-throughput parallel layout on x86_64; reserve **8-byte `GnoV89Ref`** strictly for RAM-constrained plan budgets (`4x` lower plan memory).
  - Use **`direct_serial_0plan`** for 1-shot small/mixed streams (`< 50k` ops) and **partitioned parallel `copy32`** for `>= 65k` 1-shot or any repeated (`x16`) workload.
- **U (Uncertainty)**:
  - Measured on 2 vCPUs (`cpu_emulated_x86_64`); on physical GPUs (SM80/SM90), uncoalesced indirect global reads `base_ops[rf.idx]` would likely penalize `ref8` even more severely than on x86_64, further favoring contiguous per-shard buffers.

## Reproduction
```bash
PYTHONPATH=. python3 -m unittest tests/test_v89.py -v
(cd experiments/v89 && make host_verify && make clean)
PYTHONPATH=. python3 -m experiments.v89.experiment
```
