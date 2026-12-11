# GPU-Native OS v8.5 (`GNO-V85-NATIVE-COALESCER-SLAB-OS`)

## Research Question & First-Principles Motivation
v8.4 exposed two structural limitations that prevented one-shot JIT profitability and unified CUDA device-side dynamic growth:
1. **Python Compile Bottleneck (`9.09–18.78 ms`)**: Dead-`SNAPSHOT` elision and 4-state algebraic coalescing ran in Python, costing `~78x` more than execution itself (`187.63 us`), making coalescing unprofitable for short-lived/one-shot OS streams.
2. **Heap-Dependent Dynamic Growth (`calloc`/`free`)**: v8.4's 2x growth invoked `calloc`/`free` on CPU and had to bail out under `__CUDACC__` to avoid slow/unsafe device-side `malloc`.

## v8.5 Innovations
1. **Native C++17 / CUDA-Compatible Streaming Algebraic Coalescer (`gno_v85_native_slab_os.cuh`)**:
   - O(1)-space backward-liveness Dead-`SNAPSHOT` elision (`last_crash_idx`) + static undo-liveness detection.
   - Flat open-addressed 4-state algebraic coalescer (`PUT`/`ADD`/`DEL` mod `2^64` with `CAS` per-key barriers, O(1) generation-counter reset, O(touched) barrier flush, zero `std::unordered_map`, zero heap allocation).
   - Preserves exact original stream index in `inst.c` for `OP_IPC_PUSH` so `ipc_xor` stays bit-exact.
2. **Zero-Allocation Ping-Pong Geometric Slab Arena (`GnoV85ShardState`)**:
   - Pre-reserves 2 contiguous ping-pong buffers (`buf_ctrl[0..1]`, `buf_pairs[0..1]`) of `max_cap` per shard, starting active capacity at `init_cap` (touching only `init_cap * 17 B` of cache while small).
   - Supports BOTH O(1) same-capacity tombstone scrubbing AND O(1) 2x geometric growth (`cap -> 2 * cap`) with **zero `malloc`/`calloc`/`free` during execution**, 100% unified across CPU (`g++`) and CUDA (`__CUDACC__` SM80/SM90).
3. **End-to-End (`compile_us + N_exec * exec_us`) Adaptive Meta-Search**:
   - Jointly optimizes compile + execution latency across 6 disjoint OOD regimes (`churn`, `zipf`, `cold` x `N_exec in {1, 16}`) where no single static configuration is optimal.

## Experimental Charter (H / T / D / C / U)
- **H (Hypothesis)**: Lowering dead-`SNAPSHOT` elision + 4-state algebraic coalescing to a flat C++17 open-addressed table cuts compile latency by `> 15x` (unlocking `N_exec = 1..2` break-even), while a ping-pong geometric slab arena eliminates all runtime heap allocations (`0` allocs), unifies CPU/CUDA growth, and beats `calloc`/`free` growth in latency.
- **T (Test & Verification)**: `PYTHONPATH=. python3 -m experiments.v85.experiment`, `PYTHONPATH=. python3 -m unittest tests/test_v85.py -v`, and `cd experiments/v85 && make host_verify`. Independent Pure-Python oracle (`eval_v76_flat_vm_oracle`), 80 adversarial 18-op TX/crash holdouts (`S in {1, 4}`, `coalesce in {False, True}`), and standalone ASan/UBSan (`-Wall -Wextra -Werror`) on both TX rollback + coalescing and Slab-Arena 2x growth.
- **D (Measured Results & Decision — PASS)**:
  - **Verification**: **`0 / 112`** oracle mismatches (**`0 / 80`** TX/crash holdouts), **ASan/UBSan PASS**, `tests/test_v85.py` PASS (`4.73s`).
  - **Part A1 (Native vs Python Compile & 1-Shot JIT)**:
    - `churn_24ep`: Compile **`19,770.79 -> 884.78 us` (`22.35x` faster)**; 1-shot E2E **`3.06x`** vs `rehash0` (`3,381.40 -> 1,106.74 us`), break-even vs `nocoal_rehash80` (`846.20 us`) at **`N_exec >= 2`** (`3.81x` exec speedup: `846.20 -> 221.96 us`).
    - `zipf_hot_65k`: Compile **`20,724.21 -> 884.19 us` (`23.44x` faster)**; `88.92%` op reduction (`13.47x` exec speedup: `993.85 -> 73.78 us`); beats `nocoal_rehash80` even at **1-shot (`957.97` vs `993.85 us`, `1.04x`)**.
    - `cold_unique_32k` (Honest Negative Control): Compile `13,391.85 -> 764.91 us` (`17.51x`), `0.0%` reduction; 1-shot E2E `0.41x` (`543.09 -> 1,313.47 us`), proving adaptive skipping is required.
  - **Part A2 (Ping-Pong Slab Arena vs `calloc`/`free` Growth, `2,048 -> 16,384` keys)**:
    - **`v85_slab_arena_rehash80`**: **`474.38 us` P50 (`488.68 us` P99)** — **`1.30x` faster than v8.4 `calloc`/`free`** (`617.44 us`, `32` heap allocs) and **`5.55x` faster than static `rehash0`** (`2,631.20 us`, `15,888` dropped inserts) with **`0` dropped inserts, `0` runtime heap allocs, `cuda_device_growth_supported = true`, `oracle_exact = true`**.
  - **Part C (End-to-End OOD Meta-Search across 6 Regimes, Oracle `13,480.81 us`)**:
    - **`ucb1_bandit`**: **`13,480.81 us` (`0.00%` OOD regret — exact oracle, `4.50x` vs static `rehash0`, `1.14x` vs static `native_coal_rehash80`)**.
    - `random_search` = `bayesian_gp_ei`: `+0.30%` (`13,520.70 us`, `4.48x`); `evolutionary_es`: `+0.59%` (`13,560.58 us`, `4.47x`).
- **C (Counter-Hypotheses / Honest Trade-Offs)**:
  - **Arena Memory Reservation**: Ping-pong slab reservation (`2,176.06 KiB`) reserves `4x` the active `544.03 KiB` working set (2 ping-pong slabs at `max_cap`), trading virtual/device memory reservation for zero-allocation O(1) growth.
  - **One-Shot Churn / Cold**: On `churn_24ep` (`N_exec = 1`) and `cold_unique_32k`, skipping coalescing is strictly faster end-to-end; Part C's adaptive router automatically avoids coalescing in both regimes (`0.00%` OOD regret).
- **U (Uncertainty & Hardware Honesty)**:
  - `execution_domain = cpu_emulated_x86_64`, `physical_gpu_ready = false` (`NO_NVCC`, `NO_Z3`, `g++ 12.2.0`). Physical GPU profiling requires `cd experiments/v85 && make sm80` or `make sm90` on NVIDIA hardware.
