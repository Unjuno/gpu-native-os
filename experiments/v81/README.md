# v8.1 — GNO-V81-MULTISM-SPATIAL-MEGAKERNEL

Multi-SM / Multi-Shard spatial persistent megakernel (`SM80`/`SM90` CUDA `<<<n_shards, 64>>>` + `C++17` host-verifiable lockstep worker pool) with **Backward Rollback-Liveness Static Undo-Log Elision**, `alignas(64)` cache-line shard isolation, `O(S)` commutative XOR `kv_hash` reduction, and 4-way Spatial Meta-Search (`RS` vs `ES` vs `BO-GP-EI` vs `UCB1-Bandit`).

## Hardware Honesty Notice
- **`execution_domain`**: `cpu_emulated_x86_64` (`Intel(R) Xeon(R) 6985P-C`, `2` vCPUs, `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`)
- **`physical_gpu_ready`**: `false` (no `nvcc` or physical GPU silicon in this container)
- All measured latencies are C++17 dual-target host lockstep executions and MUST NOT be extrapolated to physical GPU silicon. Physical GPU profiling requires `cd experiments/v81 && make sm80` or `make sm90` on NVIDIA hardware.

## H / T / D / C / U Scientific Record

- **H (Hypotheses)**
  1. **H1 (Static Undo-Log Elision)**: Backward rollback-liveness analysis across the compiled DAG safely elides `100%` of dead undo-log writes and undo-buffer allocations (`mem_undo_kib = 0.0`) on rollback-free epochs, improving heavy-OS latency by `>= 10%` while preserving `0/N` bit-exactness across all primary and adversarial TX/crash holdouts.
  2. **H2 (Multi-SM Spatial Sharding & 2-vCPU Host Threading)**: S-way key-space spatial sharding (`shard = splitmix64(key) & (S - 1)`) eliminates locks and improves L1/L2 cache locality (`S2_W1_elide`), while `W = 2` host-threaded execution on 2 vCPUs will outperform `W = 1` on heavy 65K-key OS workloads.
  3. **H3 (Adaptive Spin-Backoff Diagnosis)**: Bare busy-spin waiting in a 2-vCPU container causes 10–12 ms Linux CFS preemption stalls; replacing it with `__builtin_ia32_pause()` + `std::this_thread::yield()` backoff eliminates the preemption cliff.

- **T (Test Protocol)**
  - **Part A1 (`medium_464k_dag`)**: `464,836` flat ops (`32,768 -> 6,563` compiled OS ops + `432,064` affine ops collapsed to 2 super-matrices), 21 warm trials + cold shot across `S in {1, 2, 4, 8}`, `W in {1, 2}`, `undo_elision in {False, True}`.
  - **Part A2 (`heavy_unique_os_65k`)**: `65,536` surviving unique-key OS ops + super-matrix bridge, 11 warm trials across `S in {1, 2, 4, 8}`, `W in {1, 2}`.
  - **Part B (Adversarial TX/Crash Holdouts)**: `20` randomized 18-op transactional + crash-recovery streams x `S in {1, 2, 4}` = `60` megakernel checks (including ASan/UBSan `-Wall -Wextra -Werror`) against independent Pure-Python oracle `eval_v76_flat_vm_oracle`.
  - **Part C (4-Way Spatial Meta-Search)**: Disjoint Train (`1k`, `8k`, `65k` unique OS ops) vs OOD Holdout (`2k`, `16k`, `32k` unique OS ops), comparing `RS`, `ES`, `BO-GP-EI`, and `UCB1-Bandit` under identical budget `B = 24` (5 seeds).

- **D (Measured Data)**

### Part A1 — `medium_464k_dag` (`464,836` ops, `cpu_emulated_x86_64`)

| Config | Warm P50 (us) | Warm P99 (us) | Throughput (Mops/s) | Undo Mem (KiB) |
| :--- | :--- | :--- | :--- | :--- |
| `S1_W1_no_elide` | `51.94` | `75.21` | `8,949.14` | `46.99` |
| `S1_W1_elide` | `51.22` | `66.98` | `9,074.75` | `0.00` |
| **`S2_W1_elide`** | **`43.03`** (`40.22` min) | **`52.97`** | **`10,801.35`** | **`0.00`** |
| `S2_W2_elide` | `85.71` | `179.72` | `5,423.61` | `0.00` |
| `S4_W2_elide` | `82.55` | `93.40` | `5,631.24` | `0.00` |
| `S8_W2_elide` | `79.03` | `122.44` | `5,881.99` | `0.00` |

### Part A2 — `heavy_unique_os_65k` (`65,536` unique keys, `cpu_emulated_x86_64`)

| Config | Warm P50 (us) | Warm P99 (us) | Undo Mem (KiB) | Total Mem (KiB) |
| :--- | :--- | :--- | :--- | :--- |
| `S1_W1_no_elide` | `1,792.69` | `2,259.28` | `963.38` | `9,415.56` |
| **`S1_W1_elide`** | **`1,555.70`** | **`1,596.10`** | **`0.00`** | **`8,452.19`** |
| `S2_W2_elide` | `9,780.32` | `18,631.96` | `0.00` | `8,452.20` |
| `S4_W2_elide` | `10,232.67` | `17,943.63` | `0.00` | `8,452.23` |
| `S8_W2_elide` | `5,799.52` | `7,789.98` | `0.00` | `8,452.30` |

### Part C — 4-Way Spatial Meta-Search (Disjoint OOD Holdout, Oracle = `799.37 us`)

| Algorithm (`B = 24`) | Holdout Mean P50 | Holdout Mean P99 | OOD Regret |
| :--- | :--- | :--- | :--- |
| `random_search` (RS) | **`808.25 us`** | **`1,003.24 us`** | **`+1.11%`** |
| `bayesian_gp_ei` (BO-GP-EI) | `826.96 us` | `1,334.14 us` | `+3.45%` |
| `evolutionary_es` (ES) | `835.06 us` | `1,310.22 us` | `+4.46%` |
| `ucb1_bandit` (UCB1) | `843.76 us` | `1,100.14 us` | `+5.55%` |

- **Verification**: `0 / 92` total oracle mismatches (`0 / 60` adversarial TX/crash holdouts across `S in {1, 2, 4}`), **ASan/UBSan PASS**.

- **C (Conclusions — Including Negative Findings)**
  - **H1 (PASS)**: Static Undo-Log Elision eliminated `100%` of undo memory (`46.99 -> 0.00 KiB` on medium, `963.38 -> 0.00 KiB` on heavy) and improved `heavy_unique_os_65k` P50 by **`1.15x`** (`1,792.69 -> 1,555.70 us`) and P99 by **`1.42x`** (`2,259.28 -> 1,596.10 us`) with `0/92` mismatches.
  - **H2 (MIXED / HONEST NEGATIVE ON 2-vCPU THREADING)**: Cache-partitioned single-worker sharding (`S2_W1_elide`) hit a new record **`43.03 us` P50 (`40.22 us` min) = `10,801.35 Mops/s`** (`1.52x` faster than v7.8's `65.48 us`). However, **`W = 2` host threading on this 2-vCPU container was FALSIFIED as a speedup**: vCPU descheduling/contention caused `W = 2` to lose to `W = 1` on both medium (`85.71 vs 43.03 us`) and heavy (`5,799–10,232 vs 1,555.70 us`) workloads.
  - **H3 (PASS)**: Replacing bare busy-spin with `__builtin_ia32_pause()` + `std::this_thread::yield()` cut the `ood_2k_os` `S2_W2_elide` preemption stall from **`11,031.31 us` -> `28.47 us` (`387.5x`)** and OOD meta-search regret from `+805.98%` -> **`+1.11%`–`+5.55%`**.

- **U (Uncertainties & Next Steps)**
  - Physical SM80/SM90 multi-SM scaling (`<<<n_shards, 64>>>`), grid-barrier latency, and GPU power remain **unmeasured** until run on physical NVIDIA silicon (`make sm80` / `make sm90`).
  - `gno_v81_generated_bench.cu` is reproducibly generated by `make host_verify` and excluded from git history.

## Reproducibility & Artifact SHA-256

| Artifact | SHA-256 (12-char prefix) |
| :--- | :--- |
| `experiments/v81/gno_v81_multism_megakernel.cuh` | `6945790e95ac` |
| `experiments/v81/spatial_codegen.py` | `c8f6ce34e087` |
| `experiments/v81/experiment.py` | `aa90013b69fd` |
| `experiments/v81/Makefile` | `405b6d3d1ef7` |
| `experiments/v81/summary-v81.json` | `373c16b232ea` |
| `tests/test_v81.py` | `1e6b1fb1fdf3` |
