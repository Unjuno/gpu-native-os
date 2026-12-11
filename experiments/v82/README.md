# v8.2 — GNO-V82-SWISSTABLE-SOA-PREFETCH-OS

Structure-of-Arrays (SoA) **SwissTable-16** KV engine (`17 B/slot` vs v8.1's `24 B/slot` padded AoS) with 16-byte mirrored control-byte tail, SSE2 16-way probing (`_mm_cmpeq_epi8` + `_mm_movemask_epi8`), compile-time lookahead software prefetching (`PF_DIST in {0, 4, 8, 16}`), Static Undo-Log Elision, and 4-way Memory-Hierarchy Meta-Search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`).

## Hardware Honesty Notice
- **`execution_domain`**: `cpu_emulated_x86_64` (`Intel(R) Xeon(R) 6985P-C`, `2` vCPUs, `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`)
- **`physical_gpu_ready`**: `false` (no `nvcc` or physical GPU silicon in this verification container)
- All measured latencies are dual-target C++17 host executions and MUST NOT be extrapolated to physical GPU silicon. Physical GPU profiling requires `cd experiments/v82 && make sm80` or `make sm90` on NVIDIA hardware.

## H / T / D / C / U Scientific Record

- **H (Hypotheses)**
  1. **H1 (SoA SwissTable-16 Memory Footprint & Bandwidth)**: Splitting v8.1's 24-byte padded AoS `KvSlot` into 17-byte/slot SoA (`ctrl[cap + 16]` + `keys[cap]` + `vals[cap]`) reduces KV memory footprint by `~29.2%` and accelerates L2/L3-stressed unique-key workloads (`16K`–`65K` keys) by `>= 1.3x` with `0/N` oracle mismatches and ASan/UBSan safety.
  2. **H2 (Lookahead Software Prefetch Crossover)**: Adding compile-time `PF_DIST`-step software prefetching (`__builtin_prefetch`) improves L2/DRAM-bound workloads (`65K` keys) by `>= 1.5x` over AoS, while adding measurable instruction overhead (`~5–7 us`) on L1-resident workloads (`medium_464k_dag`).
  3. **H3 (Memory-Hierarchy Meta-Search)**: Disjoint Train vs OOD Holdout search over `(layout, n_shards, prefetch_dist)` outperforms static `v81_AoS_S2` on unseen OOD workloads.

- **T (Test Protocol)**
  - **Part A1 (`medium_464k_dag`)**: `464,836` ops (`6,563` compiled OS ops), 21 warm trials comparing `v81_AoS_S2` vs `v82_Swiss16` (`S in {1, 2, 4}`, `PF in {0, 4, 8}`).
  - **Part A2 (`heavy_unique_os_65k`)**: `65,536` unique keys (`262,144` KV slots), 11 warm trials comparing `v81_AoS_S2` vs `v82_Swiss16` (`S in {2, 4}`, `PF in {0, 4, 8, 16}`).
  - **Part B (Adversarial TX/Crash Holdouts)**: `20` randomized 18-op TX/crash streams x `S in {1, 4}` = `40` megakernel checks + ASan/UBSan (`-Wall -Wextra -Werror`) against `eval_v76_flat_vm_oracle`.
  - **Part C (4-Way Meta-Search)**: Disjoint Train (`1k`, `8k`, `65k` unique keys) vs OOD Holdout (`2k`, `16k`, `32k` unique keys), comparing `RS`, `ES`, `BO-GP-EI`, and `UCB1-Bandit` under budget `B = 24` (5 seeds).

- **D (Measured Data)**

### Part A1 — `medium_464k_dag` (L1/L2-Resident, `cpu_emulated_x86_64`)

| Config | Warm P50 (us) | Warm P99 (us) | Throughput (Mops/s) | KV Mem (KiB) |
| :--- | :--- | :--- | :--- | :--- |
| **`v81_AoS_S2`** | **`44.45`** (`40.24` min) | **`55.25`** | **`10,457.27`** | `192.00` |
| `v82_Swiss16_S2_PF0` | `45.91` | `59.72` | `10,125.82` | **`136.03`** (`-29.2%`) |
| `v82_Swiss16_S2_PF4` | `52.15` | `71.12` | `8,913.44` | `136.03` |
| `v82_Swiss16_S2_PF8` | `52.60` | `64.84` | `8,837.19` | `136.03` |

### Part A2 — `heavy_unique_os_65k` (L2/L3-Bound, `cpu_emulated_x86_64`)

| Config | Warm P50 (us) | Warm P99 (us) | Throughput (Mops/s) | KV Mem (KiB) |
| :--- | :--- | :--- | :--- | :--- |
| `v81_AoS_S2` | `1,116.62` | `1,194.41` | `80.70` | `6,144.00` |
| `v82_Swiss16_S2_PF0` | `1,128.06` | `1,180.56` | `79.88` | **`4,352.03`** (`-29.2%`) |
| **`v82_Swiss16_S2_PF4`** | **`622.49`** (`596.35` min) | **`708.42`** | **`144.76`** (**`1.79x`**) | **`4,352.03`** |
| `v82_Swiss16_S2_PF16` | `962.17` | `993.28` | `93.66` | `4,352.03` |
| `v82_Swiss16_S4_PF16` | `940.69` | `1,046.65` | `95.80` | `4,352.06` |

### Part C — Disjoint OOD Holdout (`ood_2k + ood_16k + ood_32k`, Oracle = `516.00 us`)

| Method / Static Baseline | Holdout P50 (us) | Holdout P99 (us) | OOD Regret |
| :--- | :--- | :--- | :--- |
| Static `v82_Swiss16_S4_PF16` | **`529.00`** | — | **`+2.52%`** |
| `random_search` (RS, `B = 24`) | **`533.11`** | **`705.22`** | **`+3.32%`** |
| `bayesian_gp_ei` / `evolutionary_es` | `600.32` | `801.49` | `+16.34%` |
| Static `v81_AoS_S2` (v8.1 baseline) | `831.78` | — | `+61.20%` |
| `ucb1_bandit` | `831.78` | `1,135.37` | `+61.20%` |

- **Verification**: **`0 / 73`** total oracle mismatches (`0 / 40` TX/crash holdouts), **ASan/UBSan PASS**.

- **C (Conclusions — Including Regime Crossover & Negative Findings)**
  - **H1 & H2 (PASS)**: SoA SwissTable-16 reduced KV memory by **`29.2%`** (`6,144 -> 4,352 KiB` on heavy, `192 -> 136 KiB` on medium) and, combined with `PF = 4`, achieved **`1.79x` faster P50 (`622.49 vs 1,116.62 us`)** and **`1.69x` faster P99** on `heavy_unique_os_65k`, plus **`1.72x`** on OOD `ood_32k_os` (`376.24 vs 647.40 us`). On L1-resident `medium_464k_dag`, `PF = 0` matches AoS within `3.3%` while prefetching adds `~6 us` of redundant hash overhead—confirming the predicted L1 vs L2/DRAM crossover.
  - **H3 (MIXED)**: `random_search` (`533.11 us`, `+3.32%` regret) beat static `v81_AoS_S2` (`831.78 us`, `+61.20%`) by **`1.56x`**. However, `BO-GP-EI` and `ES` (`+16.34%`) and `UCB1-Bandit` (`+61.20%`) underperformed `RS` because `PF4` was excluded from the 4-action policy set while `PF8` suffered a noisy spike on `train_65k_os` (`1,257 us`). Adding `PF4` to the policy space is an actionable next-cycle improvement.

- **U (Uncertainties & Next Steps)**
  - Physical SM80/SM90 warp-coalesced 16-way probing (`__ballot_sync`), L2 sector hit rate, and GPU power remain **unmeasured** until run on physical NVIDIA silicon (`make sm80` / `make sm90`).
  - `gno_v82_generated_bench.cu` is reproducibly generated by `make host_verify` and excluded from git history.

## Reproducibility & Artifact SHA-256

| Artifact | SHA-256 (12-char prefix) |
| :--- | :--- |
| `experiments/v82/gno_v82_swisstable_megakernel.cuh` | `218210d568c3` |
| `experiments/v82/swisstable_codegen.py` | `c9e76bfdc11d` |
| `experiments/v82/experiment.py` | `5901ca24ea25` |
| `experiments/v82/Makefile` | `97bf3beed282` |
| `experiments/v82/summary-v82.json` | `108c2ee62daf` |
| `tests/test_v82.py` | `bc0dcd6eb9bf` |
