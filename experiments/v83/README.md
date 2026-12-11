# GPU-Native OS v8.3 (`GNO-V83-PAIR-SOA-HYBRID-MEGAKERNEL`)

## Research Question & First-Principles Motivation
In v8.2 (`GNO-V82-SWISSTABLE-SOA-PREFETCH-OS`), splitting the 24 B/slot AoS table into 17 B/slot Split-SoA (`ctrl[] + keys[] + vals[]`) + prefetching delivered `1.79x` speedup on `65k` unique keys and `-29.2%` KV RAM, but exposed two bottlenecks:
1. **3-Stream Cache-Line Overhead in Split-SoA**: Every lookup/update touched three independent memory streams (`ctrl`, `keys`, `vals`), doubling data-array cache misses on hits/writes and adding a 3rd prefetch stream.
2. **Meta-Search Fragility**: Omitting `PF4` from the 4-action policy space and using single-run training latency allowed cloud vCPU jitter spikes to degrade `BO-GP-EI`/`ES` (`+16.34%` OOD regret) and `UCB1-Bandit` (`+61.20%`).

## v8.3 Innovations
1. **Pair-SoA SwissTable-16 (`GNO_V83_LAYOUT_SWISS16_PAIR`, 17 B/slot)**: Keeps 16-byte SIMD/warp control groups (`ctrl[cap + 16]`, 7-bit H2 tags) separate while packing `{key, val}` into `alignas(16) GnoV83KvPair[cap]` (16 B/slot), cutting active memory/prefetch streams from 3 to 2 (and enabling 128-bit coalesced `LDG.E.128`/`STG.E.128` transactions on SM80/SM90 GPUs) while preserving `-29.2%` KV RAM vs AoS.
2. **Unified Dual-Target Hybrid Megakernel (`gno_v83_hybrid_megakernel.cuh`)**: Single compile-time templated header (`template <uint32_t LAYOUT, uint32_t PF_DIST>`) supporting `AOS` (L1/L2-resident), `SWISS16_SPLIT` (v8.2 ablation baseline), and `SWISS16_PAIR` (L2/L3/DRAM) with Backward Rollback-Liveness Static Undo-Log Elision.
3. **Noise-Robust Memory-Hierarchy Meta-Search**: 3-repeat multi-process median objective + complete 5-action space (`aos_S2_PF0`, `pair_S2_PF0`, `pair_S2_PF4`, `pair_S2_PF8`, `pair_S4_PF8`) across `RS`, `ES`, `BO-GP-EI`, and `UCB1-Bandit` on disjoint Train (`1k`, `8k`, `65k`) vs OOD Holdout (`2k`, `16k`, `32k`, `131k`).

## Experimental Charter (H / T / D / C / U)
- **H (Hypothesis)**: Packing `{key, val}` into 16-byte aligned `Pair-SoA` reduces L3/DRAM cache-line misses and beats both 24B AoS and v8.2 3-stream Split-SoA on large unique-key workloads (`131k`), while unified `AoS`/`Pair-SoA` hybrid routing with 3-repeat median measurements brings all 4 meta-search algorithms below `+6%` OOD regret with `0` bit-exactness mismatches.
- **T (Test & Verification)**: `PYTHONPATH=. python3 -m experiments.v83.experiment` + `PYTHONPATH=. python3 -m unittest tests/test_v83.py -v`. Independent Pure-Python oracle (`eval_v76_flat_vm_oracle`), 45 adversarial 18-op TX/crash-recovery holdouts (`S in {1, 2, 4}`), ASan/UBSan (`-Wall -Wextra -Werror`).
- **D (Measured Results & Decision — PASS)**:
  - **Verification**: `0 / 92` oracle mismatches (`0 / 45` TX/crash holdouts), **ASan/UBSan PASS**.
  - **Part A1 (`medium_464k_dag`, L1/L2-resident)**: `aos_S2_PF0` achieved a new record **`41.57 us` P50 (`37.45 us` min) = `11,182.01 Mops/s` (`11.18 Gops/s`)**, confirming AoS dominance when L1/L2-resident (`split_S2_PF0 = 45.56 us`, `pair_S2_PF0 = 47.93 us`).
  - **Part A2 (`heavy_unique_os_65k`, L2/L3-bound)**: `pair_S2_PF2` achieved **`754.47 us` P50 (`119.44 Mops/s`, `1.93x` vs `aos_S2_PF0` `1,454.01 us`)** with `-29.2%` KV RAM (`4,352.03 KiB`). Controlled ablation proved prefetching on AoS (`aos_S2_PF4 = 3,358.77 us`) degrades performance.
  - **Part A3 (`heavy_unique_os_131k`, L3/DRAM-bound)**: **`pair_S4_PF8`** achieved **`1,704.15 us` P50 (`1,744.17 us` P99, `96.14 Mops/s`)** — **`1.78x` faster P50 / `1.80x` faster P99 than `aos_S2_PF0`** (`3,036.35 / 3,147.11 us`), **`1.34x` faster P50 / `1.40x` faster P99 than v8.2 `split_S2_PF4`** (`2,276.80 / 2,435.85 us`), and **`-29.2%` KV RAM** (`12,288 -> 8,704 KiB`).
  - **Part C (OOD Meta-Search, Oracle `2,154.20 us`)**: All 4 algorithms converged to `+4.37%`–`+5.34%` OOD regret (`ES = +4.37% [1.71x vs static AoS]`, `RS = +4.67%`, `BO-GP-EI = +4.92%`, `UCB1-Bandit = +5.34%`), eliminating v8.2's `+16.34%`–`+61.20%` instability.
- **C (Counter-Hypotheses / Negative Findings)**:
  - On L1/L2-resident workloads (`medium_464k_dag`), `Pair-SoA` (`47.93 us`) is slower than both `AoS` (`41.57 us`) and `Split-SoA` (`45.56 us`) due to 16-byte struct stride + metadata lookup overhead.
  - At `65k` unique keys without prefetch (`PF0`), cloud vCPU noise still caused high variance in `split_S2_PF0` (`3,140 us`) and `pair_S2_PF0` (`2,446 us`), whereas `PF2`/`PF4`/`PF8` stabilized P99 to `822–853 us`.
- **U (Uncertainty & Hardware Honesty)**:
  - `execution_domain = cpu_emulated_x86_64`, `physical_gpu_ready = false` (`NO_NVCC`, `NO_Z3`, 2-vCPU cloud container, `g++ 12.2.0`). Physical GPU `LDG.E.128` / `__ballot_sync` latency and power efficiency require `cd experiments/v83 && make sm80` or `make sm90` on NVIDIA silicon.
