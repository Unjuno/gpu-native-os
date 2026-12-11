# GPU-Native OS v8.4 (`GNO-V84-ADAPTIVE-TOMBSTONE-COALESCING-OS`)

## Research Question & First-Principles Motivation
v8.1–v8.3 fixed-capacity Pair-SoA/AoS tables exposed two structural limits under persistent OS operation:
1. **Tombstone Saturation & Fixed-Capacity Data Loss**: Under sustained ephemeral create/delete churn (`PUT`/`DEL`), tombstones fill remaining `EMPTY` slots so probe length degrades from `O(1)` to `O(cap)` full-table scans; if live keys exceed initial capacity, fixed tables silently drop inserts.
2. **Dead `SNAPSHOT` Barriers Blocking Cross-Epoch Coalescing**: Backward rollback-liveness elided undo logs (`v8.1`), but still emitted `SNAPSHOT` DAG barriers even when no `CRASH_RECOVER` was reachable, blocking cross-epoch algebraic coalescing of ephemeral keys.

## v8.4 Innovations
1. **Adaptive Tombstone-Scrubbing & Dynamic 2x-Growth Pair-SoA SwissTable-16 (`gno_v84_adaptive_megakernel.cuh`)**: Tracks per-shard `live_count`, `tomb_count`, and exact probe telemetry (`avg_probes`, `max_probe_steps`). Whenever `!in_tx && undo_len == 0` and `(live + tomb) >= cap * REHASH_OCC_PCT / 100`, either doubles capacity (`live >= 60%`) or scrubs tombstones in-place via O(1) scratch-buffer swap (`tomb_count -> 0`), preserving commutative XOR `kv_hash` bit-for-bit.
2. **Sound Backward-Liveness Dead-`SNAPSHOT` Elision + Exact 4-State Algebraic Coalescer (`adaptive_codegen.py`)**: Elides `SNAPSHOT` barriers provably unreachable by `CRASH_RECOVER` (when `not in_tx`), unlocking cross-epoch fusion and `mod 2^64` exact `PUT`/`ADD`/`DEL` reduction with `CAS` per-key barriers.
3. **Adaptive Policy Meta-Search**: Compares `RS`, `ES`, `BO-GP-EI`, and `UCB1-Bandit` (`B = 24`, 5 seeds, 3-repeat median) across disjoint Train vs OOD Holdout (`churn`, `zipf`, `cold`) using `O(N)` static features `(dup_ratio, del_ratio)`.

## Experimental Charter (H / T / D / C / U)
- **H (Hypothesis)**: Adaptive occupancy-triggered tombstone scrubbing + 2x dynamic growth eliminates probe explosion (`> 5x` speedup) and silent insert drops (`0` drops), while dead-`SNAPSHOT` elision + cross-epoch coalescing yields `> 10x` execution speedup on multi-epoch churn with `0` oracle mismatches.
- **T (Test & Verification)**: `PYTHONPATH=. python3 -m experiments.v84.experiment` + `PYTHONPATH=. python3 -m unittest tests/test_v84.py -v`. Independent Pure-Python oracle (`eval_v76_flat_vm_oracle`), 40 adversarial 18-op TX/crash holdouts (`S in {1, 4}`), ASan/UBSan (`-Wall -Wextra -Werror`) on both TX rollback and dynamic 2x growth.
- **D (Measured Results & Decision — PASS)**:
  - **Verification**: `0 / 75` oracle mismatches (`0 / 40` TX/crash holdouts), **ASan/UBSan PASS**, `tests/test_v84.py` PASS (`4.53s`).
  - **Part A1 (`part_a1_tombstone_churn`, 24 epochs, 83% load)**: `rehash0_nocoal` degraded to `3,189.68 us` P50 (`avg_probes = 22.422`, `max_probe_steps = 128`). `rehash75_nocoal` cut P50 to **`604.64 us` (`5.28x`)**, `avg_probes = 1.004` (`22.3x`), `max_probe_steps = 8`. Adding dead-`SNAPSHOT` elision (`25/25` elided) + cross-epoch coalescing (`rehash80_coal`, `56.85%` op reduction) cut P50 to **`187.63 us` (`17.00x` vs `rehash0`)** and P99 to **`207.63 us` (`15.60x`)**.
  - **Part A2 (`part_a2_dynamic_growth`, initial cap `2,048` -> `16,384` unique keys)**: `static_cap_2048_rehash0` failed oracle with `15,888` dropped inserts (`2,929.31 us`). `dynamic_grow_rehash80` achieved **`0` dropped inserts, `oracle_exact = true`**, `640.68 us` P50 (`4.57x` faster).
  - **Part C (OOD Meta-Search, Oracle `411.19 us`)**: `bayesian_gp_ei` achieved **`0.00%` OOD regret (`411.19 us`, `8.44x` vs static `rehash0` `3,470.83 us`)**; `RS` and `ES` tied at `+2.04%` (`419.56 us`); `UCB1-Bandit` reached `+10.18%` (`453.05 us`).
- **C (Counter-Hypotheses / Honest Neutral & Negative Findings)**:
  - **Python Compile Overhead**: `coalesce_pass_us` measured `9.09–18.78 ms` in Python; worthwhile for AOT/persistent execution, not one-shot JIT unless lowered to C++.
  - **Single-Span Control (`zipf_hot_65k`, `cold_unique_32k`)**: v7.3's existing intra-span coalescer already reduced `zipf_hot_65k` by `98.19%` (`65,536 -> 1,189` ops), so v8.4's extra pass provided no additional speedup on single-span workloads (`10.40 -> 10.04 us`) and `0.0%` reduction on `cold_unique_32k` (`318.59 -> 316.73 us`).
- **U (Uncertainty & Hardware Honesty)**:
  - `execution_domain = cpu_emulated_x86_64`, `physical_gpu_ready = false` (`NO_NVCC`, `NO_Z3`, `g++ 12.2.0`). On CUDA (`__CUDACC__`), in-place same-capacity tombstone scrubbing uses pre-allocated device scratch buffers, while 2x dynamic growth requires host/device pool reallocation (`cd experiments/v84 && make sm80` or `make sm90`).
