# GPU-Native OS v9.9 — Constrained-Safety Speculative Prefix-Commit & Half-Life L0C Utility Decay (`GNO-OS-V99-CONSTRAINED-SAFETY-PREFIX-COMMIT`)

## Hardware Grounding & Honesty Notice
- **`physical_gpu_ready = false`**: All executable benchmarks, unit tests, and verification suites in this directory were run on an `x86_64` CPU-only container (`gcc 12.2.0`, AVX-512F/DQ enabled: `has_avx512 = true`, L0C cache footprint `621.75 KB` / `636,672 bytes`).
- `gno_v99_constrained_prefix_commit.cu` is an **uncompiled SM80+ CUDA architectural blueprint** (no `nvcc` or physical GPU is available in this environment).
- Timing uses `clock_gettime(CLOCK_THREAD_CPUTIME_ID)` in `v99_kernel.c` so measurements reflect deterministic thread CPU execution time rather than container CFS wall-clock preemption jitter.

## Architectural Contributions (v9.8 -> v9.9)
v9.9 directly addresses three limitations observed in v9.8 (`PR #182`):
1. **Speculative Prefix-Commit on Late Chain Aborts (`enable_prefix_commit`)**: When a speculative chain of length $L > 1$ faults at op index $k > 0$ (e.g., late page fault or version bump), v9.9 commits the valid prefix $[0, k)$ atomically and only replays the tail $[k, L)$, instead of rolling back and replaying all $L$ ops.
2. **Periodic Half-Life L0C Utility Decay (`utility_decay_interval`)**: Every `utility_decay_interval` waves, L0C entry utility counters undergo a bounded bit-shift half-life decay (`utility >>= 1`, floor `1`), preventing permanently pinned high-utility entries from blocking phase-shifted working sets.
3. **Safety-Invariant-Constrained Evolutionary CVaR-Minimax Search (`evo_constrained_cvar_minimax`)**: Locks the three structural safety invariants (`enable_weighted_admission = 1`, `enable_utility_eviction = 1`, `enable_ghost_filter = 1`) during train-only evolutionary search to eliminate the v9.8 OOD streaming regression where unconstrained search disabled the ghost filter (`enable_ghost_filter = 0`).

## Verification Matrix
- **4-Tier Strict C11 Compilation (`-Wall -Wextra -Werror -std=c11`)**:
  - Native AVX-512 (`-O3 -march=native`): **PASS** (`has_avx512 = 1`, `cache_bytes = 636,672`)
  - AVX2 fallback (`-O3 -mavx2 -mno-avx512f`): **PASS**
  - Portable Scalar fallback (`-O3 -mno-avx2 -mno-avx512f`): **PASS**
  - ASan + UBSan (`-O1 -g -fsanitize=address,undefined`): **PASS** (0 leaks, 0 UB)
- **ABI Static Assertions**: `sizeof(gno_v99_policy_t) == 48`, `sizeof(gno_v99_op_t) == 24`, `sizeof(gno_v99_stats_t) == 200`.
- **Unit Tests**: `11/11 PASS` (`python3 -m unittest -v experiments/v99_constrained_prefix_commit/tests/test_v99_constrained_prefix_commit.py`).
- **Exact Bit-for-Bit Oracle Parity**: `36/36` exact matches (`0` mismatches across all 6 modes $\times$ 6 workloads against the independent Pure-Python strict-serial $\mathbb{Z}/2^{64}\mathbb{Z}$ oracle).
- **SymPy Symbolic Verification (`sympy_symbolic_verified`)**: `3/3` properties proved (`prefix_commit_associative_equivalence_verified`, `utility_half_life_decay_boundedness_verified`, `safety_invariant_constraint_preservation_verified`).
- **C-Source Mutation Testing**: `5/5` mutants killed (`MUTANT_CORRUPT_PREFIX_COMMIT`, `MUTANT_CORRUPT_UTILITY_DECAY`, `MUTANT_CORRUPT_WEIGHTED_ADMISSION`, `MUTANT_CORRUPT_UTILITY_EVICTION`, `MUTANT_CORRUPT_ROLLBACK`).

## Benchmark Results (`seed=99202612`, `samples=15`, `search_budget=16`)
- `measurements_summary-v99.csv` SHA-256 prefix: `918da147c928`
- `search_compare-v99.csv` SHA-256 prefix: `4694c4041a94`

### Ablation Summary (M2 v9.8 Unified vs M4 v9.9 Unified vs M5 Constrained Evolved v9.9)
| Workload | Split | M1 v9.6 (`us`) | M2 v9.8 (`us`) | M4 v9.9 (`us`) | M5 Evolved (`us`) | Replay Reduction (M2 -> M4) | Prefix Saved / Decays |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `train_late_fault_prefix_chains` | train | 1925.930 | 1561.024 | 1561.846 (`1.233x` vs v9.6) | 1577.033 (`1.221x` vs v9.6) | `20 -> 7` (**-65.0%**) | `prefix_ops_saved=13`, `decays=2` |
| `train_phase_shift_utility_decay` | train | 105.460 | 111.209 | 115.348 (`0.914x` vs v9.6) | 125.200 (`0.842x` vs v9.6) | `0 -> 0` | `decays=1` |
| `train_crosswarp_homog_chains` | train | 46.845 | 48.490 | **43.224** (`1.084x` vs v9.6, `1.122x` vs v9.8) | 56.986 (`0.822x` vs v9.6) | `0 -> 0` | `l0c_hit_rate=0.750`, `decays=1` |
| `holdout_unseen_late_fault_version_bumps` | test | 120.612 | 117.775 | 125.926 (`0.958x` vs v9.6) | 136.734 (`0.882x` vs v9.6) | `12 -> 5` (**-58.3%**) | `prefix_ops_saved=7`, `decays=1` |
| `holdout_phase_shift_storm_recovery` | test | 190.862 | 190.014 | 200.120 (`0.954x` vs v9.6) | 217.265 (`0.878x` vs v9.6) | `16 -> 14` (**-12.5%**) | `prefix_ops_saved=2` |
| `holdout_unique_chain_streaming` | test | 773.448 | 787.485 | 777.904 (`0.994x` vs v9.6, `1.012x` vs v9.8) | **707.050** (`1.094x` vs v9.6, `1.114x` vs v9.8) | `0 -> 0` | `l0c_inserts=0`, `ghost_filtered=32/64` |

### Search Comparison (`search_compare-v99.csv`, `budget=16`)
| Optimizer | Safety Locked | Selected Config | Train Mean vs v9.6 | Train Worst vs v9.6 | Test Mean vs v9.6 | Test Worst vs v9.6 | Streaming L0C Inserts |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| `random_search` | 0 | `[2, 12, 4, 24, 4, 1, 0, 0, 1, 0, 1, 0]` | 1.2752 | 0.9881 | 1.0141 | 0.7425 | **64** (thrashing) |
| `evo_cvar_minimax_unconstrained` | 0 | `[4, 12, 3, 16, 3, 1, 1, 0, 1, 1, 1, 8]` | 1.0838 | 1.0236 | 0.5453 | 0.0517 | 0 |
| `evo_constrained_cvar_minimax` | **1** | `[2, 12, 4, 12, 2, 1, 1, 1, 1, 1, 1, 8]` | 0.9757 | 0.7512 | 0.7039 | 0.3238 | **0** (invariant held) |

## Honest Findings, Trade-Offs & Counter-Hypotheses
1. **Prefix-Commit Replay Reduction vs. L0C Truncated-Key Miss Overhead**: Speculative prefix-commit achieves exact bit-for-bit parity while cutting rollback replays by **65.0%** (`20 -> 7`, saving 13 ops) on `train_late_fault_prefix_chains` and **58.3%** (`12 -> 5`, saving 7 ops) on `holdout_unseen_late_fault_version_bumps`. However, committing a truncated prefix sub-chain (length $k < L$) probes L0C with a new sub-chain signature, increasing `l0c_misses` (`2 -> 7` on train, `6 -> 9` on holdout) and offsetting CPU latency gains (`0.999x` and `0.935x` vs M2). **Next design direction (v10.0)**: bypass L0C insertion/probe on one-off truncated prefix-commit tails (execute directly via fused register pass without polluting L0C/ghost tables).
2. **Constrained Search Safety Guarantee vs. Train/Test Variance**: Locking the 3 safety invariants guarantees `streaming_l0c_inserts = 0` and yields the fastest OOD streaming runtime (`M5 = 707.050 us`, `1.114x` vs v9.8), avoiding the `random_search` cache-thrashing failure (`64` inserts) and the unconstrained optimizer's `enable_utility_eviction = 0` drop (`test_worst_vs_v96 = 0.0517`). However, reducing `max_chain_len` to `2` in the evolved policy hurts cross-warp 4-op homogeneity (`M5 = 56.986 us` vs `M4 = 43.224 us`).
3. **Half-Life Decay Granularity**: Periodic utility decay triggers cleanly (`l0c_utility_decays = 1..8`) with zero state mismatches, but 110–128 op microbenchmarks are too short for stale-entry eviction to produce a large L0C hit-rate delta. Longer multi-phase workloads (512+ ops) are needed to quantify steady-state phase-shift recovery.

## Reproduction
```bash
python3 -m unittest -v experiments/v99_constrained_prefix_commit/tests/test_v99_constrained_prefix_commit.py
python3 -m experiments.v99_constrained_prefix_commit.cli \
  --seed 99202612 --samples 15 --search-budget 16 \
  --out-dir experiments/v99_constrained_prefix_commit
```
