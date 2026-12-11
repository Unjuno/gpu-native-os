# v9.8: GNO-OS-V98-WEIGHTED-ADMISSION-SPECULATIVE-CHAIN

Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ sparse dyadic matrix execution engine solving the second-order **Cross-Warp Fusion $\times$ 2-Hit Ghost Admission** interaction identified in v9.7 (`PR #179`).

> **Hardware Grounding Notice**: `physical_gpu_ready = false`. All latency measurements and hardware counters below are measured on the C11 AVX-512F/DQ CPU-only host engine (`gcc 12.2.0`, `has_avx512 = 1`, `cache_bytes = 636,672` / `621.75 KB`). `gno_v98_weighted_admission_chain.cu` is an uncompiled SM80+ CUDA architectural blueprint.

## Architectural Mechanisms

1. **Warp-Weighted L0-Chain Admission (`enable_weighted_admission`)**:
   - In v9.7, fusing $k \in \{2,3,4\}$ warps onto a single L0-Chain probe cut L0C arrival frequency by up to $k\times$, causing an unweighted 2-hit ghost filter to delay admission of repeating multi-warp chains.
   - In v9.8, cross-warp fused chains ($m\_count \ge 2$) are admitted directly into L0C on their first fused miss (`l0c_weighted_admits++`), while single-warp misses ($m\_count = 1$) remain gated by the 64-entry 2-hit ghost tag ring (`l0c_ghost_filtered++`), preserving `l0c_inserts = 0` on 1-hit unique streaming workloads.
2. **Utility-Weighted 2-Way L0C Replacement (`enable_utility_eviction`)**:
   - Each L0C way tracks a saturating `utility_score` initialized and incremented by `clen * m_count`.
   - On replacement among two valid ways, the lower-utility slot is evicted (LRU tie-break), preventing cheap single-warp chains from evicting high-value multi-link cross-warp chains (`l0c_utility_evictions++`).
3. **Asymmetric Fast-Decay Hierarchical EWMA (`enable_fast_decay`)**:
   - Tracks consecutive fault-free waves (`healthy_streak`). Once `healthy_streak >= 2` with nonzero EWMA, decays both per-warp and global EWMA with `fast_shift = max(1, shift - 1)` (`fast_decay_triggers++`), accelerating post-storm recovery without weakening fault-storm escalation.
4. **Specialized 4-Warp Unrolled AVX-512 CSR Pass (`avx512_4warp_passes`)**:
   - Branch-free 4-warp unrolled loop in `exec_csr_single_pass_warps` using `_mm512_mullo_epi64` / `_mm512_add_epi64` under `__AVX512F__ && __AVX512DQ__` (with 4-warp unrolled scalar fallback).

## Verified Benchmark Results (`seed=98202612`, `samples=15`, `budget=16`)

Artifacts:
- `measurements_summary-v98.csv` (SHA-256 prefix: `1a78ff80ef47`)
- `search_compare-v98.csv` (SHA-256 prefix: `94ce5beca1fa`)

| Workload (Split, Ops) | M0 No-Chain | M1 v9.6 Baseline | M2 v9.7 Unified | M3 Weighted Admit | M4 Unified v98 | M5 Evolved v98 | M4 vs v9.7 / v9.6 | Key Counters (M4) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `train_crosswarp_homog_chains` (train, 128) | 134.112 us | 44.646 us | 64.073 us | 42.957 us | **43.426 us** | 43.230 us | **1.475x / 1.028x** | `l0c_hit_rate=0.750` (M2: 0.500), `wa=2`, `avx4w=8` |
| `train_mixed_utility_eviction` (train, 120) | 125.840 us | 115.546 us | 100.361 us | 120.080 us | **83.719 us** | 84.008 us | **1.199x / 1.380x** | `l0c_hit_rate=0.308` (M2: 0.154, M3: 0.000), `ue=7` |
| `train_storm_recovery_burst` (train, 128) | 95.020 us | 108.599 us | 107.258 us | 108.911 us | 105.889 us | **77.596 us** | **1.013x / 1.026x** | `fd=82`, `warp_thr=26` (M2: 62), `l0c_hit_rate=0.444` |
| `holdout_unseen_crosswarp_version_bumps` (test, 116) | 148.846 us | 74.399 us | 108.226 us | 76.586 us | **76.985 us** | 76.050 us | **1.406x / 0.966x** | `l0c_hit_rate=0.375` (M2: 0.000), `wa=4`, `avx4w=7` |
| `holdout_global_storm_to_recovery` (test, 128) | 149.313 us | 132.788 us | 155.362 us | 136.434 us | 143.868 us | **130.849 us** | **1.080x / 0.923x** | `fd=53`, `l0c_hit_rate=0.429` (M2: 0.000), `M5: 1.187x vs v9.7` |
| `holdout_unique_chain_streaming` (test, 128) | 2472.895 us | 720.519 us | 692.828 us | **682.749 us** | 684.868 us | 2705.437 us | **1.012x / 1.052x** | `l0c_inserts=0` (M1: 32), `l0c_ghost_filtered=32` |

### Policy Search Comparison (`search_compare-v98.csv`)

| Optimizer | Budget | Selected Config | Train Mean vs v9.6 | Train Worst vs v9.6 | Test Mean vs v9.6 | Test Worst vs v9.6 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| `random_search` | 16 | `[2, 24, 3, 32, 3, 0, 0, 0, 1, 0]` | 1.5356 | 1.4088 | 1.1645 | 0.9161 |
| `evo_1plus1_es` | 16 | `[2, 16, 3, 24, 4, 1, 1, 0, 1, 0]` | 1.4807 | 1.4545 | 1.0286 | 0.8338 |
| `evo_cvar_minimax` | 16 | `[4, 24, 3, 16, 3, 1, 1, 1, 1, 0]` | 1.4169 | 1.3547 | 0.7944 | 0.2838 |

## Key Findings & Honest Negative Observations

1. **Synergy Between Weighted Admission and Utility Eviction**: Enabling weighted admission alone (`M3_WEIGHTED_ADMIT`) without utility-weighted eviction degraded `train_mixed_utility_eviction` (`120.080 us`, `l0c_hits = 0`) due to distractor thrashing. Adding utility-weighted eviction (`M4_UNIFIED_V98`) resolved the thrashing (`l0c_utility_evictions = 7`, `l0c_hit_rate = 0.308`), yielding **83.719 us (1.380x vs v9.6, 1.199x vs v9.7)** and winning on **6/6** workloads over v9.7 (`1.012x` to `1.475x`).
2. **OOD Training-Distribution Blind Spot (`M5_EVOLVED_V98`)**: Because the 3 training workloads omit pure 1-hit streaming, all 3 train-only optimizers turned off `enable_ghost_filter` (`0`). On strictly OOD `holdout_unique_chain_streaming`, `M5_EVOLVED_V98` incurred 32 wasted L0C inserts (compounded by container CFS jitter: `2705.437 us`, `test_worst_vs_v96 = 0.2838`), demonstrating that invariant safety guards like ghost filtering should be structurally constrained or explicitly represented in the training set rather than left freely disableable during train-only search.

## Verification

- **Unit Tests**: `9/9` PASS (`4.730s`) via `python3 -m unittest experiments/v98_weighted_admission_chain/tests/test_v98_weighted_admission_chain.py -v`.
- **Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ Oracle Parity**: `36/36` exact hash and state matches (`0` mismatches) against independent Pure-Python strict-serial oracle.
- **Symbolic Verification**: `sympy_symbolic_verified` (`dyadic_chain_associativity_verified`, `weighted_admission_threshold_invariance_verified`, `asymmetric_fast_decay_monotonicity_verified`).
- **Mutation Testing**: `5/5` targeted C-source mutants killed (`MUTANT_CORRUPT_WEIGHTED_ADMISSION`, `MUTANT_CORRUPT_UTILITY_EVICTION`, `MUTANT_CORRUPT_FAST_DECAY`, `MUTANT_CORRUPT_4WARP_PASS`, `MUTANT_CORRUPT_ROLLBACK`).
- **4-Tier Strict C11 (`-Wall -Wextra -Werror -std=c11`)**: Native AVX-512 (`has_avx512 = 1`), AVX2, Portable Scalar, and ASan+UBSan (`0` leaks, `0` UB, `cache_bytes = 636,672`, parity hash `0x56ee2552d9ae2e23`) all clean.

## Reproducibility

```bash
python3 -m unittest experiments/v98_weighted_admission_chain/tests/test_v98_weighted_admission_chain.py -v
python3 -m experiments.v98_weighted_admission_chain.cli --seed 98202612 --samples 15 --search-budget 16 --out-dir experiments/v98_weighted_admission_chain
```
