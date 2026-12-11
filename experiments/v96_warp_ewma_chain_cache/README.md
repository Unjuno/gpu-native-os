# v9.6: GNO-OS-V96-WARP-EWMA-CHAIN-CACHE

Per-Warp EWMA Fault Isolation + 2-Way Set-Associative L0-Chain Composite Kernel Cache built atop the v9.5 Speculative Temporal Chain WaveArena.

> **Hardware Grounding**: `physical_gpu_ready = false` in this environment (`x86_64` CPU-only container, AVX-512F/DQ, `gcc 12.2.0`; no `nvcc` or physical GPU). All timings are CPU-emulated microsecond measurements; `gno_v96_warp_ewma_chain_cache.cu` is an uncompiled SM80+ CUDA blueprint.

## Architectural Innovations

1. **Per-Warp Q16 EWMA Fault Isolation (`warp_ewma_fault_q16[4]`)**:
   - Replaces v9.5's single global fault tracker with an isolated fixed-point Q16 EWMA ($\alpha = 1/8$) per hardware warp.
   - When a noisy warp enters a fault storm, only that warp's temporal chain cap throttles to `1` (`warp_ewma_throttles`), while healthy warps continue fusing chains up to `max_chain_len`.
2. **2-Way Set-Associative L0-Chain Composite Kernel Cache (`64` slots = `32 sets x 2 ways`, `max_nnz = 512`)**:
   - Caches pre-composed temporal chain CSR operators $K_{\text{chain}} = K_{c-1} \cdots K_1 K_0$ keyed by an order-sensitive SplitMix64 64-bit signature hash plus exact full tuple tag verification `(prog_id, prog_version, steps)` for every link.
   - **Zero hash-collision aliasing**: every lookup verifies the exact ordered tuple sequence; program version bumps automatically miss and recompose.
   - **Zero-composition fast path**: on L0-Chain hit, execution skips all L0 lookups and CSR matrix multiplications and runs the pre-composed CSR operator in a single register-resident AVX-512 pass over `union_dirty` rows.
   - Total Arena cache footprint (`L0 + L0-Chain + L1 + L2`): **`833.25 KB`** (reported directly by `gno_v96_engine_cache_bytes()`).

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypothesis)**:
  1. Per-warp EWMA fault isolation (`M2`/`M4`) will prevent noisy-neighbor warps from throttling healthy warps, increasing fused tasks and reducing chain aborts compared to v9.5 global EWMA (`M1`).
  2. Caching composed chain operators in L0-Chain (`M3`/`M4`) will eliminate repeated matrix composition on recurring temporal chains while keeping overhead negligible (`< 2%`) on 0%-hit streaming workloads.
- **T (Test Environment & Sampling)**:
  - Paired round-robin execution across all 6 modes (`M0..M5`), `samples=15`, `seed=96202612`, 2 warmup runs, 3 Train + 3 Held-Out Test workloads.
  - Separate Train-only policy search (`budget=16`) comparing `random_search`, `evo_1plus1_es`, and `evo_cvar_minimax`, evaluated on Held-Out Test.
- **D (Decision Criteria)**:
  - **PASS** if `36/36` exact Pure-Python $\mathbb{Z}/2^{64}\mathbb{Z}$ oracle parity (`0` mismatches), `5/5` mutants killed, SymPy symbolic verification passes, 4-tier `-Wall -Wextra -Werror -std=c11` + ASan/UBSan clean, and `M4`/`M5` outperform `M1` on noisy-neighbor and repeating-chain workloads while remaining near-neutral on streaming misses.
- **C (Counter-Hypotheses & Observed Trade-Offs)**:
  - **Global Uniform Fault Storm (`holdout_global_fault_storm_25pct`)**: When *every* warp faults simultaneously at 25%, v9.5 global EWMA (`M1`: `55.304 µs`, `3` aborts) slightly outperforms per-warp EWMA (`M4`: `56.792 µs`, `0.974×`, `5` aborts) because global EWMA pools fault observations across all 4 warps to trip faster, whereas per-warp EWMA trips each warp independently.
  - **0%-Hit Streaming (`holdout_unique_chain_streaming`)**: With 0/32 L0-Chain hits, `M4` incurs ~1.5% overhead (`123.485 µs` vs `M1` `121.671 µs`, `0.985×`), and `M5` is neutral (`121.500 µs`, `1.001×`).
- **U (Measurement Uncertainty)**:
  - CPU-emulated timings on a shared container VM are subject to OS scheduling jitter and cache warming effects; paired round-robin rotation and median/P95 reporting mitigate drift.

## Verified Benchmark Summary

Checksums:
- `measurements_summary-v96.csv`: SHA-256 prefix `f2ee3b0f697e`
- `search_compare-v96.csv`: SHA-256 prefix `96e7276f00c6`

| Workload (Split) | M0 Scalar (µs) | M1 v9.5 Global (µs) | M2 Per-Warp (µs) | M3 Global+L0C (µs) | M4 Unified (µs) | M5 CVaR (µs) | Best vs v9.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train_noisy_neighbor_warp_storm` (train) | 507.596 | 57.746 | 57.071 | 58.061 | 50.596 | **50.349** | **1.147×** (aborts 4→1, L0C 63.6%) |
| `train_repeating_deep_chains_healthy` (train) | 595.320 | 62.856 | 62.249 | 41.845 | 41.488 | **41.420** | **1.518×** (14.373× vs M0, L0C 83.3%) |
| `train_mixed_phase_warp_migration` (train) | 602.397 | 65.568 | 63.873 | 61.648 | **55.094** | 55.445 | **1.190×** (aborts 3→2, L0C 60.0%) |
| `holdout_unseen_noisy_version_bumps` (test) | 605.817 | 102.452 | 102.152 | 100.194 | **97.353** | 97.740 | **1.052×** (aborts 5→1, L0C 34.5%) |
| `holdout_global_fault_storm_25pct` (test) | 512.355 | 55.304 | 56.582 | **55.161** | 56.792 | 60.392 | **1.003×** (M4: 0.974×, honest trade-off) |
| `holdout_unique_chain_streaming` (test) | 813.709 | 121.671 | **119.528** | 122.816 | 123.485 | 121.500 | **1.018×** (M5: 1.001×, 0% L0C hit) |

### Policy Search Comparison (Train-Only, Equal `budget=16`)

| Optimizer | Selected Config | Train Mean / Worst | Held-Out Test Mean / Worst |
| --- | --- | --- | --- |
| `random_search` | `[8, 8, 4, 12, 25, 0, 1]` | `1.4707x` / `1.3833x` | `0.9748x` / `0.7529x` |
| `evo_1plus1_es` | `[12, 16, 4, 6, 16, 1, 1]` | `1.5641x` / `1.4692x` | `0.9880x` / `0.7641x` |
| `evo_cvar_minimax` | `[8, 12, 4, 8, 10, 1, 1]` | `1.4791x` / `1.3312x` | **`1.0588x`** / **`0.9635x`** |

## Verification Evidence

- **Exact Oracle Parity**: `36/36` exact matches (`0` mismatches) against Pure-Python strict-serial $\mathbb{Z}/2^{64}\mathbb{Z}$ oracle.
- **Symbolic Proof**: `sympy_symbolic_verified` (`associativity_verified`, `order_sensitivity_verified`, `per_warp_isolation_verified`).
- **Mutation Testing**: `5/5` mutants killed (`MUTANT_CHAIN_TAG_IGNORE_VERSION`, `MUTANT_CHAIN_TAG_IGNORE_ORDER`, `MUTANT_SKIP_ABORT_ROLLBACK`, `MUTANT_REVERSE_CHAIN_ORDER`, `MUTANT_IGNORE_DAG_RAW`).
- **Unit Tests**: `python3 -m unittest tests/test_v96_warp_ewma_chain_cache.py -v` — `6/6` PASS.
- **4-Tier Strict C11 Compilation (`-Wall -Wextra -Werror -std=c11`)**:
  - Tier 1 Native AVX-512: `TIER1_NATIVE_AVX512_CLEAN`
  - Tier 2 AVX2: `TIER2_AVX2_CLEAN`
  - Tier 3 Portable Scalar: `TIER3_SCALAR_CLEAN`
  - Tier 4 ASan+UBSan stress driver: `TIER4_ASAN_UBSAN_V96_CLEAN` (`hash=0xe4f81b76d49e70d4`, 0 leaks, 0 UB, 0 mismatches)
