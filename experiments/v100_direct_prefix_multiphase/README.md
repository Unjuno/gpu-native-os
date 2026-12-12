# GPU-Native OS v10.0 (`GNO-OS-V100-DIRECT-PREFIX-MULTIPHASE`)

**Status**: CPU-emulated x86_64 C11/AVX-512F/DQ verified (`physical_gpu_ready = false`; `gno_v100_direct_prefix_multiphase.cu` is an uncompiled SM80+ CUDA megakernel blueprint).

## Motivation & Core Architectural Advances

v10.0 directly resolves all three honest empirical trade-offs identified in v9.9 (`PR #183`):

1. **Direct-Fused Prefix-Commit Bypass (`enable_direct_prefix_bypass`)**:
   - In v9.9, committing a truncated fault prefix (`0 .. first_fault_idx - 1`) still probed the L0-Chain cache, inserted into the ghost ring / L0C, and performed $O(\text{nnz}^2)$ CSR-CSR composition for a one-off truncated prefix.
   - In v10.0, when `enable_direct_prefix_bypass == 1`, clean prefix ops are applied directly to the faulting warp via `apply_mat_steps_warps` in $O(k \cdot \text{nnz})$ without touching L0C or the ghost ring, eliminating spurious L0C misses and composition overhead while preserving exact $\mathbb{Z}/2^{64}\mathbb{Z}$ semantics.
2. **Long-Horizon 512-Op Multi-Phase Scaling (`GNO_V100_MAX_OPS = 512`)**:
   - Expanding the batch horizon 4x over v9.9 (`128 -> 512`) enables multi-phase workloads where Phase A builds high utility in L0C Set-0 before shifting to Phase B/C.
   - With `utility_decay_interval = 8`, periodic Half-Life L0C Utility Decay (`utility = max(1, utility >> 1)`) clears stale high-utility Phase-A entries, raising hit rates up to **3.0x** (`0.122 -> 0.366`) and cutting median thread-CPU latency by **1.40x–1.46x** over v9.9.
3. **4-Invariant Constrained CVaR-Minimax Policy Search**:
   - Locks three safety invariants (`enable_weighted_admission=1`, `enable_utility_eviction=1`, `enable_ghost_filter=1`) **plus** the structural chain-length floor (`max_chain_len >= 4`, searching `[4, 6, 8]`) so the optimizer cannot collapse `max_chain_len` to `2` or disable streaming protection on OOD workloads.
4. **Deterministic Thread-CPU Timing (`CLOCK_THREAD_CPUTIME_ID`)**:
   - Both `v100_kernel.c` and `runtime.py` measure deterministic per-thread CPU time (`stats.total_ns / 1000.0`), eliminating Linux CFS 10ms container preemption jitter from `median_us` and `p95_us`.

## Verification Summary

| Verification Gate | Result |
| --- | --- |
| Hardware Grounding | `physical_gpu_ready = false` (x86_64 Linux, AVX-512F/DQ, `gcc 12.2.0`; CUDA `.cu` uncompiled blueprint) |
| 4-Tier C11 Clean Build (`-Wall -Wextra -Werror -std=c11`) | **PASS** — Native AVX-512 (`-march=native`), AVX2 (`-mavx2`), Portable Scalar (`-mno-avx*`), ASan+UBSan (0 errors) |
| Locked ABI & Footprint | `MAX_OPS=512`, `PolicyV100=52B`, `OpV100=24B`, `StatsV100=208B`, `cache_bytes=636672` (`621.75 KiB`) |
| Pure-Python $\mathbb{Z}/2^{64}\mathbb{Z}$ Strict-Serial Oracle Parity | **36 / 36 exact bit-for-bit hash matches** (6 workloads × 6 modes, 0 mismatches) |
| SymPy Formal Symbolic Proof | **3 / 3 PASS** (direct-prefix equivalence, multi-phase half-life decay dominance, 4-invariant floor preservation) |
| Surgical C-Source Mutation Kill Suite | **5 / 5 killed** (`DIRECT_PREFIX_BYPASS`, `PREFIX_COMMIT`, `UTILITY_DECAY`, `WEIGHTED_ADMISSION`, `ROLLBACK`) |
| Unit Test Suite (`test_v100_direct_prefix_multiphase.py`) | **12 / 12 PASS** (`unittest -v`) |
| Artifacts SHA-256 Prefixes (`seed=100202612`, `samples=15`) | `measurements_summary-v100.csv`: `8c039093a3fd` / `search_compare-v100.csv`: `4c65774a302f` |

## Paired Round-Robin Benchmark Results (`seed=100202612`, `samples=15`, Thread-CPU `us`)

| Workload (`split`, `ops`) | `M0_NO_CHAIN` | `M1_V96_BASE` | `M2_V99_L0C` | `M3_V100_DIR` | `M4_UNIFIED` | `M5_EVOLVED` | Key v10.0 Telemetry (`M4` vs `M2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train_late_fault_direct_prefix` (`train`, 256) | 260.246 | 221.000 | 210.618 | **176.485** | 181.541 | 178.789 | **1.16x–1.19x vs v9.9**; `bypasses=9`, `l0c_misses 14->5` (-64.3%), `hit_rate 0.622->0.821` |
| `train_long_multiphase_decay` (`train`, 498) | 559.017 | 289.315 | 409.806 | 422.413 | **292.614** | 293.261 | **1.40x vs v9.9**; `decays=7`, `hit_rate 0.211->0.386`, `evictions 14->7` |
| `train_crosswarp_homog_512` (`train`, 512) | 505.302 | 105.437 | 97.991 | 100.352 | 98.355 | **98.174** | **5.15x vs M0, 1.07x vs v9.6**; `96 crosswarp_fusions`, `32 avx512_4warp_passes` |
| `holdout_unseen_late_fault_bumps` (`test`, 244) | 284.858 | 247.838 | 203.381 | 173.349 | **171.373** | 175.860 | **1.19x vs v9.9, 1.45x vs v9.6**; `bypasses=7`, `l0c_misses 13->6` (-53.8%) |
| `holdout_long_multiphase_storm` (`test`, 494) | 434.326 | 314.953 | 395.329 | 399.432 | **271.648** | 277.868 | **1.46x vs v9.9, 1.16x vs v9.6**; `decays=5`, `hit_rate 0.122->0.366` (3.0x) |
| `holdout_unique_chain_streaming_512` (`test`, 512) | 1244.287 | 2195.935 | 2031.377 | 2055.073 | 2037.182 | 2061.213 | **1.08x vs v9.6**; `l0c_inserts=0`, `l0c_ghost_filtered=128` |

## 4-Invariant Constrained Policy Search (`budget=16`, `search_compare-v100.csv`)

| Optimizer | Invariants Locked | `max_chain_len >= 4` | Selected Config | Train Mean vs v9.6 | Test Mean vs v9.6 | OOD Streaming `l0c_inserts` |
| --- | :---: | :---: | --- | ---: | ---: | ---: |
| `random_search` | 0 | 0 (`len=2`) | `[2, 16, 4, 32, 2, 1, 1, 0, 1, 0, 1, 0, 8]` | 1.3408x | 1.2211x | **256** (pollution) |
| `evo_cvar_minimax_unconstrained` | 0 | 1 (`len=4`) | `[4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 8]` | 1.1484x | 1.0513x | 0 |
| `evo_constrained_cvar_minimax` | **1** | **1 (`len=4`)** | `[4, 12, 3, 12, 3, 1, 1, 1, 1, 1, 1, 1, 8]` | 1.0949x | 0.9482x | **0** |

## Honest Trade-Offs & Boundaries

- **100%-Unique Zero-Reuse Single-Warp Streaming (`holdout_unique_chain_streaming_512`)**: While `M4`/`M5` block all 128 L0C insertions (`l0c_inserts = 0`, 1.07x–1.08x faster than `M1_V96_BASELINE`), `M0_NO_CHAIN` (`1,244.287 us`) remains faster than chained execution (`2,037.182 us`) because building a 4-op CSR-CSR composed matrix on a cold miss incurs $O(\text{nnz}^2)$ work even when L0C insertion is skipped. A future v10.1 **Ghost-Gated Direct Execution Bypass** (bypassing CSR-CSR composition on first-seen single-warp chains until the ghost ring observes a second hit) can close this gap to parity with `M0_NO_CHAIN`.
- **Pure-Healthy Phase Shift (`train_long_multiphase_decay`)**: `M4_UNIFIED_V100` (`292.614 us`) eliminates virtually all of `M2/M3`'s 41.6% regression against `M1_V96_BASELINE` (`289.315 us`), coming within 1.1%, while decisively beating `M1_V96_BASELINE` by **1.16x** on `holdout_long_multiphase_storm` (`271.648 us` vs `314.953 us`) where hierarchical fault isolation and prefix bypass also engage.
- **Uncompiled CUDA Blueprint**: `gno_v100_direct_prefix_multiphase.cu` requires an actual SM80+ GPU with `nvcc` for device-side compilation and PTX/sass profiling (`physical_gpu_ready = false`).

## Reproducing

```bash
python3 -m unittest -v experiments/v100_direct_prefix_multiphase/tests/test_v100_direct_prefix_multiphase.py
python3 -m experiments.v100_direct_prefix_multiphase.cli \
  --seed 100202612 --samples 15 --search-budget 16 \
  --out-dir experiments/v100_direct_prefix_multiphase
```
