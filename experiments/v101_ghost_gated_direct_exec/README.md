# GPU-Native OS v10.1 (`GNO-OS-V101-GHOST-GATED-DIRECT-EXEC`)

**Ghost-Gated Direct Execution Bypass, Adaptive Phase-Shift Utility Decay, and 5-Invariant Constrained CVaR-Minimax Policy Search**

> **Hardware Grounding Notice (`physical_gpu_ready = false`)**
> All benchmark measurements in this directory were executed on an x86_64 CPU-only container (`gcc 12.2.0`, AVX-512F/DQ enabled, `CLOCK_THREAD_CPUTIME_ID`). No `nvcc` compiler or physical NVIDIA GPU was present in the evaluation environment. `gno_v101_ghost_gated_direct_exec.cu` is an uncompiled SM80+ CUDA architectural blueprint.

---

## 1. Motivation & v10.0 Gap Addressed

In v10.0 (`GNO-OS-V100-DIRECT-PREFIX-MULTIPHASE`), 2-hit ghost-filtered L0C admission eliminated wasted cache insertions (`l0c_inserts = 0`) on 100%-unique single-warp streaming (`holdout_unique_chain_streaming_512`), but the kernel still performed $O(\text{nnz}^2)$ CSR-CSR chain composition on every 1st-hit cold miss before discarding the composed matrix. As a result, v10.0 ran at `0.585x` of `M0_NO_CHAIN` (`1905.230 us` vs `1114.200 us` in the v10.1 paired run) on 512-op unique streaming.

v10.1 introduces three targeted mechanisms to eliminate this cold-streaming composition cliff while preserving bit-for-bit exact $\mathbb{Z}/2^{64}\mathbb{Z}$ state equivalence:

1. **Ghost-Gated Direct Execution Bypass (`enable_ghost_direct_exec`)**: On single-warp (`popcount(warp_mask) == 1`) L0C misses with `len >= 2` where `enable_ghost_filter == 1` rejects 1st-hit admission (`admit == 0`), the kernel skips $O(\text{nnz}^2)$ CSR-CSR composition completely and directly applies operations `0..len-1` in program order via `apply_mat_steps_warps` in $O(k \cdot \text{nnz})$.
2. **Adaptive Phase-Shift Utility Decay (`enable_adaptive_phase_decay`)**: Tracks consecutive `admit == 1` L0C misses (`l0c_miss_streak`, reset to `0` on L0C hit; intentionally **not** incremented on 1st-hit ghost-bypassed streaming misses). Upon reaching `GNO_V101_ADAPTIVE_MISS_STREAK_THRESH = 4`, the kernel immediately triggers a half-life utility decay sweep (`utility = max(1, utility >> 1)`) and increments `l0c_adaptive_decays`.
3. **5-Invariant Constrained CVaR-Minimax Policy Search (`evo_constrained_cvar_minimax`)**: Locks 4 structural safety invariants (`enable_weighted_admission = 1`, `enable_utility_eviction = 1`, `enable_ghost_filter = 1`, `enable_ghost_direct_exec = 1`) plus `max_chain_len >= 4` (`[4, 6, 8]`) during train-only policy search so OOD unique streaming never regresses.

---

## 2. Locked C11 ABI & Verification Summary

- **Struct Sizes (`_Static_assert` verified)**:
  - `sizeof(gno_v101_policy_t) == 60` bytes (15 `uint32_t` fields)
  - `sizeof(gno_v101_op_t) == 24` bytes
  - `sizeof(gno_v101_stats_t) == 232` bytes (25 `uint64_t` + 8 `uint32_t` fields)
  - Cache footprint: `gno_v101_get_cache_bytes() == 636,672` bytes (`621.75 KiB`)
- **4-Tier C11 Clean Build (`-Wall -Wextra -Werror -std=c11`)**:
  - Native AVX-512 (`-O3 -march=native -fPIC -shared`): **PASS** (`has_avx512 = 1`)
  - AVX2 (`-O3 -mavx2 -fPIC -shared`): **PASS**
  - Portable Scalar (`-O3 -mno-avx -mno-avx2 -mno-avx512f -fPIC -shared`): **PASS**
  - Standalone ASan + UBSan self-test (`-O2 -g -fsanitize=address,undefined`): **PASS** (0 sanitizer errors)
- **Correctness & Formal Verification**:
  - **36 / 36** exact bit-for-bit `state_hash` parity against the independent Pure-Python strict-serial $\mathbb{Z}/2^{64}\mathbb{Z}$ oracle across all 6 workloads x 6 modes (`0` mismatches).
  - **3 / 3** SymPy symbolic proofs verified (`ghost_direct_exec_equivalence_verified`, `adaptive_phase_shift_decay_dominance_verified`, `five_invariant_safety_and_chain_floor_verified`).
  - **5 / 5** surgical C-source mutants killed (`MUTANT_CORRUPT_GHOST_DIRECT_EXEC`, `MUTANT_CORRUPT_ADAPTIVE_PHASE_DECAY`, `MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS`, `MUTANT_CORRUPT_WEIGHTED_ADMISSION`, `MUTANT_CORRUPT_ROLLBACK`).
  - **13 / 13** unit tests passing (`python3 -m unittest -v experiments/v101_ghost_gated_direct_exec/tests/test_v101_ghost_gated_direct_exec.py`).

---

## 3. Paired Round-Robin Benchmark Results (`seed=101202612`, `samples=15`)

- `measurements_summary-v101.csv` SHA-256 prefix: `53d970f0d223`
- `search_compare-v101.csv` SHA-256 prefix: `a35b530e52de`
- Timing clock: `CLOCK_THREAD_CPUTIME_ID` (`stats.total_ns / 1000.0`, reported as `median_us`).

| Workload (Split, Ops) | `M0_NO_CHAIN` | `M1_V96_BASELINE` | `M2_V100_UNIFIED` | `M3_V101_GHOST_DIRECT` | `M4_UNIFIED_V101` | `M5_CONSTRAINED_EVOLVED_V101` | Best v10.1 vs v10.0 / v9.6 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `train_late_fault_direct_prefix` (train, 256) | 233.192 us | 179.523 us | 142.078 us | **134.474 us** | 135.183 us | 137.351 us | **1.057x** vs v10.0 / **1.335x** vs v9.6 |
| `train_long_multiphase_decay` (train, 498) | 531.605 us | 241.331 us | 244.568 us | 246.033 us | 246.540 us | **242.093 us** | **1.010x** vs v10.0 / **0.997x** vs v9.6 (`adaptive_decays=6`) |
| `train_crosswarp_homog_512` (train, 512) | 479.920 us | 81.835 us | 81.237 us | **79.840 us** | 80.577 us | 80.953 us | **1.017x** vs v10.0 / **6.011x** vs M0 |
| `holdout_unseen_late_fault_bumps` (test, 244) | 266.422 us | 217.943 us | 141.056 us | 134.532 us | 135.707 us | **133.467 us** | **1.057x** vs v10.0 / **1.633x** vs v9.6 |
| `holdout_long_multiphase_storm` (test, 494) | 409.431 us | 272.432 us | 234.377 us | 226.839 us | 225.480 us | **223.806 us** | **1.047x** vs v10.0 / **1.217x** vs v9.6 (`adaptive_decays=4`) |
| `holdout_unique_chain_streaming_512` (test, 512) | 1114.200 us | 2038.922 us | 1905.230 us | 1144.074 us | 1153.106 us | **1135.327 us** | **1.678x** vs v10.0 / **1.796x** vs v9.6 (**0.981x** vs M0, `bypasses=128`) |

### Key Telemetry Highlights
- **`holdout_unique_chain_streaming_512`**: `M3_V101_GHOST_DIRECT`, `M4_UNIFIED_V101`, and `M5_CONSTRAINED_EVOLVED_V101` all recorded `ghost_direct_exec_bypasses = 128`, `ghost_direct_ops_bypassed = 512`, `l0c_inserts = 0`, and `l0c_adaptive_decays = 0`, reducing median latency from `1905.230 us` (v10.0) to `1135.327 us` (`M5`), achieving **98.1% parity (`0.981x`) with `M0_NO_CHAIN` (`1114.200 us`)**.
- **`holdout_long_multiphase_storm`**: `M4_UNIFIED_V101` and `M5_CONSTRAINED_EVOLVED_V101` triggered `4` adaptive phase-shift decays (`l0c_utility_evictions` increased from `3` to `6`), improving median latency from `234.377 us` (v10.0) to `223.806 us` (`M5`, `1.047x` vs v10.0, `1.217x` vs v9.6).

---

## 4. Policy Search Comparison (`search_compare-v101.csv`, `budget=16`)

| Optimizer | `five_invariants_held` | `train_mean_vs_v96` | `train_worst_vs_v96` | `test_mean_vs_v96` | `test_worst_vs_v96` | `streaming_l0c_inserts` | `streaming_speedup_vs_v100` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_search` | 0 | 1.0867x | 0.9307x | 1.0961x | 0.7856x | 256 | 0.9976x |
| `evo_cvar_minimax_unconstrained` | 0 | **1.1731x** | **0.9986x** | 1.2310x | 0.9595x | 128 | 0.8834x |
| `evo_constrained_cvar_minimax` | **1** | 1.0854x | 0.9664x | **1.4241x** | **1.1554x** | **0** | **1.5251x** |

- `evo_cvar_minimax_unconstrained` scored higher on training (`1.1731x` mean) by disabling `enable_ghost_filter` (idx 9 = `0`), which caused OOD streaming to regress (`128` L0C inserts, `0.8834x` vs v10.0) even though `enable_ghost_direct_exec = 1` remained set.
- `evo_constrained_cvar_minimax` locked all 5 invariants and achieved the strongest out-of-distribution generalization (`test_mean_vs_v96 = 1.4241x`, `test_worst_vs_v96 = 1.1554x`, `streaming_l0c_inserts = 0`, `streaming_speedup_vs_v100 = 1.5251x`).

---

## 5. Honest Trade-Offs & Limitations

1. **Adaptive Decay Noise Sensitivity**: On `train_long_multiphase_decay`, `M4_UNIFIED_V101` fired `6` adaptive decays (`246.540 us` vs `M2`'s `244.568 us`, `0.992x`), while `M5` reached `242.093 us` (`1.010x`). On `holdout_long_multiphase_storm`, `M4` had one high-latency tail outlier (`p95_us = 328.069`), whereas `M5` maintained tight `p95_us = 235.073`. Adaptive decay yields consistent gains primarily when working sets shift rapidly enough that the fixed `utility_decay_interval = 8` lags behind.
2. **Unconstrained Prefix-Commit Knob**: Because `enable_prefix_commit` (idx 10) is not locked among the 5 streaming safety invariants, `evo_constrained_cvar_minimax` selected `enable_prefix_commit = 0` (`rollback_replays = 36` on `train_late_fault_direct_prefix` vs `13` in `M4`). Locking or co-weighting `rollback_replays` in the CVaR objective is a natural refinement for future iterations.
3. **CPU-Only Execution**: All timings reflect AVX-512F/DQ CPU emulation (`physical_gpu_ready = false`). Hardware validation on SM80+ GPUs via `nvcc` and Nsight Compute (`ncu`) remains required before claiming physical GPU speedups.

---

## 6. Reproduction

```bash
python3 -m unittest -v experiments/v101_ghost_gated_direct_exec/tests/test_v101_ghost_gated_direct_exec.py
python3 -m experiments.v101_ghost_gated_direct_exec.cli \
  --seed 101202612 \
  --samples 15 \
  --search-budget 16 \
  --out-dir experiments/v101_ghost_gated_direct_exec
```
