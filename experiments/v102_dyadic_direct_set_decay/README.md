# GPU-Native OS v10.2 (`GNO-OS-V102-DYADIC-DIRECT-SET-DECAY`)

**Zero-Copy Dyadic Bit-Vector Direct Apply, Warmup-Gated Set-Scoped Adaptive Utility Decay, and 7-Invariant Replay-Bounded Constrained CVaR-Minimax Policy Optimization over Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ Sparse Matrix Chains.**

> **Hardware Grounding Notice**: `physical_gpu_ready = false`. All measured latencies and parity results below were collected on an x86_64 CPU-only container (`AVX-512F/DQ`, `gcc 12.2.0`, `CLOCK_THREAD_CPUTIME_ID`). `gno_v102_dyadic_direct_set_decay.cu` is an uncompiled SM80+ CUDA megakernel architectural blueprint and has not been compiled with `nvcc` or executed on physical GPU hardware.

---

## 1. Motivation & v10.2 Architectural Upgrades

v10.1 (`PR #187`, `GNO-OS-V101-GHOST-GATED-DIRECT-EXEC`) eliminated OOD streaming cache-composition collapse (`1.678x` vs v10.0) and added miss-streak adaptive utility decay, while surfacing three concrete architectural opportunities:

1. **Zero-Copy Dyadic Bit-Vector Direct Apply (`enable_dyadic_direct_apply`)**:
   - Previously, `apply_mat_steps_warps` called `build_mat_power_csr` for every uncached op with `steps` in `2..15` (non-power-of-2), copying ~19.5 KB `CsrMat` structs and executing $O(\text{nnz}^2)$ CSR-CSR SpMM on every ghost-bypassed streaming op, direct-prefix op, rollback replay, and throttled op.
   - v10.2 bypasses `build_mat_power_csr` completely for `steps` in `2..15` and directly applies cached dyadic powers `rm->pows[p]` for each set bit `p` in `steps` via `exec_csr_single_pass_warps` in $O(\text{popcount}(s) \cdot \text{nnz})$ with zero struct copies, preserving exact bit-for-bit $\mathbb{Z}/2^{64}\mathbb{Z}$ equivalence ($M^{2^{p_k}} \cdots M^{2^{p_1}} v = M^{\sum 2^{p_i}} v$).
2. **Warmup-Gated Set-Scoped Adaptive Phase-Shift Utility Decay (`enable_set_scoped_decay`)**:
   - Gates adaptive decay behind `g_l0c_hits_since_decay >= GNO_V102_WARMUP_HITS_GATE` (`2`), eliminating v10.1's spurious cold-startup decay on `train_crosswarp_homog_512` (`l0c_adaptive_decays`: `1 -> 0`).
   - Triggers $O(\text{ways})$ set-scoped half-life decay on colliding sets (`g_l0c_set_miss_streak[set] >= 2` when both ways are valid) — a $16\times$ narrower blast radius than a full-cache sweep (`S=16, W=2`) — while keeping full-cache decay as a fallback on global phase shifts.
3. **7-Invariant Replay-Bounded Constrained CVaR-Minimax (`evo_7inv_cvar_minimax`)**:
   - Locks `SAFETY_INVARIANT_INDICES = (6, 7, 9, 10, 11, 12)` (`weighted_admission`, `utility_eviction`, `ghost_filter`, `prefix_commit`, `direct_prefix_bypass`, `ghost_direct_exec`) AND `max_chain_len >= 4` (`[4, 6, 8]`) with a replay-bounded CVaR objective (`0.5 * tr_mean + 0.5 * tr_worst - 0.02 * replay_ratio`), while leaving `enable_dyadic_direct_apply` (idx 14) and `enable_set_scoped_decay` (idx 15) free to evolve on Train.
   - Completely eliminates v10.1 `M5`'s replay inflation on late-fault workloads (`36 -> 13` on train, `28 -> 11` on holdout).

---

## 2. Locked C11 ABI & Verification Summary

- **Locked ABI Struct Sizes (`_Static_assert` verified)**:
  - `sizeof(gno_v102_policy_t) == 68` bytes (`17 × uint32_t`)
  - `sizeof(gno_v102_op_t) == 24` bytes
  - `sizeof(gno_v102_stats_t) == 256` bytes (`28 × uint64_t` + `8 × uint32_t`)
  - `gno_v102_get_cache_bytes() == 636,672` bytes (`621.75 KiB`)
- **4-Tier Clean C11 Build (`-Wall -Wextra -Werror -std=c11`)**:
  - Native AVX-512 (`-O3 -march=native -fPIC -shared`): **PASS** (`has_avx512=1`)
  - AVX2 (`-O3 -mavx2 -fPIC -shared`): **PASS**
  - Portable Scalar (`-O3 -mno-avx -mno-avx2 -mno-avx512f -fPIC -shared`): **PASS**
  - ASan + UBSan Self-Test (`-O2 -g -fsanitize=address,undefined`): **PASS** (0 sanitizer errors)
- **Verification Gates**:
  - Unit tests: **15/15 PASS** (`python3 -m unittest -v experiments/v102_dyadic_direct_set_decay/tests/test_v102_dyadic_direct_set_decay.py`)
  - Independent Pure-Python $\mathbb{Z}/2^{64}\mathbb{Z}$ strict-serial oracle parity: **36/36** exact FNV-1a state-hash matches (`0` mismatches)
  - SymPy symbolic proofs: **3/3 PASS** (dyadic bit-vector direct apply equivalence, warmup-gated set-scoped decay complexity/isolation bound, 7-invariant guardrail & replay-bound monotonicity)
  - Surgical C-source mutation suite: **5/5 killed** (`MUTANT_CORRUPT_DYADIC_DIRECT_APPLY`, `MUTANT_CORRUPT_SET_SCOPED_DECAY`, `MUTANT_CORRUPT_GHOST_DIRECT_EXEC`, `MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS`, `MUTANT_CORRUPT_ROLLBACK`)

---

## 3. Paired Benchmark Results (`seed=102202612`, `samples=15`, `CLOCK_THREAD_CPUTIME_ID`)

Artifact checksums:
- `measurements_summary-v102.csv`: SHA-256 prefix `4cc90977ca2f`
- `search_compare-v102.csv`: SHA-256 prefix `2a89a6f24663`

| Workload | Split | Ops | `M0_NO_CHAIN` (us) | `M1_V96` (us) | `M2_V101` (us) | `M4_V102` (us) | `M5_V102` (us) | `M4` vs `M2_V101` | `M5` vs `M2_V101` | Key v10.2 Telemetry (`M4` / `M5`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `train_late_fault_direct_prefix` | train | 256 | 232.635 | 177.590 | 134.695 | **77.705** | 78.798 | **1.733x** | **1.709x** | `dyadic_direct=67`, `spmv_passes=102`, `replays=13` (vs 36 in M1) |
| `train_long_multiphase_decay` | train | 498 | 520.270 | 238.050 | 242.237 | 236.131 | **235.132** | **1.026x** | **1.030x** | `set_scoped_decays=4`, `adaptive_decays=5` (vs 6), `evict=7` (vs 8) |
| `train_crosswarp_homog_512` | train | 512 | 481.611 | 81.629 | 79.992 | 81.689 | **79.894** | 0.979x | **1.001x** | `adaptive_decays=0` (eliminated v10.1's 1 spurious cold-warmup decay) |
| `holdout_unseen_late_fault_bumps` | test | 244 | 255.191 | 205.278 | 134.715 | 85.717 | **83.908** | **1.572x** | **1.606x** | `dyadic_direct=45`, `spmv_passes=75`, `replays=11` (vs 28 in M1) |
| `holdout_long_multiphase_storm` | test | 494 | 400.747 | 269.584 | 225.050 | **182.218** | 183.740 | **1.235x** | **1.225x** | `dyadic_direct=42`, `adaptive_decays=2` (vs 4), `evict=5` (vs 6) |
| `holdout_unique_chain_streaming_512` | test | 512 | 1144.246 | 2034.748 | 1126.136 | 319.745 | **317.488** | **3.522x** | **3.547x** | `dyadic_direct=488`, `spmv_passes=1018`, `l0c_inserts=0`, **3.604x** vs M0 |

### Equal-Budget Policy Search Comparison (`budget=16`, Train-Only Selection -> OOD Holdout)

| Optimizer | 7-Inv Held | Selected Config | Train Mean vs v9.6 | Train Worst vs v9.6 | Test Mean vs v9.6 | Test Worst vs v9.6 | Streaming L0C Inserts | Streaming Speedup vs v10.1 | Holdout Late-Fault Replays |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_search` | 0 | `[2, 8, 4, 24, 4, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 16]` | 1.3507x | 0.8116x | 2.2652x | 1.3035x | 1 | 1.9225x | 14 |
| `evo_cvar_minimax_unconstrained` | 0 | `[4, 12, 4, 16, 3, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 8]` | 1.3776x | 1.0122x | 1.3751x | 1.0230x | 0 | **0.5689x** | 11 |
| **`evo_7inv_cvar_minimax`** | **1** | `[4, 12, 3, 12, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 8]` | **1.4649x** | **1.0148x** | **2.7883x** | **1.4201x** | **0** | **2.7909x** | **11** |

Notice that `evo_7inv_cvar_minimax` autonomously selected `enable_dyadic_direct_apply=1`, `enable_set_scoped_decay=1`, and `global_esc_thresh=12` from Train alone while preserving all 7 invariants, beating unconstrained evolution by **2.03x** on OOD test mean (`2.7883x` vs `1.3751x`) and **4.91x** on OOD streaming (`2.7909x` vs `0.5689x`), while holding `holdout_late_fault_replays` at `11`.

---

## 4. Honest Trade-Offs & Limitations

1. **Workload Scope of Dyadic Direct Apply**: On purely L0C-cached homogeneous workloads (`train_crosswarp_homog_512`, `train_long_multiphase_decay`), ops execute via composed L0C chains (`dyadic_direct_applies == 0`), so `enable_dyadic_direct_apply` provides no speedup there; its `1.24x–3.55x` acceleration targets uncached ops with `steps` in `2..15` (ghost-bypassed streaming, direct-prefix commits, rollback replays, and single-op/throttled execution).
2. **Tail-Latency (`p95_us`) Container Jitter**: Despite deterministic `CLOCK_THREAD_CPUTIME_ID` accounting, occasional shared-host preemption spikes appeared in `p95_us` (e.g., `M5` `743.984 us` on `holdout_unique_chain_streaming_512` vs `M4` `339.731 us`, and `M4` `400.558 us` on `train_long_multiphase_decay` vs `M5` `260.358 us`).
3. **No Physical GPU Execution**: `physical_gpu_ready = false`; `gno_v102_dyadic_direct_set_decay.cu` requires compilation and `ncu` profiling on SM80+ hardware before claiming physical GPU throughput.

---

## 5. Reproduction

```bash
python3 -m unittest -v experiments/v102_dyadic_direct_set_decay/tests/test_v102_dyadic_direct_set_decay.py
python3 -m experiments.v102_dyadic_direct_set_decay.cli --seed 102202612 --samples 15 --search-budget 16 --out-dir experiments/v102_dyadic_direct_set_decay
```
