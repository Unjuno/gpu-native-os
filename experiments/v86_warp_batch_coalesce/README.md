# GNO-OS-V86-WARP-BATCH-COALESCE: Multi-Program Batch-Dispatch Coalescing & Spatial 32-Lane Warp Partitioning

**Status**: Verified on CPU-emulated AVX-512F/DQ (`physical_gpu_ready = false`; no `nvcc`/CUDA GPU in verification container).

---

## Hypothesis (H)
In `v8.5` (`GNO-OS-V85-L1L2-PLAN-HIERARCHY`, PR #147), the two-level L1(8)+L2(32) plan cache solved the multi-program memory wall, but tasks were still dispatched **serially one program at a time** across FFI/kernel boundaries. Furthermore, naively batching multiple programs into a single coarse-grained transaction (`M2_v86_coarse_batch_abort`) causes a single faulting program to abort and force recomputation of all co-scheduled healthy warps.

We hypothesize that:
1. Partitioning the `32 × 128` $\mathbb{Z}_{2^{64}}$ OS state tensor into **4 disjoint 32-lane warps** (`warp_mask`, 4 × AVX-512 vectors per warp) with **dependency-aware spatial wave coalescing** and **per-warp isolated transactional commit** (`M3`/`M4`) will:
   - Eliminate serial dispatch overhead (`1.60×–1.84×` faster than `M1_v85_serial_l1l2` and `6.84×–16.52×` faster than `M0_ref_dense`),
   - Eliminate fault-cascade recomputation (`recompute_rate = 0.0%` vs `12.5%–28.1%` under coarse wave abort `M2`, yielding `1.25×–1.31×` speedup over `M2`).
2. **Honest Contention & Fusion Boundaries**:
   - On a 100% WAW warp-0 dependency chain (`holdout_serial_warp0_conflict`), spatial coalescing drops to `avg_wave_width = 1.00`, preserving strict program order while still benefiting from command-buffer batching (`1.726×` vs `M1`).
   - On CPU emulation, homogeneous plan-lookup fusion (`enable_homog_fusion = 1`) reduces L1/L2 cache lookups (verified in unit tests), but `evo_1plus1_es` may disable it when L1 tag checks are cheaper than wave-internal deduplication overhead.

---

## Theory & Experimental Design (T / D)
- **Exact Serializability & Spatial Isolation over $\mathbb{Z}_{2^{64}}$**:
  - Two tasks $T_i, T_j$ have a warp conflict iff `(warp_mask_i & warp_mask_j) != 0`. The wave packer greedily packs up to `max_wave_size` disjoint-warp tasks while stopping immediately on any conflict to preserve strict program order.
  - Per-warp rollback snapshots only the faulting warp's lanes (`32` `uint64_t` per row), leaving co-scheduled warps untouched (`recompute_rate = 0.0%`).
- **5 Controlled Modes** (all using `422.69 KB` L1(8)+L2(32) hierarchy except `M0` at `0.00 KB`):
  - `M0_ref_dense`: Scalar dense step-by-step reference per task.
  - `M1_v85_serial_l1l2`: `v8.5` L1/L2 hierarchy, 1 task per FFI/kernel dispatch.
  - `M2_v86_coarse_batch_abort`: Coalesced spatial wave with coarse wave-level rollback + serial replay of healthy tasks on any fault.
  - `M3_v86_warp_isolated`: Coalesced spatial wave with per-warp isolated transactional rollback (`recompute_rate = 0.0%`).
  - `M4_v86_adaptive_fused`: Adaptive wave coalescing + optional homogeneous plan fusion tuned on train split via equal-budget `random_search` vs `evo_1plus1_es` (`budget = 16`).
- **Policy Search Comparison (Train Split Only, Equal Budget = 16)**:
  - `random_search`: `0` recomputed tasks, `303.742 µs` train P50 sum, policy `(max_wave_size=4, enable_homog_fusion=0, scan_miss_thresh=4, l2_promote_thresh=8)`.
  - **`evo_1plus1_es` (Winner)**: `0` recomputed tasks, **`302.464 µs`** train P50 sum, policy `(max_wave_size=8, enable_homog_fusion=0, scan_miss_thresh=4, l2_promote_thresh=4)`.
- **Environment & Determinism**: `x86_64` CPU-only container (`gcc 12.2.0`, AVX-512F/DQ with portable scalar fallback, `Python 3.11.2`, **`physical_gpu_ready = false`**), `seed = 86202612`, `samples = 12`, pre-allocated ctypes buffers.

---

## Claims & Empirical Results (C)
Raw data: `measurements_summary-v86.csv` (SHA-256 prefix: `256587f4861b`). All latencies are **CPU-emulated** (`µs`).

| Schedule (Split, $W$, Tasks) | `M1` Serial L1+L2 P50 / P95 | `M2` Coarse Abort P50 / P95 (Recomp%) | `M3` Warp Isolated P50 / P95 | `M4` Tuned P50 / P95 | `M3` vs `M1` / `M2` |
|---|---:|---:|---:|---:|---:|
| `train_4warp_homog_syscall` (train, $W=12$, 96) | 223.6 / 244.6 | 159.9 / 168.2 (12.5%) | 123.4 / 134.3 | **121.9 / 135.5** | **1.813×** / **1.296×** |
| `train_4warp_heterog_mix` (train, $W=24$, 96) | 283.1 / 341.3 | 212.1 / 224.0 (25.0%) | 168.4 / 177.8 | **167.4 / 179.1** | **1.682×** / **1.260×** |
| `holdout_32prog_warp_burst_faults` (unseen, $W=32$, 128) | 354.5 / 434.7 | 276.7 / 284.5 (28.1%) | **221.0 / 232.0** | 221.9 / 241.7 | **1.604×** / **1.252×** |
| `holdout_serial_warp0_conflict` (unseen, $W=16$, 64) | 213.3 / 2268.3 | 152.3 / 1526.9 (0.0%) | 124.1 / 1166.5 | **123.6 / 357.0** | **1.719×** / **1.227×** |

- **Zero Fault-Cascade Recomputation**: Across all fault-injected workloads, `M2` wastes `12.5%–28.1%` of tasks on coarse rollback replay (`12`, `24`, `36` recomputed tasks), whereas `M3`/`M4` achieve **`0.0%` recomputation** and `1.25×–1.31×` lower P50 latency than `M2` (`1.60×–1.84×` vs `M1`, `6.84×–16.52×` vs `M0`).
- **Honest CPU-Side Negative Finding on Homogeneous Lookup Fusion**: Both `evo_1plus1_es` and `random_search` selected `enable_homog_fusion = 0` on CPU because L1 8-way tag lookup costs `< 5 ns` in CPU L1D cache, making wave-internal deduplication scanning overhead slightly larger than redundant tag checks; on a physical GPU where plan fetch traverses L2/global memory, `enable_homog_fusion = 1` remains available and unit-tested.

### Verification Evidence
- **Pure-Python $\mathbb{Z}_{2^{64}}$ Ring Oracle**: `20/20` exact 64-bit FNV-1a state hash matches (4 schedules × 5 modes).
- **SymPy Formal Proof**: `sympy_symbolic_verified` (disjoint-warp commutativity and per-warp fault isolation over $\mathbb{Z}_{2^{64}}$, with stdlib fallback).
- **4-Mutant Kill Suite**: `4/4` killed (`MUTANT_IGNORE_WARP_CONFLICT`, `MUTANT_LEAK_FAULT_NEIGHBOR`, `MUTANT_HOMOG_IGNORE_VERSION`, `MUTANT_COARSE_SKIP_REPLAY`).
- **ASan/UBSan Standalone C Driver**: Passed (`-O2 -g -Wall -Wextra -Werror -std=c11 -mavx512f -mavx512dq -fsanitize=address,undefined`, `0` warnings / `0` errors).
- **Unit Tests**: `6/6` passed in `2.258s` (`tests/test_v86_warp_batch_coalesce.py`).

---

## Uncertainties & Next Step (U)
1. **Physical GPU Validation Pending**: `physical_gpu_ready = false`; `gno_v86_warp_batch_coalesce.cu` is an uncompiled blueprint awaiting `nvcc`/CUDA hardware.
2. **Wave-Internal Dependency Reordering**: The current greedy wave packer stops at the first warp conflict to guarantee $O(1)$ scheduling; an out-of-order dependency DAG scheduler (window lookahead across non-conflicting warps) could increase `avg_wave_width` on mixed-contention streams.
3. **Next Step (`v8.7`)**: **Out-of-Order DAG Window Scheduler & Dynamic Row-Footprint Conflict Analysis** — allowing two tasks on the *same* warp to coalesce when their dirty-row footprints are disjoint, plus bounded lookahead reordering across warps with formal DAG serializability verification.
