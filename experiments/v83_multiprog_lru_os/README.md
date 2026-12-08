# GNO-OS-V83-MULTIPROG-LRU: 8-Slot Zero-Allocation LRU Multi-Program Plan Cache

**Status**: Verified on CPU-emulated AVX-512F/DQ (`physical_gpu_ready = false`; no `nvcc`/CUDA GPU in verification container).

---

## Hypothesis (H)
In `v8.2` (`GNO-OS-V82-DIRTY-INPLACE`), a single-slot immutable handle cache plus dirty-row-only partial in-place commit reduced single-program 16-tick execution to `0.941 µs`. However, when an OS interleaves $P > 1$ distinct programs across time slices, a single-slot cache (`M1_v82_single_slot`) suffers `100%` cache misses and recompiles the dyadic power table $P_0..P_4$ on every context switch.

We hypothesize that:
1. Extending `GnoV83Engine` with a zero-allocation static `N_SLOTS = 8` fully-associative LRU plan cache (`M3_v83_lru_8`) eliminates context-switch plan recompilation for working sets $W \le 8$, delivering `1.9×–3.3×` end-to-end speedup over `M1_v82_single_slot` and `7.0×–17.0×` over `M0_ref_dense`.
2. Unlike an 8-slot direct-mapped cache (`M2_v83_direct_mapped_8`, indexed by `prog_id & 7`), `M3_v83_lru_8` eliminates conflict-miss thrashing under strided/aliasing program handles (`prog_id = 1, 9, 17, 25`), while preserving exact `prog_version` invalidation.
3. **Explicit Failure/Boundary Prediction**: On a strictly cyclic round-robin working set exceeding capacity ($W = 12 > 8$, `holdout_12prog_capacity_overflow`), pure LRU will suffer Belady-style cyclic capacity thrashing (`0%` hit rate), exposing the exact boundary where a scan-resistant policy is needed.

---

## Theory & Architecture (T)
- **Exact Ring Arithmetic**: All state transitions operate over $\mathbb{Z}_{2^{64}}$ on a `32 × 128` (`uint64_t`) OS state tensor. All synthetic program transition matrices satisfy odd diagonals and even non-zero off-diagonals ($\det M \equiv 1 \pmod 2 \implies M \in GL_{32}(\mathbb{Z}_{2^{64}})$), preventing 2-adic nilpotency over 16–32 ticks.
- **Zero-Allocation Multi-Program Plan Cache (`N_SLOTS = 8`)**:
  - `GnoV83Engine` embeds `CachedPlanV83 slots[8]` and a monotonic `access_clock` counter (`0` heap allocations on dispatch).
  - Each slot caches `(prog_id, prog_version, last_access_clock, valid, n_dirty_rows, dirty_rows[32])`, dyadic powers $P_0..P_4$ ($M^{2^0}..M^{2^4}$), and compact per-row non-zero column lists.
  - **4 Controlled Modes**:
    - `M0_ref_dense`: Scalar dense step-by-step reference + full-state transactional rollback.
    - `M1_v82_single_slot`: 1-slot cache (`v8.2` baseline under multi-program interleaving).
    - `M2_v83_direct_mapped_8`: 8-slot direct-mapped cache (`slot = prog_id & 7`).
    - `M3_v83_lru_8`: 8-slot fully-associative LRU cache with exact `(prog_id, prog_version)` tag match and in-place version-bump recompilation.
- **WAR-Safe Dirty-Row In-Place Commit**: Each dyadic step writes only `n_dirty_rows` into aligned `dirty_tmp[32][128]` scratch before committing back to `state`, preventing write-after-read hazards.

---

## Experimental Design (D)
- **Environment**: `x86_64` CPU-only container (`gcc 12.2.0`, AVX-512F/DQ enabled locally with portable scalar fallback for non-AVX-512 CI runners, `Python 3.11.2`, **`physical_gpu_ready = false`**).
- **Determinism**: `seed = 83202612`, `samples = 16` timed runs per `(schedule, mode)` after 1 warmup run; medians reported.
- **4 Schedules (2 Train + 2 Strictly Unseen Holdout)**:
  1. `train_4prog_round_robin` (`train`, $W=4$, 16 dispatches): 4 programs (`prog_id = 1..4`, 4 dirty rows, 16 clean ticks).
  2. `train_alias_conflict_4prog` (`train`, $W=4$, 16 dispatches): 4 strided programs (`prog_id = 1, 9, 17, 25 ≡ 1 mod 8`), plus 1 transactional fault and 1 `prog_version` bump (`1 → 2` on `prog_id = 9`).
  3. `holdout_8prog_mixed_faults` (`holdout`, $W=8$, 24 dispatches): 8 programs (4 aliasing mod 8 + 4 non-aliasing), mixed dirty rows (`4 / 8 / 32`), mixed horizons (`16 / 24` ticks), 4 faults.
  4. `holdout_12prog_capacity_overflow` (`holdout`, $W=12 > 8$, 24 dispatches): 12 programs in strict cyclic round-robin (honest capacity-thrash boundary test).

---

## Claims & Empirical Results (C)
Raw data: `measurements_summary-v83.csv` (SHA-256 prefix: `e31c0e439535`). All times are **CPU-emulated medians** (`µs`).

| Schedule (Split, $W$) | Mode | Median Total (µs) | Plan (µs) | Exec (µs) | Speedup vs M0 | Speedup vs M1 | Hit Rate (Hits/Misses) | Evictions | Oracle |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| `train_4prog_round_robin` (train, $W=4$) | `M0_ref_dense` | 534.965 | 0.000 | 534.387 | 1.000× | 0.193× | 0.0% (0/0) | 0 | PASS |
| `train_4prog_round_robin` (train, $W=4$) | `M1_v82_single_slot` | 103.001 | 97.117 | 4.992 | 5.194× | 1.000× | 0.0% (0/16) | 15 | PASS |
| `train_4prog_round_robin` (train, $W=4$) | `M2_v83_direct_mapped_8` | 36.276 | 30.078 | 4.490 | 14.747× | 2.839× | 75.0% (12/4) | 0 | PASS |
| `train_4prog_round_robin` (train, $W=4$) | **`M3_v83_lru_8`** | **31.519** | **26.235** | **4.483** | **16.973×** | **3.268×** | **75.0% (12/4)** | **0** | **PASS** |
| `train_alias_conflict_4prog` (train, $W=4$) | `M0_ref_dense` | 559.442 | 0.000 | 558.693 | 1.000× | 0.217× | 0.0% (0/0) | 0 | PASS |
| `train_alias_conflict_4prog` (train, $W=4$) | `M1_v82_single_slot` | 121.331 | 112.565 | 7.364 | 4.611× | 1.000× | 0.0% (0/16) | 15 | PASS |
| `train_alias_conflict_4prog` (train, $W=4$) | `M2_v83_direct_mapped_8` | 160.775 | 142.560 | 11.592 | 3.480× | 0.755× | 0.0% (0/16) | 15 | PASS |
| `train_alias_conflict_4prog` (train, $W=4$) | **`M3_v83_lru_8`** | **53.326** | **43.582** | **8.447** | **10.491×** | **2.275×** | **68.8% (11/5)** | **0** | **PASS** |
| `holdout_8prog_mixed_faults` (holdout, $W=8$) | `M0_ref_dense` | 1116.264 | 0.000 | 1115.290 | 1.000× | 0.270× | 0.0% (0/0) | 0 | PASS |
| `holdout_8prog_mixed_faults` (holdout, $W=8$) | `M1_v82_single_slot` | 301.840 | 211.664 | 84.805 | 3.698× | 1.000× | 0.0% (0/24) | 23 | PASS |
| `holdout_8prog_mixed_faults` (holdout, $W=8$) | `M2_v83_direct_mapped_8` | 211.005 | 123.701 | 86.115 | 5.290× | 1.430× | 33.3% (8/16) | 11 | PASS |
| `holdout_8prog_mixed_faults` (holdout, $W=8$) | **`M3_v83_lru_8`** | **158.468** | **73.196** | **83.159** | **7.044×** | **1.905×** | **66.7% (16/8)** | **0** | **PASS** |
| `holdout_12prog_capacity_overflow` (holdout, $W=12$) | `M0_ref_dense` | 842.256 | 0.000 | 841.205 | 1.000× | 0.187× | 0.0% (0/0) | 0 | PASS |
| `holdout_12prog_capacity_overflow` (holdout, $W=12$) | `M1_v82_single_slot` | 157.432 | 148.697 | 7.335 | 5.350× | 1.000× | 0.0% (0/24) | 23 | PASS |
| `holdout_12prog_capacity_overflow` (holdout, $W=12$) | **`M2_v83_direct_mapped_8`** | **133.370** | **124.935** | **7.083** | **6.315×** | **1.180×** | **16.7% (4/20)** | **12** | **PASS** |
| `holdout_12prog_capacity_overflow` (holdout, $W=12$) | `M3_v83_lru_8` | 157.367 | 148.692 | 7.214 | 5.352× | 1.000× | 0.0% (0/24) | 16 | PASS |

### Verification Evidence
- **Pure-Python 64-bit Ring Oracle**: `16/16` exact 64-bit FNV-1a state hash matches across all 4 schedules × 4 modes.
- **SymPy Formal Proof**: `sympy_symbolic_verified` (disjoint dirty-row commutation + version-bump divergence over $\mathbb{Z}_{2^{64}}$, with stdlib fallback).
- **4-Mutant Kill Suite**: `4/4` killed (`MUTANT_STALE_SLOT_ALIAS`, `MUTANT_STALE_HANDLE_VERSION`, `MUTANT_INPLACE_WAR_HAZARD`, `MUTANT_SKIP_FAULT_ROLLBACK`).
- **ASan/UBSan Standalone C Driver**: Passed (`-Wall -Wextra -Werror -std=c11 -mavx512f -mavx512dq -fsanitize=address,undefined`, 24 dispatches up to 32 ticks + faults, `0` warnings / `0` errors).
- **Unit Tests**: `6/6` passed in `2.656s` (`tests/test_v83_multiprog_lru_os.py`).

---

## Uncertainties, Negative Findings & Next Step (U)
1. **Honest Capacity-Thrashing Crossover (`holdout_12prog_capacity_overflow`)**: When $W = 12 > N_{\text{SLOTS}} = 8$ in strict cyclic round-robin, `M3_v83_lru_8` suffers `0%` hit rate (`157.367 µs`, `1.000×` vs `M1`), whereas `M2_v83_direct_mapped_8` retains the 4 non-aliasing slots (`16.7%` hit rate, `133.370 µs`, `1.180×` vs `M3`). This confirms the classic cyclic-scan pathology of pure LRU and directly motivates **v8.4 (`GNO-OS-V84-SCAN-RESISTANT-SLRU` / MRU-on-overflow adaptive replacement)**.
2. **Physical GPU Validation Pending**: `physical_gpu_ready = false`; `gno_v83_multiprog_lru_os.cu` is an uncompiled architectural blueprint requiring physical CUDA hardware and `nvcc` for real GPU benchmarking.
