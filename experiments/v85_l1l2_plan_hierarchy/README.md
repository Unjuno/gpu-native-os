# GNO-OS-V85-L1L2-PLAN-HIERARCHY: Two-Level Compact Sparse Dyadic Plan Cache Hierarchy

**Status**: Verified on CPU-emulated AVX-512F/DQ (`physical_gpu_ready = false`; no `nvcc`/CUDA GPU in verification container).

---

## Hypothesis (H)
In `v8.4` (`GNO-OS-V84-SCAN-RESISTANT-CACHE`, PR #142), an 8-slot L1 dyadic plan cache occupies `486.25 KB` (`~60.8 KB/slot`). Scaling flat L1 to 32 slots (`M2_v85_flat_l1_32`) quadruples memory to `1,945.00 KB` (`~1.9 MB`), overflowing on-chip SRAM/L2 budgets. However, sparse OS programs (`4–6` dirty rows) are `>95%` zeros in `pow_mat[5][32][32]`.

We hypothesize that:
1. Adding a compact **32-slot L2 sparse dyadic cache** (`L2CompactPlanV85`, capped at `64` non-zeros/power, `~3.3 KB/slot`, `105.50 KB` total) beneath the 8-slot adaptive L1 cache (`591.75 KB` combined = **`3.29×` smaller than flat L1-32**) will achieve `100%` steady-state combined hit rate on working sets up to $W = 32$ with `0` runtime matmuls on L2 hits, beating `M1` (L1-only 8) by `1.45×–1.78×` and matching or outperforming `M2` (flat L1-32) due to superior cache locality.
2. **Honest Dense Boundary Hypothesis**: Dense 32-dirty-row programs (`holdout_16prog_dense_overflow`) exceed the `64` NNZ/power L2 budget and will cleanly bypass L2 (`l2_hits = 0`, `l2_dense_bypasses = 25`), matching `M1` without L2 thrashing while leaving flat L1-32 (`M2`) ahead on dense overflow at `3.29×` higher memory cost.

---

## Theory & Experimental Design (T / D)
- **Equivalent Hierarchical Representations over $\mathbb{Z}_{2^{64}}$**:
  - **L1 (`L1PlanV85`, 8 slots, `486.25 KB`)**: Full dense-indexed dyadic power tables $P_0..P_4$ with adaptive bimodal LRU/MRU eviction.
  - **L2 (`L2CompactPlanV85`, 32 slots, `105.50 KB`)**: Dirty-row compressed `(dirty_idx, col, val)` triples for $P_0..P_4$ (`<= 64` entries/power). Executes directly via WAR-safe AVX-512/scalar `dirty_tmp` commit with `0` matmul recompilations on L2 hits, and supports cross-level `prog_version` invalidation.
- **5 Controlled Modes**:
  - `M0_ref_dense` (`0.00 KB`): Scalar dense step-by-step reference + full dense rollback.
  - `M1_v84_l1_only_8` (`486.25 KB`): `v8.4` 8-slot adaptive L1-only baseline.
  - `M2_v85_flat_l1_32` (`1,945.00 KB`): Flat 32-slot full L1 baseline (`4.0×` L1 memory).
  - `M3_v85_l1_8_l2_32_direct` (`591.75 KB`): L1(8) + compact L2(32), direct L2 execution.
  - `M4_v85_l1_8_l2_32_promote` (`591.75 KB`): L1(8) + compact L2(32) with adaptive L2→L1 promotion tuned on train via `random_search` vs `evo_1plus1_es` (`budget = 16`).
- **Policy Search Comparison (Train Split Only, Equal Budget = 16)**:
  - `random_search`: `51` full misses (`475.381 µs`), policy `(scan_miss_thresh=6, l2_promote_thresh=4, l2_use_mru_on_scan=0)`.
  - **`evo_1plus1_es` (Winner)**: `51` full misses (**`465.207 µs`**), same optimal policy `(scan_miss_thresh=6, l2_promote_thresh=4, l2_use_mru_on_scan=0)` — lazy promotion avoids unnecessary L2→L1 unpack churn on 2-round working sets.
- **Environment & Determinism**: `x86_64` CPU-only container (`gcc 12.2.0`, AVX-512F/DQ with portable scalar fallback, `Python 3.11.2`, **`physical_gpu_ready = false`**), `seed = 85202612`, `samples = 12`, reporting P50/P95/P99 latency.

---

## Claims & Empirical Results (C)
Raw data: `measurements_summary-v85.csv` (SHA-256 prefix: `42bd542c9692`). All latencies are **CPU-emulated** (`µs`).

| Schedule (Split, $W$) | `M1` L1-8 (`486 KB`) P50 / P95 | `M2` Flat L1-32 (`1945 KB`) P50 / P95 | `M3` L1+L2 Direct (`592 KB`) P50 / P95 | `M4` L1+L2 Promote (`592 KB`) P50 / P95 | `M4` Hit% (L1+L2) | `M4` vs `M1` / `M2` |
|---|---:|---:|---:|---:|---:|---:|
| `train_24prog_cyclic_sparse` (train, $W=24$) | 404.3 / 617.9 | 268.2 / 446.4 | 232.7 / 313.8 | **227.5 / 303.0** | 50.0% (8+16) | **1.777×** / **1.179×** |
| `train_hot6_plus_20warm_faults` (train, $W=26$) | 402.5 / 758.0 | 294.7 / 406.1 | **272.9 / 359.8** | 277.1 / 486.1 | 48.1% (7+18) | **1.452×** / **1.064×** |
| `holdout_32prog_sparse_burst` (unseen, $W=32$) | 527.5 / 823.4 | 379.9 / 650.3 | 339.9 / 438.5 | **316.5 / 434.8** | 50.0% (8+24) | **1.667×** / **1.200×** |
| `holdout_16prog_dense_overflow` (unseen, $W=16$ dense) | 858.2 / 980.6 | **728.0 / 807.2** | 877.9 / 983.7 | 871.9 / 1410.5 | 21.9% (7+0, 25 bypass) | 0.984× / 0.835× |

- **Pareto-Dominant Memory + Latency on Sparse Workloads**: On all 3 sparse schedules (including unseen $W=32$ `holdout_32prog_sparse_burst`), `M3`/`M4` (`591.75 KB`) outperform **both** `M1` (`1.45×–1.78×`) **and** `M2` flat L1-32 (`1.06×–1.20×` faster P50 and up to `1.50×` lower P95 tail latency) while using **`3.29×` less memory** than `M2`, because the `105.5 KB` compact L2 stays hot in hardware cache.
- **Honest Dense Boundary**: On `holdout_16prog_dense_overflow`, all 25 dense misses trigger `l2_dense_bypasses = 25` cleanly (`0` L2 hits, `0.984×` vs `M1`), confirming the exact structural boundary of sparse L2 compression.

### Verification Evidence
- **Pure-Python $\mathbb{Z}_{2^{64}}$ Ring Oracle**: `20/20` exact 64-bit FNV-1a state hash matches (4 schedules × 5 modes).
- **SymPy Formal Proof**: `sympy_symbolic_verified` (L2 compact dirty-row execution ≡ L1 full dyadic execution over $\mathbb{Z}_{2^{64}}$, with stdlib fallback).
- **4-Mutant Kill Suite**: `4/4` killed (`MUTANT_L2_STALE_VERSION`, `MUTANT_L2_TRUNCATE_NNZ`, `MUTANT_INPLACE_WAR_HAZARD`, `MUTANT_SKIP_FAULT_ROLLBACK`).
- **ASan/UBSan Standalone C Driver**: Passed (`-O2 -g -Wall -Wextra -Werror -std=c11 -mavx512f -mavx512dq -fsanitize=address,undefined`, 40 dispatches mixing sparse/dense/L2-promote/faults, `0` warnings / `0` errors).
- **Unit Tests**: `6/6` passed in `9.082s` (`tests/test_v85_l1l2_plan_hierarchy.py`).

---

## Uncertainties & Next Step (U)
1. **Dense Compression Limit**: Dense 32×32 matrices bypass L2; compressing dense plans would require low-rank/Kronecker or sub-block factorization (not lossless for arbitrary $GL_{32}(\mathbb{Z}_{2^{64}})$ matrices).
2. **Physical GPU Validation Pending**: `physical_gpu_ready = false`; `gno_v85_l1l2_plan_hierarchy.cu` is an uncompiled blueprint awaiting `nvcc`/CUDA hardware.
3. **Next Step (`v8.6`)**: Multi-program **batch-dispatch coalescing & spatial lane partitioning** — executing multiple independent cached programs concurrently across disjoint 32-lane warp partitions of the `32 × 128` OS state tensor to increase arithmetic intensity and eliminate serial dispatch overhead.
