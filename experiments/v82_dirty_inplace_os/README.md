# v8.2 (`GNO-OS-V82-DIRTY-INPLACE`): $O(1)$ Immutable Handle Cache & Dirty-Row Partial In-Place Dyadic Kernel

## Research Metadata
- **Version / Codename**: `v8.2` / `GNO-OS-V82-DIRTY-INPLACE`
- **Hardware / Toolchain**: `x86_64` (AVX-512F/DQ), `gcc (Debian 12.2.0-14+deb12u1) 12.2.0`, `Python 3.11.2`
- **`physical_gpu_ready`**: `false` (CPU-only container; `nvcc` absent. All timings below are CPU-emulated C/AVX-512 measurements, not physical GPU HBM/SM metrics. `gno_v82_dirty_inplace_os.cu` provides the companion register-buffered CUDA blueprint.)
- **Deterministic Seed / Samples**: `seed = 82202612`, `samples = 16` per workload × mode cell (`D = 32`, `B = 128` SoA, `K = 8` steps/tick, `T = 16` or `32` ticks)
- **Measurement CSV SHA-256 Prefix**: `a3f025715958` (`measurements_summary-v82.csv`)

## H / T / D / C / U Scientific Record

### H (Falsifiable Hypothesis)
1. **Stage 1 (`M2_v82_handle_full`)**: In `v8.1`, `8.687 µs` (`75.6%` of `os_sparse_16t_clean`) was spent re-hashing the 64 KiB raw program buffer (`hash_program`) on every epoch even on a cache hit. Replacing per-epoch raw buffer hashing with an $O(1)$ immutable `(prog_id, prog_version)` handle cache key will reduce steady-state `plan_us` from `~8.7 µs` to `< 0.1 µs` while preserving strict cache invalidation on version bumps.
2. **Stage 2 (`M3_v82_dirty_inplace`)**: On sparse OS transitions where $n_{\text{dirty}} < 32$, updating only `dirty_rows[]` into a compact WAR-safe scratch buffer `dirty_tmp[n_dirty][128]` and committing back in-place into `live` eliminates all reads/writes on the $(32 - n_{\text{dirty}})$ identity rows, reducing state-row writes by $32 / n_{\text{dirty}}$ (`8.00×` for 4 dirty rows, `4.00×` for 8 dirty rows) and delivering $\ge 2\times$ additional speedup over `M2` on 4-dirty-row workloads with zero regression on dense (`n_dirty = 32`) workloads.

### T (Verification & Test Protocol)
- **Independent Pure-Python 64-bit Ring Oracle**: `python_oracle_epoch` over $\mathbb{Z}_{2^{64}}$ — **24/24** (6 workloads × 4 modes) bit-exact hash match (`oracle_all_match = true`).
- **Formal Verification (SymPy + stdlib fallback)**: `verify_sympy_dirty_row_invariance` symbolically proves clean-row invariance under $H^4$ and equivalence of WAR-free scratch-buffered dirty-row commit to full-state ping-pong (`sympy_symbolic_4x4_clean_row_invariance_and_war_free_commit_verified`).
- **4-Mutant Kill Suite (4/4 killed)**:
  - `MUTANT_INPLACE_WAR_HAZARD` (proves `dirty_tmp` scratch is mathematically required when dirty rows read each other)
  - `MUTANT_STALE_HANDLE_VERSION` (verifies `prog_version` bump invalidates cached plan)
  - `MUTANT_SKIP_FAULT_ROLLBACK`
  - `MUTANT_BAD_SIMD_LANE`
- **Memory & UB Safety**: Standalone 32-tick C driver compiled with `-O2 -g -Wall -Wextra -Werror -std=c11 -mavx512f -mavx512dq -fsanitize=address,undefined` passed (`ASAN_UBSAN_V82_PASS ref_hash=5fd5956d6e075b25`).
- **Unit Test Suite**: `PYTHONPATH=. python3 -m unittest tests/test_v82_dirty_inplace_os.py -v` — `6/6` tests passed.

### D (Measured CPU-Emulated Data — Median over 16 Samples)

| Workload (Split, $T$, Dirty) | `M0_ref_dense` (µs) | `M1_v81_hash_dyadic` (µs, rows) | `M2_v82_handle_full` (µs) | `M3_v82_dirty_inplace` (µs, rows) | M3 vs M1 / M2 |
|---|---:|---:|---:|---:|---:|
| `os_sparse_16t_clean` (train, 16, 4) | 5133.058 | 11.189 (32) | 2.513 | **0.941** (**4**) | **11.89× / 2.67×** |
| `os_sparse_16t_faults` (train, 16, 4) | 6023.078 | 18.220 (224) | 9.377 | **4.180** (**28**) | **4.36× / 2.24×** |
| `os_dense_16t_faults` (train, 16, 32) | 5196.046 | 136.838 (256) | 127.056 | **126.422** (256) | **1.08× / 1.01×** |
| `holdout_fillin_16t_faults` (unseen, 16, 32) | 5160.843 | 143.418 (1664) | 135.039 | **134.920** (1664) | **1.06× / 1.00×** |
| `holdout_heavy_fault_storm` (unseen, 16, 4) | 5141.556 | 27.451 (480) | 18.758 | **7.208** (**60**) | **3.81× / 2.60×** |
| `holdout_block_diag_32t` (unseen, 32, 8) | 10263.199 | 26.960 (288) | 18.262 | **12.941** (**72**) | **2.08× / 1.41×** |

### C (Conclusion & Ablation Attribution)
- **Both Hypotheses Confirmed Across All 6 Workloads (3 Train + 3 Strictly Unseen Holdout)**:
  - **Stage 1 (`M2` vs `M1`)**: $O(1)$ immutable handle caching cuts steady-state `plan_us` from `8.687 µs` to `0.025 µs` (`347×` reduction), speeding up `os_sparse_16t_clean` `4.45×` and `os_dense_16t_faults` `1.08×`.
  - **Stage 2 (`M3` vs `M2`)**: Dirty-row-only partial in-place updates cut state-row writes `8.00×` on 4-dirty-row workloads (`32 → 4`, `224 → 28`, `480 → 60`) and `4.00×` on 8-dirty-row 32-tick workloads (`288 → 72`), yielding an additional `1.41×–2.67×` speedup over `M2` (`0.941 µs` sub-microsecond 16-tick epoch on `os_sparse_16t_clean`, `11.89×` faster than `v8.1` and `5454.90×` faster than `M0`), with zero regression on dense (`n_dirty = 32`) workloads.

### U (Uncertainties & Next Research Step)
- **Uncertainties**: `physical_gpu_ready = false`; on physical GPU hardware, `gno_v82_dirty_inplace_os.cu` keeps `reg_out[n_dirty]` in per-thread registers rather than DRAM scratch, whose register-pressure crossover vs shared memory requires real GPU profiling.
- **Next Hypothesis (`v8.3`)**: Currently `GnoV82Engine` holds a single cached program slot (`cache`), so multi-tenant OS context switching across $P > 1$ interleaved programs thrashes the cache. Implementing a **direct-mapped / LRU multi-program plan cache** (`N_SLOTS = 8` zero-alloc static slots) with an **adaptive multi-context batch scheduler** should prevent cache thrashing under interleaved multi-program OS workloads.

## Reproduction
```bash
PYTHONPATH=. python3 -m unittest tests/test_v82_dirty_inplace_os.py -v
PYTHONPATH=. python3 -m experiments.v82_dirty_inplace_os.cli
```
