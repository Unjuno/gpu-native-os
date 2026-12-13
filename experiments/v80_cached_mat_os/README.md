# v8.0 (`GNO-OS-V8-CACHED-MAT`): Zero-Alloc Content-Addressed Plan Cache & $O(\log L)$ Modular Matrix Powering

## Research Metadata
- **Version / Codename**: `v8.0` / `GNO-OS-V8-CACHED-MAT`
- **Hardware / Toolchain**: `x86_64` (AVX-512F/DQ), `gcc (Debian 12.2.0-14+deb12u1) 12.2.0`, `Python 3.11.2`
- **`physical_gpu_ready`**: `false` (CPU-only container; `nvcc` absent. All timings below are CPU-emulated C/AVX-512 measurements, not physical GPU HBM/SM metrics. `gno_v80_cached_mat_os.cu` provides the companion CUDA/warp-level reference design.)
- **Deterministic Seed / Samples**: `seed = 80202612`, `samples = 16` per workload × mode cell (`D = 32`, `B = 128` SoA, `K = 8` steps/tick, `T = 16` ticks/epoch)
- **Measurement CSV SHA-256 Prefix**: `386b164cf020` (`measurements_summary-v80.csv`)

## H / T / D / C / U Scientific Record

### H (Falsifiable Hypothesis)
1. In `v7.9` (`GNO-SPARSE-MAT-CKPT`), per-tick affine composition and CSR planning (`~17–43 µs/tick`) dominates multi-tick OS epochs when the same matrix-ISA program executes repeatedly across ticks. Caching the compiled plan in a zero-allocation, content-addressed 64-bit FNV-1a program-hash slot (`M2_v80_cached_plan_16t`) will reduce per-epoch plan compilation from `16` to `1` cold (`0` steady-state) with `0` heap allocations and achieve $\ge 2.5\times$ speedup over `M1_v79_replan_16t`.
2. Over fault-free tick segments of length $L$, exact $O(\log L)$ binary exponentiation $(M_{\text{tick}}, c_{\text{tick}})^L \pmod{2^{64}}$ (`M3_v80_power_skip_16t`) will preserve bit-exact 64-bit modular semantics while cutting executed NNZ and checkpoint traffic, with a falsifiable crossover where short segments on ultra-sparse matrices incur `affine_power` overhead that can exceed direct cached sparse execution (`M2`).

### T (Verification & Test Protocol)
- **Independent Pure-Python 64-bit Ring Oracle**: `python_oracle_epoch` executes step-by-step exact arithmetic over $\mathbb{Z}_{2^{64}}$ with exact fault rollback on contexts `{3, 19, 64, 111}`. Result: **16/16** workload × mode cells match bit-for-bit (`oracle_all_match = true`).
- **Formal Verification (SymPy + stdlib fallback)**: `verify_sympy_power_associativity` symbolically verifies homogeneous block matrix power associativity $H^5 = (H^2)^2 H = H^3 H^2$ and state-vector action equivalence (`sympy_symbolic_3x3_homogeneous_pow5_verified`).
- **4-Mutant Kill Suite (4/4 killed)**:
  - `MUTANT_BAD_POW_EXP`: killed (drops 1 tick from segment exponent $L$)
  - `MUTANT_STALE_CACHE_KEY`: killed (warm cache with Program A, run Program B ignoring hash mismatch)
  - `MUTANT_SKIP_FAULT_ROLLBACK`: killed (skips dirty-row rollback on faulting tick)
  - `MUTANT_BAD_SIMD_LANE`: killed (flips bit 0 on SoA lane 7)
- **Memory & UB Safety**: Standalone C driver compiled with `-O2 -g -Wall -Wextra -Werror -std=c11 -mavx512f -mavx512dq -fsanitize=address,undefined` passed cleanly (`ASAN_UBSAN_PASS ref_hash=5e1136d02225e925`).
- **Unit Test Suite**: `PYTHONPATH=. python3 -m unittest tests/test_v80_cached_mat_os.py -v` — `6/6` tests passed.

### D (Measured CPU-Emulated Data — Median over 16 Samples)

| Workload (Split) | Mode | Plan (µs) | Exec (µs) | Total (µs) | Plans (Cold/Steady) | Ckpt (B) | NNZ Exec | vs M0 | vs M1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `os_sparse_16t_clean` (train) | `M0_ref_dense_16t` | 0.000 | 11262.001 | 11262.001 | 0 / 0 | 524,288 | 131,072 | 1.00× | 0.03× |
| `os_sparse_16t_clean` (train) | `M1_v79_replan_16t` | 268.875 | 21.106 | 289.604 | 16 / 16 | 65,600 | 704 | 38.89× | 1.00× |
| `os_sparse_16t_clean` (train) | `M2_v80_cached_plan_16t` | 8.690 | 20.085 | 28.771 | 1 / 0 | 65,600 | 704 | 391.44× | 10.07× |
| `os_sparse_16t_clean` (train) | `M3_v80_power_skip_16t` | 8.704 | 10.468 | 19.167 | 1 / 0 | 0 | 44 | 587.57× | 15.11× |
| `os_sparse_16t_faults` (train) | `M0_ref_dense_16t` | 0.000 | 5181.773 | 5181.773 | 0 / 0 | 524,288 | 131,072 | 1.00× | 0.06× |
| `os_sparse_16t_faults` (train) | `M1_v79_replan_16t` | 265.397 | 20.980 | 286.018 | 16 / 16 | 65,600 | 704 | 18.12× | 1.00× |
| `os_sparse_16t_faults` (train) | `M2_v80_cached_plan_16t` | 8.705 | 20.159 | 28.878 | 1 / 0 | 65,600 | 704 | 179.44× | 9.90× |
| `os_sparse_16t_faults` (train) | `M3_v80_power_skip_16t` | 8.693 | 23.333 | 32.103 | 1 / 0 | 8,200 | 220 | 161.41× | 8.91× |
| `os_dense_16t_faults` (train) | `M0_ref_dense_16t` | 0.000 | 11339.447 | 11339.447 | 0 / 0 | 524,288 | 131,072 | 1.00× | 0.14× |
| `os_dense_16t_faults` (train) | `M1_v79_replan_16t` | 682.462 | 271.488 | 1625.240 | 16 / 16 | 524,352 | 16,384 | 6.98× | 1.00× |
| `os_dense_16t_faults` (train) | `M2_v80_cached_plan_16t` | 8.715 | 270.392 | 279.091 | 1 / 0 | 524,352 | 16,384 | 40.63× | 5.82× |
| `os_dense_16t_faults` (train) | `M3_v80_power_skip_16t` | 8.710 | 138.371 | 147.088 | 1 / 0 | 65,544 | 5,120 | 77.09× | 11.05× |
| `holdout_fillin_16t_faults` (unseen) | `M0_ref_dense_16t` | 0.000 | 11288.917 | 11288.917 | 0 / 0 | 524,288 | 131,072 | 1.00× | 0.05× |
| `holdout_fillin_16t_faults` (unseen) | `M1_v79_replan_16t` | 339.970 | 211.169 | 551.212 | 16 / 16 | 524,352 | 8,192 | 20.48× | 1.00× |
| `holdout_fillin_16t_faults` (unseen) | `M2_v80_cached_plan_16t` | 8.715 | 205.960 | 214.829 | 1 / 0 | 524,352 | 8,192 | 52.55× | 2.57× |
| `holdout_fillin_16t_faults` (unseen) | `M3_v80_power_skip_16t` | 8.714 | 166.286 | 175.059 | 1 / 0 | 98,316 | 5,632 | 64.49× | 3.15× |

### C (Conclusion & Honest Crossover Analysis)
- **Plan Cache Wins Everywhere**: `M2_v80_cached_plan_16t` delivers `2.57×–10.07×` speedup over `M1_v79_replan_16t` (`40.63×–391.44×` over `M0_ref_dense_16t`) across all 4 workloads, including the unseen fill-in holdout, with `0` heap allocations and `0` steady-state plan compilations.
- **Power-Skip Wins on Long Clean Segments, Dense Mixing, and Unseen Fill-in — with a Real Crossover on Ultra-Sparse Short Segments**:
  - On `os_sparse_16t_clean` ($L=16$), `M3` reaches `19.167 µs` (`15.11×` vs `M1`, `587.57×` vs `M0`, `0 B` ckpt, `44` NNZ).
  - On `os_dense_16t_faults` and unseen `holdout_fillin_16t_faults`, `M3` beats `M2` (`147.088 µs` vs `279.091 µs`, and `175.059 µs` vs `214.829 µs`) while cutting checkpoint bytes `8.00×` and `5.33×` respectively.
  - **Negative / Crossover Finding (`os_sparse_16t_faults`)**: When an ultra-sparse 4-dirty-row matrix is split into 3 short fault-free segments (`L = 5, 5, 4`), `M3` (`32.103 µs`) is `11.2%` slower than `M2` (`28.878 µs`) because three dense $32 \times 32$ `affine_power` calls cost more than the `~10 µs` of sparse CSR execution saved, even though `M3` still cuts checkpoint traffic `8.00×` (`65,600 B → 8,200 B`).

### U (Uncertainties & Next Research Step)
- **Uncertainties**: `physical_gpu_ready = false`; warp-level shared-memory reuse and HBM traffic of `gno_v80_cached_mat_os.cu` remain unmeasured on real GPU silicon. Also, `M3` currently recomputes `(M, c)^L` per segment rather than caching common power exponents $L \in \{2, 4, 8, 16\}$ or gating `M3` vs `M2` by `(nnz, segment_length)`.
- **Next Hypothesis (`v8.1`)**: A **power-table-cached + cost-gated sparse/power router** that caches binary powers $(M, c)^{2^k}$ inside `CachedPlan` (eliminating per-segment dense squaring) and routes short ultra-sparse segments to `M2` should strictly dominate both `M2` and `M3` on all 4 workloads including `os_sparse_16t_faults`.

## Reproduction
```bash
PYTHONPATH=. python3 -m unittest tests/test_v80_cached_mat_os.py -v
PYTHONPATH=. python3 -m experiments.v80_cached_mat_os.cli
```
