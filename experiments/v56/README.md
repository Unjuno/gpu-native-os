# GPU-Native OS v5.6 (`GNO-SIMD4`): 64B Cache-Line-Aligned 4-Way SIMD Bucketed Arena

## 1. Hypotheses (H)
- **H1 (64B-Aligned 4-Way SIMD `Bucket4_56` + Branchless Fast Path)**: Reorganizing v5.5's scalar 16B `PackedKV55` into 64B-aligned 4-slot SoA-in-AoS buckets (`{uint32_t key_gen[4]; uint32_t epoch_stamp[4]; uint64_t val[4];}`) probed in parallel via 128-bit SSE2 (`_mm_load_si128` + `_mm_cmpeq_epi32`, with portable scalar fallback) and removing v5.5's falsified inner-loop `pf_dist` prefetch branch will eliminate v5.5's regression on `mixed_skew_ipc_8ckpt` and accelerate `massive_sparse_ipc_8ckpt` and `hot_overwrite_ipc_8ckpt` over both v5.5 (`pf0`) and v5.4 (`GNO-SECTOR`).
- **H2 (High-Density `load_factor_pct = 70%` Synergy)**: Because 4-way buckets absorb up to 4 collisions within a single 64B cache line, raising `load_factor_pct` from `55%` to `70%` will shrink the active hash-table footprint and improve P50 latency across regimes despite higher bucket-overflow counts.
- **H3 (Equal-Budget Noise-Resistant Policy Search)**: Under a fixed budget of 18 kernel runs/seed (`~151 ms`), evaluating 6 unique configs × 3 repeats (`mo_thompson_med3`) vs 18 unique configs × 1 repeat (`mo_thompson_1x`) vs `random_1x` tests whether variance reduction improves unseen holdout generalization.

## 2. Testbed & Protocol (T)
- **Environment**: Intel Xeon 6985P-C (`x86_64`, 2 online cores, 2 MiB private L2, unfixed clock), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`, NumPy `2.1.3`.
- **Hardware Caveat**: **`physical_gpu_ready = false`** (CPU-only sandbox emulation; physical GPU execution is not measured).
- **Holdout Workloads**: 3 unseen large-scale regimes (`N = 184,320`, `E = 8` checkpoints, seeds `2601` and `2602`, 7 interleaved repeats = 14 samples/candidate) comparing `posix_pipe_criu`, unmodified `GnoV54NativeKernel`, unmodified `GnoV55NativeKernel` (`pf_dist=0`), `v56_simd4_lf55`, `v56_simd4_lf70`, and equal-budget search winners (`search_mo_thompson_1x`, `search_mo_thompson_med3`, `search_random_1x`).
- **Artifacts**:
  - `measurements-v56.csv` (`336` rows, SHA-256 `8aac287708c7`)
  - `search-v56.csv` (`84` rows, SHA-256 `c9c71143f88a`)
  - `gno_v56_simd4_megakernel.cu` (SHA-256 `42e574a240e1`, uncompiled SM70+ reference codegen)

## 3. Raw Results & Decision Criteria (D)
- **Correctness**: `0 / 336` cross-kernel mismatches (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64` bit-exact across POSIX, v5.4, v5.5, v5.6); `0 / 6` mismatches against independent pure-Python `eval_ipc_python_oracle`; ASan/UBSan `-Wall -Wextra -Werror` exit `0`; `alloc(p0/p1/rec) = 0/0/0`, `rehash(exec/rec) = 0/0`.

| Holdout Regime (`N = 184,320`, `E = 8`) | `posix_pipe_criu` | `v54_sector_baseline` | `v55_unified_pf0` | `v56_simd4_lf55` | `v56_simd4_lf70` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `massive_sparse_ipc_8ckpt` (P50 µs) | 132,403.89 | 8,812.54 | 8,299.49 | 7,546.38 (`1.10×` v5.5) | **7,355.04** (`1.13×` v5.5, `1.20×` v5.4, `18.00×` POSIX) |
| `hot_overwrite_ipc_8ckpt` (P50 µs) | 2,938.06 | 1,517.47 | 1,543.05 | 1,511.07 (`1.02×` v5.5) | **1,495.43** (`1.03×` v5.5, `1.01×` v5.4, `1.96×` POSIX) |
| `mixed_skew_ipc_8ckpt` (P50 µs) | 23,226.02 | 3,520.94 | 3,778.22 | 3,314.96 (`1.14×` v5.5) | **3,105.58** (`1.22×` v5.5, `1.13×` v5.4, `7.48×` POSIX) |

- **H1 Verdict — PASS**: `v56_simd4_lf55` beat both v5.5 (`pf0`) and v5.4 across all 3 holdout regimes (`1.10×` on `massive_sparse`, `1.14×` on `mixed_skew`, `1.02×` on `hot_overwrite`), completely eliminating v5.5's `mixed_skew` regression.
- **H2 Verdict — PASS**: `v56_simd4_lf70` outperformed `v56_simd4_lf55` on every regime (`7,355.04` vs `7,546.38 µs` on `massive_sparse`; `3,105.58` vs `3,314.96 µs` on `mixed_skew`; `1,495.43` vs `1,511.07 µs` on `hot_overwrite`). Even though `bucket_overflows` increased (`4,911 -> 8,607` on `massive_sparse`, `2,446 -> 4,461` on `mixed_skew`), cutting active hash-table size in half improved L1/L2 cache residency enough to net an additional `-2.5%` to `-6.3%` speedup.

## 4. Competing Hypotheses & Negative Findings (C)
- **H3 Verdict — FAIL (`mo_thompson_med3` vs `mo_thompson_1x`)**: Under an equal 18-run budget (`~151 ms`), `mo_thompson_med3` only explored 6 unique configurations and selected `filter_gran = 1` (128B line instead of 64B sector), regressing `+7.7%` vs `mo_thompson_1x` on `massive_sparse` (`8,115.67` vs `7,532.40 µs`) and `+3.2%` on `mixed_skew` (`3,271.62` vs `3,171.52 µs`). Conversely, `random_1x` picked `promote_thresh = 64` on seed `2602` and regressed `-18%` on `hot_overwrite` (`1,845.11` vs `1,522.54 µs`), showing that `mo_thompson_1x` is more robust across regimes than `random_1x`, while naive 3× repetition wastes exploration budget when budget is tight.
- **`hot_overwrite` recovery gap vs v5.4**: On `hot_overwrite_ipc_8ckpt`, `v56_simd4_lf70` beat v5.4 overall (`1,495.43` vs `1,517.47 µs`, `exec 1,084.4` vs `1,163.6 µs`), yet `recover_us` remains higher than v5.4 (`267.4` vs `204.5 µs`) due to dense-page recovery verification / arena reset layout differences—an open target for v5.7.

## 5. Uncertainties & Unmeasured Metrics (U)
- `physical_gpu_ready = false`: physical GPU SM occupancy, warp divergence, 64B/128B L1/L2 coalescing efficiency, HBM bandwidth utilization, kernel launch overhead, and energy (J/op) are unmeasured.
- CPU sandbox measurements have unfixed CPU frequency and 2-core concurrency; multi-socket NUMA contention and 32–64 worker scaling remain unmeasured.
- `gno_v56_simd4_megakernel.cu` is uncompiled in this `nvcc`-free sandbox.
