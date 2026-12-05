# Experiment v5.4 (`GNO-SECTOR`): 64-Byte L2-Sector Dirty Bitmap, Inline-Epoch PackedKV, O(1) Slot-Direct Undo & Structural Policy Search

## Background & Bottlenecks from v5.3 (`GNO-CLINE`)
Empirical profiling of v5.3 (`GNO-CLINE`, PR #17) revealed two primary bottlenecks and one open search-method question:
1. **Execution-Phase Dominance (62–66% of Total Wall Time)**: Even after v5.3's 128-byte cache-line bitmap cut IPC and recovery latency, ~62–66% of total runtime remained inside execution (`exec_p0` + `exec_p1`). Every sparse write touched three separate large arrays (`stamp[]`, `kv[]`, `epoch_stamp[]`), every sparse read/write indexed 8 KiB `dense[]` pointer arrays even when `dense_cnt == 0`, transaction aborts re-hashed keys instead of writing directly to slots, and every ASID reset issued 8–12 KiB of `memset` even when only ~12 pages were touched on `hot_overwrite`.
2. **Remaining False-Positive Hash Probes in 128B Lines**: On `massive_sparse` (~7 writes/page), a dirty 128-byte (16-word) line still contains ~15 clean words, forcing 16 hash lookups per dirty IPC chunk. Halving filter granularity to **64 bytes (8 words)**—matching 2 × 32B GPU L2 memory sectors and x86 64B cache lines—fits in an 8 KiB L1-resident bitmap (`uint64_t sector_dirty_bm[1024]`) and halves remaining false-positive probes.
3. **Multi-Fidelity Search on Expanded Structural Knobs**: v5.3 found that single-fidelity `mo_thompson` Pareto-dominated `mo_mf_ucb_halving` once `skew_mult >= 8` was fixed. v5.4 tests whether adding high-variance structural knobs (`filter_gran` ∈ `{page, 128B-line, 64B-sector}`, `load_factor_pct` ∈ `{40, 55, 70}`) reverses that outcome.

## Architectural Changes in v5.4 (`GNO-SECTOR`)
- **Inline-Epoch `PackedKV54` (16 B, zero extra bytes)**: Replaces v5.3's unused 4-byte `_pad` with `epoch_stamp`, deleting the separate 128 KiB `epoch_stamp[]` array and reducing random L2/L3 cache-line touches per sparse write from 3 arrays to 2.
- **64-Byte (8-Word) GPU L2-Sector Dirty Bitmap (`uint64_t sector_dirty_bm[1024]`, 8 KiB L1-resident)**: Runtime-selectable granularity (`0 = 4 KiB page`, `1 = 128B line`, `2 = 64B sector`). Zero-copy IPC checks 8 bits per 64-word slice (`8 × 8`-word sectors), serving clean 64B sectors directly from `root_pages` with zero hash lookups.
- **Zero-Probe O(1) Slot-Direct Undo & `dense_cnt == 0` L1D Guard**: `pa54_exec_put` returns the immutable hash slot to the transaction undo log so abort rollback writes `kv[slot].val` directly (with an O(1) `dense[pg]` check for mid-transaction page promotion safety). Guarding `dense[pg]` with `dense_cnt != 0` keeps 16 KiB of NULL pointer tables out of L1D on sparse ASIDs.
- **Adaptive Sparse-List Reset (`O(active_pages)` vs `memset`)**: Tracks `touched_pages[]`; when `< 128` pages are touched (`hot_overwrite`, mixed hot ASIDs), resets clear only touched entries instead of 12 KiB of `memset`.

## H — Falsifiable Hypotheses
- **H1 (Execution-Phase & Reset Optimization — Ablation)**: Inline-epoch `PackedKV54` + O(1) slot-direct undo + `dense_cnt == 0` guard + sparse reset (`v54_line128_inline`) speeds up `massive_sparse` total P50 by `>= 1.20x` and `mixed_skew` by `>= 1.08x` vs unmodified v5.3 (`v53_cline_baseline`), with `0` oracle mismatches.
- **H2 (64B L2-Sector Dirty Bitmap)**: Adding `filter_gran = 2` (`v54_sector64_lf55`) achieves `>= 1.40x` total speedup on `massive_sparse` and `>= 1.15x` on `mixed_skew` vs unmodified v5.3, without exceeding `2%` regression on `hot_overwrite`.
- **H3 (Expanded Structural Policy Search)**: On the 9-knob structural search space (`filter_gran × load_factor_pct × ...`), test whether 2-stage multi-fidelity `mo_mf_ucb_halving` outperforms single-fidelity `mo_thompson` and `random` under matched evaluation budget.

## T — Testbed, Protocol & Reproducibility
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores `[0, 1]`, AVX-512, unfixed clock), `physical_gpu_ready = false` (CPU C11 functional/emulation verification only; CUDA kernel `gno_v54_sector_megakernel.cu` emitted for SM70+, not executed on physical GPU hardware).
- **Toolchain**: `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`; verified clean under `-Wall -Wextra -Werror -fsanitize=address,undefined`, exit code `0`), Python `3.11.2`, NumPy `2.1.3`.
- **Independent Reference Oracle**: Pure-Python scalar `eval_ipc_python_oracle` from `experiments.v48.runtime`. All `294 / 294` holdout runs verified bit-exact (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`).
- **Train / Holdout Split**:
  - Search seeds: `2401`, `2402` across 3 search methods (`116` rows in `search-v54.csv`).
  - Unseen Holdout Workloads (`N = 184,320`, `E = 8`, `14` interleaved samples/cand, `294` rows in `measurements-v54.csv`): `massive_sparse_ipc_8ckpt`, `hot_overwrite_ipc_8ckpt`, `mixed_skew_ipc_8ckpt`, interleaved directly against unmodified `GnoV53NativeKernel` (`v53_cline_baseline`).
- **Artifact SHA-256 Prefixes**:
  - `experiments/v54/measurements-v54.csv`: `03f2b3412bca` (`294` rows)
  - `experiments/v54/search-v54.csv`: `c937cf106f66` (`116` rows)
  - `experiments/v54/gno_v54_sector_megakernel.cu`: `b6cc44574354`

## D — Decision Criteria & Measured Results
- **Correctness**: `0 / 294` oracle mismatches (**PASS**). Full repository unit test suite (`tests/test_v43.py`–`tests/test_v54.py`): **`29 / 29` PASS** (`62.685s`). `gcc -Wall -Wextra -Werror -fsanitize=address,undefined`: exit code `0`. All v5.4 runs maintain `alloc(p0/p1/rec) = 0/0/0` and `rehash(exec/rec) = 0/0`.
- **H1 Status**: **PASS** — `v54_line128_inline` beat unmodified `v53_cline_baseline` by **`1.33x`** on `massive_sparse` (`4,907.13 us` vs `6,530.10 us`, `exec` `1.42x` faster, `ckpt` `1.89x` faster) and **`1.13x`** on `mixed_skew` (`3,414.23 us` vs `3,856.10 us`, `ckpt` `2.47x` faster).
- **H2 Status**: **PASS** — `v54_sector64_lf55` beat unmodified `v53_cline_baseline` by **`1.54x`** on `massive_sparse` (`4,231.36 us` vs `6,530.10 us`, **`24.71x`** vs POSIX; `exec` `1.69x`, `ipc` `1.36x`, `rec` `1.27x`) and **`1.20x`** on `mixed_skew` (`3,225.90 us` vs `3,856.10 us`, **`6.84x`** vs POSIX; `exec` `1.24x`, `ipc` `1.21x`, `ckpt` `2.74x`), while remaining within `+1.3%` (`+19.0 us`, `1,493.14 us` vs `1,474.14 us`) on `hot_overwrite` (`search_mo_thompson` achieved `1,467.28 us`, beating v5.3).
- **H3 Status**: **FAIL (Honest Negative Finding — Multi-Fidelity Rank Inversion Confirmed)** — Even on the expanded 9-knob structural space, single-fidelity `mo_thompson` (`69.9 ms`, 32 evals) Pareto-dominated 2-stage `mo_mf_ucb_halving` (`87.5 ms`, 52 evals) in both search time (`-20.1%`) and all 3 unseen holdouts.

### Holdout 1: `massive_sparse_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | vs POSIX / v5.3 | Exec / IPC / Ckpt / Rec (us) | Filter Skips (IPC / Rec) |
|---|---:|---:|---|---|
| `posix_pipe_criu` | 104,539.46 | 1.00x / 0.06x | 42,245.3 / 1,055.2 / 60,521.3 / 690.4 | 0 / 0 |
| `v53_cline_baseline` | 6,530.10 | 16.01x / 1.00x | 4,275.7 / 906.3 / 284.5 / 1,084.0 | 8,680 / 99,021 |
| `v54_line128_inline` | 4,907.13 | 21.30x / 1.33x | 3,008.7 / 807.6 / 150.6 / 920.0 | 8,680 / 99,021 |
| `v54_sector64_lf55` | 4,231.36 | 24.71x / 1.54x | 2,535.2 / 664.8 / 189.6 / 856.1 | 20,539 / 108,050 |
| `search_mo_mf_ucb_halving` | 4,775.94 | 21.89x / 1.37x | 2,866.2 / 933.8 / 114.9 / 862.6 | 8,680 / 99,021 |
| `search_mo_thompson` | 4,192.27 | 24.94x / 1.56x | 2,428.1 / 804.1 / 124.3 / 861.9 | 14,612 / 103,458 |
| `search_random` | 4,078.60 | 25.63x / 1.60x | 2,517.9 / 698.9 / 103.4 / 799.3 | 20,539 / 108,050 |

### Holdout 2: `hot_overwrite_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | vs POSIX / v5.3 | Exec / IPC / Ckpt / Rec (us) | Sparse Resets |
|---|---:|---:|---|---:|
| `posix_pipe_criu` | 2,628.29 | 1.00x / 0.56x | 1,414.9 / 628.9 / 249.5 / 336.3 | 0 |
| `v53_cline_baseline` | 1,474.14 | 1.78x / 1.00x | 1,121.7 / 97.3 / 47.8 / 203.4 | 0 |
| `v54_line128_inline` | 1,489.15 | 1.76x / 0.99x | 1,114.7 / 94.3 / 46.6 / 230.4 | 35 |
| `v54_sector64_lf55` | 1,493.14 | 1.76x / 0.99x | 1,124.2 / 94.2 / 46.0 / 231.7 | 35 |
| `search_mo_mf_ucb_halving` | 1,803.05 | 1.46x / 0.82x | 1,371.7 / 110.9 / 74.1 / 236.6 | 35 |
| `search_mo_thompson` | 1,467.28 | 1.79x / 1.00x | 1,089.4 / 97.2 / 46.6 / 235.9 | 35 |
| `search_random` | 1,479.01 | 1.78x / 1.00x | 1,097.6 / 101.5 / 45.3 / 238.1 | 35 |

### Holdout 3: `mixed_skew_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | vs POSIX / v5.3 | Exec / IPC / Ckpt / Rec (us) | Filter Skips (IPC / Rec) |
|---|---:|---:|---|---|
| `posix_pipe_criu` | 22,079.37 | 1.00x / 0.17x | 9,298.7 / 763.2 / 11,513.8 / 445.3 | 0 / 0 |
| `v53_cline_baseline` | 3,856.10 | 5.73x / 1.00x | 2,445.9 / 595.5 / 185.2 / 644.3 | 4,464 / 20,348 |
| `v54_line128_inline` | 3,414.23 | 6.47x / 1.13x | 2,092.0 / 573.2 / 75.1 / 670.0 | 4,464 / 20,348 |
| `v54_sector64_lf55` | 3,225.90 | 6.84x / 1.20x | 1,979.1 / 492.0 / 67.6 / 654.2 | 11,563 / 24,692 |
| `search_mo_mf_ucb_halving` | 3,596.33 | 6.14x / 1.07x | 2,371.2 / 633.0 / 81.9 / 616.6 | 4,464 / 20,583 |
| `search_mo_thompson` | 3,290.19 | 6.71x / 1.17x | 2,044.7 / 570.8 / 68.0 / 642.1 | 7,999 / 22,716 |
| `search_random` | 3,312.04 | 6.67x / 1.16x | 2,050.9 / 536.5 / 67.7 / 653.2 | 11,563 / 24,692 |

### Policy Search Cost (`search-v54.csv`, 2 seeds combined)
| Method | Total Evals | Cumulative Eval Time (ms) | Selected `filter_gran` (2401 / 2402) |
|---|---:|---:|---|
| `mo_mf_ucb_halving` | 52 | 87.5 | `1 / 1` (missed `2`, picked `promote_thresh=64` on 2401) |
| `mo_thompson` | 32 | 69.9 | `2 / 1` |
| `random` | 32 | 72.2 | `2 / 2` |

## C — Competing Hypotheses, Trade-offs & Honest Negative Findings
1. **Why Multi-Fidelity Low-`N` Screening Failed (Scale-Dependent Rank Inversion)**: Across both v5.3 and v5.4, Stage-0 low-`N` screening (`7,680` ops/regime) mis-ranked scale-dependent OS thresholds (`promote_thresh = 64` and `filter_gran = 1`), causing `mo_mf_ucb_halving` (`87.5 ms`) to lose to single-fidelity `mo_thompson` (`69.9 ms`) on both search cost (`+25.2%`) and all 3 holdouts (`hot_overwrite` `1,803.05 us` vs `1,467.28 us`). For OS memory-hierarchy parameters whose occupancy scales with `N`, single-fidelity evaluation at realistic density (or adaptive scale-invariant proxy metrics) is strictly superior to shrinking `N`.
2. **8 KiB `sector_dirty_bm` vs `hot_overwrite` Recovery (+28 us)**: On `hot_overwrite`, `v54_sector64_lf55` had `rec = 231.7 us` vs `v53_cline_baseline` `203.4 us` (`+28.3 us`, total `+19.0 us` / `+1.3%`) because `sector_dirty_bm[1024]` is 8 KiB vs v5.3's 4 KiB `line_dirty_bm[1024]`, slightly increasing struct stride for `dense_bm`/`page_dirty_bm` in L1D. Putting `page_dirty_bm` and `dense_bm` at the head of `PackedArena54` (hot cache line 0) can reclaim those ~28 us in v5.5.
3. **Host-CPU Emulation vs. Physical GPU**: All timings reflect 2-core `x86_64` CPU emulation (`physical_gpu_ready = false`).

## U — Uncertainties & Unmeasured Metrics
- **Physical GPU Metrics (Unmeasured, `physical_gpu_ready = false`)**: SM occupancy, warp divergence inside `gno_v54_sector_ipc_consume_kernel`, L2 sector coalescing efficiency, HBM3/GDDR6 bandwidth, and power/energy (Watts, J/op) are not measured in this CPU-only sandbox.
- **VM Clock Variance**: Shared VM absolute timings shift between sessions (~10–25%); all v5.3 vs v5.4 comparisons in this experiment were interleaved within the same run against the unmodified `GnoV53NativeKernel`.
