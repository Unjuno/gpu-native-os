# Experiment v5.3 (`GNO-CLINE`): 128-Byte Cache-Line Dirty Bitmap Filtering & Combined-Clean Recovery Fast-Path

## Background & Bottlenecks from v5.2 (`GNO-ZERO`)
Empirical profiling of v5.2 (`GNO-ZERO`, PR #16) identified three remaining bottlenecks:
1. **Sparse Hash-Table Probe Storm in Zero-Copy IPC & Recovery**: On `massive_sparse_ipc_8ckpt`, `page_dirty_bm` marked ~99.9% of 4 KiB pages dirty (~7 writes/page across 1,024 pages), forcing 64 hash lookups per 64-word IPC slice (`ipc_us = 2,068.1 us`) and 4–8 hash lookups per page in recovery verification (`recover_us = 2,118.7 us`), even though ~80% of 128-byte (16-word) cache lines on dirty pages were completely clean.
2. **Hot-Overwrite Recovery Overhead**: v5.2's recovery loop probed 8 KiB `arena->dense[]` and `parent_pa->dense[]` pointer arrays across all 1,024 pages even when ~980 pages were untouched in both child and parent (`hot_overwrite` `recover_us = 536.9 us`).
3. **Multi-Fidelity Search Wall-Clock Overhead**: v5.2's `mo_mf_minimax_thompson` spent `174.6 ms` (`1.51x` more than `mo_thompson`), motivating a wall-clock-matched comparison (`mo_mf_ucb_halving` vs `mo_thompson` vs `random`).

## Architectural Changes in v5.3 (`GNO-CLINE`)
- **128-Byte (16-Word) Cache-Line Dirty Bitmap (`uint32_t line_dirty_bm[1024]`, 4 KiB L1-Resident)**: Matches the GPU 128B L1/L2 cache line & warp-coalesced transaction width (`16 x 8B` words). Zero-copy IPC slice consumption checks 4 bits per 64-word slice and serves clean 16-word chunks straight from `root_pages` with zero hash lookups; sparse reads and recovery verification likewise filter out clean 128B lines before probing the hash table.
- **128-Byte Combined-Clean Page Fast-Path (`dense_bm[16] | page_dirty_bm[16]`)**: During crash recovery verification, 64 pages are tested at once via `arena->dense_bm | arena->page_dirty_bm | parent_pa->dense_bm | parent_pa->page_dirty_bm`, bypassing `dense[]` pointer arrays and hash tables entirely for clean 64-page blocks.
- **Wall-Clock-Matched UCB Successive Halving (`mo_mf_ucb_halving`)**: 2-stage screening (`s0_tri_11k` 12 trials -> `s1_full` 4 survivors x 2 repeats) evaluated against `mo_thompson` (12 full evals), `random` (12 full evals), and `mo_mf_raw_thompson` (`skew_mult = 0` control).

## H — Falsifiable Hypotheses
- **H1 (128B Cache-Line Filtering on Sparse & Mixed Workloads)**: Adding `line_dirty_bm[1024]` to the all-phase zero-alloc kernel speeds up `massive_sparse_ipc_8ckpt` total P50 by `>= 1.15x`, IPC P50 by `>= 1.35x`, and recovery P50 by `>= 1.20x` relative to `v52_zero_pagebm`, while also improving `mixed_skew_ipc_8ckpt`, with `0` bit-exact oracle mismatches against `eval_ipc_python_oracle`.
- **H2 (Combined-Clean Recovery on Hot-Overwrite)**: Adding 128B `dense_bm[16]` combined-clean block skipping reduces `hot_overwrite_ipc_8ckpt` recovery P50 by `>= 10%` relative to `v52_zero_pagebm` without regressing total P50.
- **H3 (Wall-Clock-Matched Search Comparison)**: Under matched evaluation budget (`~100–125 ms`), `mo_mf_ucb_halving` outperforms `mo_mf_raw_thompson` (`skew_mult = 0`) by `>= 1.50x` on `massive_sparse` and `mixed_skew`, and we test whether it outperforms single-fidelity `mo_thompson` and `random`.

## T — Testbed, Protocol & Reproducibility
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores `[0, 1]`, AVX-512, unfixed clock), `physical_gpu_ready = false` (CPU C11 functional/emulation verification only; CUDA kernel `gno_v53_cline_megakernel.cu` emitted for SM70+, not executed on physical GPU hardware).
- **Toolchain**: `gcc 12.2.0` (`-O2 -std=c11 -pthread`; verified clean under `-Wall -Wextra -Werror -fsanitize=address,undefined`), Python `3.11.2`, NumPy `2.1.3`.
- **Independent Reference Oracle**: Pure-Python scalar `eval_ipc_python_oracle` from `experiments.v48.runtime`. All `294 / 294` holdout runs verified bit-exact (`read_xor`, `ipc_xor`, `recovered_xor`).
- **Train / Holdout Split**:
  - Search seeds: `2301`, `2302` across 4 search methods (`128` rows in `search-v53.csv`).
  - Unseen Holdout Workloads (`N = 184,320`, `E = 8`, `14` interleaved samples/cand, `294` rows in `measurements-v53.csv`): `massive_sparse_ipc_8ckpt`, `hot_overwrite_ipc_8ckpt`, `mixed_skew_ipc_8ckpt`.
- **Artifact SHA-256 Prefixes**:
  - `experiments/v53/measurements-v53.csv`: `40b3fb032162` (`294` rows)
  - `experiments/v53/search-v53.csv`: `f9205e8412e6` (`128` rows)
  - `experiments/v53/gno_v53_cline_megakernel.cu`: `c67f91085ff8`

## D — Decision Criteria & Measured Results
- **Correctness**: `0 / 294` oracle mismatches (**PASS**). Full repository unit test suite (`tests/test_v43.py`–`tests/test_v53.py`): `26 / 26` PASS. `gcc -Wall -Wextra -Werror -fsanitize=address,undefined`: exit code `0`.
- **H1 Status**: **PASS** — On `massive_sparse_ipc_8ckpt`, `v53_cline_p16_sk12` achieves **`1.21x`** total speedup (`8,952.24 us` vs `10,822.66 us`), **`1.49x`** faster zero-copy IPC (`1,388.2 us` vs `2,068.1 us`, skipping `8,656` 128B chunks), and **`1.26x`** faster recovery (`1,676.3 us` vs `2,118.7 us`, skipping `99,126` hash probes). On `mixed_skew_ipc_8ckpt`, it achieves **`1.07x`** total speedup (`6,339.75 us` vs `6,782.18 us`), **`1.30x`** faster IPC (`975.1 us` vs `1,268.8 us`, `4,443` chunks skipped), and **`1.17x`** faster recovery (`1,114.6 us` vs `1,298.6 us`, `20,421` probes skipped).
- **H2 Status**: **PASS** — On `hot_overwrite_ipc_8ckpt`, `v53_cline_p16_sk12` reduced recovery P50 by **`11.7%`** (`473.9 us` vs `536.9 us`, `-63.0 us`) and total P50 by **`2.3%`** (`2,065.30 us` vs `2,114.67 us`), beating v5.2 across all 3 holdout regimes.
- **H3 Status**: **PARTIAL (Honest Negative Finding on Multi-Fidelity vs. Single-Fidelity)** — `mo_mf_ucb_halving` beat `mo_mf_raw_thompson` by `1.64x` on `massive_sparse` and `1.57x` on `mixed_skew`, but did **not** beat single-fidelity `mo_thompson` (`105.1 ms` search cost vs `124.7 ms`), which matched or outperformed it across all 3 regimes.

### Holdout 1: `massive_sparse_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | Speedup vs POSIX | IPC / Ckpt / Rec (us) | CLine Skips (IPC / Rec) |
|---|---:|---:|---|---|
| `posix_pipe_criu` | 135,022.39 | 1.00x | 1,464.9 / 75,026.9 / 943.0 | 0 / 0 |
| `v52_zero_pagebm` | 10,822.66 | 12.48x | 2,068.1 / 378.5 / 2,118.7 | 0 / 0 |
| `v53_cline_p16_sk12` | 8,952.24 | 15.08x | 1,388.2 / 353.3 / 1,676.3 | 8,656 / 99,126 |
| `search_mo_mf_ucb_halving` | 8,988.24 | 15.02x | 1,462.4 / 339.5 / 1,621.1 | 8,656 / 99,126 |
| `search_mo_mf_raw_thompson` | 14,773.19 | 9.14x | 1,372.1 / 363.6 / 2,995.5 | 7,450 / 90,300 (`prom=1216/590`) |
| `search_mo_thompson` | 8,907.55 | 15.16x | 1,465.9 / 338.5 / 1,606.2 | 8,656 / 99,126 |
| `search_random` | 8,904.55 | 15.16x | 1,420.0 / 317.6 / 1,593.0 | 8,656 / 99,126 |

### Holdout 2: `hot_overwrite_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | Speedup vs POSIX | IPC / Ckpt / Rec (us) | CLine Skips (IPC / Rec) |
|---|---:|---:|---|---|
| `posix_pipe_criu` | 3,588.50 | 1.00x | 844.7 / 293.1 / 515.9 | 0 / 0 |
| `v52_zero_pagebm` | 2,114.67 | 1.70x | 178.6 / 63.5 / 536.9 | 0 / 0 |
| `v53_cline_p16_sk12` | 2,065.30 | 1.74x | 174.5 / 59.9 / 473.9 | 0 / 0 |
| `search_mo_mf_ucb_halving` | 2,187.11 | 1.64x | 192.2 / 68.6 / 446.6 | 0 / 203 |
| `search_mo_mf_raw_thompson` | 2,351.53 | 1.53x | 190.1 / 99.7 / 426.8 | 0 / 208 |
| `search_mo_thompson` | 2,073.37 | 1.73x | 186.9 / 67.0 / 443.9 | 0 / 0 |
| `search_random` | 2,072.31 | 1.73x | 172.0 / 64.3 / 444.9 | 0 / 203 |

### Holdout 3: `mixed_skew_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | Speedup vs POSIX | IPC / Ckpt / Rec (us) | CLine Skips (IPC / Rec) |
|---|---:|---:|---|---|
| `posix_pipe_criu` | 29,301.74 | 1.00x | 1,038.2 / 14,357.0 / 620.9 | 0 / 0 |
| `v52_zero_pagebm` | 6,782.18 | 4.32x | 1,268.8 / 220.3 / 1,298.6 | 0 / 0 |
| `v53_cline_p16_sk12` | 6,339.75 | 4.62x | 975.1 / 168.2 / 1,114.6 | 4,443 / 20,421 |
| `search_mo_mf_ucb_halving` | 6,372.96 | 4.60x | 1,008.2 / 172.5 / 1,132.7 | 4,443 / 20,655 |
| `search_mo_mf_raw_thompson` | 9,977.68 | 2.94x | 907.5 / 250.6 / 1,840.5 | 3,430 / 14,231 (`prom=1562/1078`) |
| `search_mo_thompson` | 6,391.74 | 4.58x | 1,043.7 / 211.0 / 1,165.3 | 4,443 / 20,421 |
| `search_random` | 6,372.56 | 4.60x | 1,010.8 / 203.4 / 1,050.9 | 4,443 / 20,655 |

### Policy Search Cost (`search-v53.csv`, 2 seeds combined)
| Method | Total Evals | Cumulative Eval Time (ms) |
|---|---:|---:|
| `mo_mf_ucb_halving` | 40 | 124.7 |
| `mo_mf_raw_thompson` | 40 | 100.0 |
| `mo_thompson` | 24 | 105.1 |
| `random` | 24 | 104.8 |

## C — Competing Hypotheses, Trade-offs & Honest Negative Findings
1. **Single-Fidelity `mo_thompson` Pareto-Dominates Multi-Fidelity `mo_mf_ucb_halving`**: Once the `skew_mult >= 8` safety floor is enforced, single-fidelity `mo_thompson` (`105.1 ms`) used `15.7%` less search time than `mo_mf_ucb_halving` (`124.7 ms`) while matching or beating it on all 3 holdouts (`hot_overwrite` `2,073.37 us` vs `2,187.11 us`, because Stage-0 low-fidelity `3,840`-op screening introduced selection noise on `pre_promote_rec`). Future search cycles should either use single-fidelity `mo_thompson` directly or expand the search space to high-variance structural choices (e.g., cache-line filter granularity, hash-table load factor, warp batching) where multi-fidelity screening pays off.
2. **4 KiB Reset Cost**: `memset(a->line_dirty_bm, 0, 4096)` adds a fixed 4 KiB clear per ASID reset; on `hot_overwrite` this was more than offset by the `-63.0 us` combined-clean recovery gain, though on ultra-short micro-transactions (`N < 1,000`), a dirty-page list clearing only touched `line_dirty_bm[pg]` entries would avoid touching 4 KiB.
3. **Host-CPU Emulation vs. Physical GPU**: All timings reflect 2-core `x86_64` CPU emulation (`physical_gpu_ready = false`).

## U — Uncertainties & Unmeasured Metrics
- **Physical GPU Metrics (Unmeasured, `physical_gpu_ready = false`)**: Warp divergence inside `gno_v53_cline_ipc_consume_kernel`, SM occupancy, HBM3/GDDR6 bandwidth, and power/energy (Watts, J/op) are not measured in this environment.
- **VM Clock Variance**: Notice that across v5.2 and v5.3 runs on the shared VM, absolute baseline timings vary by ~10–15% between runs (`posix_pipe_criu` `125.9 ms` in v5.2 vs `135.0 ms` in v5.3); all head-to-head comparisons (`v52_zero_pagebm` vs `v53_cline_p16_sk12`) are therefore interleaved within the same run.
