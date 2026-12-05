# Experiment v5.5 (`GNO-BATCH`): Unified 1-Cache-Line `key_gen` PackedKV, Hot-Header Arena & Batch Software Prefetching Ablation

## Background & Bottlenecks from v5.4 (`GNO-SECTOR`)
Empirical profiling of v5.4 (`GNO-SECTOR`, PR #18) showed that execution (`exec_us`) still accounted for 60–75% of total runtime, while each sparse write and recovery insert still touched two separate arrays (`stamp[]` 128 KiB + `kv[]` 512 KiB). In addition, v5.4's 8 KiB `sector_dirty_bm[1024]` slightly increased `hot_overwrite` recovery latency (`+28 us` vs v5.3).

## Architectural Changes in v5.5 (`GNO-BATCH`)
- **Unified 1-Cache-Line `key_gen` `PackedKV55` (16 B = `{key_gen, epoch_stamp, val}`)**: Because `raw_key` uses 19 bits (`1,024 pages × 512 words`), packing a 13-bit generation tag (`1..8191`) into bits 19..31 of `key_gen` completely deletes the separate 128 KiB `stamp[]` array (saving another 896 KiB across 7 persistent arenas; 1.75 MiB total eliminated since v5.3). Every sparse write, recovery insert, and hash probe touches a single 16-byte entry (mapping to one coalesced `LDG.E.128` on SM70+ GPUs).
- **Hot-Header `PackedArena55` Layout**: Places `kv`, `gen_hi`, `active_mask`, `hfn`, `dense_cnt`, `page_dirty_bm[16]`, and `dense_bm[16]` in the first 320 bytes (5 cache lines) ahead of the 8 KiB `sector_dirty_bm[1024]`.
- **Transaction-Batch Lookahead Prefetching (`pf_dist` ∈ `{0, 4, 8, 12}`)**: Prefetches `kv[slot]` or `root_pages[pg][off]` `pf_dist` ops ahead inside 64-op transaction batches and recovery replay, directly ablated against `pf_dist = 0`.
- **Single-Fidelity Policy Search (`mo_thompson` vs `mo_ucb` vs `random`)**: Retires low-`N` multi-fidelity screening (falsified in v5.3/v5.4) and evaluates `pf_dist × filter_gran × load_factor_pct × ...` at equal 16-eval single-fidelity budgets.

## H — Falsifiable Hypotheses
- **H1 (Unified 1-Cache-Line `key_gen` + Hot-Header Layout, `pf_dist = 0`)**: `v55_unified_pf0` improves `massive_sparse` total P50 by `>= 1.08x` and improves `hot_overwrite` total P50 vs unmodified v5.4 (`v54_sector_baseline`), with `0` oracle mismatches.
- **H2 (Batch Software Prefetching, `pf_dist = 8`)**: `v55_unified_pf8` further improves `massive_sparse` and `mixed_skew` latency relative to `v55_unified_pf0`.
- **H3 (Single-Fidelity Policy Search Comparison)**: Compare `mo_thompson`, `mo_ucb`, and `random` under equal 16-eval budgets on the 10-knob structural space.

## T — Testbed, Protocol & Reproducibility
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores `[0, 1]`, AVX-512, unfixed clock), `physical_gpu_ready = false` (CPU C11 functional/emulation verification only; CUDA kernel `gno_v55_batch_megakernel.cu` emitted for SM70+, not executed on physical GPU hardware).
- **Toolchain**: `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`; verified clean under `-Wall -Wextra -Werror -fsanitize=address,undefined`, exit code `0`), Python `3.11.2`, NumPy `2.1.3`.
- **Independent Reference Oracle**: Pure-Python scalar `eval_ipc_python_oracle` from `experiments.v48.runtime`. All `294 / 294` holdout runs verified bit-exact.
- **Train / Holdout Split**:
  - Search seeds: `2501`, `2502` across 3 single-fidelity search methods (`96` rows in `search-v55.csv`).
  - Unseen Holdout Workloads (`N = 184,320`, `E = 8`, `14` interleaved samples/cand, `294` rows in `measurements-v55.csv`), interleaved directly against unmodified `GnoV54NativeKernel` (`v54_sector_baseline`).
- **Artifact SHA-256 Prefixes**:
  - `experiments/v55/measurements-v55.csv`: `524e88bb074a` (`294` rows)
  - `experiments/v55/search-v55.csv`: `f51c7fcf2b1a` (`96` rows)
  - `experiments/v55/gno_v55_batch_megakernel.cu`: `04541a402f15`

## D — Decision Criteria & Measured Results
- **Correctness**: `0 / 294` oracle mismatches (**PASS**). Full repository unit test suite (`tests/test_v43.py`–`tests/test_v55.py`): **`32 / 32` PASS**. `gcc -Wall -Wextra -Werror -fsanitize=address,undefined`: exit code `0`. All v5.5 runs maintain `alloc(p0/p1/rec) = 0/0/0` and `rehash(exec/rec) = 0/0`.
- **H1 Status**: **PASS** — `v55_unified_pf0` beat unmodified `v54_sector_baseline` by **`1.09x`** (`-8.3%`) on `massive_sparse` (`7,833.61 us` vs `8,539.67 us`; `exec` `-10.6%`, `ckpt` `-20.0%`) and by **`1.06x`** (`-5.3%`) on `hot_overwrite` (`1,942.69 us` vs `2,051.16 us`; `exec` `-8.8%`). On `mixed_skew`, `ckpt` dropped `-29.8%` (`105.3` vs `150.1 us`) while total P50 was `+2.9%` (`6,369.46` vs `6,187.96 us`).
- **H2 Status**: **FAIL (Honest Negative Finding — Software Prefetching Hurts Inside L2-Resident Arenas)** — `v55_unified_pf8` was **`+9.2%` slower** than `v55_unified_pf0` on `massive_sparse` (`8,558.21 us` vs `7,833.61 us`), `+0.9%` slower on `mixed_skew`, and `+0.6%` slower on `hot_overwrite`.
- **H3 Status**: **UNCERTAIN / MIXED** — All three single-fidelity search methods had nearly identical search cost (`126.7–128.6 ms`, 32 evals). Because `pf_dist` noise on the smaller `19.2k` search triad caused `mo_thompson` and `mo_ucb` to pick `pf_dist = 4..12`, `v55_unified_pf0` (`pf_dist = 0`) outperformed all three search-selected configs on `massive_sparse` (`7,833.61 us` vs `8,450–8,900 us`).

### Holdout 1: `massive_sparse_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | vs POSIX / v5.4 | Exec / IPC / Ckpt / Rec (us) |
|---|---:|---:|---|
| `posix_pipe_criu` | 98,317.46 | 1.00x / 0.09x | 42,913.7 / 1,083.9 / 54,103.4 / 584.3 |
| `v54_sector_baseline` | 8,539.67 | 11.51x / 1.00x | 5,572.9 / 1,217.8 / 221.5 / 1,502.3 |
| `v55_unified_pf0` | **7,833.61** | **12.55x / 1.09x** | **4,982.1** / 1,235.6 / **177.2** / **1,483.0** |
| `v55_unified_pf8` | 8,558.21 | 11.49x / 1.00x | 5,568.8 / 1,287.7 / 183.2 / 1,580.8 |
| `search_mo_thompson` | 8,900.51 | 11.05x / 0.96x | 5,602.0 / 1,417.1 / 172.1 / 1,669.2 |
| `search_mo_ucb` | 8,605.52 | 11.42x / 0.99x | 5,514.1 / 1,360.1 / 196.6 / 1,588.1 |
| `search_random` | 8,450.40 | 11.63x / 1.01x | 5,386.9 / 1,292.0 / 164.8 / 1,594.4 |

### Holdout 2: `hot_overwrite_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | vs POSIX / v5.4 | Exec / IPC / Ckpt / Rec (us) |
|---|---:|---:|---|
| `posix_pipe_criu` | 3,259.10 | 1.00x / 0.63x | 1,733.8 / 811.4 / 283.5 / 432.3 |
| `v54_sector_baseline` | 2,051.16 | 1.59x / 1.00x | 1,405.6 / 173.9 / 60.7 / 406.6 |
| `v55_unified_pf0` | **1,942.69** | **1.68x / 1.06x** | **1,282.0** / 178.5 / **56.3** / 435.2 |
| `v55_unified_pf8` | 1,955.16 | 1.67x / 1.05x | 1,279.3 / 176.6 / 57.5 / 426.7 |
| `search_mo_thompson` | 1,943.55 | 1.68x / 1.06x | 1,268.5 / 201.7 / 51.7 / 421.4 |
| `search_mo_ucb` | 1,989.35 | 1.64x / 1.03x | 1,335.3 / 180.3 / 64.2 / 409.7 |
| `search_random` | **1,915.04** | **1.70x / 1.07x** | **1,262.2** / 179.3 / 53.6 / 418.8 |

### Holdout 3: `mixed_skew_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | vs POSIX / v5.4 | Exec / IPC / Ckpt / Rec (us) |
|---|---:|---:|---|
| `posix_pipe_criu` | 25,982.29 | 1.00x / 0.24x | 11,589.7 / 924.2 / 12,939.0 / 543.4 |
| `v54_sector_baseline` | **6,187.96** | **4.20x / 1.00x** | **3,957.5** / **926.2** / 150.1 / 1,108.0 |
| `v55_unified_pf0` | 6,369.46 | 4.08x / 0.97x | 4,131.9 / 965.0 / **105.3** / 1,111.1 |
| `v55_unified_pf8` | 6,424.83 | 4.04x / 0.96x | 4,300.4 / 979.3 / **101.4** / 1,091.3 |
| `search_mo_thompson` | 6,342.42 | 4.10x / 0.98x | 4,145.6 / 998.8 / 108.6 / **1,049.5** |
| `search_mo_ucb` | 6,591.58 | 3.94x / 0.94x | 4,421.3 / 1,018.5 / 114.9 / 1,037.8 |
| `search_random` | 6,586.37 | 3.94x / 0.94x | 4,480.7 / 982.3 / 94.8 / 1,087.9 |

## C — Competing Hypotheses, Trade-offs & Honest Negative Findings
1. **Why Software Prefetching (`pf_dist = 8`) Regressed (`+9.2%` on `massive_sparse`)**: On Intel Xeon 6985P-C (2 MiB private L2 per core), the unified `PackedKV55` active working set (`16,384 × 16 B = 256 KiB`) fits comfortably inside private L2. Issuing lookahead `prefetch_op_v55` added extra hashing and branch checks inside the tight inner loop without hiding DRAM misses. Lesson: software prefetching should be removed from L2-resident loops (or enabled strictly when `active_mask * 16 > L2_size`).
2. **Why `mixed_skew` Was `+2.9%` on `v55_unified_pf0`**: Even with `pf_dist = 0`, the `if (pf_dist > 0u ...)` branch stayed inside the inner loop, and on `mixed_skew` pre-promotion hot ASIDs hit longer linear-probe chains where 16B `PackedKV55` spans 4× more bytes per empty-slot check than v5.4's 4B `stamp[]`. Removing the prefetch branch from the inner loop and testing a 2-choice / Robin-Hood or compact 8-byte key-index probe is a clean follow-up.
3. **Host-CPU Emulation vs. Physical GPU**: All timings reflect 2-core `x86_64` CPU emulation (`physical_gpu_ready = false`).

## U — Uncertainties & Unmeasured Metrics
- **Physical GPU Metrics (Unmeasured, `physical_gpu_ready = false`)**: Single-`LDG.E.128` coalescing efficiency in `gno_v55_unified_sector_ipc_kernel`, SM occupancy, warp divergence, HBM3/GDDR6 bandwidth, and power/energy (Watts, J/op) are not measured in this CPU-only sandbox.
- **VM Clock Variance**: Shared VM absolute timings shift substantially across sessions; all v5.4 vs v5.5 comparisons were interleaved within the same run against unmodified `GnoV54NativeKernel`.
