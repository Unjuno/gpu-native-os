# Experiment v5.2 (`GNO-ZERO`): All-Phase Zero-Allocation / Zero-Rehash Persistent Gen-1 Arena Bank & Minimax 3-Regime Policy Search

## Background & Bottlenecks from v5.1 (`GNO-SCALE`)
Empirical profiling of v5.1 (`GNO-SCALE`, PR #15) identified three remaining bottlenecks across unseen `N = 184,320`, `E = 8` holdout workloads:
1. **Phase-0 Dynamic Allocations & Rehashes**: While v5.1 eliminated Phase-1 execution and recovery allocations (`exec_p1_alloc_calls == 0`, `recovery_alloc_calls == 0`), Phase-0 still performed `85–116` `malloc`/`calloc`/`free` calls and `9–15` Gen-1 `grow_gen1` rehashes per run on `massive_sparse` and `mixed_skew`.
2. **Hot-Overwrite Checkpoint Bookkeeping Overhead**: v5.1's `hot_overwrite_ipc_8ckpt` regressed `3.6%` relative to v5.0 due to a 64K-slot packed arena footprint and unconditional `memset(page_epoch_cnt, 0, ...)` on every checkpoint.
3. **Partial-Skew False Promotions under `skew_mult = 4`**: In v5.1, `mo_mf_scale_thompson` selected `skew_mult = 4` on Seed 2101, triggering `581` partial-skew promotions on `mixed_skew_ipc_8ckpt` odd ASIDs (`400/1024` active pages).

## Architectural Changes in v5.2 (`GNO-ZERO`)
- **Persistent Gen-1 Arena Bank (`gen1_bank[1..5]` inside `GnoZeroPool`)**: Pre-allocated per-ASID Gen-1 hash tables with O(1) stamp-reset reuse across runs, targeting `exec_p0_alloc_calls == 0`, `exec_p1_alloc_calls == 0`, `recovery_alloc_calls == 0`, `exec_rehashes == 0`, and `recovery_rehashes == 0`.
- **L2-Compact 32K Hot-Cold `PackedArena52` (`PACKED52_BITS = 15`) + Conditional Epoch Reset**: Halves packed arena capacity from 64K to 32K while preserving L1-hot `uint32_t stamp[]` separation from 16B `PackedKV{key, val}`, and guards `memset(pa->page_epoch_cnt, 0, ...)` with `if (pa->epoch_cnt > 0u)`.
- **Minimax 3-Regime Multi-Fidelity Policy Search (`mo_mf_minimax_thompson`)**: Evaluates candidates across a 3-regime training triad (`s0_tri_17k` → `s1_tri_35k` → `s2_full_rep0..2`) with a `skew_mult in [8, 12, 16, 24]` safety floor to prevent partial-skew false promotions.

## H — Falsifiable Hypotheses
- **H1 (All-Phase Zero-Alloc & Zero-Rehash Speedup)**: Replacing Phase-0 dynamic Gen-1 allocation/rehashing with `gen1_bank` reduces `exec_p0_alloc_calls`, `exec_p1_alloc_calls`, `recovery_alloc_calls`, `exec_rehashes`, and `recovery_rehashes` to `0` across all 3 holdout regimes while speeding up `massive_sparse_ipc_8ckpt` total P50 latency by `>= 1.20x` over `v51_scale_p0alloc`, with `0` bit-exact oracle mismatches against `eval_ipc_python_oracle`.
- **H2 (Minimax 3-Regime Search & Partial-Skew Guard)**: Enforcing `skew_mult in [8, 12, 16, 24]` and minimax 3-regime multi-fidelity selection (`mo_mf_minimax_thompson`) eliminates partial-skew false promotions on `mixed_skew_ipc_8ckpt` and `massive_sparse_ipc_8ckpt`, outperforming `mo_mf_raw_thompson` by `>= 1.80x` on both regimes.
- **H3 (Hot-Overwrite Execution & Checkpoint Efficiency)**: L2-compact 32K `PackedArena52` and conditional epoch-counter reset reduce `hot_overwrite_ipc_8ckpt` execution (`elapsed_us - recover_us`) and checkpoint (`ckpt_us`) P50 latency relative to `v51_scale_p0alloc` without regressing total P50 by more than `3%`.

## T — Testbed, Protocol & Reproducibility
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores `[0, 1]`, AVX-512, unfixed clock), `physical_gpu_ready = false` (CPU C11 functional/emulation verification only; CUDA megakernel `gno_v52_zero_alloc_megakernel.cu` emitted and verified for syntax/ABI consistency, not executed on physical GPU hardware).
- **Toolchain**: `gcc 12.2.0` (`-O2 -std=c11 -pthread`; verified clean under `-Wall -Wextra -Werror -fsanitize=address,undefined`), Python `3.11.2`, NumPy `2.1.3`.
- **Independent Reference Oracle**: Pure-Python scalar `eval_ipc_python_oracle` from `experiments.v48.runtime`. Every single measured run (`294 / 294`) is verified bit-exact (`read_xor`, `ipc_xor`, `recovered_xor`).
- **Train / Holdout Split**:
  - Search seeds: `2201`, `2202` across 4 search methods (`mo_mf_minimax_thompson`, `mo_mf_raw_thompson`, `mo_thompson`, `random`; `204` total rows in `search-v52.csv`).
  - Unseen Holdout Workloads (`N = 184,320`, `E = 8`, `14` samples per candidate, `294` total rows in `measurements-v52.csv`):
    1. `massive_sparse_ipc_8ckpt`
    2. `hot_overwrite_ipc_8ckpt`
    3. `mixed_skew_ipc_8ckpt`
- **Artifact SHA-256 Prefixes**:
  - `experiments/v52/measurements-v52.csv`: `fdbcc183fc20` (`294` rows)
  - `experiments/v52/search-v52.csv`: `959d77e550a4` (`204` rows)
  - `experiments/v52/gno_v52_zero_alloc_megakernel.cu`: `2fffc13dad3c`

## D — Decision Criteria & Measured Results
- **Correctness**: `0 / 294` oracle mismatches (**PASS**). Full repository unit test suite (`tests/test_v43.py`–`tests/test_v52.py`): `23 / 23` PASS. `gcc -Wall -Wextra -Werror -fsanitize=address,undefined`: exit code `0`.
- **H1 Status**: **PASS** — `alloc(p0/p1/rec) = 0/0/0` and `rehash(exec/rec) = 0/0` across all `v52` candidates and all 3 holdouts; `v52_zero_p16_sk12` achieves `1.35x` speedup over `v51_scale_p0alloc` on `massive_sparse_ipc_8ckpt` (`6,456.57 us` vs `8,732.91 us`), and `search_mo_mf_minimax_thompson` achieves `1.40x` (`6,241.09 us`).
- **H2 Status**: **PASS** — `search_mo_mf_minimax_thompson` achieves `0/0` promotions on `massive_sparse` (`2.59x` faster than `search_mo_mf_raw_thompson`'s `16,145.12 us` with `2,441/1,183` false promotions) and `155/108` promotions on `mixed_skew` (`1.99x` faster than `search_mo_mf_raw_thompson`'s `13,358.87 us` with `2,970/2,156` promotions), completely eliminating v5.1's `581` partial-skew false promotions.
- **H3 Status**: **PASS (with Trade-off)** — On `hot_overwrite_ipc_8ckpt`, `v52_zero_p16_sk12` reduced execution time by `4.4%` (`1,192.92 us` vs `1,247.61 us`) and checkpoint time by `29.4%` (`50.35 us` vs `71.32 us`), but recovery time increased by `23.7%` (`410.34 us` vs `331.77 us`), resulting in a net `+1.5%` total P50 (`1,603.26 us` vs `1,579.38 us`).

### Holdout 1: `massive_sparse_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | Speedup vs POSIX | Exec / Ckpt / Rec (us) | Alloc (p0/p1/rec) & Rehash |
|---|---:|---:|---|---|
| `posix_pipe_criu` | 125,890.04 | 1.00x | 124,975.4 / 69,478.6 / 914.7 | 0/0/0, rh 0/0 |
| `v51_scale_p0alloc` | 8,732.91 | 14.42x | 7,142.7 / 371.8 / 1,590.2 | 100/0/0, rh 15/0 |
| `v52_zero_p16_sk12` | 6,456.57 | 19.50x | 5,149.0 / 344.4 / 1,307.6 | 0/0/0, rh 0/0 |
| `search_mo_mf_minimax_thompson` | 6,241.09 | 20.17x | 4,929.6 / 299.5 / 1,311.5 | 0/0/0, rh 0/0 |
| `search_mo_mf_raw_thompson` | 16,145.12 | 7.80x | 12,205.8 / 331.2 / 3,939.3 | 0/0/0, rh 0/0 (`prom=2441/1183`) |
| `search_mo_thompson` | 6,066.08 | 20.75x | 4,751.0 / 267.8 / 1,315.1 | 0/0/0, rh 0/0 |
| `search_random` | 5,889.32 | 21.38x | 4,603.0 / 266.4 / 1,286.3 | 0/0/0, rh 0/0 |

### Holdout 2: `hot_overwrite_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | Speedup vs POSIX | Exec / Ckpt / Rec (us) | Alloc (p0/p1/rec) & Rehash |
|---|---:|---:|---|---|
| `posix_pipe_criu` | 3,141.34 | 1.00x | 2,731.3 / 300.4 / 410.0 | 0/0/0, rh 0/0 |
| `v51_scale_p0alloc` | 1,579.38 | 1.99x | 1,247.6 / 71.3 / 331.8 | 85/0/0, rh 0/0 |
| `v52_zero_p16_sk12` | 1,603.26 | 1.96x | 1,192.9 / 50.4 / 410.3 | 0/0/0, rh 0/0 |
| `search_mo_mf_minimax_thompson` | 1,653.23 | 1.90x | 1,235.1 / 58.1 / 418.2 | 0/0/0, rh 0/0 |
| `search_mo_mf_raw_thompson` | 1,558.08 | 2.02x | 1,152.0 / 45.3 / 406.1 | 0/0/0, rh 0/0 |
| `search_mo_thompson` | 1,575.73 | 1.99x | 1,145.3 / 47.4 / 430.4 | 0/0/0, rh 0/0 |
| `search_random` | 1,660.08 | 1.89x | 1,230.9 / 59.0 / 429.2 | 0/0/0, rh 0/0 |

### Holdout 3: `mixed_skew_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 Total (us) | Speedup vs POSIX | Exec / Ckpt / Rec (us) | Alloc (p0/p1/rec) & Rehash |
|---|---:|---:|---|---|
| `posix_pipe_criu` | 31,025.88 | 1.00x | 30,387.8 / 14,825.0 / 638.1 | 0/0/0, rh 0/0 |
| `v51_scale_p0alloc` | 6,800.26 | 4.56x | 5,438.0 / 254.8 / 1,362.3 | 116/0/0, rh 9/0 |
| `v52_zero_p16_sk12` | 6,634.27 | 4.68x | 5,280.3 / 229.5 / 1,353.9 | 0/0/0, rh 0/0 |
| `search_mo_mf_minimax_thompson` | 6,723.79 | 4.61x | 5,336.7 / 230.8 / 1,387.1 | 0/0/0, rh 0/0 (`prom=155/108`) |
| `search_mo_mf_raw_thompson` | 13,358.87 | 2.32x | 10,492.4 / 328.0 / 2,866.5 | 0/0/0, rh 0/0 (`prom=2970/2156`) |
| `search_mo_thompson` | 6,598.18 | 4.70x | 5,267.7 / 235.5 / 1,330.5 | 0/0/0, rh 0/0 |
| `search_random` | 6,822.91 | 4.55x | 5,445.1 / 238.4 / 1,377.8 | 0/0/0, rh 0/0 |

### Policy Search Overhead (`search-v52.csv`, 2 seeds combined)
| Method | Total Evals | Stage Breakdown | Cumulative Eval Time (ms) |
|---|---:|---|---:|
| `mo_mf_minimax_thompson` | 70 | `s0_tri_17k=40`, `s1_tri_35k=12`, `s2_full_rep0..2=18` | 174.6 |
| `mo_mf_raw_thompson` | 70 | `s0_mixed_15k=40`, `s1_mixed_30k=12`, `s2_full_rep0..2=18` | 123.0 |
| `mo_thompson` | 32 | `full=32` | 115.9 |
| `random` | 32 | `full=32` | 119.0 |

## C — Competing Hypotheses, Trade-offs & Honest Negative Findings
1. **Tiny-Working-Set Recovery Regression (`hot_overwrite_ipc_8ckpt`)**: Although `v52_zero_p16_sk12` accelerated `hot_overwrite` execution by `4.4%` (`-54.7 us`) and checkpointing by `29.4%` (`-21.0 us`), recovery latency increased by `+78.6 us` (`410.34 us` vs `331.77 us`). The competing cause is that `gen1_bank` pre-sizes persistent Gen-1 tables for large-scale capacity, whereas v5.1's dynamic allocation sized tiny-working-set (`117,752 B`) recovery tables tightly inside L1/L2 cache. A tiered small/large `gen1_bank` bucket (or compact active-key index list during recovery) is a direct target for v5.3.
2. **Search Efficiency vs. `random` & `mo_thompson`**: Once the `skew_mult >= 8` safety floor is enforced in the search space, `mo_thompson` (`115.9 ms` search cost) and `random` (`119.0 ms`) matched or slightly beat `mo_mf_minimax_thompson` (`174.6 ms` search cost) on `massive_sparse` (`5,889–6,066 us` vs `6,241 us`) and `mixed_skew` (`6,598 us` vs `6,724 us`). The primary gain came from the **domain safety constraint (`skew_mult >= 8`)** rather than multi-fidelity screening alone; `mo_mf_minimax_thompson` also paid `1.51x` higher cumulative search time than single-fidelity `mo_thompson` because evaluating 3 regimes per low-fidelity trial (`s0_tri_17k`, `s1_tri_35k`) was more expensive than 32 single-fidelity trials.
3. **Host-CPU Emulation vs. Physical GPU**: All timings above reflect 2-core `x86_64` CPU execution. Lock-free warp/block contention, HBM bandwidth, NVLink/PCIe transfer, and GPU power/energy efficiency remain unmeasured.

## U — Uncertainties & Unmeasured Metrics
- **Physical GPU Metrics (Unmeasured, `physical_gpu_ready = false`)**: SM occupancy, warp divergence, HBM3/GDDR6 bandwidth utilization, global atomic contention, and power/energy (Watts, J/op) are not measured in this environment.
- **CPU Clock & Shared VM Jitter**: The sandbox VM does not expose locked CPU frequencies; P95/P99 tails include OS scheduling and turbo variance across 14 repeats.
