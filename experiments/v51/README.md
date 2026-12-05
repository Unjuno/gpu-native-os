# GPU-Native OS v5.1 (`GNO-SCALE`): Scale-Invariant Dual-Gate Promotion & Unified Packed Zero-Alloc Arena

## Overview
`v5.1` (`GNO-SCALE`) directly resolves the two primary bottlenecks and negative findings discovered in `v5.0` (`GNO-ARENA`):

1. **Scale-Invariant Dual-Gate Page Promotion (`promote_thresh` + `skew_mult`)**:
   - Replaces raw dirty-word counting (`pg_dirty >= promote_thresh`, falsified in v5.0 when low-fidelity `N = 15,360` search selected `promote_thresh = 8` and triggered `1,394` false promotions at `N = 184,320`) with a mathematically scale-invariant dual gate:
     $$\text{promote}(p) \iff \bigl(\text{dirty}(p) \ge d_{\min}\bigr) \;\land\; \bigl(\text{dirty}(p) \cdot P \ge \kappa \cdot \max(D_{\text{total}},\, 4 \cdot A_{\text{active}})\bigr)$$
     where $P = 1024$ pages, $d_{\min}$ is the absolute density floor (`promote_thresh`), $\kappa$ is the address-space concentration multiplier (`skew_mult`), $D_{\text{total}}$ is total dirty words, and $A_{\text{active}}$ is the number of touched pages.
2. **Unified Hot-Cold Packed Zero-Alloc Arena (`PackedArena`)**:
   - Extends per-worker persistent zero-allocation arenas to **both Phase-1 execution and crash recovery** (`exec_p1_alloc_calls == 0`, `recovery_alloc_calls == 0`).
   - Separates L1-hot `uint32_t stamp[]` (4 B/slot, 32 KiB for 8,192 slots — fits inside L1d for miss-heavy verification) from 16-byte packed `PackedKV{key, val}` touched only on `stamp[slot] == gen` hits, plus O(1) generation-stamped epoch resets (`epoch_gen++`).
3. **Zero-Cost Checkpoint Metadata Hint (`max_pg_dirty_hint`) -> O(1) Adaptive Pass-0 Skip**:
   - Tracks a mathematically sound per-epoch upper bound on per-page records during checkpoint emission so recovery skips the 2 KiB Pass-0 histogram scan in O(1) whenever no page can pass the dual-gate predicate (`12–15 / 15` ASIDs skipped on sparse workloads).
4. **Scale-Aware Multi-Fidelity Meta-Optimization (`mo_mf_scale_thompson`)**:
   - Combines 3-stage successive halving with dual-regime Stage-0 screening (both sparse and hot mini-workloads) over the scale-invariant `skew_mult in {4, 8, 16}` space, benchmarked head-to-head against a v5.0-style raw-count control (`mo_mf_raw_thompson`, `skew_mult = 0`), full-fidelity `mo_thompson`, and `random`.

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1**: Extending the persistent generation-stamped hot-cold arena to Phase-1 execution + O(1) Pass-0 skip reduces unseen large sparse P50 latency over `v50_arena_raw` while maintaining `exec_p1_alloc_calls == 0`, `recovery_alloc_calls == 0`, `ipc_payload_copied_bytes == 0`, and 0 bit mismatches vs `eval_scale_python_oracle`.
  - **H2**: Searching over the scale-invariant dual-gate space with dual-regime low-fidelity screening (`mo_mf_scale_thompson`) eliminates the raw-count multi-fidelity scale-shift regression (`mo_mf_raw_thompson`) on unseen 184,320-op sparse holdouts.
- **T (Testbed & Artifacts)**:
  - Host CPU emulation (`physical_gpu_ready = false`): `Intel(R) Xeon(R) 6985P-C` (2 online cores, AVX-512), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra`, verified clean under `-Werror -fsanitize=address,undefined`), Python `3.11.2`, NumPy `2.1.3`.
  - 3 unseen large-scale holdouts (`N = 184,320`, `E = 8`, seeds `2101`/`2102`, 7 interleaved repeats = 14 samples/cand = 294 total holdout runs).
  - Raw artifacts:
    - `experiments/v51/measurements-v51.csv` (`906f2250ff2f`, 294 rows)
    - `experiments/v51/search-v51.csv` (`4baed23f8b3f`, 204 rows)
    - `experiments/v51/gno_v51_scale_megakernel.cu` (`4756e0ba93e5`, SM70+ CUDA reference)

## D (Measured Results — CPU Host Emulation, `physical_gpu_ready = false`)

### Holdout 1: `massive_sparse_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 (µs) | vs POSIX | P99 (µs) | Recover (µs) / `skip` / `prom` |
| --- | ---: | ---: | ---: | --- |
| `posix_pipe_criu` (1T) | 143,692.56 | 1.00× | 148,401.5 | 977.8 / 0 / 0+0 |
| `v50_arena_raw` (2T) | 10,201.16 | 14.09× | 13,288.0 | 1,966.5 / 0 / 0+0 (`p1al=75`) |
| **`v51_scale_p16_sk8` (2T)** | **7,260.97** | **19.79×** | **7,705.1** | **1,423.0 / 12 / 0+0 (`p1al=0`)** |
| **`search_mo_mf_scale_thompson`** | **7,015.95** | **20.48×** | **7,770.4** | **1,413.4 / 15 / 0+0 (`p1al=0`)** |
| `search_mo_mf_raw_thompson` | 14,978.07 | 9.59× | 16,339.8 | 2,051.6 / 7 / **2809+589** |
| **`search_mo_thompson`** | **6,551.60** | **21.93×** | **7,263.9** | **1,353.8 / 15 / 0+0 (`p1al=0`)** |
| `search_random` | 6,699.28 | 21.45× | 7,057.2 | 1,409.8 / 15 / 0+0 (`p1al=0`) |

### Holdout 2: `hot_overwrite_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 (µs) | vs POSIX | P99 (µs) | IPC / Recover (µs) |
| --- | ---: | ---: | ---: | --- |
| `posix_pipe_criu` (1T) | 3,120.19 | 1.00× | 3,570.0 | 749.2 / 433.4 |
| `v50_arena_raw` (2T) | 1,594.36 | 1.96× | 1,663.8 | 101.8 / 299.2 (`p1al=190`) |
| `v51_scale_p16_sk8` (2T) | 1,651.49 | 1.89× | 1,825.6 | 101.5 / 437.0 (`p1al=0`) |
| `search_mo_mf_scale_thompson` | 1,626.14 | 1.92× | 1,731.7 | 99.6 / 455.9 (`p1al=0`) |
| `search_mo_mf_raw_thompson` | 1,621.92 | 1.92× | 1,722.6 | 105.4 / 430.9 (`ret=196 KB`) |
| `search_mo_thompson` | 1,703.29 | 1.83× | 1,898.6 | 102.8 / 441.9 (`p1al=0`) |
| `search_random` | 1,678.22 | 1.86× | 1,832.5 | 97.6 / 464.7 (`p1al=0`) |

### Holdout 3: `mixed_skew_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 (µs) | vs POSIX | P99 (µs) | Recover (µs) / `prom` |
| --- | ---: | ---: | ---: | --- |
| `posix_pipe_criu` (1T) | 29,131.75 | 1.00× | 31,446.9 | 449.8 / 0+0 |
| `v50_arena_raw` (2T) | 4,772.80 | 6.10× | 5,114.6 | 985.0 / 154+108 (`p1al=183`) |
| `v51_scale_p16_sk8` (2T) | 4,762.60 | 6.12× | 5,219.6 | 957.2 / 154+108 (`p1al=0`) |
| `search_mo_mf_scale_thompson` | 5,402.22 | 5.39× | 6,914.7 | 843.5 / 581+54 (`p1al=0`) |
| `search_mo_mf_raw_thompson` | 9,589.02 | 3.04× | 11,077.1 | 939.9 / **3619+1078** |
| `search_mo_thompson` | 4,586.37 | 6.35× | 4,855.0 | 821.2 / 154+54 (`p1al=0`) |
| `search_random` | 4,486.28 | 6.49× | 4,711.9 | 779.1 / 154+0 (`p1al=0`) |

- **Correctness**: `0 / 294` mismatches vs `eval_scale_python_oracle`; `exec_p1_alloc_calls == 0`, `recovery_alloc_calls == 0`, `ipc_payload_copied_bytes == 0`, and `recovery_rehashes == 0` on 100% of v5.1 runs.
- **H1: PASS** (`v51_scale_p16_sk8` is `1.40×` faster than `v50_arena_raw` on sparse holdout, `19.79×` vs POSIX, `1.72×` tighter P99, `1.38×` faster sparse recovery, with `0` Phase-1 and recovery allocations).
- **H2: PASS on sparse (`2.13×` faster than `mo_mf_raw_thompson`, `0` false promotions vs `2,809+589`), PARTIAL on mixed skew** (see C below).

## C (Competing Hypotheses & Honest Trade-Offs)
- **Partial-Skew Sensitivity of `skew_mult = 4`**: On Seed 2101, `mo_mf_scale_thompson` selected `skew_mult = 4, d_min = 8`. While this achieved `0` false promotions on uniform sparse (`massive_sparse`, `7,015.95 µs`, `20.48×`), on `mixed_skew` (where odd ASIDs span 400/1024 pages = `2.56×` base concentration, tail up to `~4×`), `skew_mult = 4` triggered `581` partial-skew promotions (`5,402.22 µs` vs `4,586.37 µs` for `mo_thompson` with `skew_mult = 16`). Setting a safety floor `skew_mult >= 8` eliminates partial-skew promotions across all three regimes.
- **Hot-Overwrite Microarchitectural Trade-Off**: On `hot_overwrite` (`~1.6 ms` total), `v51_scale_p16_sk8` (`1,651.49 µs`) trailed `v50_arena_raw` (`1,594.36 µs`) by `3.6%` due to per-epoch `page_epoch_cnt[1024]` + `epoch_stamp[]` bookkeeping in `PackedArena`.

## U (Measurement Uncertainties & Limits)
- `physical_gpu_ready = false`: All measurements are CPU host emulation on 2 shared virtualized Xeon cores with unfixed clock frequency. Physical SM70+ GPU kernel latency, HBM bandwidth, warp divergence, NVLink transfer, and power/energy efficiency remain unmeasured and are not extrapolated.
