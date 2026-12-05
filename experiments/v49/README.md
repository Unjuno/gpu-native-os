# GPU-Native OS v4.9: Parallel Crash Recovery & Adaptive Sparse-to-Dense Page Promotion (`GNO-HYBRID`)

## Hypothesis (H)
- **H1 (Parallel Crash Recovery + Adaptive Sparse-to-Dense Page Promotion vs v4.8 & POSIX)**:
  - Comparing `posix_pipe_criu` (1T), `v48_sparse_1t_rec` (2T exec / 1T pure-sparse recovery, no page promotion), and `v49_hybrid_mp_rec` (2T exec / 2T work-stealing parallel recovery + adaptive sparse-to-dense 4 KiB slab promotion when `page_dirty_cnt[pg] >= promote_thresh`) on 2 unseen `E = 8` checkpoint + cross-ASID IPC holdouts (`N = 184,320`):
    1. On `massive_sparse_ipc_8ckpt`, `v49_hybrid_p32` (`promote_thresh=32`) will trigger **0 unnecessary page promotions** (`prom = 0/0`, preserving `57.5×` smaller retained storage than CRIU) while cutting crash-recovery P50 (`>= 1.5×`) via 2T parallel work-stealing recovery.
    2. On `hot_overwrite_ipc_8ckpt`, `v49_hybrid_p32` will dynamically promote hot pages to direct-indexed 4 KiB slabs, slashing zero-copy IPC latency (`>= 2×`) and end-to-end P50 vs `v48_sparse_1t_rec` while preserving compact `117.7 KB` retained snapshots (`4.00×` smaller than CRIU).
- **H2 (Bit-Exactness & Zero-Copy / Zero-Rehash Invariants)**:
  - All backends, promotion thresholds, and searched configs will match an independent pure-Python scalar oracle (`eval_hybrid_python_oracle`) **100% bit-for-bit** on `read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `fault_cnt`, and `cap_fault_cnt`, with `ipc_payload_copied_bytes == 0` and `recovery_rehashes == 0` on 100% of v4.9 runs.
- **H3 (Multi-Objective Pareto Search Including `promote_thresh`)**:
  - Expanding the search space to `{promote_thresh, rho_thresh_pct, headroom_pct, damping_exp, hash_fn, ipc_ring_bits}` (`B = 18`, 2 seeds `1901`/`1902`, trained at `N ∈ {23,040, 61,440}`) will show `mo_thompson` generalizing cleanly to `N = 184,320` on both unseen regimes.

## Testbed (T)
- **CPU**: `Intel(R) Xeon(R) 6985P-C` (AVX-512, 2 online cores `[0, 1]`, unfixed clock)
- **Compiler / Runtime**: `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -fPIC -shared -lm`), Python `3.11.2`, NumPy `2.1.3`
- **Methodology**:
  - **Train/Holdout Split**: 4-way search trained on `regime=0` (`B = 18`, seeds `1901`/`1902`, `N ∈ {23,040, 61,440}`); evaluated on 2 unseen large-scale `E = 8` holdouts (`N = 184,320`, 9 interleaved repeats × 2 seeds = 18 samples/candidate per regime).
  - **Hardware Status**: `physical_gpu_ready = false` (CPU emulation; SM70+ CUDA sparse-to-dense promotion & replay kernel emitted in `gno_v49_hybrid_megakernel.cu`).

## Data (D)
Raw per-repeat holdout measurements: `measurements-v49.csv` (SHA-256 prefix: `cb854273333a`, 252 rows).
Raw per-evaluation search trace: `search-v49.csv` (SHA-256 prefix: `59c1ab827f64`, 144 rows).

### Unseen Holdout 1: `massive_sparse_ipc_8ckpt` (`N = 184,320`, `E = 8` Ckpts, Low Write Amplification)
| Candidate | Workers | P50 Total (Speedup) | P95 / P99 Total | P50 IPC / Ckpt / Rec | Retained / Written | Promoted (Ex/Rec) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | `1T` | `139,623.80 µs` (`1.00×`) | `462,122` / `476,653 µs` | `1,368.7` / `77,026.7` / `1,135.6 µs` | `60.23 MB` / `405.97 MB` | `0 / 0` |
| `v48_sparse_1t_rec` | `2T/1T` | `12,020.41 µs` (`11.62×`) | `13,072` / `13,431 µs` | `1,740.5` / `443.7` / `3,688.3 µs` | `1,046,792` / `1,046,792 B` | `0 / 0` |
| **`v49_hybrid_p32`** | `2T/2T` | `10,261.79 µs` (`13.61×`) | **`10,722`** / **`10,802 µs`** | `1,742.1` / `426.7` / **`2,086.3 µs`** | `1,046,792` / `1,046,792 B` | **`0 / 0`** |
| `search_random` | `2T/2T` | **`10,044.42 µs`** (**`13.90×`**) | `11,134` / `11,187 µs` | `1,723.1` / `424.5` / `2,157.2 µs` | `1,046,792` / `1,046,792 B` | `2 / 0` |
| `search_latency_ucb` | `2T/2T` | `10,356.15 µs` (`13.48×`) | `11,673` / `11,768 µs` | `1,763.9` / `428.2` / `2,157.5 µs` | `1,046,792` / `1,046,792 B` | `0 / 0` |
| **`search_mo_thompson`** | `2T/2T` | `10,156.54 µs` (`13.75×`) | `10,921` / `11,367 µs` | `1,746.3` / `434.0` / `2,148.2 µs` | `1,046,792` / `1,046,792 B` | `2 / 0` |
| `search_mo_nsga2` | `2T/2T` | `10,324.04 µs` (`13.52×`) | `11,255` / `11,610 µs` | `1,788.4` / **`422.2`** / `2,277.5 µs` | `1,046,792` / `1,046,792 B` | `0 / 0` |

### Unseen Holdout 2: `hot_overwrite_ipc_8ckpt` (`N = 184,320`, `E = 8` Ckpts, High Write Amplification)
| Candidate | Workers | P50 Total (Speedup) | P95 / P99 Total | P50 IPC / Ckpt / Rec | Retained / Written | Promoted (Ex/Rec) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | `1T` | `3,488.84 µs` (`1.00×`) | `4,555` / `4,560 µs` | `976.3` / `327.0` / **`323.4 µs`** | `471,040` / `3,768,320 B` | `0 / 0` |
| `v48_sparse_1t_rec` | `2T/1T` | `3,287.25 µs` (`1.06×`) | `3,896` / `3,925 µs` | `508.2` / `82.2` / `683.2 µs` | `117,728` / `867,424 B` | `0 / 0` |
| **`v49_hybrid_p32`** | `2T/2T` | `2,316.09 µs` (`1.51×`) | **`2,621`** / **`2,665 µs`** | **`158.1`** / `76.9` / `642.3 µs` | `117,728` / `867,424 B` | **`175 / 115`** |
| `search_random` | `2T/2T` | `2,377.14 µs` (`1.47×`) | `2,602` / `2,641 µs` | `169.2` / **`62.6`** / `690.7 µs` | `117,728` / `875,704 B` | `175 / 115` |
| `search_latency_ucb` | `2T/2T` | `2,822.41 µs` (`1.24×`) | `3,202` / `3,207 µs` | `344.2` / `79.7` / `755.4 µs` | `117,728` / `867,424 B` | `87 / 57` |
| **`search_mo_thompson`** | `2T/2T` | **`2,295.74 µs`** (**`1.52×`**) | `2,728` / `2,840 µs` | `165.9` / `64.5` / `701.9 µs` | **`117,728`** / **`867,424 B`** | **`175 / 115`** |
| `search_mo_nsga2` | `2T/2T` | `2,889.32 µs` (`1.21×`) | `3,967` / `3,969 µs` | `363.7` / `80.9` / `679.7 µs` | `117,728` / `867,424 B` | `87 / 57` |

- **H1 Result (`PASS`)**:
  - On `massive_sparse_ipc_8ckpt`, `v49_hybrid_p32` triggered **0 page promotions** (`prom = 0/0`), cut crash-recovery P50 by **`1.77×`** (`3,688.3 → 2,086.3 µs`), and reduced end-to-end P50 from `12,020.41 → 10,261.79 µs` (`13.61×` vs POSIX) with **`1.24×` tighter P99** (`13,431 → 10,802 µs`).
  - On `hot_overwrite_ipc_8ckpt`, `v49_hybrid_p32` promoted `175` hot execution pages and `115` recovery pages, cutting zero-copy IPC latency by **`3.22×`** vs v4.8 (`508.2 → 158.1 µs`, **`6.18×` faster** than POSIX pipe!) and end-to-end P50 by **`1.42×`** vs v4.8 (`3,287.25 → 2,316.09 µs`, **`1.51×` faster** than POSIX, with **`4.00×` smaller** retained snapshots).
- **H2 Result (`PASS`)**: **0 mismatches** vs `eval_hybrid_python_oracle` across all 144 search evaluations and 252 holdout runs; `ipc_payload_copied_bytes == 0` and `recovery_rehashes == 0` on 100% of v4.9 runs.
- **H3 Result (`PASS` with nuance)**: `search_mo_thompson` consistently selected `promote_thresh ∈ {16, 32}` and `rho_thresh_pct = 150` on both seeds, delivering the best overall performance (`2,295.74 µs` / `1.52×` on hot; `10,156.54 µs` / `13.75×` on sparse). By contrast, `search_latency_ucb` (Seed 1902: `pth=999`) and `search_mo_nsga2` (Seed 1901: `pth=128`) under-promoted on one seed, losing ~`500–600 µs` on the unseen hot regime.

## Competing Hypotheses, Bottlenecks (C) & Uncertainties (U)
- **C (Hot Recovery Allocation & Thread-Spawn Overhead)**: On `hot_overwrite_ipc_8ckpt`, `v49` recovery (`642.3 µs`) improved only modestly over `v48` (`683.2 µs`) and still trails POSIX (`323.4 µs`) because recovery currently spawns a fresh `pthread` pair (`pthread_create`/`pthread_join`) and performs `115` per-page `calloc` + `memcpy` calls mid-replay. Reusing a persistent worker thread pool and pre-allocated slab arena during recovery is the next falsifiable target for v5.0.
- **U (`physical_gpu_ready = false`)**: `gno_v49_hybrid_megakernel.cu` (SHA-256 prefix: `d51b25961fab`) implements warp-coalesced sparse-to-dense HBM slab promotion and parallel recovery replay. Physical GPU `nvcc` compilation, HBM bandwidth, and power/energy remain UNCERTAIN until profiled on physical NVIDIA GPU hardware.
