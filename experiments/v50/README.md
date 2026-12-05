# GPU-Native OS v5.0: Persistent Worker Pool, Generation-Stamped Slab Arena & Zero-Alloc Recovery (`GNO-ARENA`)

## Hypothesis (H)
- **H1 (Persistent Worker Pool + L1/L2-Sized Generation-Stamped Slab Arena vs v4.9 & POSIX)**:
  - Comparing `posix_pipe_criu` (1T), `v49_alloc_p32` (2T fresh `pthread_create`/`pthread_join` + per-ASID `calloc`/`free` recovery), and `v50_arena_p32` (2T persistent megakernel worker pool + pre-allocated generation-stamped `WorkerArena` with L1/L2-adaptive `active_mask` + two-pass pre-promoted direct-dense recovery) on 2 unseen `E = 8` checkpoint + cross-ASID IPC holdouts (`N = 184,320`):
    1. `v50_arena_p32` will achieve **`recovery_alloc_calls == 0`** (eliminating 100% of dynamic heap allocations in recovery vs `75`–`190` in v4.9), cut end-to-end P50 vs `v49_alloc_p32` on both holdouts, and match or beat `posix_pipe_criu` on hot crash recovery (`recover_us`).
- **H2 (Bit-Exactness & Zero-Alloc / Zero-Copy / Zero-Rehash Invariants)**:
  - All backends and searched configs will match an independent pure-Python scalar oracle (`eval_arena_python_oracle`) **100% bit-for-bit** on `read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `fault_cnt`, and `cap_fault_cnt`, with `ipc_payload_copied_bytes == 0`, `recovery_rehashes == 0`, and `recovery_alloc_calls == 0` on 100% of v5.0 runs.
- **H3 (Meta-Optimization: Multi-Fidelity Successive-Halving Thompson `mo_mf_thompson` vs Full-Fidelity Pareto Search)**:
  - Under `<=` equal training op budget (`1.31M` vs `1.52M` ops, seeds `2001`/`2002`), evaluate whether 3-stage multi-fidelity screening (`N=15,360 → 30,720 → 3×(23,040+61,440)`) improves hot-regime stability over single-fidelity `mo_thompson`, `mo_nsga2`, and `random`, and test whether low-fidelity screening introduces scale-shift hazards on unseen `N = 184,320` sparse workloads.

## Testbed (T)
- **CPU**: `Intel(R) Xeon(R) 6985P-C` (AVX-512, 2 online cores `[0, 1]`, unfixed clock)
- **Compiler / Runtime**: `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -fPIC -shared -lm`), Python `3.11.2`, NumPy `2.1.3`
- **Methodology**:
  - **Train/Holdout Split**: 4-way search trained on `regime=0` (`seeds 2001/2002`); evaluated on 2 unseen large-scale `E = 8` holdouts (`N = 184,320`, 9 interleaved repeats × 2 seeds = 18 samples/candidate per regime).
  - **Hardware Status**: `physical_gpu_ready = false` (CPU emulation; SM70+ persistent-CTA arena recovery kernel emitted in `gno_v50_arena_megakernel.cu`).

## Data (D)
Raw per-repeat holdout measurements: `measurements-v50.csv` (SHA-256 prefix: `58c9e68867ec`, 252 rows).
Raw per-evaluation search trace: `search-v50.csv` (SHA-256 prefix: `72ef266a7677`, 186 rows).

### Unseen Holdout 1: `massive_sparse_ipc_8ckpt` (`N = 184,320`, `E = 8` Ckpts, Low Write Amplification)
| Candidate | P50 Total (Speedup) | P95 / P99 Total | P50 IPC / Ckpt / Rec | Promoted / Rec Allocs |
| :--- | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` (1T) | `124,000.07 µs` (`1.00×`) | `127,321` / `128,800 µs` | `1,354.5` / `69,280.3` / `959.1 µs` | `0/0` / `0` (`60.21 MB` ret) |
| `v49_alloc_p32` (2T) | `8,655.78 µs` (`14.33×`) | `9,277` / `9,317 µs` | `1,442.9` / `400.6` / `1,569.1 µs` | `0/0` / `75` (`1.05 MB` ret) |
| **`v50_arena_p32`** (2T) | **`6,506.87 µs`** (**`19.06×`**) | **`7,084`** / **`7,340 µs`** | **`1,330.4`** / `334.2` / `1,393.4 µs` | **`0/0`** / **`0`** (`1.05 MB` ret) |
| `search_mo_thompson` | **`6,422.52 µs`** (**`19.31×`**) | `7,166` / `7,894 µs` | `1,377.5` / `337.1` / `1,360.6 µs` | `3/0` / `0` |
| `search_mo_nsga2` | `6,486.47 µs` (`19.12×`) | `7,252` / `7,355 µs` | `1,378.7` / `329.9` / `1,360.8 µs` | `0/0` / `0` |
| `search_mo_mf_thompson` | `9,149.01 µs` (`13.55×`) | `12,548` / `12,679 µs` | `1,068.4` / `280.3` / `1,315.8 µs` | `1394/0` / `0` (scale-shift!) |

### Unseen Holdout 2: `hot_overwrite_ipc_8ckpt` (`N = 184,320`, `E = 8` Ckpts, High Write Amplification)
| Candidate | P50 Total (Speedup) | P95 / P99 Total | P50 IPC / Ckpt / Rec | Promoted / Rec Allocs |
| :--- | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` (1T) | `3,508.95 µs` (`1.00×`) | `4,070` / `4,202 µs` | `1,035.2` / `332.0` / `426.2 µs` | `0/0` / `0` (`471,040 B` ret) |
| `v49_alloc_p32` (2T) | `1,737.57 µs` (`2.02×`) | `1,892` / `1,946 µs` | `91.7` / `60.6` / **`392.5 µs`** | `175/115` / `190` (`117,736 B` ret) |
| **`v50_arena_p32`** (2T) | **`1,651.20 µs`** (**`2.13×`**) | `1,836` / `2,015 µs` | `92.1` / `60.1` / **`419.8 µs`** | **`175/115`** / **`0`** (`117,736 B` ret) |
| `search_mo_thompson` | `1,987.62 µs` (`1.77×`) | `2,438` / `2,574 µs` | `252.7` / `56.8` / `435.3 µs` | `87/57` / `0` |
| `search_mo_nsga2` | `2,147.59 µs` (`1.63×`) | `2,657` / `2,863 µs` | `285.4` / `69.1` / `465.9 µs` | `87/57` / `0` |
| **`search_mo_mf_thompson`** | **`1,622.37 µs`** (**`2.16×`**) | **`1,731`** / **`1,765 µs`** | `98.9` / **`52.4`** / `454.2 µs` | `175/0` / `0` |

- **H1 Result (`PASS`)**:
  - `v50_arena_p32` achieved **`recovery_alloc_calls == 0`** (100% elimination of heap allocations during crash recovery vs `75`/`190` in v4.9).
  - On `massive_sparse_ipc_8ckpt`, `v50_arena_p32` cut end-to-end P50 by **`1.33×`** vs `v49_alloc_p32` (`8,655.78 → 6,506.87 µs`, **`19.06×`** vs POSIX) and cut P99 by **`1.27×`** (`9,317 → 7,340 µs`), while keeping `0/0` promotions and `57.6×` smaller retained snapshots than CRIU.
  - On `hot_overwrite_ipc_8ckpt`, `v50_arena_p32` reached **`1,651.20 µs`** (**`2.13×`** vs POSIX), `ipc = 92.1 µs` (**`11.24×`** faster than POSIX pipe), and **`rec = 419.8 µs`** (matching/beating POSIX `426.2 µs`).
- **H2 Result (`PASS`)**: **0 mismatches** vs `eval_arena_python_oracle` across all 186 search evaluations and 252 holdout runs; `ipc_payload_copied_bytes == 0`, `recovery_rehashes == 0`, and `recovery_alloc_calls == 0` on 100% of v5.0 runs.
- **H3 Result (`MIXED / HONEST NEGATIVE FINDING`)**: `search_mo_mf_thompson` achieved the fastest and tightest hot-regime performance (`1,622.37 µs`, `P99 = 1,765 µs`, `2.16×` vs POSIX), **but** suffered a **low-fidelity scale-shift hazard** on Seed 2002: screening at `N = 15,360` selected `promote_thresh = 8`, which triggered `1,394` false page promotions at `N = 184,320` on the unseen sparse regime (`9,149.01 µs` vs `6,506.87 µs`). This falsifies fixed-count `promote_thresh` under multi-fidelity search and motivates scale-invariant **density-fraction promotion** (`dirty_words / page_words`) for v5.1.

## Competing Hypotheses (C) & Uncertainties (U)
- **C (Low-Fidelity Scale-Shift & Recovery `memcpy` Cost)**: Expressing page promotion as a raw count (`promote_thresh = 8`) is not scale-invariant across `12×` larger unseen workloads. Additionally, on `massive_sparse_ipc_8ckpt`, `v50` recovery (`1,393 µs`) still trails POSIX (`959 µs`) because sparse verification probes hash slots across `1,024` pages whereas POSIX reads contiguous 4 KiB arrays already copied during checkpointing.
- **U (`physical_gpu_ready = false`)**: `gno_v50_arena_megakernel.cu` (SHA-256 prefix: `2330e2bbe92d`) models persistent-CTA shared-memory histograms and pre-allocated HBM arena scatter. Physical GPU `nvcc` compilation, HBM bandwidth, SM occupancy, and power/energy remain UNCERTAIN until profiled on physical NVIDIA GPU hardware.
