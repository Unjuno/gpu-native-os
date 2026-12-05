# GPU-Native OS v4.8: Zero-Copy Capability IPC & Multi-Objective Pareto Policy Search (`GNO-IPC`)

## Hypothesis (H)
- **H1 (Zero-Copy Capability-Gated IPC vs POSIX Double-Copy Pipe & v4.7 Copy IPC)**:
  - Comparing `posix_pipe_criu` (1T, 4 KiB CoW + CRIU dumps + double-copy POSIX pipe IPC copying `1,024 B/msg`), `v47_copy_ipc` (2T, v4.7 adaptive compaction + DAG + single-copy IPC ring copying `512 B/msg`), and `v48_zerocopy_rho150` (2T, 16-byte capability-gated descriptors + hierarchical page-dirty bitmask direct dereference + transactional outbox rollback + adaptive compaction + DAG) on 2 unseen `E = 8` checkpoint + cross-ASID IPC holdouts (`N = 184,320`):
    1. `v48_zerocopy_rho150` will eliminate **100% of IPC payload copies** (`ipc_payload_copied_bytes == 0` vs `1.77 MB` for `v47_copy_ipc` and `3.54 MB` for `posix_pipe_criu`) and significantly reduce `ipc_us` and end-to-end P50 latency on both unseen regimes.
- **H2 (Bit-Exactness, Transactional IPC Rollback & Capability Safety)**:
  - All backends and all searched configs will match an independent pure-Python scalar oracle (`eval_ipc_python_oracle`) **100% bit-for-bit** on `read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `fault_cnt`, `cap_fault_cnt`, `committed_writes`, `aborted_writes`, `ipc_msgs_committed`, and `ipc_msgs_aborted`, with `ipc_payload_copied_bytes == 0` and `recovery_rehashes == 0` on 100% of v4.8 runs.
- **H3 (Multi-Objective Pareto Policy Search vs Latency-Only UCB & Random)**:
  - Comparing `random`, `latency_only_ucb`, `mo_thompson` (Chebyshev-scalarized multi-objective Thompson sampling over latency + retained bytes + written bytes), and `mo_nsga2` (non-dominated sorting evolution with Pareto knee selection), trained at `N ∈ {23,040, 61,440}` (`B = 18`, 2 seeds `1801`/`1802`), will show that multi-objective search avoids single-objective write-amplification / storage regressions while generalizing to `N = 184,320`.

## Testbed (T)
- **CPU**: `Intel(R) Xeon(R) 6985P-C` (AVX-512, 2 online cores `[0, 1]`, unfixed clock)
- **Compiler / Runtime**: `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -fPIC -shared -lm`), Python `3.11.2`, NumPy `2.1.3`
- **Methodology**:
  - **Train/Holdout Split**: 4-way policy search trained on `regime=0` (`B = 18`, seeds `1801`/`1802`, `N ∈ {23,040, 61,440}`); evaluated on 2 unseen large-scale `E = 8` IPC holdouts (`massive_sparse_ipc_8ckpt` and `hot_overwrite_ipc_8ckpt`, `N = 184,320`, `9` interleaved repeats/seed = `18` samples/candidate per regime).
  - **Hardware Status**: `physical_gpu_ready = false` (CPU emulation; SM70+ CUDA zero-copy capability IPC consumer megakernel emitted in `gno_v48_ipc_megakernel.cu`).

## Data (D)
Raw per-repeat holdout measurements: `measurements-v48.csv` (SHA-256 prefix: `4c3917009bd0`, 252 rows).
Raw per-evaluation search trace: `search-v48.csv` (SHA-256 prefix: `b39b58dbb452`, 144 rows).

### Unseen Holdout 1: `massive_sparse_ipc_8ckpt` (`N = 184,320`, `E = 8` Ckpts, Low Write Amplification)
| Candidate | Workers | P50 Total (Speedup) | P95 / P99 Total | P50 IPC / Ckpt / Rec | Retained / Written | IPC Copy / Comp |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | `1T` | `151,260.99 µs` (`1.00×`) | `322,101` / `410,016 µs` | `1,470.4` / `85,240.4` / `1,201.3 µs` | `60.23 MB` / `405.91 MB` | `3,543,040 B` / `0` |
| `v47_copy_ipc` | `2T` | `12,968.45 µs` (`11.66×`) | `14,965` / `15,528 µs` | `2,055.0` / `326.5` / `4,238.3 µs` | `1,045,536` / `1,045,536 B` | `1,771,520 B` / `0` |
| **`v48_zerocopy_rho150`** | `2T` | `9,115.69 µs` (`16.59×`) | **`13,645`** / **`13,655 µs`** | `1,299.6` / `318.5` / `3,630.2 µs` | `1,045,536` / `1,045,536 B` | **`0 B`** / `0` |
| `search_random` | `2T` | `9,152.90 µs` (`16.53×`) | `14,640` / `14,957 µs` | `1,435.0` / `303.8` / `3,663.1 µs` | `1,045,536` / `1,045,536 B` | `0 B` / `0` |
| `search_latency_ucb` | `2T` | `8,913.90 µs` (`16.97×`) | `13,317` / `13,700 µs` | `1,270.7` / `308.0` / `3,583.8 µs` | `1,045,536` / `1,045,536 B` | `0 B` / `0` |
| `search_mo_thompson` | `2T` | `8,919.44 µs` (`16.96×`) | `14,202` / `14,352 µs` | `1,340.1` / **`301.3`** / `3,622.2 µs` | `1,045,536` / `1,045,536 B` | `0 B` / `0` |
| **`search_mo_nsga2`** | `2T` | **`8,732.22 µs`** (**`17.32×`**) | `13,659` / `13,929 µs` | **`1,266.4`** / `310.6` / **`3,543.4 µs`** | `1,045,536` / `1,045,536 B` | **`0 B`** / `0` |

### Unseen Holdout 2: `hot_overwrite_ipc_8ckpt` (`N = 184,320`, `E = 8` Ckpts, High Write Amplification)
| Candidate | Workers | P50 Total (Speedup) | P95 / P99 Total | P50 IPC / Ckpt / Rec | Retained / Written | IPC Copy / Comp |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | `1T` | `3,425.76 µs` (`1.00×`) | `4,962` / `4,962 µs` | `971.6` / `331.9` / **`261.0 µs`** | `471,040` / `3,768,320 B` | `3,543,040 B` / `0` |
| `v47_copy_ipc` | `2T` | `3,561.90 µs` (`0.96×`) | `4,851` / `4,861 µs` | `779.9` / `56.1` / `864.4 µs` | `117,744` / `868,840 B` | `1,771,520 B` / `97` |
| **`v48_zerocopy_rho150`** | `2T` | **`2,797.73 µs`** (**`1.22×`**) | `3,453` / `3,590 µs` | `380.8` / `36.1` / `734.3 µs` | `117,744` / `868,840 B` | **`0 B`** / `97` |
| `search_random` | `2T` | `2,827.48 µs` (`1.21×`) | `3,345` / `3,509 µs` | `456.8` / `33.6` / `796.6 µs` | `117,744` / `868,840 B` | `0 B` / `97` |
| `search_latency_ucb` | `2T` | `2,893.66 µs` (`1.18×`) | `3,539` / `3,833 µs` | `388.5` / `33.2` / `732.6 µs` | `117,744` / `882,928 B` | `0 B` / `105` |
| **`search_mo_thompson`** | `2T` | `2,799.25 µs` (**`1.22×`**) | **`2,999`** / **`3,141 µs`** | `385.3` / `31.9` / `703.1 µs` | `117,744` / **`868,840 B`** | **`0 B`** / `97` |
| `search_mo_nsga2` | `2T` | `2,876.46 µs` (`1.19×`) | `3,537` / `3,982 µs` | **`378.8`** / **`31.0`** / `717.7 µs` | `117,744` / **`868,840 B`** | **`0 B`** / `97` |

- **H1 Result (`PASS`)**:
  - `v48_zerocopy_rho150` eliminated **100% of IPC payload copies** (`0 B` vs `1.77 MB` in `v47_copy_ipc` and `3.54 MB` in `posix_pipe_criu`), cutting IPC time by **`2.05×`** (`779.9 → 380.8 µs`) on hot workloads and **`1.58×`** (`2,055.0 → 1,299.6 µs`) on sparse workloads, and beating `v47_copy_ipc` end-to-end by **`1.42×`** (sparse) and **`1.27×`** (hot).
  - Crucially, on `hot_overwrite_ipc_8ckpt`, `v47_copy_ipc` was actually **slower** than `posix_pipe_criu` (`0.96×`), whereas `v48_zerocopy_rho150` flipped this into a **`1.22×`** win with **`4.00×`** smaller retained snapshots.
- **H2 Result (`PASS`)**: **0 mismatches** vs `eval_ipc_python_oracle` across all 144 search evaluations and 252 holdout runs; `ipc_payload_copied_bytes == 0` and `recovery_rehashes == 0` on 100% of v4.8 runs.
- **H3 Result (`PASS`)**: Both multi-objective searchers (`mo_thompson` and `mo_nsga2`) consistently selected `rho_thresh_pct = 150` across both seeds (avoiding `latency_only_ucb`'s over-compacting `rho = 125` with `105` compactions and `882,928 B` written on hot workloads). `search_mo_nsga2` achieved the fastest P50 on sparse (`8,732.22 µs`, **`17.32×`** vs POSIX), while `search_mo_thompson` achieved the tightest tail latency on hot (`P95 = 2,998.74 µs`, `P99 = 3,140.81 µs`).

## Competing Hypotheses, Bottlenecks (C) & Uncertainties (U)
- **C (Single-Threaded Recovery Bottleneck Identified)**: While `v48` beats `posix_pipe_criu` end-to-end on both holdouts, `posix_pipe_criu` is faster specifically during crash recovery (`261.0 µs` vs `703.1 µs` on hot; `1,201.3 µs` vs `3,543.4 µs` on sparse) because `v48` currently executes recovery replay + verification single-threaded across `15` ASIDs using hash-table probes rather than parallel worker replay or hybrid dense-page promotion. Parallelizing crash recovery across workers and promoting hot sparse pages to dense 4 KiB slabs are concrete targets for v4.9.
- **U (`physical_gpu_ready = false`)**: `gno_v48_ipc_megakernel.cu` (SHA-256 prefix: `8ed0b229aadc`) implements warp-level capability validation and `__ldg` zero-copy HBM slice consumption. Physical GPU `nvcc` compilation, HBM bandwidth, NVLink/PCIe cross-GPU IPC latency, and power/energy remain UNCERTAIN until profiled on physical NVIDIA GPU hardware.
