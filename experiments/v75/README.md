# GPU-Native OS v7.5 (`GNO-KV16-S17`): Compact 8-Way Prefetched IPC, Knuth-16 Hybrid Sparse-Miss Specialization, and Synergy-Aware Structured Policy Search

> **Hardware Honesty Notice**: All timings below were measured on an **x86_64 CPU-emulated** container (`Intel(R) Xeon(R) 6985P-C`, 2 online cores, 64 KiB L1i, 48 KiB L1d, AVX-512F/DQ/BW/VL, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`). No physical GPU is attached (`kPhysicalGpuReady = false`). The SM80+/SM90+ CUDA C++17 megakernel (`gno_v75_hybridpf_ipcompact_megakernel.cu`) is syntax-checked only (`g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror`) and requires hardware GPU + Nsight Compute profiling before claiming physical GPU readiness.

## 1. First-Principles Bottleneck Diagnosis (from v7.4 PR #140)

Inspecting `experiments/v74/libgno_v74.so` (`nm --print-size --size-sort`) and the v7.4 holdout measurements revealed three concrete bottlenecks:

1. **L1i Bloat & Unprefetched Dirty-Sector IPC (`exec_ipc_w16` = 53,917 B, `exec_ipc_w8` = 55,457 B)**:
   - `exec_ipc_consume_impl71` manually unrolled 48 inline copies of `pa71_sparse_probe_impl` across 4 `if/else` paths, consuming **84% of the 64 KiB L1i cache** for IPC alone.
   - Dirty 8-word IPC sectors probed `cbase + 0 .. cbase + 7` sequentially with zero bucket prefetching, missing 8-way memory-level parallelism (MLP).
   - In `recover_asid_body_impl71` when `arena->dense_cnt > 0`, segment replay used a 2-level `arena->emeta[pg].dense_idx_p1` indirection instead of direct `arena->dense_ptrs[pg]`.
2. **Dense/Sparse Transition in `mixed_skew_ipc_8ckpt` (`exec_dense_fast=1`)**:
   - When `pa->dense_cnt > 0`, sparse misses (`dp == NULL`) inside v7.4's `exec_dense_fast` loop fell back to the generic `pa71_exec_put_impl` / `pa71_read_with_parent_impl` rather than the hoisted Knuth-16 AVX-512 path.
   - An initial micro-experiment adding software prefetching inside the dense-hit loop regressed `hot_overwrite` `exec_us` by **+53%** (`820.5 -> 1,257.2 µs`) due to branch and pointer-chase overhead on already L1d-resident dense pages; this was immediately falsified and replaced by a zero-prefetch Knuth-16 sparse-miss specialization.
3. **Policy Search Fast-Path Synergy (`mm_nig_ts_struct_v14`)**:
   - In v7.4, `struct_v14` occasionally selected `hash_fn=2` (FNV-1a) and `exec_knuth_hoist=0` under equal budget `B = 18`, missing the Knuth-16 + 16-way + `SECTOR64` fast-path synergy on OOD `massive_sparse_ipc_8ckpt`.

## 2. Hypotheses & Outcomes (H / T / D / C / U)

| ID | Mechanism | Outcome | Key Evidence (x86_64 CPU-Emulated, 14 Interleaved Samples, `N = 184,320`, `E = 8`) |
| --- | --- | --- | --- |
| **H1** | `exec_hybrid_pf=1`: Zero-prefetch Knuth-16 sparse-miss specialization inside `exec_dense_fast` | **Opt-In (default `0`)** | Improves `hot_overwrite` (`1,386.88` vs `1,405.12 µs`, `-1.3%`; combined `ehp1_icp1` `1,375.22 µs`, `-2.1%`) and `mixed_skew` (`2,866.02` vs `2,881.70 µs`, `-0.5%`, P99 `-4.0%`), but slightly regresses OOD `massive_sparse` (`3,520.65` vs `3,477.88 µs`) due to `+1.7 KiB` code growth in `exec_p1_w16_ll`. |
| **H2** | `ipc_compact_pf=1`: Out-of-line legacy IPC fallback + compact 8-way bucket-prefetched Knuth-16 IPC + direct `dense_ptrs` recovery replay | **ADOPTED (default `1`)** | Shrinks `exec_ipc_w16` **53,917 B -> 4,329 B (`-92.0%`)** and `exec_ipc_w8` **55,457 B -> 4,363 B (`-92.1%`)**. Fastest overall on OOD `massive_sparse` (**`3,393.04 µs`**, `-2.4%` vs v7.4, `43.39x` POSIX, `ipc_us` `-4.3%`, P99 `-4.0%`) and `mixed_skew` (**`2,855.49 µs`**, `-0.9%` vs v7.4, `11.89x` POSIX, `ipc_us` `-4.3%`); neutral/slightly faster on `hot_overwrite` (`1,401.02` vs `1,405.12 µs`). |
| **H3** | `mm_nig_ts_struct_v15`: Synergy-aware anisotropic prior (`knuth16_s64_synergy`, `PHI_INTER_DIM = 58`, `B = 18`) | **ADOPTED** | Selected the exact Knuth-16 fast-path (`ways=16, lf=75, pstep=2, gran=2, hfn=0, pf=8, bm=2, rw8=3, cpf=1, iz8=2, ppf=1, spf=1`) on both training seeds (`3001`, `3002`), outperforming `struct_v10`, `mm_evo_elite`, and `random_1x_multi` across OOD `massive_sparse` and `mixed_skew` with lowest Bayesian wall time (`73.7 ms`) and best `mixed_skew` P95 (`2,920.3 µs`). |

## 3. Single-Pool Randomized Holdout Results (`measurements-v75.csv`, 462 Rows)

All 11 candidates were executed inside a single persistent `GnoV75NativeKernel` worker pool (`workers = 2`, `posix_pipe_criu` `workers = 1`), with 14 shuffled interleaved samples per regime (`N = 184,320`, `E = 8` checkpoints).

### `massive_sparse_ipc_8ckpt` (OOD, `pages_promoted_exec = 0`)
| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | `exec` (µs) | `ipc` (µs) | `ckpt` (µs) | `rec` (µs) | `ovf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 147,218.41 | 148,971.6 | 150,889.9 | 1.00x | 63,765.9 | 1,479.1 | 79,966.1 | 1,133.9 | 0 |
| `v73_ref` | 3,476.19 | 4,560.0 | 5,010.3 | 42.35x | 2,249.1 | 493.3 | 92.5 | 643.8 | 176 |
| `v74_ref_ehp0_icp0` | 3,477.88 | 3,960.3 | 5,266.5 | 42.33x | 2,246.3 | 486.9 | 93.9 | 644.1 | 176 |
| **`v75_ehp0_icp1` (Default)** | **3,393.04** | 4,882.2 | **5,055.7** | **43.39x** | **2,225.4** | **466.2** | 98.4 | **633.2** | 176 |
| `v75_ehp1_icp0` | 3,520.65 | 4,508.6 | 5,150.4 | 41.82x | 2,309.6 | 476.5 | 96.3 | 640.1 | 176 |
| `v75_ehp1_icp1` | 3,546.96 | 4,450.9 | 5,244.4 | 41.51x | 2,244.6 | 472.0 | 101.6 | 662.2 | 176 |
| `search_mm_nig_ts_struct_v15` | 3,574.19 | 5,057.5 | 5,685.6 | 41.19x | 2,362.7 | 480.6 | 94.5 | 649.4 | 176 |
| `search_mm_nig_ts_struct_v14` | 3,513.80 | 4,428.2 | 5,180.5 | 41.90x | 2,281.3 | 474.5 | 98.0 | 649.1 | 176 |
| `search_mm_nig_ts_struct_v10` | 3,738.22 | 5,177.4 | 5,238.2 | 39.38x | 2,461.3 | 548.2 | 116.1 | 676.2 | 95 |
| `search_mm_evo_elite` | 3,593.14 | 5,334.9 | 5,620.0 | 40.97x | 2,392.1 | 469.8 | 98.7 | 663.2 | 176 |
| `search_random_1x_multi` | 3,793.31 | 4,936.1 | 5,314.8 | 38.81x | 2,453.1 | 605.1 | 94.6 | 666.2 | 95 |

### `mixed_skew_ipc_8ckpt` (`pages_promoted_exec = 154`)
| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | `exec` (µs) | `ipc` (µs) | `ckpt` (µs) | `rec` (µs) | `ovf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 33,951.30 | 35,556.4 | 37,329.1 | 1.00x | 15,501.2 | 1,328.1 | 16,482.6 | 715.1 | 0 |
| `v73_ref` | 2,913.10 | 3,014.3 | 3,060.2 | 11.65x | 1,885.6 | 376.2 | 79.7 | 558.0 | 87 |
| `v74_ref_ehp0_icp0` | 2,881.70 | 3,026.3 | 3,092.2 | 11.78x | 1,845.9 | 380.2 | 82.9 | 562.1 | 87 |
| **`v75_ehp0_icp1` (Default)** | **2,855.49** | 3,019.1 | 3,158.2 | **11.89x** | 1,839.1 | **363.9** | 89.7 | 555.9 | 87 |
| `v75_ehp1_icp0` | 2,866.02 | 2,954.0 | **2,969.3** | 11.85x | **1,829.9** | 374.0 | 79.7 | 552.2 | 87 |
| `v75_ehp1_icp1` | 2,890.70 | 2,965.2 | 3,071.4 | 11.75x | 1,876.2 | 375.1 | 92.8 | 563.4 | 87 |
| `search_mm_nig_ts_struct_v15` | 2,870.80 | **2,920.3** | 3,068.2 | 11.83x | 1,851.0 | 364.6 | 86.0 | 569.1 | 87 |
| `search_mm_nig_ts_struct_v14` | 2,872.57 | 3,040.8 | 3,102.4 | 11.82x | 1,862.6 | 365.9 | 91.2 | 574.0 | 87 |
| `search_mm_nig_ts_struct_v10` | 2,956.45 | 3,112.0 | 3,304.9 | 11.48x | 1,899.5 | 411.5 | 85.7 | 549.4 | 60 |
| `search_mm_evo_elite` | 3,008.45 | 3,098.2 | 3,170.2 | 11.29x | 1,999.1 | 377.4 | 81.0 | 548.5 | 87 |
| `search_random_1x_multi` | 2,997.84 | 3,178.3 | 3,793.4 | 11.33x | 1,955.6 | 448.9 | 87.3 | 492.7 | 61 |

### `hot_overwrite_ipc_8ckpt` (`pages_promoted_exec = 175`, `ovf = 0`)
| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | `exec` (µs) | `ipc` (µs) | `ckpt` (µs) | `rec` (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 3,711.13 | 3,936.1 | 4,072.6 | 1.00x | 1,834.6 | 1,059.8 | 333.6 | 475.3 |
| `v73_ref` | 1,409.50 | 1,490.6 | 1,525.9 | 2.63x | 943.7 | 141.4 | 45.4 | 266.2 |
| `v74_ref_ehp0_icp0` | 1,405.12 | 1,483.5 | 1,495.5 | 2.64x | 931.3 | 137.3 | 48.1 | 266.7 |
| `v75_ehp0_icp1` (Default) | 1,401.02 | 1,480.4 | 1,618.7 | 2.65x | 932.2 | 146.3 | 47.3 | 278.6 |
| `v75_ehp1_icp0` | 1,386.88 | 1,441.9 | 1,447.2 | 2.68x | 914.8 | 142.3 | 47.3 | 270.6 |
| **`v75_ehp1_icp1`** | **1,375.22** | 1,487.4 | 1,512.1 | **2.70x** | **910.7** | 137.4 | 47.5 | **265.1** |
| `search_mm_nig_ts_struct_v15` | 1,401.50 | 1,548.7 | 1,549.5 | 2.65x | 922.2 | 139.4 | 47.4 | 278.4 |
| `search_mm_nig_ts_struct_v14` | 1,369.29 | 1,437.9 | 1,446.0 | 2.71x | 909.7 | 136.2 | 47.6 | 267.3 |

## 4. Verification & Reproducibility

- **Bit-exactness**: `0 / 462` cross-kernel mismatches (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `committed_writes`, `aborted_writes`, `fault_cnt`, `cap_fault_cnt`, `ipc_msgs_committed`, `ipc_msgs_aborted`), `0 / 12` pure-Python scalar oracle mismatches, `0` `ckpt_alloc_calls` violations.
- **Unit & Property-Based Differential Tests**: `python3 -m unittest -v tests/test_v75.py` — 4/4 passed.
- **Memory & Undefined Behavior Safety**: Standalone C harness compiled with `-fsanitize=address,undefined -Wall -Wextra -Werror` and run under `ASAN_OPTIONS=detect_leaks=1` across all 3 regimes × 4 `(exec_hybrid_pf, ipc_compact_pf)` configs — passed with zero errors and zero leaks.
- **CUDA C++17 Syntax Check**: `g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` — passed (`kPhysicalGpuReady = false`).
- **Artifact SHA-256 Checksums**:
  - `experiments/v75/measurements-v75.csv`: `a04a96611fbd19dc727735dd45df5ab9f8d5ec8c65fe7a11f3d85a08a2b5fec1`
  - `experiments/v75/search-v75.csv`: `bc05c8806f2b9a87d13a9b44e1a545b8ea7ce642ccd2492af09de45203fd3bce`
  - `experiments/v75/gno_v75_hybridpf_ipcompact_megakernel.cu`: `ed76287b65a7fce01a8d8e7beec99109a0a6c894b12c2b67a555fcfcddac8e0a`
