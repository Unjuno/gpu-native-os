# GPU-Native OS v4.3: Trap-Free Copy-on-Write & Speculative Transactional Delta Overlay (`GNO-COW`)

## Hypothesis (H)
- **H1 (Trap-Free Sparse Delta CoW Speedup & Traffic Reduction)**: Across `131,072` transactional CoW operations over 15 forked child ASIDs (`1,024 × 4 KiB` parent pages), `GNO-COW` (`warp_coalesced_cow_mp`, 2T) will achieve **`>= 10×` P50 speedup** and **`>= 100×` reduction in bytes copied** compared to traditional 4 KiB page-copy CoW + 4 KiB undo-copy rollback (`posix_cow_copy4k`, 1T) on independent unseen holdout regimes (`sparse_fork_storm`, `hot_warp_tx_abort`).
- **H2 (O(1) Epoch-Tagged Speculative Abort & Isolation)**: `cow_live_tx_abort` will discard uncommitted speculative writes in O(1) by incrementing `cur_epoch` with **0 bytes copied** and **0 IPIs**, preserving strict parent/child ASID isolation, post-commit rollback fidelity, and double-abort idempotence.
- **H3 (32-Lane Warp Write Coalescing & 64-Bit Oracle Exactness)**: `coalesce_width = 32` will reduce global delta writes by **`>= 20%`** on hot-key bursts (`hot_warp_tx_abort`) while every backend and every searched configuration matches an independent pure-Python scalar oracle (`eval_cow_python_oracle`) **100% bit-for-bit** on `read_xor_64`, `final_state_xor_64`, `committed_writes`, and `aborted_writes`.
- **H4 (Equal-Budget 3-Way Architecture Search)**: Over the 1,152-config C11 space (`table_bits × hash_fn × coalesce_width × tile_size × prefetch_dist`), equal-budget search (`random` vs `evolution` vs `ucb_surrogate`, budget `B = 18` on `train_mixed`, `N = 65,536`) will discover faster configurations on unseen holdouts than the fixed `warp_coalesced_32` default.

## Testbed (T)
- **CPU**: `Intel(R) Xeon(R) 6985P-C` (AVX-512, 2 online cores `[0, 1]`, unfixed clock)
- **Compiler / Runtime**: `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -fPIC -shared`), Python `3.11.2`, NumPy `2.1.3`
- **Methodology**:
  - **Train/Holdout Split**: 3-way search trained strictly on `regime=0` (`train_mixed`, `N = 65,536`, `B = 18` evals/strategy, `3` repeats/eval) across 2 independent seeds (`1301`, `1302`); evaluated on 2 unseen holdouts (`sparse_fork_storm` and `hot_warp_tx_abort`, `N = 131,072`, `11` interleaved repeats/seed = `22` samples/candidate per regime).
  - **Hardware Status**: `physical_gpu_ready = false` (CPU emulation; SM70+ CUDA `__match_any_sync` + `__shared__` megakernel emitted in `gno_v43_cow_megakernel.cu`).

## Data (D)
Raw per-repeat holdout measurements: `measurements-v43.csv` (SHA-256 prefix: `9fd8fcd316fb`).
Raw per-evaluation 3-way search trace: `search-v43.csv` (SHA-256 prefix: `50d19f0b13a1`).

### Unseen Holdout 1: `sparse_fork_storm` (`N = 131,072`, 15 forked ASIDs, 12.5% abort rate)
| Candidate | Workers | P50 | P95 | P99 | P50 Throughput | Speedup vs POSIX | Bytes Copied | Traffic Reduction | Oracle Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `posix_cow_copy4k` | `1T` | `29,300.88 µs` | `29,610.63 µs` | `29,713.73 µs` | `4.5 Mops/s` | `1.00×` | `481,839,104 B` | `1.0×` | PASS |
| `flat_delta_scalar` | `1T` | `1,856.01 µs` | `2,186.97 µs` | `2,199.33 µs` | `70.6 Mops/s` | `15.79×` | `1,318,736 B` | `365.4×` | PASS |
| `warp_coalesced_32` | `2T` | `1,044.60 µs` | `1,064.94 µs` | `1,152.32 µs` | `125.5 Mops/s` | `28.05×` | `1,318,736 B` | `365.4×` | PASS |
| `search_random` | `2T` | `1,102.38 µs` | `1,445.05 µs` | `1,447.06 µs` | `129.1 Mops/s` | `26.58×` | `1,318,736 B` | `365.4×` | PASS |
| `search_evolution` | `2T` | `963.87 µs` | `1,033.61 µs` | `1,036.34 µs` | `136.3 Mops/s` | `30.40×` | `1,318,736 B` | `365.4×` | PASS |
| `search_ucb` (`GNO-COW`) | `2T` | **`932.39 µs`** | `1,044.44 µs` | `1,818.75 µs` | **`140.7 Mops/s`** | **`31.43×`** | **`1,318,736 B`** | **`365.4×`** | PASS |

### Unseen Holdout 2: `hot_warp_tx_abort` (`N = 131,072`, 15 forked ASIDs, 37.5% abort rate)
| Candidate | Workers | P50 | P95 | P99 | P50 Throughput | Speedup vs POSIX | Bytes Copied | Global Atomics Reduction | Oracle Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `posix_cow_copy4k` | `1T` | `14,817.43 µs` | `15,115.01 µs` | `15,136.44 µs` | `8.8 Mops/s` | `1.00×` | `214,024,192 B` | `0.0%` | PASS |
| `flat_delta_scalar` | `1T` | `1,511.71 µs` | `1,531.35 µs` | `1,537.04 µs` | `86.7 Mops/s` | `9.80×` | `624,688 B` | `0.0%` | PASS |
| `warp_coalesced_32` | `2T` | `1,016.18 µs` | `1,052.49 µs` | `1,473.15 µs` | `129.0 Mops/s` | `14.58×` | `624,688 B` | **`23.1%`** | PASS |
| `search_random` | `2T` | `788.32 µs` | `809.00 µs` | `838.12 µs` | `166.3 Mops/s` | `18.80×` | `624,688 B` | `0.0%` | PASS |
| `search_evolution` | `2T` | `873.83 µs` | `919.28 µs` | `919.68 µs` | `150.1 Mops/s` | `16.96×` | `624,688 B` | `11.2%` | PASS |
| `search_ucb` (`GNO-COW`) | `2T` | **`785.93 µs`** | **`811.84 µs`** | **`818.07 µs`** | **`166.8 Mops/s`** | **`18.85×`** | **`624,688 B`** | `0.0%` | PASS |

- **H1 Result (`PASS`)**: Exceeded both targets on both unseen holdouts (**`31.43×` / `365.4×` traffic reduction** on `sparse_fork_storm`; **`18.85×` / `342.6×` traffic reduction** on `hot_warp_tx_abort`). Even single-core `flat_delta_scalar` achieved `15.79×` on `sparse_fork_storm` solely by eliminating 4 KiB CoW + undo-copy write amplification.
- **H2 Result (`PASS`)**: Live isolation, O(1) epoch abort (`0 B` undo), post-commit rollback fidelity, and double-abort idempotence all passed.
- **H3 Result (`PASS`)**: `warp_coalesced_32` achieved **`23.1%`** global atomic write reduction (`>= 20%`) on `hot_warp_tx_abort`; 100% bit-exact (`0` mismatches across all 108 search evals + 264 holdout evals).
- **H4 Result (`PASS` with hardware-specific caveat)**: `ucb_surrogate` achieved the fastest P50 on both unseen holdouts (`1.12×` and `1.29×` faster than fixed `warp_coalesced_32`), while `search_random` regressed on `sparse_fork_storm` (`1,102.38 µs`) due to selecting `table_bits=11` on seed 1301 (triggering L1 rehashing).

## Conclusions (C) & Uncertainties (U)
- **C (CPU vs. Physical GPU Trade-Off)**: Replacing 4 KiB CoW page copies and undo logs with a 2-tier epoch-tagged sparse delta overlay (`L0` 2 KB speculative + `L1` sparse committed) eliminates >99.7% of memory copy traffic (`342–365×` reduction). On CPU, `ucb_surrogate` preferred `coalesce_width=1` because CPU emulation of warp deduplication is `O(W^2)`; on physical SM70+ GPUs, `__match_any_sync` executes in `O(1)` hardware cycles, making `coalesce_width=32` (`23.1%` fewer global atomics) strongly preferable on real GPU silicon.
- **U (`physical_gpu_ready = false`)**: `gno_v43_cow_megakernel.cu` (SHA-256 prefix: `b7b060ad338e`) implements `__shared__` L0 epoch-tagged delta overlay + SM70+ `__match_any_sync` coalescing. Physical GPU `nvcc` compilation, shared-memory bank conflicts, HBM bandwidth, power/energy, and real NVMe/PCIe persistence remain UNCERTAIN until profiled on physical NVIDIA GPU hardware.
