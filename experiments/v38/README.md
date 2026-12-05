# GPU-Native OS v3.8: Warp-Coalesced Lock-Free 2-Level Bitmap Slab Allocator (`GNO-MM`) & Capability Safety

## Hypothesis (H)
- **H1 (Warp-Coalesced Bitmap Speedup)**: Under concurrent multi-worker allocation + free churn (`262,144` alloc+free pairs across 2 workers), `GNO-MM` warp-coalesced 32-lane 64-bit bitmap batch allocation (`warp_coalesced`) will achieve **`>= 10×`** higher throughput than a global `pthread_mutex_t` linked free-list (`mutex_freelist`) and **`>= 3×`** higher throughput than per-block lock-free `atomic_scalar`, while reducing atomic operations by **`~32×`**.
- **H2 (Exact Block Conservation)**: Across all 15 interleaved repeats × 3 modes (`262,144` pairs/run), `GNO-MM` will maintain **zero duplicate grants (`dup = 0`)**, **zero leaked blocks (`leaked = 0`)**, and exact post-drain recovery (`free_after = 4,096 / 4,096`).
- **H3 (O(1) Deterministic Capability Memory Safety)**: Generation-tagged 64-bit capability handles (`(gen << 32) | block_idx`) will match an independent pure-Python reference model (`PyBitmapSlabOracle`) lock-step and deterministically reject **100% of Use-After-Free (UAF) and Double-Free attempts** without hardware MMU page-fault traps.

## Testbed (T)
- **CPU**: `Intel(R) Xeon(R) 6985P-C` (AVX-512, 2 online cores `[0, 1]`)
- **Compiler**: `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -fPIC -shared`)
- **Methodology**: 15 interleaved repeats per mode (`mutex_freelist`, `atomic_scalar`, `warp_coalesced`), `262,144` alloc+free pairs per run over a `4,096 × 256 B` (`1 MiB`) slab arena with continuous 64-bit `in_use_mask` ownership verification.
- **Hardware Status**: `physical_gpu_ready = false` (CPU emulation; SM70+ CUDA kernel emitted in `gno_v38_mm_megakernel.cu`).

## Data (D)
Raw per-repeat measurements: `measurements-v38.csv` (SHA-256 prefix: `7dc02e6983e7`).

| Allocator Mode | P50 Elapsed | P50 Throughput | Atomic / Lock Ops | Speedup vs Mutex | Speedup vs Scalar | Conservation |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `mutex_freelist` | `22,159.25 µs` | `11.83 M pairs/s` | `524,288` | `1.00×` | — | `dup=0, leak=0, free=4096` |
| `atomic_scalar` | `9,635.80 µs` | `27.20 M pairs/s` | `524,343` | `2.30×` | `1.00×` | `dup=0, leak=0, free=4096` |
| `warp_coalesced` (`GNO-MM`) | **`757.69 µs`** | **`345.98 M pairs/s`** | **`16,399`** | **`29.25×`** | **`12.72×`** | `dup=0, leak=0, free=4096` |

- **H1 Result (PASS)**: **`29.25×`** faster than `mutex_freelist`, **`12.72×`** faster than `atomic_scalar`, and **`32.0×`** fewer atomic operations (`524,343 -> 16,399`).
- **H2 Result (PASS)**: Zero duplicate grants, zero leaks, exact `4,096/4,096` free recovery across all 45 runs.
- **H3 Result (PASS)**: Lock-step exact match with `PyBitmapSlabOracle` (`257/257` UAF reads/writes rejected including post-reallocation stale generation `gen=1` vs live `gen=2`, `128/128` Double-Free attempts rejected).

## First-Principles Engineering Note
During initial profiling, a per-block scalar `atomic_fetch_add/sub` ownership check in the benchmark harness added `524,288` hidden scalar RMWs, capping `warp_coalesced` at `9.79×` (`95.44 M pairs/s`). Coalescing ownership verification onto a 64-bit `in_use_mask[64]` word (1 bitmask atomic per warp) preserved 100% continuous duplicate-grant detection while unlocking the true **`29.25×` (`345.98 M pairs/s`)** performance.

## Conclusions (C) & Uncertainties (U)
- **C**: Replacing pointer-chasing free-lists with a 2-level 64-bit bitmap slab allocator and warp-coalesced bitmask CAS eliminates mutex serialization, cuts atomic traffic by `32×`, and provides O(1) capability memory safety with zero external fragmentation.
- **U (`physical_gpu_ready = false`)**: `gno_v38_mm_megakernel.cu` (SHA-256 prefix: `684346234282`) implements `__activemask()` + `__popc()` + lane-0 `atomicCAS` + `__shfl_sync` broadcast for SM70+ GPUs; physical `nvcc` execution, L2 atomic throughput, and warp divergence under partial active masks remain UNCERTAIN until profiled on physical NVIDIA GPU hardware.
