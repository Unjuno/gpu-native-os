# GPU-Native OS v3.0 — Developer-Ready CLI, Hierarchical VFS (`GNO-VFS`), GPU-Parallel Terminal/Framebuffer (`GNO-TTY`/`GNO-GFX`), & SM70+ CUDA SDK

v3.0 bridges the gap between the v2.6 microkernel core (`171.41 M tasks/s` flat-SoA priority scheduler + sparse WAL) and a **usable, developer-ready GPU-Native OS CLI** so external contributors can boot into an interactive shell, write/compile/run GPU-native programs inside the OS, inspect live RGBA32 framebuffer output, and focus directly on optimizing individual C11/CUDA subsystems against a clean shared ABI (`kernel_abi.h`).

## Developer Quickstart

```bash
# 1. Boot the scripted developer demo & export a live 640x200 GPU framebuffer PNG
python3 -m experiments.v30.cli --demo --save-png experiments/v30/gno_v30_terminal.png

# 2. Boot into the interactive GNO-Shell REPL
python3 -m experiments.v30.cli --interactive

# 3. Run full correctness verification (Python oracle vs C11 scalar vs C11 opt) & benchmarks
python3 experiments/v30/experiment.py

# 4. Run full 21-suite regression CI (v0.5 through v3.0)
python3 -m unittest discover -s tests -v

# 5. Compile the SM70+ CUDA megakernel on a machine with an NVIDIA GPU (nvcc)
nvcc -O3 -arch=sm_70 -c experiments/v30/gno_v30_kernel.cu -o gno_v30_kernel.o
```

## Architecture & Shared Kernel ABI (`kernel_abi.h`)

All kernel state lives in **100% flat, fixed-size arrays with zero host pointers** so the exact same structs compile for both C11 (`gcc -O3 -march=native`) and SM70+ CUDA (`nvcc -arch=sm_70`):

| Subsystem | Data Structure / Capacity | Key Mechanism |
|---|---|---|
| **`GNO-VFS`** | `256` inodes (`4×uint64` mask), `512 × 256B` blocks (`128 KB`), `8` direct blocks/file | Hierarchical paths (`/`, `/bin`, `/etc`, `/home`, `/tmp`, `/proc`), 64-bit sparse dirty-inode & dirty-block WAL (`__builtin_ctzll`) |
| **`GNO-TTY`** | `80 × 25` cells (`2,000` cells), 16-color palette, `32×uint64` dirty-cell bitmask | Zero-allocation scrolling terminal grid with per-cell dirty bit tracking |
| **`GNO-GFX`** | `640 × 200` RGBA32 (`128,000` pixels = `512 KB`), `1 KB` 8×8 ASCII font ROM | Adaptive 64-bit dirty-cell bitmask rasterizer (`dirty_cnt >= 1024` switches to linear SIMD scan) + blank-space fast-path; CUDA 1-thread/pixel & `__ballot_sync` dirty compaction |
| **`GNO-Shell` & `GnoMiniAsm`** | Built-in CLI (`ls`, `cd`, `mkdir`, `cat`, `write`, `append`, `rm`, `stat`, `sync`, `crash_test`, `compile`, `run`, `ps`, `uname`, `clear`) | In-OS `.gno` assembler → `GNOB` executable in `/bin/` → parallel 32-bit lane execution |

## Hypotheses, Verification & Benchmarks (H / T / D / C / U)

- **Environment**: `Intel(R) Xeon(R) 6985P-C` (AVX-512), `Linux-6.12.105+-x86_64`, Python `3.11.2`, `gcc 12.2.0` (`-O3 -march=native -fPIC -shared -std=c11`), CPU affinity `[0]`, 15 interleaved repeats per workload, `physical_gpu_ready = false`.
- **Raw Data**: [`measurements-v30.csv`](./measurements-v30.csv)

### H1 — Bit-Exact Equivalence & Crash Recovery (CONFIRMED)
- Across 2 seeded 19-command developer sessions (`seed=3001`, `seed=3002`), `V30ReferenceOS` (independent pure-Python scalar oracle), `gno_v30_scalar` (C11 baseline), and `gno_v30_opt` (C11 adaptive dirty-bitmask + sparse WAL) matched **100% bit-for-bit** on every command's CLI output, VFS SHA-256, TTY SHA-256, and 640×200 RGBA32 Framebuffer SHA-256:
  - `seed=3001`: `vfs=1fb9bfa363e8`, `fb=9448e8223427` (PASS)
  - `seed=3002`: `vfs=4a07a6b8376d`, `fb=64c874b5bb2e` (PASS)
- Uncommitted-write crash simulation (`write /tmp/uncommitted.txt` → corrupt live VFS memory → WAL replay) restored the exact last committed VFS SHA-256 across all three engines.
- Full CI regression (`test_v05`–`test_v30`): **21/21 PASS** (`62.548s`).

### H2 — Adaptive Dirty-Bitmask GFX Rasterization (CONFIRMED — 3/3 Universal Pareto Dominance)
*First-principles note*: Manual scalar bit-twiddling (`bg ^ (diff & -(bits >> k & 1))`) initially regressed to `0.59×` because it blocked GCC from emitting AVX-512 masked blends. Switching to a clean 8-lane SIMD-vectorizable loop + blank-space fast-path + 1024-cell adaptive dirty threshold achieved universal speedup across all dirty ratios:

| Workload | `scalar` P50 (µs) | `full_opt` P50 (µs) | `dirty_opt` P50 (µs) | Speedup (`dirty_opt` vs `scalar`) | Effective FPS (`dirty_opt`) |
|---|---:|---:|---:|---:|---:|
| `gfx_1line_80cells` (1 line) | `26.47` | `17.42` (`1.52×`) | **`0.85`** | **`31.13×`** | **`1,176,277 FPS`** |
| `gfx_4lines_320cells` (4 lines) | `26.41` | `17.36` (`1.52×`) | **`3.31`** | **`7.97×`** | **`301,802 FPS`** |
| `gfx_full_2000cells` (full redraw) | `26.43` | `17.46` (`1.51×`) | **`17.40`** | **`1.52×`** | **`57,487 FPS`** |

### H3 — 64-bit Sparse Dirty-Block VFS WAL vs Full Snapshot (CONFIRMED)

| Workload | `wal_full` P50 (µs / Bytes) | `wal_sparse` P50 (µs / Bytes) | WAL Bytes Reduction | Speedup |
|---|---:|---:|---:|---:|
| `wal_1file_dirty` | `2.86 µs` (`145,504 B`) | **`0.01 µs`** (`664 B`) | **`-99.5%`** | **`260.47×`** |
| `wal_4files_dirty` | `2.86 µs` (`145,504 B`) | **`0.03 µs`** (`2,368 B`) | **`-98.4%`** | **`113.56×`** |
| `wal_16files_dirty` | `2.86 µs` (`145,504 B`) | **`0.10 µs`** (`9,184 B`) | **`-93.7%`** | **`29.19×`** |

## Open Optimization Targets for Contributors (U — UNCERTAIN / Next Frontier)
Because `physical_gpu_ready = false` in this sandbox, the following areas are explicitly **UNCERTAIN** and ready for community optimization:
1. **Physical GPU Compilation & Profiling**: Compile `experiments/v30/gno_v30_kernel.cu` with `nvcc -arch=sm_70+`, measure real SM occupancy, warp efficiency, and HBM/L2 bandwidth on physical NVIDIA GPUs.
2. **Direct Display Scanout**: Wire `uint32_t fb[128000]` directly into DRM/KMS, Vulkan/CUDA interop, or OpenGL PBO for zero-CPU-copy monitor output.
3. **Scalable VFS Extents & Persistent NVMe-GPUDirect Storage**: Extend `GNO_DIRECT_BLOCKS = 8` (2 KB/file) with indirect extent trees and GPUDirect Storage (GDS) backing.
4. **In-Kernel Self-Hosting Compiler & Preemptive Shell**: Move `GnoMiniAsm` and `GnoShell` command parsing from Python host wrappers directly into the persistent SM70+ megakernel loop.
