# GPU-Native OS (`gpu-native-os`)

> **Vision**: Abandon legacy CPU-centric OS stacks and build a **first-principles GPU-Native OS kernel** — where scheduling, virtual memory, hierarchical storage (`GNO-VFS`), cold-boot disk images (`GNO-FSIMG`), terminal rendering (`GNO-TTY`/`GNO-GFX`), high-level compilation (`GNO-C`), zero-copy IPC (`GNO-IPC`), N-stage zero-materialization collective DAGs (`GNO-DAG`), and parallel execution live natively on GPU-friendly flat arrays with zero host pointers.

## Developer Quickstart (Try the OS CLI in 5 Seconds)

```bash
# Boot the interactive GPU-Native OS v3.5 CLI (with optional persistent .gnoi disk image)
python3 -m experiments.v35.cli --interactive --image my_gpu_os.gnoi

# Run the cold-boot persistence + in-OS editor + 3-stage collective DAG demo & export PNG
python3 -m experiments.v35.cli --demo --save-png experiments/v35/gno_v35_terminal.png

# Run all 26 verified regression suites (v0.5 through v3.5)
python3 -m unittest discover -s tests -v

# Compile the unified SM70+ CUDA megakernel on a machine with an NVIDIA GPU
nvcc -O3 -arch=sm_70 -c experiments/v35/gno_v35_megakernel.cu -o gno_v35_megakernel.o
```

## Architecture Overview

Every subsystem shares a flat, zero-host-pointer C11/CUDA ABI (`experiments/v30/kernel_abi.h` → `v31` → `v32` → `v33` → `v34/kernel_abi_v34.h`) verified bit-for-bit against independent pure-Python reference oracles:

| Layer | Implementation | Key First-Principles Design |
|---|---|---|
| **Microkernel Core (`v2.3`–`v2.6`)** | `experiments/v26/` | Flat `8×N` SoA (dead-register plane skipping), 48-byte register-resident 3-tier priority bitmask (`pmask[3][2]`), multi-tenant ACID Pub/Sub, 64-bit sparse WAL (**171.41 M tasks/s** 32b, **136.75 M tasks/s** 64b) |
| **Hierarchical Filesystem (`GNO-VFS`)** | `experiments/v30/` | Flat `256` inodes + `512 × 256B` blocks, 64-bit sparse dirty-inode/block WAL (**-99.5% bytes**, **260×** faster commit), bit-exact crash rollback |
| **GPU Terminal & Framebuffer (`GNO-TTY` / `GNO-GFX`)** | `experiments/v30/` | `80×25` text grid → `640×200` RGBA32 (`128,000` pixels) from `1 KB` 8×8 font ROM; adaptive 64-bit dirty-cell bitmask rasterizer (**0.85 µs / 1.17M FPS** for 1-line updates, **31.13×** vs scalar) |
| **Interactive Shell & Native SIMD/JIT (`GNO-Shell`)** | `experiments/v31/` | `ls`, `cd`, `mkdir`, `cat`, `write`, `rm`, `sync`, `crash_test`, `ps`, `sh`, pipes (`\| grep`, `\| wc`), and 3-backend native executor (`interp` / 256-lane L1d SoA / fused JIT up to **12.69 B tasks/s** on `vecadd.gno`) |
| **High-Level Language (`GNO-C`)** | `experiments/v32/` | Built-in `cc` compiler (`let`, `for`, `if/else` lowered to warp-divergence-free predicated `SEL` ops) reaching **3.03 B tasks/s (403.68×)** on `collatz.gnoc` and **7.00 B tasks/s (240.00×)** on `clamp.gnoc` |
| **Zero-Copy GPU IPC (`GNO-IPC`)** | `experiments/v33/` | Multi-process `in0` stream pipes (`dag <binA> <binB> <N>`), 1 KB L1d zero-copy ring (**20.91×**), and register-fused vertical DAG JIT (**3.48 B tasks/s**, **280.30×**, **0 B** intermediate pipe RAM traffic) |
| **N-Stage Collective DAGs (`GNO-DAG`)** | `experiments/v34/` | Arbitrary N-stage pipelines (`dag_n <b1> <b2> [b3..] <N>`) with 5 inline reductions (`SUM`/`XOR`/`MIN`/`MAX`/`COUNT_NZ`), decoupled 256-lane AVX-512 map+reduce (**2.21 B tasks/s**, **233.14×**, **0 B** DRAM traffic vs 2.1 MB staged copy) |
| **Persistent Disk Images & Editor (`GNO-FSIMG`)** | `experiments/v35/` | Bitmask-compacted `GNOI` disk images (`save_img`/`load_img`, **-95.9%** size vs raw dump, SHA-256 corruption rejection, 100% bit-exact cold-boot restore) + in-OS `edit`/`head` source editor |
| **SM70+ CUDA Megakernel** | `experiments/v35/gno_v35_megakernel.cu` | `__constant__` font ROM, 1-thread/pixel & `__ballot_sync` dirty GFX rasterizers, parallel sparse WAL commit, persistent CLI command ring, 16-reg predicated `GNO-C`, `gno_ipc_fused_dag_cuda`, `__shfl_down_sync` `gno_dag_nstage_reduce_cuda`, and warp-cooperative `gno_vfs_compact_image_cuda` |

## Honest Hardware Boundary & Open Contributor Optimization Targets

All verified timings above were measured on an `Intel(R) Xeon(R) 6985P-C` (AVX-512, single core, `gcc 12.2.0 -O3 -march=native`, `physical_gpu_ready = false`). Physical NVIDIA GPU metrics are explicitly **UNCERTAIN** and open for community optimization:
1. **Physical GPU Profiling (`nvcc -arch=sm_70+`)**: Benchmark `gno_v35_megakernel.cu` on Volta/Ampere/Hopper/Blackwell GPUs (SM occupancy, warp efficiency, HBM bandwidth).
2. **Direct Display Scanout**: Bind `uint32_t fb[128000]` directly to DRM/KMS, Vulkan/CUDA interop, or OpenGL PBO for zero-CPU-copy display output.
3. **Scalable Storage**: Extend `GNO-VFS` with indirect extent trees and GPUDirect Storage (GDS) NVMe persistence using `gno_vfs_compact_image_cuda`.
4. **In-Kernel Self-Hosting**: Move `GNO-Shell` command parsing and `GNO-C` compilation from host Python wrappers into the persistent CUDA megakernel.
