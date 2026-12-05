# GPU-Native OS (`gpu-native-os`)

> **Vision**: Abandon legacy CPU-centric OS stacks and build a **first-principles GPU-Native OS kernel** — where scheduling, preemption, virtual memory, hierarchical storage (`GNO-VFS`), persistent disk images (`GNO-FSIMG`), zero-copy IPC/SHM, terminal rendering (`GNO-TTY`/`GNO-GFX`), high-level compilation (`GNO-C`), and parallel multi-SM execution live natively on GPU-friendly flat arrays with zero host pointers.

## Developer Quickstart (Try the OS CLI in 5 Seconds)

```bash
# Boot the interactive GPU-Native OS v3.7 CLI (Preemptive GNO-SCHED + Zero-Copy GNO-SHM + Persistent GNO-FSIMG)
python3 -m experiments.v37.cli --interactive --image my_gpu_os.gnoi

# Run the automated multi-tenant preemption demo & export a live 640x200 GPU RGBA32 framebuffer screenshot
python3 -m experiments.v37.cli --demo --save-png experiments/v37/gno_v37_terminal.png

# Run all 28 verified regression suites (v0.5 through v3.7)
python3 -m unittest discover -s tests -v

# Compile the SM70+ CUDA preemptive megakernel on a machine with an NVIDIA GPU
nvcc -O3 -arch=sm_70 -c experiments/v37/gno_v37_preemptive_megakernel.cu -o gno_v37_preemptive_megakernel.o
```

## Architecture Overview

Every subsystem shares a flat, zero-host-pointer C11/CUDA ABI verified bit-for-bit against independent pure-Python reference oracles:

| Layer | Implementation | Key First-Principles Design |
|---|---|---|
| **Microkernel Core (`v2.3`–`v2.6`)** | `experiments/v26/` | Flat `8×N` SoA (dead-register plane skipping), 48-byte register-resident 3-tier priority bitmask (`pmask[3][2]`), multi-tenant ACID Pub/Sub, 64-bit sparse WAL (**171.41 M tasks/s** 32b, **136.75 M tasks/s** 64b) |
| **Hierarchical Filesystem (`GNO-VFS`)** | `experiments/v30/` | Flat `256` inodes + `512 × 256B` blocks, 64-bit sparse dirty-inode/block WAL (**-99.5% bytes**, **260×** faster commit), bit-exact crash rollback |
| **GPU Terminal & Framebuffer (`GNO-TTY` / `GNO-GFX`)** | `experiments/v30/` | `80×25` text grid → `640×200` RGBA32 (`128,000` pixels) from `1 KB` 8×8 font ROM; adaptive 64-bit dirty-cell bitmask rasterizer (**0.85 µs / 1.17M FPS** for 1-line updates, **31.13×** vs scalar) |
| **Interactive Shell & Native SIMD/JIT (`GNO-Shell`)** | `experiments/v31/` | `ls`, `cd`, `mkdir`, `cat`, `write`, `rm`, `sync`, `crash_test`, `ps`, `sh`, pipes (`\| grep`, `\| wc`), and 3-backend native executor (`interp` / 256-lane L1d SoA / fused JIT up to **12.69 B tasks/s** on `vecadd.gno`) |
| **High-Level Language (`GNO-C`)** | `experiments/v32/` | Built-in `cc` compiler (`let`, `for`, `if/else` lowered to warp-divergence-free predicated `SEL` ops) reaching **3.03 B tasks/s (403.68×)** on `collatz.gnoc` and **7.00 B tasks/s (240.00×)** on `clamp.gnoc` |
| **Zero-Copy IPC & N-Stage Collective DAGs (`GNO-IPC` / `GNO-DAG`)** | `experiments/v33/`, `v34/` | Multi-process `in0` stream pipes (`dag`, `dag_n`) with decoupled 256-lane AVX-512 map+reduce (`SUM`/`XOR`/`MIN`/`MAX`/`COUNT_NZ`), **2.21–3.48 B tasks/s**, **0 B** intermediate DRAM traffic |
| **Cold-Boot Disk Persistence (`GNO-FSIMG`)** | `experiments/v35/`, `v36/` | Sparse bitmask-compacted `GNOI` images (`save_img`/`load_img`/`--image`, **-95.9%** size, SHA-256 tamper rejection); native C11 `__builtin_ctzll` engine at **2.86 µs** (**57.9×** faster than Python) |
| **Multi-Core/SM Worker Pool (`GNO-MP`)** | `experiments/v36/` | Persistent lock-free `pthread` SM pool (`nproc`, `dag_mp`, 64B cache-line-isolated `WorkerAcc`), **4.67 B tasks/s** (**2.02×** scaling on 2 cores for `1,048,576` tasks, **0 B** DRAM) |
| **Preemptive Tile Scheduler & Shared Memory (`GNO-SCHED` / `GNO-SHM`)** | `experiments/v37/` | 32-slot lock-free 4-priority bitmask (`__builtin_ctz` / CUDA `__ffs`), zero-register-spill tile preemption cutting `P0` Head-of-Line latency **111.53×** (`937.40 µs → 8.40 µs`) with only **+4.61%** makespan overhead vs static, plus named zero-copy `GNO-SHM` channels (`sched`, `top`, `sched_bench`, `shm`) |
| **SM70+ CUDA Megakernels** | `experiments/v30`–`v37/*.cu` | `__constant__` font ROM, `__ballot_sync` dirty GFX rasterizers, parallel sparse WAL, 16-reg predicated `GNB2` execution, `__shfl_down_sync` N-stage reductions, and warp-cooperative `gno_v37_preemptive_megakernel` |

## Honest Hardware Boundary & Open Contributor Optimization Targets

All verified timings above were measured on an `Intel(R) Xeon(R) 6985P-C` (AVX-512, 2 online cores, `gcc 12.2.0 -O3 -march=native -pthread`, `physical_gpu_ready = false`). Physical NVIDIA GPU metrics are explicitly **UNCERTAIN** and open for community optimization:
1. **Physical GPU Profiling (`nvcc -arch=sm_70+`)**: Benchmark `gno_v37_preemptive_megakernel.cu` on Volta/Ampere/Hopper/Blackwell GPUs (SM occupancy, warp efficiency, HBM bandwidth, real hardware preemption jitter).
2. **Direct Display Scanout**: Bind `uint32_t fb[128000]` directly to DRM/KMS, Vulkan/CUDA interop, or OpenGL PBO for zero-CPU-copy display output.
3. **Scalable Storage**: Extend `GNO-VFS` / `GNO-FSIMG` with indirect extent trees and GPUDirect Storage (GDS) NVMe persistence.
4. **In-Kernel Self-Hosting**: Move `GNO-Shell` command parsing and `GNO-C` compilation from host Python wrappers into the persistent CUDA megakernel.
