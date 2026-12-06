# GPU-Native OS (`gpu-native-os`) — v4.2 Self-Hosting & Shootdown-Free VM Platform

> **Vision**: Abandon legacy CPU-centric OS stacks and build a **first-principles GPU-Native OS kernel** — where scheduling/preemption, shootdown-free virtual memory (`GNO-VM`), lock-free memory allocation (`GNO-MM`), hierarchical persistent storage (`GNO-VFS`/`GNO-FSIMG`), zero-copy networking (`GNO-NET`), and in-kernel self-hosting CLI (`GNO-SELF` + `GNO-C`) live natively on GPU-friendly flat arrays with zero host pointers.

## Developer Quickstart (Try the OS CLI in 5 Seconds)

```bash
# Boot the interactive GPU-Native OS v4.2 CLI (GNO-VM + GNO-SELF + Full 5-Pillar Platform)
python3 -m experiments.v42.cli --interactive --image my_gpu_os.gnoi

# Run the automated GNO-VM shootdown-free virtual memory demo & export a live 640x200 GPU RGBA32 screenshot
python3 -m experiments.v42.cli --demo --save-png experiments/v42/gno_v42_terminal.png

# Run all 33 verified regression suites (v0.5 through v4.2)
python3 -m unittest discover -s tests -v

# Build & run the turnkey physical NVIDIA GPU (SM70+) benchmark harness
make -C experiments/v40 gpu-bench ARCH=sm_80
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the H/T/D/C/U scientific protocol and how to submit physical GPU (`nvcc`) or optimization PRs. A ready-to-enable GitHub Actions CI template is included at [`experiments/v40/ci-workflow-template.yml`](experiments/v40/ci-workflow-template.yml).

## Architecture Overview (Complete GPU-Native OS Stack)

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
| **Preemptive Tile Scheduler & Shared Memory (`GNO-SCHED` / `GNO-SHM`)** | `experiments/v37/` | 32-slot lock-free 4-priority bitmask (`__builtin_ctz` / CUDA `__ffs`), zero-register-spill tile preemption cutting `P0` Head-of-Line latency **111.53×** (P50; up to **197.4×** in v4.0 scorecard) with **+4.61%** makespan overhead (`sched`, `top`, `sched_bench`, `shm`) |
| **Warp-Coalesced Slab Allocator (`GNO-MM`)** | `experiments/v38/` | 2-level 64-bit bitmap slab arena (`4,096 × 256 B`), 32-lane warp-coalesced CAS reaching **345.98–424.2 M alloc+free pairs/s** (**29.25×–48.2×** vs mutex free-list, **32.0×** fewer atomics) + O(1) capability UAF/Double-Free rejection (`free`, `mem`, `mm_bench`, `mm_test`) |
| **Zero-Copy Networking Dataplane (`GNO-NET`)** | `experiments/v39/` | 64B-aligned Flat-SoA GPUDirect RDMA packet ring (zero `sk_buff`), branchless 4-rule ACL + DDoS SYN-flood filter + RSS flow-hash hitting **1,052.6–1,404.8 Mpps** (**8.33×** P50 vs branching AoS, **1.78×** 2-core scaling) (`ifconfig`, `netstat`, `ping`, `net_bench`) |
| **Unified Platform & Physical GPU Kit (`v4.0`)** | `experiments/v40/` | Single-command 5-pillar `sysbench`, `sysinfo`, `cuda_audit`, turnkey `gno_v40_gpu_bench.cu` + `Makefile`, CI template, and `CONTRIBUTING.md` |
| **In-Kernel Self-Hosting Shell Ring (`GNO-SELF` `v4.1`)** | `experiments/v41/` | Zero-host-wrapper flat `GnoCmdRing` + O(1) FNV-1a opcode parser executing **28.15 M OS syscalls/s** (**35.5 ns/cmd**, **11.70×** vs host Python shell) (`sh_native`, `selfhost_bench`) + SM70+ `gno_v41_selfhost_megakernel.cu` |
| **Shootdown-Free Virtual Memory & Warp-TLB (`GNO-VM` `v4.2`)** | `experiments/v42/` | 2-level flat GPU page table + 64-entry epoch-tagged Warp-TLB sustaining **1,116.6 M translations/s** (`95.52%` TLB hit rate) with **0-IPI** O(1) epoch invalidation on `mprotect`/`munmap` (`vmstat`, `vm_test`, `vm_bench`) + SM70+ `__shared__` `gno_v42_vm_megakernel.cu` |

## Honest Hardware Boundary & Open Contributor Optimization Targets

All verified timings above were measured on an `Intel(R) Xeon(R) 6985P-C` (AVX-512, 2 online cores, `gcc 12.2.0 -O3 -march=native -pthread`, `physical_gpu_ready = false`). Physical NVIDIA GPU metrics are explicitly **UNCERTAIN** and open for community optimization via `make -C experiments/v40 gpu-bench`.
