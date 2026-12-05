# Contributing & Optimization Guide (`gpu-native-os`)

`gpu-native-os` is now at **v4.0 (Developer-Ready 5-Pillar CLI)** — all core OS subsystems (`GNO-VFS`/`GNO-FSIMG`, `GNO-TTY`/`GNO-GFX`, `GNO-C`/`GNO-DAG`/`GNO-MP`, `GNO-SCHED`/`GNO-SHM`, `GNO-MM`, and `GNO-NET`) are implemented, bit-exact against independent pure-Python reference oracles, and ready for community optimization.

## Engineering Rules (Non-Negotiable)
1. **Correctness Before Performance**: Every optimization must pass 100% bit-exact verification against its independent scalar Python oracle (`python3 -m unittest discover -s tests -v`). Never relax assertions or weaken tolerance checks.
2. **H/T/D/C/U Scientific Protocol**: Document every optimization PR with **Hypothesis (H)**, **Testbed (T)**, **Data (D)** (raw per-repeat CSV + SHA-256), **Conclusions (C)**, and **Uncertainties (U)**. Record failed or mixed hypotheses honestly.
3. **Zero Hardware Fabrication**: Never conflate CPU AVX-512 emulation numbers (`physical_gpu_ready = false`) with physical NVIDIA GPU numbers (`physical_gpu_ready = true`).

## How to Run & Submit Physical GPU (`nvcc`) Benchmarks
On any Linux/Windows machine with an NVIDIA GPU (Volta `sm_70` through Blackwell `sm_100+`):
```bash
# 1. Verify all 31 Python/C11 regression suites
python3 -m unittest discover -s tests -v

# 2. Build & run the turnkey physical GPU SM70+ benchmark harness
make -C experiments/v40 gpu-bench ARCH=sm_80   # adjust ARCH for your GPU (sm_70/sm_80/sm_89/sm_90)
```
Copy the JSON output from `./gno_v40_gpu_bench` into your PR along with `nvidia-smi` and `nvcc --version`.

## High-Impact Open Optimization Targets
1. **Physical GPU Profiling**: Occupancy tuning (`__launch_bounds__`), L2 atomic contention analysis for `GNO-MM`, and real hardware preemption jitter for `GNO-SCHED`.
2. **Zero-Copy Display Scanout**: Bind `GNO-GFX` (`uint32_t fb[128000]`) directly to DRM/KMS, Vulkan-CUDA external memory, or OpenGL PBO.
3. **GPUDirect Storage (GDS) & RDMA**: Wire `GNO-FSIMG` to `cuFileRead`/`cuFileWrite` and `GNO-NET` to DOCA GPUNetIO / DPDK `gpudev`.
4. **In-Kernel Self-Hosting**: Port `GNO-Shell` command parsing and `GNO-C` compilation into the persistent CUDA megakernel.
