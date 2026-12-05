# GPU-Native OS v3.1 — Unified VFS + Native C11/JIT SIMD Process Executor + Shell Pipes/Scripts + Unified SM70+ CUDA Megakernel

v3.1 eliminates the host Python execution bottleneck from v3.0's `run` command by unifying `GNO-VFS` directly with a **native C11 parallel bytecode execution engine** (`interp` / 256-lane L1d-tiled Flat-SoA `soa` / on-the-fly fused `jit`), a **real dynamic process table (`ps`)**, **shell pipelines (`| grep`, `| wc`)**, **VFS shell scripts (`sh <script.sh>`)**, and a **unified SM70+ CUDA megakernel (`gno_v31_megakernel.cu`)**.

## Developer Quickstart

```bash
# 1. Run the automated developer pipeline (pipes + compile + 65,536-task JIT run + live bench + ps)
python3 -m experiments.v31.cli --demo --save-png experiments/v31/gno_v31_terminal.png

# 2. Boot into the interactive v3.1 GNO-Shell REPL
python3 -m experiments.v31.cli --interactive

# 3. Run full bit-exactness verification & 15-repeat 65,536-task benchmarks
python3 experiments/v31/experiment.py

# 4. Run all 22 regression test suites (v0.5 through v3.1)
python3 -m unittest discover -s tests -v

# 5. Compile the unified SM70+ CUDA megakernel on a physical NVIDIA GPU
nvcc -O3 -arch=sm_70 -c experiments/v31/gno_v31_megakernel.cu -o gno_v31_megakernel.o
```

## Hypotheses, Verification & Benchmarks (H / T / D / C / U)

- **Environment**: `Intel(R) Xeon(R) 6985P-C` (AVX-512), `Linux-6.12.105+-x86_64`, Python `3.11.2`, `gcc 12.2.0` (`-O3 -march=native -fPIC -shared -std=c11`), CPU affinity `[0]`, 15 interleaved repeats per workload, `physical_gpu_ready = false`.
- **Raw Data**: [`measurements-v31.csv`](./measurements-v31.csv)

### H1 — Bit-Exact Multi-Backend Equivalence & Shell Integration (CONFIRMED)
- Across both user programs (`vecadd.gno`, `hash32.gno`) at `n = 4,096` and `n = 65,536`, all four execution engines (`execute_gnob_reference` Python scalar oracle, C11 AoS `interp`, C11 256-lane L1d-tiled Flat-SoA `soa`, and On-the-Fly C11 `jit`) produced **100% bit-exact** `r0_sum`, `r0_xor`, sample outputs, and full-array `r0_sha256` digests.
- Shell pipelines (`cat /home/hash32.gno | grep XOR`, `ls /home | wc`), VFS script execution (`sh /home/dev_pipeline.sh`), live `bench`, and dynamic process table (`ps`) all passed end-to-end.
- Full CI regression (`test_v05`–`test_v31`): **22/22 PASS** (`65.898s`).

### H2 — Zero-Generality-Tax Speedup for User VFS Programs (CONFIRMED)
Executing 65,536 parallel 32-bit tasks straight out of `GNO-VFS` on a single core (15 interleaved repeats, P50):

| Program | `interp` (C11 AoS) P50 | `soa` (256-lane L1d Flat-SoA) P50 | `jit` (On-the-Fly Fused SIMD) P50 | Speedup (`soa` / `jit` vs `interp`) |
|---|---:|---:|---:|---:|
| `vecadd.gno` | `877.15 µs` (`74.7 M/s`) | **`39.59 µs`** (`1,655.5 M/s`) | **`5.16 µs`** (**`12,690.9 M/s`**) | **`22.16×` / `169.86×`** |
| `hash32.gno` | `966.68 µs` (`67.8 M/s`) | **`43.22 µs`** (`1,516.2 M/s`) | **`8.00 µs`** (**`8,187.9 M/s`**) | **`22.36×` / `120.77×`** |

*Note*: One-time JIT compilation cost (~35 ms via `gcc`) is amortized over repeated runs via SHA-256 bytecode caching in `_JIT_CACHE`.

### H3 — Unified SM70+ CUDA Megakernel & Open Targets (U — UNCERTAIN)
- `experiments/v31/gno_v31_megakernel.cu` unifies `gno_gfx_rasterize_full_cuda`, `gno_gfx_rasterize_dirty_cuda`, `gno_vfs_sparse_wal_commit_cuda`, `gno_persistent_cli_megakernel`, and `gno_exec_gnob_cuda` under `kernel_abi_v31.h`.
- Because `physical_gpu_ready = false`, real `nvcc` execution, SM occupancy, HBM bandwidth, and DRM/KMS direct display scanout remain **UNCERTAIN** and open for community GPU benchmarking.
