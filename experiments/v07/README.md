# v07 — GPU-native CUDA/OpenCL code generation, 32-lane warp atomic coalescing, and multi-scale autotuning

Stacked on v06 (#5). Emits self-contained CUDA C++ (SM70+ warp-coalesced `XADD` + persistent GPU-resident wave scheduler loop) and portable OpenCL C kernels directly from v06's basis-verified modular algebraic IR (`Z/2^32`, `Z/2^64`). Includes a CPU-executable C11 32-lane warp-coalescing reference simulator with exact hardware-independent architectural counters, plus multi-scale autotuning and unseen holdout benchmarks up to **65,536 tasks**. No physical GPU timing, power/energy, or security claim is made on CPU-only runs.

## Run

From repository root (tested on Python 3.11.2, NumPy 2.1.3, GCC 12.2.0; auto-detects `nvcc`/`nvidia-smi` when run on a CUDA GPU machine):

```sh
python experiments/v07/experiment.py --test --seed 1107
mkdir -p runs/v07
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v07/experiment.py --seed 1107 --budget 24 --reps 7 --out runs/v07/1107.json --csv runs/v07/1107.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v07/experiment.py --seed 1108 --budget 24 --reps 7 --out runs/v07/1108.json --csv runs/v07/1108.csv
```

No compiled binaries are committed. Existing output paths are rejected. Do not run with `python -O`.

## GPU Codegen & Warp Coalescing Architecture

- **CUDA C++ (`emit_cuda_kernel`)**: Emits standard grid-stride and persistent-wave (`persistent=True`) kernels. In persistent mode, lane 0 of each 32-lane warp claims the next 32-task wave via `atomicAdd(work_head, 32u)` and broadcasts via `__shfl_sync`, unifying v01's GPU-resident decentralized queue with v04's ACL/rollback and v06's sparse affine fusion. For single-`XADD` programs, uses SM70+ `__match_any_sync` + leader election (`__ffs`) + intra-warp exclusive prefix sum so each unique address in a 32-lane warp issues **at most 1 global `atomicAdd`**.
- **OpenCL C (`emit_opencl_kernel`)**: Emits portable `__kernel` code with 32/64-bit unsigned arithmetic (`cl_khr_int64_base_atomics` for 64-bit), sparse affine fusion, `live_io`, and per-owner ACL checks.
- **CPU Warp-Coalescing Exact Simulator (`emit_warp_coalesced_c`)**: Executes the exact 32-lane warp grouping, leader election, and exclusive prefix-sum coalescing algorithm in C11 on CPU, verified bit-for-bit against `v04.transactions.reference`, and records exact hardware-independent architectural counters (`global_atomics`, `naive_atomics`, `reg_bytes_io`, `faults`).

## Results

Two full CPU-only runs (seeds 1107 and 1108). Environment: Intel(R) Xeon(R) 6985P-C, Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, GCC 12.2.0 (`-O3 -march=native -fPIC -shared -std=c11`), `physical_gpu_ready=false` (`nvcc`/`nvidia-smi` absent), CPU affinity `[0]`, single-thread BLAS/OMP/MKL, clock unfixed.

### 1. Exact Hardware-Independent Warp Coalescing & Live-I/O Counters (`unseen_xadd`, 16,384 tasks)

| Width | Pattern | Naive Atomics | Coalesced Global Atomics | Atomic Reduction | Full Reg I/O (B) | `live_io` Reg I/O (B) | Reg I/O Saved | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | `hot` | 16,384 | **512** | **32.00x** | 1,048,576 | **458,752** | **56.2%** | 0 |
| 32 | `mixed` | 15,360 | **8,192** | **1.88x** | 1,015,808 | **446,464** | **56.0%** | 1,024 |
| 32 | `disjoint` | 15,360 | 15,360 | 1.00x | 1,015,808 | **446,464** | **56.0%** | 1,024 |
| 64 | `hot` | 16,384 | **512** | **32.00x** | 2,097,152 | **917,504** | **56.2%** | 0 |
| 64 | `mixed` | 15,360 | **8,192** | **1.88x** | 2,031,616 | **892,928** | **56.0%** | 1,024 |
| 64 | `disjoint` | 15,360 | 15,360 | 1.00x | 2,031,616 | **892,928** | **56.0%** | 1,024 |

All 16,384-task warp-coalesced outputs matched `v04.transactions.reference` bit-for-bit with zero mismatches.

### 2. Multi-Scale Unseen Holdout Timing (CPU-only, median µs range across seeds 1107 & 1108, 7 interleaved repeats)

| Width | Program / Pattern / N | `c_direct_aos` | `c_fused_soa` | `c_scan_soa256` | `single_scale` | `multi_scale` | `c_warp_coalesced` (CPU sim) |
|---|---|---:|---:|---:|---:|---:|---:|
| 32 | `unseen_xadd` / `hot` / 1,024 | 5.47–5.59 | 5.98–6.22 | **5.15–5.19** | 5.41–6.21 | 5.38–5.55 | 7.04–7.46 |
| 32 | `unseen_xadd` / `hot` / 4,096 | 11.23–11.59 | 13.34–13.53 | **9.61–9.78** | 11.19–13.31 | 10.25–11.22 | 16.37–16.69 |
| 32 | `unseen_xadd` / `hot` / 16,384 | 35.55–38.10 | 44.24–45.09 | **28.82–29.19** | 42.44–42.64 | 36.25–37.36 | 53.23–59.11 |
| 32 | `unseen_xadd` / `hot` / 65,536 | 149.97–187.13 | 166.62–184.19 | **121.92–139.77** | 168.22–183.55 | 156.82–163.04 | 212.82–222.69 |
| 32 | `unseen_tx` / `mixed` / 65,536 | 167.04–176.57 | 144.35–144.82 | **135.44–153.71** | 135.52–162.21 | 138.54–165.67 | — |
| 64 | `unseen_xadd` / `hot` / 1,024 | 5.89–6.02 | **5.77–5.80** | 5.94–6.30 | 6.04–6.09 | 6.01–6.16 | 9.28–9.51 |
| 64 | `unseen_xadd` / `hot` / 4,096 | 12.87–12.93 | 12.19–12.32 | **11.91–12.06** | 12.63–13.13 | 12.63–12.79 | 23.26–24.58 |
| 64 | `unseen_xadd` / `hot` / 16,384 | 42.94–44.51 | 43.36–43.66 | 44.67–45.50 | **42.14–42.18** | 42.25–42.39 | 85.65–86.46 |
| 64 | `unseen_xadd` / `hot` / 65,536 | 176.52–264.63 | **151.38–170.31** | 171.06–218.38 | 181.20–263.22 | 168.65–179.36 | 319.45–340.12 |
| 64 | `unseen_tx` / `mixed` / 65,536 | 176.88–256.34 | **154.09–188.96** | 155.14–180.08 | 174.33–253.10 | 175.04–179.51 | — |

Key findings:
- **65,536-task throughput (single CPU core)**: `c_scan_soa256` achieved **469–538 M tasks/s** (32-bit `unseen_xadd/hot`, 121.92–139.77 µs, **1.23–1.34x faster** than `c_direct_aos`) and **561–569 M tasks/s** at `n=16,384` (28.82–29.19 µs). On 64-bit `n=65,536`, `c_fused_soa` achieved **385–433 M tasks/s** (151.38–170.31 µs, **1.17–1.55x faster** than `c_direct_aos`).
- **Multi-scale vs. single-scale search (nuanced/mixed result)**: On seed 1108 (64-bit `n=65,536`), `multi_scale` discovered `layout='soa', live_io=True` for the large regime and ran **1.56x faster** than `single_scale` (168.65 µs vs. 263.22 µs on `unseen_xadd/hot`, and 179.51 µs vs. 253.10 µs on `unseen_tx/mixed`). On seed 1107, with only 12 random samples per regime (`budget/2`), `multi_scale` selected `aos` for `n=16,384` and did not beat `c_fused_soa`.
- **CPU warp simulator timing caveat**: `c_warp_coalesced` is slower in CPU wall-clock (212.8–340.1 µs at `n=65,536`) because a single CPU thread loops sequentially over 32 lanes to emulate hardware `__match_any_sync`. This CPU wall-clock cost must NOT be confused with physical GPU execution time.

## H/T/D/C/U

- **H**: (H1) 32-lane warp-level segmented prefix-sum coalescing preserves exact 32/64-bit v04 transaction semantics while cutting global atomics by 32x on hot addresses; (H2) multi-scale regime autotuning (`{1024, 16384}`) avoids v06's `n=4,096` AoS overfit and improves 65,536-task holdout performance over single-scale search.
- **T**: CUDA/OpenCL codegen structural checks (18 kernels/run), 36 warp-coalescing differential checks/run, exact architectural counter runs at `n=16,384`, equal-budget (24) single-scale vs. multi-scale search, and 7 interleaved timing repeats on unseen holdouts up to 65,536 tasks across seeds 1107 and 1108 (CPU-only, affinity `[0]`).
- **D**: **PASS** on H1 (0 mismatches, exact 32.0x global atomic reduction on `hot`, 1.88x on `mixed`, 56.0–56.2% register I/O byte reduction) and on 1.15–1.55x speedup of `c_scan_soa256`/`c_fused_soa` over `c_direct_aos` at `n=65,536`. **UNCERTAIN** on H2 (seed 1108 showed 1.56x gain over `single_scale`, while seed 1107 with 12 samples/regime missed `soa` on `n=16,384`) and on physical GPU timing/energy (no GPU present in this environment).
- **C**: Unfixed CPU clock variance at `n=65,536` (where 64-bit register buffers exceed L2 cache), small per-regime search budget (`12` samples), and single-threaded CPU emulation of warp primitives.
- **U**: Physical GPU execution, `nvcc` compilation, SM occupancy, HBM bandwidth, and power/energy are unmeasured in this CPU-only environment.

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v07/1107.json`: `849ebbddd6f60848d10c816bb4bad025cdfad900ad498398074a163a36b82898`
- `runs/v07/1108.json`: `7d092570e059c75018e7e187f105ad5a8bf83028ba8047601b57d590e9cd31a0`

Source fingerprints (SHA-256):
- `v07/gpu_codegen.py`: `c64794fce19a808fa4d43e5b754af91189e647d5456916ebf783da9f70e2b083`
- `v07/experiment.py`: `1f0043d078f40a85e27aabb77a4f0d96db30ae10873fc22cad0f2cc6b010f7f2`
- `v06/compiler.py`: `6998221c29698d1a5eacfd4d8923d6ac9cc198fe9d18cfa3da7d73c4281f23db`
- `v04/transactions.py`: `5c0be2850625de9785cbc4a0f07955818fe8705d4dcc98b4928a0ea03ec3f311`

## Remaining limits

Emitted `.cu` and `.cl` kernels have not yet been compiled with `nvcc`/OpenCL drivers or timed on physical GPU hardware in this environment; general multi-op CUDA transactions (`LOAD`/`STORE`/`CAS`) require an explicit cross-warp concurrency protocol (lock/dependency-level/TM) for strict serializability under concurrent GPU execution.

Next: run the emitted CUDA/OpenCL kernels on physical GPU hardware (measuring kernel latency, host-device transfer, SM utilization, and energy/J), and integrate v01–v07 into a unified v1.0 autonomous boot/runtime architecture comparing minimal-CPU vs. hostless designs.
