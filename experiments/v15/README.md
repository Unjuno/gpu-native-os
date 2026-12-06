# v1.5 — Zero-Generality-Tax General-Purpose GPU-Native OS (`jit_hostless_v2`)

Stacked on v1.4. Eliminates the generality tax of executing **arbitrary user-submitted bytecode** (with conditional branches, bounded loops, gas limits, IPC, dynamic process spawning, ACLs, and WAL crash recovery) using four general-purpose load-time compiler analyses—with **zero hardcoded application IDs**:

1. **Static Bounded-Loop & Gas-Safety Prover**: Detects constant-trip loops (e.g., `SET r4, 4; SET r6, 1; ... SUB r4, r6; JNZ r4, L`), proves `max_steps <= gas_limit`, eliminates per-instruction runtime `steps++` checks, and lowers the loop to a structured `for` loop for compiler unrolling and SIMD vectorization.
2. **Static Non-Termination Detector**: Detects loop-invariant non-zero back-edge conditions (`prog_5` adversarial infinite loop) and emits an **O(1) deterministic gas-trap** with zero loop iterations and zero side effects.
3. **Automatic Live-Register I/O Elimination**: Computes exact `read_regs` and `written_regs` per user program, avoiding redundant 8-register SoA loads/stores.
4. **Wave-Homogeneous Specialization + Pure-Compute SIMD Vectorization**: Hoists `prog_id` dispatch outside homogeneous 32-lane waves and emits branchless, contiguous-I/O vectorizable loops for any pure-compute, gas-safe user program (verified by GCC `-fopt-info-vec-optimized`: **19 vectorized loops** at 32-bit and 64-bit).

CPU-only verification and timing; no physical GPU timing, PCIe/NVLink sync latency, HBM bandwidth, power/energy, or bare-metal firmware boot claims.

## Run

From repository root (tested on Python 3.11.2, NumPy 2.1.3, GCC 12.2.0):

```sh
python experiments/v15/experiment.py --test --seed 1710
mkdir -p runs/v15
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v15/experiment.py --seed 1710 --reps 15 --out runs/v15/1710.json --csv runs/v15/1710.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v15/experiment.py --seed 1711 --reps 15 --out runs/v15/1711.json --csv runs/v15/1711.csv
```

No compiled binaries are committed. Existing output paths are rejected. Do not run with `python -O`.

## Results (65,536 Root Processes / 77,824 Total Executed Processes, Seeds 1710 & 1711, 15 Interleaved Repeats)

Environment: Intel(R) Xeon(R) 6985P-C (AVX-512), Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, GCC 12.2.0 (`-O3 -march=native -fPIC -shared -std=c11`), `physical_gpu_ready=false`, CPU affinity `[0]`, single-thread BLAS/OMP/MKL, clock unfixed. Raw per-repeat samples are in `experiments/v15/measurements-65536.csv`.

Verification: `test_v05`–`test_v15` (all 9 test suites) PASS; 18 automatic affine-basis proofs/run, 1 static infinite-loop trap proved (`prog_5`), 1 pure-compute bounded-loop SIMD program auto-detected (`prog_1`), 36 architecture comparisons/run (including 24 mid-flight crash-recovery checks/run at `crash_after_wave` ∈ {3, 6}), and all benchmarks matched `general_os_reference` bit-for-bit on `mem`, `nv_mem`, `ipc_val`, and `io_ring` with **zero mismatches** and **zero phantom/duplicate I/O**.

| Width | Engine | P50 (µs) | P95 (µs) | P99 (µs) | Throughput (M proc/s) | Speedup vs. Interp | Host Syncs | Global Atomics | WAL Words Copied |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | `bytecode_interp` | 2,397.65–2,414.53 | 2,528.15–2,609.95 | 2,658.99–2,673.12 | 32.2–32.5 | 1.00x | 2,433 | 28,672 | 32,896 |
| 32 | `jit_hostless_v1` | 1,046.72–1,064.01 | 1,135.05–1,137.08 | 1,188.59–1,211.14 | 73.1–74.4 | 2.25–2.31x | **1** | **5,120** | **17,472** |
| 32 | `jit_hostless_v2` | **337.69–362.46** | **386.74–506.21** | **417.48–543.07** | **214.7–230.5** | **6.66–7.10x** | **1** | **5,120** | **17,472** |
| 64 | `bytecode_interp` | 2,289.18–2,303.96 | 2,585.57–2,634.99 | 2,804.33–3,206.74 | 33.8–34.0 | 1.00x | 2,433 | 28,672 | 32,896 |
| 64 | `jit_hostless_v1` | 848.05–879.08 | 1,072.81–1,116.98 | 1,158.72–1,229.98 | 88.5–91.8 | 2.62–2.70x | **1** | **5,120** | **17,472** |
| 64 | `jit_hostless_v2` | **464.12–501.39** | **556.65–631.29** | **575.39–793.59** | **155.2–167.7** | **4.57–4.96x** | **1** | **5,120** | **17,472** |

At 16,384 root processes (19,456 total processes), `jit_hostless_v2` reaches **7.26–7.43x** speedup at 32-bit (`81.83–83.01 µs` vs. `603.03–608.22 µs`) and **5.63–5.65x** speedup at 64-bit (`104.20–104.77 µs` vs. `589.14–590.33 µs`).

## H/T/D/C/U

- **H**: Adding static loop-bound/gas-safety proofs, static infinite-loop trapping, automatic live-register I/O, and wave-homogeneous pure-compute SIMD emission to the general-purpose bytecode JIT will accelerate arbitrary user-submitted OS workloads by >4.5x (64-bit) to >6.5x (32-bit) over a C11 bytecode VM while preserving `host_syncs = 1`, 5.60x atomic reduction, 46.9% WAL reduction, and bit-exact crash recovery.
- **T**: 32/64-bit differential + mid-flight crash-recovery suite across 6 arbitrary programs (36 arch comparisons, 24 crash checks/run); GCC `-fopt-info-vec-optimized` audit; 15 interleaved timing repeats across 1,024 / 16,384 / 65,536 root processes (up to 77,824 processes), 2 seeds (1710, 1711), CPU affinity `[0]`.
- **D**: **PASS** on bit-exact functional equivalence, crash recovery, static gas/non-termination proofs, GCC vectorization (19 loops), **6.66–7.10x** speedup at 32-bit (**214.7–230.5 M proc/s**) and **4.57–4.96x** speedup at 64-bit (**155.2–167.7 M proc/s**) over C11 bytecode VM, 2,433x `host_syncs` reduction, 5.60x `global_atomics` reduction, and 46.9% WAL reduction. **UNCERTAIN** on physical GPU warp divergence, PCIe/NVLink sync latency, HBM bandwidth, and energy efficiency.
- **C**: Static loop-bound analysis currently covers single-back-edge constant-trip `JNZ` loops; data-dependent loops automatically fall back to runtime `gas_limit` enforcement without losing correctness.
- **U**: CPU-only VM (`physical_gpu_ready=false`); single-core affinity `[0]`; unfixed CPU clock; no physical GPU or hardware NVMe WAL.

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v15/1710.json`: `1fea228b58a7657c867094a4368f6d4aacf690d1fc2b46f8e0c2124d3b1d4966`
- `runs/v15/1711.json`: `3fc6a314d4dfb1c24eed79c9e237f09e4e612d4f80a124254cb06a775b62f7b0`

Source fingerprints (SHA-256):
- `experiments/v15/runtime.py`: `68118d6292241c1dc8c8ac83960c346d8d2c2092b7e593fd01e404851160cdb2`
- `experiments/v15/experiment.py`: `2b1972e7a2a17293a213be9ae63fa49cb8c40e6bd50a8b062460ed65e77b9a62`
- `experiments/v14/runtime.py`: `d5d544b1fa82e2d814bbd63712ac68e88d75e48592e7318aa338ef797a081a48`
