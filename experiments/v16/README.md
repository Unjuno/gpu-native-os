# v1.6 — Anti-Poisoning Predicated SIMD & Auto-Split Stateful JIT (`jit_hostless_v3`)

Stacked on v1.5. Evaluates two additional compiler transformations on top of `jit_hostless_v2` for arbitrary user-submitted bytecode:
1. **Anti-Poisoning Predicated Wave Compaction**: filters statically-trapped adversarial lanes (`prog_5`) into a 32-bit validity bitmask so co-scheduled pure-SIMD honest programs (`prog_1`) still execute via AVX-512 SIMD.
2. **Automatic Pure-Prefix Stage Splitting**: splits straight-line stateful programs (`prog_0`, `prog_2`, `prog_3`) into a branchless AVX-512 Stage-1 prefix (writing to aligned wave scratchpad `sp[REGS][32]`) followed by a minimal Stage-2 state update, plus hoisted homogeneous Phase-B child dispatch.

CPU-only verification and timing; no physical GPU timing, PCIe/NVLink sync latency, HBM bandwidth, power/energy, or bare-metal firmware boot claims.

## Run

From repository root (tested on Python 3.11.2, NumPy 2.1.3, GCC 12.2.0):

```sh
python experiments/v16/experiment.py --test --seed 1810
mkdir -p runs/v16
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v16/experiment.py --seed 1810 --reps 15 --out runs/v16/1810.json --csv runs/v16/1810.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v16/experiment.py --seed 1811 --reps 15 --out runs/v16/1811.json --csv runs/v16/1811.csv
```

No compiled binaries are committed. Existing output paths are rejected. Do not run with `python -O`.

## Results (65,536 Root Processes / 77,824 Total Executed Processes, Seeds 1810 & 1811, 15 Interleaved Repeats)

Environment: Intel(R) Xeon(R) 6985P-C (AVX-512), Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, GCC 12.2.0 (`-O3 -march=native -fPIC -shared -std=c11`), `physical_gpu_ready=false`, CPU affinity `[0]`, single-thread BLAS/OMP/MKL, clock unfixed. Raw per-repeat samples are in `experiments/v16/measurements-65536.csv`.

Verification: `test_v05`–`test_v16` (all 10 test suites) PASS; 18 automatic affine-basis proofs/run, 3 stateful programs auto-split, 38–39 GCC vectorized loops, 48 architecture comparisons/run (including 32 mid-flight crash-recovery checks/run), and zero mismatches or phantom I/O.

| Width | Engine | P50 (µs) | P95 (µs) | P99 (µs) | Throughput (M proc/s) | Speedup vs. Interp | Host Syncs | Global Atomics | WAL Words Copied |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | `bytecode_interp` | 2,358.77–2,370.76 | 2,463.34–2,518.78 | 2,534.60–2,582.31 | 32.8–33.0 | 1.00x | 2,433 | 28,672 | 32,896 |
| 32 | `jit_hostless_v1` | 1,040.20–1,060.99 | 1,090.38–1,204.37 | 1,136.91–1,254.14 | 73.4–74.8 | 2.23–2.27x | **1** | **5,120** | **17,472** |
| 32 | `jit_hostless_v2` | **313.91–347.59** | 394.79–438.92 | 424.02–470.98 | **223.9–247.9** | **6.79–7.55x** | **1** | **5,120** | **17,472** |
| 32 | `jit_hostless_v3` | 333.85–355.71 | **370.73**–445.84 | **383.79**–489.73 | 218.8–233.1 | 6.63–7.10x | **1** | **5,120** | **17,472** |
| 64 | `bytecode_interp` | 2,290.37–2,338.08 | 2,688.74–2,871.01 | 3,044.19–3,538.35 | 33.3–34.0 | 1.00x | 2,433 | 28,672 | 32,896 |
| 64 | `jit_hostless_v1` | 680.40–810.49 | 854.15–1,119.08 | 1,131.07–1,289.76 | 96.0–114.4 | 2.83–3.44x | **1** | **5,120** | **17,472** |
| 64 | `jit_hostless_v2` | **474.66–495.00** | 666.72–718.16 | 911.95–1,046.69 | **157.2–164.0** | **4.72–4.83x** | **1** | **5,120** | **17,472** |
| 64 | `jit_hostless_v3` | 484.12–500.94 | **569.30–641.41** | **659.85–860.88** | 155.4–160.8 | 4.67–4.73x | **1** | **5,120** | **17,472** |

## H/T/D/C/U (Honest Mixed / Negative P50 Result Recorded)

- **H**: Adding anti-poisoning predicated SIMD compaction and automatic pure-prefix stage splitting (`sp[REGS][32]`) to `jit_hostless_v2` will further reduce P50 and P99 latency on mixed general-purpose bytecode workloads.
- **T**: 32/64-bit differential + mid-flight crash-recovery suite (48 comparisons, 32 crash checks/run); GCC `-fopt-info-vec-optimized` audit; 15 interleaved repeats across 1,024 / 16,384 / 65,536 root processes (up to 77,824 processes), 2 seeds (1810, 1811), CPU affinity `[0]`.
- **D**:
  - **PASS** on bit-exact equivalence, crash recovery, GCC vectorization doubling (19 → 38–39 loops), and **64-bit P95/P99 tail-latency reduction** (P99 `659.85–860.88 µs` vs. `v2` `911.95–1,046.69 µs`, **18–28% lower P99**).
  - **FAIL on P50 improvement over `jit_hostless_v2`**: `jit_hostless_v3` regressed P50 by **2–6%** (`333.85–355.71 µs` vs. `v2` `313.91–347.59 µs` at 32-bit; `484.12–500.94 µs` vs. `474.66–495.00 µs` at 64-bit). **`jit_hostless_v2` remains the adopted P50 champion (up to 7.55x over C11 VM, 247.9 M proc/s on 1 CPU core).**
  - **UNCERTAIN** on physical GPU behavior.
- **C**: Spilling Stage-1 registers into the 2 KB `sp[REGS][32]` stack scratchpad and re-reading them in Stage 2 introduced L1 store-forwarding overhead on CPU that exceeded the SIMD prefix gain on short 3–6 instruction affine blocks.
- **U**: CPU-only VM (`physical_gpu_ready=false`); single-core affinity `[0]`; unfixed CPU clock; no physical GPU.

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v16/1810.json`: `765c363625add0f9024cca08a885991eff35d52a2db9a4a86aa19a60273d95fc`
- `runs/v16/1811.json`: `a10844878b6af0d34aa2779697a23d5e19e37f16165e92779735497b426772d8`

Source fingerprints (SHA-256):
- `experiments/v16/runtime.py`: `51d4ed27b7bfcbaa479fd81af8206086e73aad5654ec592c0e3c04754079fcff`
- `experiments/v16/experiment.py`: `2ff7b445cfe468267f03436d63caf5a655cab40f1e570162fb54d373a546f7d1`
- `experiments/v15/runtime.py`: `68118d6292241c1dc8c8ac83960c346d8d2c2092b7e593fd01e404851160cdb2`
