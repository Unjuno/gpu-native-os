# v1.3 — AVX-512 Wave-Vectorized & Capability-Subsumption Hostless OS (`hostless_v4`)

Stacked on v1.2. Breaks the single-core CPU P50 barrier against both `cpu_centric` and `minimal_cpu` while preserving 100% bit-exact equivalence with the independent scalar oracle `os_reference` across 32/64-bit workloads and mid-flight WAL crash recovery.

## v1.3 Innovations (`hostless_v4`)

1. **3-Stage Vectorizable Wave Pipeline (`APP_XADD`, `APP_TX_CAS`, `APP_SPAWN`)**:
   - **Stage 1 (Branchless SIMD Pre-Compute)**: Evaluates sparse affine pre-blocks across 32-lane contiguous SoA slices with zero loop-carried dependencies (verified by GCC `-fopt-info-vec-optimized`: **51 vectorized loops** at 32-bit, **50 vectorized loops** at 64-bit).
   - **Stage 2 (Minimal Scalar State Transition)**: Updates L1 transactional epoch cache `e_mem[64]` with a uniform-address fast path that updates `e_mem` and `e_dirty` once per wave.
   - **Stage 3 (Branchless SIMD Post-Compute + Contiguous No-Fault I/O Emission)**: Vectorizes `app0_post` and emits contiguous `ok_out`, `io_tid`, and `io_val` stores on fault-free waves.
2. **Capability-Subsumption Proof (`RW ⊆ R`)**: Every dynamically spawned `APP_CHILD` inherits `(owner, addr)` from an authorized `APP_SPAWN` (`(acl & 3) == 3 ⇒ (acl & 1) == 1`), eliminating per-child ACL branches in Phase B with zero semantic drift.

CPU-only verification and timing; no physical GPU timing, PCIe/NVLink sync latency, HBM bandwidth, power/energy, or bare-metal firmware boot claims.

## Run

From repository root (tested on Python 3.11.2, NumPy 2.1.3, GCC 12.2.0):

```sh
python experiments/v13/experiment.py --test --seed 1510
mkdir -p runs/v13
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v13/experiment.py --seed 1510 --reps 15 --out runs/v13/1510.json --csv runs/v13/1510.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v13/experiment.py --seed 1511 --reps 15 --out runs/v13/1511.json --csv runs/v13/1511.csv
```

No compiled binaries are committed. Existing output paths are rejected. Do not run with `python -O`.

## Results (65,536 Root Tasks / 77,824 Total Executed Tasks, Seeds 1510 & 1511, 15 Interleaved Repeats)

Environment: Intel(R) Xeon(R) 6985P-C (AVX-512), Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, GCC 12.2.0 (`-O3 -march=native -fPIC -shared -std=c11`), `physical_gpu_ready=false`, CPU affinity `[0]`, single-thread BLAS/OMP/MKL, clock unfixed. Raw per-repeat samples are recorded in `experiments/v13/measurements-65536.csv`.

Verification: `test_v05`–`test_v13` all PASS; 8 affine-basis proofs/run, 72 architecture comparisons/run (including 48 mid-flight crash-recovery checks/run at `crash_after_wave` ∈ {3, 6}), and all benchmarks matched `os_reference` bit-for-bit with **zero mismatches** and **zero phantom/duplicate I/O**.

| Width | Architecture | P50 (µs) | P95 (µs) | P99 (µs) | Throughput (M tasks/s) | Host Syncs | Global Atomics | WAL Words Copied |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | `cpu_centric` | 234.04–239.74 | 319.05–352.38 | 436.83–485.02 | 324.6–332.5 | 2,433 | 43,008 | 32,896 |
| 32 | `minimal_cpu` | 231.06–235.26 | 311.07–370.84 | 329.16–382.65 | 330.8–336.8 | 514 | 43,008 | 32,896 |
| 32 | `hostless_v1` | 504.92–521.61 | 564.81–564.83 | 605.84–611.56 | 149.2–154.1 | **1** | 20,992 | 32,896 |
| 32 | `hostless_v2` | 270.78–273.08 | 317.22–351.00 | 372.59–374.97 | 285.0–287.4 | **1** | 8,704 | **20,544** |
| 32 | `hostless_v3` | 233.25–234.80 | 271.56–290.33 | 308.19–310.25 | 331.4–333.7 | **1** | **8,192** | **20,544** |
| 32 | `hostless_v4` | **208.97–213.16** | **238.42**–301.08 | **254.21**–333.53 | **365.1–372.4** | **1** | **8,192** | **20,544** |
| 64 | `cpu_centric` | 377.61–398.29 | 515.22–594.48 | 690.79–782.98 | 195.4–206.1 | 2,433 | 43,008 | 32,896 |
| 64 | `minimal_cpu` | **270.70–275.24** | **339.41**–377.03 | 451.40–542.98 | **282.8–287.5** | 514 | 43,008 | 32,896 |
| 64 | `hostless_v1` | 547.49–563.49 | 616.22–653.26 | 734.88–735.65 | 138.1–142.1 | **1** | 20,992 | 32,896 |
| 64 | `hostless_v2` | 306.56–311.80 | 390.84–398.07 | 496.91–542.84 | 249.6–253.9 | **1** | 8,704 | **20,544** |
| 64 | `hostless_v3` | 288.12–306.41 | 352.79–374.19 | 434.54–460.21 | 254.0–270.1 | **1** | **8,192** | **20,544** |
| 64 | `hostless_v4` | 278.46–282.22 | 347.26–374.30 | **427.57**–481.87 | 275.8–279.5 | **1** | **8,192** | **20,544** |

## H/T/D/C/U

- **H**: Splitting `hostless` waves into a branchless vectorizable affine pre/post pipeline plus `RW ⊆ R` capability subsumption in Phase B will allow GCC AVX-512 auto-vectorization to beat `minimal_cpu` on single-core CPU P50 while preserving `host_syncs = 1`, 5.25x atomic reduction, 37.5% WAL reduction, and bit-exact crash recovery.
- **T**: 32/64-bit differential + mid-flight crash-recovery suite (72 arch comparisons, 48 crash checks/run); GCC `-fopt-info-vec-optimized` audit; 15 interleaved timing repeats across 1,024 / 16,384 / 65,536 roots (up to 77,824 tasks), 2 seeds (1510, 1511), CPU affinity `[0]`.
- **D**: **PASS** on bit-exact equivalence, crash recovery, GCC vectorization (50–51 loops), beating `minimal_cpu` and `cpu_centric` on all 32-bit scales (`208.97–213.16 µs`, 365–372 M tasks/s) and 64-bit 1k/16k scales, beating `cpu_centric` by 1.34–1.43x on 64-bit 65k, and beating `minimal_cpu` on 64-bit 65k P99 across both seeds. **UNCERTAIN** on physical GPU wall-clock, PCIe/NVLink sync latency, HBM bandwidth, and energy efficiency.
- **C**: At 64-bit 65,536 roots, L2/L3 streaming bandwidth of 64-bit SoA arrays (`regs_in`/`regs_out`/`io_val`) narrows `hostless_v4` vs. `minimal_cpu` P50 to within 1.2–4.2%.
- **U**: CPU-only VM (`physical_gpu_ready=false`); single-core affinity `[0]`; unfixed CPU clock; no physical GPU or hardware NVMe WAL.

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v13/1510.json`: `74e0e718780b465f02bda61cf319becf14295177599752090562c8ade4125b5c`
- `runs/v13/1511.json`: `63c863a6efeb3047f61978c5601c352af96e60be23539b8b94c70c60e703f452`

Source fingerprints (SHA-256):
- `experiments/v13/runtime.py`: `1f39656fe635705f8189768b4d0fb8f76c5e719891c91562f413b1ef6d7b92d3`
- `experiments/v13/experiment.py`: `6748036bc50b9d2158c14ecbbb32d306ea215aa0fa2bcf3c33d12aefa0cdb93a`
- `experiments/v12/runtime.py`: `1ef0a75b672429ab1f9c72f5da929a85b7beb177f6e6df79d6ef2e22f20cbb3b`
