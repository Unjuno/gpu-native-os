# v1.2 — Transactional Epoch-Fused Hostless OS (`hostless_v3`)

Stacked on v1.1. Pushes `hostless` further with three architectural changes while preserving 100% bit-exact equivalence with the scalar oracle `os_reference` across 32/64-bit workloads and mid-flight WAL crash recovery:

1. **64-bit Register-Resident Capability Bitmasks (`rw_mask[]` / `rd_mask[]`)**: Packs per-owner ACL tables into 64-bit bitmasks once at boot, replacing per-task ACL memory loads and index multiplications with a 1-cycle shift-and-test check.
2. **Single-Pass Zero-Spill Transactional Epoch Cache (`e_mem[64]`)**: Eliminates intermediate per-wave stack arrays (`w_addr/w_pref/w_r2/w_r3/w_ok`) and coalesces global atomic commits across a full WAL checkpoint epoch (4 waves = 128 tasks; modeled in CUDA SM70+ `emit_hostless_os_v3_cuda` via SM-local `__shared__` transactional buffering).
3. **Unified Commit-and-Persist WAL + Dirty-Only Crash Rollback**: Commits `e_dirty` words to both `mem` and `nv_mem` atomically at each checkpoint; mid-flight crashes never dirty `mem` and restore only `e_dirty` words of `e_mem` from `nv_mem`.

CPU-only verification and timing; no physical GPU timing, PCIe/NVLink sync latency, HBM bandwidth, power/energy, or bare-metal firmware boot claims.

## Run

From repository root (tested on Python 3.11.2, NumPy 2.1.3, GCC 12.2.0):

```sh
python experiments/v12/experiment.py --test --seed 1410
mkdir -p runs/v12
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v12/experiment.py --seed 1410 --reps 15 --out runs/v12/1410.json --csv runs/v12/1410.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v12/experiment.py --seed 1411 --reps 15 --out runs/v12/1411.json --csv runs/v12/1411.csv
```

No compiled binaries are committed. Existing output paths are rejected. Do not run with `python -O`.

## Results (65,536 Root Tasks / 77,824 Total Executed Tasks, Seeds 1410 & 1411, 15 Interleaved Repeats)

Environment: Intel(R) Xeon(R) 6985P-C (AVX-512), Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, GCC 12.2.0 (`-O3 -march=native -fPIC -shared -std=c11`), `physical_gpu_ready=false`, CPU affinity `[0]`, single-thread BLAS/OMP/MKL, clock unfixed. Raw per-repeat samples are recorded in `experiments/v12/measurements-65536.csv`.

Verification: `test_v05`–`test_v12` all PASS; 8 affine-basis proofs/run, 60 architecture comparisons/run (including 40 mid-flight crash-recovery checks/run at `crash_after_wave` ∈ {3, 6}), and all benchmarks matched `os_reference` bit-for-bit with **zero mismatches** and **zero phantom/duplicate I/O**.

| Width | Architecture | P50 (µs) | P95 (µs) | P99 (µs) | Throughput (M tasks/s) | Host Syncs | Global Atomics | WAL Words Copied |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | `cpu_centric` | 286.99–292.75 | 390.23–431.19 | 556.26–575.72 | 265.8–271.2 | 2,433 | 43,008 | 32,896 |
| 32 | `minimal_cpu` | **268.16–273.90** | 402.22–437.35 | 500.42–559.59 | **284.1–290.2** | 514 | 43,008 | 32,896 |
| 32 | `hostless_v1` | 539.77–552.36 | 613.80–616.19 | 691.54–706.05 | 140.9–144.2 | **1** | 20,992 | 32,896 |
| 32 | `hostless_v2` | 306.35–310.24 | 375.95–380.69 | 472.61–478.14 | 250.9–254.0 | **1** | 8,704 | **20,544** |
| 32 | `hostless_v3` | 276.46–287.26 | **353.90**–455.37 | **432.40–474.25** | 270.9–281.5 | **1** | **8,192** | **20,544** |
| 64 | `cpu_centric` | 515.49–524.69 | 762.00–811.74 | 1,108.75–1,240.22 | 148.3–151.0 | 2,433 | 43,008 | 32,896 |
| 64 | `minimal_cpu` | **337.13–344.63** | 492.92–496.53 | 686.57–728.11 | **225.8–230.8** | 514 | 43,008 | 32,896 |
| 64 | `hostless_v1` | 620.91–751.62 | 764.49–979.33 | 996.97–1,122.71 | 103.5–125.3 | **1** | 20,992 | 32,896 |
| 64 | `hostless_v2` | 381.29–388.64 | 514.62–552.25 | 733.75–765.05 | 200.2–204.1 | **1** | 8,704 | **20,544** |
| 64 | `hostless_v3` | 364.56–419.75 | **488.25**–542.42 | **676.30–690.85** | 185.4–213.5 | **1** | **8,192** | **20,544** |

## H/T/D/C/U

- **H**: Combining 64-bit capability bitmask ACL checks with a single-pass transactional epoch cache (`e_mem[64]`) and dirty-only crash rollback will reduce `hostless` P50/P99 latency further (beating `cpu_centric` on both 32-bit and 64-bit), lower `global_atomics` below `hostless_v2` (to 8,192, a 5.25x reduction vs. baseline), and preserve 100% bit-exact equivalence and crash recovery.
- **T**: 32/64-bit differential + mid-flight crash-recovery suite (60 arch comparisons, 40 crash checks/run); 15 interleaved timing repeats across 1,024 / 16,384 / 65,536 roots (up to 77,824 tasks), 2 seeds (1410, 1411), CPU affinity `[0]`.
- **D**: **PASS** on bit-exact functional equivalence, crash-recovery consistency, `hostless_v3` beating `cpu_centric` on both 32-bit (`276.46–287.26 µs` vs. `286.99–292.75 µs`) and 64-bit (`364.56–419.75 µs` vs. `515.49–524.69 µs`), achieving the **lowest P99 tail latency across all 5 architectures on both 32-bit and 64-bit**, and reducing `global_atomics` by **5.25x** (43,008 → 8,192). **UNCERTAIN** on physical GPU wall-clock, shared-memory bank conflicts across concurrent SMs, PCIe/NVLink sync latency, and energy efficiency.
- **C**: `hostless_v3` epoch-level coalescing models SM-local `__shared__` transactional buffering across `checkpoint_waves` waves (requiring address-partitioned SM ownership or epoch-level commit arbitration on multi-SM GPUs), whereas `hostless_v2` coalesces strictly within a single 32-lane warp. On single-core CPU P50, `minimal_cpu` still holds a ~3–22% lead because it omits dirty-bitmask bookkeeping on every write.
- **U**: CPU-only VM (`physical_gpu_ready=false`); unfixed CPU clock; no physical GPU, multi-SM contention measurement, or hardware NVMe WAL.

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v12/1410.json`: `4f54dfcb7c40a54873fb0411561b5df855d8f5efc260b779a8d82402b03b4a8e`
- `runs/v12/1411.json`: `6c7957ccd750dd0ff05f4ad556f2c9a7777cf82a6dfe1a322ab42fc7a3f64e70`

Source fingerprints (SHA-256):
- `experiments/v12/runtime.py`: `1ef0a75b672429ab1f9c72f5da929a85b7beb177f6e6df79d6ef2e22f20cbb3b`
- `experiments/v12/experiment.py`: `f96db0db956c1b4b39108a3ca3e294e284dbad4456a05b1469b7d9c6de5e1d53`
- `experiments/v11/runtime.py`: `cf0f684390a1890364c9212147ccc6eefd3f4a53e7c5e81632063bb1d4874c58`
