# v1.0 — Unified Autonomous GPU-Native OS: Hostless vs. Minimal-CPU vs. CPU-Centric Evaluation

Stacked on v07 (#6). Integrates the full v01–v07 research stack into a single executable, bit-exact OS functional model and evaluates three equivalent architectures head-to-head without assuming either CPU-centric or GPU-centric superiority:
- **`cpu_centric`**: Host-driven per-wave dispatch, AoS layout, direct un-fused instructions.
- **`minimal_cpu`**: Minimal CPU control plane (irregular `CAS` waves + child-queue handoff) paired with algebraic-fused, `live_io` SoA data-plane execution.
- **`hostless`**: Autonomous persistent-wave GPU-native OS (`host_syncs = 1`, 32-lane warp atomic coalescing on `App 0`, guest-driven dynamic child queue, WAL checkpointing, and post-commit device I/O ring), plus a self-contained CUDA C++ hostless kernel emitter (`emit_hostless_os_cuda`).

CPU-only verification and timing; no physical GPU timing, power/energy, or hardware-boot security claims.

## Run

From repository root (tested on Python 3.11.2, NumPy 2.1.3, GCC 12.2.0):

```sh
python experiments/v10/experiment.py --test --seed 1210
mkdir -p runs/v10
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v10/experiment.py --seed 1210 --reps 7 --out runs/v10/1210.json --csv runs/v10/1210.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v10/experiment.py --seed 1211 --reps 7 --out runs/v10/1211.json --csv runs/v10/1211.csv
```

No compiled binaries are committed. Existing output paths are rejected. Do not run with `python -O`.

## Integrated OS Subsystems & Semantics

1. **Multi-Application Workload & Isolation**: Runs 3 concurrent application classes across 4 ACL-isolated principals (`owner 3` is read-only on addresses 48..63 to trigger deterministic permission faults):
   - `APP_XADD` (50% of waves): hot/faulted atomic counter service with deep affine prefix/suffix.
   - `APP_TX_CAS` (25%): stateful read-modify-write + `CAS` transaction.
   - `APP_SPAWN` → `APP_CHILD` (25%): parent computes a modular transform, stores scratch state, and dynamically spawns a dependent child task into the OS queue.
2. **Post-Commit Device I/O Ring (Zero Phantom I/O)**: Each committed task appends exactly 1 `(tid, result_word)` record to `io_ring`. Faulted or crash-rolled-back tasks emit zero I/O records and spawn zero children.
3. **Persistent WAL Checkpointing & Crash Recovery**: Every 4 waves, committed memory, I/O ring length, and spawned child queue are checkpointed to non-volatile storage (`nv_mem`). Mid-flight crashes (`crash_after_wave` ∈ {3, 6}) wipe volatile state, reboot from `nv_mem`, and replay only uncommitted waves; final memory, `nv_mem`, and `io_ring` must match the crash-free scalar oracle `os_reference` bit-for-bit.

## Results

Two full CPU-only runs (seeds 1210 and 1211; raw per-repeat timings in `experiments/v10/measurements-65536.csv`). Environment: Intel(R) Xeon(R) 6985P-C, Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, GCC 12.2.0 (`-O3 -march=native -fPIC -shared -std=c11`), `physical_gpu_ready=false`, CPU affinity `[0]`, single-thread BLAS/OMP/MKL, clock unfixed.

Verification: 8 affine-basis proofs/run, 36 architecture comparisons/run (including 24 mid-flight crash-recovery checks/run), and all 1,024 / 16,384 / 65,536-root benchmarks matched `os_reference` bit-for-bit with **zero mismatches** and **zero phantom/duplicate I/O records**.

Median CPU native wall-clock time (µs range across seeds 1210 & 1211, 7 interleaved repeats) and exact hardware-independent architectural counters:

| Width | Root / Total Tasks | Architecture | CPU Median (µs) | Throughput (M tasks/s) | Host Syncs | Global Atomics | WAL Checkpoints |
|---|---|---|---:|---:|---:|---:|---:|
| 32 | 1,024 / 1,216 | `cpu_centric` | 11.51–12.10 | 100.5–105.7 | 39 | 672 | 9 |
| 32 | 1,024 / 1,216 | `minimal_cpu` | 12.06–12.43 | 97.8–100.8 | 10 | 672 | 9 |
| 32 | 1,024 / 1,216 | `hostless` | 16.62–17.42 | 69.8–73.2 | **1** | **328** | 9 |
| 32 | 16,384 / 19,456 | `cpu_centric` | 58.84–68.24 | 285.1–330.6 | 609 | 10,752 | 129 |
| 32 | 16,384 / 19,456 | `minimal_cpu` | **56.20–58.49** | **332.6–346.2** | 130 | 10,752 | 129 |
| 32 | 16,384 / 19,456 | `hostless` | 134.57–141.54 | 137.5–144.6 | **1** | **5,248** | 129 |
| 32 | 65,536 / 77,824 | `cpu_centric` | 230.99–242.41 | 321.0–336.9 | 2,433 | 43,008 | 513 |
| 32 | 65,536 / 77,824 | `minimal_cpu` | 232.70–241.72 | 322.0–334.4 | 514 | 43,008 | 513 |
| 32 | 65,536 / 77,824 | `hostless` | 525.79–543.99 | 143.1–148.0 | **1** | **20,992** | 513 |
| 64 | 1,024 / 1,216 | `cpu_centric` | 12.71–13.13 | 92.6–95.7 | 39 | 672 | 9 |
| 64 | 1,024 / 1,216 | `minimal_cpu` | **11.84–12.26** | **99.2–102.7** | 10 | 672 | 9 |
| 64 | 1,024 / 1,216 | `hostless` | 15.96–16.03 | 75.9–76.2 | **1** | **328** | 9 |
| 64 | 16,384 / 19,456 | `cpu_centric` | 88.16–88.36 | 220.2–220.7 | 609 | 10,752 | 129 |
| 64 | 16,384 / 19,456 | `minimal_cpu` | **62.62–66.75** | **291.5–310.7** | 130 | 10,752 | 129 |
| 64 | 16,384 / 19,456 | `hostless` | 132.99–133.86 | 145.3–146.3 | **1** | **5,248** | 129 |
| 64 | 65,536 / 77,824 | `cpu_centric` | 397.89–402.64 | 193.3–195.6 | 2,433 | 43,008 | 513 |
| 64 | 65,536 / 77,824 | `minimal_cpu` | **279.64–285.32** | **272.8–278.3** | 514 | 43,008 | 513 |
| 64 | 65,536 / 77,824 | `hostless` | 539.54–543.28 | 143.2–144.2 | **1** | **20,992** | 513 |

Key architectural comparison:
- **Host↔Device Synchronization (`host_syncs`)**: At 65,536 root tasks (77,824 total tasks), `hostless` requires **1** launch/sync vs. **514** for `minimal_cpu` and **2,433** for `cpu_centric` (**2,433x reduction**).
- **Global Atomic Contention (`global_atomics`)**: `hostless` cuts global atomics by **2.05x** (43,008 → 20,992) across the mixed 3-app workload via 32-lane warp coalescing on `APP_XADD` waves.
- **CPU-only Wall-Clock Tradeoff**: On this single-core CPU VM, **`minimal_cpu` is the fastest architecture on 64-bit workloads** (279.64–285.32 µs vs. 397.89–402.64 µs for `cpu_centric`, **1.41–1.42x faster**), whereas `hostless` pays CPU sequential warp-emulation overhead (539.54–543.28 µs). Neither CPU-centric nor hostless dominates across all metrics on CPU-only hardware; physical GPU hardware measurements are required to weigh `host_syncs` latency against GPU warp-control overhead.

## Failed / Caught Bug Recorded

- **Non-idempotent in-place register clobbering on crash replay (caught & fixed)**: Initial C11 code updated `regs` in-place during uncommitted waves; when `crash_after_wave=3` rolled back to WAL checkpoint 0 and re-executed waves 0–2, tasks read already-modified register values instead of initial inputs, failing differential verification immediately. Fixed by separating immutable `regs_in` from committed `regs_out` (copy-on-write commit), making WAL crash recovery 100% idempotent and bit-exact.

## H/T/D/C/U

- **H**: A unified OS runtime integrating autonomous boot, ACL isolation, dynamic child spawning, WAL crash recovery, and post-commit device I/O can preserve exact 32/64-bit semantics across `cpu_centric`, `minimal_cpu`, and `hostless` architectures, with `minimal_cpu` outperforming `cpu_centric` on bandwidth-bound 64-bit CPU workloads and `hostless` minimizing `host_syncs` (to 1) and `global_atomics` (by 2.05x).
- **T**: 32/64-bit differential + mid-flight crash-recovery suite (`crash_after_wave` ∈ {0, 3, 6}); 7 interleaved timing repeats across `1,024`, `16,384`, and `65,536` root tasks (up to `77,824` total executed tasks), 2 seeds (1210, 1211), CPU affinity `[0]`.
- **D**: **PASS** on bit-exact functional equivalence, crash-recovery consistency, zero phantom I/O, `minimal_cpu` 1.41–1.42x speedup over `cpu_centric` on 64-bit 77,824-task workloads, and `hostless` 2,433x `host_syncs` / 2.05x `global_atomics` reduction. **UNCERTAIN** on physical GPU `hostless` vs. `minimal_cpu` wall-clock and energy superiority (unmeasured without physical GPU hardware).
- **C**: `hostless` CPU timing is penalized by sequential CPU emulation of 32-lane warp matching, while `cpu_centric`/`minimal_cpu` CPU timing does not pay real PCIe/NVLink host↔device launch latency on a CPU-only host.
- **U**: CPU-only VM (no physical GPU, PCIe latency, SM utilization, HBM bandwidth, power/energy, or bare-metal firmware boot).

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v10/1210.json`: `e6594a3f5826f5882126ea184d6e3381a683a7deac6bbccf319cef781e759345`
- `runs/v10/1211.json`: `af42f39a1e1315077f0bb0d6c720b913304584154f13d56e8657ef33d91a6ac5`

Source fingerprints (SHA-256):
- `experiments/v10/runtime.py`: `8d806960ec7cf2c9507a45cb83e81b138aca46d10ba08885308fb8c70761a796`
- `experiments/v10/experiment.py`: `c95e658673f84c0ecec54e9b2e90c91492dbec2e0056211f29afcf9ceceafeb2`
- `experiments/v06/compiler.py`: `6998221c29698d1a5eacfd4d8923d6ac9cc198fe9d18cfa3da7d73c4281f23db`

## Remaining limits

Simulated persistent storage (`nv_mem`) and I/O ring in host RAM; no bare-metal GPU firmware/UEFI boot, physical NVMe/PCIe P2P DMA, hardware memory-protection MMU, asynchronous external hardware interrupts, or physical GPU energy measurements.
