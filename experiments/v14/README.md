# v1.4 — General-Purpose GPU-Native OS: Arbitrary Bytecode ISA, Syscalls/IPC/Gas & Automatic Affine-Proved JIT Hostless Runtime

Stacked on v1.3. Removes all hardcoded application logic and generalizes the GPU-native OS to execute **arbitrary user-submitted bytecode programs** featuring conditional branches, bounded loops, gas-limit enforcement, per-owner word ACLs, transactional memory/atomics (`LOAD`/`STORE`/`XADD`/`CAS`), inter-process communication (`SYS_IPC_SEND`/`SYS_IPC_RECV`), dynamic process spawning (`SYS_SPAWN`), post-commit device I/O (`SYS_IO`), persistent WAL checkpointing, and mid-flight crash recovery.

## General-Purpose OS Architecture

- **Tier 0 (`general_os_reference`)**: Independent scalar Python bytecode VM serving as the exact 32/64-bit functional oracle.
- **Tier 1 (`bytecode_interp`)**: Traditional host-driven C11 bytecode interpreter (AoS, opcode switch dispatch, per-wave host syncs, full WAL).
- **Tier 2 (`jit_hostless`)**: Automatic load-time compiler + hostless persistent-wave OS (`host_syncs = 1`):
  1. Automatically splits **any** registered user bytecode program into jump-target basic blocks and maximal pure-affine runs.
  2. Formally verifies each discovered pure-affine run via the 9-vector affine-basis prover over $\mathbb{Z}/2^w\mathbb{Z}$ (**9 affine runs proved automatically** across the 6 registered programs) and collapses it into sparse native expressions.
  3. Eliminates transactional shadow buffers on pure/single-write programs, packs ACLs into 64-bit register-resident capability bitmasks (`rw_mask`, `rd_mask`, `wr_mask`), and commits memory + IPC + WAL atomically via a dirty-bitmap epoch cache (plus SM70+ CUDA emitter `emit_general_os_cuda`).

### Registered User Bytecode Programs (6 Diverse Classes)
- `prog_0` (Counter Service): affine transform + `XOR` + `XADD` + post-affine + `SYS_IO`.
- `prog_1` (4-Round Bounded-Loop Hash): `SET` + 4-iteration `JNZ` loop (`MULI`/`ADDI`/`SHR`/`XOR`/`SUB`) + `SYS_IO`.
- `prog_2` (Transactional KV/Ledger): affine + `LOAD` + `STORE` + `CAS` + `SYS_IO`.
- `prog_3` (IPC Producer + Spawner): affine + `STORE` + `SYS_IPC_SEND` + `SYS_SPAWN(prog_4)` + `SYS_IO`.
- `prog_4` (Dynamically Spawned IPC Consumer): `SYS_IPC_RECV` + modular transform + `SYS_IO`.
- `prog_5` (Adversarial Infinite-Loop Trap): unconditional loop deterministically halted by `gas_limit = 64` with zero memory/IPC/I/O side effects.

CPU-only verification and timing; no physical GPU timing, PCIe/NVLink sync latency, HBM bandwidth, power/energy, or bare-metal firmware boot claims.

## Run

From repository root (tested on Python 3.11.2, NumPy 2.1.3, GCC 12.2.0):

```sh
python experiments/v14/experiment.py --test --seed 1610
mkdir -p runs/v14
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v14/experiment.py --seed 1610 --reps 15 --out runs/v14/1610.json --csv runs/v14/1610.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v14/experiment.py --seed 1611 --reps 15 --out runs/v14/1611.json --csv runs/v14/1611.csv
```

No compiled binaries are committed. Existing output paths are rejected. Do not run with `python -O`.

## Results (65,536 Root Processes / 77,824 Total Executed Processes, Seeds 1610 & 1611, 15 Interleaved Repeats)

Environment: Intel(R) Xeon(R) 6985P-C (AVX-512), Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, GCC 12.2.0 (`-O3 -march=native -fPIC -shared -std=c11`), `physical_gpu_ready=false`, CPU affinity `[0]`, single-thread BLAS/OMP/MKL, clock unfixed. Raw per-repeat samples are in `experiments/v14/measurements-65536.csv`.

Verification: `test_v05`–`test_v14` (all 8 test suites) PASS; 18 automatic affine-basis proofs/run (9 at 32-bit + 9 at 64-bit), 24 architecture comparisons/run (including 16 mid-flight crash-recovery checks/run at `crash_after_wave` ∈ {3, 6}), and all 77,824-process benchmarks (including 9,216 ACL/gas faults and 68,608 committed I/O records) matched `general_os_reference` bit-for-bit on `mem`, `nv_mem`, `ipc_val`, and `io_ring` with **zero mismatches** and **zero phantom/duplicate I/O**.

| Width | Engine | P50 (µs) | P95 (µs) | P99 (µs) | Throughput (M proc/s) | Speedup vs. Interp | Host Syncs | Global Atomics | WAL Words Copied |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | `bytecode_interp` | 2,134.60–2,230.78 | 2,289.47–2,611.32 | 2,413.49–2,906.52 | 34.9–36.5 | 1.00x | 2,433 | 28,672 | 32,896 |
| 32 | `jit_hostless` | **1,029.92–1,068.76** | **1,153.16–1,259.10** | **1,178.72–1,370.36** | **72.8–75.6** | **2.07–2.09x** | **1** | **5,120** | **17,472** |
| 64 | `bytecode_interp` | 2,471.43–2,483.40 | 2,929.29–2,960.46 | 3,458.15–3,733.61 | 31.3–31.5 | 1.00x | 2,433 | 28,672 | 32,896 |
| 64 | `jit_hostless` | **820.98–915.72** | **1,117.99–1,118.44** | **1,248.83–1,303.36** | **85.0–94.8** | **2.70–3.02x** | **1** | **5,120** | **17,472** |

## H/T/D/C/U

- **H**: A general-purpose GPU-native OS accepting arbitrary user bytecode (with branches, bounded loops, gas limits, IPC, dynamic spawning, and ACLs) can automatically prove and collapse affine runs and JIT-compile into a hostless epoch-WAL engine that outperforms a C11 bytecode interpreter by >2x on CPU while cutting `host_syncs` to 1, `global_atomics` by >5x, and WAL writes by >40%, with zero semantic drift.
- **T**: 32/64-bit differential + mid-flight crash-recovery suite across 6 diverse programs (including infinite-loop gas traps and ACL faults); 15 interleaved timing repeats across 1,024 / 16,384 / 65,536 root processes (up to 77,824 total executed processes), 2 seeds (1610, 1611), CPU affinity `[0]`.
- **D**: **PASS** on bit-exact functional equivalence (`mem`, `nv_mem`, `ipc_val`, `io_ring`), gas-limit & ACL isolation, crash recovery, **2.07–3.02x** speedup over C11 bytecode VM (**85.0–94.8 M proc/s** at 64-bit on 1 CPU core), **2,433x** `host_syncs` reduction, **5.60x** `global_atomics` reduction (28,672 → 5,120), and **46.9%** WAL word-copy reduction (32,896 → 17,472). **UNCERTAIN** on physical GPU warp divergence under mixed control-flow programs, PCIe/NVLink sync latency, HBM bandwidth, and energy efficiency.
- **C**: Compile-time JIT latency (GCC invocation once at program registration) is amortized across batch execution and excluded from per-batch steady-state timing; workloads that dynamically load new bytecode on every micro-batch would need Tier-1 interpretation until hot-program promotion.
- **U**: CPU-only VM (`physical_gpu_ready=false`); single-core affinity `[0]`; unfixed CPU clock; no physical GPU or hardware NVMe WAL; IPC modeled as 64-channel single-word transactional mailboxes.

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v14/1610.json`: `636958ef4b19a15e5ff1d2676fa0880ab80021c30ec5aa790e8d6699ee6a88dc`
- `runs/v14/1611.json`: `034b11cd3c5651065f233fb7b6c1ed390955b31ccf37bf9d59e268dcd5e8771c`

Source fingerprints (SHA-256):
- `experiments/v14/runtime.py`: `d5d544b1fa82e2d814bbd63712ac68e88d75e48592e7318aa338ef797a081a48`
- `experiments/v14/experiment.py`: `9bd0de2747342e59ccf49cb79f9c1874455e494b8a2e5e95e333ac976d1be43c`
- `experiments/v06/compiler.py`: `6998221c29698d1a5eacfd4d8923d6ac9cc198fe9d18cfa3da7d73c4281f23db`
