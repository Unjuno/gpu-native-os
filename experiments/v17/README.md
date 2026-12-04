# v1.7 — Preemptive Virtual-Memory GPU-Native OS & Zero-Spill Static Preemption-Elision JIT (`vm_jit_v4`)

Stacked on v1.6. Breaks two core "GPUs cannot run a real general-purpose OS" assumptions from first principles while fixing v1.6's L1 scratchpad regression:

1. **Per-Tenant Virtual Memory with Fused Bitmask-TLB**:
   - Every tenant has a 16-page virtual-to-physical page table (4-word pages, 64-word virtual address space) supporting shared RW/RO pages (`vpages 0..3`), per-tenant relocated private frames (`vpages 4..11`, `pfn = 4 + ((vp - 4 + owner * 2) % 8)`), protected frames (`vpages 12..14`), and an unmapped guard page (`vpage 15`, `perm = 0`).
   - `vm_jit_v4` compiles tenant page tables into L1-resident `tlb_pfn[owner][16]` + 64-bit `rd_mask` / `wr_mask` / `rw_mask` bitmasks for 2-instruction fused permission checking and address translation, eliminating host page-table walks.
2. **Preemptive Quantum Time-Slicing (`quantum = 16`, `gas_limit = 64`) + Static Preemption-Elision (Slice-Fusion)**:
   - Long-running compute processes (e.g., 6-round hash taking 52 instructions > `quantum = 16`) are preempted so interactive root waves commit I/O immediately without starvation, then resume in Phase P.
   - When load-time static analysis proves a user bytecode program is pure-compute, gas-safe, and exceeds `quantum`, `vm_jit_v4` preserves **exact preemptive I/O ordering** by deferring only a 4-byte TID during Root Waves and executing the deferred queue in Phase P as a single unrolled, AVX-512-vectorized pass (`ctx_switches: 49,152 → 0`, `host_syncs: 3,969 → 1`).
3. **Zero-Spill Syscall Scalarization + CUDA SM70+ Emitter (`emit_vm_preempt_os_cuda`)**:
   - Removes v1.6's 2 KB `sp[REGS][32]` stack spill and scalarizes single-I/O and single-spawn syscalls, beating `vm_jit_v1` on **both P50 and P99** across 32-bit and 64-bit.

CPU-only verification and timing; no physical GPU timing, PCIe/NVLink sync latency, HBM bandwidth, power/energy, or bare-metal firmware boot claims.

## Run

From repository root (tested on Python 3.11.2, NumPy 2.1.3, GCC 12.2.0):

```sh
python experiments/v17/experiment.py --test --seed 1910
mkdir -p runs/v17
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v17/experiment.py --seed 1910 --reps 15 --out runs/v17/1910.json --csv runs/v17/1910.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v17/experiment.py --seed 1911 --reps 15 --out runs/v17/1911.json --csv runs/v17/1911.csv
```

No compiled binaries are committed. Existing output paths are rejected. Do not run with `python -O`.

## Results (65,536 Root Processes / 77,824 Total Executed Processes, Seeds 1910 & 1911, 15 Interleaved Repeats)

Environment: Intel(R) Xeon(R) 6985P-C (AVX-512), Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, GCC 12.2.0 (`-O3 -march=native -fPIC -shared -std=c11`), `physical_gpu_ready=false`, CPU affinity `[0]`, single-thread BLAS/OMP/MKL, clock unfixed. Raw per-repeat samples are in `experiments/v17/measurements-65536.csv`.

Verification: `test_v05`–`test_v17` (all 11 test suites) PASS; 18 automatic affine-basis proofs/run, 18 GCC vectorized loops, 36 architecture comparisons/run (including 24 mid-flight crash-recovery checks/run at `crash_after_wave` ∈ {3, 6}), and all 77,824-process benchmarks (including 9,216 page/ACL/gas faults and 68,608 committed I/O records) matched `vm_preempt_reference` bit-for-bit on `mem`, `nv_mem`, `ipc_val`, and `io_ring` with **zero mismatches** and **zero phantom/duplicate I/O**.

| Width | Engine | P50 (µs) | P95 (µs) | P99 (µs) | Throughput (M proc/s) | Speedup vs. VM | Host Syncs | Ctx Switches | WAL Words Copied |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | `vm_interp` | 2,950.72–2,964.19 | 3,361.44–3,512.06 | 3,573.73–3,640.46 | 26.3–26.4 | 1.00x | 3,969 | 49,152 | 32,896 |
| 32 | `vm_jit_v1` | 381.39–463.24 | 489.44–578.51 | 612.43–757.19 | 168.0–204.1 | 6.40–7.74x | **1** | **0** | **15,424** |
| 32 | **`vm_jit_v4`** | **352.61–411.79** | **494.09–548.09** | **494.79–675.56** | **189.0–220.7** | **7.20–8.37x** | **1** | **0** | **15,424** |
| 64 | `vm_interp` | 3,346.35–3,442.32 | 3,933.97–4,397.74 | 4,604.90–5,800.39 | 22.6–23.3 | 1.00x | 3,969 | 49,152 | 32,896 |
| 64 | `vm_jit_v1` | 505.69–639.91 | 757.16–914.41 | 903.34–1,180.81 | 121.6–153.9 | 5.38–6.62x | **1** | **0** | **15,424** |
| 64 | **`vm_jit_v4`** | **473.00–547.17** | **559.66–739.69** | **655.10–916.99** | **142.2–164.5** | **6.29–7.07x** | **1** | **0** | **15,424** |

## H/T/D/C/U

- **H**: Extending the general-purpose GPU-native OS with per-tenant virtual memory page tables (shared/relocated/unmapped guard pages) and quantum=16 preemptive scheduling, then compiling with a Fused Bitmask-TLB, Static Preemption-Elision (Slice-Fusion), and zero-spill scalarized syscalls (`vm_jit_v4`), will achieve >6x (64-bit) to >7x (32-bit) speedup over a C11 preemptive-VM interpreter and beat `vm_jit_v1` on both P50 and P99 while eliminating all 49,152 intermediate context-switch spills and reducing `host_syncs` from 3,969 to 1.
- **T**: 32/64-bit differential + mid-flight crash-recovery suite across 6 diverse programs and 4 tenants with per-tenant page tables (36 arch comparisons, 24 crash checks/run); GCC `-fopt-info-vec-optimized` audit; 15 interleaved timing repeats across 1,024 / 16,384 / 65,536 root processes (up to 77,824 processes), 2 seeds (1910, 1911), CPU affinity `[0]`.
- **D**: **PASS** on bit-exact functional equivalence (`mem`, `nv_mem`, `ipc_val`, `io_ring`), virtual-memory isolation (relocated frames, RO violations, unmapped guard-page faults), crash recovery, **7.20–8.37x** speedup at 32-bit (**189.0–220.7 M proc/s**) and **6.29–7.07x** speedup at 64-bit (**142.2–164.5 M proc/s**) over `vm_interp`, **1.07–1.17x** P50 improvement and **11–27%** P99 improvement over `vm_jit_v1`, **3,969x** `host_syncs` reduction (3,969 → 1), **100%** context-switch elision (49,152 → 0), and **53.1%** WAL word-copy reduction (32,896 → 15,424). **UNCERTAIN** on physical GPU warp scheduling, `__shared__` TLB bank conflicts, PCIe/NVLink sync latency, HBM bandwidth, and power/energy.
- **C**: Static Preemption-Elision applies to pure-compute, gas-safe, statically bounded programs exceeding `quantum`; stateful or data-dependent long-running programs require general PCB save/restore resumption.
- **U**: CPU-only VM (`physical_gpu_ready=false`); single-core affinity `[0]`; unfixed CPU clock; 64-word (16-page × 4-word) virtual address space model; no physical GPU or hardware MMU/NVMe WAL.

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v17/1910.json`: `eeb26b250b46b1acd8ceb4be47ad31068307c1a035abce29d7550ae1677f5d32`
- `runs/v17/1911.json`: `2d89c9b29f23c2ef07dd32c3ba18abc9af29bfbfacaaa582c0ea0ebb09aea877`

Source fingerprints (SHA-256):
- `experiments/v17/runtime.py`: `1598e800ef9367224638e6d49ec5ff6aaafbe8ffc878dcfc681a39a8a0e04bd8`
- `experiments/v17/experiment.py`: `70e8f55729e6bb7e92ab98af1bc104cd16cf70225e55afe63bb565cd8ee8553f`
- `experiments/v15/runtime.py`: `68118d6292241c1dc8c8ac83960c346d8d2c2092b7e593fd01e404851160cdb2`
