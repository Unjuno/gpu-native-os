# v1.8 — Memory-Safe Dynamic Heap Allocator (`SYS_ALLOC`/`SYS_FREE`) & Static Escape-Analysis Elision (`heap_jit_v5`)

Stacked on v1.7. Breaks the third core "GPUs cannot run a real OS" assumption from first principles by adding a **memory-safe, crash-consistent dynamic heap allocator** (`SYS_ALLOC`, `SYS_FREE`, `HLOAD`, `HSTORE`) on top of Per-Tenant Virtual Memory (Bitmask-TLB) and Quantum=16 Preemptive Scheduling:

1. **O(1) Register-Resident Bitmask Slab Allocator (`free_bm`, 64 dynamic slots)**:
   - `SYS_ALLOC` allocates a slot in 1 instruction (`__builtin_ctzll(free_bm)` on CPU; `__ffsll` + `atomicAnd` in CUDA SM70+ `emit_heap_os_cuda`), setting per-tenant capability bit `heap_own[owner]`.
   - Enforces **spatial and temporal memory safety**: Use-After-Free (UAF), Double-Free, out-of-bounds handles, and Cross-Tenant heap accesses all deterministically trap with zero corruption (explicitly verified by adversarial UAF/Double-Free/Cross-Tenant suite in `check_memory_safety_adversarial`).
2. **Zero-Copy Cross-Process Heap Transfer + Live-Only Heap WAL**:
   - Producer (`prog_3`) dynamically allocates a heap buffer (`SYS_ALLOC`), writes payload (`HSTORE`), passes the handle over `SYS_IPC_SEND`, and spawns Consumer (`prog_4`).
   - Epoch consumer drain executes spawned consumers before each WAL checkpoint (`SYS_IPC_RECV` → `HLOAD` → `SYS_IO` → `SYS_FREE`), reclaiming 100% of dynamic slots (`leaked_blocks = 0`).
   - Live-only heap WAL (`e_heap_dirty & (~free_bm)`) skips copying already-freed slots, cutting total WAL words copied by **76.5%** (`65,600 → 15,424`).
3. **Static Escape-Analysis & Allocation Elision (`heap_jit_v5`)**:
   - Load-time compiler analyzes arbitrary user bytecode to prove when a `SYS_ALLOC(r)` handle is paired with `SYS_FREE(r)`, all `HLOAD`/`HSTORE` accesses occur strictly within `(alloc_pc, free_pc)` (temporal safety verified!), and the handle never escapes.
   - Replaces non-escaping dynamic heap traffic (`prog_2`) with scalar registers while keeping the 1-instruction OOM check (`if (!free_bm) fault`), cutting dynamic `heap_ops` by **55.6%** (`55,296 → 24,576`) and improving 65,536-root P99 tail latency on both seeds.

CPU-only verification and timing; no physical GPU timing, PCIe/NVLink sync latency, HBM bandwidth, power/energy, or bare-metal firmware boot claims.

## Run

From repository root (tested on Python 3.11.2, NumPy 2.1.3, GCC 12.2.0):

```sh
python experiments/v18/experiment.py --test --seed 2010
mkdir -p runs/v18
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v18/experiment.py --seed 2010 --reps 15 --out runs/v18/2010.json --csv runs/v18/2010.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v18/experiment.py --seed 2011 --reps 15 --out runs/v18/2011.json --csv runs/v18/2011.csv
```

No compiled binaries are committed. Existing output paths are rejected. Do not run with `python -O`.

## Results (65,536 Root Processes / 77,824 Total Executed Processes, Seeds 2010 & 2011, 15 Interleaved Repeats)

Environment: Intel(R) Xeon(R) 6985P-C (AVX-512), Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, GCC 12.2.0 (`-O3 -march=native -fPIC -shared -std=c11`), `physical_gpu_ready=false`, CPU affinity `[0]`, single-thread BLAS/OMP/MKL, clock unfixed. Raw per-repeat samples are in `experiments/v18/measurements-65536.csv`.

Verification: `test_v05`–`test_v18` (all 12 test suites) PASS; adversarial UAF/Double-Free/Cross-Tenant memory-safety checks PASS (caught and fixed a temporal-safety missing-bounds bug `apc < pc < fpc` in escape analysis during development); 18 automatic affine-basis proofs/run, 23 GCC vectorized loops, 36 architecture comparisons/run (including 24 mid-flight crash-recovery checks/run), **0 leaked heap blocks**, and **zero mismatches** vs. `heap_os_reference`.

| Width | Engine | P50 (µs) | P95 (µs) | P99 (µs) | Throughput (M proc/s) | Speedup vs. VM | Host Syncs | Heap Ops | WAL Words | Leaked |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | `heap_interp` | 3,145.43–3,186.38 | 3,330.43–3,372.73 | 3,462.50–3,528.44 | 24.4–24.7 | 1.00x | 4,097 | 55,296 | 65,600 | 0 |
| 32 | `heap_jit_no_elide` | 473.80–479.82 | 543.89–561.62 | 588.60–605.15 | 162.2–164.3 | 6.64x | **1** | 55,296 | **15,424** | 0 |
| 32 | **`heap_jit_v5`** | **426.76–481.14** | **478.10–524.05** | **512.80–568.81** | **161.7–182.4** | **6.62–7.37x** | **1** | **24,576** | **15,424** | **0** |
| 64 | `heap_interp` | 3,579.20–3,583.37 | 3,960.75–4,054.15 | 4,353.33–4,573.53 | 21.7 | 1.00x | 4,097 | 55,296 | 65,600 | 0 |
| 64 | `heap_jit_no_elide` | 554.33–562.65 | 621.24–669.07 | 723.77–819.70 | 138.3–140.4 | 6.36–6.46x | **1** | 55,296 | **15,424** | 0 |
| 64 | **`heap_jit_v5`** | **550.19–582.07** | **616.52–641.14** | **703.99–710.70** | **133.7–141.4** | **6.16–6.51x** | **1** | **24,576** | **15,424** | **0** |

At 16,384 root processes (19,456 total), `heap_jit_v5` achieves **7.88–7.90x** (32-bit) and **7.69–7.74x** (64-bit) speedup over `heap_interp`.

## H/T/D/C/U

- **H**: Adding an O(1) 64-bit bitmask slab allocator (`SYS_ALLOC`/`SYS_FREE`/`HLOAD`/`HSTORE`) with spatial/temporal memory safety, zero-copy IPC heap transfer, live-only heap WAL, and Static Escape-Analysis Allocation Elision (`heap_jit_v5`) will outperform a C11 dynamic-heap VM by >6x while eliminating >50% of dynamic heap operations, >70% of WAL writes, all 49,152 context-switch spills, and all memory leaks under faults and crashes.
- **T**: 32/64-bit differential + mid-flight crash-recovery suite + explicit adversarial UAF/Double-Free/Cross-Tenant suite; GCC `-fopt-info-vec-optimized` audit; 15 interleaved timing repeats across 1,024 / 16,384 / 65,536 root processes (up to 77,824 processes), 2 seeds (2010, 2011), CPU affinity `[0]`.
- **D**: **PASS** on bit-exact functional equivalence, UAF/Double-Free/Cross-Tenant memory safety, crash recovery with **0 leaked blocks**, **6.62–7.37x** (32-bit) and **6.16–6.51x** (64-bit) speedup over `heap_interp`, **55.6%** `heap_ops` reduction (`55,296 → 24,576`), **76.5%** WAL copy reduction (`65,600 → 15,424`), **4,097x** `host_syncs` reduction (`4,097 → 1`), and consistent P99 improvement over `heap_jit_no_elide` on both seeds. **MIXED/NOISE-BOUNDED** on single-core CPU P50 delta between `heap_jit_v5` and `heap_jit_no_elide` (`0.95–1.11x`) because uncontended single-core `ctzll` on a register-resident `uint64_t` takes ~1 cycle (the 55.6% atomic-operation reduction is expected to matter far more under multi-SM GPU contention, which remains **UNCERTAIN** without physical GPU hardware).
- **C**: Fixed 64-slot slab pool relies on epoch consumer drain to reclaim escaping allocations before exhausting slots; larger multi-word bitmask slabs would be needed for workloads holding >64 concurrent live heap allocations per epoch.
- **U**: CPU-only VM (`physical_gpu_ready=false`); single-core affinity `[0]`; unfixed CPU clock; no physical GPU or hardware NVMe WAL.

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v18/2010.json`: `98fe8397f9330b39cfe0a8cf0573098d862a5fd951f14c446343458d9b388dac`
- `runs/v18/2011.json`: `ea16ad26296066b7ed47590bf2171fc6d228d89bebac291e4f39489e7735885c`

Source fingerprints (SHA-256):
- `experiments/v18/runtime.py`: `3bc14252dd70b23fd50fe26f507d50d9f9afcf2478bc5455417da07b90c1920f`
- `experiments/v18/experiment.py`: `426ce7cbdd490a697074f38d1f8bd6f97ea9b3198023867446b8cc8acb32ed99`
- `experiments/v17/runtime.py`: `1598e800ef9367224638e6d49ec5ff6aaafbe8ffc878dcfc681a39a8a0e04bd8`
