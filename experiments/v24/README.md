# Experiment v2.4: Real-Time Priority-Bucketed Preemptive Scheduler & Multi-Tenant ACID Pub/Sub Event Broker (`gno_jit_v11`)

## H — Hypotheses
Generalizing the GPU-native OS to run **mixed-criticality real-time workloads** (RT `prio=0` telemetry publishers, Interactive `prio=1` subscribers + ACID KVFS, Batch `prio=2` SIMD compute & fault-isolated tenants) inside a single persistent device-resident kernel (`host_syncs = 1`):

1. **H1 (Real-Time Priority SLA + Multi-Tenant ACID Pub/Sub Correctness)**:
   Extending `GNO-Lang` with hardware-isolated per-tenant Pub/Sub syscalls (`pub`/`sub`, 64 channels = 4 topics × 16 tenants) and canonical 3-tier epoch priority ordering (`RT -> Interactive -> Batch`, FIFO within tier) achieves **0 priority inversions**, **0 heap leaks**, **0 call_ops**, and **100% bit-exact parity** with the independent scalar Python oracle (`v24_os_reference`) under normal execution and mid-epoch crash recovery.
2. **H2 (Priority-Bucketed Homogeneous Dispatch + Static Direct-Pub Commit + 64-bit Sparse Pub/Sub WAL)**:
   Using O(1) L1 priority-bucket compaction (`pb[3][128]`) to restore intra-tier program homogeneity from interleaved arrivals, combined with static fault-free Direct-Pub Commit (`direct_pub_programs = 2`) and 64-bit sparse Pub/Sub WAL (`e_pub_dirty`), will cut WAL traffic dramatically and outperform both `prio_pubsub_interp` and uncompacted `gno_jit_v11_naive` on latency and throughput.

## T — Tests & Verification
- **Independent Scalar Python Oracle**: `v24_os_reference` (strict 3-tier `(epoch, prio, tid)` execution, ACID KVFS + ACID Pub/Sub rollback, WAL crash recovery).
- **Parity & Crash-Recovery Suite (`check_suite`)**:
  - 32-bit and 64-bit exact parity across `n = 64` and `n = 384` (`crash_after_wave in {0, 1, 2}` epochs) across all 3 engines (`prio_pubsub_interp`, `gno_jit_v11_naive`, `gno_jit_v11_opt`).
  - Result: **12/12** arch comparisons + **6/6** crash-recovery checks PASS per bit-width; `prio_inversions = 0`, `leaked_blocks = 0`, `call_ops = 0`, `host_syncs = 1`, `direct_pub_programs = 2`, `kv_rmw_slots_cached = 1`, `call_sites_inlined = 7`, `affine_runs_proved = 9`, `escape_elided_programs = 1`.
- **Full CI Regression**: `python3 -m unittest discover -s tests -v` — **18/18 test suites (`test_v05`–`test_v24`) PASS in 52.940s**.
- **Compiler Vectorization & CUDA Emitter**: GCC `-fopt-info-vec-optimized` reported **44 vectorized loops** (32-bit and 64-bit); SM70+ Warp-Coalesced Priority-Bucketed Pub/Sub kernel (`emit_v24_prio_pubsub_cuda`) emitted and structurally verified.

## D — Data (Single-Core, 2 Seeds × 15 Interleaved Repeats, 65,536 Root / 98,304 Total Tasks)
Environment: `Intel(R) Xeon(R) 6985P-C` (AVX-512), `Linux-6.12.105+-x86_64-with-glibc2.36`, Python `3.11.2`, NumPy `2.1.3`, `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -fPIC -shared -std=c11`), `taskset -c 0`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, `physical_gpu_ready = false`. Raw per-repeat timings are archived in [`measurements-65536.csv`](measurements-65536.csv).

| Seed / Bits | Architecture | P50 (µs) | P95 (µs) | P99 (µs) | P99 vs naive | Throughput | vs interp / vs naive | `wal_words` | `host_syncs` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| **2610 / 32-bit** | `prio_pubsub_interp` | 5332.17 | 5815.78 | 6480.86 | +545.3% | 18.44 M/s | 1.00× / 0.12× | 950,528 | 1,537 |
| | `gno_jit_v11_naive` | 637.21 | 798.26 | 1004.37 | 0.0% | 154.27 M/s | 8.37× / 1.00× | 46,336 | 1 |
| | `gno_jit_v11_opt` | **621.66** | 858.61 | **943.19** | **-6.1%** | **158.13 M/s** | **8.58× / 1.03×** | **17,664** | **1** |
| **2611 / 32-bit** | `prio_pubsub_interp` | 5424.87 | 5925.53 | 6629.80 | +582.3% | 18.12 M/s | 1.00× / 0.12× | 950,528 | 1,537 |
| | `gno_jit_v11_naive` | 652.31 | 775.33 | 971.68 | 0.0% | 150.70 M/s | 8.32× / 1.00× | 46,336 | 1 |
| | `gno_jit_v11_opt` | **623.09** | **757.05** | **936.02** | **-3.7%** | **157.77 M/s** | **8.71× / 1.05×** | **17,664** | **1** |
| **2610 / 64-bit** | `prio_pubsub_interp` | 5972.17 | 6651.25 | 7573.57 | +426.6% | 16.46 M/s | 1.00× / 0.13× | 950,528 | 1,537 |
| | `gno_jit_v11_naive` | **754.49** | 1125.24 | 1438.10 | 0.0% | **130.29 M/s** | **7.92× / 1.00×** | 46,336 | 1 |
| | `gno_jit_v11_opt` | 818.93 | **897.28** | **1005.61** | **-30.1%** | 120.04 M/s | 7.29× / 0.92× | **17,664** | **1** |
| **2611 / 64-bit** | `prio_pubsub_interp` | 6030.57 | 7183.21 | 8961.94 | +527.6% | 16.30 M/s | 1.00× / 0.12× | 950,528 | 1,537 |
| | `gno_jit_v11_naive` | **746.33** | 1014.14 | 1428.06 | 0.0% | **131.72 M/s** | **8.08× / 1.00×** | 46,336 | 1 |
| | `gno_jit_v11_opt` | 821.60 | **953.88** | **1148.17** | **-19.6%** | 119.65 M/s | 7.34× / 0.91× | **17,664** | **1** |

*(All JIT runs maintain `kv_probes = 65,536` vs `81,920` for `prio_pubsub_interp` (`-20.0%`), `prio_inversions = 0`, `leaked_blocks = 0`, `call_ops = 0`.)*

## C — Conclusions
- **H1 PASS**: Full mixed-criticality Real-Time Priority Scheduling + Multi-Tenant ACID Pub/Sub + ACID KVFS + 3-stage Multi-Hop Pipeline runs in a single persistent kernel (`host_syncs: 1,537 -> 1`, `prio_inversions = 0`, `18/18` CI PASS) at **158.13 M tasks/s** (`8.58–8.71×` vs `prio_pubsub_interp`) at 32-bit and **120–131 M tasks/s** (`7.29–8.08×` vs `prio_pubsub_interp`) at 64-bit.
- **H2 MIXED (32-bit & P99/WAL Clear Win; 64-bit P50 Regression Recorded Honestly)**:
  - **Wins**: `gno_jit_v11_opt` cuts WAL traffic by **-61.9%** vs `naive` (`46,336 -> 17,664`, **-98.1%** vs `interp`), cuts P99 tail latency on **4/4** seed×bits conditions (**-3.7% to -30.1%** vs `naive`), and wins P50 across all 32-bit runs (`1.03–1.05×` vs `naive`, **158.1 M tasks/s**).
  - **64-bit P50 Regression (`0.91–0.92×` vs `naive`)**: Inlining both the homogeneous `pb[pr]` switch and the mixed fallback switch inside one C function doubles L1i code footprint, and indirect indexed loads `regs_in[rj * n + b[bi]]` on 8-byte 64-bit words disrupt linear stride-1 hardware prefetching compared to `naive`'s single linear scan. Next-step candidate (v2.5): outline the cold heterogeneous fallback (`__attribute__((noinline))`) and replace `uint32_t pb[3][128]` with compact linear-prefetched dispatch or direct-stride SoA bucketing.

## U — Uncertainties & Boundaries
- `physical_gpu_ready = false`: All timings are single-core CPU emulation on `Intel Xeon 6985P-C`. Physical GPU metrics (PCIe/NVLink latency, SM occupancy, shared-memory priority bucketing throughput, HBM/NVMe bandwidth, power/energy) remain **UNCERTAIN** until measured on SM70+ hardware.

## Artifact SHA-256 Fingerprints
- `experiments/v24/compiler_frontend.py`: `e55f0e55c627bc537b4a97e10bfa40acd8d26abcaa3d7fbd71d01dfb69efe4e8`
- `experiments/v24/runtime.py`: `634644f92a80f7cd95079265850639519efe46d16f1e827874455e4ad99c5d36`
- `experiments/v24/experiment.py`: `5d9c1e4f5d45e2203497691bfae153bb2e6fcb65706129cf5db53ade14de3bf5`
- `experiments/v24/measurements-65536.csv`: `39818e8490df5d0243894f132661834e6f96ad3294c62c34778c62635f5d7a77`
- `tests/test_v24.py`: `5e3ee43d9d0d6f1d992705600bb825855e650295bf14037c120b313e6e052276`
