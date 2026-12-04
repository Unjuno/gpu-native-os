# Experiment v2.2: Same-Key RMW Slot-Caching & Coarse 16-Slot Chunked Dirty-WAL Ablation (`gno_jit_v9`)

## Hypothesis (H)
1. **H1 (Static Same-Key RMW Slot-Caching + Fault-Free Direct-Commit KV)**: On straight-line services where `KV_PUT(r_key, r_val)` is dominated by `KV_GET(_, r_key)` on the same unmodified key register and no potentially-faulting instruction follows `KV_PUT` (e.g., `stage1_kv_relay`), `gno_jit_v9` can statically cache the resolved hash slot index and commit `e_kv_val[rmw_slot] = r_val` directly without a second hash probe or shadow buffer, cutting `kv_probes` by `≥ 15%` vs `gno_jit_v8` (`≥ 35%` vs `kvfs_interp`) while preserving 100% exact ACID/crash-recovery equivalence with the scalar Python oracle.
2. **H2 (16-Slot Cache-Line / Warp-Aligned Chunked Dirty-WAL)**: Replacing v2.1's scalar per-slot `__builtin_ctzll` dirty-WAL (`gno_jit_v8`) with a 32-bit chunk bitmap (`32` chunks × `16` contiguous slots) vectorized to AVX-512 will beat `gno_jit_v8` on single-core P50 while maintaining low WAL write amplification.

## Test Design (T)
- **Exact Apples-to-Apples Workload**: Identical v2.1 multi-tenant ACID KVFS + 3-stage persistent pipeline workload (`build_v21_kvfs_programs`, `gen_v21_workload`, `quantum = 24`, `gas_limit = 96`) verified against independent scalar oracle `v21_os_reference`.
- **Architectures Compared (Single-Core Pinned, Interleaved 15 Repeats)**:
  1. `kvfs_interp`: C11 host-synchronized bytecode VM.
  2. `gno_jit_v8`: v2.1 baseline (exact 8×64-bit sparse dirty-slot KV-WAL + static RAW forwarding).
  3. `gno_jit_v9`: v2.2 (Same-Key RMW Slot-Caching + Direct-Commit KV + 16-slot vectorized chunked dirty-WAL + CUDA SM70+ warp-coalesced chunked WAL emitter `emit_v22_kvfs_cuda`).
- **Environment**:
  - CPU: `Intel(R) Xeon(R) 6985P-C` (pinned to core `[0]`, single-threaded BLAS/OMP/MKL)
  - OS / Compiler / Runtime: `Linux-6.12.105+-x86_64-with-glibc2.36`, `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -fPIC -shared -std=c11`), Python `3.11.2`, NumPy `2.1.3`
  - Physical GPU: `nvcc_available = False`, `nvidia_smi_available = False`, `physical_gpu_ready = False` (CPU emulation only).

## Data (D)

### Correctness & Compiler Audit
- `call_sites_inlined`: **7**, `kv_reads_forwarded`: **1**, `kv_rmw_slots_cached`: **1** (`stage1_kv_relay`), `affine_runs_proved`: **10**, `escape_elided_programs`: **1**, `gcc_vectorized_loops`: **105** (32-bit) / **101** (64-bit).
- `arch_comparisons`: **18/18 PASS** per bit-width; `crash_recovery_checks`: **12/12 PASS** per bit-width; `leaked_blocks = 0`.
- Full CI regression suite (`python3 -m unittest discover -s tests -v`): **16/16 PASS** (`test_v05`–`test_v22`) in `40.472s`.

### 65,536 Root Tasks (90,112 Total Multi-Hop Tasks) — 2 Seeds × 15 Interleaved Repeats (Single Core)

| Seed | Bits | Architecture | P50 (µs) | P95 (µs) | P99 (µs) | Throughput (M tasks/s) | vs `interp` | vs `v8` | `kv_probes` | `wal_words` | `leaked` |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2410 | 32 | `kvfs_interp` | 4285.84 | 4602.94 | 4756.93 | 21.03 | 1.00× | — | 79,872 | 1,048,832 | 0 |
| 2410 | 32 | `gno_jit_v8` | **826.15** | **988.96** | **1219.10** | **109.07** | **5.19×** | 1.00× | 63,488 | **97,792** | 0 |
| 2410 | 32 | `gno_jit_v9` | 836.91 | 991.01 | 1229.80 | 107.67 | 5.12× | 0.99× | **51,200** | 804,352 | 0 |
| 2411 | 32 | `kvfs_interp` | 4303.72 | 4811.92 | 4999.35 | 20.94 | 1.00× | — | 79,872 | 1,048,832 | 0 |
| 2411 | 32 | `gno_jit_v8` | 836.18 | 1006.09 | 1204.19 | 107.77 | 5.15× | 1.00× | 63,488 | **97,792** | 0 |
| 2411 | 32 | `gno_jit_v9` | **833.89** | **983.85** | **1179.70** | **108.06** | **5.16×** | **1.00×** | **51,200** | 804,352 | 0 |
| 2410 | 64 | `kvfs_interp` | 5004.38 | 5442.05 | 6118.20 | 18.01 | 1.00× | — | 79,872 | 1,048,832 | 0 |
| 2410 | 64 | `gno_jit_v8` | **995.55** | **1269.29** | 1756.06 | **90.52** | **5.03×** | 1.00× | 63,488 | **97,792** | 0 |
| 2410 | 64 | `gno_jit_v9` | 1066.75 | 1323.17 | **1747.65** | 84.47 | 4.69× | 0.93× | **51,200** | 804,352 | 0 |
| 2411 | 64 | `kvfs_interp` | 4574.57 | 4815.11 | 5195.17 | 19.70 | 1.00× | — | 79,872 | 1,048,832 | 0 |
| 2411 | 64 | `gno_jit_v8` | **862.77** | **1061.54** | 1387.76 | **104.45** | **5.30×** | 1.00× | 63,488 | **97,792** | 0 |
| 2411 | 64 | `gno_jit_v9` | 968.87 | 1143.38 | **1203.37** | 93.01 | 4.72× | 0.89× | **51,200** | 804,352 | 0 |

Raw per-repeat measurements (all 36 rows across 1,024 / 16,384 / 65,536 root tasks and both seeds) are recorded in `experiments/v22/measurements-65536.csv`.

### SHA-256 Fingerprints
- `experiments/v22/runtime.py`: `df7330bbf22c58b30a4d4c26399f2195601e5bd18bfdc9ab5536ab7cabe3f284`
- `experiments/v22/experiment.py`: `0e6dbe66ec6e495823e54e1fc270e2f3bb5fe1a057100d78d610a87ac1dcb5db`
- `experiments/v22/measurements-65536.csv`: `17bdb9e82f5cac1b6a14d9f37cab1da27d0d87396e821535efb87a8eb6a28ca7`
- `tests/test_v22.py`: `1fcf351769a7a6c9fd812a4a22a9e965d5bb935a52ccc2f428d03d481f4829c5`
- `runs/v22/2410.json`: `cde6e00f3052b6460d0c10b09f36960fefade52c3a4191751db493397a24ab47`
- `runs/v22/2411.json`: `d3c520a5c9404b8cc09ad1fd94dd347a0f96013f4b3122ebc1be30e2eabcebe2`

## Conclusion (C)
- **H1 PASS (Same-Key RMW Slot-Caching + Direct-Commit KV)**: Statically eliminates 12,288 redundant hash probes (`kv_probes`: `63,488 → 51,200`, **-19.4%** vs `gno_jit_v8`, **-35.9%** vs `kvfs_interp`) with zero semantic drift (`18/18` arch comparisons + `12/12` crash recovery checks PASS) and lowers 64-bit P99 on both seeds (`-0.5%` and `-13.3%`).
- **H2 FALSIFIED (Honest Negative Result — Hash-Scattering Occupancy Collapse)**: Coarse 16-slot chunking on a multiplicative-hashed KV table fails from first principles because multiplicative hashing spreads ~40–60 mutated keys per epoch uniformly across all 32 chunks (`32/32` chunks dirty every epoch). As a result, `gno_jit_v9`'s `wal_words_copied` regresses **8.22×** (`97,792 → 804,352` words — identical to a full 512-slot dump), causing a **7–11% 64-bit P50 regression** (`0.89–0.93×` vs `gno_jit_v8`) and flat 32-bit P50 (`0.99–1.00×`).
- **First-Principles Architectural Takeaway**: Coarse chunked dirty-tracking only wins when writes have **spatial locality** (sequential arrays); for **hash-scattered** KV tables, the Pareto-optimal design is **RMW Slot-Caching + Append-Only Contiguous WAL Log** (linear SIMD append of *only* mutated `(slot, key, val)` records — avoiding both bit-scan scatter AND chunk write amplification) or keeping `gno_jit_v8`'s exact 8×64-bit sparse dirty mask (`97,792` words) combined with RMW slot-caching.

## Uncertainties (U)
- **Physical GPU Hardware (`physical_gpu_ready = false`)**: All measurements are single-core x86_64 C11 emulation timings. On a physical SM70+ GPU with 128-byte HBM cache lines and warp-coalesced memory transactions, the trade-off between 16-slot chunked flushing (`emit_v22_kvfs_cuda`), exact sparse flushing, and append-only WAL rings remains **UNCERTAIN** until profiled on real GPU hardware.
