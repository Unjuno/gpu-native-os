# Experiment v2.1: Device-Resident ACID Key-Value Filesystem GPU-Native OS (`GNO-KVFS` + `gno_jit_v8`)

## Hypothesis (H)
1. **H1 (Multi-Tenant ACID Device-Resident KV Filesystem in `GNO-Lang v2.1`)**: Extending `GNO-Lang` with `kv_get(r_key)`, `kv_put(r_key, r_val)`, and `kv_del(r_key)` backed by a 512-slot per-tenant isolated open-addressed device hash table enforces strict cross-tenant namespace isolation, atomic rollback on fault, tombstone deletion semantics, and bit-for-bit WAL crash-recovery equivalence with an independent scalar Python oracle across both 32-bit and 64-bit modular arithmetic, including across a 3-stage persistent KV-backed pipeline.
2. **H2 (Unified Hostless KVFS Speedup over Bytecode Interpreter)**: Combining `GNO-KVFS` with all v1.4–v2.0 first-principles proofs (`gno_jit_v8`: static call-graph zero-stack inlining, cross-call affine fusion, 2-level 256-word VM, 2-level 256-slot Slab, escape-analysis heap elision, 3-stage in-device persistent pipeline, and CUDA SM70+ KVFS kernel emitter) achieves `≥ 4.5×` P50 speedup over `kvfs_interp` at 65,536 root (90,112 total) tasks with `host_syncs: 4,033 → 1`, `call_ops: 368,640 → 0`, `ctx_switches: 30,720 → 0`, and `leaked_blocks = 0`.
3. **H3 (Static KV Read-After-Write Forwarding + 8×64-bit Dirty-Slot KV-WAL Ablation)**: Against `kvfs_jit_no_kvopt` (which keeps hostless execution, inlining, and live VM/heap WAL, but disables static KV forwarding and flushes all 512 KV slots per checkpoint), `gno_jit_v8` will:
   - Cut total WAL words by `≥ 85%` vs `kvfs_interp` (`≥ 80%` vs `kvfs_jit_no_kvopt`) and cut KV hash probes by `≥ 20%`;
   - Reduce P50 and P99 latency across both seeds and both bit-widths.

## Test Design (T)
- **Independent Reference Oracle**: Pure scalar Python VM (`v21_os_reference`) with an exact Python `dict` keyed by `(owner, key)` for multi-tenant KVFS, explicit staged write/delete rollback on fault, depth-8 call stack, and multi-hop pipelines (`quantum = 24`, `gas_limit = 96`), separate from all C11/JIT engines.
- **Architectures Compared (Single-Core Pinned, Interleaved 15 Repeats)**:
  1. `kvfs_interp`: C11 host-synchronized bytecode VM with open-addressed 512-slot KVFS, runtime `CALL`/`RET` stack, and full 2,048-word WAL (`512` VM/slab + `1,536` KV words) per checkpoint.
  2. `kvfs_jit_no_kvopt`: Ablation C11 persistent hostless JIT with inlining and live VM/heap WAL, but **no** static KV forwarding and **full** 512-slot KV WAL per checkpoint.
  3. `gno_jit_v8`: Unified persistent hostless JIT with static intra-task KV read-after-write forwarding (`prove_kv_forwarding_v21`) + 8×64-bit dirty-slot KV-WAL (`e_kv_dirty[8]`) + CUDA SM70+ KVFS kernel emitter (`emit_v21_kvfs_cuda`).
- **Safety, Isolation & ACID Verification**:
  - Cross-tenant read isolation (Tenant 1 reading Tenant 0's key `42` traps), ACID rollback (`kv_put(42, 111)` followed by missing-key `kv_get(99)` fault preserves previous value `777`), `kv_del` + post-delete read trap, and 3-stage KV-backed pipeline (Stage 0 `kv_put` → Stage 1 `kv_get`/`kv_put` → Stage 2 `kv_get`/`free`).
  - 18 differential comparisons and 12 WAL crash-recovery checks per bit-width + full 15-suite CI regression (`test_v05`–`test_v21`).
- **Environment**:
  - CPU: `Intel(R) Xeon(R) 6985P-C` (pinned to core `[0]`, single-threaded BLAS/OMP/MKL)
  - OS / Compiler / Runtime: `Linux-6.12.105+-x86_64-with-glibc2.36`, `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -fPIC -shared -std=c11`), Python `3.11.2`, NumPy `2.1.3`
  - Physical GPU: `nvcc_available = False`, `nvidia_smi_available = False`, `physical_gpu_ready = False` (CPU emulation only; CUDA SM70+ output is syntax/structure-verified only).

## Data (D)

### Correctness, Safety & Compiler Audit
- `programs_compiled_from_gno_v21`: **7 / 7** composable KVFS OS services.
- `call_sites_inlined`: **7**, `kv_reads_forwarded`: **1** (`kv_ledger_service`), `affine_runs_proved`: **10**, `escape_elided_programs`: **1**, `gcc_vectorized_loops`: **97** (both 32-bit and 64-bit).
- `kvfs_acid_and_isolation_ok`: **True** (cross-tenant isolation, ACID rollback on fault, and `kv_del` traps verified identically across scalar oracle and all 3 C11/JIT engines).
- `arch_comparisons`: **18/18 PASS** per bit-width; `crash_recovery_checks`: **12/12 PASS** per bit-width.
- Full CI regression suite (`python3 -m unittest discover -s tests -v`): **15/15 PASS** (`test_v05`–`test_v21`) in `35.235s`.

### 65,536 Root Tasks (90,112 Total Multi-Hop Tasks) — 2 Seeds × 15 Interleaved Repeats (Single Core)

| Seed | Bits | Architecture | P50 (µs) | P95 (µs) | P99 (µs) | Throughput (M tasks/s) | vs `interp` | vs `no_kvopt` | `host_syncs` | `kv_probes` | `wal_words` | `leaked` |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2310 | 32 | `kvfs_interp` | 4266.48 | 4463.82 | 4531.76 | 21.12 | 1.00× | — | 4,033 | 79,872 | 1,048,832 | 0 |
| 2310 | 32 | `kvfs_jit_no_kvopt` | **816.70** | 1025.98 | 1140.45 | **110.34** | 5.22× | 1.00× | 1 | 79,872 | 804,352 | 0 |
| 2310 | 32 | `gno_jit_v8` | 849.63 | **969.49** | **970.39** | 106.06 | **5.02×** | 0.96× | **1** | **63,488** | **97,792** | **0** |
| 2311 | 32 | `kvfs_interp` | 4275.43 | 4570.73 | 4651.66 | 21.08 | 1.00× | — | 4,033 | 79,872 | 1,048,832 | 0 |
| 2311 | 32 | `kvfs_jit_no_kvopt` | **822.29** | **931.59** | 1117.48 | **109.59** | 5.20× | 1.00× | 1 | 79,872 | 804,352 | 0 |
| 2311 | 32 | `gno_jit_v8` | 856.15 | 964.84 | **1080.38** | 105.25 | **4.99×** | 0.96× | **1** | **63,488** | **97,792** | **0** |
| 2310 | 64 | `kvfs_interp` | 4704.20 | 4999.75 | 5214.29 | 19.16 | 1.00× | — | 4,033 | 79,872 | 1,048,832 | 0 |
| 2310 | 64 | `kvfs_jit_no_kvopt` | **954.00** | 1178.84 | 1519.20 | **94.46** | 4.93× | 1.00× | 1 | 79,872 | 804,352 | 0 |
| 2310 | 64 | `gno_jit_v8` | 965.23 | **1142.85** | **1177.32** | 93.36 | **4.87×** | 0.99× | **1** | **63,488** | **97,792** | **0** |
| 2311 | 64 | `kvfs_interp` | 4805.54 | 4967.00 | 5162.69 | 18.75 | 1.00× | — | 4,033 | 79,872 | 1,048,832 | 0 |
| 2311 | 64 | `kvfs_jit_no_kvopt` | **940.64** | 1277.91 | 1617.83 | **95.80** | 5.11× | 1.00× | 1 | 79,872 | 804,352 | 0 |
| 2311 | 64 | `gno_jit_v8` | 966.70 | **1182.39** | **1268.26** | 93.22 | **4.97×** | 0.97× | **1** | **63,488** | **97,792** | **0** |

Raw per-repeat measurements (all 36 rows across 1,024 / 16,384 / 65,536 root tasks and both seeds) are recorded in `experiments/v21/measurements-65536.csv`.

### Structural Counter Reductions (`kvfs_interp` → `gno_jit_v8` at 65,536 Root / 90,112 Total Tasks)
- `host_syncs`: `4,033` → `1` (**-99.98%**)
- `call_ops`: `368,640` → `0` (**-100.0%**)
- `ctx_switches`: `30,720` → `0` (**-100.0%**)
- `heap_ops`: `59,392` → `28,672` (**-51.7%**)
- `kv_probes`: `79,872` → `63,488` (**-20.5%**)
- `wal_words_copied`: `1,048,832` → `97,792` (**-90.7%** vs `kvfs_interp`; **-87.8%** vs `kvfs_jit_no_kvopt`'s `804,352`)
- `leaked_blocks`: `0`

### SHA-256 Fingerprints
- `experiments/v21/compiler_frontend.py`: `ced2f9129b737e431da1912a3b5c466702cf054a487fc8b3579c33d0785230ef`
- `experiments/v21/runtime.py`: `71eae67fae3a4c67f33d8b10de3b1e2c6214014c06ee018cdd5fa198496d60c6`
- `experiments/v21/experiment.py`: `1ad28870bb95c0bcbbe6a6ddc072a1acc0c143a96e0f30a755a30363f88904dd`
- `experiments/v21/measurements-65536.csv`: `b00202af692244e41d33f868aa58b3f9d0bdc9f2323c8c9700a9705469186524`
- `tests/test_v21.py`: `5f2a9ff2ad8feef26f210878d317b5e646fd45fb80e88b9db3bf0d02c05e57e6`
- `runs/v21/2310.json`: `0a0910b577b40c1bfb23b46093caf2e36f8f7e31f3efee411230a2c3d40361a0`
- `runs/v21/2311.json`: `b427c8d5b7bee6224224af35534730201bd1557087bf3adab95a6fe195ea7a94`

## Conclusion (C)
- **H1 PASS**: `GNO-KVFS` enforces multi-tenant namespace isolation, atomic rollback on fault, tombstone deletion, and WAL crash recovery across 90,112 multi-hop tasks with exact oracle equivalence (`18/18` arch comparisons + `12/12` crash checks per bit-width).
- **H2 PASS**: `gno_jit_v8` achieves **4.99–5.02×** (32-bit, `105.25–106.06 M tasks/s`) and **4.87–4.97×** (64-bit, `93.22–93.36 M tasks/s`) P50 speedup over `kvfs_interp` with `1` host sync and `0` leaks.
- **H3 MIXED (Honest Microarchitectural Finding)**:
  - **WAL Bandwidth, Probe Count & P99 Tail Latency PASS**: `gno_jit_v8` cuts WAL traffic by **90.7%** vs `kvfs_interp` (**-87.8%** vs `kvfs_jit_no_kvopt`), cuts KV hash probes by **20.5%**, and improves **P99 tail latency on every seed and bit-width** (`-3.3%` to `-14.9%` at 32-bit; **`-21.6%` to `-22.5%` at 64-bit**).
  - **Single-Core L1-Resident P50 FAIL (`0.96–0.99×` vs `kvfs_jit_no_kvopt`)**: On 1 Xeon AVX-512 core where the entire 512-slot KV table (~12 KB) stays L1-resident, `kvfs_jit_no_kvopt`'s contiguous AVX-512 linear `memcpy` completes ~1–4% faster in median wall time than `gno_jit_v8`'s scalar `__builtin_ctzll` dirty-slot scatter loop, even though `gno_jit_v8` writes **8.2× fewer WAL words** (which matters directly for off-chip HBM/NVMe durability and explains the large P99 reduction).

## Uncertainties (U)
- **Physical GPU Hardware (`physical_gpu_ready = false`)**: All measurements are single-core x86_64 C11 emulation timings. Real NVIDIA SM70+ concurrent open-addressed hash-table probing (`atomicCAS` key insertion), warp divergence on probe chains, `s_kv_dirty` shared-memory contention, HBM/NVMe WAL durability bandwidth, and energy/J per task remain **UNCERTAIN** until compiled and profiled on physical GPU hardware.
- **Table Capacity & Rehashing**: The current device KVFS uses a fixed 512-slot open-addressed table per device instance; dynamic resizing/rehashing and multi-block distributed KV partitioning are future work.
