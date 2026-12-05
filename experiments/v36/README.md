# GPU-Native OS v3.6 — Persistent Multi-Core / Multi-SM Worker Pool (`1M` Parallel Tasks) & Native C11 `GNO-FSIMG`

v3.6 lifts the single-core ceiling of v0.5–v3.5 with a **persistent lock-free `pthread` worker pool** (zero per-dispatch thread creation, 64-byte cache-line-isolated worker accumulators, automatic scaling to all online cores via `nproc` / `dag_mp`) and moves `GNO-FSIMG` sparse disk-image compaction from Python into **native C11 (`__builtin_ctzll`)**.

## Developer Quickstart

```bash
# 1. Run the 1,048,576-task multi-core scaling demo & export PNG
python3 -m experiments.v36.cli --demo --save-png experiments/v36/gno_v36_terminal.png

# 2. Boot interactively with multi-core `dag_mp` and persistent disk image
python3 -m experiments.v36.cli --interactive --image my_gpu_os.gnoi

# 3. Run full 1M-task scaling & C11 FSIMG verification + 15-repeat benchmarks
python3 experiments/v36/experiment.py

# 4. Run all 27 CI regression suites (v0.5 through v3.6)
python3 -m unittest discover -s tests -v
```

## Verification & Benchmarks (H / T / D / C / U)

- **Environment**: `Intel(R) Xeon(R) 6985P-C` (AVX-512, 2 online cores `[0, 1]`), `Linux-6.12.105+-x86_64`, Python `3.11.2`, `gcc 12.2.0` (`-O3 -march=native -pthread -std=c11`), 15 interleaved repeats, `physical_gpu_ready = false`.
- **Raw Data**: [`measurements-v36.csv`](./measurements-v36.csv)

### H1 — Bit-Exact Multi-Core & C11 Cold-Boot Equivalence (CONFIRMED)
- `1T` and `2T` matched the independent Python AST oracle (`n = 4,096`) and each other (`n = 1,048,576`, `sum=0xff9277c5`) **100% bit-for-bit** across all 5 reductions.
- Native C11 `save_sparse_image_c11` / `load_sparse_image_c11` restored the exact pre-shutdown VFS SHA-256 (`3199e4f1b430`).
- Full CI regression (`test_v05`–`test_v36`): **27/27 PASS** (`69.394s`).

### H2 — 1,048,576-Task 3-Stage Collective DAG Multi-Core Scaling (CONFIRMED, 0 B DRAM)

| Worker Pool | P50 Latency (µs) | Throughput | Scaling vs `1T` |
|---|---:|---:|---:|
| `1T` pool | `452.84 µs` | `2,315.6 M tasks/s` | `1.00×` |
| **`2T` persistent lock-free pool** | **`224.54 µs`** | **`4,669.8 M tasks/s`** | **`2.02×`** |

### H3 — Native C11 Bitmask `GNO-FSIMG` vs v3.5 Python (CONFIRMED)
- `c11_sparse_save_load`: **`2.86 µs`** (`6,302 B` payload) — **`57.9×` faster** than v3.5 Python (`165.63 µs`).
