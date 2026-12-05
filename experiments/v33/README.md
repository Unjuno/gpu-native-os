# GPU-Native OS v3.3 — Zero-Copy Lock-Free GPU IPC Pipes (`GNO-IPC`) & Vertical Register-Fused Multi-Process DAG Execution

v3.3 eliminates POSIX-style kernel pipe copies between parallel GPU processes by adding stream input (`in0` → `GNO_OP_IN0`) to `GNO-C`, an OS-level multi-process pipeline command (`dag <binA> <binB> [n_tasks]`), a **1 KB L1d-resident zero-copy shared ring (`zero_copy_soa`)**, a **vertical register-fused DAG JIT (`fused_jit`, 0 bytes of intermediate IPC memory traffic)**, and a unified SM70+ CUDA IPC megakernel (`gno_v33_megakernel.cu`).

## Developer Quickstart

```bash
# 1. Run the 2-stage GPU IPC pipeline demo & export live 640x200 GPU framebuffer PNG
python3 -m experiments.v33.cli --demo --save-png experiments/v33/gno_v33_terminal.png

# 2. Boot into the interactive v3.3 GNO-Shell REPL (with `cc`, `dag`, `run`, `bench`, pipes, `sh`)
python3 -m experiments.v33.cli --interactive

# 3. Run full 2-stage AST-oracle verification & 15-repeat 65,536-task IPC benchmarks
python3 experiments/v33/experiment.py

# 4. Run all 24 CI regression suites (v0.5 through v3.3)
python3 -m unittest discover -s tests -v

# 5. Compile the unified v3.3 SM70+ CUDA IPC megakernel on an NVIDIA GPU
nvcc -O3 -arch=sm_70 -c experiments/v33/gno_v33_megakernel.cu -o gno_v33_megakernel.o
```

## Verification & Benchmarks (H / T / D / C / U)

- **Environment**: `Intel(R) Xeon(R) 6985P-C` (AVX-512), `Linux-6.12.105+-x86_64`, Python `3.11.2`, `gcc 12.2.0` (`-O3 -march=native -fPIC -shared -std=c11`), CPU affinity `[0]`, 15 interleaved repeats, `physical_gpu_ready = false`.
- **Raw Data**: [`measurements-v33.csv`](./measurements-v33.csv)

### H1 — Bit-Exact 2-Stage Pipeline Equivalence (CONFIRMED)
- `eval_dag_ast_reference` (independent pure-Python AST 2-stage oracle executing `producer.gnoc | consumer.gnoc`) matched `staged_copy`, `zero_copy_soa`, and `fused_jit` **100% bit-for-bit** on `r0_sum`, `r0_xor`, samples, and full-array `r0_sha256`.
- Full CI regression (`test_v05`–`test_v33`): **24/24 PASS** (`67.617s`).

### H2 — Zero-Copy & Register-Fused Multi-Process IPC Speedup (`producer | consumer`, 65,536 tasks, 15 repeats P50)

| IPC Mode | P50 Latency (µs) | Throughput | Speedup vs `staged_copy` | Intermediate IPC Memory Traffic |
|---|---:|---:|---:|---:|
| `staged_copy` (POSIX-style pipe copy) | `5,280.59 µs` | `12.4 M/s` | `1.00×` | `786,432 B` (`3×` buffer) |
| `zero_copy_soa` (1 KB L1d ring + Flat-SoA) | **`252.52 µs`** | **`259.5 M/s`** | **`20.91×`** | **`1,024 B`** (`-99.87%`) |
| `fused_jit` (Register-Fused Vertical DAG) | **`18.84 µs`** | **`3,478.7 M/s`** | **`280.30×`** | **`0 B`** (`-100%`) |

### U — Explicit Limitations
- `physical_gpu_ready = false` in the sandbox: real NVIDIA GPU `nvcc` execution of `gno_ipc_fused_dag_cuda`, SM register pressure across deeper DAGs, HBM bandwidth, and DRM/KMS display scanout remain **UNCERTAIN** and open for community benchmarking.
