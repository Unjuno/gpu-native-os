# GPU-Native OS v3.2 — High-Level `GNO-C` Predicated Compiler (`if/else` → Branchless `SEL`, `for` Loops) & Warp-Divergence-Free SIMD/JIT

v3.2 adds a **built-in high-level C-like compiler (`cc`)** inside `GNO-Shell` so developers can write readable `*.gnoc` programs with named variables (`let`), counted loops (`for step in 0..4`), and data-dependent conditionals (`if (...) { ... } else { ... }`) directly inside `GNO-VFS`, automatically lowering branches into **warp-divergence-free predicated `SEL` instructions** (`GNB2` 16-register bytecode).

## Developer Quickstart

```bash
# 1. Run the GNO-C developer demo & export live 640x200 GPU framebuffer PNG
python3 -m experiments.v32.cli --demo --save-png experiments/v32/gno_v32_terminal.png

# 2. Boot into the interactive v3.2 GNO-Shell REPL (with `cc`, `run`, `bench`, pipes, `sh`)
python3 -m experiments.v32.cli --interactive

# 3. Run full AST-oracle verification & 15-repeat 65,536-task benchmarks
python3 experiments/v32/experiment.py

# 4. Run all 23 CI regression suites (v0.5 through v3.2)
python3 -m unittest discover -s tests -v

# 5. Compile the unified v3.2 SM70+ CUDA megakernel on an NVIDIA GPU
nvcc -O3 -arch=sm_70 -c experiments/v32/gno_v32_megakernel.cu -o gno_v32_megakernel.o
```

## Verification & Benchmarks (H / T / D / C / U)

- **Environment**: `Intel(R) Xeon(R) 6985P-C` (AVX-512), `Linux-6.12.105+-x86_64`, Python `3.11.2`, `gcc 12.2.0` (`-O3 -march=native -fPIC -shared -std=c11`), CPU affinity `[0]`, 15 interleaved repeats, `physical_gpu_ready = false`.
- **Raw Data**: [`measurements-v32.csv`](./measurements-v32.csv)

### H1 — Bit-Exact Equivalence Against Independent Python AST Oracle (CONFIRMED)
- `eval_gnoc_ast_reference` (pure-Python AST interpreter with real `if/else` and `for` loops) matched C11 `interp`, 256-lane L1d-tiled Flat-SoA `soa`, and On-the-Fly Predicated `jit` **100% bit-for-bit** on `r0_sum`, `r0_xor`, samples, and full-array `r0_sha256` across `collatz.gnoc` and `clamp.gnoc`.
- Full CI regression (`test_v05`–`test_v32`): **23/23 PASS** (`67.163s`).

### H2 — Divergence-Free Predicated Execution Speedup (CONFIRMED, 65,536 tasks, 15 repeats P50)

| `GNO-C` Program | `interp` (C11 AoS) P50 | `soa` (256-lane Flat-SoA) P50 | `jit` (Predicated SIMD JIT) P50 | Speedup (`soa` / `jit`) |
|---|---:|---:|---:|---:|
| `collatz.gnoc` (4× `for` + `if/else`) | `8,731.28 µs` (`7.5 M/s`) | **`217.14 µs`** (`301.8 M/s`) | **`21.63 µs`** (**`3,030.0 M/s`**) | **`40.21×` / `403.68×`** |
| `clamp.gnoc` (`if (v < 16384)`) | `2,246.60 µs` (`29.2 M/s`) | **`92.48 µs`** (`708.6 M/s`) | **`9.36 µs`** (**`7,001.0 M/s`**) | **`24.29×` / `240.00×`** |

### U — Explicit Limitations
- `physical_gpu_ready = false` in the sandbox: real NVIDIA GPU `nvcc` execution, SM occupancy, HBM bandwidth, and direct DRM/KMS display scanout remain **UNCERTAIN** and open for community benchmarking.
