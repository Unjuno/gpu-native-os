# GPU-Native OS v7.2 (`GNO-BSR-CODEGEN`) — BSR-8×8 AVX-512DQ Block-Sparse Kernel, Fill-Ratio Auto-Router & CUDA/WGSL Codegen

> **Hardware Honesty (`physical_gpu_ready = false`)**: All CPU timings ran on `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online vCPUs, `gcc -O3 -march=native`, `AVX-512DQ` active, Python `3.11.2`). Reference CUDA SM80+ (`gno_v72_bsr8_kernel.cu`) and WebGPU WGSL (`gno_v72_bsr8_kernel.wgsl`) kernels are provided and structurally tested, with zero fabricated GPU timings.

## Motivation (Directly From v7.1 Bottleneck Analysis)

In v7.1 (`GNO-HIER-SPARSE-BO`), scalar `sparse_csr` lost to `dense_gemv` (AVX-512DQ) by `1.46×` at $\rho=0.40$ despite executing `2.5×` fewer MACs, because irregular indirect gathers (`x[ci[p]]`) prevent 8-wide 64-bit SIMD vectorization. Real GPU-Native OS state matrices (warp-aligned capability tables, page-table directories, spatial tile partitions) exhibit **block-structured sparsity** (`8×8` dense sub-tiles matching 8-wide AVX-512DQ `uint64_t` registers and 8-lane CUDA/WGSL sub-warps).

## H / T / D / C / U Scientific Record

### H — Falsifiable Hypotheses
- **H1 (BSR-8×8 Beats Both Dense AVX-512 & Scalar CSR on Block-Structured Sparsity)**: On 8×8 block-sparse matrices ($\rho \in \{0.0625, 0.125, 0.25\}$) and even 50%-filled semi-block matrices (`fill_ratio = 0.50`), an exact 64-bit integer `BSR-8×8` AVX-512DQ kernel beats both `dense_gemv` and `sparse_csr` with `0` oracle mismatches and `-33%` metadata memory vs CSR.
- **H2 (Honest Negative Boundary on Unstructured Sparsity & Fill-Ratio Auto-Routing)**: On unstructured random sparsity ($\rho = 0.02$), `BSR-8×8` suffers severe fill-in bloat (`>10×` slower than `sparse_csr`), and an $O(1)$ structural router (`fill_ratio >= 0.35 && density < 0.50 -> BSR8 else CSR/Dense`) automatically avoids the regression.
- **H3 (Multi-Backend GPU Reference Codegen)**: Emit exact mod-$2^{64}$ `BSR-8×8` kernels for CUDA SM80+ (`__shfl_down_sync` 8-lane sub-warp reduction) and WebGPU WGSL (portable `U64(lo, hi)` arithmetic + workgroup shared memory).

### T — Experimental Setup & Protocol
- Matrix dimension: $N = 512$ (`64 × 64` grid of 8×8 blocks), `64` iterations per run, `repeats = 7` after warmup, reporting P50/P95/P99 µs, exact MACs, memory footprint (KB), and bit-exact FNV-1a checksum against an independent pure-Python exact mod-$2^{64}$ scalar oracle.

### D — Verified Results (`bsr-v72.csv`, `oracle_mismatches = 0`)

| Workload | Fill Ratio | Mode | Routed To | P50 (µs) | P99 (µs) | Total MACs | Mem (KB) | Bit-Exact |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `block_sparse_06` | 1.000 | `dense_gemv` | `dense_gemv` | 6,838.53 | 6,946.08 | 16,777,216 | 2,048.0 | PASS |
| `block_sparse_06` | 1.000 | `sparse_csr` | `sparse_csr` | 434.73 | 2,463.14 | 1,048,576 | 194.0 | PASS |
| `block_sparse_06` | 1.000 | **`auto_struct`** | **`bsr8_avx512`** | **152.34** | **174.99** | **1,048,576** | **129.2** | PASS |
| `block_sparse_12` | 1.000 | `dense_gemv` | `dense_gemv` | 4,681.17 | 7,510.80 | 16,777,216 | 2,048.0 | PASS |
| `block_sparse_12` | 1.000 | `sparse_csr` | `sparse_csr` | 790.78 | 2,819.11 | 2,097,152 | 386.0 | PASS |
| `block_sparse_12` | 1.000 | **`bsr8_avx512`** | **`bsr8_avx512`** | **254.10** | **258.96** | **2,097,152** | **258.2** | PASS |
| `block_sparse_25` | 1.000 | `dense_gemv` | `dense_gemv` | 5,926.81 | 8,256.31 | 16,777,216 | 2,048.0 | PASS |
| `block_sparse_25` | 1.000 | `sparse_csr` | `sparse_csr` | 3,510.95 | 3,670.68 | 4,194,304 | 770.0 | PASS |
| `block_sparse_25` | 1.000 | **`auto_struct`** | **`bsr8_avx512`** | **501.02** | 2,537.74 | **4,194,304** | **516.2** | PASS |
| `semi_block_06` | 0.500 | `sparse_csr` | `sparse_csr` | 430.96 | 2,464.33 | 1,048,576 | 194.0 | PASS |
| `semi_block_06` | 0.500 | **`bsr8_avx512`** | **`bsr8_avx512`** | **254.88** | 2,299.08 | 2,097,152 | 258.2 | PASS |
| `unstructured_02` | 0.027 | `sparse_csr` | `sparse_csr` | 185.74 | 193.50 | 327,680 | 62.0 | PASS |
| `unstructured_02` | 0.027 | `bsr8_avx512` | `bsr8_avx512` | 3,670.12 | 3,968.56 | 12,136,448 | 1,493.3 | PASS |
| `unstructured_02` | 0.027 | **`auto_struct`** | **`sparse_csr`** | **186.73** | 2,222.41 | **327,680** | **62.0** | PASS |

- **H1 Verdict — PASS**: `bsr8_avx512` achieves **`44.89×`** vs `dense_gemv` / **`2.85×`** vs `sparse_csr` on `block_sparse_06` (`-33.4%` mem vs CSR), **`18.42×` / `3.11×`** on `block_sparse_12`, **`11.83×` / `7.01×`** on `block_sparse_25`, and **`1.69×`** vs `sparse_csr` on `semi_block_06` even with 50% zero padding (`2×` more MACs).
- **H2 Verdict — PASS**: On `unstructured_02` (`fill_ratio = 0.027`), `bsr8_avx512` suffers **`37.0×` MAC bloat** and **`19.76×` slowdown** vs `sparse_csr`, while `auto_struct` detects `fill_ratio < 0.35` and routes directly to `sparse_csr` (`186.73 µs`).

### C — Honest Counter-Hypotheses & Limits
- BSR-8×8 requires $N \bmod 8 = 0$ (non-multiples require zero-padding to the next multiple of 8).
- Cloud vCPU preemption occasionally elevates single-iteration P99 spikes (`~2.2 ms`), while P50 median-of-7 remains consistent across all 5 workloads.

### U — Checksums & Reproducibility
- Unit tests (`test_v61.py`..`test_v72.py`): **28 / 28 PASS** (`21.669s`).
- Artifact SHA-256 (12-hex prefix):
  - `experiments/v72/bsr-v72.csv`: `6bb90b2bb62f`
  - `experiments/v72/gno_v72_bsr8_kernel.cu`: `ef2b7e651830`
  - `experiments/v72/gno_v72_bsr8_kernel.wgsl`: `74518302ee15`
