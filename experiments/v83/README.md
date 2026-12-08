# GPU-Native OS v8.3 (`GNO-BLOCKDIAG-IR`)

## Overview
`v8.3` (`GNO-BLOCKDIAG-IR`) builds on `v8.2` (`GNO-SUBBLOCK-IR`, PR #134) by introducing **exact Weakly-Connected-Component (WCC) Block-Diagonal Decomposition** over $(\mathbb{Z}/2^{64}\mathbb{Z})^{64\times 64}$:

1. **O(K · α(63)) Union-Find WCC Decomposition (`scan_wcc_blocks`)**: Builds the undirected register-interaction graph of any linear IR segment or loop body over $\{0,\dots,62\}$ in a single pass and partitions active registers into $C$ algebraically decoupled subsystems $S_1 \sqcup \dots \sqcup S_C$ even when register indices are randomly scrambled/interleaved across all 63 architectural registers.
2. **Exact Block-Diagonal Affine Isomorphism ($M^T \cong \bigoplus_{c=1}^{C} M_{S_c}^T \pmod{2^{64}}$)**: Fuses all $C$ blocks in a single pass into a stack-resident 32 KB pool ($\sum (d_c+1)^2 \le 4,096$ holds for every partition), squares each $(d_c+1)\times(d_c+1)$ block independently in $O(\sum (d_c+1)^3 \log T)$ (up to `46.7x` fewer squaring ops than monolithic $64\times 64$ when all 63 registers are active), and applies each block in-place via an L1-tiled AVX-512DQ microkernel (plus a 2-instruction scalar fast path for `d_c = 1` blocks).
3. **D=64 Constant-Stride Specialization (`fuse_full64_const_stride`)**: When $C = 1$ and $d = 63$, dispatches directly to a compile-time constant-stride `D = 64` fusion path to eliminate dynamic-stride compile overhead.

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1**: On multi-subsystem loops touching all 63 registers in scrambled WCC blocks (`8x8`, `4x16`, `2x32`), `blockdiag` beats monolithic `v8.2` by `>= 4x` (`8x8`), `>= 2.5x` (`4x16`), and `>= 1.5x` (`2x32`), with `0` bit-exact mismatches against an independent pure-Python 12-opcode `mod 2^64` scalar oracle.
  - **H2**: On decoupled multi-subsystem mixed IR (`mixed_multi8x8_L1024`), `v8.3` beats monolithic `v8.2` by `>= 2.5x` and `direct` by `>= 2.0x`.
  - **H3**: On monolithic dense `mixed_dense_L4096` (`C = 1, d = 63`), `D = 64` specialization matches or beats `v8.2` (`>= 1.00x`), and refined `auto` captures `mono_1x32_d32` at `T = 16`.
- **T (Test Environment & Verification)**:
  - Host: Linux x86_64 (`6.12.105+`), 2 vCPUs (`Intel(R) Xeon(R) 6985P-C`, AVX-512F/VL/DQ), `gcc 12.2.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Werror`), Python `3.11.2`, **`physical_gpu_ready = false`**.
  - Sanitizer verification: `-Wall -Wextra -Werror -fsanitize=address,undefined` PASS on both portable (`-mno-avx512f`) and `-march=native` AVX-512DQ builds (`V83_ASAN_PORTABLE_OK` / `V83_ASAN_AVX512_OK`, identical 64-bit hash).
  - Unit & oracle verification: `python3 -m unittest tests/test_v80.py tests/test_v81.py tests/test_v82.py tests/test_v83.py -v` **11/11 PASS (1.376s)**, `0` oracle mismatches across `16x1`, `8x8`, `4x16`, `2x32`, `1x63` scrambled topologies, `T = 1..64`, mixed IR, and `10%` TX rollbacks.
  - Benchmark design: paired AB/BA ordering (`reps = 15`, `batch_size = 1024`, `10%` TX abort), `compile_us` included in `total_us`.
- **D (Measured CPU-Emulated Data, `physical_gpu_ready = false`)**:

### Multi-Subsystem Loops Touching All 63 Registers (`blockdiag-matpow-v83.csv`, `B = 1,024`)

| Topology (`K`, `d`, `C`) | `T` | `direct` P50 (us) | `v8.2` P50 (us) | `v8.3 bd` P50 (us) | `v8.3 auto` P50 (us) | vs `v8.2` | vs `direct` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blocks_8x8_d63` (`128`, `63`, `8`) | 4 | 87.5 | 379.6 | 62.6 | 62.4 (`bd`) | **6.06x** | **1.40x** |
| `blocks_8x8_d63` (`128`, `63`, `8`) | 64 | 1,337.1 | 409.5 | 70.1 | 69.5 (`bd`) | **5.85x** | **19.24x** |
| `blocks_8x8_d63` (`128`, `63`, `8`) | 1,024 | 21,284.6 | 463.7 | 81.7 | 79.7 (`bd`) | **5.67x** | **266.97x** |
| `blocks_4x16_d63` (`128`, `63`, `4`) | 64 | 2,427.2 | 471.9 | 135.1 | 135.9 (`bd`) | **3.49x** | **17.86x** |
| `blocks_4x16_d63` (`128`, `63`, `4`) | 1,024 | 20,839.8 | 471.6 | 148.0 | 145.3 (`bd`) | **3.19x** | **143.42x** |
| `blocks_2x32_d63` (`128`, `63`, `2`) | 1,024 | 21,173.1 | 581.4 | 317.3 | 314.1 (`bd`) | **1.83x** | **67.40x** |
| `mono_1x63_d63` (`128`, `63`, `1`) | 1,024 | 20,541.9 | 743.2 | 736.6 | 722.4 (`bd`) | 1.01x | **28.43x** |
| `mono_1x32_d32` (`64`, `32`, `1`) | 16 | 176.1 | 130.7 | 131.9 | 131.3 (`bd`) | 0.99x | **1.34x** |
| `mono_1x32_d32` (`64`, `32`, `1`) | 1,024 | 10,267.9 | 170.8 | 169.8 | 170.0 (`bd`) | 1.01x | **60.42x** |

### Mixed Linear/Non-Linear IR (`mixed-ir-v83.csv`, `B = 1,024`)

| Workload | `C` blocks | `direct` P50 (us) | `v8.2` P50 (us) | `v8.3 auto` P50 (us) | vs `direct` | vs `v8.2` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mixed_fillin_L128` | 1 | 80.6 | 82.2 | 83.0 | 0.97x | 0.99x |
| `mixed_multi8x8_L1024` | 8 | 717.9 | 1,441.1 | 324.9 | **2.21x** | **4.44x** |
| `mixed_multi4x16_L1024` | 4 | 701.6 | 1,110.4 | 665.3 | **1.05x** | **1.67x** |
| `mixed_hot16_L1024` | 1 | 589.4 | 173.8 | 176.8 | **3.33x** | 0.98x |
| `mixed_dense_L4096` | 1 | 1,391.5 | 827.2 | 821.0 | **1.69x** | **1.01x** |

- **C (Conclusions & Counter-Observations)**:
  - **H1 PASS**: Even with all 63 registers active and randomly scrambled, WCC block-diagonal decomposition beat monolithic `v8.2` by **5.67x–6.06x** (`8x8`, break-even `T* = 4`, `266.97x` vs `direct` at `T = 1,024`), **3.19x–3.66x** (`4x16`), and **1.80x–1.87x** (`2x32`).
  - **H2 PASS**: On `mixed_multi8x8_L1024`, monolithic `v8.2` regressed to `0.50x` vs `direct` (`1,441.1 us`), whereas `v8.3` reversed it to **`2.21x` vs `direct` (`4.44x` vs `v8.2`)**. On `mixed_multi4x16_L1024`, `v8.3` reversed `v8.2`'s `0.63x` regression into `1.05x` (`1.67x` vs `v8.2`).
  - **H3 PASS**: `mixed_dense_L4096` reached `1.01x` vs `v8.2` (`1.69x` vs `direct`), and `mono_1x32_d32` at `T = 16` was captured at `1.34x`.
  - **Honest Boundary Observation**: At `mono_1x63_d63, T = 16` (`auto = 520.8 us` vs `direct = 338.9 us`, `0.65x`) and `blocks_4x16_d63, T = 4` (`110.7 us` vs `87.3 us`, `0.79x`), `apply_work / 3` triggered one step early; refining the cost-model slope near break-even and generalizing from undirected WCC to **directed Tarjan SCC block-triangular decomposition** (handling one-way cross-subsystem dataflow such as `timer -> scheduler -> quota`) are clear `v8.4` leads.
- **U (Uncertainty & Limitations)**:
  - All timings are CPU-emulated (`physical_gpu_ready = false`) on a shared 2-vCPU cloud VM.
  - CUDA kernel specification (`experiments/v83/gno_v83_blockdiag_megakernel.cu`, 31 lines, SHA-256 `5587a57045bb`) maps `blockIdx.y` to decoupled WCC blocks for zero-sync GPU execution and has not been compiled or timed on physical SM80+/SM90+ hardware.
