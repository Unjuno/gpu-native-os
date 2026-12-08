# GPU-Native OS v8.2 (`GNO-SUBBLOCK-IR`)

## Overview
`v8.2` (`GNO-SUBBLOCK-IR`) builds on `v8.1` (`GNO-MATPOW-IR`, PR #124) by introducing two exact algebraic optimizations over $(\mathbb{Z}/2^{64}\mathbb{Z})^{64\times 64}$:

1. **O(K) Pre-Fusion Register-Touch Bitmask Gate (`scan_active_subspace`)**: Computes the exact active register subset $S \subset \{0,\dots,62\}$ ($d = |S|$) in a single $O(K)$ bitwise pass before running matrix fusion, skipping high-fill-in short segments (`seg_len < 4 * d`) before paying the `mat64_fuse_linear` compile-probe cost.
2. **Active-Subspace Compressed Fusion & Exponentiation (`submat_fuse_linear` / `submat_pow_u64` / `apply_submat_inplace`)**: Exploits the exact permutation conjugacy $P M P^T = \operatorname{diag}(M_S, I_{63-d})$ to fuse and square a compact $(d+1)\times(d+1)$ matrix instead of $64\times 64$, and applies $M_S$ strictly in-place via an L1-tiled AVX-512DQ microkernel with zero memory reads/writes on untouched registers.

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1**: Gating linear segments with `seg_len < 4 * d` via an $O(K)$ register-touch bitmask scan eliminates the `v8.1` compile-probe regression on `mixed_fillin_L128` (`0.69x -> >= 0.95x` vs `direct`) without regressing `mixed_short_L16`.
  - **H2**: Subspace-compressed binary matrix exponentiation ($O((d+1)^3 \log T)$) and in-place L1-tiled apply outperform `v8.1` full-64 `matpow` by `>= 2x` across `d in {8, 16, 32, 39}` and lower the `d=8` break-even to `T* <= 4`, with `0` bit-exact mismatches against an independent pure-Python 12-opcode `mod 2^64` scalar oracle.
  - **H3**: Subspace-compressed in-place fusion accelerates narrow-subspace mixed IR (`mixed_hot8_L512`, `mixed_hot16_L1024`) by `>= 1.5x` over `v8.1`.
- **T (Test Environment & Verification)**:
  - Host: Linux x86_64 (`6.12.105+`), 2 vCPUs (`Intel(R) Xeon(R) 6985P-C`, AVX-512F/VL/DQ), `gcc 12.2.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Werror`), Python `3.11.2`, **`physical_gpu_ready = false`**.
  - Sanitizer verification: `-Wall -Wextra -Werror -fsanitize=address,undefined` PASS on both portable scalar and `-march=native` AVX-512DQ builds (`V82_FINAL_ASAN_OK`).
  - Unit & oracle verification: `python3 -m unittest tests/test_v80.py tests/test_v81.py tests/test_v82.py -v` **9/9 PASS**, `0` mismatches against the independent pure-Python 12-opcode `mod 2^64` scalar oracle across contiguous and non-contiguous scattered subspaces (`d = 0, 1, 8, 16, 32, 63`), `T = 1..64`, mixed IR, and `10%` transactional rollbacks.
  - Benchmark design: paired AB/BA ordering (`reps = 15`, `batch_size = 1024`, `10%` TX abort), `compile_us` included in `total_us`.
- **D (Measured CPU-Emulated Data, `physical_gpu_ready = false`)**:

### Mixed Linear/Non-Linear IR (`mixed-ir-v82.csv`)

| Workload | `n_instr` | `hot_regs` | `direct` P50 (us) | `v81_auto` P50 (us) | `v82_auto` P50 (us) | `v82` compile (us) | `v82` vs `direct` | `v82` vs `v81` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mixed_short_L16` | 160 | 16 | 21.23 | 21.68 | 21.97 | 0.00 | 0.97x | 0.99x |
| `mixed_fillin_L128` | 528 | 63 | 77.37 | 111.63 | 80.32 | 3.05 | **0.96x** | **1.39x** |
| `mixed_hot8_L512` | 2,064 | 8 | 199.02 | 164.91 | 69.94 | 32.91 | **2.85x** | **2.36x** |
| `mixed_hot16_L1024` | 4,112 | 16 | 555.61 | 299.62 | 170.97 | 69.42 | **3.25x** | **1.75x** |
| `mixed_dense_L4096` | 8,200 | 63 | 1,248.97 | 818.34 | 846.17 | 163.70 | 1.48x | 0.97x |

### Subspace-Compressed Binary Matrix Exponentiation (`subblock-matpow-v82.csv`, `K = 32`, `B = 1,024`)

| Active `d` | `T` | `direct` P50 (us) | `full64` P50 (us) | `auto` mode | `auto` P50 (us) | `auto` compile (us) | vs `direct` | vs `full64` | `G eff-ops/s` |
| ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 8 | 4 | 15.6 | 52.3 | `subblock` | 8.86 | 1.74 | **1.76x** | **5.91x** | 14.79 |
| 8 | 64 | 234.0 | 81.6 | `subblock` | 11.17 | 4.06 | **20.96x** | **7.31x** | 187.77 |
| 8 | 1,024 | 3,887.6 | 92.2 | `subblock` | 11.97 | 4.92 | **324.91x** | **7.70x** | **2,804.38** |
| 16 | 16 | 93.2 | 82.1 | `subblock` | 31.42 | 7.30 | **2.97x** | **2.61x** | 16.69 |
| 16 | 64 | 375.0 | 94.9 | `subblock` | 33.74 | 9.63 | **11.11x** | **2.81x** | 62.16 |
| 16 | 1,024 | 5,688.5 | 121.3 | `subblock` | 38.41 | 14.45 | **148.09x** | **3.16x** | **873.52** |
| 32 | 64 | 393.7 | 82.0 | `subblock` | 39.47 | 14.18 | **9.97x** | **2.08x** | 53.14 |
| 32 | 1,024 | 6,024.9 | 106.8 | `subblock` | 46.94 | 21.47 | **128.34x** | **2.27x** | **714.78** |
| 39 | 64 | 356.6 | 75.9 | `subblock` | 32.58 | 16.30 | **10.95x** | **2.33x** | 64.37 |
| 39 | 1,024 | 5,291.9 | 91.0 | `subblock` | 37.99 | 21.52 | **139.29x** | **2.39x** | **883.22** |

- **C (Conclusions & Counter-Observations)**:
  - **H1 PASS**: `mixed_fillin_L128` compile overhead dropped `30.79 us -> 3.05 us`, improving total P50 from `111.63 us` (`0.69x`) to `80.32 us` (`0.96x` vs `direct`, `1.39x` vs `v8.1`).
  - **H2 PASS**: `subblock` beat `full64` across all tested subspaces (`7.70x` at `d=8`, `3.16x` at `d=16`, `2.27x` at `d=32`, `2.39x` at `d=39` for `T=1,024`), reaching `324.91x` (`2,804.38 G eff-ops/s`) vs `direct` at `d=8, T=1,024` and lowering break-even to `T* = 4` (`d=8`).
  - **H3 PASS**: `mixed_hot8_L512` reached `2.85x` vs `direct` (`2.36x` vs `v8.1`) and `mixed_hot16_L1024` reached `3.25x` vs `direct` (`1.75x` vs `v8.1`).
  - **Honest Trade-Off**: On `mixed_dense_L4096` (`d=63`, full dimension), dynamic `ds` stride in `submat_fuse_linear` added ~`39 us` compile overhead vs `v8.1` (`846.17 us` vs `818.34 us`, `0.97x`), and at `d=32/39, T=16`, `auto` conservatively stayed on `direct` (`1.00x`) even though `subblock` was already `2.6x` faster. Specializing the `ds == 64` compile fast path and refining the `d >= 32` cost-model factor are clear `v8.3` leads.
- **U (Uncertainty & Limitations)**:
  - All timings are CPU-emulated (`physical_gpu_ready = false`) on a shared 2-vCPU cloud VM (note occasional P95 tail spikes from host preemption).
  - CUDA kernel specification (`experiments/v82/gno_v82_subblock_megakernel.cu`, 25 lines, SHA-256 `9df17dcbf97b`) is emitted for physical SM80+/SM90+ hardware verification and has not been compiled or timed on a physical GPU.
