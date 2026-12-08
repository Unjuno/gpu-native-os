# GPU-Native OS v8.1 (`GNO-MATPOW-IR`)

Mixed linear/non-linear basic-block IR segmentation compiler (extending the exact $\mathbb{Z}/2^{64}\mathbb{Z}$ ISA to 12 opcodes with `XOR, SHR, ANDI, CMOV_NZ`) + $O(\log T)$ **exact binary matrix exponentiation** ($M^T \pmod{2^{64}}$) for iterated OS state loops, with transactional rollback and SM80+/SM90+ CUDA specification (`gno_v81_matpow_megakernel.cu`).

Stacked on `v8.0` (`GNO-TENSOR-ISA`, PR #119). Compiles in `< 0.5s`; unit tests complete in `0.035s`.

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1 (Exact Ring & Mixed-IR Equivalence)**: Both $O(\log T)$ binary matrix exponentiation ($M^T \pmod{2^{64}}$) and automatic linear/non-linear IR segmentation (`XOR, SHR, ANDI, CMOV_NZ` barriers) match the independent 12-opcode pure-Python exact `mod 2^64` scalar oracle with **0 bit-exact mismatches** across all 64-bit lanes and transactional rollbacks.
  - **H2 ($O(\log T)$ Matrix-Power Loop Compression Break-Even & Scaling)**: On a $K = 32$-op OS kernel loop across $B = 1,024$ contexts, `matpow` exhibits a clean break-even $T^*$ below which direct execution wins and above which `matpow` scales super-linearly (`> 8×` at $T = 256$, `> 25×` at $T = 1,024$), with `auto` switching cleanly at $T^*$.
  - **H3 (Mixed Linear/Non-Linear IR Segmentation)**: On mixed programs containing periodic non-linear barriers (`XOR/SHR/ANDI/CMOV_NZ`), automatic IR segmentation accelerates long linear segments (`L = 1024`, `L = 4096`) while falling back to direct execution on short segments (`L = 16`).

- **T (Test Environment & Method)**:
  - Host: Linux x86_64 (`6.12.105+`), 2 vCPUs (`Intel Xeon Platinum 8481C`, Sapphire Rapids, AVX-512F/DQ), `gcc 12.2.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Werror`), Python `3.11.2`, **`physical_gpu_ready = false`**.
  - Sanitizer check: `-fsanitize=address,undefined` (`V81_ASAN_OK`).
  - Benchmarks (`matpow-v81.csv`, `mixed-ir-v81.csv`): `B = 1,024`, `10%` transactional abort rate (`tx_abort_every = 10`), `15` AB/BA-interleaved reps (`compile_us` included in `total_us`).

- **D (Decision Criteria & Measured Results)**:

### H2: $O(\log T)$ Binary Matrix Exponentiation Scaling (`matpow-v81.csv`, `K = 32`, `B = 1,024`, `15` reps)

| Loop Iters `T` | `direct` P50 | `matpow` P50 (Speedup) | `auto` Selected & P50 | `auto` Speedup | Effective Throughput (`G ops/s`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `153.2 us` | `202.7 us` (`0.76×`) | `direct`: `145.1 us` | `1.06×` | `0.23` |
| `4` | `156.5 us` | `192.1 us` (`0.81×`) | `direct`: `170.8 us` | `0.92×` | `0.77` |
| `16` | `261.1 us` | `233.1 us` (`1.12×`) | `direct`: `227.9 us` | `1.15×` | `2.30` |
| `64` | `605.6 us` | `233.5 us` (`2.59×`) | `matpow`: **`199.7 us`** | **3.03×** | `10.50` |
| `256` | `1,446.6 us` | `178.1 us` (`8.12×`) | `matpow`: **`179.1 us`** | **8.08×** | `46.85` |
| `1,024` | `5,345.8 us` | `193.7 us` (`27.60×`) | `matpow`: **`188.9 us`** | **28.30×** | **`177.61`** |

### H3: Mixed Linear/Non-Linear IR Segmentation (`mixed-ir-v81.csv`, `B = 1,024`, `15` reps)

| Workload (`n_instr`) | Segments (`fused`) | `direct` P50 | `auto` P50 / P95 | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| `mixed_short_L16` (`160`) | `16` (`0`) | `21.4 us` | `21.6 / 26.6 us` | `0.99×` (0 overhead) |
| `mixed_fillin_L128` (`528`) | `8` (`0`) | `77.9 us` | `102.6 / 116.9 us` | `0.76×` (compile-probe overhead) |
| `mixed_hot16_L1024` (`4,112`) | `8` (`4`) | `580.2 us` | **`404.3 / 469.1 us`** | **1.44×** |
| `mixed_dense_L4096` (`8,200`) | `4` (`2`) | `1,248.8 us` | **`1,002.5 / 1,312.3 us`** | **1.25×** |

- **Verification**:
  - Pure-Python 12-opcode exact `mod 2^64` oracle: **0 mismatches** across all loop depths (`T = 1..64`), mixed programs, and transactional rollbacks.
  - Unit tests (`tests/test_v80.py` + `tests/test_v81.py`): **6/6 PASS in 0.035s**.
  - CUDA spec: `gno_v81_matpow_megakernel.cu` (`22` lines, SHA-256 `b28a9337b205`, `physical_gpu_ready = false`).

- **C (Competing Explanations & v8.2 Lead)**:
  - **Why `mixed_fillin_L128` regressed (`0.76×`)**: Segments of length `128 >= 64` ran `mat64_fuse_linear` (`~6 us × 4 = 24 us`) before discovering `seg_len <= active_nnz + 16` and falling back to `direct`. A static **pre-fusion register-touch bitmask estimator** (zero matrix allocation if `seg_len < 256` and `popcount(dst_mask) > 16`) eliminates this probe cost (`v8.2` candidate).

- **U (Measurement Uncertainty & Limitations)**:
  - `matpow` applies to pure affine/linear loop bodies without data-dependent branches inside the loop; loops containing non-linear ops require segment-level unrolling or speculative predication.
  - Measured on CPU AVX-512DQ (`physical_gpu_ready = false`); physical GPU profiling remains future work.
