# v8.1 `GNO-HYBRID-TENSOR-ISA`: Hybrid Affine/Non-Linear Segment Compiler, $O(\log T)$ Matrix Exponentiation, and Delta Transactional Rollback

> **Hardware & Measurement Notice (`physical_gpu_ready = false`)**: All timed benchmarks and oracle checks in this directory were executed on a CPU-only Linux sandbox (`Intel(R) Xeon(R) 6985P-C`, 2 vCPUs, AVX-512F/DQ/BW/VL, no `nvcc` / no physical GPU). The emitted SM80+/SM90+ CUDA megakernel (`gno_v81_hybrid_tensor_isa_megakernel.cu`) is a reference artifact and has **not** been compiled or timed on physical GPU hardware.

## Architectural Overview

Building on `v8.0 GNO-TENSOR-ISA` ([PR #119](https://github.com/Unjuno/gpu-native-os/pull/119)), `v8.1 GNO-HYBRID-TENSOR-ISA` extends the exact $\mathbb{Z}/2^{64}\mathbb{Z}$ homogeneous register-state virtual machine (`63` general-purpose 64-bit registers + `1` constant affine lane `r[63] = 1`) from pure-affine basic blocks to general-purpose hybrid OS programs and iterated affine loops:

1. **16-Opcode Hybrid Exact 64-Bit ISA**:
   - **Affine Ring Opcodes (`0..7`, algebraically fusible)**: `MOV`, `ADD`, `SUB`, `ADDI`, `MULI`, `MAC`, `SWAP`, `LOADI`.
   - **Non-Linear Bitwise & Predicated Barrier Opcodes (`8..15`)**: `XOR`, `XORI`, `AND`, `ANDI`, `OR`, `SHLI`, `SHRI`, `CMOV_LT` (unsigned branchless conditional move).
2. **Maximal Segment Compiler + First-Principles Pre-Fusion Gate**:
   - Partitions any instruction stream into maximal contiguous affine vs. non-linear segments.
   - Before paying $O(D^2)$ matrix fusion cost in `AUTO` mode, scans each affine segment's dirty-register mask $d = \text{popcount}(\text{dirty\_mask})$ in $O(K)$ and skips fusion when a non-loop segment cannot amortize fill-in ($K < 64$ or $K < d^2/2 \land K < 1536$).
3. **$O(\log T)$ Binary Matrix Exponentiation ($M^T \bmod 2^{64}$)**:
   - For pure-affine iterated loops of $T$ iterations, computes $M^T \bmod 2^{64}$ via sparse-aware AVX-512DQ 64×64 modular squaring and multiplication in $\lceil \log_2 T \rceil$ matrix multiplies, collapsing $T$ full-batch passes into `1` pass when gated by the cost model (`pow_mode = AUTO`, `pow_min_iters = 4`).
4. **Vectorized AVX-512DQ Kernel Upgrades**:
   - Vectorized block fuser (`gno_v81_fuse_block_vec`), 8×16 register-blocked Dense GEMM (`exec_dense_v81`), and 16-wide Sparse-CSR SIMD (`exec_sparse_csr_v81`), with clean AVX2 and pure-scalar fallbacks.
5. **Dirty-Register-Mask Delta Transactional Rollback**:
   - Snapshots and restores only registers set in `prog_dirty_mask` instead of copying all 64 register rows on every speculative batch.

---

## H — Falsifiable Hypotheses

- **H1 (Exact Equivalence)**: All 5 execution modes (`scalar`, `sparse_csr`, `dense_simd`, `auto`, `v80_compat`), all 16 opcodes (`0..15`), $O(\log T)$ matrix exponentiation $M^T \bmod 2^{64}$, hybrid segmentation, and dirty-register-mask delta rollback produce **0 bit-level mismatches** against an independent Pure-Python exact $\bmod 2^{64}$ scalar ISA oracle across Native AVX-512, AVX2, and pure-Scalar builds.
- **H2 (v8.0-Comparable Pure Affine)**: `v8.1 auto` outperforms the in-binary `v80_compat` baseline (scalar fuser + 4×8 Dense / 8-wide CSR + full 64-row snapshot) on `fillin_k384`, `hot16_k1024`, `dense_k4096`, and `dense_k8192` at `B = 1024`.
- **H3 ($O(\log T)$ Loop Collapse)**: Cost-model-gated binary matrix exponentiation $M^T \bmod 2^{64}$ achieves $\ge 3\times$–$50\times$ speedups on iterated affine loops (`T = 16, 64, 256`) while avoiding $M^T$ overhead on short loops (`loop_sparse_t2`, `T = 2`).
- **H4 (Hybrid Programs & Train/Test Policy Generalization)**: Segment-wise fusion accelerates sparse-active mixed programs (`mixed_hot16_k2048`) while the pre-fusion gate eliminates compile-time regression on branchy/fill-in mixed programs (`mixed_branchy_k512`, `mixed_crypto_k4096`); policy parameters tuned on a training suite generalize to a strictly disjoint held-out test suite.

---

## T — Testbed, Verification & Stopping Protocol

- **CPU**: `Intel(R) Xeon(R) 6985P-C` (2 vCPUs, AVX-512F/DQ/BW/VL), GCC C11 `-O3 -Wall -Wextra -Werror`.
- **4-Tier Build & Sanitizer Verification**:
  - Native AVX-512 (`-march=native`), AVX2 (`-mavx2 -mno-avx512f`), Pure Scalar (`-mno-avx -mno-avx2 -mno-avx512f`), and ASan+UBSan (`-fsanitize=address,undefined`).
  - Unit suite: `python3 -m unittest tests/test_v81.py -v` (6 tests, `0` oracle mismatches, `ASAN_UBSAN_ALL_CLEAN`).
- **Benchmark Protocol**:
  - `B = 1024` parallel OS task contexts, `tx_abort_every = 10` (10% transactional abort rate), `reps = 15` paired interleaved repetitions per workload across all 5 modes (cyclic mode permutation per rep to control thermal/vCPU drift).
  - Exact two-sided binomial sign test on paired per-rep `auto` vs `v80_compat` latencies (`alpha = 0.05`).
  - Policy search: `reps = 7` per workload on 5 training workloads (`tr_*`, seed `77`) evaluated on 5 strictly disjoint held-out test workloads (`te_*`, seed `99`, distinct `K`, `T`, and `active_regs`).

---

## D — Measured Results & Hypothesis Verdicts

### 1. Paired Interleaved A/B Crossover Results (`B = 1024`, `reps = 15`, `tx_abort_every = 10`)

Raw data: [`crossover-v81.csv`](crossover-v81.csv). All 12 workloads verified `0` digest mismatches across all 5 modes.

| Workload | Category | `auto` Tier (`M^T`) | `scalar` (us) | `v80_compat` (us) | `v8.1 auto` (us) | vs `scalar` | vs `v80_compat` | Paired Wins (`p`) | Effective Gops/s |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `fillin_k384` | pure_affine | `scalar` (0) | 101.72 | 128.90 | 110.66 | 0.92× | **1.17×** | 12/15 (`0.0352`) | 3.55 |
| `hot16_k1024` | pure_affine | `sparse_csr` (0) | 155.30 | 151.44 | **90.89** | **1.71×** | **1.67×** | 14/15 (`0.0010`) | 11.54 |
| `dense_k4096` | pure_affine | `dense_simd` (0) | 769.78 | 482.87 | 453.93 | **1.70×** | 1.06× | 10/15 (`0.3018`) | 9.24 |
| `dense_k8192` | pure_affine | `dense_simd` (0) | 3485.08 | 671.03 | **486.77** | **7.16×** | **1.38×** | 12/15 (`0.0352`) | 17.23 |
| `loop_sparse_t2` | affine_loop | `scalar` (0) | 29.93 | 83.30 | **30.62** | 0.98× | **2.72×** | 15/15 (`0.00006`) | 4.28 |
| `loop_hot16_t16` | affine_loop | `sparse_csr` (1, 4 muls) | 326.96 | 389.55 | **116.35** | **2.81×** | **3.35×** | 15/15 (`0.00006`) | 18.02 |
| `loop_hot16_t64` | affine_loop | `sparse_csr` (1, 6 muls) | 1248.44 | 1379.01 | **144.63** | **8.63×** | **9.54×** | 15/15 (`0.00006`) | 58.00 |
| `loop_hot16_t256` | affine_loop | `sparse_csr` (1, 8 muls) | 10513.63 | 12616.96 | **141.01** | **74.56×** | **89.48×** | 15/15 (`0.00006`) | 237.97 |
| `loop_dense_t64` | affine_loop | `dense_simd` (1, 6 muls) | 6794.57 | 6847.12 | **618.94** | **10.98×** | **11.06×** | 15/15 (`0.00006`) | 27.11 |
| `mixed_branchy_k512` | mixed_hybrid | `scalar` (0) | 132.89 | 388.22 | **139.67** | 0.95× | **2.78×** | 14/15 (`0.0010`) | 3.75 |
| `mixed_hot16_k2048` | mixed_hybrid | `sparse_csr` (0) | 354.12 | 367.60 | **260.77** | **1.36×** | **1.41×** | 12/15 (`0.0352`) | 8.04 |
| `mixed_crypto_k4096` | mixed_hybrid | `scalar` (0) | 921.38 | 2138.46 | **752.58** | **1.22×** | **2.84×** | 13/15 (`0.0074`) | 5.57 |

### 2. Train vs. Held-Out Test Policy Search & Ablation (`B = 1024`, `reps = 7`)

Raw data: [`evolution-v81.csv`](evolution-v81.csv).

| Policy Candidate | `dens_‰` | `bias` | `pow_mode` | `pow_min_T` | `delta_rb` | Train Geomean (us) | Train vs `v80` | Held-Out Test Geomean (us) | Test vs `v80` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v80_baseline` | 350 | 16 | 0 | 4 | 0 | 361.47 | 1.00× | 527.07 | 1.00× |
| `v81_default` | 350 | 16 | 2 | 4 | 1 | 210.08 | **1.72×** | 229.74 | **2.29×** |
| `v81_pow_eager` | 350 | 16 | 2 | 2 | 1 | 209.75 | **1.72×** | 224.61 | **2.35×** |
| `v81_high_bias` | 350 | 128 | 2 | 4 | 1 | 227.72 | 1.59× | 221.03 | **2.38×** |
| `v81_dense_eager` | 200 | 16 | 2 | 4 | 1 | 209.03 | 1.73× | 288.46 | 1.83× (overfit) |
| `v81_no_delta` | 350 | 16 | 2 | 4 | 0 | 232.21 | 1.56× | 244.67 | 2.15× |
| `v81_pow_off` | 350 | 16 | 0 | 4 | 1 | 258.80 | 1.40× | 464.92 | 1.13× |

### 3. Hypothesis Verdicts

- **H1**: **PASS** — `0` bit-level mismatches vs. independent Pure-Python exact $\bmod 2^{64}$ oracle across all 16 opcodes, 5 modes, $M^T$ exponents (`T = 1..64`), mixed programs, delta rollback, and 3 ISA build tiers (AVX-512, AVX2, Scalar), plus `ASAN_UBSAN_ALL_CLEAN`.
- **H2**: **PARTIAL PASS** — Significant wins vs. `v80_compat` on `hot16_k1024` (`1.67×`, `p = 0.0010`), `dense_k8192` (`1.38×`, `p = 0.0352`), and `fillin_k384` (`1.17×`, `p = 0.0352`); **UNCERTAIN** on `dense_k4096` (`1.06×`, `10/15`, `p = 0.3018`), where all 63 registers are dirty (minimizing delta-rollback savings) and L2 bandwidth narrows the `8×16` vs `4×8` GEMM margin.
- **H3**: **PASS** — $M^T$ binary exponentiation delivers `3.35×` (`T=16`), `9.54×` (`T=64`), `11.06×` (`dense T=64`), and `89.48×` (`T=256`, `237.97 G eff-ops/s`) vs. `v80_compat` (`15/15`, `p = 0.00006`), while cleanly gating off on `loop_sparse_t2` (`2.72×` vs. `v80_compat`, `0.98×` of scalar).
- **H4**: **PASS** — Pre-fusion algebraic gating reduced `mixed_branchy_k512` compile latency from `216.70 us` (`v80_compat`) to `4.93 us` (`44×` reduction, `2.78×` end-to-end win), while `mixed_hot16_k2048` achieved `1.41×` vs. `v80_compat` (`1.36×` vs. `scalar`). Default `v8.1` policy generalized cleanly from `1.72×` train to `2.29×` held-out test geomean vs. `v80_baseline`.

---

## C — Competing Hypotheses & Negative Findings

1. **Pre-Fusion Overhead Before Gating**: An earlier prototype without the $O(K)$ dirty-register pre-fusion gate eagerly fused all 32 short affine segments (`len = 14`) in `mixed_branchy_k512`, spending `208.98 us` compiling and regressing to `0.38×` vs. scalar. Adding the pre-fusion gate resolved this regression completely (`4.93 us` compile, `0.95×` vs. scalar, `2.78×` vs. `v80_compat`).
2. **Policy Overfitting (`v81_dense_eager`)**: Lowering `density_thresh_permille` from `350` to `200` slightly improved train geomean (`209.03 us` vs `210.08 us`) but **regressed** held-out test geomean (`288.46 us`, `1.83×` vs `229.74 us`, `2.29×`), demonstrating that overly eager Dense-GEMM selection hurts sparse-to-moderate test workloads.
3. **Dense-4096 Bandwidth Ceiling**: On `dense_k4096` (`dirty_regs = 63`), `v8.1 auto` was only `1.06×` over `v80_compat` (`p = 0.3018`, non-significant) because full-matrix 64×64 dense execution and 63-register snapshotting saturate 2-vCPU L2/memory bandwidth.
4. **Shared-Host vCPU Variance**: On `dense_k8192` and `mixed_crypto_k4096`, scalar execution exhibited occasional vCPU scheduling jitter (e.g., `dense_k8192` scalar `3485 us` in the final run vs `1415 us` in an earlier run), inflating the `vs_scalar` ratio on `dense_k8192` (`7.16×` vs `2.90×` baseline). The `auto` absolute latency (`486.77 us` vs `488.80 us`) remained stable within `< 0.5%`.

---

## U — Open Uncertainties

1. **Physical GPU Behavior (`physical_gpu_ready = false`)**: Warp-level register pressure (`64 × uint64_t` = 128 32-bit registers/thread on NVIDIA SM80+/SM90+), shared-memory bank conflicts for delta checkpoints, and true GPU crossover thresholds for $M^T$ vs. sequential execution remain unmeasured until benchmarked on real GPU hardware.
2. **Data-Dependent Control Flow**: `v8.1` supports branchless predicated `CMOV_LT` barriers, but arbitrary data-dependent loop trip counts (where $T$ varies per task context in the batch) cannot be collapsed into a single shared $M^T$ without warp-level predicated exponentiation or context bucketing — left for `v8.2`.

---

## Reproducing Locally

```bash
python3 -m unittest tests/test_v81.py -v
python3 -m experiments.v81.experiment
```
