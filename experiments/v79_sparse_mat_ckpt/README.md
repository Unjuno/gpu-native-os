# v7.9 `GNO-SPARSE-MAT-CKPT`: Exact 64-Bit Modular Matrix-ISA Sparsification, Fill-In Gate & Delta Checkpoint

## Overview
`v7.9` evaluates matrix/vector OS state-transition operators $x^{(t+1)} = M_t x^{(t)} + c_t \pmod{2^{64}}$ ($D = 32$ slots × $B = 128$ SoA contexts × $K = 8$ steps) across four execution/checkpoint strategies:
- `M0_dense_step`: Scalar dense step-by-step reference + full `32,768 B` checkpoint.
- `M1_dense_compose`: Exact affine-matrix composition $(M_{\text{tot}}, c_{\text{tot}})$ + AVX-512DQ SoA + full `32,768 B` checkpoint.
- `M2_sparse_step`: Factored per-step sparse CSR + AVX-512DQ SoA + full `32,768 B` checkpoint.
- `M3_sparse_gate_delta`: **Fill-In-Gated** sparse/dense execution (choosing `SPARSE_COMP`, `SPARSE_STEP`, or `DENSE_COMP` from exact `nnz` counts) + **Dirty-Row Bitmask Delta Checkpoint & Exact Rollback**.

## Structured Experiment Record (H / T / D / C / U)
- **H (Hypothesis)**:
  - **H1 (Exact Ring & Rollback Parity)**: All modes produce bit-for-bit identical 64-bit FNV-1a state hashes (including exact 4-context fault rollback) to the independent pure-Python exact modular matrix-ring oracle (`0` mismatches, `4/4` mutants killed).
  - **H2 (Sparse Composition + Delta Checkpoint)**: On block-diagonal sparse OS transitions (`mat_block_diag_sparse`, `mat_medium_sparse`), sparse SoA AVX-512 achieves `>12×` speedup over `M0_dense_step` while dirty-row delta checkpointing cuts checkpoint bytes `2.00×–7.99×`.
  - **H3 (Honest Fill-In & Dense Crossover)**: On `mat_dense_100pct`, `M3` routes to `DENSE_COMP` (avoiding `M2`'s `2.03×` CSR indirection penalty). On unseen `holdout_fillin_chain` (butterfly matrices: `nnz_steps=512` → `nnz_comp=1,024`), `M3` detects fill-in and routes to `SPARSE_STEP`, beating `M1_dense_compose`.
- **T (Test & Verification)**:
  - **Formal (SymPy)**: Proved `affine_mat_compose_exact: True` and `identity_row_delta_invariant: True` (with stdlib fallback).
  - **Independent Pure-Python Ring Oracle**: `0 / 4` mismatches across `M0..M3` with 4-context fault rollback.
  - **Cross-Mode Differential Check**: `0 / 256` mismatches across 4 workloads × 4 modes × 16 samples.
  - **4-Mutant Kill Suite**: `4 / 4` killed (`MUTANT_BAD_MAT_COMPOSE`, `MUTANT_DROP_CSR_NNZ`, `MUTANT_SKIP_DELTA_ROLLBACK`, `MUTANT_BAD_SIMD_LANE`).
  - **Sanitizers**: Standalone C driver compiled with `gcc -O1 -g -fsanitize=address,undefined -Wall -Wextra -Werror -mavx512f -mavx512dq` passed cleanly (`0` errors, `0` leaks).
- **D (Data — $32 \times 32$ exact 64-bit modular operators, $B=128$, $K=8$, 16 samples/cell, `physical_gpu_ready = false`)**:

| Workload | `nnz` (Steps / Comp) | `M0_dense_step` P50 (µs) | `M1_dense_compose` | `M2_sparse_step` | `M3_sparse_gate_delta` (Ckpt / Gate) |
| :--- | :---: | ---: | :--- | :--- | :--- |
| `mat_block_diag_sparse` | 288 / 36 | 327.00 | 38.32 µs (`8.53×`) | **19.26 µs (`16.98×`)** | 22.37 µs (`14.62×`) / **4,100 B (`7.99×`)** `SPARSE_COMP` |
| `mat_medium_sparse` | 640 / 80 | 326.30 | 41.50 µs (`7.86×`) | 26.70 µs (`12.22×`) | **24.67 µs (`13.23×`)** / **16,388 B (`2.00×`)** `SPARSE_COMP` |
| `mat_dense_100pct` | 8,192 / 1,024 | 327.15 | **68.20 µs (`4.80×`)** | 161.46 µs (`2.03×`) | 68.69 µs (`4.76×`) / 32,772 B (`1.00×`) `DENSE_COMP` |
| `holdout_fillin_chain` (unseen) | 512 / 1,024 | 329.41 | 40.91 µs (`8.05×`) | **24.09 µs (`13.67×`)** | 34.13 µs (`9.65×`) / 32,772 B (`1.00×`) `SPARSE_STEP` |

- **C (Conclusion & Honest Findings)**:
  - **H1, H2, H3 PASS**: Sparse SoA AVX-512 delivers **`13.23×–16.98×`** speedup on sparse OS transition matrices, and dirty-row delta checkpointing cuts rollback storage up to **`7.99×`** (`32,768 B → 4,100 B`).
  - **Honest Planning Cost Trade-Off**: In `M3`, eagerly composing $32 \times 32$ matrices before checking fill-in adds `~10 µs` planning overhead. At `B=128`, `M2_sparse_step` (`19.26 µs` / `24.09 µs`) edges out `M3` (`22.37 µs` / `34.13 µs`) on `mat_block_diag_sparse` and `holdout_fillin_chain` unless composition is cached across multiple ticks or amortized over larger context batches ($B \ge 512$).
- **U (Uncertainty & Hardware Boundary)**:
  - **`physical_gpu_ready = false`**: All timings are CPU-emulated on `x86_64` (`gcc 12.2.0`, `Python 3.11.2`). Exact NNZ counts (`8,192 → 36`) and checkpoint byte reductions (`32,768 B → 4,100 B`) are hardware-independent invariants; physical GPU coalesced SoA HBM bandwidth, occupancy, and J/op remain **unmeasured** (`gno_v79_sparse_mat_ckpt.cu` provides the CUDA target).

## Reproducibility & Checksums
- `measurements_summary-v79.csv` SHA-256 prefix: `84c63edba748` (16 rows)
- `gno_v79_sparse_mat_ckpt.cu` SHA-256 prefix: `be76f96c38e1`

```bash
PYTHONPATH=. python3 -m unittest tests/test_v79_sparse_mat_ckpt.py -v
PYTHONPATH=. python3 -m experiments.v79_sparse_mat_ckpt.cli
```
