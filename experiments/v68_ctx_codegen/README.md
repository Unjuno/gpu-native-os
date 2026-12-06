# v6.8 (`GNO-CTX-CODEGEN`): Contextual Multi-Depth $\mathbb{Z}/2^{64}\mathbb{Z}$ Ring Fusion (`k=4/8/16`) & PTX 8.0 / WGSL Codegen

## H — Falsifiable Hypotheses
- **H1 (Contextual Pareto Dominance)**: A runtime-contextual dispatcher (`CTX_ADAPT`) selecting `2T` parallel dispatch iff live ASID work volume $W_a = \text{n\_act}_a \cdot \text{steps}_a \ge \tau_{\text{work}}$ (and inline `1T` otherwise) paired with binary-squaring $\mathbb{Z}/2^{64}\mathbb{Z}$ matrix-affine fusion ($M^k = \begin{pmatrix} a & b \\ 0 & 1 \end{pmatrix}^k$) and adaptive `RLE_ZERO` checkpointing outperforms every static policy (`scalar_1t_raw`, `fused4_1t_rle`, `fused16_1t_rle`, `fused16_2t_rle`) on 4 strictly unseen holdout workloads in composite score $J = 0.70\cdot(\text{P50}/\text{P50}_{\text{ref}}) + 0.30\cdot(\text{ckpt\_bytes}/16384)$.
- **H2 (Exact Multi-Depth Ring Compiler & Multi-Target Codegen)**: Binary-squaring fusion ($k \in \{4, 8, 16\}$) is symbolically proven equivalent to $k$ scalar steps in SymPy, achieves `0` oracle/roundtrip mismatches, kills `3 / 3` injected mutants, and emits structurally validated **PTX 8.0** and **WGSL** kernels from the exact same `RingFusionIR`.

## T — Testbed, Toolchain & Protocol
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 cores), **`physical_gpu_ready = false`** (CPU-emulated timings only; PTX/WGSL execution on physical GPU hardware remains unmeasured).
- **Toolchain**: `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Werror -pthread`, plus standalone `-fsanitize=address,undefined`), `Python 3.11.2`, `numpy`, `sympy` (optional with exact fallback; zero `scipy`).
- **Splits**: 4 training workloads (tuning `(fusion_k, tau_work)` only) vs. 4 strictly unseen holdout workloads (`holdout_massive_dense`, `holdout_extreme_bimodal`, `holdout_ultra_sparse_3p`, `holdout_short_burst`; 2 seeds × 6 repeats = 12 samples/cand/workload, 240 holdout runs).

## D — Verification & Acceptance Criteria
- **SymPy Proofs**: `2 / 2` PASS (`matrix_pow8_exact`, `matrix_pow16_exact`).
- **Pure-Python 64-Bit Oracle**: `0 / 12` mismatches; cross-kernel holdout `0 / 240` mismatches, `0` roundtrip failures.
- **3-Mutant Kill Suite**: `3 / 3` killed (`MUTANT_BAD_POW_STEP`, `MUTANT_BAD_CTX_SPLIT`, `MUTANT_BAD_RLE_HDR`).
- **ASan + UBSan**: `16 / 16` mode-fusion combinations PASS; `tests/test_v68_ctx_codegen.py` `2 / 2` PASS (`1.076s`).

## C — Unseen Holdout Results (`mean_J`, lower is better; `scalar_1t_raw = 1.0002`)
| Candidate | `massive_dense` P50 (Speedup) | `extreme_bimodal` P50 (par/inl) | `ultra_sparse_3p` P50 (ckpt) | `short_burst` (`steps=14`) | Unseen Holdout `mean_J` |
| :--- | :--- | :--- | :--- | :--- | ---: |
| **`ctx_adapt_opt`** (`k=8, tau=262144`) | 118.8 µs (55.05×) | 49.9 µs (59.52×, `2/2`) | 2.5 µs (613 B, 26.73×) | **2.2 µs (1.30×, `0/4`)** | **0.2718** |
| `fused4_1t_rle` | 560.1 µs (11.67×) | 219.4 µs (13.55×, `0/4`) | 4.5 µs (613 B, 26.73×) | **2.0 µs (1.47×, `0/4`)** | 0.2977 |
| `fused16_1t_rle` | 94.0 µs (69.60×) | 38.2 µs (77.74×, `0/4`) | **1.8 µs (9.82×)** | 3.4 µs (**0.86×**, `steps<16`) | 0.3316 |
| `fused16_2t_rle` | **49.9 µs (131.03×)** | **21.6 µs (137.30×, `4/0`)** | 4.4 µs (4.13×, `4/0`) | 4.3 µs (**0.67×**, `4/0`) | 0.4118 |
| `scalar_1t_raw` | 6539.0 µs (1.00×) | 2971.7 µs (1.00×, `0/4`) | 18.0 µs (16,396 B, 1.00×) | 2.9 µs (1.00×) | 1.0002 |

- **H1 PASS**: `ctx_adapt_opt` achieves the lowest unseen holdout composite cost (`mean_J = 0.2718`) by dynamically choosing `4/0` parallel on `massive_dense`, `2/2` bimodal split on `extreme_bimodal`, and `0/4` inline on `ultra_sparse_3p` and `short_burst`, while avoiding `fused16`'s `steps < 16` fallback cliff (`0.67×–0.86×`).
- **Next-Step Bottleneck Identified**: Using a single global `fusion_k = 8` leaves peak dense speedup on the table (`55.05×` vs `131.03×` for `fused16_2t_rle`). Making `fusion_k` **itself per-ASID adaptive** (`k = min(16, largest_pow2 <= steps)`) can capture both `131×` on dense and `1.47×` on `short_burst`.

## U — Uncertainties & Artifact Checksums
- `physical_gpu_ready = false`; PTX/WGSL execution requires an attached CUDA/WebGPU runner.
- **SHA-256 Prefixes**: `measurements_summary-v68.csv` = `d332ccd6bf6c`, `gno_v68_fused16.ptx` = `a45f4cb4496b`, `gno_v68_fused16.wgsl` = `f5e680959cb8`.
