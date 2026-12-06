# v6.9 (`GNO-EXACT-POW`): Maximal $\mathrm{GL}_2(\mathbb{Z}/2^{64}\mathbb{Z})$ Affine-Segment Collapse, AVX-512DQ SIMD & Nonlinear Phase Boundary

## H — Falsifiable Hypotheses
- **H1 (Affine-to-Nonlinear Phase Transition)**: Collapsing maximal consecutive $\mathbb{Z}/2^{64}\mathbb{Z}$ affine instruction runs into single exact matrix-affine transitions ($M_L \cdots M_1 \in \mathrm{GL}_2(\mathbb{Z}/2^{64}\mathbb{Z})$) while halting strictly at nonlinear `mix64` barriers, combined with AVX-512DQ 8-wide SIMD and contextual `2T` dispatch, exhibits a sharp, measurable phase transition across nonlinear barrier densities $\rho_{\text{nl}} \in \{0.0\%, 1.56\%, 12.5\%, 50.0\%, 100.0\%\}$: `> 60×–700×` at low $\rho_{\text{nl}}$, transitioning to `1.00×` algebraic gain (and `~4×` SIMD+2T gain only) at $\rho_{\text{nl}} \ge 50\%$.
- **H2 (Exactness & Compiler Safety)**: Non-homogeneous segment composition is symbolically proven in SymPy, preserves `0` mismatches against an independent pure-Python 64-bit mixed-ISA oracle across all 5 densities × 4 backends, and kills `3 / 3` injected compiler/SIMD mutants (including illegal fusion across a nonlinear barrier).

## T — Testbed, Toolchain & Protocol
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 cores, `AVX-512F/DQ`), **`physical_gpu_ready = false`** (CPU-emulated timings only; no physical GPU metrics claimed).
- **Toolchain**: `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Werror -pthread`, plus standalone `-fsanitize=address,undefined`), `Python 3.11.2`, `numpy`, `sympy` (optional with exact fallback; zero `scipy`).
- **Workload**: `prog_len = 512` mixed affine/`mix64` instructions, `num_words = 2,048` 64-bit state words, 2 seeds × 6 repeats = 12 samples/cell (240 total runs; `total_us = compile_us + exec_us`).

## D — Verification & Acceptance Criteria
- **SymPy Proofs**: `2 / 2` PASS (`nonhomog_3step_compose`, `matrix_associativity`).
- **Pure-Python 64-Bit Mixed-ISA Oracle**: `0 / 16` mismatches; cross-kernel benchmark `0 / 240` mismatches.
- **3-Mutant Kill Suite**: `3 / 3` killed (`MUTANT_FUSE_ACROSS_NL`, `MUTANT_BAD_SIMD_LANE`, `MUTANT_BAD_SEG_COMPOSE`).
- **ASan + UBSan**: `4 / 4` backends PASS (`0` memory/UB errors); `tests/test_v69_exact_pow.py` `2 / 2` PASS (`0.602s`).

## C — Phase-Transition Results (End-to-End `compile_us + exec_us`, P50)
| Nonlinear Density $\rho_{\text{nl}}$ | Collapsed IR (`512 ->`) | `collapse_1t` (Algebraic) | `simd_only` (AVX-512DQ) | **`collapse_simd_ctx` (Combined)** |
| :--- | :---: | ---: | ---: | ---: |
| **0.0%** (Pure Affine) | `512 -> 1` | 372.76× (3.53 µs) | 1.73× (760.15 µs) | **763.33× (1.73 µs, 2T=0)** |
| **1.56%** (1 / 64 ops) | `512 -> 16` | 33.50× (41.07 µs) | 1.76× (783.01 µs) | **61.09× (22.52 µs, 2T=0)** |
| **12.5%** (1 / 8 ops) | `512 -> 128` | 2.62× (656.44 µs) | 1.85× (931.63 µs) | **10.08× (170.63 µs, 2T=1)** |
| **50.0%** (1 / 2 ops) | `512 -> 512` | **1.00×** (no collapse) | 2.03× (1436.02 µs) | **4.06× (719.93 µs, 2T=1)** |
| **100.0%** (Pure `mix64`) | `512 -> 512` | **1.00×** (no collapse) | 2.14× (2114.94 µs) | **4.26× (1061.22 µs, 2T=1)** |

- **Honest Boundary Result**: At $\rho_{\text{nl}} \ge 50\%$, algebraic collapse yields `1.00×` (zero instruction reduction), confirming that matrix-ISA algebraic speedup strictly depends on maximizing linear/affine runs between nonlinear barriers, while SIMD + 2T sustains `~4.1×–4.3×` beyond the nonlinear boundary.

## U — Uncertainties & Artifact Checksums
- `physical_gpu_ready = false`; CUDA blueprint `gno_v69_segment_megakernel.cu` (SHA-256 `e210fc2323d6`) awaits physical GPU execution.
- `measurements_summary-v69.csv` SHA-256: `e9c4b261d224` (20 rows).
