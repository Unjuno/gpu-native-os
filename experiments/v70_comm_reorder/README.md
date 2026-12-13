# v7.0 (`GNO-COMM-REORDER`): Dependence-Aware Commutative Reordering, Per-Register Affine Collapse & Critical-Path ILP Analysis

## H — Falsifiable Hypotheses
- **H1 (Commutative Reordering + Per-Register Collapse)**: Maintaining exact per-register pending $\mathrm{GL}_2(\mathbb{Z}/2^{64}\mathbb{Z})$ affine maps across 4 architectural registers (`R0..R3`) while flushing strictly on same-register `OP_MIX64` and cross-register `OP_ADD_REG` (RAW/WAR/WAW) dependencies collapses interleaved programs (`512 -> 4` on `interleaved_pure_affine`, `512 -> 131` on `disjoint_25pct_nl`, `512 -> 258` on `disjoint_50pct_nl`) where a naive adjacent-only compiler achieves zero reduction (`512 -> 512`), while respecting true RAW coupling (`coupled_raw_chain`) with `0` mismatches.
- **H2 (Formal Commutation, Differential Oracle & 3-Mutant Kill)**: SymPy proves register-disjoint commutation and RAW non-commutation; pure-Python 4-register oracle verifies `0` mismatches across all 4 regimes × 4 backends; 3-mutant kill suite (`MUTANT_ILLEGAL_RAW_REORDER`, `MUTANT_DROP_MIX64`, `MUTANT_BAD_SIMD_REG`) achieves `3 / 3` kills.

## T — Testbed, Toolchain & Protocol
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 cores, `AVX-512F/DQ`), **`physical_gpu_ready = false`** (CPU-emulated timings only; no physical GPU metrics claimed).
- **Toolchain**: `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Werror -pthread`, plus standalone `-fsanitize=address,undefined`), `Python 3.11.2`, `numpy`, `sympy` (optional fallback; zero `scipy`).
- **Workload**: `prog_len = 512`, `num_lanes = 1,024` (`4,096` 64-bit state words in SoA layout), 2 seeds × 6 repeats = 12 samples/cell (192 benchmark runs).

## D — Verification & Acceptance Criteria
- **SymPy Proofs**: `2 / 2` PASS (`disjoint_reg_commutation`, `raw_dep_non_commutation`).
- **Pure-Python 64-Bit 4-Register Oracle**: `0 / 16` mismatches; cross-kernel benchmark `0 / 192` mismatches.
- **3-Mutant Kill Suite**: `3 / 3` killed (`MUTANT_ILLEGAL_RAW_REORDER`, `MUTANT_DROP_MIX64`, `MUTANT_BAD_SIMD_REG`).
- **ASan + UBSan**: `4 / 4` backends PASS (`0` errors); `tests/test_v70_comm_reorder.py` `2 / 2` PASS (`0.644s`).

## C — Results & Honest Microarchitectural Critical-Path Discovery
| Regime | `naive_collapse_1t` (IR / P50) | `reorder_collapse_1t` (IR / P50) | **`reorder_simd_ctx` (P50 / Speedup)** |
| :--- | :--- | :--- | :--- |
| **`interleaved_pure_affine`** | `512->512` (405.3 µs / 1.00×) | **`512->4` (6.52 µs / 62.04×)** | **`3.27 µs` (123.74×, 2T=0)** |
| **`disjoint_25pct_nl`** | `512->512` (782.5 µs / 1.00×) | `512->131` (749.5 µs / **1.05×**) | **`143.48 µs` (5.46×, 2T=1)** |
| **`disjoint_50pct_nl`** | `512->512` (803.2 µs / 1.00×) | `512->258` (803.4 µs / **1.00×**) | **`150.43 µs` (5.35×, 2T=1)** |
| **`coupled_raw_chain`** | `512->512` (1878.4 µs / 1.01×) | `512->512` (1891.7 µs / 1.00×) | **`305.90 µs` (6.18×, 2T=1)** |

- **Key Discovery (Why 74% IR Reduction on `disjoint_25pct_nl` Yielded Only `1.05×` Scalar Speedup)**:
  1. When affine chains lie on the critical path (`interleaved_pure_affine`), dependence-aware reordering unlocks **`512 -> 4`** collapse (`62.04×` scalar, **`123.74×`** with AVX-512DQ) where naive collapse gets `1.00×`.
  2. When a 128-deep serial `mix64` chain on `R3` dominates critical-path latency (`disjoint_25pct_nl`, `disjoint_50pct_nl`), an out-of-order CPU already hides off-critical-path affine ops in the shadow of `mix64`. Thus collapsing `512 -> 131` (74% fewer ops!) cuts instruction count dramatically yet yields only `1.00×–1.05×` scalar latency gain — proving that **cross-lane SIMT/SIMD parallelism (`5.35×–6.18×`)** is structurally essential whenever serial nonlinear chains bound latency.

## U — Uncertainties & Artifact Checksums
- `physical_gpu_ready = false`; CUDA blueprint `gno_v70_multireg_megakernel.cu` (SHA-256 `f583fc43fa02`) awaits physical GPU profiling (note: in-order GPU warps have less OoO ILP hiding than Xeon cores, so the `512 -> 131` IR reduction may translate to larger wall-clock gains on real GPUs — to be tested once a GPU runner is attached).
- `measurements_summary-v70.csv` SHA-256: `78f19c173dfc` (16 rows).
