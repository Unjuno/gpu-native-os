# v6.7 (`GNO-HD-ARCH`): 9D Multi-ASID Architectural Search (5,184 Configs), Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ Ring Composition, Multi-Codec & Fault Isolation

## H — Falsifiable Hypotheses
- **H1 (High-Dimensional Search Separation)**: Extending the v6.6 3D policy space (where `random_search`, `evo_es`, and `bayes_opt` tied within `0.0004`) to a **9-dimensional ($2^4 \times 3^4 \times 4 = 5,184$-config) discrete multi-ASID architectural space** `(layout[0..3], gran[0..3], codec)` under equal budget (`B = 36` evaluations/seed × 3 seeds) separates structured search (`evo_es`, `bayes_opt`) from `random_search` on both training convergence and **strictly unseen holdout** composite score $J = 0.65\cdot(\text{P50}/\text{P50}_{\text{ref}}) + 0.35\cdot(\text{ckpt\_bytes}/16384)$.
- **H2 (Exactness, Multi-Codec Losslessness & ASID Fault Containment)**: Exact 4-step ring composition $f^4(x) \equiv a^4 x + (a^3+a^2+a+1)b \pmod{2^{64}}$ and `RLE_ZERO` / `ADAPTIVE_BEST` checkpointing preserve `0` oracle mismatches, `0` roundtrip failures, and `100%` cross-ASID fault containment (injected out-of-bounds ASID writes trap and roll back with `0` bytes leaked to sibling ASIDs).

## T — Testbed, Toolchain & Protocol
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 cores), **`physical_gpu_ready = false`** (CPU-emulated timings only; no physical GPU occupancy/HBM/J-per-op claimed).
- **Toolchain**: `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Werror -pthread`, plus standalone `-fsanitize=address,undefined`), `Python 3.11.2`, `numpy`, `sympy` (optional with exact fallback; zero `scipy` dependency).
- **Splits**: 4 training multi-ASID workloads (search only) vs. 4 strictly unseen holdout workloads (`holdout_asid_asymmetric`, `holdout_asid_clustered_pages`, `holdout_asid_dense_92`, `holdout_asid_ultra_sparse`; 2 seeds × 6 repeats = 12 samples/cand/workload, 288 holdout runs).

## D — Verification & Acceptance Criteria
- **SymPy Ring Proofs**: `2 / 2` PASS (`fused4_ring_composition`, `odd_mul_coprime_2_64`).
- **Pure-Python 64-Bit Multi-ASID Oracle**: `0 / 5` mismatches; cross-kernel holdout `0 / 288` mismatches, `0` roundtrip failures.
- **Cross-ASID Fault Isolation**: `2 / 2` injected OOB writes (`ASID 0`, `ASID 2`) trapped & rolled back with `0` sibling leaks.
- **Mutation Kill Suite**: `2 / 2` killed (`MUTANT_BAD_FUSED_STEP`, `MUTANT_BAD_RLE_DECODE`), counterexamples logged.
- **ASan + UBSan**: `24 / 24` layout×granularity×codec combinations PASS; `tests/test_v67_hd_arch.py` `2 / 2` PASS (`0.477s`).

## C — Results & Honest Generalization Analysis

### 9D Search Convergence (Training, `B = 36` × 3 seeds) vs. Unseen Holdout (`mean_J`, lower is better)
| Candidate | Mean Train `J` (3 seeds) | Best Train `J` | Unseen Holdout `mean_J` | Key Behavior |
| :--- | ---: | ---: | ---: | :--- |
| **`arch_evo_es`** | 0.2526 | 0.2507 | **0.2513** | #1 overall; `gran=(2,2,2,2), codec=3`; 4.01×–5.60× speedup, 26.73× sparse comp |
| `fused4_soa_rle` | — | — | 0.2518 | Hand-crafted reference baseline |
| `arch_bayes_opt` | **0.2514** | **0.2506** | 0.2790 | Fastest on dense (`6.28×`), slight overfit (`gran[1]=1`) hurts ultra-sparse (`2.24×`) |
| `arch_random` | 0.2907 | 0.2812 | 0.3255 | Fails to converge in 9D (`22.8%` worse holdout `J` than `evo_es`) |
| `wave2t_aos_varint` | — | — | 0.5777 | Expands on 92%-dirty dense (`19,800 B`, `0.83×`) |
| `scalar_aos_raw` | — | — | 1.0003 | Single-thread scalar baseline |

- **H1 PASS**: Unlike 3D (v6.6), in 9D (5,184 configs) both `evo_es` (`0.2526`) and `bayes_opt` (`0.2514`) clearly outperform `random_search` (`0.2907`) on training and holdout (`0.2513` / `0.2790` vs `0.3255`).
- **Honest Generalization Finding**: `bayes_opt` achieved the lowest training score (`0.2506`) by specializing `ASID 1` to `WAVE_2T`, which accelerated dense holdout (`6.28×`) but overfit on `holdout_asid_ultra_sparse` (`2.24×` vs `4.01×` for `evo_es`).

## U — Uncertainties & Artifact Checksums
- Physical GPU profiling of `gno_v67_hd_asid_megakernel.cu` (SHA-256 `10210fd6da17`) remains pending (`physical_gpu_ready = false`).
- **SHA-256 Prefixes**: `measurements_summary-v67.csv` = `f44c73808fb7` (24 rows), `search_comparison-v67.csv` = `e6b18886087c` (9 rows).
