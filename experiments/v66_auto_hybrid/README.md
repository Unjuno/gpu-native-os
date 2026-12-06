# v6.6 (`GNO-AUTO-HYBRID`): Per-Wavefront Hybrid Scheduler, Adaptive Checkpoint Compression & 3-Way Policy Search

## H — Falsifiable Hypotheses
- **H1 (Hybrid Execution + Adaptive Compression)**: A per-wavefront hybrid scheduler (`HYBRID_ADAPT`) paired with dirty-ratio-gated delta-varint checkpointing (`COMP_ADAPTIVE`, falling back to raw copy when `dirty_ratio > tau_dirty`) outperforms every fixed static policy (`seq_ref_raw`, `dag_wave_2T_raw`, `dag_wave_2T_comp`, `opt_spec_2T_comp`) on a **strictly unseen holdout suite** in composite score $J = 0.70 \cdot (\text{P50}/\text{P50}_{\text{ref}}) + 0.30 \cdot (\text{ckpt\_bytes}/8192)$ with zero oracle or roundtrip errors.
- **H2 (Equal-Budget 3-Way Search Comparison)**: Comparing `random_search`, `evo_es` (evolutionary strategy), and `bayes_opt` (RBF Gaussian Process + Expected Improvement) under an identical budget (`B = 24` evaluations/seed, 2 seeds) on 4 training workloads tests whether surrogate/evolutionary search outperforms random search on unseen holdout generalization.

## T — Testbed, Toolchain & Protocol
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 cores), `physical_gpu_ready = false` (CPU-emulated timings only; no physical GPU occupancy/HBM/J-per-op claimed).
- **Toolchain**: `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Werror -pthread`, plus standalone `-fsanitize=address,undefined` check), `Python 3.11.2`, `numpy`, `scipy`, `sympy`.
- **Splits**:
  - **Training (4 workloads, search only)**: `train_wide_sparse`, `train_narrow_med`, `train_mixed_bowtie`, `train_dense_burst` (`N_tasks = 1,024`, `num_words = 1,024`, `work_iters = 512`).
  - **Unseen Holdout (4 workloads, evaluation only)**: `holdout_hourglass_os` (192→8→192, 10% dirty), `holdout_irregular_burst` (4..192, 20% dirty), `holdout_dense_stress` (8×128, 90% dirty), `holdout_deep_critical` (128×8, 5% dirty). 2 seeds × 6 repeats = 12 samples/candidate/workload (336 rows total).

## D — Verification & Acceptance Criteria
- **SymPy Symbolic Proofs**: `4 / 4` PASS (`zigzag_nonneg_bijection`, `zigzag_neg_bijection`, `mod64_delta_identity`, `xor_involution_gf2`).
- **Pure-Python 64-Bit DAG Oracle**: `0 / 12` mismatches across all 4 execution modes × 3 compression modes.
- **Cross-Kernel Bit-Exactness**: `0 / 336` mismatches; `0` lossless roundtrip failures.
- **Mutation Testing (3-Mutant Kill Suite)**: `3 / 3` killed (`MUTANT_SKIP_LAST_TASK`, `MUTANT_BAD_VARINT`, `MUTANT_BAD_PARENT_XOR`), counterexamples recorded.
- **ASan + UBSan**: `12 / 12` mode-compression combinations PASS (`0` memory/UB errors).
- **Unit Tests**: `tests/test_v66_auto_hybrid.py` `2 / 2` PASS (`0.520s`).

## C — Results, Trade-Offs & Honest Negative Findings

### Unseen Holdout Aggregate (`mean_J`, lower is better; `seq_ref_raw = 1.0004`)
| Candidate | Mean Holdout `J` | Notes |
| :--- | ---: | :--- |
| **`hybrid_random`** | **0.4668** | `tau_wave=4, tau_dirty=0.764` — beats all static policies |
| **`hybrid_bayes_opt`** | **0.4671** | `tau_wave=4, tau_dirty=0.691` — beats all static policies |
| **`hybrid_evo_es`** | **0.4672** | `tau_wave=4, tau_dirty=0.438` — beats all static policies |
| `dag_wave_2T_comp` | 0.4818 | Expands on `holdout_dense_stress` (`9,683 B`, `0.85×`) |
| `dag_wave_2T_raw` | 0.6575 | No compression on sparse states (`8,204 B`) |
| `opt_spec_2T_comp` | 0.6802 | Collapses on `holdout_deep_critical` (`46.67%` recomp, `0.72×`) |
| `seq_ref_raw` | 1.0004 | Single-thread reference baseline |

- **H1 PASS**: Adaptive gating prevents delta-varint expansion on 90%-dirty `holdout_dense_stress` (`8,204 B` raw vs `9,683 B` unconditional varint, `1.99×` speedup) while preserving `14.95×` compression (`548 B`) and `1.90×` speedup (`0.00%` recomp) on `holdout_deep_critical`.
- **H2 Null/Honest Finding**: On this 3D policy space at `B = 24`, `random_search` (`0.4668`), `bayes_opt` (`0.4671`), and `evo_es` (`0.4672`) tie within `0.0004` because the optimal threshold region (`tau_dirty ∈ [0.30, 0.80]`) is a broad plateau. Model-based/evolutionary search provides no meaningful edge over random search in 3D, though it remains essential for higher-dimensional architectural spaces.

## U — Uncertainties & Artifact Checksums
- Physical GPU execution (`gno_v66_hybrid_adaptive_megakernel.cu`) is unmeasured (`physical_gpu_ready = false`).
- **SHA-256 Prefixes**:
  - `measurements_summary-v66.csv`: `7a80ac882d49` (28 aggregated rows from 336 raw samples, `measurements-v66.csv` = `1ffa0f582c1a`)
  - `search_comparison-v66.csv`: `0ae77bb44b03` (6 rows)
  - `gno_v66_hybrid_adaptive_megakernel.cu`: `eb496a40d533`
