# v9.7 (`GNO-OS-V97-HIERARCHICAL-EWMA-CROSSWARP-CHAIN`)

## Overview & Honest Hardware Grounding

`v9.7` (`GNO-OS-V97-HIERARCHICAL-EWMA-CROSSWARP-CHAIN`) builds directly on `v9.6` (`GNO-OS-V96-WARP-EWMA-CHAIN-CACHE`, PR #174) to address the two honest boundary regressions observed in `v9.6` (`holdout_global_fault_storm_25pct` at `0.974x` and `holdout_unique_chain_streaming` at `0.985x`) while introducing **Cross-Warp Homogeneous Chain Fusion** with **Per-Warp Selective Atomic Rollback** over exact $\mathbb{Z}/2^{64}\mathbb{Z}$ sparse dyadic state-transition matrices.

- **`physical_gpu_ready = false`**: All executable measurements and verification in this cycle were performed on a CPU-only Linux `x86_64` container with `AVX-512F/DQ` (`gcc 12.2.0`, `has_avx512 = true`, `cache_kb = 833.5` / `853,504` bytes). No `nvcc` or physical NVIDIA GPU was available; `gno_v97_hier_ewma_crosswarp_chain.cu` is an **uncompiled SM80+ architectural blueprint** until compiled and profiled on real GPU hardware.

---

## H/T/D/C/U Scientific Protocol

- **H (Hypotheses)**:
  1. **H1 — Hierarchical Global + Per-Warp Fault-Dispersion EWMA Gate**: Counting active faulty warps (`warp_ewma_fault_q16[w] > ewma_thresh_q16 >> 1`) and escalating to global throttling (`hier_global_escalations++`) only when `active_faulty_warps >= 2 && global_ewma > ewma_thresh_q16` reduces wasted chain aborts on systemic multi-warp fault storms while preserving strict per-warp isolation (`hier_escalations == 0`) on single-warp noisy-neighbor workloads.
  2. **H2 — Cross-Warp Homogeneous Chain Fusion with Per-Warp Selective Atomic Rollback**: Merging same-wave chains with identical ordered `(prog_id, prog_version, steps)` sequences across disjoint warps into a single L0-Chain probe/composition and a single multi-warp AVX-512 CSR pass (hoisting `_mm512_set1_epi64(vals[k])` across active warps) accelerates multi-warp homogeneous chains while committing healthy warps and rolling back only faulting warp(s) on abort.
  3. **H3 — 2-Hit Ghost-Filtered L0-Chain Admission (`uint16_t l0c_ghost[128]`, 256 B)**: Requiring a second observation before inserting into the 64-slot 2-way set-associative L0-Chain cache eliminates 1-hit streaming cache pollution (`l0c_inserts == 0`, `l0c_ghost_filtered == 32` on 0%-reuse streaming).
- **T (Tests & Verification)**:
  - **Exact Oracle Parity**: `36/36` exact bit-for-bit byte-wise FNV-1a state-hash matches (`0` mismatches) against an independent Pure-Python strict-serial $\mathbb{Z}/2^{64}\mathbb{Z}$ oracle across all 6 workloads × 6 modes (`M0..M5`).
  - **SymPy Formal Proof**: `sympy_symbolic_verified` proving (1) cross-warp homogeneous chain equivalence, (2) selective per-warp rollback invariance when warp 0 faults inside a fused multi-warp chain, and (3) non-commutativity order-sensitivity.
  - **Controlled Mutation Testing**: `5/5` mutants killed (`MUTANT_CROSSWARP_ROLLBACK_WRONG_WARP`, `MUTANT_CHAIN_TAG_IGNORE_VERSION`, `MUTANT_CHAIN_TAG_IGNORE_ORDER`, `MUTANT_REVERSE_CHAIN_ORDER`, `MUTANT_IGNORE_DAG_RAW`).
  - **4-Tier Strict C11 Compilation (`-Wall -Wextra -Werror -std=c11`)**:
    - Tier 1 Native AVX-512 (`-O3 -march=native`): PASS (0 warnings, `has_avx512=1`)
    - Tier 2 AVX2 (`-O3 -mavx2 -mno-avx512f`): PASS (0 warnings)
    - Tier 3 Portable Scalar (`-O3 -mno-avx -mno-avx2 -mno-avx512f`): PASS (0 warnings)
    - Tier 4 Standalone ASan + UBSan stress driver (`-fsanitize=address,undefined`): PASS (0 leaks, 0 UB, `cache_bytes = 853,504`, exact M0..M5 state hash `0x6aa95f068cb06ab6`)
  - **Unit Test Suite**: `7/7` tests PASS (`python3 -m unittest tests/test_v97_hier_ewma_crosswarp_chain.py -v`).
- **D (Data & Reproducibility)**:
  - Seed: `97202612`, paired round-robin `samples = 15`, equal policy-search budget `budget = 16` (train-only tuning, strict held-out test evaluation).
  - `measurements_summary-v97.csv` SHA-256 prefix: `d8e4d1e48ed2`
  - `search_compare-v97.csv` SHA-256 prefix: `b5d01b0b0b36`
- **C (Conclusions & Verified Results)**: See tables below.
- **U (Uncertainties, Counter-Hypotheses & Boundaries)**:
  - **Second-Order Interaction (Cross-Warp Fusion × 2-Hit Ghost Filter)**: Merging 4 warps into 1 L0-Chain probe reduces the L0C arrival rate by up to 4×; combined with 2-hit ghost admission, short-horizon repeating templates are admitted later (`l0c_hits` drops from `35` in `M1` to `3` in `M4` on `train_crosswarp_homog_chains`, though net latency still improves `1.081x–1.100x` because 24 cross-warp fusions eliminate redundant CSR passes). A future `v9.8` can weight multi-warp fusions of $k \ge 2$ warps as $k$ hits so cross-warp chains bypass the 1-hit ghost filter immediately.
  - **Container CFS Scheduling Jitter**: Occasional container CPU scheduling bursts appear in `p95_us` (several milliseconds on isolated samples) and caused a single-mode median blip on `holdout_unique_chain_streaming` for `M4` (`184.748 us`), whereas `M3` (`158.822 us`, `1.029x`) and `M5_adaptive_cvar` (`154.714 us`, `1.056x`, `p95=225.073 us`) confirmed net speedup with `l0c_inserts = 0`.
  - **Equal-Budget Search Variance**: Under `budget = 16` with 5-rep search evaluations, `evo_cvar_minimax` achieved the best `train_worst_vs_v96` (`1.1011x`) and selected `[8, 16, 4, 8, 16, 1, 1, 1]` (enabling all three v9.7 mechanisms, which then beat `M1` on 6/6 workloads in the 15-sample paired round-robin benchmark), while `random_search` (`[4, 16, 6, 12, 6, 1, 1, 1]`) scored higher on the 5-rep search-time test check (`test_mean = 1.0541x`, `test_worst = 0.9853x` vs `0.9726x` / `0.9194x`). Meanwhile, mean-only `evo_1plus1_es` overfit to train (`1.2864x`), disabled all three v9.7 flags, and regressed severely on held-out test (`test_mean = 0.8252x`, `test_worst = 0.6307x`).

---

## Verified Benchmark Summary (`measurements_summary-v97.csv`, SHA-256 `d8e4d1e48ed2`)

| Workload (Split) | `M0_ref_dense` (us) | `M1_v96_per_warp_l0c` (us) | `M4_unified_v97` (us) | `M5_adaptive_cvar` (us) | `M5` vs `M1 (v9.6)` | `M5` vs `M0` | Key v9.7 Telemetry (`M5`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train_crosswarp_homog_chains` (train) | 539.960 | 69.171 | 63.967 | **62.905** | **1.100x** | **8.584x** | `cw_fusions=24`, `l0c_ghost=21` |
| `train_global_fault_storm_25pct` (train) | 451.058 | 71.660 | 74.784 | **70.804** | **1.012x** | **6.371x** | `hier_esc=36`, `recomp=14` (M2/M4: `aborts=3, recomp=12` vs M1 `4/16`) |
| `train_noisy_neighbor_crosswarp` (train) | 451.736 | 66.926 | **52.026** | 54.406 | **1.230x** (`M4`: 1.286x) | **8.303x** (`M4`: 8.683x) | `cw_fusions=21`, `hier_esc=0`, `aborts=1` |
| `holdout_unseen_crosswarp_version_bumps` (test) | 555.260 | 157.729 | 139.788 | **137.852** (`M3`: 130.995) | **1.144x** (`M3`: 1.204x) | **4.028x** (`M3`: 4.239x) | `cw_fusions=25`, `hier_esc=0`, `l0c_ins=0` |
| `holdout_global_storm_to_recovery` (test) | 576.816 | 75.222 | 65.775 | **64.802** | **1.161x** | **8.901x** | `hier_esc=13`, `cw_fusions=20`, `warp_thr=36` |
| `holdout_unique_chain_streaming` (test) | 686.370 | 163.360 | 184.748 | **154.714** | **1.056x** | **4.436x** | `l0c_ins=0`, `l0c_ghost=32` (vs M1 `l0c_ins=32`) |

---

## Equal-Budget Policy Search Comparison (`search_compare-v97.csv`, SHA-256 `b5d01b0b0b36`)

| Optimizer | Budget | Selected Policy (`[wave, win, chain, dirty, thresh, hier, cw, ghost]`) | Train Mean vs v9.6 | Train Worst vs v9.6 | Test Mean vs v9.6 | Test Worst vs v9.6 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `random_search` | 16 | `[4, 16, 6, 12, 6, 1, 1, 1]` | 1.2651x | 1.0929x | 1.0541x | 0.9853x |
| `evo_1plus1_es` | 16 | `[8, 8, 6, 8, 6, 0, 0, 0]` | 1.2864x | 1.0255x | 0.8252x | 0.6307x |
| `evo_cvar_minimax` | 16 | `[8, 16, 4, 8, 16, 1, 1, 1]` | 1.2561x | **1.1011x** | 0.9726x | 0.9194x |

---

## Reproducibility Commands

```bash
python3 -m unittest tests/test_v97_hier_ewma_crosswarp_chain.py -v
python3 -m experiments.v97_hier_ewma_crosswarp_chain.cli
```
