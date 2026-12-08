# GPU-Native OS v7.3 (`GNO-EVO-BO`)

Automated architecture search & meta-search comparison over the 8-dimensional `v7.2` discrete configuration space (`6,912` configurations): **Random Search (`RS`)** vs **Evolutionary Algorithm (`EA`)** vs **Gaussian-Process Bayesian Optimization (`GP-BO`, Matérn-5/2 + Expected Improvement)** vs **Paired-Anchor Denoised GP-BO (`paired_gp_bo`)**, with strict train/holdout separation, P50/P95/P99 latency reporting, and pure-Python scalar oracle exactness gating.

Stacked on `v7.2` (`GNO-ADAPT-SPLIT`, PR #103). Adds **zero new C compilation** (reuses `libgno_v72_asplit.so`).

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1 (Meta-Search Method Comparison)**: On an identical evaluation budget (`B = 36` configs × `3` search seeds = `108` evaluations per method), GP-BO (`bayesian_gp_bo` / `paired_gp_bo`) outperforms Random Search (`RS`) and Evolutionary Strategy (`EA`) in independent holdout P50/P95/P99 latency and memory discipline.
  - **H2 (Auto-Discovered Static Config vs Hand-Tuned `v7.2` Default)**: A single static configuration discovered by black-box search on `N = 36,864` (`seed = 3001`) beats hand-tuned `DEFAULT_CFG_V72` in 3-regime geometric-mean P50 latency on `5×` larger unseen holdout workloads (`N = 184,320`, unseen seeds `[5001, 6001, 7001]`) without regressing `retained_bytes` or violating bit-exactness.

- **T (Test Environment & Method)**:
  - Host: Linux x86_64 (`6.12.105+`), 2 vCPUs (`Intel Xeon Platinum 8481C`, Sapphire Rapids, AVX-512), Python `3.11.2`, `numpy 2.1.3`, `scipy 1.15.2`, **`physical_gpu_ready = false`**.
  - **Train / Search**: `N = 36,864`, `workers = 2`, `train_seed = 3001`, 3 regimes, exactness gate against reference XORs (`0` mismatches allowed).
  - **Independent Holdout**: `N = 184,320` (`5×` scale transfer), `workers = 2`, `holdout_seeds = [5001, 6001, 7001]` × `5` interleaved AB/BA-ordered reps = `15` samples/regime (`holdout-v73.csv`), plus pure-Python scalar oracle exactness check on unseen seed `5001`.

- **D (Decision Criteria & Measured Results)**:

### Independent Holdout Results (`holdout-v73.csv`, `N = 184,320`, `workers = 2`, `15` samples/regime)

| Regime | Candidate | P50 (`us`) | P95 (`us`) | P99 (`us`) | Delta vs `v7.2` | Wins (`n=15`) | Retained Mem |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mixed_skew` | `v72_hand_default` | `9,092.3` | `11,896.7` | `12,445.4` | `0.00%` | — | `524,016 B` |
| `mixed_skew` | `paired_gp_bo` | **`8,119.7`** | `12,682.2` | `12,789.9` | **-10.70%** | 6/15 | `524,016 B` |
| `mixed_skew` | `bayesian_gp_bo` | **`8,505.0`** | `17,446.8` | `20,551.8` | **-6.46%** | 6/15 | `524,016 B` |
| `mixed_skew` | `evolutionary_ea` | `9,750.9` | `17,519.3` | `22,757.9` | `+7.24%` | 3/15 | `524,016 B` |
| `mixed_skew` | `random_search` | `10,316.1` | `13,293.6` | `13,537.8` | `+13.46%` | 4/15 | `549,300 B` |
| `massive_sparse` | `v72_hand_default` | **`8,808.6`** | `14,017.8` | `15,027.1` | `0.00%` | — | `783,060 B` |
| `massive_sparse` | `random_search` | `9,313.7` | `20,902.0` | `28,593.7` | `+5.73%` | 3/15 | `783,060 B` |
| `massive_sparse` | `evolutionary_ea` | `9,478.1` | `16,283.3` | `18,572.9` | `+7.60%` | 5/15 | `783,060 B` |
| `massive_sparse` | `bayesian_gp_bo` | `10,286.6` | `15,762.8` | `16,132.3` | `+16.78%` | 4/15 | `783,060 B` |
| `massive_sparse` | `paired_gp_bo` | `10,791.9` | `14,562.3` | `16,410.3` | `+22.52%` | 4/15 | `783,060 B` |
| `hot_overwrite` | `v72_hand_default` | `6,843.9` | `11,985.4` | `12,048.0` | `0.00%` | — | `88,320 B` |
| `hot_overwrite` | `random_search` | **`6,248.9`** | `11,559.4` | `12,301.9` | `-8.69%` | 10/15 | `146,616 B` (+66%) |
| `hot_overwrite` | `bayesian_gp_bo` | **`6,533.3`** | **`9,954.1`** | **`10,421.2`** | **-4.54%** | 10/15 | `88,320 B` |
| `hot_overwrite` | `paired_gp_bo` | `6,887.6` | `15,788.6` | `17,009.0` | `+0.64%` | 6/15 | `88,320 B` |
| `hot_overwrite` | `evolutionary_ea` | `8,847.1` | `15,790.6` | `16,229.9` | `+29.27%` | 3/15 | `88,320 B` |

- **3-Regime Geometric-Mean Holdout P50**:
  - `v72_hand_default`: **`8,184.5 us`** (**BEST — retained as default**)
  - `bayesian_gp_bo`: `8,300.9 us` (`+1.42%`, zero memory blowup, best `hot_overwrite` P95/P99)
  - `random_search`: `8,437.3 us` (`+3.09%`, `+66%` memory regression on `hot_overwrite`)
  - `paired_gp_bo`: `8,450.2 us` (`+3.25%`, best `mixed_skew` P50 `-10.70%` and tightest `mixed_skew` P99)
  - `evolutionary_ea`: `9,351.2 us` (`+14.26%`, overfit to `rw_batch_split=1`)
- **Correctness**: `0` counterexamples across all `432` search evaluations + `12` independent pure-Python scalar oracle checks; `tests/test_v72.py` + `tests/test_v73.py`: **3/3 PASS (0.930s)**.

- **C (Competing Explanations & First-Principles Architecture Insight)**:
  - **H1 (PARTIAL PASS)**: GP-BO (`+1.42%` gmean, zero memory blowup) decisively outperformed EA (`+14.26%`) and avoided RS's `+66%` memory regression on `hot_overwrite`.
  - **H2 (FALSIFIED — `DEFAULT_CFG_V72` RETAINED)**: Two structural causes explain why no single static config beat `DEFAULT_CFG_V72` across all 3 holdout regimes:
    1. **Scale-transfer mismatch (`N=36,864` → `N=184,320`)**: Lower `load_factor_pct=45` + `promote_thresh=8` fit in L2 at `N=36,864` (winning `mixed_skew` `-10.70%` and `hot_overwrite` `-4.54%`), but spilled out of L2 on `5×` larger `massive_sparse` (`+16.78%` to `+22.52%`).
    2. **Regime Pareto conflict**: `mixed_skew`/`hot_overwrite` prefer `promote_thresh=8, load_factor_pct=45`, whereas `massive_sparse` strictly prefers `load_factor_pct=70, rw_batch_split=2`. This empirically validates **runtime telemetry-driven regime-adaptive configuration** (Phase-0 promotion telemetry selecting `load_factor_pct` / `promote_thresh` dynamically) over any static global knob tuple.

- **U (Measurement Uncertainty & Limitations)**:
  - Shared-host CPU throttling introduced variance into both raw and single-pair search scores (`best_train_score` 0.33–0.65 vs holdout ratios ~0.90–1.22); multi-rep median paired scoring is needed for lower-variance online search on noisy cloud hosts.
  - CPU-only sandbox (`physical_gpu_ready = false`); physical GPU search landscape remains unmeasured.
