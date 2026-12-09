# GPU-Native OS v7.4 (`GNO-REGIME`)

Phase-0 2-bit telemetry-driven regime-adaptive dynamic controller (`regime_adapt_ctrl = 2`: `!uu && p0_promoted_sum > 0 → promote_thresh = 8, load_factor_pct = 45`), directly translating `v7.3`'s GP-BO Pareto discovery into a zero-overhead runtime kernel policy.

Stacked on `v7.3` (`GNO-EVO-BO`, PR #107).

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **Initial Test & Refinement**: Gating `promote_thresh = 8` on `p0_promoted_sum > 0` alone sped up `hot_overwrite` (`-1.63%` w=1, `-1.39%` w=2, `23/24` wins) but regressed `mixed_skew` (`+1.92%` to `+2.85%`) by prematurely promoting lukewarm tail pages. Adding the existing Phase-0 active-page gate (`!uu`, i.e., `avg_active_pages < 64`) cleanly partitions all 3 regimes:
    - **H1 (`regime_adapt_ctrl = 1`)**: `!uu && p0_promoted_sum > 0 → promote_thresh = 8` accelerates `hot_overwrite` (`15/15` ASIDs triggered) with exact `0` activations and zero regression on `mixed_skew` and `massive_sparse`.
    - **H2 (`regime_adapt_ctrl = 2`)**: `!uu && p0_promoted_sum > 0 → promote_thresh = 8, load_factor_pct = 45` further accelerates `hot_overwrite` across both `workers = 1` and `workers = 2` with zero memory bloat and exact `0` activations on `mixed_skew` and `massive_sparse`.

- **T (Test Environment & Method)**:
  - Host: Linux x86_64 (`6.12.105+`), 2 vCPUs (`Intel Xeon Platinum 8481C`, Sapphire Rapids, AVX-512), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`, **`physical_gpu_ready = false`**.
  - Sanitizer check: `-Wall -Wextra -Werror -fsanitize=address,undefined` (`V74_ASAN_OK`).
  - Paired AB/BA (`paired-ab-v74.csv`): `N = 184,320`, `n = 24` pairs on unseen seed `5001` vs `v7.2` baseline (`regime_adapt_ctrl = 0`), with bit-exact XOR assertions on every pair.
  - Holdout (`summary-v74.csv`): `N = 184,320`, `workers = 2`, `reps = 9`, unseen seed `6001` vs `posix_pipe_criu` (P50/P95/P99).

- **D (Decision Criteria & Measured Results)**:

### Paired Interleaved A/B Results (`paired-ab-v74.csv`, `N = 184,320`, `n = 24` pairs, seed `5001`)

| Hypothesis | Regime | Workers | Total Delta (Wins) | Exec Delta (Wins) | `trig` | Memory | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **H2** `p8 + lf45` | `hot_overwrite` | 1 | **-2.24%** (16/24) | **-1.89%** (15/24) | `15/15` | `88,296 B` | **ADOPTED (`= 2`)** |
| **H2** `p8 + lf45` | `hot_overwrite` | 2 | **-1.12%** (16/24) | **-1.55%** (18/24) | `15/15` | `88,296 B` | **ADOPTED (`= 2`)** |
| **H2** `p8 + lf45` | `mixed_skew` | 1 | `+0.38%` (11/24) | `+0.04%` (11/24) | `0/15` | `518,988 B` | Gated off (0 overhead) |
| **H2** `p8 + lf45` | `mixed_skew` | 2 | **-1.01%** (13/24) | `-16.90%` (15/24) | `0/15` | `518,988 B` | Gated off (0 overhead) |
| **H2** `p8 + lf45` | `massive_sparse` | 1 | **-0.47%** (14/24) | **-0.68%** (13/24) | `0/15` | `785,964 B` | Gated off (0 overhead) |
| **H2** `p8 + lf45` | `massive_sparse` | 2 | **-0.12%** (12/24) | **-0.28%** (12/24) | `0/15` | `785,964 B` | Gated off (0 overhead) |
| **H1** `p8 only` | `hot_overwrite` | 1 | **-1.09%** (21/24) | **-1.57%** (18/24) | `15/15` | `88,296 B` | Superseded by H2 |

### Holdout Summary vs POSIX (`summary-v74.csv`, `N = 184,320`, `workers = 2`, `reps = 9`, seed `6001`)

| Regime | `posix_pipe_criu` P50 / P99 | `v74_regime` P50 / P99 | P50 Speedup | Retained Memory |
| :--- | :---: | :---: | :---: | :---: |
| `massive_sparse` | `115,335.5 / 162,535.8 us` | `4,041.6 / 9,938.1 us` (`45.61 M/s`) | **28.54×** | `60.24 MB → 785.7 KB` (**76.7×**) |
| `mixed_skew` | `19,946.3 / 31,367.4 us` | `4,061.8 / 7,314.1 us` (`45.38 M/s`) | **4.91×** | `13.13 MB → 516.6 KB` (**25.4×**) |
| `hot_overwrite` | `2,136.9 / 2,936.4 us` | `2,294.2 / 2,439.2 us` (`80.34 M/s`) | `0.93×` (**P99 1.20× tighter**) | `471.0 KB → 88.3 KB` (**5.33×**) |

- **Unit Tests**: `python3 -m unittest tests/test_v73.py tests/test_v74.py -v` — **3/3 PASS (11.112s)**, verifying exact 3-regime gating (`hot_overwrite > 0`, `mixed_skew == 0`, `massive_sparse == 0`) and 100% bit-exactness against the independent pure-Python scalar oracle and unmodified `v7.2`.

- **C (Competing Explanations & 2-Bit Telemetry Matrix)**:
  - Combining the two Phase-0 telemetry bits (`p0_promoted_sum > 0` × `avg_active_pages >= 64`) yields a complete, zero-cost 3-regime runtime policy across `v6.5`–`v7.4`:
    1. `massive_sparse` (`p0_promoted == 0`, high active): `pg_slot_idx = 0`, `rw_batch_split = 2` (at `w >= 2`) / `ro_sparse_pf = 1` (at `w = 1`), `load_factor_pct = 70`.
    2. `mixed_skew` (`p0_promoted > 0`, high active): `pg_slot_idx = 1`, `union_filter = 1`, `promote_thresh = 16`, `load_factor_pct = 70`.
    3. `hot_overwrite` (`p0_promoted > 0`, low active): `pg_slot_idx = 1`, `union_filter = 0`, `promote_thresh = 8`, `load_factor_pct = 45`.

- **U (Measurement Uncertainty & Limitations)**:
  - CPU-only sandbox (`physical_gpu_ready = false`); physical GPU profiling of the unified megakernel remains future work.
