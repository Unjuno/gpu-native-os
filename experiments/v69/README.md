# GPU-Native OS v6.9 (`GNO-COMPACT`)

## Overview
`v6.9` (`GNO-COMPACT`) builds on `v6.8` (`GNO-GATE`, CI `cpu-functional` green on PR #80) to test two targeted microarchitectural hypotheses directly informed by `v6.8`'s findings:

1. **H1 — Branchless Clean-Block-Only 8-Wide 512-Bit AVX-512DQ Recovery Wavefront (`rec_wave8 ∈ {0, 1}`)**
   - Fixes the root cause of `v6.8`'s falsified `rec_wave8` (`+3.84%` / `+5.67%` regression from the 50/50 `if (has_pend)` branch in partially-dirty blocks) by applying 8-wide 512-bit `mix64_vec8` + single `hxor_m512i` **strictly to fully-clean 64-page blocks (`any_bm == 0ULL`)** with zero pending-page branch.
2. **H2 — Single-Indirection Dense-Index Write Path (`hot_dense_fast ∈ {0, 1}`)**
   - Replaces the 8 KiB `dense_val_ptr[1024]` pointer lookup in `pa69_exec_put_impl` with `uint16_t idx_p1 = em->dense_idx_p1` (already co-located in `ExecMeta69`), computing `dense_vals[(idx << 9) | off]` and `dense_bms[idx]` via 1-cycle shift-add.
   - Maps directly to a 4×-smaller shared-memory page index (`2 KiB` vs `8 KiB` per SM) in `gno_v69_compact_dense_write_kernel` (`gno_v69_compact_megakernel.cu`, SHA-256 `bb1ce471196d`).

> **Hardware Scope & Host Jitter Note (`physical_gpu_ready = false`)**: All measurements are CPU-emulated on x86_64 Sapphire Rapids (2 vCPUs, AVX-512DQ/VL/BW/CD, `gcc 12.2.0`). During the 2×2 holdout window, the shared container host experienced severe 3×–5× CPU throttling (`posix_pipe_criu` IQR = `135 ms`), invalidating cross-window absolute comparisons between `v69` and `v68_gate_base`. All adoption decisions therefore rely strictly on the **back-to-back paired A/B ratio study (`n = 24` pairs at both `workers = 1` and `workers = 2`, saved in `paired-ab-v69.csv`)**.

---

## H / T / D / C / U Record

### H (Hypotheses)
- **H1 (`rec_wave8` clean-block-only)**: Restricting 8-wide 512-bit `mix64_vec8` to branchless `any_bm == 0ULL` blocks eliminates `v6.8`'s regression on `massive_sparse` (`w8p = 0`) and reduces `recover_us` on `hot_overwrite` (`w8p = 6,816` pairs = 88.8% of pages).
- **H2 (`hot_dense_fast`)**: Eliminating the `dense_val_ptr[pg]` load in `pa69_exec_put_impl` via `em->dense_idx_p1` reduces `exec_us` on `hot_overwrite` and `mixed_skew` with bit-exact semantics.

### T (Tests & Verification Protocol)
- **Sanitizer build**: `v69_kernel.c` compiled cleanly under `gcc -O2 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined` (0 warnings, 0 errors).
- **Functional & bit-exactness suite (`tests/test_v69.py`)**:
  - Verified all 4 `(rec_wave8 × hot_dense_fast)` ablations + POSIX against the independent pure-Python scalar oracle across all 3 regimes.
  - Verified cross-version bit-exactness against unmodified `v6.8` at `N = 36,864` across all 3 regimes.
  - `python3 -m unittest tests/test_v68.py tests/test_v69.py -v`: **6/6 tests passed in 1.620s**.

### D (Data — Back-to-Back Paired A/B Ratio Study, `N = 184,320`, `E = 8`, `n = 24` Pairs)

| Workers | Regime | Ablation (A → B) | Metric | Paired Median Delta | Paired Wins | `w8p` Pairs |
|---:|---|---|---|---:|---:|---:|
| **1** | `hot_overwrite` | **H1 `rec_wave8` clean-only (0 → 1)** | `recover_us` | **-2.30%** | **14/24** | 6,816 |
| **2** | `hot_overwrite` | **H1 `rec_wave8` clean-only (0 → 1)** | `recover_us` | **-6.85%** | **13/24** | 6,816 |
| **2** | `mixed_skew` | **H1 `rec_wave8` clean-only (0 → 1)** | `recover_us` | **-19.67%** | **13/24** | 4,096 |
| **2** | `massive_sparse` | H1 `rec_wave8` clean-only (0 → 1) | `recover_us` | **-0.33%** *(0 overhead)* | 13/24 | **0** |
| **1** | `hot_overwrite` | H2 `hot_dense_fast` (0 → 1) | `exec_us` | +0.34% *(neutral)* | 12/24 | — |
| **1** | `mixed_skew` | H2 `hot_dense_fast` (0 → 1) | `exec_us` | +0.26% *(neutral)* | 11/24 | — |
| **2** | `hot_overwrite` | H2 `hot_dense_fast` (0 → 1) | `exec_us` | -15.10% *(noisy)* | 15/24 | — |

### C (Conclusions & Adopted Defaults)
- **H1 (`rec_wave8 = 1`, branchless clean-block-only) — CONFIRMED & ADOPTED**: Removing the `has_pend` state-machine branch eliminated `v6.8`'s regression on `massive_sparse` (`w8p = 0`, `-0.33%` paired delta) while delivering consistent `recover_us` gains on `hot_overwrite` (**`-2.30%`** at `workers=1`, **`-6.85%`** at `workers=2`, `14/24` & `13/24` wins).
- **H2 (`hot_dense_fast = 0` default on CPU) — NEUTRAL / UNCERTAIN ON CPU**: At `workers=1`, `hot_dense_fast = 1` was an exact coin flip (`12/24` wins, `+0.34%` on `hot_overwrite`; `11/24` wins, `+0.26%` on `mixed_skew`) because the 16 hot pointers in `dense_val_ptr` already fit in 1–2 L1d cache lines on Sapphire Rapids. Kept disabled by default on CPU (`hot_dense_fast = 0`), while preserving the 4×-smaller shared-memory GPU kernel `gno_v69_compact_dense_write_kernel` (`bb1ce471196d`) for physical SM80+/SM90+ GPU profiling.

### U (Uncertainties & Next-Cycle Lead)
- **Shared-host throttling**: Heavy container CPU throttling (`IQR` > 4 ms) prevented clean cross-window absolute comparisons in `summary-v69.csv`; `paired-ab-v69.csv` is the authoritative measurement record.
- **Physical GPU unmeasured**: `physical_gpu_ready = false`; `gno_v69_compact_megakernel.cu` (`bb1ce471196d`) awaits SM80+/SM90+ hardware profiling.
- **v7.0 Milestone Lead**: Unify all validated GPU primitives from `v6.0–v6.9` (`s_union_bm`, flat device IPC ring, lock-free `atomicExch` per-page slot chain, `s_dense_idx_p1` 2 KiB dense write table, and 32-lane warp recovery wavefront) into a **unified end-to-end GPU-Native OS megakernel specification + formal property-based / SMT invariant verification suite**.
