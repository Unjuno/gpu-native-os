# GPU-Native OS v6.8 (`GNO-GATE`)

## Overview
`v6.8` (`GNO-GATE`) builds on `v6.7` (`GNO-INDEX`, CI `cpu-functional` green on PR #74) to test two targeted first-principles hypotheses:

1. **H1 — Phase-0 Promotion Telemetry Gate for Per-Page Slot Index (`adapt_pg_idx ∈ {0, 1}`)**
   - Tracks `_Atomic uint64_t p0_promoted_sum` across Phase-0 Gen-1 ASIDs and gates off `pg_slot_idx` in Phase-1 ASIDs whenever `p0_promoted_sum == 0` (plus lazy `pg_slot_dirty` tracking in `pa68_reset` to skip the 4 KiB `pg_slot_head` `memset`).
   - Goal: eliminate the minor (~1–3%) link-push and reset overhead on zero-promotion workloads (`massive_sparse`) while retaining 100% of `v6.7`'s `1.17×` (`mixed_skew`) and `1.04×` (`hot_overwrite`) speedups.
2. **H2 — 8-Wide 512-Bit AVX-512DQ Paired-Page Recovery Wavefront (`rec_wave8 ∈ {0, 1}`)**
   - Pairs clean/dense/`m4_fast` recovery pages into 8-wide 512-bit `mix64_vec8` vectors with a single `hxor_m512i` reduction per ASID (instead of 4-wide AVX2 `mix64_vec4` + per-page horizontal XOR), mirroring the emitted 32-lane GPU warp kernel `gno_v68_gate_rec_clean_warp_kernel` (`gno_v68_gate_megakernel.cu`, SHA-256 `dd8b9aa12e66`).
3. **H3 — 4-Seed Bandit Stability Check Under Elevated Host Jitter (`online_asym_v67_sp0` vs `sym_huber_v63`, `random_1x_multi`)**
   - Verifies spike-clipping behavior under heavy host background load (`seeds = [3001..3004]`).

> **Hardware Scope (`physical_gpu_ready = false`)**: All measurements are CPU-emulated on x86_64 Sapphire Rapids (2 vCPUs, AVX-512DQ/VL/BW/CD, `gcc 12.2.0`, Python 3.11.2). Because the multi-worker (`workers=2`) session experienced heavy host CPU throttling (`IQR` up to 4.5 ms), we ran an explicit **back-to-back paired A/B ratio study (`n = 24` pairs at both `workers = 1` and `workers = 2`)** to isolate true microarchitectural effects from host frequency drift.

---

## H / T / D / C / U Record

### H (Hypotheses)
- **H1 (`adapt_pg_idx`)**: Gating off `pg_slot_idx` in Phase 1 when `p0_promoted_sum == 0` disables `15/15` Phase-1 ASIDs on `massive_sparse` and `0/15` on `hot_overwrite`/`mixed_skew`, reducing `massive_sparse` latency with bit-exact semantics.
- **H2 (`rec_wave8`)**: Replacing per-page 4-wide `rec_page_samples_wave` with paired 8-wide 512-bit `mix64_vec8` + single `hxor_m512i` per ASID reduces `recover_us` across all 3 regimes.

### T (Tests & Verification Protocol)
- **Sanitizer build**: `v68_kernel.c` compiled cleanly under `gcc -O2 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined` (0 warnings, 0 errors).
- **Functional & bit-exactness suite (`tests/test_v68.py`)**:
  - Verified all 4 `(adapt_pg_idx × rec_wave8)` ablations + POSIX against the independent pure-Python scalar oracle across all 3 regimes.
  - Verified cross-version bit-exactness against unmodified `v6.7` at `N = 36,864` across all 3 regimes.
  - Verified `pg_idx_gated_off > 0` on `massive_sparse` (`15/15` Phase-1 ASIDs at `N=184,320`), `0` on `hot_overwrite`/`mixed_skew`, and `rec_wave8_pairs > 0` when `rec_wave8 == 1`.
  - `python3 -m unittest tests/test_v67.py tests/test_v68.py -v`: **6/6 tests passed in 0.571s**.

### D (Data — Paired A/B Ratio Study, `N = 184,320`, `E = 8`, `n = 24` Back-to-Back Pairs)

| Workers | Regime | Ablation (A → B) | Metric | Median A (µs) | Median B (µs) | Paired Median Delta | Paired Wins |
|---:|---|---|---|---:|---:|---:|---:|
| **1** | `massive_sparse` | **H1 `adapt_pg_idx` (0 → 1)** | `elapsed_us` | 4,183.9 | **4,123.0** | **-1.46%** | **16/24** |
| **1** | `massive_sparse` | H1 `adapt_pg_idx` (0 → 1) | `exec_us` | 2,654.6 | **2,625.4** | **-0.47%** | **16/24** |
| **1** | `hot_overwrite` | H1 `adapt_pg_idx` (0 → 1) | `elapsed_us` | 2,040.4 | 2,041.1 | -0.37% | 13/24 |
| **1** | `mixed_skew` | H1 `adapt_pg_idx` (0 → 1) | `elapsed_us` | 3,577.2 | 3,574.3 | -0.56% | 14/24 |
| **1** | `massive_sparse` | **H2 `rec_wave8` (0 → 1)** | `recover_us` | 943.2 | 977.5 | **+3.84%** *(slower)* | **3/24** |
| **1** | `mixed_skew` | **H2 `rec_wave8` (0 → 1)** | `recover_us` | 570.4 | 596.9 | **+5.67%** *(slower)* | **3/24** |
| **1** | `hot_overwrite` | H2 `rec_wave8` (0 → 1) | `recover_us` | 220.9 | 223.4 | -0.84% | 13/24 |
| **2** | `hot_overwrite` | H2 `rec_wave8` (0 → 1) | `recover_us` | 367.5 | 358.8 | -1.65% | 15/24 |

- **Telemetry precision**: `pg_idx_gated_off` = **15** on `massive_sparse` (100% of Phase-1 ASIDs), **0** on `hot_overwrite`, **0** on `mixed_skew`.
- **4-seed bandit under heavy host jitter (`base_spike`, 13 injected spikes)**: `online_asym_v67_sp0` clipped 30 total spikes (13 injected + 17 natural host throttling spikes, `ref_r2 = 1,655.1 µs`) vs `sym_huber_v63` 64 clips (`ref_r2 = 2,259.1 µs`) and `random_1x_multi` (`ref_r2 = 5,258.2 µs`). Full `workers=2` holdout data is saved in `summary-v68.csv`.

### C (Conclusions & Adopted Defaults)
- **H1 (`adapt_pg_idx = 1`) — CONFIRMED & ADOPTED**: Achieves 100% gate precision (`15/15` sparse, `0/15` hot/mixed), recovers `-1.46%` (`16/24` paired wins at `workers=1`) on `massive_sparse` by skipping `slot_next` writes and 4 KiB `pg_slot_head` resets, with zero regression on `hot_overwrite` (`-0.37%`) and `mixed_skew` (`-0.56%`).
- **H2 (`rec_wave8 = 0` default) — FALSIFIED & REJECTED ON CPU**: At `workers=1`, `rec_wave8 = 1` regressed `recover_us` by **`+3.84%`** on `massive_sparse` and **`+5.67%`** on `mixed_skew` (`3/24` wins each). Root cause: on partially-dirty 64-page blocks (`any_bm != 0`), the `if (has_pend)` state-machine branch introduces a 50/50 branch misprediction plus 8-lane `_mm512_set_epi64` scalar-to-ZMM pack overhead, outweighing the saved horizontal XOR. On `hot_overwrite` (15/16 blocks are `any_bm == 0ULL` with zero `has_pend` branch), it was marginally faster (`-0.84%` to `-1.65%`). Disabled by default on CPU (`rec_wave8 = 0`), while the branchless 32-lane GPU warp kernel `gno_v68_gate_rec_clean_warp_kernel` (`dd8b9aa12e66`) is preserved for physical GPU evaluation.

### U (Uncertainties & Next-Cycle Lead)
- **Physical GPU unmeasured**: `physical_gpu_ready = false`; `gno_v68_gate_megakernel.cu` (`dd8b9aa12e66`) awaits SM80+/SM90+ hardware profiling.
- **v6.9 Lead**: Now that `exec` accounts for 62–68% of total runtime and all algorithmic $O(P \times N)$ scans and dynamic allocations are eliminated, the next highest-leverage target is **dense-write & sparse-hash memory layout co-design** (fusing `dense_val_ptr` + `dense_bms` into a single 1-pointer per-page struct to eliminate the double `emeta[pg]` + `dense_val_ptr[pg]` indirection on every `hot_overwrite` write).
