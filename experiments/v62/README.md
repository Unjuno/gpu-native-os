# GPU-Native OS v6.2 (`GNO-VEC16`): AVX-512DQ 8-Wide `mix64`, Zero-Malloc `CkptSlab62`, Dual-Arena Prefetch & Calibrated Bandit

Stacked on **v6.1 (`GNO-PIPE16`, PR #38)** (`research/v61-pipe16-simd16-bandit`).

> **Hardware Caveat (`physical_gpu_ready = false`)**: All measurements in this experiment were executed on a 2-core Intel Xeon 6985P-C (`x86_64`, AVX-512F/VL/BW/DQ/VPOPCNTDQ, AVX2, BMI2) using CPU emulation (`gcc 12.2.0`, Python `3.11.2`, NumPy `2.1.3`). No physical GPU timings, HBM bandwidth, SM occupancy, or power/energy values are fabricated. `gno_v62_vec16_megakernel.cu` is provided with explicit `ncu` validation gates for physical SM80+/SM90+ hardware.

---

## First-Principles Bottleneck Analysis (from v6.1)

Stage breakdown of v6.1 (`v61_w16_avx512_pf4_lf80`, `N = 184,320`):
- `massive_sparse`: `exec` 57.1% (`3,869 us`), `recover` 21.9% (`1,487 us`), `ipc` 17.9% (`1,213 us`), `ckpt` 3.7% (`253 us`).
- `mixed_skew`: `exec` 60.3%, `recover` 21.1%, `ipc` 14.3%, `ckpt` 4.1%.
- `hot_overwrite`: `exec` 64.6%, `recover` 22.7%, `ipc` 8.5%, `ckpt` 3.0%.

v6.2 (`GNO-VEC16`) targets all four stages while maintaining **100% bit-exactness** against the independent scalar Python oracle and full ASID state reconstruction during recovery:

1. **3-Tier Vectorized `mix64` (`AVX-512DQ` 8-wide `_mm512_mullo_epi64` / `AVX2` 4-wide `mullo_epi64_avx2` / scalar)**:
   - Vectorizes 64-word clean IPC slices (`xor_slice64_ilp4`), 8-word & 16-word clean IPC sectors (`xor_sector8_vec`, `xor_sector16_vec`), and batched 2-page (8-word) recovery verification (`rec_verify_page4_x2_vec`) with `root_pages` lookahead prefetch.
2. **Zero-Malloc Per-ASID Persistent Checkpoint Slab (`CkptSlab62`)**:
   - Eliminates ~120 per-checkpoint `malloc/free` calls per run via 64B-aligned persistent bump slabs inside `GnoVec16Pool`, verified to achieve **0 steady-state `malloc` calls**.
3. **Bitmap-Gated Dual-Arena Prefetch (`parent_pf_mode in {0, 1}`) & Dense-Aware Recovery Prefetch**:
   - Evaluates whether gating Phase-1 read prefetches by `pa->sector_bm` / `parent_pa->sector_bm` (plus write `PREFETCHW` on `val`) improves P50 and P95 latency without regressing `hot_overwrite`.
4. **Calibrated Early-Pruning Structured Bandit (`mm_nig_ts_v62`, $d = 13$, $|\mathcal{X}| = 3,888$)**:
   - Tightened NIG prior (`a0 = 2.5, b0 = 0.005`), active-only orthogonal contrast for `parent_pf_mode` (`col12 orth_err = 0.00e+00`), epistemic minimax lower-bound pruning (`z_obs = 0.35, z_pred = 1.0, eps_min = 0.005`), and fast vectorized BLAS GEMV + O(trials * d) warm-start.

---

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1 (Vectorized `mix64` + Zero-Malloc `CkptSlab62`)**: Achieve >= 1.10x P50 speedup over v6.1 on OOD `massive_sparse` and `mixed_skew`, >= 1.35x speedup on `ipc_us`, >= 1.80x speedup on `ckpt_us`, and `0` steady-state `ckpt_malloc_calls`.
  - **H2 (`hot_overwrite` Non-Regression)**: Maintain >= 1.00x P50 parity vs v6.1 on `hot_overwrite_ipc_8ckpt`.
  - **H3 (Bandit Early Pruning & Transfer)**: Reduce bandit wall-clock overhead vs v6.1 (`101.6 ms`), achieve `avg_distinct >= 11.0` in `B = 18`, and beat one-hot and random on OOD `massive_sparse` and `mixed_skew`.
- **T (Testbed & Sample Size)**:
  - Holdout: `N = 184,320`, `E = 8`, seeds `3001` & `3002`, 7 interleaved repeats (forward/reverse alternation) = 14 samples/candidate across 10 candidates x 3 regimes (`420` rows in `measurements-v62.csv`).
  - Search: `B = 18` evaluations (`N_train = 46,080` on `mixed_skew` and `hot_overwrite`, strictly OOD holdout on `massive_sparse`), 2 seeds x 3 methods (`108` rows in `search-v62.csv`).
  - Correctness: `0 / 6` pure-Python oracle mismatches (`N = 3,840`), `0 / 420` cross-kernel holdout mismatches, `3 / 3` unit tests PASS, and 3-tier ISA `-Werror` compilation (ASan+UBSan, AVX2, scalar).
- **D (Verdicts)**:
  - **H1**: **DECISIVE PASS** — `v62_w16_vec_pf4_ppf0_lf80` achieves **`1.14x` v6.1** (`22.56x` POSIX) on OOD `massive_sparse` (`5,929.31 us` vs `6,788.41 us`), **`1.11x` v6.1** on `mixed_skew` (`4,673.73 us` vs `5,182.58 us`), **`1.49x` faster `ipc_us`** (`1,203.0 -> 806.4 us`), **`1.97x` faster `ckpt_us`** (`288.5 -> 146.1 us`), and **`0` steady-state `ckpt_malloc_calls`**.
  - **H2**: **DECISIVE PASS** — `hot_overwrite` improves across all v6.2 configs: `1.06x` v6.1 (`1,800.79 us` for `pf0_ppf0`), `1.04x` (`1,835.91 us` for `pf4_ppf0`), `1.02x` (`1,871.63 us` for `pf4_ppf1`).
  - **H3**: **UNCERTAIN / PARTIAL** — Wall-clock overhead dropped (`101.6 ms -> 76.2 ms` at 46k/46k; `55.2 ms` at 24k/46k), col-12 orthogonality is exact (`0.00e+00`), and `mm_nig_ts_v62` beat v6.1 on all 3 regimes (`1.10x` sparse, `1.05x` mixed, `1.02x` hot) and beat one-hot on OOD sparse (`6,179.7` vs `6,246.9 us`). However, `avg_distinct` reached `9.5` (below the `11.0` target) and 2-seed random luck (`5,971.5 us` sparse) outperformed `mm_nig_ts_v62` on the expanded 3,888-config space.
- **C (Honest Negative Findings & Competing Explanations)**:
  - `parent_pf_mode=1` tightened P95 on OOD `massive_sparse` (`6,250.9 us` vs `6,733.7 us` for `ppf0`), but did not improve P50 (`5,971.7` vs `5,929.3 us`) due to extra bitmap-load overhead inside `pa62_prefetch_op`. `ppf0` is retained as the default on CPU emulation.
  - Including the near-neutral `parent_pf_mode` knob doubled `|X|` (`1,944 -> 3,888`) while v6.2's `ipc`/`ckpt` speedups narrowed inter-config variance, limiting pruning rate at `B = 18`.
- **U (Uncertainties)**:
  - Shared-host CPU frequency scaling and L3 contention introduce ~3–6% run-to-run variance (mitigated by interleaved forward/reverse repeats and P50/P95 reporting).
  - Physical GPU behavior of `gno_v62_vec16_megakernel.cu` remains unmeasured until run on SM80+/SM90+ hardware.

---

## Holdout Results (`N = 184,320`, `E = 8`, 14 Samples/Candidate, CPU Emulation)

| Regime | Candidate | P50 (`us`) | P95 (`us`) | vs POSIX | vs v6.1 | `exec` | `ipc` | `ckpt` | `rec` | Overflows |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `massive_sparse` (OOD) | `posix_pipe_criu` | 133,792.61 | 137,125.7 | 1.00x | 0.05x | 54,111.6 | 1,365.6 | 77,347.3 | 931.0 | 0 |
| `massive_sparse` (OOD) | `v61_w16_avx512_pf4_lf80` | 6,788.41 | 7,290.9 | 19.71x | 1.00x | 3,889.8 | 1,203.0 | 288.5 | 1,487.9 | 157 |
| `massive_sparse` (OOD) | **`v62_w16_vec_pf4_ppf0_lf80`** | **5,929.31** | 6,733.7 | **22.56x** | **1.14x** | **3,611.9** | **806.4** | **146.1** | **1,391.7** | **157** |
| `massive_sparse` (OOD) | `v62_w16_vec_pf4_ppf1_lf80` | 5,971.69 | **6,250.9** | 22.40x | 1.14x | 3,635.3 | 802.6 | 141.6 | 1,409.3 | 157 |
| `massive_sparse` (OOD) | `search_mm_nig_ts_v62` | 6,179.73 | 6,603.0 | 21.65x | 1.10x | 3,575.9 | 1,000.0 | 150.5 | 1,479.6 | 970 |
| `hot_overwrite` | `v61_w16_avx512_pf4_lf80` | 1,907.37 | 2,337.6 | 1.95x | 1.00x | 1,261.6 | 171.6 | 72.8 | 392.0 | 0 |
| `hot_overwrite` | **`v62_w16_vec_pf0_ppf0_lf80`** | **1,800.79** | **1,897.4** | **2.07x** | **1.06x** | **1,183.6** | 164.7 | **58.0** | 409.2 | 0 |
| `hot_overwrite` | `v62_w16_vec_pf4_ppf0_lf80` | 1,835.91 | 1,910.9 | 2.03x | 1.04x | 1,233.6 | 159.6 | 57.7 | 394.0 | 0 |
| `hot_overwrite` | `search_mm_nig_ts_v62` | 1,865.30 | 2,001.4 | 1.99x | 1.02x | 1,222.6 | 162.3 | 53.5 | 413.8 | 0 |
| `mixed_skew` | `v61_w16_avx512_pf4_lf80` | 5,182.58 | 5,609.8 | 6.28x | 1.00x | 2,978.8 | 918.1 | 204.0 | 1,054.7 | 82 |
| `mixed_skew` | **`v62_w16_vec_pf4_ppf0_lf80`** | **4,673.73** | **5,095.9** | **6.97x** | **1.11x** | **2,845.6** | **662.4** | **110.3** | **1,034.6** | **82** |
| `mixed_skew` | `v62_w16_vec_pf4_ppf1_lf80` | 4,732.86 | 5,220.6 | 6.88x | 1.10x | 2,937.9 | 655.0 | 115.1 | 1,051.8 | 82 |
| `mixed_skew` | `search_mm_nig_ts_v62` | 4,918.55 | 5,440.4 | 6.62x | 1.05x | 2,880.7 | 828.7 | 102.3 | 1,084.1 | 551 |

---

## Verification & Artifacts

- **3-Tier ISA `-Werror` Builds**: ASan+UBSan (`-march=native`), portable AVX2 (`-mno-avx512f -mavx2`), portable scalar (`-mno-avx2`) -> all exit `0`.
- **Unit Tests**: `PYTHONPATH=. python3 -m unittest tests/test_v62.py -v` -> **3 / 3 PASS**.
- **Oracle & Cross-Kernel**: `0 / 6` pure-Python oracle mismatches; `0 / 420` cross-kernel holdout mismatches; `0` steady-state `ckpt_malloc_calls`.
- **SHA-256 Prefixes**:
  - `measurements-v62.csv`: `eb6922a22dc2` (`420` rows)
  - `search-v62.csv`: `0907fcaa6e21` (`108` rows)
  - `gno_v62_vec16_megakernel.cu`: `54f88348e50f`
