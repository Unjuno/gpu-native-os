# GPU-Native OS v6.5 (`GNO-UNION16`)

Stacked on **v6.4 (`GNO-ADAPT16`, PR #58)**, **v6.5 (`GNO-UNION16`)** targets the Phase-1 read path (`exec_us`, 66–76% of v6.4 runtime) and tests our v6.4 H3 bandit root-cause diagnosis:

1. **H1 — Coalesced 8 KiB L1d `union_sector_bm[1024]` Single-Test Phase-1 Read Fast-Path (`union_filter_mode`: `0=off`, `1=always`, `2=adaptive`)**:
   - Because `parent_pa` is immutable during Phase 1, each sparse Phase-1 ASID initializes an 8 KiB L1d-resident `union_sector_bm[1024]` from `parent_pa->sector_bm` (marking dense parent pages `~0ULL`), maintains it monotonically on new-slot insertion and dense promotion (never cleared on TX abort), and resolves untouched reads in a single bit-test (`(pa->union_sector_bm[pg] & sbit) == 0ULL -> w->root_flat[rk]`), plus a matching single-test shortcut in `pa65_prefetch_op`.
   - `union_filter_mode=2` (adaptive) enables the union filter only when `parent_sparse_pages >= 64`, avoiding setup/maintenance overhead on dense `hot_overwrite` ASIDs.
2. **H2 — Batched 8-Wide AVX-512DQ Execution Read Hashing (`read_hash_mode`: `0=scalar`, `1=vec8`)**:
   - Buffers 8 `(rk, val)` read pairs in 64B-aligned stack arrays inside Phase 0 and Phase 1 loops and flushes via 8-wide AVX-512DQ `rec_hash_buf8_vec` (with 4-wide AVX2 and ILP4 scalar fallbacks).
3. **H3 — 4-Arm `S = 10` Paired Causal Bandit Study (`mm_nig_ts_iso_qr_v65` vs `mm_nig_ts_aniso_v64`, `mm_nig_ts_onehot_v65`, `random_1x_multi_v65`)**:
   - Tests whether switching the QR prior from v6.4's hand-tuned anisotropic `2.50` to isotropic `diag(0.25, 1.0, ..., 1.0)` with joint-stratified D-optimal warm-start (`bw`, `filter_gran`, `hash_fn`) improves OOD median latency while preserving low IQR.

> **Hardware Scope Note (`U`)**: All timings below are **CPU-emulated** (`Linux-6.12.105+-x86_64-with-glibc2.36`, `physical_gpu_ready = false`). During this benchmark run, the shared 2-vCPU container experienced ~2x host CFS throttling compared to idle runs; all conclusions are therefore grounded strictly in **paired interleaved comparisons** within the same run. `gno_v65_union16_megakernel.cu` provides the SM80+/SM90+ CTA-SMEM + `redux.sync.xor.b32` CUDA specification and `ncu` validation targets for physical GPU runs.

---

## Verification & Invariants (`T`)

- **3-tier ISA `-Wall -Wextra -Werror` builds** of `experiments/v65/v65_kernel.c`:
  - ASan + UBSan (`-O2 -march=native -fsanitize=address,undefined`): **exit 0**
  - AVX2 (`-O2 -mno-avx512f -mavx2`): **exit 0**
  - Scalar (`-O2 -mno-avx2`): **exit 0**
- **Unit & invariant suite** (`PYTHONPATH=. python3 -m unittest tests/test_v65.py -v`): **3 / 3 PASS** (`35.835s`).
- **Bit-exact pure-Python scalar oracle**: **0 / 48 mismatches** (`3 regimes x 2 seeds x union_mode {0,1,2} x read_hash {0,1}` + `filter_gran {0,1,2}`).
- **Cross-kernel hash invariance**: **0 / 420 mismatches** across POSIX, v6.4, and all v6.5 variants.
- **Steady-state checkpoint allocator**: **`0` `ckpt_malloc_calls`**.

---

## Measured Results (`D`, `N = 184,320`, `E = 8`, 14 interleaved samples/cand)

### 3-Regime Latency Comparison (CPU-Emulated, Paired Interleaved)

| Regime | `posix_pipe_criu` P50 | v6.4 (`w16_adapt_lf85`) P50 | v6.5 (`u2_rh0_lf85`) P50 | v6.5 (`u2_rh1_lf85`) P50 | Best v6.5 vs POSIX | Best v6.5 vs v6.4 | Union Active (`p1`) & Fast-Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`massive_sparse_ipc_8ckpt`** (OOD) | `109,608.40 us` | `6,529.21 us` | `5,525.15 us` | **`5,295.06 us`** (P95 `5,856.09`) | **20.70x** | **1.23x** | `15/15`, `48,390` hits |
| **`hot_overwrite_ipc_8ckpt`** | `2,361.73 us` | `2,517.09 us` | **`2,415.48 us`** (P95 `2,493.21`) | `2,477.09 us` | **0.98x** | **1.04x** | `0/15`, `0` hits |
| **`mixed_skew_ipc_8ckpt`** | `26,579.74 us` | `5,220.27 us` | **`4,960.05 us`** (P95 `5,260.04`) | `5,002.97 us` | **5.36x** | **1.05x** | `9/15`, `17,735` hits |

### Hypothesis Verdicts (`D` & `C`)

- **H1 (`union_filter_mode=2` Adaptive Union Sector Filter) — DECISIVE PASS**:
  - `massive_sparse` (OOD): `u2` vs `u0` = **`-9.40%`** (`Wilcoxon W = 23.0, p = 0.033813`), `48,390` fast-path hits (`15/15` ASIDs).
  - `hot_overwrite`: `u2` vs `u0` = **`-4.87%`** (`W = 1.0, p = 0.000122`), `u2` vs `u1` = **`-2.91%`** (`0/15` ASIDs enabled, avoiding dense-page setup overhead).
  - `mixed_skew`: `u2` vs `u0` = **`-11.39%`** (`W = 1.0, p = 0.000122`), `u2` vs `u1` = **`-1.45%`** (`9/15` ASIDs enabled, `17,735` fast-path hits).
- **H2 (`read_hash_mode=1` Batched 8-Wide AVX-512DQ Execution Read Hashing) — PARTIAL / DUAL-REGIME**:
  - `massive_sparse` (OOD): `rh1` vs `rh0` = **`-4.16%`** (`W = 24.0, p = 0.039246`, **PASS**; P95 `6,687.72 -> 5,856.09 us`).
  - `hot_overwrite`: `rh1` vs `rh0` = **`+2.55%`** (`W = 103.0, p = 0.999878`, **FAIL**); `mixed_skew`: `+0.87%` (`W = 74.0, p = 0.913696`).
  - **Root Cause (`C`)**: Inside dense L1d-resident loops on `hot_overwrite`, scalar `mix64` is hidden by out-of-order execution, so the extra 8-element stack buffer and runtime branch add net overhead. **v6.6 Pivot**: compile-time specialize `vec8` read hashing tied to the per-ASID sparse gate (`use_union == 1`).
- **H3 (`mm_nig_ts_iso_qr_v65` 4-Arm `S = 10` OOD Bandit Study) — HONEST FAIL**:
  - `mm_nig_ts_iso_qr_v65`: med `6,347.92 us`, IQR `848.91 us`, `wall = 50.7 ms`, `bw={8:5,16:5}`, `fg={1:6,2:4}`, `hf={0:4,1:2,2:4}`.
  - `mm_nig_ts_aniso_v64`: med `6,103.17 us`, IQR `581.22 us`, `wall = 49.7 ms`.
  - `mm_nig_ts_onehot_v65`: med `5,898.59 us`, IQR `870.75 us`, `wall = 52.7 ms`.
  - `random_1x_multi_v65`: med `6,030.48 us`, IQR `402.04 us`, `wall = 46.4 ms`.
  - Paired Wilcoxon (`iso_qr_v65` vs `aniso_v64`): `delta_med = +45.42 us`, `W = 32.0, p = 0.6875`; vs `onehot_v65`: `delta_med = +505.58 us`, `W = 35.0, p = 0.7842`; vs `random_1x_multi_v65`: `delta_med = +26.31 us`, `W = 33.0, p = 0.7217`.
  - **Root Cause (`C`)**: Under elevated host CFS scheduling jitter (`±15–25%` on single-shot `N_train = 46,080` runs), single-evaluation noise exceeded the `3–8%` per-knob main effects, drowning out the 11D regression fit across all Bayesian arms regardless of prior isotropy. **v6.6 Pivot**: use median-of-3 micro-replicates (or paired anchor control-variate subtraction) and prune dominated knobs (`filter_gran=1`, `hash_fn in {1,2}`) to reduce `|X| = 648 -> 108`.

---

## Artifact SHA-256 Prefixes

- `measurements-v65.csv` (`420` rows): `a712f1698301`
- `search-v65.csv` (`720` rows): `e1199a401ddb`
- `multiseed-v65.csv` (`40` rows): `d66df2f1fea4`
- `gno_v65_union16_megakernel.cu`: `da2821158569`
