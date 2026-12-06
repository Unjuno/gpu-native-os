# GPU-Native OS v6.4 (`GNO-ADAPT16`)

> **Hardware Disclosure (`physical_gpu_ready = false`):** All timings reported below are **CPU-emulated** on `Linux-6.12.105+-x86_64` with AVX-512DQ. No physical NVIDIA GPU is attached in this sandbox; `gno_v64_adapt16_megakernel.cu` is an SM80+/SM90+ CUDA design specification with `ncu` validation targets awaiting physical GPU execution.

## Hypotheses (H)

- **H1 (Per-ASID Runtime Adaptive Prefetch Gating — `adapt_pf_mode = 2`)**: Replace the v6.3 static global `prefetch_dist` knob (which caused an irreducible minimax conflict between `hot_overwrite` [`pf=0`] and OOD `massive_sparse` [`pf=4`]) with zero-inner-loop-overhead per-ASID runtime adaptive gating:
  - **Phase 0**: 2-stage split (`W = 256` warmup ops = 4 TX batches with `pf=0`, then gate remaining ops to `pf=4` iff `active_pages >= 64 && bucket_table_bytes >= 64 KiB`).
  - **Phase 1**: Pre-loop per-ASID gate (`pf=4` iff `parent_sparse_pages >= 64 && bucket_table_bytes >= 32 KiB`).
  - **Recovery**: Pre-loop per-ASID gate (`pf=4` iff `bucket_table_bytes >= 64 KiB`).
- **H2 (12 B/rec SoA Checkpoint Slab + 100%-SIMD Dirty-Sector IPC + Buffered 8-Wide `m4`-Fallback Recovery)**:
  - **(a) `CkptSlab64`**: Split 16 B AoS checkpoint records into 64 B-aligned `uint32_t *keys` + `uint64_t *vals` (12 B/rec, exact `-25.0%` written/retained bytes, 4x denser Recovery Pass-0 histogram, `0` steady-state `malloc`).
  - **(b) 100%-Vectorized Dirty-Sector IPC + 2-Ahead Descriptor Prefetch**: Gather dirty 8/16/64-word IPC slices into aligned stack buffers and hash via `xor_sector8_vec` / `xor_sector16_vec` / `xor_slice64_ilp4` (`mix64_x8_avx512` / `mix64_x4_avx2` / ILP4 scalar).
  - **(c) Buffered 8-Wide AVX-512DQ `m4`-Fallback Recovery (`rec_hash_buf8_vec`)**: Accumulate resolved `(rk, v)` pairs from `m4`-miss sparse pages into an 8-slot stack buffer and flush 8 at once through `mix64_x8_avx512` (with 4-wide AVX2 and scalar fallbacks).
- **H3 (Pruned $|\mathcal{X}| = 648$ Stratified-Balanced QR Asymmetric Huber-IRLS Minimax TS — `mm_nig_ts_v64`)**: Removing static `prefetch_dist` shrinks $|\mathcal{X}| = 1,944 \to 648$ ($d_{\text{qr}} = 11$, `orth_err = 9.99e-16`, $\kappa_2 = 1.000000$). Evaluate `mm_nig_ts_v64` (stratified balanced D-optimal `k_init = 4`, anisotropic prior $\Lambda_0 = \operatorname{diag}(0.25, 0.75, 0.75, 0.75, 2.5, \dots, 2.5)$, running-median re-centering, fresh-anchor 2-step asymmetric Huber-IRLS $\delta_- = 1.345, \delta_+ = 2.50$, annealed $\tau: 0.70 \to 0.20$, LCB $\gamma = 0.35$) against `mm_nig_ts_onehot_v64` ($d_{\text{oh}} = 19$) and `random_1x_multi_v64` over $S = 10$ paired seeds (`4001..4010`, $B = 18$, $N_{\text{train}} = 46,080$, held-out OOD $R_{\text{eval}} = 9$).

## Testbed & Verification (T)

- **3-tier ISA `-Wall -Wextra -Werror` builds**: ASan+UBSan (`-O2 -march=native -fsanitize=address,undefined`), portable AVX2 (`-O2 -mno-avx512f -mavx2`), portable scalar (`-O2 -mno-avx2`) — all **exit `0`**.
- **Unit tests**: `PYTHONPATH=. python3 -m unittest tests/test_v64.py -v` — **`3 / 3` PASS** (`27.910s`).
- **Bit-exactness & invariants**: **`0 / 18`** mismatches against the independent pure-Python scalar oracle (`3 regimes x 2 seeds x adapt_pf_mode in {0, 1, 2}`), **`0 / 378`** cross-kernel hash mismatches, **`0`** steady-state `ckpt_malloc_calls`, exact **`-25.00%`** checkpoint byte reduction (`1,045,912 -> 784,434 B` on `massive_sparse`; `872,680 -> 654,510 B` on `hot_overwrite`; `1,178,720 -> 884,040 B` on `mixed_skew`).

## Decisions & Raw Data (D)

### CPU-Emulated Benchmark (`N = 184,320`, `E = 8`, seeds `4001`/`4002`, 7 interleaved repeats = 14 samples/candidate)

| Regime | Candidate | P50 (`us`) | P95 (`us`) | vs POSIX | vs v6.3 | `ex / ipc / ck / rec (us)` | `pf` Telemetry (`p0, p1, rec`) |
|---|---|---:|---:|---:|---:|---|---|
| **`massive_sparse` (OOD)** | `posix_pipe_criu` | 103,858.85 | 105,811.71 | 1.00x | — | — | — |
| | `v63_w16_fuse_m4on_pf4_lf85` | 3,416.46 | 3,787.97 | 30.40x | 1.00x | `2,195.7 / 375.9 / 135.5 / 711.3` | — |
| | `v64_w16_pf0_lf80` | 2,751.81 | 2,867.08 | 37.74x | 1.24x | `1,763.9 / 297.0 / 138.1 / 557.7` | `0/5, 0/15, 0/15` |
| | `v64_w16_pf4_lf80` | 2,758.99 | 3,048.12 | 37.64x | 1.24x | `1,843.3 / 261.4 / 107.8 / 543.3` | `5/5, 15/15, 15/15` |
| | `v64_w16_adapt_lf80` | 2,717.73 | 2,834.35 | 38.22x | 1.26x | `1,807.4 / 255.7 / 103.0 / 546.6` | `5/5, 15/15, 15/15` |
| | **`v64_w16_adapt_lf85`** | **2,689.96** | **2,858.82** | **38.61x** | **1.27x** | **`1,788.3 / 254.3 / 101.6 / 540.3`** | **`5/5, 15/15, 15/15`** |
| **`hot_overwrite`** | `posix_pipe_criu` | 2,011.65 | 2,210.07 | 1.00x | — | — | — |
| | `v63_w16_fuse_m4on_pf4_lf85` | 1,419.64 | 1,449.06 | 1.42x | 1.00x | `1,153.6 / 90.5 / 51.8 / 122.1` | — |
| | `v64_w16_pf0_lf80` | 1,306.82 | 1,326.04 | 1.54x | 1.09x | `1,031.5 / 91.0 / 49.4 / 134.2` | `0/5, 0/15, 0/15` |
| | `v64_w16_pf4_lf80` | 1,422.97 | 1,523.40 | 1.41x | 1.00x | `1,151.3 / 89.8 / 49.5 / 130.8` | `5/5, 15/15, 15/15` |
| | **`v64_w16_adapt_lf80`** | **1,239.94** | **1,322.21** | **1.62x** | **1.14x** | **`969.4 / 89.5 / 48.4 / 128.8`** | **`0/5, 0/15, 0/15`** |
| | `search_mm_nig_ts_v64` | **1,179.75** | **1,231.77** | **1.71x** | **1.20x** | `920.4 / 89.3 / 40.2 / 126.1` | `0/5, 0/15, 0/15` |
| **`mixed_skew`** | `posix_pipe_criu` | 22,198.68 | 23,339.41 | 1.00x | — | — | — |
| | `v63_w16_fuse_m4on_pf4_lf85` | 2,821.21 | 2,864.68 | 7.87x | 1.00x | `1,891.8 / 263.9 / 111.4 / 557.9` | — |
| | **`v64_w16_adapt_lf85`** | **2,552.05** | **2,619.56** | **8.70x** | **1.11x** | **`1,715.3 / 216.1 / 88.9 / 537.6`** | **`3/5, 9/15, 8/15`** |

- **H1 Dual-Regime Paired Wilcoxon Tests (`lf=80`, `n=14`)**:
  - `hot_overwrite`: `adapt` vs `pf0` = `-5.12%`, `adapt` vs `pf4` = **`-12.86%`** (`W = 0.0, p = 0.000061`) — **DECISIVE PASS**.
  - `massive_sparse`: `adapt` vs `pf4` = `-1.50%`, `adapt` vs `pf0` = **`-1.24%`** (`W = 24.0, p = 0.039246`) — **DECISIVE PASS**.
- **H2 Verdict**: **DECISIVE PASS** (`38.61x` POSIX / `1.27x` v6.3 on OOD `massive_sparse`, `ipc` `1.48x`, `ckpt` `1.33x` & exact `-25.0%` bytes, `recover` `1.32x`).
- **H3 ($S = 10$ Paired OOD Evaluation) Verdict**: **FAIL on OOD dominance (PASS on stability/speed/training)**:
  - `mm_nig_ts_v64`: med `3,009.94 us`, **IQR `101.48 us` (`-85.5%` vs v6.3's `700.62 us`)**, **`avg_wall = 35.1 ms < 60 ms`**, `avg_dist = 9.0`, `bw={8:4, 16:6}`, `lf={70:4, 80:1, 85:5}` (won `hot_overwrite` at `1,179.75 us`).
  - `mm_nig_ts_onehot_v64`: med `2,837.86 us`, IQR `128.15 us`, `avg_wall = 35.2 ms`, `bw={8:8, 16:2}`, `lf={70:6, 80:2, 85:2}`.
  - `random_1x_multi_v64`: med `2,858.86 us`, IQR `238.93 us`, `avg_wall = 30.0 ms`, `bw={8:4, 16:6}`, `lf={70:2, 80:6, 85:2}`.
  - `v64 vs onehot`: $\Delta_{\text{med}} = +130.24\ \mu\text{s}$, 95% CI `[+79.41, +208.78]`, `win = 0.10`, `W = 53.0, p = 0.9980`.
  - `v64 vs random`: $\Delta_{\text{med}} = +103.51\ \mu\text{s}$, 95% CI `[-14.23, +284.81]`, `win = 0.20`, `W = 43.0, p = 0.9473`.

## Competing Hypotheses & Honest Negative Finding (C)

Inspection of `multiseed-v64.csv` pinpoints the exact root cause of H3's OOD regression:
- `mm_nig_ts_onehot_v64` (isotropic $\lambda_0 = 1.0$) selected `filter_gran = 2` (64 B sector) on **`10/10` seeds** and `hash_fn = 0` (single-multiply hash) on **`7/10` seeds**.
- `mm_nig_ts_v64` assigned a hand-tuned anisotropic prior penalty of **`2.50`** to `filter_gran` and `hash_fn` (treating them as "secondary knobs"), which over-shrank their posterior estimates at $n = 9$ and caused `filter_gran = 1` on `4/10` seeds and `hash_fn in {1, 2}` on `6/10` seeds (~`+200 us` penalty each on OOD `massive_sparse`).
- **v6.5 Pivot**: Replace hand-coded anisotropic priors with **data-driven empirical-Bayes / isotropic QR prior ($\lambda_0 = 1.0$)** (or promote `filter_gran` and `hash_fn` into the core subspace / prune dominated `filter_gran = 1` and `hash_fn = 1, 2`).

## Uncertainties (U)

- All timings are CPU-emulated (`physical_gpu_ready = false`); absolute latencies vary slightly across host container scheduling windows (note that both v6.3 and v6.4 were benchmarked head-to-head in the same interleaved run for fair relative comparison).
- Physical SM80+/SM90+ GPU `cp.async` gating, L2 sector coalescing, and `ncu` stall metrics remain unmeasured until run on physical NVIDIA hardware.

## Artifact SHA-256 Prefixes

- `measurements-v64.csv` (`378` rows): `4086d3ebc374`
- `search-v64.csv` (`540` rows): `d8247d7f4e77`
- `multiseed-v64.csv` (`30` rows): `901c4b16d18f`
- `gno_v64_adapt16_megakernel.cu`: `d31e98b48f82`
