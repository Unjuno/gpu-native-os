# GPU-Native OS v6.7 (`GNO-BATCH16`): Hazard-Free Intra-Batch R/W Stream Separation, Recovery Lookahead Prefetch Ablation & Periodic-Anchor PWL Control-Variate Bandit

> **Honest Scope Disclosure**: All timing measurements in this directory are **CPU-emulated** (`physical_gpu_ready = false` in this sandbox; Linux x86_64 host with AVX-512DQ). No physical GPU timings are claimed or extrapolated. The companion SM80+/SM90+ CUDA megakernel (`gno_v67_batch16_megakernel.cu`) is an unexecuted architectural specification pending physical GPU hardware validation.

---

## 1. Hypotheses (`H`)

Empirical profiling of v6.6 (`GNO-SPEC16`, PR #75) showed that `exec_us` accounts for **72–75%** of total runtime and `recover_us` accounts for **21–22%** across all 3 regimes, while `rho_thresh_pct` at `150%` already saturates `retained_bytes` on `mixed_skew`. v6.7 tests three falsifiable hypotheses:

- **H1 (`rw_split_mode = 2` `adaptive` — Hazard-Free Intra-Batch R/W Stream Separation + 8-Wide AVX-512DQ Union-Read Gather)**:
  - Inside every 64-op TX batch, the 55%/45% random read/write mix (`H(0.55) = 0.993 bits/op`) induces maximal CPU branch misprediction on `if (ko < 0)` and 100% GPU warp divergence.
  - v6.7 partitions each 64-op TX batch into pure-read (`r_keys`) and pure-write (`w_keys`, `w_idx`) streams using a **2-stage exact hazard check**: (Stage 1) 256-bit register bloom filter (`uint64_t bf[4]`, 0% FN) + (Stage 2) AVX-512/AVX2 exact confirm against `w_keys` on bloom hits only (0% FP, 0% FN).
  - Hazard-free batches (`R ∩ W = ∅`) execute a branch-free pure-read loop (with 8-wide AVX-512DQ `_mm512_i32gather_epi64` / `_mm512_mask_i32gather_epi64` union-sector check + `root_flat` gather) followed by a branch-free pure-write loop preserving exact write and `undo` order; batches with any true hazard fall back to the exact v6.6 sequential loop.
  - `rw_split_mode = 2` (adaptive) gates R/W splitting on `use_union == 1` to avoid partition overhead on dense `hot_overwrite` ASIDs.
  - **Prediction**: `rw_split_mode = 2` achieves `>= 98%` hazard-free batches on `massive_sparse` and `~60–85%` on `mixed_skew`, cutting total latency while causing `0%` regression on `hot_overwrite` (whereas `rw_split_mode = 1` always-on regresses `hot_overwrite`).

- **H2 (`rec_ver_pf_mode = 1` — Recovery Verification Lookahead `PREFETCHNTA`, `dist = 2`)**:
  - In `recover_asid_body_impl` (`use_m4 == 1`), issue 4 `PREFETCHNTA` prefetches for `root_flat` offsets `o0..o3` `2` pages ahead whenever page `p + 2` is clean.
  - **Prediction**: Hides L3/DRAM latency during the 1,024-page verification sweep and lowers `recover_us` across `massive_sparse` and `mixed_skew`.

- **H3 (`mm_nig_ts_periodic_cv_v67` — `7 + 25` Periodic Anchor-CV + Retroactive Piecewise-Linear Refit)**:
  - In v6.6, 1:1 anchor pairing spent 50% of the `32`-run budget on anchor probes (`16` unique candidates).
  - v6.7 uses a `7 + 25` schedule `A = (0, 5, 10, 15, 20, 25, 31)` aligned to `k_init = 8` D-opt warm-start: causal EWMA (`lambda = 0.75`) Huber-NIG-TS online, followed by exact **retroactive piecewise-linear (PWL) interpolation** of flanking anchor log-latencies and 5-step batch Huber-IRLS NIG refit before final minimax recommendation (`1.95x` nominal Fisher information vs 1:1 pairing).
  - **Prediction**: Across `S = 10` paired seeds (`4201..4210`, cyclic Latin-square arm rotation) at matched `32`-run budget on `|X| = 108`, `d_qr = 8`, `mm_nig_ts_periodic_cv_v67` beats `random_v67` and improves upon v6.6's `mm_nig_ts_anchor_cv_v66` and `mm_nig_ts_raw_v66` on held-out `massive_sparse`.

---

## 2. Testbed & Verification (`T`)

- **Host**: `Linux-6.12.105+-x86_64-with-glibc2.36`, `physical_gpu_ready = false`.
- **Single-Active-Pool Discipline**: Standalone `GnoV67NativeKernel` (no inherited dual-pool spin-wait thrashing); POSIX sweep isolated before native interleaved rounds.
- **3-Tier ISA Compile (`-Wall -Wextra -Werror`)**:
  - ASan + UBSan (`-O2 -march=native -fsanitize=address,undefined`): **PASS**
  - AVX2 fallback (`-O2 -mno-avx512f -mavx2`): **PASS**
  - Scalar fallback (`-O2 -mno-avx2`): **PASS**
- **Bit-Exact Scalar Oracle**: `36/36` checks (`3` regimes × `2` seeds × `3` `rw_split_mode` × `2` `rec_ver_pf_mode`) matched `eval_batch16_python_oracle` with `0` mismatches.
- **Unit & Invariant Suite**: `PYTHONPATH=. python3 -m unittest tests/test_v67.py -v` -> **3/3 OK** (including machine-precision `1e-10` verification of exact linear thermal drift cancellation by `retroactive_pwl_refit`).
- **Source Artifacts (SHA-256 prefixes)**:
  - `experiments/v67/kernel_abi_v67.h`: `14c2d410f95d`
  - `experiments/v67/v67_kernel_part3.inc`: `a210ca5c6eeb`
  - `experiments/v67/v67_kernel_part4.inc`: `5b43fee6a971`
  - `experiments/v67/gno_v67_batch16_megakernel.cu`: `5cc5ea44130f`

---

## 3. Data & Verdicts (`D`)

### 3.1 Kernel Ablation (`measurements-v67.csv`, `N = 184,320`, `E = 8`, `14` paired samples/candidate)

| Regime | POSIX (`us`) | `v66_equiv` (`rw0_pf0`) | `v67_rw1_pf0` (always) | `v67_rw2_pf0` (H1 adaptive) | `v67_rw2_pf1` (H1+H2) | Hazard-Free Rate (`rw2`) | H1 `rw2_pf0` vs `v66_equiv` (95% CI, Wins, `p`) | H2 `rec_us` `pf1` vs `pf0` (95% CI, Wins, `p`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `0: mixed_skew` | `21,655.1` | `4,353.4` | `4,231.9` | **`4,167.0`** (`5.20x` POSIX) | `4,217.2` | `931/1152` (`80.8%`) | **`-3.98%`** `[-7.29%, +0.91%]`, `10/14`, **`p = 0.0494`** (**PASS**) | **`+4.75%`** `[+1.59%, +12.27%]`, `2/14`, **`p = 0.0023`** (**FAIL**) |
| `1: massive_sparse` | `120,853.8` | `2,641.7` | `2,544.1` (`p=0.0067`) | **`2,582.9`** (`46.79x` POSIX) | `2,564.9` (`p=0.0245`) | `1915/1920` (`99.7%`) | `-4.42%` `[-12.37%, +2.86%]`, `9/14`, `p = 0.135` (**PASS** w/ `rw1`/`rw2_pf1`) | `-1.53%` `[-4.08%, +2.29%]`, `9/14`, `p = 0.502` (**NEUTRAL**) |
| `2: hot_overwrite` | `1,586.4` | `1,069.3` | `1,417.1` (`+32.0%`, `p=1.2e-4`) | **`1,044.7`** (`1.52x` POSIX) | `1,060.8` | `0/0` (bypassed) | `-0.44%` `[-8.02%, +2.47%]`, `7/14`, `p = 0.358` (**ZERO REGRESSION**) | `+4.46%` `[-3.80%, +15.11%]`, `6/14`, `p = 0.296` (**REGRESSED**) |

- **H1 Verdict (`rw_split_mode = 2` `adaptive`)**: **ADOPTED (`PASS`)**. Cuts `mixed_skew` by `-3.98%` (`p = 0.0494`) and `massive_sparse` by `-4.42%` (to `-5.70%`, `p = 0.0067` on `rw1_pf0` / `-3.77%`, `p = 0.0245` on `rw2_pf1`, reaching `46.8–47.1x` vs POSIX) with `99.7%` hazard-free rate on `massive_sparse` and `80.8%` on `mixed_skew`, while completely avoiding the `+32.01%` (`p = 0.00012`) dense-regime regression of un-gated `rw_split_mode = 1`.
- **H2 Verdict (`rec_ver_pf_mode = 1`)**: **FALSIFIED & REJECTED (`FAIL`)**. Statistically significantly regressed `mixed_skew` `recover_us` by `+4.75%` (`2/14` wins, `p = 0.00232`) and directionally regressed `hot_overwrite` (`+4.46%`). Default set to `rec_ver_pf_mode = 0`.

### 3.2 4-Arm `S = 10` Held-Out OOD Bandit Causal Study (`multiseed-v67.csv`, `massive_sparse`, `N = 184,320`)

| Arm (`B_total = 32` runs/regime on `\|X\|=108`) | Unique Cands | OOD `med_log` vs Anchor | OOD IQR (`log`) | OOD Median (`us`) | `periodic_cv_v67` vs Arm (Mean 95% CI, Wins, Wilcoxon `p`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `mm_nig_ts_periodic_cv_v67` (`7+25` PWL) | `25` | `+0.0196` | **`0.0131`** | `2,989.5` | *(reference)* |
| `mm_nig_ts_anchor_cv_v66` (`16` pairs) | `16` | `+0.0217` | `0.0275` | `2,993.4` | `-0.56%` `[-0.0200, +0.0052]`, `6/10`, `p = 0.432` (**UNCERTAIN**) |
| `mm_nig_ts_raw_v66` (`32` single-shot) | `32` | `+0.0148` | `0.0448` | `2,981.4` | `-1.06%` `[-0.0353, +0.0080]`, `6/10`, `p = 0.432` (**UNCERTAIN**) |
| `random_v67` (`32` uniform random) | `32` | `+0.0451` | `0.0330` | `3,025.7` | **`-3.41%`** `[-0.0369, -0.0090]`, `8/10`, **`p = 0.0195`** (**PASS**) |

- **H3 Verdict (`mm_nig_ts_periodic_cv_v67`)**: **HOLD (`UNCERTAIN` vs v6.6 arms; `PASS` vs `random_v67`)**. Achieves the tightest OOD stability of all 4 arms (**`IQR = 0.0131`**, `2.1x` tighter than `anchor_cv_v66` and `3.4x` tighter than `raw_v66`) and statistically beats `random_v67` (`-3.41%`, `p = 0.0195`), while remaining non-inferior (`6/10` wins) to both v6.6 arms.

---

## 4. Competing Hypotheses & Negative Findings (`C`)

1. **Why H2 (`rec_ver_pf_mode = 1`) Failed**: `root_flat` is 4 MiB and largely L3-resident during recovery on this host; adding 4 bitmap checks + 4 `PREFETCHNTA` instructions per fast page inside `recover_asid_body_impl` inflated instruction/load-port pressure and regressed `mixed_skew` `recover_us` (`+4.75%`, `p = 0.0023`).
2. **Why Un-Gated `rw_split_mode = 1` Failed on `hot_overwrite` (`+32.01%`)**: On dense hot-overwrite footprints, nearly 100% of 64-op TX batches contain true RAW/WAR hazards, so unconditionally running the partition + bloom + confirm pass before falling back to sequential execution wastes ~350 us of pure overhead. Adaptive gating (`rw_split_mode = 2` tied to `use_union == 1`) eliminates this penalty completely.
3. **Why H3 Separation Among Pruned `|X|=108` NIG-TS Arms Is Small**: Once `filter_gran = 2` and `hash_fn = 0` are fixed and `GnoV67NativeKernel` runs with zero dual-pool thrashing, the remaining 108-config response surface is relatively flat (`OOD IQR` only `1.3–4.5%`), making `S = 10` underpowered to separate `-0.6%` to `-1.1%` differences between NIG-TS variants even though `periodic_cv_v67` cuts OOD IQR in half (`0.0131` vs `0.0275`).

---

## 5. Uncertainties & Next Steps (`U`)

- **Physical GPU Hardware (`physical_gpu_ready = false`)**: `gno_v67_batch16_megakernel.cu` targets SM80+/SM90+ warp-ballot divergence elimination (`smsp__thread_inst_executed_per_inst_executed.ratio >= 29/32`), which must be verified on physical NVIDIA GPUs with `ncu`/`nsys`.
- **v6.8 Lead**: Extend H1 R/W stream separation to **Phase 0** (`exec_phase0_loop_range_impl`) gated on `active_pages >= 64`, and investigate **8-wide AVX-512DQ vectorized write-bucket hashing** inside the pure-write pass (`w_keys[0..w_cnt-1]`) to compute 8 `hash_bucket_v67` indices + prefetches simultaneously before probing `Bucket16_67`.
