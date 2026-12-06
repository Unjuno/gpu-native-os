# GPU-Native OS v6.6 (`GNO-SPEC16`): Compile-Time Specialized `vec8` Read Hashing, Zero-Malloc Flat IPC Ring & Pruned Paired-Anchor Control-Variate Bandit

> **Honest Scope Disclosure**: All timing measurements in this directory are **CPU-emulated** (`physical_gpu_ready = false` in this sandbox; Linux x86_64 host with AVX-512DQ). No physical GPU timings are claimed or extrapolated. The companion SM80+/SM90+ CUDA megakernel (`gno_v66_spec16_megakernel.cu`) is an unexecuted architectural specification pending physical GPU hardware validation.

---

## 1. Hypotheses (`H`)

Built on top of v6.5 (`GNO-UNION16`, PR #63), v6.6 tests three falsifiable hypotheses targeting the remaining regressions, heap allocations, and bandit variance bottlenecks observed in v6.5:

- **H1 (`read_hash_mode = 2` `adaptive_spec` + single-compute hoisted `sbit`)**:
  - In v6.5, unconditionally enabling 8-wide AVX-512DQ execution read hashing (`read_hash_mode = 1`) improved `massive_sparse` (`-4.16%`) but regressed `hot_overwrite` (`+2.55%`) because dense ASIDs do not benefit from batched read-hash staging.
  - v6.6 introduces compile-time specialized `const int vec_rhash` kernels (`read_hash_mode`: `0 = off`, `1 = always`, `2 = adaptive_spec`), binding `vec_rhash = use_union` in Phase 1 and `0` in Phase 0, together with single-compute hoisted sector-bit indexing (`sbit`) inside `pa66_read_with_parent_impl`.
  - **Prediction**: `read_hash_mode = 2` activates `vec_rhash` on `15/15` Phase-1 ASIDs in `massive_sparse`, `0/15` in `hot_overwrite`, and `9/15` in `mixed_skew`, eliminating the v6.5 dense-regime penalty while preserving `massive_sparse` throughput.

- **H2 (`ipc_ring_mode = 1` `flat_pool` zero-malloc steady-state path)**:
  - v6.5 still performed `45` per-run `malloc`/`free` calls for linked IPC ring chunks (`ipc_ring_mode = 0`).
  - v6.6 adds a persistent 64B-aligned contiguous `Spec16FlatRing` (`GNO_SPEC16_IPC_INIT_CAP = 2048`) and persistent `cap_slabs[1..5]` (`4096` entries) inside `GnoSpec16Pool`.
  - **Prediction**: `ipc_malloc_calls` drops from `45 -> 0` and `ckpt_malloc_calls == 0` in steady state across all 3 regimes, reducing latency and tail jitter with zero semantic divergence.

- **H3 (`mm_nig_ts_anchor_cv_v66` pruned `|X|=108`, `d_qr=8` paired-anchor control-variate bandit)**:
  - Post-hoc analysis of `experiments/v65/multiseed-v65.csv` (`n = 38` unique held-out configs) showed that `filter_gran = 2` dominated `1` (`5,786.3` vs `6,549.7 us`, `-11.7%`) and `hash_fn = 0` dominated `1`/`2` (`5,623.4` vs `6,103.2` / `6,526.8 us`, `-8%` to `-14%`).
  - v6.6 prunes those dominated dimensions (`|X|: 648 -> 108`, `d_qr: 11 -> 8` RMS-normalized thin-QR basis with `orth_err < 1e-12`, `kappa2 = 1.0`) and pairs each candidate run with an alternating-order anchor `c_anchor = (bw=16, lf=80, step=0, prom=16, skew=12)` to form clipped log-ratio rewards `y_t = clip(-log(lat(c_t)/lat(c_anchor)), -0.5, 0.5)` canceling multiplicative CFS throttling.
  - **Prediction**: Across `S = 10` paired seeds (`4101..4110`) on held-out OOD `massive_sparse` (`N = 184,320`), `mm_nig_ts_anchor_cv_v66` (`B = 16` pairs = `32` runs/regime) outperforms run-matched `mm_nig_ts_raw_v66` (`B = 32`), `random_v66` (`B = 32`), and v6.5 control `mm_nig_ts_iso_qr_v65` (`|X| = 648`, `B = 18`).

---

## 2. Testbed & Verification (`T`)

- **Host**: `Linux-6.12.105+-x86_64-with-glibc2.36`, `physical_gpu_ready = false`.
- **Single-Active-Pool Discipline**: All native evaluations run inside a single persistent `GnoV66NativeKernel` thread pool (no concurrent dual-pool spin-wait thrashing); the `posix_pipe_criu` sweep runs isolated before native interleaved rounds.
- **3-Tier ISA Compile Verification (`-Wall -Wextra -Werror`)**:
  - ASan + UBSan (`-O2 -march=native -fsanitize=address,undefined`): **PASS**
  - AVX2 fallback (`-O2 -mno-avx512f -mavx2`): **PASS**
  - Scalar fallback (`-O2 -mno-avx2`): **PASS**
- **Bit-Exact Scalar Oracle**: `36/36` checks (`3` regimes × `2` seeds × `3` `read_hash_mode` × `2` `ipc_ring_mode`) matched the independent pure-Python scalar oracle (`eval_spec16_python_oracle`) with `0` mismatches on `read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `fault_cnt`, and `cap_fault_cnt`.
- **Unit & Invariant Tests**: `PYTHONPATH=. python3 -m unittest tests/test_v66.py -v` -> **3/3 OK** (`orth_err = 6.661e-16`, `kappa2 = 1.000000`).
- **Source Artifacts (SHA-256 prefixes)**:
  - `experiments/v66/v66_kernel.c`: `c0acdb5d1b4b`
  - `experiments/v66/kernel_abi_v66.h`: `c99eb4254a3a`
  - `experiments/v66/gno_v66_spec16_megakernel.cu`: `2f2172f0ec36`

---

## 3. Data & Verdicts (`D`)

### 3.1 Kernel Ablation (`measurements-v66.csv`, `N = 184,320`, `E = 8`, `14` paired samples/candidate)

| Regime | `posix_pipe_criu` (us) | `v66_rh0_ipc0` (us) | `v66_rh1_ipc0` (v6.5 equiv, us) | `v66_rh2_ipc0` (H1, us) | `v66_rh2_ipc1` (H1+H2, us) | Speedup vs POSIX | `rh2_ipc1` vs `v65equiv` (95% CI, Wilcoxon `p`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `0: mixed_skew` | `21,362.1` | `4,755.3` | `4,958.2` | `4,813.9` | `4,780.8` | `4.47x` | **`-5.18%`** `[-14.08%, -1.96%]`, `13/14` wins, **`p = 0.0085`** (**PASS**) |
| `1: massive_sparse` | `117,171.7` | `5,102.9` | `5,137.5` | `5,127.8` | `5,163.5` | `22.69x` | `+0.55%` `[-1.68%, +1.74%]`, `6/14` wins, `p = 0.855` (**NEUTRAL / PRESERVED**) |
| `2: hot_overwrite` | `2,006.0` | `2,547.9` | `2,444.8` | `2,388.9` | `2,337.5` | `0.86x` | `-3.63%` `[-9.78%, -2.13%]`, `11/14` wins, `p = 0.217` (**DIRECTIONAL PASS**) |

**Isolated Telemetry & Sub-Ablations**:
- **H1 Gating Invariant (`asid_vec_rhash_p1 == asid_union_enabled_p1`)**: **PASS** (`9/15` on `mixed_skew`, `15/15` on `massive_sparse`, `0/15` on `hot_overwrite`). Isolated H1 (`rh2_ipc0` vs `rh1_ipc0`): `-3.41%` (`11/14` wins, CI `[-7.21%, -0.15%]`, `p = 0.173`) on `mixed_skew`, `-2.16%` (`10/14` wins, `p = 0.583`) on `hot_overwrite`, `+0.29%` (`p = 0.391`) on `massive_sparse`.
- **H2 Zero-Malloc Invariant (`ipc_ring_mode = 1` vs `0`)**: **PASS** (`ipc_malloc_calls: 45 -> 0`, `ckpt_malloc_calls = 0` across all 3 regimes). Isolated H2 latency (`rh2_ipc1` vs `rh2_ipc0`): `-1.81%` (`10/14` wins, `p = 0.173`) on `mixed_skew`, `-1.61%` (`10/14` wins, `p = 0.091`) on `hot_overwrite`, `-0.30%` (`7/14` wins, `p = 0.715`) on `massive_sparse`. Combined H1+H2 is additive and statistically significant on `mixed_skew` (`-5.18%`, `p = 0.0085`).

### 3.2 4-Arm `S = 10` Held-Out OOD Bandit Causal Study (`multiseed-v66.csv`, `massive_sparse`, `N = 184,320`)

| Arm | Grid / Basis / Budget | OOD `med_log` vs Anchor | OOD IQR (`log`) | OOD Median (`us`) | Median `sigma_eta` | `anchor_cv_v66` vs Arm (95% CI, Wins, Wilcoxon `p`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `mm_nig_ts_anchor_cv_v66` | `\|X\|=108`, `d_qr=8`, `B=16` pairs (`32` runs) | `+0.0019` | `0.0426` | `4,729.2` | `0.1247` | *(reference)* |
| `mm_nig_ts_raw_v66` | `\|X\|=108`, `d_qr=8`, `B=32` single-shot | `+0.0159` | `0.0448` | `4,811.3` | `0.1187` | `-2.07%` `[-0.0377, +0.0230]`, `6/10` wins, `p = 0.492` (**UNCERTAIN**) |
| `random_v66` | `\|X\|=108`, `B=32` uniform random | `+0.0529` | `0.1454` | `4,905.8` | `0.1448` | **`-4.05%`** `[-0.1283, -0.0131]`, `8/10` wins, **`p = 0.0098`** (**PASS**) |
| `mm_nig_ts_iso_qr_v65` | `\|X\|=648`, `d_qr=11`, `B=18` single-shot | `+0.1209` | `0.1462` | `5,414.7` | `0.1605` | **`-7.34%`** `[-0.1695, -0.0161]`, `9/10` wins, **`p = 0.0137`** (**PASS**) |

---

## 4. Competing Hypotheses & Negative/Nuanced Findings (`C`)

1. **Pruning vs. Control-Variate Attribution in H3**: Both pruned `|X|=108` NIG-TS arms (`anchor_cv_v66` and `raw_v66`) reduced OOD IQR by **3.4x** (`0.146 -> 0.043–0.045`) compared to `random_v66` and `iso_qr_v65`. Against `raw_v66` at matched `32`-run budget, `anchor_cv_v66` showed only a directional `-2.07%` median edge (`6/10` wins, `p = 0.492`). Thus, **search-space pruning (`filter_gran=2, hash_fn=0`) + `d_qr=8` QR geometry** is the dominant causal driver of the `-7.34%` (`p = 0.0137`) improvement over v6.5; paired anchor-CV helps modestly but sacrifices half the unique candidate evaluations (`16` vs `32`).
2. **Dense-Regime Trade-Off for Bandits**: In the full 3-regime benchmark, `win_anchor_cv_v66` (`bw=16, lf=85, step=0, prom=32, skew=16`) achieved the best held-out `massive_sparse` median (`5,109.3 us`, `22.93x` vs POSIX, `-10.9%` vs `win_iso_qr_v65` at `5,731.6 us`), but ran slower on `hot_overwrite` (`2,622.3 us`) than the balanced anchor default `v66_rh2_ipc1` (`2,337.5 us`).
3. **POSIX Baseline on `hot_overwrite`**: As in prior versions, `posix_pipe_criu` (`2,006.0 us`) remains faster than the emulated transactional kernel (`2,337.5 us`, `0.86x`) on tiny hot-overwrite footprints where POSIX page-cache overwrites avoid hash-table transactional logging overhead.

---

## 5. Uncertainties & Next Steps (`U`)

- **Physical GPU Validation (`physical_gpu_ready = false`)**: `gno_v66_spec16_megakernel.cu` specifies the `<bool kUseUnion, bool kVecHash>` SM80+/SM90+ warp-cooperative kernels and flat-ring IPC layout, but requires an actual NVIDIA GPU (`nvcc` + hardware profiler) to measure warp divergence, L1/shared-memory bank conflicts, and PCIe/host-free dispatch latency.
- **v6.7 Candidate Direction**:
  - Combine `mm_nig_ts_raw_v66` (all `32` budget runs on unique candidates) with an **interleaved periodic anchor probe** (e.g. every 4th step instead of every 2nd step) to capture CFS drift cancellation while preserving `24–26` unique candidate evaluations.
  - Explore compaction-threshold tuning (`rho_thresh_pct`) on `mixed_skew` to cut `recover_us` without regressing `massive_sparse`.
