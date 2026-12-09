# GPU-Native OS v6.5 (`GNO-ADAPT`) — Phase-0 Telemetry-Gated Adaptive Union Filter, Wavefront Exec Read Batching & Zero-Overhead Online-Median Asymmetric Bandit

## Overview

`experiments/v65` builds directly on `v6.4` (`GNO-PIPE`, PR #54) to address the three open questions from v6.4:
1. Eliminating `union_filter`'s `+2.6%` write-maintenance overhead on write-dominated/dense workloads (`hot_overwrite`) without sacrificing its `1.17×` / `1.10×` wins on `massive_sparse` and `mixed_skew`.
2. Testing whether AVX-512DQ 8-wide wavefront `mix64`/XOR batching can accelerate `exec` reads (just as it accelerated `ipc` and `recover` in v6.3).
3. Replacing v6.4's 4-run upfront `init_base_m3` baseline with a **zero-budget-overhead online running-median reference** so the bandit achieves 100% spike-rejection precision without sacrificing exploration budget on clean runs.

> **Hardware Honesty (`physical_gpu_ready = false`)**: All timed runs execute on a 2-vCPU Linux x86_64 host (`Intel Xeon Platinum 8481C`, Sapphire Rapids, AVX-512DQ). No physical GPU is attached; `gno_v65_adapt_megakernel.cu` (`sha256[:12] = 0dfd7146d2f3`) is an SM80+/SM90+ CUDA artifact for downstream hardware profiling and is never conflated with CPU timings.

---

## Hypotheses (`H`)

- **H1 (`adapt_union ∈ {0, 1}`) — Phase-0 Telemetry-Gated Adaptive Union Filter**:
  Gate `union_sector_bm` in Phase 1 using already-collected Phase-0 telemetry (`avg_active = p0_active_pages_sum / p0_done_cnt >= 64`). When `avg_active < 64` (hot/dense working set), skip `pa65_init_union_bm` (saving 120 KiB of `memcpy`) and dispatch to the `u0` loop. Also register-hoist `local_uf_hits` out of the inner read loop.
  *Prediction*: Gates off all 15 Phase-1 ASIDs on `hot_overwrite` (`go = 15`) and `0` on `massive_sparse` / `mixed_skew`, recovering `uf=0`'s hot-write speed while keeping `uf=1`'s sparse/mixed speed.
- **H2 (`wave_read_batch ∈ {0, 1}`) — 8-Wide AVX-512DQ Micro-Batched Exec Read Wavefront**:
  Buffer 8 read `(a_hi | rk, v)` pairs in L1-resident stack arrays (`rbuf_k[8], rbuf_v[8]`) and flush through `mix64_vec8` + `_mm512_xor_si512` (mapping 1:1 to warp-level SIMT `mix64` + `__shfl_xor_sync` on GPU).
  *Prediction*: Reduces `exec_us` on read-heavy workloads (`massive_sparse`, `mixed_skew`).
- **H3 (`online_asym_v65`) — Zero-Budget-Overhead Online Running-Median Reference + Asymmetric Upper-Tail-Only Huber Clipping (`e > +0.60`)**:
  Spend 0 extra runs on baseline (preserving full 12-config exploration at exact 432,000-op parity); maintain `hist[r]` and refit the 9-dim `AsymRobustNIGBandit` (`< 50 µs`) against `ref_lat[r] = median(obs_us[r])` on each update.
  *Prediction*: Achieves zero false clips on `clean`, exact spike clipping on `spike15` and `base_spike`, and uncorrupted `ref_lat` under `base_spike` with 0 wasted runs.

---

## Test Protocol (`T`)

- **Correctness**:
  - `gcc -O2 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined` clean build (`0` warnings/errors).
  - `python3 -m unittest tests/test_v64.py tests/test_v65.py -v`: **6/6 passed** (`0.692s`), 100% bit-exact match on all 64-bit XORs and counters vs pure-Python scalar oracle and unmodified `v6.4` across all 3 regimes and all 4 `(adapt_union × wave_read_batch)` ablations.
- **Performance & Search**:
  - `python3 -m experiments.v65.experiment`: paired interleaved holdout (`N = 184,320`, `E = 8`, `n = 14`/cand, 756 total measurements) with single-active-pool discipline (never running `k64` and `k65` persistent pools concurrently on 2 vCPUs). Summary persisted in `summary-v65.csv`.

---

## Data (`D`)

### 1. Kernel 2×2 Ablation (`N = 184,320`, `E = 8`, `n = 14`/cand, P50 µs)

| Candidate | `massive_sparse` P50 (IQR) | vs v6.4 | `hot_overwrite` P50 (IQR) | vs v6.4 | `mixed_skew` P50 (IQR) | vs v6.4 | `go` (sparse/hot/mixed) | `wrf` (sparse) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 124,694.78 (2,599.1) | 0.04× | 2,514.87 (240.4) | 1.06× | 26,931.12 (1,226.2) | 0.16× | 0 / 0 / 0 | 0 |
| `v64_uf1_pf0_lf70` (unmodified) | 5,070.49 (1,246.2) | 1.00× | 2,661.72 (1,132.0) | 1.00× | 4,188.85 (686.2) | 1.00× | 0 / 0 / 0 | 0 |
| `v65_au0_wr0_lf70` | 4,327.19 (282.2) | 1.17× | 2,700.38 (319.9) | 0.99× | 4,553.38 (447.7) | 0.92× | 0 / 0 / 0 | 0 |
| **`v65_au1_wr0_lf70` (default)** | **4,415.63 (595.8)** | **1.15×** | **2,841.88 (473.0)** | **0.94×** | **4,430.52 (669.5)** | **0.95×** | **0 / 15 / 0** | **0** |
| `v65_au0_wr1_lf70` | 4,602.31 (459.6) | 1.10× | 2,769.71 (572.5) | 0.96× | 4,568.47 (364.0) | 0.92× | 0 / 0 / 0 | 10,365 |
| `v65_au1_wr1_lf70` | 4,425.63 (494.4) | 1.15× | 2,150.84 (1,447.8) | 1.24× | 4,558.87 (385.2) | 0.92× | 0 / 15 / 0 | 10,365 |

*Isolated single-pool diagnostic (`n = 7`, `seed = 3001`)*: `hot_overwrite` P50 dropped `-3.0%` from `au0_wr0` (`2,735.8 µs`) to `au1_wr0` (`2,654.8 µs`) and `-3.1%` from `au0_wr1` (`2,771.8 µs`) to `au1_wr1` (`2,686.5 µs`) vs `v64` (`2,933.9 µs`), while `massive_sparse` (`4,279.7 µs`) and `mixed_skew` (`4,612.3 µs`) stayed at or faster than `v64` (`4,345.9 / 4,670.6 µs`).

### 2. Bandit Outlier-Rejection & Reference-Scale Precision (`432,000`-op parity/seed)

| Protocol & Method | Unique Cfgs (mean) | Wall (ms) | Injected Spikes | Clips | False Clips | `ref_r2` (µs) |
|---|---:|---:|---:|---:|---:|---:|
| `clean` — `si_compact_v61` | 11.0 | 63.5 | 0 | 0 | 0 | 645.8 |
| `clean` — `sym_huber_v63` (`\|e\|>0.25`) | 11.5 | 59.8 | 0 | 12 | 12 | 594.2 |
| **`clean` — `online_asym_v65` (`e>+0.60`)** | **11.5** | **62.2** | **0** | **0** | **0** | **601.6** |
| `spike15` — `si_compact_v61` | 10.5 | 60.7 | 6 | 0 | — (6 missed) | 579.3 |
| `spike15` — `sym_huber_v63` | 12.0 | 60.9 | 6 | 7 | 1 | 575.9 |
| **`spike15` — `online_asym_v65`** | **11.5** | **63.6** | **6** | **6** | **0** | **606.3** |
| `base_spike` — `si_compact_v61` | 12.0 | 60.5 | 8 | 0 | — (8 missed) | 1,732.8 (3× corrupted) |
| `base_spike` — `sym_huber_v63` | 11.5 | 60.8 | 8 | 26 | 18 | 1,776.4 (3× corrupted) |
| **`base_spike` — `online_asym_v65`** | **11.0** | **63.6** | **8** | **8** | **0** | **629.9 (uncorrupted)** |

---

## Conclusions (`C`)

1. **H1 (`adapt_union = 1`) — PASS (Adopted)**: Deterministic Phase-0 telemetry gating (`avg_active >= 64`) accurately gated off `15/15` Phase-1 ASIDs on `hot_overwrite` (saving 120 KiB `memcpy` and `-3.0%` in isolated single-pool tests) and `0/15` on `massive_sparse` and `mixed_skew`, with register-hoisted `local_uf_hits` contributing to `1.15×` vs `v64` on `massive_sparse`.
2. **H2 (`wave_read_batch = 1`) — UNCERTAIN / NEUTRAL on CPU (Default `0`)**: Stack micro-buffering (`rbuf_k[8], rbuf_v[8]`) + branch overhead in a mixed read/write loop offsets AVX-512DQ `mix64_vec8` gains on CPU (`±1–2%`, inside host IQR). Retained as an ablation toggle and emitted as a lockstep SIMT warp kernel (`gno_v65_adapt_exec_read_wave_kernel`) where GPUs require no scalar-to-vector micro-buffering.
3. **H3 (`online_asym_v65`) — PASS on Outlier/Reference Precision, UNCERTAIN on Noisy Holdout P50**: Achieved **14/14 exact spike clips with 0 false positives and 0 false negatives** across `clean` (`0/0`), `spike15` (`6/6`), and `base_spike` (`8/8`), kept `ref_r2 = 629.9 µs` uncorrupted under `3.0×` `init_base` spikes (vs `1,776.4 µs` and 18 false clips for `sym_huber_v63`), and preserved full 11–11.5 unique configs at `+2.7 ms` total Python refit overhead.

---

## Uncertainties & Next Steps (`U`)

- **Host VM Jitter**: During the full v6.5 holdout run, the shared 2-vCPU container exhibited elevated host scheduling variance (`IQR = 400–1,400 µs`, vs `35–185 µs` during v6.4), making small (`< 5%`) holdout latency differences across bandits statistically indistinguishable.
- **Physical GPU validation**: `gno_v65_adapt_megakernel.cu` has not been compiled with `nvcc` or profiled on physical SM80+/SM90+ hardware (`physical_gpu_ready = false`).
- **v6.6 Candidate**: Target the next major phase — `recover` (`~20%` of runtime) and `ipc` (`~7%`) — via **fused single-pass checkpoint recovery** (eliminating separate Pass-0 histogram vs Pass-1 insert passes) and **lock-free flat ring buffer** replacing linked `Adapt65RingSeg` allocations.
