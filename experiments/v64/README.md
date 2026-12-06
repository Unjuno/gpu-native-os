# GPU-Native OS v6.4 (`GNO-PIPE`) — Coalesced Union Sector Read Filter, Lookahead Prefetch Ablation & Asymmetric Robust Scale-Invariant Bandit

## Overview

`experiments/v64` builds directly on `v6.3` (`GNO-WAVE`) to target the dominant remaining bottleneck identified in v6.3 profiling: the `exec` phase accounted for **65%–70%** of end-to-end runtime (`massive_sparse`: 65.2%, `hot_overwrite`: 69.8%, `mixed_skew`: 64.6%).

We formulate and test three falsifiable hypotheses (`H1`, `H2`, `H3`) under paired, interleaved holdout evaluation (`N = 184,320`, `E = 8`, 2 seeds × 7 repeats = `n = 14`/candidate) with 100% bit-exact verification against both an independent pure-Python scalar oracle and unmodified `v6.3`.

> **Hardware Honesty (`physical_gpu_ready = false`)**: All timed runs execute on a 2-vCPU Linux x86_64 host (`Intel Xeon Platinum 8481C`, Sapphire Rapids, AVX-512DQ, shared 48 KiB L1d / 2 MiB L2 / 105 MiB L3). No physical GPU is attached; `gno_v64_pipe_megakernel.cu` (`sha256[:12] = dc4c3840f5ae`) is an SM80+/SM90+ CUDA artifact for downstream hardware profiling and is never conflated with CPU-emulated timings.

---

## Hypotheses (`H`)

- **H1 (`union_filter ∈ {0, 1}`) — Coalesced 8 KiB L1d Union Sector Read Filter**:
  Maintain a single 8 KiB (`1024 × uint64_t`) `union_sector_bm[pg]` per arena coalescing child (`pa`) and parent (`parent_pa`) dense/sparse sector occupancy bits. On the read fast-path (`pa64_read_union_s64`), a single bitmap load and bit-test `(union_sector_bm[pg] & (1ULL << sec)) == 0` bypasses all child/parent metadata branches and reads directly from `root_pages_flat[key]`.
  *Prediction*: Reduces `exec_us` on read-heavy / sparse workloads (`massive_sparse`, `mixed_skew`) while adding negligible write-side maintenance on `hot_overwrite`.
- **H2 (`pf_root ∈ {0, 1}`) — Hoisted Lookahead Software Prefetch**:
  Compile-time hoisted `dist = 8` lookahead `__builtin_prefetch(&w->root_pages_flat[nkey], 0, 1)` on upcoming read ops in the 4B SoA `kops[]` stream.
  *Prediction*: Hides L2/L3 read latency on `massive_sparse` without regressing `hot_overwrite`.
- **H3 (`asym_robust_si_v64`) — Median-of-3 Baseline + Asymmetric Upper-Tail-Only Huber Clipping (`e > +0.60`)**:
  Addresses v6.3's partially falsified H3 (where a single-run VM spike on `init_base` caused symmetric `|e| > 0.25` to trigger false negative-tail clips). Uses a median-of-3 baseline per training regime and clips only positive residuals (`e > +0.60`), evaluated at exact 432,000-op parity (`24 × 18,000`) under `clean`, `spike15` (`15% × 5.0×`), and `base_spike` (`3.0×` on `init_base` + `15% × 5.0×`).

---

## Test Protocol (`T`)

- **Correctness**:
  - `gcc -O2 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined` clean compilation (`0` warnings/errors).
  - `python3 -m unittest tests/test_v63.py tests/test_v64.py -v` (6/6 passed in `0.741s`): bit-exact match on `read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `committed_writes`, `aborted_writes`, `fault_cnt`, `cap_fault_cnt` across all 3 regimes and all 4 `(union_filter × pf_root)` ablations vs pure-Python scalar oracle and unmodified `v6.3` (at `N = 9,600` and `N = 36,864`).
- **Performance & Search**:
  - `python3 -m experiments.v64.experiment`: paired interleaved holdout (`N = 184,320`, `E = 8`, `n = 14`/candidate) across POSIX, unmodified `v6.3`, all 4 `(union_filter × pf_root)` ablations, and 12 bandit candidates (4 methods × 3 noise protocols).
  - Raw logs persisted in `measurements-v64.csv` (756 rows) and `search-v64.csv` (576 rows).

---

## Data (`D`)

### 1. Isolated 2×2 Kernel Ablation (`N = 184,320`, `E = 8`, `n = 14`/cand, P50 µs)

| Candidate | `massive_sparse` (OOD) P50 (IQR) | vs POSIX | vs v6.3 | `hot_overwrite` P50 (IQR) | vs v6.3 | `mixed_skew` P50 (IQR) | vs v6.3 | Union Fast-Hits (sparse / mixed / hot) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 109,401.94 (2,123.1) | 1.00× | 0.03× | 2,443.02 (77.7) | 0.61× | 25,871.31 (596.1) | 0.11× | 0 / 0 / 0 |
| `v63_wave1_soa1_lf70` (unmodified) | 3,028.62 (178.4) | 36.12× | 1.00× | 1,498.34 (35.2) | 1.00× | 2,822.84 (95.5) | 1.00× | 0 / 0 / 0 |
| `v64_uf0_pf0_lf70` | 2,664.55 (117.4) | 41.06× | 1.14× | 1,446.61 (30.1) | 1.04× | 2,597.06 (165.0) | 1.09× | 0 / 0 / 0 |
| **`v64_uf1_pf0_lf70` (adopted default)** | **2,598.77 (184.5)** | **42.10×** | **1.17×** | **1,484.86 (45.0)** | **1.01×** | **2,559.12 (106.9)** | **1.10×** | **74,868 / 41,390 / 3,181** |
| `v64_uf0_pf1_lf70` (H2 rejected) | 2,841.56 (142.1) | 38.50× | 1.07× | 1,924.02 (82.6) | 0.78× | 2,911.38 (354.3) | 0.97× | 0 / 0 / 0 |
| `v64_uf1_pf1_lf70` (H2 rejected) | 2,821.10 (144.3) | 38.78× | 1.07× | 1,940.89 (31.0) | 0.77× | 2,893.71 (90.0) | 0.98× | 74,868 / 41,390 / 3,181 |

Phase breakdown on `massive_sparse` (`v63` → `v64_uf1_pf0`): `exec` `1,947.0 → 1,639.1 µs` (`-15.8%`), `ipc` `365.9 → 306.0 µs`, `ckpt` `155.0 → 101.4 µs`, `recover` `571.9 → 557.2 µs`.

### 2. Controlled Bandit Comparison (`432,000`-op parity/seed, `union_filter=1, pf_root=0`)

| Protocol & Method | Injected Spikes | Clips | `base_r2` (µs) | `massive_sparse` P50 (µs) | `hot_overwrite` P50 (µs) | `mixed_skew` P50 (µs) |
|---|---:|---:|---:|---:|---:|---:|
| `clean` — `si_compact_v61` | 0 | 0 | 381.4 | 2,839.98 | **1,425.51** | 2,639.87 |
| `clean` — `sym_huber_v63` (`\|e\|>0.25`) | 0 | 0 | 364.9 | **2,723.82** | 1,433.51 | **2,461.42** |
| `clean` — `asym_robust_si_v64` (`e>+0.60`, m3) | 0 | 0 | 369.2 | 2,976.71 | 1,510.66 | 2,590.97 |
| `clean` — `random_1x_multi` | 0 | 0 | 377.0 | 2,785.72 | 1,498.86 | 2,650.93 |
| `spike15` — `si_compact_v61` | 7 | 0 | 371.2 | 2,906.26 | 1,541.78 | 2,722.27 |
| `spike15` — `sym_huber_v63` | 7 | 9 | 380.3 | 2,815.37 | **1,440.68** | 2,600.01 |
| `spike15` — `asym_robust_si_v64` | 7 | **7** | 379.9 | **2,630.97** | 1,486.95 | **2,503.54** |
| `spike15` — `random_1x_multi` | 7 | 0 | 407.3 | 2,752.31 | 1,543.54 | 2,671.05 |
| `base_spike` — `si_compact_v61` | 9 | 0 | 1,015.0 | 2,942.93 | **1,468.66** | 2,712.10 |
| `base_spike` — `sym_huber_v63` | 9 | **25** (16 false) | 1,128.2 | 3,172.47 | 1,472.38 | 2,934.56 |
| `base_spike` — `asym_robust_si_v64` | 9 | **7** (0 false) | 772.1 | **2,775.34** | 2,002.21 | 2,947.22 |
| `base_spike` — `random_1x_multi` | 9 | 0 | 1,248.5 | 2,897.65 | 1,603.06 | **2,632.56** |

---

## Conclusions (`C`)

1. **H1 (`union_filter = 1`) — Adopted**: Consistently reduces `exec_us` on read-heavy workloads (`massive_sparse`: `1.17×` vs v6.3 / `42.10×` vs POSIX; `mixed_skew`: `1.10×` vs v6.3 / `10.11×` vs POSIX) while remaining faster than unmodified v6.3 on `hot_overwrite` (`1.01×` vs v6.3, with a small `+2.6%` write-maintenance delta vs `uf=0` where only 3,181 fast-hits occur).
2. **H2 (`pf_root = 1`) — Falsified & Rejected (`pf_root = 0` default)**: Unconditional software prefetch of `root_pages_flat[nkey]` regressed all 3 regimes (`-7.9%` sparse, `-23.5%` hot_overwrite, `-11.6%` mixed_skew) because the 4 MiB flat root table already fits in Sapphire Rapids' 105 MiB L3 (and L2 for hot sets), so prefetch instructions waste front-end µops and fill-buffer slots. Retained as an ablation flag for reproducibility.
3. **H3 (`asym_robust_si_v64`) — Partially Confirmed**: Completely eliminated false negative-tail clipping (`7/7` exact clips on `spike15`; `7` vs `25` clips on `base_spike`) and won OOD `massive_sparse` under both `spike15` (`2,630.97 µs`) and `base_spike` (`2,775.34 µs`), plus `mixed_skew` under `spike15` (`2,503.54 µs`). However, spending 4 of 24 fixed-budget runs on upfront `init_base_m3` reduced unique explored configs (9 vs 11), hurting `clean` performance, and double-spiking within `init_base_m3` still shifted `base_r2` on one seed.

---

## Uncertainties & Next Steps (`U`)

- **Physical GPU validation**: `gno_v64_pipe_megakernel.cu` (`s_union_bm[1024]` in per-CTA 8 KiB shared memory) has not been compiled with `nvcc` or profiled on physical SM80+/SM90+ hardware (`physical_gpu_ready = false`).
- **Budget-neutral baseline robustness (v6.5 candidate)**: Replace upfront `init_base_m3` (which costs 4 runs) with a zero-overhead **online running-median reference** over observed latencies, combined with asymmetric upper-tail clipping (`e > +0.60`), to preserve full 11-config exploration on clean runs while remaining immune to `init_base` spikes.
- **Adaptive `union_filter` gating**: On write-dominated epochs (`hot_overwrite`), dynamically skipping union-bitmap updates when read-to-write ratio is low could capture both `uf=1`'s sparse win and `uf=0`'s `-2.6%` hot-write edge.
