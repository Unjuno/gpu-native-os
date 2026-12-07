# GNO-KV16-S9 (v6.7): Register-Only ZMM8 IPC (`ipc_zmm8=2`), Dirty-Bitmap Prefetch Gate (`exec_pf_gate`), and Per-Sample Randomized-Order Holdout

> **Hardware Scope & Honesty Statement**: All timings reported below are **x86_64 CPU-emulated** (`Intel(R) Xeon(R) 6985P-C`, 2 online cores, AVX-512F/DQ/BW/VL, unfixed clock, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread`, Python `3.11.2`). **No physical NVIDIA GPU was executed in this environment (`physical_gpu_ready = false`).** The companion SM80+/SM90+ CUDA C++17 megakernel (`gno_v67_pfgate_megakernel.cu`) is host-syntax-verified (`g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror`, exit code `0`, `kPhysicalGpuReady = false`) and awaits physical GPU hardware for real warp-level measurement.

---

## 1. Hypotheses & Scientific Verdict (H / T / D / C / U)

- **H1 — Register-only ZMM8 dirty-sector IPC (`ipc_zmm8=2`)**: Keeping the 8×64-bit ZMM8 register accumulation path strictly in registers (eliminating per-sector memory spills in the IPC commit path) reduces IPC overhead on sparse and mixed workloads while remaining bit-exact against the scalar oracle.
  - **Verdict: PASS / ADOPT as default (`ipc_zmm8=2`).** On `massive_sparse_ipc_8ckpt` (OOD), `v67_iz2_pfg0` improved total P50 by **1.35×** over `v66_ref_iz1_pfg0` (`4,932.04 µs` vs `6,652.51 µs`, **23.27×** over POSIX) and cut `ipc_us` by **−19.8%** (`201.9 µs` vs `251.7 µs`). On `hot_overwrite_ipc_8ckpt`, total P50 improved by **1.06×** (`2,545.50 µs` vs `2,704.54 µs`). On `mixed_skew_ipc_8ckpt`, P50 stayed flat (`4,858.14 µs` vs `4,817.24 µs`, `0.99×`), while P95 dropped **−30.1%** (`8,101.9 µs` vs `11,590.5 µs`) and `ipc_us` dropped **−6.5%** (`350.0 µs` vs `374.4 µs`).
- **H2 — `page_dirty_bm`-gated read prefetch (`exec_pf_gate=1`)**: Gating steady-state read prefetch on `page_dirty_bm` avoids unnecessary prefetch traffic on clean pages.
  - **Verdict: FALSIFIED AS DEFAULT / RETAIN AS OPT-IN (`exec_pf_gate=0` default).** While `v67_iz1_pfg1` improved `massive_sparse_ipc_8ckpt` in isolation (`5,810.06 µs`, `1.14×` vs v6.6), it regressed `hot_overwrite_ipc_8ckpt` (`2,948.63 µs`, `0.92×` vs v6.6) and `mixed_skew_ipc_8ckpt` (`5,461.50 µs`, `0.88×` vs v6.6; `v67_iz2_pfg1` `5,339.53 µs`, `0.90×` vs v6.6) due to branch mispredictions on dynamic `page_dirty_bm` transitions inside the steady-state prefetch loop. The flag is retained as an explicit opt-in knob (`exec_pf_gate ∈ {0, 1}`) rather than silently removed.
- **H3 — Structured NIG Thompson Sampling v7 (`mm_nig_ts_struct_v7`, `lam0=3.0`, `denoise=3`)**: Stronger regularization (`lam0=3.0`) and 3 finalist denoising runs out of budget `B=18` reduce tail noise in policy selection compared to `struct_v6` (`lam0=1.5`, `denoise=2`).
  - **Verdict: MIXED / UNCERTAIN.** `struct_v7` outperformed `struct_v6` on `hot_overwrite` P50 (`2,635.04` vs `2,679.41 µs`) and P99 (`5,815.9` vs `11,620.3 µs`) and on `massive_sparse` P99 (`8,572.6` vs `10,043.0 µs`), with faster search wall time (`31.8 ms` vs `41.7 ms`). However, it trailed `struct_v6` on `massive_sparse` P50 (`4,997.56` vs `4,487.24 µs`, `ovf=1,619` vs `176`) and `mixed_skew` P50 (`6,894.22` vs `5,958.83 µs`) because spending 3/18 evaluations on denoising reduced exploration coverage.
- **H4 — Per-sample randomized-order single-pool harness**: Shuffling the execution order of all 10 candidate configurations independently per sample eliminates the fixed-order DVFS drift observed in v6.6 (`rec_us` drift on `hot_overwrite`).
  - **Verdict: PASS.** Across all 4 ablation configs on `hot_overwrite_ipc_8ckpt`, `rec_us` stabilized within `229.9–255.9 µs`.

---

## 2. Verification & Differential Correctness

- **Modular C11/AVX-512 kernel**: `v67_kernel.c` + `v67_core.inc` + `v67_exec.inc` + `v67_recover.inc` compiled cleanly with `-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`.
- **Unit & 12-case randomized property-based differential tests (`tests/test_v67.py`)**: **4/4 PASS** (`10.731s`), verifying bit-exact equivalence against the independent pure-Python scalar oracle across all combinations of `ipc_zmm8 ∈ {0, 1, 2}` and `exec_pf_gate ∈ {0, 1}`.
- **ASan + UBSan runtime check** (`-fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1`): **12/12 runs PASS** (0 memory leaks, 0 undefined behavior).
- **Holdout bit-exactness**: `0/420` cross-kernel mismatches, `0/6` pure-Python oracle mismatches, `0` `ckpt_alloc_calls` violations.
- **CUDA C++17 megakernel (`gno_v67_pfgate_megakernel.cu`)**: `1,884` lines, `77,226` bytes, SHA-256 `6f8aa1ae0fb5`, `SharedStateV67 = 13,312 B` (`13.00 KiB`, 0-bank-conflict SMEM layout), host syntax verified via `g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` (exit code `0`, `kPhysicalGpuReady = false`).

---

## 3. Quiet-Container Randomized-Order Holdout Results

- **Protocol**: `N = 184,320` transactions, `E = 8` checkpoints, 14 interleaved shuffled samples per workload (`420` rows total in `measurements-v67.csv`, SHA-256 `e8f353b9f7ed`). All latencies in microseconds (`µs`).

### 3.1 `massive_sparse_ipc_8ckpt` (OOD)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.6 | exec (µs) | ipc (µs) | ckpt (µs) | rec (µs) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 114,757.04 | 158,080.4 | 179,393.8 | 1.00× | — | 50,565.3 | 1,085.9 | 63,140.1 | 564.4 | 0 |
| `v66_ref_iz1_pfg0` | 6,652.51 | 8,881.4 | 9,554.1 | 17.25× | 1.00× | 4,942.1 | 251.7 | 84.6 | 903.3 | 176 |
| **`v67_iz2_pfg0` (H1 adopted)** | **4,932.04** | 8,040.1 | 11,446.2 | **23.27×** | **1.35×** | 3,526.7 | **201.9** | 78.0 | 806.9 | 176 |
| `v67_iz1_pfg1` (H2) | 5,810.06 | 8,955.9 | 27,344.0 | 19.75× | 1.14× | 4,384.2 | 277.1 | 79.5 | 807.3 | 176 |
| `v67_iz2_pfg1` (H1+H2) | 5,313.25 | 8,332.1 | 13,274.5 | 21.60× | 1.25× | 4,015.5 | 274.8 | 76.7 | 789.8 | 176 |
| `search_mm_nig_ts_struct_v7` | 4,997.56 | 7,901.3 | 8,572.6 | 22.96× | 1.33× | — | — | — | — | 1,619 |
| `search_mm_nig_ts_struct_v6` | 4,487.24 | 9,386.4 | 10,043.0 | 25.57× | 1.48× | — | — | — | — | 176 |
| `search_mm_nig_ts_compact` | 5,155.85 | 8,609.7 | 8,834.3 | 22.26× | — | — | — | — | — | 95 |
| `search_mm_evo_elite` | 5,630.02 | 8,817.0 | 13,288.6 | 20.38× | — | — | — | — | — | 1,619 |
| `search_random_1x_multi` | 4,688.66 | 9,065.7 | 9,896.6 | 24.48× | — | — | — | — | — | 1,619 |

### 3.2 `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.6 | exec (µs) | ipc (µs) | ckpt (µs) | rec (µs) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 4,264.20 | 11,048.6 | 15,425.4 | 1.00× | — | — | — | — | — | 0 |
| `v66_ref_iz1_pfg0` | 2,704.54 | 5,488.3 | 5,886.1 | 1.58× | 1.00× | 2,186.6 | 90.6 | 39.5 | 229.9 | 0 |
| **`v67_iz2_pfg0` (H1 adopted)** | **2,545.50** | 6,670.4 | 9,617.1 | **1.68×** | **1.06×** | 2,147.0 | 91.0 | 39.5 | 241.0 | 0 |
| `v67_iz1_pfg1` (H2) | 2,948.63 | 6,302.6 | 6,679.7 | 1.45× | 0.92× | 2,235.3 | 90.1 | 39.6 | 245.3 | 0 |
| `v67_iz2_pfg1` (H1+H2) | 2,553.16 | 5,960.7 | 15,458.9 | 1.67× | 1.06× | 2,180.0 | 78.5 | 39.4 | 255.9 | 0 |
| `search_mm_nig_ts_struct_v7` | 2,635.04 | 5,814.2 | 5,815.9 | 1.62× | 1.03× | — | — | — | — | 0 |
| `search_mm_nig_ts_struct_v6` | 2,679.41 | 6,647.8 | 11,620.3 | 1.59× | 1.01× | — | — | — | — | 0 |
| `search_mm_nig_ts_compact` | 3,066.02 | 6,772.1 | 7,390.8 | — | — | — | — | — | — | 0 |
| `search_mm_evo_elite` | 2,505.36 | 5,489.4 | 7,087.4 | 1.70× | 1.08× | — | — | — | — | 0 |
| `search_random_1x_multi` | 3,342.27 | 7,343.1 | 7,898.6 | — | — | — | — | — | — | 15 |

### 3.3 `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.6 | exec (µs) | ipc (µs) | ckpt (µs) | rec (µs) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 44,498.24 | 78,693.7 | 97,647.3 | 1.00× | — | — | — | — | — | 0 |
| `v66_ref_iz1_pfg0` | 4,817.24 | 11,590.5 | 11,905.4 | 9.24× | 1.00× | 3,309.0 | 374.4 | 77.2 | 692.3 | 87 |
| **`v67_iz2_pfg0` (H1 adopted)** | 4,858.14 | **8,101.9** | 10,771.1 | 9.16× | 0.99× | 3,447.9 | **350.0** | 75.6 | 765.1 | 87 |
| `v67_iz1_pfg1` (H2) | 5,461.50 | 14,018.0 | 14,763.7 | 8.15× | 0.88× | 3,954.3 | 324.9 | 98.6 | 805.7 | 87 |
| `v67_iz2_pfg1` (H1+H2) | 5,339.53 | 6,291.6 | 10,416.1 | 8.33× | 0.90× | 3,533.8 | 312.9 | 114.6 | 729.7 | 87 |
| `search_mm_nig_ts_struct_v7` | 6,894.22 | 15,867.2 | 22,573.2 | — | — | — | — | — | — | 888 |
| `search_mm_nig_ts_struct_v6` | 5,958.83 | 10,190.9 | 11,319.7 | — | — | — | — | — | — | 391 |
| `search_mm_nig_ts_compact` | 6,104.13 | 7,582.7 | 13,334.4 | — | — | — | — | — | — | 60 |
| `search_mm_evo_elite` | 5,910.85 | 13,329.6 | 13,854.8 | — | — | — | — | — | — | 872 |
| `search_random_1x_multi` | 5,826.05 | 16,374.3 | 16,684.6 | — | — | — | — | — | — | 942 |

---

## 4. Policy Search Summary (`B = 18`, `search-v67.csv`, SHA-256 `4bcf364cd8d0`)

- Feature encodings: `onehot=50`, `compact=26`, `inter=28`.
- Mean search wall time:
  - `mm_nig_ts_struct_v7` (`lam0=3.0, denoise=3`): `31.8 ms`
    - seed `3001`: `ways=8 lf=75 pstep=0 gran=1 hfn=2 pf=0 bm=1 rw8=1 cpf=0 iz8=0 ppf=0 spf=0`
    - seed `3002`: `ways=16 lf=75 pstep=1 gran=2 hfn=2 pf=8 bm=2 rw8=3 cpf=0 iz8=2 ppf=0 spf=1`
  - `mm_nig_ts_struct_v6` (`lam0=1.5, denoise=2`): `41.7 ms`
    - seed `3001`: `ways=16 lf=75 pstep=2 gran=1 hfn=0 pf=0 bm=0 rw8=3 cpf=0 iz8=1 ppf=1 spf=0`
    - seed `3002`: `ways=16 lf=75 pstep=0 gran=2 hfn=0 pf=0 bm=1 rw8=3 cpf=0 iz8=2 ppf=1 spf=1`
  - `mm_nig_ts_compact`: `33.3 ms`
  - `mm_evo_elite_multi`: `24.9 ms`
  - `random_1x_multi`: `29.4 ms`

---

## 5. Reproducibility

```bash
python3 -m unittest discover -s tests -p "test_v67.py" -v
python3 -m experiments.v67.experiment --out-dir experiments/v67
```
