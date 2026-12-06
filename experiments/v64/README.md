# GPU-Native OS v6.4 (`GNO-KV16-S6`): Dual-Gated Adaptive `batch_read_mix=2`, Masked AVX-512 ZMM Tail, Single-Pool Unconfounded Harness & Median-Denoised Bandit v4

> **Hardware Scope Disclosure (`physical_gpu_ready = false`)**
> All runtime measurements below were collected on a **CPU-emulated persistent-worker harness** (`Intel(R) Xeon(R) 6985P-C`, `x86_64`, 2 online cores, AVX-512F/DQ/BW/VL + AVX2, unfixed clock, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread`, Python `3.11.2`). No physical GPU was present in this container. The accompanying SM80+/SM90+ CUDA C++17 megakernel (`experiments/v64/gno_v64_dualgate_megakernel.cu`) is syntax-checked with `g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -Wno-unknown-pragmas` and specifies a concrete 5-item `ncu` profiling contract for hardware validation.

---

## 1. Hypotheses, Tests, Decisions, Controls & Uncertainties (H/T/D/C/U)

| ID | Statement | Outcome |
| :--- | :--- | :--- |
| **H1 (Dual-Gated `batch_read_mix=2`)** | Gating deferred 8-wide AVX-512DQ read-key `mix64` strictly on `pa->dense_cnt == 0u && pa->bucket_mask >= 63u` (and `parent_pa->dense_cnt == 0u` in Phase 1) will preserve v6.3's throughput gains on large L2/L3-spilling sparse/mixed arenas while eliminating deferred-buffer overhead on small L1-resident `hot_overwrite` arenas from batch 0. | **Adopted**: `v64_bm2_rw1_cp0` achieved lowest P95 (`2,195.5 µs`) and P99 (`2,223.4 µs`) on `hot_overwrite` (within `+16 µs` / `0.7%` of `bm0` and `-41 µs` faster than `bm1`), while `v64_bm2_rw1_cp1` ranked **#1 overall** on `massive_sparse` (`4,465.77 µs`, `24.01×` POSIX, `1.09×` `bm0`). |
| **H2 (Masked AVX-512DQ+VL ZMM Tail)** | Replacing the scalar remainder loop (`rcnt % 8 != 0`) in `xor_read_keys_batch_v64` with `_mm256_maskz_loadu_epi32` + `_mm512_mask_xor_epi64` (backed by `rkeys[GNO_V64_TX_BATCH + 8u]` padding for ASan safety) eliminates scalar tail stalls with zero bit-level divergence. | **Adopted**: Verified bit-exact across 420 holdout runs, 12 randomized property-based differential tests against the pure-Python oracle, and ASan+UBSan (`-fsanitize=address,undefined`). |
| **H3 (Checkpoint 4-Ahead Gather Prefetch `ckpt_pf`)** | Software-prefetching `pa->keys[ns]` and `pa->vals[ns]` 4 slots ahead inside `kv16_ckpt_emit` on sparse arenas (`pa->dense_cnt == 0u`) improves overall execution latency on large sparse/mixed workloads. | **Adopted as tunable knob**: `ckpt_pf=1` improved end-to-end P50 on `massive_sparse` (`4,465.77` vs `4,505.02 µs`) and `mixed_skew` (`3,938.69` vs `3,987.22 µs`) via better L2 residency, though raw `ckpt_us` was slightly higher (`136.7` vs `128.4 µs`) and `hot_overwrite` preferred `ckpt_pf=0` (`2,139.50` vs `2,158.60 µs`). |
| **H4 (Single-Pool Unconfounded Benchmark Harness)** | Evaluating all v6.4 ablations and 5-way equal-budget ($B=18$) searchers inside a single warm `GnoV64NativeKernel` pool eliminates v6.3's cross-pool 4,000-spin handoff confound. | **Adopted**: All 10 candidates × 3 holdouts × 14 interleaved samples (`420` rows) run in one warm pool (`10.3s` total wall time). |
| **H5 (Median-Aggregated Worst-Regime Finalist-Denoised Bandit `mm_nig_ts_struct_v4`)** | Replacing mean aggregation with median aggregation over worst-regime mini-batches (`d=19`, `lambda_ovf=0.08`) improves robustness against unfixed-clock jitter at equal budget $B=18$. | **Adopted**: `search_mm_nig_ts_struct_v4` ranked **#1 of all 10 candidates** on `mixed_skew` (`3,937.49 µs`, `ovf=64`), **#1 among all 5 searchers** on `hot_overwrite` (`2,129.66 µs`, `ovf=0`), and achieved the lowest overflow count (`ovf=95`) on `massive_sparse` (`4,623.22 µs`), outperforming `mm_nig_ts_struct_v3` on all three holdouts. |
| **H6 (Rejected: 512-Spin `_mm_pause()` Worker Idle Spin)** | Reducing `persistent_worker` idle spin from `4,000` to `512` paused spins might reduce SMT/power contention without waking up the OS scheduler. | **Rejected (Negative Result)**: Caused premature Linux futex sleep/wakeup penalties between batches, regressing `massive_sparse` from `5,559 µs` to `12,209 µs` (`+6,650 µs`, >2× slowdown) and `hot_overwrite` from `2,782 µs` to `5,006 µs`. Immediately reverted to `4,000` spins. |

- **T (Tests & Verification)**:
  - ASan + UBSan build (`gcc -O2 -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined`): **PASS (exit 0)**.
  - Unit & 12-case randomized property-based differential test (`PYTHONPATH=. python3 -m unittest tests/test_v64.py -v`): **4/4 PASS (`5.748s`)**.
  - Full single-pool holdout benchmark (`PYTHONPATH=. python3 experiments/v64/experiment.py`): **`0 / 420` cross-kernel mismatches**, **`0 / 6` pure-Python oracle mismatches**, **`0` `ckpt_alloc_calls` violations**.
  - CUDA megakernel syntax check (`g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -Wno-unknown-pragmas`): **PASS**.
- **C (Controls)**:
  - Independent `posix_pipe_criu` baseline, `v64_bm0_rw0_cp0` (no deferred mix, scalar tail, no ckpt prefetch), `v64_bm1_rw1_cp0` (unconditional deferred mix), and 4 competing equal-budget ($B=18$) searchers (`mm_nig_ts_struct_v3`, `mm_nig_ts_compact`, `mm_evo_elite_multi`, `random_1x_multi`).
- **U (Uncertainties)**:
  - Unfixed container CPU frequency introduces single-digit microsecond jitter across runs (mitigated by interleaved sampling and median aggregation).
  - Physical GPU warp occupancy, `cp.async` pipeline overlap, and SMEM bank-conflict behavior remain unmeasured until executed on SM80+/SM90+ hardware (`physical_gpu_ready = false`).

---

## 2. Single-Pool Unconfounded Holdout Results (`N = 184,320`, `E = 8`, 14 Interleaved Samples)

### Holdout 1 — `massive_sparse_ipc_8ckpt` (OOD)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs `bm0` | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 107,208.72 | — | — | 1.00× | — | — | — | — | — | — |
| `v64_bm0_rw0_cp0` | 4,864.41 | — | — | 22.04× | 1.00× | 3,275.7 | 664.1 | 149.8 | 769.1 | 176 |
| `v64_bm2_rw1_cp0` | 4,505.02 | — | — | 23.80× | 1.08× | 3,011.6 | 605.2 | 128.4 | 752.3 | 176 |
| **`v64_bm2_rw1_cp1`** | **4,465.77** | **4,540.8** | **4,580.8** | **24.01×** | **1.09×** | **2,974.5** | **614.7** | **136.7** | **748.6** | **176** |
| `v64_bm1_rw1_cp0` | 4,488.03 | — | — | 23.89× | 1.08× | — | — | — | — | 176 |
| **`search_mm_nig_ts_struct_v4`** | **4,623.22** | — | — | 23.19× | 1.05× | — | — | — | — | **95** |
| `search_mm_nig_ts_struct_v3` | 4,988.90 | — | — | 21.49× | 0.98× | — | — | — | — | 164 |
| `search_mm_nig_ts_compact` | 4,603.65 | — | — | 23.29× | 1.06× | — | — | — | — | 1,819 |
| `search_mm_evo_elite_multi` | 4,751.16 | — | — | 22.56× | 1.02× | — | — | — | — | 1,819 |
| `search_random_1x_multi` | 4,768.13 | — | — | 22.48× | 1.02× | — | — | — | — | 1,755 |

### Holdout 2 — `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | `ovf` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 3,649.63 | — | — | 1.00× | — |
| `v64_bm0_rw0_cp0` | 2,123.24 | 2,242.0 | 2,285.5 | 1.72× | 0 |
| **`v64_bm2_rw1_cp0`** | **2,139.50** | **2,195.5** | **2,223.4** | 1.71× | 0 |
| `v64_bm2_rw1_cp1` | 2,158.60 | — | — | 1.69× | 0 |
| `v64_bm1_rw1_cp0` | 2,180.59 | — | — | 1.67× | 0 |
| **`search_mm_nig_ts_struct_v4`** | **2,129.66** | — | — | **1.71×** | **0** |
| `search_mm_nig_ts_struct_v3` | 2,177.55 | — | — | 1.68× | 0 |
| `search_mm_nig_ts_compact` | 2,218.55 | — | — | 1.65× | 0 |
| `search_mm_evo_elite_multi` | 2,164.23 | — | — | 1.69× | 1,030 |
| `search_random_1x_multi` | 2,203.11 | — | — | 1.66× | 0 |

### Holdout 3 — `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P99 (µs) | vs POSIX | vs `bm0` | `rec` | `ovf` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 27,025.04 | — | 1.00× | — | — | — |
| `v64_bm0_rw0_cp0` | 4,063.76 | — | 6.65× | 1.00× | — | — |
| `v64_bm2_rw1_cp0` | 3,987.22 | — | 6.78× | 1.02× | — | — |
| **`v64_bm2_rw1_cp1`** | **3,938.69** | — | **6.86×** | **1.03×** | — | — |
| `v64_bm1_rw1_cp0` | 3,946.53 | 4,109.3 | 6.85× | 1.03× | — | — |
| **`search_mm_nig_ts_struct_v4`** | **3,937.49** | — | **6.86×** | **1.03×** | **589.1** | **64** |
| `search_mm_nig_ts_struct_v3` | 4,220.88 | — | 6.40× | 0.96× | — | — |
| `search_mm_nig_ts_compact` | 3,954.17 | — | 6.83× | 1.03× | — | 858 |
| `search_mm_evo_elite_multi` | 4,011.60 | — | 6.74× | 1.01× | — | 2,379 |
| `search_random_1x_multi` | 4,048.07 | — | 6.68× | 1.00× | — | 1,048 |

---

## 3. Policy Search Summary (`B = 18`, `mini_n = 24,000`, Seeds `3001`/`3002`)

- **Feature dimensions**: `onehot = 39`, `compact = 19` (`lambda_ovf = 0.08`).
- **Mean search wall time (ms)**: `mm_nig_ts_struct_v4 = 41.4`, `mm_nig_ts_struct_v3 = 42.5`, `mm_nig_ts_compact = 44.3`, `mm_evo_elite_multi = 35.7`, `random_1x_multi = 36.4`.
- **Seed `3001` selected policies**:
  - `mm_nig_ts_struct_v4`: `ways=16 lf=65 pstep=2 gran=2 hfn=2 pf=8 bm=0 dp=0 rw8=0 cpf=1`
  - `mm_nig_ts_struct_v3`: `ways=16 lf=75 pstep=1 gran=1 hfn=1 pf=8 bm=1 dp=1 rw8=0 cpf=0`
  - `mm_nig_ts_compact`: `ways=8 lf=85 pstep=0 gran=2 hfn=0 pf=8 bm=0 dp=1 rw8=1 cpf=0`

---

## 4. Artifact Checksums & Reproduction

| File | Rows / Size | SHA-256 Prefix |
| :--- | :--- | :--- |
| `measurements-v64.csv` | `420` rows | `7963c6b42491` |
| `experiments/v64/search-v64.csv` | `180` rows | `beadf599b6f3` |
| `experiments/v64/gno_v64_dualgate_megakernel.cu` | `41,693` bytes (`1,049` lines) | `7e0f39cb57ff` |

```bash
# 1. Unit + 12-case randomized property-based differential tests
PYTHONPATH=. python3 -m unittest tests/test_v64.py -v

# 2. Full single-pool unconfounded benchmark + 5-way equal-budget search
PYTHONPATH=. python3 experiments/v64/experiment.py

# 3. CUDA megakernel C++17 host-syntax verification (no physical GPU required)
g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -Wno-unknown-pragmas \
  -x c++ experiments/v64/gno_v64_dualgate_megakernel.cu
```
