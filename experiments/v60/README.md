# GPU-Native OS v6.0 (`GNO-SPEC`): Static Loop Specialization, 1-Load Flat Dense Directory, AVX-512DQ 8-Wide `mix64_x8`, Zero-Malloc Checkpoint Slab & Compact-Ordinal Minimax TS (`CO-MM-TS`)

> **Hardware Scope Disclosure (`physical_gpu_ready = false`)**: All latency, throughput, and memory-traffic numbers in this document were measured on a **2-core x86_64 CPU emulation host** (`Intel(R) Xeon(R) 6985P-C`, AVX-512F/DQ/VL, AVX2, SSE2, `gcc 12.2.0`, Linux, no physical GPU attached). They **must not** be conflated with physical GPU silicon performance. Unmeasured physical GPU metrics (HBM bandwidth, SM occupancy, warp divergence, power/energy) are not estimated or reported. A CUDA SM70+/SM90+ megakernel (`gno_v60_spec_megakernel.cu`) is emitted with identical 64-bit mixing and 8-lane sub-warp cooperative bucket-probing contracts for future physical GPU profiling.

---

## 1. Bottleneck Diagnosis from v5.9 (`research/v59-loop-hoist-mm-bandit`)

Profiling and source analysis of v5.9 (`v59_hoist_adapt_lf70`) identified four concrete bottlenecks:

1. **Execution Loop (`exec`, 60–68% of total time)**: Every dense lookup performed a 2-load indirection (`dense_bm` bitmask test followed by `emeta` lookup), and inner transaction loops branched on runtime `filter_gran` / `probe_step_mode` flags.
2. **Serial 1× ILP `mix64` in IPC & Recovery (~25–35% of total time)**: `mix64` over 64-word IPC slices and 8-word recovery sectors ran sequentially with 1× instruction-level parallelism.
3. **120 Timed `malloc`/`free` Calls in `ckpt`**: `hoist_ckpt_emit` allocated and freed checkpoint staging buffers on every checkpoint emission across 15 ASIDs × 8 checkpoints.
4. **High-Dimensional One-Hot Bandit Over-Parameterization (`MM-NIG-TS`, honest negative finding in v5.9)**: Encoding the 10-knob discrete search space as a $d=29$ one-hot vector under a strict $B=18$ evaluation budget left the regression under-determined ($p > n$), causing `v59_onehot_mm_nig_ts` to underperform `random_1x_multi`.

---

## 2. Experimental Protocol (`H / T / D / C / U`)

### Hypotheses (`H`)

- **H1 (Microarchitectural Specialization & Vectorization)**: Combining (a) a 2 KiB L1-resident 1-load flat `dense_slot[1024]` directory, (b) compile-time loop specialization over `(bucket_width, is_quad, is_sec64)`, (c) bit-exact AVX-512DQ 8-wide `mix64_x8` (with 4× scalar ILP fallback), (d) a persistent zero-malloc `CkptSlab60` pool, and (e) an `_mm_pause()` warm-spin worker barrier will reduce end-to-end P50 latency vs. `v59_hoist_adapt_lf70` across all three holdout regimes while preserving **0 bit-exact mismatches** against both POSIX and the independent pure-Python scalar oracle (`eval_ipc_python_oracle`) and achieving **0 timed `ckpt_alloc_calls`**.
- **H2 (Falsifiable Cache-Line Width Ablation — `Bucket4_60` vs `Bucket8_60`)**: Doubling bucket width from 64 B (`Bucket4_60`, 4-way SSE2) to 128 B (`Bucket8_60`, 8-way AVX2) will cut `bucket_overflows` by $> 3\times$ on sparse/skewed regimes; whether that translates into lower wall-clock latency vs. 2× cache-line fetch traffic is tested directly rather than assumed.
- **H3 (`CO-MM-TS` vs `v59_onehot_mm_nig_ts` & `random_1x_multi` under $B=18$)**: Replacing the $d=29$ one-hot encoding with a compact-ordinal standardized encoding ($d=12$) + hierarchical shared/regime-contrast NIG ($\psi \in \mathbb{R}^{26}$) + D-optimal 6-run warm-start + lower-bound-pruned joint Minimax TS + 2-run finalist verification + scale-invariant composite log-cost ($w_{\text{wa}} = 0.20$) will fix v5.9's bandit over-parameterization under $B=18$, beating `v59_onehot_mm_nig_ts` on sparse and mixed-skew holdouts and testing competitiveness against `random_1x_multi`.

### Testbed & Methodology (`T`)

- **Host**: Linux x86_64, 2 online cores `Intel(R) Xeon(R) 6985P-C` (AVX-512F/DQ/VL, AVX2, SSE2), 7.8 GiB RAM, `physical_gpu_ready = false`.
- **Toolchain**: `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O2`/`-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`), Python `3.11.2`, `numpy 2.1.3`, `scipy 1.15.2`.
- **Correctness Gate**:
  - Standalone `-fsanitize=address,undefined -Wall -Wextra -Werror` test across all 3 regimes (`Bucket4_60` and `Bucket8_60` vs POSIX): **0 errors, 0 mismatches, 0 `ckpt_alloc_calls`**.
  - Unit suite `tests/test_v60.py`: **3/3 PASS** (`eval_ipc_python_oracle` bit-exact equivalence, shell CLI, zero-alloc & overflow-reduction assertions).
  - Full benchmark cross-checks: **`0/420` cross-kernel mismatches**, **`0/12` independent Python oracle mismatches**.
- **Benchmark Design**:
  - Holdout regimes (`N = 184,320` ops, `E = 8` checkpoints, `workers = 2`): `massive_sparse_ipc_8ckpt`, `hot_overwrite_ipc_8ckpt`, `mixed_skew_ipc_8ckpt`.
  - **14 interleaved samples per candidate** (2 seeds `3001`/`3002` × 7 alternating forward/reverse repeats × 10 candidates × 3 regimes = 420 timed rows across 3 per-regime CSVs) to cancel thermal/scheduler drift.
  - Search evaluation: 2 independent seeds (`3001`, `3002`), strict budget `B = 18` evaluations per search method (3 methods × 2 seeds × 18 = 108 rows in `search-v60.csv`), evaluated on separate holdout seeds.

### Decision Criteria (`D`)

- **PASS (Correctness)**: `cross_kernel_mismatches == 0/420`, `python_oracle_mismatches == 0/12`, ASan/UBSan exit `0`, `ckpt_alloc_calls == 0`.
- **PASS (H1)**: v6.0 fixed kernels beat `v59_hoist_adapt_lf70` P50 on all 3 holdout regimes.
- **PASS (H2)**: `Bucket8_60` achieves $>3\times$ overflow reduction and reports the empirical latency trade-off honestly per regime.
- **PASS / PARTIAL (H3)**: `CO-MM-TS` beats `v59_onehot_mm_nig_ts` on $\ge 2/3$ holdouts under $B=18$, with any tie or deficit vs. `random_1x_multi` recorded explicitly.

---

## 3. Measured Results (`N = 184,320`, `E = 8`, 14 Interleaved Samples/Candidate)

### 3.1 `massive_sparse_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | IQR (µs) | vs POSIX | vs v5.9 | `exec` (µs) | `ipc` (µs) | `ckpt` (µs) | `rec` (µs) | Overflows | Written Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 146,678.38 | 153,113.1 | 155,678.5 | 50,190.5 | 1.00× | 0.05× | 61,937.1 | 1,309.7 | 81,905.4 | 1,051.9 | 0 | 405,475,328 |
| `v59_hoist_adapt_lf70` | 6,925.98 | 8,203.3 | 8,831.9 | 2,909.3 | 21.18× | 1.00× | 4,527.9 | 1,019.4 | 238.3 | 1,296.6 | 8,768 | 1,047,616 |
| `v60_spec_b4_lin_lf70` | 5,616.95 | 7,740.4 | 7,953.5 | 3,272.8 | 26.11× | 1.23× | 3,792.9 | 650.2 | 129.4 | 1,054.4 | 8,768 | 1,047,616 |
| `v60_spec_b4_adapt_lf70` | **5,210.77** | 7,520.5 | 7,522.6 | 3,733.2 | **28.15×** | **1.33×** | 3,488.5 | 603.6 | 97.3 | 986.5 | 8,768 | 1,047,616 |
| `v60_spec_b4_adapt_lf80` | 5,221.14 | 7,386.9 | 7,545.6 | 3,715.3 | 28.09× | 1.33× | 3,440.5 | 627.2 | 98.1 | 1,028.3 | 8,768 | 1,047,616 |
| `v60_spec_b8_adapt_lf70` | 5,491.57 | 7,476.1 | 7,608.1 | 3,600.6 | 26.71× | 1.26× | 3,629.6 | 654.3 | 109.6 | 1,041.3 | **1,698** | 1,047,616 |
| `v60_spec_b8_adapt_lf80` | 5,389.40 | 7,234.5 | 7,435.7 | 3,729.1 | 27.22× | 1.29× | 3,581.3 | 652.4 | 112.5 | 1,012.8 | **1,698** | 1,047,616 |
| `search_co_mm_ts_multi` | 5,335.41 | 7,271.1 | 7,541.7 | 3,647.5 | 27.49× | 1.30× | 3,532.3 | 621.2 | 99.6 | 1,012.7 | 8,807 | 1,047,616 |
| `search_v59_onehot_ts` | 5,698.28 | 7,488.7 | 7,563.5 | 3,401.2 | 25.74× | 1.22× | 3,796.3 | 770.5 | 94.3 | 1,103.5 | 6,652 | 1,047,616 |
| `search_random_1x_multi` | **5,288.49** | 7,784.3 | 8,354.2 | 4,118.4 | 27.74× | 1.31× | 3,488.7 | 668.1 | 99.5 | 1,035.3 | 8,492 | 1,047,616 |

### 3.2 `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | IQR (µs) | vs POSIX | vs v5.9 | `exec` (µs) | `ipc` (µs) | `ckpt` (µs) | `rec` (µs) | Overflows | Written Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 2,950.91 | 3,269.8 | 3,298.3 | 509.1 | 1.00× | 0.54× | 1,546.8 | 879.8 | 281.0 | 269.9 | 0 | 3,768,320 |
| `v59_hoist_adapt_lf70` | 1,579.48 | 1,644.7 | 1,741.9 | 106.6 | 1.87× | 1.00× | 1,162.7 | 103.3 | 54.4 | 245.9 | 0 | 866,328 |
| `v60_spec_b4_lin_lf70` | 1,498.57 | 1,526.1 | 1,604.1 | 44.8 | 1.97× | 1.05× | 1,124.0 | 93.8 | 48.6 | 229.9 | 0 | 866,328 |
| `v60_spec_b4_adapt_lf70` | 1,495.17 | 1,521.6 | 1,549.8 | 55.8 | 1.97× | 1.06× | 1,125.1 | 92.3 | 45.1 | 226.8 | 0 | 866,328 |
| `v60_spec_b4_adapt_lf80` | **1,470.64** | 1,499.4 | 1,593.9 | **17.4** | **2.01×** | **1.07×** | 1,106.4 | 93.0 | 44.0 | 220.5 | 0 | 866,328 |
| `v60_spec_b8_adapt_lf70` | 1,501.76 | 1,525.8 | 1,565.4 | 37.6 | 1.96× | 1.05× | 1,132.3 | 90.7 | 44.7 | 227.9 | 0 | 866,328 |
| `v60_spec_b8_adapt_lf80` | 1,511.19 | 1,529.3 | 1,536.5 | 36.7 | 1.95× | 1.05× | 1,139.9 | 92.1 | 44.5 | 225.6 | 0 | 866,328 |
| `search_co_mm_ts_multi` | 1,486.20 | 1,505.5 | 1,524.6 | 44.3 | 1.99× | 1.06× | 1,128.7 | 93.9 | 43.2 | 219.9 | 99 | 812,464 |
| `search_v59_onehot_ts` | 1,467.44 | 1,482.8 | 1,510.9 | 35.6 | 2.01× | 1.08× | 1,086.2 | 95.0 | 35.8 | 242.7 | 63 | **741,272** |
| `search_random_1x_multi` | **1,448.12** | 1,492.7 | 1,512.3 | 23.7 | **2.04×** | **1.09×** | 1,078.7 | 100.6 | 37.6 | 229.2 | 87 | 803,368 |

### 3.3 `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | IQR (µs) | vs POSIX | vs v5.9 | `exec` (µs) | `ipc` (µs) | `ckpt` (µs) | `rec` (µs) | Overflows | Written Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 23,477.19 | 24,777.6 | 24,875.9 | 4,285.9 | 1.00× | 0.15× | 11,019.5 | 885.2 | 11,143.7 | 380.8 | 0 | 101,048,320 |
| `v59_hoist_adapt_lf70` | 3,550.97 | 3,758.0 | 3,788.3 | 291.0 | 6.61× | 1.00× | 2,246.7 | 555.3 | 135.1 | 634.2 | 4,311 | 1,180,064 |
| `v60_spec_b4_lin_lf70` | 3,215.80 | 3,450.9 | 3,659.3 | 355.5 | 7.30× | 1.10× | 2,113.7 | 353.6 | 96.2 | 632.6 | 4,455 | 1,180,064 |
| `v60_spec_b4_adapt_lf70` | 2,969.39 | 3,036.8 | 3,139.5 | 84.5 | 7.91× | 1.20× | 1,944.7 | 327.4 | 74.8 | 612.7 | 4,311 | 1,180,064 |
| `v60_spec_b4_adapt_lf80` | 2,938.66 | 2,995.0 | 3,039.1 | **49.2** | 7.99× | 1.21× | 1,935.9 | 322.5 | 65.1 | 609.4 | 4,311 | 1,180,064 |
| `v60_spec_b8_adapt_lf70` | 3,104.11 | 3,236.5 | 3,317.3 | 212.7 | 7.56× | 1.14× | 2,098.4 | 344.1 | 70.7 | 587.3 | **830** | 1,180,064 |
| `v60_spec_b8_adapt_lf80` | **2,933.97** | 3,028.5 | 3,046.5 | 67.7 | **8.00×** | **1.21×** | 1,949.2 | 315.3 | 68.7 | 593.8 | **830** | 1,180,064 |
| `search_co_mm_ts_multi` | 2,902.07 | 3,068.1 | 3,101.9 | 163.4 | 8.09× | 1.22× | 1,941.6 | 335.3 | 70.1 | 557.9 | 5,341 | 1,232,352 |
| `search_v59_onehot_ts` | 3,138.96 | 3,239.6 | 3,267.0 | 242.2 | 7.48× | 1.13× | 2,153.0 | 432.8 | 58.4 | 481.2 | 3,816 | **1,063,640** |
| `search_random_1x_multi` | **2,883.11** | 2,979.9 | 3,163.5 | 140.4 | **8.14×** | **1.23×** | 1,994.8 | 363.6 | 58.2 | 460.2 | 4,860 | 1,128,016 |

---

## 4. Verdict, Competing Hypotheses & Honest Negative Findings (`C` & `U`)

### Verdicts

- **H1 — PASS**: Every v6.0 fixed kernel variant outperformed `v59_hoist_adapt_lf70` on all 3 holdout regimes with `0/420` cross-kernel mismatches, `0/12` Python oracle mismatches, and `0` timed `ckpt_alloc_calls`:
  - `massive_sparse`: `v60_spec_b4_adapt_lf70` `5,210.77 µs` (**`1.33×` v5.9, `28.15×` POSIX**), `ipc` **1.69×** faster (`1,019.4 -> 603.6 µs`), `ckpt` **2.45×** faster (`238.3 -> 97.3 µs`), `rec` **1.31×** faster (`1,296.6 -> 986.5 µs`).
  - `hot_overwrite`: `v60_spec_b4_adapt_lf80` `1,470.64 µs` (**`1.07×` v5.9, `2.01×` POSIX**, IQR `17.4 µs` vs v5.9 `106.6 µs`).
  - `mixed_skew`: `v60_spec_b8_adapt_lf80` `2,933.97 µs` (**`1.21×` v5.9, `8.00×` POSIX**), `v60_spec_b4_adapt_lf80` `2,938.66 µs` (**`1.21×` v5.9, `7.99×` POSIX**).
- **H2 — PASS (Regime-Dependent Winner)**: `Bucket8_60` reduced bucket overflows by **5.16×** on `massive_sparse` (`8,768 -> 1,698`) and **5.19×** on `mixed_skew` (`4,311 -> 830`). At `lf=80` on `mixed_skew`, `Bucket8_60` (`2,933.97 µs`) slightly edged `Bucket4_60` (`2,938.66 µs`) to take the fastest fixed-kernel slot; on `massive_sparse` and `hot_overwrite`, 64 B `Bucket4_60` (`5,210.77` / `1,470.64 µs`) outperformed 128 B `Bucket8_60` (`5,389.40` / `1,501.76 µs`) because 128 B buckets touch two 64 B CPU cache lines per probe.
- **H3 — PARTIAL PASS (Fixes v5.9 Bandit Over-Parameterization; Honest Negative Finding vs `random_1x_multi` at $B=18$)**:
  - `CO-MM-TS` beat `v59_onehot_mm_nig_ts` cleanly on `massive_sparse` (`5,335.41` vs `5,698.28 µs`, `-6.4%`) and `mixed_skew` (`2,902.07` vs `3,138.96 µs`, `-7.5%`), confirming that compact-ordinal encoding ($d=12$) + hierarchical shared/regime-contrast NIG resolves the severe $p > n$ over-parameterization observed in v5.9.
  - **Honest Negative Finding vs `random_1x_multi`**: Under an ultra-tight $B=18$ budget, `random_1x_multi` (`5,288.49`, `1,448.12`, `2,883.11 µs`) remained statistically tied with or slightly ahead of `CO-MM-TS` (`5,335.41`, `1,486.20`, `2,902.07 µs` — within `0.7%–2.6%`, well inside seed-to-seed variance). Because the specialized v6.0 kernel already achieves strong baseline performance across most knob settings, 18 single-shot noisy CPU evaluations provide insufficient signal-to-noise ratio for a 26-parameter hierarchical surrogate to decisively beat paired random search.

### Uncertainties (`U`)

- On `massive_sparse`, seed `3001` vs seed `3002` exhibited a systematic host frequency/throttling shift (`~7.0 ms` vs `~3.4 ms` across all candidates, visible in the `~3.6 ms` combined IQR), though interleaved forward/reverse sampling kept relative speedups (`1.33×` vs v5.9, `28.15×` vs POSIX) consistent within each seed.
- All timings reflect 2-core CPU emulation (`physical_gpu_ready = false`); cache-line vs. warp-coalescing trade-offs will differ on physical SM70+/SM90+ hardware.

---

## 5. CUDA SM70+/SM90+ Megakernel Artifact (`gno_v60_spec_megakernel.cu`)

`gno_v60_spec_megakernel.cu` encodes the GPU-native execution contract for future physical GPU runs:
- **8-lane sub-warp cooperative bucket probe** (`__ballot_sync` / `__shfl_sync`) matching `Bucket8_60` semantics in a single 32 B coalesced sector load for `key_gen[8]`.
- **10 KiB `__shared__` `AsidMetaSmem60`** (`sector_bm[2048]` + 1-load `dense_slot[1024]`).
- **Warp-aggregated zero-malloc HBM checkpoint emit** (`atomicAdd` once per warp + 128-bit `uint4` writes) and **butterfly warp XOR reduction** matching CPU `mix64_x8`.
- **Verification & Profiling Command (when a physical NVIDIA GPU is available)**:
  ```bash
  nvcc -O3 -arch=sm_80 -std=c++17 experiments/v60/gno_v60_spec_megakernel.cu -o gno_v60_gpu
  ncu --set full --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes.sum ./gno_v60_gpu
  ```

---

## 6. Reproducibility & Artifact Checksums

```bash
PYTHONPATH=. python3 -m unittest tests/test_v60.py -v
PYTHONPATH=. python3 -m experiments.v60.experiment
```

| Artifact | Rows | SHA-256 |
|---|---:|---|
| `experiments/v60/measurements-v60-massive_sparse.csv` | 140 | `59e109953f947fb9b010a71ee92aa66831e78751cd0c96a5ffef00a7511bec11` |
| `experiments/v60/measurements-v60-hot_overwrite.csv` | 140 | `1618322382ec1c45d8be8e5fc8941d2b3890d47518f5f185484a03f44d616f9f` |
| `experiments/v60/measurements-v60-mixed_skew.csv` | 140 | `7f79cc751b3a1cdf558ede8143598c06fdf887b763d37d765a4f5cba373387a9` |
| `experiments/v60/search-v60.csv` | 108 | `dd648d3c3db663df7c7854ccfed20900d94e8ddb0f6b9c6eb0bbe0a5251bd395` |
| `experiments/v60/gno_v60_spec_megakernel.cu` | — | `5ca600c34fc325bcfab1f5d05039abeae6cc87fe9de6aa82911845ea5892701a` |
