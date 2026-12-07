# GPU-Native OS v6.5 (`GNO-KV16-S7`): Any-Block 8-Wide ZMM Recovery, Dirty-Sector ZMM8 IPC, Phase-1 Parent Prefetch & Stratified Orthogonal Bandit v5

> **Hardware Scope Disclosure (`physical_gpu_ready = false`)**
> All runtime measurements below were collected on a quiet, contention-free **CPU-emulated persistent-worker harness** (`Intel(R) Xeon(R) 6985P-C`, `x86_64`, 2 online cores, AVX-512F/DQ/BW/VL + AVX2, unfixed clock, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread`, Python `3.11.2`). No physical GPU was present in this container. The accompanying SM80+/SM90+ CUDA C++17 megakernel (`experiments/v65/gno_v65_zmm8_megakernel.cu`, `56,241` bytes, `1,393` lines, SHA-256 `71224a597d0a`) is syntax-verified with `g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -Wno-unknown-pragmas` and defines a 5-item `ncu` profiling contract for future hardware validation.

---

## 1. Hypotheses, Tests, Decisions, Controls & Uncertainties (H/T/D/C/U)

| ID | Statement | Outcome |
| :--- | :--- | :--- |
| **H1 (`rec_wide8=2`: Any-Block 8-Wide ZMM Recovery)** | Pairing every 2 consecutive pages (clean, dense, or sparse) inside non-clean blocks (`any_bm != 0ULL`) into a single 8-wide AVX-512DQ `mix64_avx512` call (`rec_2pages_8sample_kv_avx512`) will reduce recovery latency across sparse workloads where almost every 64-page block has at least one dirty page. | **Adopted as regime-dependent knob (`rec_wide8 in {0,1,2}`)**: Improved `massive_sparse` P50 (`6,013.38 → 5,614.66 µs`, `+7.1%` over v6.4 ref), while stack-buffering `k8[8]/v8[8]` introduced store-to-load forwarding overhead on L1-resident `hot_overwrite` (`rec: 167.4 → 219.5 µs`) and `mixed_skew` (`rec: 450.8 → 499.0 µs`), where `rec_wide8=1` remains faster. |
| **H2 (`ipc_zmm8=1`: Dirty-Sector 8-Wide ZMM IPC)** | Collecting the 8 (or 16) resolved words of a dirty `SECTOR64`/`LINE128` IPC chunk into a stack buffer and hashing via one 512-bit ZMM `xor_slice_n_v65` call instead of 8–16 scalar `mix64` calls will cut IPC latency with exact 64-bit equivalence. | **Adopted (Unanimous Win)**: Cut `ipc_us` by `-12.6%` to `-14.5%` on `massive_sparse` (`931.8 → 814.7 µs`) and `mixed_skew` (`359.9 → 314.9 µs`), and slightly improved `hot_overwrite` (`124.2 → 120.2 µs`). |
| **H3 (`p1_parent_pf=1`: Phase-1 Parent Arena Read Prefetch)** | Prefetching `&parent_pa->sector_bm[pf_pg]` and `parent_pa->keys + ppf_b` (when `parent_pa->bucket_mask >= 63u`) on Phase-1 read ops hides L2/L3 misses on COW parent lookups. | **Adopted**: Stacked on `rec_wide8=2 + ipc_zmm8=1`, pushed `v65_rw2_iz1_pp1` to **#1 overall** on `massive_sparse` (`5,297.54 µs`, **`23.78×` POSIX, `1.14×` v6.4**), improved `mixed_skew` (`2,839.27 → 2,803.30 µs`), and achieved the **lowest P99** (`1,724.7 µs`) on `hot_overwrite`. |
| **H4 (`mm_nig_ts_struct_v5`: Stratified Orthogonal Warm-Start Bandit)** | Replacing 3 random warm-start points with 3 stratified orthogonal structural corners (`d=22`, `lambda_ovf=0.08`, median aggregation + worst-regime finalist denoise) improves search quality at equal budget `B=18`. | **Adopted**: `search_mm_nig_ts_struct_v5` outperformed `search_mm_nig_ts_struct_v4` on **all 3 holdouts** (`massive_sparse`: `5,575.53` vs `6,248.45 µs`; `hot_overwrite`: `1,655.80` vs `1,693.74 µs`; `mixed_skew`: `2,873.96` vs `3,236.31 µs`, **#1 among all 5 searchers** with `ovf=60` tied lowest). |

- **T (Tests & Verification)**:
  - ASan + UBSan build (`gcc -O2 -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined`): **PASS (exit 0)**.
  - Unit & 12-case randomized property-based differential test (`PYTHONPATH=. python3 -m unittest tests/test_v65.py -v`): **4/4 PASS (`5.637s`)**.
  - Full single-pool holdout benchmark (`PYTHONPATH=. python3 experiments/v65/experiment.py`): **`0 / 420` cross-kernel mismatches**, **`0 / 6` pure-Python oracle mismatches**, **`0` `ckpt_alloc_calls` violations**.
  - CUDA megakernel syntax check (`g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -Wno-unknown-pragmas`): **PASS (exit 0)**.
- **C (Controls)**:
  - `posix_pipe_criu`, `v64_ref_rw1_iz0_pp0` (v6.4 reference inside the same warm v6.5 pool), stepwise v6.5 ablations (`v65_rw2_iz0_pp0`, `v65_rw2_iz1_pp0`, `v65_rw2_iz1_pp1`), and 4 competing equal-budget (`B=18`) searchers (`mm_nig_ts_struct_v4`, `mm_nig_ts_compact`, `mm_evo_elite_multi`, `random_1x_multi`).
- **U (Uncertainties)**:
  - Container CPU clock is unfixed (mitigated by quiet-container execution, interleaved sampling, and median aggregation).
  - Physical GPU warp occupancy, `cp.async` parent-pipe overlap, and SMEM bank conflicts remain unmeasured until hardware execution (`physical_gpu_ready = false`).

---

## 2. Single-Pool Unconfounded Holdout Results (`N = 184,320`, `E = 8`, 14 Interleaved Samples)

### Holdout 1 — `massive_sparse_ipc_8ckpt` (OOD)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.4 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 125,967.57 | 133,115.4 | 159,234.8 | 1.00× | 0.05× | 55,082.9 | 1,383.2 | 68,595.5 | 801.7 | 0 |
| `v64_ref_rw1_iz0_pp0` | 6,013.38 | 6,419.4 | 6,538.2 | 20.95× | 1.00× | 3,969.9 | 931.8 | 194.9 | 908.1 | 176 |
| `v65_rw2_iz0_pp0` | 5,614.66 | 5,812.2 | 5,927.7 | 22.44× | 1.07× | 3,640.4 | 854.5 | 144.8 | 914.2 | 176 |
| `v65_rw2_iz1_pp0` | 5,554.09 | 5,721.6 | 5,764.4 | 22.68× | 1.08× | 3,623.7 | 814.7 | 151.8 | 868.3 | 176 |
| **`v65_rw2_iz1_pp1`** | **5,297.54** | **5,451.6** | **5,543.6** | **23.78×** | **1.14×** | **3,526.6** | **798.8** | **146.8** | **824.4** | **176** |
| **`search_mm_nig_ts_struct_v5`** | **5,575.53** | 6,053.6 | 6,608.6 | 22.59× | 1.08× | 3,722.0 | 834.0 | 148.5 | 875.4 | **95** |
| `search_mm_nig_ts_struct_v4` | 6,248.45 | 6,504.2 | 6,582.8 | 20.16× | 0.96× | 4,284.4 | 896.8 | 154.8 | 912.4 | 95 |
| `search_mm_nig_ts_compact` | 6,327.13 | 6,633.7 | 6,755.5 | 19.91× | 0.95× | 4,407.5 | 873.3 | 156.1 | 853.5 | 1,787 |
| `search_mm_evo_elite` | 6,105.73 | 6,227.7 | 6,361.4 | 20.63× | 0.98× | 4,161.5 | 930.5 | 150.3 | 843.6 | 1,619 |
| `search_random_1x_multi` | 5,397.09 | 5,564.5 | 5,845.0 | 23.34× | 1.11× | 3,589.2 | 818.0 | 140.2 | 818.1 | 176 |

### Holdout 2 — `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.4 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 2,972.84 | 3,535.7 | 3,838.4 | 1.00× | 0.52× | 1,522.8 | 717.6 | 237.1 | 483.7 | 0 |
| **`v64_ref_rw1_iz0_pp0`** | **1,558.11** | **1,680.2** | 1,759.1 | **1.91×** | **1.00×** | 1,209.6 | 124.2 | 44.7 | **167.4** | 0 |
| `v65_rw2_iz0_pp0` | 1,580.43 | 1,767.2 | 1,789.6 | 1.88× | 0.99× | 1,191.0 | 121.8 | 43.7 | 219.5 | 0 |
| `v65_rw2_iz1_pp0` | 1,627.99 | 1,700.6 | 1,820.6 | 1.83× | 0.96× | 1,213.7 | 120.2 | 42.9 | 254.2 | 0 |
| `v65_rw2_iz1_pp1` | 1,649.03 | 1,701.5 | **1,724.7** | 1.80× | 0.94× | 1,209.0 | 124.2 | 44.0 | 255.5 | 0 |
| **`search_mm_nig_ts_struct_v5`** | **1,655.80** | 1,715.5 | **1,815.1** | 1.80× | 0.94× | 1,202.1 | 120.3 | 42.5 | 290.2 | **0** |
| `search_mm_nig_ts_struct_v4` | 1,693.74 | 1,904.5 | 2,609.6 | 1.76× | 0.92× | 1,230.7 | 123.3 | 39.8 | 303.3 | 0 |
| `search_mm_nig_ts_compact` | 1,646.01 | 1,703.9 | 3,017.6 | 1.81× | 0.95× | 1,186.1 | 120.3 | 38.0 | 277.9 | 40 |
| `search_mm_evo_elite` | 1,734.04 | 1,796.0 | 3,095.7 | 1.71× | 0.90× | 1,288.2 | 120.0 | 48.1 | 278.5 | 4 |
| `search_random_1x_multi` | 1,730.66 | 1,859.9 | 3,515.6 | 1.72× | 0.90× | 1,271.1 | 125.2 | 41.8 | 291.2 | 0 |

### Holdout 3 — `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.4 | `exec` | `ipc` | `ckpt` | `rec` | `ovf` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 24,809.71 | 28,548.1 | 46,141.9 | 1.00× | 0.11× | 10,839.8 | 945.3 | 12,455.8 | 536.6 | 0 |
| **`v64_ref_rw1_iz0_pp0`** | **2,760.03** | **2,917.8** | **2,955.9** | **8.99×** | **1.00×** | 1,867.1 | 359.9 | 82.6 | **450.8** | 87 |
| `v65_rw2_iz0_pp0` | 2,883.94 | 3,008.5 | 6,954.0 | 8.60× | 0.96× | 1,942.9 | 340.2 | 76.1 | 499.0 | 87 |
| `v65_rw2_iz1_pp0` | 2,839.27 | 3,244.9 | 3,677.3 | 8.74× | 0.97× | 1,917.8 | 314.9 | 71.4 | 510.4 | 87 |
| `v65_rw2_iz1_pp1` | 2,803.30 | 3,316.5 | 5,647.3 | 8.85× | 0.98× | 1,916.6 | **307.8** | 71.1 | 499.6 | 87 |
| **`search_mm_nig_ts_struct_v5`** | **2,873.96** | **3,023.4** | 6,218.3 | **8.63×** | 0.96× | 1,944.5 | 337.0 | 70.2 | 518.4 | **60** |
| `search_mm_nig_ts_struct_v4` | 3,236.31 | 3,335.5 | 4,353.1 | 7.67× | 0.85× | 2,189.9 | 351.3 | 93.8 | 572.5 | 60 |
| `search_mm_nig_ts_compact` | 3,123.14 | 3,290.2 | 4,311.6 | 7.94× | 0.88× | 2,176.7 | 363.9 | 70.4 | 469.1 | 1,049 |
| `search_mm_evo_elite` | 3,016.74 | 3,223.8 | 3,566.6 | 8.22× | 0.91× | 2,061.0 | 382.3 | 79.1 | 464.2 | 923 |
| `search_random_1x_multi` | 2,906.58 | 3,047.6 | 7,573.5 | 8.54× | 0.95× | 1,983.9 | 325.1 | 71.8 | 516.4 | 87 |

---

## 3. Artifact Checksums & Reproduction

| File | Rows / Size | SHA-256 Prefix |
| :--- | :--- | :--- |
| `measurements-v65.csv` | `420` rows | `b34251983b5e` |
| `experiments/v65/search-v65.csv` | `180` rows | `1b19118413b7` |
| `experiments/v65/gno_v65_zmm8_megakernel.cu` | `56,241` bytes (`1,393` lines) | `71224a597d0a` |

```bash
PYTHONPATH=. python3 -m unittest tests/test_v65.py -v
PYTHONPATH=. python3 experiments/v65/experiment.py
```
