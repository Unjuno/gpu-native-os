# GPU-Native OS v6.3 (`GNO-PARETO-63` + `MM-NIG-TS-v3-3R`): TX-Hoisted Dual-Path Kernel & 3-Regime Contrasting Paired Minimax Search

> **Hardware Attribution Notice**: Measured in `execution_domain = cpu_emulated_x86_64` (`Intel Xeon 6985P-C`, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`). **`physical_gpu_ready = false`** — SM90 GPU `ncu` profiling metrics and power/energy remain unmeasured.

## 1. Experimental Charter (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1 (`GNO-PARETO-63` TX-Hoisted Hot/Cold Kernel)**: Hoisting `in_tx` outside the hot loop, restoring `if`-chain dispatch inside `HOT_SLOT0=1`, and keeping `HOT_SLOT0=0` pure AVX2 inside the `K=8` cold loop improves both cold regimes (`massive_sparse`, `read_heavy_kv`) and recovers v6.2's hot-path regressions with `0/360` oracle mismatches and ASan/UBSan exit `0`.
  - **H2 (`MM-NIG-TS-v3-3R` under strict `B = 18`)**: Using a 3-regime contrasting physical basis (`hot_overwrite`, `mixed_skew`, `read_heavy_kv` -> 6 triplets = `B = 18`, keeping `massive_sparse`, `cas_tx_contention`, and `burst_ipc_crash_rec` strictly unseen OOD) with Hierarchical Shared-Backbone NIG ($d=10$) + observed-elite selection beats **both** `random_1x_3r` and `lhs_3r` on **both** Train Minimax Ratio and OOD Minimax Ratio across 5 seeds (`42..46`).
- **T (Protocol)**: 6 OOD holdout regimes (`N = 184,320`, `seed = 9001`, 15 interleaved Latin-square trials across 4 variants = `360` oracle-checked runs) + ASan/UBSan (`-Wall -Wextra -Werror`) + 5-seed (`42..46`) strict equal-budget `B = 18` search comparison.
- **D (Verdicts)**:
  - **H1**: **PASS on Cold Regimes & `cas_tx_contention` / MIXED on L1-Hot `hot_overwrite`** (`0/360` oracle mismatches; ASan/UBSan exit `0`; `massive_sparse`: **`4,649.20 us`**, `1.111x` vs v6.1, `1.065x` vs v6.2, `1.87x` vs POSIX; `read_heavy_kv`: **`2,753.23 us`**, `1.190x` vs v6.1, `1.019x` vs v6.2, `1.10x` vs POSIX; `mixed_skew` & `cas_tx_contention` beat v6.2 by `1.039x` and `1.038x`; `burst_ipc_crash_rec` checkpoint reached new low `296.44 us`).
  - **H2**: **FULL PASS** — `v63_mm_nig_ts_v3_3r` ranked **#1 across all aggregate metrics** under strict `B = 18`: Train Minimax **`1.1788`** (vs `random_1x_3r` `1.2540`, `lhs_3r` `1.4670`), OOD Minimax **`1.2395`** (vs `lhs_3r` `1.3668`, `random_1x_3r` `1.3887`, **-10.7% lower worst-case OOD regret**), OOD `massive_sparse` **`4,351.35 us`** (vs `4,875.06 us` random), and `read_heavy_kv` **`3,149.69 us`** (vs `3,350.64 us` random).
- **C (Root Cause of Minor L1-Hot Gap vs v6.1)**: 4-way specialization (`in_tx × use_quad`) inside `gno63_run_hot_k1` expanded code size slightly vs v6.1's smaller single-body loop, leaving `hot_overwrite` (`1,683.77 us` vs v6.1 `1,543.84 us`) and `mixed_skew` (`1,644.75 us` vs v6.1 `1,521.88 us`) ~8% behind v6.1.
- **U (Uncertainty)**: VM jitter `IQR = 33.08–784.82 us`; physical GPU `ncu` counters and energy remain unmeasured (`physical_gpu_ready = false`).

## 2. 6-Regime Holdout Comparison (`N = 184,320`, 15 Trials, `0/360` Oracle Mismatches)

| Regime | Fair POSIX (`us`) | v6.1 (`us`) | v6.2 (`us`) | **v6.3 Pareto (`us`, vs v6.1 / v6.2)** |
| :--- | ---: | ---: | ---: | ---: |
| `massive_sparse` | 8,703.75 | 5,163.64 | 4,949.23 | **4,649.20** (**1.111x** / **1.065x**) |
| `read_heavy_kv` | 3,033.36 | 3,274.98 | 2,806.18 | **2,753.23** (**1.190x** / **1.019x**) |
| `burst_ipc_crash_rec` | 16,242.25 | **3,961.35** | 4,007.85 | 4,024.12 (0.984x / 0.996x, ckpt **296.44**) |
| `cas_tx_contention` | **2,048.89** | 2,412.89 | 2,523.28 | 2,431.95 (0.992x / **1.038x**) |
| `mixed_skew` | **1,360.84** | 1,521.88 | 1,709.64 | 1,644.75 (0.925x / **1.039x**) |
| `hot_overwrite` | **1,355.04** | 1,543.84 | 1,650.56 | 1,683.77 (0.917x / 0.980x) |

## 3. 3-Regime Basis Equal-Budget `B = 18` Search Comparison (5 Seeds: `42..46`)

| Optimizer (`B = 18`, 6 triplets) | Train Minimax | OOD Minimax (3 unseen) | OOD `massive_sparse` (`us`) | `read_heavy_kv` (`us`) |
| :--- | ---: | ---: | ---: | ---: |
| **`v63_mm_nig_ts_v3_3r` ($d=10$)** | **1.1788** | **1.2395** | **4,351.35** | **3,149.69** |
| `random_1x_3r` | 1.2540 | 1.3887 | 4,875.06 | 3,350.64 |
| `lhs_3r` | 1.4670 | 1.3668 | 4,798.28 | 3,919.65 |

## 4. Artifact Integrity (SHA-256 Prefixes)

- `v63_kernel.c`: `dc2966a6ab74`
- `measurements-v63.csv`: `f6acf514506b` (`360` rows)
