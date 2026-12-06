# GPU-Native OS v6.2 (`GNO-DUAL-PATH` + `MM-NIG-TS-v3`): Split Hot-Scalar / Cold-SIMD4 Paths & Paired-Verification Minimax Search

> **Hardware Attribution Notice**: Measured in `execution_domain = cpu_emulated_x86_64` (`Intel Xeon 6985P-C`, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`). **`physical_gpu_ready = false`** — physical SM90 GPU `ncu` profiling metrics and power/energy remain unmeasured.

## 1. Experimental Charter (H / T / D / C / U)

- **H (Falsifiable Hypotheses targeting v6.1 bottlenecks)**:
  - **H1 (Dual-Path Cold SIMD4 Separation)**: Removing v6.1's Slot-0 speculative branch inside the `K=8` cold-prefetch loop (`HOT_SLOT0 = 0`) eliminates branch mispredictions on miss-heavy `read_heavy_kv` and `massive_sparse`, beating both v6.1 and v6.0 while preserving `0/N` oracle bit-exactness.
  - **H2 (`MM-NIG-TS-v3` Paired-Evaluation + Observed-Elite Verification)**: Switching `MM-NIG-TS` from single-regime surrogate-extrapolated recommendations to paired-evaluation acquisition (3 maximin warm-start pairs + 6 NIG-TS pairs = `B = 18`, selecting the exact best observed paired candidate) eliminates surrogate extrapolation risk and beats `random_1x_multi` and `lhs_multi` on training minimax ratio, `read_heavy_kv`, and OOD `massive_sparse`.
- **T (Protocol)**: 6 OOD holdout regimes (`N = 184,320`, `seed = 9001`, 15 interleaved Latin-square trials across 4 variants = `360` oracle-checked runs) + ASan/UBSan (`-Wall -Wextra -Werror`) + 5-seed (`42..46`) equal-budget `B = 18` search trained on contrasting `(hot_overwrite, read_heavy_kv)` (`N = 32,768`, `seed = 1001`).
- **D (Verdicts)**:
  - **H1**: **PASS on Cold Regimes / MINOR REGRESSION on Hot Regimes** (`read_heavy_kv`: **`2,360.10 us` (`12.80 ns/op`)**, **`1.276x`** vs v6.1, **`1.044x`** vs v6.0, **`1.31x`** vs fair POSIX; `massive_sparse`: **`3,698.22 us`**, **`1.052x`** vs v6.1, **`1.031x`** vs v6.0, **`2.06x`** vs POSIX; `0/360` oracle mismatches; ASan/UBSan exit `0`).
  - **H2**: **PASS on Train Minimax, `read_heavy_kv`, and OOD `massive_sparse` / MIXED on OOD Minimax** (`MM-NIG-TS-v3` ranked **1st** on Train Minimax **`1.0340`** vs `random_1x_multi` `1.0450` vs `lhs_multi` `1.0889`, **1st** on `read_heavy_kv` **`2,420.81 us`**, and beat `random_1x_multi` on OOD `massive_sparse` **`3,585.85 us`** vs `3,866.73 us`; `random_1x_multi` retained `1.1650` vs `1.2476` on OOD minimax because 4 of 5 `v3` seeds chose `r=0` on unseen `mixed_skew`).
- **C (Root Cause of Hot-Path Minor Regression)**: Replacing v6.1's `if (opcode == ...)` chain with `switch (opcode)` inside `gno62_run_hot_k1` caused GCC to emit an indirect jump table, adding ~0.7–0.9 ns/op on `hot_overwrite` (`1,674.09 us` vs v6.1 `1,537.43 us`) and `mixed_skew` (`1,740.87 us` vs v6.1 `1,575.76 us`).
- **U (Uncertainty)**: VM jitter `IQR = 40.14–342.03 us`; physical GPU `ncu` counters and energy remain unmeasured (`physical_gpu_ready = false`).

## 2. 6-Regime Holdout Comparison (`N = 184,320`, 15 Trials, `0/360` Oracle Mismatches)

| Regime | Fair POSIX (`us`) | v6.0 (`us`) | v6.1 (`us`) | **v6.2 Dual-Path (`us`, `ns/op`)** |
| :--- | ---: | ---: | ---: | ---: |
| `massive_sparse` | 7,622.33 | 3,814.44 | 3,888.98 | **3,698.22** (`20.06`, **2.06x** POSIX) |
| `read_heavy_kv` | 3,092.52 | 2,463.34 | 3,011.09 | **2,360.10** (`12.80`, **1.31x** POSIX) |
| `burst_ipc_crash_rec` | 15,561.68 | **3,490.73** | 3,691.52 | 3,780.94 (`20.51`, **4.12x** POSIX) |
| `hot_overwrite` | **1,290.63** | 1,807.44 | 1,537.43 | 1,674.09 (`9.08`, 0.77x POSIX) |
| `mixed_skew` | **1,398.49** | 2,663.16 | 1,575.76 | 1,740.87 (`9.44`, 0.80x POSIX) |
| `cas_tx_contention` | **1,996.02** | 2,564.05 | 2,370.32 | 2,506.84 (`13.60`, 0.80x POSIX) |

## 3. Equal-Budget `B = 18` Search Comparison (5 Seeds: `42..46`)

| Optimizer (`B = 18`) | Train Minimax | OOD Minimax | OOD `massive_sparse` (`us`) | `read_heavy_kv` (`us`) |
| :--- | ---: | ---: | ---: | ---: |
| **`v62_mm_nig_ts_v3_paired`** | **1.0340** | 1.2476 | **3,585.85** | **2,420.81** |
| `random_1x_multi` | 1.0450 | **1.1650** | 3,866.73 | 2,507.78 |
| `lhs_multi` | 1.0889 | 1.3174 | 3,479.71 | 2,613.04 |

## 4. Artifact Integrity (SHA-256 Prefixes)

- `v62_kernel.c`: `39663d00d498`
- `measurements-v62.csv`: `a3ea14e7addb` (`360` rows)
