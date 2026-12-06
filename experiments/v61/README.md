# GPU-Native OS v6.1 (`GNO-ADAPT-L1`): Slot-0 Fast-Path, Deferred 4-Bit Dirty-List & Online Locality-Gated Prefetch

> **Hardware Attribution Notice**: Measured in `execution_domain = cpu_emulated_x86_64` (`Intel Xeon 6985P-C`, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`). **`physical_gpu_ready = false`** — SM90 CUDA megakernel (`gno_v61_adapt_l1_megakernel.cu`) hardware `ncu` metrics have not been measured on physical GPU silicon.

## 1. Experimental Charter (H / T / D / C / U)

- **H**: (H1) Online 64B L1 bloom-filter locality gate automatically separates cold (`massive_sparse`, `read_heavy_kv`) from hot Zipf (`mixed_skew`, `hot_overwrite`) with zero hardcoding; (H2) Slot-0 fast-path + deferred 4-bit dirty-list improves L1-hot regimes over v6.0 with `0/N` mismatches and ASan/UBSan exit `0`; (H3) Contrasting-regime `B = 18` training cuts OOD minimax ratio below `1.50`.
- **T**: 6 OOD regimes (`N = 184,320`, `seed = 9001`), 15 interleaved Latin-square trials (`360` oracle-checked runs); 5-seed (`42..46`) `B = 18` search comparison on disjoint train split (`hot_overwrite` + `read_heavy_kv`, `N = 32,768`).
- **D**: **H1 = PASS** (`mixed_skew` **`1.618x`** faster than v6.0, `14%` -> `K=1`; `massive_sparse` `82%` -> `K=8`; `read_heavy_kv` `78%` -> `K=8`); **H2 = PASS** (`0/360` mismatches, ASan/UBSan exit `0`, `hot_overwrite` **`1.173x`**, `cas_tx_contention` **`1.084x`** vs v6.0); **H3 = PARTIAL PASS** (`MM-NIG-TS-v2` OOD minimax `1.3672`, beating `v59_onehot` `1.6380` and `lhs_multi` `2.0019`, trailing `random_1x_multi` `1.2504`).
- **C**: `gno_v61_adapt_l1` still trails fair single-slot POSIX on pure L1-hot KV (`0.84x–0.90x`) due to 64B 4-way bucket + dirty-byte check + `out_hash` bookkeeping; slot-0 branch slightly increased miss-path branch mispredictions on `read_heavy_kv` (`3,127.43 us` vs v6.0 `2,650.37 us`).
- **U**: Shared VM jitter (`IQR = 47.2–317.25 us`); physical SM90 `ncu` metrics and power/energy remain unmeasured.

## 2. 6-Regime Holdout Results (`N = 184,320`, 15 Trials, `0/360` Mismatches)

| Regime | Fair POSIX (`us`) | `v6.0 K=8 Gated` (`us`) | **`v6.1 GNO-ADAPT-L1`** (`us`, `K`, `uniq%`) | Speedup (`vs v6.0` / `vs POSIX`) |
| :--- | ---: | ---: | ---: | :---: |
| `massive_sparse` | 8,733.64 | 4,028.17 | **4,115.74** (`K=8`, `82%`) | 0.979x / **2.12x** |
| `read_heavy_kv` | 3,545.82 | 2,650.37 | **3,127.43** (`K=8`, `78%`) | 0.847x / **1.13x** |
| `burst_ipc_crash_rec` | 15,991.97 | 3,870.85 | **4,072.91** (`K=1`, `74%`) | 0.950x / **3.93x** |
| `mixed_skew` | 1,593.31 | 2,855.77 | **1,764.59** (`K=1`, `14%`) | **1.618x** / 0.90x |
| `hot_overwrite` | 1,366.48 | 1,900.94 | **1,620.82** (`K=1`, `26%`) | **1.173x** / 0.84x |
| `cas_tx_contention` | 2,077.87 | 2,639.02 | **2,434.76** (`K=1`, `51%`) | **1.084x** / 0.85x |

## 3. Contrasting-Regime `B = 18` Search Comparison (5 Seeds: `42..46`)

| Optimizer (`B = 18`) | Train Minimax | OOD Minimax | OOD `massive_sparse` (`us`) | OOD `mixed_skew` (`us`) |
| :--- | ---: | ---: | ---: | ---: |
| **`v60_mm_nig_ts_v2` (d=10)** | 1.2823 | **1.3672** | **5,103.57** | 1,862.45 |
| `v59_onehot_mm_nig_ts` (d=22) | 1.3560 | 1.6380 | 6,114.63 | **1,861.94** |
| `random_1x_multi` | **1.2421** | **1.2504** | **4,667.66** | 1,897.13 |
| `lhs_multi` | 1.5602 | 2.0019 | 7,473.12 | 1,922.61 |
