# GPU-Native OS v6.0 (`GNO-UNI / GNO-PIPE`): Universal 6-Primitive Micro-Runtime, K-Way Software Prefetch, O(dirty) Checkpointing & Compact-Feature MM-NIG-TS-v2

> **Hardware Attribution Notice**: All CPU benchmark numbers in this report were measured in `execution_domain = cpu_emulated_x86_64` (`Intel Xeon 6985P-C`, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`). **`physical_gpu_ready = false`** — SM90 CUDA megakernel (`gno_v60_uni_pipe_megakernel.cu`) hardware timings and `ncu` metrics have **not** been measured on physical GPU silicon and are never substituted with CPU emulation results.

## 1. Experimental Charter (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1**: 11-opcode Universal GPU-Native OS Micro-ISA achieves `0/N` cross-kernel mismatches against Pure-Python oracle across all 6 regimes and passes ASan/UBSan (`-Wall -Wextra -Werror`) with exit `0`.
  - **H2**: On L2-exceeding random-probe regimes (`massive_sparse`, `read_heavy_kv`), K-way pipelined software prefetch (`K=8`) breaks v5.9's `~24.4 ns/op` wall and achieves >= 1.4x speedup over `K=1` scalar probing.
  - **H3**: On `burst_ipc_crash_rec`, 2-level dirty-slot bitmap checkpoint/recovery + device-resident IPC rings outperform fair POSIX `pipe()` + 4 KiB CRIU `pwrite()`/`pread()` by >= 3x end-to-end while flushing <= D dirty slots per checkpoint.
  - **H4**: Compact physical-feature `MM-NIG-TS-v2` (d=10) outperforms `v59_onehot_mm_nig_ts` (d=22) and `lhs_multi` on OOD generalization under strict budget `B = 18`.
- **T (Protocol)**: 6 OOD regimes (`N = 184,320`, `seed = 9001`, 2 warmups + 15 Latin-square interleaved trials = `450` oracle-checked runs); 5-seed (`42..46`) `B = 18` search comparison on disjoint train split (`N = 32,768`, `seed = 1001`).
- **D (Verdicts)**: **H1 = PASS** (`0/450` mismatches, ASan/UBSan exit `0`), **H2 = PASS on LLC regimes / FAIL if ungated on L1/L2-hot regimes**, **H3 = PASS** (`4.24x` end-to-end, `3.50x` ckpt, `5.85x` recover), **H4 = PARTIAL PASS** (1st on OOD minimax `2.6164` and OOD `massive_sparse` `8,934.73 us`; trails `random_1x_multi` by `1.5%` on train minimax).
- **C (Competing Hypotheses / Negative Findings)**: On L1/L2-hot pure-KV regimes (`hot_overwrite` `0.71x`, `mixed_skew` `0.49x`, `cas_tx_contention` `0.79x`), per-write 2-level dirty bitmap + 4-way AVX2 bucket overhead + `>= 2048 KiB` boundary triggering `K=8` on `mixed_skew` caused regressions vs fair userspace single-slot POSIX (addressed in v6.1 `GNO-ADAPT-L1`).
- **U (Uncertainty)**: Shared VM jitter (`IQR = 8.82–675.72 us`); physical SM90 `ncu` metrics and power/energy are unmeasured.

## 2. 6-Regime Interleaved Holdout Results (`N = 184,320`, 15 Trials, `0/450` Mismatches)

| Regime | Fair POSIX (`us`) | `GNO K=1` (`us`) | `GNO K=8 Gated` (`us`, `ns/op`) | Speedup (`vs POSIX` / `vs K=1`) |
| :--- | ---: | ---: | ---: | :---: |
| `massive_sparse` (8 MiB, LLC) | 7,515.43 | 6,230.19 | **3,185.54** (`17.28 ns/op`) | **2.36x** / **1.956x** |
| `read_heavy_kv` (80% GET, 2 MiB) | 3,422.21 | 3,906.93 | **2,566.27** (`13.92 ns/op`) | **1.33x** / **1.522x** |
| `burst_ipc_crash_rec` (IPC+CRIU) | 16,208.31 | 3,834.35 | **3,824.29** (`20.75 ns/op`) | **4.24x** / 1.003x |
| `hot_overwrite` (64 KiB, L1/L2) | **1,253.24** | 1,756.93 | 1,761.13 (`9.55 ns/op`, K=1) | 0.71x / 0.998x |
| `mixed_skew` (2 MiB, L2 edge) | **1,287.95** | 1,845.50 | 2,625.24 (`14.24 ns/op`, K=8) | 0.49x / 0.703x |
| `cas_tx_contention` (64 KiB, TX) | **2,072.49** | 2,634.34 | 2,625.17 (`14.24 ns/op`, K=1) | 0.79x / 1.003x |

## 3. Equal-Budget `B = 18` Auto-Tuning Comparison (5 Seeds: `42..46`)

| Optimizer (`B = 18`) | Train Minimax | OOD Minimax | OOD `massive_sparse` (`us`) | OOD `read_heavy_kv` (`us`) |
| :--- | ---: | ---: | ---: | ---: |
| **`v60_mm_nig_ts_v2` (d=10)** | 1.0744 | **2.6164** | **8,934.73** | 6,068.85 |
| `v59_onehot_mm_nig_ts` (d=22) | 1.0878 | 2.6654 | 9,102.26 | 6,564.33 |
| `random_1x_multi` | **1.0580** | 2.7117 | 9,260.37 | **6,042.75** |
| `lhs_multi` | 1.0816 | 2.8187 | 9,625.59 | 6,368.31 |

## 4. Artifact Integrity (SHA-256 Prefixes)

- `v60_kernel.c`: `4e9f4dd14262`
- `gno_v60_uni_pipe_megakernel.cu`: `cd8fcfc279cc`
- `measurements-v60.csv`: `fe32e80c5d3d` (`450` rows)
- `search-v60.csv`: `6a160e1fd8ca` (`360` rows)
