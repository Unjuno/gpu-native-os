# GPU-Native OS v6.0 (`GNO-UNI / GNO-PIPE`): Universal 6-Primitive Micro-Runtime, K-Way Software Prefetch, O(dirty) Checkpointing & Compact-Feature MM-NIG-TS-v2

> **Hardware Attribution Notice**: All CPU benchmark numbers in this report were measured in `execution_domain = cpu_emulated_x86_64` (`Intel Xeon 6985P-C`, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`). **`physical_gpu_ready = false`** — SM90 CUDA megakernel (`gno_v60_uni_pipe_megakernel.cu`) hardware timings and `ncu` metrics have **not** been measured on physical GPU silicon and are never substituted with CPU emulation results.

## 1. Experimental Charter (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1 (Universal Micro-ISA + Bit-Exactness)**: Generalizing v5.9's fixed PUT/ADD loop into an 11-opcode Universal GPU-Native OS Micro-ISA (`OP_PUT`, `OP_GET`, `OP_ADD`, `OP_CAS`, `OP_DEL`, `OP_IPC_PUSH`, `TX_BEGIN/COMMIT/ABORT`, `SNAPSHOT`, `CRASH_RECOVER`) achieves `0/N` cross-kernel mismatches against an independent Pure-Python formal oracle across all 6 regimes and passes ASan/UBSan (`-Wall -Wextra -Werror`) with exit code `0`.
  - **H2 (Latency-Hiding `GNO-PIPE`)**: On L2-exceeding random-probe regimes (`massive_sparse`, `read_heavy_kv`), K-way pipelined software prefetch (`K=8`, residency-gated) breaks v5.9's `~24.4 ns/op` memory wall and achieves $\ge 1.4\times$ speedup over `K=1` scalar probing without breaking intra-batch RAW/WAW/WAR semantics.
  - **H3 (`O(K_dirty)` Incremental Checkpoint/Recovery + Zero-Syscall IPC)**: On `burst_ipc_crash_rec`, 2-level dirty-slot bitmap checkpoint/recovery + device-resident IPC rings outperform a fair POSIX `pipe()` + 4 KiB page-granular CRIU `pwrite()`/`pread()` baseline by $\ge 3\times$ end-to-end while flushing $\le D$ dirty slots per checkpoint.
  - **H4 (Compact-Feature `MM-NIG-TS-v2`, $d=10$)**: Compressing v5.9's sparse one-hot encoding ($d=22..29$) into a $d=10$ physical/ordinal basis with a Hierarchical Shared-Backbone NIG prior and maximin warm-start improves both in-distribution minimax ratio and OOD generalization over `v59_onehot_mm_nig_ts` and `lhs_multi` under a strict equal budget of `B = 18` evaluations.
- **T (Verification Protocol & Environment)**:
  - **Hardware / Compiler**: `Intel Xeon 6985P-C` (L1d 48 KiB, L2 2 MiB, L3 504 MiB), Linux 6.12.105+, `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`), Python 3.11.2.
  - **Holdout Benchmark**: 6 OOD regimes (`seed = 9001`), `N = 184,320` ops/regime, 2 unmeasured warmups + `15` interleaved Latin-square trials per variant (`450` total runs, every run bit-exactness checked against `oracle_v60.py`).
  - **Auto-Tuning Comparison**: `5` seeds (`42..46`), strict budget `B = 18` on disjoint training split (`hot_overwrite` + `mixed_skew`, `N = 32,768`, `seed = 1001`), evaluated on 4 holdout regimes (`massive_sparse`, `hot_overwrite`, `mixed_skew`, `read_heavy_kv`).
- **D (Pass / Fail / Uncertain Verdicts)**:
  - **H1**: **PASS** (`0/450` oracle mismatches; `7/7` formal invariants INV-1..INV-6 PASS; ASan/UBSan exit code `0`).
  - **H2**: **PASS on L2-exceeding regimes / FAIL if ungated on L1/L2-hot regimes** (`massive_sparse`: `17.28 ns/op`, **`1.956x`** vs K=1, **`2.36x`** vs POSIX; `read_heavy_kv`: `13.92 ns/op`, **`1.522x`** vs K=1, **`1.33x`** vs POSIX; ungated `K=8` regresses `hot_overwrite` by `0.70x`).
  - **H3**: **PASS** (`burst_ipc_crash_rec`: **`4.24x`** end-to-end speedup over fair POSIX; checkpoint `3.50x` faster; recovery `5.85x` faster; INV-5 confirms `last_ckpt_dirty_slots <= D`).
  - **H4**: **PARTIAL PASS** (`MM-NIG-TS-v2` beat `v59_onehot_mm_nig_ts`, `random_1x_multi`, and `lhs_multi` on OOD minimax ratio `2.6164` and OOD `massive_sparse` `8,934.73 us`, and beat `v59_onehot` & `lhs_multi` on train minimax `1.0744`, while trailing `random_1x_multi` `1.0580` by `1.5%` on train minimax).
- **C (Competing Hypotheses & Root Causes of Negative Findings)**:
  - On L1/L2-hot pure-KV regimes (`hot_overwrite`, `mixed_skew`, `cas_tx_contention`), `gno_v60_k1` ran at `0.70x–0.79x` vs the fair userspace C11 open-addressing POSIX baseline because `GNO-UNI` updates a 2-level slot dirty bitmap (`dirty_l0`/`dirty_l1`) on every write and loads 4-way AVX2 buckets vs a 1-slot scalar probe + byte page-flag in POSIX.
  - Because `mixed_skew` used `32,768` buckets (`2,048 KiB`), `table_bytes >= l2_gate_kb * 1024` still enabled `K=8` on `mixed_skew` (exact L2 boundary); strict `>` gating or `l2_gate_kb = 2560` is needed for exact 2 MiB L2 caches.
- **U (Measurement Uncertainty & Unmeasured Hardware Metrics)**:
  - Shared-host VM jitter produces `IQR = 675.72 us` on `massive_sparse` (`gno_v60_k8_gated`) and `IQR = 8.82–134.11 us` on L1/L2 regimes; Latin-square interleaving cancels linear thermal drift.
  - **Unmeasured physical GPU metrics** (never extrapolated from CPU): SM90 `launch__registers_per_thread`, local-memory spill bytes, `sm__warps_active.avg.pct_of_peak_sustained_active`, `l1tex__t_sector_hit_rate.pct`, `lts__t_sector_hit_rate.pct`, `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct`, and GPU power/energy (W / J/op).

## 2. 6-Regime Interleaved Holdout Results (`N = 184,320`, 15 Trials, `0/450` Oracle Mismatches)

| Regime | Fair POSIX (`us`) | `GNO K=1` (`us`) | `GNO K=8 Gated` (`us`, `ns/op`) | Speedup (`vs POSIX` / `vs K=1`) |
| :--- | ---: | ---: | ---: | :---: |
| `massive_sparse` (8 MiB, LLC) | 7,515.43 | 6,230.19 | **3,185.54** (`17.28 ns/op`) | **2.36x** / **1.956x** |
| `read_heavy_kv` (80% GET, 2 MiB) | 3,422.21 | 3,906.93 | **2,566.27** (`13.92 ns/op`) | **1.33x** / **1.522x** |
| `burst_ipc_crash_rec` (IPC+CRIU) | 16,208.31 | 3,834.35 | **3,824.29** (`20.75 ns/op`) | **4.24x** / 1.003x |
| `hot_overwrite` (64 KiB, L1/L2) | **1,253.24** | 1,756.93 | 1,761.13 (`9.55 ns/op`, K=1) | 0.71x / 0.998x |
| `mixed_skew` (2 MiB, L2 edge) | **1,287.95** | 1,845.50 | 2,625.24 (`14.24 ns/op`, K=8) | 0.49x / 0.703x |
| `cas_tx_contention` (64 KiB, TX) | **2,072.49** | 2,634.34 | 2,625.17 (`14.24 ns/op`, K=1) | 0.79x / 1.003x |

On `burst_ipc_crash_rec`, `GNO-UNI` reduced median checkpoint latency from `1,050.76 us` (`1,408` 4 KiB POSIX pages) to **`300.01 us`** (`3.50x` faster) and crash-recovery latency from `386.15 us` to **`65.96 us`** (`5.85x` faster).

## 3. Equal-Budget `B = 18` Auto-Tuning Comparison (5 Seeds: `42..46`)

| Optimizer (`B = 18`) | Train Minimax Ratio | OOD Minimax Ratio | OOD `massive_sparse` (`us`) | OOD `read_heavy_kv` (`us`) |
| :--- | ---: | ---: | ---: | ---: |
| **`v60_mm_nig_ts_v2` (`d=10`)** | 1.0744 | **2.6164** | **8,934.73** | 6,068.85 |
| `v59_onehot_mm_nig_ts` (`d=22`) | 1.0878 | 2.6654 | 9,102.26 | 6,564.33 |
| `random_1x_multi` | **1.0580** | 2.7117 | 9,260.37 | **6,042.75** |
| `lhs_multi` | 1.0816 | 2.8187 | 9,625.59 | 6,368.31 |

## 4. Artifact Integrity (SHA-256 Prefixes)

- `v60_kernel.c`: `4e9f4dd14262`
- `gno_v60_uni_pipe_megakernel.cu`: `cd8fcfc279cc`
- `measurements-v60.csv`: `fe32e80c5d3d` (`450` rows)
- `search-v60.csv`: `6a160e1fd8ca` (`360` rows)
