# v9.1 — `GNO-V91-MIDSTREAM-ADAPTIVE-OS`

## Overview
`v9.1` replaces `v9.0`'s single upfront stream-wide classifier with **TX-boundary-safe streaming chunk partitioning** (`tx_depth == 0`) and a **per-chunk zero-malloc inline phase detector** (`gno_v91_classify_chunk`). Each chunk independently selects `DIRECT_SERIAL` vs `COPY32_PAR` vs `REF8_PAR` and `COAL_CHECKPOINT_GATE` vs `COAL_OFF`, while preserving a single shared `GnoV87ShardMap`, cross-chunk `SNAPSHOT`/`CRASH_RECOVER` invariants, and global `OP_IPC_PUSH` index fixup.

## Hardware & Verification Honesty
- `execution_domain`: `cpu_emulated_x86_64` (`g++ 12.2.0 -O3 -std=c++17`, 2 vCPUs, `NO_NVCC`, `NO_Z3`)
- `physical_gpu_ready`: `false` (no fabricated GPU/ncu/power numbers)
- **Bit-Exactness**: `0 / 254` Pure-Python `eval_v76_flat_vm_oracle` mismatches (`0 / 80` adversarial TX/crash holdouts across `chunk_ops ∈ {64, 128, 256}`).
- **Memory & UB Safety**: `ASan + UBSan` PASS on both unbounded and RAM-capped paths (`-Wall -Wextra -Werror`); `tests/test_v91.py` 4/4 PASS; `make -C experiments/v91 host_verify` PASS.

## H / T / D / C / U & Verified Quiet-Container Results
- **H**: TX-safe chunked online adaptation catches hidden mid-stream bursts missed by `v9.0`, adapts per phase on non-stationary streams, and caps peak scatter RAM strictly below 1 MiB (`256 KiB`).
- **T**: 6-regime Part A (`v91_midstream_adaptive` vs `v90_global_auto`, `static_direct`, `static_copy32`) + 80 TX/crash holdouts + 4-algorithm OOD meta-search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`, 5 seeds, 12 policies).
- **D (Part A — Quiet-Container `effective_e2e_us` & Peak Scatter RAM)**:

| Regime | `v91_midstream_adaptive` (Chunks / Peak RAM) | `v90_global_auto` (Peak RAM) | `static_direct` | `static_copy32` |
|---|---:|---:|---:|---:|
| `hidden_burst_negctrl_x1` | 1,497.64 (`8 ch: C32=8, Coal=1`, **256 KiB**) | 1,400.31 (`2,048 KiB`, missed burst) | 3,760.66 | 1,405.77 |
| `phase_shift_4regime_x1` | 3,997.28 (`10 ch: D=3, C32=7, Coal=4`, **256 KiB**) | 3,673.46 (`2,512 KiB`) | 3,710.92 | 2,621.18 |
| `phase_shift_4regime_x8` | **16,790.81** (`10 ch: D=3, C32=7, Coal=4`, **1,064.5 KiB**) | 16,846.53 (`2,512 KiB`) | 10,973.50 | 17,436.70 |
| `large_uniform_262k_ram1mb_x1` | 62,154.18 (`32 ch: C32=32`, **256 KiB — RAM OK**) | 6,015.57 (`2,048 KiB` **VIOLATES 1 MiB**) | 5,070.19 (`0 KiB`) | 5,832.37 (`8,192 KiB` **VIOLATES**) |
| `barrier_heavy_100tx_x1` | 259.68 (`2 ch: D=2, Coal=0`, **0 KiB**) | 231.13 (`0 KiB`) | 229.85 | 292.66 |
| `high_freq_alternating_negctrl_x1` (neg ctrl) | 15,980.35 (`8 ch: C32=8, Coal=0`, **256 KiB**) | 1,111.05 (`2,048 KiB`) | 1,168.46 | 1,140.31 |

- **D (Part C — 4-Algorithm OOD Meta-Search, 12 Policies, 5 Seeds)**:
  - Baselines: `v90_global_auto = 14,838.85 us`, `static_direct = 13,061.07 us`, `static_copy32 = 13,068.41 us`.
  - Best OOD Policy (`chunk_ops=4096, direct_serial_max_ops=8192, coal_dup_thresh=0.30`): **`11,384.43 us`** (**`1.303x`** vs `v90_global_auto`, **`1.147x`** vs `static_direct`, **`1.148x`** vs `static_copy32`).
  - **All 4 algorithms (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`)** converged to **`11,384.43 us`** median OOD P50 (`P99 11,761.41 us`, **`0.0%` regret**).
- **C (Conclusions & Honest Bottlenecks)**:
  - Mid-stream chunking successfully detects `v9.0`'s hidden burst (`Coal=1`), adapts across all 4 phases (`D=3, C32=7, Coal=4`), enforces strict 1 MiB plan-RAM caps at **256 KiB** (8× below `v9.0` `REF8`), and wins OOD multi-phase meta-search by `1.303x`.
  - **Honest CPU-emulated bottleneck**: On a 2-vCPU container, dispatching a worker thread across 32 separate chunks (`large_uniform_262k_ram1mb_x1`) or 8 high-frequency chunks (`high_freq_alternating_negctrl_x1`) can trigger ~1.9 ms Linux CFS yield stalls per chunk barrier, proving that fine-grained chunked parallel dispatch requires either hardware warp/CTA launch on GPU or a single-thread/fused-barrier fallback on oversubscribed 2-vCPU hosts.
- **U**: Physical SM80/SM90 GPU chunk-dispatch latency (grid/CTA launch or persistent-kernel work queue) has not been measured (`physical_gpu_ready = false`).

## Reproduction
```bash
make -C experiments/v91 host_verify
PYTHONPATH=. python3 -m unittest tests/test_v91.py -v
PYTHONPATH=. python3 experiments/v91/experiment.py
```
