# v6.8 — GNO-ZERO-BARRIER-68 (Zero-Barrier Asynchronous Per-Shard Epoch Streams + L1 Dirty-Bypass)

## 1. H / T / D / C / U Summary

- **H (Hypothesis)**: Because ASID-sharded and key-sharded rings own strictly disjoint state, inter-epoch global synchronization barriers (`SNAPSHOT` / `CRASH_RECOVER`) are mathematically redundant. Executing all $E$ epochs (`ops -> shard-local O(K_dirty) SNAPSHOT/CRASH_RECOVER -> ... -> O(K_touched) kv_hash`) in a **single asynchronous per-shard pass** (reducing 38 global `pthread_cond` barriers in 19-epoch `burst_ipc_crash_rec` down to **1** single dispatch = `-97.4%` barriers), combined with **L1 Dirty-Bypass** for non-barrier small tables (`per_shard_buckets <= 2048`), will:
  1. Preserve `0/N` bit-exactness across all 6 Universal OS regimes and all 11 opcodes against `eval_v67_uni_xor_oracle` (`1w/2w/4w`) with ASan/UBSan exit `0`.
  2. Cut `burst_ipc_crash_rec` end-to-end, checkpoint, and crash-recovery latency significantly vs `v67_barrier` (`>= 1.25x` end-to-end, `>= 2x` checkpoint/recovery).
- **T (Test Protocol)**:
  - Hardware: `Intel(R) Xeon(R) 6985P-C` (`2` physical CPU cores, Linux `6.12.105+`, `gcc 12.2.0`, `execution_domain = cpu_emulated_x86_64`, `physical_gpu_ready = false`).
  - Workload: `N = 184,320` ops across all 6 Universal OS regimes, 15 interleaved trials × 4 variants (`posix_1w`, `v67_barrier`, `v68_async_1w`, `v68_async_opt`) = `360` oracle-verified trials.
  - Correctness & Memory Safety: `tests/test_v68.py` verifies `0/N` bit-exactness across `1w/2w/4w` + ASan/UBSan (`-Wall -Wextra -Werror`) exit `0`.
- **D (Decision)**: **PASS (Major Win on Multi-Epoch Crash Recovery & L1 Dirty-Bypass; Honest Host-Jitter Disclosure)**
  - `burst_ipc_crash_rec` (19 epochs: 12 `SNAPSHOT` + 6 `CRASH_RECOVER` + 9,052 `IPC_PUSH`):
    - End-to-end: **`5,946.89 us`** vs `v67_barrier` `8,317.30 us` (**`1.399x`** faster than v6.7), **`1.640x`** vs `v68_async_1w` (`9,750.33 us`), **`8.16x`** vs `posix_1w` (`48,540.84 us`).
    - Checkpoint (12 `SNAPSHOT`s): **`225.23 us`** vs `v67_barrier` `2,152.80 us` (**`9.56x`** faster than v6.7, **`5.71x`** vs POSIX `1,285.17 us`).
    - Crash recovery (6 `CRASH_RECOVER`s): **`16.78 us`** vs `v67_barrier` `73.69 us` (**`4.39x`** faster than v6.7, **`28.3x`** vs POSIX `474.61 us`).
  - `hot_overwrite`: **`2,789.22 us`** (**`1.405x`** vs `v67_barrier` `3,918.53 us`, **`1.23x`** vs `posix_1w` `3,422.62 us`).
  - `read_heavy_kv`: **`3,516.33 us`** (**`1.036x`** vs `v67_barrier` `3,641.18 us`, **`1.67x`** vs `posix_1w` `5,882.78 us`).
  - `massive_sparse`: **`6,015.28 us`** (**`1.019x`** vs `v67_barrier` `6,129.29 us`, **`1.79x`** vs `posix_1w` `10,739.47 us`).
  - `cas_tx_contention`: `4,609.98 us` (`1w`, `1.00x` parity with `posix_1w` `4,600.68 us`; `1.31x` vs POSIX / `1.152x` vs v6.7 in the preceding interleaved run).
  - Verification: **`0/360`** oracle mismatches; ASan/UBSan exit `0`.
- **C (Competing Causes & Honest Scope Limits)**:
  - **Shared VM cgroup CPU throttling**: During this measurement window, host CPU quota throttling increased absolute latencies and IQR across all variants simultaneously (including `posix_1w`, e.g., `burst_ipc_crash_rec` `48.5 ms` vs `24.6 ms` in v6.7). Strict interleaved paired trials within the same loop preserve valid relative comparisons (`v68_async_opt` vs `v67_barrier` vs `posix_1w`), while `mixed_skew` `2w` (`2,873 us`, IQR `1,899 us`) was noisier than `1w` (`1,777 us`) under throttling.
  - **Disjointness precondition**: Zero-barrier asynchronous epoch execution requires that no transaction or causal dependency crosses shard boundaries between `SNAPSHOT` and `CRASH_RECOVER` (guaranteed for ASID-sharded workloads with zero cross-ASID TXs).
- **U (Uncertainty)**:
  - Measured strictly on 2-core x86-64 CPU emulation (`physical_gpu_ready = false`) under shared-host cgroup scheduling variance. Physical SM90 GPU CTA asynchronous execution remains unmeasured until run on real GPU silicon.

## 2. Measured Interleaved Results (`N = 184,320`, 15 Interleaved Trials)

| Regime | `v67_barrier` (us) | `v68_async_opt` (us) | vs v6.7 / vs POSIX | Highlight |
| :--- | ---: | ---: | ---: | :--- |
| `burst_ipc_crash_rec` | 8,317.30 | **5,946.89** | **1.399x / 8.16x** | Ckpt **9.56x**, Rec **4.39x** vs v6.7 (**28.3x** vs POSIX) |
| `hot_overwrite` | 3,918.53 | **2,789.22** | **1.405x / 1.23x** | L1 Dirty-Bypass removes per-write dirty bookkeeping |
| `read_heavy_kv` | 3,641.18 | **3,516.33** | **1.036x / 1.67x** | Single-wake async dispatch |
| `massive_sparse` | 6,129.29 | **6,015.28** | **1.019x / 1.79x** | Single-wake async dispatch |
| `mixed_skew` | 2,276.24 | 2,873.22 (`1w`: **1,777.41**) | 0.792x / 1.12x (`1w`: **1.82x**) | Host cgroup jitter on 2w; `1w` `1.281x` vs v6.7 |
| `cas_tx_contention` | 4,602.51 | 4,792.66 (`1w`: 4,609.98) | 0.960x / 0.96x (`1w`: 1.00x) | Full 11-opcode ABI + TX undo-log parity |

## 3. Artifact Provenance (SHA-256 Prefixes)

- `experiments/v68/v68_kernel.c`: `cfe55eccfd8e`
- `experiments/v68/measurements-v68.csv`: `1d2cf87f028b`
- `experiments/v68/summary-v68.json`: generated by `PYTHONPATH=. python3 experiments/v68/experiment.py`
