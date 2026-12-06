# GPU-Native OS v6.5 (`GNO-XACTOR-IPC`) — Lock-Free Cross-Actor Capability Arena Ring, In-Band Epoch Revocation & Batch-Amortized IPC

## H — Hypotheses

Up through v6.4 ([PR #44](https://github.com/Unjuno/gpu-native-os/pull/44)), multi-actor execution ran on disjoint slabs with zero inter-actor communication. Real GPU-native OSes require high-throughput cross-actor IPC with live capability revocation and deterministic epoch barriers.

v6.5 tests three falsifiable hypotheses under identical 64-bit integer semantics and deterministic in-band `CAP_REVOKE` epoch barriers:
- **H1 (Lock-Free Zero-Copy Capability Arena Ring vs Real OS `pipe()` & `pthread_mutex`+`malloc`)**: Replacing Linux `pipe()` syscalls (kernel copies) and `pthread_mutex_t`+`malloc`/`memcpy` queues with a 64B-padded C11 `_Atomic` capability descriptor ring (`0 B` payload copied, `0` syscalls, `0` hot allocs) achieves **`> 10×`** speedup over `posix_pipe` and **`> 3×`** over `posix_mutex` across `spsc_pipe`, `epoch_revoke`, and `bidir_rpc`, with `0` bit mismatches against an independent Python scalar oracle.
- **H2 (Atomic Fence Batch Amortization on Bidirectional RPC)**: Batching `memory_order_release` / `memory_order_acquire` updates (`batch_size = 16` or `64` vs `batch_size = 1`) cuts atomic publishes by `> 10×` and accelerates `bidir_rpc` by **`> 3×`** over `batch_size = 1`.
- **H3 (Equal-Budget Autonomous Parameter Search, `B = 12`)**: A factor-aware UCB search (`search_ucb`) trained on `n_msgs = 4,096` (`spsc_pipe`, `128 B/msg`) outperforms `search_random` under equal budget `B = 12` when evaluated on unseen 8×-scale / 2×-payload holdouts (`n_msgs = 32,768`, `256 B/msg`, `epoch_revoke` and `bidir_rpc`).

## T — Test Setup & Reproducibility

- **Hardware / OS**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online vCPUs, `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`), Linux container.
- **GPU Status**: `physical_gpu_ready = false` (CPU-only container; portable CUDA SM70+/SM90+ reference kernel provided in `gno_v65_xactor_ipc.cu`, not benchmarked on physical GPU).
- **Compiler & Flags**: `gcc -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fPIC -shared` (runtime), plus `gcc -O2 ... -fsanitize=address,undefined` sanitizer build (exit `0`).
- **Methodology**:
  - **Part 1**: `n_msgs = 32,768`, `slice_len = 16` (`128 B/msg`), `E = 8` epochs, `2 seeds (4501, 4502) × 7 interleaved repeats = 14 samples/candidate` across `spsc_pipe`, `epoch_revoke` (progressive revocation of caps `3, 5, 7`), and `bidir_rpc` (bidirectional Request→Response over paired channels).
  - **Part 2**: Equal-budget search (`B = 12` evals on `n_msgs = 4,096`, `spsc_pipe`, `128 B/msg`) over `(batch_size ∈ {1,4,16,64}, ring_size ∈ {256,1024,4096}, spin_pause ∈ {0,1})`, validated on unseen `n_msgs = 32,768`, `slice_len = 32` (`256 B/msg`), `epoch_revoke` & `bidir_rpc` (10 samples/cand).
- **Reproduce**:
  ```bash
  PYTHONPATH=. python3 -m unittest tests/test_v61.py tests/test_v62.py tests/test_v63.py tests/test_v64.py tests/test_v65.py -v
  PYTHONPATH=. python3 -m experiments.v65.experiment
  ```

## D — Data & Verification Results

- **Equivalence & Invariants**:
  - Cross-mode bit-exact check: **`0 / 270` mismatches** across all modes (`posix_pipe`, `posix_mutex`, `gno_lf_ring`), workloads, seeds, and batch sizes.
  - Independent pure-Python scalar oracle check: **`0 / 9` mismatches** across all 3 workloads × 3 modes.
  - Cumulative unit tests (`v6.1`–`v6.5`): **13 / 13 PASS**.
  - Zero-copy / zero-syscall / zero-alloc invariants on `gno_lf_ring`: `payload_copied_bytes = 0`, `syscalls_issued = 0`, `hot_alloc_calls = 0`.
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v65.csv`: `f70cbfbc65eb` (`270` rows)
  - `v65_kernel.c`: `2b74d2baeb10`

### Part 1: Cross-Actor IPC Comparison (`n_msgs = 32,768`, `128 B/msg`, `E = 8`, 14 samples/cand)

| Workload | Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs `pipe()` | vs `mutex` | GB/s | Copied | Syscalls | Atomic Pubs | Allocs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `spsc_pipe` | `posix_pipe` | 52,907.4 | 56,551.9 | 57,382.4 | 1.00× | 0.35× | 0.08 | 8,388,608 B | 131,090 | 0 | 0 |
| `spsc_pipe` | `posix_mutex` | 18,462.5 | 21,998.4 | 24,530.5 | 2.87× | 1.00× | 0.23 | 4,194,304 B | 0 | 0 | 32,768 |
| `spsc_pipe` | `gno_lf_b1_sc` | 2,194.8 | 3,203.4 | 4,417.5 | 24.11× | 8.41× | 1.91 | 0 B | 0 | 65,554 | 0 |
| `spsc_pipe` | `gno_lf_b16_v` | 1,846.8 | 2,065.2 | 3,015.6 | 28.65× | 10.00× | 2.27 | 0 B | 0 | 4,154 | 0 |
| `spsc_pipe` | **`gno_lf_b64_v`** | **1,419.9** | **1,671.8** | 4,453.8 | **37.26×** | **13.00×** | **2.96** | **0 B** | **0** | **1,080** | **0** |
| `epoch_revoke` | `posix_pipe` | 51,905.4 | 64,349.4 | 67,262.0 | 1.00× | 0.34× | 0.08 | 8,388,608 B | 131,090 | 0 | 0 |
| `epoch_revoke` | `posix_mutex` | 17,728.6 | 19,367.2 | 20,588.6 | 2.93× | 1.00× | 0.24 | 4,194,304 B | 0 | 0 | 32,768 |
| `epoch_revoke` | `gno_lf_b1_sc` | 1,899.8 | 2,285.2 | 2,367.7 | 27.32× | 9.33× | 2.21 | 0 B | 0 | 65,554 | 0 |
| `epoch_revoke` | `gno_lf_b16_v` | 1,768.9 | 1,885.8 | 14,751.0 | 29.34× | 10.02× | 2.37 | 0 B | 0 | 4,154 | 0 |
| `epoch_revoke` | **`gno_lf_b64_v`** | **1,350.3** | **1,560.5** | 33,607.8 | **38.44×** | **13.13×** | **3.11** | **0 B** | **0** | **1,081** | **0** |
| `bidir_rpc` | `posix_pipe` | 130,514.8 | 133,323.0 | 133,446.0 | 1.00× | 0.34× | 0.06 | 16,252,928 B | 258,084 | 0 | 0 |
| `bidir_rpc` | `posix_mutex` | 44,231.4 | 44,931.2 | 45,169.7 | 2.95× | 1.00× | 0.19 | 8,126,464 B | 0 | 0 | 63,488 |
| `bidir_rpc` | `gno_lf_b1_sc` | 52,121.8 | 53,928.7 | 66,499.0 | 2.50× | **0.85×** | 0.16 | 0 B | 0 | 131,108 | 0 |
| `bidir_rpc` | `gno_lf_b16_v` | 9,561.1 | 9,747.1 | 49,277.3 | 13.65× | 4.63× | 0.88 | 0 B | 0 | 8,239 | 0 |
| `bidir_rpc` | **`gno_lf_b64_v`** | **9,500.2** | **10,548.6** | **15,930.0** | **13.74×** | **4.66×** | **0.88** | **0 B** | **0** | **8,235** | **0** |

### Part 2: Unseen 2×-Payload Holdout (`n_msgs = 32,768`, `256 B/msg`, 10 samples/cand)

| Workload (Unseen 256 B/msg) | Candidate | Config (`rs, bs, sp`) | P50 (µs) | P95 (µs) | vs `pipe()` | GB/s |
|---|---|---|---:|---:|---:|---:|
| `epoch_revoke` | `posix_pipe_ho` | `1024, 16, 1` | 63,978.1 | 68,801.3 | 1.00× | 0.13 |
| `epoch_revoke` | **`search_random`** | `1024, 64, 0` | **1,311.9** | **1,538.0** | **48.77×** | **6.40** |
| `epoch_revoke` | `search_ucb` | `1024, 1, 1` | 1,617.9 | 2,281.2 | 39.54× | 5.19 |
| `bidir_rpc` | `posix_pipe_ho` | `1024, 16, 1` | 147,263.9 | 150,142.4 | 1.00× | 0.11 |
| `bidir_rpc` | **`search_random`** | `1024, 64, 0` | **13,541.0** | **14,919.2** | **10.88×** | **1.24** |
| `bidir_rpc` | `search_ucb` | `1024, 1, 1` | 55,325.1 | 56,973.9 | **2.66×** | 0.30 |

## C — Conclusions

1. **H1 — PASSED**: `gno_lf_b64_v` delivered **`37.26×`** (`spsc_pipe`), **`38.44×`** (`epoch_revoke`), and **`13.74×`** (`bidir_rpc`) speedup over real Linux `pipe()` (`4.66×–13.13×` over `pthread_mutex`+`malloc`), reaching **`6.40 GB/s`** (**`48.77×`** over `pipe()`) at unseen `256 B/msg` payload size with **`0 B`** copied, **`0`** syscalls, **`0`** hot allocations, and **`0 / 270`** bit mismatches.
2. **H2 — PASSED (with crucial negative boundary at `batch=1`)**: Unbatched `gno_lf_b1_sc` actually *lost* to `posix_mutex` on `bidir_rpc` (`52,121.8 µs`, `0.85×`) due to `131,108` atomic round-trip cache-line bounces. Batching (`batch=16` / `64`) cut atomic publishes by **`15.9×`** (`131,108 → 8,235`), flipping `bidir_rpc` to **`5.49×`** faster than `batch=1` (`4.66×` faster than `posix_mutex`).
3. **H3 — FALSIFIED (Honest Negative Finding)**: Unregularized single-sample `search_ucb` on `n_msgs = 4,096` (`~180 µs`) suffered OS scheduler jitter and selected `batch_size = 1`, which then lost to `search_random` (`batch_size = 64`) by `4.09×` on unseen `bidir_rpc`. Just like v6.2's overflow regularizer, IPC auto-search requires multi-sample median evaluation plus an explicit `atomic_pubs` penalty (`λ * log1p(atomic_pubs)`) to transfer robustly from unidirectional streams to bidirectional RPC.

## U — Unresolved & Next Cycle

- **Tail Latency Spikes (P99 on 2-vCPU container)**: Note occasional P99 spikes (`14.7–33.6 ms` on `epoch_revoke`) caused by container vCPU preemption while the spinning peer holds the CPU; adaptive hybrid spin-then-`sched_yield`/futex backoff is an immediate target.
- **Regularized IPC Auto-Search + Multi-Producer / Multi-Consumer (MPMC) Capability Router (v6.6)**: Extend v6.5 to `N`-actor MPSC/MPMC capability-routed IPC with `atomic_pubs`-regularized median-of-3 Bayesian search and hybrid spin-yield tail-latency control.
- **Physical GPU Validation**: `physical_gpu_ready = false` in this container; benchmark `gno_v65_xactor_ipc.cu` on physical SM70+/SM90+ hardware when available.
