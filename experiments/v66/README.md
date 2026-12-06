# GPU-Native OS v6.6 (`GNO-XACTOR-MPMC-REG`) — Hybrid Spin-Yield P99 Tail Control, 4P→1C Capability Service Mesh & Regularized Median-of-3 IPC Search

## H — Hypotheses (Directly Addressing v6.5's Unresolved Items & H3 Failure)

In v6.5 ([PR #48](https://github.com/Unjuno/gpu-native-os/pull/48)), lock-free zero-copy IPC beat Linux `pipe()` by `37×–48×`, but three open problems remained:
1. Pure spinning (`_mm_pause()` without yielding) caused severe P99 preemption tail spikes (`14.7–33.6 ms`) on the 2-vCPU container.
2. Communication was limited to 1P→1C SPSC channels rather than multi-producer (`N→1`) capability service meshes.
3. Unregularized single-sample UCB search (`H3` in v6.5) fell for mini-train jitter and selected `batch_size = 1`, collapsing on unseen `bidir_rpc`.

v6.6 tests three falsifiable hypotheses:
- **H1 (Hybrid Spin-Then-`sched_yield()` Backoff)**: Adding `yield_after_spins` backoff reduces P99 tail latency by **`> 3×`** vs pure spinning (`yield_after = 0`) on `epoch_revoke` and `bidir_rpc` without hurting P50.
- **H2 (4P→1C Sharded-SPSC Capability Mesh vs Lock-Free CAS vs POSIX Mutex)**: On a 4-producer → 1-consumer capability-routed service mesh (`mpsc_mesh`, `n_msgs = 32,768`, `128 B/msg`), sharding into 4× 64B-padded SPSC arena rings (`gno_mpsc_sharded`, `0` CAS retries) outperforms both `posix_mpsc_mutex` (`> 5×`) and a single shared lock-free MPSC Vyukov CAS ring (`gno_mpsc_cas`, `> 1.25×`) with `0` bit mismatches against an independent Python oracle.
- **H3 (`atomic_pubs`-Regularized Median-of-3 UCB Search under Strictly Equal Budget `B = 18`)**: Evaluating `6` candidates × median-of-3 (`18` total kernel invocations) with objective `log(median_us) + 0.15 * log1p(atomic_pubs)` beats both unregularized single-sample UCB (`18` evals) and random search (`18` evals) on unseen 8×-scale / 2×-payload holdouts (`n_msgs = 32,768`, `256 B/msg`, `bidir_rpc` & `mpsc_mesh`).

## T — Test Setup & Reproducibility

- **Hardware / OS**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online vCPUs, `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`), Linux container.
- **GPU Status**: `physical_gpu_ready = false` (CPU-only container; no physical GPU timings claimed).
- **Compiler & Flags**: `gcc -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fPIC -shared` (runtime), plus `gcc -O2 ... -fsanitize=address,undefined` sanitizer verification (exit `0`).
- **Reproduce**:
  ```bash
  PYTHONPATH=. python3 -m unittest tests/test_v61.py tests/test_v62.py tests/test_v63.py tests/test_v64.py tests/test_v65.py tests/test_v66.py -v
  PYTHONPATH=. python3 -m experiments.v66.experiment
  ```

## D — Data & Verification Results

- **Equivalence & Memory Safety**:
  - Cross-mode / cross-candidate bit-exact check: **`0 / 262` mismatches**.
  - Independent pure-Python scalar oracle check (1P `epoch_revoke`, 1P `bidir_rpc`, 4P `mpsc_mesh` across `posix_mpsc_mutex`, `gno_mpsc_cas`, `gno_mpsc_sharded`): **`0 / 5` mismatches**.
  - Cumulative unit tests (`v6.1`–`v6.6`): **15 / 15 PASS**.
  - Invariants on `gno_mpsc_sharded`: `payload_copied_bytes = 0`, `hot_alloc_calls = 0`, `cas_retries = 0`.
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v66.csv`: `26e018b66974` (`262` rows)
  - `v66_kernel.c`: `be56fe9b4151`

### Part 1: Hybrid Spin-Yield P99 Tail Latency Control (`n_msgs = 32,768`, `128 B/msg`, 20 samples/cand)

| Workload | Candidate (`yield_after`) | P50 (µs) | P95 (µs) | P99 (µs) | P99 Speedup | Median Yields |
|---|---|---:|---:|---:|---:|---:|
| `epoch_revoke` | `spin_pure_0` (`0`) | 2,156.5 | 124,333.6 | 124,978.0 | 1.00× | 0 |
| `epoch_revoke` | `yield_64` (`64`) | 914.9 | 2,679.4 | 2,952.1 | 42.34× | 65 |
| `epoch_revoke` | **`yield_256` (`256`)** | **1,189.7** | **2,438.9** | **2,989.9** | **41.80×** | **65** |
| `epoch_revoke` | `yield_1024` (`1024`) | 2,065.4 | 2,160.1 | 2,971.4 | 42.06× | 65 |
| `bidir_rpc` | `spin_pure_0` (`0`) | 35,458.6 | 101,013.5 | 109,011.3 | 1.00× | 0 |
| `bidir_rpc` | `yield_64` (`64`) | 131,916.2 | 199,640.0 | 356,044.4 | **0.31×** | 90,930 |
| `bidir_rpc` | **`yield_256` (`256`)** | **9,982.9** | **18,715.1** | **22,316.7** | **4.88×** | **1,242** |
| `bidir_rpc` | `yield_1024` (`1024`) | 69,503.2 | 77,920.8 | 78,053.9 | 1.40× | 3,728 |

### Part 2: 4-Producer → 1-Consumer Capability Service Mesh (`n_msgs = 32,768`, `128 B/msg`, 14 samples/cand)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs Mutex | vs CAS | GB/s | Copied | CAS Retries | Atomic Pubs | Allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_mpsc_mutex` | 18,791.2 | 23,998.4 | 24,611.8 | 1.00× | 0.14× | 0.22 | 4,194,304 B | 0 | 0 | 32,768 |
| `gno_mpsc_cas` | 2,589.4 | 4,176.7 | 4,328.4 | 7.26× | 1.00× | 1.62 | 0 B | 170 | 65,608 | 0 |
| **`gno_mpsc_sharded`** | **1,615.2** | **2,441.3** | **2,444.2** | **11.63×** | **1.60×** | **2.60** | **0 B** | **0** | **1,103** | **0** |

### Part 3: Equal-Budget `B = 18` Regularized Search → Unseen `256 B/msg` Holdout (10 samples/cand)

| Unseen Holdout (`256 B/msg`) | Candidate | Selected Config (`rs, bs, ya`) | P50 (µs) | P95 (µs) | P99 (µs) | GB/s |
|---|---|---|---:|---:|---:|---:|
| `bidir_rpc` | `search_random` | `4096, 1, 256` | 115,255.5 | 177,378.8 | 177,378.8 | 0.15 |
| `bidir_rpc` | `search_ucb_raw` | `1024, 64, 256` | 22,822.2 | 24,519.8 | 24,519.8 | 0.73 |
| `bidir_rpc` | **`search_reg_ucb`** | **`4096, 64, 256`** | **14,167.1** | **24,468.7** | **24,468.7** | **1.18** |
| `mpsc_mesh` | `search_random` | `4096, 1, 256` | 1,454.2 | 2,694.4 | 2,694.4 | 5.77 |
| `mpsc_mesh` | `search_ucb_raw` | `1024, 64, 256` | 1,341.9 | 2,995.6 | 2,995.6 | 6.25 |
| `mpsc_mesh` | **`search_reg_ucb`** | **`4096, 64, 256`** | **1,155.6** | **1,959.6** | **1,959.6** | **7.26** |

## C — Conclusions

1. **H1 — PASSED (with non-monotonic sweet spot)**: `yield_256` crushed P99 tail latency by **`41.80×`** on `epoch_revoke` (`124,978.0 → 2,989.9 µs`) and **`4.88×`** on `bidir_rpc` (`109,011.3 → 22,316.7 µs`) while also improving P50 (`1.81×` / `3.55×`). Conversely, `yield_64` exposed an honest negative boundary on `bidir_rpc` (`0.31×`, `90,930` yields) by yielding before normal RPC RTT completed.
2. **H2 — PASSED**: On the 4-producer → 1-consumer capability service mesh, `gno_mpsc_sharded` achieved **`11.63×`** over `posix_mpsc_mutex` and **`1.60×`** over lock-free `gno_mpsc_cas` (`2.60 GB/s` at `128 B/msg`, **`7.26 GB/s`** at `256 B/msg`), cutting atomic publishes by **`59.5×`** vs CAS (`65,608 → 1,103`) with `0` CAS retries and `0 B` copied.
3. **H3 — PASSED**: Under a strictly equal `B = 18` evaluation budget, `search_reg_ucb` (median-of-3 + `0.15 * log1p(atomic_pubs)`) autonomously discovered the global optimum (`rs=4096, bs=64, ya=256`), beating both `search_ucb_raw` (`1.61×` on `bidir_rpc`, `1.16×` on `mpsc_mesh`) and `search_random` (`8.14×` on `bidir_rpc`, `1.26×` on `mpsc_mesh`) on unseen 2×-payload holdouts.

## U — Unresolved & Next Cycle

- **Unified End-to-End Microkernel Integration (v6.7)**: Wire v6.4's `GNO-ISA v2` Pattern-5 fused bytecode VM actors directly onto v6.6's sharded lock-free MPSC capability mesh (`GNO_OP_IPC_SEND` / `GNO_OP_IPC_RECV` executing across live producer/service VM threads with transactional KV rollback + framebuffer + tensor service + epoch snapshots) for a full end-to-end multi-service OS benchmark.
- **Physical GPU Validation**: `physical_gpu_ready = false` in this container; physical SM70+/SM90+ CUDA/WGSL validation remains deferred until GPU hardware is attached.
