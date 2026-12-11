# GPU-Native OS v9.4 (`GNO-V94-SPECULATIVE-TX-CONFLICT-OS`)

**Speculative Optimistic Multi-TX Batch Engine with 16-Lane SIMD Read/Write-Set Conflict Detection, Deterministic Rollback, and Re-Execution**

## Architecture

1. **Speculative TX Batching (`B ∈ {1, 2, 4, 8, 16}`)**:
   - Parses consecutive eligible transactions (`OP_TX_BEGIN` ... `OP_TX_COMMIT`/`OP_TX_ABORT` over KV + commutative `OP_IPC_PUSH` ops) into speculative batches, amortizing global TX barriers into merged per-shard waves.
   - Non-speculative barriers (`OP_SNAPSHOT`, `OP_CRASH_RECOVER`, `OP_BRIDGE_H2R`, `OP_BRIDGE_R2K`, `OP_MAT_*`, or nested/unclosed TXs) flush cleanly into exact serial barrier execution.
2. **Zero-Malloc 16-Lane SIMD + 4096-Bit L1 Bloom + Lazy Exact Conflict Detector (`gno_v94_detect_tx_conflicts`)**:
   - Computes `splitmix64(key)` once per op and caches it into `batch_hashes` (reused for zero-copy 8-byte `GnoV89Ref` shard scatter).
   - Evaluates 16-lane SIMD overlap masks (`SSE2` `_mm_and_si128`/`~_mm_movemask_epi8` on x86_64, borrow-free `SWAR64` portable fallback, and warp-cooperative `__ballot_sync(0xFFFFu, ...)` on CUDA SM80/SM90) plus a 4096-bit L1-resident Bloom bitset, lazily materializing a generation-stamped open-addressing exact key table only on Bloom hits.
   - **Serializability Invariant**: Every TX `t` classified as `CONFLICT_FREE` has zero WAW, WAR, or RAW overlap with all earlier TXs `0..t-1` (both `CONFLICT_FREE` and `CONFLICTING`), ensuring 100% bit-exact serializability when executing `CONFLICT_FREE` TXs in a parallel multi-shard wave followed by deterministic serial re-execution of `CONFLICTING` TXs.
3. **Isolated Per-TX Undo Rollback & AIMD Conflict Throttling**:
   - Explicit `OP_TX_ABORT` TXs and rollback-isolation checks (`gno_v94_exec_speculative_tx_and_verify_rollback`) roll back per-shard undo logs with zero leaked mutations.
   - `v94_speculative_adaptive` halves `cur_batch_size` down to `1` whenever batch conflict percentage exceeds `conflict_abort_thresh`, probing back up after a cooldown or clean streak.
4. **Dual-Target CUDA SM80/SM90 Kernel (`gno_v94_cuda_speculative_batch_kernel`)**:
   - Compiled on host via `make host_verify` (`-Wall -Wextra -Werror`) and targetable for physical GPUs via `make sm80` / `make sm90`.

## Hardware & Measurement Honesty

- `execution_domain`: `cpu_emulated_x86_64` (2 vCPUs, SSE2)
- `physical_gpu_ready`: `false` (`NO_NVCC`, `NO_Z3`)
- All latency numbers below are measured on host x86_64 CPU emulation. Because a host-CPU `TX_BEGIN`/`TX_COMMIT` is a ~5 ns flag toggle (unlike a ~5–15 µs GPU grid-wide barrier), single-core CPU conflict-detection + shard-scatter overhead makes `B=1` serial faster in raw CPU microseconds for 128-op TXs. This is reported honestly below and confirmed by Part C OOD meta-search.

## Verified Results (`summary-v94.json`)

### Part B — Bit-Exactness & Memory Safety
- **Total Oracle Checks**: `374 / 374` bit-exact (`0` mismatches vs Pure-Python `eval_v76_flat_vm_oracle`)
- **Adversarial TX/Abort/Crash Holdouts**: `80 / 80` bit-exact (`0` mismatches across 10 seeds × 2 shard counts × 4 engine/SIMD configs)
- **Isolated Undo Rollback Zero-Leak Check**: `PASS` (`rollback_isolation_zero_leak = true`)
- **ASan/UBSan (`-Wall -Wextra -Werror`)**: `PASS`

### Part A — 6 Transactional Contention Regimes (`exec_p50_us` / `recomputation_rate`)

| Regime | Serial Baseline (us) | Static Spec B=8 (us / recomp) | Adaptive Spec B=8 (us / recomp) | Adaptive Spec B=16 (us / recomp) |
| --- | ---: | ---: | ---: | ---: |
| `disjoint_tx_200_x1` | 402.53 | 998.75 / `0.000` | 989.08 / `0.000` | 1083.03 / `0.000` |
| `low_contention_tx_200_x1` | 396.60 | 967.86 / `0.000` | 975.24 / `0.000` | 1119.15 / `0.005` |
| `medium_contention_tx_200_x1` | 407.67 | 930.20 / `0.090` | 902.04 / `0.085` | 997.00 / `0.145` |
| `high_contention_hot16_negctrl_x1` | 271.76 | 497.48 / `0.810` | 310.68 / `0.095` | 316.41 / `0.155` |
| `mixed_abort_and_crash_tx_x1` | 272.56 | 651.68 / `0.0187` | 643.44 / `0.0187` | 748.52 / `0.025` |
| `large_tx_batch_500_x1` | 1024.03 | 2460.24 / `0.000` | 2418.90 / `0.000` | 2890.68 / `0.002` |

- On `high_contention_hot16_negctrl_x1` (95% overlap on 16 hot keys), `static_spec_batch8` incurs an **81.0% recomputation rate** (`497.48 us`), whereas `v94_speculative_adaptive` throttles down to `B=1`, slashing recomputation to **9.5%** and cutting latency by **37.5%** (`310.68 us`, within 14% of pure serial).

### Part C — 4-Algorithm OOD Meta-Search (30 Policies, 5 Seeds)
- Search space: `spec_batch_size ∈ {1, 2, 4, 8, 16}` × `conflict_abort_thresh ∈ {20, 50}` × `simd_mode ∈ {SCALAR, SWAR64, SSE2_128}`
- OOD Oracle Best Policy on CPU: `(spec_batch_size=1, conflict_abort_thresh=20, simd_mode=SSE2_128)` (`1391.21 us` OOD P50)
- Median OOD Regret: `BO-GP-EI = 0.00%`, `Evolutionary ES = 0.00%`, `UCB1-Bandit = 0.00%`, `Random Search = 3.85%`.

## Commands

```bash
make -C experiments/v94 host_verify
PYTHONPATH=. python3 -m unittest tests/test_v94.py -v
PYTHONPATH=. python3 experiments/v94/experiment.py
```
