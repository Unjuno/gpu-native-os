# GPU-Native OS v10.0 (`GNO-V100-PERSISTENT-WAL-CHECKPOINT-OS`)

Zero-malloc binary Write-Ahead Log (WAL) & Incremental Checkpoint Durability Engine cleanly layered on top of v9.2's 16-lane hardware SIMD SwissTable (`experiments/v92/gno_v92_simd_swisstable_os.cuh`).

## Architecture
1. **Pre-Allocated Zero-Malloc Binary WAL Arena (`GnoV100WalArena`) + Slice-by-8 CRC64-ECMA-182**:
   - Fixed-capacity binary WAL byte buffer (`uint8_t *buf`) plus pre-allocated TX staging (`tx_stage`) and group-commit staging (`gc_stage`) buffers — **0 heap allocations** during execution and crash recovery (verified via `mallinfo2()`).
   - **CRC64-ECMA-182** (reflected polynomial `0xC96C5795D7870F42ULL`, standard check value `"123456789" -> 0x995DC9BBDF1939FAULL`) using a compile-time `constexpr` 8×256 Slice-by-8 lookup table on host C++17 and bit-exact bitwise computation on CUDA device (`__CUDA_ARCH__`), matching the Pure-Python oracle bit-for-bit.
   - Compact naturally-aligned 48-byte `GnoV100WalFrameHeader` (`magic`, `n_records`, `lsn_start`, `lsn_end`, `payload_bytes`, `epoch`, `tx_id_end`, `crc64`) and 32-byte `GnoV100WalRecord` (`op`, `a`, `b`, `flags`, `c`, `key`, `val`, `aux`).
2. **Group-Commit Batching (`group_commit_k`, `flush_bytes`)**:
   - Buffers committed transactions into a single checksummed WAL frame up to `group_commit_k` transactions (or `flush_bytes`), amortizing frame header overhead, CRC64 setup, and the simulated durability fence (`commit_fence_cycles` + `std::atomic_thread_fence(seq_cst)`) across `K` transactions.
3. **Incremental Checkpoint (`GnoV100CheckpointArena`) + WAL Truncation**:
   - Periodic transactionally-consistent checkpoints (`!st->in_tx`) snapshot live KV entries, registers, and IPC state into a pre-allocated checkpoint arena, advance `ckpt_lsn`, and truncate the active WAL ring to `0` bytes — reducing crash recovery from `O(total_history)` to `O(live_keys + ops_since_ckpt)`.
4. **Adversarial Fault Injection & Deterministic ARIES-Style Redo Recovery (`gno_v100_wal_recover_and_replay`)**:
   - Supports deterministic injection of mid-frame torn writes (`FAULT_TORN_WRITE`), silent header bit-flips (`FAULT_BITFLIP_HEADER`), silent payload bit-flips (`FAULT_BITFLIP_PAYLOAD`), uncommitted TX tails (`FAULT_UNCOMMITTED_TAIL`), and open uncommitted `TX_BEGIN` tails at crash.
   - Recovery restores the latest valid checkpoint and scans WAL frames sequentially, validating magic, length bounds, and CRC64-ECMA, stopping cleanly at the last valid committed frame.
5. **Dual-Target CUDA SM80/SM90 Kernels**:
   - Includes `#ifdef __CUDACC__` kernels `gno_v100_cuda_verify_frames_kernel` and `gno_v100_cuda_stage_wal_records_kernel` alongside Host C++17 (`-Wall -Wextra -Werror`) and `CLOCK_THREAD_CPUTIME_ID` jitter-free timing.

## Verification Gates (`summary-v100.json`)
- **Execution Domain**: `cpu_emulated_x86_64` (`physical_gpu_ready = false`; physical CUDA SM80/SM90 kernel timing requires NVIDIA GPU via `make sm80` / `make sm90`).
- **Oracle Bit-Exactness**: **0 / 182** mismatches across Part A (6 regimes including 64 fault-injection scenarios) + Part B (80 adversarial holdouts + 18 clean v76 cross-checks) against `eval_v100_wal_durability_oracle` and `eval_v76_flat_vm_oracle`.
- **WAL Primitives Self-Test**: `wal_primitives_pass = true` (CRC64-ECMA test vector, 512-bit avalanche, exhaustive torn-write cut points, per-byte header/payload bit-flip rejection, uncommitted tail rejection, checkpoint truncation).
- **Fault Detection Rate**: **64 / 64 (100%)** in Regime 6 + **52 / 52 (100%)** in Part B holdouts, **0 silent corruptions accepted**.
- **Memory & Sanitizer Safety**: `heap_allocs_during_exec_total = 0` (`mallinfo2()`), ASan + UBSan **PASS** (`-Wall -Wextra -Werror`).

## Quiet-Container Results (Part A & Part C)

| Regime | `unlogged_v92` Exec (us) | `wal_sync_k1` Exec (us) | `wal_gc_k16` Exec (us) | `wal_gc_k64_ckpt` Exec (us) | `k1` Rec (us) | `k64_ckpt` Rec (us) | Key Metric |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `oltp_tx_group_commit_64k` | 2,107.8 | 7,360.6 | 4,913.5 | **4,231.0** | 5,243.1 | **1,065.3** | **1.74×** GC speedup vs `k1`; **4.92×** rec speedup |
| `crash_recovery_after_long_history` | 1,443.6 | 3,819.4 | 4,382.4 | 4,534.5 | 3,467.1 | **492.9** | **7.03×** rec speedup; **8.17×** smaller peak WAL |
| `hot_key_updates_with_periodic_ckpt` | 490.2 | 1,206.5 | 1,182.0 | **1,117.3** | 1,128.2 | **5.0** | **223.7×** rec speedup; **8.37×** smaller peak WAL |
| `mixed_tx_commit_abort_durability` | 748.3 | 1,468.3 | 1,491.4 | 1,685.2 | 1,295.4 | **272.5** | **0** aborted TX leaks; **4.76×** rec speedup |
| `sync_k1_every_op_fence_negctrl` | 409.9 | 3,541.1 | **1,187.8** | 1,206.9 | 1,052.2 | **159.6** | **8.64×** `k1` collapse; **2.98×** GC recovery |
| `corrupted_torn_wal_fault_injection_negctrl` | — | — | — | — | — | 5.5 | **64/64 (100%)** detected; **0** silent corruptions |

- **Part C OOD Meta-Search** (`exec_p50_us + 2.0 * recovery_p50_us + 0.002 * peak_wal_bytes`, 12 policies, 4 algorithms × 5 seeds): reduces OOD objective from **10,898.2** (`sync_k1 + SSE2_128`) down to **2,858.3** (**3.81× improvement**) via `(group_commit_k=64, ckpt_interval_tx=128, SWAR64)`. `ES` achieves **0.00% regret** across all 5 seeds (`2,858.3`), `RS` median **`2,858.3`** (`0.00%` regret), `UCB1-Bandit` `3,290.1`, `BO-GP-EI` `3,358.2`.

## Reproduction
```bash
make -C experiments/v100 clean && make -C experiments/v100 host_verify
PYTHONPATH=. python3 -m unittest tests/test_v100.py -v
PYTHONPATH=. python3 experiments/v100/experiment.py
```
