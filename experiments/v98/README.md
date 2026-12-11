# GPU-Native OS v9.8 (`GNO-V98-EPOCH-MVCC-SNAPSHOT-OS`)

**Zero-Copy Epoch-Based MVCC (Multi-Version Concurrency Control) Snapshot Isolation Engine with Epoch-Based Reclamation (EBR) and Fast-Path No-Reader Bypass**, composed cleanly on top of v9.2's 16-lane hardware SIMD SwissTable (`../v92/gno_v92_simd_swisstable_os.cuh`).

- **Date**: 2026-12-12
- **Execution Domain**: `cpu_emulated_x86_64` (`physical_gpu_ready = false`; `NO_NVCC`, `NO_Z3`; 2-vCPU x86_64 container with SSE2). Dual-target CUDA SM80/SM90 kernels (`gno_v98_cuda_mvcc_snapshot_reader_kernel`, `gno_v98_cuda_mvcc_writer_kernel`) are included and buildable on NVIDIA GPU hardware via `make -C experiments/v98 sm80` / `sm90`.

## Architecture

1. **Pre-Allocated Zero-Malloc MVCC Version Slab (`GnoV98MvccSlab`)**:
   - Fixed-capacity `GnoV98VersionNode` pool (`key`, `val`, `write_epoch`, `prev_idx`, `present`, `tx_tentative`) backed by a power-of-2 lock-free free-list ring (`GnoV98FreeRing`).
   - Pre-allocated open-chained Key-Head index (`GnoV98KeyHead`) with a compact `active_heads[]` list so live v9.2 SwissTable rehashes and deletions never lose historical version chains.
   - Verified `heap_allocs_during_exec == 0` via `mallinfo2()`.
2. **Fast-Path No-Reader Bypass (`fastpath_bypass_when_no_readers`)**:
   - When `active_readers == 0`, `used_heads == 0`, and `!in_tx`, writes update the live v9.2 SIMD SwissTable directly without touching the MVCC slab.
   - When the first write to a fast-path key occurs after a reader pins a snapshot, `gno_v98_record_version_write` seeds a committed epoch-0 base node from the pre-mutation live value so pinned readers stay 100% point-in-time consistent.
3. **O(1) Zero-Copy Snapshots & TX/Abort/Crash Isolation**:
   - `gno_v98_mvcc_snap_begin` pins `snap_epoch = current_epoch++` in O(1) (no table copy).
   - `gno_v98_mvcc_read_at_epoch` walks to the newest committed node (`!tx_tentative && write_epoch <= snap_epoch`), falling back to the live v9.2 SIMD SwissTable if the key has never been mutated since the earliest active snapshot.
   - Uncommitted TX writes carry `tx_tentative = 1` (invisible to all snapshot readers), are unlinked and returned to the free-list ring on `OP_TX_ABORT`, and `OP_CRASH_RECOVER` preserves pre-crash snapshots while recording post-recovery restored state.
4. **Epoch-Based Reclamation (`gno_v98_ebr_reclaim`)**:
   - Computes `min_active_epoch` across active readers, skips scans in O(1) via `last_reclaimed_min_epoch` when `min_active_epoch` has not advanced, short-circuits 1-node chains, and reclaims all superseded nodes strictly older than the newest committed node `<= min_active_epoch`. When `active_readers == 0` and `!in_tx`, drains all heads so subsequent writes re-enter fast-path bypass.

## Part A — 6 MVCC Snapshot OS Regimes (Quiet-Container `exec_p50_us` / `peak_version_nodes`)

| Regime | STW Full-Copy `p50` (µs) | MVCC No-GC `p50` (µs) | MVCC EBR-GC `p50` (µs) | MVCC EBR+FP `p50` (µs) | Snap Pin (µs, STW -> EBR+FP) | Peak Nodes (No-GC -> EBR+FP) | Avg / Max Chain Steps (EBR+FP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oltp_plus_frequent_snapshots_64k` | 26,813.26 | **2,806.66** (9.55×) | 4,856.35 (5.52×) | **4,702.14** (5.70×) | 20,641.95 -> **1.04** | 57,344 -> 55,552 | 0.44 / 1 |
| `hot_key_update_with_rolling_readers` | 582.31 | 581.45 (1.00×) | 637.72 (0.91×) | 623.36 (0.93×) | 90.55 -> **1.61** | **16,640 -> 1,792** (-89.2%) | 2.50 / 3 |
| `tx_abort_isolation_mvcc_stress` | 638.77 | 712.03 | 928.49 | 905.70 | 83.41 -> **0.86** | **11,883 -> 5,423** (-54.4%) | 2.05 / 12 |
| `mixed_htap_analytical_scan` | 1,757.97 | 2,090.76 | 2,215.78 | 2,163.01 | 18.79 -> **0.16** | **18,249 -> 7,098** (-61.1%) | 1.13 / 2 |
| `long_stalled_reader_gc_pin_negctrl` *(NegCtrl)* | 554.20 | 846.89 | 942.65 | 948.15 (0.59×) | 93.39 -> **1.50** | **16,640 -> 16,640** (pinned) | **17.75 / 65** |
| `write_heavy_no_readers_negctrl` *(NegCtrl)* | 748.87 | 2,838.55 | 2,181.13 (0.34×) | **879.81** (0.85×) | 0.00 -> 0.00 | **16,384 -> 0** | 0.00 / 0 |

- **Negative Control 1 (`long_stalled_reader_gc_pin_negctrl`)**: Pinning Reader 0 at `epoch=1` blocks EBR reclamation (`peak_version_nodes = 16,640`, identical to No-GC), amplifying average chain traversal by **7.1×** (`17.75` vs `2.50` steps) and max chain length by **21.7×** (`65` vs `3`), slowing total execution to `0.585×` vs STW.
- **Negative Control 2 (`write_heavy_no_readers_negctrl`)**: With 0 readers, always-on `mvcc_ebr_gc` pays a **2.91×** logging tax (`2,181.13 µs` vs `748.87 µs` v9.2 live baseline), whereas `mvcc_ebr_gc_fastpath` eliminates 100% of version allocations (`0` nodes) and reduces execution to `879.81 µs` (honest `+17.5%` dispatch/branch tax vs bare v9.2).

## Part B — Strict Verification

- **Total Oracle Checks**: `196 / 196` PASS (`0` mismatches)
- **Adversarial MVCC + TX/Abort/Crash/EBR Holdouts**: `80 / 80` PASS (`0` live mismatches vs `eval_v76_flat_vm_oracle`, `0 / 16,096` snapshot read mismatches vs `eval_v98_mvcc_oracle`)
- **EBR / Free-List Wrap-Around / Dirty-Read Primitives**: `ebr_primitives_pass == true`
- **Zero Malloc During Execution**: `heap_allocs_during_exec_total == 0`
- **ASan/UBSan (`-fsanitize=address,undefined -Wall -Wextra -Werror`)**: PASS
- **`make -C experiments/v98 host_verify` & `tests/test_v98.py`**: PASS (`6 / 6`)

## Part C — 4-Algorithm OOD Meta-Search

Minimizing `exec_p50_us + 0.05 * peak_version_nodes` over 12 `(gc_interval_ops, fastpath_bypass, simd_mode)` policies (5 seeds, budget 8, disjoint Train vs OOD):
- **STW Full-Copy SSE2 OOD Objective**: `95,813.82`
- **MVCC No-GC SSE2 OOD Objective**: `24,869.69`
- **Best OOD Policy**: `(gc_interval_ops=4096, fastpath_bypass=True, simd_mode=SSE2_128)` -> **`15,494.26`** (**6.184×** better than STW, **1.605×** better than MVCC No-GC)
- **Honest Train-to-OOD Shift**: Because Train consists of smaller-table regimes favoring frequent GC (`gc_interval_ops=256`), whereas OOD includes the 64k frequent-snapshot regime where `gc_interval_ops=256` pays heavy EBR-scan overhead, `RS`/`ES`/`BO-GP-EI` reach median OOD `44,938.38` (`2.132×` vs STW, `190.03%` regret) and `UCB1-Bandit` reaches `39,600.11` (`2.420×` vs STW, `155.58%` regret) — demonstrating why GC interval must scale with table working-set size.

## Commands

```bash
make -C experiments/v98 host_verify
PYTHONPATH=. python3 -m unittest tests/test_v98.py -v
PYTHONPATH=. python3 experiments/v98/experiment.py
```
