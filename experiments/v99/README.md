# GPU-Native OS v9.9 (`GNO-V99-UNIFIED-HTAP-QOS-MVCC-OS`)

**Unified Zero-Malloc 16-Lane Hardware SIMD SwissTable HTAP + QoS + MVCC OS Engine**, directly solving the two real bottlenecks exposed in v9.7 and v9.8:
1. **Hybrid Interrupt-Peek + AIMD QoS Preemption** (solving v9.7's `101.70 µs` step-burst wake-up spike)
2. **Working-Set-Adaptive Incremental EBR GC** (solving v9.8's `190.03%` Train-to-OOD scale-shift regret on fixed `gc_interval_ops`)

- **Date**: 2026-12-12
- **Execution Domain**: `cpu_emulated_x86_64` (`physical_gpu_ready = false`; `NO_NVCC`, `NO_Z3`; 2-vCPU x86_64 container with SSE2). Dual-target CUDA SM80/SM90 persistent kernel (`gno_v99_cuda_unified_htap_os_kernel`) is included and buildable on NVIDIA GPU hardware via `make -C experiments/v99 sm80` / `sm90`.

## Architecture

1. **Hybrid Interrupt-Peek + AIMD QoS Preemption (`GnoV99UnifiedSchedCtrl`)**:
   - Retains v9.7's AIMD dynamic quantum (`q_min..q_max`, default `256..8192`) for high LO bulk throughput, PLUS an ultra-cheap `peek_stride` (e.g. `128` or `256` ops) interrupt check inside LO quanta (`!gno_v96_ring_empty(&q->hi_ring)`).
   - Yields immediately to arriving `HI_PRIO` OLTP transactions at TX-safe boundaries (`!st->in_tx`), snapping `cur_quantum = q_min`. If a LO transaction is mid-TX when HI arrives, preemption is deferred (`tx_deferred_interrupts`) until `OP_TX_COMMIT` / `OP_TX_ABORT` so tenant TX isolation is never broken.
   - Preserves bounded aging anti-starvation (`max_lo_starvation_gap <= aging_limit`) by disabling mid-quantum interrupt-yield during aging-forced `q_min` LO slices.
2. **Working-Set-Adaptive Incremental EBR GC (`GnoV99UnifiedEbrCtrl`)**:
   - Dynamically scales the EBR GC trigger interval with `used_heads`:
     `adaptive_gc_interval = clamp(gc_scale_factor * used_heads, gc_min, gc_max)`
     amortizing O(`used_heads`) scan overhead to O(1) per write across both 256-key hot tables and 64k-key tables.
   - Bounds every EBR GC tick (both active-reader sweeps and zero-reader drains) by a cursor-based incremental `ebr_head_budget` across `active_heads[]`, preventing GC pauses from spiking HI tail latency.
3. **Full Unified HTAP Concurrency & Zero-Malloc Verification**:
   - HI interactive OLTP transactions + LO bulk writes + O(1) zero-copy MVCC snapshots (`GnoV98MvccSlab`), full TX/Abort/Crash isolation, zero dirty reads, fast-path no-reader bypass, `CLOCK_THREAD_CPUTIME_ID` jitter-free timing, and `mallinfo2()` zero-malloc proof (`heap_allocs_during_exec == 0`).

## Part A — 6 Unified HTAP + QoS + MVCC Regimes (Quiet-Container `CLOCK_THREAD_CPUTIME_ID`)

| Regime | FIFO+STW HI P99 (µs) | v9.7 AIMD+FixedEBR HI P99 (µs) | v9.9 Unified HI P99 (µs) | HI P99 Speedup (v9.9 vs v9.7) | Total Exec `p50` (µs, FIFO -> v9.7 -> v9.9) | Max Heads/Tick (v9.7 -> v9.9) | Peak Nodes (v9.7 -> v9.9) |
|---|---:|---:|---:|---:|---|---:|---:|
| `htap_oltp_hi_plus_64k_lo_plus_snapshots` | 44,685.58 | 171.87 | **39.76** | **4.32×** | 46,480.41 -> 18,937.13 -> **12,485.15** (3.72×) | 55,946 -> **256** | 56,184 -> 57,231 |
| `adversarial_step_burst_wakeup_plus_mvcc` | 1,405.24 | 1,145.78 | **31.36** | **36.54×** | 2,580.38 -> 3,609.73 -> 3,203.77 | 12,026 -> **256** | 17,781 -> 32,802 |
| `hot_key_rolling_htap_mixed_qos` | 1,422.45 | 24.13 | **12.34** | **1.96×** | 1,515.90 -> 1,411.60 -> **1,395.66** (1.09×) | 256 -> **256** | 1,560 -> **1,164** |
| `tx_abort_isolation_under_qos_preemption` | 2,005.10 | 66.68 | **35.60** | **1.87×** | 2,213.78 -> 2,432.26 -> 2,293.95 | 1,024 -> **256** | 2,901 -> 4,777 |
| `stalled_htap_reader_under_hi_burst_negctrl` *(NegCtrl)* | 1,108.43 | 54.21 | **25.08** | **2.16×** | 1,164.99 -> 1,398.37 -> 1,557.14 (0.75×) | 256 -> **256** | 9,078 -> 9,006 |
| `pure_lo_64k_zero_hi_zero_reader_negctrl` *(NegCtrl)* | — | — | — | — | 992.43 -> 1,165.11 -> **927.97** (1.07×) | 0 -> 0 | 0 -> 0 |

- **Wake-Up Spike Elimination (`adversarial_step_burst_wakeup_plus_mvcc`)**: First-HI wake-up latency drops from **1,416.54 µs** (FIFO+STW) and **1,138.37 µs** (v9.7 AIMD + fixed EBR) down to **13.13 µs** (**86.7× faster wake-up**), and HI P99 drops **36.54×** (`1,145.78 µs -> 31.36 µs`).
- **Negative Control 1 (`stalled_htap_reader_under_hi_burst_negctrl`)**: Pinning Reader 0 at epoch=1 honestly blocks EBR reclamation (`peak_version_nodes = 9,006`, total exec `0.748×` vs FIFO+STW), while incremental EBR + interrupt-peek still cuts HI P99 by **2.16×** (`54.21 µs -> 25.08 µs`).
- **Negative Control 2 (`pure_lo_64k_zero_hi_zero_reader_negctrl`)**: With 0 HI tasks and 0 readers, fast-path bypass achieves `0` MVCC allocations and `0` heap allocs (`927.97 µs`, `1.069×` vs FIFO `992.43 µs`).

## Part B — Strict Verification

- **Total Oracle Checks**: `190 / 190` PASS (`0` mismatches)
- **Adversarial Unified Holdouts**: `80 / 80` PASS (`0` live mismatches vs `eval_v76_flat_vm_oracle`, `0 / 4,800` snapshot read mismatches vs `eval_v98_mvcc_oracle` on the executed serialized stream)
- **Unified Primitives Self-Test**: `unified_primitives_pass == true`
- **Zero Malloc During Execution**: `heap_allocs_during_exec_total == 0`
- **ASan/UBSan (`-fsanitize=address,undefined -Wall -Wextra -Werror`)**: PASS
- **`make -C experiments/v99 host_verify` & `tests/test_v99.py`**: PASS (`6 / 6`)

## Part C — 4-Algorithm OOD Meta-Search

Minimizing `hi_p99_us + 0.10 * total_exec_p50_us + 0.05 * peak_version_nodes` over 12 `(peek_stride, gc_scale_factor, ebr_head_budget)` policies (5 seeds, budget 8, disjoint Train vs OOD spanning both 256-key hot tables and 64k-key tables):
- **FIFO+STW OOD Objective**: `54,989.70`
- **v9.7 AIMD + Fixed EBR OOD Objective**: `8,350.51`
- **Best OOD Policy**: `(peek_stride=128, gc_scale_factor=1, ebr_head_budget=512)` -> **`6,332.40`** (**8.684×** vs FIFO+STW, **1.319×** vs v9.7 AIMD+FixedEBR)
- **Scale-Shift Regret Collapse**: `RS` and `BO-GP-EI` reach **0.00% OOD regret** (`6,332.40`), `ES` reaches **15.19%** (`7,294.24`), and `UCB1-Bandit` reaches **18.83%** (`7,524.52`) — down from **190.03%** in v9.8's fixed `gc_interval_ops`.

## Commands

```bash
make -C experiments/v99 clean && make -C experiments/v99 host_verify
PYTHONPATH=. python3 -m unittest tests/test_v99.py -v
PYTHONPATH=. python3 experiments/v99/experiment.py
```
