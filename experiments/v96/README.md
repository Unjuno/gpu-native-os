# GPU-Native OS v9.6 (`GNO-V96-PERSISTENT-WORKQUEUE-QOS-OS`)

**Lock-Free Persistent Multi-Tenant Syscall Ring Queue with Preemptive Micro-Quantum QoS Scheduling, Bounded Aging Anti-Starvation, and 16-Lane Hardware SIMD Execution**

## Architecture

1. **Composition with v9.2 16-Lane SIMD SwissTable (`../v92/gno_v92_simd_swisstable_os.cuh`)**:
   - Cleanly composes v9.2's 16-lane hardware SIMD control-byte probing (`SSE2_128` / portable `SWAR64` / CUDA `__ballot_sync`) and v8.7/v9.0 shard mapping without symbol collisions.
2. **Lock-Free Persistent Multi-Tenant Syscall Ring Queue (`GnoV96WorkQueue`)**:
   - Zero-malloc fixed-capacity power-of-2 ring buffers (`GNO_V96_RING_CAP = 4096`) for `HI_PRIO` (interactive TX/IPC tenants) and `LO_PRIO` (bulk background tenants).
   - Deterministic ticket counter (`next_commit_seq`) assigns exact global execution indices (updating `OP_IPC_PUSH.c = commit_seq` in the realized trace) so every run is 100% bit-exact verifiable against Pure-Python `eval_v76_flat_vm_oracle` (`0/N` mismatches).
3. **Preemptive Micro-Quantum QoS Scheduler (`gno_v96_schedule_next_quantum`)**:
   - **TX-Safe Quantum Slicing (`gno_v96_find_tx_safe_quantum_end`)**: Slices long `LO_PRIO` bulk streams at micro-quantum boundaries (`quantum_ops ∈ {256, 1024, 4096}`), automatically extending past an open `OP_TX_BEGIN` to its matching `OP_TX_COMMIT` / `OP_TX_ABORT` / `OP_CRASH_RECOVER` so interactive `HI_PRIO` TXs never interleave mid-transaction.
   - **Three Scheduling Policies**:
     - `V96_SCHED_FIFO_NONPREEMPT`: Baseline non-preemptive FIFO by arrival order (severe head-of-line blocking on interactive TXs).
     - `V96_SCHED_STRICT_PRIO_PREEMPT`: Preempts `LO_PRIO` at TX-safe micro-quantum boundaries with strict priority (low interactive P99, but starves `LO_PRIO` under `HI_PRIO` floods).
     - `V96_SCHED_AGING_QOS_PREEMPT`: Preemptive micro-quantum + **Bounded Aging Anti-Starvation (`aging_limit`)**, forcing a `LO_PRIO` quantum every `aging_limit` consecutive `HI_PRIO` grants while `LO_PRIO` is waiting (`max_lo_starvation_gap <= aging_limit`).
   - **Zero Heap Allocations During Execution**: All ring buffers, shard slabs, undo logs, and latency buffers are pre-allocated prior to kernel execution (`heap_allocs_during_exec == 0`).
4. **Dual-Target CUDA SM80/SM90 Persistent Kernel (`gno_v96_cuda_persistent_os_kernel`)**:
   - Verified on host via `make host_verify` (`-Wall -Wextra -Werror`) and targetable for physical NVIDIA GPUs via `make sm80` / `make sm90`.

## Hardware & Measurement Honesty

- `execution_domain`: `cpu_emulated_x86_64` (2 vCPUs, SSE2)
- `physical_gpu_ready`: `false` (`NO_NVCC`, `NO_Z3`)
- All latency and throughput numbers below are measured via `std::chrono::steady_clock` in a quiet host x86_64 CPU emulation container. Physical CUDA SM80/SM90 persistent work-queue kernel measurements require NVIDIA GPU hardware (`make sm80` / `make sm90`).

## Quiet-Container Verified Results (`experiments/v96/summary-v96.json`)

### Part B — Bit-Exactness & Memory Safety
- **Total Oracle Checks**: `192 / 192` (`0` mismatches vs Pure-Python `eval_v76_flat_vm_oracle` on realized committed traces)
- **Adversarial Multi-Tenant TX/Abort/Crash/IPC Holdouts**: `80 / 80` bit-exact (`0` mismatches across 10 seeds × 2 shard counts × 4 policy/SIMD configs)
- **Lock-Free Ring & TX-Safe Quantum Primitives**: `PASS` (`ring_primitives_pass = true`)
- **Heap Allocations During Kernel Execution**: `0` (`heap_allocs_during_exec_total = 0`)
- **ASan/UBSan (`-Wall -Wextra -Werror`)**: `PASS`

### Part A — 6 Multi-Tenant OS Regimes (`hi_p99_us` / `max_lo_starvation_gap`)

| Regime | FIFO Baseline HI P99 (µs) | Strict Prio q=1024 HI P99 (µs / gap) | Aging QoS q=1024 a=4 HI P99 (µs / gap) | Aging QoS q=256 a=4 HI P99 (µs / gap) | HI P99 Reduction (q=256 vs FIFO) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `interactive_tx_under_64k_bulk_scan` | 804.22 | 15.82 / `2` | 20.44 / `2` | **4.18** / `1` | **192.40×** |
| `bursty_mixed_4tenant_qos` | 485.67 | 12.28 / `4` | 12.55 / `4` | **4.07** / `4` | **119.33×** |
| `heavy_131k_bulk_with_periodic_tx` | 1,630.91 | 20.36 / `1` | 17.07 / `1` | **5.15** / `1` | **316.68×** |
| `high_load_collision_bulk_plus_tx` | 278.16 | 10.55 / `2` | 11.46 / `2` | **2.31** / `1` | **120.42×** |
| `starvation_hi_flood_negctrl` | 117.26 | 49.99 / `180` | 118.93 / `4` | 113.78 / `4` | Anti-starvation (`180 → 4` gap) |
| `tiny_quantum_overhead_negctrl` | — (pure LO: 801.02 µs) | — (889.28 µs) | — (918.29 µs) | — (904.97 µs) | Honest **+13.0%** pure-LO dispatch tax |

- On `starvation_hi_flood_negctrl` (90% HI-PRIO flood), `strict_prio_q1024` starves `LO_PRIO` for **180 consecutive HI dispatches** (`lo_max_us = 244.82 µs`), whereas `aging_qos_q1024_a4` strictly bounds `max_lo_starvation_gap = 4` and finishes `LO_PRIO` in **68.55 µs** (**3.57×** faster LO completion) at an honest HI P99 trade-off (`49.99 → 118.93 µs`).

### Part C — 4-Algorithm OOD Meta-Search (12 Policies, 5 Seeds)
- Search space: `quantum_ops ∈ {256, 1024, 4096}` × `aging_limit ∈ {2, 8}` × `simd_mode ∈ {SCALAR, SSE2_128}`
- Composite QoS objective: `hi_p99_us + 0.15 * total_exec_p50_us`
- FIFO SSE2 OOD QoS Cost: `1,900.25` vs OOD Best Policy `(quantum_ops=1024, aging_limit=8, simd_mode=SSE2_128)` QoS Cost `497.90` (**3.817×** QoS improvement over FIFO); `RS`, `ES`, and `BO-GP-EI` all reach `500.31` (`0.48%` regret, `3.798×` vs FIFO), `UCB1-Bandit` reaches `505.51` (`1.53%` regret).

## Commands

```bash
make -C experiments/v96 host_verify
PYTHONPATH=. python3 -m unittest tests/test_v96.py -v
PYTHONPATH=. python3 experiments/v96/experiment.py
```
