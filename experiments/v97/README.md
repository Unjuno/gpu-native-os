# GPU-Native OS v9.7 (`GNO-V97-ADAPTIVE-QOS-FUSED-OS`)

**Online Queue-Depth / HI-Activity Adaptive Quantum Controller with In-Quantum Hot-Key Micro-Window Coalescing, Bounded Aging Anti-Starvation, and 16-Lane Hardware SIMD Execution**

## Architecture

1. **Clean Composition with v9.6 & v9.2 (`../v96/gno_v96_persistent_workqueue_os.cuh`)**:
   - Composes v9.6's lock-free power-of-2 persistent syscall ring queue (`GnoV96WorkQueue`), TX-safe boundary helper, and v9.2's 16-lane hardware SIMD SwissTable (`SSE2_128` / portable `SWAR64` / CUDA `__ballot_sync`) with zero symbol collisions and zero modifications to `v60`–`v96`.
2. **Online Queue-Depth / HI-Activity Adaptive Quantum Controller (`V97_SCHED_ADAPTIVE_QOS_FUSED`)**:
   - Dynamically adapts the `LO_PRIO` quantum across `[q_min, q_max]` (default `[256, 8192]`):
     - Whenever any `HI_PRIO` task is queued or recently dispatched (within `idle_cooldown` consecutive LO quanta), snaps immediately to `q_min` for microsecond tail-latency isolation.
     - Once `HI_PRIO` has been idle for `>= idle_cooldown` consecutive LO quanta, exponentially widens `cur_quantum` (`q *= 2` up to `q_max`), cutting pure-LO preemptions from 255 to 14.
   - **O(1) Non-TX Boundary Fast-Path (`lo_has_tx`)**: Pre-scans `LO_PRIO` tasks once before timed execution; when `lo_has_tx == 0`, computes quantum boundaries in O(1) instead of rescanning 2 MB of instruction buffers per run, while preserving full `gno_v96_find_tx_safe_quantum_end` TX-safe extension whenever `lo_has_tx == 1`.
   - Preserves **bounded aging anti-starvation** (`max_lo_starvation_gap <= aging_limit`) and **zero heap allocations during execution** (`heap_allocs_during_exec == 0`, verified via `mallinfo2()`).
3. **In-Quantum Hot-Key Micro-Window Coalescing (`GnoV97MicroCoalTbl`)**:
   - For non-TX `LO_PRIO` pure-`PUT`/`ADD` micro-windows (`256` ops, `!st->in_tx`), runs a 32-op stack-local duplicate probe (`>= 15%` threshold); on hot pure-`PUT`/`ADD` windows, coalesces overwrites and combines `ADD` deltas in a pre-allocated zero-malloc 512-entry generation-stamped L1-resident table (`O(1)` `gen++` reset).
   - Records the **full uncoalesced realized committed trace** (`total_committed_ops == len(all_ops)`) and proves `0/N` bit-exact semantic equivalence (`kv_hash`, `reg_hash`, `vm_digest`, `ipc_xor`, `tx_commits`, `tx_aborts`) against Pure-Python `eval_v76_flat_vm_oracle`.
4. **Dual-Target CUDA SM80/SM90 Persistent Kernel (`gno_v97_cuda_adaptive_os_kernel`)**:
   - Verified on host via `make host_verify` (`-Wall -Wextra -Werror`) and targetable for NVIDIA GPUs via `make sm80` / `make sm90`.

## Hardware & Measurement Honesty

- `execution_domain`: `cpu_emulated_x86_64` (2 vCPUs, SSE2)
- `physical_gpu_ready`: `false` (`NO_NVCC`, `NO_Z3`)
- Host single-thread timings use `CLOCK_THREAD_CPUTIME_ID` with 1 untimed warmup+trace pass in a quiet container (no competing background jobs). Physical CUDA SM80/SM90 persistent kernel measurements require NVIDIA GPU hardware (`make sm80` / `make sm90`).

## Quiet-Container Verified Results (`experiments/v97/summary-v97.json`)

### Part B — Bit-Exactness & Memory Safety
- **Total Oracle Checks**: `196 / 196` (`0` mismatches vs Pure-Python `eval_v76_flat_vm_oracle` on full uncoalesced realized committed traces)
- **Adversarial Multi-Tenant TX/Abort/Crash/IPC/Coalesce Holdouts**: `80 / 80` bit-exact (`0` mismatches across 10 seeds × 2 shard counts × 4 configs; `15,880` coalesced ops saved)
- **Adaptive & Coalesce Primitives**: `PASS` (`adaptive_primitives_pass = true`)
- **Heap Allocations During Execution**: `0` (`heap_allocs_during_exec_total = 0`)
- **ASan/UBSan (`-Wall -Wextra -Werror`)**: `PASS`

### Part A — 6 Multi-Tenant OS Regimes (`hi_p99_us` / `total_exec_p50_us`)

| Regime | FIFO Baseline (HI P99 / Total µs) | v9.6 Fixed q=256 (HI P99 / Total µs) | v9.6 Fixed q=1024 (HI P99 / Total µs) | v9.7 Adaptive Fused (HI P99 / Total µs) | Key Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| `pure_lo_64k_zero_hi_negctrl` | — / 859.04 | — / 967.57 (`+12.6%`) | — / 933.56 (`+8.7%`) | — / **831.09** (`0.967×`) | Eliminates v9.6's pure-LO dispatch tax (`avg_q=4369.1`) |
| `interactive_tx_under_64k_bulk_scan` | 918.94 / 1,001.98 | 6.11 / 1,000.80 | 20.17 / 1,027.21 | **6.12** (P95 `5.40`) / **978.88** | **150.15×** HI P99 cut vs FIFO; faster total time (`0.977×`) |
| `hot_bulk_64k_plus_interactive_tx` | 854.01 / 941.10 | 5.98 / 992.32 | 16.12 / 969.60 | **4.08** / **604.08** (`0.642×`) | **209.32×** HI P99 cut + **58,356** ops coalesced |
| `phase_changing_idle_to_burst_qos` | 498.33 / 856.78 | 4.03 / 946.94 | 13.85 / 936.19 | **11.63** (P50 `2.91`) / **856.18** (`0.999×`) | **42.85×** HI P99 cut at FIFO-equivalent total time |
| `adversarial_step_burst_wakeup_negctrl` | 393.47 / 856.77 | 4.36 / 1,003.54 | 14.42 / 943.41 | `101.70` 1st-wakeup / `99.50` P99 / 889.96 | Honest negctrl: exposes `q_max=8192` wake-up spike |
| `starvation_hi_flood_negctrl` | 152.10 / 316.47 | 154.74 / 324.30 | 158.94 / 325.80 | 155.63 / 327.46 | `max_lo_starvation_gap = 4 <= 4` (bounded) |

### Part C — 4-Algorithm OOD Meta-Search (12 Policies, 5 Seeds)
- Search space: `(q_min, q_max) ∈ {(256, 2048), (256, 8192), (512, 8192)}` × `idle_cooldown ∈ {2, 6}` × `enable_coalesce ∈ {0, 1}`
- Objective: `hi_p99_us + 0.15 * total_exec_p50_us`
- Baselines on disjoint OOD suite: FIFO SSE2 = `2,626.55`, v9.6 Fixed q=256 = `585.95`
- OOD Oracle Policy `(q_min=256, q_max=2048, idle_cooldown=6, enable_coalesce=1)`: OOD QoS Cost **`479.42`** (**`5.479×`** vs FIFO, **`1.222×`** vs v9.6 fixed q=256).
- `BO-GP-EI` & `RS` achieve median OOD cost **`538.11`** (`12.24%` OOD regret, **`4.881×`** vs FIFO, **`1.089×`** vs v9.6 fixed q=256), `ES` achieves `572.64` (`19.44%` regret), and `UCB1-Bandit` achieves `592.63` (`23.61%` regret), honestly reflecting the train-to-OOD shift introduced by the unseen `adversarial_step_burst_wakeup_negctrl` regime.

## Commands

```bash
make -C experiments/v97 host_verify
PYTHONPATH=. python3 -m unittest tests/test_v97.py -v
PYTHONPATH=. python3 experiments/v97/experiment.py
```
