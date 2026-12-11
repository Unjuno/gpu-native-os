# GPU-Native OS v9.5 (`GNO-V95-SUBCHUNK-FUSED-ADAPTIVE-OS`)

**Reuse-Aware Adjacent-Chunk Super-Plan Fusion + L1-Resident Sub-Chunk Micro-Window Coalescing + 16-Lane SIMD/Warp-Ballot SwissTable**

## Scientific Motivation
Directly resolves both measured bottlenecks of `v9.3` (`experiments/v93/summary-v93.json`):
1. **8x Reuse Barrier Overhead (`phase_shift_4regime_x8`)**: In `v9.3`, 7 parallel `COPY32_PAR_SIMD` chunks per reuse paid 7x worker barrier overhead (`56` barriers across 8 reuses), losing to monolithic `v9.2`.
2. **Nyquist Chunk-Granularity Limit (`high_freq_alternating_negctrl_x1`)**: 256-op alternating hot/cold phases inside 8192-op chunks caused macro-level `Coal=0`, missing all sub-chunk hot bursts.

## Architecture
`v9.5` composes `../v93/gno_v93_unified_chunk_simd_os.cuh` cleanly without symbol collisions and adds:
1. **Reuse-Aware Adjacent-Chunk Super-Plan Fusion (`gno_v95_fuse_chunk_plans`)**: When `expected_reuse >= fuse_reuse_min` (default `2`) and within `plan_mem_budget_bytes`, fuses adjacent `COPY32_PAR_SIMD` chunks with matching `needs_undo` into a single merged parallel super-plan with one barrier-free epoch per fused run (`chunks=10 -> fused=4`, cutting parallel worker dispatches from `7x` to `1x` per reuse while preserving mid-stream coalescing and snapshot elision).
2. **Sub-Chunk Micro-Window Coalescer (`gno_v95_subchunk_window_coalesce`)**: For chunks where macro coalescing is OFF (`ends_before_crash == 0`), scans in zero-malloc `micro_win_ops` (default `256`-op) windows using a 64-slot L1/register-resident local probe and a 1024-entry L1-resident generation-stamped hash table (`uint32_t gen` O(1) reset — zero `memset` per window). Coalesces only hot micro-windows (`local_dup_ratio >= micro_dup_thresh`), bypassing cold windows with zero copy while preserving 100% bit-exactness across `TX`/`SNAPSHOT`/`CRASH`/`IPC` boundaries.
3. **Dual-Target CUDA SM80/SM90 Kernel (`gno_v95_cuda_fused_subchunk_kernel`)** + **CFS-Stall-Free `SpinWorkerV95`** + **Zero Heap Allocations During Execution** (`heap_allocs_during_exec == 0`).

## Hardware & Verification Honesty
- **Execution Domain**: `cpu_emulated_x86_64` (`physical_gpu_ready = false`, `NO_NVCC`, `NO_Z3`, 2-vCPU container). Physical SM80/SM90 measurements require an NVIDIA GPU via `make -C experiments/v95 sm80` / `sm90`.
- **Oracle Verification**: `284 / 284` bit-exact checks (`0` mismatches) against Pure-Python `eval_v76_flat_vm_oracle`, including `80 / 80` adversarial TX/crash holdouts.
- **Sanitizers & Build**: `ASan/UBSan` PASS (unbounded + RAM-capped) and `g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror` clean (`make -C experiments/v95 host_verify`).

## Quiet-Container Verified Results (`experiments/v95/summary-v95.json`)

| Regime | v9.5 (µs) | v9.3 (µs) | v9.2 (µs) | v9.5 Structural Telemetry |
| --- | ---: | ---: | ---: | --- |
| `hidden_burst_negctrl_x1` | 1,688.18 | 1,665.15 | 2,068.85 | `mw=11/224`, `kv=56,224/65,536`, `0.0 KiB` |
| `phase_shift_4regime_x1` | 1,546.32 | 1,495.30 | 1,920.89 | `chunks=10`, `kv=52,418/80,384`, `0.0 KiB` |
| `phase_shift_4regime_x8` | **8,604.34** | 12,920.30 | 11,110.16 | `chunks=10->fused=4`, `ep_par=1`, `1,066.56 KiB` (**1.502× vs v9.3, 1.291× vs v9.2**) |
| `large_uniform_262k_ram1mb_x1` | 4,156.17 | 3,912.25 | 4,531.85 | `0.0 KiB` RAM cap PASS (`mw=0/1,024`) |
| `high_freq_alternating_negctrl_x1` | **1,098.25** | 1,245.00 | 1,555.40 | `mw=128/256`, `kv=34,816/65,536` (**Nyquist broken: 1.134× vs v9.3, 1.416× vs v9.2**) |
| `adversarial_random_cold_negctrl_x1` | 1,713.75 | 1,636.54 | 1,946.36 | `mw=0/256` zero-copy bypass (honest **+4.7%** scan tax) |
| **Suite Total (6 Regimes)** | **18,807.01** | 22,874.54 | 23,133.52 | **1.216× vs v9.3**, **1.230× vs v9.2**, **1.536× vs v9.1** (`28,878.67 µs`) |

- **Part C — 4-Algorithm OOD Meta-Search (12 Policies, 5 Seeds)**: All 4 algorithms (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`) converge to `16,129.57 µs` (`0.0%` OOD regret; `1.234×` vs v9.3, `1.239×` vs v9.2, `1.483×` vs v9.1) selecting `(micro_win_ops=256, micro_dup_thresh=0.30, fuse_reuse_min=2)`.

## Reproduce
```bash
make -C experiments/v95 host_verify
PYTHONPATH=. python3 -m unittest tests/test_v95.py -v
PYTHONPATH=. python3 experiments/v95/experiment.py
```
