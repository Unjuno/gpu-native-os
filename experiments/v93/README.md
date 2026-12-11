# GPU-Native OS v9.3 (`GNO-V93-UNIFIED-CHUNK-SIMD-OS`)

**Unified TX-Safe Mid-Stream Adaptive Chunking + 16-Lane SIMD/Warp-Ballot SwissTable + CFS-Stall-Free Hybrid Spin-Sleep Worker**

## Architecture
`v9.3` composes `../v91/gno_v91_midstream_adaptive_os.cuh` and `../v92/gno_v92_simd_swisstable_os.cuh` without symbol conflicts and eliminates `v9.1`'s measured 2-vCPU Linux CFS yield-stall bottleneck (`62.15 ms` on `large_uniform_262k_ram1mb_x1`):

1. **Single-Pass TX-Safe Chunker (`gno_v93_partition_tx_safe_chunks`)**: Fuses TX-boundary scanning (`tx_depth == 0`) and `OP_CRASH_RECOVER` lookahead (`ends_before_crash`) into one $O(n)$ forward pass, with `OP_IPC_PUSH` global index fixup.
2. **16-Lane Hardware SIMD / Warp-Ballot SwissTable Across All Chunk Paths**: Uses `SSE2_128` (`_mm_cmpeq_epi8` + `_mm_movemask_epi8`), `SWAR64`, or CUDA `__ballot_sync(0xFFFFu, ...)` with N-way software prefetching across `DIRECT_SERIAL_SIMD`, `COPY32_PAR_SIMD`, and `REF8_PAR_SIMD`.
3. **CFS-Stall-Free Hybrid Spin-Then-Sleep Worker (`SpinWorkerV93`)**: Uses a `memory_order_seq_cst` Dekker handshake between spin-polling and `std::condition_variable` parking so idle periods burn 0% vCPU while avoiding premature `sched_yield()` CFS stalls on 2-vCPU containers.
4. **Adaptive Chunk-Dispatch Policy (`gno_v93_decide_chunk`)**: Routes 1-shot chunks below `par_dispatch_min_ops` (default `16384`) and barrier-heavy chunks to `DIRECT_SERIAL_SIMD` (`0 KiB` scatter RAM, zero worker wakeups), while dispatching multi-reuse (`expected_reuse >= 2`) or large chunks to `COPY32_PAR_SIMD` / `REF8_PAR_SIMD` under strict `plan_mem_budget_bytes` compliance (`<= 256 KiB` for 8k chunks).

## Hardware & Verification Honesty
- **Execution Domain**: `cpu_emulated_x86_64` (`physical_gpu_ready = false`, `NO_NVCC`, `NO_Z3`, 2-vCPU container). Physical SM80/SM90 measurements require an NVIDIA GPU via `make -C experiments/v93 sm80` / `sm90`.
- **Oracle Verification**: `254 / 254` bit-exact checks (`0` mismatches) against Pure-Python `eval_v76_flat_vm_oracle`, including `80 / 80` adversarial TX/crash holdouts.
- **Sanitizers & Build**: `ASan/UBSan` PASS (unbounded + RAM-capped) and `g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror` clean (`make -C experiments/v93 host_verify`).

## Part A: 6-Regime Quiet-Container Benchmark (`effective_e2e_us` p50, lower is better)

| Regime | `v93_unified_chunk_simd` | `v91_scalar_chunk_legacy` | `v90_global_scalar` | `v92_global_simd` | `v93` Peak Scatter | `v92` Peak Scatter | `v93` Chunks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `hidden_burst_negctrl_x1` (65k) | 1,881.44 us | **1,743.56 us** | 3,171.06 us | 2,128.09 us | **0.0 KiB** | 2,048.0 KiB | `8 (D=8, Coal=1)` |
| `phase_shift_4regime_x1` (80k) | **1,781.54 us** | 2,553.55 us | 2,685.49 us | 2,145.41 us | **0.0 KiB** | 2,512.0 KiB | `10 (D=10, Coal=4)` |
| `phase_shift_4regime_x8` (80k x8) | 14,069.63 us | 13,628.70 us | 11,497.72 us | **8,276.87 us** | **1,065.12 KiB** | 2,512.0 KiB | `10 (D=3, C32=7, Coal=4)` |
| `large_uniform_262k_ram1mb_x1` (262k, 1 MiB cap) | **4,591.94 us** | 8,971.79 us | 5,225.32 us (FAIL) | 4,294.35 us (FAIL) | **0.0 KiB (PASS)** | 2,048.0 KiB (FAIL) | `32 (D=32, Coal=0)` |
| `high_load_collision_131k_x1` (131k) | 1,916.33 us | 4,543.93 us | 2,401.26 us | **1,881.50 us** | **0.0 KiB** | 4,096.0 KiB | `16 (D=16, Coal=0)` |
| `high_freq_alternating_negctrl_x1` (65k, Nyquist) | 1,336.10 us | 2,383.13 us | 1,277.43 us | **1,124.30 us** | **0.0 KiB** | 2,048.0 KiB | `8 (D=8, Coal=0)` |
| **Suite Total** | **25,576.97 us** | 33,824.67 us | 26,258.28 us | **19,850.52 us** | — | — | **1.322x vs v9.1, 1.027x vs v9.0, 0.776x vs v9.2** |

- On `large_uniform_262k_ram1mb_x1`, `v9.3` runs in **4.59 ms** with **0.0 KiB** scatter RAM (**13.5x faster** than `v9.1`'s original `62.15 ms` CFS-stalled run and `1.954x` faster than `v91_scalar_chunk_legacy`), strictly complying with the 1 MiB plan-RAM cap where monolithic `v9.0` and `v9.2` fail at `2,048 KiB`.
- On `phase_shift_4regime_x1`, `v9.3` leads all three baselines (`1,781.54 us` vs `v9.2` `2,145.41 us`, `v9.1` `2,553.55 us`, `v9.0` `2,685.49 us`) at `0.0 KiB` scatter RAM.
- **Honest Trade-Offs**: On 8x reuse (`phase_shift_4regime_x8`), monolithic `v9.2` (`8,276.87 us` at `2,512 KiB`) outperforms chunked `v9.3` (`14,069.63 us` at `1,065.12 KiB`) because 7 parallel chunks per reuse pay 7x worker barrier overhead vs 1 monolithic pass; on `high_freq_alternating_negctrl_x1` (256-op phases << 8192-op chunks), chunk-level coalescing cannot isolate sub-chunk phase flips (`Coal=0`, Nyquist limit).

## Part C: 4-Algorithm OOD Meta-Search (5 Seeds, 12 Policies)
- **Disjoint OOD Best Policy**: `chunk_ops=8192`, `simd_mode=SSE2_128`, `par_dispatch_min_ops=16384` -> `10,514.60 us` (vs OOD baselines: `v91_scalar_chunk_legacy = 18,999.51 us`, `v90_global_scalar = 15,929.10 us`, `v92_global_simd = 12,154.23 us`).
- **4 Algorithms**: `evolutionary_es` achieves `12,094.32 us` median OOD (`1.571x` vs v9.1, `1.317x` vs v9.0, `1.005x` vs v9.2; `15.02%` regret), while `RS`, `BO-GP-EI`, and `UCB1-Bandit` achieve `12,972.73 us` (`1.465x` vs v9.1, `1.228x` vs v9.0, `0.937x` vs v9.2; `23.38%` regret).

## Reproduce
```bash
make -C experiments/v93 host_verify
PYTHONPATH=. python3 -m unittest tests/test_v93.py -v
PYTHONPATH=. python3 experiments/v93/experiment.py
```
