# v9.2 — `GNO-V92-SIMD-WARP-BALLOT-SWISSTABLE-OS`

## Overview
`v9.2` upgrades the core KV SwissTable control-byte probe from scalar loops (`v8.6`–`v9.0`) to a **dual-target 16-lane hardware bitmask primitive** (`gno_v92_match_group16`, `gno_v92_match_empty16`, `gno_v92_match_empty_or_deleted16`):
- **CUDA SM80/SM90**: warp-cooperative `__ballot_sync` 16-lane match.
- **x86_64 Host**: 128-bit **SSE2** (`_mm_loadu_si128` + `_mm_cmpeq_epi8` + `_mm_movemask_epi8` + `__builtin_ctz`).
- **Portable Fallback**: borrow-free 64-bit **SWAR** (`~(((x & 0x7F...) + 0x7F...) | x) & 0x80...`).
Combined with ring-buffered pre-hashed software-pipelined prefetching (`PREFETCH_DIST ∈ {0, 4, 8, 16}`) across both parallel (`COPY32_PAR`) and serial (`DIRECT_SERIAL`) paths.

## Hardware & Verification Honesty
- `execution_domain`: `cpu_emulated_x86_64` (`g++ 12.2.0 -O3 -std=c++17`, 2 vCPUs, `NO_NVCC`, `NO_Z3`)
- `physical_gpu_ready`: `false` (no fabricated GPU/ncu/power numbers)
- **Bit-Exactness**: `0 / 338` Pure-Python `eval_v76_flat_vm_oracle` mismatches (`0 / 80` adversarial TX/crash holdouts across `SCALAR`, `SWAR64`, and `SSE2_128`).
- **Memory & UB Safety**: `ASan + UBSan` PASS (`HOST_V92 digest=15213120279359921000 kv=11155114132126359784 backend=SSE2_128`, `-Wall -Wextra -Werror`); `tests/test_v92.py` 4/4 PASS; `make -C experiments/v92 host_verify` PASS.

## H / T / D / C / U & Verified Quiet-Container Results
- **H**: 16-lane SIMD/warp-ballot control-byte matching accelerates SwissTable probing across high-load collisions, tombstone churn, skewed shards, and mixed TX+bulk streams while preserving `0/N` bit-exactness, whereas software prefetching degrades L1-resident hot loops.
- **T**: 6-regime Part A (`scalar_v90_pf0` vs `swar64` vs `sse2_128` across `pf ∈ {0, 4, 8, 16}`) + 80 TX/crash holdouts + 4-algorithm OOD meta-search (24 policies, 5 seeds).
- **D (Part A — Quiet-Container `exec_p50_us`)**:

| Regime | `scalar_v90_pf0` | `swar64_pf0` | `sse2_128_pf0` | `sse2_128_pf4` | Best Speedup vs Scalar |
|---|---:|---:|---:|---:|---:|
| `large_uniform_262k_x1` | 3,493.11 | 3,322.48 | 3,232.47 | 3,236.19 | **1.089x** (`sse2_pf8`: 3,206.20) |
| `high_load_collision_131k_x1` | 2,320.16 | 1,712.80 | **1,343.44** | 1,483.75 | **1.727x** (`sse2_pf0`) |
| `tombstone_churn_131k_x1` | 2,385.67 | 1,881.62 | **1,482.97** | 1,576.40 | **1.609x** (`sse2_pf0`) |
| `skewed_shard0_65k_x1` | 1,040.81 | 787.97 | **620.46** | 652.43 | **1.677x** (`sse2_pf0`) |
| `mixed_tx_and_bulk_45k_x1` | 940.79 | 721.17 | 550.08 | **541.39** | **1.738x** (`sse2_pf4`) |
| `tiny_l1_hot_4k_negctrl_x1` (neg ctrl) | **31.00** | 44.04 | 31.31 | 35.32 | **0.857x–0.990x** (prefetch tax) |
| **Suite Total Exec P50** | **10,211.53** | 8,470.07 (1.206x) | **7,260.72** (**1.406x**) | 7,525.48 (1.357x) | **1.406x** (`sse2_pf0`) |
| **Suite Total 1-Shot E2E P50** | **15,155.37** | 13,061.51 (1.160x) | **11,367.65** (**1.333x**) | 11,989.43 (1.264x) | **1.333x** (`sse2_pf0`) |

- **D (Part C — 4-Algorithm OOD Meta-Search, 24 Policies, 5 Seeds)**:
  - Scalar baseline (`SCALAR / pf=0 / rh=80`): `4,541.18 us` OOD exec P50.
  - All 4 algorithms (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`) found **`2,621.54 us`** median OOD exec P50 (**`1.732x`** vs scalar baseline; OOD best policy `2,056.85 us`, `+27.45%` regret due to train-to-OOD occupancy shift).
- **C (Conclusions & Real Bugs Caught)**:
  - 16-lane `SSE2_128` group probing delivers **`1.406x` suite exec speedup** (`1.333x` 1-shot E2E) and up to **`1.738x`** on collision/churn/mixed-TX regimes, while `tiny_l1_hot_4k_negctrl_x1` honestly proves software prefetching (`pf=4/8/16`) adds 12–14% overhead on L1-resident loops.
  - Real bugs caught and fixed: (1) SWAR64 cross-byte borrow false positive replaced with borrow-free formula; (2) idle worker vCPU burn & 5 ms CFS stall fixed with hybrid spin-then-sleep `condition_variable`; (3) duplicate `splitmix64` hashing eliminated via ring buffer `h_ring[PREFETCH_DIST]`.
- **U**: Warp-cooperative `__ballot_sync` throughput and L2/HBM prefetch overlap require physical NVIDIA SM80/SM90 hardware (`make sm80` / `make sm90`).

## Reproduction
```bash
make -C experiments/v92 host_verify
PYTHONPATH=. python3 -m unittest tests/test_v92.py -v
PYTHONPATH=. python3 experiments/v92/experiment.py
```
