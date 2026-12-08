# v8.1 (`GNO-OS-V81-POWTABLE-GATE`): Cached Dyadic Power Table ($P_0..P_4$) & NNZ Cost-Gated Router

## Research Metadata
- **Version / Codename**: `v8.1` / `GNO-OS-V81-POWTABLE-GATE`
- **Hardware / Toolchain**: `x86_64` (AVX-512F/DQ), `gcc (Debian 12.2.0-14+deb12u1) 12.2.0`, `Python 3.11.2`
- **`physical_gpu_ready`**: `false` (CPU-only container; `nvcc` absent. All timings below are CPU-emulated C/AVX-512 measurements, not physical GPU HBM/SM metrics. `gno_v81_powtable_gate.cu` provides the companion CUDA blueprint.)
- **Deterministic Seed / Samples**: `seed = 81202612`, `samples = 16` per workload × mode cell (`D = 32`, `B = 128` SoA, `K = 8` steps/tick, `T = 16` or `32` ticks)
- **Measurement CSV SHA-256 Prefix**: `b31b17a1a8ea` (`measurements_summary-v81.csv`)

## H / T / D / C / U Scientific Record

### H (Falsifiable Hypothesis)
1. In `v8.0`, `M3` recomputed `affine_power(M, c, L)` via dense $32 \times 32$ matrix-matrix compositions on every fault-free segment, causing an `11.2%` latency regression vs `M2` on `os_sparse_16t_faults` (`L = 5, 5, 4`). Precomputing and caching the **dyadic power table** $P_k = (M_{\text{tick}}, c_{\text{tick}})^{2^k}$ ($k \in \{0, 1, 2, 3, 4\}$) inside `CachedPlanV81` (`M3_v81_dyadic_table`) eliminates all runtime matrix-matrix multiplications (`runtime_matmuls = 0`), reducing any segment of length $L$ to $\text{popcount}(L)$ direct CSR/AVX-512 state-vector applications and strictly dominating both `M1_v80_cached_tick` and `M2_v80_recomp_pow` across all 6 workloads (3 train + 3 strictly unseen holdout).
2. Adding an NNZ-based cost gate (`M4_v81_cost_gated`) tests whether routing high-fill-in short segments back to direct tick execution improves latency over unconditional dyadic application (`M3`).

### T (Verification & Test Protocol)
- **Independent Pure-Python 64-bit Ring Oracle**: `python_oracle_epoch` over $\mathbb{Z}_{2^{64}}$ — **30/30** (6 workloads × 5 modes) bit-exact hash match (`oracle_all_match = true`). All synthetic sparse/block-diagonal transition matrices are constructed in $GL_{32}(\mathbb{Z}_{2^{64}})$ (odd diagonal, even non-zero off-diagonal $\implies \det(M) \equiv 1 \pmod 2$) to prevent 2-adic nilpotency over 16–32 ticks.
- **Formal Verification (SymPy + stdlib fallback)**: `verify_sympy_dyadic_decomposition` symbolically proves $H^5 v = H^4 (H^1 v)$ and dyadic factor commutation $H^4 H^1 = H^1 H^4$ (`sympy_symbolic_3x3_dyadic_pow5_and_commutation_verified`).
- **4-Mutant Kill Suite (4/4 killed)**: `MUTANT_DROP_DYADIC_BIT`, `MUTANT_STALE_CACHE_KEY`, `MUTANT_SKIP_FAULT_ROLLBACK`, `MUTANT_BAD_SIMD_LANE`.
- **Memory & UB Safety**: Standalone 32-tick C driver compiled with `-O2 -g -Wall -Wextra -Werror -std=c11 -mavx512f -mavx512dq -fsanitize=address,undefined` passed (`ASAN_UBSAN_V81_PASS ref_hash=662f885254fa5525`).
- **Unit Test Suite**: `PYTHONPATH=. python3 -m unittest tests/test_v81_powtable_gate.py -v` — `5/5` tests passed.

### D (Measured CPU-Emulated Data — Median over 16 Samples)

| Workload (Split, $T$) | `M0_ref_dense` (µs) | `M1_v80_cached_tick` (µs) | `M2_v80_recomp_pow` (µs, matmuls) | `M3_v81_dyadic_table` (µs, 0 matmuls) | `M4_v81_cost_gated` (µs) | M3 vs M1 / M2 | Ckpt M1 → M3 (B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `os_sparse_16t_clean` (train, 16) | 9323.024 | 28.827 | 17.809 (5) | **11.494** | **11.478** | 2.51× / 1.55× | 65,600 → **0** |
| `os_sparse_16t_faults` (train, 16) | 10903.606 | 29.128 | 32.264 (11) | **18.395** | 18.441 | **1.58× / 1.75×** | 65,600 → **8,200** |
| `os_dense_16t_faults` (train, 16) | 10386.251 | 246.551 | 134.479 (11) | 128.350 | **128.142** | 1.92× / 1.05× | 524,352 → **65,544** |
| `holdout_fillin_16t_faults` (unseen, 16) | 11248.932 | 193.031 | 162.590 (12) | **135.285** | 162.538 | **1.43× / 1.20×** | 524,352 → **98,316** |
| `holdout_heavy_fault_storm` (unseen, 16) | 11254.484 | 29.019 | 31.743 (2) | **26.980** | 27.317 | **1.08× / 1.18×** | 65,600 → **28,700** |
| `holdout_block_diag_32t` (unseen, 32) | 10425.556 | 71.972 | 41.621 (16) | **26.737** | 26.808 | **2.69× / 1.56×** | 262,272 → **16,392** |

- **Search Method Comparison (`gate_tau` tuned on 3 train workloads, evaluated on 3 unseen holdouts)**:
  - `random_search` (`best_tau = 0.808`): train sum `158.010 µs`, unseen holdout sum `216.269 µs`.
  - `evo_1plus1_es` (`best_tau = 0.728`): train sum `159.348 µs`, unseen holdout sum `210.719 µs` (`-2.57%` vs random on unseen holdout).
  - Unconditional `M3_v81_dyadic_table` unseen holdout sum: **`189.002 µs`** (strictly faster than both NNZ-gated search winners).

### C (Conclusion & Honest Negative Ablation)
- **Hypothesis 1 Confirmed (Pareto Dominance Across All 6 Workloads)**: Eliminating runtime matrix-matrix multiplications (`11–16 → 0`) via the cached dyadic power table $P_0..P_4$ completely resolves the `v8.0` crossover on `os_sparse_16t_faults` (`32.264 µs → 18.395 µs`, `1.75×` faster than `v8.0` power-skip and `1.58×` faster than `v8.0` cached-tick, while keeping `8.00×` checkpoint savings). On the 32-tick unseen holdout (`holdout_block_diag_32t`), `M3` reaches `26.737 µs` (`2.69×` vs `M1`, `1.56×` vs `M2`, `16.00×` checkpoint reduction).
- **Hypothesis 2 Falsified (Honest Negative Finding on Pure-NNZ Cost Gate `M4`)**: On `holdout_fillin_16t_faults`, `M4` (`162.538 µs`) underperformed `M3` (`135.285 µs`) by `20.1%` because a pure-NNZ cost model treats 8 sequential CSR step passes (`512` NNZ, 8 buffer swaps) as cheaper than 1 contiguous dense AVX-512 pass (`1024` NNZ), ignoring SIMD/cache throughput per NNZ. Therefore, **`M3_v81_dyadic_table` is adopted** and the naive NNZ-only gate `M4` is recorded as a negative ablation.

### U (Uncertainties & Next Research Step)
- **Uncertainties**: `physical_gpu_ready = false`; GPU constant/shared-memory broadcast efficiency of $P_0..P_4$ (`~40 KiB` dense or `< 8 KiB` sparse CSR) remains unmeasured on physical GPU hardware.
- **Next Hypothesis (`v8.2`)**: Extend the dyadic power table to **dirty-row-only partial state updates** (skipping identity rows during `apply_csr_avx512_soa` / `apply_dense_avx512_soa` via a `dirty_rows[]` loop instead of copying all 32 rows between `live` and `alt`), cutting memory bandwidth on 4-dirty-row OS workloads by an additional `~4×–8×`.

## Reproduction
```bash
PYTHONPATH=. python3 -m unittest tests/test_v81_powtable_gate.py -v
PYTHONPATH=. python3 -m experiments.v81_powtable_gate.cli
```
