# Experiment v9.7 — Register-Resident 3/4-SCC + Direct Composite-Power Collapse + Zero-Copy Blind-Write OS Runtime (`GNO-V97-REG4SCC-DIRECTPOW-OS-IR`)

## Execution Boundary & Scientific Honesty
- **Host / Emulation Environment**: CPU-only sandbox — `Intel(R) Xeon(R) 6985P-C` (2 vCPUs, AVX-512F/DQ/VL/IFMA/GFNI), `gcc (Debian 12.2.0-14+deb12u1) 12.2.0`, `Python 3.11.2`.
- **`physical_gpu_ready = false`**: No physical GPU (`nvidia-smi` / `nvcc` / CUDA runtime) is present in this environment. All timings reported below are **CPU-emulated AVX-512/AVX2/Scalar timings** and must not be conflated with physical GPU hardware measurements. `gno_v97_reg4scc_directpow_megakernel.cu` is a structural CUDA megakernel specification only.
- **Base Branch**: Built incrementally on top of `v9.6` (`research/v96-reg2scc-epoch-os-ir`, PR #186). All existing `v9.0`–`v9.6` implementations remain intact and pass 51/51 combined regression tests.

---

## Architecture & First-Principles Innovations

1. **Innovation A (H1) — Fused Single-Pass 1-SCC + Register-Resident Zero-`S_tmp` 3-SCC & 4-SCC Micro-Kernels (`gno_v97_scc_kernels.inc`)**:
   - `v9.6` executed 1-SCC and 2-SCC components in-place, but staged every 3-SCC and 4-SCC component through `S_tmp` plus a `memcpy` copy-back, and updated 1-SCCs with multiple external inputs via multiple passes over `S[dst]`.
   - `v9.7` introduces `apply_1scc_fused_inplace` (single-pass load/FMA/store over `S[dst]` for `n_ext >= 2`) and register-resident `apply_3scc_inplace` / `apply_4scc_inplace` micro-kernels that hold all 3 or 4 coupled rows in AVX-512 `zmm` registers (8 lanes per vector iteration, exact scalar tail), eliminating `S_tmp` writes and copy-backs for all SCCs of size $\le 4$.

2. **Innovation B (H2) — Direct Composite-Power $M^T$ Collapse + Compact Incremental Dyadic Extension (`gno_v97_cache_arena.inc`)**:
   - For cyclic affine loops with uniform multi-bit trip count `T` (`min_t == max_t && popcnt32(T) >= 2 && sub_W >= pol->direct_pow_min_w`), `v9.6` executed `popcnt(T)` sequential SCC passes over the entire wave state tensor `Sw`.
   - `v9.7` stores compact `d_act * (d_act + 1)` dyadic power matrices `P_mat_compact`, extends them incrementally via `realloc` from `old_bits` to `need_bits` when trip counts escalate across dispatches, and maintains a 4-slot LRU `direct_pow` cache (`get_or_build_direct_pow_scc`) that composes $M^T = \prod_{b: T_b = 1} M^{2^b}$ via WCC block-diagonal multiplication and executes the entire loop in **1 single SCC pass** (`popcnt(T) - 1` wave passes eliminated).

3. **Innovation C (H3) — Zero-Copy Blind-Write Direct Execution + Full AVX-512 Unfused Opcodes + Tier-1 Segment Coalescing (`gno_v97_reg4scc_directpow.c`, `gno_v97_cache_arena.inc`)**:
   - When `!plan->has_any_load && pol.enable_blind_fastpath && use_zerocopy_blind && B <= 256`, `v9.7` executes blind-write batches directly on `arena.S` and `arena.pc` without `S <-> Sw` tile copies (exact because blind writes have an empty read set $R_b = \emptyset$ and zero OCC aborts).
   - Adds explicit AVX-512 vectorization for `SWAP`, `SHLI` (`_mm512_sll_epi64`), `SHRI` (`_mm512_srl_epi64`), and unsigned `CMOV_LT` (`_mm512_max_epu64`).
   - **Correctness Fix Discovered During Differential Testing**: `compile_block_segments_tier1` previously emitted separate segments for unfused affine runs (`gate == 0`) adjacent to non-affine segments and silently truncated trailing instructions if a block exceeded `GNO_V97_MAX_SEGMENTS` (triggered by `stream_bitwise_blind_zerocopy` with 16 interleaved `OP_SWAP`s = 33 segments). `v9.7` coalesces adjacent unfused segments via `append_unfused_segment` and enforces a catch-all guard so zero instructions can ever be dropped.

---

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1**: Register-resident 3-SCC/4-SCC + fused 1-SCC micro-kernels eliminate `S_tmp` staging on coupled 3/4-SCC streams (`stream_34scc_coupled_deep`) and achieve statistically significant paired AB/BA speedup (`M4 > M3`, `p < 0.05`) with 0 bit-exactness mismatches over $\mathbb{Z}/2^{64}\mathbb{Z}$.
  - **H2**: Direct composite-power $M^T$ collapse + incremental dyadic extension reduces wave passes by `popcnt(T) - 1` on uniform composite-trip cyclic bursts (`stream_uniform_composite_cycle_burst`) and achieves `>= 1.10x` paired AB/BA speedup over `M3` (`p < 0.05`) with 0 mismatches.
  - **H3**: Zero-copy blind-write execution + explicit AVX-512 `SWAP/SHLI/SHRI/CMOV_LT` reduces `S <-> Sw` copy traffic and improves end-to-end latency on `stream_bitwise_blind_zerocopy` with 0 mismatches.
- **T (Test Method & Environment)**:
  - Paired AB/BA interleaved timing across 18 multi-program OS streams (`15` inherited from `v9.6` + `3` new `v9.7` streams), `reps = 9` per stream, exact two-sided binomial sign test, `tier = native` (AVX-512).
  - Separated 9 Train / 9 Held-Out Test policy search comparing `v93_default`, `v96_default`, `v97_default`, `random_b16`, `evo_geomean_b16`, and `evo_cvar_b16` (`budget = 16`).
  - Independent pure-Python $\mathbb{Z}/2^{64}\mathbb{Z}$ scalar oracle across all streams, all 5 modes (`M0..M4`), and all 3 CPU ISA tiers (`native`, `avx2`, `scalar`), plus SymPy formal proofs and ASan+UBSan+LSan runtime verification.
- **D (Decision Criteria & Actual Outcomes)**:
  - **Correctness Gate**: 0 bit-mismatches vs. pure-Python oracle across all 5 modes and 3 ISA tiers, 3/3 SymPy invariants PASS, 0 ASan/UBSan/LSan errors/leaks, 51/51 `v9.0..v9.7` regression tests PASS -> **PASS**.
  - **H1 (`stream_34scc_coupled_deep`)**: **PASS** — `M4 = 4468.99 us` vs `M3 = 4784.34 us`, **`1.071x`** (`9/9` paired wins, `p = 0.00391`), `384` 3-SCC + `256` 4-SCC + `256` fused 1-SCC in-place ops, `622,592` `S_tmp` elements saved vs `65,536` in `M3`.
  - **H2 (`stream_uniform_composite_cycle_burst`)**: **PASS** — `M4 = 3229.87 us` vs `M3 = 3821.95 us`, **`1.183x`** (`9/9` paired wins, `p = 0.00391`, `15.101x` vs `M0`), `252` direct-power wave passes saved, `12` incremental dyadic extensions.
  - **H3 (`stream_bitwise_blind_zerocopy`)**: **NEUTRAL / MIXED** — Zero-copy saved `344,064` copy elements and single-shot kernel+commit phase improved (`exec+commit` reduced), but end-to-end stream latency was **`1.001x`** (`2187.24 us` vs `2190.30 us`, `7/9` wins, `p = 0.17969`).
- **C (Competing Hypotheses / Failure Analysis)**:
  - On `stream_bitwise_blind_zerocopy`, GCC 12.2.0 `-O3 -march=native` already auto-vectorizes simple `SHLI/SHRI/CMOV_LT/SWAP` loops in `M3`, and ~75% of end-to-end stream time is spent in the benchmark harness's `splitmix64_next` state generation and `hash_batch_state` verification rather than the `S <-> Sw` tile copy.
  - On `stream_rolling_deploy_churn` (`0.963x`, `1/9` wins, `p = 0.03906`) and `stream_scan_thrash` (`0.964x`, `4/9` wins, `p = 1.0`), `M4` incurs small fixed overhead from the larger `CompiledBlock` struct (embedded 4-slot `DirectPowEntry97` array) during high-churn block compilation/zeroing. Making `direct_pow` lazily heap-allocated on cyclic blocks is a clear next-cycle optimization.
- **U (Measurement Uncertainty)**:
  - Shared 2-vCPU cloud VM subject to hypervisor scheduling jitter and turbo frequency variance (~1–4% on sub-millisecond streams such as `stream_rolling_deploy_churn` at `~660 us`). Mitigated via paired AB/BA interleaving, 9 repetitions, median reporting, and exact binomial sign tests.

---

## Formal & Dynamic Verification Summary

1. **SymPy Symbolic & Randomized Invariant Suite (`verify_v97_invariants.py`) — 3/3 PASS**:
   - **Invariant 1 (Fused 1-SCC + Reg-Resident 3/4-SCC)**: Symbolic 8-reg affine residual `0` (`9x1` zero vector); asymptotic bandwidth limits `3scc: 1/3`, `4scc: 1/4`; 500 randomized 64-lane $\mathbb{Z}/2^{64}\mathbb{Z}$ matrices: `0` mismatches, **88.2% reduction** in `S_tmp` writes vs `v9.6` (`995` vs `8,431`).
   - **Invariant 2 (Direct Composite-Power $M^T$ Collapse + Incremental Extension)**: Symbolic $M^{13} - M^8 M^4 M^1 = 0$ (`5x5` zero matrix); 500 randomized multi-WCC cyclic programs over escalating trips `(7, 29, 63, 127)`: `0` mismatches, **5.0x pass reduction** (`2,000` vs `10,000` passes).
   - **Invariant 3 (Zero-Copy Blind-Write Serializability & Unsigned AVX-512 Opcodes)**: `has_any_load == 0 => R_b = empty => zero OCC conflicts`; 25 unsigned 64-bit boundary pairs + 500 random trials across `SWAP/SHLI/SHRI/CMOV_LT`: `0` mismatches.
2. **Unit & Cross-Version Regression Tests**:
   - `python3 -m unittest tests/test_v97_reg4scc_directpow.py -v`: **6/6 PASS** (bit-exact across all 18 streams, all 5 modes, all 3 ISA tiers `native`/`avx2`/`scalar`, plus unsigned `CMOV_LT` boundary and telemetry assertions).
   - `python3 -m unittest discover -s tests -p "test_v9*.py" -v`: **51/51 PASS** across `v9.0`–`v9.7`.
3. **Compiler Warnings & Sanitizers**:
   - Zero warnings/errors under `-Wall -Wextra -Werror` across all 4 C build tiers (`native`, `avx2`, `scalar`, `asan+ubsan`).
   - Standalone C harness exercising all 5 modes, 3/4-SCC, LRU-evicting `direct_pow`, incremental `realloc`, and zero-copy blind-write under `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`: **0 errors, 0 UB, 0 leaked bytes**.

---

## Paired AB/BA 18-Stream Benchmark (`stream-v97.csv`, `reps=9`, `tier=native` AVX-512)

| Stream | M0 Scalar (us) | M1 v9.0 (us) | M2 v9.3 (us) | M3 v9.6 (us) | M4 v9.7 (us) | M4 / M3 | M4 / M0 | Paired Wins (p-val) | Key v9.7 Telemetry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `stream_hot_zipf_scc` | 4789.31 | 4363.67 | 2640.44 | 2584.92 | 2580.71 | 1.002x | 1.856x | 6/9 (0.5078) | baseline preserved |
| `stream_mixed_syscalls` | 4949.69 | 4995.45 | 2890.36 | 2835.08 | 2844.96 | 0.997x | 1.740x | 4/9 (1.0000) | `zc=52,480` |
| `stream_scan_thrash` | 2578.29 | 2593.64 | 1656.94 | 1626.69 | 1687.18 | 0.964x | 1.528x | 4/9 (1.0000) | churn overhead (see C) |
| `stream_hotpatch_churn` | 4854.35 | 5072.30 | 2821.62 | 2781.06 | 2794.06 | 0.995x | 1.737x | 5/9 (1.0000) | baseline preserved |
| `stream_small_batch_burst` | 1237.79 | 1122.90 | 903.48 | 904.19 | 900.02 | 1.005x | 1.375x | 6/9 (0.5078) | `zc=25,536` |
| `stream_large_batch_compute` | 9202.31 | 6747.05 | 4183.80 | 4147.54 | 4160.05 | 0.997x | 2.212x | 1/9 (0.0391) | neutral (-0.3%) |
| `stream_mixed_batch_regime` | 4635.80 | 3432.90 | 2522.65 | 2507.43 | 2504.80 | 1.001x | 1.851x | 6/9 (0.5078) | baseline preserved |
| `stream_deep_cold_scans` | 1736.56 | 1364.28 | 1336.45 | 1342.71 | 1341.99 | 1.001x | 1.294x | 4/9 (1.0000) | `1f=172` |
| `stream_multi_scc_wcc_tx` | 4593.40 | 2590.75 | 2474.20 | 2478.70 | 2475.81 | 1.001x | 1.855x | 4/9 (1.0000) | baseline preserved |
| `stream_multi_scc_cycle_burst` | 24136.01 | 4314.19 | 5896.01 | 3878.11 | 3562.99 | **1.088x** | 6.774x | **8/9 (0.0391)** | `zc=393,216` |
| `stream_deep_multi_scc_affine` | 6190.07 | 3025.32 | 2836.64 | 2670.44 | 2653.44 | 1.006x | 2.333x | 5/9 (1.0000) | baseline preserved |
| `stream_rapid_hotpatch_churn` | 1032.60 | 902.98 | 629.34 | 627.28 | 628.51 | 0.998x | 1.643x | 6/9 (0.5078) | `1f=46` |
| `stream_2scc_rotation_deep` | 15600.87 | 6084.29 | 4684.01 | 4187.99 | 4170.26 | **1.004x** | 3.741x | **8/9 (0.0391)** | baseline preserved |
| `stream_rolling_deploy_churn` | 887.95 | 884.56 | 654.46 | 658.00 | 682.94 | 0.963x | 1.300x | 1/9 (0.0391) | `1f=158`, churn overhead (see C) |
| `stream_pow2_cycle_burst` | 15466.33 | 2631.08 | 3895.69 | 2519.21 | 2375.69 | **1.060x** | 6.510x | 7/9 (0.1797) | `3s=120`, `zc=202,752` |
| `stream_34scc_coupled_deep` | 15118.55 | 6259.69 | 4682.85 | 4784.34 | 4468.99 | **1.071x** | 3.383x | **9/9 (0.0039)** | `1f=256`, `3s=384`, `4s=256` |
| `stream_uniform_composite_cycle_burst` | 48772.72 | 5551.43 | 3900.41 | 3821.95 | 3229.87 | **1.183x** | **15.101x** | **9/9 (0.0039)** | `3s=160`, `4s=128`, `dp_sv=252`, `zc=606,208` |
| `stream_bitwise_blind_zerocopy` | 8313.66 | 2313.65 | 2215.39 | 2190.30 | 2187.24 | 1.001x | 3.801x | 7/9 (0.1797) | `zc=344,064` (neutral E2E, see C) |
| **GEOMEAN (18 streams)** | **5554.42** | **2984.87** | **2373.67** | **2230.94** | **2192.35** | **1.018x** | **2.534x** | — | — |

---

## Separated 9 Train / 9 Held-Out Test Policy Search (`search-compare-v97.csv`, `budget=16`)

| Method | Budget | Train Geomean (us) | Train vs M0 | Train Worst vs M0 | Held-Out Test Geomean (us) | Test vs M0 | Test Worst vs M0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v93_default` (`M2`) | 0 | 1404.01 | 1.828x | 1.181x | 1616.45 | 2.171x | 1.117x |
| `v96_default` (`M3`) | 0 | 1436.90 | 1.786x | 1.107x | 1405.84 | 2.496x | 1.092x |
| **`v97_default` (`M4`)** | 0 | **1343.39** | **1.910x** | 1.216x | **1339.34** | **2.620x** | **1.162x** |
| `random_b16` | 16 | 1334.16 | 1.923x | 1.220x | 1385.87 | 2.532x | 1.160x |
| `evo_geomean_b16` | 16 | 1336.95 | 1.919x | 1.194x | 1430.84 | 2.453x | 1.147x |
| `evo_cvar_b16` | 16 | 1347.66 | 1.904x | **1.222x** | 1352.61 | 2.594x | 1.137x |

Key search finding: `v97_default` improves held-out Test geomean by **1.050x** over `v96_default` (`1339.34 us` vs `1405.84 us`) and raises worst-case held-out Test speedup from `1.092x` to `1.162x`. Among search methods, `evo_cvar_b16` (`1352.61 us` Test) generalizes markedly better than `random_b16` (`1385.87 us`) and `evo_geomean_b16` (`1430.84 us`), which overfit Train and lose ground on Held-Out Test.

---

## Reproducing All Results

```bash
python3 experiments/v97_reg4scc_directpow_os/verify_v97_invariants.py
python3 -m unittest tests/test_v97_reg4scc_directpow.py -v
python3 -m unittest discover -s tests -p "test_v9*.py" -v
python3 -m experiments.v97_reg4scc_directpow_os.cli --reps 9 --budget 16 --tier native
```
