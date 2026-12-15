# GPU-Native OS v10.3: `GNO-OS-V103-ZEROCOPY-PINGPONG-ADAPTIVE-MW`

## Summary (H / T / D / C / U)

- **Hypothesis (H)**:
  1. **Zero-Copy Pointer Ping-Pong & Live-NNZ Compact CSR Copy (`enable_live_csr_copy_pingpong`)**: Eliminates full `sizeof(CsrMatV103)` (~19.5 KB) struct copies during CSR composition, legacy prefix-commit, and L0C insertion via pointer ping-pong, direct `&rm->pows[p]` reference returns for power-of-two `steps` in `{1, 2, 4, 8}` (`resolve_mat_power_csr`), and `csr_copy_live()` copying only active `dirty_rows` and `nnz` entries.
  2. **Adaptive Multi-Warp Streaming Dyadic Direct Apply (`enable_adaptive_mw_direct`)**: Tracks consecutive multi-warp L0C misses (`g_l0c_mw_miss_streak`). Once `g_l0c_mw_miss_streak >= 2` (`GNO_V103_MW_STREAM_THRESH`), multi-warp chains (`m_count >= 2`) fall back from 1st-miss weighted admission to the 2-hit ghost ring; on 1st-hit rejection (`admit == 0`), they bypass $O(\text{nnz}^2)$ CSR composition and L0C insertion and execute directly via multi-warp `apply_mat_steps_warps()`, preserving 1st-miss admission on repeating homogeneous chains while eliminating multi-warp streaming thrash.
  3. **1-Warp & 2-Warp AVX-512 Row-NNZ Vectorized SpMV (`enable_simd_12warp_spmv`)**: Vectorizes single-warp (`n_aw == 1`, 8 NNZ/iter `_mm512_mullo_epi64` + `_mm512_reduce_add_epi64`) and two-warp (`n_aw == 2`, 4 NNZ × 2 warps packed `__m512i`) CSR passes bit-exactly over $\mathbb{Z}/2^{64}\mathbb{Z}$.
- **Target (T)**: `experiments/v103_zerocopy_pingpong_adaptive_mw/` — C11 AVX-512/AVX2/Scalar kernel (`v103_kernel.c`), locked ABI header (`kernel_abi_v103.h`), SM80+ CUDA blueprint (`gno_v103_zerocopy_pingpong_adaptive_mw.cu`), Python `ctypes` runtime + strict-serial $\mathbb{Z}/2^{64}\mathbb{Z}$ oracle + 4 SymPy formal proofs + 6 C-source mutation tests (`runtime.py`), 7-workload paired benchmark & equal-budget (`budget=16`) policy search (`experiment.py`, `cli.py`), and 18 unit tests (`tests/test_v103_zerocopy_pingpong_adaptive_mw.py`).
- **Delta (D)**:
  - **42/42** exact bit-for-bit oracle parity (`oracle_match = 1`, 0 mismatches) across all 7 workloads × 6 modes.
  - `holdout_multiwarp_streaming_512` (test, 512 ops): `M4_V103_FIXED` achieves **98.907 us** vs. `M3_V102` **329.899 us** (**3.335x** vs. v10.2, **3.011x** vs. v9.6, **4.496x** vs. M0), cutting `l0c_inserts` from `32` to `1` (`mw_direct_bypasses=31`, `mw_direct_ops_bypassed=496`, `dyadic_direct_applies=124`).
  - `train_long_multiphase_decay` (train, 498 ops): `M4_V103_FIXED` achieves **52.544 us** vs. `M3_V102` **123.691 us** (**2.354x** vs. v10.2, **4.304x** vs. M0; `live_csr_copies=25`, `live_csr_bytes_saved=441,439` B).
  - `holdout_long_multiphase_storm` (test, 494 ops): `M4_V103_FIXED` achieves **48.563 us** vs. `M3_V102` **99.563 us** (**2.050x** vs. v10.2, **3.716x** vs. M0).
  - `holdout_unseen_late_fault_bumps` (test, 244 ops): `M5_V103_EVO9INV` achieves **27.260 us** vs. `M3_V102` **46.614 us** (**1.710x** vs. v10.2, **4.259x** vs. M0).
  - `train_late_fault_direct_prefix` (train, 256 ops): `M5_V103_EVO9INV` achieves **28.404 us** vs. `M3_V102` **41.018 us** (**1.444x** vs. v10.2, **3.961x** vs. M0).
  - `train_crosswarp_homog_512` (train, 512 ops): `M5_V103_EVO9INV` achieves **24.962 us** vs. `M3_V102` **39.318 us** (**1.575x** vs. v10.2, **8.583x** vs. M0).
  - `holdout_unique_chain_streaming_512` (test, 512 ops): `M5_V103_EVO9INV` achieves **142.619 us** vs. `M3_V102` **156.575 us** (**1.098x** vs. v10.2, **6.660x** vs. v9.6, **3.397x** vs. M0; `simd_12warp_passes=1042`).
- **Constraints & Verification (C)**:
  - `physical_gpu_ready = false` (measured on x86_64 Intel Xeon 6985P-C with AVX-512F/DQ, `gcc 12.2.0`, `CLOCK_THREAD_CPUTIME_ID`; `.cu` is an uncompiled SM80+ blueprint).
  - 4-tier `-Wall -Wextra -Werror -std=c11` clean build: Native AVX-512 (`has_avx512=1`), AVX2, Portable Scalar, and ASan+UBSan (`0` errors/leaks).
  - Locked ABI: `sizeof(gno_v103_policy_t) == 80`, `sizeof(gno_v103_op_t) == 24`, `sizeof(gno_v103_stats_t) == 304`, `cache_bytes = 605,952` B (`591.75 KiB`).
  - Unit tests: **18/18 PASS**, **4/4** SymPy proofs PASS, **6/6** surgical C-source mutants killed.
  - Verified CSV SHA-256 prefixes (`--seed 103202612 --samples 15 --search-budget 16`):
    - `measurements_summary-v103.csv`: `ffa12909c9ec`
    - `search_compare-v103.csv`: `f30f322aae6a`
- **Uncertainties & Honest Trade-offs (U)**:
  - In equal-budget (`budget=16`) Train-only search (`search_compare-v103.csv`), `evo_9inv_cvar_minimax` enabled `enable_live_csr_copy_pingpong=1` and `enable_simd_12warp_spmv=1`, but left `enable_adaptive_mw_direct=0`, yielding `1.6973x` vs. v10.2 on `holdout_multiwarp_streaming_512` (`mw_streaming_l0c_inserts=32`, `test_mean_vs_v102=1.4943x`), whereas `evo_cvar_minimax_unconstrained` (warm-started at the v10.3 baseline) retained `enable_adaptive_mw_direct=1` and achieved **3.2976x** (`mw_streaming_l0c_inserts=1`, `test_mean_vs_v102=1.9046x`). Locking `enable_adaptive_mw_direct` or increasing search budget above 16 is needed to guarantee multi-warp streaming protection under constrained evolution.
  - Physical SM80+ GPU kernel latency and shared-memory bank-conflict behavior remain unmeasured until compiled and profiled on physical CUDA hardware.

## Verified Paired Benchmark Results (`measurements_summary-v103.csv`, `ffa12909c9ec`)

| Workload (split, ops) | M0 Serial (us) | M1 v9.6 (us) | M3 v10.2 (us) | M4 v10.3 Fixed (us) | M5 v10.3 Evo-9Inv (us) | M4 vs v10.2 | M5 vs v10.2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_late_fault_direct_prefix` (train, 256) | 112.495 | 86.558 | 41.018 | 30.249 | **28.404** | **1.356x** | **1.444x** |
| `train_long_multiphase_decay` (train, 498) | 226.137 | 117.455 | 123.691 | **52.544** | 65.001 | **2.354x** | **1.903x** |
| `train_crosswarp_homog_512` (train, 512) | 214.259 | 39.918 | 39.318 | 25.860 | **24.962** | **1.520x** | **1.575x** |
| `holdout_unseen_late_fault_bumps` (test, 244) | 116.091 | 97.887 | 46.614 | 29.592 | **27.260** | **1.575x** | **1.710x** |
| `holdout_long_multiphase_storm` (test, 494) | 180.448 | 132.528 | 99.563 | **48.563** | 52.359 | **2.050x** | **1.902x** |
| `holdout_unique_chain_streaming_512` (test, 512) | 484.499 | 949.817 | 156.575 | 147.695 | **142.619** | **1.060x** | **1.098x** |
| `holdout_multiwarp_streaming_512` (test, 512) | 444.662 | 297.780 | 329.899 | **98.907** | 203.750 | **3.335x** | **1.619x** |

## Reproduction

```bash
python3 -m unittest -v experiments/v103_zerocopy_pingpong_adaptive_mw/tests/test_v103_zerocopy_pingpong_adaptive_mw.py
python3 -m experiments.v103_zerocopy_pingpong_adaptive_mw.cli --seed 103202612 --samples 15 --search-budget 16 --out-dir experiments/v103_zerocopy_pingpong_adaptive_mw
```
