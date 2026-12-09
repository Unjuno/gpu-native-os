# v8.7 — GNO-SCC-CACHED-CFG-IR (Static Segment Plan & Lazy Dyadic Basis Caching with Data-Dependent Dynamic-CFG Trip Counts)

## Summary

`v8.7 (GNO-SCC-CACHED-CFG-IR)` extends `v8.6 (PR #153)` toward persistent GPU-autonomous multi-epoch OS execution by introducing three architectural mechanisms:

1. **Static Segment Plan & Lazy Dyadic Basis Cache (`MODE_AUTO4_CACHED`)**: Caches Tarjan SCC block-triangular plans (`SccTriPlan87`) and lazily extends each segment's dyadic power basis $P_j = M^{2^j} \bmod 2^{64}$ across OS tick epochs (`E` ticks). Warm ticks reuse cached plans (`plan_cache_hits`) and cached basis powers (`basis_cache_hits`), updating the 4-tier cost model to count only uncached basis squarings ($\max(0, n_{\text{bits}} - \text{cached\_bits})$).
2. **GPU-Autonomous Data-Dependent Dynamic-CFG Loops (`SEG_LINEAR_DYN_REG`)**: Replaces host-supplied trip-count arrays with per-lane dynamic trip counts derived directly from live 64-bit register state after non-linear barriers (`XOR`, `SHR`, `ANDI`, `CMOV_NZ`), including conditional branch skipping via a predicate register (`pred_reg < 63 && S[pred_reg, b] == 0 => T_b = 0`).
3. **Zero-Allocation Epoch Scratchpad (`Scratch87`)**: Eliminates per-segment heap allocations across multi-epoch execution.

**Hardware Disclosure (`physical_gpu_ready = false`)**: All timings below are **CPU-emulated** on a 2-vCPU x86_64 Linux container (`Intel(R) Xeon(R) 6985P-C`, AVX-512F/VL/DQ, `gcc 12.2.0`, Python `3.11.2`). `experiments/v87/gno_v87_scc_cached_cfg_megakernel.cu` is a persistent CUDA megakernel design specification only and has not been compiled with `nvcc` or measured on physical GPU hardware.

---

## H / T / D / C / U Report

### H — Hypotheses
- **H1 (Boundary Closure on `mono_short_barrier_heavy`)**: Static segment plan caching eliminates `v8.6`'s `12.3%` (`0.877×`) scan-overhead gap on `mono_short_barrier_heavy` across multi-epoch OS ticks (`E=16`), achieving $\ge 0.97\times$ of raw `simt_pred` and $\ge 4.0\times$ vs `direct_div` with `0` oracle mismatches.
- **H2 (Warm-Tick Lazy Dyadic Basis Amortization)**: Across multi-epoch (`E=16`) data-dependent dynamic-CFG OS programs, `AUTO4_CACHED` cuts basis squarings by $>90\%$ and achieves $\ge 1.25\times$ speedup over uncached `v8.6 AUTO4` on DAG topologies ($\ge 1.50\times$ on `mono`) and $\ge 40\times$ over `direct_div`, with `0` oracle mismatches.
- **H3 (Cache-Aware Cost Model & Equal-Budget 3-Way Search)**: Equal-budget (`budget=24`) 3-way search (`Random`, `Coordinate Ascent`, `(mu+lambda)` EA) on Train yields a cache-aware 4-tier policy achieving $\ge 0.93$ geometric mean ratio to the 4-tier cached oracle and `100%` non-regression on the unseen Held-Out Test split.
- **H4 (Honest Cold Single-Tick Boundary)**: On a single cold tick (`E=1`), `AUTO4_CACHED` has `0` cache hits and matches uncached `AUTO4` (`~1.00×`).

### T — Tests & Verification
- **ASan + UBSan**: Compiled `gno_v87_scc_cached_cfg.c` with `-O2 -Wall -Wextra -Werror -fsanitize=address,undefined` on both portable (`-mno-avx512f`) and AVX-512DQ (`-march=native`) targets (`V87_COMPILE_OK`, zero warnings/errors).
- **Independent Pure-Python Exact Multi-Epoch Dynamic-CFG Oracle**: `python3 -m unittest tests/test_v80.py ... tests/test_v87.py -v` — **40/40 PASS** (`28.789s`), **0 bit-exact mismatches** across all 7 C modes, all 6 topologies, conditional `pred_reg` branch skipping, non-power-of-two batch (`B=19`), and rotating per-epoch TX rollback (`tx_abort_every` $\in \{0, 1, 5, 7, 10\}$).

### D — Data & Results (CPU-Emulated, `B=1024`)

#### 1. Equal-Budget 3-Way Search Comparison (`search-comparison-v87.csv`, `cal_reps=5`, `budget=24`)

| Method | Split | Budget | Policy `(simt, sq, app, gath, u)` | No-Regress ($\ge 0.95\times$) | Near-Oracle ($\ge 0.90\times$) | Gmean vs Direct | Worst vs Direct | Gmean vs 4-Tier Oracle | Worst vs Oracle |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v86_auto4_uncached` | Train (16) | 0 | `(125, 600, 200, 250, 32)` | 16/16 | 10/16 | 31.99× | 2.507× | 0.852 | 0.472 |
| `v86_auto4_uncached` | Held-Out Test (14) | 0 | `(125, 600, 200, 250, 32)` | 14/14 | 8/14 | 23.83× | 2.002× | 0.870 | 0.459 |
| `v87_auto4_default` | Train (16) | 1 | `(125, 600, 200, 250, 32)` | 16/16 | **16/16** | 38.21× | 4.114× | 1.018 | 0.913 |
| `v87_auto4_default` | Held-Out Test (14) | 1 | `(125, 600, 200, 250, 32)` | **14/14** | 12/14 | 26.32× | 2.058× | 0.961 | 0.472 |
| `random_search_b24` | Held-Out Test (14) | 24 | `(125, 600, 200, 250, 32)` | 14/14 | 12/14 | 26.35× | 2.079× | 0.962 | 0.467 |
| `coord_ascent_b24` | Held-Out Test (14) | 24 | `(125, 600, 200, 200, 32)` | **14/14** | 12/14 | **26.54×** | 2.071× | **0.969** | 0.459 |
| `evo_search_b24` | Held-Out Test (14) | 24 | `(125, 600, 200, 320, 32)` | 14/14 | 12/14 | 25.60× | 1.966× | 0.935 | 0.474 |

#### 2. Multi-Epoch Cached Dynamic-CFG & Boundary Benchmarks (`cached-cfg-epochs-v87.csv`, `reps=7`, `10%` rotating TX abort)

| Program | Epochs | `auto4_uncached` (us) | `auto4_cached` (us) | `cached` vs `uncached` | `cached` vs `direct` | `cached` vs `simt` | Tiers `(D/S/Y/B)` | Cache Hits `(plan, basis)` | Basis Muls (`unc->cac`) | `cached` Gops/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `mono_short_barrier_heavy_e16` | 16 | 2,589.7 | **2,539.1** | 1.02× | **4.27×** | **1.009×** | `0/32/0/0` | `(30, 0)` | `0 -> 0` | 3.63 |
| `mono_short_barrier_heavy_e1_cold` | 1 | 161.2 | 163.3 | 0.99× | 4.11× | 0.939× | `0/2/0/0` | `(0, 0)` | `0 -> 0` | 3.53 |
| `pipelines_dyncfg_e16` | 16 | 16,613.2 | **15,867.9** | 1.05× | **253.77×** | **51.43×** | `0/16/16/16` | `(45, 29)` | `295 -> 19` | **221.64** |
| `wcc_dyncfg_e16` | 16 | 13,432.1 | **13,124.8** | 1.02× | **256.65×** | **46.50×** | `0/16/16/16` | `(45, 30)` | `295 -> 19` | **217.76** |
| `fanout_dyncfg_e16` | 16 | 19,800.6 | **18,871.2** | 1.05× | **236.11×** | **49.92×** | `0/16/16/16` | `(45, 29)` | `295 -> 19` | **213.70** |
| `chain_dyncfg_e16` | 16 | 40,551.6 | **36,550.9** | **1.11×** | **120.54×** | **25.82×** | `0/16/16/16` | `(45, 30)` | `301 -> 19` | 109.82 |
| `mono_dyncfg_e16` | 16 | 60,562.7 | **50,688.1** | **1.20×** | **59.06×** | **13.29×** | `0/16/16/16` | `(45, 29)` | `299 -> 19` | 61.88 |
| `branch_skip_dyncfg_e16` | 16 | 6,454.2 | **5,815.0** | **1.11×** | **139.82×** | **102.51×** | `0/5/21/22` | `(45, 40)` | `303 -> 20` | 121.92 |
| `pipelines_dyncfg_e1_cold` | 1 | 1,218.2 | 1,245.9 | 0.98× | 204.09× | 41.31× | `0/1/1/1` | `(0, 0)` | `18 -> 18` | 177.93 |

#### 3. Multi-Epoch Amortization Scaling (`epoch-scaling-v87.csv`, `E in {1, 4, 16, 64}`)

| Program | `E=1` (`cac` vs `unc` / `simt`) | `E=4` | `E=16` | `E=64` | Compile `E=64` (`unc -> cac`) | Basis Muls `E=64` (`unc -> cac`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mono_short_barrier_heavy` | `1.00×` / `0.942×` | `0.98×` / `0.962×` | `1.00×` / `0.972×` | `1.01×` / **`0.985×`** | `352.0 -> 251.8 us` | `0 -> 0` |
| `pipelines_dyncfg` | `0.98×` / `40.58×` | `1.04×` / `48.12×` | `1.06×` / `51.26×` | `1.04×` / `50.83×` | `3,981.0 -> 961.9 us` (**4.14×**) | `1,195 -> 19` (**-98.4%**) |
| `mono_dyncfg` | `0.97×` / `10.68×` | `1.13×` / `12.88×` | `1.18×` / `13.94×` | `1.18×` / `14.10×` | `39,937.4 -> 1,759.6 us` (**22.70×**) | `1,199 -> 19` (**-98.4%**) |

### C — Conclusions & Honest Boundaries
- **H1 Confirmed (Parity with Raw `simt_pred`)**: On `mono_short_barrier_heavy`, `AUTO4_CACHED` reaches `1.009×` of raw `simt_pred` at `E=16` in the main benchmark (`0.972×` at `E=16` and `0.985×` at `E=64` in the scaling sweep) while beating `direct_div` by `4.27×`.
- **H2 Partially Confirmed (Amdahl's Law Discovery)**: Lazy dyadic basis caching cut matrix squarings by **93.6%–98.4%** (`1,199 -> 19` at `E=64`) and compile time by **4.14×–22.70×**, with `0` oracle mismatches and peak throughput **221.64 Gops/s** (`pipelines_dyncfg_e16`, `253.77×` vs `direct_div`). However, end-to-end speedup over uncached `v8.6` was **`1.02×–1.11×` on DAG** and **`1.18×–1.20×` on `mono`** (below the `1.25×/1.50×` target). Because SCC block-triangular decomposition already compressed compile time to `6%–17%` of total runtime at `B=1024`, the remaining **83%–94%** is `apply_scc_triangular` plus `gather/scatter` traffic through `S_sub`.
- **H3 & H4 Confirmed**: Cache-aware `coord_ascent_b24` reached **0.969** of the 4-tier cached oracle (`14/14` non-regression, `26.54×` gmean vs direct) on unseen Held-Out Test workloads, and cold `E=1` runs honestly show `0` cache hits (`0.97×–1.00×` vs uncached).

### U — Uncertainties & Next Steps
- **Physical GPU validation**: `gno_v87_scc_cached_cfg_megakernel.cu` remains uncompiled/unmeasured on physical GPU hardware (`physical_gpu_ready = false`).
- **Next hypothesis (`v8.8`)**: Attack the **83%–94% execution bottleneck** exposed by `v8.7`'s Amdahl's Law profile via (1) **fused indexed gather-apply-scatter** (eliminating `S_sub` buffer copy traffic for dyadic/bucket tiers) and (2) **bucket-matrix LRU caching** (caching composed non-power-of-two matrices $M^{T_u}$ across epochs for discrete priority queues).

## Reproducibility
```bash
python3 -m unittest tests/test_v80.py tests/test_v81.py tests/test_v82.py tests/test_v83.py tests/test_v84.py tests/test_v85.py tests/test_v86.py tests/test_v87.py -v
python3 -m experiments.v87.cli --batch 1024 --reps 7 --cal-reps 5 --budget 24
```
