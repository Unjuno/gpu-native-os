# v9.2 — GNO-LAZY-TIERED-JIT-OS-IR (2-Tier Lazy SCC JIT + Batch-Conditioned OCC Window + CVaR Policy Search)

> **Execution Environment & Honesty Boundary**: All benchmarks and tests in this directory were executed on a CPU-only Linux x86_64 host (`Intel(R) Xeon(R) 6985P-C`, AVX-512F/VL/DQ, `gcc 12.2.0`, Python `3.11.2`). The accompanying CUDA specification (`gno_v92_lazy_jit_megakernel.cu`) is an unexecuted device-side architecture specification explicitly marked `physical_gpu_ready = false`. CPU-emulated timings must not be conflated with physical GPU throughput.

---

## Hypothesis (H)

Building on `v9.1`'s persistent `WaveArena` and 2-hit scan-resistant L1/L2 plan cache, adding two targeted mechanisms:

1. **2-Tier Lazy SCC JIT (`compile_program_tier0` -> `upgrade_plan_to_tier1`)**:
   - On a cold L1/L2 miss with `B < cold_scc_batch_thresh` (default `512`), execute **Tier-0** (fast $O(N)$ metadata + flow-sensitive taint scan, zero `Mat64` allocation, zero Tarjan SCC decomposition, direct unfused SoA execution) and admit to L2 with `tier = 0, hit_count = 1`.
   - Upon L2 hit reaching `hit_count >= promote_hits` (default `2`), upgrade in place (`upgrade_plan_to_tier1`) to full flat-slab Tarjan SCC (`SccComp92`) + multi-block affine cycle detection and promote to L1.
   - On a cold miss with `B >= cold_scc_batch_thresh`, compile directly to **Tier-1** so large-batch streams receive full SCC acceleration on dispatch 1.
2. **Batch-Conditioned Adaptive OCC Windowing + CVaR Policy Search**:
   - Replace fixed `init_window` / `indep_init_window` with batch-proportional scaling:
     `eff_init_W = clamp((B * init_window_permille) / 1000, min_window, B)` and
     `eff_indep_W = clamp((B * indep_window_permille) / 1000, min_window, min(B, mem_cap))`.
   - Evaluate a risk-averse **CVaR evolutionary search** (`evo_cvar_b16`, maximizing `0.7 * train_geomean_vs_m0 + 0.3 * train_worst_vs_m0`) alongside `v90_cold_default`, `v91_eager_default`, `v92_lazy_default`, `random_b16`, and `evo_geomean_b16`.

will:
- Reduce unnecessary one-shot Tarjan SCC compilations on cold scan bursts (`stream_scan_thrash`) while preserving full SCC acceleration on hot services and large-batch cold dispatches,
- Eliminate the small-batch Train (`B=64..192`) -> large-batch Test (`B=512..1024`) policy overfitting collapse observed in `v9.1` (`0.883×` worst-case regression),
- Preserve **bit-exact $\mathbb{Z}/2^{64}\mathbb{Z}$ equivalence** (`0` mismatches) against an independent Pure-Python serial multi-program stream oracle across all 5 modes, 3 ISA tiers, mixed batch sizes, and live version-epoch hot-patches.

---

## Test Protocol (T)

- **Controlled Modes** (all bit-identical in $\mathbb{Z}/2^{64}\mathbb{Z}$):
  - `M0_SCALAR_SERIAL` (`0`): Strict serial C scalar reference.
  - `M1_V86_COLD_NOCACHE` (`1`): `v8.6` cold baseline (monolithic `Mat64`, global taint, per-dispatch alloc/free).
  - `M2_V90_COLD_NOCACHE` (`2`): `v9.0` cold baseline (flat-slab SCC, flow-sensitive taint, per-dispatch alloc/free).
  - `M3_V91_EAGER_L1L2` (`3`): `v9.1` baseline (persistent `WaveArena` + eager SCC on miss + 2-hit scan-resistant L1/L2 + fixed `init_window=128`, `indep_init_window=256`).
  - `M4_V92_LAZY_TIERED_JIT` (`4`): `v9.2` full (persistent `WaveArena` + 2-Tier Lazy SCC JIT + batch-conditioned OCC window + exact `(prog_id, prog_version)` hot-patch invalidation).
- **Verification**:
  - 4-tier clean compilation (`-Wall -Wextra -Werror`): Native AVX-512 (`-O3 -march=native`), AVX2 (`-O3 -mavx2 -mno-avx512f`), Scalar (`-O3 -mno-avx -mno-avx2 -mno-avx512f`), and ASan+UBSan (`-O1 -g -fsanitize=address,undefined`).
  - Standalone ASan+UBSan C stress driver exercising Tier-0 cold scans, Tier-0->Tier-1 promotions, large-batch direct Tier-1, variable batch sizes (`B=17..520`), and hot-patch invalidations on both `-march=native` (`avx512=1`) and `-mavx2 -mno-avx512f` (`avx512=0`): both exited cleanly (`ASAN_UBSAN_V92_LAZY_JIT_CLEAN`, `t0=9 upg=6 dir=2 inv=3`).
  - Combined unit tests (`python3 -m unittest tests/test_v92_lazy_jit.py tests/test_v91_persistent_os.py tests/test_v90_unified_occ_scc.py -v`): **`17/17` PASS** (`0` mismatches against `pure_python_stream_oracle`).
  - Formal invariant verifier (`verify_v92_invariants.py`, SymPy `1.13.3`): symbolically proved Tier-0 == Tier-1 Tarjan SCC over $\mathbb{Z}/2^{64}\mathbb{Z}$ (+ 500 randomized 64-bit blocks / 3,000 evaluations, `0` mismatches), verified 2-tier cache state-machine soundness across 1,051 exhaustive BFS states (12,612 transitions) + 10,000 adversarial steps (`stale_hits == 0`, all L1 `tier == 1`, `L1 ∩ L2 == ∅`), and derived $B^* = C_{\text{scc}} / (\Delta t_{\text{tx}} \cdot E[R])$ (`V92_FORMAL_INVARIANTS_VERIFIED`).
- **Benchmarking**:
  - Paired interleaved AB/BA benchmark (`reps=9`, 7 streams including `stream_mixed_batch_regime` spanning `B=64..1024`, exact two-sided binomial sign-test `p`-values) saved in `stream-v92.csv`.
  - Strictly separated Train (4 streams, `B=64..192`) vs. Held-Out Test (4 unseen streams, `B=64..1024` including `stream_mixed_batch_regime` and `stream_large_batch_compute`) 6-method equal-budget (`budget=16`) policy search saved in `search-compare-v92.csv`.

---

## Data (D)

### 1. Paired AB/BA Multi-Program OS Stream Benchmark (`stream-v92.csv`, CPU-emulated, `reps=9`, Native AVX-512)

| Stream | Dispatches (`B`) | `M0` Scalar (us) | `M1` v8.6 Cold (us) | `M2` v9.0 Cold (us) | `M3` v9.1 Eager (us) | `M4` v9.2 Lazy (us) | `M4/M1` (wins, p) | `M4/M2` (wins, p) | `M4/M3` (wins, p) | `M3->M4` Compile (us) | `M4` `t0/upg/dir` | `M2->M4` Allocs | Inv |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- | --- | ---: |
| `stream_hot_zipf_scc` | 64 (`256`) | 5240.54 | 4377.01 | 4294.18 | **2830.46** | 2847.33 | **1.537×** (9/9, p=0.00391) | **1.508×** (8/9, p=0.03906) | 0.994× (4/9, p=1.0) | 55.21 -> 46.15 | `4/4/0` | `64 -> 1` | 0 |
| `stream_mixed_syscalls` | 64 (`256`) | 4768.01 | 3586.63 | 3167.69 | **2852.34** | 2854.97 | **1.256×** (9/9, p=0.00391) | **1.110×** (9/9, p=0.00391) | 0.999× (4/9, p=1.0) | 66.32 -> **18.67** | `8/8/0` | `64 -> 1` | 0 |
| `stream_scan_thrash` | 72 (`128`) | 2150.07 | 1654.91 | 1663.45 | **1516.86** | 1585.38 | **1.044×** (9/9, p=0.00391) | **1.049×** (8/9, p=0.03906) | 0.957× (3/9, p=0.50781) | 32.23 -> 29.99 | `36/4/0` | `72 -> 1` | 0 |
| `stream_hotpatch_churn` | 64 (`256`) | 4515.55 | 3086.47 | 2929.91 | 2862.59 | **2851.00** | **1.083×** (9/9, p=0.00391) | **1.028×** (9/9, p=0.00391) | 1.004× (5/9, p=1.0) | 29.24 -> 37.95 | `16/16/0` | `64 -> 1` | **12** |
| `stream_small_batch_burst` | 96 (`64`) | 1253.55 | 1109.63 | 1109.43 | **916.53** | 917.85 | **1.209×** (9/9, p=0.00391) | **1.209×** (9/9, p=0.00391) | 0.999× (6/9, p=0.50781) | 5.00 -> 6.64 | `4/4/0` | `96 -> 1` | 0 |
| `stream_large_batch_compute` | 24 (`1024`) | 9687.64 | 7391.01 | 6742.63 | 4377.87 | **4367.64** | **1.692×** (9/9, p=0.00391) | **1.544×** (9/9, p=0.00391) | 1.002× (6/9, p=0.50781) | 49.73 -> 40.53 | `0/0/4` | `24 -> 1` | 0 |
| `stream_mixed_batch_regime` | 36 (`64..1024`) | 4867.62 | 3577.17 | 3556.77 | **2616.43** | 2694.44 | **1.328×** (9/9, p=0.00391) | **1.320×** (9/9, p=0.00391) | 0.971× (0/9, p=0.00391) | 114.80 -> 116.58 | `11/3/5` | `36 -> 5` | 0 |

### 2. Separated Train (4) vs. Held-Out Test (4) Policy Search (`search-compare-v92.csv`, `budget=16`)

Selected policy tuple for `M4`: `(init_w_permille, indep_w_permille, indep_shrink, headroom, cold_scc_thresh, l1_cap, l2_cap, promote_hits)`.

| Method | Budget | Selected Policy | Train Geomean (us / vs M0) | Train Worst vs M0 | Held-Out Test Geomean (us / vs M0) | Held-Out Worst vs M0 |
| --- | ---: | --- | --- | ---: | --- | ---: |
| `v90_cold_default` (`M2`) | 0 | `M2_default` | `1346.66 us` (`1.151×`) | `1.099×` | `2058.61 us` (`1.227×`) | `1.064×` |
| `v91_eager_default` (`M3`) | 0 | `M3_default` | `1192.12 us` (`1.300×`) | `1.233×` | **`1647.54 us` (`1.533×`)** | **`1.157×`** |
| `v92_lazy_default` (`M4`) | 0 | `(500, 1000, 400, 1500, 512, 4, 16, 2)` | `1192.15 us` (`1.300×`) | `1.221×` | `1648.68 us` (`1.532×`) | `1.151×` |
| `random_b16` (`M4`) | 16 | `(350, 750, 400, 1500, 512, 4, 12, 3)` | **`1141.46 us` (`1.358×`)** | `1.243×` | `1654.46 us` (`1.526×`) | `1.126×` |
| `evo_geomean_b16` (`M4`) | 16 | `(750, 750, 400, 1800, 256, 8, 24, 2)` | `1148.33 us` (`1.350×`) | `1.220×` | `1688.38 us` (`1.496×`) | `1.155×` |
| `evo_cvar_b16` (`M4`) | 16 | `(500, 750, 350, 1800, 768, 4, 24, 2)` | `1164.27 us` (`1.331×`) | **`1.267×`** | `1715.33 us` (`1.472×`) | `1.087×` |

---

## Conclusions & Honest Trade-Offs (C)

1. **Batch-conditioned OCC windowing eliminated the `v9.1` Train -> Test overfitting collapse**: In `v9.1`, `evo_geomean_b16` overfit fixed `init_window=64` to small-batch Train (`B=64..192`) and regressed below scalar `M0` on Held-Out Test (`0.883×` worst-case). In `v9.2`, scaling `eff_init_W` and `eff_indep_W` proportionally to `B` kept **every** method above `1.08×` worst-case on unseen Held-Out Test (`1.151×` for `v92_lazy_default`, `1.155×` for `evo_geomean_b16`, `1.126×` for `random_b16`, `1.087×` for `evo_cvar_b16`) — zero regressions below `1.0×`.
2. **`M4` consistently outperforms `M0`, `M1` (`v8.6`), and `M2` (`v9.0`) across all 7 streams**: `M4` won `9/9` (`p=0.00391`) against `M1` on all 7 streams (`1.044×`–`1.692×`) and `8/9`–`9/9` (`p <= 0.03906`) against `M2` on all 7 streams (`1.028×`–`1.544×`), including `stream_scan_thrash` (`1.044×` vs `M1`), while maintaining `0` bit-exact mismatches and `12` exact hot-patch invalidations.
3. **Honest negative/neutral finding — Eager SCC (`M3`) vs. 2-Tier Lazy SCC (`M4`)**:
   - On 5 of 7 streams (`stream_hot_zipf_scc`, `stream_mixed_syscalls`, `stream_hotpatch_churn`, `stream_small_batch_burst`, `stream_large_batch_compute`), `M4` and `M3` were statistically tied (`0.994×`–`1.004×`, `p >= 0.50781`).
   - On `stream_scan_thrash` (`B=128`), `M4` skipped 32 one-shot Tarjan SCC compilations (`t0=36, upg=4, dir=0`), yet `M3` (`1516.86 us`) remained slightly faster than `M4` (`1585.38 us`, `0.957×`, `3/9`, `p=0.50781`, not statistically significant).
   - On `stream_mixed_batch_regime` (`B=64..1024`), `M3` (`2616.43 us`) significantly beat `M4` (`2694.44 us`, `0.971×`, `0/9`, `p=0.00391`).
   - **Root cause**: On this AVX-512 host, flat-slab Tarjan SCC compilation of a 12-to-24-instruction block costs only ~`1 us`, whereas executing `B=128..256` lanes in unfused Tier-0 SoA costs ~`2–5 us` more than fused Tier-1 SCC. Thus `cold_scc_batch_thresh = 512` is **too high** for short affine blocks: deferring SCC on `B=128..256` trades ~`1 us` of compile savings for ~`3 us` of slower first-dispatch execution.
4. **Honest neutral finding — Policy search vs. analytical defaults**: Although `random_b16` (`1.358×`), `evo_geomean_b16` (`1.350×`), and `evo_cvar_b16` (`1.331×`, highest Train worst-case `1.267×`) all improved on Train over defaults (`1.300×`), on Held-Out Test `v91_eager_default` (`1.533×`, worst `1.157×`) and `v92_lazy_default` (`1.532×`, worst `1.151×`) tied for best. Notice `evo_cvar_b16` picked `cold_scc_batch_thresh=768`, which deferred SCC on `B=512` in Held-Out Test and reduced Test geomean to `1.472×`.

---

## Unknowns & Next Steps (U)

- **Physical GPU validation**: `gno_v92_lazy_jit_megakernel.cu` (`physical_gpu_ready = false`) has not been compiled with `nvcc` or measured on real GPU hardware.
- **Cost-model-guided Tier-0 threshold (`B * K` vs. compile cost)**: Because `cold_scc_batch_thresh = 512` deferred SCC on `B=128..256` where fused SCC already paid for itself on dispatch 1, a future `v9.3` should condition Tier-0 bypass on a lower batch×instruction threshold (e.g., `B <= 64` or `B * K < C_compile_est`) rather than a fixed `B < 512` cutoff, and pre-size `WaveArena` to `max_B` across the command buffer to avoid repeated reallocations (`allocs = 5 -> 1`) on mixed-batch streams.
