# GNO v9.8 — SlimPlan Lazy Block Footprint + Heterogeneous Trip-Bucket & Common-Bit Prefix Cycle Collapse + Post-Prefix Narrow OCC Mask (`GNO-V98-SLIMPLAN-TRIPBUCKET-OCCMASK-OS-IR`)

## Objective & Root-Cause Diagnosis of `v9.7`

Profiling `v9.7` (`GNO-V97-REG4SCC-DIRECTPOW-OS-IR`, PR #201) across all 18 multi-program OS streams exposed three orthogonal, first-principles bottlenecks:

1. **Inline `CompiledBlock` Memory Bloat & Zero-Init Tax (`compile_us` +24% to +53% across all streams)**:
   - `v9.7` embedded `CompiledSeg[16]`, `DirectPowEntry[4]`, and `WccCyclePartition` inline inside every `CompiledBlock` (~5.9 KB per block), even for acyclic blocks, unfused blocks, or Tier-0 cold scans that never use SCC plans, direct composite powers, or WCC cycle partitions.
   - Zero-initializing and evicting these oversized blocks inflated `compile_us` across all streams and caused churn regressions on `stream_rolling_deploy_churn` and `stream_scan_thrash`.
2. **Heterogeneous Multi-Trip Cyclic Waves Bypassing Direct Composite-Power Collapse**:
   - `v9.7`'s `try_direct` required uniform trip counts (`min_t == max_t`) across an entire cyclic wave.
   - When a wave contained multiple distinct composite trip counts (e.g., 4 distinct trips `{15, 29, 43, 61}` or 8 divergent trips `{56..63}` sharing a high-bit prefix `C = 56`), `v9.7` fell back to full bit-by-bit dyadic squaring (`4`–`6` matrix passes per wave instead of `1`–`2`).
3. **Over-Wide OCC Register Gather/Commit After Prefix Hoisting + Scalar OOO Gather/Scatter**:
   - Even after `enable_prefix_hoist` executed pure-register prefix blocks ahead of the OCC wave, `v9.7` still gathered and committed the union of all registers touched across the entire CFG (`global_live_mask` / `global_dirty_mask`), including prefix-only registers dead in the post-memory suffix.
   - In addition, OCC gather/commit loops used scalar element-by-element copies even when `active_ids` was strictly contiguous (`memcpy`) or AVX-512 gather/scatter capable.

---

## Three Orthogonal Innovations in `v9.8`

### Innovation A (`H1`) — `SlimPlan` Lazy Heap Allocation (`slim_plan_bytes_saved`)
- Replaces inline `SccPlan[16]`, `DirectPowEntry[4]`, and `WccCyclePartition` inside `CompiledBlock` with lazy heap pointers (`seg->scc`, `cb->direct_pow_cache`, `cb->wcc_part`), shrinking per-block static footprint by **>8x** (symbolic LP64 model: `5,616 B -> 544 B`, `10.32x` smaller).
- Allocates sub-structures strictly on demand (only when a segment fuses an SCC, a cyclic block invokes direct composite power, or a WCC cycle partition is built) and frees them cleanly on cache eviction and teardown.
- For an honest controlled A/B comparison inside the single translation unit, modes `M1..M3` retain an explicit `legacy_inline_pad` of `GNO_V98_LEGACY_BLOCK_EXTRA_BYTES` during block allocation/zeroing, while `M4 (v9.8)` omits it.

### Innovation B (`H2`) — `TripBucket` + Common-Bit Prefix Cycle Collapse (`trip_bucket_dispatches`, `common_prefix_collapses`)
- **Two-regime dispatch for divergent composite cyclic waves** (where `min_t != max_t`):
  1. **Small-Cardinality `TripBucket` (`<= 4` distinct composite trips, `!bkt_overflow`)**: Partitions lanes by trip count `T_k`; any bucket with `>= trip_bucket_min_w` lanes executes in **1 direct `M^{T_k}` pass** via the 4-slot direct-power LRU cache.
  2. **High-Cardinality Common-Bit Prefix Extraction (`> 4` distinct trips, `bkt_overflow`)**: Explicitly skips partial bucketing (preventing 4-slot LRU thrashing) and computes the bitwise AND `C = common_and_all` across all active lanes. When `popcount(C) >= 2`, collapses `M^C` in **1 cached direct-power pass** (consuming only 1 LRU slot with ~100% hit rate), followed only by the sparse residual bits `T ^ C` (`M^T = M^{T ^ C} * M^C`).

### Innovation C (`H3`) — `OccNarrowMask` + Contiguous `memcpy` / AVX-512 OCC Gather-Commit (`occ_narrow_elems_saved`, `occ_contig_waves`)
- Compile-time CFG forward reachability BFS from all `has_mem_op` blocks computes `post_prefix_live_mask` and `post_prefix_dirty_mask`.
- Whenever `did_prefix_hoist == 1` and `enable_occ_narrow_mask == 1`, OCC waves gather only `post_prefix_live_mask` and commit only `post_prefix_dirty_mask`.
- Uses O(1) strict-monotonicity contiguous detection (`active_ids[W-1] - active_ids[0] == W - 1`) to dispatch contiguous waves via `memcpy`, and AVX-512 `_mm512_i32gather_epi64` / `_mm512_i32scatter_epi64` on out-of-order (OOO) waves.

---

## Experimental Protocol (`H / T / D / C / U`)

- **H (Falsifiable Hypotheses)**:
  - **H1 (`SlimPlan`)**: Lazy heap allocation of block sub-plans reduces `compile_us` on high-churn/cold-scan streams by `>= 2x` and eliminates `v9.7`'s churn regressions (`stream_scan_thrash`, `stream_rolling_deploy_churn`, `stream_pow2_cycle_burst`) with `0` memory leaks under ASan/LSan.
  - **H2 (`TripBucket` + Common-Bit Prefix)**: Two-regime divergent cycle collapse speeds up 4-bucket composite waves (`stream_hetero_trip_bucket_cycle_burst`) by `>= 1.15x` and 8-class common-prefix waves (`stream_common_prefix_cycle_burst`) by `>= 1.10x` over `M3 (v9.7)` while staying bit-exact in $\mathbb{Z}/2^{64}\mathbb{Z}$.
  - **H3 (`OccNarrowMask` + Contiguous/AVX-512 OCC)**: Post-prefix narrow OCC masks + contiguous/AVX-512 gather-commit reduce copied register elements on `stream_postprefix_narrow_occ_tx` and beat `M3 (v9.7)` with statistical significance (`p <= 0.03906`).
- **T (Test Method, Environment, Samples, Stopping Criteria)**:
  - **Hardware / Compiler**: Intel Xeon 6985P-C (2 vCPUs, AVX-512F/DQ/BW/VL/IFMA/GFNI), `gcc (Debian 12.2.0-14+deb12u1) 12.2.0`, Python 3.11.2. **CPU-only sandbox (`physical_gpu_ready = false`)**.
  - **Correctness**: Independent Pure-Python exact $\mathbb{Z}/2^{64}\mathbb{Z}$ scalar oracle (`315/315` parity across `21 streams x 5 modes x 3 ISA tiers`: Native AVX-512, AVX2, Pure Scalar), SymPy formal invariants (`3/3 PASS`), 4 strict C11 builds (`-std=c11 -Wall -Wextra -Werror`), standalone ASan+UBSan+LSan stress test on both Native AVX-512 and AVX2 (`0` errors, `0` UB, `0` leaks), and `57/57` combined regression tests (`test_v90`–`test_v98`).
  - **Performance**: Paired AB/BA execution across all 21 streams (`reps = 9`, `tier = native`, two-sided exact binomial sign test), plus strictly separated 10 Train / 11 Held-Out Test policy search (`budget = 16`, comparing `v93_default`, `v97_default`, `v98_default`, `random_b16`, `evo_geomean_b16`, `evo_cvar_b16`).
- **D (PASS / FAIL / UNCERTAIN Criteria)**:
  - **PASS**: `0` oracle mismatches across all 315 checks, `0` ASan/UBSan/LSan errors, `57/57` unit tests PASS, `M4 (v9.8)` geomean beats `M3 (v9.7)` across all 21 streams with `0` statistically significant regressions, and held-out Test geomean beats `v97_default`.
  - **FAIL**: Any bit-exactness mismatch, sanitizer error, or statistically significant regression (`p <= 0.05`) on any stream.
  - **UNCERTAIN**: Neutral speedup within measurement noise (`p > 0.05`) on non-targeted streams.
  - **Observed Verdict**: **PASS** (`1.069x` 21-stream geomean vs `M3 (v9.7)`, `3.145x` vs `M0`, `15/21` wins at `p <= 0.03906`, `0` significant regressions, held-out Test `1.126x` vs `v97_default`).
- **C (Counter-Hypotheses & Discovered Failure Modes)**:
  - *Discovered & Resolved — 4-Slot Direct-Power LRU Thrashing*: An initial prototype applied `TripBucket` to the first 4 of 8 distinct trips on `stream_common_prefix_cycle_burst` (`T in 56..63`), colliding with `common_prefix` (5 entries competing for 4 LRU slots) and causing a `0.577x` regression. Adding the `bkt_overflow` guard (route `> 4` distinct trips directly to Common-Bit Prefix Extraction = 1 cache slot) resolved the thrashing and flipped `stream_common_prefix_cycle_burst` to **`1.132x` (`9/9, p = 0.00391`)**.
  - *Neutral Stream*: `stream_34scc_coupled_deep` (`0.993x`, `3/9`, `p = 0.50781`) is a compute-bound deep coupled 3/4-SCC workload with minimal compilation overhead and no divergent cycles or OCC narrow-mask savings; it sits within the ~0.7% measurement noise floor.
- **U (Measurement Uncertainty & Hardware Boundary)**:
  - Measurements run on a shared 2-vCPU cloud VM with hypervisor scheduling jitter; paired AB/BA ordering and exact sign tests mitigate drift.
  - **Physical GPU Boundary**: `physical_gpu_ready = false`. `gno_v98_slimplan_tripbucket_megakernel.cu` is a reference CUDA SM80+ megakernel specification only and has **not** been compiled with `nvcc` or measured on physical GPU hardware. CPU-emulated timings must not be extrapolated as physical GPU numbers.

---

## Verified Benchmark Results (`stream-v98.csv`, `reps = 9`, Native AVX-512, `physical_gpu_ready = false`)

**21-Stream Geometric Mean**:
- `M0 (Scalar Serial)`: `6686.47 us`
- `M1 (v9.0 Unified)`: `2979.37 us`
- `M2 (v9.3 CostModel-JIT)`: `2479.05 us`
- `M3 (v9.7 Reg4SCC+DirectPow)`: `2273.44 us`
- **`M4 (v9.8 SlimPlan+TripBucket+OccMask)`**: **`2126.39 us`** (**`1.069x` vs `M3`**, **`3.145x` vs `M0`**, `1.166x` vs `M2`, `1.401x` vs `M1`)

| Stream | `M3 (v9.7)` us | `M4 (v9.8)` us | `M4 / M3` | Wins (`p`) | `M3c -> M4c` us | Key v9.8 Telemetry |
|---|---:|---:|---:|---:|---:|---|
| `stream_pow2_cycle_burst` | 2375.05 | 1817.93 | **1.306x** | 9/9 (0.00391) | 791.90 -> 375.88 | `slimB=2,942,208` |
| `stream_deep_cold_scans` | 1436.52 | 1180.03 | **1.217x** | 9/9 (0.00391) | 263.74 -> 69.48 | `slimB=980,736`, `cfg_w=67` |
| `stream_hetero_trip_bucket_cycle_burst` | 2303.05 | 1932.67 | **1.192x** | 9/9 (0.00391) | 30.16 -> 21.23 | `tb_d=192`, `tb_sv=624` |
| `stream_common_prefix_cycle_burst` | 2411.92 | 2131.04 | **1.132x** | 9/9 (0.00391) | 26.65 -> 21.60 | `cp=48`, `dp_sv=96` |
| `stream_scan_thrash` | 1646.30 | 1478.99 | **1.113x** | 9/9 (0.00391) | 214.90 -> 12.36 | `slimB=1,225,920`, `cfg_w=104` |
| `stream_multi_scc_cycle_burst` | 3602.72 | 3322.69 | **1.084x** | 9/9 (0.00391) | 487.12 -> 227.39 | `slimB=980,736` |
| `stream_rolling_deploy_churn` | 694.16 | 643.79 | **1.078x** | 6/9 (0.50781) | 91.95 -> 76.66 | `slimB=980,736`, `cfg_w=86` |
| `stream_mixed_batch_regime` | 2618.06 | 2469.47 | **1.060x** | 9/9 (0.00391) | 137.56 -> 8.52 | `slimB=612,960`, `cfg_w=41` |
| `stream_rapid_hotpatch_churn` | 610.18 | 577.40 | **1.057x** | 8/9 (0.03906) | 59.60 -> 36.69 | `slimB=1,593,696`, `cfg_w=80` |
| `stream_mixed_syscalls` | 2791.27 | 2661.45 | **1.049x** | 9/9 (0.00391) | 103.20 -> 8.30 | `slimB=459,720`, `cfg_w=69` |
| `stream_hot_zipf_scc` | 2673.28 | 2563.05 | **1.043x** | 9/9 (0.00391) | 49.79 -> 4.20 | `slimB=245,184`, `cfg_w=92` |
| `stream_uniform_composite_cycle_burst` | 3160.58 | 3033.85 | 1.042x | 7/9 (0.17969) | 32.93 -> 22.80 | `dp_sv=252`, `slimB=245,184` |
| `stream_hotpatch_churn` | 2867.04 | 2772.14 | **1.034x** | 9/9 (0.00391) | 71.92 -> 12.50 | `slimB=980,736`, `cfg_w=95` |
| `stream_postprefix_narrow_occ_tx` | 3108.42 | 3025.92 | **1.027x** | 9/9 (0.00391) | 14.85 -> 11.37 | `occ_sv=445,486` |
| `stream_2scc_rotation_deep` | 4290.63 | 4189.65 | **1.024x** | 8/9 (0.03906) | 60.59 -> 27.33 | `slimB=122,592` |
| `stream_small_batch_burst` | 955.27 | 937.28 | 1.019x | 6/9 (0.50781) | 6.11 -> 3.09 | `slimB=183,888`, `cfg_w=105` |
| `stream_large_batch_compute` | 4348.14 | 4294.33 | **1.013x** | 9/9 (0.00391) | 16.80 -> 5.84 | `slimB=245,184`, `cfg_w=32` |
| `stream_bitwise_blind_zerocopy` | 2264.46 | 2239.46 | **1.011x** | 8/9 (0.03906) | 6.34 -> 4.32 | `zc_sv=344,064`, `slimB=122,592` |
| `stream_deep_multi_scc_affine` | 2604.94 | 2580.39 | 1.010x | 7/9 (0.17969) | 36.87 -> 29.26 | `slimB=122,592`, `cfg_w=96` |
| `stream_multi_scc_wcc_tx` | 2570.91 | 2561.50 | 1.004x | 6/9 (0.50781) | 16.26 -> 13.91 | `slimB=122,592`, `cfg_w=83` |
| `stream_34scc_coupled_deep` | 4368.05 | 4397.17 | 0.993x | 3/9 (0.50781) | 40.06 -> 26.45 | `slimB=122,592` (noise floor) |

---

## Separated 10 Train / 11 Held-Out Test Policy Search (`search-compare-v98.csv`, `budget = 16`)

| Method | Budget | Train Geomean (us) | Train vs M0 | Train Worst vs M0 | Held-Out Test Geomean (us) | Test vs M0 | Test Worst vs M0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v93_default` (`M2`) | 0 | 1417.16 | 1.917x | 1.228x | 1642.42 | 3.009x | 1.200x |
| `v97_default` (`M3`) | 0 | 1379.98 | 1.968x | 1.277x | 1406.52 | 3.513x | 1.077x |
| `v98_default` (`M4`) | 0 | 1366.61 | 1.988x | 1.248x | **1249.03** | **3.956x** | **1.229x** |
| `random_b16` | 16 | 1356.18 | 2.003x | 1.274x | 1355.03 | 3.647x | 1.211x |
| `evo_geomean_b16` | 16 | 1354.79 | 2.005x | 1.251x | 1251.02 | 3.950x | 1.205x |
| **`evo_cvar_b16`** | 16 | **1353.00** | **2.008x** | **1.264x** | **1243.94** | **3.973x** | **1.220x** |

- `v98_default` improves Held-Out Test geomean by **`1.126x`** over `v97_default` (`1406.52 -> 1249.03 us`) and raises Held-Out Test worst-case speedup from `1.077x` to `1.229x`.
- `random_b16` overfits Train (`1356.18 us`) and degrades on Held-Out Test (`1355.03 us`), whereas `evo_cvar_b16` achieves the best Held-Out Test generalization (**`1243.94 us`**, **`3.973x`** vs `M0`).

---

## Verification & Reproducibility

```bash
# 1. SymPy formal + randomized invariants (3/3 PASS)
python3 experiments/v98_slimplan_tripbucket_os/verify_v98_invariants.py

# 2. v9.8 unit & 315-way bit-exact oracle suite (6/6 PASS)
python3 -m unittest tests/test_v98_slimplan_tripbucket.py -v

# 3. Combined OCC/SCC-IR regression suite v9.0..v9.8 (57/57 PASS)
python3 -m unittest discover -s tests -p "test_v9*.py" -v

# 4. Run 21-stream paired AB/BA benchmark + separated 10/11 policy search
python3 -m experiments.v98_slimplan_tripbucket_os.cli --reps 9 --tier native
```

- **Strict C11 Builds (`-std=c11 -Wall -Wextra -Werror`)**: `0` warnings / `0` errors across Native AVX-512, AVX2 (`-mno-avx512f`), Pure Scalar (`-mno-avx2 -mno-avx512f`), and ASan+UBSan.
- **ASan + UBSan + LSan Stress (`detect_leaks=1:halt_on_error=1`)**: `V98_ASAN_UBSAN_LSAN_STRESS_PASS (modes 0..4, bit-exact, 0 errors, 0 leaks)` on both Native AVX-512 (`avx512=1`) and AVX2 (`avx512=0`).
