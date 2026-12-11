# GNO v9.6: Register-Resident 2-SCC Micro-Kernel, 2-Bit Adaptive Churn-Epoch & Lazy Bit-Mask Cycle SCC (`GNO-REG2SCC-EPOCH-OS-IR`)

> **Hardware Boundary (`physical_gpu_ready = false`)**: All measurements, unit tests, and sanitizer runs in this experiment execute on a **CPU-only Linux x86\_64** host with Native AVX-512F/VL/DQ (`-O3 -march=native`), AVX2 (`-O3 -mavx2 -mno-avx512f`), and pure Scalar (`-O3 -mno-avx -mno-avx2 -mno-avx512f`) C backends. `gno_v96_reg2scc_epoch_megakernel.cu` is a **device-architecture specification and honesty boundary** only; **no physical GPU or CUDA execution is claimed**.

---

## Hypothesis (H)

Building directly on v9.5 (`experiments/v95_depth_aware_wcc_os/`), three remaining CPU-emulated OS stream overheads are orthogonal to v9.5's depth-aware WCC gate, per-entry sticky hysteresis, and in-place 1-SCC execution:

1. **H1 — Register-Resident Zero-`S_tmp` 2-SCC Micro-Kernel**: Because Tarjan emits SCCs in **consumer-before-producer** order, neither output register (`r0 = out_regs[0]`, `r1 = out_regs[1]`) of a size-2 cyclic SCC (`n_out == 2`) is read by any later SCC. Processing 8 batch lanes at a time in AVX-512DQ ZMM registers (`acc0`, `acc1` live simultaneously while loading each shared external input `S[in_j]+p` once per chunk, plus a scalar local tail) and writing `acc0 -> S[r0]+p` and `acc1 -> S[r1]+p` directly in-place eliminates `S_tmp` scratchpad writes and `memcpy` copy-back for size-2 coupled rotations / `SWAP` chains bit-exactly over $\mathbb{Z}/2^{64}\mathbb{Z}$.
2. **H2 — 2-Bit Adaptive Churn-Epoch Decay for Sticky-Tier-1 (`churn_epoch_thresh = 2`, `churn_cool_hits = 8`)**: v9.5's per-entry `sticky_min_prev_hits = 2` still pays one wasted Sticky-Tier-1 recompile on the *first* version bump of every hot service during a multi-program rolling deployment. Maintaining a cache-global 2-bit saturating `churn_epoch` (`0..3`, incremented on every `(prog_id, prog_version)` invalidation and cooled by 1 after `churn_cool_hits` consecutive fresh cache hits) and suppressing non-cyclic Sticky-Tier-1 when `churn_epoch >= churn_epoch_thresh` (while always allowing cyclic programs to bypass suppression) will cut rolling-deployment compile spikes without degrading steady-state cyclic services.
3. **H3 — Demand-Driven Lazy Bit-Mask Cycle SCC Materialization**: In v9.5, `ensure_cycle_powers` eagerly calls `build_scc_plan_from_mat64` on every dyadic bit `0..need_bits-1` even when a batch's trip counts only touch a sparse subset of bits (such as power-of-2 trip counts `T = 32` or `T = 64`). Computing `used_bit_mask` across `trip_w[0..sub_W-1]` up front, building `P_scc[b]` strictly for active bits while storing compact `d_act * (d_act + 1)` active-submatrix slices (`P_mat_compact`, avoiding 32 KB `Mat64` heap allocations and glibc `mmap` overhead) for deferred bits, and materializing deferred bits strictly on demand in later waves will eliminate unused Tarjan SCC builds on power-of-2 and sparse-bit cyclic streams.

---

## Test Plan & Verification (T)

### 1. Execution Modes (5-Mode Head-to-Head Comparison)
All 5 modes execute the same multi-program OS stream over $\mathbb{Z}/2^{64}\mathbb{Z}$ and are verified bit-exact against an independent pure-Python scalar oracle and `M0`:
- **`M0`**: Strict Serial C Scalar Reference
- **`M1`**: v9.0 Unified OCC+SCC (no persistent arena or plan cache)
- **`M2`**: v9.3 CostModel-JIT + Pre-sized Wave Arena + AVX-512DQ Tier-0
- **`M3`**: v9.5 Depth-Aware WCC + Hysteresis Sticky-Tier-1 + Reverse-Topological In-Place 1-SCC
- **`M4`**: v9.6 Reg2SCC + 2-Bit Churn-Epoch + Lazy Bit-Mask Cycle SCC

### 2. 4-Tier Clean C Compilation (`-Wall -Wextra -Werror`)
Compiled `experiments/v96_reg2scc_epoch_os/gno_v96_reg2scc_epoch.c` cleanly (`0` warnings, `0` errors) across all 4 tiers:
- Native AVX-512: `gcc -O3 -march=native -Wall -Wextra -Werror -fPIC -shared`
- AVX2 fallback: `gcc -O3 -mavx2 -mno-avx512f -Wall -Wextra -Werror -fPIC -shared`
- Pure Scalar fallback: `gcc -O3 -mno-avx -mno-avx2 -mno-avx512f -Wall -Wextra -Werror -fPIC -shared`
- ASan+UBSan standalone stress binary (both `-march=native` and `-mavx2 -mno-avx512f`): `gcc -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror`

### 3. Standalone ASan+UBSan Stress Verification (Native AVX-512 & AVX2)
Exercised all 5 modes (`M0..M4`) on odd tail batch widths (`B = 1, 7, 13, 65, 153`), coupled 2-SCC + external inputs + 3-SCC `S_tmp` + 1-SCC in-place, rolling-deploy 2-bit churn-epoch suppression + cyclic bypass + cooldown, and lazy cycle SCC materialization + compact unpack + power resize (`T = 32 -> 17 -> 64`), with `0` ASan/UBSan errors and `0` leaks on both ISA tiers:
```text
--- Compiling & running ASan+UBSan (Native AVX-512) ---
=== v9.6 ASan+UBSan Stress Test ===
  [PASS] InnovA 2-SCC + 3-SCC + 1-SCC tails (B=1,7,13,65,153): 2scc_ops=5, 1scc_ops=5, copyback_saved=717
  [PASS] InnovB churn-epoch: M3_sticky=5, M4_sticky=2, M4_suppressed=3 (cycle bypassed)
  [PASS] InnovC lazy cycle SCC + compact unpack + resize (T=32->17->64): M3_built=9, M4_built=1, M4_skipped=8
=== ALL ASAN+UBSAN CHECKS PASSED ===
--- Compiling & running ASAN+UBSAN (AVX2) ---
=== v9.6 ASan+UBSan Stress Test ===
  [PASS] InnovA 2-SCC + 3-SCC + 1-SCC tails (B=1,7,13,65,153): 2scc_ops=5, 1scc_ops=5, copyback_saved=717
  [PASS] InnovB churn-epoch: M3_sticky=5, M4_sticky=2, M4_suppressed=3 (cycle bypassed)
  [PASS] InnovC lazy cycle SCC + compact unpack + resize (T=32->17->64): M3_built=9, M4_built=1, M4_skipped=8
=== ALL ASAN+UBSAN CHECKS PASSED ===
```

### 4. Unit & Combined Regression Suite
- `tests/test_v96_reg2scc_epoch.py`: **7/7 PASS** (bit-exact `M0..M4` × 3 ISA tiers against pure-Python scalar oracle, AVX-512 Tier-0 tails `B = 1, 7, 13, 65`, Innovation A 2-SCC in-place + external inputs + tails + deep rotation telemetry, Innovation B 2-bit churn-epoch suppression + cyclic bypass + cooldown, Innovation C lazy cycle SCC single-batch and multi-batch `T = 32 -> 17` demand materialization, CUDA honesty marker).
- Combined `unittest` across `test_v90`..`test_v96`: **45/45 PASS** (`0` failures, `0` skips).

---

## Data & Benchmark Results (D)

### 1. 15-Workload Paired AB/BA OS Stream Benchmark (`stream-v96.csv`, `reps = 9`, Native AVX-512)

| Stream | `M0` (us) | `M1` v9.0 (us) | `M2` v9.3 (us) | `M3` v9.5 (us) | `M4` v9.6 (us) | `M4/M3` (wins, p) | `M4/M2` (wins, p) | `M4/M0` | `ip2` | `ep_sup` | `lz_b/sk` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stream_hot_zipf_scc` | 4918.72 | 4038.98 | 2735.61 | 2741.36 | 2711.37 | 1.011x (7/9, 0.17969) | 1.009x (5/9, 1.0) | 1.814x | 0 | 0 | 0/0 |
| `stream_mixed_syscalls` | 5087.25 | 4885.95 | 2968.00 | 2935.02 | 2929.91 | 1.002x (5/9, 1.0) | 1.013x (6/9, 0.50781) | 1.736x | 0 | 0 | 4/0 |
| `stream_scan_thrash` | 2622.36 | 2568.09 | 1669.31 | 1679.77 | 1622.50 | 1.035x (6/9, 0.50781) | 1.029x (7/9, 0.17969) | 1.616x | 0 | 0 | 0/0 |
| `stream_hotpatch_churn` | 5069.19 | 5014.01 | 2948.03 | 2860.81 | 2838.54 | 1.008x (5/9, 1.0) | 1.039x (6/9, 0.50781) | 1.786x | 0 | 0 | 0/0 |
| `stream_small_batch_burst` | 1266.42 | 1119.07 | 928.69 | 939.04 | 936.68 | 1.003x (5/9, 1.0) | 0.992x (4/9, 1.0) | 1.352x | 0 | 0 | 0/0 |
| `stream_large_batch_compute` | 9692.24 | 7089.91 | 4337.76 | 4298.78 | 4301.81 | 0.999x (7/9, 0.17969) | 1.008x (6/9, 0.50781) | 2.253x | 0 | 0 | 0/0 |
| `stream_mixed_batch_regime` | 4849.07 | 3649.68 | 2587.17 | 2587.40 | 2582.99 | 1.002x (6/9, 0.50781) | 1.002x (6/9, 0.50781) | 1.877x | 0 | 0 | 0/0 |
| `stream_deep_cold_scans` | 1771.26 | 1371.63 | 1324.88 | 1329.95 | 1323.69 | 1.005x (5/9, 1.0) | 1.001x (3/9, 0.50781) | 1.338x | 0 | 0 | 0/0 |
| `stream_multi_scc_wcc_tx` | 4936.17 | 2668.32 | 2608.84 | 2569.87 | 2572.39 | 0.999x (2/9, 0.17969) | 1.014x (7/9, 0.17969) | 1.919x | 888 | 0 | 0/0 |
| `stream_multi_scc_cycle_burst` | 25282.51 | 4311.88 | 5766.43 | 3672.48 | 3655.88 | 1.005x (6/9, 0.50781) | **1.577x (9/9, 0.00391)** | 6.916x | 0 | 0 | 112/0 |
| `stream_deep_multi_scc_affine` | 6060.99 | 2883.99 | 2743.26 | 2687.23 | 2507.60 | **1.072x (9/9, 0.00391)** | **1.094x (9/9, 0.00391)** | 2.417x | 832 | 0 | 0/0 |
| `stream_rapid_hotpatch_churn` | 807.61 | 842.60 | 600.92 | 608.88 | 596.55 | **1.021x (8/9, 0.03906)** | 1.007x (6/9, 0.50781) | 1.354x | 0 | 3 | 0/0 |
| `stream_2scc_rotation_deep` | 16713.57 | 6730.08 | 4874.22 | 4578.70 | 4441.72 | **1.031x (9/9, 0.00391)** | **1.097x (9/9, 0.00391)** | 3.763x | 1024 | 0 | 0/0 |
| `stream_rolling_deploy_churn` | 915.70 | 892.34 | 682.84 | 720.79 | 661.63 | **1.089x (9/9, 0.00391)** | 1.032x (6/9, 0.50781) | 1.384x | 0 | 15 | 0/0 |
| `stream_pow2_cycle_burst` | 14663.80 | 2579.28 | 3767.07 | 3100.98 | 2333.59 | **1.329x (9/9, 0.00391)** | **1.614x (9/9, 0.00391)** | 6.284x | 144 | 0 | 48/264 |
| **15-Stream Geomean** | **4420.41** | **2771.44** | **2233.35** | **2131.02** | **2053.34** | **1.038x** | **1.088x** | **2.153x** | — | — | — |

Key telemetry highlights (`M4` vs `M3` / `M2`):
- **`stream_pow2_cycle_burst`** (Innovation C + A): Skips **`264 / 312` (`84.6%`)** of cycle Tarjan SCC builds (`lz_b = 48, lz_sk = 264`) alongside `144` in-place 2-SCC ops (`36,864` copy-back elements saved) and `21.50x` dyadic cycle MAC reduction, delivering **`1.329x` vs v9.5 (`9/9, p = 0.00391`)** and **`1.614x` vs v9.3 (`9/9, p = 0.00391`)**.
- **`stream_rolling_deploy_churn`** (Innovation B): Suppresses `15` non-cyclic rolling-deploy sticky recompiles (`ep_sup = 15`, keeping `m4_sticky_t1 = 1`), cutting compile time from `145.68 us` (`M3`) to `89.85 us` (`M4`) and achieving **`1.089x` vs v9.5 (`9/9, p = 0.00391`)**.
- **`stream_deep_multi_scc_affine`** (Innovation A on existing v9.5 stream): Adds `832` in-place 2-SCC ops (`328,800` total `S_tmp` copy-back elements saved across 1-SCC + 2-SCC), delivering **`1.072x` vs v9.5 (`9/9, p = 0.00391`)** and **`1.094x` vs v9.3 (`9/9, p = 0.00391`)**.
- **`stream_2scc_rotation_deep`** (Innovation A): Executes `1024` in-place 2-SCC ops eliminating `524,288` `uint64_t` `S_tmp` copy-back elements (`100%` of 2-SCC scratchpad traffic), achieving **`1.031x` vs v9.5 (`9/9, p = 0.00391`)** and **`1.097x` vs v9.3 (`9/9, p = 0.00391`)**.
- **`stream_rapid_hotpatch_churn`** (Innovation B on existing v9.5 stream): Suppresses `3` wasted sticky recompiles (`ep_sup = 3`), cutting compile time from `67.25 us` (`M3`) to `55.84 us` (`M4`) and delivering **`1.021x` vs v9.5 (`8/9, p = 0.03906`)** while closing v9.5's small gap to v9.3 (`M4/M2 = 1.007x`).

### 2. Separated Train (7) vs. Held-Out Test (8) Policy Search (`search-compare-v96.csv`, `budget = 16`)

| Method | Budget | Train Geomean (us) | Train vs `M0` | Train Worst vs `M0` | Held-Out Test Geomean (us) | Held-Out Test vs `M0` | Held-Out Worst vs `M0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v93_default` (`M2`) | 0 | 1365.3 | 1.788x | 1.353x | 1496.6 | 1.992x | 1.305x |
| `v95_default` (`M3`) | 0 | 1317.6 | 1.853x | 1.371x | 1360.7 | 2.191x | 1.171x |
| `v96_default` (`M4`) | 0 | 1330.5 | 1.835x | 1.363x | 1316.9 | 2.264x | 1.244x |
| `random_b16` (`M4`) | 16 | 1257.8 | 1.941x | 1.432x | 1394.8 | 2.137x | 1.239x |
| `evo_geomean_b16` (`M4`) | 16 | 1263.9 | 1.931x | 1.434x | 1315.7 | 2.266x | 1.294x |
| `evo_cvar_b16` (`M4`) | 16 | 1269.7 | 1.923x | 1.433x | **1283.5** | **2.322x** | **1.307x** |

`v96_default` outperforms `v95_default` on the 8-stream held-out test suite (`2.264x` vs `2.191x`, worst-case `1.244x` vs `1.171x`), and `evo_cvar_b16` generalizes best (`2.322x` held-out geomean, `1.307x` held-out worst-case), whereas `random_b16` mildly overfits the 7 training streams (`1.941x` train -> `2.137x` held-out test).

---

## Conclusions & Honest Limitations (C)

- **What Worked**:
  - All three innovations produced statistically significant (`p <= 0.03906`) end-to-end speedups over v9.5 on their targeted workloads (`1.329x` on `stream_pow2_cycle_burst`, `1.089x` on `stream_rolling_deploy_churn`, `1.072x` on `stream_deep_multi_scc_affine`, `1.031x` on `stream_2scc_rotation_deep`, `1.021x` on `stream_rapid_hotpatch_churn`) with **zero regressions** across all 15 streams (all remaining 10 streams at `0.999x–1.035x` noise-floor parity vs `M3`, `1.038x` overall 15-stream geomean vs `M3`, `2.153x` vs `M0`).
  - Storing Innovation C's deferred dyadic powers as compact `d_act * (d_act + 1)` active-submatrix slices (`P_mat_compact`, ~6–8 KB) rather than full 32 KB `Mat64` structs was essential: an initial naive `Mat64 *P_mat` allocation (`7 * 32 KB = 224 KB`) exceeded glibc's `128 KB` `mmap` threshold and caused a `0.748x` regression on `stream_pow2_cycle_burst` due to kernel `mmap`/`munmap` page-fault overhead; compacting to active rows reversed it to `1.329x` (`9/9`).
- **Honest Neutral / Negative Findings**:
  - On `stream_multi_scc_wcc_tx`, despite `888` in-place 2-SCC ops (`118,920` copy-back elements saved), end-to-end speedup vs `M3` is flat (`0.999x`, `2/9, p = 0.17969`) because OCC transaction validation and indirect memory accesses dominate runtime rather than affine `S_tmp` copy-back.
  - On `stream_multi_scc_cycle_burst`, every dyadic bit is exercised in the first wave (`lz_b = 112, lz_sk = 0`), so Innovation C provides no skip savings and stays at parity with `M3` (`1.005x`, `6/9, p = 0.50781`).
  - All results are CPU-emulated (`physical_gpu_ready = false`); GPU warp-level register pressure and shared-memory trade-offs for 2-SCC ZMM-style register residency remain untested on physical CUDA hardware.

---

## Usage (U)

```bash
# Run v9.6 unit tests
python3 -m unittest tests/test_v96_reg2scc_epoch.py -v

# Run combined v9.0..v9.6 regression suite
python3 -m unittest tests/test_v90_unified_occ_scc.py tests/test_v91_persistent_os.py \
    tests/test_v92_lazy_jit.py tests/test_v93_costmodel_jit.py \
    tests/test_v94_comp_scc.py tests/test_v95_depth_aware_wcc.py \
    tests/test_v96_reg2scc_epoch.py -v

# Run 15-workload paired AB/BA benchmark + 7v8 policy search (Native AVX-512)
python3 -m experiments.v96_reg2scc_epoch_os.cli --reps 9 --budget 16 --tier native
```
