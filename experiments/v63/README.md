# GPU-Native OS v6.3 (`GNO-KV16-S5`)

## Overview

`GNO-KV16-S5` extends v6.2 (`GNO-KV16-S4`, PR #41) with three targeted mechanisms aimed at closing the regime trade-off observed in v6.2 (`batch_read_mix=1` improved sparse/mixed regimes but regressed on L1-hot `hot_overwrite`) and accelerating recovery hashing:

1. **Adaptive Density-Gated `batch_read_mix=2`**: Dynamically enables deferred 8-wide AVX-512DQ read-key `mix64` per 64-op batch only when `pa->dense_cnt == 0u` (and `parent_pa->dense_cnt == 0u` in Phase 1), automatically reverting to inline scalar `mix64` once hot pages promote to `dense_pool`.
2. **Clean-Block 8-Wide ZMM 2-Page Recovery (`rec_wide8=1`)**: Processes 2 clean pages (8 samples) per `_mm512_mullo_epi64` ZMM instruction (`rec_2pages_8sample_avx512`) on `any_bm == 0ULL` blocks while keeping 4-sample AVX-512VL on mixed pages (avoiding stack-buffer overhead on sparse-dirty blocks).
3. **`dense_cnt`-Gated Write Fast-Path (`pa63_exec_put_impl`)**: Guards `emeta[pg].dense_idx_p1` inspection behind `if (__builtin_expect(a->dense_cnt != 0u, 0))` so sparse workloads skip `emeta` loads prior to SIMD key-bucket probing.
4. **Worst-Regime Finalist-Denoised Minimax Bandit (`mm_nig_ts_struct_v3`)**: Expands the compact structural feature map to $d = 18$ (encoding `batch_read_mix={0,1,2}` and `rec_wide8={0,1}`) and spends 2 of the $B = 18$ runs re-evaluating top-2 finalists on their *binding worst-case minimax regime* (rather than fixed `regime=0` as in v6.2).
5. **SM80+/SM90+ CUDA C++17 Megakernel (`gno_v63_adaptive_megakernel.cu`)**: Offline device implementation of adaptive `batch_read_mix`, warp-coalesced `rec_2pages_8sample_clean` / `rec_wide8_mixed_batch_reduce`, `dense_cnt`-gated fast-path, 0-bank-conflict `dense_ptrs[1024]` SMEM table, 2-stage `cp.async` IPC `m+2` lookahead, and a 5-item `ncu` profiling contract (`kPhysicalGpuReady = false`).

---

## Experimental Protocol (`H / T / D / C / U`)

- **H (Falsifiable Hypotheses)**:
  - **H1**: Adaptive density-gated `batch_read_mix=2` (`v63_dp1_bm2_rw1`) preserves sparse/mixed gains over `batch_read_mix=0` while reducing the `batch_read_mix=1` penalty on `hot_overwrite`.
  - **H2**: Clean-block 8-wide ZMM 2-page recovery (`rec_wide8=1`) reduces recovery latency without regressing sparse-dirty blocks, preserving 100% 64-bit XOR bit-exactness.
  - **H3**: `mm_nig_ts_struct_v3` (worst-regime finalist denoising, $d = 18, \lambda_{\text{ovf}} = 0.08$) achieves lower P99 latency and/or lower bucket overflows than `mm_nig_ts_struct_v2`, `mm_nig_ts_compact`, `mm_evo_elite_multi`, and `random_1x_multi` at equal budget $B = 18$.
- **T (Test Method & Environment)**:
  - CPU: Intel(R) Xeon(R) 6985P-C (`x86_64`, 2 online cores, AVX-512F/DQ/BW/VL + AVX2, unfixed clock).
  - Compiler & Runtime: `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`.
  - **Physical GPU status**: `physical_gpu_ready = false` (`nvcc` / physical GPU unavailable; all timings are CPU-emulated, and no physical GPU timings are claimed).
  - Search: 5 searchers × 2 seeds (`3001`, `3002`) × $B = 18$ runs on mini training regimes `{0, 2}` (`mini_n = 24,000`, `search-v63.csv`, 180 rows).
  - Holdout: 11 candidates × 3 unseen regimes (`massive_sparse_ipc_8ckpt` OOD, `hot_overwrite_ipc_8ckpt`, `mixed_skew_ipc_8ckpt`) × 14 interleaved samples (`N = 184,320`, `E = 8`, `seed = 4001`, `measurements-v63.csv`, 462 rows).
- **D (Decision Criteria)**:
  - **PASS**: `0 / 462` cross-kernel mismatches, `0 / 6` pure-Python oracle mismatches, `0` `ckpt_alloc_calls` violations, ASan+UBSan clean, 3/3 unit tests pass, and at least one v6.3 configuration strictly improves within-pool P50 on unseen holdouts.
  - **FAIL**: Any bit-exactness or sanitizer failure, or uniform regression across all regimes.
  - **UNCERTAIN**: Within-pool deltas smaller than container clock jitter.
- **C (Counter-Hypotheses & Confounds)**:
  - **Cross-pool worker-spin handoff confound**: `GnoV61NativeKernel`, `GnoV62NativeKernel`, and `GnoV63NativeKernel` each maintain an independent 2-worker persistent pthread pool with a 4,000-iteration idle spin. When interleaved in one process (`v61` → `v62` → 8 consecutive `v63` candidates), `v61` and `v62` incur cross-pool handoff contention on every sample while `v63` stays warm across its 8 candidates. Therefore, **cross-version ratios (`v63` vs `v62`) in `measurements-v63.csv` overstate the true kernel speedup**; architectural conclusions below are grounded primarily in **within-pool `v63` ablations** (`v63_dp1_bm0_rw0` vs `v63_dp1_bm2_rw1` vs `v63_dp1_bm1_rw1`).
- **U (Measurement Uncertainty)**:
  - Shared cloud VM with unfixed turbo frequency and 2 online cores; interleaved sampling (14 runs/candidate) and medians/P95/P99 are reported alongside raw CSV artifacts.

---

## Verification & Artifacts

- **ASan + UBSan**: `gcc -O2 -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined -c experiments/v63/v63_kernel.c` — **PASS (exit 0)**.
- **Unit tests**: `PYTHONPATH=. python3 -m unittest tests/test_v63.py -v` — **3/3 PASS (`4.997s`)**.
- **Equivalence**: **`0 / 462`** cross-kernel mismatches, **`0 / 6`** pure-Python oracle mismatches, **`0`** `ckpt_alloc_calls` violations.
- **CUDA static check**: `g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -Wno-unknown-pragmas` with CUDA stub — **PASS** (`nvcc` absent; `kPhysicalGpuReady = false`).
- **Artifacts**:
  - `measurements-v63.csv`: 462 rows, SHA-256 `1d8399796f1d`
  - `search-v63.csv`: 180 rows, SHA-256 `c42de7215216`
  - `gno_v63_adaptive_megakernel.cu`: 31,602 bytes, SHA-256 `fe9019b1dc65`

---

## Holdout Results ($N = 184{,}320$, $E = 8$, 14 Interleaved Samples)

### 1. `massive_sparse_ipc_8ckpt` (OOD)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | `exec` (µs) | `ipc` (µs) | `rec` (µs) | `ovf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 122,689.55 | 123,109.6 | 124,473.9 | 56,652.2 | 1,513.0 | 901.0 | 0 |
| `v63_dp1_bm0_rw0` (within-pool baseline) | 5,894.32 | 7,229.7 | 7,248.3 | 4,463.2 | 469.5 | 612.7 | 176 |
| `v63_dp1_bm2_rw1` (adaptive bm=2 + rw8) | 4,974.64 | 5,876.0 | 6,803.6 | 3,787.3 | 334.5 | 563.9 | 176 |
| **`v63_dp1_bm1_rw1`** (always bm=1 + rw8) | **4,686.53** | 5,708.6 | **5,722.2** | 3,703.5 | **313.9** | **548.7** | 176 |
| `search_mm_nig_ts_struct_v3` | 4,935.64 | 5,836.4 | 5,964.5 | 3,744.0 | 338.7 | 566.8 | **95** |
| `search_mm_nig_ts_struct_v2` | 4,902.55 | 5,989.4 | 6,053.5 | 3,769.2 | 366.5 | 607.5 | 164 |
| `search_mm_nig_ts_compact` | 4,818.54 | 5,494.4 | 5,903.4 | 3,601.2 | 337.5 | 628.4 | **95** |
| `search_mm_evo_elite` | 5,326.88 | 5,763.0 | 5,883.4 | 3,694.1 | 381.8 | 666.3 | 1,805 |
| `search_random_1x_multi` | 4,829.89 | 5,663.1 | 5,816.0 | 3,696.0 | 347.7 | 632.9 | 1,619 |

### 2. `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | `exec` (µs) | `ipc` (µs) | `rec` (µs) | `ovf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 3,503.18 | 3,921.5 | 3,955.8 | 1,849.4 | 1,045.5 | 270.2 | 0 |
| **`v63_dp1_bm0_rw0`** (within-pool baseline) | **3,038.43** | **3,464.4** | **3,607.5** | 2,436.0 | 91.6 | 190.9 | 0 |
| `v63_dp1_bm2_rw1` | 3,346.14 | 3,815.3 | 4,122.8 | 2,729.2 | 93.7 | 186.1 | 0 |
| `v63_dp1_bm1_rw1` | 3,395.98 | 4,188.3 | 4,369.0 | 2,823.0 | 94.0 | **183.3** | 0 |
| `search_mm_nig_ts_struct_v3` | 3,283.44 | 3,748.1 | **3,761.6** | 2,918.0 | 99.0 | 187.1 | **0** |
| `search_mm_nig_ts_struct_v2` | 3,220.66 | 3,775.2 | 3,786.9 | 2,737.4 | 98.3 | 216.1 | **0** |
| `search_mm_nig_ts_compact` | 3,266.22 | 3,603.6 | 4,613.0 | 2,914.5 | 92.1 | 216.6 | **0** |
| `search_mm_evo_elite` | 3,236.75 | 4,132.9 | 4,674.3 | 2,431.4 | 100.9 | 198.0 | 1,030 |
| `search_random_1x_multi` | 3,446.57 | 3,924.6 | 4,788.0 | 3,077.3 | 91.1 | 201.6 | 15 |

### 3. `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | `exec` (µs) | `ipc` (µs) | `rec` (µs) | `ovf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 28,355.77 | 30,224.8 | 30,254.8 | 13,449.7 | 1,299.7 | 431.8 | 0 |
| `v63_dp1_bm0_rw0` (within-pool baseline) | 4,772.27 | 5,691.5 | 6,010.1 | 3,590.5 | 326.6 | 502.6 | 87 |
| **`v63_dp1_bm2_rw1`** (adaptive bm=2 + rw8) | **4,563.42** | 4,962.6 | 5,701.8 | 3,677.2 | 270.7 | 484.5 | 87 |
| `v63_dp1_bm1_rw1` | 4,712.01 | 4,930.0 | **5,408.8** | 3,697.8 | **265.9** | 479.1 | 87 |
| `search_mm_nig_ts_struct_v3` | 4,745.93 | 5,509.8 | 5,784.1 | 3,752.0 | 274.5 | **382.5** | 64 |
| `search_mm_nig_ts_struct_v2` | 4,891.03 | 5,780.1 | 6,556.5 | 3,891.9 | 306.0 | 434.2 | 142 |
| `search_mm_nig_ts_compact` | 4,694.83 | 5,383.4 | 5,822.6 | 3,629.6 | 286.1 | 522.3 | **60** |
| `search_mm_evo_elite` | 4,854.39 | 4,930.8 | 5,003.9 | 3,019.9 | 316.1 | 433.4 | 2,359 |
| `search_random_1x_multi` | 4,616.79 | 4,899.1 | 5,927.7 | 3,317.0 | 288.0 | 395.0 | 942 |

*(Unmodified `v61_pf8_avx1` and `v62_dp1_bm1` rows are preserved in `measurements-v63.csv` but omitted from the speedup claim above due to the cross-pool 4,000-spin handoff confound documented in Section C.)*

---

## Recorded Negative Results & Lessons Learned

1. **Rejected Prototype 1 — 3-Way Hoisted `exec` Loop Duplication**: Splitting the 64-op `exec` loop into 3 specialized branches (`pf_dist > 0` / `!batch_mix` / `batch_mix`) across 6 `noinline` instantiations bloated instruction footprint by ~3× and regressed `massive_sparse` by **`+45 µs`** (`3,101 → 3,146 µs` in isolated A/B testing). Reverted to a single compact loop.
2. **Rejected Prototype 2 — Mixed-Page `z_buf[8]/v_buf[8]` Recovery Buffering**: Accumulating 8 `(key, val)` pairs across mixed sparse-dirty pages added **`+26 µs`** on `massive_sparse` recovery (`540 → 566 µs`). Restricted `rec_wide8` strictly to clean 64-page blocks (`any_bm == 0ULL`), which preserved the clean-block ZMM speedup (`rec` down to `183–187 µs` on `hot_overwrite` and `382.5 µs` on `mixed_skew`) without sparse-block penalty.
3. **Remaining `hot_overwrite` Gap on `bm=2`**: Adaptive `batch_read_mix=2` won #1 overall on `mixed_skew` (`4,563.42 µs`) and cut `massive_sparse` by `1.18×` over `bm=0`, while beating `bm=1` by `-50 µs` on `hot_overwrite`, yet `bm=0` remained fastest on pure `hot_overwrite` (`3,038.43 µs`) because early batches run before `dense_cnt > 0`.
4. **v6.4 Direction**: (a) Eliminate cross-pool spin-handoff bias via a shared/shut-down-between-version harness or adaptive `spin=0` handoff; (b) gate `batch_read_mix=2` on `bucket_mask >= 63` (matching `pf_dist`'s L2-miss heuristic) so small L1-resident `hot_overwrite` arenas disable `batch_read_mix` from batch 0.
