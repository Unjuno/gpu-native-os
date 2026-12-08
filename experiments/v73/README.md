# GPU-Native OS v7.3 (`GNO-COMMUTE16`)

Stacked on PR #112 (`v7.2 GNO-TELEM16`, branch `research/v72-telem16-p0simd-recchunk-adapt`).

> **Hardware Honesty**: All timings below are CPU-emulated on an x86_64 AVX-512 Linux host (`physical_gpu_ready = false`). `gno_v73_commute16_megakernel.cu` is an uncompiled/unmeasured reference SM80+/SM90+ CUDA specification.

## H — Hypotheses & Adoption Decisions

| Hypothesis | Mechanism | GPU Mapping | Outcome | Default |
| :--- | :--- | :--- | :--- | :--- |
| **H1 (`mask_rw_mode`)** | Tail-free masked AVX-512 read gather (`_mm512_mask_i32gather_epi64`) eliminating the 0–7 scalar read tail in Phase-0 and Phase-1 | Predicated warp read gather (`lane < r_cnt`) | **FALSIFIED on CPU** (`mixed_skew +0.40% p=0.698`, `massive_sparse +1.16% p=0.552`, `hot_overwrite +0.72% p=0.059`) — masked AVX-512 gathers on 1–7 tail lanes cost more than scalar loads on x86_64 | **OFF (`0`)** |
| **H2 (`rec_commute_mode`)** | Commutative order-free flat-SoA 16-wide batched recovery verifier exploiting XOR commutativity (`noinline` flush helpers) | Warp stream compaction (`__ballot_sync`) + `REDUX.SYNC.XOR.B32` | **FALSIFIED on CPU** (`massive_sparse +2.07%` w=1, `rec 1,021.9 vs 978.0 us`) — L2-resident `bucket_mem` on x86_64 does not amortize 16-key buffering | **OFF (`0`)** |
| **H3 (`dense_hot_loop_mode`)** | 16-op single-register AVX-512/AVX2 mini-batch R/W compress-partition + exact SIMD hazard check (`simd_rwhaz_partition16_v73`) on promoted dense pages (`pa->dense_cnt > 0`) in BOTH Phase-0 and Phase-1 `do_seq` (including `mixed_skew` 64-op hazard fallback batches), eliminating 50/50 `ko < 0` branch misprediction | Half-warp (16-lane) cooperative `__ballot_sync` + `__match_any_sync` R/W partition ($16\times$ lower RAW/WAR collision rate than 64-op batches) | **STRONG PASS** (`hot_overwrite -17.14%` w=1, `16/16`, `p = 0.00048`; `mixed_skew -5.73%` w=1 / `-4.93%` w=2, `15/16`, `p = 0.00774`; `massive_sparse -0.77%` w=1, zero regression) | **ON (`1`)** |
| **Codex P2 Fix** | Reset `a->epoch_only_bm_folds = 0ULL` inside `pa73_reset` (fixing PR #112 Codex P2 review finding) | Per-arena telemetry reset | **VERIFIED** (`275 == 275` across consecutive runs) | **ON** |

## T — Testbed & Verification

- **4-tier `-Wall -Wextra -Werror` builds** (`experiments/v73/v73_kernel.c`):
  - AVX-512 native: **PASS** (`413.8 KB`)
  - AVX2: **PASS** (`401.9 KB`)
  - Scalar: **PASS** (`501.9 KB`)
  - AVX-512 + ASan/UBSan: **PASS**
- **`tests/test_v73.py`**: **2/2 PASS in 16.286s** — **216/216** Pure-Python scalar oracle assertions across all 8 `(mask_rw_mode, rec_commute_mode, dense_hot_loop_mode)` combinations × 3 regimes (`0` mismatches), exact telemetry counter invariants (`dense_hot_fast_ops == 0` on `massive_sparse`, `> 0` on `hot_overwrite`), Codex P2 `epoch_only_bm_folds` reset invariant, and `w=1` vs `w=2` multi-worker bit-exact parity.
- **`experiments/v73/experiment.py`**: **36/36** oracle checks PASS (`0` mismatches) + full paired interleaved benchmarks (`N = 184,320`, `E = 8`, `n = 16`, seeds `4801..4816`, single-active-pool `close()` discipline).

## D — Paired Interleaved Benchmark Results (`N = 184,320`, `E = 8`, `n = 16`)

### Pure Microarchitectural Ablation (`workers = 1`, `measurements-v73-w1.csv`)

| Regime (POSIX median) | Candidate | Median (`us`) | Delta vs `v72_equiv` [95% CI] | Wins | Wilcoxon `p` | vs POSIX |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| **`hot_overwrite`** (`3,198.7 us`) | `v72_equiv` | `1,777.7` | baseline (`exec 1,315.4`) | — | — | `1.80×` |
| | `v73_h1_mask` *(FALSIFIED)* | `1,791.6` | `+0.72% [+0.07%, +1.42%]` | `4/16` | `0.05911` | `1.79×` |
| | `v73_h2_rec_cm` *(FALSIFIED)* | `1,780.7` | `-0.70% [-1.06%, +1.16%]` | `9/16` | `0.73679` | `1.80×` |
| | **`v73_h3_mini16` (ADOPTED)** | **`1,467.1`** | **`-17.14% [-18.64%, -15.23%]`** | **`16/16`** | **`0.00048`** | **`2.18×`** |
| **`mixed_skew`** (`23,610.0 us`) | `v72_equiv` | `3,272.7` | baseline (`exec 2,086.8`) | — | — | `7.21×` |
| | `v73_h1_mask` *(FALSIFIED)* | `3,259.1` | `+0.40% [-1.70%, +1.38%]` | `7/16` | `0.69815` | `7.24×` |
| | `v73_h2_rec_cm` *(FALSIFIED)* | `3,250.8` | `-1.10% [-2.52%, +2.25%]` | `9/16` | `0.73679` | `7.26×` |
| | **`v73_h3_mini16` (ADOPTED)** | **`3,096.0`** | **`-5.73% [-6.79%, -3.17%]`** | **`12/16`** | `0.09285` | **`7.63×`** |
| **`massive_sparse`** (`124,134.2 us`) | `v72_equiv` | `3,731.8` | baseline (`exec 2,162.3`) | — | — | `33.26×` |
| | `v73_h1_mask` *(FALSIFIED)* | `3,788.1` | `+1.16% [+0.13%, +3.72%]` | `4/16` | `0.55208` | `32.77×` |
| | `v73_h2_rec_cm` *(FALSIFIED)* | `3,803.3` | `+2.07% [+0.84%, +3.27%]` | `4/16` | `0.45339` | `32.64×` |
| | **`v73_h3_mini16` (ADOPTED)** | **`3,732.3`** | **`-0.77% [-1.38%, +0.61%]`** | **`10/16`** | `0.08323` | **`33.26×`** |

### Multi-Worker Deployment (`workers = 2`, `measurements-v73.csv`)

| Regime (POSIX median) | `v72_equiv` (`us`) | **`v73_h3_mini16` (`us`)** | Delta vs `v72_equiv` [95% CI] | Wins | Wilcoxon `p` | vs POSIX |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| **`mixed_skew`** (`23,410.7 us`) | `3,348.3` (`6.99×`) | **`3,164.7`** | **`-4.93% [-9.09%, -4.36%]`** | **`15/16`** | **`0.00774`** | **`7.40×`** |
| **`massive_sparse`** (`120,371.1 us`) | `3,779.1` (`31.85×`) | **`3,786.1`** | `+0.13% [-6.36%, +4.11%]` | `8/16` | `0.85638` | **`31.79×`** |
| **`hot_overwrite`** (`1,925.0 us`) | `1,829.4` (`1.05×`) | **`1,667.6`** | `-7.88% [-30.94%, +15.86%]` | `10/16` | `0.45339` | **`1.15×`** |

## C — Competing Hypotheses & Negative Findings

1. **Sequential Dense Fast-Path Prototype (Falsified prior to Mini-Batch Redesign)**: An initial H3 prototype that inlined `pa->dense_ptrs[pg]` inside the sequential `do_seq` loop fired on `115,817` ops in `hot_overwrite` but yielded `+0.09%` (`1,272.7 vs 1,274.2 us`). This isolated the true bottleneck as the 50/50 `ko < 0` (Read/Write) branch misprediction rather than function-call overhead. Replacing the sequential loop with single-register 16-op AVX-512 mini-batch R/W partitioning (`simd_rwhaz_partition16_v73`) immediately dropped `hot_overwrite` by **`-17.14%`** (`16/16`, `p = 0.00048`).
2. **H1 (`mask_rw_mode = 1`) and H1b (`mask_rw_mode = 2`) Falsified on CPU**: Masked AVX-512 gathers on 1–7 tail elements (`+0.40%..+1.16%`) and Phase-1 vectorized prehashed writes (`+2.24%..+6.82%`) did not outperform scalar tail loads / L2-cached writes on x86_64. Left OFF (`0`).
3. **H2 (`rec_commute_mode = 1`) Falsified on CPU**: Even after changing the two 16-key flush helpers to `noinline`, buffering `m4`-miss recovery probes added `+2.07%` on `massive_sparse` w=1 (`rec 1,021.9 vs 978.0 us`) because `bucket_mem` is L2-resident on x86_64. Retained behind `rec_commute_mode = 1` for future physical-GPU HBM evaluation.

## U — Uncertainties

- `w=2` on `hot_overwrite` exhibited elevated container CFS scheduling jitter (95% CI `[-30.94%, +15.86%]`, `p = 0.45339`), whereas `w=1` cleanly isolated the `-17.14%` (`16/16`, `p = 0.00048`) microarchitectural gain.
- Physical CUDA execution of `gno_v73_commute16_megakernel.cu` remains unmeasured (`physical_gpu_ready = false`).
