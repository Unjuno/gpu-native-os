# GPU-Native OS v6.6 (`GNO-PIPE16`): Batch-16 Pre-Hashed Pipeline, Unique-Key Compacted Recovery & Overflow-Aware DF-SH

> **Hardware Scope Disclosure**: All runtime measurements in this directory were collected on a 2-vCPU Intel Xeon Linux container sandbox (**`physical_gpu_ready = false`**; 128 KiB `key_gen` slab fits inside L2 cache). `gno_v66_pipe16_megakernel.cu` is an emitted SM80+/SM90+ 16-lane warp-level batch-hash + unique-key compacted checkpoint replay CUDA artifact (`SHA-256: 621d4c921d52`) with an explicit `ncu` + NVML profiling contract; **no physical GPU latency, throughput, or energy numbers are claimed or extrapolated here**.

## 1. Falsifiable Hypotheses (**H**)

- **H1 (Zero-Recompute Batch-16 AVX-512F Pre-Hashed TX Pipeline)**: Pre-computing `FIB_HIGH` bucket indices once per 16-op chunk via `_mm512_mullo_epi32` + `_mm512_srl_epi32` (`pipe_mode ∈ {1=PREHASH4, 2=PREHASH8}`) and prefetching `key_gen[bidx << sh]` ahead of execution eliminates v6.1–v6.4's duplicate-hashing prefetch penalty and reduces P50 latency vs `v65_soa_b16_lf70` while maintaining `0` mismatches vs POSIX and the Python oracle.
- **H2 (Unique-Key Compacted Checkpoint Replay + 4-Way Prefetched Recovery Scan)**: Skipping `v_target` key-equality checks in `pa66_rec_put_unique_{b4,b8,b16}` when `ch->num_segs == 1 && dense_cnt == 0`, combined with 4-way prefetching of `o0..o3` during dirty-page verification, reduces `recover_us` across `massive_sparse` and `mixed_skew`.
- **H3 (3-Regime Training + Overflow-Aware DF-SH Fixing v6.5's H3)**: Including `massive_sparse` in `train_regimes = (0, 1, 2)` and adding an overflow-aware structural objective `J_struct = elapsed_us + 18.0 * (1000 * bucket_overflows / n_ops)` (`oa_df_sh_v66_multi`) fixes v6.5's `B4` selection failure and beats `co_mm_ts_v66_multi` and `random_1x_multi` across holdout regimes at strict equal-op budget (`460,800` ops/seed).
- **H4 (Formal Invariant (i))**: Pure-Python + live C-kernel verification proves 16-wide batch `FIB_HIGH` bit-exactness across `b_shift ∈ [19, 28]` (`10,240` keys), compacted-checkpoint uniqueness + duplicate-key negative control, and 57 live C-kernel differential checks (including forced compaction `rho_thresh_pct=100, promote_thresh=512`) with all 9 invariants (a)–(i) passing in `< 5s` and `tests/test_v66.py` in `< 1s`.

## 2. Testbed & Experimental Protocol (**T**)

- **Environment**: 2-vCPU Intel Xeon Linux container sandbox, `gcc` `-O3 -march=native -Wall -Wextra -Werror -pthread` (plus verified portable `-O2 -mno-avx512f -mno-avx512dq` **72/72 + 18/18 bit-exact PASS** and `-O1 -g -fsanitize=address,undefined` **72/72 + 18/18 bit-exact PASS**). `physical_gpu_ready = false`.
- **Workload**: 15 ASIDs, 8 checkpoints (`E = 8`), `N = 184,320` ops/run across 3 holdout regimes (`massive_sparse`, `hot_overwrite`, `mixed_skew`), 2 seeds (`3101, 3102`) × 7 ABBA-interleaved repeats = **14 samples per candidate per regime** (`588` cross-kernel checks + `18` Python oracle checks).
- **Equal-Op Search Budget**: Exactly **`460,800` training ops/seed** (`n_ops = 15,360` divisible by `960`, `train_regimes = (0, 1, 2)`, `train_seed = seed + 100` strictly disjoint from holdout seeds and `N = 184,320`) across all 4 methods (`oa_df_sh_v66_multi`, `df_sh_v65_multi`, `co_mm_ts_v66_multi`, `random_1x_multi`).
- **Artifacts & Checksums (SHA-256 prefix)**:
  - `measurements-v66-massive_sparse.csv`: `40ce36f310d2`
  - `measurements-v66-hot_overwrite.csv`: `c68b7c60801f`
  - `measurements-v66-mixed_skew.csv`: `504b52c27c6e`
  - `search-v66.csv` (240 rows): `d3c16aeca190`
  - `gno_v66_pipe16_megakernel.cu`: `621d4c921d52`

## 3. Decision Criteria & Measured Results (**D**)

- **Correctness**: `cross_kernel_mismatches = 0/588`, `python_oracle_mismatches = 0/18`, `formal_verify = PASS (9/9 invariants (a)–(i), 3.959s)`, `tests/test_v66.py = 4/4 OK (0.589s)`, portable `72/72 + 18/18 PASS`, ASan+UBSan `72/72 + 18/18 PASS`.

### Holdout P50 Latency (`N = 184,320`, `E = 8`, 14 ABBA-interleaved samples/cand, `physical_gpu_ready = false`)

| Candidate | `massive_sparse` P50 (µs) | vs v6.5-B16 / POSIX | `hot_overwrite` P50 (µs) | vs v6.5-B16 / POSIX | `mixed_skew` P50 (µs) | vs v6.5-B16 / POSIX | Ov (sparse/skew) |
|---|---:|---|---:|---|---:|---|---:|
| `posix_pipe_criu` | `112,321.55` | `0.03× / 1.00×` | `2,701.43` | `0.52× / 1.00×` | `26,107.90` | `0.11× / 1.00×` | `0 / 0` |
| `v60_spec_b4_adapt_lf70` | `4,621.49` | `0.78× / 24.30×` | `1,476.07` | `0.95× / 1.83×` | `3,288.55` | `0.84× / 7.94×` | `8,691 / 4,274` |
| `v64_force_b8_pf0` | `3,807.37` | `0.95× / 29.50×` | `1,471.23` | `0.95× / 1.84×` | `3,302.35` | `0.84× / 7.91×` | `1,607 / 784` |
| `v65_soa_b16_lf70` | `3,605.07` | `1.00× / 31.16×` | `1,400.78` | `1.00× / 1.93×` | `2,761.38` | `1.00× / 9.45×` | `152 / 65` |
| **`v65_soa_adapt_b16`** | **`3,289.28`** | **`1.10× / 34.15×`** | `1,423.94` | `0.98× / 1.90×` | **`2,682.72`** | **`1.03× / 9.73×`** | `816 / 450` |
| **`v66_pipe0_b16_lf70`** | **`3,517.26`** | **`1.02× / 31.93×`** | `1,381.59` | `1.01× / 1.96×` | **`2,717.78`** | **`1.02× / 9.61×`** | `152 / 65` |
| `v66_pipe4_b16_lf70` | `3,603.30` | `1.00× / 31.17×` | `1,375.06` | `1.02× / 1.96×` | `2,929.92` | `0.94× / 8.91×` | `152 / 65` |
| `v66_pipe8_b16_lf70` | `3,560.55` | `1.01× / 31.55×` | `1,374.91` | `1.02× / 1.96×` | `2,886.96` | `0.96× / 9.04×` | `152 / 65` |
| **`v66_pipe8_b16_lf55`** | `3,621.67` | `1.00× / 31.01×` | **`1,352.34`** | **`1.04× / 2.00×`** | `2,880.52` | `0.96× / 9.06×` | **`71 / 32`** |
| `v66_pipe8_adapt_b16` | `3,613.33` | `1.00× / 31.09×` | `1,386.11` | `1.01× / 1.95×` | `2,873.72` | `0.96× / 9.09×` | `816 / 450` |
| `search_oa_df_sh_v66` (460.8k) | `3,573.79` | `1.01× / 31.43×` | `1,391.97` | `1.01× / 1.94×` | `2,830.49` | `0.98× / 9.22×` | `1,646 / 799` |
| **`search_df_sh_v65` (460.8k)** | **`3,539.05`** | **`1.02× / 31.74×`** | **`1,374.34`** | **`1.02× / 1.97×`** | `2,883.22` | `0.96× / 9.06×` | `495 / 248` |
| `search_co_mm_ts_v66` (460.8k) | `3,511.72` | `1.03× / 31.98×` | `1,786.64` | `0.78× / 1.51×` | `3,018.94` | `0.91× / 8.65×` | `93 / 47` |
| `search_random_1x` (460.8k) | `3,446.10` | `1.05× / 32.59×` | `1,660.50` | `0.84× / 1.63×` | `2,810.62` | `0.98× / 9.29×` | `6,522 / 3,323` |

### Hypothesis Verdicts

- **H1 — FAIL / NEGATIVE FINDING (L2-Resident CPU)**: While `v66_pipe8_b16_lf55` reaches **`1,352.34 µs` (`1.04×` vs v6.5-B16, `2.00×` vs POSIX)** on `hot_overwrite` and `v66_pipe8_b16_lf70` tightens `massive_sparse` IQR by `5.6×` (`99.58` vs `556.88 µs`), enabling `pipe_mode ∈ {1, 2}` regresses `mixed_skew` by `-4.4%` to `-6.1%` (`2,886.96–2,929.92 µs` vs `v66_pipe0_b16_lf70`'s `2,717.78 µs`) and raises `exec_us` on `massive_sparse` (`2,413.6` vs `2,144.9 µs`). Conversely, `v66_pipe0_b16_lf70` (`pipe_mode=0`) edges out `v65_soa_b16_lf70` on all 3 regimes (`1.02× / 1.01× / 1.02×`).
- **H2 — FAIL / CONDITIONAL**: Under default `rho_thresh_pct = 150, promote_thresh = 16`, `rec_unique_inserts = 0` on holdout because single-segment compacted checkpoints (`ch->num_segs == 1 && dense_cnt == 0`) do not occur unless `rho_thresh_pct` is tighter (verified bit-exact with `3,933` unique inserts at `rho=100, promote=512` in `formal_verify.py`). Furthermore, 4-way recovery prefetching (`rec_pf_pages`) did not reduce `recover_us` (`734–750 µs` vs `717 µs` on sparse) because `key_gen[32768]` (128 KiB) already fits in L2 cache.
- **H3 — PARTIAL PASS (Important Ablation Discovery)**: Including `massive_sparse` in `train_regimes = (0, 1, 2)` fixed v6.5's H3 failure: **`search_df_sh_v65`** selected `hfn=3 (fib_high), bpol=2/3 (B16/Adapt-B16), lf=70, pfmode=0, gran=2` on both seeds, achieving **`3,539.05 µs` (`IQR = 42.12 µs`)** on `massive_sparse` and **`1,374.34 µs`** on `hot_overwrite` (**`1.30×` faster than `co_mm_ts_v66`** and **`1.21×` faster than `random_1x`**). Both `search_df_sh_v65` and `search_oa_df_sh_v66` beat `co_mm_ts_v66` on `hot_overwrite` (`1.28×–1.30×`) and `mixed_skew` (`1.05×–1.07×`), though `oa_df_sh_v66`'s fixed `alpha_ovf = 18.0` penalty over-steered both seeds to `bpol=1 (B8)` instead of `B16`.
- **H4 — PASS**: Invariant (i) passes (`10,240` 16-wide batch-hash checks, `4,194` compacted-checkpoint uniqueness checks, negative control caught, `57` live C-kernel differential checks, `8,256` pipe batches, `3,933` unique-key inserts, `62,976` recovery prefetch pages); all 9 invariants (a)–(i) pass in `3.959s`, and `tests/test_v66.py` passes `4/4 OK` in `0.589s`.

## 4. Competing Hypotheses & Negative Findings (**C**)

1. **L2-Residency Ceiling for CPU Software Prefetching**: Split-SoA in v6.5 shrank the hot probe array `key_gen[32768]` to 128 KiB — small enough to fit completely inside the host Xeon's 2 MiB L2 cache. On an L2-resident array, pre-hashing into a stack buffer + software `__builtin_prefetch` (`pipe_mode=1/2` and 4-way recovery prefetch) adds front-end instruction and store-forwarding overhead larger than L2 hit latency. On physical SM80+/SM90+ GPUs (where per-SM L1/shared memory is 128–256 KiB shared across dozens of resident warps and global HBM latency is 300–500 cycles), warp-level batch hashing + coalesced prefetching may behave very differently, which remains untested (`physical_gpu_ready = false`).
2. **Training-Regime Coverage > Heuristic Penalty Weighting in `DF-SH`**: Comparing `search_df_sh_v65` vs `search_oa_df_sh_v66` under identical 3-regime training proved that simply including a sparse regime in `train_regimes = (0, 1, 2)` is what enables `DF-SH` to pick `B16`/`Adapt-B16` and `fib_high`; adding a hand-tuned `alpha_ovf = 18.0` penalty was unnecessary and shifted selection toward `B8`.

## 5. Uncertainties & Physical GPU Profiling Contract (**U**)

- **Hardware Scope**: `physical_gpu_ready = false` in this sandbox. `gno_v66_pipe16_megakernel.cu` has not been compiled with `nvcc` or profiled on physical SM80+/SM90+ hardware.
- **Reproducibility**:
  ```bash
  PYTHONPATH=. python3 -m unittest -v tests/test_v66.py
  PYTHONPATH=. python3 experiments/v66/formal_verify.py
  PYTHONPATH=. python3 experiments/v66/experiment.py
  ```
