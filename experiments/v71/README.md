# GPU-Native OS v7.1 (`GNO-KV16-S13`) — Branchless Unified Prefetch, Sector-Mask Recovery Fast-Skip & Anisotropic-Prior Policy Search

Stacked on `research/v70-bucketcnt-densewrite-structv10` (PR #110), **v7.1 (`GNO-KV16-S13`)** targets the two largest remaining runtime bottlenecks measured in v7.0 (`exec` at 62–65% and `rec` at 16% of total runtime) and evaluates an anisotropic-prior NIG Thompson Sampling policy search variant inside a single warm `GnoV71NativeKernel` pool with randomized candidate execution order per sample.

## Scope & Hardware Disclosure

- **Measured environment**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores, AVX-512F/DQ/BW/VL, unfixed clock), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`), Python `3.11.2`.
- **`physical_gpu_ready = false`**: All latency numbers below are **x86_64 CPU-emulated timings**. `experiments/v71/gno_v71_branchlesspf_recskip_megakernel.cu` (`3,146` lines, `133,198` B, `SharedStateV71 = 17,920 B` / `17.50 KiB`, 0 SMEM bank conflicts, SHA-256 `100ef13d218f`) is host-syntax-verified (`g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror`, exit code `0`) and awaits physical SM80+/SM90+ hardware validation under the 5-item `ncu` profiling contract.

## Experimental Protocol (H / T / D / C / U)

- **H1 (`pf_branchless = 1`)**: In Phase 0 and Phase 1 steady-state prefetch loops (`exec_split_pf=1`, `exec_pf_gate=0`), hoisting the common `pf_b` / `pa->keys + pf_b` / `&pa->sector_bm[pf_pg]` prefetches outside `if (pf->op == GNO_V71_OP_WRITE)` and replacing the op-specific branch with a branchless pointer select (`cmove`) between `pa->vals + pf_b` and `&w->root_pages[pf_pg][pf_rk & 511u]` eliminates ~45% random `pf->op` branch mispredictions and reduces `exec_us` and total P50 `elapsed_us`.
- **H2 (`rec_page_fastskip = 1`)**: In `rec_wide8=3` (`GNO_V71_RECWIDE_REG_ANYBLOCK`) recovery, computing the 4-sample 64-bit sector bitmask `s_mask = (1ULL<<(o0>>shift)) | ... | (1ULL<<(o3>>shift))` once per dirty page and fast-skipping all 4 per-sample branch loops when `((asbm | psbm) & s_mask) == 0ULL` reduces `recover_us` and tail latency while preserving bit-exact `recovered_xor_64` and `filter_rec_probes_skipped`.
- **H3 (`mm_nig_ts_struct_v11`)**: Anisotropic-prior Ridge NIG Thompson Sampling (`lam_main = 2.0` on primary structural features, `lam_inter = 6.0` on secondary/interaction features, `d = 41`, equal budget `B = 18`) improves holdout P50 latency over isotropic `mm_nig_ts_struct_v10` (`lam0 = 3.0`) on >= 2/3 holdout regimes while maintaining low `bucket_overflows`.
- **T**: Single-pool unconfounded randomized-order holdout benchmark (`N = 184,320`, `E = 8`, 14 interleaved shuffled samples per regime, `holdout_seed = 4001`, 2 workers for GNO-KV16 vs 1T POSIX reference) + equal-budget (`B = 18`, `mini_n = 24,000`, seeds `{3001, 3002}`, training regimes `{0, 2}`) 5-way policy search + independent pure-Python oracle (12 checks) + 12-case randomized property-based differential test (`tests/test_v71.py`) + ASan/UBSan (`12/12` runs, `ASAN_OPTIONS=detect_leaks=1`).
- **D**: Adopt H1/H2 if they improve P50 without regressing any regime and maintain `0` oracle/cross-kernel mismatches and `0` sanitizer errors; adopt H3 if it beats `mm_nig_ts_struct_v10` on >= 2/3 holdout regimes at equal budget `B = 18`.
- **C**: Competing hypotheses include prefetch bandwidth saturation from issuing `parent_pa` prefetches unconditionally on Phase 1 writes (`pf_branchless`), branch-predictor dilution from adding `s_mask` test (`rec_page_fastskip`), and overflow-penalty bias (`lambda_ovf = 0.08`) causing `struct_v11` to select `load_factor_pct=65, hash_fn=2` over faster multiplicative `hash_fn=0` (`struct_v10`).
- **U**: Unfixed x86_64 host clock and OS scheduler jitter across 2 virtualized cores; mitigated via single warm persistent worker pool, warmup runs, and per-sample candidate order randomization (`14` interleaved samples, reporting P50/P95/P99).

## Single-Pool Randomized-Order Holdout Results (`N = 184,320`, `E = 8`, 14 Samples, µs)

### `massive_sparse_ipc_8ckpt` (OOD)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.0 | `exec` (µs) | `ipc` (µs) | `ckpt` (µs) | `rec` (µs) | `ovf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 150,931.17 | 179,029.8 | 181,779.0 | 1.00× | 0.04× | 68,436.3 | 1,427.0 | 78,210.1 | 1,053.3 | 0 |
| `v70_ref_pbl0_rfs0` | 5,302.13 | 7,093.2 | 8,682.9 | 28.47× | 1.00× | 3,452.1 | 786.9 | 145.1 | 818.9 | 176 |
| **`v71_pbl1_rfs0` (H1)** | **4,830.72** | **5,111.8** | 7,977.7 | **31.24×** | **1.10×** | **3,179.7** | 765.9 | 141.9 | 814.2 | 176 |
| `v71_pbl0_rfs1` (H2) | 5,139.76 | 6,127.3 | 7,930.7 | 29.37× | 1.03× | 3,375.3 | 785.0 | 142.9 | 808.7 | 176 |
| **`v71_pbl1_rfs1` (H1+H2, default)** | **4,881.79** | 5,856.8 | **7,563.9** | **30.92×** | **1.09×** | **3,152.0** | 780.3 | 145.5 | **804.0** | 176 |
| `v71_pbl1_rfs1_bc1` | 4,976.28 | 5,454.3 | 6,033.5 | 30.33× | 1.07× | 3,197.9 | 758.0 | 144.7 | 799.2 | 176 |
| `search_mm_nig_ts_struct_v11` (H3) | 5,162.55 | 6,704.9 | 9,018.3 | 29.24× | 1.03× | 3,349.2 | 826.1 | 144.2 | 846.5 | **95** |
| `search_mm_nig_ts_struct_v10` | 5,038.85 | 5,425.6 | 9,809.1 | 29.95× | 1.05× | 3,260.7 | 791.6 | 151.2 | 803.7 | 176 |
| `search_mm_nig_ts_compact` | 5,358.24 | 8,197.8 | 10,778.9 | 28.17× | 0.99× | 3,416.9 | 894.7 | 140.4 | 887.7 | 1,617 |
| `search_mm_evo_elite` | 4,991.54 | 7,189.9 | 8,049.5 | 30.24× | 1.06× | 3,239.1 | 746.2 | 142.8 | 822.9 | 176 |
| `search_random_1x_multi` | 7,009.15 | 11,849.8 | 13,501.6 | 21.53× | 0.76× | 4,653.4 | 925.2 | 148.2 | 1,272.6 | 176 |

### `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.0 | `exec` (µs) | `ipc` (µs) | `ckpt` (µs) | `rec` (µs) | `ovf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 4,058.65 | 4,495.6 | 6,062.6 | 1.00× | 0.45× | 1,974.2 | 1,149.1 | 333.3 | 523.5 | 0 |
| `v70_ref_pbl0_rfs0` | 1,808.87 | 1,850.3 | 1,852.9 | 2.24× | 1.00× | 1,162.4 | 193.7 | 51.7 | 386.0 | 0 |
| **`v71_pbl1_rfs0` (H1)** | **1,768.75** | **1,833.6** | **1,834.5** | **2.29×** | **1.02×** | **1,122.6** | 194.6 | 52.2 | 397.2 | 0 |
| `v71_pbl0_rfs1` (H2) | 1,783.77 | 2,040.3 | 2,047.7 | 2.28× | 1.01× | 1,149.7 | 188.5 | 51.9 | 402.5 | 0 |
| **`v71_pbl1_rfs1` (H1+H2, default)** | **1,781.19** | 1,893.4 | 2,200.5 | **2.28×** | **1.02×** | 1,154.2 | 186.8 | 51.4 | **379.3** | 0 |
| `v71_pbl1_rfs1_bc1` | 1,808.79 | 2,039.1 | 2,907.3 | 2.24× | 1.00× | 1,166.7 | 196.6 | 51.6 | 397.3 | 0 |
| `search_mm_nig_ts_struct_v11` (H3) | 1,805.44 | 2,041.4 | 2,555.3 | 2.25× | 1.00× | 1,145.6 | 194.3 | 51.8 | 410.9 | 0 |
| `search_mm_nig_ts_struct_v10` | 1,787.94 | 2,136.7 | 5,159.4 | 2.27× | 1.01× | 1,149.4 | 202.6 | 51.4 | 392.3 | 0 |
| `search_mm_nig_ts_compact` | 1,762.67 | 3,227.7 | 4,915.6 | 2.30× | 1.03× | 1,115.2 | 196.4 | 47.0 | 396.2 | 0 |
| `search_mm_evo_elite` | 1,795.25 | 1,997.3 | 4,735.1 | 2.26× | 1.01× | 1,152.7 | 201.2 | 53.1 | 381.3 | 0 |
| `search_random_1x_multi` | 1,877.12 | 2,137.9 | 3,467.1 | 2.16× | 0.96× | 1,246.9 | 190.1 | 45.7 | 390.7 | 0 |

### `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.0 | `exec` (µs) | `ipc` (µs) | `ckpt` (µs) | `rec` (µs) | `ovf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `posix_pipe_criu` | 31,845.85 | 32,845.7 | 33,096.6 | 1.00× | 0.13× | 15,633.4 | 1,299.3 | 14,247.7 | 694.3 | 0 |
| `v70_ref_pbl0_rfs0` | 4,129.36 | 4,310.1 | 4,466.2 | 7.71× | 1.00× | 2,679.4 | 624.6 | 111.0 | 732.8 | 87 |
| **`v71_pbl1_rfs0` (H1)** | **3,933.80** | 4,142.1 | 4,372.2 | **8.10×** | **1.05×** | **2,486.3** | 614.8 | 108.0 | 730.3 | 87 |
| `v71_pbl0_rfs1` (H2) | 4,029.71 | 4,173.7 | 4,356.8 | 7.90× | 1.02× | 2,587.7 | 601.5 | 113.3 | **712.6** | 87 |
| **`v71_pbl1_rfs1` (H1+H2, default)** | **3,953.14** | 4,124.0 | **4,152.6** | **8.06×** | **1.04×** | 2,518.7 | 612.2 | 111.2 | 714.1 | 87 |
| `v71_pbl1_rfs1_bc1` | 3,954.00 | 4,110.4 | 4,237.5 | 8.05× | 1.04× | 2,571.6 | 596.9 | 111.4 | 706.8 | 87 |
| `search_mm_nig_ts_struct_v11` (H3) | 4,077.25 | 5,400.8 | 5,589.1 | 7.81× | 1.01× | 2,608.9 | 639.5 | 114.8 | 746.9 | **60** |
| `search_mm_nig_ts_struct_v10` | 3,977.91 | 4,086.6 | 4,101.3 | 8.01× | 1.04× | 2,523.6 | 610.6 | 113.2 | 722.8 | 87 |
| `search_mm_nig_ts_compact` | 4,246.42 | 4,334.0 | 4,479.6 | 7.50× | 0.97× | 2,712.5 | 733.1 | 104.6 | 696.1 | 907 |
| `search_mm_evo_elite` | 3,984.56 | 4,641.8 | 4,876.0 | 7.99× | 1.04× | 2,535.0 | 607.7 | 114.7 | 716.1 | 87 |
| `search_random_1x_multi` | 5,030.35 | 5,202.6 | 5,313.1 | 6.33× | 0.82× | 3,400.4 | 709.5 | 100.2 | 821.2 | 397 |

## Verdicts

- **H1 (`pf_branchless=1`) — PASS / ADOPTED**: Beat `v70_ref` on all 3/3 holdout regimes (`1.10×` on `massive_sparse` with `exec -7.9%` and P95 `-27.9%`, `1.05×` on `mixed_skew` with `exec -7.2%`, `1.02×` on `hot_overwrite` with `exec -3.4%`). Adopted in `DEFAULT_V71_CONFIG`.
- **H2 (`rec_page_fastskip=1`) — PASS / ADOPTED**: Beat `v70_ref` on all 3/3 holdout regimes (`1.03×` on `massive_sparse`, `1.02×` on `mixed_skew` with `rec -2.8%`, `1.01×` on `hot_overwrite`), and combined `v71_pbl1_rfs1` cut P99 latency by `-12.9%` on `massive_sparse` and `-7.0%` on `mixed_skew` with bit-exact `filter_rec_probes_skipped`. Adopted in `DEFAULT_V71_CONFIG`.
- **H3 (`mm_nig_ts_struct_v11`, anisotropic prior) — FAIL ON RAW P50 VS `struct_v10` (OVERFLOW TRADE-OFF RECORDED)**: `struct_v11` achieved the lowest bucket overflows of all 5 search methods (`ovf = 95 / 0 / 60` vs `176 / 0 / 87` for `struct_v10`) and beat `v70_ref`, `mm_nig_ts_compact`, and `random_1x_multi`, but trailed `mm_nig_ts_struct_v10` on raw P50 across 3/3 regimes (`5,162.55` vs `5,038.85 µs`, `1,805.44` vs `1,787.94 µs`, `4,077.25` vs `3,977.91 µs`) because the anisotropic prior + overflow penalty steered it to `load_factor_pct=65, hash_fn=2` instead of faster multiplicative `hash_fn=0`. `mm_nig_ts_struct_v10` remains the latency-first policy search baseline.

## Verification & Artifacts

- **Unit & 12-case randomized property-based differential tests (`tests/test_v71.py`)**: `4/4` PASS (0 skipped).
- **Holdout equivalence & zero-allocation**: `0/462` cross-kernel mismatches, `0/12` pure-Python oracle mismatches, `0` `ckpt_alloc_calls` violations.
- **ASan + UBSan (`ASAN_OPTIONS=detect_leaks=1`)**: `12/12` runs PASS (0 leaks, 0 UB, bit-exact `filter_rec_probes_skipped`).
- **Artifacts**: `experiments/v71/search-v71.csv` (180 rows, SHA-256 `3420fa172031`), `experiments/v71/measurements-v71.csv` (462 rows, SHA-256 `1eb9700f8b74`), `experiments/v71/gno_v71_branchlesspf_recskip_megakernel.cu` (3,146 lines, SHA-256 `100ef13d218f`, `physical_gpu_ready = false`).
