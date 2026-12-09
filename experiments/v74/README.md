# GPU-Native OS v7.4 (`GNO-PHB16`)

**Status**: CPU-only emulation (`physical_gpu_ready = false`; AVX-512F/DQ host, no physical GPU attached).  
**Stacked on**: `research/v73-simt-pred-dense-recpf-pdelta` (PR #130, `GNO-SIMT16`).

## Motivation & First-Principles Bottleneck Analysis

Sub-phase profiling of v7.3 (`GNO-SIMT16`) revealed two dominant, architecture-level bottlenecks:

1. **Recovery Phase-B Verification Scan (62–86% of `recover_us`)**: Across `hot_overwrite` (86%), `mixed_skew` (67%), and `massive_sparse` (62%), Phase-B verification calls `flush_rec_vec8`—issuing a full 512-bit horizontal XOR reduction (`hxor_m512i`) every 8 elements (1,024 horizontal reductions per ASID)—while dense-free dirty blocks (`df_blks`) suffer L3/DRAM stalls on `root_slab` reads because sparse hash probes interrupt the CPU hardware stride prefetcher.
2. **Redundant Permission Check in Predicated Dense Execution (`exec_us`, 68–72% of `elapsed_us`)**: In v7.3's SIMT-predicated dense loop (`pred_dense_exec_mode = 1`), every op performs two dependent loads (`dptr[pg]` and `perms[pg]`) plus a two-condition branch (`dp != NULL && (perms[pg] & GNO_GT_PERM_W)`). By construction, `pa->dense_ptr[pg]` is only populated by `pa74_promote_page`, which is only reachable after committed writes on writable pages (`perms[]` is immutable during execution). Thus `dp != NULL` during execution formally implies `(perms[pg] & GNO_GT_PERM_W) != 0`.

## Hypotheses (H / T / D / C / U)

- **H1 (`perm_elide_pred_mode`, `pe=1` vs `pe=0`)**: Eliding the redundant `perms[pg]` load/branch on the predicated dense fast-path (`dp != NULL`) reduces `exec_us` and `elapsed_us` on `hot_overwrite` and `mixed_skew` with zero regression on `massive_sparse` and zero bit-exact or fault-count mismatches.
  - **Result**: **PASS** (`v74_pe1_rp0_b16` vs `v74_pe0_rp0_b16`: `hot_overwrite` `1,592.15` vs `1,799.58 µs` = **1.13×**, `mixed_skew` `3,901.29` vs `4,662.46 µs` = **1.20×**, `massive_sparse` `5,963.88` vs `7,146.13 µs` = **1.20×**; `fault_cnt` and XOR digests identical).
- **H2 (`rec_phb_simd_pf_mode`, `rp=1` vs `rp=0`)**: Hoisting the Phase-B AVX-512 8-lane XOR accumulator (`__m512i v_rxor_asid`) across all 32 64-page blocks (reducing via `hxor_m512i` once per ASID instead of 1,024×) and issuing deterministic 4-page lookahead `root_slab` prefetches (`p + 4`) specifically inside `df_blks` (leaving `clean_blks` to the hardware stride prefetcher) reduces `recover_us` across all three regimes.
  - **Result**: **PASS** (`v74_pe1_rp1_b16` vs `v74_pe0_rp0_b16`: `massive_sparse` `rec` `1,045.0` vs `1,197.0 µs` = **1.15×**, beating `posix_pipe_criu` `1,077.8 µs`; `hot_overwrite` `rec` `303.1` vs `398.3 µs` = **1.31×**; `mixed_skew` `rec` `731.3` vs `989.3 µs` = **1.35×**).
- **H3 (`oa_df_sh_pdelta_v74_multi` over expanded 33-knob / `d=28` space)**: Extending the equal-op (`460,800` ops/seed) adaptive ridge-leverage paired-delta search frontier with `perm_elide_pred_mode` and `rec_phb_simd_pf_mode` recovers the optimal configuration (`pe=1, rp=1, pd=1, rv=1, bpol=2, hfn=3`) across both holdout seeds faster than `oa_df_sh_v69_multi` and `co_mm_ts_phys_v74_multi`.
  - **Result**: **PASS** (`3.14 ms` avg optimizer wall time vs `3.58 ms` for `oa_df_sh_v69_multi` and `14.66 ms` for `co_mm_ts_phys_v74_multi`; `10.0` distinct configs; **2/2 optimal recovery**; holdout `hot_overwrite` `1,500.22 µs` = **1.38× vs POSIX** / **1.25× vs v7.3**).

## Pre-Experiment Falsified / Rejected Candidates (Negative Findings)

Three prototype candidates were tested on the 10-rep ABBA harness at `N = 184,320`, `W = 4` and **rejected**:

1. **`c3a_sparse_b16` (Pure AVX-512 Batch-16 Pre-Hashed Sparse Execution without prefetch)**: `massive_sparse` `0.962×` (`exec` `0.876×`), `mixed_skew` `0.954×` (`exec` `0.939×`). Copying 32 keys into `rk_buf[32]` and reloading `bidx_buf[32]` added stack traffic that outweighed the 3-cycle scalar multiply hidden behind cache misses.
2. **`c3b_sparse_b16_rpf` (Batch-16 Pre-Hashed Sparse + Unconditional `root_slab` Prefetch)**: `massive_sparse` `0.966×`, `mixed_skew` `0.917×`, `hot_overwrite` `0.973×`. Unconditional `root_slab` prefetching polluted L1/L2 on write ops.
3. **`v_rxor_loc_per_tx` (Per-32-Op TX-Batch Hoisted `__m512i` Read-XOR inside `exec_tx_inner_body_impl`)**: Amortizing `hxor_m512i` over only ~2 flushes per 32-op batch doubled inner-loop code size and register pressure, causing `hot_overwrite` `exec` noise (`0.887×` on `pe1_rp1` before removal vs clean `+1.19×` wall after removing `v_rxor_loc`).

## Holdout Benchmark Results (`N = 184,320`, `E = 8`, Seeds `3601, 3602`, 14 ABBA Samples/Candidate)

### `massive_sparse_ipc_8ckpt`
| Candidate | P50 (µs) | IQR (µs) | P95 (µs) | vs POSIX | vs v7.3 | vs `pe0_rp0` | `exec` (µs) | `rec` (µs) | `pfb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 146,529.20 | 7,259.76 | 170,244.30 | 1.00× | 0.05× | 0.05× | 62,674.5 | 1,077.8 | 0 |
| `v73_pd1_rv1_b16` | 7,401.03 | 1,276.09 | 16,097.21 | 19.80× | 1.00× | 0.97× | 5,290.9 | 1,330.3 | 0 |
| `v74_pe0_rp0_b16` | 7,146.13 | 1,941.72 | 11,959.54 | 20.50× | 1.04× | 1.00× | 4,861.5 | 1,197.0 | 0 |
| `v74_pe1_rp0_b16` | 5,963.88 | 1,115.16 | 11,941.20 | 24.57× | 1.24× | 1.20× | 4,143.7 | 1,156.3 | 0 |
| `v74_pe0_rp1_b16` | 5,392.92 | 494.97 | 12,698.99 | 27.17× | 1.37× | 1.33× | 3,947.9 | 1,045.4 | 240 |
| **`v74_pe1_rp1_b16`** | **5,274.21** | **188.47** | **11,959.25** | **27.78×** | **1.40×** | **1.35×** | **3,879.6** | **1,045.0** | **240** |
| `search_oa_df_sh_pdelta_v74` | 5,328.97 | 1,601.88 | 11,982.97 | 27.50× | 1.39× | 1.34× | 3,947.6 | 1,045.4 | 240 |

### `hot_overwrite_ipc_8ckpt`
| Candidate | P50 (µs) | IQR (µs) | P95 (µs) | vs POSIX | vs v7.3 | vs `pe0_rp0` | `exec` (µs) | `rec` (µs) | `peo` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 2,067.78 | 406.84 | 2,185.52 | 1.00× | 0.91× | 0.87× | 1,221.4 | 196.8 | 0 |
| `v73_pd1_rv1_b16` | 1,876.58 | 181.32 | 1,983.36 | 1.10× | 1.00× | 0.96× | 1,310.7 | 427.3 | 0 |
| `v74_pe0_rp0_b16` | 1,799.58 | 373.09 | 2,024.97 | 1.15× | 1.04× | 1.00× | 1,311.2 | 398.3 | 0 |
| `v74_pe1_rp0_b16` | 1,592.15 | 139.03 | 1,658.81 | 1.30× | 1.18× | 1.13× | 1,144.3 | 341.5 | 173,396 |
| `v74_pe0_rp1_b16` | 1,552.49 | 61.52 | 1,642.75 | 1.33× | 1.21× | 1.16× | 1,133.8 | 319.9 | 0 |
| **`v74_pe1_rp1_b16`** | **1,513.47** | **94.78** | **1,614.62** | **1.37×** | **1.24×** | **1.19×** | **1,090.8** | **303.1** | **173,396** |
| **`search_oa_df_sh_pdelta_v74`** | **1,500.22** | **59.24** | **1,615.90** | **1.38×** | **1.25×** | **1.20×** | **1,077.3** | **310.8** | **173,396** |

### `mixed_skew_ipc_8ckpt`
| Candidate | P50 (µs) | IQR (µs) | P95 (µs) | vs POSIX | vs v7.3 | vs `pe0_rp0` | `exec` (µs) | `rec` (µs) | `peo` | `pfb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 26,121.01 | 5,099.44 | 33,760.11 | 1.00× | 0.21× | 0.18× | 12,767.5 | 465.7 | 0 | 0 |
| `v73_pd1_rv1_b16` | 5,449.41 | 1,955.90 | 6,692.70 | 4.79× | 1.00× | 0.86× | 3,836.2 | 901.3 | 0 | 0 |
| `v74_pe0_rp0_b16` | 4,662.46 | 2,244.73 | 6,777.03 | 5.60× | 1.17× | 1.00× | 3,284.9 | 989.3 | 0 | 0 |
| `v74_pe1_rp0_b16` | 3,901.29 | 1,416.38 | 6,442.41 | 6.70× | 1.40× | 1.20× | 2,733.6 | 828.0 | 73,916 | 0 |
| `v74_pe0_rp1_b16` | 3,796.42 | 1,211.45 | 6,068.91 | 6.88× | 1.44× | 1.23× | 2,672.2 | 745.7 | 0 | 99 |
| **`v74_pe1_rp1_b16`** | **3,783.86** | **1,277.07** | **5,018.08** | **6.90×** | **1.44×** | **1.23×** | **2,480.5** | **731.3** | **73,916** | **99** |
| `search_oa_df_sh_pdelta_v74` | 3,854.09 | 1,241.94 | 4,841.10 | 6.78× | 1.41× | 1.21× | 2,589.6 | 786.3 | 73,916 | 99 |

## Equal-Op Policy Search (`460,800` ops/seed)

| Search Method | Ops/Seed | Avg Optimizer Wall (ms) | Avg Distinct Configs | Optimal Recovery |
|---|---:|---:|---:|---:|
| **`oa_df_sh_pdelta_v74_multi`** | 460,800 | **3.14** | 10.0 | **2/2** |
| `oa_df_sh_v69_multi` | 460,800 | 3.58 | 8.0 | 2/2 |
| `co_mm_ts_phys_v74_multi` (`d=28`) | 460,800 | 14.66 | 18.0 | 0/2 |
| `random_1x_multi` | 460,800 | 0.19 | 10.0 | 0/2 |

## Verification Summary

- **3-Target Strict Builds (`-Wall -Wextra -Werror`)**:
  - Native (`-O3 -march=native`): **24/24 PASS**, `arena_slab_bytes = 397,312` (388 KiB), `hash_fallback_dispatches == 0`
  - Portable (`-O2 -mno-avx512f -mno-avx512dq`): **24/24 PASS**, `arena_slab_bytes = 397,312`
  - ASan+UBSan (`-O1 -g -Dalways_inline= -fsanitize=address,undefined`): **24/24 PASS** (0 findings)
- **Bit-Exactness**: `cross_kernel_mismatches = 0/714`, `python_oracle_mismatches = 0/24`
- **Formal Verification**: `python3 -m experiments.v74.formal_verify` **17/17 `(a)–(q)` PASS** (`12.201s` in `experiment.py`, `12.313s` standalone), including new invariant `(q)` (`v74_perm_elide_and_phb_simd`).
- **Unit Tests**: `python3 -m unittest tests.test_v74 -v` **4/4 OK** (`12.551s`).
- **Artifact SHA256 (12-char)**: `sparse=9badd8142629`, `hot=b51818efb881`, `skew=a58b44699417`, `search=69644feffa0d` (252 rows), `cu=9cba91197da4`.
