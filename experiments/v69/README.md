# GPU-Native OS v6.9 (`GNO-DENSE16`)

**Environment Disclosure**: `physical_gpu_ready = false` (2-vCPU Intel Xeon 6985P-C Linux sandbox, 48 KiB L1d / 2 MiB L2 / 504 MiB L3, AVX-512F/DQ; no physical GPU throughput or SM occupancy is claimed).

## H — Falsifiable Hypotheses

Based on v6.8 (`GNO-PACK16`) phase profiling (`exec_us` = 65.5%–66.8%, `recover_us` = 19.3%–20.9%, `ipc_us` = 8.8%–11.9%) and the negative result from v6.8's full-space Bayesian TS (`co_mm_ts_v68_multi`, `d = 87`), v6.9 tests four falsifiable hypotheses:

- **H1 (`dense_opt_mode = 1` — Dense-First Dispatch, `epoch_bm ⊆ dirty_bm` Single-Branch Overwrite & Merged `pd == 0` Commit)**:
  - Checking `dense_cnt != 0 && dense_slot[pg] != 0` *before* `hash_bucket_v69_c` eliminates wasted hashing on dense writes (`hot_overwrite` 97.4% dense, `mixed_skew` 43% dense).
  - Exploiting the proven invariant `epoch_bm[w] ⊆ dirty_bm[w]` lets hot dense overwrites skip both `epoch_bm` and `dirty_bm` updates in a single branch (`dense_epoch_fast_hits`).
  - Merging `!(page_dirty_bm[pg >> 6] & pbit)` with `em->dirty_cnt == 0` in `pa69_commit_new_slot` removes a redundant bitmap load and branch on every new sparse write.
- **H2 (`ipc_rec_opt_mode = 1` — Incremental Fib-High IPC Hashing, Hoisted `spa->dense_cnt`, Strength-Reduced Recovery Verify & Dense-Hybrid Unique Replay)**:
  - Replacing 8 per-word multiplies `((cbase + j) * 2654435761u) >> b_shift` in dirty 8-word IPC sectors with a single multiply + running modular addition `h += 2654435761u` (`ipc_inc_hash_sectors`) and hoisting `spa->dense_cnt == 0` cuts `ipc_us` while preserving exact `mod 2^32` equivalence.
  - Replacing per-page multiplies `(p * 37u + s * 113u + a * 17u) & 511u` in recovery verification with a strength-reduced modulo-512 running accumulator (`rec_sr_ver_pages`) and using `pa69_rec_put_unique_impl` for non-dense keys when `arena->dense_cnt != 0 && num_segs == 1` reduces recovery overhead.
- **H3 (Physical-Basis Bayesian TS vs Full-Space Bayesian TS vs OA-DF-SH at Equal Op Budget `460,800` ops/seed)**:
  - Projecting hierarchical Bayesian Thompson Sampling onto the 14-dim physical basis (`co_mm_ts_phys_v69_multi`, `d = 3 + 14 = 17`) rescues it from the `d = 93` curse of dimensionality (`co_mm_ts_full_v69_multi`), while remaining testable head-to-head against `oa_df_sh_v69_multi` and `random_1x_multi`.
- **H4 (Strict Bit-Exactness & Formal Invariant (l))**:
  - All 12 formal invariants (a)–(l), 3 strict `-Wall -Wextra -Werror` builds (Native, Portable `-mno-avx512f -mno-avx512dq`, ASan+UBSan), 630 cross-kernel holdout checks, and 24 Python oracle checks pass with `0` mismatches.

## T — Testbed, Protocol & Reproducibility

- **Hardware / Compiler**: 2-vCPU Intel Xeon 6985P-C, GCC (`-O3 -march=native` / `-O2 -mno-avx512f -mno-avx512dq` / `-O1 -g -fsanitize=address,undefined`), `-Wall -Wextra -Werror`.
- **Holdout**: `N = 184,320` ops, `E = 8` checkpoints, 3 unseen regimes (`massive_sparse`, `hot_overwrite`, `mixed_skew`), 2 seeds (`3201, 3202`) × 7 ABBA-interleaved repeats = 14 samples/candidate across 15 candidates.
- **Equal-Op Search**: `460,800` training ops/seed EXACT across all 4 methods (`oa_df_sh_v69_multi`, `co_mm_ts_phys_v69_multi`, `co_mm_ts_full_v69_multi`, `random_1x_multi`), all `n_ops % 960 == 0`.
- **Artifact SHA-256 Prefixes**:
  - `measurements-v69-massive_sparse.csv`: `942ea4ba277c`
  - `measurements-v69-hot_overwrite.csv`: `f4fc8695d826`
  - `measurements-v69-mixed_skew.csv`: `7faca73b4cf1`
  - `search-v69.csv` (240 rows): `c4be98424f06`
  - `gno_v69_dense16_megakernel.cu`: `07f77b1ca493`

## D — Measured Results & PASS/FAIL Determination

### Holdout Latency (`P50`, `N = 184,320`, `E = 8`, 14 ABBA samples/cand, `physical_gpu_ready = false`)

| Regime | `posix_pipe_criu` | `v68_p1_r1_b16` | `v69_d0_i0_b16` (same-pool base) | `v69_d1_i0_b16` | `v69_d0_i1_b16` | `v69_d1_i1_b16` | `d1_i1` vs `d0_i0` | `d1_i1` vs POSIX |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `massive_sparse` | 141,157.31 µs | 4,434.68 µs | 4,296.85 µs | 3,344.29 µs | 3,276.19 µs | **3,253.75 µs** | **1.32×** | **43.38×** |
| `hot_overwrite` | 3,352.57 µs | 2,929.29 µs | 2,693.74 µs | 2,577.24 µs | 2,598.31 µs | **2,546.61 µs** | **1.06×** | **1.32×** |
| `mixed_skew` | 27,611.21 µs | 6,213.07 µs | 4,686.40 µs | 4,410.11 µs | 4,263.33 µs | **4,220.31 µs** | **1.11×** | **6.54×** |

- **H1 (`dense_opt_mode = 1`) — PASS**:
  - On `massive_sparse`, merged `pd == 0` commit cut `v69_d0_i0_b16 → v69_d1_i0_b16` from `4,296.85 → 3,344.29 µs` (`exec_us`: `2,783.9 → 2,165.6 µs`).
  - On `hot_overwrite`, `dense_epoch_fast_hits = 55,121` cut `exec_us` from `2,225.5 → 2,108.5 µs` (`2,693.74 → 2,577.24 µs`); `v69_d1_i1_b16_lf55` reached `2,516.21 µs` (`IQR = 79.00`).
  - On `mixed_skew`, `dense_epoch_fast_hits = 14,286` cut `exec_us` from `3,285.5 → 2,992.5 µs` (`4,686.40 → 4,410.11 µs`).
- **H2 (`ipc_rec_opt_mode = 1`) — PASS**:
  - On `massive_sparse`, incremental Fib-High IPC (`ih = 3,790`, `sr = 15,360`) cut `ipc_us` from `479.5 → 349.3 µs` (`-27.2%`) and total P50 from `4,296.85 → 3,276.19 µs`.
  - Combined `v69_d1_i1_b16` achieved the fastest default-LF P50 on all 3 regimes (`3,253.75 / 2,546.61 / 4,220.31 µs`, `1.32× / 1.06× / 1.11×` vs same-pool `v69_d0_i0_b16`, `1.36× / 1.15× / 1.47×` vs cross-pool `v68_p1_r1_b16`).
- **H3 (Equal-Op Policy Search `460,800` ops/seed) — PASS (with honest nuance)**:
  - `co_mm_ts_phys_v69_multi` (`d = 17`, `9.95 ms` wall) beat `co_mm_ts_full_v69_multi` (`d = 93`, `41.46 ms` wall) on **all 3 regimes** (`4,045.31` vs `4,673.40 µs` sparse = `1.16×`; `3,546.65` vs `3,653.21 µs` hot; `5,120.31` vs `5,853.81 µs` skew = `1.14×`), confirming that dimensionality reduction partially rescues Bayesian TS at `4.2×` lower optimizer overhead.
  - However, `oa_df_sh_v69_multi` (`9.48 ms` wall) still outperformed `co_mm_ts_phys_v69_multi` on `massive_sparse` (`3,465.10` vs `4,045.31 µs`, `1.17×`) and `hot_overwrite` (`2,586.61` vs `3,546.65 µs`, `1.37×`), and tied on `mixed_skew` (`5,153.39` vs `5,120.31 µs`).
- **H4 (Correctness & Formal Verification) — PASS**:
  - 3 strict builds (Native, Portable, ASan+UBSan): **48/48 PASS** each (`0` warnings, `0` sanitizer faults).
  - Formal verification (`experiments/v69/formal_verify.py`): **12/12 invariants (a)–(l) PASS** (`4.719s` standalone / `4.81s` in `experiment.py`), including Invariant (l): 5,000 TX/epoch-reset sequences + negative control, 1,441,792 modular ring Fib-High shift checks, 61,440 exhaustive strength-reduced recovery offset states, and 36 live C-kernel differential checks.
  - Holdout & Oracle: `cross_kernel_mismatches = 0/630`, `python_oracle_mismatches = 0/24`, `tests/test_v69.py`: **4/4 OK (`1.057s`)**.

## C — Competing Hypotheses & Negative Findings

1. **Pre-experiment negative finding (read-only `root_slab` software prefetch)**: An initial prototype adding a lookahead `__builtin_prefetch(&w->root_slab[ops[i + 4].raw_key], 0, 1)` inside the 16-op TX loop regressed `massive_sparse` (`0.894×`) and `mixed_skew` (`0.853×`) due to extra branch/load uops in the tight TX inner loop. It was rejected before building v6.9.
2. **Cross-pool vs same-pool variance**: When 5 separate `.so` worker pools (`v60, v65, v67, v68, v69`) coexist on a 2-vCPU container, cross-binary comparisons (`v69_d1_i1_b16` vs `v68_p1_r1_b16`: `1.36× / 1.15× / 1.47×`) exhibit higher IQR (`1,409–1,940 µs`) than same-pool controlled ablations (`v69_d1_i1_b16` vs `v69_d0_i0_b16`: `1.32× / 1.06× / 1.11×`). Both are reported transparently.
3. **Seed-3202 Stage-1 CFS noise in `oa_df_sh_v69_multi`**: On `seed = 3201`, `oa_df_sh_v69_multi` found the exact global optimum (`hfn=3, bpol=2, dopt=1, iopt=1, cmpge=1, flat=1, pdf=1, rb16=1, lf=70, pfmode=0, gran=2`), whereas on `seed = 3202` single-replicate Stage-1 CFS jitter caused it to select `bpol=1, dopt=0, iopt=0`.

## U — Uncertainties & Physical GPU Profiling Contract

- **CPU-only sandbox**: All timings above are CPU emulation timings (`physical_gpu_ready = false`).
- **CUDA Megakernel Contract (`experiments/v69/gno_v69_dense16_megakernel.cu`)**: Encodes warp-level `epoch_bm ⊆ dirty_bm` dense write fast-path, incremental Fib-High IPC sector warp-probe, and strength-reduced recovery verification. Physical SM80+/SM90+ validation requires `nvcc -O3 -arch=sm_80` + `ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__t_sector_hit_rate.pct,dram__bytes_read.sum` + NVML energy/watt logging on real GPU hardware.
