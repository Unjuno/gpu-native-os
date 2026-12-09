# GPU-Native OS v7.5 (`GNO-HDPR16`)

**Hoisted-IPC/Exec AVX-512 Reduction, Deferred Recovery Pre-Promotion & Compact `uint16_t` Slot Arena**

> **Hardware Disclosure**: `physical_gpu_ready = false`. All empirical measurements below were collected in a CPU-only Linux container (`nproc = 2`, AVX-512F/DQ, no physical GPU attached). `gno_v75_hdpr16_megakernel.cu` is an uncompiled SM80+/SM90+ architectural blueprint and has not been compiled with `nvcc` or executed on physical GPU hardware.

## Architecture & Validated Innovations

Stacked directly on v7.4 (`GNO-PHB16`, PR #143), v7.5 introduces four empirically validated micro-architectural improvements, keeping every innovation behind an explicit runtime toggle (except the unconditionally safe `uint16_t` slot compaction) and preserving bit-exact equivalence with the pure-Python reference oracle across all regimes:

1. **`ipc_hoist_pf_mode` (`v75_ipc_dag.h`)** — ASID-hoisted AVX-512 `v_ipc_asid` XOR accumulator (1 horizontal `hxor_m512i` reduction per ASID instead of per 8-lane slice) + 8-way prefetched dirty-sector probing + next-slice lookahead. Cuts IPC latency from `358.1 -> 221.2 us` on `massive_sparse` and `264.8 -> 175.3 us` on `mixed_skew`.
2. **`rec_defer_promo_mode` (`v75_rec_phase_a.h`, `v75_rec_phase_b.h`)** — Deferred recovery pre-promotion: elides the Pass-0 `pg_cnt` scan and eager `pa75_copy_parent_page` 4 KiB page copies during Recovery Phase A, keeping 100% of blocks on the hoisted-SIMD `df_blks` + 4-page `root_slab` prefetch path in Phase B. Cuts recovery latency from `964.0 -> 721.1 us` (**1.34x faster recovery**) on `mixed_skew` and `424.2 -> 388.0 us` on `hot_overwrite`.
3. **`exec_hoist_sbm_mode` (`v75_exec_p0.h`, `v75_exec_p1.h`, `v75_arena_slab.h`)** — ASID-hoisted AVX-512 `v_rxor_asid` accumulator in Phase-0/Phase-1 execution + combined `pa->sector_bm[pg] | parent_pa->sector_bm[pg]` single-branch clean-read fast-path.
4. **Compact `uint16_t` `dirty_slots`/`epoch_slots` (`v75_arena_slab.h`)** — Because `PACKED75_CAP = 32,768` (`_Static_assert(PACKED75_CAP <= 65536u)`), shrinking `dirty_slots` and `epoch_slots` from `uint32_t` to `uint16_t` saves `131,072` bytes/ASID (`256 KiB -> 128 KiB`) of streaming write/checkpoint/reset cache footprint (`compact_slot_bytes_saved = 131,072`) while `SoaSlab74` remains `397,312` bytes (388 KiB).

## Rejected / Falsified Candidates

During single-`.so` 14-rep paired ABBA screening (`N = 184,320`, `E = 2`, `seed = 3601`, 0 mismatches), the following hypotheses were tested and explicitly rejected:

- **`c2_smlp_kv` / `c3_smlp_k`** (4-op sparse-exec lookahead prefetch): regressed `massive_sparse` execution (`0.930x` / `0.942x`) due to wasted memory bandwidth on clean reads.
- **`C_rec_pf`** (4-page `root_slab` lookahead prefetch on Recovery Phase-B clean blocks): regressed `hot_overwrite` (`0.970x`, `1/14` wins) because the hardware stride prefetcher already handles sequential clean-block traversal.
- **`D_rd_root` / `E_wr_kg`** (op-typed `D = 8` sparse-exec prefetch): neutral (`0.999x–1.003x`) because out-of-order execution already hides L2 hit latency.

## Holdout Benchmark Results (`N = 184,320`, `E = 8`, 14 ABBA Samples/Candidate)

All runs used `workers = 2` (matching `nproc = 2` in the container) across seeds `{3601, 3602}` x 7 ABBA repeats = 14 samples per candidate.

### 1. `massive_sparse_ipc_8ckpt`
| Candidate | P50 (us) | IQR (us) | P95 (us) | vs POSIX | vs v7.4 | vs `v75_000` | `exec_us` | `ipc_us` | `rec_us` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 133,449.68 | 6,017.90 | 138,863.96 | 1.00x | 0.06x | 0.05x | 53,794.2 | 820.7 | 1,020.4 |
| `v74_pe1_rp1_b16` | 7,848.96 | 1,238.69 | 8,798.23 | 17.00x | 1.00x | 0.90x | 4,849.3 | 638.4 | 1,058.1 |
| `v75_000_b16` | 7,087.74 | 2,284.77 | 7,911.60 | 18.83x | 1.11x | 1.00x | 5,284.4 | 358.1 | 1,165.9 |
| `v75_100_b16` | 5,599.82 | 849.15 | 6,883.17 | 23.83x | 1.40x | 1.27x | 4,213.1 | 242.2 | 1,045.5 |
| `v75_001_b16` | 5,304.68 | 205.60 | 6,294.51 | 25.16x | 1.48x | 1.34x | 3,920.2 | 236.6 | 1,037.3 |
| **`v75_111_b16`** | **5,242.42** | **324.86** | **5,925.77** | **25.46x** | **1.50x** | **1.35x** | **3,820.1** | **221.2** | **1,051.7** |

### 2. `hot_overwrite_ipc_8ckpt`
| Candidate | P50 (us) | IQR (us) | P95 (us) | vs POSIX | vs v7.4 | vs `v75_000` | `exec_us` | `ipc_us` | `rec_us` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 2,547.70 | 354.98 | 2,651.96 | 1.00x | 0.80x | 0.80x | 1,429.9 | 543.7 | 328.9 |
| `v74_pe1_rp1_b16` | 2,047.44 | 104.09 | 2,447.82 | 1.24x | 1.00x | 0.99x | 1,491.3 | 67.1 | 425.7 |
| `v75_000_b16` | 2,027.99 | 349.92 | 2,305.84 | 1.26x | 1.01x | 1.00x | 1,486.4 | 60.3 | 424.2 |
| `v75_100_b16` | 1,931.70 | 138.28 | 2,250.70 | 1.32x | 1.06x | 1.05x | 1,392.5 | 55.2 | 413.7 |
| `v75_001_b16` | 1,844.62 | 94.76 | 1,948.11 | 1.38x | 1.11x | 1.10x | 1,372.1 | 57.5 | 366.2 |
| **`v75_111_b16`** | **1,834.43** | **182.63** | **2,062.15** | **1.39x** | **1.12x** | **1.11x** | **1,309.2** | **55.9** | **388.0** |

### 3. `mixed_skew_ipc_8ckpt`
| Candidate | P50 (us) | IQR (us) | P95 (us) | vs POSIX | vs v7.4 | vs `v75_000` | `exec_us` | `ipc_us` | `rec_us` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 30,653.41 | 4,328.85 | 50,869.45 | 1.00x | 0.19x | 0.17x | 13,746.7 | 642.6 | 660.4 |
| `v74_pe1_rp1_b16` | 5,786.06 | 3,410.26 | 9,808.41 | 5.30x | 1.00x | 0.91x | 4,605.8 | 305.4 | 1,010.2 |
| `v75_000_b16` | 5,247.24 | 1,840.89 | 9,826.28 | 5.84x | 1.10x | 1.00x | 3,823.6 | 264.8 | 964.0 |
| `v75_100_b16` | 4,610.36 | 736.80 | 11,624.40 | 6.65x | 1.26x | 1.14x | 3,253.1 | 190.9 | 916.8 |
| `v75_001_b16` | 4,069.35 | 364.03 | 9,234.12 | 7.53x | 1.42x | 1.29x | 3,072.3 | 182.9 | 727.0 |
| **`v75_111_b16`** | **4,011.30** | **1,846.72** | **8,582.28** | **7.64x** | **1.44x** | **1.31x** | **3,025.5** | **175.3** | **721.1** |

## Verification Summary

- **Formal Invariants**: **18/18 PASS** (`(a)–(r)`), adding invariant `(r)` proving 2x2x2 factorial bit-exactness of `ipc_hoist_pf_mode`, `exec_hoist_sbm_mode`, `rec_defer_promo_mode`, and compact `uint16_t` slot indexing (`compact_slot_bytes_saved = 131,072`, `hash_fallback_dispatches == 0`).
- **3-Target Strict Builds (`-Wall -Wextra -Werror`) — 72/72 PASS**:
  - Native (`-O3 -march=native`): **24/24 PASS**
  - Portable (`-O2 -mno-avx512f -mno-avx512dq`): **24/24 PASS**
  - ASan+UBSan (`-O1 -g -Dalways_inline= -fsanitize=address,undefined`): **24/24 PASS** (0 findings; caught and resolved an 8-byte `ctypes` struct mismatch on `compact_slot_bytes_saved` during initial bring-up)
- **Bit-Exactness**: `cross_kernel_mismatches = 0/756`, `python_oracle_mismatches = 0/24`
- **Unit Tests**: `python3 -m unittest tests.test_v75 -v` — **4/4 PASS**
- **Artifact SHA-256 Digests (first 12 hex)**:
  - `measurements-v75-massive_sparse.csv`: `8ceb62e33150`
  - `measurements-v75-hot_overwrite.csv`: `e55d5557fb7f`
  - `measurements-v75-mixed_skew.csv`: `0824587ae9d1`
  - `search-v75.csv`: `24c04ad16c24` (252 rows, exact `460,800` ops/seed budget)
  - `gno_v75_hdpr16_megakernel.cu`: `22601d74d71c` (`physical_gpu_ready = false`)
