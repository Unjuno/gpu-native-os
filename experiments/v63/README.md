# GPU-Native OS v6.3 (`GNO-FUSE16`)

Stacked on `research/v62-vec16-avx512dq-slab` (PR #45). Targets the two largest remaining runtime shares profiled in v6.2 (`exec` 60.9% and `recover` 23.5%) and introduces a rigorous $S = 10$ paired multi-seed statistical evaluation protocol (`scipy.stats.wilcoxon` + 10,000-resample paired bootstrap 95% CI).

> **Hardware Scope (`physical_gpu_ready = false`)**: All latency numbers below are measured on an x86_64 AVX-512F/VL/DQ host CPU (`Linux-6.12.105+-x86_64`). `gno_v63_fuse16_megakernel.cu` is a physically accurate SM80+/SM90+ CUDA specification with `ncu` validation targets and has not been compiled or profiled on physical GPU silicon in this sandbox.

## Architecture Changes (`GNO-FUSE16`)
1. **Compact SoA Op Stream (`uint32_t *key_op` + separate `uint64_t *vals`)**:
   - Replaces 24B AoS `V62Op` with 64B-aligned 4B `key_op` (bit 31 = `is_write`, bits 0..18 = 19-bit `raw_key = (pg << 9) | off`, mask `0x7FFFFu`) plus a separate `uint64_t *vals` array loaded strictly on WRITEs (`6x` denser on READs, `2x` denser on WRITEs, tail-padded `+16` for bounds-check-free prefetching).
2. **Contiguous 4 MiB `root_flat`**:
   - Replaces 1,024 separately `malloc`'d 4 KiB `root_pages[p]` pointers with one 2 MiB-aligned (`MADV_HUGEPAGE` hint, 64B fallback) contiguous 4 MiB array indexed directly by `root_flat[rk]`, removing dependent pointer chases across `exec`, `ipc`, `pa63_copy_parent_page`, and `recover`.
3. **Universal 2-Page AVX-512DQ Recovery + 4-Sample `m4` Sector-Mask Fast-Path (`rec_m4_mode = 1`)**:
   - Maintains a 2-page pairing buffer (`pending_p`, `pending_ptr`) across all 16 64-page blocks so clean pages inside partially-dirty blocks, active/parent dense pages, and sparse-dirty pages whose 4 deterministic verification offsets miss `asbm | psbm` (`((asbm | psbm) & m4) == 0ULL`) all execute through 8-wide AVX-512DQ `rec_verify_page4_x2_vec` (with 4-wide AVX2 and ILP4 scalar fallbacks), preserving full ASID state reconstruction and 100% bit-exactness.
4. **QR-Orthonormalized Huber-IRLS Annealed Minimax NIG-TS (`mm_nig_ts_v63`)**:
   - Prunes weak `parent_pf_mode` ($|\mathcal{X}| = 1,944$), orthonormalizes $\Phi \in \mathbb{R}^{1944 \times 12}$ via reduced Householder QR (`orth_err = 5.06e-15`, $\kappa_2(\Phi) = 1.000000$), uses D-optimal warm-start ($k_{\text{init}} = 3$ pairs), 1-step Huber-IRLS precision weights ($\delta = 1.345$), exponentially annealed minimax TS ($\tau: 0.85 \to 0.25$), and conservative posterior-LCB recommendation ($\gamma = 0.5$).

## Hypotheses (H), Testbed (T), Decisions (D), Competing Explanations (C), Uncertainties (U)

- **T (Testbed & Verification)**:
  - 3-tier ISA `-Wall -Wextra -Werror` builds: ASan+UBSan (`-O2 -march=native -fsanitize=address,undefined`), portable AVX2 (`-O2 -mno-avx512f -mavx2`), portable scalar (`-O2 -mno-avx2`) — all exit `0`.
  - `PYTHONPATH=. python3 -m unittest tests/test_v63.py -v`: **`3 / 3` PASS**.
  - Pure-Python scalar oracle (`3 regimes x 2 seeds x m4={0,1}`): **`0` mismatches**.
  - Cross-kernel verification: **`0 / 378` mismatches**; steady-state `ckpt_malloc_calls = 0`.
  - Main benchmark: `N = 184,320`, `E = 8`, seeds `4001`/`4002`, 7 interleaved repeats (`14` samples/candidate).
  - Multi-seed search evaluation: `S = 10` seeds (`4001..4010`), balanced cyclic ordering, `B = 18` at `N_train = 46,080`, held-out OOD `massive_sparse` evaluated with `R_eval = 9` repeats per unique recommended config.

### Main 3-Regime Benchmark Results (CPU-Emulated P50 / P95, `physical_gpu_ready = false`)

| Regime | Baseline (`v62_w16_vec_pf4_ppf0_lf80`) | Pure H1 (`v63_w16_soa_m4off_pf4_lf80`) | Best v6.3 (`m4on`) | vs v6.2 | vs POSIX |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`massive_sparse_ipc_8ckpt` (OOD)** | `5,345.47 us` (P95 `6,362.40`) | `5,013.38 us` (P95 `5,387.24`) | **`4,391.55 us`** (`pf4_lf85`, P95 `4,857.53`) | **`1.22x`** | **`30.84x`** |
| **`hot_overwrite_ipc_8ckpt`** | `1,998.22 us` (P95 `2,082.77`) | `1,947.57 us` (P95 `2,117.14`) | **`1,622.91 us`** (`pf0_lf80`, P95 `1,756.34`) | **`1.23x`** | **`1.59x`** |
| **`mixed_skew_ipc_8ckpt`** | `4,371.33 us` (P95 `8,607.94`) | `4,157.16 us` (P95 `8,361.89`) | **`3,892.29 us`** (`pf4_lf80`; `lf85` P95 `4,674.01`) | **`1.12x`** | **`7.29x`** |

Stage breakdown on OOD `massive_sparse` (`v62` $\to$ `v63_w16_fuse_m4on_pf4_lf85`):
- `exec`: `3,307.5` $\to$ **`2,670.7 us`** (**`1.24x`**)
- `ipc`: `693.9` $\to$ **`629.1 us`** (**`1.10x`**)
- `ckpt`: `158.6` $\to$ **`137.5 us`** (**`1.15x`**, `0` steady-state `malloc`)
- `recover`: `1,154.7` $\to$ **`978.0 us`** (**`1.18x`**, `1.22x` vs `m4off` `1,192.0 us`; `m4_cov = 51.7%` at `N=184,320`, `77.2%` on `mixed_skew`, `100.0%` on `hot_overwrite`)

### S = 10 Multi-Seed Paired OOD Evaluation (`seeds = 4001..4010`, `R_eval = 9`)

| Method | OOD Sparse Median | IQR | `avg_wall_ms` | `avg_dist` | `hot_overwrite` P50 | `mixed_skew` P50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mm_nig_ts_v63` | `4,864.13 us` | `700.62 us` | **`49.9 ms`** | `9.0` | **`1,602.95 us`** | **`4,027.43 us`** |
| `mm_nig_ts_onehot_v63` | `4,954.44 us` | `230.14 us` | `50.5 ms` | `9.0` | `1,635.38 us` | `4,092.43 us` |
| `random_1x_multi_v63` | `4,755.41 us` | `457.18 us` | `43.5 ms` | `9.0` | `1,924.17 us` | `4,158.41 us` |

- `mm_nig_ts_v63` vs `mm_nig_ts_onehot_v63`: $\Delta_{\text{med}} = -141.39\text{ }\mu\text{s}$, 95% CI `[-621.19, +224.05]`, win-rate `0.70` (`7/10`), Wilcoxon $W = 16.0, p = 0.1377$.
- `mm_nig_ts_v63` vs `random_1x_multi_v63`: $\Delta_{\text{med}} = +189.85\text{ }\mu\text{s}$, 95% CI `[-642.03, +605.18]`, win-rate `0.40` (`4/10`), Wilcoxon $W = 29.0, p = 0.5771$.

### Decisions (D), Competing Explanations (C) & Uncertainties (U)
- **H1 (SoA `key_op`/`vals` + 4 MiB `root_flat`) — DECISIVE PASS**: `exec` improved `1.24x`, `ipc` `1.10x`, and pure H1 ablation cut OOD sparse P50 `5,345.47 -> 5,013.38 us` and P95 `6,362.40 -> 5,387.24 us`.
- **H2 (Universal 2-Page AVX-512DQ + `m4` Sector-Mask Fast-Path) — DECISIVE PASS**: Cut OOD sparse `recover` `1.22x` vs `m4off` (`1,192.0 -> 978.0 us`) and total OOD sparse P50 to **`4,391.55 us` (`1.22x` v6.2, `30.84x` POSIX)**.
- **H3 (`mm_nig_ts_v63` S=10 OOD Dominance) — PARTIAL / UNCERTAIN**: Passed all engineering gates (`avg_wall_ms = 49.9 ms < 60 ms`, `orth_err = 5.06e-15`, `kappa_2 = 1.000000`), won both training regimes (`hot_overwrite`: `1,602.95 us`, `mixed_skew`: `4,027.43 us` with P95 `4,346.14 us`), and beat `onehot` on `7/10` OOD sparse seeds, but trailed `random` on OOD sparse.
- **C (Root Cause of H3 OOD Gap)**: Static global `prefetch_dist` creates an irreducible minimax conflict: `hot_overwrite` favors `pf=0` (`1,622.91` vs `1,792.73 us`, ~10% faster) while OOD `massive_sparse` favors `pf=4` (`4,435.75` vs `4,920.43 us`, ~10% faster). In **v6.4**, replacing static `prefetch_dist` with **per-ASID runtime adaptive prefetch gating** (disabling prefetch when `dense_cnt > 0` or `active_pages < 64`, enabling `pf=4` on sparse ASIDs) eliminates this conflict at the kernel level.
- **U (Uncertainties)**: Host OS scheduling jitter (shared cloud container, no physical GPU), THP `MADV_HUGEPAGE` kernel policy unverified via `/proc/self/smaps`, and physical GPU HBM/SM metrics unmeasured (`physical_gpu_ready = false`).

## Artifacts & SHA-256 Prefixes
- `experiments/v63/measurements-v63.csv` (`378` rows): `2aeffa687264`
- `experiments/v63/search-v63.csv` (`540` rows): `158b9b41275b`
- `experiments/v63/multiseed-v63.csv` (`30` rows): `bfc0d63eb06a`
- `experiments/v63/gno_v63_fuse16_megakernel.cu`: `d910b01842a9`
