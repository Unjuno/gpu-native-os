# GPU-Native OS v6.8 (`GNO-OPT16`)

Direct Per-Page Dense Pointer Table (`dense_ptrs[1024]`), Adaptive Per-Page Intrusive Slot Chain (`pg_slot_head` / `slot_next`), Vectorized 16-Wide Pre-Hashed Write Batching Ablation, and Top-2 ABBA Confirmation Playoff Bandit Study.

> **Hardware Disclaimer**: All benchmarks in this directory were executed in a CPU-emulated x86_64 Linux sandbox (`physical_gpu_ready = false`). CPU timings must not be extrapolated as physical GPU throughput. `gno_v68_opt16_megakernel.cu` is provided as an SM80+/SM90+ CUDA architecture specification for future physical GPU validation.

---

## Structured Verification Record (H / T / D / C / U)

### H — Falsifiable Hypotheses
- **H1 (`opt_promo_dense_mode = 2`: Direct `dense_ptrs[1024]` + Adaptive Per-Page Intrusive Slot Chain)**:
  - Replacing the two-level `emeta[pg].dense_idx_p1` -> `dense_pool[di - 1]` lookup (which incurs a non-power-of-two `imul $4232` on `sizeof(DensePage68) == 4232`) with a sparsely cleared `DensePage68 *dense_ptrs[1024]` pointer table, combined with an intrusive per-page slot chain (`pg_slot_head[1024]` + `slot_next[PACKED68_CAP]`) gated in Phase 1 on `p0_promoted_sum > 0`, reduces promotion scans by >10× and statistically significantly cuts `mixed_skew` and `hot_overwrite` latency with zero regression on `massive_sparse`.
- **H2 (`vec_write_hash_mode = 1`: 16-Wide AVX-512 / 8-Wide AVX2 Pre-Hashed Write Batching)**:
  - Pre-computing bucket indices once per hazard-free `rw_split` write batch via SIMD (`hash_bucket_batch_v68`) and passing `b_idx` directly into `pa68_exec_put_prehashed_impl` + direct bucket prefetching reduces `mixed_skew` / `massive_sparse` latency.
- **H3 (`mm_nig_ts_confirm_cv_v68`: `6+22+4 ABBA` Top-2 Confirmation Playoff Bandit)**:
  - Reallocating 4 of the `B_total = 32` budget steps to a back-to-back `ABBA` paired playoff between the top-2 posterior-mean arms reduces held-out OOD `massive_sparse` regret and IQR vs `mm_nig_ts_periodic_cv_v67` (`7+25`), `mm_nig_ts_anchor_cv_v66`, and `random_v68` across `S = 12` seeds (`4301..4312`).

### T — Testbed & Verification
- **Host**: `Linux-6.12.105+-x86_64-with-glibc2.36` (`physical_gpu_ready = false`).
- **3-Tier ISA Builds (`-Wall -Wextra -Werror`)**:
  - Tier 1: AVX-512 (`-O3 -march=native -fsanitize=address,undefined`) — **PASS**.
  - Tier 2: AVX2 (`-O3 -mno-avx512f -mavx2`) — **PASS**.
  - Tier 3: Pure Scalar (`-O3 -mno-avx512f -mno-avx2 -mno-avx`) — **PASS**.
- **Bit-Exactness Oracle**: `54/54` unit oracle checks (`3` regimes × `3` `opt_promo_dense_mode` × `2` `vec_write_hash_mode` × `3` `hash_fn`) + `36/36` harness checks against independent pure-Python scalar oracle — **0 mismatches**.
- **Unit Tests & CI Hygiene**: `tests/test_v68.py` (**3/3 OK**) and single-active-pool `close()` fixes across `tests/test_v65.py`, `tests/test_v66.py`, `tests/test_v67.py` (preventing 2-vCPU CI spin-wait timeout).
- **Artifact SHA-256 Prefixes**:
  - `kernel_abi_v68.h`: `df2a91c6ee5e`
  - `v68_kernel_part3.inc`: `f1800abb9075`
  - `v68_kernel_part4.inc`: `0e705d614b2c`
  - `gno_v68_opt16_megakernel.cu`: `d90cbf6dc584`

### D — Data & Verdicts

#### Kernel Paired Interleaved Ablation (`measurements-v68.csv`, `N = 184,320`, `E = 8`, `14` paired samples/cand)

| Regime | POSIX med (us) | `v67_equiv` (`pm0_vw0`) | `v68_pm1_vw0` (`dense_ptr`) | `v68_pm2_vw0` (`+slot_chain`) | `v68_pm2_vw1` (`+vec_whash`) | Promo Scans (`pm0 -> pm2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mixed_skew` | 22,276.9 | 4,480.1 (`4.97×`) | 4,446.5 (`-1.31%`, `p=0.153`) | **3,875.6 (`-12.27%`, `p=0.00171`, `5.75×`)** | 3,841.5 (`-13.02%`, `p=0.00305`) | `643,085 -> 3,690` (**174.3× fewer**) |
| `massive_sparse` | 115,342.8 | 4,783.3 (`24.11×`) | 4,760.9 (`-2.81%`, `p=0.217`) | **4,706.6 (`-3.20%`, `p=0.135`, `24.51×`)** | 4,758.6 (`+2.34%`, `p=0.855`) | `0 -> 0` (`p1_chain = 0/15`) |
| `hot_overwrite` | 1,761.4 | 2,045.7 (`0.86×`) | 1,903.3 (`-5.33%`, `p=0.0676`) | **1,864.7 (`-8.15%`, `p=0.0353`, `0.94×`)** | 1,879.1 (`-8.04%`, `p=0.00012`) | `22,794 -> 2,800` (**8.14× fewer**) |

- **H1 (`opt_promo_dense_mode = 2`) — PASS / ADOPTED (Default = `2`)**:
  - `mixed_skew`: **`-12.27%`** (`95% CI [-14.80%, -5.22%]`, `12/14` wins, `p = 0.001709`), `174.3×` fewer promotion slot scans.
  - `hot_overwrite`: **`-8.15%`** (`95% CI [-10.61%, -4.75%]`, `12/14` wins, `p = 0.035278`), `8.14×` fewer promotion slot scans (`-5.33%` from `dense_ptrs` alone + `-2.82%` from slot chain).
  - `massive_sparse`: **`-3.20%`** (`9/14` wins, `p = 0.13525`), `p1_slot_chain_asids = 0` (adaptive gating 100% bypassed slot-chain overhead).
- **H2 (`vec_write_hash_mode = 1` vs `pm2_vw0`) — UNCERTAIN / NOT ADOPTED (Default reverted to `0`)**:
  - `mixed_skew`: `-1.10%` (`95% CI [-3.43%, +3.40%]`, `9/14` wins, `p = 0.7148`).
  - `massive_sparse`: `+0.85%` (`95% CI [-1.42%, +19.08%]`, `6/14` wins, `p = 0.4263`).
  - `hot_overwrite`: `+0.17%` (`7/14` wins, `p = 0.7609`).
- **H3 (`mm_nig_ts_confirm_cv_v68`, `multiseed-v68.csv`, `S = 12` OOD seeds `4301..4312`, `B_total = 32`) — UNCERTAIN / NOT ADOPTED**:
  - `mm_nig_ts_confirm_cv_v68` (`6+22+4 ABBA`): `med_log = -0.0056`, `IQR = 0.0622`, `mean_log = +0.0161`.
  - `mm_nig_ts_periodic_cv_v67` (`7+25` PWL-CV): `med_log = -0.0008`, **`IQR = 0.0385`**, `mean_log = -0.0042`.
  - `mm_nig_ts_anchor_cv_v66` (`16` pairs): `med_log = +0.0226`, `IQR = 0.0501`, `mean_log = +0.0120`.
  - `random_v68` (`32` uniform): `med_log = +0.0111`, `IQR = 0.0476`, `mean_log = +0.0007`.
  - Pairwise `confirm_cv_v68` vs `periodic_cv_v67` (`p = 0.2661`, `6/12` wins), vs `anchor_cv_v66` (`p = 0.6221`, `5/12` wins), vs `random_v68` (`p = 0.3013`, `4/12` wins).

### C — Competing Hypotheses & Negative Findings
- **Why H2 (`vec_write_hash_mode = 1`) was neutral on CPU**: Knuth multiplicative hashing (`(k * 2654435761u) >> 4 & b_mask`) takes ~3 cycles on OoO x86 cores and is completely hidden behind L2/L3 cache misses on `Bucket16_68` probes; staging `w_bidx[64]` on the stack adds store-forwarding / load-port traffic that cancels the saved multiply.
- **Why H3 (`6+22+4 ABBA` playoff) widened OOD IQR**: Spending 4 of 32 runs on a 2-sample-per-arm training-regime playoff reduced exploration (`25 -> 22` unique candidates) and overfit top-2 selection to training-regime `(R0, R2)` noise rather than improving OOD `massive_sparse` transfer. v6.7's `mm_nig_ts_periodic_cv_v67` remains the tighter-IQR (`0.0385`) bandit baseline.

### U — Uncertainties
- Host CPU throttling / CFS scheduling variance in the shared container caused elevated absolute timings on some `massive_sparse` and `hot_overwrite` repeats; all H1/H2 verdicts rely strictly on within-repeat interleaved paired differences (Wilcoxon signed-rank + bootstrap 95% CI).
- Physical GPU (`SM80+`/`SM90+`) warp-level behavior of `gno_v68_opt16_megakernel.cu` remains unmeasured (`physical_gpu_ready = false`).
