# GPU-Native OS v7.0 (`GNO-STREAM16`)

Stacked on Chain B v6.9 (`GNO-FAST16`, PR #100).

> **Hardware Honesty Notice:** `physical_gpu_ready = false` in this sandbox. All measured timings are CPU-emulated (`AVX-512` / `AVX2` / `Scalar`). `gno_v70_stream16_megakernel.cu` provides the corresponding SM80+/SM90+ CUDA warp-specialized specification for future physical GPU validation.

---

## H (Falsifiable Hypotheses)

1. **H1 (`stream_rw_mode`):** Extending hazard-free RW-split with a 3-stage streaming read pipeline (masked-tail AVX-512/AVX2 filter + `root_flat` gather, batched `hash_bucket_batch_v70` + 4-ahead prefetched miss probing, contiguous 8-wide `mix64` reduction) across Phase 1 (`mode = 2`) and adaptive Phase 0 (`mode = 1`, with `sector_bm[pg] = ~0ULL` dense-promotion closure) reduces `exec_us` by `>= 6%` on `massive_sparse` and `>= 4%` on `mixed_skew`.
2. **H2 (`dense_lazy_meta_mode`):** Replacing eager branchless dense-page counter updates (`dirty_cnt`, `epoch_cnt`, `total_dirty_est`, `max_pg_dirty`, `max_epoch_pg_dirty`) with 2 blind bit-ORs (`dirty_bm[widx] |= bit; epoch_bm[widx] |= bit`) on the hot path and exact cold-path `__builtin_popcountll` sync (`pa70_sync_dense_counts` in `pa70_record_new_slot` when `pd >= promote_thresh`, `pa70_total_unique_dirty`, and `stream16_ckpt_emit`) reduces `exec_us` on `hot_overwrite` by `>= 4%` (`mode = 1`; controlled `mode = 2` also enables `vec8` read hashing on dense ASIDs).
3. **H3 (`rec_stream_mode`):** 64-record chunked pre-hashed recovery replay (`mode = 2`) plus a 32-entry pipelined `m4`-fallback verification probe queue (`mode = 1`) reduces `recover_us` by `>= 8%` on `massive_sparse`.
4. **CI Infrastructure Fix (Orthogonal):** Decoupling the 7-deep cascading `super().__init__()` `gcc -O3` recompilation chain in `experiments/v61..v66/runtime.py` and adding proper per-version `close()` (`gno_v6X_pool_shutdown`) resolves the 10-minute GitHub Actions `cpu-functional` CI timeout without relaxing a single test assertion.

---

## T (Testbed, Verification & Protocol)

- **3-Tier ISA Strict Builds (`-Wall -Wextra -Werror`):** AVX-512 + ASan/UBSan, AVX2, and Scalar builds of `experiments/v70/v70_kernel.c` all **PASS** with zero warnings/errors.
- **Pure-Python Scalar Oracle Bit-Exactness:** **171/171 PASS** (3 regimes × 2 `bucket_way` × 3 `stream_rw_mode` × 3 `dense_lazy_meta_mode` × 3 `rec_stream_mode` + 9 `filter_gran` checks, 0 mismatches on `read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `fault_cnt`, `cap_fault_cnt`), plus **48/48 PASS** in `experiment.py` and exact H2 metadata counter equivalence (`pages_promoted_exec`, `pages_promoted_rec`, `retained_bytes`, `written_bytes`, `compactions`) verified in `tests/test_v70.py`.
- **Paired Interleaved Ablation:** `N = 184,320`, `E = 8`, `16` randomized paired blocks/regime (`seeds 4501..4516`), measured at both `workers = 1` (`measurements-v70-w1.csv`) and `workers = 2` (`measurements-v70.csv`). Exact two-sided Wilcoxon signed-rank `p`-values and 4,000-resample paired bootstrap 95% CIs.

---

## D (Decisions & Raw Results)

### Pure Microarchitectural Ablation (`workers = 1`, `measurements-v70-w1.csv`, `n = 16` paired blocks)

| Regime | Candidate | Median `elapsed_us` | vs `v69_equiv` (95% CI) | Wins | Wilcoxon `p` | `exec_us` / `rec_us` delta | vs POSIX | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `mixed_skew` (POSIX `21,712.9 us`) | `v69_equiv` | `3,702.6` | baseline | — | — | `2,570.4` / `639.8` | `5.86×` | baseline |
| `mixed_skew` | `v70_h1_full` | `3,808.5` | `+2.94% [+2.37%, +3.54%]` | `1/16` | `0.00101` | `+4.70%` / `-0.61%` | `5.70×` | **H1 FALSIFIED** |
| `mixed_skew` | `v70_h1_p1only` | `3,761.4` | `+1.53% [+0.33%, +2.71%]` | `3/16` | `0.00919` | `+2.35%` / `-0.57%` | `5.77×` | **H1 FALSIFIED** |
| `mixed_skew` | **`v70_h2_lazy`** | **`3,645.8`** | **`-1.53% [-2.17%, -1.05%]`** | **`15/16`** | **`0.00076`** | **`-2.18%`** / `-1.59%` | **`5.96×`** | **H2 PASS / ADOPTED** |
| `mixed_skew` | `v70_h2_vecrh` | `3,685.1` | `-0.23% [-1.57%, +0.62%]` | `8/16` | `0.49542` | `-0.46%` / `-0.06%` | `5.89×` | inferior to `h2_lazy` |
| `mixed_skew` | `v70_h3_full` | `3,716.4` | `+0.41% [+0.25%, +1.00%]` | `3/16` | `0.02899` | `+0.03%` / `+2.97%` | `5.84×` | **H3 FALSIFIED** |
| `massive_sparse` (POSIX `106,226.8 us`) | `v69_equiv` | `4,554.7` | baseline | — | — | `2,985.5` / `966.7` | `23.32×` | baseline |
| `massive_sparse` | `v70_h1_full` | `4,726.6` | `+3.64% [+1.42%, +5.39%]` | `3/16` | `0.00629` | `+5.89%` / `-0.17%` | `22.47×` | **H1 FALSIFIED** |
| `massive_sparse` | **`v70_h2_lazy`** | **`4,595.7`** | `+0.63% [-2.04%, +4.23%]` | `7/16` | `0.49542` | `+1.06%` / `+0.06%` | `23.11×` | **ADOPTED (neutral, `dense_cnt=0`)** |
| `massive_sparse` | `v70_h3_full` | `4,613.3` | `+1.19% [-0.51%, +2.84%]` | `5/16` | `0.15906` | `+0.82%` / **`+6.20%` (`p=0.0002`)** | `23.03×` | **H3 FALSIFIED** |
| `massive_sparse` | `v70_h3_replay` | `4,565.2` | `+0.41% [-1.29%, +1.41%]` | `7/16` | `0.93988` | `+0.19%` / **`-1.27%` (`p=0.0052`)** | `23.27×` | sub-threshold |
| `hot_overwrite` (POSIX `1,871.7 us`) | `v69_equiv` | `1,808.7` | baseline | — | — | `1,361.4` / `253.1` | `1.03×` | baseline |
| `hot_overwrite` | **`v70_h2_lazy`** | **`1,691.9`** | **`-6.33% [-7.75%, -4.79%]`** | **`14/16`** | **`0.04431`** | **`-8.11%`** / `-0.75%` | **`1.11×`** | **H2 PASS / ADOPTED** |
| `hot_overwrite` | **`v70_h2_vecrh`** | **`1,687.5`** | **`-6.84% [-9.36%, -6.24%]`** | **`16/16`** | **`0.00003`** | **`-8.98%`** / `-1.00%` | **`1.11×`** | strong on dense only |

### Multi-Worker Deployment (`workers = 2`, `measurements-v70.csv`, `n = 16` paired blocks)

- **`hot_overwrite`** (POSIX `1,811.4 us`): `v69_equiv` = `1,840.4 us` (`0.98×` POSIX) → **`v70_h2_lazy` = `1,710.7 us` (`-7.44% [-7.88%, -6.39%]`, `16/16` unanimous wins, `p = 0.00003`, `exec = -8.98%`, `1.06×` POSIX)**.
- **`massive_sparse`** (POSIX `125,766.0 us`): **`v70_h2_lazy` = `4,701.8 us`** (`-0.51%`, `p = 0.495`, **`26.75×` POSIX**).
- **`mixed_skew`** (POSIX `21,354.4 us`): **`v70_h2_lazy` = `3,955.1 us`** (`exec = -2.18%`, **`5.40×` POSIX**).

**Adopted Default Configuration (`experiments/v70/runtime.py`):** `dense_lazy_meta_mode = 1` (H2 ADOPTED), `stream_rw_mode = 0` (H1 FALSIFIED on CPU), `rec_stream_mode = 0` (H3 FALSIFIED on CPU).

---

## C (Competing Explanations & Negative Findings)

- **Why H2 (`dense_lazy_meta_mode = 1`) Won Decisively (`-7.44%`, `16/16`, `p = 0.00003`):** Eliminating 5 eager counter RMWs (`dirty_cnt`, `epoch_cnt`, `total_dirty_est`, `max_pg_dirty`, `max_epoch_pg_dirty`) and 2 `cmov` max-updates per dense write cut the dense write hot path to 2 blind L1d bit-ORs with **zero branches**, avoiding the branch-misprediction regression we falsified in v6.9 (`dense_fast_mode = 2`: `+7.81%`). Cold-path `__builtin_popcountll` sync (`pa70_sync_dense_counts`) executes only on checkpoint emission and promotion threshold checks, preserving exact metadata parity.
- **Why H1 (`stream_rw_mode`) and H3 (`rec_stream_mode = 1`) Were Falsified on x86-64 CPU:** Compacting 1–3 sparse misses per 64-op TX batch (or 16-entry recovery verification queues) across multiple L1d stack scratch arrays (`miss_pos/rk`, `pa_pos/rk`, `p2_pos/rk`, `par_pos/rk`, `pq[]`) introduces 3–4 extra marshaling passes whose instruction/store-buffer cost outweighs 4-ahead bucket prefetching on out-of-order x86-64 (`+2.94%` to `+3.64%` on H1; `+6.20%` `recover_us` on H3). By contrast, H3 replay-only (`rec_stream_mode = 2`) with zero extra compaction pass improved `massive_sparse` `recover_us` by `-1.27%` (`p = 0.0052`), confirming that **zero-copy streaming helps while multi-pass CPU compaction hurts**. Both H1 and H3 remain mapped to warp-level `__ballot_sync` + SMEM in `gno_v70_stream16_megakernel.cu` where zero-copy warp compaction has a different hardware cost model.

---

## U (Uncertainties)

- Physical GPU (`SM80+` / `SM90+`) performance of `gno_v70_stream16_megakernel.cu` remains unmeasured (`physical_gpu_ready = false`).
- Under `workers = 2` on shared-host VMs, `mixed_skew` and `massive_sparse` exhibit ~10% inter-block variance; `hot_overwrite` (`16/16` wins, `p = 0.00003`) and `workers = 1` (`15/16` on `mixed_skew`, `p = 0.00076`) provide high-precision confirmation of H2.
