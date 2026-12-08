# GPU-Native OS v7.3 (`GNO-SIMT16`): SIMT-Predicated Branchless Dense Execution, Full-Segment Dual-Line Recovery Prefetch & Adaptive Ridge-Leverage Paired-Delta Search

## Overview

**v7.3 (`GNO-SIMT16`)** builds directly on v7.2 (`GNO-LAZYBM16`, PR #123) and introduces two compile-time specialized kernel optimizations plus an adaptive 31-knob policy optimizer:

1. **SIMT-Predicated Branchless Dense Execution (`pred_dense_exec_mode`, default `1`)** — Eliminates the ~40%-mispredicting 60/40 random `READ`/`WRITE` branch (`if (op->op == GNO_GT_OP_WRITE)`) on dense-page hits inside `exec_tx_inner_body_impl` using GPU SIMT-style predicated execution:
   - Single `cur = dp->vals[off]` load serves both reads and transactional write `old_val`.
   - Predicated store target `dst = is_wr ? &dp->vals[off] : &dummy_val; *dst = op->val;` (compiled to `cmov` + store, guaranteeing zero false writes to `dp->vals[]` on reads).
   - Branchless `dp->epoch_bm[off >> 6] |= (is_wr << (off & 63u))`, branchless `undo[ulen]` append (`VecUndo73 undo[GNO_GT_TX_BATCH + 1u]`), and branchless `rx_k[rn]` / `rx_v[rn]` append (`uint64_t rx_k[9], rx_v[9]`) with bounds-safe +1 sentinel padding verified under ASan+UBSan.
2. **Full-Segment Dual-Line Write-Intent Phase-A Recovery Prefetch (`rec_pf_val_all_mode`, default `1`)** — Upgrades older-segment (`s < num_segs - 1`) Phase-A reverse-order recovery prefetch from read-only `key_gen` (`rw=0`) to dual-line write-intent `key_gen` + `val` (`rw=1`), matching the >99% new-insert rate on sparse/mixed multi-segment checkpoints (`57,085` older-segment value lines on `massive_sparse`, `30,430` on `mixed_skew`).
3. **Adaptive Ridge-Leverage 4-Knob Paired-Delta Search (`oa_df_sh_pdelta_v73_multi`)** — Extends the search space to 31 knobs (`PHI_PHYS_DIM_V73 = 24`, `PSI_PHYS_DIM_V73 = 26`) under the exact `460,800` ops/seed equal-op budget: Stage-1 D-optimal (`6 × 3 × 15,360`) -> L2 Ridge (`reg = 4.0`) cross-regime leverage scoring over the 6-knob architectural frontier `PDELTA_FRONTIER_V73` -> Stage-2 4-knob 1-flip coordinate refinement (`4 × 3 × 7,680`) -> Stage-3 spike-robust ABBA verification (`2 × 3 × 15,360`, `_agg_same_arm_robust(tau_spike=0.35)`).

> **Hardware Disclosure**: `physical_gpu_ready = false`. All latency and throughput measurements were collected on a 2-vCPU x86-64 Linux sandbox with AVX-512F/DQ. No unmeasured GPU performance numbers are claimed. The physical GPU verification contract is specified in `gno_v73_simt16_megakernel.cu` (`SHA-256: 0da8c120fa8d`).

## Experiment Protocol (H / T / D / C / U)

### H — Falsifiable Hypotheses
- **H1 (`pred_dense_exec_mode=1`)**: Replacing the 60/40 READ/WRITE branch on dense-page hits with SIMT-predicated branchless execution reduces `hot_overwrite` and `mixed_skew` P50 latency by `>= 1.15×` and `>= 1.05×` respectively vs. same-pool `v73_pd0_rv0_b16` with `0` bit-exactness mismatches and `0` sanitizer errors.
- **H2 (`rec_pf_val_all_mode=1`)**: Enabling dual-line write-intent `key_gen + val` prefetch across older checkpoint segments in Phase-A recovery reduces `recover_us` on `massive_sparse` and `mixed_skew` without regressing `hot_overwrite`, with `rec_pf_older_val_lines > 0` on sparse/mixed regimes.
- **H3 (`oa_df_sh_pdelta_v73_multi`)**: Under strict equal-op budget (`460,800` ops/seed), Adaptive Ridge-Leverage Paired-Delta Search recovers the optimal 31-knob configuration on both holdout seeds, beats `co_mm_ts_phys_v73_multi` and `random_1x_multi` on all 3 holdout regimes, and runs with lower optimizer wall time and higher distinct-config coverage than `oa_df_sh_v69_multi`.

### T — Testbed, Sample Size & Stopping Criteria
- **Host**: 2-vCPU x86-64 Linux (AVX-512F/DQ), `gcc -O3 -march=native -Wall -Wextra -Werror`, Python 3.11, `physical_gpu_ready = false`.
- **3-Target Build Matrix**: Native (`-O3 -march=native`), Portable (`-O2 -mno-avx512f -mno-avx512dq`), and ASan+UBSan (`-O1 -g -Dalways_inline= -fsanitize=address,undefined`), each verified across 24 differential runs (`3 regimes × 2 seeds × 2 pd × 2 rv` at `n_ops = 48,000`, `hash_fallback_dispatches == 0`).
- **Holdout Evaluation**: `N = 184,320` ops, `E = 8` checkpoints, 2 unseen seeds (`3601, 3602`) × 7 ABBA repeats = **14 samples/candidate** across 16 candidates and 3 regimes (`672` total cross-kernel checks + `24` Python oracle checks).
- **Equal-Op Search Budget**: `460,800` training ops/seed EXACT for all 4 optimizers (`252` rows logged in `search-v73.csv`).

### D — Results & Verdicts

#### Verification & Correctness
- **3-Target Strict Builds (`-Wall -Wextra -Werror`)**: Native `24/24 PASS`, Portable `24/24 PASS`, ASan+UBSan `24/24 PASS` (`72/72` total, `hash_fallback_dispatches == 0`, `arena_slab_bytes == 397,312` = `388 KiB`).
- **Unit Tests (`tests/test_v73.py`)**: **4/4 OK** (`6.021s`).
- **Formal Verification (`experiments/v73/formal_verify.py`)**: **16/16 invariants `(a)–(p)` PASS** (`12.466s` standalone / `13.051s` in `experiment.py`):
  - `(p.1)`: `5,000` sequences checked (`pred_dense_model_ops = 1,250`, `sparse_fallback_model_ops = 350`, `perm_faults_checked = 60`, `max_undo_cnt = 28 <= 64`, `undo_buf_size = 65`, `max_rx_cnt = 8`, `rx_buf_size = 9`, `neg_controls_caught = 3/3`).
  - `(p.2)`: `26` live v7.3 4-way differential checks (`24` at `9,600` + `2` at `48,000`), `total_pred_dense_ops_on = 14,678`, `total_rec_pf_older_val_lines_on = 15,227`, `0` mismatches.
  - `(p.3)`: `20` seeds checked, `pdelta_budget_ops = 460,800`, `pdelta_knobs_valid_20 = 20`, `pdelta_tie_break_ok = true`, `pdelta_monotone_20 = 20`, `pdelta_clean_recovery_20 = 20`, `pdelta_1spike_recovery_20 = 20`.
- **Holdout Bit-Exactness (`experiment.py`, `46.4s`)**: `cross_kernel_mismatches = 0/672`, `python_oracle_mismatches = 0/24`.
- **Output SHA-256 Prefixes**: `sparse=49f410c94c9c`, `hot=3c41b880daf1`, `skew=c43a29552f54`, `search=0652cb2c25a6` (`252` rows), `cu=0da8c120fa8d`.

#### Holdout Latency Table (`N = 184,320`, `E = 8`, 14 ABBA samples/candidate)

| Candidate | `massive_sparse` P50 (µs) | `hot_overwrite` P50 (µs) | `mixed_skew` P50 (µs) |
| :--- | ---: | ---: | ---: |
| `posix_pipe_criu` | `160,519.31` (1.00×) | `2,907.43` (1.00×) | `32,605.10` (1.00×) |
| `v60` | `10,949.95` (14.66×) | `3,382.97` (0.86×) | `8,059.97` (4.05×) |
| `v72_lbm1_ebm1_b16` (cross-pool) | `8,257.89` (19.44×) | `2,654.72` (1.10×) | `6,700.30` (4.87×) |
| `v73_pd0_rv0_b16` (same-pool base) | `6,622.49` (24.24×) | `2,558.62` (1.14×) | `6,527.88` (4.99×) |
| `v73_pd1_rv0_b16` | `6,062.31` (26.48×) | `2,033.20` (1.43×) | `4,966.55` (6.56×) |
| `v73_pd0_rv1_b16` | `5,575.69` (28.79×) | `2,320.15` (1.25×) | `4,635.60` (7.03×) |
| **`v73_pd1_rv1_b16`** | **`5,242.36` (30.62×)** | **`1,881.36` (1.55×)** | **`4,428.42` (7.36×)** |
| **`search_oa_df_sh_pdelta_v73`** | **`5,223.85` (30.73×)** | **`1,884.65` (1.54×)** | **`4,341.32` (7.51×)** |
| `search_oa_df_sh_v69` | `5,275.94` (30.42×) | `1,873.91` (1.55×) | `4,313.24` (7.56×) |
| `search_co_mm_ts_phys_v73` | `7,611.96` (21.09×) | `3,146.99` (0.92×) | `6,544.69` (4.98×) |
| `search_random_1x` | `7,452.65` (21.54×) | `4,039.72` (0.72×) | `6,900.14` (4.73×) |

#### Policy Search Summary (`460,800` ops/seed EXACT)
- `oa_df_sh_pdelta_v73_multi`: `avg_opt_wall_ms = 3.02 ms`, `avg_distinct_cfgs = 10.0`, 2/2 optimal recovery (`hfn=3 bpol=2 pd=1 rv=1 lbm=1 ebm=1 dp=1 rpf=1 pt=16 lf=70`).
- `oa_df_sh_v69_multi`: `avg_opt_wall_ms = 3.60 ms`, `avg_distinct_cfgs = 8.0`, 2/2 optimal recovery (identical winner via anchored pool index 0).
- `co_mm_ts_phys_v73_multi` (`d = 26`): `avg_opt_wall_ms = 14.31 ms`, `avg_distinct_cfgs = 18.0`, missed `lbm=1` on both seeds.
- `random_1x_multi`: `avg_opt_wall_ms = 0.19 ms`, `avg_distinct_cfgs = 10.0`, sub-optimal on all 3 regimes.

#### Verdicts
- **H1: PASS** — `v73_pd1_rv0_b16` / `v73_pd1_rv1_b16` achieve **`1.26×–1.36×`** over `v73_pd0_rv0_b16` on `hot_overwrite` (`1,881.36 µs`, `IQR = 47.38 µs`, **`1.55×` vs POSIX**, `pred_dense_ops = 173,396`) and **`1.31×–1.47×`** on `mixed_skew` (`4,428.42 µs`, `IQR = 300.03 µs`, **`7.36×` vs POSIX**, `pred_dense_ops = 73,916`).
- **H2: PASS** — `rec_pf_val_all_mode=1` reduces `recover_us` on `massive_sparse` (`1,126.7 / 1,150.8 → 1,092.0 / 1,091.4 µs`, `rec_pf_older_val_lines = 57,085`) and `mixed_skew` (`1,065.5 → 974.9 µs`, `rec_pf_older_val_lines = 30,430`) with zero regression on `hot_overwrite`.
- **H3: PASS (with anchor-tie note)** — `oa_df_sh_pdelta_v73_multi` achieves 2/2 optimal recovery, crushes `co_mm_ts_phys_v73` and `random_1x` across all 3 regimes, and beats `oa_df_sh_v69_multi` on optimizer wall time (`3.02` vs `3.60 ms`) and distinct configs (`10.0` vs `8.0`), tying `oa_df_sh_v69_multi` on final holdout latency because both include the v7.3 default anchor.

### C — Competing Hypotheses & Pre-Experiment Falsified Candidates
Three pre-experiment candidates were prototyped and **rejected** via 12-rep ABBA before committing to v7.3:
1. **Lazy Sparse Write Metadata (`lazy_sparse_meta`)**: Deferring `epoch_bm_marks++` / `max_pg_dirty` / `max_epoch_pg_dirty` to `vec_ckpt_emit` regressed `massive_sparse` (`0.962×` min) and `hot_overwrite` (`0.942×` min) due to `touched_pages` scan overhead at checkpoint time.
2. **Conditional `root_slab` Read Prefetch (`if (fop->op == READ) __builtin_prefetch(...)`)**: Added a second 40%-mispredicting random branch in the sparse exec loop, regressing `massive_sparse` (`0.865×`).
3. **Dual-Sector-BM Eager Read Fast-Skip (`pa->sector_bm[pg] | parent_pa->sector_bm[pg]`)**: Forced unnecessary `parent_pa->sector_bm[pg]` cache fetches and code bloat in `exec_tx_inner_body_impl`, regressing `massive_sparse` (`0.756×`) and `mixed_skew` (`0.854×`).

### U — Measurement Uncertainties & Physical GPU Contract
- **Pool-Boundary Warmup**: `v73_pd0_rv0_b16` immediately follows the cross-pool `v72 -> v73` transition in forward ABBA sweeps, causing elevated `IQR` (`2,978.98 µs` on `massive_sparse`, `1,617.91 µs` on `mixed_skew`) relative to subsequent same-pool v7.3 candidates. On `massive_sparse` (`pred_dense_ops = 0`), the genuine causal gain comes from `rec_pf_val_all_mode=1` (`~1.03×–1.05×` on `recover_us`), not `pred_dense_exec_mode`.
- **Physical GPU Verification**: Real SM80+/SM90+ warp-predicated `__ballot_sync` latency, L1/L2 hit rates, and energy efficiency remain unmeasured (`physical_gpu_ready = false`) until profiled with `ncu` / NVML using `gno_v73_simt16_megakernel.cu`.
