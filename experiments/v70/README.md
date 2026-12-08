# GPU-Native OS v7.0 (`GNO-ROBUST16`)

Stacked on `v6.9` (`GNO-DENSE16`, PR #99). Targets the two largest remaining CPU execution and recovery bottlenecks identified in v6.9 (`exec_us` 59.1%–81.5%, `recover_us` 14.3%–25.2%) while testing a Huber-IRLS robust physical-basis surrogate under the strict equal-op policy search budget (`460,800` ops/seed).

> **Hardware & Scope Disclosure**: All measurements in this directory were executed in a 2-vCPU Linux CPU container (`Intel Xeon 6985P-C`, AVX-512F/DQ, `48 KiB` L1d / `2 MiB` L2 / `504 MiB` L3) with **`physical_gpu_ready = false`**. No physical GPU was available; the CUDA megakernel (`gno_v70_robust16_megakernel.cu`, SHA-256 prefix `4b6e08dc1b78`) is provided with an explicit SM80+/SM90+ NVML/`ncu` profiling contract and was not executed on GPU hardware.

---

## H — Falsifiable Hypotheses

- **H1 (`dense_hot_spec_mode`, `dh1` vs `dh0`)**: Inside `exec_tx_inner_body_impl` with `assume_no_dense == 0` (which structurally guarantees `pa->dense_cnt > 0`), eliding the redundant `a->dense_cnt != 0u` check, flipping `__builtin_expect(di/ds != 0u, dense_hot_c)` to favor the inline dense fast-path, and register-hoisting `dense_epoch_fast_hits` will reduce `exec_us` and total P50 latency on `hot_overwrite` and `mixed_skew` with zero bit-exact mismatches.
- **H2 (`rec_fast_opt_mode`, `rf1` vs `rf0`)**: Setting `arena->touched_cnt = 128u` once before bulk Phase-A recovery replay to enable branchless `pa70_rec_commit_slot_fast`, adding reverse-order dense-hybrid skip-on-hit replay (`dp->dirty_bm`), and hoisting `(a_dbm | p_dbm) == 0ULL` per 64-page block in Phase-B verification (2-page unrolled `flush_rec_vec8`) will reduce `recover_us` and total P50 latency on `massive_sparse` and `mixed_skew` with zero bit-exact mismatches.
- **H3 (`oa_df_sh_rob_v70_multi` vs `oa_df_sh_v69_multi`)**: Under the exact equal-op budget (`460,800` ops/seed), replacing unweighted Stage-1 promotion with a pooled shared-slope Huber-IRLS surrogate (`Psi_phys_v70`, `d = 19`, `N = 24`) plus full-pool surrogate-consensus finalist `f1` will improve holdout latency over `oa_df_sh_v69_multi` by rejecting single-shot Stage-1 CFS scheduling spikes.
- **H0 (Pre-experiment Rejected Hypothesis — Coalesced 16B `ValEpoch`)**: Coalescing `val[32768]` (256 KiB) + `epoch_stamp[32768]` (128 KiB) into a 16B `struct { uint64_t val; uint32_t epoch_stamp; uint32_t _pad; }` (512 KiB) would reduce sparse write cache-line traffic enough to beat Split-SoA end-to-end.

---

## T — Testbed, Verification & Stopping Protocol

- **Host CPU**: 2-vCPU `Intel Xeon 6985P-C` (AVX-512F/DQ, `48 KiB` L1d, `2 MiB` L2, `504 MiB` L3), Linux x86_64, `physical_gpu_ready = false`.
- **Compiler & Strict 3-Target Verification (`-Wall -Wextra -Werror`)**:
  - Native (`gcc -O3 -march=native`): **48/48 bit-exact PASS** (3 regimes × 4 modes × 4 `(dh, rf)` toggles).
  - Portable (`gcc -O2 -mno-avx512f -mno-avx512dq`): **48/48 bit-exact PASS**.
  - ASan+UBSan (`gcc -O1 -g -Dalways_inline= -fsanitize=address,undefined -fno-omit-frame-pointer`): **48/48 bit-exact PASS**, zero sanitizer errors.
- **Formal Verification (`experiments/v70/formal_verify.py`)**: **13/13 invariants `(a)–(m)` PASS** (`5.89s` standalone / `5.802s` in `experiment.py`), including Invariant `(m)` (`5,000` lockstep reset/reverse-replay sequences, `36` live C-kernel differential checks, and Huber-IRLS MM descent / bounded-influence / 10×–100× synthetic spike recovery proofs).
- **Unit Tests (`tests/test_v70.py`)**: **4/4 OK** (`1.206s`).
- **Holdout Benchmark (`experiments/v70/experiment.py`)**: 15 candidates in ABBA order across 3 regimes (`massive_sparse`, `hot_overwrite`, `mixed_skew`), `N = 184,320`, `E = 8`, seeds `{3301, 3302}`, 7 repeats/seed (14 samples/candidate), equal-op search budget `460,800` ops/seed (`19.8s` total).
- **Raw Data Checksums (SHA-256 prefix)**:
  - `measurements-v70-massive_sparse.csv`: `3022e9525493`
  - `measurements-v70-hot_overwrite.csv`: `a648858d5192`
  - `measurements-v70-mixed_skew.csv`: `1ac4eedb20f5`
  - `search-v70.csv` (240 rows): `ff32a79af999`
  - `gno_v70_robust16_megakernel.cu`: `4b6e08dc1b78`
- **Correctness**: `cross_kernel_mismatches = 0/630`, `python_oracle_mismatches = 0/24`.

---

## D — Decisions & Measured Results (`physical_gpu_ready = false`)

### 1. 15-Candidate ABBA Holdout (`N = 184,320`, `E = 8`, 14 samples/cand)

| Regime | `posix_pipe_criu` | `v69_d1_i1_b16` (cross-pool) | `v70_dh0_rf0_b16` (same-pool base) | `v70_dh1_rf0_b16` | `v70_dh0_rf1_b16` | `v70_dh1_rf1_b16` | vs `dh0_rf0` (same-pool) | vs `v69` (cross-pool) | vs POSIX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `massive_sparse` | `127,074.13 µs` | `7,657.13 µs` | `6,251.66 µs` | `5,147.64 µs` | `4,424.54 µs` | **`4,174.37 µs`** | **`1.50×`** | `1.83×` | **`30.44×`** |
| `hot_overwrite` | `2,355.48 µs` | `2,761.30 µs` | `2,684.52 µs` | `2,540.87 µs` | `2,468.24 µs` | **`2,443.97 µs`** | **`1.10×`** | `1.13×` | `0.96×` |
| `mixed_skew` | `29,053.81 µs` | `5,864.49 µs` | `5,591.28 µs` | `4,481.72 µs` | `3,943.37 µs` | **`3,781.34 µs`** | **`1.48×`** | `1.55×` | **`7.68×`** |

- **H1 (`dense_hot_spec_mode`): PASS** — `v70_dh1_rf0_b16` reduced `exec_us` on `hot_overwrite` (`2,204.1 -> 2,109.7 µs`, `dhb = 2,810`) and `mixed_skew` (`3,850.9 -> 2,740.5 µs`, `-28.8%`, `dhb = 1,226`); combined `v70_dh1_rf1_b16` achieved `IQR = 28.18 µs` on `hot_overwrite` and `130.91 µs` on `mixed_skew`.
- **H2 (`rec_fast_opt_mode`): PASS** — `v70_dh0_rf1_b16` cut `recover_us` by `-33.0%` on `massive_sparse` (`1,329.6 -> 891.3 µs`, `rbc = 65,087`, `rdf = 240`) and `-20.7%` on `mixed_skew` (`1,035.9 -> 821.2 µs`, `rbc = 34,728`, `rdf = 99`).
- **H3 (`oa_df_sh_rob_v70_multi`): FAIL (live holdout)** — Despite passing 10/10 synthetic additive spike proofs in Formal Invariant `(m.3)`, `oa_df_sh_rob_v70_multi` (`4.17 ms` wall) trailed `oa_df_sh_v69_multi` (`2.90 ms` wall) on all 3 live holdout regimes:
  - `massive_sparse`: `5,269.17 µs` vs `5,003.09 µs` (`co_mm_ts_phys_v70`: `5,833.19 µs`, `random_1x`: `5,108.44 µs`)
  - `hot_overwrite`: `2,866.33 µs` vs `2,536.74 µs` (`co_mm_ts_phys_v70`: `2,541.18 µs`, `random_1x`: `2,998.05 µs`)
  - `mixed_skew`: `4,534.44 µs` vs `4,181.72 µs` (`co_mm_ts_phys_v70`: `4,443.51 µs`, `random_1x`: `4,844.95 µs`)
- **H0 (Coalesced 16B `ValEpoch` Pre-Experiment Prototype): FAIL (Rejected)** — Controlled ABBA prototype (`N = 184,320`, `seed = 3201`, 7 reps, bit-exact) regressed `massive_sparse` (`5,530.6` vs `5,399.8 µs`, `0.976×`, `rec: 1,096.3 -> 1,145.4 µs`) and `mixed_skew` (`4,211.8` vs `4,120.1 µs`, `0.978×`, `rec: 776.6 -> 808.5 µs`) due to doubling the payload write footprint during recovery replay. Rejected before v7.0 kernel integration.

---

## C — Competing Hypotheses & Failure Analysis

1. **Why H3 (`oa_df_sh_rob_v70_multi`) failed live despite passing `(m.3)`**:
   - `Psi_phys_v70` fits `d = 19` parameters to only `N = 24` Stage-1 observations (`8` configs × `3` regimes = `5` residual degrees of freedom). On the real 25-knob kernel surface, non-additive interactions (e.g., `bpol=2 × hfn=3 × rf=1`) create structured residuals that Huber-IRLS misclassifies as outliers; extrapolating `f1` across the entire 512-config pool then selected `hfn=0, bpol=1, rf=0` on both `seed=3301` and `seed=3302`, whereas `oa_df_sh_v69_multi` stayed within the Stage-1 OA set and hit the exact global optimum on `seed=3301`.
   - **Actionable takeaway for v7.1**: Keep Stage-2 finalists restricted to directly measured Stage-1 candidates (or trust-region neighborhood of Stage-1 winners) and use a lower-dimensional (`d <= 8`) or paired-median Stage-1 screening design rather than 19-parameter full-pool linear extrapolation.
2. **Why `posix_pipe_criu` is slightly faster than `v70_dh1_rf1_b16` on `hot_overwrite` (`2,355.48` vs `2,443.97 µs`, `0.96×`)**:
   - On `hot_overwrite` (100% hot writes to a tiny set of pages), POSIX runs single-threaded directly in L1d with zero thread-pool synchronization, zero TX undo logging, and zero capability-ring IPC overhead. Across realistic sparse (`30.44×`) and skewed (`7.68×`) workloads, `v70_dh1_rf1_b16` dominates decisively while maintaining full transactional rollback and capability isolation.

---

## U — Measurement Uncertainties & Physical GPU Contract

- **Cross-pool scheduling variance**: Running 6 distinct `.so` worker pools (`v60`, `v65`, `v68`, `v69`, `v70`, POSIX) on a 2-vCPU container introduces cross-binary scheduling variance (`IQR` up to `3,457 µs` on `v70_dh0_rf0_b16`). Both same-pool (`v70_dh1_rf1_b16` vs `v70_dh0_rf0_b16`) and cross-binary (`vs v69_d1_i1_b16`) ratios are therefore reported explicitly.
- **Physical GPU Profiling Contract**: When executed on SM80+/SM90+ hardware, lock GPU clocks via NVML (`throttle_reasons == 0`), run paired ABBA against `gno_v69_dense16_megakernel.cu`, and verify `smsp__thread_inst_executed_per_inst_executed.ratio` (dense-hot warp efficiency) and `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum` (branchless `atomicOr` recovery commits).
