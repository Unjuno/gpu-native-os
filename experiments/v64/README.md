# GPU-Native OS v6.4 (`GNO-ADAPT`): Overflow-Gated Adaptive B8, Specialized IPC Consumer, Dense-Free TX Split & `DF-SH` vs `CO-MM-TS`

> **Hardware Scope Disclosure**: All runtime measurements in this directory were collected on a 2-vCPU Intel Xeon Platinum 8481C Linux container sandbox (48 KiB L1d, 2 MiB L2, 105 MiB L3, AVX-512F/DQ/VL; **`physical_gpu_ready = false`**). `gno_v64_adapt_megakernel.cu` is an emitted SM80+/SM90+ CUDA/PTX kernel artifact (`SHA-256: e36f2429abd8`) with an explicit `ncu` + NVML profiling contract; **no physical GPU latency, throughput, or energy numbers are claimed or extrapolated here**.

---

## 1. Falsifiable Hypotheses (**H**)

- **H1 (Specialized IPC Consumer + Dense-Free TX Split + 64B-Padded Atomics)**: Hoisting `(fgran, sb8, sq, hfn_c)` out of the Phase-1 IPC ring loop (`ipc_consume_sector64_impl` / `ipc_consume_line128_impl`), splitting `exec_tx_inner_impl` on `pa->dense_cnt == 0` (with safe mid-TX promotion bailout), specializing `b8_p4` vs `b8_p8` parent probing, and 64B-aligning hot atomics in `V64Shared` reduces P50 latency vs `v63_fib_high_off` under identical `B4, hfn=3, pf=0` settings while maintaining `0` mismatches vs POSIX and the Python oracle.
- **H2 (Overflow-Gated Adaptive B8)**: Replacing v6.3's broken `avg_active < 640 && lf >= 75` gate with Phase-0 overflow-density gating (`avg_ovf >= b8_ovf_thresh`, default `32`) separates `hot_overwrite` (`b8_gate_triggered = 0`, stays on 64B `B4`) from `massive_sparse` and `mixed_skew` (`b8_gate_triggered = 30`, switches to 128B AVX2 `B8`), reducing bucket overflows by `>70%`.
- **H3 (`DF-SH` Full-Fidelity 7-Dim D-Optimal Halving vs `CO-MM-TS` / `MF-CO-SH v2` / `Random 1x`)**: At strict equal-op budget (`432,000` training ops/seed), 7-dim physical-knob full-fidelity halving (`df_sh_v64_multi`: `7×2×24,000 + 2×2×24,000`) outperforms multi-fidelity `mf_co_sh_v2_multi` and matches full-dimensional `co_mm_ts_multi` (`d = 42`) and `random_1x_multi`.
- **H4 (Formal Invariant (g))**: Pure-Python verification proves cross-mode `parent(B4, shift_p)` + `child(B8, shift_c)` read/write/undo/recovery bisimulation (with shift-aliasing negative control), exhaustive 5,140-case overflow-gate monotonicity & zero-false-trigger safety, and 20 live `GnoV64NativeKernel` differential checks in `< 5s`.

---

## 2. Testbed & Experimental Protocol (**T**)

- **Environment**: 2-vCPU Intel Xeon Platinum 8481C, `gcc` `-O3 -march=native -Wall -Wextra -Werror -pthread` (plus verified portable `-O2 -mno-avx512f -mno-avx512dq` and `-O1 -g -fsanitize=address,undefined` builds; **48/48 ASan+UBSan bit-exact checks PASS**). `physical_gpu_ready = false`.
- **Workload**: 15 ASIDs, 8 checkpoints (`E = 8`), `N = 184,320` ops/run across 3 unseen holdout regimes (`massive_sparse`, `hot_overwrite`, `mixed_skew`), 2 seeds (`3101, 3102`) × 7 ABBA-interleaved repeats = **14 samples per candidate per regime** (`546` cross-kernel checks + `18` Python oracle checks).
- **Equal-Op Search Budget**: Exactly **`432,000` training ops/seed** (`train_regimes = {0, 2}`, `train_seed = seed + 100`) across all 4 methods (`df_sh_v64_multi`, `mf_co_sh_v2_multi`, `co_mm_ts_multi`, `random_1x_multi`).
- **Artifacts & Checksums (SHA-256 prefix)**:
  - `measurements-v64-massive_sparse.csv`: `e010ef801858`
  - `measurements-v64-hot_overwrite.csv`: `b1b67b4a34b8`
  - `measurements-v64-mixed_skew.csv`: `0acc649fcff6`
  - `search-v64.csv` (176 rows): `64617bfb5cfb`
  - `gno_v64_adapt_megakernel.cu`: `e36f2429abd8`

---

## 3. Decision Criteria & Measured Results (**D**)

- **Correctness**: `cross_kernel_mismatches = 0/546`, `python_oracle_mismatches = 0/18`, `formal_verify = PASS (4.135s)`, `tests/test_v64.py = 4/4 OK (4.486s)`.

### Holdout P50 Latency (`N = 184,320`, `E = 8`, 14 interleaved samples/cand, `physical_gpu_ready = false`)

| Candidate | `massive_sparse` P50 (µs) | vs v6.0 / v6.3-off / POSIX | IPC (µs) | Ov / B8G | `hot_overwrite` P50 (µs) | `mixed_skew` P50 (µs) | vs v6.0 / v6.3-off / POSIX | Ov / B8G |
|---|---:|---|---:|---|---:|---:|---|---|
| `posix_pipe_criu` | `115,875.10` | `0.04× / 0.03× / 1.00×` | `1358.0` | `0 / 0` | `3,724.26` | `29,128.80` | `0.13× / 0.11× / 1.00×` | `0 / 0` |
| `v60_spec_b4_adapt_lf70` | `4,557.97` | `1.00× / 0.80× / 25.42×` | `511.0` | `8,691 / 0` | `1,829.97` | `3,765.46` | `1.00× / 0.83× / 7.74×` | `4,274 / 0` |
| `v62_gt_adapt_g64_pf8` | `4,269.46` | `1.07× / 0.86× / 27.14×` | `455.0` | `8,691 / 0` | `1,706.69` | `3,668.31` | `1.03× / 0.85× / 7.94×` | `4,274 / 0` |
| `v63_fib_high_adapt` (`pf=2`) | `4,090.65` | `1.11× / 0.89× / 28.33×` | `450.7` | `8,460 / 0` | `1,643.32` | `3,506.35` | `1.07× / 0.89× / 8.31×` | `4,115 / 0` |
| `v63_fib_high_off` (`pf=0, B4`) | `3,650.58` | `1.25× / 1.00× / 31.74×` | `442.3` | `8,460 / 0` | `1,620.05` | `3,121.37` | `1.21× / 1.00× / 9.33×` | `4,115 / 0` |
| `v64_adapt_b8_t32` (`lf=70`) | `3,665.25` | `1.24× / 1.00× / 31.61×` | `407.7` | `2,206 / 30` | `1,666.27` | `3,290.86` | `1.14× / 0.95× / 8.85×` | `1,129 / 30` |
| `v64_adapt_b8_lf55` (`lf=55`) | `3,298.51` | `1.38× / 1.11× / 35.13×` | `367.7` | `1,416 / 30` | **`1,582.69`** | `3,039.95` | `1.24× / 1.03× / 9.58×` | `761 / 30` |
| **`v64_force_b4_pf0`** | **`3,097.04`** | **`1.47× / 1.18× / 37.41×`** | **`373.6`** | `8,460 / 0` | **`1,585.45`** | **`2,963.13`** | **`1.27× / 1.05× / 9.83×`** | `4,115 / 0` |
| **`v64_force_b8_pf0`** | **`3,050.49`** | **`1.49× / 1.20× / 37.99×`** | **`353.5`** | **`1,607 / 0`** | `1,637.61` | **`2,895.92`** | **`1.30× / 1.08× / 10.06×`** | **`784 / 0`** |
| `search_df_sh_v64` (432k) | `4,196.39` | `1.09× / 0.87× / 27.61×` | `542.1` | `3,046 / 15` | `1,688.26` | `3,480.99` | `1.08× / 0.90× / 8.37×` | `2,568 / 0` |
| `search_mf_co_sh_v2` (432k) | `3,467.73` | `1.31× / 1.05× / 33.42×` | `456.9` | `1,288 / 0` | `1,921.93` | `3,246.39` | `1.16× / 0.96× / 8.97×` | `615 / 0` |
| **`search_co_mm_ts` (432k)** | **`3,298.03`** | **`1.38× / 1.11× / 35.13×`** | `416.8` | `3,838 / 15` | **`1,579.90`** | **`2,981.29`** | **`1.26× / 1.05× / 9.77×`** | `1,949 / 15` |
| `search_random_1x` (432k) | `3,775.94` | `1.21× / 0.97× / 30.69×` | `417.1` | `6,626 / 0` | **`1,557.27`** | `3,099.31` | `1.21× / 1.01× / 9.40×` | `3,324 / 0` |

### Hypothesis Verdicts

- **H1 — PASS**: Under identical `B4, hfn=3, pf=0, lf=70` settings, `v64_force_b4_pf0` beats `v63_fib_high_off` across all 3 regimes: **`1.18×`** on `massive_sparse` (`3,097.04` vs `3,650.58 µs`; `ipc_us` `-15.5%`, `exec_us` `-17.4%`), `1.02×` on `hot_overwrite`, and `1.05×` on `mixed_skew` (`ipc_us` `-14.7%`). `v64_force_b8_pf0` reaches **`3,050.49 µs` (`1.20×` v6.3-off, `37.99×` POSIX)** on `massive_sparse` and **`2,895.92 µs` (`1.08×` v6.3-off, `10.06×` POSIX)** on `mixed_skew`.
- **H2 — PARTIAL PASS**: The overflow gate separates regimes cleanly (`b8g = 30/30` on `massive_sparse` & `mixed_skew`, `0/30` on `hot_overwrite`) and `v64_adapt_b8_lf55` beats `v63_fib_high_off` on all 3 regimes (`1.11× / 1.02× / 1.03×`, `-83.3%` overflows). However, at `lf=70`, `v64_adapt_b8_t32` trails `v64_force_b8_pf0` (`3,665.25` vs `3,050.49 µs`) due to HWM slab zeroing on `B4 <-> B8` mode transitions (`C1` below).
- **H3 — FAIL (Honest Negative Finding for 7-Dim `DF-SH`; Strong Win for Full-Dim `CO-MM-TS`)**: `search_df_sh_v64` (`4,196.39 / 1,688.26 / 3,480.99 µs`) lost to `search_co_mm_ts` (`3,298.03 / 1,579.90 / 2,981.29 µs`, `IQR = 95.54 µs`) because omitting `filter_gran` from the 7-dim physical basis caused D-optimal selection to pick `gran=1 (LINE128)` non-fastpath configs on both seeds (`C2` below).
- **H4 — PASS**: All 7 formal invariants pass in `4.135s` (`200` cross-mode bisimulation traces + negative control caught, `5,140` exhaustive overflow-gate cases, `20` live C-kernel differential checks).

---

## 4. Competing Hypotheses & Negative Findings (**C**)

1. **Mode-Flip HWM Zeroing Cost in `v64_adapt_b8_t32`**: When `adaptive_b8_mode = 2` alternates a persistent worker arena between `B4` (interleaved candidates or Phase 0) and `B8` (Phase 1 / Recovery), `pa64_reset` must zero `slab_hwm_bytes` (`~256–512 KiB`) for union safety, adding `~300–500 µs` overhead vs steady-state `v64_force_b8_pf0` (`0` mode flips). Maintaining a dedicated `B8` worker slab or gating mode flips with hysteresis is a clean next-cycle optimization.
2. **Feature-Omission Blind Spot in Compressed-Basis `DF-SH`**: Dropping `filter_gran` from `Phi_phys_v64` blinded `df_sh_v64_multi` to the `SECTOR64` IPC/exec fastpath, whereas full-space hierarchical Bayesian `CO-MM-TS` (`d = 42`) retained all 15 knobs and won `massive_sparse` (`3,298.03 µs`) and `mixed_skew` (`2,981.29 µs`) across all search methods at equal `432,000`-op budget.

---

## 5. Uncertainties & Physical GPU Profiling Contract (**U**)

- **Hardware Scope**: `physical_gpu_ready = false` in this sandbox. `gno_v64_adapt_megakernel.cu` (`gno_v64_fib_high` + templated `<bool SenderIsB8>` warp-coalesced 64-word IPC slice consumer + `REDUX.SYNC.XOR`) has not been compiled with `nvcc` or executed on physical SM80+/SM90+ hardware.
- **Reproducibility**:
  ```bash
  PYTHONPATH=. python3 experiments/v64/formal_verify.py
  PYTHONPATH=. python3 -m unittest -v tests/test_v64.py
  PYTHONPATH=. python3 experiments/v64/experiment.py
  ```
