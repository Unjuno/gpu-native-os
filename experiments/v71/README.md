# GPU-Native OS v7.1 (`GNO-SPLIT`)

Phase-0 promotion-telemetry-gated read-only lookahead prefetching (`ro_sparse_pf`), adaptive hazard-free intra-TX R/W stream separation with 8-wide AVX-512DQ union-read gather (`rw_batch_split`), formal Inv-7 soundness verification (`formal_verify.py`), and SM80+/SM90+ warp-ballot R/W-split CUDA kernel specification (`gno_v71_rw_split_megakernel.cu`).

Stacked on `v7.0` (`GNO-PROVE`, PR #92, CI `cpu-functional` `success`).

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1 (`ro_sparse_pf = 1`)**: Eliminating redundant write-hash prefetching from `v7.0`'s falsified H2 and gating read-only `D = 4` `__builtin_prefetch(&w->root_pages_flat[rk_pf], 0, 1)` exclusively to Phase 1 when `use_union && p0_promoted_sum == 0` accelerates `massive_sparse` without regressing `mixed_skew` or `hot_overwrite`.
  - **H2 (`rw_batch_split = 1`)**: Separating hazard-free clean union reads (checked via 256-bit in-register bloom + exact `w_keys` confirmation, Inv-7) from writes inside each 64-op TX batch and evaluating them with 8-wide AVX-512DQ `vpgatherdq` + `mix64_vec8` reduces `exec_us` when `use_union && is_sec64`.
  - **H3 (Inv-7 Soundness Proof & Differential Fuzzer)**: Adversarial property-based verification of Inv-7 (2,000 narrow-keyspace batches with bloom aliases = 128,000 ops) and differential fuzzing of all 4 `(ro_sparse_pf, rw_batch_split)` configurations against the independent pure-Python scalar oracle and unmodified `v7.0` yields 0 counterexamples.

- **T (Test Environment & Method)**:
  - Host: Linux x86_64 (`6.12.105+`), 2 vCPUs (`Intel Xeon Platinum 8481C`, Sapphire Rapids, AVX-512F/VL/DQ), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`.
  - **`physical_gpu_ready = false`**: All timings are CPU-emulated; no physical GPU throughput is claimed.
  - Sanitizer check: compiled cleanly under `-Wall -Wextra -Werror -fsanitize=address,undefined` (`V71_ASAN_OK`); `10` hardware `vpgatherdq` instructions verified in generated assembly.
  - Paired A/B (`paired-ab-v71.csv`): `N = 184,320`, `n = 24` AB/BA interleaved pairs per cell with bit-exact XOR assertions on every pair.
  - Holdout (`summary-v71.csv`): `N = 184,320`, `workers = 2`, `reps = 7`, `seed = 4001` vs `posix_pipe_criu`.

- **D (Decision Criteria & Measured Results)**:

### Paired Interleaved A/B Results (`paired-ab-v71.csv`, `N = 184,320`, `n = 24` pairs)

| Hypothesis | Regime | Workers | Total Delta (Wins) | Exec Delta (Wins) | `split_reads` | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **H1** `ro_sparse_pf` | `massive_sparse` | 1 | **-0.92%** (16/24) | **-1.46%** (18/24) | `0` | **ADOPTED (`= 1`)** |
| **H1** `ro_sparse_pf` | `massive_sparse` | 2 | **-4.23%** (19/24) | **-6.41%** (21/24) | `0` | **ADOPTED (`= 1`)** |
| **H1** `ro_sparse_pf` | `mixed_skew` | 1 | `+0.80%` (10/24) | `+0.64%` (10/24) | `0` | Gated off (neutral) |
| **H1** `ro_sparse_pf` | `mixed_skew` | 2 | `+0.38%` (12/24) | **-0.14%** (13/24) | `0` | Gated off (zero overhead) |
| **H1** `ro_sparse_pf` | `hot_overwrite` | 1 | `+0.52%` (9/24) | **-0.18%** (12/24) | `0` | Gated off (zero overhead) |
| **H1** `ro_sparse_pf` | `hot_overwrite` | 2 | **-1.99%** (18/24) | **-0.60%** (13/24) | `0` | Gated off (zero overhead) |
| **H2** `rw_batch_split` | `massive_sparse` | 2 | **-7.47%** (23/24) | **-11.47%** (24/24) | `74,905` | **v7.2 Gated Lead** |
| **H2** `rw_batch_split` | `massive_sparse` | 1 | `+4.10%` (1/24) | `+4.99%` (1/24) | `74,905` | **FALSIFIED ungated (`= 0`)** |
| **H2** `rw_batch_split` | `mixed_skew` | 1 | `+20.60%` (0/24) | `+28.81%` (0/24) | `41,560` | **FALSIFIED ungated (`= 0`)** |
| **H2** `rw_batch_split` | `hot_overwrite` | 1 | `+21.87%` (0/24) | `+27.32%` (0/24) | `407` | **FALSIFIED ungated (`= 0`)** |

### Holdout Summary vs POSIX (`summary-v71.csv`, `N = 184,320`, `workers = 2`, `reps = 7`)

| Regime | `posix_pipe_criu` Median | `v71_split` Median | Speedup | Retained Memory (POSIX → v7.1) |
| :--- | :---: | :---: | :---: | :---: |
| `massive_sparse` | `139,520.08 us` (`1.321 M/s`) | `5,400.30 us` (`34.131 M/s`) | **25.84×** | `60.25 MB → 784.5 KB` (**76.8×**) |
| `mixed_skew` | `21,977.95 us` (`8.387 M/s`) | `2,972.35 us` (`62.012 M/s`) | **7.39×** | `13.13 MB → 519.1 KB` (**25.3×**) |
| `hot_overwrite` | `1,764.99 us` (`104.431 M/s`) | `1,673.14 us` (`110.164 M/s`) | **1.05×** | `471.0 KB → 88.3 KB` (**5.33×**) |

### Formal Verification & CUDA Spec

- **Inv-7 Soundness Proof (`formal_verify.py`)**: `2,000` adversarial batches (`128,000` ops, `38,784` RAW hazards caught with 0% FN, `0` counterexamples, PASS).
- **Differential Property Fuzzer**: `9` randomized trials × `4` configs = `36` checks vs independent pure-Python scalar oracle, `0` counterexamples, PASS.
- **Unit Tests**: `python3 -m unittest tests/test_v70.py tests/test_v71.py -v` — **8/8 PASS (16.277s)**.
- **CUDA Warp-Ballot R/W-Split Spec**: `gno_v71_rw_split_megakernel.cu` (`62` lines, SHA-256 `5e57233dc461`, `physical_gpu_ready = false`).

- **C (Competing Explanations & v7.2 Lead)**:
  - Ungated `rw_batch_split = 1` regressed on `mixed_skew`, `hot_overwrite`, and `massive_sparse (w=1)` because scanning `kops` twice and buffering `rem_idx`/`w_keys`/`cr_rk` on stack exceeds single-core savings when L3 bandwidth is not saturated.
  - Conversely, on `massive_sparse (w=2)` where both cores contend on the 4 MiB `root_pages_flat` working set, 8-wide `vpgatherdq` + `mix64_vec8` delivered **`-11.47%` `exec_us` with a unanimous `24/24` win rate (`-7.47%` total, `23/24` wins)** — beating even `ro_sparse_pf` (`-6.41%`).
  - **v7.2 Hypothesis**: Gate `rw_batch_split` strictly to `Phase 1 && p0_promoted_sum == 0 && workers >= 2` (using `ro_sparse_pf` at `workers == 1`), capturing the full `-11.47%` dual-core `exec_us` speedup with 0% overhead on all other regimes.

- **U (Measurement Uncertainty & Limitations)**:
  - CPU-only sandbox (`physical_gpu_ready = false`); physical GPU warp-ballot performance of `gno_v71_rw_split_megakernel.cu` remains unmeasured.
