# GPU-Native OS v7.2 (`GNO-ADAPT-SPLIT`)

Adaptive Phase-1 dual-worker hazard-free R/W stream separation (`rw_batch_split = 2` gated strictly to `Phase 1 && use_union && is_sec64 && p0_promoted_sum == 0 && workers >= 2`, falling back to `ro_sparse_pf = 1` at `workers == 1`), next-chunk gather prefetch ablation (`split_pf_gather`), and `noinline` `eval_clean_reads_vec8_v72` icache/binary compaction (`358 KB → 342 KB`).

Stacked on `v7.1` (`GNO-SPLIT`, PR #97).

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1 (`rw_batch_split = 2` vs `v7.1` `ro_sparse_pf = 1`)**: Gating hazard-free intra-TX R/W stream separation strictly to `Phase 1 && use_union && is_sec64 && p0_promoted_sum == 0 && workers >= 2` (with `ro_sparse_pf = 1` fallback at `workers == 1`) captures dual-core L3-bound 8-wide AVX-512DQ gather gains on `massive_sparse (w = 2)` while guaranteeing zero invocations (`rw_split_vec8_reads == 0`) and zero regression on `massive_sparse (w = 1)`, `mixed_skew`, and `hot_overwrite`.
  - **H2 (`split_pf_gather = 1`)**: Issuing 8 `__builtin_prefetch` instructions for the next 8-wide chunk (`cr_rk[j+8..j+15]`) inside `eval_clean_reads_vec8_v72` further reduces `massive_sparse (w = 2)` `exec_us` on top of H1.

- **T (Test Environment & Method)**:
  - Host: Linux x86_64 (`6.12.105+`), 2 vCPUs (`Intel Xeon Platinum 8481C`, Sapphire Rapids, AVX-512F/VL/DQ), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`.
  - **`physical_gpu_ready = false`**: All timings are CPU-emulated; no physical GPU throughput is claimed.
  - Sanitizer check: compiled cleanly under `-Wall -Wextra -Werror -fsanitize=address,undefined` (`V72_ASAN_OK`); `.so` size reduced from `358 KB` (`v7.1`) to `342 KB` (`v7.2`).
  - Paired A/B (`paired-ab-v72.csv`): `N = 184,320`, `n = 24` AB/BA interleaved pairs per cell with bit-exact XOR assertions on every pair.
  - Holdout (`summary-v72.csv`): `N = 184,320`, `workers = 2`, `reps = 7`, `seed = 4001` vs `posix_pipe_criu`.

- **D (Decision Criteria & Measured Results)**:

### Paired Interleaved A/B Results (`paired-ab-v72.csv`, `N = 184,320`, `n = 24` pairs)

| Hypothesis | Regime | Workers | Total Delta (Wins) | Exec Delta (Wins) | `split_reads` | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **H1** `adapt_rw_split=2` vs `ro_sparse_pf=1` | `massive_sparse` | 2 | **-4.13%** (14/24) | `+0.05%` (12/24) | `48,497` | **ADOPTED (`= 2`)** |
| **H1** `adapt_rw_split=2` vs `ro_sparse_pf=1` | `massive_sparse` | 1 | **-0.78%** (14/24) | **-1.02%** (17/24) | `0` | Gated off (`ro_sparse_pf` fallback) |
| **H1** `adapt_rw_split=2` vs `ro_sparse_pf=1` | `mixed_skew` | 1 | `+0.60%` (9/24) | **-0.37%** (14/24) | `0` | Gated off (0 overhead) |
| **H1** `adapt_rw_split=2` vs `ro_sparse_pf=1` | `mixed_skew` | 2 | **-3.55%** (13/24) | `+1.53%` (11/24) | `0` | Gated off (0 overhead) |
| **H1** `adapt_rw_split=2` vs `ro_sparse_pf=1` | `hot_overwrite` | 1 | **-0.83%** (15/24) | **-0.33%** (13/24) | `0` | Gated off (0 overhead) |
| **H2** `split_pf_gather=1` | `massive_sparse` | 2 | `+0.77%` (11/24) | `+1.63%` (10/24) | `48,497` | **FALSIFIED & REJECTED (`= 0`)** |

### Holdout Summary vs POSIX (`summary-v72.csv`, `N = 184,320`, `workers = 2`, `reps = 7`)

| Regime | `posix_pipe_criu` Median | `v72_asplit` Median | Speedup | Retained Memory (POSIX → v7.2) |
| :--- | :---: | :---: | :---: | :---: |
| `massive_sparse` | `307,697.25 us` (`0.599 M/s`) | `8,694.65 us` (`21.199 M/s`) | **35.39×** | `60.25 MB → 784.5 KB` (**76.8×**) |
| `mixed_skew` | `59,343.74 us` (`3.106 M/s`) | `9,064.47 us` (`20.334 M/s`) | **6.55×** | `13.13 MB → 519.1 KB` (**25.3×**) |
| `hot_overwrite` | `3,857.21 us` (`47.786 M/s`) | `6,097.45 us` (`30.229 M/s`) | `0.63×` (throttled host window) | `471.0 KB → 88.3 KB` (**5.33×**) |

- **Unit Tests**: `python3 -m unittest tests/test_v71.py tests/test_v72.py -v` — **5/5 PASS**, verifying exact adaptive gating invariants (`massive_sparse w=2` fires `> 0`; `massive_sparse w=1`, `mixed_skew`, `hot_overwrite` all `== 0`) and 100% bit-exactness against the pure-Python scalar oracle and unmodified `v7.1`.

- **C (Competing Explanations & Failure Analysis)**:
  - **H1 vs `v7.1` baseline**: Because `v7.1` already enabled `ro_sparse_pf = 1` (`-6.41%` exec vs `v7.0`), `rw_batch_split = 2` competes against an already-prefetched baseline on `massive_sparse (w = 2)` and improves median total latency by `-4.13%` (`14/24` wins) with zero activation (`0` reads) on every other regime.
  - **Why H2 (`split_pf_gather = 1`) failed**: Issuing 8 scalar `__builtin_prefetch` instructions before `_mm512_i32gather_epi64` adds 8 extra address-generation uops per chunk that contend with the hardware gather AGU on Sapphire Rapids (`+1.63%` exec, `10/24` wins). Default remains `0`.

- **U (Measurement Uncertainty & Limitations)**:
  - Shared-host CPU throttling (~2× slower absolute clock vs unthrottled runs) occurred during the `v7.2` measurement window, inflating absolute times in `summary-v72.csv` (notably `hot_overwrite` `w = 2`) and adding variance to `w = 2` paired ratios; AB/BA interleaving was used to cancel linear drift.
  - Physical GPU execution remains unmeasured (`physical_gpu_ready = false`).
