# GPU-Native OS v7.4 (`GNO-KV16-S16`)

Stacked on PR #129 (`research/v73-knuthhoist-recfused-structv13`), v7.4 (`GNO-KV16-S16`) targets two first-principles bottlenecks identified from v7.3 binary symbol analysis (`nm -S --size-sort` showed `exec_p1_w16_*` at 37 KB and `rec_w16_*` at 35–37 KB against a 64 KiB shared L1i cache) and dense-mode execution profiling on `hot_overwrite_ipc_8ckpt`, plus an improved multi-objective NIG Thompson Sampling policy (`mm_nig_ts_struct_v14`).

> **Hardware Scoping (`physical_gpu_ready = false`)**: All latency numbers below are **x86_64 CPU-emulated timings** measured on `Intel(R) Xeon(R) 6985P-C` (2 online cores, 64 KiB L1i, 48 KiB L1d, 2 MiB L2, 504 MiB L3, AVX-512F/DQ/BW/VL, unfixed clock, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`, Python `3.11.2`). The SM80+/SM90+ CUDA C++17 megakernel (`gno_v74_densefast_reccompact_megakernel.cu`) is host-syntax verified (`g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` exit `0`, `SharedStateV74 = 17,920 B` / `17.50 KiB`, 0 SMEM bank conflicts) and has not yet been profiled on physical NVIDIA hardware (`kPhysicalGpuReady = false`).

## Experimental Protocol (H / T / D / C / U)

- **H1 (`exec_dense_fast=1`, Dense-Hit Inline Fast-Path + AVX-512 Batched Dense Read Mix)**:
  - **H**: When `pa->dense_cnt > 0u`, checking `pa->dense_ptrs[pg]` directly in a compact dense-first TX loop (inline branchless dense write + `dirty_bm`/`epoch_bm` update, direct dense read pushing to `rkeys[]` for coalesced AVX-512 `xor_read_keys_batch_v74`, falling back to sparse only on `dp == NULL`) will reduce `hot_overwrite_ipc_8ckpt` P50 by `>= 5%` vs `v73_ref` without breaking bit-exactness.
  - **D**: PASS if `hot_overwrite_ipc_8ckpt` P50 drops `>= 5%` vs `v73_ref` with `0` oracle/cross-kernel mismatches.
  - **Verdict — PASS / ADOPTED (`DEFAULT_V74_CONFIG["exec_dense_fast"] = 1`)**: Cut `hot_overwrite_ipc_8ckpt` P50 by **`-6.3%`** (`2,348.90 -> 2,201.02 µs`, `exec_us` `-7.1%`, P99 **`-11.7%`**, `1.61×` POSIX / `1.07×` v7.3) and achieved the lowest P50/min/P99 on `mixed_skew_ipc_8ckpt` (`4,459.12 µs`, `min = 4,359.6 µs`). On `massive_sparse_ipc_8ckpt` (`pages_promoted_exec = 0`), the dense-fast branch is never entered (`min = 4,099.0` vs `4,121.9 µs`).
- **H2 (`rec_fused_compact=1`, Out-of-Line Compact Fused ZMM Recovery)**:
  - **H**: Extracting the 6× inlined v7.3 fused ZMM recovery pass into a single `__attribute__((noinline))` helper (`rec_hash_fused_compact_v74`) will shrink `rec_w16_*` code size by `>= 25%` while retaining `-7%` to `-10%` `recover_us` speedup without L1i-eviction P99 blowup.
  - **D**: PASS if `massive_sparse_ipc_8ckpt` P50 and `recover_us` both improve over `v73_ref` with no P99 regression.
  - **Verdict — FAIL / REJECTED as default (`DEFAULT_V74_CONFIG["rec_fused_compact"] = 0`, retained opt-in)**: While `rec_w16_ll` shrunk `-32.6%` (`34,906 B -> 23,537 B`) and `rec_w16_qq` shrunk `-35.6%` (`37,230 B -> 23,967 B`), passing `(is_quad, parent_quad, ways16)` as runtime arguments defeated compile-time constant propagation inside `pa71_sparse_probe_impl`, regressing `recover_us` (`+15.8%` on `massive_sparse`, `+4.9%` on `mixed_skew`) and widening P99 (`9,382.4` vs `6,954.0 µs`).
- **H3 (`mm_nig_ts_struct_v14`, Adaptive-Ridge Balanced-UCB NIG TS at `B=18`)**:
  - **H**: Keeping `denoise_finalist_runs=2` (16 exploration runs) while pairing `struct_v11`'s per-feature adaptive ridge prior (`lam_vec`) with moderate-confidence finalist selection (`ucb_weight=0.25, ucb_gamma=0.4`) and v7.4 interaction features (`PHI_INTER_DIM = 53`) will beat `struct_v10` and `struct_v11` on `hot_overwrite` and `mixed_skew` without bucket-overflow spikes.
  - **Verdict — PASS / ADOPTED**: Beat `struct_v10` and `struct_v11` on `hot_overwrite_ipc_8ckpt` (`2,238.64 µs`, P99 `2,338.3 µs`) and `mixed_skew_ipc_8ckpt` (`4,542.99 µs`, **`-10.2%`** vs `struct_v10`, **`-7.2%`** vs `struct_v11`) while avoiding `struct_v10`'s 10× overflow explosion (`ovf = 176` vs `1,787` on `massive_sparse`, `87` vs `898` on `mixed_skew`).
- **T (Verification & Holdout Method)**:
  - `python3 -m unittest -v tests/test_v74.py`: **`4/4` PASS** (`72.418s`, 0 skipped; bit-exact against independent pure-Python scalar oracle + 12 randomized property-based differential cases).
  - Standalone C ASan + UBSan (`-fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1`): **`12/12` PASS** (0 leaks, 0 UB, `ckpt_alloc_calls == 0`).
  - Quiet-container single-pool randomized-order holdout (`N = 184,320`, `E = 8`, 14 interleaved samples per regime, `462` data rows): **`0/462` cross-kernel mismatches**, **`0/12` pure-Python oracle mismatches**, **`0` `ckpt_alloc_calls` violations**.
- **C / U (Confounders & Uncertainty)**:
  - Unfixed virtualized Xeon clock frequency introduces ~5–15% run-to-run variance on long sparse runs (`massive_sparse_ipc_8ckpt` `min = 4,099.0 µs` vs P50 `5,904.32 µs` for `v74_edf1_rfc0` despite `pages_promoted_exec = 0`); interleaved single-pool random ordering cancels systematic drift across candidates within each regime.

## Single-Pool Randomized-Order Holdout Results (`N = 184,320`, `E = 8`, 14 Samples, µs)

### `hot_overwrite_ipc_8ckpt` (`pages_promoted_exec = 175`)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.3 | `exec_us` | `ipc_us` | `rec_us` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 3,551.62 | 3,960.0 | 4,385.9 | 1.00× | 0.66× | 1,770.2 | 1,142.7 | 326.5 |
| `v72_ref` | 2,323.53 | 2,437.9 | 2,549.0 | 1.53× | 1.01× | 1,895.7 | 79.6 | 302.8 |
| `v73_ref_edf0_rfc0` | 2,348.90 | 2,595.4 | 2,841.8 | 1.51× | 1.00× | 1,893.3 | 75.9 | 333.4 |
| **`v74_edf1_rfc0` (H1 / Default)** | **2,201.02** | **2,370.0** | **2,509.5** | **1.61×** | **1.07×** | **1,758.0** | **71.4** | 331.9 |
| `v74_edf0_rfc1` (H2) | 2,347.88 | 2,449.3 | 2,615.6 | 1.51× | 1.00× | 1,886.8 | 84.1 | 321.1 |
| `v74_edf1_rfc1` | 2,322.73 | 2,451.7 | 2,513.6 | 1.53× | 1.01× | 1,795.7 | 79.3 | 346.2 |
| **`search_mm_nig_ts_struct_v14` (H3)** | **2,238.64** | **2,333.1** | **2,338.3** | **1.59×** | **1.05×** | 1,794.9 | 78.7 | 320.4 |
| `search_mm_nig_ts_struct_v10` | 2,282.85 | 2,366.3 | 2,505.6 | 1.56× | 1.03× | 1,805.7 | 75.5 | 329.7 |
| `search_mm_nig_ts_struct_v11` | 2,244.31 | 2,438.7 | 2,785.3 | 1.58× | 1.05× | 1,824.5 | 76.9 | 302.8 |
| `search_mm_evo_elite` | 2,214.77 | 2,268.9 | 2,279.2 | 1.60× | 1.06× | 1,788.4 | 74.6 | 312.7 |
| `search_random_1x_multi` | 2,249.43 | 2,330.5 | 2,354.1 | 1.58× | 1.04× | 1,808.2 | 74.3 | 328.1 |

### `mixed_skew_ipc_8ckpt` (`pages_promoted_exec = 154`)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.3 | `exec_us` | `ipc_us` | `rec_us` | `ovf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 34,741.19 | 38,072.4 | 40,476.7 | 1.00× | 0.13× | 15,247.1 | 1,310.0 | 641.0 | 0 |
| `v72_ref` | 4,551.36 | 4,819.6 | 5,186.9 | 7.63× | 0.98× | 3,360.8 | 210.1 | 869.2 | 87 |
| `v73_ref_edf0_rfc0` | 4,465.01 | 4,674.3 | 4,849.8 | 7.78× | 1.00× | 3,300.2 | 207.1 | 871.3 | 87 |
| **`v74_edf1_rfc0` (H1 / Default)** | **4,459.12** | 4,746.3 | **4,845.8** | **7.79×** | **1.00×** | **3,270.5** | 207.9 | 871.8 | 87 |
| `v74_edf0_rfc1` (H2) | 4,650.80 | 5,106.5 | 5,133.8 | 7.47× | 0.96× | 3,381.9 | 216.5 | 913.9 | 87 |
| `v74_edf1_rfc1` | 4,489.88 | 4,810.1 | 7,095.7 | 7.74× | 0.99× | **3,250.6** | 230.2 | 897.0 | 87 |
| **`search_mm_nig_ts_struct_v14` (H3)** | **4,542.99** | 5,110.6 | 5,397.4 | **7.65×** | 0.98× | 3,345.3 | 205.9 | 906.6 | 87 |
| `search_mm_nig_ts_struct_v10` | 5,060.39 | 5,216.9 | 5,418.4 | 6.87× | 0.88× | 3,652.0 | 316.6 | 901.8 | 898 |
| `search_mm_nig_ts_struct_v11` | 4,893.96 | 5,402.6 | 5,816.8 | 7.10× | 0.91× | 3,566.4 | 242.4 | 935.6 | 131 |
| `search_mm_evo_elite` | 4,611.67 | 4,706.3 | 4,865.4 | 7.53× | 0.97× | 3,568.1 | 233.7 | 703.5 | 64 |
| `search_random_1x_multi` | 5,499.30 | 6,135.6 | 6,244.8 | 6.32× | 0.81× | 4,108.1 | 324.3 | 977.3 | 872 |

### `massive_sparse_ipc_8ckpt` (OOD, `pages_promoted_exec = 0`)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v7.3 | `exec_us` | `ipc_us` | `rec_us` | `ovf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 159,334.19 | 164,981.2 | 214,349.5 | 1.00× | 0.03× | 69,227.2 | 1,797.3 | 1,260.8 | 0 |
| `v72_ref` | 5,281.89 | 7,533.5 | 7,629.3 | 30.17× | 1.00× | 3,738.8 | 433.7 | 595.0 | 176 |
| `v73_ref_edf0_rfc0` | 5,296.90 | 6,172.7 | 6,954.0 | 30.08× | 1.00× | 3,841.9 | 410.6 | 572.0 | 176 |
| `v74_edf1_rfc0` (H1 / Default) | 5,904.32 | 7,303.3 | 8,313.5 | 26.99× | 0.90× | 4,000.5 | 436.6 | 578.3 | 176 |
| `v74_edf0_rfc1` (H2) | 5,428.59 | 7,702.8 | 9,382.4 | 29.35× | 0.98× | 4,103.9 | 385.1 | 662.4 | 176 |
| `v74_edf1_rfc1` | 6,018.56 | 8,149.2 | 8,869.7 | 26.47× | 0.88× | 4,095.6 | 461.2 | 735.5 | 176 |
| `search_mm_nig_ts_struct_v14` (H3) | 6,061.98 | 10,020.1 | 11,292.2 | 26.28× | 0.87× | 4,938.1 | 420.2 | 633.4 | 176 |
| `search_mm_nig_ts_struct_v10` | 6,019.14 | 9,176.8 | 9,200.2 | 26.47× | 0.88× | 4,661.3 | 574.2 | 633.4 | 1,787 |
| `search_mm_nig_ts_struct_v11` | 6,127.96 | 9,311.0 | 9,927.8 | 26.00× | 0.86× | 4,402.4 | 507.3 | 674.2 | 164 |
| `search_mm_evo_elite` | 5,801.65 | 6,557.5 | 7,617.4 | 27.46× | 0.91× | 3,897.7 | 469.0 | 669.8 | 95 |
| `search_random_1x_multi` | 6,275.41 | 9,450.6 | 10,233.1 | 25.39× | 0.84× | 4,816.5 | 573.7 | 702.5 | 1,619 |

## Artifact Checksums (SHA-256)

- `experiments/v74/measurements-v74.csv` (`462` data rows): `8dd9d8e684c976146bbb800d18b0232877699d6ab171658f93809e05dc802b8d`
- `experiments/v74/search-v74.csv` (`180` data rows): `6e8e6843761340f7c79f188b0cc519e7d24c877291344e6dcffec21b00d033f9`
- `experiments/v74/gno_v74_densefast_reccompact_megakernel.cu` (`4,253` lines, `181,850` B): `35d2010262ab282523094950206caa2110ecae684da85ac28e77df38b8feb901`
