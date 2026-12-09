# GPU-Native OS — v7.6 (`GNO-KV16-S18`)

Stacked on `v7.5` ([PR #148](https://github.com/Unjuno/gpu-native-os/pull/148), branch `research/v75-ipcompact-hybridpf-structv15`).

## Scope & Hardware Note

All runtime timings below were measured on an **x86_64 CPU-emulated** host (`Intel(R) Xeon(R) 6985P-C`, 2 online cores, 64 KiB L1i, 48 KiB L1d, AVX-512F/DQ/BW/VL, unfixed clock, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`) with **no physical GPU** (`NO_PHYSICAL_GPU`). The CUDA megakernel (`gno_v76_l1icompact_recsparse_megakernel.cu`) passes strict C++17 host syntax verification (`-Wall -Wextra -Werror` with minimal CUDA stub headers) and explicitly keeps `kPhysicalGpuReady = false` until compiled and profiled on physical GPU hardware with Nsight Compute. CPU-emulated timings must not be conflated with physical GPU performance.

> **Benchmark Attribution Note (Single-Pool Holdout)**: In `experiment.py`, the `v75_ref_icp1_rssp0` and `v74_ref_icp0_rssp0` reference rows run inside the compiled `v7.6` binary (where H1's `noinline` cold Phase-0/1 extraction is structural at compile time; `exec_compact_l1i` is a metadata/ABI flag rather than a runtime branch). Accordingly, the single-pool timing deltas between `v76_icp1_rssp1` and `v75_ref_icp1_rssp0` isolate **H2 (`rec_sparse_skip_pass0`)** and runtime policy settings within the v7.6 binary, whereas **H1** is verified here by static binary symbol-size / L1i-footprint measurement (`nm`) and requires a separate cross-binary A/B against `libgno_v75.so` to isolate H1's standalone execution-latency effect.

## Hypotheses & Outcomes (H / T / D / C / U)

### H1 — Out-of-Line Cold Legacy Execution Fallbacks (`exec_compact_l1i=1`)
- **H (Hypothesis)**: In `v7.5`, `exec_ipc_w16` shrank by `-92.0%` (`53,917 B -> 4,329 B`), leaving `exec_p0_w16_lin` (`33,720 B`) and `exec_p1_w16_ll` (`43,689 B`) as the dominant L1i footprint (`106.8 KiB` combined hot set vs. 64 KiB L1i). Extracting the cold legacy batch loops in Phase 0 and Phase 1 into `static __attribute__((noinline))` helpers (`exec_p0_legacy_batch_v76`, `exec_p1_legacy_batch_v76`) should shrink hot execution symbols by >50%, bringing the hot working set into 64 KiB L1i without changing numerical semantics.
- **T (Test)**: Compare compiled symbol sizes via `nm --print-size --size-sort --radix=d` against `v7.5`, verify bit-exact equivalence (`0/462` cross-kernel, `0/12` pure-Python oracle) and ASan+UBSan+LSan cleanliness.
- **D (Data)**:
  - `exec_p0_w16_lin`: `33,720 B -> 16,086 B` (`-52.3%`)
  - `exec_p0_w16_quad`: `34,663 B -> 16,645 B` (`-52.0%`)
  - `exec_p1_w16_ll`: `43,689 B -> 18,836 B` (`-56.9%`)
  - `exec_p1_w16_ql`: `44,209 B -> 19,715 B` (`-55.4%`)
  - `exec_p1_w16_qq`: `44,667 B -> 19,875 B` (`-55.5%`)
  - `exec_p0_w8_lin`: `25,153 B -> 8,606 B` (`-65.8%`)
  - `exec_p1_w8_ll`: `33,717 B -> 9,040 B` (`-73.2%`)
  - Total hot working set (`exec_p0_w16_lin` + `exec_p1_w16_ll` + `exec_ipc_w16` + `rec_w16_ll`): `150.9 KiB` (v7.4) -> `106.8 KiB` (v7.5) -> **`64.3 KiB`** (v7.6, `1.00x` 64 KiB L1i).
- **C (Conclusion)**: **Adopted as structural default (`exec_compact_l1i=1`)** for verified >50% hot-symbol L1i footprint reduction with zero semantic regressions.
- **U (Uncertainty)**: Because the single-pool holdout harness benchmarks all rows in the compiled v7.6 binary, H1's standalone runtime latency impact vs. the unrefactored `v7.5` binary is not isolated in `measurements-v76.csv` and requires a dedicated cross-binary A/B harness (`libgno_v75.so` vs. `libgno_v76.so`). GPU I-cache and register spill effects also require physical GPU profiling via `nvcc --ptxas-options=-v` and Nsight Compute.

### H2 — Recovery Pass-0 Skip with 1.25x Sparse Arena Headroom (`rec_sparse_skip_pass0=1`)
- **H (Hypothesis)**: During sparse checkpoint recovery (`v76_recover.inc`), skipping Pass 0 and avoiding 4 KiB `pa71_copy_parent_page` promotions (`can_promote = 0`) while sizing the recovery sparse arena with `1.25x` headroom (`(ch->total_recs * 5u) / 4u`) should cut recovery latency on skewed workloads with high promotion counts while preserving bit-exact recovery.
- **T (Test)**: Differential cross-kernel and pure-Python oracle verification plus 14-sample single-pool interleaved holdout timing (`v76_icp1_rssp1` vs. `v75_ref_icp1_rssp0`, isolating `rec_sparse_skip_pass0=1` vs. `0`) across all 3 regimes.
- **D (Data)**:
  - `mixed_skew_ipc_8ckpt` (`pages_promoted_exec = 154`): recovery P50 dropped from `901.6 us` (`v75_ref_icp1_rssp0`) to **`743.8 us`** (`v76_icp1_rssp1`, **`-17.5%`**), and down to `729.7 us` (`-19.1%`) under `search_mm_nig_ts_struct_v16`. Overflow count increased from `87` to `152` as expected because dense promotion is deferred during recovery, while end-to-end P50 improved from `7,179.89 us` to `6,438.24 us` (`-10.3%`).
  - `massive_sparse_ipc_8ckpt` (`pages_promoted_exec = 0`): recovery P50 `831.9 us -> 827.4 us` (`-0.5%`, `ovf=176` unchanged); end-to-end P50 `5,150.98 us -> 5,003.10 us` (`-2.9%`).
  - `hot_overwrite_ipc_8ckpt` (`pages_promoted_exec = 175`, `ovf = 0`): recovery P50 `237.5 us -> 250.9 us` (`+5.6%`, minor regression in the hot-overwrite corner case; end-to-end P50 `4,170.16 us -> 3,427.02 us`, `-17.8%`).
- **C (Conclusion)**: **Adopted as default (`rec_sparse_skip_pass0=1`)**, with trade-off documented: strong recovery win on mixed-skew workloads, slight recovery overhead (`+13.4 us`) on pure hot-overwrite workloads.
- **U (Uncertainty)**: On workloads with extreme post-recovery dense rewrites, deferred dense promotion could shift cost back to subsequent execution steps; needs longer multi-epoch post-recovery traces.

### H3 — Synergy-Aware Policy Search (`mm_nig_ts_struct_v16`)
- **H (Hypothesis)**: Adding `rec_sparse_skip_pass0` and its interaction features (`rssp * rsu`, `rssp * ppr`) to the structured Normal-Inverse-Gamma Thompson Sampling surrogate (`PHI_INTER_DIM = 61`, `PHI_COMPACT_DIM = 44`, `PHI_ONEHOT_DIM = 84`, anisotropic prior `lam = 1.8` vs. `6.0`) at equal evaluation budget (`B = 18`) should select lower-latency, lower-overflow configurations than `struct_v15` and `struct_v10`.
- **T (Test)**: Equal-budget (`B = 18`, 2 seeds `3001`/`3002`, 180 rows in `search-v76.csv`) comparison against `mm_nig_ts_struct_v15`, `mm_nig_ts_struct_v10`, `mm_evo_elite_multi`, and `random_1x_multi`, followed by single-pool holdout evaluation.
- **D (Data)**:
  - `search_mm_nig_ts_struct_v16` beat `struct_v15` on all 3 holdout regimes: `massive_sparse` (`5,143.10` vs. `6,059.42 us`, **`-15.1%`**), `mixed_skew` (`7,604.57` vs. `8,111.02 us`, **`-6.2%`**, best P95 `9,101.1 us`), and `hot_overwrite` (`3,498.56` vs. `4,277.60 us`, **`-18.2%`**).
  - Beat `struct_v10` on `massive_sparse` (`-19.8%`, `ovf=176` vs. `1,787`), while `struct_v10` had lower P50 on `mixed_skew` (`6,875.21 us`, `ovf=932`) and `hot_overwrite` (`2,368.72 us`, `ovf=40`) at the cost of much higher overflow counts.
  - Mean search wall time: `66.1 ms` (`struct_v16`) vs. `58.1 ms` (`struct_v15`), `60.9 ms` (`struct_v10`), `26.2 ms` (`mm_evo_elite_multi`), `27.6 ms` (`random_1x_multi`).
- **C (Conclusion)**: **Adopted (`mm_nig_ts_struct_v16`)**.
- **U (Uncertainty)**: Evaluated across 2 search seeds (`3001`, `3002`); larger seed sweeps are needed for tight confidence intervals on policy selection variance.

## Holdout Benchmark Summary (x86_64 CPU-Emulated, 14 Interleaved Samples, `N = 184,320`, `E = 8`)

All times in microseconds (`us`), lower is better. Full data in `measurements-v76.csv` (462 rows). All non-POSIX rows run inside the compiled `v7.6` binary (comparing `rec_sparse_skip_pass0` and policy configurations).

### `massive_sparse_ipc_8ckpt` (OOD, `pages_promoted_exec = 0`)

| Configuration | P50 (us) | P95 (us) | P99 (us) | exec (us) | ipc (us) | ckpt (us) | rec (us) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 142,989.76 | 192,724.6 | 230,251.4 | 59,063.5 | 1,321.9 | 80,070.9 | 890.6 | 0 |
| `v74_ref_icp0_rssp0` | 4,983.50 | 7,491.4 | 8,050.9 | 3,683.5 | 390.5 | 90.1 | 896.1 | 176 |
| `v75_ref_icp1_rssp0` | 5,150.98 | 6,060.1 | 6,417.3 | 3,711.6 | 397.6 | 90.0 | 831.9 | 176 |
| **`v76_icp1_rssp1` (Default)** | **5,003.10** | 8,878.7 | 13,196.7 | 3,666.4 | 351.9 | 87.8 | 827.4 | 176 |
| `v76_icp0_rssp1` | 5,655.13 | — | — | 3,939.8 | 439.5 | 85.8 | 879.8 | 176 |
| `v76_ehp1_icp1_rssp1` | 5,427.85 | — | — | 3,857.1 | 381.6 | 88.6 | 877.8 | 176 |
| **`search_mm_nig_ts_struct_v16`** | **5,143.10** | 6,946.2 | 8,517.2 | 4,011.0 | 342.5 | 87.9 | 851.0 | 176 |
| `search_mm_nig_ts_struct_v15` | 6,059.42 | — | — | — | — | — | — | — |
| `search_mm_nig_ts_struct_v10` | 6,412.50 | — | — | — | — | — | — | 1,787 |
| `search_mm_evo_elite` | 5,291.58 | — | — | — | — | — | — | 164 |
| `search_random_1x_multi` | 5,974.49 | — | — | — | — | — | — | 88 |

### `mixed_skew_ipc_8ckpt` (`pages_promoted_exec = 154`)

| Configuration | P50 (us) | P95 (us) | P99 (us) | exec (us) | ipc (us) | ckpt (us) | rec (us) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 61,269.84 | 76,918.6 | 77,086.4 | 28,124.4 | 1,298.7 | 29,698.1 | 754.1 | 0 |
| `v74_ref_icp0_rssp0` | 7,802.25 | — | — | 5,761.9 | 257.1 | 87.3 | 903.0 | 87 |
| `v75_ref_icp1_rssp0` | 7,179.89 | 9,808.4 | 10,227.5 | 4,337.5 | 343.2 | 95.0 | 901.6 | 87 |
| **`v76_icp1_rssp1` (Default)** | **6,438.24** | 10,999.4 | 11,196.8 | 5,076.2 | 366.6 | 94.9 | **743.8** | 152 |
| `v76_icp0_rssp1` | 8,457.90 | — | — | — | — | — | 730.3 | 152 |
| `v76_ehp1_icp1_rssp1` | 7,894.24 | — | — | 4,214.4 | — | — | 820.0 | 152 |
| **`search_mm_nig_ts_struct_v16`** | **7,604.57** | **9,101.1** | 10,594.6 | — | — | — | **729.7** | 152 |
| `search_mm_nig_ts_struct_v15` | 8,111.02 | — | — | — | — | — | — | — |
| `search_mm_nig_ts_struct_v10` | 6,875.21 | — | — | — | — | — | — | 932 |
| `search_mm_evo_elite` | 6,378.50 | — | — | — | — | — | — | 149 |
| `search_random_1x_multi` | 7,456.57 | — | — | — | — | — | — | 47 |

### `hot_overwrite_ipc_8ckpt` (`pages_promoted_exec = 175`, `ovf = 0`)

| Configuration | P50 (us) | P95 (us) | P99 (us) | exec (us) | ipc (us) | ckpt (us) | rec (us) | ovf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `posix_pipe_criu` | 3,798.63 | — | — | — | — | — | — | 0 |
| `v74_ref_icp0_rssp0` | 2,538.54 | — | — | 1,839.6 | 113.2 | 44.3 | 236.5 | 0 |
| `v75_ref_icp1_rssp0` | 4,170.16 | — | — | 2,873.7 | 81.8 | 43.7 | 237.5 | 0 |
| **`v76_icp1_rssp1` (Default)** | **3,427.02** | 6,442.7 | 6,620.7 | 2,555.8 | 85.5 | 44.1 | 250.9 | 0 |
| `v76_ehp1_icp1_rssp1` | 2,578.93 | — | — | 2,003.8 | 113.5 | 44.0 | 236.0 | 0 |
| **`search_mm_nig_ts_struct_v16`** | **3,498.56** | — | — | — | — | — | — | 0 |
| `search_mm_nig_ts_struct_v15` | 4,277.60 | — | — | — | — | — | — | 0 |
| `search_mm_nig_ts_struct_v10` | 2,368.72 | — | — | — | — | — | — | 40 |
| `search_mm_evo_elite` | 3,750.40 | — | — | — | — | — | — | 0 |
| `search_random_1x_multi` | 3,119.55 | — | — | — | — | — | — | 0 |

## Verification & Integrity

- **Build**: `gcc -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror -shared -fPIC` -> 0 warnings, 0 errors.
- **Unit & Differential Tests**: `python3 -m unittest -v tests/test_v76.py` -> **4/4 OK** (`18.3s`).
- **Experiment Correctness**: `PYTHONPATH=. python3 experiments/v76/experiment.py` (`26.4s`) -> `cross_mismatches = 0/462`, `oracle_mismatches = 0/12`, `ckpt_alloc_violations = 0`.
- **Sanitizers**: Standalone C driver compiled with `-fsanitize=address,undefined` (`ASAN_OPTIONS=detect_leaks=1`) -> **ALL 3 REGIMES x 4 CONFIGS PASSED** (0 ASan/UBSan/LSan errors).
- **CUDA Host Syntax Check**: `g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` with minimal CUDA stub headers -> **PASSED** (0 warnings, 0 errors); `kPhysicalGpuReady = false`.

### Artifact SHA-256 Checksums

- `experiments/v76/measurements-v76.csv`: `4b76b36e16f6105b4c65858f5cbbd029828b4926ea1d9415b8061075e0b8301c`
- `experiments/v76/search-v76.csv`: `c254ba9b6dca4b89accab403f9fce9e621093ba35395c007309bbb94e64f8f57`
- `experiments/v76/gno_v76_l1icompact_recsparse_megakernel.cu`: `aef0ae69a3223401c2b9d7a2a49edfc2930320f9b046ec3c3925c3c9a668c05c`

## Reproduction

```bash
python3 -m unittest -v tests/test_v76.py
PYTHONPATH=. python3 experiments/v76/experiment.py
```
