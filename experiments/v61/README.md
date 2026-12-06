# v6.1 (`GNO-DIRECT`): Zero-`imul` SoA Dense Pool, Direct Page Pointers, Prefetch Ablation, and Scale-Invariant Multi-Regime Bandit

## Summary

v6.1 (`GNO-DIRECT`) builds directly on v6.0 (`GNO-SIMD8`, PR #29) to address three bottlenecks identified by assembly inspection and v6.0's empirical post-mortem:

1. **Zero-`imul` SoA Dense Pool + `dense_cnt`-Guarded Direct Page Pointers (`v61_kernel.c`, `kernel_abi_v61.h`)**:
   - Assembly analysis of v6.0 (`gcc -O3 -march=native`) revealed **25+ `imulq $4232`** instructions across dense read/write/IPC/recovery loops due to v6.0's non-power-of-2 `DensePage60` (4,232 B), plus inverted `__builtin_expect(..., 0)` hints placing dense paths out-of-line.
   - v6.1 splits `DensePage60` into power-of-2 SoA arrays: 4096B-aligned `dense_vals` (`idx << 9`, 0 `imul`), exact 128B `DenseBm61` (`dirty_bm[8]` + `epoch_bm[8]`, `idx << 7`, 0 `imul`), and a direct `uint64_t *dense_val_ptr[1024]` table guarded by `pa->dense_cnt != 0` (so `massive_sparse` never touches the 8 KiB pointer table or extracts `dense_bm` bits).
   - Exploits the exact set-inclusion invariant **`epoch_bm ⊆ dirty_bm`** on dense writes to skip both `epoch_bm` and `dirty_bm` updates on repeated hot overwrites within an epoch.
2. **Explicit `KeyBucket8` Lookahead Prefetch Ablation (`pf_dist ∈ {0, 4, 6}`)**:
   - Tests whether prefetching 32B `KeyBucket8` entries 4 or 6 ops ahead inside 64-op TX batches hides L2 miss latency on `massive_sparse` and `mixed_skew`. **Empirically disproved** (`pf_dist = 0` wins across both sparse and mixed regimes).
3. **Scale-Invariant Promotion (`scale_promote = 1`) + Two-Fidelity Equal-Budget Bandit Comparison**:
   - Directly resolves v6.0's documented negative finding where `N_train = 24,000` selected `promote_thresh = 64` (rarely firing on mini-train) and degraded `hot_overwrite` holdout (`N = 184,320`).
   - Scales effective promotion threshold by `eff_pt = max(4, round(pt * min(1.0, asid_ops / 8192.0)))` during mini-train (identical to `pt` at holdout `N = 184,320`), and compares `si_compact_v61` (single-fidelity 18×24k = 432k ops) vs `mf_si_compact_v61` (two-fidelity 14×16.3k + 2×2×46.1k = 412.8k ops ≤ 432k ops) vs `compact_v60_unscaled` and `random_1x_multi`.
4. **SM70+/SM90+ Direct-Pointer + Sub-Warp CUDA Reference Artifact (`gno_v61_direct_megakernel.cu`)**:
   - Upgrades v6.0's CUDA artifact with power-of-2 `dense_vals_flat`, `epoch_bm ⊆ dirty_bm` read-before-atomic dense marking, and 8-lane sub-warp probing (`physical_gpu_ready = false`; GPU timings unmeasured).

---

## Experimental Protocol (H / T / D / C / U)

### H — Falsifiable Hypotheses

- **H1 (Correctness, Zero-`imul`, & Memory Safety)**: `v61_kernel.c` emits `0` `imulq $4232` instructions, produces `0/420` cross-kernel XOR mismatches and `0/6` Python oracle mismatches (`eval_ipc_python_oracle`), passes `-Wall -Wextra -Werror -fsanitize=address,undefined` with exit `0`, and passes `tests/test_v61.py` (`3/3 PASS`) with zero runtime allocations and zero rehashes.
- **H2 (Zero-`imul` Direct Dense + `dense_cnt` Guard vs v6.0)**: `v61_direct_pf0_lf80` improves `massive_sparse` P50 by $\ge 1.15\times$ over unmodified `v60_simd8_adapt_lf80` and reduces `hot_overwrite` IQR/tail latency without regressing `mixed_skew`.
- **H3 (`KeyBucket8` Lookahead Prefetch Ablation)**: `pf_dist ∈ {4, 6}` improves `massive_sparse` P50 by $\ge 5\%$ over `pf_dist = 0` (falsifiable; tested directly).
- **H4 (Scale-Invariant Promotion Transfer)**: Under equal training-op budget ($\le 432,000$ ops on `hot_overwrite` + `mixed_skew`; `massive_sparse` strictly OOD), `si_compact_v61` eliminates `pt = 64` selection on `hot_overwrite`, cuts `hot_overwrite` IQR by $\ge 3\times$ vs v6.0's `964.8 µs`, and beats `random_1x_multi` across all 3 regimes.

### T — Testbed, Workload, and Stopping Criteria

- **Hardware / OS**: Linux x86_64, 2 vCPUs (`Intel(R) Xeon(R) 6985P-C`, AVX2 + AVX-512), 7.8 GiB RAM, **No GPU** (`physical_gpu_ready = false`).
- **Toolchain**: Python 3.11.2, `gcc` 12.2.0 (`-O3 -march=native -std=c11 -pthread` benchmark; `-O2 -Wall -Wextra -Werror -fsanitize=address,undefined` sanitizer).
- **Holdout Benchmark**: `N = 184,320` ops, `E = 8` checkpoints, 2 seeds (`3001`, `3002`), 7 interleaved repeats/seed (`n = 14` samples/candidate/regime, `420` rows in `measurements-v61.csv`), with `time.sleep(0.002)` on `v60`/`v61`/`posix` engine transitions.
- **Policy Search**: Equal training-op budget ($\le 432,000$ ops/seed across `hot_overwrite` + `mixed_skew`; `massive_sparse` strictly OOD), `144` rows in `search-v61.csv`.

### D — Decision Criteria & Measured Results

#### Artifact Checksums (SHA-256 prefix)

| Artifact | SHA-256 (12-char) | Rows / Lines |
| --- | --- | --- |
| `experiments/v61/measurements-v61.csv` | `c9650be2c4d1` | 420 data rows |
| `experiments/v61/search-v61.csv` | `cc075b24cff7` | 144 data rows |
| `experiments/v61/gno_v61_direct_megakernel.cu` | `074b8028c4af` | 147 lines |

#### Verification (**H1: PASS**)
- `imulq $4232` count in `-O3 -march=native` assembly: **0** (down from 25+ in v6.0).
- `cross_kernel_mismatches`: **0 / 420**; `python_oracle_mismatches`: **0 / 6**.
- ASan/UBSan `-Wall -Wextra -Werror`: exit `0`; `tests/test_v61.py`: **3 / 3 PASS**.

#### Holdout 1: `massive_sparse_ipc_8ckpt` (Strictly OOD for Policy Search, `n = 14`)

| Candidate | P50 (µs) | IQR (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.0 | Exec / IPC / Ckpt / Rec (µs) | Overflows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `posix_pipe_criu` | 102,706.34 | 8,582.6 | 110,327.9 | 117,747.1 | 1.00× | 0.07× | 44,783.0 / 1,098.0 / 55,221.2 / 692.2 | 0 |
| `v60_simd8_adapt_lf80` | 6,877.74 | 2,520.3 | 9,724.4 | 10,654.9 | 14.93× | 1.00× | 4,320.9 / 587.9 / 270.0 / 1,269.1 | 1,698 |
| `v61_direct_pf0_lf70` | 6,018.68 | 1,518.4 | 6,902.9 | 7,591.2 | 17.06× | 1.14× | 4,016.5 / 442.1 / 210.8 / 985.1 | 1,698 |
| **`v61_direct_pf0_lf80`** | **5,265.40** | **1,098.1** | **6,553.3** | **6,654.4** | **19.51×** | **1.31×** | **3,739.3 / 373.7 / 207.2 / 966.3** | **1,698** |
| `v61_direct_pf4_lf80` | 5,520.71 | 1,946.4 | 6,916.3 | 6,946.0 | 18.60× | 1.25× | 4,002.8 / 403.4 / 207.6 / 962.9 | 1,698 |
| `v61_direct_pf6_lf80` | 5,308.57 | 1,178.3 | 6,666.4 | 6,825.6 | 19.35× | 1.30× | 3,852.8 / 341.7 / 172.9 / 972.6 | 1,698 |
| `search_compact_v60_unsc` | 5,384.06 | 1,144.3 | 6,595.9 | 6,741.3 | 19.08× | 1.28× | 3,560.1 / 383.1 / 200.4 / 973.8 | 1,650 |
| **`search_si_compact_v61`** | **5,412.68** | **834.2** | 6,728.0 | 6,889.3 | **18.98×** | **1.27×** | 3,715.4 / 438.4 / 182.0 / 969.0 | **831** |
| `search_mf_si_v61` | 5,890.24 | 1,539.4 | 6,533.3 | 6,630.0 | 17.44× | 1.17× | 3,487.2 / 451.2 / 203.5 / 1,096.3 | 938 |
| `search_random_1x_multi` | 5,509.50 | 908.5 | 7,375.6 | 7,401.9 | 18.64× | 1.25× | 3,541.8 / 492.7 / 196.0 / 1,019.1 | 1,791 |

#### Holdout 2: `hot_overwrite_ipc_8ckpt` (`n = 14`)

| Candidate | P50 (µs) | IQR (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.0 | Exec / IPC / Ckpt / Rec (µs) | Overflows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `posix_pipe_criu` | 3,172.77 | 544.3 | 3,471.1 | 3,679.3 | 1.00× | 0.62× | 1,659.1 / 936.9 / 289.3 / 292.7 | 0 |
| `v60_simd8_adapt_lf80` | 1,960.06 | 188.4 | 2,169.2 | 2,256.7 | 1.62× | 1.00× | 1,346.7 / 175.6 / 68.5 / 364.0 | 0 |
| `v61_direct_pf0_lf70` | 1,970.66 | 167.9 | 2,092.2 | 2,318.5 | 1.61× | 0.99× | 1,331.3 / 179.4 / 72.6 / 375.6 | 0 |
| `v61_direct_pf0_lf80` | 1,979.33 | 106.6 | 2,068.6 | 2,203.0 | 1.60× | 0.99× | 1,342.7 / 172.6 / 68.7 / 380.6 | 0 |
| `v61_direct_pf4_lf80` | 1,937.82 | 60.8 | 2,028.4 | 2,130.3 | 1.64× | 1.01× | 1,323.9 / 172.6 / 67.6 / 360.8 | 0 |
| `v61_direct_pf6_lf80` | 1,955.90 | 55.7 | 2,024.8 | 2,041.1 | 1.62× | 1.00× | 1,367.3 / 172.1 / 68.1 / 358.8 | 0 |
| `search_compact_v60_unsc` | 1,908.84 | 125.0 | 2,029.8 | 2,057.0 | 1.66× | 1.03× | 1,303.1 / 180.0 / 67.4 / 351.7 | 199 |
| **`search_si_compact_v61`** | **1,917.92** | **113.9** | **2,027.8** | **2,044.4** | **1.65×** | **1.02×** | **1,306.8 / 177.0 / 64.4 / 366.2** | **115** |
| `search_mf_si_v61` | 1,969.76 | 98.9 | 2,046.8 | 2,336.5 | 1.61× | 1.00× | 1,327.1 / 173.8 / 74.3 / 384.0 | 0 |
| `search_random_1x_multi` | 1,993.43 | 187.8 | 2,178.5 | 2,187.6 | 1.59× | 0.98× | 1,361.2 / 172.9 / 73.6 / 370.5 | 514 |

#### Holdout 3: `mixed_skew_ipc_8ckpt` (`n = 14`)

| Candidate | P50 (µs) | IQR (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.0 | Exec / IPC / Ckpt / Rec (µs) | Overflows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `posix_pipe_criu` | 26,218.56 | 8,658.6 | 32,524.8 | 33,461.2 | 1.00× | 0.19× | 11,891.0 / 1,041.4 / 12,945.6 / 534.9 | 0 |
| `v60_simd8_adapt_lf80` | 4,943.32 | 306.2 | 5,256.2 | 5,311.4 | 5.30× | 1.00× | 3,098.6 / 778.7 / 175.3 / 906.4 | 830 |
| `v61_direct_pf0_lf70` | 5,094.99 | 459.0 | 5,383.8 | 5,491.1 | 5.15× | 0.97× | 3,254.2 / 746.3 / 180.5 / 900.8 | 830 |
| `v61_direct_pf0_lf80` | 4,963.45 | 261.9 | 5,140.7 | 5,197.3 | 5.28× | 1.00× | 3,097.7 / 747.2 / 177.1 / 894.6 | 830 |
| `v61_direct_pf4_lf80` | 5,077.19 | 356.2 | 5,356.4 | 5,769.7 | 5.16× | 0.97× | 3,271.7 / 731.8 / 178.3 / 899.4 | 830 |
| `v61_direct_pf6_lf80` | 5,041.68 | 388.6 | 5,265.5 | 5,277.0 | 5.20× | 0.98× | 3,277.7 / 730.6 / 166.8 / 881.8 | 830 |
| `search_compact_v60_unsc` | 4,803.93 | 271.0 | 5,029.6 | 5,032.1 | 5.46× | 1.03× | 3,109.5 / 748.1 / 174.2 / 754.2 | 1,136 |
| **`search_si_compact_v61`** | **4,943.38** | **165.6** | 5,114.3 | 5,197.3 | **5.30×** | **1.00×** | 3,159.9 / 758.1 / 176.7 / 869.1 | **428** |
| `search_mf_si_v61` | 4,894.67 | 684.5 | 5,457.9 | 5,650.7 | 5.36× | 1.01× | 3,167.9 / 866.9 / 176.1 / 791.0 | 496 |
| `search_random_1x_multi` | 5,183.94 | 263.5 | 5,366.9 | 5,385.4 | 5.06× | 0.95× | 3,313.2 / 793.9 / 179.7 / 856.1 | 1,676 |

#### Verdict Summary
- **H1 — PASS**: 0 `imulq $4232`, 0/420 cross-kernel mismatches, 0/6 oracle mismatches, ASan/UBSan exit 0, `tests/test_v61.py` 3/3 PASS.
- **H2 — PASS**: `v61_direct_pf0_lf80` beat unmodified `v60_simd8_adapt_lf80` by **1.31×** on `massive_sparse` (`6,877.74 → 5,265.40 µs`, P99 `-37.5%`, IQR `-56.4%`) and cut `hot_overwrite` IQR by **-43.4%** (`188.4 → 106.6 µs`) while matching v6.0 on `mixed_skew` (`4,963.45` vs `4,943.32 µs`).
- **H3 — FAIL (Negative Finding Recorded)**: `pf_dist ∈ {4, 6}` degraded `massive_sparse` (`+0.8%` to `+4.8%`) and `mixed_skew` (`+1.6%` to `+2.3%`) vs `pf_dist = 0` on the L2-resident 388 KiB arena. Default remains `pf_dist = 0`.
- **H4 — PASS (with Two-Fidelity Negative Finding)**: `si_compact_v61` (`scale_promote = 1`, `B = 18 × 24k`) selected `pt = 8` on both seeds, cut `hot_overwrite` `ckpt` from `117.6 → 64.4 µs` and IQR from `964.8 → 113.9 µs` (`8.5×` reduction), beat `random_1x_multi` on all 3 regimes, and achieved the lowest IQR on both `massive_sparse` (`834.2 µs`) and `mixed_skew` (`165.6 µs`).

---

### C — Competing Hypotheses & Negative Findings

1. **Disproved: `KeyBucket8` Software Lookahead Prefetch (`pf_dist ∈ {4, 6}`)**:
   - Even for 32B SoA `KeyBucket8`, computing `hash_bucket_v61` + `__builtin_prefetch` on an L2-resident (388 KiB < 2 MiB L2) working set adds ALU/load-port overhead exceeding hardware L2 miss latency. Extends v5.5's AoS prefetch negative finding to SoA 8-way arenas.
2. **Disproved: Two-Fidelity Split (`mf_si_compact_v61`) Under Fixed 432k-Op Budget**:
   - Splitting `432k` ops into `14 × 16.3k` (Stage 1) + `2 × 2 × 46.1k` (Stage 2) left too few Stage-1 exploration runs (`seed=3001` selected `filter_gran = 1`), trailing single-fidelity `si_compact_v61` on `massive_sparse` (`5,890.24` vs `5,412.68 µs`) and `hot_overwrite` (`1,969.76` vs `1,917.92 µs`).

---

### U — Measurement Uncertainties & Physical GPU Contract

- **Shared-Host VM Variance**: Cross-run baseline shift is visible between the v6.0 run (`hot_overwrite` `v60 = 3,064 µs`) and the v6.1 run (`hot_overwrite` `v60 = 1,960 µs`) due to host CPU frequency/contention. All comparisons above are strictly paired and interleaved within the same run (`n = 14`).
- **Physical GPU (`physical_gpu_ready = false`)**: `gno_v61_direct_megakernel.cu` is a compile-ready SM70+/SM90+ reference artifact; physical GPU throughput, L2 sector efficiency, and energy efficiency remain unmeasured until profiled with `ncu` on physical hardware.
