# GPU-Native OS v6.6 (`GNO-FUSE`)

## Overview
`v6.6` (`GNO-FUSE`) builds on `v6.5` (`GNO-ADAPT`) to test three falsifiable hypotheses targeting IPC dynamic allocation overhead (`ipc` ~6–12% of runtime), checkpoint recovery hash-insert overhead (`recover` ~12–21% of runtime), and higher-power 4-seed verification of the zero-overhead online-median asymmetric bandit:

1. **H1 — Pre-Allocated Zero-Malloc Flat Contiguous IPC Descriptor Ring & Capability Arena (`flat_ring ∈ {0, 1}`)**
   - Replaces per-run `malloc`/`free` linked-list descriptor segments (`Fuse66RingSeg`) and per-ASID capability tables with persistent pre-allocated contiguous arenas (`Fuse66FlatRingArena`, `Fuse66CapArena`) in `g_pool66`, eliminating all 45 per-run IPC heap allocations (`ipc_alloc_calls: 45 → 0`) and matching the device-resident flat ring layout in `gno_v66_fuse_flat_ipc_ring_kernel`.
2. **H2 — Single-Pass Contiguous SoA Recovery Sweep (`rec_fused_unique ∈ {0, 1}`) + Hash-Bucket Prefetch Ablation (`rec_pf ∈ {0, 1}`)**
   - Flattens multi-segment checkpoint replay into a single contiguous sweep `0..bump_pos` and uses a unique-key fast insert (`pa66_rec_put_unique_impl`, skipping AVX2 duplicate-key `cmpeq`) over `0..segs[0].len` (provably unique keys against a freshly reset arena, covering 100% of records post-compaction).
   - Explicitly tests `rec_pf = 1` (`dist=4` software prefetch on `key_buckets`) as an ablation candidate.
3. **H3 — 4-Seed Online-Median Asymmetric Bandit Verification (`online_asym_v65`, `seeds = [3001, 3002, 3003, 3004]`)**
   - Doubles statistical power over v6.5 (4 seeds × 3 fault protocols = 12 protocol×seed cells at exact 432,000-op parity) comparing `online_asym_v65` against `si_compact_v61`, `sym_huber_v63`, and `random_1x_multi` under `clean`, `spike15` (15% × 5.0×), and `base_spike` (3.0× on `init_base` `run_idx == 1` + 15% × 5.0×).

> **Hardware Scope (`physical_gpu_ready = false`)**: All latency numbers below are measured on the CPU-emulated x86_64 host (2 vCPUs, Intel Xeon Platinum 8481C Sapphire Rapids, AVX-512DQ/VL/BW/CD, 48 KiB L1d, 2 MiB L2, 105 MiB L3, `gcc 12.2.0`, Python 3.11.2). The emitted SM80+/SM90+ CUDA megakernel (`gno_v66_fuse_megakernel.cu`, SHA-256 prefix `8d4dadfbc8f2`) is unprofiled on physical GPU hardware.

---

## H / T / D / C / U Record

### H (Hypotheses)
- **H1 (`flat_ring`)**: Replacing linked-list `malloc`/`free` IPC descriptor rings and capability tables with pre-allocated contiguous flat arenas eliminates all IPC heap allocations (`ipc_alloc_calls → 0`) and reduces `ipc_us` and total P50 latency with bit-exact semantics.
- **H2a (`rec_fused_unique`)**: Sweeping the SoA checkpoint arena contiguously and skipping duplicate-key AVX2 `cmpeq` on the guaranteed-unique `segs[0]` prefix reduces `recover_us` on sparse/mixed workloads with bit-exact semantics.
- **H2b (`rec_pf`)**: Adding `dist=4` software prefetch to `key_buckets` in recovery insertion reduces L2/L3 stall cycles in `recover_us`.
- **H3 (`online_asym_v65` 4-seed)**: Across 4 seeds (`[3001..3004]`), online running-median reference + upper-tail-only asymmetric Huber clipping (`e > +0.60`) maintains 100% spike recall and 0 false positives across `clean`, `spike15`, and `base_spike` without corrupting `ref_r2` or spending extra budget runs.

### T (Tests & Verification Protocol)
- **Sanitizer build**: `v66_kernel.c` compiled cleanly with `gcc -O2 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined` (0 warnings, 0 errors).
- **Functional & bit-exactness suite (`tests/test_v66.py`)**:
  - Verified all 8 `(flat_ring × rec_fused_unique × rec_pf)` ablations + POSIX against the independent pure-Python scalar oracle (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `committed_writes`, `aborted_writes`, `fault_cnt`, `cap_fault_cnt`) across all 3 regimes.
  - Verified cross-version bit-exactness against unmodified `v6.5` (`GNO-ADAPT`) at `N = 36,864` across all 3 regimes.
  - Verified `ipc_alloc_calls == 0` when `flat_ring == 1` (vs `> 0` when `flat_ring == 0`), `ckpt_alloc_calls == 0`, and `rec_unique_inserts > 0` on sparse/mixed regimes when `rec_fused_unique == 1`.
  - `python3 -m unittest tests/test_v65.py tests/test_v66.py -v`: **6/6 tests passed in 0.712s** (cold-boot regeneration + compile + tests: 7.223s).
- **Benchmark discipline**:
  - Single-active-pool discipline: `k66` is closed before opening `k65` so two persistent thread pools never contend on 2 vCPUs.
  - POSIX runs in its own block prior to a `v6.6` warmup so its 55 ms page-table sweep does not pollute L3/TLB for the first interleaved ablation candidate; `v6.6` ablations run with rotated interleaving across 4 seeds × 5 repeats (`n = 20`/candidate, `N = 184,320`, `E = 8`).

### D (Data — Holdout P50 Latency, `N = 184,320`, `E = 8`, `n = 20`/candidate)

| Regime | Candidate | P50 (µs) | IQR (µs) | vs POSIX | vs v6.5 | exec (µs) | ipc (µs) | ckpt (µs) | rec (µs) | `ipc_alloc` | `rec_uniq` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `massive_sparse` | `posix_pipe_criu` | 110,750.48 | 850.6 | 1.00× | 0.02× | 48,767.3 | 717.5 | 60,456.5 | 790.9 | 0 | 0 |
| `massive_sparse` | `v65_adapt_base` | 2,709.69 | 67.0 | 40.87× | 1.00× | 1,702.0 | 326.9 | 105.3 | 580.4 | — | 0 |
| `massive_sparse` | `v66_fr0_rf0` | 2,841.58 | 70.2 | 38.97× | 0.95× | 1,796.2 | 339.1 | 107.0 | 605.0 | 45 | 0 |
| `massive_sparse` | `v66_fr1_rf0` *(default)* | 2,795.00 | 66.6 | 39.62× | 0.97× | 1,754.0 | 332.4 | 106.9 | 600.2 | **0** | 0 |
| `massive_sparse` | `v66_fr0_rf1` | 2,816.15 | 113.9 | 39.33× | 0.96× | 1,762.6 | 335.7 | 109.2 | 601.7 | 45 | 8,188 |
| `massive_sparse` | `v66_fr1_rf1` | 2,817.08 | 72.8 | 39.31× | 0.96× | 1,774.9 | 336.6 | 107.2 | 599.7 | **0** | 8,188 |
| `massive_sparse` | `v66_fr1_rf1_pf1` | 2,803.34 | 87.8 | 39.51× | 0.97× | 1,751.5 | 331.3 | 108.0 | 610.2 | **0** | 8,188 |
| `hot_overwrite` | `posix_pipe_criu` | 2,070.37 | 18.9 | 1.00× | 0.71× | 1,341.8 | 307.3 | 181.7 | 237.4 | 0 | 0 |
| `hot_overwrite` | `v65_adapt_base` | 1,459.98 | 43.1 | 1.42× | 1.00× | 1,125.3 | 100.3 | 54.2 | 177.7 | — | 0 |
| `hot_overwrite` | `v66_fr0_rf0` | 1,479.58 | 27.6 | 1.40× | 0.99× | 1,140.6 | 104.3 | 51.8 | 177.9 | 45 | 0 |
| `hot_overwrite` | `v66_fr1_rf0` *(default)* | 1,468.40 | 36.3 | 1.41× | 0.99× | 1,139.1 | 103.0 | 51.6 | 180.4 | **0** | 0 |
| `hot_overwrite` | `v66_fr0_rf1` | 1,461.19 | 26.1 | 1.42× | 1.00× | 1,128.7 | 102.4 | 51.8 | 173.2 | 45 | 0 |
| `hot_overwrite` | `v66_fr1_rf1` | 1,454.72 | 40.8 | 1.42× | 1.00× | 1,126.8 | 105.4 | 51.3 | 173.0 | **0** | 0 |
| `hot_overwrite` | `v66_fr1_rf1_pf1` | 1,458.89 | 87.9 | 1.42× | 1.00× | 1,134.2 | 104.3 | 53.0 | 178.1 | **0** | 0 |
| `mixed_skew` | `posix_pipe_criu` | 24,916.40 | 473.4 | 1.00× | 0.11× | 11,122.8 | 567.1 | 12,668.1 | 531.8 | 0 | 0 |
| `mixed_skew` | `v65_adapt_base` | 2,682.30 | 63.5 | 9.29× | 1.00× | 1,741.9 | 281.7 | 95.3 | 561.4 | — | 0 |
| `mixed_skew` | `v66_fr0_rf0` | 2,693.28 | 21.9 | 9.25× | 1.00× | 1,774.4 | 276.4 | 90.7 | 557.5 | 45 | 0 |
| `mixed_skew` | `v66_fr1_rf0` *(default)* | 2,684.75 | 41.3 | 9.28× | 1.00× | 1,758.9 | 271.2 | 91.7 | 551.0 | **0** | 0 |
| `mixed_skew` | `v66_fr0_rf1` | 2,707.07 | 55.2 | 9.20× | 0.99× | 1,770.4 | 278.8 | 92.7 | 555.7 | 45 | 4,400 |
| `mixed_skew` | `v66_fr1_rf1` | 2,706.44 | 72.3 | 9.21× | 0.99× | 1,750.4 | 276.0 | 90.4 | 557.3 | **0** | 4,400 |
| `mixed_skew` | `v66_fr1_rf1_pf1` | 2,691.17 | 64.9 | 9.26× | 1.00× | 1,751.7 | 280.2 | 93.2 | 560.5 | **0** | 4,400 |
| `mixed_skew` | `bandit_random_1x_multi_base_spike` | **2,526.88** | 38.4 | **9.86×** | **1.06×** | 1,762.3 | 274.8 | 91.0 | **388.3** | **0** | 12,471 |

#### 4-Seed Bandit Search Results (`432,000`-op parity/seed, `seeds = [3001, 3002, 3003, 3004]`)

| Protocol | Method | Wall Mean (ms) | Unique Cfgs | Injected Spikes | Clips | `ref_r2` Mean (µs) |
|---|---|---:|---:|---:|---:|---:|
| `clean` | `si_compact_v61` | 60.1 | 11.5 | 0 | 0 | 374.7 |
| `clean` | `sym_huber_v63` | 60.6 | 11.0 | 0 | 2 | 372.0 |
| `clean` | **`online_asym_v65`** | 63.5 | 11.2 | **0** | **0** | 384.5 |
| `spike15` | `si_compact_v61` | 61.4 | 11.8 | 12 | 0 | 387.1 |
| `spike15` | `sym_huber_v63` | 61.5 | 11.8 | 12 | 13 | 392.7 |
| `spike15` | **`online_asym_v65`** | 63.5 | 11.5 | **12** | **12** | 385.0 |
| `base_spike` | `si_compact_v61` | 61.4 | 11.5 | 16 | 0 | 1,130.5 |
| `base_spike` | `sym_huber_v63` | 61.5 | 10.5 | 16 | 50 | 1,147.6 |
| `base_spike` | **`online_asym_v65`** | 62.6 | 11.2 | **16** | **16** | **390.7** |

### C (Conclusions & Adopted Defaults)
- **H1 (`flat_ring = 1`) — ADOPTED**: Eliminates 100% of per-run IPC heap allocations (`ipc_alloc_calls: 45 → 0`), completing the zero-malloc execution path (`exec`, `ipc`, `ckpt`, `recover` all 0 allocations after pool init), and improves paired P50 latency over `fr0` across all 3 regimes (`-1.64%` on `massive_sparse`, `-0.76%` on `hot_overwrite`, `-0.32%` on `mixed_skew`).
- **H2a (`rec_fused_unique = 0` default) — NEUTRAL ON CPU**: Skipping AVX2 `cmpeq` on `segs[0]` is hidden under L2/L3 cache-miss latency on Sapphire Rapids (same 32-byte `KeyBucket8` cache line is already loaded for `~live` empty-lane probing), yielding neutral CPU P50 (`-0.5 µs` on `massive_sparse`, `-7.4 µs` on `hot_overwrite`, `+6.3 µs` on `mixed_skew`). Kept disabled by default on CPU; GPU warp kernel `gno_v66_fuse_unique_rec_sweep_kernel` is preserved for physical GPU evaluation where `atomicCAS` and SIMT divergence change the cost model.
- **H2b (`rec_pf = 0` default) — FALSIFIED & REJECTED**: `dist=4` software prefetch on `key_buckets` regressed `recover_us` on all 3 regimes (`+10.5 µs` / `+5.1 µs` / `+3.2 µs`), confirming the same out-of-order MLP saturation pattern observed in `v6.4` (`pf_root`).
- **H3 (`online_asym_v65`) — CONFIRMED AT 4-SEED POWER**: Achieved **28/28 exact spike clips, 0 false positives, 0 false negatives** across all 12 protocol×seed runs (`ref_r2 = 390.7 µs` uncorrupted under `base_spike` vs `1,147.6 µs` and 50 clips / 34 false positives for `sym_huber_v63`), with 0 extra budget runs.

### U (Uncertainties, Limitations & Next-Cycle Lead)
- **Physical GPU unmeasured**: `physical_gpu_ready = false`; `gno_v66_fuse_megakernel.cu` has not been compiled or timed on SM80+/SM90+ hardware.
- **Bandit scale-extrapolation gap**: Training at `mini_n = 18,000` with `scale_promote = 1` over-extrapolates `promote_thresh` when evaluated at `N = 184,320` on `hot_overwrite` (`2,008 µs` vs `1,455 µs` default).
- **Actionable v6.7 discovery**: In `mixed_skew`, a configuration with lower `rho_thresh_pct` triggered compaction (`rec_unique_inserts = 12,471`) and cut `recover_us` from `561.4 µs` to **`388.3 µs` (`-30.8%`)**, pushing total P50 to **`2,526.88 µs` (`1.06×` over v6.5)** without hurting `exec_us` or `ckpt_us`. Adaptive compaction thresholding (`rho_thresh_pct` + recovery-cost modeling) is a high-leverage candidate for `v6.7`.
