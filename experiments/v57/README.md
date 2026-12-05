# GPU-Native OS v5.7 (`GNO-FUSE`): Fused 16B PageMeta57, Quadratic Bucket Probing, 4x ILP IPC/Recovery & Two-Stage Thompson Search

## H — Falsifiable Hypotheses
1. **H1 (Fused 16B `PageMeta57` + 4x ILP XOR Chains)**: Fusing the four per-page metadata arrays (`sector_bm`, `dirty_cnt`, `epoch_cnt`, `dense_idx`) into a single 16-byte AoS struct `PageMeta57` (`16 KiB` total, single `memset` reset) and 4-way unrolling `mix64` XOR chains (`xor_slice_ilp4`, `rec_page_ilp4`) reduces total latency by `>= 3%` over unmodified v5.6 (`v56_simd4_lf70`) across all three holdout regimes while maintaining `0` bit-exact mismatches.
2. **H2 (Triangular Quadratic Bucket Probing)**: Replacing linear bucket overflow probing (`b + 1`) with triangular quadratic probing (`b + step, step++`, a bijection on power-of-2 bucket tables) reduces primary clustering and execution latency on skewed/high-load tables (`mixed_skew`, `load_factor_pct = 70%–80%`) by `>= 4%` over linear probing (`v57_fuse_lin_lf70`).
3. **H3 (Two-Stage Multi-Objective Thompson Search)**: Under a fixed 18-run search budget, allocating 12 runs to `1x` exploration and 6 runs to `2x` verification of the top-3 candidates (`mo_thompson_2stage`) outperforms both single-repeat `mo_thompson_1x` and `random_1x` across all three unseen holdout regimes (fixing the v5.6 `mo_thompson_med3` exploration-starvation failure).

## T — Testbed, Protocol & Verification
- **Hardware / Toolchain**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online cores, AVX-512/SSE2, 2 MiB private L2, unfixed clock), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`, `physical_gpu_ready = false` (CPU-only sandbox; CUDA megakernel `gno_v57_fuse_megakernel.cu` emitted for offline inspection only, never timed as physical GPU).
- **Safety & Correctness**:
  - ASan + UBSan compile check with `-Wall -Wextra -Werror`: exit code `0`.
  - Cross-kernel bit-exactness (`read_xor_64`, `ipc_xor_64`, `recovered_xor_64`): **`0 / 420` mismatches** across all 10 candidates × 3 regimes × 2 seeds × 7 repeats (`N = 184,320`, `E = 8`).
  - Independent pure-Python scalar oracle (`eval_fuse_python_oracle` from `experiments.v48.runtime`): **`0 / 6` mismatches** (`N = 9,600`, 3 regimes × 2 seeds).
- **Benchmark Protocol**:
  - Train split for policy search: `mixed_skew`, `N = 46,080`, `seed + 100`, 18-run equal budget per method (`mo_thompson_1x`, `mo_thompson_2stage`, `random_1x`).
  - Unseen holdout split: `N = 184,320`, `E = 8` checkpoints, seeds `2701` and `2702`, 7 interleaved repeats per seed (**14 samples/candidate**).
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v57.csv`: `b2863e34ce3f` (`420` rows)
  - `search-v57.csv`: `c78e83ea7b36` (`102` rows)
  - `gno_v57_fuse_megakernel.cu`: `56e0b2558948`

## D — Data & Pass/Fail Outcomes

### Holdout 1: `mixed_skew_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 (µs) | IQR (µs) | vs POSIX / v5.6 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 31,504.48 | 877.1 | 1.00× / 0.12× | 13,589.1 / 1,183.7 / 15,927.3 / 678.4 |
| `v54_sector_fast` | 4,143.33 | 160.7 | 7.60× / 0.93× | 2,631.9 / 622.3 / 156.7 / 737.2 |
| `v55_unified_pf0` | 4,036.10 | 124.9 | 7.81× / 0.96× | 2,531.9 / 617.8 / 142.8 / 770.5 |
| `v56_simd4_lf70` | 3,860.89 | 196.6 | 8.16× / 1.00× | 2,484.3 / 548.5 / 139.0 / 700.0 |
| `v57_fuse_lin_lf70` | 3,885.65 | 78.0 | 8.11× / 0.99× | 2,501.2 / 564.0 / 146.9 / 687.5 |
| `v57_fuse_quad_lf70` | 3,649.40 | 97.2 | 8.63× / 1.06× | 2,256.6 / 559.7 / 136.4 / 693.2 |
| `v57_fuse_quad_lf80` | **3,558.59** | 121.3 | **8.85× / 1.08×** | 2,209.4 / 553.3 / 132.0 / 677.2 |
| `search_mo_thompson_1x` | 3,790.18 | 193.8 | 8.31× / 1.02× | 2,323.8 / 680.4 / 151.4 / 634.1 |
| `search_mo_thompson_2stage` | **3,523.36** | 236.4 | **8.94× / 1.10×** | 2,310.1 / 562.6 / 124.4 / 547.3 |
| `search_random_1x` | 3,723.00 | 78.8 | 8.46× / 1.04× | 2,414.8 / 588.4 / 131.1 / 617.4 |

### Holdout 2: `hot_overwrite_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 (µs) | IQR (µs) | vs POSIX / v5.6 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 3,438.30 | 167.7 | 1.00× / 0.46× | 1,731.9 / 965.0 / 312.9 / 409.3 |
| `v54_sector_fast` | 1,663.75 | 63.6 | 2.07× / 0.96× | 1,227.7 / 107.6 / 59.5 / 271.5 |
| `v55_unified_pf0` | 1,625.29 | 47.7 | 2.12× / 0.98× | 1,178.0 / 105.9 / 48.6 / 278.3 |
| `v56_simd4_lf70` | 1,596.89 | 53.4 | 2.15× / 1.00× | 1,154.7 / 109.8 / 52.2 / 281.7 |
| `v57_fuse_lin_lf70` | 1,584.62 | 125.5 | 2.17× / 1.01× | 1,145.4 / 116.6 / 52.6 / 269.8 |
| `v57_fuse_quad_lf70` | **1,562.59** | 47.8 | **2.20× / 1.02×** | 1,119.6 / 114.8 / 49.7 / 277.1 |
| `v57_fuse_quad_lf80` | 1,562.86 | 182.2 | 2.20× / 1.02× | 1,119.4 / 121.8 / 51.1 / 274.1 |
| `search_mo_thompson_1x` | 1,563.09 | 90.9 | 2.20× / 1.02× | 1,102.4 / 121.3 / 48.3 / 293.5 |
| `search_mo_thompson_2stage` | **1,556.87** | 104.7 | **2.21× / 1.03×** | 1,107.1 / 122.1 / 47.6 / 270.5 |
| `search_random_1x` | 1,598.35 | 86.3 | 2.15× / 1.00× | 1,144.5 / 113.0 / 64.8 / 281.7 |

### Holdout 3: `massive_sparse_ipc_8ckpt` (`N = 184,320`, `E = 8`, 14 samples/cand)
| Candidate | P50 (µs) | IQR (µs) | vs POSIX / v5.6 | Phase P50 (`exec / ipc / ckpt / rec` µs) |
| :--- | ---: | ---: | :--- | :--- |
| `posix_pipe_criu` | 126,624.89 | 2,571.9 | 1.00× / 0.05× | 50,723.1 / 1,336.0 / 73,227.0 / 867.4 |
| `v54_sector_fast` | 8,405.63 | 506.5 | 15.06× / 0.81× | 5,401.7 / 1,237.1 / 248.0 / 1,498.1 |
| `v55_unified_pf0` | 7,512.88 | 311.9 | 16.85× / 0.91× | 4,573.0 / 1,219.8 / 218.1 / 1,457.6 |
| `v56_simd4_lf70` | **6,810.76** | 590.9 | **18.59× / 1.00×** | 4,297.5 / 1,057.4 / 211.1 / 1,205.8 |
| `v57_fuse_lin_lf70` | 7,071.16 | 366.5 | 17.91× / 0.96× | 4,429.2 / 1,145.6 / 246.0 / 1,257.8 |
| `v57_fuse_quad_lf70` | 7,197.78 | 429.3 | 17.59× / 0.95× | 4,539.1 / 1,184.4 / 249.7 / 1,230.2 |
| `v57_fuse_quad_lf80` | 7,198.51 | 569.7 | 17.59× / 0.95× | 4,485.2 / 1,154.7 / 231.6 / 1,221.4 |
| `search_mo_thompson_1x` | 7,694.19 | 595.0 | 16.46× / 0.89× | 4,594.2 / 1,469.9 / 261.7 / 1,339.9 |
| `search_mo_thompson_2stage` | 7,218.40 | 422.0 | 17.54× / 0.94× | 4,474.3 / 1,219.1 / 223.2 / 1,214.7 |
| `search_random_1x` | 7,387.68 | 371.9 | 17.14× / 0.92× | 4,584.3 / 1,230.6 / 250.0 / 1,248.4 |

### Hypothesis Verdicts
- **H1 (Fused 16B `PageMeta57` + 4x ILP)**: **FAIL / PARTIAL**. Did not beat v5.6 on `massive_sparse` (`v57_fuse_lin_lf70` regressed `+3.8%`, `7,071.16` vs `6,810.76 µs`); neutral (`-0.6%`) on `mixed_skew` with linear probing; small `+0.8%` win on `hot_overwrite`.
- **H2 (Triangular Quadratic Bucket Probing)**: **PASS on skewed workloads, FAIL on uniform sparse**. On `mixed_skew`, `v57_fuse_quad_lf70` beat `v57_fuse_lin_lf70` by `6.1%` (`3,649.40` vs `3,885.65 µs`) and `v57_fuse_quad_lf80` beat `v56_simd4_lf70` by `8.5%` (`3,558.59` vs `3,860.89 µs`). On `massive_sparse`, quadratic probing regressed `+1.8%` over linear probing (`7,197.78` vs `7,071.16 µs`).
- **H3 (Two-Stage Multi-Objective Thompson Search)**: **PASS**. Under identical 18-run budget (`124.4 ms` vs `130.1 ms` / `127.7 ms`), `mo_thompson_2stage` beat both `mo_thompson_1x` and `random_1x` on **all three** unseen holdout regimes (`3,523.36 µs` on `mixed_skew`, `1,556.87 µs` on `hot_overwrite`, `7,218.40 µs` on `massive_sparse`).

## C — Competing Hypotheses, Trade-Offs & Negative Findings
1. **Why AoS `PageMeta57` Regressed on `massive_sparse` (Negative Finding)**:
   - During `ipc` (`1,057.4 → 1,145.6 µs`) and `ckpt` (`211.1 → 246.0 µs`), the kernel reads **only** `sector_bm`. In v5.6's SoA layout, 8 pages' `sector_bm` packed into one 64B cache line (`8 KiB` total). Fusing `sector_bm` into a 16B AoS struct halved spatial density (4 bitmasks per 64B line), doubling the cache lines swept during sparse IPC/checkpoint scans.
   - **Next-iteration design implication (v5.8)**: Split `sector_bm[1024]` back out as a dedicated contiguous 8 KiB SoA array for IPC/ckpt sweeps, and fuse only the 8B exec-hot metadata `{dirty_cnt, epoch_cnt, dense_idx_p1, _pad}`.
2. **Why Quadratic Probing Wins on `mixed_skew` Yet Loses on `massive_sparse`**:
   - On `mixed_skew`, skewed access patterns induce primary clustering under linear probing; quadratic probing breaks those clusters (`exec`: `2,501.2 → 2,256.6 µs`, `-9.8%`) and lets `load_factor_pct=80` shrink the bucket arena further (`2,209.4 µs`).
   - On uniform `massive_sparse`, clusters are short and sequential `b+1` probing benefits from hardware L1/L2 adjacent-line prefetching, which quadratic jumps disrupt.
3. **Why 4x ILP Unrolling Helped Less Than Expected**:
   - On sparse sectors with small dirty-word counts, the `n >= 4` loop prologue/tail overhead and extra register pressure offset ILP gains because the bottleneck is L2/L3 load latency rather than integer ALU throughput.

## U — Uncertainties & Unmeasured Metrics
- **`physical_gpu_ready = false`**: All timings are CPU-only C11 (`pthreads` + SSE2) emulations in a 2-core unfixed-clock Xeon container.
- **Unmeasured physical GPU metrics**: SM occupancy, warp divergence, global memory coalescing efficiency, L2/HBM bandwidth saturation, PCIe/NVLink transfer overhead, and energy (J/op) remain unmeasured until evaluated on real CUDA hardware using `gno_v57_fuse_megakernel.cu`.
