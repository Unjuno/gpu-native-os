# v8.5 — GNO-SCC-DYADIC-IR (Tarjan SCC Block-Triangular Decomposition + Divergent Per-Context Dyadic Matrix Powering)

## Summary

`v8.5 (GNO-SCC-DYADIC-IR)` unifies `v8.4`'s Tarjan Strongly Connected Component (SCC) block-triangular condensation with per-context divergent loop trip counts $T_b \in [0, 65535]$ over exact $\mathbb{Z}/2^{64}\mathbb{Z}$ linear/affine instruction streams. Instead of executing divergent OS contexts in lockstep up to $T_{\max}$ (SIMT predication waste) or squaring a monolithic $d \times d$ transition matrix, `v8.5`:

1. Compiles the loop body into a 1-step exact $\mathbb{Z}/2^{64}\mathbb{Z}$ transition matrix $M$, decomposes its directed dependency graph via Tarjan's SCC algorithm into topologically ordered SCC blocks, and precomputes the shared **block-triangular dyadic power basis** $P_p = M^{2^p}$ ($p = 0, \dots, \lfloor\log_2 T_{\max}\rfloor$) over reachable SCC pairs only.
2. Dispatches across three calibrated execution tiers (`MODE_AUTO`):
   - `direct_div`: Per-context scalar execution up to $T_b$ (zero compile/basis overhead for tiny monolithic loops).
   - `scc_dyadic`: Bit-plane compacted block-triangular apply — for each bit $p$, gathers only lanes with $((T_b \gg p) \ \& \ 1) \neq 0$ and applies $P_p$ in reverse topological order over reachable SCC blocks only.
   - `scc_bucket`: $O(B)$ 2-pass 8-bit radix sort by exact $T_b$, composing a single SCC block-triangular matrix $M^{T_u}$ per unique $T_u$ from $\{P_p\}$ and applying **1** matrix pass per lane instead of $\text{popcount}(T_b)$ passes.
3. Preserves exact transactional rollback via dirty-register delta snapshots (`tx_abort_every = 10` in benchmarks).

**Hardware Disclosure (`physical_gpu_ready = false`)**: All timings below are **CPU-emulated** on a 2-vCPU x86_64 Linux container (`Intel(R) Xeon(R) 6985P-C`, AVX-512F/VL/DQ, `gcc 12.2.0`, Python `3.11.2`). The accompanying CUDA kernel (`gno_v85_scc_dyadic_megakernel.cu`) is a design specification only and has not been compiled with `nvcc` or measured on physical GPU hardware.

---

## H / T / D / C / U Report

### H — Hypotheses
- **H1**: On divergent multi-subsystem directed DAG loops (`d=63`, `B=1024`, heavy-tail / Zipf / uniform $T_b \in [0, 1024]$), `scc_dyadic` achieves $\ge 2.0\times$ speedup over `mono_dyadic` on `fanout_1x8_to_7x8_d63`, and large speedups over `direct_div` and `simt_pred`, with `0` bit-exact oracle mismatches.
- **H2**: On low-unique high-popcount priority-class distributions (`prio4_highpop`: $T_b \in \{15, 63, 255, 1023\}$), `scc_bucket` outperforms `scc_dyadic` by amortizing $\text{popcount}(T_b)$ passes into 1 composed SCC matrix apply per lane.
- **H3 (Honest Boundaries)**: On high-unique distributions (`uniform_1_1023`, `zipf_1_1024`, `heavy_tail_5pct`), `scc_bucket` loses to `scc_dyadic`; and on ultra-low trip counts (`tiny_t0_3`, $T_{\max} \le 3$), matrix powering loses to direct/predicated execution.
- **H4**: Train-only 3-tier cost-model calibration (`direct_div` vs `scc_dyadic` vs `scc_bucket`) generalizes to an independent Held-Out Test split (unseen topologies and unseen trip-count distributions) with $\ge 0.95\times$ worst-case speedup vs `direct_div`.

### T — Tests & Verification
- **ASan + UBSan**: Compiled `gno_v85_scc_dyadic.c` with `-O2 -Wall -Wextra -Werror -fsanitize=address,undefined` on both portable (`-mno-avx512f`) and AVX-512DQ (`-march=native`) targets; smoke-tested all 6 modes with identical `state_xor_64 = 0x452a48a0720aef43` and zero sanitizer findings.
- **Independent Pure-Python Exact Oracle**: `python3 -m unittest tests/test_v80.py tests/test_v81.py tests/test_v82.py tests/test_v83.py tests/test_v84.py tests/test_v85.py -v` — **29/29 PASS** (`2.714s`), `0` bit-exact mismatches across scrambled DAG topologies (`fanout`, `chain`, `pipelines`, `tree`, `wcc`, `mono`), edge cases ($T_b \in \{0, 1, 65535\}$, all-zero batch, $B=1$, $B=17$, `tx_abort_every` $\in \{0, 1, 3, 4, 5, 7, 10\}$), and all 36 benchmark scenarios.

### D — Data & Results

#### 1. Train vs. Held-Out Test 3-Tier Cost-Model Calibration (`cost-model-calibration-v85.csv`)
Grid search was performed strictly on the 24-case Train split (`fanout`, `chain`, `wcc`, `mono` $\times$ 6 distributions, `B=1024`, `reps=7`), selecting `grid_600_200_250_u32` (`w_sq=600, w_apply=200, w_gather=250, max_bucket_u=32`), then evaluated once on the 20-case unseen Held-Out Test split (`pipelines`, `tree`, `fanout_1x4_to_5x4_d24`, `mono_1x32_d32` $\times$ `tiny_t0_3`, `prio8_highpop`, `uniform_0_63`, `sparse_zero_50pct`, `high_t_4095`):

| Split | Candidate | Cases | No-Regress ($\ge 0.95\times$ vs direct) | Near-Oracle ($\ge 0.95\times$ vs best) | Gmean vs Direct | Worst vs Direct | Gmean vs Oracle | Worst vs Oracle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | `default_1800_650_500_u32` | 24 | 24/24 | 18/24 | 16.61× | 1.000× | 0.717 | 0.108 |
| Train | `grid_600_200_250_u32` (winner) | 24 | 24/24 | 21/24 | 19.68× | 1.000× | 0.850 | 0.122 |
| Held-Out Test | `default_1800_650_500_u32` | 20 | 20/20 | 14/20 | 47.34× | 1.000× | 0.735 | 0.094 |
| Held-Out Test | `WINNER_grid_600_200_250_u32` | 20 | **20/20** | **18/20** | **62.27×** | **1.000×** | **0.967** | **0.559** |

#### 2. Paired AB/BA Divergent Benchmark Highlights (`scc-dyadic-v85.csv`, `B=1024`, `reps=15`, `10%` TX abort, `compile_us` included)

| Topology | Distribution | `direct_div` (us) | `simt_pred` (us) | `mono_dyadic` (us) | `scc_dyadic` (us) | `scc_bucket` (us) | `auto` (us / tier) | `auto` vs `direct` | `auto` vs `mono` | `auto` Gops/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `fanout_1x8_to_7x8_d63` | `prio4_highpop` | 141,533.6 | 44,986.5 | 5,076.2 | 1,195.9 | 410.1 | 402.0 (`scc_bucket`) | **352.05×** | **12.63×** | 136.40 |
| `fanout_1x8_to_7x8_d63` | `heavy_tail_5pct` | 11,340.2 | 17,705.3 | 1,109.0 | 472.3 | 1,078.6 | 485.6 (`scc_dyadic`) | **23.35×** | **2.28×** | 12.96 |
| `fanout_1x8_to_7x8_d63` | `zipf_1_1024` | 3,037.4 | 16,376.4 | 1,052.1 | 423.0 | 964.2 | 440.9 (`scc_dyadic`) | **6.89×** | **2.39×** | 3.73 |
| `fanout_1x8_to_7x8_d63` | `uniform_1_1023` | 232,649.4 | 41,777.0 | 3,420.1 | 1,044.3 | 13,591.2 | 1,071.8 (`scc_dyadic`) | **217.06×** | **3.19×** | 75.99 |
| `pipelines_4x_8to8_d63` | `prio4_highpop` | 93,026.8 | 21,639.1 | 3,166.3 | 991.1 | 312.6 | 303.1 (`scc_bucket`) | **306.95×** | **10.45×** | 170.70 |
| `pipelines_4x_8to8_d63` | `uniform_1_1023` | 144,685.2 | 21,234.8 | 2,495.2 | 932.5 | 7,915.2 | 939.8 (`scc_dyadic`) | **153.95×** | **2.66×** | 85.33 |
| `tree_2_2_4_d63` | `prio4_highpop` | 94,197.6 | 24,508.8 | 3,096.4 | 1,236.5 | 423.5 | 414.2 (`scc_bucket`) | **227.43×** | **7.48×** | 123.16 |
| `wcc_8x8_d63` | `prio4_highpop` | 128,379.5 | 40,806.3 | 5,133.7 | 774.5 | 256.1 | 243.4 (`scc_bucket`) | **527.47×** | **21.09×** | 201.33 |
| `chain_8x8_d63` | `prio4_highpop` | 130,610.4 | 46,312.4 | 7,209.1 | 4,442.1 | 1,054.5 | 1,042.8 (`scc_bucket`) | **125.25×** | **6.91×** | 49.30 |
| `chain_8x8_d63` | `zipf_1_1024` | 5,576.8 | 12,653.2 | 1,251.9 | 874.1 | 3,713.5 | 869.7 (`scc_dyadic`) | **6.41×** | **1.44×** | 2.15 |
| `mono_1x63_d63` (bound) | `tiny_t0_3` | 367.4 | 69.5 | 525.5 | 518.7 | 441.7 | 366.8 (`direct_div`) | **1.00×** | 1.43× | 0.63 |
| `mono_1x63_d63` (bound) | `uniform_1_1023` | 136,837.6 | 39,140.1 | 4,823.2 | 4,766.9 | 187,864.5 | 4,837.8 (`scc_dyadic`) | **28.29×** | 1.00× | 16.44 |

Full 36-scenario raw measurements are in `experiments/v85/scc-dyadic-v85.csv`.

### C — Conclusions & Honest Boundaries
- **H1 Confirmed**: On `fanout_1x8_to_7x8_d63`, `scc_dyadic` beats `mono_dyadic` by **2.35×–3.28×** on `heavy_tail_5pct`, `zipf_1_1024`, and `uniform_1_1023`, and beats `direct_div` by **7.18×–222.78×** and `simt_pred` by **37.49×–40.00×**, with `0` bit-exact mismatches.
- **H2 Confirmed**: On `prio4_highpop`, `scc_bucket` beats `scc_dyadic` by **1.95×** (`mono`) to **4.21×** (`chain`), reaching **201.33 Gops/s** on `wcc_8x8_d63` (**527.47×** vs `direct_div`, **21.09×** vs `mono_dyadic`).
- **H3 Confirmed (plus new boundary discovery)**:
  1. On high-unique distributions (`uniform_1_1023`), `scc_bucket` degrades severely (**0.025×–0.118×** vs `scc_dyadic`), and `MODE_AUTO` cleanly avoids it.
  2. **Important Discovery on `tiny_t0_3`**: Across all 6 topologies on `tiny_t0_3` ($T_{\max}=3$), vectorized `simt_pred` (`66.5–71.9 us`) outperforms scalar `direct_div` (`367.4–1,991.3 us`), `scc_dyadic`, and `scc_bucket` because 3 SIMD lockstep iterations across 1024 lanes cost far less than scalar per-lane loops or matrix setup. `MODE_AUTO` currently selects among `{direct_div, scc_dyadic, scc_bucket}` and never regresses vs `direct_div` (all 36 scenarios $\ge 0.978\times$), but adding `simt_pred` as a 4th tier for ultra-low $T_{\max}$ is a clear next optimization.
- **H4 Confirmed**: Calibrated `grid_600_200_250_u32` achieved **20/20** non-regression (`worst_vs_direct = 1.000×`) and **0.967** geometric mean ratio to the 3-tier oracle (`62.27×` gmean vs `direct_div`) on the unseen Held-Out Test split.

### U — Uncertainties & Next Steps
- **Physical GPU validation**: `gno_v85_scc_dyadic_megakernel.cu` needs compilation and profiling on an actual CUDA GPU to measure SMEM bank conflicts, `__ballot_sync` divergence savings, and global memory coalescing vs. CPU AVX-512 emulation.
- **Next hypothesis (`v8.6`)**: Add `simt_pred` as a 4th tier in `MODE_AUTO` for low-$T_{\max}$ loops, and integrate `v8.5` divergent SCC dyadic/bucket lowering into a mixed linear/non-linear IR compiler (combining `v8.4` mixed-IR fusion with `v8.5` divergent trip counts).

## Reproducibility
```bash
python3 -m unittest tests/test_v80.py tests/test_v81.py tests/test_v82.py tests/test_v83.py tests/test_v84.py tests/test_v85.py -v
python3 -m experiments.v85.cli --reps 15 --cal-reps 7 --batch 1024
```
