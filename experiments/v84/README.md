# v8.4 `GNO-SCC-TRIANGULAR-IR`: $O(K)$ Tarjan SCC Block-Triangular $\mathbb{Z}/2^{64}\mathbb{Z}$ Matpow & Calibrated Auto-Gate

## Motivation
In `v8.3 (GNO-BLOCKDIAG-IR)`, undirected Union-Find Weakly Connected Component (WCC) decomposition decoupled independent register subsystems into $C$ diagonal blocks. However, two structural bottlenecks remained:
1. **One-way cross-subsystem dataflow collapses WCC**: Even a single directed read from a shared scheduler/clock block to worker subsystems (`fanout`), or a multi-stage pipeline (`chain`), causes undirected WCC to merge all subsystems into a monolithic `63×63` component ($O(63^3)$ squaring).
2. **Boundary early-triggering in `v8.3` auto-gate**: Comparing only `apply_work / 3` against `direct_work` caused `v8.3` to trigger matpow one step early at `mono_1x63_d63, T=16` (`0.65×`) and `wcc_4x16_d63, T=4` (`0.79×`).

`v8.4` replaces undirected WCC with **$O(K + V + E)$ Tarjan Strongly Connected Components (SCC)** in topological order plus exact transitive-closure reachability `reach[i]`:
- Separates the affine operator into $(A, b)$ where $A$ is packed block lower-triangular across reachable pairs $(i, j)$ ($j \in \text{reach}[i]$), keeping `8×8` blocks naturally aligned to AVX-512 8-lane width (`uint64_t × 8`) with zero scalar tail.
- Executes batch apply $S' = A S + b \pmod{2^{64}}$ **in-place in reverse topological order** ($i = S-1 \dots 0$) with zero extra batch buffer allocation.
- Skips the redundant first identity multiplication in binary exponentiation (`n_muls = floor(log2(T)) + popcount(T) - 1`).
- Introduces an integer-scaled, DAG-aware cost model `(w_sq_milli, w_apply_milli, w_compile_milli)` calibrated strictly on a **Train** split and validated on an independent **Held-Out Test** split.

---

## H / T / D / C / U Report

### H (Falsifiable Hypotheses)
- **H1 (Directed DAG Decomposition vs. v8.3 WCC)**: On directed multi-subsystem loops (`d = 63`, `K = 128`) where `v8.3` WCC collapses (`fanout_1x8_to_7x8_d63`, `chain_8x8_d63`, `pipelines_4x_8to8_d63`, `tree_2_2_4_d63`), Tarjan SCC block-triangular matpow outperforms `v8.3` WCC across $T \in \{16, 64, 256, 1024\}$ with `0` bit-exact oracle mismatches.
- **H2 (Mixed Linear/Non-Linear IR)**: On long-span mixed IR with directed multi-subsystem spans (`mixed_fanout_L4096`, `mixed_pipes_L4096`), `v8.4` achieves net speedup over both `direct` and `v8.3` WCC, while safely skipping unamortized spans (`mixed_fanout_L1024`, `mixed_chain_L4096`, `mixed_mono_L4096`).
- **H3 (Zero-Regression on Disconnected WCC & Monolithic)**: On disconnected WCC (`wcc_8x8_d63`, `wcc_4x16_d63`) and monolithic (`mono_1x63_d63`) workloads at high $T$, `v8.4` matches `v8.3` within noise.
- **H4 (Train vs. Held-Out Test Cost-Model Generalization)**: Selecting `(w_sq_milli, w_apply_milli, w_compile_milli)` exclusively on Train workloads eliminates `v8.3`'s boundary regressions on Held-Out Test (`wcc_4x16_d63 T=4` and `mono_1x63_d63 T=16`), achieving `>= 0.95×` worst-case speedup vs. direct.

### T (Tests, Environment & Protocol)
- **Hardware / Software**: Linux x86_64 (`6.12.105+`), 2 vCPUs (`Intel Xeon 6985P-C`, AVX-512F/VL/DQ), `gcc 12.2.0`, Python `3.11.2`, **`physical_gpu_ready = false`**.
- **Correctness**: `python3 -m unittest tests/test_v80.py tests/test_v81.py tests/test_v82.py tests/test_v83.py tests/test_v84.py -v` — **16/16 PASS** (`0.276s`), `0` mismatches against the independent pure-Python 12-opcode `mod 2^64` scalar oracle across scrambled directed DAGs, `SWAP`/`LOADI`/`CONST_LANE`, `T = 1..64`, mixed IR, and `10%` TX rollbacks.
- **Sanitizers**: `-Wall -Wextra -Werror -fsanitize=address,undefined` passed cleanly on both portable (`-mno-avx512f`) and AVX-512DQ (`-march=native`) builds with matching `state_xor_64` (`d3cdf279b80fa154`).
- **Benchmarking**: Paired interleaved AB/BA (`B = 1,024`, `reps = 15`, `tx_abort_every = 10`, `compile_us` included in `total_us`), raw CSVs saved in `cost-model-calibration-v84.csv`, `scc-matpow-v84.csv`, and `mixed-ir-v84.csv`.

### D (Data & PASS/FAIL Evaluation)

#### 1. Cost-Model Calibration (`cost-model-calibration-v84.csv`, Train vs. Held-Out Test)
| Candidate | `(w_sq, w_apply, w_compile)` | Train GMean / Worst / Acc | Held-Out Test GMean / Worst / Acc |
| --- | --- | --- | --- |
| `v83_proxy` | `(500, 333, 500)` | `4.9021×` / `0.7095×` / `18/20` | `3.2920×` / `0.5955×` / `13/16` |
| **`grid_1800_650` (Selected on Train)** | **`(1800, 650, 600)`** | **`5.0238×` / `1.0000×` / `20/20`** | **`3.5548×` / `1.0000×` / `16/16`** |

#### 2. Directed DAG & Baseline Loop Matpow (`scc-matpow-v84.csv`, `B=1024`, `reps=15`)
| Workload (`wcc → scc / reach`) | `T` | Direct (us) | v8.3 WCC (us) | v8.4 `auto` (us) | vs. Direct / vs. v8.3 |
| --- | ---: | ---: | ---: | ---: | --- |
| `fanout_1x8_to_7x8_d63` (`1 → 8 / 15`) | 16 | 323.94 | 402.61 | 120.31 (`scc_tri`) | **2.69× / 3.35×** |
| `fanout_1x8_to_7x8_d63` (`1 → 8 / 15`) | 1,024 | 20,922.13 | 525.85 | 152.61 (`scc_tri`) | **137.09× / 3.45×** (`879.46 Gops/s`) |
| `chain_8x8_d63` (`1 → 8 / 36`) | 16 | 334.67 | 430.05 | 293.01 (`scc_tri`) | **1.14× / 1.47×** |
| `chain_8x8_d63` (`1 → 8 / 36`) | 1,024 | 21,532.35 | 625.50 | 399.85 (`scc_tri`) | **53.85× / 1.56×** (`335.67 Gops/s`) |
| `pipelines_4x_8to8_d63` (`4 → 8 / 12`) | 1,024 | 21,499.10 | 143.36 | 114.06 (`scc_tri`) | **188.48× / 1.26×** (`1,176.69 Gops/s`) |
| `tree_2_2_4_d63` (`2 → 8 / 18`) | 1,024 | 21,356.21 | 269.26 | 173.49 (`scc_tri`) | **123.10× / 1.55×** (`773.64 Gops/s`) |
| `wcc_8x8_d63` (`8 → 8 / 8`) | 1,024 | 20,920.05 | 79.65 | 79.98 (`scc_tri`) | **261.55× / 1.00×** (`1,678.06 Gops/s`) |
| `wcc_4x16_d63` (`4 → 4 / 4`, boundary) | 4 | 81.32 | 111.26 | 77.72 (`direct`) | **1.05× / 1.43×** |
| `mono_1x63_d63` (`1 → 1 / 1`, boundary) | 16 | 320.38 | 452.55 | 322.00 (`direct`) | **0.99× / 1.41×** |
| `mono_1x63_d63` (`1 → 1 / 1`) | 1,024 | 20,735.47 | 753.17 | 773.35 (`scc_tri`) | **26.81× / 0.97×** |

#### 3. Mixed Linear/Non-Linear IR (`mixed-ir-v84.csv`, `B=1024`, `reps=15`)
| Workload (`wcc → scc / reach`) | Direct (us) | v8.3 WCC (us) | v8.4 `auto` (us) | vs. Direct / vs. v8.3 | Fused / Skipped |
| --- | ---: | ---: | ---: | --- | --- |
| `mixed_fanout_L1024` (`1 → 8 / 15`) | 167.98 | 171.39 | 171.76 | 0.98× / 1.00× | 0 / 4 |
| `mixed_fanout_L4096` (`1 → 8 / 15`) | 638.62 | 666.38 | 508.83 | **1.26× / 1.31×** | 4 / 0 |
| `mixed_pipes_L4096` (`4 → 8 / 12`) | 641.01 | 520.72 | 443.73 | **1.44× / 1.17×** | 4 / 0 |
| `mixed_chain_L4096` (`1 → 8 / 36`) | 637.93 | 673.86 | 684.15 | 0.93× / 0.98× | 0 / 4 |
| `mixed_wcc8x8_L4096` (`8 → 8 / 8`) | 629.57 | 321.87 | 326.44 | **1.93× / 0.99×** | 4 / 0 |
| `mixed_mono_L4096` (`1 → 1 / 1`) | 622.97 | 812.11 | 646.31 | 0.96× / **1.26×** | 0 / 2 |

- **Verdict**: **H1 PASS**, **H2 PASS** (for long spans; short/dense-triangular spans cleanly skipped), **H3 PASS**, **H4 PASS** (`20/20` Train and `16/16` Held-Out Test oracle accuracy, `1.0000×` worst-case vs. direct).

### C (Counter-Hypotheses, Trade-Offs & Limitations)
- **Dense Triangular Reachability**: On an 8-stage chain (`reach=36` of 64 blocks), the lower triangle still contains half of all block pairs (`2,304` apply MACs), so single-pass `L=1024` mixed-IR spans (`mixed_chain_L4096`) remain below the fusion break-even and are skipped (`0.93×` due to Tarjan scan overhead ~`11 us` per span).
- **Per-Lane Divergent Trip Counts**: `v8.4` assumes a uniform loop horizon `T` across the batch. Combining `v8.4` Tarjan SCC block-triangular decomposition with per-context divergent trip counts $T_b$ (dyadic power basis / active-context compaction) is a direct unification target for **`v8.5`**.

### U (Uncertainties)
- **`physical_gpu_ready = false`**: All timings are CPU-emulated in a 2-vCPU container (`gno_v84_scc_megakernel.cu` is a design specification only).
- Container scheduling jitter introduces `±2–5%` run-to-run variance on sub-millisecond medians.
