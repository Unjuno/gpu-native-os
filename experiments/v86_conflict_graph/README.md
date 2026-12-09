# GNO-CONFLICT-GRAPH-TENSOR-ISA (v8.6)

Taint-Gated Out-of-Order Conflict-Graph Independent-Set Commit, Commutative Atomic Memory Opcodes, and L1-Tiled Blind-Write Fast Path over Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ Multi-Block Tensor-ISA Execution.

## 1. Architectural Overview

v8.6 extends v8.5 (`GNO-OCC-WAVE-TENSOR-ISA`) to break the **head-of-line prefix-commit bottleneck** of speculative OCC waves while preserving **100% bit-for-bit exact strict-serial (`0..B-1`) equivalence**:

1. **20-Opcode Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ ISA (`gno_v86_conflict_graph_isa.h`)**:
   - Retains all 18 v8.4/v8.5 opcodes (8 affine `0..7`, 8 non-linear barrier `8..15`, `OP_LOAD_IND=16`, `OP_STORE_IND=17`).
   - Adds two commutative atomic memory opcodes:
     - `OP_ATOMIC_ADD_IND = 18`: `mem[(reg[dst] + imm) & mem_mask] += reg[src] (mod 2^64)`
     - `OP_ATOMIC_XOR_IND = 19`: `mem[(reg[dst] + imm) & mem_mask] ^= reg[src]`
   - Intra-transaction read-your-own-atomic-writes replay (`TxLog`) replays ordered `STORE`/`ATOMIC_ADD`/`ATOMIC_XOR` operations on reads so every speculative context observes exact strict-serial semantics.

2. **Sound Compile-Time Monotone Load-Taint Analysis (`analyze_addr_load_taint`)**:
   - Fixed-point dataflow pass over the CFG proving whether any `OP_LOAD_IND` value can taint any memory address register (`LOAD_IND`, `STORE_IND`, `ATOMIC_ADD_IND`, `ATOMIC_XOR_IND`) or conditional branch (`BRANCH_BIT`, `BRANCH_LT`, `LOOP_DEC`).
   - When `addr_load_tainted == 0`, every aborted context's memory access addresses are invariant under re-execution, making out-of-order independent-set commit sound.
   - When `addr_load_tainted == 1`, v8.6 automatically falls back to v8.5's strict prefix-commit path with zero safety violations.

3. **3-Channel $O(1)$ Generation-Stamped Conflict-Graph Independent-Set Commit (`MODE_OCC_INDEP_SET`)**:
   - Replaces v8.5's prefix-stop commit scan with a single-pass independent-set commit using three generation-stamped epoch arrays (`comm_wr_gen`, `abort_rd_gen`, `abort_wr_gen` + `abort_wr_kind` tracking `ADD_ONLY` / `XOR_ONLY` / `NON_COMM`):
     - **RAW**: a context aborts if any read address was written by an earlier committed or earlier aborted context in the wave.
     - **WAR**: a context aborts if any write/atomic address was read by an earlier aborted context in the wave.
     - **WAW**: a context aborts if any write/atomic address was written by an earlier aborted context in the wave, **except** when both operations are of the same commutative monoid (`ADD_ONLY` with `ATOMIC_ADD`, or `XOR_ONLY` with `ATOMIC_XOR`).
   - Non-conflicting contexts commit out-of-order past earlier aborts (`ooo_commits`), while aborted contexts are compacted into the remaining queue in ascending index order for the next wave.

4. **Profile-Guided Hardware & Algorithmic Optimizations**:
   - **`mem_words`-aware initial window cap**: caps `cur_W <= min(indep_init_window, max(min_window, mem_words / 2))` to avoid oversized speculative probes on small hot tables.
   - **Branchless pre-compacted scatter**: pre-compacts committed `(c_src[j], c_dst[j])` once per wave before the 20-register scatter loop, removing data-dependent branches from the inner scatter hot path.
   - **L1-resident tiled blind-write / commutative-atomic fast path (`W_tile = 256`)**: when a CFG contains zero `OP_LOAD_IND` instructions (`has_any_load == 0`), executes all `B` contexts in L1D-friendly 256-context tiles with zero aborts and applies writes/atomics in strict ascending order.

## 2. Falsifiable Hypotheses (H)

- **H1 (Bit-Exact Equivalence & Safety)**: All 5 execution modes (`scalar_serial`, `occ_fixed_full`, `occ_prefix_v85`, `occ_indep_v86`, `auto`) produce bit-for-bit identical 64-bit state+PC+memory XOR hashes (`0` mismatches) against an independent Pure-Python 20-opcode strict-serial oracle across untainted KV, load-tainted branching, commutative atomic, and multi-block affine cycle workloads, including under ASan+UBSan.
- **H2 (Head-of-Line Conflict Elimination)**: On untainted indirect-memory workloads (`kv_untainted_*`, `cycle3_untainted_hot256`), `auto` / `occ_indep_v86` commits out-of-order past earlier aborts, reducing wave count and outperforming `occ_prefix_v85` on P50 latency across all contention regimes (`mem_words` $\in \{64, 256, 1024, 8192\}$).
- **H3 (Commutative Atomic / Blind-Write Scaling)**: On `atomic_hotkey_16` (`16`-word hot table, `OP_ATOMIC_ADD_IND` + `OP_ATOMIC_XOR_IND`), the L1-tiled single-wave blind fast path achieves `0.000x` recompute ratio and beats both `scalar_serial` and `occ_prefix_v85` by $> 1.25\times$.
- **H4 (Zero Regression on Tainted CFGs)**: On `kv_tainted_br_hot256` (`addr_load_tainted == 1`), compile-time taint analysis safely routes to `occ_prefix_v85` with zero correctness errors and no P50 latency regression.
- **H5 (Equal-Budget Policy Search Generalization)**: Under an equal evaluation budget (`budget = 16`), automated policy search (Random Search, Coordinate Ascent, Evolutionary Search) improves Train geomean latency over `v86_auto_default`, and we test whether those gains generalize to a strictly separated Held-Out Test suite containing unseen contention regimes.

## 3. Testbed, Verification & Experimental Protocol (T)

- **Hardware & Environment**: `2x Intel(R) Xeon(R) 6985P-C` (`avx512f/dq/bw/vl`, `avx2`), `gcc`, `python3`. **`physical_gpu_ready = false`** (no `nvcc` or physical GPU present in sandbox; all timings are CPU-emulated host measurements; emitted CUDA megakernel `gno_v86_conflict_graph_megakernel.cu` is a structural prototype, not GPU-benchmarked).
- **4-Tier Clean Compilation (`-Wall -Wextra -Werror`)**:
  - Native (`-O3 -march=native`): PASS (`NATIVE_OK`)
  - AVX2 (`-O3 -mavx2`): PASS (`AVX2_OK`)
  - Portable Scalar (`-O3 -mno-avx -mno-avx2 -mno-avx512f`): PASS (`SCALAR_OK`)
  - Sanitizer (`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`): PASS (`ASAN_OK`), verified with standalone C runtime driver across `B in {1, 7, 16, 33, 64, 129}`, all 5 modes, loops + RMW + `ATOMIC_ADD` + `ATOMIC_XOR` (`ASAN_UBSAN_V86_ALL_CLEAN`).
- **Oracle Verification (`tests/test_v86_conflict_graph.py`)**: 5/5 unit tests PASS (`0` mismatches vs. independent Pure-Python 20-opcode strict-serial oracle hashing `S`, `pc`, and `mem`).
- **Benchmarking Protocol**: Paired interleaved A/B measurement (`B = 1024`, `reps = 15`, exact two-sided sign-test `p`-values) for crossover evaluation (`crossover-v86.csv`), and strictly separated 4-workload Train vs. 4-workload Held-Out Test suites (`B = 1024`, `reps = 5`, `budget = 16`) for 3-way search comparison (`search-compare-v86.csv`).

## 4. Results & Decision Summary (D)

### 4.1 Paired Interleaved A/B Crossover (`crossover-v86.csv`, `B = 1024`, `reps = 15`, P50 $\mu\text{s}$)

| Workload | `mem_words` | `tainted` | `scalar_serial` | `occ_fixed_full` | `occ_prefix_v85` | `auto` (v8.6) | `auto` P95 | `auto` M tx/s | vs `scalar` | vs `v8.5` (`wins/15`, `p`) | vs `occ_fixed` | `ooo_commits` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kv_untainted_hot64` | 64 | 0 | 461.34 | 12489.05 | 581.28 | **519.78** | 1200.73 | 1.970 | 0.888x | **1.118x** (13/15, `p=0.0074`) | 24.028x | 7 |
| `kv_untainted_hot256` | 256 | 0 | 474.36 | 6477.68 | 575.00 | **491.88** | 1345.77 | 2.082 | 0.964x | **1.169x** (11/15, `p=0.1185`) | 13.169x | 825 |
| `kv_untainted_med1024` | 1024 | 0 | 474.31 | 3163.26 | 571.57 | **477.10** | 554.98 | 2.146 | 0.994x | **1.198x** (15/15, `p=6.1e-5`) | 6.630x | 877 |
| `kv_untainted_low8192` | 8192 | 0 | 477.20 | 1566.93 | 420.98 | **303.98** | 346.13 | 3.369 | **1.570x** | **1.385x** (15/15, `p=6.1e-5`) | 5.155x | 961 |
| `atomic_hotkey_16` | 16 | 0 | 347.91 | 194.33 | 140.73 | **105.92** | 129.06 | **9.668** | **3.285x** | **1.329x** (15/15, `p=6.1e-5`) | 1.835x | 0 (blind FP) |
| `cycle3_untainted_hot256` | 256 | 0 | 6484.77 | 40490.56 | 792.74 | **717.63** | 1035.42 | 1.427 | **9.036x** | **1.105x** (14/15, `p=0.0010`) | 56.422x | 10 |
| `kv_tainted_br_hot256` | 256 | 1 | 345.75 | 2699.33 | 387.43 | **372.96** | 436.99 | 2.746 | 0.927x | **1.039x** (11/15, `p=0.1185`) | 7.238x | 0 (v8.5 FB) |

### 4.2 Ablations & Equal-Budget 3-Way Search (`search-compare-v86.csv`, `B = 1024`, `reps = 5`, `budget = 16`)

| Method | Budget | Policy `(init_W, shrink, headroom, fb_thresh, blind_fp)` | Train Geomean ($\mu\text{s}$) | Held-Out Test Geomean ($\mu\text{s}$) | Train vs Scalar | Test vs Scalar |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `scalar_serial` | 0 | default | 673.25 | 580.21 | 1.000x | 1.000x |
| `occ_fixed_full` | 0 | default | 2739.10 | 2979.09 | 0.246x | 0.195x |
| `occ_prefix_v85` | 0 | default | 372.35 | 359.59 | 1.808x | 1.614x |
| `v86_no_blind_fp` (ablation) | 0 | `(512, 400, 1500, 12, 0)` | 356.80 | 364.50 | 1.887x | 1.592x |
| **`v86_auto_default`** | 0 | **`(512, 400, 1500, 12, 1)`** | **333.46** | **328.47** | **2.019x** | **1.766x** |
| `random_search_b16` | 16 | `(512, 700, 1500, 0, 1)` | 273.97 | 499.41 | 2.457x | 1.162x |
| `coord_ascent_b16` | 14 | `(128, 700, 1500, 0, 1)` | 236.27 | 497.57 | 2.850x | 1.166x |
| `evo_search_b16` | 16 | `(128, 400, 1200, 0, 1)` | 251.49 | 502.76 | 2.677x | 1.154x |

### 4.3 Hypothesis Verdicts

- **H1**: **PASS** — `0` mismatches across all 7 crossover workloads, all 8 Train/Test workloads, all 5 unit tests, and ASan+UBSan stress driver.
- **H2**: **PASS** — `auto` beats `occ_prefix_v85` on every untainted workload (`1.105x`–`1.385x`), cutting `kv_untainted_low8192` waves from `27` to `4` and recompute ratio from `0.695x` to `0.181x` (`1.570x` vs `scalar_serial`, `p=6.1e-5`).
- **H3**: **PASS** — `atomic_hotkey_16` reaches `105.92 us` (`9.668 M tx/s`), `3.285x` vs `scalar_serial` and `1.329x` vs `occ_prefix_v85` (`15/15`, `p=6.1e-5`), with `0.000x` recompute.
- **H4**: **PASS** — `kv_tainted_br_hot256` safely falls back to `occ_prefix_v85` (`372.96 us` vs `387.43 us`, `1.039x`, zero regression).
- **H5**: **FAIL (Valuable Negative Finding)** — All 3 equal-budget search methods improved Train geomean (`236–274 us` vs `333.46 us`) by setting `serial_fallback_thresh = 0`, which **severely overfit** and regressed Held-Out Test to `497–503 us` vs `v86_auto_default`'s `328.47 us` (`1.766x` vs scalar). We therefore retain `v86_auto_default` (`serial_fallback_thresh = 12`) as the production default.

## 5. Competing Hypotheses & Negative Findings (C)

1. **Automated Policy Search Overfitting (`serial_fallback_thresh = 0`)**: Because the Train suite had `mem_words >= 128`, disabling serial fallback eliminated fallback overhead on Train workloads and boosted Train geomean by `21%–41%`. However, on the unseen Held-Out `te_kv_hot64` workload (`mem_words = 64`), disabling serial fallback caused repeated high-contention OOO waves, degrading Held-Out Test geomean by `~52%`. This demonstrates why strict Train/Held-Out separation and keeping a conservative fallback guardrail are essential.
2. **Extreme-Contention CPU Scalar Crossover**: On single-block, high-contention scalar-light RMW tables (`kv_untainted_hot64` at `mem_words = 64` and `kv_tainted_br_hot256`), `scalar_serial` (`461.34 us` / `345.75 us`) remains slightly faster than `auto` (`519.78 us` / `372.96 us`, `0.888x` / `0.927x`) on CPU because speculative logging + wave setup overhead exceeds SIMD gains when almost every context conflicts and falls back serially. On `kv_untainted_med1024`, `auto` reaches parity (`477.10 us` vs `474.31 us`, `0.994x`), and wins decisively once `mem_words >= 8192`, arithmetic intensity rises (`cycle3_untainted_hot256`, `9.036x`), or blind/commutative atomics apply (`atomic_hotkey_16`, `3.285x`).
3. **Commit Scatter Cost on Mid-Contention OOO Waves**: Before optimization, data-dependent branching inside the 20-register scatter loop (`commit_us = 115.89 us`) and untiled `1024`-wide blind fast-path execution (`160.86 us`) dominated runtime; pre-compacted scatter (`82.76 us`) and `W_tile = 256` L1 tiling (`105.92 us`) resolved the primary bottlenecks, though further SIMD gather/scatter specialization could reduce `commit_us` further on mid-contention waves.

## 6. Uncertainties & Future Work (U)

- **Physical GPU Validation Pending (`physical_gpu_ready = false`)**: The generated CUDA prototype (`gno_v86_conflict_graph_megakernel.cu`) has not been compiled with `nvcc` or benchmarked on physical GPU hardware. Warp-level ballot compaction, shared-memory epoch tables, and HBM atomic throughput may shift optimal tile sizes and fallback thresholds on real GPUs.
- **Taint Analysis Granularity**: Current compile-time taint analysis is flow-insensitive over the CFG. A path- or block-sensitive taint pass could unlock OOO independent-set commit for programs that have a tainted branch only in a cold/unreachable or non-memory phase.
- **Distribution-Aware Policy Search**: Future policy tuning should either include extreme-contention (`mem_words <= 64`) regimes in the training distribution or optimize a worst-case / CVaR-regularized objective rather than pure geomean latency.

## 7. Reproduction

```bash
python3 -m unittest tests/test_v86_conflict_graph.py -v
python3 -m experiments.v86_conflict_graph.experiment
```
