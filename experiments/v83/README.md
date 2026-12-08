# v8.3 `GNO-CFG-TENSOR-ISA`: Dynamic PC-Bucket Stream Compaction, $O(K)$ Fill-In-Gated Basic-Block Fusion, and $O(\log T)$ Dyadic Self-Loop Collapsing for Divergent OS Control Flow Graphs

> **Hardware Scope Notice (`physical_gpu_ready = false`)**: All wall-clock timings below were measured on a CPU-only container (`2x Intel(R) Xeon(R) 6985P-C` with AVX-512DQ / AVX2 / Scalar; no `nvcc` and no physical GPU present). A reference CUDA SM80+/SM90+ megakernel (`gno_v83_cfg_megakernel.cu`) is emitted structurally, but has **not** been compiled with `nvcc` or benchmarked on physical GPU hardware. Do not extrapolate CPU-emulated timings directly to physical GPU silicon.

## Motivation & First-Principles Architecture

- **v8.1 (`GNO-HYBRID-TENSOR-ISA`, PR #128)** unified exact $\mathbb{Z}/2^{64}\mathbb{Z}$ affine matrix fusion with 8 non-linear barrier opcodes (`XOR, XORI, AND, ANDI, OR, SHLI, SHRI, CMOV_LT`), assuming uniform loop trip counts $T$.
- **v8.2 (`GNO-DIVERGENT-TENSOR-ISA`, PR #135)** generalized exact matrix-power compilation to arbitrary per-context trip counts $T_b$ via a shared dyadic power basis $P_j = M^{2^j}$ and active-context compaction, assuming a single pure-affine loop block.

Real GPU-native OS kernels (packet/syscall classifiers, transactional state machines, page-table walkers with TLB hash epilogues, retry loops) are **multi-block Control Flow Graphs (CFGs)** combining data-dependent dynamic branches (`BRANCH_BIT`, `BRANCH_LT`), early halts (`HALT`), non-linear barrier blocks, and data-dependent bounded self-loops (`TERM_LOOP_DEC`). Conventional SIMT execution (`simt_divergent`) serializes every active basic block across all lanes at every superstep.

`v8.3` introduces four first-principles mechanisms:

1. **Dynamic PC-Bucket Stream Compaction (`cfg_pc_compact`)**: At each superstep, partition active non-halted contexts by `pc[b]` into contiguous micro-batches via $O(B)$ counting-sort gather/scatter, execute each non-empty PC bucket with zero branch divergence, and immediately retire halted contexts.
2. **$O(K)$ Pre-Fusion Fill-In Gate for CFG Basic Blocks**: An affine segment of length $K$ touching $r$ distinct registers produces up to $r^2$ non-zeros when fused into a $64\times 64$ matrix. For non-loop basic blocks, fusion is gated on $r^2 \le 2K$ (and $K \ge \text{min\_blk\_instr\_for\_fuse}$); otherwise the block executes directly via zero-compile-cost AVX-512 vectorized `exec_raw_slice_contig` on the compacted PC bucket.
3. **Exact $O(\log T)$ Dyadic Self-Loop Collapsing (`cfg_dyadic`)**: Whenever a pure-affine `TERM_LOOP_DEC` self-loop block (whose body does not write `cond_reg`) has `t_max >= min_t_for_dyadic`, collapse all per-context remaining iterations $t_b = \min(\max(1, R_{\text{cond}}[b]), \text{rem\_steps}[b])$ in a single superstep via shared dyadic powers $P_{k,j} = M_k^{2^j} \bmod 2^{64}$ + active-context compaction, preserving exact step-budget truncation semantics.
4. **Equal-Budget 3-Way Policy Search Comparison**: Compare **Random Search**, **Coordinate Ascent**, and **Evolutionary Search** under an identical evaluation budget ($N_{\text{eval}} = 16$) on strictly disjoint Train and Held-Out Test CFG suites.

---

## H — Falsifiable Hypotheses

- **H1 (Exactness & Portability)**: All 5 execution modes (`scalar_cfg`, `simt_divergent`, `cfg_pc_compact`, `cfg_dyadic`, `auto`) produce **0 bit-level mismatches** (hashing both final register state `S[0..63][0..B-1]` and final `pc[0..B-1]`) against an independent Pure-Python exact $\bmod 2^{64}$ CFG scalar ISA oracle across branching hybrid CFGs, bounded self-loops with step truncation (`c = 0, 1, 200 > max_steps`), transactional aborts, 3 ISA build tiers (AVX-512, AVX2, Scalar), and ASan/UBSan.
- **H2 (Branch-Divergent Multi-Block CFG Speedup)**: With $O(K)$ fill-in-gated PC-bucket compaction, `auto` outperforms both `scalar_cfg` and `simt_divergent` on multi-block branching OS CFGs (`packet_router_8blk`, `syscall_fsm_6blk_hybrid`).
- **H3 (Dyadic Self-Loop Collapsing inside Multi-Block CFGs)**: On multi-block CFGs with heavy-tailed, Zipfian, or uniform bounded self-loops followed by non-linear epilogues and branches (`pagewalk_*`, `retry_*`), `cfg_dyadic` collapses `233–257` supersteps to `3` supersteps and significantly beats `cfg_pc_compact`, `scalar_cfg`, and `simt_divergent`.
- **H4 (Equal-Budget Search Method Comparison)**: Compare Random Search, Coordinate Ascent, and Evolutionary Search ($N_{\text{eval}} = 16$) on strictly disjoint Train / Held-Out Test CFG suites to evaluate whether structured search beats uniform random search after first-principles algebraic gating.

---

## T — Testbed, Verification & Experimental Protocol

- **Environment**: `2x Intel(R) Xeon(R) 6985P-C` (AVX-512F/DQ/BW/VL, AVX2), `gcc`, `python3`, `physical_gpu_ready = false`.
- **Correctness & Memory Safety**:
  - `python3 -m unittest tests/test_v83.py -v`: **4/4 OK** (`0` mismatches vs. independent Pure-Python CFG scalar oracle across all 5 modes, branching hybrid CFGs, dyadic self-loop + step-budget truncation, cross-tier AVX-512 / AVX2 / Scalar builds, and CUDA megakernel emitter).
  - 4-tier clean builds (`-Wall -Wextra -Werror`): Native AVX-512 (`NATIVE_OK`), AVX2 (`AVX2_OK`), Pure Scalar (`SCALAR_OK`), ASan+UBSan (`ASAN_OK`).
  - ASan+UBSan runtime driver (`B in {1, 7, 16, 33, 64, 129}`, `delta in {0, 1}`, all 5 modes, `init_pc` mix including `HALT`, `cnt = 0, 1, 150 > max_steps=64`): **`ASAN_UBSAN_ALL_CLEAN`**.
- **Benchmarking**:
  - **Paired Interleaved A/B Crossover** (`crossover-v83.csv`): `B = 1024`, `reps = 15`, 7 OS CFG workloads, reporting P50 & P95 total latency, compile/exec/abort breakdown, supersteps, dyadic collapses, and exact two-sided binomial sign-test `p`-values.
  - **Equal-Budget 3-Way Search Comparison** (`search-compare-v83.csv`): `B = 1024`, `reps = 5`, `budget = 16` evaluations per method on strictly disjoint Train (4 CFGs) vs. Held-Out Test (4 CFGs).

---

## D — Results & Hypothesis Decisions

### Paired Interleaved A/B Crossover (`B = 1024`, `reps = 15`, P50 / P95 total $\mu\text{s}$)

| Workload | `auto` Selected | Supersteps (`simt` $\to$ `auto`) | `scalar_cfg` P50 ($\mu\text{s}$) | `simt_divergent` P50 ($\mu\text{s}$) | `cfg_pc_compact` P50 ($\mu\text{s}$) | `auto` P50 / P95 ($\mu\text{s}$) | `auto` vs `scalar` (`wins/15`, `p`) | `auto` vs `simt` | `auto` vs `pc_compact` (`wins/15`, `p`) |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `packet_router_8blk` | `cfg_pc_compact` | 4 $\to$ 4 | 549.05 | 518.13 | 189.56 | **193.61** / 235.91 | **2.84×** (15/15, `6.1e-5`) | **2.68×** | 0.98× (8/15, `1.000`) |
| `syscall_fsm_6blk_hybrid` | `cfg_pc_compact` | 12 $\to$ 12 | 521.43 | 2568.35 | 335.69 | **303.03** / 327.85 | **1.72×** (15/15, `6.1e-5`) | **8.48×** | 1.11× (14/15, `9.8e-4`) |
| `pagewalk_heavy_tail_hot16` | `cfg_dyadic` | 257 $\to$ **3** | 1752.22 | 26014.65 | 1121.24 | **820.83** / 977.31 | **2.13×** (15/15, `6.1e-5`) | **31.69×** | **1.37×** (15/15, `6.1e-5`) |
| `pagewalk_zipf_hot16` | `cfg_dyadic` | 233 $\to$ **3** | 1391.15 | 26511.43 | 1041.05 | **854.49** / 1083.11 | **1.63×** (15/15, `6.1e-5`) | **31.03×** | **1.22×** (14/15, `9.8e-4`) |
| `retry_uniform_hot16` | `cfg_dyadic` | 257 $\to$ **3** | 16363.96 | 44552.81 | 4999.65 | **997.63** / 1149.18 | **16.40×** (15/15, `6.1e-5`) | **44.66×** | **5.01×** (15/15, `6.1e-5`) |
| `retry_uniform_dense` | `cfg_dyadic` | 257 $\to$ **3** | 17219.60 | 45806.68 | 8699.96 | **1374.36** / 3931.19 | **12.53×** (15/15, `6.1e-5`) | **33.33×** | **6.33×** (15/15, `6.1e-5`) |
| `tiny_branch_adv` | `cfg_pc_compact` | 2 $\to$ 2 | 208.04 | **14.63** | 17.06 | 16.90 / 23.90 | **12.31×** (15/15, `6.1e-5`) | 0.87× | 1.01× (9/15, `0.607`) |

*All 5 modes produced bit-identical `state_xor_64` on every workload. Peak effective throughput: `12.223 G eff-ops/s` on `retry_uniform_hot16`.*

### Before vs. After First-Principles $O(K)$ Fill-In Gate Ablation (Captured During Development)
Before adding the $r^2 \le 2K$ fill-in gate to `compile_cfg_blocks`, eagerly fusing 48–64 instruction non-loop basic blocks touching 16–20 registers expanded 64 ops into ~256 NNZ CSR ops and paid `110–153 us` compile overhead:
- `packet_router_8blk`: `compile_us` dropped **`152.63 us -> 3.12 us`**, P50 total **`657.27 us (0.92×) -> 193.61 us (2.84×)`** vs. `scalar_cfg`.
- `syscall_fsm_6blk_hybrid`: `compile_us` dropped **`110.25 us -> 2.40 us`**, P50 total **`718.26 us (0.80×) -> 303.03 us (1.72×)`** vs. `scalar_cfg`.
- `tiny_branch_adv`: removing the `max_steps <= 2 -> scalar_cfg` fallback improved P50 total **`193.87 us (1.00×) -> 16.90 us (12.31×)`**.

### Equal-Budget 3-Way Search Comparison (`search-compare-v83.csv`, `B = 1024`, `reps = 5`, `budget = 16`)

| Method | Budget | Found Policy `(dens‰, comp‰, fuseK, minT, delta)` | Train Geomean ($\mu\text{s}$) | Train vs `scalar` | Held-Out Test Geomean ($\mu\text{s}$) | Held-Out Test vs `scalar` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `scalar_baseline` | 0 | `(350, 700, 8, 4, 1)` | 1218.10 | 1.000× | 1811.82 | 1.000× |
| `cfg_pc_compact_only` | 0 | `(350, 700, 8, 4, 1)` | 529.21 | 2.302× | 708.49 | 2.557× |
| `v83_no_delta` (ablation) | 0 | `(350, 700, 8, 4, 0)` | 433.48 | 2.810× | 514.04 | 3.525× |
| `v83_auto_default` | 0 | `(350, 700, 8, 4, 1)` | **364.16** | **3.345×** | 463.12 | 3.912× |
| **`random_search_b16`** | **16** | **`(450, 500, 4, 2, 1)`** | 375.92 | 3.240× | **442.46** | **4.095×** |
| `evo_search_b16` | 16 | `(450, 550, 4, 8, 1)` | 394.43 | 3.088× | 450.05 | 4.026× |
| `coord_ascent_b16` | 16 | `(550, 700, 16, 4, 1)` | 371.71 | 3.277× | 451.72 | 4.011× |

### Hypothesis Verdicts
- **H1**: **PASS** — `0` oracle mismatches across all 5 modes, 3 ISA tiers, and `ASAN_UBSAN_ALL_CLEAN`.
- **H2**: **PASS** — After adding the $O(K)$ fill-in gate, `auto` beats `scalar_cfg` `15/15` (`p=6.1e-5`) on both `packet_router_8blk` (`2.84×`) and `syscall_fsm_6blk_hybrid` (`1.72×`), and beats `simt_divergent` by `2.68×` and `8.48×`.
- **H3**: **PASS** — `cfg_dyadic` collapses `233–257` supersteps to `3` supersteps and beats `cfg_pc_compact` `14/15`–`15/15` (`p <= 9.8e-4`, `1.22×`–`6.33×`), `scalar_cfg` `15/15` (`1.63×`–`16.40×`), and `simt_divergent` (`31.03×`–`44.66×`).
- **H4**: **NUANCED / HONEST FINDING** — All 3 search methods improved Held-Out Test over `v83_auto_default` (`4.011×`–`4.095×` vs. `3.912×`), with **Random Search (`4.095×`) slightly outperforming Evolutionary (`4.026×`) and Coordinate Ascent (`4.011×`)** at `budget = 16`. First-principles algebraic gating (`2.848× -> 3.912×` Held-Out Test) delivered far more gain than black-box policy tuning (`3.912× -> 4.095×`).

---

## C — Competing Hypotheses & Honest Negative Findings

1. **Why eager matrix fusion regressed non-loop CFG blocks before the $O(K)$ gate**: Fusing a 48–64 instruction block over 16–20 registers creates a dense $16\times 16$ submatrix (`~256` NNZ), turning 64 operations into 256 operations plus `110–153 us` compile overhead. Vectorized AVX-512 execution of the raw instruction slice on the compacted PC bucket is strictly superior whenever $r^2 > 2K$ and the block is not a self-loop.
2. **Why `simt_divergent` edged `cfg_pc_compact` on `tiny_branch_adv` (`14.63` vs. `16.90 us`)**: With only 2 blocks and 4 instructions, the $O(B)$ counting-sort gather/scatter overhead slightly exceeds branchless lane-predicated execution.
3. **Why Random Search edged Coordinate Ascent & Evolutionary Search at `budget = 16`**: On a small 4-parameter discrete space where the first-principles gate already removed sharp performance cliffs, uniform exploration avoids local-basin noise from container timing variance.

---

## U — Uncertainties & Next Steps

- **Physical GPU Validation (`physical_gpu_ready = false`)**: On physical SM80+/SM90+ GPUs, warp-level ballot PC compaction (`__ballot_sync` + shared-memory prefix sum) and `wmma`/`wgmma` tensor cores will change the exact fill-in crossover constant ($r^2 \le c \cdot K$).
- **Multi-Block Loop Nesting & Dynamic Memory Pointers (v8.4 candidate)**: Extending dyadic collapsing to multi-block affine cycles (compiling $M_{\text{cycle}} = M_{k_m} \cdots M_{k_1} \bmod 2^{64}$) and integrating indirect scatter/gather memory pointers with transactional conflict detection.

## Reproduction

```bash
python3 -m unittest tests/test_v83.py -v
python3 -m experiments.v83.experiment
python3 -m experiments.v83.cli --reps 15 --batch-size 1024 --budget 16
```
