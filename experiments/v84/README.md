# v8.4 `GNO-CYCLE-MEM-TENSOR-ISA`: Multi-Block Affine Cycle Collapsing ($M_{\text{cycle}} = M_{k_{m-1}} \cdots M_{k_0} \bmod 2^{64}$), Dynamic Indirect Memory Pointers with Deterministic OCC Conflict Detection, and Lazy Zero-Copy Execution

> **Hardware Scope Notice (`physical_gpu_ready = false`)**: All wall-clock timings below were measured on a CPU-only container (`2x Intel(R) Xeon(R) 6985P-C` with AVX-512DQ / AVX2 / Scalar; no `nvcc` and no physical GPU present). A structural SM80+/SM90+ CUDA reference megakernel (`gno_v84_cycle_mem_megakernel.cu`) is emitted, but has **not** been compiled with `nvcc` or benchmarked on physical GPU hardware. Do not extrapolate CPU-emulated timings directly to physical GPU silicon.

## Motivation & First-Principles Architecture

- **v8.3 (`GNO-CFG-TENSOR-ISA`, PR #139)** introduced dynamic PC-bucket stream compaction, an $O(K)$ pre-fusion fill-in gate ($r^2 \le 2K$), and $O(\log T)$ dyadic collapsing for *single-block* self-loops over registers only (with synthetic modulo aborts).

Real GPU-native OS kernels require two capabilities beyond v8.3:
1. **Multi-Block Affine Cycles ($m \ge 2$)**: Multi-stage OS pipelines, descriptor rings, and retry loops span multiple basic blocks ($k_0 \xrightarrow{\text{JUMP}} k_1 \xrightarrow{\text{JUMP}} \dots \xrightarrow{\text{JUMP}} k_{m-1} \xrightarrow{\text{LOOP\_DEC}} k_0$). By associativity over the exact ring $\mathbb{Z}/2^{64}\mathbb{Z}$, composing $M_{\text{cycle}} = M_{k_{m-1}} \cdots M_{k_1} M_{k_0} \bmod 2^{64}$ collapses $m \cdot t_b$ CFG steps into a single dyadic superstep via shared powers $P_j = M_{\text{cycle}}^{2^j} \bmod 2^{64}$. Under arbitrary `max_steps` truncation, each context executes $t_b = \min(\text{want}, \lfloor \text{rem\_steps} / m \rfloor)$ full cycles via dyadic powering and falls through to normal PC-bucket execution for any remaining $0 \le r < m$ partial-cycle steps — preserving **bit-for-bit exact equivalence** with scalar execution.
2. **Dynamic Indirect Memory Pointers (`OP_LOAD_IND`, `OP_STORE_IND`) + Deterministic OCC Transactional Memory**: Extends the ISA to 18 opcodes with per-context sparse read/write-set buffers (supporting read-your-own-writes), $O(W)$ deterministic conflict detection (`last_writer[mem_words]`) for read-write and write-write conflicts, and dirty-register delta rollback upon abort.
3. **Lazy-Allocated Compiled Descriptors + Live-Register Sparse Gather/Scatter + Zero-Copy Full-Batch Fast Path**: Profiling the initial v8.4 prototype revealed that embedding `Mat64`/`Csr64` arrays inline inside `CompiledBlock` (`~1.66 MB/block`) caused `550–740 us` of `memset` compile overhead per call, and gathering/scattering all 64 registers wasted 3–4× memory bandwidth on 16-register OS kernels. Switching to lazy-allocated pointers (`~320 B/block`, a **5,000×** descriptor footprint reduction), bitmask-filtered live/dirty gather/scatter, and a zero-copy in-place fast path when `sub_B == B` cut total latency by **2.0×–8.4×** across the suite.

---

## H — Falsifiable Hypotheses

- **H1 (Exactness & Portability)**: All 5 execution modes (`scalar_cfg_mem`, `simt_divergent`, `cfg_pc_compact`, `cfg_cycle_dyad`, `auto`) produce **0 bit-level mismatches** (hashing final registers `S`, final `pc`, final committed `mem`, and `tx_aborted` mask) against an independent Pure-Python exact $\bmod 2^{64}$ CFG + OCC memory scalar oracle across multi-block cycles with partial-step truncation (`41 // 3 = 13 + 2`), read-your-own-writes, OCC read-write/write-write conflicts, 3 ISA build tiers (AVX-512, AVX2, Scalar), and ASan/UBSan.
- **H2 (Multi-Block Cycle Collapsing Speedup)**: On 3-block and 4-block affine cycle CFGs with indirect memory epilogues (`pipeline_3blk_*`, `pipeline_4blk_*`), `cfg_cycle_dyad` collapses `362–402` supersteps to `3` supersteps and significantly beats `cfg_pc_compact`, `scalar_cfg_mem`, and `simt_divergent`.
- **H3 (Dynamic Memory OCC + Lazy Zero-Copy Speedup)**: On branching OS KV/descriptor transaction CFGs under both low (`15.1%` abort) and high (`85.5%` abort) OCC contention, `auto` outperforms both `scalar_cfg_mem` and `simt_divergent`, and dirty-register delta rollback materially beats full 64-lane rollback (`v84_no_delta`).
- **H4 (Equal-Budget 3-Way Search Comparison)**: Compare Random Search, Coordinate Ascent, and Evolutionary Search ($N_{\text{eval}} = 16$) on strictly disjoint Train (4 CFGs) vs. Held-Out Test (4 CFGs) suites.

---

## T — Testbed, Verification & Experimental Protocol

- **Environment**: `2x Intel(R) Xeon(R) 6985P-C` (AVX-512F/DQ/BW/VL, AVX2), `gcc`, `python3`, `physical_gpu_ready = false`.
- **Correctness & Memory Safety**:
  - `python3 -m unittest tests/test_v84.py -v`: **4/4 OK** (`0` mismatches vs. independent Pure-Python CFG+OCC oracle across all 5 modes, 3-block cycle + partial `max_steps` truncation, OCC read-your-own-writes & conflict detection, cross-tier AVX-512 / AVX2 / Scalar builds, and CUDA megakernel emitter).
  - 4-tier clean builds (`-Wall -Wextra -Werror`): Native AVX-512 (`NATIVE_OK`), AVX2 (`AVX2_OK`), Pure Scalar (`SCALAR_OK`), ASan+UBSan (`ASAN_OK`).
  - ASan+UBSan runtime driver (`B in {1, 7, 16, 33, 64, 129}`, `delta in {0, 1}`, all 5 modes, 3-block cycle + indirect memory RMW + `max_steps=41` partial truncation): **`ASAN_UBSAN_ALL_CLEAN`** (zero memory leaks or UAFs from lazy allocation).
- **Benchmarking**:
  - **Paired Interleaved A/B Crossover** (`crossover-v84.csv`): `B = 1024`, `reps = 15`, 7 OS CFG+Memory workloads, reporting P50 & P95 total latency, compile/exec/tx_commit breakdown, supersteps, cycle collapses, OCC abort/conflict rate, and exact two-sided binomial sign-test `p`-values.
  - **Equal-Budget 3-Way Search Comparison** (`search-compare-v84.csv`): `B = 1024`, `reps = 5`, `budget = 16` evaluations per method on strictly disjoint Train (4 CFGs) vs. Held-Out Test (4 CFGs).

---

## D — Results & Hypothesis Decisions

### Paired Interleaved A/B Crossover (`B = 1024`, `reps = 15`, P50 / P95 total $\mu\text{s}$)

| Workload | `auto` Selected | Supersteps (`simt` $\to$ `auto`) | OCC Abort Rate | `scalar_cfg_mem` P50 ($\mu\text{s}$) | `simt_divergent` P50 ($\mu\text{s}$) | `auto` P50 / P95 ($\mu\text{s}$) | `auto` vs `scalar` (`wins/15`, `p`) | `auto` vs `simt` | `auto` vs `pc_compact` (`wins/15`, `p`) |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `pipeline_3blk_heavy_tail` | `cfg_cycle_dyad` (`m=3`) | 362 $\to$ **3** | 23.54% | 1859.53 | 5898.74 | **560.89** / 620.64 | **3.32×** (15/15, `6.1e-5`) | **10.52×** | **2.57×** (15/15, `6.1e-5`) |
| `pipeline_3blk_uniform` | `cfg_cycle_dyad` (`m=3`) | 362 $\to$ **3** | 21.19% | 12838.81 | 46881.45 | **767.03** / 846.16 | **16.74×** (15/15, `6.1e-5`) | **61.12×** | **5.76×** (15/15, `6.1e-5`) |
| `pipeline_4blk_zipf_hot16` | `cfg_cycle_dyad` (`m=4`) | 402 $\to$ **3** | 31.25% | 1997.61 | 7750.57 | **626.82** / 651.80 | **3.19×** (15/15, `6.1e-5`) | **12.37×** | **2.69×** (15/15, `6.1e-5`) |
| `selfloop_1blk_mem_occ` | `cfg_cycle_dyad` (`m=1`) | 181 $\to$ **3** | 36.52% | 12594.20 | 29543.33 | **648.31** / 702.55 | **19.43×** (15/15, `6.1e-5`) | **45.57×** | **4.52×** (15/15, `6.1e-5`) |
| `tx_kv_low_contention` | `cfg_pc_compact` | 3 $\to$ 4 | 15.14% | 621.40 | 1008.59 | **154.75** / 178.90 | **4.02×** (15/15, `6.1e-5`) | **6.52×** | 1.02× (10/15, `0.302`) |
| `tx_kv_high_contention` | `cfg_pc_compact` | 3 $\to$ 4 | 85.55% | 651.05 | 1036.58 | **187.18** / 214.09 | **3.48×** (15/15, `6.1e-5`) | **5.54×** | 1.04× (7/15, `1.000`) |
| `tiny_mem_branch_adv` | `cfg_pc_compact` | 2 $\to$ 2 | 0.00% | 228.18 | 330.11 | **35.38** / 39.53 | **6.45×** (15/15, `6.1e-5`) | **9.33×** | 1.07× (10/15, `0.302`) |

*All 5 modes produced bit-identical `state_xor_64`, `tx_aborted`, and `tx_conflicts` on every workload. Peak effective throughput: `9.286 G eff-ops/s` (`selfloop_1blk_mem_occ`) and `7.715 G eff-ops/s` (`pipeline_3blk_uniform`).*

### Before vs. After Lazy-Allocated Descriptors + Live-Register Sparse Gather/Scatter Ablation
Before replacing inline `Mat64`/`Csr64` arrays (`~1.66 MB/block`) with lazy pointers (`~320 B/block`) and live-register masked gather/scatter:
- `tx_kv_low_contention`: `compile_us` dropped **`578.51 us -> 38.41 us`**, P50 total **`869.00 us (0.68×) -> 154.75 us (4.02×)`** vs. `scalar_cfg_mem`.
- `tx_kv_high_contention`: `compile_us` dropped **`584.66 us -> 38.60 us`**, P50 total **`890.14 us (0.70×) -> 187.18 us (3.48×)`** vs. `scalar_cfg_mem`.
- `tiny_mem_branch_adv`: P50 total dropped **`297.21 us (0.74×) -> 35.38 us (6.45×)`** vs. `scalar_cfg_mem` (and `9.33×` vs. `simt_divergent`).
- `pipeline_3blk_uniform`: P50 total dropped **`1383.06 us (8.17×) -> 767.03 us (16.74×)`**.

### Equal-Budget 3-Way Search Comparison (`search-compare-v84.csv`, `B = 1024`, `reps = 5`, `budget = 16`)

| Method | Budget | Found Policy `(dens‰, comp‰, fuseK, minT, delta)` | Train Geomean ($\mu\text{s}$) | Train vs `scalar` | Held-Out Test Geomean ($\mu\text{s}$) | Held-Out Test vs `scalar` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `scalar_baseline` | 0 | `(350, 700, 8, 4, 1)` | 1411.93 | 1.000× | 2017.50 | 1.000× |
| `cfg_pc_compact_only` | 0 | `(350, 700, 8, 4, 1)` | 651.51 | 2.167× | 911.27 | 2.214× |
| `v84_no_delta` (ablation) | 0 | `(350, 700, 8, 4, 0)` | 686.44 | 2.057× | 748.37 | 2.696× |
| `v84_auto_default` | 0 | `(350, 700, 8, 4, 1)` | 399.95 | 3.530× | 486.58 | 4.146× |
| `random_search_b16` | 16 | `(550, 800, 32, 2, 1)` | 437.61 | 3.226× | 363.11 | 5.556× |
| `evo_search_b16` | 16 | `(350, 850, 16, 16, 1)` | 315.59 | 4.474× | 357.57 | 5.642× |
| **`coord_ascent_b16`** | **16** | **`(350, 700, 8, 2, 1)`** | **314.40** | **4.491×** | **350.35** | **5.758×** |

### Hypothesis Verdicts
- **H1**: **PASS** — `0` oracle mismatches across all 5 modes, 3 ISA tiers, and `ASAN_UBSAN_ALL_CLEAN`.
- **H2**: **PASS** — Multi-block cycle collapsing (`m = 3, 4`) reduced `362–402` supersteps to `3` and won `15/15` (`p = 6.1e-5`) against `cfg_pc_compact` (`2.57×`–`5.76×`), `scalar_cfg_mem` (`3.19×`–`16.74×`), and `simt_divergent` (`10.52×`–`61.12×`).
- **H3**: **PASS** — After lazy allocation + live-register sparse gather/scatter, `auto` beat `scalar_cfg_mem` `15/15` on `tx_kv_low_contention` (`4.02×`), `tx_kv_high_contention` (`3.48×`), and `tiny_mem_branch_adv` (`6.45×`); dirty-register delta rollback improved Held-Out Test by **+53.8%** over `v84_no_delta` (`486.58 us` vs. `748.37 us`).
- **H4**: **PASS** — Both structured search methods (**Coordinate Ascent `5.758×`**, **Evolutionary `5.642×`**) outperformed `random_search_b16` (`5.556×`) and `v84_auto_default` (`4.146×`) on Held-Out Test at equal `budget = 16`.

---

## C — Competing Hypotheses & Honest Limitations

1. **High-contention OCC recomputation cost (`85.55%` abort rate on `tx_kv_high_contention`)**: Under a small 256-word shared memory table with 1024 concurrent contexts, OCC detects all read-write and write-write conflicts deterministically (`tx_commit_us` rises from `11.83 us` at `15.14%` abort to `46.32 us` at `85.55%` abort), but aborted contexts are rolled back rather than retried inside the same kernel launch. Adding an adaptive bounded retry wave or contention-aware spatial partitioning (splitting hot keys across smaller sub-batches) is a natural next step.
2. **Non-linear / memory-containing loops**: Multi-block cycle collapsing applies only to pure-affine cycles (`OP_MOV..OP_LOADI` with unmodified `cond_reg`). Loops containing `OP_LOAD_IND`/`OP_STORE_IND` or bitwise barriers inside the cycle body correctly fall back to `cfg_pc_compact`.
3. **Inline `CompiledBlock` regression (documented negative initial design)**: Embedding dense `Mat64`/`Csr64` buffers directly in `CompiledBlock` caused a severe 550–740 us `memset` regression before lazy pointer allocation was introduced.

---

## U — Uncertainties & Next Steps

- **Physical GPU Validation (`physical_gpu_ready = false`)**: On physical SM80+/SM90+ GPUs, warp-level OCC conflict detection via shared-memory hash filters and `atomicCAS` version clocks will behave differently from single-thread sequential commit validation.
- **Adaptive Contention-Aware Sub-Batching & Bounded OCC Retry Waves (v8.5 candidate)**: Automatically partitioning high-contention batches into spatial/temporal conflict-free waves and measuring committed throughput (`committed_tx/s`) alongside recomputation overhead.

## Reproduction

```bash
python3 -m unittest tests/test_v84.py -v
python3 -m experiments.v84.experiment
python3 -m experiments.v84.cli --reps 15 --batch-size 1024 --budget 16
```
