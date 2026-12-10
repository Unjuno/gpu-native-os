# GNO-UNIFIED-OCC-SCC-IR (v9.0)

Unifying Active-Subspace Tarjan SCC Block-Triangular Adaptive-Dispatch Tensor-ISA Compilation (`v8.9`) with Flow-Sensitive Taint-Gated Out-of-Order Conflict-Graph OCC Execution (`v8.6`) over Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ Multi-Block Programs.

## 1. Architectural Overview

`v9.0` bridges two previously separate tracks of `gpu-native-os`—the transactional conflict-graph OCC engine (`v86_conflict_graph`) and the active-subspace SCC block-triangular tensor-ISA compiler (`v8.9`)—while resolving two concrete bottlenecks identified in `v8.6`:

1. **Flat-Slab Active-Subspace Tarjan SCC Compiler + Gather-Amplification Adaptive Dispatch**:
   - Replaces `v8.6`'s monolithic `64×64` `Mat64` segment/cycle compilation and `O(64^3)` dyadic power squaring with compact active-subspace Tarjan SCC block-triangular plans (`SccPlan90`) and `O(d_act^3)` active-subspace squaring.
   - Stores component descriptors in an 8-byte `SccComp90` header backed by exact-size flat slabs (`in_reg_slab`, `coeff_slab`), eliminating a `33 KB`/component `calloc` bottleneck (a `~4,176x` per-component descriptor reduction) that otherwise hurt multi-component SCC topologies (`scc_wcc`: `0.849x -> 1.495x`, `scc_chain`: `0.654x -> 1.304x`).
   - Computes exact reachability gather-amplification ratio $\rho = \frac{\sum_c |\text{in}(c)|}{|\bigcup_c \text{in}(c)|}$ (`gather_amp_milli`), routing $\rho \le \rho_{\max}$ (default `2500`) to fused indexed AVX-512 gather-apply-scatter and $\rho > \rho_{\max}$ (e.g., transitive 8-stage chain $\rho = 4.50$) to vectorized AVX-512 `S_sub` staging.
2. **Sound Flow-Sensitive, Kill-Aware, Backward-`mem_reachable` Load-Taint Analysis (`analyze_addr_load_taint_v90`)**:
   - Pass 1 (Backward Fixed-Point): computes `can_reach_mem[b]` for every CFG block.
   - Pass 2 (Forward Flow-Sensitive Fixed-Point): tracks per-block `in_taint[b]`/`out_taint[b]` with exact KILL semantics on `OP_LOADI`, `OP_MOV`, `OP_SWAP`, and zero-immediate `OP_MULI`/`OP_ANDI`, and flags a load-tainted branch **only if** a memory operation is reachable from either branch target (`can_reach_mem[target_true] || can_reach_mem[target_false]`).
   - Unlocks 100% sound OOO independent-set commit on post-memory load-tainted branches and killed-taint register reuse (`taint_v86 = 1 -> taint_v90 = 0`), while preserving safe prefix-commit fallback on true load-tainted addresses and pre-memory branches (`taint_v90 = 1`).
3. **3-Channel OOO Conflict-Graph Commit, L1-Tiled Blind Fast Path & Work-Weighted Fallback**:
   - Retains `v8.6`'s 20-opcode exact $\mathbb{Z}/2^{64}\mathbb{Z}$ ISA (including commutative `OP_ATOMIC_ADD_IND` and `OP_ATOMIC_XOR_IND`), 3-channel generation-stamped OOO independent-set validator, L1-tiled blind-write fast path, and work-weighted adaptive serial fallback.

## 2. Falsifiable Hypotheses (H)

- **H1 (Bit-Exact Equivalence & Safety)**: All 6 execution modes (`scalar_serial`, `occ_fixed_full`, `occ_prefix_v85`, `occ_indep_v86`, `unified_v90`, `auto`) match an independent Pure-Python 20-opcode strict-serial oracle (`0` mismatches in $\mathbb{Z}/2^{64}\mathbb{Z}$) across Native AVX-512, AVX2, and Portable Scalar builds, and pass ASan+UBSan stress testing cleanly.
- **H2 (Flow-Sensitive Taint Unlock)**: On `kv_postmem_branch_hot256` and `kv_killed_taint_hot256`, `v9.0` proves `addr_load_tainted_v90 == 0` (vs. `v8.6`'s false positive `1`), unlocks OOO independent-set commit (`ooo_commits > 0`), and beats `v86_indep` by $> 1.4\times$ (`p < 0.01`) while keeping `kv_tainted_br_hot256` safely on prefix-commit (`taint_v90 == 1`).
- **H3 (Active-Subspace SCC & Gather-Amplification Dispatch in Transactional Cycles)**: On divergent multi-block affine cycle + KV RMW workloads (`scc_wcc_cycle_tx_hot256` $\rho=1.00$, `scc_chain_cycle_tx_hot256` $\rho=4.50$, `scc_dense_cycle_tx_hot256`), flat-slab active-subspace SCC compilation beats `v86_indep` by $> 1.25\times$ (`p < 0.01`) while routing WCC to fused (`6/0`) and chain to staged (`0/6`).
- **H4 (Equal-Budget Policy Search Generalization)**: Under equal evaluation budget (`budget = 16`) on strictly separated Train (6, `mem_words >= 128`) vs. Held-Out Test (6 unseen, including `mem_words = 32, 64` and unseen topologies), we compare pure-geomean searchers (`random`, `coord_ascent`, `evo`) against Distribution-Robust Minimax-Regret (`dr_coord_minimax_b16`).

## 3. Testbed & Verification Protocol (T)

- **Environment**: Linux x86_64, 2 vCPUs (`Intel(R) Xeon(R) 6985P-C`, AVX-512F/VL/DQ), `gcc 12.2.0`, Python `3.11.2`. **`physical_gpu_ready = false`** (CPU-only sandbox; `gno_v90_unified_occ_scc_megakernel.cu` is a structural reference specification not compiled with `nvcc` or GPU-benchmarked).
- **4-Tier Clean Compilation (`-Wall -Wextra -Werror`)**:
  - Native (`-O3 -march=native`): PASS
  - AVX2 (`-O3 -mavx2 -mno-avx512f`): PASS
  - Portable Scalar (`-O3 -mno-avx -mno-avx2 -mno-avx512f`): PASS
  - ASan + UBSan (`-O1 -g -fsanitize=address,undefined`): PASS on both `-march=native` and `-mno-avx512f` across `B in {1, 7, 16, 33, 64, 129}` and all 6 modes (`ASAN_UBSAN_V90_FLAT_SLAB_CLEAN`).
- **Unit & Oracle Tests**: `python3 -m unittest tests/test_v90_unified_occ_scc.py tests/test_v86_conflict_graph.py -v` — **11/11 PASS** (`0` bit-exact mismatches).
- **Benchmarking**: Paired interleaved AB/BA crossover & component ablation (`B = 1024`, `reps = 11`, two-sided sign test) and equal-budget (`budget = 16`, `reps = 5`) Train vs. Held-Out Test policy search.

## 4. Empirical Results (D)

### 4.1 Paired AB/BA Crossover & Ablation (`crossover-v90.csv`, `B = 1024`, `reps = 11`, P50 $\mu\text{s}$)

| Workload | `taint` (`v86->v90`) | `scalar` | `v85_prefix` | `v86_indep` | `v90_scc_only` | `v90_flow_only` | **`v90_full`** | `vs v86` (`wins`, `p`) | `vs scalar` | `scc` (`f/s`, $\rho$) | `ooo` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `kv_untainted_hot64` | `0->0` | 204.61 | 233.89 | 65.93 | 66.10 | 68.07 | **66.27** | 0.995x (`6/11`, `1.0`) | 3.088x | `0/0` (`1.00`) | 838 |
| `kv_untainted_hot256` | `0->0` | 204.33 | 80.32 | 62.51 | 63.05 | 62.85 | **61.52** | 1.016x (`8/11`, `0.227`) | 3.321x | `0/0` (`1.00`) | 917 |
| `kv_untainted_low8192` | `0->0` | 209.44 | 102.08 | 110.64 | 108.26 | 108.44 | **107.89** | 1.026x (`7/11`, `0.549`) | 1.941x | `0/0` (`1.00`) | 750 |
| `atomic_hotkey_16` | `0->0` | 207.24 | 68.74 | 50.03 | 50.49 | 50.32 | **50.13** | 0.998x (`5/11`, `1.0`) | 4.134x | `0/0` (`1.00`) | 0 |
| `kv_postmem_branch_hot256` | **`1->0`** | 198.69 | 207.50 | 193.37 | 194.47 | 117.30 | **102.23** | **1.891x** (`11/11`, `0.00098`) | 1.944x | `26/0` (`1.00`) | 950 |
| `kv_killed_taint_hot256` | **`1->0`** | 204.09 | 77.53 | 83.58 | 76.33 | 56.28 | **54.21** | **1.542x** (`11/11`, `0.00098`) | 3.765x | `0/0` (`1.00`) | 951 |
| `kv_tainted_br_hot256` | `1->1` | 204.49 | 202.55 | 199.84 | 202.57 | 203.52 | **200.08** | 0.999x (`5/11`, `1.0`) | 1.022x | `0/0` (`1.00`) | 0 |
| `scc_wcc_cycle_tx_hot256` | `0->0` | 2388.13 | 397.84 | 263.57 | 175.19 | 272.23 | **176.33** | **1.495x** (`11/11`, `0.00098`) | **13.543x** | `6/0` (`1.00`) | 938 |
| `scc_chain_cycle_tx_hot256` | `0->0` | 3464.08 | 412.34 | 324.89 | 258.48 | 313.24 | **249.15** | **1.304x** (`11/11`, `0.00098`) | **13.904x** | `0/6` (`4.50`) | 958 |
| `scc_dense_cycle_tx_hot256` | `0->0` | 2288.36 | 471.31 | 323.02 | 248.26 | 322.28 | **246.67** | **1.310x** (`11/11`, `0.00098`) | **9.277x** | `6/0` (`1.00`) | 930 |

### 4.2 Equal-Budget 4-Way Policy Search (`search-compare-v90.csv`, `B = 1024`, `reps = 5`, `budget = 16`)

| Method | Budget | Policy `(initW, shrink, headroom, fb, rho_max)` | Train Geomean ($\mu\text{s}$) | Held-Out Test Geomean ($\mu\text{s}$) | Train vs Scalar | Test vs Scalar | Test Worst vs Scalar |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `scalar_serial` | 0 | default | 314.09 | 322.82 | 0.988x | 1.004x | 0.991x |
| `occ_prefix_v85` | 0 | default | 83.40 | 149.59 | 3.720x | 2.167x | 0.915x |
| `v86_indep_default` | 0 | `(512,400,1500,12,off)` | 66.65 | 102.81 | 4.654x | 3.153x | 1.016x |
| **`v90_auto_default`** | 0 | **`(512,400,1500,12,2500)`** | **47.59** | **74.69** | **6.518x** | **4.339x** | **1.193x** |
| `random_geomean_b16` | 16 | `(128, 400, 1200, 20, 6000)` | 47.54 | 82.37 | 6.525x | 3.935x | 0.936x |
| `coord_geomean_b16` | 15 | `(128, 400, 1800, 8, 2500)` | 47.97 | 55.52 | 6.466x | 5.838x | 3.364x |
| **`evo_geomean_b16`** | 16 | **`(128, 400, 1800, 8, 2500)`** | **45.51** | **54.55** | **6.816x** | **5.942x** | **3.461x** |
| `dr_coord_minimax_b16` | 14 | `(256, 600, 1500, 20, 2500)` | 48.84 | 84.70 | 6.352x | 3.827x | 0.932x |

## 5. Conclusions & Honest Findings (C)

- **H1, H2, H3 — PASS**: All 5 target workloads improved significantly (`1.304x`–`1.891x` vs `v86_indep`, `11/11`, `p = 0.00098`) with zero regression on all 5 non-target workloads (`0.995x`–`1.026x`) and `0` bit-exact mismatches across all 6 modes and 3 ISA tiers.
- **Profile-Driven Flat-Slab Finding**: An initial prototype storing `uint64_t coeff[64][64]` inside each `SccComp90` (`33 KB`/component) regressed multi-component cycles (`scc_wcc = 0.849x`, `scc_chain = 0.654x`) due to `calloc` zero-fill and cache bloat. Compacting `SccComp90` to an 8-byte header with flat slabs flipped both workloads to `1.495x` and `1.304x` (`11/11`, `p = 0.00098`).
- **H4 — Mixed / Nuanced Finding**: `v90_auto_default` already beats `v86_indep_default` by `+37.6%` on Held-Out Test (`102.81 -> 74.69 us`, `4.339x` vs scalar), and both `coord_geomean_b16` and `evo_geomean_b16` generalized strongly (`54.55–55.52 us`, `5.838x–5.942x` vs scalar, `worst = 3.364x–3.461x`) by selecting `serial_fallback_thresh = 8`. Conversely, `dr_coord_minimax_b16` selected `serial_fallback_thresh = 20`, which prematurely triggered serial fallback on unseen `te_kv_hot32`/`te_kv_hot64` (`84.70 us`, `worst = 0.932x`). This shows that **both** `serial_fallback_thresh = 0` (too low, as in `v8.6`) and `serial_fallback_thresh = 20` (too high) hurt unseen extreme contention; a moderate threshold (`8`–`12`) with `indep_init_window = 128` is the robust sweet spot.

## 6. Uncertainties & Limitations (U)

- **`physical_gpu_ready = false`**: All timings are CPU-emulated host measurements (`Intel Xeon 6985P-C`, AVX-512DQ). Physical NVIDIA GPU execution via `nvcc` remains an open bring-up milestone.
- **Reproduce**:
  ```bash
  python3 -m unittest tests/test_v90_unified_occ_scc.py tests/test_v86_conflict_graph.py -v
  python3 -m experiments.v90_unified_occ_scc.cli --batch 1024 --reps 11 --search-reps 5 --budget 16
  ```
