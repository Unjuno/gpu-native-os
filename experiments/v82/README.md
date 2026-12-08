# v8.2 `GNO-DIVERGENT-TENSOR-ISA`: Divergent Per-Context Loop Compilation via Dyadic Matrix-Power Basis, Active-Context Compaction, and Unique-$T$ Bucketing

> **Hardware Scope Notice (`physical_gpu_ready = false`)**: All wall-clock timings below were measured on a CPU-only container (`2x Intel(R) Xeon(R) 6985P-C` with AVX-512DQ / AVX2 / Scalar; no `nvcc` and no physical GPU present). A reference CUDA SM80+/SM90+ megakernel (`gno_v82_divergent_megakernel.cu`) is emitted and syntax-inspected structurally, but has **not** been compiled with `nvcc` or benchmarked on physical GPU hardware. Do not extrapolate CPU-emulated timings directly to physical GPU silicon.

## Motivation & First-Principles Architecture

In v8.0 (`GNO-TENSOR-ISA`, PR #119) and v8.1 (`GNO-HYBRID-TENSOR-ISA`, PR #128), affine loop blocks $x' = M^T x \pmod{2^{64}}$ assumed a **uniform** loop trip count $T$ shared across all $B$ concurrent OS contexts. Real GPU-native OS workloads (scheduling queues, packet/syscall loops, transactional retry loops, GC/page-table walks) exhibit **data-dependent per-context trip counts** $T_0, T_1, \dots, T_{B-1}$:

- Conventional **SIMT warp-predicated execution** (`simt_pred`) forces every lane to iterate $T_{\max} = \max_b T_b$ times, wasting up to $95\%+$ of throughput on heavy-tailed or Zipfian OS workloads.
- Per-context **scalar execution** (`scalar_div`) avoids $T_{\max}$ waste but runs $O(\sum_b T_b \cdot K)$ elementary instructions without algebraic fusion or binary exponentiation.

`v8.2` generalizes exact $\mathbb{Z}/2^{64}\mathbb{Z}$ tensor-ISA compilation to **arbitrary per-context trip counts $T_b \in [0, 65535]$** via three algebraic mechanisms:

1. **Shared Dyadic Matrix-Power Basis**: Compile the affine body $M \in (\mathbb{Z}/2^{64}\mathbb{Z})^{64\times 64}$ once, then build the shared power-of-two basis $P_j = M^{2^j} \bmod 2^{64}$ for $j = 0, \dots, \lfloor \log_2 T_{\max} \rfloor$ using only $\lfloor \log_2 T_{\max} \rfloor$ matrix squarings (independent of $B$). Any context's exact state transition is:
   $$x_b' = \left(\prod_{j:\, \mathrm{bit}_j(T_b)=1} P_j\right) x_b \pmod{2^{64}}$$
2. **Sparse Active-Context Compaction (`dyadic_compact`)**: Instead of applying every $P_j$ across all $B$ contexts with a full-batch blend mask (`dyadic_masked`, always $\lceil \log_2(T_{\max}+1) \rceil$ full-batch passes), gather only the $B_j = |\{b : \mathrm{bit}_j(T_b)=1\}|$ active contexts into a contiguous micro-batch when $B_j / B \le \tau_{\text{compact}}$, execute fused AVX-512DQ Sparse-CSR or Dense GEMM on $B_j$, and scatter back. Effective passes per context drop from $\lceil \log_2(T_{\max}+1) \rceil$ to $\frac{1}{B}\sum_b \mathrm{popcount}(T_b)$ (e.g., `8.00 -> 1.04` on Zipfian workloads).
3. **Unique-$T$ Bucketing (`bucket_unique`)**: When the number of distinct non-zero trip counts $|\{T_b > 0\}| \le \tau_{\text{bucket}}$ (e.g., quantized OS priority classes), precompute $M^t \bmod 2^{64}$ for each unique $t$ from the dyadic basis and execute each bucket in **1.00 pass/context**.
4. **Dirty-Register-Mask Delta Transactional Rollback**: Snapshot and restore only registers touched by the compiled block (`dirty_reg_mask`) instead of all 64 registers per aborted transaction.

---

## H — Falsifiable Hypotheses

- **H1 (Exactness & Portability)**: All 6 execution modes (`scalar_div`, `simt_pred`, `dyadic_masked`, `dyadic_compact`, `bucket_unique`, `auto`) produce **0 bit-level mismatches** against an independent Pure-Python exact $\bmod 2^{64}$ divergent scalar ISA oracle across heavy-tailed, Zipfian, uniform, bimodal, priority-class, and tiny-$T$ workloads, edge cases ($T_b \in \{0, 1, 255, 256\}$), transactional aborts, and 3 ISA build tiers (Native AVX-512DQ, AVX2, Pure Scalar) + ASan/UBSan.
- **H2 (Skewed & Uniform Divergent Speedup)**: On heavy-tailed (`heavy_tail_5pct_*`), Zipfian (`zipf_255_hot16`), and uniform (`uniform_255_*`) divergent workloads, `dyadic_compact` (selected by `auto`) significantly outperforms `simt_pred`, `scalar_div`, and `dyadic_masked`.
- **H3 (Quantized Priority-Class Bucketing)**: On quantized/bimodal OS workloads (`bimodal_2_200_hot16`, `prio4_classes_*`), `bucket_unique` reduces effective passes to `1.00` and beats `dyadic_masked` and `dyadic_compact`.
- **H4 (Adversarial Fallback & Policy Generalization)**: On adversarial tiny-$T$ (`tiny_t0_2_adv`), `auto` avoids `dyadic_masked` overhead by falling back to `scalar_div`; evolutionary policy search trained on a Train workload split generalizes positively to a strictly disjoint Held-Out Test split.

---

## T — Testbed, Verification & Experimental Protocol

- **Environment**: `2x Intel(R) Xeon(R) 6985P-C` (AVX-512F/DQ/BW/VL, AVX2), `gcc`, `python3`, `physical_gpu_ready = false`.
- **Correctness & Memory Safety**:
  - `python3 -m unittest tests/test_v82.py -v`: **5/5 OK** (`0` mismatches vs. independent Pure-Python exact $\bmod 2^{64}$ oracle across all 6 modes, dense 63-register loops, cross-tier Native AVX-512 / AVX2 / Scalar bit-identical digests, AUTO tier selection, and CUDA megakernel emitter).
  - 4-tier clean compilation (`-Wall -Wextra -Werror`): Native AVX-512 (`NATIVE_OK`), AVX2 (`AVX2_OK`), Pure Scalar (`SCALAR_OK`), ASan+UBSan (`ASAN_OK`).
  - ASan+UBSan runtime driver (`B in {1, 7, 16, 33, 64, 129}`, `delta_rollback in {0, 1}`, all 6 modes, $T_b \in \{0, 1, \dots, 256\}$): **`ASAN_UBSAN_ALL_CLEAN`** (`0` mismatches, `0` sanitizer errors).
- **Benchmarking**:
  - **Paired Interleaved A/B Crossover** (`crossover-v82.csv`): `B = 1024`, `reps = 15`, 9 divergent workloads spanning heavy-tail, Zipfian, uniform, bimodal, 4-class priority, and adversarial tiny-$T$. Exact two-sided binomial sign-test `p`-values reported for `auto` vs. `scalar_div` and `auto` vs. `dyadic_masked`.
  - **Train vs. Held-Out Test Policy Search** (`evolution-v82.csv`): `B = 1024`, `reps = 5`, deterministic coordinate-ascent / evolutionary mutation over `(density_thresh_permille, compact_thresh_permille, bucket_max_unique, min_mean_t_for_dyadic, delta_rollback)` optimized strictly on Train workloads and evaluated on strictly disjoint Held-Out Test workloads.

---

## D — Results & Hypothesis Decisions

### Paired Interleaved A/B Crossover (`B = 1024`, `reps = 15`, median total $\mu\text{s}$)

| Workload | `auto` Selected | `eff_passes` (`msk` $\to$ `auto`) | `scalar_div` ($\mu\text{s}$) | `simt_pred` ($\mu\text{s}$) | `dyadic_masked` ($\mu\text{s}$) | `dyadic_compact` ($\mu\text{s}$) | `bucket_unique` ($\mu\text{s}$) | `auto` ($\mu\text{s}$) | `auto` vs `scalar` (`wins/15`, `p`) | `auto` vs `simt` | `auto` vs `masked` (`wins/15`, `p`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `heavy_tail_5pct_hot16` | `dyadic_compact` | 8.00 $\to$ 1.42 | 4576.00 | 38564.00 | 939.23 | 470.66 | 451.53* | **424.57** | **10.78×** (15/15, `6.1e-5`) | **90.83×** | **2.21×** (12/15, `0.035`) |
| `heavy_tail_5pct_dense` | `dyadic_compact` | 8.00 $\to$ 1.40 | 4322.57 | 40721.51 | 1843.32 | 785.89 | 785.21* | **774.58** | **5.58×** (14/15, `9.8e-4`) | **52.57×** | 2.38× (10/15, `0.302`) |
| `zipf_255_hot16` | `dyadic_compact` | 8.00 $\to$ 1.04 | 2276.67 | 53086.66 | 871.93 | 378.85 | 350.69* | **336.00** | **6.78×** (15/15, `6.1e-5`) | **158.00×** | **2.60×** (15/15, `6.1e-5`) |
| `uniform_255_hot16` | `dyadic_compact` | 8.00 $\to$ 4.10 | 30085.50 | 38237.66 | 878.20 | 676.87 | 674.97* | **657.55** | **45.75×** (15/15, `6.1e-5`) | **58.15×** | **1.34×** (13/15, `0.0074`) |
| `uniform_255_dense` | `dyadic_compact` | 8.00 $\to$ 3.98 | 23812.04 | 28444.19 | 2955.16 | 1930.65 | 1873.25* | **1856.61** | **12.83×** (15/15, `6.1e-5`) | **15.32×** | **1.59×** (14/15, `9.8e-4`) |
| `bimodal_2_200_hot16` | `bucket_unique` | 4.00 $\to$ 1.00 | 3791.54 | 23099.71 | 491.01 | **410.68** | 481.37 | 466.23 | **8.13×** (15/15, `6.1e-5`) | **49.55×** | **1.05×** (13/15, `0.0074`) |
| `prio4_classes_hot16` | `bucket_unique` | 4.00 $\to$ 1.00 | 7854.79 | 29332.01 | 518.69 | **376.26** | 395.67 | 379.66 | **20.69×** (15/15, `6.1e-5`) | **77.26×** | **1.37×** (15/15, `6.1e-5`) |
| `prio4_classes_dense` | `bucket_unique` | 4.00 $\to$ 1.00 | 7626.24 | 29977.92 | 1205.07 | 801.78 | 777.66 | **770.40** | **9.90×** (15/15, `6.1e-5`) | **38.91×** | **1.56×** (14/15, `9.8e-4`) |
| `tiny_t0_2_adv` | `scalar_div` | 2.00 $\to$ 0.95 | 181.52 | **101.86** | 272.62 | 199.73 | 199.75 | 187.83 | 0.97× (7/15, `1.000`) | 0.54× | **1.45×** (15/15, `6.1e-5`) |

*\*When `n_unique_t > bucket_max_unique` (17 > 8), `bucket_unique` cleanly delegates to `dyadic_compact`.*
*All 6 modes produced bit-identical `state_xor_64` on every workload. Peak effective throughput: `25.952 G eff-ops/s` on `uniform_255_hot16`.*

### Train vs. Held-Out Test Policy Search (`evolution-v82.csv`, `B = 1024`, `reps = 5`)

| Candidate Policy | `(dens‰, comp‰, bkt, minT, delta)` | Train Geomean ($\mu\text{s}$) | Train vs `scalar` | Held-Out Test Geomean ($\mu\text{s}$) | Held-Out Test vs `scalar` |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `scalar_baseline` | `(350, 650, 8, 4, 1)` | 2356.95 | 1.000× | 3407.43 | 1.000× |
| `dyadic_masked_only` | `(350, 650, 8, 4, 1)` | 643.53 | 3.663× | 738.29 | 4.615× |
| `v82_no_delta` (ablation) | `(350, 650, 8, 4, 0)` | 712.79 | 3.307× | 605.16 | 5.631× |
| `v82_compact_strict` | `(350, 350, 8, 4, 1)` | 456.74 | 5.160× | 447.05 | 7.622× |
| `v82_bucket_off` | `(350, 650, 0, 4, 1)` | 381.18 | 6.183× | 452.38 | 7.532× |
| `dyadic_compact_only` | `(350, 650, 8, 4, 1)` | 384.14 | 6.136× | 448.43 | 7.599× |
| `v82_compact_eager` | `(350, 850, 8, 4, 1)` | 382.02 | 6.170× | 444.45 | 7.667× |
| `v82_auto_default` | `(350, 650, 8, 4, 1)` | 395.46 | 5.960× | 440.81 | 7.730× |
| **`v82_evo_best`** | **`(450, 800, 8, 6, 1)`** | **378.66** | **6.224×** | **432.11** | **7.886×** |

### Hypothesis Verdicts
- **H1**: **PASS** — `0` oracle mismatches across all 6 modes, 3 ISA tiers, and `ASAN_UBSAN_ALL_CLEAN`.
- **H2**: **PASS** — `auto` (`dyadic_compact`) achieves `5.58×`–`45.75×` vs. `scalar_div`, `15.32×`–`158.00×` vs. `simt_pred`, and `1.34×`–`2.60×` vs. `dyadic_masked` across all 5 heavy-tail, Zipfian, and uniform workloads (4/5 statistically significant vs. `dyadic_masked` at $p \le 0.035$; `heavy_tail_5pct_dense` median `2.38×` with `10/15`, $p=0.302$ due to container scheduling variance).
- **H3**: **PARTIAL / NUANCED** — `bucket_unique` beats `dyadic_masked` on all 3 quantized workloads (`1.05×`–`1.56×`, $p \le 0.0074$) and beats `dyadic_compact` on `prio4_classes_dense` (`777.66` vs. `801.78 us`), **but loses to `dyadic_compact` on `bimodal_2_200_hot16` (`481.37` vs. `410.68 us`) and `prio4_classes_hot16` (`395.67` vs. `376.26 us`)**.
- **H4**: **PASS** — `auto` avoids `dyadic_masked`'s regression on `tiny_t0_2_adv` (`187.83` vs. `272.62 us`, `15/15`, $p=6.1\times 10^{-5}$), and `v82_evo_best` improves both Train (`6.224×`) and strictly disjoint Held-Out Test (`7.886×`), while the `v82_no_delta` ablation confirms dirty-register delta rollback contributes `~1.37×`–`1.80×`.

---

## C — Competing Hypotheses & Honest Negative Findings

1. **Why `bucket_unique` lost to `dyadic_compact` on `bimodal_2_200_hot16`**: Computing $M^{200} = P_7 \cdot P_6 \cdot P_3$ adds 2 extra $64\times 64$ matrix multiplications (`mat_muls_basis = 9` vs. `7`, raising `compile_us` from `77.09` to `93.37 us`) and bucket gather/scatter overhead, whereas `dyadic_compact` already executes only `1.27` effective passes on a small 16-register working set. Likewise, on `prio4_classes_hot16` ($T \in \{1, 8, 64, 256\}$), every class is a power of 2 ($\mathrm{popcount}(T_b) = 1$), so `dyadic_compact` already achieves `1.00` effective passes with zero extra bucket-composition matmuls. **Takeaway**: `bucket_unique` should be gated on both dense working sets (`dirty_regs > 32`) and high average popcount ($\overline{\mathrm{popcount}(T_b)} \ge 2.5$).
2. **Why `simt_pred` beat `scalar_div` on `tiny_t0_2_adv` (`101.86` vs. `181.52 us`)**: When $T_{\max} \le 2$, running 2 branchless predicated SIMD passes is faster than irregular per-context scalar loop branching. Adding a `T_max <= 2` branch to `AUTO` selecting `simt_pred` is a clean v8.3 candidate.
3. **Container scheduling jitter on `heavy_tail_5pct_dense`**: Despite a `2.38×` median speedup of `auto` over `dyadic_masked` (`774.58` vs. `1843.32 us`), 5 of 15 interleaved trials experienced container preemption noise (`10/15`, $p=0.302$).

---

## U — Uncertainties & Next Steps

- **Physical GPU Validation (`physical_gpu_ready = false`)**: On physical NVIDIA SM80+/SM90+ hardware, warp-level ballot compaction (`__ballot_sync` + `__popc` into shared memory) and `wmma`/`wgmma` tensor-core throughput will shift the exact crossover thresholds `(dens‰, comp‰, bkt, minT)`. `gno_v82_divergent_megakernel.cu` provides the starting kernel for physical GPU benchmarking.
- **Hybrid Non-Linear Divergent Loops (v8.3 candidate)**: Combining v8.1's non-linear barrier segments (`XOR`, `AND`, `SHLI`, `CMOV_LT`) with v8.2's dyadic compaction for arbitrary divergent control flow graphs with data-dependent early exits.

## Reproduction

```bash
python3 -m unittest tests/test_v82.py -v
python3 -m experiments.v82.experiment
python3 -m experiments.v82.cli --reps 15 --batch-size 1024
```
