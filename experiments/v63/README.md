# GPU-Native OS v6.3 (`GNO-HASH`): Top-Bit Fibonacci Hashing, Compile-Time Hash Specialization & `MF-CO-SH v2`

> **Hardware Scope Disclosure**: All runtime measurements in this directory were collected on the CPU container sandbox (**`physical_gpu_ready = false`**). `gno_v63_hash_megakernel.cu` is an emitted SM80+/SM90+ CUDA/PTX kernel artifact (`SHA-256: 1215b3164a85`) with an explicit `ncu` + NVML profiling contract; **no physical GPU latency, throughput, or energy numbers are claimed or extrapolated here**.

---

## 1. Falsifiable Hypotheses (**H**)

- **H1 (Top-Bit Fibonacci Hash + Compile-Time Hash Specialization)**: Replacing v6.2's runtime-branched low-bit shift `((rk * 2654435761u) >> shift_bits) & b_mask` with branchless top-bit Knuth Fibonacci hashing `(rk * 2654435761u) >> bucket_shift` (`GNO_GT_HASH_FIB_HIGH = 3u`, zero runtime mask) and compile-time `const int hfn_c ∈ {3 (fh), 1 (m3), -1 (gen)}` specialization across Phase 0, Phase 1, and Recovery reduces P50 latency vs `v62_gt_adapt_g64_pf8` across all 3 holdout regimes while preserving 100% bit-exactness (`0` mismatches vs POSIX and Python oracle).
- **H2 (Structured-Key Dispersion vs Random-Key Overflow Decomposition)**: On structured 19-bit `(pg << 9) | off` key patterns (e.g., stride-512 page access), `GNO_GT_HASH_FIB_HIGH` eliminates the `64×` low-bit clustering of `hfn=0` (`fib_low`). On pseudo-random keys (`massive_sparse`), bucket-width (`Bucket8` vs `Bucket4`) dominates Poisson overflow probability, whereas `fib_high`'s primary runtime win is branchless 1-IMUL + 1-SHR instruction reduction.
- **H3 (Software Prefetch Necessity on 512 KiB L2/L3-Resident Union Slab)**: After v6.2 reduced the union slab to 512 KiB and v6.3 eliminated runtime hash branching, software `__builtin_prefetch` (`prefetch_mode = 2`, `pf_dist = 8`) may become net-negative overhead even on `massive_sparse` and `mixed_skew`; `v63_fib_high_off` (`prefetch_mode = 0`) explicitly tests this falsifiable claim.
- **H4 (`MF-CO-SH v2` Equal-Op Policy Search)**: Raising Stage-1 fidelity from `4,800` to `9,600` ops, replacing over-parameterized 24-dim regression with a well-conditioned 7-dim physical-knob basis (`d = 7 < n = 10`), and removing unvisited surrogate extrapolation (conservative `alpha_eb = 0.15` strictly on evaluated Stage-1 candidates) at strict equal-op budget (`432,000` ops/seed) outperforms `mf_co_sh_v61_multi` and matches or beats `co_mm_ts_multi` and `random_1x_multi`.
- **H5 (Formal Invariant (f))**: Pure-Python formal verification proves 32-bit modular bijectivity of `FIB_MUL = 2654435761` via its exact modular inverse `FIB_INV = 0x0E8B2F51`, UB-free shift bounds (`bucket_shift ∈ [19, 27]`) across all 16 `(cap, mode)` pairs, structured 19-bit dispersion (with `hfn=0` negative control), and 24 live C-kernel differential checks.

---

## 2. Testbed & Experimental Protocol (**T**)

- **Environment**: Linux x86_64 CPU container sandbox, `gcc` with `-O3 -march=native -Wall -Wextra -Werror -pthread` (plus verified portable `-O2 -mno-avx512f -mno-avx512dq` and `-O1 -g -fsanitize=address,undefined` builds; 48/48 ASan+UBSan bit-exact checks passed). `physical_gpu_ready = false`.
- **Workload**: 15 ASIDs, 8 checkpoints (`E = 8`), `N = 184,320` ops/run across 3 unseen holdout regimes (`massive_sparse`, `hot_overwrite`, `mixed_skew`), 2 seeds (`3101, 3102`) × 7 ABBA-interleaved repeats = **14 samples per candidate per regime** (504 total cross-kernel checks + 18 Python oracle checks).
- **Equal-Op Search Budget**: Exactly **`432,000` training ops/seed** across all 4 methods (`train_regimes = {0, 2}`, `train_seed = seed + 100`):
  - `mf_co_sh_v2_multi`: `10×2×9,600 + 3×2×14,400 + 2×2×2×19,200 = 432,000` ops
  - `mf_co_sh_v61_multi`: `16×2×4,800 + 4×2×14,400 + 2×2×2×20,400 = 432,000` ops
  - `co_mm_ts_multi`: `18 × 24,000 = 432,000` ops (`d = 40` hierarchical Bayesian TS)
  - `random_1x_multi`: `9 × 2 × 24,000 = 432,000` ops
- **Artifacts & Checksums (SHA-256 prefix)**:
  - `measurements-v63-massive_sparse.csv`: `80e0ccee2fdc`
  - `measurements-v63-hot_overwrite.csv`: `3aaa1a540948`
  - `measurements-v63-mixed_skew.csv`: `394ee55fb001`
  - `search-v63.csv` (236 rows): `87942f292d72`
  - `gno_v63_hash_megakernel.cu`: `1215b3164a85`

---

## 3. Decision Criteria & Measured Results (**D**)

- **Correctness**: `cross_kernel_mismatches = 0/504`, `python_oracle_mismatches = 0/18`, `formal_verify = PASS (3.796s)`, `test_v63.py = 5/5 OK (4.15s)`.

### Holdout P50 Latency (`N = 184,320`, `E = 8`, 14 interleaved samples/cand, `physical_gpu_ready = false`)

| Candidate | `massive_sparse` P50 (µs) | vs v6.0 / v6.2 / POSIX | Ov | `hot_overwrite` P50 (µs) | vs v6.0 / v6.2 / POSIX | `mixed_skew` P50 (µs) | vs v6.0 / v6.2 / POSIX | Ov | FP |
|---|---:|---|---:|---:|---|---:|---|---:|---:|
| `posix_pipe_criu` | `99,993.33` | `0.04× / 0.03× / 1.00×` | 0 | `3,023.58` | `0.57× / 0.51× / 1.00×` | `24,268.84` | `0.13× / 0.13× / 1.00×` | 0 | 0 |
| `v60_spec_b4_adapt_lf70` | `4,044.64` | `1.00× / 0.85× / 24.72×` | 8,691 | `1,709.76` | `1.00× / 0.91× / 1.77×` | `3,180.89` | `1.00× / 1.00× / 7.63×` | 4,274 | 0 |
| `v62_gt_adapt_g64_pf8` | `3,451.27` | `1.17× / 1.00× / 28.97×` | 8,691 | `1,550.18` | `1.10× / 1.00× / 1.95×` | `3,195.69` | `1.00× / 1.00× / 7.59×` | 4,274 | 0 |
| `v63_fib_low_adapt` (`hfn=0`) | `3,581.98` | `1.13× / 0.96× / 27.92×` | 8,691 | `1,527.29` | `1.12× / 1.01× / 1.98×` | `3,191.30` | `1.00× / 1.00× / 7.60×` | 4,274 | 0 |
| **`v63_fib_high_adapt` (`hfn=3`)** | **`3,143.50`** | **`1.29× / 1.10× / 31.81×`** | 8,460 | **`1,474.97`** | **`1.16× / 1.05× / 2.05×`** | **`2,897.57`** | **`1.10× / 1.10× / 8.38×`** | 4,115 | **35** |
| `v63_murmur3_adapt` (`hfn=1`) | `3,305.36` | `1.22× / 1.04× / 30.25×` | 8,849 | `1,509.77` | `1.13× / 1.03× / 2.00×` | `3,001.85` | `1.06× / 1.06× / 8.08×` | 4,406 | 35 |
| `v63_fib_high_b8` (`hfn=3, B8`) | `3,010.99` | `1.34× / 1.15× / 33.21×` | **1,607** | `1,537.67` | `1.11× / 1.01× / 1.97×` | `2,835.03` | `1.12× / 1.13× / 8.56×` | **784** | 35 |
| **`v63_fib_high_off` (`hfn=3, pf=0`)** | **`2,522.82`** | **`1.60× / 1.37× / 39.64×`** | 8,460 | `1,496.74` | `1.14× / 1.04× / 2.02×` | **`2,660.18`** | **`1.20× / 1.20× / 9.12×`** | 4,115 | **35** |
| `search_mf_co_sh_v2` | `2,657.52` | `1.52× / 1.30× / 37.63×` | 6,807 | `1,541.61` | `1.11× / 1.01× / 1.96×` | `2,810.43` | `1.13× / 1.14× / 8.64×` | 3,434 | 35 |
| `search_mf_co_sh_v61` | `3,176.22` | `1.27× / 1.09× / 31.48×` | 6,677 | `1,511.54` | `1.13× / 1.03× / 2.00×` | `2,886.53` | `1.10× / 1.11× / 8.41×` | 5,103 | 0 |
| `search_co_mm_ts` | `2,712.81` | `1.49× / 1.27× / 36.86×` | 4,613 | `1,482.89` | `1.15× / 1.05× / 2.04×` | `2,621.21` | `1.21× / 1.22× / 9.26×` | 2,526 | 17 |
| `search_random_1x` | `2,565.74` | `1.58× / 1.35× / 38.97×` | 8,356 | `1,471.33` | `1.16× / 1.05× / 2.06×` | `2,647.64` | `1.20× / 1.21× / 9.17×` | 4,688 | 35 |

### Hypothesis Verdicts

- **H1 — PASS**: `v63_fib_high_adapt` beats `v62_gt_adapt_g64_pf8` across all 3 holdout regimes (`1.10×` on `massive_sparse`, `1.05×` on `hot_overwrite`, `1.10×` on `mixed_skew`) and beats both `v63_fib_low_adapt` and `v63_murmur3_adapt` on all 3 regimes, with `35/35` fast-path dispatches (`0` fallback).
- **H2 — PASS**: Formal Invariant (f) proves `fib_high` achieves `max_load = 2` (`1,016` used buckets) vs `fib_low`'s `max_load = 64` (`16` used buckets) on stride-512 19-bit keys, while `v63_fib_high_b8` cuts `massive_sparse` overflows by `-81.0%` (`1,607` vs `8,460`) and `mixed_skew` overflows by `-80.9%` (`784` vs `4,115`).
- **H3 — CONFIRMED (Negative Finding for CPU Software Prefetch)**: `v63_fib_high_off` (`prefetch_mode = 0`) achieves **`2,522.82 µs` (`1.60×` v6.0, `1.37×` v6.2, `39.64×` POSIX)** on `massive_sparse` and **`2,660.18 µs` (`1.20×` v6.0/v6.2, `9.12×` POSIX)** on `mixed_skew`, beating `v63_fib_high_adapt` by `1.25×` and `1.09×` respectively.
- **H4 — PARTIAL PASS**: `mf_co_sh_v2_multi` beats `mf_co_sh_v61_multi` decisively on `massive_sparse` (`-16.3%`, `2,657.52` vs `3,176.22 µs`) and `mixed_skew` (`-2.6%`) and selects fast-path specialized hashes (`fp = 35`) on both seeds, whereas `mf_co_sh_v61_multi` selects slow fallback hashes (`fp = 0`). However, `random_1x_multi` (`2,565.74 / 1,471.33 / 2,647.64 µs`) and `co_mm_ts_multi` (`2,712.81 / 1,482.89 / 2,621.21 µs`) match or edge out `mf_co_sh_v2_multi` on holdout because the dominant optimum (`pfmode=0, hfn=3`) is low-dimensional and easily discovered at full `24,000`-op fidelity.
- **H5 — PASS**: All 6 formal invariants pass in `3.796s` (`65,536` 16-bit + `100,000` 32-bit Fibonacci bijection checks, `16` shift-safety configs, `3` structured dispersion proofs + negative control, `24` live C-kernel differential checks).

---

## 4. Competing Hypotheses & Negative Findings (**C**)

1. **Software Prefetch (`__builtin_prefetch`) is Net-Negative on L2/L3-Resident 512 KiB Slabs**: Once v6.2 compacted the bucket slab to 512 KiB and v6.3 reduced hash computation to 1 IMUL + 1 SHR, software prefetch adds extra address-generation and `PREFETCHT1` instruction overhead on buckets that already hit in L2/L3. All three top search methods (`mf_co_sh_v2`, `co_mm_ts`, `random_1x`) independently converged to `pfmode = 0`. Future CPU builds should default to `prefetch_mode = 0` unless working-set size exceeds LLC capacity; GPU `cp.async.cg` remains gated for high-latency global HBM loads (`U` below).
2. **`Bucket8` (`v63_fib_high_b8`) Trade-Off on `hot_overwrite`**: While `Bucket8` cuts overflows by `>80%` on sparse/skewed regimes and improves `massive_sparse` (`3,010.99` vs `3,143.50 µs`) and `mixed_skew` (`2,835.03` vs `2,897.57 µs`), it regresses slightly on `hot_overwrite` (`1,537.67` vs `1,474.97 µs`, `+4.3%`) because 128B buckets span two 64B cache lines on hot L1 writes.
3. **Multi-Fidelity `MF-CO-SH v2` vs Full-Fidelity `Random 1x`**: Even after fixing Stage-1 fidelity (`9,600` ops) and 7-dim Ridge regularization, multi-fidelity ranking variance at `9,600` ops vs `24,000` ops still allows `random_1x_multi` (9 full-fidelity pairs) to edge out `mf_co_sh_v2_multi` on `massive_sparse` (`2,565.74` vs `2,657.52 µs`) and `hot_overwrite` (`1,471.33` vs `1,541.61 µs`).

---

## 5. Uncertainties & Physical GPU Profiling Contract (**U**)

- **Hardware Scope**: `physical_gpu_ready = false` in this sandbox. `gno_v63_hash_megakernel.cu` (`gno_v63_fib_high` + templated `<bool IsB8>` + warp-uniform telemetry-gated `cp.async.cg` + `REDUX.SYNC.XOR`) has not been compiled with `nvcc` or executed on physical SM80+/SM90+ hardware.
- **Physical GPU Verification Contract** (when SM80+/SM90+ hardware is attached):
  1. Compile `gno_v63_hash_megakernel.cu` with `nvcc -arch=sm_80` / `sm_90` and verify bit-exact `out_read_xor` against `eval_hash_python_oracle`.
  2. Profile `IsB8=false` vs `IsB8=true` and `use_cp_async={0,1}` under `ncu --metrics dram__bytes.sum,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,smsp__inst_executed_op_ldgsts.sum,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` plus NVML `mJ/op`.
- **Reproducibility**:
  ```bash
  PYTHONPATH=. python3 experiments/v63/formal_verify.py
  PYTHONPATH=. python3 -m unittest -v tests/test_v63.py
  PYTHONPATH=. python3 experiments/v63/experiment.py
  ```
