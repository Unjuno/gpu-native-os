# GPU-Native OS v6.7 (`GNO-CMPGE16`): Monotonic-Generation Unsigned-Compare 16-Way SoA, Flat Root Slab & Formal Invariant (j)

> **Hardware Scope Disclosure**: All runtime measurements in this directory were collected on a 2-vCPU Intel Xeon Linux container sandbox (**`physical_gpu_ready = false`**; 128 KiB `key_gen` slab fits inside L2 cache). `gno_v67_cmpge16_megakernel.cu` is an emitted SM80+/SM90+ CUDA artifact (`SHA-256: 8b59babfa9af`) using unsigned `slot_kg >= tbl.gen_hi` (`setp.ge.u32`) and flat `root_pages_flat[rk]` with an explicit `ncu` + NVML profiling contract; **no physical GPU latency, throughput, or energy numbers are claimed or extrapolated here**.

## 1. Falsifiable Hypotheses (**H**)

- **H1 (Monotonic-Generation Unsigned-Compare Live Check `_mm512_cmpge_epu32_mask`)**: Because `key_gen[slot] = (gen << 19) | rk` and `gen` strictly increases between `key_gen[0 : kg_hwm_bytes]` zeroing events (on mode change or `gen > GNO_GT_GEN_MAX`), replacing `(v_kg & ~KEY_MASK) == g_hi` (2 AVX-512 instructions `vpandd` + `vpcmpeqd` + `v_gmask` broadcast) with single-instruction `_mm512_cmpge_epu32_mask(v_kg, v_ghi)` (`vpcmpnltud`, 702 emitted instructions in `libgno_v67_kernel.so`) reduces P50 latency vs `v67_cmpge0_flat0_b16` across all 3 holdout regimes with `0` mismatches.
- **H2 (Contiguous 64B-Aligned Flat Root Slab + Removing L2-Hurting 4-Way Recovery Prefetch)**: Allocating a single 64B-aligned 4 MiB `root_slab` (shared fairly with POSIX via `root_pages[p] = root_slab + p * 512`), indexing `root_slab[rk]` directly in GNO read/IPC/recovery paths, and removing v6.6's unconditional 4-way recovery prefetch loop when `do_pf == 0` reduces P50 latency vs `v66_pipe0_b16_lf70` and `v65_soa_b16_lf70` across all 3 holdout regimes.
- **H3 (3-Regime `DF-SH` vs `OA-DF-SH` vs `CO-MM-TS` vs `Random` on 19-Knob Space)**: At strict equal-op budget (`460,800` ops/seed, `train_regimes = (0, 1, 2)`, `train_seed = seed + 100`), physical-basis successive halving (`df_sh_3r_v67_multi` / `oa_df_sh_v66_multi`) outperforms `co_mm_ts_v67_multi` and `random_1x_multi` on unseen holdout regimes.
- **H4 (Formal Invariant (j))**: Pure-Python + live C-kernel verification proves monotonic-generation unsigned-compare equivalence across `gen ∈ [1, 8191]`, wrap-around, and all `B4 <-> B8 <-> B16` mode flips (`65,600` slot states + stale-generation negative control), exhaustive `524,288`-index flat-slab bijection, and `36` live C-kernel differential checks with all 10 invariants (a)–(j) passing in `< 5s` and `tests/test_v67.py` in `< 0.7s`.

## 2. Testbed & Experimental Protocol (**T**)

- **Environment**: 2-vCPU Intel Xeon Linux container sandbox, `gcc` `-O3 -march=native -Wall -Wextra -Werror -pthread` (plus verified portable `-O2 -mno-avx512f -mno-avx512dq` **48/48 bit-exact PASS** and `-O1 -g -fsanitize=address,undefined` **48/48 bit-exact PASS**). `physical_gpu_ready = false`.
- **Workload**: 15 ASIDs, 8 checkpoints (`E = 8`), `N = 184,320` ops/run across 3 unseen holdout regimes (`massive_sparse`, `hot_overwrite`, `mixed_skew`), 2 seeds (`3101, 3102`) × 7 ABBA-interleaved repeats = **14 samples per candidate per regime** (`630` cross-kernel checks + `24` Python oracle checks).
- **Equal-Op Search Budget**: Exactly **`460,800` training ops/seed** (`n_ops = 15,360` divisible by `960`, `train_regimes = (0, 1, 2)`, `train_seed = seed + 100`) across all 4 methods (`df_sh_3r_v67_multi`, `oa_df_sh_v66_multi`, `co_mm_ts_v67_multi`, `random_1x_multi`).
- **Artifacts & Checksums (SHA-256 prefix)**:
  - `measurements-v67-massive_sparse.csv`: `9da51f05452c`
  - `measurements-v67-hot_overwrite.csv`: `68e55a98b9fa`
  - `measurements-v67-mixed_skew.csv`: `fb85a093919c`
  - `search-v67.csv` (240 rows): `2f985b4446b5`
  - `gno_v67_cmpge16_megakernel.cu`: `8b59babfa9af`

## 3. Decision Criteria & Measured Results (**D**)

- **Correctness**: `cross_kernel_mismatches = 0/630`, `python_oracle_mismatches = 0/24`, `formal_verify = PASS (10/10 invariants (a)–(j), 3.979s)`, `tests/test_v67.py = 4/4 OK (0.490s)`, native `48/48 PASS`, portable `48/48 PASS`, ASan+UBSan `48/48 PASS`.

### Holdout P50 Latency (`N = 184,320`, `E = 8`, 14 ABBA-interleaved samples/cand, `physical_gpu_ready = false`)

| Candidate | `massive_sparse` P50 (µs) | vs v6.6-p0 / POSIX | `hot_overwrite` P50 (µs) | vs v6.6-p0 / POSIX | `mixed_skew` P50 (µs) | vs v6.6-p0 / POSIX | Ov (sparse/skew) |
|---|---:|---|---:|---|---:|---|---:|
| `posix_pipe_criu` | `131,551.10` | `0.05× / 1.00×` | `3,819.69` | `0.52× / 1.00×` | `31,401.09` | `0.15× / 1.00×` | `0 / 0` |
| `v60_spec_b4_adapt_lf70` | `6,870.68` | `0.92× / 19.15×` | `1,985.40` | `0.99× / 1.92×` | `5,405.13` | `0.89× / 5.81×` | `8,691 / 4,274` |
| `v64_force_b8_pf0` | `6,476.00` | `0.97× / 20.31×` | `2,013.90` | `0.98× / 1.90×` | `5,272.09` | `0.91× / 5.96×` | `1,607 / 784` |
| `v65_soa_b16_lf70` | `6,048.23` | `1.04× / 21.75×` | `1,896.58` | `1.04× / 2.01×` | `4,656.34` | `1.03× / 6.74×` | `152 / 65` |
| `v65_soa_adapt_b16` | `5,976.71` | `1.05× / 22.01×` | `1,911.67` | `1.03× / 2.00×` | `4,694.78` | `1.02× / 6.69×` | `816 / 450` |
| `v66_pipe0_b16_lf70` | `6,295.51` | `1.00× / 20.90×` | `1,974.37` | `1.00× / 1.93×` | `4,790.97` | `1.00× / 6.55×` | `152 / 65` |
| `v67_cmpge0_flat0_b16` | `6,129.32` | `1.03× / 21.46×` | `1,974.60` | `1.00× / 1.93×` | `4,724.03` | `1.01× / 6.65×` | `152 / 65` |
| `v67_cmpge1_flat0_b16` | `5,833.41` | `1.08× / 22.55×` | `1,895.90` | `1.04× / 2.01×` | `4,493.60` | `1.07× / 6.99×` | `152 / 65` |
| **`v67_cmpge1_flat1_b16`** | **`5,774.09`** | **`1.09× / 22.78×`** | `1,881.88` | `1.05× / 2.03×` | `4,506.65` | `1.06× / 6.97×` | `152 / 65` |
| **`v67_cmpge1_flat1_b16_lf55`** | `5,780.01` | `1.09× / 22.76×` | **`1,874.85`** | **`1.05× / 2.04×`** | **`4,440.68`** | **`1.08× / 7.07×`** | **`71 / 32`** |
| `v67_cmpge1_flat1_adapt` | `5,827.18` | `1.08× / 22.58×` | `1,885.23` | `1.05× / 2.03×` | `4,499.19` | `1.06× / 6.98×` | `816 / 450` |
| `search_df_sh_3r_v67` (460.8k) | `6,066.20` | `1.04× / 21.69×` | `1,885.98` | `1.05× / 2.03×` | `4,697.85` | `1.02× / 6.68×` | `546 / 280` |
| **`search_oa_df_sh_v66` (460.8k)** | **`5,923.22`** | **`1.06× / 22.21×`** | **`1,874.60`** | **`1.05× / 2.04×`** | **`4,436.24`** | **`1.08× / 7.08×`** | **`184 / 92`** |
| `search_co_mm_ts_v67` (460.8k) | `6,669.35` | `0.94× / 19.72×` | `1,937.43` | `1.02× / 1.97×` | `4,945.73` | `0.97× / 6.35×` | `894 / 454` |
| `search_random_1x` (460.8k) | `6,639.17` | `0.95× / 19.81×` | `2,184.67` | `0.90× / 1.75×` | `4,982.32` | `0.96× / 6.30×` | `4,375 / 2,217` |

### Hypothesis Verdicts

- **H1 — PASS**: Controlled ablation (`v67_cmpge1_flat0_b16` vs `v67_cmpge0_flat0_b16`, identical binary toggling only `cmpge_live_mode`) delivers a clean, repeatable **`~4–5%` speedup across all 3 regimes** (`massive_sparse`: `5,833.41` vs `6,129.32 µs`, `-4.83%`; `hot_overwrite`: `1,895.90` vs `1,974.60 µs`, `-3.99%`; `mixed_skew`: `4,493.60` vs `4,724.03 µs`, `-4.88%`) and cuts IQR by `1.4×–2.4×`.
- **H2 — PASS**: Adding contiguous flat-slab reads (`v67_cmpge1_flat1_b16` / `v67_cmpge1_flat1_b16_lf55`) beats both `v66_pipe0_b16_lf70` (**`1.09× / 1.05× / 1.08×`**) and `v65_soa_b16_lf70` (**`1.05× / 1.01× / 1.05×`**) across all 3 regimes, reaching **`5,774.09 µs` (`22.78×` POSIX)** on `massive_sparse`, **`1,874.85 µs` (`2.04×` POSIX)** on `hot_overwrite`, and **`4,440.68 µs` (`7.07×` POSIX)** on `mixed_skew`.
- **H3 — PASS (with nuanced `OA-DF-SH` vs `DF-SH-3R` finding)**: Both `search_oa_df_sh_v66` and `search_df_sh_3r_v67` beat `co_mm_ts_v67` and `random_1x` on all 3 holdout regimes at exact `460,800` ops/seed. Notably, **`search_oa_df_sh_v66`** (`1.86 ms` optimizer wall time) selected `bpol=2 (B16), cmpge=1, flat=1, gran=2` on **both seeds**, beating every other search method across all 3 regimes (`1.13× / 1.03× / 1.11×` vs `co_mm_ts_v67`) and achieving the fastest P50 overall on `hot_overwrite` (`1,874.60 µs`) and `mixed_skew` (`4,436.24 µs`). By contrast, raw-latency `df_sh_3r_v67` found the optimal config on seed 3101 but picked `hfn=0, cmpge=0, flat=0` on seed 3102 due to single-replicate Stage-1 CFS noise.
- **H4 — PASS**: Invariant (j) passes (`65,600` monotonic-gen slot states, `8,200` mode flips, negative control caught, `524,288` flat-slab indices, `36` live C-kernel checks, `630` cmpge ASIDs, `1,193,160` flat root reads); all 10 invariants (a)–(j) pass in `3.979s`, and `tests/test_v67.py` passes `4/4 OK` in `0.490s`.

## 4. Competing Hypotheses & Negative Findings (**C**)

1. **Small Incremental Gain from `flat_root_mode=1` Alone on CPU**: Adding `flat_root_mode=1` on top of `cmpge=1` gave `-1.0%` on `massive_sparse` (`5,774` vs `5,833 µs`), `-0.7%` on `hot_overwrite` (`1,882` vs `1,896 µs`), and neutral `+0.3%` on `mixed_skew` total (though `-5.7%` on `mixed_skew` `recover_us`: `875.2` vs `928.0 µs`), because the 8 KiB `root_pages[1024]` pointer table fits in L1d. Most of v6.7's win comes from H1 (`_mm512_cmpge_epu32_mask`) and removing v6.6's unconditional 4-way recovery prefetch loop.
2. **Seed Sensitivity of Raw-Latency Stage-1 Screening in 19-Knob Spaces**: When search dimensionality grew to 19 knobs with `~4–5%` per-knob effects, `df_sh_3r_v67` without overflow-aware screening suffered on seed 3102 (`hfn=0`), whereas `oa_df_sh_v66` stayed locked onto `bpol=2, cmpge=1, flat=1` on both seeds.

## 5. Uncertainties & Physical GPU Profiling Contract (**U**)

- **Hardware Scope**: `physical_gpu_ready = false` in this sandbox. `gno_v67_cmpge16_megakernel.cu` has not been compiled with `nvcc` or profiled on physical SM80+/SM90+ hardware.
- **Reproducibility**:
  ```bash
  PYTHONPATH=. python3 -m unittest -v tests/test_v67.py
  PYTHONPATH=. python3 experiments/v67/formal_verify.py
  PYTHONPATH=. python3 experiments/v67/experiment.py
  ```
