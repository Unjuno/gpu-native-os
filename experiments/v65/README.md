# GPU-Native OS v6.5 (`GNO-SOA16`): Split-SoA 16-Way AVX-512 Buckets, Key-Gen-Only HWM Zeroing & Formal Invariant (h)

> **Hardware Scope Disclosure**: All runtime measurements in this directory were collected on a 2-vCPU Intel Xeon Platinum 8481C Linux container sandbox (48 KiB L1d, 2 MiB L2, 105 MiB L3, AVX-512F/DQ/VL; **`physical_gpu_ready = false`**). `gno_v65_soa16_megakernel.cu` is an emitted SM80+/SM90+ 16-lane half-warp coalesced CUDA kernel artifact (`SHA-256: ad71c549d9e0`) with an explicit `ncu` + NVML profiling contract; **no physical GPU latency, throughput, or energy numbers are claimed or extrapolated here**.

---

## 1. Falsifiable Hypotheses (**H**)

- **H1 (Split-SoA Layout + AVX-512F 16-Way `B16` 64B Cache-Line Buckets)**: Replacing v6.4's interleaved AoS union slab (`Bucket4_64` 64B / `Bucket8_64` 128B) with Split-SoA (`key_gen[32768]` 128 KiB, `val[32768]` 256 KiB, `epoch_stamp[32768]` 128 KiB — identical 512 KiB total footprint) and 16-way AVX-512F `B16` probing (`16 × uint32_t = 64B` = 1 cache line via `_mm512_load_si512` + `_mm512_cmpeq_epi32_mask`, with portable AVX2/scalar fallbacks) reduces P50 latency across all 3 holdout regimes vs `v64_force_b8_pf0` while cutting bucket overflows by `>85%` and maintaining `0` mismatches vs POSIX and the Python oracle.
- **H2 (Key-Gen-Only HWM Partial Zeroing — 4× Less Zeroing on Mode Flip)**: Because `val[]` and `epoch_stamp[]` are strictly unreachable unless `key_gen[slot] == (gen_hi | rk)`, zeroing only `key_gen[0 : kg_hwm_bytes]` (`cap × 4B`, max `128 KiB`, 4× smaller than v6.4's AoS `cap × 16B`) eliminates the v6.4 adaptive mode-flip bottleneck so `v65_soa_adapt_b16` beats `v64_force_b8_pf0` across all 3 regimes.
- **H3 (8-Dim `Phi_phys_v65` Restoring `filter_gran` for `DF-SH`)**: Restoring `filter_gran` (`is_sec64`) and adding `B16`/`Adapt-B16` indicators to the 8-dim physical basis fixes v6.4's H3 blind spot (`gran=1` selection) and allows `df_sh_v65_multi` to match or beat `co_mm_ts_v65_multi` at strict equal-op budget (`460,800` ops/seed).
- **H4 (Formal Invariant (h))**: Pure-Python verification proves `key_gen`-only HWM zeroing soundness across all 6 directed `B4 <-> B8 <-> B16` transitions + `gen_wrap` with poisoned `val[]`/`epoch_stamp[]` (plus negative-control mutation), 90 cross-mode `B4/B8/B16` parent-child bisimulation configs (`bucket_shift ∈ [19, 28]`), and 18 live C-kernel differential checks in `< 1.5s` (all 8 invariants (a)–(h) in `< 5s`).

---

## 2. Testbed & Experimental Protocol (**T**)

- **Environment**: 2-vCPU Intel Xeon Platinum 8481C, `gcc` `-O3 -march=native -Wall -Wextra -Werror -pthread` (plus verified portable `-O2 -mno-avx512f -mno-avx512dq` **48/48 bit-exact PASS** and `-O1 -g -fsanitize=address,undefined` **48/48 bit-exact PASS**). `physical_gpu_ready = false`.
- **Workload**: 15 ASIDs, 8 checkpoints (`E = 8`), `N = 184,320` ops/run across 3 unseen holdout regimes (`massive_sparse`, `hot_overwrite`, `mixed_skew`), 2 seeds (`3101, 3102`) × 7 ABBA-interleaved repeats = **14 samples per candidate per regime** (`588` cross-kernel checks + `18` Python oracle checks).
- **Equal-Op Search Budget**: Exactly **`460,800` training ops/seed** (`480 × 960`, all `n_ops % 960 == 0`, `train_regimes = {0, 2}`, `train_seed = seed + 100`) across all 4 methods (`df_sh_v65_multi`, `mf_co_sh_v2_multi`, `co_mm_ts_v65_multi`, `random_1x_multi`).
- **Artifacts & Checksums (SHA-256 prefix)**:
  - `measurements-v65-massive_sparse.csv`: `dd11178145cb`
  - `measurements-v65-hot_overwrite.csv`: `454388b4b52b`
  - `measurements-v65-mixed_skew.csv`: `57a05667be2e`
  - `search-v65.csv` (188 rows): `2d61892c5678`
  - `gno_v65_soa16_megakernel.cu`: `ad71c549d9e0`

---

## 3. Decision Criteria & Measured Results (**D**)

- **Correctness**: `cross_kernel_mismatches = 0/588`, `python_oracle_mismatches = 0/18`, `formal_verify = PASS (8/8 invariants, 4.94s)`, `tests/test_v65.py = 4/4 OK (0.562s)`, portable `48/48 PASS`, ASan+UBSan `48/48 PASS`.

### Holdout P50 Latency (`N = 184,320`, `E = 8`, 14 interleaved samples/cand, `physical_gpu_ready = false`)

| Candidate | `massive_sparse` P50 (µs) | vs v6.0 / v6.4-B8 / POSIX | Ov / B16G | `hot_overwrite` P50 (µs) | `mixed_skew` P50 (µs) | vs v6.0 / v6.4-B8 / POSIX | Ov / B16G |
|---|---:|---|---:|---:|---:|---|---:|
| `posix_pipe_criu` | `124,226.95` | `0.07× / 0.04× / 1.00×` | `0 / 0` | `3,710.97` | `28,934.58` | `0.19× / 0.18× / 1.00×` | `0 / 0` |
| `v60_spec_b4_adapt_lf70` | `8,301.67` | `1.00× / 0.66× / 14.96×` | `8,691 / 0` | `3,542.71` | `5,582.35` | `1.00× / 0.95× / 5.18×` | `4,274 / 0` |
| `v63_fib_high_off` (`B4, pf=0`) | `7,266.60` | `1.14× / 0.76× / 17.10×` | `8,460 / 0` | `3,190.63` | `6,738.54` | `0.83× / 0.79× / 4.29×` | `4,115 / 0` |
| `v64_force_b4_pf0` (AoS B4) | `5,749.46` | `1.44× / 0.95× / 21.61×` | `8,460 / 0` | `3,136.58` | `6,110.49` | `0.91× / 0.87× / 4.74×` | `4,115 / 0` |
| `v64_force_b8_pf0` (AoS B8) | `5,490.20` | `1.51× / 1.00× / 22.63×` | `1,607 / 0` | `3,161.73` | `5,304.74` | `1.05× / 1.00× / 5.45×` | `784 / 0` |
| `v65_soa_b4` (SoA B4) | `4,956.78` | `1.67× / 1.11× / 25.06×` | `8,460 / 0` | `2,828.14` | `4,670.81` | `1.20× / 1.14× / 6.19×` | `4,115 / 0` |
| `v65_soa_b8` (SoA B8) | `4,703.15` | `1.77× / 1.17× / 26.41×` | `1,607 / 0` | `2,869.90` | `4,611.54` | `1.21× / 1.15× / 6.27×` | `784 / 0` |
| **`v65_soa_b16_lf70`** | **`4,187.71`** | **`1.98× / 1.31× / 29.66×`** | **`152 / 0`** | `2,789.67` | **`4,382.60`** | **`1.27× / 1.21× / 6.60×`** | **`65 / 0`** |
| **`v65_soa_b16_lf55`** | `4,566.06` | `1.82× / 1.20× / 27.21×` | **`71 / 0`** | **`1,774.56`** | `4,497.29` | `1.24× / 1.18× / 6.43×` | **`32 / 0`** |
| **`v65_soa_adapt_b16`** | **`4,529.06`** | **`1.83× / 1.21× / 27.43×`** | `816 / 30` | **`2,033.68`** | **`4,411.72`** | **`1.27× / 1.20× / 6.56×`** | `450 / 30` |
| `search_df_sh_v65` (460.8k) | `5,654.27` | `1.47× / 0.97× / 21.97×` | `8,460 / 0` | `2,879.43` | `4,759.99` | `1.17× / 1.11× / 6.08×` | `4,596 / 0` |
| `search_mf_co_sh_v2` (460.8k) | `5,730.98` | `1.45× / 0.96× / 21.68×` | `451 / 15` | `2,968.07` | `5,606.07` | `1.00× / 0.95× / 5.16×` | `231 / 15` |
| **`search_co_mm_ts_v65` (460.8k)** | **`4,904.66`** | **`1.69× / 1.12× / 25.33×`** | `1,404 / 0` | **`2,857.20`** | **`4,644.14`** | **`1.20× / 1.14× / 6.23×`** | `827 / 0` |
| `search_random_1x` (460.8k) | `4,764.11` | `1.74× / 1.15× / 26.08×` | `8,467 / 0` | **`2,738.29`** | `4,899.78` | `1.14× / 1.08× / 5.91×` | `4,506 / 0` |

### Hypothesis Verdicts

- **H1 — PASS**: Pure Split-SoA layout alone speeds up identical `B4` (`4,956.78` vs `5,749.46 µs`, **`1.16×`**) and identical `B8` (`4,703.15` vs `5,490.20 µs`, **`1.17×`**) on `massive_sparse`. Adding 16-way AVX-512F `B16` (`v65_soa_b16_lf70`) achieves **`4,187.71 µs` (`1.31×` vs `v64_force_b8_pf0`, `1.98×` vs v6.0, `29.66×` vs POSIX)** on `massive_sparse` with **`-90.5%` overflows vs B8 (`152` vs `1,607`, `-98.2%` vs B4)**, and **`4,382.60 µs` (`1.21×` vs v6.4-B8, `IQR = 167.33 µs`, `ov = 65`)** on `mixed_skew`. On `hot_overwrite`, `v65_soa_b16_lf55` reaches **`1,774.56 µs` (`1.78×` vs v6.4-B8, `2.09×` vs POSIX)**.
- **H2 — PASS**: `v65_soa_adapt_b16` beats `v64_force_b8_pf0` across all 3 regimes: **`1.21×`** on `massive_sparse` (`4,529.06 µs`, `IQR = 278.24 µs`, `b16g = 30`), **`1.55×`** on `hot_overwrite` (`2,033.68 µs`, `b16g = 0`), and **`1.20×`** on `mixed_skew` (`4,411.72 µs`, `IQR = 150.66 µs`, `b16g = 30`).
- **H3 — PARTIAL / FAIL (Honest Negative Finding)**: Restoring `filter_gran` to 8-dim `Phi_phys_v65` fixed v6.4's `gran=1` blind spot (both seeds selected `gran=2` and `hfn=3`). However, `df_sh_v65_multi` still selected `bpol=0 (B4), lf=80` on both seeds (`5,654.27 / 2,879.43 / 4,759.99 µs`) and trailed `co_mm_ts_v65_multi` (`4,904.66 / 2,857.20 / 4,644.14 µs`) on all 3 regimes (`C1` below).
- **H4 — PASS**: Invariant (h) passes (`26` HWM transitions with poisoned cold arrays, negative control caught, `90` cross-mode bisimulation configs, `18` live C-kernel checks, `max_kg_hwm_bytes = 2,048 <= 131,072`); all 8 invariants (a)–(h) pass in `4.94s`, and `tests/test_v65.py` finishes in `0.562s`.

---

## 4. Competing Hypotheses & Negative Findings (**C**)

1. **Low-Fidelity Training Blind Spot for `B16` vs `B4` Under CFS Jitter**: At `n_ops = 23,040` on `train_regimes = {0, 2}`, per-ASID bucket overflow counts are small enough that `B4` and `B16` differ by less than host CFS scheduling jitter (`~100–300 µs`), causing single-replicate Stage-1 screening in `df_sh_v65_multi` to pick `bpol=0 (B4)` on both seeds. Including a sparse training regime or scoring directly on overflow-penalized latency is a clean next-cycle direction.
2. **Host Container CFS Variance**: Notice that across v6.4 and v6.5 runs, absolute wall-clock microseconds shift slightly with container CPU load (`posix_pipe_criu` `115.9 ms` vs `124.2 ms`), which is why every comparison uses **paired ABBA-interleaved execution within the same run** (`v60`, `v63`, `v64`, and `v65` interleaved back-to-back in the same loop).

---

## 5. Uncertainties & Physical GPU Profiling Contract (**U**)

- **Hardware Scope**: `physical_gpu_ready = false` in this sandbox. `gno_v65_soa16_megakernel.cu` (16-lane half-warp coalesced `key_gen[16]` load + `__ballot_sync` + single-lane `val` fetch) has not been compiled with `nvcc` or executed on physical SM80+/SM90+ hardware.
- **Reproducibility**:
  ```bash
  PYTHONPATH=. python3 -m unittest -v tests/test_v65.py
  PYTHONPATH=. python3 experiments/v65/formal_verify.py
  PYTHONPATH=. python3 experiments/v65/experiment.py
  ```
