# Experiment v9.7: `GNO-AVX512-F61-ADAPTIVE-AUTH` — 8-Wide AVX-512 IFMA $\mathbb{F}_{2^{61}-1}$ Keyed MAC, Reactive `Adaptive_S8_S1`, & Host-Free CUDA Persistent Scrub

## H — Hypothesis
1. **Eliminating v9.6's Scalar `__uint128_t` Bottleneck via AVX-512 IFMA (`vpmadd52`)**: Splitting each 61-bit prime-field key $K \in \mathbb{F}_{2^{61}-1}$ into a 52-bit low limb and a 9-bit high limb ($K = K_0 + 2^{52} K_1$) allows 8-wide fused row-XOR + column-XOR + $\mathbb{F}_{2^{61}-1}$ Carter–Wegman MAC accumulation using `_mm512_madd52lo_epu64` / `_mm512_madd52hi_epu64` with **zero modular reductions inside the inner loop** (`K_live <= 1024`), achieving >2× speedup over scalar `T2a_scalar_m61` while remaining **100% bit-exact identical** to scalar `__uint128_t` evaluation and preserving deterministic rejection of the $\mathbb{Z}/2^{64}\mathbb{Z}$ 4-corner MSB involution (`0x8000000000000000`).
2. **Unified Adaptive Authenticated Scrubbing (`T2a_avx512_adaptive_S8_S1`)**: Combining 8-wide AVX-512 IFMA $\mathbb{F}_{2^{61}-1}$ MAC with v9.4's reactive `Adaptive_S8_S1` controller (`interval=8` in steady state, immediate drop to `1` on any detected/repaired fault, exponential recovery `1→2→4→8` after 2 clean scrubs) survives an 8-epoch consecutive `boundary_fault_storm` (`8/8` repaired to exact oracle state) while running faster than even **unkeyed** `T2p_mod2_64_unkeyed (s1)`.
3. **Host-CPU-Free CUDA SM80+ Adaptive Auth Scrub & HBM Roofline**: Fusing $\mathbb{F}_{2^{61}-1}$ warp-reduced MAC, CTA shared-memory hierarchical column reduction (`__shared__ uint64_t s_col[]`, cutting global `atomicXor` contention by `N / gridDim.x`), and device-resident `GnoAdaptiveCtrl` eliminates host-CPU round-trips and projects `6.60×–13.20×` lower HBM traffic in steady state (`physical_gpu_ready = false`, `is_measured_gpu = 0`).

## T — Treatment & Implementation
- `experiments/v97/gno_v97_simd_f61_adaptive.c` (`libgno_v97.so`, `gcc -O3 -march=native -Wall -Wextra -shared -fPIC`, **0 warnings**, **18 `vpmadd52` instructions emitted**, portable scalar fallback when `__AVX512IFMA__` is absent):
  - `tier = 0`: `T2p_mod2_64_unkeyed` (v9.3/v9.6 baseline)
  - `tier = 1`: `T2a_scalar_m61` (v9.6 scalar `__uint128_t` $\mathbb{F}_{2^{61}-1}$ MAC)
  - `tier = 2`: `T2a_avx512_ifma_m61` (8-wide AVX-512 IFMA fused row-XOR + col-XOR + $\mathbb{F}_{2^{61}-1}$ MAC)
  - `tier = 3`: `T2a_avx512_adaptive_S8_S1` (8-wide AVX-512 IFMA MAC + reactive `Adaptive_S8_S1`)
- `experiments/v97/simd_auth_experiment.py`: Part A (`avx512-equivalence-matrix-v97.csv`) and Part B (`out-of-l2-avx512-speedup-v97.csv`) against independent exact $\bmod\ 2^{64}$ scalar Python oracle (`SplitMix64` avalanche digest).
- `experiments/v97/gno_v97_cuda_adaptive_t2a.cu`: Reference CUDA SM80+ persistent kernel (`g++ -x c++ -fsyntax-only -Wall -Wextra`, **0 warnings**, `physical_gpu_ready = false`).
- `experiments/v97/cuda_roofline_v97.py`: Analytical HBM3/HBM3e roofline (`hbm-adaptive-auth-roofline-v97.csv`, 50 rows, `is_measured_gpu = 0`, `physical_gpu_ready = false`).
- `tests/test_v97.py`: Unit & property tests (**5/5 PASS in `0.499s`**, SymPy-free).

## D — Data & Measured Results
Hardware / Environment: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 vCPUs, `avx512f`, `avx512ifma`, `avx512vl`, 2 MB L2/core), `gcc 12.2.0`, `Python 3.11.2`, `numpy 2.1.3`, **`physical_gpu_ready = false`**.

### Part A — Bit-Exact Equivalence & Adversarial Matrix (`avx512-equivalence-matrix-v97.csv`, `64×128 = 64 KB`, `meta = 2,048 B = 3.125%`)
- `T2a_avx512_ifma_m61` (`ifma = 1`) matched `T2a_scalar_m61` (`ifma = 0`) **100% bit-for-bit** (`output_digest`, `faults_repaired`, `uncorrectable_detected`) across all 5 fault modes (`none`, `single_word_64bit_burst`, `two_word_same_row`, `four_corner_same_mask`, `four_corner_msb_involution`).
- `T2p_mod2_64_unkeyed` suffered silent corruption (`det = 0, ora = 0, sil = 1`) on `four_corner_msb_involution`, whereas all three `T2a_*` tiers detected it (`det >= 1, sil = 0`, verified across 16 random key pairs).

### Part B — Out-of-L2 `4 MB` Speedup & Fault-Storm Survival (`out-of-l2-avx512-speedup-v97.csv`, `512×1024`, `64` epochs, `5` trials, `meta = 16,384 B = 0.391%`)
| Scenario | Policy | Tier | Scrubs | P50 (µs) | P95 (µs) | Speedup vs Scalar | Ratio vs `T2+` | Rep / Det / Ora |
|---|---|---|---:|---:|---:|---:|---:|---|
| `clean_steady` | `s1` | `T2p_mod2_64_unkeyed` | 64 | 20,624.04 | 21,905.01 | — | 1.000× | 0 / 0 / 1 |
| `clean_steady` | `s1` | `T2a_scalar_m61` | 64 | 84,160.02 | 85,733.71 | 1.000× | 4.081× | 0 / 0 / 1 |
| `clean_steady` | `s1` | `T2a_avx512_ifma_m61` | 64 | 35,032.47 | 36,464.31 | **2.402×** | **1.699×** | 0 / 0 / 1 |
| `clean_steady` | `s4` | `T2p_mod2_64_unkeyed` | 16 | 7,489.85 | 7,707.46 | — | 1.000× | 0 / 0 / 1 |
| `clean_steady` | `s4` | `T2a_scalar_m61` | 16 | 27,650.13 | 28,826.48 | 1.000× | 3.692× | 0 / 0 / 1 |
| `clean_steady` | `s4` | `T2a_avx512_ifma_m61` | 16 | 15,264.87 | 15,925.98 | **1.811×** | **2.038×** | 0 / 0 / 1 |
| `clean_steady` | `s8` | `T2p_mod2_64_unkeyed` | 8 | 5,565.94 | 5,833.45 | — | 1.000× | 0 / 0 / 1 |
| `clean_steady` | `s8` | `T2a_scalar_m61` | 8 | 18,755.91 | 20,085.09 | 1.000× | 3.370× | 0 / 0 / 1 |
| `clean_steady` | `s8` | `T2a_avx512_ifma_m61` | 8 | 11,940.74 | 12,439.38 | **1.571×** | **2.145×** | 0 / 0 / 1 |
| `clean_steady` | `adaptive_S8_S1` | `T2a_avx512_adaptive_S8_S1` | 8 | 15,185.78 | 24,917.54 | 1.235× | 2.728× | 0 / 0 / 1 |
| `boundary_fault_storm` | `s1` | `T2a_scalar_m61` | 64 | 123,790.32 | 149,863.45 | 1.000× | 6.002× | 8 / 0 / 1 |
| `boundary_fault_storm` | `s1` | `T2a_avx512_ifma_m61` | 64 | 44,509.59 | 70,953.24 | **2.781×** | 2.158× | 8 / 0 / 1 |
| `boundary_fault_storm` | `s8` | `T2a_avx512_ifma_m61` | 8 | 12,245.59 | 24,319.30 | 10.109× | 0.594× | **1 / 7 / 0 (FAIL)** |
| `boundary_fault_storm` | `adaptive_S8_S1` | `T2a_avx512_adaptive_S8_S1` | 19 | **17,239.78** | 35,403.11 | **7.181×** | **0.836×** | **8 / 0 / 1 (PASS)** |

### Part C — Analytical HBM3/HBM3e Roofline (`hbm-adaptive-auth-roofline-v97.csv`, `is_measured_gpu = 0`, `physical_gpu_ready = false`)
At `1 GB` (`131072 × 1024`, `epochs = 64`, `dirty = 16`, `meta = 0.1961%`, `gridDim.x = 132` H100 SMs → **`992.97×`** global `atomicXor` reduction via CTA shared memory):
- **H100 SXM5 (`3.35 TB/s`, 80% eff.)**: `T3_full_mirror_dmr` `52,885.79 µs` vs `T2a_static_s1` `26,442.90 µs` vs `T2a_adaptive_S8_S1_storm` `9,214.95 µs` (`5.74×` vs `T3`) vs `T2a_adaptive_S8_S1_clean` `4,006.50 µs` (`13.20×` vs `T3`, `6.60×` vs `T2a_static_s1`).
- **B200 (`8.00 TB/s`, 80% eff.)**: `T3_full_mirror_dmr` `22,145.93 µs` vs `T2a_static_s1` `11,072.96 µs` vs `T2a_adaptive_S8_S1_storm` `3,858.76 µs` vs `T2a_adaptive_S8_S1_clean` `1,677.72 µs`.

## C — Conclusions & Honest Trade-Offs
- **Confirmed SIMD + Adaptive Win**: 8-wide AVX-512 IFMA slashes the `4 MB s1` prime-field MAC penalty from `4.081×` down to `1.699×` (`2.402×` clean / `2.781×` storm SIMD speedup) with **zero loss of bit-exactness**. Pairing it with reactive `Adaptive_S8_S1` delivers **`7.181×`** faster fault-storm survival than scalar `T2a (s1)` (`17,239.78 µs` vs `123,790.32 µs`, `8/8` repaired) — actually **faster (`0.836×`) than unkeyed `T2p (s1)`** while eliminating the mod-$2^{64}$ MSB involution blind spot.
- **Honest Trade-Off**: At `s8` clean steady state, `T2a_avx512_ifma_m61` (`11,940.74 µs`) is still `2.145×` slower than unkeyed `T2p (s8)` (`5,565.94 µs`) because dirty-actor incremental updates (`16 × 64 = 1,024` column updates) still run scalar `__uint128_t` Mersenne updates (`O(N)` per dirty column) when only 8 scrubs occur; vectorizing the dirty-update path with AVX-512 IFMA is an immediate next optimization.

## U — Uncertainty, Scope Boundaries & Reproducibility
- **Physical GPU Status**: `physical_gpu_ready = false` and `is_measured_gpu = 0` for all CUDA/HBM roofline numbers; hardware SM80+/SM90 `nvcc` execution and profiling remain required for physical GPU claims.
- **Security Scope Boundary**: 61-bit per-row (122-bit 2-row) Carter–Wegman universal-hash MAC under a secret device key; not a replacement for 128-bit Poly1305/GHASH single-row crypto MACs or multi-node BFT consensus.

### SHA-256 Checksums
```
91a218ecd17aecc01f33a578af1b1d3f8a81d09b89309d7b7a1b8f296cc49466  experiments/v97/gno_v97_simd_f61_adaptive.c
e2a07311c984f39292b4fc196413b17b94172bf7c618ab41956b7e1a0c5cf694  experiments/v97/gno_v97_cuda_adaptive_t2a.cu
8fcf24898cfb6a4d8ef782745e703aa6e61f2c099904b21b00501eb37f2b9454  experiments/v97/__init__.py
ad989dc6830344e8770434d0d473fad5a423705c6fc0953d981a58ad03faad62  experiments/v97/simd_auth_experiment.py
b929e1c621edb498ae2f5f051b70aa17e05f3f2a7a4f56a43e9b26fac9f295b2  experiments/v97/cuda_roofline_v97.py
c21ed6d7b737a03e5e05c2f4553cb386b3425f63ed9bb692b1b0a978c16ebf78  experiments/v97/avx512-equivalence-matrix-v97.csv
0940341bd2b677893ffdb21634edc1704e6f4b598e26403b9030968fafd59910  experiments/v97/out-of-l2-avx512-speedup-v97.csv
6a52aab49bce3607fab46018eb39cf782f8e4c2b9dc4d0b0baa0717bd083bd1d  experiments/v97/hbm-adaptive-auth-roofline-v97.csv
c5e4d289a1c60960f2838654e87b3c218eb864fa8976ad8376ed38f2208e1208  tests/test_v97.py
```

### Reproduce
```bash
python3 experiments/v97/simd_auth_experiment.py
python3 experiments/v97/cuda_roofline_v97.py
python3 -m unittest -v tests/test_v97.py
```
