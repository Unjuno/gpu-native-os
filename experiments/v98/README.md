# Experiment v9.8: `GNO-AVX512-122BIT-DUAL-F61-DIRTY-SIMD` — 122-Bit Dual-$\mathbb{F}_{2^{61}-1}^2$ Single-Pass MAC, AVX-512 IFMA 8-Row Dirty Updates, & Homomorphic vs. Poly1305 HBM Pareto

## H — Hypothesis
1. **Eliminating v9.7's `s8` Dirty-Update Bottleneck via `__uint128_t`-Free Pure 64-Bit AVX-512 IFMA**: Processing 8 rows in parallel during dirty-column mutations using `_mm512_madd52lo_epu64` / `_mm512_madd52hi_epu64` plus exact 64-bit Mersenne folding ($2^{52} \cdot \mathrm{hi} \equiv (\mathrm{hi} \ \& \ \mathrm{0x1FF}) \cdot 2^{52} + (\mathrm{hi} \gg 9) \pmod{2^{61}-1}$) slashes `clean_steady s8` latency without sacrificing 100% bit-exact equivalence to scalar `__uint128_t`.
2. **Upgrading Single-Row Integrity from 61-Bit → 122-Bit ($\mathbb{F}_{2^{61}-1}^2$) in One Memory Pass**: Computing two independent 61-bit Carter–Wegman row tags (`row_tag_a`, `row_tag_b`) from the same single read of `state[i, p]` adds **0% extra state HBM/DRAM reads** and only `+0.0977%` metadata (`0.488%` at `4 MB`, `0.294%` at `1 GB`), deterministically catching even a white-box `forged_tag_a_bypass_test` where tag A is forged (`det >= 1, sil = 0`).
3. **Homomorphic $O(1)$ Dirty Updates vs. Non-Homomorphic Poly1305 (`is_measured_gpu = 0`)**: Because standard Poly1305 lacks $O(1)$ additive single-word updates and requires full $O(K_{\mathrm{live}})$ row re-reads per dirty mutation, homomorphic `T2a122_dual_m61_adaptive` achieves **`512.50×`** lower dirty-update HBM traffic and **`103.30×`** lower total 64-epoch HBM traffic at `K_live = 1024`.

## T — Treatment & Implementation
- `experiments/v98/gno_v98_dual_f61_dirty_simd.c` (`libgno_v98.so`, `gcc -O3 -march=native -Wall -Wextra -Werror -shared -fPIC`, **0 warnings**, portable scalar fallback when `__AVX512IFMA__` is absent):
  - 6 tiers: `T2p_mod2_64_unkeyed` (`0`-bit), `T2a61_ifma_scalar_dirty` (v9.7 baseline, `61`-bit), `T2a61_ifma_full_simd` (`61`-bit + 8-row dirty SIMD), `T2a122_dual_scalar` (`122`-bit scalar oracle), `T2a122_dual_full_simd` (`122`-bit single-pass scrub + 8-row dirty SIMD), and `T2a122_dual_adaptive_S8_S1` (`122`-bit full SIMD + reactive `Adaptive_S8_S1`).
- `experiments/v98/dual_f61_experiment.py`: Part A (`dual-f61-equivalence-v98.csv`, 36 rows including `forged_tag_a_bypass_test`) and Part B (`out-of-l2-dual-f61-dirty-simd-v98.csv`, 15 rows at `4 MB`, `64` epochs, `5` trials) against independent exact $\bmod\ 2^{64}$ scalar Python oracle (`SplitMix64` digest).
- `experiments/v98/gno_v98_cuda_122bit_adaptive.cu`: Reference CUDA SM80+ host-CPU-free persistent kernel fusing dual $\mathbb{F}_{2^{61}-1}^2$ warp-reduced MAC + CTA shared-memory `s_col[]` reduction + device-resident `GnoAdaptiveCtrl` (`g++ -x c++ -fsyntax-only -Wall -Wextra`, **0 warnings**, `physical_gpu_ready = false`).
- `experiments/v98/security_roofline_v98.py`: Analytical security/HBM Pareto model (`security-pareto-v98.csv`, 30 rows, `is_measured_gpu = 0`, `physical_gpu_ready = false`).
- `tests/test_v98.py`: Unit & property tests (**5/5 PASS in `0.193s`**, SymPy-free).

## D — Data & Measured Results
Hardware / Environment: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 vCPUs, `avx512f`, `avx512ifma`, `avx512vl`, 2 MB L2/core), `gcc 12.2.0`, `Python 3.11.2`, `numpy 2.1.3`, **`physical_gpu_ready = false`**.

### Part A — Bit-Exact Equivalence & White-Box Forged-Tag-A Matrix (`dual-f61-equivalence-v98.csv`, `64×128 = 64 KB`)
- **100% bit-exact equivalence** across all 6 fault modes (`0..4`, `6`) between `T2a61_ifma_scalar_dirty` and `T2a61_ifma_full_simd`, and between `T2a122_dual_scalar` and `T2a122_dual_full_simd`.
- On `forged_tag_a_bypass_test` (`fault_mode = 6`), `T2p_mod2_64_unkeyed` and both 61-bit `T2a61_*` tiers are bypassed (`det = 0, sil = 1`), whereas all three 122-bit `T2a122_*` tiers deterministically catch it via independent `row_tag_b` (`det >= 1, sil = 0`).

### Part B — Out-of-L2 `4 MB` Dirty-SIMD & 122-Bit Dual-MAC Benchmark (`out-of-l2-dual-f61-dirty-simd-v98.csv`, `512×1024`, `64` epochs, `5` trials)
| Scenario | Policy | Tier | Auth Bits | Meta (%) | Scrubs | P50 (µs) | P95 (µs) | vs Ref | vs `T2+` | Rep / Det / Ora |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `clean_steady` | `s8` | `T2p_mod2_64_unkeyed` | 0 | 0.391% | 8 | 5,284.28 | 6,998.40 | — | 1.000× | 0 / 0 / 1 |
| `clean_steady` | `s8` | `T2a61_ifma_scalar_dirty` | 61 | 0.391% | 8 | 12,759.28 | 13,078.24 | 1.000× | 2.415× | 0 / 0 / 1 |
| `clean_steady` | `s8` | `T2a61_ifma_full_simd` | 61 | 0.391% | 8 | **7,442.56** | 7,583.33 | **1.714×** | **1.408×** | 0 / 0 / 1 |
| `clean_steady` | `s8` | `T2a122_dual_scalar` | 122 | 0.488% | 8 | 23,684.49 | 26,529.14 | 1.000× | 4.482× | 0 / 0 / 1 |
| `clean_steady` | `s8` | **`T2a122_dual_full_simd`** | **122** | 0.488% | 8 | **8,151.65** | 8,253.53 | **2.905×** | **1.543×** | 0 / 0 / 1 |
| `clean_steady` | `s1` | `T2p_mod2_64_unkeyed` | 0 | 0.391% | 64 | 19,199.08 | 20,426.35 | — | 1.000× | 0 / 0 / 1 |
| `clean_steady` | `s1` | `T2a61_ifma_full_simd` | 61 | 0.391% | 64 | 29,753.89 | 29,811.47 | 1.187× | 1.550× | 0 / 0 / 1 |
| `clean_steady` | `s1` | `T2a122_dual_scalar` | 122 | 0.488% | 64 | 89,112.77 | 90,871.00 | 1.000× | 4.642× | 0 / 0 / 1 |
| `clean_steady` | `s1` | `T2a122_dual_full_simd` | 122 | 0.488% | 64 | 31,905.22 | 32,236.29 | **2.793×** | 1.662× | 0 / 0 / 1 |
| `clean_steady` | `adaptive_S8_S1` | `T2a122_dual_adaptive_S8_S1` | 122 | 0.488% | 8 | 8,176.78 | 10,087.52 | 2.897× | 1.547× | 0 / 0 / 1 |
| `boundary_fault_storm` | `s1` | `T2a122_dual_scalar` | 122 | 0.488% | 64 | 88,916.14 | 91,765.23 | 1.000× | 4.631× | 8 / 0 / 1 |
| `boundary_fault_storm` | `s1` | `T2a122_dual_full_simd` | 122 | 0.488% | 64 | 31,882.37 | 33,846.23 | 2.789× | 1.661× | 8 / 0 / 1 |
| `boundary_fault_storm` | `s8` | `T2a122_dual_full_simd` | 122 | 0.488% | 8 | 7,883.66 | 8,239.38 | 11.279× | 0.411× | **1 / 7 / 0 (FAIL)** |
| `boundary_fault_storm` | `adaptive_S8_S1` | **`T2a122_dual_adaptive_S8_S1`** | **122** | 0.488% | **19** | **12,840.48** | 15,303.32 | **6.925×** | **0.669×** | **8 / 0 / 1 (PASS)** |

### Part C — Security & HBM Roofline Pareto (`security-pareto-v98.csv`, `is_measured_gpu = 0`, `physical_gpu_ready = false`)
At `1 GB` (`131072 × 1024`, `epochs = 64`, `dirty = 16`, 80% eff. HBM):
- **`T2a122_dual_m61_adaptive`** (`122`-bit/row, `244`-bit/2-row, `0.2937%` meta): **0.0000% extra state HBM read traffic** vs `T2a61` (`4,006.50 µs` on H100 SXM5, `1,677.72 µs` on B200; **`13.20×`** lower HBM traffic than `T3_full_mirror_dmr`).
- **`Poly1305_row_mac_reference`** (`128`-bit/row, non-homomorphic, no $O(1)$ dirty update): **`1,024.00×`** dirty state read blowup, **`512.50×`** dirty HBM traffic blowup, and **`103.30×`** total 64-epoch HBM traffic blowup (`413,871.38 µs` on H100 SXM5, `173,308.64 µs` on B200).

## C — Conclusions & Honest Trade-Offs
- **Dirty-SIMD + 122-Bit Fusion Win**: 8-row AVX-512 IFMA dirty vectorization cuts `T2a61 (s8)` overhead from `2.415× → 1.408×` (`1.714×` faster), and upgrading to **122-bit single-row authentication** adds only `+7.2%` at `s1` (`29.75 ms → 31.91 ms`) and `+9.5%` at `s8` (`7.44 ms → 8.15 ms`) — making **122-bit `T2a122_dual_full_simd (s8)` `1.565×` faster than v9.7's 61-bit `T2a61_ifma_scalar_dirty (s8)`**.
- **Fault-Storm Survival**: `T2a122_dual_adaptive_S8_S1` repairs **8/8** bursts in `12,840.48 µs` (`6.925×` faster than 122-bit scalar `s1` and **`0.669×` — 33% faster than unkeyed `T2p (s1)`**).
- **Honest Trade-Off**: Strided column access (`state[(i+k)*K_live + p]`) during dirty updates still causes L1/L2 cache-line stride overhead on CPU (`1.408×–1.543×` vs unkeyed `T2p (s8)`); a column-major / tiled-SoA layout would eliminate strided gathers at the cost of row-scrub layout trade-offs.

## U — Uncertainty, Scope Boundaries & Reproducibility
- **Physical GPU Status**: `physical_gpu_ready = false` and `is_measured_gpu = 0` for all CUDA/HBM roofline figures; real SM80+/SM90 `nvcc` execution remains required for physical GPU benchmarks.
- **Security Scope Boundary**: `T2a122_dual_m61` provides **122-bit single-row / 244-bit 2-row** information-theoretic Carter–Wegman universal-hash integrity under secret device keys (`KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b`). Per-row nonce pads `Kpad` must not be reused across independent forged-message queries under a chosen-ciphertext oracle without re-keying; this is single-node authenticated memory integrity, not multi-node BFT consensus.

### SHA-256 Checksums
```
d453f2830acd568abca52bded6b1ba3e28b66c15286642abd5082b012b65a6c5  experiments/v98/__init__.py
df576741212370a4eef70272e8079f5e22db60f309818eadcaf5de92552bc36a  experiments/v98/gno_v98_dual_f61_dirty_simd.c
730370db167ed92a70bfc02f2061e3e860ba0b3d96acb568b181b00935607cf5  experiments/v98/gno_v98_cuda_122bit_adaptive.cu
ce0f669438b0919474827192e01b95ba199c42d04eed20fef19f4c62d16034c6  experiments/v98/dual_f61_experiment.py
2af32192e778193f379f525e84bd72571fdf426cb012c7bcf345442062c47f8b  experiments/v98/security_roofline_v98.py
088b36760249c09bba5abbf27f4963cc87827210fb0ef7a38d59794da938177e  experiments/v98/dual-f61-equivalence-v98.csv
0f5855ee66c00f7c9726b93d146ebd17d3a945df811108fb2ada4f39aaeeaed9  experiments/v98/out-of-l2-dual-f61-dirty-simd-v98.csv
b3c242ce764d49fb69e9193a1130c1936e49040b8674c0ae00f3e4ab56646954  experiments/v98/security-pareto-v98.csv
750096a8f34f87a829c0e2aa047c0b95d42920b5ccfd523598967ee9e88e91e2  tests/test_v98.py
```

### Reproduce
```bash
python3 experiments/v98/dual_f61_experiment.py
python3 experiments/v98/security_roofline_v98.py
python3 -m unittest -v tests/test_v98.py
```
