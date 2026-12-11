# Experiment v9.6: `GNO-KEYED-MAC-BFT-TIER` — Prime-Field $\mathbb{F}_{2^{61}-1}$ Keyed Incremental Row MAC & Shared-Memory Hierarchical CUDA Scrub

## H — Hypothesis
1. **Algebraic Falsification of $\mathbb{Z}/2^{64}\mathbb{Z}$ Weighted Row Sums (`T2+`)**: Over $\mathbb{Z}/2^{64}\mathbb{Z}$, every odd weight $W_p$ satisfies $2^{63} \cdot W_p \equiv 2^{63} \pmod{2^{64}}$. Consequently, a **4-corner MSB-only fault** (`mask = 0x8000000000000000`) cancels *both* 2D-XOR row/column parities *and* mod-$2^{64}$ weighted row sums ($2^{63} + 2^{63} \equiv 0 \pmod{2^{64}}$) — even if $W_p$ is secret — producing silent corruption (`uncorrectable_detected = 0`, `silent_corruption = 1`).
2. **Prime-Field $\mathbb{F}_{2^{61}-1}$ Keyed Carter–Wegman Row MAC (`T2a_mersenne61_mac`)**: Splitting each 64-bit word into `(lo32, hi32)` with secret per-column keys `(KL[p], KH[p])` and per-row nonce pad `Kpad[i]` over the Mersenne prime field $\mathbb{F}_P$ ($P = 2^{61}-1$) eliminates all zero-divisors and MSB involutions, preserves $O(1)$ incremental dirty updates via division-free Mersenne folding, keeps identical metadata size `(2*N + K_live) * 8` bytes (`0.391%` at `4 MB`), self-heals single-word 64-bit bursts, and deterministically detects `four_corner_msb_involution` with `silent_corruption = 0`.
3. **CUDA SM80+ Shared-Memory Hierarchical Column Reduction**: Accumulating partial column XORs in `__shared__ uint64_t s_col[K_live]` inside each CTA before flushing once per column to global `e_col[p]` reduces global `atomicXor` contention by `N / gridDim.x` while keeping the `T2a_mersenne61_mac` scrub single-pass (`physical_gpu_ready = false` in this CPU sandbox).

## T — Treatment & Implementation
- `experiments/v96/gno_v96_keyed_mac.c` (`libgno_v96.so`, `gcc -O3 -march=native -Wall -Wextra -shared -fPIC`, 0 warnings):
  - `tier = 0` (`T2p_mod2_64_unkeyed`): v9.3/v9.5 2D-XOR + mod-$2^{64}$ odd-weighted row sum.
  - `tier = 1` (`T2a_mersenne61_mac`): 2D-XOR + keyed $\mathbb{F}_{2^{61}-1}$ Carter–Wegman row MAC:
    $$\mathrm{row\_tag}[i] = \left(K_{\mathrm{pad}}[i] + \sum_{p=0}^{K_{\mathrm{live}}-1} \left(\mathrm{lo}_{32}(S_{i,p}) K_L[p] + \mathrm{hi}_{32}(S_{i,p}) K_H[p]\right)\right) \bmod (2^{61}-1)$$
  - Uses SplitMix64 avalanche digest for `output_digest` (discovered during verification that FNV-1a over $\mathbb{Z}/2^{64}\mathbb{Z}$ also suffers from the exact same even-count $2^{63}$ MSB involution).
- `experiments/v96/gno_v96_t2a_shmem_persistent.cu`: Reference CUDA SM80+ persistent scrub kernel combining $\mathbb{F}_{2^{61}-1}$ warp-reduced row MAC with shared-memory CTA-local `s_col[]` column XOR reduction (syntax-checked with `g++ -x c++ -fsyntax-only -Wall -Wextra`, 0 warnings; `physical_gpu_ready = false`).
- `experiments/v96/keyed_mac_experiment.py`: Part A adversarial fault matrix (`64×128 = 64 KB`, `16` epochs, `dirty=8`, `scrub_interval=4`, `seed=9601`) and Part B out-of-L2 `4 MB` (`512×1024`, `16` epochs, `dirty=16`, `scrub_interval in {1, 4}`, `5` trials, `seed=9602`) against independent exact $\bmod\ 2^{64}$ scalar Python oracle `python_v96_oracle`.
- `tests/test_v96.py`: Unit & randomized 16-key adversarial property tests (`3/3 PASS` in `0.012s`).

## D — Data & Measured Results
Hardware / Environment: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 vCPUs, AVX-512, 2 MB L2/core), `/usr/bin/gcc`, `Python 3.11.2`, `numpy 2.1.3`, **`physical_gpu_ready = false`**.

### Part A — Adversarial MAC Fault Matrix (`adversarial-mac-matrix-v96.csv`, `64×128 = 64 KB`, `meta = 2,048 B = 3.125%`)
| Tier | Fault Mode | Repaired | Uncorrectable Detected | Oracle Match | Silent Corruption |
|---|---|---:|---:|---:|---:|
| `T2p_mod2_64_unkeyed` | `none` | 0 | 0 | 1 | 0 |
| `T2p_mod2_64_unkeyed` | `single_word_64bit_burst` | 1 | 0 | 1 | 0 |
| `T2p_mod2_64_unkeyed` | `two_word_same_row` | 0 | 2 | 0 | 0 |
| `T2p_mod2_64_unkeyed` | `four_corner_same_mask` | 0 | 2 | 0 | 0 |
| `T2p_mod2_64_unkeyed` | `four_corner_msb_involution` | 0 | **0** | **0** | **1** |
| `T2a_mersenne61_mac` | `none` | 0 | 0 | 1 | 0 |
| `T2a_mersenne61_mac` | `single_word_64bit_burst` | 1 | 0 | 1 | 0 |
| `T2a_mersenne61_mac` | `two_word_same_row` | 0 | 2 | 0 | 0 |
| `T2a_mersenne61_mac` | `four_corner_same_mask` | 0 | 2 | 0 | 0 |
| `T2a_mersenne61_mac` | `four_corner_msb_involution` | 0 | **2** | 0 | **0** |

### Part B — Out-of-L2 `4 MB` CPU Latency & Traffic Overhead (`out-of-l2-auth-overhead-v96.csv`, `512×1024`, `5` trials)
| Scrub Interval | Tier | Meta Bytes (%) | Traffic Bytes | P50 (µs) | P95 (µs) | Ratio vs `T2+` | Oracle Match |
|---:|---|---:|---:|---:|---:|---:|---:|
| `s1` | `T2p_mod2_64_unkeyed` | 16,384 (0.391%) | 73,416,704 | 3,903.53 | 3,917.38 | 1.000× | 1 |
| `s1` | `T2a_mersenne61_mac` | 16,384 (0.391%) | 73,416,704 | 17,108.22 | 18,003.20 | 4.383× | 1 |
| `s4` | `T2p_mod2_64_unkeyed` | 16,384 (0.391%) | 23,085,056 | 1,669.87 | 1,697.94 | 1.000× | 1 |
| `s4` | `T2a_mersenne61_mac` | 16,384 (0.391%) | 23,085,056 | 6,161.56 | 6,288.88 | 3.690× | 1 |

## C — Conclusions & Honest Trade-Offs
- **Confirmed Algebraic Win**: `T2p_mod2_64_unkeyed` is provably vulnerable to a 4-corner MSB-only fault (`0x8000000000000000`, `silent_corruption = 1`), whereas `T2a_mersenne61_mac` over $\mathbb{F}_{2^{61}-1}$ eliminates this blind spot (`det = 2`, `silent_corruption = 0`, verified across 16 randomized key pairs) with **0 additional metadata bytes** (`0.391%` at `4 MB`) and **0 additional memory traffic bytes**.
- **Honest CPU Compute Overhead**: On this x86_64 CPU, `T2a_mersenne61_mac` incurs a **`3.690×` (`s4`) to `4.383×` (`s1`)** P50 latency overhead over `T2p_mod2_64_unkeyed` because scalar `__uint128_t` multiply-accumulate + Mersenne folding inhibits AVX-512 auto-vectorization that `v * W[p]` receives. On HBM-bandwidth-bound GPUs, both tiers move identical HBM bytes, so the overhead is expected to shrink substantially once measured on physical SM80+ hardware.
- **Incidental Finding**: FNV-1a over $\mathbb{Z}/2^{64}\mathbb{Z}$ (`(h ^ v) * odd_prime mod 2^64`) shares the exact same even-count MSB involution; `v9.6` uses SplitMix64 avalanche mixing for `output_digest`.

## U — Uncertainty, Scope Boundaries & Reproducibility
- **Security Scope Boundary**: `T2a_mersenne61_mac` is a **61-bit per-row (122-bit across 2 corrupted rows)** Carter–Wegman universal-hash MAC under a secret device key; it protects against random multi-bit bursts and blind/key-oblivious algebraic attacks, NOT key-compromise or full multi-node Byzantine Fault Tolerance (BFT). For 128-bit single-row cryptographic authentication, pair with a 128-bit Poly1305/GHASH tag.
- **Physical GPU Status**: `physical_gpu_ready = false` in this container. `gno_v96_t2a_shmem_persistent.cu` is a syntax-verified CUDA SM80+ reference kernel; real H100/A100 execution and `nvcc` profiling remain required for hardware latency claims.

### SHA-256 Checksums
```
ee8ccbfdf8cee7ddf862791881dcd4ccc22407c229d805586a0ef3f6174e94af  experiments/v96/gno_v96_keyed_mac.c
31751d473ed95a59ab5c58b961b843c383403bd4656345126d555b61f9102a27  experiments/v96/gno_v96_t2a_shmem_persistent.cu
658729b721cab014f00aa26ba98634c48ce82d6aa50b74d3369c091c3c5666ae  experiments/v96/keyed_mac_experiment.py
e61a9f41744ba339303ea3ddc7ec8764e33614609e687d6fd1f450768df497c5  experiments/v96/adversarial-mac-matrix-v96.csv
a7dd91a991316d3711cfb2bc5870f7c50cee836cb093e596e98bddb4f1dd5799  experiments/v96/out-of-l2-auth-overhead-v96.csv
234ca30615c7b9d036eb6365fe6cafd0083646e11cb4768c829cc49f063aa8a5  tests/test_v96.py
```

### Reproduce
```bash
python3 experiments/v96/keyed_mac_experiment.py
python3 -m unittest -v tests/test_v96.py
```
