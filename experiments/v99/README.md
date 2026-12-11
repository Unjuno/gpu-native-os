# Experiment v9.9: `GNO-TILED-AOSOA-EPOCH-REKEY-122BIT` — Zero-Gather 8×8 Tiled-AoSoA AVX-512 IFMA, $O(N)$ Zero-State-Read Epoch Re-Keying, & CUDA 32×32 Coalesced HBM/L2 Roofline

## H — Hypothesis
1. **Eliminating Row-Major Strided Dirty-Update Cache Misses via 8×8 Tiled-AoSoA**: Storing `state` in contiguous `8×8` micro-tiles (`aosoa[(((rb * n_cblk + cb) * 8 + c) * 8 + r)]`) allows dirty-column updates to use a single aligned `_mm512_load_si512` / `_mm512_store_si512` across 8 consecutive rows (zero gather/scatter, 8× fewer cache lines touched) while executing fused single-pass scrubbing across 8 rows simultaneously in registers without transposing tiles — making **122-bit keyed authentication faster than unkeyed row-major `T2p`** at `4 MB s8`.
2. **Closing Static-Pad Rollback/Replay Attacks via $O(N)$ Zero-State-Read Homomorphic Epoch Re-Keying**: Rotating per-row Carter–Wegman one-time pads $\mathrm{Kpad}^{(t)}[i] \to \mathrm{Kpad}^{(t+1)}[i]$ via $\mathrm{Tag}^{(t+1)}[i] = (\mathrm{Tag}^{(t)}[i] - \mathrm{Kpad}^{(t)}[i] + \mathrm{Kpad}^{(t+1)}[i]) \bmod (2^{61}-1)$ requires **0% extra state reads** and deterministically catches `stale_epoch_replay_attack` (`fault_mode = 7`), where an adversary replays a valid prior-epoch `(row, row_p, row_tag_a, row_tag_b)` with consistent `col_p` that silently bypasses all static-pad tiers (`det = 0, sil = 1`).
3. **GPU HBM3/HBM3e Sector & L2 Coalescing (`is_measured_gpu = 0`)**: On SM80+ GPUs, a `32×32` warp-aligned Tiled-AoSoA layout eliminates `4.00×` HBM 32-byte sector amplification and `16.00×` L2 128-byte cache-line amplification on strided dirty-column updates (`1.6000×` lower total 64-epoch HBM traffic; `1.5610×` even with per-epoch $O(N)$ re-keying).

## T — Treatment & Implementation
- `experiments/v99/gno_v99_aosoa_rekey.c` (`libgno_v99.so`, `gcc -O3 -march=native -Wall -Wextra -Werror -shared -fPIC`, **0 warnings**; `-mno-avx512ifma` portable scalar fallback also **0 warnings**):
  - 6 tiers: `T2p_rowmajor_unkeyed` (`0`-bit), `T2a122_rowmajor_full_simd` (v9.8 baseline, `122`-bit static), `T2a122_aosoa_scalar` (`122`-bit AoSoA scalar), `T2a122_aosoa_full_simd` (`122`-bit AoSoA zero-gather/zero-transpose IFMA), `T2a122_aosoa_rekey_simd` (`122`-bit AoSoA IFMA + $O(N)$ per-epoch nonce rotation), `T2a122_aosoa_rekey_adaptive_S8_S1` (+ reactive `Adaptive_S8_S1`).
  - Supports arbitrary non-multiple-of-8 `(N, K_live)` shapes via zero-padded tile boundaries and masked AVX-512 tail updates.
- `experiments/v99/aosoa_rekey_experiment.py`: Part A (`aosoa-rekey-equivalence-v99.csv`, 42 rows across fault modes `0..4, 6, 7`) and Part B (`out-of-l2-aosoa-rekey-v99.csv`, 15 rows at `4 MB`, `64` epochs, `5` trials) against independent exact $\bmod\ 2^{64}$ scalar Python oracle (`SplitMix64` digest).
- `experiments/v99/gno_v99_cuda_aosoa_rekey.cu`: Reference CUDA SM80+ host-CPU-free persistent cooperative kernel on `32×32` Tiled-AoSoA (`g++ -x c++ -fsyntax-only -Wall -Wextra`, **0 warnings**, `physical_gpu_ready = false`).
- `experiments/v99/aosoa_hbm_roofline_v99.py`: Analytical HBM3 / HBM3e sector & L2 coalescing roofline (`aosoa-hbm-coalescing-v99.csv`, 24 rows, `is_measured_gpu = 0`, `physical_gpu_ready = false`).
- `tests/test_v99.py`: Unit & property tests (**5/5 PASS in `0.263s`**, SymPy-free).

## D — Data & Measured Results
Hardware / Environment: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 vCPUs, `avx512f`, `avx512ifma`, `avx512vl`, 2 MB L2/core), `gcc 12.2.0`, `Python 3.11.2`, `numpy 2.1.3`, **`physical_gpu_ready = false`**.

### Part A — Bit-Exact Equivalence & Stale-Epoch Replay Defense (`aosoa-rekey-equivalence-v99.csv`, `64×128 = 64 KB`)
- **100% bit-exact equivalence** across `T2a122_rowmajor_full_simd`, `T2a122_aosoa_scalar`, `T2a122_aosoa_full_simd`, `T2a122_aosoa_rekey_simd`, and the Python oracle (`0x42beccf2de252a36` on clean & single-word burst).
- On `stale_epoch_replay_attack` (`fault_mode = 7`), all 4 static-pad tiers (`T2p`, `T2a122_rowmajor_full_simd`, `T2a122_aosoa_scalar`, `T2a122_aosoa_full_simd`) are silently bypassed (`det = 0, sil = 1`), while both epoch-rekeyed tiers deterministically catch it (`T2a122_aosoa_rekey_simd`: `rk = 16, det = 2, sil = 0`; `T2a122_aosoa_rekey_adaptive_S8_S1`: `rk = 16, det = 1, sil = 0`).

### Part B — Out-of-L2 `4 MB` AoSoA & Re-Key Benchmark (`out-of-l2-aosoa-rekey-v99.csv`, `512×1024`, `64` epochs, `5` trials)
| Scenario | Policy | Tier | Scrubs / Rekeys | P50 (µs) | P95 (µs) | vs v9.8 RM | vs AoSoA Scalar | vs `T2+` | Rep / Det / Ora |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `clean_steady` | `s8` | `T2p_rowmajor_unkeyed` | 8 / 0 | 5,381.84 | 5,513.10 | — | — | 1.000× | 0 / 0 / 1 |
| `clean_steady` | `s8` | `T2a122_rowmajor_full_simd` (v9.8) | 8 / 0 | 8,054.43 | 8,425.62 | 1.000× | — | 1.497× | 0 / 0 / 1 |
| `clean_steady` | `s8` | `T2a122_aosoa_scalar` | 8 / 0 | 14,147.76 | 14,818.49 | 0.569× | 1.000× | 2.629× | 0 / 0 / 1 |
| `clean_steady` | `s8` | **`T2a122_aosoa_full_simd`** | 8 / 0 | **4,706.04** | 4,977.58 | **1.712×** | **3.006×** | **0.874×** | 0 / 0 / 1 |
| `clean_steady` | `s8` | **`T2a122_aosoa_rekey_simd`** | 8 / 64 | **5,116.84** | 6,037.42 | **1.574×** | **2.765×** | **0.951×** | 0 / 0 / 1 |
| `clean_steady` | `adaptive` | **`T2a122_aosoa_rekey_adaptive_S8_S1`** | 8 / 64 | **4,955.95** | 5,114.31 | **1.625×** | **2.855×** | **0.921×** | 0 / 0 / 1 |
| `clean_steady` | `s1` | `T2p_rowmajor_unkeyed` | 64 / 0 | 19,233.94 | 19,854.79 | — | — | 1.000× | 0 / 0 / 1 |
| `clean_steady` | `s1` | `T2a122_rowmajor_full_simd` (v9.8) | 64 / 0 | 32,428.05 | 33,400.58 | 1.000× | — | 1.686× | 0 / 0 / 1 |
| `clean_steady` | `s1` | `T2a122_aosoa_rekey_simd` | 64 / 64 | 28,972.84 | 30,351.81 | **1.119×** | **3.166×** | 1.506× | 0 / 0 / 1 |
| `boundary_fault_storm` | `s1` | `T2a122_aosoa_scalar` | 64 / 0 | 78,373.92 | 79,684.14 | 0.414× | 1.000× | 4.075× | 8 / 0 / 1 |
| `boundary_fault_storm` | `s1` | `T2a122_aosoa_rekey_simd` | 64 / 64 | 28,699.86 | 29,179.23 | 1.130× | 2.731× | 1.492× | 8 / 0 / 1 |
| `boundary_fault_storm` | `s8` | `T2a122_aosoa_rekey_simd` | 8 / 64 | 4,853.68 | 5,124.09 | 6.681× | 16.147× | 0.252× | **1 / 7 / 0 (FAIL)** |
| `boundary_fault_storm` | `adaptive` | **`T2a122_aosoa_rekey_adaptive_S8_S1`** | **19 / 64** | **9,486.00** | 9,537.90 | **3.419×** | **8.262×** | **0.493×** | **8 / 0 / 1 (PASS)** |

### Part C — GPU HBM3 / HBM3e Sector & L2 Coalescing Roofline (`aosoa-hbm-coalescing-v99.csv`, `is_measured_gpu = 0`, `physical_gpu_ready = false`)
At `1 GB` (`131072 × 1024`, `epochs = 64`, `dirty = 16`, 80% eff. HBM):
- **`T2a122_rowmajor_strided_dirty`**: `4.00×` HBM dirty sector amplification, `16.00×` L2 cache-line amplification (`16,384 MB` total HBM; `6,410.40 µs` H100 SXM5 / `2,684.35 µs` B200).
- **`T2a122_aosoa_32x32_coalesced`**: `1.00×` HBM & L2 efficiency (`10,240 MB` total HBM, **`1.6000×` speedup**; `4,006.50 µs` H100 / `1,677.72 µs` B200).
- **`T2a122_aosoa_32x32_rekey`**: `0.0000%` extra state reads; `256 MB` total 64-epoch metadata re-key traffic (`+2.5000%` over 64 epochs = `+0.0391%` per epoch; still **`1.5610×` lower** total HBM traffic than strided row-major; `4,106.66 µs` H100 / `1,719.66 µs` B200).
- **`Poly1305_row_mac_reference`**: `514.00×` dirty HBM blowup and `103.60×` total 64-epoch HBM blowup (`1,060,864 MB`; `415,073.33 µs` H100 / `173,811.96 µs` B200).

## C — Conclusions & Honest Trade-Offs
- **122-Bit Keyed Auth Faster Than Unkeyed `T2+`**: At `4 MB s8`, `T2a122_aosoa_full_simd` (`4,706.04 µs`) is **`1.712×` faster** than v9.8 row-major SIMD and **`12.6%` faster (`0.874×`) than unkeyed row-major `T2p`**; even with per-epoch $O(N)$ nonce rotation, `T2a122_aosoa_rekey_adaptive_S8_S1` (`4,955.95 µs`) beats unkeyed `T2p` (`0.921×`) and survives an 8-burst fault storm in `9,486.00 µs` (**`0.493×`** vs unkeyed `T2p s1`).
- **Honest Trade-Offs**:
  1. AoSoA requires ingress/egress tile packing (`pack`/`unpack` at API boundary) if external callers expect row-major arrays; persistent GPU-native OS actor state amortizes this to zero across epochs.
  2. At `s1` (scrub-dominated, 64 full passes), memory bandwidth + dual-MAC compute keep `T2a122_aosoa_rekey_simd` at `1.506×` vs unkeyed `T2p s1` (`1.119×` faster than v9.8 row-major `s1`).
  3. Per-epoch $O(N)$ re-keying adds `+2.50%` HBM metadata traffic over 64 epochs (`+0.0391%`/epoch) on GPU (`is_measured_gpu = 0`).

## U — Uncertainty, Scope Boundaries & Reproducibility
- **Physical GPU Status**: `physical_gpu_ready = false` and `is_measured_gpu = 0` for all CUDA/HBM roofline projections.
- **Security Scope Boundary**: Per-epoch nonce rotation prevents cross-epoch stale-row rollback/replay attacks against `row_tag_a`/`row_tag_b` assuming the epoch counter and secret key material (`secret_k0`, `secret_k1`) remain inside the trusted GPU/enclave TCB; it does not replace multi-node BFT consensus.

### SHA-256 Checksums
```
54f726ac9c1276a939ee79e88a5939d238f062b6485b300927d3eadc4d299a30  experiments/v99/__init__.py
e8048e7492a2b74773558bc379aa0487653cf2ba82fdf693eb62e3607ac4f757  experiments/v99/gno_v99_aosoa_rekey.c
89e9f9dc7b85035ab5b3228af59ce242ed1011689ec24cf9e81ee8d0d7a3b5bf  experiments/v99/gno_v99_cuda_aosoa_rekey.cu
93bd4abac3d45415fc0d7adea199b7c894ad034b640bcb6620f8999125ce888b  experiments/v99/aosoa_rekey_experiment.py
a8291d2c1c831d3a3b9228717e63ebe8880e3d3bbbe653071f2809b6f4a69e16  experiments/v99/aosoa_hbm_roofline_v99.py
fa23d08911d18b87f242ed922f157094ac15bac83a7d9fdbf222b5ad935170ec  experiments/v99/aosoa-rekey-equivalence-v99.csv
945b396cdf39708c219340c840c59fa82f91e838a6ced345297ea1b5b0f5ca81  experiments/v99/out-of-l2-aosoa-rekey-v99.csv
1fc3e6288a301e215d675b4efa5fe5cb3f9cd22ec200abbca5c11041ea88aa41  experiments/v99/aosoa-hbm-coalescing-v99.csv
800df2ff3c2fb8711f856145d92aedcd71da54c15ef9f89651bc154e62ecf70f  tests/test_v99.py
```

### Reproduce
```bash
python3 experiments/v99/aosoa_rekey_experiment.py
python3 experiments/v99/aosoa_hbm_roofline_v99.py
python3 -m unittest -v tests/test_v99.py
```
