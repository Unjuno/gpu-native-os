# Experiment v10.3 (`GNO-V103-AOSOA-GF256-RS-SLIDING-TILE-AUTO-OMP-122BIT`)

**5th-Axis Factorized $\text{GF}(2^8)/0\text{x}11\text{B}$ Reed-Solomon Column Parity (Intel GFNI-Native) + Register-Buffered Sliding-Window 8×8 Tile Zero-STLF Accumulator + Step 5b Unified Byte-Parallel $\text{GF}(2^8)$ Gauss-Jordan Solver + Bandwidth-Saturation-Aware `AUTO-OMP-v3` on 8×8 Tiled-AoSoA with 122-Bit Dual-$\mathbb{F}_{2^{61}-1}^2$ Atomic Commit-or-Rollback Gate**

---

## H — Hypothesis

Extending v10.2 (`GNO-V102-AOSOA-4D-ANTIDIAG-GF2-AUTO-OMP-V2-122BIT`) with:
1. **5th-Axis Factorized $\text{GF}(2^8)/0\text{x}11\text{B}$ Reed-Solomon Column Parity (`rcol_p[K_live]`)**:
   - Uses AES / Intel-GFNI irreducible polynomial $0\text{x}11\text{B}$ ($x^8 + x^4 + x^3 + x + 1$) with primitive generator $g = 0\text{x}03$ (verified multiplicative order 255).
   - Factorized row weight $w(i) = g^{((rb \bmod 31) + 31 \cdot r)} = g^{rb \bmod 31} \cdot g^{31 \cdot r}$ where $rb = \lfloor i / 8 \rfloor$ and $r = i \bmod 8$, yielding 248 consecutive distinct nonzero weights per column while enabling single-instruction Intel GFNI (`_mm512_gf2p8mul_epi8`), portable AVX-512BW 4-bit nibble `vpshufb`, pure scalar LUT, and branch-free CUDA 64-bit SWAR with exact 1T == OpenMP XOR reduction.
   - Metadata cost: `+K_live * 8 B` (`+1 KB` at 64 KB, `+8 KB` at 4 MB / 16 MB, `+0.000763%` at 1 GB → `0.2961%` total metadata).
2. **Step 5b: Unified Byte-Parallel $\text{GF}(2^8)$ Gauss-Jordan Solver ($V \le 24$)**:
   - Combines 4D XOR equations (row, col, main-diag, anti-diag embedded in $\text{GF}(2) \subset \text{GF}(2^8)$) with 5th-axis weighted RS column equations over $\text{GF}(2^8)$ across all 8 byte lanes of 64-bit words simultaneously, gated by strict full column rank ($\text{rank}_{\text{GF}(2^8)}(H) = V$), zero residual across all 5 axes, and the 122-bit Dual-$\mathbb{F}_{2^{61}-1}^2$ Atomic Commit-or-Rollback Gate.
3. **Register-Buffered Sliding-Window 8×8 Tile Diag/Anti-Diag Accumulator (Zero-STLF) + `AUTO-OMP-v3`**:
   - Replaces v10.2's per-column 7/8-overlapping unaligned store→load STLF stalls on `out_diag_xor` and `out_anti_xor` with two `__m512i` sliding registers per axis updated via `_mm512_alignr_epi64` (`valignq`) and flushed once per 8-column tile (**8× fewer diag/anti RMW ops, 0 STLF stalls**).
   - Shifts the OpenMP scrub crossover threshold from 8 MB to 32 MB (`AUTO-OMP-v3`) after empirical measurement revealed that Zero-STLF + GFNI saturates the 2-vCPU KVM memory controller at 16 MB on 1 thread.

will:
- Shatter v10.2's 8-word 4D octagonal kernel (`rank 7/8 -> 8/8`, repaired `8/8`);
- Repair dense 2D tile bursts previously unsolvable under 4D $\text{GF}(2)$: **16-word 4×4 full dense** (`15/16 -> 16/16`) and **20-word 4×5 full dense** (`18/20 -> 20/20`);
- Strictly reject the rank-deficient **20-word 5×4 dense kernel** ($V=20 \le 24, \text{rank}_{\text{GF}(2^8)} = 19 < 20$) and all adversarial modes with **0 silent corruption**; and
- Deliver **faster clean-scrub p50 latency than both v10.2 (4D) and v10.1 (3D)** despite computing a 5th RS parity axis.

---

## T — Test Environment, Seeds, Build & Verification

- **Host CPU**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 vCPUs, `avx512f`, `avx512ifma`, `avx512bw`, `avx512vl`, `gfni`, 2 MiB L2)
- **Compiler & Runtime**: `gcc 12.2.0`, `Python 3.11.2`, `numpy 2.1.3`
- **OpenMP Controls**: `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0`
- **C Builds (all 0 warnings / 0 errors with `-Wall -Wextra -Werror`)**:
  - Native AVX-512 IFMA + GFNI (`-O3 -march=native -fopenmp`)
  - Non-GFNI AVX-512BW fallback (`-O3 -march=native -mno-gfni -fopenmp`)
  - Pure Scalar fallback (`-O3 -mno-avx512ifma -mno-avx512f -mno-gfni -fopenmp`)
  - ASan + UBSan (`-O2 -g -march=native -fsanitize=address,undefined`) — executed across all 20 modes × 2 shapes (`64×128` and non-8-multiple `37×45`) → **0 sanitizer errors**.
- **CUDA Build Check (`physical_gpu_ready = false`, `is_measured_gpu = 0`)**:
  - `g++ -x c++ -fsyntax-only -Wall -Wextra -Werror experiments/v103/gno_v103_cuda_gf256_rs_sliding.cu` → **0 warnings / 0 errors**.
  - Stubbed `-D__CUDACC__` device typecheck (`-Wall -Wextra -Werror`) → **0 warnings / 0 errors**.
- **Hardware Disclosure**: No physical GPU is attached in this container (`physical_gpu_ready = false`, `is_measured_gpu = 0`). Part C timings are strictly analytical HBM roofline projections; CPU-emulated timings and roofline projections are never conflated with measured GPU hardware timings.
- **Regression Suite**: `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 -m unittest -v tests/test_v100.py tests/test_v101.py tests/test_v102.py tests/test_v103.py` → **19/19 PASS**.

---

## D — Data & Verified Results

### Part A — 64 KB (`64×128`) 19-Mode × 9-Tier Equivalence & Adversarial Matrix (`gf256-rs-equivalence-v103.csv`, 171 data rows)
- Independent Pure-Python scalar oracle clean digest: `0x6589d8ba5fcf49ea`.
- Metadata footprint: `4,608 B` (`7.031%`, v10.2) → `5,632 B` (`8.594%`, v10.3, `+1 KB`).
- **Mode 15 (`4d_octagonal_8word_kernel`)**: v10.1/v10.2 FAIL (`rep=0, det=1`) → **v10.3 REPAIRED `8/8`** (`gf256_solves=1, ora=1, sil=0`).
- **Mode 16 (`dense_4x4_16word_rs_burst`)**: v10.1/v10.2 FAIL (`rep=0, det=1`) → **v10.3 REPAIRED `16/16`** (`gf256_solves=1, ora=1, sil=0`).
- **Mode 17 (`dense_4x5_20word_rs_burst`)**: v10.1/v10.2 FAIL (`rep=0, det=1`) → **v10.3 REPAIRED `20/20`** (`gf256_solves=1, ora=1, sil=0`).
- **Mode 18 (`non_solvable_5x4_20word_rs_kernel`)**: 20-word 5×4 dense kernel ($V=20 \le 24, \text{rank}_{\text{GF}(2^8)} = 19 < 20$). **Strictly rejected** (`rep=0, gf256_solves=0, det=1, sil=0`).
- **Zero silent corruption** across all 122-bit tiers on all 3 adversarial modes (`four_corner_msb_involution`, `forged_tag_a_bypass_test`, `stale_epoch_replay_attack`) and Mode 18.

### Part B — 4 MB & 16 MB Zero-STLF Sliding-Tile Ablation, `AUTO-OMP-v3` & 96-Word Mixed 5D RS Storm (`sliding-tile-crossover-v103.csv`, 22 data rows, 5 trials)

| Size | Scenario | Policy | Tier | Threads | Scrubs | p50 (µs) | Repaired | Oracle |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | :---: | :---: |
| 4 MB | `clean_steady` | `s8` | `v101_3d_diag_1T` | 1 | 8 | 4,482.08 | 0 | 1 |
| 4 MB | `clean_steady` | `s8` | `v102_4d_non_sliding_1T` | 1 | 8 | 5,581.34 | 0 | 1 |
| 4 MB | `clean_steady` | `s8` | **`v103_5d_rs_sliding_1T`** | 1 | 8 | **4,151.54** | 0 | **1** |
| 4 MB | `clean_steady` | `s1` | `v102_4d_non_sliding_1T` | 1 | 64 | 37,672.61 | 0 | 1 |
| 4 MB | `clean_steady` | `s1` | **`v103_5d_rs_sliding_1T`** | 1 | 64 | **27,340.74** | 0 | **1** |
| 4 MB | `mixed_5d_rs_storm_96w` | `s1` | `v102_4d_gf2_1T` | 1 | 64 | 42,159.09 | 0 | 0 |
| 4 MB | `mixed_5d_rs_storm_96w` | `s1` | `v103_5d_rs_sliding_1T` | 1 | 64 | 26,961.78 | 96 | 1 |
| 4 MB | `mixed_5d_rs_storm_96w` | `adaptive_S8_S1` | **`v103_5d_rs_sliding_adaptive`** | 1 | 22 | **9,999.92** | **96** | **1** |
| 16 MB | `clean_steady` | `s8` | `v101_3d_diag_1T` | 1 | 4 | 12,084.22 | 0 | 1 |
| 16 MB | `clean_steady` | `s8` | `v102_4d_non_sliding_1T` | 1 | 4 | 14,273.25 | 0 | 1 |
| 16 MB | `clean_steady` | `s8` | **`v103_5d_rs_sliding_auto_omp`** | 1 | 4 | **11,367.30** | 0 | **1** |
| 16 MB | `clean_steady` | `s1` | `v102_4d_non_sliding_1T` | 1 | 32 | 84,155.91 | 0 | 1 |
| 16 MB | `clean_steady` | `s1` | **`v103_5d_rs_sliding_auto_omp`** | 1 | 32 | **65,836.27** | 0 | **1** |
| 16 MB | `mixed_5d_rs_storm_96w` | `s1` | `v102_4d_gf2_1T` | 1 | 32 | 86,125.88 | 0 | 0 |
| 16 MB | `mixed_5d_rs_storm_96w` | `adaptive_S8_S1` | **`v103_5d_rs_sliding_adaptive`** | 1 | 18 | **36,395.75** | **96** | **1** |

- **Zero-STLF Sliding-Tile + GFNI Clean Speedups**:
  - `4 MB clean_steady s8`: **1.344×** faster than v10.2 4D (`4,151.54 µs` vs `5,581.34 µs`) and **1.080×** faster than v10.1 3D (`4,482.08 µs`).
  - `4 MB clean_steady s1`: **1.378×** faster than v10.2 4D (`27,340.74 µs` vs `37,672.61 µs`).
  - `16 MB clean_steady s8`: **1.256×** faster than v10.2 4D (`11,367.30 µs` vs `14,273.25 µs`) and **1.063×** faster than v10.1 3D (`12,084.22 µs`).
- **96-Word Mixed 5D RS Storm (`adaptive_S8_S1`)**: Repairs **96/96** words (`8/8` bursts: 4×8-word octagons + 4×16-word 4×4 dense tiles) with **2.696×** speedup over `s1` at 4 MB (`9,999.92 µs`) and **1.785×** at 16 MB (`36,395.75 µs`), where v9.9–v10.2 all fail (`0/96`).

### Part C — 1 GB Analytical GPU HBM Roofline Projection (`gf256-rs-roofline-v103.csv`, 72 data rows, `is_measured_gpu = 0`)

Mixed 5D RS Burst Regime at 1 GB (`131072×1024`, 8 bursts / 64 epochs = 2×2D + 2×3D-hex/4D-2core + 2×8-word octagon + 2×16-word 4×4 dense; `HBM_eff = 80%`):

| Architecture | Repaired / Rollbacks | Total HBM (MB) | Traffic ($\times S$) | H100 80% (µs) | B200 80% (µs) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `poly1305_full_state_reauth` | 0 / 8 | 83,456.00 | 81.5000 | 32,652.97 | 13,673.43 |
| `v99_aosoa_single_ecc_rollback` | 0 / 8 | 34,611.13 | 33.7999 | 13,541.94 | 5,670.69 |
| `v100_aosoa_2d_peel_adaptive_rollback` | 2 / 6 | 30,515.13 | 29.7999 | 11,939.34 | 4,999.60 |
| `v101_aosoa_3d_diag_peel_adaptive_rollback` | 2 / 6 | 30,515.27 | 29.8001 | 11,939.39 | 4,999.62 |
| `v102_aosoa_4d_antidiag_gf2_rollback` | 4 / 4 | 26,419.40 | 25.8002 | 10,336.85 | 4,328.55 |
| **`v103_aosoa_5d_gf256_rs_adaptive_S8_S1`** | **8 / 0** | **18,227.53** | **17.8003** | **7,131.70** | **2,986.40** |

- Speedups at 1 GB Mixed 5D RS Regime: **1.4494×** vs v10.2, **1.6741×** vs v10.1/v10.0, **1.8988×** vs v9.9, **4.5786×** vs Poly1305.

---

## C — Conclusions & Honest Trade-Offs

1. **Empirical Bandwidth-Saturation Finding (`AUTO-OMP-v2` 8 MB → `AUTO-OMP-v3` 32 MB)**: Removing STLF stalls with the sliding-window register accumulator accelerated 1T 16 MB scrubbing from `14,273 µs` to `11,361 µs` (~7.2 GB/s single-core), which saturated the 2-vCPU KVM memory controller so that 2T OpenMP regressed to `16,509 µs` due to bus contention and `PASSIVE` barrier overhead. Raising `OMP_SCRUB_MIN_BYTES` to `32 MB` (`AUTO-OMP-v3`) recovered the full `11,367 µs` 16 MB performance.
2. **Exact Algebraic Rank Boundary (`5×4` vs `4×5`)**: Adding 1 weighted $\text{GF}(2^8)$ column parity resolves every 4-row dense burst up to `4×6` (`V = 24, rank = 24/24`), whereas a `5×4` dense burst (`V = 20`) has only 4 weighted column equations (`rank = 19/20 < 20`) and is strictly rejected with atomic rollback and **0 silent corruption**.
3. **248-Row Weight Periodicity**: Factorized weights $w(i) = g^{(rb \bmod 31) + 31 r}$ repeat every 248 rows; two faults separated by an exact multiple of 248 rows in the same column share a weight, though they remain separated across row, main-diagonal, and anti-diagonal axes.
4. **No Conflation**: Bit-exact oracle equivalence, 122-bit universal-hash MAC forgery resistance ($\le 2^{-122}$), hardware ECC, and multi-node BFT are strictly distinct properties.

---

## U — Usage & Reproducibility (SHA-256 Checksums)

```bash
gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC \
    experiments/v103/gno_v103_gf256_rs_sliding_omp.c -o experiments/v103/libgno_v103.so
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 -m experiments.v103.gf256_rs_experiment
python3 experiments/v103/gf256_rs_roofline_v103.py
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 -m unittest -v tests/test_v100.py tests/test_v101.py tests/test_v102.py tests/test_v103.py
```

| File | SHA-256 |
| :--- | :--- |
| `experiments/v103/__init__.py` | `38591703f4a2ba7441d780d588cf73199b209212dc372116e5200714b300e692` |
| `experiments/v103/gno_v103_kernels.h` | `94e805820b6d283fb99c21298a46251f26b9536df05ee5412de52f5a61a277a0` |
| `experiments/v103/gno_v103_gf256_rs_sliding_omp.c` | `01e0a469737c31d07c1e092e0661b8a05a8826401262fb46d40accfdd079c727` |
| `experiments/v103/gno_v103_cuda_gf256_rs_sliding.cu` | `0a71ee3690eeea1f8ac1fb34e6645ee7e053dc688222cb05033e7e8b0beb6e1b` |
| `experiments/v103/gf256_rs_experiment.py` | `d618d7094e6c5b5bb2f63f16dc49558987d71274ebb14676e5b9918765f6a559` |
| `experiments/v103/gf256_rs_roofline_v103.py` | `86aa59040fc1ea14c3ff03366388a0f447338a3398b8cf0755c3fa31c651175d` |
| `experiments/v103/gf256-rs-equivalence-v103.csv` | `16902024c97f9f26170711cae1a0eb70d3421cc3c6921d87d364a19a83e26f23` |
| `experiments/v103/sliding-tile-crossover-v103.csv` | `f8d1f36f4a9a1b8ba39d9aa402cc6f478b171378401c53e1e37d059c2173a727` |
| `experiments/v103/gf256-rs-roofline-v103.csv` | `bfb84a88d5d7821294c51398bce7d1f0d73bed3de69852886ed31cff1789f32a` |
| `tests/test_v103.py` | `41d80ee1c6206c5a8d41e984647e6f40403be3465498e17408db04b0c2bb3508` |
