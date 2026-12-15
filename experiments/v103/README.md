# GPU-Native OS v10.3: 5th-Axis GF(2^8) Reed-Solomon Weighted Parity + Register-Carry Tile Folding + Hardware GFNI (`GNO-V103-AOSOA-5D-GF256-RS-REGCARRY-GFNI-122BIT`)

> **Hardware Honesty Statement**: All runtime measurements in this experiment were executed on a **CPU-only sandbox** (`physical_gpu_ready = false`, `is_measured_gpu = 0`; `Intel(R) Xeon(R) 6985P-C`, 2 vCPUs, `avx512f`, `avx512ifma`, `avx512vl`, `gfni`). No physical GPU was available. The CUDA implementation (`gno_v103_cuda_5d_gf256_rs.cu`) was syntax- and type-checked with `g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` (host and stubbed `-D__CUDACC__`), and `gf256-rs-roofline-v103.csv` reports **analytical HBM roofline projections only (`is_measured_gpu = 0`)**.

---

## H — Falsifiable Hypotheses

`v10.2` (`GNO-V102-AOSOA-4D-ANTIDIAG-GF2-AUTO-OMP-V2-122BIT`) hit two distinct ceilings:
1. **Algebraic Rank-Deficiency Wall**: Four unweighted $\text{GF}(2)$ XOR axes (row, column, main diagonal, anti-diagonal) cannot uniquely solve 4D rank-deficient kernels such as the 8-word $4\times 4$ octagonal kernel (`Mode 15`, $\text{rank}_{\text{GF}(2)} = 7 < 8$, nullity $1$) or the 16-word $4\times 5$ corner-free 4D 2-core (`Mode 16`, $\text{rank}_{\text{GF}(2)} = 14 < 16$, nullity $2$).
2. **Microarchitectural Clean-Scrub Store-Forwarding Wall**: `v10.2`'s per-column unaligned `_mm512_loadu_si512` / `_mm512_storeu_si512` updates to `diag_xor + d` and `anti_xor + a_lo` issued 16 overlapping 64-byte stores per $8\times 8$ tile (56-byte overlap between adjacent columns), causing x86-64 store-to-load forwarding stalls that made `v10.2` 4D +16.7% to +23.1% slower than `v10.1` 3D on clean steady-state scrubs.

**v10.3 Hypotheses**:
- **H1 (Algebraic Nullspace Resolution over $\text{GF}(2^8)$)**: Adding a single 5th parity axis — byte-lane $\text{GF}(2^8)$ Reed-Solomon weighted column parity `wcol_p[j] = XOR_i (alpha_i (*) X[i, j])` where $\alpha_i = 2^{i \bmod 255}$ in $\mathbb{F}_2[x]/(x^8+x^4+x^3+x+1)$ (`0x11B`) — and projecting the $\text{GF}(2)$ nullspace basis onto `wcol_p` in **Step 6** (`nullity <= 8`, strict full-rank `rk256 == nullity` and zero-residual verification, followed by the 122-bit Dual-$\mathbb{F}_{2^{61}-1}^2$ Commit-or-Rollback Gate) will:
  - Repair **8/8 words** on `Mode 15` (`non_solvable_4d_octagonal_8word_kernel`, nullity 1) and **16/16 words** on `Mode 16` (`nullity2_4x5_16word_gf256_burst`, nullity 2) with **0 oracle mismatches** and **0 silent corruptions** across all 122-bit tiers;
  - **Strictly reject** (`rep=0`, `det>=1`, `sil=0`) `Mode 17` (`rank_deficient_5x4_16word_gf256_kernel`, where $\text{rank}_{\text{GF}(2^8)} = 1 < 2$) and all adversarial modes (`Modes 10, 11, 12`).
- **H2 (Negative-Tax 5D Clean-Scrub Acceleration via Register-Carry + Hardware GFNI)**: Replacing per-column overlapping stores with **Register-Carry Tile Folding** (`_mm512_alignr_epi64` / `_mm512_permutex2var_epi64` keeping diagonal/anti-diagonal accumulators in ZMM registers across each $8\times 8$ tile and emitting only 2 non-overlapping aligned vector stores per tile) and accelerating the 5th-axis $\text{GF}(2^8)$ multiplication with single-instruction hardware **GFNI** (`_mm512_gf2p8mul_epi8`, with bit-exact portable fallback) will **eliminate the v10.2 store-forwarding stall** and make `v10.3` 5D **faster than `v10.2` 4D** (and competitive with or faster than `v10.1` 3D) on 4 MB and 16 MB `clean_steady` scrubs.
- **H3 (Mixed 5D Octagon Storm Survival)**: Under `Mode 18` (`mixed_5d_octagon_storm`: 64 corrupted words across 8 epochs combining 3D hex cycles, 4D 2-cores, and 4D octagons), `v10.3` `adaptive_S8_S1` will recover **64/64 words** with exact oracle digest (`ora=1`) while reducing latency by `>= 1.9x` vs `v10.3 s1` and `>= 3.0x` vs failing `v10.2 s1`.

---

## T — Test Method, Environment & Build Verification

- **Host CPU**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 vCPUs, `avx512f`, `avx512ifma`, `avx512vl`, `gfni`, `vpclmulqdq`, L1d 48 KiB)
- **OS / Toolchain**: `Linux 6.12.105+`, `gcc 12.2.0`, `Python 3.11.2`, `numpy 2.1.3`
- **OpenMP Policy**: `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0`
- **4-Target Compiler & Sanitizer Verification** (`0` warnings, `0` errors):
  1. Native AVX-512 IFMA + GFNI + OpenMP: `gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC`
  2. Non-GFNI fallback: `gcc -O3 -march=native -mno-gfni -fopenmp -Wall -Wextra -Werror -shared -fPIC`
  3. Portable non-SIMD / non-GFNI scalar: `gcc -O3 -mno-avx512ifma -mno-gfni -fopenmp -Wall -Wextra -Werror -shared -fPIC`
  4. ASan + UBSan (`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`): 56 runs across `64x128` and `19x23` shapes and Modes `0, 13, 14, 15, 16, 17, 18` -> **0 errors, 0 leaks**.
- **CUDA Syntax Verification**: `g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` (both host and stubbed `-D__CUDACC__`) -> **PASS**.
- **Part A (Equivalence & Adversarial Matrix)**: `64x128` (64 KB), 16 epochs, `dirty=8`, `scrub_interval=4`, `seed=10301`, 18 fault modes × 9 tiers = **162 rows** (`gf256-rs-equivalence-v103.csv`), compared against independent Pure-Python exact scalar oracle (`python_v103_oracle`).
- **Part B (4 MB & 16 MB Performance & Storm Crossover)**: `4 MB` (`512x1024`, 64 epochs, `dirty=16`, `seed=10302`) and `16 MB` (`2048x1024`, 32 epochs, `dirty=16`, `seed=10303`), 2 warmups + 5 measured trials per case (`regcarry-gfni-crossover-v103.csv`).
- **Part C (Analytical 1 GB GPU HBM Roofline, `is_measured_gpu = 0`)**: 10-event mixed storm (2× 2D, 2× 3D, 2× 4D, 4× 5D octagons) at 1 GB state (`gf256-rs-roofline-v103.csv`).

---

## D — Measured Data & PASS/FAIL Verdicts

### Part A: 162-Row Equivalence & Algebraic Boundary (`gf256-rs-equivalence-v103.csv`)
- **122-bit silent corruptions across all 144 authenticated rows (tiers `1..8`, modes `0..17`)**: **`0`** -> **PASS**.
- **Metadata footprint at `64x128` (64 KB)**: `v10.2` = `4,608 B`; `v10.3` = `5,632 B` (`+1,024 B` = `+1.56%` at 64 KB; `+0.0007%` at 1 GB).

| Fault Mode | Description | v10.1 3D | v10.2 4D GF(2) | v10.3 5D GF(2^8) RS (Tiers 5..8) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Mode 13 | 3D Hexagonal 6-word cycle | FAIL (`0/6`, det=2) | PASS (`6/6`, gf2=0) | **PASS (`6/6`, gf2=0, gf256=0, ora=1)** | **PASS** |
| Mode 14 | 4D Full-rank 10-word 2-core | FAIL (`0/10`, det=2) | PASS (`10/10`, gf2=1) | **PASS (`10/10`, gf2=1, gf256=0, ora=1)** | **PASS** |
| Mode 15 | 4D Octagonal 8-word kernel (nullity=1) | FAIL (`0/8`, det=2) | **FAIL (`0/8`, det=2)** | **PASS (`8/8`, gf2=0, gf256=1, ora=1)** | **PASS (H1)** |
| Mode 16 | 4×5 Corner-free 16-word 2-core (nullity=2) | FAIL (`0/16`, det=2) | **FAIL (`0/16`, det=2)** | **PASS (`16/16`, gf2=0, gf256=1, ora=1)** | **PASS (H1)** |
| Mode 17 | 5×4 Transpose 16-word kernel ($\text{rk}_{256}=1<2$) | REJECT (`det=2`) | REJECT (`det=2`) | **STRICT REJECT (`0/16`, gf256=0, det>=1, sil=0)** | **PASS (H1)** |
| Modes 10–12 | Adversarial MSB / Forged Tag / Replay | REJECT (`sil=0`) | REJECT (`sil=0`) | **STRICT REJECT (`0`, det>=1, sil=0)** | **PASS** |

### Part B: 4 MB & 16 MB CPU Measurements (`regcarry-gfni-crossover-v103.csv`, 5 trials p50)

| Size | Scenario | Policy | Tier | T | rc | gfni | Scrubs | p50 (us) | Repaired | Oracle | Speedup vs v10.2 |
| :--- | :--- | :--- | :--- | :-: | :-: | :-: | :-: | ---: | :--- | :-: | ---: |
| 4 MB | `clean_steady` | `s8` | v10.1 3D diag | 1 | 0 | 0 | 8 | 4,443.33 | 0 | 1 | 1.231x |
| 4 MB | `clean_steady` | `s8` | v10.2 4D GF(2) 1T | 1 | 0 | 0 | 8 | 5,468.11 | 0 | 1 | 1.000x |
| 4 MB | `clean_steady` | `s8` | **v10.3 5D RegCarry+GFNI 1T** | 1 | 1 | 1 | 8 | **4,220.13** | 0 | 1 | **1.296x** |
| 4 MB | `clean_steady` | `s8` | **v10.3 5D AUTO-OMP-v2** | 1 | 1 | 1 | 8 | **4,279.22** | 0 | 1 | **1.278x** |
| 4 MB | `clean_steady` | `s1` | v10.2 4D GF(2) 1T | 1 | 0 | 0 | 64 | 36,074.48 | 0 | 1 | 1.000x |
| 4 MB | `clean_steady` | `s1` | **v10.3 5D AUTO-OMP-v2** | 1 | 1 | 1 | 64 | **25,498.29** | 0 | 1 | **1.415x** |
| 4 MB | `mixed_5d_octagon_storm` | `s1` | v10.2 4D GF(2) 1T | 1 | 0 | 0 | 64 | 43,041.03 | 16/64 | **0 (FAIL)** | 1.000x |
| 4 MB | `mixed_5d_octagon_storm` | `s1` | v10.3 5D AUTO-OMP-v2 | 1 | 1 | 1 | 64 | 24,421.29 | **64/64** | **1 (PASS)** | 1.762x |
| 4 MB | `mixed_5d_octagon_storm` | `adaptive_S8_S1` | **v10.3 5D Adaptive** | 1 | 1 | 1 | 19 | **8,581.24** | **64/64** | **1 (PASS)** | **5.016x** (2.846x vs v10.3 s1) |
| 16 MB | `clean_steady` | `s8` | v10.1 3D diag | 1 | 0 | 0 | 4 | 12,347.78 | 0 | 1 | 1.167x |
| 16 MB | `clean_steady` | `s8` | v10.2 4D GF(2) 1T | 1 | 0 | 0 | 4 | 14,414.15 | 0 | 1 | 1.000x |
| 16 MB | `clean_steady` | `s8` | **v10.3 5D RegCarry+GFNI 1T** | 1 | 1 | 1 | 4 | **10,343.49** | 0 | 1 | **1.394x** |
| 16 MB | `clean_steady` | `s8` | **v10.3 5D AUTO-OMP-v2** | 2 | 1 | 1 | 4 | **10,469.21** | 0 | 1 | **1.377x** |
| 16 MB | `clean_steady` | `s1` | v10.2 4D GF(2) 1T | 1 | 0 | 0 | 32 | 82,394.31 | 0 | 1 | 1.000x |
| 16 MB | `clean_steady` | `s1` | **v10.3 5D AUTO-OMP-v2** | 1 | 1 | 1 | 32 | **50,675.28** | 0 | 1 | **1.626x** |
| 16 MB | `mixed_5d_octagon_storm` | `s1` | v10.2 4D GF(2) 1T | 1 | 0 | 0 | 32 | 83,505.32 | 16/64 | **0 (FAIL)** | 1.000x |
| 16 MB | `mixed_5d_octagon_storm` | `s1` | v10.3 5D AUTO-OMP-v2 | 1 | 1 | 1 | 32 | 52,041.28 | **64/64** | **1 (PASS)** | 1.605x |
| 16 MB | `mixed_5d_octagon_storm` | `adaptive_S8_S1` | **v10.3 5D Adaptive** | 2 | 1 | 1 | 15 | **26,591.04** | **64/64** | **1 (PASS)** | **3.140x** (1.957x vs v10.3 s1) |

- **Verdict**: **H1 PASS**, **H2 PASS** (`v10.3` 5D beats both `v10.2` 4D by `1.296x–1.626x` AND `v10.1` 3D by `1.053x–1.194x` on clean scrubs), **H3 PASS** (`64/64` recovery at `2.846x` / `1.957x` over `v10.3 s1`).

### Part C: 1 GB Analytical GPU HBM Roofline (`gf256-rs-roofline-v103.csv`, `is_measured_gpu = 0`)
- `poly1305_full_state_reauth`: `86,144.00 MB`, H100 `33,704.68 us`, B200 `14,113.83 us` (`3.9483x` slower than `v10.3`)
- `v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1`: `30,009.82 MB` (`rep=6/10, rb=4`), H100 `11,741.63 us`, B200 `4,916.81 us` (`1.3754x` slower than `v10.3`)
- `v103_aosoa_5d_gf256_rs_regcarry_adaptive_S8_S1`: `21,818.22 MB` (`rep=10/10, rb=0`, `meta=0.2960%`), H100 `8,536.59 us`, B200 `3,574.70 us` (`1.0000x`)

---

## C — Counter-Hypotheses, Trade-Offs & Algebraic Boundaries

1. **Exact Algebraic Boundary (`Mode 17` — 5×4 Transpose Kernel)**: Because `wcol_p[j]` applies row-indexed weights $\alpha_i$ along columns, a $4\times 5$ corner-free 2-core (`Mode 16`, nullity 2) projects onto 2 linearly independent $\text{GF}(2^8)$ column constraints ($\text{rank}_{\text{GF}(2^8)} = 2 \implies$ **SOLVABLE**), whereas its $5\times 4$ transpose (`Mode 17`, nullity 2) has $\text{rank}_{\text{GF}(2^8)} = 1 < 2$ and is **strictly rejected** (`rep=0`, `det>=1`, `sil=0`). Solving `Mode 17` would require a 6th axis (`wrow_p[i]`, column-indexed $\text{GF}(2^8)$ row parity).
2. **$\text{GF}(2^8)$ Generator Periodicity (`255` Rows)**: $\alpha_i = 2^{i \bmod 255}$ repeats every 255 rows. If a fault spans two rows separated by an exact multiple of 255 in the same column within a rank-deficient kernel, their weights collide. Step 6's strict `rk256 == nullity` check and the 122-bit Dual-$\mathbb{F}_{2^{61}-1}^2$ Commit-or-Rollback Gate guarantee such collisions are **never silently mis-repaired** (they fail closed to rollback).
3. **Host-Specific Hardware Acceleration**: Hardware `GFNI` (`_mm512_gf2p8mul_epi8`) is present on Intel Ice Lake / Sapphire Rapids / Granite Rapids (`Xeon 6985P-C`) and AMD Zen 4+; on CPUs without `GFNI`, the portable 4-bit nibble LUT / shift-XOR fallback produces bit-exact outputs (verified by `test_non_multiple_of_8_shapes_bit_exact_and_portable_fallback`) with higher clean-scrub compute cost.
4. **Measurement Uncertainty**: Sandbox CPU frequency scaling and hypervisor scheduling introduce `~2–5%` p50/p99 variance on 4 MB/16 MB timings (observed on 4 MB `clean_steady s1` single-trial jitter before warmup stabilization). All GPU roofline figures are strictly analytical (`is_measured_gpu = 0`).

---

## U — Usage, Reproducibility & Artifact Checksums

```bash
# Run Part A (162-row matrix) & Part B (4 MB / 16 MB benchmark)
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 -m experiments.v103.gf256_rs_experiment

# Run Part C (analytical 1 GB GPU HBM roofline, is_measured_gpu=0)
python3 experiments/v103/gf256_rs_roofline_v103.py

# Run combined regression test suite (v10.0 - v10.3)
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 -m unittest -v tests/test_v100.py tests/test_v101.py tests/test_v102.py tests/test_v103.py
```

### SHA-256 Checksums
```text
79a9493b101fdf06f88a9ae786e2dd9dcadf0af27ae2520e7066d0640fa80132  experiments/v103/__init__.py
5f08d288229800b667ddaca3b781ea9e2b214d8eed919a7962fab97e462c2b2d  experiments/v103/gno_v103_kernels.h
9b5a970584e5089cdd66270e574b2ff24bb038716fe1195914d92346b94551a5  experiments/v103/gno_v103_5d_gf256_rs_regcarry.c
1602469cbfdb2c79b37ae717a31b72b4ca8b0a17f9777babbb3f1b7402a77c5a  experiments/v103/gno_v103_cuda_5d_gf256_rs.cu
986b67acdd1873630f00dd68387c7ff8df406d74860d39b6bae4ebd3875dc5de  experiments/v103/gf256_rs_experiment.py
871ef64a1a32cfdc59ce69bbaa87088008ea160df9f5eb5f13c22e02b7bfce41  experiments/v103/gf256_rs_roofline_v103.py
d45cdf59b7c62771818fc9be878589516d4f3351d3004ec73a25a696f4b00618  experiments/v103/gf256-rs-equivalence-v103.csv
5b3d0445757621d2d46c3595ba41aba4d5ccfe2612c738751e1b67bee633f251  experiments/v103/regcarry-gfni-crossover-v103.csv
a62276429d7310ed6bfaebad696f1e827f608db58d3d5e179a7c6fa9e436b4b8  experiments/v103/gf256-rs-roofline-v103.csv
895f48c6ad1d806e9cdea894089c001b301fe4640b76359dac90f8350b000d1d  tests/test_v103.py
```
