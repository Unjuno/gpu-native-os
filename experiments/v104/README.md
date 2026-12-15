# GPU-Native OS v10.4 — GNO-V104-AOSOA-6D-NONGEOM-GF256-RS-REGCARRY-122BIT

Stacked on `v10.3` (`research/v103-aosoa-5d-gf256-rs-regcarry-122bit`, PR #191).

## Overview

`v10.4` resolves two algebraic ceilings left open by `v10.3` and geometric 6D Reed-Solomon codes while preserving `v10.3`'s zero-STLF Register-Carry Tile Folding (`_mm512_alignr_epi64`) and 122-bit Dual-$\mathbb{F}_{2^{61}-1}^2$ Atomic Commit-or-Rollback Gate:

1. **6th-Axis Symmetric $\text{GF}(2^8)/0\text{x}11\text{B}$ Weighted Row Parity (`wrow_p[N]`)**: Accumulated entirely in a register-resident AVX-512 ZMM vector (`v_wrow`) per 8-row AoSoA tile using hardware Intel `GFNI` (`_mm512_gf2p8mul_epi8`, with bit-exact portable byte-table fallback), adding `+0` inner-loop memory accesses and `+N * 8 B` metadata (`+512 B` at `64x128`, `+32 KB` / `0.1099%` total metadata at `1 GB`). Closes `v10.3`'s `5x4` vs `4x5` asymmetry.
2. **Non-Geometric Bijective Finite-Field-Inverse Weight Schedule (Zero Extra Metadata)**: Replaces standard geometric Reed-Solomon weights ($3^{i \bmod 255}$) with
   $$w(i) = \text{GF}(2^8)^{-1}\big(((7 \cdot i) \bmod 255) + 1\big) \in \text{GF}(2^8)^\times.$$
   Because $\gcd(7, 255) = 1$, $w(i)$ is a full 255-element bijection over $\text{GF}(2^8)^\times$. Breaking the constant geometric ratio $w(i+1)/w(i) = g$ eliminates the shift-invariant syzygy that forces geometric 6D RS to fail intra-tile `5x5` dense bursts (`24/25`), achieving **exhaustively proven `0 / 255` column-projection failures (`0 / 65,025` `(r0, c0)` shift failures)** on `5x5` dense (`25w`) and full rank on `5x6` (`30w`) and `6x5` (`30w`) bursts at **zero extra metadata bytes**.
3. **Step 6 Symmetric 6D Nullspace-Projected $\text{GF}(2^8)$ RS Solver ($V \le 32$, nullity $d \le 12$)**: Projects the 4D GF(2) RREF nullspace onto both `wcol_p` (5th axis) and `wrow_p` (6th axis), enforcing strict full rank (`rk256 == nullity`) and zero residual across all 6 axes before the 122-bit atomic gate.

---

## H — Falsifiable Hypotheses

- **H1 (Controlled Ablation — Zero-Metadata Syzygy Break)**: At identical 6D metadata (`6,144 B` at `64x128`), switching solely from geometric weights (`tier 2`, $3^{i \bmod 255}$) to non-geometric bijective inverse weights (`tier 3`, $\text{GF}(2^8)^{-1}((7i \bmod 255)+1)$) flips intra-tile Mode 18 (`5x5` dense `25w`) from **FAIL (`0/25`, rank `24/25`)** to **PASS (`25/25`, exact Pure-Python oracle match)** and additionally repairs Mode 19 (`5x6` `30w`) and Mode 20 (`6x5` `30w`), while strictly rejecting Mode 21 (`6x6` `36w`, `V > 32` and rank-deficient `34/36`) with `0` silent corruptions.
- **H2 (Register-Resident 6th Axis Throughput)**: Because `v_wrow` is accumulated in registers alongside `_mm512_alignr_epi64` tile folding and `GFNI`, 6-axis `v10.4` remains faster than 4-axis `v10.2` on clean-steady CPU workloads (`4 MB` and `16 MB`), while `v10.4 adaptive_S8_S1` repairs `158/158` words under `Mode 22` (`mixed_6d_5x5_storm`) where `v10.3` and `v10.4-geom` fail.
- **H3 (Analytical 1 GB GPU HBM Roofline)**: On a 1 GB state (`N=4096, K=32768`) under 10 mixed bursts (`octagon`, `4x5`, `5x4`, `5x5`, `5x6`), `v10.4` repairs `10/10` (`0` rollbacks vs `4` in `v10.4-geom` and `6` in `v10.3`), reducing projected HBM traffic and latency. *(Analytical model only: `is_measured_gpu = 0`, `physical_gpu_ready = false`.)*

---

## T — Test Method, Environment & Verification

- **Hardware / Environment Disclosure**: CPU-only sandbox (`Linux ace 6.12.105+`, `Intel(R) Xeon(R) 6985P-C`, `x86_64`, 2 vCPUs, `avx512f`, `avx512ifma`, `avx512vl`, `gfni`, `vpclmulqdq`), `gcc 12.2.0`, `Python 3.11.2`, `numpy 2.1.3`. **`physical_gpu_ready = false`, `is_measured_gpu = 0`**.
- **4-Target C Build Matrix (`-Wall -Wextra -Werror`)**:
  - Native AVX-512 IFMA + GFNI + OpenMP: **PASS** (0 warnings, 0 errors)
  - Non-GFNI (`-mno-gfni`): **PASS** (0 warnings, 0 errors)
  - Portable Scalar (`-mno-avx512ifma -mno-gfni`): **PASS** (0 warnings, 0 errors; verified bit-exact equality on `19x23` and `37x29`)
  - ASan + UBSan (`-fsanitize=address,undefined`): **PASS** (`105` runs across `64x128` & `19x23`, Modes `0, 15, 17, 18, 19, 20, 21, 22`, Tiers `0..6` -> `0` errors, `0` leaks)
- **CUDA SM80+ Reference (`gno_v104_cuda_6d_nongeom_rs.cu`)**: Host + stubbed `-D__CUDACC__` `g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` -> **PASS**.
- **Combined Regression Suite (`test_v100.py`–`test_v104.py`)**: **24/24 OK** (`19.198s`).

---

## D — Verified Experimental Data

### Part A: Exact Equivalence & Controlled Ablation (`64x128`, 119 rows, `gf256-6d-nongeom-equivalence-v104.csv`)
- Pure-Python clean oracle digest: `0x6a4495693d027bbb` | **122-bit silent corruptions: `0 / 119`**.
- Mode 17 (`5x4` `16w`): `v10.3` FAIL (`0/16`) | `v10.4-geom` PASS (`16/16`) | **`v10.4 non-geom` PASS (`16/16, ora=1`)**.
- Mode 18 (`5x5` dense `25w` intra-tile): `v10.3` FAIL (`0/25`) | **`v10.4-geom` FAIL (`0/25, det=8, ora=0`)** | **`v10.4 non-geom` PASS (`25/25, det=0, ora=1`)** at identical `6,144 B` metadata.
- Mode 19 (`5x6` dense `30w`): `v10.3` & `v10.4-geom` FAIL (`0/30`) | **`v10.4 non-geom` PASS (`30/30, det=0, ora=1`)**.
- Mode 20 (`6x5` dense `30w`): `v10.3` & `v10.4-geom` FAIL (`0/30`) | **`v10.4 non-geom` PASS (`30/30, det=0, ora=1`)**.
- Mode 21 (`6x6` dense `36w`): **STRICT REJECT (`0/36, det=8, ora=0, silent=0`)**.
- Modes 10–12 (adversarial MSB / forged tag / stale row replay): **STRICT REJECT (`0` silent corruptions)**.

### Part B: CPU-Sandbox Performance (`regcarry-6d-nongeom-crossover-v104.csv`, 2 warmups + 5 trials p50, `is_measured_gpu = 0`)

| Workload | `v10.2` 4D 1T | `v10.3` 5D 1T | `v10.4-geom` 6D 1T | `v10.4` 6D Non-Geom 1T | `v10.4` AUTO-OMP / Adaptive |
|---|---:|---:|---:|---:|---:|
| `4 MB clean_steady s8` | `2,533.81 us` | `1,897.82 us` | `2,134.30 us` | **`2,177.32 us`** (`1.164x` vs v10.2) | `2,163.70 us` (`T=1`, `1.171x` vs v10.2) |
| `4 MB clean_steady s1` | `18,026.74 us` | `11,748.15 us` | `13,318.13 us` | `13,327.19 us` | **`13,151.18 us`** (`1.371x` vs v10.2) |
| `4 MB mixed_6d_5x5_storm` (`158w`) | — | `25,271.65 us` (FAIL `8/158`) | `21,628.37 us` (FAIL `24/158`) | `13,591.87 us` (**PASS `158/158`**) | **`6,773.51 us`** (`adaptive_S8_S1`, **PASS `158/158`**) |
| `16 MB clean_steady s8` | `10,355.13 us` | `7,137.81 us` | `9,509.18 us` | **`8,685.78 us`** (`1.192x` vs v10.2) | `9,268.98 us` (`T=2`) |
| `16 MB clean_steady s1` | `80,179.18 us` | `49,988.49 us` | `56,200.29 us` | **`54,582.08 us`** (`1.469x` vs v10.2) | `55,115.50 us` (`T=1`) |
| `16 MB mixed_6d_5x5_storm` (`158w`) | — | `62,392.37 us` (FAIL `8/158`) | `65,259.79 us` (FAIL `24/158`) | `56,259.86 us` (**PASS `158/158`**) | **`29,477.31 us`** (`adaptive_S8_S1`, **PASS `158/158`**) |

### Part C: Analytical 1 GB GPU HBM Roofline (`gf256-6d-nongeom-roofline-v104.csv`, `is_measured_gpu = 0`, `physical_gpu_ready = 0`)
- `poly1305_full_state_reauth`: `86,016.00 MB`, H100 `33,654.59 us`, B200 `14,092.86 us` (`3.9919x`)
- `v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1`: `42,021.72 MB` (`rep=0/10, rb=10`), H100 `16,441.41 us`, B200 `6,884.84 us` (`1.9502x`)
- `v103_aosoa_5d_geom_rs_adaptive_S8_S1`: `33,834.97 MB` (`rep=4/10, rb=6`), H100 `13,238.26 us`, B200 `5,543.52 us` (`1.5702x`)
- `v104_aosoa_6d_geom_rs_adaptive_S8_S1`: `29,739.62 MB` (`rep=6/10, rb=4`), H100 `11,635.92 us`, B200 `4,872.54 us` (`1.3802x`)
- `v104_aosoa_6d_nongeom_rs_adaptive_S8_S1`: **`21,547.62 MB`** (`rep=10/10, rb=0, meta=0.1099%`), H100 **`8,430.72 us`**, B200 **`3,530.36 us`** (`1.0000x`)

---

## C — Counter-Hypotheses, Boundaries & Honest Trade-Offs

- **6th-Axis Clean-Steady Cost vs `v10.3`**: Adding the 6th axis (`wrow_p`) adds ~`13–21%` latency over 5-axis `v10.3` on clean-steady CPU scrubs (`2,177 us` vs `1,898 us` at 4 MB; `8,686 us` vs `7,138 us` at 16 MB) due to the extra `vpbroadcastb + vgf2p8mulb + vpxorq` per column, while still beating 4-axis `v10.2` by `1.16x–1.47x` thanks to Register-Carry folding.
- **`6x6` Dense Boundary (Mode 21)**: A `6x6` dense burst has 36 unknowns (`> V_MAX = 32`) and algebraic rank `34/36` under 6 axes; it is strictly rejected and rolled back safely under the 122-bit gate.
- **255-Element Periodicity**: $w(i)$ repeats modulo 255; erasures separated by an exact multiple of 255 rows or columns remain protected by the 122-bit Dual-$\mathbb{F}_{2^{61}-1}^2$ gate.
- **No Physical GPU Measurement**: All Part B timings are CPU-only (`2 vCPUs`); Part C is an analytical HBM roofline (`is_measured_gpu = 0`).

---

## U — Usage, Reproducibility & Checksums

```bash
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 -m unittest -v \
  tests/test_v100.py tests/test_v101.py tests/test_v102.py tests/test_v103.py tests/test_v104.py
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 experiments/v104/gf256_6d_nongeom_experiment.py
python3 experiments/v104/gf256_6d_nongeom_roofline_v104.py
```

### SHA-256 Checksums
```text
7f9720cc4e53995c1843d1579ad581b00084d094e3b9d76884714b95783b80a7  experiments/v104/__init__.py
7cf42713288eaa660eb6273e180ddf7ed988f2f8999e0e35c46b561fc4ec74b1  experiments/v104/gno_v104_kernels.h
c40095c08244a179c3fab3f728275a38c7ba459b3187c92d9f135272a006d69e  experiments/v104/gno_v104_6d_nongeom_rs_regcarry.c
7965b43a7560b593ff4ce8ff8c2743211dfbcf4229ada9d3ec2002114857bf7d  experiments/v104/gno_v104_cuda_6d_nongeom_rs.cu
0d5885a42f5af6abae952a9e662c753ac335fed80fd82522ed6c91ff6057bd7c  experiments/v104/gf256_6d_nongeom_experiment.py
b10ead9a9547a172c465ed69c55453d289f965678acdf857dcc6f6946cfae9ae  experiments/v104/gf256_6d_nongeom_roofline_v104.py
0e3b3080add388aacf7bdf2ecf6d3073192e788cd97db134f4de2b202e5e8d2f  experiments/v104/gf256-6d-nongeom-equivalence-v104.csv
55e980700872aa0a62921dbda42ce5a583560763d673638cbdca8492b2a2b7c7  experiments/v104/regcarry-6d-nongeom-crossover-v104.csv
70a69dda4ca0cbebaabbf2dfa56b802aae2c53a718240e7d50e9440145e6aa4f  experiments/v104/gf256-6d-nongeom-roofline-v104.csv
9e6545f2aac8e2f8ed0aae98e38f9ea8b2889164cf5615f726458f6d91fdf865  tests/test_v104.py
```
