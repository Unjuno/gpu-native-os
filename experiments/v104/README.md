# GPU-Native OS v10.4 (`GNO-V104-AOSOA-6D-AESINV-RS-GFNI-122BIT`)

**6-Axis Bijective AES-Inverse $\mathrm{GF}(2^8)/\mathtt{0x11B}$ Reed-Solomon Parity (AVX-512 GFNI Register-Resident 6th Axis) + Step 6b Bounded 6-Axis $\mathrm{GF}(2^8)$ Gauss-Jordan Solver + 122-Bit Dual-$\mathbb{F}_{2^{61}-1}^2$ Atomic Commit-or-Rollback Gate**

Stacked on `research/v103-aosoa-gf256-weighted-rs-gfni-122bit` (PR #195, HEAD `47ea51db`).

> **Hardware Disclaimer**: All runtime benchmarks were executed on a 2-core CPU-only Linux host (`physical_gpu_ready = false`). GPU HBM3/HBM3e figures are analytical roofline projections (`is_measured_gpu = 0`) and must not be interpreted as physical GPU measurements.

## First-Principles Algebraic Breakthrough

In v10.3 (5-axis parity: `row_p`, `col_p`, `diag_p`, `anti_p`, `wcol_p`), 20-word `5×4` dense tiles (Mode 17) are rank-deficient (`0/20` repaired). Naively adding a 6th weighted row parity axis (`wrow_p[N]`) with standard geometric Reed-Solomon weights ($w_{\text{row}}(r) = \mathtt{0x03}^{r \bmod 255}, w_{\text{col}}(c) = \mathtt{0x03}^{c \bmod 255}$, or even distinct geometric generators $\mathtt{0x03}^r, \mathtt{0x05}^c$) still hits a **bilinear shift-invariant syzygy** with `diag_p` and `anti_p`, causing rank drops on:
- `5×5 - 1` hollow 24-word tile (Mode 19): `rank = 23/24` (FAIL under `6D-Geom`)
- `5×5` dense 25-word 200-byte tile (Mode 20): `rank = 24/25` (FAIL under `6D-Geom`)
- `6×5` dense 30-word 240-byte tile (Mode 21): rank-deficient (FAIL under `6D-Geom`)

v10.4 breaks this geometric syzygy at **zero extra metadata and zero extra instructions** by replacing geometric weights with **bijective AES-inverse non-geometric weights** (algebraic degree 254 in $\mathrm{GF}(2^8)/\mathtt{0x11B}$):
- Row weight (5th axis `wcol_p[K_live]`): $w_{\text{row}}(r) = ((r \bmod 255) + 1)^{-1} \in \mathrm{GF}(2^8)^\times$
- Column weight (6th axis `wrow_p[N]`): $w_{\text{col}}(c) = (((7c + 3) \bmod 255) + 1)^{-1} \in \mathrm{GF}(2^8)^\times$ ($\gcd(7, 255) = 1 \implies$ strictly bijective on $\{0 \dots 254\}$)

In the single-pass AVX-512 GFNI AoSoA kernel, the 6th axis `wrow_p[r]` is accumulated **100% register-resident** in a single ZMM register (`v_wrow`) per 8-row block using `_mm512_gf2p8mul_epi8` (`12` hardware `vgf2p8mulb` instructions emitted in `libgno_v104.so`), with zero inner-loop memory writes and zero cross-thread OpenMP reduction buffers.

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1 (Algebraic Syzygy Breaking)**: Replacing geometric 6D RS weights (`6D-Geom`) with bijective AES-inverse weights (`6D-AESInv`) lifts Modes 19 (`5×5-1`, 24w), 20 (`5×5`, 25w), and 21 (`6×5`, 30w) from `0` repaired to full exact recovery (`24/24`, `25/25`, `30/30`, `0` oracle mismatches) at identical metadata (`6,144 B` at 64 KB) and instruction count, while strictly rejecting Mode 22 (`6×6`, 36w; post-peel 32-word core has exact $\mathrm{rank}_{\mathrm{GF}(2^8)} = 31/32$) and adversarial Modes 10–12 with `0` silent corruption.
  - **H2 (Register-Resident 6th-Axis Overhead & GFNI Speedup)**: Keeping `v_wrow` register-resident keeps clean-steady 1T overhead within $\le 5\%$ vs. v10.3 at 4 MB and 16 MB, and hardware GFNI achieves $\ge 7\times$ speedup over `-mno-gfni` SWAR / Pure Scalar with bit-identical digests across all 24 modes.
  - **H3 (Analytical 1 GB HBM Roofline)**: On 1 GB `mixed_6d_aesinv_tile_burst` (8 bursts), eliminating `6D-Geom`'s 3 rollbacks and v10.3's 5 rollbacks reduces analytical HBM traffic vs. both baselines (`is_measured_gpu = 0`).
- **T (Test Environment & Methods)**:
  - Host: Linux `6.12.105+` x86_64, 2-core `Intel(R) Xeon(R) 6985P-C` (`avx512f`, `avx512ifma`, `avx512vbmi`, `gfni`), no physical GPU (`physical_gpu_ready = false`).
  - Toolchain: `gcc 12.2.0` (`-O3 -march=native -fopenmp -Wall -Wextra -Werror`), Python `3.11.2`, `numpy 2.1.3`.
  - Part A: `64×128` (64 KB), 24 modes × 8 tiers = 192 rows (`gf256-6d-aesinv-equivalence-v104.csv`), seed `20261215`.
  - Part B: 4 MB (`512×1024`) and 16 MB (`2048×1024`), 32 epochs, 4 dirty cols/epoch, 7 trials per config (p50/p95/p99, `gfni-6d-crossover-v104.csv`).
  - Part C: 1 GB (`131072×1024`) analytical HBM3/HBM3e roofline at `HBM_eff = 0.80` (`gf256-6d-aesinv-roofline-v104.csv`, `is_measured_gpu = 0`).
- **D (Pass / Fail / Uncertain Criteria)**:
  - **PASS** if: `0` oracle mismatches on all solvable modes (0–9, 13–21, 23), `0` silent corruption across all 192 Part A rows, bit-exact equality across Native GFNI / `-mno-gfni` SWAR / Pure Scalar / `T10` scalar tier across all 24 modes, clean ASan+UBSan on tail shape `37×53`, clean CUDA SM80+ `-D__CUDACC__` typecheck, and 26/26 regression tests (`test_v100.py`–`test_v104.py`) PASS.
  - **FAIL** on any silent corruption, oracle mismatch, or sanitizer error.
  - **UNCERTAIN** on physical GPU execution latency until measured on real SM80+ hardware.
- **C (Counter-Hypotheses, Trade-Offs & Boundaries)**:
  - **Mode 22 (`6×6` 36-word dense tile)**: Strictly unsolvable under 6-axis parity (4 corners peel; 32-word core has exact $\mathrm{rank}_{\mathrm{GF}(2^8)} = 31 < 32$), strictly rejected (`0/36`, `0` silent corruption).
  - **255-Element Periodicity**: Both $w_{\text{row}}(r)$ and $w_{\text{col}}(c)$ repeat modulo 255.
  - **16 MB 2T KVM Contention (Honest Negative Finding)**: On this 2-vCPU KVM container, 2T `AUTO-OMP-v2` on 16 MB `clean_steady s8` (`17,978.68 µs`) is slower than 1T (`12,904.12 µs`) due to 2-vCPU memory-controller and OpenMP barrier contention.
  - **Metadata & Clean HBM Trade-Off**: Adding `wrow_p[N]` adds `+N * 8 B` (`+512 B` at 64 KB → `6,144 B` = `9.375%`; `+1 MB` at 1 GB → `0.3937%` total metadata, `+4.62%` analytical clean-steady HBM traffic due to `wrow_p` dirty-col RMW).
- **U (Measurement Uncertainty)**:
  - 2-vCPU KVM container scheduling jitter introduces p95/p99 variance on multi-threaded 16 MB runs (reported verbatim in `gfni-6d-crossover-v104.csv`).

## Measured Results

### Part A — Equivalence & Direct In-C `6D-Geom` vs. `6D-AESInv` Ablation (`64×128`, 192 rows, oracle `0xd2b896706952bf08`)

| Mode | Pattern | v10.3 (5D) | v10.4 `6D-Geom` | v10.4 `6D-AESInv` | Silent |
| :--- | :--- | :--- | :--- | :--- | :---: |
| Mode 17 | `5×4` dense (20w) | FAIL (`0/20`) | PASS (`20/20`) | **PASS (`20/20, ora=1`)** | `0` |
| Mode 18 | `6×4` dense (24w) | FAIL (`0/24`) | PASS (`24/24`) | **PASS (`24/24, ora=1`)** | `0` |
| Mode 19 | `5×5 - 1` hollow (24w) | FAIL (`0/24`) | **FAIL (`0/24, rank 23/24`)** | **PASS (`24/24, ora=1`)** | `0` |
| Mode 20 | `5×5` dense 200B (25w) | FAIL (`0/25`) | **FAIL (`0/25, rank 24/25`)** | **PASS (`25/25, ora=1`)** | `0` |
| Mode 21 | `6×5` dense 240B (30w) | FAIL (`0/30`) | **FAIL (`0/30`)** | **PASS (`30/30, ora=1`)** | `0` |
| Mode 22 | `6×6` dense 288B (36w) | REJECT | REJECT | **STRICT REJECT (`0/36, rank 31/32`)** | `0` |
| Mode 23 | `mixed_6d_aesinv_tile_storm` (157w) | FAIL (`24/157`) | FAIL (`68/157`) | **PASS (`157/157, 7g, ora=1`)** | `0` |

### Part B — CPU Single-Pass, Adaptive Crossover & GFNI Ablation (7 trials, p50, `physical_gpu_ready = false`)

| Size | Workload | Config | p50 (µs) | p95 (µs) | Repaired | Notes |
| :--- | :--- | :--- | ---: | ---: | :---: | :--- |
| 4 MB | `clean_steady` (s8) | v10.2 1T | 3,049.41 | 3,120.89 | 0 | Baseline |
| 4 MB | `clean_steady` (s8) | v10.3 5D GFNI 1T | 3,139.19 | 3,248.50 | 0 | 5D baseline |
| 4 MB | `clean_steady` (s8) | v10.4 6D-AESInv GFNI 1T | 3,267.16 | 3,522.11 | 0 | `+4.08%` vs. v10.3 |
| 4 MB | `clean_steady` (s8) | v10.4 6D-AESInv Adapt s8 | 3,174.38 | 3,503.06 | 0 | `+1.12%` vs. v10.3 |
| 4 MB | `clean_steady` (s8) | v10.4 6D-AESInv SWAR / Scalar | 35,124.00 / 27,428.47 | — | 0 | GFNI **10.75× / 8.40×** |
| 4 MB | `mixed_6d_storm_157w` | v10.4 6D-AESInv s1 1T | 19,969.11 | 20,062.65 | **157/157** | `ora=1` (v10.3 `24/157`, 6D-Geom `68/157`) |
| 4 MB | `mixed_6d_storm_157w` | **v10.4 6D-AESInv Adapt S8→S1** | **9,747.06** | 9,830.25 | **157/157** | **`2.049×` vs. s1**; GFNI **11.12×** vs. SWAR |
| 16 MB | `clean_steady` (s8) | v10.2 1T / v10.3 1T | 12,467.98 / 12,621.21 | — | 0 | Baselines |
| 16 MB | `clean_steady` (s8) | v10.4 6D-AESInv GFNI 1T | 12,904.12 | 13,210.17 | 0 | `+2.24%` vs. v10.3; GFNI **10.57×** vs. SWAR |
| 16 MB | `clean_steady` (s8) | v10.4 6D-AESInv AUTO-OMP 2T | 17,978.68 | 18,581.49 | 0 | KVM 2-vCPU contention (slower than 1T) |
| 16 MB | `mixed_6d_storm_157w` | v10.4 6D-AESInv s1 1T | 82,910.18 | 85,662.71 | **157/157** | `ora=1` |
| 16 MB | `mixed_6d_storm_157w` | **v10.4 6D-AESInv Adapt S8→S1** | **48,324.17** | 49,069.70 | **157/157** | **`1.716×` vs. s1**; GFNI **7.53× / 7.90×** vs. SWAR/Scalar |

### Part C — Analytical 1 GB HBM3 / HBM3e Roofline (`is_measured_gpu = 0`, `HBM_eff = 0.80`)

| Workload | Tier | Repaired | Rollbacks | Traffic | H100 (proj.) | B200 (proj.) | vs. 6D-AESInv |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `mixed_6d_aesinv_tile_burst` | **v10.4 `6D-AESInv`** | **8/8** | **0** | `13.8012× S` | 5,529.44 µs | 2,315.45 µs | 1.000× |
| `mixed_6d_aesinv_tile_burst` | v10.4 `6D-Geom` | 5/8 | 3 | `19.8130× S` | 7,938.07 µs | 3,324.07 µs | 1.436× slower |
| `mixed_6d_aesinv_tile_burst` | v10.3 `5D-RS` | 3/8 | 5 | `23.5533× S` | 9,436.62 µs | 3,951.59 µs | 1.707× slower |
| `mixed_6d_aesinv_tile_burst` | v10.2 `4D-GF2` | 1/8 | 7 | `27.5591× S` | 11,041.53 µs | 4,623.64 µs | 1.997× slower |
| `mixed_6d_aesinv_tile_burst` | `Poly1305` (Auth-Only) | 0/8 | 8 | `125.5254× S` | 50,291.74 µs | 21,059.67 µs | 9.095× slower |
| `clean_steady` | v10.4 vs. v10.3 | — | 0 | `5.7697× S` vs. `5.5148× S` | — | — | `+4.62%` HBM |

## Artifact Checksums (SHA-256)

```text
f12d9757d0700bef751a57f0fe0ac797cef4ff82e05a63c5c044a8c9bbdcb4c5  experiments/v104/gf256-6d-aesinv-equivalence-v104.csv
55408446c644f9057cd1235ce5880db1874ddcaa34857fdff638dd1b9b78fac7  experiments/v104/gf256-6d-aesinv-roofline-v104.csv
ada7e5ef77d394848c517951a557bca5f26790d938a49a38580efe3dfeb18628  experiments/v104/gfni-6d-crossover-v104.csv
```
