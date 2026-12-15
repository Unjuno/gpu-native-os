# Experiment v10.4 (`GNO-V104-AOSOA-6D-NONGEOM-BIPARTITE-RS-122BIT`)

**Zero-Metadata Non-Geometric 6D Bipartite $\text{GF}(2^8)/0\text{x}11\text{B}$ Reed-Solomon Parity (Shattering the Intra-Tile Vandermonde Syzygy) + Register-Resident Intel GFNI 6th-Axis Row-RS (`rrow_p[N]`) + Zero-STLF Sliding-Window 8×8 Tile Accumulator + `AUTO-OMP-v2` + 122-Bit Dual-$\mathbb{F}_{2^{61}-1}^2$ Atomic Commit-or-Rollback Gate**

---

## H — Hypothesis

In 5D RS (`v10.3`, PR #190), column-only weighted RS parity (`rcol_p[K_live]`) exhibits an algebraic row-column asymmetry (`5×4` dense has $\text{rank}_{5\text{D}} = 19 < 20$). Adding a 6th-axis geometric RS row parity (`rrow_p[N]`, $w_{\text{col}}(c) = g^{c \bmod 255}$) makes `5×4` (`20/20`) and `6×4` (`24/24`) solvable, **but** retains a deeper algebraic bottleneck: because both the intra-tile row weights $(g^{31})^r$ and the column weights $g^c$ form pure geometric progressions in $\text{GF}(2^8)$, they induce a Vandermonde syzygy with the 4D XOR equations, trapping geometric 6D RS at:
- `5×5 minus 1 corner` ($V=24$): $\text{rank}_{\text{geom}} = 23/24$ (FAIL)
- `5×5` full dense ($V=25$): $\text{rank}_{\text{geom}} = 24/25$ (FAIL)
- `6×5` & `5×6` full dense ($V=30$): $\text{rank}_{\text{geom}} = 28/30$ (FAIL)

We hypothesize that replacing the geometric weight progressions with a **Zero-Metadata Non-Geometric Bipartite $\text{GF}(2^8)/0\text{x}11\text{B}$ Schedule** inside the same 6D register-resident GFNI / AVX-512 single-pass engine:
1. **Non-Geometric Factorized Row Weights (`rcol_p[K_live]`)**:
   $$w_{\text{row}}(i) = g^{((\lfloor i/8 \rfloor \bmod 31) + E_{\text{lane}}[i \bmod 8]) \bmod 255}, \quad E_{\text{lane}} = [0, 31, 63, 94, 127, 158, 190, 221]$$
   (cyclic gaps `[31, 32, 31, 33, 31, 32, 31, 34]`, sum `255`), preserving **248/248 distinct nonzero weights per 31-block period** and preserving exact 8-row AoSoA factorization $g^{rb \bmod 31} \cdot \text{NONGEOM\_LANE\_W}[r]$ at **zero extra SIMD instructions**.
2. **Non-Geometric Integer-Linear Column Weights (`rrow_p[N]`)**:
   $$w_{\text{col}}(c) = (c \bmod 255) + 1 \in \text{GF}(2^8) \setminus \{0\}$$
   (full 255-period bijection, non-geometric in $\text{GF}(2^8)$), accumulated in a single register-resident ZMM register (`v_rrow`) via precomputed `GF256_COL_CTX_NONGEOM[255]` with a branchless `p_mod255` counter — **zero extra DRAM state reads, zero STLF stalls, and zero extra metadata vs. geometric 6D RS** (`+N \cdot 8\text{ B}` over v10.3: `+512 B` at 64 KB → `6,144 B` / `9.375%`; `+1 MB` at 1 GB → `0.3937%` total).
3. **Step 5b 6D Unified Byte-Parallel $\text{GF}(2^8)$ Gauss-Jordan Solver ($V \le 32, E \le 384$)**:
   gated by strict full column rank ($\text{rank}_{\text{GF}(2^8)}(H) = V$), zero residual across all 6 parity axes, and the 122-bit Dual-$\mathbb{F}_{2^{61}-1}^2$ Atomic Commit-or-Rollback Gate.

will:
- **Shatter the geometric Vandermonde syzygy** across all 3,315 tested alignments (`r0 ∈ {0..7, 243..247}` × `c0 ∈ {0..254}`, **0 drops**), lifting:
  - `5×5 minus 1 corner` (`V=24`): `23/24` (geom FAIL) → **`24/24` REPAIRED**,
  - `5×5` full dense (`V=25`): `24/25` (geom FAIL) → **`25/25` REPAIRED**,
  - `6×5` & `5×6` full dense (`V=30`): `28/30` (geom FAIL) → **`30/30` REPAIRED**;
- **Strictly reject** the exact $V=32$ rank-deficient 6D boundary kernel (`6×6 minus 4 corners`, $V = 32 \le 32, \text{rank}_{6\text{D}} = 31 < 32$) and all adversarial replay/forgery modes with **0 silent corruption**;
- Repair **182/182** words (`8/8` bursts) on a **182-Word Mixed 6D Non-Geometric RS Storm** (`2×4×4 + 2×5×4 + 2×5×5 + 2×6×5`) where `v10.2` repairs `0/182`, `v10.3` repairs `16/182`, and `v10.4-geom` fails at `36/182`; and
- Match geometric 6D RS clean-scrub latency within measurement noise (zero overhead for breaking the syzygy) while remaining faster than `v10.2` (4D) and `v10.1` (3D) on clean scrubs.

---

## T — Test Environment, Seeds, Build & Verification

- **Host CPU**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 vCPUs, KVM, `avx512f`, `avx512ifma`, `avx512bw`, `avx512vl`, `gfni`, 2 MiB L2)
- **Compiler & Runtime**: `gcc (Debian 12.2.0-14+deb12u1) 12.2.0`, `Python 3.11.2`, `numpy 2.1.3`
- **OpenMP Controls**: `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0`
- **Algebraic Exhaustive Verification**:
  - Verified `248/248` distinct nonzero row weights per 31-block period and `255/255` distinct nonzero column weights.
  - Exhaustively verified `3,315/3,315` alignments (`r0 ∈ {0..7, 243..247}` × `c0 ∈ {0..254}`) for `5×5` (25w), `6×5` (30w), and `5×6` (30w): **0 rank drops** (`100%` full rank). By contrast, an alternative candidate `gf_inv((c%255)+1)` suffered `39/3,315` rank drops on `6×5` and was rejected before C implementation.
- **C Builds (all 0 warnings / 0 errors with `-Wall -Wextra -Werror`)**:
  - Native AVX-512 IFMA + GFNI (`-O3 -march=native -fopenmp`)
  - Non-GFNI AVX-512BW fallback (`-O3 -march=native -mno-gfni -fopenmp`)
  - Pure Scalar fallback (`-O3 -mno-avx512ifma -mno-avx512f -mno-gfni -fopenmp`)
  - ASan + UBSan (`-O2 -g -march=native -fsanitize=address,undefined`) — executed across 2 shapes (`64×128` and non-8-multiple `37×45`) × 25 modes (`0..24`) × 2 tiers = **100 runs, 0 sanitizer errors**.
- **Cross-ISA Equivalence**: Verified bit-exact equality (`output_digest`, `faults_repaired`, `uncorrectable_detected`) across Native GFNI, Non-GFNI AVX-512BW, and Pure Scalar on both `64×128` and `37×45` across Modes `0..23`.
- **CUDA Build Check (`physical_gpu_ready = false`, `is_measured_gpu = 0`)**:
  - `g++ -x c++ -fsyntax-only -Wall -Wextra -Werror experiments/v104/gno_v104_cuda_6d_nongeom_rs.cu` → **0 warnings / 0 errors**.
  - Stubbed `-D__CUDACC__` device typecheck (`-Wall -Wextra -Werror`) → **0 warnings / 0 errors**.
- **Hardware Disclosure**: No physical GPU is attached in this sandbox (`physical_gpu_ready = false`, `is_measured_gpu = 0`). Part C timings are strictly analytical HBM roofline projections; CPU-emulated timings and roofline projections are never conflated with measured GPU hardware timings.
- **Regression Suite**: `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 -m unittest -v tests/test_v100.py tests/test_v101.py tests/test_v102.py tests/test_v103.py tests/test_v104.py` → **25/25 PASS**.

---

## D — Data & Verified Results

### Part A — 64 KB (`64×128`) 24-Mode × 10-Tier Equivalence & Adversarial Matrix (`gf256-6d-nongeom-equivalence-v104.csv`, 240 data rows)
- Independent Pure-Python scalar oracle clean digest (`seed=10401`, `epochs=16`, `dirty=4`): `0x91c33584d83ba363`.
- Metadata footprint: `4,608 B` (`7.031%`, v10.2) → `5,632 B` (`8.594%`, v10.3) → `6,144 B` (`9.375%`, v10.4 geom & nongeom — **0 B extra for non-geometric schedule**).
- **Direct Geometric vs. Non-Geometric 6D Ablation (identical metadata & bandwidth)**:
  - **Mode 18 (`dense_5x4_20word_6d_burst`)**: `v103` FAIL (`0/20`) → `v104-geom` (`20/20`) & `v104-nongeom` (`20/20`, `ora=1, sil=0`).
  - **Mode 19 (`dense_6x4_24word_6d_burst`)**: `v103` FAIL (`0/24`) → `v104-geom` (`24/24`) & `v104-nongeom` (`24/24`, `ora=1, sil=0`).
  - **Mode 20 (`dense_5x5_minus1_24word_syzygy_burst`)**: `v104-geom` **FAIL** (`0/24, det=8`) → **`v104-nongeom` REPAIRED `24/24`** (`ora=1, det=0, sil=0`).
  - **Mode 21 (`dense_5x5_25word_nongeom_burst`)**: `v104-geom` **FAIL** (`0/25, det=8`) → **`v104-nongeom` REPAIRED `25/25`** (`ora=1, det=0, sil=0`).
  - **Mode 22 (`dense_6x5_30word_nongeom_burst`)**: `v104-geom` **FAIL** (`0/30, det=8`) → **`v104-nongeom` REPAIRED `30/30`** (`ora=1, det=0, sil=0`).
  - **Mode 23 (`non_solvable_6x6_minus4_32word_kernel`)**: Exact $V=32 \le 32, \text{rank}_{6\text{D}}=31 < 32$ boundary → **STRICTLY REJECTED** (`rep=0, gf256_solves=0, det=8, sil=0`).
- **Adversarial Modes**: Mode 10 (`adv_2word_parity_cancel_forgery`) is self-healed (`4/4, ora=1, sil=0`) on `s1` 6D tiers because `rrow_p` breaks row-XOR cancellation; Modes 11 & 12 (including full 6D-forged stale-row replay) are strictly detected by the 122-bit Dual-$\mathbb{F}_{2^{61}-1}^2$ epoch-rekeyed MAC (`det=8, sil=0`). **0 silent corruption across all 216 122-bit rows.**

### Part B — 4 MB & 16 MB Clean Scrub Ablation & 182-Word Mixed 6D Non-Geometric RS Storm (`nongeom-bipartite-crossover-v104.csv`, 26 data rows, 5 trials)

| Size | Scenario | Policy | Tier | Scrubs | p50 (µs) | Repaired | Det | Oracle |
| :--- | :--- | :--- | :--- | :---: | ---: | :---: | :---: | :---: |
| 4 MB | `clean_steady` | `s8` | `v101_3d_diag_1T` | 8 | 4,331.33 | 0 | 0 | 1 |
| 4 MB | `clean_steady` | `s8` | `v102_4d_non_sliding_1T` | 8 | 5,196.53 | 0 | 0 | 1 |
| 4 MB | `clean_steady` | `s8` | `v103_5d_rcol_sliding_1T` | 8 | 3,904.81 | 0 | 0 | 1 |
| 4 MB | `clean_steady` | `s8` | `v104_6d_geom_rs_simd_1T` | 8 | 4,128.48 | 0 | 0 | 1 |
| 4 MB | `clean_steady` | `s8` | **`v104_6d_nongeom_rs_simd_1T`** | 8 | **4,146.11** | 0 | 0 | **1** |
| 4 MB | `clean_steady` | `s1` | `v102_4d_non_sliding_1T` | 64 | 36,775.72 | 0 | 0 | 1 |
| 4 MB | `clean_steady` | `s1` | `v103_5d_rcol_sliding_1T` | 64 | 26,386.65 | 0 | 0 | 1 |
| 4 MB | `clean_steady` | `s1` | **`v104_6d_nongeom_rs_simd_1T`** | 64 | **27,743.36** | 0 | 0 | **1** |
| 4 MB | `mixed_6d_nongeom_rs_storm_182w` | `s1` | `v102_4d_gf2_1T` | 64 | 49,586.35 | 0 | 57 | 0 |
| 4 MB | `mixed_6d_nongeom_rs_storm_182w` | `s1` | `v103_5d_rcol_sliding_1T` | 64 | 35,172.14 | 16 | 56 | 0 |
| 4 MB | `mixed_6d_nongeom_rs_storm_182w` | `s1` | `v104_6d_geom_rs_simd_1T` | 64 | 35,844.27 | 36 | 55 | 0 |
| 4 MB | `mixed_6d_nongeom_rs_storm_182w` | `s1` | `v104_6d_nongeom_rs_simd_1T` | 64 | 27,888.53 | 182 | 0 | 1 |
| 4 MB | `mixed_6d_nongeom_rs_storm_182w` | `adaptive_S8_S1` | **`v104_6d_nongeom_rs_adaptive`** | 22 | **10,524.21** | **182** | **0** | **1** |
| 16 MB | `clean_steady` | `s8` | `v101_3d_diag_1T` | 4 | 12,073.30 | 0 | 0 | 1 |
| 16 MB | `clean_steady` | `s8` | `v102_4d_non_sliding_1T` | 4 | 13,818.39 | 0 | 0 | 1 |
| 16 MB | `clean_steady` | `s8` | `v103_5d_rcol_sliding_1T` | 4 | 10,727.28 | 0 | 0 | 1 |
| 16 MB | `clean_steady` | `s8` | `v104_6d_geom_rs_simd_1T` | 4 | 12,066.43 | 0 | 0 | 1 |
| 16 MB | `clean_steady` | `s8` | **`v104_6d_nongeom_rs_simd_1T`** | 4 | **11,913.25** | 0 | 0 | **1** |
| 16 MB | `clean_steady` | `s1` | `v102_4d_non_sliding_1T` | 32 | 82,707.90 | 0 | 0 | 1 |
| 16 MB | `clean_steady` | `s1` | `v103_5d_rcol_sliding_1T` | 32 | 63,023.29 | 0 | 0 | 1 |
| 16 MB | `clean_steady` | `s1` | **`v104_6d_nongeom_rs_simd_1T`** | 32 | **66,991.71** | 0 | 0 | **1** |
| 16 MB | `mixed_6d_nongeom_rs_storm_182w` | `s1` | `v102_4d_gf2_1T` | 32 | 87,360.31 | 0 | 25 | 0 |
| 16 MB | `mixed_6d_nongeom_rs_storm_182w` | `s1` | `v103_5d_rcol_sliding_1T` | 32 | 66,830.09 | 16 | 24 | 0 |
| 16 MB | `mixed_6d_nongeom_rs_storm_182w` | `s1` | `v104_6d_geom_rs_simd_1T` | 32 | 69,349.01 | 36 | 23 | 0 |
| 16 MB | `mixed_6d_nongeom_rs_storm_182w` | `s1` | `v104_6d_nongeom_rs_simd_1T` | 32 | 67,011.69 | 182 | 0 | 1 |
| 16 MB | `mixed_6d_nongeom_rs_storm_182w` | `adaptive_S8_S1` | **`v104_6d_nongeom_rs_adaptive`** | 18 | **39,051.72** | **182** | **0** | **1** |

- **Zero-Overhead Syzygy Elimination**: On `16 MB clean_steady s8`, `v104_6d_nongeom` (`11,913.25 µs`) matches `v104_6d_geom` (`12,066.43 µs`), remains **1.160×** faster than `v102` 4D (`13,818.39 µs`) and **1.013×** faster than `v101` 3D (`12,073.30 µs`), and adds `+11.1%` over 5D `v103` (`10,727.28 µs`).
- **182-Word Mixed 6D Non-Geometric RS Storm (`adaptive_S8_S1`)**: Repairs **182/182** (`8/8` bursts, `ora=1, det=0, sil=0`) with **2.650×** speedup over `s1` at 4 MB (`10,524.21 µs`) and **1.716×** at 16 MB (`39,051.72 µs`), whereas `v104-geom` stalls at `36/182`, `v103` stalls at `16/182`, and `v102` repairs `0/182`.

### Part C — 1 GB Analytical GPU HBM Roofline Projection (`gf256-6d-nongeom-roofline-v104.csv`, 96 data rows, `is_measured_gpu = 0`, `physical_gpu_ready = false`)

Mixed 6D Non-Geometric Burst Regime at 1 GB (`131072×1024`, 8 bursts / 64 epochs = `2×16w 4×4 + 2×20w 5×4 + 2×25w 5×5 + 2×30w 6×5`; `HBM_eff = 80%`):

| Architecture | Meta (%) | Repaired / Rollbacks | Total HBM (MB) | Traffic ($\times S$) | H100 80% (µs) | B200 80% (µs) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `poly1305_full_state_reauth` | 0.0000% | 0 / 8 | 82,688.00 | 80.7500 | 32,352.48 | 13,547.60 |
| `v99_aosoa_single_ecc_rollback` | 0.2937% | 0 / 8 | 33,584.12 | 32.7970 | 13,140.11 | 5,502.42 |
| `v100_aosoa_2d_peel_adaptive_rollback` | 0.2937% | 0 / 8 | 33,584.12 | 32.7970 | 13,140.11 | 5,502.42 |
| `v101_aosoa_3d_diag_peel_adaptive_rollback` | 0.2945% | 0 / 8 | 33,584.25 | 32.7971 | 13,140.16 | 5,502.44 |
| `v102_aosoa_4d_antidiag_gf2_rollback` | 0.2953% | 0 / 8 | 33,584.38 | 32.7972 | 13,140.21 | 5,502.46 |
| `v103_aosoa_5d_rcol_rs_adaptive_rollback` | 0.2960% | 2 / 6 | 29,488.50 | 28.7974 | 11,537.66 | 4,831.40 |
| `v104_aosoa_6d_geom_rs_adaptive_rollback` | 0.3937% | 4 / 4 | 25,408.50 | 24.8130 | 9,941.32 | 4,162.93 |
| **`v104_aosoa_6d_nongeom_rs_adaptive_S8_S1`** | **0.3937%** | **8 / 0** | **17,216.50** | **16.8130** | **6,736.12** | **2,820.75** |

- Analytical 1 GB Mixed 6D Non-Geometric Regime speedups (`is_measured_gpu = 0`): **1.4758×** vs `v104-geom` (at identical `0.3937%` metadata), **1.7128×** vs `v103`, **1.9507×** vs `v99–v102`, and **4.8028×** vs Poly1305.

---

## C — Conclusions, Counter-Hypotheses & Honest Trade-Offs

1. **Rejected Candidate Recorded (`gf_inv((c%255)+1)`)**: Prior to C implementation, we tested an AES-inverse column weight bijection `gf_inv((c%255)+1)` alongside `NONGEOM_EXPS`. Exhaustive verification across 3,315 alignments revealed `39/3,315` rank drops on `6×5` (first drop at `r0=0, c0=33, rank=29/30`). Switching to the simpler integer-linear bijection `w_col(c) = (c % 255) + 1` eliminated all 39 drops (`0/3,315` drops on `5×5`, `6×5`, and `5×6`).
2. **Clean-Scrub Overhead Trade-Off**: While breaking the geometric syzygy itself costs **0 B metadata and ~0% latency** vs. geometric 6D RS, adding the 6th parity axis (`rrow_p[N]`) adds `+6.2%` to `4 MB clean_steady s8` (`4,146 µs` vs `3,905 µs` for v10.3) and `+11.1%` at `16 MB s8` (`11,913 µs` vs `10,727 µs`), plus `+0.0977%` metadata at 1 GB (`+1 MB`). Workloads with zero `>=5×4` dense bursts remain slightly faster on v10.3 (5D).
3. **Exact Algebraic Boundary**: Even with non-geometric weights, `6×6 minus 4 corners` ($V=32, \text{rank}_{6\text{D}}=31<32$) and `6×6` full ($V=36, \text{rank}_{6\text{D}}=35<36$) remain rank-deficient in 6D and are strictly rejected by the full-rank gate (`sil=0`). Crossing `6×6` would require either a 7th parity axis (e.g., weighted diagonal RS) or a 2nd RS syndrome per axis (`rrow_p2`).
4. **No Conflation**: Bit-exact oracle equivalence, 122-bit universal-hash MAC forgery resistance ($\le 2^{-122}$), hardware ECC, and multi-node BFT are strictly distinct properties.

---

## U — Usage, Uncertainty & Reproducibility (SHA-256 Checksums)

- **Measurement Uncertainty**: Host CPU timings were collected on a shared 2-vCPU KVM container (`p50` of 5 measured trials after 1 warmup, `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0`). Run-to-run p50 jitter on 4 MB/16 MB scrubs is `~3–8%`; relative tier ordering (`v103 < v104-nongeom ≈ v104-geom < v101 < v102` on clean scrubs) is reproducible across runs.

```bash
gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC \
    experiments/v104/gno_v104_6d_nongeom_rs_omp.c -o experiments/v104/libgno_v104.so -lm
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 -m experiments.v104.gf256_6d_nongeom_experiment
python3 experiments/v104/gf256_6d_nongeom_roofline_v104.py
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 -m unittest -v tests/test_v100.py tests/test_v101.py tests/test_v102.py tests/test_v103.py tests/test_v104.py
```

| File | SHA-256 |
| :--- | :--- |
| `experiments/v104/__init__.py` | `a1eb421da6c6fcce0646252459b7bb3ce43febbbf21d45cabfffe75554deaf08` |
| `experiments/v104/gno_v104_6d_kernels.h` | `63d5df166b64c7ab0ce0b7fb9ff888af6cc702b74f9709e007ff66e2fbd11373` |
| `experiments/v104/gno_v104_6d_nongeom_rs_omp.c` | `9f58c279870afabe8a356a78ae7d55e41694ad866a90298cdbc0c31c4a3041ef` |
| `experiments/v104/gno_v104_cuda_6d_nongeom_rs.cu` | `7e4bae378b581199f963b6275d39fb815fc3798757b4bd6b9f546b0c2c73f750` |
| `experiments/v104/gf256_6d_nongeom_experiment.py` | `1d3b662bb0a43610679d8f91831f1cb4763b9c54dd50ede6dd0ee86d5154ecfd` |
| `experiments/v104/gf256_6d_nongeom_roofline_v104.py` | `19ddcdf8124d46d1cba027c7e78356e8fee35c342decf4c3369260be61018e99` |
| `experiments/v104/gf256-6d-nongeom-equivalence-v104.csv` | `ed0b3ce9e82299cf144847d7c1b316bc4c893300f4e37cc6b0b835d017ee5bb2` |
| `experiments/v104/nongeom-bipartite-crossover-v104.csv` | `70db10034d7061711714125b901f57038111120aabe3ff0e2f771fe4986675c8` |
| `experiments/v104/gf256-6d-nongeom-roofline-v104.csv` | `133b292d61a4453bad371ac576f023a14a3dee72755b732a72aaa13d38abe188` |
| `tests/test_v104.py` | `66cd6fa0e758a7c7e45917ba5fa3e6ff1d8e1ddfc83ecdb10eb6787402598dee` |
