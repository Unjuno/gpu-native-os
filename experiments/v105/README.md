# GPU-Native OS v10.5 (`GNO-V105-AOSOA-7D-LAZY-NONGEOM-GF256-RS-122BIT`)

## 1. H / T / D / C / U Summary

- **Hypothesis (H)**:
  1. Adding a 7th-axis $\text{GF}(2^8)/0\text{x}11\text{B}$ weighted diagonal parity `wdiag_p[(r + p) % K_live] = XOR GF256_MUL(w_nongeom(r), X[r, p])` that **reuses the exact same row-weight product `wv = GF256_MUL(w_nongeom(r), v)`** already computed for `wcol_p` (zero extra `GFNI` multiplies) and expanding Step 7 to `V <= 64`, `MAX_NULLITY = 24` breaks `v10.4`'s `6x6` (`36w`, rank `34/36`) algebraic ceiling—repairing `6x6` (`36w`, nullity `9`), `7x7` (`49w`, nullity `16`), and `7x8` (`56w`, nullity `20`) with `0/255` row-shift failures while strictly rejecting `8x8` (`64w`, rank `24/25`).
  2. Switching the hot single-pass scrub to **Hierarchical Execution Granularity (Lazy-7D On-Demand Escalation)**—maintaining `wrow_p` and `wdiag_p` incrementally during $O(\text{dirty} \cdot N)$ epoch updates while scanning only the 5D fast-path (`row, col, diag, anti, wcol` + 122-bit Dual-$\mathbb{F}_{2^{61}-1}^2$ tags) on routine scrubs, and invoking a lightweight `wrow+wdiag` pass (zero M61 IFMA) only when 5D fails—eliminates `v10.4`'s `+13–21%` clean-steady latency penalty.
- **Target (T)**:
  - `experiments/v105/gno_v105_kernels.h`: 7D `wdiag` scalar + AVX-512 Register-Carry (`_mm512_alignr_epi64`) + `aosoa_pass_wrow_wdiag_only_{scalar,avx512}` + `V105Result`.
  - `experiments/v105/gno_v105_7d_lazy_rs.c`: Tiers `0..6` (`v10.2 4D`, `v10.3 5D`, `v10.4 6D Eager`, `v10.5 7D Eager`, `v10.5 7D Lazy-Escalation`, `v10.5 7D Lazy-Adaptive AUTO-OMP-v2`, `v10.5 Scalar Ref`) and Fault Modes `0..25` (including `6x6` Mode 21, `7x7` Mode 22, `7x8` Mode 23, `8x8` Mode 24 strict reject, and `332w` `mixed_7d_storm` Mode 25).
  - `experiments/v105/gno_v105_cuda_7d_lazy_rs.cu`: CUDA SM80+ reference kernels (`gno_v105_scrub_5d_fast_kernel` + `gno_v105_escalate_wrow_wdiag_kernel`).
- **Delivery (D)**:
  - `experiments/v105/gf256_7d_lazy_experiment.py` (Part A 140-row equivalence matrix + Part B 4 MB / 16 MB CPU-sandbox benchmark)
  - `experiments/v105/gf256_7d_lazy_roofline_v105.py` (Part C analytical 1 GB GPU HBM roofline)
  - `tests/test_v105.py` (6 unit + exhaustive 255-shift algebraic + cross-ISA tests)
- **Correctness & Verification (C)**:
  - **4-Target C Build Matrix (`-Wall -Wextra -Werror`)**: Native AVX-512 IFMA+GFNI+OpenMP, `-mno-gfni`, Portable `-mno-avx512ifma -mno-gfni`, and ASan+UBSan (`294/294` runs across `64x128` & `19x23`, Modes `0..25`, Tiers `0..6`, `0` errors).
  - **CUDA SM80+ Syntax/Typecheck**: `g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` (host + `-D__CUDACC__`) clean.
  - **Unit & Regression Tests**: `6/6` `tests/test_v105.py` PASS; `30/30` combined `tests/test_v100.py`..`test_v105.py` PASS.
  - **Equivalence**: `140/140` rows in `gf256-7d-lazy-equivalence-v105.csv`, `0` silent corruptions vs Pure-Python exact scalar oracle (`0xc8fdfa021997ae96`).
- **Uncertainties & Limitations (U)**:
  - **Hardware Disclosure**: Executed on a CPU-only sandbox (`nvcc` and `nvidia-smi` absent; `physical_gpu_ready = false`, `is_measured_gpu = 0`). Part C H100/B200 timings are analytical HBM roofline projections, not physical GPU measurements.
  - **Algebraic Boundary**: `8x8` (`64w`, nullity `25`) reaches rank `24/25` (`255/255` shifts) and is strictly rejected (`0` silent corruptions). Weight schedule `w(i) = GF256_INV[((7*i)%255)+1]` has `255`-element periodicity.
  - **Eager vs Lazy HBM Trade-off**: On clean-steady `S1`, Lazy-7D (`T4`) is `1.116x` faster at 4 MB and `1.698x` faster at 16 MB than Eager-7D (`T3`). However, on the analytical 1 GB HBM storm with `8` escalations across `22` scrubs, each on-demand escalation re-reads `1 GB` state (`30,766.31 MB` vs Eager-7D's `22,578.25 MB`), making Eager-7D preferable when burst rate exceeds ~1 escalation per 3 scrubs.

## 2. Key Results

### Part A: Dense-Burst Algebraic Threshold (140 rows, `0` silent corruptions)
| Burst Mode | Words | `v10.4` 6D (`T2`) | `v10.5` 7D Eager (`T3`) | `v10.5` 7D Lazy (`T4`) |
| --- | ---: | --- | --- | --- |
| `5x5_dense_25w_intratile` (Mode 18) | 25 | `25/25` PASS | `25/25` PASS | `25/25` PASS (`esc=0`) |
| `5x6_dense_30w_null6` (Mode 19) | 30 | `30/30` PASS | `30/30` PASS | `30/30` PASS (`esc=1`) |
| `6x6_dense_36w_null9` (Mode 21) | 36 | `0/36` REJECT | `36/36` PASS | `36/36` PASS (`esc=1`) |
| `7x7_dense_49w_null16` (Mode 22) | 49 | `0/49` REJECT | `49/49` PASS | `49/49` PASS (`esc=1`) |
| `7x8_dense_56w_null20` (Mode 23) | 56 | `0/56` REJECT | `56/56` PASS | `56/56` PASS (`esc=1`) |
| `8x8_dense_64w_reject` (Mode 24) | 64 | `0/64` REJECT | `0/64` REJECT | `0/64` REJECT (`esc=8`) |

### Part B: CPU-Sandbox 4 MB & 16 MB Throughput (`is_measured_gpu = 0`)
| State | Workload | `v10.3` 5D (`T1`) | `v10.4` 6D (`T2`) | `v10.5` 7D Eager (`T3`) | `v10.5` 7D Lazy (`T4`) | `v10.5` Adaptive (`T5`) |
| --- | --- | --- | --- | --- | --- | --- |
| 4 MB | `clean_steady_s1` | `12,231.48 us` | `13,623.71 us` | `14,154.01 us` | `12,683.44 us` | — |
| 4 MB | `mixed_7d_storm_s1` (`332w`) | FAIL (`0/332`) | FAIL (`25/332`) | `14,872.29 us` (`332/332`) | `14,988.05 us` (`332/332`) | `8,522.74 us` (`332/332`) |
| 16 MB | `clean_steady_s1` | `51,427.71 us` | `76,011.80 us` | `121,797.17 us` | `71,709.05 us` | — |
| 16 MB | `mixed_7d_storm_s1` (`332w`) | FAIL (`0/332`) | FAIL (`25/332`) | `101,918.31 us` (`332/332`) | `68,170.20 us` (`332/332`) | `54,106.63 us` (`332/332`) |

### Artifact SHA-256 Checksums
- `gf256-7d-lazy-equivalence-v105.csv`: `07ba6a16ceb8a93b7909afccfb6386b3ed8f1f2bcb20c9a2755aa877c6ae0721`
- `regcarry-7d-lazy-crossover-v105.csv`: `49edc5c1a6651c44174da7db93ad40f74f42ed952ed5d75efeaa4b5cd0cb5da4`
- `gf256-7d-lazy-roofline-v105.csv`: `0e421ebba0ec998f98576f23c752560f809c7e4ce2d1124c7dbc15ad9faf71bc`
