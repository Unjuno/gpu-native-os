# Experiment v2.6: Epoch-Tiled AoSoA (`[N/128][8][128]`) vs Flat SoA Priority-Bitmask OS (`gno_jit_v13_aosoa` vs `gno_jit_v12_bitmask`)

## H — Hypotheses
Testing whether replacing flat `8 × N` SoA register planes with **Epoch-Tiled AoSoA (`[num_epochs][8][128]`, 8 KB/tile at 64-bit)** improves 64-bit 64K throughput on top of v2.5's register-resident 2×64-bit priority-bitmask dispatch (`gno_jit_v12_bitmask`):

1. **H1 (Correctness & CUDA AoSoA Parity)**:
   `gno_jit_v13_aosoa` preserves 100% bit-exact 32/64-bit parity with the scalar Python oracle (`v24_os_reference`), 0 priority inversions, 0 heap leaks, 0 call_ops, and exact mid-epoch WAL crash recovery, while emitting a valid SM70+ warp-coalesced AoSoA kernel (`emit_v26_aosoa_cuda`).
2. **H2 (Epoch-Tiled AoSoA Performance vs Flat SoA `gno_jit_v12_bitmask`)**:
   Shrinking per-epoch register working sets from 16 separate 512 KB planes to 2 contiguous 4 KB pages (`8 KB` in + `8 KB` out) will outperform flat SoA `gno_jit_v12_bitmask` at `n = 65,536` (64-bit).

## T — Tests & Verification
- **Independent Scalar Python Oracle**: `v24_os_reference`.
- **Parity & Crash-Recovery Suite (`check_suite`)**:
  - 32-bit and 64-bit exact parity across 4 engines (`prio_pubsub_interp`, `gno_jit_v11_naive`, `gno_jit_v12_bitmask`, `gno_jit_v13_aosoa`) for `n = 64` and `n = 384` (`crash_after_wave in {0, 1, 2}`).
  - Result: **16/16** arch comparisons + **8/8** crash-recovery checks PASS per bit-width; `prio_inversions = 0`, `leaked_blocks = 0`, `call_ops = 0`, `host_syncs = 1`.
- **Full CI Regression**: `python3 -m unittest discover -s tests -v` — **20/20 test suites (`test_v05`–`test_v26`) PASS in 61.631s**.
- **Compiler Vectorization & CUDA Emitter**: GCC `-fopt-info-vec-optimized` reported **60 vectorized loops** (32-bit and 64-bit); SM70+ AoSoA warp-coalesced kernel (`emit_v26_aosoa_cuda`) emitted and structurally verified.

## D — Data (Single-Core, 2 Seeds × 15 Interleaved Repeats, 65,536 Root / 98,304 Total Tasks)
Environment: `Intel(R) Xeon(R) 6985P-C` (AVX-512), `Linux-6.12.105+-x86_64-with-glibc2.36`, Python `3.11.2`, NumPy `2.1.3`, `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -fPIC -shared -std=c11`), `taskset -c 0`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, `physical_gpu_ready = false`. Raw per-repeat timings are archived in [`measurements-65536.csv`](measurements-65536.csv).

| Seed / Bits | Architecture | P50 (µs) | P95 (µs) | P99 (µs) | P99 vs naive | Throughput | vs interp / vs naive / vs bm | `wal_words` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **2810 / 32-bit** | `prio_pubsub_interp` | 5229.77 | 5734.39 | 6605.58 | +499.1% | 18.80 M/s | 1.00× / 0.12× / 0.11× | 950,528 |
| | `gno_jit_v11_naive` | 636.19 | 808.64 | 1102.67 | 0.0% | 154.52 M/s | 8.22× / 1.00× / 0.90× | 46,336 |
| | `gno_jit_v12_bitmask` | **573.50** | **732.67** | **1004.62** | **-8.9%** | **171.41 M/s** | **9.12× / 1.11× / 1.00×** | **17,664** |
| | `gno_jit_v13_aosoa` | 733.51 | 979.55 | 1404.72 | +27.4% | 134.02 M/s | 7.13× / 0.87× / 0.78× | **17,664** |
| **2811 / 32-bit** | `prio_pubsub_interp` | 5367.24 | 5649.41 | 6107.66 | +512.0% | 18.32 M/s | 1.00× / 0.12× / 0.11× | 950,528 |
| | `gno_jit_v11_naive` | 644.53 | 775.48 | 997.95 | 0.0% | 152.52 M/s | 8.33× / 1.00× / 0.92× | 46,336 |
| | `gno_jit_v12_bitmask` | **590.62** | **731.02** | **936.96** | **-6.1%** | **166.44 M/s** | **9.09× / 1.09× / 1.00×** | **17,664** |
| | `gno_jit_v13_aosoa` | 698.34 | 868.88 | 1166.94 | +16.9% | 140.77 M/s | 7.69× / 0.92× / 0.85× | **17,664** |
| **2810 / 64-bit** | `prio_pubsub_interp` | 6232.88 | 8029.28 | 10514.36 | +119.7% | 15.77 M/s | 1.00× / 0.12× / 0.12× | 950,528 |
| | `gno_jit_v11_naive` | 734.83 | 2179.03 | 4784.72 | 0.0% | 133.78 M/s | 8.48× / 1.00× / 0.98× | 46,336 |
| | `gno_jit_v12_bitmask` | **718.84** | **857.19** | **1079.09** | **-77.4%** | **136.75 M/s** | **8.67× / 1.02× / 1.00×** | **17,664** |
| | `gno_jit_v13_aosoa` | 827.87 | 1302.89 | 1974.94 | -58.7% | 118.74 M/s | 7.53× / 0.89× / 0.87× | **17,664** |
| **2811 / 64-bit** | `prio_pubsub_interp` | 6033.82 | 6638.55 | 7523.45 | +431.7% | 16.29 M/s | 1.00× / 0.12× / 0.12× | 950,528 |
| | `gno_jit_v11_naive` | 740.42 | 1089.04 | 1414.85 | 0.0% | 132.77 M/s | 8.15× / 1.00× / 0.97× | 46,336 |
| | `gno_jit_v12_bitmask` | **719.48** | **801.32** | **899.77** | **-36.4%** | **136.63 M/s** | **8.39× / 1.03× / 1.00×** | **17,664** |
| | `gno_jit_v13_aosoa` | 858.69 | 1237.62 | 1797.65 | +27.1% | 114.48 M/s | 7.03× / 0.86× / 0.84× | **17,664** |

## C — Conclusions
- **H1 PASS**: `gno_jit_v13_aosoa` passes 16/16 arch comparisons, 8/8 crash-recovery checks per bit-width, and **20/20 CI suites**.
- **H2 FALSIFIED (Honest Negative Result for AoSoA) + Universal Pareto Victory for Flat SoA `gno_jit_v12_bitmask`**:
  - **Why AoSoA Lost (`0.78–0.87×` vs flat SoA `gno_jit_v12_bitmask` at 64K)**: The preempted SIMD compute queue (`batch_long_hash`, 37.5% = 24,576 tasks) reads **only 2 live input registers (`r1, r2`)**. In **flat SoA (`8 × N`)**, the `pq` drain loop streams ONLY those 2 live planes sequentially across all 24,576 tasks (dead-register plane skipping: 75% of `regs_in` is never even touched by the `pq` loop!). In **Epoch-Tiled AoSoA (`[N/128][8][128]`)**, interleaving all 8 registers every 128 elements forces the `pq` drain loop to leap `+4 KB` (32-bit) / `+8 KB` (64-bit) over 6 unused register sub-tiles every 128 tasks, breaking sequential prefetching.
  - **Flat SoA `gno_jit_v12_bitmask` Sets New All-Time Records Across BOTH 32-bit & 64-bit**: Strictly dominates `gno_jit_v11_naive` on **12/12 (100%)** of seed × bits × scale runs — reaching **171.41 M tasks/s** (`573.50 µs`, **9.12× vs interp, 1.11× vs naive**) at 32-bit 64K and **136.75 M tasks/s** (`718.84 µs`, **8.67× vs interp, 1.02–1.03× vs naive, -36.4% to -77.4% P99**) at 64-bit 64K!

## U — Uncertainties & Boundaries
- `physical_gpu_ready = false`: All timings are single-core CPU emulation on `Intel Xeon 6985P-C`. Physical GPU metrics (PCIe/NVLink latency, SM occupancy, HBM/NVMe bandwidth, power/energy) remain **UNCERTAIN** until measured on SM70+ hardware.

## Artifact SHA-256 Fingerprints
- `experiments/v26/runtime.py`: `a05662dcfde12dd6252f082d7a7de9c9461c98af9c91ffdc25fb23666e7590c0`
- `experiments/v26/experiment.py`: `e1d763db8a520840651d2b2057b10a7a79175f3e85bf8e6d338fdaadadc4ceb0`
- `experiments/v26/measurements-65536.csv`: `72cf235a7ad4dbb3222b19f4fc49e60dec48754d40585a4a896f67dc532c73f1`
- `tests/test_v26.py`: `2b46a1bc1709e65daaf65641c6d674f8675d9effda5208ebf4d75d8052ba0c2f`
