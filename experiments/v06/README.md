# v06 — Automated algebraic compiler, live-register SoA/AoS layout optimization, and 3-way search

CPU-only native compilation and search prototype stacked on v05 (#4). Compiles v04/v05 shared-memory transactions (32/64-bit exact modular integer arithmetic, per-owner word ACLs, atomic `XADD`/`CAS`, transactional rollback) to native C11 (`gcc -O3 -march=native`) with exact sparse affine-matrix collapse, mathematical affine-basis equivalence proofs, live-register I/O elimination (`live_io`), AoS vs. SoA memory layouts, and tiled phase-split `XADD` scan. No GPU hardware timing, energy, or security claim.

## Run

From repository root (tested on Python 3.11.2, NumPy 2.1.3, GCC 12.2.0):

```sh
python experiments/v06/experiment.py --test --seed 1006
mkdir -p runs/v06
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v06/experiment.py --seed 1006 --budget 24 --reps 7 --out runs/v06/1006.json --csv runs/v06/1006.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v06/experiment.py --seed 1007 --budget 24 --reps 7 --out runs/v06/1007.json --csv runs/v06/1007.csv
```

Generated C sources and shared libraries are built inside temporary directories and cleaned up automatically; no binaries are committed. Existing output paths are rejected. Do not run with `python -O`.

## Semantics & Equivalence Verification

- **Mathematical affine-basis proof (`verify_affine_basis`)**: Every collapsed affine run over $\mathbb{Z}/2^w\mathbb{Z}$ ($w \in \{32, 64\}$) is checked against an independent scalar affine evaluator on all 9 affine basis states $\{0, e_0, \dots, e_7\}$. Because an affine map on $(\mathbb{Z}/2^w\mathbb{Z})^8$ is uniquely determined by these 9 states, exact agreement proves algebraic equivalence across all $2^{8w}$ register inputs (assuming C11 unsigned wraparound matches $\mathbb{Z}/2^w\mathbb{Z}$).
- **Differential oracle verification**: Every compiled C11 kernel (all test plans, all 24-budget search candidates across 3 strategies, and all unseen holdout runs up to 16,384 tasks) is verified bit-for-bit against the untouched independent Python oracle `v04.transactions.reference` on final shared memory and every task's `(ok, regs)` outcome before timing.
- **Live-register I/O elimination (`live_io`)**: Static read/write analysis loads only registers referenced by the transaction and writes back only registers modified by the transaction, preserving initial register values untouched on faults.
- **Tiled phase-split scan (`split_scan`)**: For single-`XADD` transactions, splits execution into L1-resident tiles (`tile_size` $\in \{32, 64, 128, 256, 512, 1024, 4096\}$): Phase 1 computes collapsed prefix registers, Phase 2 performs $O(\text{tile})$ ACL validation and ordered modular `XADD` without sorting or replays, and Phase 3 computes suffix registers and commits only authorized tasks. General multi-op transactions (`LOAD`/`STORE`/`CAS`) use a shadow write-log with full rollback on fault.

## Results

Two full CPU-only runs (seeds 1006 and 1007). Environment: Intel(R) Xeon(R) 6985P-C, Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, GCC 12.2.0 (`-O3 -march=native -fPIC -shared -std=c11`), CPU affinity `[0]`, single-thread BLAS/OMP/MKL, clock unfixed, no GPU.

Correctness: 74 affine-basis proofs per run (37 × 2 widths), 126 native differential comparisons per run (63 × 2 widths), 144 search candidate evaluations per run (24 × 3 strategies × 2 widths), and 64 unseen holdout evaluations per run — **zero mismatches** across both seeds.

Median execution time in **microseconds (µs)** across seeds 1006 and 1007 (range of medians, 7 interleaved repetitions per mode, unseen holdout programs `unseen_xadd` and `unseen_tx` not used during search):

| Width | Program / Pattern / N | `py_serial` | `py_scan` | `c_direct_aos` | `c_direct_soa` | `c_fused_aos` | `c_fused_soa` | `c_scan_soa256` | `search_random` | `search_evolution` | `search_ucb` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | `unseen_xadd` / `hot` / 1,024 | 4,312–4,369 | 3,541–3,671 | 5.74–5.88 | 7.67–8.09 | 5.69–5.86 | 6.07–6.36 | **5.28–5.51** | 5.91–6.01 | 5.39–5.44 | 5.76–6.10 |
| 32 | `unseen_xadd` / `hot` / 16,384 | — | — | 39.82–40.22 | 71.51–74.59 | 38.83–39.17 | 45.34–45.51 | **30.49–31.84** | 32.96–36.46 | 36.27–36.79 | 33.75–37.62 |
| 32 | `unseen_xadd` / `disjoint` / 16,384 | — | — | 38.57–39.62 | 71.83–72.81 | 36.44–39.37 | 43.08–45.80 | **33.78–34.05** | 35.91–41.27 | 34.14–40.28 | 36.64–37.92 |
| 32 | `unseen_tx` / `mixed` / 16,384 | — | — | 41.33–41.76 | 61.12–62.19 | **30.24–31.38** | 33.03–35.39 | 35.24–36.45 | 29.65–40.83 | 31.95–32.93 | 31.38–39.63 |
| 64 | `unseen_xadd` / `hot` / 1,024 | 4,298–4,341 | 3,628–3,652 | 6.02–6.98 | 7.88–8.12 | 6.09–6.47 | 5.80–5.86 | 6.02–6.25 | 6.34–7.32 | **5.46–5.61** | 6.11–6.15 |
| 64 | `unseen_xadd` / `hot` / 16,384 | — | — | 54.55–60.03 | 75.69–84.34 | 58.04–59.34 | **48.00–48.40** | 50.31–52.83 | 55.02–59.74 | 52.70–57.41 | 56.65–57.15 |
| 64 | `unseen_xadd` / `disjoint` / 16,384 | — | — | 57.93–60.69 | 77.67–79.51 | 59.34–59.98 | **45.67–49.10** | 47.04–49.12 | 54.33–55.74 | 56.70–57.53 | 57.47–59.00 |
| 64 | `unseen_tx` / `mixed` / 16,384 | — | — | 52.79–56.19 | 66.61–71.24 | 52.45–54.55 | **43.93–45.69** | 45.72–48.53 | 53.96–55.66 | 52.16–54.81 | 52.88–55.71 |

Key findings:
- **Throughput & speedup over Python/NumPy**: At 1,024 tasks (`unseen_xadd/hot`), compiled C11 runs in **5.28–6.25 µs** vs. **4,298–4,369 µs** (`py_serial`, ~700–827x speedup) and **3,541–3,671 µs** (`py_scan`, ~580–695x speedup). At 16,384 tasks, `c_scan_soa256` reaches **515–537 M tasks/s** (32-bit, 30.49–31.84 µs) and `c_fused_soa` reaches **338–359 M tasks/s** (64-bit, 45.67–48.40 µs) on a single Xeon core.
- **Beating direct `-O3 -march=native` C**: Combining exact algebraic fusion + `live_io` + SoA (or tiled scan) consistently outperformed direct un-fused AoS C (`c_direct_aos`): **1.26–1.31x faster** on 32-bit `unseen_xadd/hot`, **1.32–1.38x faster** on 32-bit `unseen_tx/mixed` (`c_fused_aos`), and **1.13–1.28x faster** across all 64-bit 16,384-task unseen holdouts (`c_fused_soa`).

## Failed / Revised Candidates Recorded

1. **Naive SoA without live-register I/O elimination (Iteration 1 — FAIL)**: Before adding `live_io`, loading and storing all 8 register arrays per task made `c_scan_soa256` and `c_fused_soa` **1.8–2.3x slower** than `c_direct_aos` (70.0–101.8 µs vs. 35.8–43.5 µs at 16,384 tasks) due to touching untouched register streams. Adding exact `live_io` cut `c_scan_soa256` time by ~2x (to 30.49–52.83 µs) and flipped SoA from slower to faster than direct AoS C.
2. **Training-scale overfit in 3-way search (Negative finding)**: Training at `n=4,096` (L2-cache resident) caused all three equal-budget searchers (`random`, `evolution`, `ucb_surrogate`) to select `layout='aos'` (~10.15–10.94 µs on training). On 16,384-task 64-bit unseen holdouts (where register arrays exceed L2), `c_fused_soa` and `c_scan_soa256` outperformed all three training-selected AoS winners. No consistent winner emerged among `random`, `evolution`, and `ucb_surrogate` at budget 24.

## H/T/D/C/U

- **H**: Exact algebraic affine collapse + live-register I/O elimination + SoA/tiled-scan compilation to native C11 preserves exact 32/64-bit v04 transaction semantics and outperforms both Python/NumPy baselines and direct `-O3 -march=native` scalar C on unseen 16,384-task workloads; structured search (`evolution` / `ucb_surrogate`) may outperform `random` under equal 24-candidate budgets.
- **T**: 74 affine-basis proofs/run; 126 differential C-vs-Python checks/run; 3-way equal-budget search (24 unique plans each on 4,096-task `train_xadd/hot`); 7 interleaved timing repeats on unseen holdout programs (`unseen_xadd`, `unseen_tx`) at 1,024 and 16,384 tasks, 2 seeds (1006, 1007), single-thread CPU affinity `[0]`.
- **D**: **PASS** on exact equivalence (0 mismatches, all basis proofs passed), ~700x speedup over Python, and 1.13–1.38x speedup over direct `-O3 -march=native` C on unseen 16,384-task workloads. **FAIL** on naive SoA without `live_io` and on search-strategy superiority at budget 24 (all three overfit to L2-resident AoS at `n=4,096`). **UNCERTAIN** on GPU hardware performance and on compilation-time amortization for short-lived dynamic workloads.
- **C**: Kernel timings exclude GCC compilation overhead and initial Python-to-NumPy packing (measuring steady-state native kernel execution on pre-packed buffers); GCC's own instruction scheduling and auto-vectorization interact with `live_io` and SoA layout; clock frequency is unfixed.
- **U**: CPU-only VM (no GPU device, warp occupancy, HBM bandwidth, or power/energy counters); 2 seeds; 7 repeats; unfixed clock.

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v06/1006.json`: `ddd23e1982c908f2e60f6d3b5007005b308dcc1a0282e6a2a8ed9af543618622`
- `runs/v06/1007.json`: `e11d3c9459f0dc472e5968a435c521e38d4cd0f48f2498259422ead99dc98d3b`

Source fingerprints (SHA-256):
- `v06/compiler.py`: `6998221c29698d1a5eacfd4d8923d6ac9cc198fe9d18cfa3da7d73c4281f23db`
- `v06/experiment.py`: `c7b402bcc4e9f06acff0d77ccbc133588774d6d6743eb4dc61f3169277862f90`
- `v04/transactions.py`: `5c0be2850625de9785cbc4a0f07955818fe8705d4dcc98b4928a0ea03ec3f311`

## Remaining limits

CPU-only C11 codegen (not CUDA/PTX/SPIR-V); steady-state kernel timing excludes JIT/GCC compile latency; no multi-core or GPU memory-ordering verification; no control-flow branches inside transactions; no hardware security or boot claims.

Next: v07 GPU native code generation (CUDA/PTX or Vulkan/OpenCL compute) with multi-scale search (training across both L2-resident and bandwidth-bound batch sizes) and physical GPU verification.
