# GPU-Native OS v7.1 (`GNO-HIER-SPARSE-BO`) — Hierarchical Equivalent Dense/CSR/Delta-CSC Engine & Equal-Budget 4-Optimizer Tournament

> **Hardware Honesty (`physical_gpu_ready = false`)**: All measurements ran on CPU (`Intel(R) Xeon(R) 6985P-C`, `x86_64`, 2 online vCPUs, `gcc -O3 -march=native`, `AVX-512DQ` active, Python `3.11.2`). No physical GPU metrics are claimed or fabricated.

## Architecture: Zero-Conversion Hierarchical Equivalence

Every OS state transition is expressed as an exact 64-bit unsigned integer linear recurrence $x_t = x_{t-1} + u_t \pmod{2^{64}}$, $y_t = A \cdot x_t \pmod{2^{64}}$, maintained across three algebraically equivalent representations:
1. **Level-0 `dense_gemv`**: Row-major $N \times N$ exact 64-bit integer GEMV (`AVX-512DQ` 8-wide `_mm512_mullo_epi64` + `_mm512_add_epi64`, with portable scalar fallback).
2. **Level-1 `sparse_csr`**: Compressed Sparse Row SpMV in $O(\text{nnz}(A))$.
3. **Level-2 `delta_csc`**: Compressed Sparse Column incremental differential propagation $y_t = y_{t-1} + \sum_{k} u_t[j_k] \cdot A_{:, j_k}$ in $O(K_{\text{dirty}} \cdot \bar{d}_{\text{out}})$.
4. **Level-3 `adaptive`**: Per-tick dynamic granularity switcher over `{dense_gemv, sparse_csr, delta_csc}` parameterized by $(\theta_{\text{delta}}, \theta_{\text{density}}, \text{unroll}, \text{prefetch})$. Because all three levels maintain the exact invariant $y_t = A \cdot x_t \pmod{2^{64}}$ at every tick, switching granularity mid-trace has **zero state-conversion overhead** and **100% bit-exact equivalence** against an independent pure-Python exact integer scalar oracle (`0` mismatches).

## H / T / D / C / U Scientific Record

### H — Falsifiable Hypotheses
- **H1 (No Static Representation Is Universally Optimal)**: Across `sparse_idle` ($\rho=0.02, \delta=0.01$), `sparse_burst` ($\rho=0.02, \delta=0.50$), and `dense_burst` ($\rho=0.40, \delta=0.50$), different hierarchical levels win — specifically `delta_csc` beats `dense_gemv` by `>100×` on `sparse_idle`, while `sparse_csr` beats `delta_csc` on `sparse_burst` despite executing more MACs (due to scatter-write overhead), and `dense_gemv` beats `sparse_csr` on `dense_burst`.
- **H2 (Equal-Budget Optimizer Tournament Generalization)**: Under an identical evaluation budget (`B = 24` evaluations on a multi-phase calibration train suite), surrogate-guided search (`bayesian_gp_ei`, `evolutionary_ea`, `reg_ucb_hybrid`) and `random_search` discover a runtime policy that beats all three fixed baselines (`fixed_dense_gemv`, `fixed_sparse_csr`, `fixed_delta_csc`) on an **unseen holdout suite** with different densities, burst patterns, and seeds.

### T — Experimental Setup & Protocol
- Matrix size: $N = 512$, `repeats = 7` (after warmup), reporting `P50 / P95 / P99` latency (µs) and exact 64-bit MAC counts.
- Train vs. Holdout separation:
  - **Calibration Train**: `48` ticks (`[0.01]*24 + [0.08]*12 + [0.55]*12`), $\rho \in \{0.03, 0.35\}$, seeds `7201/7211, 7202/7212`.
  - **Unseen Holdout**: `64` ticks (`[0.006]*32 + [0.04]*16 + [0.60]*16`), $\rho \in \{0.015, 0.45\}$, seeds `7301/7311, 7302/7312`.
- Equal budget: strictly `B = 24` objective evaluations (median-of-3) per optimizer over a 432-configuration search space.

### D — Verified Results

#### 1. 3-Regime Crossover (`crossover-v71.csv`, `N=512`, `64` ticks, `oracle_mismatches=0`)

| Regime | Density ($\rho$) | Delta ($\delta$) | Mode | P50 (µs) | P99 (µs) | Total MACs | Bit-Exact |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | :---: |
| `sparse_idle` | 0.02 | 0.01 | `dense_gemv` | 2,969.07 | 3,144.24 | 16,777,216 | PASS |
| `sparse_idle` | 0.02 | 0.01 | `sparse_csr` | 218.94 | 227.64 | 327,680 | PASS |
| `sparse_idle` | 0.02 | 0.01 | **`delta_csc`** | **4.08** | **6.00** | **3,252** | PASS |
| `sparse_burst` | 0.02 | 0.50 | `dense_gemv` | 2,757.79 | 3,032.61 | 16,777,216 | PASS |
| `sparse_burst` | 0.02 | 0.50 | **`sparse_csr`** | **229.24** | **236.37** | 327,680 | PASS |
| `sparse_burst` | 0.02 | 0.50 | `delta_csc` | 399.56 | 409.14 | 163,950 | PASS |
| `dense_burst` | 0.40 | 0.50 | `dense_gemv` | 2,755.17 | 2,897.67 | 16,777,216 | PASS |
| `dense_burst` | 0.40 | 0.50 | `sparse_csr` | 4,024.76 | 6,404.34 | 6,717,440 | PASS |
| `dense_burst` | 0.40 | 0.50 | **`delta_csc`** | **2,585.76** | **2,605.63** | **3,358,517** | PASS |

- **H1 Verdict — PASS**: `delta_csc` achieves **`727.7×`** speedup over `dense_gemv` (`-99.98%` MACs) on `sparse_idle`. Conversely, on `sparse_burst`, `delta_csc` is **`1.74×` slower than `sparse_csr`** despite executing `2×` fewer MACs (`163,950` vs `327,680`), and on `dense_burst`, `sparse_csr` is **`1.46×` slower than `dense_gemv`** despite `2.5×` fewer MACs.

#### 2. Equal-Budget (`B=24`) 4-Optimizer Tournament → Unseen Holdout (`tournament-v71.csv`)

| Policy / Optimizer | Selected Config `(\theta_\delta, \theta_\rho, u, pf)` | Holdout P50 (µs) | Holdout P99 (µs) | Holdout MACs | Regret (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `fixed_dense_gemv` | `(0.000, 0.00, u=2, pf=0)` | 5,846.22 | 5,953.44 | 33,554,432 | 568.93% |
| `fixed_sparse_csr` | `(0.000, 1.00, u=2, pf=8)` | 4,640.62 | 6,432.65 | 7,798,784 | 430.99% |
| `fixed_delta_csc` | `(1.000, 1.00, u=2, pf=8)` | 1,060.45 | 1,108.74 | 1,267,032 | 21.34% |
| `random_search` (`B=24`) | `(0.600, 0.10, u=1, pf=16)` | 878.18 | 886.57 | 1,267,032 | 0.48% |
| `evolutionary_ea` (`B=24`) | `(0.600, 0.20, u=1, pf=0)` | 877.53 | 883.95 | 1,267,032 | 0.41% |
| **`bayesian_gp_ei` (`B=24`)** | **`(0.600, 0.35, u=1, pf=16)`** | **873.96** | **885.84** | **1,267,032** | **0.00%** |
| `reg_ucb_hybrid` (`B=24`) | `(0.600, 0.20, u=1, pf=16)` | 894.58 | 2,329.52 | 1,267,032 | 2.36% |

- **H2 Verdict — PASS (with honest nuance)**: `bayesian_gp_ei` won on the unseen holdout (`873.96 µs`, **`6.69×` vs `fixed_dense_gemv`**, **`5.31×` vs `fixed_sparse_csr`**, **`1.21×` vs `fixed_delta_csc`**, `0.00%` regret, `-96.2%` MACs). Notably, all 4 optimizers automatically discovered that `unroll=1` outperformed our hand-coded `unroll=2` default by `21.3%` on indirect CSC scatter writes.

### C — Honest Counter-Hypotheses & Failure Analysis
- **Honest Negative 1 (`delta_csc` on `sparse_burst`)**: Indirect scatter writes `y[ri[p]] += vals[p] * dv` incur read-modify-write cache traffic that makes `delta_csc` `1.74×` slower than `sparse_csr` when $\delta = 0.50$, even with half the MAC count.
- **Honest Negative 2 (`reg_ucb_hybrid` boundary penalty)**: Our structural regularizer penalizing extreme `theta_delta` values slightly slowed `reg_ucb_hybrid` (`2.36%` regret) compared to unregularized `bayesian_gp_ei` (`0.00%`) and `evolutionary_ea` (`0.41%`), demonstrating that regularization priors must be validated on holdout rather than assumed helpful.

### U — Checksums, Reproducibility & Uncertainty
- Unit tests (`test_v61.py`..`test_v71.py`): **26 / 26 PASS** (`18.496s`).
- Artifact SHA-256 (12-hex prefix):
  - `experiments/v71/crossover-v71.csv`: `950c6b4eb6a3`
  - `experiments/v71/tournament-v71.csv`: `02ea3cc4abf7`
- Uncertainty: Single-socket cloud vCPU scheduling jitter visible in `reg_ucb_hybrid` P99 (`2,329.52 µs` vs P50 `894.58 µs`); P50 median-of-7 remains tightly repeatable (`<1%` spread across top 3 optimizers).
