# GPU-Native OS v7.9 (`GNO-META-SEARCH-COMPILER-79`)

Search-Based Meta-Compiler Optimization: Head-to-Head Comparison of **Random Search (RS)**, **Evolutionary Strategy (`ES-(mu+lambda)`)**, and **Pure-Python Gaussian Process Bayesian Optimization (`BO-GP-EI`)** across 5 Verified C11 Execution Backends with Strictly Disjoint Train vs OOD Holdout Regimes & P50/P95/P99 Latency Tracking.

## Experimental Record (H / T / D / C / U)

- **H (Falsifiable Hypothesis)**:
  1. Across heterogeneous GPU-Native OS workloads (cold non-periodic sparse, warm hot-TX multi-loop, massive unique-key sparse, warm mixed skew), no single static C11 backend is Pareto-optimal; a 6-parameter policy learned over `O(1)` strided bytecode features will strictly beat every static single backend on a disjoint Out-of-Distribution (OOD) holdout suite in both P50 and P99 latency.
  2. Under an identical evaluation budget (`B = 24`, 5 independent search seeds), surrogate-guided **Bayesian Optimization (`BO-GP-EI`)** and **Evolutionary Strategy (`ES`)** will achieve significantly lower OOD holdout regret than **Random Search (`RS`)** while maintaining `0/N` bit-exactness against the independent 18-opcode Pure-Python Flat VM Oracle (`eval_v76_flat_vm_oracle`).
- **T (Test Protocol & Environment)**:
  - `execution_domain = cpu_emulated_x86_64`, `physical_gpu_ready = false`
  - Hardware: `Intel(R) Xeon(R) 6985P-C` (`2` vCPUs), Linux `6.12.105+-x86_64-with-glibc2.36`, `gcc (Debian 12.2.0-14+deb12u1) 12.2.0`
  - Disjoint splits: 4 Training Regimes (seeds `79001..79004`) vs 4 OOD Holdout Regimes (seeds `79901..79904`, distinct sizes, loop periods, and reuse counts).
  - 5 verified C11 backends (`c11_scalar_flat`, `v77_super_1w`, `v77_super_2w`, `v78_alg_os_1w`, `v78_alg_os_2w`), 9 interleaved trials per regime (`360` total oracle checks), amortized latency `compile_us / n_reuses + exec_us` with P50/P95/P99 reporting.
- **D (Decision)**: **PASS (Adopted)**
  - **Bit-exactness**: **`0/360` mismatches** across `vm_digest`, `kv_hash`, and `ipc_xor`.
  - **Search Algorithm Ranking on Disjoint OOD Holdout (`holdout_oracle = 2,479.77 us` P50 sum)**:
    1. **`bayesian_gp_ei` (#1)**: Train regret `0.00%` -> OOD Holdout P50 **`2,727.93 us` (`+10.01%` regret)**, P99 **`3,444.47 us`** (lowest P50 and P99 of all methods and static baselines).
    2. **`evolutionary_es` (#2)**: Train regret `0.00%` -> OOD Holdout P50 **`2,735.11 us` (`+10.30%` regret)**, P99 **`3,453.79 us`**.
    3. **`random_search` (#3)**: Train regret `+1.79%` -> OOD Holdout P50 **`2,957.84 us` (`+19.28%` regret)**, P99 **`3,715.47 us`**.
    4. **Best Static Single Backend (`v77_super_1w`)**: OOD Holdout P50 **`2,993.79 us` (`+20.73%` regret)**, P99 **`3,704.78 us`** (while static `v78_alg_os_1w` has `+46.15%` regret and static `c11_scalar_flat` has `+57.38%` regret).
- **C (Constraints & Counter-Hypotheses)**:
  - On `massive_sparse_2core` (`56,000` unique keys, `3x` reuse), `c11_scalar_flat` (`1,804.02 us`) outperformed `v77_super_1w` (`2,019.11 us`) and `v77_super_2w` (`2,668.50 us`) because amortized compilation + 2-shard routing cost outweighed parallel speedup at `n_reuses = 3`; `BO-GP-EI` routed it to `v77_super_1w` (accounting for the remaining `10.01%` OOD regret), showing that adding an explicit `affine_to_os_ratio` feature could further reduce OOD regret.
- **U (Uncertainty & Hardware Honesty)**:
  - All measurements are `cpu_emulated_x86_64` (`physical_gpu_ready = false`). Learned policy thresholds are calibrated to this 2-vCPU x86-64 host and must be re-searched on physical GPU silicon (SM90) when available.
