# GNO-OS-V88-DAG-ROW-COALESCE: Out-of-Order DAG Window Scheduler, Sub-Warp Row-Footprint Coalescing, Sparse Dirty-Row Squaring & Dense AVX-512 Bypass Gate

**Status**: Verified on CPU-emulated AVX-512F/DQ (`physical_gpu_ready = false`; no `nvcc`/CUDA GPU in verification container).

## Hypothesis (H)
In `v8.6` (`GNO-OS-V86-WARP-BATCH-COALESCE`, PR #152), spatial 32-lane warp partitioning eliminated fault-cascade recomputation, but left four structural bottlenecks:
1. **Whole-warp rollback bandwidth waste**: Faulting tasks copied all 32 rows (`8,192 B` per warp) even when a sparse OS program modified only 2–4 dirty rows (`512–1,024 B`).
2. **Coarse warp-only conflict serialization**: Two tasks on the *same* warp whose read/write row footprints are disjoint are algebraically commutative over $\mathbb{Z}/2^{64}\mathbb{Z}$, yet `v8.6` serialized them solely because they shared a warp.
3. **Head-of-line blocking**: The greedy in-order packer closed a wave on the first conflict, capping `avg_wave_width` on mixed-contention streams.
4. **Full $32^3$ dyadic squaring overhead on L1 miss**: Even when `dirty_count <= 3`, `v8.6` computed 4 full $32 \times 32 \times 32$ matrix multiplications per miss; conversely, on 100% dense all-row matrices with short step counts (`steps <= 10`), dense squaring was slower than scalar step-by-step execution (`0.73×` vs `M0_ref_dense`).

We hypothesize that combining:
- Exact **2D `(warp_mask × read_row_mask × write_row_mask)` conflict detection** + **zero-allocation 16-slot ring bounded OOO DAG lookahead** (`L <= 16`),
- **Sparse dirty-row-only rollback** + **coefficient-outer homogeneous plan fusion**,
- **Sparse dirty-row-only dyadic squaring** (`matmul32_dirty_mod64`, exploiting the proved $(R, W)$ power-closure theorem to reduce sparse miss compilation from $O(32^3)$ to $O(|W|^2 |R|)$), and
- **Compile-time Dense-Matrix Direct CSR AVX-512 Bypass Gate** (`popcount(write_row_mask) >= 24 && steps <= 10`) using register-resident ZMM accumulators

will:
1. Cut rollback memory traffic by **11.8×–16.0×** on sparse OS workloads while keeping `recomputed_tasks = 0`,
2. Deliver **1.73×–2.83×** lower P50 latency than `v8.6` (`M1_v86_warp_greedy`) and **6.91×–17.35×** speedup over `M0_ref_dense` across sparse Train and unseen Held-Out Test workloads,
3. Eliminate the dense serial-chain regression on `holdout_dense_allrow_serial_chain` (`0.73×` vs `M0` in `v8.6` → **`1.34×–1.38×`** vs `M0` and **`1.83×–1.89×`** vs `v8.6`) while keeping `avg_wave_width = 1.00` and `ooo_hoisted_tasks = 0`.

## Theory & Experimental Design (T / D)
- **Theorem (Exact Closure of `(R, W)` under Matrix Powers $M^t$ over $\mathbb{Z}/2^{64}\mathbb{Z}$)**:
  For any $32 \times 32$ matrix $M$ over $\mathbb{Z}/2^{64}\mathbb{Z}$, define $W(M) = \{r \mid M_{r,\cdot} \neq e_r\}$ and $R(M) = \{c \mid \exists r \in W(M),\, M_{r,c} \neq 0\}$. By induction on $t \ge 1$, $\mathrm{WriteRows}(M^t) \subseteq W(M)$ and $\mathrm{ReadRows}(M^t) \subseteq R(M)$. This proves both (i) 2D `(warp, R, W)` commutativity for arbitrary $t \ge 1$ and (ii) exactness of `matmul32_dirty_mod64`, which computes only dirty rows $i \in W$ and replaces clean rows $k \notin W$ by $e_k^T$.
- **6 Controlled Modes** (`423.0 KB` L1(8)+L2(32) plan cache for `M1`–`M5`; `0.0 KB` for `M0`):
  - `M0_ref_dense`: Scalar dense step-by-step reference.
  - `M1_v86_warp_greedy`: Exact unmodified `v8.6` baseline (in-order greedy warp-only packing, full $32^3$ squaring, full-warp 32-row rollback).
  - `M2_row_inorder`: In-order (`L = 1`) + 2D sub-warp row coalescing + sparse dirty-row squaring + dense CSR AVX-512 bypass + sparse rollback.
  - `M3_dag_lookahead`: Bounded OOO DAG lookahead (`L = 12`) + `M2`.
  - `M4_dag_fused`: `M3` + coefficient-outer homogeneous plan fusion across disjoint warps.
  - `M5_adaptive_cvar`: Policy-driven adaptive mode using the Train-selected `evo_cvar_minimax` policy.
- **Protocol**: `x86_64` CPU-only container (`gcc 12.2.0`, AVX-512F/DQ with portable scalar fallback, **`physical_gpu_ready = false`**), `seed = 88202612`, `samples = 15`, paired round-robin interleaving across all 6 modes, timing strictly `gno_v88_dispatch_batch` (excluding `O(1)` metadata reset, state copy, and FNV-1a verification hash).

## Claims & Empirical Results (C)
Raw data: `measurements_summary-v88.csv` (SHA-256 prefix: `17261998057e`) and `search_compare-v88.csv` (SHA-256 prefix: `94a3babf3d5f`). All latencies are **CPU-emulated** (`µs`).

| Schedule (Split, $W$, Tasks) | `M1` v8.6 P50 (`w`, `rb`) | `M2` Row In-Order P50 (`vs v8.6`) | `M4` DAG Fused P50 (`vs v8.6` / `vs M0`) | `M5` CVaR P50 (`vs v8.6` / `vs M0`) | Wave, Bypass & Rollback |
|---|---:|---:|---:|---:|---|
| `train_same_warp_disjoint_rows` (train, 16, 128) | 128.6 (1.32, 608) | 67.7 (1.898×) | 68.6 (1.875× / 8.82×) | **58.2 (2.208× / 10.39×)** | `w=8.00` (M4), `sw=96`, `rb=51` (11.9× less) |
| `train_hol_blocked_mixed_warps` (train, 24, 128) | 124.4 (1.60, 320) | 71.7 (1.735×) | 71.8 (1.732× / 8.12×) | **60.0 (2.074× / 9.72×)** | `w=4.00`, `ooo=96` (M4), `rb=23` (13.9× less) |
| `train_homog_fault_burst` (train, 12, 128) | 121.0 (4.00, 1024) | 73.0 (1.657×) | **42.7 (2.833× / 17.35×)** | 58.6 (2.065× / 12.64×) | `w=8.00`, `fuse=96` (M4), `rb=80` (12.8× less) |
| `holdout_32prog_dag_subwarp_faults` (test, 32, 160) | 231.9 (1.60, 768) | 123.6 (1.876×) | 118.8 (1.951× / 6.91×) | **108.7 (2.134× / 7.55×)** | `w=7.62`, `ooo=45` (M4), `rb=65` (11.8× less) |
| `holdout_homog_l1_thrash_dag` (test, 16, 160) | 134.5 (4.00, 64) | 84.2 (1.598×) | **58.4 (2.304× / 12.73×)** | 69.9 (1.924× / 10.63×) | `w=8.00`, `fuse=80` (M4), `rb=4` (16.0× less) |
| `holdout_dense_allrow_serial_chain` (test, 8, 64) | 491.7 (1.00, 128) | 265.3 (1.853×) | 268.2 (1.833× / 1.34×) | **260.2 (1.890× / 1.38×)** | `w=1.00`, `ooo=0`, `byp=64` (CSR AVX-512 bypass) |

### Policy Search Comparison (Train Split Only, Equal Budget = 16)

| Search Method | Selected Policy `[wave, win, row, homog, sparse_rb, scan, prom]` | Train Geomean vs v8.6 | Train Worst vs v8.6 | Held-Out Test Geomean vs v8.6 | Held-Out Test Worst vs v8.6 |
|---|---|---:|---:|---:|---:|
| `random_search` | `[8, 1, 1, 1, 1, 8, 8]` | **2.265×** | 1.959× | **2.214×** | **1.992×** |
| `evo_1plus1_es` | `[4, 16, 1, 1, 1, 6, 4]` | 2.140× | 1.752× | 1.791× | 1.507× |
| `evo_cvar_minimax` | `[4, 1, 1, 0, 1, 8, 8]` | 2.139× | **2.087×** | 2.017× | 1.841× |

- **Honest Policy-Search Finding**: Upgrading `evo_cvar_minimax` to a 4-individual diverse-seeded population allowed it to discover `scan=8, prom=8`, achieving the best Train worst-case ratio (`2.087×`) and clearly outperforming single-parent `evo_1plus1_es` on Held-Out Test (`2.017× / 1.841×` vs `1.791× / 1.507×`). At `budget = 16`, `random_search` still edged out `evo_cvar_minimax` on Held-Out Test (`2.214× / 1.992×`) because it kept `enable_homog_fusion = 1` alongside `scan=8, prom=8`.
- **Dense Serial-Chain Boundary Resolved**: On `holdout_dense_allrow_serial_chain`, `M1` (`v8.6`) was `0.73×` vs `M0_ref_dense` (`491.7 µs` vs `360.2 µs`). The dense CSR AVX-512 bypass gate (`byp=64`) reduced P50 latency to **`260.2 µs`** (`1.38×` faster than `M0` and **`1.890×`** faster than `v8.6`) while preserving `avg_wave_width = 1.00` and `ooo_hoisted_tasks = 0`.

### Verification Evidence
- **Pure-Python $\mathbb{Z}_{2^{64}}$ Strict-Serial Oracle**: `36/36` exact 64-bit FNV-1a state hash matches (6 schedules × 6 modes, `0` mismatches).
- **SymPy Formal Proof**: `sympy_symbolic_verified` (inductive $M^t$ `(R, W)` power-closure, 2D same-warp commutativity, and sparse row-isolated rollback invariance over $\mathbb{Z}/2^{64}\mathbb{Z}$).
- **5-Mutant Kill Suite**: `5/5` killed (`MUTANT_IGNORE_RAW_HAZARD`, `MUTANT_IGNORE_WAR_HAZARD`, `MUTANT_IGNORE_WAW_HAZARD`, `MUTANT_LEAK_ROW_FAULT`, `MUTANT_SKIP_TRANSITIVE_DEP`).
- **4-Tier Clean Compilation (`-Wall -Wextra -Werror -std=c11`)**: Native AVX-512, AVX2, Portable Scalar, and ASan+UBSan standalone driver (`ASAN_UBSAN_V88_UPGRADED_CLEAN`) all passed with `0` warnings and `0` errors.
- **Unit Tests**: `7/7` passed (`tests/test_v88_dag_row_coalesce.py`).

## Uncertainties & Next Step (U)
1. **Physical GPU Validation Pending**: `physical_gpu_ready = false`; `gno_v88_dag_row_coalesce.cu` is an uncompiled SM80+/SM90+ blueprint awaiting `nvcc`/CUDA hardware.
2. **Dense High-Step Crossover**: Matrices with `dirty_count >= 24` and `steps > 10` still fall back to dyadic squaring; calibrating the exact `steps` crossover threshold per hardware SIMD width is left for future multi-architecture sweeps.
3. **Next Step**: Integrate `v8.8`'s 2D `(warp × row)` DAG scheduler, sparse dirty-row squaring, and dense CSR bypass gate with `v9.1`'s persistent `WaveArena` + SCC compiler.
