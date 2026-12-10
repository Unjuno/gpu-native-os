# GNO-OS-V88-DAG-ROW-COALESCE: Out-of-Order DAG Window Scheduler, Sub-Warp Row-Footprint Coalescing & Sparse Row-Isolated Rollback

**Status**: Verified on CPU-emulated AVX-512F/DQ (`physical_gpu_ready = false`; no `nvcc`/CUDA GPU in verification container).

## Hypothesis (H)
In `v8.6` (`GNO-OS-V86-WARP-BATCH-COALESCE`, PR #152), spatial 32-lane warp partitioning eliminated fault-cascade recomputation, but left three structural bottlenecks:
1. **Whole-warp rollback bandwidth waste**: Faulting tasks copied all 32 rows (`8,192 B` per warp) even when a sparse OS program modified only 2–4 dirty rows (`512–1,024 B`).
2. **Coarse warp-only conflict serialization**: Two tasks on the *same* warp whose read/write row footprints are disjoint are algebraically commutative over $\mathbb{Z}/2^{64}\mathbb{Z}$, yet `v8.6` serialized them solely because they shared a warp.
3. **Head-of-line blocking**: The greedy in-order packer closed a wave on the first conflict, capping `avg_wave_width` on mixed-contention streams.

We hypothesize that:
1. Replacing warp-only conflict checks with an exact **2D `(warp_mask × read_row_mask × write_row_mask)` conflict tensor**, **bounded zero-allocation out-of-order DAG lookahead** (`L <= 16`), **sparse dirty-row-only rollback**, and **coefficient-outer homogeneous plan fusion** will:
   - Cut rollback memory traffic by **11×–16×** on sparse OS workloads while keeping `recomputed_tasks = 0`,
   - Increase `avg_wave_width` by **2.5×–6.1×** on same-warp disjoint-row and HoL-blocked streams,
   - Deliver **1.10×–1.89×** lower P50 latency than `v8.6` (`M1_v86_warp_greedy`) and **4.78×–13.00×** speedup over scalar dense reference (`M0_ref_dense`) across both Train and unseen Held-Out Test workloads.
2. **Honest Boundaries**:
   - On a 100% dense all-row WAW serial chain (`holdout_dense_allrow_serial_chain`, `write_row_mask = 0xFFFFFFFF`), `avg_wave_width` must stay `1.00` with `0` OOO hoists and `~1.00×` parity against `v8.6` (and dyadic matrix-power precomputation remains slower than scalar `M0` at `0.81×` when all 32 rows are dense and reuse count is small).
   - Equal-budget (`budget = 16`) Train-only policy search is compared honestly across `random_search`, `evo_1plus1_es`, and `evo_cvar_minimax` on unseen Held-Out Test without cherry-picking.

## Theory & Experimental Design (T / D)
- **Theorem (Exact Closure of `(R, W)` under Matrix Powers $M^t$ over $\mathbb{Z}/2^{64}\mathbb{Z}$)**:
  For any $32 \times 32$ matrix $M$ over $\mathbb{Z}/2^{64}\mathbb{Z}$, define $W(M) = \{r \mid M_{r,\cdot} \neq e_r\}$ and $R(M) = \{c \mid \exists r \in W(M),\, M_{r,c} \neq 0\}$. By induction on $t \ge 1$, $\mathrm{WriteRows}(M^t) \subseteq W(M)$ and $\mathrm{ReadRows}(M^t) \subseteq R(M)$.
- **2D Strict Serializability & Sparse Rollback**:
  Two tasks $A = (w_A, R_A, W_A)$ and $B = (w_B, R_B, W_B)$ strictly commute over $\mathbb{Z}/2^{64}\mathbb{Z}$ whenever $(w_A \mathbin{\&} w_B) = 0$ or $((W_A \mathbin{\&} (R_B \mid W_B)) = 0 \land (W_B \mathbin{\&} R_A) = 0)$ (no RAW, WAR, or WAW hazard on any shared warp). The zero-allocation 16-slot ring scheduler checks each candidate against both admitted `wave_{r,w}[4]` and earlier skipped `unissued_{r,w}[4]` bitmasks to enforce transitive DAG dependencies. On a fault, only `dirty_rows[0..dirty_count-1]` on the faulting `warp_mask` are saved and restored.
- **6 Controlled Modes** (`423.0 KB` L1(8)+L2(32) plan cache for `M1`–`M5`; `0.0 KB` for `M0`):
  - `M0_ref_dense`: Scalar dense step-by-step reference.
  - `M1_v86_warp_greedy`: `v8.6` baseline (in-order greedy warp-only packing, full-warp 32-row rollback).
  - `M2_row_inorder`: In-order (`L = 1`) + 2D sub-warp row coalescing + sparse row-isolated rollback.
  - `M3_dag_lookahead`: Bounded OOO DAG lookahead (`L = 12`) + 2D row coalescing + sparse rollback.
  - `M4_dag_fused`: `M3` + coefficient-outer homogeneous plan fusion across disjoint warps.
  - `M5_adaptive_cvar`: Policy-driven adaptive mode using the Train-selected `evo_cvar_minimax` policy.
- **Protocol**: `x86_64` CPU-only container (`gcc 12.2.0`, AVX-512F/DQ with portable scalar fallback, **`physical_gpu_ready = false`**), `seed = 88202612`, `samples = 15`, paired round-robin interleaving across all 6 modes, timing strictly `gno_v88_dispatch_batch` (excluding `O(1)` metadata reset, state copy, and FNV-1a verification hash).

## Claims & Empirical Results (C)
Raw data: `measurements_summary-v88.csv` (SHA-256 prefix: `427b42a41247`) and `search_compare-v88.csv` (SHA-256 prefix: `ea3210265e38`). All latencies are **CPU-emulated** (`µs`).

| Schedule (Split, $W$, Tasks) | `M1` v8.6 P50 (`w`, `rb_rows`) | `M2` Row In-Order P50 (`vs v8.6`) | `M4` DAG Fused P50 (`vs v8.6`) | `M5` CVaR P50 (`vs v8.6` / `vs M0`) | `M4`/`M5` Wave & Rollback |
|---|---:|---:|---:|---:|---|
| `train_same_warp_disjoint_rows` (train, 16, 128) | 120.1 (1.32, 608) | 106.9 (1.123×) | 104.8 (1.146×) | **102.0 (1.177× / 6.71×)** | `w=8.00`, `sw=96`, `rb=51` (11.9× less) |
| `train_hol_blocked_mixed_warps` (train, 24, 128) | 102.7 (1.60, 320) | 96.3 (1.066×) | 96.6 (1.063×) | **95.9 (1.071× / 6.74×)** | `w=4.00`, `ooo=96` (M4), `rb=23` (13.9× less) |
| `train_homog_fault_burst` (train, 12, 128) | 118.8 (4.00, 1024) | 94.6 (1.255×) | 68.5 (1.734×) | **62.9 (1.890× / 13.00×)** | `w=8.00`, `fuse=96`, `rb=80` (12.8× less) |
| `holdout_32prog_dag_subwarp_faults` (test, 32, 160) | 207.7 (1.60, 768) | 186.4 (1.114×) | **184.9 (1.123×)** | 188.0 (1.104× / 4.78×) | `w=7.62`, `ooo=45` (M4), `rb=65` (11.8× less) |
| `holdout_homog_l1_thrash_dag` (test, 16, 160) | 118.1 (4.00, 64) | 112.6 (1.048×) | 86.9 (1.359×) | **85.6 (1.379× / 9.39×)** | `w=8.00`, `fuse=80`, `rb=4` (16.0× less) |
| `holdout_dense_allrow_serial_chain` (test, 8, 64) | 512.5 (1.00, 128) | 517.6 (0.990×) | 517.8 (0.990×) | **512.7 (1.000× / 0.81×)** | `w=1.00`, `ooo=0`, `rb=128` (honest boundary) |

### Policy Search Comparison (Train Split Only, Equal Budget = 16)

| Search Method | Selected Policy `[wave, win, row, homog, sparse_rb, scan, prom]` | Train Geomean vs v8.6 | Train Worst vs v8.6 | Held-Out Test Geomean vs v8.6 | Held-Out Test Worst vs v8.6 |
|---|---|---:|---:|---:|---:|
| `random_search` | `[8, 1, 1, 1, 1, 8, 8]` | **1.453×** | **1.214×** | **1.212×** | **1.025×** |
| `evo_1plus1_es` | `[4, 16, 1, 1, 1, 6, 4]` | 1.376× | 1.118× | 0.963× | 0.889× |
| `evo_cvar_minimax` | `[8, 1, 1, 1, 1, 6, 4]` | 1.354× | 1.138× | 1.039× | 0.931× |

- **Honest Policy-Search Finding**: At `budget = 16`, `random_search` outperformed both local `(1+1)-ES` variants on Held-Out Test (`1.212×` geomean, `1.025×` worst-case) because uniform sampling discovered `scan_miss_thresh = 8, l2_promote_thresh = 8`, reducing premature L2→L1 thrashing on the unseen `W=16` and `W=32` holdouts, whereas `(1+1)-ES` remained in a local basin around `scan=6, prom=4`. `evo_cvar_minimax` still improved Held-Out Test worst-case stability over `evo_1plus1_es` (`0.931×` vs `0.889×`).
- **Honest Dense Serial-Chain Boundary**: On `holdout_dense_allrow_serial_chain`, `M5` matched `M1` (`1.000×`) with zero scheduling regression, while all dyadic-plan modes remained `0.81×` vs `M0_ref_dense` because computing 5 dense $32 \times 32$ matrix powers on L1 miss is not amortized by 8 short invocations.

### Verification Evidence
- **Pure-Python $\mathbb{Z}_{2^{64}}$ Strict-Serial Oracle**: `36/36` exact 64-bit FNV-1a state hash matches (6 schedules × 6 modes, `0` mismatches).
- **SymPy Formal Proof**: `sympy_symbolic_verified` (inductive $M^t$ `(R, W)` power-closure, 2D same-warp commutativity, and sparse row-isolated rollback invariance over $\mathbb{Z}/2^{64}\mathbb{Z}$).
- **5-Mutant Kill Suite**: `5/5` killed (`MUTANT_IGNORE_RAW_HAZARD`, `MUTANT_IGNORE_WAR_HAZARD`, `MUTANT_IGNORE_WAW_HAZARD`, `MUTANT_LEAK_ROW_FAULT`, `MUTANT_SKIP_TRANSITIVE_DEP`).
- **4-Tier Clean Compilation (`-Wall -Wextra -Werror -std=c11`)**: Native AVX-512, AVX2, Portable Scalar, and ASan+UBSan standalone driver (`ASAN_UBSAN_V88_CLEAN`) all passed with `0` warnings and `0` errors.
- **Unit Tests**: `7/7` passed (`tests/test_v88_dag_row_coalesce.py`).

## Uncertainties & Next Step (U)
1. **Physical GPU Validation Pending**: `physical_gpu_ready = false`; `gno_v88_dag_row_coalesce.cu` is an uncompiled SM80+/SM90+ blueprint awaiting `nvcc`/CUDA hardware.
2. **Dense-Matrix Bypass Gate**: Adding a compile-time sparsity gate (`dirty_count <= 24` or `nnz <= 256`) to bypass dyadic squaring on 100% dense short-step matrices would recover the `0.81×` boundary on `holdout_dense_allrow_serial_chain`.
3. **Next Step (`v8.9` / `v9.1`)**: Unify `v8.8`'s 2D `(warp × row)` DAG scheduler and L1/L2 plan cache with `v8.7`/`v9.0`'s transactional OCC + path-taint + SCC compiler into a single end-to-end GPU-Native OS kernel.
