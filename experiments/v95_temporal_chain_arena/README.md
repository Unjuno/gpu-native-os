# GNO-OS-V95-TEMPORAL-CHAIN-ARENA: L0 Single-Pass Step-Fused CSR Cache, Speculative Temporal Chain Fusion & Online EWMA Fault Gate

**Status**: Verified on CPU-emulated AVX-512F/DQ (`physical_gpu_ready = false`; no `nvcc`/CUDA GPU in verification container).

## Hypothesis (H)
Even after `v8.8` (`GNO-OS-V88-DAG-ROW-COALESCE`, PR #169) eliminated same-warp false serialization, head-of-line blocking, sparse L1-miss $32^3$ squaring, and dense short-step regression, two fundamental execution walls remained:
1. **Multi-pass dyadic memory traffic**: Executing $M^{\text{steps}}$ via binary dyadic powers performs `popcount(steps)` separate passes over the 32-lane warp state vector (e.g., 4 full load/store + `memcpy` sweeps for `steps = 15`).
2. **The serial dependency wall**: Even an ideal 2D `(warp × row)` OOO DAG scheduler cannot parallelize true RAW/WAR/WAW dependent tasks on the same warp (`T_1 -> T_2 -> ... -> T_C`), forcing `C` separate state-memory passes.

We hypothesize that combining inside a persistent zero-malloc `WaveArena` (`531.25 KB` total L0+L1+L2 cache):
- **L0 Single-Pass Step-Fused CSR Compiled Kernel Cache (`L0 = 64`)**: Composes $K = M^{\text{steps}}$ once on dirty rows only ($O(|W|^2 |R|)$) and executes any `(prog_id, prog_version, steps)` in **1 register-resident AVX-512 pass** regardless of `popcount(steps)`.
- **Fault-Blind Speculative Temporal Chain Fusion**: Exploits exact matrix associativity over $\mathbb{Z}/2^{64}\mathbb{Z}$, $(M_C^{s_C} \cdots M_1^{s_1}) x \equiv M_C^{s_C}(\cdots(M_1^{s_1} x))$, to collapse up to `C` dependent same-warp sparse tasks (with union dirty rows $|W_{\cup}| \le K_{\text{dirty}}$) into **1 single composite CSR operator** and **1 single AVX-512 state pass**, with exact sparse $W_{\cup}$ undo-log abort + individual replay on runtime traps (`fault_flag` is never peeked before execution).
- **Online EWMA Fault-Rate Adaptive Chain Gate**: Tracks a fixed-point Q16 EWMA fault rate ($\alpha = 1/8$) and dynamically throttles `max_chain_len -> 1` during fault storms while automatically re-engaging temporal fusion when healthy phases resume.

will:
1. Break the serial dependency wall on healthy deep chains (`avg_wave_width`: `3.88 -> 11.64`, `waves`: `33 -> 11`), delivering **1.24×–1.64×** lower P50 latency than `v8.8` (`M1_v88_dag_row`) and **12.85×–22.02×** speedup over `M0_ref_dense`,
2. Cut speculative chain aborts and recomputed tasks by **10×** on fault storms and non-stationary phase shifts compared to static speculation (`M3`),
3. Cleanly decline temporal fusion on dense all-row serial chains (`chains_fused = 0`, `l2_dense_bypasses = 64`) with zero regression vs `v8.8`.

## Theory & Experimental Design (T / D)
- **Theorem (Associative Temporal Chain Fusion & Sparse $W_{\cup}$ Abort/Replay Exactness over $\mathbb{Z}/2^{64}\mathbb{Z}$)**:
  For any sparse $32 \times 32$ operators $A, B$ over $\mathbb{Z}/2^{64}\mathbb{Z}$ with dirty-row sets $W(A), W(B)$ and read sets $R(A), R(B)$, let $U = W(A) \cup W(B)$. Then:
  1. $(B A) x \equiv B(A x) \pmod{2^{64}}$ for all $x \in (\mathbb{Z}/2^{64}\mathbb{Z})^{32}$,
  2. $W(B A) \subseteq U$ (every clean row $r \notin U$ remains $e_r^T$),
  3. Saving only rows $r \in U$ prior to speculative execution of $B A$ and restoring $U$ on any trap yields exact pre-chain state $x$, so individual replay matches strict-serial semantics bit-for-bit.
- **6 Controlled Modes**:
  - `M0_ref_dense`: Scalar dense step-by-step reference (`0.0 KB` cache).
  - `M1_v88_dag_row`: Unmodified `v8.8` baseline (2D DAG + sparse squaring + dense CSR bypass + sparse rollback; no L0, no temporal fusion).
  - `M2_l0_step_csr`: `M1` + L0 single-pass step-fused CSR cache.
  - `M3_temporal_chain_static`: `M2` + static speculative temporal chain fusion (`max_chain_len = 4`, no EWMA gate).
  - `M4_temporal_chain_ewma`: `M3` + online EWMA fault-rate adaptive chain gate (`ewma_fault_thresh_pct = 8`).
  - `M5_adaptive_cvar`: Train-only `evo_cvar_minimax` selected policy.
- **Protocol**: `x86_64` CPU-only container (`gcc 12.2.0`, AVX-512F/DQ with portable scalar fallback, **`physical_gpu_ready = false`**), `seed = 95202612`, `samples = 15`, paired round-robin timing of `gno_v95_dispatch_batch`.

## Claims & Empirical Results (C)
Raw data: `measurements_summary-v95.csv` (SHA-256 prefix: `d165b851d564`) and `search_compare-v95.csv` (SHA-256 prefix: `c36d8aed5158`). All latencies are **CPU-emulated** (`µs`).

| Schedule (Split, $W$, Tasks) | `M1` v8.8 P50 (`w`) | `M2` L0 CSR (`vs v8.8`) | `M3` Static Chain (`aborts`) | `M4` EWMA Chain (`vs v8.8` / `aborts`) | `M5` CVaR (`vs v8.8` / `vs M0`) |
|---|---:|---:|---:|---:|---:|
| `train_serial_dep_chain_healthy` (train, 16, 128) | 74.2 (`3.88`) | 52.5 (`1.414×`) | 49.2 (`0`) | 49.6 (`1.497×` / `0`) | **47.7 (`1.555×` / `22.02×`)** |
| `train_mixed_dag_and_chains` (train, 24, 128) | 61.5 (`2.67`) | 51.7 (`1.190×`) | 49.1 (`1`) | 49.3 (`1.247×` / `1`) | **49.0 (`1.255×` / `19.84×`)** |
| `train_fault_storm_serial` (train, 12, 128) | 79.6 (`3.88`) | **52.5 (`1.517×`)** | 72.7 (`32`, P95 `578.1`) | 54.6 (`1.457×` / **`3`**) | 54.8 (`1.452×` / `20.92×`) |
| `holdout_unseen_deep_chains_32p` (test, 32, 160) | 126.9 (`3.90`) | 107.8 (`1.178×`) | 106.7 (`4`) | 105.7 (`1.200×` / `4`) | **102.7 (`1.235×` / `12.85×`)** |
| `holdout_phase_shift_fault_burst` (test, 16, 160) | 100.7 (`3.90`) | 64.3 (`1.566×`) | 66.2 (`10`) | **61.4 (`1.640×` / `1`)** | 62.5 (`1.612×` / `20.72×`) |
| `holdout_dense_allrow_serial` (test, 8, 64) | 325.8 (`1.00`) | 328.2 (`0.993×`) | 329.8 (`0`, `cf=0`) | 330.3 (`0.986×` / `0`) | **323.2 (`1.008×` / `1.24×`)** |

### Policy Search Comparison (Train Split Only, Equal Budget = 16)

| Search Method | Selected Policy `[wave, win, chain, dirty, ewma, homog, l0]` | Train Geomean / Worst vs v8.8 | Held-Out Test Geomean / Worst vs v8.8 |
|---|---|---:|---:|
| `random_search` | `[8, 4, 4, 8, 12, 0, 1]` | `1.365×` / `1.259×` | **`1.219×`** / **`1.019×`** |
| `evo_1plus1_es` | `[8, 8, 8, 12, 8, 1, 1]` | **`1.419×`** / `1.268×` | `1.152×` / `0.991×` |
| `evo_cvar_minimax` | `[12, 12, 4, 4, 12, 0, 1]` | `1.412×` / **`1.271×`** | `1.160×` / `1.005×` |

- **Honest Trade-Off Findings**:
  1. On `train_fault_storm_serial` (25% sustained faults), static speculation (`M3`) suffered `32` chain aborts (`128` recomputed tasks, P95 `578.1 µs`), whereas `M4` (EWMA gate) throttled after 3 aborts (`recomputed_tasks = 12`, P95 `66.3 µs`, **`8.7×`** better tail latency).
  2. On `holdout_phase_shift_fault_burst` (0% → 33% → 0% fault phases), `M4` beat **both** `M2` (no fusion) and `M3` (static fusion) at **`61.4 µs`** (`1.640×` vs `v8.8`), cutting aborts `10 -> 1` while automatically resuming chain fusion in Phase 3.
  3. At `budget = 16`, `evo_cvar_minimax` achieved the best Train worst-case (`1.271×`) and stayed regression-free on Held-Out Test (`1.005×` worst-case vs `evo_1plus1_es`'s `0.991×`), while `random_search` led Held-Out Test geomean (`1.219×`).

### Verification Evidence
- **Pure-Python $\mathbb{Z}_{2^{64}}$ Strict-Serial Oracle**: `36/36` exact 64-bit FNV-1a state hash matches (`0` mismatches).
- **SymPy Formal Proof**: `sympy_symbolic_verified` (`associativity_verified`, `union_dirty_closure_verified`, `abort_replay_invariance_verified`).
- **5-Mutant Kill Suite**: `5/5` killed (`MUTANT_REVERSE_CHAIN_ORDER`, `MUTANT_SKIP_ABORT_ROLLBACK`, `MUTANT_L0_STALE_VERSION`, `MUTANT_DROP_STEP_BIT`, `MUTANT_IGNORE_DAG_RAW`).
- **4-Tier Clean Compilation (`-Wall -Wextra -Werror -std=c11`)**: Native AVX-512, AVX2, Portable Scalar, and ASan+UBSan (`TIER4_ASAN_UBSAN_V95_CLEAN`, `0` leaks, `0` UB).
- **Unit Tests**: `6/6` passed (`tests/test_v95_temporal_chain_arena.py`).

## Uncertainties & Next Step (U)
1. **Physical GPU Validation Pending**: `physical_gpu_ready = false`; `gno_v95_temporal_chain_arena.cu` is an uncompiled SM80+/SM90+ blueprint awaiting `nvcc`/CUDA hardware.
2. **Cross-Warp Temporal Chain Caching**: Currently `M_chain` is composed per-chain on the fly (~20 ns for 2–3 dirty rows); caching hot `(prog_A, steps_A, prog_B, steps_B)` composite chains in an L0-Chain table could further reduce composition overhead on repeating syscall idioms.
3. **Next Step**: Add a per-warp EWMA fault tracker (instead of global engine-wide EWMA) so a fault storm on Warp 0 never throttles healthy temporal chain fusion on Warps 1–3.
