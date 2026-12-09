# GNO-OS-V84-SCAN-RESISTANT-CACHE: Adaptive Scan-Resistant Multi-Program Plan Cache

**Status**: Verified on CPU-emulated AVX-512F/DQ (`physical_gpu_ready = false`; no `nvcc`/CUDA GPU in verification container).

---

## Hypothesis (H)
In `v8.3` (`GNO-OS-V83-MULTIPROG-LRU`, PR #136), pure 8-slot LRU eliminated context-switch plan recompilation for working sets $W \le 8$, **but** collapsed to `0.0%` hit rate on cyclic capacity overflow ($W = 12 > 8$, Belady-style cyclic thrashing) and is vulnerable to streaming scan pollution.

We hypothesize that:
1. Adding an adaptive scan-detector (`consec_misses >= scan_miss_thresh`) and Segmented LRU (`k_protected`, `promote_hits`) parameter family to `GnoV84Engine` (`N_SLOTS = 8`) allows automated policy search (`random_search` vs `evo_1plus1_es` trained strictly on the **train** split) to discover a policy (`M4_v84_adaptive_slru_mru`) that resolves cyclic capacity thrashing (`0% → ~39–47%` hit rate) and streaming scan pollution (`13.5% → 51.4%` hit rate).
2. **Generalization & Boundary Hypothesis**: Pure MRU (`M2`) and fixed SLRU (`M3`) will suffer regressions on permanent phase shifts (`holdout_phase_shift_4_to_4`), whereas the train-discovered adaptive bimodal policy (`M4`) will avoid phase-shift collapse while maintaining gains on unseen cyclic overflow (`holdout_cyclic_10prog_faults`) and skewed Zipf workloads (`holdout_skewed_zipf_16prog`).

---

## Theory & Experimental Design (T / D)
- **Exact Ring Invariance**: All transitions operate over $\mathbb{Z}_{2^{64}}$ on a `32 × 128` (`uint64_t`) OS state tensor with invertible matrices $M \in GL_{32}(\mathbb{Z}_{2^{64}})$ (odd diagonals, even non-zero off-diagonals). Eviction/promotion policy changes affect **only** cache residency and never alter committed state semantics (formally verified via SymPy).
- **5 Controlled Modes**:
  - `M0_ref_dense`: Scalar dense step-by-step reference + full dense transactional rollback.
  - `M1_v83_lru_8`: `v8.3` 8-slot pure LRU baseline.
  - `M2_v84_mru_8`: 8-slot pure MRU ablation.
  - `M3_v84_slru_8`: 8-slot fixed Segmented LRU (`k_protected = 5`, `promote_hits = 1`).
  - `M4_v84_adaptive_slru_mru`: 8-slot Adaptive SLRU+MRU parameterized by `(k_protected, promote_hits, scan_miss_thresh, mru_in_protected)`, configured via automated search strictly on the 2 train schedules.
- **Automated Policy Search Comparison (Equal Budget = 24 Evaluations on Train Only)**:
  - Search space: `k_protected ∈ [0..6]`, `promote_hits ∈ [1..3]`, `scan_miss_thresh ∈ [2..16]`, `mru_in_protected ∈ {0, 1}` (`630` policies).
  - `random_search` (`budget = 24`): best = `40` train misses (`296.258 µs`), policy `(k_protected=4, promote_hits=2, scan_miss_thresh=4, mru_in_protected=0)`.
  - **`evo_1plus1_es` (`budget = 24`, Winner)**: best = `40` train misses (**`269.743 µs`**, vs `68` misses for `M1` LRU = **`41.2%` miss reduction**), policy **`(k_protected=0, promote_hits=2, scan_miss_thresh=4, mru_in_protected=0)`** — pure LRU normally, switching to MRU eviction after 4 consecutive misses.
- **Environment & Determinism**: `x86_64` CPU-only container (`gcc 12.2.0`, AVX-512F/DQ with portable scalar fallback, `Python 3.11.2`, **`physical_gpu_ready = false`**), `seed = 84202612`, `samples = 12` medians after 1 warmup.

---

## Claims & Empirical Results (C)
Raw data: `measurements_summary-v84.csv` (SHA-256 prefix: `c3e61e4c1a95`). All times are **CPU-emulated medians** (`µs`).

| Schedule (Split, $W$) | `M0` Dense (µs) | `M1` v8.3 LRU (µs / Hit%) | `M2` MRU (µs / Hit%) | `M3` SLRU (µs / Hit%) | **`M4` Adaptive (µs / Hit%)** | `M4` vs `M1` / `M0` |
|---|---:|---:|---:|---:|---:|---:|
| `train_cyclic_overflow_12prog` (train, $W=12$) | 1202.325 | 238.538 (`0.0%`) | **135.576** (`44.4%`) | 239.251 (`0.0%`) | **164.620** (`38.9%`) | **1.449×** / 7.304× |
| `train_hot5_plus_scan_stream` (train, $W=17$) | 3276.672 | 249.806 (`13.5%`) | 144.495 (`43.2%`) | **130.144** (`51.4%`) | **141.778** (`51.4%`) | **1.762×** / 23.111× |
| `holdout_phase_shift_4_to_4` (unseen, $W=12$) | 2725.256 | 152.248 (`75.0%`) | 177.915 (`50.0%`) | 182.002 (`50.0%`) | **114.880** (`72.9%`) | **1.325×** / 23.723× |
| `holdout_cyclic_10prog_faults` (unseen, $W=10$) | 1904.777 | 288.714 (`0.0%`) | 170.396 (`53.3%`) | 299.168 (`0.0%`) | **152.870** (`46.7%`) | **1.889×** / 12.460× |
| `holdout_skewed_zipf_16prog` (unseen, $W=16$) | 2774.186 | 117.654 (`72.5%`) | 115.648 (`70.0%`) | **94.436** (`72.5%`) | **114.260** (`72.5%`) | **1.030×** / 24.280× |

### Verification Evidence
- **Pure-Python $\mathbb{Z}_{2^{64}}$ Ring Oracle**: `25/25` exact 64-bit FNV-1a state hash matches across all 5 schedules × 5 modes.
- **SymPy Formal Proof**: `sympy_symbolic_verified` (recompilation invariance & version-bump divergence over $\mathbb{Z}_{2^{64}}$, with stdlib fallback).
- **4-Mutant Kill Suite**: `4/4` killed (`MUTANT_STALE_SLOT_ALIAS`, `MUTANT_STALE_HANDLE_VERSION`, `MUTANT_INPLACE_WAR_HAZARD`, `MUTANT_SKIP_FAULT_ROLLBACK`).
- **ASan/UBSan Standalone C Driver**: Passed (`-Wall -Wextra -Werror -std=c11 -mavx512f -mavx512dq -fsanitize=address,undefined`, 36 dispatches up to 32 ticks + faults, `0` warnings / `0` errors).
- **Unit Tests**: `6/6` passed in `7.651s` (`tests/test_v84_scan_resistant_cache.py`).

---

## Uncertainties, Trade-Offs & Next Step (U)
1. **Honest Trade-Off vs Oracle-Specialized Policies**: `M4` is the **only** policy with positive speedup over `M1` LRU on all `5/5` schedules (`1.030×–1.889×`) and no catastrophic failure mode, whereas `M2` MRU (`0.856×` on phase shift) and `M3` SLRU (`0.837×` on phase shift, `0.0%` hit on cyclic overflow) fail sharply outside their niche. However, on pure cyclic overflow `M2` still achieves slightly fewer misses (`20` vs `22` on 12-prog, `14` vs `16` on 10-prog) because `M4` waits `scan_miss_thresh = 4` misses before switching to MRU.
2. **Physical GPU Validation Pending**: `physical_gpu_ready = false`; `gno_v84_scan_resistant_cache.cu` is an uncompiled blueprint awaiting physical CUDA hardware.
3. **Next Step (`v8.5`)**: Online set-dueling (Qureshi DIP-style 2-leader-set adaptive selector) or 2-level L1(8-slot hot)/L2(32-slot compressed CSR-only) plan hierarchy to capture both zero-latency hot hits and large working sets ($W > 16$).
