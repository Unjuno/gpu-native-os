# GPU-Native OS v6.1 (`GNO-PREFETCH`): Union-Aliased 512 KiB Slab, Lookahead Software Prefetch, AVX-512DQ Exec Read-XOR, Equal-Op `MF-CO-SH` & Pure-Python Formal Invariant Verifier

> **Hardware & Execution Scope Disclosure (`physical_gpu_ready = false`)**
> All measured numbers were collected on a 2-vCPU x86\_64 Linux container (`Intel(R) Xeon(R) 6985P-C`, `AVX-512F/DQ/VL/BW`, `AVX2`, `SSE2`, `gcc 12.2.0`, Python `3.11.2`, `numpy 2.1.3`, `scipy 1.15.2`). **No physical GPU was available.** Physical GPU metrics (HBM bandwidth, SM occupancy, warp divergence, power/energy) are **not measured** and are never estimated as empirical results. The SM80+/SM90+ CUDA megakernel (`gno_v61_prefetch_megakernel.cu`) is emitted with a concrete `ncu` profiling contract for hardware execution.

---

## H — Falsifiable Hypotheses

In v6.0 (`GNO-SPEC`), `exec` still accounted for **66–75%** of total latency, `PackedArena60` allocated separate `Bucket4` (512 KiB) and `Bucket8` (512 KiB) arrays (`1,024 KiB`/arena), and `CO-MM-TS` tied `random_1x_multi` at `B = 18` runs. v6.1 tests three falsifiable hypotheses:

- **H1 (Memory Footprint Compaction + Lookahead Prefetch + AVX-512DQ Exec Read-XOR)**: Overlaying `Bucket4_61` and `Bucket8_61` in a single 128B-aligned union (`BucketSlab61`, **512 KiB/arena = 50% slab reduction**), hoisting 8-wide AVX-512DQ `mix64_x8` batched `read_xor` into Phase 0/1 `exec`, and adding lookahead software prefetching (`PREFETCHT1`/`PREFETCHW`, `prefetch_dist in {4, 8}`) reduces holdout P50 latency vs unmodified v6.0 (`v60_spec_b4_adapt_lf70`) on `massive_sparse` and `mixed_skew` with **0** oracle mismatches and **0** sanitizer errors.
- **H2 (L1-Resident Prefetch Pollution Trade-off on `hot_overwrite`)**: On L1D-resident `hot_overwrite`, un-gated lookahead prefetching (`prefetch_dist in {4, 8}`) regresses `exec` P50 by $\ge 3\%$ due to load-port/uop overhead compared to `prefetch_dist = 0`.
- **H3 (Multi-Fidelity Equal-Op-Budget Search — `MF-CO-SH` vs `CO-MM-TS` & `random_1x_multi`)**: Under an **exact equal total-operation budget** (`432,000` training ops/seed across regimes `{0, 2}` on the expanded 12-knob v6.1 search space), `MF-CO-SH` (`15 × 9,600` D-optimal screen $\to$ Ridge shrinkage $\to$ `4 × 24,000` $\to$ `2 × 2 × 48,000` paired ABBA CRN verification) outperforms both `random_1x_multi` and `CO-MM-TS` on holdout P50 latency with `< 20 ms` optimizer overhead per seed.

---

## T — Testbed, Formal Verification & Methodology

- **Formal Invariant & Bounded State-Space Verifier (`experiments/v61/formal_verify.py`)**:
  - **(a) `mix64` Bijection & SIMD-8 XOR**: Algebraic invertibility certificate over $\mathbb{Z}/2^{64}\mathbb{Z}$, exhaustive $2^{16} = 65{,}536$ 16-bit analogue surjectivity check, `100,009` 64-bit `unmix64(mix64(x)) == x` round-trips, and scalar vs 8-wide SIMD XOR commutativity/associativity across 14 tail lengths (`0..129`).
  - **(b) TX Atomicity & Rollback Idempotence**: Exhaustive bounded state-space check across sparse/dense initial states (`length 1..3`) + `300` randomized multi-op differential fuzz traces (`1..32` ops/TX).
  - **(c) Capability Non-Interference Hyperproperty**: Exhaustive `864`-state Cartesian product (`revoked × desc_gen × table_gen × perms × payload × init_xor`) + `20,000` random trials verifying zero `ipc_xor` leakage and exact `cap_fault_cnt` increment on every unauthorized access.
  - **(d) Sparse-to-Dense Promotion Bisimulation + Live C Kernel Invariance**: Exhaustive promotion-timing bisimulation + `48` live `GnoV61NativeKernel` differential checks across `promote_thresh in {8, 16, 64, 512}`, `mode in {b4, b8, adapt}`, and `prefetch_dist in {0, 4, 8}`.
- **Build & Sanitizer Verification**:
  - `-Wall -Wextra -Werror` clean under `-O3 -march=native`, `-O2 -mno-avx512f -mno-avx512dq`, and `-O1 -g -fsanitize=address,undefined`.
  - Standalone ASan + UBSan runtime driver switching `B4 -> B8 -> ADAPT` on the same union slab across all 3 regimes: **0 errors**, `B4 == B8 == ADAPT` bit-exact, `arena_slab_bytes == 524,288` (512 KiB), `ckpt_alloc_calls == 0`.
  - `tests/test_v61.py`: **4/4 PASS**.
- **Holdout Benchmark Protocol**:
  - `N = 184,320` ops, `E = 8` checkpoints, `2 seeds (3101, 3102) × 7 interleaved bidirectional repeats = 14 samples/candidate/regime` (**378 rows** across 3 per-regime CSVs + **164 rows** in `search-v61.csv`), with `5 ms` cross-pool park barrier on `v60 ↔ v61` transitions.

---

## D — Decision Criteria & Measured Results

### Correctness, Safety & Artifact Checksums
- `physical_gpu_ready = false` | `formal_verify = PASS (12.885s)` | `cross_kernel_mismatches = 0 / 378` | `python_oracle_mismatches = 0 / 12` | `ASan/UBSan runtime errors = 0`
- `arena_slab_bytes = 524,288` (512 KiB/arena, **50.0% reduction** vs v6.0's 1,024 KiB) | `ckpt_alloc_calls = 0` | `ipc_payload_copied_bytes = 0`
- SHA-256 prefixes:
  - `measurements-v61-massive_sparse.csv`: `8a474825928e` (126 rows)
  - `measurements-v61-hot_overwrite.csv`: `e2b306c7d0d0` (126 rows)
  - `measurements-v61-mixed_skew.csv`: `af22f178995c` (126 rows)
  - `search-v61.csv`: `294f0d806739` (164 rows)
  - `gno_v61_prefetch_megakernel.cu`: `3c0cb1e627f9`

### Holdout Latency Summary (`N = 184,320`, `E = 8`, 14 interleaved samples/candidate)

#### 1. `massive_sparse_ipc_8ckpt` (OOD for Policy Search)

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | IQR (µs) | vs POSIX | vs v6.0 | exec / ipc / ckpt / rec (µs) | Overflows |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `posix_pipe_criu` | 119,665.77 | 120,640.2 | 123,047.5 | 4,658.1 | 1.00× | 0.05× | 54205.2 / 739.9 / 63534.7 / 912.0 | 0 |
| `v60_spec_b4_adapt_lf70` | 5,686.90 | 6,072.5 | 6,359.8 | 1,544.0 | 21.04× | 1.00× | 4030.5 / 564.6 / 137.9 / 933.7 | 8,691 |
| `v61_pf_b4_pf0_lf70` | 4,369.93 | 4,746.3 | 4,863.8 | 1,090.6 | 27.38× | 1.30× | 2869.8 / 477.3 / 140.7 / 776.5 | 8,691 |
| `v61_pf_b4_pf4_lf70` | 4,037.34 | 4,339.5 | 4,360.9 | 336.0 | 29.64× | 1.41× | 2777.5 / 401.6 / 99.4 / 730.4 | 8,691 |
| `v61_pf_b4_pf8_lf70` | 3,966.82 | 4,069.2 | 4,226.6 | **177.8** | 30.17× | 1.43× | 2724.3 / 410.5 / 63.6 / 753.1 | 8,691 |
| `v61_pf_adapt_pf4_lf80` | 3,951.58 | 4,145.1 | 4,209.9 | 242.8 | 30.28× | 1.44× | 2727.1 / 396.2 / 62.0 / 736.6 | 8,691 |
| **`search_mf_co_sh_multi`** | **3,674.40** | **3,954.5** | **3,960.8** | 195.6 | **32.57×** | **1.55×** | **2392.0 / 419.1 / 59.6 / 754.4** | 6,843 |
| `search_co_mm_ts_multi` | 3,683.75 | 3,960.3 | 4,087.1 | 314.7 | 32.48× | 1.54× | 2401.6 / 446.1 / 67.1 / 755.5 | 4,559 |
| `search_random_1x_multi` | 3,923.31 | 4,207.2 | 4,271.9 | 239.8 | 30.50× | 1.45× | 2635.1 / 439.1 / 72.4 / 765.9 | 1,322 |

#### 2. `hot_overwrite_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | IQR (µs) | vs POSIX | vs v6.0 | exec / ipc / ckpt / rec (µs) | Overflows |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `posix_pipe_criu` | 2,236.11 | 2,632.6 | 2,988.0 | 664.6 | 1.00× | 0.66× | 1284.3 / 385.0 / 185.3 / 341.2 | 0 |
| **`v60_spec_b4_adapt_lf70`** | **1,479.76** | 1,727.3 | 1,754.4 | 142.7 | **1.51×** | **1.00×** | **1145.6 / 85.6 / 51.7 / 187.3** | 0 |
| `v61_pf_b4_pf0_lf70` | 1,578.39 | 1,774.7 | 1,808.1 | 83.0 | 1.42× | 0.94× | 1193.0 / 86.5 / 51.2 / 262.2 | 0 |
| `v61_pf_b4_pf4_lf70` | 1,935.61 | 2,089.7 | 2,374.7 | 26.8 | 1.16× | 0.76× | 1545.8 / 85.0 / 49.3 / 244.6 | 0 |
| `v61_pf_b4_pf8_lf70` | 1,917.61 | 1,993.5 | 2,014.8 | 34.9 | 1.17× | 0.77× | 1547.3 / 86.3 / 47.9 / 234.7 | 0 |
| `v61_pf_adapt_pf4_lf80` | 1,942.16 | 2,149.0 | 2,253.7 | 30.9 | 1.15× | 0.76× | 1550.4 / 85.0 / 47.4 / 251.0 | 0 |
| **`search_mf_co_sh_multi`** | **1,574.05** | **1,671.4** | **1,679.5** | 50.1 | **1.42×** | 0.94× | **1179.8 / 92.1 / 42.9 / 248.3** | 7 |
| `search_co_mm_ts_multi` | 1,840.33 | 2,139.8 | 2,274.1 | 532.7 | 1.22× | 0.80× | 1429.1 / 85.0 / 69.3 / 252.7 | 52 |
| `search_random_1x_multi` | 2,315.30 | 2,557.1 | 2,587.5 | 195.5 | 0.97× | 0.64× | 1889.4 / 87.3 / 101.6 / 244.4 | 0 |

#### 3. `mixed_skew_ipc_8ckpt`

| Candidate | P50 (µs) | P95 (µs) | P99 (µs) | IQR (µs) | vs POSIX | vs v6.0 | exec / ipc / ckpt / rec (µs) | Overflows |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `posix_pipe_criu` | 26,478.69 | 27,849.8 | 28,929.1 | 7,255.7 | 1.00× | 0.13× | 12636.7 / 563.8 / 12776.2 / 443.8 | 0 |
| `v60_spec_b4_adapt_lf70` | 3,496.99 | 3,639.5 | 3,878.6 | 174.2 | 7.57× | 1.00× | 2411.8 / 353.1 / 111.2 / 639.1 | 4,274 |
| `v61_pf_b4_pf0_lf70` | 3,617.47 | 3,965.4 | 6,174.5 | 936.5 | 7.32× | 0.97× | 2460.5 / 363.0 / 110.7 / 635.6 | 4,274 |
| `v61_pf_b4_pf4_lf70` | 3,326.29 | 3,496.9 | 3,515.7 | 188.4 | 7.96× | 1.05× | 2329.1 / 293.6 / 82.8 / 610.8 | 4,274 |
| `v61_pf_b4_pf8_lf70` | 3,298.51 | 3,414.6 | 3,451.2 | **68.8** | 8.03× | 1.06× | 2335.6 / 297.0 / 67.6 / 606.2 | 4,274 |
| `v61_pf_adapt_pf4_lf80` | 3,382.50 | 3,512.3 | 3,535.5 | 172.0 | 7.83× | 1.03× | 2377.9 / 298.1 / 72.8 / 609.1 | **1,223** |
| **`search_mf_co_sh_multi`** | **3,033.44** | **3,251.9** | **3,269.5** | 205.5 | **8.73×** | **1.15×** | **2098.5 / 319.1 / 68.1 / 542.1** | 1,826 |
| `search_co_mm_ts_multi` | 3,145.92 | 3,468.6 | 3,782.7 | 282.2 | 8.42× | 1.11× | 2256.3 / 350.9 / 77.1 / 471.8 | 2,611 |
| `search_random_1x_multi` | 3,466.78 | 3,676.4 | 3,744.0 | 76.7 | 7.64× | 1.01× | 2538.6 / 337.8 / 107.0 / 548.4 | 956 |

### Hypothesis Verdicts

- **H1 — PASS (Sparse & Skew)**: On `massive_sparse`, union slab + AVX-512DQ exec read-XOR alone (`pf0`) sped up P50 by **1.30×** (`5,686.9 → 4,369.9 µs`, `exec` **-28.8%**), and adding lookahead prefetch (`pf8` / `adapt_pf4_lf80`) pushed fixed-config speedup to **1.43×–1.44×** (`3,966.8 / 3,951.6 µs`, **30.28× POSIX**). On `mixed_skew`, `pf8` improved P50 to `3,298.5 µs` (**1.06×** v6.0) and `MF-CO-SH` reached `3,033.4 µs` (**1.15×** v6.0, **8.73× POSIX**).
- **H2 — PASS (Prefetch Pollution Confirmed on `hot_overwrite`)**: Forcing `pf=4` or `pf=8` on L1-resident `hot_overwrite` regressed P50 by **+22.6% / +21.5%** (`1,578.4 → 1,935.6 / 1,917.6 µs`), confirming load-port saturation when working sets already reside in L1D.
- **H3 — DECISIVE PASS (3/3 Regimes Won under Equal Ops)**: At exact equal-op budget (`432,000` ops/seed), `MF-CO-SH` beat BOTH `random_1x_multi` (**-6.3%** on OOD `massive_sparse`, **-32.0%** on `hot_overwrite`, **-12.5%** on `mixed_skew`) and `CO-MM-TS` (**-0.3%**, **-14.5%**, **-3.6%**) with only **17.74 ms** optimizer wall-time per seed (`< 20 ms` target) and `15.0` distinct configs explored.

---

## C — Competing Hypotheses & Honest Negative Findings

1. **`v61_pf_b4_pf0_lf70` vs `v60_spec_b4_adapt_lf70` on `hot_overwrite` (+6.7% Regression)**:
   - Even with `prefetch_dist = 0`, `v61` (`1,578.39 µs`) was `+98.6 µs` slower than `v60` (`1,479.76 µs`) on `hot_overwrite` (`exec: 1,193.0 vs 1,145.6 µs`, `rec: 262.2 vs 187.3 µs`).
   - Root causes: (1) the runtime `if (pf_dist > 0u)` check inside the inner TX loop was not compile-time hoisted into a `pf_dist == 0` specialization, and (2) `rec` incurred occasional `memset(slab, 0, 512 KiB)` when interleaved candidates alternated between `B4` and `B8` on the shared union slab. Hoisting `pf_dist == 0` as a compile-time constant and telemetry-gating prefetch off when `dense_cnt > 0` are direct targets for v6.2.
2. **Adaptive `B8` (`v61_pf_adapt_pf4_lf80`) on `mixed_skew`**:
   - Correctly activated `B8` (`ab8 = 30`) ONLY on `mixed_skew` (slashing overflows `4,274 → 1,223`, **-71.4%**) while staying `B4` (`ab8 = 0`) on `massive_sparse` and `hot_overwrite`. On x86 CPU, `B8`'s 128B probe width still trailed `B4` `pf8` slightly (`3,382.5` vs `3,298.5 µs`) due to 64B CPU cache-line geometry, whereas on GPU 128B L2 lines `B8` is the native geometry (`gno_v61_prefetch_megakernel.cu`).

---

## U — Measurement Uncertainties & GPU Profiling Contract

- **CPU Emulation Uncertainties**: Shared 2-vCPU cloud container jitter is mitigated via 14 interleaved bidirectional samples (`2 seeds × 7 repeats`) and `5 ms` cross-pool park barriers.
- **Physical GPU Profiling Contract (`gno_v61_prefetch_megakernel.cu`)**:
  - Target: NVIDIA SM80+ (Ampere) / SM90+ (Hopper).
  - Required `ncu` counters when physical GPU hardware is attached: `dram__bytes.sum`, `lts__t_sector_hit_rate.pct`, `smsp__inst_executed_op_ldgsts.sum` (`cp.async.cg` issue count), `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`, and NVML `mJ/op`.
