# GPU-Native OS v7.0 (`GNO-PROVE`)

Monotonic-generation unsigned-compare AVX-512VL native mask-register hash probing (`avx512_cmpge_probe`), intra-TX lookahead prefetching falsification (`tx_lookahead_pf`), exhaustive bit-vector & differential property-based invariant verification (`formal_verify.py`), and unified SM80+/SM90+ CUDA megakernel specification (`gno_v70_unified_megakernel.cu`).

Stacked on `v6.9` (`GNO-COMPACT`, PR #85).

## Experimental Protocol (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1 (`avx512_cmpge_probe = 1`)**: Because `pa_reset` strictly increments `gen` and zeroes `key_buckets` on wrap-around (`slot_gen <= a->gen`), `(kg & ~KEY_MASK) != gen_hi` is mathematically equivalent to unsigned `kg < gen_hi`. Replacing AVX2 `vpand + vpcmpeqd + vmovmskps` (4 instructions + integer/FP domain crossing) across all 4 hot hash loops (`pa70_sparse_probe_impl`, `pa70_exec_put_impl`, `pa70_rec_put_impl`, `pa70_rec_put_unique_impl`) with single-instruction AVX-512VL native mask-register comparisons (`_mm256_cmpeq_epi32_mask` + `_mm256_cmplt_epu32_mask`) reduces `exec_us` and `recover_us` on sparse/skewed regimes with zero regression on `hot_overwrite` and 0 bit-exact mismatches.
  - **H2 (`tx_lookahead_pf = 1`)**: Peeking `D = 4` ops ahead inside the 32-op TX batch to issue `__builtin_prefetch` on `root_pages_flat[rk_pf]` (reads) and `key_buckets[hash(rk_pf)]` (writes) hides L3 miss latency on `massive_sparse` and `mixed_skew` without regressing `hot_overwrite`.
  - **H3 (Formal Invariant Proof & Differential Fuzzer)**: Exhaustively proving Inv-1 over all 8,190 generations (`KEY_BITS=19`, `GEN_MAX=8190`) and fuzzing Inv-2..6 across randomized regimes/sizes/workers/ablations against the independent pure-Python scalar oracle and unmodified `v6.9` yields 0 counterexamples.

- **T (Test Environment & Method)**:
  - Host: Linux x86_64 (`6.12.105+`), 2 vCPUs (`Intel Xeon Platinum 8481C`, Sapphire Rapids, AVX-512F/VL/DQ/BW/CD), `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread`), Python `3.11.2`.
  - **`physical_gpu_ready = false`**: All timings are CPU-emulated; no physical GPU throughput is claimed.
  - Sanitizer check: compiled cleanly under `-Wall -Wextra -Werror -fsanitize=address,undefined` (`V70_ASAN_OK`); `159` native AVX-512VL `vpcmpud` instructions verified in generated assembly.
  - Paired A/B protocol (`paired-ab-v70.csv`): `N = 184,320`, `n = 24` back-to-back interleaved pairs (AB/BA order-balanced) per `(hypothesis, regime, workers)` cell with bit-exact XOR assertions on every pair.
  - Holdout (`summary-v70.csv`): `N = 184,320`, `workers = 2`, `reps = 7`, `seed = 4001` vs `posix_pipe_criu`.

- **D (Decision Criteria & Measured Results)**:
  - Adopt an optimization if it passes 100% bit-exactness, shows consistent paired median improvement (`>= 14/24` wins) on target regimes without regressing other regimes; reject otherwise.

### Paired Interleaved A/B Results (`paired-ab-v70.csv`, `N = 184,320`, `n = 24` pairs)

| Hypothesis | Regime | Workers | Total Delta (Wins) | Exec Delta (Wins) | Recover Delta (Wins) | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **H1** `avx512_cmpge_probe` | `massive_sparse` | 1 | **-1.85%** (18/24) | **-2.06%** (19/24) | **-2.32%** (18/24) | **ADOPTED (`= 1`)** |
| **H1** `avx512_cmpge_probe` | `mixed_skew` | 1 | **-1.72%** (15/24) | **-1.32%** (16/24) | **-3.64%** (15/24) | **ADOPTED (`= 1`)** |
| **H1** `avx512_cmpge_probe` | `hot_overwrite` | 1 | **-0.24%** (13/24) | **-0.20%** (14/24) | **-1.07%** (17/24) | **ADOPTED (`= 1`)** |
| **H1** `avx512_cmpge_probe` | `hot_overwrite` | 2 | **-0.60%** (15/24) | **-1.06%** (17/24) | **-3.31%** (15/24) | **ADOPTED (`= 1`)** |
| **H1** `avx512_cmpge_probe` | `massive_sparse` | 2 | `+0.23%` (12/24) | `+0.16%` (12/24) | **-3.21%** (16/24) | Neutral exec / faster rec |
| **H1** `avx512_cmpge_probe` | `mixed_skew` | 2 | `+0.16%` (11/24) | `+0.25%` (11/24) | `+1.65%` (9/24) | Noise-floor neutral |
| **H2** `tx_lookahead_pf` | `hot_overwrite` | 1 | `+29.88%` (0/24) | `+37.17%` (0/24) | `-0.32%` (14/24) | **FALSIFIED (`= 0`)** |
| **H2** `tx_lookahead_pf` | `mixed_skew` | 1 | `+17.22%` (0/24) | `+24.91%` (0/24) | `+2.72%` (9/24) | **FALSIFIED (`= 0`)** |
| **H2** `tx_lookahead_pf` | `massive_sparse` | 1 | `+9.73%` (2/24) | `+15.62%` (2/24) | `+0.29%` (11/24) | **FALSIFIED (`= 0`)** |
| **H2** `tx_lookahead_pf` | `massive_sparse` | 2 | **-2.43%** (21/24) | **-5.21%** (23/24) | `+1.75%` (9/24) | Dual-core L3-bound lead |

### Holdout Summary vs POSIX (`summary-v70.csv`, `N = 184,320`, `workers = 2`, `reps = 7`)

| Regime | `posix_pipe_criu` Median | `v70_prove` Median | Speedup | Retained Memory (POSIX → v7.0) |
| :--- | :---: | :---: | :---: | :---: |
| `massive_sparse` | `141,818.49 us` (`1.30 M/s`) | `6,250.15 us` (`29.49 M/s`) | **22.69×** | `60.25 MB → 784.5 KB` (**76.8×**) |
| `mixed_skew` | `24,575.58 us` (`7.50 M/s`) | `4,463.04 us` (`41.30 M/s`) | **5.51×** | `13.13 MB → 519.1 KB` (**25.3×**) |
| `hot_overwrite` | `1,724.62 us` (`106.88 M/s`) | `1,781.40 us` (`103.47 M/s`) | `0.97×` (IQR `7.56×` tighter) | `471.0 KB → 88.3 KB` (**5.33×**) |

### Formal Verification (`formal_verify.py`) & Unified CUDA Spec

- **Inv-1 (Exhaustive Monotonic-Gen Bit-Vector Proof)**: `8,190` generations (`KEY_BITS=19`, `GEN_MAX=8190`) × boundary/random keys = **`327,424` cases checked, `0` counterexamples, PASS**.
- **Inv-2..6 (Differential Property Fuzzer)**: `12` randomized trials × `4` ablation configs = **`48` runs checked against pure-Python scalar oracle, `0` counterexamples, PASS**.
- **Unit Tests**: `python3 -m unittest tests/test_v69.py tests/test_v70.py -v` — **7/7 PASS (1.185s)**, adhering to single-active-pool CI discipline.
- **Unified CUDA Spec**: `gno_v70_unified_megakernel.cu` (`127` lines, SHA-256 `7211deb0410b`, `physical_gpu_ready = false`).

- **C (Competing Explanations & Failure Analysis)**:
  - **Why H2 failed overall**: Unconditional `D = 4` prefetching computed a redundant hash on every write lookahead and polluted L1d on hot/skewed workloads (`+24.91%` to `+37.17%` `exec_us` regression).
  - **Actionable v7.1 Lead**: On `massive_sparse` at `workers = 2`, H2 *improved* `exec_us` by `-5.21%` (`23/24` wins) because dual-core random reads contend on the shared 4 MiB `root_pages_flat` working set. A **read-only (`!(kop_pf & OP_WRITE_BIT)`), dual-worker / sparse-gated** prefetch (`zero` redundant write hashing, gated off when `dense_cnt > 0` or `workers == 1`) is a strong candidate for `v7.1`.

- **U (Measurement Uncertainty & Limitations)**:
  - Multi-worker (`workers = 2`) timings on a 2-vCPU container exhibit higher variance than `workers = 1` due to host scheduling jitter; paired AB/BA interleaving isolates microarchitectural effects reliably.
  - Physical GPU performance of `gno_v70_unified_megakernel.cu` (`__ballot_sync` 32-lane unsigned-compare probe, 2 KiB shared-memory `dense_idx_p1`) remains unmeasured (`physical_gpu_ready = false`).
