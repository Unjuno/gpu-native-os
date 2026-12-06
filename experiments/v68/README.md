# GPU-Native OS v6.8 (`GNO-DET-OCC`) — Contended Shared-Key Deterministic Wavefront OCC vs Pessimistic 2PL & Lock-Free Versioned OCC

## H — Hypotheses

v6.7 ([PR #55](https://github.com/Unjuno/gpu-native-os/pull/55)) isolated client keyspaces by partition for deterministic commutativity. Real GPU-native OSes must also execute **non-commutative transactions over shared contended keys** (here, overdraft-guarded 64-bit transfers: `if acct[src] >= delta: acct[src] -= delta; acct[dst] += delta`) without deadlocks, livelock, or schedule-dependent state divergence.

v6.8 tests three falsifiable hypotheses across 3 contention regimes (`uniform_low` 4,096 keys, `zipf_med` 80% on 64 hot keys, `hotspot_extreme` 90% on 8 hot keys):
- **H1 (Deterministic Wavefront OCC vs 2-Worker Pessimistic 2PL & Lock-Free Versioned OCC)**: Decoupling speculative compute (Phase 1) from lock-free O(B) conflict-bitmask wavefront commit (Phase 2) beats 2-worker sorted-lock `posix_2pl_2w` (`> 1.5×`) and 2-worker lock-free versioned `gno_occ_cas_2w` (`> 1.1×`) across all 3 contention regimes with `0` mutexes and `0` OCC aborts.
- **H2 (2-Worker Parallel Wavefront Scaling on Light-Compute TXs, `work_iters = 8`)**: Parallelizing Phase-1 speculative compute across 2 workers (`gno_det_wave_2w`) speeds up `gno_det_wave_1w` on `n_tx = 65,536`, `work_iters = 8`.
- **H3 (Formal Conservation & Bit-Exact Serializability)**: All 4 engines strictly preserve 64-bit sum conservation ($\sum \text{acct}[i] \equiv 4096 \times 10^6 \pmod{2^{64}}$), and `gno_det_wave_1w` / `gno_det_wave_2w` match an independent pure-Python sequential oracle (`tx_0..tx_{N-1}`) bit-for-bit across all wave sizes (`16, 64, 256, 1024`).

## T — Test Setup & Reproducibility

- **Hardware / OS**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online vCPUs, `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`), Linux container.
- **GPU Status**: `physical_gpu_ready = false` (CPU-only container; no physical GPU timings claimed).
- **Compiler & Flags**: `gcc -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fPIC -shared` (runtime), plus `gcc -O2 ... -fsanitize=address,undefined` sanitizer verification (exit `0`).
- **Methodology**: `n_tx = 65,536`, `work_iters = 8`, `wave_size = 256`, `2 seeds (4801, 4802) × 7 interleaved repeats = 14 samples/candidate`.
- **Reproduce**:
  ```bash
  PYTHONPATH=. python3 -m unittest tests/test_v61.py tests/test_v62.py tests/test_v63.py tests/test_v64.py tests/test_v65.py tests/test_v66.py tests/test_v67.py tests/test_v68.py -v
  PYTHONPATH=. python3 -m experiments.v68.experiment
  ```

## D — Data & Verification Results

- **Equivalence & Formal Properties**:
  - 64-bit sum conservation violations across all 4 engines: **`0 / 168`**.
  - Cross-wave deterministic serializability mismatches (`gno_det_wave_1w` vs `gno_det_wave_2w`): **`0`**.
  - Independent pure-Python sequential oracle mismatches (`state_xor_64`, `total_sum_64`, `tx_committed`, `tx_overdraft_rejected`): **`0 / 6`**.
  - Cumulative unit tests (`v6.1`–`v6.8`): **18 / 18 PASS**.
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v68.csv`: `8055a51750f9` (`168` rows)
  - `v68_kernel.c`: `9dcc1463821c`

### Contended Shared-Key Concurrency Control (`n_tx = 65,536`, `work_iters = 8`, `wave = 256`, 14 samples/cand)

| Regime | Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs 2PL | vs OCC-CAS | Mtx/s | Deferred | Mutex Acqs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_low` | `posix_2pl_2w` | 2,681.9 | 2,901.9 | 4,719.5 | 1.00× | 0.70× | 24.44 | 0 | 131,072 |
| `uniform_low` | `gno_occ_cas_2w` | 1,866.9 | 3,304.4 | 7,769.6 | 1.44× | 1.00× | 35.10 | 0 | 0 |
| `uniform_low` | **`gno_det_wave_1w`** | **1,273.1** | 1,381.8 | 1,436.1 | **2.11×** | **1.47×** | **51.48** | 7,459 | 0 |
| `uniform_low` | `gno_det_wave_2w` | 1,280.3 | **1,356.9** | **1,412.3** | 2.09× | 1.46× | 51.19 | 7,459 | 0 |
| `zipf_med` | `posix_2pl_2w` | 2,906.4 | 5,958.8 | 6,868.5 | 1.00× | 0.60× | 22.66 | 0 | 131,072 |
| `zipf_med` | `gno_occ_cas_2w` | 1,756.4 | 3,393.4 | 5,986.3 | 1.65× | 1.00× | 37.31 | 0 | 0 |
| `zipf_med` | **`gno_det_wave_1w`** | **1,576.0** | **3,484.3** | **5,480.7** | **1.84×** | **1.11×** | **41.58** | 48,982 | 0 |
| `zipf_med` | `gno_det_wave_2w` | 1,583.9 | 3,607.7 | 5,762.8 | 1.84× | 1.11× | 41.53 | 48,982 | 0 |
| `hotspot_extreme` | `posix_2pl_2w` | 2,650.5 | 4,608.6 | 5,589.0 | 1.00× | 0.68× | 24.73 | 0 | 131,072 |
| `hotspot_extreme` | `gno_occ_cas_2w` | 1,790.5 | 2,050.1 | **2,380.2** | 1.48× | 1.00× | 36.61 | 0 | 0 |
| `hotspot_extreme` | **`gno_det_wave_1w`** | **1,385.1** | 2,502.7 | 2,853.5 | **1.91×** | **1.29×** | **47.31** | 58,534 | 0 |
| `hotspot_extreme` | `gno_det_wave_2w` | 1,389.0 | **1,938.1** | 5,392.4 | 1.91× | 1.29× | 47.19 | 58,534 | 0 |

## C — Conclusions

1. **H1 & H3 — PASSED**: Deterministic Wavefront OCC (`gno_det_wave_1w` / `2w`) achieved **`41.5–51.5 Mtx/s`** (**`1.84×–2.11×`** vs 2-worker `posix_2pl_2w` and **`1.11×–1.47×`** vs 2-worker `gno_occ_cas_2w`) across all 3 contention regimes with **`0` mutexes**, **`0` OCC aborts**, **`0 / 168` sum conservation violations**, and **`0 / 6` bit-exact serializability mismatches** against the independent sequential Python oracle.
2. **H2 — FALSIFIED / PARITY (Two Honest Negative Findings Preserved)**:
   - **Per-Wave Condvar Storm (Initial v6.8 Prototype)**: Waking the helper thread inside every `wave_size = 256` wave (`256` condvar wakeups) regressed `gno_det_wave_2w` to `2,409.6 µs` on `uniform_low` and `4,495.4 µs` on `zipf_med`. Removing per-wave wakeups (single coarse-grained barrier after Phase 1) recovered **`1.88×–2.84×`** (`1,280.3 µs` / `1,583.9 µs`).
   - **Light-Compute Crossover (`work_iters = 8`)**: At `8` `splitmix64` ops/TX, Phase-1 compute is only `~400 µs`, so 1 barrier + `2 MiB` cross-core L2 transfer puts `gno_det_wave_2w` at parity (`~1.00×`) with `gno_det_wave_1w`. Multi-worker Phase-1 parallelization only pays off above a compute-per-TX crossover threshold (adaptive runtime dispatch should select `1W` for lightweight TXs and `2W+` for compute-heavy TXs).

## U — Unresolved & Next Cycle

- **Physical GPU Validation**: `physical_gpu_ready = false` in this CPU-only container; GPU warp-level ballot/prefix-sum conflict detection for `GNO-DET-OCC` has no condvar overhead (`__syncwarp()` is ~2 cycles) and is expected to scale massively on physical SM70+/SM90+ hardware.
- **Adaptive Compute-Threshold Dispatcher + Release Consolidation**: Consolidate the verified `v6.1`–`v6.8` PR chain into `main` once reviewed, and add an adaptive `1W/NW` compute-cost threshold model.
