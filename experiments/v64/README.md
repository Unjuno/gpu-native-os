# GPU-Native OS v6.4 (`GNO-UNI-LAZY-POOL`) — Pattern-5 IPC Superinstruction Fusion, Controlled 2×2 Lazy-SIMD Ablation & Persistent Spin-Wait Worker Pool

## H — Hypotheses (Directly Targeting v6.3's Two Negative Findings)

In v6.3 ([PR #40](https://github.com/Unjuno/gpu-native-os/pull/40)), two honest negative findings emerged:
1. Eager AVX-512DQ 8-wide `splitmix64` in `IPC_RECV` regressed dense `ipc_pipe` by 3% (`0.97×`).
2. Per-call `pthread_create` + `malloc`/`free` inside the timed window regressed 8-actor 2-worker scaling (`0.93×–0.95×` vs 1 worker).

v6.4 formulates three falsifiable hypotheses:
- **H1a (Lazy-Miss-Gated AVX-512DQ `splitmix64` in `IPC_RECV`)**: Gating `splitmix64_avx512(vk)` on `miss_mask != 0` (`use_lazy_vec_ipc=1`) eliminates v6.3's dense `ipc_pipe` regression vs scalar `IPC_RECV` (`v63_base`).
- **H1b (Pattern-5 `GNO_SOP_IPC_PUT_SEND_RECV` Superinstruction Fusion)**: Fusing `MOVI rA,k + MOVI rB,v + KV_PUT + IPC_SEND + IPC_RECV` (5 insns → 1, with direct zero-ring fast path when the ring is empty and no intervening `CAP_REVOKE` exists) speeds up `ipc_pipe` and `mixed_os` by **`> 1.20×`** over `v63_base` with `0` bit mismatches against the independent Python scalar oracle.
- **H2 (Persistent Spin-Wait `pthread` Worker Pool + Pre-Compiled Zero-Malloc Actor Programs)**: Moving program generation, fusion compilation, and `pthread` worker creation outside the timed execution window flips 8-actor 2-worker execution (`v64_8a_2w`) from v6.3's regression (`0.93×–0.95×`) to a **`> 1.25×`** speedup over `v64_8a_1w` on the 2-vCPU Xeon container with `0` cross-worker mismatches and `0` hot allocations.

## T — Test Setup & Reproducibility

- **Hardware / OS**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online vCPUs, `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`), Linux container.
- **GPU Status**: `physical_gpu_ready = false` (CPU-only container; no physical GPU timings are claimed or fabricated).
- **Compiler & Flags**: `gcc -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fPIC -shared` (runtime), plus `gcc -O2 ... -fsanitize=address,undefined` static/sanitizer verification (exit `0`).
- **Methodology**:
  - **Part 1 (Single-Actor 2×2 Factorial Ablation)**: `n_ops = 32,768`, `E = 8` epochs, `2 seeds (4401, 4402) × 7 interleaved repeats = 14 samples/candidate` across all 5 OS workloads (`tx_kv`, `ipc_pipe`, `fb_render`, `tensor_svc`, `mixed_os`), comparing `posix_emu`, `v63_base (lazy=0, fused=0)`, `v64_lazy_ipc (lazy=1, fused=0)`, `v64_ipc_fused (lazy=1, fused=1)`, and `v64_fused_opt (lazy=0, fused=1)`.
  - **Part 2 (8-Actor Persistent Pool Scaling)**: `num_actors = 8`, `n_ops = 65,536` total (`8,192` ops/actor), `E = 8`, `14 samples/candidate` across `tx_kv`, `ipc_pipe`, `tensor_svc`, `mixed_os`, comparing `posix_8a_1w`, `v64_8a_1w`, and `v64_8a_2w` (using the empirically winning `lazy=0, fused=1` config).
- **Reproduce**:
  ```bash
  PYTHONPATH=. python3 -m unittest tests/test_v61.py tests/test_v62.py tests/test_v63.py tests/test_v64.py -v
  PYTHONPATH=. python3 -m experiments.v64.experiment
  ```

## D — Data & Verification Results

- **Equivalence & Memory Safety**:
  - Cross-candidate bit-exact check: **`0 / 518` mismatches** across all workloads, seeds, repeats, and worker counts.
  - Independent pure-Python scalar & 8-actor oracle check: **`0 / 9` mismatches**.
  - Property-based randomized differential fuzzing (`tests/test_v64.py`): **40 / 40 random programs** (including Pattern-5 `IPC_PUT_SEND_RECV`, non-empty ring fallback, TX aborts, and live `CAP_REVOKE`) bit-exact PASS; **10 / 10** cumulative unit tests (`v6.1`–`v6.4`) PASS.
  - Zero-copy & zero-alloc invariants: `hot_alloc_calls = 0`, `ipc_payload_copied_bytes = 0` on all native modes.
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v64.csv`: `561df3da439f` (`518` rows)
  - `v64_kernel.c`: `160c1b801974`

### Part 1: Single-Actor 2×2 Ablation (`n_ops = 32,768`, `E = 8`, 14 samples/cand)

| Workload | Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs v6.3 | Insns (Fused/Orig) |
|---|---|---:|---:|---:|---:|---:|---:|
| `tx_kv` | `posix_emu` | 1,117.0 | 1,222.9 | 1,329.3 | 1.00× | 0.44× | 139,283 / 139,283 (-0.0%) |
| `tx_kv` | `v63_base` | 493.6 | 521.2 | 600.7 | 2.26× | 1.00× | 40,979 / 139,283 (-70.6%) |
| `tx_kv` | `v64_fused_opt` | 498.3 | 518.1 | 528.7 | 2.24× | 0.99× | 40,979 / 139,283 (-70.6%) |
| `ipc_pipe` | `posix_emu` | 10,597.3 | 10,845.4 | 11,106.8 | 1.00× | 0.56× | 163,860 / 163,860 (-0.0%) |
| `ipc_pipe` | `v63_base` | 5,909.9 | 5,987.4 | 6,633.7 | 1.79× | 1.00× | 163,860 / 163,860 (-0.0%) |
| `ipc_pipe` | `v64_lazy_ipc` | 6,363.0 | 6,422.1 | 6,458.8 | 1.67× | **0.93×** | 163,860 / 163,860 (-0.0%) |
| `ipc_pipe` | `v64_ipc_fused` | 4,469.9 | 4,596.0 | 5,795.0 | 2.37× | 1.32× | 32,792 / 163,860 (-80.0%) |
| `ipc_pipe` | **`v64_fused_opt`** | **4,106.6** | **4,232.7** | **4,527.6** | **2.58×** | **1.44×** | **32,792 / 163,860 (-80.0%)** |
| `fb_render` | `posix_emu` | 383.1 | 417.9 | 418.5 | 1.00× | 0.18× | 98,323 / 98,323 (-0.0%) |
| `fb_render` | `v63_base` | 69.4 | 85.2 | 95.3 | 5.52× | 1.00× | 32,787 / 98,323 (-66.7%) |
| `fb_render` | **`v64_fused_opt`** | **68.8** | **69.3** | **77.4** | **5.57×** | **1.01×** | **32,787 / 98,323 (-66.7%)** |
| `tensor_svc` | `posix_emu` | 1,637.3 | 1,666.9 | 1,671.5 | 1.00× | 0.20× | 98,323 / 98,323 (-0.0%) |
| `tensor_svc` | `v63_base` | 323.9 | 351.8 | 367.5 | 5.06× | 1.00× | 32,787 / 98,323 (-66.7%) |
| `tensor_svc` | **`v64_fused_opt`** | **315.0** | **331.7** | **481.6** | **5.20×** | **1.03×** | **32,787 / 98,323 (-66.7%)** |
| `mixed_os` | `posix_emu` | 4,051.6 | 4,418.9 | 4,949.0 | 1.00× | 0.51× | 126,995 / 126,995 (-0.0%) |
| `mixed_os` | `v63_base` | 2,078.4 | 2,123.8 | 2,125.3 | 1.95× | 1.00× | 69,651 / 126,995 (-45.2%) |
| `mixed_os` | `v64_lazy_ipc` | 2,145.9 | 2,191.0 | 2,283.5 | 1.89× | **0.97×** | 69,651 / 126,995 (-45.2%) |
| `mixed_os` | `v64_ipc_fused` | 1,629.2 | 1,819.6 | 1,861.7 | 2.49× | 1.28× | 36,883 / 126,995 (-71.0%) |
| `mixed_os` | **`v64_fused_opt`** | **1,579.4** | **1,599.7** | **1,602.8** | **2.57×** | **1.32×** | **36,883 / 126,995 (-71.0%)** |

### Part 2: 8-Actor Persistent Pool Scaling (`n_ops = 65,536` total, `E = 8`, 14 samples/cand)

| Workload (8 Actors) | Candidate | P50 (µs) | P95 (µs) | P99 (µs) | vs POSIX | vs 1W | M-insns/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `tx_kv` | `posix_8a_1w` | 2,795.9 | 2,863.0 | 2,902.6 | 1.00× | 0.40× | 99.7 |
| `tx_kv` | `v64_8a_1w` | 1,106.2 | 1,153.4 | 1,166.7 | 2.53× | 1.00× | 251.9 |
| `tx_kv` | **`v64_8a_2w`** | **656.3** | **780.8** | **831.0** | **4.26×** | **1.69×** | **424.7** |
| `ipc_pipe` | `posix_8a_1w` | 24,247.1 | 24,571.2 | 24,685.4 | 1.00× | 0.40× | 13.5 |
| `ipc_pipe` | `v64_8a_1w` | 9,726.5 | 9,787.8 | 9,836.7 | 2.49× | 1.00× | 33.7 |
| `ipc_pipe` | **`v64_8a_2w`** | **5,028.8** | **5,236.3** | **7,150.6** | **4.82×** | **1.93×** | **65.2** |
| `tensor_svc` | `posix_8a_1w` | 3,507.4 | 3,600.0 | 3,681.4 | 1.00× | 0.20× | 56.1 |
| `tensor_svc` | `v64_8a_1w` | 697.6 | 723.8 | 775.3 | 5.03× | 1.00× | 282.1 |
| `tensor_svc` | **`v64_8a_2w`** | **463.1** | **561.1** | **675.3** | **7.57×** | **1.51×** | **424.9** |
| `mixed_os` | `posix_8a_1w` | 9,218.1 | 9,474.5 | 10,013.5 | 1.00× | 0.37× | 27.6 |
| `mixed_os` | `v64_8a_1w` | 3,417.9 | 3,461.7 | 3,952.0 | 2.70× | 1.00× | 74.3 |
| `mixed_os` | **`v64_8a_2w`** | **1,852.5** | **2,116.0** | **2,554.5** | **4.98×** | **1.85×** | **137.2** |

## C — Conclusions

1. **H1a — FALSIFIED (Honest Negative Finding)**: Even with `lazy_vdef_skipped = 40,051` on `ipc_pipe` and `3,761` on `mixed_os`, `v64_lazy_ipc` (`use_lazy_vec_ipc=1, use_ipc_fusion=0`) still trailed `v63_base` (`0.93×` on `ipc_pipe`, `0.97×` on `mixed_os`). The 2×2 ablation isolates the root cause: on CPU, assembling 8 scalar `kv_get64` lookups into a stack array and running 512-bit ZMM load/store + mask ops in `IPC_RECV` costs more than a tight scalar loop with L1 `key_present_bm`. Consequently, `use_lazy_vec_ipc=0` is kept as the optimal CPU default.
2. **H1b — PASSED**: Pattern-5 `GNO_SOP_IPC_PUT_SEND_RECV` superinstruction fusion (`v64_fused_opt`) cut `ipc_pipe` instructions by `-80.0%` (`32,792 / 163,860`) and `mixed_os` by `-71.0%`, accelerating `ipc_pipe` to **`4,106.6 µs`** (**`1.44×`** v6.3, **`2.58×`** POSIX) and `mixed_os` to **`1,579.4 µs`** (**`1.32×`** v6.3, **`2.57×`** POSIX), with `0` bit mismatches.
3. **H2 — PASSED**: Replacing per-call `pthread_create` + `malloc`/`free` with a persistent spin-wait `pthread` pool and pre-compiled actor buffers flipped 8-actor 2-worker scaling from `0.93×–0.95×` (v6.3) to **`1.51×–1.93×`** vs 1 worker (**`4.26×–7.57×`** vs POSIX), reaching **`424.9 M-insns/s`** (`tensor_svc`) and **96.5% 2-core efficiency** on `ipc_pipe` (`1.93×`).

## U — Unresolved & Next Cycle

- **Physical GPU Validation**: `physical_gpu_ready = false` in this container; CUDA (`gno_v61_uni_megakernel.cu`) and WebGPU WGSL (`gno_v61_uni_kernel.wgsl`) backends should be extended with Pattern-5 `GNO_SOP_IPC_PUT_SEND_RECV` and benchmarked on physical SM70+/SM90+ hardware when available.
- **Cross-Actor Zero-Copy IPC Channel**: v6.4's 8-actor pool shards actors onto disjoint slabs (zero cross-actor contention); next cycle (v6.5) should introduce lock-free cross-actor capability-checked IPC queues with cross-slab epoch barriers to measure true inter-actor communication overhead vs POSIX pipes/futexes.
