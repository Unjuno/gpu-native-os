# GPU-Native OS v6.3 (`GNO-UNI-SUPER`): Peephole Superinstruction Fusion, AVX-512DQ 8-Wide IPC Hashing, Multi-Worker Actor Scaling & Property-Based Fuzz Verification

## H — Falsifiable Hypotheses
1. **H1 (Peephole Superinstruction Fusion `v63_super`)**: Lowering 3–4 instruction `GNO-ISA v2` idioms (`KV_PUT_MIX`, `KV_GET_MIX`, `FB_PLOT_IMM`, `TENSOR_MAC_IMM`) into 16B fused superinstructions reduces dynamic dispatched instructions by `>= 45%` and accelerates `tx_kv`, `fb_render`, `tensor_svc`, and `mixed_os` by `>= 1.07×` over v6.2 with `0` mismatches against the independent pure-Python oracle (including 40 randomized property-based fuzz programs).
2. **H2 (AVX-512DQ 8-Wide Exact 64-Bit `splitmix64` in `IPC_RECV` `v63_vec_ipc`)**: Vectorizing `splitmix64` across 8 lanes (`_mm512_mullo_epi64`) reduces `ipc_us` on `ipc_pipe` and `mixed_os` over scalar `v62_base`.
3. **H3 (Sharded 2-Worker Multi-Actor Execution `v63_8a_2w`)**: Partitioning 8 independent actors across 2 `pthread` workers with disjoint `UniSlab63` shards improves wall-clock throughput over 1 worker (`v63_8a_1w`) on the 2-vCPU container.

## T — Testbed, Protocol & Verification
- **Hardware / Toolchain**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 virtualized vCPUs, AVX-512F/DQ/BW/VL), `gcc` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`), Python `3.11.2`, **`physical_gpu_ready = false`**.
- **Safety, Equivalence & Fuzzing**:
  - ASan + UBSan compile check (`-Wall -Wextra -Werror -fsanitize=address,undefined`): exit `0`.
  - Cross-candidate bit-exactness: **`0 / 448` mismatches**.
  - Independent pure-Python scalar & multi-actor oracle: **`0 / 9` mismatches**.
  - **Property-Based Differential Fuzzing (`tests/test_v63.py`)**: **`40 / 40` randomized `GNO-ISA v2` programs PASS** (covering 64-bit modular overflow edge cases, random `TX_ABORT` rollbacks, `CAP_REVOKE`, 16-word AVX-512 IPC slices, and fusible superinstruction idioms; `0` counterexamples).
  - Unit tests (`tests/test_v61.py` + `tests/test_v62.py` + `tests/test_v63.py`): **`7 / 7` PASS**.
- **Artifact Checksums (SHA-256 prefix)**:
  - `measurements-v63.csv`: `a84f288e923b` (`448` rows)
  - `v63_kernel.c`: `a3a337595acc`

## D — Data & Pass/Fail Outcomes (`E = 8`, 14 interleaved samples/cand)

### Part 1: Single-Actor Ablation (`n_ops = 32,768`)
| Workload | `posix_emu` P50 (µs) | `v62_base` P50 (µs) | `v63_vec_ipc` P50 (µs) | **`v63_super`** P50 (P95 / P99) | Speedup vs POSIX / v6.2 | Dynamic Insns Reduction |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `tx_kv` | 1,218.6 | 705.4 | 704.9 | **588.2** (647.6 / 652.7) | **2.07× / 1.20×** | `139,283 → 40,979` (**`-70.6%`**) |
| `ipc_pipe` | 11,054.2 | **6,854.0** | 7,067.0 | 7,076.1 (7,172.3 / 7,401.9) | 1.56× / 0.97× | `163,860 → 163,860` (`0.0%`) |
| `fb_render` | 442.7 | 126.0 | 157.0 | **90.2** (107.0 / 123.4) | **4.91× / 1.40×** | `98,323 → 32,787` (**`-66.7%`**) |
| `tensor_svc` | 1,886.5 | 560.8 | 567.4 | **441.6** (547.7 / 560.2) | **4.27× / 1.27×** | `98,323 → 32,787` (**`-66.7%`**) |
| `mixed_os` | 4,391.5 | 2,491.4 | 2,419.3 | **2,319.5** (2,394.1 / 2,410.9) | **1.89× / 1.07×** | `126,995 → 69,651` (**`-45.2%`**) |

### Part 2: 8-Actor Multi-Actor Scaling (`n_ops = 65,536` total, `8,192` ops/actor)
| Workload (8 Actors) | `posix_8a_1w` P50 (µs) | **`v63_8a_1w`** P50 (µs, M-insns/s) | `v63_8a_2w` P50 (µs, M-insns/s) | 1W vs POSIX | 2W vs 1W |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `tx_kv` | 4,011.0 | **1,966.4** (141.7) | 2,122.8 (131.3) | **2.04×** | 0.93× (FAIL) |
| `ipc_pipe` | 27,253.1 | **16,654.1** (19.7) | 17,443.0 (18.8) | **1.64×** | 0.95× (FAIL) |
| `tensor_svc` | 4,723.4 | **1,507.3** (130.5) | 1,603.4 (122.7) | **3.13×** | 0.94× (FAIL) |
| `mixed_os` | 10,874.5 | **5,575.0** (45.6) | 5,840.5 (43.5) | **1.95×** | 0.95× (FAIL) |

### Hypothesis Verdicts
- **H1 (Peephole Superinstruction Fusion)**: **DECISIVE PASS**. Cut dynamic dispatches by `45.2%–70.6%` and beat v6.2 across every fusible workload (`1.40×` on `fb_render` = `4.91×` POSIX; `1.27×` on `tensor_svc` = `4.27×` POSIX; `1.20×` on `tx_kv` = `2.07×` POSIX; `1.07×` on `mixed_os` = `1.89×` POSIX) with `0` mismatches across `448` runs + `40` fuzz programs.
- **H2 (AVX-512DQ 8-Wide `splitmix64` in `IPC_RECV`)**: **PARTIAL / FALSIFIED ON DENSE `ipc_pipe`**. Improved sparse `mixed_os` (`ipc_us`: `1,368.3 → 1,268.5 µs`, `-7.3%`), but regressed `3%` on dense `ipc_pipe` (`4,522.2 → 4,590.4 µs`).
- **H3 (2-Worker Multi-Actor `pthread` Scaling)**: **FALSIFIED IN 2-vCPU CONTAINER**. `v63_8a_2w` trailed `v63_8a_1w` by `5%–7%` across all 4 workloads despite `0` lock contention inside actor execution.

## C — Competing Hypotheses & Root Causes of Negative Findings
1. **Why `v63_vec_ipc` Regressed on Dense `ipc_pipe`**:
   - In `ipc_pipe` (`n_ops = 32,768` over `4,096` keys), `>95%` of slice keys are already present in the arena. Computing `vdef = splitmix64_avx512(vk)` eagerly for all 8 lanes wastes vector work that gets overwritten by `kv_get63`, plus adds stack spill/reload latency for `vals[8]` and `ks[8]`.
   - **Next pivot (v6.4)**: Compute `vmac` via AVX-512DQ unconditionally, but compute `vdef` **lazily** only when an 8-bit `absent_mask != 0`, and add a fusible `IPC_PUT_SEND_RECV` superinstruction for `ipc_pipe`.
2. **Why `v63_8a_2w` Trailed `v63_8a_1w` (`0.93×–0.95×`)**:
   - Inside `worker_entry63`, each actor called `malloc`/`free` (`compile_workload_program63` + `lower_to_fused`) and `pthread_create`/`pthread_join` ran per bench call; additionally, container CPU quota / SMT sharing + `2×` L2 slab footprint caused cache/port contention.
   - **Next pivot (v6.4)**: Persistent spin-wait worker pool (zero `pthread_create` per call) + pre-compiled zero-malloc fused program buffers, benchmarked with explicit `taskset` / CPU-quota verification.

## U — Uncertainties & Unmeasured Metrics
- **`physical_gpu_ready = false`**: All timings are CPU-only C11 (`AVX-512F/DQ`) emulations in a 2-vCPU container with unfixed clock frequency.
- Physical GPU metrics (warp occupancy, HBM bandwidth, L2 atomic traffic, energy J/op) remain unmeasured until profiled on physical CUDA (`ncu`) or WebGPU (`timestamp-query`) hardware.
