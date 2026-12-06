# v7.2 (`GNO-DYNAMIC-PARTITION`): Spatial Warp Partitioning vs. Fine-Grained Atomic Queue vs. Batched Work-Stealing

## H — Falsifiable Hypotheses
- **H1 (Contention vs. Load-Balance Trade-Off & Batch Sweet Spot)**: Comparing `static_spatial` (0 atomics, rigid 4+4 ASID split), `atomic_fine_b1` (shared `batch=1` atomic cursor), and `dyn_steal` (`B=16, 64` local spatial partition + batched cross-partition work-stealing) across uniform, skewed-elephant, and micro-task storm regimes exposes both (a) severe atomic cache-line contention collapse in `atomic_fine_b1` on short tasks and (b) rigid imbalance collapse in `static_spatial` on skewed ASIDs, while `dyn_steal_b64` achieves balanced `50/50` execution with `> 60×` fewer atomic RMWs.
- **H2 (Exact Task Conservation, 8-ASID Oracle, 3-Mutant Kill & Physical GPU Probe)**: SymPy proves exact task-count conservation and disjoint batch ranges; pure-Python 8-ASID oracle verifies `0` mismatches and `0` lost/duplicate tasks; 3-mutant kill suite achieves `3 / 3` kills; self-detecting GPU probe (`detect_physical_gpu()`) honestly reports `physical_gpu_ready = false` when `nvcc`/GPU is absent.

## T — Testbed, Toolchain & Protocol
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 cores), **`physical_gpu_ready = false`** (`nvcc = false`, `device = none`; CPU-emulated timings only).
- **Toolchain**: `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Werror -pthread`, plus standalone `-fsanitize=address,undefined`), `Python 3.11.2`, `numpy`, `sympy` (optional fallback; zero `scipy`).
- **Regimes**: `uniform_8asid` (8×1024, `iters=64`), `skewed_2elephant_6mouse` (2×3840 + 6 mouse, `iters=64`), `micro_task_storm` (2×4096 + 6×64, `iters=4`), 2 seeds × 6 repeats = 12 samples/cell (180 runs).

## D — Verification & Acceptance Criteria
- **SymPy Proofs**: `2 / 2` PASS (`partition_sum_conservation`, `steal_range_disjointness`).
- **Pure-Python 8-ASID Oracle**: `0 / 5` mismatches; cross-scheduler benchmark `0 / 180` mismatches, `0` lost/duplicate tasks.
- **3-Mutant Kill Suite**: `3 / 3` killed (`MUTANT_DOUBLE_STEAL`, `MUTANT_DROP_TAIL`, `MUTANT_BAD_ASID_OFFSET`).
- **ASan + UBSan**: `4 / 4` schedulers PASS (`0` errors); `tests/test_v72_dyn_partition.py` `2 / 2` PASS (`1.374s`).

## C — Results (`micro_task_storm` Contention Collapse & Batch Sweet Spot)
| Regime / Scheduler | P50 (µs) | P95 (µs) | Speedup vs `seq_1t` | Atomics | Stolen / `w0:w1` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`micro_task_storm`** — `seq_1t` | 41.14 | 44.73 | 1.00× | 0 | 0 / `8576:0` |
| `micro_task_storm` — `static_spatial` | 41.17 | 4124.43 | 1.00× | 0 | 0 / `8320:256` |
| `micro_task_storm` — `atomic_fine_b1` | **3522.57** | 6855.62 | **0.01× (85.6× slower!)** | 8,578 | 0 / `7403:1172` |
| `micro_task_storm` — `dyn_steal_b16` | 49.76 | 54.44 | 0.83× | 540 | 4,000 / `4320:4256` |
| **`micro_task_storm` — `dyn_steal_b64`** | **28.45** | **28.80** | **1.45× (`123.8×` vs `b1`)** | **138** | **4,032 / `4288:4288`** |

- **Key Finding**: On `micro_task_storm`, fine-grained shared atomics (`atomic_fine_b1`) suffer an **85.6× catastrophic slowdown** (`3,522.57 µs` vs `41.14 µs`), and `static_spatial` stalls at `1.00×` (`8320:256` imbalance). Dynamic batched work-stealing at `B=64` (`dyn_steal_b64`) achieves **exact `4288:4288` balance**, slashes atomics by **`62.2×`** (`8,578 -> 138`), and delivers **`1.45×`** vs `1T` (**`123.8×`** vs `atomic_fine_b1`) with razor-tight P95 (`28.80 µs`).

## U — Uncertainties & Artifact Checksums
- On multi-millisecond runs (`uniform_8asid`, `skewed_2elephant_6mouse`, `~4–5 ms`), 2-core container CFS scheduler preemption introduces `~2–5 ms` variance (`P95` up to `10 ms`), whereas sub-millisecond `micro_task_storm` (`28.45 µs`) fits cleanly inside a single quantum (`P95 = 28.80 µs`).
- `physical_gpu_ready = false`; CUDA kernel `gno_v72_dyn_partition.cu` (SHA-256 `542f0af7fc3f`) awaits physical GPU profiling. `measurements_summary-v72.csv` SHA-256: `8b919ce12b75`.
