# v7.1 (`GNO-AUTOBOOT-E2E`): Minimal-CPU Host-Dispatched Loop vs. Persistent Autonomous GPU-Native OS Lifecycle

## H — Falsifiable Hypotheses
- **H1 (Autonomous Persistent Loop vs. Minimal-CPU Ablation)**: Across a 16-tick, 4-ASID OS lifecycle (`os_steady_service`, `os_fault_storm`, `os_mixed_nonlinear`), separating compiler/compression gains (`min_cpu_collapsed`) from host-roundtrip elimination (`gpu_autoboot_persist`) demonstrates that per-tick host-device synchronization caps `min_cpu_collapsed` to `< 2×`, whereas a single-boot autonomous persistent loop (`1` launch, `0` per-tick host roundtrips) paired with per-ASID affine collapse, AVX-512DQ SIMD, and lossless `RLE_ZERO` transactional checkpointing achieves `> 50×` latency reduction and `~8×` checkpoint bandwidth reduction with `0` bit mismatches.
- **H2 (Transactional Fault Containment & Formal Rollback Invariant)**: SymPy proves rollback idempotence and sibling ASID non-interference; pure-Python 16-tick transactional oracle verifies `0` mismatches; 3-mutant kill suite (`MUTANT_LEAK_TO_SIBLING`, `MUTANT_SKIP_ROLLBACK`, `MUTANT_BAD_CKPT_RESTORE`) achieves `3 / 3` kills.

## T — Testbed, Toolchain & Protocol
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 cores, `AVX-512F/DQ`), **`physical_gpu_ready = false`** (CPU-emulated timings only; host-device dispatch modeled via `pthread_mutex`/`pthread_cond` worker roundtrips; physical PCIe/CUDA launch latency unmeasured).
- **Toolchain**: `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Werror -pthread`, plus standalone `-fsanitize=address,undefined`), `Python 3.11.2`, `numpy`, `sympy` (optional fallback; zero `scipy`).
- **Workload**: `16` OS ticks × `4` ASIDs × `512` words (`64` active/ASID), `256` instructions/tick, mid-run OOB faults injected on Tick 5 (ASID 1) and Tick 11 (ASID 3), 2 seeds × 6 repeats = 12 samples/cell (108 runs).

## D — Verification & Acceptance Criteria
- **SymPy Proofs**: `2 / 2` PASS (`tx_rollback_idempotence`, `sibling_asid_noninterference`).
- **Pure-Python 16-Tick Transactional Oracle**: `0 / 3` mismatches; cross-architecture benchmark `0 / 108` mismatches, `0` roundtrip failures.
- **3-Mutant Kill Suite**: `3 / 3` killed (`MUTANT_LEAK_TO_SIBLING`, `MUTANT_SKIP_ROLLBACK`, `MUTANT_BAD_CKPT_RESTORE`).
- **ASan + UBSan**: `3 / 3` OS architectures PASS (`0` errors); `tests/test_v71_autoboot_e2e.py` `2 / 2` PASS (`0.896s`).

## C — 16-Tick E2E Ablation Results (P50 Latency, Host Roundtrips & Checkpoint Bytes)
| Scenario | `min_cpu_host_loop` (16 RT / RAW) | `min_cpu_collapsed` (16 RT / RLE) | **`gpu_autoboot_persist` (1 Boot / RLE)** |
| :--- | :--- | :--- | :--- |
| **`os_steady_service`** (0 faults) | `1360.8 µs` (`1.00×`, `262,336 B`) | `988.0 µs` (`1.38×`, `7.91×` comp) | **`16.03 µs` (`84.89×`, `33,184 B` / `7.91×`)** |
| **`os_fault_storm`** (2 OOB faults) | `1490.4 µs` (`1.00×`, `262,336 B`) | `914.3 µs` (`1.63×`, `8.16×` comp) | **`15.93 µs` (`93.59×`, `32,154 B` / `8.16×`)** |
| **`os_mixed_nonlinear`** (12.5% NL + 2 faults) | `1733.8 µs` (`1.00×`, `262,336 B`) | `1362.7 µs` (`1.27×`, `8.16×` comp) | **`34.35 µs` (`50.48×`, `32,154 B` / `8.16×`)** |

- **Ablation Proof**: Compiler collapse + `RLE_ZERO` compression alone (`min_cpu_collapsed`) yields only `1.27×–1.63×` when per-tick host-device roundtrips remain in the OS loop. Removing per-tick host synchronization (`gpu_autoboot_persist`, `host_rt: 16 -> 1`) unlocks the full **`50.48×–93.59×`** end-to-end gain while containing 100% of mid-run ASID faults with `0` sibling leaks.

## U — Uncertainties & Artifact Checksums
- `physical_gpu_ready = false`; CUDA persistent OS blueprint `gno_v71_autoboot_megakernel.cu` (SHA-256 `9ce1f48ef86b`) awaits physical GPU execution.
- `measurements_summary-v71.csv` SHA-256: `047c8066cbc1` (9 rows).
