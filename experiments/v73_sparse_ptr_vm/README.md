# v7.3 (`GNO-SPARSE-PTR-VM`): Sparse Dynamic-Pointer Page Table, CoW Snapshot Isolation & Density Crossover

## H — Falsifiable Hypotheses
- **H1 (Memory & Latency Crossover across Active-Page Density)**: Replacing a `512 KiB` flat virtual arena (`dense_flat`) with a compact `4 KiB` dynamic pointer directory (`1,024 × 512 B` demand-allocated slab frames) + zero-copy pointer fork + Copy-on-Write (CoW) + $O(1)$-data pointer rollback (`sparse_cow_ptr`) cuts physical memory by `> 10×–40×` and latency by `> 9×–20×` at sparse densities (`1.56%–6.25%`), while converging to `~0.99×` memory (8 KiB directory overhead) at `100%` dense page utilization.
- **H2 (Formal Pointer Bijection, CoW Snapshot Invariance & 3-Mutant Kill)**: SymPy proves address decomposition bijection and CoW parent invariance; pure-Python 64-bit VM oracle verifies `0` mismatches across `(parent_hash, child_hash, read_acc_hash)`; 3-mutant kill suite (`MUTANT_COW_ALIAS_LEAK`, `MUTANT_ROLLBACK_STALE_PTR`, `MUTANT_BAD_ADDR_DECOMP`) achieves `3 / 3` kills.

## T — Testbed, Toolchain & Protocol
- **Hardware**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 cores), **`physical_gpu_ready = false`** (CPU-emulated timings only; no physical GPU metrics claimed).
- **Toolchain**: `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -std=c11 -Wall -Wextra -Werror`, plus standalone `-fsanitize=address,undefined`), `Python 3.11.2`, `numpy`, `sympy` (optional fallback; zero `scipy`).
- **Workload**: `512 KiB` virtual space (`1,024` pages × `64` uint64 words), `pre_ops -> snapshot/fork -> child_ops (50% R/W) -> abort_ops -> rollback`, 4 active-page densities (`1.56%`, `6.25%`, `25%`, `100%`), 2 seeds × 6 repeats = 12 samples/cell (96 runs).

## D — Verification & Acceptance Criteria
- **SymPy Proofs**: `2 / 2` PASS (`vaddr_page_offset_bijection`, `cow_parent_invariance`).
- **Pure-Python 64-Bit VM Oracle**: `0 / 2` mismatches; cross-VM benchmark `0 / 96` mismatches (parent + child + read hashes exact).
- **3-Mutant Kill Suite**: `3 / 3` killed (`MUTANT_COW_ALIAS_LEAK`, `MUTANT_ROLLBACK_STALE_PTR`, `MUTANT_BAD_ADDR_DECOMP`).
- **ASan + UBSan**: PASS (`0` errors); `tests/test_v73_sparse_ptr_vm.py` `2 / 2` PASS (`0.425s`).

## C — Density Crossover Results (`dense_flat` = `1,048,576 B` always)
| Active-Page Density | `dense_flat` P50 (µs) | `sparse_cow_ptr` P50 (µs / Speedup) | `sparse_cow_ptr` Phys Mem (Reduction) | CoW Copies |
| :--- | ---: | :--- | :--- | ---: |
| **1.56%** (`16` pages) | 30.86 | **1.37 µs (22.58×)** | **24,576 B (42.67×)** | 16 |
| **6.25%** (`64` pages) | 31.56 | **3.42 µs (9.22×)** | **73,728 B (14.22×)** | 64 |
| **25.0%** (`256` pages) | 32.60 | **10.11 µs (3.22×)** | **270,336 B (3.88×)** | 256 |
| **100.0%** (`1,024` pages) | 35.11 | 33.22 µs (1.06×) | 1,056,768 B (**0.99×**, +8 KiB dir) | 1,024 |

- **Crossover Conclusion**: `sparse_cow_ptr` dominates both latency (`3.22×–22.58×`) and memory (`3.88×–42.67×`) across all sparse-to-medium regimes (`<= 25%` active pages), and even at `100%` density remains `1.06×` faster on transactional fork+rollback at a negligible `0.78%` (`+8 KiB`) page-directory overhead.

## U — Uncertainties & Artifact Checksums
- `physical_gpu_ready = false`; CUDA blueprint `gno_v73_sparse_pt_megakernel.cu` (SHA-256 `ff0da8bde74f`) awaits physical GPU profiling.
- `measurements_summary-v73.csv` SHA-256: `b2f42a65b28f` (8 rows).
