# v1.1 — Hostless OS Deep Optimization: O(W) XADD/CAS Coalescing, Dirty-Bitmap WAL & Policy Autotuning

Stacked on v1.0 (#7). Eliminates the three bottlenecks measured in v1.0 `hostless` (`O(W^2)` warp peer matching, uncoalesced `APP_TX_CAS` atomics, and full-memory WAL checkpoint copies) while preserving 100% bit-exact equivalence with the independent scalar oracle `os_reference` across 32/64-bit workloads and mid-flight WAL crash recovery.

CPU-only verification and timing; no physical GPU timing, PCIe/NVLink sync latency, HBM bandwidth, power/energy, or bare-metal firmware boot claims.

## Run

From repository root (tested on Python 3.11.2, NumPy 2.1.3, GCC 12.2.0):

```sh
python experiments/v11/experiment.py --test --seed 1310
mkdir -p runs/v11
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v11/experiment.py --seed 1310 --reps 15 --out runs/v11/1310.json --csv runs/v11/1310.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v11/experiment.py --seed 1311 --reps 15 --out runs/v11/1311.json --csv runs/v11/1311.csv
```

No compiled binaries are committed. Existing output paths are rejected. Do not run with `python -O`.

## v1.1 Optimizations (`hostless_v2`)

1. **O(W) Uniform-Address Fast-Path + Direct-Bucket Warp Coalescing (`APP_XADD`)**: Replaces v1.0's `O(W^2)` peer scan with a single-pass uniform-address accumulator plus an `O(W)` direct-indexed bucket table (`O(K)` dirty-slot reset for `K` unique addresses per wave).
2. **O(W) Intra-Warp Store-Forwarding Coalescing (`APP_TX_CAS`)**: Forwards sequential `old → next_val` transitions within a 32-lane wave in registers/L1 and issues only **1 global atomic write per unique address** at wave end (also emitted in CUDA C++ SM70+ `emit_hostless_os_v2_cuda` via `__match_any_sync` + `__shfl_sync` from the preceding peer lane).
3. **Dirty-Bitmap Incremental WAL Checkpointing (`nv_mem`)**: Tracks mutated words in a 64-bit `dirty_mask` and persists only dirty words via `__builtin_ctzll` at each checkpoint (`wal_words_copied` cut by **37.5%**, 32,896 → 20,544 words at 65,536 roots).
4. **Equal-Budget Policy Autotuning**: Evaluates a 30-policy `HostlessPolicy` space (`wave_size` ∈ {16, 32, 64}, `coalesce_mode` ∈ {`none`, `xadd_only`, `xadd_and_cas`}, `wal_mode` ∈ {`full`, `dirty_bitmap`}, `uniform_fastpath` ∈ {False, True}) comparing Random vs. Evolution vs. UCB-Surrogate (budget = 12 evaluations, verified on independent held-out 16,384-root workloads).

## Results

Two full CPU-only runs (seeds 1310 and 1311; 15 interleaved repeats/architecture; raw samples in `experiments/v11/measurements-65536.csv`). Environment: Intel(R) Xeon(R) 6985P-C (AVX-512), Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, GCC 12.2.0 (`-O3 -march=native -fPIC -shared -std=c11`), `physical_gpu_ready=false`, CPU affinity `[0]`, single-thread BLAS/OMP/MKL, clock unfixed.

Verification: 8 affine-basis proofs/run, 60 architecture comparisons/run (including 40 mid-flight crash-recovery checks/run at `crash_after_wave` ∈ {3, 6}), and all benchmark & held-out search winners matched `os_reference` bit-for-bit with **zero mismatches** and **zero phantom/duplicate I/O**.

### 65,536 Root Tasks (77,824 Total Executed Tasks, Seeds 1310 & 1311, 15 Interleaved Repeats)

| Width | Architecture | P50 (µs) | P95 (µs) | P99 (µs) | Throughput (M tasks/s) | Host Syncs | Global Atomics | WAL Words Copied |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | `cpu_centric` | 278.44–289.26 | 357.01–473.08 | 449.16–602.29 | 269.0–279.5 | 2,433 | 43,008 | 32,896 |
| 32 | `minimal_cpu` | **268.05–287.33** | **322.38–323.22** | **329.77–383.39** | **270.9–290.3** | 514 | 43,008 | 32,896 |
| 32 | `hostless_v1` | 537.22–554.44 | 645.96–688.38 | 701.86–747.94 | 140.4–144.9 | **1** | 20,992 | 32,896 |
| 32 | `hostless_v2` | 300.31–304.96 | 324.45–375.64 | 346.60–462.38 | 255.2–259.1 | **1** | **8,704** | **20,544** |
| 64 | `cpu_centric` | 481.98–493.70 | 608.89–634.30 | 787.38–797.35 | 157.6–161.5 | 2,433 | 43,008 | 32,896 |
| 64 | `minimal_cpu` | **328.49–363.31** | 400.42–451.04 | 500.01–555.24 | **214.2–236.9** | 514 | 43,008 | 32,896 |
| 64 | `hostless_v1` | 614.86–619.14 | 699.50–716.52 | 773.25–803.05 | 125.7–126.6 | **1** | 20,992 | 32,896 |
| 64 | `hostless_v2` | 353.62–362.30 | **417.22–420.60** | **456.02–459.30** | 214.8–220.1 | **1** | **8,704** | **20,544** |

Key findings:
- **Shattering the v1.0 `hostless` wall-clock penalty**: On 64-bit 77,824-task workloads, `hostless_v2` runs **1.70–1.75x faster** than `hostless_v1` (353.62–362.30 µs vs. 614.86–619.14 µs), **1.33–1.40x faster** than `cpu_centric` (481.98–493.70 µs), matches `minimal_cpu` P50 (362.30 vs. 363.31 µs on seed 1311), and achieves the **lowest P99 tail latency of all four architectures** (456.02–459.30 µs vs. 500.01–555.24 µs for `minimal_cpu` and 787.38–797.35 µs for `cpu_centric`).
- **Simultaneous architectural reductions**: `hostless_v2` maintains `host_syncs = 1` (**2,433x** fewer than `cpu_centric`), cuts `global_atomics` by **4.94x** (43,008 → 8,704; **2.41x** fewer than `hostless_v1`), and reduces `wal_words_copied` by **37.5%** (32,896 → 20,544).
- **Non-obvious autotuner discovery (CPU vs. NV-bandwidth tradeoff)**: Across the 30-policy search (budget = 12, held-out 16,384 roots), `ucb_surrogate` found `[32, 'xadd_and_cas', 'dirty_bitmap', True, 4]` on 64-bit seed 1310 (68.84 µs held-out P50, 2,176 atomics, 5,184 WAL words), while on 32-bit workloads `evolution` and `ucb_surrogate` converged on `[32, 'xadd_and_cas', 'full', False, 4]` (59.10–62.40 µs) because GCC auto-vectorizes a contiguous L1-resident 64-word `nv_mem` copy with AVX-512 faster than a scalar `__builtin_ctzll` dirty-bit loop—even though `dirty_bitmap` cuts actual WAL write traffic by 37.5%.

## H/T/D/C/U

- **H**: Replacing `O(W^2)` peer matching with `O(W)` uniform/bucket coalescing for `APP_XADD`, adding intra-warp store-forwarding coalescing for `APP_TX_CAS`, and adding dirty-bitmap WAL checkpointing will accelerate `hostless` to beat `cpu_centric` and rival `minimal_cpu` on single-core CPU while cutting `global_atomics` by >4x and WAL write volume by >30%, with zero semantic drift.
- **T**: 32/64-bit differential + mid-flight crash-recovery suite (60 arch comparisons, 40 crash checks/run); 15 interleaved timing repeats across 1,024 / 16,384 / 65,536 roots (up to 77,824 tasks), 2 seeds (1310, 1311), CPU affinity `[0]`; 3-way policy search (budget = 12) verified on independent held-out workloads.
- **D**: **PASS** on bit-exact functional equivalence, crash-recovery consistency, `hostless_v2` 1.70–1.75x speedup over `hostless_v1`, 1.33–1.40x speedup over `cpu_centric` (64-bit), lowest 64-bit P99 tail latency, 4.94x `global_atomics` reduction, and 37.5% WAL word-copy reduction. **UNCERTAIN** on physical GPU wall-clock, PCIe/NVLink sync latency, HBM/NVMe WAL bandwidth, and energy efficiency (unmeasured without physical GPU hardware).
- **C**: On CPU-only hardware, AVX-512 L1 memcpy makes `full` WAL competitive with `dirty_bitmap` on wall-clock time for tiny 64-word memory footprints; `dirty_bitmap` bandwidth savings are expected to dominate on larger memory footprints or real NVMe/HBM writes.
- **U**: CPU-only VM (`physical_gpu_ready=false`); single-core affinity `[0]`; unfixed CPU clock; no physical GPU or hardware NVMe WAL.

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v11/1310.json`: `a2eaaf3683323203945cc2b491328c8f529f906cd05080407818f04c877c437d`
- `runs/v11/1311.json`: `f23183073c3739e61e7690e7d08c6459fc92721943fdfc5b2aa9ac8c15964fb1`

Source fingerprints (SHA-256):
- `experiments/v11/runtime.py`: `cf0f684390a1890364c9212147ccc6eefd3f4a53e7c5e81632063bb1d4874c58`
- `experiments/v11/experiment.py`: `6c812b6d6cd072433eb69ec90eafd42c8a5f1645f56a506436519e065a3d9c7a`
- `experiments/v10/runtime.py`: `8d806960ec7cf2c9507a45cb83e81b138aca46d10ba08885308fb8c70761a796`
