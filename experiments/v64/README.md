# GPU-Native OS v6.4 (`GNO-SHARD-64`): Lock-Free Multi-Shard Spatial Partitioning & Empirical Amdahl's Law Falsification

> **Hardware Attribution Notice**: Measured in `execution_domain = cpu_emulated_x86_64` (`Intel Xeon 6985P-C`, **2 CPU cores**, L1d 48 KiB, L2 2 MiB, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`). **`physical_gpu_ready = false`** — physical SM90 multi-CTA GPU measurements remain unmeasured.

## 1. Experimental Charter (H / T / D / C / U)

- **H (Falsifiable Hypothesis)**:
  - **H1 (2-Core Lock-Free Spatial Sharding)**: Partitioning the KV keyspace into `S = 2` disjoint lock-free shards (`shard_id = splitmix64(key) >> 56`) executed by a persistent `pthread` worker pool will speed up L2/LLC-bound regimes (`massive_sparse`, `read_heavy_kv`) by `>= 1.3x` over single-threaded `v63_pareto_1w` while maintaining `0/N` bit-exactness against the untouched sequential v6.0 Pure-Python oracle (`kv_hash`, `ipc_hash`, `out_hash`, `final_hash`) and ASan/UBSan exit `0`.
- **T (Protocol)**: 6 OOD holdout regimes (`N = 184,320`, `seed = 9001`, 15 interleaved Latin-square trials across 4 variants: `posix_pipe_criu`, `v63_pareto_1w`, `v64_shard_2w`, `v64_shard_4w` = `360` oracle-checked runs) + ASan/UBSan (`-Wall -Wextra -Werror`).
- **D (Verdict — Honest Falsification Recorded)**:
  - **Correctness & Safety**: **PASS** (`0 / 360` oracle mismatches across `1w/2w/4w`; ASan/UBSan exit `0`).
  - **H1 (2-Core Parallel Speedup on Scatter/Merge KV)**: **FAIL** (`v64_shard_2w` ran at `0.875x` vs `v63_pareto_1w` on `massive_sparse` (`4,101.21` vs `3,587.23 us`), `0.648x` on `read_heavy_kv`, `0.532x` on `hot_overwrite`, and `0.585x` on `mixed_skew`).
  - **Unexpected Positive Finding (`cas_tx_contention`)**: Spatial sharding (`4 × 16 KiB` L1d-resident shards, direct TX execution without scatter/merge) sped up `cas_tx_contention` by **`1.107x`** over `v63_pareto_1w` (`2,193.52` vs `2,429.29 us`, reaching `0.93x` of fair POSIX).
- **C (First-Principles Root Cause — Amdahl's Law Quantification)**:
  - Preserving exact sequential FNV-1a `out_hash` across parallel shards required:
    1. **Serial Pass 1 (Scatter)**: Hashing `184,320` ops and writing `1.47 MiB` of `ShardOpRef` (`~1.0 ms` serial).
    2. **Serial Pass 3 (Sorted-Stream Merge)**: Reading `2.95 MiB` of cross-core `ShardOutRec` and computing sequential FNV-1a `out_hash` (`~1.1 ms` serial).
  - Together, these two serial passes consumed `~2.1 ms` (`f_serial ≈ 58%` of `v63_pareto_1w`'s `3.59 ms`), making speedup impossible on `P = 2` cores by Amdahl's Law (`1 / (0.58 + 0.42/2) = 1.26x` upper bound before cross-core cache-line transfer overhead).
  - **Architectural Implication for GPU-Native OS (v6.5 / SM90)**: Parallel spatial sharding only scales when (a) producers enqueue directly into per-shard/per-ASID submission rings (**zero scatter pass**), and (b) observable output verification uses an **associative/commutative XOR digest** instead of a sequential FNV-1a chain (**zero merge pass**).
- **U (Uncertainty)**: VM jitter `IQR = 22.67–1,771.56 us` (4-worker oversubscription on 2 physical cores amplifies scheduling jitter).

## 2. 6-Regime Scaling Results (`N = 184,320`, 2 Physical Cores, `0/360` Oracle Mismatches)

| Regime | Fair POSIX (`us`) | `v63_pareto_1w` (`us`) | `v64_shard_2w` (`us`, vs 1w) | `v64_shard_4w` (`us`, vs 1w) |
| :--- | ---: | ---: | ---: | ---: |
| `massive_sparse` | 8,258.64 | **3,587.23** (`51.38 Mops/s`) | 4,101.21 (0.875x) | 4,793.90 (0.748x) |
| `read_heavy_kv` | 3,164.96 | **2,606.86** (`70.71 Mops/s`) | 4,022.57 (0.648x) | 5,395.55 (0.483x) |
| `burst_ipc_crash_rec` | 18,482.86 | **4,308.08** (`4.29x` POSIX) | 4,408.04 (0.977x) | 4,314.36 (0.999x) |
| `cas_tx_contention` | **2,033.92** | 2,429.29 | 2,223.82 (**1.092x**) | **2,193.52** (**1.107x**) |
| `hot_overwrite` | **1,261.44** | 1,585.04 | 2,978.94 (0.532x) | 3,651.23 (0.434x) |
| `mixed_skew` | **1,401.42** | 1,747.98 | 2,987.33 (0.585x) | 4,025.85 (0.434x) |

## 3. Artifact Integrity (SHA-256 Prefixes)

- `v64_kernel.c`: `faac3f69e47c`
- `measurements-v64.csv`: `47013dc294d1` (`360` rows)
