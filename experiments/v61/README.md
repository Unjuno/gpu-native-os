# GPU-Native OS v6.1 (`GNO-ADAPT-L1`): Slot-0 Fast-Path, Deferred 4-Bit Dirty-List & Online Locality-Gated Prefetch

> **Hardware Attribution Notice**: Measured in `execution_domain = cpu_emulated_x86_64` (`Intel Xeon 6985P-C`, `gcc 12.2.0 -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`). **`physical_gpu_ready = false`** — SM90 CUDA megakernel (`gno_v61_adapt_l1_megakernel.cu`) hardware `ncu` metrics have not been measured on physical GPU silicon.

## 1. Experimental Charter (H / T / D / C / U)

- **H (Hypotheses targeting v6.0 bottlenecks)**:
  - **H1 (Online Locality Gating)**: A 64B L1 bloom-filter estimator (`sampled_unique_pct` over 256 KV ops) automatically separates low-locality regimes (`massive_sparse`, `read_heavy_kv` -> `K=8`) from high-locality Zipf regimes (`mixed_skew`, `hot_overwrite` -> `K=1`) with zero regime hardcoding, eliminating v6.0's `mixed_skew` regression (`2,740 us -> < 1,800 us`).
  - **H2 (Slot-0 Fast-Path + Deferred 4-Bit `dirty_list`)**: Checking `bk->keys[0] == key` before 4-way AVX2 match and deferring dirty-list appends to the first touch of each slot improves `hot_overwrite`, `mixed_skew`, `cas_tx_contention`, and `burst_ipc_crash_rec` checkpoint latency while preserving `0/N` oracle bit-exactness and `<= D` dirty-slot flushing.
  - **H3 (Contrasting-Regime `B = 18` Search)**: Training on `(hot_overwrite, read_heavy_kv)` instead of `(hot_overwrite, mixed_skew)` allows equal-budget `B = 18` search to discover `K=8` gated policies, cutting OOD `massive_sparse` latency by `> 50%`.
- **T (Protocol)**: Identical 6 OOD regimes (`N = 184,320`, `seed = 9001`, 15 Latin-square interleaved trials = 270 runs, `0/270` oracle mismatches) + ASan/UBSan (`-Wall -Wextra -Werror`) + 5-seed (`42..46`) `B = 18` search comparison.
- **D (Verdicts)**:
  - **H1**: **PASS** (`massive_sparse` `82% -> K=8`, `read_heavy_kv` `78% -> K=8`, `mixed_skew` `14% -> K=1`, `hot_overwrite` `26% -> K=1`; `mixed_skew` sped up **`1.68x`** over v6.0: `2,740.00 us -> 1,635.67 us`).
  - **H2**: **PASS vs v6.0 / PARTIAL vs Fair POSIX** (`hot_overwrite` `1.15x` faster than v6.0 with `178,628` slot-0 fast hits; `cas_tx_contention` `1.08x` faster than v6.0; `burst_ipc_crash_rec` checkpoint reduced `324.35 us -> 278.92 us`; fair single-slot C11 POSIX remains `1.15x–1.25x` faster on pure L1-hot KV without syscalls).
  - **H3**: **PASS on OOD reduction (`8,934.73 us -> 3,964.79 us`, -55.6%) / NEGATIVE on Bayesian vs Random** (`random_1x_multi` achieved `1.0948` OOD minimax vs `lhs_multi` `1.2726` and `v61_mm_nig_ts_v2` `1.5469` because 1 of 5 Bayesian seeds selected `k=1`).
- **C & U**: On `read_heavy_kv` (80% GET, 20% miss), Slot-0 fast-path adds a mispredicted branch on miss/non-slot-0 probes (`3,174.86 us` vs v6.0 `2,590.37 us`, `0.82x`) — showing that Slot-0 fast-path should be restricted to `K=1` hot paths and omitted inside `K=8` cold-probe loops in v6.2.

## 2. 6-Regime Holdout Comparison (`N = 184,320`, 15 Trials, `0/270` Oracle Mismatches)

| Regime | Fair POSIX (`us`) | v6.0 `K=8 Gated` (`us`) | v6.1 `ADAPT-L1` (`us`, `unique%`, `K`) | Speedup (`v6.1 vs v6.0` / `vs POSIX`) |
| :--- | ---: | ---: | ---: | :---: |
| `massive_sparse` | 9,210.45 | **3,714.07** | 3,893.50 (`82%`, `K=8`) | 0.95x / **2.37x** |
| `hot_overwrite` | **1,315.66** | 1,907.70 | **1,654.82** (`26%`, `K=1`) | **1.15x** / 0.80x |
| `mixed_skew` | **1,415.27** | 2,740.00 | **1,635.67** (`14%`, `K=1`) | **1.68x** / 0.87x |
| `read_heavy_kv` | 3,157.36 | **2,590.37** | 3,174.86 (`78%`, `K=8`) | 0.82x / 0.99x |
| `cas_tx_contention` | **2,016.66** | 2,573.05 | **2,385.06** (`51%`, `K=1`) | **1.08x** / 0.85x |
| `burst_ipc_crash_rec` | 15,886.60 | **3,705.94** | 3,754.44 (`74%`, `K=1`, ckpt `278.92 us`) | 0.99x / **4.23x** |
