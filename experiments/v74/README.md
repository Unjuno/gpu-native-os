# GPU-Native OS v7.4 (`GNO-C11-JIT-PERSISTENT-74`)

Native C11 Streaming KMP-JIT Compiler + Persistent Multi-Shard KV Heap (`O(1)` Snapshot / Undo Rollback) + Exact `uint64_t (mod 2^64)` Matrix-ISA Executor.

## Experimental Record (H / T / D / C / U)

- **H (Falsifiable Hypothesis)**:
  1. Moving v7.3's Python AOT DAG compiler (`123.6–144.6 ms`) into a zero-allocation C11 streaming KMP-based linear-time (`O(L)`) periodic loop detector + DAG partitioner will cut compilation latency by `> 50x` (to `< 2.0 ms`) and remove v7.3's `max_p = 512` period ceiling.
  2. Replacing v7.3's `O(P^2)` `kv_history` replay with a persistent 64B-cache-line-aligned multi-shard KV heap with incremental `O(1)` XOR `kv_hash` and `O(1)` snapshot / undo-log rollback will cut bridge overhead to `< 1 us`, scale linearly `O(P)` across phases, and beat a strong single-thread C11 `-O3` scalar flat VM baseline by `> 2.5x` on warm execution while preserving `0/N` bit-exactness against the independent Pure-Python Flat VM Oracle (`eval_v73_flat_vm_oracle`).
- **T (Test Protocol & Environment)**:
  - `execution_domain = cpu_emulated_x86_64`, `physical_gpu_ready = false`
  - Hardware: `Intel(R) Xeon(R) 6985P-C` (`2` vCPUs, unthrottled), Linux `6.12.105+-x86_64-with-glibc2.36`, `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`)
  - Primary benchmark: `294,916` raw flat instructions (exact v7.3 seed `7301`), 15 interleaved trials across 5 variants (`c11_scalar_flat_vm`, `gno_v74_jit_cold_1w/2w`, `gno_v74_jit_warm_1w/2w`).
  - Multi-phase `O(P)` scaling sweep: `P in {2, 4, 8}` (`147,460` to `589,840` instructions).
  - Disjoint holdout differential verification: 20 adversarial streams x 2 engines (`40` holdout checks) covering cross-phase `SNAPSHOT -> BRIDGE_REGS_TO_KV -> CRASH_RECOVER`, 64-bit wrap-around overflow, non-periodic prime-length affine blocks, and `p = 1024` periodic loops.
  - Memory safety: Standalone ASan + UBSan (`-fsanitize=address,undefined -Wall -Wextra -Werror`) driver exit `0`.
- **D (Decision)**: **PASS (Adopted)**
  - **Bit-exactness**: `0/160` total mismatches (`0/40` disjoint holdout mismatches) against `eval_v73_flat_vm_oracle`; ASan/UBSan exit `0`.
  - **Compile speedup**: `144,567.84 us` (v7.3 Python AOT) -> **`859.33 us` (`1w`) / `893.09 us` (`2w`)** = **`161.87x`–`168.23x` faster compilation**; `p = 1024` periodic loop automatically detected.
  - **Warm execution vs strong C11 `-O3` scalar flat VM (`1,333.94 us`)**: `gno_v74_jit_warm_1w` = **`484.23 us`** (**`609.04 Mops/s`**, **`2.75x`** vs C11 scalar, **`19.88x`** vs v7.3 POSIX+Flat `9,626.80 us`); bridge latency = **`0.64 us`**.
  - **Multi-phase `O(P)` scaling**: `P=2: 136.12 us/phase`, `P=4: 121.29 us/phase`, `P=8: 128.15 us/phase` (strictly linear `O(P)` with persistent KV heap).
  - **False-sharing ablation (documented negative-to-positive finding)**: Unaligned `KvShard` caused `warm_2w = 998.87 us` (MESI cache-line bouncing on `kv_hash`/`undo_len`); adding `__attribute__((aligned(64)))` + 64B padding cut `warm_2w` by **`2.03x`** to `492.79 us` interleaved (`374.06 us` = `788.4 Mops/s` back-to-back, `1.68x–1.76x` 2-core OS scaling on larger blocks).
- **C (Constraints & Counter-Hypotheses)**:
  - On cold 1-shot streams (`compile + execute`), C11 KMP scanning over `262,144` affine instructions takes `~860 us`, making cold e2e (`1,351.68 us`) roughly break-even (`0.99x`) with the uncompiled C11 scalar flat VM (`1,333.94 us`); JIT wins decisively once a compiled DAG is reused (`>= 2` invocations) or loop repeat count exceeds `~4,096`.
  - Interleaving `2w` after `> 1 ms` single-threaded runs incurs `pthread_cond_wait` futex wakeup latency on small `16K`-op OS blocks, masking 2-core gains unless `OS_BLOCK` duration exceeds `~250 us` or worker threads remain warm.
- **U (Uncertainty & Hardware Honesty)**:
  - All measurements are `cpu_emulated_x86_64` (`physical_gpu_ready = false`). Do not extrapolate CPU emulation throughput or latency to physical GPU silicon (SM90).
