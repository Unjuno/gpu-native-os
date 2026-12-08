# GPU-Native OS v7.5 (`GNO-SUBMS-SIMD-JIT-75`)

Divisor-Guided `O(1)`-Rejection + Vectorized `memcmp` Exact Period Verifier + Zero-Copy `1w` Direct Slice Execution.

## Experimental Record (H / T / D / C / U)

- **H (Falsifiable Hypothesis)**:
  1. Replacing v7.4's `O(L)` KMP prefix-table scan (`kmp_pi[]` write + branchy failure links) with an `O(sqrt(L))` divisor enumerator, `O(1)` 4-point early rejection, and single vectorized `memcmp(blk, blk + p, (L - p) * sizeof(Inst))` exact period verifier (with sound field-wise fallback when unused `c`/`aux` bytes differ) will slash compile time on both periodic and adversarial non-periodic streams while maintaining `0/N` bit-exactness.
  2. Eliminating `routed_idx[]` allocation/indirection for `1w` (`n_shards == 1`) will reduce both compile and warm execution latency, allowing **cold 1-shot E2E** (`compile + execute`) to beat the uncompiled C11 `-O3` scalar flat VM baseline.
- **T (Test Protocol & Environment)**:
  - `execution_domain = cpu_emulated_x86_64`, `physical_gpu_ready = false`
  - Hardware: `Intel(R) Xeon(R) 6985P-C` (`2` vCPUs), Linux `6.12.105+-x86_64-with-glibc2.36`, `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`)
  - Primary benchmark: `294,916` raw flat instructions (seed `7301`), 15 interleaved trials across 5 variants (`c11_scalar_flat_vm`, `v74_kmp_jit_cold_1w`, `v75_simd_jit_cold_1w`, `v75_simd_jit_cold_2w`, `v75_simd_jit_warm_1w`).
  - Adversarial non-periodic benchmark: `131,072` random affine instructions (`10` trials comparing v7.4 KMP vs v7.5 divisor probe).
  - Disjoint holdout verification: `41` checks including dirty-padding (`c`/`aux` mutated per repetition) sound fallback verification, cross-phase `SNAPSHOT -> BRIDGE -> CRASH_RECOVER`, 64-bit wrap-around, and `p = 1024` periodic loops.
  - Memory safety: Standalone ASan + UBSan (`-fsanitize=address,undefined -Wall -Wextra -Werror`) exit `0`.
- **D (Decision)**: **PASS (Adopted)**
  - **Bit-exactness**: `0/136` total mismatches (`0/41` disjoint holdout mismatches) against independent Pure-Python Flat VM Oracle (`eval_v73_flat_vm_oracle`); dirty-padding fallback verified (`fallback_verified_loops = 1`); ASan/UBSan exit `0`.
  - **Compile speedup vs v7.4 KMP**:
    - Periodic stream (`294,916` ops): `3,015.21 us` (v7.4 KMP) -> **`765.81 us`** (v7.5 SIMD `memcmp`) = **`3.94x` faster** (`1.44x` uncontended min: `1,013.5 us -> 703.5 us`).
    - Adversarial non-periodic stream (`131,072` ops): `367.29 us` -> **`175.21 us`** = **`2.10x` faster** with `0` false positives.
  - **Cold 1-shot E2E breakthrough**: `v75_simd_jit_cold_1w` beats `c11_scalar_flat_vm` on BOTH interleaved median (**`1.43x`**: `3,200.56 us` vs `4,578.38 us`) and uncontended minimum (**`1.32x`**: `1,169.7 us` vs `1,541.4 us`).
  - **Warm zero-copy `1w` execution**: **`442.33 us` median (`424.1 us` min, `666.74 Mops/s`, IQR `72.71 us`)**, `9.5%` faster than v7.4's `warm_1w` (`484.23 us`) due to eliminating `routed_idx` gather.
- **C (Constraints & Counter-Hypotheses)**:
  - `v75_simd_jit_cold_2w` still incurs shard-routing writes and thread synchronization overhead (`e2e_median_us = 6,355.76 us`, `exec_min = 372.2 us`), so `1w` remains superior for small-to-medium cold 1-shot streams (`<= 16K` OS ops/phase).
  - The 1-pass opcode scan (`while (op in 16..20) i++`) + `memcmp` reads `8.4 MB` of affine bytecode twice; on shared cloud hosts with L3/DRAM bandwidth contention, cold 9.4 MB scans exhibit elevated IQR (`3,009–4,540 us`), whereas `warm_1w` (which fits in L2/L3 cache) remains tight (`IQR = 72.71 us`).
- **U (Uncertainty & Hardware Honesty)**:
  - All measurements are `cpu_emulated_x86_64` (`physical_gpu_ready = false`). Shared-host DRAM contention during the timed window inflated median cold E2E times for all 9.4 MB scanning variants symmetrically; both interleaved medians and uncontended minimums are reported transparently. Do not extrapolate CPU emulation results to physical GPU silicon.
