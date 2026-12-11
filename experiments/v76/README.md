# GPU-Native OS v7.6 (`GNO-PROLOGUE-LOOP-EPILOGUE-76`)

Anchor-Guided Bidirectional Interior Loop-Splitting JIT + Complete 18-Opcode Speculative Transactional Persistent OS (`TX_BEGIN` / `TX_COMMIT` / `TX_ABORT` layered orthogonally on the `KvShard` undo stack).

## Experimental Record (H / T / D / C / U)

- **H (Falsifiable Hypothesis)**:
  1. Realistic affine basic blocks contain non-periodic prologues and epilogues (`L % p != 0`), causing full-block detectors (v7.4 KMP and v7.5 divisor `memcmp`) to detect `0` loops. An anchor-guided bidirectional interior run extractor (`extract_interior_periodic_run`) will automatically split `[Prologue + Hot Core + Epilogue]` into exact causal sub-nodes, recovering `> 1,700x` affine compression and beating both v7.5 and C11 `-O3` scalar flat VM on cold 1-shot and warm execution while preserving `0/N` bit-exactness.
  2. Layering `TX_BEGIN` / `TX_COMMIT` / `TX_ABORT` orthogonally onto the existing persistent `KvShard` undo stack (broadcast across shards) will provide globally atomic speculative rollback in `O(tx_mutations)` with `0/N` mismatches against an independent 18-opcode Pure-Python Flat VM Oracle (`eval_v76_flat_vm_oracle`).
- **T (Test Protocol & Environment)**:
  - `execution_domain = cpu_emulated_x86_64`, `physical_gpu_ready = false`
  - Hardware: `Intel(R) Xeon(R) 6985P-C` (`2` vCPUs), Linux `6.12.105+-x86_64-with-glibc2.36`, `gcc (Debian 12.2.0-14+deb12u1) 12.2.0` (`-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror`)
  - Primary benchmark: `294,940` flat instructions (`7`-op prologue + `64 * 2048` periodic core + `5`-op epilogue per phase, 2 phases, seed `7601`), 15 interleaved trials across 5 variants (`c11_scalar_flat_vm`, `v75_full_period_only_1w`, `v76_interior_jit_cold_1w`, `v76_interior_jit_warm_1w`, `v76_interior_jit_warm_2w`).
  - Adversarial 18-opcode transactional holdout: 20 seeds x 3 modes (`60` checks) verifying `TX_COMMIT`, `TX_ABORT`, `TX_BEGIN -> SNAPSHOT` auto-abort, `TX_COMMIT -> CRASH_RECOVER` undo-trail preservation, and prime-period (`p = 37`) asymmetric prologue (`11`) / epilogue (`19`) splitting.
  - Memory safety: Standalone ASan + UBSan (`-fsanitize=address,undefined -Wall -Wextra -Werror`) exit `0`.
- **D (Decision)**: **PASS (Adopted)**
  - **Bit-exactness**: `0/135` total mismatches (`0/60` transactional holdout mismatches; `20` commits and `30` aborts verified bit-exact on `kv_hash`, `reg_hash`, `vm_digest`, `ipc_xor`); ASan/UBSan exit `0`.
  - **Interior loop extraction**: `v75` detected **`0`** loops; `v76` detected **`2`** loops (`2` interior splits -> `12` DAG nodes, **`1,724.8x`** affine compression).
  - **Cold 1-shot E2E**: `v76_interior_jit_cold_1w` = **`1,267.64 us`** median (`1,235.97 us` min, `232.67 Mops/s`) = **`3.18x`** vs v7.5 (`4,029.44 us`) and **`2.92x`** vs C11 scalar (`3,703.74 us`; `1.37x` on uncontended mins `1,696.53 us -> 1,235.97 us`).
  - **Warm execution**: `v76_interior_jit_warm_1w` = **`474.24 us`** median (**`419.88 us`** min = **`702.4 Mops/s`**), **`8.50x`** vs v7.5 and **`7.81x`** vs C11 scalar (`4.04x` on uncontended mins).
- **C (Constraints & Counter-Hypotheses)**:
  - The current anchor probe (`{L/2, L/4, 3L/4}`) finds the dominant interior loop covering at least one quartile point; multiple disjoint short periodic loops inside a single affine basic block would require recursive splitting on the prologue/epilogue remainders.
  - Under shared-host CPU contention, `warm_2w` median (`2,286.63 us`, min `527.86 us`) remained sensitive to thread scheduling jitter on 16K-op OS blocks.
- **U (Uncertainty & Hardware Honesty)**:
  - All measurements are `cpu_emulated_x86_64` (`physical_gpu_ready = false`). Shared-host contention elevated IQR (`922–2,377 us`), so both interleaved medians and uncontended minimums are reported transparently. Do not extrapolate CPU emulation metrics to physical GPU silicon.
