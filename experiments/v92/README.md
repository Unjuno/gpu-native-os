# GPU-Native OS v9.2 (`GNO-2DXOR-ECC-SCRUB-OS`)

**2D-XOR Product-Code ECC Scrubbing, $O(1)$ Incremental Parity Updates & 4-Tier Cost-vs-Resilience Pareto Analysis**

---

## H — Hypotheses (Falsifiable)

In `v9.1` (`GNO-RESILIENT-FORGETTING-OS`), we explicitly exposed an honest scope boundary: transactional undo logs recover dirty-actor faults on abort, but **silent bit-flips in non-dirty persistent state** go undetected by the undo log (`ora_match=0`, `nondirty_det=1` only via external oracle). `v9.2` tests four falsifiable hypotheses to close this boundary without incurring 100% dual-modular-redundancy (DMR) memory capacity cost:

- **H1 (Single-Word 64-Bit Burst Self-Healing at Sub-3% Memory Overhead):** A 2D-XOR product code (`T2_2d_xor_scrub`) maintaining one row-parity vector `row_p[N]` and one column-parity vector `col_p[K_live]` requires only `(N + K_live) * 8` bytes (`2.34%` at `64×128`, `1.17%` at `128×256` vs `100%` for `T3_full_mirror_dmr`) and achieves **100% bit-exact self-healing** (`faults_repaired=1`, `output_digest == oracle_digest`) for any arbitrary 1..64-bit burst corruption within a single state word.
- **H2 (Multi-Word Same-Row Detection for Rollback Escalation):** When two non-dirty words in the same row are corrupted simultaneously (`two_word_same_row`), `T2_2d_xor_scrub` detects the uncorrectable syndrome (`uncorrectable_detected >= 1`, `silent_corruption = 0`) so the OS can escalate cleanly to a hierarchical checkpoint rollback.
- **H3 (Honest Mathematical Blind Spot — 4-Corner Identical-Mask Rectangle):** A coordinated 4-corner rectangle corruption with identical XOR mask (`S[r1,c1]`, `S[r1,c2]`, `S[r2,c1]`, `S[r2,c2] ^= mask`) algebraically cancels both row and column XOR syndromes in `T1` and `T2` (`uncorrectable_detected = 0`, `silent_corruption = 1`), whereas `T3_full_mirror_dmr` repairs all 4 words (`faults_repaired = 4`, `oracle_match = 1`) at `100%` memory capacity cost.
- **H4 (Memory-Traffic & Capacity vs. CPU-L2 Wall-Clock Trade-off):** `T2_2d_xor_scrub` reduces ECC metadata capacity by **`42.7×`–`85.3×`** and total memory traffic by **`2.00×`** vs `T3_full_mirror_dmr`, while on CPU-L2-resident states (`64–256 KB`), `T2`'s per-write `row_p[i] ^= delta` store still incurs higher CPU wall-clock latency than `T3`'s linear mirror scan—a concrete Pareto trade-off that must be measured honestly rather than assumed away.

---

## T — Test Environment, Reproducibility & Checksums

- **Hardware / OS:** `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 vCPUs, AVX-512), Linux sandbox container.
- **GPU Status:** `physical_gpu_ready = false` (all C timings are **CPU-emulated**; no physical GPU timings are claimed or extrapolated).
- **Compiler & Runtime:** `/usr/bin/gcc` (`-O3 -march=native -Wall -Wextra -shared -fPIC`, 0 warnings), `Python 3.11.2`, `numpy 2.1.3`.
- **Seeds & Repeats:** Deterministic state initialization (`seed=20260902` in Part A; `seed=20260902 + N + scrub_interval` in Part B); 2 warmup runs + `trials=7` measured repeats (P50 / P95 reported) in Part B; exact $\bmod\ 2^{64}$ FNV-1a verification against independent scalar Python oracle (`python_v92_oracle`) on every run.
- **Commands to Reproduce:**
  ```bash
  gcc -O3 -march=native -Wall -Wextra -shared -fPIC experiments/v92/gno_v92_ecc_scrub.c -o experiments/v92/libgno_v92.so
  python3 experiments/v92/ecc_scrub_experiment.py
  python3 -m unittest tests/test_v92.py
  ```
- **Artifact SHA-256 Checksums (12-char prefix):**
  - `experiments/v92/ecc-fault-matrix-v92.csv`: `d6f3f21244ba`
  - `experiments/v92/ecc-pareto-v92.csv`: `186ae8d26a53`
  - `experiments/v92/gno_v92_ecc_scrub.c`: `4072b96e0882`
  - `experiments/v92/ecc_scrub_experiment.py`: `3c9c3e5c0ba4`

---

## D — Data & Results

### Part A: 4-Tier Fault-Injection Correctness & Blind-Spot Matrix (`N=64, K_live=128, state=65,536 B, epochs=16, dirty=8, scrub_interval=4`)

| Tier | ECC Meta (`%`) | Clean (`none`) | Single-Word 64b Burst | Two-Word Same-Row | 4-Corner Rectangle (Same Mask) |
| :--- | ---: | :--- | :--- | :--- | :--- |
| `T0_undo_only` | `0 B` (`0.00%`) | `CLEAN_EXACT` (`ora=1`) | `SILENT_CORRUPTION` (`ora=0`) | `SILENT_CORRUPTION` (`ora=0`) | `SILENT_CORRUPTION` (`ora=0`) |
| `T1_1d_col_parity` | `1,024 B` (`1.56%`) | `CLEAN_EXACT` (`ora=1`) | `DETECTED` (`det=2, ora=0`) | `DETECTED` (`det=2, ora=0`) | `SILENT_CORRUPTION` (`ora=0`) |
| **`T2_2d_xor_scrub`** | **`1,536 B` (`2.34%`)** | **`CLEAN_EXACT` (`ora=1`)** | **`SELF_HEALED_EXACT` (`rep=1, ora=1`)** | **`DETECTED` (`det=2, ora=0`)** | **`SILENT_CORRUPTION` (Honest Blind Spot)** |
| `T3_full_mirror_dmr` | `65,536 B` (`100.00%`) | `CLEAN_EXACT` (`ora=1`) | `SELF_HEALED_EXACT` (`rep=1, ora=1`) | `SELF_HEALED_EXACT` (`rep=2, ora=1`) | `SELF_HEALED_EXACT` (`rep=4, ora=1`) |

### Part B: Cost vs. Resilience Pareto Frontier (`epochs=32, trials=7`, CPU-emulated, `ora=1` on all 24/24 configs)

| Config | Tier | ECC Meta (`%`) | Traffic (`B`) | P50 (`µs`) | P95 (`µs`) | vs `T0` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `S64x128_scrub1` | `T0_undo_only` | `0.00%` | `262,144` | `30.873` | `31.028` | `1.00×` |
| `S64x128_scrub1` | `T1_1d_col_parity` | `1.56%` | `2,425,856` | `65.340` | `71.499` | `2.12×` |
| `S64x128_scrub1` | `T2_2d_xor_scrub` | `2.34%` | `2,426,368` | `115.346` | `125.141` | `3.74×` |
| `S64x128_scrub1` | `T3_full_mirror_dmr` | `100.00%` | `4,849,664` | `75.755` | `78.517` | `2.45×` |
| `S64x128_scrub4` | `T0_undo_only` | `0.00%` | `262,144` | `30.913` | `36.707` | `1.00×` |
| `S64x128_scrub4` | `T1_1d_col_parity` | `1.56%` | `852,992` | `39.694` | `40.283` | `1.28×` |
| `S64x128_scrub4` | `T2_2d_xor_scrub` | `2.34%` | `853,504` | `86.511` | `86.609` | `2.80×` |
| `S64x128_scrub4` | `T3_full_mirror_dmr` | `100.00%` | `1,703,936` | `56.380` | `63.788` | `1.82×` |
| `S64x128_scrub8` | `T0_undo_only` | `0.00%` | `262,144` | `30.847` | `35.865` | `1.00×` |
| `S64x128_scrub8` | `T1_1d_col_parity` | `1.56%` | `590,848` | `35.780` | `36.199` | `1.16×` |
| `S64x128_scrub8` | `T2_2d_xor_scrub` | `2.34%` | `591,360` | `81.624` | `89.028` | `2.65×` |
| `S64x128_scrub8` | `T3_full_mirror_dmr` | `100.00%` | `1,179,648` | `53.298` | `53.326` | `1.73×` |
| `S128x256_scrub1` | `T0_undo_only` | `0.00%` | `1,048,576` | `155.116` | `162.968` | `1.00×` |
| `S128x256_scrub1` | `T1_1d_col_parity` | `0.78%` | `9,701,376` | `276.099` | `319.148` | `1.78×` |
| `S128x256_scrub1` | `T2_2d_xor_scrub` | `1.17%` | `9,702,400` | `508.511` | `543.473` | `3.28×` |
| `S128x256_scrub1` | `T3_full_mirror_dmr` | `100.00%` | `19,398,656` | `347.408` | `371.227` | `2.24×` |
| `S128x256_scrub4` | `T0_undo_only` | `0.00%` | `1,048,576` | `151.626` | `158.364` | `1.00×` |
| `S128x256_scrub4` | `T1_1d_col_parity` | `0.78%` | `3,409,920` | `181.490` | `192.311` | `1.20×` |
| `S128x256_scrub4` | `T2_2d_xor_scrub` | `1.17%` | `3,410,944` | `380.197` | `419.566` | `2.51×` |
| `S128x256_scrub4` | `T3_full_mirror_dmr` | `100.00%` | `6,815,744` | `262.744` | `275.160` | `1.73×` |
| `S128x256_scrub8` | `T0_undo_only` | `0.00%` | `1,048,576` | `151.734` | `156.960` | `1.00×` |
| `S128x256_scrub8` | `T1_1d_col_parity` | `0.78%` | `2,361,344` | `170.113` | `176.280` | `1.12×` |
| `S128x256_scrub8` | `T2_2d_xor_scrub` | `1.17%` | `2,362,368` | `364.941` | `373.774` | `2.41×` |
| `S128x256_scrub8` | `T3_full_mirror_dmr` | `100.00%` | `4,718,592` | `249.152` | `261.697` | `1.64×` |

---

## C — Conclusions & Honest Trade-Offs

1. **H1 & H2 Confirmed:** `T2_2d_xor_scrub` closes the `v9.1` non-dirty silent bit-flip gap with **`2.34%`** metadata at `64×128` (`42.7×` smaller than `T3`) and **`1.17%`** at `128×256` (`85.3×` smaller than `T3`), repairing arbitrary 64-bit single-word bursts bit-exactly (`ora=1`) and flagging 2-word same-row corruptions (`det=2`, `silent=0`).
2. **H3 Confirmed (Honest Blind Spot):** The 4-corner identical-mask rectangle fault cleanly proves the algebraic boundary of linear 2D-XOR parity (`silent=1` on `T1`/`T2`; only `T3_full_mirror_dmr` or higher-distance RS/CRC-per-row codes catch it).
3. **H4 Confirmed (Honest CPU-L2 Latency Trade-Off):** While `T2` halves total memory traffic vs `T3` (`3.41 MB` vs `6.82 MB` at `S128x256_scrub4`) and uses `85.3×` less ECC memory, on this L2-resident CPU benchmark (`state + mirror <= 512 KB < 2 MB L2`), `T2` runs at `2.41×–2.51× T0` (`364.9–380.2 µs`) vs `T3`'s `1.64×–1.73× T0` (`249.2–262.7 µs`) because `T2` performs an extra `row_p[i] ^= delta` store per strided dirty write. On HBM/SRAM-capacity-bound GPUs or larger working sets exceeding L2, `T2`'s `1.17%` capacity overhead and `2.00×` traffic savings dominate; for small L2-resident critical tables, `T3` is faster if 100% capacity is affordable.

---

## U — Unresolved Scope Boundaries & Next Directions

- **Not Cryptographic / Byzantine Fault Tolerance:** 2D-XOR ECC protects against random hardware/cosmic-ray single-word bursts and detects 2-word row/col faults; it does **not** defend against an adversarial attacker crafting 4-corner identical-mask collisions (which requires keyed MACs or Reed-Solomon / CRC-augmented rows).
- **Physical GPU Validation Pending (`physical_gpu_ready = false`):** Warp-shuffle row-XOR reductions (`__shfl_xor_sync`) and async DMA scrubbing in CUDA SM80+ remain to be benchmarked on real GPU hardware.
- **Next Logical Step (`v9.3`):** Combine `v9.2`'s 2D-XOR ECC scrub with a **Row-CRC32C / Reed-Solomon Hybrid Tier (`T2+`)** or **Adaptive Scrub-Interval Controller** driven by the `v9.1` forgetting-factor telemetry engine, plus out-of-L2 (`> 4 MB`) memory-bandwidth-bound Pareto benchmarks.
