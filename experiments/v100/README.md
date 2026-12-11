# Experiment v10.0: `GNO-V10-AOSOA-MULTIWORD-BURST-ECC-OMP-122BIT` — Zero-Extra-Storage Peeling + Line-Burst Multi-Word ECC, Lock-Free OpenMP Tiled-AoSoA, & GPU Rollback-Avoidance Roofline

## H — Hypothesis
1. **Zero-Extra-Storage Multi-Word Burst Repair (`GNO-PEEL-BURST-122BIT`)**: Using the exact same ECC metadata footprint as v9.9 (`(3N + K_{\text{live}}) \times 8\text{ B}` = `0.488%` at `4 MB`, `0.342%` at `16 MB`; **0.00% extra ECC storage**), an iterative bipartite syndrome-peeling + horizontal/vertical line-burst collapse solver guarded by a **122-bit Dual-$\mathbb{F}_{2^{61}-1}^2$ atomic commit-or-rollback gate** can repair in-place:
   - `two_word_same_row` (2-word horizontal burst),
   - `row_cacheline_8word_burst` (full 64-byte / 8-word cache-line burst in one row),
   - `col_tile_8word_burst` (full 8-row AoSoA tile / HBM bank column burst),
   - `scattered_4word_burst` (4 distinct rows × 4 distinct columns with distinct masks),
   - `l_shaped_peel_5word_burst` (mixed iterative peeling + row-burst collapse),
   - `multiword_burst_storm` (8 consecutive epochs × 4-word bursts = **32 corrupted words**),
   while maintaining `0` silent corruption on all adversarial attacks (`four_corner_msb_involution`, `forged_tag_a_bypass_test`, `stale_epoch_replay_attack`) and safely detecting non-peelable $2\times 2$ colliding cycles (`non_peelable_2x2_ambiguous_collision`).
2. **Lock-Free OpenMP Row-Block Parallelism on `8×8` Tiled-AoSoA**: Partitioning `epoch_rekey_dual_avx512`, `dirty_col_update_aosoa_avx512`, and `aosoa_pass_dual_avx512` across disjoint 64-byte-aligned row-blocks `rb` enables 100% lock-free, bit-exact multi-threading, while exposing the honest crossover between OpenMP fork/join overhead (`4 MB`) and deep out-of-L2 scrub scaling (`16 MB s1`).
3. **GPU Checkpoint-Rollback Avoidance (`is_measured_gpu = 0`)**: Moving `dev_peel_burst_repair` into Phase 6 of the SM80+ persistent cooperative CUDA kernel eliminates `+2S` HBM checkpoint-reload traffic per multi-word burst event (`+16S` across 8 bursts), achieving **`1.7529×`** lower total HBM traffic than v9.9 single-word ECC with rollback and **`50.0230×`** lower than `Poly1305` + rollback at `1 GB`.

## T — Treatment & Implementation
- `experiments/v100/gno_v100_peel_burst_omp.c` (`libgno_v100.so`, `gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC`, **0 warnings**; `-mno-avx512ifma` portable fallback also **0 warnings**):
  - 6 tiers: `T2p_rowmajor_unkeyed` (`0`-bit), `T2a122_aosoa_v99_single_ecc` (v9.9 single-word ECC baseline), `T2a122_aosoa_peel_scalar`, `T2a122_aosoa_peel_simd_1T`, `T2a122_aosoa_peel_simd_omp` (2T OpenMP), `T2a122_aosoa_peel_adaptive_omp` (+ reactive `Adaptive_S8_S1`).
  - Atomic undo-logged peeling solver with 122-bit epoch-rotated Dual-$\mathbb{F}_{2^{61}-1}^2$ commit gate (verifies 100% of touched rows on both lanes AND 0 untouched rows with tag mismatches).
- `experiments/v100/peel_burst_experiment.py`: Part A (`peel-burst-equivalence-v100.csv`, 66 rows across 6 tiers × 11 fault/attack modes) and Part B (`out-of-l2-omp-scaling-v100.csv`, 24 rows at `4 MB` and `16 MB`, `5` trials) verified against an independent exact $\bmod\ 2^{64}$ scalar Python oracle (`SplitMix64` digest).
- `experiments/v100/gno_v100_cuda_peel_burst.cu`: Reference CUDA SM80+ host-CPU-free persistent cooperative kernel with device-resident `dev_peel_burst_repair` (`g++ -x c++ -fsyntax-only -Wall -Wextra`, **0 warnings**, `physical_gpu_ready = false`).
- `experiments/v100/peel_burst_roofline_v100.py`: Analytical HBM3 (`H100 SXM5`) & HBM3e (`B200`) multi-word burst rollback-avoidance roofline (`peel-burst-roofline-v100.csv`, 24 rows, `is_measured_gpu = 0`, `physical_gpu_ready = false`).
- `tests/test_v100.py`: Unit & property tests (**4/4 PASS in `0.160s`**, SymPy-free).

## D — Data & Measured Results
Hardware / Environment: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 vCPUs, `avx512f`, `avx512ifma`, `avx512vl`, 2 MB L2/core), `gcc 12.2.0`, `Python 3.11.2`, `numpy 2.1.3`, `OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=0`, **`physical_gpu_ready = false`**.

### Part A — Multi-Word Peeling ECC & Adversarial Matrix (`peel-burst-equivalence-v100.csv`, `64×128 = 64 KB`, `seed=10001`)
- **100% bit-exact equivalence** across `T2a122_aosoa_peel_scalar` (1T), `T2a122_aosoa_peel_simd_1T`, `T2a122_aosoa_peel_simd_omp` (2T), `T2a122_aosoa_peel_adaptive_omp` (2T), and the Python oracle (`0xa6a6fcfd2ff3f6e1`) — including non-multiple-of-8 shapes (`19×37`, `11×1035`) and 16 random key pairs.

| Fault / Attack Mode | v9.9 Single-Word ECC (`tier=1`) | v10.0 Peeling Tiers (`tiers 2..5`) | Digest (`tiers 2..5`) |
|---|---|---|---|
| `none` | `rep=0, det=0, ora=1, sil=0` | `rep=0, ev=0, det=0, ora=1, sil=0` | `0xa6a6fcfd2ff3f6e1` |
| `single_word_64bit_burst` | `rep=1, det=0, ora=1, sil=0` | `rep=1, ev=1, det=0, ora=1, sil=0` | `0xa6a6fcfd2ff3f6e1` |
| `two_word_same_row` | `rep=0, det=2, ora=0, sil=0` | **`rep=2, ev=1, det=0, ora=1, sil=0`** | `0xa6a6fcfd2ff3f6e1` |
| `row_cacheline_8word_burst` | `rep=0, det=2, ora=0, sil=0` | **`rep=8, ev=1, det=0, ora=1, sil=0`** | `0xa6a6fcfd2ff3f6e1` |
| `col_tile_8word_burst` | `rep=0, det=2, ora=0, sil=0` | **`rep=8, ev=1, det=0, ora=1, sil=0`** | `0xa6a6fcfd2ff3f6e1` |
| `scattered_4word_burst` | `rep=0, det=2, ora=0, sil=0` | **`rep=4, ev=1, det=0, ora=1, sil=0`** | `0xa6a6fcfd2ff3f6e1` |
| `l_shaped_peel_5word_burst` | `rep=0, det=2, ora=0, sil=0` | **`rep=5, ev=1, det=0, ora=1, sil=0`** | `0xa6a6fcfd2ff3f6e1` |
| `four_corner_msb_involution` | `rep=0, det=2, ora=0, sil=0` | `rep=0, ev=0, det>=1, ora=0, sil=0` | `0x9cf2dfa7b931a054` |
| `forged_tag_a_bypass_test` | `rep=0, det=2, ora=0, sil=0` | `rep=0, ev=0, det>=1, ora=0, sil=0` | `0x9cf2dfa7b931a054` |
| `stale_epoch_replay_attack` | `rep=0, det=2, ora=0, sil=0` | `rep=0, ev=0, det>=1, ora=0, sil=0` | `0xdbc6fc3478598d29` |
| `non_peelable_2x2_ambiguous_collision` | `rep=0, det=2, ora=0, sil=0` | `rep=0, ev=0, det>=1, ora=0, sil=0` | `0xe5da35966948d9c1` |

### Part B — Out-of-L2 `4 MB` & `16 MB` OpenMP Scaling & Multi-Word Burst Storm (`out-of-l2-omp-scaling-v100.csv`, `5` trials)
| Size | Scenario | Policy | Tier | Threads | Scrubs | P50 (µs) | P95 (µs) | Rep / Ev / Det / Ora |
|---|---|---|---|---:|---:|---:|---:|---|
| 4 MB | `clean_steady` | `s8` | `T2a122_aosoa_peel_simd_1T` | 1 | 8 | **4,850.88** | 4,911.15 | 0 / 0 / 0 / 1 |
| 4 MB | `clean_steady` | `s8` | `T2a122_aosoa_peel_simd_omp` | 2 | 8 | 9,036.05 | 11,656.21 | 0 / 0 / 0 / 1 |
| 4 MB | `multiword_burst_storm` | `s1` | `T2a122_aosoa_v99_single_ecc` | 1 | 64 | 35,510.44 | 41,986.32 | **0 / 0 / 57 / 0 (FAIL)** |
| 4 MB | `multiword_burst_storm` | `s8` | `T2a122_aosoa_peel_simd_omp` | 2 | 8 | 17,278.29 | 31,526.59 | **4 / 1 / 7 / 0 (FAIL)** |
| 4 MB | `multiword_burst_storm` | `s1` | `T2a122_aosoa_peel_simd_omp` | 2 | 64 | 59,232.83 | 60,215.09 | **32 / 8 / 0 / 1 (PASS)** |
| 4 MB | `multiword_burst_storm` | `adaptive` | **`T2a122_aosoa_peel_adaptive_omp`** | 2 | **19** | **20,140.34** | 22,409.44 | **32 / 8 / 0 / 1 (PASS)** |
| 16 MB | `clean_steady` | `s1` | `T2p_rowmajor_unkeyed` | 1 | 32 | 162,353.78 | 177,562.24 | 0 / 0 / 0 / 1 |
| 16 MB | `clean_steady` | `s1` | `T2a122_aosoa_v99_single_ecc` | 1 | 32 | 226,762.67 | 244,019.98 | 0 / 0 / 0 / 1 |
| 16 MB | `clean_steady` | `s1` | `T2a122_aosoa_peel_simd_1T` | 1 | 32 | 109,946.20 | 140,947.66 | 0 / 0 / 0 / 1 |
| 16 MB | `clean_steady` | `s1` | **`T2a122_aosoa_peel_simd_omp`** | 2 | 32 | **99,630.39** | 118,825.01 | 0 / 0 / 0 / 1 |

### Part C — GPU Multi-Word Burst Rollback-Avoidance Roofline (`peel-burst-roofline-v100.csv`, `is_measured_gpu = 0`, `physical_gpu_ready = false`)
At `1 GB` (`131072 × 1024`, `epochs = 64`, `dirty = 16`, `8` multi-word burst events, 80% eff. HBM):
- **`v99_aosoa_single_ecc_rollback`**: `19` scrubs, `8` rollbacks (`+16S` reload), `38,144.00 MB` total HBM (`14,924.21 µs` H100 / `6,249.51 µs` B200).
- **`v100_aosoa_peel_burst_static_s1`**: `64` scrubs, `0` rollbacks, `67,840.25 MB` total HBM (`26,543.16 µs` H100 / `11,114.95 µs` B200).
- **`v100_aosoa_peel_burst_adaptive_S8_S1`**: `19` scrubs, `0` rollbacks, `0.00%` extra ECC storage, `0.25 MB` (`0.001149%`) MAC recheck, **`21,760.25 MB`** total HBM (**`1.7529×` faster** than v9.9 rollback, **`3.1176×` faster** than static `s1`, **`50.0230×` faster** than `Poly1305` rollback; `8,513.91 µs` H100 / `3,565.20 µs` B200).
- **`Poly1305_row_mac_rollback_ref`**: `19` scrubs, `8` rollbacks, `1,088,512.00 MB` total HBM (`425,890.88 µs` H100 / `178,341.81 µs` B200).

## C — Conclusions & Honest Trade-Offs
- **Zero-Extra-Storage Multi-Word ECC Breakthrough**: v10.0 repairs 2-word, full 8-word 64B cache-line, full 8-row AoSoA tile column, 4-word scattered, 5-word L-shaped peeling bursts, and a **32-word `multiword_burst_storm`** in-place with **0.00% extra ECC storage** (`3.37×` fewer scrubs and `2.94×` lower latency than static `s1` under `Adaptive_S8_S1`).
- **Honest OpenMP Crossover**: On this 2-vCPU KVM container (`OMP_WAIT_POLICY=PASSIVE`), `4 MB` per-epoch work (~75 µs) is too fine-grained for OpenMP fork/join (`1T` `4,850.88 µs` beats `2T` `9,036.05 µs`), whereas at `16 MB s1` (deep out-of-L2 scrub), `2T` OpenMP (`99,630.39 µs`) beats `1T` (`109,946.20 µs`, `1.104×`), v9.9 baseline (`2.276×`), and unkeyed row-major `T2p` (`0.614×`).
- **Honest Peeling Scope Boundary**: Non-peelable $2\times 2$ colliding rectangles (4-cycles where iterative peeling stalls) cannot be repaired in-place; the atomic undo log reverts all tentative writes and falls back to checkpoint rollback with `0` silent corruption.

## U — Uncertainty, Scope Boundaries & Reproducibility
- **Physical GPU Status**: `physical_gpu_ready = false` and `is_measured_gpu = 0` for all CUDA/HBM roofline projections.
- **Security Scope Boundary**: Epoch-rotated 122-bit MAC + peeling ECC assumes epoch counters and key material remain inside the trusted GPU/enclave TCB and does not replace multi-node BFT consensus.

### SHA-256 Checksums
```
579b8c540fc75c8d8e165100648c6459da523307f80d411e513a8b3c5663856d  experiments/v100/__init__.py
51ff18c9e5a81d4bf2feb7bd4d0cf87f3398611201706086cbce41677e4ad70f  experiments/v100/gno_v100_peel_burst_omp.c
063c1ebde12e6f405ad4f0722095bc22b54464f0f29effdc8c6aace615d74d06  experiments/v100/gno_v100_cuda_peel_burst.cu
21acf195ff82b4351c2c5ac7a403bb9f766d9bb4c8d0ec11f52ba21d3def482c  experiments/v100/peel_burst_experiment.py
5cb03c3a532e5cf16deedd21c8ef853a3da811e09ff3d921a60a9abb335b7627  experiments/v100/peel_burst_roofline_v100.py
12157e9d9fda2d27639aedb604083a91208da91dcca310ef6fd02c6f99a271f8  experiments/v100/peel-burst-equivalence-v100.csv
5c251b209f7ac2ef2903dd6dc4cf4c4c8d9d81816f6a39817e5e14b8f5f628ba  experiments/v100/out-of-l2-omp-scaling-v100.csv
63b661ce486d95509013b70cdb591c839b830ea2de42ddba1a537b97e4d3f5ef  experiments/v100/peel-burst-roofline-v100.csv
5f3d62b03da0ca23a8cb2923690a878ecaa6658d0b128911afadcd0cdcfb9985  tests/test_v100.py
```

### Reproduce
```bash
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 experiments/v100/peel_burst_experiment.py
python3 experiments/v100/peel_burst_roofline_v100.py
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 python3 -m unittest -v tests/test_v100.py
```
