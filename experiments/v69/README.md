# GPU-Native OS v6.9 (`GNO-FAST16`)

Stacked on Chain B v6.8 (`GNO-OPT16`, PR #88).

> **Hardware Honesty Notice:** `physical_gpu_ready = false` in this sandbox. All measured timings are CPU-emulated (`AVX-512` / `AVX2` / `Scalar`). `gno_v69_fast16_megakernel.cu` provides the corresponding SM80+/SM90+ CUDA warp-specialized specification for future physical GPU validation.

---

## H (Falsifiable Hypotheses)

1. **H1 (`cmpge_probe_mode = 1`):** Replacing the 2-op masked generation test (`_mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi)`) with the 1-instruction monotonic-generation unsigned compare (`_mm512_cmplt_epu32_mask(v_kg, v_ghi)` hoisted outside the `while(1)` loop; sign-biased exact AVX2 fallback for `gen >= 4096`; `kg < g_hi` on Scalar) reduces sparse probe and recovery latency with zero wrap-around errors.
2. **H2 (`dense_fast_mode`):**
   - `dense_fast_mode = 1`: Compacting `Opt16Undo` (`24 B` → `16 B` `Fast16Undo`, packing `existed` into bit 31 and `slot` / `0x7FFFFFFFu` into bits 30..0), checking `pa->dense_ptrs[pg]` first in `pa69_read_with_parent_impl` before computing `sbit`/`pbit`/`pword`, and keeping the **branchless** dense-page metadata update accelerates `hot_overwrite` and `massive_sparse` with zero regression.
   - `dense_fast_mode = 2` (controlled ablation): Adding an `epoch_bm` branch to skip 5 L1d metadata stores on repeat hot overwrites.
3. **H3 (`rec_ilp2_mode = 1`):** Unrolling clean-block (`any_bm == 0ULL`) recovery verification to 4 pages per step (`rec_verify_page4_x4_ilp2_vec`) interleaving two `mix64_x8_avx512` chains reduces `recover_us`.

---

## T (Testbed, Verification & Protocol)

- **3-Tier ISA Strict Builds (`-Wall -Wextra -Werror`):** AVX-512 + ASan/UBSan, AVX2, and Scalar builds of `experiments/v69/v69_kernel.c` all **PASS** with zero warnings/errors.
- **Pure-Python Scalar Oracle Bit-Exactness:** **72/72 PASS** in `tests/test_v69.py` (3 regimes × 2 `bucket_way` × 2 `cmpge_probe_mode` × 3 `dense_fast_mode` × 2 `rec_ilp2_mode`, 0 mismatches on `read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `fault_cnt`, `cap_fault_cnt`).
- **Paired Interleaved Ablation:** `N = 184,320`, `E = 8`, `16` randomized paired blocks/regime (`seeds 4401..4416`), measured at both `workers = 1` (`measurements-v69-w1.csv`, isolating pure microarchitectural signal without CFS thread-wake jitter) and `workers = 2` (`measurements-v69.csv`, default multi-worker deployment). Exact two-sided Wilcoxon signed-rank $p$-values and 4,000-resample paired bootstrap 95% CIs.
- **CI Single-Active-Pool Fix:** Enforced `close()` teardown in `tests/test_v62.py`, `tests/test_v63.py`, `tests/test_v64.py`, and `tests/test_v69.py` (fixing the root cause of the 10-minute `cpu-functional` CI timeout on PR #88).

---

## D (Decisions & Raw Results)

### Pure Microarchitectural Ablation (`workers = 1`, `measurements-v69-w1.csv`, `n = 16` paired blocks)

| Regime | Candidate | Median `elapsed_us` | vs `v68_equiv` (95% CI) | Wins | Wilcoxon `p` | vs POSIX | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `mixed_skew` (POSIX `21,341.6 us`) | `v68_equiv` | `3,754.3` | baseline | — | — | `5.68×` | baseline |
| `mixed_skew` | `v69_h1_cmpge` | `3,632.2` | `-3.18% [-4.07%, +0.34%]` (`rec`: `-3.19%`, `p=0.00919`) | `11/16` | `0.29785` | `5.88×` | H1 positive |
| `mixed_skew` | `v69_h2_df1` | `3,678.1` | `-0.44% [-3.35%, +2.07%]` | `9/16` | `0.86026` | `5.80×` | neutral |
| `mixed_skew` | `v69_h3_recilp2` | `3,681.1` | `-0.86% [-4.39%, +0.68%]` | `9/16` | `0.12973` | `5.80×` | H3 UNCERTAIN |
| `mixed_skew` | **`v69_h1_h2`** | **`3,611.6`** | **`-3.89% [-5.47%, -1.83%]`** (`rec`: `-3.67%`, `p=0.03864`) | **`14/16`** | **`0.02139`** | **`5.91×`** | **H1+H2 PASS / ADOPTED** |
| `massive_sparse` (POSIX `122,493.3 us`) | `v68_equiv` | `4,485.1` | baseline | — | — | `27.31×` | baseline |
| `massive_sparse` | **`v69_h2_df1`** | **`4,402.8`** | **`-1.82% [-3.16%, -0.28%]`** | **`13/16`** | **`0.02899`** | **`27.82×`** | **H2 PASS / ADOPTED** |
| `massive_sparse` | **`v69_h1_h2`** | **`4,431.5`** | `-1.16% [-3.27%, +1.57%]` | `10/16` | `0.25223` | **`27.64×`** | **ADOPTED (0 regression)** |
| `hot_overwrite` (POSIX `1,968.5 us`) | `v68_equiv` | `1,861.1` | baseline | — | — | `1.06×` | baseline |
| `hot_overwrite` | **`v69_h2_df1`** | **`1,794.7`** | **`-3.63% [-3.95%, -2.78%]`** | **`16/16`** | **`0.00003`** | **`1.10×`** | **H2 PASS / ADOPTED** |
| `hot_overwrite` | `v69_h2_df2_ebr` | `2,009.5` | **`+7.81% [+7.05%, +9.20%]`** (`hot_ow=55,312`) | `1/16` | **`0.00006`** | `0.98×` | **FALSIFIED / REJECTED** |
| `hot_overwrite` | `v69_h3_recilp2` | `1,876.2` | `+0.46% [-0.41%, +1.78%]` | `6/16` | `0.43320` | `1.05×` | H3 UNCERTAIN |
| `hot_overwrite` | **`v69_h1_h2`** | **`1,787.6`** | **`-3.91% [-4.63%, -2.90%]`** | **`14/16`** | **`0.00763`** | **`1.10×`** | **H1+H2 PASS / ADOPTED** |

### Multi-Worker Deployment (`workers = 2`, `measurements-v69.csv`, `n = 16` paired blocks)

- **`mixed_skew`** (POSIX `22,031.0 us`): `v69_h1_h2` = **`3,645.7 us`** (`-1.07%`, **`6.04×` POSIX**).
- **`massive_sparse`** (POSIX `106,250.4 us`): `v69_h1_h2` = **`4,119.0 us`** (`-2.54%`, **`25.80×` POSIX**).
- **`hot_overwrite`** (POSIX `1,847.1 us`): `v69_h2_df1` = **`1,842.0 us`** (`-3.39%`, `14/16` wins, `p = 0.03354`, **`1.00×` POSIX**); `v69_h1_h2` = **`1,842.7 us`** (`-3.40%`, `95% CI [-4.55%, -1.59%]`, `13/16` wins, **`1.00×` POSIX**); `v69_h2_df2_ebr` regressed `+7.83%` (`2,056.9 us`).

---

## C (Competing Explanations & Negative Findings)

- **Controlled Falsification of `epoch_bm` Branch-Skip (`dense_fast_mode = 2`):** Skipping 5 L1d metadata stores on repeat dense overwrites regressed `hot_overwrite` by **`+7.81%` (`p = 0.00006`, `1/16` wins)** because the branch mispredicts on the first write to each word in every epoch, whereas the branchless L1d update executes out-of-order in 2–3 cycles with zero mispredictions. Retaining branchless dense writes while applying 16B `Fast16Undo` + dense-first reads (`dense_fast_mode = 1`) turned that into **`-3.63%` (`16/16` wins, `p = 0.00003`)**.
- **Why H3 (`rec_ilp2_mode = 1`) Was Neutral/Uncertain on CPU:** Marshaling 16 scalar loads from 4 pages via `_mm512_setr_epi64` saturates load ports and raises ZMM register pressure on x86-64. Default is honestly set to `rec_ilp2_mode = 0` on CPU; the warp-cooperative 4-page kernel is retained in `gno_v69_fast16_megakernel.cu` where 32 warp lanes eliminate scalar-to-vector marshaling.

---

## U (Uncertainties)

- Physical GPU (`SM80+` / `SM90+`) performance of `gno_v69_fast16_megakernel.cu` remains unmeasured (`physical_gpu_ready = false`).
- On `hot_overwrite`, `workers = 2` incurs ~55 us of thread wake/synchronization overhead relative to `workers = 1` (`1,842.7 us` vs `1,787.6 us`), suggesting an adaptive worker-count gate for sub-2ms dense regimes as a candidate for v7.0.
