# GPU-Native OS v9.1 (`GNO-RESILIENT-FORGETTING-OS`)

Resilient Online Self-Bootstrapping & Fault-Isolation Architecture combining:
1. **Exponential Forgetting-Factor + Telemetry-Quarantine Online Compiler (`ResilientForgettingOS`)**:
   - Eliminates v9.0's Phase-1 warm-start negative transfer (`38.87% → 0.00%`) via offline age discounting (`offline_weight=0.05`) + prior-anchored weighted Ridge (`ridge_alpha=1.5`) + exponential forgetting (`gamma=0.88`).
   - Hard-quarantines corrupted latency-spike telemetry (`> 5×` residual deviation, `quarantine_delta=1.60` in log-space) before model refitting, preventing `30×` telemetry spikes from poisoning compiler weights.
2. **Generational-Handle Capability Isolation & Fault-Injection Harness (`gno_v91_fault_iso.c`)**:
   - Enforces `[32b generation | 32b slot]` generational handles + per-actor owner capabilities, $O(K_{\text{dirty}})$ differential undo-log recovery on dirty speculative bit-flips, and per-actor XOR parity detection for silent non-dirty bit-flips.

> **Scope & Hardware Disclosure (`physical_gpu_ready = false`)**: All latency numbers are **CPU-emulated** on `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 vCPUs, AVX-512, `gcc`, `Python 3.11.2`, `numpy 2.1.3`). Functional isolation, transactional rollback, and parity detection are explicitly separated from hardware ECC/Byzantine fault tolerance and cryptographic security.

## Experimental Charter (H / T / D / C / U)

- **H (Falsifiable Hypotheses)**:
  - **H1 (Negative-Transfer Elimination)**: Offline age discounting (`0.05`) + prior-anchored weighted Ridge eliminates v9.0's Phase-1 warm-start regret spike (`38.87% → 0.00%`) on clean telemetry with `0` false-positive quarantines.
  - **H2 (Adversarial Telemetry-Spike Immunity)**: Under `25%` injected `30×` latency-spike outliers (phases 2, 5, 8 of the 12-phase lifecycle), hard residual quarantine (`quarantine_delta=1.60`) catches `3/3` spikes and holds cumulative regret `< 10%` while unprotected v9.0 degrades to `22–36%` cumulative (`192–345%` max phase regret).
  - **H3 (Generational Capability Isolation & Honest ECC Boundary)**: `libgno_v91.so` rejects `100%` of stale-generation UAF (`64/64`) and cross-actor capability writes (`64/64`) with `0` victim corruption, rolls back dirty speculative bit-flips bit-exactly (`1/1`), and explicitly detects (rather than masking) silent non-dirty bit-flips via per-actor XOR parity.
- **T (Verification Method, Environment, Samples, Stopping)**:
  - **Part A**: 12-phase streaming lifecycle + 4 unseen `N=128, L=16` scale-shift workloads under `clean_0pct_spikes` and `corrupted_25pct_30x_spikes` (`trials=2` median P50 per config).
  - **Part B**: 4 fault-injection scenarios (`N=64, K_total=512, live=128, dirty=8`) verified against `python_fault_iso_oracle`.
  - **Regression**: `62/62` tests PASS (`23.22s`, `sys.modules["sympy"] = None`).
- **D (PASS / FAIL / UNCERTAIN Criteria)**:
  - **PASS**: `0` false-positive quarantines on clean telemetry; `3/3` spikes quarantined on corrupted telemetry; `v91_warm_resil` cuts Phase-1 regret vs `v90_warm_unprot`; both `v91` policies beat unprotected `v90` under `25%` `30×` spikes; `100%` UAF/cross-actor rejection and dirty bit-flip recovery.
- **C (Competing Hypotheses / Honest Trade-Offs & Scope Boundaries)**:
  - *Clean Scale-Shift Trade-Off*: Stronger prior shrinkage (`ridge_alpha=1.5`) trades a small clean-case `N=128, L=16` margin (`690.09 µs` vs `v90_warm_unprot` `672.80 µs`, `+2.6%`) in exchange for `5.5%` faster corrupted-case scale shift (`689.30` vs `729.52 µs`) and `1.26×` faster corrupted lifecycle (`2,969.53` vs `3,740.16 µs`).
  - *Silent Non-Dirty Bit-Flip Boundary*: Differential undo-logging (`undo_bytes=4096`) only backs up dirty actors; a silent bit-flip in a non-dirty live actor corrupts the final digest (`digest_matches_oracle=0`) and is caught by per-actor XOR parity (`silent_nondirty_detected=1`), confirming that transactional isolation is not a substitute for hardware ECC/TMR.
- **U (Measurement Uncertainty)**:
  - Shared-tenant Xeon container jitter (`~2–5%` P50 variance); fixed seeds (`890`, `9191`, `9501–9604`).

## Verified Results

### Part A: Clean vs. 25% 30× Spike-Injected Telemetry

| Telemetry Mode | Policy | Lifecycle Cum | Cum Regret | Phase-1 Regret | Max Phase Regret | Scale `N=128` GM | Quarantined |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean (`0%` spikes) | `v90_warm_unprot` | `2,939.44 µs` | `6.73%` | `38.87%` | `38.87%` | `672.80 µs` | `0` |
| Clean (`0%` spikes) | `v90_cold_unprot` | `2,890.49 µs` | `4.95%` | `0.00%` | `17.24%` | `664.09 µs` | `0` |
| Clean (`0%` spikes) | **`v91_warm_resil`** | **`2,895.84 µs`** | **`5.14%`** | **`0.00%`** | **`17.24%`** | `690.09 µs` | **`0`** |
| Clean (`0%` spikes) | **`v91_cold_resil`** | `2,943.00 µs` | `6.86%` | `0.00%` | `19.69%` | `688.85 µs` | **`0`** |
| Corrupted (`25%` 30×) | `v90_warm_unprot` | `3,740.16 µs` | `35.80%` | `38.87%` | `192.72%` | `729.52 µs` | `0` |
| Corrupted (`25%` 30×) | `v90_cold_unprot` | `3,369.68 µs` | `22.35%` | `0.00%` | `344.64%` | `681.69 µs` | `0` |
| Corrupted (`25%` 30×) | **`v91_warm_resil`** | **`2,969.53 µs`** | **`7.82%`** | **`0.00%`** | **`26.15%`** | **`689.30 µs`** | **`3 / 3`** |
| Corrupted (`25%` 30×) | **`v91_cold_resil`** | **`2,932.25 µs`** | **`6.47%`** | **`0.00%`** | **`19.69%`** | `690.09 µs` | **`3 / 3`** |

### Part B: Generational-Handle Isolation & Fault-Injection Audit (`libgno_v91.so`)

| Scenario | UAF Rejected | Cross-Actor Rejected | Dirty Recovered | Non-Dirty Detected | Oracle Match | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| `clean_commit_no_fault` | `0/0` | `0/0` | `0` | `0` | `1` | `36.95 µs` |
| `uaf_and_cross_actor_attack` | **`64/64`** | **`64/64`** | `0` | `0` | **`1`** | `36.65 µs` |
| `dirty_bitflip_abort_recovery` | **`32/32`** | **`32/32`** | **`1`** | `0` | **`1`** | `27.26 µs` |
| `nondirty_silent_bitflip_scope_boundary` | `0/0` | `0/0` | `0` | **`1`** | `0` *(expected)* | `26.99 µs` |

## Artifacts & Checksums

- `experiments/v91/gno_v91_fault_iso.c` — Generational-handle capability isolation & fault-injection C harness.
- `experiments/v91/resilient_os_experiment.py` — Forgetting-factor + telemetry-quarantine OS and fault-isolation driver.
- `experiments/v91/forgetting-resilience-v91.csv` — SHA-256 prefix: `44f480ea2872`.
- `experiments/v91/fault-isolation-v91.csv` — SHA-256 prefix: `421419fb9f3c`.
- `tests/test_v91.py` — Negative-transfer, spike-quarantine, and fault-isolation regression tests.
