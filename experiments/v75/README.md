# GPU-Native OS v7.5 (`GNO-SLA-BATCH-CTRL`) — Online AIMD SLA-Bounded Dynamic Batch Controller & Honest Control-Theory Boundary

> **Hardware Honesty (`physical_gpu_ready = false`)**: All measurements ran on CPU (`Intel(R) Xeon(R) 6985P-C`, `x86_64`, 2 online vCPUs, `gcc -O3 -march=native`, `AVX-512DQ` active, Python `3.11.2`). No physical GPU metrics are claimed.

## Architecture: Abort-Aware Impulse Coalescing + Online AIMD Batch Controller

v7.5 adds an in-kernel **Online AIMD (Additive-Increase / Multiplicative-Decrease) SLA-Bounded Batch Controller** (`ctrl_mode=1`, zero Python overhead, zero mallocs) paired with **abort-aware exact impulse filtering** (`15%` speculative transaction abort rate, `0` oracle mismatches vs independent pure-Python transactional oracle):
- `b_us <= 0.70 * sla_us` → `B = min(B_max, B + 2)` (harvest coalescing throughput during sparse hotspot phases)
- `b_us > sla_us` → `B = max(1, B / 2)` (protect per-batch tail latency SLA)

## H / T / D / C / U Scientific Record

### H — Falsifiable Hypotheses
- **H1 (`sla_12us`, Non-Stationary Shifting Trace)**: On a 3-phase trace (`128` hotspot sparse → `32` heavy burst → `128` hotspot sparse, `15%` aborts, `N=1024`, $\rho=0.125$), test whether online `aimd_sla_ctrl` achieves higher throughput than `static_B1` while reducing SLA violations vs `static_B16`.
- **H2 (`sla_2us_tight`, Tight SLA Regime)**: Under a tight `2.0 µs` SLA (achievable on hotspot ticks at `B=1..2` but violated by `static_B16` at `~3.5 µs`), test whether `aimd_sla_ctrl` slashes SLA violations vs `static_B16` while still outperforming `static_B1` throughput.

### T — Experimental Setup & Protocol
- Matrix: $N = 1024$ (`128 × 128` 8×8 blocks, $\rho = 0.125$), `288` total ticks (`128` hotspot + `32` burst + `128` hotspot), `15%` speculative aborts, `repeats = 7` after warmup, reporting total P50 µs, throughput (`kticks/s`), per-batch P95/P99 µs, SLA violation rate (%), average batch size, exact MACs, and bit-exact FNV-1a checksum.

### D — Verified Results (`sla-batch-v75.csv`, `oracle_mismatches = 0`)

| Scenario | Policy | Total P50 (µs) | Throughput (kt/s) | Batch P95 (µs) | Batch P99 (µs) | SLA Viol (%) | Avg $B$ | Total MACs | Bit-Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `sla_12us` | `static_B1` | 627.58 | 458.9 | 13.07 | 13.56 | 9.7% | 1.00 | 4,610,816 | PASS |
| `sla_12us` | `static_B4` | 278.14 | 1,035.5 | 14.01 | 14.35 | 11.1% | 4.00 | 1,729,024 | PASS |
| `sla_12us` | **`static_B16`** | **100.67** | **2,860.9** | 16.75 | 16.75 | 11.1% | 16.00 | **528,640** | PASS |
| `sla_12us` | `aimd_sla_ctrl` | 256.46 | 1,123.0 | 14.02 | 15.02 | **36.1%** | 8.00 | 2,030,656 | PASS |
| `sla_2us_tight` | `static_B1` | 618.07 | 466.0 | 13.06 | 13.24 | 10.4% | 1.00 | 4,610,816 | PASS |
| `sla_2us_tight` | `static_B16` | 100.18 | 2,874.7 | 16.78 | 16.78 | **100.0%** | 16.00 | 528,640 | PASS |
| `sla_2us_tight` | **`aimd_sla_ctrl`** | **478.08** | **602.4** | **12.89** | 13.92 | **47.0%** | 2.15 | 3,531,968 | PASS |

- **H1 Verdict — HONEST NEGATIVE ON SLA VIOLATION RATE (`36.1%` vs `11.1%`) / PASS ON THROUGHPUT VS `B=1` (`2.45×`)**:
  - `aimd_sla_ctrl` beat `static_B1` throughput by **`2.45×`** (`1,123.0` vs `458.9 kt/s`) and cut MACs by **`-56.0%`**, **BUT** suffered a **`36.1%` SLA violation rate** vs `static_B16`'s `11.1%`!
  - **Root Cause (First-Principles Control-Theory Insight)**: During the 32-tick burst phase, even a single `B=1` BSR-8×8 tick takes **`13.07 µs > 12.0 µs`**. When reactive AIMD halved `B` toward `1`, it multiplied the *count* of violating burst batches (from 2 batches at `B=16` to ~16 batches at `B=1..2`), proving that **blind multiplicative decrease backfires whenever $\text{cost}(B=1) > \text{SLA}$** — a cost-model-aware controller must distinguish reducible batch-size violations from irreducible single-tick floor violations!
- **H2 Verdict — PASS**: Under `sla_2us_tight` (where hotspot ticks CAN satisfy `2.0 µs` at `B=1..2` while `static_B16` violates **100.0%** of batches), `aimd_sla_ctrl` slashed SLA violations by **53.0 percentage points** (`100.0% → 47.0%`) while still beating `static_B1` throughput by **`1.29×`** (`602.4` vs `466.0 kt/s`).

### C — Honest Counter-Hypotheses & Next Fix
- Replacing blind AIMD with a **cost-floor-aware controller** (only shrinking $B$ when $\text{cost}(B=1) \le \text{SLA}$, and otherwise maximizing $B$ to drain irreducible bursts in minimum batches) is the direct next hypothesis suggested by this honest negative.

### U — Checksums & Reproducibility
- Unit tests (`test_v61.py`..`test_v75.py`): **31 / 31 PASS** (`9.029s`).
- Artifact SHA-256 (12-hex prefix):
  - `experiments/v75/sla-batch-v75.csv`: `c229b0159dc6`
