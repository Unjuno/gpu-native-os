# v05 — Dynamic batching, hybrid legal backend selection, and starvation-bounded scheduling

CPU functional model stacked on v04 (#3). Extends v04's shared-memory transaction model with arrival-time streams, urgent/interrupt priority preemption with hard aging bounds, contiguous-segment hybrid backend selection, and equal-budget policy search (random vs. elitist mutation). No hardware GPU timing, energy, or security claim.

## Run

From repository root (tested on Python 3.11.2 / NumPy 2.1.3; compatible with CI Python 3.13 / NumPy 2.3.5):

```sh
python experiments/v05/experiment.py --test --seed 905
mkdir -p runs/v05
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v05/experiment.py --seed 905 --budget 24 --reps 7 --out runs/v05/905.json --csv runs/v05/905.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v05/experiment.py --seed 906 --budget 24 --reps 7 --out runs/v05/906.json --csv runs/v05/906.csv
```

Existing output files are rejected. Do not run with `python -O` (assertions are required).

## Semantics

- Each stream item is `ScheduledTask(tid, arrival, priority, task)` where `arrival` is monotonically non-decreasing, `priority` is `0` (normal) or `1` (urgent/interrupt), and `task` is a v04 `Task(owner, regs, code)` with 32/64-bit exact modular integer semantics and per-owner word ACLs.
- **Exactness contract**: For every execution policy, `verify_against_reference` checks that `commit_order` is an exact permutation of `0..N-1` (no lost or duplicate tasks) and that `(final_memory, outcomes)` matches `v04.transactions.reference(bits, memory, rights, [stream[i].task for i in commit_order])` bit-for-bit. FIFO policies (`urgent_preempt=False`) must additionally match the original arrival order `0..N-1`.
- **Hybrid legal partitioner**: Rather than falling back all-or-nothing when a mixed wave contains heterogeneous opcodes or computed addresses, `scheduler.py` splits each ready wave into maximal contiguous order-preserving segments: homogeneous single-`XADD` runs (length >= `scan_min_len`, no injected abort) use v04 `scan_add`; short segments (length <= `serial_cutoff`) or high-contention non-scan segments use validated scalar execution or v04 `dependency_batch` / `optimistic` according to the active `Policy`.
- **Starvation-bounded urgent preemption**: When `urgent_preempt=True`, urgent tasks are admitted immediately up to `cap - 1` whenever a starving normal task (`age >= max_age` waves) is present (reserving at least 1 slot for aged normal tasks to guarantee forward progress), and up to `cap` otherwise.

## Results

Two full CPU-only runs with seeds 905 and 906. Per run, across 32-bit and 64-bit: 94 differential cases (658 backend comparisons), 6 invalid-stream negative controls rejected, and explicit starvation-bound verification passed. Zero mismatches across all 1,316 differential comparisons, all 96 search candidate evaluations (24 unique policies × 2 strategies × 2 widths × 2 runs), and all 108 holdout evaluations (1,024 tasks each, 3 regimes × 9 modes × 2 widths × 2 runs).

Environment: Intel(R) Xeon(R) 6985P-C, Linux 6.12.105+ x86_64 (glibc 2.36), Python 3.11.2, NumPy 2.1.3, CPU affinity `[0]`, `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`, clock unfixed, no GPU. Seven interleaved timing repetitions per mode on independent holdout seeds (`seed + 10000 + bits*100 + regime_idx`), separate from the 512-task `mixed_burst` training workload.

Median milliseconds across seeds 905 and 906 (range of medians, 1,024 tasks):

| Width | Regime | `serial_fifo` | `opt_fused32` | `dep32` | `scan32` | `hybrid_fifo32` | `hybrid_preempt32` | `search_random` | `search_evolution` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | `mixed_burst` | 4.772–4.903 | 20.767–21.387 | 18.496–18.577 | 21.473–21.702 | 9.063–9.068 | 8.593–8.677 | 4.629–4.944 | 7.973–8.289 |
| 32 | `contended_heavy` | 4.640–4.796 | 26.693–27.155 | 21.055–21.339 | 27.552–27.960 | 6.384–6.660 | 6.215–6.383 | 4.107–4.515 | 5.862–6.038 |
| 32 | `disjoint_burst` | 4.694–4.788 | 8.985–9.097 | 10.181–10.653 | 11.138–11.393 | 10.561–10.623 | 9.888–10.225 | 4.297–4.653 | 9.149–9.785 |
| 64 | `mixed_burst` | 4.934–4.961 | 20.561–21.137 | 18.195–18.610 | 21.318–21.654 | 9.075–9.124 | 8.585–8.901 | 4.654–5.019 | 7.973–8.152 |
| 64 | `contended_heavy` | 4.715–4.767 | 26.451–26.537 | 21.095–21.283 | 27.019–27.321 | 6.425–6.461 | 6.196–6.253 | 4.263–4.538 | 5.753–5.799 |
| 64 | `disjoint_burst` | 4.875–4.944 | 9.173–9.333 | 10.413–10.693 | 11.292–11.403 | 10.500–10.711 | 9.887–10.014 | 4.453–4.624 | 9.274–9.344 |

Key observed behaviors (1,024 tasks, 64-bit):
- **Replay reduction**: On `mixed_burst`, `hybrid_fifo32` reduced replays from 470 (`opt_fused32`) and 408 (`scan32`, all-or-nothing fallback) to **3** (2.27–2.33x faster than `opt_fused32`, peak traced memory 168.5 KiB vs. 257.8 KiB). On `contended_heavy`, `hybrid_fifo32` reduced replays from 784 (`opt_fused32`) and 158 (`dep32`, computed-address fallback) to **0** (4.11–4.12x faster than `opt_fused32`, peak traced memory 109.8 KiB vs. 254.0 KiB).
- **Interrupt response & fairness**: At identical `batch_cap=32`, `hybrid_preempt32` reduced `urgent_wait_max` from **16 waves** (`hybrid_fifo32`) to **0 waves** across all regimes while keeping normal-task `wait_p95` at **15.0 waves** and Jain's fairness index at **0.9982**.
- **Search comparison (negative/nuanced result)**: Under equal 24-candidate budgets, `search_random` consistently outperformed `search_evolution` in CPU wall-clock time (4.107–5.019 ms vs. 5.753–9.785 ms) by discovering policies (`batch_cap=8–16`, `serial_cutoff=8–32`) that bypass NumPy dispatch overhead via scalar execution, at the cost of higher logical queueing latency (`wait_p95=45–106`, `urg_max=48–112` vs. `0` for `search_evolution`). Evolution remained near the larger-batch initial seeds. Neither batched path beat `serial_fifo` cleanly on CPU without routing segments to scalar execution.

## Failed / Revised Candidates Recorded

1. **Redundant per-wave full-table validation (confounder caught & fixed)**: Calling `v04.transactions.reference` on every 1-task wave re-validated the full 64-word memory and 4×64 ACL table 1,024 times, artificially inflating `serial_fifo` to ~23.5 ms. Fixed by validating the stream/memory/ACL once at `run_stream` entry and using an internal validated scalar path (`_serial_exec_validated`), restoring the true ~4.7–5.0 ms `serial_fifo` baseline while keeping `v04.transactions.reference` untouched as the external verification oracle.
2. **Aging-first preemption inversion (failure caught & fixed)**: Initially admitting all `age >= max_age` normal tasks before `ready_urgent` caused sustained burst overload (`64 arrivals/tick > cap=32`) to fill all 32 slots with aged normal tasks, delaying urgent tasks up to **24 waves** (worse than FIFO's 16 waves). Reserving up to `cap - 1` slots for urgent tasks while guaranteeing at least 1 slot per wave for starving normal tasks reduced `urgent_wait_max` to **0 waves**.

## H/T/D/C/U

- **H**: Contiguous-segment hybrid backend partitioning preserves exact v04 transaction semantics under heterogeneous arrival streams, eliminates v04's all-or-nothing scan/dependency fallback replays, and cuts urgent task wait waves when paired with reserved-slot preemption; equal-budget evolutionary search may outperform random search on holdout regimes.
- **T**: 32/64-bit differential suite (94 cases, 658 comparisons/run, injected aborts, malformed streams, explicit starvation test); 24-candidate equal-budget random vs. elitist mutation search on a 512-task `mixed_burst` training set; 7 interleaved timing repetitions across 3 independent 1,024-task holdout regimes (`mixed_burst`, `contended_heavy`, `disjoint_burst`), 2 seeds (905, 906), single-thread CPU affinity `[0]`.
- **D**: **PASS** on exact functional equivalence (0 mismatches), replay elimination and 2.3–4.2x wall-clock speedup over v04 static batch backends on `mixed_burst`/`contended_heavy`, and `urgent_wait_max` reduction (16 → 0 waves) with bounded starvation. **FAIL** on evolutionary search superiority over random search under the tested 24-candidate CPU budget. **UNCERTAIN** on CPU wall-clock superiority of batched execution over scalar `serial_fifo` (which remains ~4.6–5.0 ms) and on real GPU behavior.
- **C**: Python/NumPy dispatch overhead dominates small batches on CPU, allowing scalar routing (`search_random`) to match or beat vectorized segments; search winners are sensitive to initial seeds and CPU timing noise; logical wave counts do not model real GPU warp occupancy or memory latency.
- **U**: Unfixed CPU clock, 2 seeds, 7 timing repeats, CPU-only VM (no GPU device, SM utilization, HBM bandwidth, or power/energy measurements; `tracemalloc` measures Python allocations only, not process RSS or device VRAM).

Full JSON report fingerprints (SHA-256, retained outside git):
- `runs/v05/905.json`: `9e8771e6ebefe9e7644be12977feed7b0a93f04393983954697a4831128f5db4`
- `runs/v05/906.json`: `84f489cb2326723dc029f1a50c1e87c324cb2b974f2b320ad5ed8e89afb2e101`

Source fingerprints (SHA-256):
- `v05/scheduler.py`: `dfaa65b1e1b8ae18df2ce2b6b11b827b7f5a1354b499925ce37fe2e614201055`
- `v05/experiment.py`: `c1679afbfc2ddefb8b9b4a597506c60a71bc6f23f7f7f9324fc33db9a28d50d9`
- `v04/transactions.py`: `5c0be2850625de9785cbc4a0f07955818fe8705d4dcc98b4928a0ea03ec3f311`

## Remaining limits

CPU-only functional and scheduling model; no real GPU kernel execution, hardware memory model, warp divergence timing, irreversible device I/O, branches inside transactions, or formal proof of scheduler equivalence.

Next: v06 automated search over legal instruction grouping, memory layout, and dispatch policies with multi-objective latency/throughput optimization and unseen workload suites, followed by v07 GPU code generation and device measurement.
