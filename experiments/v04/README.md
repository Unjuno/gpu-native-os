# v04 — Shared memory, transactions and segmented atomic updates

CPU functional model. Depends on v03's exact modular integer matrix compiler. No hardware GPU timing or security claim.

## Run

From repository root, Python 3.13 and NumPy 2.3.5:

```sh
python experiments/v04/experiment.py --test --seed 806
mkdir -p runs/v04
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v04/experiment.py --seed 806 --out runs/v04/806.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python experiments/v04/experiment.py --seed 807 --out runs/v04/807.json
```

Use an allowed CPU index instead of 0 if necessary. Existing outputs are rejected. Do not disable assertions.

## Semantics

Eight unsigned private registers per task, shared word-addressed memory, and a fixed trusted owner/word ACL: 0 deny, 1 read, 2 write, 3 read/write. Task code is a bounded straight-line tuple of up to 256 instructions. All arithmetic is exact modulo the chosen 32/64-bit word width. A task commits all writes and registers or, on a fault, restores its initial registers and commits nothing. The observable outputs are final memory and the ordered success/fault and register results. There is no externally visible intermediate timing or I/O.

- LOAD dst,addrReg; STORE addrReg,src. XADD addrReg,valueReg adds the input value and replaces valueReg with the previous memory word. CAS addrReg,expectedReg,newReg conditionally writes newReg and returns the previous word in expectedReg. Both atomics require read and write permission. Operands are read before the register destination changes.
- Ordered optimistic validation stages tasks in batches, keeps private read and write sets, and replays a task on current memory if its external read set intersects earlier committed writes or a one-shot abort is injected. Faults discard staged writes. The serial reference is independent of matrix compilation.
- Static dependency batching conservatively schedules read/write conflicts (RAW, WAR, WAW) in increasing dependency levels. Computed/unknown addresses fall back to ordered validation.
- Segmented scan applies only to homogeneous code with exactly one XADD and no other memory instruction. Pure prefix/suffix register operations use the v03 affine matrix compiler or direct bitwise operations. Authorized increments are stably grouped by address; each returned old word equals the initial word plus preceding authorized increments at that address, modulo word width. The final word adds all increments. This preserves serial semantics by induction over each address group. Faulted tasks contribute no increments and retain their initial registers. Other code and injected aborts use the general replay path.
- The proof argument assumes exact modular operations, correct primitive semantics, immutable ACL during a call, and no external observers of intermediate commits. The implementation is tested, not formally verified.

## Results

Final source measured with seeds 806 and 807. Per run, both widths: 1,286 cases and 10,288 comparisons with eight execution configurations. Total: 20,576 comparisons, no mismatches, 27,454 injected-abort counts across configurations. These counts are executions, not independent statistical samples. Additional scan-size and malformed-input checks are excluded from the comparison count. The negative control demonstrates that unchecked stale writes lose an update.

CPU: Intel Xeon Platinum 8370C @ 2.80 GHz, Linux x86_64, Python 3.13.5, NumPy 2.3.5; affinity CPU 0, one thread for BLAS/OMP/MKL, actual clock unfixed. Five shuffled timing samples per mode after an untimed correctness check. Wall-clock includes input validation and execution, not workload generation or reference validation of results. 128 and 1,024 tasks, three address distributions. The CSV records five modes at 1,024 tasks; complete JSON reports are provided separately with the experiment artifact.

Median milliseconds across the two runs (range of medians, not confidence intervals), 1,024 tasks:

| Width | Workload | Serial | Fused32 + replay | Dependency32 | Scan1024 |
|---|---|---:|---:|---:|---:|
| 32 | disjoint within a 32-task batch | 4.222–4.246 | 8.266–8.590 | 10.200–10.239 | 3.807–4.003 |
| 32 | mixed | 4.194–4.305 | 31.177–33.213 | 12.727–13.449 | 4.051–4.372 |
| 32 | hot | 4.253–4.356 | 51.551–52.880 | 52.549–53.352 | 3.974–4.560 |
| 64 | disjoint within a 32-task batch | 4.195–4.466 | 8.097–8.387 | 9.749–10.159 | 3.834–4.349 |
| 64 | mixed | 4.385–4.492 | 31.681–32.728 | 13.727–14.109 | 3.919–4.019 |
| 64 | hot | 4.259–4.833 | 52.107–54.238 | 52.846–53.414 | 4.148–5.001 |

Hot: 992 replayed tasks per 1,024 for fused32; zero for scan1024. Scan1024 is 10.84–12.97x faster than fused32 on hot workloads, but changes both algorithm and batch size. Scan32 also eliminates replays, with smaller speedup. The optimized scan is not consistently faster than the serial oracle. Static dependency scheduling helps mixed workloads but leaves hot addresses serialized.

## H/T/D/C/U

- H: exact transaction semantics can be preserved under batching; segmented scan eliminates replay of homogeneous XADD chains and improves the replay-based baseline.
- T: exhaustive small state/permission combinations, randomized programs, aliasing, computed addresses, rollback and stale-write negative control; two seeds and five timing repeats.
- D: PASS for observed functional checks and observed replay elimination/speedup on hot XADD workloads; UNCERTAIN for serial-baseline superiority, generalization and GPU performance. No prespecified statistical superiority threshold.
- C: gains depend on associative addition, code homogeneity, batch size and Python/NumPy overhead; other atomic operations and multi-address transactions can require serialization/replay.
- U: actual clock unfixed, CPU-only, only two input seeds, no device transfer, hardware cycle/energy measurements or combined uncertainty estimate.

Full report fingerprints (SHA-256):
- results-806.json: 67cff7ea5f8874b30f1dcccf4903c443a4ea6ef0109ecd28d1766fe030dbd8d6
- results-807.json: 4712f1887bd34dd8c87e3cecd849939a960eaf770e62d03ec5ebf2beae3212ae

Source fingerprints:
- transactions.py: 5c0be2850625de9785cbc4a0f07955818fe8705d4dcc98b4928a0ea03ec3f311
- experiment.py: f93f2034823ecac7986f598093364a73c3fd717bbc336a1389002a5eaaa0e466

## Remaining limits

Trusted inputs and fixed ACL model; no untrusted binary loader, privilege enforcement by hardware, process lifecycle, branches inside transactions, dynamic task submission, real interrupt latency, GPU memory model, irreversible I/O, formal implementation verification or independent boot. The current scheduler is host Python. The specialized scan is a manually defined optimization, not an evolutionary-search discovery.

Next: v05 runtime selection of legal backends and batch sizes under mixed independent/contended workloads, with arrival times, latency and fairness measurements, equal-budget search controls and independent holdouts.
