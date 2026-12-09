# Experiment Protocol & Complete Catalog

Every experiment in `gpu-native-os` follows the **H/T/D/C/U scientific protocol** (`CONTRIBUTING.md`). Correctness gates (`0` mismatches against independent Pure-Python scalar oracles and clean ASan/UBSan runs) are evaluated before any performance claim.

## 1. H/T/D/C/U Scientific Protocol

- **H (Hypothesis)**: Falsifiable performance or correctness claim specifying workload, backend, threshold, and resource budget.
- **T (Testbed & Methodology)**: Exact environment (CPU/compiler/flags, `physical_gpu_ready` status), seeds, paired interleaved A/B protocol, and strictly separated Train vs. Held-Out Test splits for policy search.
- **D (Decision)**: `PASS` only when all correctness gates pass and prespecified thresholds are met; `FAIL` on any counterexample or held-out regression; `UNCERTAIN` when measurements overlap or physical hardware is absent.
- **C (Competing Explanations & Negative Findings)**: Explicit documentation of regressions, crossover boundaries, overfitting, compiler effects, and cache/memory bottlenecks.
- **U (Uncertainties)**: Raw CSV artifacts, median/P95/sign-test statistics, and explicit identification of unmeasured hardware boundaries.

## 2. Complete Catalog of Merged Experiments on `main` (80 Experiments)

### Phase I — Foundations, Exact ISA & Codegen (`v01`–`v07`)
| Dir | CUDA | Focus |
|---|---|---|
| `experiments/v01` | — | Virtual GPU prototype v0.1, guest task scheduling, 2,048-task stress test |
| `experiments/v02` | — | Hierarchical exact 8-bit ($\mathbb{Z}/256\mathbb{Z}$) affine ISA & evolutionary search |
| `experiments/v03` | — | Exact 32/64-bit guest ISA & differential oracle contract |
| `experiments/v04` | — | Shared memory, transactions, and segmented atomic updates |
| `experiments/v05` | — | Dynamic batching, hybrid legal backend selection, starvation-bounded scheduling |
| `experiments/v06` | — | Automated algebraic compiler, live-register SoA/AoS layout optimization, 3-way search |
| `experiments/v07` | — | Initial CUDA/OpenCL codegen, 32-lane warp atomic coalescing, multi-scale autotuning |

### Phase II — Hostless Microkernel, `GNO-Lang` & ACID KVFS (`v10`–`v26`)
| Dir | CUDA | Focus |
|---|---|---|
| `experiments/v10` | — | Unified autonomous GPU-Native OS: hostless vs. minimal-CPU vs. CPU-centric evaluation |
| `experiments/v11` | — | Hostless OS deep optimization: $O(W)$ XADD/CAS coalescing, dirty-bitmap WAL, policy autotuning |
| `experiments/v12` | — | Transactional epoch-fused hostless OS (`hostless_v3`) |
| `experiments/v13` | — | AVX-512 wave-vectorized & capability-subsumption hostless OS (`hostless_v4`) |
| `experiments/v14` | — | General-purpose bytecode ISA, syscalls/IPC/gas & automatic affine-proved JIT |
| `experiments/v15` | — | Zero-generality-tax general-purpose hostless JIT (`jit_hostless_v2`) |
| `experiments/v16` | — | Anti-poisoning predicated SIMD & auto-split stateful JIT (`jit_hostless_v3`) |
| `experiments/v17` | — | Preemptive virtual-memory GPU-Native OS & zero-spill preemption-elision JIT (`vm_jit_v4`) |
| `experiments/v18` | — | Memory-safe dynamic heap allocator (`SYS_ALLOC`/`SYS_FREE`) & static escape analysis |
| `experiments/v19` | — | High-level `GNO-Lang` + 2-level VM + 2-level hierarchical slab (`gno_jit_v6`) |
| `experiments/v20` | — | Persistent device-resident multi-hop OS (`GNO-Lang v2.0` + static call-graph inlining) |
| `experiments/v21` | — | Device-resident ACID Key-Value Filesystem (`GNO-KVFS` + `gno_jit_v8`) |
| `experiments/v22` | — | Same-key RMW slot-caching & 16-slot chunked dirty-WAL ablation (`gno_jit_v9`) |
| `experiments/v23` | — | $O(1)$-commit append-only redo-log KV-WAL ring & sparse RMW slot-cache |
| `experiments/v24` | — | Real-time priority-bucketed preemptive scheduler & ACID Pub/Sub event broker |
| `experiments/v25` | — | Register-resident $2\times 64$-bit priority-bitmask dispatch & L1i-compact Pub/Sub + KVFS |
| `experiments/v26` | — | Epoch-tiled AoSoA vs. flat SoA priority-bitmask OS ablation |

### Phase III — Complete 5-Pillar Developer OS Platform (`v30`–`v42`)
| Dir | CUDA | Focus |
|---|---|---|
| `experiments/v30` | `.cu` | Developer CLI, hierarchical VFS (`GNO-VFS`), `640×200` GPU terminal/framebuffer (`GNO-TTY`/`GNO-GFX`) |
| `experiments/v31` | `.cu` | Unified VFS + native C11/JIT SIMD process executor + shell pipes/scripts |
| `experiments/v32` | `.cu` | High-level `GNO-C` predicated compiler (`if/else` → branchless `SEL`, `for` loops) |
| `experiments/v33` | `.cu` | Zero-copy lock-free GPU IPC pipes (`GNO-IPC`) & vertical register-fused DAG execution |
| `experiments/v34` | `.cu` | Arbitrary N-stage multi-process DAGs & zero-materialization collective reductions |
| `experiments/v35` | `.cu` | Persistent disk images (`GNO-FSIMG` cold-boot + SHA-256 integrity) & in-OS source editor |
| `experiments/v36` | — | Persistent multi-core/multi-SM worker pool (`1M` tasks) & native C11 `GNO-FSIMG` |
| `experiments/v37` | `.cu` | Preemptive tile-granular priority scheduler (`GNO-SCHED`) & zero-copy shared memory (`GNO-SHM`) |
| `experiments/v38` | `.cu` | Warp-coalesced lock-free 2-level bitmap slab allocator (`GNO-MM`) & capability safety |
| `experiments/v39` | `.cu` | Zero-copy Flat-SoA networking dataplane (`GNO-NET`) with branchless ACL/SYN-flood filter |
| `experiments/v40` | `.cu` | Unified 5-pillar developer platform, scorecard & turnkey physical GPU benchmark kit |
| `experiments/v41` | `.cu` | In-kernel self-hosting shell & FNV-1a syscall dispatch ring (`GNO-SELF`) |
| `experiments/v42` | `.cu` | Shootdown-free epoch-tagged virtual memory & 64-entry Warp-TLB (`GNO-VM`) |

### Phase IV — Transactional CoW, SIMD Arenas & Formal Proving (`v43`–`v74`)
| Dir | CUDA | Focus |
|---|---|---|
| `experiments/v43`–`v49` | `.cu` | Trap-free CoW (`GNO-COW`), zero-freeze sparse checkpointing (`GNO-SNAP`/`GNO-ADAPT`/`GNO-FLOW`), compaction (`GNO-COMPACT`), capability IPC (`GNO-IPC`), parallel crash recovery (`GNO-HYBRID`) |
| `experiments/v50`–`v55` | `.cu` | Persistent worker pool & zero-alloc generation-stamped arenas (`GNO-ARENA`/`GNO-SCALE`/`GNO-ZERO`), 128B/64B sector dirty bitmaps (`GNO-CLINE`/`GNO-SECTOR`), 1-cache-line `PackedKV` (`GNO-BATCH`) |
| `experiments/v56`–`v59` | `.cu` | 4-way SIMD bucketed arena (`GNO-SIMD4`), fused 16B `PageMeta` (`GNO-FUSE`), hybrid SoA `sector_bm` (`GNO-SPLIT`), loop-hoisted branchless SIMD4 probing & `MM-NIG-TS` bandit (`GNO-HOIST`) |
| `experiments/v60`–`v65` | `.cu` | 8-way AVX2 bucketed arena (`GNO-SIMD8`), zero-`imul` dense pool (`GNO-DIRECT`), flat-stream recovery (`GNO-STREAM`), AVX-512DQ wavefront SIMD (`GNO-WAVE`), coalesced union sector filter (`GNO-PIPE`/`GNO-ADAPT`) |
| `experiments/v66`–`v69` | `.cu` | Fused probing (`GNO-FUSE`), indexing (`GNO-INDEX`), telemetry gating (`GNO-GATE`), and compact arena layout (`GNO-COMPACT`) |
| `experiments/v70`–`v74` | `v70`–`v71` `.cu` | Formal verification (`GNO-PROVE`), RW-split kernel (`GNO-SPLIT`), adaptive split (`GNO-ADAPT-SPLIT`), evolutionary/BO search (`GNO-EVO-BO`), and regime-aware dispatch (`GNO-REGIME`) |

### Phase V-A — Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ Tensor-ISA & Conflict-Graph OCC (`v80`–`v86_conflict_graph`)
| Dir | CUDA | Focus |
|---|---|---|
| `experiments/v80` | `.cu` | `GNO-TENSOR-ISA`: 64-lane exact $\mathbb{Z}/2^{64}\mathbb{Z}$ affine tensor VM & 3-tier runtime selector (`scalar`, `sparse_csr`, `dense_simd`) |
| `experiments/v81` | `.cu` | `GNO-HYBRID-TENSOR-ISA`: 16-op hybrid affine/non-linear compiler, $O(\log T)$ matrix exponentiation, delta rollback |
| `experiments/v82` | `.cu` | `GNO-DIVERGENT-TENSOR-ISA`: Dyadic matrix-power basis, active-context compaction, unique-$T$ bucketing for divergent loops |
| `experiments/v83` | `.cu` | `GNO-CFG-TENSOR-ISA`: Dynamic PC-bucket stream compaction, $O(K)$ fill-in-gated block fusion, dyadic self-loop collapsing |
| `experiments/v84` | `.cu` | `GNO-CYCLE-MEM-TENSOR-ISA`: Multi-block affine cycle collapsing, dynamic indirect memory pointers with deterministic OCC |
| `experiments/v85_occ_wave` | `.cu` | `GNO-OCC-WAVE-TENSOR-ISA`: Strict-serializable two-phase OCC waves, Phase-0 prefix hoisting, adaptive AIMD windowing & serial fallback |
| `experiments/v86_conflict_graph` | `.cu` | `GNO-CONFLICT-GRAPH-TENSOR-ISA`: 20-op ISA (`ATOMIC_ADD_IND`/`ATOMIC_XOR_IND`), compile-time load-taint analysis, 3-channel $O(1)$ OOO independent-set commit, L1-tiled blind-write fast path |

### Phase V-B — Multi-Program Plan Cache & Spatial Warp Partitioning (`v83_multiprog_lru_os`–`v86_warp_batch_coalesce`)
| Dir | CUDA | Focus |
|---|---|---|
| `experiments/v83_multiprog_lru_os` | `.cu` | `GNO-OS-V83-MULTIPROG-LRU`: 8-slot zero-allocation LRU multi-program plan cache |
| `experiments/v84_scan_resistant_cache` | `.cu` | `GNO-OS-V84-SCAN-RESISTANT-CACHE`: Adaptive scan-resistant multi-program plan cache & policy search |
| `experiments/v85_l1l2_plan_hierarchy` | `.cu` | `GNO-OS-V85-L1L2-PLAN-HIERARCHY`: Two-level compact sparse dyadic plan cache hierarchy |
| `experiments/v86_warp_batch_coalesce` | `.cu` | `GNO-OS-V86-WARP-BATCH-COALESCE`: Multi-program batch-dispatch coalescing & spatial 32-lane warp partitioning with per-warp fault isolation |

## 3. Running Experiments & Verification

Each modern experiment (`v30`–`v86`) is runnable directly via Python module invocation, e.g.:

```bash
python3 -m unittest tests/test_v86_conflict_graph.py -v
python3 -m experiments.v86_conflict_graph.experiment
```

Timing assertions are intentionally excluded from unit tests because CI/sandbox hardware is not an isolated benchmark rig; performance artifacts are stored as raw CSVs inside each experiment directory.
