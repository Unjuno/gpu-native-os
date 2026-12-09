# GPU-Native OS (`gpu-native-os`)

> **Vision**: Redesign the operating system from first principles for GPU execution — representing machine instructions as exact modular integer ($\mathbb{Z}/2^{64}\mathbb{Z}$) affine/tensor transformations alongside explicit non-linear and transactional memory primitives, with zero host pointers, hierarchical runtime granularity selection, sparse delta updates, and strict differential verification against independent scalar oracles.

## Repository Status (`main`)

`main` currently contains **80 verified experiment directories** (`experiments/v01` through `experiments/v86_conflict_graph` and `experiments/v86_warp_batch_coalesce`) and **79 regression test suites** (`tests/test_prototypes.py` through `tests/test_v86_conflict_graph.py` / `tests/test_v86_warp_batch_coalesce.py`).

- **Latest Exact Tensor-ISA & Conflict-Graph Milestone (`v8.6`)**: [`experiments/v86_conflict_graph/`](experiments/v86_conflict_graph/README.md) — 20-opcode exact $\mathbb{Z}/2^{64}\mathbb{Z}$ ISA, sound compile-time monotone load-taint analysis, 3-channel $O(1)$ generation-stamped out-of-order independent-set OCC commit, commutative atomic opcodes (`OP_ATOMIC_ADD_IND`, `OP_ATOMIC_XOR_IND`), and L1-tiled blind-write fast path (`1.105x–1.385x` vs `v8.5`, up to `9.036x` vs `scalar_serial` on `cycle3_untainted_hot256` and `3.285x` / `9.668 M tx/s` on `atomic_hotkey_16`).
- **Latest Multi-Program Plan Cache & Warp Coalescing Milestone (`v8.6`)**: [`experiments/v86_warp_batch_coalesce/`](experiments/v86_warp_batch_coalesce/README.md) — Multi-program batch-dispatch coalescing, two-level sparse dyadic plan cache hierarchy (`v83_multiprog_lru_os`–`v85_l1l2_plan_hierarchy`), and spatial 32-lane warp partitioning with per-warp fault isolation.
- **Latest Interactive Developer OS Platform (`v4.2`)**: [`experiments/v42/`](experiments/v42/README.md) — Self-hosting shell ring (`GNO-SELF`), shootdown-free epoch-tagged virtual memory & Warp-TLB (`GNO-VM`), hierarchical VFS/FSIMG, GPU framebuffer terminal (`GNO-TTY`/`GNO-GFX`), `GNO-C` predicated compiler, lock-free slab allocator (`GNO-MM`), preemptive scheduler (`GNO-SCHED`), and zero-copy networking (`GNO-NET`).

## Quickstart

```bash
# 1. Verify the latest v8.x Exact Tensor-ISA, OCC/Conflict-Graph & Multi-Program Plan Cache suites
python3 -m unittest \
  tests/test_prototypes.py \
  tests/test_v80.py tests/test_v81.py tests/test_v82.py tests/test_v83.py tests/test_v84.py \
  tests/test_v85_occ_wave.py tests/test_v86_conflict_graph.py \
  tests/test_v83_multiprog_lru_os.py tests/test_v84_scan_resistant_cache.py \
  tests/test_v85_l1l2_plan_hierarchy.py tests/test_v86_warp_batch_coalesce.py -v

# 2. Reproduce v8.6 Conflict-Graph Tensor-ISA crossover & policy search benchmarks
python3 -m experiments.v86_conflict_graph.experiment

# 3. Boot the interactive GPU-Native OS v4.2 CLI (GNO-VM + GNO-SELF + 5-Pillar Platform)
python3 -m experiments.v42.cli --interactive --image my_gpu_os.gnoi

# 4. Run the entire repository regression test discovery suite
python3 -m unittest discover -s tests -v

# 5. Build & run the turnkey physical NVIDIA GPU (SM70+) benchmark kit (requires nvcc + NVIDIA GPU)
make -C experiments/v40 gpu-bench ARCH=sm_80
```

## Architecture & Research Phases on `main`

Every subsystem and kernel shares flat, zero-host-pointer C11/CUDA ABIs verified bit-for-bit (`0` mismatches) against independent Pure-Python exact scalar reference oracles.

| Phase | Versions | Directory Range | Core Architectural Contributions |
|---|---|---|---|
| **I. Foundations & Codegen** | `v0.1`–`v0.7` | `experiments/v01/`–`v07/` | Virtual GPU scheduler, exact 8/32/64-bit guest ISA, segmented atomics & rollback transactions, dynamic batching, algebraic compiler, and initial CUDA/OpenCL codegen |
| **II. Hostless Microkernel & KVFS** | `v1.0`–`v2.6` | `experiments/v10/`–`v26/` | Hostless vs. minimal-CPU evaluation, AVX-512 wave vectorization, capability subsumption, `GNO-Lang`, 2-level VM & slab heap, ACID KVFS (`GNO-KVFS`), O(1)-commit WAL ring, and register-resident priority-bitmask scheduler |
| **III. 5-Pillar Developer OS Platform** | `v3.0`–`v4.2` | `experiments/v30/`–`v42/` | Hierarchical VFS (`GNO-VFS`), `640×200` RGBA32 GPU terminal (`GNO-TTY`/`GNO-GFX`), `GNO-C` predicated compiler, zero-copy IPC & collective DAGs (`GNO-IPC`/`GNO-DAG`), cold-boot disk images (`GNO-FSIMG`), preemptive scheduler (`GNO-SCHED`), warp-coalesced slab (`GNO-MM`), Flat-SoA networking (`GNO-NET`), self-hosting shell ring (`GNO-SELF`), and shootdown-free Warp-TLB (`GNO-VM`) |
| **IV. Transactional CoW, SIMD Arenas & Formal Proving** | `v4.3`–`v7.4` | `experiments/v43/`–`v74/` | Trap-free CoW & sparse checkpointing (`v43`–`v46`), zero-alloc generation-stamped slab arenas (`v50`–`v55`), 4-way/8-way SIMD bucketed arenas & AVX-512 wavefront execution (`v56`–`v65`), fused indexing/compaction (`v66`–`v69`), formal verification (`v70`–`v71`), adaptive RW-splitting (`v72`), and evolutionary/regime policy search (`v73`–`v74`) |
| **V-A. Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ Tensor-ISA & Conflict-Graph OCC** | `v8.0`–`v8.6` | `experiments/v80/`–`v84/`, `v85_occ_wave/`, `v86_conflict_graph/` | 64-lane exact $\mathbb{Z}/2^{64}\mathbb{Z}$ affine tensor VM (`v80`), hybrid affine/non-linear $O(\log T)$ matrix exponentiation (`v81`), divergent loop dyadic power basis & unique-$T$ bucketing (`v82`), PC-bucket CFG compaction & self-loop collapsing (`v83`), multi-block affine cycle collapsing & indirect memory OCC (`v84`), strict-serializable two-phase OCC waves with Phase-0 hoisting (`v85_occ_wave`), and taint-gated OOO conflict-graph independent-set commit + commutative atomics (`v86_conflict_graph`) |
| **V-B. Multi-Program Plan Cache & Spatial Warp Partitioning** | `v8.3`–`v8.6` | `experiments/v83_multiprog_lru_os/`–`v86_warp_batch_coalesce/` | 8-slot zero-allocation LRU multi-program plan cache (`v83`), scan-resistant cache (`v84`), two-level L1/L2 compact sparse dyadic plan hierarchy (`v85`), and multi-program batch-dispatch coalescing with spatial 32-lane warp partitioning & per-warp fault isolation (`v86`) |

## Active Parallel Research Tracks (Open PRs)

In addition to `main`, several parallel research tracks are actively developed in stacked PRs:

- **SCC Block-Triangular / Cached Dynamic-CFG IR Compiler**: [PR #156](https://github.com/Unjuno/gpu-native-os/pull/156) (`v8.7 GNO-SCC-CACHED-CFG-IR`, stacked on [PR #153](https://github.com/Unjuno/gpu-native-os/pull/153) `v8.6 GNO-SCC-HYBRID4-IR` and [PR #119](https://github.com/Unjuno/gpu-native-os/pull/119) `v8.0`)
- **Continuous-Phase & Regime Hybrid Compiler**: [PR #157](https://github.com/Unjuno/gpu-native-os/pull/157) (`v8.9 GNO-CONTINUOUS-PHASE-OS`, stacked on [PR #151](https://github.com/Unjuno/gpu-native-os/pull/151) `v8.8 GNO-REGIME-HYBRID-COMPILER`)
- **L1i-Resident Transactional KV & Hoisted Recovery**: [PR #155](https://github.com/Unjuno/gpu-native-os/pull/155) (`v7.6 GNO-KV16-S18`) and [PR #158](https://github.com/Unjuno/gpu-native-os/pull/158) (`v7.5 GNO-HDPR16`)

## Repository Layout

```text
gpu-native-os/
├── README.md                  # Project overview, quickstart, and architecture index
├── CONTRIBUTING.md            # H/T/D/C/U scientific protocol & PR contribution rules
├── docs/
│   ├── architecture.md        # Multi-layer GPU-Native OS architecture & contracts
│   ├── experiments.md         # Complete catalog of all 80 merged experiments & H/T/D/C/U rules
│   └── roadmap.md             # Completed milestones (v0.1–v8.6) & next research priorities
├── experiments/               # Self-contained versioned experiments (v01–v86) with C, CUDA, Python & CSV data
├── tests/                     # Differential oracle & regression unit test suites (79 test modules)
├── scripts/                   # Historical prototype runner utilities
└── requirements.txt           # Minimal Python dependencies
```

## Honest Hardware Boundary (`physical_gpu_ready = false`)

All benchmark timings currently checked into `main` were measured on CPU-emulated host testbeds (`Intel(R) Xeon(R) 6985P-C` with AVX-512/AVX2, `gcc -O3`, `physical_gpu_ready = false`). Every `*.cu` megakernel file across `v30`–`v86` is a structural CUDA prototype/specification that has **not** yet been compiled with `nvcc` or timed on physical GPU hardware in this environment. Physical NVIDIA GPU validation and kernel autotuning are explicitly **UNCERTAIN** and represent the highest-priority community contribution target. See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/experiments.md`](docs/experiments.md) for the H/T/D/C/U protocol.
