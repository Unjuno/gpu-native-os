# GPU-Native OS Architecture

This document describes the implemented multi-layer architecture on `main` (`v0.1` through `v8.6`), along with its formal semantic contracts and explicit hardware boundaries.

## 1. Design Principles

1. **Zero Host Pointers & Flat SoA Data Structures**: All kernel state (registers, program counters, page tables, slab arenas, VFS inodes, packet rings, and OCC conflict logs) lives in flat, alignment-constrained Struct-of-Arrays (SoA) buffers suitable for coalesced SIMT/SIMD loads and device-resident execution.
2. **Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ Semantics**: Machine instructions and algebraic compositions operate over exact 64-bit modular integer arithmetic ($\mathbb{Z}/2^{64}\mathbb{Z}$). Non-linear operations (bitwise, shifts, comparisons, branches, indirect loads/stores, and commutative atomics) are represented as explicit primitives rather than approximated linearly.
3. **Hierarchical Equivalence & Runtime Granularity Selection**: The runtime maintains equivalent execution representations—scalar interpreter, sparse CSR, dense SIMD, composed affine blocks, $O(\log T)$ dyadic matrix powers, and tiled fast paths—selecting the fastest legal tier per program/batch at runtime.
4. **Speculative Concurrency with Bit-Exact Strict Serializability**: Concurrent indirect memory access uses deterministic Optimistic Concurrency Control (OCC) waves with zero-rollback shadow scratchpads, compile-time taint gating, and $O(1)$ generation-stamped conflict tracking so committed state is bit-for-bit identical to strict sequential `0..B-1` execution.
5. **Differential Verification Before Optimization**: Every backend (Native AVX-512, AVX2, portable scalar, and ASan/UBSan builds) must achieve `0` mismatches against an independent Pure-Python exact scalar oracle before performance results are recorded.

## 2. Layered System Architecture

### Layer 1: Exact Tensor-ISA & Algebraic Execution Engine (`v80`–`v86_conflict_graph`)
- **20-Opcode Exact ISA (`gno_v86_conflict_graph_isa.h`)**:
  - **8 Affine Opcodes (`0..7`)**: Composable into exact $(R+1)\times(R+1)$ augmented matrices over $\mathbb{Z}/2^{64}\mathbb{Z}$.
  - **8 Non-Linear Barrier Opcodes (`8..15`)**: Explicit bitwise/comparison/branching operations that partition programs into affine basic blocks and non-linear barriers.
  - **4 Indirect Memory & Atomic Opcodes (`16..19`)**: `OP_LOAD_IND`, `OP_STORE_IND`, `OP_ATOMIC_ADD_IND`, and `OP_ATOMIC_XOR_IND` with intra-transaction read-your-own-atomic-writes replay (`TxLog`).
- **Algebraic & CFG Compilation**:
  - `v81`–`v82`: Hybrid affine/non-linear segment compilation, $O(\log T)$ dyadic matrix-power basis, active-context stream compaction, and unique-$T$ bucketing for divergent per-context loops.
  - `v83`–`v84`: Dynamic PC-bucket stream compaction, $O(K)$ fill-in-gated basic-block fusion, self-loop collapsing, and multi-block affine cycle collapsing ($M_{\text{cycle}} = M_{k_{m-1}} \cdots M_{k_0} \bmod 2^{64}$).
- **Deterministic Speculative Memory Concurrency (`v85_occ_wave`, `v86_conflict_graph`)**:
  - **Phase-0 Pure-Register Prefix Hoisting**: Executes pure-register prefixes once outside speculative retry loops.
  - **Sound Compile-Time Monotone Load-Taint Analysis**: Proves whether any `OP_LOAD_IND` can taint a memory address or branch register.
  - **3-Channel $O(1)$ Generation-Stamped Independent-Set Commit (`v86_conflict_graph`)**: Tracks `comm_wr_gen`, `abort_rd_gen`, and `abort_wr_gen`/`abort_wr_kind` (`ADD_ONLY`, `XOR_ONLY`, `NON_COMM`) to commit non-conflicting untainted contexts out-of-order past earlier aborts while preserving strict `0..B-1` serial equivalence; falls back safely to `v8.5` strict prefix-commit when `addr_load_tainted == 1`.
  - **L1-Tiled Blind-Write Fast Path**: When `has_any_load == 0`, executes 256-context L1-resident tiles with zero aborts and strict ascending write/atomic application.

### Layer 2: Multi-Program Plan Cache & Spatial Warp Partitioning (`v83_multiprog_lru_os`–`v86_warp_batch_coalesce`)
- **Two-Level Plan Cache Hierarchy (`v83`–`v85`)**: Zero-allocation 8-slot LRU and scan-resistant L1/L2 compact sparse dyadic plan caches amortize algebraic compilation across recurring OS programs.
- **Spatial 32-Lane Warp Partitioning (`v86_warp_batch_coalesce`)**: Coalesces multi-program batch dispatches into 32-lane warp partitions with per-warp fault isolation so an exception in one warp does not corrupt neighboring warps.

### Layer 3: Transactional Memory, CoW & SIMD KV Arenas (`v43`–`v74`)
- **Shootdown-Free CoW & Sparse Checkpointing (`v43`–`v46`)**: Trap-free copy-on-write overlays, $O(K_{\text{dirty}})$ sparse dirty-sector checkpoints, and zero-rehash crash recovery.
- **Zero-Allocation SIMD Bucketed Arenas (`v50`–`v69`)**: Generation-stamped persistent arenas, 64B cache-line / L2-sector dirty bitmaps, 4-way/8-way SIMD probing, and AVX-512 wavefront execution.
- **Formal Verification & Policy Search (`v70`–`v74`)**: Independent formal property checks (`v70`/`v71`), adaptive read/write splitting (`v72`), and equal-budget evolutionary/Bayesian/bandit policy tuning with strict Train vs. Held-Out Test separation (`v73`–`v74`).

### Layer 4: 5-Pillar Developer OS Subsystems (`v30`–`v42`)
- **Virtual Memory (`GNO-VM`, `v42`)**: 2-level flat GPU page table + 64-entry epoch-tagged Warp-TLB with 0-IPI $O(1)$ epoch invalidation.
- **Memory Allocator (`GNO-MM`, `v38`)**: 2-level 64-bit bitmap slab arena with 32-lane warp-coalesced CAS and $O(1)$ capability UAF/Double-Free rejection.
- **Scheduler & IPC (`GNO-SCHED`/`GNO-IPC`, `v33`–`v34`, `v37`)**: Lock-free 4-priority bitmask tile preemption and zero-copy N-stage collective DAG pipes.
- **Storage, Shell & Display (`GNO-VFS`/`GNO-FSIMG`/`GNO-SELF`/`GNO-TTY`, `v30`–`v36`, `v41`)**: Flat inode/block VFS with sparse WAL, SHA-256-verified cold-boot `GNOI` disk images, `GNO-C` predicated compiler, in-kernel FNV-1a command ring, and dirty-cell RGBA32 framebuffer rasterizer.
- **Networking (`GNO-NET`, `v39`)**: 64B-aligned Flat-SoA packet ring with branchless ACL/SYN-flood filtering and RSS flow hashing.

## 3. Execution Backends & Hardware Boundary

| Backend | Status on `main` | Verification |
|---|---|---|
| Pure-Python Exact Scalar Oracle | Implemented across all experiments | Reference ground truth (`0` mismatches required) |
| Native C11 / AVX-512 / AVX2 / Portable Scalar | Implemented & benchmarked | Compiled with `-Wall -Wextra -Werror` + ASan/UBSan |
| CUDA SM70+/SM80+/SM90+ Megakernels (`*.cu`) | Structural prototypes (`v30`–`v86`) | **Not yet `nvcc`-compiled or GPU-benchmarked (`physical_gpu_ready = false`)** |

CPU-emulated timings and physical GPU timings are never interchangeable. All CUDA megakernel files serve as architectural specifications ready for physical GPU bring-up and autotuning.
