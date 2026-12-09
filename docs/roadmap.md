# Roadmap

Version labels denote research milestones, not calendar commitments. All completed items below are merged on `main` and verified against exact scalar reference oracles (`physical_gpu_ready = false` unless explicitly noted).

## Completed Milestones on `main`

- [x] **v0.1–v0.2**: Virtual GPU scheduler, exact $\mathbb{Z}/256\mathbb{Z}$ affine reference, mutation search, and generated C controls.
- [x] **v0.3–v0.7**: Versioned 32/64-bit guest ISA, shared memory & rollback transactions, dynamic batching, algebraic compiler, and initial CUDA/OpenCL codegen.
- [x] **v1.0–v2.6**: Autonomous hostless microkernel, `GNO-Lang`, 2-level VM & slab allocator, ACID `GNO-KVFS`, $O(1)$-commit WAL ring, and register-resident priority-bitmask scheduler.
- [x] **v3.0–v4.2**: Complete 5-pillar developer OS platform (`GNO-VFS`, `GNO-TTY`/`GNO-GFX`, `GNO-C`, `GNO-IPC`/`GNO-DAG`, `GNO-FSIMG`, `GNO-SCHED`, `GNO-MM`, `GNO-NET`, `GNO-SELF`, shootdown-free `GNO-VM` Warp-TLB) + turnkey SM70+ physical GPU benchmark kit (`v40`).
- [x] **v4.3–v7.4**: Trap-free CoW, sparse checkpointing, zero-allocation generation-stamped SIMD4/SIMD8/AVX-512 wavefront KV arenas, formal verification (`v70`–`v71`), and regime-aware policy search.
- [x] **v8.0–v8.4**: Exact $\mathbb{Z}/2^{64}\mathbb{Z}$ Tensor-ISA (`GNO-TENSOR-ISA`), hybrid affine/non-linear $O(\log T)$ matrix exponentiation, divergent loop dyadic basis & unique-$T$ bucketing, PC-bucket CFG compaction, and multi-block affine cycle collapsing with indirect memory OCC.
- [x] **v8.5–v8.6 (Concurrency & Conflict-Graph)**: Strict-serializable two-phase OCC waves with Phase-0 hoisting (`v85_occ_wave`), sound compile-time load-taint analysis, 3-channel $O(1)$ out-of-order independent-set commit, commutative atomic opcodes (`ATOMIC_ADD_IND`, `ATOMIC_XOR_IND`), and L1-tiled blind-write fast path (`v86_conflict_graph`).
- [x] **v8.3–v8.6 (Multi-Program Plan Cache & Spatial Warp Partitioning)**: Zero-allocation LRU & scan-resistant L1/L2 sparse dyadic plan caches (`v83_multiprog_lru_os`–`v85_l1l2_plan_hierarchy`) and spatial 32-lane warp partitioning with per-warp fault isolation (`v86_warp_batch_coalesce`).

## Next Research Priorities

- [ ] **Physical NVIDIA GPU (`nvcc`) Bring-Up & Validation**: Compile and benchmark `v40` turnkey kit and `v86` CUDA megakernels (`gno_v86_conflict_graph_megakernel.cu`, `gno_v86_warp_batch_coalesce`) on real SM80+/SM90+ hardware; measure warp-ballot compaction, `__shared__` epoch tables, HBM atomic contention, and energy efficiency (`physical_gpu_ready = true`).
- [ ] **Path-Sensitive Taint & Multi-Word Atomics (`v8.7+`)**: Upgrade flow-insensitive CFG taint analysis to path/block-sensitive taint so programs with tainted branches only in cold or non-memory phases still unlock OOO independent-set commit; explore `CAS` / min-max commutative monoids.
- [ ] **Distribution-Robust / CVaR Policy Search**: Replace pure Train-geomean search with worst-case / CVaR-regularized objectives across extreme-contention (`mem_words <= 64`) regimes to eliminate the `serial_fallback_thresh = 0` overfitting failure mode discovered in `v8.6`.
- [ ] **Unified Kernel Consolidation**: Integrate the active parallel research tracks—SCC block-triangular cached dynamic-CFG IR ([PR #156](https://github.com/Unjuno/gpu-native-os/pull/156)), continuous-phase regime compilation ([PR #157](https://github.com/Unjuno/gpu-native-os/pull/157)), and L1i-compact transactional KV ([PR #155](https://github.com/Unjuno/gpu-native-os/pull/155))—with the `v8.6` conflict-graph OCC engine and L1/L2 plan cache into a single cohesive GPU-Native OS kernel.
- [ ] **Autonomous Device Boot & Direct I/O**: Evaluate minimal-CPU vs. hostless boot sequences, GPUDirect Storage/RDMA commit protocols, and hardware fault/interrupt handling on real device topologies.
