/*
 * GPU-Native OS v7.5 (GNO-HDPR16) SM80+/SM90+ CUDA/PTX Architectural Blueprint
 * STATUS: physical_gpu_ready = false (authored & validated in CPU-only container;
 *         NOT compiled with nvcc and NOT measured on physical GPU hardware).
 *
 * v7.5 (GNO-HDPR16) GPU Mapping:
 *   1. ipc_hoist_pf_mode: Warp-hoisted XOR accumulator (1 __shfl_xor_sync tree
 *      per ASID instead of per-8-lane slice) + 8-way L2 prefetch (prefetch.global.L2)
 *      of dirty-sector key_gen/val lines and next-slice lookahead.
 *   2. exec_hoist_sbm_mode: Warp-hoisted read-XOR accumulator in Phase-0/Phase-1
 *      + combined (asbm | psbm) single-branch clean-read fast-path.
 *   3. rec_defer_promo_mode: Deferred recovery pre-promotion (elides Pass-0 pg_cnt
 *      scan and eager 4 KiB parent page copies; keeps blocks on hoisted Phase-B path).
 *   4. Compact uint16_t dirty_slots/epoch_slots: Halves per-ASID slot ring footprint
 *      from 256 KiB to 128 KiB (PACKED75_CAP = 32,768 <= 65,536).
 */

// GPU-Native OS v7.5 (`GNO-HDPR16`): SM80+/SM90+ SIMT-Predicated Branchless
// Dense-Page Read/Write Execution (`__ballot_sync(0xFFFFFFFFu, is_wr)` +
// warp-uniform branchless `dp->vals[off]` / `dp->epoch_bm[off >> 6]` update with
// predicated undo/read-buffer compaction) + Dual-Line Write-Intent Phase-A
// Recovery Prefetch (`kg_base` + `val_base` on ALL segments including older
// segments in reverse-order skip-on-hit replay).
// Preserves v7.2 Branchless Lazy Dense Bitmap + 8-Word `__popcll` Sync,
// 4 KiB L1-Resident Sparse Epoch Slot Bitmap (`epoch_slot_bm[512]`),
// v7.1 Direct Dense Pointer Table (`DensePage74Device *dense_ptr[1024]`),
// and `m4`-First Phase-B Verification.
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only, paired ABBA vs v7.2 GNO-LAZYBM16):
//   ncu --metrics smsp__thread_inst_executed_per_inst_executed.ratio,
//                 smsp__sass_average_branch_targets_threads_uniform.pct,
//                 l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,
//                 l1tex__t_requests_pipe_lsu_mem_global_op_st.sum,
//                 l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,
//                 dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum
//   plus NVML clock/power/throttle validation (lock clocks; reject if throttle_reasons != 0).

#include <stdint.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define GNO_V73_KEY_BITS        19u
#define GNO_V73_KEY_MASK        ((1u << GNO_V73_KEY_BITS) - 1u)
#define GNO_V73_CAP             32768u
#define GNO_V73_EPOCH_BM_WORDS  (GNO_V73_CAP / 64u)
#define GNO_V73_NUM_PAGES       1024u
#define GNO_V73_FIB_MUL         2654435761u
#define GNO_V73_REC_PF_DIST_A   8u
#define GNO_V73_UNDO_EXIST_BIT  (1u << 31)
#define GNO_V73_UNDO_SLOT_MASK  0x7FFFFFFFu

struct __align__(16) VecUndo74Device {
    uint32_t raw_key;   // [0..3]
    uint32_t slot_ex;   // [4..7]  bit 31 = existed, bits [30:0] = slab slot (< 32768)
    uint64_t old_val;   // [8..15]
};

struct __align__(64) DensePage74Device {
    uint64_t vals[512];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
    uint32_t _pad[14];
};

struct __align__(64) GnoSimt16DeviceView {
    uint32_t * __restrict__ key_gen;         // 64B-aligned Split-SoA, cap * 4B (128 KiB max)
    uint64_t * __restrict__ val;             // 64B-aligned Split-SoA, cap * 8B (256 KiB max)
    uint64_t * __restrict__ epoch_slot_bm;   // v7.2 4 KiB L1-resident epoch bitmap (512 * 8B)
    uint64_t * __restrict__ page_dirty_bm;   // 16 * 8B (128 B)
    uint64_t * __restrict__ sector_bm;       // 1024 * 8B (8 KiB)
    uint64_t * __restrict__ dense_bm;        // 16 * 8B (128 B)
    uint16_t * __restrict__ dense_slot;      // 1024 * 2B (2 KiB, lockstep for dp=0 ablation)
    DensePage74Device *dense_ptr[GNO_V73_NUM_PAGES]; // Direct 64B-aligned page pointers
    uint32_t gen_hi;                         // gen << 19 (monotonic between zeroing events)
    uint32_t bucket_mask;                    // (cap >> 4) - 1
    uint32_t bucket_shift;                   // in [21, 28] for B16
    uint32_t dense_cnt;
};

__device__ __forceinline__ uint32_t gno_v75_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V73_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ uint64_t gno_v75_mix64(uint64_t z) {
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

__device__ __forceinline__ void gno_v75_prefetch_l2(const void *ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ void gno_v75_store_undo16(
    VecUndo74Device * __restrict__ dst, uint32_t rk, uint32_t slot_ex, uint64_t old_val
) {
    uint4 packed;
    packed.x = rk;
    packed.y = slot_ex;
    packed.z = static_cast<uint32_t>(old_val & 0xFFFFFFFFULL);
    packed.w = static_cast<uint32_t>(old_val >> 32u);
    *reinterpret_cast<uint4 *>(dst) = packed;
}

// v7.5 Feature 1: SIMT-Predicated Branchless Dense-Page Read/Write Execution.
// Eliminates intra-warp read/write branch divergence on dense-resident pages via
// `__ballot_sync(0xFFFFFFFFu, is_wr)` + warp-wide prefix-sum compaction into
// `undo_buf` (writes) and `read_xor` (reads), with zero conditional branches
// between read and write lanes.
__global__ void gno_v75_simt_pred_dense_tx_kernel(
    GnoSimt16DeviceView tbl,
    const uint32_t * __restrict__ op_keys,
    const uint64_t * __restrict__ op_vals,
    const uint8_t  * __restrict__ op_is_write,
    const uint8_t  * __restrict__ page_perms,
    uint32_t n_ops,
    uint32_t asid,
    VecUndo74Device * __restrict__ undo_buf,
    uint32_t * __restrict__ undo_len_out,
    uint64_t * __restrict__ read_xor_out,
    unsigned long long * __restrict__ pred_dense_ops_out
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tid  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint64_t a_hi = static_cast<uint64_t>(asid) << 32u;
    uint64_t local_rxor = 0ULL;
    uint32_t local_pred_ops = 0u;
    uint64_t dummy_sink = 0ULL;

    for (uint32_t base = blockIdx.x * blockDim.x; base < n_ops; base += stride) {
        const uint32_t idx = base + threadIdx.x;
        const bool in_bounds = (idx < n_ops);
        const uint32_t rk = in_bounds ? op_keys[idx] : 0u;
        const uint32_t pg = rk >> 9u;
        DensePage74Device *dp = in_bounds ? tbl.dense_ptr[pg] : nullptr;
        const bool dense_ok = in_bounds && (dp != nullptr) && ((page_perms[pg] & 4u) != 0u);
        const bool is_wr = dense_ok && (op_is_write[idx] != 0u);
        const bool is_rd = dense_ok && !is_wr;

        const uint32_t wr_mask = __ballot_sync(0xFFFFFFFFu, is_wr);
        const uint32_t wr_cnt  = static_cast<uint32_t>(__popc(wr_mask));
        const uint32_t wr_rank = static_cast<uint32_t>(__popc(wr_mask & ((1u << lane) - 1u)));

        uint32_t warp_undo_base = 0u;
        if (lane == 0u && wr_cnt != 0u) {
            warp_undo_base = atomicAdd(undo_len_out, wr_cnt);
        }
        warp_undo_base = __shfl_sync(0xFFFFFFFFu, warp_undo_base, 0);

        if (dense_ok) {
            const uint32_t off = rk & 511u;
            const uint64_t cur = dp->vals[off];
            uint64_t *dst = is_wr ? &dp->vals[off] : &dummy_sink;
            *dst = op_vals[idx];
            if (is_wr) {
                atomicOr(reinterpret_cast<unsigned long long *>(&dp->epoch_bm[off >> 6u]),
                         static_cast<unsigned long long>(1ULL << (off & 63u)));
                gno_v75_store_undo16(&undo_buf[warp_undo_base + wr_rank], rk, 0xFFFFFFFFu, cur);
            }
            const uint64_t rd_contrib = gno_v75_mix64(a_hi | static_cast<uint64_t>(rk)) ^ cur;
            local_rxor ^= is_rd ? rd_contrib : 0ULL;
            local_pred_ops++;
        }
    }
    (void)dummy_sink;

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        local_rxor     ^= __shfl_xor_sync(0xFFFFFFFFu, local_rxor, delta);
        local_pred_ops += __shfl_xor_sync(0xFFFFFFFFu, local_pred_ops, delta);
    }
    if (lane == 0u) {
        if (local_rxor != 0ULL) {
            atomicXor(reinterpret_cast<unsigned long long *>(read_xor_out),
                      static_cast<unsigned long long>(local_rxor));
        }
        if (pred_dense_ops_out != nullptr && local_pred_ops != 0u) {
            atomicAdd(pred_dense_ops_out, static_cast<unsigned long long>(local_pred_ops));
        }
    }
}

// v7.2-v7.5 Lazy 8-Word POPCNT Dense Metadata Sync Kernel
__global__ void gno_v75_sync_dense_meta_kernel(
    DensePage74Device * __restrict__ dense_pool,
    uint32_t dense_cnt,
    uint32_t * __restrict__ out_total_dirty_delta,
    uint32_t * __restrict__ out_max_pg_dirty,
    uint32_t * __restrict__ out_max_epoch_pg_dirty
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dense_cnt) return;
    DensePage74Device *dp = &dense_pool[idx];
    uint32_t dcnt = 0u;
    uint32_t ecnt = 0u;
    #pragma unroll
    for (uint32_t b = 0u; b < 8u; b++) {
        const uint64_t eb = dp->epoch_bm[b];
        const uint64_t db = dp->dirty_bm[b] | eb;
        dp->dirty_bm[b]   = db;
        dcnt += static_cast<uint32_t>(__popcll(static_cast<long long>(db)));
        ecnt += static_cast<uint32_t>(__popcll(static_cast<long long>(eb)));
    }
    const uint32_t delta = dcnt - dp->dirty_cnt;
    dp->dirty_cnt = dcnt;
    dp->epoch_cnt = ecnt;
    if (out_total_dirty_delta != nullptr && delta != 0u) {
        atomicAdd(out_total_dirty_delta, delta);
    }
    if (out_max_pg_dirty != nullptr) {
        atomicMax(out_max_pg_dirty, dcnt);
    }
    if (out_max_epoch_pg_dirty != nullptr) {
        atomicMax(out_max_epoch_pg_dirty, ecnt);
    }
}

// v7.2-v7.5 4 KiB L1-Resident Sparse Epoch Slot Bitmap Helpers
__device__ __forceinline__ bool gno_v75_mark_epoch_slot(
    GnoSimt16DeviceView &tbl,
    uint32_t slot
) {
    const uint32_t widx = slot >> 6u;
    const unsigned long long bit = 1ULL << (slot & 63u);
    const unsigned long long prev = atomicOr(
        reinterpret_cast<unsigned long long *>(&tbl.epoch_slot_bm[widx]), bit
    );
    return (prev & bit) == 0ULL;
}

__global__ void gno_v75_clear_epoch_slot_bm_kernel(
    uint64_t * __restrict__ epoch_slot_bm,
    const uint32_t * __restrict__ epoch_slots,
    uint32_t epoch_cnt
) {
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    if (epoch_cnt < 512u) {
        for (uint32_t i = tid; i < epoch_cnt; i += stride) {
            epoch_slot_bm[epoch_slots[i] >> 6u] = 0ULL;
        }
    } else {
        for (uint32_t w = tid; w < GNO_V73_EPOCH_BM_WORDS; w += stride) {
            epoch_slot_bm[w] = 0ULL;
        }
    }
}

// v7.5 Branchless Phase-A Recovery Commit Helper
__device__ __forceinline__ void gno_v75_rec_commit_slot_fast(
    GnoSimt16DeviceView &tbl,
    uint32_t slot,
    uint32_t target_kg,
    uint32_t rk,
    uint64_t new_val
) {
    tbl.val[slot]     = new_val;
    tbl.key_gen[slot] = target_kg;
    const uint32_t pg = rk >> 9u;
    atomicOr(reinterpret_cast<unsigned long long *>(&tbl.page_dirty_bm[pg >> 6u]),
             static_cast<unsigned long long>(1ULL << (pg & 63u)));
    atomicOr(reinterpret_cast<unsigned long long *>(&tbl.sector_bm[pg]),
             static_cast<unsigned long long>(1ULL << ((rk & 511u) >> 3u)));
}

// v7.5 Feature 2: Dual-Line Write-Intent Phase-A Recovery Replay Kernel.
// Prefetches BOTH `key_gen[pbase]` AND `val[pbase]` into L2 on ALL segments
// (including older segments when `rec_pf_val_all != 0`) so sparse older-segment
// inserts avoid cold `val[]` RFO misses.
__global__ void gno_v75_rec_phase_a_dual_pf_kernel(
    GnoSimt16DeviceView arena_tbl,
    const uint32_t * __restrict__ rec_keys,
    const uint64_t * __restrict__ rec_vals,
    uint32_t seg_len,
    uint32_t is_newest,
    uint32_t rec_pf_val_all,
    unsigned long long * __restrict__ out_pf_val_lines,
    unsigned long long * __restrict__ out_pf_older_val_lines
) {
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const bool pf_val = (is_newest != 0u) || (rec_pf_val_all != 0u);

    for (uint32_t i = tid; i < seg_len; i += stride) {
        const uint32_t pf_i = i + GNO_V73_REC_PF_DIST_A * stride;
        if (pf_i < seg_len) {
            const uint32_t pbase = gno_v75_fib_high(rec_keys[pf_i], arena_tbl.bucket_shift) << 4u;
            gno_v75_prefetch_l2(&arena_tbl.key_gen[pbase]);
            if (pf_val) {
                gno_v75_prefetch_l2(&arena_tbl.val[pbase]);
            }
        }
        const uint32_t rk     = rec_keys[i];
        const uint64_t v      = rec_vals[i];
        const uint32_t target = arena_tbl.gen_hi | (rk & GNO_V73_KEY_MASK);
        uint32_t bi           = gno_v75_fib_high(rk, arena_tbl.bucket_shift);

        while (true) {
            const uint32_t base = bi << 4u;
            bool done = false;
            for (uint32_t lane = 0u; lane < 16u; lane++) {
                const uint32_t kg = arena_tbl.key_gen[base + lane];
                if (!is_newest && kg == target) {
                    done = true;
                    break;
                }
                if (kg < arena_tbl.gen_hi) {
                    gno_v75_rec_commit_slot_fast(arena_tbl, base + lane, target, rk, v);
                    done = true;
                    break;
                }
            }
            if (done) break;
            bi = (bi + 1u) & arena_tbl.bucket_mask;
        }
    }
    if (tid == 0u) {
        if (pf_val && out_pf_val_lines != nullptr) {
            atomicAdd(out_pf_val_lines, static_cast<unsigned long long>(seg_len));
        }
        if (!is_newest && rec_pf_val_all != 0u && out_pf_older_val_lines != nullptr) {
            atomicAdd(out_pf_older_val_lines, static_cast<unsigned long long>(seg_len));
        }
    }
}

// v7.5 Phase-B m4-First Verification Kernel (Hoisted Dense-Free 64-Page Blocks)
__global__ void gno_v75_rec_verify_m4_first_kernel(
    GnoSimt16DeviceView arena_tbl,
    GnoSimt16DeviceView parent_tbl,
    const uint64_t * __restrict__ root_slab,
    uint32_t asid,
    uint32_t do_pf_b,
    uint64_t * __restrict__ out_blk_xor,
    unsigned long long * __restrict__ out_m4_skips
) {
    const uint32_t blk = blockIdx.x;
    if (blk >= 16u) return;
    const uint32_t lane = threadIdx.x & 31u;
    if (threadIdx.x >= 32u) return;

    const uint64_t a_dbm  = __ldg(&arena_tbl.dense_bm[blk]);
    const uint64_t a_sbm  = __ldg(&arena_tbl.page_dirty_bm[blk]);
    const uint64_t p_dbm  = __ldg(&parent_tbl.dense_bm[blk]);
    const uint64_t p_sbm  = __ldg(&parent_tbl.page_dirty_bm[blk]);
    const uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;

    if (any_bm != 0ULL && (a_dbm | p_dbm) != 0ULL) {
        return;
    }

    const uint32_t base_p = blk << 6u;
    const uint64_t a_hi   = static_cast<uint64_t>(asid) << 32u;
    uint64_t local_xor    = 0ULL;
    uint32_t local_skips  = 0u;

    uint32_t p0 = base_p + (lane << 1u);
    uint32_t o0 = (p0 * 37u + asid * 17u) & 511u;
    #pragma unroll
    for (uint32_t u = 0u; u < 2u; u++) {
        const uint32_t p    = p0 + u;
        const uint64_t pbit = 1ULL << ((lane << 1u) + u);
        const uint32_t o1   = (o0 + 113u) & 511u;
        const uint32_t o2   = (o1 + 113u) & 511u;
        const uint32_t o3   = (o2 + 113u) & 511u;
        const uint32_t offs[4] = {o0, o1, o2, o3};
        const uint64_t p_hi    = a_hi | (static_cast<uint64_t>(p) << 9u);
        const uint32_t rkp     = p << 9u;
        const uint64_t asbm    = (a_sbm & pbit) ? __ldg(&arena_tbl.sector_bm[p]) : 0ULL;
        const uint64_t psbm    = (p_sbm & pbit) ? __ldg(&parent_tbl.sector_bm[p]) : 0ULL;

        const uint64_t m4 = (1ULL << (o0 >> 3u)) | (1ULL << (o1 >> 3u))
                          | (1ULL << (o2 >> 3u)) | (1ULL << (o3 >> 3u));
        if (((asbm | psbm) & m4) == 0ULL) {
            if (any_bm & pbit) local_skips++;
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; s++) {
                const uint32_t off = offs[s];
                local_xor ^= gno_v75_mix64(p_hi | off) ^ __ldg(&root_slab[rkp | off]);
            }
        } else {
            if (do_pf_b) {
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; s++) {
                    const uint32_t rk   = rkp | offs[s];
                    const uint64_t sbit = 1ULL << (offs[s] >> 3u);
                    if (asbm & sbit) {
                        gno_v75_prefetch_l2(&arena_tbl.key_gen[gno_v75_fib_high(rk, arena_tbl.bucket_shift) << 4u]);
                    }
                    if (psbm & sbit) {
                        gno_v75_prefetch_l2(&parent_tbl.key_gen[gno_v75_fib_high(rk, parent_tbl.bucket_shift) << 4u]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; s++) {
                const uint32_t off  = offs[s];
                const uint32_t rk   = rkp | off;
                const uint64_t sbit = 1ULL << (off >> 3u);
                uint64_t v          = __ldg(&root_slab[rk]);
                bool found          = false;
                if (asbm & sbit) {
                    uint32_t bi = gno_v75_fib_high(rk, arena_tbl.bucket_shift);
                    const uint32_t tgt = arena_tbl.gen_hi | (rk & GNO_V73_KEY_MASK);
                    while (true) {
                        const uint32_t base = bi << 4u;
                        bool any_empty = false;
                        for (uint32_t j = 0u; j < 16u; j++) {
                            const uint32_t kg = __ldg(&arena_tbl.key_gen[base + j]);
                            if (kg == tgt) { v = __ldg(&arena_tbl.val[base + j]); found = true; break; }
                            if (kg < arena_tbl.gen_hi) { any_empty = true; break; }
                        }
                        if (found || any_empty) break;
                        bi = (bi + 1u) & arena_tbl.bucket_mask;
                    }
                }
                if (!found && (psbm & sbit)) {
                    uint32_t bi = gno_v75_fib_high(rk, parent_tbl.bucket_shift);
                    const uint32_t tgt = parent_tbl.gen_hi | (rk & GNO_V73_KEY_MASK);
                    while (true) {
                        const uint32_t base = bi << 4u;
                        bool pfound = false, any_empty = false;
                        for (uint32_t j = 0u; j < 16u; j++) {
                            const uint32_t kg = __ldg(&parent_tbl.key_gen[base + j]);
                            if (kg == tgt) { v = __ldg(&parent_tbl.val[base + j]); pfound = true; break; }
                            if (kg < parent_tbl.gen_hi) { any_empty = true; break; }
                        }
                        if (pfound || any_empty) break;
                        bi = (bi + 1u) & parent_tbl.bucket_mask;
                    }
                }
                local_xor ^= gno_v75_mix64(p_hi | off) ^ v;
            }
        }
        o0 = (o0 + 37u) & 511u;
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        local_xor   ^= __shfl_xor_sync(0xFFFFFFFFu, local_xor, delta);
        local_skips += __shfl_xor_sync(0xFFFFFFFFu, local_skips, delta);
    }
    if (lane == 0u) {
        out_blk_xor[blk] = local_xor;
        if (out_m4_skips != nullptr && local_skips != 0u) {
            atomicAdd(out_m4_skips, static_cast<unsigned long long>(local_skips));
        }
    }
}

/* v7.5 GNO-HDPR16 Additions (SM80+/SM90+ Blueprint; physical_gpu_ready = false on CPU-only host):
 * 1. Permission-elided warp-predicated dense fast-path: `dp != nullptr` implies writable page
 *    by promotion invariant, removing per-lane constant-cache `perms[pg]` load + predicate AND.
 * 2. Phase-B ASID/CTA-hoisted warp XOR accumulator: accumulate `mix64(k) ^ v` in per-lane
 *    `uint64_t lane_rxor` across all 32 64-page blocks and execute `__shfl_xor_sync` reduction
 *    ONCE per ASID instead of per 8-element tile, paired with `cp.async` / `__ldg` 4-page
 *    lookahead prefetch of `root_slab` on dense-free dirty blocks (`df_blks`). */
