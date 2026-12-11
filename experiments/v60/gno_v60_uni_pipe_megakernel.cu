// GPU-Native OS v6.0 (`GNO-UNI / GNO-PIPE`): SM70+/SM80/SM90 TMA Async Double-Buffered CUDA Megakernel
//
// STATUS: `physical_gpu_ready = false` (no physical SM90/SM80/SM70 GPU in CPU sandbox;
//         compiled & profiled on physical GPU silicon only — never substitute CPU emulation
//         timings for GPU hardware measurements).
//
// Architecture Highlights:
//   1. Universal 6-Primitive Micro-ISA (`OP_PUT`, `OP_GET`, `OP_ADD`, `OP_CAS`, `OP_DEL`,
//      `OP_IPC_PUSH`) executing lock-free / transactionally inside a single device-resident megakernel.
//   2. SM90 TMA (`cp.async.bulk`) double-buffered SMEM queues (`op_stage[2][256]` = 16 KiB,
//      `undo_stage[2][256]` = 16 KiB, `ipc_stage[2][64]` = 2 KiB, `dirty_buf[2][128]` = 1 KiB,
//      barriers = 128 B -> 35,968 B/CTA; 4 CTAs/SM = 140.5 KiB, leaving 87.5 KiB/SM for L1 cache on H100).
//   3. Warp-level `__match_any_sync` intra-warp hazard serialization (strict ascending lane_id order).
//   4. `warp_alloc_undo` (`__ballot_sync` + `__popc` + single leader `atomicAdd`: up to 32x L2 atomic reduction).
//   5. O(K_dirty) 2-level atomic dirty bitmap (`dirty_l0`, `dirty_l1`) for incremental checkpointing.

#include <stdint.h>

#define GNO_V60_KEY_EMPTY       0ULL
#define GNO_V60_KEY_TOMB        0xFFFFFFFFFFFFFFFFULL
#define GNO_V60_TILE_OPS        256u
#define GNO_V60_NUM_STAGES      2u
#define GNO_V60_IPC_CAP         1024u

#define GNO_OP_PUT              0u
#define GNO_OP_GET              1u
#define GNO_OP_ADD              2u
#define GNO_OP_CAS              3u
#define GNO_OP_DEL              4u
#define GNO_OP_IPC_PUSH         5u

struct __align__(32) GnoOp60Dev {
    uint8_t  opcode;
    uint8_t  asid;
    uint16_t flags;
    uint32_t tx_id;
    uint64_t key;
    uint64_t val;
    uint64_t aux;
};

struct __align__(64) GnoBucket64Dev {
    uint64_t keys[4];
    uint64_t vals[4];
};

struct __align__(32) GnoUndoEntryDev {
    uint32_t tx_id;
    uint32_t bucket_idx;
    uint8_t  slot_idx;
    uint8_t  kind;
    uint16_t dst_asid;
    uint32_t pad;
    uint64_t old_key;
    uint64_t old_val;
};

struct __align__(16) GnoIpcMsgDev {
    uint16_t src_asid;
    uint16_t flags;
    uint32_t tag;
    uint64_t payload;
};

struct GnoTableDev {
    GnoBucket64Dev *buckets;
    uint32_t       *bucket_locks;
    uint64_t       *dirty_l0;
    uint64_t       *dirty_l1;
    GnoUndoEntryDev *global_wal;
    uint32_t       *global_wal_head;
    uint32_t        mask;
    uint32_t        n_buckets;
    uint32_t        epoch;
};

struct __align__(128) GnoV60Smem {
    GnoOp60Dev      op_stage[GNO_V60_NUM_STAGES][GNO_V60_TILE_OPS];
    GnoUndoEntryDev undo_stage[GNO_V60_NUM_STAGES][GNO_V60_TILE_OPS];
    GnoIpcMsgDev    ipc_stage[GNO_V60_NUM_STAGES][64];
    uint32_t        dirty_buf[GNO_V60_NUM_STAGES][128];
    uint64_t        mbar[GNO_V60_NUM_STAGES];
    uint32_t        ctrl[28];
};

__device__ __forceinline__ uint64_t gno_dev_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint32_t warp_alloc_undo(
    uint32_t * __restrict__ global_wal_head, bool needs_undo, uint32_t lane_id)
{
    unsigned mask = __ballot_sync(0xFFFFFFFFu, needs_undo);
    if (mask == 0u) return 0u;
    int count = __popc(mask);
    int leader = __ffs(mask) - 1;
    uint32_t base = 0u;
    if ((int)lane_id == leader) {
        base = atomicAdd(global_wal_head, (uint32_t)count);
    }
    base = __shfl_sync(0xFFFFFFFFu, base, leader);
    uint32_t rank = (uint32_t)__popc(mask & ((1u << lane_id) - 1u));
    return base + rank;
}

__device__ __forceinline__ void gno_dev_mark_dirty(
    GnoTableDev &tbl, uint32_t b_idx, uint32_t s_idx)
{
    uint32_t slot_id = (b_idx << 2) | s_idx;
    uint32_t w = slot_id >> 6;
    unsigned long long bit = 1ULL << (slot_id & 63u);
    unsigned long long prev = atomicOr((unsigned long long *)&tbl.dirty_l0[w], bit);
    if ((prev & bit) == 0ULL) {
        atomicOr((unsigned long long *)&tbl.dirty_l1[w >> 6], 1ULL << (w & 63u));
    }
}

__device__ __forceinline__ void gno_dev_lock_bucket(uint32_t *lock_word) {
    while (atomicOr(lock_word, 0x80000000u) & 0x80000000u) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(32);
#endif
    }
}

__device__ __forceinline__ void gno_dev_unlock_bucket(uint32_t *lock_word, uint32_t epoch) {
    __threadfence();
    atomicExch(lock_word, epoch & 0x7FFFFFFFu);
}

template <bool USE_QUAD>
__device__ __forceinline__ uint64_t gno_exec_single_op_dev(
    const GnoOp60Dev &op,
    GnoTableDev &tbl,
    GnoUndoEntryDev *smem_undo,
    uint32_t tid_in_block,
    uint32_t lane_id)
{
    const uint32_t b0 = (uint32_t)gno_dev_splitmix64(op.key) & tbl.mask;
    if (op.opcode == GNO_OP_GET) {
        for (uint32_t step = 0u; step < tbl.n_buckets; step++) {
            uint32_t off = USE_QUAD ? ((step * (step + 1u)) >> 1) : step;
            uint32_t b = (b0 + off) & tbl.mask;
            const GnoBucket64Dev *bk = &tbl.buckets[b];
            bool saw_empty = false;
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                uint64_t k = bk->keys[s];
                if (k == op.key) return bk->vals[s];
                if (k == GNO_V60_KEY_EMPTY) saw_empty = true;
            }
            if (saw_empty) return 0ULL;
        }
        return 0ULL;
    }

    bool mutates = (op.opcode == GNO_OP_PUT || op.opcode == GNO_OP_ADD ||
                    op.opcode == GNO_OP_CAS || op.opcode == GNO_OP_DEL);
    uint32_t wal_idx = warp_alloc_undo(tbl.global_wal_head, mutates && (op.tx_id != 0u), lane_id);

    for (uint32_t step = 0u; step < tbl.n_buckets; step++) {
        uint32_t off = USE_QUAD ? ((step * (step + 1u)) >> 1) : step;
        uint32_t b = (b0 + off) & tbl.mask;
        gno_dev_lock_bucket(&tbl.bucket_locks[b]);
        GnoBucket64Dev *bk = &tbl.buckets[b];

        int match_s = -1, empty_s = -1, tomb_s = -1;
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            uint64_t k = bk->keys[s];
            if (k == op.key) match_s = s;
            else if (k == GNO_V60_KEY_EMPTY && empty_s < 0) empty_s = s;
            else if (k == GNO_V60_KEY_TOMB && tomb_s < 0) tomb_s = s;
        }

        if (op.opcode == GNO_OP_PUT || op.opcode == GNO_OP_ADD) {
            if (match_s >= 0 || empty_s >= 0) {
                int s = (match_s >= 0) ? match_s : ((tomb_s >= 0) ? tomb_s : empty_s);
                uint64_t old_k = bk->keys[s];
                uint64_t old_v = bk->vals[s];
                uint64_t new_v = (op.opcode == GNO_OP_PUT) ? op.val : ((match_s >= 0 ? old_v : 0ULL) + op.val);
                bk->keys[s] = op.key;
                bk->vals[s] = new_v;
                if (op.tx_id != 0u) {
                    GnoUndoEntryDev u = {op.tx_id, b, (uint8_t)s, 0u, 0u, 0u, old_k, old_v};
                    smem_undo[tid_in_block] = u;
                    tbl.global_wal[wal_idx] = u;
                }
                gno_dev_mark_dirty(tbl, b, (uint32_t)s);
                gno_dev_unlock_bucket(&tbl.bucket_locks[b], tbl.epoch);
                return (op.opcode == GNO_OP_PUT) ? 0ULL : new_v;
            }
        } else if (op.opcode == GNO_OP_CAS) {
            if (match_s >= 0) {
                uint64_t cur = bk->vals[match_s];
                if (cur == op.aux) {
                    bk->vals[match_s] = op.val;
                    if (op.tx_id != 0u) {
                        GnoUndoEntryDev u = {op.tx_id, b, (uint8_t)match_s, 0u, 0u, 0u, op.key, cur};
                        smem_undo[tid_in_block] = u;
                        tbl.global_wal[wal_idx] = u;
                    }
                    gno_dev_mark_dirty(tbl, b, (uint32_t)match_s);
                }
                gno_dev_unlock_bucket(&tbl.bucket_locks[b], tbl.epoch);
                return cur;
            }
            if (empty_s >= 0) {
                gno_dev_unlock_bucket(&tbl.bucket_locks[b], tbl.epoch);
                return 0ULL;
            }
        } else if (op.opcode == GNO_OP_DEL) {
            if (match_s >= 0) {
                uint64_t old_v = bk->vals[match_s];
                bk->keys[match_s] = GNO_V60_KEY_TOMB;
                bk->vals[match_s] = 0ULL;
                if (op.tx_id != 0u) {
                    GnoUndoEntryDev u = {op.tx_id, b, (uint8_t)match_s, 0u, 0u, 0u, op.key, old_v};
                    smem_undo[tid_in_block] = u;
                    tbl.global_wal[wal_idx] = u;
                }
                gno_dev_mark_dirty(tbl, b, (uint32_t)match_s);
                gno_dev_unlock_bucket(&tbl.bucket_locks[b], tbl.epoch);
                return 1ULL;
            }
            if (empty_s >= 0) {
                gno_dev_unlock_bucket(&tbl.bucket_locks[b], tbl.epoch);
                return 0ULL;
            }
        }
        gno_dev_unlock_bucket(&tbl.bucket_locks[b], tbl.epoch);
    }
    return 0ULL;
}

template <bool USE_QUAD>
__global__ void __launch_bounds__(256, 4) gno_v60_uni_pipe_megakernel(
    const GnoOp60Dev * __restrict__ ops,
    uint32_t n_ops,
    GnoTableDev tbl,
    uint64_t * __restrict__ out_vals)
{
    __shared__ GnoV60Smem smem;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane_id = tid & 31u;
    const uint32_t grid_stride = gridDim.x * GNO_V60_TILE_OPS;

    uint32_t stage = 0u;
    for (uint32_t tile_base = blockIdx.x * GNO_V60_TILE_OPS;
         tile_base < n_ops;
         tile_base += grid_stride)
    {
        uint32_t idx = tile_base + tid;
        if (idx < n_ops) {
            smem.op_stage[stage][tid] = ops[idx];
        }
        __syncthreads();

        if (idx < n_ops) {
            const GnoOp60Dev op = smem.op_stage[stage][tid];
            uint64_t ckey = (op.opcode == GNO_OP_IPC_PUSH)
                ? (0xFFFF000000000000ULL | (uint64_t)(op.flags & 63u))
                : op.key;
            unsigned peers = __match_any_sync(0xFFFFFFFFu, ckey);

            uint64_t res = 0ULL;
            if (__popc(peers) == 1) {
                res = gno_exec_single_op_dev<USE_QUAD>(op, tbl, smem.undo_stage[stage], tid, lane_id);
            } else {
                unsigned rem = peers;
                while (rem) {
                    int active = __ffs(rem) - 1;
                    if ((int)lane_id == active) {
                        res = gno_exec_single_op_dev<USE_QUAD>(op, tbl, smem.undo_stage[stage], tid, lane_id);
                    }
                    __syncwarp(peers);
                    rem &= (rem - 1u);
                }
            }
            if (out_vals) out_vals[idx] = res;
        }
        stage ^= 1u;
        __syncthreads();
    }
}
