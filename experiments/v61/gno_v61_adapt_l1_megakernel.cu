// GPU-Native OS v6.1 (`GNO-ADAPT-L1`): SM90 Warp-Level Online Locality Estimator +
// Deferred 4-Bit Slot Dirty-Mask + Warp-Compacted `dirty_list` CUDA Megakernel
//
// STATUS: `physical_gpu_ready = false` (no physical SM90/SM80/SM70 GPU in CPU sandbox;
//         compile-time & Python oracle parity verified locally; `ncu` hardware gates
//         remain unmeasured until executed on physical SM90 silicon).
//
// SM90 Resource Budget (Default L1-Preserving Profile, 256 thr / 8 warps per CTA):
//   - `smem_ring[8][8][32]` (8B): 16,384 B/CTA (65,536 B/SM at 4 CTAs/SM -> ~162 KiB L1 left on H100)
//   - Register ceiling: `<= 64` regs/thread (`__launch_bounds__(256, 4)`), 0 B local spill
//
// Target `ncu` Profiling Contract (SM90):
//   ncu --kernel-name gno_v61_adapt_l1_megakernel \
//     --metrics launch__registers_per_thread,l1tex__t_sector_hit_rate.pct,\
//     lts__t_sector_hit_rate.pct,l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum,\
//     smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct ./gno_v61_bench

#include <stdint.h>

struct __align__(16) PackedKV61 {
    uint64_t key;
    uint64_t val;
};

struct __align__(64) Bucket64_61 {
    PackedKV61 slot[4];
};

struct OpDesc61 {
    uint64_t key;
    uint64_t val;
    uint32_t b_idx;
    uint8_t  opcode;
    uint8_t  pad[3];
};

struct __align__(8) PrefetchSlot61 {
    uint32_t op_idx;
    uint32_t b_idx;
};

__device__ __forceinline__ uint32_t gno61_lanemask_lt() {
    uint32_t m;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
    return m;
}

__device__ __forceinline__ bool warp_estimate_cold(
    uint32_t active_mask,
    uint32_t b_idx,
    uint32_t table_bytes,
    uint8_t &cold_streak)
{
    uint32_t peers      = __match_any_sync(active_mask, b_idx);
    bool     is_leader  = (peers & gno61_lanemask_lt()) == 0u;
    uint32_t uniq_mask  = __ballot_sync(active_mask, is_leader);
    uint32_t uniq_cnt   = (uint32_t)__popc(uniq_mask);
    uint32_t active_cnt = (uint32_t)__popc(active_mask);

    uint32_t thresh_q5  = (table_bytes <= (4u << 20)) ? 28u : 24u;
    bool     tile_cold  = (uniq_cnt * 32u) >= (active_cnt * thresh_q5);

    if (tile_cold) {
        cold_streak = (cold_streak < 7u) ? (uint8_t)(cold_streak + 1u) : 7u;
    } else {
        cold_streak = (cold_streak > 0u) ? (uint8_t)(cold_streak - 1u) : 0u;
    }
    return (cold_streak >= 2u);
}

__device__ __forceinline__ void prefetch_bucket_l1(const Bucket64_61 *ptr) {
#if __CUDA_ARCH__ >= 900
    asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ uint8_t ld_relaxed_u8(const uint8_t *ptr) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return (uint8_t)v;
}

__device__ __forceinline__ bool mark_slot_dirty_61(
    uint32_t  b_idx,
    uint32_t  slot,
    uint8_t  * __restrict__ dirty_mask_u8,
    uint32_t * __restrict__ dirty_mask_u32)
{
    uint8_t bit = (uint8_t)(1u << (slot & 3u));
    if ((ld_relaxed_u8(&dirty_mask_u8[b_idx]) & bit) != 0u) {
        return false;
    }
    uint32_t word_idx = b_idx >> 2;
    uint32_t shift    = (b_idx & 3u) << 3;
    uint32_t old32    = atomicOr(&dirty_mask_u32[word_idx], ((uint32_t)bit) << shift);
    uint8_t  old_byte = (uint8_t)((old32 >> shift) & 0xFFu);
    return (old_byte == 0u);
}

__device__ __forceinline__ void warp_alloc_dirty_61(
    uint32_t  active_mask,
    bool      need_enqueue,
    uint32_t  b_idx,
    uint32_t * __restrict__ dirty_list,
    uint32_t * __restrict__ dirty_count)
{
    uint32_t ballot = __ballot_sync(active_mask, need_enqueue);
    if (ballot == 0u) return;

    uint32_t lane   = threadIdx.x & 31u;
    uint32_t leader = (uint32_t)(__ffs(ballot) - 1);
    uint32_t total  = (uint32_t)__popc(ballot);
    uint32_t base   = 0u;
    if (lane == leader) {
        base = atomicAdd(dirty_count, total);
    }
    base = __shfl_sync(active_mask, base, leader);
    if (need_enqueue) {
        uint32_t offset = (uint32_t)__popc(ballot & gno61_lanemask_lt());
        dirty_list[base + offset] = b_idx;
    }
}

__global__ __launch_bounds__(256, 4)
void gno_v61_adapt_l1_megakernel(
    Bucket64_61    * __restrict__ buckets,
    uint32_t                      num_buckets,
    const OpDesc61 * __restrict__ ops,
    uint32_t                      num_ops,
    uint8_t        * __restrict__ dirty_mask_u8,
    uint32_t       * __restrict__ dirty_list,
    uint32_t       * __restrict__ dirty_count,
    uint64_t       * __restrict__ out_vals)
{
    __shared__ PrefetchSlot61 smem_ring[8][8][32];

    const uint32_t warp_id     = threadIdx.x >> 5;
    const uint32_t lane        = threadIdx.x & 31u;
    const uint32_t total_warps = (gridDim.x * blockDim.x) >> 5;
    const uint32_t g_warp_id   = (blockIdx.x * (blockDim.x >> 5)) + warp_id;
    const uint32_t table_bytes = num_buckets * (uint32_t)sizeof(Bucket64_61);
    uint32_t *dirty_mask_u32   = reinterpret_cast<uint32_t *>(dirty_mask_u8);

    uint8_t  cold_streak = 0u;
    uint32_t tile_base   = g_warp_id * 32u;
    const uint32_t tile_stride = total_warps * 32u;

    while (tile_base < num_ops) {
        uint32_t op_idx = tile_base + lane;
        bool     valid  = (op_idx < num_ops);
        uint32_t active = __ballot_sync(0xFFFFFFFFu, valid);
        if (!valid) break;

        uint32_t b_idx = ops[op_idx].b_idx;
        bool is_cold   = warp_estimate_cold(active, b_idx, table_bytes, cold_streak);

        if (!is_cold) {
            OpDesc61 op = ops[op_idx];
            Bucket64_61 *bk = &buckets[op.b_idx];
            uint32_t slot = 0u;
            bool mutated = false;
            uint64_t rv = 0ULL;

            if (bk->slot[0].key == op.key) {
                if (op.opcode == 1u) {
                    rv = bk->slot[0].val;
                } else {
                    bk->slot[0].val = (op.opcode == 2u) ? (bk->slot[0].val + op.val) : op.val;
                    rv = bk->slot[0].val;
                    mutated = true;
                }
            } else {
                #pragma unroll
                for (uint32_t s = 1u; s < 4u; s++) {
                    if (bk->slot[s].key == op.key || bk->slot[s].key == 0ULL) {
                        slot = s;
                        if (op.opcode == 1u) {
                            rv = (bk->slot[s].key == op.key) ? bk->slot[s].val : 0ULL;
                        } else {
                            bk->slot[s].key = op.key;
                            bk->slot[s].val = op.val;
                            rv = op.val;
                            mutated = true;
                        }
                        break;
                    }
                }
            }
            if (out_vals) out_vals[op_idx] = rv;
            bool enq = mutated ? mark_slot_dirty_61(op.b_idx, slot, dirty_mask_u8, dirty_mask_u32) : false;
            warp_alloc_dirty_61(active, enq, op.b_idx, dirty_list, dirty_count);
            tile_base += tile_stride;
        } else {
            #pragma unroll 1
            for (uint32_t k = 0u; k < 8u; k++) {
                uint32_t pf_op = tile_base + k * tile_stride + lane;
                uint32_t pf_b  = (pf_op < num_ops) ? ops[pf_op].b_idx : 0u;
                smem_ring[warp_id][k][lane] = {pf_op, pf_b};
                if (pf_op < num_ops) prefetch_bucket_l1(&buckets[pf_b]);
            }
            #pragma unroll 1
            for (uint32_t k = 0u; k < 8u; k++) {
                PrefetchSlot61 ps = smem_ring[warp_id][k][lane];
                bool v_k = (ps.op_idx < num_ops);
                uint32_t act_k = __ballot_sync(0xFFFFFFFFu, v_k);
                if (!v_k) continue;

                OpDesc61 op = ops[ps.op_idx];
                Bucket64_61 *bk = &buckets[op.b_idx];
                uint32_t slot = 0u;
                bool mutated = false;
                uint64_t rv = 0ULL;
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; s++) {
                    if (bk->slot[s].key == op.key || bk->slot[s].key == 0ULL) {
                        slot = s;
                        if (op.opcode == 1u) {
                            rv = (bk->slot[s].key == op.key) ? bk->slot[s].val : 0ULL;
                        } else {
                            bk->slot[s].key = op.key;
                            bk->slot[s].val = op.val;
                            rv = op.val;
                            mutated = true;
                        }
                        break;
                    }
                }
                if (out_vals) out_vals[ps.op_idx] = rv;
                bool enq = mutated ? mark_slot_dirty_61(op.b_idx, slot, dirty_mask_u8, dirty_mask_u32) : false;
                warp_alloc_dirty_61(act_k, enq, op.b_idx, dirty_list, dirty_count);
            }
            tile_base += 8u * tile_stride;
        }
    }
}
