// GPU-Native OS v6.1 (`GNO-ADAPT-L1`): Warp-Level Online Locality Estimator + Deferred 4-Bit Dirty-Mask + Warp-Compacted dirty_list
// STATUS: `physical_gpu_ready = false` (compiled & profiled on physical SM90 GPU silicon only).

#include <stdint.h>

#define GNO_V61_KEY_EMPTY 0ULL
#define GNO_V61_KEY_TOMB  0xFFFFFFFFFFFFFFFFULL

struct __align__(16) PackedKV61 { uint64_t key; uint64_t val; };
struct __align__(64) Bucket64_61Dev { PackedKV61 slot[4]; };
struct OpDesc61Dev { uint64_t key; uint64_t val; uint64_t aux; uint32_t b_idx; uint8_t opcode; uint8_t pad[3]; };
struct __align__(8) PrefetchSlot61 { uint32_t op_idx; uint32_t b_idx; };

__device__ __forceinline__ uint32_t gno61_lanemask_lt() {
    uint32_t m;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
    return m;
}

__device__ __forceinline__ void gno61_prefetch_bucket_l1(const Bucket64_61Dev* ptr) {
    asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
}

__device__ __forceinline__ uint8_t gno61_ld_relaxed_u8(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ bool gno61_warp_estimate_cold(
    uint32_t active_mask, uint32_t b_idx, uint32_t table_bytes, uint8_t& cold_streak)
{
    uint32_t peers      = __match_any_sync(active_mask, b_idx);
    bool     is_leader  = (peers & gno61_lanemask_lt()) == 0u;
    uint32_t uniq_mask  = __ballot_sync(active_mask, is_leader);
    uint32_t uniq_cnt   = __popc(uniq_mask);
    uint32_t active_cnt = __popc(active_mask);
    uint32_t thresh_q5  = (table_bytes <= (4u << 20)) ? 28u : 24u;
    bool     tile_cold  = (uniq_cnt * 32u) >= (active_cnt * thresh_q5);
    if (tile_cold) cold_streak = (cold_streak < 7u) ? static_cast<uint8_t>(cold_streak + 1u) : 7u;
    else cold_streak = (cold_streak > 0u) ? static_cast<uint8_t>(cold_streak - 1u) : 0u;
    return (cold_streak >= 2u);
}

__device__ __forceinline__ bool gno61_mark_slot_dirty(
    uint32_t b_idx, uint32_t slot, uint8_t* __restrict__ dirty_mask_u8, uint32_t* __restrict__ dirty_mask_u32)
{
    uint8_t bit = static_cast<uint8_t>(1u << (slot & 3u));
    if ((gno61_ld_relaxed_u8(&dirty_mask_u8[b_idx]) & bit) != 0u) return false;
    uint32_t word_idx = b_idx >> 2;
    uint32_t shift    = (b_idx & 3u) << 3;
    uint32_t old32    = atomicOr(&dirty_mask_u32[word_idx], static_cast<uint32_t>(bit) << shift);
    return (static_cast<uint8_t>((old32 >> shift) & 0xFFu) == 0u);
}

__device__ __forceinline__ void gno61_warp_alloc_dirty(
    uint32_t active_mask, bool need_enqueue, uint32_t b_idx,
    uint32_t* __restrict__ dirty_list, uint32_t* __restrict__ dirty_count)
{
    uint32_t ballot = __ballot_sync(active_mask, need_enqueue);
    if (ballot == 0u) return;
    uint32_t lane   = threadIdx.x & 31u;
    uint32_t leader = static_cast<uint32_t>(__ffs(ballot) - 1);
    uint32_t total  = static_cast<uint32_t>(__popc(ballot));
    uint32_t base   = 0u;
    if (lane == leader) base = atomicAdd(dirty_count, total);
    base = __shfl_sync(active_mask, base, leader);
    if (need_enqueue) dirty_list[base + static_cast<uint32_t>(__popc(ballot & gno61_lanemask_lt()))] = b_idx;
}

__device__ __forceinline__ uint64_t gno61_exec_bucket_op(
    Bucket64_61Dev* __restrict__ buckets, uint32_t num_buckets,
    const OpDesc61Dev& op, uint32_t& out_slot, bool& out_mutated)
{
    const uint32_t mask = num_buckets - 1u;
    out_slot = 0u; out_mutated = false;
    Bucket64_61Dev* bk0 = &buckets[op.b_idx & mask];
    if (bk0->slot[0].key == op.key) {
        out_slot = 0u;
        if (op.opcode == 1u) return bk0->slot[0].val;
        if (op.opcode == 0u) { bk0->slot[0].val = op.val; out_mutated = true; return 0ULL; }
        if (op.opcode == 2u) { uint64_t nv = bk0->slot[0].val + op.val; bk0->slot[0].val = nv; out_mutated = true; return nv; }
    }
    for (uint32_t step = 0u; step < num_buckets; ++step) {
        Bucket64_61Dev* bk = &buckets[(op.b_idx + step) & mask];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint64_t k = bk->slot[s].key;
            if (k == op.key) {
                out_slot = s;
                if (op.opcode == 1u) return bk->slot[s].val;
                if (op.opcode == 0u) { bk->slot[s].val = op.val; out_mutated = true; return 0ULL; }
                if (op.opcode == 2u) { uint64_t nv = bk->slot[s].val + op.val; bk->slot[s].val = nv; out_mutated = true; return nv; }
                if (op.opcode == 3u) { uint64_t cur = bk->slot[s].val; if (cur == op.aux) { bk->slot[s].val = op.val; out_mutated = true; } return cur; }
                if (op.opcode == 4u) { bk->slot[s].key = GNO_V61_KEY_TOMB; bk->slot[s].val = 0ULL; out_mutated = true; return 1ULL; }
            }
            if (k == GNO_V61_KEY_EMPTY) {
                if (op.opcode == 0u || op.opcode == 2u) {
                    bk->slot[s].key = op.key; bk->slot[s].val = op.val;
                    out_slot = s; out_mutated = true;
                    return (op.opcode == 0u) ? 0ULL : op.val;
                }
                return 0ULL;
            }
        }
    }
    return 0ULL;
}

__global__ __launch_bounds__(256, 4)
void gno_v61_adapt_l1_megakernel(
    Bucket64_61Dev* __restrict__ buckets, uint32_t num_buckets,
    const OpDesc61Dev* __restrict__ ops, uint32_t num_ops,
    uint8_t* __restrict__ dirty_mask_u8, uint32_t* __restrict__ dirty_list,
    uint32_t* __restrict__ dirty_count, uint64_t* __restrict__ out_vals)
{
    __shared__ PrefetchSlot61 smem_ring[8][8][32];
    const uint32_t warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t total_warps = (gridDim.x * blockDim.x) >> 5;
    const uint32_t g_warp_id = (blockIdx.x * (blockDim.x >> 5)) + warp_id;
    const uint32_t table_bytes = num_buckets * sizeof(Bucket64_61Dev);
    uint32_t* dirty_mask_u32 = reinterpret_cast<uint32_t*>(dirty_mask_u8);
    uint8_t cold_streak = 0u;
    uint32_t tile_base = g_warp_id * 32u, tile_stride = total_warps * 32u;

    while (tile_base < num_ops) {
        uint32_t op_idx = tile_base + lane;
        bool valid = (op_idx < num_ops);
        uint32_t active = __ballot_sync(0xFFFFFFFFu, valid);
        if (!valid) break;
        bool is_cold = gno61_warp_estimate_cold(active, ops[op_idx].b_idx, table_bytes, cold_streak);
        if (!is_cold) {
            OpDesc61Dev op = ops[op_idx]; uint32_t slot = 0u; bool mutated = false;
            uint64_t rv = gno61_exec_bucket_op(buckets, num_buckets, op, slot, mutated);
            if (out_vals) out_vals[op_idx] = rv;
            bool enq = mutated ? gno61_mark_slot_dirty(op.b_idx, slot, dirty_mask_u8, dirty_mask_u32) : false;
            gno61_warp_alloc_dirty(active, enq, op.b_idx, dirty_list, dirty_count);
            tile_base += tile_stride;
        } else {
            #pragma unroll 1
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t pf_op = tile_base + k * tile_stride + lane;
                uint32_t pf_b = (pf_op < num_ops) ? ops[pf_op].b_idx : 0u;
                smem_ring[warp_id][k][lane] = {pf_op, pf_b};
                if (pf_op < num_ops) gno61_prefetch_bucket_l1(&buckets[pf_b]);
            }
            #pragma unroll 1
            for (uint32_t k = 0u; k < 8u; ++k) {
                PrefetchSlot61 ps = smem_ring[warp_id][k][lane];
                bool v_k = (ps.op_idx < num_ops);
                uint32_t act_k = __ballot_sync(0xFFFFFFFFu, v_k);
                if (!v_k) continue;
                OpDesc61Dev op = ops[ps.op_idx]; uint32_t slot = 0u; bool mutated = false;
                uint64_t rv = gno61_exec_bucket_op(buckets, num_buckets, op, slot, mutated);
                if (out_vals) out_vals[ps.op_idx] = rv;
                bool enq = mutated ? gno61_mark_slot_dirty(op.b_idx, slot, dirty_mask_u8, dirty_mask_u32) : false;
                gno61_warp_alloc_dirty(act_k, enq, op.b_idx, dirty_list, dirty_count);
            }
            tile_base += 8u * tile_stride;
        }
    }
}
