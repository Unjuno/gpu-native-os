// GPU-Native OS v6.3 (`GNO-HASH`): SM80+/SM90+ Top-Bit Fibonacci Hash + Templated B4/B8 + Gated cp.async.cg + REDUX.SYNC.XOR
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only):
//   ncu --metrics dram__bytes.sum,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,
//                 smsp__inst_executed_op_ldgsts.sum,
//                 smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
//   plus NVML mJ/op energy integration.

#include <cuda_pipeline.h>
#include <stdint.h>

#define GNO_V63_KEY_BITS 19u
#define GNO_V63_KEY_MASK ((1u << GNO_V63_KEY_BITS) - 1u)
#define GNO_V63_CAP      32768u
#define GNO_V63_FIB_MUL  2654435761u

#define GNO_V63_PF_OFF   0u
#define GNO_V63_PF_FORCE 1u
#define GNO_V63_PF_ADAPT 2u

struct __align__(64) Bucket4_63_GPU {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
};

struct __align__(128) Bucket8_63_GPU {
    uint32_t key_gen[8];
    uint32_t epoch_stamp[8];
    uint64_t val[8];
};

union __align__(128) BucketSlab63_GPU {
    Bucket4_63_GPU b4[GNO_V63_CAP >> 2u];
    Bucket8_63_GPU b8[GNO_V63_CAP >> 3u];
};

struct TxOp63_GPU {
    uint32_t asid;
    uint32_t op;
    uint32_t raw_key;
    uint64_t val;
};

__device__ __forceinline__ uint32_t gno_v63_fib_high(uint32_t rk, uint32_t bucket_shift) {
    // Top-bit Knuth Fibonacci hashing: 1 IMUL + 1 SHR, zero runtime mask, bijective on 32-bit ring
    return (rk * GNO_V63_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ uint64_t gno_v63_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v63_warp_reduce_xor64(uint64_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t lo = __reduce_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(val));
    uint32_t hi = __reduce_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(val >> 32));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val ^= __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    return val;
#endif
}

template <bool IsB8>
__device__ __forceinline__ uint64_t gno_v63_probe_l1_direct(
    const BucketSlab63_GPU* __restrict__ slab,
    const uint64_t*         __restrict__ root_pages_flat,
    uint32_t rk,
    uint32_t target,
    uint32_t bucket_shift
) {
    const uint32_t b_idx = gno_v63_fib_high(rk, bucket_shift);
    uint64_t v = __ldg(&root_pages_flat[rk]);
    if constexpr (IsB8) {
        const Bucket8_63_GPU* b = &slab->b8[b_idx];
        const uint4 kg0 = __ldg(reinterpret_cast<const uint4*>(&b->key_gen[0]));
        const uint4 kg1 = __ldg(reinterpret_cast<const uint4*>(&b->key_gen[4]));
        if      (kg0.x == target) v = __ldg(&b->val[0]);
        else if (kg0.y == target) v = __ldg(&b->val[1]);
        else if (kg0.z == target) v = __ldg(&b->val[2]);
        else if (kg0.w == target) v = __ldg(&b->val[3]);
        else if (kg1.x == target) v = __ldg(&b->val[4]);
        else if (kg1.y == target) v = __ldg(&b->val[5]);
        else if (kg1.z == target) v = __ldg(&b->val[6]);
        else if (kg1.w == target) v = __ldg(&b->val[7]);
    } else {
        const Bucket4_63_GPU* b = &slab->b4[b_idx];
        const uint4 kg0 = __ldg(reinterpret_cast<const uint4*>(&b->key_gen[0]));
        if      (kg0.x == target) v = __ldg(&b->val[0]);
        else if (kg0.y == target) v = __ldg(&b->val[1]);
        else if (kg0.z == target) v = __ldg(&b->val[2]);
        else if (kg0.w == target) v = __ldg(&b->val[3]);
    }
    return v;
}

template <bool IsB8>
__global__ void gno_v63_hash_read_batch_kernel(
    const BucketSlab63_GPU* __restrict__ slab,
    const TxOp63_GPU*       __restrict__ ops,
    const uint64_t*         __restrict__ root_pages_flat,
    uint32_t actor_id,
    uint32_t gen_hi,
    uint32_t bucket_shift,
    uint32_t active_pages,
    uint32_t dense_cnt,
    uint32_t prefetch_mode,
    uint32_t pf_gate_pages,
    uint64_t*               __restrict__ out_read_xor,
    uint32_t*               __restrict__ out_cp_async_used
) {
    extern __shared__ __align__(128) uint8_t smem_stage[]; // [2][32][128] = 8 KiB
    const uint32_t lane = threadIdx.x & 31u;
    if (threadIdx.x >= 32u) return;

    const bool use_cp_async =
        (dense_cnt == 0u) &&
        ((prefetch_mode == GNO_V63_PF_FORCE) ||
         (prefetch_mode == GNO_V63_PF_ADAPT && active_pages >= pf_gate_pages));

    uint64_t lane_xor = 0ULL;

    if (!use_cp_async) {
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const TxOp63_GPU op = ops[tile * 32 + lane];
            const uint32_t target = gen_hi | op.raw_key;
            const uint64_t v = gno_v63_probe_l1_direct<IsB8>(
                slab, root_pages_flat, op.raw_key, target, bucket_shift);
            lane_xor ^= gno_v63_mix64((static_cast<uint64_t>(actor_id) << 32) | op.raw_key) ^ v;
        }
    } else {
        constexpr uint32_t kBucketBytes = IsB8 ? 128u : 64u;

        auto issue_tile = [&](int tile, int stage) {
            const uint32_t rk = ops[tile * 32 + lane].raw_key;
            const uint32_t b_idx = gno_v63_fib_high(rk, bucket_shift);
            const uint8_t* g_src = IsB8
                ? reinterpret_cast<const uint8_t*>(&slab->b8[b_idx])
                : reinterpret_cast<const uint8_t*>(&slab->b4[b_idx]);
            uint8_t* s_dst = smem_stage + ((stage * 32u + lane) * 128u);
            #pragma unroll
            for (uint32_t off = 0u; off < kBucketBytes; off += 16u) {
                __pipeline_memcpy_async(s_dst + off, g_src + off, 16u);
            }
            __pipeline_commit();
        };

        issue_tile(0, 0);
        issue_tile(1, 1);

        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            __pipeline_wait_prior(1 - tile);
            const TxOp63_GPU op = ops[tile * 32 + lane];
            const uint32_t target = gen_hi | op.raw_key;
            const uint8_t* s_bkt = smem_stage + ((tile * 32u + lane) * 128u);
            uint64_t v = __ldg(&root_pages_flat[op.raw_key]);
            if constexpr (IsB8) {
                const Bucket8_63_GPU* b = reinterpret_cast<const Bucket8_63_GPU*>(s_bkt);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (b->key_gen[w] == target) { v = b->val[w]; break; }
                }
            } else {
                const Bucket4_63_GPU* b = reinterpret_cast<const Bucket4_63_GPU*>(s_bkt);
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (b->key_gen[w] == target) { v = b->val[w]; break; }
                }
            }
            lane_xor ^= gno_v63_mix64((static_cast<uint64_t>(actor_id) << 32) | op.raw_key) ^ v;
        }
    }

    const uint64_t warp_xor = gno_v63_warp_reduce_xor64(lane_xor);
    if (lane == 0u) {
        *out_read_xor ^= warp_xor;
        if (out_cp_async_used) *out_cp_async_used = use_cp_async ? 1u : 0u;
    }
}
