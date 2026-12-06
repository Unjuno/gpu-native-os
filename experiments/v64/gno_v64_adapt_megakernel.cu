// GPU-Native OS v6.4 (`GNO-ADAPT`): SM80+/SM90+ Overflow-Triggered Adaptive B4/B8 + Top-Bit FibHash + Warp-Coalesced IPC
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only):
//   ncu --metrics dram__bytes.sum,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,
//                 smsp__inst_executed_op_ldgsts.sum,
//                 smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
//   plus NVML mJ/op energy integration.

#include <cuda_pipeline.h>
#include <stdint.h>

#define GNO_V64_KEY_BITS 19u
#define GNO_V64_KEY_MASK ((1u << GNO_V64_KEY_BITS) - 1u)
#define GNO_V64_CAP      32768u
#define GNO_V64_FIB_MUL  2654435761u

struct __align__(64) Bucket4_64_GPU {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
};

struct __align__(128) Bucket8_64_GPU {
    uint32_t key_gen[8];
    uint32_t epoch_stamp[8];
    uint64_t val[8];
};

union __align__(128) BucketSlab64_GPU {
    Bucket4_64_GPU b4[GNO_V64_CAP >> 2u];
    Bucket8_64_GPU b8[GNO_V64_CAP >> 3u];
};

__device__ __forceinline__ uint32_t gno_v64_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V64_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ uint64_t gno_v64_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v64_warp_reduce_xor64(uint64_t val) {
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
__device__ __forceinline__ uint64_t gno_v64_probe_direct(
    const BucketSlab64_GPU* __restrict__ slab,
    const uint64_t*         __restrict__ root_pages_flat,
    uint32_t rk,
    uint32_t target,
    uint32_t bucket_shift
) {
    const uint32_t b_idx = gno_v64_fib_high(rk, bucket_shift);
    uint64_t v = __ldg(&root_pages_flat[rk]);
    if constexpr (IsB8) {
        const Bucket8_64_GPU* b = &slab->b8[b_idx];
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
        const Bucket4_64_GPU* b = &slab->b4[b_idx];
        const uint4 kg0 = __ldg(reinterpret_cast<const uint4*>(&b->key_gen[0]));
        if      (kg0.x == target) v = __ldg(&b->val[0]);
        else if (kg0.y == target) v = __ldg(&b->val[1]);
        else if (kg0.z == target) v = __ldg(&b->val[2]);
        else if (kg0.w == target) v = __ldg(&b->val[3]);
    }
    return v;
}

// Warp-coalesced 64-word IPC slice consumer (2 words/lane across 32 lanes, warp-uniform sector bitmap skip)
template <bool SenderIsB8>
__global__ void gno_v64_ipc_consume_sector64_kernel(
    const BucketSlab64_GPU* __restrict__ sender_slab,
    const uint64_t*         __restrict__ sender_sector_bm,
    const uint64_t*         __restrict__ root_pages_flat,
    uint64_t key_hi,
    uint32_t base_key,
    uint32_t sender_gen_hi,
    uint32_t sender_bucket_shift,
    uint32_t p0_avg_ovf,
    uint32_t b8_ovf_thresh,
    uint64_t*               __restrict__ out_ipc_xor,
    uint32_t*               __restrict__ out_b8_selected
) {
    const uint32_t lane = threadIdx.x & 31u;
    if (threadIdx.x >= 32u) return;

    const uint32_t pg  = base_key >> 9;
    const uint32_t off = base_key & 511u;
    const uint32_t sbm = static_cast<uint32_t>((__ldg(&sender_sector_bm[pg]) >> (off >> 3)) & 0xFFULL);

    uint64_t lane_xor = 0ULL;
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t j   = pass * 32u + lane;
        const uint32_t rk  = base_key + j;
        const uint32_t sec = j >> 3;
        uint64_t v;
        if ((sbm & (1u << sec)) == 0u) {
            v = __ldg(&root_pages_flat[rk]);
        } else {
            v = gno_v64_probe_direct<SenderIsB8>(
                sender_slab, root_pages_flat, rk, sender_gen_hi | rk, sender_bucket_shift);
        }
        lane_xor ^= gno_v64_mix64(key_hi | static_cast<uint64_t>(rk)) ^ v;
    }

    const uint64_t warp_xor = gno_v64_warp_reduce_xor64(lane_xor);
    if (lane == 0u) {
        *out_ipc_xor ^= warp_xor;
        if (out_b8_selected) *out_b8_selected = (p0_avg_ovf >= b8_ovf_thresh) ? 1u : 0u;
    }
}
