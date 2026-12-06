// GPU-Native OS v6.1 (`GNO-PREFETCH`): SM80+/SM90+ Union-Aliased Slab + cp.async 2-Stage Lookahead + Warp REDUX.SYNC.XOR
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. `BucketSlab61_GPU` (union-aliased 128B-aligned slab, 50% memory footprint reduction vs separate B4+B8):
//        - `Bucket4_61_GPU` (64B) vs `Bucket8_61_GPU` (128B = 1 exact GPU L1/L2 cache line).
//   2. 2-Stage Asynchronous Global->Shared Lookahead (`cp.async.cg` / `__pipeline_memcpy_async`):
//        - Maps CPU `PREFETCHT1` (L2-cached, L1D-bypass) directly to `cp.async.cg.shared.global` 16B transfers.
//   3. SM80+ Hardware Warp XOR Reduction (`__reduce_xor_sync` / `REDUX.SYNC.XOR.B32` with `__shfl_xor_sync` fallback):
//        - Replaces scalar read_xor accumulation with warp-wide batched reduction, bit-exact under (Z_2^64, XOR).

#include <cuda_pipeline.h>
#include <stdint.h>

#define GNO_V61_KEY_BITS 19u
#define GNO_V61_KEY_MASK ((1u << GNO_V61_KEY_BITS) - 1u)
#define GNO_V61_CAP      32768u

struct __align__(64) Bucket4_61_GPU {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
};

struct __align__(128) Bucket8_61_GPU {
    uint32_t key_gen[8];
    uint32_t epoch_stamp[8];
    uint64_t val[8];
};

union __align__(128) BucketSlab61_GPU {
    Bucket4_61_GPU b4[GNO_V61_CAP >> 2u];
    Bucket8_61_GPU b8[GNO_V61_CAP >> 3u];
};

struct TxOp61_GPU {
    uint32_t asid;
    uint32_t op;
    uint32_t raw_key;
    uint64_t val;
};

__device__ __forceinline__ uint64_t gno_v61_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v61_warp_reduce_xor64(uint64_t val) {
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

// 2-stage cp.async.cg lookahead over a 64-op read-only batch (2 tiles of 32 lanes)
// Note: Write-containing batches map 1 ASID per warp lane to eliminate intra-batch RAW hazards.
__global__ void gno_v61_prefetch_read_batch_kernel(
    const BucketSlab61_GPU* __restrict__ slab,
    const TxOp61_GPU*       __restrict__ ops,
    const uint64_t*         __restrict__ root_pages_flat,
    uint32_t actor_id,
    uint32_t gen_hi,
    uint32_t b_mask,
    bool is_b8,
    uint64_t*               __restrict__ out_read_xor
) {
    extern __shared__ __align__(128) uint8_t smem_stage[]; // [2][32][128] = 8 KiB
    const uint32_t lane = threadIdx.x & 31u;
    if (threadIdx.x >= 32u) return;
    const uint32_t b_bytes = is_b8 ? 128u : 64u;
    const uint32_t shift = is_b8 ? 3u : 2u;

    auto issue_tile = [&](int tile, int stage) {
        const uint32_t rk = ops[tile * 32 + lane].raw_key;
        const uint32_t b_idx = ((rk * 2654435761u) >> shift) & b_mask;
        const uint8_t* g_src = is_b8
            ? reinterpret_cast<const uint8_t*>(&slab->b8[b_idx])
            : reinterpret_cast<const uint8_t*>(&slab->b4[b_idx]);
        uint8_t* s_dst = smem_stage + ((stage * 32u + lane) * 128u);
        for (uint32_t off = 0u; off < b_bytes; off += 16u) {
            __pipeline_memcpy_async(s_dst + off, g_src + off, 16u);
        }
        __pipeline_commit();
    };

    issue_tile(0, 0);
    issue_tile(1, 1);

    uint64_t lane_xor = 0ULL;
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        __pipeline_wait_prior(1 - tile);
        const TxOp61_GPU op = ops[tile * 32 + lane];
        const uint32_t target = gen_hi | op.raw_key;
        const uint8_t* s_bkt = smem_stage + ((tile * 32u + lane) * 128u);
        uint64_t v = __ldg(&root_pages_flat[op.raw_key]);
        if (is_b8) {
            const Bucket8_61_GPU* b = reinterpret_cast<const Bucket8_61_GPU*>(s_bkt);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (b->key_gen[w] == target) { v = b->val[w]; break; }
            }
        } else {
            const Bucket4_61_GPU* b = reinterpret_cast<const Bucket4_61_GPU*>(s_bkt);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (b->key_gen[w] == target) { v = b->val[w]; break; }
            }
        }
        lane_xor ^= gno_v61_mix64((static_cast<uint64_t>(actor_id) << 32) | op.raw_key) ^ v;
    }

    uint64_t warp_xor = gno_v61_warp_reduce_xor64(lane_xor);
    if (lane == 0u) *out_read_xor ^= warp_xor;
}
