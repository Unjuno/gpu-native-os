// GPU-Native OS v6.5 (`GNO-ADAPT`): SM80+/SM90+ Telemetry-Gated Shared-Memory Union Filter + Warp-Batched Read Wavefront
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. Device-Side Telemetry Gate (`avg_active_pages >= 64`):
//      Skips the 8 KiB shared-memory `s_union_bm[1024]` preload and union-bitmap updates on hot/dense
//      working sets (`avg_active_pages < 64`), avoiding wasted shared-memory traffic when dense pages dominate.
//   2. Warp-Batched Exec Read Wavefront (`mix64` + `__shfl_xor_sync` tree reduction):
//      Buffers read `(key, val)` pairs per warp lane and executes `mix64` + XOR reduction across 32 lanes
//      in lockstep (mapping 1:1 to CPU AVX-512DQ 8-wide `mix64_vec8` micro-batched read flushing).

#include <stdint.h>

#define GNO_V65_NUM_PAGES   1024u
#define GNO_V65_KEY_BITS    19u
#define GNO_V65_KEY_MASK    ((1u << GNO_V65_KEY_BITS) - 1u)
#define GNO_V65_OP_WRITE    0x80000000u

__device__ __forceinline__ uint64_t gno_v65_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v65_warp_xor_reduce(uint64_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__global__ void gno_v65_adapt_exec_read_wave_kernel(
    uint64_t                     asid_hi,
    const uint32_t* __restrict__ kops,
    const uint64_t* __restrict__ union_bm_global,
    const uint64_t* __restrict__ root_pages_flat,
    uint32_t                     n_ops,
    uint32_t                     avg_active_pages,
    uint64_t*       __restrict__ out_read_xor,
    uint32_t*       __restrict__ slow_indices,
    uint32_t*       __restrict__ slow_count
) {
    __shared__ uint64_t s_union_bm[GNO_V65_NUM_PAGES];
    const int use_union = (avg_active_pages >= 64u);
    if (use_union) {
        for (uint32_t i = threadIdx.x; i < GNO_V65_NUM_PAGES; i += blockDim.x) {
            s_union_bm[i] = union_bm_global[i];
        }
        __syncthreads();
    }

    uint64_t lane_xor = 0ULL;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_ops; i += stride) {
        uint32_t kop = kops[i];
        if ((kop & GNO_V65_OP_WRITE) != 0u) continue;
        uint32_t rk = kop & GNO_V65_KEY_MASK;
        uint32_t pg = rk >> 9;
        uint32_t sec = (rk & 511u) >> 3;
        if (use_union && ((s_union_bm[pg] & (1ULL << sec)) == 0ULL)) {
            uint64_t v = __ldg(&root_pages_flat[rk]);
            lane_xor ^= gno_v65_mix64(asid_hi | (uint64_t)rk) ^ v;
        } else {
            uint32_t pos = atomicAdd(slow_count, 1u);
            slow_indices[pos] = i;
        }
    }
    uint64_t warp_xor = gno_v65_warp_xor_reduce(lane_xor);
    if ((threadIdx.x & 31u) == 0u) {
        atomicXor((unsigned long long*)out_read_xor, (unsigned long long)warp_xor);
    }
}
