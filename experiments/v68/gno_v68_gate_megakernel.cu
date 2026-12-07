// GPU-Native OS v6.8 (`GNO-GATE`): SM80+/SM90+ 32-Lane Warp-Coalesced Clean-Page Recovery Wavefront
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitive incorporated:
//   Maps 8 consecutive clean/dense/m4-fast pages (4 deterministic samples/page = 32 words) onto a single
//   32-lane GPU warp: each lane computes one `(key, __ldg(val))` mix64 + XOR and reduces across all 32 lanes
//   with a single `__shfl_xor_sync` tree reduction (mirroring CPU 8-wide 512-bit AVX-512DQ `rec_wave8`).

#include <stdint.h>

__device__ __forceinline__ uint64_t gno_v68_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v68_warp_xor_reduce(uint64_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__global__ void gno_v68_gate_rec_clean_warp_kernel(
    uint32_t                     asid,
    const uint32_t* __restrict__ clean_pages,
    uint32_t                     n_clean_pages,
    const uint64_t* __restrict__ root_pages_flat,
    uint64_t*       __restrict__ out_rec_xor
) {
    uint64_t a_hi = ((uint64_t)asid) << 32;
    uint64_t lane_xor = 0ULL;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t total_samples = n_clean_pages << 2;

    for (uint32_t idx = tid; idx < total_samples; idx += stride) {
        uint32_t p = clean_pages[idx >> 2];
        uint32_t s = idx & 3u;
        uint32_t off = (p * 37u + s * 113u + asid * 17u) & 511u;
        uint32_t rk = (p << 9) | off;
        uint64_t v = __ldg(&root_pages_flat[rk]);
        lane_xor ^= gno_v68_mix64(a_hi | (uint64_t)rk) ^ v;
    }

    uint64_t warp_xor = gno_v68_warp_xor_reduce(lane_xor);
    if ((threadIdx.x & 31u) == 0u) {
        atomicXor((unsigned long long*)out_rec_xor, (unsigned long long)warp_xor);
    }
}
