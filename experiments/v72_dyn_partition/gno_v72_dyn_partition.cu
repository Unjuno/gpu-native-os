/*
 * gno_v72_dyn_partition.cu
 *
 * Self-contained CUDA kernel for v7.2 (GNO-DYNAMIC-PARTITION):
 *   - Spatial CTA partitioning with warp-batched cross-partition work-stealing
 *   - Can be compiled directly via `nvcc -O3 gno_v72_dyn_partition.cu -o gno_v72_gpu`
 *     when a physical NVIDIA GPU is attached.
 *
 * NOTE: physical_gpu_ready = false in CPU-only validation container.
 */

#include <stdint.h>

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t gno_v72_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__global__ void gno_v72_dyn_steal_kernel(
    const uint64_t *__restrict__ src,
    uint64_t *__restrict__ dst,
    unsigned int *__restrict__ part_cursors,
    const unsigned int *__restrict__ part_ends,
    uint32_t num_parts,
    uint32_t batch_size,
    uint32_t work_iters
) {
    uint32_t my_part = blockIdx.x % num_parts;
    for (uint32_t p_off = 0; p_off < num_parts; ++p_off) {
        uint32_t p = (my_part + p_off) % num_parts;
        for (;;) {
            __shared__ unsigned int s_start;
            if (threadIdx.x == 0) s_start = atomicAdd(&part_cursors[p], batch_size);
            __syncthreads();
            unsigned int base = s_start, end = part_ends[p];
            if (base >= end) break;
            unsigned int limit = (base + batch_size < end) ? (base + batch_size) : end;
            for (unsigned int idx = base + threadIdx.x; idx < limit; idx += blockDim.x) {
                uint64_t acc = src[idx] ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(idx + 1U));
                for (uint32_t k = 0; k < work_iters; ++k) acc = gno_v72_mix64(acc + (uint64_t)k);
                dst[idx] = acc;
            }
            __syncthreads();
        }
    }
}
#endif
