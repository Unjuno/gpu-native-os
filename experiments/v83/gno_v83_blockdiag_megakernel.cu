// GPU-Native OS v8.3 (`GNO-BLOCKDIAG-IR`): SM80+/SM90+ Multi-Block-Diagonal Zero-Sync Kernel
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
#include <stdint.h>
#define GNO_V83_MAX_DIM 64u

// Grid.y = block_id (decoupled WCC subsystem), Grid.x = batch tile (zero cross-block sync required)
__global__ void gno_v83_apply_blockdiag_inplace_kernel(
    const uint64_t * __restrict__ M_pool,
    const uint32_t * __restrict__ pool_offsets,
    const uint32_t * __restrict__ block_dims,
    const uint8_t  * __restrict__ active_regs_flat, // [block_id * 64 + idx]
    uint64_t * __restrict__ S,
    uint32_t B
) {
    const uint32_t blk = blockIdx.y;
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t d = block_dims[blk];
    if (b >= B || d == 0u || d >= GNO_V83_MAX_DIM) return;
    const uint32_t ds = d + 1u;
    const uint64_t *M = &M_pool[pool_offsets[blk]];
    const uint8_t *regs = &active_regs_flat[blk * GNO_V83_MAX_DIM];
    uint64_t loc[GNO_V83_MAX_DIM];
    for (uint32_t c = 0u; c < d; c++) loc[c] = S[(size_t)regs[c] * B + b];
    loc[d] = 1ULL;
    for (uint32_t r = 0u; r < d; r++) {
        uint64_t acc = 0ULL;
        const uint64_t *mr = &M[r * ds];
        for (uint32_t c = 0u; c < ds; c++) acc += mr[c] * loc[c];
        S[(size_t)regs[r] * B + b] = acc;
    }
}
