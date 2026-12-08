// GPU-Native OS v8.2 (`GNO-SUBBLOCK-IR`): SM80+/SM90+ Active-Subspace In-Place Z/2^64Z Kernel
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
#include <stdint.h>
#define GNO_V82_MAX_DIM 64u

__global__ void gno_v82_apply_subblock_inplace_kernel(
    const uint64_t * __restrict__ M_S,   // compact (d+1) x (d+1) operator in Z/2^64Z
    const uint8_t  * __restrict__ regs,  // active_regs[0..d-1]
    uint32_t d,
    uint64_t * __restrict__ S,           // 64 x B SoA state (untouched lanes never read/written)
    uint32_t B
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d == 0u || d >= GNO_V82_MAX_DIM) return;
    const uint32_t ds = d + 1u;
    uint64_t loc[GNO_V82_MAX_DIM];
    for (uint32_t c = 0u; c < d; c++) loc[c] = S[(size_t)regs[c] * B + b];
    loc[d] = 1ULL;
    for (uint32_t r = 0u; r < d; r++) {
        uint64_t acc = 0ULL;
        const uint64_t *mr = &M_S[r * ds];
        for (uint32_t c = 0u; c < ds; c++) acc += mr[c] * loc[c];
        S[(size_t)regs[r] * B + b] = acc;
    }
}
