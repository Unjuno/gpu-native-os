// GPU-Native OS v8.1 (`GNO-MATPOW-IR`): SM80+/SM90+ Warp-Cooperative Exact Z/2^64Z MatPow Loop Accelerator
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
#include <stdint.h>
#define GNO_V81_DIM 64u

__global__ void gno_v81_apply_matpow_kernel(
    const uint64_t * __restrict__ M_T,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t B
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    for (uint32_t r = 0u; r < GNO_V81_DIM; r++) {
        uint64_t acc = 0ULL;
        const uint64_t *mr = &M_T[r * GNO_V81_DIM];
        for (uint32_t c = 0u; c < GNO_V81_DIM; c++) {
            acc += mr[c] * S_in[(size_t)c * B + b];
        }
        S_out[(size_t)r * B + b] = acc;
    }
}
