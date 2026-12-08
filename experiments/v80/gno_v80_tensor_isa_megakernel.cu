// GPU-Native OS v8.0 (`GNO-TENSOR-ISA`): SM80+/SM90+ Exact Z/2^64Z Fused Basic-Block Matrix Execution Kernel
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU-Native OS ISA execution:
//   Each warp executes a fused K-instruction basic block M_block in (Z/2^64Z)^{64x64} across 32 OS task contexts
//   in lockstep (zero branch divergence, zero per-instruction decode, coalesced SoA register-state loads).

#include <stdint.h>

#define GNO_V80_DIM 64u

__global__ void gno_v80_csr_fused_block_kernel(
    const uint32_t * __restrict__ row_ptr,
    const uint16_t * __restrict__ col_idx,
    const uint64_t * __restrict__ val,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t B
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    for (uint32_t r = 0u; r < GNO_V80_DIM; r++) {
        const uint32_t p0 = row_ptr[r];
        const uint32_t p1 = row_ptr[r + 1u];
        uint64_t acc = 0ULL;
        for (uint32_t p = p0; p < p1; p++) {
            acc += val[p] * S_in[(size_t)col_idx[p] * B + b];
        }
        S_out[(size_t)r * B + b] = acc;
    }
}
