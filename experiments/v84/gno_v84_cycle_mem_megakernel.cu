// GNO-CYCLE-MEM-TENSOR-ISA v8.4 — SM80+/SM90+ CUDA Reference Megakernel
// NOTE: Reference artifact only; physical_gpu_ready = false in CPU-only sandbox.
//
// Combines multi-block affine cycle collapsing (M_cycle = M_{k_{m-1}} ... M_{k_0})
// with per-thread OCC sparse write-set buffering for dynamic indirect memory pointers.

#include <stdint.h>

#define GNO_V84_DIM        64u
#define GNO_V84_CONST_LANE 63u
#define GNO_V84_MAX_POWERS 16u

extern "C" __global__ void gno_v84_cycle_dyadic_kernel(
    uint64_t *__restrict__ S_global,          // [64][B] SoA task states
    const uint64_t *__restrict__ M_dyadic,    // [MAX_POWERS][64][64] M_cycle^{2^j}
    const uint32_t *__restrict__ act_idx,     // [act_B] active contexts for bit j
    uint32_t bit_j,
    uint32_t act_B,
    uint32_t batch_size
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= act_B) return;
    uint32_t tid = act_idx[i];
    const uint64_t *M = M_dyadic + (size_t)bit_j * GNO_V84_DIM * GNO_V84_DIM;

    uint64_t reg[GNO_V84_DIM];
    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V84_DIM; r++) reg[r] = S_global[(size_t)r * batch_size + tid];

    uint64_t nxt[GNO_V84_DIM];
    for (uint32_t r = 0u; r < GNO_V84_CONST_LANE; r++) {
        uint64_t acc = 0ULL;
        const uint64_t *row = M + r * GNO_V84_DIM;
        for (uint32_t c = 0u; c < GNO_V84_DIM; c++) acc += row[c] * reg[c];
        nxt[r] = acc;
    }
    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V84_CONST_LANE; r++) S_global[(size_t)r * batch_size + tid] = nxt[r];
}
