// GNO-CFG-TENSOR-ISA v8.3 — SM80+/SM90+ CUDA Reference Megakernel
// NOTE: Reference artifact only; physical_gpu_ready = false in CPU-only sandbox.
//
// Combines warp-ballot PC-bucket compaction with dyadic self-loop collapsing
// so multi-block OS control flow graphs execute without SIMT branch serialization.

#include <stdint.h>

#define GNO_V83_DIM        64u
#define GNO_V83_CONST_LANE 63u
#define GNO_V83_HALT       0xFFFFu

extern "C" __global__ void gno_v83_cfg_pc_compact_kernel(
    uint64_t *__restrict__ S_global,         // [64][B] SoA task states
    const uint64_t *__restrict__ M_blocks,   // [N_blk][64][64] fused block matrices
    uint32_t *__restrict__ pc_global,        // [B] current basic-block PC
    const uint32_t *__restrict__ bkt_idx,    // [sub_B] compacted indices for block_k
    uint32_t block_k,
    uint32_t sub_B,
    uint32_t batch_size
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sub_B) return;
    uint32_t tid = bkt_idx[i];
    const uint64_t *M = M_blocks + (size_t)block_k * GNO_V83_DIM * GNO_V83_DIM;

    uint64_t reg[GNO_V83_DIM];
    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V83_DIM; r++) reg[r] = S_global[(size_t)r * batch_size + tid];

    uint64_t nxt[GNO_V83_DIM];
    for (uint32_t r = 0u; r < GNO_V83_CONST_LANE; r++) {
        uint64_t acc = 0ULL;
        const uint64_t *row = M + r * GNO_V83_DIM;
        for (uint32_t c = 0u; c < GNO_V83_DIM; c++) acc += row[c] * reg[c];
        nxt[r] = acc;
    }
    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V83_CONST_LANE; r++) S_global[(size_t)r * batch_size + tid] = nxt[r];
}
