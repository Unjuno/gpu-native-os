/*
 * GNO-OS-V96-WARP-EWMA-CHAIN-CACHE — Uncompiled CUDA SM80+ Blueprint
 *
 * NOTE: physical_gpu_ready = false in the current x86_64 CPU-only container
 * (no nvcc / no physical NVIDIA GPU). This file documents the intended
 * GPU-native persistent-kernel mapping of Per-Warp EWMA fault isolation
 * and L0-Chain Composite CSR execution in __shared__ / L2-resident memory.
 *
 * Architecture mapping (4 warps x 32 lanes = 128 threads/CTA, 32 state rows):
 *   - Each warp w in {0..3} owns an isolated Q16 EWMA fault register
 *     s_warp_ewma_q16[w] in __shared__, updated lock-free by lane 0 of warp w.
 *   - A noisy warp experiencing a fault storm throttles ONLY its own temporal
 *     chain length to 1, while healthy warps continue fusing chains up to C.
 *   - L0-Chain Composite CSR cache (64 slots, 2-way set-associative) stores
 *     pre-composed K_chain = K_c * ... * K_1 operators indexed by exact
 *     ordered (prog_id, prog_version, steps) tuple signatures.
 *   - On L0-Chain hit, each warp executes the entire serial chain in ONE
 *     register-resident pass over union_dirty rows, saving only union_dirty
 *     rows to per-warp sparse undo buffer for exact rollback on runtime trap.
 */

#include <stdint.h>

#ifdef __CUDACC__

#define GNO_V96_CUDA_NROWS      32
#define GNO_V96_CUDA_WARP_LANES 32
#define GNO_V96_CUDA_NUM_WARPS  4
#define GNO_V96_CUDA_MAX_NNZ    512

struct __align__(16) GnoV96CudaChainCSR {
    uint8_t  u_cnt;
    uint8_t  union_dirty[GNO_V96_CUDA_NROWS];
    uint16_t row_off[GNO_V96_CUDA_NROWS + 1];
    uint8_t  col_idx[GNO_V96_CUDA_MAX_NNZ];
    uint64_t val[GNO_V96_CUDA_MAX_NNZ];
};

__device__ __forceinline__ void gno_v96_warp_ewma_update(
    uint32_t* s_warp_ewma_q16,
    uint32_t warp_id,
    uint32_t fault_flag
) {
    uint32_t cur = s_warp_ewma_q16[warp_id];
    uint32_t sample = fault_flag ? 65536U : 0U;
    /* alpha = 1/8 fixed-point Q16 EWMA */
    s_warp_ewma_q16[warp_id] = cur - (cur >> 3) + (sample >> 3);
}

__global__ void gno_v96_exec_l0_chain_warp_kernel(
    uint64_t* __restrict__ state_global, /* [32][128] row-major */
    const GnoV96CudaChainCSR* __restrict__ chain_csr,
    uint8_t warp_mask,
    uint32_t fault_flag,
    uint32_t* __restrict__ s_warp_ewma_q16
) {
    __shared__ uint64_t s_undo[GNO_V96_CUDA_NUM_WARPS][GNO_V96_CUDA_NROWS][GNO_V96_CUDA_WARP_LANES];
    __shared__ uint64_t s_tmp[GNO_V96_CUDA_NUM_WARPS][GNO_V96_CUDA_NROWS][GNO_V96_CUDA_WARP_LANES];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;

    if (!(warp_mask & (1U << warp_id))) return;

    const uint32_t base_col = warp_id * GNO_V96_CUDA_WARP_LANES + lane;
    const uint8_t u_cnt = chain_csr->u_cnt;

    /* 1. Save union dirty rows to per-warp sparse undo buffer */
    for (uint8_t ui = 0; ui < u_cnt; ++ui) {
        uint8_t r = chain_csr->union_dirty[ui];
        s_undo[warp_id][ui][lane] = state_global[(uint32_t)r * 128U + base_col];
    }

    /* 2. Single-pass register-resident CSR matvec over Z/2^64Z */
    for (uint8_t ui = 0; ui < u_cnt; ++ui) {
        uint64_t acc = 0ULL;
        uint16_t k0 = chain_csr->row_off[ui];
        uint16_t k1 = chain_csr->row_off[ui + 1];
        for (uint16_t e = k0; e < k1; ++e) {
            uint8_t col = chain_csr->col_idx[e];
            acc += chain_csr->val[e] * state_global[(uint32_t)col * 128U + base_col];
        }
        s_tmp[warp_id][ui][lane] = acc;
    }

    /* 3. Commit or rollback strictly within this warp (fault-isolated) */
    if (!fault_flag) {
        for (uint8_t ui = 0; ui < u_cnt; ++ui) {
            uint8_t r = chain_csr->union_dirty[ui];
            state_global[(uint32_t)r * 128U + base_col] = s_tmp[warp_id][ui][lane];
        }
    } else {
        for (uint8_t ui = 0; ui < u_cnt; ++ui) {
            uint8_t r = chain_csr->union_dirty[ui];
            state_global[(uint32_t)r * 128U + base_col] = s_undo[warp_id][ui][lane];
        }
    }

    if (lane == 0U) {
        gno_v96_warp_ewma_update(s_warp_ewma_q16, warp_id, fault_flag);
    }
}

#endif /* __CUDACC__ */
