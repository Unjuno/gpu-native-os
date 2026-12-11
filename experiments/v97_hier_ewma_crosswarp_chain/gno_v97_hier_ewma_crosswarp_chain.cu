/*
 * GNO-OS-V97-HIERARCHICAL-EWMA-CROSSWARP-CHAIN — Uncompiled CUDA SM80+ Blueprint
 *
 * NOTE: physical_gpu_ready = false in the current x86_64 CPU-only container
 * (no nvcc / no physical NVIDIA GPU). This file documents the intended
 * GPU-native persistent-kernel mapping of:
 *   1. Hierarchical Global + Per-Warp Fault-Dispersion EWMA Gate
 *   2. Cross-Warp Homogeneous Temporal Chain Fusion with Per-Warp Selective Rollback
 *   3. 2-Hit Ghost-Filtered L0-Chain Composite CSR Admission (128 x uint16_t = 256B)
 *
 * Architecture mapping (4 warps x 32 lanes = 128 threads/CTA, 32 state rows):
 *   - __shared__ holds s_global_ewma_q16, s_warp_ewma_q16[4], and s_l0c_ghost[128].
 *   - Wave scheduler counts active_faulty_warps = |{w : s_warp_ewma_q16[w] > T/2}|.
 *     If active_faulty_warps >= 2 and s_global_ewma_q16 > T, all warps escalate to
 *     chain length 1; otherwise strict per-warp fault isolation is preserved.
 *   - When 2..4 warps share an identical ordered chain signature (prog_id, version, steps),
 *     L0-Chain is probed ONCE (with 2-hit ghost admission filtering on miss), and all
 *     participating warps execute the pre-composed CSR operator in ONE broadcast pass,
 *     sharing L1/SMEM reads of chain_csr->col_idx[] and chain_csr->val[].
 *   - On trap, each participating warp checks its own fault bit: healthy warps commit
 *     immediately, while ONLY faulting warp(s) restore union_dirty rows from s_undo[w]
 *     and replay individual chain links.
 */

#include <stdint.h>

#ifdef __CUDACC__

#define GNO_V97_CUDA_NROWS      32
#define GNO_V97_CUDA_WARP_LANES 32
#define GNO_V97_CUDA_NUM_WARPS  4
#define GNO_V97_CUDA_MAX_NNZ    512
#define GNO_V97_CUDA_GHOST_CAP  128

struct __align__(16) GnoV97CudaChainCSR {
    uint8_t  u_cnt;
    uint8_t  union_dirty[GNO_V97_CUDA_NROWS];
    uint16_t row_off[GNO_V97_CUDA_NROWS + 1];
    uint8_t  col_idx[GNO_V97_CUDA_MAX_NNZ];
    uint64_t val[GNO_V97_CUDA_MAX_NNZ];
};

__device__ __forceinline__ uint32_t gno_v97_hier_ewma_eff_chain(
    const uint32_t* s_warp_ewma_q16,
    uint32_t global_ewma_q16,
    uint32_t warp_id,
    uint32_t max_chain,
    uint32_t thresh_q16,
    uint32_t enable_hier_dispersion
) {
    uint32_t active_faulty = 0U;
    uint32_t half_thresh = thresh_q16 >> 1;
    #pragma unroll
    for (uint32_t w = 0; w < GNO_V97_CUDA_NUM_WARPS; ++w) {
        if (s_warp_ewma_q16[w] > half_thresh) active_faulty++;
    }
    if (enable_hier_dispersion && active_faulty >= 2U && global_ewma_q16 > thresh_q16) {
        return 1U;
    }
    return (s_warp_ewma_q16[warp_id] > thresh_q16) ? 1U : max_chain;
}

__device__ __forceinline__ int gno_v97_ghost_admit(
    uint16_t* s_l0c_ghost,
    uint64_t sig_hash
) {
    uint32_t gslot = (uint32_t)((sig_hash >> 16) & (GNO_V97_CUDA_GHOST_CAP - 1U));
    uint16_t fp = (uint16_t)(sig_hash >> 32) | 1U;
    if (s_l0c_ghost[gslot] != fp) {
        s_l0c_ghost[gslot] = fp;
        return 0; /* 1st hit: filter streaming pollution */
    }
    return 1; /* 2nd hit: admit into L0-Chain */
}

__device__ __forceinline__ void gno_v97_ewma_update(
    uint32_t* s_global_ewma_q16,
    uint32_t* s_warp_ewma_q16,
    uint32_t warp_id,
    uint32_t fault_flag
) {
    uint32_t add = fault_flag ? 8192U : 0U;
    uint32_t wcur = s_warp_ewma_q16[warp_id];
    s_warp_ewma_q16[warp_id] = wcur - (wcur >> 3) + add;
    uint32_t gcur = *s_global_ewma_q16;
    *s_global_ewma_q16 = gcur - (gcur >> 3) + add;
}

/*
 * Cross-Warp Homogeneous Chain Fusion kernel:
 * All warps in merged_warp_mask share a single L0-Chain CSR operator broadcast from
 * __shared__ / L1, with independent per-warp selective rollback on warp_fault_mask.
 */
__global__ void gno_v97_exec_crosswarp_chain_kernel(
    uint64_t* __restrict__ state_global, /* [32][128] row-major */
    const GnoV97CudaChainCSR* __restrict__ chain_csr,
    uint8_t merged_warp_mask,
    uint8_t warp_fault_mask, /* bit w = 1 if warp w trapped during this chain */
    uint32_t* __restrict__ s_global_ewma_q16,
    uint32_t* __restrict__ s_warp_ewma_q16
) {
    __shared__ uint64_t s_undo[GNO_V97_CUDA_NUM_WARPS][GNO_V97_CUDA_NROWS][GNO_V97_CUDA_WARP_LANES];
    __shared__ uint64_t s_tmp[GNO_V97_CUDA_NUM_WARPS][GNO_V97_CUDA_NROWS][GNO_V97_CUDA_WARP_LANES];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;

    if (!(merged_warp_mask & (1U << warp_id))) return;

    const uint32_t base_col = warp_id * GNO_V97_CUDA_WARP_LANES + lane;
    const uint8_t u_cnt = chain_csr->u_cnt;

    /* 1. Save union_dirty rows for each active warp into its private undo slice */
    for (uint8_t ui = 0; ui < u_cnt; ++ui) {
        uint8_t r = chain_csr->union_dirty[ui];
        s_undo[warp_id][ui][lane] = state_global[(uint32_t)r * 128U + base_col];
    }

    /* 2. Single-pass CSR matvec broadcast across all fused warps over Z/2^64Z */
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

    /* 3. Per-warp selective atomic commit / rollback */
    const uint32_t my_fault = (warp_fault_mask >> warp_id) & 1U;
    if (!my_fault) {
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
        gno_v97_ewma_update(s_global_ewma_q16, s_warp_ewma_q16, warp_id, my_fault);
    }
}

#endif /* __CUDACC__ */
