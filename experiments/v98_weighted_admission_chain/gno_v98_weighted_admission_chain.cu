/*
 * GNO-OS-V98-WEIGHTED-ADMISSION-SPECULATIVE-CHAIN — Uncompiled CUDA SM80+ Blueprint
 *
 * NOTE: physical_gpu_ready = false in the current x86_64 CPU-only container
 * (no nvcc / no physical NVIDIA GPU). This file documents the intended SM80+
 * persistent-kernel mapping of the v9.8 architecture:
 *   1. Warp-Weighted L0-Chain Admission:
 *        - Cross-warp fused chains (m_count >= 2) bypass the 64-entry ghost ring
 *          and admit directly into L0C on 1st miss (l0c_weighted_admits++).
 *        - Single-warp chains (m_count == 1) require 2-hit ghost confirmation.
 *   2. Utility-Weighted 2-Way L0C Replacement (16 sets x 2 ways = 32 slots):
 *        - utility_score initialized to clen * m_count on insert, saturate-added
 *          on hit; victim selection evicts lower utility_score (tie-break LRU).
 *   3. Asymmetric Fast-Decay Hierarchical EWMA (0..256 scale):
 *        - Standard rise on fault, healthy_streak reset to 0.
 *        - Clean steps with healthy_streak >= 2 decay with fast_shift = max(1, shift - 1).
 *   4. 4-Warp Broadcast Single-Pass CSR Execution over Z/2^64Z:
 *        - 4 warps x 256 uint64_t state (1024 uint64_t per CTA).
 *        - Single shared-memory/L1 read of composed CSR operator broadcast across
 *          all 4 active warps with per-warp selective rollback on trap/version mismatch.
 */

#include <stdint.h>

#ifdef __CUDACC__

#define GNO_V98_CUDA_DIM        256u
#define GNO_V98_CUDA_N_WARPS    4u
#define GNO_V98_CUDA_MAX_NNZ    2048u
#define GNO_V98_CUDA_L0C_SETS   16u
#define GNO_V98_CUDA_L0C_WAYS   2u
#define GNO_V98_CUDA_GHOST_CAP  64u

struct __align__(16) GnoV98CudaChainCSR {
    uint16_t dirty_count;
    uint16_t nnz;
    uint32_t utility_score;
    uint64_t sig_hash;
    uint64_t lru_tick;
    uint8_t  dirty_rows[GNO_V98_CUDA_DIM];
    uint32_t row_ptr[GNO_V98_CUDA_DIM + 1u];
    uint8_t  col_idx[GNO_V98_CUDA_MAX_NNZ];
    uint64_t vals[GNO_V98_CUDA_MAX_NNZ];
};

__device__ __forceinline__ uint32_t gno_v98_cuda_weighted_admit(
    uint64_t *s_ghost_ring,
    uint32_t *s_ghost_head,
    uint64_t sig_hash,
    uint32_t m_count,
    uint32_t enable_ghost_filter,
    uint32_t enable_weighted_admission
) {
    if (!enable_ghost_filter) {
        return 1u; /* Direct 1-hit admission */
    }
    if (enable_weighted_admission && m_count >= 2u) {
        return 2u; /* Warp-weighted 1st-miss direct admission */
    }
    uint64_t tag = sig_hash | 1ULL;
    for (uint32_t i = 0u; i < GNO_V98_CUDA_GHOST_CAP; ++i) {
        if (s_ghost_ring[i] == tag) {
            s_ghost_ring[i] = 0ULL;
            return 1u; /* 2nd-hit ghost promotion */
        }
    }
    uint32_t slot = (*s_ghost_head) & (GNO_V98_CUDA_GHOST_CAP - 1u);
    s_ghost_ring[slot] = tag;
    *s_ghost_head = (slot + 1u) & (GNO_V98_CUDA_GHOST_CAP - 1u);
    return 0u; /* Filtered on 1st miss */
}

__device__ __forceinline__ uint32_t gno_v98_cuda_select_victim(
    const uint32_t u0,
    const uint32_t u1,
    const uint64_t lru0,
    const uint64_t lru1,
    const uint32_t enable_utility_eviction
) {
    uint32_t lru_victim = (lru0 <= lru1) ? 0u : 1u;
    if (!enable_utility_eviction) return lru_victim;
    if (u0 < u1) return 0u;
    if (u1 < u0) return 1u;
    return lru_victim;
}

__device__ __forceinline__ void gno_v98_cuda_ewma_step(
    uint32_t *s_warp_ewma,
    uint32_t *s_global_ewma,
    uint32_t *s_healthy_streak,
    uint32_t warp_id,
    uint32_t fault,
    uint32_t w_shift,
    uint32_t g_shift,
    uint32_t enable_fast_decay
) {
    if (fault) {
        *s_healthy_streak = 0u;
        uint32_t dw = (256u - s_warp_ewma[warp_id]) >> w_shift;
        if (dw == 0u && s_warp_ewma[warp_id] < 256u) dw = 1u;
        s_warp_ewma[warp_id] += dw;

        uint32_t dg = (256u - *s_global_ewma) >> g_shift;
        if (dg == 0u && *s_global_ewma < 256u) dg = 1u;
        *s_global_ewma += dg;
        return;
    }

    (*s_healthy_streak)++;
    uint32_t any_nonzero = (*s_global_ewma > 0u) ||
                           (s_warp_ewma[0] > 0u) || (s_warp_ewma[1] > 0u) ||
                           (s_warp_ewma[2] > 0u) || (s_warp_ewma[3] > 0u);
    uint32_t ew_sh = w_shift;
    uint32_t eg_sh = g_shift;
    if (enable_fast_decay && (*s_healthy_streak >= 2u) && any_nonzero) {
        ew_sh = (w_shift > 1u) ? (w_shift - 1u) : 1u;
        eg_sh = (g_shift > 1u) ? (g_shift - 1u) : 1u;
    }
    if (s_warp_ewma[warp_id] > 0u) {
        uint32_t dw = s_warp_ewma[warp_id] >> ew_sh;
        if (dw == 0u) dw = 1u;
        s_warp_ewma[warp_id] = (s_warp_ewma[warp_id] > dw) ? (s_warp_ewma[warp_id] - dw) : 0u;
    }
    if (*s_global_ewma > 0u) {
        uint32_t dg = (*s_global_ewma) >> eg_sh;
        if (dg == 0u) dg = 1u;
        *s_global_ewma = (*s_global_ewma > dg) ? (*s_global_ewma - dg) : 0u;
    }
}

/*
 * 4-Warp Broadcast CSR Pass (128 threads/CTA = 4 warps x 32 lanes).
 * Each warp owns a 256-element Z/2^64Z state vector (8 rows per lane).
 */
__global__ void gno_v98_exec_weighted_chain_kernel(
    uint64_t * __restrict__ state_global, /* [4][256] */
    const GnoV98CudaChainCSR * __restrict__ csr,
    uint8_t active_warp_mask,
    uint8_t warp_fault_mask
) {
    __shared__ uint64_t s_undo[GNO_V98_CUDA_N_WARPS][GNO_V98_CUDA_DIM];
    __shared__ uint64_t s_tmp[GNO_V98_CUDA_N_WARPS][GNO_V98_CUDA_DIM];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (warp_id >= GNO_V98_CUDA_N_WARPS) return;
    if (!(active_warp_mask & (1u << warp_id))) return;

    uint64_t *w_state = state_global + warp_id * GNO_V98_CUDA_DIM;

    /* 1. Snapshot warp state into shared undo buffer */
    for (uint32_t i = lane; i < GNO_V98_CUDA_DIM; i += 32u) {
        s_undo[warp_id][i] = w_state[i];
    }
    __syncwarp();

    /* 2. Single-pass CSR matvec over dirty rows in Z/2^64Z */
    const uint16_t dcnt = csr->dirty_count;
    for (uint32_t di = lane; di < dcnt; di += 32u) {
        uint32_t r = csr->dirty_rows[di];
        uint32_t k0 = csr->row_ptr[r];
        uint32_t k1 = csr->row_ptr[r + 1u];
        uint64_t acc = 0ULL;
        for (uint32_t k = k0; k < k1; ++k) {
            acc += csr->vals[k] * s_undo[warp_id][csr->col_idx[k]];
        }
        s_tmp[warp_id][r] = acc;
    }
    __syncwarp();

    /* 3. Per-warp selective commit or rollback */
    const uint32_t my_fault = (warp_fault_mask >> warp_id) & 1u;
    if (!my_fault) {
        for (uint32_t di = lane; di < dcnt; di += 32u) {
            uint32_t r = csr->dirty_rows[di];
            w_state[r] = s_tmp[warp_id][r];
        }
    } else {
        for (uint32_t i = lane; i < GNO_V98_CUDA_DIM; i += 32u) {
            w_state[i] = s_undo[warp_id][i];
        }
    }
}

#endif /* __CUDACC__ */
