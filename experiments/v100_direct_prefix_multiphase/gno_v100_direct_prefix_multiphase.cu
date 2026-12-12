/*
 * GNO-OS-V100-DIRECT-PREFIX-MULTIPHASE — Uncompiled CUDA SM80+ Blueprint
 *
 * NOTE: physical_gpu_ready = false in the current x86_64 CPU-only container
 * (no nvcc / no physical NVIDIA GPU). This file documents the intended SM80+
 * persistent-kernel mapping of the v10.0 architecture:
 *   1. Direct-Fused Prefix-Commit Bypass (enable_direct_prefix_bypass != 0):
 *        - When a speculative chain of length clen >= 2 aborts on warp w at
 *          first_fault_idx >= 1 with enable_prefix_commit != 0, warp w
 *          completely bypasses L0C lookup, ghost ring, L0C insertion, and
 *          O(nnz^2) CSR-CSR composition for the truncated prefix
 *          0 .. first_fault_idx - 1.
 *        - Instead, warp w applies each clean prefix op CSR directly onto its
 *          shared-memory undo snapshot s_undo[w] in O(k * nnz) over Z/2^64Z
 *          with zero L0C misses, zero inserts, and zero cache pollution, before
 *          replaying only the faulting suffix first_fault_idx .. clen - 1.
 *        - When enable_direct_prefix_bypass == 0, the legacy v9.9 L0C-probed
 *          composed prefix CSR path is preserved for direct ablation.
 *   2. Long-Horizon Multi-Phase Half-Life L0C Utility Decay (GNO_V100_MAX_OPS=512):
 *        - Every utility_decay_interval L0C probes, all valid 16x2 L0C slots
 *          halve utility_score = max(1, utility_score >> 1), preventing stale
 *          early-phase hot chains from pinning slots across 512-op phase shifts.
 *   3. All v9.8/v9.9 Mechanisms Preserved:
 *        - Warp-weighted 1st-miss direct admission (m_count >= 2) + 64-entry ghost ring.
 *        - Utility-weighted 2-way L0C replacement (tie-break LRU).
 *        - Asymmetric fast-decay hierarchical EWMA (0..256 scale).
 *        - 4-warp broadcast single-pass CSR execution over Z/2^64Z.
 */

#include <stdint.h>

#ifdef __CUDACC__

#define GNO_V100_CUDA_DIM        256u
#define GNO_V100_CUDA_N_WARPS    4u
#define GNO_V100_CUDA_MAX_NNZ    2048u
#define GNO_V100_CUDA_MAX_CHAIN  8u
#define GNO_V100_CUDA_MAX_OPS    512u
#define GNO_V100_CUDA_L0C_SETS   16u
#define GNO_V100_CUDA_L0C_WAYS   2u
#define GNO_V100_CUDA_GHOST_CAP  64u

struct __align__(16) GnoV100CudaChainCSR {
    uint16_t dirty_count;
    uint16_t nnz;
    uint32_t utility_score;
    uint64_t sig_hash;
    uint64_t lru_tick;
    uint8_t  valid;
    uint8_t  clen;
    uint16_t _pad0;
    uint32_t _pad1;
    uint8_t  dirty_rows[GNO_V100_CUDA_DIM];
    uint32_t row_ptr[GNO_V100_CUDA_DIM + 1u];
    uint8_t  col_idx[GNO_V100_CUDA_MAX_NNZ];
    uint64_t vals[GNO_V100_CUDA_MAX_NNZ];
};

__device__ __forceinline__ void gno_v100_cuda_utility_decay_sweep(
    GnoV100CudaChainCSR *l0c_slots,
    uint64_t *s_probe_count,
    uint32_t utility_decay_interval,
    uint64_t *s_decay_events
) {
    if (utility_decay_interval == 0u) return;
    (*s_probe_count)++;
    if (((*s_probe_count) % (uint64_t)utility_decay_interval) != 0ULL) return;

    const uint32_t total_slots = GNO_V100_CUDA_L0C_SETS * GNO_V100_CUDA_L0C_WAYS;
    for (uint32_t i = 0u; i < total_slots; ++i) {
        if (l0c_slots[i].valid) {
            uint32_t u = l0c_slots[i].utility_score;
            l0c_slots[i].utility_score = (u > 1u) ? (u >> 1) : 1u;
        }
    }
    (*s_decay_events)++;
}

__device__ __forceinline__ uint32_t gno_v100_cuda_weighted_admit(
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
    for (uint32_t i = 0u; i < GNO_V100_CUDA_GHOST_CAP; ++i) {
        if (s_ghost_ring[i] == tag) {
            s_ghost_ring[i] = 0ULL;
            return 1u; /* 2nd-hit ghost promotion */
        }
    }
    uint32_t slot = (*s_ghost_head) & (GNO_V100_CUDA_GHOST_CAP - 1u);
    s_ghost_ring[slot] = tag;
    *s_ghost_head = (slot + 1u) & (GNO_V100_CUDA_GHOST_CAP - 1u);
    return 0u; /* Filtered on 1st miss */
}

__device__ __forceinline__ uint32_t gno_v100_cuda_select_victim(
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

__device__ __forceinline__ void gno_v100_cuda_ewma_step(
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

__device__ __forceinline__ void gno_v100_cuda_apply_csr_warp(
    uint64_t * __restrict__ s_cur,
    uint64_t * __restrict__ s_tmp,
    const GnoV100CudaChainCSR * __restrict__ csr,
    uint32_t lane
) {
    const uint16_t dcnt = csr->dirty_count;
    for (uint32_t di = lane; di < dcnt; di += 32u) {
        uint32_t r = csr->dirty_rows[di];
        uint32_t k0 = csr->row_ptr[r];
        uint32_t k1 = csr->row_ptr[r + 1u];
        uint64_t acc = 0ULL;
        for (uint32_t k = k0; k < k1; ++k) {
            acc += csr->vals[k] * s_cur[csr->col_idx[k]];
        }
        s_tmp[r] = acc;
    }
    __syncwarp();
    for (uint32_t di = lane; di < dcnt; di += 32u) {
        uint32_t r = csr->dirty_rows[di];
        s_cur[r] = s_tmp[r];
    }
    __syncwarp();
}

/*
 * 4-Warp Broadcast CSR Pass with Direct-Fused Prefix-Commit Bypass
 * (128 threads/CTA = 4 warps x 32 lanes).
 * Each warp owns a 256-element Z/2^64Z state vector (8 rows per lane).
 *
 * When warp_fault_mask indicates an abort and warp_first_fault[w] >= 1 with
 * enable_prefix_commit != 0:
 *   - If enable_direct_prefix_bypass != 0: warp w applies the individual clean
 *     prefix op CSRs (prefix_op_csrs[w * GNO_V100_CUDA_MAX_CHAIN + i] for
 *     i = 0 .. ff - 1) directly in shared memory against s_undo[w], bypassing
 *     L0C lookup, insertion, and CSR-CSR composition completely.
 *   - Otherwise: warp w applies the L0C-composed prefix_csrs[w] directly.
 */
__global__ void gno_v100_exec_direct_prefix_kernel(
    uint64_t * __restrict__ state_global, /* [4][256] */
    const GnoV100CudaChainCSR * __restrict__ full_csr,
    const GnoV100CudaChainCSR * const * __restrict__ prefix_op_csrs, /* [4 * MAX_CHAIN], direct bypass */
    const GnoV100CudaChainCSR * const * __restrict__ prefix_csrs,    /* [4], L0C fallback */
    uint8_t active_warp_mask,
    uint8_t warp_fault_mask,
    uint32_t enable_prefix_commit,
    uint32_t enable_direct_prefix_bypass,
    const uint8_t * __restrict__ warp_first_fault /* [4] */
) {
    __shared__ uint64_t s_undo[GNO_V100_CUDA_N_WARPS][GNO_V100_CUDA_DIM];
    __shared__ uint64_t s_tmp[GNO_V100_CUDA_N_WARPS][GNO_V100_CUDA_DIM];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (warp_id >= GNO_V100_CUDA_N_WARPS) return;
    if (!(active_warp_mask & (1u << warp_id))) return;

    uint64_t *w_state = state_global + warp_id * GNO_V100_CUDA_DIM;

    /* 1. Snapshot warp state into shared undo buffer */
    for (uint32_t i = lane; i < GNO_V100_CUDA_DIM; i += 32u) {
        s_undo[warp_id][i] = w_state[i];
    }
    __syncwarp();

    /* 2. Speculative single-pass CSR matvec over dirty rows in Z/2^64Z */
    const uint16_t dcnt = full_csr->dirty_count;
    for (uint32_t di = lane; di < dcnt; di += 32u) {
        uint32_t r = full_csr->dirty_rows[di];
        uint32_t k0 = full_csr->row_ptr[r];
        uint32_t k1 = full_csr->row_ptr[r + 1u];
        uint64_t acc = 0ULL;
        for (uint32_t k = k0; k < k1; ++k) {
            acc += full_csr->vals[k] * s_undo[warp_id][full_csr->col_idx[k]];
        }
        s_tmp[warp_id][r] = acc;
    }
    __syncwarp();

    /* 3. Per-warp selective commit, direct prefix-commit, or full rollback */
    const uint32_t my_fault = (warp_fault_mask >> warp_id) & 1u;
    if (!my_fault) {
        for (uint32_t di = lane; di < dcnt; di += 32u) {
            uint32_t r = full_csr->dirty_rows[di];
            w_state[r] = s_tmp[warp_id][r];
        }
        return;
    }

    const uint8_t ff = warp_first_fault ? warp_first_fault[warp_id] : 0u;
    if (enable_prefix_commit && ff >= 1u) {
        if (enable_direct_prefix_bypass && prefix_op_csrs) {
            /* Direct-Fused Prefix-Commit Bypass: apply ops 0..ff-1 in shared memory */
            const uint32_t base_idx = warp_id * GNO_V100_CUDA_MAX_CHAIN;
            for (uint32_t i = 0u; i < ff; ++i) {
                const GnoV100CudaChainCSR *op_csr = prefix_op_csrs[base_idx + i];
                if (op_csr != nullptr) {
                    gno_v100_cuda_apply_csr_warp(s_undo[warp_id], s_tmp[warp_id], op_csr, lane);
                }
            }
            for (uint32_t i = lane; i < GNO_V100_CUDA_DIM; i += 32u) {
                w_state[i] = s_undo[warp_id][i];
            }
            return;
        }

        if (prefix_csrs && prefix_csrs[warp_id] != nullptr) {
            gno_v100_cuda_apply_csr_warp(s_undo[warp_id], s_tmp[warp_id], prefix_csrs[warp_id], lane);
            for (uint32_t i = lane; i < GNO_V100_CUDA_DIM; i += 32u) {
                w_state[i] = s_undo[warp_id][i];
            }
            return;
        }
    }

    /* Full rollback: restore pre-chain snapshot */
    for (uint32_t i = lane; i < GNO_V100_CUDA_DIM; i += 32u) {
        w_state[i] = s_undo[warp_id][i];
    }
}

#endif /* __CUDACC__ */
