/*
 * GNO-OS-V101-GHOST-GATED-DIRECT-EXEC — Uncompiled CUDA SM80+ Blueprint
 *
 * NOTE: physical_gpu_ready = false in the current x86_64 CPU-only container
 * (no nvcc / no physical NVIDIA GPU). This file documents the intended SM80+
 * persistent-kernel mapping of the v10.1 architecture:
 *   1. Ghost-Gated Direct Execution Bypass (enable_ghost_direct_exec != 0):
 *        - On a single-warp (m_count == 1, clen >= 2) L0C miss when
 *          enable_ghost_filter != 0 and the 64-entry ghost tag ring rejects
 *          the 1st-hit cold chain (admit == 0), warp w completely bypasses
 *          O(nnz^2) CSR-CSR composition and L0C insertion.
 *        - Instead, warp w executes each chain op CSR directly in shared
 *          memory in O(clen * nnz) over Z/2^64Z, preserving exact bit-for-bit
 *          equivalence with M0_NO_CHAIN and M2_V100_UNIFIED.
 *   2. Adaptive Phase-Shift Utility Decay (enable_adaptive_phase_decay != 0):
 *        - Maintains a shared-memory l0c_miss_streak counter reset to 0 on
 *          every L0C hit and incremented only on admitted L0C misses
 *          (admit >= 1), cleanly separating real phase-shift working-set
 *          transitions from 1-hit unique streaming.
 *        - Once l0c_miss_streak >= GNO_V101_CUDA_ADAPTIVE_MISS_STREAK_THRESH (4),
 *          all valid 16x2 L0C slots immediately halve utility_score =
 *          max(1, utility_score >> 1) and reset l0c_miss_streak = 0 before
 *          victim selection and insertion.
 *   3. All v9.8/v9.9/v10.0 Mechanisms Preserved:
 *        - Direct-Fused Prefix-Commit Bypass (enable_direct_prefix_bypass).
 *        - Periodic half-life L0C utility decay (utility_decay_interval).
 *        - Warp-weighted 1st-miss direct admission (m_count >= 2) + 64-entry ghost ring.
 *        - Utility-weighted 2-way L0C replacement (tie-break LRU).
 *        - Asymmetric fast-decay hierarchical EWMA (0..256 scale).
 *        - 4-warp broadcast single-pass CSR execution over Z/2^64Z.
 */

#include <stdint.h>

#ifdef __CUDACC__

#define GNO_V101_CUDA_DIM                         256u
#define GNO_V101_CUDA_N_WARPS                     4u
#define GNO_V101_CUDA_MAX_NNZ                     2048u
#define GNO_V101_CUDA_MAX_CHAIN                   8u
#define GNO_V101_CUDA_MAX_OPS                     512u
#define GNO_V101_CUDA_L0C_SETS                    16u
#define GNO_V101_CUDA_L0C_WAYS                    2u
#define GNO_V101_CUDA_GHOST_CAP                   64u
#define GNO_V101_CUDA_ADAPTIVE_MISS_STREAK_THRESH 4u

struct __align__(16) GnoV101CudaChainCSR {
    uint16_t dirty_count;
    uint16_t nnz;
    uint32_t utility_score;
    uint64_t sig_hash;
    uint64_t lru_tick;
    uint8_t  valid;
    uint8_t  clen;
    uint16_t _pad0;
    uint32_t _pad1;
    uint8_t  dirty_rows[GNO_V101_CUDA_DIM];
    uint32_t row_ptr[GNO_V101_CUDA_DIM + 1u];
    uint8_t  col_idx[GNO_V101_CUDA_MAX_NNZ];
    uint64_t vals[GNO_V101_CUDA_MAX_NNZ];
};

__device__ __forceinline__ void gno_v101_cuda_half_life_decay_all(
    GnoV101CudaChainCSR *l0c_slots,
    uint64_t *s_decay_events,
    uint64_t *s_adaptive_decays,
    uint32_t is_adaptive
) {
    const uint32_t total_slots = GNO_V101_CUDA_L0C_SETS * GNO_V101_CUDA_L0C_WAYS;
    for (uint32_t i = 0u; i < total_slots; ++i) {
        if (l0c_slots[i].valid) {
            uint32_t u = l0c_slots[i].utility_score;
            l0c_slots[i].utility_score = (u > 1u) ? (u >> 1) : 1u;
        }
    }
    (*s_decay_events)++;
    if (is_adaptive && s_adaptive_decays) {
        (*s_adaptive_decays)++;
    }
}

__device__ __forceinline__ void gno_v101_cuda_periodic_decay_sweep(
    GnoV101CudaChainCSR *l0c_slots,
    uint64_t *s_probe_count,
    uint32_t utility_decay_interval,
    uint64_t *s_decay_events
) {
    if (utility_decay_interval == 0u) return;
    (*s_probe_count)++;
    if (((*s_probe_count) % (uint64_t)utility_decay_interval) != 0ULL) return;
    gno_v101_cuda_half_life_decay_all(l0c_slots, s_decay_events, nullptr, 0u);
}

__device__ __forceinline__ void gno_v101_cuda_on_admitted_miss(
    GnoV101CudaChainCSR *l0c_slots,
    uint32_t *s_miss_streak,
    uint32_t enable_adaptive_phase_decay,
    uint64_t *s_decay_events,
    uint64_t *s_adaptive_decays
) {
    (*s_miss_streak)++;
    if (enable_adaptive_phase_decay &&
        (*s_miss_streak) >= GNO_V101_CUDA_ADAPTIVE_MISS_STREAK_THRESH) {
        gno_v101_cuda_half_life_decay_all(l0c_slots, s_decay_events, s_adaptive_decays, 1u);
        *s_miss_streak = 0u;
    }
}

__device__ __forceinline__ uint32_t gno_v101_cuda_probe_admission(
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
    for (uint32_t i = 0u; i < GNO_V101_CUDA_GHOST_CAP; ++i) {
        if (s_ghost_ring[i] == tag) {
            s_ghost_ring[i] = 0ULL;
            return 1u; /* 2nd-hit ghost promotion */
        }
    }
    uint32_t slot = (*s_ghost_head) & (GNO_V101_CUDA_GHOST_CAP - 1u);
    s_ghost_ring[slot] = tag;
    *s_ghost_head = (slot + 1u) & (GNO_V101_CUDA_GHOST_CAP - 1u);
    return 0u; /* Filtered on 1st miss -> eligible for ghost-gated direct exec bypass */
}

__device__ __forceinline__ uint32_t gno_v101_cuda_select_victim(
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

__device__ __forceinline__ void gno_v101_cuda_ewma_step(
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

__device__ __forceinline__ void gno_v101_cuda_apply_csr_warp(
    uint64_t * __restrict__ s_cur,
    uint64_t * __restrict__ s_tmp,
    const GnoV101CudaChainCSR * __restrict__ csr,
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
 * 4-Warp Broadcast CSR Pass with Ghost-Gated Direct Execution Bypass and
 * Direct-Fused Prefix-Commit Bypass (128 threads/CTA = 4 warps x 32 lanes).
 *
 * Each warp owns a 256-element Z/2^64Z state vector (8 rows per lane).
 *   - If ghost_direct_bypass_mask has warp_id's bit set (single-warp 1st-hit
 *     cold chain rejected by ghost ring), warp_id bypasses composed full_csr
 *     completely and executes chain_op_csrs[warp_id * MAX_CHAIN + 0..clen-1]
 *     directly in shared memory.
 *   - Otherwise warp_id executes speculative single-pass matvec with full_csr.
 *   - On abort with enable_prefix_commit && ff >= 1, warp_id uses Direct-Fused
 *     Prefix-Commit Bypass (or L0C prefix fallback) before replaying the suffix.
 */
__global__ void gno_v101_exec_ghost_gated_direct_kernel(
    uint64_t * __restrict__ state_global, /* [4][256] */
    const GnoV101CudaChainCSR * __restrict__ full_csr,
    const GnoV101CudaChainCSR * const * __restrict__ chain_op_csrs,  /* [4 * MAX_CHAIN], ghost-direct & prefix bypass */
    const GnoV101CudaChainCSR * const * __restrict__ prefix_csrs,    /* [4], legacy L0C prefix fallback */
    uint8_t active_warp_mask,
    uint8_t ghost_direct_bypass_mask,
    uint8_t warp_fault_mask,
    uint32_t enable_prefix_commit,
    uint32_t enable_direct_prefix_bypass,
    const uint8_t * __restrict__ warp_chain_len,  /* [4] */
    const uint8_t * __restrict__ warp_first_fault /* [4] */
) {
    __shared__ uint64_t s_undo[GNO_V101_CUDA_N_WARPS][GNO_V101_CUDA_DIM];
    __shared__ uint64_t s_work[GNO_V101_CUDA_N_WARPS][GNO_V101_CUDA_DIM];
    __shared__ uint64_t s_tmp[GNO_V101_CUDA_N_WARPS][GNO_V101_CUDA_DIM];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (warp_id >= GNO_V101_CUDA_N_WARPS) return;
    if (!(active_warp_mask & (1u << warp_id))) return;

    uint64_t *w_state = state_global + warp_id * GNO_V101_CUDA_DIM;

    /* 1. Snapshot warp state into shared undo buffer */
    for (uint32_t i = lane; i < GNO_V101_CUDA_DIM; i += 32u) {
        uint64_t v = w_state[i];
        s_undo[warp_id][i] = v;
        s_work[warp_id][i] = v;
    }
    __syncwarp();

    const uint32_t my_ghost_bypass = (ghost_direct_bypass_mask >> warp_id) & 1u;
    const uint32_t my_fault = (warp_fault_mask >> warp_id) & 1u;

    /* 2. Speculative execution: Ghost-Gated Direct Exec OR Composed Single-Pass CSR */
    if (my_ghost_bypass && chain_op_csrs && warp_chain_len) {
        const uint32_t clen = warp_chain_len[warp_id];
        const uint32_t base_idx = warp_id * GNO_V101_CUDA_MAX_CHAIN;
        for (uint32_t i = 0u; i < clen; ++i) {
            const GnoV101CudaChainCSR *op_csr = chain_op_csrs[base_idx + i];
            if (op_csr != nullptr) {
                gno_v101_cuda_apply_csr_warp(s_work[warp_id], s_tmp[warp_id], op_csr, lane);
            }
        }
        if (!my_fault) {
            for (uint32_t i = lane; i < GNO_V101_CUDA_DIM; i += 32u) {
                w_state[i] = s_work[warp_id][i];
            }
            return;
        }
    } else if (full_csr != nullptr) {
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

        if (!my_fault) {
            for (uint32_t di = lane; di < dcnt; di += 32u) {
                uint32_t r = full_csr->dirty_rows[di];
                w_state[r] = s_tmp[warp_id][r];
            }
            return;
        }
    }

    /* 3. Per-warp direct prefix-commit or full rollback on fault */
    const uint8_t ff = warp_first_fault ? warp_first_fault[warp_id] : 0u;
    if (enable_prefix_commit && ff >= 1u) {
        if (enable_direct_prefix_bypass && chain_op_csrs) {
            const uint32_t base_idx = warp_id * GNO_V101_CUDA_MAX_CHAIN;
            for (uint32_t i = 0u; i < ff; ++i) {
                const GnoV101CudaChainCSR *op_csr = chain_op_csrs[base_idx + i];
                if (op_csr != nullptr) {
                    gno_v101_cuda_apply_csr_warp(s_undo[warp_id], s_tmp[warp_id], op_csr, lane);
                }
            }
            for (uint32_t i = lane; i < GNO_V101_CUDA_DIM; i += 32u) {
                w_state[i] = s_undo[warp_id][i];
            }
            return;
        }

        if (prefix_csrs && prefix_csrs[warp_id] != nullptr) {
            gno_v101_cuda_apply_csr_warp(s_undo[warp_id], s_tmp[warp_id], prefix_csrs[warp_id], lane);
            for (uint32_t i = lane; i < GNO_V101_CUDA_DIM; i += 32u) {
                w_state[i] = s_undo[warp_id][i];
            }
            return;
        }
    }

    /* Full rollback: restore pre-chain snapshot */
    for (uint32_t i = lane; i < GNO_V101_CUDA_DIM; i += 32u) {
        w_state[i] = s_undo[warp_id][i];
    }
}

#endif /* __CUDACC__ */
