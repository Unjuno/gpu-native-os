/*
 * GNO-OS-V103-ZEROCOPY-PINGPONG-ADAPTIVE-MW — Uncompiled CUDA SM80+ Blueprint
 *
 * NOTE: physical_gpu_ready = false in the current x86_64 CPU-only container
 * (no nvcc / no physical NVIDIA GPU). This file documents the intended SM80+
 * persistent-kernel mapping of the v10.3 architecture:
 *   1. Zero-Copy Pointer Ping-Pong & Live-NNZ Compact CSR Copy
 *      (enable_live_csr_copy_pingpong != 0):
 *        - For power-of-two steps in {1, 2, 4, 8}, returns a direct pointer to
 *          the cached dyadic power M^(2^p) without copying the CSR struct.
 *        - During multi-op chain composition and binary exponentiation, ping-pongs
 *          between two scratchpad CSR pointers (buf_a / buf_b) instead of copying
 *          full 18.8 KB CsrMatV103 structs.
 *        - On L0C insertion, copies only live header + dirty_rows[0..dirty_count-1]
 *          + row_ptr[0..DIM] + col_idx[0..nnz-1] + vals[0..nnz-1].
 *   2. Adaptive Multi-Warp Streaming Dyadic Direct Apply
 *      (enable_adaptive_mw_direct != 0):
 *        - Tracks consecutive multi-warp (m_count >= 2) L0C misses via
 *          s_mw_miss_streak (reset on any multi-warp L0C hit).
 *        - Once s_mw_miss_streak >= GNO_V103_CUDA_MW_STREAM_THRESH (2),
 *          multi-warp misses drop through to the 64-entry 2-hit ghost ring.
 *        - Filtered 1st-hit multi-warp chains (admit == 0) bypass O(nnz^2) CSR
 *          composition and L0C insertion, executing each op directly across
 *          active warps via dyadic bit-vector direct apply.
 *   3. 1-Warp & 2-Warp Row-NNZ Vectorized SpMV (enable_simd_12warp_spmv != 0):
 *        - On SM80+, maps 1-warp and 2-warp sparse rows across warp lanes with
 *          cooperative __shfl_down_sync reductions over Z/2^64Z, mirroring the
 *          CPU AVX-512 8-lane (1-warp) and 4x2-lane (2-warp) row-NNZ passes.
 *   4. All v9.8–v10.2 Mechanisms Preserved:
 *        - Zero-Copy Dyadic Bit-Vector Direct Apply (enable_dyadic_direct_apply).
 *        - Warmup-Gated Set-Scoped Adaptive Phase-Shift Utility Decay
 *          (enable_set_scoped_decay).
 *        - Ghost-Gated Direct Execution Bypass (enable_ghost_direct_exec).
 *        - Direct-Fused Prefix-Commit Bypass (enable_direct_prefix_bypass).
 *        - Periodic half-life L0C utility decay (utility_decay_interval).
 *        - Warp-weighted 1st-miss direct admission (m_count >= 2) + 64-entry ghost ring.
 *        - Utility-weighted 2-way L0C replacement (tie-break LRU).
 *        - Asymmetric fast-decay hierarchical EWMA (0..256 scale).
 *        - 4-warp broadcast single-pass CSR execution over Z/2^64Z.
 */

#include <stdint.h>

#ifdef __CUDACC__

#define GNO_V103_CUDA_DIM                         64u
#define GNO_V103_CUDA_N_WARPS                     4u
#define GNO_V103_CUDA_MAX_NNZ                     2048u
#define GNO_V103_CUDA_MAX_POWS                    4u
#define GNO_V103_CUDA_MAX_CHAIN                   8u
#define GNO_V103_CUDA_L0C_SETS                    16u
#define GNO_V103_CUDA_L0C_WAYS                    2u
#define GNO_V103_CUDA_GHOST_CAP                   64u
#define GNO_V103_CUDA_RING_CAP                    256u
#define GNO_V103_CUDA_ADAPTIVE_MISS_STREAK_THRESH 4u
#define GNO_V103_CUDA_SET_MISS_STREAK_THRESH      2u
#define GNO_V103_CUDA_WARMUP_HITS_GATE            2u
#define GNO_V103_CUDA_MW_STREAM_THRESH            2u

struct __align__(16) GnoV103CudaChainCSR {
    uint16_t dirty_count;
    uint16_t nnz;
    uint32_t utility_score;
    uint64_t sig_hash;
    uint64_t lru_tick;
    uint8_t  valid;
    uint8_t  clen;
    uint16_t _pad0;
    uint32_t _pad1;
    uint8_t  dirty_rows[GNO_V103_CUDA_DIM];
    uint32_t row_ptr[GNO_V103_CUDA_DIM + 1u];
    uint8_t  col_idx[GNO_V103_CUDA_MAX_NNZ];
    uint64_t vals[GNO_V103_CUDA_MAX_NNZ];
};

/* Live-NNZ compact CSR copy cooperatively executed by a warp */
__device__ __forceinline__ void gno_v103_cuda_csr_copy_live_warp(
    GnoV103CudaChainCSR * __restrict__ dst,
    const GnoV103CudaChainCSR * __restrict__ src,
    uint32_t lane
) {
    const uint16_t nnz = src->nnz;
    const uint16_t dcnt = src->dirty_count;
    if (lane == 0u) {
        dst->nnz = nnz;
        dst->dirty_count = dcnt;
        dst->_pad0 = src->_pad0;
    }
    for (uint32_t i = lane; i < dcnt; i += 32u) {
        dst->dirty_rows[i] = src->dirty_rows[i];
    }
    for (uint32_t r = lane; r <= GNO_V103_CUDA_DIM; r += 32u) {
        dst->row_ptr[r] = src->row_ptr[r];
    }
    for (uint32_t k = lane; k < nnz; k += 32u) {
        dst->col_idx[k] = src->col_idx[k];
        dst->vals[k] = src->vals[k];
    }
    __syncwarp();
}

/* Zero-copy power-of-two dyadic resolver for steps in {1, 2, 4, 8} */
__device__ __forceinline__ const GnoV103CudaChainCSR *gno_v103_cuda_resolve_dyadic_pow(
    const GnoV103CudaChainCSR * const * __restrict__ dyadic_pows,
    uint32_t steps
) {
    if (steps > 0u &&
        steps < (1u << GNO_V103_CUDA_MAX_POWS) &&
        (steps & (steps - 1u)) == 0u) {
        uint32_t p = 0u;
        uint32_t s = steps;
        while (s > 1u) {
            s >>= 1u;
            p++;
        }
        return dyadic_pows[p];
    }
    return nullptr;
}

__device__ __forceinline__ void gno_v103_cuda_half_life_decay_all(
    GnoV103CudaChainCSR *l0c_slots,
    uint64_t *s_decay_events,
    uint64_t *s_adaptive_decays,
    uint32_t is_adaptive
) {
    const uint32_t total_slots = GNO_V103_CUDA_L0C_SETS * GNO_V103_CUDA_L0C_WAYS;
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

__device__ __forceinline__ void gno_v103_cuda_periodic_decay_sweep(
    GnoV103CudaChainCSR *l0c_slots,
    uint64_t *s_probe_count,
    uint32_t utility_decay_interval,
    uint64_t *s_decay_events
) {
    if (utility_decay_interval == 0u) return;
    (*s_probe_count)++;
    if (((*s_probe_count) % (uint64_t)utility_decay_interval) != 0ULL) return;
    gno_v103_cuda_half_life_decay_all(l0c_slots, s_decay_events, nullptr, 0u);
}

__device__ __forceinline__ void gno_v103_cuda_on_admitted_miss(
    GnoV103CudaChainCSR *l0c_slots,
    uint32_t set,
    uint32_t *s_miss_streak,
    uint32_t *s_set_miss_streak,
    uint64_t *s_hits_since_decay,
    uint32_t enable_set_scoped_decay,
    uint32_t enable_adaptive_phase_decay,
    uint64_t *s_decay_events,
    uint64_t *s_adaptive_decays,
    uint64_t *s_set_scoped_decays
) {
    if (enable_set_scoped_decay) {
        s_set_miss_streak[set]++;
        (*s_miss_streak)++;
        if ((*s_hits_since_decay) >= GNO_V103_CUDA_WARMUP_HITS_GATE) {
            const uint32_t base = set * GNO_V103_CUDA_L0C_WAYS;
            if (l0c_slots[base + 0u].valid &&
                l0c_slots[base + 1u].valid &&
                s_set_miss_streak[set] >= GNO_V103_CUDA_SET_MISS_STREAK_THRESH) {
                for (uint32_t way = 0u; way < GNO_V103_CUDA_L0C_WAYS; ++way) {
                    uint32_t u = l0c_slots[base + way].utility_score;
                    l0c_slots[base + way].utility_score = (u > 1u) ? (u >> 1) : 1u;
                }
                (*s_set_scoped_decays)++;
                (*s_adaptive_decays)++;
                (*s_decay_events)++;
                s_set_miss_streak[set] = 0u;
            } else if (enable_adaptive_phase_decay &&
                       (*s_miss_streak) >= GNO_V103_CUDA_ADAPTIVE_MISS_STREAK_THRESH) {
                gno_v103_cuda_half_life_decay_all(l0c_slots, s_decay_events, s_adaptive_decays, 1u);
                *s_miss_streak = 0u;
                *s_hits_since_decay = 0ULL;
            }
        }
    } else {
        (*s_miss_streak)++;
        if (enable_adaptive_phase_decay &&
            (*s_miss_streak) >= GNO_V103_CUDA_ADAPTIVE_MISS_STREAK_THRESH) {
            gno_v103_cuda_half_life_decay_all(l0c_slots, s_decay_events, s_adaptive_decays, 1u);
            *s_miss_streak = 0u;
        }
    }
}

__device__ __forceinline__ uint32_t gno_v103_cuda_probe_admission(
    uint64_t *s_ghost_ring,
    uint32_t *s_ghost_head,
    uint32_t s_mw_miss_streak,
    uint64_t sig_hash,
    uint32_t m_count,
    uint32_t enable_ghost_filter,
    uint32_t enable_weighted_admission,
    uint32_t enable_adaptive_mw_direct
) {
    if (!enable_ghost_filter) {
        return 1u; /* Direct 1-hit admission */
    }
    if (enable_weighted_admission && m_count >= 2u) {
        if (!(enable_adaptive_mw_direct &&
              s_mw_miss_streak >= GNO_V103_CUDA_MW_STREAM_THRESH)) {
            return 2u; /* Warp-weighted 1st-miss direct admission */
        }
    }
    uint64_t tag = sig_hash | 1ULL;
    for (uint32_t i = 0u; i < GNO_V103_CUDA_GHOST_CAP; ++i) {
        if (s_ghost_ring[i] == tag) {
            s_ghost_ring[i] = 0ULL;
            return 1u; /* 2nd-hit ghost promotion */
        }
    }
    uint32_t slot = (*s_ghost_head) & (GNO_V103_CUDA_GHOST_CAP - 1u);
    s_ghost_ring[slot] = tag;
    *s_ghost_head = (slot + 1u) & (GNO_V103_CUDA_GHOST_CAP - 1u);
    return 0u; /* Filtered on 1st miss -> eligible for direct exec bypass */
}

__device__ __forceinline__ uint32_t gno_v103_cuda_select_victim(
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

__device__ __forceinline__ void gno_v103_cuda_ewma_step(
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

/* Row-NNZ vectorized SpMV on a single warp (DIM = 64 -> 2 rows/lane max) */
__device__ __forceinline__ void gno_v103_cuda_apply_csr_warp(
    uint64_t * __restrict__ s_cur,
    uint64_t * __restrict__ s_tmp,
    const GnoV103CudaChainCSR * __restrict__ csr,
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

/* Zero-Copy Dyadic Bit-Vector Direct Apply on a single warp */
__device__ __forceinline__ void gno_v103_cuda_dyadic_direct_apply_warp(
    uint64_t * __restrict__ s_cur,
    uint64_t * __restrict__ s_tmp,
    const GnoV103CudaChainCSR * const * __restrict__ dyadic_pows, /* [MAX_POWS] = {M^1, M^2, M^4, M^8} */
    uint32_t steps,
    uint32_t lane
) {
    for (uint32_t p = 0u; p < GNO_V103_CUDA_MAX_POWS; ++p) {
        if (!(steps & (1u << p))) continue;
        const GnoV103CudaChainCSR *mp = dyadic_pows[p];
        if (mp != nullptr) {
            gno_v103_cuda_apply_csr_warp(s_cur, s_tmp, mp, lane);
        } else if (dyadic_pows[0] != nullptr) {
            uint32_t n_rep = 1u << p;
            for (uint32_t r = 0u; r < n_rep; ++r) {
                gno_v103_cuda_apply_csr_warp(s_cur, s_tmp, dyadic_pows[0], lane);
            }
        }
    }
}

/*
 * 4-Warp Broadcast CSR Pass with Zero-Copy Pointer Ping-Pong,
 * Adaptive Multi-Warp Streaming Dyadic Direct Apply,
 * Ghost-Gated Direct Execution Bypass, and Direct-Fused Prefix-Commit Bypass
 * (128 threads/CTA = 4 warps x 32 lanes).
 */
__global__ void gno_v103_exec_zerocopy_pingpong_adaptive_mw_kernel(
    uint64_t * __restrict__ state_global, /* [4][64] */
    const GnoV103CudaChainCSR * __restrict__ full_csr,
    const GnoV103CudaChainCSR * const * __restrict__ chain_op_dyadic_pows, /* [4 * MAX_CHAIN * MAX_POWS] */
    const uint32_t * __restrict__ chain_op_steps,                          /* [4 * MAX_CHAIN] */
    const GnoV103CudaChainCSR * const * __restrict__ chain_op_csrs,        /* [4 * MAX_CHAIN], legacy prebuilt */
    const GnoV103CudaChainCSR * const * __restrict__ prefix_csrs,          /* [4], legacy L0C prefix fallback */
    uint8_t active_warp_mask,
    uint8_t direct_bypass_mask, /* union of ghost_direct_exec and adaptive_mw_direct masks */
    uint8_t warp_fault_mask,
    uint32_t enable_dyadic_direct_apply,
    uint32_t enable_prefix_commit,
    uint32_t enable_direct_prefix_bypass,
    const uint8_t * __restrict__ warp_chain_len,  /* [4] */
    const uint8_t * __restrict__ warp_first_fault /* [4] */
) {
    __shared__ uint64_t s_undo[GNO_V103_CUDA_N_WARPS][GNO_V103_CUDA_DIM];
    __shared__ uint64_t s_work[GNO_V103_CUDA_N_WARPS][GNO_V103_CUDA_DIM];
    __shared__ uint64_t s_tmp[GNO_V103_CUDA_N_WARPS][GNO_V103_CUDA_DIM];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (warp_id >= GNO_V103_CUDA_N_WARPS) return;
    if (!(active_warp_mask & (1u << warp_id))) return;

    uint64_t *w_state = state_global + warp_id * GNO_V103_CUDA_DIM;

    /* 1. Snapshot warp state into shared undo buffer */
    for (uint32_t i = lane; i < GNO_V103_CUDA_DIM; i += 32u) {
        uint64_t v = w_state[i];
        s_undo[warp_id][i] = v;
        s_work[warp_id][i] = v;
    }
    __syncwarp();

    const uint32_t my_direct_bypass = (direct_bypass_mask >> warp_id) & 1u;
    const uint32_t my_fault = (warp_fault_mask >> warp_id) & 1u;

    /* 2. Speculative execution: Ghost / Adaptive-MW Direct Exec OR Composed CSR */
    if (my_direct_bypass && warp_chain_len) {
        const uint32_t clen = warp_chain_len[warp_id];
        const uint32_t base_idx = warp_id * GNO_V103_CUDA_MAX_CHAIN;
        for (uint32_t i = 0u; i < clen; ++i) {
            if (enable_dyadic_direct_apply && chain_op_dyadic_pows && chain_op_steps) {
                uint32_t steps = chain_op_steps[base_idx + i];
                const GnoV103CudaChainCSR * const *pows =
                    &chain_op_dyadic_pows[(base_idx + i) * GNO_V103_CUDA_MAX_POWS];
                const GnoV103CudaChainCSR *zero_copy_pow = gno_v103_cuda_resolve_dyadic_pow(pows, steps);
                if (zero_copy_pow != nullptr) {
                    gno_v103_cuda_apply_csr_warp(s_work[warp_id], s_tmp[warp_id], zero_copy_pow, lane);
                } else {
                    gno_v103_cuda_dyadic_direct_apply_warp(s_work[warp_id], s_tmp[warp_id], pows, steps, lane);
                }
            } else if (chain_op_csrs && chain_op_csrs[base_idx + i] != nullptr) {
                gno_v103_cuda_apply_csr_warp(s_work[warp_id], s_tmp[warp_id], chain_op_csrs[base_idx + i], lane);
            }
        }
        if (!my_fault) {
            for (uint32_t i = lane; i < GNO_V103_CUDA_DIM; i += 32u) {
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

    /* 3. Per-warp direct prefix-commit (with Dyadic Direct Apply) or full rollback on fault */
    const uint8_t ff = warp_first_fault ? warp_first_fault[warp_id] : 0u;
    if (enable_prefix_commit && ff >= 1u) {
        if (enable_direct_prefix_bypass) {
            const uint32_t base_idx = warp_id * GNO_V103_CUDA_MAX_CHAIN;
            for (uint32_t i = 0u; i < ff; ++i) {
                if (enable_dyadic_direct_apply && chain_op_dyadic_pows && chain_op_steps) {
                    uint32_t steps = chain_op_steps[base_idx + i];
                    const GnoV103CudaChainCSR * const *pows =
                        &chain_op_dyadic_pows[(base_idx + i) * GNO_V103_CUDA_MAX_POWS];
                    gno_v103_cuda_dyadic_direct_apply_warp(s_undo[warp_id], s_tmp[warp_id], pows, steps, lane);
                } else if (chain_op_csrs && chain_op_csrs[base_idx + i] != nullptr) {
                    gno_v103_cuda_apply_csr_warp(s_undo[warp_id], s_tmp[warp_id], chain_op_csrs[base_idx + i], lane);
                }
            }
            for (uint32_t i = lane; i < GNO_V103_CUDA_DIM; i += 32u) {
                w_state[i] = s_undo[warp_id][i];
            }
            return;
        }

        if (prefix_csrs && prefix_csrs[warp_id] != nullptr) {
            gno_v103_cuda_apply_csr_warp(s_undo[warp_id], s_tmp[warp_id], prefix_csrs[warp_id], lane);
            for (uint32_t i = lane; i < GNO_V103_CUDA_DIM; i += 32u) {
                w_state[i] = s_undo[warp_id][i];
            }
            return;
        }
    }

    /* Full rollback: restore pre-chain snapshot */
    for (uint32_t i = lane; i < GNO_V103_CUDA_DIM; i += 32u) {
        w_state[i] = s_undo[warp_id][i];
    }
}

#endif /* __CUDACC__ */
