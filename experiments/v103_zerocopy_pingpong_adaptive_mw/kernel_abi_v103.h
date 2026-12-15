#ifndef GNO_KERNEL_ABI_V103_H
#define GNO_KERNEL_ABI_V103_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* GNO-OS-V103-ZEROCOPY-PINGPONG-ADAPTIVE-MW Locked ABI */
#define GNO_V103_DIM                         64u
#define GNO_V103_N_WARPS                     4u
#define GNO_V103_MAX_MATS                    64u
#define GNO_V103_MAX_NNZ                     2048u
#define GNO_V103_MAX_CHAIN                   8u
#define GNO_V103_MAX_POWS                    4u
#define GNO_V103_L0C_SETS                    16u
#define GNO_V103_L0C_WAYS                    2u
#define GNO_V103_L0C_CAP                     32u
#define GNO_V103_GHOST_CAP                   64u
#define GNO_V103_RING_CAP                    256u
#define GNO_V103_ADAPTIVE_MISS_STREAK_THRESH 4u
#define GNO_V103_SET_MISS_STREAK_THRESH      2u
#define GNO_V103_WARMUP_HITS_GATE            2u
#define GNO_V103_MW_STREAM_THRESH            2u

/* Op flags */
#define GNO_V103_OP_INJECT_FAULT (1u << 0)
#define GNO_V103_OP_IS_FENCE     (1u << 1)
#define GNO_V103_OP_VERSION_BUMP (1u << 2)

typedef struct {
    uint32_t max_chain_len;
    uint32_t warp_throttle_thresh;
    uint32_t warp_ewma_shift;
    uint32_t global_esc_thresh;
    uint32_t global_ewma_shift;
    uint32_t enable_crosswarp_fusion;
    uint32_t enable_weighted_admission;
    uint32_t enable_utility_eviction;
    uint32_t enable_fast_decay;
    uint32_t enable_ghost_filter;
    uint32_t enable_prefix_commit;
    uint32_t enable_direct_prefix_bypass;
    uint32_t enable_ghost_direct_exec;
    uint32_t enable_adaptive_phase_decay;
    uint32_t enable_dyadic_direct_apply;
    uint32_t enable_set_scoped_decay;
    uint32_t enable_live_csr_copy_pingpong;
    uint32_t enable_adaptive_mw_direct;
    uint32_t enable_simd_12warp_spmv;
    uint32_t utility_decay_interval;
} gno_v103_policy_t;

typedef struct {
    uint32_t warp_id;
    uint32_t mat_id;
    uint32_t steps;
    uint32_t flags;
    uint64_t expected_version;
} gno_v103_op_t;

typedef struct {
    uint64_t total_ns;
    uint64_t state_hash;
    uint64_t total_ops_committed;
    uint64_t chains_executed;
    uint64_t chains_aborted;
    uint64_t rollback_replays;
    uint64_t l0c_hits;
    uint64_t l0c_misses;
    uint64_t l0c_inserts;
    uint64_t l0c_ghost_filtered;
    uint64_t l0c_weighted_admits;
    uint64_t l0c_utility_evictions;
    uint64_t l0c_utility_decays;
    uint64_t l0c_adaptive_decays;
    uint64_t l0c_set_scoped_decays;
    uint64_t crosswarp_fusions;
    uint64_t avx512_4warp_passes;
    uint64_t warp_throttles;
    uint64_t hier_escalations;
    uint64_t fast_decay_triggers;
    uint64_t prefix_commits;
    uint64_t prefix_ops_saved;
    uint64_t prefix_l0c_bypasses;
    uint64_t ghost_direct_exec_bypasses;
    uint64_t ghost_direct_ops_bypassed;
    uint64_t dyadic_direct_applies;
    uint64_t dyadic_spmv_passes;
    uint64_t ring_events;
    uint64_t live_csr_copies;
    uint64_t live_csr_bytes_saved;
    uint64_t mw_direct_bypasses;
    uint64_t mw_direct_ops_bypassed;
    uint64_t simd_12warp_passes;
    uint64_t zero_copy_pow_hits;
    uint32_t final_warp_ewma[GNO_V103_N_WARPS];
    uint32_t final_global_ewma;
    uint32_t has_avx512;
    uint32_t cache_bytes;
    uint32_t _pad;
} gno_v103_stats_t;

void     gno_v103_init_state(uint64_t *state, uint32_t seed);
int      gno_v103_register_matrix(uint32_t mat_id, uint32_t nnz, const uint32_t *row_ptr, const uint32_t *col_idx, const uint64_t *vals, uint64_t version);
void     gno_v103_reset_caches(void);
uint64_t gno_v103_hash_state(const uint64_t *state);
uint32_t gno_v103_get_cache_bytes(void);
uint32_t gno_v103_has_avx512(void);
int      gno_v103_execute_batch(uint64_t *state, const gno_v103_op_t *ops, uint32_t n_ops, const gno_v103_policy_t *policy, gno_v103_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V103_H */
