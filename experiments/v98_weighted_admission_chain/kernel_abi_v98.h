#ifndef GNO_KERNEL_ABI_V98_H
#define GNO_KERNEL_ABI_V98_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* GNO-OS-V98-WEIGHTED-ADMISSION-SPECULATIVE-CHAIN Locked ABI */
#define GNO_V98_DIM        256
#define GNO_V98_N_WARPS    4
#define GNO_V98_MAX_NNZ    2048
#define GNO_V98_MAX_POWS   4
#define GNO_V98_MAX_CHAIN  8
#define GNO_V98_MAX_OPS    128
#define GNO_V98_L0C_SETS   16
#define GNO_V98_L0C_WAYS   2
#define GNO_V98_L0C_CAP    32
#define GNO_V98_GHOST_CAP  64
#define GNO_V98_MAX_MATS   64
#define GNO_V98_RING_CAP   4096

/* Op flags */
#define GNO_V98_OP_IS_FENCE     (1u << 0)
#define GNO_V98_OP_INJECT_FAULT (1u << 1)
#define GNO_V98_OP_VERSION_BUMP (1u << 2)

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
} gno_v98_policy_t;

typedef struct {
    uint32_t warp_id;
    uint32_t mat_id;
    uint32_t steps;
    uint32_t flags;
    uint64_t expected_version;
} gno_v98_op_t;

typedef struct {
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
    uint64_t crosswarp_fusions;
    uint64_t avx512_4warp_passes;
    uint64_t warp_throttles;
    uint64_t hier_escalations;
    uint64_t fast_decay_triggers;
    uint64_t ring_events;
    uint64_t state_hash;
    uint64_t total_ns;
    uint32_t final_warp_ewma[GNO_V98_N_WARPS];
    uint32_t final_global_ewma;
    uint32_t has_avx512;
    uint32_t cache_bytes;
} gno_v98_stats_t;

void     gno_v98_init_state(uint64_t *state, uint32_t seed);
int      gno_v98_register_matrix(uint32_t mat_id, uint32_t nnz, const uint32_t *row_ptr, const uint32_t *col_idx, const uint64_t *vals, uint64_t version);
void     gno_v98_reset_caches(void);
int      gno_v98_execute_batch(uint64_t *state, const gno_v98_op_t *ops, uint32_t n_ops, const gno_v98_policy_t *policy, gno_v98_stats_t *out_stats);
uint64_t gno_v98_hash_state(const uint64_t *state);
uint32_t gno_v98_get_cache_bytes(void);
uint32_t gno_v98_has_avx512(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V98_H */
