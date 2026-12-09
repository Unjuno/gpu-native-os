#ifndef KERNEL_ABI_V85_H
#define KERNEL_ABI_V85_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V85_ROWS 32
#define GNO_V85_LANES 128
#define GNO_V85_MAX_POW 5
#define GNO_V85_L1_SLOTS 8
#define GNO_V85_FLAT_L1_SLOTS 32
#define GNO_V85_L2_SLOTS 32
#define GNO_V85_L2_MAX_NNZ_PER_POW 64

#define GNO_V85_MODE_M0_REF_DENSE          0
#define GNO_V85_MODE_M1_V84_L1_ONLY_8      1
#define GNO_V85_MODE_M2_FLAT_L1_32         2
#define GNO_V85_MODE_M3_L1_8_L2_32_DIRECT  3
#define GNO_V85_MODE_M4_L1_8_L2_32_PROMOTE 4

#define GNO_V85_MUTANT_NONE                 0
#define GNO_V85_MUTANT_L2_STALE_VERSION     1
#define GNO_V85_MUTANT_L2_TRUNCATE_NNZ      2
#define GNO_V85_MUTANT_INPLACE_WAR_HAZARD   3
#define GNO_V85_MUTANT_SKIP_FAULT_ROLLBACK  4

typedef struct {
    uint32_t scan_miss_thresh;
    uint32_t l2_promote_thresh;
    uint32_t l2_use_mru_on_scan;
    uint32_t _pad;
} HierarchyPolicyV85;

typedef struct {
    uint64_t prog_id;
    uint64_t prog_version;
    uint64_t last_access_clock;
    uint32_t valid;
    uint32_t n_dirty_rows;
    uint32_t dirty_rows[GNO_V85_ROWS];
    uint64_t pow_mat[GNO_V85_MAX_POW][GNO_V85_ROWS][GNO_V85_ROWS];
    uint32_t pow_row_nnz[GNO_V85_MAX_POW][GNO_V85_ROWS];
    uint32_t pow_row_cols[GNO_V85_MAX_POW][GNO_V85_ROWS][GNO_V85_ROWS];
} L1PlanV85;

typedef struct {
    uint64_t prog_id;
    uint64_t prog_version;
    uint64_t last_access_clock;
    uint32_t valid;
    uint32_t hit_count;
    uint32_t n_dirty_rows;
    uint32_t dirty_rows[GNO_V85_ROWS];
    uint16_t pow_nnz[GNO_V85_MAX_POW];
    uint8_t  pow_rows[GNO_V85_MAX_POW][GNO_V85_L2_MAX_NNZ_PER_POW];
    uint8_t  pow_cols[GNO_V85_MAX_POW][GNO_V85_L2_MAX_NNZ_PER_POW];
    uint64_t pow_vals[GNO_V85_MAX_POW][GNO_V85_L2_MAX_NNZ_PER_POW];
} L2CompactPlanV85;

typedef struct {
    uint64_t prog_id;
    uint64_t prog_version;
    uint32_t n_ticks;
    uint32_t fault_mask;
    uint32_t mat_offset;
    uint32_t _pad;
} DispatchStepV85;

typedef struct {
    uint64_t total_ns;
    uint64_t plan_ns;
    uint64_t exec_ns;
    uint64_t l1_hits;
    uint64_t l2_hits;
    uint64_t full_misses;
    uint64_t l2_promotions;
    uint64_t l2_dense_bypasses;
    uint64_t version_invalidations;
    uint64_t total_rows_written;
    uint64_t total_faults;
    uint64_t total_rollbacks;
    uint64_t cache_footprint_bytes;
    uint64_t final_state_hash;
} V85RunStats;

typedef struct {
    uint64_t access_clock;
    uint32_t l1_consec_misses;
    uint32_t l2_consec_misses;
    L1PlanV85 l1_slots[GNO_V85_FLAT_L1_SLOTS];
    L2CompactPlanV85 l2_slots[GNO_V85_L2_SLOTS];
} GnoV85Engine;

GnoV85Engine *gno_v85_engine_create(void);
void gno_v85_engine_destroy(GnoV85Engine *eng);
void gno_v85_engine_init(GnoV85Engine *eng);
void gno_v85_engine_reset_cache(GnoV85Engine *eng);
uint64_t gno_v85_mode_cache_bytes(uint32_t mode);

int gno_v85_run_trace(
    GnoV85Engine *eng,
    uint64_t *state,
    const uint64_t *mat_bank,
    uint32_t n_mats,
    const DispatchStepV85 *steps,
    uint32_t n_steps,
    uint32_t mode,
    const HierarchyPolicyV85 *policy,
    uint32_t mutant_id,
    V85RunStats *out_stats
);

uint64_t gno_v85_hash_state(const uint64_t *state);

#ifdef __cplusplus
}
#endif

#endif /* KERNEL_ABI_V85_H */
