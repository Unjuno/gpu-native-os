#ifndef KERNEL_ABI_V84_H
#define KERNEL_ABI_V84_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V84_ROWS 32
#define GNO_V84_LANES 128
#define GNO_V84_MAX_POW 5
#define GNO_V84_CACHE_SLOTS 8

/* Execution modes */
#define GNO_V84_MODE_M0_REF_DENSE         0
#define GNO_V84_MODE_M1_V83_LRU_8         1
#define GNO_V84_MODE_M2_V84_MRU_8         2
#define GNO_V84_MODE_M3_V84_SLRU_8        3
#define GNO_V84_MODE_M4_V84_ADAPTIVE      4

/* Mutation testing fault-injection IDs */
#define GNO_V84_MUTANT_NONE                  0
#define GNO_V84_MUTANT_STALE_SLOT_ALIAS      1
#define GNO_V84_MUTANT_STALE_HANDLE_VERSION  2
#define GNO_V84_MUTANT_INPLACE_WAR_HAZARD    3
#define GNO_V84_MUTANT_SKIP_FAULT_ROLLBACK   4

typedef struct {
    uint32_t k_protected;       /* Max protected slots in SLRU/Adaptive (0..6) */
    uint32_t promote_hits;      /* Hits required to promote probation -> protected (1..3) */
    uint32_t scan_miss_thresh;  /* Consecutive misses to trigger MRU scan-resistance (2..64) */
    uint32_t mru_in_protected;  /* 0: evict LRU if forced into protected; 1: evict MRU on scan */
} CachePolicyV84;

typedef struct {
    uint64_t prog_id;
    uint64_t prog_version;
    uint64_t last_access_clock;
    uint32_t valid;
    uint32_t hit_count;
    uint32_t is_protected;
    uint32_t n_dirty_rows;
    uint32_t dirty_rows[GNO_V84_ROWS];
    uint64_t pow_mat[GNO_V84_MAX_POW][GNO_V84_ROWS][GNO_V84_ROWS];
    uint32_t pow_row_nnz[GNO_V84_MAX_POW][GNO_V84_ROWS];
    uint32_t pow_row_cols[GNO_V84_MAX_POW][GNO_V84_ROWS][GNO_V84_ROWS];
} CachedPlanV84;

typedef struct {
    uint64_t prog_id;
    uint64_t prog_version;
    uint32_t n_ticks;
    uint32_t fault_mask;
    uint32_t mat_offset;
    uint32_t _pad;
} DispatchStepV84;

typedef struct {
    uint64_t total_ns;
    uint64_t plan_ns;
    uint64_t exec_ns;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t cache_evictions;
    uint64_t version_invalidations;
    uint64_t scan_mru_evictions;
    uint64_t total_rows_written;
    uint64_t total_faults;
    uint64_t total_rollbacks;
    uint64_t final_state_hash;
} V84RunStats;

typedef struct {
    uint64_t access_clock;
    uint32_t consec_misses;
    uint32_t _pad;
    CachedPlanV84 slots[GNO_V84_CACHE_SLOTS];
} GnoV84Engine;

void gno_v84_engine_init(GnoV84Engine *eng);
void gno_v84_engine_reset_cache(GnoV84Engine *eng);

int gno_v84_run_trace(
    GnoV84Engine *eng,
    uint64_t *state,
    const uint64_t *mat_bank,
    uint32_t n_mats,
    const DispatchStepV84 *steps,
    uint32_t n_steps,
    uint32_t mode,
    const CachePolicyV84 *policy,
    uint32_t mutant_id,
    V84RunStats *out_stats
);

uint64_t gno_v84_hash_state(const uint64_t *state);

#ifdef __cplusplus
}
#endif

#endif /* KERNEL_ABI_V84_H */
