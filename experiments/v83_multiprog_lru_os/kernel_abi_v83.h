#ifndef KERNEL_ABI_V83_H
#define KERNEL_ABI_V83_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V83_ROWS 32
#define GNO_V83_LANES 128
#define GNO_V83_MAX_POW 5       /* 2^0 .. 2^4 (supports up to 31 ticks per segment, or 32 via 16+16) */
#define GNO_V83_CACHE_SLOTS 8   /* Zero-allocation static multi-program plan cache */

/* Execution modes */
#define GNO_V83_MODE_M0_REF_DENSE        0
#define GNO_V83_MODE_M1_V82_SINGLE_SLOT  1
#define GNO_V83_MODE_M2_DIRECT_MAPPED_8  2
#define GNO_V83_MODE_M3_LRU_8            3

/* Mutation testing fault-injection IDs */
#define GNO_V83_MUTANT_NONE                  0
#define GNO_V83_MUTANT_STALE_SLOT_ALIAS      1
#define GNO_V83_MUTANT_STALE_HANDLE_VERSION  2
#define GNO_V83_MUTANT_INPLACE_WAR_HAZARD    3
#define GNO_V83_MUTANT_SKIP_FAULT_ROLLBACK   4

typedef struct {
    uint64_t prog_id;
    uint64_t prog_version;
    uint64_t last_access_clock;
    uint32_t valid;
    uint32_t n_dirty_rows;
    uint32_t dirty_rows[GNO_V83_ROWS];
    uint64_t pow_mat[GNO_V83_MAX_POW][GNO_V83_ROWS][GNO_V83_ROWS];
    uint32_t pow_row_nnz[GNO_V83_MAX_POW][GNO_V83_ROWS];
    uint32_t pow_row_cols[GNO_V83_MAX_POW][GNO_V83_ROWS][GNO_V83_ROWS];
} CachedPlanV83;

typedef struct {
    uint64_t prog_id;
    uint64_t prog_version;
    uint32_t n_ticks;
    uint32_t fault_mask;   /* bit t set => transactional fault on tick t (0-indexed) */
    uint32_t mat_offset;   /* index into mat_bank (in units of 32*32 uint64_t matrices) */
    uint32_t _pad;
} DispatchStepV83;

typedef struct {
    uint64_t total_ns;
    uint64_t plan_ns;
    uint64_t exec_ns;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t cache_evictions;
    uint64_t version_invalidations;
    uint64_t total_rows_written;
    uint64_t total_faults;
    uint64_t total_rollbacks;
    uint64_t final_state_hash;
} V83RunStats;

typedef struct {
    uint64_t access_clock;
    CachedPlanV83 slots[GNO_V83_CACHE_SLOTS];
} GnoV83Engine;

void gno_v83_engine_init(GnoV83Engine *eng);
void gno_v83_engine_reset_cache(GnoV83Engine *eng);

/* Run a complete multi-program dispatch trace in-place on `state[32][128]`.
 * `mat_bank` holds `n_mats` transition matrices of shape [32][32] (row-major).
 * Returns 0 on success, non-zero on invalid arguments.
 */
int gno_v83_run_trace(
    GnoV83Engine *eng,
    uint64_t *state,
    const uint64_t *mat_bank,
    uint32_t n_mats,
    const DispatchStepV83 *steps,
    uint32_t n_steps,
    uint32_t mode,
    uint32_t mutant_id,
    V83RunStats *out_stats
);

uint64_t gno_v83_hash_state(const uint64_t *state);

#ifdef __cplusplus
}
#endif

#endif /* KERNEL_ABI_V83_H */
