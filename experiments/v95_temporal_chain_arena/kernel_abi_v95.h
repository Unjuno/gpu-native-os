#ifndef GNO_KERNEL_ABI_V95_H
#define GNO_KERNEL_ABI_V95_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V95_NROWS             32
#define GNO_V95_LANES             128
#define GNO_V95_NUM_WARPS         4
#define GNO_V95_WARP_LANES        32
#define GNO_V95_MAX_POWS          4
#define GNO_V95_L0_CAP            64
#define GNO_V95_L0_MAX_NNZ        256
#define GNO_V95_L1_CAP            8
#define GNO_V95_L2_CAP            32
#define GNO_V95_L2_MAX_NNZ_PER_POW 96
#define GNO_V95_MAX_WINDOW        16
#define GNO_V95_MAX_WAVE          16
#define GNO_V95_MAX_CHAIN         8

/* Execution modes */
#define GNO_V95_MODE_M0_REF_DENSE             0U
#define GNO_V95_MODE_M1_V88_DAG_ROW           1U
#define GNO_V95_MODE_M2_L0_STEP_CSR           2U
#define GNO_V95_MODE_M3_TEMPORAL_CHAIN_STATIC 3U
#define GNO_V95_MODE_M4_TEMPORAL_CHAIN_EWMA   4U
#define GNO_V95_MODE_M5_ADAPTIVE_CVAR         5U

/* Controlled fault-injection mutants for verification suite */
#define GNO_V95_MUTANT_NONE                   0U
#define GNO_V95_MUTANT_REVERSE_CHAIN_ORDER    1U
#define GNO_V95_MUTANT_SKIP_ABORT_ROLLBACK    2U
#define GNO_V95_MUTANT_L0_STALE_VERSION       3U
#define GNO_V95_MUTANT_DROP_STEP_BIT          4U
#define GNO_V95_MUTANT_IGNORE_DAG_RAW         5U

typedef struct {
    uint32_t prog_id;
    uint32_t prog_version;
    uint32_t steps;          /* 1..15 */
    uint32_t prog_index;
    uint32_t read_row_mask;
    uint32_t write_row_mask;
    uint8_t  warp_mask;      /* 4-bit warp mask (bits 0..3) */
    uint8_t  fault_flag;     /* 1 = runtime trap/fault (never peeked before execution) */
    uint16_t _pad0;
} GnoV95Task;

typedef struct {
    uint32_t max_wave_size;          /* 1..16 */
    uint32_t lookahead_window;       /* 1..16 */
    uint32_t max_chain_len;          /* 1..8 (1 = temporal fusion disabled) */
    uint32_t max_chain_union_dirty;  /* 4..16 max union dirty rows for temporal fusion */
    uint32_t ewma_fault_thresh_pct;  /* 0..100 (0 = static/no EWMA throttling) */
    uint32_t enable_homog_fusion;    /* 0 or 1 */
    uint32_t enable_l0_cache;        /* 0 or 1 */
} GnoV95Policy;

typedef struct {
    uint64_t tasks_executed;
    uint64_t waves_executed;
    uint64_t ooo_hoisted_tasks;
    uint64_t same_warp_row_coalesces;
    uint64_t homog_fusions;
    uint64_t chains_fused;
    uint64_t tasks_temporally_fused;
    uint64_t chain_aborts;
    uint64_t ewma_throttles;
    uint64_t l0_hits;
    uint64_t l0_misses;
    uint64_t l1_hits;
    uint64_t l2_hits;
    uint64_t full_misses;
    uint64_t l2_dense_bypasses;
    uint64_t version_invalidations;
    uint64_t fault_rollbacks;
    uint64_t rollback_rows_copied;
    uint64_t recomputed_tasks;
    uint64_t sched_ns;
    uint64_t plan_ns;
    uint64_t exec_ns;
} GnoV95Stats;

void*    gno_v95_engine_create(void);
void     gno_v95_engine_destroy(void* engine);
void     gno_v95_engine_reset(void* engine);
uint64_t gno_v95_engine_cache_bytes(void);
uint32_t gno_v95_has_avx512(void);
void     gno_v95_get_stats(const void* engine, GnoV95Stats* out_stats);
uint64_t gno_v95_state_hash(const uint64_t* state);

void gno_v95_compute_row_masks(
    const uint64_t* mat_flat,
    uint32_t* out_read_mask,
    uint32_t* out_write_mask
);

int gno_v95_dispatch_batch(
    void* engine,
    uint64_t* state,
    const uint64_t* prog_mats,
    uint32_t num_progs,
    const GnoV95Task* tasks,
    uint32_t num_tasks,
    uint32_t mode,
    const GnoV95Policy* policy,
    uint32_t mutant_id
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V95_H */
