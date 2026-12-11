#ifndef GNO_KERNEL_ABI_V97_H
#define GNO_KERNEL_ABI_V97_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V97_NROWS              32
#define GNO_V97_LANES              128
#define GNO_V97_NUM_WARPS          4
#define GNO_V97_WARP_LANES         32
#define GNO_V97_MAX_POWS           4
#define GNO_V97_L0_CAP             64
#define GNO_V97_L0_MAX_NNZ         256
#define GNO_V97_L0C_SETS           32
#define GNO_V97_L0C_WAYS           2
#define GNO_V97_L0C_CAP            (GNO_V97_L0C_SETS * GNO_V97_L0C_WAYS)
#define GNO_V97_L0C_MAX_NNZ        512
#define GNO_V97_GHOST_CAP          128
#define GNO_V97_L1_CAP             8
#define GNO_V97_L2_CAP             32
#define GNO_V97_L2_MAX_NNZ_PER_POW 96
#define GNO_V97_MAX_WINDOW         16
#define GNO_V97_MAX_WAVE           16
#define GNO_V97_MAX_CHAIN          8

/* Execution modes */
#define GNO_V97_MODE_M0_REF_DENSE              0U
#define GNO_V97_MODE_M1_V96_PER_WARP_L0C       1U
#define GNO_V97_MODE_M2_HIER_EWMA_ONLY         2U
#define GNO_V97_MODE_M3_CROSSWARP_CHAIN_ONLY   3U
#define GNO_V97_MODE_M4_UNIFIED_V97            4U
#define GNO_V97_MODE_M5_ADAPTIVE_CVAR          5U

/* Controlled fault-injection mutants for verification suite */
#define GNO_V97_MUTANT_NONE                           0U
#define GNO_V97_MUTANT_CROSSWARP_ROLLBACK_WRONG_WARP  1U
#define GNO_V97_MUTANT_CHAIN_TAG_IGNORE_VERSION       2U
#define GNO_V97_MUTANT_CHAIN_TAG_IGNORE_ORDER         3U
#define GNO_V97_MUTANT_REVERSE_CHAIN_ORDER            4U
#define GNO_V97_MUTANT_IGNORE_DAG_RAW                 5U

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
} GnoV97Task;

typedef struct {
    uint32_t max_wave_size;          /* 1..16 */
    uint32_t lookahead_window;       /* 1..16 */
    uint32_t max_chain_len;          /* 1..8 (1 = temporal fusion disabled) */
    uint32_t max_chain_union_dirty;  /* 4..16 max union dirty rows for temporal fusion */
    uint32_t ewma_fault_thresh_pct;  /* 0..100 (0 = static/no EWMA throttling) */
    uint32_t enable_hier_dispersion; /* 0 = per-warp only (v9.6), 1 = hierarchical global+warp dispersion EWMA */
    uint32_t enable_crosswarp_chain; /* 0 = single-warp chains, 1 = cross-warp homogeneous chain fusion */
    uint32_t enable_ghost_filter;    /* 0 = direct L0C insert, 1 = 2-hit ghost-filtered L0C admission */
} GnoV97Policy;

typedef struct {
    uint64_t tasks_executed;
    uint64_t waves_executed;
    uint64_t ooo_hoisted_tasks;
    uint64_t same_warp_row_coalesces;
    uint64_t homog_fusions;
    uint64_t cross_warp_chain_fusions;
    uint64_t chains_fused;
    uint64_t tasks_temporally_fused;
    uint64_t chain_aborts;
    uint64_t hier_global_escalations;
    uint64_t warp_ewma_throttles;
    uint64_t l0c_hits;
    uint64_t l0c_misses;
    uint64_t l0c_inserts;
    uint64_t l0c_ghost_filtered;
    uint64_t l0c_overflows;
    uint64_t l0c_version_invalidations;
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
} GnoV97Stats;

void*    gno_v97_engine_create(void);
void     gno_v97_engine_destroy(void* engine);
void     gno_v97_engine_reset(void* engine);
uint64_t gno_v97_engine_cache_bytes(void);
uint32_t gno_v97_has_avx512(void);
void     gno_v97_get_stats(const void* engine, GnoV97Stats* out_stats);
uint64_t gno_v97_state_hash(const uint64_t* state);

void gno_v97_compute_row_masks(
    const uint64_t* mat_flat,
    uint32_t* out_read_mask,
    uint32_t* out_write_mask
);

int gno_v97_dispatch_batch(
    void* engine,
    uint64_t* state,
    const uint64_t* prog_mats,
    uint32_t num_progs,
    const GnoV97Task* tasks,
    uint32_t num_tasks,
    uint32_t mode,
    const GnoV97Policy* policy,
    uint32_t mutant_id
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V97_H */
