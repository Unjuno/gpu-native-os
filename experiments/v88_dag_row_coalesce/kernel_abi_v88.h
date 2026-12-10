#ifndef GNO_KERNEL_ABI_V88_H
#define GNO_KERNEL_ABI_V88_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V88_NROWS 32
#define GNO_V88_LANES 128
#define GNO_V88_NUM_WARPS 4
#define GNO_V88_WARP_LANES 32
#define GNO_V88_MAX_POWS 5
#define GNO_V88_L1_CAP 8
#define GNO_V88_L2_CAP 32
#define GNO_V88_L2_MAX_NNZ_PER_POW 64
#define GNO_V88_MAX_WINDOW 16
#define GNO_V88_MAX_WAVE 16

typedef struct {
    uint32_t prog_id;
    uint32_t prog_version;
    uint32_t steps;
    uint32_t prog_index;
    uint32_t read_row_mask;   /* 32-bit bitmask of rows read by dirty rows; 0 => auto-derive */
    uint32_t write_row_mask;  /* 32-bit bitmask of rows modified by prog; 0 => auto-derive */
    uint8_t  warp_mask;       /* 4-bit mask: bit w => lanes [w*32 .. w*32+31] */
    uint8_t  fault_flag;      /* 0 = healthy, 1 = fault & rollback */
    uint8_t  _pad0;
    uint8_t  _pad1;
} GnoV88Task;

typedef struct {
    uint32_t max_wave_size;          /* 1..16 */
    uint32_t lookahead_window;       /* 1..16 (1 = in-order greedy) */
    uint32_t enable_row_coalesce;    /* 0 = warp-only conflict, 1 = 2D (warp x row) conflict */
    uint32_t enable_homog_fusion;    /* 0 or 1: fuse same (prog_id, version, steps) in wave */
    uint32_t enable_sparse_rollback; /* 0 = full-warp 32-row rollback, 1 = dirty-row-only rollback */
    uint32_t scan_miss_thresh;       /* L1 adaptive LRU->MRU threshold */
    uint32_t l2_promote_thresh;      /* L2 hits before L1 promotion */
} GnoV88Policy;

typedef struct {
    uint64_t l1_hits;
    uint64_t l2_hits;
    uint64_t full_misses;
    uint64_t l2_promotions;
    uint64_t l2_dense_bypasses;
    uint64_t version_invalidations;
    uint64_t waves_executed;
    uint64_t tasks_executed;
    uint64_t ooo_hoisted_tasks;
    uint64_t same_warp_row_coalesces;
    uint64_t homog_fusions;
    uint64_t fault_rollbacks;
    uint64_t rollback_rows_copied;
    uint64_t recomputed_tasks;
    uint64_t plan_ns;
    uint64_t exec_ns;
    uint64_t sched_ns;
} GnoV88Stats;

/* Mode IDs */
#define GNO_V88_MODE_M0_REF_DENSE        0
#define GNO_V88_MODE_M1_V86_WARP_GREEDY  1
#define GNO_V88_MODE_M2_ROW_INORDER      2
#define GNO_V88_MODE_M3_DAG_LOOKAHEAD    3
#define GNO_V88_MODE_M4_DAG_FUSED        4
#define GNO_V88_MODE_M5_ADAPTIVE_CVAR    5

/* Mutant IDs (0 = clean) */
#define GNO_V88_MUTANT_NONE                 0
#define GNO_V88_MUTANT_IGNORE_RAW_HAZARD    1
#define GNO_V88_MUTANT_IGNORE_WAR_HAZARD    2
#define GNO_V88_MUTANT_IGNORE_WAW_HAZARD    3
#define GNO_V88_MUTANT_LEAK_ROW_FAULT       4
#define GNO_V88_MUTANT_SKIP_TRANSITIVE_DEP  5

/* Engine lifecycle */
void*    gno_v88_engine_create(void);
void     gno_v88_engine_destroy(void* engine);
void     gno_v88_engine_reset(void* engine);
uint64_t gno_v88_engine_cache_bytes(void);
uint32_t gno_v88_has_avx512(void);

/* Exact matrix row-footprint extractor (closed under M^t for all t >= 1) */
void gno_v88_compute_row_masks(
    const uint64_t* mat_flat,
    uint32_t* out_read_mask,
    uint32_t* out_write_mask
);

/* Execute a full batch of tasks in one FFI/kernel call */
int gno_v88_dispatch_batch(
    void* engine,
    uint64_t* state,
    const uint64_t* prog_mats,
    uint32_t num_progs,
    const GnoV88Task* tasks,
    uint32_t num_tasks,
    uint32_t mode,
    const GnoV88Policy* policy,
    uint32_t mutant_id
);

void     gno_v88_get_stats(const void* engine, GnoV88Stats* out_stats);
uint64_t gno_v88_state_hash(const uint64_t* state);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V88_H */
