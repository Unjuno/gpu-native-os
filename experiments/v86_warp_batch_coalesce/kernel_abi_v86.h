#ifndef GNO_KERNEL_ABI_V86_H
#define GNO_KERNEL_ABI_V86_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V86_NROWS 32
#define GNO_V86_LANES 128
#define GNO_V86_NUM_WARPS 4
#define GNO_V86_WARP_LANES 32
#define GNO_V86_MAX_POWS 5
#define GNO_V86_L1_CAP 8
#define GNO_V86_L2_CAP 32
#define GNO_V86_L2_MAX_NNZ_PER_POW 64

typedef struct {
    uint32_t prog_id;
    uint32_t prog_version;
    uint32_t steps;
    uint32_t prog_index;
    uint8_t  warp_mask;   /* 4-bit mask: bit w => lanes [w*32 .. w*32+31] */
    uint8_t  fault_flag;  /* 0 = healthy, 1 = fault & rollback */
    uint8_t  _pad0;
    uint8_t  _pad1;
} GnoV86Task;

typedef struct {
    uint32_t max_wave_size;       /* 1..8 */
    uint32_t enable_homog_fusion; /* 0 or 1 */
    uint32_t scan_miss_thresh;    /* L1 adaptive LRU->MRU threshold */
    uint32_t l2_promote_thresh;   /* L2 hits before L1 promotion */
} GnoV86Policy;

typedef struct {
    uint64_t l1_hits;
    uint64_t l2_hits;
    uint64_t full_misses;
    uint64_t l2_promotions;
    uint64_t l2_dense_bypasses;
    uint64_t version_invalidations;
    uint64_t waves_executed;
    uint64_t tasks_executed;
    uint64_t homog_fusions;
    uint64_t fault_rollbacks;
    uint64_t coarse_wave_aborts;
    uint64_t recomputed_tasks;
    uint64_t plan_ns;
    uint64_t exec_ns;
    uint64_t sched_ns;
} GnoV86Stats;

/* Mode IDs */
#define GNO_V86_MODE_M0_REF_DENSE           0
#define GNO_V86_MODE_M1_SERIAL_L1L2         1
#define GNO_V86_MODE_M2_COARSE_BATCH_ABORT  2
#define GNO_V86_MODE_M3_WARP_ISOLATED       3
#define GNO_V86_MODE_M4_ADAPTIVE_FUSED      4

/* Mutant IDs (0 = clean) */
#define GNO_V86_MUTANT_NONE                 0
#define GNO_V86_MUTANT_IGNORE_WARP_CONFLICT 1
#define GNO_V86_MUTANT_LEAK_FAULT_NEIGHBOR  2
#define GNO_V86_MUTANT_HOMOG_IGNORE_VERSION 3
#define GNO_V86_MUTANT_COARSE_SKIP_REPLAY   4

/* Opaque engine lifecycle */
void* gno_v86_engine_create(void);
void  gno_v86_engine_destroy(void* engine);
void  gno_v86_engine_reset(void* engine);
uint64_t gno_v86_engine_cache_bytes(void);
uint32_t gno_v86_has_avx512(void);

/* Execute a single task (used by M0/M1 serial baseline) */
int gno_v86_dispatch_single(
    void* engine,
    uint64_t* state,
    const uint64_t* prog_mats,
    uint32_t num_progs,
    const GnoV86Task* task,
    uint32_t mode,
    const GnoV86Policy* policy,
    uint32_t mutant_id
);

/* Execute a full batch of tasks in one FFI/kernel call (used by M2/M3/M4) */
int gno_v86_dispatch_batch(
    void* engine,
    uint64_t* state,
    const uint64_t* prog_mats,
    uint32_t num_progs,
    const GnoV86Task* tasks,
    uint32_t num_tasks,
    uint32_t mode,
    const GnoV86Policy* policy,
    uint32_t mutant_id
);

void gno_v86_get_stats(const void* engine, GnoV86Stats* out_stats);
uint64_t gno_v86_state_hash(const uint64_t* state);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V86_H */
