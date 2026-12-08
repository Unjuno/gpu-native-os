#ifndef GNO_KERNEL_ABI_V76_H
#define GNO_KERNEL_ABI_V76_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V76_NUM_ASIDS      4U
#define GNO_V76_PAGE_WORDS     64U
#define GNO_V76_PAGES_PER_ASID 256U
#define GNO_V76_TOTAL_PAGES    (GNO_V76_NUM_ASIDS * GNO_V76_PAGES_PER_ASID)

#define GNO_V76_OP_AFFINE 0
#define GNO_V76_OP_MIX64  1

/* Execution / dispatch modes */
#define GNO_V76_MODE_ZEROCOPY_1T       0 /* Single-thread zero-copy dual-gen slab */
#define GNO_V76_MODE_EPHEMERAL_STEAL   1 /* v7.5 baseline: per-call pthread_create/join + steal */
#define GNO_V76_MODE_PERSIST_STATIC_MT 2 /* Persistent worker pool + static ASID partitioning */
#define GNO_V76_MODE_PERSIST_STEAL_MT  3 /* Persistent worker pool + lock-free page-tile stealing */
#define GNO_V76_MODE_AUTO_GATE         4 /* Offline static (W, S) telemetry gate over persistent pool */
#define GNO_V76_MODE_ONLINE_ADAPT_GATE 5 /* Online EWMA contention-aware self-calibrating gate */

/* Gate branch selected (for telemetry inspection) */
#define GNO_V76_BRANCH_1T     0
#define GNO_V76_BRANCH_STATIC 1
#define GNO_V76_BRANCH_STEAL  2
#define GNO_V76_BRANCH_1T_SHED 3 /* Online contention shed to 1T */

/* 4-Mutant Kill Suite */
#define GNO_V76_MUTANT_NONE                0
#define GNO_V76_MUTANT_GEN_CORRUPT         1
#define GNO_V76_MUTANT_SKIP_FAULT_ROLLBACK 2
#define GNO_V76_MUTANT_BAD_AFFINE_COMPOSE  3
#define GNO_V76_MUTANT_BAD_SIMD_LANE       4

typedef struct {
    uint8_t  opcode;
    uint8_t  asid;
    uint16_t pad;
    uint32_t pad2;
    uint64_t a;
    uint64_t b;
} GnoV76Inst;

typedef struct {
    uint32_t num_ticks;
    uint32_t ap_counts[GNO_V76_NUM_ASIDS];
    uint32_t ap_offsets[GNO_V76_NUM_ASIDS];
    uint32_t fault_tick_a;
    uint32_t fault_tick_b;
    uint32_t steal_batch;       /* used in fixed steal mode; 0 = adaptive */
    uint32_t use_avx512;
    double   gate_work_thresh;  /* theta_W: switch 1T -> MT */
    double   gate_skew_thresh;  /* theta_S: switch static -> steal */
} GnoV76OsDesc;

typedef struct {
    double   compile_us;
    double   exec_us;
    double   total_us;
    double   work_volume;
    double   skew_ratio;
    uint64_t phys_bytes_peak;
    uint64_t atomic_steal_ops;
    uint32_t selected_branch;
    uint32_t selected_batch;
    uint32_t faults_trapped;
    uint32_t collapsed_insts;
    uint32_t used_avx512;
    uint64_t state_hash;
} GnoV76Stats;

typedef struct GnoV76Pool GnoV76Pool;

GnoV76Pool *gno_v76_pool_create(uint32_t num_threads);
void        gno_v76_pool_destroy(GnoV76Pool *pool);

int gno_v76_run(
    GnoV76Pool *pool,
    const GnoV76OsDesc *desc,
    const GnoV76Inst *tick_prog,
    uint32_t prog_len,
    const uint32_t *active_pages,
    int32_t mode,
    int32_t mutant_id,
    GnoV76Stats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V76_H */
