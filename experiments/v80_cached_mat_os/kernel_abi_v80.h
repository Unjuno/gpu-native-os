#ifndef GNO_KERNEL_ABI_V80_H
#define GNO_KERNEL_ABI_V80_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V80_DIM       32U
#define GNO_V80_BATCH     128U
#define GNO_V80_MAX_STEPS 16U
#define GNO_V80_MAX_TICKS 64U

/* Execution modes */
#define GNO_V80_MODE_REF_DENSE_16T   0 /* Scalar dense step-by-step every tick + full dense ckpt */
#define GNO_V80_MODE_V79_REPLAN_16T  1 /* v7.9 baseline: re-plan/compose every tick + delta ckpt */
#define GNO_V80_MODE_CACHED_PLAN_16T 2 /* v8.0 zero-alloc content-addressed plan cache (1 compile / 16 ticks) */
#define GNO_V80_MODE_POWER_SKIP_16T  3 /* v8.0 cached plan + O(log L) binary matrix powering over fault-free segments */

/* 4-Mutant Kill Suite */
#define GNO_V80_MUTANT_NONE                0
#define GNO_V80_MUTANT_BAD_POW_EXP         1 /* drops 1 tick from segment exponent L */
#define GNO_V80_MUTANT_STALE_CACHE_KEY     2 /* ignores program hash mismatch on cache lookup */
#define GNO_V80_MUTANT_SKIP_FAULT_ROLLBACK 3 /* skips delta rollback on faulting tick */
#define GNO_V80_MUTANT_BAD_SIMD_LANE       4 /* corrupts lane 7 of SoA AVX-512 output */

typedef struct {
    double   plan_us;
    double   exec_us;
    double   total_us;
    uint64_t ckpt_bytes_total;
    uint64_t nnz_exec_total;
    uint32_t plans_compiled;
    uint32_t heap_allocs;
    uint32_t faults_rolled_back;
    uint32_t used_avx512;
    uint64_t state_hash;
} GnoV80Stats;

typedef struct GnoV80Engine GnoV80Engine;

GnoV80Engine *gno_v80_engine_create(void);
void          gno_v80_engine_destroy(GnoV80Engine *eng);

int gno_v80_run_epoch(
    GnoV80Engine *eng,
    const uint64_t *init_soa,   /* [GNO_V80_DIM * GNO_V80_BATCH] */
    const uint64_t *mats,       /* [num_steps * GNO_V80_DIM * GNO_V80_DIM] */
    const uint64_t *biases,     /* [num_steps * GNO_V80_DIM] */
    uint32_t num_steps,
    uint32_t num_ticks,
    const uint8_t *tick_faults, /* [num_ticks] 1 = inject fault on contexts 3,19,64,111 at tick t */
    int32_t mode,
    int32_t mutant_id,
    GnoV80Stats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V80_H */
