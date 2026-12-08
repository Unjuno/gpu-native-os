#ifndef GNO_KERNEL_ABI_V81_H
#define GNO_KERNEL_ABI_V81_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V81_DIM       32U
#define GNO_V81_BATCH     128U
#define GNO_V81_MAX_STEPS 16U
#define GNO_V81_MAX_TICKS 64U
#define GNO_V81_POW_BITS  5U  /* P_0..P_4 => 2^0..2^4 (1..16) */

/* Execution modes */
#define GNO_V81_MODE_REF_DENSE        0 /* Scalar dense step-by-step + full dense ckpt */
#define GNO_V81_MODE_V80_CACHED_TICK  1 /* v8.0 cached plan, tick-by-tick + delta ckpt */
#define GNO_V81_MODE_V80_RECOMP_POW   2 /* v8.0 cached plan + runtime affine_power per segment */
#define GNO_V81_MODE_V81_DYADIC_TABLE 3 /* v8.1 cached dyadic power table P_0..P_4 (0 runtime matmuls) */
#define GNO_V81_MODE_V81_COST_GATED   4 /* v8.1 dyadic power table + exact NNZ cost gate */

/* 4-Mutant Kill Suite */
#define GNO_V81_MUTANT_NONE                0
#define GNO_V81_MUTANT_DROP_DYADIC_BIT     1 /* drops one set bit in dyadic segment decomposition */
#define GNO_V81_MUTANT_STALE_CACHE_KEY     2 /* ignores program hash mismatch on cache lookup */
#define GNO_V81_MUTANT_SKIP_FAULT_ROLLBACK 3 /* skips delta rollback on faulting tick */
#define GNO_V81_MUTANT_BAD_SIMD_LANE       4 /* corrupts lane 7 of SoA AVX-512 output */

typedef struct {
    double   plan_us;
    double   exec_us;
    double   total_us;
    uint64_t ckpt_bytes_total;
    uint64_t nnz_exec_total;
    uint32_t plans_compiled;
    uint32_t runtime_matmuls;
    uint32_t dyadic_segments;
    uint32_t gated_direct_segments;
    uint32_t heap_allocs;
    uint32_t faults_rolled_back;
    uint32_t used_avx512;
    uint64_t state_hash;
} GnoV81Stats;

typedef struct GnoV81Engine GnoV81Engine;

GnoV81Engine *gno_v81_engine_create(void);
void          gno_v81_engine_destroy(GnoV81Engine *eng);

int gno_v81_run_epoch(
    GnoV81Engine *eng,
    const uint64_t *init_soa,   /* [GNO_V81_DIM * GNO_V81_BATCH] */
    const uint64_t *mats,       /* [num_steps * GNO_V81_DIM * GNO_V81_DIM] */
    const uint64_t *biases,     /* [num_steps * GNO_V81_DIM] */
    uint32_t num_steps,
    uint32_t num_ticks,
    const uint8_t *tick_faults, /* [num_ticks] */
    int32_t mode,
    double gate_tau,            /* cost-gate multiplier (default 1.0) */
    int32_t mutant_id,
    GnoV81Stats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V81_H */
