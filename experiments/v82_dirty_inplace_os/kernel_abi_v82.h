#ifndef GNO_KERNEL_ABI_V82_H
#define GNO_KERNEL_ABI_V82_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V82_DIM       32U
#define GNO_V82_BATCH     128U
#define GNO_V82_MAX_STEPS 16U
#define GNO_V82_MAX_TICKS 64U
#define GNO_V82_POW_BITS  5U  /* P_0..P_4 => 2^0..2^4 (1..16) */

/* Execution modes */
#define GNO_V82_MODE_REF_DENSE        0 /* Scalar dense step-by-step + full dense ckpt */
#define GNO_V82_MODE_V81_HASH_DYADIC  1 /* v8.1 champion: 64 KiB FNV-1a hash lookup + full 32-row dyadic table */
#define GNO_V82_MODE_V82_HANDLE_FULL  2 /* v8.2 stage-1: O(1) (prog_id, prog_ver) handle cache + full 32-row dyadic */
#define GNO_V82_MODE_V82_DIRTY_INPL   3 /* v8.2 full: O(1) handle cache + dirty-row-only scratch-committed update */

/* 4-Mutant Kill Suite */
#define GNO_V82_MUTANT_NONE                 0
#define GNO_V82_MUTANT_INPLACE_WAR_HAZARD   1 /* writes dirty rows directly into live without dirty_tmp scratch */
#define GNO_V82_MUTANT_STALE_HANDLE_VERSION 2 /* ignores program_version mismatch on handle cache lookup */
#define GNO_V82_MUTANT_SKIP_FAULT_ROLLBACK  3 /* skips delta rollback on faulting tick */
#define GNO_V82_MUTANT_BAD_SIMD_LANE        4 /* corrupts lane 7 of SoA AVX-512 output */

typedef struct {
    double   plan_us;
    double   exec_us;
    double   total_us;
    uint64_t ckpt_bytes_total;
    uint64_t state_rows_written;
    uint64_t nnz_exec_total;
    uint32_t plans_compiled;
    uint32_t n_dirty_rows;
    uint32_t heap_allocs;
    uint32_t faults_rolled_back;
    uint32_t used_avx512;
    uint64_t state_hash;
} GnoV82Stats;

typedef struct GnoV82Engine GnoV82Engine;

GnoV82Engine *gno_v82_engine_create(void);
void          gno_v82_engine_destroy(GnoV82Engine *eng);

int gno_v82_run_epoch(
    GnoV82Engine *eng,
    uint64_t prog_id,
    uint64_t prog_version,
    const uint64_t *init_soa,   /* [GNO_V82_DIM * GNO_V82_BATCH] */
    const uint64_t *mats,       /* [num_steps * GNO_V82_DIM * GNO_V82_DIM] */
    const uint64_t *biases,     /* [num_steps * GNO_V82_DIM] */
    uint32_t num_steps,
    uint32_t num_ticks,
    const uint8_t *tick_faults, /* [num_ticks] */
    int32_t mode,
    int32_t mutant_id,
    GnoV82Stats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V82_H */
