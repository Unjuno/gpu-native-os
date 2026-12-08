#ifndef GNO_KERNEL_ABI_V79_H
#define GNO_KERNEL_ABI_V79_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V79_DIM       32U   /* 32-slot OS state vector per context */
#define GNO_V79_BATCH     128U  /* 128 concurrent OS contexts (SoA: 16 x 8-wide AVX-512 vectors) */
#define GNO_V79_MAX_STEPS 16U

/* Execution modes */
#define GNO_V79_MODE_DENSE_STEP        0 /* Scalar dense M_t * x + c_t step-by-step + full dense ckpt */
#define GNO_V79_MODE_DENSE_COMPOSE     1 /* Composed dense (M_tot, c_tot) + AVX-512DQ + full dense ckpt */
#define GNO_V79_MODE_SPARSE_STEP       2 /* Factored sparse CSR step-by-step + AVX-512DQ + full dense ckpt */
#define GNO_V79_MODE_SPARSE_GATE_DELTA 3 /* Fill-in-gated sparse compose/step + AVX-512DQ + delta ckpt */

/* Gate choice telemetry */
#define GNO_V79_GATE_DENSE_STEP     0
#define GNO_V79_GATE_DENSE_COMPOSE  1
#define GNO_V79_GATE_SPARSE_STEP    2
#define GNO_V79_GATE_SPARSE_COMPOSE 3

/* 4-Mutant Kill Suite */
#define GNO_V79_MUTANT_NONE                0
#define GNO_V79_MUTANT_BAD_MAT_COMPOSE     1 /* wrong order M_prev * M_next instead of M_next * M_prev */
#define GNO_V79_MUTANT_DROP_CSR_NNZ        2 /* drops last non-zero in CSR row 0 */
#define GNO_V79_MUTANT_SKIP_DELTA_ROLLBACK 3 /* skips delta rollback on faulting contexts */
#define GNO_V79_MUTANT_BAD_SIMD_LANE       4 /* corrupts lane 7 of SoA AVX-512 output */

typedef struct {
    double   plan_us;
    double   exec_us;
    double   total_us;
    uint64_t ckpt_bytes;
    uint32_t nnz_steps_total;
    uint32_t nnz_composed;
    uint32_t nnz_executed;
    uint32_t gate_choice;
    uint32_t faults_rolled_back;
    uint32_t used_avx512;
    uint64_t state_hash;
} GnoV79Stats;

int gno_v79_run_mat_ckpt(
    const uint64_t *init_soa,   /* [GNO_V79_DIM * GNO_V79_BATCH] SoA state */
    const uint64_t *mats,       /* [num_steps * GNO_V79_DIM * GNO_V79_DIM] row-major */
    const uint64_t *biases,     /* [num_steps * GNO_V79_DIM] */
    uint32_t num_steps,
    const uint8_t *fault_mask,  /* [GNO_V79_BATCH] 1 = context faults & must roll back */
    int32_t mode,
    int32_t mutant_id,
    GnoV79Stats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V79_H */
