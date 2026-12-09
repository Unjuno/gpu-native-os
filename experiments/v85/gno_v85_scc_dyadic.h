#ifndef GNO_V85_SCC_DYADIC_H
#define GNO_V85_SCC_DYADIC_H

#include <stdint.h>

#define GNO_V85_DIM        64u
#define GNO_V85_CONST_LANE 63u
#define GNO_V85_MAX_BITS   16u   /* supports T_b in [0, 65535] */

/* Exact Z/2^64Z linear/affine opcodes */
#define GNO_V85_OP_MOV     0u
#define GNO_V85_OP_ADD     1u
#define GNO_V85_OP_SUB     2u
#define GNO_V85_OP_ADDI    3u
#define GNO_V85_OP_MULI    4u
#define GNO_V85_OP_MAC     5u
#define GNO_V85_OP_SWAP    6u
#define GNO_V85_OP_LOADI   7u

/* Execution modes */
#define GNO_V85_MODE_DIRECT_DIV        0u  /* Per-context scalar loop up to T_b */
#define GNO_V85_MODE_SIMT_PRED         1u  /* Warp-predicated lockstep up to T_max */
#define GNO_V85_MODE_MONO_DYADIC       2u  /* Monolithic d x d dyadic compact (no SCC) */
#define GNO_V85_MODE_SCC_DYADIC        3u  /* Tarjan SCC block-triangular dyadic compact */
#define GNO_V85_MODE_SCC_BUCKET        4u  /* Tarjan SCC block-triangular unique-T bucketing */
#define GNO_V85_MODE_AUTO              5u  /* 3-tier calibrated auto-selector */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV85Instr;

typedef struct {
    uint32_t w_sq_milli;       /* weight per SCC block-triangular matmul MAC */
    uint32_t w_apply_milli;    /* weight per batch apply MAC */
    uint32_t w_gather_milli;   /* weight per lane-reg gather/scatter word */
    uint32_t max_bucket_u;     /* upper cap on unique non-zero T_b for bucket tier */
} GnoV85CostParams;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_instr;
    uint32_t batch_size;
    uint32_t active_dim;
    uint32_t n_sccs;
    uint32_t max_scc_dim;
    uint32_t n_reach_blocks;
    uint32_t t_max;
    uint32_t n_unique_t;
    uint64_t sum_t;
    uint64_t sum_popcount_t;
    double   compile_us;
    double   exec_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
} GnoV85BenchResult;

void gno_v85_default_cost_params(GnoV85CostParams *params);

int gno_v85_run_divergent_bench(
    const GnoV85Instr *body,
    uint32_t n_instr,
    const uint32_t *trip_counts,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    const GnoV85CostParams *cost_params,
    GnoV85BenchResult *out
);

#endif
