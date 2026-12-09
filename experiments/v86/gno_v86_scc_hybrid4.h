#ifndef GNO_V86_SCC_HYBRID4_H
#define GNO_V86_SCC_HYBRID4_H

#include <stdint.h>

#define GNO_V86_DIM        64u
#define GNO_V86_CONST_LANE 63u
#define GNO_V86_MAX_BITS   16u   /* supports T_b in [0, 65535] */

/* Exact Z/2^64Z linear/affine opcodes */
#define GNO_V86_OP_MOV     0u
#define GNO_V86_OP_ADD     1u
#define GNO_V86_OP_SUB     2u
#define GNO_V86_OP_ADDI    3u
#define GNO_V86_OP_MULI    4u
#define GNO_V86_OP_MAC     5u
#define GNO_V86_OP_SWAP    6u
#define GNO_V86_OP_LOADI   7u

/* Exact 64-bit non-linear barrier opcodes */
#define GNO_V86_OP_XOR     8u
#define GNO_V86_OP_SHR     9u
#define GNO_V86_OP_ANDI    10u
#define GNO_V86_OP_CMOV_NZ 11u   /* if (S[src] != 0) S[dst] = imm */

/* Execution modes */
#define GNO_V86_MODE_DIRECT_DIV   0u  /* Per-context scalar loop up to T_b */
#define GNO_V86_MODE_SIMT_PRED    1u  /* Vectorized lockstep predicated up to T_max */
#define GNO_V86_MODE_MONO_DYADIC  2u  /* Monolithic d x d dyadic compact (no SCC) */
#define GNO_V86_MODE_SCC_DYADIC   3u  /* Tarjan SCC block-triangular dyadic compact */
#define GNO_V86_MODE_SCC_BUCKET   4u  /* Tarjan SCC block-triangular unique-T bucket */
#define GNO_V86_MODE_AUTO3_V85    5u  /* v8.5 3-tier selector {direct, dyadic, bucket} */
#define GNO_V86_MODE_AUTO4        6u  /* v8.6 4-tier selector {direct, simt, dyadic, bucket} */

/* Mixed IR segment kinds */
#define GNO_V86_SEG_LINEAR_DIV_LOOP   0u
#define GNO_V86_SEG_NONLINEAR_BARRIER 1u

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV86Instr;

typedef struct {
    uint32_t kind;          /* SEG_LINEAR_DIV_LOOP or SEG_NONLINEAR_BARRIER */
    uint32_t instr_offset;  /* start index in flat instruction array */
    uint32_t n_instr;       /* number of instructions in this segment */
    uint32_t trip_offset;   /* start index in flat trip_counts array (length B) for linear loops */
} GnoV86Segment;

typedef struct {
    uint32_t w_simt_milli;     /* weight per (t_max * B * n_instr) vectorized SIMT op */
    uint32_t w_sq_milli;       /* weight per SCC block-triangular matmul MAC */
    uint32_t w_apply_milli;    /* weight per batch apply MAC */
    uint32_t w_gather_milli;   /* weight per lane-reg gather/scatter word */
    uint32_t max_bucket_u;     /* upper cap on unique non-zero T_b for bucket tier */
} GnoV86CostParams;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;     /* for single-loop bench, or last linear segment in mixed */
    uint32_t n_segments;
    uint32_t n_linear_segments;
    uint32_t n_tier_direct;
    uint32_t n_tier_simt;
    uint32_t n_tier_dyadic;
    uint32_t n_tier_bucket;
    uint32_t n_instr_total;
    uint32_t batch_size;
    uint32_t active_dim;
    uint32_t n_sccs;
    uint32_t max_scc_dim;
    uint32_t n_reach_blocks;
    uint32_t t_max;
    uint32_t n_unique_t;
    uint64_t sum_eff_ops;
    double   compile_us;
    double   exec_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
} GnoV86BenchResult;

void gno_v86_default_cost_params(GnoV86CostParams *params);

int gno_v86_run_divergent_bench(
    const GnoV86Instr *body,
    uint32_t n_instr,
    const uint32_t *trip_counts,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    const GnoV86CostParams *cost_params,
    GnoV86BenchResult *out
);

int gno_v86_run_mixed_program(
    const GnoV86Instr *instrs,
    uint32_t total_instrs,
    const GnoV86Segment *segments,
    uint32_t n_segments,
    const uint32_t *all_trip_counts,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    const GnoV86CostParams *cost_params,
    GnoV86BenchResult *out
);

#endif
