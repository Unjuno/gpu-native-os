#ifndef GNO_V87_SCC_CACHED_CFG_H
#define GNO_V87_SCC_CACHED_CFG_H

#include <stdint.h>

#define GNO_V87_DIM        64u
#define GNO_V87_CONST_LANE 63u
#define GNO_V87_MAX_BITS   16u   /* supports T_b in [0, 65535] */
#define GNO_V87_NO_PRED    255u  /* sentinel: unconditional loop execution */

/* Exact Z/2^64Z linear/affine opcodes */
#define GNO_V87_OP_MOV     0u
#define GNO_V87_OP_ADD     1u
#define GNO_V87_OP_SUB     2u
#define GNO_V87_OP_ADDI    3u
#define GNO_V87_OP_MULI    4u
#define GNO_V87_OP_MAC     5u
#define GNO_V87_OP_SWAP    6u
#define GNO_V87_OP_LOADI   7u

/* Exact 64-bit non-linear barrier opcodes */
#define GNO_V87_OP_XOR     8u
#define GNO_V87_OP_SHR     9u
#define GNO_V87_OP_ANDI    10u
#define GNO_V87_OP_CMOV_NZ 11u   /* if (S[src] != 0) S[dst] = imm */

/* Execution modes */
#define GNO_V87_MODE_DIRECT_DIV        0u  /* Per-context scalar loop up to T_b */
#define GNO_V87_MODE_SIMT_PRED         1u  /* Vectorized lockstep predicated up to T_max */
#define GNO_V87_MODE_MONO_DYADIC       2u  /* Uncached monolithic d x d dyadic compact */
#define GNO_V87_MODE_AUTO4_UNCACHED    3u  /* v8.6 baseline: re-scans & re-squares every epoch */
#define GNO_V87_MODE_AUTO4_CACHED      4u  /* v8.7: static SCC plan + lazy dyadic basis cache + cache-aware 4-tier */
#define GNO_V87_MODE_SCC_DYADIC_CACHED 5u  /* Forced cached SCC dyadic (for oracle calibration) */
#define GNO_V87_MODE_SCC_BUCKET_CACHED 6u  /* Forced cached SCC bucket (for oracle calibration) */

/* Mixed IR segment kinds */
#define GNO_V87_SEG_LINEAR_STATIC_T   0u  /* Linear loop with host-provided trip_counts[trip_offset..+B) */
#define GNO_V87_SEG_LINEAR_DYN_REG    1u  /* GPU-autonomous linear loop: T_b derived from live register state */
#define GNO_V87_SEG_NONLINEAR_BARRIER 2u  /* Exact 64-bit non-linear barrier segment */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV87Instr;

typedef struct {
    uint32_t kind;          /* SEG_LINEAR_STATIC_T, SEG_LINEAR_DYN_REG, or SEG_NONLINEAR_BARRIER */
    uint32_t instr_offset;  /* start index in flat instruction array */
    uint32_t n_instr;       /* number of instructions in this segment */
    uint32_t trip_offset;   /* start index in flat trip_counts array (for SEG_LINEAR_STATIC_T) */
    /* Dynamic data-dependent trip-count specification (for SEG_LINEAR_DYN_REG):
     *   if (pred_reg < 63 && S[pred_reg, b] == 0) T_b = 0;
     *   else T_b = ((S[trip_reg, b] >> trip_shift) & trip_mask) + trip_bias;
     * Clamped/masked to [0, 65535].
     */
    uint8_t  trip_reg;
    uint8_t  trip_shift;
    uint8_t  pred_reg;      /* GNO_V87_NO_PRED (255) = unconditional */
    uint8_t  pad;
    uint32_t trip_mask;
    uint32_t trip_bias;
} GnoV87Segment;

typedef struct {
    uint32_t w_simt_milli;     /* weight per (t_max * B * n_instr) vectorized SIMT op */
    uint32_t w_sq_milli;       /* weight per uncached SCC block-triangular matmul MAC */
    uint32_t w_apply_milli;    /* weight per batch apply MAC */
    uint32_t w_gather_milli;   /* weight per lane-reg gather/scatter word */
    uint32_t max_bucket_u;     /* upper cap on unique non-zero T_b for bucket tier */
} GnoV87CostParams;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;     /* last linear segment's selected tier */
    uint32_t n_epochs;
    uint32_t n_segments;
    uint32_t n_linear_execs;
    uint32_t n_tier_direct;
    uint32_t n_tier_simt;
    uint32_t n_tier_dyadic;
    uint32_t n_tier_bucket;
    uint32_t plan_cache_hits;
    uint32_t basis_cache_hits;
    uint32_t basis_muls_executed;
    uint32_t n_instr_total;
    uint32_t batch_size;
    uint32_t active_dim;
    uint32_t n_sccs;
    uint32_t max_scc_dim;
    uint32_t n_reach_blocks;
    uint32_t t_max;
    uint64_t sum_eff_ops;
    double   compile_us;
    double   exec_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
} GnoV87BenchResult;

void gno_v87_default_cost_params(GnoV87CostParams *params);

int gno_v87_run_multi_epoch(
    const GnoV87Instr *instrs,
    uint32_t total_instrs,
    const GnoV87Segment *segments,
    uint32_t n_segments,
    const uint32_t *all_trip_counts,
    uint32_t batch_size,
    uint32_t n_epochs,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    const GnoV87CostParams *cost_params,
    GnoV87BenchResult *out
);

#endif
