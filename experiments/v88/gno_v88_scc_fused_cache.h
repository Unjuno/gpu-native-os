#ifndef GNO_V88_SCC_FUSED_CACHE_H
#define GNO_V88_SCC_FUSED_CACHE_H

#include <stdint.h>

#define GNO_V88_DIM              64u
#define GNO_V88_CONST_LANE       63u
#define GNO_V88_MAX_BITS         16u   /* supports T_b in [0, 65535] */
#define GNO_V88_NO_PRED          255u  /* sentinel: unconditional loop execution */
#define GNO_V88_BUCKET_CACHE_CAP 32u   /* per-segment LRU cache slots for composed M^{T_u} */

/* Exact Z/2^64Z linear/affine opcodes */
#define GNO_V88_OP_MOV     0u
#define GNO_V88_OP_ADD     1u
#define GNO_V88_OP_SUB     2u
#define GNO_V88_OP_ADDI    3u
#define GNO_V88_OP_MULI    4u
#define GNO_V88_OP_MAC     5u
#define GNO_V88_OP_SWAP    6u
#define GNO_V88_OP_LOADI   7u

/* Exact 64-bit non-linear barrier opcodes */
#define GNO_V88_OP_XOR     8u
#define GNO_V88_OP_SHR     9u
#define GNO_V88_OP_ANDI    10u
#define GNO_V88_OP_CMOV_NZ 11u

/* Execution & ablation modes */
#define GNO_V88_MODE_DIRECT_DIV        0u  /* Per-context scalar loop */
#define GNO_V88_MODE_SIMT_PRED         1u  /* Vectorized lockstep predicated */
#define GNO_V88_MODE_V87_CACHED        2u  /* v8.7 baseline: plan + dyadic basis cache, S_sub copy, no bucket-mat cache */
#define GNO_V88_MODE_V88_BUCKET_ONLY   3u  /* Ablation: v8.7 + bucket-matrix LRU cache (S_sub copy kept) */
#define GNO_V88_MODE_V88_FUSED_ONLY    4u  /* Ablation: v8.7 + fused indexed gather-apply-scatter (no bucket-mat cache) */
#define GNO_V88_MODE_V88_FULL          5u  /* Full v8.8: plan + dyadic basis + bucket-mat LRU cache + fused indexed apply */
#define GNO_V88_MODE_SCC_DYADIC_FUSED  6u  /* Forced fused cached SCC dyadic (for 4-tier oracle) */
#define GNO_V88_MODE_SCC_BUCKET_FUSED  7u  /* Forced fused + bucket-cached SCC bucket (for 4-tier oracle) */

/* Mixed IR segment kinds */
#define GNO_V88_SEG_LINEAR_STATIC_T   0u
#define GNO_V88_SEG_LINEAR_DYN_REG    1u
#define GNO_V88_SEG_NONLINEAR_BARRIER 2u

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV88Instr;

typedef struct {
    uint32_t kind;
    uint32_t instr_offset;
    uint32_t n_instr;
    uint32_t trip_offset;
    uint8_t  trip_reg;
    uint8_t  trip_shift;
    uint8_t  pred_reg;
    uint8_t  pad;
    uint32_t trip_mask;
    uint32_t trip_bias;
} GnoV88Segment;

typedef struct {
    uint32_t w_simt_milli;
    uint32_t w_sq_milli;
    uint32_t w_apply_milli;
    uint32_t w_gather_milli;
    uint32_t max_bucket_u;
} GnoV88CostParams;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_epochs;
    uint32_t n_segments;
    uint32_t n_linear_execs;
    uint32_t n_tier_direct;
    uint32_t n_tier_simt;
    uint32_t n_tier_dyadic;
    uint32_t n_tier_bucket;
    uint32_t plan_cache_hits;
    uint32_t basis_cache_hits;
    uint32_t bucket_mat_hits;
    uint32_t basis_muls_executed;
    uint32_t bucket_muls_executed;
    uint32_t n_instr_total;
    uint32_t batch_size;
    uint32_t active_dim;
    uint32_t n_sccs;
    uint32_t max_scc_dim;
    uint32_t t_max;
    uint64_t sum_eff_ops;
    double   compile_us;
    double   exec_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
} GnoV88BenchResult;

void gno_v88_default_cost_params(GnoV88CostParams *params);

int gno_v88_run_multi_epoch(
    const GnoV88Instr *instrs,
    uint32_t total_instrs,
    const GnoV88Segment *segments,
    uint32_t n_segments,
    const uint32_t *all_trip_counts,
    uint32_t batch_size,
    uint32_t n_epochs,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    const GnoV88CostParams *cost_params,
    GnoV88BenchResult *out
);

#endif
