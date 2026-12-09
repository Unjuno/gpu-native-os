#ifndef GNO_V89_SCC_ADAPTIVE_H
#define GNO_V89_SCC_ADAPTIVE_H

#include <stdint.h>

#define GNO_V89_DIM              64u
#define GNO_V89_CONST_LANE       63u
#define GNO_V89_MAX_BITS         16u   /* supports T_b in [0, 65535] */
#define GNO_V89_NO_PRED          255u  /* sentinel: unconditional loop execution */
#define GNO_V89_BUCKET_CACHE_CAP 32u   /* per-segment LRU cache slots for composed M^{T_u} */
#define GNO_V89_SEEN_FILTER_CAP  64u   /* inline 128-byte 2-hit admission filter */

/* Exact Z/2^64Z linear/affine opcodes */
#define GNO_V89_OP_MOV     0u
#define GNO_V89_OP_ADD     1u
#define GNO_V89_OP_SUB     2u
#define GNO_V89_OP_ADDI    3u
#define GNO_V89_OP_MULI    4u
#define GNO_V89_OP_MAC     5u
#define GNO_V89_OP_SWAP    6u
#define GNO_V89_OP_LOADI   7u

/* Exact 64-bit non-linear barrier opcodes */
#define GNO_V89_OP_XOR     8u
#define GNO_V89_OP_SHR     9u
#define GNO_V89_OP_ANDI    10u
#define GNO_V89_OP_CMOV_NZ 11u

/* Execution & ablation modes */
#define GNO_V89_MODE_DIRECT_DIV          0u  /* Per-context scalar loop */
#define GNO_V89_MODE_SIMT_PRED           1u  /* Vectorized lockstep predicated */
#define GNO_V89_MODE_V87_CACHED          2u  /* v8.7 baseline: S_sub copy, no bucket cache */
#define GNO_V89_MODE_V88_FULL            3u  /* v8.8 baseline: always-fused + eager 1-hit bucket cache */
#define GNO_V89_MODE_V89_AMP_ONLY        4u  /* Ablation: v8.8 + gather-amplification adaptive dispatch */
#define GNO_V89_MODE_V89_GATE_ONLY       5u  /* Ablation: v8.8 + 2-hit frequency-gated bucket cache */
#define GNO_V89_MODE_V89_FULL            6u  /* Full v8.9: adaptive gather-amp dispatch + 2-hit gated bucket cache */
#define GNO_V89_MODE_SCC_DYADIC_ADAPT    7u  /* Forced adaptive cached SCC dyadic (4-tier oracle) */
#define GNO_V89_MODE_SCC_BUCKET_ADAPT    8u  /* Forced adaptive + 2-hit bucket-cached SCC bucket (4-tier oracle) */

/* Mixed IR segment kinds */
#define GNO_V89_SEG_LINEAR_STATIC_T   0u
#define GNO_V89_SEG_LINEAR_DYN_REG    1u
#define GNO_V89_SEG_NONLINEAR_BARRIER 2u

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV89Instr;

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
} GnoV89Segment;

typedef struct {
    uint32_t w_simt_milli;
    uint32_t w_sq_milli;
    uint32_t w_apply_milli;
    uint32_t w_gather_milli;
    uint32_t max_bucket_u;
    uint32_t max_gather_amp_milli; /* use fused indexed apply iff sum_in*1000 <= total_d*max_gather_amp_milli */
} GnoV89CostParams;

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
    uint32_t n_apply_fused;
    uint32_t n_apply_staged;
    uint32_t plan_cache_hits;
    uint32_t basis_cache_hits;
    uint32_t bucket_mat_hits;
    uint32_t bucket_cache_allocs;
    uint32_t basis_muls_executed;
    uint32_t bucket_muls_executed;
    uint32_t gather_amp_milli;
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
} GnoV89BenchResult;

void gno_v89_default_cost_params(GnoV89CostParams *params);

int gno_v89_run_multi_epoch(
    const GnoV89Instr *instrs,
    uint32_t total_instrs,
    const GnoV89Segment *segments,
    uint32_t n_segments,
    const uint32_t *all_trip_counts,
    uint32_t batch_size,
    uint32_t n_epochs,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    const GnoV89CostParams *cost_params,
    GnoV89BenchResult *out
);

#endif
