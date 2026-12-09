#ifndef GNO_V84_SCC_IR_H
#define GNO_V84_SCC_IR_H

#include <stdint.h>

#define GNO_V84_DIM        64u
#define GNO_V84_CONST_LANE 63u

/* Exact Z/2^64Z linear/affine opcodes */
#define GNO_V84_OP_MOV     0u
#define GNO_V84_OP_ADD     1u
#define GNO_V84_OP_SUB     2u
#define GNO_V84_OP_ADDI    3u
#define GNO_V84_OP_MULI    4u
#define GNO_V84_OP_MAC     5u
#define GNO_V84_OP_SWAP    6u
#define GNO_V84_OP_LOADI   7u

/* Non-linear barrier opcodes */
#define GNO_V84_OP_XOR     8u
#define GNO_V84_OP_SHR     9u
#define GNO_V84_OP_ANDI    10u
#define GNO_V84_OP_CMOV_NZ 11u

/* Execution modes */
#define GNO_V84_MODE_DIRECT       0u
#define GNO_V84_MODE_V83_WCC      1u  /* v8.3 undirected WCC block-diagonal baseline */
#define GNO_V84_MODE_SCC_TRI      2u  /* v8.4 directed Tarjan SCC block-triangular */
#define GNO_V84_MODE_AUTO         3u  /* v8.4 calibrated SCC cost-model auto-gate */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV84Instr;

/* Integer-scaled cost model weights (compared against direct_work * 1000) */
typedef struct {
    uint32_t w_sq_milli;       /* weight per block-triangular squaring MAC */
    uint32_t w_apply_milli;    /* weight per batch apply MAC */
    uint32_t w_compile_milli;  /* weight per compile/fusion row-element op */
} GnoV84CostParams;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_instr;
    uint32_t iters;
    uint32_t batch_size;
    uint32_t active_dim;        /* total active mutable registers */
    uint32_t n_sccs;            /* directed SCC count (or WCC count in v8.3 mode) */
    uint32_t max_scc_dim;       /* largest SCC dimension */
    uint32_t n_reach_blocks;    /* total reachable (i, j) blocks in condensation DAG */
    uint32_t n_segments;
    uint32_t n_fused_segments;
    uint32_t n_gate_skipped;
    double   compile_us;
    double   exec_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
} GnoV84BenchResult;

void gno_v84_default_cost_params(GnoV84CostParams *params);

int gno_v84_run_loop_bench(
    const GnoV84Instr *body,
    uint32_t n_instr,
    uint32_t iters,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    const GnoV84CostParams *cost_params,
    GnoV84BenchResult *out
);

int gno_v84_run_mixed_ir_bench(
    const GnoV84Instr *prog,
    uint32_t n_instr,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    const GnoV84CostParams *cost_params,
    GnoV84BenchResult *out
);

#endif
