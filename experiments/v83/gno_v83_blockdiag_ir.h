#ifndef GNO_V83_BLOCKDIAG_IR_H
#define GNO_V83_BLOCKDIAG_IR_H

#include <stdint.h>

#define GNO_V83_DIM        64u
#define GNO_V83_CONST_LANE 63u

/* Exact Z/2^64Z linear/affine opcodes */
#define GNO_V83_OP_MOV     0u
#define GNO_V83_OP_ADD     1u
#define GNO_V83_OP_SUB     2u
#define GNO_V83_OP_ADDI    3u
#define GNO_V83_OP_MULI    4u
#define GNO_V83_OP_MAC     5u
#define GNO_V83_OP_SWAP    6u
#define GNO_V83_OP_LOADI   7u

/* Non-linear barrier opcodes */
#define GNO_V83_OP_XOR     8u
#define GNO_V83_OP_SHR     9u
#define GNO_V83_OP_ANDI    10u
#define GNO_V83_OP_CMOV_NZ 11u

/* Execution modes */
#define GNO_V83_MODE_DIRECT       0u
#define GNO_V83_MODE_V82_SUBBLOCK 1u  /* v8.2 monolithic single-subspace baseline */
#define GNO_V83_MODE_BLOCKDIAG    2u  /* v8.3 WCC block-diagonal decomposition */
#define GNO_V83_MODE_AUTO         3u  /* v8.3 block-aware cost model + bitmask gate */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV83Instr;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_instr;
    uint32_t iters;
    uint32_t batch_size;
    uint32_t active_dim;        /* total active mutable registers across all blocks */
    uint32_t n_blocks;          /* WCC decoupled block count (1..63) */
    uint32_t max_block_dim;     /* largest decoupled component dimension */
    uint32_t n_segments;
    uint32_t n_fused_segments;
    uint32_t n_gate_skipped;
    double   compile_us;
    double   exec_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
} GnoV83BenchResult;

int gno_v83_run_loop_bench(
    const GnoV83Instr *body,
    uint32_t n_instr,
    uint32_t iters,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV83BenchResult *out
);

int gno_v83_run_mixed_ir_bench(
    const GnoV83Instr *prog,
    uint32_t n_instr,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV83BenchResult *out
);

#endif
