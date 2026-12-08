#ifndef GNO_V82_SUBBLOCK_IR_H
#define GNO_V82_SUBBLOCK_IR_H

#include <stdint.h>

#define GNO_V82_DIM        64u
#define GNO_V82_CONST_LANE 63u

/* Exact Z/2^64Z linear/affine opcodes */
#define GNO_V82_OP_MOV     0u
#define GNO_V82_OP_ADD     1u
#define GNO_V82_OP_SUB     2u
#define GNO_V82_OP_ADDI    3u
#define GNO_V82_OP_MULI    4u
#define GNO_V82_OP_MAC     5u
#define GNO_V82_OP_SWAP    6u
#define GNO_V82_OP_LOADI   7u

/* Non-linear barrier opcodes */
#define GNO_V82_OP_XOR     8u
#define GNO_V82_OP_SHR     9u
#define GNO_V82_OP_ANDI    10u
#define GNO_V82_OP_CMOV_NZ 11u

/* Execution modes */
#define GNO_V82_MODE_DIRECT        0u
#define GNO_V82_MODE_FULL64_MATPOW 1u  /* v8.1 baseline */
#define GNO_V82_MODE_SUBBLOCK      2u  /* v8.2 subspace-compressed matpow/fuse */
#define GNO_V82_MODE_AUTO          3u  /* v8.2 algebraic cost-model + bitmask gate */
#define GNO_V82_MODE_V81_AUTO      4u  /* v8.1 mixed-IR baseline (no pre-fusion gate) */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV82Instr;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_instr;
    uint32_t iters;
    uint32_t batch_size;
    uint32_t active_dim;        /* d = popcount(active_mask), 0..63 */
    uint32_t n_segments;
    uint32_t n_fused_segments;
    uint32_t n_gate_skipped;    /* linear segments skipped by O(K) bitmask gate */
    uint32_t nnz_final;
    double   compile_us;
    double   exec_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
} GnoV82BenchResult;

int gno_v82_run_loop_bench(
    const GnoV82Instr *body,
    uint32_t n_instr,
    uint32_t iters,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV82BenchResult *out
);

int gno_v82_run_mixed_ir_bench(
    const GnoV82Instr *prog,
    uint32_t n_instr,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV82BenchResult *out
);

#endif
