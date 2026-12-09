#ifndef GNO_V83_CFG_ISA_H
#define GNO_V83_CFG_ISA_H

#include <stdint.h>

#define GNO_V83_DIM           64u
#define GNO_V83_CONST_LANE    63u
#define GNO_V83_MAX_BLOCKS    16u
#define GNO_V83_MAX_BITS      16u
#define GNO_V83_HALT          0xFFFFu

/* Exact Z / 2^64 Z Affine Opcodes (0..7, fusible into 64x64 matrix) */
#define GNO_V83_OP_MOV        0u
#define GNO_V83_OP_ADD        1u
#define GNO_V83_OP_SUB        2u
#define GNO_V83_OP_ADDI       3u
#define GNO_V83_OP_MULI       4u
#define GNO_V83_OP_MAC        5u
#define GNO_V83_OP_SWAP       6u
#define GNO_V83_OP_LOADI      7u

/* Exact 64-bit Non-Linear Barrier Opcodes (8..15) */
#define GNO_V83_OP_XOR        8u
#define GNO_V83_OP_XORI       9u
#define GNO_V83_OP_AND        10u
#define GNO_V83_OP_ANDI       11u
#define GNO_V83_OP_OR         12u
#define GNO_V83_OP_SHLI       13u
#define GNO_V83_OP_SHRI       14u
#define GNO_V83_OP_CMOV_LT    15u

/* CFG Basic-Block Terminator Kinds */
#define GNO_V83_TERM_HALT       0u /* Halt execution (pc = HALT) */
#define GNO_V83_TERM_JUMP       1u /* Unconditional jump to target_true */
#define GNO_V83_TERM_BRANCH_BIT 2u /* if ((reg[cond_reg] >> cond_shift) & 1) target_true else target_false */
#define GNO_V83_TERM_BRANCH_LT  3u /* if (reg[cond_reg] < cond_imm) target_true else target_false */
#define GNO_V83_TERM_LOOP_DEC   4u /* if (reg[cond_reg] > 1) { reg[cond_reg]--; target_true } else { reg[cond_reg]=0; target_false } */

/* Execution Modes */
#define GNO_V83_MODE_SCALAR_CFG     0u /* Per-context exact scalar CFG interpreter */
#define GNO_V83_MODE_SIMT_DIVERGENT 1u /* Conventional SIMT lockstep predicated CFG (models warp divergence) */
#define GNO_V83_MODE_CFG_PC_COMPACT 2u /* Dynamic PC-bucket stream compaction + fused affine/non-linear blocks */
#define GNO_V83_MODE_CFG_DYADIC     3u /* PC-bucket compaction + O(log T) dyadic self-loop collapsing */
#define GNO_V83_MODE_AUTO           4u /* Cost-model selector */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV83Instr;

typedef struct {
    uint32_t instr_offset;
    uint32_t n_instr;
    uint32_t term_kind;
    uint32_t cond_reg;
    uint32_t cond_shift;
    uint32_t target_true;
    uint32_t target_false;
    uint64_t cond_imm;
} GnoV83BlockDesc;

typedef struct {
    uint32_t density_thresh_permille;  /* default 350 */
    uint32_t compact_thresh_permille;  /* default 700 (dyadic bit compaction threshold) */
    uint32_t min_blk_instr_for_fuse;   /* default 8 (fuse affine segment iff len >= min) */
    uint32_t min_t_for_dyadic;         /* default 4 (collapse self-loop iff max_T >= min) */
    uint32_t delta_rollback;           /* default 1 */
} GnoV83Policy;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_blocks;
    uint32_t batch_size;
    uint32_t max_steps;
    uint32_t supersteps;
    uint32_t dyadic_collapses;
    uint32_t dirty_regs;
    uint64_t total_block_execs;  /* sum of logical basic-block executions across all contexts */
    uint64_t total_instr_execs;  /* sum of logical instructions executed across all contexts */
    double   compile_us;
    double   exec_us;
    double   tx_abort_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
    uint32_t tx_aborted;
} GnoV83BenchResult;

int gno_v83_run_cfg(
    const GnoV83Instr *all_instrs,
    uint32_t total_instrs,
    const GnoV83BlockDesc *blocks,
    uint32_t n_blocks,
    const uint32_t *init_pc,
    const uint32_t *init_loop_cnt,  /* optional: if non-NULL, overrides reg[0] per context */
    uint32_t batch_size,
    uint32_t max_steps,
    uint32_t mode,
    const GnoV83Policy *policy,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV83BenchResult *out
);

#endif
