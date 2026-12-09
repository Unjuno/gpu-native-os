#ifndef GNO_V84_CYCLE_MEM_ISA_H
#define GNO_V84_CYCLE_MEM_ISA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V84_DIM            64u
#define GNO_V84_CONST_LANE     63u
#define GNO_V84_MAX_BLOCKS     32u
#define GNO_V84_MAX_CYCLE_LEN   8u
#define GNO_V84_MAX_POWERS     16u
#define GNO_V84_HALT_PC        0xFFFFu
#define GNO_V84_MAX_TX_WRITES  16u
#define GNO_V84_MAX_TX_READS   16u

/* Affine opcodes (0..7): exact Z/2^64Z linear-affine over 64-lane state */
#define GNO_V84_OP_MOV       0u
#define GNO_V84_OP_ADD       1u
#define GNO_V84_OP_SUB       2u
#define GNO_V84_OP_ADDI      3u
#define GNO_V84_OP_MULI      4u
#define GNO_V84_OP_MAC       5u
#define GNO_V84_OP_SWAP      6u
#define GNO_V84_OP_LOADI     7u

/* Non-linear barrier opcodes (8..15) */
#define GNO_V84_OP_XOR       8u
#define GNO_V84_OP_XORI      9u
#define GNO_V84_OP_AND       10u
#define GNO_V84_OP_ANDI      11u
#define GNO_V84_OP_OR        12u
#define GNO_V84_OP_SHLI      13u
#define GNO_V84_OP_SHRI      14u
#define GNO_V84_OP_CMOV_LT   15u

/* Dynamic indirect memory pointer opcodes (16..17) */
#define GNO_V84_OP_LOAD_IND  16u  /* dst = tx_read((reg[src] + imm) & mem_mask) */
#define GNO_V84_OP_STORE_IND 17u  /* tx_write((reg[dst] + imm) & mem_mask, reg[src]) */

/* CFG block terminator kinds */
#define GNO_V84_TERM_HALT        0u
#define GNO_V84_TERM_JUMP        1u
#define GNO_V84_TERM_BRANCH_BIT  2u
#define GNO_V84_TERM_BRANCH_LT   3u
#define GNO_V84_TERM_LOOP_DEC    4u

/* Execution modes */
#define GNO_V84_MODE_SCALAR_CFG_MEM       0u
#define GNO_V84_MODE_SIMT_DIVERGENT_MEM   1u
#define GNO_V84_MODE_CFG_PC_COMPACT_MEM   2u
#define GNO_V84_MODE_CFG_CYCLE_DYADIC_MEM 3u
#define GNO_V84_MODE_AUTO                 4u

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV84Instr;

typedef struct {
    uint32_t instr_offset;
    uint32_t n_instr;
    uint32_t term_kind;
    uint32_t cond_reg;
    uint32_t cond_shift;
    uint32_t target_true;
    uint32_t target_false;
    uint64_t cond_imm;
} GnoV84BlockDesc;

typedef struct {
    uint32_t density_thresh_permille;   /* CSR -> Dense crossover (default 350) */
    uint32_t compact_thresh_permille;   /* Active compaction threshold (default 700) */
    uint32_t min_blk_instr_for_fuse;    /* Min affine segment length to fuse (default 8) */
    uint32_t min_t_for_dyadic;          /* Min max loop count to trigger dyadic cycle collapse (default 4) */
    uint32_t delta_rollback;            /* 1 = dirty-register delta rollback, 0 = full 64-lane */
} GnoV84Policy;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_blocks;
    uint32_t batch_size;
    uint32_t mem_words;
    uint32_t max_steps;
    uint32_t supersteps;
    uint32_t cycle_collapses;
    uint32_t max_cycle_len_collapsed;
    uint32_t dirty_regs;
    uint32_t tx_aborted;
    uint32_t tx_conflicts;
    uint64_t total_block_execs;
    uint64_t total_instr_execs;
    uint64_t total_mem_ops;
    double   compile_us;
    double   exec_us;
    double   tx_commit_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
} GnoV84BenchResult;

int gno_v84_run_cfg_mem(
    const GnoV84Instr *instrs,
    uint32_t n_instrs,
    const GnoV84BlockDesc *blocks,
    uint32_t n_blocks,
    const uint32_t *init_pc,
    const uint32_t *init_loop_cnt,
    uint32_t batch_size,
    uint32_t mem_words,
    uint32_t max_steps,
    uint32_t mode,
    const GnoV84Policy *policy,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV84BenchResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_V84_CYCLE_MEM_ISA_H */
