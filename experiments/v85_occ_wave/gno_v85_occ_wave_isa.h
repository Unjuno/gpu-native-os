#ifndef GNO_V85_OCC_WAVE_ISA_H
#define GNO_V85_OCC_WAVE_ISA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V85_DIM            64u
#define GNO_V85_CONST_LANE     63u
#define GNO_V85_MAX_BLOCKS     32u
#define GNO_V85_MAX_CYCLE_LEN   8u
#define GNO_V85_MAX_POWERS     16u
#define GNO_V85_HALT_PC        0xFFFFu
#define GNO_V85_MAX_TX_WRITES  16u
#define GNO_V85_MAX_TX_READS   16u

/* Affine opcodes (0..7): exact Z/2^64Z linear-affine over 64-lane state */
#define GNO_V85_OP_MOV       0u
#define GNO_V85_OP_ADD       1u
#define GNO_V85_OP_SUB       2u
#define GNO_V85_OP_ADDI      3u
#define GNO_V85_OP_MULI      4u
#define GNO_V85_OP_MAC       5u
#define GNO_V85_OP_SWAP      6u
#define GNO_V85_OP_LOADI     7u

/* Non-linear barrier opcodes (8..15) */
#define GNO_V85_OP_XOR       8u
#define GNO_V85_OP_XORI      9u
#define GNO_V85_OP_AND       10u
#define GNO_V85_OP_ANDI      11u
#define GNO_V85_OP_OR        12u
#define GNO_V85_OP_SHLI      13u
#define GNO_V85_OP_SHRI      14u
#define GNO_V85_OP_CMOV_LT   15u

/* Dynamic indirect memory pointer opcodes (16..17) */
#define GNO_V85_OP_LOAD_IND  16u  /* dst = tx_read((reg[src] + imm) & mem_mask) */
#define GNO_V85_OP_STORE_IND 17u  /* tx_write((reg[dst] + imm) & mem_mask, reg[src]) */

/* CFG block terminator kinds */
#define GNO_V85_TERM_HALT        0u
#define GNO_V85_TERM_JUMP        1u
#define GNO_V85_TERM_BRANCH_BIT  2u
#define GNO_V85_TERM_BRANCH_LT   3u
#define GNO_V85_TERM_LOOP_DEC    4u

/* Execution modes (all produce bit-identical strict-serial 0..B-1 final state) */
#define GNO_V85_MODE_SCALAR_SERIAL      0u  /* Strict serial C scalar baseline */
#define GNO_V85_MODE_SIMT_FIXED_WAVE    1u  /* Naive full-batch SIMT speculative waves */
#define GNO_V85_MODE_OCC_FIXED_FULL     2u  /* Tensor-ISA with naive fixed W=rem full-batch waves */
#define GNO_V85_MODE_OCC_ADAPTIVE_WAVE  3u  /* Phase-0 prefix hoisting + adaptive window + zero-rollback scratchpad */
#define GNO_V85_MODE_AUTO               4u  /* Automatic selector */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV85Instr;

typedef struct {
    uint32_t instr_offset;
    uint32_t n_instr;
    uint32_t term_kind;
    uint32_t cond_reg;
    uint32_t cond_shift;
    uint32_t target_true;
    uint32_t target_false;
    uint64_t cond_imm;
} GnoV85BlockDesc;

typedef struct {
    uint32_t density_thresh_permille;   /* CSR -> Dense crossover (default 350) */
    uint32_t compact_thresh_permille;   /* Active compaction threshold (default 700) */
    uint32_t min_blk_instr_for_fuse;    /* Min affine segment length to fuse (default 8) */
    uint32_t min_t_for_dyadic;          /* Min max loop count for dyadic cycle collapse (default 2) */
    uint32_t init_window;               /* Initial speculative wave window W0 (default 128) */
    uint32_t min_window;                /* Minimum adaptive wave window (default 16) */
    uint32_t headroom_permille;         /* Target window = commit_count * headroom / 1000 (default 1500) */
    uint32_t grow_permille;             /* Window growth factor on 100% commit wave (default 2000) */
    uint32_t serial_fallback_thresh;    /* Switch to direct serial if commit_cnt < thresh twice (default 12, 0=off) */
    uint32_t enable_prefix_hoist;       /* 1 = Phase-0 pre-memory pure-register prefix hoisting, 0 = off */
} GnoV85Policy;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_blocks;
    uint32_t batch_size;
    uint32_t mem_words;
    uint32_t max_steps;
    uint32_t waves;
    uint32_t supersteps;
    uint32_t cycle_collapses;
    uint32_t max_cycle_len_collapsed;
    uint32_t committed_tx;
    uint32_t serial_fallback_tx;        /* Contexts finished via contention-triggered serial fallback */
    uint64_t total_spec_execs;          /* Total speculative context executions across waves */
    uint64_t total_raw_aborts;          /* Speculative executions discarded after RAW prefix stop */
    uint64_t total_instr_execs;
    uint64_t total_mem_ops;
    double   recompute_ratio;           /* (total_spec_execs - batch_size) / batch_size */
    double   avg_window_size;
    double   compile_us;
    double   phase0_us;
    double   exec_us;
    double   commit_us;
    double   total_us;
    double   m_committed_tx_per_sec;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
} GnoV85BenchResult;

int gno_v85_run_occ_wave(
    const GnoV85Instr *instrs,
    uint32_t n_instrs,
    const GnoV85BlockDesc *blocks,
    uint32_t n_blocks,
    const uint32_t *init_pc,
    const uint32_t *init_loop_cnt,
    uint32_t batch_size,
    uint32_t mem_words,
    uint32_t max_steps,
    uint32_t mode,
    const GnoV85Policy *policy,
    uint32_t seed,
    GnoV85BenchResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_V85_OCC_WAVE_ISA_H */
