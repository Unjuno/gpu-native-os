#ifndef GNO_V87_PATH_TAINT_CVAR_ISA_H
#define GNO_V87_PATH_TAINT_CVAR_ISA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V87_DIM            64u
#define GNO_V87_CONST_LANE     63u
#define GNO_V87_MAX_BLOCKS     32u
#define GNO_V87_MAX_CYCLE_LEN   8u
#define GNO_V87_MAX_POWERS     16u
#define GNO_V87_HALT_PC        0xFFFFu
#define GNO_V87_MAX_TX_OPS     16u
#define GNO_V87_MAX_TX_READS   16u

/* Affine opcodes (0..7): exact Z/2^64Z linear-affine over 64-lane state */
#define GNO_V87_OP_MOV       0u
#define GNO_V87_OP_ADD       1u
#define GNO_V87_OP_SUB       2u
#define GNO_V87_OP_ADDI      3u
#define GNO_V87_OP_MULI      4u
#define GNO_V87_OP_MAC       5u
#define GNO_V87_OP_SWAP      6u
#define GNO_V87_OP_LOADI     7u

/* Non-linear barrier opcodes (8..15) */
#define GNO_V87_OP_XOR       8u
#define GNO_V87_OP_XORI      9u
#define GNO_V87_OP_AND       10u
#define GNO_V87_OP_ANDI      11u
#define GNO_V87_OP_OR        12u
#define GNO_V87_OP_SHLI      13u
#define GNO_V87_OP_SHRI      14u
#define GNO_V87_OP_CMOV_LT   15u

/* Dynamic indirect memory, 4 commutative atomics & lock-free CAS opcodes (16..22) */
#define GNO_V87_OP_LOAD_IND       16u  /* dst = tx_read((reg[src] + imm) & mem_mask) */
#define GNO_V87_OP_STORE_IND      17u  /* tx_store((reg[dst] + imm) & mem_mask, reg[src]) */
#define GNO_V87_OP_ATOMIC_ADD_IND 18u  /* mem[(reg[dst] + imm) & mem_mask] += reg[src] (mod 2^64) */
#define GNO_V87_OP_ATOMIC_XOR_IND 19u  /* mem[(reg[dst] + imm) & mem_mask] ^= reg[src] */
#define GNO_V87_OP_ATOMIC_MIN_IND 20u  /* mem[(reg[dst] + imm) & mem_mask] = min_u64(mem[...], reg[src]) */
#define GNO_V87_OP_ATOMIC_MAX_IND 21u  /* mem[(reg[dst] + imm) & mem_mask] = max_u64(mem[...], reg[src]) */
#define GNO_V87_OP_CAS_IND        22u  /* old=mem[addr]; if(old==reg[src]) mem[addr]=reg[(src+1)&63]; reg[src]=old */

/* CFG block terminator kinds */
#define GNO_V87_TERM_HALT        0u
#define GNO_V87_TERM_JUMP        1u
#define GNO_V87_TERM_BRANCH_BIT  2u
#define GNO_V87_TERM_BRANCH_LT   3u
#define GNO_V87_TERM_LOOP_DEC    4u

/* Execution modes (all 6 produce bit-identical strict-serial 0..B-1 final state) */
#define GNO_V87_MODE_SCALAR_SERIAL     0u  /* Strict serial C scalar baseline */
#define GNO_V87_MODE_OCC_FIXED_FULL    1u  /* Naive fixed W=rem prefix-commit waves */
#define GNO_V87_MODE_OCC_PREFIX_V85    2u  /* v8.5: Phase-0 hoist + AIMD prefix-commit + serial fallback */
#define GNO_V87_MODE_OCC_INDEP_V86     3u  /* v8.6: Flow-insensitive static taint OOO indep-set (prefix fallback if tainted) */
#define GNO_V87_MODE_OCC_PATH_TAINT    4u  /* v8.7: Reachability-refined static + per-context dynamic path-taint OOO commit */
#define GNO_V87_MODE_AUTO              5u  /* v8.7: Contention-gated auto selector + path-taint OOO + L1-tiled blind FP */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV87Instr;

typedef struct {
    uint32_t instr_offset;
    uint32_t n_instr;
    uint32_t term_kind;
    uint32_t cond_reg;
    uint32_t cond_shift;
    uint32_t target_true;
    uint32_t target_false;
    uint64_t cond_imm;
} GnoV87BlockDesc;

typedef struct {
    uint32_t density_thresh_permille;   /* CSR -> Dense crossover (default 350) */
    uint32_t min_blk_instr_for_fuse;    /* Min affine segment length to fuse (default 8) */
    uint32_t min_t_for_dyadic;          /* Min max loop count for dyadic cycle collapse (default 2) */
    uint32_t init_window;               /* Initial wave window W0 for prefix mode (default 128) */
    uint32_t min_window;                /* Minimum adaptive wave window (default 16) */
    uint32_t headroom_permille;         /* Target window = commit_cnt * headroom / 1000 (default 1500) */
    uint32_t grow_permille;             /* Window growth factor on high-commit wave (default 2000) */
    uint32_t serial_fallback_thresh;    /* Prefix/indep serial fallback threshold (default 12, 0=off) */
    uint32_t enable_prefix_hoist;       /* 1 = Phase-0 pre-memory pure-register prefix hoisting */
    uint32_t indep_init_window;         /* Initial wave window for independent-set mode (default 512) */
    uint32_t indep_shrink_permille;     /* Shrink indep window if commit_rate < permille (default 400) */
    uint32_t enable_blind_fastpath;     /* 1 = L1-tiled fast path when CFG has 0 LOAD_IND/CAS_IND ops */
    uint32_t enable_path_taint;         /* 1 = Dynamic per-context path-taint OOO commit on tainted CFGs */
    uint32_t direct_serial_mem_thresh;  /* Direct serial gate when has_load && !has_cycle && mem_words <= thresh (default 64) */
} GnoV87Policy;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_blocks;
    uint32_t batch_size;
    uint32_t mem_words;
    uint32_t max_steps;
    uint32_t static_taint_v86;          /* 1 if v8.6 flow-insensitive taint flagged the CFG */
    uint32_t static_taint_refined;      /* 1 if v8.7 reachability-refined taint still requires dynamic tracking */
    uint32_t used_indep_set;            /* 1 if OOO independent-set commit path executed */
    uint32_t used_path_taint;           /* 1 if per-context dynamic taint tracking ran */
    uint32_t used_blind_fastpath;       /* 1 if L1-tiled blind-write/commutative-atomic path executed */
    uint32_t used_direct_serial_gate;   /* 1 if contention gate dispatched directly to scalar_serial */
    uint32_t tainted_barriers_hit;      /* Number of waves stopped early by a tainted aborted context */
    uint32_t waves;
    uint32_t supersteps;
    uint32_t cycle_collapses;
    uint32_t max_cycle_len_collapsed;
    uint32_t committed_tx;
    uint32_t ooo_commits;               /* Contexts committed past at least one earlier aborted context */
    uint32_t serial_fallback_tx;
    uint64_t total_spec_execs;
    uint64_t total_aborts;
    uint64_t total_instr_execs;
    uint64_t total_mem_ops;
    double   recompute_ratio;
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
} GnoV87BenchResult;

int gno_v87_run_path_taint(
    const GnoV87Instr *instrs,
    uint32_t n_instrs,
    const GnoV87BlockDesc *blocks,
    uint32_t n_blocks,
    const uint32_t *init_pc,
    const uint32_t *init_loop_cnt,
    uint32_t batch_size,
    uint32_t mem_words,
    uint32_t max_steps,
    uint32_t mode,
    const GnoV87Policy *policy,
    uint32_t seed,
    GnoV87BenchResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_V87_PATH_TAINT_CVAR_ISA_H */
