#ifndef GNO_V90_UNIFIED_OCC_SCC_H
#define GNO_V90_UNIFIED_OCC_SCC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V90_DIM            64u
#define GNO_V90_CONST_LANE     63u
#define GNO_V90_MAX_BLOCKS     32u
#define GNO_V90_MAX_CYCLE_LEN   8u
#define GNO_V90_MAX_POWERS     16u
#define GNO_V90_HALT_PC        0xFFFFu
#define GNO_V90_MAX_TX_OPS     16u
#define GNO_V90_MAX_TX_READS   16u

/* Affine opcodes (0..7): exact Z/2^64Z linear-affine over 64-lane state */
#define GNO_V90_OP_MOV       0u
#define GNO_V90_OP_ADD       1u
#define GNO_V90_OP_SUB       2u
#define GNO_V90_OP_ADDI      3u
#define GNO_V90_OP_MULI      4u
#define GNO_V90_OP_MAC       5u
#define GNO_V90_OP_SWAP      6u
#define GNO_V90_OP_LOADI     7u

/* Non-linear barrier opcodes (8..15) */
#define GNO_V90_OP_XOR       8u
#define GNO_V90_OP_XORI      9u
#define GNO_V90_OP_AND       10u
#define GNO_V90_OP_ANDI      11u
#define GNO_V90_OP_OR        12u
#define GNO_V90_OP_SHLI      13u
#define GNO_V90_OP_SHRI      14u
#define GNO_V90_OP_CMOV_LT   15u

/* Dynamic indirect memory pointer & commutative atomic opcodes (16..19) */
#define GNO_V90_OP_LOAD_IND       16u  /* dst = tx_read((reg[src] + imm) & mem_mask) */
#define GNO_V90_OP_STORE_IND      17u  /* tx_store((reg[dst] + imm) & mem_mask, reg[src]) */
#define GNO_V90_OP_ATOMIC_ADD_IND 18u  /* mem[(reg[dst] + imm) & mem_mask] += reg[src] (mod 2^64) */
#define GNO_V90_OP_ATOMIC_XOR_IND 19u  /* mem[(reg[dst] + imm) & mem_mask] ^= reg[src] */

/* CFG block terminator kinds */
#define GNO_V90_TERM_HALT        0u
#define GNO_V90_TERM_JUMP        1u
#define GNO_V90_TERM_BRANCH_BIT  2u
#define GNO_V90_TERM_BRANCH_LT   3u
#define GNO_V90_TERM_LOOP_DEC    4u

/* Execution modes (all produce bit-identical strict-serial 0..B-1 final state) */
#define GNO_V90_MODE_SCALAR_SERIAL   0u  /* Strict serial C scalar baseline */
#define GNO_V90_MODE_OCC_FIXED_FULL  1u  /* Naive fixed W=rem prefix-commit waves */
#define GNO_V90_MODE_OCC_PREFIX_V85  2u  /* v8.5 SOTA: Phase-0 hoist + AIMD prefix-commit + serial fallback */
#define GNO_V90_MODE_OCC_INDEP_V86   3u  /* v8.6 baseline: global taint + monolithic Mat64 + OOO indep-set */
#define GNO_V90_MODE_UNIFIED_V90     4u  /* v9.0: Active-Subspace SCC + Gather-Amp Dispatch + Flow Taint + OOO */
#define GNO_V90_MODE_AUTO            5u  /* Automatic selector */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV90Instr;

typedef struct {
    uint32_t instr_offset;
    uint32_t n_instr;
    uint32_t term_kind;
    uint32_t cond_reg;
    uint32_t cond_shift;
    uint32_t target_true;
    uint32_t target_false;
    uint64_t cond_imm;
} GnoV90BlockDesc;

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
    uint32_t enable_blind_fastpath;     /* 1 = Single-wave fast path when CFG has 0 LOAD_IND ops */
    uint32_t enable_scc_ir;             /* 1 = Active-subspace Tarjan SCC block-triangular IR (v9.0) */
    uint32_t max_gather_amp_milli;      /* Gather-amp threshold rho_max*1000 for fused vs staged (default 2500) */
    uint32_t enable_flow_taint;         /* 1 = Flow-sensitive kill-aware backward-mem_reachable taint (v9.0) */
} GnoV90Policy;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_blocks;
    uint32_t batch_size;
    uint32_t mem_words;
    uint32_t max_steps;
    uint32_t addr_load_tainted_v86;     /* 1 if v8.6 global flow-insensitive taint flagged taint */
    uint32_t addr_load_tainted_v90;     /* 1 if v9.0 flow-sensitive backward-mem_reachable taint flagged taint */
    uint32_t addr_load_tainted;         /* Effective taint flag used for dispatch */
    uint32_t used_indep_set;            /* 1 if OOO independent-set commit path executed */
    uint32_t used_blind_fastpath;       /* 1 if single-wave blind-write/commutative-atomic path executed */
    uint32_t scc_fused_applies;         /* Count of fused indexed SCC kernel dispatches (rho <= rho_max) */
    uint32_t scc_staged_applies;        /* Count of vectorized S_sub staged SCC dispatches (rho > rho_max) */
    uint32_t max_gather_amp_milli_seen; /* Max reachability gather-amplification ratio*1000 observed */
    uint32_t max_scc_active_dim;        /* Max active-subspace dimension across compiled SCC plans */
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
} GnoV90BenchResult;

int gno_v90_run_unified_occ_scc(
    const GnoV90Instr *instrs,
    uint32_t n_instrs,
    const GnoV90BlockDesc *blocks,
    uint32_t n_blocks,
    const uint32_t *init_pc,
    const uint32_t *init_loop_cnt,
    uint32_t batch_size,
    uint32_t mem_words,
    uint32_t max_steps,
    uint32_t mode,
    const GnoV90Policy *policy,
    uint32_t seed,
    GnoV90BenchResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_V90_UNIFIED_OCC_SCC_H */
