#ifndef GNO_V93_COSTMODEL_JIT_H
#define GNO_V93_COSTMODEL_JIT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V93_DIM             64u
#define GNO_V93_CONST_LANE      63u
#define GNO_V93_MAX_BLOCKS      32u
#define GNO_V93_MAX_CYCLE_LEN    8u
#define GNO_V93_MAX_POWERS      16u
#define GNO_V93_HALT_PC         0xFFFFu
#define GNO_V93_MAX_TX_OPS      16u
#define GNO_V93_MAX_TX_READS    16u
#define GNO_V93_MAX_CACHE_SLOTS 32u

/* Affine opcodes (0..7) */
#define GNO_V93_OP_MOV       0u
#define GNO_V93_OP_ADD       1u
#define GNO_V93_OP_SUB       2u
#define GNO_V93_OP_ADDI      3u
#define GNO_V93_OP_MULI      4u
#define GNO_V93_OP_MAC       5u
#define GNO_V93_OP_SWAP      6u
#define GNO_V93_OP_LOADI     7u

/* Non-linear barrier opcodes (8..15) */
#define GNO_V93_OP_XOR       8u
#define GNO_V93_OP_XORI      9u
#define GNO_V93_OP_AND       10u
#define GNO_V93_OP_ANDI      11u
#define GNO_V93_OP_OR        12u
#define GNO_V93_OP_SHLI      13u
#define GNO_V93_OP_SHRI      14u
#define GNO_V93_OP_CMOV_LT   15u

/* Indirect memory & commutative atomic opcodes (16..19) */
#define GNO_V93_OP_LOAD_IND       16u
#define GNO_V93_OP_STORE_IND      17u
#define GNO_V93_OP_ATOMIC_ADD_IND 18u
#define GNO_V93_OP_ATOMIC_XOR_IND 19u

/* CFG block terminators */
#define GNO_V93_TERM_HALT        0u
#define GNO_V93_TERM_JUMP        1u
#define GNO_V93_TERM_BRANCH_BIT  2u
#define GNO_V93_TERM_BRANCH_LT   3u
#define GNO_V93_TERM_LOOP_DEC    4u

/* Controlled OS Stream Execution Modes (all bit-identical in Z/2^64Z) */
#define GNO_V93_MODE_M0_SCALAR_SERIAL     0u /* Strict serial C scalar reference */
#define GNO_V93_MODE_M1_V86_COLD_NOCACHE  1u /* v8.6 baseline: cold compile + global taint + Mat64 + per-dispatch alloc */
#define GNO_V93_MODE_M2_V91_EAGER_L1L2    2u /* v9.1 baseline: eager L1/L2 + incremental WaveArena + fixed OCC windows */
#define GNO_V93_MODE_M3_V92_FIXED_B_LAZY  3u /* v9.2 baseline: fixed-B lazy tiered JIT (B < 512) + incremental WaveArena */
#define GNO_V93_MODE_M4_V93_COSTMODEL_JIT 4u /* v9.3 full: (B*K_affine) cost-model JIT + max_B WaveArena + AVX-512 SoA Tier-0 */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV93Instr;

typedef struct {
    uint32_t instr_offset;
    uint32_t n_instr;
    uint32_t term_kind;
    uint32_t cond_reg;
    uint32_t cond_shift;
    uint32_t target_true;
    uint32_t target_false;
    uint64_t cond_imm;
} GnoV93BlockDesc;

/* Descriptor for one installed OS service / program in a catalog */
typedef struct {
    uint32_t prog_id;
    uint32_t prog_version;
    uint32_t block_offset;
    uint32_t n_blocks;
    uint32_t max_steps;
} GnoV93ProgramDesc;

/* One dispatch command in a multi-program OS stream */
typedef struct {
    uint32_t catalog_idx;
    uint32_t batch_size;
    uint32_t seed;
    uint32_t init_pc_offset;
    uint32_t init_lc_offset; /* 0xFFFFFFFFu if none */
} GnoV93DispatchCmd;

typedef struct {
    uint32_t density_thresh_permille;
    uint32_t min_blk_instr_for_fuse;
    uint32_t min_t_for_dyadic;
    uint32_t init_window;
    uint32_t min_window;
    uint32_t headroom_permille;
    uint32_t grow_permille;
    uint32_t serial_fallback_thresh;
    uint32_t enable_prefix_hoist;
    uint32_t indep_init_window;
    uint32_t indep_shrink_permille;
    uint32_t enable_blind_fastpath;
    uint32_t max_gather_amp_milli;
    /* v9.1 Persistent L1/L2 Plan Cache policy */
    uint32_t l1_cap;
    uint32_t l2_cap;
    uint32_t promote_hits;
    /* v9.2 Fixed-B Lazy Tiered JIT + Batch-Conditioned OCC Window policy */
    uint32_t cold_scc_batch_thresh;  /* M3 v9.2 parity: B >= thresh compiles directly to Tier-1 (default 512) */
    uint32_t init_window_permille;   /* Batch-proportional prefix OCC window (default 500) */
    uint32_t indep_window_permille;  /* Batch-proportional indep-set OCC window (default 1000) */
    /* v9.3 Bilinear (B * K_affine) Cost-Model 2-Tier Lazy JIT Gate */
    uint32_t cold_scc_bk_thresh;     /* M4: B * K_affine >= thresh -> Tier-1 (default 2048) */
    uint32_t cold_scc_min_b;         /* M4: minimum B to allow direct/hit Tier-1 (default 64) */
} GnoV93Policy;

typedef struct {
    uint32_t mode;
    uint32_t n_dispatches;
    uint32_t mem_words;
    uint32_t l1_hits;
    uint32_t l2_hits;
    uint32_t cache_misses;
    uint32_t version_invalidations;
    uint32_t workspace_allocs;
    uint32_t tier0_compiles;
    uint32_t tier1_upgrades;
    uint32_t tier1_direct_compiles;
    uint32_t total_waves;
    uint32_t total_ooo_commits;
    uint32_t total_scc_fused;
    uint32_t total_scc_staged;
    uint64_t total_tx_committed;
    uint64_t total_aborts;
    uint64_t total_instr_execs;
    double   compile_us;
    double   exec_us;
    double   commit_us;
    double   total_us;
    double   m_tx_per_sec;
    uint64_t stream_xor_64;
    uint64_t final_mem_xor_64;
    uint32_t avx512_active;
} GnoV93StreamResult;

int gno_v93_run_os_stream(
    const GnoV93Instr *all_instrs,
    uint32_t n_all_instrs,
    const GnoV93BlockDesc *all_blocks,
    uint32_t n_all_blocks,
    const GnoV93ProgramDesc *programs,
    uint32_t n_programs,
    const GnoV93DispatchCmd *cmds,
    uint32_t n_cmds,
    const uint32_t *stream_init_pc,
    const uint32_t *stream_init_lc,
    uint32_t mem_words,
    uint32_t mem_seed,
    uint32_t mode,
    const GnoV93Policy *policy,
    GnoV93StreamResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_V93_COSTMODEL_JIT_H */
