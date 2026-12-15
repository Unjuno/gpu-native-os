#ifndef GNO_V98_SLIMPLAN_TRIPBUCKET_H
#define GNO_V98_SLIMPLAN_TRIPBUCKET_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V98_DIM              64u
#define GNO_V98_CONST_LANE       63u
#define GNO_V98_MAX_BLOCKS       32u
#define GNO_V98_MAX_CYCLE_LEN     8u
#define GNO_V98_MAX_POWERS       16u
#define GNO_V98_MAX_DIRECT_POW    4u
#define GNO_V98_HALT_PC          0xFFFFu
#define GNO_V98_MAX_TX_OPS       16u
#define GNO_V98_MAX_TX_READS     16u
#define GNO_V98_MAX_CACHE_SLOTS  32u

/* Affine opcodes (0..7) */
#define GNO_V98_OP_MOV       0u
#define GNO_V98_OP_ADD       1u
#define GNO_V98_OP_SUB       2u
#define GNO_V98_OP_ADDI      3u
#define GNO_V98_OP_MULI      4u
#define GNO_V98_OP_MAC       5u
#define GNO_V98_OP_SWAP      6u
#define GNO_V98_OP_LOADI     7u

/* Non-linear barrier opcodes (8..15) */
#define GNO_V98_OP_XOR       8u
#define GNO_V98_OP_XORI      9u
#define GNO_V98_OP_AND       10u
#define GNO_V98_OP_ANDI      11u
#define GNO_V98_OP_OR        12u
#define GNO_V98_OP_SHLI      13u
#define GNO_V98_OP_SHRI      14u
#define GNO_V98_OP_CMOV_LT   15u

/* Indirect memory & commutative atomic opcodes (16..19) */
#define GNO_V98_OP_LOAD_IND       16u
#define GNO_V98_OP_STORE_IND      17u
#define GNO_V98_OP_ATOMIC_ADD_IND 18u
#define GNO_V98_OP_ATOMIC_XOR_IND 19u

/* CFG block terminators */
#define GNO_V98_TERM_HALT        0u
#define GNO_V98_TERM_JUMP        1u
#define GNO_V98_TERM_BRANCH_BIT  2u
#define GNO_V98_TERM_BRANCH_LT   3u
#define GNO_V98_TERM_LOOP_DEC    4u

/* Controlled OS Stream Execution Modes (all bit-identical in Z/2^64Z) */
typedef enum {
    GNO_V98_MODE_M0_SCALAR_SERIAL       = 0u, /* Strict serial C scalar reference */
    GNO_V98_MODE_M1_V90_UNIFIED_NOCACHE = 1u, /* v9.0 Unified OCC+SCC (no persistent arena/cache) */
    GNO_V98_MODE_M2_V93_COSTMODEL_JIT   = 2u, /* v9.3 CostModel-JIT + Pre-sized Arena + AVX-512 Tier-0 */
    GNO_V98_MODE_M3_V97_REG4SCC_DIRECT   = 3u, /* v9.7 Reg4SCC + Direct Composite-Power + Zero-Copy Blind */
    GNO_V98_MODE_M4_V98_SLIMPLAN_BUCKET  = 4u  /* v9.8 SlimPlan + TripBucket + Common-Bit Prefix + OccNarrowMask */
} GnoV98Mode;

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV98Instr;

typedef struct {
    uint32_t instr_offset;
    uint32_t n_instr;
    uint32_t term_kind;
    uint32_t cond_reg;
    uint32_t cond_shift;
    uint32_t target_true;
    uint32_t target_false;
    uint64_t cond_imm;
} GnoV98BlockDesc;

/* Descriptor for one installed OS service / program in a catalog */
typedef struct {
    uint32_t prog_id;
    uint32_t prog_version;
    uint32_t block_offset;
    uint32_t n_blocks;
    uint32_t max_steps;
} GnoV98ProgramDesc;

/* One dispatch command in a multi-program OS stream */
typedef struct {
    uint32_t catalog_idx;
    uint32_t batch_size;
    uint32_t seed;
    uint32_t init_pc_offset;
    uint32_t init_lc_offset; /* 0xFFFFFFFFu if none */
} GnoV98DispatchCmd;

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
    /* v9.2 Batch-Conditioned OCC Window policy */
    uint32_t cold_scc_batch_thresh;
    uint32_t init_window_permille;
    uint32_t indep_window_permille;
    /* v9.3 Bilinear (B * K_affine) Cost-Model 2-Tier Lazy JIT Gate */
    uint32_t cold_scc_bk_thresh;
    uint32_t cold_scc_min_b;
    /* v9.4 Component-Decomposed WCC SCC + Sticky-Tier-1 Hot-Patch policy */
    uint32_t wcc_cost_budget_milli;
    uint32_t enable_sticky_tier1_hotpatch;
    /* v9.5 Depth-Aware WCC + Hysteresis Sticky-Tier-1 policy */
    uint32_t wcc_min_depth_milli;
    uint32_t sticky_min_prev_hits;
    /* v9.6 2-Bit Adaptive Churn-Epoch Decay policy */
    uint32_t churn_epoch_thresh;
    uint32_t churn_cool_hits;
    /* v9.7 Direct Composite-Power Collapse + Zero-Copy Blind-Write policy */
    uint32_t direct_pow_min_w;
    uint32_t enable_zerocopy_blind;
    /* v9.8 SlimPlan + Heterogeneous Trip-Bucket + Post-Prefix Narrow OCC Mask policy */
    uint32_t trip_bucket_min_w;
    uint32_t enable_occ_narrow_mask;
} GnoV98Policy;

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
    /* v9.4 Telemetry */
    uint32_t wcc_relaxed_fusions;
    uint32_t sticky_tier1_recompiles;
    uint64_t cycle_power_macs_monolithic;
    uint64_t cycle_power_macs_wcc;
    /* v9.5 Telemetry */
    uint32_t wcc_depth_rejected;
    uint32_t wcc_cycle_unlocked;
    uint32_t sticky_churn_skipped;
    uint64_t scc_inplace_1reg_ops;
    uint64_t scc_tmp_copyback_saved;
    /* v9.6 Telemetry */
    uint64_t scc_inplace_2reg_ops;
    uint32_t churn_epoch_suppressed;
    uint32_t cycle_scc_bits_built;
    uint32_t cycle_scc_bits_skipped;
    /* v9.7 Telemetry */
    uint64_t scc_inplace_1reg_fused_ops;
    uint64_t scc_inplace_3reg_ops;
    uint64_t scc_inplace_4reg_ops;
    uint32_t direct_pow_compiles;
    uint32_t direct_pow_hits;
    uint32_t direct_pow_passes_saved;
    uint32_t cycle_pow_incremental_exts;
    uint64_t zerocopy_blind_elems_saved;
    /* v9.8 Telemetry */
    uint64_t slim_plan_bytes_saved;
    uint32_t trip_bucket_dispatches;
    uint32_t trip_bucket_passes_saved;
    uint32_t common_prefix_collapses;
    uint64_t occ_narrow_elems_saved;
    uint32_t occ_contig_waves;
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
} GnoV98StreamResult;

int gno_v98_run_os_stream(
    const GnoV98Instr *all_instrs,
    uint32_t n_all_instrs,
    const GnoV98BlockDesc *all_blocks,
    uint32_t n_all_blocks,
    const GnoV98ProgramDesc *programs,
    uint32_t n_programs,
    const GnoV98DispatchCmd *cmds,
    uint32_t n_cmds,
    const uint32_t *stream_init_pc,
    const uint32_t *stream_init_lc,
    uint32_t mem_words,
    uint32_t mem_seed,
    uint32_t mode,
    const GnoV98Policy *policy,
    GnoV98StreamResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_V98_SLIMPLAN_TRIPBUCKET_H */
