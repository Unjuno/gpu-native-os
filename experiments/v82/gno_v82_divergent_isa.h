#ifndef GNO_V82_DIVERGENT_ISA_H
#define GNO_V82_DIVERGENT_ISA_H

#include <stdint.h>

#define GNO_V82_DIM           64u
#define GNO_V82_CONST_LANE    63u
#define GNO_V82_MAX_BITS      16u  /* Supports trip counts up to 65535 */
#define GNO_V82_MAX_BUCKETS   16u  /* Max unique non-zero T values for BUCKET_UNIQUE */

/* Exact Z / 2^64 Z Affine Ring Opcodes (0..7) */
#define GNO_V82_OP_MOV        0u
#define GNO_V82_OP_ADD        1u
#define GNO_V82_OP_SUB        2u
#define GNO_V82_OP_ADDI       3u
#define GNO_V82_OP_MULI       4u
#define GNO_V82_OP_MAC        5u
#define GNO_V82_OP_SWAP       6u
#define GNO_V82_OP_LOADI      7u

/* Divergent Execution Modes */
#define GNO_V82_MODE_SCALAR_DIV     0u /* Per-context exact T_b elementary scalar */
#define GNO_V82_MODE_SIMT_PRED      1u /* Conventional SIMT warp-predicated T_max passes */
#define GNO_V82_MODE_DYADIC_MASKED  2u /* O(log T_max) dyadic basis + full-batch AVX-512 blend */
#define GNO_V82_MODE_DYADIC_COMPACT 3u /* O(log T_max) dyadic basis + sparse active-context compaction */
#define GNO_V82_MODE_BUCKET_UNIQUE  4u /* Exact unique-T bucketing (1.0 pass/context when |{T}| small) */
#define GNO_V82_MODE_AUTO           5u /* First-principles cost-model selector */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV82Instr;

typedef struct {
    uint32_t dim;
    uint32_t nnz;
    uint32_t active_nnz;
    uint32_t id_rows;
    uint64_t dirty_reg_mask;
    uint32_t row_ptr[GNO_V82_DIM + 1u];
    uint16_t col_idx[GNO_V82_DIM * GNO_V82_DIM];
    uint64_t val[GNO_V82_DIM * GNO_V82_DIM];
    uint64_t dense[GNO_V82_DIM * GNO_V82_DIM] __attribute__((aligned(64)));
} GnoV82FusedBlock;

typedef struct {
    uint32_t density_thresh_permille;  /* default 350 */
    uint32_t compact_thresh_permille;  /* default 650 (compact bit j iff B_j/B <= 0.65) */
    uint32_t bucket_max_unique;        /* default 8 (use BUCKET_UNIQUE iff unique_T <= 8) */
    uint32_t min_mean_t_for_dyadic;    /* default 4 (fallback to scalar if mean_T < 4 & K small) */
    uint32_t delta_rollback;           /* default 1 */
} GnoV82Policy;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_instr;
    uint32_t batch_size;
    uint32_t t_max;
    uint32_t n_unique_t;
    uint32_t n_dyadic_bits;
    uint32_t mat_muls_basis;
    uint32_t dirty_regs;
    double   mean_t;
    double   eff_passes;         /* sum(B_applied) / B */
    double   compile_us;
    double   exec_us;
    double   tx_abort_us;
    double   total_us;
    double   g_eff_ops_per_sec;  /* (sum_b T_b * n_instr) / (total_us * 1e3) */
    uint64_t state_xor_64;
    uint32_t avx512_active;
    uint32_t tx_aborted;
} GnoV82BenchResult;

int gno_v82_run_divergent(
    const GnoV82Instr *prog,
    uint32_t n_instr,
    const uint32_t *trip_counts,
    uint32_t batch_size,
    uint32_t mode,
    const GnoV82Policy *policy,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV82BenchResult *out
);

#endif
