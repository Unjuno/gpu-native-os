#ifndef GNO_V81_HYBRID_ISA_H
#define GNO_V81_HYBRID_ISA_H

#include <stdint.h>

/* Exact Z / 2^64 Z Homogeneous Register-State Vector:
 *   s[0 .. D-2] = 63 general-purpose 64-bit OS task registers
 *   s[D-1]      = 1ULL (homogeneous affine constant lane; invariant across all ops)
 */
#define GNO_V81_DIM          64u
#define GNO_V81_CONST_LANE   63u
#define GNO_V81_MAX_SEGMENTS 256u

/* Affine / Linear Ring Opcodes over Z / 2^64 Z (0..7) — Algebraically Fusible */
#define GNO_V81_OP_MOV       0u  /* r[dst] = r[src] */
#define GNO_V81_OP_ADD       1u  /* r[dst] = r[dst] + r[src] */
#define GNO_V81_OP_SUB       2u  /* r[dst] = r[dst] - r[src] */
#define GNO_V81_OP_ADDI      3u  /* r[dst] = r[dst] + imm */
#define GNO_V81_OP_MULI      4u  /* r[dst] = r[dst] * imm */
#define GNO_V81_OP_MAC       5u  /* r[dst] = r[dst] + imm * r[src] */
#define GNO_V81_OP_SWAP      6u  /* swap(r[dst], r[src]) */
#define GNO_V81_OP_LOADI     7u  /* r[dst] = imm */

/* Non-Linear Bitwise & Branchless-Predicated Opcodes (8..15) — SIMD Barrier Ops */
#define GNO_V81_OP_XOR       8u  /* r[dst] = r[dst] ^ r[src] */
#define GNO_V81_OP_XORI      9u  /* r[dst] = r[dst] ^ imm */
#define GNO_V81_OP_AND       10u /* r[dst] = r[dst] & r[src] */
#define GNO_V81_OP_ANDI      11u /* r[dst] = r[dst] & imm */
#define GNO_V81_OP_OR        12u /* r[dst] = r[dst] | r[src] */
#define GNO_V81_OP_SHLI      13u /* r[dst] = r[dst] << (imm & 63) */
#define GNO_V81_OP_SHRI      14u /* r[dst] = r[dst] >> (imm & 63) */
#define GNO_V81_OP_CMOV_LT   15u /* r[dst] = (r[dst] < r[src]) ? imm : r[dst] (unsigned) */

/* Execution Granularity Modes */
#define GNO_V81_EXEC_SCALAR      0u /* Level 0: Elementary-SoA step-by-step */
#define GNO_V81_EXEC_SPARSE_CSR  1u /* Level 1: 16-wide Sparse-CSR SIMD */
#define GNO_V81_EXEC_DENSE_SIMD  2u /* Level 2: 8x16 Register-Blocked Dense AVX-512DQ GEMM */
#define GNO_V81_EXEC_AUTO        3u /* Cost-Model 4-Tier Auto Selector (incl. M^T powering) */
#define GNO_V81_EXEC_V80_COMPAT  4u /* v8.0 Baseline: scalar fuse + 4x8 Dense / 8-wide CSR / full snap */

/* Powering policy flags */
#define GNO_V81_POW_OFF          0u /* Always execute loop_iters times sequentially */
#define GNO_V81_POW_FORCE        1u /* Always compute M^T via binary exponentiation (pure affine) */
#define GNO_V81_POW_AUTO         2u /* Cost-model gated M^T exponentiation */

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV81Instr;

typedef struct {
    uint32_t dim;
    uint32_t nnz;
    uint32_t active_nnz;
    uint32_t id_rows;
    uint64_t dirty_reg_mask; /* bit r set iff row r != e_r */
    uint32_t row_ptr[GNO_V81_DIM + 1u];
    uint16_t col_idx[GNO_V81_DIM * GNO_V81_DIM];
    uint64_t val[GNO_V81_DIM * GNO_V81_DIM];
    uint64_t dense[GNO_V81_DIM * GNO_V81_DIM] __attribute__((aligned(64)));
} GnoV81FusedBlock;

typedef struct {
    uint32_t density_thresh_permille; /* default 350 */
    uint32_t fillin_bias;             /* default 16 */
    uint32_t pow_mode;                /* GNO_V81_POW_AUTO (2) */
    uint32_t pow_min_iters;           /* default 4 */
    uint32_t delta_rollback;          /* 1 = dirty-reg-mask delta snapshot, 0 = full snapshot */
} GnoV81Policy;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;      /* Dominant/first affine segment selected mode */
    uint32_t n_instr;
    uint32_t loop_iters;
    uint32_t batch_size;
    uint32_t n_affine_segments;
    uint32_t n_nonlin_ops;
    uint32_t used_matrix_pow;    /* 1 if M^T binary exponentiation was used */
    uint32_t mat_pow_muls;       /* Number of 64x64 modular matmuls performed for M^T */
    uint32_t nnz;                /* Final/dominant segment nnz */
    uint32_t dirty_regs;         /* Popcount of dirty registers snapshotted */
    double   density;
    double   compile_us;         /* Includes segment fusion + M^T exponentiation */
    double   exec_us;
    double   tx_abort_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
    uint32_t tx_aborted;
} GnoV81BenchResult;

void gno_v81_fuse_block_vec(const GnoV81Instr *prog, uint32_t n_instr, GnoV81FusedBlock *out);
void gno_v81_fuse_block_scalar(const GnoV81Instr *prog, uint32_t n_instr, GnoV81FusedBlock *out);
void gno_v81_matpow_mod64(const GnoV81FusedBlock *in_blk, uint32_t exponent, GnoV81FusedBlock *out_blk, uint32_t *out_muls);

int gno_v81_run_bench(
    const GnoV81Instr *prog,
    uint32_t n_instr,
    uint32_t loop_iters,
    uint32_t batch_size,
    uint32_t mode,
    const GnoV81Policy *policy,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV81BenchResult *out
);

#endif
