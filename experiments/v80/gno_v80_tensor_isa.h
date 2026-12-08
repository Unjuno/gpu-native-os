#ifndef GNO_V80_TENSOR_ISA_H
#define GNO_V80_TENSOR_ISA_H

#include <stdint.h>

/* Exact Z / 2^64 Z Homogeneous Register-State Vector:
 *   s[0 .. D-2] = 63 general-purpose 64-bit OS task registers
 *   s[D-1]      = 1ULL (homogeneous affine constant lane; invariant across all ops)
 */
#define GNO_V80_DIM        64u
#define GNO_V80_CONST_LANE 63u

/* Exact Integer Matrix/Affine Opcodes */
#define GNO_V80_OP_MOV     0u /* r[dst] = r[src] */
#define GNO_V80_OP_ADD     1u /* r[dst] = r[dst] + r[src] */
#define GNO_V80_OP_SUB     2u /* r[dst] = r[dst] - r[src] */
#define GNO_V80_OP_ADDI    3u /* r[dst] = r[dst] + imm */
#define GNO_V80_OP_MULI    4u /* r[dst] = r[dst] * imm */
#define GNO_V80_OP_MAC     5u /* r[dst] = r[dst] + imm * r[src] */
#define GNO_V80_OP_SWAP    6u /* swap(r[dst], r[src]) */
#define GNO_V80_OP_LOADI   7u /* r[dst] = imm */

/* Execution Granularity Modes */
#define GNO_V80_EXEC_SCALAR      0u
#define GNO_V80_EXEC_SPARSE_CSR  1u
#define GNO_V80_EXEC_DENSE_SIMD  2u
#define GNO_V80_EXEC_AUTO        3u

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV80Instr;

typedef struct {
    uint32_t dim;
    uint32_t nnz;
    uint32_t row_ptr[GNO_V80_DIM + 1u];
    uint16_t col_idx[GNO_V80_DIM * GNO_V80_DIM];
    uint64_t val[GNO_V80_DIM * GNO_V80_DIM];
    uint64_t dense[GNO_V80_DIM * GNO_V80_DIM];
} GnoV80FusedBlock;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_instr;
    uint32_t batch_size;
    uint32_t nnz;
    double   density;
    double   compile_us;
    double   exec_us;
    double   tx_abort_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
    uint32_t tx_aborted;
} GnoV80BenchResult;

void gno_v80_fuse_block(const GnoV80Instr *prog, uint32_t n_instr, GnoV80FusedBlock *out);

int gno_v80_run_bench(
    const GnoV80Instr *prog,
    uint32_t n_instr,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t density_thresh_permille,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV80BenchResult *out
);

#endif
