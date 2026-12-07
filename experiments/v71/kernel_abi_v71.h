/* GPU-Native OS v7.1 ABI (`GNO-MATRIX-ISA-71`):
 *   Exact uint64_t (mod 2^64) Affine State-Transition ISA with 3 Mathematically Equivalent
 *   Hierarchical Execution Granularities:
 *     - Level 0 (`GNO71_MODE_DENSE_MAT`): Exact D x D affine matrix-vector step per op
 *     - Level 1 (`GNO71_MODE_FUSED_MAT`): Algebraic Matrix Composition + O(D^3 log R) Binary Exponentiation
 *     - Level 2 (`GNO71_MODE_SPARSE_DELTA`): Event-driven O(1) sparse delta updates
 *     - Level 3 (`GNO71_MODE_AUTO_SELECT`): IPC-calibrated online granularity selector
 */
#ifndef GNO_KERNEL_ABI_V71_H
#define GNO_KERNEL_ABI_V71_H

#include <stdint.h>

#define GNO71_OP_SET      0u
#define GNO71_OP_ADD_IMM  1u
#define GNO71_OP_AXPY     2u
#define GNO71_OP_SWAP_ADD 3u
#define GNO71_OP_SCALE    4u

#define GNO71_MODE_DENSE_MAT    0u
#define GNO71_MODE_FUSED_MAT    1u
#define GNO71_MODE_SPARSE_DELTA 2u
#define GNO71_MODE_AUTO_SELECT  3u

typedef struct {
    uint8_t  opcode;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint32_t reserved;
    uint64_t coeff;
    uint64_t imm;
} GnoMatOp71;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t state_dim;
    uint32_t n_ops;
    uint32_t n_batches_applied;
    double   elapsed_us;
    double   m_ops_per_sec;
    double   ns_per_op;
    uint64_t state_hash;
} GnoV71Result;

int gno_v71_run_matrix_isa(
    const GnoMatOp71 *ops,
    uint32_t n_ops,
    const uint64_t *init_state,
    uint32_t state_dim,
    uint32_t mode,
    uint32_t repeat_batches,
    uint64_t *out_state,
    GnoV71Result *out
);

#endif /* GNO_KERNEL_ABI_V71_H */
