/* GPU-Native OS v6.3 ABI (`GNO-MAT-EVO`):
 * Hierarchical Exact-Integer Matrix/Affine ISA over Z/2^64Z +
 * Level-0 Scalar Reference, Level-1 Dense Fused Matrix (17x17), Level-2 Sparse Delta-CSR +
 * Dynamic AVX-512 8-Wide Batching & Transactional Rollback.
 */
#ifndef GNO_KERNEL_ABI_V63_H
#define GNO_KERNEL_ABI_V63_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V63_REGS          16u
#define GNO_V63_DIM           17u
#define GNO_V63_MEM_WORDS     256u
#define GNO_V63_MAX_PROG      512u
#define GNO_V63_MAX_BLOCKS    256u
#define GNO_V63_MAX_NNZ       289u

#define GNO_V63_EXEC_SCALAR   0u
#define GNO_V63_EXEC_DENSE    1u
#define GNO_V63_EXEC_SPARSE   2u
#define GNO_V63_EXEC_AUTO     3u

enum GnoV63Opcode {
    GNO63_OP_NOP        = 0,
    GNO63_OP_MOVI       = 1,
    GNO63_OP_COPY       = 2,
    GNO63_OP_ADD64      = 3,
    GNO63_OP_SUB64      = 4,
    GNO63_OP_ADDI64     = 5,
    GNO63_OP_MULI64     = 6,
    GNO63_OP_MACI64     = 7,
    GNO63_OP_ADD32      = 8,
    GNO63_OP_XOR64      = 9,
    GNO63_OP_SHR64      = 10,
    GNO63_OP_LD64       = 11,
    GNO63_OP_ST64       = 12,
    GNO63_OP_TX_BEGIN   = 13,
    GNO63_OP_TX_COMMIT  = 14,
    GNO63_OP_TX_ABORT   = 15,
    GNO63_OP_HALT       = 16
};

typedef struct {
    uint8_t  op;
    uint8_t  rd;
    uint8_t  rs1;
    uint8_t  rs2;
    int32_t  imm;
} GnoV63Insn;

typedef struct {
    uint32_t exec_mode;
    uint32_t fusion_window;
    uint32_t sparsity_pct;
    uint32_t batch_size;
    uint32_t simd_width;
    uint32_t workers;
} GnoV63Config;

typedef struct {
    double   elapsed_us;
    double   compile_us;
    double   exec_us;
    double   m_ops_per_sec;
    uint32_t num_procs;
    uint32_t total_insns_executed;
    uint32_t blocks_compiled;
    uint32_t blocks_dense;
    uint32_t blocks_sparse;
    uint32_t total_nnz;
    uint32_t total_tx_aborts;
    uint64_t peak_mem_bytes;
    uint64_t reg_xor_64;
    uint64_t mem_xor_64;
} GnoV63BatchResult;

int gno_v63_run_batch(
    const GnoV63Insn *prog,
    uint32_t prog_len,
    uint32_t num_procs,
    uint64_t seed,
    const GnoV63Config *cfg,
    GnoV63BatchResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V63_H */
