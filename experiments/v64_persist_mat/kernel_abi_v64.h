/* GPU-Native OS v6.4 ABI (`GNO-PERSIST-MAT`):
 * Persistent Lock-Free Spin-Barrier Warp Pool (Zero Per-Launch Fork Overhead) +
 * Hierarchical Exact-Integer Z/2^64Z Matrix & Sparse Delta-CSR ISA +
 * AVX-512DQ 8-Wide uint64 Batching + Deliberate Fault-Injection Hooks for Verifier Mutation Testing.
 */
#ifndef GNO_KERNEL_ABI_V64_H
#define GNO_KERNEL_ABI_V64_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V64_REGS          16u
#define GNO_V64_DIM           17u
#define GNO_V64_MEM_WORDS     256u
#define GNO_V64_MAX_BLOCKS    256u
#define GNO_V64_MAX_NNZ       289u

#define GNO_V64_EXEC_SCALAR   0u
#define GNO_V64_EXEC_DENSE    1u
#define GNO_V64_EXEC_SPARSE   2u
#define GNO_V64_EXEC_AUTO     3u

#define GNO_V64_FAULT_NONE         0u
#define GNO_V64_FAULT_SKIP_NNZ     1u
#define GNO_V64_FAULT_TRUNC32      2u
#define GNO_V64_FAULT_DROP_ABORT   3u

enum GnoV64Opcode {
    GNO64_OP_NOP        = 0,
    GNO64_OP_MOVI       = 1,
    GNO64_OP_COPY       = 2,
    GNO64_OP_ADD64      = 3,
    GNO64_OP_SUB64      = 4,
    GNO64_OP_ADDI64     = 5,
    GNO64_OP_MULI64     = 6,
    GNO64_OP_MACI64     = 7,
    GNO64_OP_ADD32      = 8,
    GNO64_OP_XOR64      = 9,
    GNO64_OP_SHR64      = 10,
    GNO64_OP_LD64       = 11,
    GNO64_OP_ST64       = 12,
    GNO64_OP_TX_BEGIN   = 13,
    GNO64_OP_TX_COMMIT  = 14,
    GNO64_OP_TX_ABORT   = 15,
    GNO64_OP_HALT       = 16
};

typedef struct {
    uint8_t  op;
    uint8_t  rd;
    uint8_t  rs1;
    uint8_t  rs2;
    int32_t  imm;
} GnoV64Insn;

typedef struct {
    uint32_t exec_mode;
    uint32_t fusion_window;
    uint32_t sparsity_pct;
    uint32_t batch_size;
    uint32_t simd_width;
    uint32_t workers;
    uint32_t use_persist_pool;
    uint32_t fault_inject;
} GnoV64Config;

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
} GnoV64BatchResult;

typedef struct GnoV64PersistPool GnoV64PersistPool;

GnoV64PersistPool *gno_v64_pool_create(uint32_t max_workers);
void gno_v64_pool_destroy(GnoV64PersistPool *pool);

int gno_v64_run_batch(
    GnoV64PersistPool *pool,
    const GnoV64Insn *prog,
    uint32_t prog_len,
    uint32_t num_procs,
    uint64_t seed,
    const GnoV64Config *cfg,
    GnoV64BatchResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V64_H */
