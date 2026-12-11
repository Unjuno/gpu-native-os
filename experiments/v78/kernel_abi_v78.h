#ifndef GNO_KERNEL_ABI_V78_H
#define GNO_KERNEL_ABI_V78_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V78_OP_PUT             0u
#define GNO_V78_OP_GET             1u
#define GNO_V78_OP_ADD             2u
#define GNO_V78_OP_CAS             3u
#define GNO_V78_OP_DEL             4u
#define GNO_V78_OP_IPC_PUSH        5u
#define GNO_V78_OP_TX_BEGIN        6u
#define GNO_V78_OP_TX_COMMIT       7u
#define GNO_V78_OP_TX_ABORT        8u
#define GNO_V78_OP_SNAPSHOT        9u
#define GNO_V78_OP_CRASH_RECOVER   10u
#define GNO_V78_OP_IPC_XOR_CONST   11u /* Internal compiled IR: folded epoch IPC XOR delta */

#define GNO_V78_OP_MAT_BASE        16u
#define GNO_V78_OP_MAT_END         20u
#define GNO_V78_OP_BRIDGE_H2R      21u
#define GNO_V78_OP_BRIDGE_R2K      22u

#define GNO_V78_MODE_SCALAR_FLAT   0u
#define GNO_V78_MODE_ALGEBRAIC_JIT 1u

#define GNO_V78_MAX_SHARDS         8u
#define GNO_V78_MAX_REG_DIM        64u

typedef struct {
    uint8_t  op;
    uint8_t  a;
    uint16_t b;
    uint32_t c;
    uint64_t key_or_coeff;
    uint64_t val_or_imm;
    uint64_t aux;
} GnoV78FlatInst;

typedef struct {
    uint32_t mode;
    uint32_t n_shards;
    uint32_t reg_dim;
    uint32_t total_insts;
    uint32_t dag_nodes;
    uint32_t detected_loops;
    uint32_t super_matrices_built;
    uint32_t total_os_raw;
    uint32_t total_os_compiled;
    uint32_t total_affine_raw;
    uint32_t total_affine_folded;
    uint32_t tx_commits;
    uint32_t tx_aborts;
    double   compile_us;
    double   exec_os_us;
    double   exec_affine_us;
    double   exec_bridge_us;
    double   exec_total_us;
    double   e2e_total_us;
    uint64_t kv_hash;
    uint64_t reg_hash;
    uint64_t vm_digest;
    uint64_t ipc_xor;
} GnoV78Result;

typedef struct GnoV78Session GnoV78Session;

GnoV78Session *gno_v78_session_create(uint32_t n_shards, uint32_t est_unique_keys, uint32_t max_insts);
void gno_v78_session_destroy(GnoV78Session *sess);

int gno_v78_run_stream(
    GnoV78Session *sess,
    const GnoV78FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    uint32_t mode,
    GnoV78Result *out_res
);

int gno_v78_compile_only(
    GnoV78Session *sess,
    const GnoV78FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    GnoV78Result *out_res
);

int gno_v78_execute_compiled(
    GnoV78Session *sess,
    const GnoV78FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    GnoV78Result *out_res
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V78_H */
