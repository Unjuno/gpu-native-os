#ifndef GNO_KERNEL_ABI_V74_H
#define GNO_KERNEL_ABI_V74_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Unified Flat Bytecode Opcodes (exact match with v6.0 + v7.1 + v7.3) */
#define GNO_V74_OP_PUT             0u
#define GNO_V74_OP_GET             1u
#define GNO_V74_OP_ADD             2u
#define GNO_V74_OP_CAS             3u
#define GNO_V74_OP_DEL             4u
#define GNO_V74_OP_IPC_PUSH        5u
#define GNO_V74_OP_TX_BEGIN        6u
#define GNO_V74_OP_TX_COMMIT       7u
#define GNO_V74_OP_TX_ABORT        8u
#define GNO_V74_OP_SNAPSHOT        9u
#define GNO_V74_OP_CRASH_RECOVER   10u

#define GNO_V74_OP_MAT_BASE        16u
#define GNO_V74_OP_MAT_END         20u
#define GNO_V74_OP_BRIDGE_H2R      21u
#define GNO_V74_OP_BRIDGE_R2K      22u

#define GNO_V74_MODE_SCALAR_FLAT   0u
#define GNO_V74_MODE_JIT_PERSIST   1u

#define GNO_V74_MAX_SHARDS         8u
#define GNO_V74_MAX_REG_DIM        64u

/* 32-byte cache-line-friendly flat instruction matching struct '<BBHIQQQ' */
typedef struct {
    uint8_t  op;
    uint8_t  a;
    uint16_t b;
    uint32_t c;
    uint64_t key_or_coeff;
    uint64_t val_or_imm;
    uint64_t aux;
} GnoV74FlatInst;

typedef struct {
    uint32_t mode;
    uint32_t n_shards;
    uint32_t reg_dim;
    uint32_t total_insts;
    uint32_t dag_nodes;
    uint32_t detected_loops;
    uint32_t total_affine_raw;
    uint32_t total_affine_folded;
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
} GnoV74Result;

typedef struct GnoV74Session GnoV74Session;

GnoV74Session *gno_v74_session_create(uint32_t n_shards, uint32_t est_unique_keys, uint32_t max_insts);
void gno_v74_session_destroy(GnoV74Session *sess);

/* Full cold-start compile + execute on raw flat bytecode stream */
int gno_v74_run_stream(
    GnoV74Session *sess,
    const GnoV74FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    uint32_t mode,
    GnoV74Result *out_res
);

/* Separate compile-only and execute-compiled entrypoints for warm vs cold measurement */
int gno_v74_compile_only(
    GnoV74Session *sess,
    const GnoV74FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    GnoV74Result *out_res
);

int gno_v74_execute_compiled(
    GnoV74Session *sess,
    const GnoV74FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    GnoV74Result *out_res
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V74_H */
