#ifndef GNO_KERNEL_ABI_V70_H
#define GNO_KERNEL_ABI_V70_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V70_NUM_REGS 4

#define GNO_V70_OP_AFFINE   0
#define GNO_V70_OP_MIX64    1
#define GNO_V70_OP_ADD_REG  2

#define GNO_V70_BACK_SCALAR_REF          0
#define GNO_V70_BACK_NAIVE_COLLAPSE_1T   1
#define GNO_V70_BACK_REORDER_COLLAPSE_1T 2
#define GNO_V70_BACK_REORDER_SIMD_CTX    3

#define GNO_V70_MUTANT_NONE                 0
#define GNO_V70_MUTANT_ILLEGAL_RAW_REORDER  1
#define GNO_V70_MUTANT_DROP_MIX64           2
#define GNO_V70_MUTANT_BAD_SIMD_REG         3

typedef struct {
    uint8_t  opcode;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint32_t pad2;
    uint64_t a;
    uint64_t b;
} GnoV70Inst;

typedef struct {
    double   compile_us;
    double   exec_us;
    double   total_us;
    uint32_t orig_insts;
    uint32_t collapsed_insts;
    uint32_t used_avx512;
    uint32_t used_2t;
    uint64_t state_hash;
} GnoV70Stats;

int gno_v70_run_multireg(
    const GnoV70Inst *prog,
    uint32_t prog_len,
    const uint64_t *init_state,
    uint64_t *out_state,
    uint32_t num_lanes,
    int32_t backend,
    uint64_t tau_work,
    int32_t mutant_id,
    GnoV70Stats *out_stats
);

void gno_v70_shutdown_pool(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V70_H */
