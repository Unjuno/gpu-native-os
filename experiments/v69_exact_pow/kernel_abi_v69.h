#ifndef GNO_KERNEL_ABI_V69_H
#define GNO_KERNEL_ABI_V69_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V69_OP_AFFINE  0
#define GNO_V69_OP_MIX64   1

#define GNO_V69_BACK_SCALAR_REF     0
#define GNO_V69_BACK_SIMD_ONLY      1
#define GNO_V69_BACK_COLLAPSE_1T    2
#define GNO_V69_BACK_COLLAPSE_SIMD  3

#define GNO_V69_MUTANT_NONE               0
#define GNO_V69_MUTANT_FUSE_ACROSS_NL     1
#define GNO_V69_MUTANT_BAD_SIMD_LANE      2
#define GNO_V69_MUTANT_BAD_SEG_COMPOSE    3

typedef struct {
    uint32_t opcode;
    uint32_t pad;
    uint64_t a;
    uint64_t b;
} GnoV69Inst;

typedef struct {
    double   compile_us;
    double   exec_us;
    double   total_us;
    uint32_t orig_insts;
    uint32_t collapsed_insts;
    uint32_t used_avx512;
    uint32_t used_2t;
    uint64_t state_hash;
} GnoV69Stats;

int gno_v69_run_program(
    const GnoV69Inst *prog,
    uint32_t prog_len,
    const uint64_t *init_state,
    uint64_t *out_state,
    uint32_t num_words,
    int32_t backend,
    uint64_t tau_work,
    int32_t mutant_id,
    GnoV69Stats *out_stats
);

void gno_v69_shutdown_pool(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V69_H */
