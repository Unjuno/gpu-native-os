#ifndef GNO_KERNEL_ABI_V71_H
#define GNO_KERNEL_ABI_V71_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V71_NUM_ASIDS 4
#define GNO_V71_OP_AFFINE 0
#define GNO_V71_OP_MIX64  1

#define GNO_V71_ARCH_MIN_CPU_HOST     0
#define GNO_V71_ARCH_MIN_CPU_COLLAPSE 1
#define GNO_V71_ARCH_GPU_AUTOBOOT     2

#define GNO_V71_MUTANT_NONE             0
#define GNO_V71_MUTANT_LEAK_TO_SIBLING  1
#define GNO_V71_MUTANT_SKIP_ROLLBACK    2
#define GNO_V71_MUTANT_BAD_CKPT_RESTORE 3

typedef struct {
    uint8_t  opcode;
    uint8_t  asid;
    uint16_t pad;
    uint32_t pad2;
    uint64_t a;
    uint64_t b;
} GnoV71Inst;

typedef struct {
    uint32_t num_ticks;
    uint32_t words_per_asid;
    uint32_t active_per_asid;
    uint32_t fault_tick_a;
    uint32_t fault_tick_b;
} GnoV71OsDesc;

typedef struct {
    double   compile_us;
    double   exec_us;
    double   ckpt_us;
    double   total_us;
    uint32_t host_roundtrips;
    uint32_t faults_trapped;
    uint32_t orig_insts;
    uint32_t collapsed_insts;
    uint64_t total_ckpt_bytes;
    uint32_t roundtrip_ok;
    uint32_t used_avx512;
    uint64_t state_hash;
} GnoV71Stats;

int gno_v71_run_os_lifecycle(
    const GnoV71OsDesc *desc,
    const GnoV71Inst *tick_prog,
    uint32_t prog_len,
    const uint64_t *init_state,
    uint64_t *out_state,
    int32_t arch_mode,
    int32_t mutant_id,
    GnoV71Stats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V71_H */
