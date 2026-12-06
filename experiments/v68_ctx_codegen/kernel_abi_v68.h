#ifndef GNO_KERNEL_ABI_V68_H
#define GNO_KERNEL_ABI_V68_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V68_NUM_ASIDS 4

#define GNO_V68_EXEC_SCALAR_1T  0
#define GNO_V68_EXEC_FUSED_1T   1
#define GNO_V68_EXEC_FUSED_2T   2
#define GNO_V68_EXEC_CTX_ADAPT  3

#define GNO_V68_MUTANT_NONE           0
#define GNO_V68_MUTANT_BAD_POW_STEP   1
#define GNO_V68_MUTANT_BAD_CTX_SPLIT  2
#define GNO_V68_MUTANT_BAD_RLE_HDR    3

typedef struct {
    uint32_t asid_words[GNO_V68_NUM_ASIDS];
    uint32_t asid_steps[GNO_V68_NUM_ASIDS];
    uint32_t asid_active[GNO_V68_NUM_ASIDS];
    uint64_t asid_mul[GNO_V68_NUM_ASIDS];
    uint64_t asid_add[GNO_V68_NUM_ASIDS];
} GnoV68WorkloadDesc;

typedef struct {
    int32_t  exec_mode;
    uint32_t fusion_k;
    uint64_t tau_work;
    int32_t  use_adaptive_rle;
    int32_t  mutant_id;
} GnoV68Policy;

typedef struct {
    double   exec_us;
    double   ckpt_us;
    double   total_us;
    uint32_t ckpt_bytes;
    uint32_t parallel_asids;
    uint32_t inline_asids;
    int32_t  chosen_codec;
    int32_t  roundtrip_ok;
    uint64_t state_hash;
} GnoV68Stats;

int gno_v68_run_ctx(
    const GnoV68WorkloadDesc *desc,
    const uint64_t *init_state,
    uint64_t *out_state,
    const uint32_t *active_indices,
    const GnoV68Policy *policy,
    GnoV68Stats *out_stats
);

void gno_v68_shutdown_pool(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V68_H */
