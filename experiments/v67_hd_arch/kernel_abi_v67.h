#ifndef GNO_KERNEL_ABI_V67_H
#define GNO_KERNEL_ABI_V67_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V67_NUM_ASIDS 4

#define GNO_V67_LAYOUT_AOS     0
#define GNO_V67_LAYOUT_SOA_VEC 1

#define GNO_V67_GRAN_SCALAR_SEQ 0
#define GNO_V67_GRAN_WAVE_2T    1
#define GNO_V67_GRAN_FUSED_MAT4 2

#define GNO_V67_CODEC_RAW           0
#define GNO_V67_CODEC_DELTA_VARINT  1
#define GNO_V67_CODEC_RLE_ZERO      2
#define GNO_V67_CODEC_ADAPTIVE_BEST 3

#define GNO_V67_FAULT_NONE             0
#define GNO_V67_FAULT_OOB_WRITE_ASID0  1
#define GNO_V67_FAULT_OOB_WRITE_ASID2  2
#define GNO_V67_MUTANT_BAD_FUSED_STEP  3
#define GNO_V67_MUTANT_BAD_RLE_DECODE  4

typedef struct {
    uint32_t asid_words[GNO_V67_NUM_ASIDS];
    uint32_t asid_steps[GNO_V67_NUM_ASIDS];
    uint32_t asid_active[GNO_V67_NUM_ASIDS];
    uint64_t asid_mul[GNO_V67_NUM_ASIDS];
    uint64_t asid_add[GNO_V67_NUM_ASIDS];
} GnoV67WorkloadDesc;

typedef struct {
    int32_t layout[GNO_V67_NUM_ASIDS];
    int32_t gran[GNO_V67_NUM_ASIDS];
    int32_t codec;
    int32_t fault_id;
} GnoV67ArchConfig;

typedef struct {
    double   exec_us;
    double   ckpt_us;
    double   total_us;
    uint32_t ckpt_bytes;
    int32_t  chosen_codec;
    int32_t  roundtrip_ok;
    int32_t  fault_trapped;
    int32_t  sibling_intact;
    uint64_t state_hash;
} GnoV67Stats;

int gno_v67_run_arch(
    const GnoV67WorkloadDesc *desc,
    const uint64_t *init_state,
    uint64_t *out_state,
    const uint32_t *active_indices,
    const GnoV67ArchConfig *cfg,
    GnoV67Stats *out_stats
);

void gno_v67_shutdown_pool(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V67_H */
