/* GPU-Native OS v3.4 N-Stage DAG & Collective Reduction ABI (C11 & SM70+ CUDA) */
#ifndef GNO_V34_KERNEL_ABI_H
#define GNO_V34_KERNEL_ABI_H

#include "../v33/kernel_abi_v33.h"

#define GNO_MAX_DAG_STAGES 8

typedef struct {
    const GnoInst *insts;
    uint32_t       n_insts;
} GnoStageDesc;

typedef struct {
    uint32_t n_tasks;
    uint32_t n_stages;
    uint32_t r0_sum;
    uint32_t r0_xor;
    uint32_t r0_min;
    uint32_t r0_max;
    uint32_t r0_count_nz;
    uint32_t dram_bytes_moved;
    double   elapsed_us;
} GnoCollectiveResult;

#endif /* GNO_V34_KERNEL_ABI_H */
