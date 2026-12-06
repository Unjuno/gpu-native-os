/* GPU-Native OS v6.4 ABI (`GNO-SHARD-64`) */
#ifndef GNO_KERNEL_ABI_V64_H
#define GNO_KERNEL_ABI_V64_H

#include "../v61/kernel_abi_v61.h"

typedef struct {
    GnoV61Config base;
    uint32_t     n_workers; /* 1, 2, or 4 (power of 2) */
} GnoV64Config;

int gno_v64_run_trace(
    uint32_t mode,
    const GnoOp60 *ops,
    uint32_t n_ops,
    uint32_t est_unique_keys,
    const GnoV64Config *cfg,
    GnoV61Result *out
);

void gno_v64_pool_shutdown(void);

#endif /* GNO_KERNEL_ABI_V64_H */
