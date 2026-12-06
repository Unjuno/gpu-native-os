/* GPU-Native OS v6.3 ABI (`GNO-PARETO-63`) */
#ifndef GNO_KERNEL_ABI_V63_H
#define GNO_KERNEL_ABI_V63_H

#include "../v61/kernel_abi_v61.h"

int gno_v63_run_trace(
    uint32_t mode,
    const GnoOp60 *ops,
    uint32_t n_ops,
    uint32_t est_unique_keys,
    const GnoV61Config *cfg,
    GnoV61Result *out
);

#endif /* GNO_KERNEL_ABI_V63_H */
