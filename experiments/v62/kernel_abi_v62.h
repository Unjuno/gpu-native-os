/* GPU-Native OS v6.2 ABI (`GNO-DUAL-PATH`) */
#ifndef GNO_KERNEL_ABI_V62_H
#define GNO_KERNEL_ABI_V62_H

#include "../v61/kernel_abi_v61.h"

int gno_v62_run_trace(
    uint32_t mode,
    const GnoOp60 *ops,
    uint32_t n_ops,
    uint32_t est_unique_keys,
    const GnoV61Config *cfg,
    GnoV61Result *out
);

#endif /* GNO_KERNEL_ABI_V62_H */
