/* GPU-Native OS v6.1 ABI (`GNO-ADAPT-L1`):
 *   Directly attacks the two empirical bottlenecks uncovered in v6.0:
 *     1. Slot-0 fast-path + always-inlined specialized K=1 loops + Deferred 4-bit
 *        slot dirty-mask + flat `dirty_list` (zero writes on repeated hot mutations,
 *        strict O(K_dirty) snapshot/recovery without bitmap scanning).
 *     2. Online zero-overhead Locality-Gated Prefetch (`reuse_thresh_pct`):
 *        samples 256 KV ops into a 64B L1 bloom filter to measure distinct-bucket
 *        ratio (`unique_pct`), activating K=8 prefetch iff table_bytes >= l2_gate_kb
 *        AND unique_pct >= reuse_thresh_pct.
 */
#ifndef GNO_KERNEL_ABI_V61_H
#define GNO_KERNEL_ABI_V61_H

#include "../v60/kernel_abi_v60.h"

typedef struct {
    uint32_t probe_mode;
    uint32_t load_factor_pct;
    uint32_t promote_thresh;
    uint32_t prefetch_k;
    uint32_t tx_tile;
    uint32_t l2_gate_kb;
    uint32_t reuse_thresh_pct;
    uint32_t table_buckets;
} GnoV61Config;

typedef struct {
    GnoV60Result base;
    uint32_t sampled_unique_pct;
    uint32_t slot0_fast_hits;
    uint32_t dirty_list_peak;
} GnoV61Result;

int gno_v61_run_trace(
    uint32_t mode,
    const GnoOp60 *ops,
    uint32_t n_ops,
    uint32_t est_unique_keys,
    const GnoV61Config *cfg,
    GnoV61Result *out
);

#endif /* GNO_KERNEL_ABI_V61_H */
