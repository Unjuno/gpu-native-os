/* GPU-Native OS v6.6 ABI (`GNO-HEAVY-LPT-66`):
 *   Directly resolves v6.5's Zipfian skew straggler (`hot_overwrite` 1.342x, `mixed_skew` 1.274x)
 *   and full-table `kv_hash` scan overhead:
 *     1. Disjointly-Calibrated Heavy-Hitter LPT Shard Placement: top-H heavy keys placed via
 *        Longest-Processing-Time greedy bin-packing across S shards (100% single-owner keys,
 *        zero cross-shard locks, bit-exact with independent Pure-Python XOR oracle).
 *     2. O(K_dirty) Sparse KV-Hash Reduction: iterates only dirty_list & 4-bit bucket_dirty mask
 *        instead of scanning all n_buckets, plus dual prefetch of buckets[b] & bucket_dirty[b].
 *     3. Zero-Contention Per-Worker Condvar Dispatch: wakes strictly n_shards - 1 workers.
 */
#ifndef GNO_KERNEL_ABI_V66_H
#define GNO_KERNEL_ABI_V66_H

#include "../v65/kernel_abi_v65.h"

typedef struct {
    GnoV61Config base;
    uint32_t     n_workers;
    uint32_t     spin_iters;
} GnoV66Config;

int gno_v66_run_presharded(
    const GnoOp60 *const *shard_ops,
    const uint32_t *const *shard_orig_idx,
    const uint32_t *shard_counts,
    uint32_t n_shards,
    uint32_t est_unique_keys,
    const GnoV66Config *cfg,
    GnoV65Result *out
);

void gno_v66_pool_shutdown(void);

#endif /* GNO_KERNEL_ABI_V66_H */
