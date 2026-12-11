/* GPU-Native OS v6.8 ABI (`GNO-ZERO-BARRIER-68`):
 *   First-principles resolution of v6.7's 38-barrier futex jitter on 19-epoch `burst_ipc_crash_rec`:
 *     1. Zero-Barrier Asynchronous Per-Shard Epoch Streams: because ASID/key shards own disjoint
 *        state, each shard executes ALL epochs (`ops -> local O(K_dirty) SNAPSHOT/CRASH_RECOVER
 *        -> ... -> O(K_touched) kv_hash`) in a SINGLE continuous pass with ONE worker wake for
 *        the entire trace (38 global barriers -> 1).
 *     2. L1 Dirty-Bypass for Non-Barrier Small Tables: when `has_barriers == 0` and
 *        `per_shard_buckets <= 2048` (e.g., `cas_tx_contention`, `hot_overwrite`), skips per-write
 *        `dirty_list`/`ever_list` bookkeeping and hashes the L1-resident buckets once at the end.
 */
#ifndef GNO_KERNEL_ABI_V68_H
#define GNO_KERNEL_ABI_V68_H

#include "../v67/kernel_abi_v67.h"

int gno_v68_run_epochs_async(
    const GnoEpoch67 *epochs,
    uint32_t n_epochs,
    uint32_t n_shards,
    uint32_t est_unique_keys,
    const GnoV67Config *cfg,
    GnoV67Result *out
);

void gno_v68_pool_shutdown(void);

#endif /* GNO_KERNEL_ABI_V68_H */
