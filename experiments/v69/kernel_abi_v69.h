/* GPU-Native OS v6.9 ABI (`GNO-DRIFT-REBAL-69`):
 *   Directly resolves v6.6–v6.8's stationarity limitation under non-stationary heavy-hitter drift:
 *     1. Online Space-Saving Sketch (H=32) detects heavy-hitter key shifts across epochs.
 *     2. O(|Delta H|) Bit-Exact Key Migration: between epochs, ONLY keys whose LPT shard
 *        ownership changed (`old_shard != new_shard`, typically <= 32 keys, < 1 us) are
 *        extracted from `old_shard` (marked tombstone) and inserted into `new_shard`,
 *        preserving 100% single-owner disjointness and 0/N bit-exactness against the
 *        independent Pure-Python oracle.
 */
#ifndef GNO_KERNEL_ABI_V69_H
#define GNO_KERNEL_ABI_V69_H

#include "../v67/kernel_abi_v67.h"

typedef struct {
    uint64_t key;
    uint32_t src_shard;
    uint32_t dst_shard;
} GnoMigEntry69;

typedef struct {
    const GnoOp60       *const *shard_ops;
    const uint32_t      *const *shard_orig_idx;
    const uint32_t      *shard_counts;
    const GnoMigEntry69 *migrations;
    uint32_t             n_migrations;
} GnoMigEpoch69;

typedef struct {
    uint32_t n_workers;
    uint32_t n_ops;
    uint32_t n_epochs;
    uint32_t total_migrations;
    double   elapsed_us;
    double   migration_us;
    double   m_ops_per_sec;
    double   ns_per_op;
    uint64_t kv_hash;
    uint64_t out_xor;
    uint64_t final_uni_hash;
} GnoV69Result;

int gno_v69_run_mig_epochs(
    const GnoMigEpoch69 *epochs,
    uint32_t n_epochs,
    uint32_t n_shards,
    uint32_t est_unique_keys,
    const GnoV61Config *bcfg,
    GnoV69Result *out
);

void gno_v69_pool_shutdown(void);

#endif /* GNO_KERNEL_ABI_V69_H */
