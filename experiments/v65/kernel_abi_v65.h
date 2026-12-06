/* GPU-Native OS v6.5 ABI (`GNO-ZEROSCATTER-65`):
 *   Directly resolves v6.4's Amdahl's Law falsification (`f_serial ~ 58%` from scatter+merge):
 *     1. Zero-Scatter Direct Per-Shard Submission Rings: producers enqueue directly into
 *        disjoint per-shard rings (`shard_ops[s]`, `shard_orig_idx[s]`), modeling SM90
 *        per-CTA/per-ASID submission queues with zero runtime scatter pass.
 *     2. Zero-Merge Associative/Commutative XOR Output Digest:
 *        `out_xor ^= splitmix64(((uint64_t)orig_idx << 8) | st) ^ rotl64(rv, 13)`
 *        computed in-register per shard, reducing serial merge to a single 64-bit XOR.
 *     3. Verified 0/N bit-exact against an independent Pure-Python XOR oracle across 1w/2w.
 */
#ifndef GNO_KERNEL_ABI_V65_H
#define GNO_KERNEL_ABI_V65_H

#include "../v61/kernel_abi_v61.h"

typedef struct {
    GnoV61Config base;
    uint32_t     n_workers; /* 1 or 2 (power of 2) */
} GnoV65Config;

typedef struct {
    uint32_t n_workers;
    uint32_t n_ops;
    uint32_t prefetch_k_used;
    uint32_t sampled_unique_pct;
    double   elapsed_us;
    double   m_ops_per_sec;
    double   ns_per_op;
    uint64_t kv_hash;
    uint64_t out_xor;
    uint64_t final_xor_hash;
} GnoV65Result;

/* Execute pre-sharded per-shard submission rings (zero scatter, zero merge) */
int gno_v65_run_presharded(
    const GnoOp60 *const *shard_ops,
    const uint32_t *const *shard_orig_idx,
    const uint32_t *shard_counts,
    uint32_t n_shards,
    uint32_t est_unique_keys,
    const GnoV65Config *cfg,
    GnoV65Result *out
);

void gno_v65_pool_shutdown(void);

#endif /* GNO_KERNEL_ABI_V65_H */
