/* GPU-Native OS v6.7 ABI (`GNO-UNI-SHARD-67`):
 *   Unifies ALL 11 Universal GPU-Native OS Micro-ISA opcodes onto the Zero-Scatter
 *   Heavy-Hitter LPT Multi-Shard Architecture:
 *     - Key-level LPT routing for pure-KV workloads (200+ Mops/s peak)
 *     - ASID-level LPT routing for multi-ASID IPC + TX + Epoch-Parallel O(K_dirty/S)
 *       SNAPSHOT / CRASH_RECOVER workloads
 *     - Per-shard zero-lock undo-log for TX_BEGIN/COMMIT/ABORT
 *     - Commutative/associative XOR digests (`kv_hash`, `out_xor`, `ipc_xor`, `final_uni_hash`)
 */
#ifndef GNO_KERNEL_ABI_V67_H
#define GNO_KERNEL_ABI_V67_H

#include "../v61/kernel_abi_v61.h"

#define GNO67_BARRIER_NONE    0u
#define GNO67_BARRIER_SNAP    1u
#define GNO67_BARRIER_RECOVER 2u

typedef struct {
    const GnoOp60  *const *shard_ops;
    const uint32_t *const *shard_orig_idx;
    const uint32_t *shard_counts;
    uint32_t        barrier_type;
    uint32_t        barrier_orig_idx;
} GnoEpoch67;

typedef struct {
    GnoV61Config base;
    uint32_t     n_workers;
    uint32_t     has_barriers;
    uint32_t     has_tx;
} GnoV67Config;

typedef struct {
    uint32_t n_workers;
    uint32_t n_ops;
    uint32_t n_epochs;
    uint32_t prefetch_k_used;
    uint32_t sampled_unique_pct;
    double   elapsed_us;
    double   ckpt_us;
    double   recover_us;
    double   m_ops_per_sec;
    double   ns_per_op;
    uint64_t kv_hash;
    uint64_t out_xor;
    uint64_t ipc_xor;
    uint64_t final_uni_hash;
} GnoV67Result;

int gno_v67_run_epochs(
    const GnoEpoch67 *epochs,
    uint32_t n_epochs,
    uint32_t n_shards,
    uint32_t est_unique_keys,
    const GnoV67Config *cfg,
    GnoV67Result *out
);

void gno_v67_pool_shutdown(void);

#endif /* GNO_KERNEL_ABI_V67_H */
