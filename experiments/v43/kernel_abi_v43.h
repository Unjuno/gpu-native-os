/* GPU-Native OS v4.3 ABI: Trap-Free Copy-on-Write & Speculative Transactional Delta Overlay (GNO-COW)
 *
 * First-principles design:
 *   - Eliminates POSIX fork() page-table duplication, cross-core TLB shootdown IPIs,
 *     Ring-0 CoW page-fault traps, and 4 KiB full-page copy amplification.
 *   - O(1) fork via immutable parent image + per-ASID sparse epoch-tagged delta table.
 *   - O(1) speculative transaction abort by bumping `tx_epoch` (zero undo-log replay, 0 B copied).
 *   - Warp-coalesced write deduplication collapses redundant writes within a warp window
 *     while preserving exact sequential last-writer-wins 64-bit semantics.
 *   - Parameterized architectural knobs (table_bits, hash_fn, coalesce_width, tile_size,
 *     prefetch_dist) exposed for automated optimization search.
 */
#ifndef GNO_KERNEL_ABI_V43_H
#define GNO_KERNEL_ABI_V43_H

#include <stdint.h>

#define GNO_COW_MAX_WORKERS     64u
#define GNO_COW_NUM_ASIDS       16u    /* 0 = immutable parent, 1..15 = forked children */
#define GNO_COW_NUM_PAGES       1024u  /* 1,024 x 4 KiB = 4 MiB parent address space */
#define GNO_COW_WORDS_PER_PAGE  512u   /* 512 x 8B = 4,096 B per page */
#define GNO_COW_PAGE_BYTES      4096u
#define GNO_COW_TX_BATCH        64u    /* operations per speculative transaction */

#define GNO_COW_OP_WRITE        0u
#define GNO_COW_OP_READ         1u

#define GNO_COW_MODE_POSIX_4K   0u     /* Traditional 4 KiB CoW copy + undo rollback (1T) */
#define GNO_COW_MODE_DELTA_1T   1u     /* GNO-COW sparse epoch-tagged delta overlay (1T) */
#define GNO_COW_MODE_WARP_MP    2u     /* GNO-COW warp-coalesced + auto-tuned MP (2T) */

typedef struct {
    uint32_t table_bits;      /* log2(delta table capacity per ASID): 10..15 */
    uint32_t hash_fn;         /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t coalesce_width;  /* 1, 8, 16, or 32-lane warp write coalescing */
    uint32_t tile_size;       /* 1, 2, 4, or 8 ASIDs per worker scheduling quantum */
    uint32_t prefetch_dist;   /* 0, 4, 8, or 16 ops ahead software prefetch */
} GnoCowConfig;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;          /* 0 = train_mixed, 1 = sparse_fork_storm, 2 = hot_warp_tx_abort */
    double   elapsed_us;
    double   m_ops_per_sec;
    uint64_t read_xor_64;
    uint64_t final_state_xor_64;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t bytes_copied;
    uint64_t global_atomics;
    uint64_t coalesced_writes;
    uint64_t probe_steps;
    uint64_t cow_faults;
} GnoCowBenchResult;

#endif /* GNO_KERNEL_ABI_V43_H */
