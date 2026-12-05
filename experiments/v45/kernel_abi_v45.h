/* GPU-Native OS v4.5 ABI: O(K_dirty) Sparse Checkpoint + Zero-Rehash Exact Recovery (GNO-ADAPT)
 *
 * Root-cause fixes from v4.4 empirical falsification:
 *   1. Eliminates O(L1_cap) empty-slot hash table scanning during checkpointing by maintaining
 *      a compact O(1)-append `dirty_slots[]` index list -> O(K_dirty) checkpoint independent of table size.
 *   2. Eliminates recovery-time L1 rehashing (`recovery_rehashes = 0` at all scales) by pre-sizing
 *      the recovery table directly from the persisted snapshot record count (`next_pow2(cnt / 0.65)`).
 *   3. Compares head-to-head:
 *        - Mode 0: `posix_criu_4k`     (4 KiB CoW + 4 KiB dirty-page dump & recovery, 1T)
 *        - Mode 1: `v44_scan_mp`       (v4.4 O(L1_cap) full-table scan + static-bits recovery, 2T)
 *        - Mode 2: `gno_adapt_mp`      (v4.5 O(K_dirty) dirty-list + exact pre-sized zero-rehash, 2T)
 */
#ifndef GNO_KERNEL_ABI_V45_H
#define GNO_KERNEL_ABI_V45_H

#include <stdint.h>

#define GNO_ADAPT_MAX_WORKERS     64u
#define GNO_ADAPT_NUM_ASIDS       16u    /* 0=root, 1..5=Gen-1, 6..15=Gen-2 */
#define GNO_ADAPT_GEN1_END        6u
#define GNO_ADAPT_NUM_PAGES       1024u
#define GNO_ADAPT_WORDS_PER_PAGE  512u
#define GNO_ADAPT_PAGE_BYTES      4096u
#define GNO_ADAPT_TX_BATCH        64u
#define GNO_ADAPT_TLB_ENTRIES     64u

#define GNO_ADAPT_PERM_R          1u
#define GNO_ADAPT_PERM_W          2u
#define GNO_ADAPT_PERM_PRESENT    8u

#define GNO_ADAPT_OP_WRITE        0u
#define GNO_ADAPT_OP_READ         1u

#define GNO_ADAPT_MODE_CRIU_4K    0u
#define GNO_ADAPT_MODE_V44_SCAN   1u
#define GNO_ADAPT_MODE_V45_ADAPT  2u

typedef struct {
    uint32_t asid;
    uint32_t raw_key;
    uint64_t val;
} GnoAdaptRecord; /* 16 bytes exact */

typedef struct {
    uint32_t table_bits;      /* Initial L1 log2(cap): 10..15 */
    uint32_t hash_fn;         /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t tlb_bits;        /* 4, 5, 6 */
    uint32_t tile_size;       /* 1, 2, 4 */
    uint32_t prefetch_dist;   /* 0, 4, 8, 16 */
} GnoAdaptConfig;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;
    double   elapsed_us;
    double   ckpt_us;
    double   recover_us;
    double   m_ops_per_sec;
    uint64_t read_xor_64;
    uint64_t recovered_xor_64;
    uint64_t snapshot_checksum_64;
    uint64_t snapshot_bytes;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t tlb_hits;
    uint64_t probe_steps;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
    uint64_t ckpt_slots_scanned;
} GnoAdaptBenchResult;

#endif /* GNO_KERNEL_ABI_V45_H */
