/* GPU-Native OS v4.9 ABI: Parallel Crash Recovery & Adaptive Sparse-to-Dense Page Promotion (GNO-HYBRID)
 *
 * Root-cause fixes from v4.8 empirical post-mortem:
 *   1. Parallel Work-Stealing Crash Recovery (`rec_next_asid`):
 *        - Eliminates v4.8's single-threaded recovery bottleneck by replaying and verifying
 *          all 15 ASIDs in parallel across worker threads with zero lock contention.
 *   2. Adaptive Sparse-to-Dense Page Promotion (`promote_thresh`):
 *        - Maintains equivalent hierarchical representations per page:
 *            * Sparse pages (`page_dirty_cnt[pg] < promote_thresh`): stored compactly in SparseL1
 *              (zero 4 KiB page bloat on wide sparse workloads).
 *            * Hot dense pages (`page_dirty_cnt[pg] >= promote_thresh`): dynamically promoted to
 *              direct-indexed 4 KiB slabs (`dense_pages[pg][off]`), giving O(1) zero-hash-probe
 *              reads, zero-copy IPC dereferences, and ultra-fast crash recovery.
 *   3. Compares head-to-head on E = 8 periodic checkpoint + cross-ASID IPC + crash recovery:
 *        - Mode 0: `posix_pipe_criu`    (4 KiB CoW + CRIU + double-copy POSIX pipe, 1T)
 *        - Mode 1: `v48_sparse_1t_rec`  (v4.8 2T exec + 1T pure-sparse recovery, no promotion)
 *        - Mode 2: `v49_hybrid_mp_rec`  (v4.9 2T exec + 2T parallel recovery + adaptive page promotion)
 */
#ifndef GNO_KERNEL_ABI_V49_H
#define GNO_KERNEL_ABI_V49_H

#include <stdint.h>

#define GNO_HYB_MAX_WORKERS     64u
#define GNO_HYB_NUM_ASIDS       16u
#define GNO_HYB_GEN1_END        6u
#define GNO_HYB_NUM_PAGES       1024u
#define GNO_HYB_WORDS_PER_PAGE  512u
#define GNO_HYB_PAGE_BYTES      4096u
#define GNO_HYB_TX_BATCH        64u
#define GNO_HYB_NUM_CKPTS       8u
#define GNO_HYB_SLICE_WORDS     64u

#define GNO_HYB_PERM_R          1u
#define GNO_HYB_PERM_W          2u
#define GNO_HYB_PERM_PRESENT    8u

#define GNO_HYB_CAP_R           1u
#define GNO_HYB_CAP_CONSUME     4u

#define GNO_HYB_OP_WRITE        0u
#define GNO_HYB_OP_READ         1u

#define GNO_HYB_MODE_POSIX      0u
#define GNO_HYB_MODE_V48_SPARSE 1u
#define GNO_HYB_MODE_V49_HYBRID 2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoHybIpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoHybCapEntry;

typedef struct {
    uint32_t table_bits;      /* Initial L1 log2(cap): 10..15 */
    uint32_t rho_thresh_pct;  /* Adaptive compaction trigger %: 125, 150, 200, 999 */
    uint32_t promote_thresh;  /* Sparse->Dense page promotion dirty-word threshold: 16, 32, 64, 128, 999 */
    uint32_t headroom_pct;    /* Scale-invariant predictive headroom %: 105, 120, 140 */
    uint32_t damping_exp;     /* Sub-linear scaling exponent x100: 75, 85, 100 */
    uint32_t hash_fn;         /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t ipc_ring_bits;   /* 6, 8, 10 */
} GnoHybConfig;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;
    double   elapsed_us;
    double   ipc_us;
    double   ckpt_us;
    double   recover_us;
    double   m_ops_per_sec;
    uint64_t read_xor_64;
    uint64_t ipc_xor_64;
    uint64_t recovered_xor_64;
    uint64_t retained_bytes;
    uint64_t written_bytes;
    uint64_t ipc_payload_copied_bytes;
    uint64_t pages_promoted_exec;
    uint64_t pages_promoted_rec;
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoHybBenchResult;

#endif /* GNO_KERNEL_ABI_V49_H */
