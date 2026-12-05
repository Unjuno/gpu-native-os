/* GPU-Native OS v4.7 ABI: Adaptive Epoch Compaction & Lock-Free Fork-Tree DAG Scheduler (GNO-COMPACT)
 *
 * Root-cause fixes from v4.6 empirical post-mortem:
 *   1. Bounds long-chain (E = 8 periodic checkpoints) crash-recovery latency and retained snapshot
 *      storage via Write-Amplification-Triggered Compaction (`rho_pct = chain_recs * 100 / l1.count`):
 *        - On hot overwrite workloads (rho >= rho_thresh_pct): compacts superseded epochs into a single
 *          deduplicated base segment directly from L1 dirty_slots[] and reclaims old delta segments.
 *        - On sparse append-mostly workloads (rho < rho_thresh_pct): emits compact O(K_epoch_dirty)
 *          deltas with zero wasted compaction work.
 *   2. Eliminates the global Phase-0 -> Phase-1 barrier via a lock-free Fork-Tree DAG Ready Queue:
 *      the moment Gen-1 ASID p finishes its fork wave, it publishes gen1_fork_l1[p] and immediately
 *      enqueues itself (Phase 1) and its 2 Gen-2 children without waiting for slower Gen-1 siblings.
 *   3. Compares head-to-head on E = 8 periodic checkpoint + hard-crash recovery workloads:
 *        - Mode 0: `posix_criu_4k`         (4 KiB CoW + 8x full 4 KiB dirty-page CRIU dumps, 1T)
 *        - Mode 1: `v46_uncompacted_mp`    (v4.6 8-epoch uncompacted delta chain + global barrier, 2T)
 *        - Mode 2: `gno_compact_mp`        (v4.7 adaptive rho-triggered compaction + lock-free DAG, 2T)
 */
#ifndef GNO_KERNEL_ABI_V47_H
#define GNO_KERNEL_ABI_V47_H

#include <stdint.h>

#define GNO_COMPACT_MAX_WORKERS     64u
#define GNO_COMPACT_NUM_ASIDS       16u    /* 0=root, 1..5=Gen-1, 6..15=Gen-2 */
#define GNO_COMPACT_GEN1_END        6u
#define GNO_COMPACT_NUM_PAGES       1024u
#define GNO_COMPACT_WORDS_PER_PAGE  512u
#define GNO_COMPACT_PAGE_BYTES      4096u
#define GNO_COMPACT_TX_BATCH        64u
#define GNO_COMPACT_TLB_ENTRIES     64u
#define GNO_COMPACT_NUM_CKPTS       8u     /* 8 periodic checkpoints */

#define GNO_COMPACT_PERM_R          1u
#define GNO_COMPACT_PERM_W          2u
#define GNO_COMPACT_PERM_PRESENT    8u

#define GNO_COMPACT_OP_WRITE        0u
#define GNO_COMPACT_OP_READ         1u

#define GNO_COMPACT_MODE_CRIU_4K    0u
#define GNO_COMPACT_MODE_V46_UNCOMP 1u
#define GNO_COMPACT_MODE_V47_COMP   2u

typedef struct {
    uint32_t asid;
    uint32_t raw_key;
    uint64_t val;
} GnoCompactRecord; /* 16 bytes exact */

typedef struct {
    uint32_t table_bits;      /* Initial/fallback L1 log2(cap): 10..15 */
    uint32_t rho_thresh_pct;  /* Adaptive compaction trigger %: 100 (always), 125, 150, 200, 999 (never) */
    uint32_t headroom_pct;    /* Scale-invariant predictive headroom %: 105, 120, 140 */
    uint32_t damping_exp;     /* Sub-linear scaling exponent x100: 75, 85, 100 */
    uint32_t hash_fn;         /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t tlb_bits;        /* 4, 5, 6 */
    uint32_t prefetch_dist;   /* 0, 4, 8, 16 */
} GnoCompactConfig;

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
    uint64_t retained_bytes;
    uint64_t written_bytes;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t tlb_hits;
    uint64_t probe_steps;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
    uint64_t ckpt_slots_scanned;
} GnoCompactBenchResult;

#endif /* GNO_KERNEL_ABI_V47_H */
