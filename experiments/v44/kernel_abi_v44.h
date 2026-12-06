/* GPU-Native OS v4.4 ABI: Unified VM + Hierarchical CoW + Zero-Freeze Sparse Checkpointing (GNO-SNAP)
 *
 * First-principles unification:
 *   - Fuses v4.2 Epoch-Tagged Warp-TLB permissions (R/W/PRESENT, 0-IPI mprotect) with
 *     v4.3 2-tier sparse epoch-tagged CoW delta overlay across a 3-generation fork tree:
 *       root(0) -> Gen-1(1..5) -> Gen-2(6..15)
 *   - Zero-Freeze Incremental Checkpointing: serializes only 16B sparse committed delta records
 *     into an integrity-checked flat snapshot stream instead of 4 KiB dirty-page CRIU dumps.
 *   - Deterministic Mid-Flight Crash Recovery: wipes volatile RAM and rebuilds exact 64-bit
 *     multi-ASID state strictly from the persisted snapshot log + immutable root base image.
 */
#ifndef GNO_KERNEL_ABI_V44_H
#define GNO_KERNEL_ABI_V44_H

#include <stdint.h>

#define GNO_SNAP_MAX_WORKERS     64u
#define GNO_SNAP_NUM_ASIDS       16u    /* 0=root, 1..5=Gen-1, 6..15=Gen-2 */
#define GNO_SNAP_GEN1_END        6u
#define GNO_SNAP_NUM_PAGES       1024u  /* 1,024 x 4 KiB = 4 MiB base image */
#define GNO_SNAP_WORDS_PER_PAGE  512u
#define GNO_SNAP_PAGE_BYTES      4096u
#define GNO_SNAP_TX_BATCH        64u
#define GNO_SNAP_TLB_ENTRIES     64u

#define GNO_SNAP_PERM_R          1u
#define GNO_SNAP_PERM_W          2u
#define GNO_SNAP_PERM_PRESENT    8u

#define GNO_SNAP_OP_WRITE        0u
#define GNO_SNAP_OP_READ         1u

#define GNO_SNAP_MODE_CRIU_4K    0u     /* POSIX 4 KiB CoW + 4 KiB dirty-page checkpoint & recovery (1T) */
#define GNO_SNAP_MODE_DELTA_1T   1u     /* GNO-SNAP unified VM + CoW + sparse checkpoint (1T) */
#define GNO_SNAP_MODE_UNIFIED_MP 2u     /* GNO-SNAP multi-worker + auto-tuned Warp-TLB & delta (2T) */

typedef struct {
    uint32_t asid;
    uint32_t raw_key;   /* (vpage << 9) | word_idx */
    uint64_t val;
} GnoSnapRecord; /* 16 bytes exact */

typedef struct {
    uint32_t table_bits;      /* log2(L1 delta capacity): 10..15 */
    uint32_t hash_fn;         /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t tlb_bits;        /* log2(Warp-TLB entries): 4, 5, 6 (16, 32, 64) */
    uint32_t tile_size;       /* 1, 2, 4 ASIDs per worker quantum */
    uint32_t prefetch_dist;   /* 0, 4, 8, 16 */
} GnoSnapConfig;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;          /* 0 = train_unified, 1 = multi_gen_fork_snap, 2 = crash_storm_mprotect */
    double   elapsed_us;      /* Total exec + checkpoint + crash recovery time */
    double   ckpt_us;         /* Checkpoint serialization time */
    double   recover_us;      /* Crash recovery time from persisted snapshot */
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
} GnoSnapBenchResult;

#endif /* GNO_KERNEL_ABI_V44_H */
