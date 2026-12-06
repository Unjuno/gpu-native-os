/* GPU-Native OS v4.6 ABI: Online Predictive Table Sizing + Incremental Epoch-Delta Checkpointing (GNO-FLOW)
 *
 * Root-cause fixes from v4.5 empirical post-mortem:
 *   1. Eliminates execution-phase stop-the-world rehash storms (`exec_rehashes`) on unseen scale jumps
 *      by transferring Phase-0 observed working-set density into Phase-1 L1 pre-sizing and performing
 *      single-jump predictive growth (`_l1_grow_to_bits`) when needed.
 *   2. Eliminates redundant cumulative key re-serialization across periodic checkpoints by maintaining
 *      an O(1)-reset epoch-dirty index list (`epoch_dirty_slots[]` + `slot_epoch[]`) and replaying the
 *      compact delta chain into an exactly pre-sized recovery L1 table (`recovery_rehashes == 0`).
 *   3. Compares head-to-head on 3-epoch periodic checkpoint + hard-crash recovery workloads:
 *        - Mode 0: `posix_criu_4k`      (4 KiB CoW + 3x full dirty-page CRIU dumps & recovery, 1T)
 *        - Mode 1: `v45_full_ckpt_mp`   (v4.5 O(K_dirty) full re-dump x3 + static-bits 2x growth, 2T)
 *        - Mode 2: `gno_flow_mp`        (v4.6 online predictive sizing + incremental epoch-delta x3, 2T)
 */
#ifndef GNO_KERNEL_ABI_V46_H
#define GNO_KERNEL_ABI_V46_H

#include <stdint.h>

#define GNO_FLOW_MAX_WORKERS     64u
#define GNO_FLOW_NUM_ASIDS       16u    /* 0=root, 1..5=Gen-1, 6..15=Gen-2 */
#define GNO_FLOW_GEN1_END        6u
#define GNO_FLOW_NUM_PAGES       1024u
#define GNO_FLOW_WORDS_PER_PAGE  512u
#define GNO_FLOW_PAGE_BYTES      4096u
#define GNO_FLOW_TX_BATCH        64u
#define GNO_FLOW_TLB_ENTRIES     64u
#define GNO_FLOW_NUM_CKPTS       3u     /* 3 periodic checkpoints at 35%, 60%, 85% */

#define GNO_FLOW_PERM_R          1u
#define GNO_FLOW_PERM_W          2u
#define GNO_FLOW_PERM_PRESENT    8u

#define GNO_FLOW_OP_WRITE        0u
#define GNO_FLOW_OP_READ         1u

#define GNO_FLOW_MODE_CRIU_4K    0u
#define GNO_FLOW_MODE_V45_FULL   1u
#define GNO_FLOW_MODE_V46_FLOW   2u

typedef struct {
    uint32_t asid;
    uint32_t raw_key;
    uint64_t val;
} GnoFlowRecord; /* 16 bytes exact */

typedef struct {
    uint32_t table_bits;      /* Initial/fallback L1 log2(cap): 10..15 */
    uint32_t headroom_pct;    /* Scale-invariant predictive headroom %: 105, 120, 140 */
    uint32_t damping_exp;     /* Sub-linear scaling exponent x100: 75, 85, 100 */
    uint32_t hash_fn;         /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t tlb_bits;        /* 4, 5, 6 */
    uint32_t tile_size;       /* 1, 2, 4 */
    uint32_t prefetch_dist;   /* 0, 4, 8, 16 */
} GnoFlowConfig;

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
    uint64_t predicted_init_bits_sum;
} GnoFlowBenchResult;

#endif /* GNO_KERNEL_ABI_V46_H */
