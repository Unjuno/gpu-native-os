/* GPU-Native OS v5.1 ABI: Scale-Invariant Dual-Gate Promotion & Unified Packed Arena (GNO-SCALE)
 *
 * Root-cause fixes from v5.0 empirical post-mortem:
 *   1. Scale-Invariant Dual-Gate Page Promotion (`promote_thresh` + `skew_mult`):
 *        - Promotes page `p` iff `dirty(p) >= promote_thresh` AND
 *          `dirty(p) * NUM_PAGES >= skew_mult * total_unique_dirty`.
 *        - Eliminates v5.0's low-fidelity scale-shift hazard (1,394 false promotions when
 *          raw `promote_thresh = 8` scaled from N=15,360 to N=184,320 sparse workloads).
 *   2. Unified Cache-Line-Packed 16-Byte Generation-Stamped Arena (`PackedArena`):
 *        - Packs `{uint32_t stamp; uint32_t key; uint64_t val;}` (16 B = 4 slots / 64 B cache line)
 *          cutting random probe cache-line touches from 3 (SoA) to 1.
 *        - Extends per-worker persistent zero-alloc arena to BOTH Phase 1 execution AND recovery:
 *          achieves `exec_p1_alloc_calls == 0`, `exec_p1_rehashes == 0`, `recovery_alloc_calls == 0`.
 *   3. Zero-Cost Checkpoint Metadata Hint (`max_pg_dirty`) -> O(1) Adaptive Pass-0 Skip:
 *        - Records `max_pg_dirty` during checkpoint emission; recovery skips the 2 KiB histogram
 *          pass in O(1) whenever no page can satisfy the dual-gate promotion predicate.
 *   4. Head-to-head modes on E = 8 periodic checkpoint + cross-ASID IPC + crash recovery:
 *        - Mode 0: `posix_pipe_criu`  (4 KiB CoW + CRIU + double-copy POSIX pipe, 1T)
 *        - Mode 1: `v50_arena_raw`    (v5.0 3-array recovery arena + Phase-1 malloc/free, 2T)
 *        - Mode 2: `v51_scale_packed` (v5.1 unified 16B packed Exec+Rec arena + dual-gate + O(1) skip, 2T)
 */
#ifndef GNO_KERNEL_ABI_V51_H
#define GNO_KERNEL_ABI_V51_H

#include <stdint.h>

#define GNO_SCALE_MAX_WORKERS     64u
#define GNO_SCALE_NUM_ASIDS       16u
#define GNO_SCALE_GEN1_END        6u
#define GNO_SCALE_NUM_PAGES       1024u
#define GNO_SCALE_WORDS_PER_PAGE  512u
#define GNO_SCALE_PAGE_BYTES      4096u
#define GNO_SCALE_TX_BATCH        64u
#define GNO_SCALE_NUM_CKPTS       8u
#define GNO_SCALE_SLICE_WORDS     64u
#define GNO_SCALE_MAX_DENSE_POOL  256u  /* Pre-allocated 4 KiB slabs per worker */

#define GNO_SCALE_PERM_R          1u
#define GNO_SCALE_PERM_W          2u
#define GNO_SCALE_PERM_PRESENT    8u

#define GNO_SCALE_CAP_R           1u
#define GNO_SCALE_CAP_CONSUME     4u

#define GNO_SCALE_OP_WRITE        0u
#define GNO_SCALE_OP_READ         1u

#define GNO_SCALE_MODE_POSIX      0u
#define GNO_SCALE_MODE_V50_RAW    1u
#define GNO_SCALE_MODE_V51_SCALE  2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoScaleIpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoScaleCapEntry;

typedef struct {
    uint32_t table_bits;       /* Initial Phase-0 L1 log2(cap): 10..14 */
    uint32_t rho_thresh_pct;   /* Adaptive compaction trigger %: 125, 150, 200, 999 */
    uint32_t promote_thresh;   /* Absolute density floor d_min: 8, 16, 32, 64, 999 */
    uint32_t skew_mult;        /* Scale-invariant concentration multiplier kappa: 0 (raw), 4, 8, 16 */
    uint32_t pre_promote_rec;  /* 1 = adaptive two-pass pre-promoted recovery, 0 = lazy */
    uint32_t headroom_pct;     /* Predictive sizing headroom %: 105, 120, 140 */
    uint32_t hash_fn;          /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t ipc_ring_bits;    /* 6, 8, 10 */
} GnoScaleConfig;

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
    uint64_t exec_p1_alloc_calls;
    uint64_t recovery_alloc_calls;
    uint64_t rec_pass0_skips;
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoScaleBenchResult;

#endif /* GNO_KERNEL_ABI_V51_H */
