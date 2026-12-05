/* GPU-Native OS v5.2 ABI: All-Phase Zero-Alloc & Zero-Rehash Persistent Kernel (GNO-ZERO)
 *
 * Root-cause fixes from v5.1 empirical post-mortem:
 *   1. Persistent Gen-1 Arena Bank (`gen1_arenas[1..5]` in `GnoZeroPool`):
 *        - Eliminates Phase-0 `malloc`/`calloc`/`free` and all 15 Phase-0 rehashes on sparse
 *          workloads (`exec_p0_alloc_calls == 0`, `exec_p1_alloc_calls == 0`,
 *          `recovery_alloc_calls == 0`, `exec_rehashes == 0`, `recovery_rehashes == 0`).
 *   2. L2-Compact 32K Hot-Cold Packed Arena + Conditional Sparse-Epoch Reset:
 *        - Shrinks arena footprint by 2x (`PACKED_ARENA_BITS = 15`, 32,768 slots) and skips
 *          `page_epoch_cnt[1024]` zeroing when `epoch_cnt == 0` (all hot writes hit dense slabs),
 *          eliminating v5.1's 3.6% hot-overwrite bookkeeping overhead.
 *   3. Minimax Scale-Invariant Multi-Fidelity Search (`skew_mult >= 8` floor):
 *        - Eliminates v5.1's partial-skew false promotions on `mixed_skew` (`skew_mult = 4` -> 581
 *          promotions) while preserving 0 false promotions on `massive_sparse`.
 *   4. Head-to-head modes on E = 8 periodic checkpoint + cross-ASID IPC + crash recovery:
 *        - Mode 0: `posix_pipe_criu`  (4 KiB CoW + CRIU + double-copy POSIX pipe, 1T)
 *        - Mode 1: `v51_scale_p0alloc` (v5.1 Phase-0 malloc/rehash + Phase-1/Rec packed arena, 2T)
 *        - Mode 2: `v52_zero_allphase` (v5.2 all-phase zero-alloc / zero-rehash persistent kernel, 2T)
 */
#ifndef GNO_KERNEL_ABI_V52_H
#define GNO_KERNEL_ABI_V52_H

#include <stdint.h>

#define GNO_ZERO_MAX_WORKERS     64u
#define GNO_ZERO_NUM_ASIDS       16u
#define GNO_ZERO_GEN1_END        6u
#define GNO_ZERO_NUM_PAGES       1024u
#define GNO_ZERO_WORDS_PER_PAGE  512u
#define GNO_ZERO_PAGE_BYTES      4096u
#define GNO_ZERO_TX_BATCH        64u
#define GNO_ZERO_NUM_CKPTS       8u
#define GNO_ZERO_SLICE_WORDS     64u
#define GNO_ZERO_MAX_DENSE_POOL  256u

#define GNO_ZERO_PERM_R          1u
#define GNO_ZERO_PERM_W          2u
#define GNO_ZERO_PERM_PRESENT    8u

#define GNO_ZERO_CAP_R           1u
#define GNO_ZERO_CAP_CONSUME     4u

#define GNO_ZERO_OP_WRITE        0u
#define GNO_ZERO_OP_READ         1u

#define GNO_ZERO_MODE_POSIX      0u
#define GNO_ZERO_MODE_V51_P0AL   1u
#define GNO_ZERO_MODE_V52_ZERO   2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoZeroIpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoZeroCapEntry;

typedef struct {
    uint32_t table_bits;       /* Initial Phase-0 log2(cap) for v5.1 baseline: 10..14 */
    uint32_t rho_thresh_pct;   /* Adaptive compaction trigger %: 125, 150, 200 */
    uint32_t promote_thresh;   /* Absolute density floor d_min: 8, 16, 32, 64, 999 */
    uint32_t skew_mult;        /* Scale-invariant concentration multiplier kappa: 0 (raw), 8, 12, 16, 24 */
    uint32_t pre_promote_rec;  /* 1 = adaptive two-pass pre-promoted recovery, 0 = lazy */
    uint32_t headroom_pct;     /* Predictive sizing headroom %: 105, 120, 140 */
    uint32_t hash_fn;          /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t ipc_ring_bits;    /* 6, 8, 10 */
} GnoZeroConfig;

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
    uint64_t exec_p0_alloc_calls;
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
} GnoZeroBenchResult;

#endif /* GNO_KERNEL_ABI_V52_H */
