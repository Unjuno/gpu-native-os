/* GPU-Native OS v5.0 ABI: Persistent Worker Pool & Zero-Allocation Slab-Arena Recovery (GNO-ARENA)
 *
 * Root-cause fixes from v4.9 empirical post-mortem:
 *   1. Persistent Megakernel Worker Pool (`GnoArenaPool`):
 *        - Eliminates per-phase `pthread_create`/`pthread_join` overhead (~60-120 us) by keeping
 *          worker threads resident across DAG execution and parallel crash recovery.
 *   2. Per-Worker Generation-Stamped Slab Arena (`WorkerArena`):
 *        - Pre-allocates reusable hash arrays (`stamp[slot] == gen` -> O(1) table reset) and
 *          4 KiB `DensePage` slabs (`dense_pool[]`) once at pool initialization.
 *        - Achieves `recovery_alloc_calls == 0` (zero `malloc`/`calloc`/`free` in recovery).
 *   3. Two-Pass Pre-Promoted Direct-Dense Recovery (`pre_promote_rec`):
 *        - Counts per-page checkpoint records in a 2 KiB stack histogram before replay,
 *          pre-promoting hot pages (`pg_cnt[pg] >= promote_thresh`) so checkpoint records
 *          scatter directly into `dense_pool` with zero hash probes and zero migration scans.
 *   4. Compares head-to-head on E = 8 periodic checkpoint + cross-ASID IPC + crash recovery:
 *        - Mode 0: `posix_pipe_criu`    (4 KiB CoW + CRIU + double-copy POSIX pipe, 1T)
 *        - Mode 1: `v49_alloc_mp_rec`   (v4.9 fresh pthreads + per-page calloc/free recovery, 2T)
 *        - Mode 2: `v50_arena_mp_rec`   (v5.0 persistent pool + zero-alloc slab arena + pre-promoted recovery, 2T)
 */
#ifndef GNO_KERNEL_ABI_V50_H
#define GNO_KERNEL_ABI_V50_H

#include <stdint.h>

#define GNO_ARENA_MAX_WORKERS     64u
#define GNO_ARENA_NUM_ASIDS       16u
#define GNO_ARENA_GEN1_END        6u
#define GNO_ARENA_NUM_PAGES       1024u
#define GNO_ARENA_WORDS_PER_PAGE  512u
#define GNO_ARENA_PAGE_BYTES      4096u
#define GNO_ARENA_TX_BATCH        64u
#define GNO_ARENA_NUM_CKPTS       8u
#define GNO_ARENA_SLICE_WORDS     64u
#define GNO_ARENA_MAX_DENSE_POOL  256u  /* Pre-allocated 4 KiB slabs per worker */

#define GNO_ARENA_PERM_R          1u
#define GNO_ARENA_PERM_W          2u
#define GNO_ARENA_PERM_PRESENT    8u

#define GNO_ARENA_CAP_R           1u
#define GNO_ARENA_CAP_CONSUME     4u

#define GNO_ARENA_OP_WRITE        0u
#define GNO_ARENA_OP_READ         1u

#define GNO_ARENA_MODE_POSIX      0u
#define GNO_ARENA_MODE_V49_ALLOC  1u
#define GNO_ARENA_MODE_V50_ARENA  2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoArenaIpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoArenaCapEntry;

typedef struct {
    uint32_t table_bits;       /* Initial L1 log2(cap): 10..15 */
    uint32_t rho_thresh_pct;   /* Adaptive compaction trigger %: 125, 150, 200, 999 */
    uint32_t promote_thresh;   /* Sparse->Dense page promotion dirty-word threshold: 8, 16, 32, 64, 999 */
    uint32_t pre_promote_rec;  /* 1 = two-pass pre-promoted direct-dense recovery, 0 = lazy */
    uint32_t headroom_pct;     /* Scale-invariant predictive headroom %: 105, 120, 140 */
    uint32_t hash_fn;          /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t ipc_ring_bits;    /* 6, 8, 10 */
} GnoArenaConfig;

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
    uint64_t recovery_alloc_calls;
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoArenaBenchResult;

#endif /* GNO_KERNEL_ABI_V50_H */
