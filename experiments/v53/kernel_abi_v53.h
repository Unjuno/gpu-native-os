/* GPU-Native OS v5.3 ABI: 128-Byte Cache-Line Dirty Bitmap & Combined-Clean Recovery (GNO-CLINE)
 *
 * First-principles advances from v5.2 (`GNO-ZERO`) empirical post-mortem:
 *   1. 128-Byte (16-Word) Cache-Line Dirty Bitmap (`uint32_t line_dirty_bm[1024]`, 4 KiB L1-resident):
 *        - Matches GPU 128B L1/L2 cache line & warp-coalesced transaction width (16 x 8B words).
 *        - On sparse workloads (massive_sparse, mixed_skew), ~80% of 128B lines on dirty pages are
 *          completely clean, skipping ~80% of sparse hash-table probes during zero-copy IPC slice
 *          consumption (4 x 16-word chunks), Phase-1 reads, and crash recovery verification.
 *   2. 128-Byte Combined-Clean Page Bitmap Fast-Path (`dense_bm[16] | page_dirty_bm[16]`):
 *        - Eliminates v5.2's +78.6 us `hot_overwrite` recovery regression by checking a single 128B
 *          combined child+parent dirty/dense bitmask before touching 8 KiB `dense[]` pointer tables.
 *   3. Wall-Clock-Matched UCB Successive Halving (`mo_mf_ucb_halving`):
 *        - Addresses v5.2's finding that 3-regime multi-fidelity spent 1.51x more search wall time
 *          than single-fidelity `mo_thompson`, by tightening Stage-0 screening budget.
 *   4. Head-to-head modes on E = 8 periodic checkpoint + cross-ASID IPC + crash recovery:
 *        - Mode 0: `posix_pipe_criu`  (4 KiB CoW + CRIU + double-copy POSIX pipe, 1T)
 *        - Mode 1: `v52_zero_pagebm`  (v5.2 all-phase zero-alloc with page-level dirty bitmap, 2T)
 *        - Mode 2: `v53_cline_fast`   (v5.3 all-phase zero-alloc + 128B line bitmap + combined-clean rec, 2T)
 */
#ifndef GNO_KERNEL_ABI_V53_H
#define GNO_KERNEL_ABI_V53_H

#include <stdint.h>

#define GNO_CLINE_MAX_WORKERS     64u
#define GNO_CLINE_NUM_ASIDS       16u
#define GNO_CLINE_GEN1_END        6u
#define GNO_CLINE_NUM_PAGES       1024u
#define GNO_CLINE_WORDS_PER_PAGE  512u
#define GNO_CLINE_PAGE_BYTES      4096u
#define GNO_CLINE_TX_BATCH        64u
#define GNO_CLINE_NUM_CKPTS       8u
#define GNO_CLINE_SLICE_WORDS     64u
#define GNO_CLINE_MAX_DENSE_POOL  256u

#define GNO_CLINE_PERM_R          1u
#define GNO_CLINE_PERM_W          2u
#define GNO_CLINE_PERM_PRESENT    8u

#define GNO_CLINE_CAP_R           1u
#define GNO_CLINE_CAP_CONSUME     4u

#define GNO_CLINE_OP_WRITE        0u
#define GNO_CLINE_OP_READ         1u

#define GNO_CLINE_MODE_POSIX      0u
#define GNO_CLINE_MODE_V52_PAGEBM 1u
#define GNO_CLINE_MODE_V53_CLINE  2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoClineIpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoClineCapEntry;

typedef struct {
    uint32_t rho_thresh_pct;   /* Adaptive compaction trigger %: 125, 150, 200 */
    uint32_t promote_thresh;   /* Absolute density floor d_min: 8, 16, 32, 64 */
    uint32_t skew_mult;        /* Scale-invariant concentration multiplier kappa: 0 (raw), 8, 12, 16, 24 */
    uint32_t pre_promote_rec;  /* 1 = adaptive two-pass pre-promoted recovery, 0 = lazy */
    uint32_t headroom_pct;     /* Predictive sizing headroom %: 105, 120, 140 */
    uint32_t hash_fn;          /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t ipc_ring_bits;    /* 6, 8, 10 */
} GnoClineConfig;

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
    uint64_t cline_ipc_chunks_skipped;
    uint64_t cline_rec_probes_skipped;
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoClineBenchResult;

#endif /* GNO_KERNEL_ABI_V53_H */
