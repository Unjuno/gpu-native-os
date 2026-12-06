/* GPU-Native OS v5.7 ABI: Fused 16B PageMeta + 64B SIMD4 Buckets + 4x ILP IPC/Recovery (GNO-FUSE)
 *
 * First-principles advances from v5.6 (`GNO-SIMD4`) empirical post-mortem:
 *   1. Fused 16B Per-Page Metadata (`PageMeta57`):
 *        - Merges 4 scattered page-indexed arrays (`sector_dirty_bm[8KiB]`, `page_dirty_cnt[2KiB]`,
 *          `page_epoch_cnt[2KiB]`, `dense[8KiB]` = 20 KiB across 4 memory regions) into a single
 *          16B `PageMeta57` struct (`16 KiB` contiguous, 4 pages per 64B cache line).
 *        - Cuts random metadata cache-line touches from 4 -> 1 per sparse write, 2 -> 1 per read,
 *          and collapses sparse reset to a single 16B clear per touched page.
 *   2. 4-Way ILP-Unrolled `mix64` Chains in Zero-Copy IPC & Recovery Verification:
 *        - Breaks loop-carried XOR dependencies on `acc` / `rxor` using 4 independent accumulators,
 *          allowing out-of-order CPU pipelines (and GPU warp-level ILP) to overlap independent `mix64`
 *          multiplications.
 *   3. Bucket Overflow Probing Ablation (`probe_step_mode`: 0 = linear `b+1`, 1 = quadratic `b+step`):
 *        - Directly tests spatial locality (`b+1` adjacent cache line) vs clustering reduction at
 *          high load factors (`70%`, `80%`).
 *   4. 2-Stage Adaptive Policy Search (`mo_thompson_2stage` vs `mo_thompson_1x` vs `random_1x`):
 *        - Allocates 12 single-eval exploration runs + 2 confirmation runs on top-3 finalists
 *          (exact 18-run budget) to test whether targeted noise filtering beats uniform 1x and med3.
 */
#ifndef GNO_KERNEL_ABI_V57_H
#define GNO_KERNEL_ABI_V57_H

#include <stdint.h>

#define GNO_FUSE_MAX_WORKERS     64u
#define GNO_FUSE_NUM_ASIDS       16u
#define GNO_FUSE_GEN1_END        6u
#define GNO_FUSE_NUM_PAGES       1024u
#define GNO_FUSE_WORDS_PER_PAGE  512u
#define GNO_FUSE_PAGE_BYTES      4096u
#define GNO_FUSE_TX_BATCH        64u
#define GNO_FUSE_NUM_CKPTS       8u
#define GNO_FUSE_SLICE_WORDS     64u
#define GNO_FUSE_MAX_DENSE_POOL  256u

#define GNO_FUSE_KEY_BITS        19u
#define GNO_FUSE_KEY_MASK        ((1u << GNO_FUSE_KEY_BITS) - 1u)
#define GNO_FUSE_GEN_MAX         8191u

#define GNO_FUSE_PERM_R          1u
#define GNO_FUSE_PERM_W          2u
#define GNO_FUSE_PERM_PRESENT    8u

#define GNO_FUSE_CAP_R           1u
#define GNO_FUSE_CAP_CONSUME     4u

#define GNO_FUSE_OP_WRITE        0u
#define GNO_FUSE_OP_READ         1u

#define GNO_FUSE_MODE_POSIX      0u
#define GNO_FUSE_MODE_FUSE       1u

#define GNO_FUSE_FILTER_PAGE     0u
#define GNO_FUSE_FILTER_LINE128  1u
#define GNO_FUSE_FILTER_SECTOR64 2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoFuseIpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoFuseCapEntry;

typedef struct {
    uint32_t rho_thresh_pct;   /* Adaptive compaction trigger %: 125, 150, 200 */
    uint32_t promote_thresh;   /* Absolute density floor d_min: 8, 16, 32, 64 */
    uint32_t skew_mult;        /* Scale-invariant concentration multiplier kappa: 8, 12, 16, 24 */
    uint32_t pre_promote_rec;  /* 1 = adaptive two-pass pre-promoted recovery, 0 = lazy */
    uint32_t headroom_pct;     /* Predictive sizing headroom %: 105, 120, 140 */
    uint32_t hash_fn;          /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t ipc_ring_bits;    /* 6, 8, 10 */
    uint32_t filter_gran;      /* 0 = 4 KiB page, 1 = 128B line, 2 = 64B sector */
    uint32_t load_factor_pct;  /* Hash table load factor %: 40, 55, 70, 80 */
    uint32_t probe_step_mode;  /* 0 = linear (b+1), 1 = quadratic (b+step) */
} GnoFuseConfig;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;
    double   elapsed_us;
    double   exec_us;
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
    uint64_t filter_ipc_chunks_skipped;
    uint64_t filter_rec_probes_skipped;
    uint64_t slot_direct_undos;
    uint64_t sparse_resets;
    uint64_t gen_wraps;
    uint64_t bucket_overflows;
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoFuseBenchResult;

#endif /* GNO_KERNEL_ABI_V57_H */
