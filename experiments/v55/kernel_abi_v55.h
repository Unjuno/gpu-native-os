/* GPU-Native OS v5.5 ABI: Unified 1-Cache-Line `key_gen` PackedKV & Batch MLP Prefetching (GNO-BATCH)
 *
 * First-principles advances from v5.4 (`GNO-SECTOR`) empirical post-mortem:
 *   1. Unified 1-Cache-Line Hash Entry (`PackedKV55`: 16 B = `{key_gen, epoch_stamp, val}`):
 *        - Since `raw_key` is 19 bits (`1024 pages x 512 words`), packing a 13-bit generation tag
 *          (`1..8191`) into bits 19..31 of `key_gen` completely deletes the separate 128 KiB `stamp[]`
 *          array (saving another 896 KiB across 7 persistent arenas; 1.75 MiB total since v5.3).
 *        - Cuts random L2/L3 cache-line fetches per sparse write and recovery insert from 2 arrays to 1
 *          (3x reduction since v5.3), and maps to a single 128-bit coalesced `LDG.E.128` on SM70+ GPUs.
 *   2. Transaction-Batch Memory-Level Parallelism (`pf_dist` lookahead prefetching):
 *        - Prefetches `kv[slot]` `pf_dist` ops ahead inside 64-op transaction batches and recovery replay
 *          to overlap independent L2/L3 cache misses (CPU analog of GPU warp-level latency hiding).
 *   3. Hot-Header `PackedArena55` Struct Layout:
 *        - Places `kv`, `active_mask`, `gen`, `dense_cnt`, `page_dirty_bm[16]`, and `dense_bm[16]`
 *          at cache-line 0 ahead of the 8 KiB `sector_dirty_bm[1024]` array to reclaim v5.4's
 *          +28 us `hot_overwrite` recovery stride cost.
 *   4. Single-Fidelity Policy Search (`mo_thompson` vs `mo_ucb` vs `random`):
 *        - Retires low-N multi-fidelity screening (falsified in v5.3/v5.4 due to scale-dependent rank
 *          inversion) and evaluates `pf_dist` x `filter_gran` x `load_factor_pct` at full density.
 */
#ifndef GNO_KERNEL_ABI_V55_H
#define GNO_KERNEL_ABI_V55_H

#include <stdint.h>

#define GNO_BATCH_MAX_WORKERS     64u
#define GNO_BATCH_NUM_ASIDS       16u
#define GNO_BATCH_GEN1_END        6u
#define GNO_BATCH_NUM_PAGES       1024u
#define GNO_BATCH_WORDS_PER_PAGE  512u
#define GNO_BATCH_PAGE_BYTES      4096u
#define GNO_BATCH_TX_BATCH        64u
#define GNO_BATCH_NUM_CKPTS       8u
#define GNO_BATCH_SLICE_WORDS     64u
#define GNO_BATCH_MAX_DENSE_POOL  256u

#define GNO_BATCH_KEY_BITS        19u
#define GNO_BATCH_KEY_MASK        ((1u << GNO_BATCH_KEY_BITS) - 1u)
#define GNO_BATCH_GEN_MAX         8191u

#define GNO_BATCH_PERM_R          1u
#define GNO_BATCH_PERM_W          2u
#define GNO_BATCH_PERM_PRESENT    8u

#define GNO_BATCH_CAP_R           1u
#define GNO_BATCH_CAP_CONSUME     4u

#define GNO_BATCH_OP_WRITE        0u
#define GNO_BATCH_OP_READ         1u

#define GNO_BATCH_MODE_POSIX      0u
#define GNO_BATCH_MODE_UNIFIED    1u

#define GNO_BATCH_FILTER_PAGE     0u
#define GNO_BATCH_FILTER_LINE128  1u
#define GNO_BATCH_FILTER_SECTOR64 2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoBatchIpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoBatchCapEntry;

typedef struct {
    uint32_t rho_thresh_pct;   /* Adaptive compaction trigger %: 125, 150, 200 */
    uint32_t promote_thresh;   /* Absolute density floor d_min: 8, 16, 32, 64 */
    uint32_t skew_mult;        /* Scale-invariant concentration multiplier kappa: 8, 12, 16, 24 */
    uint32_t pre_promote_rec;  /* 1 = adaptive two-pass pre-promoted recovery, 0 = lazy */
    uint32_t headroom_pct;     /* Predictive sizing headroom %: 105, 120, 140 */
    uint32_t hash_fn;          /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t ipc_ring_bits;    /* 6, 8, 10 */
    uint32_t filter_gran;      /* 0 = 4 KiB page, 1 = 128B line, 2 = 64B sector */
    uint32_t load_factor_pct;  /* Hash table load factor %: 40, 55, 70 */
    uint32_t pf_dist;          /* Batch lookahead prefetch distance: 0, 4, 8, 12 */
} GnoBatchConfig;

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
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoBatchBenchResult;

#endif /* GNO_KERNEL_ABI_V55_H */
