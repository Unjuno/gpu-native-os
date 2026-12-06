/* GPU-Native OS v5.8 ABI: Hybrid SoA-HotSplit Page Metadata + Adaptive Probing (GNO-SPLIT)
 *
 * First-principles advances from v5.7 (`GNO-FUSE`) empirical post-mortem:
 *   1. Hybrid SoA `sector_bm` (8 KiB) + 8B `ExecMeta58` (8 KiB) + L1-Resident `dense_bm` (128 B):
 *        - Restores 8 pages / 64B cache-line packing on `sector_bm` for sparse IPC & recovery sweeps
 *          (fixing v5.7's 2x AoS cache-line blowup on `massive_sparse`), while keeping `dirty_cnt`,
 *          `epoch_cnt`, and `dense_idx_p1` fused in a single 8B `ExecMeta58` struct.
 *        - Guards sparse reads & IPC via the 128B L1-resident `dense_bm` bitmap so sparse lookups
 *          touch ONLY `sector_bm[pg]` (1 cache line, 8 KiB total working set).
 *   2. Compile-Time Specialized Linear/Quadratic Probing + Runtime Adaptive Selection:
 *        - Eliminates the inner-loop `quad ? step++ : 1u` branch via always-inline specialization.
 *        - `probe_step_mode = 2` (Adaptive) uses Phase-0 observed active-page dispersion to pick
 *          linear probing (`b+1`, hardware prefetch friendly) on uniform sparse tables and
 *          triangular quadratic probing (`b+step`) on skewed/hot tables.
 *   3. Selective 4x ILP Unrolling:
 *        - Uses 4-way ILP only on contiguous 64-word clean/dense slices; keeps tight scalar loops
 *          on short 8-word/16-word chunks to avoid register pressure on memory-bound sparse scans.
 */
#ifndef GNO_KERNEL_ABI_V58_H
#define GNO_KERNEL_ABI_V58_H

#include <stdint.h>

#define GNO_SPLIT_MAX_WORKERS     64u
#define GNO_SPLIT_NUM_ASIDS       16u
#define GNO_SPLIT_GEN1_END        6u
#define GNO_SPLIT_NUM_PAGES       1024u
#define GNO_SPLIT_WORDS_PER_PAGE  512u
#define GNO_SPLIT_PAGE_BYTES      4096u
#define GNO_SPLIT_TX_BATCH        64u
#define GNO_SPLIT_NUM_CKPTS       8u
#define GNO_SPLIT_SLICE_WORDS     64u
#define GNO_SPLIT_MAX_DENSE_POOL  256u

#define GNO_SPLIT_KEY_BITS        19u
#define GNO_SPLIT_KEY_MASK        ((1u << GNO_SPLIT_KEY_BITS) - 1u)
#define GNO_SPLIT_GEN_MAX         8191u

#define GNO_SPLIT_PERM_R          1u
#define GNO_SPLIT_PERM_W          2u
#define GNO_SPLIT_PERM_PRESENT    8u

#define GNO_SPLIT_CAP_R           1u
#define GNO_SPLIT_CAP_CONSUME     4u

#define GNO_SPLIT_OP_WRITE        0u
#define GNO_SPLIT_OP_READ         1u

#define GNO_SPLIT_MODE_POSIX      0u
#define GNO_SPLIT_MODE_SPLIT      1u

#define GNO_SPLIT_FILTER_PAGE     0u
#define GNO_SPLIT_FILTER_LINE128  1u
#define GNO_SPLIT_FILTER_SECTOR64 2u

#define GNO_SPLIT_PROBE_LINEAR    0u
#define GNO_SPLIT_PROBE_QUAD      1u
#define GNO_SPLIT_PROBE_ADAPTIVE  2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoSplitIpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoSplitCapEntry;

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
    uint32_t probe_step_mode;  /* 0 = linear, 1 = quadratic, 2 = adaptive (Phase-0 dispersion) */
} GnoSplitConfig;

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
    uint64_t adaptive_quad_selected; /* Number of ASID phase1/rec runs that chose quadratic probing */
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoSplitBenchResult;

#endif /* GNO_KERNEL_ABI_V58_H */
