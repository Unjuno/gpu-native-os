/* GPU-Native OS v5.4 ABI: 64B L2-Sector Bitmap, Inline-Epoch PackedKV & O(1) Slot-Direct Undo (GNO-SECTOR)
 *
 * First-principles advances from v5.3 (`GNO-CLINE`) empirical post-mortem:
 *   1. Execution Phase Dominance (~62–66% of v5.3 total runtime):
 *        - Fold `epoch_stamp` directly into `PackedKV54` (replacing 4B `_pad` inside the 16B entry),
 *          eliminating the separate 128 KiB `epoch_stamp[]` array and cutting random L2 cache touches
 *          per sparse write from 3 arrays to 2.
 *        - Zero-probe O(1) slot-direct undo on transaction abort (safe under mid-tx page promotion).
 *        - Guard 8 KiB `dense[]` pointer tables with `dense_cnt != 0` so sparse ASIDs never pollute L1D.
 *        - Adaptive sparse-list reset (`O(active_pages)` when `< 128` pages touched vs vectorized `memset`).
 *   2. 64-Byte (8-Word) GPU L2-Sector Dirty Bitmap (`uint64_t sector_dirty_bm[1024]`, 8 KiB L1-resident):
 *        - Matches GPU L2 2x32B sector transactions and x86 64B cache lines; halves remaining false-positive
 *          sparse hash probes vs v5.3's 128B line bitmap across reads, zero-copy IPC (`8 x 8`-word sectors),
 *          and crash recovery verification.
 *   3. Structural Policy Search Space (`filter_gran` in {page, 128B-line, 64B-sector} x `load_factor_pct` in {40, 55, 70}):
 *        - Directly tests v5.3's hypothesis on whether high-variance structural knobs enable multi-fidelity
 *          UCB successive halving to outperform single-fidelity `mo_thompson` under matched wall-clock budget.
 *   4. Head-to-head modes on E = 8 periodic checkpoint + cross-ASID IPC + crash recovery:
 *        - Mode 0: `posix_pipe_criu`  (4 KiB CoW + CRIU + double-copy POSIX pipe, 1T)
 *        - Mode 1: `v53_cline_ref`    (v5.3 128B cache-line bitmap reference, 2T)
 *        - Mode 2: `v54_sector_fast`  (v5.4 inline-epoch + slot-undo + sparse-reset + configurable filter_gran/load_factor, 2T)
 */
#ifndef GNO_KERNEL_ABI_V54_H
#define GNO_KERNEL_ABI_V54_H

#include <stdint.h>

#define GNO_SECTOR_MAX_WORKERS     64u
#define GNO_SECTOR_NUM_ASIDS       16u
#define GNO_SECTOR_GEN1_END        6u
#define GNO_SECTOR_NUM_PAGES       1024u
#define GNO_SECTOR_WORDS_PER_PAGE  512u
#define GNO_SECTOR_PAGE_BYTES      4096u
#define GNO_SECTOR_TX_BATCH        64u
#define GNO_SECTOR_NUM_CKPTS       8u
#define GNO_SECTOR_SLICE_WORDS     64u
#define GNO_SECTOR_MAX_DENSE_POOL  256u

#define GNO_SECTOR_PERM_R          1u
#define GNO_SECTOR_PERM_W          2u
#define GNO_SECTOR_PERM_PRESENT    8u

#define GNO_SECTOR_CAP_R           1u
#define GNO_SECTOR_CAP_CONSUME     4u

#define GNO_SECTOR_OP_WRITE        0u
#define GNO_SECTOR_OP_READ         1u

#define GNO_SECTOR_MODE_POSIX      0u
#define GNO_SECTOR_MODE_V53_CLINE  1u
#define GNO_SECTOR_MODE_V54_SECTOR 2u

#define GNO_FILTER_PAGE_4KB        0u
#define GNO_FILTER_LINE_128B       1u
#define GNO_FILTER_SECTOR_64B      2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoSectorIpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoSectorCapEntry;

typedef struct {
    uint32_t rho_thresh_pct;   /* Adaptive compaction trigger %: 125, 150, 200 */
    uint32_t promote_thresh;   /* Absolute density floor d_min: 8, 16, 32, 64 */
    uint32_t skew_mult;        /* Scale-invariant concentration multiplier kappa: 0 (raw), 8, 12, 16, 24 */
    uint32_t pre_promote_rec;  /* 1 = adaptive two-pass pre-promoted recovery, 0 = lazy */
    uint32_t headroom_pct;     /* Predictive sizing headroom %: 105, 120, 140 */
    uint32_t hash_fn;          /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t ipc_ring_bits;    /* 6, 8, 10 */
    uint32_t filter_gran;      /* 0 = 4 KiB page, 1 = 128B (16W) line, 2 = 64B (8W) sector */
    uint32_t load_factor_pct;  /* Hash table load factor %: 40, 55, 70 */
} GnoSectorConfig;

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
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoSectorBenchResult;

#endif /* GNO_KERNEL_ABI_V54_H */
