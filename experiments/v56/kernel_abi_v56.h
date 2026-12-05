/* GPU-Native OS v5.6 ABI: 64B Cache-Line-Aligned 4-Way SIMD Bucketed Arena (GNO-SIMD4)
 *
 * First-principles advances from v5.5 (`GNO-BATCH`) empirical post-mortem:
 *   1. 64B Cache-Line-Aligned 4-Way SIMD Bucket (`Bucket4_56`):
 *        - Reorganizes `PackedKV55` into 64B-aligned 4-slot SoA-in-AoS buckets:
 *          `{uint32_t key_gen[4]; uint32_t epoch_stamp[4]; uint64_t val[4];}` (exact 64B = 1 cache line).
 *        - Probing loads all 4 `key_gen` tags in a single 128-bit SSE2 `_mm_load_si128` + `_mm_cmpeq_epi32`
 *          instruction (with portable scalar fallback), checking 4 slots in parallel with zero cache-line
 *          crossings for up to 4 collisions (maps to 4-lane sub-warp `__ballot_sync` on SM70+ GPUs).
 *   2. Branchless Fast Path (Prefetch Removal):
 *        - Deletes v5.5's falsified inner-loop `pf_dist` lookahead prefetch branch (`+9.2%` regression
 *          inside L2-resident 256 KiB arenas) and hoists filter-granularity dispatch.
 *   3. Bucket Overflow Telemetry (`bucket_overflows`):
 *        - Exposes exact bucket-overflow probe counts to test whether 4-way buckets unlock higher
 *          load factors (`load_factor_pct = 70%`) without probe-chain blowup.
 *   4. Noise-Resistant Median-of-3 Policy Search:
 *        - Compares `mo_thompson_med3` vs `mo_thompson_1x` vs `random` to test whether variance
 *          reduction improves unseen holdout generalization.
 */
#ifndef GNO_KERNEL_ABI_V56_H
#define GNO_KERNEL_ABI_V56_H

#include <stdint.h>

#define GNO_SIMD4_MAX_WORKERS     64u
#define GNO_SIMD4_NUM_ASIDS       16u
#define GNO_SIMD4_GEN1_END        6u
#define GNO_SIMD4_NUM_PAGES       1024u
#define GNO_SIMD4_WORDS_PER_PAGE  512u
#define GNO_SIMD4_PAGE_BYTES      4096u
#define GNO_SIMD4_TX_BATCH        64u
#define GNO_SIMD4_NUM_CKPTS       8u
#define GNO_SIMD4_SLICE_WORDS     64u
#define GNO_SIMD4_MAX_DENSE_POOL  256u

#define GNO_SIMD4_KEY_BITS        19u
#define GNO_SIMD4_KEY_MASK        ((1u << GNO_SIMD4_KEY_BITS) - 1u)
#define GNO_SIMD4_GEN_MAX         8191u

#define GNO_SIMD4_PERM_R          1u
#define GNO_SIMD4_PERM_W          2u
#define GNO_SIMD4_PERM_PRESENT    8u

#define GNO_SIMD4_CAP_R           1u
#define GNO_SIMD4_CAP_CONSUME     4u

#define GNO_SIMD4_OP_WRITE        0u
#define GNO_SIMD4_OP_READ         1u

#define GNO_SIMD4_MODE_POSIX      0u
#define GNO_SIMD4_MODE_SIMD4      1u

#define GNO_SIMD4_FILTER_PAGE     0u
#define GNO_SIMD4_FILTER_LINE128  1u
#define GNO_SIMD4_FILTER_SECTOR64 2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoSimd4IpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoSimd4CapEntry;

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
} GnoSimd4Config;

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
} GnoSimd4BenchResult;

#endif /* GNO_KERNEL_ABI_V56_H */
