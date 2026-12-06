/* GPU-Native OS v6.0 ABI: 128B 8-Way L2-Sector-Aligned SIMD8 Arena, 4x ILP Recovery & Compact-Ordinal Bandit (GNO-WIDE8)
 *
 * First-principles advances from v5.9 (`GNO-HOIST`) empirical post-mortem:
 *   1. 128B Cache-Line-Aligned 8-Way Bucket (`Bucket8_60`):
 *        - `uint32_t key_gen[8]` = 32 B = exact 1 GPU L2 memory sector (100% tag sector efficiency
 *          vs 50% in v5.9's 16 B `Bucket4_59`), zero cross-bucket 128 B L1 false sharing.
 *        - On x86_64 AVX2, probes all 8 slots in a single 256-bit SIMD instruction
 *          (`_mm256_load_si256` + `_mm256_cmpeq_epi32` + `_mm256_movemask_ps`) without touching
 *          the second 64 B cache line (`val[8]`) on negative probes.
 *        - Cuts Poisson spilled-key fraction by 2.28x at LF=70%, 1.84x at LF=80%, 1.69x at LF=85%,
 *          unlocking high-density LF=80%-85% operation.
 *        - Loop-hoisted specialization over `bucket_way in {4, 8}` and `is_quad in {0, 1}` enables
 *          exact controlled ablation inside one binary.
 *   2. 4x ILP Unrolled Recovery Verification:
 *        - Unrolls the 4-sample per-page verification loop into 4 independent XOR chains
 *          (`r0..r3`) to hide 64-bit `mix64` multiply latency across clean and dense pages.
 *   3. Compact-Ordinal + Orthogonal Simplex Minimax NIG-TS (`mm_nig_ts_ord`, d = 11):
 *        - Resolves v5.9's honest negative finding (one-hot d = 29 under-determined at B = 18)
 *          by pruning zero-effect knobs (`ipc_ring_bits`, `headroom_pct`) and using centered
 *          ordinal / inverse-slack / 2D simplex contrast encoding.
 */
#ifndef GNO_KERNEL_ABI_V60_H
#define GNO_KERNEL_ABI_V60_H

#include <stdint.h>

#define GNO_WIDE8_MAX_WORKERS     64u
#define GNO_WIDE8_NUM_ASIDS       16u
#define GNO_WIDE8_GEN1_END        6u
#define GNO_WIDE8_NUM_PAGES       1024u
#define GNO_WIDE8_WORDS_PER_PAGE  512u
#define GNO_WIDE8_PAGE_BYTES      4096u
#define GNO_WIDE8_TX_BATCH        64u
#define GNO_WIDE8_NUM_CKPTS       8u
#define GNO_WIDE8_SLICE_WORDS     64u
#define GNO_WIDE8_MAX_DENSE_POOL  256u

#define GNO_WIDE8_KEY_BITS        19u
#define GNO_WIDE8_KEY_MASK        ((1u << GNO_WIDE8_KEY_BITS) - 1u)
#define GNO_WIDE8_GEN_MAX         8191u

#define GNO_WIDE8_PERM_R          1u
#define GNO_WIDE8_PERM_W          2u
#define GNO_WIDE8_PERM_PRESENT    8u

#define GNO_WIDE8_CAP_R           1u
#define GNO_WIDE8_CAP_CONSUME     4u

#define GNO_WIDE8_OP_WRITE        0u
#define GNO_WIDE8_OP_READ         1u

#define GNO_WIDE8_MODE_POSIX      0u
#define GNO_WIDE8_MODE_WIDE8      1u

#define GNO_WIDE8_FILTER_PAGE     0u
#define GNO_WIDE8_FILTER_LINE128  1u
#define GNO_WIDE8_FILTER_SECTOR64 2u

#define GNO_WIDE8_PROBE_LINEAR    0u
#define GNO_WIDE8_PROBE_QUAD      1u
#define GNO_WIDE8_PROBE_ADAPTIVE  2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoWide8IpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoWide8CapEntry;

typedef struct {
    uint32_t rho_thresh_pct;
    uint32_t promote_thresh;
    uint32_t skew_mult;
    uint32_t pre_promote_rec;
    uint32_t headroom_pct;
    uint32_t hash_fn;
    uint32_t ipc_ring_bits;
    uint32_t filter_gran;
    uint32_t load_factor_pct;
    uint32_t probe_step_mode; /* 0 = linear, 1 = quadratic, 2 = adaptive */
    uint32_t bucket_way;      /* 4 = 64B SSE2 Bucket4, 8 = 128B AVX2 Bucket8 */
} GnoWide8Config;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;
    uint32_t bucket_way_used;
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
    uint64_t adaptive_quad_selected;
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoWide8BenchResult;

#endif /* GNO_KERNEL_ABI_V60_H */
