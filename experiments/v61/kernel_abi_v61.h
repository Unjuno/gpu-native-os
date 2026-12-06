/* GPU-Native OS v6.1 ABI: 256B 16-Way AVX-512 SIMD16 Arena, Software-Pipelined Prefetch,
 * Branchless Dense Fast-Path & Scale-Invariant Minimax Bandit (`GNO-PIPE16`)
 *
 * First-principles advances from v6.0 (`GNO-WIDE8`, PR #28) empirical post-mortem:
 *   1. 256B Cache-Line-Aligned 16-Way Bucket (`Bucket16_61`) vs 128B 8-Way (`Bucket8_61`):
 *        - `uint32_t key_gen[16]` = 64 B = exact 1 x86_64 cache line = exact 2 GPU L2 sectors
 *          (100% tag sector efficiency on both CPU & GPU), probed in a single AVX-512
 *          `_mm512_cmpeq_epi32_mask` instruction (zero FP/INT cross-domain movemask stall).
 *        - `Bucket8_61` also upgrades to AVX-512VL `_mm256_cmpeq_epi32_mask` (with portable
 *          AVX2 / SSE2 / scalar fallbacks).
 *        - Identical 512 KiB arena footprint (`2048 x 256B == 4096 x 128B`).
 *   2. Software-Pipelined Prefetch (`prefetch_dist in {0, 4, 8}`):
 *        - Issues `__builtin_prefetch` PF_DIST operations ahead on target `buckets[h]` and
 *          `root_pages[pg][off]` across Phase 0, Phase 1, and Recovery replay loops.
 *        - GPU dual: 2-stage async `cp.async` / L2 tag-sector prefetching.
 *   3. Branchless Dense-Page Fast-Path (`hot_overwrite` bottleneck):
 *        - Removes cold-branch hint misprediction on `di != 0u` and converts dirty/epoch
 *          bitmap counter updates to branchless bitwise operations + conditional moves.
 *   4. Scale-Invariant Minimax Bandit (`mm_nig_ts_v61`):
 *        - Fixes v6.0 H3's negative finding (`promote_thresh=64` scale-shift hazard at N=24k
 *          and `k_init=5` warm-start exhaustion) via 2-scale training proxy (regime 2 at
 *          N=46,080), `k_init=3` pairs (12 adaptive runs), and explicit `way * lf` interaction.
 */
#ifndef GNO_KERNEL_ABI_V61_H
#define GNO_KERNEL_ABI_V61_H

#include <stdint.h>

#define GNO_PIPE16_MAX_WORKERS     64u
#define GNO_PIPE16_NUM_ASIDS       16u
#define GNO_PIPE16_GEN1_END        6u
#define GNO_PIPE16_NUM_PAGES       1024u
#define GNO_PIPE16_WORDS_PER_PAGE  512u
#define GNO_PIPE16_PAGE_BYTES      4096u
#define GNO_PIPE16_TX_BATCH        64u
#define GNO_PIPE16_NUM_CKPTS       8u
#define GNO_PIPE16_SLICE_WORDS     64u
#define GNO_PIPE16_MAX_DENSE_POOL  256u

#define GNO_PIPE16_KEY_BITS        19u
#define GNO_PIPE16_KEY_MASK        ((1u << GNO_PIPE16_KEY_BITS) - 1u)
#define GNO_PIPE16_GEN_MAX         8191u

#define GNO_PIPE16_PERM_R          1u
#define GNO_PIPE16_PERM_W          2u
#define GNO_PIPE16_PERM_PRESENT    8u

#define GNO_PIPE16_CAP_R           1u
#define GNO_PIPE16_CAP_CONSUME     4u

#define GNO_PIPE16_OP_WRITE        0u
#define GNO_PIPE16_OP_READ         1u

#define GNO_PIPE16_MODE_POSIX      0u
#define GNO_PIPE16_MODE_PIPE16     1u

#define GNO_PIPE16_FILTER_PAGE     0u
#define GNO_PIPE16_FILTER_LINE128  1u
#define GNO_PIPE16_FILTER_SECTOR64 2u

#define GNO_PIPE16_PROBE_LINEAR    0u
#define GNO_PIPE16_PROBE_QUAD      1u
#define GNO_PIPE16_PROBE_ADAPTIVE  2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoPipe16IpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoPipe16CapEntry;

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
    uint32_t bucket_way;      /* 8 = 128B Bucket8, 16 = 256B Bucket16 */
    uint32_t prefetch_dist;   /* 0 = off, 4 or 8 ops ahead */
} GnoPipe16Config;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;
    uint32_t bucket_way_used;
    uint32_t prefetch_dist_used;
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
} GnoPipe16BenchResult;

#endif /* GNO_KERNEL_ABI_V61_H */
