/* GPU-Native OS v6.2 ABI (`GNO-VEC16`):
 *   1. 8-Wide AVX-512DQ `mix64_x8` (with 4-Wide AVX2 `mullo_epi64` & Scalar Fallbacks):
 *        - Vectorizes 64-word IPC slices (`xor_slice64_vec`), clean 8/16-word IPC sectors,
 *          and batched 2-page (8-word) recovery verification (`rec_verify_page4_x2_vec`)
 *          with bit-exact modulo-2^64 semantics.
 *   2. Zero-Malloc Per-ASID Persistent Checkpoint Slab (`CkptSlab62`):
 *        - Eliminates ~120 per-checkpoint `malloc/free` calls per run via 64B-aligned
 *          persistent bump slabs inside `GnoVec16Pool` (zero steady-state heap allocs).
 *   3. Bitmap-Gated Dual-Arena Prefetch (`parent_pf_mode in {0, 1}`) & Write `PREFETCHW`:
 *        - On Phase-1 reads, uses L1-hot `sector_bm`/`page_dirty_bm` to prefetch only the
 *          arena (`pa`, `parent_pa`, or `root_pages`) that actually holds the target word,
 *          preserving dense-skip protection on `hot_overwrite`.
 *   4. Calibrated Early-Pruning Structured Bandit (`mm_nig_ts_v62`, d = 13, |X| = 3,888):
 *        - Tightened NIG prior (`a0=2.5, b0=0.005`), epistemic minimax lower-bound pruning
 *          (`avg_distinct >= 11` in B=18), and vectorized BLAS GEMV (`avg_wall_ms <= 70 ms`).
 */
#ifndef GNO_KERNEL_ABI_V62_H
#define GNO_KERNEL_ABI_V62_H

#include <stdint.h>

#define GNO_VEC16_MAX_WORKERS     64u
#define GNO_VEC16_NUM_ASIDS       16u
#define GNO_VEC16_GEN1_END        6u
#define GNO_VEC16_NUM_PAGES       1024u
#define GNO_VEC16_WORDS_PER_PAGE  512u
#define GNO_VEC16_PAGE_BYTES      4096u
#define GNO_VEC16_TX_BATCH        64u
#define GNO_VEC16_NUM_CKPTS       8u
#define GNO_VEC16_SLICE_WORDS     64u
#define GNO_VEC16_MAX_DENSE_POOL  256u

#define GNO_VEC16_KEY_BITS        19u
#define GNO_VEC16_KEY_MASK        ((1u << GNO_VEC16_KEY_BITS) - 1u)
#define GNO_VEC16_GEN_MAX         8191u

#define GNO_VEC16_PERM_R          1u
#define GNO_VEC16_PERM_W          2u
#define GNO_VEC16_PERM_PRESENT    8u

#define GNO_VEC16_CAP_R           1u
#define GNO_VEC16_CAP_CONSUME     4u

#define GNO_VEC16_OP_WRITE        0u
#define GNO_VEC16_OP_READ         1u

#define GNO_VEC16_MODE_POSIX      0u
#define GNO_VEC16_MODE_VEC16      1u

#define GNO_VEC16_FILTER_PAGE     0u
#define GNO_VEC16_FILTER_LINE128  1u
#define GNO_VEC16_FILTER_SECTOR64 2u

#define GNO_VEC16_PROBE_LINEAR    0u
#define GNO_VEC16_PROBE_QUAD      1u
#define GNO_VEC16_PROBE_ADAPTIVE  2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoVec16IpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoVec16CapEntry;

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
    uint32_t parent_pf_mode;  /* 0 = v6.1 single-arena prefetch, 1 = bitmap-gated dual-arena + PREFETCHW */
} GnoVec16Config;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;
    uint32_t bucket_way_used;
    uint32_t prefetch_dist_used;
    uint32_t parent_pf_used;
    uint32_t _pad0;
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
    uint64_t ckpt_slab_allocs;
    uint64_t ckpt_malloc_calls;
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
} GnoVec16BenchResult;

#endif /* GNO_KERNEL_ABI_V62_H */
