/* GPU-Native OS v6.3 ABI (`GNO-FUSE16`):
 *   1. Compact SoA Op Stream (`uint32_t *key_op` + separate `uint64_t *vals`):
 *        - Bit 31 = `is_write`, bits 0..18 = 19-bit `raw_key` (`0x7FFFFu`).
 *        - Cuts READ op-stream bandwidth 6x (24B AoS -> 4B) and WRITE bandwidth 2x (24B -> 12B),
 *          with tail padding eliminating bounds checks in software prefetch.
 *   2. Contiguous 4 MiB `root_flat` (`1024 * 512 * uint64_t`, 2 MiB / 64B aligned):
 *        - Replaces 1,024 heap-allocated `root_pages[p]` pointers with a single flat array
 *          indexed directly by `root_flat[rk]`, eliminating pointer chasing across exec/ipc/recover.
 *   3. Universal 2-Page AVX-512DQ Recovery + 4-Sample `m4` Sector-Mask Fast-Path:
 *        - Pairs clean pages inside partially-dirty 64-page blocks, dense pages, and `m4`-miss
 *          sparse pages into 8-wide AVX-512DQ `rec_verify_page4_x2_vec` (with 4-wide AVX2 &
 *          ILP4 scalar fallbacks), preserving 100% bit-exact ASID state reconstruction.
 *   4. Pruned High-Signal QR-Orthonormalized Huber-NIG Bandit (`mm_nig_ts_v63`, |X| = 1,944, d = 12):
 *        - Drops weak `parent_pf_mode`, uses QR-orthonormalized features (`kappa_2 = 1.0`),
 *          Huber-IRLS precision weights, annealed minimax TS, and S = 10 paired statistical tests.
 */
#ifndef GNO_KERNEL_ABI_V63_H
#define GNO_KERNEL_ABI_V63_H

#include <stdint.h>

#define GNO_FUSE16_MAX_WORKERS     64u
#define GNO_FUSE16_NUM_ASIDS       16u
#define GNO_FUSE16_GEN1_END        6u
#define GNO_FUSE16_NUM_PAGES       1024u
#define GNO_FUSE16_WORDS_PER_PAGE  512u
#define GNO_FUSE16_PAGE_BYTES      4096u
#define GNO_FUSE16_TX_BATCH        64u
#define GNO_FUSE16_NUM_CKPTS       8u
#define GNO_FUSE16_SLICE_WORDS     64u
#define GNO_FUSE16_MAX_DENSE_POOL  256u

#define GNO_FUSE16_KEY_BITS        19u
#define GNO_FUSE16_KEY_MASK        ((1u << GNO_FUSE16_KEY_BITS) - 1u)
#define GNO_FUSE16_OP_WRITE_BIT    0x80000000u
#define GNO_FUSE16_GEN_MAX         8191u

#define GNO_FUSE16_PERM_R          1u
#define GNO_FUSE16_PERM_W          2u
#define GNO_FUSE16_PERM_PRESENT    8u

#define GNO_FUSE16_CAP_R           1u
#define GNO_FUSE16_CAP_CONSUME     4u

#define GNO_FUSE16_MODE_POSIX      0u
#define GNO_FUSE16_MODE_FUSE16     1u

#define GNO_FUSE16_FILTER_PAGE     0u
#define GNO_FUSE16_FILTER_LINE128  1u
#define GNO_FUSE16_FILTER_SECTOR64 2u

#define GNO_FUSE16_PROBE_LINEAR    0u
#define GNO_FUSE16_PROBE_QUAD      1u
#define GNO_FUSE16_PROBE_ADAPTIVE  2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoFuse16IpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoFuse16CapEntry;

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
    uint32_t rec_m4_mode;     /* 0 = v6.2 block-only SIMD rec, 1 = universal 2-page AVX-512DQ + m4 fast-path */
} GnoFuse16Config;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;
    uint32_t bucket_way_used;
    uint32_t prefetch_dist_used;
    uint32_t rec_m4_used;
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
    uint64_t rec_fast_pairs;
    uint64_t rec_m4_fast_pages;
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
} GnoFuse16BenchResult;

#endif /* GNO_KERNEL_ABI_V63_H */
