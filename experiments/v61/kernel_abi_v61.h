/* GPU-Native OS v6.1 ABI (`GNO-PREFETCH`):
 * Union-Aliased 256 KiB Bucket Slab (50% Arena Footprint Reduction) +
 * Lookahead Software Prefetching (`prefetch_dist in {0, 4, 8}`) +
 * AVX-512DQ 8-Wide Batched `read_xor` (`mix64_x8`) in Phase 0/1 Exec +
 * Adaptive Bucket Width (`B4` 64B vs `B8` 128B).
 */
#ifndef GNO_KERNEL_ABI_V61_H
#define GNO_KERNEL_ABI_V61_H

#include <stdint.h>

#define GNO_PF_MAX_WORKERS     64u
#define GNO_PF_NUM_ASIDS       16u
#define GNO_PF_GEN1_END        6u
#define GNO_PF_NUM_PAGES       1024u
#define GNO_PF_WORDS_PER_PAGE  512u
#define GNO_PF_PAGE_BYTES      4096u
#define GNO_PF_TX_BATCH        64u
#define GNO_PF_NUM_CKPTS       8u
#define GNO_PF_SLICE_WORDS     64u
#define GNO_PF_MAX_DENSE_POOL  256u

#define GNO_PF_KEY_BITS        19u
#define GNO_PF_KEY_MASK        ((1u << GNO_PF_KEY_BITS) - 1u)
#define GNO_PF_GEN_MAX         8191u

#define GNO_PF_PERM_R          1u
#define GNO_PF_PERM_W          2u
#define GNO_PF_PERM_PRESENT    8u

#define GNO_PF_CAP_R           1u
#define GNO_PF_CAP_CONSUME     4u

#define GNO_PF_OP_WRITE        0u
#define GNO_PF_OP_READ         1u

#define GNO_PF_MODE_POSIX      0u
#define GNO_PF_MODE_PF_B4      1u
#define GNO_PF_MODE_PF_B8      2u
#define GNO_PF_MODE_PF_ADAPT   3u

#define GNO_PF_FILTER_PAGE     0u
#define GNO_PF_FILTER_LINE128  1u
#define GNO_PF_FILTER_SECTOR64 2u

#define GNO_PF_PROBE_LINEAR    0u
#define GNO_PF_PROBE_QUAD      1u
#define GNO_PF_PROBE_ADAPTIVE  2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoPfIpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoPfCapEntry;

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
    uint32_t probe_step_mode;  /* 0 = linear, 1 = quadratic, 2 = adaptive */
    uint32_t prefetch_dist;    /* 0 = off, 4 = 4-op lookahead, 8 = 8-op lookahead */
    uint32_t adaptive_b8_mode; /* 0 = force B4, 1 = force B8, 2 = telemetry-adaptive */
} GnoPfConfig;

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
    uint64_t arena_slab_bytes;
    uint64_t pages_promoted_exec;
    uint64_t pages_promoted_rec;
    uint64_t exec_p0_alloc_calls;
    uint64_t exec_p1_alloc_calls;
    uint64_t ckpt_alloc_calls;
    uint64_t recovery_alloc_calls;
    uint64_t rec_pass0_skips;
    uint64_t filter_ipc_chunks_skipped;
    uint64_t filter_rec_probes_skipped;
    uint64_t slot_direct_undos;
    uint64_t sparse_resets;
    uint64_t gen_wraps;
    uint64_t bucket_overflows;
    uint64_t adaptive_quad_selected;
    uint64_t adaptive_b8_selected;
    uint64_t avx512_mix_batches;
    uint64_t exec_read_vec_batches;
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoPfBenchResult;

#endif /* GNO_KERNEL_ABI_V61_H */
