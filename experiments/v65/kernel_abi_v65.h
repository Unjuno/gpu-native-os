/* GPU-Native OS v6.5 (`GNO-UNION16`) Kernel ABI Header
 * Stacked on v6.4 (`GNO-ADAPT16`, PR #58):
 *   - H1: Coalesced 8 KiB L1d `union_sector_bm[1024]` single-test Phase-1 read fast-path (`union_filter_mode`: 0=off, 1=always, 2=adaptive)
 *   - H2: Batched 8-wide AVX-512DQ execution read hashing (`read_hash_mode`: 0=scalar, 1=vec8)
 */
#ifndef GNO_KERNEL_ABI_V65_H
#define GNO_KERNEL_ABI_V65_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_UNION16_MAX_WORKERS      64u
#define GNO_UNION16_NUM_ASIDS        16u
#define GNO_UNION16_GEN1_END         6u
#define GNO_UNION16_NUM_PAGES        1024u
#define GNO_UNION16_WORDS_PER_PAGE   512u
#define GNO_UNION16_PAGE_BYTES       4096u
#define GNO_UNION16_TX_BATCH         64u
#define GNO_UNION16_NUM_CKPTS        8u
#define GNO_UNION16_SLICE_WORDS      64u
#define GNO_UNION16_MAX_DENSE_POOL   256u

#define GNO_UNION16_KEY_BITS         19u
#define GNO_UNION16_KEY_MASK         ((1u << GNO_UNION16_KEY_BITS) - 1u)
#define GNO_UNION16_OP_WRITE_BIT     0x80000000u
#define GNO_UNION16_GEN_MAX          8191u

#define GNO_UNION16_PERM_R           1u
#define GNO_UNION16_PERM_W           2u
#define GNO_UNION16_PERM_PRESENT     8u

#define GNO_UNION16_CAP_R            1u
#define GNO_UNION16_CAP_CONSUME      4u

#define GNO_UNION16_MODE_POSIX       0u
#define GNO_UNION16_MODE_UNION16     1u

#define GNO_UNION16_FILTER_PAGE      0u
#define GNO_UNION16_FILTER_LINE128   1u
#define GNO_UNION16_FILTER_SECTOR64  2u

#define GNO_UNION16_PROBE_LINEAR     0u
#define GNO_UNION16_PROBE_QUAD       1u
#define GNO_UNION16_PROBE_ADAPTIVE   2u

#define GNO_UNION16_PF_OFF           0u
#define GNO_UNION16_PF_ALWAYS4       1u
#define GNO_UNION16_PF_ADAPTIVE      2u

#define GNO_UNION16_UNION_OFF        0u
#define GNO_UNION16_UNION_ALWAYS     1u
#define GNO_UNION16_UNION_ADAPTIVE   2u

#define GNO_UNION16_RHASH_SCALAR     0u
#define GNO_UNION16_RHASH_VEC8       1u

#define GNO_UNION16_PF_P0_WARMUP_OPS            256u
#define GNO_UNION16_PF_P0_ACTIVE_THRESH         64u
#define GNO_UNION16_PF_P0_TABLE_BYTES_THRESH    65536u
#define GNO_UNION16_PF_P1_PARENT_SPARSE_THRESH  64u
#define GNO_UNION16_PF_P1_TABLE_BYTES_THRESH    32768u
#define GNO_UNION16_PF_REC_TABLE_BYTES_THRESH   65536u
#define GNO_UNION16_UNION_MIN_SPARSE_THRESH     64u

#define GNO_UNION16_CKPT_REC_BYTES   12u
#define GNO_UNION16_CKPT_INIT_RECS   16384u
#define GNO_UNION16_CKPT_TAIL_PAD    16u

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint32_t revoked;
} GnoUnion16CapEntry;

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t gen_tag;
    uint16_t _pad;
} GnoUnion16IpcDesc;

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
    uint32_t probe_step_mode;
    uint32_t bucket_way;
    uint32_t adapt_pf_mode;
    uint32_t rec_m4_mode;
    uint32_t union_filter_mode;
    uint32_t read_hash_mode;
} GnoUnion16Config;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;
    uint32_t bucket_way_used;
    uint32_t adapt_pf_mode_used;
    uint32_t rec_m4_used;
    uint32_t union_filter_mode_used;
    uint32_t read_hash_mode_used;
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
    uint64_t asid_pf_enabled_p0;
    uint64_t asid_pf_enabled_p1;
    uint64_t asid_pf_enabled_rec;
    uint64_t asid_union_enabled_p1;
    uint64_t union_read_fast_hits;
} GnoUnion16BenchResult;

int gno_v65_run_union16_bench(
    uint32_t mode,
    uint32_t workers,
    uint32_t n_ops,
    uint32_t regime,
    uint32_t seed,
    const GnoUnion16Config *cfg,
    GnoUnion16BenchResult *out
);

void gno_v65_pool_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V65_H */
