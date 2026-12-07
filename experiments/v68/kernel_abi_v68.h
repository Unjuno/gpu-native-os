/* GPU-Native OS v6.8 (`GNO-OPT16`) Kernel ABI Header
 * Stacked on v6.7 (`GNO-BATCH16`, PR #82):
 *   - H1: Direct dense page pointers (`dense_ptrs[1024]`) + adaptive per-page intrusive slot chain (`opt_promo_dense_mode`: 0=off, 1=dense_ptr, 2=dense_ptr+adapt_chain)
 *   - H2: Vectorized 16-wide AVX-512 / 8-wide AVX2 pre-hashed write batching (`vec_write_hash_mode`: 0=off, 1=on)
 */
#ifndef GNO_KERNEL_ABI_V68_H
#define GNO_KERNEL_ABI_V68_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_OPT16_MAX_WORKERS      64u
#define GNO_OPT16_NUM_ASIDS        16u
#define GNO_OPT16_GEN1_END         6u
#define GNO_OPT16_NUM_PAGES        1024u
#define GNO_OPT16_WORDS_PER_PAGE   512u
#define GNO_OPT16_PAGE_BYTES       4096u
#define GNO_OPT16_TX_BATCH         64u
#define GNO_OPT16_NUM_CKPTS        8u
#define GNO_OPT16_SLICE_WORDS      64u
#define GNO_OPT16_MAX_DENSE_POOL   256u

#define GNO_OPT16_KEY_BITS         19u
#define GNO_OPT16_KEY_MASK         ((1u << GNO_OPT16_KEY_BITS) - 1u)
#define GNO_OPT16_OP_WRITE_BIT     0x80000000u
#define GNO_OPT16_GEN_MAX          8191u

#define GNO_OPT16_PERM_R           1u
#define GNO_OPT16_PERM_W           2u
#define GNO_OPT16_PERM_PRESENT     8u

#define GNO_OPT16_CAP_R            1u
#define GNO_OPT16_CAP_CONSUME      4u

#define GNO_OPT16_MODE_POSIX       0u
#define GNO_OPT16_MODE_BATCH16     1u

#define GNO_OPT16_FILTER_PAGE      0u
#define GNO_OPT16_FILTER_LINE128   1u
#define GNO_OPT16_FILTER_SECTOR64  2u

#define GNO_OPT16_PROBE_LINEAR     0u
#define GNO_OPT16_PROBE_QUAD       1u
#define GNO_OPT16_PROBE_ADAPTIVE   2u

#define GNO_OPT16_PF_OFF           0u
#define GNO_OPT16_PF_ALWAYS4       1u
#define GNO_OPT16_PF_ADAPTIVE      2u

#define GNO_OPT16_UNION_OFF        0u
#define GNO_OPT16_UNION_ALWAYS     1u
#define GNO_OPT16_UNION_ADAPTIVE   2u

#define GNO_OPT16_RHASH_OFF           0u
#define GNO_OPT16_RHASH_ALWAYS        1u
#define GNO_OPT16_RHASH_ADAPTIVE_SPEC 2u

#define GNO_OPT16_IPC_LINKED_MALLOC   0u
#define GNO_OPT16_IPC_FLAT_POOL       1u

#define GNO_OPT16_RWSPLIT_OFF         0u
#define GNO_OPT16_RWSPLIT_ALWAYS      1u
#define GNO_OPT16_RWSPLIT_ADAPTIVE    2u

#define GNO_OPT16_REC_PF_DIST         2u

#define GNO_OPT16_PF_P0_WARMUP_OPS            256u
#define GNO_OPT16_PF_P0_ACTIVE_THRESH         64u
#define GNO_OPT16_PF_P0_TABLE_BYTES_THRESH    65536u
#define GNO_OPT16_PF_P1_PARENT_SPARSE_THRESH  64u
#define GNO_OPT16_PF_P1_TABLE_BYTES_THRESH    32768u
#define GNO_OPT16_PF_REC_TABLE_BYTES_THRESH   65536u
#define GNO_OPT16_UNION_MIN_SPARSE_THRESH     64u

#define GNO_OPT16_CKPT_REC_BYTES   12u
#define GNO_OPT16_CKPT_INIT_RECS   16384u
#define GNO_OPT16_CKPT_TAIL_PAD    16u
#define GNO_OPT16_IPC_INIT_CAP     2048u

/* v6.8 H1: Direct dense page pointers + adaptive per-page intrusive slot chain */
#define GNO_OPT16_PROMO_OFF             0u
#define GNO_OPT16_PROMO_DENSE_PTR       1u
#define GNO_OPT16_PROMO_DENSE_AND_CHAIN 2u

/* v6.8 H2: Vectorized 16-wide AVX-512 / 8-wide AVX2 pre-hashed write batching */
#define GNO_OPT16_VEC_WHASH_OFF         0u
#define GNO_OPT16_VEC_WHASH_ON          1u

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint32_t revoked;
} GnoOpt16CapEntry;

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t gen_tag;
    uint16_t _pad;
} GnoOpt16IpcDesc;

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
    uint32_t ipc_ring_mode;
    uint32_t rw_split_mode;
    uint32_t rec_ver_pf_mode;
    uint32_t opt_promo_dense_mode;
    uint32_t vec_write_hash_mode;
} GnoOpt16Config;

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
    uint32_t ipc_ring_mode_used;
    uint32_t rw_split_mode_used;
    uint32_t rec_ver_pf_mode_used;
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
    uint64_t ipc_malloc_calls;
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
    uint64_t asid_vec_rhash_p1;
    uint64_t union_read_fast_hits;
    uint64_t rw_split_batches_total;
    uint64_t rw_split_batches_fast;
    uint64_t rw_split_batches_hazard;
    uint64_t rw_split_vec8_reads;
    uint32_t opt_promo_dense_mode_used;
    uint32_t vec_write_hash_mode_used;
    uint64_t promo_slot_scans;
    uint64_t p1_slot_chain_asids;
    uint64_t vec_write_batches;
    uint64_t vec_write_keys;
} GnoOpt16BenchResult;

int gno_v68_run_opt16_bench(
    uint32_t mode,
    uint32_t workers,
    uint32_t n_ops,
    uint32_t regime,
    uint32_t seed,
    const GnoOpt16Config *cfg,
    GnoOpt16BenchResult *out
);

void gno_v68_pool_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V68_H */
