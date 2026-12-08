/* GPU-Native OS v7.3 (`GNO-COMMUTE16`) Kernel ABI Header
 * Stacked on v6.9 (`GNO-FAST16`, PR #100):
 *   - H1: 1-op monotonic-generation unsigned compare probe (`cmpge_probe_mode`: 0=masked-eq, 1=cmplt-epu32)
 *   - H2: Compact 16B Fast16Undo + dense-first zero-branch read + epoch_bm hot-overwrite skip (`dense_fast_mode`: 0=v6.8, 1=fast)
 *   - H3: Clean-block 4-page 2x-ILP AVX-512DQ recovery verification (`rec_ilp2_mode`: 0=x2_vec, 1=x4_ilp2_vec)
 */
#ifndef GNO_KERNEL_ABI_V73_H
#define GNO_KERNEL_ABI_V73_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_COMMUTE16_MAX_WORKERS      64u
#define GNO_COMMUTE16_NUM_ASIDS        16u
#define GNO_COMMUTE16_GEN1_END         6u
#define GNO_COMMUTE16_NUM_PAGES        1024u
#define GNO_COMMUTE16_WORDS_PER_PAGE   512u
#define GNO_COMMUTE16_PAGE_BYTES       4096u
#define GNO_COMMUTE16_TX_BATCH         64u
#define GNO_COMMUTE16_NUM_CKPTS        8u
#define GNO_COMMUTE16_SLICE_WORDS      64u
#define GNO_COMMUTE16_MAX_DENSE_POOL   256u

#define GNO_COMMUTE16_KEY_BITS         19u
#define GNO_COMMUTE16_KEY_MASK         ((1u << GNO_COMMUTE16_KEY_BITS) - 1u)
#define GNO_COMMUTE16_OP_WRITE_BIT     0x80000000u
#define GNO_COMMUTE16_GEN_MAX          8191u

#define GNO_COMMUTE16_PERM_R           1u
#define GNO_COMMUTE16_PERM_W           2u
#define GNO_COMMUTE16_PERM_PRESENT     8u

#define GNO_COMMUTE16_CAP_R            1u
#define GNO_COMMUTE16_CAP_CONSUME      4u

#define GNO_COMMUTE16_MODE_POSIX       0u
#define GNO_COMMUTE16_MODE_FAST16      1u

#define GNO_COMMUTE16_FILTER_PAGE      0u
#define GNO_COMMUTE16_FILTER_LINE128   1u
#define GNO_COMMUTE16_FILTER_SECTOR64  2u

#define GNO_COMMUTE16_PROBE_LINEAR     0u
#define GNO_COMMUTE16_PROBE_QUAD       1u
#define GNO_COMMUTE16_PROBE_ADAPTIVE   2u

#define GNO_COMMUTE16_PF_OFF           0u
#define GNO_COMMUTE16_PF_ALWAYS4       1u
#define GNO_COMMUTE16_PF_ADAPTIVE      2u

#define GNO_COMMUTE16_UNION_OFF        0u
#define GNO_COMMUTE16_UNION_ALWAYS     1u
#define GNO_COMMUTE16_UNION_ADAPTIVE   2u

#define GNO_COMMUTE16_RHASH_OFF           0u
#define GNO_COMMUTE16_RHASH_ALWAYS        1u
#define GNO_COMMUTE16_RHASH_ADAPTIVE_SPEC 2u

#define GNO_COMMUTE16_IPC_LINKED_MALLOC   0u
#define GNO_COMMUTE16_IPC_FLAT_POOL       1u

#define GNO_COMMUTE16_RWSPLIT_OFF         0u
#define GNO_COMMUTE16_RWSPLIT_ALWAYS      1u
#define GNO_COMMUTE16_RWSPLIT_ADAPTIVE    2u

#define GNO_COMMUTE16_REC_PF_DIST         2u

#define GNO_COMMUTE16_PF_P0_WARMUP_OPS            256u
#define GNO_COMMUTE16_PF_P0_ACTIVE_THRESH         64u
#define GNO_COMMUTE16_PF_P0_TABLE_BYTES_THRESH    65536u
#define GNO_COMMUTE16_PF_P1_PARENT_SPARSE_THRESH  64u
#define GNO_COMMUTE16_PF_P1_TABLE_BYTES_THRESH    32768u
#define GNO_COMMUTE16_PF_REC_TABLE_BYTES_THRESH   65536u
#define GNO_COMMUTE16_UNION_MIN_SPARSE_THRESH     64u
#define GNO_COMMUTE16_HOT_SPARSE_THRESH           32u

#define GNO_COMMUTE16_CKPT_REC_BYTES   12u
#define GNO_COMMUTE16_CKPT_INIT_RECS   16384u
#define GNO_COMMUTE16_CKPT_TAIL_PAD    16u
#define GNO_COMMUTE16_IPC_INIT_CAP     2048u

/* v6.8 inherited switches */
#define GNO_COMMUTE16_PROMO_OFF             0u
#define GNO_COMMUTE16_PROMO_DENSE_PTR       1u
#define GNO_COMMUTE16_PROMO_DENSE_AND_CHAIN 2u
#define GNO_COMMUTE16_VEC_WHASH_OFF         0u
#define GNO_COMMUTE16_VEC_WHASH_ON          1u

/* v6.9 H1: 1-op monotonic-generation unsigned compare probe */
#define GNO_COMMUTE16_CMPGE_OFF         0u
#define GNO_COMMUTE16_CMPGE_ON          1u

/* v6.9 H2: 16B Fast16Undo + dense-first read + epoch_bm hot-overwrite skip */
#define GNO_COMMUTE16_DENSE_FAST_OFF    0u
#define GNO_COMMUTE16_DENSE_FAST_ON     1u
#define GNO_COMMUTE16_DENSE_EPOCH_BR    2u

/* v6.9 H3: 4-page ILP2 clean-block recovery verification */
#define GNO_COMMUTE16_REC_ILP2_OFF      0u
#define GNO_COMMUTE16_REC_ILP2_ON       1u


/* v7.3 H1: Unified Phase-0 + Phase-1 Two-Stage Streaming RW-Split & Masked-Tail Read Pipeline */
#define GNO_COMMUTE16_STREAM_RW_OFF       0u
#define GNO_COMMUTE16_STREAM_RW_FULL      1u
#define GNO_COMMUTE16_STREAM_RW_P1_ONLY   2u

/* v7.3 H2: Lazy-POPCNT Branchless Dense-Page Writes */
#define GNO_COMMUTE16_DENSE_LAZY_OFF      0u
#define GNO_COMMUTE16_DENSE_LAZY_ON       1u
#define GNO_COMMUTE16_DENSE_LAZY_VECRH    2u

/* v7.3 H3: Batched Pre-Hashed Recovery Replay & Pipelined Verification Probe Queue */
#define GNO_COMMUTE16_REC_STREAM_OFF      0u
#define GNO_COMMUTE16_REC_STREAM_FULL     1u
#define GNO_COMMUTE16_REC_STREAM_REPLAY   2u

/* H2 16B undo bit-packing constants */
#define GNO_COMMUTE16_UNDO_EXISTED_BIT  0x80000000u
#define GNO_COMMUTE16_UNDO_SLOT_MASK    0x7FFFFFFFu
#define GNO_COMMUTE16_UNDO_DENSE_SLOT   0x7FFFFFFFu

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint32_t revoked;
} GnoCommute16CapEntry;

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t gen_tag;
    uint16_t _pad;
} GnoCommute16IpcDesc;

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
    uint32_t cmpge_probe_mode;
    uint32_t dense_fast_mode;
    uint32_t rec_ilp2_mode;
    uint32_t stream_rw_mode;
    uint32_t dense_lazy_meta_mode;
    uint32_t rec_stream_mode;
    uint32_t simd_rwhaz_mode;
    uint32_t epoch_only_bm_mode;
    uint32_t rec_dense_ptr_mode;
    uint32_t p0_simd_rw_mode;
    uint32_t ipc_rec_batch_mode;
    uint32_t telem_adapt_mode;
    uint32_t mask_rw_mode;
    uint32_t rec_commute_mode;
    uint32_t dense_hot_loop_mode;
} GnoCommute16Config;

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
    uint32_t cmpge_probe_mode_used;
    uint32_t dense_fast_mode_used;
    uint32_t rec_ilp2_mode_used;
    uint32_t _pad_v69;
    uint64_t dense_hot_overwrites;
    uint64_t rec_ilp2_quads;
    uint32_t stream_rw_mode_used;
    uint32_t dense_lazy_meta_mode_used;
    uint32_t rec_stream_mode_used;
    uint32_t _pad_v73_0;
    uint64_t p0_rw_split_asids;
    uint64_t stream_read_miss_batches;
    uint64_t stream_read_miss_keys;
    uint64_t dense_meta_syncs;
    uint64_t rec_replay_hash_batches;
    uint64_t rec_ver_probe_flushes;
    uint32_t simd_rwhaz_mode_used;
    uint32_t epoch_only_bm_mode_used;
    uint32_t rec_dense_ptr_mode_used;
    uint32_t _pad_v73_1_b;
    uint64_t simd_rwhaz_batches;
    uint64_t epoch_only_bm_folds;
    uint64_t rec_dense_ptr_hits;
    uint32_t p0_simd_rw_mode_used;
    uint32_t ipc_rec_batch_mode_used;
    uint32_t telem_adapt_mode_used;
    uint32_t _pad_v73_2;
    uint64_t p0_simd_rw_batches;
    uint64_t ipc_batch_sectors;
    uint64_t rec_chunk_hash_batches;
    uint64_t telem_hot_asids;
    uint32_t mask_rw_mode_used;
    uint32_t rec_commute_mode_used;
    uint32_t dense_hot_loop_mode_used;
    uint32_t _pad_v73;
    uint64_t mask_rw_tails;
    uint64_t rec_commute_a_flushes;
    uint64_t rec_commute_p_flushes;
    uint64_t dense_hot_fast_ops;
} GnoCommute16BenchResult;

int gno_v73_run_commute16_bench(
    uint32_t mode,
    uint32_t workers,
    uint32_t n_ops,
    uint32_t regime,
    uint32_t seed,
    const GnoCommute16Config *cfg,
    GnoCommute16BenchResult *out
);

void gno_v73_pool_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V73_H */
