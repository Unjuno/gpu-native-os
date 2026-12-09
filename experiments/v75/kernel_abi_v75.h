/* GPU-Native OS v7.3 (`GNO-HDPR16`) Kernel ABI Header */
#ifndef GNO_KERNEL_ABI_V75_H
#define GNO_KERNEL_ABI_V75_H
#define GNO_KERNEL_ABI_V73_H

#include <stdint.h>

#define GNO_GT_NUM_ASIDS       16u
#define GNO_GT_GEN1_END        6u
#define GNO_GT_NUM_PAGES       1024u
#define GNO_GT_WORDS_PER_PAGE  512u
#define GNO_GT_PAGE_BYTES      (GNO_GT_WORDS_PER_PAGE * 8u)
#define GNO_GT_SLICE_WORDS     64u
#define GNO_GT_TX_BATCH        64u
#define GNO_GT_NUM_CKPTS       8u
#define GNO_GT_MAX_DENSE_POOL  64u
#define GNO_GT_MAX_WORKERS     8u

#define GNO_GT_KEY_BITS        19u
#define GNO_GT_KEY_MASK        ((1u << GNO_GT_KEY_BITS) - 1u)
#define GNO_GT_GEN_MAX         ((1u << (32u - GNO_GT_KEY_BITS)) - 1u)

/* v6.8-v7.3 Compact 16B TX Undo bit-packing (`VecUndo74.slot_ex`) */
#define GNO_UNDO_EXISTED_BIT   (1u << 31)
#define GNO_UNDO_SLOT_MASK     0x7FFFFFFFu

#define GNO_GT_PERM_PRESENT    1u
#define GNO_GT_PERM_R          2u
#define GNO_GT_PERM_W          4u

#define GNO_GT_CAP_R           1u
#define GNO_GT_CAP_W           2u
#define GNO_GT_CAP_CONSUME     4u

#define GNO_GT_OP_READ         0u
#define GNO_GT_OP_WRITE        1u

#define GNO_GT_MODE_POSIX      0u
#define GNO_GT_MODE_GT_B4      1u
#define GNO_GT_MODE_GT_B8      2u
#define GNO_GT_MODE_GT_B16     3u
#define GNO_GT_MODE_GT_ADAPT   4u

#define GNO_GT_FILTER_PAGE     0u
#define GNO_GT_FILTER_LINE128  1u
#define GNO_GT_FILTER_SECTOR64 2u

#define GNO_GT_PROBE_LINEAR    0u
#define GNO_GT_PROBE_QUAD      1u
#define GNO_GT_PROBE_ADAPTIVE  2u

/* Prefetch policy modes */
#define GNO_GT_PF_OFF          0u
#define GNO_GT_PF_FORCE        1u
#define GNO_GT_PF_ADAPT        2u

#define GNO_GT_DEFAULT_PF_GATE        64u
#define GNO_GT_REC_PF_MIN_RECS        1024u
#define GNO_GT_DEFAULT_CPU_PF_MODE    GNO_GT_PF_OFF
#define GNO_GT_DEFAULT_B16_OVF_THRESH 32u

/* v7.1-v7.3 decoupled recovery prefetch constants */
#define GNO_GT_REC_PF_DIST_A          8u
#define GNO_GT_REC_PF_COUPLED         0u
#define GNO_GT_REC_PF_PHASE_A         1u
#define GNO_GT_REC_PF_PHASE_AB        2u

/* Hash function modes */
#define GNO_GT_HASH_FIB_LOW    0u
#define GNO_GT_HASH_MURMUR3    1u
#define GNO_GT_HASH_FNV1A      2u
#define GNO_GT_HASH_FIB_HIGH   3u

/* v6.5-v7.3 bucket_policy values when mode == GNO_GT_MODE_GT_ADAPT */
#define GNO_GT_BPOL_FORCE_B4   0u
#define GNO_GT_BPOL_FORCE_B8   1u
#define GNO_GT_BPOL_FORCE_B16  2u
#define GNO_GT_BPOL_ADAPT_B16  3u

/* v6.6-v7.3 Zero-Recompute Batch-16 Pre-Hashed Pipeline modes (CPU default 0u) */
#define GNO_GT_PIPE_OFF        0u
#define GNO_GT_PIPE_PREHASH4   1u
#define GNO_GT_PIPE_PREHASH8   2u

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint8_t  revoked;
    uint8_t  _pad[3];
} GnoGtCapEntry;

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t gen_tag;
    uint16_t _pad;
} GnoGtIpcDesc;

typedef struct {
    uint32_t rho_thresh_pct;
    uint32_t promote_thresh;
    uint32_t skew_mult;
    uint32_t pre_promote_rec;
    uint32_t headroom_pct;
    uint32_t hash_fn;               /* GNO_GT_HASH_{FIB_LOW,MURMUR3,FNV1A,FIB_HIGH}; default 3u */
    uint32_t ipc_ring_bits;
    uint32_t filter_gran;
    uint32_t load_factor_pct;
    uint32_t probe_step_mode;       /* 0 = linear, 1 = quadratic, 2 = adaptive                  */
    uint32_t prefetch_dist;         /* 0 = off, 4 = 4-op, 8 = 8-op                              */
    uint32_t bucket_policy;         /* 0=force B4, 1=force B8, 2=force B16, 3=adapt B4->B16     */
    uint32_t prefetch_mode;         /* GNO_GT_PF_{OFF,FORCE,ADAPT}; CPU default = 0u (PF_OFF)   */
    uint32_t pf_gate_pages;         /* Active-page threshold in {32, 64, 128}                   */
    uint32_t b16_ovf_thresh;        /* Phase-0 avg overflows/ASID gate in {16, 32, 64, 128}     */
    uint32_t pipe_mode;             /* GNO_GT_PIPE_{OFF,PREHASH4,PREHASH8}; CPU default 0u      */
    uint32_t unique_rec_fastpath;   /* 1 = enable unique-key compacted ckpt replay; default 1u  */
    uint32_t cmpge_live_mode;       /* 0 = mask+eq, 1 = unsigned cmpge; default 1u              */
    uint32_t flat_root_mode;        /* 0 = root_pages[pg][off], 1 = root_slab[rk]; default 1u   */
    /* v6.8 GNO-PACK16 knobs */
    uint32_t parent_df_spec_mode;   /* 0 = runtime parent dense_cnt, 1 = specialized parent_df  */
    uint32_t rec_batch16_mode;      /* 0 = v6.7 replay, 1 = all-seg rev-order batch16 + m4 skip */
    /* v6.9 GNO-DENSE16 knobs */
    uint32_t dense_opt_mode;        /* 0=v6.8 baseline dense/commit, 1=v6.9 dense-first + epoch_bm subset elision + merged pd==0 commit */
    uint32_t ipc_rec_opt_mode;      /* 0=v6.8 baseline IPC/rec-verify, 1=v6.9 incremental Fib-High IPC + hoisted spa->dense_cnt + strength-reduced rec verify + dense-hybrid unique replay */
    /* v7.0 GNO-ROBUST16 knobs */
    uint32_t dense_hot_spec_mode;   /* 0=v6.9 baseline, 1=elide dense_cnt when assume_no_dense==0 + likely dense branch + register-hoisted dense_epoch_fast_hits */
    uint32_t rec_fast_opt_mode;     /* 0=v6.9 baseline, 1=branchless rec commit (touched_cnt=128) + dense-hybrid multi-seg rev-order skip + Phase-B hoisted dense-free 64-page block verify */
    /* v7.1 GNO-DPTR16 knobs */
    uint32_t dense_ptr_mode;        /* 0=v7.0 dense_slot+imul, 1=v7.1 direct dense_ptr[] + cold epoch mark; default 1u */
    uint32_t rec_pf_decoupled_mode; /* 0=coupled v7.0, 1=Phase-A independent prefetch, 2=Phase-A + m4-guarded Phase-B; default 1u */
    /* v7.2 GNO-LAZYBM16 knobs */
    uint32_t lazy_dense_bm_mode;    /* 0=v7.1 eager pa74_dense_mark_epoch_cold, 1=v7.2 branchless epoch_bm OR + lazy 8-word POPCNT sync; default 1u */
    uint32_t epoch_slot_bm_mode;    /* 0=legacy 128 KiB legacy_epoch_stamp[], 1=v7.2 4 KiB L1-resident epoch_slot_bm[]; default 1u */
    /* v7.3 GNO-HDPR16 knobs */
    uint32_t pred_dense_exec_mode;  /* 0=v7.2 branched dense_ptr execution, 1=v7.3 SIMT-predicated branchless dense-page read/write execution; default 1u */
    uint32_t rec_pf_val_all_mode;   /* 0=v7.2 read-only kg_base prefetch on older segments, 1=v7.3 dual-line write-intent kg_base + val_base prefetch on older segments; default 1u */
    uint32_t perm_elide_pred_mode;  /* 0=v7.3 perms[pg] check in pred_dense + per-8 hxor, 1=v7.5 permission-elided pred_dense + hoisted AVX-512 read-XOR; default 1u */
    uint32_t rec_phb_simd_pf_mode;  /* 0=v7.3 Phase-B per-8 hxor without rslab prefetch, 1=v7.5 ASID-hoisted AVX-512 Phase-B XOR + df_blks lookahead rslab prefetch; default 1u */
    /* v7.5 GNO-HDPR16 knobs */
    uint32_t ipc_hoist_pf_mode;
    uint32_t exec_hoist_sbm_mode;
    uint32_t rec_defer_promo_mode;
} GnoGtConfig;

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
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
    uint64_t ckpt_alloc_calls;
    uint64_t rec_pass0_skips;
    uint64_t filter_ipc_chunks_skipped;
    uint64_t filter_rec_probes_skipped;
    uint64_t slot_direct_undos;
    uint64_t sparse_resets;
    uint64_t gen_wraps;
    uint64_t bucket_overflows;
    uint64_t adaptive_quad_selected;
    uint64_t adaptive_b16_selected;
    uint64_t avx512_mix_batches;
    uint64_t exec_read_vec_batches;
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    /* v6.2-v6.5 telemetry */
    uint64_t slab_zeroed_bytes;
    uint64_t slab_hwm_max_bytes;
    uint64_t pf_gate_enabled_asids;
    uint64_t pf_gate_bypassed_asids;
    uint64_t pf_tx_bypassed;
    uint64_t rec_pf_batches;
    uint64_t hash_fn_used;
    uint64_t hash_fastpath_dispatches;
    uint64_t hash_fallback_dispatches;
    uint64_t bucket_shift_min;
    uint64_t bucket_shift_max;
    uint64_t ipc_fastpath_slices;
    uint64_t dense_free_tx_batches;
    uint64_t b16_gate_triggered;
    uint64_t b16_asids_executed;
    /* v6.6 GNO-PIPE16 telemetry */
    uint64_t pipe_prehash_batches;
    uint64_t rec_unique_inserts;
    uint64_t rec_pf_pages;
    /* v6.7 GNO-CMPGE16 telemetry */
    uint64_t cmpge_fastpath_asids;
    uint64_t flat_root_reads;
    /* v6.8 GNO-PACK16 telemetry */
    uint64_t parent_df_spec_asids;
    uint64_t rec_batch16_multiseg_batches;
    uint64_t rec_rev_hit_skips;
    uint64_t rec_ver_m4_fast_skips;
    /* v6.9 GNO-DENSE16 telemetry */
    uint64_t dense_epoch_fast_hits;
    uint64_t ipc_inc_hash_sectors;
    uint64_t rec_sr_ver_pages;
    /* v7.0 GNO-ROBUST16 telemetry */
    uint64_t dense_hot_spec_batches;
    uint64_t rec_branchless_commits;
    uint64_t rec_dense_rev_skips;
    uint64_t rec_ver_dense_free_blks;
    /* v7.1 GNO-DPTR16 telemetry */
    uint64_t dense_ptr_spec_batches;
    uint64_t dense_ptr_writes;
    uint64_t dense_ptr_epoch_misses;
    uint64_t rec_pf_decoupled_batches;
    uint64_t rec_pf_val_lines;
    /* v7.2 GNO-LAZYBM16 telemetry */
    uint64_t dense_lazy_writes;
    uint64_t dense_meta_syncs;
    uint64_t epoch_bm_marks;
    uint64_t epoch_bm_sparse_clears;
    /* v7.3 GNO-HDPR16 telemetry */
    uint64_t pred_dense_ops;
    uint64_t pred_dense_batches;
    uint64_t rec_pf_older_val_lines;
    uint64_t perm_elide_dense_ops;
    uint64_t rec_phb_pf_blks;
    uint64_t rec_phb_hoisted_vecs;
    /* v7.5 GNO-HDPR16 telemetry */
    uint64_t ipc_hoisted_vecs;
    uint64_t exec_hoisted_vecs;
    uint64_t exec_comb_sbm_skips;
    uint64_t rec_deferred_promos;
    uint64_t compact_slot_bytes_saved;
} GnoGtBenchResult;

typedef GnoGtBenchResult GnoGtResult;
typedef GnoGtBenchResult GnoGtReport;

#ifdef __cplusplus
extern "C" {
#endif

int gno_gt_run_bench_v75(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                         uint32_t seed, const GnoGtConfig *cfg, GnoGtBenchResult *out);
void gno_gt_shutdown_v75(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V75_H */
