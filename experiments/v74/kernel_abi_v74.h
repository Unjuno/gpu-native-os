#ifndef GNO_KERNEL_ABI_V74_H
#define GNO_KERNEL_ABI_V74_H

#include <stdint.h>

#define GNO_REGIME74_NUM_ASIDS        16u
#define GNO_REGIME74_GEN1_END         6u
#define GNO_REGIME74_NUM_PAGES        1024u
#define GNO_REGIME74_WORDS_PER_PAGE   512u
#define GNO_REGIME74_TOTAL_WORDS      (GNO_REGIME74_NUM_PAGES * GNO_REGIME74_WORDS_PER_PAGE)
#define GNO_REGIME74_PAGE_BYTES       (GNO_REGIME74_WORDS_PER_PAGE * 8u)
#define GNO_REGIME74_TX_BATCH         64u
#define GNO_REGIME74_NUM_CKPTS        8u
#define GNO_REGIME74_SLICE_WORDS      64u
#define GNO_REGIME74_MAX_WORKERS      4u
#define GNO_REGIME74_MAX_DENSE_POOL   64u

#define GNO_REGIME74_KEY_BITS         19u
#define GNO_REGIME74_KEY_MASK         ((1u << GNO_REGIME74_KEY_BITS) - 1u)
#define GNO_REGIME74_GEN_MAX          8190u

#define GNO_REGIME74_OP_READ          0u
#define GNO_REGIME74_OP_WRITE         1u
#define GNO_REGIME74_OP_WRITE_BIT     0x80000000u

#define GNO_REGIME74_PERM_PRESENT     1u
#define GNO_REGIME74_PERM_R           2u
#define GNO_REGIME74_PERM_W           4u

#define GNO_REGIME74_CAP_R            1u
#define GNO_REGIME74_CAP_CONSUME      2u

#define GNO_REGIME74_MODE_POSIX       0u
#define GNO_REGIME74_MODE_REGIME      1u

#define GNO_REGIME74_FILTER_PAGE      0u
#define GNO_REGIME74_FILTER_LINE128   1u
#define GNO_REGIME74_FILTER_SECTOR64  2u

#define GNO_REGIME74_PROBE_LINEAR     0u
#define GNO_REGIME74_PROBE_QUAD       1u
#define GNO_REGIME74_PROBE_ADAPTIVE   2u

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint32_t revoked;
} GnoRegime74CapEntry;

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint32_t gen_tag;
} GnoRegime74IpcDesc;

typedef struct {
    uint32_t load_factor_pct;
    uint32_t probe_step_mode;
    uint32_t filter_gran;
    uint32_t promote_thresh;
    uint32_t skew_mult;
    uint32_t rho_thresh_pct;
    uint32_t pre_promote_rec;
    uint32_t headroom_pct;
    uint32_t hash_fn;
    uint32_t ipc_ring_bits;
    uint32_t rec_m4_fast;     /* 1 = 4-sample sector-mask ILP4 fast-path in recover, 0 = ablation off */
    uint32_t scale_promote;   /* 1 = scale-invariant promote_thresh, 0 = absolute */
    uint32_t wave_simd;       /* 1 = AVX-512DQ wavefront mix64/XOR, 0 = scalar ILP4 ablation */
    uint32_t soa_ckpt;        /* 1 = pre-allocated 12B/rec SoA ckpt arena, 0 = 16B/rec AoS malloc */
    uint32_t union_filter;    /* 1 = coalesced pa|parent union_sector_bm 1-test read fast-path, 0 = off */
    uint32_t adapt_union;     /* 1 = Phase-0 telemetry gate (avg_active >= 64) for union_filter, 0 = always on */
    uint32_t wave_read_batch; /* 1 = 8-wide AVX-512DQ micro-batched exec read mix64/XOR wavefront, 0 = scalar */
    uint32_t flat_ring;       /* 1 = pre-allocated zero-malloc flat IPC ring & cap arena, 0 = linked malloc */
    uint32_t rec_fused_unique;/* 1 = flat SoA recovery sweep + unique-key skip-dup insert on compacted segs */
    uint32_t rec_pf;          /* 1 = dist=4 hash-bucket prefetch in recovery insert loop, 0 = off */
    uint32_t pg_slot_idx;     /* 1 = per-page intrusive slot chain O(dirty_on_pg) for promote/copy, 0 = O(count) scan */
    uint32_t adapt_pg_idx;    /* 1 = gate off pg_slot_idx in Phase 1 when p0_promoted_sum == 0, 0 = always on */
    uint32_t rec_wave8;       /* 1 = branchless clean-block-only 8-wide 512-bit AVX-512DQ recovery wavefront, 0 = 4-wide */
    uint32_t hot_dense_fast;      /* 1 = single-indirection emeta[pg].dense_idx_p1 write path, 0 = ptr table */
    uint32_t avx512_cmpge_probe;  /* 1 = AVX-512VL native mask-register monotonic-gen unsigned-compare probe/insert, 0 = AVX2 */
    uint32_t tx_lookahead_pf;     /* 1 = legacy unconditional D=4 lookahead prefetch (falsified in v7.0), 0 = off */
    uint32_t ro_sparse_pf;        /* 0 = off, 1 = read-only D=4 pf gated on (use_union && dense_cnt==0), 2 = same + workers>=2 */
    uint32_t rw_batch_split;      /* 1 = ungated R/W split (v7.1 ablation), 2 = adaptive Phase-1 (p0_promoted_sum==0 && workers>=2), 0 = off */
    uint32_t split_pf_gather;     /* 1 = prefetch next 8-wide gather chunk inside eval_clean_reads_vec8, 0 = off */
    uint32_t regime_adapt_ctrl;   /* 0 = off, 1 = !uu && p0_promoted>0 -> p1 promote_thresh=8, 2 = same + load_factor_pct=45 */
} GnoRegime74Config;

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
    uint64_t rec_pass0_skips;
    uint64_t filter_ipc_chunks_skipped;
    uint64_t filter_rec_probes_skipped;
    uint64_t rec_m4_fast_hits;
    uint64_t slot_direct_undos;
    uint64_t sparse_resets;
    uint64_t gen_wraps;
    uint64_t bucket_overflows;
    uint64_t adaptive_quad_selected;
    uint64_t exec_p0_alloc_calls;
    uint64_t exec_p1_alloc_calls;
    uint64_t recovery_alloc_calls;
    uint64_t ckpt_alloc_calls;
    uint32_t avx512_wave_active;
    uint64_t union_read_fast_hits;
    uint64_t union_gated_off;
    uint64_t wave_read_flushes;
    uint64_t ipc_alloc_calls;
    uint64_t rec_unique_inserts;
    uint64_t promo_slots_scanned;
    uint64_t pg_idx_gated_off;
    uint64_t rec_wave8_pairs;
    uint32_t avx512_cmpge_active;
    uint64_t rw_split_vec8_reads;
    uint64_t regime_ctrl_triggered;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
} GnoRegime74BenchResult;

int  gno_v74_run_regime_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                              uint32_t seed, const GnoRegime74Config *cfg, GnoRegime74BenchResult *out);
void gno_v74_pool_shutdown(void);

#endif
