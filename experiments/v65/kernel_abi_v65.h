#ifndef GNO_KERNEL_ABI_V65_H
#define GNO_KERNEL_ABI_V65_H

#include <stdint.h>

#define GNO_ADAPT65_NUM_ASIDS        16u
#define GNO_ADAPT65_GEN1_END         6u
#define GNO_ADAPT65_NUM_PAGES        1024u
#define GNO_ADAPT65_WORDS_PER_PAGE   512u
#define GNO_ADAPT65_TOTAL_WORDS      (GNO_ADAPT65_NUM_PAGES * GNO_ADAPT65_WORDS_PER_PAGE)
#define GNO_ADAPT65_PAGE_BYTES       (GNO_ADAPT65_WORDS_PER_PAGE * 8u)
#define GNO_ADAPT65_TX_BATCH         64u
#define GNO_ADAPT65_NUM_CKPTS        8u
#define GNO_ADAPT65_SLICE_WORDS      64u
#define GNO_ADAPT65_MAX_WORKERS      4u
#define GNO_ADAPT65_MAX_DENSE_POOL   64u

#define GNO_ADAPT65_KEY_BITS         19u
#define GNO_ADAPT65_KEY_MASK         ((1u << GNO_ADAPT65_KEY_BITS) - 1u)
#define GNO_ADAPT65_GEN_MAX          8190u

#define GNO_ADAPT65_OP_READ          0u
#define GNO_ADAPT65_OP_WRITE         1u
#define GNO_ADAPT65_OP_WRITE_BIT     0x80000000u

#define GNO_ADAPT65_PERM_PRESENT     1u
#define GNO_ADAPT65_PERM_R           2u
#define GNO_ADAPT65_PERM_W           4u

#define GNO_ADAPT65_CAP_R            1u
#define GNO_ADAPT65_CAP_CONSUME      2u

#define GNO_ADAPT65_MODE_POSIX       0u
#define GNO_ADAPT65_MODE_ADAPT      1u

#define GNO_ADAPT65_FILTER_PAGE      0u
#define GNO_ADAPT65_FILTER_LINE128   1u
#define GNO_ADAPT65_FILTER_SECTOR64  2u

#define GNO_ADAPT65_PROBE_LINEAR     0u
#define GNO_ADAPT65_PROBE_QUAD       1u
#define GNO_ADAPT65_PROBE_ADAPTIVE   2u

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint32_t revoked;
} GnoAdapt65CapEntry;

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint32_t gen_tag;
} GnoAdapt65IpcDesc;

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
} GnoAdapt65Config;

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
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
} GnoAdapt65BenchResult;

int  gno_v65_run_adapt_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                              uint32_t seed, const GnoAdapt65Config *cfg, GnoAdapt65BenchResult *out);
void gno_v65_pool_shutdown(void);

#endif
