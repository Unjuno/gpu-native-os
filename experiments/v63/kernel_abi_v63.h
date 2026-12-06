/* GPU-Native OS v6.3 (`GNO-HASH`) Kernel ABI Header */
#ifndef GNO_KERNEL_ABI_V63_H
#define GNO_KERNEL_ABI_V63_H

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
#define GNO_GT_MODE_GT_ADAPT   3u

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

#define GNO_GT_DEFAULT_PF_GATE 64u
#define GNO_GT_REC_PF_MIN_RECS 1024u

/* v6.3 GNO-HASH hash function modes */
#define GNO_GT_HASH_FIB_LOW    0u   /* Legacy v6.2 low-bit shift: ((rk * FIB) >> shift_bits) & b_mask */
#define GNO_GT_HASH_MURMUR3    1u   /* Murmur3 fmix32 finalizer & b_mask                              */
#define GNO_GT_HASH_FNV1A      2u   /* FNV-1a 32-bit mix & b_mask                                     */
#define GNO_GT_HASH_FIB_HIGH   3u   /* Top-bit Knuth Fibonacci: (rk * 2654435761u) >> bucket_shift    */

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
    uint32_t hash_fn;           /* GNO_GT_HASH_{FIB_LOW,MURMUR3,FNV1A,FIB_HIGH}     */
    uint32_t ipc_ring_bits;
    uint32_t filter_gran;
    uint32_t load_factor_pct;
    uint32_t probe_step_mode;   /* 0 = linear, 1 = quadratic, 2 = adaptive          */
    uint32_t prefetch_dist;     /* 0 = off, 4 = 4-op lookahead, 8 = 8-op lookahead  */
    uint32_t adaptive_b8_mode;  /* 0 = force B4, 1 = force B8, 2 = adaptive         */
    uint32_t prefetch_mode;     /* GNO_GT_PF_{OFF,FORCE,ADAPT}                      */
    uint32_t pf_gate_pages;     /* Active-page threshold in {32, 64, 128}           */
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
    /* v6.2 GNO-GATE telemetry */
    uint64_t slab_zeroed_bytes;
    uint64_t slab_hwm_max_bytes;
    uint64_t pf_gate_enabled_asids;
    uint64_t pf_gate_bypassed_asids;
    uint64_t pf_tx_bypassed;
    uint64_t rec_pf_batches;
    /* v6.3 GNO-HASH telemetry additions */
    uint64_t hash_fn_used;
    uint64_t hash_fastpath_dispatches;
    uint64_t hash_fallback_dispatches;
    uint64_t bucket_shift_min;
    uint64_t bucket_shift_max;
} GnoGtBenchResult;

#ifdef __cplusplus
extern "C" {
#endif

int gno_v63_run_gt_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                         uint32_t seed, const GnoGtConfig *cfg, GnoGtBenchResult *out);
void gno_v63_pool_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V63_H */
