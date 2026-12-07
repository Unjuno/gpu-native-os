/* GPU-Native OS v6.7 Kernel ABI (`GNO-KV16-S9`):
 * Register-Only Dirty-Sector 8-Wide ZMM IPC (ipc_zmm8=2, zero stack spill) +
 * Dirty-Bitmap-Gated Read Prefetch (exec_pf_gate=1, skip keys[] hash+prefetch on clean pages) +
 * Register-Resident Any-Block 8-Wide ZMM Recovery (rec_wide8=3) +
 * Split-Phase Prefetch Execution Loops (exec_split_pf=1) +
 * Phase-1 Parent Prefetch (p1_parent_pf=1) + Dual-Gated Adaptive Batch-Mix + ckpt_pf.
 */
#ifndef GNO_KERNEL_ABI_V67_H
#define GNO_KERNEL_ABI_V67_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V67_NUM_ASIDS      16u
#define GNO_V67_GEN1_END        6u
#define GNO_V67_NUM_PAGES    1024u
#define GNO_V67_WORDS_PER_PAGE 512u
#define GNO_V67_PAGE_BYTES   4096u
#define GNO_V67_TX_BATCH       64u
#define GNO_V67_SLICE_WORDS    64u
#define GNO_V67_NUM_CKPTS       8u
#define GNO_V67_MAX_WORKERS     8u
#define GNO_V67_MAX_DENSE_POOL 64u

#define GNO_V67_KEY_BITS       19u
#define GNO_V67_KEY_MASK       ((1u << GNO_V67_KEY_BITS) - 1u)
#define GNO_V67_GEN_MAX        ((1u << (32u - GNO_V67_KEY_BITS)) - 1u)

#define GNO_V67_OP_READ         0u
#define GNO_V67_OP_WRITE        1u

#define GNO_V67_PERM_PRESENT    1u
#define GNO_V67_PERM_R          2u
#define GNO_V67_PERM_W          4u

#define GNO_V67_CAP_R           1u
#define GNO_V67_CAP_CONSUME     4u

#define GNO_V67_MODE_POSIX      0u
#define GNO_V67_MODE_KV16_S9    1u

#define GNO_V67_FILTER_PAGE     0u
#define GNO_V67_FILTER_LINE128  1u
#define GNO_V67_FILTER_SECTOR64 2u

#define GNO_V67_PROBE_LINEAR    0u
#define GNO_V67_PROBE_QUAD      1u
#define GNO_V67_PROBE_ADAPTIVE  2u

#define GNO_V67_BATCHMIX_OFF      0u
#define GNO_V67_BATCHMIX_ALWAYS   1u
#define GNO_V67_BATCHMIX_DUALGATE 2u

#define GNO_V67_RECWIDE_OFF          0u
#define GNO_V67_RECWIDE_CLEAN        1u
#define GNO_V67_RECWIDE_ANYBLOCK     2u
#define GNO_V67_RECWIDE_REG_ANYBLOCK 3u

#define GNO_V67_IPCZMM_OFF      0u
#define GNO_V67_IPCZMM_STACK    1u
#define GNO_V67_IPCZMM_REG      2u

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint32_t revoked;
} GnoV67CapEntry;

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint32_t gen_tag;
} GnoV67IpcDesc;

typedef struct {
    uint32_t hash_fn;          /* 0=knuth_mul, 1=murmur3_fmix32, 2=fnv1a */
    uint32_t promote_thresh;   /* d_min: 8..64 */
    uint32_t skew_mult;        /* S: 8..24 */
    uint32_t headroom_pct;     /* 120 */
    uint32_t rho_thresh_pct;   /* 125..200 */
    uint32_t ipc_ring_bits;    /* 8 */
    uint32_t pre_promote_rec;  /* 0 or 1 */
    uint32_t filter_gran;      /* 0=page, 1=line128, 2=sector64 */
    uint32_t load_factor_pct;  /* 65, 75, 85 */
    uint32_t probe_step_mode;  /* 0=linear, 1=quadratic, 2=adaptive */
    uint32_t bucket_ways;      /* 8 or 16 */
    uint32_t prefetch_dist;    /* 0, 4, 8 lookahead ops */
    uint32_t use_avx512_mix;   /* 0=scalar ILP4, 1=AVX-512DQ 8-wide mix64 */
    uint32_t batch_read_mix;   /* 0=off, 1=always, 2=dual-gated */
    uint32_t dense_ptr_fast;   /* 0=dense_bm+emeta, 1=dense_cnt-gated dense_ptrs[pg] */
    uint32_t rec_wide8;        /* 0=YMM4, 1=clean ZMM8, 2=stack any-block ZMM8, 3=reg-only any-block ZMM8 */
    uint32_t ckpt_pf;          /* 0=off, 1=4-ahead gather prefetch in kv16_ckpt_emit */
    uint32_t ipc_zmm8;         /* v6.7: 0=scalar, 1=stack ZMM8, 2=register-only ZMM8 */
    uint32_t p1_parent_pf;     /* 0=off, 1=Phase 1 parent_pa sector_bm & keys prefetch on reads */
    uint32_t exec_split_pf;    /* 0=single loop, 1=split steady-state/drain prefetch loop */
    uint32_t exec_pf_gate;     /* v6.7: 0=unconditional read keys prefetch, 1=page_dirty_bm-gated read keys prefetch */
} GnoV67Config;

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
    uint64_t exec_p0_alloc_calls;
    uint64_t exec_p1_alloc_calls;
    uint64_t ckpt_alloc_calls;
    uint64_t recovery_alloc_calls;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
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
} GnoV67BenchResult;

int gno_v67_run_kv16s9_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                             uint32_t seed, const GnoV67Config *cfg, GnoV67BenchResult *out);
void gno_v67_pool_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V67_H */
