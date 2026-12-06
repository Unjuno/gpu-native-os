/* GPU-Native OS v6.1 Kernel ABI (`GNO-KV16-P2`):
 * Software-Pipelined Prefetching (PF_DIST) + AVX-512DQ 8-Wide mix64 +
 * Decoupled 8/16-Way SIMD Key-Value Arena + 1-Bit Epoch Bitmap + Zero-Alloc Ckpt Slab.
 */
#ifndef GNO_KERNEL_ABI_V61_H
#define GNO_KERNEL_ABI_V61_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V61_NUM_ASIDS      16u
#define GNO_V61_GEN1_END        6u
#define GNO_V61_NUM_PAGES    1024u
#define GNO_V61_WORDS_PER_PAGE 512u
#define GNO_V61_PAGE_BYTES   4096u
#define GNO_V61_TX_BATCH       64u
#define GNO_V61_SLICE_WORDS    64u
#define GNO_V61_NUM_CKPTS       8u
#define GNO_V61_MAX_WORKERS     8u
#define GNO_V61_MAX_DENSE_POOL 64u

#define GNO_V61_KEY_BITS       19u
#define GNO_V61_KEY_MASK       ((1u << GNO_V61_KEY_BITS) - 1u)
#define GNO_V61_GEN_MAX        ((1u << (32u - GNO_V61_KEY_BITS)) - 1u)

#define GNO_V61_OP_READ         0u
#define GNO_V61_OP_WRITE        1u

#define GNO_V61_PERM_PRESENT    1u
#define GNO_V61_PERM_R          2u
#define GNO_V61_PERM_W          4u

#define GNO_V61_CAP_R           1u
#define GNO_V61_CAP_CONSUME     4u

#define GNO_V61_MODE_POSIX      0u
#define GNO_V61_MODE_KV16_P2    1u

#define GNO_V61_FILTER_PAGE     0u
#define GNO_V61_FILTER_LINE128  1u
#define GNO_V61_FILTER_SECTOR64 2u

#define GNO_V61_PROBE_LINEAR    0u
#define GNO_V61_PROBE_QUAD      1u
#define GNO_V61_PROBE_ADAPTIVE  2u

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint32_t revoked;
} GnoV61CapEntry;

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint32_t gen_tag;
} GnoV61IpcDesc;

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
    uint32_t prefetch_dist;    /* v6.1: 0=off, 4, 8 lookahead ops */
    uint32_t use_avx512_mix;   /* v6.1: 0=scalar ILP4, 1=AVX-512DQ 8-wide mix64 */
} GnoV61Config;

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
} GnoV61BenchResult;

int gno_v61_run_kv16p2_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                             uint32_t seed, const GnoV61Config *cfg, GnoV61BenchResult *out);
void gno_v61_pool_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V61_H */
