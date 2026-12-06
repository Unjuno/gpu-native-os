/* GPU-Native OS v6.4 ABI (`GNO-ADAPT16`):
 *   1. Per-ASID Runtime Adaptive Prefetch Gating (`adapt_pf_mode`: 0=off/pf0, 1=always_pf4, 2=adaptive):
 *        - Eliminates the v6.3 static global `prefetch_dist` minimax conflict between `hot_overwrite`
 *          (optimal `pf=0`) and OOD `massive_sparse` (optimal `pf=4`).
 *        - Phase 0 uses a zero-inner-loop-overhead 2-stage split (W=256 warmup -> `pf0`/`pf4` gate);
 *          Phase 1 and Recovery gate per-ASID before entering specialized loops using sparse table
 *          footprint and parent sparse page count.
 *   2. 12 B/rec SoA Checkpoint Slab (`CkptSlab64`: `uint32_t *keys` + `uint64_t *vals`):
 *        - Cuts checkpoint retained/written bytes by exact 25% vs 16 B AoS, 4x denser Pass-0 scans,
 *          and 0 steady-state `malloc` calls.
 *   3. 100%-Vectorized Dirty-Sector IPC Hashing + 2-Ahead Descriptor Prefetch:
 *        - Gathers dirty 8/16/64-word IPC slices into aligned stack buffers and dispatches through
 *          8-wide AVX-512DQ / 4-wide AVX2 / ILP4 scalar `xor_sector*_vec`.
 *   4. Buffered 8-Wide AVX-512DQ `m4`-Fallback Recovery Hashing (`rec_hash_buf8_vec`):
 *        - Accumulates resolved `(rk, v)` pairs from `m4`-miss sparse pages into an 8-slot buffer
 *          and hashes 8 at once through `mix64_x8_avx512` (with AVX2/scalar fallbacks).
 *   5. Pruned Balanced QR-Orthonormalized Asymmetric Huber-IRLS Bandit (`mm_nig_ts_v64`, |X|=648, d=11):
 *        - Stratified balanced D-optimal `k_init=4`, anisotropic prior, running-median re-centering,
 *          and fresh-anchor 2-step asymmetric Huber-IRLS evaluated on S=10 paired seeds.
 */
#ifndef GNO_KERNEL_ABI_V64_H
#define GNO_KERNEL_ABI_V64_H

#include <stdint.h>

#define GNO_ADAPT16_MAX_WORKERS     64u
#define GNO_ADAPT16_NUM_ASIDS       16u
#define GNO_ADAPT16_GEN1_END        6u
#define GNO_ADAPT16_NUM_PAGES       1024u
#define GNO_ADAPT16_WORDS_PER_PAGE  512u
#define GNO_ADAPT16_PAGE_BYTES      4096u
#define GNO_ADAPT16_TX_BATCH        64u
#define GNO_ADAPT16_NUM_CKPTS       8u
#define GNO_ADAPT16_SLICE_WORDS     64u
#define GNO_ADAPT16_MAX_DENSE_POOL  256u

#define GNO_ADAPT16_KEY_BITS        19u
#define GNO_ADAPT16_KEY_MASK        ((1u << GNO_ADAPT16_KEY_BITS) - 1u)
#define GNO_ADAPT16_OP_WRITE_BIT    0x80000000u
#define GNO_ADAPT16_GEN_MAX         8191u

#define GNO_ADAPT16_PERM_R          1u
#define GNO_ADAPT16_PERM_W          2u
#define GNO_ADAPT16_PERM_PRESENT    8u

#define GNO_ADAPT16_CAP_R           1u
#define GNO_ADAPT16_CAP_CONSUME     4u

#define GNO_ADAPT16_MODE_POSIX      0u
#define GNO_ADAPT16_MODE_ADAPT16    1u

#define GNO_ADAPT16_FILTER_PAGE     0u
#define GNO_ADAPT16_FILTER_LINE128  1u
#define GNO_ADAPT16_FILTER_SECTOR64 2u

#define GNO_ADAPT16_PROBE_LINEAR    0u
#define GNO_ADAPT16_PROBE_QUAD      1u
#define GNO_ADAPT16_PROBE_ADAPTIVE  2u

#define GNO_ADAPT16_PF_OFF          0u
#define GNO_ADAPT16_PF_ALWAYS4      1u
#define GNO_ADAPT16_PF_ADAPTIVE     2u

/* Per-ASID adaptive prefetch gating thresholds (calibrated to 32-48 KiB x86 L1D) */
#define GNO_ADAPT16_PF_P0_WARMUP_OPS            256u
#define GNO_ADAPT16_PF_P0_ACTIVE_THRESH         64u
#define GNO_ADAPT16_PF_P0_TABLE_BYTES_THRESH    65536u
#define GNO_ADAPT16_PF_P1_PARENT_SPARSE_THRESH  64u
#define GNO_ADAPT16_PF_P1_TABLE_BYTES_THRESH    32768u
#define GNO_ADAPT16_PF_REC_TABLE_BYTES_THRESH   65536u

#define GNO_ADAPT16_CKPT_INIT_RECS  16384u
#define GNO_ADAPT16_CKPT_TAIL_PAD   16u
#define GNO_ADAPT16_CKPT_REC_BYTES  12ULL

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoAdapt16IpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoAdapt16CapEntry;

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
    uint32_t probe_step_mode; /* 0 = linear, 1 = quadratic, 2 = adaptive */
    uint32_t bucket_way;      /* 8 = 128B Bucket8, 16 = 256B Bucket16 */
    uint32_t adapt_pf_mode;   /* 0 = off/pf0, 1 = always_pf4, 2 = adaptive_per_asid */
    uint32_t rec_m4_mode;     /* 0 = block-only SIMD rec, 1 = universal 2-page + m4 + buf8 */
} GnoAdapt16Config;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;
    uint32_t bucket_way_used;
    uint32_t adapt_pf_mode_used;
    uint32_t rec_m4_used;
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
} GnoAdapt16BenchResult;

#endif /* GNO_KERNEL_ABI_V64_H */
