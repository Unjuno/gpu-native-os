/* GPU-Native OS v5.9 ABI: Loop-Hoisted Branchless SIMD4 Probing + Hybrid SoA-HotSplit (GNO-HOIST)
 *
 * First-principles advances from v5.8 (`GNO-SPLIT`) empirical post-mortem:
 *   1. Loop-Hoisted Probe & Filter Specialization (`noinline` per-mode loops):
 *        - Eliminates v5.8's per-operation `if (a->use_quad)` branch and 2x L1 I-cache bloat
 *          from double-inlining both `is_quad=0` and `is_quad=1` inside the hot transaction loop.
 *        - Dispatches `use_quad` ONCE per ASID before entering the `for (base = 0; base < n; ...)`
 *          execution loop and ONCE per ASID before recovery replay/verification.
 *   2. Preserves v5.8's Hybrid SoA `sector_bm` (8 KiB) + 8B `ExecMeta59` (8 KiB) + 128B L1 `dense_bm`:
 *        - 8 pages / 64B cache-line packing on both `sector_bm` and `emeta`, with zero `emeta`
 *          cache touches on sparse reads/IPC.
 *   3. Multi-Regime Mini-Train Policy Search (`mo_thompson_2stage_multi`):
 *        - Fixes v5.8's single-regime overfitting (`promote_thresh=64` regressing `hot_overwrite`
 *          by +10%) using a balanced 2-regime mini-train proxy (`mixed_skew` + `hot_overwrite`
 *          at N=24,000 each, keeping `massive_sparse` and all N=184,320 holdouts 100% unseen).
 */
#ifndef GNO_KERNEL_ABI_V59_H
#define GNO_KERNEL_ABI_V59_H

#include <stdint.h>

#define GNO_HOIST_MAX_WORKERS     64u
#define GNO_HOIST_NUM_ASIDS       16u
#define GNO_HOIST_GEN1_END        6u
#define GNO_HOIST_NUM_PAGES       1024u
#define GNO_HOIST_WORDS_PER_PAGE  512u
#define GNO_HOIST_PAGE_BYTES      4096u
#define GNO_HOIST_TX_BATCH        64u
#define GNO_HOIST_NUM_CKPTS       8u
#define GNO_HOIST_SLICE_WORDS     64u
#define GNO_HOIST_MAX_DENSE_POOL  256u

#define GNO_HOIST_KEY_BITS        19u
#define GNO_HOIST_KEY_MASK        ((1u << GNO_HOIST_KEY_BITS) - 1u)
#define GNO_HOIST_GEN_MAX         8191u

#define GNO_HOIST_PERM_R          1u
#define GNO_HOIST_PERM_W          2u
#define GNO_HOIST_PERM_PRESENT    8u

#define GNO_HOIST_CAP_R           1u
#define GNO_HOIST_CAP_CONSUME     4u

#define GNO_HOIST_OP_WRITE        0u
#define GNO_HOIST_OP_READ         1u

#define GNO_HOIST_MODE_POSIX      0u
#define GNO_HOIST_MODE_HOIST      1u

#define GNO_HOIST_FILTER_PAGE     0u
#define GNO_HOIST_FILTER_LINE128  1u
#define GNO_HOIST_FILTER_SECTOR64 2u

#define GNO_HOIST_PROBE_LINEAR    0u
#define GNO_HOIST_PROBE_QUAD      1u
#define GNO_HOIST_PROBE_ADAPTIVE  2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoHoistIpcDesc;

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoHoistCapEntry;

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
} GnoHoistConfig;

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
    uint64_t recovery_alloc_calls;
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
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoHoistBenchResult;

#endif /* GNO_KERNEL_ABI_V59_H */
