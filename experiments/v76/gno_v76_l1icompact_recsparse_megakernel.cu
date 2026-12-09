// ============================================================================
// GPU-Native OS v7.6 (GNO-KV16-S18) — SM80+/SM90+ CUDA C++17 Megakernel
// ============================================================================
// Extends v7.3 (GNO-KV16-S15) megakernel with v7.6 architectural upgrades:
//   1. `exec_dense_fast` (`ExecDenseFastMode` in {0=off, 1=dense_fast}):
//      - When `dense_cnt > 0u`, executes a compact dense-first TX batch loop
//        (`execute_tx_batch_dense_fast`) that checks `smem.dense_ptrs[page]`
//        directly before sparse machinery: branchless direct dense write +
//        dirty/epoch bitmap mark (`dense_write_branchless_mark`) on writes,
//        direct coalesced dense read + deferred 32-lane predicated
//        `commit_deferred_read_keys_predicated` on reads, falling back to
//        sparse only on `dp == nullptr`, tracking `dense_fast_ops` in
//        `BatchResultV76`.
//   2. `rec_fused_compact` (`RecFusedCompactMode` in {0=off, 1=compact_fused}):
//      - `__noinline__` compact fused warp-register recovery pass
//        (`rec_anyblock_reg_wide8_fused_compact`) that keeps recovery I-cache
//        footprint minimal while accumulating per-lane XOR across recovery
//        page pairs and executing `warp_xor_reduce_8` once per pass, tracking
//        `rec_compact_pairs` in `BatchResultV76`.
//   3. Preserved v7.3/v7.2/v7.1/v7.0/v6.9/v6.8/v6.7/v6.6/v6.5/v6.4/v6.3/v6.2/v6.1 primitives:
//      - `exec_knuth_hoist` in {0=off, 1=knuth_hoist}.
//      - `rec_fused_zmm` in {0=per_pair_reduce, 1=fused_block_reduce}.
//      - `pf_dual_cmov` in {0=off, 1=dual_cmov}.
//      - `ipc_fused_zmm` in {0=per_chunk_reduce, 1=fused_slice_reduce}.
//      - `pf_branchless` in {0=branchy, 1=unified_branchless}.
//      - `rec_page_fastskip` in {0=off, 1=sector_mask4}.
//      - `bucket_cnt_fast` in {0=off, 1=smem_bucket_cnt_fast} (17,920 B SMEM).
//      - `dense_write_fast` in {0=standard, 1=branchless_direct_dense_write}.
//      - `write_val_pf` in {0=off, 1=vals_64B_L1_prefetch, 2=vals_128B_L1_prefetch}.
//      - `rec_seg0_uniq` in {0=standard dup-checked, 1=unique-key seg0 fast insert}.
//      - `probe_ovf_skip` in {0=full secondary probe, 1=overflow_bm short-circuit}.
//      - `exec_dense_hoist` in {0=per-op dense_cnt check, 1=hoisted sparse-only}.
//      - `ipc_zmm8` in {0=scalar, 1=warp8, 2=register-resident branchless warp8}.
//      - `exec_pf_gate` in {0=unconditional, 1=page_dirty_bm-gated sparse prefetch}.
//      - `rec_wide8` in {0=4-sample, 1=clean-block, 2=any-block, 3=reg-any-block}.
//      - Split steady-state/drain `execute_tx_batch` (`exec_split_pf=1`).
//      - Dual-gated `batch_read_mix=2` (`dense_cnt == 0 && parent_dense_cnt == 0
//        && num_buckets >= 64`, mirroring `bucket_mask >= 63`).
//      - Predicated tail-free 32-lane `commit_deferred_read_keys_predicated`.
//      - 2-stage `cp.async` 4-ahead `ckpt_gather_prefetch_pass` (`flags.ckpt_pf`).
//      - 2-stage `cp.async` `parent_key_pipe` (`flags.p1_parent_pf`) for Phase 1
//        COW reads overlapping parent bucket fetch with child bucket probe.
//      - Direct L1/SMEM `dense_ptrs[1024]` pointer table (0 SMEM bank conflicts).
//
// Build (SM80/SM90):
//   nvcc -std=c++17 -O3 -arch=sm_80 --expt-relaxed-constexpr gno_v76_l1icompact_recsparse_megakernel.cu
//   nvcc -std=c++17 -O3 -arch=sm_90 --expt-relaxed-constexpr gno_v76_l1icompact_recsparse_megakernel.cu
//
// 5-Item Nsight Compute (ncu) Profiling Contract (kPhysicalGpuReady = false):
//   [1] SMEM Bank Conflicts == 0 (`SharedStateV76` = 17,920 B / 17.50 KiB across
//       dense_ptrs[1024], key_pipe, parent_key_pipe, read_keys, ipc_pipe,
//       ckpt_pipe, page_dirty_bm[16], parent_page_dirty_bm[16], overflow_bm[32],
//       parent_overflow_bm[32], bucket_cnt[2048], parent_bucket_cnt[2048]):
//       l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum == 0
//       l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum == 0
//   [2] Global Coalescing, Sector-Mask Recovery Fast-Skip & Bucket-Count Pruning
//       (`rec_page_fastskip=1` skipping all 4 sparse probes per clean-sector page,
//       `bucket_cnt_fast=1`, `write_val_pf` in {1,2}, `probe_ovf_skip=1`,
//       `exec_pf_gate=1`, 64B dirty-sector IPC warp-8 gather, 4-ahead ckpt gather):
//       l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / requests <= 1.25
//   [3] Branchless Lookahead Prefetch & Long-Scoreboard Latency Hiding
//       (`pf_branchless=1` unifying KeyBucket16 cp.async + predicated PTX L1
//       ValBucket16 prefetch on mixed read/write streams, `bucket_cnt_fast=1`,
//       `dense_write_fast=1`, `rec_seg0_uniq=1`, `exec_dense_hoist=1`,
//       `exec_split_pf=1`, 2-stage child + p1_parent_pf parent key pipes):
//       smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct and
//       smsp__sass_average_branch_targets_threads_uniform.pct tracked against
//       v7.3 baseline on mixed_rw, sparse_random, hot_overwrite & recovery.
//   [4] Register-Resident 8-Lane Warp ALU Amortization (`rec_page_fastskip=1`
//       direct root/base register loads in `rec_wide8=3`, `ipc_zmm8=2`,
//       dual-gated predicated 32-lane read-key mix64):
//       smsp__inst_executed_pipe_alu.sum amortized across 8-lane & 32-lane
//       waves with exact 64-bit SplitMix64 XOR bit-equivalence vs. scalar oracle.
//   [5] Occupancy & Zero Register Spills (17.50 KiB static SMEM / CTA):
//       sm__warps_active.avg.pct_of_peak_sustained_active >= 50.0%
//       l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum == 0
//       l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum == 0
// ============================================================================

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gno::v76 {

// Physical GPU validation gate (strictly false until ncu contract passes on HW).
constexpr bool kPhysicalGpuReady = false;

constexpr uint32_t kMaxPages               = 1024u;            // GNO_V76_NUM_PAGES
constexpr uint32_t kPageDirtyBmWords       = kMaxPages / 64u;  // 16 x uint64_t = 128 B = 1024 pages
constexpr uint32_t kMaxOvfBuckets          = 2048u;            // Up to 2,048 16-way buckets tracked
constexpr uint32_t kOvfBmWords             = kMaxOvfBuckets / 64u;  // 32 x uint64_t = 256 B = 2,048 buckets
constexpr uint32_t kPageEntries            = 512u;             // GNO_V76_WORDS_PER_PAGE (4 KiB)
constexpr uint32_t kPageMask               = kPageEntries - 1u;
constexpr uint32_t kDenseSlotBmWords       = kPageEntries / 64u;   // 8 x uint64_t per dense slot (512 entries)
constexpr uint32_t kBucketCntWords         = kMaxOvfBuckets / 4u;  // 512 x uint32_t = 2,048 B (0 bank conflicts)
constexpr uint32_t kWays                   = 16u;              // 16-way decoupled arena bucket
constexpr uint32_t kBatchOps               = 64u;              // GNO_V76_TX_BATCH
constexpr uint32_t kRecoverySamplesPerPage = 4u;               // 4 samples / page
constexpr uint32_t kRecoveryWide8Samples   = 8u;               // 2 pages x 4 samples (rec_wide8=1,2,3)
constexpr uint32_t kIpcSectorWords         = 8u;               // 64B dirty IPC sector (8 x 8B words)
constexpr uint32_t kIpcSliceWords          = 64u;              // GNO_V76_SLICE_WORDS (8 sectors x 8 words)
constexpr uint32_t kDualGateMinBuckets     = 64u;              // bucket_mask >= 63
constexpr uint32_t kCkptPrefetchAhead      = 4u;               // 4-ahead sparse checkpoint gather chunk
constexpr uint32_t kMaxDensePool           = 64u;              // GNO_V76_MAX_DENSE_POOL
constexpr uint32_t kWarpsPerBlock          = 4u;               // 128 threads / CTA
constexpr uint32_t kThreadsPerBlock        = kWarpsPerBlock * 32u;

constexpr uint32_t kEmetaSparseSentinel    = 0xFFFFFFFFu;
constexpr uint64_t kEmptyKey               = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint64_t kMixMul1                = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kMixMul2                = 0x94D049BB133111EBULL;
constexpr uint32_t kKnuthHashMul           = 2654435761u;

// Matches GNO_V76_BATCHMIX_*.
enum class BatchReadMixMode : uint32_t {
  kOff      = 0u,  // Inline mix64_dev on every read
  kAlways   = 1u,  // Always defer read keys to predicated 32-lane warp mix64_dev
  kDualGate = 2u,  // Defer strictly when dense_cnt==0 && parent_dense_cnt==0 && num_buckets>=64
};

// Matches GNO_V76_RECWIDE_*.
enum class RecWide8Mode : uint32_t {
  kOff         = 0u,  // 4-sample recovery fallback
  kCleanBlock  = 1u,  // Clean-block 2-page 8-sample pairing (v6.4)
  kAnyBlock    = 2u,  // Any-block 2-page 8-sample coalesced pairing (v6.5)
  kRegAnyBlock = 3u,  // Register-resident any-block 2-page 8-sample pairing (v6.6)
};

// Matches GNO_V76_IPCZMM_*.
enum class IpcZmm8Mode : uint32_t {
  kScalar   = 0u,  // Inline lane-0 scalar dirty-sector mix64
  kWarp8    = 1u,  // 8-lane warp-parallel dirty-sector mix64 (v6.5/v6.6)
  kRegWarp8 = 2u,  // Register-resident branchless 8-lane warp mix64 (v6.7)
};

// Matches GNO_V76_WRITEVALPF_*.
enum class WriteValPfMode : uint32_t {
  kOff      = 0u,  // No L1 prefetch on sparse ValBucket16 writes
  kVals64B  = 1u,  // PTX prefetch.global.L1 first 64B of arena.val_buckets[bn]
  kVals128B = 2u,  // PTX prefetch.global.L1 full 128B of arena.val_buckets[bn]
};

// Matches GNO_V76_RECSEG0UNIQ_*.
enum class RecSeg0UniqMode : uint32_t {
  kOff        = 0u,  // Standard dup-checked recovery insert (hit_mask + empty_mask)
  kUniqueSeg0 = 1u,  // Unique-key seg0 fast recovery insert (skip hit_mask, probe empty_mask only)
};

// Matches GNO_V76_BUCKETCNTFAST_*.
enum class BucketCntFastMode : uint32_t {
  kOff               = 0u,  // Standard key-bucket fetch/ballot without SMEM occupancy count
  kSmemBucketCntFast = 1u,  // SMEM bucket_cnt[2048] & parent_bucket_cnt[2048] fast short-circuit/append
};

// Matches GNO_V76_DENSEWRITEFAST_*.
enum class DenseWriteFastMode : uint32_t {
  kStandard         = 0u,  // Standard dense write (emeta indirection when dense_ptr_fast == 0)
  kBranchlessDirect = 1u,  // Branchless direct dense write via smem.dense_ptrs[page] + dirty/epoch bm
};

// Matches GNO_V76_PFBRANCHLESS_*.
enum class PfBranchlessMode : uint32_t {
  kBranchy           = 0u,  // Branch on next_op.kind during steady-state lookahead prefetch
  kUnifiedBranchless = 1u,  // Unified KeyBucket16 cp.async + predicated L1 ValBucket16 prefetch
};

// Matches GNO_V76_RECPAGEFASTSKIP_*.
enum class RecPageFastSkipMode : uint32_t {
  kOff         = 0u,  // Probe all 4 sparse samples per page in rec_anyblock_reg_wide8_reduce
  kSectorMask4 = 1u,  // 4-sample 64-bit sector dirty bitmask page fast-skip to root/base load
};

// Matches GNO_V76_PFDUALCMOV_*.
enum class PfDualCmovMode : uint32_t {
  kOff      = 0u,  // Separate v7.1 ValBucket16 L1 prefetch and branchy parent_key_pipe prefetch
  kDualCmov = 1u,  // Unified branchless/predicated dual-64B ValBucket16 (writes) & parent_key_pipe (reads)
};

// Matches GNO_V76_IPCFUSEDZMM_*.
enum class IpcFusedZmmMode : uint32_t {
  kPerChunkReduce   = 0u,  // Standard per-chunk warp_xor_reduce_8 (v7.1)
  kFusedSliceReduce = 1u,  // Fused 64-word slice warp-register accumulator + single warp_xor_reduce_8 + m+2 sector_bm pf
};

// Matches GNO_V76_EXECKNUTHHOIST_*.
enum class ExecKnuthHoistMode : uint32_t {
  kOff        = 0u,  // Standard per-op bucket_idx / hash-function selection (v7.2)
  kKnuthHoist = 1u,  // Hoisted Knuth bucket hashing ((key * 2654435761u) >> 4u) on sparse-only batches
};

// Matches GNO_V76_RECFUSEDZMM_*.
enum class RecFusedZmmMode : uint32_t {
  kPerPairReduce    = 0u,  // Standard per-pair warp_xor_reduce_8 (v7.2)
  kFusedBlockReduce = 1u,  // Fused warp-register XOR accumulator across recovery page pairs + single warp_xor_reduce_8
};

// Matches GNO_V76_EXECDENSEFAST_*.
enum class ExecDenseFastMode : uint32_t {
  kOff       = 0u,  // Standard dispatch_tx_batch_pf pipeline (v7.3)
  kDenseFast = 1u,  // Compact dense-first TX batch loop when dense_cnt > 0
};

// Matches GNO_V76_RECFUSEDCOMPACT_*.
enum class RecFusedCompactMode : uint32_t {
  kOff          = 0u,  // Standard inlined rec_fused_zmm / per-pair recovery (v7.3)
  kCompactFused = 1u,  // __noinline__ compact fused warp-register recovery pass (minimal I-cache)
};

// Decoupled 16-way arena: 128B cache-line-aligned key & value buckets (256B total).
struct alignas(128) KeyBucket16 {
  uint64_t keys[kWays];
};

struct alignas(128) ValBucket16 {
  uint64_t vals[kWays];
};

static_assert(sizeof(KeyBucket16) == 128, "KeyBucket16 must span one 128B line");
static_assert(sizeof(ValBucket16) == 128, "ValBucket16 must span one 128B line");

enum class OpKind : uint8_t {
  kRead    = 0,
  kWrite   = 1,
  kPromote = 2,
};

struct alignas(16) TxOp {
  uint64_t key;
  uint64_t val;
  uint32_t page_id;     // [0, kMaxPages)
  uint32_t dense_slot;  // Target slot in dense_pool when kind == kPromote
  uint32_t bucket_idx;  // Sparse 16-way bucket index
  uint8_t  kind;        // OpKind
  uint8_t  pad[3];
};

// 32B-aligned IPC descriptor (mirrors GnoV76IpcDesc, 2 x 16B cp.async transfers).
struct alignas(16) IpcDescV76 {
  uint32_t cap_id;
  uint32_t sender_asid;
  uint32_t base_key;
  uint32_t slice_words;
  uint32_t gen_tag;
  uint32_t page_id;
  uint32_t bucket_idx;
  uint32_t pad;
};

static_assert(sizeof(IpcDescV76) == 32, "IpcDescV76 must be 32B (2 x 16B cp.async)");

// Recovery page-pair descriptor for rec_wide8 clean-block, any-block & reg-any-block pairing.
struct alignas(16) RecoveryPagePair {
  uint32_t page0;
  uint32_t page1;
  uint32_t bucket0;
  uint32_t bucket1;
  uint64_t key_base0;
  uint64_t key_base1;
};

// 16B sparse checkpoint record (emitted from dirty_slots / epoch_slots).
struct alignas(16) CkptRecordV76 {
  uint64_t key;
  uint64_t val;
};

static_assert(sizeof(CkptRecordV76) == 16, "CkptRecordV76 must be 16B (2 x 8B gather)");

// Per-batch checkpoint emission descriptor referencing dirty_slots & epoch_slots.
struct CkptDescV76 {
  const uint32_t* dirty_slots;  // Full sparse dirty slot indices (compact emission)
  const uint32_t* epoch_slots;  // Incremental epoch sparse slot indices (delta emission)
  CkptRecordV76*  out_records;  // Optional device output buffer for emitted records
  uint32_t        num_dirty;    // Number of valid entries in dirty_slots
  uint32_t        num_epoch;    // Number of valid entries in epoch_slots
  uint32_t        do_compact;   // 1 => emit from dirty_slots, 0 => emit from epoch_slots
};

// Runtime dispatch flags for GNO-KV16-S18.
struct LaunchFlagsV76 {
  uint32_t batch_read_mix;    // 0=off, 1=always, 2=dualgate (dense_cnt==0 && parent_dense_cnt==0 && num_buckets>=64)
  uint32_t dense_ptr_fast;    // 0=emeta indirection, 1=dense_cnt-gated dense_ptrs[pg]
  uint32_t rec_wide8;         // 0=4-sample, 1=clean-block 8-sample, 2=any-block 8-sample, 3=reg-resident any-block 8-sample
  uint32_t prefetch_dist;     // 0=off, >0=2-stage cp.async lookahead
  uint32_t ckpt_pf;           // 0=off, 1=2-stage cp.async 4-ahead gather prefetch in ckpt_gather_prefetch_pass
  uint32_t ipc_zmm8;          // 0=scalar, 1=warp8, 2=register-resident branchless warp8
  uint32_t p1_parent_pf;      // 0=off, 1=2-stage cp.async parent-arena KeyBucket16 lookahead on Phase 1 COW reads
  uint32_t exec_split_pf;     // 0=single loop with bounds check, 1=split steady-state/drain prefetch loop
  uint32_t exec_pf_gate;      // 0=unconditional sparse key prefetch, 1=page_dirty_bm-gated sparse key prefetch
  uint32_t probe_ovf_skip;    // 0=full secondary probe on miss, 1=overflow_bm-gated home-bucket miss short-circuit
  uint32_t exec_dense_hoist;  // 0=per-op dense_cnt check, 1=hoisted sparse-only fast path (dense_cnt==0 && parent_dense_cnt==0)
  uint32_t write_val_pf;      // 0=off, 1=vals_64B_L1_prefetch, 2=vals_128B_L1_prefetch on sparse write ValBucket16
  uint32_t rec_seg0_uniq;     // 0=standard dup-checked recovery insert, 1=unique-key seg0 fast recovery insert
  uint32_t bucket_cnt_fast;    // 0=off, 1=smem_bucket_cnt_fast (2048B child + 2048B parent SMEM bucket counts)
  uint32_t dense_write_fast;   // 0=standard_dense_write, 1=branchless_direct_dense_write
  uint32_t pf_branchless;      // 0=branchy, 1=unified_branchless KeyBucket16 cp.async + predicated ValBucket16 L1 pf
  uint32_t rec_page_fastskip;  // 0=off, 1=sector_mask4 page fast-skip in rec_anyblock_reg_wide8_reduce
  uint32_t pf_dual_cmov;       // 0=off, 1=dual_cmov unified ValBucket16 dual-64B (writes) / parent_key_pipe (reads)
  uint32_t ipc_fused_zmm;      // 0=per_chunk_reduce, 1=fused_slice_reduce across 64-word IPC slice + m+2 sector_bm pf
  uint32_t exec_knuth_hoist;   // 0=off, 1=knuth_hoist hoisted Knuth bucket hashing on sparse-only batches
  uint32_t rec_fused_zmm;      // 0=per_pair_reduce, 1=fused_block_reduce across recovery pairs + hoisted no-dense fast-skip
  uint32_t exec_dense_fast;    // 0=off, 1=dense_fast compact dense-first TX batch loop when dense_cnt > 0
  uint32_t rec_fused_compact;
    uint32_t exec_hybrid_pf;
    uint32_t ipc_compact_pf;
    uint32_t exec_compact_l1i;
    uint32_t rec_sparse_skip_pass0;  // 0=off, 1=compact_fused __noinline__ compact fused warp-register recovery pass
};

struct ArenaV76 {
  KeyBucket16*       key_buckets;           // Decoupled sparse child key array
  ValBucket16*       val_buckets;           // Decoupled sparse child value array
  const KeyBucket16* parent_key_buckets;    // Optional Phase 1 COW parent sparse key array
  const ValBucket16* parent_val_buckets;    // Optional Phase 1 COW parent sparse value array
  uint64_t*          dense_pool;            // Backing pool for promoted dense pages
  uint64_t**         dense_ptrs;            // [kMaxPages] direct pointer table (nullptr => sparse)
  uint32_t*          emeta;                 // [kMaxPages] dense slot metadata (kEmetaSparseSentinel => sparse)
  const uint64_t*    page_dirty_bm;         // [16] child dirty-page bitmap (128 B = 1024 pages; nullptr => all dirty)
  const uint64_t*    parent_page_dirty_bm;  // [16] parent dirty-page bitmap (128 B = 1024 pages; nullptr => all dirty)
  const uint64_t*    overflow_bm;           // [32] child bucket overflow bitmap (256 B = 2048 buckets; nullptr => all overflow)
  const uint64_t*    parent_overflow_bm;    // [32] parent bucket overflow bitmap (256 B = 2048 buckets; nullptr => all overflow)
  const uint8_t*     bucket_cnt;            // [2048] optional child bucket occupancy counts (nullptr => kWays)
  const uint8_t*     parent_bucket_cnt;     // [2048] optional parent bucket occupancy counts (nullptr => kWays)
  uint64_t*          dense_dirty_bm;        // [max_dense_slots * 8] optional dense dirty bitmap (8 x uint64_t / slot)
  uint64_t*          dense_epoch_bm;        // [max_dense_slots * 8] optional dense epoch bitmap (8 x uint64_t / slot)
  const uint64_t*    sector_bm;             // [kMaxPages] 64-bit sector dirty bitmask per page (nullptr => all dirty)
  const uint64_t*    parent_sector_bm;      // [kMaxPages] 64-bit parent sector dirty bitmask per page (nullptr => all dirty)
  const uint64_t*    root_pages;            // [kMaxPages * kPageEntries] optional base/root page backing array (nullptr => 0ULL)
  uint32_t           has_overflow;          // 0 => no child bucket has overflowed, 1 => test overflow_bm[b]
  uint32_t           parent_has_overflow;   // 0 => no parent bucket has overflowed, 1 => test parent_overflow_bm[pb]
  uint32_t           dense_cnt;             // Current promoted dense page count in this ASID
  uint32_t           parent_dense_cnt;      // Parent ASID promoted dense page count (COW gating)
  uint32_t           num_buckets;           // Child sparse bucket count (power-of-two; >= 64 enables dual-gate)
  uint32_t           parent_num_buckets;    // Parent sparse bucket count (0 when no Phase 1 parent COW arena)
  uint32_t           max_dense_slots;
};

struct BatchResultV76 {
  uint64_t read_val_xor;       // Inline XOR of all read values (child + Phase 1 COW parent)
  uint64_t read_key_hash_xor;  // Inline or dual-gated predicated warp-batched XOR of mix64(read_key)
  uint64_t ipc_xor;            // IPC m+2 lookahead dirty-sector XOR digest (scalar, warp-8, or reg-warp-8)
  uint64_t recovery_xor;       // rec_wide8 (4-sample, clean, any-block, or reg-any-block) XOR digest
  uint64_t ckpt_xor;           // Sparse checkpoint record emission XOR digest
  uint32_t ckpt_emitted;       // Number of sparse checkpoint records emitted
  uint32_t dense_hits;
  uint32_t sparse_hits;
  uint32_t parent_cow_hits;    // Phase 1 COW fallback hits served from parent arena
  uint32_t read_count;
  uint32_t dualgate_deferred;  // 1 if deferred warp mix64 was active for this batch, else 0
  uint32_t pf_gate_skips;      // Number of clean-page sparse bucket prefetches/probes skipped via exec_pf_gate
  uint32_t ovf_skip_exits;     // Number of home-bucket sparse read misses short-circuited via probe_ovf_skip
  uint32_t write_val_pfs;      // Number of ValBucket16 L1 prefetches issued ahead of sparse writes (write_val_pf)
  uint32_t rec_seg0_inserted;  // Number of segment-0 recovery records inserted by rec_seg0_uniq_insert_pass
  uint32_t bucket_cnt_skips;    // Number of sparse read empty/non-full short-circuits via bucket_cnt_fast
  uint32_t dense_fast_writes;   // Number of branchless direct dense writes executed via dense_write_fast
  uint32_t branchless_pfs;      // Number of unified branchless lookahead prefetches issued via pf_branchless
  uint32_t rec_fastskip_pages;  // Number of recovery pages fast-skipped via rec_page_fastskip sector bitmask
  uint32_t dual_cmov_pfs;       // Number of unified dual-cmov Phase 1 lookahead prefetches issued (pf_dual_cmov)
  uint32_t ipc_fused_slices;    // Number of IPC slices processed via fused warp-register accumulator (ipc_fused_zmm)
  uint32_t knuth_hoist_ops;     // Number of lookahead ops using hoisted Knuth bucket hashing (exec_knuth_hoist)
  uint32_t rec_fused_pairs;     // Number of recovery page pairs accumulated in fused warp-register pass (rec_fused_zmm)
  uint32_t dense_fast_ops;      // Number of ops handled on compact dense-first TX path (exec_dense_fast)
  uint32_t rec_compact_pairs;   // Number of recovery page pairs accumulated in compact fused pass (rec_fused_compact)
};

// Exact 64-bit modular arithmetic (SplitMix64 finalizer, mod 2^64).
__device__ __forceinline__ uint64_t mix64_dev(uint64_t x) {
  x ^= x >> 30;
  x *= kMixMul1;
  x ^= x >> 27;
  x *= kMixMul2;
  x ^= x >> 31;
  return x;
}

// v7.3 Upgrade 1 (`exec_knuth_hoist`): Hoisted Knuth bucket hash
// `(key * 2654435761u) >> 4u` computed once per lookahead op and reused across
// child and parent prefetch pipes with zero per-op hash-function branching.
__device__ __forceinline__ uint32_t knuth_bucket_hash_u32(uint64_t key) {
  return (static_cast<uint32_t>(key) * kKnuthHashMul) >> 4u;
}

__device__ __forceinline__ uint32_t knuth_bucket_index(
    uint32_t kh, uint32_t num_buckets) {
  return ((num_buckets & (num_buckets - 1u)) == 0u)
             ? (kh & (num_buckets - 1u))
             : (kh % num_buckets);
}

// Full 32-lane warp XOR reduction via butterfly shuffle.
__device__ __forceinline__ uint64_t warp_xor_reduce(uint64_t v) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;
  v ^= __shfl_xor_sync(kFullMask, v, 16);
  v ^= __shfl_xor_sync(kFullMask, v, 8);
  v ^= __shfl_xor_sync(kFullMask, v, 4);
  v ^= __shfl_xor_sync(kFullMask, v, 2);
  v ^= __shfl_xor_sync(kFullMask, v, 1);
  return v;
}

// 8-lane sub-warp XOR reduction (lanes 0..7) for rec_wide8, ipc_zmm8 & 4-slot ckpt chunks.
__device__ __forceinline__ uint64_t warp_xor_reduce_8(uint64_t v) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;
  v ^= __shfl_xor_sync(kFullMask, v, 4);
  v ^= __shfl_xor_sync(kFullMask, v, 2);
  v ^= __shfl_xor_sync(kFullMask, v, 1);
  return __shfl_sync(kFullMask, v, 0);
}

// Test whether `page` is marked dirty in the 128B (16 x uint64_t) L1/SMEM page bitmap.
// All 32 lanes read the same word -> uniform SMEM broadcast (0 bank conflicts).
__device__ __forceinline__ bool page_dirty_bm_test(
    const uint64_t* bm, uint32_t page) {
  return ((bm[page >> 6u] >> (page & 63u)) & 1ULL) != 0ULL;
}

// Test whether `bucket` has overflowed in the 256B (32 x uint64_t) L1/SMEM overflow bitmap.
// Covers up to 2,048 16-way buckets; buckets >= 2,048 conservatively return true.
// All 32 lanes read the same word -> uniform SMEM broadcast (0 bank conflicts).
__device__ __forceinline__ bool overflow_bm_test(
    const uint64_t* bm, uint32_t bucket) {
  if (bucket >= kMaxOvfBuckets) {
    return true;
  }
  return ((bm[bucket >> 6u] >> (bucket & 63u)) & 1ULL) != 0ULL;
}

// SM80+/SM90+ 16-byte asynchronous global->shared copy (guarded >= SM80).
__device__ __forceinline__ void cp_async_16b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_src)
               : "memory");
#else
  *reinterpret_cast<uint4*>(smem_dst) =
      *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

// SM80+/SM90+ 8-byte asynchronous global->shared copy for sparse ckpt gather.
__device__ __forceinline__ void cp_async_8b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
               :
               : "r"(smem_addr), "l"(gmem_src)
               : "memory");
#else
  *reinterpret_cast<uint64_t*>(smem_dst) =
      *reinterpret_cast<const uint64_t*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kPendingGroups>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kPendingGroups) : "memory");
#endif
}

// Coalesced 128B KeyBucket16 async prefetch: 8 lanes x 16B = 128B (0 bank conflicts).
__device__ __forceinline__ void prefetch_key_bucket_async(
    KeyBucket16* smem_dst, const KeyBucket16* gmem_src, uint32_t lane) {
  if (lane < 8u) {
    auto* dst = reinterpret_cast<uint4*>(smem_dst) + lane;
    const auto* src = reinterpret_cast<const uint4*>(gmem_src) + lane;
    cp_async_16b(dst, src);
  }
}

// v7.2 Upgrade 1 (`pf_dual_cmov`): Predicated 128B KeyBucket16 async prefetch
// for `parent_key_pipe` (8 lanes x 16B = 128B, 0 bank conflicts). Suppresses
// unused `parent_key_pipe` `cp.async` transfers on writes via SM80+/SM90+
// predicated PTX (`@%p0 cp.async.ca.shared.global`) without warp divergence.
__device__ __forceinline__ void prefetch_key_bucket_async_predicated(
    KeyBucket16* smem_dst,
    const KeyBucket16* gmem_src,
    bool enable,
    uint32_t lane) {
  const bool do_cp = enable && (lane < 8u);
  auto* dst = reinterpret_cast<uint4*>(smem_dst) + (lane & 7u);
  const auto* src = reinterpret_cast<const uint4*>(gmem_src) + (lane & 7u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t pred = do_cp ? 1u : 0u;
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile(
      "{\n\t"
      ".reg .pred %%p0;\n\t"
      "setp.ne.u32 %%p0, %0, 0;\n\t"
      "@%%p0 cp.async.ca.shared.global [%1], [%2], 16;\n\t"
      "}\n"
      :
      : "r"(pred), "r"(smem_addr), "l"(src)
      : "memory");
#else
  if (do_cp) {
    *dst = *src;
  }
#endif
}

// SM80+/SM90+ PTX global L1 cache-line prefetch helper (guarded >= SM80).
__device__ __forceinline__ void prefetch_global_l1(const void* gmem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("prefetch.global.L1 [%0];\n" : : "l"(gmem_addr));
#else
  (void)gmem_addr;
#endif
}

// v6.9 Upgrade 1 (`write_val_pf`): PTX L1 prefetch of ValBucket16 ahead of
// sparse writes to hide RFO/write-miss latency.
//   - mode 1 (`kVals64B`):  lane 0 prefetches first 64B (&val_bucket->vals[0]).
//   - mode 2 (`kVals128B`): lane 0 prefetches [0..63]B and lane 1 prefetches
//                           [64..127]B (&val_bucket->vals[8]) in parallel.
__device__ __forceinline__ void prefetch_val_bucket_l1(
    const ValBucket16* val_bucket, uint32_t write_val_pf, uint32_t lane) {
  if (write_val_pf == static_cast<uint32_t>(WriteValPfMode::kVals64B)) {
    if (lane == 0u) {
      prefetch_global_l1(&val_bucket->vals[0]);
    }
  } else if (write_val_pf >= static_cast<uint32_t>(WriteValPfMode::kVals128B)) {
    if (lane == 0u) {
      prefetch_global_l1(&val_bucket->vals[0]);
    } else if (lane == 1u) {
      prefetch_global_l1(&val_bucket->vals[8]);
    }
  }
}

// v7.1 Upgrade 1 (`pf_branchless`): Predicated/branchless PTX L1 prefetch of
// ValBucket16 on mixed read/write streams without branching on `next_op.kind`.
// Uses SM80+/SM90+ predicated PTX (`@%p0 prefetch.global.L1`) so read ops
// suppress the L1 value prefetch with zero warp divergence.
__device__ __forceinline__ void prefetch_val_bucket_l1_predicated(
    const ValBucket16* val_bucket,
    uint32_t write_val_pf,
    bool is_write,
    uint32_t lane) {
  const bool pf_lo =
      is_write &&
      (write_val_pf >= static_cast<uint32_t>(WriteValPfMode::kVals64B)) &&
      (lane == 0u);
  const bool pf_hi =
      is_write &&
      (write_val_pf >= static_cast<uint32_t>(WriteValPfMode::kVals128B)) &&
      (lane == 1u);
  const void* addr =
      (lane == 0u) ? static_cast<const void*>(&val_bucket->vals[0])
                   : static_cast<const void*>(&val_bucket->vals[8]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t pred = (pf_lo || pf_hi) ? 1u : 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred %%p0;\n\t"
      "setp.ne.u32 %%p0, %0, 0;\n\t"
      "@%%p0 prefetch.global.L1 [%1];\n\t"
      "}\n"
      :
      : "r"(pred), "l"(addr));
#else
  if (pf_lo || pf_hi) {
    prefetch_global_l1(addr);
  }
#endif
}

// v7.2 Upgrade 1 (`pf_dual_cmov`): Predicated dual-64B L1 prefetch of both
// halves of `ValBucket16` (`vals[0]` on lane 0 and `vals[8]` on lane 1) on
// writes while suppressing wasted `ValBucket16` L1 prefetches on reads.
__device__ __forceinline__ void prefetch_val_bucket_dual128_l1_predicated(
    const ValBucket16* val_bucket,
    bool is_write,
    uint32_t lane) {
  const bool do_pf = is_write && (lane < 2u);
  const void* addr =
      (lane == 0u) ? static_cast<const void*>(&val_bucket->vals[0])
                   : static_cast<const void*>(&val_bucket->vals[8]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t pred = do_pf ? 1u : 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred %%p0;\n\t"
      "setp.ne.u32 %%p0, %0, 0;\n\t"
      "@%%p0 prefetch.global.L1 [%1];\n\t"
      "}\n"
      :
      : "r"(pred), "l"(addr));
#else
  if (do_pf) {
    prefetch_global_l1(addr);
  }
#endif
}

// v7.1 Upgrade 2 (`rec_page_fastskip`): Compute 4-sample 64-bit sector bitmask
// for a 512-word (4 KiB) page (64 sectors x 8 words/sector, `off >> 3u`).
__device__ __forceinline__ uint64_t compute_rec_sector_mask4(uint64_t key_base) {
  constexpr uint32_t kSampleStep = kPageEntries / kRecoverySamplesPerPage;  // 128
  uint64_t s_mask = 0ULL;
#if defined(__CUDACC__)
#pragma unroll
#endif
  for (uint32_t s = 0u; s < kRecoverySamplesPerPage; ++s) {
    const uint32_t off =
        static_cast<uint32_t>(key_base + static_cast<uint64_t>(s * kSampleStep)) & kPageMask;
    s_mask |= (1ULL << (off >> 3u));
  }
  return s_mask;
}

// Coalesced 32B IpcDescV76 async prefetch: 2 lanes x 16B = 32B (0 bank conflicts).
__device__ __forceinline__ void prefetch_ipc_desc_async(
    IpcDescV76* smem_dst, const IpcDescV76* gmem_src, uint32_t lane) {
  if (lane < 2u) {
    auto* dst = reinterpret_cast<uint4*>(smem_dst) + lane;
    const auto* src = reinterpret_cast<const uint4*>(gmem_src) + lane;
    cp_async_16b(dst, src);
  }
}

// 4-ahead sparse checkpoint gather prefetch into 4 x 16B SMEM stage (0 bank conflicts).
// Lanes 0..3 gather 8B keys into smem_stage[0..3].key (bank pairs 0-1, 4-5, 8-9, 12-13).
// Lanes 4..7 gather 8B vals into smem_stage[0..3].val (bank pairs 2-3, 6-7, 10-11, 14-15).
__device__ __forceinline__ void prefetch_ckpt_4ahead_async(
    CkptRecordV76* smem_stage,
    const ArenaV76& arena,
    const uint32_t* slots,
    uint32_t base_idx,
    uint32_t num_slots,
    uint32_t lane) {
  if (lane < (kCkptPrefetchAhead * 2u)) {
    const uint32_t local_idx = lane & (kCkptPrefetchAhead - 1u);
    const uint32_t slot_pos  = base_idx + local_idx;
    if (slot_pos < num_slots) {
      const uint32_t s = slots[slot_pos];
      const uint32_t b = (s >> 4u) % arena.num_buckets;
      const uint32_t w = s & (kWays - 1u);
      if (lane < kCkptPrefetchAhead) {
        cp_async_8b(&smem_stage[local_idx].key, &arena.key_buckets[b].keys[w]);
      } else {
        cp_async_8b(&smem_stage[local_idx].val, &arena.val_buckets[b].vals[w]);
      }
    }
  }
}

// Dual-gated batch_read_mix resolution (preserved from v6.4/v6.5/v6.6/v6.7).
// Mode 2 (kDualGate) enables deferred 32-lane warp mix64 STRICTLY when
// `dense_cnt == 0 && parent_dense_cnt == 0 && num_buckets >= 64`.
__device__ __forceinline__ bool resolve_batch_read_mix(
    uint32_t batch_read_mix_mode,
    uint32_t dense_cnt,
    uint32_t parent_dense_cnt,
    uint32_t num_buckets) {
  if (batch_read_mix_mode == static_cast<uint32_t>(BatchReadMixMode::kAlways)) {
    return true;
  }
  if (batch_read_mix_mode == static_cast<uint32_t>(BatchReadMixMode::kDualGate)) {
    return (dense_cnt == 0u) &&
           (parent_dense_cnt == 0u) &&
           (num_buckets >= kDualGateMinBuckets);
  }
  return false;
}

// Resolve dense page pointer with dense_cnt-gated fast-path.
// When dense_cnt == 0, skips both dense_ptrs[page] and emeta[page] indirection.
__device__ __forceinline__ uint64_t* resolve_dense_ptr(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    uint32_t page,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast) {
  if (dense_cnt == 0u) {
    return nullptr;
  }
  if (dense_ptr_fast != 0u) {
    return s_dense_ptrs[page];
  }
  if (arena.emeta != nullptr) {
    const uint32_t slot = arena.emeta[page];
    if (slot != kEmetaSparseSentinel && slot < arena.max_dense_slots) {
      return arena.dense_pool + static_cast<size_t>(slot) * kPageEntries;
    }
  }
  return nullptr;
}

// v7.0 Upgrade 2 (`dense_write_fast`): Branchless direct dense write and
// dirty/epoch bitmap mark using direct `smem.dense_ptrs[page]` without `emeta`
// indirection or branch mispredictions. Each dense slot owns 8 x uint64_t
// bitmap words (`kDenseSlotBmWords = 8`, 512 entries per slot).
__device__ __forceinline__ void dense_write_branchless_mark(
    const ArenaV76& arena,
    uint64_t* dp,
    uint32_t idx,
    uint64_t val) {
  dp[idx] = val;
  const uint32_t word_off = idx >> 6u;
  const uint64_t bit_mask = 1ULL << (idx & 63u);
  const size_t slot = static_cast<size_t>(dp - arena.dense_pool) >> 9u;
  const size_t bm_idx =
      (slot * static_cast<size_t>(kDenseSlotBmWords)) | static_cast<size_t>(word_off);
  if (arena.dense_dirty_bm != nullptr) {
    arena.dense_dirty_bm[bm_idx] |= bit_mask;
  }
  if (arena.dense_epoch_bm != nullptr) {
    arena.dense_epoch_bm[bm_idx] |= bit_mask;
  }
}

// Secondary linear-probe fallback on a full home-bucket sparse read miss.
// Returns hit_mask (non-zero if found) and writes the matched bucket to `hit_bucket`.
__device__ __forceinline__ uint32_t probe_secondary_buckets_warp(
    const KeyBucket16* key_buckets,
    uint32_t num_buckets,
    uint32_t home_bucket,
    uint64_t target_key,
    uint32_t lane,
    uint32_t& hit_bucket) {
  constexpr uint32_t kHalfMask = 0x0000FFFFu;
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  for (uint32_t step = 1u; step < num_buckets; ++step) {
    const uint32_t bp = (home_bucket + step) % num_buckets;
    uint32_t p_hit   = 0u;
    uint32_t p_empty = 0u;
    if (lane < kWays) {
      const uint64_t pk = key_buckets[bp].keys[lane];
      p_hit   = __ballot_sync(kHalfMask, pk == target_key);
      p_empty = __ballot_sync(kHalfMask, pk == kEmptyKey);
    }
    p_hit   = __shfl_sync(kFullMask, p_hit, 0);
    p_empty = __shfl_sync(kFullMask, p_empty, 0);
    if (p_hit != 0u) {
      hit_bucket = bp;
      return p_hit;
    }
    if (p_empty != 0u) {
      return 0u;
    }
  }
  return 0u;
}

// Predicated tail-free 32-lane deferred read-key mix64 commit (preserved from v6.4..v6.7).
// Masks inactive lanes cleanly via branchless `pred_mask` without scalar
// remainder loops; skips wave 1 uniformly across the warp when read_count <= 32.
// Exact 64-bit bit-equivalence: XOR_{i=0..read_count-1} mix64_dev(s_read_keys[i]).
__device__ __forceinline__ uint64_t commit_deferred_read_keys_predicated(
    const uint64_t* s_read_keys, uint32_t read_count, uint32_t lane) {
  if (read_count == 0u) {
    return 0ULL;
  }

  uint64_t acc = 0ULL;
#if defined(__CUDACC__)
#pragma unroll
#endif
  for (uint32_t wave = 0u; wave < 2u; ++wave) {
    const uint32_t wave_base = wave << 5u;
    if (wave_base >= read_count) {
      break;  // Uniform across all 32 lanes (zero warp divergence).
    }
    const uint32_t idx = wave_base | lane;
    const bool active = (idx < read_count);
    const uint64_t pred_mask = active ? ~0ULL : 0ULL;
    const uint64_t key = active ? s_read_keys[idx] : 0ULL;
    const uint64_t hashed = mix64_dev(key);
    acc ^= (hashed & pred_mask);
  }
  return warp_xor_reduce(acc);
}

// Helper: lookup a single (bucket, key) value in a sparse bucket (with optional
// Phase 1 COW parent-arena fallback when child misses).
__device__ __forceinline__ uint64_t warp_lookup_sparse_value(
    const ArenaV76& arena,
    uint32_t bucket_idx,
    uint64_t key,
    uint32_t lane) {
  constexpr uint32_t kHalfMask = 0x0000FFFFu;
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  const uint32_t b = bucket_idx % arena.num_buckets;
  uint32_t hit_mask = 0u;
  if (lane < kWays) {
    const uint64_t k = arena.key_buckets[b].keys[lane];
    hit_mask = __ballot_sync(kHalfMask, k == key);
  }
  hit_mask = __shfl_sync(kFullMask, hit_mask, 0);

  uint64_t val = 0ULL;
  if (hit_mask != 0u) {
    const uint32_t slot = static_cast<uint32_t>(__ffs(hit_mask) - 1);
    if (lane == 0u) {
      val = arena.val_buckets[b].vals[slot];
    }
    return __shfl_sync(kFullMask, val, 0);
  }

  if (arena.parent_key_buckets != nullptr &&
      arena.parent_val_buckets != nullptr &&
      arena.parent_num_buckets > 0u) {
    const uint32_t pb = bucket_idx % arena.parent_num_buckets;
    uint32_t parent_hit_mask = 0u;
    if (lane < kWays) {
      const uint64_t pk = arena.parent_key_buckets[pb].keys[lane];
      parent_hit_mask = __ballot_sync(kHalfMask, pk == key);
    }
    parent_hit_mask = __shfl_sync(kFullMask, parent_hit_mask, 0);
    if (parent_hit_mask != 0u) {
      const uint32_t pslot = static_cast<uint32_t>(__ffs(parent_hit_mask) - 1);
      if (lane == 0u) {
        val = arena.parent_val_buckets[pb].vals[pslot];
      }
      return __shfl_sync(kFullMask, val, 0);
    }
  }
  return 0ULL;
}

// Helper: lookup a single (page, bucket, key) value across dense or sparse arena.
__device__ __forceinline__ uint64_t warp_lookup_value(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    uint32_t page,
    uint32_t bucket_idx,
    uint64_t key,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t lane) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  const uint64_t* dp =
      resolve_dense_ptr(arena, s_dense_ptrs, page, dense_cnt, dense_ptr_fast);
  if (dp != nullptr) {
    uint64_t val = 0ULL;
    if (lane == 0u) {
      val = dp[static_cast<uint32_t>(key) & kPageMask];
    }
    return __shfl_sync(kFullMask, val, 0);
  }
  return warp_lookup_sparse_value(arena, bucket_idx, key, lane);
}

// Preserved v6.4..v6.7 `ckpt_pf` 2-stage cp.async 4-ahead gather prefetch pass
// for sparse checkpoint record emission from `dirty_slots` / `epoch_slots`.
__device__ __forceinline__ uint64_t ckpt_gather_prefetch_pass(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    CkptRecordV76 s_ckpt_pipe[2][kWarpsPerBlock][kCkptPrefetchAhead],
    const CkptDescV76* ckpt,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t ckpt_pf,
    uint32_t warp_id,
    uint32_t lane,
    uint32_t& emitted_count) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;
  emitted_count = 0u;

  if (ckpt == nullptr) {
    return 0ULL;
  }

  const bool compact = (ckpt->do_compact != 0u);
  const uint32_t* active_slots = compact ? ckpt->dirty_slots : ckpt->epoch_slots;
  const uint32_t num_slots = compact ? ckpt->num_dirty : ckpt->num_epoch;
  if (active_slots == nullptr || num_slots == 0u) {
    return 0ULL;
  }

  uint64_t ckpt_xor = 0ULL;
  uint32_t emit_cursor = 0u;

  if (ckpt_pf != 0u) {
    // Prime stage 0 with the first 4-slot chunk [0..3].
    prefetch_ckpt_4ahead_async(
        s_ckpt_pipe[0][warp_id], arena, active_slots, 0u, num_slots, lane);
    cp_async_commit();

    uint32_t stage = 0u;
    for (uint32_t base = 0u; base < num_slots; base += kCkptPrefetchAhead) {
      const uint32_t next_base = base + kCkptPrefetchAhead;
      const bool has_next = (next_base < num_slots);
      if (has_next) {
        // Issue 4-ahead gather prefetch into the alternate stage.
        prefetch_ckpt_4ahead_async(
            s_ckpt_pipe[stage ^ 1u][warp_id], arena, active_slots, next_base, num_slots, lane);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp(kFullMask);

      bool emit_lane = false;
      CkptRecordV76 rec{0ULL, 0ULL};
      if (lane < kCkptPrefetchAhead && (base + lane) < num_slots) {
        rec = s_ckpt_pipe[stage][warp_id][lane];
        if (rec.key != kEmptyKey) {
          if (dense_cnt == 0u) {
            emit_lane = true;
          } else {
            const uint32_t pg = static_cast<uint32_t>(rec.key >> 9u) & (kMaxPages - 1u);
            emit_lane =
                (resolve_dense_ptr(arena, s_dense_ptrs, pg, dense_cnt, dense_ptr_fast) == nullptr);
          }
        }
      }

      const uint32_t emit_mask = __ballot_sync(kFullMask, emit_lane);
      if (ckpt->out_records != nullptr && emit_lane) {
        const uint32_t local_off = static_cast<uint32_t>(
            __popc(emit_mask & ((1u << lane) - 1u)));
        ckpt->out_records[emit_cursor + local_off] = rec;
      }
      emit_cursor += static_cast<uint32_t>(__popc(emit_mask));

      const uint64_t lane_hash = emit_lane ? mix64_dev(rec.key ^ rec.val) : 0ULL;
      ckpt_xor ^= warp_xor_reduce_8(lane_hash);
      stage ^= 1u;
    }

    cp_async_wait<0>();
    __syncwarp(kFullMask);
  } else {
    // Unprefetched baseline path (ckpt_pf == 0): direct synchronous gather.
    for (uint32_t base = 0u; base < num_slots; base += kCkptPrefetchAhead) {
      bool emit_lane = false;
      CkptRecordV76 rec{0ULL, 0ULL};
      if (lane < kCkptPrefetchAhead && (base + lane) < num_slots) {
        const uint32_t s = active_slots[base + lane];
        const uint32_t b = (s >> 4u) % arena.num_buckets;
        const uint32_t w = s & (kWays - 1u);
        rec.key = arena.key_buckets[b].keys[w];
        rec.val = arena.val_buckets[b].vals[w];
        if (rec.key != kEmptyKey) {
          if (dense_cnt == 0u) {
            emit_lane = true;
          } else {
            const uint32_t pg = static_cast<uint32_t>(rec.key >> 9u) & (kMaxPages - 1u);
            emit_lane =
                (resolve_dense_ptr(arena, s_dense_ptrs, pg, dense_cnt, dense_ptr_fast) == nullptr);
          }
        }
      }

      const uint32_t emit_mask = __ballot_sync(kFullMask, emit_lane);
      if (ckpt->out_records != nullptr && emit_lane) {
        const uint32_t local_off = static_cast<uint32_t>(
            __popc(emit_mask & ((1u << lane) - 1u)));
        ckpt->out_records[emit_cursor + local_off] = rec;
      }
      emit_cursor += static_cast<uint32_t>(__popc(emit_mask));

      const uint64_t lane_hash = emit_lane ? mix64_dev(rec.key ^ rec.val) : 0ULL;
      ckpt_xor ^= warp_xor_reduce_8(lane_hash);
    }
  }

  emitted_count = emit_cursor;
  return ckpt_xor;
}

// Recovery Mode 0: 4-sample recovery warp reduction fallback (`rec_wide8 == 0`).
__device__ __forceinline__ uint64_t mixed_page_recovery_reduce_4(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t lane) {
  const uint32_t samples =
      (n_ops < kRecoverySamplesPerPage) ? n_ops : kRecoverySamplesPerPage;
  const uint32_t stride = (samples > 0u) ? (n_ops / samples) : 1u;

  uint64_t lane_payload = 0ULL;
  for (uint32_t s = 0u; s < samples; ++s) {
    const TxOp op = batch_ops[s * stride];
    const uint32_t page = op.page_id & (kMaxPages - 1u);
    const uint64_t val = warp_lookup_value(
        arena, s_dense_ptrs, page, op.bucket_idx, op.key,
        dense_cnt, dense_ptr_fast, lane);
    if (lane == s) {
      lane_payload = op.key ^ val;
    }
  }

  const uint64_t hashed = (lane < samples) ? mix64_dev(lane_payload) : 0ULL;
  return warp_xor_reduce_8(hashed);
}

// Recovery Mode 1a: Clean-block 2-page 8-sample pairing (`rec_wide8 == 1`).
// Pairs 2 dense pages (4 samples from page0 on lanes 0..3, 4 samples from
// page1 on lanes 4..7) in a single coalesced warp-level mix64_dev reduction.
// Exact bit-equivalence with scalar oracle: XOR_{s=0..7} mix64(key_s ^ val_s).
__device__ __forceinline__ uint64_t rec_2pages_8sample_clean(
    const uint64_t* dp0,
    const uint64_t* dp1,
    uint64_t key_base0,
    uint64_t key_base1,
    uint32_t lane) {
  constexpr uint32_t kSampleStep = kPageEntries / kRecoverySamplesPerPage;  // 128
  uint64_t hashed = 0ULL;
  if (lane < kRecoveryWide8Samples) {
    const bool is_pg1 = (lane >= kRecoverySamplesPerPage);
    const uint32_t local_s = lane & (kRecoverySamplesPerPage - 1u);
    const uint64_t key = (is_pg1 ? key_base1 : key_base0) +
                         static_cast<uint64_t>(local_s * kSampleStep);
    const uint32_t word_idx = static_cast<uint32_t>(key) & kPageMask;
    const uint64_t val = is_pg1 ? dp1[word_idx] : dp0[word_idx];
    hashed = mix64_dev(key ^ val);
  }
  return warp_xor_reduce_8(hashed);
}

// Recovery Mode 1b: Clean-block 2-page / mixed-page 8-tuple batched reduction (`rec_wide8 == 1`).
__device__ __forceinline__ uint64_t rec_wide8_mixed_batch_reduce(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    const TxOp* batch_ops,
    uint32_t n_ops,
    const RecoveryPagePair* clean_pair,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t lane) {
  // Fast clean-block 2-page pairing when an explicit clean pair is dense-resident.
  if (clean_pair != nullptr && dense_cnt > 0u) {
    const uint32_t p0 = clean_pair->page0 & (kMaxPages - 1u);
    const uint32_t p1 = clean_pair->page1 & (kMaxPages - 1u);
    const uint64_t* dp0 = resolve_dense_ptr(arena, s_dense_ptrs, p0, dense_cnt, dense_ptr_fast);
    const uint64_t* dp1 = resolve_dense_ptr(arena, s_dense_ptrs, p1, dense_cnt, dense_ptr_fast);
    if (dp0 != nullptr && dp1 != nullptr) {
      return rec_2pages_8sample_clean(
          dp0, dp1, clean_pair->key_base0, clean_pair->key_base1, lane);
    }
  }

  // General mixed-page fallback: batch up to 8 (key, val) tuples across pages
  // into warp lanes 0..7, then fire one coalesced 8-lane mix64_dev + XOR reduce.
  const uint32_t samples =
      (n_ops < kRecoveryWide8Samples) ? n_ops : kRecoveryWide8Samples;
  const uint32_t stride = (samples > 0u) ? (n_ops / samples) : 1u;

  uint64_t lane_key = 0ULL;
  uint64_t lane_val = 0ULL;
  for (uint32_t s = 0u; s < samples; ++s) {
    const TxOp op = batch_ops[s * stride];
    const uint32_t page = op.page_id & (kMaxPages - 1u);
    const uint64_t val = warp_lookup_value(
        arena, s_dense_ptrs, page, op.bucket_idx, op.key,
        dense_cnt, dense_ptr_fast, lane);
    if (lane == s) {
      lane_key = op.key;
      lane_val = val;
    }
  }

  const uint64_t hashed = (lane < samples) ? mix64_dev(lane_key ^ lane_val) : 0ULL;
  return warp_xor_reduce_8(hashed);
}

// Recovery Mode 2 (`rec_wide8 == 2`): Preserved v6.5 any-block 2-page 8-sample reduction.
__device__ __forceinline__ uint64_t rec_anyblock_wide8_reduce(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    const TxOp* batch_ops,
    uint32_t n_ops,
    const RecoveryPagePair* page_pair,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t lane) {
  constexpr uint32_t kSampleStep = kPageEntries / kRecoverySamplesPerPage;  // 128

  if (page_pair != nullptr) {
    const uint32_t p0 = page_pair->page0 & (kMaxPages - 1u);
    const uint32_t p1 = page_pair->page1 & (kMaxPages - 1u);
    const uint64_t* dp0 = resolve_dense_ptr(arena, s_dense_ptrs, p0, dense_cnt, dense_ptr_fast);
    const uint64_t* dp1 = resolve_dense_ptr(arena, s_dense_ptrs, p1, dense_cnt, dense_ptr_fast);

    // Both pages dense: zero-overhead 8-lane coalesced direct load + mix64_dev.
    if (dp0 != nullptr && dp1 != nullptr) {
      return rec_2pages_8sample_clean(
          dp0, dp1, page_pair->key_base0, page_pair->key_base1, lane);
    }

    // Any-block pair (dense+sparse, sparse+dense, sparse+sparse, or clean):
    // gather 4 samples from page0 into lanes 0..3 and 4 samples from page1
    // into lanes 4..7, then execute one coalesced 8-lane mix64_dev + XOR reduce.
    uint64_t lane_key = 0ULL;
    uint64_t lane_val = 0ULL;

    // Page 0 -> lanes 0..3
    if (dp0 != nullptr) {
      if (lane < kRecoverySamplesPerPage) {
        const uint64_t key = page_pair->key_base0 +
                             static_cast<uint64_t>(lane * kSampleStep);
        lane_key = key;
        lane_val = dp0[static_cast<uint32_t>(key) & kPageMask];
      }
    } else {
#if defined(__CUDACC__)
#pragma unroll
#endif
      for (uint32_t s = 0u; s < kRecoverySamplesPerPage; ++s) {
        const uint64_t key = page_pair->key_base0 +
                             static_cast<uint64_t>(s * kSampleStep);
        const uint64_t val =
            warp_lookup_sparse_value(arena, page_pair->bucket0, key, lane);
        if (lane == s) {
          lane_key = key;
          lane_val = val;
        }
      }
    }

    // Page 1 -> lanes 4..7
    if (dp1 != nullptr) {
      if (lane >= kRecoverySamplesPerPage && lane < kRecoveryWide8Samples) {
        const uint32_t local_s = lane - kRecoverySamplesPerPage;
        const uint64_t key = page_pair->key_base1 +
                             static_cast<uint64_t>(local_s * kSampleStep);
        lane_key = key;
        lane_val = dp1[static_cast<uint32_t>(key) & kPageMask];
      }
    } else {
#if defined(__CUDACC__)
#pragma unroll
#endif
      for (uint32_t s = 0u; s < kRecoverySamplesPerPage; ++s) {
        const uint64_t key = page_pair->key_base1 +
                             static_cast<uint64_t>(s * kSampleStep);
        const uint64_t val =
            warp_lookup_sparse_value(arena, page_pair->bucket1, key, lane);
        if (lane == (kRecoverySamplesPerPage + s)) {
          lane_key = key;
          lane_val = val;
        }
      }
    }

    const uint64_t hashed =
        (lane < kRecoveryWide8Samples) ? mix64_dev(lane_key ^ lane_val) : 0ULL;
    return warp_xor_reduce_8(hashed);
  }

  // Fallback when no explicit RecoveryPagePair is supplied: pair consecutive
  // batch ops across any pages into lanes 0..7 and fire one 8-lane reduction.
  return rec_wide8_mixed_batch_reduce(
      arena, s_dense_ptrs, batch_ops, n_ops, nullptr,
      dense_cnt, dense_ptr_fast, lane);
}

// Preserved v6.6/v6.7 (`rec_wide8 == 3`) + v7.1 Upgrade 2 (`rec_page_fastskip`):
// Register-resident any-block 2-page 8-sample coalesced reduction.
// Keeps all 8 `(key, val)` pairs strictly in warp registers across lanes 0..7
// (zero SMEM staging, zero local memory buffer traffic) and fast-paths clean
// dense page pairs with zero branch divergence across all 32 lanes via
// branchless pointer/key selection + predicated load/mix64.
// When `rec_page_fastskip != 0u`, computes the 4-sample 64-bit sector bitmask
// `s_mask` for page0 and page1 once per page; if `((a_sbm | p_sbm) & s_mask) == 0ULL`,
// skips all 4 sparse bucket probes for that page and directly loads the 4
// root/base samples into warp registers (`++rec_fastskip_pages`).
// Exact 64-bit SplitMix64 XOR bit-equivalence vs. scalar oracle & rec_wide8=2.
__device__ __forceinline__ uint64_t rec_anyblock_reg_wide8_reduce(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    const TxOp* batch_ops,
    uint32_t n_ops,
    const RecoveryPagePair* page_pair,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t rec_page_fastskip,
    uint32_t lane,
    uint32_t& rec_fastskip_pages) {
  constexpr uint32_t kSampleStep = kPageEntries / kRecoverySamplesPerPage;  // 128

  if (page_pair != nullptr) {
    const uint32_t p0 = page_pair->page0 & (kMaxPages - 1u);
    const uint32_t p1 = page_pair->page1 & (kMaxPages - 1u);
    const uint64_t* dp0 = resolve_dense_ptr(arena, s_dense_ptrs, p0, dense_cnt, dense_ptr_fast);
    const uint64_t* dp1 = resolve_dense_ptr(arena, s_dense_ptrs, p1, dense_cnt, dense_ptr_fast);

    // Clean dense page pair fast-path: zero branch divergence across all 32 lanes.
    if (dp0 != nullptr && dp1 != nullptr) {
      const bool active       = (lane < kRecoveryWide8Samples);
      const bool is_pg1       = (lane >= kRecoverySamplesPerPage);
      const uint32_t local_s  = lane & (kRecoverySamplesPerPage - 1u);
      const uint64_t* dp      = is_pg1 ? dp1 : dp0;
      const uint64_t reg_key  = (is_pg1 ? page_pair->key_base1 : page_pair->key_base0) +
                                static_cast<uint64_t>(local_s * kSampleStep);
      const uint32_t word_idx = static_cast<uint32_t>(reg_key) & kPageMask;
      const uint64_t reg_val  = active ? dp[word_idx] : 0ULL;
      const uint64_t pred_mask = active ? ~0ULL : 0ULL;
      const uint64_t hashed   = mix64_dev(reg_key ^ reg_val) & pred_mask;
      return warp_xor_reduce_8(hashed);
    }

    const bool has_parent =
        (arena.parent_key_buckets != nullptr) &&
        (arena.parent_val_buckets != nullptr) &&
        (arena.parent_num_buckets > 0u);

    // Any-block register-resident path (dense+sparse, sparse+dense, sparse+sparse):
    // Keep all 8 (key, val) pairs strictly in per-lane warp registers (reg_key, reg_val).
    uint64_t reg_key = 0ULL;
    uint64_t reg_val = 0ULL;

    // Page 0 -> warp registers on lanes 0..3
    if (dp0 != nullptr) {
      const bool in_p0 = (lane < kRecoverySamplesPerPage);
      const uint64_t k0 = page_pair->key_base0 +
                          static_cast<uint64_t>((lane & (kRecoverySamplesPerPage - 1u)) * kSampleStep);
      const uint64_t v0 = in_p0 ? dp0[static_cast<uint32_t>(k0) & kPageMask] : 0ULL;
      reg_key = in_p0 ? k0 : reg_key;
      reg_val = in_p0 ? v0 : reg_val;
    } else {
      bool fastskip_p0 = false;
      if (rec_page_fastskip != 0u) {
        const uint64_t s_mask = compute_rec_sector_mask4(page_pair->key_base0);
        const uint64_t a_sbm =
            (arena.sector_bm != nullptr) ? arena.sector_bm[p0] : ~0ULL;
        const uint64_t p_sbm =
            has_parent
                ? ((arena.parent_sector_bm != nullptr) ? arena.parent_sector_bm[p0] : ~0ULL)
                : 0ULL;
        fastskip_p0 = (((a_sbm | p_sbm) & s_mask) == 0ULL);
      }
      if (fastskip_p0) {
        const bool in_p0 = (lane < kRecoverySamplesPerPage);
        const uint64_t k0 = page_pair->key_base0 +
                            static_cast<uint64_t>((lane & (kRecoverySamplesPerPage - 1u)) * kSampleStep);
        const uint32_t word_idx = static_cast<uint32_t>(k0) & kPageMask;
        const uint64_t v0 =
            (in_p0 && arena.root_pages != nullptr)
                ? arena.root_pages[static_cast<size_t>(p0) * kPageEntries + word_idx]
                : 0ULL;
        reg_key = in_p0 ? k0 : reg_key;
        reg_val = in_p0 ? v0 : reg_val;
        ++rec_fastskip_pages;
      } else {
#if defined(__CUDACC__)
#pragma unroll
#endif
        for (uint32_t s = 0u; s < kRecoverySamplesPerPage; ++s) {
          const uint64_t k0 = page_pair->key_base0 +
                              static_cast<uint64_t>(s * kSampleStep);
          const uint64_t v0 =
              warp_lookup_sparse_value(arena, page_pair->bucket0, k0, lane);
          const bool sel = (lane == s);
          reg_key = sel ? k0 : reg_key;
          reg_val = sel ? v0 : reg_val;
        }
      }
    }

    // Page 1 -> warp registers on lanes 4..7
    if (dp1 != nullptr) {
      const bool in_p1 = (lane >= kRecoverySamplesPerPage) && (lane < kRecoveryWide8Samples);
      const uint32_t local_s = lane & (kRecoverySamplesPerPage - 1u);
      const uint64_t k1 = page_pair->key_base1 +
                          static_cast<uint64_t>(local_s * kSampleStep);
      const uint64_t v1 = in_p1 ? dp1[static_cast<uint32_t>(k1) & kPageMask] : 0ULL;
      reg_key = in_p1 ? k1 : reg_key;
      reg_val = in_p1 ? v1 : reg_val;
    } else {
      bool fastskip_p1 = false;
      if (rec_page_fastskip != 0u) {
        const uint64_t s_mask = compute_rec_sector_mask4(page_pair->key_base1);
        const uint64_t a_sbm =
            (arena.sector_bm != nullptr) ? arena.sector_bm[p1] : ~0ULL;
        const uint64_t p_sbm =
            has_parent
                ? ((arena.parent_sector_bm != nullptr) ? arena.parent_sector_bm[p1] : ~0ULL)
                : 0ULL;
        fastskip_p1 = (((a_sbm | p_sbm) & s_mask) == 0ULL);
      }
      if (fastskip_p1) {
        const bool in_p1 = (lane >= kRecoverySamplesPerPage) && (lane < kRecoveryWide8Samples);
        const uint32_t local_s = lane & (kRecoverySamplesPerPage - 1u);
        const uint64_t k1 = page_pair->key_base1 +
                            static_cast<uint64_t>(local_s * kSampleStep);
        const uint32_t word_idx = static_cast<uint32_t>(k1) & kPageMask;
        const uint64_t v1 =
            (in_p1 && arena.root_pages != nullptr)
                ? arena.root_pages[static_cast<size_t>(p1) * kPageEntries + word_idx]
                : 0ULL;
        reg_key = in_p1 ? k1 : reg_key;
        reg_val = in_p1 ? v1 : reg_val;
        ++rec_fastskip_pages;
      } else {
#if defined(__CUDACC__)
#pragma unroll
#endif
        for (uint32_t s = 0u; s < kRecoverySamplesPerPage; ++s) {
          const uint64_t k1 = page_pair->key_base1 +
                              static_cast<uint64_t>(s * kSampleStep);
          const uint64_t v1 =
              warp_lookup_sparse_value(arena, page_pair->bucket1, k1, lane);
          const bool sel = (lane == (kRecoverySamplesPerPage + s));
          reg_key = sel ? k1 : reg_key;
          reg_val = sel ? v1 : reg_val;
        }
      }
    }

    const uint64_t pred_mask = (lane < kRecoveryWide8Samples) ? ~0ULL : 0ULL;
    const uint64_t hashed = mix64_dev(reg_key ^ reg_val) & pred_mask;
    return warp_xor_reduce_8(hashed);
  }

  // Fallback when no explicit RecoveryPagePair is supplied: gather up to 8
  // (key, val) tuples strictly into warp registers (lanes 0..7) and reduce.
  const uint32_t samples =
      (n_ops < kRecoveryWide8Samples) ? n_ops : kRecoveryWide8Samples;
  const uint32_t stride = (samples > 0u) ? (n_ops / samples) : 1u;

  uint64_t reg_key = 0ULL;
  uint64_t reg_val = 0ULL;
  for (uint32_t s = 0u; s < samples; ++s) {
    const TxOp op = batch_ops[s * stride];
    const uint32_t page = op.page_id & (kMaxPages - 1u);
    const uint64_t val = warp_lookup_value(
        arena, s_dense_ptrs, page, op.bucket_idx, op.key,
        dense_cnt, dense_ptr_fast, lane);
    const bool sel = (lane == s);
    reg_key = sel ? op.key : reg_key;
    reg_val = sel ? val : reg_val;
  }

  const uint64_t pred_mask = (lane < samples) ? ~0ULL : 0ULL;
  const uint64_t hashed = mix64_dev(reg_key ^ reg_val) & pred_mask;
  return warp_xor_reduce_8(hashed);
}

// v7.3 Upgrade 2 (`rec_fused_zmm == 1`): Fused multi-pair register-resident
// recovery pass. Accumulates per-lane XOR across multiple recovery page pairs
// strictly into a single warp-register accumulator (`lane_xor_acc`) and
// executes `warp_xor_reduce_8` ONCE per recovery pass instead of once per page
// pair, plus a hoisted no-dense `sector_bm | parent_sector_bm` fast-skip path
// (`rec_fused_pairs` counter in `BatchResultV76`).
// Exact 64-bit SplitMix64 XOR bit-equivalence vs. per-pair `rec_anyblock_reg_wide8_reduce`.
__device__ __forceinline__ uint64_t rec_anyblock_reg_wide8_fused_pass(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    const TxOp* batch_ops,
    uint32_t n_ops,
    const RecoveryPagePair* page_pairs,
    uint32_t num_pairs,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t rec_page_fastskip,
    uint32_t lane,
    uint32_t& rec_fastskip_pages,
    uint32_t& rec_fused_pairs) {
  constexpr uint32_t kSampleStep = kPageEntries / kRecoverySamplesPerPage;  // 128

  if (page_pairs == nullptr || num_pairs == 0u) {
    return rec_anyblock_reg_wide8_reduce(
        arena, s_dense_ptrs, batch_ops, n_ops, nullptr,
        dense_cnt, dense_ptr_fast, rec_page_fastskip, lane, rec_fastskip_pages);
  }

  const bool has_parent =
      (arena.parent_key_buckets != nullptr) &&
      (arena.parent_val_buckets != nullptr) &&
      (arena.parent_num_buckets > 0u);
  const bool no_dense = (dense_cnt == 0u);
  const bool in_p0 = (lane < kRecoverySamplesPerPage);
  const bool in_p1 = (lane >= kRecoverySamplesPerPage) && (lane < kRecoveryWide8Samples);
  const uint32_t local_s = lane & (kRecoverySamplesPerPage - 1u);
  const uint64_t pred_mask = (lane < kRecoveryWide8Samples) ? ~0ULL : 0ULL;

  uint64_t lane_xor_acc = 0ULL;

  if (no_dense) {
    // Hoisted no-dense fast-skip path: zero dense pointer resolution per pair,
    // checking combined `sector_bm | parent_sector_bm` directly per page.
    for (uint32_t pi = 0u; pi < num_pairs; ++pi) {
      const RecoveryPagePair pair = page_pairs[pi];
      const uint32_t p0 = pair.page0 & (kMaxPages - 1u);
      const uint32_t p1 = pair.page1 & (kMaxPages - 1u);

      uint64_t reg_key = 0ULL;
      uint64_t reg_val = 0ULL;

      // Page 0 -> lanes 0..3
      {
        const uint64_t a_sbm0 =
            (arena.sector_bm != nullptr) ? arena.sector_bm[p0] : ~0ULL;
        const uint64_t p_sbm0 =
            has_parent
                ? ((arena.parent_sector_bm != nullptr) ? arena.parent_sector_bm[p0] : ~0ULL)
                : 0ULL;
        const uint64_t comb_sbm0 = a_sbm0 | p_sbm0;
        const bool fastskip_p0 =
            (comb_sbm0 == 0ULL) ||
            ((rec_page_fastskip != 0u) &&
             ((comb_sbm0 & compute_rec_sector_mask4(pair.key_base0)) == 0ULL));
        if (fastskip_p0) {
          const uint64_t k0 = pair.key_base0 +
                              static_cast<uint64_t>(local_s * kSampleStep);
          const uint32_t word_idx = static_cast<uint32_t>(k0) & kPageMask;
          const uint64_t v0 =
              (in_p0 && arena.root_pages != nullptr)
                  ? arena.root_pages[static_cast<size_t>(p0) * kPageEntries + word_idx]
                  : 0ULL;
          reg_key = in_p0 ? k0 : reg_key;
          reg_val = in_p0 ? v0 : reg_val;
          ++rec_fastskip_pages;
        } else {
#if defined(__CUDACC__)
#pragma unroll
#endif
          for (uint32_t s = 0u; s < kRecoverySamplesPerPage; ++s) {
            const uint64_t k0 = pair.key_base0 +
                                static_cast<uint64_t>(s * kSampleStep);
            const uint64_t v0 =
                warp_lookup_sparse_value(arena, pair.bucket0, k0, lane);
            const bool sel = (lane == s);
            reg_key = sel ? k0 : reg_key;
            reg_val = sel ? v0 : reg_val;
          }
        }
      }

      // Page 1 -> lanes 4..7
      {
        const uint64_t a_sbm1 =
            (arena.sector_bm != nullptr) ? arena.sector_bm[p1] : ~0ULL;
        const uint64_t p_sbm1 =
            has_parent
                ? ((arena.parent_sector_bm != nullptr) ? arena.parent_sector_bm[p1] : ~0ULL)
                : 0ULL;
        const uint64_t comb_sbm1 = a_sbm1 | p_sbm1;
        const bool fastskip_p1 =
            (comb_sbm1 == 0ULL) ||
            ((rec_page_fastskip != 0u) &&
             ((comb_sbm1 & compute_rec_sector_mask4(pair.key_base1)) == 0ULL));
        if (fastskip_p1) {
          const uint64_t k1 = pair.key_base1 +
                              static_cast<uint64_t>(local_s * kSampleStep);
          const uint32_t word_idx = static_cast<uint32_t>(k1) & kPageMask;
          const uint64_t v1 =
              (in_p1 && arena.root_pages != nullptr)
                  ? arena.root_pages[static_cast<size_t>(p1) * kPageEntries + word_idx]
                  : 0ULL;
          reg_key = in_p1 ? k1 : reg_key;
          reg_val = in_p1 ? v1 : reg_val;
          ++rec_fastskip_pages;
        } else {
#if defined(__CUDACC__)
#pragma unroll
#endif
          for (uint32_t s = 0u; s < kRecoverySamplesPerPage; ++s) {
            const uint64_t k1 = pair.key_base1 +
                                static_cast<uint64_t>(s * kSampleStep);
            const uint64_t v1 =
                warp_lookup_sparse_value(arena, pair.bucket1, k1, lane);
            const bool sel = (lane == (kRecoverySamplesPerPage + s));
            reg_key = sel ? k1 : reg_key;
            reg_val = sel ? v1 : reg_val;
          }
        }
      }

      lane_xor_acc ^= (mix64_dev(reg_key ^ reg_val) & pred_mask);
      ++rec_fused_pairs;
    }
  } else {
    // Mixed dense+sparse fused multi-pair path.
    for (uint32_t pi = 0u; pi < num_pairs; ++pi) {
      const RecoveryPagePair pair = page_pairs[pi];
      const uint32_t p0 = pair.page0 & (kMaxPages - 1u);
      const uint32_t p1 = pair.page1 & (kMaxPages - 1u);
      const uint64_t* dp0 =
          resolve_dense_ptr(arena, s_dense_ptrs, p0, dense_cnt, dense_ptr_fast);
      const uint64_t* dp1 =
          resolve_dense_ptr(arena, s_dense_ptrs, p1, dense_cnt, dense_ptr_fast);

      uint64_t reg_key = 0ULL;
      uint64_t reg_val = 0ULL;

      if (dp0 != nullptr && dp1 != nullptr) {
        const bool active = (lane < kRecoveryWide8Samples);
        const bool is_pg1 = (lane >= kRecoverySamplesPerPage);
        const uint64_t* dp = is_pg1 ? dp1 : dp0;
        reg_key = (is_pg1 ? pair.key_base1 : pair.key_base0) +
                  static_cast<uint64_t>(local_s * kSampleStep);
        const uint32_t word_idx = static_cast<uint32_t>(reg_key) & kPageMask;
        reg_val = active ? dp[word_idx] : 0ULL;
      } else {
        // Page 0 -> lanes 0..3
        if (dp0 != nullptr) {
          const uint64_t k0 = pair.key_base0 +
                              static_cast<uint64_t>(local_s * kSampleStep);
          const uint64_t v0 = in_p0 ? dp0[static_cast<uint32_t>(k0) & kPageMask] : 0ULL;
          reg_key = in_p0 ? k0 : reg_key;
          reg_val = in_p0 ? v0 : reg_val;
        } else {
          const uint64_t a_sbm0 =
              (arena.sector_bm != nullptr) ? arena.sector_bm[p0] : ~0ULL;
          const uint64_t p_sbm0 =
              has_parent
                  ? ((arena.parent_sector_bm != nullptr) ? arena.parent_sector_bm[p0] : ~0ULL)
                  : 0ULL;
          const uint64_t comb_sbm0 = a_sbm0 | p_sbm0;
          const bool fastskip_p0 =
              (comb_sbm0 == 0ULL) ||
              ((rec_page_fastskip != 0u) &&
               ((comb_sbm0 & compute_rec_sector_mask4(pair.key_base0)) == 0ULL));
          if (fastskip_p0) {
            const uint64_t k0 = pair.key_base0 +
                                static_cast<uint64_t>(local_s * kSampleStep);
            const uint32_t word_idx = static_cast<uint32_t>(k0) & kPageMask;
            const uint64_t v0 =
                (in_p0 && arena.root_pages != nullptr)
                    ? arena.root_pages[static_cast<size_t>(p0) * kPageEntries + word_idx]
                    : 0ULL;
            reg_key = in_p0 ? k0 : reg_key;
            reg_val = in_p0 ? v0 : reg_val;
            ++rec_fastskip_pages;
          } else {
#if defined(__CUDACC__)
#pragma unroll
#endif
            for (uint32_t s = 0u; s < kRecoverySamplesPerPage; ++s) {
              const uint64_t k0 = pair.key_base0 +
                                  static_cast<uint64_t>(s * kSampleStep);
              const uint64_t v0 =
                  warp_lookup_sparse_value(arena, pair.bucket0, k0, lane);
              const bool sel = (lane == s);
              reg_key = sel ? k0 : reg_key;
              reg_val = sel ? v0 : reg_val;
            }
          }
        }

        // Page 1 -> lanes 4..7
        if (dp1 != nullptr) {
          const uint64_t k1 = pair.key_base1 +
                              static_cast<uint64_t>(local_s * kSampleStep);
          const uint64_t v1 = in_p1 ? dp1[static_cast<uint32_t>(k1) & kPageMask] : 0ULL;
          reg_key = in_p1 ? k1 : reg_key;
          reg_val = in_p1 ? v1 : reg_val;
        } else {
          const uint64_t a_sbm1 =
              (arena.sector_bm != nullptr) ? arena.sector_bm[p1] : ~0ULL;
          const uint64_t p_sbm1 =
              has_parent
                  ? ((arena.parent_sector_bm != nullptr) ? arena.parent_sector_bm[p1] : ~0ULL)
                  : 0ULL;
          const uint64_t comb_sbm1 = a_sbm1 | p_sbm1;
          const bool fastskip_p1 =
              (comb_sbm1 == 0ULL) ||
              ((rec_page_fastskip != 0u) &&
               ((comb_sbm1 & compute_rec_sector_mask4(pair.key_base1)) == 0ULL));
          if (fastskip_p1) {
            const uint64_t k1 = pair.key_base1 +
                                static_cast<uint64_t>(local_s * kSampleStep);
            const uint32_t word_idx = static_cast<uint32_t>(k1) & kPageMask;
            const uint64_t v1 =
                (in_p1 && arena.root_pages != nullptr)
                    ? arena.root_pages[static_cast<size_t>(p1) * kPageEntries + word_idx]
                    : 0ULL;
            reg_key = in_p1 ? k1 : reg_key;
            reg_val = in_p1 ? v1 : reg_val;
            ++rec_fastskip_pages;
          } else {
#if defined(__CUDACC__)
#pragma unroll
#endif
            for (uint32_t s = 0u; s < kRecoverySamplesPerPage; ++s) {
              const uint64_t k1 = pair.key_base1 +
                                  static_cast<uint64_t>(s * kSampleStep);
              const uint64_t v1 =
                  warp_lookup_sparse_value(arena, pair.bucket1, k1, lane);
              const bool sel = (lane == (kRecoverySamplesPerPage + s));
              reg_key = sel ? k1 : reg_key;
              reg_val = sel ? v1 : reg_val;
            }
          }
        }
      }

      lane_xor_acc ^= (mix64_dev(reg_key ^ reg_val) & pred_mask);
      ++rec_fused_pairs;
    }
  }

  // Execute warp_xor_reduce_8 ONCE per recovery pass instead of once per page pair.
  return warp_xor_reduce_8(lane_xor_acc);
}

// v7.6 Upgrade 2 (`rec_fused_compact == 1`): __noinline__ compact fused
// warp-register recovery pass. Keeps recovery I-cache footprint minimal by
// avoiding inlining into `gno_kv16_s16_megakernel` and unifying page0/page1
// handling into a single compact loop while accumulating per-lane XOR across
// recovery page pairs and executing `warp_xor_reduce_8` ONCE per pass
// (`rec_compact_pairs` counter in `BatchResultV76`).
// Exact 64-bit SplitMix64 XOR bit-equivalence vs. `rec_anyblock_reg_wide8_fused_pass`.
__device__ __noinline__ uint64_t rec_anyblock_reg_wide8_fused_compact(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    const TxOp* batch_ops,
    uint32_t n_ops,
    const RecoveryPagePair* page_pairs,
    uint32_t num_pairs,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t rec_page_fastskip,
    uint32_t lane,
    uint32_t& rec_fastskip_pages,
    uint32_t& rec_compact_pairs) {
  constexpr uint32_t kSampleStep = kPageEntries / kRecoverySamplesPerPage;  // 128

  if (page_pairs == nullptr || num_pairs == 0u) {
    return rec_anyblock_reg_wide8_reduce(
        arena, s_dense_ptrs, batch_ops, n_ops, nullptr,
        dense_cnt, dense_ptr_fast, rec_page_fastskip, lane, rec_fastskip_pages);
  }

  const bool has_parent =
      (arena.parent_key_buckets != nullptr) &&
      (arena.parent_val_buckets != nullptr) &&
      (arena.parent_num_buckets > 0u);
  const uint32_t local_s = lane & (kRecoverySamplesPerPage - 1u);
  const uint64_t pred_mask = (lane < kRecoveryWide8Samples) ? ~0ULL : 0ULL;

  uint64_t lane_xor_acc = 0ULL;

  for (uint32_t pi = 0u; pi < num_pairs; ++pi) {
    const RecoveryPagePair pair = page_pairs[pi];
    const uint32_t pages[2] = {
        pair.page0 & (kMaxPages - 1u),
        pair.page1 & (kMaxPages - 1u),
    };
    const uint32_t buckets[2] = {pair.bucket0, pair.bucket1};
    const uint64_t key_bases[2] = {pair.key_base0, pair.key_base1};

    const uint64_t* dp0 =
        (dense_cnt > 0u)
            ? resolve_dense_ptr(arena, s_dense_ptrs, pages[0], dense_cnt, dense_ptr_fast)
            : nullptr;
    const uint64_t* dp1 =
        (dense_cnt > 0u)
            ? resolve_dense_ptr(arena, s_dense_ptrs, pages[1], dense_cnt, dense_ptr_fast)
            : nullptr;

    uint64_t reg_key = 0ULL;
    uint64_t reg_val = 0ULL;

    if (dp0 != nullptr && dp1 != nullptr) {
      const bool active = (lane < kRecoveryWide8Samples);
      const bool is_pg1 = (lane >= kRecoverySamplesPerPage);
      const uint64_t* dp = is_pg1 ? dp1 : dp0;
      reg_key = (is_pg1 ? key_bases[1] : key_bases[0]) +
                static_cast<uint64_t>(local_s * kSampleStep);
      const uint32_t word_idx = static_cast<uint32_t>(reg_key) & kPageMask;
      reg_val = active ? dp[word_idx] : 0ULL;
    } else {
      const uint64_t* dps[2] = {dp0, dp1};
      for (uint32_t side = 0u; side < 2u; ++side) {
        const uint32_t pg = pages[side];
        const uint64_t kb = key_bases[side];
        const uint32_t lane_base = side * kRecoverySamplesPerPage;
        const bool in_side =
            (lane >= lane_base) && (lane < (lane_base + kRecoverySamplesPerPage));

        if (dps[side] != nullptr) {
          const uint64_t k = kb + static_cast<uint64_t>(local_s * kSampleStep);
          const uint64_t v =
              in_side ? dps[side][static_cast<uint32_t>(k) & kPageMask] : 0ULL;
          reg_key = in_side ? k : reg_key;
          reg_val = in_side ? v : reg_val;
        } else {
          const uint64_t a_sbm =
              (arena.sector_bm != nullptr) ? arena.sector_bm[pg] : ~0ULL;
          const uint64_t p_sbm =
              has_parent
                  ? ((arena.parent_sector_bm != nullptr) ? arena.parent_sector_bm[pg] : ~0ULL)
                  : 0ULL;
          const uint64_t comb_sbm = a_sbm | p_sbm;
          const bool fastskip =
              (comb_sbm == 0ULL) ||
              ((rec_page_fastskip != 0u) &&
               ((comb_sbm & compute_rec_sector_mask4(kb)) == 0ULL));
          if (fastskip) {
            const uint64_t k = kb + static_cast<uint64_t>(local_s * kSampleStep);
            const uint32_t word_idx = static_cast<uint32_t>(k) & kPageMask;
            const uint64_t v =
                (in_side && arena.root_pages != nullptr)
                    ? arena.root_pages[static_cast<size_t>(pg) * kPageEntries + word_idx]
                    : 0ULL;
            reg_key = in_side ? k : reg_key;
            reg_val = in_side ? v : reg_val;
            ++rec_fastskip_pages;
          } else {
            for (uint32_t s = 0u; s < kRecoverySamplesPerPage; ++s) {
              const uint64_t k = kb + static_cast<uint64_t>(s * kSampleStep);
              const uint64_t v =
                  warp_lookup_sparse_value(arena, buckets[side], k, lane);
              const bool sel = (lane == (lane_base + s));
              reg_key = sel ? k : reg_key;
              reg_val = sel ? v : reg_val;
            }
          }
        }
      }
    }

    lane_xor_acc ^= (mix64_dev(reg_key ^ reg_val) & pred_mask);
    ++rec_compact_pairs;
  }

  // Execute warp_xor_reduce_8 ONCE per recovery pass.
  return warp_xor_reduce_8(lane_xor_acc);
}

// Preserved v6.7 (`ipc_zmm8 == 2`): Register-resident branchless 8-lane warp
// dirty 64-byte IPC sector hashing.
// Keeps all 8 dirty-sector words strictly in per-lane warp registers (zero SMEM
// staging, zero local memory buffer traffic) with predicated masking and
// branchless selection. Preserves exact 64-bit SplitMix64 XOR bit-equivalence
// vs. `ipc_dirty_sector_scalar` (`ipc_zmm8 == 0`) and `ipc_dirty_sector_warp8`
// (`ipc_zmm8 == 1`).
__device__ __forceinline__ uint64_t ipc_dirty_sector_reg_warp8(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    const IpcDescV76& desc,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t lane) {
  const uint32_t page = desc.page_id & (kMaxPages - 1u);
  const uint32_t n_words =
      (desc.slice_words > 0u && desc.slice_words < kIpcSectorWords)
          ? desc.slice_words
          : kIpcSectorWords;
  const uint64_t gen_tag = static_cast<uint64_t>(desc.gen_tag);
  const bool active = (lane < n_words);
  const uint64_t pred_mask = active ? ~0ULL : 0ULL;

  const uint64_t* dp =
      resolve_dense_ptr(arena, s_dense_ptrs, page, dense_cnt, dense_ptr_fast);

  uint64_t reg_val = 0ULL;
  if (dp != nullptr) {
    // Coalesced, branchless predicated 64B dense-sector load into warp registers.
    const uint32_t word_idx =
        (desc.base_key + (lane & (kIpcSectorWords - 1u))) & kPageMask;
    reg_val = active ? dp[word_idx] : 0ULL;
  } else {
    // Gather dirty-sector words strictly into per-lane warp register `reg_val`
    // via branchless selection (zero SMEM/local buffer traffic).
    for (uint32_t w = 0u; w < n_words; ++w) {
      const uint64_t word_key = static_cast<uint64_t>(desc.base_key) + w;
      const uint64_t val =
          warp_lookup_sparse_value(arena, desc.bucket_idx, word_key, lane);
      const bool sel = (lane == w);
      reg_val = sel ? val : reg_val;
    }
  }

  const uint64_t hashed = mix64_dev(reg_val ^ gen_tag) & pred_mask;
  return warp_xor_reduce_8(hashed);
}

// v7.2 Upgrade 2 (`ipc_fused_zmm == 1`): Fused 64-word slice accumulator path.
// Accumulates per-lane XOR across all 8-word chunks in the IPC slice strictly
// into a single warp-register accumulator (`lane_xor_acc`) and executes
// `warp_xor_reduce_8` ONCE per IPC message instead of once per 8-word chunk.
// Preserves exact 64-bit SplitMix64 XOR bit-equivalence vs. per-chunk reduce.
__device__ __forceinline__ uint64_t ipc_fused_slice_reg_warp8(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    const IpcDescV76& desc,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t lane,
    uint32_t& ipc_fused_slices) {
  const uint32_t page = desc.page_id & (kMaxPages - 1u);
  const uint32_t total_words =
      (desc.slice_words == 0u)
          ? kIpcSectorWords
          : ((desc.slice_words <= kIpcSliceWords) ? desc.slice_words : kIpcSliceWords);
  const uint64_t gen_tag = static_cast<uint64_t>(desc.gen_tag);

  const uint64_t* dp =
      resolve_dense_ptr(arena, s_dense_ptrs, page, dense_cnt, dense_ptr_fast);

  uint64_t lane_xor_acc = 0ULL;
  if (dp != nullptr) {
    // Coalesced, branchless predicated 64B dense-sector loads across all chunks
    // in the slice, accumulated into per-lane warp register `lane_xor_acc`.
    for (uint32_t chunk_off = 0u; chunk_off < total_words; chunk_off += kIpcSectorWords) {
      const uint32_t rem = total_words - chunk_off;
      const uint32_t chunk_words = (rem < kIpcSectorWords) ? rem : kIpcSectorWords;
      const bool active = (lane < chunk_words);
      const uint64_t pred_mask = active ? ~0ULL : 0ULL;
      const uint32_t word_idx =
          (desc.base_key + chunk_off + (lane & (kIpcSectorWords - 1u))) & kPageMask;
      const uint64_t reg_val = active ? dp[word_idx] : 0ULL;
      lane_xor_acc ^= (mix64_dev(reg_val ^ gen_tag) & pred_mask);
    }
  } else {
    const bool has_parent =
        (arena.parent_key_buckets != nullptr) &&
        (arena.parent_val_buckets != nullptr) &&
        (arena.parent_num_buckets > 0u);
    const uint64_t a_sbm =
        (arena.sector_bm != nullptr) ? arena.sector_bm[page] : ~0ULL;
    const uint64_t p_sbm =
        has_parent
            ? ((arena.parent_sector_bm != nullptr) ? arena.parent_sector_bm[page] : ~0ULL)
            : 0ULL;
    const uint64_t combined_sbm = a_sbm | p_sbm;

    for (uint32_t chunk_off = 0u; chunk_off < total_words; chunk_off += kIpcSectorWords) {
      const uint32_t rem = total_words - chunk_off;
      const uint32_t chunk_words = (rem < kIpcSectorWords) ? rem : kIpcSectorWords;
      const bool active = (lane < chunk_words);
      const uint64_t pred_mask = active ? ~0ULL : 0ULL;
      const uint32_t sector_idx = ((desc.base_key + chunk_off) & kPageMask) >> 3u;

      uint64_t reg_val = 0ULL;
      if (((combined_sbm >> sector_idx) & 1ULL) != 0ULL) {
        for (uint32_t w = 0u; w < chunk_words; ++w) {
          const uint64_t word_key =
              static_cast<uint64_t>(desc.base_key) + chunk_off + w;
          const uint64_t val =
              warp_lookup_sparse_value(arena, desc.bucket_idx, word_key, lane);
          const bool sel = (lane == w);
          reg_val = sel ? val : reg_val;
        }
      }
      lane_xor_acc ^= (mix64_dev(reg_val ^ gen_tag) & pred_mask);
    }
  }

  ++ipc_fused_slices;
  // Execute warp_xor_reduce_8 ONCE per IPC message instead of once per chunk.
  return warp_xor_reduce_8(lane_xor_acc);
}

// Preserved v6.5/v6.6/v6.7 (`ipc_zmm8 == 1`): 8-lane warp-parallel dirty 64-byte IPC
// sector hashing. Gathers all 8 words of the dirty 64-byte IPC sector across
// lanes 0..7 and executes ONE coalesced 8-lane `mix64_dev` + `warp_xor_reduce_8`.
__device__ __forceinline__ uint64_t ipc_dirty_sector_warp8(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    const IpcDescV76& desc,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t lane) {
  const uint32_t page = desc.page_id & (kMaxPages - 1u);
  const uint32_t n_words =
      (desc.slice_words > 0u && desc.slice_words < kIpcSectorWords)
          ? desc.slice_words
          : kIpcSectorWords;
  const uint64_t gen_tag = static_cast<uint64_t>(desc.gen_tag);

  const uint64_t* dp =
      resolve_dense_ptr(arena, s_dense_ptrs, page, dense_cnt, dense_ptr_fast);

  uint64_t lane_val = 0ULL;
  if (dp != nullptr) {
    // Coalesced 64B dense-sector load across lanes 0..7.
    if (lane < n_words) {
      const uint32_t word_idx = (desc.base_key + lane) & kPageMask;
      lane_val = dp[word_idx];
    }
  } else {
    // Gather 8 sparse sector words across lanes 0..7.
    for (uint32_t w = 0u; w < n_words; ++w) {
      const uint64_t word_key = static_cast<uint64_t>(desc.base_key) + w;
      const uint64_t val =
          warp_lookup_sparse_value(arena, desc.bucket_idx, word_key, lane);
      if (lane == w) {
        lane_val = val;
      }
    }
  }

  const uint64_t hashed =
      (lane < n_words) ? mix64_dev(lane_val ^ gen_tag) : 0ULL;
  return warp_xor_reduce_8(hashed);
}

// Inline scalar dirty 64-byte IPC sector hashing (`ipc_zmm8 == 0` baseline).
__device__ __forceinline__ uint64_t ipc_dirty_sector_scalar(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    const IpcDescV76& desc,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t lane) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;
  const uint32_t page = desc.page_id & (kMaxPages - 1u);
  const uint32_t n_words =
      (desc.slice_words > 0u && desc.slice_words < kIpcSectorWords)
          ? desc.slice_words
          : kIpcSectorWords;
  const uint64_t gen_tag = static_cast<uint64_t>(desc.gen_tag);

  uint64_t sector_xor = 0ULL;
  for (uint32_t w = 0u; w < n_words; ++w) {
    const uint64_t word_key = static_cast<uint64_t>(desc.base_key) + w;
    const uint64_t val = warp_lookup_value(
        arena, s_dense_ptrs, page, desc.bucket_idx, word_key,
        dense_cnt, dense_ptr_fast, lane);
    if (lane == 0u) {
      sector_xor ^= mix64_dev(val ^ gen_tag);
    }
  }
  return __shfl_sync(kFullMask, sector_xor, 0);
}

// 2-stage cp.async pipelined IPC m+2 lookahead pass with `ipc_zmm8` in {0, 1, 2}
// and v7.2 Upgrade 2 `ipc_fused_zmm` in {0=per_chunk_reduce, 1=fused_slice_reduce}.
// Prefetches descriptor m+2 (and `sector_bm` for descriptor m+2 when
// `ipc_fused_zmm == 1u`) while retiring descriptor m, hiding global latency.
__device__ __forceinline__ uint64_t ipc_m2_lookahead_pass(
    const ArenaV76& arena,
    uint64_t* const* s_dense_ptrs,
    IpcDescV76 s_ipc_pipe[2][kWarpsPerBlock],
    const IpcDescV76* ipc_descs,
    uint32_t num_ipc_descs,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t ipc_zmm8,
    uint32_t ipc_fused_zmm,
    uint32_t warp_id,
    uint32_t lane,
    uint32_t& ipc_fused_slices) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;
  if (ipc_descs == nullptr || num_ipc_descs == 0u) {
    return 0ULL;
  }

  const bool use_fused_slice =
      (ipc_fused_zmm == static_cast<uint32_t>(IpcFusedZmmMode::kFusedSliceReduce));

  auto prefetch_desc_sector_bm_l1 = [&](const IpcDescV76& d) {
    if (use_fused_slice) {
      const uint32_t pf_page = d.page_id & (kMaxPages - 1u);
      if (lane == 2u && arena.sector_bm != nullptr) {
        prefetch_global_l1(&arena.sector_bm[pf_page]);
      } else if (lane == 3u && arena.parent_sector_bm != nullptr) {
        prefetch_global_l1(&arena.parent_sector_bm[pf_page]);
      }
    }
  };

  // Prime 2-stage pipeline with m=0 and m=1 (m+2 lookahead steady state).
  prefetch_ipc_desc_async(&s_ipc_pipe[0][warp_id], &ipc_descs[0], lane);
  prefetch_desc_sector_bm_l1(ipc_descs[0]);
  cp_async_commit();
  if (num_ipc_descs > 1u) {
    prefetch_ipc_desc_async(&s_ipc_pipe[1][warp_id], &ipc_descs[1], lane);
    prefetch_desc_sector_bm_l1(ipc_descs[1]);
    cp_async_commit();
  }

  uint64_t ipc_xor = 0ULL;
  for (uint32_t m = 0u; m < num_ipc_descs; ++m) {
    const uint32_t cur_stage = m & 1u;
    const bool has_next = (m + 1u < num_ipc_descs);
    if (has_next) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncwarp(kFullMask);

    const IpcDescV76 desc = s_ipc_pipe[cur_stage][warp_id];
    uint64_t sector_xor = 0ULL;
    if (ipc_zmm8 == static_cast<uint32_t>(IpcZmm8Mode::kRegWarp8)) {
      if (use_fused_slice) {
        sector_xor = ipc_fused_slice_reg_warp8(
            arena, s_dense_ptrs, desc, dense_cnt, dense_ptr_fast, lane,
            ipc_fused_slices);
      } else {
        sector_xor = ipc_dirty_sector_reg_warp8(
            arena, s_dense_ptrs, desc, dense_cnt, dense_ptr_fast, lane);
      }
    } else if (ipc_zmm8 == static_cast<uint32_t>(IpcZmm8Mode::kWarp8)) {
      sector_xor = ipc_dirty_sector_warp8(
          arena, s_dense_ptrs, desc, dense_cnt, dense_ptr_fast, lane);
    } else {
      sector_xor = ipc_dirty_sector_scalar(
          arena, s_dense_ptrs, desc, dense_cnt, dense_ptr_fast, lane);
    }
    ipc_xor ^= sector_xor;

    // Issue m+2 lookahead into the just-consumed stage slot (+ sector_bm L1 pf).
    if (m + 2u < num_ipc_descs) {
      prefetch_ipc_desc_async(
          &s_ipc_pipe[cur_stage][warp_id], &ipc_descs[m + 2u], lane);
      prefetch_desc_sector_bm_l1(ipc_descs[m + 2u]);
      cp_async_commit();
    }
  }

  cp_async_wait<0>();
  __syncwarp(kFullMask);
  return ipc_xor;
}

// Static SMEM layout (0 SMEM bank conflicts across all arrays):
//   8,192 B (dense_ptrs)          + 1,024 B (key_pipe) + 1,024 B (parent_key_pipe) +
//   2,048 B (read_keys)           +   256 B (ipc_pipe) +   512 B (ckpt_pipe)       +
//     128 B (page_dirty_bm[16])   +   128 B (parent_page_dirty_bm[16])             +
//     256 B (overflow_bm[32])     +   256 B (parent_overflow_bm[32])               +
//   2,048 B (bucket_cnt[2048])    + 2,048 B (parent_bucket_cnt[2048])
//   = 17,920 B (17.50 KiB / CTA).
struct alignas(128) SharedStateV76 {
  uint64_t*     dense_ptrs[kMaxPages];                                // 8,192 B (1024 direct pointers)
  KeyBucket16   key_pipe[2][kWarpsPerBlock];                          // 1,024 B (2-stage async child key pipe)
  KeyBucket16   parent_key_pipe[2][kWarpsPerBlock];                   // 1,024 B (2-stage async Phase 1 parent key pipe)
  uint64_t      read_keys[kWarpsPerBlock][kBatchOps];                 // 2,048 B (64-op deferred read buffer)
  IpcDescV76    ipc_pipe[2][kWarpsPerBlock];                          //   256 B (2-stage async IPC m+2 pipe)
  CkptRecordV76 ckpt_pipe[2][kWarpsPerBlock][kCkptPrefetchAhead];     //   512 B (2-stage async 4-ahead ckpt gather)
  uint64_t      page_dirty_bm[kPageDirtyBmWords];                     //   128 B (1024-page child dirty bitmap)
  uint64_t      parent_page_dirty_bm[kPageDirtyBmWords];              //   128 B (1024-page parent dirty bitmap)
  uint64_t      overflow_bm[kOvfBmWords];                             //   256 B (2048-bucket child overflow bitmap)
  uint64_t      parent_overflow_bm[kOvfBmWords];                      //   256 B (2048-bucket parent overflow bitmap)
  uint8_t       bucket_cnt[kMaxOvfBuckets];                           // 2,048 B (2048-bucket child occupancy count)
  uint8_t       parent_bucket_cnt[kMaxOvfBuckets];                    // 2,048 B (2048-bucket parent occupancy count)
};

static_assert(sizeof(SharedStateV76) == 17920,
              "SharedStateV76 static SMEM footprint must be 17,920 B (17.50 KiB)");

// Preserved v6.9 `rec_seg0_uniq` + v7.0 Upgrade 1 (`bucket_cnt_fast`):
// Segment-0 recovery record insertion pass.
// - When `rec_seg0_uniq == 1u` and `bucket_cnt_fast == 1u` and
//   `b < kMaxOvfBuckets` and `cnt < kWays`: directly inserts at slot `cnt` and
//   increments `smem.bucket_cnt[b]` with ZERO key-bucket load or ballot.
// - When `rec_seg0_uniq == 1u` (fallback/overflow): skips duplicate-key
//   `hit_mask` ballot and directly probes `empty_mask`.
// - When `rec_seg0_uniq == 0u`: standard duplicate-checked recovery insert
//   evaluating both `hit_mask` and `empty_mask` ballots.
// Tracks inserted count in `rec_seg0_inserted` and returns XOR digest of
// `mix64_dev(rec.key ^ rec.val)` across inserted records.
__device__ __forceinline__ uint64_t rec_seg0_uniq_insert_pass(
    ArenaV76& arena,
    SharedStateV76& smem,
    const CkptRecordV76* seg0_records,
    uint32_t num_records,
    uint32_t rec_seg0_uniq,
    uint32_t bucket_cnt_fast,
    uint32_t exec_pf_gate,
    uint32_t probe_ovf_skip,
    uint32_t lane,
    uint32_t& rec_seg0_inserted) {
  constexpr uint32_t kHalfMask = 0x0000FFFFu;
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  rec_seg0_inserted = 0u;
  if (seg0_records == nullptr || num_records == 0u || arena.num_buckets == 0u) {
    return 0ULL;
  }

  const bool fast_uniq =
      (rec_seg0_uniq == static_cast<uint32_t>(RecSeg0UniqMode::kUniqueSeg0));
  const bool use_bucket_cnt =
      (bucket_cnt_fast == static_cast<uint32_t>(BucketCntFastMode::kSmemBucketCntFast));
  uint64_t seg0_xor = 0ULL;
  uint32_t inserted = 0u;

  for (uint32_t r = 0u; r < num_records; ++r) {
    const CkptRecordV76 rec = seg0_records[r];
    if (rec.key == kEmptyKey) {
      continue;
    }

    const uint32_t b =
        static_cast<uint32_t>(mix64_dev(rec.key)) % arena.num_buckets;
    const uint32_t page =
        static_cast<uint32_t>(rec.key >> 9u) & (kMaxPages - 1u);

    // v7.0 Upgrade 1 (`bucket_cnt_fast` + `rec_seg0_uniq`):
    // Zero-load, zero-ballot direct home-bucket append when slot < kWays.
    if (fast_uniq && use_bucket_cnt && b < kMaxOvfBuckets) {
      const uint8_t cnt = smem.bucket_cnt[b];
      if (cnt < kWays) {
        if (lane == 0u) {
          arena.key_buckets[b].keys[cnt] = rec.key;
          arena.val_buckets[b].vals[cnt] = rec.val;
          smem.bucket_cnt[b] = static_cast<uint8_t>(cnt + 1u);
          if (exec_pf_gate != 0u) {
            smem.page_dirty_bm[page >> 6u] |= (1ULL << (page & 63u));
          }
          seg0_xor ^= mix64_dev(rec.key ^ rec.val);
        }
        __syncwarp(kFullMask);
        ++inserted;
        continue;
      }
    }

    uint32_t target_mask = 0u;
    uint32_t target_bucket = b;
    bool overflowed = false;
    bool is_new_insert = false;

    if (fast_uniq) {
      // Unique-key seg0 fast path: skip duplicate-key hit_mask ballot and
      // directly probe empty_mask.
      uint32_t empty_mask = 0u;
      if (lane < kWays) {
        const uint64_t k = arena.key_buckets[b].keys[lane];
        empty_mask = __ballot_sync(kHalfMask, k == kEmptyKey);
      }
      target_mask = __shfl_sync(kFullMask, empty_mask, 0);
      is_new_insert = (target_mask != 0u);

      if (target_mask == 0u) {
        for (uint32_t step = 1u; step < arena.num_buckets; ++step) {
          const uint32_t bp = (b + step) % arena.num_buckets;
          uint32_t p_empty = 0u;
          if (lane < kWays) {
            const uint64_t pk = arena.key_buckets[bp].keys[lane];
            p_empty = __ballot_sync(kHalfMask, pk == kEmptyKey);
          }
          target_mask = __shfl_sync(kFullMask, p_empty, 0);
          if (target_mask != 0u) {
            target_bucket = bp;
            overflowed = true;
            is_new_insert = true;
            break;
          }
        }
      }
    } else {
      // Standard dup-checked recovery insert: evaluate both hit_mask & empty_mask.
      uint32_t hit_mask   = 0u;
      uint32_t empty_mask = 0u;
      if (lane < kWays) {
        const uint64_t k = arena.key_buckets[b].keys[lane];
        hit_mask   = __ballot_sync(kHalfMask, k == rec.key);
        empty_mask = __ballot_sync(kHalfMask, k == kEmptyKey);
      }
      hit_mask      = __shfl_sync(kFullMask, hit_mask, 0);
      empty_mask    = __shfl_sync(kFullMask, empty_mask, 0);
      target_mask   = (hit_mask != 0u) ? hit_mask : empty_mask;
      is_new_insert = (hit_mask == 0u && empty_mask != 0u);

      if (target_mask == 0u) {
        for (uint32_t step = 1u; step < arena.num_buckets; ++step) {
          const uint32_t bp = (b + step) % arena.num_buckets;
          uint32_t p_hit   = 0u;
          uint32_t p_empty = 0u;
          if (lane < kWays) {
            const uint64_t pk = arena.key_buckets[bp].keys[lane];
            p_hit   = __ballot_sync(kHalfMask, pk == rec.key);
            p_empty = __ballot_sync(kHalfMask, pk == kEmptyKey);
          }
          p_hit       = __shfl_sync(kFullMask, p_hit, 0);
          p_empty     = __shfl_sync(kFullMask, p_empty, 0);
          target_mask = (p_hit != 0u) ? p_hit : p_empty;
          if (target_mask != 0u) {
            target_bucket = bp;
            overflowed = true;
            is_new_insert = (p_hit == 0u);
            break;
          }
        }
      }
    }

    if (target_mask != 0u) {
      const uint32_t slot = static_cast<uint32_t>(__ffs(target_mask) - 1);
      if (lane == 0u) {
        arena.key_buckets[target_bucket].keys[slot] = rec.key;
        arena.val_buckets[target_bucket].vals[slot] = rec.val;
        if (use_bucket_cnt && is_new_insert && target_bucket < kMaxOvfBuckets) {
          if (smem.bucket_cnt[target_bucket] < kWays) {
            smem.bucket_cnt[target_bucket] =
                static_cast<uint8_t>(smem.bucket_cnt[target_bucket] + 1u);
          }
        }
        if (exec_pf_gate != 0u) {
          smem.page_dirty_bm[page >> 6u] |= (1ULL << (page & 63u));
        }
        if (probe_ovf_skip != 0u && overflowed && b < kMaxOvfBuckets) {
          smem.overflow_bm[b >> 6u] |= (1ULL << (b & 63u));
        }
      }
      if (probe_ovf_skip != 0u && overflowed) {
        arena.has_overflow = 1u;
      }
      if (exec_pf_gate != 0u || probe_ovf_skip != 0u || use_bucket_cnt) {
        __syncwarp(kFullMask);
      }
      ++inserted;
      if (lane == 0u) {
        seg0_xor ^= mix64_dev(rec.key ^ rec.val);
      }
    }
  }

  rec_seg0_inserted = inserted;
  return __shfl_sync(kFullMask, seg0_xor, 0);
}

// Shared per-op transaction execution body used identically by both the
// steady-state/drain split loop (`kSplitPf=true`) and single loop (`kSplitPf=false`).
// - When `kBucketCntFast == true` and `b < kMaxOvfBuckets`:
//   * Sparse reads: short-circuits BEFORE `cp.async` when `smem.bucket_cnt[b] == 0u`
//     (`++bucket_cnt_skips`), and short-circuits home-bucket misses when
//     `smem.bucket_cnt[b] < kWays` without checking `overflow_bm` or `empty_mask`.
//     Same for parent COW reads using `smem.parent_bucket_cnt[pb]`.
//   * Sparse writes: when `cnt == 0u`, directly stores at slot 0 without
//     `hit_mask`/`empty_mask` ballots; when `cnt < kWays` and `hit_mask == 0u`,
//     directly appends at slot `cnt` and increments `smem.bucket_cnt[b]` without
//     `empty_mask` ballot.
// - When `dense_write_fast != 0u` (and `!kDenseHoist`): dense writes directly use
//   `smem.dense_ptrs[page]` and `dense_write_branchless_mark` without `emeta`
//   indirection (`++dense_fast_writes`).
// - Preserves `kExecPfGate`, `kProbeOvfSkip`, and `kDenseHoist`.
template <bool kUseBatchMix, bool kExecPfGate, bool kProbeOvfSkip,
          bool kDenseHoist, bool kBucketCntFast>
__device__ __forceinline__ void execute_tx_op_body(
    ArenaV76& arena,
    SharedStateV76& smem,
    const TxOp& op,
    uint32_t page,
    uint32_t b,
    uint32_t pb,
    uint32_t stage,
    bool has_parent,
    bool cur_prefetched,
    bool cur_parent_prefetched,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t dense_write_fast,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits,
    uint32_t& pf_gate_skips,
    uint32_t& ovf_skip_exits,
    uint32_t& bucket_cnt_skips,
    uint32_t& dense_fast_writes) {
  constexpr uint32_t kHalfMask = 0x0000FFFFu;
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  if (op.kind == static_cast<uint8_t>(OpKind::kPromote)) {
    bool promoted = false;
    if (lane == 0u && op.dense_slot < arena.max_dense_slots) {
      uint64_t* new_ptr =
          arena.dense_pool + static_cast<size_t>(op.dense_slot) * kPageEntries;
      if (smem.dense_ptrs[page] == nullptr) {
        promoted = true;
      }
      smem.dense_ptrs[page]  = new_ptr;
      arena.dense_ptrs[page] = new_ptr;
      if (arena.emeta != nullptr) {
        arena.emeta[page] = op.dense_slot;
      }
    }
    if (__shfl_sync(kFullMask, promoted ? 1u : 0u, 0) != 0u) {
      ++dense_cnt;
    }
    __threadfence_block();
    __syncwarp(kFullMask);
    return;
  }

  // Preserved v6.8 `exec_dense_hoist` + v7.0 Upgrade 2 (`dense_write_fast`):
  // When kDenseHoist == true, sparse-only batches (dense_cnt == 0 &&
  // parent_dense_cnt == 0) completely skip dense resolution.
  if constexpr (!kDenseHoist) {
    const bool use_direct_dense_write =
        (dense_write_fast != 0u) && (op.kind == static_cast<uint8_t>(OpKind::kWrite));
    uint64_t* dp = nullptr;
    if (dense_cnt != 0u) {
      dp = use_direct_dense_write
               ? smem.dense_ptrs[page]
               : resolve_dense_ptr(arena, smem.dense_ptrs, page, dense_cnt, dense_ptr_fast);
    }
    if (dp != nullptr) {
      const uint32_t idx = static_cast<uint32_t>(op.key) & kPageMask;
      if (op.kind == static_cast<uint8_t>(OpKind::kRead)) {
        if (lane == 0u) {
          read_val_xor ^= dp[idx];
          if constexpr (kUseBatchMix) {
            smem.read_keys[warp_id][read_count] = op.key;
          } else {
            inline_key_hash_xor ^= mix64_dev(op.key);
          }
        }
        ++read_count;
      } else if (use_direct_dense_write) {
        if (lane == 0u) {
          dense_write_branchless_mark(arena, dp, idx, op.val);
        }
        ++dense_fast_writes;
      } else {
        if (lane == 0u) {
          dp[idx] = op.val;
          if (arena.emeta != nullptr &&
              (arena.dense_dirty_bm != nullptr || arena.dense_epoch_bm != nullptr)) {
            const uint32_t slot = arena.emeta[page];
            if (slot != kEmetaSparseSentinel && slot < arena.max_dense_slots) {
              const size_t bm_idx =
                  static_cast<size_t>(slot) * kDenseSlotBmWords + (idx >> 6u);
              const uint64_t bit_mask = 1ULL << (idx & 63u);
              if (arena.dense_dirty_bm != nullptr) {
                arena.dense_dirty_bm[bm_idx] |= bit_mask;
              }
              if (arena.dense_epoch_bm != nullptr) {
                arena.dense_epoch_bm[bm_idx] |= bit_mask;
              }
            }
          }
        }
      }
      ++dense_hits;
      return;
    }
  } else {
    (void)dense_ptr_fast;
    (void)dense_write_fast;
    (void)dense_hits;
    (void)dense_fast_writes;
  }

  if constexpr (!kBucketCntFast) {
    (void)bucket_cnt_skips;
  }
  if constexpr (!kExecPfGate) {
    (void)pf_gate_skips;
  }
  if constexpr (!kProbeOvfSkip) {
    (void)ovf_skip_exits;
  }

  if (op.kind == static_cast<uint8_t>(OpKind::kRead)) {
    bool child_dirty = true;
    if constexpr (kExecPfGate) {
      child_dirty = page_dirty_bm_test(smem.page_dirty_bm, page);
    }

    uint32_t hit_mask = 0u;
    uint32_t hit_bucket = b;
    if (child_dirty) {
      // v7.0 Upgrade 1 (`bucket_cnt_fast`): short-circuit empty child bucket
      // read miss BEFORE cp.async key fetch.
      uint8_t child_cnt = static_cast<uint8_t>(kWays);
      bool child_empty_skip = false;
      if constexpr (kBucketCntFast) {
        if (b < kMaxOvfBuckets) {
          child_cnt = smem.bucket_cnt[b];
          child_empty_skip = (child_cnt == 0u);
        }
      }

      if (child_empty_skip) {
        ++bucket_cnt_skips;
      } else {
        if (!cur_prefetched) {
          prefetch_key_bucket_async(
              &smem.key_pipe[stage][warp_id], &arena.key_buckets[b], lane);
          cp_async_commit();
          cp_async_wait<0>();
          __syncwarp(kFullMask);
        }

        uint64_t lane_key = kEmptyKey;
        if (lane < kWays) {
          lane_key = smem.key_pipe[stage][warp_id].keys[lane];
          hit_mask = __ballot_sync(kHalfMask, lane_key == op.key);
        }
        hit_mask = __shfl_sync(kFullMask, hit_mask, 0);

        if (hit_mask == 0u) {
          // Home-bucket sparse read miss:
          // v7.0 Upgrade 1 (`bucket_cnt_fast`): if smem.bucket_cnt[b] < kWays,
          // short-circuit immediately without checking overflow_bm or empty_mask.
          bool skip_child_cnt = false;
          if constexpr (kBucketCntFast) {
            if (b < kMaxOvfBuckets && child_cnt < kWays) {
              skip_child_cnt = true;
            }
          }
          if (skip_child_cnt) {
            ++bucket_cnt_skips;
          } else {
            // Preserved v6.8 `probe_ovf_skip`: short-circuit immediately when no
            // child overflow exists or home bucket `b` has no overflow bit set.
            bool skip_child_ovf = false;
            if constexpr (kProbeOvfSkip) {
              skip_child_ovf = (arena.has_overflow == 0u) ||
                               !overflow_bm_test(smem.overflow_bm, b);
            }
            if (skip_child_ovf) {
              ++ovf_skip_exits;
            } else {
              uint32_t empty_mask = 0u;
              if (lane < kWays) {
                empty_mask = __ballot_sync(kHalfMask, lane_key == kEmptyKey);
              }
              empty_mask = __shfl_sync(kFullMask, empty_mask, 0);
              if (empty_mask == 0u) {
                hit_mask = probe_secondary_buckets_warp(
                    arena.key_buckets, arena.num_buckets, b, op.key, lane, hit_bucket);
              }
            }
          }
        }
      }
    } else {
      ++pf_gate_skips;
    }

    if (hit_mask != 0u) {
      const uint32_t slot = static_cast<uint32_t>(__ffs(hit_mask) - 1);
      if (lane == 0u) {
        read_val_xor ^= arena.val_buckets[hit_bucket].vals[slot];
        if constexpr (kUseBatchMix) {
          smem.read_keys[warp_id][read_count] = op.key;
        } else {
          inline_key_hash_xor ^= mix64_dev(op.key);
        }
      }
      ++read_count;
      ++sparse_hits;
    } else if (has_parent) {
      bool parent_dirty = true;
      if constexpr (kExecPfGate) {
        parent_dirty = page_dirty_bm_test(smem.parent_page_dirty_bm, page);
      }

      if (parent_dirty) {
        // Phase 1 COW fallback read from parent arena (uses parent_key_pipe
        // prefetched via 2-stage cp.async when flags.p1_parent_pf != 0u, and
        // hoisted Knuth parent bucket `pb` when exec_knuth_hoist is active).

        // v7.0 Upgrade 1 (`bucket_cnt_fast`): short-circuit empty parent bucket
        // COW read miss BEFORE cp.async parent key fetch.
        uint8_t parent_cnt = static_cast<uint8_t>(kWays);
        bool parent_empty_skip = false;
        if constexpr (kBucketCntFast) {
          if (pb < kMaxOvfBuckets) {
            parent_cnt = smem.parent_bucket_cnt[pb];
            parent_empty_skip = (parent_cnt == 0u);
          }
        }

        if (parent_empty_skip) {
          ++bucket_cnt_skips;
        } else {
          if (!cur_parent_prefetched) {
            prefetch_key_bucket_async(
                &smem.parent_key_pipe[stage][warp_id],
                &arena.parent_key_buckets[pb], lane);
            cp_async_commit();
            cp_async_wait<0>();
            __syncwarp(kFullMask);
          }

          uint32_t parent_hit_bucket = pb;
          uint32_t parent_hit_mask = 0u;
          uint64_t parent_lane_key = kEmptyKey;
          if (lane < kWays) {
            parent_lane_key = smem.parent_key_pipe[stage][warp_id].keys[lane];
            parent_hit_mask = __ballot_sync(kHalfMask, parent_lane_key == op.key);
          }
          parent_hit_mask = __shfl_sync(kFullMask, parent_hit_mask, 0);

          if (parent_hit_mask == 0u) {
            // Home-bucket parent COW sparse read miss: apply bucket_cnt_fast first,
            // then probe_ovf_skip.
            bool skip_parent_cnt = false;
            if constexpr (kBucketCntFast) {
              if (pb < kMaxOvfBuckets && parent_cnt < kWays) {
                skip_parent_cnt = true;
              }
            }
            if (skip_parent_cnt) {
              ++bucket_cnt_skips;
            } else {
              bool skip_parent_ovf = false;
              if constexpr (kProbeOvfSkip) {
                skip_parent_ovf = (arena.parent_has_overflow == 0u) ||
                                  !overflow_bm_test(smem.parent_overflow_bm, pb);
              }
              if (skip_parent_ovf) {
                ++ovf_skip_exits;
              } else {
                uint32_t parent_empty_mask = 0u;
                if (lane < kWays) {
                  parent_empty_mask = __ballot_sync(kHalfMask, parent_lane_key == kEmptyKey);
                }
                parent_empty_mask = __shfl_sync(kFullMask, parent_empty_mask, 0);
                if (parent_empty_mask == 0u) {
                  parent_hit_mask = probe_secondary_buckets_warp(
                      arena.parent_key_buckets, arena.parent_num_buckets,
                      pb, op.key, lane, parent_hit_bucket);
                }
              }
            }
          }

          if (parent_hit_mask != 0u) {
            const uint32_t pslot = static_cast<uint32_t>(__ffs(parent_hit_mask) - 1);
            if (lane == 0u) {
              read_val_xor ^= arena.parent_val_buckets[parent_hit_bucket].vals[pslot];
              if constexpr (kUseBatchMix) {
                smem.read_keys[warp_id][read_count] = op.key;
              } else {
                inline_key_hash_xor ^= mix64_dev(op.key);
              }
            }
            ++read_count;
            ++sparse_hits;
            ++parent_cow_hits;
          }
        }
      } else {
        ++pf_gate_skips;
      }
    }
  } else {
    // Sparse write: v7.0 Upgrade 1 (`bucket_cnt_fast`) fast-paths empty-bucket
    // (cnt == 0u) and non-full-bucket (cnt < kWays) writes before full probe.
    if constexpr (kBucketCntFast) {
      if (b < kMaxOvfBuckets) {
        const uint8_t cnt = smem.bucket_cnt[b];
        if (cnt == 0u) {
          // Empty bucket: directly store at slot 0 without hit_mask/empty_mask ballots.
          if (lane == 0u) {
            arena.key_buckets[b].keys[0] = op.key;
            arena.val_buckets[b].vals[0] = op.val;
            smem.bucket_cnt[b] = 1u;
            if constexpr (kExecPfGate) {
              smem.page_dirty_bm[page >> 6u] |= (1ULL << (page & 63u));
            }
          }
          __syncwarp(kFullMask);
          ++sparse_hits;
          return;
        }
        if (cnt < kWays) {
          // Non-full bucket: evaluate hit_mask only; on miss, directly append at
          // slot `cnt` and increment `smem.bucket_cnt[b]` without empty_mask ballot.
          if (!cur_prefetched) {
            prefetch_key_bucket_async(
                &smem.key_pipe[stage][warp_id], &arena.key_buckets[b], lane);
            cp_async_commit();
            cp_async_wait<0>();
            __syncwarp(kFullMask);
          }

          uint32_t hit_mask = 0u;
          if (lane < kWays) {
            const uint64_t k = smem.key_pipe[stage][warp_id].keys[lane];
            hit_mask = __ballot_sync(kHalfMask, k == op.key);
          }
          hit_mask = __shfl_sync(kFullMask, hit_mask, 0);

          const bool is_append = (hit_mask == 0u);
          const uint32_t slot =
              is_append ? static_cast<uint32_t>(cnt)
                        : static_cast<uint32_t>(__ffs(hit_mask) - 1);
          if (lane == 0u) {
            arena.key_buckets[b].keys[slot] = op.key;
            arena.val_buckets[b].vals[slot] = op.val;
            if (is_append) {
              smem.bucket_cnt[b] = static_cast<uint8_t>(cnt + 1u);
            }
            if constexpr (kExecPfGate) {
              smem.page_dirty_bm[page >> 6u] |= (1ULL << (page & 63u));
            }
          }
          if (is_append || kExecPfGate) {
            __syncwarp(kFullMask);
          }
          ++sparse_hits;
          return;
        }
      }
    }

    // Standard sparse write path (full home bucket, b >= kMaxOvfBuckets, or !kBucketCntFast).
    if (!cur_prefetched) {
      prefetch_key_bucket_async(
          &smem.key_pipe[stage][warp_id], &arena.key_buckets[b], lane);
      cp_async_commit();
      cp_async_wait<0>();
      __syncwarp(kFullMask);
    }

    uint32_t hit_mask   = 0u;
    uint32_t empty_mask = 0u;
    if (lane < kWays) {
      const uint64_t k = smem.key_pipe[stage][warp_id].keys[lane];
      hit_mask   = __ballot_sync(kHalfMask, k == op.key);
      empty_mask = __ballot_sync(kHalfMask, k == kEmptyKey);
    }
    hit_mask   = __shfl_sync(kFullMask, hit_mask, 0);
    empty_mask = __shfl_sync(kFullMask, empty_mask, 0);

    uint32_t target_mask = (hit_mask != 0u) ? hit_mask : empty_mask;
    uint32_t target_bucket = b;
    bool overflowed = false;
    bool is_new_insert = (hit_mask == 0u && empty_mask != 0u);

    if (target_mask == 0u) {
      // Home bucket full: linear-probe secondary buckets for key or empty slot.
      for (uint32_t step = 1u; step < arena.num_buckets; ++step) {
        const uint32_t bp = (b + step) % arena.num_buckets;
        uint32_t p_hit   = 0u;
        uint32_t p_empty = 0u;
        if (lane < kWays) {
          const uint64_t pk = arena.key_buckets[bp].keys[lane];
          p_hit   = __ballot_sync(kHalfMask, pk == op.key);
          p_empty = __ballot_sync(kHalfMask, pk == kEmptyKey);
        }
        p_hit   = __shfl_sync(kFullMask, p_hit, 0);
        p_empty = __shfl_sync(kFullMask, p_empty, 0);
        target_mask = (p_hit != 0u) ? p_hit : p_empty;
        if (target_mask != 0u) {
          target_bucket = bp;
          overflowed = true;
          is_new_insert = (p_hit == 0u);
          break;
        }
      }
    }

    if (target_mask != 0u) {
      const uint32_t slot = static_cast<uint32_t>(__ffs(target_mask) - 1);
      if (lane == 0u) {
        arena.key_buckets[target_bucket].keys[slot] = op.key;
        arena.val_buckets[target_bucket].vals[slot] = op.val;
        if constexpr (kBucketCntFast) {
          if (is_new_insert && target_bucket < kMaxOvfBuckets &&
              smem.bucket_cnt[target_bucket] < kWays) {
            smem.bucket_cnt[target_bucket] =
                static_cast<uint8_t>(smem.bucket_cnt[target_bucket] + 1u);
          }
        }
        if constexpr (kExecPfGate) {
          smem.page_dirty_bm[page >> 6u] |= (1ULL << (page & 63u));
        }
        if constexpr (kProbeOvfSkip) {
          if (overflowed && b < kMaxOvfBuckets) {
            smem.overflow_bm[b >> 6u] |= (1ULL << (b & 63u));
          }
        }
      }
      if constexpr (kProbeOvfSkip) {
        if (overflowed) {
          arena.has_overflow = 1u;
        }
      }
      if constexpr (kExecPfGate || kProbeOvfSkip || kBucketCntFast) {
        __syncwarp(kFullMask);
      }
      ++sparse_hits;
    }
  }
}

// Preserved v6.6..v7.1 + v7.2 Upgrade 1 (`pf_dual_cmov`):
// Hoisted zero-branch transaction batch executor specialized via
// <kUseBatchMix, kUsePrefetch, kUseParentPrefetch, kSplitPf, kExecPfGate,
//  kProbeOvfSkip, kDenseHoist, kBucketCntFast, kPfBranchless> with runtime
// `write_val_pf`, `dense_write_fast`, and `pf_dual_cmov`.
template <bool kUseBatchMix, bool kUsePrefetch, bool kUseParentPrefetch,
          bool kSplitPf, bool kExecPfGate, bool kProbeOvfSkip,
          bool kDenseHoist, bool kBucketCntFast, bool kPfBranchless>
__device__ __forceinline__ void execute_tx_batch(
    ArenaV76& arena,
    SharedStateV76& smem,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t write_val_pf,
    uint32_t dense_write_fast,
    uint32_t pf_dual_cmov,
    uint32_t exec_knuth_hoist,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits,
    uint32_t& pf_gate_skips,
    uint32_t& ovf_skip_exits,
    uint32_t& write_val_pfs,
    uint32_t& bucket_cnt_skips,
    uint32_t& dense_fast_writes,
    uint32_t& branchless_pfs,
    uint32_t& dual_cmov_pfs,
    uint32_t& knuth_hoist_ops) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  if (n_ops == 0u) {
    return;
  }

  const bool has_parent =
      (arena.parent_key_buckets != nullptr) &&
      (arena.parent_val_buckets != nullptr) &&
      (arena.parent_num_buckets > 0u);

  auto needs_sparse_fetch_inbounds = [&](const TxOp& o) -> bool {
    if (o.kind == static_cast<uint8_t>(OpKind::kPromote)) return false;
    if constexpr (kDenseHoist) {
      return true;
    } else {
      if (dense_cnt == 0u) return true;
      const uint32_t pg = o.page_id & (kMaxPages - 1u);
      if (dense_write_fast != 0u && o.kind == static_cast<uint8_t>(OpKind::kWrite)) {
        return smem.dense_ptrs[pg] == nullptr;
      }
      return resolve_dense_ptr(arena, smem.dense_ptrs, pg, dense_cnt, dense_ptr_fast) == nullptr;
    }
  };

  if constexpr (!kPfBranchless) {
    (void)pf_dual_cmov;
    (void)branchless_pfs;
    (void)dual_cmov_pfs;
  }
  const bool use_dual_cmov =
      kPfBranchless && (pf_dual_cmov == static_cast<uint32_t>(PfDualCmovMode::kDualCmov));
  (void)use_dual_cmov;

  // v7.3 Upgrade 1 (`exec_knuth_hoist`): Hoist Knuth bucket hashing once per
  // lookahead op on sparse-only batches (`kDenseHoist == true` guarantees
  // `dense_cnt == 0 && parent_dense_cnt == 0`) and reuse across child & parent
  // prefetch pipes with zero per-op hash-function or dense-mode branching.
  const bool use_knuth_hoist =
      kDenseHoist &&
      (exec_knuth_hoist == static_cast<uint32_t>(ExecKnuthHoistMode::kKnuthHoist));
  if constexpr (!kDenseHoist) {
    (void)exec_knuth_hoist;
    (void)knuth_hoist_ops;
  }

  auto resolve_lookahead_buckets = [&](const TxOp& o,
                                       uint32_t& out_b,
                                       uint32_t& out_pb) {
    if constexpr (kDenseHoist) {
      if (use_knuth_hoist) {
        const uint32_t kh = knuth_bucket_hash_u32(o.key);
        out_b  = knuth_bucket_index(kh, arena.num_buckets);
        out_pb = has_parent ? knuth_bucket_index(kh, arena.parent_num_buckets) : 0u;
        ++knuth_hoist_ops;
        return;
      }
    }
    out_b  = o.bucket_idx % arena.num_buckets;
    out_pb = has_parent ? (o.bucket_idx % arena.parent_num_buckets) : 0u;
  };

  auto child_prefetch_allowed = [&](const TxOp& o, uint32_t bk) -> bool {
    if (o.kind != static_cast<uint8_t>(OpKind::kRead)) {
      return true;
    }
    if constexpr (kExecPfGate) {
      const uint32_t pg = o.page_id & (kMaxPages - 1u);
      if (!page_dirty_bm_test(smem.page_dirty_bm, pg)) {
        return false;
      }
    }
    if constexpr (kBucketCntFast) {
      if (bk < kMaxOvfBuckets && smem.bucket_cnt[bk] == 0u) {
        return false;
      }
    } else {
      (void)bk;
    }
    return true;
  };

  // v7.1 Upgrade 1 (`pf_branchless`): Branchless child prefetch gate avoiding
  // warp divergence on `o.kind` for mixed read/write streams.
  auto child_prefetch_allowed_branchless = [&](const TxOp& o, uint32_t bn, bool is_write) -> bool {
    bool gate_ok = true;
    if constexpr (kExecPfGate) {
      const uint32_t pg = o.page_id & (kMaxPages - 1u);
      gate_ok = is_write || page_dirty_bm_test(smem.page_dirty_bm, pg);
    }
    bool cnt_ok = true;
    if constexpr (kBucketCntFast) {
      const uint32_t safe_bn = (bn < kMaxOvfBuckets) ? bn : 0u;
      const bool non_empty = (bn >= kMaxOvfBuckets) || (smem.bucket_cnt[safe_bn] != 0u);
      cnt_ok = is_write || non_empty;
    } else {
      (void)bn;
    }
    return gate_ok && cnt_ok;
  };

  auto parent_prefetch_allowed = [&](const TxOp& o, uint32_t pbk) -> bool {
    if constexpr (kExecPfGate) {
      const uint32_t pg = o.page_id & (kMaxPages - 1u);
      if (!page_dirty_bm_test(smem.parent_page_dirty_bm, pg)) {
        return false;
      }
    } else {
      (void)o;
    }
    if constexpr (kBucketCntFast) {
      if (pbk < kMaxOvfBuckets && smem.parent_bucket_cnt[pbk] == 0u) {
        return false;
      }
    } else {
      (void)pbk;
    }
    return true;
  };

  uint32_t cur_b  = 0u;
  uint32_t cur_pb = 0u;
  resolve_lookahead_buckets(batch_ops[0], cur_b, cur_pb);

  bool cur_prefetched = false;
  bool cur_parent_prefetched = false;
  if constexpr (kUsePrefetch || kUseParentPrefetch) {
    const TxOp& op0 = batch_ops[0];
    const bool sparse0 = needs_sparse_fetch_inbounds(op0);
    if constexpr (kPfBranchless) {
      if (use_dual_cmov) {
        // v7.2 Upgrade 1 (`pf_dual_cmov`) + v7.3 (`exec_knuth_hoist`):
        // Unified Phase 1 lookahead prime reusing hoisted `(cur_b, cur_pb)`.
        const bool op0_is_write = (op0.kind == static_cast<uint8_t>(OpKind::kWrite));
        if constexpr (kUsePrefetch) {
          if (sparse0 && child_prefetch_allowed_branchless(op0, cur_b, op0_is_write)) {
            prefetch_key_bucket_async(&smem.key_pipe[0][warp_id], &arena.key_buckets[cur_b], lane);
            cur_prefetched = true;
            ++branchless_pfs;
          }
        }
        const bool do_val_pf0 = sparse0 && op0_is_write;
        prefetch_val_bucket_dual128_l1_predicated(
            &arena.val_buckets[cur_b], do_val_pf0, lane);
        write_val_pfs += do_val_pf0 ? 1u : 0u;
        if constexpr (kUseParentPrefetch) {
          if (has_parent) {
            const bool op0_is_read = (op0.kind == static_cast<uint8_t>(OpKind::kRead));
            const bool do_parent_pf0 =
                sparse0 && op0_is_read && parent_prefetch_allowed(op0, cur_pb);
            prefetch_key_bucket_async_predicated(
                &smem.parent_key_pipe[0][warp_id],
                &arena.parent_key_buckets[cur_pb], do_parent_pf0, lane);
            cur_parent_prefetched = do_parent_pf0;
          }
        }
        dual_cmov_pfs += (do_val_pf0 || cur_parent_prefetched) ? 1u : 0u;
      } else {
        if constexpr (kUsePrefetch) {
          const bool op0_is_write = (op0.kind == static_cast<uint8_t>(OpKind::kWrite));
          if (sparse0 && child_prefetch_allowed_branchless(op0, cur_b, op0_is_write)) {
            prefetch_key_bucket_async(&smem.key_pipe[0][warp_id], &arena.key_buckets[cur_b], lane);
            cur_prefetched = true;
            ++branchless_pfs;
            if (write_val_pf != 0u) {
              prefetch_val_bucket_l1_predicated(
                  &arena.val_buckets[cur_b], write_val_pf, op0_is_write, lane);
              write_val_pfs += op0_is_write ? 1u : 0u;
            }
          }
        } else if (write_val_pf != 0u && sparse0) {
          const bool op0_is_write = (op0.kind == static_cast<uint8_t>(OpKind::kWrite));
          prefetch_val_bucket_l1_predicated(
              &arena.val_buckets[cur_b], write_val_pf, op0_is_write, lane);
          write_val_pfs += op0_is_write ? 1u : 0u;
          branchless_pfs += op0_is_write ? 1u : 0u;
        }
        if constexpr (kUseParentPrefetch) {
          if (sparse0 && has_parent &&
              op0.kind == static_cast<uint8_t>(OpKind::kRead) &&
              parent_prefetch_allowed(op0, cur_pb)) {
            prefetch_key_bucket_async(
                &smem.parent_key_pipe[0][warp_id], &arena.parent_key_buckets[cur_pb], lane);
            cur_parent_prefetched = true;
          }
        }
      }
    } else {
      if constexpr (kUsePrefetch) {
        if (sparse0 && child_prefetch_allowed(op0, cur_b)) {
          prefetch_key_bucket_async(&smem.key_pipe[0][warp_id], &arena.key_buckets[cur_b], lane);
          cur_prefetched = true;
          if (write_val_pf != 0u && op0.kind == static_cast<uint8_t>(OpKind::kWrite)) {
            prefetch_val_bucket_l1(&arena.val_buckets[cur_b], write_val_pf, lane);
            ++write_val_pfs;
          }
        }
      } else if (write_val_pf != 0u && sparse0 &&
                 op0.kind == static_cast<uint8_t>(OpKind::kWrite)) {
        prefetch_val_bucket_l1(&arena.val_buckets[cur_b], write_val_pf, lane);
        ++write_val_pfs;
      }
      if constexpr (kUseParentPrefetch) {
        if (sparse0 && has_parent &&
            op0.kind == static_cast<uint8_t>(OpKind::kRead) &&
            parent_prefetch_allowed(op0, cur_pb)) {
          prefetch_key_bucket_async(
              &smem.parent_key_pipe[0][warp_id], &arena.parent_key_buckets[cur_pb], lane);
          cur_parent_prefetched = true;
        }
      }
    }
    if (cur_prefetched || cur_parent_prefetched) {
      cp_async_commit();
    }
  } else if (write_val_pf != 0u) {
    const TxOp& op0 = batch_ops[0];
    if (op0.kind == static_cast<uint8_t>(OpKind::kWrite) &&
        needs_sparse_fetch_inbounds(op0)) {
      prefetch_val_bucket_l1(&arena.val_buckets[cur_b], write_val_pf, lane);
      ++write_val_pfs;
    }
  }

  uint32_t stage = 0u;

  if constexpr (kSplitPf) {
    // Steady-state prefetch loop: i in [0, n_ops - 1).
    // `i + 1u < n_ops` is statically invariant — zero per-op bounds checks.
    const uint32_t steady_end = n_ops - 1u;
    for (uint32_t i = 0u; i < steady_end; ++i) {
      const TxOp op       = batch_ops[i];
      const uint32_t page = op.page_id & (kMaxPages - 1u);
      const uint32_t b    = cur_b;
      const uint32_t pb   = cur_pb;

      const TxOp& next_op = batch_ops[i + 1u];
      uint32_t next_b  = 0u;
      uint32_t next_pb = 0u;
      resolve_lookahead_buckets(next_op, next_b, next_pb);

      bool next_prefetched = false;
      bool next_parent_prefetched = false;
      if constexpr (kUsePrefetch || kUseParentPrefetch) {
        if (needs_sparse_fetch_inbounds(next_op)) {
          const bool same_bucket =
              use_knuth_hoist ? (next_b == b) : (next_op.bucket_idx == op.bucket_idx);
          const bool raw_hazard =
              (op.kind == static_cast<uint8_t>(OpKind::kWrite) && same_bucket) ||
              (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
               (next_op.page_id & (kMaxPages - 1u)) == page);
          if constexpr (kPfBranchless) {
            if (use_dual_cmov) {
              // v7.2 (`pf_dual_cmov`) + v7.3 (`exec_knuth_hoist`): Unified
              // Phase 1 lookahead reusing hoisted `(next_b, next_pb)` across
              // child and parent prefetch pipes.
              const bool next_is_write =
                  (next_op.kind == static_cast<uint8_t>(OpKind::kWrite));
              if constexpr (kUsePrefetch) {
                if (!raw_hazard &&
                    child_prefetch_allowed_branchless(next_op, next_b, next_is_write)) {
                  prefetch_key_bucket_async(
                      &smem.key_pipe[stage ^ 1u][warp_id], &arena.key_buckets[next_b], lane);
                  next_prefetched = true;
                  ++branchless_pfs;
                }
              }
              const bool do_val_pf = !raw_hazard && next_is_write;
              prefetch_val_bucket_dual128_l1_predicated(
                  &arena.val_buckets[next_b], do_val_pf, lane);
              write_val_pfs += do_val_pf ? 1u : 0u;
              if constexpr (kUseParentPrefetch) {
                if (has_parent) {
                  const bool promote_same_page =
                      (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
                       (next_op.page_id & (kMaxPages - 1u)) == page);
                  const bool next_is_read =
                      (next_op.kind == static_cast<uint8_t>(OpKind::kRead));
                  const bool do_parent_pf =
                      !promote_same_page && next_is_read &&
                      parent_prefetch_allowed(next_op, next_pb);
                  prefetch_key_bucket_async_predicated(
                      &smem.parent_key_pipe[stage ^ 1u][warp_id],
                      &arena.parent_key_buckets[next_pb], do_parent_pf, lane);
                  next_parent_prefetched = do_parent_pf;
                }
              }
              dual_cmov_pfs += (do_val_pf || next_parent_prefetched) ? 1u : 0u;
            } else {
              if constexpr (kUsePrefetch) {
                const bool next_is_write =
                    (next_op.kind == static_cast<uint8_t>(OpKind::kWrite));
                if (!raw_hazard &&
                    child_prefetch_allowed_branchless(next_op, next_b, next_is_write)) {
                  prefetch_key_bucket_async(
                      &smem.key_pipe[stage ^ 1u][warp_id], &arena.key_buckets[next_b], lane);
                  next_prefetched = true;
                  ++branchless_pfs;
                  if (write_val_pf != 0u) {
                    prefetch_val_bucket_l1_predicated(
                        &arena.val_buckets[next_b], write_val_pf, next_is_write, lane);
                    write_val_pfs += next_is_write ? 1u : 0u;
                  }
                }
              } else if (write_val_pf != 0u && !raw_hazard) {
                const bool next_is_write =
                    (next_op.kind == static_cast<uint8_t>(OpKind::kWrite));
                prefetch_val_bucket_l1_predicated(
                    &arena.val_buckets[next_b], write_val_pf, next_is_write, lane);
                write_val_pfs += next_is_write ? 1u : 0u;
                branchless_pfs += next_is_write ? 1u : 0u;
              }
              if constexpr (kUseParentPrefetch) {
                const bool promote_same_page =
                    (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
                     (next_op.page_id & (kMaxPages - 1u)) == page);
                if (has_parent && !promote_same_page &&
                    next_op.kind == static_cast<uint8_t>(OpKind::kRead) &&
                    parent_prefetch_allowed(next_op, next_pb)) {
                  prefetch_key_bucket_async(
                      &smem.parent_key_pipe[stage ^ 1u][warp_id],
                      &arena.parent_key_buckets[next_pb], lane);
                  next_parent_prefetched = true;
                }
              }
            }
          } else {
            if constexpr (kUsePrefetch) {
              if (!raw_hazard && child_prefetch_allowed(next_op, next_b)) {
                prefetch_key_bucket_async(
                    &smem.key_pipe[stage ^ 1u][warp_id], &arena.key_buckets[next_b], lane);
                next_prefetched = true;
                if (write_val_pf != 0u &&
                    next_op.kind == static_cast<uint8_t>(OpKind::kWrite)) {
                  prefetch_val_bucket_l1(&arena.val_buckets[next_b], write_val_pf, lane);
                  ++write_val_pfs;
                }
              }
            } else if (write_val_pf != 0u && !raw_hazard &&
                       next_op.kind == static_cast<uint8_t>(OpKind::kWrite)) {
              prefetch_val_bucket_l1(&arena.val_buckets[next_b], write_val_pf, lane);
              ++write_val_pfs;
            }
            if constexpr (kUseParentPrefetch) {
              const bool promote_same_page =
                  (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
                   (next_op.page_id & (kMaxPages - 1u)) == page);
              if (has_parent && !promote_same_page &&
                  next_op.kind == static_cast<uint8_t>(OpKind::kRead) &&
                  parent_prefetch_allowed(next_op, next_pb)) {
                prefetch_key_bucket_async(
                    &smem.parent_key_pipe[stage ^ 1u][warp_id],
                    &arena.parent_key_buckets[next_pb], lane);
                next_parent_prefetched = true;
              }
            }
          }
          if (next_prefetched || next_parent_prefetched) {
            cp_async_commit();
          }
        }

        const bool cur_any  = cur_prefetched || cur_parent_prefetched;
        const bool next_any = next_prefetched || next_parent_prefetched;
        if (cur_any) {
          if (next_any) {
            cp_async_wait<1>();
          } else {
            cp_async_wait<0>();
          }
          __syncwarp(kFullMask);
        }
      } else if (write_val_pf != 0u) {
        if (next_op.kind == static_cast<uint8_t>(OpKind::kWrite) &&
            needs_sparse_fetch_inbounds(next_op)) {
          const bool same_bucket =
              use_knuth_hoist ? (next_b == b) : (next_op.bucket_idx == op.bucket_idx);
          const bool raw_hazard =
              (op.kind == static_cast<uint8_t>(OpKind::kWrite) && same_bucket) ||
              (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
               (next_op.page_id & (kMaxPages - 1u)) == page);
          if (!raw_hazard) {
            prefetch_val_bucket_l1(&arena.val_buckets[next_b], write_val_pf, lane);
            ++write_val_pfs;
          }
        }
      }

      execute_tx_op_body<kUseBatchMix, kExecPfGate, kProbeOvfSkip,
                         kDenseHoist, kBucketCntFast>(
          arena, smem, op, page, b, pb, stage, has_parent,
          cur_prefetched, cur_parent_prefetched,
          dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
          read_val_xor, inline_key_hash_xor,
          read_count, dense_hits, sparse_hits, parent_cow_hits,
          pf_gate_skips, ovf_skip_exits, bucket_cnt_skips, dense_fast_writes);

      cur_b                 = next_b;
      cur_pb                = next_pb;
      cur_prefetched        = next_prefetched;
      cur_parent_prefetched = next_parent_prefetched;
      stage ^= 1u;
    }

    // Dedicated tail drain iteration: i = n_ops - 1 (no next-op prefetch).
    {
      const TxOp op       = batch_ops[steady_end];
      const uint32_t page = op.page_id & (kMaxPages - 1u);
      const uint32_t b    = cur_b;
      const uint32_t pb   = cur_pb;

      if constexpr (kUsePrefetch || kUseParentPrefetch) {
        if (cur_prefetched || cur_parent_prefetched) {
          cp_async_wait<0>();
          __syncwarp(kFullMask);
        }
      }

      execute_tx_op_body<kUseBatchMix, kExecPfGate, kProbeOvfSkip,
                         kDenseHoist, kBucketCntFast>(
          arena, smem, op, page, b, pb, stage, has_parent,
          cur_prefetched, cur_parent_prefetched,
          dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
          read_val_xor, inline_key_hash_xor,
          read_count, dense_hits, sparse_hits, parent_cow_hits,
          pf_gate_skips, ovf_skip_exits, bucket_cnt_skips, dense_fast_writes);
    }
  } else {
    // Baseline single loop with per-op `i + 1u < n_ops` bounds check (`exec_split_pf == 0`).
    for (uint32_t i = 0u; i < n_ops; ++i) {
      const TxOp op       = batch_ops[i];
      const uint32_t page = op.page_id & (kMaxPages - 1u);
      const uint32_t b    = cur_b;
      const uint32_t pb   = cur_pb;

      uint32_t next_b  = 0u;
      uint32_t next_pb = 0u;
      const bool has_next = (i + 1u < n_ops);
      if (has_next) {
        resolve_lookahead_buckets(batch_ops[i + 1u], next_b, next_pb);
      }

      bool next_prefetched = false;
      bool next_parent_prefetched = false;
      if constexpr (kUsePrefetch || kUseParentPrefetch) {
        if (has_next && needs_sparse_fetch_inbounds(batch_ops[i + 1u])) {
          const TxOp& next_op = batch_ops[i + 1u];
          const bool same_bucket =
              use_knuth_hoist ? (next_b == b) : (next_op.bucket_idx == op.bucket_idx);
          const bool raw_hazard =
              (op.kind == static_cast<uint8_t>(OpKind::kWrite) && same_bucket) ||
              (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
               (next_op.page_id & (kMaxPages - 1u)) == page);
          if constexpr (kPfBranchless) {
            if (use_dual_cmov) {
              const bool next_is_write =
                  (next_op.kind == static_cast<uint8_t>(OpKind::kWrite));
              if constexpr (kUsePrefetch) {
                if (!raw_hazard &&
                    child_prefetch_allowed_branchless(next_op, next_b, next_is_write)) {
                  prefetch_key_bucket_async(
                      &smem.key_pipe[stage ^ 1u][warp_id], &arena.key_buckets[next_b], lane);
                  next_prefetched = true;
                  ++branchless_pfs;
                }
              }
              const bool do_val_pf = !raw_hazard && next_is_write;
              prefetch_val_bucket_dual128_l1_predicated(
                  &arena.val_buckets[next_b], do_val_pf, lane);
              write_val_pfs += do_val_pf ? 1u : 0u;
              if constexpr (kUseParentPrefetch) {
                if (has_parent) {
                  const bool promote_same_page =
                      (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
                       (next_op.page_id & (kMaxPages - 1u)) == page);
                  const bool next_is_read =
                      (next_op.kind == static_cast<uint8_t>(OpKind::kRead));
                  const bool do_parent_pf =
                      !promote_same_page && next_is_read &&
                      parent_prefetch_allowed(next_op, next_pb);
                  prefetch_key_bucket_async_predicated(
                      &smem.parent_key_pipe[stage ^ 1u][warp_id],
                      &arena.parent_key_buckets[next_pb], do_parent_pf, lane);
                  next_parent_prefetched = do_parent_pf;
                }
              }
              dual_cmov_pfs += (do_val_pf || next_parent_prefetched) ? 1u : 0u;
            } else {
              if constexpr (kUsePrefetch) {
                const bool next_is_write =
                    (next_op.kind == static_cast<uint8_t>(OpKind::kWrite));
                if (!raw_hazard &&
                    child_prefetch_allowed_branchless(next_op, next_b, next_is_write)) {
                  prefetch_key_bucket_async(
                      &smem.key_pipe[stage ^ 1u][warp_id], &arena.key_buckets[next_b], lane);
                  next_prefetched = true;
                  ++branchless_pfs;
                  if (write_val_pf != 0u) {
                    prefetch_val_bucket_l1_predicated(
                        &arena.val_buckets[next_b], write_val_pf, next_is_write, lane);
                    write_val_pfs += next_is_write ? 1u : 0u;
                  }
                }
              } else if (write_val_pf != 0u && !raw_hazard) {
                const bool next_is_write =
                    (next_op.kind == static_cast<uint8_t>(OpKind::kWrite));
                prefetch_val_bucket_l1_predicated(
                    &arena.val_buckets[next_b], write_val_pf, next_is_write, lane);
                write_val_pfs += next_is_write ? 1u : 0u;
                branchless_pfs += next_is_write ? 1u : 0u;
              }
              if constexpr (kUseParentPrefetch) {
                const bool promote_same_page =
                    (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
                     (next_op.page_id & (kMaxPages - 1u)) == page);
                if (has_parent && !promote_same_page &&
                    next_op.kind == static_cast<uint8_t>(OpKind::kRead) &&
                    parent_prefetch_allowed(next_op, next_pb)) {
                  prefetch_key_bucket_async(
                      &smem.parent_key_pipe[stage ^ 1u][warp_id],
                      &arena.parent_key_buckets[next_pb], lane);
                  next_parent_prefetched = true;
                }
              }
            }
          } else {
            if constexpr (kUsePrefetch) {
              if (!raw_hazard && child_prefetch_allowed(next_op, next_b)) {
                prefetch_key_bucket_async(
                    &smem.key_pipe[stage ^ 1u][warp_id], &arena.key_buckets[next_b], lane);
                next_prefetched = true;
                if (write_val_pf != 0u &&
                    next_op.kind == static_cast<uint8_t>(OpKind::kWrite)) {
                  prefetch_val_bucket_l1(&arena.val_buckets[next_b], write_val_pf, lane);
                  ++write_val_pfs;
                }
              }
            } else if (write_val_pf != 0u && !raw_hazard &&
                       next_op.kind == static_cast<uint8_t>(OpKind::kWrite)) {
              prefetch_val_bucket_l1(&arena.val_buckets[next_b], write_val_pf, lane);
              ++write_val_pfs;
            }
            if constexpr (kUseParentPrefetch) {
              const bool promote_same_page =
                  (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
                   (next_op.page_id & (kMaxPages - 1u)) == page);
              if (has_parent && !promote_same_page &&
                  next_op.kind == static_cast<uint8_t>(OpKind::kRead) &&
                  parent_prefetch_allowed(next_op, next_pb)) {
                prefetch_key_bucket_async(
                    &smem.parent_key_pipe[stage ^ 1u][warp_id],
                    &arena.parent_key_buckets[next_pb], lane);
                next_parent_prefetched = true;
              }
            }
          }
          if (next_prefetched || next_parent_prefetched) {
            cp_async_commit();
          }
        }

        const bool cur_any  = cur_prefetched || cur_parent_prefetched;
        const bool next_any = next_prefetched || next_parent_prefetched;
        if (cur_any) {
          if (next_any) {
            cp_async_wait<1>();
          } else {
            cp_async_wait<0>();
          }
          __syncwarp(kFullMask);
        }
      } else if (write_val_pf != 0u && has_next) {
        const TxOp& next_op = batch_ops[i + 1u];
        if (next_op.kind == static_cast<uint8_t>(OpKind::kWrite) &&
            needs_sparse_fetch_inbounds(next_op)) {
          const bool same_bucket =
              use_knuth_hoist ? (next_b == b) : (next_op.bucket_idx == op.bucket_idx);
          const bool raw_hazard =
              (op.kind == static_cast<uint8_t>(OpKind::kWrite) && same_bucket) ||
              (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
               (next_op.page_id & (kMaxPages - 1u)) == page);
          if (!raw_hazard) {
            prefetch_val_bucket_l1(&arena.val_buckets[next_b], write_val_pf, lane);
            ++write_val_pfs;
          }
        }
      }

      execute_tx_op_body<kUseBatchMix, kExecPfGate, kProbeOvfSkip,
                         kDenseHoist, kBucketCntFast>(
          arena, smem, op, page, b, pb, stage, has_parent,
          cur_prefetched, cur_parent_prefetched,
          dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
          read_val_xor, inline_key_hash_xor,
          read_count, dense_hits, sparse_hits, parent_cow_hits,
          pf_gate_skips, ovf_skip_exits, bucket_cnt_skips, dense_fast_writes);

      cur_b                 = next_b;
      cur_pb                = next_pb;
      cur_prefetched        = next_prefetched;
      cur_parent_prefetched = next_parent_prefetched;
      stage ^= 1u;
    }
  }

  if constexpr (kUsePrefetch || kUseParentPrefetch) {
    cp_async_wait<0>();
    __syncwarp(kFullMask);
  }
}

// v7.6 Upgrade 1 (`exec_dense_fast`): Out-of-line sparse fallback helper for
// `execute_tx_batch_dense_fast` invoked only when `smem.dense_ptrs[page] == nullptr`.
// Keeps the hot dense-first TX loop compact in I-cache while honoring
// `exec_pf_gate`, `probe_ovf_skip`, and `bucket_cnt_fast` with deferred read keys.
__device__ __noinline__ void execute_dense_fast_sparse_fallback(
    ArenaV76& arena,
    SharedStateV76& smem,
    const TxOp& op,
    uint32_t page,
    bool has_parent,
    bool use_pf_gate,
    bool use_probe_ovf_skip,
    bool use_bucket_cnt_fast,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t dense_write_fast,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits,
    uint32_t& pf_gate_skips,
    uint32_t& ovf_skip_exits,
    uint32_t& bucket_cnt_skips,
    uint32_t& dense_fast_writes) {
  const uint32_t b  = op.bucket_idx % arena.num_buckets;
  const uint32_t pb = has_parent ? (op.bucket_idx % arena.parent_num_buckets) : 0u;
  if (use_bucket_cnt_fast) {
    if (use_pf_gate) {
      if (use_probe_ovf_skip) {
        execute_tx_op_body<true, true, true, true, true>(
            arena, smem, op, page, b, pb, 0u, has_parent, false, false,
            dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
            read_val_xor, inline_key_hash_xor, read_count, dense_hits,
            sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
            bucket_cnt_skips, dense_fast_writes);
      } else {
        execute_tx_op_body<true, true, false, true, true>(
            arena, smem, op, page, b, pb, 0u, has_parent, false, false,
            dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
            read_val_xor, inline_key_hash_xor, read_count, dense_hits,
            sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
            bucket_cnt_skips, dense_fast_writes);
      }
    } else if (use_probe_ovf_skip) {
      execute_tx_op_body<true, false, true, true, true>(
          arena, smem, op, page, b, pb, 0u, has_parent, false, false,
          dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
          read_val_xor, inline_key_hash_xor, read_count, dense_hits,
          sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
          bucket_cnt_skips, dense_fast_writes);
    } else {
      execute_tx_op_body<true, false, false, true, true>(
          arena, smem, op, page, b, pb, 0u, has_parent, false, false,
          dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
          read_val_xor, inline_key_hash_xor, read_count, dense_hits,
          sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
          bucket_cnt_skips, dense_fast_writes);
    }
  } else if (use_pf_gate) {
    if (use_probe_ovf_skip) {
      execute_tx_op_body<true, true, true, true, false>(
          arena, smem, op, page, b, pb, 0u, has_parent, false, false,
          dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
          read_val_xor, inline_key_hash_xor, read_count, dense_hits,
          sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
          bucket_cnt_skips, dense_fast_writes);
    } else {
      execute_tx_op_body<true, true, false, true, false>(
          arena, smem, op, page, b, pb, 0u, has_parent, false, false,
          dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
          read_val_xor, inline_key_hash_xor, read_count, dense_hits,
          sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
          bucket_cnt_skips, dense_fast_writes);
    }
  } else if (use_probe_ovf_skip) {
    execute_tx_op_body<true, false, true, true, false>(
        arena, smem, op, page, b, pb, 0u, has_parent, false, false,
        dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
        read_val_xor, inline_key_hash_xor, read_count, dense_hits,
        sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
        bucket_cnt_skips, dense_fast_writes);
  } else {
    execute_tx_op_body<true, false, false, true, false>(
        arena, smem, op, page, b, pb, 0u, has_parent, false, false,
        dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
        read_val_xor, inline_key_hash_xor, read_count, dense_hits,
        sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
        bucket_cnt_skips, dense_fast_writes);
  }
}

// v7.6 Upgrade 1 (`exec_dense_fast == 1`): Compact dense-first TX batch loop
// executed when `dense_cnt > 0u`. Checks `smem.dense_ptrs[page]` directly
// before sparse machinery:
//   - Writes: branchless direct dense write + dirty/epoch bitmap mark
//     (`dense_write_branchless_mark`).
//   - Reads: direct coalesced dense read + deferred read-key capture into
//     `smem.read_keys[warp_id]` for 32-lane predicated
//     `commit_deferred_read_keys_predicated`.
//   - Fallback: invokes `execute_dense_fast_sparse_fallback` only on
//     `dp == nullptr`.
// Tracks `dense_fast_ops` in `BatchResultV76`.
__device__ __forceinline__ void execute_tx_batch_dense_fast(
    ArenaV76& arena,
    SharedStateV76& smem,
    const TxOp* batch_ops,
    uint32_t n_ops,
    bool use_pf_gate,
    bool use_probe_ovf_skip,
    bool use_bucket_cnt_fast,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t dense_write_fast,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits,
    uint32_t& pf_gate_skips,
    uint32_t& ovf_skip_exits,
    uint32_t& bucket_cnt_skips,
    uint32_t& dense_fast_writes,
    uint32_t& dense_fast_ops) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;
  if (n_ops == 0u) {
    return;
  }

  const bool has_parent =
      (arena.parent_key_buckets != nullptr) &&
      (arena.parent_val_buckets != nullptr) &&
      (arena.parent_num_buckets > 0u);

  for (uint32_t i = 0u; i < n_ops; ++i) {
    const TxOp op = batch_ops[i];
    const uint32_t page = op.page_id & (kMaxPages - 1u);

    if (op.kind == static_cast<uint8_t>(OpKind::kPromote)) {
      bool promoted = false;
      if (lane == 0u && op.dense_slot < arena.max_dense_slots) {
        uint64_t* new_ptr =
            arena.dense_pool + static_cast<size_t>(op.dense_slot) * kPageEntries;
        if (smem.dense_ptrs[page] == nullptr) {
          promoted = true;
        }
        smem.dense_ptrs[page]  = new_ptr;
        arena.dense_ptrs[page] = new_ptr;
        if (arena.emeta != nullptr) {
          arena.emeta[page] = op.dense_slot;
        }
      }
      if (__shfl_sync(kFullMask, promoted ? 1u : 0u, 0) != 0u) {
        ++dense_cnt;
      }
      __threadfence_block();
      __syncwarp(kFullMask);
      continue;
    }

    uint64_t* dp = smem.dense_ptrs[page];
    if (dp != nullptr) {
      const uint32_t idx = static_cast<uint32_t>(op.key) & kPageMask;
      if (op.kind == static_cast<uint8_t>(OpKind::kRead)) {
        if (lane == 0u) {
          read_val_xor ^= dp[idx];
          smem.read_keys[warp_id][read_count] = op.key;
        }
        ++read_count;
      } else {
        if (lane == 0u) {
          dense_write_branchless_mark(arena, dp, idx, op.val);
        }
        ++dense_fast_writes;
      }
      ++dense_hits;
      ++dense_fast_ops;
    } else {
      execute_dense_fast_sparse_fallback(
          arena, smem, op, page, has_parent,
          use_pf_gate, use_probe_ovf_skip, use_bucket_cnt_fast,
          dense_cnt, dense_ptr_fast, dense_write_fast, warp_id, lane,
          read_val_xor, inline_key_hash_xor, read_count, dense_hits,
          sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
          bucket_cnt_skips, dense_fast_writes);
    }
  }
}

// Compile-time dispatcher helpers for hoisted zero-branch execute_tx_batch
// across <kUseBatchMix, kUsePrefetch, kUseParentPrefetch, kSplitPf, kExecPfGate,
//         kProbeOvfSkip, kDenseHoist, kBucketCntFast, kPfBranchless> with
// runtime `write_val_pf`, `dense_write_fast`, and `pf_dual_cmov`.
template <bool kUseBatchMix, bool kUsePrefetch, bool kUseParentPrefetch,
          bool kSplitPf, bool kExecPfGate, bool kProbeOvfSkip,
          bool kDenseHoist, bool kBucketCntFast>
__device__ __forceinline__ void dispatch_tx_batch_pf_branchless(
    bool use_pf_branchless,
    ArenaV76& arena,
    SharedStateV76& smem,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t write_val_pf,
    uint32_t dense_write_fast,
    uint32_t pf_dual_cmov,
    uint32_t exec_knuth_hoist,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits,
    uint32_t& pf_gate_skips,
    uint32_t& ovf_skip_exits,
    uint32_t& write_val_pfs,
    uint32_t& bucket_cnt_skips,
    uint32_t& dense_fast_writes,
    uint32_t& branchless_pfs,
    uint32_t& dual_cmov_pfs,
    uint32_t& knuth_hoist_ops) {
  if (use_pf_branchless) {
    execute_tx_batch<kUseBatchMix, kUsePrefetch, kUseParentPrefetch,
                     kSplitPf, kExecPfGate, kProbeOvfSkip,
                     kDenseHoist, kBucketCntFast, true>(
        arena, smem, batch_ops, n_ops, dense_cnt, dense_ptr_fast, write_val_pf,
        dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane, read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits,
        pf_gate_skips, ovf_skip_exits, write_val_pfs,
        bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  } else {
    execute_tx_batch<kUseBatchMix, kUsePrefetch, kUseParentPrefetch,
                     kSplitPf, kExecPfGate, kProbeOvfSkip,
                     kDenseHoist, kBucketCntFast, false>(
        arena, smem, batch_ops, n_ops, dense_cnt, dense_ptr_fast, write_val_pf,
        dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane, read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits,
        pf_gate_skips, ovf_skip_exits, write_val_pfs,
        bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  }
}

template <bool kUseBatchMix, bool kUsePrefetch, bool kUseParentPrefetch,
          bool kSplitPf, bool kExecPfGate, bool kProbeOvfSkip, bool kDenseHoist>
__device__ __forceinline__ void dispatch_tx_batch_bucket_cnt(
    bool use_bucket_cnt_fast,
    bool use_pf_branchless,
    ArenaV76& arena,
    SharedStateV76& smem,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t write_val_pf,
    uint32_t dense_write_fast,
    uint32_t pf_dual_cmov,
    uint32_t exec_knuth_hoist,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits,
    uint32_t& pf_gate_skips,
    uint32_t& ovf_skip_exits,
    uint32_t& write_val_pfs,
    uint32_t& bucket_cnt_skips,
    uint32_t& dense_fast_writes,
    uint32_t& branchless_pfs,
    uint32_t& dual_cmov_pfs,
    uint32_t& knuth_hoist_ops) {
  if (use_bucket_cnt_fast) {
    dispatch_tx_batch_pf_branchless<kUseBatchMix, kUsePrefetch, kUseParentPrefetch,
                                    kSplitPf, kExecPfGate, kProbeOvfSkip, kDenseHoist, true>(
        use_pf_branchless, arena, smem, batch_ops, n_ops, dense_cnt, dense_ptr_fast,
        write_val_pf, dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane, read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits,
        pf_gate_skips, ovf_skip_exits, write_val_pfs,
        bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  } else {
    dispatch_tx_batch_pf_branchless<kUseBatchMix, kUsePrefetch, kUseParentPrefetch,
                                    kSplitPf, kExecPfGate, kProbeOvfSkip, kDenseHoist, false>(
        use_pf_branchless, arena, smem, batch_ops, n_ops, dense_cnt, dense_ptr_fast,
        write_val_pf, dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane, read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits,
        pf_gate_skips, ovf_skip_exits, write_val_pfs,
        bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  }
}

template <bool kUseBatchMix, bool kUsePrefetch, bool kUseParentPrefetch,
          bool kSplitPf, bool kExecPfGate, bool kProbeOvfSkip>
__device__ __forceinline__ void dispatch_tx_batch_dense_hoist(
    bool use_dense_hoist,
    bool use_bucket_cnt_fast,
    bool use_pf_branchless,
    ArenaV76& arena,
    SharedStateV76& smem,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t write_val_pf,
    uint32_t dense_write_fast,
    uint32_t pf_dual_cmov,
    uint32_t exec_knuth_hoist,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits,
    uint32_t& pf_gate_skips,
    uint32_t& ovf_skip_exits,
    uint32_t& write_val_pfs,
    uint32_t& bucket_cnt_skips,
    uint32_t& dense_fast_writes,
    uint32_t& branchless_pfs,
    uint32_t& dual_cmov_pfs,
    uint32_t& knuth_hoist_ops) {
  if (use_dense_hoist) {
    dispatch_tx_batch_bucket_cnt<kUseBatchMix, kUsePrefetch, kUseParentPrefetch,
                                 kSplitPf, kExecPfGate, kProbeOvfSkip, true>(
        use_bucket_cnt_fast, use_pf_branchless, arena, smem, batch_ops, n_ops, dense_cnt,
        dense_ptr_fast, write_val_pf, dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane,
        read_val_xor, inline_key_hash_xor, read_count, dense_hits, sparse_hits,
        parent_cow_hits, pf_gate_skips, ovf_skip_exits, write_val_pfs,
        bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  } else {
    dispatch_tx_batch_bucket_cnt<kUseBatchMix, kUsePrefetch, kUseParentPrefetch,
                                 kSplitPf, kExecPfGate, kProbeOvfSkip, false>(
        use_bucket_cnt_fast, use_pf_branchless, arena, smem, batch_ops, n_ops, dense_cnt,
        dense_ptr_fast, write_val_pf, dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane,
        read_val_xor, inline_key_hash_xor, read_count, dense_hits, sparse_hits,
        parent_cow_hits, pf_gate_skips, ovf_skip_exits, write_val_pfs,
        bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  }
}

template <bool kUseBatchMix, bool kUsePrefetch, bool kUseParentPrefetch,
          bool kSplitPf, bool kExecPfGate>
__device__ __forceinline__ void dispatch_tx_batch_ovf_skip(
    bool use_probe_ovf_skip,
    bool use_dense_hoist,
    bool use_bucket_cnt_fast,
    bool use_pf_branchless,
    ArenaV76& arena,
    SharedStateV76& smem,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t write_val_pf,
    uint32_t dense_write_fast,
    uint32_t pf_dual_cmov,
    uint32_t exec_knuth_hoist,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits,
    uint32_t& pf_gate_skips,
    uint32_t& ovf_skip_exits,
    uint32_t& write_val_pfs,
    uint32_t& bucket_cnt_skips,
    uint32_t& dense_fast_writes,
    uint32_t& branchless_pfs,
    uint32_t& dual_cmov_pfs,
    uint32_t& knuth_hoist_ops) {
  if (use_probe_ovf_skip) {
    dispatch_tx_batch_dense_hoist<kUseBatchMix, kUsePrefetch, kUseParentPrefetch,
                                  kSplitPf, kExecPfGate, true>(
        use_dense_hoist, use_bucket_cnt_fast, use_pf_branchless, arena, smem, batch_ops, n_ops,
        dense_cnt, dense_ptr_fast, write_val_pf, dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id,
        lane, read_val_xor, inline_key_hash_xor, read_count, dense_hits,
        sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
        write_val_pfs, bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  } else {
    dispatch_tx_batch_dense_hoist<kUseBatchMix, kUsePrefetch, kUseParentPrefetch,
                                  kSplitPf, kExecPfGate, false>(
        use_dense_hoist, use_bucket_cnt_fast, use_pf_branchless, arena, smem, batch_ops, n_ops,
        dense_cnt, dense_ptr_fast, write_val_pf, dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id,
        lane, read_val_xor, inline_key_hash_xor, read_count, dense_hits,
        sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
        write_val_pfs, bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  }
}

template <bool kUseBatchMix, bool kUsePrefetch, bool kUseParentPrefetch, bool kSplitPf>
__device__ __forceinline__ void dispatch_tx_batch_pfgate(
    bool use_pf_gate,
    bool use_probe_ovf_skip,
    bool use_dense_hoist,
    bool use_bucket_cnt_fast,
    bool use_pf_branchless,
    ArenaV76& arena,
    SharedStateV76& smem,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t write_val_pf,
    uint32_t dense_write_fast,
    uint32_t pf_dual_cmov,
    uint32_t exec_knuth_hoist,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits,
    uint32_t& pf_gate_skips,
    uint32_t& ovf_skip_exits,
    uint32_t& write_val_pfs,
    uint32_t& bucket_cnt_skips,
    uint32_t& dense_fast_writes,
    uint32_t& branchless_pfs,
    uint32_t& dual_cmov_pfs,
    uint32_t& knuth_hoist_ops) {
  if (use_pf_gate) {
    dispatch_tx_batch_ovf_skip<kUseBatchMix, kUsePrefetch, kUseParentPrefetch, kSplitPf, true>(
        use_probe_ovf_skip, use_dense_hoist, use_bucket_cnt_fast, use_pf_branchless, arena, smem,
        batch_ops, n_ops, dense_cnt, dense_ptr_fast, write_val_pf,
        dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane, read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits, pf_gate_skips,
        ovf_skip_exits, write_val_pfs, bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  } else {
    dispatch_tx_batch_ovf_skip<kUseBatchMix, kUsePrefetch, kUseParentPrefetch, kSplitPf, false>(
        use_probe_ovf_skip, use_dense_hoist, use_bucket_cnt_fast, use_pf_branchless, arena, smem,
        batch_ops, n_ops, dense_cnt, dense_ptr_fast, write_val_pf,
        dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane, read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits, pf_gate_skips,
        ovf_skip_exits, write_val_pfs, bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  }
}

template <bool kUseBatchMix, bool kUsePrefetch, bool kUseParentPrefetch>
__device__ __forceinline__ void dispatch_tx_batch_split(
    bool use_split_pf,
    bool use_pf_gate,
    bool use_probe_ovf_skip,
    bool use_dense_hoist,
    bool use_bucket_cnt_fast,
    bool use_pf_branchless,
    ArenaV76& arena,
    SharedStateV76& smem,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t write_val_pf,
    uint32_t dense_write_fast,
    uint32_t pf_dual_cmov,
    uint32_t exec_knuth_hoist,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits,
    uint32_t& pf_gate_skips,
    uint32_t& ovf_skip_exits,
    uint32_t& write_val_pfs,
    uint32_t& bucket_cnt_skips,
    uint32_t& dense_fast_writes,
    uint32_t& branchless_pfs,
    uint32_t& dual_cmov_pfs,
    uint32_t& knuth_hoist_ops) {
  if (use_split_pf) {
    dispatch_tx_batch_pfgate<kUseBatchMix, kUsePrefetch, kUseParentPrefetch, true>(
        use_pf_gate, use_probe_ovf_skip, use_dense_hoist, use_bucket_cnt_fast,
        use_pf_branchless, arena, smem, batch_ops, n_ops, dense_cnt, dense_ptr_fast, write_val_pf,
        dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane, read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits, pf_gate_skips,
        ovf_skip_exits, write_val_pfs, bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  } else {
    dispatch_tx_batch_pfgate<kUseBatchMix, kUsePrefetch, kUseParentPrefetch, false>(
        use_pf_gate, use_probe_ovf_skip, use_dense_hoist, use_bucket_cnt_fast,
        use_pf_branchless, arena, smem, batch_ops, n_ops, dense_cnt, dense_ptr_fast, write_val_pf,
        dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane, read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits, pf_gate_skips,
        ovf_skip_exits, write_val_pfs, bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  }
}

template <bool kUseBatchMix>
__device__ __forceinline__ void dispatch_tx_batch_pf(
    bool use_prefetch,
    bool use_parent_pf,
    bool use_split_pf,
    bool use_pf_gate,
    bool use_probe_ovf_skip,
    bool use_dense_hoist,
    bool use_bucket_cnt_fast,
    bool use_pf_branchless,
    ArenaV76& arena,
    SharedStateV76& smem,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t write_val_pf,
    uint32_t dense_write_fast,
    uint32_t pf_dual_cmov,
    uint32_t exec_knuth_hoist,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits,
    uint32_t& pf_gate_skips,
    uint32_t& ovf_skip_exits,
    uint32_t& write_val_pfs,
    uint32_t& bucket_cnt_skips,
    uint32_t& dense_fast_writes,
    uint32_t& branchless_pfs,
    uint32_t& dual_cmov_pfs,
    uint32_t& knuth_hoist_ops) {
  if (use_prefetch) {
    if (use_parent_pf) {
      dispatch_tx_batch_split<kUseBatchMix, true, true>(
          use_split_pf, use_pf_gate, use_probe_ovf_skip, use_dense_hoist,
          use_bucket_cnt_fast, use_pf_branchless, arena, smem, batch_ops, n_ops, dense_cnt,
          dense_ptr_fast, write_val_pf, dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane,
          read_val_xor, inline_key_hash_xor, read_count, dense_hits,
          sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
          write_val_pfs, bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
    } else {
      dispatch_tx_batch_split<kUseBatchMix, true, false>(
          use_split_pf, use_pf_gate, use_probe_ovf_skip, use_dense_hoist,
          use_bucket_cnt_fast, use_pf_branchless, arena, smem, batch_ops, n_ops, dense_cnt,
          dense_ptr_fast, write_val_pf, dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane,
          read_val_xor, inline_key_hash_xor, read_count, dense_hits,
          sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
          write_val_pfs, bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
    }
  } else {
    if (use_parent_pf) {
      dispatch_tx_batch_split<kUseBatchMix, false, true>(
          use_split_pf, use_pf_gate, use_probe_ovf_skip, use_dense_hoist,
          use_bucket_cnt_fast, use_pf_branchless, arena, smem, batch_ops, n_ops, dense_cnt,
          dense_ptr_fast, write_val_pf, dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane,
          read_val_xor, inline_key_hash_xor, read_count, dense_hits,
          sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
          write_val_pfs, bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
    } else {
      dispatch_tx_batch_split<kUseBatchMix, false, false>(
          use_split_pf, use_pf_gate, use_probe_ovf_skip, use_dense_hoist,
          use_bucket_cnt_fast, use_pf_branchless, arena, smem, batch_ops, n_ops, dense_cnt,
          dense_ptr_fast, write_val_pf, dense_write_fast, pf_dual_cmov, exec_knuth_hoist, warp_id, lane,
          read_val_xor, inline_key_hash_xor, read_count, dense_hits,
          sparse_hits, parent_cow_hits, pf_gate_skips, ovf_skip_exits,
          write_val_pfs, bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
    }
  }
}

__global__ void __launch_bounds__(kThreadsPerBlock, 4)
gno_kv16_s16_megakernel(ArenaV76 arena,
                        const TxOp* __restrict__ ops,
                        const IpcDescV76* __restrict__ ipc_descs,
                        const RecoveryPagePair* __restrict__ rec_pairs,
                        const CkptDescV76* __restrict__ ckpt_descs,
                        const CkptRecordV76* __restrict__ seg0_records,
                        uint32_t num_batches,
                        uint32_t ops_per_batch,
                        uint32_t ipc_per_batch,
                        uint32_t seg0_per_batch,
                        uint32_t rec_pairs_per_batch,
                        LaunchFlagsV76 flags,
                        BatchResultV76* __restrict__ results) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  __shared__ SharedStateV76 smem;

  const uint32_t tid      = threadIdx.x;
  const uint32_t warp_id  = tid >> 5u;
  const uint32_t lane     = tid & 31u;
  const uint32_t batch_id = blockIdx.x * kWarpsPerBlock + warp_id;

  // Cooperative 0-conflict load of dense_ptrs[1024] into SMEM when needed.
  if (arena.dense_cnt > 0u || flags.dense_ptr_fast != 0u ||
      flags.dense_write_fast != 0u || flags.exec_dense_fast != 0u) {
    for (uint32_t p = tid; p < kMaxPages; p += kThreadsPerBlock) {
      smem.dense_ptrs[p] =
          (arena.dense_ptrs != nullptr) ? arena.dense_ptrs[p] : nullptr;
    }
  }

  // Cooperative 0-conflict load of child & parent 128B dirty-page bitmaps into SMEM.
  if (flags.exec_pf_gate != 0u && tid < kPageDirtyBmWords) {
    smem.page_dirty_bm[tid] =
        (arena.page_dirty_bm != nullptr) ? arena.page_dirty_bm[tid] : ~0ULL;
    smem.parent_page_dirty_bm[tid] =
        (arena.parent_page_dirty_bm != nullptr) ? arena.parent_page_dirty_bm[tid] : ~0ULL;
  }

  // Cooperative 0-conflict load of child & parent 256B bucket overflow bitmaps into SMEM.
  if (flags.probe_ovf_skip != 0u && tid < kOvfBmWords) {
    smem.overflow_bm[tid] =
        (arena.overflow_bm != nullptr) ? arena.overflow_bm[tid] : ~0ULL;
    smem.parent_overflow_bm[tid] =
        (arena.parent_overflow_bm != nullptr) ? arena.parent_overflow_bm[tid] : ~0ULL;
  }

  // Cooperative 0-conflict load of child & parent 2,048B bucket occupancy counts
  // into SMEM (512 x uint32_t words; 32 consecutive lanes hit 32 distinct banks).
  if (flags.bucket_cnt_fast != 0u) {
    constexpr uint32_t kFullBucketWord = 0x10101010u;  // 4 x uint8_t(kWays = 16)
    auto* s_bc_u32        = reinterpret_cast<uint32_t*>(smem.bucket_cnt);
    auto* s_pbc_u32       = reinterpret_cast<uint32_t*>(smem.parent_bucket_cnt);
    const auto* g_bc_u32  = reinterpret_cast<const uint32_t*>(arena.bucket_cnt);
    const auto* g_pbc_u32 = reinterpret_cast<const uint32_t*>(arena.parent_bucket_cnt);
    for (uint32_t w = tid; w < kBucketCntWords; w += kThreadsPerBlock) {
      s_bc_u32[w]  = (g_bc_u32 != nullptr) ? g_bc_u32[w] : kFullBucketWord;
      s_pbc_u32[w] = (g_pbc_u32 != nullptr) ? g_pbc_u32[w] : kFullBucketWord;
    }
  }
  __syncthreads();

  if (batch_id >= num_batches) {
    return;
  }

  const uint32_t n_ops = (ops_per_batch <= kBatchOps) ? ops_per_batch : kBatchOps;
  const TxOp* batch_ops = ops + static_cast<size_t>(batch_id) * kBatchOps;

  uint32_t dense_cnt           = arena.dense_cnt;
  uint64_t read_val_xor        = 0ULL;
  uint64_t inline_key_hash_xor = 0ULL;
  uint32_t read_count          = 0u;
  uint32_t dense_hits          = 0u;
  uint32_t sparse_hits         = 0u;
  uint32_t parent_cow_hits     = 0u;
  uint32_t pf_gate_skips       = 0u;
  uint32_t ovf_skip_exits      = 0u;
  uint32_t write_val_pfs       = 0u;
  uint32_t bucket_cnt_skips    = 0u;
  uint32_t dense_fast_writes   = 0u;
  uint32_t branchless_pfs      = 0u;
  uint32_t rec_fastskip_pages  = 0u;
  uint32_t dual_cmov_pfs       = 0u;
  uint32_t ipc_fused_slices    = 0u;
  uint32_t knuth_hoist_ops     = 0u;
  uint32_t rec_fused_pairs     = 0u;
  uint32_t dense_fast_ops      = 0u;
  uint32_t rec_compact_pairs   = 0u;

  // Hoist dual-gated batch_read_mix, prefetch_dist, p1_parent_pf, exec_split_pf,
  // exec_pf_gate, probe_ovf_skip, exec_dense_hoist, bucket_cnt_fast, and
  // pf_branchless once per batch.
  const bool use_batch_mix = resolve_batch_read_mix(
      flags.batch_read_mix, dense_cnt, arena.parent_dense_cnt, arena.num_buckets);
  const bool use_prefetch = (flags.prefetch_dist > 0u);
  const bool use_parent_pf =
      (flags.p1_parent_pf != 0u) &&
      (arena.parent_key_buckets != nullptr) &&
      (arena.parent_num_buckets > 0u);
  const bool use_split_pf        = (flags.exec_split_pf != 0u);
  const bool use_pf_gate         = (flags.exec_pf_gate != 0u);
  const bool use_probe_ovf_skip  = (flags.probe_ovf_skip != 0u);
  const bool use_dense_hoist =
      ((flags.exec_dense_hoist != 0u) || (flags.exec_knuth_hoist != 0u)) &&
      (dense_cnt == 0u) &&
      (arena.parent_dense_cnt == 0u);
  const bool use_bucket_cnt_fast = (flags.bucket_cnt_fast != 0u);
  const bool use_pf_branchless   = (flags.pf_branchless != 0u);

  const bool use_dense_fast =
      (flags.exec_dense_fast == static_cast<uint32_t>(ExecDenseFastMode::kDenseFast)) &&
      (dense_cnt > 0u);
  const bool use_deferred_mix = use_batch_mix || use_dense_fast;

  if (use_dense_fast) {
    execute_tx_batch_dense_fast(
        arena, smem, batch_ops, n_ops,
        use_pf_gate, use_probe_ovf_skip, use_bucket_cnt_fast,
        dense_cnt, flags.dense_ptr_fast, flags.dense_write_fast,
        warp_id, lane,
        read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits,
        pf_gate_skips, ovf_skip_exits, bucket_cnt_skips,
        dense_fast_writes, dense_fast_ops);
  } else if (use_batch_mix) {
    dispatch_tx_batch_pf<true>(
        use_prefetch, use_parent_pf, use_split_pf, use_pf_gate,
        use_probe_ovf_skip, use_dense_hoist, use_bucket_cnt_fast,
        use_pf_branchless,
        arena, smem, batch_ops, n_ops, dense_cnt, flags.dense_ptr_fast,
        flags.write_val_pf, flags.dense_write_fast, flags.pf_dual_cmov, flags.exec_knuth_hoist,
        warp_id, lane,
        read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits,
        pf_gate_skips, ovf_skip_exits, write_val_pfs,
        bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  } else {
    dispatch_tx_batch_pf<false>(
        use_prefetch, use_parent_pf, use_split_pf, use_pf_gate,
        use_probe_ovf_skip, use_dense_hoist, use_bucket_cnt_fast,
        use_pf_branchless,
        arena, smem, batch_ops, n_ops, dense_cnt, flags.dense_ptr_fast,
        flags.write_val_pf, flags.dense_write_fast, flags.pf_dual_cmov, flags.exec_knuth_hoist,
        warp_id, lane,
        read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits,
        pf_gate_skips, ovf_skip_exits, write_val_pfs,
        bucket_cnt_skips, dense_fast_writes, branchless_pfs, dual_cmov_pfs, knuth_hoist_ops);
  }

  // Finalize read_key_hash_xor: predicated tail-free 32-lane warp reduction vs inline.
  const uint64_t read_key_hash_xor = use_deferred_mix
      ? commit_deferred_read_keys_predicated(smem.read_keys[warp_id], read_count, lane)
      : __shfl_sync(kFullMask, inline_key_hash_xor, 0);

  // 2-stage cp.async IPC m+2 lookahead pass with ipc_zmm8 in {0=scalar, 1=warp8, 2=reg-warp8}
  // and ipc_fused_zmm in {0=per_chunk_reduce, 1=fused_slice_reduce}.
  const IpcDescV76* batch_ipc =
      (ipc_descs != nullptr && ipc_per_batch > 0u)
          ? (ipc_descs + static_cast<size_t>(batch_id) * ipc_per_batch)
          : nullptr;
  const uint64_t ipc_xor = ipc_m2_lookahead_pass(
      arena, smem.dense_ptrs, smem.ipc_pipe, batch_ipc, ipc_per_batch,
      dense_cnt, flags.dense_ptr_fast, flags.ipc_zmm8, flags.ipc_fused_zmm,
      warp_id, lane, ipc_fused_slices);

  // 2-stage cp.async 4-ahead sparse checkpoint gather prefetch pass (guarded by flags.ckpt_pf).
  const CkptDescV76* batch_ckpt =
      (ckpt_descs != nullptr) ? &ckpt_descs[batch_id] : nullptr;
  uint32_t ckpt_emitted = 0u;
  const uint64_t ckpt_xor = ckpt_gather_prefetch_pass(
      arena, smem.dense_ptrs, smem.ckpt_pipe, batch_ckpt,
      dense_cnt, flags.dense_ptr_fast, flags.ckpt_pf, warp_id, lane, ckpt_emitted);

  // Preserved v6.9 `rec_seg0_uniq` + v7.0 `bucket_cnt_fast`: Segment-0 recovery pass.
  const CkptRecordV76* batch_seg0 =
      (seg0_records != nullptr && seg0_per_batch > 0u)
          ? (seg0_records + static_cast<size_t>(batch_id) * seg0_per_batch)
          : nullptr;
  uint32_t rec_seg0_inserted = 0u;
  const uint64_t seg0_xor = rec_seg0_uniq_insert_pass(
      arena, smem, batch_seg0, seg0_per_batch, flags.rec_seg0_uniq,
      flags.bucket_cnt_fast, flags.exec_pf_gate, flags.probe_ovf_skip,
      lane, rec_seg0_inserted);

  // Recovery hashing: rec_wide8 in {0=4-sample, 1=clean-block 8-sample,
  // 2=any-block 8-sample, 3=register-resident any-block 8-sample} and
  // v7.3 `rec_fused_zmm` in {0=per_pair_reduce, 1=fused_block_reduce}.
  const uint32_t n_rec_pairs = (rec_pairs != nullptr) ? rec_pairs_per_batch : 0u;
  const RecoveryPagePair* batch_rec_pairs =
      (rec_pairs != nullptr && n_rec_pairs > 0u)
          ? (rec_pairs + static_cast<size_t>(batch_id) * n_rec_pairs)
          : nullptr;
  uint64_t recovery_xor = 0ULL;
  if (flags.rec_wide8 == static_cast<uint32_t>(RecWide8Mode::kRegAnyBlock)) {
    if (flags.rec_fused_compact == static_cast<uint32_t>(RecFusedCompactMode::kCompactFused) &&
        batch_rec_pairs != nullptr) {
      recovery_xor = rec_anyblock_reg_wide8_fused_compact(
          arena, smem.dense_ptrs, batch_ops, n_ops, batch_rec_pairs, n_rec_pairs,
          dense_cnt, flags.dense_ptr_fast, flags.rec_page_fastskip,
          lane, rec_fastskip_pages, rec_compact_pairs);
    } else if (flags.rec_fused_zmm == static_cast<uint32_t>(RecFusedZmmMode::kFusedBlockReduce) &&
               batch_rec_pairs != nullptr) {
      recovery_xor = rec_anyblock_reg_wide8_fused_pass(
          arena, smem.dense_ptrs, batch_ops, n_ops, batch_rec_pairs, n_rec_pairs,
          dense_cnt, flags.dense_ptr_fast, flags.rec_page_fastskip,
          lane, rec_fastskip_pages, rec_fused_pairs);
    } else if (batch_rec_pairs != nullptr) {
      for (uint32_t pi = 0u; pi < n_rec_pairs; ++pi) {
        recovery_xor ^= rec_anyblock_reg_wide8_reduce(
            arena, smem.dense_ptrs, batch_ops, n_ops, &batch_rec_pairs[pi],
            dense_cnt, flags.dense_ptr_fast, flags.rec_page_fastskip,
            lane, rec_fastskip_pages);
      }
    } else {
      recovery_xor = rec_anyblock_reg_wide8_reduce(
          arena, smem.dense_ptrs, batch_ops, n_ops, nullptr,
          dense_cnt, flags.dense_ptr_fast, flags.rec_page_fastskip,
          lane, rec_fastskip_pages);
    }
  } else if (flags.rec_wide8 == static_cast<uint32_t>(RecWide8Mode::kAnyBlock)) {
    if (batch_rec_pairs != nullptr) {
      for (uint32_t pi = 0u; pi < n_rec_pairs; ++pi) {
        recovery_xor ^= rec_anyblock_wide8_reduce(
            arena, smem.dense_ptrs, batch_ops, n_ops, &batch_rec_pairs[pi],
            dense_cnt, flags.dense_ptr_fast, lane);
      }
    } else {
      recovery_xor = rec_anyblock_wide8_reduce(
          arena, smem.dense_ptrs, batch_ops, n_ops, nullptr,
          dense_cnt, flags.dense_ptr_fast, lane);
    }
  } else if (flags.rec_wide8 == static_cast<uint32_t>(RecWide8Mode::kCleanBlock)) {
    if (batch_rec_pairs != nullptr) {
      for (uint32_t pi = 0u; pi < n_rec_pairs; ++pi) {
        recovery_xor ^= rec_wide8_mixed_batch_reduce(
            arena, smem.dense_ptrs, batch_ops, n_ops, &batch_rec_pairs[pi],
            dense_cnt, flags.dense_ptr_fast, lane);
      }
    } else {
      recovery_xor = rec_wide8_mixed_batch_reduce(
          arena, smem.dense_ptrs, batch_ops, n_ops, nullptr,
          dense_cnt, flags.dense_ptr_fast, lane);
    }
  } else {
    recovery_xor = mixed_page_recovery_reduce_4(
        arena, smem.dense_ptrs, batch_ops, n_ops,
        dense_cnt, flags.dense_ptr_fast, lane);
  }
  recovery_xor ^= seg0_xor;

  if (lane == 0u) {
    results[batch_id] = BatchResultV76{
        read_val_xor,
        read_key_hash_xor,
        ipc_xor,
        recovery_xor,
        ckpt_xor,
        ckpt_emitted,
        dense_hits,
        sparse_hits,
        parent_cow_hits,
        read_count,
        use_deferred_mix ? 1u : 0u,
        pf_gate_skips,
        ovf_skip_exits,
        write_val_pfs,
        rec_seg0_inserted,
        bucket_cnt_skips,
        dense_fast_writes,
        branchless_pfs,
        rec_fastskip_pages,
        dual_cmov_pfs,
        ipc_fused_slices,
        knuth_hoist_ops,
        rec_fused_pairs,
        dense_fast_ops,
        rec_compact_pairs,
    };
  }
}

// Host launcher stub for GNO-KV16-S18 megakernel (kPhysicalGpuReady = false).
inline cudaError_t launch_gno_kv16_s16(const ArenaV76& arena,
                                       const TxOp* d_ops,
                                       const IpcDescV76* d_ipc_descs,
                                       const RecoveryPagePair* d_rec_pairs,
                                       const CkptDescV76* d_ckpt_descs,
                                       uint32_t num_batches,
                                       uint32_t ops_per_batch,
                                       uint32_t ipc_per_batch,
                                       const LaunchFlagsV76& flags,
                                       BatchResultV76* d_results,
                                       cudaStream_t stream = nullptr,
                                       const CkptRecordV76* d_seg0_records = nullptr,
                                       uint32_t seg0_per_batch = 0u,
                                       uint32_t rec_pairs_per_batch = 1u) {
  if (num_batches == 0u || ops_per_batch > kBatchOps || arena.num_buckets == 0u ||
      flags.batch_read_mix > static_cast<uint32_t>(BatchReadMixMode::kDualGate) ||
      flags.rec_wide8 > static_cast<uint32_t>(RecWide8Mode::kRegAnyBlock) ||
      flags.ipc_zmm8 > static_cast<uint32_t>(IpcZmm8Mode::kRegWarp8) ||
      flags.p1_parent_pf > 1u || flags.exec_split_pf > 1u ||
      flags.exec_pf_gate > 1u || flags.probe_ovf_skip > 1u ||
      flags.exec_dense_hoist > 1u ||
      flags.write_val_pf > static_cast<uint32_t>(WriteValPfMode::kVals128B) ||
      flags.rec_seg0_uniq > static_cast<uint32_t>(RecSeg0UniqMode::kUniqueSeg0) ||
      flags.bucket_cnt_fast > static_cast<uint32_t>(BucketCntFastMode::kSmemBucketCntFast) ||
      flags.dense_write_fast > static_cast<uint32_t>(DenseWriteFastMode::kBranchlessDirect) ||
      flags.pf_branchless > static_cast<uint32_t>(PfBranchlessMode::kUnifiedBranchless) ||
      flags.rec_page_fastskip > static_cast<uint32_t>(RecPageFastSkipMode::kSectorMask4) ||
      flags.pf_dual_cmov > static_cast<uint32_t>(PfDualCmovMode::kDualCmov) ||
      flags.ipc_fused_zmm > static_cast<uint32_t>(IpcFusedZmmMode::kFusedSliceReduce) ||
      flags.exec_knuth_hoist > static_cast<uint32_t>(ExecKnuthHoistMode::kKnuthHoist) ||
      flags.rec_fused_zmm > static_cast<uint32_t>(RecFusedZmmMode::kFusedBlockReduce) ||
      flags.exec_dense_fast > static_cast<uint32_t>(ExecDenseFastMode::kDenseFast) ||
      flags.rec_fused_compact > static_cast<uint32_t>(RecFusedCompactMode::kCompactFused)) {
    return cudaErrorInvalidValue;
  }
  const uint32_t blocks = (num_batches + kWarpsPerBlock - 1u) / kWarpsPerBlock;
#if defined(__CUDACC__)
  gno_kv16_s16_megakernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      arena, d_ops, d_ipc_descs, d_rec_pairs, d_ckpt_descs, d_seg0_records,
      num_batches, ops_per_batch, ipc_per_batch, seg0_per_batch,
      rec_pairs_per_batch, flags, d_results);
  return cudaGetLastError();
#else
  (void)blocks;
  (void)d_ops;
  (void)d_ipc_descs;
  (void)d_rec_pairs;
  (void)d_ckpt_descs;
  (void)d_seg0_records;
  (void)ipc_per_batch;
  (void)seg0_per_batch;
  (void)rec_pairs_per_batch;
  (void)d_results;
  (void)stream;
  return cudaErrorNotSupported;
#endif
}

}  // namespace gno::v76
