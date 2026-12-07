// ============================================================================
// GPU-Native OS v6.5 (GNO-KV16-S7) — SM80+/SM90+ CUDA C++17 Megakernel
// ============================================================================
// Extends v6.4 (GNO-KV16-S6) dual-gate megakernel with v6.5 architectural upgrades:
//   1. `rec_wide8` in {0=4-sample, 1=clean-block 8-sample, 2=any-block 8-sample}:
//      - Mode 0 (kOff): 4-sample recovery warp reduction fallback.
//      - Mode 1 (kCleanBlock): v6.4 clean-block 2-page 8-sample pairing
//        (`rec_2pages_8sample_clean` / `rec_wide8_mixed_batch_reduce`).
//      - Mode 2 (kAnyBlock): `rec_anyblock_wide8_reduce` pairs ANY 2 consecutive
//        pages (clean, dense, or sparse) into a single 8-lane coalesced warp
//        `mix64_dev` + `warp_xor_reduce_8` reduction with exact 64-bit
//        SplitMix64 bit-equivalence vs. the scalar oracle.
//   2. `ipc_zmm8` in {0=inline scalar, 1=8-lane warp-parallel}:
//      - Mode 0: inline scalar lane-0 hashing across the 8 words of a dirty
//        64-byte IPC sector.
//      - Mode 1: `ipc_dirty_sector_warp8` gathers all 8 words of a dirty
//        64-byte IPC sector across lanes 0..7 (single coalesced 64B load on
//        dense pages or warp-gathered sparse words) and executes ONE coalesced
//        8-lane `mix64_dev` + `warp_xor_reduce_8` instead of 8 serial lane-0
//        hashes, with exact 64-bit SplitMix64 bit-equivalence.
//   3. `p1_parent_pf` in {0=off, 1=on}:
//      - 2-stage `cp.async` parent-arena `KeyBucket16` lookahead prefetch into
//        `parent_key_pipe[2][kWarpsPerBlock]` (1,024 B, 128B-aligned, 0 SMEM
//        bank conflicts) for Phase 1 COW reads when `flags.p1_parent_pf != 0u`,
//        overlapping parent bucket fetch with child bucket probe in the same
//        `cp.async` pipeline group.
//   4. Preserved v6.4/v6.3/v6.2/v6.1 primitives:
//      - Dual-gated `batch_read_mix=2` (`dense_cnt == 0 && parent_dense_cnt == 0
//        && num_buckets >= 64`, mirroring `bucket_mask >= 63` in kernel_abi_v65.h).
//      - Predicated tail-free 32-lane `commit_deferred_read_keys_predicated`.
//      - 2-stage `cp.async` 4-ahead `ckpt_gather_prefetch_pass` (`flags.ckpt_pf`).
//      - `dense_cnt`-gated write/read fast-path & hoisted zero-branch
//        `execute_tx_batch<kUseBatchMix, kUsePrefetch, kUseParentPrefetch>`.
//      - Direct L1/SMEM `dense_ptrs[1024]` pointer table (0 SMEM bank conflicts).
//      - 2-stage `cp.async` pipelining for 128B `KeyBucket16` & IPC `m+2` lookahead.
//
// Build (SM80/SM90):
//   nvcc -std=c++17 -O3 -arch=sm_80 --expt-relaxed-constexpr gno_v65_zmm8_megakernel.cu
//   nvcc -std=c++17 -O3 -arch=sm_90 --expt-relaxed-constexpr gno_v65_zmm8_megakernel.cu
//
// 5-Item Nsight Compute (ncu) Profiling Contract (kPhysicalGpuReady = false):
//   [1] SMEM Bank Conflicts == 0 (dense_ptrs[1024], key_pipe, parent_key_pipe,
//       read_keys, ipc_pipe, ckpt_pipe):
//       l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum == 0
//       l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum == 0
//   [2] Global Coalescing on 128B Child & Parent KeyBucket16 cp.async, 64B
//       Dirty-Sector IPC Warp-8 Gather, 4-Ahead Ckpt Gather & Dense Fast-Path:
//       l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / requests <= 1.25
//   [3] Long-Scoreboard Latency Hiding (cp.async 2-stage child + p1_parent_pf
//       parent key pipes, IPC m+2, ckpt_pf 4-ahead gather, hoisted zero-branch):
//       smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct tracked
//       against v6.4 baseline on sparse_random, hot_overwrite & mixed_skew.
//   [4] 8-Lane Warp ALU Amortization (rec_wide8=2 any-block 2-page pairing,
//       ipc_zmm8=1 8-lane dirty-sector warp mix64, dual-gated predicated
//       32-lane read-key mix64):
//       smsp__inst_executed_pipe_alu.sum amortized across 8-lane & 32-lane
//       waves with exact 64-bit SplitMix64 XOR bit-equivalence vs. scalar oracle.
//   [5] Occupancy & Zero Register Spills (12.75 KiB static SMEM / CTA):
//       sm__warps_active.avg.pct_of_peak_sustained_active >= 50.0%
//       l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum == 0
// ============================================================================

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gno::v65 {

// Physical GPU validation gate (strictly false until ncu contract passes on HW).
constexpr bool kPhysicalGpuReady = false;

constexpr uint32_t kMaxPages               = 1024u;  // GNO_V65_NUM_PAGES
constexpr uint32_t kPageEntries            = 512u;   // GNO_V65_WORDS_PER_PAGE (4 KiB)
constexpr uint32_t kPageMask               = kPageEntries - 1u;
constexpr uint32_t kWays                   = 16u;    // 16-way decoupled arena bucket
constexpr uint32_t kBatchOps               = 64u;    // GNO_V65_TX_BATCH
constexpr uint32_t kRecoverySamplesPerPage = 4u;     // 4 samples / page
constexpr uint32_t kRecoveryWide8Samples   = 8u;     // 2 pages x 4 samples (rec_wide8=1,2)
constexpr uint32_t kIpcSectorWords         = 8u;     // 64B dirty IPC sector (8 x 8B words)
constexpr uint32_t kDualGateMinBuckets     = 64u;    // bucket_mask >= 63 in kernel_abi_v65.h
constexpr uint32_t kCkptPrefetchAhead      = 4u;     // 4-ahead sparse checkpoint gather chunk
constexpr uint32_t kMaxDensePool           = 64u;    // GNO_V65_MAX_DENSE_POOL
constexpr uint32_t kWarpsPerBlock          = 4u;     // 128 threads / CTA
constexpr uint32_t kThreadsPerBlock        = kWarpsPerBlock * 32u;

constexpr uint32_t kEmetaSparseSentinel    = 0xFFFFFFFFu;
constexpr uint64_t kEmptyKey               = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint64_t kMixMul1                = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kMixMul2                = 0x94D049BB133111EBULL;

// Matches GNO_V65_BATCHMIX_* in kernel_abi_v65.h.
enum class BatchReadMixMode : uint32_t {
  kOff      = 0u,  // Inline mix64_dev on every read
  kAlways   = 1u,  // Always defer read keys to predicated 32-lane warp mix64_dev
  kDualGate = 2u,  // Defer strictly when dense_cnt==0 && parent_dense_cnt==0 && num_buckets>=64
};

// Matches GNO_V65_RECWIDE_* in kernel_abi_v65.h.
enum class RecWide8Mode : uint32_t {
  kOff        = 0u,  // 4-sample recovery fallback
  kCleanBlock = 1u,  // Clean-block 2-page 8-sample pairing (v6.4)
  kAnyBlock   = 2u,  // Any-block 2-page 8-sample coalesced pairing (v6.5)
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

// 32B-aligned IPC descriptor (mirrors GnoV65IpcDesc, 2 x 16B cp.async transfers).
struct alignas(16) IpcDescV65 {
  uint32_t cap_id;
  uint32_t sender_asid;
  uint32_t base_key;
  uint32_t slice_words;
  uint32_t gen_tag;
  uint32_t page_id;
  uint32_t bucket_idx;
  uint32_t pad;
};

static_assert(sizeof(IpcDescV65) == 32, "IpcDescV65 must be 32B (2 x 16B cp.async)");

// Recovery page-pair descriptor for rec_wide8 clean-block & any-block 2-page pairing.
struct alignas(16) RecoveryPagePair {
  uint32_t page0;
  uint32_t page1;
  uint32_t bucket0;
  uint32_t bucket1;
  uint64_t key_base0;
  uint64_t key_base1;
};

// 16B sparse checkpoint record (emitted from dirty_slots / epoch_slots).
struct alignas(16) CkptRecordV65 {
  uint64_t key;
  uint64_t val;
};

static_assert(sizeof(CkptRecordV65) == 16, "CkptRecordV65 must be 16B (2 x 8B gather)");

// Per-batch checkpoint emission descriptor referencing dirty_slots & epoch_slots.
struct CkptDescV65 {
  const uint32_t* dirty_slots;  // Full sparse dirty slot indices (compact emission)
  const uint32_t* epoch_slots;  // Incremental epoch sparse slot indices (delta emission)
  CkptRecordV65*  out_records;  // Optional device output buffer for emitted records
  uint32_t        num_dirty;    // Number of valid entries in dirty_slots
  uint32_t        num_epoch;    // Number of valid entries in epoch_slots
  uint32_t        do_compact;   // 1 => emit from dirty_slots, 0 => emit from epoch_slots
};

// Runtime dispatch flags mirroring GnoV65Config in kernel_abi_v65.h.
struct LaunchFlagsV65 {
  uint32_t batch_read_mix;  // 0=off, 1=always, 2=dualgate (dense_cnt==0 && parent_dense_cnt==0 && num_buckets>=64)
  uint32_t dense_ptr_fast;  // 0=emeta indirection, 1=dense_cnt-gated dense_ptrs[pg]
  uint32_t rec_wide8;       // 0=4-sample, 1=clean-block 8-sample, 2=any-block 8-sample
  uint32_t prefetch_dist;   // 0=off, >0=2-stage cp.async lookahead
  uint32_t ckpt_pf;         // 0=off, 1=2-stage cp.async 4-ahead gather prefetch in ckpt_gather_prefetch_pass
  uint32_t ipc_zmm8;        // 0=inline scalar, 1=8-lane warp-parallel dirty-sector mix64
  uint32_t p1_parent_pf;    // 0=off, 1=2-stage cp.async parent-arena KeyBucket16 lookahead on Phase 1 COW reads
};

struct ArenaV65 {
  KeyBucket16*       key_buckets;         // Decoupled sparse child key array
  ValBucket16*       val_buckets;         // Decoupled sparse child value array
  const KeyBucket16* parent_key_buckets;  // Optional Phase 1 COW parent sparse key array
  const ValBucket16* parent_val_buckets;  // Optional Phase 1 COW parent sparse value array
  uint64_t*          dense_pool;          // Backing pool for promoted dense pages
  uint64_t**         dense_ptrs;          // [kMaxPages] direct pointer table (nullptr => sparse)
  uint32_t*          emeta;               // [kMaxPages] dense slot metadata (kEmetaSparseSentinel => sparse)
  uint32_t           dense_cnt;           // Current promoted dense page count in this ASID
  uint32_t           parent_dense_cnt;    // Parent ASID promoted dense page count (COW gating)
  uint32_t           num_buckets;         // Child sparse bucket count (power-of-two; >= 64 enables dual-gate)
  uint32_t           parent_num_buckets;  // Parent sparse bucket count (0 when no Phase 1 parent COW arena)
  uint32_t           max_dense_slots;
};

struct BatchResultV65 {
  uint64_t read_val_xor;       // Inline XOR of all read values (child + Phase 1 COW parent)
  uint64_t read_key_hash_xor;  // Inline or dual-gated predicated warp-batched XOR of mix64(read_key)
  uint64_t ipc_xor;            // IPC m+2 lookahead dirty-sector XOR digest (scalar or warp-8)
  uint64_t recovery_xor;       // rec_wide8 (4-sample, clean-block, or any-block) XOR digest
  uint64_t ckpt_xor;           // Sparse checkpoint record emission XOR digest
  uint32_t ckpt_emitted;       // Number of sparse checkpoint records emitted
  uint32_t dense_hits;
  uint32_t sparse_hits;
  uint32_t parent_cow_hits;    // Phase 1 COW fallback hits served from parent arena
  uint32_t read_count;
  uint32_t dualgate_deferred;  // 1 if deferred warp mix64 was active for this batch, else 0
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

// Coalesced 32B IpcDescV65 async prefetch: 2 lanes x 16B = 32B (0 bank conflicts).
__device__ __forceinline__ void prefetch_ipc_desc_async(
    IpcDescV65* smem_dst, const IpcDescV65* gmem_src, uint32_t lane) {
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
    CkptRecordV65* smem_stage,
    const ArenaV65& arena,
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

// Dual-gated batch_read_mix resolution (preserved from v6.4).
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
    const ArenaV65& arena,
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

// Predicated tail-free 32-lane deferred read-key mix64 commit (preserved from v6.4).
// Masks inactive lanes cleanly via branchless `pred_mask` without scalar
// remainder loops; skips wave 1 uniformly across the warp when read_count <= 32.
// Exact 64-bit bit-equivalence: XOR_{i=0..read_count-1} mix64_dev(s_read_keys[i]).
__device__ __forceinline__ uint64_t commit_deferred_read_keys_predicated(
    const uint64_t* s_read_keys, uint32_t read_count, uint32_t lane) {
  if (read_count == 0u) {
    return 0ULL;
  }

  uint64_t acc = 0ULL;
#pragma unroll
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
    const ArenaV65& arena,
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
    const ArenaV65& arena,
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

// Preserved v6.4 `ckpt_pf` 2-stage cp.async 4-ahead gather prefetch pass
// for sparse checkpoint record emission from `dirty_slots` / `epoch_slots`.
__device__ __forceinline__ uint64_t ckpt_gather_prefetch_pass(
    const ArenaV65& arena,
    uint64_t* const* s_dense_ptrs,
    CkptRecordV65 s_ckpt_pipe[2][kWarpsPerBlock][kCkptPrefetchAhead],
    const CkptDescV65* ckpt,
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
      CkptRecordV65 rec{0ULL, 0ULL};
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
      CkptRecordV65 rec{0ULL, 0ULL};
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
    const ArenaV65& arena,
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
    const ArenaV65& arena,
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

// v6.5 Upgrade 1 (`rec_wide8 == 2`): Any-block 2-page 8-sample coalesced reduction.
// Pairs ANY 2 consecutive pages (clean, dense, or sparse — including mixed
// dense+sparse, sparse+dense, and sparse+sparse pairs) into lanes 0..7 and
// fires ONE coalesced 8-lane `mix64_dev` + `warp_xor_reduce_8` reduction with
// exact 64-bit SplitMix64 bit-equivalence vs. the scalar oracle.
__device__ __forceinline__ uint64_t rec_anyblock_wide8_reduce(
    const ArenaV65& arena,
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
#pragma unroll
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
#pragma unroll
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

// v6.5 Upgrade 2 (`ipc_zmm8 == 1`): 8-lane warp-parallel dirty 64-byte IPC
// sector hashing. Gathers all 8 words of the dirty 64-byte IPC sector across
// lanes 0..7 and executes ONE coalesced 8-lane `mix64_dev` + `warp_xor_reduce_8`
// instead of 8 serial lane-0 hashes. Exact 64-bit SplitMix64 bit-equivalence
// with the inline scalar path (`ipc_zmm8 == 0`).
__device__ __forceinline__ uint64_t ipc_dirty_sector_warp8(
    const ArenaV65& arena,
    uint64_t* const* s_dense_ptrs,
    const IpcDescV65& desc,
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
// Exact 64-bit SplitMix64 bit-equivalence with `ipc_dirty_sector_warp8`.
__device__ __forceinline__ uint64_t ipc_dirty_sector_scalar(
    const ArenaV65& arena,
    uint64_t* const* s_dense_ptrs,
    const IpcDescV65& desc,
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

// 2-stage cp.async pipelined IPC m+2 lookahead pass with `ipc_zmm8` dispatch.
// Prefetches descriptor m+2 while retiring descriptor m, hiding global latency.
__device__ __forceinline__ uint64_t ipc_m2_lookahead_pass(
    const ArenaV65& arena,
    uint64_t* const* s_dense_ptrs,
    IpcDescV65 s_ipc_pipe[2][kWarpsPerBlock],
    const IpcDescV65* ipc_descs,
    uint32_t num_ipc_descs,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t ipc_zmm8,
    uint32_t warp_id,
    uint32_t lane) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;
  if (ipc_descs == nullptr || num_ipc_descs == 0u) {
    return 0ULL;
  }

  // Prime 2-stage pipeline with m=0 and m=1 (m+2 lookahead steady state).
  prefetch_ipc_desc_async(&s_ipc_pipe[0][warp_id], &ipc_descs[0], lane);
  cp_async_commit();
  if (num_ipc_descs > 1u) {
    prefetch_ipc_desc_async(&s_ipc_pipe[1][warp_id], &ipc_descs[1], lane);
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

    const IpcDescV65 desc = s_ipc_pipe[cur_stage][warp_id];
    const uint64_t sector_xor = (ipc_zmm8 != 0u)
        ? ipc_dirty_sector_warp8(
              arena, s_dense_ptrs, desc, dense_cnt, dense_ptr_fast, lane)
        : ipc_dirty_sector_scalar(
              arena, s_dense_ptrs, desc, dense_cnt, dense_ptr_fast, lane);
    ipc_xor ^= sector_xor;

    // Issue m+2 lookahead into the just-consumed stage slot.
    if (m + 2u < num_ipc_descs) {
      prefetch_ipc_desc_async(
          &s_ipc_pipe[cur_stage][warp_id], &ipc_descs[m + 2u], lane);
      cp_async_commit();
    }
  }

  cp_async_wait<0>();
  __syncwarp(kFullMask);
  return ipc_xor;
}

// Static SMEM layout (0 SMEM bank conflicts across all arrays):
//   8,192 B (dense_ptrs) + 1,024 B (key_pipe) + 1,024 B (parent_key_pipe) +
//   2,048 B (read_keys)  +   256 B (ipc_pipe) +   512 B (ckpt_pipe)
//   = 13,056 B (12.75 KiB / CTA).
struct alignas(128) SharedStateV65 {
  uint64_t*     dense_ptrs[kMaxPages];                                // 8,192 B (1024 direct pointers)
  KeyBucket16   key_pipe[2][kWarpsPerBlock];                          // 1,024 B (2-stage async child key pipe)
  KeyBucket16   parent_key_pipe[2][kWarpsPerBlock];                   // 1,024 B (2-stage async Phase 1 parent key pipe)
  uint64_t      read_keys[kWarpsPerBlock][kBatchOps];                 // 2,048 B (64-op deferred read buffer)
  IpcDescV65    ipc_pipe[2][kWarpsPerBlock];                          //   256 B (2-stage async IPC m+2 pipe)
  CkptRecordV65 ckpt_pipe[2][kWarpsPerBlock][kCkptPrefetchAhead];     //   512 B (2-stage async 4-ahead ckpt gather)
};

static_assert(sizeof(SharedStateV65) == 13056,
              "SharedStateV65 static SMEM footprint must be 13,056 B (12.75 KiB)");

// Hoisted zero-branch transaction batch executor with Phase 1 COW parent-arena
// 2-stage cp.async lookahead (`kUseParentPrefetch`, guarded by `flags.p1_parent_pf`).
// Compile-time specialization on <kUseBatchMix, kUsePrefetch, kUseParentPrefetch>
// eliminates all mode/prefetch branches inside the 64-op inner loop.
template <bool kUseBatchMix, bool kUsePrefetch, bool kUseParentPrefetch>
__device__ __forceinline__ void execute_tx_batch(
    ArenaV65& arena,
    SharedStateV65& smem,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits) {
  constexpr uint32_t kHalfMask = 0x0000FFFFu;
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  const bool has_parent =
      (arena.parent_key_buckets != nullptr) &&
      (arena.parent_val_buckets != nullptr) &&
      (arena.parent_num_buckets > 0u);

  auto needs_sparse_fetch = [&](uint32_t idx) -> bool {
    if (idx >= n_ops) return false;
    const TxOp& o = batch_ops[idx];
    if (o.kind == static_cast<uint8_t>(OpKind::kPromote)) return false;
    if (dense_cnt == 0u) return true;
    const uint32_t pg = o.page_id & (kMaxPages - 1u);
    return resolve_dense_ptr(arena, smem.dense_ptrs, pg, dense_cnt, dense_ptr_fast) == nullptr;
  };

  bool cur_prefetched = false;
  bool cur_parent_prefetched = false;
  if constexpr (kUsePrefetch || kUseParentPrefetch) {
    const bool sparse0 = needs_sparse_fetch(0u);
    if constexpr (kUsePrefetch) {
      if (sparse0) {
        const uint32_t b0 = batch_ops[0].bucket_idx % arena.num_buckets;
        prefetch_key_bucket_async(&smem.key_pipe[0][warp_id], &arena.key_buckets[b0], lane);
        cur_prefetched = true;
      }
    }
    if constexpr (kUseParentPrefetch) {
      if (sparse0 && has_parent &&
          batch_ops[0].kind == static_cast<uint8_t>(OpKind::kRead)) {
        const uint32_t pb0 = batch_ops[0].bucket_idx % arena.parent_num_buckets;
        prefetch_key_bucket_async(
            &smem.parent_key_pipe[0][warp_id], &arena.parent_key_buckets[pb0], lane);
        cur_parent_prefetched = true;
      }
    }
    if (cur_prefetched || cur_parent_prefetched) {
      cp_async_commit();
    }
  }

  uint32_t stage = 0u;
  for (uint32_t i = 0u; i < n_ops; ++i) {
    const TxOp op       = batch_ops[i];
    const uint32_t page = op.page_id & (kMaxPages - 1u);
    const uint32_t b    = op.bucket_idx % arena.num_buckets;

    bool next_prefetched = false;
    bool next_parent_prefetched = false;
    if constexpr (kUsePrefetch || kUseParentPrefetch) {
      if (i + 1u < n_ops && needs_sparse_fetch(i + 1u)) {
        const TxOp& next_op = batch_ops[i + 1u];
        const bool raw_hazard =
            (op.kind == static_cast<uint8_t>(OpKind::kWrite) &&
             next_op.bucket_idx == op.bucket_idx) ||
            (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
             (next_op.page_id & (kMaxPages - 1u)) == page);
        if constexpr (kUsePrefetch) {
          if (!raw_hazard) {
            const uint32_t bn = next_op.bucket_idx % arena.num_buckets;
            prefetch_key_bucket_async(
                &smem.key_pipe[stage ^ 1u][warp_id], &arena.key_buckets[bn], lane);
            next_prefetched = true;
          }
        }
        if constexpr (kUseParentPrefetch) {
          // Parent COW arena is immutable during Phase 1 reads; only avoid
          // prefetching if a promotion on the same page will make next_op dense.
          const bool promote_same_page =
              (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
               (next_op.page_id & (kMaxPages - 1u)) == page);
          if (has_parent && !promote_same_page &&
              next_op.kind == static_cast<uint8_t>(OpKind::kRead)) {
            const uint32_t pbn = next_op.bucket_idx % arena.parent_num_buckets;
            prefetch_key_bucket_async(
                &smem.parent_key_pipe[stage ^ 1u][warp_id],
                &arena.parent_key_buckets[pbn], lane);
            next_parent_prefetched = true;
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
    }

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
    } else {
      // dense_cnt-gated fast-path: dense_cnt == 0 skips emeta[pg] & dense_ptrs[pg]
      // indirection and goes directly to 16-way sparse hash probing.
      uint64_t* dp = (dense_cnt != 0u)
          ? resolve_dense_ptr(arena, smem.dense_ptrs, page, dense_cnt, dense_ptr_fast)
          : nullptr;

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
        } else {
          if (lane == 0u) {
            dp[idx] = op.val;
          }
        }
        ++dense_hits;
      } else {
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

        if (op.kind == static_cast<uint8_t>(OpKind::kRead)) {
          if (hit_mask != 0u) {
            const uint32_t slot = static_cast<uint32_t>(__ffs(hit_mask) - 1);
            if (lane == 0u) {
              read_val_xor ^= arena.val_buckets[b].vals[slot];
              if constexpr (kUseBatchMix) {
                smem.read_keys[warp_id][read_count] = op.key;
              } else {
                inline_key_hash_xor ^= mix64_dev(op.key);
              }
            }
            ++read_count;
            ++sparse_hits;
          } else if (has_parent) {
            // Phase 1 COW fallback read from parent arena (uses parent_key_pipe
            // prefetched via 2-stage cp.async when flags.p1_parent_pf != 0u).
            const uint32_t pb = op.bucket_idx % arena.parent_num_buckets;
            if (!cur_parent_prefetched) {
              prefetch_key_bucket_async(
                  &smem.parent_key_pipe[stage][warp_id],
                  &arena.parent_key_buckets[pb], lane);
              cp_async_commit();
              cp_async_wait<0>();
              __syncwarp(kFullMask);
            }
            uint32_t parent_hit_mask = 0u;
            if (lane < kWays) {
              const uint64_t pk = smem.parent_key_pipe[stage][warp_id].keys[lane];
              parent_hit_mask = __ballot_sync(kHalfMask, pk == op.key);
            }
            parent_hit_mask = __shfl_sync(kFullMask, parent_hit_mask, 0);
            if (parent_hit_mask != 0u) {
              const uint32_t pslot = static_cast<uint32_t>(__ffs(parent_hit_mask) - 1);
              if (lane == 0u) {
                read_val_xor ^= arena.parent_val_buckets[pb].vals[pslot];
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
          const uint32_t target_mask = (hit_mask != 0u) ? hit_mask : empty_mask;
          if (target_mask != 0u) {
            const uint32_t slot = static_cast<uint32_t>(__ffs(target_mask) - 1);
            if (lane == 0u) {
              arena.key_buckets[b].keys[slot] = op.key;
              arena.val_buckets[b].vals[slot] = op.val;
            }
            ++sparse_hits;
          }
        }
      }
    }

    cur_prefetched        = next_prefetched;
    cur_parent_prefetched = next_parent_prefetched;
    stage ^= 1u;
  }

  if constexpr (kUsePrefetch || kUseParentPrefetch) {
    cp_async_wait<0>();
    __syncwarp(kFullMask);
  }
}

// Compile-time dispatcher helper for hoisted zero-branch execute_tx_batch.
template <bool kUseBatchMix>
__device__ __forceinline__ void dispatch_tx_batch_pf(
    bool use_prefetch,
    bool use_parent_pf,
    ArenaV65& arena,
    SharedStateV65& smem,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t& dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t warp_id,
    uint32_t lane,
    uint64_t& read_val_xor,
    uint64_t& inline_key_hash_xor,
    uint32_t& read_count,
    uint32_t& dense_hits,
    uint32_t& sparse_hits,
    uint32_t& parent_cow_hits) {
  if (use_prefetch) {
    if (use_parent_pf) {
      execute_tx_batch<kUseBatchMix, true, true>(
          arena, smem, batch_ops, n_ops, dense_cnt, dense_ptr_fast,
          warp_id, lane, read_val_xor, inline_key_hash_xor,
          read_count, dense_hits, sparse_hits, parent_cow_hits);
    } else {
      execute_tx_batch<kUseBatchMix, true, false>(
          arena, smem, batch_ops, n_ops, dense_cnt, dense_ptr_fast,
          warp_id, lane, read_val_xor, inline_key_hash_xor,
          read_count, dense_hits, sparse_hits, parent_cow_hits);
    }
  } else {
    if (use_parent_pf) {
      execute_tx_batch<kUseBatchMix, false, true>(
          arena, smem, batch_ops, n_ops, dense_cnt, dense_ptr_fast,
          warp_id, lane, read_val_xor, inline_key_hash_xor,
          read_count, dense_hits, sparse_hits, parent_cow_hits);
    } else {
      execute_tx_batch<kUseBatchMix, false, false>(
          arena, smem, batch_ops, n_ops, dense_cnt, dense_ptr_fast,
          warp_id, lane, read_val_xor, inline_key_hash_xor,
          read_count, dense_hits, sparse_hits, parent_cow_hits);
    }
  }
}

__global__ void __launch_bounds__(kThreadsPerBlock, 4)
gno_kv16_s7_megakernel(ArenaV65 arena,
                       const TxOp* __restrict__ ops,
                       const IpcDescV65* __restrict__ ipc_descs,
                       const RecoveryPagePair* __restrict__ rec_pairs,
                       const CkptDescV65* __restrict__ ckpt_descs,
                       uint32_t num_batches,
                       uint32_t ops_per_batch,
                       uint32_t ipc_per_batch,
                       LaunchFlagsV65 flags,
                       BatchResultV65* __restrict__ results) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  __shared__ SharedStateV65 smem;

  const uint32_t tid      = threadIdx.x;
  const uint32_t warp_id  = tid >> 5u;
  const uint32_t lane     = tid & 31u;
  const uint32_t batch_id = blockIdx.x * kWarpsPerBlock + warp_id;

  // Cooperative 0-conflict load of dense_ptrs[1024] into SMEM when needed.
  if (arena.dense_cnt > 0u || flags.dense_ptr_fast != 0u) {
    for (uint32_t p = tid; p < kMaxPages; p += kThreadsPerBlock) {
      smem.dense_ptrs[p] = arena.dense_ptrs[p];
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

  // Hoist dual-gated batch_read_mix, prefetch_dist & p1_parent_pf decisions once per batch.
  const bool use_batch_mix = resolve_batch_read_mix(
      flags.batch_read_mix, dense_cnt, arena.parent_dense_cnt, arena.num_buckets);
  const bool use_prefetch = (flags.prefetch_dist > 0u);
  const bool use_parent_pf =
      (flags.p1_parent_pf != 0u) &&
      (arena.parent_key_buckets != nullptr) &&
      (arena.parent_num_buckets > 0u);

  if (use_batch_mix) {
    dispatch_tx_batch_pf<true>(
        use_prefetch, use_parent_pf,
        arena, smem, batch_ops, n_ops, dense_cnt, flags.dense_ptr_fast,
        warp_id, lane, read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits);
  } else {
    dispatch_tx_batch_pf<false>(
        use_prefetch, use_parent_pf,
        arena, smem, batch_ops, n_ops, dense_cnt, flags.dense_ptr_fast,
        warp_id, lane, read_val_xor, inline_key_hash_xor,
        read_count, dense_hits, sparse_hits, parent_cow_hits);
  }

  // Finalize read_key_hash_xor: predicated tail-free 32-lane warp reduction vs inline.
  const uint64_t read_key_hash_xor = use_batch_mix
      ? commit_deferred_read_keys_predicated(smem.read_keys[warp_id], read_count, lane)
      : __shfl_sync(kFullMask, inline_key_hash_xor, 0);

  // 2-stage cp.async IPC m+2 lookahead pass with ipc_zmm8 (scalar vs 8-lane warp).
  const IpcDescV65* batch_ipc =
      (ipc_descs != nullptr && ipc_per_batch > 0u)
          ? (ipc_descs + static_cast<size_t>(batch_id) * ipc_per_batch)
          : nullptr;
  const uint64_t ipc_xor = ipc_m2_lookahead_pass(
      arena, smem.dense_ptrs, smem.ipc_pipe, batch_ipc, ipc_per_batch,
      dense_cnt, flags.dense_ptr_fast, flags.ipc_zmm8, warp_id, lane);

  // 2-stage cp.async 4-ahead sparse checkpoint gather prefetch pass (guarded by flags.ckpt_pf).
  const CkptDescV65* batch_ckpt =
      (ckpt_descs != nullptr) ? &ckpt_descs[batch_id] : nullptr;
  uint32_t ckpt_emitted = 0u;
  const uint64_t ckpt_xor = ckpt_gather_prefetch_pass(
      arena, smem.dense_ptrs, smem.ckpt_pipe, batch_ckpt,
      dense_cnt, flags.dense_ptr_fast, flags.ckpt_pf, warp_id, lane, ckpt_emitted);

  // Recovery hashing: rec_wide8 in {0=4-sample, 1=clean-block 8-sample, 2=any-block 8-sample}.
  const RecoveryPagePair* batch_rec_pair =
      (rec_pairs != nullptr) ? &rec_pairs[batch_id] : nullptr;
  uint64_t recovery_xor = 0ULL;
  if (flags.rec_wide8 == static_cast<uint32_t>(RecWide8Mode::kAnyBlock)) {
    recovery_xor = rec_anyblock_wide8_reduce(
        arena, smem.dense_ptrs, batch_ops, n_ops, batch_rec_pair,
        dense_cnt, flags.dense_ptr_fast, lane);
  } else if (flags.rec_wide8 == static_cast<uint32_t>(RecWide8Mode::kCleanBlock)) {
    recovery_xor = rec_wide8_mixed_batch_reduce(
        arena, smem.dense_ptrs, batch_ops, n_ops, batch_rec_pair,
        dense_cnt, flags.dense_ptr_fast, lane);
  } else {
    recovery_xor = mixed_page_recovery_reduce_4(
        arena, smem.dense_ptrs, batch_ops, n_ops,
        dense_cnt, flags.dense_ptr_fast, lane);
  }

  if (lane == 0u) {
    results[batch_id] = BatchResultV65{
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
        use_batch_mix ? 1u : 0u,
    };
  }
}

// Host launcher stub for GNO-KV16-S7 megakernel (kPhysicalGpuReady = false).
inline cudaError_t launch_gno_kv16_s7(const ArenaV65& arena,
                                      const TxOp* d_ops,
                                      const IpcDescV65* d_ipc_descs,
                                      const RecoveryPagePair* d_rec_pairs,
                                      const CkptDescV65* d_ckpt_descs,
                                      uint32_t num_batches,
                                      uint32_t ops_per_batch,
                                      uint32_t ipc_per_batch,
                                      const LaunchFlagsV65& flags,
                                      BatchResultV65* d_results,
                                      cudaStream_t stream = nullptr) {
  if (num_batches == 0u || ops_per_batch > kBatchOps || arena.num_buckets == 0u ||
      flags.batch_read_mix > static_cast<uint32_t>(BatchReadMixMode::kDualGate) ||
      flags.rec_wide8 > static_cast<uint32_t>(RecWide8Mode::kAnyBlock) ||
      flags.ipc_zmm8 > 1u || flags.p1_parent_pf > 1u) {
    return cudaErrorInvalidValue;
  }
  const uint32_t blocks = (num_batches + kWarpsPerBlock - 1u) / kWarpsPerBlock;
#if defined(__CUDACC__)
  gno_kv16_s7_megakernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      arena, d_ops, d_ipc_descs, d_rec_pairs, d_ckpt_descs,
      num_batches, ops_per_batch, ipc_per_batch, flags, d_results);
  return cudaGetLastError();
#else
  (void)blocks;
  (void)d_ops;
  (void)d_ipc_descs;
  (void)d_rec_pairs;
  (void)d_ckpt_descs;
  (void)ipc_per_batch;
  (void)d_results;
  (void)stream;
  return cudaErrorNotSupported;
#endif
}

}  // namespace gno::v65
