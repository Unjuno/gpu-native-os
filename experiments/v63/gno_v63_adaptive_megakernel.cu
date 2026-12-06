// ============================================================================
// GPU-Native OS v6.3 (GNO-KV16-S5) — SM80+/SM90+ CUDA C++17 Megakernel
// ============================================================================
// Extends v6.2 (GNO-KV16-S4) batchmix megakernel with four architectural upgrades:
//   1. Adaptive density-gated deferred warp-batched read-key mix64
//      (`batch_read_mix` in {0=off, 1=always, 2=adaptive}):
//      - Mode 0 (off): inline scalar mix64_dev per read (no SMEM key buffer).
//      - Mode 1 (always): buffer read keys in SMEM and hash in 32-lane
//        warp-parallel waves + __shfl_xor_sync butterfly reduction at commit.
//      - Mode 2 (adaptive): dynamically enables deferred 32-lane warp mix64
//        ONLY when dense_cnt == 0 && parent_dense_cnt == 0, bypassing SMEM
//        key buffering on L1/SMEM-resident dense pages.
//   2. `rec_wide8` (`rec_2pages_8sample` warp-coalesced 8-sample recovery):
//      - Pairs 2 clean/dense pages (8 samples: 4 per page across lanes 0..7)
//        per warp-level mix64_dev + __shfl_xor_sync reduction.
//      - Batches 8 (key, val) tuples across mixed (dense + sparse) pages in
//        warp lanes 0..7 before single-wave mix64_dev + XOR reduction,
//        preserving exact 64-bit bit-equivalence with the scalar oracle.
//   3. `dense_cnt`-gated write/read fast-path & hoisted zero-branch exec:
//      - When dense_cnt == 0, skips dense_ptrs[pg] and emeta[pg] indirection
//        before 16-way sparse hash probing.
//      - Template-specialized execute_tx_batch<kBatchMix, kPrefetch> hoists
//        batch_read_mix and prefetch_dist branches out of the 64-op hot loop.
//   4. Retained v6.2/v6.1 primitives:
//      - Direct L1/SMEM dense_ptrs[1024] pointer table (0 SMEM bank conflicts).
//      - 2-stage cp.async pipelining for 128B KeyBucket16 & IPC m+2 lookahead.
//
// Build (SM80/SM90):
//   nvcc -std=c++17 -O3 -arch=sm_80 --expt-relaxed-constexpr gno_v63_adaptive_megakernel.cu
//   nvcc -std=c++17 -O3 -arch=sm_90 --expt-relaxed-constexpr gno_v63_adaptive_megakernel.cu
//
// 5-Item Nsight Compute (ncu) Profiling Contract (kPhysicalGpuReady = false):
//   [1] SMEM Bank Conflicts == 0 (dense_ptrs[1024], key_pipe, read_keys, ipc_pipe):
//       l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum == 0
//       l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum == 0
//   [2] Global Coalescing on 128B KeyBucket16 cp.async, IPC m+2 & Dense Fast-Path:
//       l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / requests <= 1.25
//   [3] Long-Scoreboard Latency Hiding (cp.async 2-stage + hoisted zero-branch
//       + dense_cnt==0 emeta bypass):
//       smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct tracked
//       against v6.2 baseline on sparse_random, hot_overwrite & mixed_skew.
//   [4] Adaptive Deferred mix64 & rec_wide8 Warp ALU Amortization:
//       smsp__inst_executed_pipe_alu.sum amortized across 32-lane waves
//       (batch_read_mix=2) and 8-lane recovery waves (rec_wide8=1) with
//       exact 64-bit SplitMix64 XOR equivalence vs. scalar oracle.
//   [5] Occupancy & Zero Register Spills (~11.25 KiB static SMEM / CTA):
//       sm__warps_active.avg.pct_of_peak_sustained_active >= 50.0%
//       l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum == 0
// ============================================================================

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gno::v63 {

// Physical GPU validation gate (strictly false until ncu contract passes on HW).
constexpr bool kPhysicalGpuReady = false;

constexpr uint32_t kMaxPages               = 1024u;  // GNO_V63_NUM_PAGES
constexpr uint32_t kPageEntries            = 512u;   // GNO_V63_WORDS_PER_PAGE (4 KiB)
constexpr uint32_t kPageMask               = kPageEntries - 1u;
constexpr uint32_t kWays                   = 16u;    // 16-way decoupled arena bucket
constexpr uint32_t kBatchOps               = 64u;    // GNO_V63_TX_BATCH
constexpr uint32_t kRecoverySamplesPerPage = 4u;     // 4 samples / page (v6.2)
constexpr uint32_t kRecoveryWide8Samples   = 8u;     // 2 pages x 4 samples (v6.3)
constexpr uint32_t kMaxDensePool           = 64u;    // GNO_V63_MAX_DENSE_POOL
constexpr uint32_t kWarpsPerBlock          = 4u;     // 128 threads / CTA
constexpr uint32_t kThreadsPerBlock        = kWarpsPerBlock * 32u;

constexpr uint32_t kEmetaSparseSentinel    = 0xFFFFFFFFu;
constexpr uint64_t kEmptyKey               = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint64_t kMixMul1                = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kMixMul2                = 0x94D049BB133111EBULL;

// Matches GNO_V63_BATCHMIX_* in kernel_abi_v63.h.
enum class BatchReadMixMode : uint32_t {
  kOff      = 0u,  // Inline mix64_dev on every read
  kAlways   = 1u,  // Always defer read keys to 32-lane warp mix64_dev
  kAdaptive = 2u,  // Defer only when dense_cnt == 0 && parent_dense_cnt == 0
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

// 32B-aligned IPC descriptor (mirrors GnoV63IpcDesc, 2 x 16B cp.async transfers).
struct alignas(16) IpcDescV63 {
  uint32_t cap_id;
  uint32_t sender_asid;
  uint32_t base_key;
  uint32_t slice_words;
  uint32_t gen_tag;
  uint32_t page_id;
  uint32_t bucket_idx;
  uint32_t pad;
};

static_assert(sizeof(IpcDescV63) == 32, "IpcDescV63 must be 32B (2 x 16B cp.async)");

// Recovery page-pair descriptor for rec_wide8 clean-block 2-page pairing.
struct alignas(16) RecoveryPagePair {
  uint32_t page0;
  uint32_t page1;
  uint32_t bucket0;
  uint32_t bucket1;
  uint64_t key_base0;
  uint64_t key_base1;
};

// Runtime dispatch flags mirroring GnoV63Config in kernel_abi_v63.h.
struct LaunchFlagsV63 {
  uint32_t batch_read_mix;  // 0=off, 1=always, 2=adaptive (dense_cnt == 0)
  uint32_t dense_ptr_fast;  // 0=emeta indirection, 1=dense_cnt-gated dense_ptrs[pg]
  uint32_t rec_wide8;       // 0=4-sample recovery, 1=8-sample 2-page/batched recovery
  uint32_t prefetch_dist;   // 0=off, >0=2-stage cp.async lookahead
};

struct ArenaV63 {
  KeyBucket16* key_buckets;       // Decoupled sparse key array
  ValBucket16* val_buckets;       // Decoupled sparse value array
  uint64_t*    dense_pool;        // Backing pool for promoted dense pages
  uint64_t**   dense_ptrs;        // [kMaxPages] direct pointer table (nullptr => sparse)
  uint32_t*    emeta;             // [kMaxPages] dense slot metadata (kEmetaSparseSentinel => sparse)
  uint32_t     dense_cnt;         // Current promoted dense page count in this ASID
  uint32_t     parent_dense_cnt;  // Parent ASID promoted dense page count (COW gating)
  uint32_t     num_buckets;
  uint32_t     max_dense_slots;
};

struct BatchResultV63 {
  uint64_t read_val_xor;       // Inline XOR of all read values
  uint64_t read_key_hash_xor;  // Inline or adaptive deferred warp-batched XOR of mix64(read_key)
  uint64_t ipc_xor;            // IPC m+2 lookahead XOR digest
  uint64_t recovery_xor;       // rec_wide8 or 4-sample recovery XOR digest
  uint32_t dense_hits;
  uint32_t sparse_hits;
  uint32_t read_count;
  uint32_t adaptive_deferred;  // 1 if deferred warp mix64 was active for this batch, else 0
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

// 8-lane sub-warp XOR reduction (lanes 0..7) for rec_wide8 8-sample waves.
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

// Coalesced 128B KeyBucket16 async prefetch: 8 lanes x 16B = 128B (0 conflicts).
__device__ __forceinline__ void prefetch_key_bucket_async(
    KeyBucket16* smem_dst, const KeyBucket16* gmem_src, uint32_t lane) {
  if (lane < 8u) {
    auto* dst = reinterpret_cast<uint4*>(smem_dst) + lane;
    const auto* src = reinterpret_cast<const uint4*>(gmem_src) + lane;
    cp_async_16b(dst, src);
  }
}

// Coalesced 32B IpcDescV63 async prefetch: 2 lanes x 16B = 32B (0 conflicts).
__device__ __forceinline__ void prefetch_ipc_desc_async(
    IpcDescV63* smem_dst, const IpcDescV63* gmem_src, uint32_t lane) {
  if (lane < 2u) {
    auto* dst = reinterpret_cast<uint4*>(smem_dst) + lane;
    const auto* src = reinterpret_cast<const uint4*>(gmem_src) + lane;
    cp_async_16b(dst, src);
  }
}

// Resolve whether deferred 32-lane warp mix64 is enabled for this batch.
__device__ __forceinline__ bool resolve_batch_read_mix(
    uint32_t batch_read_mix_mode,
    uint32_t dense_cnt,
    uint32_t parent_dense_cnt) {
  if (batch_read_mix_mode == static_cast<uint32_t>(BatchReadMixMode::kAlways)) {
    return true;
  }
  if (batch_read_mix_mode == static_cast<uint32_t>(BatchReadMixMode::kAdaptive)) {
    return (dense_cnt == 0u) && (parent_dense_cnt == 0u);
  }
  return false;
}

// Resolve dense page pointer with dense_cnt-gated fast-path.
// When dense_cnt == 0, skips both dense_ptrs[page] and emeta[page] indirection.
__device__ __forceinline__ uint64_t* resolve_dense_ptr(
    const ArenaV63& arena,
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

// Mechanism 1: Deferred 32-lane warp-batched 64-bit mix64 XOR accumulation.
__device__ __forceinline__ uint64_t commit_deferred_read_keys(
    const uint64_t* s_read_keys, uint32_t read_count, uint32_t lane) {
  uint64_t acc = 0ULL;
#pragma unroll
  for (uint32_t wave = 0u; wave < 2u; ++wave) {
    const uint32_t idx = (wave << 5u) | lane;
    if (idx < read_count) {
      acc ^= mix64_dev(s_read_keys[idx]);
    }
  }
  return warp_xor_reduce(acc);
}

// Helper: lookup a single (page, bucket, key) value across dense or sparse arena.
__device__ __forceinline__ uint64_t warp_lookup_value(
    const ArenaV63& arena,
    uint64_t* const* s_dense_ptrs,
    uint32_t page,
    uint32_t bucket_idx,
    uint64_t key,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
    uint32_t lane) {
  constexpr uint32_t kHalfMask = 0x0000FFFFu;
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  uint64_t* dp = resolve_dense_ptr(arena, s_dense_ptrs, page, dense_cnt, dense_ptr_fast);
  uint64_t val = 0ULL;
  if (dp != nullptr) {
    if (lane == 0u) {
      val = dp[static_cast<uint32_t>(key) & kPageMask];
    }
    val = __shfl_sync(kFullMask, val, 0);
  } else {
    const uint32_t b = bucket_idx % arena.num_buckets;
    uint32_t hit_mask = 0u;
    if (lane < kWays) {
      const uint64_t k = arena.key_buckets[b].keys[lane];
      hit_mask = __ballot_sync(kHalfMask, k == key);
    }
    hit_mask = __shfl_sync(kFullMask, hit_mask, 0);
    if (hit_mask != 0u) {
      const uint32_t slot = static_cast<uint32_t>(__ffs(hit_mask) - 1);
      if (lane == 0u) {
        val = arena.val_buckets[b].vals[slot];
      }
      val = __shfl_sync(kFullMask, val, 0);
    }
  }
  return val;
}

// Mechanism 2a: v6.2-compatible 4-sample recovery warp reduction (rec_wide8 == 0).
__device__ __forceinline__ uint64_t mixed_page_recovery_reduce_4(
    const ArenaV63& arena,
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

// Mechanism 2b: v6.3 `rec_wide8` clean-block 2-page pairing (8 samples / wave).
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

// Mechanism 2c: v6.3 `rec_wide8` mixed-page 8-tuple batched recovery reduction.
// Batches 8 (key, val) tuples across mixed dense/sparse pages into lanes 0..7
// before a single warp-coalesced mix64_dev + __shfl_xor_sync XOR reduction,
// preserving exact 64-bit bit-equivalence with the scalar oracle.
__device__ __forceinline__ uint64_t rec_wide8_mixed_batch_reduce(
    const ArenaV63& arena,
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

  // General mixed-page path: batch up to 8 (key, val) tuples across pages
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

// Mechanism 4: 2-stage cp.async pipelined IPC m+2 lookahead pass.
// Prefetches descriptor m+2 while retiring descriptor m, hiding global latency.
__device__ __forceinline__ uint64_t ipc_m2_lookahead_pass(
    const ArenaV63& arena,
    uint64_t* const* s_dense_ptrs,
    IpcDescV63 s_ipc_pipe[2][kWarpsPerBlock],
    const IpcDescV63* ipc_descs,
    uint32_t num_ipc_descs,
    uint32_t dense_cnt,
    uint32_t dense_ptr_fast,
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

    const IpcDescV63 desc = s_ipc_pipe[cur_stage][warp_id];
    const uint32_t page = desc.page_id & (kMaxPages - 1u);
    const uint64_t key = static_cast<uint64_t>(desc.base_key);
    const uint64_t val = warp_lookup_value(
        arena, s_dense_ptrs, page, desc.bucket_idx, key,
        dense_cnt, dense_ptr_fast, lane);
    if (lane == 0u) {
      ipc_xor ^= mix64_dev(val ^ static_cast<uint64_t>(desc.gen_tag));
    }

    // Issue m+2 lookahead into the just-consumed stage slot.
    if (m + 2u < num_ipc_descs) {
      prefetch_ipc_desc_async(
          &s_ipc_pipe[cur_stage][warp_id], &ipc_descs[m + 2u], lane);
      cp_async_commit();
    }
  }

  cp_async_wait<0>();
  __syncwarp(kFullMask);
  return __shfl_sync(kFullMask, ipc_xor, 0);
}

// Static SMEM layout: 8 KiB + 1 KiB + 2 KiB + 256 B = 11,520 B / CTA (0 bank conflicts).
struct alignas(128) SharedStateV63 {
  uint64_t*   dense_ptrs[kMaxPages];                  // 8,192 B (1024 direct pointers)
  KeyBucket16 key_pipe[2][kWarpsPerBlock];            // 1,024 B (2-stage async key pipe)
  uint64_t    read_keys[kWarpsPerBlock][kBatchOps];   // 2,048 B (64-op deferred read buffer)
  IpcDescV63  ipc_pipe[2][kWarpsPerBlock];            //   256 B (2-stage async IPC m+2 pipe)
};

// Mechanism 3: Hoisted zero-branch transaction batch executor.
// Compile-time specialization on <kUseBatchMix, kUsePrefetch> eliminates all
// mode/prefetch branches inside the 64-op inner loop.
template <bool kUseBatchMix, bool kUsePrefetch>
__device__ __forceinline__ void execute_tx_batch(
    ArenaV63& arena,
    SharedStateV63& smem,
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
    uint32_t& sparse_hits) {
  constexpr uint32_t kHalfMask = 0x0000FFFFu;
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  auto needs_sparse_fetch = [&](uint32_t idx) -> bool {
    if (idx >= n_ops) return false;
    const TxOp& o = batch_ops[idx];
    if (o.kind == static_cast<uint8_t>(OpKind::kPromote)) return false;
    if (dense_cnt == 0u) return true;
    const uint32_t pg = o.page_id & (kMaxPages - 1u);
    return resolve_dense_ptr(arena, smem.dense_ptrs, pg, dense_cnt, dense_ptr_fast) == nullptr;
  };

  bool cur_prefetched = false;
  if constexpr (kUsePrefetch) {
    cur_prefetched = needs_sparse_fetch(0u);
    if (cur_prefetched) {
      const uint32_t b0 = batch_ops[0].bucket_idx % arena.num_buckets;
      prefetch_key_bucket_async(&smem.key_pipe[0][warp_id], &arena.key_buckets[b0], lane);
      cp_async_commit();
    }
  }

  uint32_t stage = 0u;
  for (uint32_t i = 0u; i < n_ops; ++i) {
    const TxOp op       = batch_ops[i];
    const uint32_t page = op.page_id & (kMaxPages - 1u);
    const uint32_t b    = op.bucket_idx % arena.num_buckets;

    bool next_prefetched = false;
    if constexpr (kUsePrefetch) {
      if (i + 1u < n_ops && needs_sparse_fetch(i + 1u)) {
        const TxOp& next_op = batch_ops[i + 1u];
        const bool raw_hazard =
            (op.kind == static_cast<uint8_t>(OpKind::kWrite) &&
             next_op.bucket_idx == op.bucket_idx) ||
            (op.kind == static_cast<uint8_t>(OpKind::kPromote) &&
             (next_op.page_id & (kMaxPages - 1u)) == page);
        if (!raw_hazard) {
          const uint32_t bn = next_op.bucket_idx % arena.num_buckets;
          prefetch_key_bucket_async(
              &smem.key_pipe[stage ^ 1u][warp_id], &arena.key_buckets[bn], lane);
          cp_async_commit();
          next_prefetched = true;
        }
      }

      if (cur_prefetched) {
        if (next_prefetched) {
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

    cur_prefetched = next_prefetched;
    stage ^= 1u;
  }

  if constexpr (kUsePrefetch) {
    cp_async_wait<0>();
    __syncwarp(kFullMask);
  }
}

__global__ void __launch_bounds__(kThreadsPerBlock, 4)
gno_kv16_s5_megakernel(ArenaV63 arena,
                       const TxOp* __restrict__ ops,
                       const IpcDescV63* __restrict__ ipc_descs,
                       const RecoveryPagePair* __restrict__ rec_pairs,
                       uint32_t num_batches,
                       uint32_t ops_per_batch,
                       uint32_t ipc_per_batch,
                       LaunchFlagsV63 flags,
                       BatchResultV63* __restrict__ results) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  __shared__ SharedStateV63 smem;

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

  uint32_t dense_cnt          = arena.dense_cnt;
  uint64_t read_val_xor       = 0ULL;
  uint64_t inline_key_hash_xor = 0ULL;
  uint32_t read_count         = 0u;
  uint32_t dense_hits         = 0u;
  uint32_t sparse_hits        = 0u;

  // Hoist adaptive batch_read_mix & prefetch_dist decisions once per batch.
  const bool use_batch_mix = resolve_batch_read_mix(
      flags.batch_read_mix, dense_cnt, arena.parent_dense_cnt);
  const bool use_prefetch = (flags.prefetch_dist > 0u);

  if (use_batch_mix) {
    if (use_prefetch) {
      execute_tx_batch<true, true>(
          arena, smem, batch_ops, n_ops, dense_cnt, flags.dense_ptr_fast,
          warp_id, lane, read_val_xor, inline_key_hash_xor,
          read_count, dense_hits, sparse_hits);
    } else {
      execute_tx_batch<true, false>(
          arena, smem, batch_ops, n_ops, dense_cnt, flags.dense_ptr_fast,
          warp_id, lane, read_val_xor, inline_key_hash_xor,
          read_count, dense_hits, sparse_hits);
    }
  } else {
    if (use_prefetch) {
      execute_tx_batch<false, true>(
          arena, smem, batch_ops, n_ops, dense_cnt, flags.dense_ptr_fast,
          warp_id, lane, read_val_xor, inline_key_hash_xor,
          read_count, dense_hits, sparse_hits);
    } else {
      execute_tx_batch<false, false>(
          arena, smem, batch_ops, n_ops, dense_cnt, flags.dense_ptr_fast,
          warp_id, lane, read_val_xor, inline_key_hash_xor,
          read_count, dense_hits, sparse_hits);
    }
  }

  // Finalize read_key_hash_xor: deferred 32-lane warp reduction vs inline.
  const uint64_t read_key_hash_xor = use_batch_mix
      ? commit_deferred_read_keys(smem.read_keys[warp_id], read_count, lane)
      : __shfl_sync(kFullMask, inline_key_hash_xor, 0);

  // 2-stage cp.async IPC m+2 lookahead pass (optional per-batch IPC descriptors).
  const IpcDescV63* batch_ipc =
      (ipc_descs != nullptr && ipc_per_batch > 0u)
          ? (ipc_descs + static_cast<size_t>(batch_id) * ipc_per_batch)
          : nullptr;
  const uint64_t ipc_xor = ipc_m2_lookahead_pass(
      arena, smem.dense_ptrs, smem.ipc_pipe, batch_ipc, ipc_per_batch,
      dense_cnt, flags.dense_ptr_fast, warp_id, lane);

  // Recovery hashing: rec_wide8 (8-sample 2-page/batched) vs 4-sample fallback.
  const RecoveryPagePair* batch_rec_pair =
      (rec_pairs != nullptr) ? &rec_pairs[batch_id] : nullptr;
  const uint64_t recovery_xor = (flags.rec_wide8 != 0u)
      ? rec_wide8_mixed_batch_reduce(
            arena, smem.dense_ptrs, batch_ops, n_ops, batch_rec_pair,
            dense_cnt, flags.dense_ptr_fast, lane)
      : mixed_page_recovery_reduce_4(
            arena, smem.dense_ptrs, batch_ops, n_ops,
            dense_cnt, flags.dense_ptr_fast, lane);

  if (lane == 0u) {
    results[batch_id] = BatchResultV63{
        read_val_xor,
        read_key_hash_xor,
        ipc_xor,
        recovery_xor,
        dense_hits,
        sparse_hits,
        read_count,
        use_batch_mix ? 1u : 0u,
    };
  }
}

// Host launcher stub for GNO-KV16-S5 megakernel (kPhysicalGpuReady = false).
inline cudaError_t launch_gno_kv16_s5(const ArenaV63& arena,
                                      const TxOp* d_ops,
                                      const IpcDescV63* d_ipc_descs,
                                      const RecoveryPagePair* d_rec_pairs,
                                      uint32_t num_batches,
                                      uint32_t ops_per_batch,
                                      uint32_t ipc_per_batch,
                                      const LaunchFlagsV63& flags,
                                      BatchResultV63* d_results,
                                      cudaStream_t stream = nullptr) {
  if (num_batches == 0u || ops_per_batch > kBatchOps || arena.num_buckets == 0u ||
      flags.batch_read_mix > static_cast<uint32_t>(BatchReadMixMode::kAdaptive)) {
    return cudaErrorInvalidValue;
  }
  const uint32_t blocks = (num_batches + kWarpsPerBlock - 1u) / kWarpsPerBlock;
  gno_kv16_s5_megakernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      arena, d_ops, d_ipc_descs, d_rec_pairs,
      num_batches, ops_per_batch, ipc_per_batch, flags, d_results);
  return cudaGetLastError();
}

}  // namespace gno::v63
