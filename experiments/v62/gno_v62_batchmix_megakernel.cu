// ============================================================================
// GPU-Native OS v6.2 (GNO-KV16-S4) — SM80+/SM90+ CUDA C++17 Megakernel
// ============================================================================
// Extends v6.1 (GNO-KV16-P2) double-buffered cp.async decoupled 16-way arena:
//   1. Direct L1/SMEM dense_ptrs[1024] pointer table (uint64_t*) eliminating
//      multi-level dense_bm -> emeta -> dense_pool indirection on promoted
//      hot pages (single pointer load fast-track for reads and writes).
//   2. Deferred warp-batched 64-bit mix64 XOR accumulation:
//      - read_val_xor accumulated inline during memory operations.
//      - Read keys buffered in SMEM per 64-op transaction batch and hashed in
//        coalesced 32-lane warp-parallel mix64_dev + __shfl_xor_sync at commit.
//      - 4-sample mixed-page recovery warp reduction across dense + sparse
//        pages, preserving exact 64-bit modular arithmetic (SplitMix64).
//
// Build (SM80/SM90):
//   nvcc -std=c++17 -O3 -arch=sm_80 --expt-relaxed-constexpr gno_v62_batchmix_megakernel.cu
//
// 5-Item Nsight Compute (ncu) Profiling Contract (kPhysicalGpuReady = false):
//   [1] SMEM Bank Conflicts == 0:
//       l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum == 0
//       l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum == 0
//   [2] Global Coalescing on 128B KeyBucket16 cp.async & Dense Fast-Track:
//       l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / requests <= 1.25
//   [3] Long-Scoreboard Latency Hiding (cp.async 2-stage + dense_ptrs[1024]):
//       smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct tracked
//       against v6.1 baseline on hot_overwrite & mixed_skew workloads.
//   [4] Deferred Warp-Batched mix64 ALU Amortization:
//       smsp__inst_executed_pipe_alu.sum amortized across 32-lane waves
//       (2 waves per 64-op batch) with >= 95% active lane predication.
//   [5] Occupancy & Zero Register Spills (11 KiB static SMEM / CTA):
//       sm__warps_active.avg.pct_of_peak_sustained_active >= 50.0%
//       l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum == 0
// ============================================================================

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gno::v62 {

constexpr bool kPhysicalGpuReady = false;

constexpr uint32_t kMaxPages        = 1024u;
constexpr uint32_t kPageEntries     = 256u;
constexpr uint32_t kPageMask        = kPageEntries - 1u;
constexpr uint32_t kWays            = 16u;
constexpr uint32_t kBatchOps        = 64u;
constexpr uint32_t kRecoverySamples = 4u;
constexpr uint32_t kWarpsPerBlock   = 4u;
constexpr uint32_t kThreadsPerBlock = kWarpsPerBlock * 32u;

constexpr uint64_t kEmptyKey = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint64_t kMixMul1  = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kMixMul2  = 0x94D049BB133111EBULL;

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
  uint32_t page_id;
  uint32_t dense_slot;
  uint32_t bucket_idx;
  uint8_t  kind;
  uint8_t  pad[3];
};

struct ArenaV62 {
  KeyBucket16* key_buckets;
  ValBucket16* val_buckets;
  uint64_t*    dense_pool;
  uint64_t**   dense_ptrs;
  uint32_t     num_buckets;
  uint32_t     max_dense_slots;
};

struct BatchResult {
  uint64_t read_val_xor;
  uint64_t read_key_hash_xor;
  uint64_t recovery_xor;
  uint32_t dense_hits;
  uint32_t sparse_hits;
  uint32_t read_count;
};

__device__ __forceinline__ uint64_t mix64_dev(uint64_t x) {
  x ^= x >> 30;
  x *= kMixMul1;
  x ^= x >> 27;
  x *= kMixMul2;
  x ^= x >> 31;
  return x;
}

__device__ __forceinline__ uint64_t warp_xor_reduce(uint64_t v) {
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;
  v ^= __shfl_xor_sync(kFullMask, v, 16);
  v ^= __shfl_xor_sync(kFullMask, v, 8);
  v ^= __shfl_xor_sync(kFullMask, v, 4);
  v ^= __shfl_xor_sync(kFullMask, v, 2);
  v ^= __shfl_xor_sync(kFullMask, v, 1);
  return v;
}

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

__device__ __forceinline__ void prefetch_key_bucket_async(
    KeyBucket16* smem_dst, const KeyBucket16* gmem_src, uint32_t lane) {
  if (lane < 8u) {
    auto* dst = reinterpret_cast<uint4*>(smem_dst) + lane;
    const auto* src = reinterpret_cast<const uint4*>(gmem_src) + lane;
    cp_async_16b(dst, src);
  }
}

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

__device__ __forceinline__ uint64_t mixed_page_recovery_reduce(
    const ArenaV62& arena,
    uint64_t* const* s_dense_ptrs,
    const TxOp* batch_ops,
    uint32_t n_ops,
    uint32_t lane) {
  constexpr uint32_t kHalfMask = 0x0000FFFFu;
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  const uint32_t samples = (n_ops < kRecoverySamples) ? n_ops : kRecoverySamples;
  const uint32_t stride = (samples > 0u) ? (n_ops / samples) : 1u;

  uint64_t lane_payload = 0ULL;
  for (uint32_t s = 0u; s < samples; ++s) {
    const TxOp op = batch_ops[s * stride];
    const uint32_t page = op.page_id & (kMaxPages - 1u);
    uint64_t* dp = s_dense_ptrs[page];

    uint64_t val = 0ULL;
    if (dp != nullptr) {
      if (lane == 0u) {
        val = dp[static_cast<uint32_t>(op.key) & kPageMask];
      }
      val = __shfl_sync(kFullMask, val, 0);
    } else {
      const uint32_t b = op.bucket_idx % arena.num_buckets;
      uint32_t hit_mask = 0u;
      if (lane < kWays) {
        const uint64_t k = arena.key_buckets[b].keys[lane];
        hit_mask = __ballot_sync(kHalfMask, k == op.key);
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
    if (lane == s) {
      lane_payload = op.key ^ val;
    }
  }

  const uint64_t hashed = (lane < samples) ? mix64_dev(lane_payload) : 0ULL;
  return warp_xor_reduce(hashed);
}

struct alignas(128) SharedStateV62 {
  uint64_t*   dense_ptrs[kMaxPages];
  KeyBucket16 key_pipe[2][kWarpsPerBlock];
  uint64_t    read_keys[kWarpsPerBlock][kBatchOps];
};

__global__ void __launch_bounds__(kThreadsPerBlock, 4)
gno_kv16_s4_megakernel(ArenaV62 arena,
                       const TxOp* __restrict__ ops,
                       uint32_t num_batches,
                       uint32_t ops_per_batch,
                       BatchResult* __restrict__ results) {
  constexpr uint32_t kHalfMask = 0x0000FFFFu;
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  __shared__ SharedStateV62 smem;

  const uint32_t tid      = threadIdx.x;
  const uint32_t warp_id  = tid >> 5u;
  const uint32_t lane     = tid & 31u;
  const uint32_t batch_id = blockIdx.x * kWarpsPerBlock + warp_id;

  for (uint32_t p = tid; p < kMaxPages; p += kThreadsPerBlock) {
    smem.dense_ptrs[p] = arena.dense_ptrs[p];
  }
  __syncthreads();

  if (batch_id >= num_batches) {
    return;
  }

  const uint32_t n_ops = (ops_per_batch <= kBatchOps) ? ops_per_batch : kBatchOps;
  const TxOp* batch_ops = ops + static_cast<size_t>(batch_id) * kBatchOps;

  uint64_t read_val_xor = 0ULL;
  uint32_t read_count   = 0u;
  uint32_t dense_hits   = 0u;
  uint32_t sparse_hits  = 0u;

  auto needs_sparse_fetch = [&](uint32_t idx) -> bool {
    if (idx >= n_ops) return false;
    const TxOp& o = batch_ops[idx];
    if (o.kind == static_cast<uint8_t>(OpKind::kPromote)) return false;
    return smem.dense_ptrs[o.page_id & (kMaxPages - 1u)] == nullptr;
  };

  bool cur_prefetched = needs_sparse_fetch(0u);
  if (cur_prefetched) {
    const uint32_t b0 = batch_ops[0].bucket_idx % arena.num_buckets;
    prefetch_key_bucket_async(&smem.key_pipe[0][warp_id], &arena.key_buckets[b0], lane);
    cp_async_commit();
  }

  uint32_t stage = 0u;
  for (uint32_t i = 0u; i < n_ops; ++i) {
    const TxOp op       = batch_ops[i];
    const uint32_t page = op.page_id & (kMaxPages - 1u);
    const uint32_t b    = op.bucket_idx % arena.num_buckets;

    bool next_prefetched = false;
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

    if (op.kind == static_cast<uint8_t>(OpKind::kPromote)) {
      if (lane == 0u && op.dense_slot < arena.max_dense_slots) {
        uint64_t* new_ptr =
            arena.dense_pool + static_cast<size_t>(op.dense_slot) * kPageEntries;
        smem.dense_ptrs[page]  = new_ptr;
        arena.dense_ptrs[page] = new_ptr;
      }
      __threadfence_block();
      __syncwarp(kFullMask);
    } else {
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
              smem.read_keys[warp_id][read_count] = op.key;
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

  cp_async_wait<0>();
  __syncwarp(kFullMask);

  const uint64_t read_key_hash_xor =
      commit_deferred_read_keys(smem.read_keys[warp_id], read_count, lane);
  const uint64_t recovery_xor =
      mixed_page_recovery_reduce(arena, smem.dense_ptrs, batch_ops, n_ops, lane);

  if (lane == 0u) {
    results[batch_id] = BatchResult{
        read_val_xor,
        read_key_hash_xor,
        recovery_xor,
        dense_hits,
        sparse_hits,
        read_count,
    };
  }
}

inline cudaError_t launch_gno_kv16_s4(const ArenaV62& arena,
                                      const TxOp* d_ops,
                                      uint32_t num_batches,
                                      uint32_t ops_per_batch,
                                      BatchResult* d_results,
                                      cudaStream_t stream = nullptr) {
  if (num_batches == 0u || ops_per_batch > kBatchOps || arena.num_buckets == 0u) {
    return cudaErrorInvalidValue;
  }
  const uint32_t blocks = (num_batches + kWarpsPerBlock - 1u) / kWarpsPerBlock;
  gno_kv16_s4_megakernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      arena, d_ops, num_batches, ops_per_batch, d_results);
  return cudaGetLastError();
}

}  // namespace gno::v62
