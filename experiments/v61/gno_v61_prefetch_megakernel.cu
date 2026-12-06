// =============================================================================
// GPU-Native OS v6.1 (GNO-KV16-P2) — SM80+/SM90+ Megakernel
// =============================================================================
// Execution status: physical_gpu_ready = false (offline emission only; no
// physical GPU benchmark timings are claimed or inferred).
//
// Extends v6.0 decoupled 16-way KeyBlock16_60 (64B) / ValBlock16_60 (128B)
// arena + 4 KiB SMEM epoch_bm[1024] with:
//   1. PF_DIST-stage double-buffered cp.async.ca.shared.global lookahead
//      prefetching for Kv16CkptRec replay, V61Op transaction batches, and
//      4-sample recovery verification.
//   2. Warp-cooperative 64-bit mix64 XOR reduction (SplitMix64 modular 2^64
//      constants 0xBF58476D1CE4E5B9ULL / 0x94D049BB133111EBULL) for 64-word
//      clean-sector IPC slices (2 words/lane) and 4-sample page verification.
//
// 5-Item Nsight Compute (ncu) Profiling Contract (SM80+ / SM90+):
//   1. SMEM bank conflicts : l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum == 0
//   2. Async copy issue    : smsp__inst_executed_op_ldgsts.sum > 0 (cp.async active)
//   3. Latency hiding      : smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
//                            reduced vs. v6.0 synchronous baseline on replay/batch tiles
//   4. GMEM coalescing     : smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct >= 95%
//   5. Warp XOR reduction  : smsp__inst_executed_op_shfl.sum matches 5 shfl.xor / sector
//                            with sm__warps_active.avg.pct_of_peak_sustained_active >= 75%
// =============================================================================

#include <cstdint>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>

namespace gno_v61 {

constexpr bool     kPhysicalGpuReady    = false;
constexpr uint32_t kWarpSize            = 32u;
constexpr uint32_t kWays                = 16u;
constexpr uint32_t kEpochBmWords        = 1024u;        // 4 KiB SMEM (32,768 bits)
constexpr uint32_t kEmptyKey            = 0xFFFFFFFFu;
constexpr uint32_t PF_DIST              = 2u;           // Double-buffered stages
constexpr uint32_t kTileOps             = 32u;          // 32 x 16B = 512B / tile
constexpr uint32_t kSectorWords         = 64u;          // 64 x 8B  = 512B (2 words/lane)
constexpr uint32_t kSamplePagesPerTile  = 4u;           // 4 pages x 4 u64 = 128B / tile

// Decoupled 16-way v6.0 arena blocks (64B keys + 128B values).
struct alignas(64) KeyBlock16_60 {
    uint32_t keys[kWays];
};

struct alignas(128) ValBlock16_60 {
    uint64_t vals[kWays];
};

enum V61OpKind : uint32_t {
    OP_GET = 0u,
    OP_PUT = 1u,
    OP_DEL = 2u
};

// 16-byte aligned records for single-instruction 16B cp.async transfers.
struct alignas(16) V61Op {
    uint32_t op_kind;
    uint32_t key;
    uint64_t val;
};

struct alignas(16) Kv16CkptRec {
    uint32_t block_idx;
    uint32_t key;
    uint64_t val;
};

// 4-sample page verification record (32B = 2 x 16B cp.async chunks).
struct alignas(32) PageSample4 {
    uint64_t s[4];
};

struct GnoKv16Context {
    KeyBlock16_60*     key_arena;
    ValBlock16_60*     val_arena;
    uint32_t           num_blocks;      // Power of two
    uint64_t           epoch_salt;

    const Kv16CkptRec* ckpt;
    uint32_t           num_ckpt;

    const V61Op*       ops;
    uint32_t           num_ops;
    uint64_t*          op_out;

    const uint64_t*    ipc_sectors;     // num_sectors * 64 uint64_t words
    uint32_t           num_sectors;
    uint64_t*          sector_hashes;

    const PageSample4* recov_samples;   // num_recov_pages records
    uint32_t           num_recov_pages;
    uint64_t*          recov_digest;    // One partial XOR digest per CTA
};

static_assert(sizeof(KeyBlock16_60) == 64,  "KeyBlock16_60 must be 64B");
static_assert(sizeof(ValBlock16_60) == 128, "ValBlock16_60 must be 128B");
static_assert(sizeof(V61Op)         == 16,  "V61Op must be 16B for cp.async");
static_assert(sizeof(Kv16CkptRec)   == 16,  "Kv16CkptRec must be 16B for cp.async");
static_assert(sizeof(PageSample4)   == 32,  "PageSample4 must be 32B");
static_assert(PF_DIST               == 2u,  "Double-buffered pipeline requires PF_DIST=2");

// -----------------------------------------------------------------------------
// Ampere / Hopper cp.async Primitives (SM80+ hardware, synchronous fallback)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void cp_async_ca_16b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_src)
        : "memory"
    );
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// -----------------------------------------------------------------------------
// Exact 64-bit SplitMix64 Finalizer & Warp-Cooperative XOR Reduction
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint64_t mix64_dev(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ uint64_t warp_xor_reduce_u64(uint64_t acc) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }
    return acc;
}

__device__ __forceinline__ uint32_t hash_block_idx(uint32_t key, uint32_t block_mask) {
    uint32_t h = key * 0x9E3779B1u;
    h ^= h >> 16;
    return h & block_mask;
}

// -----------------------------------------------------------------------------
// Zero-Bank-Conflict SMEM Layout (32 banks x 4B = 128B stride)
//   - epoch_bm[1024]  : 4 KiB; lane-strided init/access -> 0 conflicts.
//   - op_stage / ckpt : consumed by two 16-lane half-warps reading [2*k] and
//                       [2*k+1] (disjoint banks + half-warp broadcast -> 0).
//   - sample_stage    : 16 consecutive uint64_t read by lanes 0..15 only ->
//                       exact 1-to-1 mapping across banks 0..31 -> 0 conflicts.
// -----------------------------------------------------------------------------
struct alignas(128) GnoV61Smem {
    uint32_t    epoch_bm[kEpochBmWords];
    V61Op       op_stage[PF_DIST][kTileOps];
    Kv16CkptRec ckpt_stage[PF_DIST][kTileOps];
    PageSample4 sample_stage[PF_DIST][kSamplePagesPerTile];
};

__device__ __forceinline__ void epoch_bm_mark(uint32_t* epoch_bm, uint32_t blk_idx) {
    const uint32_t word = (blk_idx >> 5) & (kEpochBmWords - 1u);
    const uint32_t bit  = 1u << (blk_idx & 31u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
    atomicOr_block(&epoch_bm[word], bit);
#else
    atomicOr(&epoch_bm[word], bit);
#endif
}

// Half-warp (16-lane) cooperative 16-way lookup/insert/delete on KeyBlock16_60.
__device__ __forceinline__ void halfwarp_kv16_exec(
    KeyBlock16_60* __restrict__ key_arena,
    ValBlock16_60* __restrict__ val_arena,
    uint32_t* __restrict__      epoch_bm,
    uint32_t                    blk_idx,
    const V61Op&                op,
    uint64_t*                   out_slot,
    uint32_t                    lane
) {
    const uint32_t sub     = lane & 15u;
    const uint32_t shift   = lane & 16u;
    const uint32_t hw_mask = shift ? 0xFFFF0000u : 0x0000FFFFu;

    const uint32_t k          = key_arena[blk_idx].keys[sub];
    const uint32_t hit_mask   = __ballot_sync(hw_mask, k == op.key) >> shift;
    const uint32_t empty_mask = __ballot_sync(hw_mask, k == kEmptyKey) >> shift;

    if (op.op_kind == OP_GET) {
        if (sub == 0u && out_slot != nullptr) {
            *out_slot = hit_mask ? val_arena[blk_idx].vals[__ffs(hit_mask) - 1] : 0ULL;
        }
    } else if (op.op_kind == OP_PUT) {
        if (sub == 0u) {
            if (hit_mask) {
                const int slot = __ffs(hit_mask) - 1;
                val_arena[blk_idx].vals[slot] = op.val;
                epoch_bm_mark(epoch_bm, blk_idx);
            } else if (empty_mask) {
                const int slot = __ffs(empty_mask) - 1;
                if (atomicCAS(&key_arena[blk_idx].keys[slot], kEmptyKey, op.key) == kEmptyKey) {
                    val_arena[blk_idx].vals[slot] = op.val;
                    epoch_bm_mark(epoch_bm, blk_idx);
                }
            }
            if (out_slot != nullptr) *out_slot = op.val;
        }
    } else if (op.op_kind == OP_DEL) {
        if (sub == 0u) {
            if (hit_mask) {
                const int slot = __ffs(hit_mask) - 1;
                key_arena[blk_idx].keys[slot] = kEmptyKey;
                epoch_bm_mark(epoch_bm, blk_idx);
            }
            if (out_slot != nullptr) *out_slot = hit_mask ? 1ULL : 0ULL;
        }
    }
}

// -----------------------------------------------------------------------------
// GNO-KV16-P2 Megakernel (1 warp / CTA, grid-strided across tiles & sectors)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(kWarpSize, 16)
void gno_kv16_p2_megakernel(GnoKv16Context ctx) {
    __shared__ GnoV61Smem smem;
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t hw         = lane >> 4;          // 0 or 1
    const uint32_t cta        = blockIdx.x;
    const uint32_t stride     = gridDim.x;
    const uint32_t block_mask = ctx.num_blocks - 1u;

    // Phase 0: Conflict-free 4 KiB epoch_bm initialization.
    for (uint32_t i = lane; i < kEpochBmWords; i += kWarpSize) {
        smem.epoch_bm[i] = 0u;
    }
    __syncwarp();

    // Phase 1: PF_DIST-stage cp.async Checkpoint Replay (Kv16CkptRec).
    {
        const uint32_t total_tiles = (ctx.num_ckpt + kTileOps - 1u) / kTileOps;
        const uint32_t local_tiles = (total_tiles > cta) ? ((total_tiles - 1u - cta) / stride + 1u) : 0u;
        const uint32_t prologue    = (local_tiles < PF_DIST) ? local_tiles : PF_DIST;

        auto issue_ckpt = [&](uint32_t stage, uint32_t tile_id) {
            const uint32_t idx = tile_id * kTileOps + lane;
            if (idx < ctx.num_ckpt) {
                cp_async_ca_16b(&smem.ckpt_stage[stage][lane], &ctx.ckpt[idx]);
            }
        };

        for (uint32_t p = 0u; p < prologue; ++p) {
            issue_ckpt(p, cta + p * stride);
            cp_async_commit();
        }
        for (uint32_t k = 0u; k < local_tiles; ++k) {
            const uint32_t stage  = k % PF_DIST;
            const uint32_t next_k = k + PF_DIST;
            if (next_k < local_tiles) cp_async_wait_group<PF_DIST - 1>();
            else                      cp_async_wait_group<0>();
            __syncwarp();

            const uint32_t base = (cta + k * stride) * kTileOps;
            #pragma unroll
            for (uint32_t pair = 0u; pair < kTileOps; pair += 2u) {
                const uint32_t r_idx = pair + hw;
                if (base + r_idx < ctx.num_ckpt) {
                    const Kv16CkptRec rec = smem.ckpt_stage[stage][r_idx];
                    const V61Op put_op{OP_PUT, rec.key, rec.val};
                    halfwarp_kv16_exec(ctx.key_arena, ctx.val_arena, smem.epoch_bm,
                                       rec.block_idx & block_mask, put_op, nullptr, lane);
                }
            }
            __syncwarp();
            if (next_k < local_tiles) {
                issue_ckpt(stage, cta + next_k * stride);
                cp_async_commit();
            }
        }
    }

    // Phase 2: PF_DIST-stage cp.async Transaction Batch (V61Op).
    {
        const uint32_t total_tiles = (ctx.num_ops + kTileOps - 1u) / kTileOps;
        const uint32_t local_tiles = (total_tiles > cta) ? ((total_tiles - 1u - cta) / stride + 1u) : 0u;
        const uint32_t prologue    = (local_tiles < PF_DIST) ? local_tiles : PF_DIST;

        auto issue_ops = [&](uint32_t stage, uint32_t tile_id) {
            const uint32_t idx = tile_id * kTileOps + lane;
            if (idx < ctx.num_ops) {
                cp_async_ca_16b(&smem.op_stage[stage][lane], &ctx.ops[idx]);
            }
        };

        for (uint32_t p = 0u; p < prologue; ++p) {
            issue_ops(p, cta + p * stride);
            cp_async_commit();
        }
        for (uint32_t k = 0u; k < local_tiles; ++k) {
            const uint32_t stage  = k % PF_DIST;
            const uint32_t next_k = k + PF_DIST;
            if (next_k < local_tiles) cp_async_wait_group<PF_DIST - 1>();
            else                      cp_async_wait_group<0>();
            __syncwarp();

            const uint32_t base = (cta + k * stride) * kTileOps;
            #pragma unroll
            for (uint32_t pair = 0u; pair < kTileOps; pair += 2u) {
                const uint32_t o_idx = pair + hw;
                const uint32_t g_idx = base + o_idx;
                if (g_idx < ctx.num_ops) {
                    const V61Op op  = smem.op_stage[stage][o_idx];
                    const uint32_t blk = hash_block_idx(op.key, block_mask);
                    uint64_t* out_ptr  = ctx.op_out ? &ctx.op_out[g_idx] : nullptr;
                    halfwarp_kv16_exec(ctx.key_arena, ctx.val_arena, smem.epoch_bm,
                                       blk, op, out_ptr, lane);
                }
            }
            __syncwarp();
            if (next_k < local_tiles) {
                issue_ops(stage, cta + next_k * stride);
                cp_async_commit();
            }
        }
    }

    // Phase 3: Warp-Cooperative 64-bit mix64 XOR Reduction for Clean-Sector IPC
    //          Slices (64 words = 2 coalesced uint64_t loads / lane).
    for (uint32_t s = cta; s < ctx.num_sectors; s += stride) {
        const uint64_t* sec = ctx.ipc_sectors + static_cast<size_t>(s) * kSectorWords;
        const uint64_t  w0  = __ldg(&sec[lane]);
        const uint64_t  w1  = __ldg(&sec[lane + kWarpSize]);
        const uint64_t  acc = mix64_dev(w0 ^ (ctx.epoch_salt + static_cast<uint64_t>(lane)))
                            ^ mix64_dev(w1 ^ (ctx.epoch_salt + static_cast<uint64_t>(lane + kWarpSize)));
        const uint64_t  dig = warp_xor_reduce_u64(acc);
        if (lane == 0u && ctx.sector_hashes != nullptr) {
            ctx.sector_hashes[s] = dig;
        }
    }

    // Phase 4: PF_DIST-stage cp.async 4-Sample Page Recovery Verification +
    //          Warp-Cooperative mix64 XOR Reduction (0 SMEM bank conflicts).
    {
        const uint32_t total_tiles = (ctx.num_recov_pages + kSamplePagesPerTile - 1u) / kSamplePagesPerTile;
        const uint32_t local_tiles = (total_tiles > cta) ? ((total_tiles - 1u - cta) / stride + 1u) : 0u;
        const uint32_t prologue    = (local_tiles < PF_DIST) ? local_tiles : PF_DIST;
        uint64_t       cta_digest  = 0ULL;

        auto issue_samples = [&](uint32_t stage, uint32_t tile_id) {
            // 4 pages x 32B = 128B -> 8 x 16B cp.async chunks issued by lanes 0..7.
            if (lane < (kSamplePagesPerTile * 2u)) {
                const uint32_t p    = lane >> 1;
                const uint32_t half = lane & 1u;
                const uint32_t pg   = tile_id * kSamplePagesPerTile + p;
                if (pg < ctx.num_recov_pages) {
                    cp_async_ca_16b(&smem.sample_stage[stage][p].s[half * 2u],
                                    &ctx.recov_samples[pg].s[half * 2u]);
                }
            }
        };

        for (uint32_t p = 0u; p < prologue; ++p) {
            issue_samples(p, cta + p * stride);
            cp_async_commit();
        }
        for (uint32_t k = 0u; k < local_tiles; ++k) {
            const uint32_t stage  = k % PF_DIST;
            const uint32_t next_k = k + PF_DIST;
            if (next_k < local_tiles) cp_async_wait_group<PF_DIST - 1>();
            else                      cp_async_wait_group<0>();
            __syncwarp();

            const uint32_t base_pg = (cta + k * stride) * kSamplePagesPerTile;
            uint64_t       acc     = 0ULL;
            if (lane < 16u) {
                // Lanes 0..15 read 16 contiguous uint64_t -> 32 unique 4B banks (0 conflicts).
                const uint32_t p  = lane >> 2;
                const uint32_t si = lane & 3u;
                const uint32_t pg = base_pg + p;
                if (pg < ctx.num_recov_pages) {
                    const uint64_t val = smem.sample_stage[stage][p].s[si];
                    const uint64_t tag = (static_cast<uint64_t>(pg) << 2) | static_cast<uint64_t>(si);
                    acc = mix64_dev(val ^ (ctx.epoch_salt ^ tag));
                }
            }
            cta_digest ^= warp_xor_reduce_u64(acc);

            __syncwarp();
            if (next_k < local_tiles) {
                issue_samples(stage, cta + next_k * stride);
                cp_async_commit();
            }
        }
        if (lane == 0u && ctx.recov_digest != nullptr) {
            ctx.recov_digest[cta] = cta_digest;
        }
    }
}

inline cudaError_t launch_gno_kv16_p2(
    const GnoKv16Context& ctx,
    uint32_t              grid_blocks,
    cudaStream_t          stream = nullptr
) {
    if (grid_blocks == 0u || ctx.num_blocks == 0u || (ctx.num_blocks & (ctx.num_blocks - 1u)) != 0u) {
        return cudaErrorInvalidValue;
    }
    gno_kv16_p2_megakernel<<<grid_blocks, kWarpSize, 0, stream>>>(ctx);
    return cudaGetLastError();
}

}  // namespace gno_v61
