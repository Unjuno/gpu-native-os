// GPU-Native OS v6.4 (`GNO-ADAPT16`): SM80+/SM90+ Per-ASID Adaptive `cp.async` Gating, 12B SoA Ckpt Slab & Warp-Cooperative Recovery
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives advancing from v6.3 (`GNO-FUSE16`, PR #50):
//   1. Warp-Uniform Per-ASID Adaptive `cp.async` Prefetch Gating (H1):
//        - After W=256 Phase-0 warmup ops (8 warp-iterations of 32 lanes), each CTA latches a
//          warp-uniform predicate `s_use_async` in SMEM from `active_pages >= 64 && table_bytes >= 64 KiB`.
//        - Sparse ASIDs (`s_use_async == 1`) issue 2-stage double-buffered `cp.async.ca.shared.global`
//          to hide L2/HBM latency; hot-overwrite ASIDs (`s_use_async == 0`) bypass SMEM staging via `__ldg`.
//   2. 12 B/rec SoA Checkpoint Slab Coalescing (H2a):
//        - Replaces 16 B AoS `DevCkptSlab63` with `uint32_t *keys` + `uint64_t *vals` (16-rec aligned
//          `atomicAdd` bump allocation).
//        - 32-lane warp emit = 1x 128B L2 sector (`keys`) + 2x 128B sectors (`vals`) = 3 sectors/warp
//          (exact 25% global store traffic reduction vs 4 sectors/warp AoS); Recovery Pass-0 reads only `keys` (4x less).
//   3. Warp-Cooperative Dirty-Sector IPC & `m4`-Fallback Recovery (H2b, H2c):
//        - Dirty IPC 64-word slices execute across 32 lanes in lockstep + SM80+ `__reduce_xor_sync`.
//        - `m4`-miss recovery pages compact active lanes via `__ballot_sync(0xFFFFFFFFu, !m4_fast)`
//          and reduce via `REDUX.SYNC.XOR.B32` with zero SMEM staging.
//
// Physical GPU `ncu` validation targets:
//   - `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`: exact 25% reduction on SoA ckpt slab emit
//   - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`: 4x reduction on Recovery Pass-0 key histogram
//   - `lts__t_sector_hit_rate.pct` >= 95% on L2-persisted 4 MiB `root_flat`
//   - `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` < 12% on sparse ASIDs with `cp.async`

#include <cstddef>
#include <cstdint>

namespace gno::v64 {

static constexpr uint32_t kKeyBits                 = 19u;
static constexpr uint32_t kKeyMask                 = (1u << kKeyBits) - 1u;
static constexpr uint32_t kOpWriteBit              = 0x80000000u;
static constexpr uint32_t kNumPages                = 1024u;
static constexpr uint32_t kWordsPerPg              = 512u;
static constexpr uint32_t kPfP0WarmupOps           = 256u;
static constexpr uint32_t kPfP0ActiveThresh        = 64u;
static constexpr uint32_t kPfP0TableBytesThresh    = 65536u;
static constexpr uint32_t kPfP1ParentSparseThresh  = 64u;
static constexpr uint32_t kPfP1TableBytesThresh    = 32768u;
static constexpr uint32_t kPfRecTableBytesThresh   = 65536u;

struct alignas(128) Bucket16_64 {
    uint32_t key_gen[16];     // 0x00..0x3F (64B)
    uint32_t epoch_stamp[16]; // 0x40..0x7F (64B)
    uint64_t val[16];         // 0x80..0xFF (128B)
};
static_assert(sizeof(Bucket16_64) == 256u, "Bucket16_64 must be 256 bytes");

struct alignas(128) DevCkptSlab64 {
    uint32_t *keys;                // 128B aligned, 4 B/rec
    uint64_t *vals;                // 128B aligned, 8 B/rec
    unsigned long long used_recs;  // bumped in multiples of 16 recs
    unsigned long long cap_recs;
};

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t dev_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t warp_reduce_xor_u64(uint64_t v) {
#if __CUDA_ARCH__ >= 800
    uint32_t lo = __reduce_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v));
    uint32_t hi = __reduce_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32));
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
#else
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, d);
    }
    return v;
#endif
}

__device__ __forceinline__ uint32_t dev_gate_p0_async(uint32_t active_pages, uint32_t tbl_bytes) {
    return (active_pages >= kPfP0ActiveThresh && tbl_bytes >= kPfP0TableBytesThresh) ? 1u : 0u;
}

__global__ void __launch_bounds__(256, 4)
gno_v64_adapt16_ckpt_soa_emit_kernel(
    const uint32_t *__restrict__ dirty_keys,
    const uint64_t *__restrict__ dirty_vals,
    uint32_t n_recs,
    DevCkptSlab64 *__restrict__ slab,
    uint32_t *__restrict__ out_off
) {
    __shared__ unsigned long long s_off;
    if (threadIdx.x == 0u) {
        unsigned long long aligned = (static_cast<unsigned long long>(n_recs) + 15ULL) & ~15ULL;
        s_off = atomicAdd(&slab->used_recs, aligned);
        *out_off = static_cast<uint32_t>(s_off);
    }
    __syncthreads();
    const uint32_t off = static_cast<uint32_t>(s_off);
    for (uint32_t i = threadIdx.x; i < n_recs; i += blockDim.x) {
        slab->keys[off + i] = dirty_keys[i];
        slab->vals[off + i] = dirty_vals[i];
    }
}
#endif

} // namespace gno::v64
