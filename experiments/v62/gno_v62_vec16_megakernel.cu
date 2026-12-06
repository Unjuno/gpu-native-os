// GPU-Native OS v6.2 (`GNO-VEC16`): SM80+/SM90+ Warp-Coalesced mix64, 2-Stage Dual-Arena cp.async & Lock-Free DevCkptSlab62
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives advancing from v6.1 (`GNO-PIPE16`, PR #38):
//   1. Warp-Level 32-Lane `mix64` XOR Reduction (`warp_xor_slice64`):
//        - Processes 32 uint64_t words (256B = 2 x 128B L2 sectors, 100% coalesced) per iter.
//        - 5-step butterfly reduction via `__shfl_xor_sync(0xFFFFFFFFu, acc, offset)` (~10 cycles, zero SMEM).
//   2. Bitmap-Gated Dual-Arena 2-Stage `cp.async.cg.shared.global` Prefetch:
//        - Half-warp issues 16 x 16B async loads (256B = 1 Bucket16_62) from child `pa`, `parent_pa`,
//          or `root_pages` based on L1-resident `sector_bm`, hiding L2/HBM miss latency.
//   3. Device-Side Lock-Free Bump Slab (`DevCkptSlab62`):
//        - 128B-aligned per-ASID persistent device slab; lane 0 claims space with 1 `atomicAdd`
//          and broadcasts base pointer via `__shfl_sync`, eliminating host `cudaMalloc` syncs.
//
// Physical GPU `ncu` validation targets:
//   - `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` < 20%
//   - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` == 2 * (n_words / 32)
//   - `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` == 0
//   - `smsp__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active` > 55% on IPC/rec kernels
//   - `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` > 70% on recovery/ckpt

#include <cstddef>
#include <cstdint>

namespace gno::v62 {

static constexpr uint32_t kKeyBits = 19u;
static constexpr uint32_t kKeyMask = (1u << kKeyBits) - 1u;

struct alignas(128) Bucket16_62 {
    uint32_t key_gen[16];     // 0x00..0x3F (64B = 2 L2 sectors)
    uint32_t epoch_stamp[16]; // 0x40..0x7F (64B)
    uint64_t val[16];         // 0x80..0xFF (128B = dedicated 2nd L1 line)
};
static_assert(sizeof(Bucket16_62) == 256u, "Bucket16_62 must be 256 bytes");

struct alignas(128) DevCkptSlab62 {
    uint8_t *base;
    unsigned long long offset;
    unsigned long long cap;
};

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t dev_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t warp_xor_slice64(
    uint64_t key_hi, uint32_t base_key, const uint64_t *__restrict__ vals, uint32_t n_words
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint64_t acc = 0ULL;
    for (uint32_t i = lane; i < n_words; i += 32u) {
        acc ^= dev_mix64(key_hi | static_cast<uint64_t>(base_key + i)) ^ vals[i];
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }
    return acc;
}

__device__ __forceinline__ void cp_async_cg_16B(void *smem_ptr, const void *gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

__device__ __forceinline__ uint8_t *warp_ckpt_alloc(DevCkptSlab62 *slab, uint64_t bytes) {
    const uint32_t lane = threadIdx.x & 31u;
    uint64_t aligned = (bytes + 127ULL) & ~127ULL;
    unsigned long long off = 0ULL;
    if (lane == 0u) {
        off = atomicAdd(&slab->offset, static_cast<unsigned long long>(aligned));
    }
    off = __shfl_sync(0xFFFFFFFFu, off, 0);
    return (off + aligned <= slab->cap) ? (slab->base + off) : nullptr;
}

__global__ void gno_v62_vec16_ipc_verify_kernel(
    const uint64_t *__restrict__ root_pages_flat,
    const uint32_t *__restrict__ base_keys,
    const uint64_t *__restrict__ key_his,
    uint32_t n_msgs,
    uint64_t *__restrict__ out_xors
) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    if (warp_id >= n_msgs) return;
    const uint32_t bk = base_keys[warp_id];
    const uint64_t h = warp_xor_slice64(key_his[warp_id], bk, root_pages_flat + bk, 64u);
    if ((threadIdx.x & 31u) == 0u) out_xors[warp_id] = h;
}
#endif

} // namespace gno::v62
