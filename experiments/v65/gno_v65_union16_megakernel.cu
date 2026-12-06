// GPU-Native OS v6.5 (`GNO-UNION16`): SM80+/SM90+ CTA-SMEM 8 KiB Union Sector Filter & Warp `REDUX.SYNC.XOR.B32` Read Hashing
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives advancing from v6.4 (`GNO-ADAPT16`, PR #58):
//   1. CTA-SMEM 8 KiB Coalesced Union Sector Filter (H1):
//        - Maps `union_sector_bm[1024]` directly into `__shared__ alignas(128) uint64_t s_union_bm[1024]` (8 KiB/CTA).
//        - 128-bit (`uint4`) cooperative load copies immutable `parent_pa->sector_bm` into SMEM, marking dense parent pages `~0ULL`.
//        - Adaptive gate (`union_filter_mode=2`, `parent_sparse_pages >= 64`) skips SMEM staging on dense hot-overwrite ASIDs.
//        - Single SMEM bit-test `(s_union_bm[pg] & sbit) == 0ULL` routes untouched reads straight to `__ldg(&root_flat[rk])`.
//   2. Warp-Wide `REDUX.SYNC.XOR.B32` Execution Read Hashing (H2):
//        - Eliminates 5-stage `__shfl_xor_sync` trees (10 insts/warp) with 2 hardware `redux.sync.xor.b32` instructions on SM80+.
//
// Physical GPU `ncu` validation targets:
//   - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`: >= 25% drop on `massive_sparse` Phase-1 reads
//   - `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct`: reduced on Phase-1 read warps
//   - `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`: < 1.15x conflict-free baseline on `s_union_bm`
//   - `sm__warps_active.avg.pct_of_peak_sustained_active`: zero occupancy regression vs v6.4 (8 KiB SMEM/CTA)

#include <cstdint>

namespace gno::v65 {

static constexpr uint32_t kNumPages            = 1024u;
static constexpr uint32_t kWordsPerPage        = 512u;
static constexpr uint32_t kUnionMinSparse      = 64u;

struct GnoV65DevicePA {
    const uint64_t *__restrict__ sector_bm;
    const uint16_t *__restrict__ dense_pages;
    uint32_t                     dense_page_cnt;
    uint32_t                     sparse_pages;
};

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t pa65_filter_bit_dev(uint32_t off, uint32_t fg) {
    return (fg == 2u) ? (1ULL << (off >> 3))
         : (fg == 1u) ? (1ULL << (off >> 4))
                      : 1ULL;
}

__device__ __forceinline__ uint64_t mix64_dev(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ uint64_t warp_xor_reduce_u64(uint32_t mask, uint64_t val) {
    uint32_t lo = static_cast<uint32_t>(val);
    uint32_t hi = static_cast<uint32_t>(val >> 32);
#if __CUDA_ARCH__ >= 800
    uint32_t xlo, xhi;
    asm volatile("redux.sync.xor.b32 %0, %1, %2;" : "=r"(xlo) : "r"(lo), "r"(mask));
    asm volatile("redux.sync.xor.b32 %0, %1, %2;" : "=r"(xhi) : "r"(hi), "r"(mask));
    return (static_cast<uint64_t>(xhi) << 32) | xlo;
#else
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        lo ^= __shfl_xor_sync(mask, lo, d);
        hi ^= __shfl_xor_sync(mask, hi, d);
    }
    return (static_cast<uint64_t>(hi) << 32) | lo;
#endif
}

__global__ void __launch_bounds__(128, 8)
gno_v65_p1_union16_kernel(
    uint32_t asid_base,
    uint32_t filter_gran,
    uint8_t  union_filter_mode,
    const GnoV65DevicePA *__restrict__ parent_pas,
    const uint64_t *__restrict__ root_flat,
    const uint32_t *__restrict__ ops_key_op,
    const uint32_t *__restrict__ asid_op_offsets,
    uint64_t *__restrict__ out_read_xor,
    uint64_t *__restrict__ out_union_hits
) {
    __shared__ alignas(128) uint64_t s_union_bm[kNumPages];
    const uint32_t a    = asid_base + blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const GnoV65DevicePA ppa = parent_pas[a];
    const bool union_en = (union_filter_mode == 1u) ||
                          (union_filter_mode == 2u && ppa.sparse_pages >= kUnionMinSparse);

    if (union_en) {
        const uint4 *__restrict__ src4 = reinterpret_cast<const uint4 *>(ppa.sector_bm);
        uint4 *dst4 = reinterpret_cast<uint4 *>(s_union_bm);
        for (uint32_t i = tid; i < 512u; i += blockDim.x) dst4[i] = src4[i];
        __syncthreads();
        for (uint32_t i = tid; i < ppa.dense_page_cnt; i += blockDim.x) {
            s_union_bm[ppa.dense_pages[i]] = ~0ULL;
        }
        __syncthreads();
    }

    const uint32_t beg = asid_op_offsets[a];
    const uint32_t end = asid_op_offsets[a + 1u];
    uint64_t local_xor  = 0ULL;
    uint32_t local_hits = 0u;

    for (uint32_t idx = beg + tid; idx < end; idx += blockDim.x) {
        uint32_t ko = ops_key_op[idx];
        uint64_t h  = 0ULL;
        if (static_cast<int32_t>(ko) >= 0) {
            const uint32_t rk   = ko & ((1u << 19u) - 1u);
            const uint32_t pg   = rk >> 9u;
            const uint64_t sbit = pa65_filter_bit_dev(rk & 511u, filter_gran);
            uint64_t v = 0ULL;
            if (union_en && ((s_union_bm[pg] & sbit) == 0ULL)) {
                v = __ldg(&root_flat[rk]);
                local_hits++;
            }
            h = mix64_dev((static_cast<uint64_t>(a) << 32) | rk) ^ v;
        }
        uint32_t active = __activemask();
        uint64_t wxor   = warp_xor_reduce_u64(active, h);
        if (lane == static_cast<uint32_t>(__ffs(active) - 1)) local_xor ^= wxor;
    }

    if (lane == 0u && local_xor != 0ULL) {
        atomicXor(reinterpret_cast<unsigned long long *>(&out_read_xor[a]), local_xor);
    }
    if (local_hits > 0u) {
        atomicAdd(reinterpret_cast<unsigned long long *>(out_union_hits),
                  static_cast<unsigned long long>(local_hits));
    }
}
#endif

} // namespace gno::v65
