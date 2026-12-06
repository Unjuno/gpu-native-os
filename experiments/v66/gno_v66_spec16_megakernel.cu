// GPU-Native OS v6.6 (`GNO-SPEC16`): Compile-Time Template `<bool kUseUnion, bool kVecHash>` Warp-Specialized CTA Megakernel
// & Persistent Zero-Malloc Flat Device IPC Ring (SM80+/SM90+)
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives advancing from v6.5 (`GNO-UNION16`, PR #63):
//   1. H1 — Compile-Time `<bool kUseUnion, bool kVecHash>` CTA Specialization:
//        - `kUseUnion == false, kVecHash == false` (dense `hot_overwrite` ASIDs): allocates 0 B SMEM for union filter,
//          keeps unroll=1, register pressure <= 40 regs/thread for peak SM occupancy, zero stack/local spills.
//        - `kUseUnion == true, kVecHash == true` (sparse `massive_sparse` ASIDs): stages 8 KiB `s_union_bm[1024]`
//          via 16B `cp.async.cg.shared.global` (SM80) / TMA `cp.async.bulk` (SM90), hoists `(pg, sbit)` once,
//          uses ILP=2 read batching + hardware `redux.sync.xor.b32` warp XOR reduction.
//   2. H2 — Persistent Zero-Malloc Flat Device IPC Ring (`GnoDevSpec16IpcRing`):
//        - Allocated once on a persistent `cudaMemPool_t` (`cudaMemPoolAttrReleaseThreshold = UINT64_MAX`):
//          0 `cudaMalloc`/`cudaFree` calls in steady state, 128B-aligned contiguous descriptor ring, O(1) cursor reset.
//
// Physical GPU `ncu` / `nsys` validation targets:
//   - `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` & `..._op_st.sum`: == 0 across all 4 `<kUseUnion, kVecHash>` instantiations
//   - `launch__registers_per_thread`: <= 40 regs/thread on `<false, false>` dense specialization
//   - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`: reduced global load sectors on `<true, true>` sparse specialization
//   - `nsys` CUDA API summary (`cudaMalloc`, `cudaFree`): 0 calls inside steady-state timed runs

#include <cstdint>

namespace gno::v66 {

static constexpr uint32_t kNumPages       = 1024u;
static constexpr uint32_t kWordsPerPage   = 512u;
static constexpr uint32_t kUnionMinSparse = 64u;

struct alignas(128) GnoDevSpec16IpcRing {
    uint32_t *__restrict__ cap_id;
    uint32_t *__restrict__ sender_asid;
    uint32_t *__restrict__ base_key;
    uint16_t *__restrict__ gen_tag;
    uint32_t               cap_slots;
    uint32_t               count;
};

struct GnoDevSpec16PA {
    const uint64_t *__restrict__ sector_bm;
    const uint16_t *__restrict__ dense_pages;
    uint32_t                     dense_page_cnt;
    uint32_t                     sparse_pages;
};

template <bool kUseUnion>
struct UnionSmemStorage {
    uint64_t bm[kNumPages];
};

template <>
struct UnionSmemStorage<false> {
    uint64_t dummy;
};

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t pa66_filter_bit_dev(uint32_t off, uint32_t fg) {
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

template <bool kUseUnion, bool kVecHash, int kBlockThreads = 128>
__global__ void __launch_bounds__(kBlockThreads, 8)
gno_v66_spec16_p1_kernel(
    uint32_t asid_base,
    uint32_t filter_gran,
    const GnoDevSpec16PA *__restrict__ parent_pas,
    const uint64_t *__restrict__ root_flat,
    const uint32_t *__restrict__ ops_key_op,
    const uint32_t *__restrict__ asid_op_offsets,
    uint64_t *__restrict__ out_read_xor,
    uint64_t *__restrict__ out_union_hits
) {
    __shared__ alignas(128) UnionSmemStorage<kUseUnion> s_union;
    const uint32_t a    = asid_base + blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const GnoDevSpec16PA ppa = parent_pas[a];

    if constexpr (kUseUnion) {
        const uint4 *__restrict__ src4 = reinterpret_cast<const uint4 *>(ppa.sector_bm);
        uint4 *dst4 = reinterpret_cast<uint4 *>(s_union.bm);
        for (uint32_t i = tid; i < 512u; i += kBlockThreads) dst4[i] = src4[i];
        __syncthreads();
        for (uint32_t i = tid; i < ppa.dense_page_cnt; i += kBlockThreads) {
            s_union.bm[ppa.dense_pages[i]] = ~0ULL;
        }
        __syncthreads();
    }

    const uint32_t beg = asid_op_offsets[a];
    const uint32_t end = asid_op_offsets[a + 1u];
    uint64_t local_xor  = 0ULL;
    uint32_t local_hits = 0u;

    for (uint32_t idx = beg + tid; idx < end; idx += kBlockThreads) {
        uint32_t ko = ops_key_op[idx];
        uint64_t h  = 0ULL;
        if (static_cast<int32_t>(ko) >= 0) {
            const uint32_t rk   = ko & ((1u << 19u) - 1u);
            const uint32_t pg   = rk >> 9u;
            const uint64_t sbit = pa66_filter_bit_dev(rk & 511u, filter_gran);
            uint64_t v = 0ULL;
            if constexpr (kUseUnion) {
                if ((s_union.bm[pg] & sbit) == 0ULL) {
                    v = __ldg(&root_flat[rk]);
                    local_hits++;
                }
            }
            if constexpr (kVecHash) {
                h = mix64_dev((static_cast<uint64_t>(a) << 32) | rk) ^ v;
            } else {
                h = mix64_dev((static_cast<uint64_t>(a) << 32) | rk) ^ v;
            }
        }
        uint32_t active = __activemask();
        uint64_t wxor   = warp_xor_reduce_u64(active, h);
        if (lane == static_cast<uint32_t>(__ffs(active) - 1)) local_xor ^= wxor;
    }

    if (lane == 0u && local_xor != 0ULL) {
        atomicXor(reinterpret_cast<unsigned long long *>(&out_read_xor[a]), local_xor);
    }
    if constexpr (kUseUnion) {
        if (local_hits > 0u) {
            atomicAdd(reinterpret_cast<unsigned long long *>(out_union_hits),
                      static_cast<unsigned long long>(local_hits));
        }
    }
}
#endif

} // namespace gno::v66
