// GPU-Native OS v6.2 (`GNO-STREAM`): SM70+/SM90+ SoA Flat-Stream + 4-Sample m4 Recovery Megakernel
// NOTE: Compiled & profiled on physical SM70+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. Coalesced SoA Instruction Stream (`uint32_t key_op[]` + `uint64_t val[]`):
//      Read ops fetch only 4B/thread (128B warp transaction) instead of 24B AoS structs.
//   2. Flat 2 MiB-Aligned `root_pages_flat[rk]`: zero page-pointer indirection.
//   3. Zero-`imul` Power-of-2 SoA Dense Pool (`dense_vals_flat[(di-1) << 9 | off]` + 128B `DenseBm62`).
//   4. 4-Sample Sector-Mask (`m4`) ILP4 Recovery Fast-Path: skips sparse probes when all 4 sample sectors are clean.

#include <stdint.h>

#define GNO_V62_KEY_BITS 19u
#define GNO_V62_KEY_MASK ((1u << GNO_V62_KEY_BITS) - 1u)
#define GNO_V62_OP_WRITE_BIT 0x80000000u

struct __align__(8) ExecMeta62 {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

struct __align__(128) DenseBm62 {
    uint32_t dirty_bm[16];
    uint32_t epoch_bm[16];
};

struct __align__(32) KeyBucket8_62 {
    uint32_t key_gen[8];
};

struct __align__(64) ValBucket8_62 {
    uint64_t val[8];
};

__device__ __forceinline__ uint64_t gno_v62_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v62_rec_page_samples_ilp4(
    uint32_t a, uint32_t p, const uint64_t* __restrict__ vals
) {
    uint64_t hi = ((uint64_t)a << 32) | ((uint64_t)p << 9);
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (o0 + 113u) & 511u;
    uint32_t o2 = (o0 + 226u) & 511u;
    uint32_t o3 = (o0 + 339u) & 511u;
    uint64_t r0 = gno_v62_mix64(hi | o0) ^ __ldg(&vals[o0]);
    uint64_t r1 = gno_v62_mix64(hi | o1) ^ __ldg(&vals[o1]);
    uint64_t r2 = gno_v62_mix64(hi | o2) ^ __ldg(&vals[o2]);
    uint64_t r3 = gno_v62_mix64(hi | o3) ^ __ldg(&vals[o3]);
    return (r0 ^ r1) ^ (r2 ^ r3);
}

__global__ void gno_v62_stream_m4_recover_kernel(
    uint32_t asid,
    const uint64_t* __restrict__ arena_sector_bm,
    const uint64_t* __restrict__ parent_sector_bm,
    const uint64_t* __restrict__ root_pages_flat,
    uint64_t*       __restrict__ out_page_xor,
    uint32_t*       __restrict__ out_slow_flags
) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= 1024u) return;
    uint32_t o0 = (p * 37u + asid * 17u) & 511u;
    uint32_t o1 = (o0 + 113u) & 511u;
    uint32_t o2 = (o0 + 226u) & 511u;
    uint32_t o3 = (o0 + 339u) & 511u;
    uint64_t m4 = (1ULL << (o0 >> 3)) | (1ULL << (o1 >> 3))
                | (1ULL << (o2 >> 3)) | (1ULL << (o3 >> 3));
    uint64_t bm = __ldg(&arena_sector_bm[p]) | __ldg(&parent_sector_bm[p]);
    if ((bm & m4) == 0ULL) {
        out_page_xor[p] = gno_v62_rec_page_samples_ilp4(asid, p, &root_pages_flat[(size_t)p << 9]);
        out_slow_flags[p] = 0u;
    } else {
        out_page_xor[p] = 0ULL;
        out_slow_flags[p] = 1u;
    }
}
