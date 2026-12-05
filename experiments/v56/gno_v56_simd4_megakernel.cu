// GPU-Native OS v5.6 (`GNO-SIMD4`): SM70+ 64B-Aligned 4-Way Sub-Warp Cooperative Bucket IPC Kernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles advance over v5.5:
//   - Reorganizes `PackedKV55` into 64B-aligned `Bucket4_56` (`{key_gen[4], epoch_stamp[4], val[4]}`),
//     allowing a 4-thread sub-warp (or single thread loading uint4) to check all 4 keys in 1 coalesced
//     128-bit `LDG.E.128` transaction with zero cache-line crossings for up to 4 collisions.

#include <stdint.h>

#define GNO_V56_KEY_BITS 19u
#define GNO_V56_KEY_MASK ((1u << GNO_V56_KEY_BITS) - 1u)

struct __align__(64) Bucket4_56 {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
};

__device__ __forceinline__ uint64_t gno_v56_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

extern "C" __global__ void gno_v56_simd4_sector_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    const uint64_t*     __restrict__ sender_sector_dirty_bm,
    const Bucket4_56*   __restrict__ sender_buckets,
    uint32_t sender_gen_hi,
    uint32_t sender_bucket_mask,
    const uint64_t*     __restrict__ root_pages_flat,
    uint64_t*           __restrict__ out_lane_xor
) {
    uint32_t j = threadIdx.x;
    if (j >= 64u) return;
    uint32_t rk = base_key + j;
    uint32_t pg = rk >> 9u;
    uint32_t off = rk & 511u;
    uint64_t sector_bit = 1ULL << (off >> 3u);

    uint64_t val = __ldg(&root_pages_flat[rk]);
    if (sender_sector_dirty_bm[pg] & sector_bit) {
        uint32_t target = sender_gen_hi | rk;
        uint32_t b_idx = ((rk * 2654435761u) >> 2u) & sender_bucket_mask;
        while (true) {
            const Bucket4_56* b = &sender_buckets[b_idx];
            uint4 kvec = *reinterpret_cast<const uint4*>(b->key_gen);
            if (kvec.x == target) { val = b->val[0]; break; }
            if (kvec.y == target) { val = b->val[1]; break; }
            if (kvec.z == target) { val = b->val[2]; break; }
            if (kvec.w == target) { val = b->val[3]; break; }
            bool any_empty =
                ((kvec.x & ~GNO_V56_KEY_MASK) != sender_gen_hi) ||
                ((kvec.y & ~GNO_V56_KEY_MASK) != sender_gen_hi) ||
                ((kvec.z & ~GNO_V56_KEY_MASK) != sender_gen_hi) ||
                ((kvec.w & ~GNO_V56_KEY_MASK) != sender_gen_hi);
            if (any_empty) break;
            b_idx = (b_idx + 1u) & sender_bucket_mask;
        }
    }
    uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
    out_lane_xor[j] = gno_v56_mix64(key_hi | (uint64_t)rk) ^ val;
}
