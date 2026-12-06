// GPU-Native OS v5.7 (`GNO-FUSE`): SM70+ Fused 16B PageMeta57 + 64B SIMD4 Bucket IPC Kernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles advance over v5.6:
//   - Fuses per-page `sector_bm`, `dirty_cnt`, `epoch_cnt`, and `dense_idx_p1` into a single 16B
//     `__align__(16) PageMeta57` loaded via one `LDG.E.128` before probing `Bucket4_57`.

#include <stdint.h>

#define GNO_V57_KEY_BITS 19u
#define GNO_V57_KEY_MASK ((1u << GNO_V57_KEY_BITS) - 1u)

struct __align__(16) PageMeta57 {
    uint64_t sector_bm;
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

struct __align__(64) Bucket4_57 {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
};

__device__ __forceinline__ uint64_t gno_v57_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

extern "C" __global__ void gno_v57_fused_simd4_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    const PageMeta57*   __restrict__ sender_pmeta,
    const Bucket4_57*   __restrict__ sender_buckets,
    const uint64_t*     __restrict__ sender_dense_vals_flat,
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
    PageMeta57 pm = sender_pmeta[pg];

    uint64_t val;
    if (pm.dense_idx_p1 != 0u) {
        val = __ldg(&sender_dense_vals_flat[((uint32_t)(pm.dense_idx_p1 - 1u) << 9u) | off]);
    } else {
        val = __ldg(&root_pages_flat[rk]);
        if (pm.sector_bm & (1ULL << (off >> 3u))) {
            uint32_t target = sender_gen_hi | rk;
            uint32_t b_idx = ((rk * 2654435761u) >> 2u) & sender_bucket_mask;
            while (true) {
                const Bucket4_57* b = &sender_buckets[b_idx];
                uint4 kvec = *reinterpret_cast<const uint4*>(b->key_gen);
                if (kvec.x == target) { val = b->val[0]; break; }
                if (kvec.y == target) { val = b->val[1]; break; }
                if (kvec.z == target) { val = b->val[2]; break; }
                if (kvec.w == target) { val = b->val[3]; break; }
                bool any_empty =
                    ((kvec.x & ~GNO_V57_KEY_MASK) != sender_gen_hi) ||
                    ((kvec.y & ~GNO_V57_KEY_MASK) != sender_gen_hi) ||
                    ((kvec.z & ~GNO_V57_KEY_MASK) != sender_gen_hi) ||
                    ((kvec.w & ~GNO_V57_KEY_MASK) != sender_gen_hi);
                if (any_empty) break;
                b_idx = (b_idx + 1u) & sender_bucket_mask;
            }
        }
    }
    uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
    out_lane_xor[j] = gno_v57_mix64(key_hi | (uint64_t)rk) ^ val;
}
