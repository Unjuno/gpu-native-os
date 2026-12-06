// GPU-Native OS v5.5 (`GNO-BATCH`): SM70+ Unified Single-LDG.E.128 `key_gen` PackedKV & 64B Sector IPC Kernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles advance over v5.4:
//   - Packs 13-bit generation tag + 19-bit raw_key into `PackedKV55.key_gen`, eliminating the separate
//     `sender_stamp[]` global memory array. Every hash-table probe issues a single 128-bit coalesced
//     load (`LDG.E.128`) for `{key_gen, epoch_stamp, val}`.

#include <stdint.h>

#define GNO_V55_KEY_BITS 19u
#define GNO_V55_KEY_MASK ((1u << GNO_V55_KEY_BITS) - 1u)

struct __align__(16) PackedKV55 {
    uint32_t key_gen;
    uint32_t epoch_stamp;
    uint64_t val;
};

__device__ __forceinline__ uint64_t gno_v55_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

extern "C" __global__ void gno_v55_unified_sector_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    const uint64_t*     __restrict__ sender_sector_dirty_bm,
    const PackedKV55*   __restrict__ sender_kv,
    uint32_t sender_gen_hi,
    uint32_t sender_mask,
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
        uint32_t slot = (rk * 2654435761u) & sender_mask;
        while (true) {
            PackedKV55 e = sender_kv[slot];
            if (e.key_gen == target) {
                val = e.val;
                break;
            }
            if ((e.key_gen & ~GNO_V55_KEY_MASK) != sender_gen_hi) {
                break;
            }
            slot = (slot + 1u) & sender_mask;
        }
    }
    uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
    out_lane_xor[j] = gno_v55_mix64(key_hi | (uint64_t)rk) ^ val;
}
