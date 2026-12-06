// GPU-Native OS v6.1 (`GNO-DIRECT`): SM70+/SM90+ Zero-imul SoA Dense Pool + 8-Lane Sub-Warp Cooperative Megakernel
// NOTE: Compiled & profiled on physical SM70+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. Zero-`imul` Power-of-2 SoA Dense Pool (`dense_vals_flat[(di-1) << 9 | off]` + 128B `DenseBm61`).
//   2. `epoch_bm ⊆ dirty_bm` Single-Check Read-Before-Atomic Dense Write Marking:
//      Skips both L2 `atomicOr` on `epoch_bm` and `dirty_bm` checks on repeated hot overwrites.
//   3. 32B Single-L2-Sector `KeyBucket8_61` + 8-Lane Sub-Warp Cooperative Probing (`__ballot_sync`).
//   4. Warp-Aggregated Undo Allocation (`gno_v61_warp_alloc_undo`): 1 leader `atomicAdd` per warp.

#include <stdint.h>

#define GNO_V61_KEY_BITS 19u
#define GNO_V61_KEY_MASK ((1u << GNO_V61_KEY_BITS) - 1u)

struct __align__(8) ExecMeta61 {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

struct __align__(128) DenseBm61 {
    uint32_t dirty_bm[16]; // 64 B (512 bits)
    uint32_t epoch_bm[16]; // 64 B (512 bits)
};

struct __align__(32) KeyBucket8_61 {
    uint32_t key_gen[8];
};

struct __align__(64) ValBucket8_61 {
    uint64_t val[8];
};

__device__ __forceinline__ uint64_t gno_v61_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Single-branch `epoch_bm ⊆ dirty_bm` dense write marker (read-before-atomic)
__device__ __forceinline__ void gno_v61_mark_dense_write(
    DenseBm61* __restrict__ dense_bms,
    uint32_t dense_idx,
    uint32_t off
) {
    uint32_t w32 = off >> 5u;
    uint32_t bit = 1u << (off & 31u);
    if (dense_bms[dense_idx].epoch_bm[w32] & bit) return;
    atomicOr(&dense_bms[dense_idx].epoch_bm[w32], bit);
    if (!(dense_bms[dense_idx].dirty_bm[w32] & bit)) {
        atomicOr(&dense_bms[dense_idx].dirty_bm[w32], bit);
    }
}

template <bool QUAD>
__device__ __forceinline__ bool gno_v61_probe_bucket8_subwarp(
    const KeyBucket8_61* __restrict__ key_buckets,
    const ValBucket8_61* __restrict__ val_buckets,
    uint32_t rk,
    uint32_t gen_hi,
    uint32_t b_mask,
    uint64_t& out_val
) {
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t sub_lane  = lane & 7u;
    const uint32_t sub_shift = (lane >> 3u) << 3u;
    const uint32_t sub_mask  = 0xFFu << sub_shift;

    uint32_t target = gen_hi | rk;
    uint32_t b_idx  = ((rk * 2654435761u) >> 3u) & b_mask;
    uint32_t step   = 1u;

    while (true) {
        uint32_t kg = __ldg(&key_buckets[b_idx].key_gen[sub_lane]);
        uint32_t hit_bm = (__ballot_sync(sub_mask, kg == target) >> sub_shift) & 0xFFu;
        if (hit_bm) {
            int hit_lane = __ffs(hit_bm) - 1;
            uint64_t v = 0ull;
            if (sub_lane == static_cast<uint32_t>(hit_lane)) {
                v = __ldg(&val_buckets[b_idx].val[hit_lane]);
            }
            out_val = __shfl_sync(sub_mask, v, sub_shift + hit_lane);
            return true;
        }
        uint32_t live_bm = (__ballot_sync(sub_mask, (kg & ~GNO_V61_KEY_MASK) == gen_hi) >> sub_shift) & 0xFFu;
        if (live_bm != 0xFFu) return false;
        b_idx = (b_idx + (QUAD ? step++ : 1u)) & b_mask;
    }
}

template <bool QUAD>
__global__ void gno_v61_direct_subwarp_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    uint32_t sender_dense_cnt,
    const uint64_t*      __restrict__ sender_sector_bm,
    const ExecMeta61*    __restrict__ sender_emeta,
    const KeyBucket8_61* __restrict__ sender_key_buckets,
    const ValBucket8_61* __restrict__ sender_val_buckets,
    const uint64_t*      __restrict__ sender_dense_vals_flat,
    uint32_t sender_gen_hi,
    uint32_t sender_bucket_mask,
    const uint64_t*      __restrict__ root_pages_flat,
    uint64_t*            __restrict__ out_slice_xor
) {
    uint32_t tid = threadIdx.x;
    uint32_t word_idx = tid >> 3u;
    if (word_idx >= 64u) return;
    uint32_t sub_lane = tid & 7u;
    uint32_t rk  = base_key + word_idx;
    uint32_t pg  = rk >> 9u;
    uint32_t off = rk & 511u;

    uint64_t val = 0ull;
    uint32_t di = (sender_dense_cnt != 0u) ? __ldg(&sender_emeta[pg].dense_idx_p1) : 0u;
    if (di != 0u) {
        if (sub_lane == 0u) {
            val = __ldg(&sender_dense_vals_flat[((di - 1u) << 9u) | off]);
        }
    } else {
        bool dirty = (__ldg(&sender_sector_bm[pg]) & (1ULL << (off >> 3u))) != 0ULL;
        bool hit = false;
        if (dirty) {
            hit = gno_v61_probe_bucket8_subwarp<QUAD>(
                sender_key_buckets, sender_val_buckets, rk, sender_gen_hi, sender_bucket_mask, val
            );
        }
        if (!hit && sub_lane == 0u) {
            val = __ldg(&root_pages_flat[rk]);
        }
    }
    if (sub_lane == 0u) {
        uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
        out_slice_xor[word_idx] = gno_v61_mix64(key_hi | (uint64_t)rk) ^ val;
    }
}
