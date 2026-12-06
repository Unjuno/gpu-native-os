// GPU-Native OS v6.0 (`GNO-SIMD8`): SM70+/SM90+ 8-Lane Sub-Warp Cooperative Megakernel
// NOTE: Compiled & profiled on physical SM70+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. 32B Single-L2-Sector `KeyBucket8_60` (`alignas(32) uint32_t key_gen[8]`) + decoupled
//      64B `ValBucket8_60` (`alignas(64) uint64_t val[8]`): 8-lane sub-warp coalesced load fetches
//      exact 1 L2 sector (32B) per probe and never touches `ValBucket8_60` on probe misses.
//   2. 8-Lane Sub-Warp Cooperative Probing (`0xFFu << sub_shift`, `__ballot_sync` + `__ffs`):
//      4 independent queries proceed in parallel per 32-lane warp with zero bank conflicts.
//   3. 1-Bit `epoch_bm` with Read-Before-Atomic Filtering (`mark_epoch_dirty_once`):
//      Avoids redundant L2 `atomicOr` on repeated writes to the same slot within an epoch.
//   4. Warp-Aggregated Undo Allocation (`gno_v60_warp_alloc_undo`): 1 leader `atomicAdd` per warp.

#include <stdint.h>

#define GNO_V60_KEY_BITS 19u
#define GNO_V60_KEY_MASK ((1u << GNO_V60_KEY_BITS) - 1u)

struct __align__(8) ExecMeta60 {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

struct __align__(32) KeyBucket8_60 {
    uint32_t key_gen[8];
};

struct __align__(64) ValBucket8_60 {
    uint64_t val[8];
};

struct __align__(128) AsidBitmapSmem60 {
    uint32_t sector_bm[2048]; // 8,192 B
    uint32_t dense_bm[32];    //   128 B (1-to-1 across 32 SMEM banks)
};

__device__ __forceinline__ uint64_t gno_v60_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Read-before-atomic 1-bit epoch_bm dirty marker
__device__ __forceinline__ bool gno_v60_mark_epoch_once(
    uint32_t* __restrict__ epoch_bm, uint32_t slot_gid
) {
    uint32_t word = slot_gid >> 5u;
    uint32_t bit  = 1u << (slot_gid & 31u);
    if (epoch_bm[word] & bit) return false;
    return (atomicOr(&epoch_bm[word], bit) & bit) == 0u;
}

// Warp-aggregated undo log slot allocation (1 global atomicAdd per warp)
__device__ __forceinline__ uint64_t gno_v60_warp_alloc_undo(
    unsigned long long* __restrict__ sm_undo_tail, bool needs_undo, uint32_t active_mask
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t mask = __ballot_sync(active_mask, needs_undo);
    if (!mask) return 0ull;
    int leader = __ffs(mask) - 1;
    uint32_t count = __popc(mask);
    uint32_t rank = __popc(mask & ((1u << lane) - 1u));
    unsigned long long base = 0ull;
    if (lane == static_cast<uint32_t>(leader)) {
        base = atomicAdd(sm_undo_tail, static_cast<unsigned long long>(count));
    }
    base = __shfl_sync(mask, base, leader);
    return static_cast<uint64_t>(base) + rank;
}

// 8-lane sub-warp cooperative single-L2-sector KeyBucket8 probe (4 queries / warp)
template <bool QUAD>
__device__ __forceinline__ bool gno_v60_probe_bucket8_subwarp(
    const KeyBucket8_60* __restrict__ key_buckets,
    const ValBucket8_60* __restrict__ val_buckets,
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
        // 8 consecutive 32-bit loads = 32B coalesced = exact 1 L2 sector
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
        uint32_t live_bm = (__ballot_sync(sub_mask, (kg & ~GNO_V60_KEY_MASK) == gen_hi) >> sub_shift) & 0xFFu;
        if (live_bm != 0xFFu) return false;
        b_idx = (b_idx + (QUAD ? step++ : 1u)) & b_mask;
    }
}

template <bool QUAD>
__global__ void gno_v60_simd8_subwarp_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    const uint64_t*      __restrict__ sender_dense_bm,
    const uint64_t*      __restrict__ sender_sector_bm,
    const ExecMeta60*    __restrict__ sender_emeta,
    const KeyBucket8_60* __restrict__ sender_key_buckets,
    const ValBucket8_60* __restrict__ sender_val_buckets,
    const uint64_t*      __restrict__ sender_dense_vals_flat,
    uint32_t sender_gen_hi,
    uint32_t sender_bucket_mask,
    const uint64_t*      __restrict__ root_pages_flat,
    uint64_t*            __restrict__ out_slice_xor
) {
    __shared__ AsidBitmapSmem60 s_bm;
    uint32_t tid = threadIdx.x;
    if (tid < 32u) {
        s_bm.dense_bm[tid] = reinterpret_cast<const uint32_t*>(sender_dense_bm)[tid];
    }
    __syncthreads();

    // 512 threads = 64 8-lane sub-warps = 1 sub-warp per word of 64-word IPC slice
    uint32_t word_idx = tid >> 3u;
    if (word_idx >= 64u) return;
    uint32_t sub_lane = tid & 7u;
    uint32_t rk  = base_key + word_idx;
    uint32_t pg  = rk >> 9u;
    uint32_t off = rk & 511u;

    uint64_t val = 0ull;
    if (s_bm.dense_bm[pg >> 5u] & (1u << (pg & 31u))) {
        if (sub_lane == 0u) {
            uint32_t di = sender_emeta[pg].dense_idx_p1;
            val = __ldg(&sender_dense_vals_flat[((di - 1u) << 9u) | off]);
        }
    } else {
        bool dirty = (__ldg(&sender_sector_bm[pg]) & (1ULL << (off >> 3u))) != 0ULL;
        bool hit = false;
        if (dirty) {
            hit = gno_v60_probe_bucket8_subwarp<QUAD>(
                sender_key_buckets, sender_val_buckets, rk, sender_gen_hi, sender_bucket_mask, val
            );
        }
        if (!hit && sub_lane == 0u) {
            val = __ldg(&root_pages_flat[rk]);
        }
    }
    if (sub_lane == 0u) {
        uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
        out_slice_xor[word_idx] = gno_v60_mix64(key_hi | (uint64_t)rk) ^ val;
    }
}
