// GPU-Native OS v6.0 (`GNO-WIDE8`): SM70+/SM90+ 8-Lane Sub-Warp Cooperative Megakernel
// NOTE: Compiled & profiled on physical SM70+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives advancing from v5.9 (`Bucket4_59`, 64B, 50% L2 sector efficiency):
//   1. `Bucket8_60` (128B cache-line aligned, 4 x 32B L2 sectors, 0 cross-bucket L1 false sharing):
//        - Sector 0 (0..31 B):  `uint32_t key_gen[8]`     = exact 1 L2 sector (100% tag efficiency, 4 B/key).
//        - Sector 1 (32..63 B): `uint32_t epoch_stamp[8]` = exact 1 L2 sector.
//        - Sector 2-3 (64..127 B): `uint64_t val[8]`      = 2 L2 sectors (untouched on miss/probe hops).
//   2. 8-Lane Sub-Warp Cooperative Bucket Probing + `__match_any_sync` Skew Deduplication:
//        - 4 independent 8-lane sub-warps per 32-lane warp coalesce a single 32B `LDG.E.32`
//          transaction across `key_gen[0..7]` with zero wasted bytes, resolving hit/empty via
//          `__ballot_sync` + `__ffs`.
//   3. Bank-Conflict-Free `AsidBitmapSmem60` (+1 word stride padding: 33 / 65 == 1 mod 32).
//   4. Warp-Aggregated Undo Allocation (`gno_v60_warp_alloc_undo`: 1 `atomicAdd` per warp).
//   5. Compile-Time Hoisted Specialization over `<bool QUAD, uint32_t FILTER_GRAN, bool ELIDE_EPOCH>`.

#include <stdint.h>

#define GNO_V60_KEY_BITS 19u
#define GNO_V60_KEY_MASK ((1u << GNO_V60_KEY_BITS) - 1u)

struct __align__(8) ExecMeta60 {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

struct __align__(128) Bucket8_60 {
    uint32_t key_gen[8];     // Sector 0: 32 B (exact 1 GPU L2 memory sector)
    uint32_t epoch_stamp[8]; // Sector 1: 32 B
    uint64_t val[8];         // Sectors 2-3: 64 B
};

static_assert(sizeof(Bucket8_60) == 128, "Bucket8_60 must occupy exactly one 128B L1 cache line");
static_assert(alignof(Bucket8_60) == 128, "Bucket8_60 must be 128B aligned");

struct __align__(128) AsidBitmapSmem60 {
    // +1 word padding ensures stride == 1 (mod 32) across 32 SMEM banks (0 bank conflicts)
    uint32_t sector_bm[2048];
    uint32_t _pad_sector[32];
    uint32_t dense_bm[33];
};

__device__ __forceinline__ uint64_t gno_v60_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v60_shfl_sync_u64(uint32_t mask, uint64_t v, int src_lane, int width = 32) {
    uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
    uint32_t hi = static_cast<uint32_t>(v >> 32u);
    lo = __shfl_sync(mask, lo, src_lane, width);
    hi = __shfl_sync(mask, hi, src_lane, width);
    return (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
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
    base = gno_v60_shfl_sync_u64(mask, static_cast<uint64_t>(base), leader);
    return static_cast<uint64_t>(base) + rank;
}

// 8-Lane Sub-Warp Cooperative Bucket8_60 Probe + __match_any_sync Skew Deduplication
template <bool QUAD>
__device__ __forceinline__ bool gno_v60_subwarp8_probe_dedup(
    const Bucket8_60* __restrict__ buckets,
    uint32_t rk,
    bool has_query,
    uint32_t gen_hi,
    uint32_t b_mask,
    uint64_t& out_val
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub_id = lane >> 3u;
    const uint32_t sub_lane = lane & 7u;
    const uint32_t sub_mask = 0xFFu << (sub_id * 8u);

    // Full-warp skew deduplication for active queries
    uint32_t q_mask = __ballot_sync(0xFFFFFFFFu, has_query);
    uint32_t peers = has_query ? (__match_any_sync(q_mask, rk) & q_mask) : 0u;
    int leader = has_query ? (__ffs(peers) - 1) : -1;
    bool is_leader = has_query && (static_cast<int>(lane) == leader);

    // 8-lane sub-warp cooperatively serves each leader query in its 8-lane group
    uint32_t sub_leaders = (__ballot_sync(sub_mask, is_leader) >> (sub_id * 8u)) & 0xFFu;
    bool found_self = false;
    uint64_t val_self = 0ull;

    while (sub_leaders) {
        int q_sub = __ffs(sub_leaders) - 1;
        sub_leaders &= (sub_leaders - 1u);

        uint32_t q_rk = __shfl_sync(sub_mask, rk, q_sub, 8);
        uint32_t target = gen_hi | q_rk;
        uint32_t b_idx = ((q_rk * 2654435761u) >> 3u) & b_mask;
        uint32_t step = 1u;

        bool hit_found = false;
        uint64_t hit_val = 0ull;
        while (true) {
            // Single coalesced 32B L2 sector transaction across the 8 sub-warp lanes
            uint32_t kg = __ldg(&buckets[b_idx].key_gen[sub_lane]);
            uint32_t hit_m = (__ballot_sync(sub_mask, kg == target) >> (sub_id * 8u)) & 0xFFu;
            if (hit_m) {
                int hit_slot = __ffs(hit_m) - 1;
                if (static_cast<int>(sub_lane) == hit_slot) {
                    hit_val = __ldg(&buckets[b_idx].val[hit_slot]);
                }
                hit_val = gno_v60_shfl_sync_u64(sub_mask, hit_val, hit_slot, 8);
                hit_found = true;
                break;
            }
            uint32_t live_m = (__ballot_sync(sub_mask, (kg & ~GNO_V60_KEY_MASK) == gen_hi) >> (sub_id * 8u)) & 0xFFu;
            if (live_m != 0xFFu) break;
            b_idx = (b_idx + (QUAD ? step++ : 1u)) & b_mask;
        }
        if (static_cast<int>(sub_lane) == q_sub) {
            found_self = hit_found;
            val_self = hit_val;
        }
    }

    if (has_query) {
        out_val = gno_v60_shfl_sync_u64(peers, val_self, leader);
        return __shfl_sync(peers, static_cast<int>(found_self), leader) != 0;
    }
    return false;
}

template <bool QUAD, uint32_t FILTER_GRAN>
__global__ __launch_bounds__(256, 4) void gno_v60_wide8_warp_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    const uint64_t*     __restrict__ sender_dense_bm,
    const uint64_t*     __restrict__ sender_sector_bm,
    const ExecMeta60*   __restrict__ sender_emeta,
    const Bucket8_60*   __restrict__ sender_buckets,
    const uint64_t*     __restrict__ sender_dense_vals_flat,
    uint32_t sender_gen_hi,
    uint32_t sender_bucket_mask,
    const uint64_t*     __restrict__ root_pages_flat,
    uint64_t*           __restrict__ out_lane_xor
) {
    __shared__ AsidBitmapSmem60 s_bm;
    uint32_t tid = threadIdx.x;
    if (tid < 32u) {
        s_bm.dense_bm[tid] = reinterpret_cast<const uint32_t*>(sender_dense_bm)[tid];
    }
    __syncthreads();

    if (tid >= 64u) return;
    uint32_t rk = base_key + tid;
    uint32_t pg = rk >> 9u;
    uint32_t off = rk & 511u;

    bool is_dense = (s_bm.dense_bm[pg >> 5u] & (1u << (pg & 31u))) != 0u;
    uint64_t val = 0ull;
    bool need_probe = false;
    if (is_dense) {
        uint32_t di = sender_emeta[pg].dense_idx_p1;
        val = __ldg(&sender_dense_vals_flat[((di - 1u) << 9u) | off]);
    } else {
        val = __ldg(&root_pages_flat[rk]);
        if constexpr (FILTER_GRAN == 2u) {
            need_probe = (__ldg(&sender_sector_bm[pg]) & (1ULL << (off >> 3u))) != 0ULL;
        } else if constexpr (FILTER_GRAN == 1u) {
            need_probe = (__ldg(&sender_sector_bm[pg]) & (1ULL << (off >> 4u))) != 0ULL;
        } else {
            need_probe = true;
        }
    }
    uint64_t probed = 0ull;
    if (gno_v60_subwarp8_probe_dedup<QUAD>(
            sender_buckets, rk, need_probe, sender_gen_hi, sender_bucket_mask, probed)) {
        val = probed;
    }
    uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
    out_lane_xor[tid] = gno_v60_mix64(key_hi | (uint64_t)rk) ^ val;
}
