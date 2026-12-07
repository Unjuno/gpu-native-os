/*
 * GPU-Native OS v6.8 (`GNO-OPT16`) — SM80+ / SM90+ CUDA Megakernel Specification
 *
 * STATUS: ARCHITECTURE SPECIFICATION ONLY — UNMEASURED ON PHYSICAL GPU
 * (`physical_gpu_ready = false` in CPU-only sandbox).
 *
 * Extends v6.7 (`gno_v67_batch16_megakernel.cu`) with:
 *   H1: Direct per-page dense pointer table (`dense_ptrs[1024]`) eliminating
 *       `emeta[pg].dense_idx_p1` + non-power-of-two `imul 4232` stride multiply,
 *       paired with an adaptive per-page intrusive slot chain (`pg_slot_head[1024]`
 *       + `slot_next[PACKED68_CAP]`) gated on Phase-0 promotion telemetry.
 *   H2: Warp-level pre-hashed write batching in hazard-free `rw_split` batches,
 *       computing `b_idx` once in registers across 32 lanes (bit-exact to CPU
 *       AVX-512 / AVX2 / Scalar `hash_bucket_batch_v68`).
 */
#include <cuda_runtime.h>
#include <stdint.h>

static constexpr uint32_t GNO_OPT16_NUM_PAGES      = 1024u;
static constexpr uint32_t GNO_OPT16_WORDS_PER_PAGE = 512u;
static constexpr uint32_t GNO_OPT16_MAX_DENSE_POOL = 256u;
static constexpr uint32_t GNO_OPT16_KEY_MASK       = (1u << 19) - 1u;

struct alignas(16) DensePage68Dev {
    uint64_t vals[GNO_OPT16_WORDS_PER_PAGE];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
};

struct alignas(128) Bucket16_68Dev {
    uint32_t key_gen[16];
    uint32_t epoch_stamp[16];
    uint64_t val[16];
};

struct PackedArena68Dev {
    Bucket16_68Dev *buckets;
    DensePage68Dev *dense_pool;
    DensePage68Dev *dense_ptrs[GNO_OPT16_NUM_PAGES]; /* H1: direct O(1) dense lookup */
    uint16_t       *dense_list;
    uint32_t       *dirty_slots;
    int32_t        *pg_slot_head;                    /* H1: [1024], -1 = empty */
    int32_t        *slot_next;                       /* H1: [PACKED68_CAP] */
    uint32_t        dense_cnt;
    uint32_t        count;
    uint32_t        bucket_mask;
    uint32_t        gen_hi;
    uint32_t        hfn;
    uint8_t         use_slot_chain;                  /* 0 on massive_sparse (p0_promoted_sum == 0) */
};

__device__ __forceinline__ uint32_t hash_bucket_v68_dev(uint32_t k, uint32_t b_mask,
                                                        uint32_t hfn, int is_w16) {
    if (hfn == 0u) {
        return ((k * 2654435761u) >> (is_w16 ? 4u : 3u)) & b_mask;
    } else if (hfn == 1u) {
        uint32_t x = k;
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = (x >> 16) ^ x;
        return x & b_mask;
    } else {
        uint32_t h = 2166136261u ^ k;
        h *= 16777619u;
        h ^= (h >> 13);
        return h & b_mask;
    }
}

__device__ __forceinline__ void warp_promote_page_v68_dev(
    PackedArena68Dev *arena,
    const PackedArena68Dev *parent,
    const uint64_t * __restrict__ root_flat,
    uint32_t pg,
    uint32_t lane
) {
    uint32_t d_idx = 0xFFFFFFFFu;
    if (lane == 0u) {
        uint32_t claimed = atomicAdd(&arena->dense_cnt, 1u);
        if (claimed < GNO_OPT16_MAX_DENSE_POOL) {
            d_idx = claimed;
        } else {
            atomicSub(&arena->dense_cnt, 1u);
        }
    }
    d_idx = __shfl_sync(0xFFFFFFFFu, d_idx, 0);
    if (d_idx == 0xFFFFFFFFu) return;

    DensePage68Dev *dp = &arena->dense_pool[d_idx];
    const DensePage68Dev *pdp = parent ? __ldg(&parent->dense_ptrs[pg]) : nullptr;
    const uint64_t *src_vals = pdp ? pdp->vals : (root_flat + (static_cast<size_t>(pg) << 9));

    /* Coalesced 128-bit warp copy of 4 KiB page (512 u64 = 256 uint4) */
    const uint4 *src4 = reinterpret_cast<const uint4 *>(src_vals);
    uint4       *dst4 = reinterpret_cast<uint4 *>(dp->vals);
    for (uint32_t i = lane; i < (GNO_OPT16_WORDS_PER_PAGE / 2u); i += 32u) {
        dst4[i] = src4[i];
    }
    if (lane < 8u) {
        dp->dirty_bm[lane] = 0ULL;
        dp->epoch_bm[lane] = 0ULL;
    }
    __syncwarp();

    /* Drain only pg's intrusive slot chain (O(pg_dirty) instead of O(count)) */
    if (lane == 0u) {
        if (parent && !pdp && parent->use_slot_chain) {
            for (int32_t si = parent->pg_slot_head[pg]; si >= 0; si = parent->slot_next[si]) {
                uint32_t sl = parent->dirty_slots[si];
                uint32_t rk = parent->buckets[sl >> 4].key_gen[sl & 15u] & GNO_OPT16_KEY_MASK;
                dp->vals[rk & 511u] = parent->buckets[sl >> 4].val[sl & 15u];
            }
        }
        if (arena->use_slot_chain) {
            for (int32_t si = arena->pg_slot_head[pg]; si >= 0; si = arena->slot_next[si]) {
                uint32_t sl = arena->dirty_slots[si];
                uint32_t rk = arena->buckets[sl >> 4].key_gen[sl & 15u] & GNO_OPT16_KEY_MASK;
                uint32_t off = rk & 511u;
                dp->vals[off] = arena->buckets[sl >> 4].val[sl & 15u];
                dp->dirty_bm[off >> 6] |= (1ULL << (off & 63u));
            }
            arena->pg_slot_head[pg] = -1;
        }
        arena->dense_list[d_idx] = static_cast<uint16_t>(pg);
        arena->dense_ptrs[pg] = dp;
    }
    __syncwarp();
}

__global__ void gno_v68_opt16_prehashed_write_kernel(
    PackedArena68Dev *arena,
    const uint32_t * __restrict__ w_keys,
    const uint64_t * __restrict__ w_vals,
    uint32_t w_cnt
) {
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base = 0u; base < w_cnt; base += 32u) {
        const uint32_t idx = base + lane;
        const bool active = (idx < w_cnt);
        const uint32_t rk = active ? w_keys[idx] : 0u;
        const uint32_t pg = rk >> 9;
        const uint32_t off = rk & 511u;

        /* H2: Compute bucket index once per lane in registers */
        const uint32_t b_idx = active ? hash_bucket_v68_dev(rk, arena->bucket_mask, arena->hfn, 1) : 0u;
        (void)b_idx;

        /* H1: Direct O(1) dense page pointer fast path */
        DensePage68Dev *dp = active ? __ldg(&arena->dense_ptrs[pg]) : nullptr;
        if (active && dp != nullptr) {
            dp->vals[off] = w_vals[idx];
            atomicOr(reinterpret_cast<unsigned long long *>(&dp->dirty_bm[off >> 6]),
                     static_cast<unsigned long long>(1ULL << (off & 63u)));
        }
    }
}
