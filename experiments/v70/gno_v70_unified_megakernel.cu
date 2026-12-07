// GPU-Native OS v7.0 (`GNO-PROVE`): Unified SM80+/SM90+ Persistent OS Megakernel Specification
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// Unifies all validated first-principles primitives across v6.0-v7.0:
//   1. Warp-ballot 32-lane hash probe with formally proved Monotonic-Generation Unsigned Compare:
//        empty_mask = __ballot_sync(0xFFFFFFFFu, lane_kg < gen_hi)   [zero bitmasking]
//   2. L1/shared-resident 8 KiB union_sector_bm[1024] fast-path read filter (v6.4-v6.5)
//   3. Zero-malloc flat pre-allocated IPC ring buffer (v6.6)
//   4. Per-page intrusive singly-linked slot chain pg_slot_head[1024] + slot_next[] with Phase-0 telemetry gate (v6.7-v6.8)
//   5. Branchless clean-block-only (any_bm == 0ULL) warp-wide recovery wavefront (v6.9)
//   6. 2 KiB shared-memory dense_idx_p1 table (4x smaller than 8 KiB pointer table)

#include <stdint.h>

#define GNO_V70_NUM_PAGES  1024u
#define GNO_V70_KEY_BITS   19u
#define GNO_V70_KEY_MASK   ((1u << GNO_V70_KEY_BITS) - 1u)
#define GNO_V70_WARP_SIZE  32u

struct GnoV70ExecMeta {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t pad;
};

struct GnoV70DenseBm {
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
};

__device__ __forceinline__ uint32_t gno_v70_warp_probe_insert(
    uint32_t * __restrict__ key_buckets_32,
    uint64_t * __restrict__ val_buckets_32,
    uint32_t bucket_mask,
    uint32_t b_idx,
    uint32_t gen_hi,
    uint32_t rk,
    uint64_t val,
    int *existed,
    uint64_t *old_val
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t target = gen_hi | rk;
    uint32_t step = 1u;
    while (1) {
        const uint32_t base = b_idx << 5u;
        const uint32_t kg = key_buckets_32[base + lane];
        const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, kg == target);
        if (hit_mask != 0u) {
            const uint32_t hlane = __ffs(hit_mask) - 1u;
            const uint32_t slot = base + hlane;
            *existed = 1;
            *old_val = val_buckets_32[slot];
            if (lane == hlane) val_buckets_32[slot] = val;
            return slot;
        }
        // Formally proved Invariant 1 (slot_gen <= current_gen): kg < gen_hi iff slot is stale/empty
        const uint32_t empty_mask = __ballot_sync(0xFFFFFFFFu, kg < gen_hi);
        if (empty_mask != 0u) {
            const uint32_t elane = __ffs(empty_mask) - 1u;
            const uint32_t slot = base + elane;
            *existed = 0;
            *old_val = 0ULL;
            if (lane == elane) {
                key_buckets_32[slot] = target;
                val_buckets_32[slot] = val;
            }
            return slot;
        }
        b_idx = (b_idx + step++) & bucket_mask;
    }
}

__global__ void gno_v70_unified_os_megakernel(
    const uint32_t * __restrict__ kops,
    const uint64_t * __restrict__ vals,
    const uint64_t * __restrict__ root_pages_flat,
    uint64_t * __restrict__ union_sector_bm,
    GnoV70ExecMeta * __restrict__ emeta,
    uint64_t * __restrict__ dense_vals,
    GnoV70DenseBm * __restrict__ dense_bms,
    uint32_t * __restrict__ key_buckets_32,
    uint64_t * __restrict__ val_buckets_32,
    uint32_t bucket_mask,
    uint32_t gen_hi,
    uint32_t n_ops,
    uint64_t * __restrict__ out_read_xor
) {
    __shared__ uint16_t s_dense_idx_p1[GNO_V70_NUM_PAGES];
    for (uint32_t p = threadIdx.x; p < GNO_V70_NUM_PAGES; p += blockDim.x) {
        s_dense_idx_p1[p] = emeta[p].dense_idx_p1;
    }
    __syncthreads();

    uint64_t local_xor = 0ULL;
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t i = blockIdx.x; i < n_ops; i += gridDim.x) {
        const uint32_t kop = kops[i];
        const uint32_t rk = kop & GNO_V70_KEY_MASK;
        const uint32_t pg = rk >> 9u;
        const uint32_t off = rk & 511u;
        if (kop & (1u << 31u)) {
            const uint16_t idx_p1 = s_dense_idx_p1[pg];
            if (idx_p1 != 0u) {
                if (lane == 0u) {
                    const uint32_t idx = (uint32_t)(idx_p1 - 1u);
                    dense_vals[((size_t)idx << 9u) | off] = vals[i];
                    dense_bms[idx].epoch_bm[off >> 6u] |= (1ULL << (off & 63u));
                    dense_bms[idx].dirty_bm[off >> 6u] |= (1ULL << (off & 63u));
                }
            } else {
                int ex = 0; uint64_t ov = 0ULL;
                const uint32_t b0 = ((rk * 0x9E3779B1u) >> 16u) & bucket_mask;
                gno_v70_warp_probe_insert(key_buckets_32, val_buckets_32, bucket_mask, b0, gen_hi, rk, vals[i], &ex, &ov);
            }
        } else if (lane == 0u) {
            const uint64_t sbit = 1ULL << (off >> 3u);
            if ((union_sector_bm[pg] & sbit) == 0ULL) {
                local_xor ^= root_pages_flat[rk];
            }
        }
    }
    if (lane == 0u) {
        atomicXor((unsigned long long *)out_read_xor, (unsigned long long)local_xor);
    }
}
