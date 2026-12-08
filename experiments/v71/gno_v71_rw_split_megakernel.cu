// GPU-Native OS v7.1 (`GNO-SPLIT`): SM80+/SM90+ Warp-Ballot Hazard-Free R/W Stream Separation Kernel
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitive:
//   Eliminates warp divergence between interleaved read and write operations inside a 32-op warp TX batch
//   by using `__match_any_sync` / `__ballot_sync` to detect intra-warp RAW hazards in 1 warp instruction,
//   hoisting all hazard-free clean union reads into a single divergence-free coalesced gather + warp XOR reduction.

#include <stdint.h>

#define GNO_V71_KEY_MASK ((1u << 19u) - 1u)
#define GNO_V71_WRITE_BIT 0x80000000u

__device__ __forceinline__ uint64_t gno_v71_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__global__ void gno_v71_warp_rw_split_clean_reads(
    const uint32_t * __restrict__ kops,
    const uint64_t * __restrict__ root_pages_flat,
    const uint64_t * __restrict__ union_sector_bm,
    uint32_t asid,
    uint32_t n_ops,
    uint64_t * __restrict__ out_clean_xor,
    uint32_t * __restrict__ out_rem_mask
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t batch_idx = blockIdx.x;
    const uint32_t i = (batch_idx << 5u) + lane;
    const uint32_t active = __ballot_sync(0xFFFFFFFFu, i < n_ops);
    if (i >= n_ops) return;

    const uint32_t kop = kops[i];
    const uint32_t rk = kop & GNO_V71_KEY_MASK;
    const bool is_w = (kop & GNO_V71_WRITE_BIT) != 0u;

    const uint32_t w_mask = __ballot_sync(active, is_w);
    const uint32_t same_key_mask = __match_any_sync(active, rk);
    const uint32_t earlier_mask = (1u << lane) - 1u;
    const bool raw_haz = (!is_w) && ((same_key_mask & w_mask & earlier_mask) != 0u);
    const bool clean_union = (!is_w) && (!raw_haz) &&
                             ((union_sector_bm[rk >> 9u] & (1ULL << ((rk & 511u) >> 3u))) == 0ULL);

    uint64_t rx = 0ULL;
    if (clean_union) {
        const uint64_t a_hi = ((uint64_t)asid) << 32u;
        rx = gno_v71_mix64(a_hi | (uint64_t)rk) ^ root_pages_flat[rk];
    }
    for (int off = 16; off > 0; off >>= 1) {
        rx ^= __shfl_xor_sync(active, rx, off);
    }
    const uint32_t rem_mask = __ballot_sync(active, !clean_union);
    if (lane == 0u) {
        atomicXor((unsigned long long *)out_clean_xor, (unsigned long long)rx);
        out_rem_mask[batch_idx] = rem_mask;
    }
}
