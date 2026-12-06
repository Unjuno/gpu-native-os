// GPU-Native OS v6.2 (`GNO-MULTI-WARP`): SM70+/SM90+ Multi-ASID Half-Warp 16-Way SoA Megakernel
// NOTE: `physical_gpu_ready = false` in CPU-only sandbox; emitted for physical SM70+/SM90+ ncu profiling.
//
// First-principles GPU hardware mapping:
//   - 16-lane half-warp (`cg::tiled_partition<16>`) loads a 64B `KeyBlock16_62` in ONE coalesced
//     2-sector transaction (`LDG.E.32` per lane, 100% cache-line utilization, ZERO ValBlock traffic on miss).
//   - `__ballot_sync(half_mask, kg == target)` resolves all 16 lanes in 1 warp instruction!

#include <stdint.h>

#define GNO_V62_KEY_BITS_MASK ((1u << 18u) - 1u)

struct __align__(64) KeyBlock16_62 {
    uint32_t key_gen[16];
};

struct __align__(64) ValBlock16_62 {
    uint64_t val[16];
};

__device__ __forceinline__ bool gno_v62_halfwarp_probe16(
    const KeyBlock16_62* __restrict__ kblocks,
    const ValBlock16_62* __restrict__ vblocks,
    uint32_t rk,
    uint32_t gen_hi,
    uint32_t b_mask,
    uint64_t& out_val
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half_lane = lane & 15u;
    const uint32_t half_mask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
    const uint32_t shift = (lane < 16u) ? 0u : 16u;

    uint32_t target = gen_hi | rk;
    uint32_t b_idx = ((rk * 2654435761u) >> 4u) & b_mask;

    while (true) {
        uint32_t kg = __ldg(&kblocks[b_idx].key_gen[half_lane]);
        uint32_t eq_mask = __ballot_sync(half_mask, kg == target) >> shift;
        if (eq_mask) {
            int hit = __ffs(eq_mask) - 1;
            out_val = __ldg(&vblocks[b_idx].val[hit]);
            return true;
        }
        uint32_t empty_mask = __ballot_sync(half_mask, (kg & ~GNO_V62_KEY_BITS_MASK) != gen_hi) >> shift;
        if (empty_mask) return false;
        b_idx = (b_idx + 1u) & b_mask;
    }
}
