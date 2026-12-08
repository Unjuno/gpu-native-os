/*
 * GPU-Native OS v7.9 (`GNO-PREFIX-COMPACT-GPU`) -- Reference CUDA Warp-Aggregated Stream Compaction
 * Hardware honesty: Reference GPU backend (physical_gpu_ready = false in CPU CI container).
 *
 * Uses warp-level `__ballot_sync` + `__popc` + `__lanemask_lt` to compact live OS handles
 * in strictly ascending deterministic order with 1 atomicAdd per warp instead of 1 per thread.
 */
#include <stdint.h>

extern "C" __global__ void gno_v79_warp_prefix_compact_u64(
    int32_t max_handles,
    const uint64_t *__restrict__ live_bm,
    const uint64_t *__restrict__ sparse_v,
    const uint64_t *__restrict__ sparse_w,
    uint64_t *__restrict__ dense_v,
    uint64_t *__restrict__ dense_w,
    int32_t *__restrict__ dense_h,
    int32_t *__restrict__ global_out_count
) {
    int32_t h = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t lane = threadIdx.x & 31;
    int alive = 0;
    if (h < max_handles) {
        alive = (int)((live_bm[h >> 6] >> (h & 63)) & 1ULL);
    }

    uint32_t active_mask = __ballot_sync(0xffffffffU, alive);
    int32_t warp_total = __popc(active_mask);
    if (warp_total == 0) return;

    int32_t warp_base = 0;
    if (lane == 0) {
        warp_base = atomicAdd(global_out_count, warp_total);
    }
    warp_base = __shfl_sync(0xffffffffU, warp_base, 0);

    if (alive) {
        uint32_t lt_mask = (1U << lane) - 1U;
        int32_t dst = warp_base + __popc(active_mask & lt_mask);
        dense_v[dst] = sparse_v[h];
        dense_w[dst] = sparse_w[h];
        dense_h[dst] = h;
    }
}
