// Companion CUDA Architecture Blueprint for GNO-OS-V84-SCAN-RESISTANT-CACHE
// NOTE: Uncompiled architectural blueprint (physical_gpu_ready = false; no nvcc/CUDA GPU in container).
//
// Device-side mapping of 8-slot Adaptive SLRU+MRU Plan Cache:
// - Lanes 0..7 of warp 0 hold the 8 slot tags (prog_id, prog_version, last_access_clock, is_protected)
//   in warp registers or L1-resident __device__ struct.
// - Tag lookup executes in 1 warp-ballot (`__ballot_sync(0xFF, match)`), and victim selection
//   uses warp-level butterfly min/max (`__shfl_xor_sync`) over `last_access_clock` masked by
//   `!is_protected`, switching between min (LRU) and max (MRU) when `consec_misses >= scan_miss_thresh`.

#include <stdint.h>

#ifdef __CUDACC__
#include "kernel_abi_v84.h"

__device__ __forceinline__ int gno_v84_warp_lookup_slot(
    const CachedPlanV84 *slots,
    uint64_t prog_id,
    uint64_t prog_version
) {
    unsigned lane = threadIdx.x & 31U;
    int match = 0;
    if (lane < GNO_V84_CACHE_SLOTS) {
        const CachedPlanV84 *s = &slots[lane];
        match = (s->valid && s->prog_id == prog_id && s->prog_version == prog_version) ? 1 : 0;
    }
    unsigned mask = __ballot_sync(0xFFFFFFFFU, match) & 0xFFU;
    return mask ? (__ffs(mask) - 1) : -1;
}
#endif
