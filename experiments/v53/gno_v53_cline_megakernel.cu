// GPU-Native OS v5.3 (`GNO-CLINE`): SM70+ 128B Cache-Line Dirty Bitmap Zero-Copy IPC & Recovery Kernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles advance over v5.2:
//   - 128-byte (16 x 8B words) cache-line dirty bitmap `uint32_t line_dirty_bm[1024]` (4 KiB, fits in
//     shared memory / L1d) matches the GPU L1/L2 128B transaction width.
//   - Warp-level zero-copy IPC slice consumption checks 1 bit per 128B chunk: clean chunks load
//     coalesced directly via `__ldg(&root_pages_flat[...])` with zero hash-table probes.

#include <stdint.h>

struct __align__(16) PackedKV53 {
    uint32_t key;
    uint32_t _pad;
    uint64_t val;
};

__device__ __forceinline__ uint64_t gno_v53_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

extern "C" __global__ void gno_v53_cline_ipc_consume_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    const uint32_t*     __restrict__ sender_line_dirty_bm,
    const uint32_t*     __restrict__ sender_stamp,
    const PackedKV53*   __restrict__ sender_kv,
    uint32_t sender_gen,
    uint32_t sender_mask,
    const uint64_t*     __restrict__ root_pages_flat,
    uint64_t*           __restrict__ out_lane_xor
) {
    uint32_t j = threadIdx.x;
    if (j >= 64u) return;
    uint32_t rk = base_key + j;
    uint32_t pg = rk >> 9u;
    uint32_t off = rk & 511u;
    uint32_t line_bit = 1u << (off >> 4u);

    uint64_t val = __ldg(&root_pages_flat[rk]);
    if (sender_line_dirty_bm[pg] & line_bit) {
        uint32_t slot = (rk * 2654435761u) & sender_mask;
        while (sender_stamp[slot] == sender_gen) {
            if (sender_kv[slot].key == rk) {
                val = sender_kv[slot].val;
                break;
            }
            slot = (slot + 1u) & sender_mask;
        }
    }
    uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
    out_lane_xor[j] = gno_v53_mix64(key_hi | (uint64_t)rk) ^ val;
}
