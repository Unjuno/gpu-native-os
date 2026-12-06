// GPU-Native OS v6.3 (`GNO-WAVE`): SM80+/SM90+ Warp-Level Wavefront Mix64 + Flat SoA Checkpoint Arena
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. Warp-Level 32-Lane SIMT `mix64` + `__shfl_xor_sync` Tree Reduction for 64-word IPC slices
//      (maps 1:1 to CPU AVX-512DQ 8-wide `mix64_vec8` wavefront emulation).
//   2. Pre-Allocated Zero-Malloc 12B/rec Flat SoA Checkpoint Arena (`uint32_t ckpt_keys[]`, `uint64_t ckpt_vals[]`):
//      eliminates device-side `malloc` and cuts Pass-0 histogram memory traffic by 4x (4B/rec vs 16B/rec AoS).
//   3. Inherited v6.2 SoA 4B `key_op` + 8B `val` op stream, flat `root_pages_flat[rk]`, and `m4` recovery fast-path.

#include <stdint.h>

#define GNO_V63_KEY_BITS 19u
#define GNO_V63_KEY_MASK ((1u << GNO_V63_KEY_BITS) - 1u)
#define GNO_V63_SLICE_WORDS 64u

__device__ __forceinline__ uint64_t gno_v63_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v63_warp_xor_reduce(uint64_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// 1 warp computes a 64-word IPC slice in 2 coalesced 256B loads + 1 warp-shuffle reduction.
__global__ void gno_v63_wave_ipc_slice64_kernel(
    uint64_t key_hi,
    uint32_t base_key,
    const uint64_t* __restrict__ src_vals,
    uint64_t*       __restrict__ out_xor
) {
    uint32_t lane = threadIdx.x & 31u;
    uint64_t v0 = gno_v63_mix64(key_hi | (uint64_t)(base_key + lane)) ^ __ldg(&src_vals[lane]);
    uint64_t v1 = gno_v63_mix64(key_hi | (uint64_t)(base_key + lane + 32u)) ^ __ldg(&src_vals[lane + 32u]);
    uint64_t acc = gno_v63_warp_xor_reduce(v0 ^ v1);
    if (lane == 0u) out_xor[blockIdx.x] = acc;
}

// Zero-malloc SoA checkpoint bump-emit (12B/rec: 4B key + 8B val)
__global__ void gno_v63_soa_ckpt_emit_kernel(
    const uint32_t* __restrict__ dirty_slots,
    const uint32_t* __restrict__ key_gen_flat,
    const uint64_t* __restrict__ val_flat,
    uint32_t                     n_dirty,
    uint32_t                     base_off,
    uint32_t*       __restrict__ ckpt_keys,
    uint64_t*       __restrict__ ckpt_vals
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_dirty) return;
    uint32_t slot = dirty_slots[idx];
    ckpt_keys[base_off + idx] = key_gen_flat[slot] & GNO_V63_KEY_MASK;
    ckpt_vals[base_off + idx] = val_flat[slot];
}
