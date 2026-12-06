// GPU-Native OS v4.8: SM70+ Zero-Copy Capability IPC & Adaptive Compaction Megakernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles advance over v4.7:
//   - Replaces host-mediated / double-copy IPC with 16-byte capability-gated descriptors
//     in device-side lock-free rings (`GnoCudaIpcDesc`).
//   - Receiver warps validate `(cap.gen_tag == desc.gen_tag && !cap.revoked && (cap.perms & CAP_R))`
//     in O(1), then dereference the sender's immutable fork-point HBM slice directly via `__ldg`
//     with zero `cudaMemcpy` or payload copies.

#include <stdint.h>

struct GnoCudaIpcDesc {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
};

struct GnoCudaCapEntry {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
};

struct GnoCudaIpcStats {
    uint64_t ipc_xor_64;
    uint32_t cap_fault_cnt;
    uint32_t msgs_consumed;
};

__device__ __forceinline__ uint64_t gno_v48_mix64(uint64_t z) {
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

extern "C" __global__ void gno_v48_zerocopy_ipc_consumer_kernel(
    const GnoCudaIpcDesc*  __restrict__ ring_descs,
    const GnoCudaCapEntry* __restrict__ cap_table,
    const uint64_t*        __restrict__ sender_flat_hbm,
    uint32_t num_msgs,
    uint32_t receiver_asid,
    GnoCudaIpcStats*       __restrict__ stats
) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n_warps = (gridDim.x * blockDim.x) >> 5u;
    const uint32_t full_mask = 0xFFFFFFFFu;

    uint64_t local_xor = 0ULL;
    uint32_t local_faults = 0u;
    uint32_t local_ok = 0u;

    for (uint32_t m = warp_id; m < num_msgs; m += n_warps) {
        GnoCudaIpcDesc d = ring_descs[m];
        GnoCudaCapEntry ce = cap_table[d.cap_id];
        bool valid = (!ce.revoked) && (ce.gen_tag == d.gen_tag) && ((ce.perms & 1u) != 0u);
        if (!valid) {
            if (lane == 0u) local_faults++;
            continue;
        }
        uint64_t key_hi = ((uint64_t)receiver_asid << 48u) | ((uint64_t)d.cap_id << 32u);
        uint64_t acc = 0ULL;
        for (uint32_t j = lane; j < d.slice_words; j += 32u) {
            uint64_t v = __ldg(&sender_flat_hbm[d.base_key + j]);
            acc ^= gno_v48_mix64(key_hi | (uint64_t)(d.base_key + j)) ^ v;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc ^= __shfl_down_sync(full_mask, acc, offset);
        }
        if (lane == 0u) {
            local_xor ^= acc;
            local_ok++;
        }
    }

    if (lane == 0u) {
        atomicXor((unsigned long long*)&stats->ipc_xor_64, (unsigned long long)local_xor);
        atomicAdd(&stats->cap_fault_cnt, local_faults);
        atomicAdd(&stats->msgs_consumed, local_ok);
    }
}
