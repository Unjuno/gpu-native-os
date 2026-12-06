// GPU-Native OS v6.6 (`GNO-FUSE`): SM80+/SM90+ Flat Contiguous Device IPC Ring & Single-Pass Unique-Key Recovery Sweep
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives incorporated:
//   1. Zero-Malloc Flat Contiguous Device IPC Descriptor Ring + Capability Table (`gno_v66_fuse_flat_ipc_ring_kernel`):
//      Replaces host-side linked-list descriptor segments with a single pre-allocated contiguous device ring
//      indexed by linear `head..tail`, enabling coalesced `__ldg` reads across warp lanes with zero dynamic allocation.
//   2. Single-Pass Contiguous SoA Recovery Sweep with Unique-Key Fast Insert (`gno_v66_fuse_unique_rec_sweep_kernel`):
//      When checkpoint history has been compacted to a single segment (`num_segs == 1`), keys are guaranteed unique;
//      each lane inserts directly into the first empty slot in the SoA sparse hash table without duplicate-key checks.

#include <stdint.h>

#define GNO_V66_CAP_R       1u
#define GNO_V66_SLICE_WORDS 64u

struct GnoV66DevCapEntry {
    uint32_t owner_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint32_t revoked;
};

struct GnoV66DevIpcDesc {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint32_t slice_words;
    uint32_t gen_tag;
};

__device__ __forceinline__ uint64_t gno_v66_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v66_warp_xor_reduce(uint64_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__global__ void gno_v66_fuse_flat_ipc_ring_kernel(
    const GnoV66DevIpcDesc*  __restrict__ flat_ring,
    const GnoV66DevCapEntry* __restrict__ cap_table,
    const uint64_t*          __restrict__ root_pages_flat,
    uint32_t                              n_msgs,
    uint32_t                              cap_count,
    uint64_t*                __restrict__ out_ipc_xor,
    uint32_t*                __restrict__ out_cap_faults
) {
    uint64_t lane_xor = 0ULL;
    uint32_t lane_faults = 0u;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t m = tid; m < n_msgs; m += stride) {
        GnoV66DevIpcDesc d = __ldg(&flat_ring[m]);
        if (d.cap_id >= cap_count) {
            lane_faults++;
            continue;
        }
        GnoV66DevCapEntry ce = __ldg(&cap_table[d.cap_id]);
        if (ce.revoked || ce.gen_tag != (uint16_t)d.gen_tag || (ce.perms & GNO_V66_CAP_R) == 0u) {
            lane_faults++;
            continue;
        }
        uint64_t asid_hi = ((uint64_t)d.sender_asid) << 32;
        uint32_t base_k = d.base_key;
        uint32_t sw = d.slice_words;
        for (uint32_t w = 0u; w < sw; ++w) {
            uint32_t rk = base_k + w;
            uint64_t v = __ldg(&root_pages_flat[rk]);
            lane_xor ^= gno_v66_mix64(asid_hi | (uint64_t)rk) ^ v;
        }
    }

    uint64_t warp_xor = gno_v66_warp_xor_reduce(lane_xor);
    if ((threadIdx.x & 31u) == 0u) {
        atomicXor((unsigned long long*)out_ipc_xor, (unsigned long long)warp_xor);
    }
    if (lane_faults) {
        atomicAdd(out_cap_faults, lane_faults);
    }
}

__global__ void gno_v66_fuse_unique_rec_sweep_kernel(
    const uint32_t* __restrict__ ckpt_keys,
    const uint64_t* __restrict__ ckpt_vals,
    uint32_t                     n_recs,
    uint32_t                     ht_mask,
    uint32_t*       __restrict__ ht_keys,
    uint64_t*       __restrict__ ht_vals
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_recs; i += stride) {
        uint32_t k = __ldg(&ckpt_keys[i]);
        uint64_t v = __ldg(&ckpt_vals[i]);
        uint32_t h = (k * 0x9E3779B1u) & ht_mask;
        // Post-compaction unique-key invariant: claim first empty slot via atomicCAS.
        while (true) {
            uint32_t prev = atomicCAS(&ht_keys[h], 0xFFFFFFFFu, k);
            if (prev == 0xFFFFFFFFu) {
                ht_vals[h] = v;
                break;
            }
            h = (h + 1u) & ht_mask;
        }
    }
}
