/* GPU-Native OS v6.5 Portable CUDA SM70+/SM90+ Cross-CTA Lock-Free Capability IPC Kernel
 *
 * STATUS: Portable reference backend (`physical_gpu_ready = false` in this CPU-only container;
 *         not benchmarked on physical GPU hardware).
 *
 * Maps the exact same 64B-padded capability descriptor ring & batched release/acquire
 * memory semantics from `v65_kernel.c` onto persistent producer/consumer CTAs using
 * device-scope release/acquire atomics (`__threadfence()` + `atomicAdd_system` / `cuda::atomic`).
 */
#include <stdint.h>

#ifdef __CUDACC__
#include <cuda/atomic>

struct alignas(64) GnoCudaDesc65 {
    uint32_t flags;
    uint32_t cap_id;
    uint32_t base_key;
    uint32_t slice_len;
    uint32_t epoch_id;
    uint32_t revoke_cap;
    uint32_t slot_idx;
    uint32_t _pad;
};

struct alignas(64) GnoCudaLfRing65 {
    alignas(64) cuda::atomic<uint64_t, cuda::thread_scope_device> tail;
    alignas(64) cuda::atomic<uint64_t, cuda::thread_scope_device> head;
    uint32_t mask;
    uint32_t ring_size;
    GnoCudaDesc65 *descs;
    uint64_t *frames; /* [ring_size * max_slice_len] */
};

__device__ __forceinline__ uint64_t gno_splitmix64_dev(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* Warp-cooperative zero-copy capability slice producer/consumer (blockIdx.x == 0 produces, == 1 consumes) */
extern "C" __global__ void gno_v65_xactor_ipc_megakernel(
    GnoCudaLfRing65 *ring,
    uint32_t n_msgs,
    uint32_t slice_len,
    uint32_t batch_size,
    uint32_t max_slice_len,
    uint64_t seed,
    uint64_t *out_ipc_xor
) {
    const uint32_t lane = threadIdx.x & 31u;
    if (blockIdx.x == 0u) {
        uint64_t local_tail = 0ULL;
        uint64_t cached_head = 0ULL;
        uint32_t pending = 0u;
        uint64_t rng = gno_splitmix64_dev((seed << 32) ^ 0x5A5A5A5AULL);
        for (uint32_t i = 0u; i < n_msgs; i++) {
            rng = gno_splitmix64_dev(rng + (uint64_t)i);
            uint32_t base_key = (uint32_t)(rng & 0x0FFFu) + 1u;
            uint32_t cap_id = 2u + (i & 7u);
            uint64_t msg_seed = gno_splitmix64_dev(rng ^ ((uint64_t)base_key << 16));

            if (lane == 0u) {
                while (local_tail - cached_head >= (uint64_t)ring->ring_size) {
                    if (pending > 0u) {
                        ring->tail.store(local_tail, cuda::memory_order_release);
                        pending = 0u;
                    }
                    cached_head = ring->head.load(cuda::memory_order_acquire);
                }
            }
            __syncwarp();
            uint32_t slot = (uint32_t)(local_tail & (uint64_t)ring->mask);
            uint64_t *frame = &ring->frames[(size_t)slot * max_slice_len];
            for (uint32_t j = lane; j < slice_len; j += 32u) {
                frame[j] = gno_splitmix64_dev(msg_seed + (uint64_t)j);
            }
            __syncwarp();
            if (lane == 0u) {
                ring->descs[slot] = { 0u, cap_id, base_key, slice_len, 0u, 0u, slot, 0u };
                local_tail++;
                pending++;
                if (pending >= batch_size) {
                    ring->tail.store(local_tail, cuda::memory_order_release);
                    pending = 0u;
                }
            }
            __syncwarp();
        }
        if (lane == 0u) {
            uint32_t slot = (uint32_t)(local_tail & (uint64_t)ring->mask);
            ring->descs[slot] = { 2u, 0u, 0u, 0u, 0u, 0u, slot, 0u };
            ring->tail.store(local_tail + 1ULL, cuda::memory_order_release);
        }
    } else if (blockIdx.x == 1u) {
        uint64_t local_head = 0ULL;
        uint64_t cached_tail = 0ULL;
        uint32_t pending = 0u;
        uint64_t lane_xor = 0ULL;
        for (;;) {
            if (lane == 0u) {
                while (local_head == cached_tail) {
                    if (pending > 0u) {
                        ring->head.store(local_head, cuda::memory_order_release);
                        pending = 0u;
                    }
                    cached_tail = ring->tail.load(cuda::memory_order_acquire);
                }
            }
            cached_tail = __shfl_sync(0xFFFFFFFFu, cached_tail, 0);
            uint32_t idx = (uint32_t)(local_head & (uint64_t)ring->mask);
            GnoCudaDesc65 d = ring->descs[idx];
            if (d.flags == 2u) {
                if (lane == 0u) ring->head.store(local_head + 1ULL, cuda::memory_order_release);
                break;
            }
            const uint64_t *frame = &ring->frames[(size_t)d.slot_idx * max_slice_len];
            uint64_t cid_hi = (uint64_t)d.cap_id << 40;
            for (uint32_t j = lane; j < d.slice_len; j += 32u) {
                lane_xor ^= gno_splitmix64_dev(cid_hi | ((uint64_t)d.base_key + j)) ^ frame[j];
            }
            __syncwarp();
            local_head++;
            pending++;
            if (lane == 0u && pending >= batch_size) {
                ring->head.store(local_head, cuda::memory_order_release);
                pending = 0u;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            lane_xor ^= __shfl_xor_sync(0xFFFFFFFFu, lane_xor, off);
        }
        if (lane == 0u && out_ipc_xor) *out_ipc_xor = lane_xor;
    }
}
#endif
