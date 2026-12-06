// GPU-Native OS v4.3: SM70+ Trap-Free Copy-on-Write & Speculative Transactional Delta Megakernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU virtual memory & transactional state:
//   - Zero Ring-0 page-fault traps, zero TLB shootdown IPIs, zero 4 KiB CoW page copies.
//   - `__shared__` 128-entry epoch-tagged L0 speculative delta overlay per thread block (2 KB SRAM).
//   - SM70+ `__match_any_sync` warp-level write coalescing elects the highest lane per key so
//     duplicate writes within a 32-lane warp issue 1 delta write instead of up to 32.
//   - O(1) speculative transaction abort via `tx_epoch++` (0 bytes copied, 0 undo-log replay).

#include <stdint.h>

#define GNO_CUDA_L0_CAP  128u
#define GNO_CUDA_L0_MASK (GNO_CUDA_L0_CAP - 1u)

struct GnoCudaCowStats {
    uint64_t read_xor_64;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t coalesced_writes;
};

__device__ __forceinline__ uint64_t gno_base_val(uint32_t vp, uint32_t wi) {
    uint32_t hi = vp * 1315423911u + wi * 2654435761u + 0x9E3779B9u;
    uint32_t lo = vp ^ (wi * 17u) ^ 0xA5A55A5Au;
    return ((uint64_t)hi << 32u) | (uint64_t)lo;
}

extern "C" __global__ void gno_v43_cow_megakernel(
    const uint32_t* __restrict__ op_type,
    const uint32_t* __restrict__ op_key,
    const uint64_t* __restrict__ op_wval,
    const uint8_t*  __restrict__ batch_abort,
    uint32_t*       __restrict__ l1_keys,
    uint64_t*       __restrict__ l1_vals,
    uint32_t l1_mask,
    uint32_t n_batches_per_asid,
    GnoCudaCowStats* __restrict__ stats
) {
    // 1 warp per child ASID (blockIdx.x = child_asid - 1)
    __shared__ uint32_t s_key[GNO_CUDA_L0_CAP];
    __shared__ uint32_t s_epoch[GNO_CUDA_L0_CAP];
    __shared__ uint64_t s_val[GNO_CUDA_L0_CAP];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t full_mask = 0xFFFFFFFFu;
    for (uint32_t i = lane; i < GNO_CUDA_L0_CAP; i += 32u) {
        s_epoch[i] = 0u;
    }
    __syncwarp(full_mask);

    uint32_t cur_epoch = 1u;
    uint64_t rxor = 0ULL, c_wr = 0ULL, a_wr = 0ULL, coal = 0ULL;
    const size_t asid_l1_off = (size_t)blockIdx.x * (size_t)(l1_mask + 1u);
    const size_t asid_op_off = (size_t)blockIdx.x * (size_t)n_batches_per_asid * 64u;

    for (uint32_t b = 0u; b < n_batches_per_asid; ++b) {
        cur_epoch++;
        size_t base = asid_op_off + (size_t)b * 64u;

        // Process 64 ops in two 32-lane warp halves
        for (uint32_t half = 0u; half < 2u; ++half) {
            uint32_t idx = (uint32_t)(base + half * 32u + lane);
            uint32_t ot = op_type[idx];
            uint32_t k  = op_key[idx];
            uint64_t wv = op_wval[idx];

            if (ot == 0u) {
                // SM70+ warp-level write coalescing: elect highest lane per key
                uint32_t write_mask = __ballot_sync(full_mask, ot == 0u);
                uint32_t peers = __match_any_sync(write_mask, k);
                uint32_t leader = 31u - __clz(peers);
                if (lane == leader) {
                    uint32_t slot = ((k * 2654435761u) ^ ((k * 2654435761u) >> 16u)) & GNO_CUDA_L0_MASK;
                    while (s_epoch[slot] == cur_epoch && s_key[slot] != k) {
                        slot = (slot + 1u) & GNO_CUDA_L0_MASK;
                    }
                    s_epoch[slot] = cur_epoch;
                    s_key[slot] = k;
                    s_val[slot] = wv;
                } else {
                    coal++;
                }
            }
            __syncwarp(full_mask);

            if (ot == 1u) {
                uint32_t slot = ((k * 2654435761u) ^ ((k * 2654435761u) >> 16u)) & GNO_CUDA_L0_MASK;
                int found = 0;
                uint64_t v = 0ULL;
                while (s_epoch[slot] == cur_epoch) {
                    if (s_key[slot] == k) { v = s_val[slot]; found = 1; break; }
                    slot = (slot + 1u) & GNO_CUDA_L0_MASK;
                }
                if (!found) {
                    uint32_t k1 = k + 1u;
                    uint32_t l1s = ((k * 2654435761u) ^ ((k * 2654435761u) >> 16u)) & l1_mask;
                    while (l1_keys[asid_l1_off + l1s] != 0u) {
                        if (l1_keys[asid_l1_off + l1s] == k1) { v = l1_vals[asid_l1_off + l1s]; found = 1; break; }
                        l1s = (l1s + 1u) & l1_mask;
                    }
                }
                if (!found) v = gno_base_val(k >> 9u, k & 511u);
                rxor ^= v;
            }
        }

        uint8_t ab = batch_abort[(size_t)blockIdx.x * n_batches_per_asid + b];
        if (!ab) {
            // Commit dirty L0 entries into L1 sparse delta table
            for (uint32_t s = lane; s < GNO_CUDA_L0_CAP; s += 32u) {
                if (s_epoch[s] == cur_epoch) {
                    uint32_t k = s_key[s];
                    uint32_t k1 = k + 1u;
                    uint64_t wv = s_val[s];
                    uint32_t l1s = ((k * 2654435761u) ^ ((k * 2654435761u) >> 16u)) & l1_mask;
                    for (;;) {
                        uint32_t prev = atomicCAS(&l1_keys[asid_l1_off + l1s], 0u, k1);
                        if (prev == 0u || prev == k1) {
                            l1_vals[asid_l1_off + l1s] = wv;
                            break;
                        }
                        l1s = (l1s + 1u) & l1_mask;
                    }
                    c_wr++;
                }
            }
        } else {
            // O(1) Abort: next iteration increments cur_epoch (0 bytes copied!)
            if (lane == 0u) a_wr++;
        }
        __syncwarp(full_mask);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        rxor ^= __shfl_down_sync(full_mask, rxor, offset);
        c_wr += __shfl_down_sync(full_mask, c_wr, offset);
        a_wr += __shfl_down_sync(full_mask, a_wr, offset);
        coal += __shfl_down_sync(full_mask, coal, offset);
    }
    if (lane == 0u) {
        atomicXor((unsigned long long*)&stats->read_xor_64, (unsigned long long)rxor);
        atomicAdd((unsigned long long*)&stats->committed_writes, (unsigned long long)c_wr);
        atomicAdd((unsigned long long*)&stats->aborted_writes, (unsigned long long)a_wr);
        atomicAdd((unsigned long long*)&stats->coalesced_writes, (unsigned long long)coal);
    }
}
