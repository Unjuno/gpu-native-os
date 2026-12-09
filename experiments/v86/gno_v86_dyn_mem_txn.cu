/*
 * GPU-Native OS v8.6 (GNO-DYNAMIC-PTR-COMPACT-TXN) — CUDA SM80+ Reference Kernel
 * Warp-Aggregated Ballot Slab-Bitmap Allocator (1 atomic per 32-thread warp!)
 * & Generational 64-Bit Handle Indirection + Differential Undo-Log Commit/Abort
 *
 * NOTE: Reference hardware artifact for SM80+ (Ampere/Hopper).
 *       Not executed on CPU-only container (physical_gpu_ready = false).
 */
#include <cuda_runtime.h>
#include <stdint.h>

struct GnoUndoEntry {
    int32_t phys_idx;
    uint64_t old_words[8];
};

/* Warp-aggregated 64-bit slab-bitmap allocator:
 * All active requesting lanes in a 32-thread warp elect a single leader via
 * __activemask() + __ffs(), which claims k slots from a 64-bit free bitmap word
 * in ONE atomicCAS loop (up to 32x fewer global atomics than per-thread CAS). */
__device__ __forceinline__ int32_t gno_v86_warp_ballot_alloc(
    unsigned long long *free_bm,
    int32_t bm_words,
    int32_t cap
) {
    unsigned mask = __activemask();
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    int req_cnt = __popc(mask);
    int my_rank = __popc(mask & ((1u << lane) - 1u));

    int32_t claimed_word = -1;
    unsigned long long claimed_bits = 0ULL;

    if (lane == leader) {
        for (int32_t w = 0; w < bm_words; ++w) {
            unsigned long long cur = free_bm[w];
            while (__popcll(cur) >= req_cnt) {
                /* Extract lowest req_cnt set bits */
                unsigned long long take = 0ULL;
                unsigned long long tmp = cur;
                for (int r = 0; r < req_cnt; ++r) {
                    unsigned long long lsb = tmp & (~tmp + 1ULL);
                    take |= lsb;
                    tmp ^= lsb;
                }
                unsigned long long prev = atomicCAS(&free_bm[w], cur, cur ^ take);
                if (prev == cur) {
                    claimed_word = w;
                    claimed_bits = take;
                    break;
                }
                cur = prev;
            }
            if (claimed_word >= 0) break;
        }
    }

    claimed_word = __shfl_sync(mask, claimed_word, leader);
    claimed_bits = __shfl_sync(mask, claimed_bits, leader);
    if (claimed_word < 0) return -1;

    /* Each lane extracts its my_rank-th set bit from claimed_bits */
    unsigned long long tmp = claimed_bits;
    int bit = -1;
    for (int r = 0; r <= my_rank; ++r) {
        bit = __ffsll((long long)tmp) - 1;
        tmp &= (tmp - 1ULL);
    }
    int32_t phys = (claimed_word << 6) + bit;
    return (phys < cap) ? phys : -1;
}

/* Generational handle validation + differential undo-log write */
__global__ void gno_v86_txn_write_kernel(
    uint64_t *slab,
    const int32_t *h2p,
    const uint32_t *gens,
    const uint64_t *req_handles,
    const uint64_t *deltas,
    uint32_t *dirty_bm,
    GnoUndoEntry *undo_log,
    int32_t *undo_count,
    uint32_t *uaf_reject_cnt,
    int32_t num_reqs,
    int32_t max_slots
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_reqs) return;

    uint64_t h = req_handles[tid];
    uint32_t g = (uint32_t)(h >> 32);
    uint32_t idx = (uint32_t)(h & 0xFFFFFFFFu);

    if (idx >= (uint32_t)max_slots || gens[idx] != g || h2p[idx] < 0) {
        atomicAdd(uaf_reject_cnt, 1u);
        return;
    }

    int32_t p = h2p[idx];
    uint32_t bit = 1u << (p & 31);
    uint32_t old_bm = atomicOr(&dirty_bm[p >> 5], bit);
    uint64_t *dst = slab + (size_t)p * 8ULL;

    if ((old_bm & bit) == 0u) {
        int32_t pos = atomicAdd(undo_count, 1);
        undo_log[pos].phys_idx = p;
        #pragma unroll
        for (int j = 0; j < 8; ++j) undo_log[pos].old_words[j] = dst[j];
    }

    const uint64_t A = 0x9E3779B97F4A7C15ULL;
    const uint64_t B = 0xBF58476D1CE4E5B9ULL;
    uint64_t d = deltas[tid];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dst[j] = ((dst[j] ^ (d + (uint64_t)j)) * A) + B;
    }
}
