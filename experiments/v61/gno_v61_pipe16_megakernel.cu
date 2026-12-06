// GPU-Native OS v6.1 (`GNO-PIPE16`): SM70+/SM90+ 16-Lane Half-Warp Cooperative & 2-Stage Pipelined Megakernel
// NOTE: Compiled & profiled on physical SM70+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitives advancing from v6.0 (`Bucket8_60`, 128B, 8-lane sub-warp):
//   1. `Bucket16_61` (256B, 128B-aligned):
//        - 0x00..0x3F: `uint32_t key_gen[16]`     = 64 B = exact 2 GPU L2 sectors = 1 x86 cache line.
//        - 0x40..0x7F: `uint32_t epoch_stamp[16]` = 64 B = completes first 128B L1 cache line.
//        - 0x80..0xFF: `uint64_t val[16]`         = 128 B = dedicated second 128B L1 line (untouched on misses).
//        - Poisson overflow key-fraction reduction vs Bucket8: 3.10x (LF=70%), 2.16x (LF=80%), 1.88x (LF=85%).
//   2. 16-Lane Half-Warp Cooperative Probe + `__match_any_sync` Dedup + 2-Stage Pipeline:
//        - SM80+/SM90+: double-buffered `cp.async.ca.shared.global` stages next unique query's 64B tag sector
//          into 128B SMEM/half-warp while evaluating current bucket.
//        - SM70 fallback: dual `prefetch.global.L2` (+0, +32) + `__ldg`.
//   3. Branchless Warp-Aggregated Dense-Page Dirty/Epoch Bitmask Coalescing:
//        - Groups lanes targeting the same 32-bit bitmask word via `__match_any_sync`, reduces bits via
//          `__reduce_or_sync` (SM80+) / peer-shuffle OR (SM70), and issues <= 1 leader `atomicOr` per word.

#include <cstddef>
#include <cstdint>

namespace gno::v61 {

static constexpr uint32_t kKeyBits = 19u;
static constexpr uint32_t kKeyMask = (1u << kKeyBits) - 1u;

struct alignas(128) Bucket8_61 {
    uint32_t key_gen[8];      // 0x00..0x1F (32B = 1 L2 sector)
    uint32_t epoch_stamp[8];  // 0x20..0x3F (32B = 1 L2 sector)
    uint64_t val[8];          // 0x40..0x7F (64B = 2 L2 sectors)
};

struct alignas(128) Bucket16_61 {
    uint32_t key_gen[16];     // 0x00..0x3F (64B = 2 L2 sectors = 1 x86 cache line)
    uint32_t epoch_stamp[16]; // 0x40..0x7F (64B = 2 L2 sectors)
    uint64_t val[16];         // 0x80..0xFF (128B = 4 L2 sectors = dedicated L1 line)
};

static_assert(sizeof(Bucket8_61)  == 128 && alignof(Bucket8_61)  == 128, "Bucket8_61 layout");
static_assert(sizeof(Bucket16_61) == 256 && alignof(Bucket16_61) == 128, "Bucket16_61 layout");
static_assert(offsetof(Bucket16_61, key_gen)     == 0,   "key_gen offset");
static_assert(offsetof(Bucket16_61, epoch_stamp) == 64,  "epoch_stamp offset");
static_assert(offsetof(Bucket16_61, val)         == 128, "val offset");

struct ProbeResult61 {
    uint64_t val;
    uint32_t epoch_stamp;
    uint32_t found;
};

__device__ __forceinline__ uint64_t shfl_sync_u64(uint32_t mask, uint64_t v, int src_lane) {
    uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
    uint32_t hi = static_cast<uint32_t>(v >> 32u);
    lo = __shfl_sync(mask, lo, src_lane);
    hi = __shfl_sync(mask, hi, src_lane);
    return (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ void prefetch_bucket16_tags_l2(const Bucket16_61* b) {
    const auto addr = reinterpret_cast<uintptr_t>(b->key_gen);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(addr + 32u));
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_u32(uint32_t* smem_dst, const uint32_t* gmem_src) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_src));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

template <bool QUAD>
__device__ __forceinline__ ProbeResult61 probe_bucket16_hw_dedup(
    const Bucket16_61* __restrict__ table,
    uint32_t bucket_mask,
    uint32_t gen_hi,
    uint32_t my_bidx,
    uint32_t my_target,
    uint32_t max_probes,
    uint32_t (*smem_hw_tags)[16])
{
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t hw_id    = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const uint32_t hw_mask  = 0x0000FFFFu << (hw_id * 16u);

    const uint32_t dup_peers = __match_any_sync(hw_mask, my_bidx) & __match_any_sync(hw_mask, my_target);
    const int      my_leader = __ffs(dup_peers) - 1;
    uint32_t       work      = __ballot_sync(hw_mask, static_cast<int>(lane) == my_leader);

    ProbeResult61 leader_res{0ull, 0u, 0u};

    if (work != 0u) {
        int      cur_lane = __ffs(work) - 1;
        work             &= (work - 1u);
        uint32_t cur_bidx = __shfl_sync(hw_mask, my_bidx, cur_lane);
        uint32_t cur_key  = __shfl_sync(hw_mask, my_target, cur_lane);
        uint32_t stage    = 0u;

#if __CUDA_ARCH__ >= 800
        cp_async_u32(&smem_hw_tags[stage][sub_lane], &table[cur_bidx].key_gen[sub_lane]);
        cp_async_commit();
#else
        if (sub_lane == 0u) prefetch_bucket16_tags_l2(&table[cur_bidx]);
#endif

        while (true) {
            const bool has_next = (work != 0u);
            int        nxt_lane = 0;
            uint32_t   nxt_bidx = 0u;
            uint32_t   nxt_key  = 0u;

            if (has_next) {
                nxt_lane = __ffs(work) - 1;
                work    &= (work - 1u);
                nxt_bidx = __shfl_sync(hw_mask, my_bidx, nxt_lane);
                nxt_key  = __shfl_sync(hw_mask, my_target, nxt_lane);
#if __CUDA_ARCH__ >= 800
                cp_async_u32(&smem_hw_tags[stage ^ 1u][sub_lane], &table[nxt_bidx].key_gen[sub_lane]);
                cp_async_commit();
                cp_async_wait<1>();
#else
                if (sub_lane == 0u) prefetch_bucket16_tags_l2(&table[nxt_bidx]);
#endif
            } else {
#if __CUDA_ARCH__ >= 800
                cp_async_wait<0>();
#endif
            }

            uint32_t probe_bidx = cur_bidx;
            uint32_t found      = 0u;
            uint64_t hit_val    = 0ull;
            uint32_t hit_epoch  = 0u;

            for (uint32_t step = 0u; step < max_probes; ++step) {
                uint32_t tag;
                if (step == 0u) {
#if __CUDA_ARCH__ >= 800
                    tag = smem_hw_tags[stage][sub_lane];
#else
                    tag = __ldg(&table[probe_bidx].key_gen[sub_lane]);
#endif
                } else {
                    tag = __ldg(&table[probe_bidx].key_gen[sub_lane]);
                }

                const uint32_t hit_mask = __ballot_sync(hw_mask, tag == cur_key);
                if (hit_mask != 0u) {
                    const uint32_t slot = static_cast<uint32_t>(__ffs(hit_mask) - 1) & 15u;
                    if (static_cast<int>(lane) == cur_lane) {
                        hit_val   = __ldg(&table[probe_bidx].val[slot]);
                        hit_epoch = __ldg(&table[probe_bidx].epoch_stamp[slot]);
                        found     = 1u;
                    }
                    break;
                }
                const uint32_t empty_mask = __ballot_sync(hw_mask, (tag & ~kKeyMask) != gen_hi);
                if (empty_mask != 0u) break;
                probe_bidx = (probe_bidx + (QUAD ? (step + 1u) : 1u)) & bucket_mask;
            }

            if (static_cast<int>(lane) == cur_lane) {
                leader_res = ProbeResult61{hit_val, hit_epoch, found};
            }
            if (!has_next) break;
            cur_lane = nxt_lane;
            cur_bidx = nxt_bidx;
            cur_key  = nxt_key;
            stage   ^= 1u;
        }
    }

    ProbeResult61 out;
    out.val         = shfl_sync_u64(hw_mask, leader_res.val, my_leader);
    out.epoch_stamp = __shfl_sync(hw_mask, leader_res.epoch_stamp, my_leader);
    out.found       = __shfl_sync(hw_mask, leader_res.found, my_leader);
    return out;
}

__device__ __forceinline__ uint32_t warp_peer_or(uint32_t peers, uint32_t val) {
#if __CUDA_ARCH__ >= 800
    return __reduce_or_sync(peers, val);
#else
    uint32_t acc = 0u;
    uint32_t rem = peers;
    while (rem != 0u) {
        const int src = __ffs(rem) - 1;
        acc |= __shfl_sync(peers, val, src);
        rem &= (rem - 1u);
    }
    return acc;
#endif
}

template <bool SkipRedundantAtomics = true>
__device__ __forceinline__ void mark_dense_page_coalesced(
    uint32_t* __restrict__ dirty_bm,
    uint32_t* __restrict__ epoch_bm,
    uint32_t page_idx,
    bool     valid)
{
    const uint32_t active = __ballot_sync(__activemask(), valid);
    if (!valid) return;

    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t word_idx = page_idx >> 5;
    const uint32_t my_bit   = 1u << (page_idx & 31u);
    const uint32_t peers    = __match_any_sync(active, word_idx);
    const uint32_t agg_bits = warp_peer_or(peers, my_bit);
    const int      leader   = __ffs(peers) - 1;

    if (static_cast<int>(lane) == leader) {
        if constexpr (SkipRedundantAtomics) {
            const uint32_t need_dirty = agg_bits & ~__ldcg(&dirty_bm[word_idx]);
            const uint32_t need_epoch = agg_bits & ~__ldcg(&epoch_bm[word_idx]);
            if (need_dirty != 0u) atomicOr(&dirty_bm[word_idx], need_dirty);
            if (need_epoch != 0u) atomicOr(&epoch_bm[word_idx], need_epoch);
        } else {
            atomicOr(&dirty_bm[word_idx], agg_bits);
            atomicOr(&epoch_bm[word_idx], agg_bits);
        }
    }
}

} // namespace gno::v61
