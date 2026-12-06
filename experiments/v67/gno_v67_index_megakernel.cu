// GPU-Native OS v6.7 (`GNO-INDEX`): SM80+/SM90+ Per-Page Intrusive Slot Chain (`atomicExch`) for O(dirty_on_pg) Page Promotion
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitive incorporated:
//   Eliminates O(P_promoted * N_dirty) quadratic scans during copy-on-write page promotion and parent page
//   materialization by maintaining a lock-free per-page intrusive singly-linked slot chain (`pg_slot_head[1024]`
//   + `slot_next[]`) via `atomicExch`. A single threadblock materializes a 4 KiB page from `root_pages_flat`
//   and replays ONLY the dirty slots belonging to `pg` in O(dirty_on_pg) time.

#include <stdint.h>

#define GNO_V67_WORDS_PER_PAGE 512u
#define GNO_V67_KEY_MASK       ((1u << 19u) - 1u)

__device__ __forceinline__ void gno_v67_push_pg_slot(
    int32_t* __restrict__ pg_slot_head,
    int32_t* __restrict__ slot_next,
    uint32_t              pg,
    int32_t               slot
) {
    int32_t prev = atomicExch(&pg_slot_head[pg], slot);
    slot_next[slot] = prev;
}

__global__ void gno_v67_index_promote_page_kernel(
    uint32_t                     pg,
    const uint64_t* __restrict__ root_pages_flat,
    const int32_t*  __restrict__ parent_pg_head,
    const int32_t*  __restrict__ parent_slot_next,
    const uint32_t* __restrict__ parent_keys,
    const uint64_t* __restrict__ parent_vals,
    const int32_t*  __restrict__ child_pg_head,
    const int32_t*  __restrict__ child_slot_next,
    const uint32_t* __restrict__ child_keys,
    const uint64_t* __restrict__ child_vals,
    uint64_t*       __restrict__ dst_dense_page
) {
    // 1. Coalesced 4 KiB base copy across warp/block lanes
    const uint64_t* src = &root_pages_flat[(size_t)pg << 9];
    for (uint32_t w = threadIdx.x; w < GNO_V67_WORDS_PER_PAGE; w += blockDim.x) {
        dst_dense_page[w] = __ldg(&src[w]);
    }
    __syncthreads();

    // 2. O(dirty_on_pg) replay of parent dirty chain, then child dirty chain (lane 0; typically 1-16 entries)
    if (threadIdx.x == 0u) {
        if (parent_pg_head != nullptr) {
            for (int32_t s = parent_pg_head[pg]; s >= 0; s = parent_slot_next[s]) {
                uint32_t rk = parent_keys[s] & GNO_V67_KEY_MASK;
                dst_dense_page[rk & 511u] = parent_vals[s];
            }
        }
        for (int32_t s = child_pg_head[pg]; s >= 0; s = child_slot_next[s]) {
            uint32_t rk = child_keys[s] & GNO_V67_KEY_MASK;
            dst_dense_page[rk & 511u] = child_vals[s];
        }
    }
}
