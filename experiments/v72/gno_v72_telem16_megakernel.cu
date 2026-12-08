/* GPU-Native OS v7.2 (`GNO-TELEM16`) Structural CUDA SM80+/SM90+ Reference Megakernel
 *
 * NOTE: Reference structural mapping only. Not executed on physical GPU hardware
 * in the CPU-only sandbox (`physical_gpu_ready = false`).
 *
 * 1-to-1 architectural correspondence with `v72_kernel_part{1..4}.inc`:
 *   - H1 (`p0_simd_rw_mode = 1`): Gen-1 Phase-0 producer warps run branchless
 *     `__ballot_sync` + `__match_any_sync` R/W partition & exact hazard detection,
 *     followed by coalesced `sector_bm` read filtering (`parent_pa == nullptr`).
 *   - H2b (`ipc_rec_batch_mode = 1`): Recovery Phase-A warps hash 32 checkpoint keys
 *     in parallel (1 key/lane), issue coalesced bucket prefetches, and pass prehashed
 *     bucket indices directly to sparse recovery insert (zero duplicate hashes).
 *   - H3 (`telem_adapt_mode = 1`): Phase-1 consumer blocks read Phase-0 parent
 *     telemetry (`dense_cnt`, `active_pages`) from global/SMEM metadata and dynamically
 *     lower `promote_thresh` (`16 -> 8`) for hot-dense working sets without regime IDs.
 */
#include <stdint.h>

#if defined(__CUDACC__)

__device__ __forceinline__ uint32_t gno_v72_hash_bucket(uint32_t rk, uint32_t bucket_mask) {
    uint32_t x = rk * 0x9E3779B1u;
    x ^= x >> 16;
    return x & bucket_mask;
}

__device__ __forceinline__ int gno_v72_warp_rwhaz_partition32(
    uint32_t ko, uint32_t *out_is_write, uint32_t *out_rk
) {
    const uint32_t key_mask = (1u << 19u) - 1u;
    uint32_t is_w = (ko >> 31u) & 1u;
    uint32_t rk   = ko & key_mask;
    *out_is_write = is_w;
    *out_rk       = rk;

    unsigned w_mask = __ballot_sync(0xFFFFFFFFu, is_w != 0u);
    unsigned r_mask = ~w_mask;
    if (w_mask == 0u || r_mask == 0u) return 0;

    unsigned same_key = __match_any_sync(0xFFFFFFFFu, rk);
    int lane_haz = ((same_key & w_mask) != 0u) && ((same_key & r_mask) != 0u);
    return __any_sync(0xFFFFFFFFu, lane_haz);
}

__device__ __forceinline__ uint32_t gno_v72_telem_promote_thresh(
    uint32_t base_thresh, uint32_t parent_dense_cnt, uint32_t parent_active_pages
) {
    uint32_t parent_sparse = (parent_active_pages > parent_dense_cnt)
        ? (parent_active_pages - parent_dense_cnt) : 0u;
    if (parent_dense_cnt > 0u && parent_sparse < 32u && base_thresh > 8u) {
        return base_thresh >> 1u;
    }
    return base_thresh;
}

__global__ void gno_v72_telem16_rec_chunk_hash_kernel(
    const uint32_t * __restrict__ ckpt_keys,
    uint32_t * __restrict__ out_bucket_idx,
    uint32_t n_recs,
    uint32_t bucket_mask
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_recs) {
        out_bucket_idx[tid] = gno_v72_hash_bucket(ckpt_keys[tid], bucket_mask);
    }
}

#endif /* __CUDACC__ */
