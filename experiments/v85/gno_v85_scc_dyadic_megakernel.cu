/*
 * gno_v85_scc_dyadic_megakernel.cu — CUDA Design Specification (v8.5 GNO-SCC-DYADIC-IR)
 *
 * STATUS: DESIGN SPECIFICATION ONLY (physical_gpu_ready = false).
 * This file was NOT compiled with nvcc or executed on physical GPU hardware in
 * this CPU-only research container. All empirical measurements in experiments/v85/
 * come from the CPU-emulated AVX-512DQ / scalar C kernel (gno_v85_scc_dyadic.c).
 *
 * Architecture:
 *   Phase 1 (Host / Warp-0 Compile):
 *     - Build 1-iteration exact Z/2^64Z affine transition matrix M (d x d).
 *     - Tarjan SCC + topological condensation -> block-triangular SCC layout
 *       with reachable block list R = {(i, j) | SCC_j reaches SCC_i}.
 *     - Compute shared dyadic power basis P_p = M^{2^p} for p = 0..ceil(log2(T_max))
 *       using block-triangular SCC squaring (only reachable pairs computed).
 *   Phase 2A (SCC Dyadic Warp-Compacted Apply — high unique T_b):
 *     - For each bit p = 0..n_bits-1:
 *       - Warp computes active_mask = __ballot_sync(0xFFFFFFFF, (T_lane >> p) & 1).
 *       - If active_mask == 0, skip bit p completely (zero warp waste).
 *       - Load sparse reachable SCC blocks of P_p into SMEM once per CTA.
 *       - Active lanes apply block-triangular SCC GEMV in reverse topological
 *         order (sinks -> sources) directly on per-lane register slices.
 *   Phase 2B (SCC Unique-T Bucketed Apply — low unique T_b, high popcount):
 *     - Sort/group lanes by exact T_b (radix sort in CTA SMEM / global).
 *     - For each unique T_u, warp cooperatively composes M^{T_u} from P_p
 *       in O(popcount(T_u) * sum_reach d_i d_k d_j), then applies 1 matrix
 *       per lane in the bucket (amortizing popcount(T_u) passes down to 1).
 */

#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define GNO_HD __host__ __device__ __forceinline__
#else
#define GNO_HD static inline
#endif

#define GNO_V85_CU_MAX_DIM  64u
#define GNO_V85_CU_MAX_BITS 16u

struct GnoV85CuReachBlock {
    uint16_t dst_scc;
    uint16_t src_scc;
    uint32_t offset_words; /* offset inside P_p packed block buffer */
};

struct GnoV85CuSccMeta {
    uint16_t start_reg;
    uint16_t dim;
    uint16_t row_block_begin;
    uint16_t row_block_end;
};

#ifdef __CUDACC__
/*
 * Warp-cooperative SCC dyadic apply kernel (design spec).
 * Each thread lane owns 1 OS context b with divergent trip count T_b.
 */
__global__ void gno_v85_scc_dyadic_warp_kernel(
    const uint64_t * __restrict__ dyadic_basis_blocks, /* [n_bits][total_block_words] */
    uint32_t total_block_words,
    const GnoV85CuSccMeta * __restrict__ sccs,
    uint32_t n_sccs,
    const GnoV85CuReachBlock * __restrict__ reach_blocks,
    const uint32_t * __restrict__ trip_counts,
    uint32_t n_bits,
    uint64_t * __restrict__ state_soa, /* [active_dim][B] */
    uint32_t B
) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = (b < B) ? trip_counts[b] : 0u;

    for (uint32_t p = 0u; p < n_bits; p++) {
        unsigned bit = (t >> p) & 1u;
        unsigned active_mask = __ballot_sync(0xFFFFFFFFu, bit != 0u);
        if (active_mask == 0u) continue; /* Entire warp skips bit p */

        const uint64_t *P_p = dyadic_basis_blocks + (size_t)p * total_block_words;
        if (bit != 0u && b < B) {
            /* Reverse topological order allows safe in-place sink updates */
            for (int ii = (int)n_sccs - 1; ii >= 0; ii--) {
                GnoV85CuSccMeta mi = sccs[ii];
                uint64_t acc[GNO_V85_CU_MAX_DIM];
                for (uint32_t r = 0u; r < mi.dim; r++) acc[r] = 0ULL;

                for (uint32_t rb = mi.row_block_begin; rb < mi.row_block_end; rb++) {
                    GnoV85CuReachBlock blk = reach_blocks[rb];
                    GnoV85CuSccMeta mj = sccs[blk.src_scc];
                    const uint64_t *W = P_p + blk.offset_words;
                    for (uint32_t r = 0u; r < mi.dim; r++) {
                        uint64_t sum = acc[r];
                        for (uint32_t c = 0u; c < mj.dim; c++) {
                            uint64_t x = state_soa[(size_t)(mj.start_reg + c) * B + b];
                            sum += W[r * mj.dim + c] * x; /* exact mod 2^64 */
                        }
                        acc[r] = sum;
                    }
                }
                for (uint32_t r = 0u; r < mi.dim; r++) {
                    state_soa[(size_t)(mi.start_reg + r) * B + b] = acc[r];
                }
            }
        }
        __syncwarp();
    }
}
#endif
