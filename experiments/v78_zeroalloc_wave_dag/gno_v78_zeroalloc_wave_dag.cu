/*
 * gno_v78_zeroalloc_wave_dag.cu
 *
 * CUDA Blueprint for v7.8 (GNO-ZEROALLOC-WAVE-DAG):
 *   Zero-Staging Direct-Write CSR Wavefront Cooperative Grid Kernel.
 *   Because RAW, WAW, and WAR edges strictly separate wavefronts (w_j >= w_i + 1),
 *   every TX inside CSR slice [wave_offsets[w], wave_offsets[w+1]) writes directly
 *   into global page memory with 0 bytes of staging buffer and 0 post-wave memcpy.
 *
 * NOTE: physical_gpu_ready = false in CPU-only validation container.
 */

#include <stdint.h>

#ifdef __CUDACC__
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

struct GnoV78DevTx {
    uint16_t src_a, src_b, dst;
    uint8_t  opcode, pad;
    uint64_t a, b;
};

__device__ __forceinline__ uint64_t gno_v78_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__global__ void gno_v78_csr_direct_wave_kernel(
    uint64_t *__restrict__ mem,
    const GnoV78DevTx *__restrict__ txs,
    const uint32_t *__restrict__ wave_offsets,
    const uint32_t *__restrict__ csr_tx_ids,
    uint32_t num_waves,
    uint32_t rounds
) {
    cg::grid_group grid = cg::this_grid();
    uint32_t lane = threadIdx.x;
    if (lane >= 64U) return;

    for (uint32_t w = 0; w < num_waves; ++w) {
        uint32_t s = wave_offsets[w];
        uint32_t e = wave_offsets[w + 1U];
        for (uint32_t k = s + blockIdx.x; k < e; k += gridDim.x) {
            GnoV78DevTx tx = txs[csr_tx_ids[k]];
            uint64_t xa = mem[(size_t)(tx.src_a & 255U) * 64U + lane];
            uint64_t xb = mem[(size_t)(tx.src_b & 255U) * 64U + lane];
            uint64_t x = xa ^ xb;
            if (tx.opcode == 0U) {
                for (uint32_t r = 0; r < rounds; ++r) x = x * tx.a + xb + tx.b;
            } else {
                for (uint32_t r = 0; r < rounds; ++r) x = gno_v78_mix64(x ^ tx.b);
            }
            /* Direct in-place write: guaranteed RAW/WAW/WAR-disjoint within wave w */
            mem[(size_t)(tx.dst & 255U) * 64U + lane] = x;
        }
        grid.sync();
    }
}
#endif
