/*
 * GNO-SCC-TRIANGULAR-IR v8.4 — GPU Megakernel Design Specification
 * Status: DESIGN SPEC ONLY (physical_gpu_ready = false; not compiled with nvcc or benchmarked on GPU).
 *
 * Maps the Tarjan SCC condensation DAG onto GPU execution:
 *   - Block-triangular squaring M^T mod 2^64 runs per reachable (i, j) block in shared memory.
 *   - Batch apply S' = A * S + b executes in reverse topological level order (wave-front barrier
 *     between DAG depths only, zero inter-block sync among SCCs at the same topological depth).
 */
#include <stdint.h>

#ifdef __CUDACC__
__global__ void gno_v84_scc_level_apply_kernel(
    const uint64_t * __restrict__ A_pool,
    const uint64_t * __restrict__ b_vec,
    const uint16_t * __restrict__ blk_off,
    const uint64_t * __restrict__ reach_mask,
    const uint8_t  * __restrict__ scc_regs,
    const uint8_t  * __restrict__ scc_dim,
    const uint8_t  * __restrict__ level_sccs,
    uint64_t       * __restrict__ S,
    uint32_t B
) {
    /* blockIdx.y = SCC within current reverse-topological wave-front level */
    uint32_t i = (uint32_t)level_sccs[blockIdx.y];
    uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= B) return;

    uint32_t di = (uint32_t)scc_dim[i];
    uint64_t ri = reach_mask[i];
    uint64_t out_reg[64];

    for (uint32_t r = 0u; r < di; r++) {
        uint64_t acc = b_vec[i * 64u + r];
        uint64_t jm = ri;
        while (jm != 0ULL) {
            uint32_t j = (uint32_t)__ffsll((long long)jm) - 1u;
            uint32_t dj = (uint32_t)scc_dim[j];
            const uint64_t *Aij = &A_pool[blk_off[i * 64u + j] + r * dj];
            for (uint32_t c = 0u; c < dj; c++) {
                acc += Aij[c] * S[(size_t)scc_regs[j * 64u + c] * B + lane];
            }
            jm &= (jm - 1ULL);
        }
        out_reg[r] = acc;
    }
    for (uint32_t r = 0u; r < di; r++) {
        S[(size_t)scc_regs[i * 64u + r] * B + lane] = out_reg[r];
    }
}
#endif
