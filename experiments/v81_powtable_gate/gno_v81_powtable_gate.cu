/*
 * gno_v81_powtable_gate.cu
 *
 * CUDA Blueprint for v8.1 (GNO-OS-V81-POWTABLE-GATE):
 *   Persistent GPU-Native OS Kernel with Precomputed Dyadic Power Table
 *   (P_0..P_4 = M^{2^0}..M^{2^4}) in Constant/Shared Memory and Zero Runtime Matmuls.
 *
 * NOTE: physical_gpu_ready = false in CPU-only validation container.
 */

#include <stdint.h>

#ifdef __CUDACC__
__global__ void gno_v81_dyadic_apply_kernel(
    const uint64_t *__restrict__ src_soa,
    uint64_t *__restrict__ dst_soa,
    const uint32_t *__restrict__ row_off,
    const uint16_t *__restrict__ col_idx,
    const uint64_t *__restrict__ vals,
    const uint64_t *__restrict__ bias,
    uint32_t batch
) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    for (uint32_t r = 0; r < 32U; ++r) {
        uint64_t acc = bias[r];
        uint32_t s = row_off[r], e = row_off[r + 1U];
        for (uint32_t p = s; p < e; ++p) {
            acc += vals[p] * src_soa[(size_t)col_idx[p] * batch + b];
        }
        dst_soa[(size_t)r * batch + b] = acc;
    }
}
#endif
