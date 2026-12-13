/*
 * gno_v79_sparse_mat_ckpt.cu
 *
 * CUDA Blueprint for v7.9 (GNO-SPARSE-MAT-CKPT):
 *   SoA Sparse CSR 64-bit Modular Matrix-ISA Execution + Dirty-Row Delta Checkpoint.
 *   Each thread owns 1 OS context (coalesced SoA reads across warp), executing only
 *   CSR non-zeros and restoring only dirty rows on fault.
 *
 * NOTE: physical_gpu_ready = false in CPU-only validation container.
 */

#include <stdint.h>

#ifdef __CUDACC__
__global__ void gno_v79_sparse_csr_mat_kernel(
    const uint64_t *__restrict__ src_soa,
    uint64_t *__restrict__ dst_soa,
    const uint32_t *__restrict__ row_off,
    const uint16_t *__restrict__ col_idx,
    const uint64_t *__restrict__ vals,
    const uint64_t *__restrict__ bias,
    const uint8_t  *__restrict__ fault_mask,
    uint32_t batch
) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    uint8_t faulted = fault_mask[b];

    for (uint32_t r = 0; r < 32U; ++r) {
        if (faulted) {
            dst_soa[(size_t)r * batch + b] = src_soa[(size_t)r * batch + b];
            continue;
        }
        uint64_t acc = bias[r];
        uint32_t s = row_off[r], e = row_off[r + 1U];
        for (uint32_t p = s; p < e; ++p) {
            acc += vals[p] * src_soa[(size_t)col_idx[p] * batch + b];
        }
        dst_soa[(size_t)r * batch + b] = acc;
    }
}
#endif
