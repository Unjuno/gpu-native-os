/*
 * gno_v82_dirty_inplace_os.cu
 *
 * CUDA Blueprint for v8.2 (GNO-OS-V82-DIRTY-INPLACE):
 *   Dirty-Row-Only Partial In-Place Dyadic State Update using Per-Thread Register
 *   Accumulation (Zero Global-Memory Traffic on Identity Rows, Zero WAR Hazard).
 *
 * NOTE: physical_gpu_ready = false in CPU-only validation container.
 */

#include <stdint.h>

#ifdef __CUDACC__
__global__ void gno_v82_dirty_inplace_kernel(
    uint64_t *__restrict__ live_soa,
    const uint32_t *__restrict__ dirty_rows,
    uint32_t n_dirty,
    const uint32_t *__restrict__ row_off,
    const uint16_t *__restrict__ col_idx,
    const uint64_t *__restrict__ vals,
    const uint64_t *__restrict__ bias,
    uint32_t batch
) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    /* Register-buffered dirty rows avoid WAR hazards without touching identity rows */
    uint64_t reg_out[32];
    for (uint32_t i = 0; i < n_dirty; ++i) {
        uint32_t r = dirty_rows[i];
        uint64_t acc = bias[r];
        uint32_t s = row_off[r], e = row_off[r + 1U];
        for (uint32_t p = s; p < e; ++p) {
            acc += vals[p] * live_soa[(size_t)col_idx[p] * batch + b];
        }
        reg_out[i] = acc;
    }
    for (uint32_t i = 0; i < n_dirty; ++i) {
        live_soa[(size_t)dirty_rows[i] * batch + b] = reg_out[i];
    }
}
#endif
