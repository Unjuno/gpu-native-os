// GPU-Native OS v6.3 (`GNO-MAT-EVO`): SM70+/SM90+ Sparse Delta-CSR Matrix ISA Megakernel
// NOTE: `physical_gpu_ready = false` in CPU-only sandbox; emitted for physical GPU ncu profiling only.

#include <stdint.h>

struct SparseDeltaBlockDev {
    uint8_t  num_dirty_rows;
    uint8_t  dirty_row[16];
    uint16_t row_ptr[17];
    uint8_t  col_idx[289];
    uint64_t coeffs[289];
};

__global__ void gno_v63_sparse_delta_warp_kernel(
    const SparseDeltaBlockDev* __restrict__ blocks,
    uint32_t num_blocks,
    uint64_t* __restrict__ reg_soa,
    uint32_t num_procs
) {
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_procs) return;

    uint64_t s[17];
    #pragma unroll
    for (int r = 0; r < 16; r++) s[r] = reg_soa[(size_t)r * num_procs + pid];
    s[16] = 1ULL;

    for (uint32_t b = 0u; b < num_blocks; b++) {
        const SparseDeltaBlockDev& blk = blocks[b];
        uint64_t tmp[16];
        for (uint8_t di = 0u; di < blk.num_dirty_rows; di++) {
            uint8_t r = blk.dirty_row[di];
            uint64_t acc = s[r];
            for (uint16_t nz = blk.row_ptr[di]; nz < blk.row_ptr[di + 1u]; nz++) {
                acc += s[blk.col_idx[nz]] * blk.coeffs[nz];
            }
            tmp[di] = acc;
        }
        for (uint8_t di = 0u; di < blk.num_dirty_rows; di++) {
            s[blk.dirty_row[di]] = tmp[di];
        }
    }
    #pragma unroll
    for (int r = 0; r < 16; r++) reg_soa[(size_t)r * num_procs + pid] = s[r];
}
