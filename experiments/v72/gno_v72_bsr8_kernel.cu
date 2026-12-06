/*
 * GPU-Native OS v7.2 (`GNO-BSR-CODEGEN`) -- Reference CUDA SM80+ BSR-8x8 Kernel
 * Hardware honesty: Reference GPU backend (physical_gpu_ready = false in CPU CI container).
 *
 * Maps 1 warp (32 threads) = 4 groups of 8 lanes; each 8-lane sub-warp computes 2 rows
 * of an 8x8 block row using warp-level shuffle reduction (`__shfl_down_sync`) with exact
 * 64-bit unsigned integer wraparound semantics matching the C/AVX-512DQ & Python oracle.
 */
#include <stdint.h>

extern "C" __global__ void gno_v72_bsr8_spmv_u64(
    int32_t nb,
    const int32_t *__restrict__ bsr_row_ptr,
    const int32_t *__restrict__ bsr_col_idx,
    const uint64_t *__restrict__ bsr_vals,
    const uint64_t *__restrict__ x,
    uint64_t *__restrict__ y
) {
    int32_t br = blockIdx.x;
    if (br >= nb) return;

    int32_t lane = threadIdx.x & 7;        /* column 0..7 within 8x8 tile */
    int32_t local_row = threadIdx.x >> 3;  /* row 0..7 within 8x8 tile (blockDim.x == 64) */
    if (local_row >= 8) return;

    uint64_t acc = 0ULL;
    int32_t start = bsr_row_ptr[br];
    int32_t end = bsr_row_ptr[br + 1];

    for (int32_t bp = start; bp < end; ++bp) {
        int32_t bc = bsr_col_idx[bp];
        uint64_t a_val = bsr_vals[(size_t)bp * 64ULL + (size_t)local_row * 8ULL + (size_t)lane];
        uint64_t x_val = x[(size_t)bc * 8ULL + (size_t)lane];
        acc += a_val * x_val;
    }

    /* 8-lane butterfly reduction within warp (mask 0xffffffff, width 8) */
    acc += __shfl_down_sync(0xffffffffU, acc, 4, 8);
    acc += __shfl_down_sync(0xffffffffU, acc, 2, 8);
    acc += __shfl_down_sync(0xffffffffU, acc, 1, 8);

    if (lane == 0) {
        y[(size_t)br * 8ULL + (size_t)local_row] = acc;
    }
}
