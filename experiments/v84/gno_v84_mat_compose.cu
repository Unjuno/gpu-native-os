// gno_v84_mat_compose.cu
// Target: CUDA SM80+ (Ampere/Hopper/Blackwell), exact mod-2^64 8-vector batched SpMV.
// NOTE: Reference CUDA kernel for physical GPU compilation (nvcc -ptx).
// Not executed in CPU-only containers (physical_gpu_ready = false).

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

constexpr uint32_t GNO_BATCH_VECS = 8u;
constexpr uint32_t GNO_BLOCK_THREADS = 256u; // 32 rows per block (256 / 8)

__global__ void __launch_bounds__(GNO_BLOCK_THREADS)
gno_v84_spmv_batch8_u64_kernel(
    uint32_t num_rows,
    const uint32_t* __restrict__ row_ptr,
    const uint32_t* __restrict__ col_idx,
    const uint64_t* __restrict__ vals,
    const uint64_t* __restrict__ x, // [num_cols * 8], AoS-8 layout
    uint64_t* __restrict__ y        // [num_rows * 8], AoS-8 layout
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = tid >> 3;
    if (row >= num_rows) {
        return;
    }

    const uint32_t lane_in_warp = threadIdx.x & 31u;
    const uint32_t lane_in_group = lane_in_warp & 7u;
    const uint32_t group_mask = 0xFFu << (lane_in_warp & ~7u);

    const uint32_t row_start = __ldg(&row_ptr[row]);
    const uint32_t row_end   = __ldg(&row_ptr[row + 1u]);

    uint64_t acc = 0ULL;

    for (uint32_t base = row_start; base < row_end; base += GNO_BATCH_VECS) {
        const uint32_t idx = base + lane_in_group;
        const bool valid = (idx < row_end);

        const uint32_t c_lane = valid ? __ldg(&col_idx[idx]) : 0u;
        const unsigned long long v_lane =
            valid ? static_cast<unsigned long long>(__ldg(&vals[idx])) : 0ULL;

        const uint32_t count = (row_end - base < GNO_BATCH_VECS)
                                   ? (row_end - base)
                                   : GNO_BATCH_VECS;

        #pragma unroll
        for (uint32_t k = 0u; k < GNO_BATCH_VECS; ++k) {
            if (k >= count) {
                break;
            }
            const uint32_t col = __shfl_sync(group_mask, c_lane, static_cast<int>(k), 8);
            const uint64_t val = static_cast<uint64_t>(
                __shfl_sync(group_mask, v_lane, static_cast<int>(k), 8));
            const uint64_t x_val = __ldg(
                &x[static_cast<size_t>(col) * GNO_BATCH_VECS + lane_in_group]);
            acc += val * x_val;
        }
    }

    y[static_cast<size_t>(row) * GNO_BATCH_VECS + lane_in_group] = acc;
}

extern "C" cudaError_t gno_v84_launch_spmv_batch8_u64(
    uint32_t num_rows,
    const uint32_t* d_row_ptr,
    const uint32_t* d_col_idx,
    const uint64_t* d_vals,
    const uint64_t* d_x,
    uint64_t* d_y,
    cudaStream_t stream
) {
    if (num_rows == 0u) {
        return cudaSuccess;
    }
    constexpr uint32_t rows_per_block = GNO_BLOCK_THREADS / GNO_BATCH_VECS;
    const uint32_t grid = (num_rows + rows_per_block - 1u) / rows_per_block;
    gno_v84_spmv_batch8_u64_kernel<<<grid, GNO_BLOCK_THREADS, 0, stream>>>(
        num_rows, d_row_ptr, d_col_idx, d_vals, d_x, d_y);
    return cudaGetLastError();
}
