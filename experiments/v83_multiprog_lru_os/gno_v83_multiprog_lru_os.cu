// Companion CUDA Architecture Blueprint for GNO-OS-V83-MULTIPROG-LRU
// NOTE: This file is an uncompiled architectural blueprint (physical_gpu_ready = false;
// no nvcc / CUDA hardware is present in the verification container).
//
// Mapping of GNO-OS-V83-MULTIPROG-LRU to a physical GPU:
// - Constant/Global Plan Table: 8-slot CachedPlanV83 array resident in device L2 / constant cache.
//   Slot metadata tags (prog_id, prog_version, last_access_clock, valid) occupy 256 bytes total
//   and are scanned in parallel by lane 0..7 of a warp via __ballot_sync / __shfl_sync.
// - Dirty-row partial in-place commit: each thread block maps 128 state lanes (4 warps) across
//   only `n_dirty_rows` rows, staging outputs in per-block shared memory (`__shared__ uint64_t dirty_tmp[32][128]`)
//   to eliminate WAR hazards before committing back to global state memory.

#include <stdint.h>

#ifdef __CUDACC__
#include "kernel_abi_v83.h"

__global__ void gno_v83_apply_dyadic_dirty_kernel(
    uint64_t * __restrict__ state,
    const CachedPlanV83 * __restrict__ plan,
    uint32_t pow_idx
) {
    __shared__ uint64_t dirty_tmp[GNO_V83_ROWS][GNO_V83_LANES];
    const uint32_t lane = threadIdx.x; // 0..127
    if (lane >= GNO_V83_LANES) return;

    const uint32_t n_dirty = plan->n_dirty_rows;
    for (uint32_t idx = 0; idx < n_dirty; ++idx) {
        const uint32_t r = plan->dirty_rows[idx];
        const uint32_t nnz = plan->pow_row_nnz[pow_idx][r];
        uint64_t acc = 0ULL;
        for (uint32_t k = 0; k < nnz; ++k) {
            const uint32_t c = plan->pow_row_cols[pow_idx][r][k];
            acc += plan->pow_mat[pow_idx][r][c] * state[c * GNO_V83_LANES + lane];
        }
        dirty_tmp[idx][lane] = acc;
    }
    __syncthreads();

    for (uint32_t idx = 0; idx < n_dirty; ++idx) {
        const uint32_t r = plan->dirty_rows[idx];
        state[r * GNO_V83_LANES + lane] = dirty_tmp[idx][lane];
    }
}
#endif
