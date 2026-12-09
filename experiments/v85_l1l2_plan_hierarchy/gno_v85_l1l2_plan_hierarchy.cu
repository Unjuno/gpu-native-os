// Companion CUDA Architecture Blueprint for GNO-OS-V85-L1L2-PLAN-HIERARCHY
// NOTE: Uncompiled architectural blueprint (physical_gpu_ready = false; no nvcc/CUDA GPU in container).
//
// Physical GPU Memory Hierarchy Mapping:
// - L1PlanV85[8] (~500 KB): Resident in GPU L2 cache / persistent constant cache for hot programs.
// - L2CompactPlanV85[32] (~128 KB): Compact sparse CSR dyadic plans (<=64 nnz/power, ~4 KB/slot)
//   fit entirely inside on-chip L2 SRAM alongside L1, enabling 4x working-set capacity (32 programs)
//   with zero runtime 32x32 matmul recompilation on L2 hits.

#include <stdint.h>

#ifdef __CUDACC__
#include "kernel_abi_v85.h"

__global__ void gno_v85_apply_l2_compact_kernel(
    uint64_t * __restrict__ state,
    const L2CompactPlanV85 * __restrict__ plan,
    uint32_t pow_idx
) {
    __shared__ uint64_t dirty_tmp[GNO_V85_ROWS][GNO_V85_LANES];
    const uint32_t lane = threadIdx.x;
    if (lane >= GNO_V85_LANES) return;

    const uint32_t n_dirty = plan->n_dirty_rows;
    for (uint32_t idx = 0; idx < n_dirty; ++idx) {
        dirty_tmp[idx][lane] = 0ULL;
    }
    const uint16_t nnz = plan->pow_nnz[pow_idx];
    for (uint16_t k = 0; k < nnz; ++k) {
        const uint32_t didx = plan->pow_rows[pow_idx][k];
        const uint32_t c = plan->pow_cols[pow_idx][k];
        dirty_tmp[didx][lane] += plan->pow_vals[pow_idx][k] * state[c * GNO_V85_LANES + lane];
    }
    __syncthreads();
    for (uint32_t idx = 0; idx < n_dirty; ++idx) {
        state[plan->dirty_rows[idx] * GNO_V85_LANES + lane] = dirty_tmp[idx][lane];
    }
}
#endif
