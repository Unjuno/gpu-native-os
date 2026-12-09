// GPU-Native OS v6.9 (`GNO-COMPACT`): SM80+/SM90+ Single-Indirection Dense-Index Write Path
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU primitive incorporated:
//   Replaces the 8 KiB `dense_val_ptr[1024]` pointer table with a 2-byte `uint16_t dense_idx_p1`
//   already co-located in `ExecMeta` (2 KiB shared-memory footprint instead of 8 KiB), computing both
//   `dense_vals[(idx << 9) | off]` and `dense_bms[idx]` via 1-cycle shift-add with zero extra global/shared load.

#include <stdint.h>

#define GNO_V69_NUM_PAGES 1024u

struct GnoV69ExecMeta {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
};

__global__ void gno_v69_compact_dense_write_kernel(
    const uint32_t*       __restrict__ write_keys,
    const uint64_t*       __restrict__ write_vals,
    uint32_t                           n_writes,
    const GnoV69ExecMeta* __restrict__ emeta_global,
    uint64_t*             __restrict__ dense_vals_pool,
    uint64_t*             __restrict__ dense_epoch_bm,
    uint32_t*             __restrict__ sparse_overflow_idx,
    uint32_t*             __restrict__ sparse_overflow_cnt
) {
    __shared__ uint16_t s_dense_idx_p1[GNO_V69_NUM_PAGES];
    for (uint32_t p = threadIdx.x; p < GNO_V69_NUM_PAGES; p += blockDim.x) {
        s_dense_idx_p1[p] = emeta_global[p].dense_idx_p1;
    }
    __syncthreads();

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_writes; i += stride) {
        uint32_t rk = write_keys[i];
        uint32_t pg = rk >> 9;
        uint32_t idx_p1 = (uint32_t)s_dense_idx_p1[pg];
        if (idx_p1 != 0u) {
            uint32_t idx = idx_p1 - 1u;
            uint32_t off = rk & 511u;
            dense_vals_pool[((size_t)idx << 9) | off] = write_vals[i];
            atomicOr((unsigned long long*)&dense_epoch_bm[(idx << 3) | (off >> 6)], 1ULL << (off & 63u));
        } else {
            uint32_t pos = atomicAdd(sparse_overflow_cnt, 1u);
            sparse_overflow_idx[pos] = i;
        }
    }
}
