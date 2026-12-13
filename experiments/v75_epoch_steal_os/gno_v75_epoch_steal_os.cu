/*
 * gno_v75_epoch_steal_os.cu
 *
 * CUDA Megakernel Blueprint for v7.5 (GNO-EPOCH-STEAL-OS):
 *   1. Zero-Copy Dual-Generation Per-Page CoW Slab (0 CoW memcpy, 0 compaction memcpy)
 *   2. Grid-Wide Lock-Free Page-Tile Work-Stealing across Skewed ASIDs (atomicAdd batch B)
 *   3. O(1) Generation-Bit Commit / Fault Rollback (Cooperative Grid Sync)
 *
 * NOTE: physical_gpu_ready = false in CPU-only validation container.
 */

#include <stdint.h>

#ifdef __CUDACC__
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

struct GnoV75DeviceInst {
    uint8_t opcode, asid;
    uint16_t pad;
    uint32_t pad2;
    uint64_t a, b;
};

struct GnoV75DeviceTile {
    uint16_t gp;
    uint8_t  asid;
    uint8_t  pad;
    uint32_t slot;
};

__device__ __forceinline__ uint64_t gno_v75_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__global__ void gno_v75_epoch_steal_kernel(
    const GnoV75DeviceInst *__restrict__ ir,
    const uint32_t *__restrict__ asid_off,
    const uint32_t *__restrict__ asid_len,
    const GnoV75DeviceTile *__restrict__ tiles,
    uint32_t total_tiles,
    uint64_t *__restrict__ dual_slab,
    uint8_t *__restrict__ page_gen,
    uint8_t *__restrict__ page_init,
    uint32_t *__restrict__ next_tile,
    uint32_t steal_batch,
    uint32_t num_ticks,
    uint32_t fault_tick_a,
    uint32_t fault_tick_b
) {
    cg::grid_group grid = cg::this_grid();
    uint32_t lane = threadIdx.x;
    if (lane >= 64U) return;

    __shared__ uint32_t s_start;

    for (uint32_t t = 0; t < num_ticks; ++t) {
        if (blockIdx.x == 0 && lane == 0) *next_tile = 0U;
        grid.sync();

        for (;;) {
            if (lane == 0) s_start = atomicAdd(next_tile, steal_batch);
            __syncthreads();
            uint32_t start = s_start;
            if (start >= total_tiles) break;
            uint32_t end = start + steal_batch;
            if (end > total_tiles) end = total_tiles;

            for (uint32_t idx = start; idx < end; ++idx) {
                GnoV75DeviceTile tw = tiles[idx];
                uint8_t g = page_gen[tw.gp];
                uint64_t x = page_init[tw.gp] ? dual_slab[(size_t)(tw.slot * 2U + g) * 64U + lane] : 0ULL;
                uint32_t off = asid_off[tw.asid];
                uint32_t len = asid_len[tw.asid];
                for (uint32_t k = 0; k < len; ++k) {
                    GnoV75DeviceInst ins = ir[off + k];
                    x = (ins.opcode == 0U) ? (x * ins.a + ins.b) : gno_v75_mix64(x ^ ins.b);
                }
                dual_slab[(size_t)(tw.slot * 2U + (g ^ 1U)) * 64U + lane] = x;
            }
        }
        grid.sync();

        /* O(1)-data generation-bit commit; faulting ASID skips flip (zero-copy rollback) */
        int32_t f_asid = (t == fault_tick_a) ? 1 : ((t == fault_tick_b) ? 3 : -1);
        uint32_t gid = blockIdx.x * blockDim.x + lane;
        for (uint32_t idx = gid; idx < total_tiles; idx += gridDim.x * blockDim.x) {
            GnoV75DeviceTile tw = tiles[idx];
            if ((int32_t)tw.asid != f_asid) {
                page_gen[tw.gp] ^= 1U;
                page_init[tw.gp] = 1U;
            }
        }
        grid.sync();
    }
}
#endif
