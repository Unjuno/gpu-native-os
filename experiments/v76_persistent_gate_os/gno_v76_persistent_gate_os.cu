/*
 * gno_v76_persistent_gate_os.cu
 *
 * Persistent Device-Side Autonomous Gate Blueprint for v7.6 (GNO-PERSISTENT-GATE-OS):
 *   A single persistent cooperative grid inspects O(1) work-volume W and skew S
 *   per epoch and dynamically selects:
 *     - Branch 0 (1-Block Fast Path): W < theta_W (zero grid-wide atomics)
 *     - Branch 1 (Static ASID Partition): S < theta_S (zero steal atomics)
 *     - Branch 2 (Lock-Free Grid Steal): S >= theta_S (adaptive tile batch B)
 *
 * NOTE: physical_gpu_ready = false in CPU-only validation container.
 */

#include <stdint.h>

#ifdef __CUDACC__
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

struct GnoV76DevInst { uint8_t opcode, asid; uint16_t pad; uint32_t pad2; uint64_t a, b; };
struct GnoV76DevTile { uint16_t gp; uint8_t asid, pad; uint32_t slot; };

__device__ __forceinline__ uint64_t gno_v76_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__global__ void gno_v76_persistent_gate_daemon(
    const GnoV76DevInst *__restrict__ ir,
    const uint32_t *__restrict__ asid_off,
    const uint32_t *__restrict__ asid_len,
    const GnoV76DevTile *__restrict__ tiles,
    uint32_t total_tiles,
    uint64_t *__restrict__ dual_slab,
    uint8_t *__restrict__ page_gen,
    uint8_t *__restrict__ page_init,
    uint32_t *__restrict__ next_tile,
    uint32_t selected_branch,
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
        if (selected_branch == 0U) {
            if (blockIdx.x == 0U) {
                for (uint32_t idx = 0; idx < total_tiles; ++idx) {
                    GnoV76DevTile tw = tiles[idx];
                    uint8_t g = page_gen[tw.gp];
                    uint64_t x = page_init[tw.gp] ? dual_slab[(size_t)(tw.slot * 2U + g) * 64U + lane] : 0ULL;
                    for (uint32_t k = 0; k < asid_len[tw.asid]; ++k) {
                        GnoV76DevInst ins = ir[asid_off[tw.asid] + k];
                        x = (ins.opcode == 0U) ? (x * ins.a + ins.b) : gno_v76_mix64(x ^ ins.b);
                    }
                    dual_slab[(size_t)(tw.slot * 2U + (g ^ 1U)) * 64U + lane] = x;
                }
            }
        } else {
            if (blockIdx.x == 0U && lane == 0U) *next_tile = 0U;
            grid.sync();
            for (;;) {
                if (lane == 0U) s_start = atomicAdd(next_tile, steal_batch);
                __syncthreads();
                uint32_t start = s_start;
                if (start >= total_tiles) break;
                uint32_t end = (start + steal_batch < total_tiles) ? (start + steal_batch) : total_tiles;
                for (uint32_t idx = start; idx < end; ++idx) {
                    GnoV76DevTile tw = tiles[idx];
                    uint8_t g = page_gen[tw.gp];
                    uint64_t x = page_init[tw.gp] ? dual_slab[(size_t)(tw.slot * 2U + g) * 64U + lane] : 0ULL;
                    for (uint32_t k = 0; k < asid_len[tw.asid]; ++k) {
                        GnoV76DevInst ins = ir[asid_off[tw.asid] + k];
                        x = (ins.opcode == 0U) ? (x * ins.a + ins.b) : gno_v76_mix64(x ^ ins.b);
                    }
                    dual_slab[(size_t)(tw.slot * 2U + (g ^ 1U)) * 64U + lane] = x;
                }
            }
        }
        grid.sync();
        int32_t f_asid = (t == fault_tick_a) ? 1 : ((t == fault_tick_b) ? 3 : -1);
        uint32_t gid = blockIdx.x * blockDim.x + lane;
        for (uint32_t idx = gid; idx < total_tiles; idx += gridDim.x * blockDim.x) {
            if ((int32_t)tiles[idx].asid != f_asid) {
                page_gen[tiles[idx].gp] ^= 1U;
                page_init[tiles[idx].gp] = 1U;
            }
        }
        grid.sync();
    }
}
#endif
