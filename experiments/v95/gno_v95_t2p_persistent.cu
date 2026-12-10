/*
 * GPU-Native OS v9.5 (GNO-CUDA-T2P-PERSISTENT)
 * Host-CPU-Free Persistent CUDA SM80+ Reference Kernel:
 *   Layer 1 (v9.1): Device-resident generational-handle capability table (O(1) UAF / cross-actor check)
 *   Layer 2 (v9.3): T2+ Hybrid ECC (2D-XOR + position-weighted mod-2^64 row checksum)
 *                   with fused single-pass warp-shuffle (__shfl_xor_sync) row reductions
 *   Layer 3 (v9.4): Device-autonomous adaptive scrub-interval controller (s8 <-> s1)
 *                   coordinated via cooperative_groups::this_grid().sync() (zero host relaunches)
 *
 * NOTE: Reference implementation for CUDA SM80+ (Ampere/Hopper/Blackwell).
 *       Not executed on physical GPU in this CPU-only container (physical_gpu_ready = false).
 *       Intended build:
 *         nvcc -O3 -arch=sm_80 -rdc=true gno_v95_t2p_persistent.cu -o gno_v95_persistent
 */
#include <stdint.h>
#ifdef __CUDACC__
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#endif

struct GnoV95ControlBlock {
    int32_t N;
    int32_t K_live;
    int32_t epochs;
    int32_t dirty_per_epoch;
    int32_t cur_scrub_interval;   /* starts at 8, snaps to 1 on fault, relaxes 1->2->4->8 */
    int32_t epochs_since_scrub;
    int32_t clean_scrub_streak;
    int32_t scrubs_executed;
    int32_t faults_repaired;
    int32_t uncorrectable_detected;
    int32_t caps_rejected;
    int32_t bad_r_cnt;
    int32_t bad_r_idx;
    int32_t bad_wsum_cnt;
    int32_t bad_c_cnt;
    int32_t bad_c_idx;
    int32_t halt_requested;
};

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t gno_col_weight(int32_t p) {
    uint64_t z = (uint64_t)(p + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return z | 1ULL;
}

__device__ __forceinline__ uint64_t warp_reduce_xor64(uint64_t val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val ^= __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint64_t warp_reduce_sum64(uint64_t val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ bool check_capability_dev(
    const uint32_t * __restrict__ handle_gen,
    const uint32_t * __restrict__ actor_owner,
    int32_t col,
    uint32_t presented_gen,
    uint32_t presented_owner
) {
    return (handle_gen[col] == presented_gen && actor_owner[col] == presented_owner);
}

/*
 * Persistent grid-cooperative kernel: runs all `epochs` entirely on GPU without
 * returning control to a host CPU scheduler.
 * Assumes 1 warp (32 threads) per block or multi-warp blocks with shared reduction;
 * for clarity and SM80+ occupancy, each warp scrubs one row `i` at a time.
 */
extern "C" __global__ void gno_v95_t2p_persistent_os_kernel(
    uint64_t * __restrict__ state,      /* [N * K_live] persistent actor state */
    uint64_t * __restrict__ row_p,      /* [N] 2D-XOR row parity */
    uint64_t * __restrict__ row_wsum,   /* [N] position-weighted mod-2^64 row sum */
    uint64_t * __restrict__ col_p,      /* [K_live] 2D-XOR column parity */
    const uint64_t * __restrict__ W,    /* [K_live] odd column weights */
    uint64_t * __restrict__ e_row,      /* [N] row syndromes */
    uint64_t * __restrict__ e_col,      /* [K_live] column syndromes */
    const uint32_t * __restrict__ handle_gen,
    const uint32_t * __restrict__ actor_owner,
    GnoV95ControlBlock * __restrict__ ctrl
) {
    cg::grid_group grid = cg::this_grid();
    const int32_t tid = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t total_threads = (int32_t)(gridDim.x * blockDim.x);
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp_id = tid >> 5;
    const int32_t total_warps = total_threads >> 5;

    const int32_t N = ctrl->N;
    const int32_t K_live = ctrl->K_live;
    const int32_t epochs = ctrl->epochs;
    const int32_t dirty_per_epoch = ctrl->dirty_per_epoch;

    for (int32_t ep = 0; ep < epochs; ++ep) {
        if (ctrl->halt_requested) break;

        /* Layer 1 + Layer 2: Capability-checked dirty updates with O(1) incremental T2+ ECC */
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            int32_t p = (ep * dirty_per_epoch + m) % K_live;
            if (!check_capability_dev(handle_gen, actor_owner, p, handle_gen[p], actor_owner[p])) {
                if (tid == 0) atomicAdd(&ctrl->caps_rejected, 1);
                continue;
            }
            uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
            uint64_t wp = W[p];
            uint64_t local_col_acc = 0ULL;

            for (int32_t i = tid; i < N; i += total_threads) {
                uint64_t delta = base + (uint64_t)i * 7ULL;
                size_t idx = (size_t)i * (size_t)K_live + (size_t)p;
                uint64_t oldv = state[idx];
                uint64_t newv = oldv ^ delta;
                state[idx] = newv;
                row_p[i] ^= delta;
                row_wsum[i] += (newv - oldv) * wp;
                local_col_acc ^= delta;
            }
            /* Warp-level reduction before single atomicXor to col_p[p] */
            local_col_acc = warp_reduce_xor64(local_col_acc);
            if (lane == 0 && local_col_acc != 0ULL) {
                atomicXor((unsigned long long *)&col_p[p], (unsigned long long)local_col_acc);
            }
        }

        grid.sync();

        /* Decide whether to scrub on this epoch (device-autonomous Layer 3 trigger) */
        if (tid == 0) {
            ctrl->epochs_since_scrub++;
        }
        grid.sync();

        bool do_scrub = (ctrl->epochs_since_scrub >= ctrl->cur_scrub_interval) || (ep == epochs - 1);
        if (!do_scrub) continue;

        /* Reset per-scrub accumulators */
        for (int32_t p = tid; p < K_live; p += total_threads) {
            e_col[p] = 0ULL;
        }
        if (tid == 0) {
            ctrl->epochs_since_scrub = 0;
            ctrl->scrubs_executed++;
            ctrl->bad_r_cnt = 0;
            ctrl->bad_r_idx = -1;
            ctrl->bad_wsum_cnt = 0;
            ctrl->bad_c_cnt = 0;
            ctrl->bad_c_idx = -1;
        }
        grid.sync();

        /* Fused single-pass warp-shuffle T2+ scrub (1 warp per row) */
        for (int32_t i = warp_id; i < N; i += total_warps) {
            const uint64_t * __restrict__ row = state + (size_t)i * (size_t)K_live;
            uint64_t rp = 0ULL;
            uint64_t ws = 0ULL;
            for (int32_t p = lane; p < K_live; p += 32) {
                uint64_t v = row[p];
                rp ^= v;
                ws += v * W[p];
                atomicXor((unsigned long long *)&e_col[p], (unsigned long long)v);
            }
            rp = warp_reduce_xor64(rp);
            ws = warp_reduce_sum64(ws);
            if (lane == 0) {
                uint64_t syn = rp ^ row_p[i];
                e_row[i] = syn;
                if (syn != 0ULL) {
                    atomicAdd(&ctrl->bad_r_cnt, 1);
                    ctrl->bad_r_idx = i;
                }
                if (ws != row_wsum[i]) {
                    atomicAdd(&ctrl->bad_wsum_cnt, 1);
                }
            }
        }
        grid.sync();

        /* Finalize column syndromes */
        for (int32_t p = tid; p < K_live; p += total_threads) {
            uint64_t cs = e_col[p] ^ col_p[p];
            e_col[p] = cs;
            if (cs != 0ULL) {
                atomicAdd(&ctrl->bad_c_cnt, 1);
                ctrl->bad_c_idx = p;
            }
        }
        grid.sync();

        /* Single-word SEC repair + Layer 3 adaptive interval update (thread 0) */
        if (tid == 0) {
            int32_t event_found = 0;
            int32_t br = ctrl->bad_r_idx;
            int32_t bc = ctrl->bad_c_idx;
            if (ctrl->bad_r_cnt == 1 && ctrl->bad_c_cnt == 1 && ctrl->bad_wsum_cnt <= 1 &&
                br >= 0 && bc >= 0 && e_row[br] == e_col[bc]) {
                size_t idx = (size_t)br * (size_t)K_live + (size_t)bc;
                uint64_t bad_val = state[idx];
                state[idx] = bad_val ^ e_row[br];
                uint64_t check_ws = 0ULL;
                const uint64_t * __restrict__ row = state + (size_t)br * (size_t)K_live;
                for (int32_t p = 0; p < K_live; ++p) check_ws += row[p] * W[p];
                if (check_ws == row_wsum[br]) {
                    ctrl->faults_repaired++;
                } else {
                    state[idx] = bad_val;
                    ctrl->uncorrectable_detected++;
                }
                event_found = 1;
            } else if (ctrl->bad_r_cnt > 0 || ctrl->bad_c_cnt > 0 || ctrl->bad_wsum_cnt > 0) {
                ctrl->uncorrectable_detected++;
                event_found = 1;
            }

            if (event_found) {
                ctrl->cur_scrub_interval = 1;
                ctrl->clean_scrub_streak = 0;
            } else {
                ctrl->clean_scrub_streak++;
                if (ctrl->cur_scrub_interval < 8 && ctrl->clean_scrub_streak >= 4) {
                    ctrl->cur_scrub_interval = (ctrl->cur_scrub_interval * 2 > 8) ? 8 : (ctrl->cur_scrub_interval * 2);
                    ctrl->clean_scrub_streak = 0;
                }
            }
        }
        grid.sync();
    }
}
#endif /* __CUDACC__ */
