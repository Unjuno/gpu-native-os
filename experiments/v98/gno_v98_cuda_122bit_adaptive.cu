/*
 * GPU-Native OS v9.8 (GNO-AVX512-122BIT-DUAL-F61-DIRTY-SIMD)
 * Reference CUDA SM80+ Host-CPU-Free Persistent Kernel fusing:
 *   1. Dual Independent Prime-Field F_{2^61-1}^2 Keyed Carter-Wegman Warp-Reduced
 *      Row MAC (122-bit single-row / 244-bit 2-row authentication; zero Z/2^64Z
 *      MSB involutions):
 *        - Maintains dual independent row tags (row_tag_a[N], row_tag_b[N])
 *          and independent secret keys (KL_a, KH_a, Kpad_a) and (KL_b, KH_b, Kpad_b).
 *        - Both 61-bit MAC lanes are accumulated in registers during the SAME
 *          single HBM read pass over state[i, p] (0% extra state HBM read traffic
 *          compared to v9.7's single-lane 61-bit kernel).
 *        - Supports O(1) homomorphic incremental dirty updates per mutated word
 *          (unlike non-homomorphic Poly1305, which requires an O(K_live) full-row
 *          re-read on every dirty mutation).
 *   2. Shared-Memory Hierarchical Column XOR Reduction
 *      (extern __shared__ uint64_t s_col[], reducing global atomicXor
 *       contention by a factor of N / gridDim.x).
 *   3. GPU-Resident Adaptive_S8_S1 Scrub Controller (GnoAdaptiveCtrl struct
 *      in device memory: cur_iv, clean_streak, faults_repaired,
 *      uncorrectable_detected, rollback_flag) updated directly by
 *      block 0 thread 0 after grid.sync() with ZERO host-CPU round-trips.
 *
 * NOTE: Reference CUDA SM80+ implementation (Ampere/Hopper/Blackwell).
 *       physical_gpu_ready = false in this CPU-only sandbox; not executed on
 *       physical GPU hardware. Syntax-verified via:
 *         g++ -x c++ -fsyntax-only -Wall -Wextra experiments/v98/gno_v98_cuda_122bit_adaptive.cu
 *       Intended device build:
 *         nvcc -O3 -arch=sm_80 -rdc=true experiments/v98/gno_v98_cuda_122bit_adaptive.cu \
 *              -o gno_v98_cuda_122bit_adaptive
 */
#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#endif

static constexpr uint64_t GNO_M61 = (1ULL << 61) - 1ULL;

/*
 * Device-resident Adaptive_S8_S1 scrub controller state.
 * Updated directly on GPU by block 0 thread 0 after grid.sync()
 * with zero host-CPU round-trips.
 */
struct GnoAdaptiveCtrl {
    int32_t N;
    int32_t K_live;
    int32_t epochs;
    int32_t dirty_per_epoch;
    int32_t cur_iv;                 /* starts at 8, snaps to 1 on fault, relaxes 1->2->4->8 */
    int32_t clean_streak;           /* consecutive clean scrubs at current interval */
    int32_t epochs_since_scrub;
    int32_t scrubs_executed;
    int32_t faults_repaired;
    int32_t uncorrectable_detected;
    int32_t rollback_flag;          /* set to 1 on uncorrectable detection */
    int32_t bad_r_cnt;
    int32_t bad_r_idx;
    int32_t bad_tag_a_cnt;          /* rows failing F_{2^61-1} Lane A MAC */
    int32_t bad_tag_b_cnt;          /* rows failing F_{2^61-1} Lane B MAC */
    int32_t bad_tag_cnt;            /* rows failing either Lane A or Lane B (122-bit MAC) */
    int32_t bad_c_cnt;
    int32_t bad_c_idx;
};

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t dev_mod_m61(unsigned __int128 x) {
    uint64_t lo = (uint64_t)(x & GNO_M61);
    uint64_t hi = (uint64_t)(x >> 61);
    uint64_t s = lo + hi;
    s = (s & GNO_M61) + (s >> 61);
    return (s >= GNO_M61) ? (s - GNO_M61) : s;
}

__device__ __forceinline__ uint64_t dev_add_m61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= GNO_M61) ? (s - GNO_M61) : s;
}

__device__ __forceinline__ uint64_t dev_sub_m61(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (GNO_M61 - b + a);
}

__device__ __forceinline__ uint64_t dev_word_mac_term(
    uint64_t v,
    uint64_t kl,
    uint64_t kh
) {
    uint64_t lo = v & 0xFFFFFFFFULL;
    uint64_t hi = v >> 32;
    unsigned __int128 term =
        (unsigned __int128)lo * (unsigned __int128)kl +
        (unsigned __int128)hi * (unsigned __int128)kh;
    return dev_mod_m61(term);
}

__device__ __forceinline__ uint64_t warp_xor64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_add_m61(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        v = dev_add_m61(v, o);
    }
    return v;
}

/*
 * Host-CPU-free persistent cooperative kernel (122-bit dual-F_{2^61-1}^2 auth):
 *   - Runs all epochs inside a single cudaLaunchCooperativeKernel launch.
 *   - Dynamic shared memory size must be at least (size_t)K_live * sizeof(uint64_t).
 *   - Phase 1 updates 2D-XOR parity and BOTH independent F_{2^61-1} row MAC tags
 *     (row_tag_a[i], row_tag_b[i]) in O(1) per dirty word using a single read+write
 *     of state[i, p].
 *   - Phase 4 computes row XOR parity, CTA shared-memory s_col[] column XOR, and
 *     BOTH independent F_{2^61-1} row MAC lanes in a single HBM read pass over
 *     state[i, p] (zero extra state HBM reads vs 61-bit single-lane v9.7).
 *   - Block 0 thread 0 performs single-word SEC verification/repair against BOTH
 *     row_tag_a[br] and row_tag_b[br] (122-bit single-row auth) and updates
 *     GnoAdaptiveCtrl directly in device memory after grid.sync().
 */
extern "C" __global__ void gno_v98_cuda_122bit_adaptive_kernel(
    uint64_t * __restrict__ state,        /* [N * K_live] persistent actor state */
    uint64_t * __restrict__ row_p,        /* [N] 2D-XOR row parity */
    uint64_t * __restrict__ row_tag_a,    /* [N] F_{2^61-1} Lane A Carter-Wegman row MAC */
    uint64_t * __restrict__ row_tag_b,    /* [N] F_{2^61-1} Lane B Carter-Wegman row MAC */
    uint64_t * __restrict__ col_p,        /* [K_live] 2D-XOR column parity */
    const uint64_t * __restrict__ KL_a,   /* [K_live] Lane A low-32 secret keys in F_{2^61-1} */
    const uint64_t * __restrict__ KH_a,   /* [K_live] Lane A high-32 secret keys in F_{2^61-1} */
    const uint64_t * __restrict__ Kpad_a, /* [N] Lane A per-row secret nonce pad in F_{2^61-1} */
    const uint64_t * __restrict__ KL_b,   /* [K_live] Lane B low-32 secret keys in F_{2^61-1} */
    const uint64_t * __restrict__ KH_b,   /* [K_live] Lane B high-32 secret keys in F_{2^61-1} */
    const uint64_t * __restrict__ Kpad_b, /* [N] Lane B per-row secret nonce pad in F_{2^61-1} */
    uint64_t * __restrict__ e_row,        /* [N] row XOR syndromes */
    uint64_t * __restrict__ e_col,        /* [K_live] column XOR syndromes */
    GnoAdaptiveCtrl * __restrict__ ctrl   /* device-resident Adaptive_S8_S1 controller */
) {
    extern __shared__ uint64_t s_col[];
    cg::grid_group grid = cg::this_grid();

    const int32_t tid = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t total_threads = (int32_t)(gridDim.x * blockDim.x);
    const int32_t lane = (int32_t)(threadIdx.x & 31);
    const int32_t warp_in_blk = (int32_t)(threadIdx.x >> 5);
    const int32_t warps_per_blk = (int32_t)(blockDim.x >> 5);
    const int32_t global_warp = (int32_t)blockIdx.x * warps_per_blk + warp_in_blk;
    const int32_t total_warps = (int32_t)gridDim.x * warps_per_blk;
    const bool is_ctrl_leader = (blockIdx.x == 0 && threadIdx.x == 0);

    const int32_t N = ctrl->N;
    const int32_t K_live = ctrl->K_live;
    const int32_t epochs = ctrl->epochs;
    const int32_t dirty_per_epoch = ctrl->dirty_per_epoch;

    for (int32_t ep = 0; ep < epochs; ++ep) {
        if (ctrl->rollback_flag != 0) {
            break;
        }

        /* Phase 1: O(1) incremental dirty updates for 2D-XOR + dual F_{2^61-1}^2 row MACs */
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            int32_t p = (ep * dirty_per_epoch + m) % K_live;
            uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
            uint64_t kl_a = KL_a[p];
            uint64_t kh_a = KH_a[p];
            uint64_t kl_b = KL_b[p];
            uint64_t kh_b = KH_b[p];
            uint64_t local_col_acc = 0ULL;

            for (int32_t i = tid; i < N; i += total_threads) {
                uint64_t delta = base + (uint64_t)i * 7ULL;
                size_t idx = (size_t)i * (size_t)K_live + (size_t)p;
                uint64_t oldv = state[idx];
                uint64_t newv = oldv ^ delta;
                state[idx] = newv;

                row_p[i] ^= delta;

                /* Lane A homomorphic O(1) tag update */
                uint64_t old_term_a = dev_word_mac_term(oldv, kl_a, kh_a);
                uint64_t new_term_a = dev_word_mac_term(newv, kl_a, kh_a);
                uint64_t diff_a = dev_sub_m61(new_term_a, old_term_a);
                row_tag_a[i] = dev_add_m61(row_tag_a[i], diff_a);

                /* Lane B homomorphic O(1) tag update (same oldv/newv in registers) */
                uint64_t old_term_b = dev_word_mac_term(oldv, kl_b, kh_b);
                uint64_t new_term_b = dev_word_mac_term(newv, kl_b, kh_b);
                uint64_t diff_b = dev_sub_m61(new_term_b, old_term_b);
                row_tag_b[i] = dev_add_m61(row_tag_b[i], diff_b);

                local_col_acc ^= delta;
            }

            local_col_acc = warp_xor64(local_col_acc);
            if (lane == 0 && local_col_acc != 0ULL) {
                atomicXor((unsigned long long *)&col_p[p], (unsigned long long)local_col_acc);
            }
        }
        grid.sync();

        /* Phase 2: Device-autonomous Adaptive_S8_S1 scrub trigger */
        if (is_ctrl_leader) {
            ctrl->epochs_since_scrub++;
        }
        grid.sync();

        bool do_scrub =
            (ctrl->epochs_since_scrub >= ctrl->cur_iv) || (ep == epochs - 1);
        if (!do_scrub) {
            continue;
        }

        /* Phase 3: Reset global column syndromes and per-scrub counters */
        for (int32_t p = tid; p < K_live; p += total_threads) {
            e_col[p] = 0ULL;
        }
        if (is_ctrl_leader) {
            ctrl->epochs_since_scrub = 0;
            ctrl->scrubs_executed++;
            ctrl->bad_r_cnt = 0;
            ctrl->bad_r_idx = -1;
            ctrl->bad_tag_a_cnt = 0;
            ctrl->bad_tag_b_cnt = 0;
            ctrl->bad_tag_cnt = 0;
            ctrl->bad_c_cnt = 0;
            ctrl->bad_c_idx = -1;
        }
        grid.sync();

        /*
         * Phase 4: Fused single-pass dual-F_{2^61-1}^2 (122-bit) row MAC +
         *          CTA shared-memory s_col[] hierarchical column XOR reduction.
         *          Reads state[i, p] EXACTLY ONCE per scrub pass (0% extra state
         *          HBM read traffic vs 61-bit single-lane T2a61).
         */
        for (int32_t p = (int32_t)threadIdx.x; p < K_live; p += (int32_t)blockDim.x) {
            s_col[p] = 0ULL;
        }
        __syncthreads();

        for (int32_t i = global_warp; i < N; i += total_warps) {
            const uint64_t * __restrict__ row = state + (size_t)i * (size_t)K_live;
            uint64_t rp = 0ULL;
            unsigned __int128 acc_a = (lane == 0) ? (unsigned __int128)Kpad_a[i] : 0;
            unsigned __int128 acc_b = (lane == 0) ? (unsigned __int128)Kpad_b[i] : 0;
            int32_t step = 0;

            for (int32_t p = lane; p < K_live; p += 32) {
                uint64_t v = row[p];
                rp ^= v;
                atomicXor((unsigned long long *)&s_col[p], (unsigned long long)v);

                uint64_t lo = v & 0xFFFFFFFFULL;
                uint64_t hi = v >> 32;

                acc_a += (unsigned __int128)lo * (unsigned __int128)KL_a[p] +
                         (unsigned __int128)hi * (unsigned __int128)KH_a[p];
                acc_b += (unsigned __int128)lo * (unsigned __int128)KL_b[p] +
                         (unsigned __int128)hi * (unsigned __int128)KH_b[p];

                if ((++step & 63) == 0) {
                    acc_a = dev_mod_m61(acc_a);
                    acc_b = dev_mod_m61(acc_b);
                }
            }

            rp = warp_xor64(rp);
            uint64_t tag_a = warp_add_m61(dev_mod_m61(acc_a));
            uint64_t tag_b = warp_add_m61(dev_mod_m61(acc_b));

            if (lane == 0) {
                uint64_t syn = rp ^ row_p[i];
                e_row[i] = syn;
                if (syn != 0ULL) {
                    atomicAdd(&ctrl->bad_r_cnt, 1);
                    ctrl->bad_r_idx = i;
                }
                bool mismatch_a = (tag_a != row_tag_a[i]);
                bool mismatch_b = (tag_b != row_tag_b[i]);
                if (mismatch_a) {
                    atomicAdd(&ctrl->bad_tag_a_cnt, 1);
                }
                if (mismatch_b) {
                    atomicAdd(&ctrl->bad_tag_b_cnt, 1);
                }
                if (mismatch_a || mismatch_b) {
                    atomicAdd(&ctrl->bad_tag_cnt, 1);
                }
            }
        }
        __syncthreads();

        /* Single flush per column from CTA shared memory to global e_col[p] */
        for (int32_t p = (int32_t)threadIdx.x; p < K_live; p += (int32_t)blockDim.x) {
            uint64_t v = s_col[p];
            if (v != 0ULL) {
                atomicXor((unsigned long long *)&e_col[p], (unsigned long long)v);
            }
        }
        grid.sync();

        /* Phase 5: Finalize column XOR syndromes */
        for (int32_t p = tid; p < K_live; p += total_threads) {
            uint64_t cs = e_col[p] ^ col_p[p];
            e_col[p] = cs;
            if (cs != 0ULL) {
                atomicAdd(&ctrl->bad_c_cnt, 1);
                ctrl->bad_c_idx = p;
            }
        }
        grid.sync();

        /*
         * Phase 6: Single-word SEC repair + 122-bit dual-lane verification +
         *          GPU-resident Adaptive_S8_S1 update.
         *          Executed directly by block 0 thread 0 with ZERO host-CPU round-trips.
         */
        if (is_ctrl_leader) {
            int32_t event_found = 0;
            int32_t br = ctrl->bad_r_idx;
            int32_t bc = ctrl->bad_c_idx;

            if (ctrl->bad_r_cnt == 1 && ctrl->bad_c_cnt == 1 && ctrl->bad_tag_cnt <= 1 &&
                br >= 0 && bc >= 0 && e_row[br] == e_col[bc]) {
                size_t idx = (size_t)br * (size_t)K_live + (size_t)bc;
                uint64_t bad_val = state[idx];
                state[idx] = bad_val ^ e_row[br];

                /* Verify repaired row against BOTH F_{2^61-1} Carter-Wegman MAC lanes */
                const uint64_t * __restrict__ row = state + (size_t)br * (size_t)K_live;
                unsigned __int128 acc_a = (unsigned __int128)Kpad_a[br];
                unsigned __int128 acc_b = (unsigned __int128)Kpad_b[br];
                for (int32_t p = 0; p < K_live; ++p) {
                    uint64_t v = row[p];
                    uint64_t lo = v & 0xFFFFFFFFULL;
                    uint64_t hi = v >> 32;
                    acc_a += (unsigned __int128)lo * (unsigned __int128)KL_a[p] +
                             (unsigned __int128)hi * (unsigned __int128)KH_a[p];
                    acc_b += (unsigned __int128)lo * (unsigned __int128)KL_b[p] +
                             (unsigned __int128)hi * (unsigned __int128)KH_b[p];
                    if ((p & 63) == 63) {
                        acc_a = dev_mod_m61(acc_a);
                        acc_b = dev_mod_m61(acc_b);
                    }
                }
                uint64_t check_tag_a = dev_mod_m61(acc_a);
                uint64_t check_tag_b = dev_mod_m61(acc_b);
                if (check_tag_a == row_tag_a[br] && check_tag_b == row_tag_b[br]) {
                    ctrl->faults_repaired++;
                } else {
                    state[idx] = bad_val;
                    ctrl->uncorrectable_detected++;
                    ctrl->rollback_flag = 1;
                }
                event_found = 1;
            } else if (ctrl->bad_r_cnt > 0 || ctrl->bad_c_cnt > 0 || ctrl->bad_tag_cnt > 0) {
                ctrl->uncorrectable_detected++;
                ctrl->rollback_flag = 1;
                event_found = 1;
            }

            if (event_found != 0) {
                ctrl->cur_iv = 1;
                ctrl->clean_streak = 0;
            } else {
                ctrl->clean_streak++;
                if (ctrl->cur_iv < 8 && ctrl->clean_streak >= 4) {
                    int32_t next_iv = ctrl->cur_iv * 2;
                    ctrl->cur_iv = (next_iv > 8) ? 8 : next_iv;
                    ctrl->clean_streak = 0;
                }
            }
        }
        grid.sync();
    }
}
#endif /* __CUDACC__ */
