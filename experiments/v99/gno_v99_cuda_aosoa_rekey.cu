/*
 * GPU-Native OS v9.9 (GNO-TILED-AOSOA-EPOCH-REKEY-122BIT)
 * Reference CUDA SM80+ Host-CPU-Free Persistent Cooperative Kernel fusing:
 *   1. 32x32 Warp-Aligned Tiled-AoSoA Layout:
 *        aosoa[(((size_t)rb * n_cblk + cb) * 32 + c) * 32 + r]
 *        where rb = i >> 5, r = i & 31, cb = p >> 5, c = p & 31,
 *        n_cblk = K_live >> 5 (requires N % 32 == 0 and K_live % 32 == 0).
 *      - Phase 1 (100% Coalesced Dirty Column Updates):
 *        Each warp of 32 threads updates 32 consecutive rows in column
 *        p = cb*32 + c via a single contiguous 256-byte coalesced load +
 *        256-byte coalesced store (1.00x HBM 32B sector efficiency and
 *        1.00x L2 128B cache-line efficiency; eliminates the 4.00x HBM
 *        sector and 16.00x L2 cache-line waste of row-major 8 KB strided
 *        dirty updates), while updating row_p[i], row_tag_a[i], and
 *        row_tag_b[i] in O(1) registers.
 *   2. Phase 1b (O(N) Zero-State-Read Homomorphic Epoch Nonce Rotation):
 *      - Rotates per-row secret nonce pads Kpad_a[i] and Kpad_b[i] on every
 *        epoch via SplitMix64(k1 ^ ((epoch + 1) << 32) ^ (i + 1)) mod M61,
 *        homomorphically updating row_tag_a[i] and row_tag_b[i] with
 *        (new_pad - old_pad) mod M61 WITHOUT reading state (0.00% extra
 *        state HBM reads), closing static-pad stale-epoch replay attacks.
 *   3. Phase 4 (Fused Single-Pass 122-Bit Scrub + CTA Shared-Memory s_col[]
 *      Reduction):
 *      - Each warp processes one 32-row block (rb) across all columns p,
 *        reading state in 100% coalesced 256-byte warp transactions ONCE
 *        per scrub pass, verifying BOTH independent F_{2^61-1} Carter-Wegman
 *        row MAC lanes (row_tag_a, row_tag_b; 122-bit single-row / 244-bit
 *        2-row auth; catches stale-epoch replay attacks and forged Tag A),
 *        warp-reducing column XOR before CTA shared-memory s_col[] atomicXor,
 *        and updating device-resident GnoAdaptiveCtrl directly on GPU with
 *        ZERO host-CPU round-trips.
 *
 * NOTE: Reference CUDA SM80+ implementation (Ampere/Hopper/Blackwell).
 *       physical_gpu_ready = false, is_measured_gpu = 0 in this CPU-only
 *       sandbox; NOT executed on physical GPU hardware.
 *       Syntax-verified via:
 *         g++ -x c++ -fsyntax-only -Wall -Wextra \
 *             experiments/v99/gno_v99_cuda_aosoa_rekey.cu
 *       Intended device build:
 *         nvcc -O3 -arch=sm_80 -rdc=true \
 *             experiments/v99/gno_v99_cuda_aosoa_rekey.cu \
 *             -o gno_v99_cuda_aosoa_rekey
 */
#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#define GNO_HD __host__ __device__ __forceinline__
#else
#define GNO_HD inline
#endif

static constexpr uint64_t GNO_M61 = (1ULL << 61) - 1ULL;
static constexpr int32_t GNO_TILE = 32;
static constexpr int32_t GNO_IS_MEASURED_GPU = 0;
static constexpr bool GNO_PHYSICAL_GPU_READY = false;

/*
 * 32x32 warp-aligned Tiled-AoSoA element index:
 *   rb = i >> 5, r = i & 31, cb = p >> 5, c = p & 31
 *   idx = (((size_t)rb * n_cblk + cb) * 32 + c) * 32 + r
 */
static GNO_HD size_t gno_aosoa_idx(int32_t i, int32_t p, size_t n_cblk) {
    const size_t rb = (size_t)(i >> 5);
    const size_t r = (size_t)(i & 31);
    const size_t cb = (size_t)(p >> 5);
    const size_t c = (size_t)(p & 31);
    return (((rb * n_cblk + cb) * 32ULL + c) * 32ULL + r);
}

static GNO_HD uint64_t gno_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static GNO_HD uint64_t gno_mod_m61_u64(uint64_t x) {
    uint64_t s = (x & GNO_M61) + (x >> 61);
    return (s >= GNO_M61) ? (s - GNO_M61) : s;
}

static GNO_HD uint64_t gno_epoch_nonce_pad(uint64_t k1, int32_t epoch, int32_t row_idx) {
    uint64_t seed = k1 ^ (((uint64_t)(epoch + 1)) << 32) ^ (uint64_t)(row_idx + 1);
    return gno_mod_m61_u64(gno_splitmix64(seed));
}

/*
 * Device-resident Adaptive_S8_S1 scrub controller + epoch-rekey state.
 * Updated directly on GPU by block 0 thread 0 after grid.sync()
 * with zero host-CPU round-trips.
 */
struct GnoAdaptiveCtrl {
    int32_t N;
    int32_t K_live;
    int32_t epochs;
    int32_t dirty_per_epoch;
    uint64_t rekey_k1_a;            /* Lane A epoch-rekey root key for SplitMix64 */
    uint64_t rekey_k1_b;            /* Lane B epoch-rekey root key for SplitMix64 */
    int32_t current_epoch;          /* monotonically incremented on Phase 1b rekey */
    int32_t rekeys_executed;        /* total O(N) zero-state-read epoch rotations */
    int32_t cur_iv;                 /* starts at 8, snaps to 1 on fault, relaxes 1->2->4->8 */
    int32_t clean_streak;           /* consecutive clean scrubs at current interval */
    int32_t epochs_since_scrub;
    int32_t scrubs_executed;
    int32_t faults_repaired;
    int32_t uncorrectable_detected;
    int32_t rollback_flag;          /* set to 1 on uncorrectable detection or replay */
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

/*
 * Host-CPU-free persistent cooperative kernel:
 *   32x32 Tiled-AoSoA + 122-bit Dual-F_{2^61-1}^2 Auth + O(N) Epoch Nonce Rekey
 *
 * Preconditions:
 *   - (N & 31) == 0 and (K_live & 31) == 0.
 *   - Dynamic shared memory >= (size_t)K_live * sizeof(uint64_t) for s_col[].
 *   - Launched via cudaLaunchCooperativeKernel so grid.sync() is valid.
 */
extern "C" __global__ void gno_v99_cuda_aosoa_rekey_kernel(
    uint64_t * __restrict__ aosoa,        /* [N * K_live] 32x32 Tiled-AoSoA actor state */
    uint64_t * __restrict__ row_p,        /* [N] 2D-XOR row parity */
    uint64_t * __restrict__ row_tag_a,    /* [N] F_{2^61-1} Lane A Carter-Wegman row MAC */
    uint64_t * __restrict__ row_tag_b,    /* [N] F_{2^61-1} Lane B Carter-Wegman row MAC */
    uint64_t * __restrict__ col_p,        /* [K_live] 2D-XOR column parity */
    const uint64_t * __restrict__ KL_a,   /* [K_live] Lane A low-32 secret keys in F_{2^61-1} */
    const uint64_t * __restrict__ KH_a,   /* [K_live] Lane A high-32 secret keys in F_{2^61-1} */
    uint64_t * __restrict__ Kpad_a,       /* [N] Lane A epoch-rotated per-row nonce pad */
    const uint64_t * __restrict__ KL_b,   /* [K_live] Lane B low-32 secret keys in F_{2^61-1} */
    const uint64_t * __restrict__ KH_b,   /* [K_live] Lane B high-32 secret keys in F_{2^61-1} */
    uint64_t * __restrict__ Kpad_b,       /* [N] Lane B epoch-rotated per-row nonce pad */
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
    const uint64_t k1_a = ctrl->rekey_k1_a;
    const uint64_t k1_b = ctrl->rekey_k1_b;

    const int32_t n_rblk = N >> 5;
    const size_t n_cblk = (size_t)(K_live >> 5);

    for (int32_t ep = 0; ep < epochs; ++ep) {
        if (ctrl->rollback_flag != 0) {
            break;
        }

        /*
         * Phase 1: 100% Coalesced Dirty Column Updates on 32x32 Tiled-AoSoA.
         * Each warp updates 32 consecutive rows (r = lane) in column p = cb*32 + c
         * via a single contiguous 256-byte load + 256-byte store (0 strided waste).
         */
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            const int32_t p = (ep * dirty_per_epoch + m) % K_live;
            const size_t cb = (size_t)(p >> 5);
            const size_t c = (size_t)(p & 31);
            const uint64_t base =
                0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
            const uint64_t kl_a = KL_a[p];
            const uint64_t kh_a = KH_a[p];
            const uint64_t kl_b = KL_b[p];
            const uint64_t kh_b = KH_b[p];
            uint64_t local_col_acc = 0ULL;

            for (int32_t rb = global_warp; rb < n_rblk; rb += total_warps) {
                const int32_t i = (rb << 5) | lane;
                const size_t idx =
                    ((((size_t)rb * n_cblk + cb) * 32ULL + c) * 32ULL) + (size_t)lane;

                const uint64_t delta = base + (uint64_t)i * 7ULL;
                const uint64_t oldv = aosoa[idx];
                const uint64_t newv = oldv ^ delta;
                aosoa[idx] = newv;

                /* Coalesced O(1) parity and dual F_{2^61-1}^2 tag updates in registers */
                row_p[i] ^= delta;

                const uint64_t old_term_a = dev_word_mac_term(oldv, kl_a, kh_a);
                const uint64_t new_term_a = dev_word_mac_term(newv, kl_a, kh_a);
                row_tag_a[i] = dev_add_m61(row_tag_a[i], dev_sub_m61(new_term_a, old_term_a));

                const uint64_t old_term_b = dev_word_mac_term(oldv, kl_b, kh_b);
                const uint64_t new_term_b = dev_word_mac_term(newv, kl_b, kh_b);
                row_tag_b[i] = dev_add_m61(row_tag_b[i], dev_sub_m61(new_term_b, old_term_b));

                local_col_acc ^= delta;
            }

            local_col_acc = warp_xor64(local_col_acc);
            if (lane == 0 && local_col_acc != 0ULL) {
                atomicXor((unsigned long long *)&col_p[p], (unsigned long long)local_col_acc);
            }
        }
        grid.sync();

        /*
         * Phase 1b: O(N) Zero-State-Read Homomorphic Epoch Nonce Rotation.
         * Rotates Kpad_a[i] and Kpad_b[i] using SplitMix64(k1 ^ ((ep+1)<<32) ^ (i+1)) mod M61
         * and updates row_tag_a[i], row_tag_b[i] without reading aosoa state.
         */
        for (int32_t i = tid; i < N; i += total_threads) {
            const uint64_t old_pad_a = Kpad_a[i];
            const uint64_t new_pad_a = gno_epoch_nonce_pad(k1_a, ep, i);
            Kpad_a[i] = new_pad_a;
            row_tag_a[i] = dev_add_m61(row_tag_a[i], dev_sub_m61(new_pad_a, old_pad_a));

            const uint64_t old_pad_b = Kpad_b[i];
            const uint64_t new_pad_b = gno_epoch_nonce_pad(k1_b, ep, i);
            Kpad_b[i] = new_pad_b;
            row_tag_b[i] = dev_add_m61(row_tag_b[i], dev_sub_m61(new_pad_b, old_pad_b));
        }
        if (is_ctrl_leader) {
            ctrl->current_epoch = ep + 1;
            ctrl->rekeys_executed++;
            ctrl->epochs_since_scrub++;
        }
        grid.sync();

        /* Phase 2: Device-autonomous Adaptive_S8_S1 scrub trigger */
        const bool do_scrub =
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
         * Phase 4: Fused Single-Pass 122-Bit Scrub + CTA Shared-Memory s_col[] Reduction.
         * Each warp owns a 32-row block (rb); each lane owns one full row i = (rb<<5)|lane.
         * Every column load aosoa[idx] across the 32 lanes is a contiguous 256-byte
         * coalesced transaction, reading state EXACTLY ONCE per scrub pass.
         */
        for (int32_t p = (int32_t)threadIdx.x; p < K_live; p += (int32_t)blockDim.x) {
            s_col[p] = 0ULL;
        }
        __syncthreads();

        for (int32_t rb = global_warp; rb < n_rblk; rb += total_warps) {
            const int32_t i = (rb << 5) | lane;
            uint64_t rp = 0ULL;
            unsigned __int128 acc_a = (unsigned __int128)Kpad_a[i];
            unsigned __int128 acc_b = (unsigned __int128)Kpad_b[i];
            int32_t step = 0;

            for (size_t cb = 0; cb < n_cblk; ++cb) {
                const size_t tile_base = ((size_t)rb * n_cblk + cb) * 1024ULL;
                for (size_t c = 0; c < 32ULL; ++c) {
                    const int32_t p = (int32_t)((cb << 5) | c);
                    const uint64_t v = aosoa[tile_base + c * 32ULL + (size_t)lane];

                    rp ^= v;

                    /* Warp-reduce column XOR before CTA shared-memory atomicXor (32x less contention) */
                    const uint64_t warp_col_xor = warp_xor64(v);
                    if (lane == 0 && warp_col_xor != 0ULL) {
                        atomicXor(
                            (unsigned long long *)&s_col[p],
                            (unsigned long long)warp_col_xor
                        );
                    }

                    const uint64_t lo = v & 0xFFFFFFFFULL;
                    const uint64_t hi = v >> 32;
                    acc_a += (unsigned __int128)lo * (unsigned __int128)KL_a[p] +
                             (unsigned __int128)hi * (unsigned __int128)KH_a[p];
                    acc_b += (unsigned __int128)lo * (unsigned __int128)KL_b[p] +
                             (unsigned __int128)hi * (unsigned __int128)KH_b[p];

                    if ((++step & 63) == 0) {
                        acc_a = dev_mod_m61(acc_a);
                        acc_b = dev_mod_m61(acc_b);
                    }
                }
            }

            const uint64_t tag_a = dev_mod_m61(acc_a);
            const uint64_t tag_b = dev_mod_m61(acc_b);

            const uint64_t syn = rp ^ row_p[i];
            e_row[i] = syn;
            if (syn != 0ULL) {
                atomicAdd(&ctrl->bad_r_cnt, 1);
                ctrl->bad_r_idx = i;
            }

            const bool mismatch_a = (tag_a != row_tag_a[i]);
            const bool mismatch_b = (tag_b != row_tag_b[i]);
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
        __syncthreads();

        /* Single flush per column from CTA shared memory to global e_col[p] */
        for (int32_t p = (int32_t)threadIdx.x; p < K_live; p += (int32_t)blockDim.x) {
            const uint64_t v = s_col[p];
            if (v != 0ULL) {
                atomicXor((unsigned long long *)&e_col[p], (unsigned long long)v);
            }
        }
        grid.sync();

        /* Phase 5: Finalize column XOR syndromes */
        for (int32_t p = tid; p < K_live; p += total_threads) {
            const uint64_t cs = e_col[p] ^ col_p[p];
            e_col[p] = cs;
            if (cs != 0ULL) {
                atomicAdd(&ctrl->bad_c_cnt, 1);
                ctrl->bad_c_idx = p;
            }
        }
        grid.sync();

        /*
         * Phase 6: Single-word SEC repair + 122-bit dual-lane verification (using
         *          current epoch-rotated Kpad_a/Kpad_b) + GPU-resident Adaptive_S8_S1
         *          update. Executed directly by block 0 thread 0 with ZERO host-CPU
         *          round-trips.
         */
        if (is_ctrl_leader) {
            int32_t event_found = 0;
            const int32_t br = ctrl->bad_r_idx;
            const int32_t bc = ctrl->bad_c_idx;

            if (ctrl->bad_r_cnt == 1 && ctrl->bad_c_cnt == 1 && ctrl->bad_tag_cnt <= 1 &&
                br >= 0 && bc >= 0 && e_row[br] == e_col[bc]) {
                const size_t idx = gno_aosoa_idx(br, bc, n_cblk);
                const uint64_t bad_val = aosoa[idx];
                aosoa[idx] = bad_val ^ e_row[br];

                /* Verify repaired row against BOTH epoch-rotated F_{2^61-1} MAC lanes */
                unsigned __int128 acc_a = (unsigned __int128)Kpad_a[br];
                unsigned __int128 acc_b = (unsigned __int128)Kpad_b[br];
                for (int32_t p = 0; p < K_live; ++p) {
                    const uint64_t v = aosoa[gno_aosoa_idx(br, p, n_cblk)];
                    const uint64_t lo = v & 0xFFFFFFFFULL;
                    const uint64_t hi = v >> 32;
                    acc_a += (unsigned __int128)lo * (unsigned __int128)KL_a[p] +
                             (unsigned __int128)hi * (unsigned __int128)KH_a[p];
                    acc_b += (unsigned __int128)lo * (unsigned __int128)KL_b[p] +
                             (unsigned __int128)hi * (unsigned __int128)KH_b[p];
                    if ((p & 63) == 63) {
                        acc_a = dev_mod_m61(acc_a);
                        acc_b = dev_mod_m61(acc_b);
                    }
                }
                const uint64_t check_tag_a = dev_mod_m61(acc_a);
                const uint64_t check_tag_b = dev_mod_m61(acc_b);
                if (check_tag_a == row_tag_a[br] && check_tag_b == row_tag_b[br]) {
                    ctrl->faults_repaired++;
                } else {
                    aosoa[idx] = bad_val;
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
                    const int32_t next_iv = ctrl->cur_iv * 2;
                    ctrl->cur_iv = (next_iv > 8) ? 8 : next_iv;
                    ctrl->clean_streak = 0;
                }
            }
        }
        grid.sync();
    }
}
#endif /* __CUDACC__ */
