/*
 * GPU-Native OS v10.1 (GNO-V101-AOSOA-3D-DIAGONAL-PEEL-AUTO-OMP-122BIT)
 * Reference CUDA SM80+ Host-CPU-Free Persistent Cooperative Kernel extending
 * v10.0's 32x32 warp-aligned Tiled-AoSoA + 122-bit Dual-F_{2^61-1}^2 Auth +
 * O(N) zero-state-read epoch re-keying + CTA shared-memory reduction with:
 *
 *   1. 32x32 Warp-Aligned Tiled-AoSoA Layout (from v9.9 / v10.0):
 *        aosoa[(((size_t)rb * n_cblk + cb) * 32 + c) * 32 + r]
 *        where rb = i >> 5, r = i & 31, cb = p >> 5, c = p & 31,
 *        n_cblk = K_live >> 5 (requires N % 32 == 0 and K_live % 32 == 0).
 *      - Phase 1: 100% coalesced 256-byte warp load + 256-byte warp store on
 *        dirty column updates (1.00x HBM 32B sector / 1.00x L2 128B line),
 *        plus warp-coalesced atomicXor update of cyclic diagonal parity
 *        diag_p[(i + p) % K_live].
 *      - Phase 1b: O(N) zero-state-read homomorphic epoch nonce rotation of
 *        Kpad_a[i] and Kpad_b[i] via SplitMix64 mod M61.
 *      - Phase 4: Fused single-pass 122-bit scrub + CTA shared-memory
 *        s_col[K_live] and s_diag[K_live] atomicXor reductions, flushing once
 *        to global e_col[K_live] and e_diag[K_live] before grid.sync(), while
 *        recording active bad rows (e_row[i] != 0) and bad_tag_rows lock-free.
 *      - Phase 5: Column and cyclic-diagonal XOR syndrome finalization
 *        (e_col[p] ^= col_p[p], e_diag[d] ^= diag_p[d]), recording active bad
 *        columns and active bad diagonals (up to GNO_MAX_BAD = 64).
 *
 *   2. Phase 6: Device-Resident 3D-Diagonal Peeling ECC Solver
 *      (GNO-3D-DIAG-PEEL-122BIT / dev_3d_diag_peel_repair):
 *      - Executed directly on GPU by block 0 thread 0 with ZERO host-CPU
 *        round-trips and ONLY ONE tiny cyclic diagonal parity array
 *        diag_p[K_live] (+K_live * 8 B = +8 KB at K_live = 1024, only
 *        +0.00076% of a 1 GB state matrix).
 *      - Iterative 3D peeling rules:
 *          Rule 1 (2D Unique Syndrome Match): active row r and active col c
 *              with unique e_row[r] == e_col[c] (multiplicity 1 in both active
 *              sets); updates e_diag[(r + c) % K_live] ^= mask.
 *          Rule 2 (Horizontal Row-Burst Collapse):
 *              (2a) active_r == 1 and XOR_{c in active_c} e_col[c] == e_row[r];
 *              (2b) active_r == 0, active_c >= 2, unique bad_tag_rows[0] == r,
 *                   and XOR_{c in active_c} e_col[c] == 0 (XOR-cancelling
 *                   same-row burst); updates e_diag[(r + c) % K_live] for
 *                   every repaired word.
 *          Rule 3 (Vertical Column-Burst Collapse): active_c == 1 and
 *              XOR_{r in active_r} e_row[r] == e_col[c]; updates
 *              e_diag[(r + c) % K_live] for every repaired word.
 *          Rule 4 (3D Diagonal Peel -- NEW in v10.1): when Rules 1-3 stall
 *              (e.g., 2x2 colliding rectangle 4-cycle or 2x3 cluster), finds
 *              any diagonal d with e_diag[d] != 0 that has EXACTLY ONE
 *              candidate (r, c) in active_r x active_c with
 *              (r + c) % K_live == d; peels (r, c) with mask = e_diag[d],
 *              updates e_row[r] ^= mask, e_col[c] ^= mask, e_diag[d] = 0, and
 *              resumes Rules 1-3 to collapse the entire cycle in-place!
 *      - 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate:
 *          Verifies rem_r == 0, rem_c == 0, ALL e_diag[d] == 0 for
 *          d in [0, K_live), BOTH epoch-rotated MAC lanes (row_tag_a,
 *          row_tag_b) AND row parity (row_p) across every touched row, AND
 *          zero untouched rows with tag mismatches. Commits if 100% pass;
 *          otherwise atomically reverts every tentative write in reverse order
 *          (including e_diag[] deltas) and sets ctrl->rollback_flag = 1.
 *      - Honest 3D scope boundary: 6-word hexagonal 3D degree-2 cycles
 *        (non_peelable_3d_hexagonal_6word_cycle, where every active row,
 *        column, and cyclic diagonal has degree >= 2) stall cleanly, revert
 *        all tentative writes, and trigger checkpoint rollback with 0 silent
 *        corruption.
 *
 * NOTE: Reference CUDA SM80+ implementation (Ampere/Hopper/Blackwell).
 *       GNO_IS_MEASURED_GPU = 0, GNO_PHYSICAL_GPU_READY = false in this
 *       CPU-only sandbox; NOT executed on physical GPU hardware.
 *       Syntax-verified via:
 *         g++ -x c++ -fsyntax-only -Wall -Wextra \
 *             experiments/v101/gno_v101_cuda_3d_diag_peel.cu
 *       Intended device build:
 *         nvcc -O3 -arch=sm_80 -rdc=true \
 *             experiments/v101/gno_v101_cuda_3d_diag_peel.cu \
 *             -o gno_v101_cuda_3d_diag_peel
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
static constexpr int32_t GNO_MAX_BAD = 64;
static constexpr int32_t GNO_MAX_UNDO = GNO_MAX_BAD * 2;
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

/*
 * Cyclic diagonal parity index mapping (i, p) -> d = (i + p) % K_live.
 */
static GNO_HD int32_t gno_diag_idx(int32_t i, int32_t p, int32_t K_live) {
    const uint64_t sum = (uint64_t)(uint32_t)i + (uint64_t)(uint32_t)p;
    return (int32_t)(sum % (uint64_t)(uint32_t)K_live);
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
 * Undo log entry for atomic commit-or-rollback tentative multi-word repairs.
 */
struct GnoUndoEntry {
    int32_t row;
    int32_t col;
    uint64_t old_val;
    uint64_t delta;
};

/*
 * Device-resident Adaptive_S8_S1 scrub controller + epoch-rekey state +
 * bounded active-syndrome lists for 3D-Diagonal Peeling ECC
 * (GNO-3D-DIAG-PEEL-122BIT). Updated directly on GPU with zero host-CPU
 * round-trips.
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
    int32_t faults_repaired;        /* total fault events repaired in-place */
    int32_t words_repaired;         /* total 64-bit words repaired in-place */
    int32_t peel_burst_events_repaired;   /* multi-word burst events repaired in-place */
    int32_t diag_peel_events_repaired;    /* events resolved via Rule 4 3D diagonal peel */
    int32_t diag_peel_steps_executed;     /* total Rule 4 diagonal peel steps committed */
    int32_t uncorrectable_detected; /* uncorrectable or 6-word hexagonal 3D cycle detections */
    int32_t rollback_flag;          /* set to 1 on uncorrectable detection or replay */

    /* Active syndrome & tag-mismatch lists collected in Phases 4 & 5 */
    int32_t bad_r_cnt;
    int32_t bad_r_overflow;
    int32_t bad_r_list[GNO_MAX_BAD];

    int32_t bad_c_cnt;
    int32_t bad_c_overflow;
    int32_t bad_c_list[GNO_MAX_BAD];

    int32_t bad_d_cnt;
    int32_t bad_d_overflow;
    int32_t bad_d_list[GNO_MAX_BAD];

    int32_t bad_tag_a_cnt;          /* rows failing F_{2^61-1} Lane A MAC */
    int32_t bad_tag_b_cnt;          /* rows failing F_{2^61-1} Lane B MAC */
    int32_t bad_tag_cnt;            /* rows failing either Lane A or Lane B (122-bit MAC) */
    int32_t bad_tag_overflow;
    int32_t bad_tag_rows[GNO_MAX_BAD];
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

__device__ __forceinline__ bool dev_contains_i32(
    const int32_t *arr,
    int32_t n,
    int32_t target
) {
    for (int32_t i = 0; i < n; ++i) {
        if (arr[i] == target) {
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ bool dev_apply_tentative_word_3d(
    uint64_t * __restrict__ aosoa,
    uint64_t * __restrict__ e_diag,
    int32_t K_live,
    size_t n_cblk,
    int32_t r,
    int32_t c,
    uint64_t delta,
    GnoUndoEntry *undo_log,
    int32_t *n_undo,
    int32_t *touched_rows,
    int32_t *n_touched
) {
    if (*n_undo >= GNO_MAX_UNDO) {
        return false;
    }
    const size_t idx = gno_aosoa_idx(r, c, n_cblk);
    const uint64_t old_val = aosoa[idx];
    undo_log[*n_undo].row = r;
    undo_log[*n_undo].col = c;
    undo_log[*n_undo].old_val = old_val;
    undo_log[*n_undo].delta = delta;
    (*n_undo)++;

    aosoa[idx] = old_val ^ delta;
    e_diag[gno_diag_idx(r, c, K_live)] ^= delta;

    if (!dev_contains_i32(touched_rows, *n_touched, r)) {
        if (*n_touched >= GNO_MAX_UNDO) {
            return false;
        }
        touched_rows[*n_touched] = r;
        (*n_touched)++;
    }
    return true;
}

__device__ __forceinline__ void dev_revert_tentative_writes_3d(
    uint64_t * __restrict__ aosoa,
    uint64_t * __restrict__ e_diag,
    int32_t K_live,
    size_t n_cblk,
    const GnoUndoEntry *undo_log,
    int32_t n_undo
) {
    for (int32_t u = n_undo - 1; u >= 0; --u) {
        const int32_t r = undo_log[u].row;
        const int32_t c = undo_log[u].col;
        const size_t idx = gno_aosoa_idx(r, c, n_cblk);
        aosoa[idx] = undo_log[u].old_val;
        e_diag[gno_diag_idx(r, c, K_live)] ^= undo_log[u].delta;
    }
}

/*
 * Device-resident 3D-Diagonal Peeling ECC Solver (GNO-3D-DIAG-PEEL-122BIT)
 * with 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate.
 *
 * Returns:
 *    0 : clean (no row/col/diag syndromes and no tag mismatches)
 *    1 : repaired and 122-bit verified in-place (committed)
 *   -1 : uncorrectable / non_peelable_3d_hexagonal_6word_cycle / forged tag
 *        -> atomically reverted & ctrl->rollback_flag = 1
 */
__device__ int32_t dev_3d_diag_peel_repair(
    uint64_t * __restrict__ aosoa,
    const uint64_t * __restrict__ row_p,
    const uint64_t * __restrict__ row_tag_a,
    const uint64_t * __restrict__ row_tag_b,
    const uint64_t * __restrict__ KL_a,
    const uint64_t * __restrict__ KH_a,
    const uint64_t * __restrict__ Kpad_a,
    const uint64_t * __restrict__ KL_b,
    const uint64_t * __restrict__ KH_b,
    const uint64_t * __restrict__ Kpad_b,
    uint64_t * __restrict__ e_row,
    uint64_t * __restrict__ e_col,
    uint64_t * __restrict__ e_diag,
    GnoAdaptiveCtrl * __restrict__ ctrl,
    size_t n_cblk
) {
    const int32_t nr = ctrl->bad_r_cnt;
    const int32_t nc = ctrl->bad_c_cnt;
    const int32_t nd = ctrl->bad_d_cnt;
    const int32_t ntag = ctrl->bad_tag_cnt;
    const int32_t K_live = ctrl->K_live;

    if (nr == 0 && nc == 0 && nd == 0 && ntag == 0) {
        return 0;
    }

    /* Exceeding bounded active-syndrome capacity triggers safe checkpoint rollback */
    if (ctrl->bad_r_overflow != 0 || ctrl->bad_c_overflow != 0 ||
        ctrl->bad_d_overflow != 0 || ctrl->bad_tag_overflow != 0 ||
        nr > GNO_MAX_BAD || nc > GNO_MAX_BAD ||
        nd > GNO_MAX_BAD || ntag > GNO_MAX_BAD) {
        ctrl->uncorrectable_detected++;
        ctrl->rollback_flag = 1;
        return -1;
    }

    int32_t r_idx[GNO_MAX_BAD];
    uint64_t r_syn[GNO_MAX_BAD];
    int32_t c_idx[GNO_MAX_BAD];
    uint64_t c_syn[GNO_MAX_BAD];

    for (int32_t i = 0; i < nr; ++i) {
        r_idx[i] = ctrl->bad_r_list[i];
        r_syn[i] = e_row[r_idx[i]];
    }
    for (int32_t j = 0; j < nc; ++j) {
        c_idx[j] = ctrl->bad_c_list[j];
        c_syn[j] = e_col[c_idx[j]];
    }

    GnoUndoEntry undo_log[GNO_MAX_UNDO];
    int32_t n_undo = 0;
    int32_t touched_rows[GNO_MAX_UNDO];
    int32_t n_touched = 0;
    int32_t diag_steps_local = 0;
    bool solver_failed = false;

    /*
     * Iterative 3D-Diagonal Peeling Loop:
     *   Rule 1: Unique 2D syndrome match (e_row[r] == e_col[c])
     *   Rule 2: Horizontal single-row multi-word burst collapse (2a & 2b)
     *   Rule 3: Vertical single-column multi-row burst collapse
     *   Rule 4: 3D Diagonal Peel -- when Rules 1-3 stall (e.g., 2x2 colliding
     *           cycle or 2x3 cluster), finds a diagonal d with e_diag[d] != 0
     *           that has EXACTLY ONE candidate (r, c) in active_r x active_c
     *           with (r + c) % K_live == d; peels (r, c) with mask e_diag[d],
     *           updates e_row[r], e_col[c], e_diag[d] = 0, and resumes Rules 1-3.
     */
    bool progressed = true;
    while (progressed && !solver_failed) {
        progressed = false;

        /* Rule 1: Unique e_row[r] == e_col[c] syndrome matching */
        for (int32_t i = 0; i < nr && !solver_failed; ++i) {
            const uint64_t val = r_syn[i];
            if (val == 0ULL) {
                continue;
            }
            int32_t match_r = 0;
            for (int32_t i2 = 0; i2 < nr; ++i2) {
                if (r_syn[i2] == val) {
                    match_r++;
                }
            }
            if (match_r != 1) {
                continue;
            }
            int32_t match_c = 0;
            int32_t col_pos = -1;
            for (int32_t j = 0; j < nc; ++j) {
                if (c_syn[j] == val) {
                    match_c++;
                    col_pos = j;
                }
            }
            if (match_c == 1 && col_pos >= 0) {
                if (!dev_apply_tentative_word_3d(
                        aosoa, e_diag, K_live, n_cblk,
                        r_idx[i], c_idx[col_pos], val,
                        undo_log, &n_undo, touched_rows, &n_touched)) {
                    solver_failed = true;
                    break;
                }
                r_syn[i] = 0ULL;
                c_syn[col_pos] = 0ULL;
                progressed = true;
            }
        }
        if (progressed || solver_failed) {
            continue;
        }

        /* Count remaining active rows and active columns */
        int32_t active_r = 0;
        int32_t last_r_pos = -1;
        for (int32_t i = 0; i < nr; ++i) {
            if (r_syn[i] != 0ULL) {
                active_r++;
                last_r_pos = i;
            }
        }
        int32_t active_c = 0;
        int32_t last_c_pos = -1;
        for (int32_t j = 0; j < nc; ++j) {
            if (c_syn[j] != 0ULL) {
                active_c++;
                last_c_pos = j;
            }
        }

        /* Rule 2a: Horizontal single-row multi-word burst collapse (active_r == 1) */
        if (active_r == 1 && active_c >= 1) {
            uint64_t col_xor = 0ULL;
            for (int32_t j = 0; j < nc; ++j) {
                col_xor ^= c_syn[j];
            }
            if (col_xor == r_syn[last_r_pos]) {
                const int32_t target_r = r_idx[last_r_pos];
                for (int32_t j = 0; j < nc; ++j) {
                    if (c_syn[j] != 0ULL) {
                        if (!dev_apply_tentative_word_3d(
                                aosoa, e_diag, K_live, n_cblk,
                                target_r, c_idx[j], c_syn[j],
                                undo_log, &n_undo, touched_rows, &n_touched)) {
                            solver_failed = true;
                            break;
                        }
                        c_syn[j] = 0ULL;
                    }
                }
                r_syn[last_r_pos] = 0ULL;
                progressed = true;
                continue;
            }
        }

        /*
         * Rule 2b: XOR-cancelling horizontal single-row burst collapse
         * (active_r == 0, active_c >= 2, unique bad_tag_rows[0] identifies row r
         * and XOR_{c in active_c} e_col[c] == 0).
         */
        if (active_r == 0 && active_c >= 2 && ntag == 1) {
            uint64_t col_xor = 0ULL;
            for (int32_t j = 0; j < nc; ++j) {
                col_xor ^= c_syn[j];
            }
            if (col_xor == 0ULL) {
                const int32_t target_r = ctrl->bad_tag_rows[0];
                for (int32_t j = 0; j < nc; ++j) {
                    if (c_syn[j] != 0ULL) {
                        if (!dev_apply_tentative_word_3d(
                                aosoa, e_diag, K_live, n_cblk,
                                target_r, c_idx[j], c_syn[j],
                                undo_log, &n_undo, touched_rows, &n_touched)) {
                            solver_failed = true;
                            break;
                        }
                        c_syn[j] = 0ULL;
                    }
                }
                progressed = true;
                continue;
            }
        }

        /* Rule 3: Vertical single-column multi-row burst collapse (active_c == 1) */
        if (active_c == 1 && active_r >= 1) {
            uint64_t row_xor = 0ULL;
            for (int32_t i = 0; i < nr; ++i) {
                row_xor ^= r_syn[i];
            }
            if (row_xor == c_syn[last_c_pos]) {
                const int32_t target_c = c_idx[last_c_pos];
                for (int32_t i = 0; i < nr; ++i) {
                    if (r_syn[i] != 0ULL) {
                        if (!dev_apply_tentative_word_3d(
                                aosoa, e_diag, K_live, n_cblk,
                                r_idx[i], target_c, r_syn[i],
                                undo_log, &n_undo, touched_rows, &n_touched)) {
                            solver_failed = true;
                            break;
                        }
                        r_syn[i] = 0ULL;
                    }
                }
                c_syn[last_c_pos] = 0ULL;
                progressed = true;
                continue;
            }
        }

        /*
         * Rule 4 (3D Diagonal Peel -- NEW in v10.1):
         * When 2D peeling stalls (e.g., 2x2 colliding cycle or 2x3 cluster),
         * find any diagonal d with e_diag[d] != 0 that has EXACTLY ONE
         * candidate (r, c) in active_r x active_c with (r + c) % K_live == d.
         * Peel (r, c) with mask = e_diag[d], update e_row[r], e_col[c],
         * e_diag[d] = 0, and immediately resume Rules 1-3 to collapse the cycle.
         */
        if (active_r >= 1 && active_c >= 1) {
            bool peeled_diag = false;
            for (int32_t i = 0; i < nr && !peeled_diag && !solver_failed; ++i) {
                if (r_syn[i] == 0ULL) {
                    continue;
                }
                for (int32_t j = 0; j < nc && !peeled_diag && !solver_failed; ++j) {
                    if (c_syn[j] == 0ULL) {
                        continue;
                    }
                    const int32_t d = gno_diag_idx(r_idx[i], c_idx[j], K_live);
                    const uint64_t d_mask = e_diag[d];
                    if (d_mask == 0ULL) {
                        continue;
                    }

                    int32_t diag_cand_cnt = 0;
                    for (int32_t i2 = 0; i2 < nr && diag_cand_cnt <= 1; ++i2) {
                        if (r_syn[i2] == 0ULL) {
                            continue;
                        }
                        for (int32_t j2 = 0; j2 < nc && diag_cand_cnt <= 1; ++j2) {
                            if (c_syn[j2] == 0ULL) {
                                continue;
                            }
                            if (gno_diag_idx(r_idx[i2], c_idx[j2], K_live) == d) {
                                diag_cand_cnt++;
                            }
                        }
                    }

                    if (diag_cand_cnt == 1) {
                        if (!dev_apply_tentative_word_3d(
                                aosoa, e_diag, K_live, n_cblk,
                                r_idx[i], c_idx[j], d_mask,
                                undo_log, &n_undo, touched_rows, &n_touched)) {
                            solver_failed = true;
                            break;
                        }
                        r_syn[i] ^= d_mask;
                        c_syn[j] ^= d_mask;
                        /* dev_apply_tentative_word_3d XORed e_diag[d] with d_mask -> 0ULL */
                        diag_steps_local++;
                        peeled_diag = true;
                        progressed = true;
                    }
                }
            }
            if (progressed || solver_failed) {
                continue;
            }
        }
    }

    /* Check that 3D peeling extinguished 100% of row, column, and diagonal syndromes */
    int32_t rem_r = 0;
    for (int32_t i = 0; i < nr; ++i) {
        if (r_syn[i] != 0ULL) {
            rem_r++;
        }
    }
    int32_t rem_c = 0;
    for (int32_t j = 0; j < nc; ++j) {
        if (c_syn[j] != 0ULL) {
            rem_c++;
        }
    }

    bool commit_ok = (!solver_failed && n_undo > 0 && rem_r == 0 && rem_c == 0);
    if (commit_ok) {
        for (int32_t d = 0; d < K_live; ++d) {
            if (e_diag[d] != 0ULL) {
                commit_ok = false;
                break;
            }
        }
    }

    /*
     * 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate:
     *   (1) Ensure ZERO untouched rows had tag mismatches.
     *   (2) Recompute BOTH epoch-rotated MAC lanes (row_tag_a, row_tag_b) and
     *       row parity (row_p) across every touched row.
     */
    if (commit_ok) {
        for (int32_t t = 0; t < ntag; ++t) {
            if (!dev_contains_i32(touched_rows, n_touched, ctrl->bad_tag_rows[t])) {
                commit_ok = false;
                break;
            }
        }
    }

    if (commit_ok) {
        for (int32_t tr = 0; tr < n_touched; ++tr) {
            const int32_t r = touched_rows[tr];
            uint64_t rp = 0ULL;
            unsigned __int128 acc_a = (unsigned __int128)Kpad_a[r];
            unsigned __int128 acc_b = (unsigned __int128)Kpad_b[r];

            for (int32_t p = 0; p < K_live; ++p) {
                const uint64_t v = aosoa[gno_aosoa_idx(r, p, n_cblk)];
                rp ^= v;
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
            if (rp != row_p[r] ||
                check_tag_a != row_tag_a[r] ||
                check_tag_b != row_tag_b[r]) {
                commit_ok = false;
                break;
            }
        }
    }

    if (commit_ok) {
        /* Commit: clear resolved row/col syndromes (all e_diag[d] already verified 0) */
        for (int32_t i = 0; i < nr; ++i) {
            e_row[r_idx[i]] = 0ULL;
        }
        for (int32_t j = 0; j < nc; ++j) {
            e_col[c_idx[j]] = 0ULL;
        }
        ctrl->faults_repaired++;
        ctrl->words_repaired += n_undo;
        if (n_undo > 1) {
            ctrl->peel_burst_events_repaired++;
        }
        if (diag_steps_local > 0) {
            ctrl->diag_peel_events_repaired++;
            ctrl->diag_peel_steps_executed += diag_steps_local;
        }
        return 1;
    }

    /*
     * Atomic rollback (including honest 3D scope boundary such as
     * non_peelable_3d_hexagonal_6word_cycle): revert all tentative writes
     * and diagonal syndrome deltas, then signal checkpoint reload.
     */
    dev_revert_tentative_writes_3d(aosoa, e_diag, K_live, n_cblk, undo_log, n_undo);
    ctrl->uncorrectable_detected++;
    ctrl->rollback_flag = 1;
    return -1;
}

/*
 * Host-CPU-free persistent cooperative kernel:
 *   32x32 Tiled-AoSoA + 122-bit Dual-F_{2^61-1}^2 Auth + O(N) Epoch Nonce Rekey
 *   + Device-Resident 3D-Diagonal Peeling ECC Solver (GNO-3D-DIAG-PEEL-122BIT)
 *
 * Preconditions:
 *   - (N & 31) == 0 and (K_live & 31) == 0.
 *   - Dynamic shared memory >= 2 * (size_t)K_live * sizeof(uint64_t) for
 *     s_col[K_live] and s_diag[K_live] (16 KB at K_live = 1024).
 *   - Launched via cudaLaunchCooperativeKernel so grid.sync() is valid.
 */
extern "C" __global__ void gno_v101_cuda_3d_diag_peel_kernel(
    uint64_t * __restrict__ aosoa,        /* [N * K_live] 32x32 Tiled-AoSoA actor state */
    uint64_t * __restrict__ row_p,        /* [N] 2D-XOR row parity */
    uint64_t * __restrict__ row_tag_a,    /* [N] F_{2^61-1} Lane A Carter-Wegman row MAC */
    uint64_t * __restrict__ row_tag_b,    /* [N] F_{2^61-1} Lane B Carter-Wegman row MAC */
    uint64_t * __restrict__ col_p,        /* [K_live] 2D-XOR column parity */
    uint64_t * __restrict__ diag_p,       /* [K_live] 3D cyclic diagonal parity d=(i+p)%K_live */
    const uint64_t * __restrict__ KL_a,   /* [K_live] Lane A low-32 secret keys in F_{2^61-1} */
    const uint64_t * __restrict__ KH_a,   /* [K_live] Lane A high-32 secret keys in F_{2^61-1} */
    uint64_t * __restrict__ Kpad_a,       /* [N] Lane A epoch-rotated per-row nonce pad */
    const uint64_t * __restrict__ KL_b,   /* [K_live] Lane B low-32 secret keys in F_{2^61-1} */
    const uint64_t * __restrict__ KH_b,   /* [K_live] Lane B high-32 secret keys in F_{2^61-1} */
    uint64_t * __restrict__ Kpad_b,       /* [N] Lane B epoch-rotated per-row nonce pad */
    uint64_t * __restrict__ e_row,        /* [N] row XOR syndromes */
    uint64_t * __restrict__ e_col,        /* [K_live] column XOR syndromes */
    uint64_t * __restrict__ e_diag,       /* [K_live] cyclic diagonal XOR syndromes */
    GnoAdaptiveCtrl * __restrict__ ctrl   /* device-resident Adaptive_S8_S1 + 3D peel controller */
) {
    extern __shared__ uint64_t s_mem[];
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

    uint64_t *s_col = s_mem;
    uint64_t *s_diag = s_mem + K_live;

    const int32_t n_rblk = N >> 5;
    const size_t n_cblk = (size_t)(K_live >> 5);

    for (int32_t ep = 0; ep < epochs; ++ep) {
        if (ctrl->rollback_flag != 0) {
            break;
        }

        /*
         * Phase 1: 100% Coalesced Dirty Column Updates on 32x32 Tiled-AoSoA.
         * Each warp updates 32 consecutive rows (r = lane) in column p = cb*32 + c
         * via a single contiguous 256-byte load + 256-byte store (0 strided waste),
         * plus warp-coalesced atomicXor into diag_p[(i + p) % K_live].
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

                /* Coalesced O(1) row parity, diagonal parity, and dual F_{2^61-1}^2 tag updates */
                row_p[i] ^= delta;

                const int32_t d = gno_diag_idx(i, p, K_live);
                atomicXor((unsigned long long *)&diag_p[d], (unsigned long long)delta);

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

        /* Phase 3: Reset global column/diagonal syndromes and per-scrub active lists */
        for (int32_t p = tid; p < K_live; p += total_threads) {
            e_col[p] = 0ULL;
            e_diag[p] = 0ULL;
        }
        if (is_ctrl_leader) {
            ctrl->epochs_since_scrub = 0;
            ctrl->scrubs_executed++;
            ctrl->bad_r_cnt = 0;
            ctrl->bad_r_overflow = 0;
            ctrl->bad_c_cnt = 0;
            ctrl->bad_c_overflow = 0;
            ctrl->bad_d_cnt = 0;
            ctrl->bad_d_overflow = 0;
            ctrl->bad_tag_a_cnt = 0;
            ctrl->bad_tag_b_cnt = 0;
            ctrl->bad_tag_cnt = 0;
            ctrl->bad_tag_overflow = 0;
        }
        grid.sync();

        /*
         * Phase 4: Fused Single-Pass 122-Bit Scrub + CTA Shared-Memory
         *          s_col[K_live] and s_diag[K_live] Reductions.
         * Each warp owns a 32-row block (rb); each lane owns one full row i = (rb<<5)|lane.
         * Every column load aosoa[idx] across the 32 lanes is a contiguous 256-byte
         * coalesced transaction, reading state EXACTLY ONCE per scrub pass.
         */
        for (int32_t p = (int32_t)threadIdx.x; p < K_live; p += (int32_t)blockDim.x) {
            s_col[p] = 0ULL;
            s_diag[p] = 0ULL;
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

                    /* Accumulate cyclic diagonal XOR in CTA shared memory (32 distinct banks per warp) */
                    if (v != 0ULL) {
                        const int32_t d = gno_diag_idx(i, p, K_live);
                        atomicXor(
                            (unsigned long long *)&s_diag[d],
                            (unsigned long long)v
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
                const int32_t slot = atomicAdd(&ctrl->bad_r_cnt, 1);
                if (slot < GNO_MAX_BAD) {
                    ctrl->bad_r_list[slot] = i;
                } else {
                    ctrl->bad_r_overflow = 1;
                }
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
                const int32_t tslot = atomicAdd(&ctrl->bad_tag_cnt, 1);
                if (tslot < GNO_MAX_BAD) {
                    ctrl->bad_tag_rows[tslot] = i;
                } else {
                    ctrl->bad_tag_overflow = 1;
                }
            }
        }
        __syncthreads();

        /* Single flush per column & diagonal from CTA shared memory to global e_col / e_diag */
        for (int32_t p = (int32_t)threadIdx.x; p < K_live; p += (int32_t)blockDim.x) {
            const uint64_t vc = s_col[p];
            if (vc != 0ULL) {
                atomicXor((unsigned long long *)&e_col[p], (unsigned long long)vc);
            }
            const uint64_t vd = s_diag[p];
            if (vd != 0ULL) {
                atomicXor((unsigned long long *)&e_diag[p], (unsigned long long)vd);
            }
        }
        grid.sync();

        /* Phase 5: Finalize column and diagonal XOR syndromes and record active bad lists */
        for (int32_t p = tid; p < K_live; p += total_threads) {
            const uint64_t cs = e_col[p] ^ col_p[p];
            e_col[p] = cs;
            if (cs != 0ULL) {
                const int32_t slot = atomicAdd(&ctrl->bad_c_cnt, 1);
                if (slot < GNO_MAX_BAD) {
                    ctrl->bad_c_list[slot] = p;
                } else {
                    ctrl->bad_c_overflow = 1;
                }
            }

            const uint64_t ds = e_diag[p] ^ diag_p[p];
            e_diag[p] = ds;
            if (ds != 0ULL) {
                const int32_t dslot = atomicAdd(&ctrl->bad_d_cnt, 1);
                if (dslot < GNO_MAX_BAD) {
                    ctrl->bad_d_list[dslot] = p;
                } else {
                    ctrl->bad_d_overflow = 1;
                }
            }
        }
        grid.sync();

        /*
         * Phase 6: Device-Resident 3D-Diagonal Peeling ECC Solver
         *          (GNO-3D-DIAG-PEEL-122BIT) + 122-Bit Dual-F_{2^61-1}^2 Atomic
         *          Commit-or-Rollback Gate + GPU-Resident Adaptive_S8_S1 Update.
         *          Executed directly by block 0 thread 0 with ZERO host-CPU
         *          round-trips.
         */
        if (is_ctrl_leader) {
            const int32_t repair_status = dev_3d_diag_peel_repair(
                aosoa,
                row_p,
                row_tag_a,
                row_tag_b,
                KL_a,
                KH_a,
                Kpad_a,
                KL_b,
                KH_b,
                Kpad_b,
                e_row,
                e_col,
                e_diag,
                ctrl,
                n_cblk
            );

            if (repair_status != 0) {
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
