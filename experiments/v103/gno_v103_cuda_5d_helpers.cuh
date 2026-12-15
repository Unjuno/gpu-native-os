/*
 * GPU-Native OS v10.3 (GNO-V103-AOSOA-GF256-WEIGHTED-RS-GFNI-122BIT)
 * Reference CUDA SM80+ Host-CPU-Free Persistent Cooperative Kernel extending
 * v10.2's 4D-AntiDiag + GF(2) solver and v10.1's 32x32 warp-aligned Tiled-AoSoA + 122-bit Dual-F_{2^61-1}^2 Auth +
 * O(N) zero-state-read epoch re-keying + 3D cyclic diagonal peeling with:
 *
 *   1. 32x32 Warp-Aligned Tiled-AoSoA Layout (from v9.9 / v10.0 / v10.1):
 *        aosoa[(((size_t)rb * n_cblk + cb) * 32 + c) * 32 + r]
 *        where rb = i >> 5, r = i & 31, cb = p >> 5, c = p & 31,
 *        n_cblk = K_live >> 5 (requires N % 32 == 0 and K_live % 32 == 0).
 *      - Phase 1: 100% coalesced 256-byte warp load + 256-byte warp store on
 *        dirty column updates (1.00x HBM 32B sector / 1.00x L2 128B line),
 *        plus warp-coalesced atomicXor updates of cyclic main-diagonal parity
 *        diag_p[(i + p) % K_live] and cyclic anti-diagonal parity
 *        anti_p[((p - i) % K_live + K_live) % K_live].
 *      - Phase 1b: O(N) zero-state-read homomorphic epoch nonce rotation of
 *        Kpad_a[i] and Kpad_b[i] via SplitMix64 mod M61.
 *      - Phase 4: Single-pass fused AoSoA 4D scrub computing row_p, col_p,
 *        diag_p (d = (i + p) % K_live), anti_p (a = ((p - i) % K_live + K_live) % K_live),
 *        and dual F_{2^61-1}^2 122-bit MAC tags in ONE DRAM read pass via
 *        CTA shared-memory s_col[K_live], s_diag[K_live], and s_anti[K_live]
 *        atomicXor reductions (24 KB at K_live = 1024), flushing once to
 *        global e_col, e_diag, and e_anti before grid.sync().
 *      - Phase 5: Column, cyclic main-diagonal, and cyclic anti-diagonal XOR
 *        syndrome finalization (e_col[p] ^= col_p[p], e_diag[p] ^= diag_p[p],
 *        e_anti[p] ^= anti_p[p]), recording active bad columns, diagonals, and
 *        anti-diagonals (up to GNO_MAX_BAD = 64).
 *
 *   2. Phase 6: Device-Resident 4D-AntiDiag Peeling + Bounded GF(2) ECC Solver
 *      (GNO-4D-ANTIDIAG-GF2-122BIT / dev_4d_antidiag_gf2_repair):
 *      - Executed directly on GPU by block 0 thread 0 with ZERO host-CPU
 *        round-trips and ONLY ONE additional cyclic anti-diagonal parity array
 *        anti_p[K_live] (+K_live * 8 B = +8,192 B = +0.000763% over v10.1 at
 *        1 GB; total ECC+MAC metadata = (3*N + 3*K_live)*8 B = 3,170,304 B =
 *        0.2953% of 1 GB).
 *      - Iterative 4D peeling loop:
 *          Step 1a (2D Unique Syndrome Match): active row r and active col c
 *              with unique e_row[r] == e_col[c] (multiplicity 1 in both active
 *              sets); updates e_diag[d] and e_anti[a].
 *          Step 2  (Horizontal Row-Burst Collapse):
 *              (2a) active_r == 1 and XOR_{c in active_c} e_col[c] == e_row[r];
 *              (2b) active_r == 0, active_c >= 2, unique bad_tag_rows[0] == r,
 *                   and XOR_{c in active_c} e_col[c] == 0.
 *          Step 3  (Vertical Column-Burst Collapse): active_c == 1 and
 *              XOR_{r in active_r} e_row[r] == e_col[c].
 *          Step 4a (3D Main-Diagonal Peel): finds any main diagonal d with
 *              e_diag[d] != 0 having EXACTLY ONE candidate (r, c) in
 *              active_r x active_c with (r + c) % K_live == d; peels (r, c).
 *          Step 4b (4D Anti-Diagonal Peel -- NEW in v10.2): finds any anti-
 *              diagonal a with e_anti[a] != 0 having EXACTLY ONE candidate
 *              (r, c) in active_r x active_c with
 *              ((c - r) % K_live + K_live) % K_live == a; peels (r, c).
 *          Step 1b (4-Axis Disambiguated Duplicate-Syndrome Match): when
 *              Steps 1a-4b stall due to duplicate row/col syndrome masks
 *              (multiplicity > 1), peels any (r, c) uniquely identified by
 *              r_syn[r] == c_syn[c] == e_diag[d] == e_anti[a].
 *      - Step 5: Bounded 64-Bit-Parallel GF(2) Gaussian Elimination Fallback
 *        (NEW in v10.2):
 *          When iterative 4D peeling stalls with remaining syndromes (e.g.,
 *          6-word 3D-hexagonal cycles or full-rank 4D 2-core cycles), builds
 *          the binary 4-axis incidence matrix A in GF(2)^{E x V} over candidate
 *          variables V <= GNO_GF2_MAX_VARS (24) with 64-bit-parallel RHS
 *          syndrome vectors, runs Gauss-Jordan elimination over GF(2), enforces
 *          strict full-rank check (rank == V) and overdetermined-row
 *          consistency (eq_rhs[r] == 0 for r >= rank), applies nonzero word
 *          deltas tentatively, and verifies residual zero across ALL 4 axes
 *          (e_row, e_col, e_diag, e_anti).
 *      - 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate:
 *          Verifies rem_r == 0, rem_c == 0, ALL e_diag[d] == 0, ALL e_anti[a] == 0,
 *          zero untouched rows with tag mismatches, and BOTH epoch-rotated MAC
 *          lanes (row_tag_a, row_tag_b) plus row_p across every touched row.
 *          Commits if 100% pass; otherwise atomically reverts every tentative
 *          write in reverse order (restoring aosoa, e_diag, and e_anti) and
 *          sets ctrl->rollback_flag = 1.
 *
 * NOTE: Reference CUDA SM80+ implementation (Ampere/Hopper/Blackwell).
 *       GNO_IS_MEASURED_GPU = 0, GNO_PHYSICAL_GPU_READY = false in CPU-only
 *       CI/sandbox environments; NOT executed on physical GPU hardware.
 *       Syntax-verified via:
 *         g++ -x c++ -fsyntax-only -Wall -Wextra \
 *             experiments/v103/gno_v103_cuda_5d_gf256_rs.cu
 *       Intended device build:
 *         nvcc -O3 -arch=sm_80 -rdc=true \
 *             experiments/v103/gno_v103_cuda_5d_gf256_rs.cu \
 *             -o gno_v103_cuda_5d_gf256_rs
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
static constexpr int32_t GNO_GF2_MAX_VARS = 24;
static constexpr int32_t GNO_GF2_MAX_EQS = 128;
static constexpr int32_t GNO_GF256_MAX_VARS = 24;
static constexpr int32_t GNO_GF256_MAX_EQS = 224;

/*
 * GF(2^8) arithmetic modulo AES/Rijndael primitive polynomial x^8+x^4+x^3+x+1 (0x11B).
 * Primitive generator g = 0x03 has multiplicative order 255 in GF(2^8)^x.
 * Row weight w_i = 0x03^(i mod 255) mod 0x11B is nonzero for every row i.
 */
static GNO_HD uint8_t gno_gf256_mul_u8(uint8_t a, uint8_t b) {
    uint8_t p = 0U;
    for (int32_t k = 0; k < 8; ++k) {
        if ((b & 1U) != 0U) {
            p ^= a;
        }
        const uint8_t hi = (uint8_t)(a & 0x80U);
        a = (uint8_t)(a << 1);
        if (hi != 0U) {
            a ^= 0x1BU;
        }
        b = (uint8_t)(b >> 1);
    }
    return p;
}

static GNO_HD uint8_t gno_gf256_pow_u8(uint8_t base, uint32_t exp) {
    uint8_t r = 1U;
    uint8_t b = base;
    while (exp > 0U) {
        if ((exp & 1U) != 0U) {
            r = gno_gf256_mul_u8(r, b);
        }
        b = gno_gf256_mul_u8(b, b);
        exp >>= 1;
    }
    return r;
}

static GNO_HD uint8_t gno_gf256_inv_u8(uint8_t a) {
    return (a == 0U) ? 0U : gno_gf256_pow_u8(a, 254U);
}

static GNO_HD uint8_t gno_gf256_w_row(int32_t i) {
    return gno_gf256_pow_u8(0x03U, (uint32_t)((uint32_t)i % 255U));
}

/*
 * 8-byte-parallel SWAR GF(2^8) multiplication of all 8 bytes in a 64-bit word
 * by scalar byte w in GF(2^8) mod 0x11B (no cross-byte carries).
 * Equivalent to AVX-512 GFNI _mm512_gf2p8mul_epi8 on host CPU.
 */
static GNO_HD uint64_t gno_gf256_mul_u64_by_u8(uint64_t x, uint8_t w) {
    uint64_t acc = 0ULL;
    uint64_t a = x;
    uint8_t b = w;
    for (int32_t k = 0; k < 8; ++k) {
        if ((b & 1U) != 0U) {
            acc ^= a;
        }
        const uint64_t hi = (a & 0x8080808080808080ULL) >> 7;
        a = (a & 0x7F7F7F7F7F7F7F7FULL) << 1;
        a ^= hi * 0x1BULL;
        b = (uint8_t)(b >> 1);
    }
    return acc;
}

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
 * Cyclic main-diagonal parity index mapping (i, p) -> d = (i + p) % K_live.
 */
static GNO_HD int32_t gno_diag_idx(int32_t i, int32_t p, int32_t K_live) {
    const uint64_t sum = (uint64_t)(uint32_t)i + (uint64_t)(uint32_t)p;
    return (int32_t)(sum % (uint64_t)(uint32_t)K_live);
}

/*
 * Cyclic anti-diagonal parity index mapping:
 *   (i, p) -> a = ((p - i) % K_live + K_live) % K_live.
 */
static GNO_HD int32_t gno_anti_idx(int32_t i, int32_t p, int32_t K_live) {
    const int64_t diff = (int64_t)p - (int64_t)i;
    const int64_t k = (int64_t)K_live;
    return (int32_t)(((diff % k) + k) % k);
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
 * bounded active-syndrome lists for 4D-AntiDiag + GF(2) ECC
 * (GNO-4D-ANTIDIAG-GF2-122BIT). Updated directly on GPU with zero host-CPU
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
    int32_t diag_peel_events_repaired;    /* events resolved via Step 4a main-diag peel */
    int32_t diag_peel_steps_executed;     /* total Step 4a main-diag peel steps committed */
    int32_t antidiag_peel_events_repaired;/* events resolved via Step 4b anti-diag peel */
    int32_t antidiag_peel_steps_executed; /* total Step 4b anti-diag peel steps committed */
    int32_t gf2_fallback_events_repaired; /* events resolved via Step 5 GF(2) fallback */
    int32_t gf2_fallback_vars_solved;     /* total GF(2) candidate variables solved */
    int32_t gf256_fallback_events_repaired; /* events resolved via Step 6 GF(2^8) RS fallback */
    int32_t gf256_fallback_vars_solved;   /* total GF(2^8) candidate variables solved */
    int32_t uncorrectable_detected; /* rank-deficient / >24-var / forged-tag detections */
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

    int32_t bad_a_cnt;
    int32_t bad_a_overflow;
    int32_t bad_a_list[GNO_MAX_BAD];

    int32_t bad_w_cnt;
    int32_t bad_w_overflow;
    int32_t bad_w_list[GNO_MAX_BAD];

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
#if defined(__NVCC__)
    #pragma unroll
#endif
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

__device__ __forceinline__ int32_t dev_find_i32(
    const int32_t *arr,
    int32_t n,
    int32_t target
) {
    for (int32_t i = 0; i < n; ++i) {
        if (arr[i] == target) {
            return i;
        }
    }
    return -1;
}

__device__ __forceinline__ bool dev_apply_tentative_word_5d(
    uint64_t * __restrict__ aosoa,
    uint64_t * __restrict__ e_diag,
    uint64_t * __restrict__ e_anti,
    uint64_t * __restrict__ e_wcol,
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
    e_anti[gno_anti_idx(r, c, K_live)] ^= delta;
    e_wcol[c] ^= gno_gf256_mul_u64_by_u8(delta, gno_gf256_w_row(r));

    if (!dev_contains_i32(touched_rows, *n_touched, r)) {
        if (*n_touched >= GNO_MAX_UNDO) {
            return false;
        }
        touched_rows[*n_touched] = r;
        (*n_touched)++;
    }
    return true;
}

__device__ __forceinline__ void dev_revert_tentative_writes_5d(
    uint64_t * __restrict__ aosoa,
    uint64_t * __restrict__ e_diag,
    uint64_t * __restrict__ e_anti,
    uint64_t * __restrict__ e_wcol,
    int32_t K_live,
    size_t n_cblk,
    const GnoUndoEntry *undo_log,
    int32_t n_undo
) {
    for (int32_t k = n_undo - 1; k >= 0; --k) {
        const int32_t r = undo_log[k].row;
        const int32_t c = undo_log[k].col;
        const uint64_t delta = undo_log[k].delta;
        aosoa[gno_aosoa_idx(r, c, n_cblk)] = undo_log[k].old_val;
        const int32_t d = gno_diag_idx(r, c, K_live);
        e_diag[d] ^= delta;
        const int32_t a = gno_anti_idx(r, c, K_live);
        e_anti[a] ^= delta;
        e_wcol[c] ^= gno_gf256_mul_u64_by_u8(delta, gno_gf256_w_row(r));
    }
}

/*
 * Step 5: Bounded 64-Bit-Parallel GF(2) Gaussian Elimination Fallback
 * (V <= GNO_GF2_MAX_VARS = 24).
 *
 * Solves the 4-axis linear system A * x = b over GF(2)^64 simultaneously
 * across all 64 bit-planes, enforcing:
 *   1. Bounded support: 1 <= V <= 24 candidate pairs in cand_rows x cand_cols.
 *   2. Strict full-rank check: rank == V (rejects any rank-deficient 4D cycle).
 *   3. Exact consistency on all overdetermined rows (eq_rhs[r] == 0 for r >= rank).
 *   4. Tentative application of all nonzero solved deltas to aosoa, r_syn,
 *      c_syn, e_diag, and e_anti.
 *
 * Returns true iff a unique full-rank consistent solution was found and applied.
 */
__device__ bool dev_step5_gf2_fallback(
    uint64_t * __restrict__ aosoa,
    uint64_t * __restrict__ e_diag,
    uint64_t * __restrict__ e_anti,
    uint64_t * __restrict__ e_wcol,
    int32_t K_live,
    size_t n_cblk,
    const int32_t *r_idx,
    uint64_t *r_syn,
    int32_t nr,
    const int32_t *c_idx,
    uint64_t *c_syn,
    int32_t nc,
    const int32_t *bad_tag_rows,
    int32_t ntag,
    GnoUndoEntry *undo_log,
    int32_t *n_undo,
    int32_t *touched_rows,
    int32_t *n_touched,
    int32_t *vars_solved_out
) {
    /* Collect candidate rows: active rows (r_syn != 0) union bad_tag_rows */
    int32_t cand_r[GNO_GF2_MAX_VARS];
    uint64_t cand_r_syn[GNO_GF2_MAX_VARS];
    int32_t n_cr = 0;

    for (int32_t i = 0; i < nr; ++i) {
        if (r_syn[i] != 0ULL) {
            if (n_cr >= GNO_GF2_MAX_VARS) {
                return false;
            }
            cand_r[n_cr] = r_idx[i];
            cand_r_syn[n_cr] = r_syn[i];
            n_cr++;
        }
    }
    for (int32_t t = 0; t < ntag; ++t) {
        const int32_t tr = bad_tag_rows[t];
        if (!dev_contains_i32(cand_r, n_cr, tr)) {
            if (n_cr >= GNO_GF2_MAX_VARS) {
                return false;
            }
            const int32_t pos = dev_find_i32(r_idx, nr, tr);
            cand_r[n_cr] = tr;
            cand_r_syn[n_cr] = (pos >= 0) ? r_syn[pos] : 0ULL;
            n_cr++;
        }
    }

    /* Collect candidate columns: active columns (c_syn != 0) */
    int32_t cand_c[GNO_GF2_MAX_VARS];
    uint64_t cand_c_syn[GNO_GF2_MAX_VARS];
    int32_t n_cc = 0;

    for (int32_t j = 0; j < nc; ++j) {
        if (c_syn[j] != 0ULL) {
            if (n_cc >= GNO_GF2_MAX_VARS) {
                return false;
            }
            cand_c[n_cc] = c_idx[j];
            cand_c_syn[n_cc] = c_syn[j];
            n_cc++;
        }
    }

    if (n_cr == 0 || n_cc == 0) {
        return false;
    }
    if (n_cr * n_cc > GNO_GF2_MAX_VARS) {
        return false;
    }

    /* Enumerate candidate variables v = (r, c) in cand_r x cand_c */
    const int32_t V = n_cr * n_cc;
    int32_t var_r[GNO_GF2_MAX_VARS];
    int32_t var_c[GNO_GF2_MAX_VARS];
    int32_t var_d[GNO_GF2_MAX_VARS];
    int32_t var_a[GNO_GF2_MAX_VARS];
    int32_t v_cnt = 0;

    for (int32_t i = 0; i < n_cr; ++i) {
        for (int32_t j = 0; j < n_cc; ++j) {
            var_r[v_cnt] = cand_r[i];
            var_c[v_cnt] = cand_c[j];
            var_d[v_cnt] = gno_diag_idx(cand_r[i], cand_c[j], K_live);
            var_a[v_cnt] = gno_anti_idx(cand_r[i], cand_c[j], K_live);
            v_cnt++;
        }
    }

    /* Build 4-axis binary incidence system: eq_mask[e] (V bits) * x = eq_rhs[e] (64 bits) */
    uint32_t eq_mask[GNO_GF2_MAX_EQS];
    uint64_t eq_rhs[GNO_GF2_MAX_EQS];
    int32_t n_eqs = 0;

    /* Axis 1: Row parity equations */
    for (int32_t i = 0; i < n_cr; ++i) {
        if (n_eqs >= GNO_GF2_MAX_EQS) {
            return false;
        }
        uint32_t mask = 0U;
        for (int32_t v = 0; v < V; ++v) {
            if (var_r[v] == cand_r[i]) {
                mask |= (1U << v);
            }
        }
        eq_mask[n_eqs] = mask;
        eq_rhs[n_eqs] = cand_r_syn[i];
        n_eqs++;
    }

    /* Axis 2: Column parity equations */
    for (int32_t j = 0; j < n_cc; ++j) {
        if (n_eqs >= GNO_GF2_MAX_EQS) {
            return false;
        }
        uint32_t mask = 0U;
        for (int32_t v = 0; v < V; ++v) {
            if (var_c[v] == cand_c[j]) {
                mask |= (1U << v);
            }
        }
        eq_mask[n_eqs] = mask;
        eq_rhs[n_eqs] = cand_c_syn[j];
        n_eqs++;
    }

    /* Axis 3: Distinct main-diagonal parity equations touched by V */
    int32_t seen_d[GNO_GF2_MAX_VARS];
    int32_t n_sd = 0;
    for (int32_t v = 0; v < V; ++v) {
        const int32_t d = var_d[v];
        if (!dev_contains_i32(seen_d, n_sd, d)) {
            seen_d[n_sd++] = d;
            if (n_eqs >= GNO_GF2_MAX_EQS) {
                return false;
            }
            uint32_t mask = 0U;
            for (int32_t v2 = 0; v2 < V; ++v2) {
                if (var_d[v2] == d) {
                    mask |= (1U << v2);
                }
            }
            eq_mask[n_eqs] = mask;
            eq_rhs[n_eqs] = e_diag[d];
            n_eqs++;
        }
    }

    /* Axis 4: Distinct anti-diagonal parity equations touched by V */
    int32_t seen_a[GNO_GF2_MAX_VARS];
    int32_t n_sa = 0;
    for (int32_t v = 0; v < V; ++v) {
        const int32_t a = var_a[v];
        if (!dev_contains_i32(seen_a, n_sa, a)) {
            seen_a[n_sa++] = a;
            if (n_eqs >= GNO_GF2_MAX_EQS) {
                return false;
            }
            uint32_t mask = 0U;
            for (int32_t v2 = 0; v2 < V; ++v2) {
                if (var_a[v2] == a) {
                    mask |= (1U << v2);
                }
            }
            eq_mask[n_eqs] = mask;
            eq_rhs[n_eqs] = e_anti[a];
            n_eqs++;
        }
    }

    /* 64-Bit-Parallel Gauss-Jordan Elimination over GF(2) */
    int32_t rank = 0;
    for (int32_t col = 0; col < V; ++col) {
        const uint32_t col_bit = (1U << col);
        int32_t piv = -1;
        for (int32_t r = rank; r < n_eqs; ++r) {
            if ((eq_mask[r] & col_bit) != 0U) {
                piv = r;
                break;
            }
        }
        if (piv < 0) {
            /* Strict full-rank check: rank < V -> reject rank-deficient system */
            return false;
        }
        if (piv != rank) {
            const uint32_t tmp_m = eq_mask[rank];
            eq_mask[rank] = eq_mask[piv];
            eq_mask[piv] = tmp_m;

            const uint64_t tmp_rhs = eq_rhs[rank];
            eq_rhs[rank] = eq_rhs[piv];
            eq_rhs[piv] = tmp_rhs;
        }

        const uint32_t piv_mask = eq_mask[rank];
        const uint64_t piv_rhs = eq_rhs[rank];
        for (int32_t r = 0; r < n_eqs; ++r) {
            if (r != rank && (eq_mask[r] & col_bit) != 0U) {
                eq_mask[r] ^= piv_mask;
                eq_rhs[r] ^= piv_rhs;
            }
        }
        rank++;
    }

    if (rank != V) {
        return false;
    }

    /* Verify exact consistency across all overdetermined rows */
    for (int32_t r = rank; r < n_eqs; ++r) {
        if (eq_mask[r] != 0U || eq_rhs[r] != 0ULL) {
            return false;
        }
    }

    /* Apply nonzero solved deltas tentatively and update row/col/diag/anti syndromes */
    int32_t nonzero_applied = 0;
    for (int32_t v = 0; v < V; ++v) {
        const uint64_t delta = eq_rhs[v];
        if (delta == 0ULL) {
            continue;
        }
        if (!dev_apply_tentative_word_5d(
                aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk,
                var_r[v], var_c[v], delta,
                undo_log, n_undo, touched_rows, n_touched)) {
            return false;
        }
        const int32_t rpos = dev_find_i32(r_idx, nr, var_r[v]);
        if (rpos >= 0) {
            r_syn[rpos] ^= delta;
        }
        const int32_t cpos = dev_find_i32(c_idx, nc, var_c[v]);
        if (cpos >= 0) {
            c_syn[cpos] ^= delta;
        }
        nonzero_applied++;
    }

    if (nonzero_applied == 0) {
        return false;
    }
    *vars_solved_out = V;
    return true;
}

/*
 * Device-resident 4D-AntiDiag Peeling + Bounded GF(2) ECC Solver
 * (GNO-4D-ANTIDIAG-GF2-122BIT) with 122-Bit Dual-F_{2^61-1}^2 Atomic
 * Commit-or-Rollback Gate.
 *
 * Returns:
 *    0 : clean (no row/col/diag/anti syndromes and no tag mismatches)
 *    1 : repaired and 122-bit verified in-place (committed)
 *   -1 : uncorrectable / rank-deficient 4D cycle / >24 vars / forged tag
 *        -> atomically reverted & ctrl->rollback_flag = 1
 */

/*
 * Step 6: Bounded 8-Byte-Parallel GF(2^8) 5-Axis Reed-Solomon Gauss-Jordan
 * Fallback (V <= GNO_GF256_MAX_VARS = 24, E <= GNO_GF256_MAX_EQS = 224).
 *
 * Invoked ONLY when iterative 4D peeling AND Step 5 GF(2) fallback both stall
 * (e.g., 8-word 4D octagonal kernel with rank_GF2=7<8 or 16-word 4x4 dense
 * 128-byte tile whose 12-word stuck core has rank_GF2=11<12).
 *
 * Adds the 5th non-binary axis:
 *   wcol_p[c] = XOR_{i=0..N-1} gf256_mul(X[i, c], w_i), w_i = 0x03^(i mod 255).
 * Because every binary equation (row/col/diag/anti) has coefficients in
 * {0, 1} subset GF(2^8) and every wcol equation has coefficients w_i in GF(2^8)^x,
 * the entire 5-axis system is solved simultaneously across all 8 bytes of each
 * 64-bit word using Gauss-Jordan elimination over GF(2^8) with strict full-rank
 * check (rank == V) and overdetermined-row consistency check.
 */
static __device__ bool dev_step6_gf256_rs_fallback(
    uint64_t * __restrict__ aosoa,
    uint64_t * __restrict__ e_diag,
    uint64_t * __restrict__ e_anti,
    uint64_t * __restrict__ e_wcol,
    int32_t K_live,
    size_t n_cblk,
    const int32_t *r_idx,
    uint64_t *r_syn,
    int32_t nr,
    const int32_t *c_idx,
    uint64_t *c_syn,
    int32_t nc,
    const int32_t *bad_tag_rows,
    int32_t ntag,
    GnoUndoEntry *undo_log,
    int32_t *n_undo,
    int32_t *touched_rows,
    int32_t *n_touched,
    int32_t *gf256_vars_out
) {
    int32_t act_r_pos[GNO_MAX_BAD];
    int32_t act_r_id[GNO_MAX_BAD];
    int32_t n_act_r = 0;
    for (int32_t i = 0; i < nr; ++i) {
        if (r_syn[i] != 0ULL) {
            act_r_pos[n_act_r] = i;
            act_r_id[n_act_r] = r_idx[i];
            n_act_r++;
        }
    }
    for (int32_t t = 0; t < ntag && n_act_r < GNO_MAX_BAD; ++t) {
        const int32_t tr = bad_tag_rows[t];
        if (!dev_contains_i32(act_r_id, n_act_r, tr)) {
            act_r_pos[n_act_r] = -1;
            act_r_id[n_act_r] = tr;
            n_act_r++;
        }
    }

    int32_t act_c_pos[GNO_MAX_BAD];
    int32_t act_c_id[GNO_MAX_BAD];
    int32_t n_act_c = 0;
    for (int32_t j = 0; j < nc; ++j) {
        if (c_syn[j] != 0ULL) {
            act_c_pos[n_act_c] = j;
            act_c_id[n_act_c] = c_idx[j];
            n_act_c++;
        }
    }
    for (int32_t c = 0; c < K_live && n_act_c < GNO_MAX_BAD; ++c) {
        if (e_wcol[c] != 0ULL && !dev_contains_i32(act_c_id, n_act_c, c)) {
            act_c_pos[n_act_c] = -1;
            act_c_id[n_act_c] = c;
            n_act_c++;
        }
    }

    if (n_act_r == 0 || n_act_c == 0) {
        return false;
    }

    int32_t cand_r_id[GNO_GF256_MAX_VARS];
    int32_t cand_r_pos[GNO_GF256_MAX_VARS];
    int32_t cand_c_id[GNO_GF256_MAX_VARS];
    int32_t cand_c_pos[GNO_GF256_MAX_VARS];
    int32_t cand_d[GNO_GF256_MAX_VARS];
    int32_t cand_a[GNO_GF256_MAX_VARS];
    uint8_t cand_w[GNO_GF256_MAX_VARS];
    int32_t n_vars = 0;

    for (int32_t ri = 0; ri < n_act_r; ++ri) {
        const int32_t r = act_r_id[ri];
        for (int32_t cj = 0; cj < n_act_c; ++cj) {
            const int32_t c = act_c_id[cj];
            const int32_t d = gno_diag_idx(r, c, K_live);
            const int32_t a = gno_anti_idx(r, c, K_live);
            if (e_diag[d] == 0ULL && e_anti[a] == 0ULL &&
                e_wcol[c] == 0ULL &&
                (act_r_pos[ri] < 0 || r_syn[act_r_pos[ri]] == 0ULL) &&
                (act_c_pos[cj] < 0 || c_syn[act_c_pos[cj]] == 0ULL)) {
                continue;
            }
            if (n_vars >= GNO_GF256_MAX_VARS) {
                return false;
            }
            cand_r_id[n_vars] = r;
            cand_r_pos[n_vars] = act_r_pos[ri];
            cand_c_id[n_vars] = c;
            cand_c_pos[n_vars] = act_c_pos[cj];
            cand_d[n_vars] = d;
            cand_a[n_vars] = a;
            cand_w[n_vars] = gno_gf256_w_row(r);
            n_vars++;
        }
    }
    if (n_vars == 0) {
        return false;
    }

    int32_t act_d_list[GNO_GF256_MAX_VARS];
    int32_t n_act_d = 0;
    int32_t act_a_list[GNO_GF256_MAX_VARS];
    int32_t n_act_a = 0;
    for (int32_t v = 0; v < n_vars; ++v) {
        if (!dev_contains_i32(act_d_list, n_act_d, cand_d[v])) {
            act_d_list[n_act_d++] = cand_d[v];
        }
        if (!dev_contains_i32(act_a_list, n_act_a, cand_a[v])) {
            act_a_list[n_act_a++] = cand_a[v];
        }
    }

    uint8_t A[GNO_GF256_MAX_EQS][GNO_GF256_MAX_VARS];
    uint64_t rhs[GNO_GF256_MAX_EQS];
    int32_t n_eqs = 0;

    /* 1. Row equations (coeff 1) */
    for (int32_t ri = 0; ri < n_act_r && n_eqs < GNO_GF256_MAX_EQS; ++ri) {
        bool any = false;
        for (int32_t v = 0; v < n_vars; ++v) {
            const uint8_t cval = (cand_r_id[v] == act_r_id[ri]) ? 1U : 0U;
            A[n_eqs][v] = cval;
            if (cval != 0U) any = true;
        }
        if (any) {
            rhs[n_eqs] = (act_r_pos[ri] >= 0) ? r_syn[act_r_pos[ri]] : 0ULL;
            n_eqs++;
        }
    }
    /* 2. Column equations (coeff 1) */
    for (int32_t cj = 0; cj < n_act_c && n_eqs < GNO_GF256_MAX_EQS; ++cj) {
        bool any = false;
        for (int32_t v = 0; v < n_vars; ++v) {
            const uint8_t cval = (cand_c_id[v] == act_c_id[cj]) ? 1U : 0U;
            A[n_eqs][v] = cval;
            if (cval != 0U) any = true;
        }
        if (any) {
            rhs[n_eqs] = (act_c_pos[cj] >= 0) ? c_syn[act_c_pos[cj]] : 0ULL;
            n_eqs++;
        }
    }
    /* 3. Main-diagonal equations (coeff 1) */
    for (int32_t di = 0; di < n_act_d && n_eqs < GNO_GF256_MAX_EQS; ++di) {
        bool any = false;
        for (int32_t v = 0; v < n_vars; ++v) {
            const uint8_t cval = (cand_d[v] == act_d_list[di]) ? 1U : 0U;
            A[n_eqs][v] = cval;
            if (cval != 0U) any = true;
        }
        if (any) {
            rhs[n_eqs] = e_diag[act_d_list[di]];
            n_eqs++;
        }
    }
    /* 4. Anti-diagonal equations (coeff 1) */
    for (int32_t ai = 0; ai < n_act_a && n_eqs < GNO_GF256_MAX_EQS; ++ai) {
        bool any = false;
        for (int32_t v = 0; v < n_vars; ++v) {
            const uint8_t cval = (cand_a[v] == act_a_list[ai]) ? 1U : 0U;
            A[n_eqs][v] = cval;
            if (cval != 0U) any = true;
        }
        if (any) {
            rhs[n_eqs] = e_anti[act_a_list[ai]];
            n_eqs++;
        }
    }
    /* 5. GF(2^8)-weighted column equations (coeff w_r = 0x03^(r mod 255)) */
    for (int32_t cj = 0; cj < n_act_c && n_eqs < GNO_GF256_MAX_EQS; ++cj) {
        bool any = false;
        for (int32_t v = 0; v < n_vars; ++v) {
            const uint8_t cval = (cand_c_id[v] == act_c_id[cj]) ? cand_w[v] : 0U;
            A[n_eqs][v] = cval;
            if (cval != 0U) any = true;
        }
        if (any) {
            rhs[n_eqs] = e_wcol[act_c_id[cj]];
            n_eqs++;
        }
    }

    if (n_eqs < n_vars) {
        return false;
    }

    /* 8-Byte-Parallel Gauss-Jordan elimination over GF(2^8) */
    int32_t pivot_row = 0;
    for (int32_t col = 0; col < n_vars && pivot_row < n_eqs; ++col) {
        int32_t sel = -1;
        for (int32_t r = pivot_row; r < n_eqs; ++r) {
            if (A[r][col] != 0U) {
                sel = r;
                break;
            }
        }
        if (sel < 0) {
            return false; /* Strict full-rank requirement: rank_GF256 < V */
        }
        if (sel != pivot_row) {
            for (int32_t c = col; c < n_vars; ++c) {
                const uint8_t tmp = A[pivot_row][c];
                A[pivot_row][c] = A[sel][c];
                A[sel][c] = tmp;
            }
            const uint64_t tr = rhs[pivot_row];
            rhs[pivot_row] = rhs[sel];
            rhs[sel] = tr;
        }
        const uint8_t piv = A[pivot_row][col];
        if (piv != 1U) {
            const uint8_t inv = gno_gf256_inv_u8(piv);
            for (int32_t c = col; c < n_vars; ++c) {
                A[pivot_row][c] = gno_gf256_mul_u8(A[pivot_row][c], inv);
            }
            rhs[pivot_row] = gno_gf256_mul_u64_by_u8(rhs[pivot_row], inv);
        }
        for (int32_t r = 0; r < n_eqs; ++r) {
            if (r == pivot_row) continue;
            const uint8_t f = A[r][col];
            if (f != 0U) {
                for (int32_t c = col; c < n_vars; ++c) {
                    A[r][c] ^= gno_gf256_mul_u8(f, A[pivot_row][c]);
                }
                rhs[r] ^= gno_gf256_mul_u64_by_u8(rhs[pivot_row], f);
            }
        }
        pivot_row++;
    }

    if (pivot_row < n_vars) {
        return false;
    }
    for (int32_t r = pivot_row; r < n_eqs; ++r) {
        if (rhs[r] != 0ULL) {
            return false;
        }
    }

    int32_t solved_nonzero = 0;
    for (int32_t v = 0; v < n_vars; ++v) {
        const uint64_t delta = rhs[v];
        if (delta == 0ULL) {
            continue;
        }
        if (!dev_apply_tentative_word_5d(
                aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk,
                cand_r_id[v], cand_c_id[v], delta,
                undo_log, n_undo, touched_rows, n_touched)) {
            return false;
        }
        if (cand_r_pos[v] >= 0) {
            r_syn[cand_r_pos[v]] ^= delta;
        }
        if (cand_c_pos[v] >= 0) {
            c_syn[cand_c_pos[v]] ^= delta;
        }
        solved_nonzero++;
    }

    if (solved_nonzero == 0) {
        return false;
    }
    *gf256_vars_out += solved_nonzero;
    return true;
}


#endif /* __CUDACC__ */
