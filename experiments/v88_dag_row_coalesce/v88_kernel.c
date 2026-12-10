#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v88.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V88_USE_AVX512 1
#else
#define GNO_V88_USE_AVX512 0
#endif

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t clamp_u32(uint32_t val, uint32_t lo, uint32_t hi) {
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

static inline uint32_t popcount4(uint8_t mask) {
    uint32_t cnt = 0;
    for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
        if (mask & (1U << w)) cnt++;
    }
    return cnt;
}

static inline uint32_t popcount32(uint32_t mask) {
    return (uint32_t)__builtin_popcount(mask);
}

typedef struct {
    uint8_t  valid;
    uint8_t  dirty_count;
    uint16_t _pad0;
    uint32_t prog_id;
    uint32_t prog_version;
    uint32_t read_row_mask;
    uint32_t write_row_mask;
    uint64_t last_used;
    uint8_t  dirty_rows[GNO_V88_NROWS];
    uint64_t pow_mat[GNO_V88_MAX_POWS][GNO_V88_NROWS][GNO_V88_NROWS];
} L1PlanV88;

typedef struct {
    uint8_t  valid;
    uint8_t  dirty_count;
    uint16_t hit_count;
    uint32_t prog_id;
    uint32_t prog_version;
    uint32_t read_row_mask;
    uint32_t write_row_mask;
    uint64_t last_used;
    uint8_t  dirty_rows[GNO_V88_NROWS];
    uint16_t nnz_per_pow[GNO_V88_MAX_POWS];
    uint8_t  entry_dirty_idx[GNO_V88_MAX_POWS][GNO_V88_L2_MAX_NNZ_PER_POW];
    uint8_t  entry_col[GNO_V88_MAX_POWS][GNO_V88_L2_MAX_NNZ_PER_POW];
    uint64_t entry_val[GNO_V88_MAX_POWS][GNO_V88_L2_MAX_NNZ_PER_POW];
} L2CompactPlanV88;

typedef struct {
    L1PlanV88 l1[GNO_V88_L1_CAP];
    L2CompactPlanV88 l2[GNO_V88_L2_CAP];
    uint64_t clock_tick;
    uint32_t consecutive_misses;
    uint32_t serial_wave_streak;
    GnoV88Stats stats;
    /* Scratchpads for WAR-safe dirty execution and sparse/full rollback */
    uint64_t dirty_tmp[GNO_V88_NROWS][GNO_V88_LANES];
    uint64_t rollback_buf[GNO_V88_NROWS][GNO_V88_LANES];
} GnoV88Engine;

void* gno_v88_engine_create(void) {
    GnoV88Engine* eng = (GnoV88Engine*)calloc(1, sizeof(GnoV88Engine));
    return (void*)eng;
}

void gno_v88_engine_destroy(void* engine) {
    free(engine);
}

void gno_v88_engine_reset(void* engine) {
    if (!engine) return;
    GnoV88Engine* eng = (GnoV88Engine*)engine;
    for (int i = 0; i < GNO_V88_L1_CAP; ++i) eng->l1[i].valid = 0;
    for (int i = 0; i < GNO_V88_L2_CAP; ++i) eng->l2[i].valid = 0;
    eng->clock_tick = 0;
    eng->consecutive_misses = 0;
    eng->serial_wave_streak = 0;
    memset(&eng->stats, 0, sizeof(eng->stats));
}

uint64_t gno_v88_engine_cache_bytes(void) {
    return (uint64_t)(sizeof(L1PlanV88) * GNO_V88_L1_CAP +
                      sizeof(L2CompactPlanV88) * GNO_V88_L2_CAP);
}

uint32_t gno_v88_has_avx512(void) {
    return (uint32_t)GNO_V88_USE_AVX512;
}

void gno_v88_get_stats(const void* engine, GnoV88Stats* out_stats) {
    if (!engine || !out_stats) return;
    const GnoV88Engine* eng = (const GnoV88Engine*)engine;
    *out_stats = eng->stats;
}

uint64_t gno_v88_state_hash(const uint64_t* state) {
    uint64_t h = 14695981039346656037ULL;
    const uint64_t prime = 1099511628211ULL;
    if (!state) return h;
    for (int i = 0; i < GNO_V88_NROWS * GNO_V88_LANES; ++i) {
        uint64_t v = state[i];
        h ^= (v & 0xFFULL); h *= prime;
        h ^= ((v >> 8) & 0xFFULL); h *= prime;
        h ^= ((v >> 16) & 0xFFULL); h *= prime;
        h ^= ((v >> 24) & 0xFFULL); h *= prime;
        h ^= ((v >> 32) & 0xFFULL); h *= prime;
        h ^= ((v >> 40) & 0xFFULL); h *= prime;
        h ^= ((v >> 48) & 0xFFULL); h *= prime;
        h ^= ((v >> 56) & 0xFFULL); h *= prime;
    }
    return h;
}

/* Exact matrix row-footprint extractor (closed under M^t for all t >= 1) */
void gno_v88_compute_row_masks(
    const uint64_t* mat_flat,
    uint32_t* out_read_mask,
    uint32_t* out_write_mask
) {
    uint32_t rmask = 0U;
    uint32_t wmask = 0U;
    if (!mat_flat) {
        if (out_read_mask) *out_read_mask = 0U;
        if (out_write_mask) *out_write_mask = 0U;
        return;
    }
    for (int r = 0; r < GNO_V88_NROWS; ++r) {
        int is_id = 1;
        uint32_t row_nz = 0U;
        const uint64_t* row = &mat_flat[(size_t)r * GNO_V88_NROWS];
        for (int c = 0; c < GNO_V88_NROWS; ++c) {
            uint64_t val = row[c];
            uint64_t expect = (r == c) ? 1ULL : 0ULL;
            if (val != expect) is_id = 0;
            if (val != 0ULL) row_nz |= (1U << c);
        }
        if (!is_id) {
            wmask |= (1U << r);
            rmask |= row_nz;
        }
    }
    if (out_read_mask) *out_read_mask = rmask;
    if (out_write_mask) *out_write_mask = wmask;
}

/* Dense 32x32 matrix multiplication over Z_{2^64} */
static void matmul32_mod64(
    const uint64_t A[GNO_V88_NROWS][GNO_V88_NROWS],
    const uint64_t B[GNO_V88_NROWS][GNO_V88_NROWS],
    uint64_t C[GNO_V88_NROWS][GNO_V88_NROWS]
) {
    for (int i = 0; i < GNO_V88_NROWS; ++i) {
        for (int j = 0; j < GNO_V88_NROWS; ++j) {
            C[i][j] = 0ULL;
        }
        for (int k = 0; k < GNO_V88_NROWS; ++k) {
            uint64_t aik = A[i][k];
            if (aik == 0ULL) continue;
            for (int j = 0; j < GNO_V88_NROWS; ++j) {
                C[i][j] += aik * B[k][j];
            }
        }
    }
}

/*
 * Sparse dirty-row-only squaring C = A * B over Z_{2^64} exploiting the proved
 * (R, W) power-closure invariant: for clean rows k not in W, B[k] == e_k^T,
 * and for dirty rows r in W, only columns j in R can be non-zero.
 */
static void matmul32_dirty_mod64(
    const uint64_t A[GNO_V88_NROWS][GNO_V88_NROWS],
    const uint64_t B[GNO_V88_NROWS][GNO_V88_NROWS],
    uint64_t C[GNO_V88_NROWS][GNO_V88_NROWS],
    const uint8_t* dirty_rows,
    uint8_t dirty_count,
    uint32_t read_row_mask,
    uint32_t write_row_mask
) {
    uint8_t read_cols[GNO_V88_NROWS];
    uint8_t read_count = 0;
    for (int c = 0; c < GNO_V88_NROWS; ++c) {
        if (read_row_mask & (1U << c)) {
            read_cols[read_count++] = (uint8_t)c;
        }
    }

    for (uint8_t di = 0; di < dirty_count; ++di) {
        uint8_t i = dirty_rows[di];
        memset(C[i], 0, sizeof(uint64_t) * GNO_V88_NROWS);
        for (uint8_t ri = 0; ri < read_count; ++ri) {
            uint8_t k = read_cols[ri];
            uint64_t aik = A[i][k];
            if (aik == 0ULL) continue;
            if (write_row_mask & (1U << k)) {
                for (uint8_t rj = 0; rj < read_count; ++rj) {
                    uint8_t j = read_cols[rj];
                    uint64_t bkj = B[k][j];
                    if (bkj != 0ULL) {
                        C[i][j] += aik * bkj;
                    }
                }
            } else {
                /* Clean row k is identity e_k^T: contributes aik at column k */
                C[i][k] += aik;
            }
        }
    }
}

/* Detect dirty rows and compute read/write row masks in a single pass */
static uint8_t extract_dirty_and_masks(
    const uint64_t mat[GNO_V88_NROWS][GNO_V88_NROWS],
    uint8_t out_dirty[GNO_V88_NROWS],
    uint32_t* out_read_mask,
    uint32_t* out_write_mask
) {
    uint8_t cnt = 0;
    uint32_t rmask = 0U;
    uint32_t wmask = 0U;
    for (int r = 0; r < GNO_V88_NROWS; ++r) {
        int is_id = 1;
        uint32_t row_nz = 0U;
        for (int c = 0; c < GNO_V88_NROWS; ++c) {
            uint64_t val = mat[r][c];
            uint64_t expect = (r == c) ? 1ULL : 0ULL;
            if (val != expect) is_id = 0;
            if (val != 0ULL) row_nz |= (1U << c);
        }
        if (!is_id) {
            out_dirty[cnt++] = (uint8_t)r;
            wmask |= (1U << r);
            rmask |= row_nz;
        }
    }
    *out_read_mask = rmask;
    *out_write_mask = wmask;
    return cnt;
}

/* Compress L1Plan into L2CompactPlan if nnz <= cap for every power */
static int compress_l1_to_l2(const L1PlanV88* src, L2CompactPlanV88* dst) {
    dst->dirty_count = src->dirty_count;
    memcpy(dst->dirty_rows, src->dirty_rows, src->dirty_count);
    for (int p = 0; p < GNO_V88_MAX_POWS; ++p) {
        uint16_t nnz = 0;
        for (uint8_t di = 0; di < src->dirty_count; ++di) {
            uint8_t r = src->dirty_rows[di];
            for (uint8_t c = 0; c < GNO_V88_NROWS; ++c) {
                uint64_t val = src->pow_mat[p][r][c];
                if (val != 0ULL) {
                    if (nnz >= GNO_V88_L2_MAX_NNZ_PER_POW) {
                        return 0; /* Dense overflow: bypass L2 */
                    }
                    dst->entry_dirty_idx[p][nnz] = di;
                    dst->entry_col[p][nnz] = c;
                    dst->entry_val[p][nnz] = val;
                    nnz++;
                }
            }
        }
        dst->nnz_per_pow[p] = nnz;
    }
    dst->valid = 1;
    dst->prog_id = src->prog_id;
    dst->prog_version = src->prog_version;
    dst->read_row_mask = src->read_row_mask;
    dst->write_row_mask = src->write_row_mask;
    dst->hit_count = 0;
    return 1;
}

/* Decompress L2CompactPlan into L1Plan (zero runtime matmul) */
static void decompress_l2_to_l1(
    const L2CompactPlanV88* src,
    L1PlanV88* dst,
    uint64_t clock_tick
) {
    dst->valid = 1;
    dst->dirty_count = src->dirty_count;
    dst->prog_id = src->prog_id;
    dst->prog_version = src->prog_version;
    dst->read_row_mask = src->read_row_mask;
    dst->write_row_mask = src->write_row_mask;
    dst->last_used = clock_tick;
    memcpy(dst->dirty_rows, src->dirty_rows, src->dirty_count);

    for (int p = 0; p < GNO_V88_MAX_POWS; ++p) {
        memset(dst->pow_mat[p], 0, sizeof(dst->pow_mat[p]));
        for (int r = 0; r < GNO_V88_NROWS; ++r) {
            if (!(src->write_row_mask & (1U << r))) {
                dst->pow_mat[p][r][r] = 1ULL;
            }
        }
        uint16_t nnz = src->nnz_per_pow[p];
        for (uint16_t k = 0; k < nnz; ++k) {
            uint8_t di = src->entry_dirty_idx[p][k];
            uint8_t r  = src->dirty_rows[di];
            uint8_t c  = src->entry_col[p][k];
            dst->pow_mat[p][r][c] = src->entry_val[p][k];
        }
    }
}

/* Full-warp (32-row) save/restore for M0 and M1_V86_WARP_GREEDY */
static void save_warps_full_to_buf(
    const uint64_t* state,
    uint64_t buf[GNO_V88_NROWS][GNO_V88_LANES],
    uint8_t warp_mask
) {
    for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
        if (!(warp_mask & (1U << w))) continue;
        int base = w * GNO_V88_WARP_LANES;
        for (int r = 0; r < GNO_V88_NROWS; ++r) {
            memcpy(&buf[r][base], &state[r * GNO_V88_LANES + base],
                   sizeof(uint64_t) * GNO_V88_WARP_LANES);
        }
    }
}

static void restore_warps_full_from_buf(
    uint64_t* state,
    const uint64_t buf[GNO_V88_NROWS][GNO_V88_LANES],
    uint8_t warp_mask
) {
    for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
        if (!(warp_mask & (1U << w))) continue;
        int base = w * GNO_V88_WARP_LANES;
        for (int r = 0; r < GNO_V88_NROWS; ++r) {
            memcpy(&state[r * GNO_V88_LANES + base], &buf[r][base],
                   sizeof(uint64_t) * GNO_V88_WARP_LANES);
        }
    }
}

/* Sparse dirty-row-only save/restore for M2..M5 */
static void save_warps_sparse_to_buf(
    const uint64_t* state,
    uint64_t buf[GNO_V88_NROWS][GNO_V88_LANES],
    const uint8_t* dirty_rows,
    uint8_t dirty_count,
    uint8_t warp_mask
) {
    for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
        if (!(warp_mask & (1U << w))) continue;
        int base = w * GNO_V88_WARP_LANES;
        for (uint8_t di = 0; di < dirty_count; ++di) {
            uint8_t r = dirty_rows[di];
            memcpy(&buf[r][base], &state[r * GNO_V88_LANES + base],
                   sizeof(uint64_t) * GNO_V88_WARP_LANES);
        }
    }
}

static void restore_warps_sparse_from_buf(
    uint64_t* state,
    const uint64_t buf[GNO_V88_NROWS][GNO_V88_LANES],
    const uint8_t* dirty_rows,
    uint8_t dirty_count,
    uint8_t warp_mask
) {
    for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
        if (!(warp_mask & (1U << w))) continue;
        int base = w * GNO_V88_WARP_LANES;
        for (uint8_t di = 0; di < dirty_count; ++di) {
            uint8_t r = dirty_rows[di];
            memcpy(&state[r * GNO_V88_LANES + base], &buf[r][base],
                   sizeof(uint64_t) * GNO_V88_WARP_LANES);
        }
    }
}

/* Vectorized multiply-add helper over 1 warp (32 lanes = 4 x AVX-512 vectors) */
static inline void vec_fmadd_warp(uint64_t* dst, const uint64_t* src, uint64_t coeff) {
#if GNO_V88_USE_AVX512
    __m512i vc = _mm512_set1_epi64((long long)coeff);
    for (int l = 0; l < GNO_V88_WARP_LANES; l += 8) {
        __m512i vd = _mm512_loadu_si512((const void*)(dst + l));
        __m512i vs = _mm512_loadu_si512((const void*)(src + l));
        __m512i vp = _mm512_mullo_epi64(vc, vs);
        _mm512_storeu_si512((void*)(dst + l), _mm512_add_epi64(vd, vp));
    }
#else
    for (int l = 0; l < GNO_V88_WARP_LANES; ++l) {
        dst[l] += coeff * src[l];
    }
#endif
}

static inline void vec_zero_warp(uint64_t* dst) {
#if GNO_V88_USE_AVX512
    __m512i vz = _mm512_setzero_si512();
    for (int l = 0; l < GNO_V88_WARP_LANES; l += 8) {
        _mm512_storeu_si512((void*)(dst + l), vz);
    }
#else
    memset(dst, 0, sizeof(uint64_t) * GNO_V88_WARP_LANES);
#endif
}

/* Apply a single dense matrix step on active warps (M0 reference) */
static void exec_dense_ref_warps(
    GnoV88Engine* eng,
    uint64_t* state,
    const uint64_t* mat_flat,
    uint32_t steps,
    uint8_t warp_mask,
    uint8_t fault_flag
) {
    uint8_t wm = warp_mask & 0x0FU;
    if (wm == 0) return;

    if (fault_flag) {
        save_warps_full_to_buf(state, eng->rollback_buf, wm);
    }
    for (uint32_t s = 0; s < steps; ++s) {
        for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
            if (!(wm & (1U << w))) continue;
            int base = w * GNO_V88_WARP_LANES;
            for (int r = 0; r < GNO_V88_NROWS; ++r) {
                for (int l = 0; l < GNO_V88_WARP_LANES; ++l) {
                    eng->dirty_tmp[r][base + l] = 0ULL;
                }
                for (int c = 0; c < GNO_V88_NROWS; ++c) {
                    uint64_t a = mat_flat[r * GNO_V88_NROWS + c];
                    if (a == 0ULL) continue;
                    const uint64_t* src_row = &state[c * GNO_V88_LANES + base];
                    uint64_t* dst_row = &eng->dirty_tmp[r][base];
                    for (int l = 0; l < GNO_V88_WARP_LANES; ++l) {
                        dst_row[l] += a * src_row[l];
                    }
                }
            }
            for (int r = 0; r < GNO_V88_NROWS; ++r) {
                memcpy(&state[r * GNO_V88_LANES + base],
                       &eng->dirty_tmp[r][base],
                       sizeof(uint64_t) * GNO_V88_WARP_LANES);
            }
        }
    }
    if (fault_flag) {
        restore_warps_full_from_buf(state, eng->rollback_buf, wm);
        eng->stats.fault_rollbacks++;
        eng->stats.rollback_rows_copied += (uint64_t)popcount4(wm) * GNO_V88_NROWS;
    }
}

/*
 * Direct AVX-512 sparse-skip step executor for dense all-row matrices with
 * short step counts (bypasses O(32^3) dyadic squaring on L1 miss).
 */
static void exec_direct_avx512_warps(
    GnoV88Engine* eng,
    uint64_t* state,
    const uint64_t* mat_flat,
    uint32_t steps,
    uint8_t warp_mask,
    uint8_t fault_flag
) {
    uint8_t wm = warp_mask & 0x0FU;
    if (wm == 0 || steps == 0) return;

    uint64_t t0 = now_ns();
    if (fault_flag) {
        save_warps_full_to_buf(state, eng->rollback_buf, wm);
    }

    int active_w[GNO_V88_NUM_WARPS];
    int n_aw = 0;
    for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
        if (wm & (1U << w)) active_w[n_aw++] = w * GNO_V88_WARP_LANES;
    }

    /* Extract compact CSR non-zeros once for all steps */
    uint16_t row_off[GNO_V88_NROWS + 1];
    uint8_t  col_idx[GNO_V88_NROWS * GNO_V88_NROWS];
    uint64_t nz_v[GNO_V88_NROWS * GNO_V88_NROWS];
    uint16_t nnz = 0;
    for (int r = 0; r < GNO_V88_NROWS; ++r) {
        row_off[r] = nnz;
        const uint64_t* row = &mat_flat[(size_t)r * GNO_V88_NROWS];
        for (int c = 0; c < GNO_V88_NROWS; ++c) {
            uint64_t val = row[c];
            if (val != 0ULL) {
                col_idx[nnz] = (uint8_t)c;
                nz_v[nnz] = val;
                nnz++;
            }
        }
    }
    row_off[GNO_V88_NROWS] = nnz;

    for (uint32_t s = 0; s < steps; ++s) {
        for (int aw = 0; aw < n_aw; ++aw) {
            int base = active_w[aw];
            for (int r = 0; r < GNO_V88_NROWS; ++r) {
                uint16_t k0 = row_off[r];
                uint16_t k1 = row_off[r + 1];
                uint64_t* dst = &eng->dirty_tmp[r][base];
#if GNO_V88_USE_AVX512
                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512();
                __m512i a3 = _mm512_setzero_si512();
                for (uint16_t k = k0; k < k1; ++k) {
                    const uint64_t* src = &state[(size_t)col_idx[k] * GNO_V88_LANES + base];
                    __m512i vc = _mm512_set1_epi64((long long)nz_v[k]);
                    a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 0))));
                    a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 8))));
                    a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 16))));
                    a3 = _mm512_add_epi64(a3, _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 24))));
                }
                _mm512_storeu_si512((void*)(dst + 0), a0);
                _mm512_storeu_si512((void*)(dst + 8), a1);
                _mm512_storeu_si512((void*)(dst + 16), a2);
                _mm512_storeu_si512((void*)(dst + 24), a3);
#else
                memset(dst, 0, sizeof(uint64_t) * GNO_V88_WARP_LANES);
                for (uint16_t k = k0; k < k1; ++k) {
                    const uint64_t* src = &state[(size_t)col_idx[k] * GNO_V88_LANES + base];
                    uint64_t val = nz_v[k];
                    for (int l = 0; l < GNO_V88_WARP_LANES; ++l) {
                        dst[l] += val * src[l];
                    }
                }
#endif
            }
            for (int r = 0; r < GNO_V88_NROWS; ++r) {
                memcpy(&state[r * GNO_V88_LANES + base],
                       &eng->dirty_tmp[r][base],
                       sizeof(uint64_t) * GNO_V88_WARP_LANES);
            }
        }
    }

    if (fault_flag) {
        restore_warps_full_from_buf(state, eng->rollback_buf, wm);
        eng->stats.fault_rollbacks++;
        eng->stats.rollback_rows_copied += (uint64_t)popcount4(wm) * GNO_V88_NROWS;
    }
    eng->stats.l2_dense_bypasses++;
    eng->stats.exec_ns += (now_ns() - t0);
}

/* Execute L1 dyadic plan on warp_mask (coefficient-outer multi-warp sweep) */
static void exec_l1_plan_warps(
    GnoV88Engine* eng,
    uint64_t* state,
    const L1PlanV88* plan,
    uint32_t steps,
    uint8_t warp_mask
) {
    uint8_t dcnt = plan->dirty_count;
    uint8_t wm = warp_mask & 0x0FU;
    if (dcnt == 0 || steps == 0 || wm == 0) return;

    int active_w[GNO_V88_NUM_WARPS];
    int n_aw = 0;
    for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
        if (wm & (1U << w)) active_w[n_aw++] = w * GNO_V88_WARP_LANES;
    }

    for (int p = 0; p < GNO_V88_MAX_POWS; ++p) {
        if (!(steps & (1U << p))) continue;
        for (int aw = 0; aw < n_aw; ++aw) {
            int base = active_w[aw];
            for (uint8_t di = 0; di < dcnt; ++di) {
                vec_zero_warp(&eng->dirty_tmp[di][base]);
            }
        }
        /* Coefficient-outer, warp-inner: reuse matrix entry across fused warps */
        for (uint8_t di = 0; di < dcnt; ++di) {
            uint8_t r = plan->dirty_rows[di];
            uint64_t* dst_row_base = eng->dirty_tmp[di];
            for (int c = 0; c < GNO_V88_NROWS; ++c) {
                uint64_t coeff = plan->pow_mat[p][r][c];
                if (coeff == 0ULL) continue;
                const uint64_t* src_row_base = &state[c * GNO_V88_LANES];
                for (int aw = 0; aw < n_aw; ++aw) {
                    int base = active_w[aw];
                    vec_fmadd_warp(dst_row_base + base, src_row_base + base, coeff);
                }
            }
        }
        for (int aw = 0; aw < n_aw; ++aw) {
            int base = active_w[aw];
            for (uint8_t di = 0; di < dcnt; ++di) {
                uint8_t r = plan->dirty_rows[di];
                memcpy(&state[r * GNO_V88_LANES + base],
                       &eng->dirty_tmp[di][base],
                       sizeof(uint64_t) * GNO_V88_WARP_LANES);
            }
        }
    }
}

/* Execute L2 compact sparse plan directly on warp_mask (coefficient-outer sweep) */
static void exec_l2_plan_warps(
    GnoV88Engine* eng,
    uint64_t* state,
    const L2CompactPlanV88* plan,
    uint32_t steps,
    uint8_t warp_mask
) {
    uint8_t dcnt = plan->dirty_count;
    uint8_t wm = warp_mask & 0x0FU;
    if (dcnt == 0 || steps == 0 || wm == 0) return;

    int active_w[GNO_V88_NUM_WARPS];
    int n_aw = 0;
    for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
        if (wm & (1U << w)) active_w[n_aw++] = w * GNO_V88_WARP_LANES;
    }

    for (int p = 0; p < GNO_V88_MAX_POWS; ++p) {
        if (!(steps & (1U << p))) continue;
        uint16_t nnz = plan->nnz_per_pow[p];
        for (int aw = 0; aw < n_aw; ++aw) {
            int base = active_w[aw];
            for (uint8_t di = 0; di < dcnt; ++di) {
                vec_zero_warp(&eng->dirty_tmp[di][base]);
            }
        }
        /* Coefficient-outer, warp-inner: reuse sparse entry across fused warps */
        for (uint16_t k = 0; k < nnz; ++k) {
            uint8_t di = plan->entry_dirty_idx[p][k];
            uint8_t c  = plan->entry_col[p][k];
            uint64_t val = plan->entry_val[p][k];
            const uint64_t* src_row_base = &state[c * GNO_V88_LANES];
            uint64_t* dst_row_base = eng->dirty_tmp[di];
            for (int aw = 0; aw < n_aw; ++aw) {
                int base = active_w[aw];
                vec_fmadd_warp(dst_row_base + base, src_row_base + base, val);
            }
        }
        for (int aw = 0; aw < n_aw; ++aw) {
            int base = active_w[aw];
            for (uint8_t di = 0; di < dcnt; ++di) {
                uint8_t r = plan->dirty_rows[di];
                memcpy(&state[r * GNO_V88_LANES + base],
                       &eng->dirty_tmp[di][base],
                       sizeof(uint64_t) * GNO_V88_WARP_LANES);
            }
        }
    }
}

/* Select an L1 victim slot (free first, else adaptive LRU/MRU) and demote to L2 */
static int select_l1_victim_and_demote(
    GnoV88Engine* eng,
    uint32_t scan_miss_thresh
) {
    for (int i = 0; i < GNO_V88_L1_CAP; ++i) {
        if (!eng->l1[i].valid) {
            return i;
        }
    }
    int use_mru = (scan_miss_thresh > 0 &&
                   eng->consecutive_misses >= scan_miss_thresh);
    int victim = 0;
    for (int i = 1; i < GNO_V88_L1_CAP; ++i) {
        if (use_mru) {
            if (eng->l1[i].last_used > eng->l1[victim].last_used) victim = i;
        } else {
            if (eng->l1[i].last_used < eng->l1[victim].last_used) victim = i;
        }
    }

    int l2_slot = -1;
    for (int j = 0; j < GNO_V88_L2_CAP; ++j) {
        if (!eng->l2[j].valid) { l2_slot = j; break; }
    }
    if (l2_slot < 0) {
        l2_slot = 0;
        for (int j = 1; j < GNO_V88_L2_CAP; ++j) {
            if (eng->l2[j].last_used < eng->l2[l2_slot].last_used) l2_slot = j;
        }
    }
    if (compress_l1_to_l2(&eng->l1[victim], &eng->l2[l2_slot])) {
        eng->l2[l2_slot].last_used = eng->l1[victim].last_used;
    } else {
        eng->stats.l2_dense_bypasses++;
    }
    eng->l1[victim].valid = 0;
    return victim;
}

/* Read-only cache peek for row masks during scheduling */
static int peek_cached_row_masks(
    const GnoV88Engine* eng,
    uint32_t prog_id,
    uint32_t prog_version,
    uint32_t* out_read_mask,
    uint32_t* out_write_mask
) {
    for (int i = 0; i < GNO_V88_L1_CAP; ++i) {
        if (eng->l1[i].valid &&
            eng->l1[i].prog_id == prog_id &&
            eng->l1[i].prog_version == prog_version) {
            *out_read_mask = eng->l1[i].read_row_mask;
            *out_write_mask = eng->l1[i].write_row_mask;
            return 1;
        }
    }
    for (int i = 0; i < GNO_V88_L2_CAP; ++i) {
        if (eng->l2[i].valid &&
            eng->l2[i].prog_id == prog_id &&
            eng->l2[i].prog_version == prog_version) {
            *out_read_mask = eng->l2[i].read_row_mask;
            *out_write_mask = eng->l2[i].write_row_mask;
            return 1;
        }
    }
    return 0;
}

/* Resolve plan from L1/L2 hierarchy; returns 1 for L1 (idx in *out_idx), 2 for L2 */
static int resolve_plan_l1l2(
    GnoV88Engine* eng,
    uint32_t prog_id,
    uint32_t prog_version,
    const uint64_t* mat_flat,
    uint32_t scan_miss_thresh,
    uint32_t l2_promote_thresh,
    int use_sparse_sq,
    int* out_idx
) {
    uint64_t t0 = now_ns();
    eng->clock_tick++;

    /* 1. Search L1 */
    for (int i = 0; i < GNO_V88_L1_CAP; ++i) {
        if (eng->l1[i].valid && eng->l1[i].prog_id == prog_id) {
            if (eng->l1[i].prog_version == prog_version) {
                eng->l1[i].last_used = eng->clock_tick;
                eng->consecutive_misses = 0;
                eng->stats.l1_hits++;
                *out_idx = i;
                eng->stats.plan_ns += (now_ns() - t0);
                return 1;
            } else {
                eng->l1[i].valid = 0;
                eng->stats.version_invalidations++;
            }
        }
    }

    /* 2. Search L2 */
    for (int i = 0; i < GNO_V88_L2_CAP; ++i) {
        if (eng->l2[i].valid && eng->l2[i].prog_id == prog_id) {
            if (eng->l2[i].prog_version == prog_version) {
                eng->l2[i].last_used = eng->clock_tick;
                eng->l2[i].hit_count++;
                eng->consecutive_misses = 0;
                eng->stats.l2_hits++;

                if (l2_promote_thresh > 0 && eng->l2[i].hit_count >= l2_promote_thresh) {
                    L2CompactPlanV88 promoted = eng->l2[i];
                    eng->l2[i].valid = 0;
                    int victim = select_l1_victim_and_demote(eng, scan_miss_thresh);
                    decompress_l2_to_l1(&promoted, &eng->l1[victim], eng->clock_tick);
                    eng->stats.l2_promotions++;
                    *out_idx = victim;
                    eng->stats.plan_ns += (now_ns() - t0);
                    return 1;
                }

                *out_idx = i;
                eng->stats.plan_ns += (now_ns() - t0);
                return 2;
            } else {
                eng->l2[i].valid = 0;
                eng->stats.version_invalidations++;
            }
        }
    }

    /* 3. Full miss: select L1 victim (adaptive LRU/MRU) and build dyadic powers */
    eng->stats.full_misses++;
    eng->consecutive_misses++;

    int victim = select_l1_victim_and_demote(eng, scan_miss_thresh);

    L1PlanV88* dst = &eng->l1[victim];
    dst->valid = 1;
    dst->prog_id = prog_id;
    dst->prog_version = prog_version;
    dst->last_used = eng->clock_tick;
    for (int r = 0; r < GNO_V88_NROWS; ++r) {
        for (int c = 0; c < GNO_V88_NROWS; ++c) {
            dst->pow_mat[0][r][c] = mat_flat[r * GNO_V88_NROWS + c];
        }
    }
    dst->dirty_count = extract_dirty_and_masks(
        dst->pow_mat[0], dst->dirty_rows, &dst->read_row_mask, &dst->write_row_mask
    );
    for (int p = 1; p < GNO_V88_MAX_POWS; ++p) {
        if (use_sparse_sq && dst->dirty_count <= 24U) {
            matmul32_dirty_mod64(
                dst->pow_mat[p - 1], dst->pow_mat[p - 1], dst->pow_mat[p],
                dst->dirty_rows, dst->dirty_count, dst->read_row_mask, dst->write_row_mask
            );
        } else {
            matmul32_mod64(dst->pow_mat[p - 1], dst->pow_mat[p - 1], dst->pow_mat[p]);
        }
    }

    *out_idx = victim;
    eng->stats.plan_ns += (now_ns() - t0);
    return 1;
}

/* Execute resolved L1/L2 plan with sparse or full-warp rollback */
static void execute_resolved_plan(
    GnoV88Engine* eng,
    uint64_t* state,
    int level,
    int idx,
    uint32_t steps,
    uint8_t warp_mask,
    uint8_t fault_flag,
    uint32_t enable_sparse_rollback,
    uint32_t mutant_id
) {
    uint8_t wm = warp_mask & 0x0FU;
    if (wm == 0) return;

    uint64_t t0 = now_ns();
    const uint8_t* dirty_rows = (level == 1) ? eng->l1[idx].dirty_rows : eng->l2[idx].dirty_rows;
    uint8_t dirty_count       = (level == 1) ? eng->l1[idx].dirty_count : eng->l2[idx].dirty_count;
    uint32_t write_row_mask   = (level == 1) ? eng->l1[idx].write_row_mask : eng->l2[idx].write_row_mask;

    if (fault_flag) {
        if (enable_sparse_rollback) {
            save_warps_sparse_to_buf(state, eng->rollback_buf, dirty_rows, dirty_count, wm);
        } else {
            save_warps_full_to_buf(state, eng->rollback_buf, wm);
        }
    }

    if (level == 1) {
        exec_l1_plan_warps(eng, state, &eng->l1[idx], steps, wm);
    } else {
        exec_l2_plan_warps(eng, state, &eng->l2[idx], steps, wm);
    }

    if (fault_flag) {
        if (enable_sparse_rollback) {
            restore_warps_sparse_from_buf(state, eng->rollback_buf, dirty_rows, dirty_count, wm);
            eng->stats.rollback_rows_copied += (uint64_t)popcount4(wm) * (uint64_t)dirty_count;
        } else {
            restore_warps_full_from_buf(state, eng->rollback_buf, wm);
            eng->stats.rollback_rows_copied += (uint64_t)popcount4(wm) * (uint64_t)GNO_V88_NROWS;
        }
        eng->stats.fault_rollbacks++;

        if (mutant_id == GNO_V88_MUTANT_LEAK_ROW_FAULT) {
            uint32_t clean_mask = ~write_row_mask;
            int clean_row = -1;
            for (int r = 0; r < GNO_V88_NROWS; ++r) {
                if (clean_mask & (1U << r)) {
                    clean_row = r;
                    break;
                }
            }
            if (clean_row < 0) clean_row = 0;
            for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
                if (wm & (1U << w)) {
                    state[clean_row * GNO_V88_LANES + w * GNO_V88_WARP_LANES] ^= 0xCAFEBABEULL;
                }
            }
        }
    }
    eng->stats.exec_ns += (now_ns() - t0);
}

/* 2D (warp x row) RAW / WAR / WAW conflict check */
static inline int check_conflict(
    const uint32_t ref_r[GNO_V88_NUM_WARPS],
    const uint32_t ref_w[GNO_V88_NUM_WARPS],
    uint8_t wm,
    uint32_t r_mask,
    uint32_t w_mask,
    uint32_t mutant_id
) {
    int check_raw = (mutant_id != GNO_V88_MUTANT_IGNORE_RAW_HAZARD);
    int check_war = (mutant_id != GNO_V88_MUTANT_IGNORE_WAR_HAZARD);
    int check_waw = (mutant_id != GNO_V88_MUTANT_IGNORE_WAW_HAZARD);

    for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
        if (!(wm & (1U << w))) continue;
        if (check_raw && (ref_w[w] & r_mask)) return 1;
        if (check_war && (ref_r[w] & w_mask)) return 1;
        if (check_waw && (ref_w[w] & w_mask)) return 1;
    }
    return 0;
}

int gno_v88_dispatch_batch(
    void* engine,
    uint64_t* state,
    const uint64_t* prog_mats,
    uint32_t num_progs,
    const GnoV88Task* tasks,
    uint32_t num_tasks,
    uint32_t mode,
    const GnoV88Policy* policy,
    uint32_t mutant_id
) {
    if (!engine || !state || !prog_mats || (!tasks && num_tasks > 0)) return -1;
    GnoV88Engine* eng = (GnoV88Engine*)engine;

    /* M0: Dense reference oracle in strict program order */
    if (mode == GNO_V88_MODE_M0_REF_DENSE) {
        for (uint32_t i = 0; i < num_tasks; ++i) {
            const GnoV88Task* tk = &tasks[i];
            if (tk->prog_index >= num_progs) return -2;
            const uint64_t* mat_flat = &prog_mats[(size_t)tk->prog_index * GNO_V88_NROWS * GNO_V88_NROWS];
            uint64_t t0 = now_ns();
            exec_dense_ref_warps(eng, state, mat_flat, tk->steps, tk->warp_mask, tk->fault_flag);
            eng->stats.exec_ns += (now_ns() - t0);
            eng->stats.tasks_executed++;
            eng->stats.waves_executed++;
        }
        return 0;
    }

    /* Resolve mode + policy parameters */
    uint32_t max_wave = policy ? clamp_u32(policy->max_wave_size, 1U, GNO_V88_MAX_WAVE) : 4U;
    uint32_t base_L = policy ? clamp_u32(policy->lookahead_window, 1U, GNO_V88_MAX_WINDOW) : 8U;
    uint32_t enable_row_coalesce = policy ? (policy->enable_row_coalesce ? 1U : 0U) : 1U;
    uint32_t enable_homog_fusion = policy ? (policy->enable_homog_fusion ? 1U : 0U) : 1U;
    uint32_t enable_sparse_rollback = policy ? (policy->enable_sparse_rollback ? 1U : 0U) : 1U;
    uint32_t scan_miss_thresh = policy ? policy->scan_miss_thresh : 4U;
    uint32_t l2_promote_thresh = policy ? policy->l2_promote_thresh : 2U;

    switch (mode) {
        case GNO_V88_MODE_M1_V86_WARP_GREEDY:
            base_L = 1U;
            enable_row_coalesce = 0U;
            enable_homog_fusion = 0U;
            enable_sparse_rollback = 0U;
            break;
        case GNO_V88_MODE_M2_ROW_INORDER:
            base_L = 1U;
            enable_homog_fusion = 0U;
            break;
        case GNO_V88_MODE_M3_DAG_LOOKAHEAD:
            enable_homog_fusion = 0U;
            break;
        case GNO_V88_MODE_M4_DAG_FUSED:
            break;
        case GNO_V88_MODE_M5_ADAPTIVE_CVAR:
            if (scan_miss_thresh == 0U) scan_miss_thresh = 4U;
            if (l2_promote_thresh == 0U) l2_promote_thresh = 2U;
            break;
        default:
            return -3;
    }

    /* Zero-allocation 16-slot ring buffer tracking issued tasks in [head .. head+15] */
    uint8_t issued_ring[GNO_V88_MAX_WINDOW];
    memset(issued_ring, 0, sizeof(issued_ring));
    uint32_t head = 0U;

    while (head < num_tasks) {
        uint64_t ts0 = now_ns();

        /* Adaptive CVaR lookahead throttling on sustained serial conflict chains (M5) */
        uint32_t L = base_L;
        if (mode == GNO_V88_MODE_M5_ADAPTIVE_CVAR && base_L > 4U && eng->serial_wave_streak >= 4U) {
            uint32_t throttled = base_L >> 1;
            L = (throttled < 4U) ? 4U : throttled;
        }

        uint32_t rem = num_tasks - head;
        uint32_t scan_cap = (L > max_wave) ? L : max_wave;
        if (scan_cap > GNO_V88_MAX_WINDOW) scan_cap = GNO_V88_MAX_WINDOW;
        if (scan_cap > rem) scan_cap = rem;

        uint32_t wave_r[GNO_V88_NUM_WARPS] = {0, 0, 0, 0};
        uint32_t wave_w[GNO_V88_NUM_WARPS] = {0, 0, 0, 0};
        uint8_t  wave_warps = 0U;

        uint32_t unissued_r[GNO_V88_NUM_WARPS] = {0, 0, 0, 0};
        uint32_t unissued_w[GNO_V88_NUM_WARPS] = {0, 0, 0, 0};
        int has_unissued = 0;

        uint32_t wave_idx[GNO_V88_MAX_WAVE];
        uint32_t wave_len = 0U;

        for (uint32_t k = 0; k < scan_cap; ++k) {
            if (has_unissued && k >= L) {
                break;
            }
            uint32_t tidx = head + k;
            uint32_t slot = tidx & (GNO_V88_MAX_WINDOW - 1U);
            if (issued_ring[slot]) {
                continue;
            }

            const GnoV88Task* tk = &tasks[tidx];
            if (tk->prog_index >= num_progs) {
                return -2;
            }

            uint8_t wm = tk->warp_mask & 0x0FU;
            uint32_t r_mask = 0xFFFFFFFFU;
            uint32_t w_mask = 0xFFFFFFFFU;

            if (enable_row_coalesce) {
                if (tk->read_row_mask != 0U || tk->write_row_mask != 0U) {
                    r_mask = tk->read_row_mask;
                    w_mask = tk->write_row_mask;
                } else if (!peek_cached_row_masks(eng, tk->prog_id, tk->prog_version, &r_mask, &w_mask)) {
                    const uint64_t* mat_flat = &prog_mats[(size_t)tk->prog_index * GNO_V88_NROWS * GNO_V88_NROWS];
                    gno_v88_compute_row_masks(mat_flat, &r_mask, &w_mask);
                }
            }

            int conflict = check_conflict(wave_r, wave_w, wm, r_mask, w_mask, mutant_id);
            if (!conflict && has_unissued && mutant_id != GNO_V88_MUTANT_SKIP_TRANSITIVE_DEP) {
                conflict = check_conflict(unissued_r, unissued_w, wm, r_mask, w_mask, mutant_id);
            }

            if (!conflict) {
                wave_idx[wave_len++] = tidx;
                issued_ring[slot] = 1U;
                if (has_unissued) {
                    eng->stats.ooo_hoisted_tasks++;
                }
                if ((wave_warps & wm) != 0U) {
                    eng->stats.same_warp_row_coalesces++;
                }
                for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
                    if (wm & (1U << w)) {
                        wave_r[w] |= r_mask;
                        wave_w[w] |= w_mask;
                    }
                }
                wave_warps |= wm;
                if (wave_len >= max_wave) {
                    break;
                }
            } else {
                for (int w = 0; w < GNO_V88_NUM_WARPS; ++w) {
                    if (wm & (1U << w)) {
                        unissued_r[w] |= r_mask;
                        unissued_w[w] |= w_mask;
                    }
                }
                has_unissued = 1;
                if (L == 1U) {
                    break;
                }
            }
        }

        /* Guarantee forward progress even in degenerate cases */
        if (wave_len == 0U) {
            uint32_t slot = head & (GNO_V88_MAX_WINDOW - 1U);
            wave_idx[wave_len++] = head;
            issued_ring[slot] = 1U;
        }

        if (wave_len <= 1U) {
            eng->serial_wave_streak++;
        } else {
            eng->serial_wave_streak = 0U;
        }

        eng->stats.waves_executed++;
        eng->stats.sched_ns += (now_ns() - ts0);

        /* Expose illegal hazard reordering for mutants 1, 2, 3 */
        if ((mutant_id == GNO_V88_MUTANT_IGNORE_RAW_HAZARD ||
             mutant_id == GNO_V88_MUTANT_IGNORE_WAR_HAZARD ||
             mutant_id == GNO_V88_MUTANT_IGNORE_WAW_HAZARD) &&
            wave_len >= 2U) {
            for (uint32_t a = 0U, b = wave_len - 1U; a < b; ++a, --b) {
                uint32_t tmp = wave_idx[a];
                wave_idx[a] = wave_idx[b];
                wave_idx[b] = tmp;
            }
        }

        /* Execute admitted wave (with optional homogeneous plan fusion) */
        uint8_t done[GNO_V88_MAX_WAVE];
        memset(done, 0, wave_len);

        for (uint32_t k = 0; k < wave_len; ++k) {
            if (done[k]) continue;
            const GnoV88Task* tk = &tasks[wave_idx[k]];
            done[k] = 1U;
            eng->stats.tasks_executed++;

            uint8_t kwm = tk->warp_mask & 0x0FU;
            uint8_t merged_healthy_mask = tk->fault_flag ? 0U : kwm;
            uint8_t merged_fault_mask   = tk->fault_flag ? kwm : 0U;
            uint8_t merged_all_mask     = kwm;

            if (enable_homog_fusion) {
                for (uint32_t j = k + 1U; j < wave_len; ++j) {
                    if (done[j]) continue;
                    const GnoV88Task* tj = &tasks[wave_idx[j]];
                    uint8_t jwm = tj->warp_mask & 0x0FU;
                    if (tj->prog_id == tk->prog_id &&
                        tj->prog_version == tk->prog_version &&
                        tj->steps == tk->steps &&
                        (jwm & merged_all_mask) == 0U) {
                        done[j] = 1U;
                        eng->stats.tasks_executed++;
                        eng->stats.homog_fusions++;
                        merged_all_mask |= jwm;
                        if (tj->fault_flag) {
                            merged_fault_mask |= jwm;
                        } else {
                            merged_healthy_mask |= jwm;
                        }
                    }
                }
            }

            const uint64_t* mat_flat = &prog_mats[(size_t)tk->prog_index * GNO_V88_NROWS * GNO_V88_NROWS];
            int use_v88_fast = (mode != GNO_V88_MODE_M1_V86_WARP_GREEDY);

            /* Dense-matrix direct AVX-512 bypass gate for M2..M5 when dirty_count >= 24 and steps <= 10 */
            int dense_bypass = 0;
            if (use_v88_fast && tk->steps <= 10U && popcount32(tk->write_row_mask) >= 24U) {
                dense_bypass = 1;
            }

            if (dense_bypass) {
                if (merged_healthy_mask) {
                    exec_direct_avx512_warps(eng, state, mat_flat, tk->steps, merged_healthy_mask, 0U);
                }
                if (merged_fault_mask) {
                    exec_direct_avx512_warps(eng, state, mat_flat, tk->steps, merged_fault_mask, 1U);
                }
            } else {
                int idx = 0;
                int level = resolve_plan_l1l2(
                    eng, tk->prog_id, tk->prog_version, mat_flat,
                    scan_miss_thresh, l2_promote_thresh, use_v88_fast, &idx
                );

                if (merged_healthy_mask) {
                    execute_resolved_plan(
                        eng, state, level, idx, tk->steps,
                        merged_healthy_mask, 0U, enable_sparse_rollback, mutant_id
                    );
                }
                if (merged_fault_mask) {
                    execute_resolved_plan(
                        eng, state, level, idx, tk->steps,
                        merged_fault_mask, 1U, enable_sparse_rollback, mutant_id
                    );
                }
            }
        }

        /* Advance sliding window head past contiguous issued tasks */
        while (head < num_tasks && issued_ring[head & (GNO_V88_MAX_WINDOW - 1U)]) {
            issued_ring[head & (GNO_V88_MAX_WINDOW - 1U)] = 0U;
            head++;
        }
    }

    return 0;
}
