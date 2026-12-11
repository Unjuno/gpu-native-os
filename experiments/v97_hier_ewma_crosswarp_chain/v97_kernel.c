#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v97.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V97_USE_AVX512 1
#else
#define GNO_V97_USE_AVX512 0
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
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
        if (mask & (1U << w)) cnt++;
    }
    return cnt;
}

static inline uint32_t popcount32(uint32_t mask) {
    return (uint32_t)__builtin_popcount(mask);
}

/* L0 Single-Pass Step-Fused CSR Compiled Kernel: K = M^{steps} */
typedef struct {
    uint8_t  valid;
    uint8_t  dirty_count;
    uint16_t nnz;
    uint32_t prog_id;
    uint32_t prog_version;
    uint32_t steps;
    uint32_t read_row_mask;
    uint32_t write_row_mask;
    uint64_t last_used;
    uint8_t  dirty_rows[GNO_V97_NROWS];
    uint16_t row_off[GNO_V97_NROWS + 1];
    uint8_t  col_idx[GNO_V97_L0_MAX_NNZ];
    uint64_t val[GNO_V97_L0_MAX_NNZ];
} L0StepKernelV97;

typedef struct {
    uint8_t  valid;
    uint8_t  dirty_count;
    uint16_t _pad0;
    uint32_t prog_id;
    uint32_t prog_version;
    uint32_t read_row_mask;
    uint32_t write_row_mask;
    uint64_t last_used;
    uint8_t  dirty_rows[GNO_V97_NROWS];
    uint64_t pow_mat[GNO_V97_MAX_POWS][GNO_V97_NROWS][GNO_V97_NROWS];
} L1PlanV97;

typedef struct {
    uint8_t  valid;
    uint8_t  dirty_count;
    uint16_t hit_count;
    uint32_t prog_id;
    uint32_t prog_version;
    uint32_t read_row_mask;
    uint32_t write_row_mask;
    uint64_t last_used;
    uint8_t  dirty_rows[GNO_V97_NROWS];
    uint16_t nnz_per_pow[GNO_V97_MAX_POWS];
    uint8_t  entry_dirty_idx[GNO_V97_MAX_POWS][GNO_V97_L2_MAX_NNZ_PER_POW];
    uint8_t  entry_col[GNO_V97_MAX_POWS][GNO_V97_L2_MAX_NNZ_PER_POW];
    uint64_t entry_val[GNO_V97_MAX_POWS][GNO_V97_L2_MAX_NNZ_PER_POW];
} L2CompactPlanV97;

/* L0-Chain Composite Kernel Cache: pre-composed K_chain = K_{c-1}...K_0 */
typedef struct {
    uint8_t  valid;
    uint8_t  clen;
    uint8_t  u_cnt;
    uint8_t  _pad0;
    uint16_t nnz;
    uint16_t _pad1;
    uint64_t sig_hash;
    uint64_t last_used;
    uint32_t sig_prog_id[GNO_V97_MAX_CHAIN];
    uint32_t sig_prog_ver[GNO_V97_MAX_CHAIN];
    uint32_t sig_steps[GNO_V97_MAX_CHAIN];
    uint8_t  union_dirty[GNO_V97_NROWS];
    uint16_t row_off[GNO_V97_NROWS + 1];
    uint8_t  col_idx[GNO_V97_L0C_MAX_NNZ];
    uint64_t val[GNO_V97_L0C_MAX_NNZ];
} L0ChainKernelV97;

/* Persistent zero-malloc WaveArena with Hierarchical EWMA + 2-Hit Ghost L0-Chain */
typedef struct {
    L0StepKernelV97  l0[GNO_V97_L0_CAP];
    L0ChainKernelV97 l0c[GNO_V97_L0C_SETS][GNO_V97_L0C_WAYS];
    uint16_t         l0c_ghost[GNO_V97_GHOST_CAP];
    L1PlanV97        l1[GNO_V97_L1_CAP];
    L2CompactPlanV97 l2[GNO_V97_L2_CAP];
    uint64_t clock_tick;
    uint32_t consecutive_misses;
    uint32_t global_ewma_fault_q16;                  /* Global Q16 EWMA */
    uint32_t warp_ewma_fault_q16[GNO_V97_NUM_WARPS]; /* Per-warp isolated Q16 EWMA */
    GnoV97Stats stats;
    /* Scratchpads for WAR-safe execution, L0 composition, and sparse rollback */
    uint64_t dirty_tmp[GNO_V97_NROWS][GNO_V97_LANES];
    uint64_t rollback_buf[GNO_V97_NROWS][GNO_V97_LANES];
    uint64_t comp_a[GNO_V97_NROWS][GNO_V97_NROWS];
    uint64_t comp_b[GNO_V97_NROWS][GNO_V97_NROWS];
} GnoV97Engine;

void* gno_v97_engine_create(void) {
    return calloc(1, sizeof(GnoV97Engine));
}

void gno_v97_engine_destroy(void* engine) {
    free(engine);
}

void gno_v97_engine_reset(void* engine) {
    if (!engine) return;
    GnoV97Engine* eng = (GnoV97Engine*)engine;
    for (int i = 0; i < GNO_V97_L0_CAP; ++i) eng->l0[i].valid = 0;
    for (int s = 0; s < GNO_V97_L0C_SETS; ++s) {
        for (int w = 0; w < GNO_V97_L0C_WAYS; ++w) eng->l0c[s][w].valid = 0;
    }
    memset(eng->l0c_ghost, 0, sizeof(eng->l0c_ghost));
    for (int i = 0; i < GNO_V97_L1_CAP; ++i) eng->l1[i].valid = 0;
    for (int i = 0; i < GNO_V97_L2_CAP; ++i) eng->l2[i].valid = 0;
    eng->clock_tick = 0;
    eng->consecutive_misses = 0;
    eng->global_ewma_fault_q16 = 0;
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) eng->warp_ewma_fault_q16[w] = 0;
    memset(&eng->stats, 0, sizeof(eng->stats));
}

uint64_t gno_v97_engine_cache_bytes(void) {
    return (uint64_t)(sizeof(L0StepKernelV97) * GNO_V97_L0_CAP +
                      sizeof(L0ChainKernelV97) * GNO_V97_L0C_CAP +
                      sizeof(uint16_t) * GNO_V97_GHOST_CAP +
                      sizeof(L1PlanV97) * GNO_V97_L1_CAP +
                      sizeof(L2CompactPlanV97) * GNO_V97_L2_CAP);
}

uint32_t gno_v97_has_avx512(void) {
    return (uint32_t)GNO_V97_USE_AVX512;
}

void gno_v97_get_stats(const void* engine, GnoV97Stats* out_stats) {
    if (!engine || !out_stats) return;
    const GnoV97Engine* eng = (const GnoV97Engine*)engine;
    *out_stats = eng->stats;
}

uint64_t gno_v97_state_hash(const uint64_t* state) {
    uint64_t h = 14695981039346656037ULL;
    const uint64_t prime = 1099511628211ULL;
    if (!state) return h;
    for (int i = 0; i < GNO_V97_NROWS * GNO_V97_LANES; ++i) {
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

void gno_v97_compute_row_masks(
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
    for (int r = 0; r < GNO_V97_NROWS; ++r) {
        int is_id = 1;
        uint32_t row_nz = 0U;
        const uint64_t* row = &mat_flat[(size_t)r * GNO_V97_NROWS];
        for (int c = 0; c < GNO_V97_NROWS; ++c) {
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

static inline void update_ewma_fault_warps(
    GnoV97Engine* eng,
    uint8_t warp_mask,
    uint8_t fault_flag
) {
    /* alpha = 1/8 (fast reaction on phase shift): ewma = 7/8*ewma + 1/8*(fault?65536:0) */
    uint32_t add = fault_flag ? 8192U : 0U;
    uint32_t ge = eng->global_ewma_fault_q16;
    eng->global_ewma_fault_q16 = ge - (ge >> 3) + add;
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
        if (warp_mask & (1U << w)) {
            uint32_t we = eng->warp_ewma_fault_q16[w];
            eng->warp_ewma_fault_q16[w] = we - (we >> 3) + add;
        }
    }
}

static void matmul32_mod64(
    const uint64_t A[GNO_V97_NROWS][GNO_V97_NROWS],
    const uint64_t B[GNO_V97_NROWS][GNO_V97_NROWS],
    uint64_t C[GNO_V97_NROWS][GNO_V97_NROWS]
) {
    for (int i = 0; i < GNO_V97_NROWS; ++i) {
        memset(C[i], 0, sizeof(uint64_t) * GNO_V97_NROWS);
        for (int k = 0; k < GNO_V97_NROWS; ++k) {
            uint64_t aik = A[i][k];
            if (aik == 0ULL) continue;
            for (int j = 0; j < GNO_V97_NROWS; ++j) {
                C[i][j] += aik * B[k][j];
            }
        }
    }
}

/* Sparse dirty-row-only multiplication C = A * B over Z_{2^64} */
static void matmul32_dirty_mod64(
    const uint64_t A[GNO_V97_NROWS][GNO_V97_NROWS],
    const uint64_t B[GNO_V97_NROWS][GNO_V97_NROWS],
    uint64_t C[GNO_V97_NROWS][GNO_V97_NROWS],
    const uint8_t* dirty_rows,
    uint8_t dirty_count,
    uint32_t read_row_mask,
    uint32_t write_row_mask
) {
    uint8_t read_cols[GNO_V97_NROWS];
    uint8_t read_count = 0;
    for (int c = 0; c < GNO_V97_NROWS; ++c) {
        if (read_row_mask & (1U << c)) {
            read_cols[read_count++] = (uint8_t)c;
        }
    }
    for (uint8_t di = 0; di < dirty_count; ++di) {
        uint8_t i = dirty_rows[di];
        memset(C[i], 0, sizeof(uint64_t) * GNO_V97_NROWS);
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
                C[i][k] += aik;
            }
        }
    }
}

static uint8_t extract_dirty_and_masks(
    const uint64_t mat[GNO_V97_NROWS][GNO_V97_NROWS],
    uint8_t out_dirty[GNO_V97_NROWS],
    uint32_t* out_read_mask,
    uint32_t* out_write_mask
) {
    uint8_t cnt = 0;
    uint32_t rmask = 0U;
    uint32_t wmask = 0U;
    for (int r = 0; r < GNO_V97_NROWS; ++r) {
        int is_id = 1;
        uint32_t row_nz = 0U;
        for (int c = 0; c < GNO_V97_NROWS; ++c) {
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

static int compress_l1_to_l2(const L1PlanV97* src, L2CompactPlanV97* dst) {
    dst->dirty_count = src->dirty_count;
    memcpy(dst->dirty_rows, src->dirty_rows, src->dirty_count);
    for (int p = 0; p < GNO_V97_MAX_POWS; ++p) {
        uint16_t nnz = 0;
        for (uint8_t di = 0; di < src->dirty_count; ++di) {
            uint8_t r = src->dirty_rows[di];
            for (uint8_t c = 0; c < GNO_V97_NROWS; ++c) {
                uint64_t val = src->pow_mat[p][r][c];
                if (val != 0ULL) {
                    if (nnz >= GNO_V97_L2_MAX_NNZ_PER_POW) return 0;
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

static void decompress_l2_to_l1(const L2CompactPlanV97* src, L1PlanV97* dst, uint64_t clock_tick) {
    dst->valid = 1;
    dst->dirty_count = src->dirty_count;
    dst->prog_id = src->prog_id;
    dst->prog_version = src->prog_version;
    dst->read_row_mask = src->read_row_mask;
    dst->write_row_mask = src->write_row_mask;
    dst->last_used = clock_tick;
    memcpy(dst->dirty_rows, src->dirty_rows, src->dirty_count);
    for (int p = 0; p < GNO_V97_MAX_POWS; ++p) {
        memset(dst->pow_mat[p], 0, sizeof(dst->pow_mat[p]));
        for (int r = 0; r < GNO_V97_NROWS; ++r) {
            if (!(src->write_row_mask & (1U << r))) {
                dst->pow_mat[p][r][r] = 1ULL;
            }
        }
        uint16_t nnz = src->nnz_per_pow[p];
        for (uint16_t k = 0; k < nnz; ++k) {
            uint8_t di = src->entry_dirty_idx[p][k];
            uint8_t r = src->dirty_rows[di];
            uint8_t c = src->entry_col[p][k];
            dst->pow_mat[p][r][c] = src->entry_val[p][k];
        }
    }
}

static void save_warps_full_to_buf(
    const uint64_t* state,
    uint64_t buf[GNO_V97_NROWS][GNO_V97_LANES],
    uint8_t warp_mask
) {
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
        if (!(warp_mask & (1U << w))) continue;
        int base = w * GNO_V97_WARP_LANES;
        for (int r = 0; r < GNO_V97_NROWS; ++r) {
            memcpy(&buf[r][base], &state[r * GNO_V97_LANES + base],
                   sizeof(uint64_t) * GNO_V97_WARP_LANES);
        }
    }
}

static void restore_warps_full_from_buf(
    uint64_t* state,
    const uint64_t buf[GNO_V97_NROWS][GNO_V97_LANES],
    uint8_t warp_mask
) {
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
        if (!(warp_mask & (1U << w))) continue;
        int base = w * GNO_V97_WARP_LANES;
        for (int r = 0; r < GNO_V97_NROWS; ++r) {
            memcpy(&state[r * GNO_V97_LANES + base], &buf[r][base],
                   sizeof(uint64_t) * GNO_V97_WARP_LANES);
        }
    }
}

static void save_warps_sparse_to_buf(
    const uint64_t* state,
    uint64_t buf[GNO_V97_NROWS][GNO_V97_LANES],
    const uint8_t* dirty_rows,
    uint8_t dirty_count,
    uint8_t warp_mask
) {
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
        if (!(warp_mask & (1U << w))) continue;
        int base = w * GNO_V97_WARP_LANES;
        for (uint8_t di = 0; di < dirty_count; ++di) {
            uint8_t r = dirty_rows[di];
            memcpy(&buf[r][base], &state[r * GNO_V97_LANES + base],
                   sizeof(uint64_t) * GNO_V97_WARP_LANES);
        }
    }
}

static void restore_warps_sparse_from_buf(
    uint64_t* state,
    const uint64_t buf[GNO_V97_NROWS][GNO_V97_LANES],
    const uint8_t* dirty_rows,
    uint8_t dirty_count,
    uint8_t warp_mask
) {
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
        if (!(warp_mask & (1U << w))) continue;
        int base = w * GNO_V97_WARP_LANES;
        for (uint8_t di = 0; di < dirty_count; ++di) {
            uint8_t r = dirty_rows[di];
            memcpy(&state[r * GNO_V97_LANES + base], &buf[r][base],
                   sizeof(uint64_t) * GNO_V97_WARP_LANES);
        }
    }
}

static inline void vec_fmadd_warp(uint64_t* dst, const uint64_t* src, uint64_t coeff) {
#if GNO_V97_USE_AVX512
    __m512i vc = _mm512_set1_epi64((long long)coeff);
    for (int l = 0; l < GNO_V97_WARP_LANES; l += 8) {
        __m512i vd = _mm512_loadu_si512((const void*)(dst + l));
        __m512i vs = _mm512_loadu_si512((const void*)(src + l));
        __m512i vp = _mm512_mullo_epi64(vc, vs);
        _mm512_storeu_si512((void*)(dst + l), _mm512_add_epi64(vd, vp));
    }
#else
    for (int l = 0; l < GNO_V97_WARP_LANES; ++l) {
        dst[l] += coeff * src[l];
    }
#endif
}

static inline void vec_zero_warp(uint64_t* dst) {
#if GNO_V97_USE_AVX512
    __m512i vz = _mm512_setzero_si512();
    for (int l = 0; l < GNO_V97_WARP_LANES; l += 8) {
        _mm512_storeu_si512((void*)(dst + l), vz);
    }
#else
    memset(dst, 0, sizeof(uint64_t) * GNO_V97_WARP_LANES);
#endif
}

/* M0 scalar dense step-by-step reference */
static void exec_dense_ref_warps(
    GnoV97Engine* eng,
    uint64_t* state,
    const uint64_t* mat_flat,
    uint32_t steps,
    uint8_t warp_mask,
    uint8_t fault_flag
) {
    uint8_t wm = warp_mask & 0x0FU;
    if (wm == 0) return;
    if (fault_flag) save_warps_full_to_buf(state, eng->rollback_buf, wm);
    for (uint32_t s = 0; s < steps; ++s) {
        for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
            if (!(wm & (1U << w))) continue;
            int base = w * GNO_V97_WARP_LANES;
            for (int r = 0; r < GNO_V97_NROWS; ++r) {
                memset(&eng->dirty_tmp[r][base], 0, sizeof(uint64_t) * GNO_V97_WARP_LANES);
                for (int c = 0; c < GNO_V97_NROWS; ++c) {
                    uint64_t a = mat_flat[(size_t)r * GNO_V97_NROWS + c];
                    if (a == 0ULL) continue;
                    const uint64_t* src_row = &state[(size_t)c * GNO_V97_LANES + base];
                    uint64_t* dst_row = &eng->dirty_tmp[r][base];
                    for (int l = 0; l < GNO_V97_WARP_LANES; ++l) {
                        dst_row[l] += a * src_row[l];
                    }
                }
            }
            for (int r = 0; r < GNO_V97_NROWS; ++r) {
                memcpy(&state[(size_t)r * GNO_V97_LANES + base],
                       &eng->dirty_tmp[r][base],
                       sizeof(uint64_t) * GNO_V97_WARP_LANES);
            }
        }
    }
    if (fault_flag) {
        restore_warps_full_from_buf(state, eng->rollback_buf, wm);
        eng->stats.fault_rollbacks++;
        eng->stats.rollback_rows_copied += (uint64_t)popcount4(wm) * GNO_V97_NROWS;
    }
}

/* Direct register-resident CSR AVX-512 bypass for dense all-row matrices */
static void exec_direct_avx512_warps(
    GnoV97Engine* eng,
    uint64_t* state,
    const uint64_t* mat_flat,
    uint32_t steps,
    uint8_t warp_mask,
    uint8_t fault_flag
) {
    uint8_t wm = warp_mask & 0x0FU;
    if (wm == 0 || steps == 0) return;

    uint64_t t0 = now_ns();
    if (fault_flag) save_warps_full_to_buf(state, eng->rollback_buf, wm);

    int active_w[GNO_V97_NUM_WARPS];
    int n_aw = 0;
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
        if (wm & (1U << w)) active_w[n_aw++] = w * GNO_V97_WARP_LANES;
    }

    uint16_t row_off[GNO_V97_NROWS + 1];
    uint8_t  col_idx[GNO_V97_NROWS * GNO_V97_NROWS];
    uint64_t nz_v[GNO_V97_NROWS * GNO_V97_NROWS];
    uint16_t nnz = 0;
    for (int r = 0; r < GNO_V97_NROWS; ++r) {
        row_off[r] = nnz;
        const uint64_t* row = &mat_flat[(size_t)r * GNO_V97_NROWS];
        for (int c = 0; c < GNO_V97_NROWS; ++c) {
            uint64_t val = row[c];
            if (val != 0ULL) {
                col_idx[nnz] = (uint8_t)c;
                nz_v[nnz] = val;
                nnz++;
            }
        }
    }
    row_off[GNO_V97_NROWS] = nnz;

    for (uint32_t s = 0; s < steps; ++s) {
        for (int aw = 0; aw < n_aw; ++aw) {
            int base = active_w[aw];
            for (int r = 0; r < GNO_V97_NROWS; ++r) {
                uint16_t k0 = row_off[r];
                uint16_t k1 = row_off[r + 1];
                uint64_t* dst = &eng->dirty_tmp[r][base];
#if GNO_V97_USE_AVX512
                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512();
                __m512i a3 = _mm512_setzero_si512();
                for (uint16_t k = k0; k < k1; ++k) {
                    const uint64_t* src = &state[(size_t)col_idx[k] * GNO_V97_LANES + base];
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
                memset(dst, 0, sizeof(uint64_t) * GNO_V97_WARP_LANES);
                for (uint16_t k = k0; k < k1; ++k) {
                    const uint64_t* src = &state[(size_t)col_idx[k] * GNO_V97_LANES + base];
                    uint64_t val = nz_v[k];
                    for (int l = 0; l < GNO_V97_WARP_LANES; ++l) {
                        dst[l] += val * src[l];
                    }
                }
#endif
            }
            for (int r = 0; r < GNO_V97_NROWS; ++r) {
                memcpy(&state[(size_t)r * GNO_V97_LANES + base],
                       &eng->dirty_tmp[r][base],
                       sizeof(uint64_t) * GNO_V97_WARP_LANES);
            }
        }
    }

    if (fault_flag) {
        restore_warps_full_from_buf(state, eng->rollback_buf, wm);
        eng->stats.fault_rollbacks++;
        eng->stats.rollback_rows_copied += (uint64_t)popcount4(wm) * GNO_V97_NROWS;
    }
    eng->stats.l2_dense_bypasses++;
    eng->stats.exec_ns += (now_ns() - t0);
}

/*
 * Single-pass register-resident AVX-512 execution of a compiled dirty-row CSR kernel.
 * When multiple warps are active (e.g., cross-warp homogeneous chain fusion), hoists
 * _mm512_set1_epi64(vals[k]) and CSR metadata loads across all active warps!
 */
static void exec_csr_single_pass_warps(
    GnoV97Engine* eng,
    uint64_t* state,
    const uint8_t* dirty_rows,
    uint8_t dirty_count,
    const uint16_t* row_off,
    const uint8_t* col_idx,
    const uint64_t* vals,
    uint8_t warp_mask
) {
    uint8_t wm = warp_mask & 0x0FU;
    if (dirty_count == 0 || wm == 0) return;

    int active_w[GNO_V97_NUM_WARPS];
    int n_aw = 0;
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
        if (wm & (1U << w)) active_w[n_aw++] = w * GNO_V97_WARP_LANES;
    }

#if GNO_V97_USE_AVX512
    if (n_aw == 1) {
        int base = active_w[0];
        for (uint8_t di = 0; di < dirty_count; ++di) {
            uint16_t k0 = row_off[di];
            uint16_t k1 = row_off[di + 1];
            uint64_t* dst = &eng->dirty_tmp[di][base];
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512();
            __m512i a3 = _mm512_setzero_si512();
            for (uint16_t k = k0; k < k1; ++k) {
                const uint64_t* src = &state[(size_t)col_idx[k] * GNO_V97_LANES + base];
                __m512i vc = _mm512_set1_epi64((long long)vals[k]);
                a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 0))));
                a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 8))));
                a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 16))));
                a3 = _mm512_add_epi64(a3, _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 24))));
            }
            _mm512_storeu_si512((void*)(dst + 0), a0);
            _mm512_storeu_si512((void*)(dst + 8), a1);
            _mm512_storeu_si512((void*)(dst + 16), a2);
            _mm512_storeu_si512((void*)(dst + 24), a3);
        }
        for (uint8_t di = 0; di < dirty_count; ++di) {
            uint8_t r = dirty_rows[di];
            memcpy(&state[(size_t)r * GNO_V97_LANES + base],
                   &eng->dirty_tmp[di][base],
                   sizeof(uint64_t) * GNO_V97_WARP_LANES);
        }
        return;
    }

    /* Multi-warp fused CSR pass: hoist _mm512_set1_epi64(vals[k]) across all active warps */
    for (uint8_t di = 0; di < dirty_count; ++di) {
        uint16_t k0 = row_off[di];
        uint16_t k1 = row_off[di + 1];
        __m512i acc[GNO_V97_NUM_WARPS][4];
        for (int aw = 0; aw < n_aw; ++aw) {
            acc[aw][0] = _mm512_setzero_si512();
            acc[aw][1] = _mm512_setzero_si512();
            acc[aw][2] = _mm512_setzero_si512();
            acc[aw][3] = _mm512_setzero_si512();
        }
        for (uint16_t k = k0; k < k1; ++k) {
            const uint64_t* src_row = &state[(size_t)col_idx[k] * GNO_V97_LANES];
            __m512i vc = _mm512_set1_epi64((long long)vals[k]);
            for (int aw = 0; aw < n_aw; ++aw) {
                const uint64_t* src = src_row + active_w[aw];
                acc[aw][0] = _mm512_add_epi64(acc[aw][0], _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 0))));
                acc[aw][1] = _mm512_add_epi64(acc[aw][1], _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 8))));
                acc[aw][2] = _mm512_add_epi64(acc[aw][2], _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 16))));
                acc[aw][3] = _mm512_add_epi64(acc[aw][3], _mm512_mullo_epi64(vc, _mm512_loadu_si512((const void*)(src + 24))));
            }
        }
        for (int aw = 0; aw < n_aw; ++aw) {
            uint64_t* dst = &eng->dirty_tmp[di][active_w[aw]];
            _mm512_storeu_si512((void*)(dst + 0), acc[aw][0]);
            _mm512_storeu_si512((void*)(dst + 8), acc[aw][1]);
            _mm512_storeu_si512((void*)(dst + 16), acc[aw][2]);
            _mm512_storeu_si512((void*)(dst + 24), acc[aw][3]);
        }
    }
    for (int aw = 0; aw < n_aw; ++aw) {
        int base = active_w[aw];
        for (uint8_t di = 0; di < dirty_count; ++di) {
            uint8_t r = dirty_rows[di];
            memcpy(&state[(size_t)r * GNO_V97_LANES + base],
                   &eng->dirty_tmp[di][base],
                   sizeof(uint64_t) * GNO_V97_WARP_LANES);
        }
    }
#else
    for (uint8_t di = 0; di < dirty_count; ++di) {
        uint16_t k0 = row_off[di];
        uint16_t k1 = row_off[di + 1];
        for (int aw = 0; aw < n_aw; ++aw) {
            memset(&eng->dirty_tmp[di][active_w[aw]], 0, sizeof(uint64_t) * GNO_V97_WARP_LANES);
        }
        for (uint16_t k = k0; k < k1; ++k) {
            const uint64_t* src_row = &state[(size_t)col_idx[k] * GNO_V97_LANES];
            uint64_t val = vals[k];
            for (int aw = 0; aw < n_aw; ++aw) {
                int base = active_w[aw];
                const uint64_t* src = src_row + base;
                uint64_t* dst = &eng->dirty_tmp[di][base];
                for (int l = 0; l < GNO_V97_WARP_LANES; ++l) {
                    dst[l] += val * src[l];
                }
            }
        }
    }
    for (int aw = 0; aw < n_aw; ++aw) {
        int base = active_w[aw];
        for (uint8_t di = 0; di < dirty_count; ++di) {
            uint8_t r = dirty_rows[di];
            memcpy(&state[(size_t)r * GNO_V97_LANES + base],
                   &eng->dirty_tmp[di][base],
                   sizeof(uint64_t) * GNO_V97_WARP_LANES);
        }
    }
#endif
}

/* Execute L1 dyadic plan (used by L0 fallback) */
static void exec_l1_plan_warps(
    GnoV97Engine* eng,
    uint64_t* state,
    const L1PlanV97* plan,
    uint32_t steps,
    uint8_t warp_mask
) {
    uint8_t dcnt = plan->dirty_count;
    uint8_t wm = warp_mask & 0x0FU;
    if (dcnt == 0 || steps == 0 || wm == 0) return;

    int active_w[GNO_V97_NUM_WARPS];
    int n_aw = 0;
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
        if (wm & (1U << w)) active_w[n_aw++] = w * GNO_V97_WARP_LANES;
    }

    for (int p = 0; p < GNO_V97_MAX_POWS; ++p) {
        if (!(steps & (1U << p))) continue;
        for (int aw = 0; aw < n_aw; ++aw) {
            int base = active_w[aw];
            for (uint8_t di = 0; di < dcnt; ++di) vec_zero_warp(&eng->dirty_tmp[di][base]);
        }
        for (uint8_t di = 0; di < dcnt; ++di) {
            uint8_t r = plan->dirty_rows[di];
            uint64_t* dst_row_base = eng->dirty_tmp[di];
            for (int c = 0; c < GNO_V97_NROWS; ++c) {
                uint64_t coeff = plan->pow_mat[p][r][c];
                if (coeff == 0ULL) continue;
                const uint64_t* src_row_base = &state[(size_t)c * GNO_V97_LANES];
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
                memcpy(&state[(size_t)r * GNO_V97_LANES + base],
                       &eng->dirty_tmp[di][base],
                       sizeof(uint64_t) * GNO_V97_WARP_LANES);
            }
        }
    }
}

static void exec_l2_plan_warps(
    GnoV97Engine* eng,
    uint64_t* state,
    const L2CompactPlanV97* plan,
    uint32_t steps,
    uint8_t warp_mask
) {
    uint8_t dcnt = plan->dirty_count;
    uint8_t wm = warp_mask & 0x0FU;
    if (dcnt == 0 || steps == 0 || wm == 0) return;

    int active_w[GNO_V97_NUM_WARPS];
    int n_aw = 0;
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
        if (wm & (1U << w)) active_w[n_aw++] = w * GNO_V97_WARP_LANES;
    }

    for (int p = 0; p < GNO_V97_MAX_POWS; ++p) {
        if (!(steps & (1U << p))) continue;
        uint16_t nnz = plan->nnz_per_pow[p];
        for (int aw = 0; aw < n_aw; ++aw) {
            int base = active_w[aw];
            for (uint8_t di = 0; di < dcnt; ++di) vec_zero_warp(&eng->dirty_tmp[di][base]);
        }
        for (uint16_t k = 0; k < nnz; ++k) {
            uint8_t di = plan->entry_dirty_idx[p][k];
            uint8_t c  = plan->entry_col[p][k];
            uint64_t val = plan->entry_val[p][k];
            const uint64_t* src_row_base = &state[(size_t)c * GNO_V97_LANES];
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
                memcpy(&state[(size_t)r * GNO_V97_LANES + base],
                       &eng->dirty_tmp[di][base],
                       sizeof(uint64_t) * GNO_V97_WARP_LANES);
            }
        }
    }
}

static int select_l1_victim_and_demote(GnoV97Engine* eng) {
    for (int i = 0; i < GNO_V97_L1_CAP; ++i) {
        if (!eng->l1[i].valid) return i;
    }
    int use_mru = (eng->consecutive_misses >= 6U);
    int victim = 0;
    for (int i = 1; i < GNO_V97_L1_CAP; ++i) {
        if (use_mru) {
            if (eng->l1[i].last_used > eng->l1[victim].last_used) victim = i;
        } else {
            if (eng->l1[i].last_used < eng->l1[victim].last_used) victim = i;
        }
    }
    int l2_slot = -1;
    for (int j = 0; j < GNO_V97_L2_CAP; ++j) {
        if (!eng->l2[j].valid) { l2_slot = j; break; }
    }
    if (l2_slot < 0) {
        l2_slot = 0;
        for (int j = 1; j < GNO_V97_L2_CAP; ++j) {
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

static int resolve_plan_l1l2(
    GnoV97Engine* eng,
    uint32_t prog_id,
    uint32_t prog_version,
    const uint64_t* mat_flat,
    int* out_idx
) {
    uint64_t t0 = now_ns();
    eng->clock_tick++;

    for (int i = 0; i < GNO_V97_L1_CAP; ++i) {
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

    for (int i = 0; i < GNO_V97_L2_CAP; ++i) {
        if (eng->l2[i].valid && eng->l2[i].prog_id == prog_id) {
            if (eng->l2[i].prog_version == prog_version) {
                eng->l2[i].last_used = eng->clock_tick;
                eng->l2[i].hit_count++;
                eng->consecutive_misses = 0;
                eng->stats.l2_hits++;
                if (eng->l2[i].hit_count >= 6U) {
                    L2CompactPlanV97 promoted = eng->l2[i];
                    eng->l2[i].valid = 0;
                    int victim = select_l1_victim_and_demote(eng);
                    decompress_l2_to_l1(&promoted, &eng->l1[victim], eng->clock_tick);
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

    eng->stats.full_misses++;
    eng->consecutive_misses++;
    int victim = select_l1_victim_and_demote(eng);
    L1PlanV97* dst = &eng->l1[victim];
    dst->valid = 1;
    dst->prog_id = prog_id;
    dst->prog_version = prog_version;
    dst->last_used = eng->clock_tick;
    for (int r = 0; r < GNO_V97_NROWS; ++r) {
        for (int c = 0; c < GNO_V97_NROWS; ++c) {
            dst->pow_mat[0][r][c] = mat_flat[(size_t)r * GNO_V97_NROWS + c];
        }
    }
    dst->dirty_count = extract_dirty_and_masks(
        dst->pow_mat[0], dst->dirty_rows, &dst->read_row_mask, &dst->write_row_mask
    );
    for (int p = 1; p < GNO_V97_MAX_POWS; ++p) {
        if (dst->dirty_count <= 24U) {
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

/*
 * Resolve or compile L0 single-pass step-fused CSR kernel for (prog_id, prog_version, steps).
 * Returns index in eng->l0[] (>= 0) on success, or -1 if too dense for L0.
 */
static int resolve_l0_step_csr(
    GnoV97Engine* eng,
    uint32_t prog_id,
    uint32_t prog_version,
    uint32_t steps,
    const uint64_t* mat_flat,
    uint32_t mutant_id
) {
    (void)mutant_id;
    uint64_t t0 = now_ns();
    eng->clock_tick++;

    /* 1. Search L0 */
    for (int i = 0; i < GNO_V97_L0_CAP; ++i) {
        if (eng->l0[i].valid && eng->l0[i].prog_id == prog_id) {
            if (eng->l0[i].prog_version == prog_version) {
                if (eng->l0[i].steps == steps) {
                    eng->l0[i].last_used = eng->clock_tick;
                    eng->stats.l0_hits++;
                    eng->stats.plan_ns += (now_ns() - t0);
                    return i;
                }
            } else {
                eng->l0[i].valid = 0;
                eng->stats.version_invalidations++;
            }
        }
    }

    /* 2. L0 miss: resolve dyadic basis from L1/L2 and compose M^{steps} once */
    eng->stats.l0_misses++;
    int idx = 0;
    int level = resolve_plan_l1l2(eng, prog_id, prog_version, mat_flat, &idx);

    const uint8_t* dirty_rows;
    uint8_t dirty_count;
    uint32_t rmask, wmask;
    if (level == 1) {
        dirty_rows = eng->l1[idx].dirty_rows;
        dirty_count = eng->l1[idx].dirty_count;
        rmask = eng->l1[idx].read_row_mask;
        wmask = eng->l1[idx].write_row_mask;
    } else {
        dirty_rows = eng->l2[idx].dirty_rows;
        dirty_count = eng->l2[idx].dirty_count;
        rmask = eng->l2[idx].read_row_mask;
        wmask = eng->l2[idx].write_row_mask;
    }
    if (dirty_count == 0 || dirty_count > 16U) {
        eng->stats.plan_ns += (now_ns() - t0);
        return -1;
    }

    /* Build K = M^{steps} over dirty_rows only using comp_a / comp_b */
    int has_acc = 0;
    uint64_t (*acc)[GNO_V97_NROWS] = eng->comp_a;
    uint64_t (*nxt)[GNO_V97_NROWS] = eng->comp_b;

    for (int p = 0; p < GNO_V97_MAX_POWS; ++p) {
        if (!(steps & (1U << p))) continue;
        if (level == 1) {
            if (!has_acc) {
                for (uint8_t di = 0; di < dirty_count; ++di) {
                    uint8_t r = dirty_rows[di];
                    memcpy(acc[r], eng->l1[idx].pow_mat[p][r], sizeof(uint64_t) * GNO_V97_NROWS);
                }
                has_acc = 1;
            } else {
                matmul32_dirty_mod64(
                    eng->l1[idx].pow_mat[p], acc, nxt,
                    dirty_rows, dirty_count, rmask, wmask
                );
                uint64_t (*tmp)[GNO_V97_NROWS] = acc; acc = nxt; nxt = tmp;
            }
        } else {
            uint64_t pow_p[GNO_V97_NROWS][GNO_V97_NROWS];
            for (uint8_t di = 0; di < dirty_count; ++di) {
                memset(pow_p[dirty_rows[di]], 0, sizeof(uint64_t) * GNO_V97_NROWS);
            }
            uint16_t nnz_p = eng->l2[idx].nnz_per_pow[p];
            for (uint16_t k = 0; k < nnz_p; ++k) {
                uint8_t r = dirty_rows[eng->l2[idx].entry_dirty_idx[p][k]];
                uint8_t c = eng->l2[idx].entry_col[p][k];
                pow_p[r][c] = eng->l2[idx].entry_val[p][k];
            }
            if (!has_acc) {
                for (uint8_t di = 0; di < dirty_count; ++di) {
                    uint8_t r = dirty_rows[di];
                    memcpy(acc[r], pow_p[r], sizeof(uint64_t) * GNO_V97_NROWS);
                }
                has_acc = 1;
            } else {
                matmul32_dirty_mod64(
                    pow_p, acc, nxt,
                    dirty_rows, dirty_count, rmask, wmask
                );
                uint64_t (*tmp)[GNO_V97_NROWS] = acc; acc = nxt; nxt = tmp;
            }
        }
    }

    /* Select L0 victim (free first, else LRU) */
    int l0_slot = -1;
    for (int i = 0; i < GNO_V97_L0_CAP; ++i) {
        if (!eng->l0[i].valid) { l0_slot = i; break; }
    }
    if (l0_slot < 0) {
        l0_slot = 0;
        for (int i = 1; i < GNO_V97_L0_CAP; ++i) {
            if (eng->l0[i].last_used < eng->l0[l0_slot].last_used) l0_slot = i;
        }
    }

    L0StepKernelV97* dst = &eng->l0[l0_slot];
    uint16_t nnz = 0;
    for (uint8_t di = 0; di < dirty_count; ++di) {
        dst->row_off[di] = nnz;
        uint8_t r = dirty_rows[di];
        for (uint8_t c = 0; c < GNO_V97_NROWS; ++c) {
            uint64_t v = acc[r][c];
            if (v != 0ULL) {
                if (nnz >= GNO_V97_L0_MAX_NNZ) {
                    eng->stats.plan_ns += (now_ns() - t0);
                    return -1;
                }
                dst->col_idx[nnz] = c;
                dst->val[nnz] = v;
                nnz++;
            }
        }
    }
    dst->row_off[dirty_count] = nnz;
    dst->valid = 1;
    dst->dirty_count = dirty_count;
    dst->nnz = nnz;
    dst->prog_id = prog_id;
    dst->prog_version = prog_version;
    dst->steps = steps;
    dst->read_row_mask = rmask;
    dst->write_row_mask = wmask;
    dst->last_used = eng->clock_tick;
    memcpy(dst->dirty_rows, dirty_rows, dirty_count);

    eng->stats.plan_ns += (now_ns() - t0);
    return l0_slot;
}

/* Execute a single task (or homogeneously fused warps) with sparse rollback */
static void execute_single_task_warps(
    GnoV97Engine* eng,
    uint64_t* state,
    const GnoV97Task* tk,
    const uint64_t* mat_flat,
    uint8_t warp_mask,
    uint8_t fault_flag,
    uint32_t enable_l0_cache,
    uint32_t mutant_id
) {
    uint8_t wm = warp_mask & 0x0FU;
    if (wm == 0) return;

    /* Dense-matrix direct register-resident CSR AVX-512 bypass gate */
    if (tk->steps <= 10U && popcount32(tk->write_row_mask) >= 24U) {
        exec_direct_avx512_warps(eng, state, mat_flat, tk->steps, wm, fault_flag);
        return;
    }

    if (enable_l0_cache) {
        int l0_idx = resolve_l0_step_csr(
            eng, tk->prog_id, tk->prog_version, tk->steps, mat_flat, mutant_id
        );
        if (l0_idx >= 0) {
            uint64_t t0 = now_ns();
            const L0StepKernelV97* k = &eng->l0[l0_idx];
            if (fault_flag) {
                save_warps_sparse_to_buf(state, eng->rollback_buf, k->dirty_rows, k->dirty_count, wm);
            }
            exec_csr_single_pass_warps(
                eng, state, k->dirty_rows, k->dirty_count, k->row_off, k->col_idx, k->val, wm
            );
            if (fault_flag) {
                restore_warps_sparse_from_buf(state, eng->rollback_buf, k->dirty_rows, k->dirty_count, wm);
                eng->stats.fault_rollbacks++;
                eng->stats.rollback_rows_copied += (uint64_t)popcount4(wm) * (uint64_t)k->dirty_count;
            }
            eng->stats.exec_ns += (now_ns() - t0);
            return;
        }
    }

    /* Fallback to L1/L2 dyadic plan execution */
    int idx = 0;
    int level = resolve_plan_l1l2(eng, tk->prog_id, tk->prog_version, mat_flat, &idx);
    uint64_t t0 = now_ns();
    const uint8_t* dirty_rows = (level == 1) ? eng->l1[idx].dirty_rows : eng->l2[idx].dirty_rows;
    uint8_t dirty_count       = (level == 1) ? eng->l1[idx].dirty_count : eng->l2[idx].dirty_count;

    if (fault_flag) {
        save_warps_sparse_to_buf(state, eng->rollback_buf, dirty_rows, dirty_count, wm);
    }
    if (level == 1) {
        exec_l1_plan_warps(eng, state, &eng->l1[idx], tk->steps, wm);
    } else {
        exec_l2_plan_warps(eng, state, &eng->l2[idx], tk->steps, wm);
    }
    if (fault_flag) {
        restore_warps_sparse_from_buf(state, eng->rollback_buf, dirty_rows, dirty_count, wm);
        eng->stats.fault_rollbacks++;
        eng->stats.rollback_rows_copied += (uint64_t)popcount4(wm) * (uint64_t)dirty_count;
    }
    eng->stats.exec_ns += (now_ns() - t0);
}

/*
 * L0-Chain Composite Kernel Cache:
 * Exact ordered chain signature hashing + 2-way set-associative lookup/insert
 * + 2-Hit Ghost-Filtered Admission (128 x uint16_t = 256B).
 */
static inline uint64_t splitmix64_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t compute_chain_sig_hash(
    const GnoV97Task* tasks,
    const uint32_t* chain_idx,
    uint32_t clen,
    uint32_t mutant_id
) {
    uint64_t h = splitmix64_mix((uint64_t)clen ^ 0x517cc1b727220a95ULL);
    if (mutant_id == GNO_V97_MUTANT_CHAIN_TAG_IGNORE_ORDER) {
        /* Controlled mutant: commutative XOR ignores link order (A->B aliases B->A) */
        uint64_t acc = 0ULL;
        for (uint32_t i = 0; i < clen; ++i) {
            const GnoV97Task* tk = &tasks[chain_idx[i]];
            uint64_t item = ((uint64_t)tk->prog_id << 32) ^
                            ((uint64_t)tk->prog_version << 8) ^
                            (uint64_t)tk->steps;
            acc ^= splitmix64_mix(item);
        }
        return h ^ acc;
    }
    for (uint32_t i = 0; i < clen; ++i) {
        const GnoV97Task* tk = &tasks[chain_idx[i]];
        uint32_t ver = (mutant_id == GNO_V97_MUTANT_CHAIN_TAG_IGNORE_VERSION) ? 0U : tk->prog_version;
        uint64_t item = ((uint64_t)tk->prog_id << 32) ^
                        ((uint64_t)ver << 8) ^
                        (uint64_t)tk->steps;
        h = splitmix64_mix(h ^ splitmix64_mix(item ^ ((uint64_t)(i + 1U) * 0x9e3779b97f4a7c15ULL)));
    }
    return h;
}

static int chain_sig_matches(
    const L0ChainKernelV97* ent,
    uint64_t sig_hash,
    const GnoV97Task* tasks,
    const uint32_t* chain_idx,
    uint32_t clen,
    uint32_t mutant_id,
    int* out_version_mismatch
) {
    *out_version_mismatch = 0;
    if (!ent->valid || ent->clen != (uint8_t)clen || ent->sig_hash != sig_hash) {
        return 0;
    }
    if (mutant_id == GNO_V97_MUTANT_CHAIN_TAG_IGNORE_ORDER) {
        uint8_t used[GNO_V97_MAX_CHAIN];
        memset(used, 0, clen);
        for (uint32_t i = 0; i < clen; ++i) {
            const GnoV97Task* tk = &tasks[chain_idx[i]];
            int found = 0;
            for (uint32_t j = 0; j < clen; ++j) {
                if (!used[j] &&
                    ent->sig_prog_id[j] == tk->prog_id &&
                    ent->sig_prog_ver[j] == tk->prog_version &&
                    ent->sig_steps[j] == tk->steps) {
                    used[j] = 1U;
                    found = 1;
                    break;
                }
            }
            if (!found) return 0;
        }
        return 1;
    }
    int ver_diff = 0;
    for (uint32_t i = 0; i < clen; ++i) {
        const GnoV97Task* tk = &tasks[chain_idx[i]];
        if (ent->sig_prog_id[i] != tk->prog_id || ent->sig_steps[i] != tk->steps) {
            return 0;
        }
        if (ent->sig_prog_ver[i] != tk->prog_version) {
            if (mutant_id == GNO_V97_MUTANT_CHAIN_TAG_IGNORE_VERSION) {
                continue;
            }
            ver_diff = 1;
        }
    }
    if (ver_diff) {
        *out_version_mismatch = 1;
        return 0;
    }
    return 1;
}

static L0ChainKernelV97* lookup_l0_chain(
    GnoV97Engine* eng,
    uint64_t sig_hash,
    const GnoV97Task* tasks,
    const uint32_t* chain_idx,
    uint32_t clen,
    uint32_t mutant_id
) {
    uint32_t set = (uint32_t)(sig_hash & (uint64_t)(GNO_V97_L0C_SETS - 1U));
    for (int w = 0; w < GNO_V97_L0C_WAYS; ++w) {
        L0ChainKernelV97* ent = &eng->l0c[set][w];
        int ver_mis = 0;
        if (chain_sig_matches(ent, sig_hash, tasks, chain_idx, clen, mutant_id, &ver_mis)) {
            ent->last_used = ++eng->clock_tick;
            eng->stats.l0c_hits++;
            return ent;
        }
        if (ver_mis) {
            eng->stats.l0c_version_invalidations++;
        }
    }
    eng->stats.l0c_misses++;
    return NULL;
}

static void insert_l0_chain(
    GnoV97Engine* eng,
    uint64_t sig_hash,
    const GnoV97Task* tasks,
    const uint32_t* chain_idx,
    uint32_t clen,
    const uint8_t* union_dirty,
    uint8_t u_cnt,
    const uint16_t* row_off,
    const uint8_t* col_idx,
    const uint64_t* val,
    uint16_t nnz
) {
    if (nnz > GNO_V97_L0C_MAX_NNZ) {
        eng->stats.l0c_overflows++;
        return;
    }
    uint32_t set = (uint32_t)(sig_hash & (uint64_t)(GNO_V97_L0C_SETS - 1U));
    int victim = 0;
    for (int w = 0; w < GNO_V97_L0C_WAYS; ++w) {
        if (!eng->l0c[set][w].valid) {
            victim = w;
            break;
        }
        if (eng->l0c[set][w].last_used < eng->l0c[set][victim].last_used) {
            victim = w;
        }
    }
    L0ChainKernelV97* dst = &eng->l0c[set][victim];
    dst->valid = 1U;
    dst->clen = (uint8_t)clen;
    dst->u_cnt = u_cnt;
    dst->nnz = nnz;
    dst->sig_hash = sig_hash;
    dst->last_used = ++eng->clock_tick;
    for (uint32_t i = 0; i < clen; ++i) {
        const GnoV97Task* tk = &tasks[chain_idx[i]];
        dst->sig_prog_id[i] = tk->prog_id;
        dst->sig_prog_ver[i] = tk->prog_version;
        dst->sig_steps[i] = tk->steps;
    }
    memcpy(dst->union_dirty, union_dirty, u_cnt);
    memcpy(dst->row_off, row_off, (size_t)(u_cnt + 1U) * sizeof(uint16_t));
    memcpy(dst->col_idx, col_idx, (size_t)nnz * sizeof(uint8_t));
    memcpy(dst->val, val, (size_t)nnz * sizeof(uint64_t));
    eng->stats.l0c_inserts++;
}

/*
 * Per-Warp Selective Atomic Commit/Rollback after a fused multi-warp chain pass.
 * Healthy participating warps commit immediately; ONLY faulting participating warp(s)
 * restore their own union_dirty rows and replay their individual links cleanly.
 */
static void commit_or_selective_rollback_multiwarp(
    GnoV97Engine* eng,
    uint64_t* state,
    const uint64_t* prog_mats,
    const GnoV97Task* tasks,
    const uint32_t* const* member_chain_tasks,
    const uint8_t* member_wmaps,
    uint32_t m_count,
    uint32_t clen,
    const uint8_t* union_dirty,
    uint8_t u_cnt,
    uint32_t mutant_id
) {
    for (uint32_t m = 0; m < m_count; ++m) {
        const uint32_t* cidx = member_chain_tasks[m];
        uint8_t wm_m = member_wmaps[m];
        int any_fault = 0;
        for (uint32_t i = 0; i < clen; ++i) {
            if (tasks[cidx[i]].fault_flag) {
                any_fault = 1;
                break;
            }
        }
        if (!any_fault) {
            for (uint32_t i = 0; i < clen; ++i) {
                update_ewma_fault_warps(eng, wm_m, 0U);
            }
            continue;
        }

        if (mutant_id != GNO_V97_MUTANT_CROSSWARP_ROLLBACK_WRONG_WARP) {
            restore_warps_sparse_from_buf(state, eng->rollback_buf, union_dirty, u_cnt, wm_m);
            eng->stats.rollback_rows_copied += (uint64_t)popcount4(wm_m) * (uint64_t)u_cnt;
        }
        eng->stats.chain_aborts++;
        eng->stats.recomputed_tasks += (uint64_t)clen;

        for (uint32_t i = 0; i < clen; ++i) {
            const GnoV97Task* tk = &tasks[cidx[i]];
            const uint64_t* mf = &prog_mats[(size_t)tk->prog_index * GNO_V97_NROWS * GNO_V97_NROWS];
            execute_single_task_warps(eng, state, tk, mf, wm_m, tk->fault_flag, 1U, mutant_id);
            update_ewma_fault_warps(eng, wm_m, tk->fault_flag);
        }
    }
}

/*
 * Cross-Warp Homogeneous Temporal Chain Fusion with 2-Hit Ghost-Filtered L0-Chain
 * and Per-Warp Selective Atomic Rollback.
 */
static void execute_temporal_chain_multiwarp(
    GnoV97Engine* eng,
    uint64_t* state,
    const uint64_t* prog_mats,
    const GnoV97Task* tasks,
    const uint32_t* const* member_chain_tasks,
    const uint8_t* member_wmaps,
    uint32_t m_count,
    uint32_t clen,
    uint8_t merged_wm,
    uint32_t enable_ghost_filter,
    uint32_t mutant_id
) {
    uint64_t t0 = now_ns();
    const uint32_t* rep_chain = member_chain_tasks[0];
    uint64_t sig_hash = compute_chain_sig_hash(tasks, rep_chain, clen, mutant_id);

    /* Fast path: probe L0-Chain Composite Kernel Cache ONCE for all merged warps */
    const L0ChainKernelV97* hit = lookup_l0_chain(eng, sig_hash, tasks, rep_chain, clen, mutant_id);
    if (hit != NULL) {
        save_warps_sparse_to_buf(state, eng->rollback_buf, hit->union_dirty, hit->u_cnt, merged_wm);
        exec_csr_single_pass_warps(
            eng, state, hit->union_dirty, hit->u_cnt,
            hit->row_off, hit->col_idx, hit->val, merged_wm
        );
        eng->stats.chains_fused += (uint64_t)m_count;
        eng->stats.tasks_temporally_fused += (uint64_t)m_count * (uint64_t)(clen - 1U);
        eng->stats.exec_ns += (now_ns() - t0);

        commit_or_selective_rollback_multiwarp(
            eng, state, prog_mats, tasks,
            member_chain_tasks, member_wmaps, m_count, clen,
            hit->union_dirty, hit->u_cnt, mutant_id
        );
        return;
    }

    /* Cache miss: resolve L0 CSR kernels ONCE and compose */
    int l0_ids[GNO_V97_MAX_CHAIN];
    uint32_t union_w = 0U;
    uint32_t union_r = 0U;
    for (uint32_t i = 0; i < clen; ++i) {
        const GnoV97Task* tk = &tasks[rep_chain[i]];
        const uint64_t* mf = &prog_mats[(size_t)tk->prog_index * GNO_V97_NROWS * GNO_V97_NROWS];
        int lid = resolve_l0_step_csr(eng, tk->prog_id, tk->prog_version, tk->steps, mf, mutant_id);
        if (lid < 0) {
            for (uint32_t m = 0; m < m_count; ++m) {
                const uint32_t* cidx = member_chain_tasks[m];
                uint8_t wm_m = member_wmaps[m];
                for (uint32_t j = 0; j < clen; ++j) {
                    const GnoV97Task* tj = &tasks[cidx[j]];
                    const uint64_t* mfj = &prog_mats[(size_t)tj->prog_index * GNO_V97_NROWS * GNO_V97_NROWS];
                    execute_single_task_warps(eng, state, tj, mfj, wm_m, tj->fault_flag, 1U, mutant_id);
                    update_ewma_fault_warps(eng, wm_m, tj->fault_flag);
                }
            }
            return;
        }
        l0_ids[i] = lid;
        union_w |= eng->l0[lid].write_row_mask;
        union_r |= eng->l0[lid].read_row_mask;
    }

    uint64_t t_comp = now_ns();
    uint8_t union_dirty[GNO_V97_NROWS];
    int8_t  row_to_u[GNO_V97_NROWS];
    uint8_t u_cnt = 0;
    for (int r = 0; r < GNO_V97_NROWS; ++r) {
        if (union_w & (1U << r)) {
            row_to_u[r] = (int8_t)u_cnt;
            union_dirty[u_cnt++] = (uint8_t)r;
        } else {
            row_to_u[r] = -1;
        }
    }

    uint8_t read_cols[GNO_V97_NROWS];
    uint8_t r_cnt = 0;
    uint32_t all_cols = union_r | union_w;
    for (int c = 0; c < GNO_V97_NROWS; ++c) {
        if (all_cols & (1U << c)) read_cols[r_cnt++] = (uint8_t)c;
    }

    uint64_t acc_buf[GNO_V97_NROWS][GNO_V97_NROWS];
    uint64_t nxt_buf[GNO_V97_NROWS][GNO_V97_NROWS];
    uint64_t (*acc)[GNO_V97_NROWS] = acc_buf;
    uint64_t (*nxt)[GNO_V97_NROWS] = nxt_buf;

    for (uint8_t ui = 0; ui < u_cnt; ++ui) {
        memset(acc[ui], 0, sizeof(uint64_t) * GNO_V97_NROWS);
        acc[ui][union_dirty[ui]] = 1ULL;
    }

    for (uint32_t step = 0; step < clen; ++step) {
        uint32_t idx_in_chain = (mutant_id == GNO_V97_MUTANT_REVERSE_CHAIN_ORDER)
                                    ? (clen - 1U - step)
                                    : step;
        const L0StepKernelV97* K = &eng->l0[l0_ids[idx_in_chain]];

        for (uint8_t ui = 0; ui < u_cnt; ++ui) {
            uint8_t r = union_dirty[ui];
            if (!(K->write_row_mask & (1U << r))) {
                memcpy(nxt[ui], acc[ui], sizeof(uint64_t) * GNO_V97_NROWS);
            }
        }
        for (uint8_t di = 0; di < K->dirty_count; ++di) {
            uint8_t r = K->dirty_rows[di];
            uint8_t ui = (uint8_t)row_to_u[r];
            memset(nxt[ui], 0, sizeof(uint64_t) * GNO_V97_NROWS);
            uint16_t k0 = K->row_off[di];
            uint16_t k1 = K->row_off[di + 1];
            for (uint16_t e = k0; e < k1; ++e) {
                uint8_t col = K->col_idx[e];
                uint64_t coeff = K->val[e];
                int8_t cu = row_to_u[col];
                if (cu >= 0) {
                    const uint64_t* arow = acc[(uint8_t)cu];
                    for (uint8_t ri = 0; ri < r_cnt; ++ri) {
                        uint8_t j = read_cols[ri];
                        uint64_t av = arow[j];
                        if (av != 0ULL) {
                            nxt[ui][j] += coeff * av;
                        }
                    }
                } else {
                    nxt[ui][col] += coeff;
                }
            }
        }
        uint64_t (*tmp)[GNO_V97_NROWS] = acc; acc = nxt; nxt = tmp;
    }

    uint16_t c_row_off[GNO_V97_NROWS + 1];
    uint8_t  c_col_idx[GNO_V97_NROWS * GNO_V97_NROWS];
    uint64_t c_val[GNO_V97_NROWS * GNO_V97_NROWS];
    uint16_t c_nnz = 0;
    for (uint8_t ui = 0; ui < u_cnt; ++ui) {
        c_row_off[ui] = c_nnz;
        for (uint8_t ri = 0; ri < r_cnt; ++ri) {
            uint8_t j = read_cols[ri];
            uint64_t v = acc[ui][j];
            if (v != 0ULL) {
                c_col_idx[c_nnz] = j;
                c_val[c_nnz] = v;
                c_nnz++;
            }
        }
    }
    c_row_off[u_cnt] = c_nnz;

    /* 2-Hit Ghost-Filtered L0-Chain Admission */
    if (enable_ghost_filter) {
        uint32_t gslot = (uint32_t)((sig_hash >> 16) & (uint64_t)(GNO_V97_GHOST_CAP - 1U));
        uint16_t fp = (uint16_t)(sig_hash >> 32) | 1U;
        if (eng->l0c_ghost[gslot] != fp) {
            eng->l0c_ghost[gslot] = fp;
            eng->stats.l0c_ghost_filtered++;
        } else {
            insert_l0_chain(
                eng, sig_hash, tasks, rep_chain, clen,
                union_dirty, u_cnt, c_row_off, c_col_idx, c_val, c_nnz
            );
        }
    } else {
        insert_l0_chain(
            eng, sig_hash, tasks, rep_chain, clen,
            union_dirty, u_cnt, c_row_off, c_col_idx, c_val, c_nnz
        );
    }
    eng->stats.plan_ns += (now_ns() - t_comp);

    uint64_t t_exec = now_ns();
    save_warps_sparse_to_buf(state, eng->rollback_buf, union_dirty, u_cnt, merged_wm);
    exec_csr_single_pass_warps(
        eng, state, union_dirty, u_cnt, c_row_off, c_col_idx, c_val, merged_wm
    );
    eng->stats.chains_fused += (uint64_t)m_count;
    eng->stats.tasks_temporally_fused += (uint64_t)m_count * (uint64_t)(clen - 1U);
    eng->stats.exec_ns += (now_ns() - t_exec);

    commit_or_selective_rollback_multiwarp(
        eng, state, prog_mats, tasks,
        member_chain_tasks, member_wmaps, m_count, clen,
        union_dirty, u_cnt, mutant_id
    );
}

static inline int check_conflict(
    const uint32_t ref_r[GNO_V97_NUM_WARPS],
    const uint32_t ref_w[GNO_V97_NUM_WARPS],
    uint8_t wm,
    uint32_t r_mask,
    uint32_t w_mask,
    uint32_t mutant_id
) {
    int check_raw = (mutant_id != GNO_V97_MUTANT_IGNORE_DAG_RAW);
    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
        if (!(wm & (1U << w))) continue;
        if (check_raw && (ref_w[w] & r_mask)) return 1;
        if (ref_r[w] & w_mask) return 1;
        if (ref_w[w] & w_mask) return 1;
    }
    return 0;
}

int gno_v97_dispatch_batch(
    void* engine,
    uint64_t* state,
    const uint64_t* prog_mats,
    uint32_t num_progs,
    const GnoV97Task* tasks,
    uint32_t num_tasks,
    uint32_t mode,
    const GnoV97Policy* policy,
    uint32_t mutant_id
) {
    if (!engine || !state || !prog_mats || (!tasks && num_tasks > 0)) return -1;
    GnoV97Engine* eng = (GnoV97Engine*)engine;

    if (mode == GNO_V97_MODE_M0_REF_DENSE) {
        for (uint32_t i = 0; i < num_tasks; ++i) {
            const GnoV97Task* tk = &tasks[i];
            if (tk->prog_index >= num_progs) return -2;
            const uint64_t* mf = &prog_mats[(size_t)tk->prog_index * GNO_V97_NROWS * GNO_V97_NROWS];
            uint64_t t0 = now_ns();
            exec_dense_ref_warps(eng, state, mf, tk->steps, tk->warp_mask, tk->fault_flag);
            eng->stats.exec_ns += (now_ns() - t0);
            eng->stats.tasks_executed++;
            eng->stats.waves_executed++;
        }
        return 0;
    }

    uint32_t max_wave = policy ? clamp_u32(policy->max_wave_size, 1U, GNO_V97_MAX_WAVE) : 8U;
    uint32_t L = policy ? clamp_u32(policy->lookahead_window, 1U, GNO_V97_MAX_WINDOW) : 12U;
    uint32_t max_chain = policy ? clamp_u32(policy->max_chain_len, 1U, GNO_V97_MAX_CHAIN) : 4U;
    uint32_t max_chain_dirty = policy ? clamp_u32(policy->max_chain_union_dirty, 2U, 16U) : 8U;
    uint32_t ewma_thresh_pct = policy ? clamp_u32(policy->ewma_fault_thresh_pct, 0U, 100U) : 8U;
    uint32_t enable_hier = policy ? (policy->enable_hier_dispersion ? 1U : 0U) : 1U;
    uint32_t enable_cw_chain = policy ? (policy->enable_crosswarp_chain ? 1U : 0U) : 1U;
    uint32_t enable_ghost = policy ? (policy->enable_ghost_filter ? 1U : 0U) : 1U;

    switch (mode) {
        case GNO_V97_MODE_M1_V96_PER_WARP_L0C:
            enable_hier = 0U;
            enable_cw_chain = 0U;
            enable_ghost = 0U;
            break;
        case GNO_V97_MODE_M2_HIER_EWMA_ONLY:
            enable_hier = 1U;
            enable_cw_chain = 0U;
            enable_ghost = 0U;
            break;
        case GNO_V97_MODE_M3_CROSSWARP_CHAIN_ONLY:
            enable_hier = 0U;
            enable_cw_chain = 1U;
            enable_ghost = 1U;
            break;
        case GNO_V97_MODE_M4_UNIFIED_V97:
            enable_hier = 1U;
            enable_cw_chain = 1U;
            enable_ghost = 1U;
            break;
        case GNO_V97_MODE_M5_ADAPTIVE_CVAR:
            break;
        default:
            return -3;
    }

    uint32_t ewma_thresh_q16 = (ewma_thresh_pct * 65536U) / 100U;

    uint8_t issued_ring[GNO_V97_MAX_WINDOW];
    memset(issued_ring, 0, sizeof(issued_ring));
    uint32_t head = 0U;

    while (head < num_tasks) {
        uint64_t ts0 = now_ns();

        /* Hierarchical Global + Per-Warp Fault-Dispersion EWMA Gate */
        uint32_t warp_eff_chain[GNO_V97_NUM_WARPS];
        if (max_chain > 1U && ewma_thresh_pct > 0U) {
            uint32_t active_faulty_warps = 0U;
            uint32_t half_thresh = ewma_thresh_q16 >> 1;
            for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
                if (eng->warp_ewma_fault_q16[w] > half_thresh) {
                    active_faulty_warps++;
                }
            }
            if (enable_hier && active_faulty_warps >= 2U &&
                eng->global_ewma_fault_q16 > ewma_thresh_q16) {
                for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
                    warp_eff_chain[w] = 1U;
                }
                eng->stats.hier_global_escalations++;
            } else {
                for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
                    warp_eff_chain[w] = (eng->warp_ewma_fault_q16[w] > ewma_thresh_q16)
                                            ? 1U
                                            : max_chain;
                }
            }
        } else {
            for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
                warp_eff_chain[w] = max_chain;
            }
        }

        uint32_t rem = num_tasks - head;
        uint32_t scan_cap = (L > max_wave) ? L : max_wave;
        if (scan_cap > GNO_V97_MAX_WINDOW) scan_cap = GNO_V97_MAX_WINDOW;
        if (scan_cap > rem) scan_cap = rem;

        uint32_t wave_r[GNO_V97_NUM_WARPS] = {0, 0, 0, 0};
        uint32_t wave_w[GNO_V97_NUM_WARPS] = {0, 0, 0, 0};
        uint8_t  wave_warps = 0U;

        uint32_t unissued_r[GNO_V97_NUM_WARPS] = {0, 0, 0, 0};
        uint32_t unissued_w[GNO_V97_NUM_WARPS] = {0, 0, 0, 0};
        int has_unissued = 0;

        uint32_t chain_tasks[GNO_V97_MAX_WAVE][GNO_V97_MAX_CHAIN];
        uint32_t chain_lens[GNO_V97_MAX_WAVE];
        uint32_t chain_rmask[GNO_V97_MAX_WAVE];
        uint32_t chain_wmask[GNO_V97_MAX_WAVE];
        uint8_t  chain_wmap[GNO_V97_MAX_WAVE];
        uint32_t wave_len = 0U;

        for (uint32_t k = 0; k < scan_cap; ++k) {
            if (has_unissued && k >= L) break;
            uint32_t tidx = head + k;
            uint32_t slot = tidx & (GNO_V97_MAX_WINDOW - 1U);
            if (issued_ring[slot]) continue;

            const GnoV97Task* tk = &tasks[tidx];
            if (tk->prog_index >= num_progs) return -2;

            uint8_t wm = tk->warp_mask & 0x0FU;
            uint32_t r_mask = tk->read_row_mask;
            uint32_t w_mask = tk->write_row_mask;
            if (r_mask == 0U && w_mask == 0U) {
                const uint64_t* mf = &prog_mats[(size_t)tk->prog_index * GNO_V97_NROWS * GNO_V97_NROWS];
                gno_v97_compute_row_masks(mf, &r_mask, &w_mask);
            }

            int unissued_conf = 0;
            if (has_unissued) {
                unissued_conf = check_conflict(unissued_r, unissued_w, wm, r_mask, w_mask, mutant_id);
            }

            if (!unissued_conf) {
                int wave_conf = check_conflict(wave_r, wave_w, wm, r_mask, w_mask, mutant_id);
                if (!wave_conf) {
                    if (wave_len < max_wave) {
                        chain_tasks[wave_len][0] = tidx;
                        chain_lens[wave_len] = 1U;
                        chain_rmask[wave_len] = r_mask;
                        chain_wmask[wave_len] = w_mask;
                        chain_wmap[wave_len] = wm;
                        wave_len++;
                        issued_ring[slot] = 1U;
                        if (has_unissued) eng->stats.ooo_hoisted_tasks++;
                        if ((wave_warps & wm) != 0U) eng->stats.same_warp_row_coalesces++;
                        for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
                            if (wm & (1U << w)) {
                                wave_r[w] |= r_mask;
                                wave_w[w] |= w_mask;
                            }
                        }
                        wave_warps |= wm;
                        continue;
                    }
                } else if (popcount4(wm) == 1U && popcount32(w_mask) <= max_chain_dirty) {
                    int wid = 0;
                    for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
                        if (wm & (1U << w)) { wid = w; break; }
                    }
                    uint32_t eff_cap = warp_eff_chain[wid];
                    if (eff_cap <= 1U && max_chain > 1U &&
                        eng->warp_ewma_fault_q16[wid] > ewma_thresh_q16) {
                        eng->stats.warp_ewma_throttles++;
                    }
                    if (eff_cap > 1U) {
                        int match_c = -1;
                        int multi_conf = 0;
                        for (uint32_t ci = 0; ci < wave_len; ++ci) {
                            if ((chain_wmap[ci] & wm) == 0U) continue;
                            int c_conf = ((chain_wmask[ci] & r_mask) != 0U) ||
                                         ((chain_rmask[ci] & w_mask) != 0U) ||
                                         ((chain_wmask[ci] & w_mask) != 0U);
                            if (c_conf) {
                                if (match_c < 0) {
                                    match_c = (int)ci;
                                } else {
                                    multi_conf = 1;
                                    break;
                                }
                            }
                        }
                        if (!multi_conf && match_c >= 0 &&
                            chain_wmap[match_c] == wm &&
                            chain_lens[match_c] < eff_cap &&
                            popcount32(chain_wmask[match_c] | w_mask) <= max_chain_dirty) {
                            uint32_t cl = chain_lens[match_c];
                            chain_tasks[match_c][cl] = tidx;
                            chain_lens[match_c] = cl + 1U;
                            chain_rmask[match_c] |= r_mask;
                            chain_wmask[match_c] |= w_mask;
                            issued_ring[slot] = 1U;
                            wave_r[wid] |= r_mask;
                            wave_w[wid] |= w_mask;
                            continue;
                        }
                    }
                }
            }

            for (int w = 0; w < GNO_V97_NUM_WARPS; ++w) {
                if (wm & (1U << w)) {
                    unissued_r[w] |= r_mask;
                    unissued_w[w] |= w_mask;
                }
            }
            has_unissued = 1;
            if (L == 1U) break;
        }

        if (wave_len == 0U) {
            uint32_t slot = head & (GNO_V97_MAX_WINDOW - 1U);
            chain_tasks[0][0] = head;
            chain_lens[0] = 1U;
            chain_wmap[0] = tasks[head].warp_mask & 0x0FU;
            wave_len = 1U;
            issued_ring[slot] = 1U;
        }

        eng->stats.waves_executed++;
        eng->stats.sched_ns += (now_ns() - ts0);

        if (mutant_id == GNO_V97_MUTANT_IGNORE_DAG_RAW && wave_len >= 2U) {
            for (uint32_t a = 0U, b = wave_len - 1U; a < b; ++a, --b) {
                uint32_t tmp_len = chain_lens[a]; chain_lens[a] = chain_lens[b]; chain_lens[b] = tmp_len;
                uint8_t tmp_wm = chain_wmap[a]; chain_wmap[a] = chain_wmap[b]; chain_wmap[b] = tmp_wm;
                uint32_t tmp_arr[GNO_V97_MAX_CHAIN];
                memcpy(tmp_arr, chain_tasks[a], sizeof(tmp_arr));
                memcpy(chain_tasks[a], chain_tasks[b], sizeof(tmp_arr));
                memcpy(chain_tasks[b], tmp_arr, sizeof(tmp_arr));
            }
        }

        uint8_t done[GNO_V97_MAX_WAVE];
        memset(done, 0, wave_len);

        for (uint32_t ci = 0; ci < wave_len; ++ci) {
            if (done[ci]) continue;
            done[ci] = 1U;

            if (chain_lens[ci] >= 2U) {
                uint32_t clen = chain_lens[ci];
                const uint32_t* member_ptrs[GNO_V97_NUM_WARPS];
                uint8_t member_wmaps[GNO_V97_NUM_WARPS];
                uint32_t m_count = 1U;
                uint8_t merged_wm = chain_wmap[ci];
                member_ptrs[0] = chain_tasks[ci];
                member_wmaps[0] = chain_wmap[ci];
                eng->stats.tasks_executed += (uint64_t)clen;

                if (enable_cw_chain) {
                    for (uint32_t cj = ci + 1U; cj < wave_len; ++cj) {
                        if (done[cj] || chain_lens[cj] != clen) continue;
                        if ((chain_wmap[cj] & merged_wm) != 0U) continue;
                        int exact_match = 1;
                        for (uint32_t s = 0; s < clen; ++s) {
                            const GnoV97Task* ta = &tasks[chain_tasks[ci][s]];
                            const GnoV97Task* tb = &tasks[chain_tasks[cj][s]];
                            if (ta->prog_id != tb->prog_id ||
                                ta->prog_version != tb->prog_version ||
                                ta->steps != tb->steps) {
                                exact_match = 0;
                                break;
                            }
                        }
                        if (exact_match) {
                            done[cj] = 1U;
                            member_ptrs[m_count] = chain_tasks[cj];
                            member_wmaps[m_count] = chain_wmap[cj];
                            m_count++;
                            merged_wm |= chain_wmap[cj];
                            eng->stats.tasks_executed += (uint64_t)clen;
                            eng->stats.cross_warp_chain_fusions++;
                        }
                    }
                }

                execute_temporal_chain_multiwarp(
                    eng, state, prog_mats, tasks,
                    member_ptrs, member_wmaps, m_count, clen,
                    merged_wm, enable_ghost, mutant_id
                );
                continue;
            }

            /* Single-task item (with homogeneous cross-warp fusion) */
            const GnoV97Task* tk = &tasks[chain_tasks[ci][0]];
            eng->stats.tasks_executed++;
            uint8_t kwm = tk->warp_mask & 0x0FU;
            uint8_t merged_healthy = tk->fault_flag ? 0U : kwm;
            uint8_t merged_fault   = tk->fault_flag ? kwm : 0U;
            uint8_t merged_all     = kwm;

            for (uint32_t cj = ci + 1U; cj < wave_len; ++cj) {
                if (done[cj] || chain_lens[cj] != 1U) continue;
                const GnoV97Task* tj = &tasks[chain_tasks[cj][0]];
                uint8_t jwm = tj->warp_mask & 0x0FU;
                if (tj->prog_id == tk->prog_id &&
                    tj->prog_version == tk->prog_version &&
                    tj->steps == tk->steps &&
                    (jwm & merged_all) == 0U) {
                    done[cj] = 1U;
                    eng->stats.tasks_executed++;
                    eng->stats.homog_fusions++;
                    merged_all |= jwm;
                    if (tj->fault_flag) {
                        merged_fault |= jwm;
                    } else {
                        merged_healthy |= jwm;
                    }
                }
            }

            const uint64_t* mf = &prog_mats[(size_t)tk->prog_index * GNO_V97_NROWS * GNO_V97_NROWS];
            if (merged_healthy) {
                execute_single_task_warps(eng, state, tk, mf, merged_healthy, 0U, 1U, mutant_id);
                update_ewma_fault_warps(eng, merged_healthy, 0U);
            }
            if (merged_fault) {
                execute_single_task_warps(eng, state, tk, mf, merged_fault, 1U, 1U, mutant_id);
                update_ewma_fault_warps(eng, merged_fault, 1U);
            }
        }

        while (head < num_tasks && issued_ring[head & (GNO_V97_MAX_WINDOW - 1U)]) {
            issued_ring[head & (GNO_V97_MAX_WINDOW - 1U)] = 0U;
            head++;
        }
    }

    return 0;
}
