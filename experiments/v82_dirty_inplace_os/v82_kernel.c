#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v82.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V82_HAS_AVX512DQ 1
#else
#define GNO_V82_HAS_AVX512DQ 0
#endif

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t fnv1a_step(uint64_t h, uint64_t v) {
    return (h ^ v) * 0x100000001b3ULL;
}

typedef struct {
    uint32_t row_off[GNO_V82_DIM + 1U];
    uint16_t col_idx[GNO_V82_DIM * GNO_V82_DIM];
    uint64_t vals[GNO_V82_DIM * GNO_V82_DIM];
    uint32_t nnz;
} CsrMat32;

typedef struct {
    uint64_t M[GNO_V82_DIM * GNO_V82_DIM];
    uint64_t c[GNO_V82_DIM];
    CsrMat32 csr;
    int      use_dense;
} PowerEntryV82;

typedef struct {
    uint64_t      prog_hash;
    uint64_t      prog_id;
    uint64_t      prog_version;
    int           valid;
    uint32_t      num_steps;
    PowerEntryV82 pows[GNO_V82_POW_BITS]; /* P_0..P_4 */
    CsrMat32      step_csrs[GNO_V82_MAX_STEPS];
    uint64_t      step_biases[GNO_V82_MAX_STEPS][GNO_V82_DIM];
    uint32_t      nnz_steps_total;
    uint32_t      dirty_rows[GNO_V82_DIM];
    uint32_t      n_dirty;
} CachedPlanV82;

struct GnoV82Engine {
    uint64_t     *buf_a;
    uint64_t     *buf_b;
    uint64_t     *dirty_tmp;
    uint64_t     *ckpt_buf;
    CachedPlanV82 cache;
};

GnoV82Engine *gno_v82_engine_create(void) {
    GnoV82Engine *e = (GnoV82Engine *)calloc(1, sizeof(GnoV82Engine));
    if (!e) return NULL;
    size_t sb = (size_t)GNO_V82_DIM * GNO_V82_BATCH * sizeof(uint64_t);
    e->buf_a = (uint64_t *)malloc(sb);
    e->buf_b = (uint64_t *)malloc(sb);
    e->dirty_tmp = (uint64_t *)malloc(sb);
    e->ckpt_buf = (uint64_t *)malloc(sb);
    if (!e->buf_a || !e->buf_b || !e->dirty_tmp || !e->ckpt_buf) {
        free(e->buf_a); free(e->buf_b); free(e->dirty_tmp); free(e->ckpt_buf); free(e);
        return NULL;
    }
    return e;
}

void gno_v82_engine_destroy(GnoV82Engine *eng) {
    if (!eng) return;
    free(eng->buf_a);
    free(eng->buf_b);
    free(eng->dirty_tmp);
    free(eng->ckpt_buf);
    free(eng);
}

static uint64_t hash_program(const uint64_t *mats, const uint64_t *biases, uint32_t num_steps) {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = fnv1a_step(h, (uint64_t)num_steps);
    uint32_t mn = num_steps * GNO_V82_DIM * GNO_V82_DIM;
    for (uint32_t i = 0; i < mn; ++i) h = fnv1a_step(h, mats[i]);
    uint32_t bn = num_steps * GNO_V82_DIM;
    for (uint32_t i = 0; i < bn; ++i) h = fnv1a_step(h, biases[i]);
    return h;
}

static void dense_to_csr(const uint64_t *M, CsrMat32 *csr) {
    uint32_t pos = 0;
    for (uint32_t r = 0; r < GNO_V82_DIM; ++r) {
        csr->row_off[r] = pos;
        const uint64_t *row = M + (size_t)r * GNO_V82_DIM;
        for (uint32_t c = 0; c < GNO_V82_DIM; ++c) {
            if (row[c] != 0ULL) {
                csr->col_idx[pos] = (uint16_t)c;
                csr->vals[pos] = row[c];
                pos++;
            }
        }
    }
    csr->row_off[GNO_V82_DIM] = pos;
    csr->nnz = pos;
}

static void compose_pair(
    const uint64_t *Ma, const uint64_t *ca,
    const uint64_t *Mb, const uint64_t *cb,
    uint64_t *out_M, uint64_t *out_c
) {
    uint64_t tmp_M[GNO_V82_DIM * GNO_V82_DIM];
    uint64_t tmp_c[GNO_V82_DIM];
    memset(tmp_M, 0, sizeof(tmp_M));
    for (uint32_t i = 0; i < GNO_V82_DIM; ++i) {
        uint64_t acc_c = cb[i];
        const uint64_t *mb_row = Mb + (size_t)i * GNO_V82_DIM;
        uint64_t *drow = tmp_M + (size_t)i * GNO_V82_DIM;
        for (uint32_t k = 0; k < GNO_V82_DIM; ++k) {
            uint64_t a = mb_row[k];
            if (a == 0ULL) continue;
            acc_c += a * ca[k];
            const uint64_t *ma_row = Ma + (size_t)k * GNO_V82_DIM;
            for (uint32_t j = 0; j < GNO_V82_DIM; ++j) {
                drow[j] += a * ma_row[j];
            }
        }
        tmp_c[i] = acc_c;
    }
    memcpy(out_M, tmp_M, sizeof(tmp_M));
    memcpy(out_c, tmp_c, sizeof(tmp_c));
}

static void finalize_power_entry(PowerEntryV82 *pe) {
    dense_to_csr(pe->M, &pe->csr);
    pe->use_dense = (pe->csr.nnz >= 768U) ? 1 : 0;
}

static void compile_plan_v82(
    const uint64_t *mats, const uint64_t *biases, uint32_t num_steps,
    uint64_t phash, uint64_t prog_id, uint64_t prog_version, CachedPlanV82 *pl
) {
    pl->prog_hash = phash;
    pl->prog_id = prog_id;
    pl->prog_version = prog_version;
    pl->valid = 1;
    pl->num_steps = num_steps;
    pl->nnz_steps_total = 0;

    for (uint32_t s = 0; s < num_steps; ++s) {
        dense_to_csr(mats + (size_t)s * GNO_V82_DIM * GNO_V82_DIM, &pl->step_csrs[s]);
        memcpy(pl->step_biases[s], biases + (size_t)s * GNO_V82_DIM, GNO_V82_DIM * sizeof(uint64_t));
        pl->nnz_steps_total += pl->step_csrs[s].nnz;
    }

    memcpy(pl->pows[0].M, mats, sizeof(pl->pows[0].M));
    memcpy(pl->pows[0].c, biases, sizeof(pl->pows[0].c));
    for (uint32_t s = 1; s < num_steps; ++s) {
        compose_pair(pl->pows[0].M, pl->pows[0].c,
                     mats + (size_t)s * GNO_V82_DIM * GNO_V82_DIM,
                     biases + (size_t)s * GNO_V82_DIM,
                     pl->pows[0].M, pl->pows[0].c);
    }
    finalize_power_entry(&pl->pows[0]);

    for (uint32_t k = 1; k < GNO_V82_POW_BITS; ++k) {
        compose_pair(pl->pows[k - 1U].M, pl->pows[k - 1U].c,
                     pl->pows[k - 1U].M, pl->pows[k - 1U].c,
                     pl->pows[k].M, pl->pows[k].c);
        finalize_power_entry(&pl->pows[k]);
    }

    /* Dirty row mask: union of non-identity rows across P_0 (identical support for all powers) */
    pl->n_dirty = 0;
    for (uint32_t r = 0; r < GNO_V82_DIM; ++r) {
        uint32_t s = pl->pows[0].csr.row_off[r], e = pl->pows[0].csr.row_off[r + 1U];
        int is_id = (pl->pows[0].c[r] == 0ULL && (e - s) == 1U &&
                     pl->pows[0].csr.col_idx[s] == r && pl->pows[0].csr.vals[s] == 1ULL);
        if (!is_id) pl->dirty_rows[pl->n_dirty++] = r;
    }
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#endif
static void apply_dense_scalar_soa(const uint64_t *src, uint64_t *dst, const uint64_t *M, const uint64_t *c) {
    for (uint32_t r = 0; r < GNO_V82_DIM; ++r) {
        const uint64_t *mrow = M + (size_t)r * GNO_V82_DIM;
        uint64_t *drow = dst + (size_t)r * GNO_V82_BATCH;
        uint64_t bias = c[r];
        for (uint32_t b = 0; b < GNO_V82_BATCH; ++b) {
            uint64_t acc = bias;
            for (uint32_t k = 0; k < GNO_V82_DIM; ++k) acc += mrow[k] * src[(size_t)k * GNO_V82_BATCH + b];
            drow[b] = acc;
        }
    }
}

static void apply_dense_avx512_soa(const uint64_t *src, uint64_t *dst, const uint64_t *M, const uint64_t *c, int32_t mutant_id) {
#if GNO_V82_HAS_AVX512DQ
    for (uint32_t r = 0; r < GNO_V82_DIM; ++r) {
        const uint64_t *mrow = M + (size_t)r * GNO_V82_DIM;
        uint64_t *drow = dst + (size_t)r * GNO_V82_BATCH;
        __m512i vbias = _mm512_set1_epi64((long long)c[r]);
        for (uint32_t b = 0; b < GNO_V82_BATCH; b += 8U) {
            __m512i acc = vbias;
            for (uint32_t k = 0; k < GNO_V82_DIM; ++k) {
                __m512i vm = _mm512_set1_epi64((long long)mrow[k]);
                __m512i vx = _mm512_loadu_si512((const void *)(src + (size_t)k * GNO_V82_BATCH + b));
                acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vm, vx));
            }
            _mm512_storeu_si512((void *)(drow + b), acc);
        }
    }
#else
    apply_dense_scalar_soa(src, dst, M, c);
#endif
    if (mutant_id == GNO_V82_MUTANT_BAD_SIMD_LANE) dst[7] ^= 1ULL;
}

static void apply_csr_avx512_soa_full(const uint64_t *src, uint64_t *dst, const CsrMat32 *csr, const uint64_t *c, int32_t mutant_id) {
#if GNO_V82_HAS_AVX512DQ
    for (uint32_t r = 0; r < GNO_V82_DIM; ++r) {
        uint32_t s = csr->row_off[r], e = csr->row_off[r + 1U];
        uint64_t *drow = dst + (size_t)r * GNO_V82_BATCH;
        __m512i vbias = _mm512_set1_epi64((long long)c[r]);
        for (uint32_t b = 0; b < GNO_V82_BATCH; b += 8U) {
            __m512i acc = vbias;
            for (uint32_t p = s; p < e; ++p) {
                __m512i vm = _mm512_set1_epi64((long long)csr->vals[p]);
                __m512i vx = _mm512_loadu_si512((const void *)(src + (size_t)csr->col_idx[p] * GNO_V82_BATCH + b));
                acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vm, vx));
            }
            _mm512_storeu_si512((void *)(drow + b), acc);
        }
    }
#else
    for (uint32_t r = 0; r < GNO_V82_DIM; ++r) {
        uint32_t s = csr->row_off[r], e = csr->row_off[r + 1U];
        uint64_t *drow = dst + (size_t)r * GNO_V82_BATCH;
        uint64_t bias = c[r];
        for (uint32_t b = 0; b < GNO_V82_BATCH; ++b) {
            uint64_t acc = bias;
            for (uint32_t p = s; p < e; ++p) acc += csr->vals[p] * src[(size_t)csr->col_idx[p] * GNO_V82_BATCH + b];
            drow[b] = acc;
        }
    }
#endif
    if (mutant_id == GNO_V82_MUTANT_BAD_SIMD_LANE) dst[7] ^= 1ULL;
}

/*
 * v8.2 Dirty-Row-Only Partial In-Place Update:
 *   Reads ONLY the CSR columns referenced by dirty_rows[], writes results into
 *   compact dirty_tmp[n_dirty][128] (eliminating WAR hazards), then commits
 *   ONLY dirty_rows[] back into live. Zero reads/writes on (32 - n_dirty) identity rows!
 */
static void apply_csr_avx512_dirty_inplace(
    uint64_t *live, uint64_t *dirty_tmp,
    const CsrMat32 *csr, const uint64_t *c,
    const uint32_t *dirty_rows, uint32_t n_dirty,
    int32_t mutant_id
) {
    for (uint32_t idx = 0; idx < n_dirty; ++idx) {
        uint32_t r = dirty_rows[idx];
        uint32_t s = csr->row_off[r], e = csr->row_off[r + 1U];
        uint64_t *drow = (mutant_id == GNO_V82_MUTANT_INPLACE_WAR_HAZARD)
                             ? (live + (size_t)r * GNO_V82_BATCH)
                             : (dirty_tmp + (size_t)idx * GNO_V82_BATCH);
#if GNO_V82_HAS_AVX512DQ
        __m512i vbias = _mm512_set1_epi64((long long)c[r]);
        for (uint32_t b = 0; b < GNO_V82_BATCH; b += 8U) {
            __m512i acc = vbias;
            for (uint32_t p = s; p < e; ++p) {
                __m512i vm = _mm512_set1_epi64((long long)csr->vals[p]);
                __m512i vx = _mm512_loadu_si512((const void *)(live + (size_t)csr->col_idx[p] * GNO_V82_BATCH + b));
                acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vm, vx));
            }
            _mm512_storeu_si512((void *)(drow + b), acc);
        }
#else
        uint64_t bias = c[r];
        for (uint32_t b = 0; b < GNO_V82_BATCH; ++b) {
            uint64_t acc = bias;
            for (uint32_t p = s; p < e; ++p) acc += csr->vals[p] * live[(size_t)csr->col_idx[p] * GNO_V82_BATCH + b];
            drow[b] = acc;
        }
#endif
    }
    if (mutant_id != GNO_V82_MUTANT_INPLACE_WAR_HAZARD) {
        for (uint32_t idx = 0; idx < n_dirty; ++idx) {
            uint32_t r = dirty_rows[idx];
            memcpy(live + (size_t)r * GNO_V82_BATCH,
                   dirty_tmp + (size_t)idx * GNO_V82_BATCH,
                   GNO_V82_BATCH * sizeof(uint64_t));
        }
    }
    if (mutant_id == GNO_V82_MUTANT_BAD_SIMD_LANE && n_dirty > 0U) {
        live[(size_t)dirty_rows[0] * GNO_V82_BATCH + 7U] ^= 1ULL;
    }
}

static inline void apply_power_entry_mode(
    const CachedPlanV82 *pl, const PowerEntryV82 *pe,
    uint64_t **live, uint64_t **alt, uint64_t *dirty_tmp,
    int use_dirty_inplace, uint64_t *rows_written, uint64_t *nnz_exec, int32_t mutant_id
) {
    if (pe->use_dense) {
        apply_dense_avx512_soa(*live, *alt, pe->M, pe->c, mutant_id);
        uint64_t *sw = *live; *live = *alt; *alt = sw;
        *rows_written += GNO_V82_DIM;
        *nnz_exec += GNO_V82_DIM * GNO_V82_DIM;
    } else if (use_dirty_inplace && pl->n_dirty < GNO_V82_DIM) {
        apply_csr_avx512_dirty_inplace(*live, dirty_tmp, &pe->csr, pe->c, pl->dirty_rows, pl->n_dirty, mutant_id);
        *rows_written += pl->n_dirty;
        /* Count only dirty-row NNZ (identity rows skipped!) */
        uint64_t d_nnz = 0;
        for (uint32_t i = 0; i < pl->n_dirty; ++i) {
            uint32_t r = pl->dirty_rows[i];
            d_nnz += (pe->csr.row_off[r + 1U] - pe->csr.row_off[r]);
        }
        *nnz_exec += d_nnz;
    } else {
        apply_csr_avx512_soa_full(*live, *alt, &pe->csr, pe->c, mutant_id);
        uint64_t *sw = *live; *live = *alt; *alt = sw;
        *rows_written += GNO_V82_DIM;
        *nnz_exec += pe->csr.nnz;
    }
}

static inline void exec_one_planned_tick_mode(
    const CachedPlanV82 *pl, uint64_t **live, uint64_t **alt, uint64_t *dirty_tmp,
    int use_dirty_inplace, uint64_t *rows_written, uint64_t *nnz_exec, int32_t mutant_id
) {
    if (pl->pows[0].csr.nnz >= 768U && pl->nnz_steps_total >= 768U) {
        apply_dense_avx512_soa(*live, *alt, pl->pows[0].M, pl->pows[0].c, mutant_id);
        uint64_t *sw = *live; *live = *alt; *alt = sw;
        *rows_written += GNO_V82_DIM;
        *nnz_exec += GNO_V82_DIM * GNO_V82_DIM;
    } else if (pl->pows[0].csr.nnz <= pl->nnz_steps_total) {
        apply_power_entry_mode(pl, &pl->pows[0], live, alt, dirty_tmp, use_dirty_inplace, rows_written, nnz_exec, mutant_id);
    } else {
        for (uint32_t s = 0; s < pl->num_steps; ++s) {
            apply_csr_avx512_soa_full(*live, *alt, &pl->step_csrs[s], pl->step_biases[s], mutant_id);
            uint64_t *sw = *live; *live = *alt; *alt = sw;
            *rows_written += GNO_V82_DIM;
        }
        *nnz_exec += pl->nnz_steps_total;
    }
}

static void apply_dyadic_segment_mode(
    const CachedPlanV82 *pl, uint32_t seg, uint64_t **live, uint64_t **alt, uint64_t *dirty_tmp,
    int use_dirty_inplace, uint64_t *rows_written, uint64_t *nnz_exec, int32_t mutant_id
) {
    uint32_t rem = seg;
    while (rem >= (1U << (GNO_V82_POW_BITS - 1U))) {
        apply_power_entry_mode(pl, &pl->pows[GNO_V82_POW_BITS - 1U], live, alt, dirty_tmp, use_dirty_inplace, rows_written, nnz_exec, mutant_id);
        rem -= (1U << (GNO_V82_POW_BITS - 1U));
    }
    for (uint32_t k = 0; k < GNO_V82_POW_BITS - 1U; ++k) {
        if (rem & (1U << k)) {
            if (k == 0U) {
                exec_one_planned_tick_mode(pl, live, alt, dirty_tmp, use_dirty_inplace, rows_written, nnz_exec, mutant_id);
            } else {
                apply_power_entry_mode(pl, &pl->pows[k], live, alt, dirty_tmp, use_dirty_inplace, rows_written, nnz_exec, mutant_id);
            }
        }
    }
}

static uint64_t hash_soa(const uint64_t *soa) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < GNO_V82_DIM * GNO_V82_BATCH; ++i) h = fnv1a_step(h, soa[i]);
    return h;
}

int gno_v82_run_epoch(
    GnoV82Engine *eng,
    uint64_t prog_id,
    uint64_t prog_version,
    const uint64_t *init_soa,
    const uint64_t *mats,
    const uint64_t *biases,
    uint32_t num_steps,
    uint32_t num_ticks,
    const uint8_t *tick_faults,
    int32_t mode,
    int32_t mutant_id,
    GnoV82Stats *out_stats
) {
    if (!eng || !init_soa || !mats || !biases || !tick_faults || !out_stats ||
        num_steps == 0U || num_steps > GNO_V82_MAX_STEPS ||
        num_ticks == 0U || num_ticks > GNO_V82_MAX_TICKS) {
        return -1;
    }
    memset(out_stats, 0, sizeof(*out_stats));

    static const uint32_t FAULT_CTXS[4] = {3U, 19U, 64U, 111U};
    size_t state_bytes = (size_t)GNO_V82_DIM * GNO_V82_BATCH * sizeof(uint64_t);
    memcpy(eng->buf_a, init_soa, state_bytes);
    uint64_t *live = eng->buf_a;
    uint64_t *alt  = eng->buf_b;

    double plan_us = 0.0;
    uint64_t ckpt_total = 0;
    uint64_t rows_written = 0;
    uint64_t nnz_total = 0;
    uint32_t plans_compiled = 0;
    uint32_t faults_rb = 0;
    uint32_t n_dirty_out = GNO_V82_DIM;

    double t_start = now_us();

    if (mode == GNO_V82_MODE_REF_DENSE) {
        for (uint32_t t = 0; t < num_ticks; ++t) {
            memcpy(eng->ckpt_buf, live, state_bytes);
            ckpt_total += state_bytes;
            for (uint32_t s = 0; s < num_steps; ++s) {
                apply_dense_scalar_soa(live, alt, mats + (size_t)s * GNO_V82_DIM * GNO_V82_DIM, biases + (size_t)s * GNO_V82_DIM);
                uint64_t *sw = live; live = alt; alt = sw;
                rows_written += GNO_V82_DIM;
                nnz_total += GNO_V82_DIM * GNO_V82_DIM;
            }
            if (tick_faults[t]) {
                faults_rb += 4U;
                for (uint32_t f = 0; f < 4U; ++f) {
                    uint32_t b = FAULT_CTXS[f];
                    for (uint32_t r = 0; r < GNO_V82_DIM; ++r) {
                        live[(size_t)r * GNO_V82_BATCH + b] = eng->ckpt_buf[(size_t)r * GNO_V82_BATCH + b];
                    }
                }
            }
        }
    } else {
        double p0 = now_us();
        if (mode == GNO_V82_MODE_V81_HASH_DYADIC) {
            uint64_t phash = hash_program(mats, biases, num_steps);
            int hit = (eng->cache.valid && eng->cache.prog_hash == phash);
            if (!hit) {
                compile_plan_v82(mats, biases, num_steps, phash, prog_id, prog_version, &eng->cache);
                plans_compiled = 1;
            }
        } else {
            /* Modes 2 & 3: O(1) immutable program handle + version cache lookup! */
            int ver_match = (eng->cache.prog_version == prog_version || mutant_id == GNO_V82_MUTANT_STALE_HANDLE_VERSION);
            int hit = (eng->cache.valid && eng->cache.prog_id == prog_id && ver_match);
            if (!hit) {
                compile_plan_v82(mats, biases, num_steps, 0ULL, prog_id, prog_version, &eng->cache);
                plans_compiled = 1;
            }
        }
        plan_us += (now_us() - p0);

        const CachedPlanV82 *pl = &eng->cache;
        n_dirty_out = pl->n_dirty;
        int use_dirty_inplace = (mode == GNO_V82_MODE_V82_DIRTY_INPL) ? 1 : 0;

        uint32_t t = 0;
        while (t < num_ticks) {
            if (tick_faults[t]) {
                for (uint32_t i = 0; i < pl->n_dirty; ++i) {
                    memcpy(eng->ckpt_buf + (size_t)i * GNO_V82_BATCH,
                           live + (size_t)pl->dirty_rows[i] * GNO_V82_BATCH,
                           GNO_V82_BATCH * sizeof(uint64_t));
                }
                ckpt_total += sizeof(uint32_t) + (size_t)pl->n_dirty * GNO_V82_BATCH * sizeof(uint64_t);
                exec_one_planned_tick_mode(pl, &live, &alt, eng->dirty_tmp, use_dirty_inplace, &rows_written, &nnz_total, mutant_id);
                faults_rb += 4U;
                if (mutant_id != GNO_V82_MUTANT_SKIP_FAULT_ROLLBACK) {
                    for (uint32_t f = 0; f < 4U; ++f) {
                        uint32_t b = FAULT_CTXS[f];
                        for (uint32_t i = 0; i < pl->n_dirty; ++i) {
                            live[(size_t)pl->dirty_rows[i] * GNO_V82_BATCH + b] = eng->ckpt_buf[(size_t)i * GNO_V82_BATCH + b];
                        }
                    }
                }
                t++;
            } else {
                uint32_t seg = 0;
                while (t + seg < num_ticks && !tick_faults[t + seg]) seg++;
                apply_dyadic_segment_mode(pl, seg, &live, &alt, eng->dirty_tmp, use_dirty_inplace, &rows_written, &nnz_total, mutant_id);
                t += seg;
            }
        }
    }

    double t_end = now_us();
    out_stats->plan_us = plan_us;
    out_stats->total_us = t_end - t_start;
    out_stats->exec_us = out_stats->total_us - plan_us;
    out_stats->ckpt_bytes_total = ckpt_total;
    out_stats->state_rows_written = rows_written;
    out_stats->nnz_exec_total = nnz_total;
    out_stats->plans_compiled = plans_compiled;
    out_stats->n_dirty_rows = n_dirty_out;
    out_stats->heap_allocs = 0;
    out_stats->faults_rolled_back = faults_rb;
    out_stats->used_avx512 = (mode == GNO_V82_MODE_REF_DENSE) ? 0U : GNO_V82_HAS_AVX512DQ;
    out_stats->state_hash = hash_soa(live);
    return 0;
}
