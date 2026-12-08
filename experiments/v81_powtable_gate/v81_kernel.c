#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v81.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V81_HAS_AVX512DQ 1
#else
#define GNO_V81_HAS_AVX512DQ 0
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
    uint32_t row_off[GNO_V81_DIM + 1U];
    uint16_t col_idx[GNO_V81_DIM * GNO_V81_DIM];
    uint64_t vals[GNO_V81_DIM * GNO_V81_DIM];
    uint32_t nnz;
} CsrMat32;

typedef struct {
    uint64_t M[GNO_V81_DIM * GNO_V81_DIM];
    uint64_t c[GNO_V81_DIM];
    CsrMat32 csr;
    int      use_dense;
    uint32_t eff_nnz;
} PowerEntry;

typedef struct {
    uint64_t   prog_hash;
    int        valid;
    uint32_t   num_steps;
    PowerEntry pows[GNO_V81_POW_BITS]; /* P_0 = M^1, P_1 = M^2, P_2 = M^4, P_3 = M^8, P_4 = M^16 */
    CsrMat32   step_csrs[GNO_V81_MAX_STEPS];
    uint64_t   step_biases[GNO_V81_MAX_STEPS][GNO_V81_DIM];
    uint32_t   nnz_steps_total;
    uint32_t   tick_eff_nnz;
    uint32_t   dirty_rows[GNO_V81_DIM];
    uint32_t   n_dirty;
} CachedPlanV81;

struct GnoV81Engine {
    uint64_t     *buf_a;
    uint64_t     *buf_b;
    uint64_t     *ckpt_buf;
    CachedPlanV81 cache;
};

GnoV81Engine *gno_v81_engine_create(void) {
    GnoV81Engine *e = (GnoV81Engine *)calloc(1, sizeof(GnoV81Engine));
    if (!e) return NULL;
    size_t sb = (size_t)GNO_V81_DIM * GNO_V81_BATCH * sizeof(uint64_t);
    e->buf_a = (uint64_t *)malloc(sb);
    e->buf_b = (uint64_t *)malloc(sb);
    e->ckpt_buf = (uint64_t *)malloc(sb);
    if (!e->buf_a || !e->buf_b || !e->ckpt_buf) {
        free(e->buf_a); free(e->buf_b); free(e->ckpt_buf); free(e);
        return NULL;
    }
    return e;
}

void gno_v81_engine_destroy(GnoV81Engine *eng) {
    if (!eng) return;
    free(eng->buf_a);
    free(eng->buf_b);
    free(eng->ckpt_buf);
    free(eng);
}

static uint64_t hash_program(const uint64_t *mats, const uint64_t *biases, uint32_t num_steps) {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = fnv1a_step(h, (uint64_t)num_steps);
    uint32_t mn = num_steps * GNO_V81_DIM * GNO_V81_DIM;
    for (uint32_t i = 0; i < mn; ++i) h = fnv1a_step(h, mats[i]);
    uint32_t bn = num_steps * GNO_V81_DIM;
    for (uint32_t i = 0; i < bn; ++i) h = fnv1a_step(h, biases[i]);
    return h;
}

static void dense_to_csr(const uint64_t *M, CsrMat32 *csr) {
    uint32_t pos = 0;
    for (uint32_t r = 0; r < GNO_V81_DIM; ++r) {
        csr->row_off[r] = pos;
        const uint64_t *row = M + (size_t)r * GNO_V81_DIM;
        for (uint32_t c = 0; c < GNO_V81_DIM; ++c) {
            if (row[c] != 0ULL) {
                csr->col_idx[pos] = (uint16_t)c;
                csr->vals[pos] = row[c];
                pos++;
            }
        }
    }
    csr->row_off[GNO_V81_DIM] = pos;
    csr->nnz = pos;
}

/* Exact 64-bit modular affine composition: (Mb, cb) o (Ma, ca) */
static void compose_pair(
    const uint64_t *Ma, const uint64_t *ca,
    const uint64_t *Mb, const uint64_t *cb,
    uint64_t *out_M, uint64_t *out_c
) {
    uint64_t tmp_M[GNO_V81_DIM * GNO_V81_DIM];
    uint64_t tmp_c[GNO_V81_DIM];
    memset(tmp_M, 0, sizeof(tmp_M));
    for (uint32_t i = 0; i < GNO_V81_DIM; ++i) {
        uint64_t acc_c = cb[i];
        const uint64_t *mb_row = Mb + (size_t)i * GNO_V81_DIM;
        uint64_t *drow = tmp_M + (size_t)i * GNO_V81_DIM;
        for (uint32_t k = 0; k < GNO_V81_DIM; ++k) {
            uint64_t a = mb_row[k];
            if (a == 0ULL) continue;
            acc_c += a * ca[k];
            const uint64_t *ma_row = Ma + (size_t)k * GNO_V81_DIM;
            for (uint32_t j = 0; j < GNO_V81_DIM; ++j) {
                drow[j] += a * ma_row[j];
            }
        }
        tmp_c[i] = acc_c;
    }
    memcpy(out_M, tmp_M, sizeof(tmp_M));
    memcpy(out_c, tmp_c, sizeof(tmp_c));
}

static void affine_power_runtime(
    const uint64_t *M, const uint64_t *c, uint32_t exp_L,
    uint64_t *out_M, uint64_t *out_c, uint32_t *matmul_count
) {
    memset(out_M, 0, (size_t)GNO_V81_DIM * GNO_V81_DIM * sizeof(uint64_t));
    memset(out_c, 0, (size_t)GNO_V81_DIM * sizeof(uint64_t));
    for (uint32_t r = 0; r < GNO_V81_DIM; ++r) out_M[r * GNO_V81_DIM + r] = 1ULL;

    uint64_t base_M[GNO_V81_DIM * GNO_V81_DIM];
    uint64_t base_c[GNO_V81_DIM];
    memcpy(base_M, M, sizeof(base_M));
    memcpy(base_c, c, sizeof(base_c));

    uint32_t e = exp_L;
    while (e > 0U) {
        if (e & 1U) {
            compose_pair(out_M, out_c, base_M, base_c, out_M, out_c);
            (*matmul_count)++;
        }
        e >>= 1U;
        if (e > 0U) {
            compose_pair(base_M, base_c, base_M, base_c, base_M, base_c);
            (*matmul_count)++;
        }
    }
}

static void finalize_power_entry(PowerEntry *pe) {
    dense_to_csr(pe->M, &pe->csr);
    if (pe->csr.nnz >= 768U) {
        pe->use_dense = 1;
        pe->eff_nnz = GNO_V81_DIM * GNO_V81_DIM;
    } else {
        pe->use_dense = 0;
        pe->eff_nnz = pe->csr.nnz;
    }
}

static void compile_plan_v81(
    const uint64_t *mats, const uint64_t *biases, uint32_t num_steps, uint64_t phash, CachedPlanV81 *pl
) {
    pl->prog_hash = phash;
    pl->valid = 1;
    pl->num_steps = num_steps;
    pl->nnz_steps_total = 0;

    for (uint32_t s = 0; s < num_steps; ++s) {
        dense_to_csr(mats + (size_t)s * GNO_V81_DIM * GNO_V81_DIM, &pl->step_csrs[s]);
        memcpy(pl->step_biases[s], biases + (size_t)s * GNO_V81_DIM, GNO_V81_DIM * sizeof(uint64_t));
        pl->nnz_steps_total += pl->step_csrs[s].nnz;
    }

    /* P_0 = (M_tick, c_tick) = composed 1-tick operator */
    memcpy(pl->pows[0].M, mats, sizeof(pl->pows[0].M));
    memcpy(pl->pows[0].c, biases, sizeof(pl->pows[0].c));
    for (uint32_t s = 1; s < num_steps; ++s) {
        compose_pair(pl->pows[0].M, pl->pows[0].c,
                     mats + (size_t)s * GNO_V81_DIM * GNO_V81_DIM,
                     biases + (size_t)s * GNO_V81_DIM,
                     pl->pows[0].M, pl->pows[0].c);
    }
    finalize_power_entry(&pl->pows[0]);

    /* Precompute cached dyadic power table: P_k = P_{k-1} o P_{k-1} for k=1..4 (2^1..2^4) */
    for (uint32_t k = 1; k < GNO_V81_POW_BITS; ++k) {
        compose_pair(pl->pows[k - 1U].M, pl->pows[k - 1U].c,
                     pl->pows[k - 1U].M, pl->pows[k - 1U].c,
                     pl->pows[k].M, pl->pows[k].c);
        finalize_power_entry(&pl->pows[k]);
    }

    /* Effective 1-tick cost (fill-in gate between composed P_0 and per-step CSR) */
    if (pl->pows[0].csr.nnz >= 768U && pl->nnz_steps_total >= 768U) {
        pl->tick_eff_nnz = GNO_V81_DIM * GNO_V81_DIM;
    } else if (pl->pows[0].csr.nnz <= pl->nnz_steps_total) {
        pl->tick_eff_nnz = pl->pows[0].csr.nnz;
    } else {
        pl->tick_eff_nnz = pl->nnz_steps_total;
    }

    pl->n_dirty = 0;
    for (uint32_t r = 0; r < GNO_V81_DIM; ++r) {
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
    for (uint32_t r = 0; r < GNO_V81_DIM; ++r) {
        const uint64_t *mrow = M + (size_t)r * GNO_V81_DIM;
        uint64_t *drow = dst + (size_t)r * GNO_V81_BATCH;
        uint64_t bias = c[r];
        for (uint32_t b = 0; b < GNO_V81_BATCH; ++b) {
            uint64_t acc = bias;
            for (uint32_t k = 0; k < GNO_V81_DIM; ++k) acc += mrow[k] * src[(size_t)k * GNO_V81_BATCH + b];
            drow[b] = acc;
        }
    }
}

static void apply_dense_avx512_soa(const uint64_t *src, uint64_t *dst, const uint64_t *M, const uint64_t *c, int32_t mutant_id) {
#if GNO_V81_HAS_AVX512DQ
    for (uint32_t r = 0; r < GNO_V81_DIM; ++r) {
        const uint64_t *mrow = M + (size_t)r * GNO_V81_DIM;
        uint64_t *drow = dst + (size_t)r * GNO_V81_BATCH;
        __m512i vbias = _mm512_set1_epi64((long long)c[r]);
        for (uint32_t b = 0; b < GNO_V81_BATCH; b += 8U) {
            __m512i acc = vbias;
            for (uint32_t k = 0; k < GNO_V81_DIM; ++k) {
                __m512i vm = _mm512_set1_epi64((long long)mrow[k]);
                __m512i vx = _mm512_loadu_si512((const void *)(src + (size_t)k * GNO_V81_BATCH + b));
                acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vm, vx));
            }
            _mm512_storeu_si512((void *)(drow + b), acc);
        }
    }
#else
    apply_dense_scalar_soa(src, dst, M, c);
#endif
    if (mutant_id == GNO_V81_MUTANT_BAD_SIMD_LANE) dst[7] ^= 1ULL;
}

static void apply_csr_avx512_soa(const uint64_t *src, uint64_t *dst, const CsrMat32 *csr, const uint64_t *c, int32_t mutant_id) {
#if GNO_V81_HAS_AVX512DQ
    for (uint32_t r = 0; r < GNO_V81_DIM; ++r) {
        uint32_t s = csr->row_off[r], e = csr->row_off[r + 1U];
        uint64_t *drow = dst + (size_t)r * GNO_V81_BATCH;
        __m512i vbias = _mm512_set1_epi64((long long)c[r]);
        for (uint32_t b = 0; b < GNO_V81_BATCH; b += 8U) {
            __m512i acc = vbias;
            for (uint32_t p = s; p < e; ++p) {
                __m512i vm = _mm512_set1_epi64((long long)csr->vals[p]);
                __m512i vx = _mm512_loadu_si512((const void *)(src + (size_t)csr->col_idx[p] * GNO_V81_BATCH + b));
                acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vm, vx));
            }
            _mm512_storeu_si512((void *)(drow + b), acc);
        }
    }
#else
    for (uint32_t r = 0; r < GNO_V81_DIM; ++r) {
        uint32_t s = csr->row_off[r], e = csr->row_off[r + 1U];
        uint64_t *drow = dst + (size_t)r * GNO_V81_BATCH;
        uint64_t bias = c[r];
        for (uint32_t b = 0; b < GNO_V81_BATCH; ++b) {
            uint64_t acc = bias;
            for (uint32_t p = s; p < e; ++p) acc += csr->vals[p] * src[(size_t)csr->col_idx[p] * GNO_V81_BATCH + b];
            drow[b] = acc;
        }
    }
#endif
    if (mutant_id == GNO_V81_MUTANT_BAD_SIMD_LANE) dst[7] ^= 1ULL;
}

static inline void apply_power_entry(
    const PowerEntry *pe, uint64_t **live, uint64_t **alt,
    uint64_t *nnz_exec, int32_t mutant_id
) {
    if (pe->use_dense) {
        apply_dense_avx512_soa(*live, *alt, pe->M, pe->c, mutant_id);
        *nnz_exec += GNO_V81_DIM * GNO_V81_DIM;
    } else {
        apply_csr_avx512_soa(*live, *alt, &pe->csr, pe->c, mutant_id);
        *nnz_exec += pe->csr.nnz;
    }
    uint64_t *sw = *live; *live = *alt; *alt = sw;
}

static inline void exec_one_planned_tick(
    const CachedPlanV81 *pl, uint64_t **live, uint64_t **alt,
    uint64_t *nnz_exec, int32_t mutant_id
) {
    if (pl->pows[0].csr.nnz >= 768U && pl->nnz_steps_total >= 768U) {
        apply_dense_avx512_soa(*live, *alt, pl->pows[0].M, pl->pows[0].c, mutant_id);
        uint64_t *sw = *live; *live = *alt; *alt = sw;
        *nnz_exec += GNO_V81_DIM * GNO_V81_DIM;
    } else if (pl->pows[0].csr.nnz <= pl->nnz_steps_total) {
        apply_csr_avx512_soa(*live, *alt, &pl->pows[0].csr, pl->pows[0].c, mutant_id);
        uint64_t *sw = *live; *live = *alt; *alt = sw;
        *nnz_exec += pl->pows[0].csr.nnz;
    } else {
        for (uint32_t s = 0; s < pl->num_steps; ++s) {
            apply_csr_avx512_soa(*live, *alt, &pl->step_csrs[s], pl->step_biases[s], mutant_id);
            uint64_t *sw = *live; *live = *alt; *alt = sw;
        }
        *nnz_exec += pl->nnz_steps_total;
    }
}

static uint64_t estimate_dyadic_nnz(const CachedPlanV81 *pl, uint32_t seg) {
    uint64_t cost = 0;
    uint32_t rem = seg;
    while (rem >= (1U << (GNO_V81_POW_BITS - 1U))) {
        cost += pl->pows[GNO_V81_POW_BITS - 1U].eff_nnz;
        rem -= (1U << (GNO_V81_POW_BITS - 1U));
    }
    for (uint32_t k = 0; k < GNO_V81_POW_BITS - 1U; ++k) {
        if (rem & (1U << k)) {
            cost += (k == 0U) ? pl->tick_eff_nnz : pl->pows[k].eff_nnz;
        }
    }
    return cost;
}

static void apply_dyadic_segment(
    const CachedPlanV81 *pl, uint32_t seg, uint64_t **live, uint64_t **alt,
    uint64_t *nnz_exec, int32_t mutant_id
) {
    uint32_t rem = seg;
    if (mutant_id == GNO_V81_MUTANT_DROP_DYADIC_BIT && rem > 1U) {
        rem &= (rem - 1U); /* drop lowest set bit */
        if (rem == 0U) rem = seg - 1U;
    }
    while (rem >= (1U << (GNO_V81_POW_BITS - 1U))) {
        apply_power_entry(&pl->pows[GNO_V81_POW_BITS - 1U], live, alt, nnz_exec, mutant_id);
        rem -= (1U << (GNO_V81_POW_BITS - 1U));
    }
    for (uint32_t k = 0; k < GNO_V81_POW_BITS - 1U; ++k) {
        if (rem & (1U << k)) {
            if (k == 0U) {
                exec_one_planned_tick(pl, live, alt, nnz_exec, mutant_id);
            } else {
                apply_power_entry(&pl->pows[k], live, alt, nnz_exec, mutant_id);
            }
        }
    }
}

static uint64_t hash_soa(const uint64_t *soa) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < GNO_V81_DIM * GNO_V81_BATCH; ++i) h = fnv1a_step(h, soa[i]);
    return h;
}

int gno_v81_run_epoch(
    GnoV81Engine *eng,
    const uint64_t *init_soa,
    const uint64_t *mats,
    const uint64_t *biases,
    uint32_t num_steps,
    uint32_t num_ticks,
    const uint8_t *tick_faults,
    int32_t mode,
    double gate_tau,
    int32_t mutant_id,
    GnoV81Stats *out_stats
) {
    if (!eng || !init_soa || !mats || !biases || !tick_faults || !out_stats ||
        num_steps == 0U || num_steps > GNO_V81_MAX_STEPS ||
        num_ticks == 0U || num_ticks > GNO_V81_MAX_TICKS) {
        return -1;
    }
    memset(out_stats, 0, sizeof(*out_stats));

    static const uint32_t FAULT_CTXS[4] = {3U, 19U, 64U, 111U};
    size_t state_bytes = (size_t)GNO_V81_DIM * GNO_V81_BATCH * sizeof(uint64_t);
    memcpy(eng->buf_a, init_soa, state_bytes);
    uint64_t *live = eng->buf_a;
    uint64_t *alt  = eng->buf_b;

    double plan_us = 0.0;
    uint64_t ckpt_total = 0;
    uint64_t nnz_total = 0;
    uint32_t plans_compiled = 0;
    uint32_t runtime_matmuls = 0;
    uint32_t dyadic_segs = 0;
    uint32_t direct_segs = 0;
    uint32_t faults_rb = 0;

    double t_start = now_us();

    if (mode == GNO_V81_MODE_REF_DENSE) {
        for (uint32_t t = 0; t < num_ticks; ++t) {
            memcpy(eng->ckpt_buf, live, state_bytes);
            ckpt_total += state_bytes;
            for (uint32_t s = 0; s < num_steps; ++s) {
                apply_dense_scalar_soa(live, alt, mats + (size_t)s * GNO_V81_DIM * GNO_V81_DIM, biases + (size_t)s * GNO_V81_DIM);
                uint64_t *sw = live; live = alt; alt = sw;
                nnz_total += GNO_V81_DIM * GNO_V81_DIM;
            }
            if (tick_faults[t]) {
                faults_rb += 4U;
                for (uint32_t f = 0; f < 4U; ++f) {
                    uint32_t b = FAULT_CTXS[f];
                    for (uint32_t r = 0; r < GNO_V81_DIM; ++r) {
                        live[(size_t)r * GNO_V81_BATCH + b] = eng->ckpt_buf[(size_t)r * GNO_V81_BATCH + b];
                    }
                }
            }
        }
    } else {
        double p0 = now_us();
        uint64_t phash = hash_program(mats, biases, num_steps);
        int hit = (eng->cache.valid && (eng->cache.prog_hash == phash || mutant_id == GNO_V81_MUTANT_STALE_CACHE_KEY));
        if (!hit) {
            compile_plan_v81(mats, biases, num_steps, phash, &eng->cache);
            plans_compiled = 1;
        }
        plan_us += (now_us() - p0);
        const CachedPlanV81 *pl = &eng->cache;

        if (mode == GNO_V81_MODE_V80_CACHED_TICK) {
            for (uint32_t t = 0; t < num_ticks; ++t) {
                for (uint32_t i = 0; i < pl->n_dirty; ++i) {
                    memcpy(eng->ckpt_buf + (size_t)i * GNO_V81_BATCH,
                           live + (size_t)pl->dirty_rows[i] * GNO_V81_BATCH,
                           GNO_V81_BATCH * sizeof(uint64_t));
                }
                ckpt_total += sizeof(uint32_t) + (size_t)pl->n_dirty * GNO_V81_BATCH * sizeof(uint64_t);
                exec_one_planned_tick(pl, &live, &alt, &nnz_total, mutant_id);
                if (tick_faults[t]) {
                    faults_rb += 4U;
                    if (mutant_id != GNO_V81_MUTANT_SKIP_FAULT_ROLLBACK) {
                        for (uint32_t f = 0; f < 4U; ++f) {
                            uint32_t b = FAULT_CTXS[f];
                            for (uint32_t i = 0; i < pl->n_dirty; ++i) {
                                live[(size_t)pl->dirty_rows[i] * GNO_V81_BATCH + b] = eng->ckpt_buf[(size_t)i * GNO_V81_BATCH + b];
                            }
                        }
                    }
                }
            }
        } else {
            uint32_t t = 0;
            while (t < num_ticks) {
                if (tick_faults[t]) {
                    for (uint32_t i = 0; i < pl->n_dirty; ++i) {
                        memcpy(eng->ckpt_buf + (size_t)i * GNO_V81_BATCH,
                               live + (size_t)pl->dirty_rows[i] * GNO_V81_BATCH,
                               GNO_V81_BATCH * sizeof(uint64_t));
                    }
                    ckpt_total += sizeof(uint32_t) + (size_t)pl->n_dirty * GNO_V81_BATCH * sizeof(uint64_t);
                    exec_one_planned_tick(pl, &live, &alt, &nnz_total, mutant_id);
                    faults_rb += 4U;
                    if (mutant_id != GNO_V81_MUTANT_SKIP_FAULT_ROLLBACK) {
                        for (uint32_t f = 0; f < 4U; ++f) {
                            uint32_t b = FAULT_CTXS[f];
                            for (uint32_t i = 0; i < pl->n_dirty; ++i) {
                                live[(size_t)pl->dirty_rows[i] * GNO_V81_BATCH + b] = eng->ckpt_buf[(size_t)i * GNO_V81_BATCH + b];
                            }
                        }
                    }
                    t++;
                } else {
                    uint32_t seg = 0;
                    while (t + seg < num_ticks && !tick_faults[t + seg]) seg++;
                    if (mode == GNO_V81_MODE_V80_RECOMP_POW) {
                        if (seg == 1U) {
                            exec_one_planned_tick(pl, &live, &alt, &nnz_total, mutant_id);
                        } else {
                            uint64_t pow_M[GNO_V81_DIM * GNO_V81_DIM];
                            uint64_t pow_c[GNO_V81_DIM];
                            affine_power_runtime(pl->pows[0].M, pl->pows[0].c, seg, pow_M, pow_c, &runtime_matmuls);
                            CsrMat32 pow_csr;
                            dense_to_csr(pow_M, &pow_csr);
                            if (pow_csr.nnz < 768U) {
                                apply_csr_avx512_soa(live, alt, &pow_csr, pow_c, mutant_id);
                                nnz_total += pow_csr.nnz;
                            } else {
                                apply_dense_avx512_soa(live, alt, pow_M, pow_c, mutant_id);
                                nnz_total += GNO_V81_DIM * GNO_V81_DIM;
                            }
                            uint64_t *sw = live; live = alt; alt = sw;
                        }
                    } else if (mode == GNO_V81_MODE_V81_DYADIC_TABLE) {
                        apply_dyadic_segment(pl, seg, &live, &alt, &nnz_total, mutant_id);
                        dyadic_segs++;
                    } else {
                        /* Mode 4: Cost-gated dyadic power table */
                        uint64_t c_dyadic = estimate_dyadic_nnz(pl, seg);
                        uint64_t c_direct = (uint64_t)seg * (uint64_t)pl->tick_eff_nnz;
                        if (seg > 1U && (double)c_dyadic < gate_tau * (double)c_direct) {
                            apply_dyadic_segment(pl, seg, &live, &alt, &nnz_total, mutant_id);
                            dyadic_segs++;
                        } else {
                            for (uint32_t step_t = 0; step_t < seg; ++step_t) {
                                exec_one_planned_tick(pl, &live, &alt, &nnz_total, mutant_id);
                            }
                            direct_segs++;
                        }
                    }
                    t += seg;
                }
            }
        }
    }

    double t_end = now_us();
    out_stats->plan_us = plan_us;
    out_stats->total_us = t_end - t_start;
    out_stats->exec_us = out_stats->total_us - plan_us;
    out_stats->ckpt_bytes_total = ckpt_total;
    out_stats->nnz_exec_total = nnz_total;
    out_stats->plans_compiled = plans_compiled;
    out_stats->runtime_matmuls = runtime_matmuls;
    out_stats->dyadic_segments = dyadic_segs;
    out_stats->gated_direct_segments = direct_segs;
    out_stats->heap_allocs = 0;
    out_stats->faults_rolled_back = faults_rb;
    out_stats->used_avx512 = (mode == GNO_V81_MODE_REF_DENSE) ? 0U : GNO_V81_HAS_AVX512DQ;
    out_stats->state_hash = hash_soa(live);
    return 0;
}
