#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v103.h"

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V103_USE_AVX512 1
#else
#define GNO_V103_USE_AVX512 0
#endif

_Static_assert(sizeof(gno_v103_policy_t) == 80u, "gno_v103_policy_t ABI size mismatch");
_Static_assert(sizeof(gno_v103_op_t) == 24u, "gno_v103_op_t ABI size mismatch");
_Static_assert(sizeof(gno_v103_stats_t) == 304u, "gno_v103_stats_t ABI size mismatch");

/* -------------------------------------------------------------------------- */
/* Timing & Utilities                                                         */
/* -------------------------------------------------------------------------- */

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline uint64_t splitmix64_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* -------------------------------------------------------------------------- */
/* Internal Data Structures                                                   */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint32_t nnz;
    uint16_t dirty_count;
    uint16_t _pad0;
    uint8_t  dirty_rows[GNO_V103_DIM];
    uint32_t row_ptr[GNO_V103_DIM + 1u];
    uint8_t  col_idx[GNO_V103_MAX_NNZ];
    uint64_t vals[GNO_V103_MAX_NNZ];
} CsrMatV103;

typedef struct {
    uint8_t    valid;
    uint8_t    pow_state[GNO_V103_MAX_POWS]; /* 0 = unbuilt, 1 = valid, 2 = overflow */
    uint8_t    _pad[3];
    uint64_t   version;
    CsrMatV103 pows[GNO_V103_MAX_POWS];      /* pows[p] = M^(2^p) */
} RegMatrixV103;

typedef struct {
    uint8_t    valid;
    uint8_t    clen;
    uint16_t   _pad0;
    uint32_t   utility_score;
    uint64_t   sig_hash;
    uint64_t   lru_tick;
    uint32_t   sig_mat_id[GNO_V103_MAX_CHAIN];
    uint32_t   sig_steps[GNO_V103_MAX_CHAIN];
    uint64_t   sig_ver[GNO_V103_MAX_CHAIN];
    CsrMatV103 csr;
} L0ChainEntryV103;

typedef struct {
    uint64_t tick;
    uint64_t sig_hash;
    uint8_t  event_type; /* 1=commit, 2=abort, 3=throttle, 4=escalation, 5=prefix_commit */
    uint8_t  warp_mask;
    uint8_t  clen;
    uint8_t  m_count;
    uint32_t _pad;
} RingEventV103;

/* Module-level persistent state (zero malloc on hot path) */
static RegMatrixV103    g_mats[GNO_V103_MAX_MATS];
static L0ChainEntryV103 g_l0c[GNO_V103_L0C_SETS][GNO_V103_L0C_WAYS];
static uint64_t         g_ghost[GNO_V103_GHOST_CAP];
static uint32_t         g_ghost_head = 0u;
static uint64_t         g_l0c_probe_count = 0ULL;
static uint32_t         g_l0c_miss_streak = 0u;
static uint32_t         g_l0c_mw_miss_streak = 0u;
static uint32_t         g_l0c_set_miss_streak[GNO_V103_L0C_SETS];
static uint64_t         g_l0c_hits_since_decay = 0ULL;

static uint64_t         g_clock_tick = 0ULL;
static uint32_t         g_warp_ewma[GNO_V103_N_WARPS];
static uint32_t         g_global_ewma = 0u;
static uint32_t         g_healthy_streak = 0u;

static RingEventV103    g_ring[GNO_V103_RING_CAP];
static uint32_t         g_ring_head = 0u;

/* Scratchpads for CSR composition & single-pass execution */
static CsrMatV103       g_scratch_a;
static CsrMatV103       g_scratch_b;
static CsrMatV103       g_scratch_step;
static CsrMatV103       g_scratch_tmp;
static CsrMatV103       g_scratch_pow_a;
static CsrMatV103       g_scratch_pow_b;

/* -------------------------------------------------------------------------- */
/* Ring Event Logging                                                         */
/* -------------------------------------------------------------------------- */

static inline void emit_ring_event(
    uint8_t event_type,
    uint8_t warp_mask,
    uint8_t clen,
    uint8_t m_count,
    uint64_t sig_hash,
    gno_v103_stats_t *stats
) {
    uint32_t idx = g_ring_head & (GNO_V103_RING_CAP - 1u);
    g_ring_head++;
    g_ring[idx].tick = ++g_clock_tick;
    g_ring[idx].sig_hash = sig_hash;
    g_ring[idx].event_type = event_type;
    g_ring[idx].warp_mask = warp_mask;
    g_ring[idx].clen = clen;
    g_ring[idx].m_count = m_count;
    g_ring[idx]._pad = 0u;
    stats->ring_events++;
}

/* -------------------------------------------------------------------------- */
/* CSR Operations over Z / 2^64 Z                                             */
/* -------------------------------------------------------------------------- */

static inline void csr_copy_live(
    CsrMatV103 *dst,
    const CsrMatV103 *src,
    gno_v103_stats_t *stats
) {
    uint32_t nnz = src->nnz;
    uint16_t dcnt = src->dirty_count;
    dst->nnz = nnz;
    dst->dirty_count = dcnt;
    dst->_pad0 = src->_pad0;
    if (dcnt > 0u) {
        memcpy(dst->dirty_rows, src->dirty_rows, sizeof(uint8_t) * (size_t)dcnt);
    }
    memcpy(dst->row_ptr, src->row_ptr, sizeof(uint32_t) * (size_t)(GNO_V103_DIM + 1u));
    if (nnz > 0u) {
        memcpy(dst->col_idx, src->col_idx, sizeof(uint8_t) * (size_t)nnz);
        memcpy(dst->vals, src->vals, sizeof(uint64_t) * (size_t)nnz);
    }
    if (stats) {
        size_t live_bytes = sizeof(uint32_t) + sizeof(uint16_t) + sizeof(uint16_t)
                          + sizeof(uint8_t) * (size_t)dcnt
                          + sizeof(uint32_t) * (size_t)(GNO_V103_DIM + 1u)
                          + (sizeof(uint8_t) + sizeof(uint64_t)) * (size_t)nnz;
        stats->live_csr_copies++;
        if (sizeof(CsrMatV103) > live_bytes) {
            stats->live_csr_bytes_saved += (uint64_t)(sizeof(CsrMatV103) - live_bytes);
        }
    }
}

static void csr_compute_dirty_rows(CsrMatV103 *m) {
    uint16_t dcnt = 0u;
    for (uint32_t r = 0u; r < GNO_V103_DIM; ++r) {
        uint32_t k0 = m->row_ptr[r];
        uint32_t k1 = m->row_ptr[r + 1u];
        int is_id = ((k1 - k0) == 1u &&
                     m->col_idx[k0] == (uint8_t)r &&
                     m->vals[k0] == 1ULL);
        if (!is_id) {
            m->dirty_rows[dcnt++] = (uint8_t)r;
        }
    }
    m->dirty_count = dcnt;
}

static void csr_set_identity(CsrMatV103 *m) {
    m->nnz = GNO_V103_DIM;
    m->dirty_count = 0u;
    m->_pad0 = 0u;
    for (uint32_t r = 0u; r < GNO_V103_DIM; ++r) {
        m->row_ptr[r] = r;
        m->col_idx[r] = (uint8_t)r;
        m->vals[r] = 1ULL;
    }
    m->row_ptr[GNO_V103_DIM] = GNO_V103_DIM;
}

/* Sparse CSR-CSR multiply C = A * B mod 2^64. Returns 1 on success, 0 on NNZ overflow. */
static int csr_mul_mod64(const CsrMatV103 *A, const CsrMatV103 *B, CsrMatV103 *C) {
    uint64_t acc_vals[GNO_V103_DIM];
    uint32_t acc_mark[GNO_V103_DIM];
    uint8_t  acc_cols[GNO_V103_DIM];
    memset(acc_mark, 0, sizeof(acc_mark));

    uint32_t gen = 0u;
    uint32_t nnz = 0u;
    uint16_t dcnt = 0u;

    for (uint32_t r = 0u; r < GNO_V103_DIM; ++r) {
        C->row_ptr[r] = nnz;
        uint32_t ka0 = A->row_ptr[r];
        uint32_t ka1 = A->row_ptr[r + 1u];
        if (ka0 == ka1) {
            /* Zero row: not identity */
            C->dirty_rows[dcnt++] = (uint8_t)r;
            continue;
        }

        gen++;
        uint32_t n_cols = 0u;
        for (uint32_t ka = ka0; ka < ka1; ++ka) {
            uint32_t c = A->col_idx[ka];
            uint64_t av = A->vals[ka];
            if (av == 0ULL) continue;
            uint32_t kb0 = B->row_ptr[c];
            uint32_t kb1 = B->row_ptr[c + 1u];
            for (uint32_t kb = kb0; kb < kb1; ++kb) {
                uint32_t j = B->col_idx[kb];
                uint64_t prod = av * B->vals[kb];
                if (acc_mark[j] != gen) {
                    acc_mark[j] = gen;
                    acc_vals[j] = prod;
                    acc_cols[n_cols++] = (uint8_t)j;
                } else {
                    acc_vals[j] += prod;
                }
            }
        }

        uint32_t row_start = nnz;
        for (uint32_t ci = 0u; ci < n_cols; ++ci) {
            uint8_t j = acc_cols[ci];
            uint64_t v = acc_vals[j];
            if (v != 0ULL) {
                if (nnz >= GNO_V103_MAX_NNZ) {
                    return 0;
                }
                C->col_idx[nnz] = j;
                C->vals[nnz] = v;
                nnz++;
            }
        }
        uint32_t row_nnz = nnz - row_start;
        if (!(row_nnz == 1u && C->col_idx[row_start] == (uint8_t)r && C->vals[row_start] == 1ULL)) {
            C->dirty_rows[dcnt++] = (uint8_t)r;
        }
    }
    C->row_ptr[GNO_V103_DIM] = nnz;
    C->nnz = nnz;
    C->dirty_count = dcnt;
    C->_pad0 = 0u;
    return 1;
}

/* Lazily build M^(2^p) for p in 0..GNO_V103_MAX_POWS-1. Returns 1 if available, 0 on overflow. */
static int ensure_dyadic_pow(RegMatrixV103 *rm, uint32_t p) {
    if (p >= GNO_V103_MAX_POWS) return 0;
    if (rm->pow_state[p] == 1u) return 1;
    if (rm->pow_state[p] == 2u) return 0;
    if (p == 0u) return 1;
    if (!ensure_dyadic_pow(rm, p - 1u)) {
        rm->pow_state[p] = 2u;
        return 0;
    }
    if (!csr_mul_mod64(&rm->pows[p - 1u], &rm->pows[p - 1u], &rm->pows[p])) {
        rm->pow_state[p] = 2u;
        return 0;
    }
    rm->pow_state[p] = 1u;
    return 1;
}

/* Compose M^(steps) into out via dyadic exponentiation. Returns 1 on success, 0 on NNZ overflow. */
static int build_mat_power_csr(
    RegMatrixV103 *rm,
    uint32_t steps,
    CsrMatV103 *out,
    const gno_v103_policy_t *pol,
    gno_v103_stats_t *stats
) {
    if (steps == 0u) {
        csr_set_identity(out);
        return 1;
    }

    int use_pp = (pol != NULL && pol->enable_live_csr_copy_pingpong != 0u);

    if (steps == 1u) {
        if (use_pp) {
            csr_copy_live(out, &rm->pows[0], stats);
        } else {
            *out = rm->pows[0];
        }
        return 1;
    }

    if (steps < (1u << GNO_V103_MAX_POWS)) {
        if (use_pp) {
            const CsrMatV103 *cur = NULL;
            for (uint32_t p = 0u; p < GNO_V103_MAX_POWS; ++p) {
                if (!(steps & (1u << p))) continue;
                if (!ensure_dyadic_pow(rm, p)) return 0;
                if (cur == NULL) {
                    cur = &rm->pows[p];
                } else {
                    CsrMatV103 *next_dst = (cur == out) ? &g_scratch_tmp : out;
                    if (!csr_mul_mod64(&rm->pows[p], cur, next_dst)) {
                        return 0;
                    }
                    cur = next_dst;
                }
            }
            if (cur != NULL && cur != out) {
                csr_copy_live(out, cur, stats);
            }
            return 1;
        }

        int has_acc = 0;
        for (uint32_t p = 0u; p < GNO_V103_MAX_POWS; ++p) {
            if (!(steps & (1u << p))) continue;
            if (!ensure_dyadic_pow(rm, p)) return 0;
            if (!has_acc) {
                *out = rm->pows[p];
                has_acc = 1;
            } else {
                if (!csr_mul_mod64(&rm->pows[p], out, &g_scratch_tmp)) {
                    return 0;
                }
                *out = g_scratch_tmp;
            }
        }
        return 1;
    }

    /* General binary exponentiation for steps >= 16 */
    if (use_pp) {
        const CsrMatV103 *base_ptr = &rm->pows[0];
        const CsrMatV103 *acc_ptr = NULL;
        uint32_t rem = steps;
        while (rem > 0u) {
            if (rem & 1u) {
                if (acc_ptr == NULL) {
                    csr_copy_live(out, base_ptr, stats);
                    acc_ptr = out;
                } else {
                    CsrMatV103 *next_acc = (acc_ptr == out) ? &g_scratch_tmp : out;
                    if (!csr_mul_mod64(base_ptr, acc_ptr, next_acc)) return 0;
                    acc_ptr = next_acc;
                }
            }
            rem >>= 1u;
            if (rem > 0u) {
                CsrMatV103 *next_base = (base_ptr == &g_scratch_pow_a) ? &g_scratch_pow_b : &g_scratch_pow_a;
                if (!csr_mul_mod64(base_ptr, base_ptr, next_base)) return 0;
                base_ptr = next_base;
            }
        }
        if (acc_ptr != NULL && acc_ptr != out) {
            csr_copy_live(out, acc_ptr, stats);
        }
        return 1;
    }

    CsrMatV103 base = rm->pows[0];
    int has_acc = 0;
    uint32_t rem = steps;
    while (rem > 0u) {
        if (rem & 1u) {
            if (!has_acc) {
                *out = base;
                has_acc = 1;
            } else {
                if (!csr_mul_mod64(&base, out, &g_scratch_tmp)) return 0;
                *out = g_scratch_tmp;
            }
        }
        rem >>= 1u;
        if (rem > 0u) {
            if (!csr_mul_mod64(&base, &base, &g_scratch_tmp)) return 0;
            base = g_scratch_tmp;
        }
    }
    return 1;
}

/*
 * Zero-Copy Dyadic Power Resolver:
 * When enable_live_csr_copy_pingpong is enabled and steps is a power of two in
 * {1, 2, 4, 8}, returns &rm->pows[p] directly with ZERO copy.
 */
static const CsrMatV103 *resolve_mat_power_csr(
    RegMatrixV103 *rm,
    uint32_t steps,
    CsrMatV103 *scratch,
    const gno_v103_policy_t *pol,
    gno_v103_stats_t *stats
) {
    /* MUTANT_HOOK: live_csr_copy_pingpong */
    if (pol && pol->enable_live_csr_copy_pingpong &&
        steps > 0u &&
        steps < (1u << GNO_V103_MAX_POWS) &&
        (steps & (steps - 1u)) == 0u) {
        uint32_t p = 0u;
        uint32_t s = steps;
        while (s > 1u) {
            s >>= 1u;
            p++;
        }
        if (ensure_dyadic_pow(rm, p)) {
            if (stats) stats->zero_copy_pow_hits++;
            return &rm->pows[p];
        }
        return NULL;
    }
    if (!build_mat_power_csr(rm, steps, scratch, pol, stats)) {
        return NULL;
    }
    return scratch;
}

/* -------------------------------------------------------------------------- */
/* Specialized 4-Warp & 1/2-Warp AVX-512 CSR Pass                             */
/* -------------------------------------------------------------------------- */

static void exec_csr_single_pass_warps(
    uint64_t *state,
    const CsrMatV103 *csr,
    uint8_t warp_mask,
    const gno_v103_policy_t *policy,
    gno_v103_stats_t *stats
) {
    uint8_t wm = warp_mask & 0x0Fu;
    uint16_t dcnt = csr->dirty_count;
    if (wm == 0u || dcnt == 0u) return;

    uint32_t active_w[GNO_V103_N_WARPS];
    uint32_t n_aw = 0u;
    for (uint32_t w = 0u; w < GNO_V103_N_WARPS; ++w) {
        if (wm & (1u << w)) {
            active_w[n_aw++] = w;
        }
    }

    if (n_aw == 4u) {
        const uint64_t *s0 = state + 0u * GNO_V103_DIM;
        const uint64_t *s1 = state + 1u * GNO_V103_DIM;
        const uint64_t *s2 = state + 2u * GNO_V103_DIM;
        const uint64_t *s3 = state + 3u * GNO_V103_DIM;

        uint64_t tmp0[GNO_V103_DIM];
        uint64_t tmp1[GNO_V103_DIM];
        uint64_t tmp2[GNO_V103_DIM];
        uint64_t tmp3[GNO_V103_DIM];

        for (uint16_t di = 0u; di < dcnt; ++di) {
            uint32_t r = csr->dirty_rows[di];
            uint32_t k0 = csr->row_ptr[r];
            uint32_t k1 = csr->row_ptr[r + 1u];

#if GNO_V103_USE_AVX512
            __m512i acc = _mm512_setzero_si512();
            uint32_t k = k0;
            for (; k + 1u < k1; k += 2u) {
                uint32_t c0 = csr->col_idx[k];
                uint32_t c1 = csr->col_idx[k + 1u];
                long long v0 = (long long)csr->vals[k];
                long long v1 = (long long)csr->vals[k + 1u];
                __m512i vc = _mm512_set_epi64(v1, v1, v1, v1, v0, v0, v0, v0);
                __m512i vx = _mm512_set_epi64(
                    (long long)s3[c1], (long long)s2[c1], (long long)s1[c1], (long long)s0[c1],
                    (long long)s3[c0], (long long)s2[c0], (long long)s1[c0], (long long)s0[c0]
                );
                acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vc, vx));
            }
            if (k < k1) {
                uint32_t c0 = csr->col_idx[k];
                long long v0 = (long long)csr->vals[k];
                __m512i vc = _mm512_set_epi64(0LL, 0LL, 0LL, 0LL, v0, v0, v0, v0);
                __m512i vx = _mm512_set_epi64(
                    0LL, 0LL, 0LL, 0LL,
                    (long long)s3[c0], (long long)s2[c0], (long long)s1[c0], (long long)s0[c0]
                );
                acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vc, vx));
            }
            __m256i lo = _mm512_castsi512_si256(acc);
            __m256i hi = _mm512_extracti64x4_epi64(acc, 1);
            __m256i sum = _mm256_add_epi64(lo, hi);
            uint64_t out4[4];
            _mm256_storeu_si256((__m256i *)out4, sum);
            tmp0[di] = out4[0];
            tmp1[di] = out4[1];
            tmp2[di] = out4[2];
            tmp3[di] = out4[3];
#else
            uint64_t a0 = 0ULL;
            uint64_t a1 = 0ULL;
            uint64_t a2 = 0ULL;
            uint64_t a3 = 0ULL;
            for (uint32_t k = k0; k < k1; ++k) {
                uint32_t c = csr->col_idx[k];
                uint64_t v = csr->vals[k];
                a0 += v * s0[c];
                a1 += v * s1[c];
                a2 += v * s2[c];
                a3 += v * s3[c];
            }
            tmp0[di] = a0;
            tmp1[di] = a1;
            tmp2[di] = a2;
            tmp3[di] = a3;
#endif
        }

        uint64_t *d0 = state + 0u * GNO_V103_DIM;
        uint64_t *d1 = state + 1u * GNO_V103_DIM;
        uint64_t *d2 = state + 2u * GNO_V103_DIM;
        uint64_t *d3 = state + 3u * GNO_V103_DIM;
        for (uint16_t di = 0u; di < dcnt; ++di) {
            uint32_t r = csr->dirty_rows[di];
            d0[r] = tmp0[di];
            d1[r] = tmp1[di];
            d2[r] = tmp2[di];
            d3[r] = tmp3[di];
        }

        stats->avx512_4warp_passes++;
        return;
    }

#if GNO_V103_USE_AVX512
    /* MUTANT_HOOK: simd_12warp_spmv */
    if (policy && policy->enable_simd_12warp_spmv && n_aw == 1u) {
        const uint64_t *sw = state + active_w[0] * GNO_V103_DIM;
        uint64_t tmp0[GNO_V103_DIM];
        int used_simd = 1;
        for (uint16_t di = 0u; di < dcnt; ++di) {
            uint32_t r = csr->dirty_rows[di];
            uint32_t k0 = csr->row_ptr[r];
            uint32_t k1 = csr->row_ptr[r + 1u];
            uint64_t acc = 0ULL;
            uint32_t k = k0;
            if (k1 - k0 >= 8u) {
                __m512i vacc = _mm512_setzero_si512();
                for (; k + 7u < k1; k += 8u) {
                    __m512i vv = _mm512_loadu_si512((const void *)(csr->vals + k));
                    __m512i vx = _mm512_set_epi64(
                        (long long)sw[csr->col_idx[k + 7u]],
                        (long long)sw[csr->col_idx[k + 6u]],
                        (long long)sw[csr->col_idx[k + 5u]],
                        (long long)sw[csr->col_idx[k + 4u]],
                        (long long)sw[csr->col_idx[k + 3u]],
                        (long long)sw[csr->col_idx[k + 2u]],
                        (long long)sw[csr->col_idx[k + 1u]],
                        (long long)sw[csr->col_idx[k + 0u]]
                    );
                    vacc = _mm512_add_epi64(vacc, _mm512_mullo_epi64(vv, vx));
                }
                acc = (uint64_t)_mm512_reduce_add_epi64(vacc);
            }
            for (; k < k1; ++k) {
                acc += csr->vals[k] * sw[csr->col_idx[k]];
            }
            tmp0[di] = acc;
        }
        uint64_t *dw = state + active_w[0] * GNO_V103_DIM;
        for (uint16_t di = 0u; di < dcnt; ++di) {
            dw[csr->dirty_rows[di]] = tmp0[di];
        }
        if (used_simd) {
            stats->simd_12warp_passes++;
        }
        return;
    }

    if (policy && policy->enable_simd_12warp_spmv && n_aw == 2u) {
        const uint64_t *s0 = state + active_w[0] * GNO_V103_DIM;
        const uint64_t *s1 = state + active_w[1] * GNO_V103_DIM;
        uint64_t tmp0[GNO_V103_DIM];
        uint64_t tmp1[GNO_V103_DIM];
        int used_simd = 1;
        for (uint16_t di = 0u; di < dcnt; ++di) {
            uint32_t r = csr->dirty_rows[di];
            uint32_t k0 = csr->row_ptr[r];
            uint32_t k1 = csr->row_ptr[r + 1u];
            uint64_t acc0 = 0ULL;
            uint64_t acc1 = 0ULL;
            uint32_t k = k0;
            if (k1 - k0 >= 4u) {
                __m512i vacc = _mm512_setzero_si512();
                for (; k + 3u < k1; k += 4u) {
                    long long v0 = (long long)csr->vals[k + 0u];
                    long long v1 = (long long)csr->vals[k + 1u];
                    long long v2 = (long long)csr->vals[k + 2u];
                    long long v3 = (long long)csr->vals[k + 3u];
                    uint32_t c0 = csr->col_idx[k + 0u];
                    uint32_t c1 = csr->col_idx[k + 1u];
                    uint32_t c2 = csr->col_idx[k + 2u];
                    uint32_t c3 = csr->col_idx[k + 3u];
                    __m512i vv = _mm512_set_epi64(v3, v2, v1, v0, v3, v2, v1, v0);
                    __m512i vx = _mm512_set_epi64(
                        (long long)s1[c3], (long long)s1[c2], (long long)s1[c1], (long long)s1[c0],
                        (long long)s0[c3], (long long)s0[c2], (long long)s0[c1], (long long)s0[c0]
                    );
                    vacc = _mm512_add_epi64(vacc, _mm512_mullo_epi64(vv, vx));
                }
                __m256i lo = _mm512_castsi512_si256(vacc);
                __m256i hi = _mm512_extracti64x4_epi64(vacc, 1);
                uint64_t a4[4];
                uint64_t b4[4];
                _mm256_storeu_si256((__m256i *)a4, lo);
                _mm256_storeu_si256((__m256i *)b4, hi);
                acc0 = a4[0] + a4[1] + a4[2] + a4[3];
                acc1 = b4[0] + b4[1] + b4[2] + b4[3];
            }
            for (; k < k1; ++k) {
                uint32_t c = csr->col_idx[k];
                uint64_t v = csr->vals[k];
                acc0 += v * s0[c];
                acc1 += v * s1[c];
            }
            tmp0[di] = acc0;
            tmp1[di] = acc1;
        }
        uint64_t *d0 = state + active_w[0] * GNO_V103_DIM;
        uint64_t *d1 = state + active_w[1] * GNO_V103_DIM;
        for (uint16_t di = 0u; di < dcnt; ++di) {
            uint32_t r = csr->dirty_rows[di];
            d0[r] = tmp0[di];
            d1[r] = tmp1[di];
        }
        if (used_simd) {
            stats->simd_12warp_passes++;
        }
        return;
    }
#else
    (void)policy;
#endif

    /* 1, 2, or 3 active warps (scalar path) */
    uint64_t tmp[GNO_V103_N_WARPS][GNO_V103_DIM];
    for (uint16_t di = 0u; di < dcnt; ++di) {
        uint32_t r = csr->dirty_rows[di];
        uint32_t k0 = csr->row_ptr[r];
        uint32_t k1 = csr->row_ptr[r + 1u];
        for (uint32_t aw = 0u; aw < n_aw; ++aw) {
            const uint64_t *sw = state + active_w[aw] * GNO_V103_DIM;
            uint64_t acc = 0ULL;
            for (uint32_t k = k0; k < k1; ++k) {
                acc += csr->vals[k] * sw[csr->col_idx[k]];
            }
            tmp[aw][di] = acc;
        }
    }
    for (uint32_t aw = 0u; aw < n_aw; ++aw) {
        uint64_t *dw = state + active_w[aw] * GNO_V103_DIM;
        for (uint16_t di = 0u; di < dcnt; ++di) {
            dw[csr->dirty_rows[di]] = tmp[aw][di];
        }
    }
}

/*
 * Apply M^(steps) to warps in warp_mask.
 * v10.2/v10.3 Zero-Copy Dyadic Bit-Vector Direct Apply (enable_dyadic_direct_apply):
 *   For steps in 2..15, completely bypasses build_mat_power_csr and directly
 *   applies cached dyadic powers M^(2^p) for each set bit p of steps.
 */
static void apply_mat_steps_warps(
    uint64_t *state,
    RegMatrixV103 *rm,
    uint32_t steps,
    uint8_t warp_mask,
    const gno_v103_policy_t *policy,
    gno_v103_stats_t *stats
) {
    if (steps == 0u || (warp_mask & 0x0Fu) == 0u) return;
    if (steps == 1u) {
        exec_csr_single_pass_warps(state, &rm->pows[0], warp_mask, policy, stats);
        return;
    }

    /* MUTANT_HOOK: dyadic_direct_apply */
    if (policy->enable_dyadic_direct_apply &&
        steps > 1u &&
        steps < (1u << GNO_V103_MAX_POWS)) {
        for (uint32_t p = 0u; p < GNO_V103_MAX_POWS; ++p) {
            if (!(steps & (1u << p))) continue;
            if (ensure_dyadic_pow(rm, p)) {
                exec_csr_single_pass_warps(state, &rm->pows[p], warp_mask, policy, stats);
                stats->dyadic_spmv_passes++;
            } else {
                uint32_t n_rep = 1u << p;
                for (uint32_t r = 0u; r < n_rep; ++r) {
                    exec_csr_single_pass_warps(state, &rm->pows[0], warp_mask, policy, stats);
                    stats->dyadic_spmv_passes++;
                }
            }
        }
        stats->dyadic_direct_applies++;
        return;
    }

    const CsrMatV103 *mp = resolve_mat_power_csr(rm, steps, &g_scratch_step, policy, stats);
    if (mp != NULL) {
        exec_csr_single_pass_warps(state, mp, warp_mask, policy, stats);
        return;
    }
    /* Overflow fallback: apply M step-by-step */
    for (uint32_t s = 0u; s < steps; ++s) {
        exec_csr_single_pass_warps(state, &rm->pows[0], warp_mask, policy, stats);
    }
}

/* -------------------------------------------------------------------------- */
/* Asymmetric Fast-Decay Hierarchical EWMA                                    */
/* -------------------------------------------------------------------------- */

static void ewma_update_warp(
    uint32_t warp_id,
    int fault,
    const gno_v103_policy_t *policy,
    gno_v103_stats_t *stats
) {
    uint32_t w_shift = clamp_u32(policy->warp_ewma_shift ? policy->warp_ewma_shift : 3u, 1u, 7u);
    uint32_t g_shift = clamp_u32(policy->global_ewma_shift ? policy->global_ewma_shift : 3u, 1u, 7u);

    if (fault) {
        g_healthy_streak = 0u;
        uint32_t dw = (256u - g_warp_ewma[warp_id]) >> w_shift;
        if (dw == 0u && g_warp_ewma[warp_id] < 256u) dw = 1u;
        g_warp_ewma[warp_id] += dw;

        uint32_t dg = (256u - g_global_ewma) >> g_shift;
        if (dg == 0u && g_global_ewma < 256u) dg = 1u;
        g_global_ewma += dg;
        return;
    }

    g_healthy_streak++;
    int any_nonzero = (g_global_ewma > 0u) ||
                      (g_warp_ewma[0] > 0u) || (g_warp_ewma[1] > 0u) ||
                      (g_warp_ewma[2] > 0u) || (g_warp_ewma[3] > 0u);

    uint32_t eff_w_shift = w_shift;
    uint32_t eff_g_shift = g_shift;
    if (policy->enable_fast_decay && g_healthy_streak >= 2u && any_nonzero) {
        eff_w_shift = (w_shift > 1u) ? (w_shift - 1u) : 1u;
        eff_g_shift = (g_shift > 1u) ? (g_shift - 1u) : 1u;
        stats->fast_decay_triggers++;
    }

    if (g_warp_ewma[warp_id] > 0u) {
        uint32_t dw = g_warp_ewma[warp_id] >> eff_w_shift;
        if (dw == 0u) dw = 1u;
        g_warp_ewma[warp_id] = (g_warp_ewma[warp_id] > dw) ? (g_warp_ewma[warp_id] - dw) : 0u;
    }
    if (g_global_ewma > 0u) {
        uint32_t dg = g_global_ewma >> eff_g_shift;
        if (dg == 0u) dg = 1u;
        g_global_ewma = (g_global_ewma > dg) ? (g_global_ewma - dg) : 0u;
    }
}

/* -------------------------------------------------------------------------- */
/* L0-Chain Cache: Hashing, Set-Scoped / Adaptive Decay, Ghost Probe & Evict  */
/* -------------------------------------------------------------------------- */

static uint64_t compute_chain_sig(
    const gno_v103_op_t *ops,
    const uint32_t *chain_idx,
    uint32_t clen,
    uint64_t out_vers[GNO_V103_MAX_CHAIN]
) {
    /* Track local version bumps along the chain without mutating g_mats */
    uint32_t seen_mats[GNO_V103_MAX_CHAIN];
    uint64_t seen_vers[GNO_V103_MAX_CHAIN];
    uint32_t n_seen = 0u;

    uint64_t h = splitmix64_mix((uint64_t)clen ^ 0x517cc1b727220a95ULL);
    for (uint32_t i = 0u; i < clen; ++i) {
        const gno_v103_op_t *op = &ops[chain_idx[i]];
        uint32_t mid = op->mat_id;
        uint32_t found = n_seen;
        for (uint32_t j = 0u; j < n_seen; ++j) {
            if (seen_mats[j] == mid) {
                found = j;
                break;
            }
        }
        if (found == n_seen) {
            seen_mats[n_seen] = mid;
            seen_vers[n_seen] = g_mats[mid].version;
            n_seen++;
        }
        if (op->flags & GNO_V103_OP_VERSION_BUMP) {
            seen_vers[found]++;
        }
        uint64_t ver = seen_vers[found];
        out_vers[i] = ver;

        uint64_t item = ((uint64_t)mid << 32) ^ (ver << 8) ^ (uint64_t)op->steps;
        h = splitmix64_mix(h ^ splitmix64_mix(item ^ ((uint64_t)(i + 1u) * 0x9e3779b97f4a7c15ULL)));
    }
    return h;
}

static void l0c_half_life_decay_sweep(gno_v103_stats_t *stats, int is_adaptive) {
    for (uint32_t s = 0u; s < GNO_V103_L0C_SETS; ++s) {
        for (uint32_t way = 0u; way < GNO_V103_L0C_WAYS; ++way) {
            L0ChainEntryV103 *slot = &g_l0c[s][way];
            if (slot->valid) {
                /* MUTANT_HOOK: adaptive_utility_decay */
                slot->utility_score = (slot->utility_score > 1u) ? (slot->utility_score >> 1) : 1u;
            }
        }
    }
    stats->l0c_utility_decays++;
    if (is_adaptive) {
        stats->l0c_adaptive_decays++;
    }
}

static L0ChainEntryV103 *lookup_l0c(
    uint64_t sig_hash,
    const gno_v103_op_t *ops,
    const uint32_t *chain_idx,
    uint32_t clen,
    const uint64_t eff_vers[GNO_V103_MAX_CHAIN],
    uint32_t m_count,
    const gno_v103_policy_t *policy,
    gno_v103_stats_t *stats
) {
    /* Periodic Half-Life Dynamic L0C Utility Decay */
    if (policy->utility_decay_interval > 0u) {
        g_l0c_probe_count++;
        if ((g_l0c_probe_count % (uint64_t)policy->utility_decay_interval) == 0ULL) {
            l0c_half_life_decay_sweep(stats, 0);
        }
    }

    uint32_t set = (uint32_t)(sig_hash & (uint64_t)(GNO_V103_L0C_SETS - 1u));
    for (uint32_t w = 0u; w < GNO_V103_L0C_WAYS; ++w) {
        L0ChainEntryV103 *ent = &g_l0c[set][w];
        if (!ent->valid || ent->clen != (uint8_t)clen || ent->sig_hash != sig_hash) {
            continue;
        }
        int match = 1;
        for (uint32_t i = 0u; i < clen; ++i) {
            const gno_v103_op_t *op = &ops[chain_idx[i]];
            if (ent->sig_mat_id[i] != op->mat_id ||
                ent->sig_steps[i] != op->steps ||
                ent->sig_ver[i] != eff_vers[i]) {
                match = 0;
                break;
            }
        }
        if (match) {
            ent->lru_tick = ++g_clock_tick;
            uint32_t add = clen * m_count;
            if (ent->utility_score > UINT32_MAX - add) {
                ent->utility_score = UINT32_MAX;
            } else {
                ent->utility_score += add;
            }
            g_l0c_miss_streak = 0u;
            if (m_count >= 2u) {
                g_l0c_mw_miss_streak = 0u;
            }
            g_l0c_set_miss_streak[set] = 0u;
            g_l0c_hits_since_decay++;
            stats->l0c_hits++;
            return ent;
        }
    }
    if (m_count >= 2u) {
        g_l0c_mw_miss_streak++;
    }
    stats->l0c_misses++;
    return NULL;
}

static void insert_l0c(
    uint64_t sig_hash,
    const gno_v103_op_t *ops,
    const uint32_t *chain_idx,
    uint32_t clen,
    const uint64_t eff_vers[GNO_V103_MAX_CHAIN],
    const CsrMatV103 *csr,
    uint32_t m_count,
    const gno_v103_policy_t *policy,
    gno_v103_stats_t *stats
) {
    uint32_t set = (uint32_t)(sig_hash & (uint64_t)(GNO_V103_L0C_SETS - 1u));
    uint32_t victim = 0u;

    if (!g_l0c[set][0].valid) {
        victim = 0u;
    } else if (!g_l0c[set][1].valid) {
        victim = 1u;
    } else {
        uint32_t lru_victim = (g_l0c[set][0].lru_tick <= g_l0c[set][1].lru_tick) ? 0u : 1u;
        if (policy->enable_utility_eviction) {
            uint32_t u0 = g_l0c[set][0].utility_score;
            uint32_t u1 = g_l0c[set][1].utility_score;
            if (u0 < u1) {
                victim = 0u;
                stats->l0c_utility_evictions++;
            } else if (u1 < u0) {
                victim = 1u;
                stats->l0c_utility_evictions++;
            } else {
                victim = lru_victim;
            }
        } else {
            victim = lru_victim;
        }
    }

    L0ChainEntryV103 *dst = &g_l0c[set][victim];
    dst->valid = 1u;
    dst->clen = (uint8_t)clen;
    dst->utility_score = clen * m_count;
    dst->sig_hash = sig_hash;
    dst->lru_tick = ++g_clock_tick;
    for (uint32_t i = 0u; i < clen; ++i) {
        const gno_v103_op_t *op = &ops[chain_idx[i]];
        dst->sig_mat_id[i] = op->mat_id;
        dst->sig_steps[i] = op->steps;
        dst->sig_ver[i] = eff_vers[i];
    }
    if (policy->enable_live_csr_copy_pingpong) {
        csr_copy_live(&dst->csr, csr, stats);
    } else {
        dst->csr = *csr;
    }
    stats->l0c_inserts++;
}

/*
 * Probe ghost ring & admission policy on L0C miss.
 * Returns:
 *   0u: 1st-hit cold chain filtered by ghost ring (tag recorded, l0c_ghost_filtered++)
 *   1u: Admit via direct 1-hit (ghost disabled) or 2nd-hit ghost promotion
 *   2u: Admit via warp-weighted 1st-miss direct admission (m_count >= 2)
 */
static uint32_t probe_l0c_admission(
    uint64_t sig_hash,
    uint32_t m_count,
    const gno_v103_policy_t *policy,
    gno_v103_stats_t *stats
) {
    if (!policy->enable_ghost_filter) {
        return 1u;
    }

    /* MUTANT_HOOK: weighted_admission */
    if (policy->enable_weighted_admission && m_count >= 2u) {
        /* MUTANT_HOOK: adaptive_mw_direct */
        if (!(policy->enable_adaptive_mw_direct &&
              g_l0c_mw_miss_streak >= GNO_V103_MW_STREAM_THRESH)) {
            return 2u;
        }
    }

    /* 2-hit ghost confirmation via 64-entry ghost tag ring */
    uint64_t tag = sig_hash | 1ULL;
    for (uint32_t i = 0u; i < GNO_V103_GHOST_CAP; ++i) {
        if (g_ghost[i] == tag) {
            g_ghost[i] = 0ULL;
            return 1u;
        }
    }

    /* 1st miss: record in ghost ring and filter */
    uint32_t slot = g_ghost_head & (GNO_V103_GHOST_CAP - 1u);
    g_ghost[slot] = tag;
    g_ghost_head = (slot + 1u) & (GNO_V103_GHOST_CAP - 1u);
    stats->l0c_ghost_filtered++;
    return 0u;
}

/*
 * Record an admitted L0C miss and trigger Warmup-Gated Set-Scoped Adaptive
 * Phase-Shift Utility Decay (v10.2/v10.3) or legacy v10.1 global adaptive decay.
 */
static inline void on_admitted_l0c_miss(
    uint32_t set,
    const gno_v103_policy_t *policy,
    gno_v103_stats_t *stats
) {
    /* MUTANT_HOOK: set_scoped_decay */
    if (policy->enable_set_scoped_decay) {
        g_l0c_set_miss_streak[set]++;
        g_l0c_miss_streak++;
        if (g_l0c_hits_since_decay >= GNO_V103_WARMUP_HITS_GATE) {
            if (g_l0c[set][0].valid &&
                g_l0c[set][1].valid &&
                g_l0c_set_miss_streak[set] >= GNO_V103_SET_MISS_STREAK_THRESH) {
                for (uint32_t way = 0u; way < GNO_V103_L0C_WAYS; ++way) {
                    uint32_t u = g_l0c[set][way].utility_score;
                    g_l0c[set][way].utility_score = (u > 1u) ? (u >> 1) : 1u;
                }
                stats->l0c_set_scoped_decays++;
                stats->l0c_adaptive_decays++;
                stats->l0c_utility_decays++;
                g_l0c_set_miss_streak[set] = 0u;
            } else if (policy->enable_adaptive_phase_decay &&
                       g_l0c_miss_streak >= GNO_V103_ADAPTIVE_MISS_STREAK_THRESH) {
                l0c_half_life_decay_sweep(stats, 1);
                g_l0c_miss_streak = 0u;
                g_l0c_hits_since_decay = 0ULL;
            }
        }
    } else {
        g_l0c_miss_streak++;
        /* MUTANT_HOOK: adaptive_phase_decay_trigger */
        if (policy->enable_adaptive_phase_decay &&
            g_l0c_miss_streak >= GNO_V103_ADAPTIVE_MISS_STREAK_THRESH) {
            l0c_half_life_decay_sweep(stats, 1);
            g_l0c_miss_streak = 0u;
        }
    }
}

/* -------------------------------------------------------------------------- */
/* Speculative Execution, Direct Prefix-Commit, Selective Rollback & Replay   */
/* -------------------------------------------------------------------------- */

static void execute_op_sequential(
    uint64_t *state,
    const gno_v103_op_t *op,
    const gno_v103_policy_t *policy,
    gno_v103_stats_t *stats
) {
    RegMatrixV103 *rm = &g_mats[op->mat_id];
    if (op->flags & GNO_V103_OP_VERSION_BUMP) {
        rm->version++;
    }
    int fault = ((op->flags & GNO_V103_OP_INJECT_FAULT) != 0u) ||
                (op->expected_version != rm->version);
    if (fault) {
        ewma_update_warp(op->warp_id, 1, policy, stats);
        return;
    }
    apply_mat_steps_warps(state, rm, op->steps, (uint8_t)(1u << op->warp_id), policy, stats);
    stats->total_ops_committed++;
    ewma_update_warp(op->warp_id, 0, policy, stats);
}

static void commit_or_selective_rollback(
    uint64_t *state,
    const uint64_t pre_state[GNO_V103_N_WARPS][GNO_V103_DIM],
    const gno_v103_op_t *ops,
    const uint32_t member_warps[GNO_V103_N_WARPS],
    const uint32_t * const member_chains[GNO_V103_N_WARPS],
    uint32_t m_count,
    uint32_t clen,
    uint64_t sig_hash,
    const gno_v103_policy_t *policy,
    gno_v103_stats_t *stats
) {
    for (uint32_t m = 0u; m < m_count; ++m) {
        uint32_t w = member_warps[m];
        const uint32_t *cidx = member_chains[m];

        /* Check if any op in warp w's chain faults (simulating version bumps) */
        uint32_t seen_mats[GNO_V103_MAX_CHAIN];
        uint64_t seen_vers[GNO_V103_MAX_CHAIN];
        uint32_t n_seen = 0u;
        int any_fault = 0;
        uint32_t first_fault_idx = clen;

        for (uint32_t i = 0u; i < clen; ++i) {
            const gno_v103_op_t *op = &ops[cidx[i]];
            uint32_t mid = op->mat_id;
            uint32_t found = n_seen;
            for (uint32_t j = 0u; j < n_seen; ++j) {
                if (seen_mats[j] == mid) {
                    found = j;
                    break;
                }
            }
            if (found == n_seen) {
                seen_mats[n_seen] = mid;
                seen_vers[n_seen] = g_mats[mid].version;
                n_seen++;
            }
            if (op->flags & GNO_V103_OP_VERSION_BUMP) {
                seen_vers[found]++;
            }
            if (((op->flags & GNO_V103_OP_INJECT_FAULT) != 0u) ||
                (op->expected_version != seen_vers[found])) {
                any_fault = 1;
                first_fault_idx = i;
                break;
            }
        }

        if (!any_fault) {
            /* Commit version bumps (if any) and EWMA clean steps */
            for (uint32_t i = 0u; i < clen; ++i) {
                const gno_v103_op_t *op = &ops[cidx[i]];
                if (op->flags & GNO_V103_OP_VERSION_BUMP) {
                    g_mats[op->mat_id].version++;
                }
                ewma_update_warp(w, 0, policy, stats);
            }
            stats->total_ops_committed += (uint64_t)clen;
            emit_ring_event(1u, (uint8_t)(1u << w), (uint8_t)clen, (uint8_t)m_count, sig_hash, stats);
        } else {
            /* MUTANT_HOOK: selective_rollback */
            memcpy(state + w * GNO_V103_DIM, pre_state[w], sizeof(uint64_t) * GNO_V103_DIM);
            stats->chains_aborted++;
            emit_ring_event(2u, (uint8_t)(1u << w), (uint8_t)clen, (uint8_t)m_count, sig_hash, stats);

            /* Speculative Prefix-Commit on Partial Chain Abort */
            if (policy->enable_prefix_commit && clen >= 2u && first_fault_idx >= 1u) {
                uint8_t wmask = (uint8_t)(1u << w);
                uint64_t pref_sig = sig_hash;

                /* MUTANT_HOOK: direct_prefix_bypass */
                if (policy->enable_direct_prefix_bypass) {
                    /* Direct-Fused Prefix-Commit Bypass:
                     * Bypass L0C lookup, ghost ring, L0C insertion, and CSR-CSR composition.
                     * Apply each clean prefix op directly in O(k * nnz) with zero L0C pollution.
                     */
                    for (uint32_t i = 0u; i < first_fault_idx; ++i) {
                        const gno_v103_op_t *pop = &ops[cidx[i]];
                        apply_mat_steps_warps(state, &g_mats[pop->mat_id], pop->steps, wmask, policy, stats);
                    }
                    stats->prefix_l0c_bypasses++;
                } else {
                    /* Legacy v9.9 L0C-probed prefix path for direct ablation comparison */
                    if (first_fault_idx == 1u) {
                        const gno_v103_op_t *op0 = &ops[cidx[0]];
                        apply_mat_steps_warps(state, &g_mats[op0->mat_id], op0->steps, wmask, policy, stats);
                    } else {
                        /* Probe/compose valid prefix sub-chain 0..first_fault_idx-1 through L0C */
                        uint64_t pref_vers[GNO_V103_MAX_CHAIN];
                        pref_sig = compute_chain_sig(ops, cidx, first_fault_idx, pref_vers);
                        const L0ChainEntryV103 *phit = lookup_l0c(
                            pref_sig, ops, cidx, first_fault_idx, pref_vers, 1u, policy, stats
                        );
                        if (phit != NULL) {
                            exec_csr_single_pass_warps(state, &phit->csr, wmask, policy, stats);
                        } else {
                            uint32_t p_admit = probe_l0c_admission(pref_sig, 1u, policy, stats);
                            if (p_admit >= 1u) {
                                uint32_t p_set = (uint32_t)(pref_sig & (uint64_t)(GNO_V103_L0C_SETS - 1u));
                                on_admitted_l0c_miss(p_set, policy, stats);
                            }
                            const CsrMatV103 *p_acc_ptr = NULL;
                            int p_composed = 1;
                            if (policy->enable_live_csr_copy_pingpong) {
                                CsrMatV103 *buf_a = &g_scratch_a;
                                CsrMatV103 *buf_b = &g_scratch_b;
                                for (uint32_t i = 0u; i < first_fault_idx; ++i) {
                                    const gno_v103_op_t *pop = &ops[cidx[i]];
                                    const CsrMatV103 *step_ptr = resolve_mat_power_csr(
                                        &g_mats[pop->mat_id], pop->steps, &g_scratch_step, policy, stats
                                    );
                                    if (step_ptr == NULL) {
                                        p_composed = 0;
                                        break;
                                    }
                                    if (i == 0u) {
                                        if (step_ptr == &g_scratch_step) {
                                            csr_copy_live(buf_a, step_ptr, stats);
                                            p_acc_ptr = buf_a;
                                        } else {
                                            p_acc_ptr = step_ptr;
                                        }
                                    } else {
                                        CsrMatV103 *dst = (p_acc_ptr == buf_a) ? buf_b : buf_a;
                                        if (!csr_mul_mod64(step_ptr, p_acc_ptr, dst)) {
                                            p_composed = 0;
                                            break;
                                        }
                                        p_acc_ptr = dst;
                                    }
                                }
                            } else {
                                for (uint32_t i = 0u; i < first_fault_idx; ++i) {
                                    const gno_v103_op_t *pop = &ops[cidx[i]];
                                    if (!build_mat_power_csr(&g_mats[pop->mat_id], pop->steps, &g_scratch_step, policy, stats)) {
                                        p_composed = 0;
                                        break;
                                    }
                                    if (i == 0u) {
                                        g_scratch_a = g_scratch_step;
                                    } else {
                                        if (!csr_mul_mod64(&g_scratch_step, &g_scratch_a, &g_scratch_b)) {
                                            p_composed = 0;
                                            break;
                                        }
                                        g_scratch_a = g_scratch_b;
                                    }
                                }
                                p_acc_ptr = &g_scratch_a;
                            }
                            if (p_composed && p_acc_ptr != NULL) {
                                if (p_admit >= 1u) {
                                    insert_l0c(
                                        pref_sig, ops, cidx, first_fault_idx, pref_vers,
                                        p_acc_ptr, 1u, policy, stats
                                    );
                                }
                                exec_csr_single_pass_warps(state, p_acc_ptr, wmask, policy, stats);
                            } else {
                                /* NNZ overflow fallback for prefix */
                                for (uint32_t i = 0u; i < first_fault_idx; ++i) {
                                    const gno_v103_op_t *pop = &ops[cidx[i]];
                                    apply_mat_steps_warps(state, &g_mats[pop->mat_id], pop->steps, wmask, policy, stats);
                                }
                            }
                        }
                    }
                }

                /* Commit prefix version bumps, EWMA clean steps, and accounting */
                for (uint32_t i = 0u; i < first_fault_idx; ++i) {
                    const gno_v103_op_t *pop = &ops[cidx[i]];
                    if (pop->flags & GNO_V103_OP_VERSION_BUMP) {
                        g_mats[pop->mat_id].version++;
                    }
                    ewma_update_warp(w, 0, policy, stats);
                }
                stats->prefix_commits++;
                stats->prefix_ops_saved += (uint64_t)first_fault_idx;
                stats->total_ops_committed += (uint64_t)first_fault_idx;
                emit_ring_event(5u, wmask, (uint8_t)first_fault_idx, 1u, pref_sig, stats);

                /* Replay only the faulting link and remaining suffix */
                for (uint32_t i = first_fault_idx; i < clen; ++i) {
                    stats->rollback_replays++;
                    execute_op_sequential(state, &ops[cidx[i]], policy, stats);
                }
            } else {
                for (uint32_t i = 0u; i < clen; ++i) {
                    stats->rollback_replays++;
                    execute_op_sequential(state, &ops[cidx[i]], policy, stats);
                }
            }
        }
    }
}

static void execute_fused_chain(
    uint64_t *state,
    const gno_v103_op_t *ops,
    const uint32_t member_warps[GNO_V103_N_WARPS],
    const uint32_t * const member_chains[GNO_V103_N_WARPS],
    uint32_t m_count,
    uint32_t clen,
    uint8_t warp_mask,
    const gno_v103_policy_t *policy,
    gno_v103_stats_t *stats
) {
    uint64_t pre_state[GNO_V103_N_WARPS][GNO_V103_DIM];
    for (uint32_t m = 0u; m < m_count; ++m) {
        uint32_t w = member_warps[m];
        memcpy(pre_state[w], state + w * GNO_V103_DIM, sizeof(uint64_t) * GNO_V103_DIM);
    }

    stats->chains_executed += (uint64_t)m_count;

    const uint32_t *rep_chain = member_chains[0];
    uint64_t eff_vers[GNO_V103_MAX_CHAIN];
    uint64_t sig_hash = compute_chain_sig(ops, rep_chain, clen, eff_vers);

    /* 1. Probe L0-Chain cache */
    const L0ChainEntryV103 *hit = lookup_l0c(
        sig_hash, ops, rep_chain, clen, eff_vers, m_count, policy, stats
    );
    if (hit != NULL) {
        exec_csr_single_pass_warps(state, &hit->csr, warp_mask, policy, stats);
        commit_or_selective_rollback(
            state, pre_state, ops, member_warps, member_chains,
            m_count, clen, sig_hash, policy, stats
        );
        return;
    }

    /* 2. Cache miss: probe ghost ring / admission gate BEFORE O(nnz^2) CSR composition */
    uint32_t admit = probe_l0c_admission(sig_hash, m_count, policy, stats);

    /* v10.1/v10.2/v10.3 Ghost-Gated Direct Execution Bypass:
     * For single-warp 1st-hit cold chains rejected by the ghost filter (admit == 0),
     * skip O(nnz^2) CSR-CSR composition completely and execute each op directly.
     */
    /* MUTANT_HOOK: ghost_direct_exec */
    if (policy->enable_ghost_direct_exec &&
        policy->enable_ghost_filter &&
        m_count == 1u &&
        clen >= 2u &&
        admit == 0u) {
        for (uint32_t i = 0u; i < clen; ++i) {
            const gno_v103_op_t *op = &ops[rep_chain[i]];
            apply_mat_steps_warps(state, &g_mats[op->mat_id], op->steps, warp_mask, policy, stats);
        }
        stats->ghost_direct_exec_bypasses++;
        stats->ghost_direct_ops_bypassed += (uint64_t)clen;
        commit_or_selective_rollback(
            state, pre_state, ops, member_warps, member_chains,
            m_count, clen, sig_hash, policy, stats
        );
        return;
    }

    /* v10.3 Adaptive Multi-Warp Streaming Dyadic Direct Apply:
     * When multi-warp streaming chains (m_count >= 2, clen >= 2) are filtered
     * by the adaptive ghost gate (admit == 0), skip O(nnz^2) CSR composition
     * and L0C insertion, applying each op directly across warp_mask.
     */
    if (policy->enable_adaptive_mw_direct &&
        policy->enable_ghost_filter &&
        m_count >= 2u &&
        clen >= 2u &&
        admit == 0u) {
        for (uint32_t i = 0u; i < clen; ++i) {
            const gno_v103_op_t *op = &ops[rep_chain[i]];
            apply_mat_steps_warps(state, &g_mats[op->mat_id], op->steps, warp_mask, policy, stats);
        }
        stats->mw_direct_bypasses++;
        stats->mw_direct_ops_bypassed += (uint64_t)(clen * m_count);
        commit_or_selective_rollback(
            state, pre_state, ops, member_warps, member_chains,
            m_count, clen, sig_hash, policy, stats
        );
        return;
    }

    /* v10.2/v10.3 Warmup-Gated Set-Scoped Adaptive Phase-Shift Utility Decay:
     * Only increment miss streaks on admitted L0C misses (admit >= 1),
     * cleanly separating real phase shifts from 1-hit streaming and cold startup.
     */
    if (admit >= 1u) {
        uint32_t set = (uint32_t)(sig_hash & (uint64_t)(GNO_V103_L0C_SETS - 1u));
        on_admitted_l0c_miss(set, policy, stats);
    }

    /* 3. Compose K_chain = K_{clen-1} * ... * K_0 (with pointer ping-pong when enabled) */
    const CsrMatV103 *acc_ptr = NULL;
    int composed = 1;
    if (policy->enable_live_csr_copy_pingpong) {
        CsrMatV103 *buf_a = &g_scratch_a;
        CsrMatV103 *buf_b = &g_scratch_b;
        for (uint32_t i = 0u; i < clen; ++i) {
            const gno_v103_op_t *op = &ops[rep_chain[i]];
            const CsrMatV103 *step_ptr = resolve_mat_power_csr(
                &g_mats[op->mat_id], op->steps, &g_scratch_step, policy, stats
            );
            if (step_ptr == NULL) {
                composed = 0;
                break;
            }
            if (i == 0u) {
                if (step_ptr == &g_scratch_step) {
                    if (clen == 1u) {
                        acc_ptr = step_ptr;
                    } else {
                        csr_copy_live(buf_a, step_ptr, stats);
                        acc_ptr = buf_a;
                    }
                } else {
                    acc_ptr = step_ptr;
                }
            } else {
                CsrMatV103 *dst = (acc_ptr == buf_a) ? buf_b : buf_a;
                if (!csr_mul_mod64(step_ptr, acc_ptr, dst)) {
                    composed = 0;
                    break;
                }
                acc_ptr = dst;
            }
        }
    } else {
        for (uint32_t i = 0u; i < clen; ++i) {
            const gno_v103_op_t *op = &ops[rep_chain[i]];
            if (!build_mat_power_csr(&g_mats[op->mat_id], op->steps, &g_scratch_step, policy, stats)) {
                composed = 0;
                break;
            }
            if (i == 0u) {
                g_scratch_a = g_scratch_step;
            } else {
                if (!csr_mul_mod64(&g_scratch_step, &g_scratch_a, &g_scratch_b)) {
                    composed = 0;
                    break;
                }
                g_scratch_a = g_scratch_b;
            }
        }
        acc_ptr = &g_scratch_a;
    }

    if (composed && acc_ptr != NULL) {
        if (admit == 2u) {
            stats->l0c_weighted_admits++;
            insert_l0c(
                sig_hash, ops, rep_chain, clen, eff_vers, acc_ptr, m_count, policy, stats
            );
        } else if (admit == 1u) {
            insert_l0c(
                sig_hash, ops, rep_chain, clen, eff_vers, acc_ptr, m_count, policy, stats
            );
        }
        exec_csr_single_pass_warps(state, acc_ptr, warp_mask, policy, stats);
        commit_or_selective_rollback(
            state, pre_state, ops, member_warps, member_chains,
            m_count, clen, sig_hash, policy, stats
        );
        return;
    }

    /* 4. NNZ overflow fallback: execute ops sequentially per member warp */
    for (uint32_t m = 0u; m < m_count; ++m) {
        const uint32_t *cidx = member_chains[m];
        for (uint32_t i = 0u; i < clen; ++i) {
            execute_op_sequential(state, &ops[cidx[i]], policy, stats);
        }
    }
}

/* -------------------------------------------------------------------------- */
/* Public Exported ABI Functions                                              */
/* -------------------------------------------------------------------------- */

void gno_v103_init_state(uint64_t *state, uint32_t seed) {
    if (!state) return;
    uint64_t x = ((uint64_t)seed << 32) ^ 0x9e3779b97f4a7c15ULL;
    for (uint32_t i = 0u; i < GNO_V103_N_WARPS * GNO_V103_DIM; ++i) {
        x = splitmix64_mix(x ^ (uint64_t)i);
        state[i] = x;
    }
}

int gno_v103_register_matrix(
    uint32_t mat_id,
    uint32_t nnz,
    const uint32_t *row_ptr,
    const uint32_t *col_idx,
    const uint64_t *vals,
    uint64_t version
) {
    if (mat_id >= GNO_V103_MAX_MATS || nnz > GNO_V103_MAX_NNZ || !row_ptr) {
        return -1;
    }
    if (nnz > 0u && (!col_idx || !vals)) {
        return -1;
    }
    if (row_ptr[0] != 0u || row_ptr[GNO_V103_DIM] != nnz) {
        return -2;
    }
    for (uint32_t r = 0u; r < GNO_V103_DIM; ++r) {
        if (row_ptr[r] > row_ptr[r + 1u]) {
            return -2;
        }
    }
    for (uint32_t k = 0u; k < nnz; ++k) {
        if (col_idx[k] >= GNO_V103_DIM) {
            return -2;
        }
    }

    RegMatrixV103 *rm = &g_mats[mat_id];
    rm->valid = 1u;
    rm->version = version;
    rm->pow_state[0] = 1u;
    for (uint32_t p = 1u; p < GNO_V103_MAX_POWS; ++p) {
        rm->pow_state[p] = 0u;
    }

    CsrMatV103 *m0 = &rm->pows[0];
    m0->nnz = nnz;
    m0->_pad0 = 0u;
    memcpy(m0->row_ptr, row_ptr, sizeof(uint32_t) * (GNO_V103_DIM + 1u));
    for (uint32_t k = 0u; k < nnz; ++k) {
        m0->col_idx[k] = (uint8_t)col_idx[k];
        m0->vals[k] = vals[k];
    }
    csr_compute_dirty_rows(m0);

    /* Invalidate any L0C entries referencing this mat_id in case data changed at same version */
    for (uint32_t s = 0u; s < GNO_V103_L0C_SETS; ++s) {
        for (uint32_t w = 0u; w < GNO_V103_L0C_WAYS; ++w) {
            L0ChainEntryV103 *ent = &g_l0c[s][w];
            if (!ent->valid) continue;
            for (uint32_t i = 0u; i < ent->clen; ++i) {
                if (ent->sig_mat_id[i] == mat_id) {
                    ent->valid = 0u;
                    break;
                }
            }
        }
    }

    return 0;
}

void gno_v103_reset_caches(void) {
    memset(g_l0c, 0, sizeof(g_l0c));
    memset(g_ghost, 0, sizeof(g_ghost));
    g_ghost_head = 0u;
    g_l0c_probe_count = 0ULL;
    g_l0c_miss_streak = 0u;
    g_l0c_mw_miss_streak = 0u;
    memset(g_l0c_set_miss_streak, 0, sizeof(g_l0c_set_miss_streak));
    g_l0c_hits_since_decay = 0ULL;
    g_clock_tick = 0ULL;
    for (uint32_t w = 0u; w < GNO_V103_N_WARPS; ++w) {
        g_warp_ewma[w] = 0u;
    }
    g_global_ewma = 0u;
    g_healthy_streak = 0u;
    memset(g_ring, 0, sizeof(g_ring));
    g_ring_head = 0u;
}

uint64_t gno_v103_hash_state(const uint64_t *state) {
    uint64_t h = 14695981039346656037ULL;
    const uint64_t prime = 1099511628211ULL;
    if (!state) return h;
    for (uint32_t i = 0u; i < GNO_V103_N_WARPS * GNO_V103_DIM; ++i) {
        uint64_t v = state[i];
        h ^= (v & 0xFFULL);         h *= prime;
        h ^= ((v >> 8) & 0xFFULL);  h *= prime;
        h ^= ((v >> 16) & 0xFFULL); h *= prime;
        h ^= ((v >> 24) & 0xFFULL); h *= prime;
        h ^= ((v >> 32) & 0xFFULL); h *= prime;
        h ^= ((v >> 40) & 0xFFULL); h *= prime;
        h ^= ((v >> 48) & 0xFFULL); h *= prime;
        h ^= ((v >> 56) & 0xFFULL); h *= prime;
    }
    return h;
}

uint32_t gno_v103_get_cache_bytes(void) {
    return (uint32_t)(sizeof(g_l0c) + sizeof(g_ghost));
}

uint32_t gno_v103_has_avx512(void) {
    return (uint32_t)GNO_V103_USE_AVX512;
}

int gno_v103_execute_batch(
    uint64_t *state,
    const gno_v103_op_t *ops,
    uint32_t n_ops,
    const gno_v103_policy_t *policy,
    gno_v103_stats_t *out_stats
) {
    if (!state || (!ops && n_ops > 0u)) {
        return -1;
    }

    /* Validate all ops up front before mutating state */
    for (uint32_t i = 0u; i < n_ops; ++i) {
        if (ops[i].warp_id >= GNO_V103_N_WARPS) return -2;
        if (ops[i].mat_id >= GNO_V103_MAX_MATS) return -3;
        if (!g_mats[ops[i].mat_id].valid) return -4;
    }

    gno_v103_policy_t default_pol = {
        4u,  /* max_chain_len */
        32u, /* warp_throttle_thresh */
        3u,  /* warp_ewma_shift */
        48u, /* global_esc_thresh */
        3u,  /* global_ewma_shift */
        1u,  /* enable_crosswarp_fusion */
        1u,  /* enable_weighted_admission */
        1u,  /* enable_utility_eviction */
        1u,  /* enable_fast_decay */
        1u,  /* enable_ghost_filter */
        1u,  /* enable_prefix_commit */
        1u,  /* enable_direct_prefix_bypass */
        1u,  /* enable_ghost_direct_exec */
        1u,  /* enable_adaptive_phase_decay */
        1u,  /* enable_dyadic_direct_apply */
        1u,  /* enable_set_scoped_decay */
        1u,  /* enable_live_csr_copy_pingpong */
        1u,  /* enable_adaptive_mw_direct */
        1u,  /* enable_simd_12warp_spmv */
        64u  /* utility_decay_interval */
    };

    const gno_v103_policy_t *pol = policy ? policy : &default_pol;
    uint32_t max_clen = clamp_u32(pol->max_chain_len ? pol->max_chain_len : 1u, 1u, GNO_V103_MAX_CHAIN);

    gno_v103_stats_t stats;
    memset(&stats, 0, sizeof(stats));

    uint64_t t0 = now_ns();
    uint32_t pos = 0u;

    while (pos < n_ops) {
        /* 1. Hierarchical EWMA Gate for this wave */
        uint32_t warp_eff_chain[GNO_V103_N_WARPS];
        uint8_t  warp_is_throttled[GNO_V103_N_WARPS] = {0u, 0u, 0u, 0u};

        if (max_clen > 1u) {
            uint32_t active_faulty = 0u;
            uint32_t half_thresh = pol->warp_throttle_thresh >> 1u;
            if (pol->warp_throttle_thresh > 0u) {
                for (uint32_t w = 0u; w < GNO_V103_N_WARPS; ++w) {
                    if (g_warp_ewma[w] >= half_thresh) {
                        active_faulty++;
                    }
                }
            }
            int do_global_esc = (pol->global_esc_thresh > 0u &&
                                 g_global_ewma >= pol->global_esc_thresh &&
                                 (pol->warp_throttle_thresh == 0u || active_faulty >= 2u));
            if (do_global_esc) {
                for (uint32_t w = 0u; w < GNO_V103_N_WARPS; ++w) {
                    warp_eff_chain[w] = 1u;
                }
                stats.hier_escalations++;
                emit_ring_event(4u, 0x0Fu, 1u, 4u, 0ULL, &stats);
            } else {
                for (uint32_t w = 0u; w < GNO_V103_N_WARPS; ++w) {
                    if (pol->warp_throttle_thresh > 0u &&
                        g_warp_ewma[w] >= pol->warp_throttle_thresh) {
                        warp_eff_chain[w] = 1u;
                        warp_is_throttled[w] = 1u;
                    } else {
                        warp_eff_chain[w] = max_clen;
                    }
                }
            }
        } else {
            for (uint32_t w = 0u; w < GNO_V103_N_WARPS; ++w) {
                warp_eff_chain[w] = 1u;
            }
        }

        /* 2. Build per-warp chains for this wave */
        uint32_t w_chains[GNO_V103_N_WARPS][GNO_V103_MAX_CHAIN];
        uint32_t w_len[GNO_V103_N_WARPS] = {0u, 0u, 0u, 0u};
        uint64_t w_mat_used[GNO_V103_N_WARPS] = {0ULL, 0ULL, 0ULL, 0ULL};
        uint64_t w_mat_bumped[GNO_V103_N_WARPS] = {0ULL, 0ULL, 0ULL, 0ULL};
        uint32_t wave_ops = 0u;

        while (pos < n_ops) {
            const gno_v103_op_t *op = &ops[pos];
            uint32_t w = op->warp_id;
            uint64_t mat_bit = 1ULL << op->mat_id;

            if (op->flags & GNO_V103_OP_IS_FENCE) {
                if (wave_ops > 0u) {
                    /* Flush accumulated wave before fence */
                    break;
                }
                /* Fence op executes standalone */
                w_chains[w][0] = pos;
                w_len[w] = 1u;
                pos++;
                wave_ops = 1u;
                break;
            }

            if (w_len[w] >= warp_eff_chain[w]) {
                if (warp_is_throttled[w]) {
                    stats.warp_throttles++;
                    emit_ring_event(3u, (uint8_t)(1u << w), 1u, 1u, 0ULL, &stats);
                    warp_is_throttled[w] = 0u;
                }
                break;
            }

            /* Preserve cross-warp ordering on VERSION_BUMP for the same matrix */
            int ver_hazard = 0;
            for (uint32_t u = 0u; u < GNO_V103_N_WARPS; ++u) {
                if (u == w) continue;
                if ((op->flags & GNO_V103_OP_VERSION_BUMP) && (w_mat_used[u] & mat_bit)) {
                    ver_hazard = 1;
                    break;
                }
                if (w_mat_bumped[u] & mat_bit) {
                    ver_hazard = 1;
                    break;
                }
            }
            if (ver_hazard) {
                break;
            }

            w_chains[w][w_len[w]++] = pos;
            w_mat_used[w] |= mat_bit;
            if (op->flags & GNO_V103_OP_VERSION_BUMP) {
                w_mat_bumped[w] |= mat_bit;
            }
            pos++;
            wave_ops++;
        }

        /* Count warp throttles for throttled warps that participated in this wave */
        for (uint32_t w = 0u; w < GNO_V103_N_WARPS; ++w) {
            if (warp_is_throttled[w] && w_len[w] > 0u) {
                stats.warp_throttles++;
                emit_ring_event(3u, (uint8_t)(1u << w), 1u, 1u, 0ULL, &stats);
            }
        }

        /* 3. Execute wave with Cross-Warp Homogeneous Chain Fusion */
        uint8_t done[GNO_V103_N_WARPS] = {0u, 0u, 0u, 0u};
        for (uint32_t w = 0u; w < GNO_V103_N_WARPS; ++w) {
            if (done[w] || w_len[w] == 0u) continue;
            done[w] = 1u;

            uint32_t clen = w_len[w];
            uint32_t member_warps[GNO_V103_N_WARPS];
            const uint32_t *member_chains[GNO_V103_N_WARPS];
            uint32_t m_count = 1u;
            uint8_t  warp_mask = (uint8_t)(1u << w);

            member_warps[0] = w;
            member_chains[0] = w_chains[w];

            if (pol->enable_crosswarp_fusion) {
                for (uint32_t u = w + 1u; u < GNO_V103_N_WARPS; ++u) {
                    if (done[u] || w_len[u] != clen) continue;
                    /* Do not fuse across warps if either chain bumps a matrix version */
                    if (w_mat_bumped[w] != 0ULL || w_mat_bumped[u] != 0ULL) continue;
                    int match = 1;
                    for (uint32_t s = 0u; s < clen; ++s) {
                        const gno_v103_op_t *oa = &ops[w_chains[w][s]];
                        const gno_v103_op_t *ob = &ops[w_chains[u][s]];
                        if (oa->mat_id != ob->mat_id ||
                            oa->steps != ob->steps ||
                            oa->expected_version != ob->expected_version) {
                            match = 0;
                            break;
                        }
                    }
                    if (match) {
                        done[u] = 1u;
                        member_warps[m_count] = u;
                        member_chains[m_count] = w_chains[u];
                        m_count++;
                        warp_mask |= (uint8_t)(1u << u);
                        stats.crosswarp_fusions++;
                    }
                }
            }

            if (clen == 1u && m_count == 1u) {
                /* Single warp, single op fast path */
                stats.chains_executed++;
                const gno_v103_op_t *op = &ops[w_chains[w][0]];
                execute_op_sequential(state, op, pol, &stats);
                emit_ring_event(1u, warp_mask, 1u, 1u, 0ULL, &stats);
            } else {
                execute_fused_chain(
                    state, ops, member_warps, member_chains,
                    m_count, clen, warp_mask, pol, &stats
                );
            }
        }
    }

    stats.total_ns = now_ns() - t0;
    stats.state_hash = gno_v103_hash_state(state);
    for (uint32_t w = 0u; w < GNO_V103_N_WARPS; ++w) {
        stats.final_warp_ewma[w] = g_warp_ewma[w];
    }
    stats.final_global_ewma = g_global_ewma;
    stats.has_avx512 = gno_v103_has_avx512();
    stats.cache_bytes = gno_v103_get_cache_bytes();
    stats._pad = 0u;

    if (out_stats) {
        *out_stats = stats;
    }
    return 0;
}
