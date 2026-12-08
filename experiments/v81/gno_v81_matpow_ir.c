#define _POSIX_C_SOURCE 200809L
#include "gno_v81_matpow_ir.h"

#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double now_us_v81(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64_v81(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline int is_linear_op(uint8_t op) {
    return op <= GNO_V81_OP_LOADI;
}

typedef struct {
    uint32_t nnz;
    uint32_t active_nnz;
    uint32_t row_ptr[GNO_V81_DIM + 1u];
    uint16_t col_idx[GNO_V81_DIM * GNO_V81_DIM];
    uint64_t val[GNO_V81_DIM * GNO_V81_DIM];
    uint64_t dense[GNO_V81_DIM * GNO_V81_DIM];
} Matrix64;

static void mat64_extract_csr(Matrix64 *m) {
    const uint32_t D = GNO_V81_DIM;
    uint32_t nnz = 0u, id_rows = 0u;
    m->row_ptr[0] = 0u;
    for (uint32_t r = 0; r < D; r++) {
        const uint64_t *row = &m->dense[r * D];
        uint32_t p0 = nnz;
        for (uint32_t c = 0; c < D; c++) {
            uint64_t v = row[c];
            if (v != 0ULL) {
                m->col_idx[nnz] = (uint16_t)c;
                m->val[nnz] = v;
                nnz++;
            }
        }
        m->row_ptr[r + 1u] = nnz;
        if (nnz == p0 + 1u && m->col_idx[p0] == (uint16_t)r && m->val[p0] == 1ULL) {
            id_rows++;
        }
    }
    m->nnz = nnz;
    m->active_nnz = (nnz > id_rows) ? (nnz - id_rows) : 0u;
}

static void mat64_fuse_linear(const GnoV81Instr *prog, uint32_t n_instr, Matrix64 *out) {
    const uint32_t D = GNO_V81_DIM;
    memset(out->dense, 0, sizeof(out->dense));
    for (uint32_t i = 0; i < D; i++) out->dense[i * D + i] = 1ULL;

    for (uint32_t k = 0; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V81_CONST_LANE) continue;
        uint64_t *rd = &out->dense[dst * D];
        const uint64_t *rs = &out->dense[src * D];
        switch (op) {
            case GNO_V81_OP_MOV:
                if (dst != src && src < D) memcpy(rd, rs, D * sizeof(uint64_t));
                break;
            case GNO_V81_OP_ADD:
                if (src < D) for (uint32_t c = 0; c < D; c++) rd[c] += rs[c];
                break;
            case GNO_V81_OP_SUB:
                if (src < D) for (uint32_t c = 0; c < D; c++) rd[c] -= rs[c];
                break;
            case GNO_V81_OP_ADDI:
                rd[GNO_V81_CONST_LANE] += imm;
                break;
            case GNO_V81_OP_MULI:
                for (uint32_t c = 0; c < D; c++) rd[c] *= imm;
                break;
            case GNO_V81_OP_MAC:
                if (src < D) for (uint32_t c = 0; c < D; c++) rd[c] += imm * rs[c];
                break;
            case GNO_V81_OP_SWAP:
                if (dst != src && src < GNO_V81_CONST_LANE) {
                    uint64_t *rm = &out->dense[src * D];
                    for (uint32_t c = 0; c < D; c++) { uint64_t t = rd[c]; rd[c] = rm[c]; rm[c] = t; }
                }
                break;
            case GNO_V81_OP_LOADI:
                memset(rd, 0, D * sizeof(uint64_t));
                rd[GNO_V81_CONST_LANE] = imm;
                break;
            default:
                break;
        }
    }
    mat64_extract_csr(out);
}

static void mat64_mul_u64(const uint64_t * __restrict__ A, const uint64_t * __restrict__ B, uint64_t * __restrict__ C) {
    const uint32_t D = GNO_V81_DIM;
    memset(C, 0, D * D * sizeof(uint64_t));
    for (uint32_t i = 0; i < D; i++) {
        uint64_t *ci = &C[i * D];
        const uint64_t *ai = &A[i * D];
        for (uint32_t k = 0; k < D; k++) {
            uint64_t aik = ai[k];
            if (aik == 0ULL) continue;
            const uint64_t *bk = &B[k * D];
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            __m512i va = _mm512_set1_epi64((long long)aik);
            for (uint32_t j = 0; j < D; j += 8u) {
                __m512i vc = _mm512_loadu_si512((const void *)&ci[j]);
                __m512i vb = _mm512_loadu_si512((const void *)&bk[j]);
                _mm512_storeu_si512((void *)&ci[j], _mm512_add_epi64(vc, _mm512_mullo_epi64(va, vb)));
            }
#else
            for (uint32_t j = 0; j < D; j++) ci[j] += aik * bk[j];
#endif
        }
    }
}

static void mat64_pow_u64(const Matrix64 *base, uint32_t T, Matrix64 *out) {
    const uint32_t D = GNO_V81_DIM;
    uint64_t res[GNO_V81_DIM * GNO_V81_DIM];
    uint64_t cur[GNO_V81_DIM * GNO_V81_DIM];
    uint64_t tmp[GNO_V81_DIM * GNO_V81_DIM];

    memset(res, 0, sizeof(res));
    for (uint32_t i = 0; i < D; i++) res[i * D + i] = 1ULL;
    memcpy(cur, base->dense, sizeof(cur));

    uint32_t e = T;
    while (e > 0u) {
        if (e & 1u) {
            mat64_mul_u64(cur, res, tmp);
            memcpy(res, tmp, sizeof(res));
        }
        e >>= 1u;
        if (e > 0u) {
            mat64_mul_u64(cur, cur, tmp);
            memcpy(cur, tmp, sizeof(cur));
        }
    }
    memcpy(out->dense, res, sizeof(res));
    mat64_extract_csr(out);
}

static void exec_elementary_soa(const GnoV81Instr *prog, uint32_t n_instr, uint64_t * __restrict__ S, uint32_t B) {
    for (uint32_t k = 0; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V81_CONST_LANE) continue;
        uint64_t *rd = &S[(size_t)dst * B];
        uint64_t *rs = &S[(size_t)src * B];
        switch (op) {
            case GNO_V81_OP_MOV:
                if (dst != src && src < GNO_V81_DIM) memcpy(rd, rs, (size_t)B * sizeof(uint64_t));
                break;
            case GNO_V81_OP_ADD:
                if (src < GNO_V81_DIM) for (uint32_t b = 0; b < B; b++) rd[b] += rs[b];
                break;
            case GNO_V81_OP_SUB:
                if (src < GNO_V81_DIM) for (uint32_t b = 0; b < B; b++) rd[b] -= rs[b];
                break;
            case GNO_V81_OP_ADDI:
                for (uint32_t b = 0; b < B; b++) rd[b] += imm;
                break;
            case GNO_V81_OP_MULI:
                for (uint32_t b = 0; b < B; b++) rd[b] *= imm;
                break;
            case GNO_V81_OP_MAC:
                if (src < GNO_V81_DIM) for (uint32_t b = 0; b < B; b++) rd[b] += imm * rs[b];
                break;
            case GNO_V81_OP_SWAP:
                if (dst != src && src < GNO_V81_CONST_LANE) {
                    for (uint32_t b = 0; b < B; b++) { uint64_t t = rd[b]; rd[b] = rs[b]; rs[b] = t; }
                }
                break;
            case GNO_V81_OP_LOADI:
                for (uint32_t b = 0; b < B; b++) rd[b] = imm;
                break;
            case GNO_V81_OP_XOR:
                if (src < GNO_V81_DIM) for (uint32_t b = 0; b < B; b++) rd[b] ^= rs[b];
                break;
            case GNO_V81_OP_SHR: {
                uint32_t sh = (uint32_t)(imm & 63u);
                for (uint32_t b = 0; b < B; b++) rd[b] >>= sh;
                break;
            }
            case GNO_V81_OP_ANDI:
                for (uint32_t b = 0; b < B; b++) rd[b] &= imm;
                break;
            case GNO_V81_OP_CMOV_NZ:
                if (src < GNO_V81_DIM) {
                    for (uint32_t b = 0; b < B; b++) {
                        if (rs[b] != 0ULL) rd[b] = imm;
                    }
                }
                break;
            default:
                break;
        }
    }
}

static void apply_matrix_csr_or_dense(
    const Matrix64 *m,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t B
) {
    const uint32_t D = GNO_V81_DIM;
    uint32_t dens_pm = (uint32_t)((m->nnz * 1000u) / (D * D));
    if (dens_pm < 400u) {
        for (uint32_t r = 0; r < D; r++) {
            uint32_t p0 = m->row_ptr[r], p1 = m->row_ptr[r + 1u];
            uint64_t *out_row = &S_out[(size_t)r * B];
            if (p0 == p1) { memset(out_row, 0, (size_t)B * sizeof(uint64_t)); continue; }
            if (p1 == p0 + 1u && m->val[p0] == 1ULL) {
                memcpy(out_row, &S_in[(size_t)m->col_idx[p0] * B], (size_t)B * sizeof(uint64_t));
                continue;
            }
            uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            for (; b + 8u <= B; b += 8u) {
                __m512i acc = _mm512_setzero_si512();
                for (uint32_t p = p0; p < p1; p++) {
                    __m512i vin = _mm512_loadu_si512((const void *)&S_in[(size_t)m->col_idx[p] * B + b]);
                    uint64_t coef = m->val[p];
                    acc = (coef == 1ULL)
                        ? _mm512_add_epi64(acc, vin)
                        : _mm512_add_epi64(acc, _mm512_mullo_epi64(_mm512_set1_epi64((long long)coef), vin));
                }
                _mm512_storeu_si512((void *)&out_row[b], acc);
            }
#endif
            for (; b < B; b++) {
                uint64_t acc = 0ULL;
                for (uint32_t p = p0; p < p1; p++) acc += m->val[p] * S_in[(size_t)m->col_idx[p] * B + b];
                out_row[b] = acc;
            }
        }
    } else {
        const uint64_t *M = m->dense;
        uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        for (; b + 8u <= B; b += 8u) {
            for (uint32_t r = 0; r < D; r += 4u) {
                __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
                const uint64_t *m0 = &M[(r + 0u) * D], *m1 = &M[(r + 1u) * D];
                const uint64_t *m2 = &M[(r + 2u) * D], *m3 = &M[(r + 3u) * D];
                for (uint32_t c = 0; c < D; c++) {
                    __m512i vin = _mm512_loadu_si512((const void *)&S_in[(size_t)c * B + b]);
                    a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m0[c]), vin));
                    a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m1[c]), vin));
                    a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m2[c]), vin));
                    a3 = _mm512_add_epi64(a3, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m3[c]), vin));
                }
                _mm512_storeu_si512((void *)&S_out[(size_t)(r + 0u) * B + b], a0);
                _mm512_storeu_si512((void *)&S_out[(size_t)(r + 1u) * B + b], a1);
                _mm512_storeu_si512((void *)&S_out[(size_t)(r + 2u) * B + b], a2);
                _mm512_storeu_si512((void *)&S_out[(size_t)(r + 3u) * B + b], a3);
            }
        }
#endif
        for (; b < B; b++) {
            for (uint32_t r = 0; r < D; r++) {
                uint64_t acc = 0ULL;
                const uint64_t *mr = &M[r * D];
                for (uint32_t c = 0; c < D; c++) acc += mr[c] * S_in[(size_t)c * B + b];
                S_out[(size_t)r * B + b] = acc;
            }
        }
    }
}

static void init_state_v81(uint64_t *S, uint32_t B, uint32_t seed) {
    uint64_t rng = (uint64_t)seed * 0x9e3779b97f4a7c15ULL + 1ULL;
    for (uint32_t r = 0; r < GNO_V81_CONST_LANE; r++) {
        uint64_t *row = &S[(size_t)r * B];
        for (uint32_t b = 0; b < B; b++) row[b] = splitmix64_v81(&rng);
    }
    for (uint32_t b = 0; b < B; b++) S[(size_t)GNO_V81_CONST_LANE * B + b] = 1ULL;
}

static uint64_t hash_state_v81(const uint64_t *S, size_t words) {
    uint64_t x = 0ULL;
    for (size_t i = 0; i < words; i++) {
        x ^= S[i] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
    }
    return x;
}

int gno_v81_run_loop_bench(
    const GnoV81Instr *body,
    uint32_t n_instr,
    uint32_t iters,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV81BenchResult *out
) {
    if (!body || !out || batch_size == 0u || iters == 0u) return -1;
    memset(out, 0, sizeof(*out));
    const uint32_t D = GNO_V81_DIM;
    size_t words = (size_t)D * batch_size;
    size_t bytes = ((words * sizeof(uint64_t) + 63u) & ~(size_t)63u);
    uint64_t *S_in = (uint64_t *)aligned_alloc(64, bytes);
    uint64_t *S_out = (uint64_t *)aligned_alloc(64, bytes);
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, bytes);
    if (!S_in || !S_out || !S_snap) { free(S_in); free(S_out); free(S_snap); return -2; }

    init_state_v81(S_in, batch_size, seed);
    memcpy(S_snap, S_in, words * sizeof(uint64_t));

    uint32_t sel = mode;
    if (mode == GNO_V81_MODE_AUTO) {
        uint64_t total_ops = (uint64_t)n_instr * (uint64_t)iters;
        sel = (total_ops >= 2048ULL) ? GNO_V81_MODE_MATPOW : GNO_V81_MODE_DIRECT;
    }

    double t_compile = 0.0, t_exec = 0.0;
    uint32_t nnz_final = 0u;

    if (sel == GNO_V81_MODE_DIRECT) {
        double t0 = now_us_v81();
        memcpy(S_out, S_in, words * sizeof(uint64_t));
        for (uint32_t t = 0; t < iters; t++) {
            exec_elementary_soa(body, n_instr, S_out, batch_size);
        }
        t_exec = now_us_v81() - t0;
    } else {
        Matrix64 m_body, m_pow;
        double tc0 = now_us_v81();
        mat64_fuse_linear(body, n_instr, &m_body);
        mat64_pow_u64(&m_body, iters, &m_pow);
        t_compile = now_us_v81() - tc0;
        nnz_final = m_pow.nnz;

        double te0 = now_us_v81();
        apply_matrix_csr_or_dense(&m_pow, S_in, S_out, batch_size);
        t_exec = now_us_v81() - te0;
    }

    if (tx_abort_every > 0u) {
        for (uint32_t b = 0; b < batch_size; b += tx_abort_every) {
            for (uint32_t r = 0; r < D; r++) S_out[(size_t)r * batch_size + b] = S_snap[(size_t)r * batch_size + b];
        }
    }

    out->mode_requested = mode;
    out->mode_selected = sel;
    out->n_instr = n_instr;
    out->iters = iters;
    out->batch_size = batch_size;
    out->n_segments = 1u;
    out->n_fused_segments = (sel == GNO_V81_MODE_MATPOW) ? 1u : 0u;
    out->nnz_final = nnz_final;
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->total_us = t_compile + t_exec;
    out->g_eff_ops_per_sec = ((double)n_instr * (double)iters * (double)batch_size) / (out->total_us * 1e3);
    out->state_xor_64 = hash_state_v81(S_out, words);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    free(S_in); free(S_out); free(S_snap);
    return 0;
}

int gno_v81_run_mixed_ir_bench(
    const GnoV81Instr *prog,
    uint32_t n_instr,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV81BenchResult *out
) {
    if (!prog || !out || batch_size == 0u) return -1;
    memset(out, 0, sizeof(*out));
    const uint32_t D = GNO_V81_DIM;
    size_t words = (size_t)D * batch_size;
    size_t bytes = ((words * sizeof(uint64_t) + 63u) & ~(size_t)63u);
    uint64_t *S_a = (uint64_t *)aligned_alloc(64, bytes);
    uint64_t *S_b = (uint64_t *)aligned_alloc(64, bytes);
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, bytes);
    if (!S_a || !S_b || !S_snap) { free(S_a); free(S_b); free(S_snap); return -2; }

    init_state_v81(S_a, batch_size, seed);
    memcpy(S_snap, S_a, words * sizeof(uint64_t));

    double t_compile = 0.0, t_exec = 0.0;
    uint32_t n_segs = 0u, n_fused = 0u, last_nnz = 0u;
    uint64_t *cur = S_a;
    uint64_t *nxt = S_b;

    if (mode == GNO_V81_MODE_DIRECT) {
        double te0 = now_us_v81();
        exec_elementary_soa(prog, n_instr, cur, batch_size);
        t_exec = now_us_v81() - te0;
        n_segs = 1u;
    } else {
        uint32_t i = 0u;
        Matrix64 seg_m;
        while (i < n_instr) {
            if (!is_linear_op(prog[i].op)) {
                uint32_t j = i + 1u;
                while (j < n_instr && !is_linear_op(prog[j].op)) j++;
                double te0 = now_us_v81();
                exec_elementary_soa(&prog[i], j - i, cur, batch_size);
                t_exec += (now_us_v81() - te0);
                n_segs++;
                i = j;
            } else {
                uint32_t j = i + 1u;
                while (j < n_instr && is_linear_op(prog[j].op)) j++;
                uint32_t seg_len = j - i;
                n_segs++;
                if (seg_len < 64u) {
                    double te0 = now_us_v81();
                    exec_elementary_soa(&prog[i], seg_len, cur, batch_size);
                    t_exec += (now_us_v81() - te0);
                } else {
                    double tc0 = now_us_v81();
                    mat64_fuse_linear(&prog[i], seg_len, &seg_m);
                    t_compile += (now_us_v81() - tc0);
                    last_nnz = seg_m.nnz;
                    double te0 = now_us_v81();
                    if (seg_len <= seg_m.active_nnz + 16u) {
                        exec_elementary_soa(&prog[i], seg_len, cur, batch_size);
                    } else {
                        apply_matrix_csr_or_dense(&seg_m, cur, nxt, batch_size);
                        uint64_t *tmp = cur; cur = nxt; nxt = tmp;
                        n_fused++;
                    }
                    t_exec += (now_us_v81() - te0);
                }
                i = j;
            }
        }
    }

    if (tx_abort_every > 0u) {
        for (uint32_t b = 0; b < batch_size; b += tx_abort_every) {
            for (uint32_t r = 0; r < D; r++) cur[(size_t)r * batch_size + b] = S_snap[(size_t)r * batch_size + b];
        }
    }

    out->mode_requested = mode;
    out->mode_selected = mode;
    out->n_instr = n_instr;
    out->iters = 1u;
    out->batch_size = batch_size;
    out->n_segments = n_segs;
    out->n_fused_segments = n_fused;
    out->nnz_final = last_nnz;
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->total_us = t_compile + t_exec;
    out->g_eff_ops_per_sec = ((double)n_instr * (double)batch_size) / (out->total_us * 1e3);
    out->state_xor_64 = hash_state_v81(cur, words);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    free(S_a); free(S_b); free(S_snap);
    return 0;
}
