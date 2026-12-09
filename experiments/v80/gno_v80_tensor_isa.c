#define _POSIX_C_SOURCE 200809L
#include "gno_v80_tensor_isa.h"

#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double now_us_v80(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64_v80(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void gno_v80_fuse_block(const GnoV80Instr *prog, uint32_t n_instr, GnoV80FusedBlock *out) {
    const uint32_t D = GNO_V80_DIM;
    memset(out->dense, 0, sizeof(out->dense));
    for (uint32_t i = 0; i < D; i++) {
        out->dense[i * D + i] = 1ULL;
    }

    for (uint32_t k = 0; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V80_CONST_LANE) continue;
        uint64_t *rd = &out->dense[dst * D];
        const uint64_t *rs = &out->dense[src * D];

        switch (op) {
            case GNO_V80_OP_MOV:
                if (dst != src && src < D) {
                    memcpy(rd, rs, D * sizeof(uint64_t));
                }
                break;
            case GNO_V80_OP_ADD:
                if (src < D) {
                    for (uint32_t c = 0; c < D; c++) rd[c] += rs[c];
                }
                break;
            case GNO_V80_OP_SUB:
                if (src < D) {
                    for (uint32_t c = 0; c < D; c++) rd[c] -= rs[c];
                }
                break;
            case GNO_V80_OP_ADDI:
                rd[GNO_V80_CONST_LANE] += imm;
                break;
            case GNO_V80_OP_MULI:
                for (uint32_t c = 0; c < D; c++) rd[c] *= imm;
                break;
            case GNO_V80_OP_MAC:
                if (src < D) {
                    for (uint32_t c = 0; c < D; c++) rd[c] += imm * rs[c];
                }
                break;
            case GNO_V80_OP_SWAP:
                if (dst != src && src < GNO_V80_CONST_LANE) {
                    uint64_t *rs_mut = &out->dense[src * D];
                    for (uint32_t c = 0; c < D; c++) {
                        uint64_t tmp = rd[c];
                        rd[c] = rs_mut[c];
                        rs_mut[c] = tmp;
                    }
                }
                break;
            case GNO_V80_OP_LOADI:
                memset(rd, 0, D * sizeof(uint64_t));
                rd[GNO_V80_CONST_LANE] = imm;
                break;
            default:
                break;
        }
    }

    uint32_t nnz = 0u;
    out->dim = D;
    out->row_ptr[0] = 0u;
    for (uint32_t r = 0; r < D; r++) {
        const uint64_t *row = &out->dense[r * D];
        for (uint32_t c = 0; c < D; c++) {
            uint64_t v = row[c];
            if (v != 0ULL) {
                out->col_idx[nnz] = (uint16_t)c;
                out->val[nnz] = v;
                nnz++;
            }
        }
        out->row_ptr[r + 1u] = nnz;
    }
    out->nnz = nnz;
}

static void exec_scalar_soa(
    const GnoV80Instr *prog,
    uint32_t n_instr,
    uint64_t * __restrict__ S,
    uint32_t B
) {
    for (uint32_t k = 0; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V80_CONST_LANE) continue;
        uint64_t *rd = &S[(size_t)dst * B];
        uint64_t *rs = &S[(size_t)src * B];

        switch (op) {
            case GNO_V80_OP_MOV:
                if (dst != src && src < GNO_V80_DIM) memcpy(rd, rs, (size_t)B * sizeof(uint64_t));
                break;
            case GNO_V80_OP_ADD:
                if (src < GNO_V80_DIM) for (uint32_t b = 0; b < B; b++) rd[b] += rs[b];
                break;
            case GNO_V80_OP_SUB:
                if (src < GNO_V80_DIM) for (uint32_t b = 0; b < B; b++) rd[b] -= rs[b];
                break;
            case GNO_V80_OP_ADDI:
                for (uint32_t b = 0; b < B; b++) rd[b] += imm;
                break;
            case GNO_V80_OP_MULI:
                for (uint32_t b = 0; b < B; b++) rd[b] *= imm;
                break;
            case GNO_V80_OP_MAC:
                if (src < GNO_V80_DIM) for (uint32_t b = 0; b < B; b++) rd[b] += imm * rs[b];
                break;
            case GNO_V80_OP_SWAP:
                if (dst != src && src < GNO_V80_CONST_LANE) {
                    for (uint32_t b = 0; b < B; b++) {
                        uint64_t t = rd[b]; rd[b] = rs[b]; rs[b] = t;
                    }
                }
                break;
            case GNO_V80_OP_LOADI:
                for (uint32_t b = 0; b < B; b++) rd[b] = imm;
                break;
            default:
                break;
        }
    }
}

static void exec_sparse_csr_simd(
    const GnoV80FusedBlock *fb,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t B
) {
    const uint32_t D = GNO_V80_DIM;
    for (uint32_t r = 0; r < D; r++) {
        uint32_t p0 = fb->row_ptr[r];
        uint32_t p1 = fb->row_ptr[r + 1u];
        uint64_t *out_row = &S_out[(size_t)r * B];

        if (p0 == p1) {
            memset(out_row, 0, (size_t)B * sizeof(uint64_t));
            continue;
        }
        if (p1 == p0 + 1u && fb->val[p0] == 1ULL) {
            memcpy(out_row, &S_in[(size_t)fb->col_idx[p0] * B], (size_t)B * sizeof(uint64_t));
            continue;
        }

        uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        for (; b + 8u <= B; b += 8u) {
            __m512i acc = _mm512_setzero_si512();
            for (uint32_t p = p0; p < p1; p++) {
                uint32_t col = fb->col_idx[p];
                uint64_t coef = fb->val[p];
                __m512i vin = _mm512_loadu_si512((const void *)&S_in[(size_t)col * B + b]);
                if (coef == 1ULL) {
                    acc = _mm512_add_epi64(acc, vin);
                } else {
                    __m512i vc = _mm512_set1_epi64((long long)coef);
                    acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vc, vin));
                }
            }
            _mm512_storeu_si512((void *)&out_row[b], acc);
        }
#endif
        for (; b < B; b++) {
            uint64_t acc = 0ULL;
            for (uint32_t p = p0; p < p1; p++) {
                acc += fb->val[p] * S_in[(size_t)fb->col_idx[p] * B + b];
            }
            out_row[b] = acc;
        }
    }
}

static void exec_dense_simd(
    const GnoV80FusedBlock *fb,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t B
) {
    const uint32_t D = GNO_V80_DIM;
    const uint64_t *M = fb->dense;
    uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; b + 8u <= B; b += 8u) {
        for (uint32_t r = 0; r < D; r += 4u) {
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512();
            __m512i a3 = _mm512_setzero_si512();
            const uint64_t *m0 = &M[(r + 0u) * D];
            const uint64_t *m1 = &M[(r + 1u) * D];
            const uint64_t *m2 = &M[(r + 2u) * D];
            const uint64_t *m3 = &M[(r + 3u) * D];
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
            for (uint32_t c = 0; c < D; c++) {
                acc += mr[c] * S_in[(size_t)c * B + b];
            }
            S_out[(size_t)r * B + b] = acc;
        }
    }
}

int gno_v80_run_bench(
    const GnoV80Instr *prog,
    uint32_t n_instr,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t density_thresh_permille,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV80BenchResult *out
) {
    if (!prog || !out || batch_size == 0u) return -1;
    memset(out, 0, sizeof(*out));
    const uint32_t D = GNO_V80_DIM;
    size_t total_words = (size_t)D * batch_size;
    uint64_t *S_in = (uint64_t *)aligned_alloc(64, ((total_words * sizeof(uint64_t) + 63u) & ~(size_t)63u));
    uint64_t *S_out = (uint64_t *)aligned_alloc(64, ((total_words * sizeof(uint64_t) + 63u) & ~(size_t)63u));
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, ((total_words * sizeof(uint64_t) + 63u) & ~(size_t)63u));
    if (!S_in || !S_out || !S_snap) {
        free(S_in); free(S_out); free(S_snap);
        return -2;
    }

    uint64_t rng = (uint64_t)seed * 0x9e3779b97f4a7c15ULL + 1ULL;
    for (uint32_t r = 0; r < GNO_V80_CONST_LANE; r++) {
        uint64_t *row = &S_in[(size_t)r * batch_size];
        for (uint32_t b = 0; b < batch_size; b++) {
            row[b] = splitmix64_v80(&rng);
        }
    }
    for (uint32_t b = 0; b < batch_size; b++) {
        S_in[(size_t)GNO_V80_CONST_LANE * batch_size + b] = 1ULL;
    }
    memcpy(S_snap, S_in, total_words * sizeof(uint64_t));

    GnoV80FusedBlock fb;
    double t_c0 = now_us_v80();
    gno_v80_fuse_block(prog, n_instr, &fb);
    double t_compile = now_us_v80() - t_c0;

    double density = (double)fb.nnz / (double)(D * D);
    uint32_t sel_mode = mode;
    if (mode == GNO_V80_EXEC_AUTO) {
        uint32_t id_rows = 0u;
        for (uint32_t r = 0; r < D; r++) {
            uint32_t p0 = fb.row_ptr[r], p1 = fb.row_ptr[r + 1u];
            if (p1 == p0 + 1u && fb.val[p0] == 1ULL) id_rows++;
        }
        uint32_t active_nnz = (fb.nnz > id_rows) ? (fb.nnz - id_rows) : 0u;
        uint32_t dens_pm = (uint32_t)((fb.nnz * 1000u) / (D * D));
        if (n_instr <= active_nnz + 16u) {
            sel_mode = GNO_V80_EXEC_SCALAR;
        } else if (dens_pm >= density_thresh_permille) {
            sel_mode = GNO_V80_EXEC_DENSE_SIMD;
        } else {
            sel_mode = GNO_V80_EXEC_SPARSE_CSR;
        }
    }

    double t_e0 = now_us_v80();
    if (sel_mode == GNO_V80_EXEC_SCALAR) {
        memcpy(S_out, S_in, total_words * sizeof(uint64_t));
        exec_scalar_soa(prog, n_instr, S_out, batch_size);
    } else if (sel_mode == GNO_V80_EXEC_SPARSE_CSR) {
        exec_sparse_csr_simd(&fb, S_in, S_out, batch_size);
    } else {
        exec_dense_simd(&fb, S_in, S_out, batch_size);
    }
    double t_exec = now_us_v80() - t_e0;

    double t_a0 = now_us_v80();
    uint32_t aborted = 0u;
    if (tx_abort_every > 0u) {
        for (uint32_t b = 0; b < batch_size; b += tx_abort_every) {
            for (uint32_t r = 0; r < D; r++) {
                S_out[(size_t)r * batch_size + b] = S_snap[(size_t)r * batch_size + b];
            }
            aborted++;
        }
    }
    double t_abort = now_us_v80() - t_a0;

    uint64_t x = 0ULL;
    for (size_t i = 0; i < total_words; i++) {
        x ^= S_out[i] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
    }

    out->mode_requested = mode;
    out->mode_selected = sel_mode;
    out->n_instr = n_instr;
    out->batch_size = batch_size;
    out->nnz = fb.nnz;
    out->density = density;
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->tx_abort_us = t_abort;
    out->total_us = ((sel_mode == GNO_V80_EXEC_SCALAR) ? 0.0 : t_compile) + t_exec + t_abort;
    out->g_eff_ops_per_sec = ((double)n_instr * (double)batch_size) / (out->total_us * 1e3);
    out->state_xor_64 = x;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    out->tx_aborted = aborted;

    free(S_in); free(S_out); free(S_snap);
    return 0;
}
