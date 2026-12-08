#define _POSIX_C_SOURCE 200809L
#include "gno_v82_divergent_isa.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

static inline double now_us_v82(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64_v82(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void extract_csr_and_meta_v82(GnoV82FusedBlock *out) {
    const uint32_t D = GNO_V82_DIM;
    uint32_t nnz = 0u;
    uint32_t id_rows = 0u;
    uint64_t dirty_mask = 0ULL;
    out->dim = D;
    out->row_ptr[0] = 0u;
    for (uint32_t r = 0u; r < D; r++) {
        const uint64_t *row = &out->dense[r * D];
        uint32_t rstart = nnz;
        for (uint32_t c = 0u; c < D; c++) {
            uint64_t v = row[c];
            if (v != 0ULL) {
                out->col_idx[nnz] = (uint16_t)c;
                out->val[nnz] = v;
                nnz++;
            }
        }
        out->row_ptr[r + 1u] = nnz;
        if (nnz == rstart + 1u && out->val[rstart] == 1ULL) {
            id_rows++;
            if (out->col_idx[rstart] != r) dirty_mask |= (1ULL << r);
        } else {
            dirty_mask |= (1ULL << r);
        }
    }
    out->nnz = nnz;
    out->id_rows = id_rows;
    out->active_nnz = (nnz > id_rows) ? (nnz - id_rows) : 0u;
    out->dirty_reg_mask = dirty_mask & ~(1ULL << GNO_V82_CONST_LANE);
}

static void fuse_block_v82(const GnoV82Instr *prog, uint32_t n_instr, GnoV82FusedBlock *out) {
    const uint32_t D = GNO_V82_DIM;
    memset(out->dense, 0, sizeof(out->dense));
    for (uint32_t i = 0u; i < D; i++) out->dense[i * D + i] = 1ULL;

    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V82_CONST_LANE) continue;
        uint64_t *rd = &out->dense[dst * D];
        const uint64_t *rs = &out->dense[src * D];
        switch (op) {
            case GNO_V82_OP_MOV:
                if (dst != src && src < D) memcpy(rd, rs, D * sizeof(uint64_t));
                break;
            case GNO_V82_OP_ADD:
                if (src < D) {
                    uint32_t c = 0u;
#if defined(__AVX512F__)
                    for (; c < D; c += 8u) {
                        _mm512_storeu_si512((void *)(rd + c), _mm512_add_epi64(
                            _mm512_loadu_si512((const void *)(rd + c)),
                            _mm512_loadu_si512((const void *)(rs + c))));
                    }
#else
                    for (; c < D; c++) rd[c] += rs[c];
#endif
                }
                break;
            case GNO_V82_OP_SUB:
                if (src < D) {
                    uint32_t c = 0u;
#if defined(__AVX512F__)
                    for (; c < D; c += 8u) {
                        _mm512_storeu_si512((void *)(rd + c), _mm512_sub_epi64(
                            _mm512_loadu_si512((const void *)(rd + c)),
                            _mm512_loadu_si512((const void *)(rs + c))));
                    }
#else
                    for (; c < D; c++) rd[c] -= rs[c];
#endif
                }
                break;
            case GNO_V82_OP_ADDI:
                rd[GNO_V82_CONST_LANE] += imm;
                break;
            case GNO_V82_OP_MULI: {
                uint32_t c = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; c < D; c += 8u) {
                    _mm512_storeu_si512((void *)(rd + c), _mm512_mullo_epi64(
                        _mm512_loadu_si512((const void *)(rd + c)), vi));
                }
#else
                for (; c < D; c++) rd[c] *= imm;
#endif
                break;
            }
            case GNO_V82_OP_MAC:
                if (src < D) {
                    uint32_t c = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; c < D; c += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(rd + c));
                        __m512i vs = _mm512_loadu_si512((const void *)(rs + c));
                        _mm512_storeu_si512((void *)(rd + c), _mm512_add_epi64(vd, _mm512_mullo_epi64(vi, vs)));
                    }
#else
                    for (; c < D; c++) rd[c] += imm * rs[c];
#endif
                }
                break;
            case GNO_V82_OP_SWAP:
                if (dst != src && src < GNO_V82_CONST_LANE) {
                    uint64_t *rs_mut = &out->dense[src * D];
                    for (uint32_t c = 0u; c < D; c++) {
                        uint64_t t = rd[c]; rd[c] = rs_mut[c]; rs_mut[c] = t;
                    }
                }
                break;
            case GNO_V82_OP_LOADI:
                memset(rd, 0, D * sizeof(uint64_t));
                rd[GNO_V82_CONST_LANE] = imm;
                break;
            default:
                break;
        }
    }
    extract_csr_and_meta_v82(out);
}

static void matmul64_mod64_v82(
    const uint64_t * __restrict__ A,
    const uint64_t * __restrict__ B,
    uint64_t * __restrict__ C
) {
    const uint32_t D = GNO_V82_DIM;
    memset(C, 0, (size_t)D * D * sizeof(uint64_t));
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (uint32_t i = 0u; i < D; i++) {
        const uint64_t *ai = &A[i * D];
        uint64_t *ci = &C[i * D];
        __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512(), acc3 = _mm512_setzero_si512();
        __m512i acc4 = _mm512_setzero_si512(), acc5 = _mm512_setzero_si512();
        __m512i acc6 = _mm512_setzero_si512(), acc7 = _mm512_setzero_si512();
        for (uint32_t k = 0u; k < D; k++) {
            uint64_t aik = ai[k];
            if (aik == 0ULL) continue;
            const uint64_t *bk = &B[k * D];
            if (aik == 1ULL) {
                acc0 = _mm512_add_epi64(acc0, _mm512_loadu_si512((const void *)(bk + 0u)));
                acc1 = _mm512_add_epi64(acc1, _mm512_loadu_si512((const void *)(bk + 8u)));
                acc2 = _mm512_add_epi64(acc2, _mm512_loadu_si512((const void *)(bk + 16u)));
                acc3 = _mm512_add_epi64(acc3, _mm512_loadu_si512((const void *)(bk + 24u)));
                acc4 = _mm512_add_epi64(acc4, _mm512_loadu_si512((const void *)(bk + 32u)));
                acc5 = _mm512_add_epi64(acc5, _mm512_loadu_si512((const void *)(bk + 40u)));
                acc6 = _mm512_add_epi64(acc6, _mm512_loadu_si512((const void *)(bk + 48u)));
                acc7 = _mm512_add_epi64(acc7, _mm512_loadu_si512((const void *)(bk + 56u)));
            } else {
                __m512i va = _mm512_set1_epi64((long long)aik);
                acc0 = _mm512_add_epi64(acc0, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 0u))));
                acc1 = _mm512_add_epi64(acc1, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 8u))));
                acc2 = _mm512_add_epi64(acc2, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 16u))));
                acc3 = _mm512_add_epi64(acc3, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 24u))));
                acc4 = _mm512_add_epi64(acc4, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 32u))));
                acc5 = _mm512_add_epi64(acc5, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 40u))));
                acc6 = _mm512_add_epi64(acc6, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 48u))));
                acc7 = _mm512_add_epi64(acc7, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 56u))));
            }
        }
        _mm512_storeu_si512((void *)(ci + 0u), acc0);
        _mm512_storeu_si512((void *)(ci + 8u), acc1);
        _mm512_storeu_si512((void *)(ci + 16u), acc2);
        _mm512_storeu_si512((void *)(ci + 24u), acc3);
        _mm512_storeu_si512((void *)(ci + 32u), acc4);
        _mm512_storeu_si512((void *)(ci + 40u), acc5);
        _mm512_storeu_si512((void *)(ci + 48u), acc6);
        _mm512_storeu_si512((void *)(ci + 56u), acc7);
    }
#else
    for (uint32_t i = 0u; i < D; i++) {
        const uint64_t *ai = &A[i * D];
        uint64_t *ci = &C[i * D];
        for (uint32_t k = 0u; k < D; k++) {
            uint64_t aik = ai[k];
            if (aik == 0ULL) continue;
            const uint64_t *bk = &B[k * D];
            for (uint32_t j = 0u; j < D; j++) ci[j] += aik * bk[j];
        }
    }
#endif
}

/* Mode 0: Exact per-context divergent scalar execution */
static void exec_scalar_divergent(
    const GnoV82Instr *prog,
    uint32_t n_instr,
    const uint32_t *trip_counts,
    uint64_t * __restrict__ S,
    uint32_t B
) {
    uint64_t reg[GNO_V82_DIM];
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t T = trip_counts[b];
        if (T == 0u) continue;
        for (uint32_t r = 0u; r < GNO_V82_DIM; r++) reg[r] = S[(size_t)r * B + b];
        for (uint32_t it = 0u; it < T; it++) {
            for (uint32_t k = 0u; k < n_instr; k++) {
                uint8_t op = prog[k].op;
                uint32_t dst = prog[k].dst;
                uint32_t src = prog[k].src;
                uint64_t imm = prog[k].imm;
                if (dst >= GNO_V82_CONST_LANE) continue;
                switch (op) {
                    case GNO_V82_OP_MOV:   if (src < GNO_V82_DIM) reg[dst] = reg[src]; break;
                    case GNO_V82_OP_ADD:   if (src < GNO_V82_DIM) reg[dst] += reg[src]; break;
                    case GNO_V82_OP_SUB:   if (src < GNO_V82_DIM) reg[dst] -= reg[src]; break;
                    case GNO_V82_OP_ADDI:  reg[dst] += imm; break;
                    case GNO_V82_OP_MULI:  reg[dst] *= imm; break;
                    case GNO_V82_OP_MAC:   if (src < GNO_V82_DIM) reg[dst] += imm * reg[src]; break;
                    case GNO_V82_OP_SWAP:  if (src < GNO_V82_CONST_LANE) { uint64_t t = reg[dst]; reg[dst] = reg[src]; reg[src] = t; } break;
                    case GNO_V82_OP_LOADI: reg[dst] = imm; break;
                    default: break;
                }
            }
        }
        for (uint32_t r = 0u; r < GNO_V82_CONST_LANE; r++) S[(size_t)r * B + b] = reg[r];
    }
}

/* Mode 1: Conventional SIMT predicated SoA execution (models GPU warp divergence: T_max passes) */
static void exec_simt_predicated(
    const GnoV82Instr *prog,
    uint32_t n_instr,
    const uint32_t *trip_counts,
    uint32_t t_max,
    uint64_t * __restrict__ S,
    uint32_t B
) {
    for (uint32_t it = 0u; it < t_max; it++) {
        for (uint32_t k = 0u; k < n_instr; k++) {
            uint8_t op = prog[k].op;
            uint32_t dst = prog[k].dst;
            uint32_t src = prog[k].src;
            uint64_t imm = prog[k].imm;
            if (dst >= GNO_V82_CONST_LANE) continue;
            uint64_t *rd = &S[(size_t)dst * B];
            uint64_t *rs = &S[(size_t)src * B];
            for (uint32_t b = 0u; b < B; b++) {
                uint64_t active = (it < trip_counts[b]) ? ~0ULL : 0ULL;
                uint64_t old_d = rd[b];
                uint64_t new_d = old_d;
                switch (op) {
                    case GNO_V82_OP_MOV:   if (src < GNO_V82_DIM) new_d = rs[b]; break;
                    case GNO_V82_OP_ADD:   if (src < GNO_V82_DIM) new_d = old_d + rs[b]; break;
                    case GNO_V82_OP_SUB:   if (src < GNO_V82_DIM) new_d = old_d - rs[b]; break;
                    case GNO_V82_OP_ADDI:  new_d = old_d + imm; break;
                    case GNO_V82_OP_MULI:  new_d = old_d * imm; break;
                    case GNO_V82_OP_MAC:   if (src < GNO_V82_DIM) new_d = old_d + imm * rs[b]; break;
                    case GNO_V82_OP_SWAP:
                        if (src < GNO_V82_CONST_LANE && src != dst && active) {
                            uint64_t t = rd[b]; rd[b] = rs[b]; rs[b] = t;
                        }
                        continue;
                    case GNO_V82_OP_LOADI: new_d = imm; break;
                    default: break;
                }
                rd[b] = (new_d & active) | (old_d & ~active);
            }
        }
    }
}

/* Dense 8x16 AVX-512DQ GEMM on contiguous SoA batch of size sub_B */
static void apply_dense_contig(
    const GnoV82FusedBlock *fb,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t sub_B
) {
    const uint32_t D = GNO_V82_DIM;
    const uint64_t *M = fb->dense;
    uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; b + 16u <= sub_B; b += 16u) {
        for (uint32_t r = 0u; r < D; r += 8u) {
            __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512();
            __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512();
            __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512();
            __m512i a30 = _mm512_setzero_si512(), a31 = _mm512_setzero_si512();
            __m512i a40 = _mm512_setzero_si512(), a41 = _mm512_setzero_si512();
            __m512i a50 = _mm512_setzero_si512(), a51 = _mm512_setzero_si512();
            __m512i a60 = _mm512_setzero_si512(), a61 = _mm512_setzero_si512();
            __m512i a70 = _mm512_setzero_si512(), a71 = _mm512_setzero_si512();
            const uint64_t *m0 = &M[(r + 0u) * D], *m1 = &M[(r + 1u) * D];
            const uint64_t *m2 = &M[(r + 2u) * D], *m3 = &M[(r + 3u) * D];
            const uint64_t *m4 = &M[(r + 4u) * D], *m5 = &M[(r + 5u) * D];
            const uint64_t *m6 = &M[(r + 6u) * D], *m7 = &M[(r + 7u) * D];
            for (uint32_t c = 0u; c < D; c++) {
                const uint64_t *sc = &S_in[(size_t)c * sub_B + b];
                __m512i v0 = _mm512_loadu_si512((const void *)(sc));
                __m512i v1 = _mm512_loadu_si512((const void *)(sc + 8u));
                __m512i c0 = _mm512_set1_epi64((long long)m0[c]);
                __m512i c1 = _mm512_set1_epi64((long long)m1[c]);
                __m512i c2 = _mm512_set1_epi64((long long)m2[c]);
                __m512i c3 = _mm512_set1_epi64((long long)m3[c]);
                __m512i c4 = _mm512_set1_epi64((long long)m4[c]);
                __m512i c5 = _mm512_set1_epi64((long long)m5[c]);
                __m512i c6 = _mm512_set1_epi64((long long)m6[c]);
                __m512i c7 = _mm512_set1_epi64((long long)m7[c]);
                a00 = _mm512_add_epi64(a00, _mm512_mullo_epi64(c0, v0));
                a01 = _mm512_add_epi64(a01, _mm512_mullo_epi64(c0, v1));
                a10 = _mm512_add_epi64(a10, _mm512_mullo_epi64(c1, v0));
                a11 = _mm512_add_epi64(a11, _mm512_mullo_epi64(c1, v1));
                a20 = _mm512_add_epi64(a20, _mm512_mullo_epi64(c2, v0));
                a21 = _mm512_add_epi64(a21, _mm512_mullo_epi64(c2, v1));
                a30 = _mm512_add_epi64(a30, _mm512_mullo_epi64(c3, v0));
                a31 = _mm512_add_epi64(a31, _mm512_mullo_epi64(c3, v1));
                a40 = _mm512_add_epi64(a40, _mm512_mullo_epi64(c4, v0));
                a41 = _mm512_add_epi64(a41, _mm512_mullo_epi64(c4, v1));
                a50 = _mm512_add_epi64(a50, _mm512_mullo_epi64(c5, v0));
                a51 = _mm512_add_epi64(a51, _mm512_mullo_epi64(c5, v1));
                a60 = _mm512_add_epi64(a60, _mm512_mullo_epi64(c6, v0));
                a61 = _mm512_add_epi64(a61, _mm512_mullo_epi64(c6, v1));
                a70 = _mm512_add_epi64(a70, _mm512_mullo_epi64(c7, v0));
                a71 = _mm512_add_epi64(a71, _mm512_mullo_epi64(c7, v1));
            }
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 0u) * sub_B + b], a00);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 0u) * sub_B + b + 8u], a01);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 1u) * sub_B + b], a10);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 1u) * sub_B + b + 8u], a11);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 2u) * sub_B + b], a20);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 2u) * sub_B + b + 8u], a21);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 3u) * sub_B + b], a30);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 3u) * sub_B + b + 8u], a31);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 4u) * sub_B + b], a40);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 4u) * sub_B + b + 8u], a41);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 5u) * sub_B + b], a50);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 5u) * sub_B + b + 8u], a51);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 6u) * sub_B + b], a60);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 6u) * sub_B + b + 8u], a61);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 7u) * sub_B + b], a70);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 7u) * sub_B + b + 8u], a71);
        }
    }
    for (; b + 8u <= sub_B; b += 8u) {
        for (uint32_t r = 0u; r < D; r += 4u) {
            __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
            const uint64_t *m0 = &M[(r + 0u) * D], *m1 = &M[(r + 1u) * D];
            const uint64_t *m2 = &M[(r + 2u) * D], *m3 = &M[(r + 3u) * D];
            for (uint32_t c = 0u; c < D; c++) {
                __m512i vin = _mm512_loadu_si512((const void *)&S_in[(size_t)c * sub_B + b]);
                a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m0[c]), vin));
                a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m1[c]), vin));
                a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m2[c]), vin));
                a3 = _mm512_add_epi64(a3, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m3[c]), vin));
            }
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 0u) * sub_B + b], a0);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 1u) * sub_B + b], a1);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 2u) * sub_B + b], a2);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 3u) * sub_B + b], a3);
        }
    }
#endif
    for (; b < sub_B; b++) {
        for (uint32_t r = 0u; r < D; r++) {
            uint64_t acc = 0ULL;
            const uint64_t *mr = &M[r * D];
            for (uint32_t c = 0u; c < D; c++) acc += mr[c] * S_in[(size_t)c * sub_B + b];
            S_out[(size_t)r * sub_B + b] = acc;
        }
    }
}

/* 16-wide Sparse-CSR SIMD on contiguous SoA batch of size sub_B */
static void apply_sparse_contig(
    const GnoV82FusedBlock *fb,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t sub_B
) {
    const uint32_t D = GNO_V82_DIM;
    for (uint32_t r = 0u; r < D; r++) {
        uint32_t p0 = fb->row_ptr[r];
        uint32_t p1 = fb->row_ptr[r + 1u];
        uint64_t *out_row = &S_out[(size_t)r * sub_B];
        if (p0 == p1) { memset(out_row, 0, (size_t)sub_B * sizeof(uint64_t)); continue; }
        if (p1 == p0 + 1u && fb->val[p0] == 1ULL) {
            memcpy(out_row, &S_in[(size_t)fb->col_idx[p0] * sub_B], (size_t)sub_B * sizeof(uint64_t));
            continue;
        }
        uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        for (; b + 16u <= sub_B; b += 16u) {
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            for (uint32_t p = p0; p < p1; p++) {
                const uint64_t *in_row = &S_in[(size_t)fb->col_idx[p] * sub_B + b];
                uint64_t coef = fb->val[p];
                __m512i v0 = _mm512_loadu_si512((const void *)(in_row));
                __m512i v1 = _mm512_loadu_si512((const void *)(in_row + 8u));
                if (coef == 1ULL) {
                    acc0 = _mm512_add_epi64(acc0, v0);
                    acc1 = _mm512_add_epi64(acc1, v1);
                } else {
                    __m512i vc = _mm512_set1_epi64((long long)coef);
                    acc0 = _mm512_add_epi64(acc0, _mm512_mullo_epi64(vc, v0));
                    acc1 = _mm512_add_epi64(acc1, _mm512_mullo_epi64(vc, v1));
                }
            }
            _mm512_storeu_si512((void *)(out_row + b), acc0);
            _mm512_storeu_si512((void *)(out_row + b + 8u), acc1);
        }
        for (; b + 8u <= sub_B; b += 8u) {
            __m512i acc = _mm512_setzero_si512();
            for (uint32_t p = p0; p < p1; p++) {
                uint64_t coef = fb->val[p];
                __m512i v = _mm512_loadu_si512((const void *)&S_in[(size_t)fb->col_idx[p] * sub_B + b]);
                if (coef == 1ULL) acc = _mm512_add_epi64(acc, v);
                else acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(_mm512_set1_epi64((long long)coef), v));
            }
            _mm512_storeu_si512((void *)(out_row + b), acc);
        }
#endif
        for (; b < sub_B; b++) {
            uint64_t acc = 0ULL;
            for (uint32_t p = p0; p < p1; p++) acc += fb->val[p] * S_in[(size_t)fb->col_idx[p] * sub_B + b];
            out_row[b] = acc;
        }
    }
}

static void apply_block_contig(
    const GnoV82FusedBlock *fb,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t sub_B,
    uint32_t density_thresh_permille
) {
    uint32_t dens_pm = (uint32_t)((fb->nnz * 1000u) / (GNO_V82_DIM * GNO_V82_DIM));
    if (dens_pm >= density_thresh_permille) {
        apply_dense_contig(fb, S_in, S_out, sub_B);
    } else {
        apply_sparse_contig(fb, S_in, S_out, sub_B);
    }
}

/* Blend S_tmp into S_cur in-place where ((trip_counts[b] >> bit) & 1) */
static void masked_blend_bit(
    uint64_t * __restrict__ S_cur,
    const uint64_t * __restrict__ S_tmp,
    const uint32_t * __restrict__ trip_counts,
    uint32_t bit,
    uint64_t dirty_mask,
    uint32_t B
) {
    uint64_t dm = dirty_mask;
    while (dm) {
        uint32_t r = (uint32_t)__builtin_ctzll(dm);
        dm &= (dm - 1ULL);
        uint64_t *dst = &S_cur[(size_t)r * B];
        const uint64_t *src = &S_tmp[(size_t)r * B];
        uint32_t b = 0u;
#if defined(__AVX512F__)
        for (; b + 8u <= B; b += 8u) {
            __mmask8 m = 0u;
            for (uint32_t lane = 0u; lane < 8u; lane++) {
                if ((trip_counts[b + lane] >> bit) & 1u) m |= (__mmask8)(1u << lane);
            }
            __m512i vd = _mm512_loadu_si512((const void *)(dst + b));
            __m512i vs = _mm512_loadu_si512((const void *)(src + b));
            _mm512_storeu_si512((void *)(dst + b), _mm512_mask_blend_epi64(m, vd, vs));
        }
#endif
        for (; b < B; b++) {
            if ((trip_counts[b] >> bit) & 1u) dst[b] = src[b];
        }
    }
}

/* Gather active subset indices into contiguous S_sub, apply fb, scatter dirty rows back */
static void apply_compacted_subset(
    const GnoV82FusedBlock *fb,
    uint64_t * __restrict__ S_cur,
    uint64_t * __restrict__ S_sub_in,
    uint64_t * __restrict__ S_sub_out,
    const uint32_t * __restrict__ idx_list,
    uint32_t sub_B,
    uint32_t B,
    uint32_t density_thresh_permille
) {
    if (sub_B == 0u) return;
    /* Determine which input columns are actually read by dirty rows */
    uint64_t read_mask = fb->dirty_reg_mask | (1ULL << GNO_V82_CONST_LANE);
    for (uint32_t r = 0u; r < GNO_V82_CONST_LANE; r++) {
        if ((fb->dirty_reg_mask >> r) & 1ULL) {
            for (uint32_t p = fb->row_ptr[r]; p < fb->row_ptr[r + 1u]; p++) {
                read_mask |= (1ULL << fb->col_idx[p]);
            }
        }
    }
    /* Gather needed rows */
    uint64_t rm = read_mask;
    while (rm) {
        uint32_t r = (uint32_t)__builtin_ctzll(rm);
        rm &= (rm - 1ULL);
        const uint64_t *src_row = &S_cur[(size_t)r * B];
        uint64_t *dst_row = &S_sub_in[(size_t)r * sub_B];
        for (uint32_t i = 0u; i < sub_B; i++) {
            dst_row[i] = src_row[idx_list[i]];
        }
    }

    apply_block_contig(fb, S_sub_in, S_sub_out, sub_B, density_thresh_permille);

    /* Scatter only dirty output rows back */
    uint64_t dm = fb->dirty_reg_mask;
    while (dm) {
        uint32_t r = (uint32_t)__builtin_ctzll(dm);
        dm &= (dm - 1ULL);
        uint64_t *dst_row = &S_cur[(size_t)r * B];
        const uint64_t *src_row = &S_sub_out[(size_t)r * sub_B];
        for (uint32_t i = 0u; i < sub_B; i++) {
            dst_row[idx_list[i]] = src_row[i];
        }
    }
}

int gno_v82_run_divergent(
    const GnoV82Instr *prog,
    uint32_t n_instr,
    const uint32_t *trip_counts,
    uint32_t batch_size,
    uint32_t mode,
    const GnoV82Policy *policy_in,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV82BenchResult *out
) {
    if (!prog || !trip_counts || !out || batch_size == 0u) return -1;
    memset(out, 0, sizeof(*out));

    GnoV82Policy pol;
    if (policy_in) {
        pol = *policy_in;
    } else {
        pol.density_thresh_permille = 350u;
        pol.compact_thresh_permille = 650u;
        pol.bucket_max_unique = 8u;
        pol.min_mean_t_for_dyadic = 4u;
        pol.delta_rollback = 1u;
    }

    const uint32_t D = GNO_V82_DIM;
    size_t total_words = (size_t)D * batch_size;
    size_t alloc_bytes = ((total_words * sizeof(uint64_t) + 63u) & ~(size_t)63u);

    uint64_t *S_cur = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint64_t *S_tmp = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint64_t *S_tmp2 = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint32_t *idx_buf = (uint32_t *)aligned_alloc(64, ((batch_size * sizeof(uint32_t) + 63u) & ~(size_t)63u));
    size_t basis_bytes = (((size_t)GNO_V82_MAX_BITS * sizeof(GnoV82FusedBlock) + 63u) & ~(size_t)63u);
    GnoV82FusedBlock *basis = (GnoV82FusedBlock *)aligned_alloc(64, basis_bytes);
    size_t bkt_bytes = (((size_t)GNO_V82_MAX_BUCKETS * sizeof(GnoV82FusedBlock) + 63u) & ~(size_t)63u);
    GnoV82FusedBlock *bkt_mats = (GnoV82FusedBlock *)aligned_alloc(64, bkt_bytes);

    if (!S_cur || !S_tmp || !S_tmp2 || !S_snap || !idx_buf || !basis || !bkt_mats) {
        free(S_cur); free(S_tmp); free(S_tmp2); free(S_snap);
        free(idx_buf); free(basis); free(bkt_mats);
        return -2;
    }
    memset(basis, 0, basis_bytes);
    memset(bkt_mats, 0, bkt_bytes);

    /* Initialize deterministic register state */
    uint64_t rng = (uint64_t)seed * 0x9e3779b97f4a7c15ULL + 1ULL;
    for (uint32_t r = 0u; r < GNO_V82_CONST_LANE; r++) {
        uint64_t *row = &S_cur[(size_t)r * batch_size];
        for (uint32_t b = 0u; b < batch_size; b++) {
            row[b] = splitmix64_v82(&rng);
        }
    }
    for (uint32_t b = 0u; b < batch_size; b++) {
        S_cur[(size_t)GNO_V82_CONST_LANE * batch_size + b] = 1ULL;
    }

    /* Phase 1: Analyze trip_counts, build dyadic basis / buckets, select mode */
    double t_c0 = now_us_v82();
    uint32_t t_max = 0u;
    uint64_t t_sum = 0ULL;
    uint32_t bit_counts[GNO_V82_MAX_BITS];
    memset(bit_counts, 0, sizeof(bit_counts));

    uint32_t unique_t[GNO_V82_MAX_BUCKETS + 1u];
    uint32_t unique_cnt[GNO_V82_MAX_BUCKETS + 1u];
    uint32_t n_unique = 0u;
    int unique_overflow = 0;

    for (uint32_t b = 0u; b < batch_size; b++) {
        uint32_t t = trip_counts[b];
        if (t > t_max) t_max = t;
        t_sum += (uint64_t)t;
        if (t > 0u) {
            uint32_t tmp_t = t;
            uint32_t bit = 0u;
            while (tmp_t > 0u && bit < GNO_V82_MAX_BITS) {
                if (tmp_t & 1u) bit_counts[bit]++;
                tmp_t >>= 1u;
                bit++;
            }
            if (!unique_overflow) {
                uint32_t found = 0u;
                for (uint32_t u = 0u; u < n_unique; u++) {
                    if (unique_t[u] == t) {
                        unique_cnt[u]++;
                        found = 1u;
                        break;
                    }
                }
                if (!found) {
                    if (n_unique < GNO_V82_MAX_BUCKETS) {
                        unique_t[n_unique] = t;
                        unique_cnt[n_unique] = 1u;
                        n_unique++;
                    } else {
                        unique_overflow = 1;
                        n_unique = GNO_V82_MAX_BUCKETS + 1u;
                    }
                }
            }
        }
    }

    uint32_t n_bits = 0u;
    for (uint32_t tmp_t = t_max; tmp_t > 0u && n_bits < GNO_V82_MAX_BITS; tmp_t >>= 1u) {
        n_bits++;
    }
    double mean_t = (double)t_sum / (double)batch_size;

    uint64_t prog_dirty_mask = 0ULL;
    for (uint32_t k = 0u; k < n_instr; k++) {
        if (prog[k].dst < GNO_V82_CONST_LANE) prog_dirty_mask |= (1ULL << prog[k].dst);
        if (prog[k].op == GNO_V82_OP_SWAP && prog[k].src < GNO_V82_CONST_LANE) {
            prog_dirty_mask |= (1ULL << prog[k].src);
        }
    }

    /* Mode selection */
    uint32_t sel_mode = mode;
    if (mode == GNO_V82_MODE_AUTO) {
        if (t_max == 0u || mean_t < (double)pol.min_mean_t_for_dyadic) {
            /* Check if sparse heavy-tail still justifies dyadic even with low mean_t */
            if (t_max >= 32u && (double)n_instr * mean_t >= 256.0) {
                sel_mode = GNO_V82_MODE_DYADIC_COMPACT;
            } else {
                sel_mode = GNO_V82_MODE_SCALAR_DIV;
            }
        } else if (!unique_overflow && n_unique > 0u && n_unique <= pol.bucket_max_unique) {
            /* Bucket unique is optimal when few unique T classes exist */
            sel_mode = GNO_V82_MODE_BUCKET_UNIQUE;
        } else {
            /* Compare compacted work vs full masked work across bits */
            uint64_t sum_bj = 0ULL;
            uint32_t active_bits = 0u;
            for (uint32_t j = 0u; j < n_bits; j++) {
                if (bit_counts[j] > 0u) {
                    sum_bj += bit_counts[j];
                    active_bits++;
                }
            }
            if (active_bits > 0u && sum_bj * 1000ULL <= (uint64_t)active_bits * (uint64_t)batch_size * (uint64_t)pol.compact_thresh_permille) {
                sel_mode = GNO_V82_MODE_DYADIC_COMPACT;
            } else {
                sel_mode = GNO_V82_MODE_DYADIC_MASKED;
            }
        }
    }

    /* If BUCKET_UNIQUE requested explicitly but unique_overflow, fall back cleanly to DYADIC_COMPACT */
    if (sel_mode == GNO_V82_MODE_BUCKET_UNIQUE && (unique_overflow || n_unique == 0u)) {
        sel_mode = (t_max == 0u) ? GNO_V82_MODE_SCALAR_DIV : GNO_V82_MODE_DYADIC_COMPACT;
    }

    /* Build dyadic power basis P_0 = M, P_j = P_{j-1}^2 (mod 2^64) for matrix modes */
    uint32_t mat_muls = 0u;
    if (sel_mode == GNO_V82_MODE_DYADIC_MASKED ||
        sel_mode == GNO_V82_MODE_DYADIC_COMPACT ||
        sel_mode == GNO_V82_MODE_BUCKET_UNIQUE) {
        if (n_bits > 0u) {
            fuse_block_v82(prog, n_instr, &basis[0]);
            prog_dirty_mask |= basis[0].dirty_reg_mask;
            for (uint32_t j = 1u; j < n_bits; j++) {
                matmul64_mod64_v82(basis[j - 1u].dense, basis[j - 1u].dense, basis[j].dense);
                extract_csr_and_meta_v82(&basis[j]);
                prog_dirty_mask |= basis[j].dirty_reg_mask;
                mat_muls++;
            }
        }
        /* For BUCKET_UNIQUE, compose M^{T_u} from the dyadic basis */
        if (sel_mode == GNO_V82_MODE_BUCKET_UNIQUE) {
            uint64_t tmp_mat[GNO_V82_DIM * GNO_V82_DIM] __attribute__((aligned(64)));
            for (uint32_t u = 0u; u < n_unique; u++) {
                uint32_t t = unique_t[u];
                int has_acc = 0;
                for (uint32_t j = 0u; j < n_bits; j++) {
                    if ((t >> j) & 1u) {
                        if (!has_acc) {
                            memcpy(bkt_mats[u].dense, basis[j].dense, sizeof(bkt_mats[u].dense));
                            has_acc = 1;
                        } else {
                            matmul64_mod64_v82(basis[j].dense, bkt_mats[u].dense, tmp_mat);
                            memcpy(bkt_mats[u].dense, tmp_mat, sizeof(tmp_mat));
                            mat_muls++;
                        }
                    }
                }
                extract_csr_and_meta_v82(&bkt_mats[u]);
                prog_dirty_mask |= bkt_mats[u].dirty_reg_mask;
            }
        }
    }
    double t_compile = now_us_v82() - t_c0;

    /* Phase 2: Transactional delta snapshot */
    double t_a0 = now_us_v82();
    uint32_t dirty_regs = (uint32_t)__builtin_popcountll(prog_dirty_mask);
    if (tx_abort_every > 0u) {
        if (pol.delta_rollback && dirty_regs < GNO_V82_DIM) {
            uint64_t dm = prog_dirty_mask;
            while (dm) {
                uint32_t r = (uint32_t)__builtin_ctzll(dm);
                dm &= (dm - 1ULL);
                memcpy(&S_snap[(size_t)r * batch_size], &S_cur[(size_t)r * batch_size], (size_t)batch_size * sizeof(uint64_t));
            }
        } else {
            memcpy(S_snap, S_cur, total_words * sizeof(uint64_t));
            dirty_regs = GNO_V82_DIM;
        }
    }
    double t_snap = now_us_v82() - t_a0;

    /* Phase 3: Execute selected divergent engine */
    double t_e0 = now_us_v82();
    uint64_t applied_ctx_passes = 0ULL;

    if (sel_mode == GNO_V82_MODE_SCALAR_DIV) {
        exec_scalar_divergent(prog, n_instr, trip_counts, S_cur, batch_size);
        applied_ctx_passes = t_sum;
    } else if (sel_mode == GNO_V82_MODE_SIMT_PRED) {
        exec_simt_predicated(prog, n_instr, trip_counts, t_max, S_cur, batch_size);
        applied_ctx_passes = (uint64_t)t_max * (uint64_t)batch_size;
    } else if (sel_mode == GNO_V82_MODE_DYADIC_MASKED) {
        for (uint32_t j = 0u; j < n_bits; j++) {
            if (bit_counts[j] == 0u) continue;
            apply_block_contig(&basis[j], S_cur, S_tmp, batch_size, pol.density_thresh_permille);
            masked_blend_bit(S_cur, S_tmp, trip_counts, j, basis[j].dirty_reg_mask, batch_size);
            applied_ctx_passes += batch_size;
        }
    } else if (sel_mode == GNO_V82_MODE_DYADIC_COMPACT) {
        for (uint32_t j = 0u; j < n_bits; j++) {
            uint32_t bj = bit_counts[j];
            if (bj == 0u) continue;
            if (bj * 1000u <= batch_size * pol.compact_thresh_permille) {
                uint32_t cnt = 0u;
                for (uint32_t b = 0u; b < batch_size; b++) {
                    if ((trip_counts[b] >> j) & 1u) idx_buf[cnt++] = b;
                }
                apply_compacted_subset(&basis[j], S_cur, S_tmp, S_tmp2, idx_buf, cnt, batch_size, pol.density_thresh_permille);
                applied_ctx_passes += cnt;
            } else {
                apply_block_contig(&basis[j], S_cur, S_tmp, batch_size, pol.density_thresh_permille);
                masked_blend_bit(S_cur, S_tmp, trip_counts, j, basis[j].dirty_reg_mask, batch_size);
                applied_ctx_passes += batch_size;
            }
        }
    } else if (sel_mode == GNO_V82_MODE_BUCKET_UNIQUE) {
        for (uint32_t u = 0u; u < n_unique; u++) {
            uint32_t t = unique_t[u];
            uint32_t cnt = 0u;
            for (uint32_t b = 0u; b < batch_size; b++) {
                if (trip_counts[b] == t) idx_buf[cnt++] = b;
            }
            if (cnt == batch_size) {
                apply_block_contig(&bkt_mats[u], S_cur, S_tmp, batch_size, pol.density_thresh_permille);
                uint64_t *sw = S_cur; S_cur = S_tmp; S_tmp = sw;
            } else {
                apply_compacted_subset(&bkt_mats[u], S_cur, S_tmp, S_tmp2, idx_buf, cnt, batch_size, pol.density_thresh_permille);
            }
            applied_ctx_passes += cnt;
        }
    }
    double t_exec = now_us_v82() - t_e0;

    /* Phase 4: Transactional delta rollback */
    double t_r0 = now_us_v82();
    uint32_t aborted = 0u;
    if (tx_abort_every > 0u) {
        if (pol.delta_rollback && dirty_regs < GNO_V82_DIM) {
            uint64_t dm = prog_dirty_mask;
            while (dm) {
                uint32_t r = (uint32_t)__builtin_ctzll(dm);
                dm &= (dm - 1ULL);
                uint64_t *dst_row = &S_cur[(size_t)r * batch_size];
                const uint64_t *src_row = &S_snap[(size_t)r * batch_size];
                for (uint32_t b = 0u; b < batch_size; b += tx_abort_every) {
                    dst_row[b] = src_row[b];
                }
            }
            aborted = (batch_size + tx_abort_every - 1u) / tx_abort_every;
        } else {
            for (uint32_t b = 0u; b < batch_size; b += tx_abort_every) {
                for (uint32_t r = 0u; r < D; r++) {
                    S_cur[(size_t)r * batch_size + b] = S_snap[(size_t)r * batch_size + b];
                }
                aborted++;
            }
        }
    }
    double t_abort = t_snap + (now_us_v82() - t_r0);

    uint64_t x = 0ULL;
    for (size_t i = 0u; i < total_words; i++) {
        x ^= S_cur[i] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
    }

    out->mode_requested = mode;
    out->mode_selected = sel_mode;
    out->n_instr = n_instr;
    out->batch_size = batch_size;
    out->t_max = t_max;
    out->n_unique_t = n_unique;
    out->n_dyadic_bits = n_bits;
    out->mat_muls_basis = mat_muls;
    out->dirty_regs = dirty_regs;
    out->mean_t = mean_t;
    out->eff_passes = (double)applied_ctx_passes / (double)batch_size;
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->tx_abort_us = t_abort;
    out->total_us = ((mode == GNO_V82_MODE_SCALAR_DIV || mode == GNO_V82_MODE_SIMT_PRED) ? 0.0 : t_compile) + t_exec + t_abort;
    out->g_eff_ops_per_sec = ((double)t_sum * (double)n_instr) / (out->total_us * 1e3);
    out->state_xor_64 = x;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    out->tx_aborted = aborted;

    free(S_cur); free(S_tmp); free(S_tmp2); free(S_snap);
    free(idx_buf); free(basis); free(bkt_mats);
    return 0;
}
