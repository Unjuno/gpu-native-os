#define _POSIX_C_SOURCE 200809L
#include "gno_v81_hybrid_isa.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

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

static void extract_csr_and_meta(GnoV81FusedBlock *out) {
    const uint32_t D = GNO_V81_DIM;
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
            if (out->col_idx[rstart] != r) {
                dirty_mask |= (1ULL << r);
            }
        } else {
            dirty_mask |= (1ULL << r);
        }
    }
    out->nnz = nnz;
    out->id_rows = id_rows;
    out->active_nnz = (nnz > id_rows) ? (nnz - id_rows) : 0u;
    out->dirty_reg_mask = dirty_mask & ~(1ULL << GNO_V81_CONST_LANE);
}

/* v8.0-compatible scalar block fuser */
void gno_v81_fuse_block_scalar(const GnoV81Instr *prog, uint32_t n_instr, GnoV81FusedBlock *out) {
    const uint32_t D = GNO_V81_DIM;
    memset(out->dense, 0, sizeof(out->dense));
    for (uint32_t i = 0u; i < D; i++) {
        out->dense[i * D + i] = 1ULL;
    }
    for (uint32_t k = 0u; k < n_instr; k++) {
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
                if (src < D) for (uint32_t c = 0u; c < D; c++) rd[c] += rs[c];
                break;
            case GNO_V81_OP_SUB:
                if (src < D) for (uint32_t c = 0u; c < D; c++) rd[c] -= rs[c];
                break;
            case GNO_V81_OP_ADDI:
                rd[GNO_V81_CONST_LANE] += imm;
                break;
            case GNO_V81_OP_MULI:
                for (uint32_t c = 0u; c < D; c++) rd[c] *= imm;
                break;
            case GNO_V81_OP_MAC:
                if (src < D) for (uint32_t c = 0u; c < D; c++) rd[c] += imm * rs[c];
                break;
            case GNO_V81_OP_SWAP:
                if (dst != src && src < GNO_V81_CONST_LANE) {
                    uint64_t *rs_mut = &out->dense[src * D];
                    for (uint32_t c = 0u; c < D; c++) {
                        uint64_t t = rd[c]; rd[c] = rs_mut[c]; rs_mut[c] = t;
                    }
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
    extract_csr_and_meta(out);
}

/* v8.1 H2: AVX-512DQ vectorized O(K * D / 8) algebraic block fuser */
void gno_v81_fuse_block_vec(const GnoV81Instr *prog, uint32_t n_instr, GnoV81FusedBlock *out) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const uint32_t D = GNO_V81_DIM;
    memset(out->dense, 0, sizeof(out->dense));
    for (uint32_t i = 0u; i < D; i++) {
        out->dense[i * D + i] = 1ULL;
    }
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V81_CONST_LANE) continue;
        uint64_t *rd = &out->dense[dst * D];
        const uint64_t *rs = &out->dense[src * D];
        switch (op) {
            case GNO_V81_OP_MOV:
                if (dst != src && src < D) {
                    for (uint32_t c = 0u; c < D; c += 8u) {
                        _mm512_storeu_si512((void *)(rd + c), _mm512_loadu_si512((const void *)(rs + c)));
                    }
                }
                break;
            case GNO_V81_OP_ADD:
                if (src < D) {
                    for (uint32_t c = 0u; c < D; c += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(rd + c));
                        __m512i vs = _mm512_loadu_si512((const void *)(rs + c));
                        _mm512_storeu_si512((void *)(rd + c), _mm512_add_epi64(vd, vs));
                    }
                }
                break;
            case GNO_V81_OP_SUB:
                if (src < D) {
                    for (uint32_t c = 0u; c < D; c += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(rd + c));
                        __m512i vs = _mm512_loadu_si512((const void *)(rs + c));
                        _mm512_storeu_si512((void *)(rd + c), _mm512_sub_epi64(vd, vs));
                    }
                }
                break;
            case GNO_V81_OP_ADDI:
                rd[GNO_V81_CONST_LANE] += imm;
                break;
            case GNO_V81_OP_MULI: {
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (uint32_t c = 0u; c < D; c += 8u) {
                    __m512i vd = _mm512_loadu_si512((const void *)(rd + c));
                    _mm512_storeu_si512((void *)(rd + c), _mm512_mullo_epi64(vd, vi));
                }
                break;
            }
            case GNO_V81_OP_MAC:
                if (src < D) {
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (uint32_t c = 0u; c < D; c += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(rd + c));
                        __m512i vs = _mm512_loadu_si512((const void *)(rs + c));
                        _mm512_storeu_si512((void *)(rd + c), _mm512_add_epi64(vd, _mm512_mullo_epi64(vi, vs)));
                    }
                }
                break;
            case GNO_V81_OP_SWAP:
                if (dst != src && src < GNO_V81_CONST_LANE) {
                    uint64_t *rs_mut = &out->dense[src * D];
                    for (uint32_t c = 0u; c < D; c += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(rd + c));
                        __m512i vs = _mm512_loadu_si512((const void *)(rs_mut + c));
                        _mm512_storeu_si512((void *)(rd + c), vs);
                        _mm512_storeu_si512((void *)(rs_mut + c), vd);
                    }
                }
                break;
            case GNO_V81_OP_LOADI: {
                __m512i vz = _mm512_setzero_si512();
                for (uint32_t c = 0u; c < D; c += 8u) {
                    _mm512_storeu_si512((void *)(rd + c), vz);
                }
                rd[GNO_V81_CONST_LANE] = imm;
                break;
            }
            default:
                break;
        }
    }
    extract_csr_and_meta(out);
#else
    gno_v81_fuse_block_scalar(prog, n_instr, out);
#endif
}

/* Exact sparse-aware 64x64 modular matrix multiplication C = A * B (mod 2^64) */
static void matmul64_mod64(
    const uint64_t * __restrict__ A,
    const uint64_t * __restrict__ B,
    uint64_t * __restrict__ C
) {
    const uint32_t D = GNO_V81_DIM;
    memset(C, 0, (size_t)D * D * sizeof(uint64_t));
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (uint32_t i = 0u; i < D; i++) {
        const uint64_t *ai = &A[i * D];
        uint64_t *ci = &C[i * D];
        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512();
        __m512i acc3 = _mm512_setzero_si512();
        __m512i acc4 = _mm512_setzero_si512();
        __m512i acc5 = _mm512_setzero_si512();
        __m512i acc6 = _mm512_setzero_si512();
        __m512i acc7 = _mm512_setzero_si512();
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
            for (uint32_t j = 0u; j < D; j++) {
                ci[j] += aik * bk[j];
            }
        }
    }
#endif
}

/* v8.1 H3: O(log T) Exact Binary Matrix Exponentiation M^T (mod 2^64) */
void gno_v81_matpow_mod64(
    const GnoV81FusedBlock *in_blk,
    uint32_t exponent,
    GnoV81FusedBlock *out_blk,
    uint32_t *out_muls
) {
    const uint32_t D = GNO_V81_DIM;
    uint32_t muls = 0u;
    if (exponent == 0u) {
        memset(out_blk->dense, 0, sizeof(out_blk->dense));
        for (uint32_t i = 0u; i < D; i++) out_blk->dense[i * D + i] = 1ULL;
        extract_csr_and_meta(out_blk);
        if (out_muls) *out_muls = 0u;
        return;
    }
    if (exponent == 1u) {
        memcpy(out_blk, in_blk, sizeof(*out_blk));
        if (out_muls) *out_muls = 0u;
        return;
    }

    uint64_t base[GNO_V81_DIM * GNO_V81_DIM] __attribute__((aligned(64)));
    uint64_t res[GNO_V81_DIM * GNO_V81_DIM] __attribute__((aligned(64)));
    uint64_t tmp[GNO_V81_DIM * GNO_V81_DIM] __attribute__((aligned(64)));

    memcpy(base, in_blk->dense, sizeof(base));
    int has_res = 0;
    uint32_t e = exponent;
    while (e > 0u) {
        if (e & 1u) {
            if (!has_res) {
                memcpy(res, base, sizeof(res));
                has_res = 1;
            } else {
                matmul64_mod64(base, res, tmp);
                memcpy(res, tmp, sizeof(res));
                muls++;
            }
        }
        e >>= 1u;
        if (e > 0u) {
            matmul64_mod64(base, base, tmp);
            memcpy(base, tmp, sizeof(base));
            muls++;
        }
    }
    memcpy(out_blk->dense, res, sizeof(res));
    extract_csr_and_meta(out_blk);
    if (out_muls) *out_muls = muls;
}

/* Level 0: Elementary-SoA execution supporting all 16 affine + non-linear opcodes */
static void exec_elementary_range_soa(
    const GnoV81Instr *prog,
    uint32_t start,
    uint32_t len,
    uint64_t * __restrict__ S,
    uint32_t B
) {
    for (uint32_t k = 0u; k < len; k++) {
        uint8_t op = prog[start + k].op;
        uint32_t dst = prog[start + k].dst;
        uint32_t src = prog[start + k].src;
        uint64_t imm = prog[start + k].imm;
        if (dst >= GNO_V81_CONST_LANE) continue;
        uint64_t *rd = &S[(size_t)dst * B];
        uint64_t *rs = &S[(size_t)src * B];

        switch (op) {
            case GNO_V81_OP_MOV:
                if (dst != src && src < GNO_V81_DIM) memcpy(rd, rs, (size_t)B * sizeof(uint64_t));
                break;
            case GNO_V81_OP_ADD:
                if (src < GNO_V81_DIM) {
                    uint32_t b = 0u;
#if defined(__AVX512F__)
                    for (; b + 8u <= B; b += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(rd + b));
                        __m512i vs = _mm512_loadu_si512((const void *)(rs + b));
                        _mm512_storeu_si512((void *)(rd + b), _mm512_add_epi64(vd, vs));
                    }
#endif
                    for (; b < B; b++) rd[b] += rs[b];
                }
                break;
            case GNO_V81_OP_SUB:
                if (src < GNO_V81_DIM) {
                    uint32_t b = 0u;
#if defined(__AVX512F__)
                    for (; b + 8u <= B; b += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(rd + b));
                        __m512i vs = _mm512_loadu_si512((const void *)(rs + b));
                        _mm512_storeu_si512((void *)(rd + b), _mm512_sub_epi64(vd, vs));
                    }
#endif
                    for (; b < B; b++) rd[b] -= rs[b];
                }
                break;
            case GNO_V81_OP_ADDI: {
                uint32_t b = 0u;
#if defined(__AVX512F__)
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= B; b += 8u) {
                    _mm512_storeu_si512((void *)(rd + b), _mm512_add_epi64(_mm512_loadu_si512((const void *)(rd + b)), vi));
                }
#endif
                for (; b < B; b++) rd[b] += imm;
                break;
            }
            case GNO_V81_OP_MULI: {
                uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= B; b += 8u) {
                    _mm512_storeu_si512((void *)(rd + b), _mm512_mullo_epi64(_mm512_loadu_si512((const void *)(rd + b)), vi));
                }
#endif
                for (; b < B; b++) rd[b] *= imm;
                break;
            }
            case GNO_V81_OP_MAC:
                if (src < GNO_V81_DIM) {
                    uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; b + 8u <= B; b += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(rd + b));
                        __m512i vs = _mm512_loadu_si512((const void *)(rs + b));
                        _mm512_storeu_si512((void *)(rd + b), _mm512_add_epi64(vd, _mm512_mullo_epi64(vi, vs)));
                    }
#endif
                    for (; b < B; b++) rd[b] += imm * rs[b];
                }
                break;
            case GNO_V81_OP_SWAP:
                if (dst != src && src < GNO_V81_CONST_LANE) {
                    uint32_t b = 0u;
#if defined(__AVX512F__)
                    for (; b + 8u <= B; b += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(rd + b));
                        __m512i vs = _mm512_loadu_si512((const void *)(rs + b));
                        _mm512_storeu_si512((void *)(rd + b), vs);
                        _mm512_storeu_si512((void *)(rs + b), vd);
                    }
#endif
                    for (; b < B; b++) {
                        uint64_t t = rd[b]; rd[b] = rs[b]; rs[b] = t;
                    }
                }
                break;
            case GNO_V81_OP_LOADI: {
                uint32_t b = 0u;
#if defined(__AVX512F__)
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= B; b += 8u) _mm512_storeu_si512((void *)(rd + b), vi);
#endif
                for (; b < B; b++) rd[b] = imm;
                break;
            }
            case GNO_V81_OP_XOR:
                if (src < GNO_V81_DIM) {
                    uint32_t b = 0u;
#if defined(__AVX512F__)
                    for (; b + 8u <= B; b += 8u) {
                        _mm512_storeu_si512((void *)(rd + b), _mm512_xor_si512(_mm512_loadu_si512((const void *)(rd + b)), _mm512_loadu_si512((const void *)(rs + b))));
                    }
#endif
                    for (; b < B; b++) rd[b] ^= rs[b];
                }
                break;
            case GNO_V81_OP_XORI: {
                uint32_t b = 0u;
#if defined(__AVX512F__)
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= B; b += 8u) {
                    _mm512_storeu_si512((void *)(rd + b), _mm512_xor_si512(_mm512_loadu_si512((const void *)(rd + b)), vi));
                }
#endif
                for (; b < B; b++) rd[b] ^= imm;
                break;
            }
            case GNO_V81_OP_AND:
                if (src < GNO_V81_DIM) {
                    uint32_t b = 0u;
#if defined(__AVX512F__)
                    for (; b + 8u <= B; b += 8u) {
                        _mm512_storeu_si512((void *)(rd + b), _mm512_and_si512(_mm512_loadu_si512((const void *)(rd + b)), _mm512_loadu_si512((const void *)(rs + b))));
                    }
#endif
                    for (; b < B; b++) rd[b] &= rs[b];
                }
                break;
            case GNO_V81_OP_ANDI: {
                uint32_t b = 0u;
#if defined(__AVX512F__)
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= B; b += 8u) {
                    _mm512_storeu_si512((void *)(rd + b), _mm512_and_si512(_mm512_loadu_si512((const void *)(rd + b)), vi));
                }
#endif
                for (; b < B; b++) rd[b] &= imm;
                break;
            }
            case GNO_V81_OP_OR:
                if (src < GNO_V81_DIM) {
                    uint32_t b = 0u;
#if defined(__AVX512F__)
                    for (; b + 8u <= B; b += 8u) {
                        _mm512_storeu_si512((void *)(rd + b), _mm512_or_si512(_mm512_loadu_si512((const void *)(rd + b)), _mm512_loadu_si512((const void *)(rs + b))));
                    }
#endif
                    for (; b < B; b++) rd[b] |= rs[b];
                }
                break;
            case GNO_V81_OP_SHLI: {
                unsigned int sh = (unsigned int)(imm & 63ULL);
                uint32_t b = 0u;
#if defined(__AVX512F__)
                for (; b + 8u <= B; b += 8u) {
                    _mm512_storeu_si512((void *)(rd + b), _mm512_slli_epi64(_mm512_loadu_si512((const void *)(rd + b)), sh));
                }
#endif
                for (; b < B; b++) rd[b] <<= sh;
                break;
            }
            case GNO_V81_OP_SHRI: {
                unsigned int sh = (unsigned int)(imm & 63ULL);
                uint32_t b = 0u;
#if defined(__AVX512F__)
                for (; b + 8u <= B; b += 8u) {
                    _mm512_storeu_si512((void *)(rd + b), _mm512_srli_epi64(_mm512_loadu_si512((const void *)(rd + b)), sh));
                }
#endif
                for (; b < B; b++) rd[b] >>= sh;
                break;
            }
            case GNO_V81_OP_CMOV_LT:
                if (src < GNO_V81_DIM) {
                    uint32_t b = 0u;
#if defined(__AVX512F__)
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; b + 8u <= B; b += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(rd + b));
                        __m512i vs = _mm512_loadu_si512((const void *)(rs + b));
                        __mmask8 m = _mm512_cmplt_epu64_mask(vd, vs);
                        _mm512_storeu_si512((void *)(rd + b), _mm512_mask_blend_epi64(m, vd, vi));
                    }
#endif
                    for (; b < B; b++) rd[b] = (rd[b] < rs[b]) ? imm : rd[b];
                }
                break;
            default:
                break;
        }
    }
}

/* v8.0-compatible 8-wide Sparse-CSR kernel */
static void exec_sparse_csr_v80(
    const GnoV81FusedBlock *fb,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t B
) {
    const uint32_t D = GNO_V81_DIM;
    for (uint32_t r = 0u; r < D; r++) {
        uint32_t p0 = fb->row_ptr[r];
        uint32_t p1 = fb->row_ptr[r + 1u];
        uint64_t *out_row = &S_out[(size_t)r * B];
        if (p0 == p1) { memset(out_row, 0, (size_t)B * sizeof(uint64_t)); continue; }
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
                if (coef == 1ULL) acc = _mm512_add_epi64(acc, vin);
                else acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(_mm512_set1_epi64((long long)coef), vin));
            }
            _mm512_storeu_si512((void *)&out_row[b], acc);
        }
#endif
        for (; b < B; b++) {
            uint64_t acc = 0ULL;
            for (uint32_t p = p0; p < p1; p++) acc += fb->val[p] * S_in[(size_t)fb->col_idx[p] * B + b];
            out_row[b] = acc;
        }
    }
}

/* v8.1 H2: 16-wide (2x ZMM) Sparse-CSR SIMD kernel */
static void exec_sparse_csr_v81(
    const GnoV81FusedBlock *fb,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t B
) {
    const uint32_t D = GNO_V81_DIM;
    for (uint32_t r = 0u; r < D; r++) {
        uint32_t p0 = fb->row_ptr[r];
        uint32_t p1 = fb->row_ptr[r + 1u];
        uint64_t *out_row = &S_out[(size_t)r * B];
        if (p0 == p1) { memset(out_row, 0, (size_t)B * sizeof(uint64_t)); continue; }
        if (p1 == p0 + 1u && fb->val[p0] == 1ULL) {
            memcpy(out_row, &S_in[(size_t)fb->col_idx[p0] * B], (size_t)B * sizeof(uint64_t));
            continue;
        }
        uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        for (; b + 16u <= B; b += 16u) {
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            for (uint32_t p = p0; p < p1; p++) {
                const uint64_t *in_row = &S_in[(size_t)fb->col_idx[p] * B + b];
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
        for (; b + 8u <= B; b += 8u) {
            __m512i acc = _mm512_setzero_si512();
            for (uint32_t p = p0; p < p1; p++) {
                uint64_t coef = fb->val[p];
                __m512i v = _mm512_loadu_si512((const void *)&S_in[(size_t)fb->col_idx[p] * B + b]);
                if (coef == 1ULL) acc = _mm512_add_epi64(acc, v);
                else acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(_mm512_set1_epi64((long long)coef), v));
            }
            _mm512_storeu_si512((void *)(out_row + b), acc);
        }
#endif
        for (; b < B; b++) {
            uint64_t acc = 0ULL;
            for (uint32_t p = p0; p < p1; p++) acc += fb->val[p] * S_in[(size_t)fb->col_idx[p] * B + b];
            out_row[b] = acc;
        }
    }
}

/* v8.0-compatible 4x8 Dense AVX-512DQ GEMM kernel */
static void exec_dense_v80(
    const GnoV81FusedBlock *fb,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t B
) {
    const uint32_t D = GNO_V81_DIM;
    const uint64_t *M = fb->dense;
    uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; b + 8u <= B; b += 8u) {
        for (uint32_t r = 0u; r < D; r += 4u) {
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512();
            __m512i a3 = _mm512_setzero_si512();
            const uint64_t *m0 = &M[(r + 0u) * D];
            const uint64_t *m1 = &M[(r + 1u) * D];
            const uint64_t *m2 = &M[(r + 2u) * D];
            const uint64_t *m3 = &M[(r + 3u) * D];
            for (uint32_t c = 0u; c < D; c++) {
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
        for (uint32_t r = 0u; r < D; r++) {
            uint64_t acc = 0ULL;
            const uint64_t *mr = &M[r * D];
            for (uint32_t c = 0u; c < D; c++) acc += mr[c] * S_in[(size_t)c * B + b];
            S_out[(size_t)r * B + b] = acc;
        }
    }
}

/* v8.1 H2: 8x16 Register-Blocked Dense AVX-512DQ GEMM (16 ZMM accumulators, 2x S_in + 2x M reuse) */
static void exec_dense_v81(
    const GnoV81FusedBlock *fb,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t B
) {
    const uint32_t D = GNO_V81_DIM;
    const uint64_t *M = fb->dense;
    uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; b + 16u <= B; b += 16u) {
        for (uint32_t r = 0u; r < D; r += 8u) {
            __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512();
            __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512();
            __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512();
            __m512i a30 = _mm512_setzero_si512(), a31 = _mm512_setzero_si512();
            __m512i a40 = _mm512_setzero_si512(), a41 = _mm512_setzero_si512();
            __m512i a50 = _mm512_setzero_si512(), a51 = _mm512_setzero_si512();
            __m512i a60 = _mm512_setzero_si512(), a61 = _mm512_setzero_si512();
            __m512i a70 = _mm512_setzero_si512(), a71 = _mm512_setzero_si512();
            const uint64_t *m0 = &M[(r + 0u) * D];
            const uint64_t *m1 = &M[(r + 1u) * D];
            const uint64_t *m2 = &M[(r + 2u) * D];
            const uint64_t *m3 = &M[(r + 3u) * D];
            const uint64_t *m4 = &M[(r + 4u) * D];
            const uint64_t *m5 = &M[(r + 5u) * D];
            const uint64_t *m6 = &M[(r + 6u) * D];
            const uint64_t *m7 = &M[(r + 7u) * D];
            for (uint32_t c = 0u; c < D; c++) {
                const uint64_t *sc = &S_in[(size_t)c * B + b];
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
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 0u) * B + b], a00);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 0u) * B + b + 8u], a01);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 1u) * B + b], a10);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 1u) * B + b + 8u], a11);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 2u) * B + b], a20);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 2u) * B + b + 8u], a21);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 3u) * B + b], a30);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 3u) * B + b + 8u], a31);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 4u) * B + b], a40);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 4u) * B + b + 8u], a41);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 5u) * B + b], a50);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 5u) * B + b + 8u], a51);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 6u) * B + b], a60);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 6u) * B + b + 8u], a61);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 7u) * B + b], a70);
            _mm512_storeu_si512((void *)&S_out[(size_t)(r + 7u) * B + b + 8u], a71);
        }
    }
    for (; b + 8u <= B; b += 8u) {
        for (uint32_t r = 0u; r < D; r += 4u) {
            __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
            const uint64_t *m0 = &M[(r + 0u) * D], *m1 = &M[(r + 1u) * D];
            const uint64_t *m2 = &M[(r + 2u) * D], *m3 = &M[(r + 3u) * D];
            for (uint32_t c = 0u; c < D; c++) {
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
        for (uint32_t r = 0u; r < D; r++) {
            uint64_t acc = 0ULL;
            const uint64_t *mr = &M[r * D];
            for (uint32_t c = 0u; c < D; c++) acc += mr[c] * S_in[(size_t)c * B + b];
            S_out[(size_t)r * B + b] = acc;
        }
    }
}

typedef struct {
    uint32_t is_affine;
    uint32_t start;
    uint32_t len;
    uint32_t sel_mode;
    GnoV81FusedBlock fb;
} V81Segment;

static uint32_t select_tier_for_block(
    uint32_t req_mode,
    uint32_t eff_instr,
    const GnoV81FusedBlock *fb,
    const GnoV81Policy *pol
) {
    if (req_mode == GNO_V81_EXEC_SCALAR) return GNO_V81_EXEC_SCALAR;
    if (req_mode == GNO_V81_EXEC_SPARSE_CSR) return GNO_V81_EXEC_SPARSE_CSR;
    if (req_mode == GNO_V81_EXEC_DENSE_SIMD) return GNO_V81_EXEC_DENSE_SIMD;
    /* Auto / v80_compat 3-tier algebraic fill-in & density cost model */
    uint32_t dens_pm = (uint32_t)((fb->nnz * 1000u) / (GNO_V81_DIM * GNO_V81_DIM));
    if (eff_instr <= fb->active_nnz + pol->fillin_bias) {
        return GNO_V81_EXEC_SCALAR;
    }
    if (dens_pm >= pol->density_thresh_permille) {
        return GNO_V81_EXEC_DENSE_SIMD;
    }
    return GNO_V81_EXEC_SPARSE_CSR;
}

int gno_v81_run_bench(
    const GnoV81Instr *prog,
    uint32_t n_instr,
    uint32_t loop_iters,
    uint32_t batch_size,
    uint32_t mode,
    const GnoV81Policy *policy_in,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV81BenchResult *out
) {
    if (!prog || !out || batch_size == 0u || loop_iters == 0u) return -1;
    memset(out, 0, sizeof(*out));

    GnoV81Policy pol;
    if (policy_in) {
        pol = *policy_in;
    } else {
        pol.density_thresh_permille = 350u;
        pol.fillin_bias = 16u;
        pol.pow_mode = GNO_V81_POW_AUTO;
        pol.pow_min_iters = 4u;
        pol.delta_rollback = 1u;
    }
    const int is_v80_compat = (mode == GNO_V81_EXEC_V80_COMPAT);
    if (is_v80_compat) {
        pol.pow_mode = GNO_V81_POW_OFF;
        pol.delta_rollback = 0u;
    }

    const uint32_t D = GNO_V81_DIM;
    size_t total_words = (size_t)D * batch_size;
    size_t alloc_bytes = ((total_words * sizeof(uint64_t) + 63u) & ~(size_t)63u);

    uint64_t *S_a = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint64_t *S_b = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, alloc_bytes);
    size_t segs_bytes = (((size_t)GNO_V81_MAX_SEGMENTS * sizeof(V81Segment) + 63u) & ~(size_t)63u);
    V81Segment *segs = (V81Segment *)aligned_alloc(64, segs_bytes);
    if (segs) memset(segs, 0, segs_bytes);
    if (!S_a || !S_b || !S_snap || !segs) {
        free(S_a); free(S_b); free(S_snap); free(segs);
        return -2;
    }

    uint64_t rng = (uint64_t)seed * 0x9e3779b97f4a7c15ULL + 1ULL;
    for (uint32_t r = 0u; r < GNO_V81_CONST_LANE; r++) {
        uint64_t *row = &S_a[(size_t)r * batch_size];
        for (uint32_t b = 0u; b < batch_size; b++) {
            row[b] = splitmix64_v81(&rng);
        }
    }
    for (uint32_t b = 0u; b < batch_size; b++) {
        S_a[(size_t)GNO_V81_CONST_LANE * batch_size + b] = 1ULL;
    }

    /* Phase 1: Segment program into maximal affine vs non-linear runs & fuse */
    double t_c0 = now_us_v81();
    uint32_t n_segs = 0u;
    uint32_t n_affine_segs = 0u;
    uint32_t n_nonlin_ops = 0u;
    uint64_t prog_dirty_mask = 0ULL;

    uint32_t idx = 0u;
    while (idx < n_instr && n_segs < GNO_V81_MAX_SEGMENTS) {
        uint32_t is_aff = (prog[idx].op <= GNO_V81_OP_LOADI) ? 1u : 0u;
        uint32_t st = idx;
        while (idx < n_instr && (((prog[idx].op <= GNO_V81_OP_LOADI) ? 1u : 0u) == is_aff)) {
            if (!is_aff) {
                n_nonlin_ops++;
                if (prog[idx].dst < GNO_V81_CONST_LANE) prog_dirty_mask |= (1ULL << prog[idx].dst);
            }
            idx++;
        }
        V81Segment *sg = &segs[n_segs++];
        sg->is_affine = is_aff;
        sg->start = st;
        sg->len = idx - st;
        if (is_aff) {
            n_affine_segs++;
            uint64_t seg_dirty = 0ULL;
            for (uint32_t k = st; k < st + sg->len; k++) {
                if (prog[k].dst < GNO_V81_CONST_LANE) seg_dirty |= (1ULL << prog[k].dst);
                if (prog[k].op == GNO_V81_OP_SWAP && prog[k].src < GNO_V81_CONST_LANE) {
                    seg_dirty |= (1ULL << prog[k].src);
                }
            }
            prog_dirty_mask |= seg_dirty;

            /* First-principles pre-fusion algebraic gate (AUTO mode only):
             * Skip O(D^2) matrix fusion when a segment cannot amortize fill-in
             * over scalar execution (and is not eligible for M^T loop powering). */
            int skip_fuse = (mode == GNO_V81_EXEC_SCALAR);
            if (!skip_fuse && mode == GNO_V81_EXEC_AUTO && !is_v80_compat) {
                int can_pow = (st == 0u && idx == n_instr && loop_iters >= pol.pow_min_iters && pol.pow_mode != GNO_V81_POW_OFF);
                if (!can_pow) {
                    uint32_t d_cnt = (uint32_t)__builtin_popcountll(seg_dirty);
                    uint32_t half_d2 = (d_cnt * d_cnt) / 2u;
                    if (sg->len < 64u || (sg->len < half_d2 && sg->len < 1536u)) {
                        skip_fuse = 1;
                    }
                }
            }

            if (!skip_fuse) {
                if (is_v80_compat) gno_v81_fuse_block_scalar(prog + st, sg->len, &sg->fb);
                else               gno_v81_fuse_block_vec(prog + st, sg->len, &sg->fb);
                prog_dirty_mask |= sg->fb.dirty_reg_mask;
            } else {
                sg->fb.dim = 0u; /* marks unfused -> must execute scalar */
            }
        }
    }

    uint32_t used_pow = 0u;
    uint32_t pow_muls = 0u;
    uint32_t exec_loops = loop_iters;

    /* Pure-affine loop collapse via O(log T) binary matrix exponentiation M^T */
    if (n_segs == 1u && segs[0].is_affine && segs[0].fb.dim == GNO_V81_DIM && loop_iters > 1u && mode != GNO_V81_EXEC_SCALAR) {
        int do_pow = 0;
        if (pol.pow_mode == GNO_V81_POW_FORCE) {
            do_pow = 1;
        } else if (pol.pow_mode == GNO_V81_POW_AUTO && loop_iters >= pol.pow_min_iters) {
            /* Compare O(log T * D^3) matpow + 1 apply vs T applies across B contexts */
            uint32_t log_t = 0u;
            for (uint32_t e = loop_iters; e > 1u; e >>= 1u) log_t++;
            uint64_t pow_work = (uint64_t)(log_t + 1u) * (uint64_t)segs[0].fb.nnz * 64ULL;
            uint64_t seq_work = (uint64_t)loop_iters * (uint64_t)segs[0].fb.active_nnz * (uint64_t)batch_size;
            if (pow_work < seq_work) do_pow = 1;
        }
        if (do_pow) {
            GnoV81FusedBlock pow_blk;
            gno_v81_matpow_mod64(&segs[0].fb, loop_iters, &pow_blk, &pow_muls);
            segs[0].fb = pow_blk;
            prog_dirty_mask |= pow_blk.dirty_reg_mask;
            used_pow = 1u;
            exec_loops = 1u;
        }
    }

    for (uint32_t s = 0u; s < n_segs; s++) {
        if (segs[s].is_affine && segs[s].fb.dim == GNO_V81_DIM) {
            uint32_t eff_k = used_pow ? (segs[s].len * loop_iters) : segs[s].len;
            uint32_t req = is_v80_compat ? GNO_V81_EXEC_AUTO : mode;
            uint32_t sel = select_tier_for_block(req, eff_k, &segs[s].fb, &pol);
            if (used_pow && sel == GNO_V81_EXEC_SCALAR) {
                uint32_t dens_pm = (uint32_t)((segs[s].fb.nnz * 1000u) / (GNO_V81_DIM * GNO_V81_DIM));
                sel = (dens_pm >= pol.density_thresh_permille) ? GNO_V81_EXEC_DENSE_SIMD : GNO_V81_EXEC_SPARSE_CSR;
            }
            segs[s].sel_mode = sel;
        } else {
            segs[s].sel_mode = GNO_V81_EXEC_SCALAR;
        }
    }
    double t_compile = now_us_v81() - t_c0;

    /* Phase 2: Transactional snapshot (delta dirty-reg-mask vs full snapshot) */
    double t_a0 = now_us_v81();
    uint32_t dirty_regs = (uint32_t)__builtin_popcountll(prog_dirty_mask);
    if (tx_abort_every > 0u) {
        if (pol.delta_rollback && dirty_regs < GNO_V81_DIM) {
            uint64_t dm = prog_dirty_mask;
            while (dm) {
                uint32_t r = (uint32_t)__builtin_ctzll(dm);
                dm &= (dm - 1ULL);
                memcpy(&S_snap[(size_t)r * batch_size], &S_a[(size_t)r * batch_size], (size_t)batch_size * sizeof(uint64_t));
            }
        } else {
            memcpy(S_snap, S_a, total_words * sizeof(uint64_t));
            dirty_regs = GNO_V81_DIM;
        }
    }
    double t_snap = now_us_v81() - t_a0;

    /* Phase 3: Execute compiled segment plan */
    double t_e0 = now_us_v81();
    uint64_t *cur = S_a;
    uint64_t *nxt = S_b;
    for (uint32_t it = 0u; it < exec_loops; it++) {
        for (uint32_t s = 0u; s < n_segs; s++) {
            const V81Segment *sg = &segs[s];
            if (!sg->is_affine || sg->sel_mode == GNO_V81_EXEC_SCALAR) {
                exec_elementary_range_soa(prog, sg->start, sg->len, cur, batch_size);
            } else if (sg->sel_mode == GNO_V81_EXEC_SPARSE_CSR) {
                if (is_v80_compat) exec_sparse_csr_v80(&sg->fb, cur, nxt, batch_size);
                else               exec_sparse_csr_v81(&sg->fb, cur, nxt, batch_size);
                uint64_t *tmp_p = cur; cur = nxt; nxt = tmp_p;
            } else {
                if (is_v80_compat) exec_dense_v80(&sg->fb, cur, nxt, batch_size);
                else               exec_dense_v81(&sg->fb, cur, nxt, batch_size);
                uint64_t *tmp_p = cur; cur = nxt; nxt = tmp_p;
            }
        }
    }
    double t_exec = now_us_v81() - t_e0;

    /* Phase 4: Transactional rollback for aborted task contexts */
    double t_r0 = now_us_v81();
    uint32_t aborted = 0u;
    if (tx_abort_every > 0u) {
        if (pol.delta_rollback && dirty_regs < GNO_V81_DIM) {
            uint64_t dm = prog_dirty_mask;
            while (dm) {
                uint32_t r = (uint32_t)__builtin_ctzll(dm);
                dm &= (dm - 1ULL);
                uint64_t *dst_row = &cur[(size_t)r * batch_size];
                const uint64_t *src_row = &S_snap[(size_t)r * batch_size];
                for (uint32_t b = 0u; b < batch_size; b += tx_abort_every) {
                    dst_row[b] = src_row[b];
                }
            }
            aborted = (batch_size + tx_abort_every - 1u) / tx_abort_every;
        } else {
            for (uint32_t b = 0u; b < batch_size; b += tx_abort_every) {
                for (uint32_t r = 0u; r < D; r++) {
                    cur[(size_t)r * batch_size + b] = S_snap[(size_t)r * batch_size + b];
                }
                aborted++;
            }
        }
    }
    double t_abort = t_snap + (now_us_v81() - t_r0);

    uint64_t x = 0ULL;
    for (size_t i = 0u; i < total_words; i++) {
        x ^= cur[i] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
    }

    uint32_t dom_mode = GNO_V81_EXEC_SCALAR;
    uint32_t dom_nnz = 0u;
    for (uint32_t s = 0u; s < n_segs; s++) {
        if (segs[s].is_affine && segs[s].fb.dim == GNO_V81_DIM) {
            dom_mode = segs[s].sel_mode;
            dom_nnz = segs[s].fb.nnz;
            break;
        }
    }

    out->mode_requested = mode;
    out->mode_selected = dom_mode;
    out->n_instr = n_instr;
    out->loop_iters = loop_iters;
    out->batch_size = batch_size;
    out->n_affine_segments = n_affine_segs;
    out->n_nonlin_ops = n_nonlin_ops;
    out->used_matrix_pow = used_pow;
    out->mat_pow_muls = pow_muls;
    out->nnz = dom_nnz;
    out->dirty_regs = dirty_regs;
    out->density = (double)dom_nnz / (double)(D * D);
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->tx_abort_us = t_abort;
    out->total_us = ((mode == GNO_V81_EXEC_SCALAR) ? 0.0 : t_compile) + t_exec + t_abort;
    out->g_eff_ops_per_sec = ((double)n_instr * (double)loop_iters * (double)batch_size) / (out->total_us * 1e3);
    out->state_xor_64 = x;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    out->tx_aborted = aborted;

    free(S_a); free(S_b); free(S_snap); free(segs);
    return 0;
}
