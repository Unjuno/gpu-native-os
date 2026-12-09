#define _POSIX_C_SOURCE 200809L
#include "gno_v83_cfg_isa.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#define GNO_V83_MAX_SEGS 32u

static inline double now_us_v83(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64_v83(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

typedef struct {
    uint32_t nnz;
    uint32_t id_rows;
    uint64_t dirty_reg_mask;
    uint64_t read_reg_mask;
    uint32_t row_ptr[GNO_V83_DIM + 1u];
    uint16_t col_idx[GNO_V83_DIM * GNO_V83_DIM];
    uint64_t val[GNO_V83_DIM * GNO_V83_DIM];
    uint64_t dense[GNO_V83_DIM * GNO_V83_DIM] __attribute__((aligned(64)));
} GnoV83Matrix;

typedef struct {
    uint32_t is_fused;       /* 1 = fused affine matrix, 0 = raw instruction slice */
    uint32_t start;          /* offset into block's instrs */
    uint32_t len;
    GnoV83Matrix *mat;       /* non-NULL iff is_fused == 1 */
} GnoV83Seg;

typedef struct {
    GnoV83BlockDesc desc;
    uint32_t n_segs;
    GnoV83Seg segs[GNO_V83_MAX_SEGS];
    uint32_t is_pure_affine;
    uint32_t can_dyadic_loop; /* pure affine self-loop with TERM_LOOP_DEC not writing cond_reg */
    uint64_t dirty_reg_mask;
    uint64_t read_reg_mask;
    GnoV83Matrix *dyadic_basis; /* [GNO_V83_MAX_BITS] allocated lazily */
    uint32_t dyadic_bits_built;
} GnoV83CompiledBlock;

static void extract_csr_meta_v83(GnoV83Matrix *m) {
    const uint32_t D = GNO_V83_DIM;
    uint32_t nnz = 0u, id_rows = 0u;
    uint64_t dirty = 0ULL, reads = (1ULL << GNO_V83_CONST_LANE);
    m->row_ptr[0] = 0u;
    for (uint32_t r = 0u; r < D; r++) {
        const uint64_t *row = &m->dense[r * D];
        uint32_t rstart = nnz;
        for (uint32_t c = 0u; c < D; c++) {
            uint64_t v = row[c];
            if (v != 0ULL) {
                m->col_idx[nnz] = (uint16_t)c;
                m->val[nnz] = v;
                nnz++;
            }
        }
        m->row_ptr[r + 1u] = nnz;
        if (nnz == rstart + 1u && m->val[rstart] == 1ULL && m->col_idx[rstart] == r) {
            id_rows++;
        } else {
            dirty |= (1ULL << r);
            for (uint32_t p = rstart; p < nnz; p++) reads |= (1ULL << m->col_idx[p]);
        }
    }
    m->nnz = nnz;
    m->id_rows = id_rows;
    m->dirty_reg_mask = dirty & ~(1ULL << GNO_V83_CONST_LANE);
    m->read_reg_mask = reads | m->dirty_reg_mask;
}

static void fuse_affine_slice_v83(const GnoV83Instr *prog, uint32_t n_instr, GnoV83Matrix *out) {
    const uint32_t D = GNO_V83_DIM;
    memset(out->dense, 0, sizeof(out->dense));
    for (uint32_t i = 0u; i < D; i++) out->dense[i * D + i] = 1ULL;

    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V83_CONST_LANE) continue;
        uint64_t *rd = &out->dense[dst * D];
        const uint64_t *rs = &out->dense[src * D];
        switch (op) {
            case GNO_V83_OP_MOV:
                if (dst != src && src < D) memcpy(rd, rs, D * sizeof(uint64_t));
                break;
            case GNO_V83_OP_ADD:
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
            case GNO_V83_OP_SUB:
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
            case GNO_V83_OP_ADDI:
                rd[GNO_V83_CONST_LANE] += imm;
                break;
            case GNO_V83_OP_MULI: {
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
            case GNO_V83_OP_MAC:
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
            case GNO_V83_OP_SWAP:
                if (dst != src && src < GNO_V83_CONST_LANE) {
                    uint64_t *rs_mut = &out->dense[src * D];
                    for (uint32_t c = 0u; c < D; c++) {
                        uint64_t t = rd[c]; rd[c] = rs_mut[c]; rs_mut[c] = t;
                    }
                }
                break;
            case GNO_V83_OP_LOADI:
                memset(rd, 0, D * sizeof(uint64_t));
                rd[GNO_V83_CONST_LANE] = imm;
                break;
            default:
                break;
        }
    }
    extract_csr_meta_v83(out);
}

static void matmul64_mod64_v83(
    const uint64_t * __restrict__ A,
    const uint64_t * __restrict__ B,
    uint64_t * __restrict__ C
) {
    const uint32_t D = GNO_V83_DIM;
    memset(C, 0, (size_t)D * D * sizeof(uint64_t));
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (uint32_t i = 0u; i < D; i++) {
        const uint64_t *ai = &A[i * D];
        uint64_t *ci = &C[i * D];
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        for (uint32_t k = 0u; k < D; k++) {
            uint64_t aik = ai[k];
            if (aik == 0ULL) continue;
            const uint64_t *bk = &B[k * D];
            if (aik == 1ULL) {
                a0 = _mm512_add_epi64(a0, _mm512_loadu_si512((const void *)(bk + 0u)));
                a1 = _mm512_add_epi64(a1, _mm512_loadu_si512((const void *)(bk + 8u)));
                a2 = _mm512_add_epi64(a2, _mm512_loadu_si512((const void *)(bk + 16u)));
                a3 = _mm512_add_epi64(a3, _mm512_loadu_si512((const void *)(bk + 24u)));
                a4 = _mm512_add_epi64(a4, _mm512_loadu_si512((const void *)(bk + 32u)));
                a5 = _mm512_add_epi64(a5, _mm512_loadu_si512((const void *)(bk + 40u)));
                a6 = _mm512_add_epi64(a6, _mm512_loadu_si512((const void *)(bk + 48u)));
                a7 = _mm512_add_epi64(a7, _mm512_loadu_si512((const void *)(bk + 56u)));
            } else {
                __m512i va = _mm512_set1_epi64((long long)aik);
                a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 0u))));
                a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 8u))));
                a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 16u))));
                a3 = _mm512_add_epi64(a3, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 24u))));
                a4 = _mm512_add_epi64(a4, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 32u))));
                a5 = _mm512_add_epi64(a5, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 40u))));
                a6 = _mm512_add_epi64(a6, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 48u))));
                a7 = _mm512_add_epi64(a7, _mm512_mullo_epi64(va, _mm512_loadu_si512((const void *)(bk + 56u))));
            }
        }
        _mm512_storeu_si512((void *)(ci + 0u), a0);
        _mm512_storeu_si512((void *)(ci + 8u), a1);
        _mm512_storeu_si512((void *)(ci + 16u), a2);
        _mm512_storeu_si512((void *)(ci + 24u), a3);
        _mm512_storeu_si512((void *)(ci + 32u), a4);
        _mm512_storeu_si512((void *)(ci + 40u), a5);
        _mm512_storeu_si512((void *)(ci + 48u), a6);
        _mm512_storeu_si512((void *)(ci + 56u), a7);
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

static inline void exec_single_instr_scalar(const GnoV83Instr *ins, uint64_t *reg) {
    uint8_t op = ins->op;
    uint32_t dst = ins->dst;
    uint32_t src = ins->src;
    uint64_t imm = ins->imm;
    if (dst >= GNO_V83_CONST_LANE) return;
    switch (op) {
        case GNO_V83_OP_MOV:     if (src < GNO_V83_DIM) reg[dst] = reg[src]; break;
        case GNO_V83_OP_ADD:     if (src < GNO_V83_DIM) reg[dst] += reg[src]; break;
        case GNO_V83_OP_SUB:     if (src < GNO_V83_DIM) reg[dst] -= reg[src]; break;
        case GNO_V83_OP_ADDI:    reg[dst] += imm; break;
        case GNO_V83_OP_MULI:    reg[dst] *= imm; break;
        case GNO_V83_OP_MAC:     if (src < GNO_V83_DIM) reg[dst] += imm * reg[src]; break;
        case GNO_V83_OP_SWAP:    if (src < GNO_V83_CONST_LANE) { uint64_t t = reg[dst]; reg[dst] = reg[src]; reg[src] = t; } break;
        case GNO_V83_OP_LOADI:   reg[dst] = imm; break;
        case GNO_V83_OP_XOR:     if (src < GNO_V83_DIM) reg[dst] ^= reg[src]; break;
        case GNO_V83_OP_XORI:    reg[dst] ^= imm; break;
        case GNO_V83_OP_AND:     if (src < GNO_V83_DIM) reg[dst] &= reg[src]; break;
        case GNO_V83_OP_ANDI:    reg[dst] &= imm; break;
        case GNO_V83_OP_OR:      if (src < GNO_V83_DIM) reg[dst] |= reg[src]; break;
        case GNO_V83_OP_SHLI:    reg[dst] <<= (imm & 63u); break;
        case GNO_V83_OP_SHRI:    reg[dst] >>= (imm & 63u); break;
        case GNO_V83_OP_CMOV_LT: if (src < GNO_V83_DIM && reg[dst] < imm) reg[dst] = reg[src]; break;
        default: break;
    }
}

static inline uint32_t eval_terminator_scalar(const GnoV83BlockDesc *blk, uint64_t *reg) {
    uint32_t cr = blk->cond_reg < GNO_V83_DIM ? blk->cond_reg : 0u;
    switch (blk->term_kind) {
        case GNO_V83_TERM_HALT:
            return GNO_V83_HALT;
        case GNO_V83_TERM_JUMP:
            return blk->target_true;
        case GNO_V83_TERM_BRANCH_BIT:
            return ((reg[cr] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false;
        case GNO_V83_TERM_BRANCH_LT:
            return (reg[cr] < blk->cond_imm) ? blk->target_true : blk->target_false;
        case GNO_V83_TERM_LOOP_DEC:
            if (reg[cr] > 1ULL) {
                reg[cr] -= 1ULL;
                return blk->target_true;
            } else {
                reg[cr] = 0ULL;
                return blk->target_false;
            }
        default:
            return GNO_V83_HALT;
    }
}

/* Contiguous SoA vectorized instruction slice (affine + non-linear) */
static void exec_raw_slice_contig(
    const GnoV83Instr *instrs,
    uint32_t n_instr,
    uint64_t * __restrict__ S,
    uint32_t sub_B
) {
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = instrs[k].op;
        uint32_t dst = instrs[k].dst;
        uint32_t src = instrs[k].src;
        uint64_t imm = instrs[k].imm;
        if (dst >= GNO_V83_CONST_LANE) continue;
        uint64_t *rd = &S[(size_t)dst * sub_B];
        uint64_t *rs = (src < GNO_V83_DIM) ? &S[(size_t)src * sub_B] : NULL;
        uint32_t b = 0u;
        switch (op) {
            case GNO_V83_OP_MOV:
                if (rs && dst != src) memcpy(rd, rs, (size_t)sub_B * sizeof(uint64_t));
                break;
            case GNO_V83_OP_ADD:
                if (rs) {
#if defined(__AVX512F__)
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512((void *)(rd + b), _mm512_add_epi64(_mm512_loadu_si512((const void *)(rd + b)), _mm512_loadu_si512((const void *)(rs + b))));
#endif
                    for (; b < sub_B; b++) rd[b] += rs[b];
                }
                break;
            case GNO_V83_OP_SUB:
                if (rs) {
#if defined(__AVX512F__)
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512((void *)(rd + b), _mm512_sub_epi64(_mm512_loadu_si512((const void *)(rd + b)), _mm512_loadu_si512((const void *)(rs + b))));
#endif
                    for (; b < sub_B; b++) rd[b] -= rs[b];
                }
                break;
            case GNO_V83_OP_ADDI: {
#if defined(__AVX512F__)
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512((void *)(rd + b), _mm512_add_epi64(_mm512_loadu_si512((const void *)(rd + b)), vi));
#endif
                for (; b < sub_B; b++) rd[b] += imm;
                break;
            }
            case GNO_V83_OP_MULI: {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512((void *)(rd + b), _mm512_mullo_epi64(_mm512_loadu_si512((const void *)(rd + b)), vi));
#endif
                for (; b < sub_B; b++) rd[b] *= imm;
                break;
            }
            case GNO_V83_OP_MAC:
                if (rs) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512((void *)(rd + b), _mm512_add_epi64(_mm512_loadu_si512((const void *)(rd + b)), _mm512_mullo_epi64(vi, _mm512_loadu_si512((const void *)(rs + b)))));
#endif
                    for (; b < sub_B; b++) rd[b] += imm * rs[b];
                }
                break;
            case GNO_V83_OP_SWAP:
                if (rs && dst != src && src < GNO_V83_CONST_LANE) {
                    for (uint32_t i = 0u; i < sub_B; i++) { uint64_t t = rd[i]; rd[i] = rs[i]; rs[i] = t; }
                }
                break;
            case GNO_V83_OP_LOADI:
                for (uint32_t i = 0u; i < sub_B; i++) rd[i] = imm;
                break;
            case GNO_V83_OP_XOR:
                if (rs) {
#if defined(__AVX512F__)
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512((void *)(rd + b), _mm512_xor_si512(_mm512_loadu_si512((const void *)(rd + b)), _mm512_loadu_si512((const void *)(rs + b))));
#endif
                    for (; b < sub_B; b++) rd[b] ^= rs[b];
                }
                break;
            case GNO_V83_OP_XORI: {
#if defined(__AVX512F__)
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512((void *)(rd + b), _mm512_xor_si512(_mm512_loadu_si512((const void *)(rd + b)), vi));
#endif
                for (; b < sub_B; b++) rd[b] ^= imm;
                break;
            }
            case GNO_V83_OP_AND:
                if (rs) {
#if defined(__AVX512F__)
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512((void *)(rd + b), _mm512_and_si512(_mm512_loadu_si512((const void *)(rd + b)), _mm512_loadu_si512((const void *)(rs + b))));
#endif
                    for (; b < sub_B; b++) rd[b] &= rs[b];
                }
                break;
            case GNO_V83_OP_ANDI: {
#if defined(__AVX512F__)
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512((void *)(rd + b), _mm512_and_si512(_mm512_loadu_si512((const void *)(rd + b)), vi));
#endif
                for (; b < sub_B; b++) rd[b] &= imm;
                break;
            }
            case GNO_V83_OP_OR:
                if (rs) {
#if defined(__AVX512F__)
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512((void *)(rd + b), _mm512_or_si512(_mm512_loadu_si512((const void *)(rd + b)), _mm512_loadu_si512((const void *)(rs + b))));
#endif
                    for (; b < sub_B; b++) rd[b] |= rs[b];
                }
                break;
            case GNO_V83_OP_SHLI: {
                unsigned int sh = (unsigned int)(imm & 63u);
#if defined(__AVX512F__)
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512((void *)(rd + b), _mm512_slli_epi64(_mm512_loadu_si512((const void *)(rd + b)), sh));
#endif
                for (; b < sub_B; b++) rd[b] <<= sh;
                break;
            }
            case GNO_V83_OP_SHRI: {
                unsigned int sh = (unsigned int)(imm & 63u);
#if defined(__AVX512F__)
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512((void *)(rd + b), _mm512_srli_epi64(_mm512_loadu_si512((const void *)(rd + b)), sh));
#endif
                for (; b < sub_B; b++) rd[b] >>= sh;
                break;
            }
            case GNO_V83_OP_CMOV_LT:
                if (rs) {
#if defined(__AVX512F__)
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; b + 8u <= sub_B; b += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(rd + b));
                        __m512i vs = _mm512_loadu_si512((const void *)(rs + b));
                        __mmask8 m = _mm512_cmplt_epu64_mask(vd, vi);
                        _mm512_storeu_si512((void *)(rd + b), _mm512_mask_blend_epi64(m, vd, vs));
                    }
#endif
                    for (; b < sub_B; b++) if (rd[b] < imm) rd[b] = rs[b];
                }
                break;
            default:
                break;
        }
    }
}

static void apply_dense_v83(const GnoV83Matrix *m, const uint64_t * __restrict__ S_in, uint64_t * __restrict__ S_out, uint32_t sub_B) {
    const uint32_t D = GNO_V83_DIM;
    const uint64_t *M = m->dense;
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
                a00 = _mm512_add_epi64(a00, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m0[c]), v0));
                a01 = _mm512_add_epi64(a01, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m0[c]), v1));
                a10 = _mm512_add_epi64(a10, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m1[c]), v0));
                a11 = _mm512_add_epi64(a11, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m1[c]), v1));
                a20 = _mm512_add_epi64(a20, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m2[c]), v0));
                a21 = _mm512_add_epi64(a21, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m2[c]), v1));
                a30 = _mm512_add_epi64(a30, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m3[c]), v0));
                a31 = _mm512_add_epi64(a31, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m3[c]), v1));
                a40 = _mm512_add_epi64(a40, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m4[c]), v0));
                a41 = _mm512_add_epi64(a41, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m4[c]), v1));
                a50 = _mm512_add_epi64(a50, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m5[c]), v0));
                a51 = _mm512_add_epi64(a51, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m5[c]), v1));
                a60 = _mm512_add_epi64(a60, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m6[c]), v0));
                a61 = _mm512_add_epi64(a61, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m6[c]), v1));
                a70 = _mm512_add_epi64(a70, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m7[c]), v0));
                a71 = _mm512_add_epi64(a71, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m7[c]), v1));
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

static void apply_sparse_v83(const GnoV83Matrix *m, const uint64_t * __restrict__ S_in, uint64_t * __restrict__ S_out, uint32_t sub_B) {
    const uint32_t D = GNO_V83_DIM;
    for (uint32_t r = 0u; r < D; r++) {
        uint32_t p0 = m->row_ptr[r];
        uint32_t p1 = m->row_ptr[r + 1u];
        uint64_t *out_row = &S_out[(size_t)r * sub_B];
        if (p0 == p1) { memset(out_row, 0, (size_t)sub_B * sizeof(uint64_t)); continue; }
        if (p1 == p0 + 1u && m->val[p0] == 1ULL) {
            memcpy(out_row, &S_in[(size_t)m->col_idx[p0] * sub_B], (size_t)sub_B * sizeof(uint64_t));
            continue;
        }
        uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        for (; b + 16u <= sub_B; b += 16u) {
            __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
            for (uint32_t p = p0; p < p1; p++) {
                const uint64_t *in_row = &S_in[(size_t)m->col_idx[p] * sub_B + b];
                uint64_t coef = m->val[p];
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
                uint64_t coef = m->val[p];
                __m512i v = _mm512_loadu_si512((const void *)&S_in[(size_t)m->col_idx[p] * sub_B + b]);
                if (coef == 1ULL) acc = _mm512_add_epi64(acc, v);
                else acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(_mm512_set1_epi64((long long)coef), v));
            }
            _mm512_storeu_si512((void *)(out_row + b), acc);
        }
#endif
        for (; b < sub_B; b++) {
            uint64_t acc = 0ULL;
            for (uint32_t p = p0; p < p1; p++) acc += m->val[p] * S_in[(size_t)m->col_idx[p] * sub_B + b];
            out_row[b] = acc;
        }
    }
}

static void apply_matrix_contig(const GnoV83Matrix *m, const uint64_t *S_in, uint64_t *S_out, uint32_t sub_B, uint32_t dens_thresh_pm) {
    uint32_t dens_pm = (uint32_t)((m->nnz * 1000u) / (GNO_V83_DIM * GNO_V83_DIM));
    if (dens_pm >= dens_thresh_pm) apply_dense_v83(m, S_in, S_out, sub_B);
    else apply_sparse_v83(m, S_in, S_out, sub_B);
}

static void gather_rows(uint64_t mask, const uint64_t *S_cur, uint64_t *S_sub, const uint32_t *idx, uint32_t sub_B, uint32_t B) {
    while (mask) {
        uint32_t r = (uint32_t)__builtin_ctzll(mask);
        mask &= (mask - 1ULL);
        const uint64_t *src = &S_cur[(size_t)r * B];
        uint64_t *dst = &S_sub[(size_t)r * sub_B];
        for (uint32_t i = 0u; i < sub_B; i++) dst[i] = src[idx[i]];
    }
}

static void scatter_rows(uint64_t mask, const uint64_t *S_sub, uint64_t *S_cur, const uint32_t *idx, uint32_t sub_B, uint32_t B) {
    while (mask) {
        uint32_t r = (uint32_t)__builtin_ctzll(mask);
        mask &= (mask - 1ULL);
        const uint64_t *src = &S_sub[(size_t)r * sub_B];
        uint64_t *dst = &S_cur[(size_t)r * B];
        for (uint32_t i = 0u; i < sub_B; i++) dst[idx[i]] = src[i];
    }
}

/* Compile all CFG blocks into hybrid affine/non-linear segments */
static int compile_cfg_blocks(
    const GnoV83Instr *all_instrs,
    const GnoV83BlockDesc *blocks,
    uint32_t n_blocks,
    const GnoV83Policy *pol,
    GnoV83CompiledBlock *cb,
    uint64_t *out_global_dirty
) {
    uint64_t gdirty = 0ULL;
    for (uint32_t k = 0u; k < n_blocks; k++) {
        memset(&cb[k], 0, sizeof(cb[k]));
        cb[k].desc = blocks[k];
        const GnoV83Instr *bi = &all_instrs[blocks[k].instr_offset];
        uint32_t ni = blocks[k].n_instr;

        uint64_t bdirty = 0ULL;
        uint64_t bread = (1ULL << GNO_V83_CONST_LANE);
        uint32_t has_nonlin = 0u;
        for (uint32_t i = 0u; i < ni; i++) {
            if (bi[i].op >= 8u) has_nonlin = 1u;
            if (bi[i].dst < GNO_V83_CONST_LANE) {
                bdirty |= (1ULL << bi[i].dst);
                bread |= (1ULL << bi[i].dst);
            }
            if (bi[i].src < GNO_V83_DIM) {
                bread |= (1ULL << bi[i].src);
                if (bi[i].op == GNO_V83_OP_SWAP && bi[i].src < GNO_V83_CONST_LANE) {
                    bdirty |= (1ULL << bi[i].src);
                }
            }
        }
        if (blocks[k].term_kind == GNO_V83_TERM_BRANCH_BIT ||
            blocks[k].term_kind == GNO_V83_TERM_BRANCH_LT ||
            blocks[k].term_kind == GNO_V83_TERM_LOOP_DEC) {
            uint32_t cr = blocks[k].cond_reg < GNO_V83_DIM ? blocks[k].cond_reg : 0u;
            bread |= (1ULL << cr);
            if (blocks[k].term_kind == GNO_V83_TERM_LOOP_DEC && cr < GNO_V83_CONST_LANE) {
                bdirty |= (1ULL << cr);
            }
        }

        cb[k].is_pure_affine = (has_nonlin == 0u && ni > 0u) ? 1u : 0u;
        cb[k].dirty_reg_mask = bdirty;
        cb[k].read_reg_mask = bread | bdirty;
        gdirty |= bdirty;

        /* Partition block into maximal affine vs non-linear segments */
        uint32_t pos = 0u;
        while (pos < ni && cb[k].n_segs < GNO_V83_MAX_SEGS) {
            if (bi[pos].op < 8u) {
                uint32_t start = pos;
                while (pos < ni && bi[pos].op < 8u) pos++;
                uint32_t len = pos - start;
                GnoV83Seg *sg = &cb[k].segs[cb[k].n_segs++];
                sg->start = start;
                sg->len = len;
                uint64_t seg_mask = 0ULL;
                for (uint32_t j = start; j < start + len; j++) {
                    if (bi[j].dst < GNO_V83_CONST_LANE) seg_mask |= (1ULL << bi[j].dst);
                    if (bi[j].op == GNO_V83_OP_SWAP && bi[j].src < GNO_V83_CONST_LANE) seg_mask |= (1ULL << bi[j].src);
                }
                uint32_t seg_r = (uint32_t)__builtin_popcountll(seg_mask);
                /* First-principles O(K) fill-in gate: only fuse non-loop segment if len >= r^2 / 2 */
                if (len >= pol->min_blk_instr_for_fuse && (seg_r * seg_r <= len * 2u)) {
                    sg->is_fused = 1u;
                    sg->mat = (GnoV83Matrix *)aligned_alloc(64, ((sizeof(GnoV83Matrix) + 63u) & ~(size_t)63u));
                    if (!sg->mat) return -1;
                    fuse_affine_slice_v83(&bi[start], len, sg->mat);
                } else {
                    sg->is_fused = 0u;
                    sg->mat = NULL;
                }
            } else {
                uint32_t start = pos;
                while (pos < ni && bi[pos].op >= 8u) pos++;
                GnoV83Seg *sg = &cb[k].segs[cb[k].n_segs++];
                sg->is_fused = 0u;
                sg->start = start;
                sg->len = pos - start;
                sg->mat = NULL;
            }
        }

        /* Check if block qualifies for dyadic self-loop collapsing */
        if (cb[k].is_pure_affine &&
            blocks[k].term_kind == GNO_V83_TERM_LOOP_DEC &&
            blocks[k].target_true == k &&
            blocks[k].cond_reg < GNO_V83_CONST_LANE) {
            uint64_t body_dirty = 0ULL;
            for (uint32_t i = 0u; i < ni; i++) {
                if (bi[i].dst < GNO_V83_CONST_LANE) body_dirty |= (1ULL << bi[i].dst);
                if (bi[i].op == GNO_V83_OP_SWAP && bi[i].src < GNO_V83_CONST_LANE) body_dirty |= (1ULL << bi[i].src);
            }
            if (((body_dirty >> blocks[k].cond_reg) & 1ULL) == 0ULL) {
                cb[k].can_dyadic_loop = 1u;
            }
        }
    }
    *out_global_dirty = gdirty;
    return 0;
}

static void free_compiled_blocks(GnoV83CompiledBlock *cb, uint32_t n_blocks) {
    for (uint32_t k = 0u; k < n_blocks; k++) {
        for (uint32_t s = 0u; s < cb[k].n_segs; s++) {
            if (cb[k].segs[s].mat) free(cb[k].segs[s].mat);
        }
        if (cb[k].dyadic_basis) free(cb[k].dyadic_basis);
    }
}

static int ensure_dyadic_basis(
    GnoV83CompiledBlock *blk,
    const GnoV83Instr *all_instrs,
    uint32_t n_bits_needed
) {
    if (n_bits_needed > GNO_V83_MAX_BITS) n_bits_needed = GNO_V83_MAX_BITS;
    if (blk->dyadic_bits_built >= n_bits_needed) return 0;
    if (!blk->dyadic_basis) {
        size_t bytes = (((size_t)GNO_V83_MAX_BITS * sizeof(GnoV83Matrix) + 63u) & ~(size_t)63u);
        blk->dyadic_basis = (GnoV83Matrix *)aligned_alloc(64, bytes);
        if (!blk->dyadic_basis) return -1;
        memset(blk->dyadic_basis, 0, bytes);
        if (blk->n_segs == 1u && blk->segs[0].is_fused && blk->segs[0].mat) {
            memcpy(&blk->dyadic_basis[0], blk->segs[0].mat, sizeof(GnoV83Matrix));
        } else {
            fuse_affine_slice_v83(&all_instrs[blk->desc.instr_offset], blk->desc.n_instr, &blk->dyadic_basis[0]);
        }
        blk->dyadic_bits_built = 1u;
    }
    for (uint32_t j = blk->dyadic_bits_built; j < n_bits_needed; j++) {
        matmul64_mod64_v83(blk->dyadic_basis[j - 1u].dense, blk->dyadic_basis[j - 1u].dense, blk->dyadic_basis[j].dense);
        extract_csr_meta_v83(&blk->dyadic_basis[j]);
        blk->dyadic_bits_built = j + 1u;
    }
    return 0;
}

/* Mode 0: Per-context exact scalar CFG interpreter */
static void exec_scalar_cfg(
    const GnoV83Instr *all_instrs,
    const GnoV83BlockDesc *blocks,
    uint32_t n_blocks,
    uint64_t * __restrict__ S,
    uint32_t * __restrict__ pc,
    uint32_t B,
    uint32_t max_steps,
    uint64_t *out_blk_execs,
    uint64_t *out_ins_execs
) {
    uint64_t reg[GNO_V83_DIM];
    uint64_t b_ex = 0ULL, i_ex = 0ULL;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t cur_pc = pc[b];
        if (cur_pc >= n_blocks) continue;
        for (uint32_t r = 0u; r < GNO_V83_DIM; r++) reg[r] = S[(size_t)r * B + b];
        uint32_t step = 0u;
        while (cur_pc < n_blocks && step < max_steps) {
            const GnoV83BlockDesc *blk = &blocks[cur_pc];
            const GnoV83Instr *bi = &all_instrs[blk->instr_offset];
            for (uint32_t k = 0u; k < blk->n_instr; k++) exec_single_instr_scalar(&bi[k], reg);
            cur_pc = eval_terminator_scalar(blk, reg);
            b_ex++;
            i_ex += blk->n_instr;
            step++;
        }
        pc[b] = cur_pc;
        for (uint32_t r = 0u; r < GNO_V83_CONST_LANE; r++) S[(size_t)r * B + b] = reg[r];
    }
    *out_blk_execs = b_ex;
    *out_ins_execs = i_ex;
}

/* Mode 1: Conventional SIMT lockstep predicated CFG (models GPU warp divergence across PCs) */
static void exec_simt_divergent_cfg(
    const GnoV83Instr *all_instrs,
    const GnoV83BlockDesc *blocks,
    uint32_t n_blocks,
    uint64_t * __restrict__ S,
    uint32_t * __restrict__ pc,
    uint32_t * __restrict__ next_pc,
    uint32_t B,
    uint32_t max_steps,
    uint32_t *out_supersteps,
    uint64_t *out_blk_execs,
    uint64_t *out_ins_execs
) {
    uint64_t b_ex = 0ULL, i_ex = 0ULL;
    uint32_t ss = 0u;
    for (; ss < max_steps; ss++) {
        uint32_t active_mask = 0u;
        for (uint32_t b = 0u; b < B; b++) {
            next_pc[b] = pc[b];
            if (pc[b] < n_blocks) active_mask |= (1u << pc[b]);
        }
        if (active_mask == 0u) break;

        /* Lockstep: serialize every active block across all B lanes with lane predication */
        for (uint32_t k = 0u; k < n_blocks; k++) {
            if (((active_mask >> k) & 1u) == 0u) continue;
            const GnoV83BlockDesc *blk = &blocks[k];
            const GnoV83Instr *bi = &all_instrs[blk->instr_offset];
            for (uint32_t ins_i = 0u; ins_i < blk->n_instr; ins_i++) {
                uint8_t op = bi[ins_i].op;
                uint32_t dst = bi[ins_i].dst;
                uint32_t src = bi[ins_i].src;
                uint64_t imm = bi[ins_i].imm;
                if (dst >= GNO_V83_CONST_LANE) continue;
                uint64_t *rd = &S[(size_t)dst * B];
                uint64_t *rs = (src < GNO_V83_DIM) ? &S[(size_t)src * B] : NULL;
                for (uint32_t b = 0u; b < B; b++) {
                    uint64_t act = (pc[b] == k) ? ~0ULL : 0ULL;
                    uint64_t old_d = rd[b], new_d = old_d;
                    switch (op) {
                        case GNO_V83_OP_MOV:     if (rs) new_d = rs[b]; break;
                        case GNO_V83_OP_ADD:     if (rs) new_d = old_d + rs[b]; break;
                        case GNO_V83_OP_SUB:     if (rs) new_d = old_d - rs[b]; break;
                        case GNO_V83_OP_ADDI:    new_d = old_d + imm; break;
                        case GNO_V83_OP_MULI:    new_d = old_d * imm; break;
                        case GNO_V83_OP_MAC:     if (rs) new_d = old_d + imm * rs[b]; break;
                        case GNO_V83_OP_SWAP:
                            if (rs && dst != src && src < GNO_V83_CONST_LANE && act) {
                                uint64_t t = rd[b]; rd[b] = rs[b]; rs[b] = t;
                            }
                            continue;
                        case GNO_V83_OP_LOADI:   new_d = imm; break;
                        case GNO_V83_OP_XOR:     if (rs) new_d = old_d ^ rs[b]; break;
                        case GNO_V83_OP_XORI:    new_d = old_d ^ imm; break;
                        case GNO_V83_OP_AND:     if (rs) new_d = old_d & rs[b]; break;
                        case GNO_V83_OP_ANDI:    new_d = old_d & imm; break;
                        case GNO_V83_OP_OR:      if (rs) new_d = old_d | rs[b]; break;
                        case GNO_V83_OP_SHLI:    new_d = old_d << (imm & 63u); break;
                        case GNO_V83_OP_SHRI:    new_d = old_d >> (imm & 63u); break;
                        case GNO_V83_OP_CMOV_LT: if (rs && old_d < imm) new_d = rs[b]; break;
                        default: break;
                    }
                    rd[b] = (new_d & act) | (old_d & ~act);
                }
            }
            /* Terminator for lanes at PC == k */
            uint32_t cr = blk->cond_reg < GNO_V83_DIM ? blk->cond_reg : 0u;
            uint64_t *rc_row = &S[(size_t)cr * B];
            for (uint32_t b = 0u; b < B; b++) {
                if (pc[b] != k) continue;
                b_ex++;
                i_ex += blk->n_instr;
                switch (blk->term_kind) {
                    case GNO_V83_TERM_HALT:       next_pc[b] = GNO_V83_HALT; break;
                    case GNO_V83_TERM_JUMP:       next_pc[b] = blk->target_true; break;
                    case GNO_V83_TERM_BRANCH_BIT: next_pc[b] = ((rc_row[b] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false; break;
                    case GNO_V83_TERM_BRANCH_LT:  next_pc[b] = (rc_row[b] < blk->cond_imm) ? blk->target_true : blk->target_false; break;
                    case GNO_V83_TERM_LOOP_DEC:
                        if (rc_row[b] > 1ULL) { rc_row[b] -= 1ULL; next_pc[b] = blk->target_true; }
                        else { rc_row[b] = 0ULL; next_pc[b] = blk->target_false; }
                        break;
                    default: next_pc[b] = GNO_V83_HALT; break;
                }
            }
        }
        memcpy(pc, next_pc, (size_t)B * sizeof(uint32_t));
    }
    *out_supersteps = ss;
    *out_blk_execs = b_ex;
    *out_ins_execs = i_ex;
}

/* Modes 2 & 3: Dynamic PC-Bucket Stream Compaction (+ optional Dyadic Self-Loop Collapsing) */
static int exec_cfg_pc_compacted(
    const GnoV83Instr *all_instrs,
    GnoV83CompiledBlock *cb,
    uint32_t n_blocks,
    uint64_t * __restrict__ S_cur,
    uint64_t * __restrict__ S_sub_a,
    uint64_t * __restrict__ S_sub_b,
    uint32_t * __restrict__ pc,
    uint32_t * __restrict__ rem_steps,
    uint32_t * __restrict__ bkt_idx,
    uint32_t * __restrict__ sub_trips,
    uint32_t * __restrict__ sub_idx,
    uint32_t B,
    const GnoV83Policy *pol,
    int enable_dyadic,
    uint32_t *out_supersteps,
    uint32_t *out_dyadic_collapses,
    uint64_t *out_blk_execs,
    uint64_t *out_ins_execs
) {
    uint32_t bkt_cnt[GNO_V83_MAX_BLOCKS];
    uint32_t bkt_off[GNO_V83_MAX_BLOCKS];
    uint32_t bkt_pos[GNO_V83_MAX_BLOCKS];
    uint32_t ss = 0u, d_col = 0u;
    uint64_t b_ex = 0ULL, i_ex = 0ULL;

    for (;;) {
        /* 1. O(B) Counting-sort active contexts into contiguous PC buckets */
        memset(bkt_cnt, 0, n_blocks * sizeof(uint32_t));
        uint32_t total_active = 0u;
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t p = pc[b];
            if (p < n_blocks && rem_steps[b] > 0u) {
                bkt_cnt[p]++;
                total_active++;
            }
        }
        if (total_active == 0u) break;
        ss++;

        uint32_t acc = 0u;
        for (uint32_t k = 0u; k < n_blocks; k++) {
            bkt_off[k] = acc;
            bkt_pos[k] = acc;
            acc += bkt_cnt[k];
        }
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t p = pc[b];
            if (p < n_blocks && rem_steps[b] > 0u) {
                bkt_idx[bkt_pos[p]++] = b;
            }
        }

        /* 2. Execute each non-empty PC bucket */
        for (uint32_t k = 0u; k < n_blocks; k++) {
            uint32_t sub_B = bkt_cnt[k];
            if (sub_B == 0u) continue;
            const uint32_t *idx = &bkt_idx[bkt_off[k]];
            GnoV83CompiledBlock *blk = &cb[k];
            const GnoV83BlockDesc *desc = &blk->desc;
            const GnoV83Instr *bi = &all_instrs[desc->instr_offset];

            /* Fast path: Dyadic Self-Loop Collapsing for TERM_LOOP_DEC pure-affine self-loops */
            if (enable_dyadic && blk->can_dyadic_loop) {
                uint32_t cr = desc->cond_reg;
                uint64_t *rc_row = &S_cur[(size_t)cr * B];
                uint32_t t_max = 0u;
                for (uint32_t i = 0u; i < sub_B; i++) {
                    uint32_t b = idx[i];
                    uint64_t c = rc_row[b];
                    uint32_t rstep = rem_steps[b];
                    uint32_t t = (c == 0ULL) ? 1u : (c > (uint64_t)rstep ? rstep : (uint32_t)c);
                    sub_trips[i] = t;
                    if (t > t_max) t_max = t;
                }
                if (t_max >= pol->min_t_for_dyadic && t_max < (1u << GNO_V83_MAX_BITS)) {
                    uint32_t n_bits = 0u;
                    for (uint32_t tmp = t_max; tmp > 0u; tmp >>= 1u) n_bits++;
                    if (ensure_dyadic_basis(blk, all_instrs, n_bits) != 0) return -2;
                    d_col++;

                    /* Apply dyadic basis bits with active-context compaction on idx[0..sub_B-1] */
                    for (uint32_t j = 0u; j < n_bits; j++) {
                        uint32_t cnt = 0u;
                        for (uint32_t i = 0u; i < sub_B; i++) {
                            if ((sub_trips[i] >> j) & 1u) sub_idx[cnt++] = idx[i];
                        }
                        if (cnt == 0u) continue;
                        const GnoV83Matrix *Pj = &blk->dyadic_basis[j];
                        gather_rows(Pj->read_reg_mask, S_cur, S_sub_a, sub_idx, cnt, B);
                        apply_matrix_contig(Pj, S_sub_a, S_sub_b, cnt, pol->density_thresh_permille);
                        scatter_rows(Pj->dirty_reg_mask, S_sub_b, S_cur, sub_idx, cnt, B);
                    }

                    /* Update cond_reg, rem_steps, and PC exactly */
                    for (uint32_t i = 0u; i < sub_B; i++) {
                        uint32_t b = idx[i];
                        uint32_t t = sub_trips[i];
                        uint64_t c = rc_row[b];
                        b_ex += t;
                        i_ex += (uint64_t)t * (uint64_t)desc->n_instr;
                        rem_steps[b] -= t;
                        if (c <= (uint64_t)t) {
                            rc_row[b] = 0ULL;
                            pc[b] = desc->target_false;
                        } else {
                            rc_row[b] = c - (uint64_t)t;
                            pc[b] = k;
                        }
                    }
                    continue;
                }
            }

            /* Standard PC-Bucket Fused Execution (1 superstep for this bucket) */
            gather_rows(blk->read_reg_mask, S_cur, S_sub_a, idx, sub_B, B);
            uint64_t *cur_buf = S_sub_a;
            uint64_t *alt_buf = S_sub_b;

            for (uint32_t s = 0u; s < blk->n_segs; s++) {
                const GnoV83Seg *sg = &blk->segs[s];
                if (sg->is_fused && sg->mat) {
                    apply_matrix_contig(sg->mat, cur_buf, alt_buf, sub_B, pol->density_thresh_permille);
                    /* Preserve untouched rows needed by later segments/terminator */
                    uint64_t keep = blk->read_reg_mask & ~sg->mat->dirty_reg_mask;
                    while (keep) {
                        uint32_t r = (uint32_t)__builtin_ctzll(keep);
                        keep &= (keep - 1ULL);
                        memcpy(&alt_buf[(size_t)r * sub_B], &cur_buf[(size_t)r * sub_B], (size_t)sub_B * sizeof(uint64_t));
                    }
                    uint64_t *sw = cur_buf; cur_buf = alt_buf; alt_buf = sw;
                } else {
                    exec_raw_slice_contig(&bi[sg->start], sg->len, cur_buf, sub_B);
                }
            }

            /* Evaluate terminator on cur_buf and update pc + rem_steps */
            uint32_t cr = desc->cond_reg < GNO_V83_DIM ? desc->cond_reg : 0u;
            uint64_t *rc_sub = &cur_buf[(size_t)cr * sub_B];
            for (uint32_t i = 0u; i < sub_B; i++) {
                uint32_t b = idx[i];
                rem_steps[b] -= 1u;
                b_ex++;
                i_ex += desc->n_instr;
                switch (desc->term_kind) {
                    case GNO_V83_TERM_HALT:       pc[b] = GNO_V83_HALT; break;
                    case GNO_V83_TERM_JUMP:       pc[b] = desc->target_true; break;
                    case GNO_V83_TERM_BRANCH_BIT: pc[b] = ((rc_sub[i] >> (desc->cond_shift & 63u)) & 1ULL) ? desc->target_true : desc->target_false; break;
                    case GNO_V83_TERM_BRANCH_LT:  pc[b] = (rc_sub[i] < desc->cond_imm) ? desc->target_true : desc->target_false; break;
                    case GNO_V83_TERM_LOOP_DEC:
                        if (rc_sub[i] > 1ULL) { rc_sub[i] -= 1ULL; pc[b] = desc->target_true; }
                        else { rc_sub[i] = 0ULL; pc[b] = desc->target_false; }
                        break;
                    default: pc[b] = GNO_V83_HALT; break;
                }
            }

            scatter_rows(blk->dirty_reg_mask, cur_buf, S_cur, idx, sub_B, B);
        }
    }

    *out_supersteps = ss;
    *out_dyadic_collapses = d_col;
    *out_blk_execs = b_ex;
    *out_ins_execs = i_ex;
    return 0;
}

int gno_v83_run_cfg(
    const GnoV83Instr *all_instrs,
    uint32_t total_instrs,
    const GnoV83BlockDesc *blocks,
    uint32_t n_blocks,
    const uint32_t *init_pc,
    const uint32_t *init_loop_cnt,
    uint32_t batch_size,
    uint32_t max_steps,
    uint32_t mode,
    const GnoV83Policy *policy_in,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV83BenchResult *out
) {
    (void)total_instrs;
    if (!all_instrs || !blocks || !init_pc || !out || batch_size == 0u || n_blocks == 0u || n_blocks > GNO_V83_MAX_BLOCKS) {
        return -1;
    }
    memset(out, 0, sizeof(*out));

    GnoV83Policy pol;
    if (policy_in) {
        pol = *policy_in;
    } else {
        pol.density_thresh_permille = 350u;
        pol.compact_thresh_permille = 700u;
        pol.min_blk_instr_for_fuse = 8u;
        pol.min_t_for_dyadic = 4u;
        pol.delta_rollback = 1u;
    }

    const uint32_t D = GNO_V83_DIM;
    size_t total_words = (size_t)D * batch_size;
    size_t alloc_bytes = ((total_words * sizeof(uint64_t) + 63u) & ~(size_t)63u);
    size_t u32_bytes = (((size_t)batch_size * sizeof(uint32_t) + 63u) & ~(size_t)63u);

    uint64_t *S_cur = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint64_t *S_sub_a = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint64_t *S_sub_b = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint32_t *pc = (uint32_t *)aligned_alloc(64, u32_bytes);
    uint32_t *next_pc = (uint32_t *)aligned_alloc(64, u32_bytes);
    uint32_t *rem_steps = (uint32_t *)aligned_alloc(64, u32_bytes);
    uint32_t *bkt_idx = (uint32_t *)aligned_alloc(64, u32_bytes);
    uint32_t *sub_trips = (uint32_t *)aligned_alloc(64, u32_bytes);
    uint32_t *sub_idx = (uint32_t *)aligned_alloc(64, u32_bytes);

    if (!S_cur || !S_sub_a || !S_sub_b || !S_snap || !pc || !next_pc || !rem_steps || !bkt_idx || !sub_trips || !sub_idx) {
        free(S_cur); free(S_sub_a); free(S_sub_b); free(S_snap);
        free(pc); free(next_pc); free(rem_steps); free(bkt_idx); free(sub_trips); free(sub_idx);
        return -2;
    }

    /* Deterministic state initialization */
    uint64_t rng = (uint64_t)seed * 0x9e3779b97f4a7c15ULL + 1ULL;
    for (uint32_t r = 0u; r < GNO_V83_CONST_LANE; r++) {
        uint64_t *row = &S_cur[(size_t)r * batch_size];
        for (uint32_t b = 0u; b < batch_size; b++) row[b] = splitmix64_v83(&rng);
    }
    for (uint32_t b = 0u; b < batch_size; b++) {
        S_cur[(size_t)GNO_V83_CONST_LANE * batch_size + b] = 1ULL;
        if (init_loop_cnt) S_cur[b] = (uint64_t)init_loop_cnt[b];
        pc[b] = init_pc[b];
        rem_steps[b] = max_steps;
    }

    /* Phase 1: Compile CFG basic blocks & select execution mode */
    double t_c0 = now_us_v83();
    GnoV83CompiledBlock cb[GNO_V83_MAX_BLOCKS];
    memset(cb, 0, sizeof(cb));
    uint64_t global_dirty = 0ULL;

    /* Compute global dirty mask even for scalar/SIMT modes so delta rollback is fair */
    for (uint32_t k = 0u; k < n_blocks; k++) {
        const GnoV83Instr *bi = &all_instrs[blocks[k].instr_offset];
        for (uint32_t i = 0u; i < blocks[k].n_instr; i++) {
            if (bi[i].dst < GNO_V83_CONST_LANE) global_dirty |= (1ULL << bi[i].dst);
            if (bi[i].op == GNO_V83_OP_SWAP && bi[i].src < GNO_V83_CONST_LANE) global_dirty |= (1ULL << bi[i].src);
        }
        if (blocks[k].term_kind == GNO_V83_TERM_LOOP_DEC && blocks[k].cond_reg < GNO_V83_CONST_LANE) {
            global_dirty |= (1ULL << blocks[k].cond_reg);
        }
    }

    uint32_t sel_mode = mode;
    if (mode == GNO_V83_MODE_AUTO) {
        uint32_t has_loop = 0u, max_blk_ins = 0u;
        for (uint32_t k = 0u; k < n_blocks; k++) {
            if (blocks[k].n_instr > max_blk_ins) max_blk_ins = blocks[k].n_instr;
            if (blocks[k].term_kind == GNO_V83_TERM_LOOP_DEC && blocks[k].target_true == k) has_loop = 1u;
        }
        (void)max_blk_ins;
        if (batch_size < 16u) {
            sel_mode = GNO_V83_MODE_SCALAR_CFG;
        } else if (has_loop) {
            sel_mode = GNO_V83_MODE_CFG_DYADIC;
        } else {
            sel_mode = GNO_V83_MODE_CFG_PC_COMPACT;
        }
    }

    if (sel_mode == GNO_V83_MODE_CFG_PC_COMPACT || sel_mode == GNO_V83_MODE_CFG_DYADIC) {
        if (compile_cfg_blocks(all_instrs, blocks, n_blocks, &pol, cb, &global_dirty) != 0) {
            free_compiled_blocks(cb, n_blocks);
            free(S_cur); free(S_sub_a); free(S_sub_b); free(S_snap);
            free(pc); free(next_pc); free(rem_steps); free(bkt_idx); free(sub_trips); free(sub_idx);
            return -3;
        }
    }
    double t_compile = now_us_v83() - t_c0;

    /* Phase 2: Dirty-register delta snapshot */
    double t_a0 = now_us_v83();
    uint32_t dirty_regs = (uint32_t)__builtin_popcountll(global_dirty);
    if (tx_abort_every > 0u) {
        if (pol.delta_rollback && dirty_regs < GNO_V83_DIM) {
            uint64_t dm = global_dirty;
            while (dm) {
                uint32_t r = (uint32_t)__builtin_ctzll(dm);
                dm &= (dm - 1ULL);
                memcpy(&S_snap[(size_t)r * batch_size], &S_cur[(size_t)r * batch_size], (size_t)batch_size * sizeof(uint64_t));
            }
        } else {
            memcpy(S_snap, S_cur, total_words * sizeof(uint64_t));
            dirty_regs = GNO_V83_DIM;
        }
    }
    double t_snap = now_us_v83() - t_a0;

    /* Phase 3: Execute selected CFG engine */
    double t_e0 = now_us_v83();
    uint32_t supersteps = 0u, dyadic_collapses = 0u;
    uint64_t blk_execs = 0ULL, ins_execs = 0ULL;
    int rc_exec = 0;

    if (sel_mode == GNO_V83_MODE_SCALAR_CFG) {
        exec_scalar_cfg(all_instrs, blocks, n_blocks, S_cur, pc, batch_size, max_steps, &blk_execs, &ins_execs);
    } else if (sel_mode == GNO_V83_MODE_SIMT_DIVERGENT) {
        exec_simt_divergent_cfg(all_instrs, blocks, n_blocks, S_cur, pc, next_pc, batch_size, max_steps, &supersteps, &blk_execs, &ins_execs);
    } else {
        rc_exec = exec_cfg_pc_compacted(
            all_instrs, cb, n_blocks, S_cur, S_sub_a, S_sub_b, pc, rem_steps,
            bkt_idx, sub_trips, sub_idx, batch_size, &pol,
            (sel_mode == GNO_V83_MODE_CFG_DYADIC) ? 1 : 0,
            &supersteps, &dyadic_collapses, &blk_execs, &ins_execs
        );
    }
    double t_exec = now_us_v83() - t_e0;

    /* Phase 4: Delta rollback */
    double t_r0 = now_us_v83();
    uint32_t aborted = 0u;
    if (tx_abort_every > 0u) {
        if (pol.delta_rollback && dirty_regs < GNO_V83_DIM) {
            uint64_t dm = global_dirty;
            while (dm) {
                uint32_t r = (uint32_t)__builtin_ctzll(dm);
                dm &= (dm - 1ULL);
                uint64_t *dst_row = &S_cur[(size_t)r * batch_size];
                const uint64_t *src_row = &S_snap[(size_t)r * batch_size];
                for (uint32_t b = 0u; b < batch_size; b += tx_abort_every) dst_row[b] = src_row[b];
            }
            aborted = (batch_size + tx_abort_every - 1u) / tx_abort_every;
        } else {
            for (uint32_t b = 0u; b < batch_size; b += tx_abort_every) {
                for (uint32_t r = 0u; r < D; r++) S_cur[(size_t)r * batch_size + b] = S_snap[(size_t)r * batch_size + b];
                aborted++;
            }
        }
    }
    double t_abort = t_snap + (now_us_v83() - t_r0);

    uint64_t x = 0ULL;
    for (size_t i = 0u; i < total_words; i++) {
        x ^= S_cur[i] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
    }
    for (uint32_t b = 0u; b < batch_size; b++) {
        x ^= (uint64_t)pc[b] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
    }

    out->mode_requested = mode;
    out->mode_selected = sel_mode;
    out->n_blocks = n_blocks;
    out->batch_size = batch_size;
    out->max_steps = max_steps;
    out->supersteps = supersteps;
    out->dyadic_collapses = dyadic_collapses;
    out->dirty_regs = dirty_regs;
    out->total_block_execs = blk_execs;
    out->total_instr_execs = ins_execs;
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->tx_abort_us = t_abort;
    out->total_us = ((mode == GNO_V83_MODE_SCALAR_CFG || mode == GNO_V83_MODE_SIMT_DIVERGENT) ? 0.0 : t_compile) + t_exec + t_abort;
    out->g_eff_ops_per_sec = (out->total_us > 0.0) ? ((double)ins_execs / (out->total_us * 1e3)) : 0.0;
    out->state_xor_64 = x;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    out->tx_aborted = aborted;

    free_compiled_blocks(cb, n_blocks);
    free(S_cur); free(S_sub_a); free(S_sub_b); free(S_snap);
    free(pc); free(next_pc); free(rem_steps); free(bkt_idx); free(sub_trips); free(sub_idx);
    return rc_exec;
}
