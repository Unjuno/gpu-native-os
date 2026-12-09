#define _POSIX_C_SOURCE 200809L

#include "gno_v86_conflict_graph_isa.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V86_HAS_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define GNO_V86_HAS_AVX512 0
#define GNO_V86_HAS_AVX2   1
#else
#define GNO_V86_HAS_AVX512 0
#define GNO_V86_HAS_AVX2   0
#endif

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint32_t popcnt64(uint64_t x) {
    return (uint32_t)__builtin_popcountll(x);
}

/* =========================================================================
 * Exact 64x64 Z/2^64Z Matrix & CSR Primitives
 * ========================================================================= */
typedef struct {
    uint64_t m[GNO_V86_DIM][GNO_V86_DIM];
} Mat64;

typedef struct {
    uint32_t row_ptr[GNO_V86_DIM + 1u];
    uint8_t  col_idx[GNO_V86_DIM * GNO_V86_DIM];
    uint64_t val[GNO_V86_DIM * GNO_V86_DIM];
    uint32_t nnz;
    uint32_t nnz_non_id;
} Csr64;

static void mat64_identity(Mat64 *M) {
    memset(M, 0, sizeof(*M));
    for (uint32_t i = 0u; i < GNO_V86_DIM; i++) M->m[i][i] = 1ULL;
}

static void mat64_mul(const Mat64 *A, const Mat64 *B, Mat64 *C) {
    Mat64 out;
    memset(&out, 0, sizeof(out));
    for (uint32_t i = 0u; i < GNO_V86_DIM; i++) {
        uint64_t *ci = out.m[i];
        for (uint32_t k = 0u; k < GNO_V86_DIM; k++) {
            uint64_t aik = A->m[i][k];
            if (aik == 0ULL) continue;
            const uint64_t *bk = B->m[k];
            for (uint32_t j = 0u; j < GNO_V86_DIM; j++) {
                ci[j] += aik * bk[j];
            }
        }
    }
    *C = out;
}

static void mat64_to_csr(const Mat64 *M, Csr64 *csr) {
    uint32_t pos = 0u;
    uint32_t non_id = 0u;
    for (uint32_t r = 0u; r < GNO_V86_DIM; r++) {
        csr->row_ptr[r] = pos;
        for (uint32_t c = 0u; c < GNO_V86_DIM; c++) {
            uint64_t v = M->m[r][c];
            if (v != 0ULL) {
                csr->col_idx[pos] = (uint8_t)c;
                csr->val[pos] = v;
                pos++;
                if (!(r == c && v == 1ULL)) non_id++;
            }
        }
    }
    csr->row_ptr[GNO_V86_DIM] = pos;
    csr->nnz = pos;
    csr->nnz_non_id = non_id;
}

static inline int is_affine_op(uint8_t op) {
    return op <= GNO_V86_OP_LOADI;
}

static void mat64_apply_affine_instr(Mat64 *M, const GnoV86Instr *ins) {
    uint32_t dst = ins->dst;
    uint32_t src = ins->src;
    if (dst >= GNO_V86_CONST_LANE) return;
    switch (ins->op) {
        case GNO_V86_OP_MOV:
            if (src < GNO_V86_DIM) memcpy(M->m[dst], M->m[src], sizeof(uint64_t) * GNO_V86_DIM);
            break;
        case GNO_V86_OP_ADD:
            if (src < GNO_V86_DIM) {
                for (uint32_t c = 0u; c < GNO_V86_DIM; c++) M->m[dst][c] += M->m[src][c];
            }
            break;
        case GNO_V86_OP_SUB:
            if (src < GNO_V86_DIM) {
                for (uint32_t c = 0u; c < GNO_V86_DIM; c++) M->m[dst][c] -= M->m[src][c];
            }
            break;
        case GNO_V86_OP_ADDI:
            M->m[dst][GNO_V86_CONST_LANE] += ins->imm;
            break;
        case GNO_V86_OP_MULI:
            for (uint32_t c = 0u; c < GNO_V86_DIM; c++) M->m[dst][c] *= ins->imm;
            break;
        case GNO_V86_OP_MAC:
            if (src < GNO_V86_DIM) {
                for (uint32_t c = 0u; c < GNO_V86_DIM; c++) M->m[dst][c] += ins->imm * M->m[src][c];
            }
            break;
        case GNO_V86_OP_SWAP:
            if (src < GNO_V86_CONST_LANE && src != dst) {
                for (uint32_t c = 0u; c < GNO_V86_DIM; c++) {
                    uint64_t t = M->m[dst][c];
                    M->m[dst][c] = M->m[src][c];
                    M->m[src][c] = t;
                }
            }
            break;
        case GNO_V86_OP_LOADI:
            memset(M->m[dst], 0, sizeof(uint64_t) * GNO_V86_DIM);
            M->m[dst][GNO_V86_CONST_LANE] = ins->imm;
            break;
        default:
            break;
    }
}

/* =========================================================================
 * Vectorized Row Operations (AVX-512DQ / AVX2 / Scalar)
 * ========================================================================= */
static inline void vec_fmadd_u64(uint64_t *__restrict__ acc, const uint64_t *__restrict__ src, uint64_t coeff, uint32_t n) {
    uint32_t b = 0u;
#if GNO_V86_HAS_AVX512
    if (coeff == 1ULL) {
        for (; b + 8u <= n; b += 8u) {
            __m512i va = _mm512_loadu_si512((const void *)(acc + b));
            __m512i vs = _mm512_loadu_si512((const void *)(src + b));
            _mm512_storeu_si512((void *)(acc + b), _mm512_add_epi64(va, vs));
        }
    } else {
        __m512i vc = _mm512_set1_epi64((long long)coeff);
        for (; b + 8u <= n; b += 8u) {
            __m512i va = _mm512_loadu_si512((const void *)(acc + b));
            __m512i vs = _mm512_loadu_si512((const void *)(src + b));
            _mm512_storeu_si512((void *)(acc + b), _mm512_add_epi64(va, _mm512_mullo_epi64(vs, vc)));
        }
    }
#elif GNO_V86_HAS_AVX2
    if (coeff == 1ULL) {
        for (; b + 4u <= n; b += 4u) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(acc + b));
            __m256i vs = _mm256_loadu_si256((const __m256i *)(src + b));
            _mm256_storeu_si256((__m256i *)(acc + b), _mm256_add_epi64(va, vs));
        }
    }
#endif
    for (; b < n; b++) acc[b] += coeff * src[b];
}

static inline void vec_scale_u64(uint64_t *__restrict__ dst, const uint64_t *__restrict__ src, uint64_t coeff, uint32_t n) {
    if (coeff == 1ULL) {
        if (dst != src) memcpy(dst, src, (size_t)n * sizeof(uint64_t));
        return;
    }
    uint32_t b = 0u;
#if GNO_V86_HAS_AVX512
    __m512i vc = _mm512_set1_epi64((long long)coeff);
    for (; b + 8u <= n; b += 8u) {
        __m512i vs = _mm512_loadu_si512((const void *)(src + b));
        _mm512_storeu_si512((void *)(dst + b), _mm512_mullo_epi64(vs, vc));
    }
#endif
    for (; b < n; b++) dst[b] = coeff * src[b];
}

static void apply_csr_batch(const Csr64 *csr, uint64_t *S, uint64_t *S_tmp, uint32_t B) {
    uint64_t dirty_mask = 0ULL;
    for (uint32_t r = 0u; r < GNO_V86_CONST_LANE; r++) {
        uint32_t s = csr->row_ptr[r];
        uint32_t e = csr->row_ptr[r + 1u];
        if (e == s + 1u && csr->col_idx[s] == (uint8_t)r && csr->val[s] == 1ULL) continue;
        dirty_mask |= (1ULL << r);
        uint64_t *out = S_tmp + (size_t)r * B;
        if (s == e) {
            memset(out, 0, (size_t)B * sizeof(uint64_t));
        } else {
            vec_scale_u64(out, S + (size_t)csr->col_idx[s] * B, csr->val[s], B);
            for (uint32_t p = s + 1u; p < e; p++) {
                vec_fmadd_u64(out, S + (size_t)csr->col_idx[p] * B, csr->val[p], B);
            }
        }
    }
    uint64_t m = dirty_mask;
    while (m) {
        uint32_t r = (uint32_t)__builtin_ctzll(m);
        m &= m - 1ULL;
        memcpy(S + (size_t)r * B, S_tmp + (size_t)r * B, (size_t)B * sizeof(uint64_t));
    }
}

static void apply_dense_batch(const Mat64 *M, uint64_t *S, uint64_t *S_tmp, uint32_t B) {
    uint64_t dirty_mask = 0ULL;
    for (uint32_t r = 0u; r < GNO_V86_CONST_LANE; r++) {
        const uint64_t *mr = M->m[r];
        int is_id = 1;
        for (uint32_t c = 0u; c < GNO_V86_DIM; c++) {
            uint64_t expect = (c == r) ? 1ULL : 0ULL;
            if (mr[c] != expect) { is_id = 0; break; }
        }
        if (is_id) continue;
        dirty_mask |= (1ULL << r);
        uint64_t *out = S_tmp + (size_t)r * B;
        int first = 1;
        for (uint32_t c = 0u; c < GNO_V86_DIM; c++) {
            uint64_t coeff = mr[c];
            if (coeff == 0ULL) continue;
            if (first) {
                vec_scale_u64(out, S + (size_t)c * B, coeff, B);
                first = 0;
            } else {
                vec_fmadd_u64(out, S + (size_t)c * B, coeff, B);
            }
        }
        if (first) memset(out, 0, (size_t)B * sizeof(uint64_t));
    }
    uint64_t m = dirty_mask;
    while (m) {
        uint32_t r = (uint32_t)__builtin_ctzll(m);
        m &= m - 1ULL;
        memcpy(S + (size_t)r * B, S_tmp + (size_t)r * B, (size_t)B * sizeof(uint64_t));
    }
}

/* =========================================================================
 * Per-Context OCC Sparse Read + Ordered Write/Commutative-Atomic Log
 * ========================================================================= */
#define TX_OP_STORE       1u
#define TX_OP_ATOMIC_ADD  2u
#define TX_OP_ATOMIC_XOR  3u

#define ABORT_KIND_ADD_ONLY  1u
#define ABORT_KIND_XOR_ONLY  2u
#define ABORT_KIND_NON_COMM  3u

typedef struct {
    uint32_t r_addr[GNO_V86_MAX_TX_READS];
    uint32_t op_addr[GNO_V86_MAX_TX_OPS];
    uint64_t op_val[GNO_V86_MAX_TX_OPS];
    uint8_t  op_kind[GNO_V86_MAX_TX_OPS];
    uint8_t  n_reads;
    uint8_t  n_ops;
    uint8_t  read_overflow;
    uint8_t  op_overflow;
} TxLog;

static inline uint64_t tx_read_word(TxLog *log, const uint64_t *mem, uint32_t addr) {
    /* Find latest STORE to addr in this transaction */
    int last_store = -1;
    for (int i = (int)log->n_ops - 1; i >= 0; i--) {
        if (log->op_addr[i] == addr && log->op_kind[i] == TX_OP_STORE) {
            last_store = i;
            break;
        }
    }
    uint64_t val;
    int replay_start;
    if (last_store >= 0) {
        val = log->op_val[last_store];
        replay_start = last_store + 1;
    } else {
        /* Observe committed mem[addr] -> record in read set */
        int found = 0;
        for (uint32_t r = 0u; r < log->n_reads; r++) {
            if (log->r_addr[r] == addr) { found = 1; break; }
        }
        if (!found) {
            if (log->n_reads < GNO_V86_MAX_TX_READS) {
                log->r_addr[log->n_reads++] = addr;
            } else {
                log->read_overflow = 1u;
            }
        }
        val = mem[addr];
        replay_start = 0;
    }
    for (int i = replay_start; i < (int)log->n_ops; i++) {
        if (log->op_addr[i] == addr) {
            if (log->op_kind[i] == TX_OP_ATOMIC_ADD)      val += log->op_val[i];
            else if (log->op_kind[i] == TX_OP_ATOMIC_XOR) val ^= log->op_val[i];
        }
    }
    return val;
}

static inline void tx_append_op(TxLog *log, uint8_t kind, uint32_t addr, uint64_t val) {
    if (log->n_ops < GNO_V86_MAX_TX_OPS) {
        uint32_t idx = log->n_ops++;
        log->op_kind[idx] = kind;
        log->op_addr[idx] = addr;
        log->op_val[idx]  = val;
    } else {
        log->op_overflow = 1u;
    }
}

/* =========================================================================
 * Compile-Time Exact Monotone Load-Taint Analysis (Sound Zero-False-Negative)
 * ========================================================================= */
static uint32_t analyze_addr_load_taint(
    const GnoV86Instr *instrs,
    const GnoV86BlockDesc *blocks,
    uint32_t n_blocks,
    uint8_t has_any_mem_op
) {
    if (!has_any_mem_op) return 0u;
    uint64_t taint = 0ULL;
    uint32_t tainted_addr_or_br = 0u;

    for (uint32_t iter = 0u; iter < GNO_V86_DIM; iter++) {
        uint64_t prev = taint;
        for (uint32_t k = 0u; k < n_blocks; k++) {
            uint32_t off = blocks[k].instr_offset;
            uint32_t n   = blocks[k].n_instr;
            for (uint32_t i = 0u; i < n; i++) {
                const GnoV86Instr *ins = &instrs[off + i];
                uint32_t dst = ins->dst;
                uint32_t src = ins->src;
                if (ins->op == GNO_V86_OP_LOAD_IND) {
                    if (src < GNO_V86_DIM && ((taint >> src) & 1ULL)) tainted_addr_or_br = 1u;
                    if (dst < GNO_V86_CONST_LANE) taint |= (1ULL << dst);
                } else if (ins->op == GNO_V86_OP_STORE_IND ||
                           ins->op == GNO_V86_OP_ATOMIC_ADD_IND ||
                           ins->op == GNO_V86_OP_ATOMIC_XOR_IND) {
                    if (dst < GNO_V86_DIM && ((taint >> dst) & 1ULL)) tainted_addr_or_br = 1u;
                } else if (dst < GNO_V86_CONST_LANE) {
                    switch (ins->op) {
                        case GNO_V86_OP_MOV:
                        case GNO_V86_OP_ADD:
                        case GNO_V86_OP_SUB:
                        case GNO_V86_OP_MAC:
                        case GNO_V86_OP_XOR:
                        case GNO_V86_OP_AND:
                        case GNO_V86_OP_OR:
                        case GNO_V86_OP_CMOV_LT:
                            if (src < GNO_V86_DIM && ((taint >> src) & 1ULL)) taint |= (1ULL << dst);
                            break;
                        case GNO_V86_OP_SWAP:
                            if (src < GNO_V86_CONST_LANE) {
                                if (((taint >> dst) & 1ULL) || ((taint >> src) & 1ULL)) {
                                    taint |= (1ULL << dst) | (1ULL << src);
                                }
                            }
                            break;
                        default:
                            break;
                    }
                }
            }
            if ((blocks[k].term_kind == GNO_V86_TERM_BRANCH_BIT ||
                 blocks[k].term_kind == GNO_V86_TERM_BRANCH_LT ||
                 blocks[k].term_kind == GNO_V86_TERM_LOOP_DEC) &&
                blocks[k].cond_reg < GNO_V86_DIM &&
                ((taint >> blocks[k].cond_reg) & 1ULL)) {
                tainted_addr_or_br = 1u;
            }
        }
        if (taint == prev || tainted_addr_or_br) break;
    }
    return tainted_addr_or_br;
}

/* =========================================================================
 * Lazy-Allocated Compiled Block & Multi-Block Affine Cycle Descriptors
 * ========================================================================= */
#define GNO_V86_MAX_SEGMENTS 16u

typedef struct {
    uint8_t  is_fused;
    uint8_t  use_dense;
    uint32_t start;
    uint32_t count;
    Mat64   *mat;
    Csr64   *csr;
} CompiledSeg;

typedef struct {
    uint32_t    n_segs;
    CompiledSeg segs[GNO_V86_MAX_SEGMENTS];
    uint8_t     pure_affine;
    uint8_t     has_mem_op;
    uint8_t     has_load_op;
    uint8_t     has_store_op;
    uint64_t    dirty_mask;
    uint64_t    read_mask;
    Mat64      *full_mat;
    uint8_t     is_cycle_entry;
    uint8_t     cycle_len;
    uint8_t     cycle_blocks[GNO_V86_MAX_CYCLE_LEN];
    uint32_t    cycle_exit_pc;
    uint32_t    cycle_cond_reg;
    uint32_t    cycle_instr_sum;
    uint8_t     powers_ready;
    Mat64      *M_cycle;
    Mat64      *P_dense;
    Csr64      *P_csr;
} CompiledBlock;

static void free_compiled_blocks(CompiledBlock *cblocks, uint32_t n_blocks) {
    for (uint32_t k = 0u; k < n_blocks; k++) {
        for (uint32_t s = 0u; s < cblocks[k].n_segs; s++) {
            free(cblocks[k].segs[s].mat);
            free(cblocks[k].segs[s].csr);
        }
        free(cblocks[k].full_mat);
        free(cblocks[k].M_cycle);
        free(cblocks[k].P_dense);
        free(cblocks[k].P_csr);
    }
    free(cblocks);
}

static void compile_block(
    const GnoV86Instr *instrs,
    const GnoV86BlockDesc *blk,
    const GnoV86Policy *pol,
    CompiledBlock *cb
) {
    memset(cb, 0, sizeof(*cb));
    cb->pure_affine = 1u;
    uint32_t off = blk->instr_offset;
    uint32_t n = blk->n_instr;

    for (uint32_t i = 0u; i < n; i++) {
        const GnoV86Instr *ins = &instrs[off + i];
        if (!is_affine_op(ins->op)) cb->pure_affine = 0u;
        if (ins->op == GNO_V86_OP_LOAD_IND) {
            cb->has_mem_op = 1u;
            cb->has_load_op = 1u;
            if (ins->dst < GNO_V86_CONST_LANE) cb->dirty_mask |= (1ULL << ins->dst);
            if (ins->src < GNO_V86_DIM) cb->read_mask |= (1ULL << ins->src);
        } else if (ins->op == GNO_V86_OP_STORE_IND ||
                   ins->op == GNO_V86_OP_ATOMIC_ADD_IND ||
                   ins->op == GNO_V86_OP_ATOMIC_XOR_IND) {
            cb->has_mem_op = 1u;
            cb->has_store_op = 1u;
            if (ins->dst < GNO_V86_DIM) cb->read_mask |= (1ULL << ins->dst);
            if (ins->src < GNO_V86_DIM) cb->read_mask |= (1ULL << ins->src);
        } else {
            if (ins->dst < GNO_V86_CONST_LANE) cb->dirty_mask |= (1ULL << ins->dst);
            if (ins->op == GNO_V86_OP_SWAP && ins->src < GNO_V86_CONST_LANE) {
                cb->dirty_mask |= (1ULL << ins->src);
                cb->read_mask |= (1ULL << ins->src) | (1ULL << ins->dst);
            } else {
                if (ins->src < GNO_V86_DIM) cb->read_mask |= (1ULL << ins->src);
                if (ins->op != GNO_V86_OP_MOV && ins->op != GNO_V86_OP_LOADI && ins->dst < GNO_V86_DIM) {
                    cb->read_mask |= (1ULL << ins->dst);
                }
            }
        }
    }
    if (blk->term_kind == GNO_V86_TERM_LOOP_DEC && blk->cond_reg < GNO_V86_CONST_LANE) {
        cb->dirty_mask |= (1ULL << blk->cond_reg);
        cb->read_mask |= (1ULL << blk->cond_reg);
    } else if ((blk->term_kind == GNO_V86_TERM_BRANCH_BIT || blk->term_kind == GNO_V86_TERM_BRANCH_LT) &&
               blk->cond_reg < GNO_V86_DIM) {
        cb->read_mask |= (1ULL << blk->cond_reg);
    }

    uint32_t i = 0u;
    while (i < n && cb->n_segs < GNO_V86_MAX_SEGMENTS) {
        if (!is_affine_op(instrs[off + i].op)) {
            uint32_t st = i;
            while (i < n && !is_affine_op(instrs[off + i].op)) i++;
            CompiledSeg *seg = &cb->segs[cb->n_segs++];
            seg->is_fused = 0u;
            seg->start = off + st;
            seg->count = i - st;
            continue;
        }
        uint32_t st = i;
        uint64_t seg_dirty = 0ULL;
        while (i < n && is_affine_op(instrs[off + i].op)) {
            const GnoV86Instr *ins = &instrs[off + i];
            if (ins->dst < GNO_V86_CONST_LANE) seg_dirty |= (1ULL << ins->dst);
            if (ins->op == GNO_V86_OP_SWAP && ins->src < GNO_V86_CONST_LANE) seg_dirty |= (1ULL << ins->src);
            i++;
        }
        uint32_t K = i - st;
        uint32_t r = popcnt64(seg_dirty);
        CompiledSeg *seg = &cb->segs[cb->n_segs++];
        seg->start = off + st;
        seg->count = K;

        if (K >= pol->min_blk_instr_for_fuse && (r * r <= 2u * K)) {
            seg->mat = (Mat64 *)malloc(sizeof(Mat64));
            seg->csr = (Csr64 *)malloc(sizeof(Csr64));
            if (seg->mat && seg->csr) {
                mat64_identity(seg->mat);
                for (uint32_t j = 0u; j < K; j++) mat64_apply_affine_instr(seg->mat, &instrs[off + st + j]);
                mat64_to_csr(seg->mat, seg->csr);
                uint32_t dens = (seg->csr->nnz_non_id * 1000u) / (GNO_V86_CONST_LANE * GNO_V86_DIM);
                seg->use_dense = (dens >= pol->density_thresh_permille) ? 1u : 0u;
                seg->is_fused = 1u;
            } else {
                free(seg->mat); free(seg->csr);
                seg->mat = NULL; seg->csr = NULL;
                seg->is_fused = 0u;
            }
        } else {
            seg->is_fused = 0u;
        }
    }
}

static void detect_multiblock_affine_cycles(
    const GnoV86Instr *instrs,
    const GnoV86BlockDesc *blocks,
    uint32_t n_blocks,
    CompiledBlock *cblocks
) {
    for (uint32_t k0 = 0u; k0 < n_blocks; k0++) {
        if (!cblocks[k0].pure_affine || cblocks[k0].has_mem_op) continue;
        uint8_t chain[GNO_V86_MAX_CYCLE_LEN];
        uint32_t visited_mask = 0u;
        uint32_t cur = k0;
        uint32_t len = 0u;
        uint32_t instr_sum = 0u;
        int valid = 0;

        while (len < GNO_V86_MAX_CYCLE_LEN) {
            if (cur >= n_blocks || (visited_mask & (1u << cur))) break;
            if (!cblocks[cur].pure_affine || cblocks[cur].has_mem_op) break;
            visited_mask |= (1u << cur);
            chain[len++] = (uint8_t)cur;
            instr_sum += blocks[cur].n_instr;

            const GnoV86BlockDesc *b = &blocks[cur];
            if (b->term_kind == GNO_V86_TERM_JUMP) {
                cur = b->target_true;
            } else if (b->term_kind == GNO_V86_TERM_LOOP_DEC &&
                       b->target_true == k0 &&
                       b->cond_reg < GNO_V86_CONST_LANE) {
                valid = 1;
                break;
            } else {
                break;
            }
        }
        if (!valid) continue;

        uint32_t tail_blk = chain[len - 1u];
        uint32_t creg = blocks[tail_blk].cond_reg;

        int creg_clobbered = 0;
        for (uint32_t idx = 0u; idx < len; idx++) {
            uint32_t bk = chain[idx];
            uint32_t off = blocks[bk].instr_offset;
            for (uint32_t j = 0u; j < blocks[bk].n_instr; j++) {
                const GnoV86Instr *ins = &instrs[off + j];
                if (ins->dst == creg || (ins->op == GNO_V86_OP_SWAP && ins->src == creg)) {
                    creg_clobbered = 1;
                    break;
                }
            }
            if (creg_clobbered) break;
        }
        if (creg_clobbered) continue;

        Mat64 *M_cyc = (Mat64 *)malloc(sizeof(Mat64));
        if (!M_cyc) continue;
        mat64_identity(M_cyc);
        for (uint32_t idx = 0u; idx < len; idx++) {
            uint32_t bk = chain[idx];
            if (!cblocks[bk].full_mat) {
                cblocks[bk].full_mat = (Mat64 *)malloc(sizeof(Mat64));
                if (!cblocks[bk].full_mat) { free(M_cyc); M_cyc = NULL; break; }
                mat64_identity(cblocks[bk].full_mat);
                uint32_t off = blocks[bk].instr_offset;
                for (uint32_t j = 0u; j < blocks[bk].n_instr; j++) {
                    mat64_apply_affine_instr(cblocks[bk].full_mat, &instrs[off + j]);
                }
            }
            Mat64 tmp;
            mat64_mul(cblocks[bk].full_mat, M_cyc, &tmp);
            *M_cyc = tmp;
        }
        if (!M_cyc) continue;

        cblocks[k0].is_cycle_entry = 1u;
        cblocks[k0].cycle_len = (uint8_t)len;
        for (uint32_t idx = 0u; idx < len; idx++) cblocks[k0].cycle_blocks[idx] = chain[idx];
        cblocks[k0].cycle_exit_pc = blocks[tail_blk].target_false;
        cblocks[k0].cycle_cond_reg = creg;
        cblocks[k0].cycle_instr_sum = instr_sum;
        cblocks[k0].M_cycle = M_cyc;
    }
}

static void ensure_cycle_powers(CompiledBlock *cb, uint32_t max_bits) {
    if (cb->powers_ready || !cb->M_cycle) return;
    if (max_bits > GNO_V86_MAX_POWERS) max_bits = GNO_V86_MAX_POWERS;
    cb->P_dense = (Mat64 *)malloc(sizeof(Mat64) * GNO_V86_MAX_POWERS);
    cb->P_csr   = (Csr64 *)malloc(sizeof(Csr64) * GNO_V86_MAX_POWERS);
    if (!cb->P_dense || !cb->P_csr) {
        free(cb->P_dense); free(cb->P_csr);
        cb->P_dense = NULL; cb->P_csr = NULL;
        return;
    }
    cb->P_dense[0] = *cb->M_cycle;
    mat64_to_csr(&cb->P_dense[0], &cb->P_csr[0]);
    for (uint32_t p = 1u; p < max_bits; p++) {
        mat64_mul(&cb->P_dense[p - 1u], &cb->P_dense[p - 1u], &cb->P_dense[p]);
        mat64_to_csr(&cb->P_dense[p], &cb->P_csr[p]);
    }
    cb->powers_ready = 1u;
}

/* =========================================================================
 * Scalar Single-Context Direct Execution
 * ========================================================================= */
static inline void exec_instr_reg_direct(
    const GnoV86Instr *ins,
    uint64_t *reg,
    uint64_t *mem,
    uint32_t mem_mask,
    uint64_t *mem_ops
) {
    uint32_t dst = ins->dst;
    uint32_t src = ins->src;
    uint64_t imm = ins->imm;
    if (ins->op == GNO_V86_OP_LOAD_IND) {
        if (dst < GNO_V86_CONST_LANE && src < GNO_V86_DIM) {
            uint32_t addr = (uint32_t)((reg[src] + imm) & mem_mask);
            reg[dst] = mem[addr];
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V86_OP_STORE_IND) {
        if (dst < GNO_V86_DIM && src < GNO_V86_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + imm) & mem_mask);
            mem[addr] = reg[src];
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V86_OP_ATOMIC_ADD_IND) {
        if (dst < GNO_V86_DIM && src < GNO_V86_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + imm) & mem_mask);
            mem[addr] += reg[src];
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V86_OP_ATOMIC_XOR_IND) {
        if (dst < GNO_V86_DIM && src < GNO_V86_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + imm) & mem_mask);
            mem[addr] ^= reg[src];
            (*mem_ops)++;
        }
        return;
    }
    if (dst >= GNO_V86_CONST_LANE) return;
    switch (ins->op) {
        case GNO_V86_OP_MOV:     if (src < GNO_V86_DIM) reg[dst] = reg[src]; break;
        case GNO_V86_OP_ADD:     if (src < GNO_V86_DIM) reg[dst] += reg[src]; break;
        case GNO_V86_OP_SUB:     if (src < GNO_V86_DIM) reg[dst] -= reg[src]; break;
        case GNO_V86_OP_ADDI:    reg[dst] += imm; break;
        case GNO_V86_OP_MULI:    reg[dst] *= imm; break;
        case GNO_V86_OP_MAC:     if (src < GNO_V86_DIM) reg[dst] += imm * reg[src]; break;
        case GNO_V86_OP_SWAP:
            if (src < GNO_V86_CONST_LANE && src != dst) {
                uint64_t t = reg[dst]; reg[dst] = reg[src]; reg[src] = t;
            }
            break;
        case GNO_V86_OP_LOADI:   reg[dst] = imm; break;
        case GNO_V86_OP_XOR:     if (src < GNO_V86_DIM) reg[dst] ^= reg[src]; break;
        case GNO_V86_OP_XORI:    reg[dst] ^= imm; break;
        case GNO_V86_OP_AND:     if (src < GNO_V86_DIM) reg[dst] &= reg[src]; break;
        case GNO_V86_OP_ANDI:    reg[dst] &= imm; break;
        case GNO_V86_OP_OR:      if (src < GNO_V86_DIM) reg[dst] |= reg[src]; break;
        case GNO_V86_OP_SHLI:    reg[dst] <<= (imm & 63u); break;
        case GNO_V86_OP_SHRI:    reg[dst] >>= (imm & 63u); break;
        case GNO_V86_OP_CMOV_LT: if (src < GNO_V86_DIM && reg[dst] < imm) reg[dst] = reg[src]; break;
        default: break;
    }
}

static inline uint32_t eval_terminator_reg(const GnoV86BlockDesc *blk, uint64_t *reg) {
    uint32_t cr = blk->cond_reg < GNO_V86_DIM ? blk->cond_reg : 0u;
    switch (blk->term_kind) {
        case GNO_V86_TERM_HALT:       return GNO_V86_HALT_PC;
        case GNO_V86_TERM_JUMP:       return blk->target_true;
        case GNO_V86_TERM_BRANCH_BIT:
            return ((reg[cr] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false;
        case GNO_V86_TERM_BRANCH_LT:
            return (reg[cr] < blk->cond_imm) ? blk->target_true : blk->target_false;
        case GNO_V86_TERM_LOOP_DEC:
            if (reg[cr] > 1ULL) { reg[cr] -= 1ULL; return blk->target_true; }
            else                { reg[cr] = 0ULL;  return blk->target_false; }
        default: return GNO_V86_HALT_PC;
    }
}

static void exec_single_context_direct(
    const GnoV86Instr *instrs,
    const GnoV86BlockDesc *blocks,
    uint32_t n_blocks,
    uint64_t *S,
    uint32_t *pc,
    uint32_t b,
    uint32_t B,
    uint64_t *mem,
    uint32_t mem_mask,
    uint32_t start_step,
    uint32_t max_steps,
    uint64_t *instr_execs,
    uint64_t *mem_ops
) {
    uint32_t cur_pc = pc[b];
    if (cur_pc >= n_blocks || start_step >= max_steps) return;
    uint64_t reg[GNO_V86_DIM];
    for (uint32_t r = 0u; r < GNO_V86_DIM; r++) reg[r] = S[(size_t)r * B + b];
    uint32_t step = start_step;
    while (cur_pc < n_blocks && step < max_steps) {
        const GnoV86BlockDesc *blk = &blocks[cur_pc];
        uint32_t off = blk->instr_offset;
        for (uint32_t i = 0u; i < blk->n_instr; i++) {
            exec_instr_reg_direct(&instrs[off + i], reg, mem, mem_mask, mem_ops);
        }
        *instr_execs += blk->n_instr;
        cur_pc = eval_terminator_reg(blk, reg);
        step++;
    }
    pc[b] = cur_pc;
    for (uint32_t r = 0u; r < GNO_V86_CONST_LANE; r++) S[(size_t)r * B + b] = reg[r];
}

/* =========================================================================
 * Vectorized Block Execution on Compact SoA Batch [64][W]
 * ========================================================================= */
static void exec_unfused_segment_soa(
    const GnoV86Instr *instrs,
    uint32_t start,
    uint32_t count,
    uint64_t *S,
    uint32_t W,
    const uint64_t *mem,
    uint32_t mem_mask,
    TxLog *tx_logs,
    const uint32_t *idx_map,
    uint64_t *mem_ops
) {
    for (uint32_t i = 0u; i < count; i++) {
        const GnoV86Instr *ins = &instrs[start + i];
        uint32_t dst = ins->dst;
        uint32_t src = ins->src;
        uint64_t imm = ins->imm;

        if (ins->op == GNO_V86_OP_LOAD_IND) {
            if (dst < GNO_V86_CONST_LANE && src < GNO_V86_DIM) {
                uint64_t *d = S + (size_t)dst * W;
                const uint64_t *s = S + (size_t)src * W;
                for (uint32_t b = 0u; b < W; b++) {
                    uint32_t orig = idx_map ? idx_map[b] : b;
                    uint32_t addr = (uint32_t)((s[b] + imm) & mem_mask);
                    d[b] = tx_read_word(&tx_logs[orig], mem, addr);
                }
                *mem_ops += W;
            }
            continue;
        }
        if (ins->op == GNO_V86_OP_STORE_IND ||
            ins->op == GNO_V86_OP_ATOMIC_ADD_IND ||
            ins->op == GNO_V86_OP_ATOMIC_XOR_IND) {
            if (dst < GNO_V86_DIM && src < GNO_V86_DIM) {
                uint8_t kind = (ins->op == GNO_V86_OP_STORE_IND) ? TX_OP_STORE :
                               (ins->op == GNO_V86_OP_ATOMIC_ADD_IND ? TX_OP_ATOMIC_ADD : TX_OP_ATOMIC_XOR);
                const uint64_t *pa = S + (size_t)dst * W;
                const uint64_t *sv = S + (size_t)src * W;
                for (uint32_t b = 0u; b < W; b++) {
                    uint32_t orig = idx_map ? idx_map[b] : b;
                    uint32_t addr = (uint32_t)((pa[b] + imm) & mem_mask);
                    tx_append_op(&tx_logs[orig], kind, addr, sv[b]);
                }
                *mem_ops += W;
            }
            continue;
        }

        if (dst >= GNO_V86_CONST_LANE) continue;
        uint64_t *d = S + (size_t)dst * W;
        uint64_t *s = (src < GNO_V86_DIM) ? (S + (size_t)src * W) : NULL;
        switch (ins->op) {
            case GNO_V86_OP_MOV:  if (s) memcpy(d, s, (size_t)W * sizeof(uint64_t)); break;
            case GNO_V86_OP_ADD:  if (s) for (uint32_t b = 0u; b < W; b++) d[b] += s[b]; break;
            case GNO_V86_OP_SUB:  if (s) for (uint32_t b = 0u; b < W; b++) d[b] -= s[b]; break;
            case GNO_V86_OP_ADDI: for (uint32_t b = 0u; b < W; b++) d[b] += imm; break;
            case GNO_V86_OP_MULI: for (uint32_t b = 0u; b < W; b++) d[b] *= imm; break;
            case GNO_V86_OP_MAC:  if (s) vec_fmadd_u64(d, s, imm, W); break;
            case GNO_V86_OP_SWAP:
                if (s && src < GNO_V86_CONST_LANE && src != dst) {
                    for (uint32_t b = 0u; b < W; b++) { uint64_t t = d[b]; d[b] = s[b]; s[b] = t; }
                }
                break;
            case GNO_V86_OP_LOADI:   for (uint32_t b = 0u; b < W; b++) d[b] = imm; break;
            case GNO_V86_OP_XOR:     if (s) for (uint32_t b = 0u; b < W; b++) d[b] ^= s[b]; break;
            case GNO_V86_OP_XORI:    for (uint32_t b = 0u; b < W; b++) d[b] ^= imm; break;
            case GNO_V86_OP_AND:     if (s) for (uint32_t b = 0u; b < W; b++) d[b] &= s[b]; break;
            case GNO_V86_OP_ANDI:    for (uint32_t b = 0u; b < W; b++) d[b] &= imm; break;
            case GNO_V86_OP_OR:      if (s) for (uint32_t b = 0u; b < W; b++) d[b] |= s[b]; break;
            case GNO_V86_OP_SHLI:    for (uint32_t b = 0u; b < W; b++) d[b] <<= (imm & 63u); break;
            case GNO_V86_OP_SHRI:    for (uint32_t b = 0u; b < W; b++) d[b] >>= (imm & 63u); break;
            case GNO_V86_OP_CMOV_LT: if (s) for (uint32_t b = 0u; b < W; b++) if (d[b] < imm) d[b] = s[b]; break;
            default: break;
        }
    }
}

static void exec_compiled_block_on_subbatch(
    const GnoV86Instr *instrs,
    const CompiledBlock *cb,
    uint64_t *sub_S,
    uint64_t *sub_tmp,
    uint32_t sub_W,
    const uint64_t *mem,
    uint32_t mem_mask,
    TxLog *tx_logs,
    const uint32_t *idx_map,
    uint64_t *mem_ops
) {
    for (uint32_t s = 0u; s < cb->n_segs; s++) {
        const CompiledSeg *seg = &cb->segs[s];
        if (seg->is_fused) {
            if (seg->use_dense) apply_dense_batch(seg->mat, sub_S, sub_tmp, sub_W);
            else                apply_csr_batch(seg->csr, sub_S, sub_tmp, sub_W);
        } else {
            exec_unfused_segment_soa(instrs, seg->start, seg->count, sub_S, sub_W, mem, mem_mask, tx_logs, idx_map, mem_ops);
        }
    }
}

/* =========================================================================
 * Pre-allocated Wave Workspace
 * ========================================================================= */
typedef struct {
    uint64_t *Sw;
    uint64_t *Sw_tmp;
    uint64_t *sub_S;
    uint64_t *sub_tmp;
    uint32_t *pc_w;
    uint32_t *steps_w;
    uint32_t *steps_ckpt;
    uint32_t *sorted_idx;
    uint32_t *act_idx;
    uint32_t *trip_w;
    uint32_t *active_ids;
    uint8_t  *comm_flags;
    TxLog    *tx_w;
    uint32_t *comm_wr_gen;
    uint32_t *abort_rd_gen;
    uint32_t *abort_wr_gen;
    uint8_t  *abort_wr_kind;
    uint32_t  cap_W;
} WaveWorkspace;

static int alloc_wave_workspace(WaveWorkspace *ws, uint32_t cap_W, uint32_t mem_words) {
    memset(ws, 0, sizeof(*ws));
    ws->cap_W         = cap_W;
    ws->Sw            = (uint64_t *)malloc((size_t)GNO_V86_DIM * cap_W * sizeof(uint64_t));
    ws->Sw_tmp        = (uint64_t *)malloc((size_t)GNO_V86_DIM * cap_W * sizeof(uint64_t));
    ws->sub_S         = (uint64_t *)malloc((size_t)GNO_V86_DIM * cap_W * sizeof(uint64_t));
    ws->sub_tmp       = (uint64_t *)malloc((size_t)GNO_V86_DIM * cap_W * sizeof(uint64_t));
    ws->pc_w          = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->steps_w       = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->steps_ckpt    = (uint32_t *)calloc((size_t)cap_W, sizeof(uint32_t));
    ws->sorted_idx    = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->act_idx       = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->trip_w        = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->active_ids    = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->comm_flags    = (uint8_t *)malloc((size_t)cap_W * sizeof(uint8_t));
    ws->tx_w          = (TxLog *)malloc((size_t)cap_W * sizeof(TxLog));
    ws->comm_wr_gen   = (uint32_t *)calloc((size_t)mem_words, sizeof(uint32_t));
    ws->abort_rd_gen  = (uint32_t *)calloc((size_t)mem_words, sizeof(uint32_t));
    ws->abort_wr_gen  = (uint32_t *)calloc((size_t)mem_words, sizeof(uint32_t));
    ws->abort_wr_kind = (uint8_t *)calloc((size_t)mem_words, sizeof(uint8_t));
    if (!ws->Sw || !ws->Sw_tmp || !ws->sub_S || !ws->sub_tmp || !ws->pc_w || !ws->steps_w ||
        !ws->steps_ckpt || !ws->sorted_idx || !ws->act_idx || !ws->trip_w || !ws->active_ids ||
        !ws->comm_flags || !ws->tx_w || !ws->comm_wr_gen || !ws->abort_rd_gen ||
        !ws->abort_wr_gen || !ws->abort_wr_kind) {
        return -1;
    }
    return 0;
}

static void free_wave_workspace(WaveWorkspace *ws) {
    free(ws->Sw);
    free(ws->Sw_tmp);
    free(ws->sub_S);
    free(ws->sub_tmp);
    free(ws->pc_w);
    free(ws->steps_w);
    free(ws->steps_ckpt);
    free(ws->sorted_idx);
    free(ws->act_idx);
    free(ws->trip_w);
    free(ws->active_ids);
    free(ws->comm_flags);
    free(ws->tx_w);
    free(ws->comm_wr_gen);
    free(ws->abort_rd_gen);
    free(ws->abort_wr_gen);
    free(ws->abort_wr_kind);
}

/* =========================================================================
 * Execute CFG on Compact Batch [64][W]
 * ========================================================================= */
static void run_cfg_on_wave_tensor(
    const GnoV86Instr *instrs,
    const GnoV86BlockDesc *blocks,
    uint32_t n_blocks,
    CompiledBlock *cblocks,
    uint64_t *Sw,
    uint64_t *Sw_tmp,
    uint32_t *pc_w,
    uint32_t *steps_w,
    TxLog *tx_w,
    uint32_t W,
    const uint64_t *mem,
    uint32_t mem_mask,
    uint32_t max_steps,
    const GnoV86Policy *pol,
    int stop_at_mem_block,
    WaveWorkspace *ws,
    uint32_t *out_supersteps,
    uint32_t *out_cycle_collapses,
    uint32_t *out_max_cycle_len,
    uint64_t *out_instr_execs,
    uint64_t *out_mem_ops
) {
    uint32_t *sorted_idx = ws->sorted_idx;
    uint32_t *act_idx    = ws->act_idx;
    uint32_t *trip_w     = ws->trip_w;
    uint64_t *sub_S      = ws->sub_S;
    uint64_t *sub_tmp    = ws->sub_tmp;

    for (uint32_t i = 0u; i < W; i++) Sw[(size_t)GNO_V86_CONST_LANE * W + i] = 1ULL;

    for (;;) {
        uint32_t counts[GNO_V86_MAX_BLOCKS];
        uint32_t offsets[GNO_V86_MAX_BLOCKS];
        memset(counts, 0, sizeof(uint32_t) * n_blocks);
        uint32_t active_total = 0u;
        for (uint32_t i = 0u; i < W; i++) {
            uint32_t p = pc_w[i];
            if (p < n_blocks && steps_w[i] < max_steps) {
                if (stop_at_mem_block && cblocks[p].has_mem_op) continue;
                counts[p]++;
                active_total++;
            }
        }
        if (active_total == 0u) break;
        (*out_supersteps)++;

        uint32_t pos = 0u;
        for (uint32_t k = 0u; k < n_blocks; k++) { offsets[k] = pos; pos += counts[k]; }
        uint32_t cur_pos[GNO_V86_MAX_BLOCKS];
        memcpy(cur_pos, offsets, sizeof(uint32_t) * n_blocks);
        for (uint32_t i = 0u; i < W; i++) {
            uint32_t p = pc_w[i];
            if (p < n_blocks && steps_w[i] < max_steps) {
                if (stop_at_mem_block && cblocks[p].has_mem_op) continue;
                sorted_idx[cur_pos[p]++] = i;
            }
        }

        for (uint32_t k = 0u; k < n_blocks; k++) {
            uint32_t sub_W = counts[k];
            if (sub_W == 0u) continue;
            const uint32_t *bidx = sorted_idx + offsets[k];
            const GnoV86BlockDesc *blk = &blocks[k];
            CompiledBlock *cb = &cblocks[k];

            if (cb->is_cycle_entry && cb->M_cycle) {
                uint32_t m = cb->cycle_len;
                uint32_t creg = cb->cycle_cond_reg;
                uint32_t max_t = 0u;
                for (uint32_t i = 0u; i < sub_W; i++) {
                    uint32_t b = bidx[i];
                    uint32_t rem = max_steps - steps_w[b];
                    uint32_t max_full = rem / m;
                    uint64_t cval = Sw[(size_t)creg * W + b];
                    uint64_t want = (cval <= 1ULL) ? 1ULL : cval;
                    uint32_t t = (want > (uint64_t)max_full) ? max_full : (uint32_t)want;
                    if (t > 65535u) t = 65535u;
                    trip_w[i] = t;
                    if (t > max_t) max_t = t;
                }

                if (max_t >= pol->min_t_for_dyadic) {
                    uint32_t bits = 0u;
                    while ((1u << bits) <= max_t && bits < GNO_V86_MAX_POWERS) bits++;
                    ensure_cycle_powers(cb, bits);
                    if (cb->powers_ready) {
                        (*out_cycle_collapses)++;
                        if (m > *out_max_cycle_len) *out_max_cycle_len = m;

                        uint64_t cyc_live = 0ULL;
                        for (uint32_t ci = 0u; ci < m; ci++) {
                            uint32_t bk = cb->cycle_blocks[ci];
                            cyc_live |= cblocks[bk].read_mask | cblocks[bk].dirty_mask;
                        }
                        cyc_live &= ~(1ULL << GNO_V86_CONST_LANE);

                        for (uint32_t bit = 0u; bit < bits; bit++) {
                            uint32_t mask = 1u << bit;
                            uint32_t act_W = 0u;
                            for (uint32_t i = 0u; i < sub_W; i++) {
                                if (trip_w[i] & mask) act_idx[act_W++] = bidx[i];
                            }
                            if (act_W == 0u) continue;
                            const Csr64 *p_csr = &cb->P_csr[bit];
                            const Mat64 *p_mat = &cb->P_dense[bit];
                            uint32_t dens = (p_csr->nnz_non_id * 1000u) / (GNO_V86_CONST_LANE * GNO_V86_DIM);

                            if (act_W == W) {
                                if (dens >= pol->density_thresh_permille) apply_dense_batch(p_mat, Sw, Sw_tmp, W);
                                else                                      apply_csr_batch(p_csr, Sw, Sw_tmp, W);
                            } else {
                                uint64_t lm = cyc_live;
                                while (lm) {
                                    uint32_t r = (uint32_t)__builtin_ctzll(lm);
                                    lm &= lm - 1ULL;
                                    const uint64_t *src_r = Sw + (size_t)r * W;
                                    uint64_t *dst_r = sub_S + (size_t)r * act_W;
                                    for (uint32_t i = 0u; i < act_W; i++) dst_r[i] = src_r[act_idx[i]];
                                }
                                uint64_t *cl = sub_S + (size_t)GNO_V86_CONST_LANE * act_W;
                                for (uint32_t i = 0u; i < act_W; i++) cl[i] = 1ULL;

                                if (dens >= pol->density_thresh_permille) apply_dense_batch(p_mat, sub_S, sub_tmp, act_W);
                                else                                      apply_csr_batch(p_csr, sub_S, sub_tmp, act_W);

                                lm = cyc_live;
                                while (lm) {
                                    uint32_t r = (uint32_t)__builtin_ctzll(lm);
                                    lm &= lm - 1ULL;
                                    uint64_t *dst_r = Sw + (size_t)r * W;
                                    const uint64_t *src_r = sub_S + (size_t)r * act_W;
                                    for (uint32_t i = 0u; i < act_W; i++) dst_r[act_idx[i]] = src_r[i];
                                }
                            }
                        }

                        uint32_t partial_W = 0u;
                        for (uint32_t i = 0u; i < sub_W; i++) {
                            uint32_t b = bidx[i];
                            uint32_t t = trip_w[i];
                            if (t == 0u) {
                                act_idx[partial_W++] = b;
                                continue;
                            }
                            *out_instr_execs += (uint64_t)t * cb->cycle_instr_sum;
                            steps_w[b] += t * m;
                            uint64_t cval = Sw[(size_t)creg * W + b];
                            if (cval <= (uint64_t)t) {
                                Sw[(size_t)creg * W + b] = 0ULL;
                                pc_w[b] = cb->cycle_exit_pc;
                            } else {
                                Sw[(size_t)creg * W + b] = cval - (uint64_t)t;
                                pc_w[b] = k;
                            }
                        }
                        if (partial_W == 0u) continue;
                        sub_W = partial_W;
                        bidx = act_idx;
                    }
                }
            }

            if (sub_W == W) {
                exec_compiled_block_on_subbatch(instrs, cb, Sw, Sw_tmp, W, mem, mem_mask, tx_w, NULL, out_mem_ops);
            } else {
                uint64_t live = (cb->read_mask | cb->dirty_mask) & ~(1ULL << GNO_V86_CONST_LANE);
                uint64_t lm = live;
                while (lm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(lm);
                    lm &= lm - 1ULL;
                    const uint64_t *src_r = Sw + (size_t)r * W;
                    uint64_t *dst_r = sub_S + (size_t)r * sub_W;
                    for (uint32_t i = 0u; i < sub_W; i++) dst_r[i] = src_r[bidx[i]];
                }
                uint64_t *cl = sub_S + (size_t)GNO_V86_CONST_LANE * sub_W;
                for (uint32_t i = 0u; i < sub_W; i++) cl[i] = 1ULL;

                exec_compiled_block_on_subbatch(instrs, cb, sub_S, sub_tmp, sub_W, mem, mem_mask, tx_w, bidx, out_mem_ops);

                uint64_t dm = cb->dirty_mask & ~(1ULL << GNO_V86_CONST_LANE);
                while (dm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(dm);
                    dm &= dm - 1ULL;
                    uint64_t *dst_r = Sw + (size_t)r * W;
                    const uint64_t *src_r = sub_S + (size_t)r * sub_W;
                    for (uint32_t i = 0u; i < sub_W; i++) dst_r[bidx[i]] = src_r[i];
                }
            }

            *out_instr_execs += (uint64_t)sub_W * blk->n_instr;

            uint32_t cr = blk->cond_reg < GNO_V86_DIM ? blk->cond_reg : 0u;
            uint64_t *cr_row = Sw + (size_t)cr * W;
            for (uint32_t i = 0u; i < sub_W; i++) {
                uint32_t b = bidx[i];
                steps_w[b]++;
                switch (blk->term_kind) {
                    case GNO_V86_TERM_HALT:       pc_w[b] = GNO_V86_HALT_PC; break;
                    case GNO_V86_TERM_JUMP:       pc_w[b] = blk->target_true; break;
                    case GNO_V86_TERM_BRANCH_BIT:
                        pc_w[b] = ((cr_row[b] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false;
                        break;
                    case GNO_V86_TERM_BRANCH_LT:
                        pc_w[b] = (cr_row[b] < blk->cond_imm) ? blk->target_true : blk->target_false;
                        break;
                    case GNO_V86_TERM_LOOP_DEC:
                        if (cr_row[b] > 1ULL) { cr_row[b] -= 1ULL; pc_w[b] = blk->target_true; }
                        else                  { cr_row[b] = 0ULL;  pc_w[b] = blk->target_false; }
                        break;
                    default: pc_w[b] = GNO_V86_HALT_PC; break;
                }
            }
        }
    }
}

/* =========================================================================
 * Apply Ordered TxLog Memory Ops (STORE / ATOMIC_ADD / ATOMIC_XOR)
 * ========================================================================= */
static inline void apply_tx_ops(const TxLog *lg, uint64_t *mem, uint32_t *comm_wr_gen, uint32_t gen, uint32_t *any_write) {
    for (uint32_t o = 0u; o < lg->n_ops; o++) {
        uint32_t a = lg->op_addr[o];
        uint8_t  k = lg->op_kind[o];
        if (k == TX_OP_STORE)           mem[a]  = lg->op_val[o];
        else if (k == TX_OP_ATOMIC_ADD) mem[a] += lg->op_val[o];
        else if (k == TX_OP_ATOMIC_XOR) mem[a] ^= lg->op_val[o];
        if (comm_wr_gen) comm_wr_gen[a] = gen;
        if (any_write) *any_write = 1u;
    }
}

/* =========================================================================
 * Strict-Order Prefix-Commit Validation (v8.5 Baseline / Tainted Fallback)
 * ========================================================================= */
static uint32_t validate_and_commit_prefix(
    const TxLog *tx_w,
    uint32_t W,
    uint64_t *mem,
    uint32_t *comm_wr_gen,
    uint32_t mem_words,
    uint32_t *cur_gen_io,
    int *first_overflow_out
) {
    *first_overflow_out = 0;
    (*cur_gen_io)++;
    if (*cur_gen_io == 0u) {
        memset(comm_wr_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        *cur_gen_io = 1u;
    }
    uint32_t gen = *cur_gen_io;
    uint32_t any_write = 0u;
    uint32_t commit_count = 0u;

    for (uint32_t i = 0u; i < W; i++) {
        const TxLog *lg = &tx_w[i];
        if (lg->op_overflow) {
            if (i == 0u) *first_overflow_out = 1;
            break;
        }
        int raw_conflict = 0;
        if (lg->read_overflow && any_write) {
            raw_conflict = 1;
        } else {
            for (uint32_t r = 0u; r < lg->n_reads; r++) {
                if (comm_wr_gen[lg->r_addr[r]] == gen) { raw_conflict = 1; break; }
            }
        }
        if (raw_conflict) break;
        apply_tx_ops(lg, mem, comm_wr_gen, gen, &any_write);
        commit_count = i + 1u;
    }
    return commit_count;
}

/* =========================================================================
 * v8.6 Exact OOO Conflict-Graph Independent-Set + Commutative-Atomic Commit
 * Precondition: compile-time taint analysis proved addr_load_tainted == 0.
 * ========================================================================= */
static uint32_t validate_and_commit_indep_set(
    const TxLog *tx_w,
    uint32_t W,
    uint64_t *mem,
    WaveWorkspace *ws,
    uint32_t mem_words,
    uint32_t *cur_gen_io,
    int *first_overflow_out,
    uint32_t *out_ooo_commits
) {
    *first_overflow_out = 0;
    (*cur_gen_io)++;
    if (*cur_gen_io == 0u) {
        memset(ws->comm_wr_gen,  0, (size_t)mem_words * sizeof(uint32_t));
        memset(ws->abort_rd_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        memset(ws->abort_wr_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        *cur_gen_io = 1u;
    }
    uint32_t gen = *cur_gen_io;
    uint32_t *comm_wr_gen   = ws->comm_wr_gen;
    uint32_t *abort_rd_gen  = ws->abort_rd_gen;
    uint32_t *abort_wr_gen  = ws->abort_wr_gen;
    uint8_t  *abort_wr_kind = ws->abort_wr_kind;
    uint8_t  *comm_flags    = ws->comm_flags;

    uint32_t any_comm_write = 0u;
    uint32_t any_abort_write = 0u;
    uint32_t any_abort_rd_ovf = 0u;
    uint32_t any_abort_op_ovf = 0u;
    uint32_t seen_abort = 0u;
    uint32_t commit_cnt = 0u;

    for (uint32_t i = 0u; i < W; i++) {
        const TxLog *lg = &tx_w[i];
        int conflict = 0;

        if (lg->op_overflow) {
            if (i == 0u) { *first_overflow_out = 1; comm_flags[0] = 0u; return 0u; }
            conflict = 1;
        }
        if (!conflict && lg->read_overflow && (any_comm_write || any_abort_write)) conflict = 1;
        if (!conflict && any_abort_op_ovf && (lg->n_reads > 0u || lg->n_ops > 0u)) conflict = 1;
        if (!conflict && any_abort_rd_ovf && lg->n_ops > 0u) conflict = 1;

        /* Check RAW against both earlier committed AND earlier aborted contexts */
        for (uint32_t r = 0u; !conflict && r < lg->n_reads; r++) {
            uint32_t a = lg->r_addr[r];
            if (comm_wr_gen[a] == gen || abort_wr_gen[a] == gen) {
                conflict = 1;
            }
        }

        /* Check WAR & WAW against earlier aborted contexts (with commutative atomic bypass!) */
        for (uint32_t o = 0u; !conflict && o < lg->n_ops; o++) {
            uint32_t a = lg->op_addr[o];
            uint8_t  k = lg->op_kind[o];
            if (abort_rd_gen[a] == gen) {
                conflict = 1;
                break;
            }
            if (abort_wr_gen[a] == gen) {
                uint8_t ak = abort_wr_kind[a];
                if (k == TX_OP_STORE) {
                    conflict = 1;
                } else if (k == TX_OP_ATOMIC_ADD && ak != ABORT_KIND_ADD_ONLY) {
                    conflict = 1;
                } else if (k == TX_OP_ATOMIC_XOR && ak != ABORT_KIND_XOR_ONLY) {
                    conflict = 1;
                }
            }
        }

        if (!conflict) {
            apply_tx_ops(lg, mem, comm_wr_gen, gen, &any_comm_write);
            comm_flags[i] = 1u;
            commit_cnt++;
            if (seen_abort) (*out_ooo_commits)++;
        } else {
            comm_flags[i] = 0u;
            seen_abort = 1u;
            if (lg->read_overflow) any_abort_rd_ovf = 1u;
            if (lg->op_overflow)   any_abort_op_ovf = 1u;
            for (uint32_t r = 0u; r < lg->n_reads; r++) {
                abort_rd_gen[lg->r_addr[r]] = gen;
            }
            for (uint32_t o = 0u; o < lg->n_ops; o++) {
                uint32_t a = lg->op_addr[o];
                uint8_t  k = lg->op_kind[o];
                uint8_t want = (k == TX_OP_ATOMIC_ADD) ? ABORT_KIND_ADD_ONLY :
                               (k == TX_OP_ATOMIC_XOR ? ABORT_KIND_XOR_ONLY : ABORT_KIND_NON_COMM);
                if (abort_wr_gen[a] != gen) {
                    abort_wr_gen[a]  = gen;
                    abort_wr_kind[a] = want;
                } else if (abort_wr_kind[a] != want) {
                    abort_wr_kind[a] = ABORT_KIND_NON_COMM;
                }
                any_abort_write = 1u;
            }
        }
    }
    return commit_cnt;
}

static uint64_t hash_state_mem(const uint64_t *S, const uint32_t *pc, const uint64_t *mem, uint32_t B, uint32_t mem_words) {
    uint64_t x = 0ULL;
    for (uint32_t r = 0u; r < GNO_V86_DIM; r++) {
        const uint64_t *row = S + (size_t)r * B;
        for (uint32_t b = 0u; b < B; b++) {
            x ^= row[b] + 0x9E3779B97F4A7C15ULL + (x << 6) + (x >> 2);
        }
    }
    for (uint32_t b = 0u; b < B; b++) {
        x ^= (uint64_t)pc[b] + 0x9E3779B97F4A7C15ULL + (x << 6) + (x >> 2);
    }
    for (uint32_t w = 0u; w < mem_words; w++) {
        x ^= mem[w] + 0x9E3779B97F4A7C15ULL + (x << 6) + (x >> 2);
    }
    return x;
}

/* =========================================================================
 * Public Entrypoint
 * ========================================================================= */
int gno_v86_run_conflict_graph(
    const GnoV86Instr *instrs,
    uint32_t n_instrs,
    const GnoV86BlockDesc *blocks,
    uint32_t n_blocks,
    const uint32_t *init_pc,
    const uint32_t *init_loop_cnt,
    uint32_t batch_size,
    uint32_t mem_words,
    uint32_t max_steps,
    uint32_t mode,
    const GnoV86Policy *policy,
    uint32_t seed,
    GnoV86BenchResult *out
) {
    if (!instrs || !blocks || !init_pc || !out || n_blocks == 0u || n_blocks > GNO_V86_MAX_BLOCKS ||
        batch_size == 0u || mem_words == 0u || (mem_words & (mem_words - 1u)) != 0u) {
        return -1;
    }
    (void)n_instrs;

    GnoV86Policy pol;
    if (policy) {
        pol = *policy;
    } else {
        pol.density_thresh_permille = 350u;
        pol.min_blk_instr_for_fuse  = 8u;
        pol.min_t_for_dyadic        = 2u;
        pol.init_window             = 128u;
        pol.min_window              = 16u;
        pol.headroom_permille       = 1500u;
        pol.grow_permille           = 2000u;
        pol.serial_fallback_thresh  = 12u;
        pol.enable_prefix_hoist     = 1u;
        pol.indep_init_window       = 512u;
        pol.indep_shrink_permille   = 400u;
        pol.enable_blind_fastpath   = 1u;
    }
    if (pol.min_window == 0u) pol.min_window = 1u;
    if (pol.init_window == 0u) pol.init_window = 1u;
    if (pol.indep_init_window == 0u) pol.indep_init_window = 1u;
    if (pol.headroom_permille < 1000u) pol.headroom_permille = 1000u;
    if (pol.grow_permille < 1100u) pol.grow_permille = 1100u;

    uint32_t B = batch_size;
    uint32_t mem_mask = mem_words - 1u;

    uint64_t *S   = (uint64_t *)malloc((size_t)GNO_V86_DIM * B * sizeof(uint64_t));
    uint64_t *mem = (uint64_t *)malloc((size_t)mem_words * sizeof(uint64_t));
    uint32_t *pc  = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    if (!S || !mem || !pc) {
        free(S); free(mem); free(pc);
        return -2;
    }

    uint64_t rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) + 1ULL;
    for (uint32_t r = 0u; r < GNO_V86_CONST_LANE; r++) {
        uint64_t *row = S + (size_t)r * B;
        for (uint32_t b = 0u; b < B; b++) row[b] = splitmix64_next(&rng);
    }
    for (uint32_t b = 0u; b < B; b++) S[(size_t)GNO_V86_CONST_LANE * B + b] = 1ULL;
    if (init_loop_cnt) {
        for (uint32_t b = 0u; b < B; b++) S[b] = (uint64_t)init_loop_cnt[b];
    }
    for (uint32_t w = 0u; w < mem_words; w++) mem[w] = splitmix64_next(&rng);
    memcpy(pc, init_pc, (size_t)B * sizeof(uint32_t));

    memset(out, 0, sizeof(*out));
    out->mode_requested = mode;
    out->n_blocks       = n_blocks;
    out->batch_size     = B;
    out->mem_words      = mem_words;
    out->max_steps      = max_steps;
    out->avx512_active  = GNO_V86_HAS_AVX512;

    double t_start = now_us();

    CompiledBlock *cblocks = NULL;
    uint64_t global_live_mask = 0ULL;
    uint64_t global_dirty_mask = 0ULL;
    uint8_t  has_any_mem = 0u;
    uint8_t  has_any_load = 0u;
    uint8_t  has_any_store = 0u;
    uint8_t  has_pure_reg_block = 0u;
    uint32_t addr_load_tainted = 0u;

    if (mode != GNO_V86_MODE_SCALAR_SERIAL) {
        cblocks = (CompiledBlock *)calloc(n_blocks, sizeof(CompiledBlock));
        if (!cblocks) { free(S); free(mem); free(pc); return -3; }
        for (uint32_t k = 0u; k < n_blocks; k++) {
            compile_block(instrs, &blocks[k], &pol, &cblocks[k]);
            global_live_mask  |= cblocks[k].read_mask | cblocks[k].dirty_mask;
            global_dirty_mask |= cblocks[k].dirty_mask;
            if (cblocks[k].has_mem_op)   has_any_mem = 1u;
            if (cblocks[k].has_load_op)  has_any_load = 1u;
            if (cblocks[k].has_store_op) has_any_store = 1u;
            if (!cblocks[k].has_mem_op)  has_pure_reg_block = 1u;
        }
        detect_multiblock_affine_cycles(instrs, blocks, n_blocks, cblocks);
        addr_load_tainted = analyze_addr_load_taint(instrs, blocks, n_blocks, has_any_mem);
        global_live_mask  &= ~(1ULL << GNO_V86_CONST_LANE);
        global_dirty_mask &= ~(1ULL << GNO_V86_CONST_LANE);
    }

    uint32_t sel_mode = mode;
    if (mode == GNO_V86_MODE_AUTO) {
        if (!has_any_store) {
            sel_mode = GNO_V86_MODE_OCC_FIXED_FULL;
        } else if (!has_any_load && pol.enable_blind_fastpath) {
            sel_mode = GNO_V86_MODE_OCC_INDEP_SET;
        } else if (!addr_load_tainted) {
            sel_mode = GNO_V86_MODE_OCC_INDEP_SET;
        } else {
            sel_mode = GNO_V86_MODE_OCC_PREFIX_V85;
        }
    }
    out->mode_selected     = sel_mode;
    out->addr_load_tainted = addr_load_tainted;

    double t_after_compile = now_us();
    out->compile_us = t_after_compile - t_start;

    uint32_t waves = 0u;
    uint32_t supersteps = 0u;
    uint32_t cycle_collapses = 0u;
    uint32_t max_cycle_len = 0u;
    uint32_t ooo_commits = 0u;
    uint32_t serial_fallback_tx = 0u;
    uint64_t total_spec_execs = 0ULL;
    uint64_t total_aborts = 0ULL;
    uint64_t total_instr_execs = 0ULL;
    uint64_t total_mem_ops = 0ULL;
    double   phase0_us = 0.0;
    double   exec_us_acc = 0.0;
    double   commit_us_acc = 0.0;

    if (sel_mode == GNO_V86_MODE_SCALAR_SERIAL) {
        double te0 = now_us();
        for (uint32_t b = 0u; b < B; b++) {
            exec_single_context_direct(instrs, blocks, n_blocks, S, pc, b, B, mem, mem_mask, 0u, max_steps,
                                       &total_instr_execs, &total_mem_ops);
        }
        exec_us_acc = now_us() - te0;
        waves = B;
        total_spec_execs = B;
    } else if (!has_any_store) {
        /* Store-free single-wave zero-copy fast path */
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }
        double te0 = now_us();
        memset(ws.steps_w, 0, (size_t)B * sizeof(uint32_t));
        for (uint32_t i = 0u; i < B; i++) {
            ws.tx_w[i].n_reads = 0u; ws.tx_w[i].n_ops = 0u;
            ws.tx_w[i].read_overflow = 0u; ws.tx_w[i].op_overflow = 0u;
        }
        run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, S, ws.Sw_tmp, pc, ws.steps_w, ws.tx_w,
                               B, mem, mem_mask, max_steps, &pol, 0, &ws,
                               &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
        exec_us_acc = now_us() - te0;
        waves = 1u;
        total_spec_execs = B;
        free_wave_workspace(&ws);
    } else if (sel_mode == GNO_V86_MODE_OCC_INDEP_SET && !has_any_load && pol.enable_blind_fastpath) {
        /* Blind-Write / Commutative-Atomic Single-Wave Zero-Copy Fast Path (0 LOAD_IND -> 0 RAW!) */
        out->used_blind_fastpath = 1u;
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }
        /* L1-cache-friendly tiled single-pass blind-write/commutative-atomic execution (0 aborts) */
        const uint32_t tile_cap = (B <= 256u) ? B : 256u;
        for (uint32_t base = 0u; base < B; base += tile_cap) {
            uint32_t W = (base + tile_cap <= B) ? tile_cap : (B - base);
            double te0 = now_us();
            uint64_t lm = global_live_mask;
            while (lm) {
                uint32_t r = (uint32_t)__builtin_ctzll(lm);
                lm &= lm - 1ULL;
                memcpy(ws.Sw + (size_t)r * W, S + (size_t)r * B + base, (size_t)W * sizeof(uint64_t));
            }
            memcpy(ws.pc_w, pc + base, (size_t)W * sizeof(uint32_t));
            memset(ws.steps_w, 0, (size_t)W * sizeof(uint32_t));
            for (uint32_t i = 0u; i < W; i++) {
                ws.tx_w[i].n_reads = 0u; ws.tx_w[i].n_ops = 0u;
                ws.tx_w[i].read_overflow = 0u; ws.tx_w[i].op_overflow = 0u;
            }
            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, ws.Sw, ws.Sw_tmp, ws.pc_w, ws.steps_w, ws.tx_w,
                                   W, mem, mem_mask, max_steps, &pol, 0, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
            double te1 = now_us();
            exec_us_acc += (te1 - te0);
            for (uint32_t i = 0u; i < W; i++) {
                apply_tx_ops(&ws.tx_w[i], mem, NULL, 0u, NULL);
            }
            uint64_t dm = global_dirty_mask;
            while (dm) {
                uint32_t r = (uint32_t)__builtin_ctzll(dm);
                dm &= dm - 1ULL;
                memcpy(S + (size_t)r * B + base, ws.Sw + (size_t)r * W, (size_t)W * sizeof(uint64_t));
            }
            memcpy(pc + base, ws.pc_w, (size_t)W * sizeof(uint32_t));
            commit_us_acc += (now_us() - te1);
        }
        waves = 1u;
        total_spec_execs = B;
        free_wave_workspace(&ws);
    } else if (sel_mode == GNO_V86_MODE_OCC_INDEP_SET && !addr_load_tainted) {
        /* v8.6 Out-of-Order Conflict-Graph Independent-Set + Commutative-Atomic Wave Engine */
        out->used_indep_set = 1u;
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }

        if (pol.enable_prefix_hoist && has_pure_reg_block) {
            double tp0 = now_us();
            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, S, ws.Sw_tmp, pc, ws.steps_ckpt, ws.tx_w,
                                   B, mem, mem_mask, max_steps, &pol, 1, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
            phase0_us = now_us() - tp0;
        }

        uint32_t rem = B;
        for (uint32_t i = 0u; i < B; i++) ws.active_ids[i] = i;
        uint32_t mem_cap = (mem_words / 2u);
        if (mem_cap < pol.min_window) mem_cap = pol.min_window;
        uint32_t cur_W = pol.indep_init_window;
        if (cur_W > mem_cap) cur_W = mem_cap;
        if (cur_W > B) cur_W = B;
        uint32_t cur_gen = 0u;
        uint32_t low_commit_streak = 0u;

        while (rem > 0u) {
            if (pol.serial_fallback_thresh > 0u && low_commit_streak >= 2u) {
                double te0 = now_us();
                for (uint32_t i = 0u; i < rem; i++) {
                    uint32_t b = ws.active_ids[i];
                    exec_single_context_direct(instrs, blocks, n_blocks, S, pc, b, B, mem, mem_mask,
                                               ws.steps_ckpt[b], max_steps, &total_instr_execs, &total_mem_ops);
                }
                exec_us_acc += (now_us() - te0);
                serial_fallback_tx += rem;
                total_spec_execs += rem;
                waves += 1u;
                rem = 0u;
                break;
            }

            uint32_t W = (cur_W < rem) ? cur_W : rem;
            if (W == 0u) W = 1u;
            waves++;
            total_spec_execs += W;

            double te0 = now_us();
            uint64_t lm = global_live_mask;
            while (lm) {
                uint32_t r = (uint32_t)__builtin_ctzll(lm);
                lm &= lm - 1ULL;
                const uint64_t *src_r = S + (size_t)r * B;
                uint64_t *dst_r = ws.Sw + (size_t)r * W;
                for (uint32_t i = 0u; i < W; i++) dst_r[i] = src_r[ws.active_ids[i]];
            }
            for (uint32_t i = 0u; i < W; i++) {
                uint32_t b = ws.active_ids[i];
                ws.pc_w[i] = pc[b];
                ws.steps_w[i] = ws.steps_ckpt[b];
                ws.tx_w[i].n_reads = 0u;
                ws.tx_w[i].n_ops = 0u;
                ws.tx_w[i].read_overflow = 0u;
                ws.tx_w[i].op_overflow = 0u;
            }

            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, ws.Sw, ws.Sw_tmp, ws.pc_w, ws.steps_w, ws.tx_w,
                                   W, mem, mem_mask, max_steps, &pol, 0, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
            double te1 = now_us();
            exec_us_acc += (te1 - te0);

            int first_ovf = 0;
            uint32_t commit_cnt = validate_and_commit_indep_set(ws.tx_w, W, mem, &ws, mem_words, &cur_gen, &first_ovf, &ooo_commits);

            if (commit_cnt == 0u && first_ovf) {
                uint32_t b0 = ws.active_ids[0];
                exec_single_context_direct(instrs, blocks, n_blocks, S, pc, b0, B, mem, mem_mask,
                                           ws.steps_ckpt[b0], max_steps, &total_instr_execs, &total_mem_ops);
                ws.comm_flags[0] = 1u;
                commit_cnt = 1u;
            } else {
                /* Pre-compact committed (src, dst) pairs ONCE to eliminate inner-loop branch mispredictions */
                uint32_t *c_src = ws.sorted_idx;
                uint32_t *c_dst = ws.act_idx;
                uint32_t c_n = 0u;
                for (uint32_t i = 0u; i < W; i++) {
                    if (ws.comm_flags[i]) {
                        uint32_t dst_id = ws.active_ids[i];
                        c_src[c_n] = i;
                        c_dst[c_n] = dst_id;
                        pc[dst_id] = ws.pc_w[i];
                        c_n++;
                    }
                }
                if (c_n > 0u) {
                    uint64_t dm = global_dirty_mask;
                    while (dm) {
                        uint32_t r = (uint32_t)__builtin_ctzll(dm);
                        dm &= dm - 1ULL;
                        uint64_t *dst_r = S + (size_t)r * B;
                        const uint64_t *src_r = ws.Sw + (size_t)r * W;
                        for (uint32_t j = 0u; j < c_n; j++) {
                            dst_r[c_dst[j]] = src_r[c_src[j]];
                        }
                    }
                }
            }

            /* Compact aborted contexts from [0..W-1] + untouched [W..rem-1] in ascending order */
            uint32_t new_rem = 0u;
            for (uint32_t i = 0u; i < W; i++) {
                if (!ws.comm_flags[i]) ws.active_ids[new_rem++] = ws.active_ids[i];
            }
            if (W < rem) {
                memmove(ws.active_ids + new_rem, ws.active_ids + W, (size_t)(rem - W) * sizeof(uint32_t));
                new_rem += (rem - W);
            }
            rem = new_rem;

            double te2 = now_us();
            commit_us_acc += (te2 - te1);

            total_aborts += (uint64_t)(W - commit_cnt);

            if (commit_cnt < pol.serial_fallback_thresh && W > commit_cnt) {
                low_commit_streak++;
            } else {
                low_commit_streak = 0u;
            }
            if (commit_cnt * 1000u < W * pol.indep_shrink_permille) {
                uint64_t target = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                if (target < pol.min_window) target = pol.min_window;
                if (target >= 8ULL) target = (target + 7ULL) & ~7ULL;
                cur_W = (target > B) ? B : (uint32_t)target;
            } else if (commit_cnt == W) {
                uint64_t grown = ((uint64_t)W * pol.grow_permille) / 1000ULL;
                if (grown <= W) grown = (uint64_t)W + 8ULL;
                cur_W = (grown > B) ? B : (uint32_t)grown;
            }
        }
        free_wave_workspace(&ws);
    } else {
        /* Prefix-Commit Wave Engine (OCC_FIXED_FULL or v8.5 OCC_PREFIX_V85 / tainted fallback) */
        int is_adaptive = (sel_mode != GNO_V86_MODE_OCC_FIXED_FULL);
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }

        if (is_adaptive && pol.enable_prefix_hoist && has_pure_reg_block) {
            double tp0 = now_us();
            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, S, ws.Sw_tmp, pc, ws.steps_ckpt, ws.tx_w,
                                   B, mem, mem_mask, max_steps, &pol, 1, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
            phase0_us = now_us() - tp0;
        }

        uint32_t cursor = 0u;
        uint32_t cur_W = is_adaptive ? (pol.init_window < B ? pol.init_window : B) : B;
        uint32_t cur_gen = 0u;
        uint32_t low_commit_streak = 0u;

        while (cursor < B) {
            if (is_adaptive && pol.serial_fallback_thresh > 0u && low_commit_streak >= 2u) {
                double te0 = now_us();
                for (uint32_t b = cursor; b < B; b++) {
                    exec_single_context_direct(instrs, blocks, n_blocks, S, pc, b, B, mem, mem_mask,
                                               ws.steps_ckpt[b], max_steps, &total_instr_execs, &total_mem_ops);
                }
                exec_us_acc += (now_us() - te0);
                uint32_t rem = B - cursor;
                serial_fallback_tx += rem;
                total_spec_execs += rem;
                waves += 1u;
                cursor = B;
                break;
            }

            uint32_t rem = B - cursor;
            uint32_t W = is_adaptive ? (cur_W < rem ? cur_W : rem) : rem;
            if (W == 0u) W = 1u;
            waves++;
            total_spec_execs += W;

            double te0 = now_us();
            uint64_t lm = global_live_mask;
            while (lm) {
                uint32_t r = (uint32_t)__builtin_ctzll(lm);
                lm &= lm - 1ULL;
                memcpy(ws.Sw + (size_t)r * W, S + (size_t)r * B + cursor, (size_t)W * sizeof(uint64_t));
            }
            memcpy(ws.pc_w, pc + cursor, (size_t)W * sizeof(uint32_t));
            memcpy(ws.steps_w, ws.steps_ckpt + cursor, (size_t)W * sizeof(uint32_t));
            for (uint32_t i = 0u; i < W; i++) {
                ws.tx_w[i].n_reads = 0u;
                ws.tx_w[i].n_ops = 0u;
                ws.tx_w[i].read_overflow = 0u;
                ws.tx_w[i].op_overflow = 0u;
            }

            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, ws.Sw, ws.Sw_tmp, ws.pc_w, ws.steps_w, ws.tx_w,
                                   W, mem, mem_mask, max_steps, &pol, 0, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
            double te1 = now_us();
            exec_us_acc += (te1 - te0);

            int first_ovf = 0;
            uint32_t commit_cnt = validate_and_commit_prefix(ws.tx_w, W, mem, ws.comm_wr_gen, mem_words, &cur_gen, &first_ovf);

            if (commit_cnt == 0u && first_ovf) {
                exec_single_context_direct(instrs, blocks, n_blocks, S, pc, cursor, B, mem, mem_mask,
                                           ws.steps_ckpt[cursor], max_steps, &total_instr_execs, &total_mem_ops);
                commit_cnt = 1u;
            } else {
                uint64_t dm = global_dirty_mask;
                while (dm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(dm);
                    dm &= dm - 1ULL;
                    memcpy(S + (size_t)r * B + cursor, ws.Sw + (size_t)r * W, (size_t)commit_cnt * sizeof(uint64_t));
                }
                memcpy(pc + cursor, ws.pc_w, (size_t)commit_cnt * sizeof(uint32_t));
            }
            double te2 = now_us();
            commit_us_acc += (te2 - te1);

            total_aborts += (uint64_t)(W - commit_cnt);
            cursor += commit_cnt;

            if (is_adaptive) {
                if (commit_cnt < pol.serial_fallback_thresh && W > commit_cnt) low_commit_streak++;
                else low_commit_streak = 0u;

                if (commit_cnt == W) {
                    uint64_t grown = ((uint64_t)W * pol.grow_permille) / 1000ULL;
                    if (grown <= W) grown = (uint64_t)W + 8ULL;
                    cur_W = (grown > B) ? B : (uint32_t)grown;
                } else {
                    uint64_t target = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                    if (target < pol.min_window) target = pol.min_window;
                    if (target >= 8ULL) target = (target + 7ULL) & ~7ULL;
                    cur_W = (target > B) ? B : (uint32_t)target;
                }
            }
        }
        free_wave_workspace(&ws);
    }

    double t_end = now_us();
    out->waves                   = waves;
    out->supersteps              = supersteps;
    out->cycle_collapses         = cycle_collapses;
    out->max_cycle_len_collapsed = max_cycle_len;
    out->committed_tx            = B;
    out->ooo_commits             = ooo_commits;
    out->serial_fallback_tx      = serial_fallback_tx;
    out->total_spec_execs        = total_spec_execs;
    out->total_aborts            = total_aborts;
    out->total_instr_execs       = total_instr_execs;
    out->total_mem_ops           = total_mem_ops;
    out->recompute_ratio         = (double)(total_spec_execs - B) / (double)B;
    out->avg_window_size         = (waves > 0u) ? ((double)total_spec_execs / (double)waves) : (double)B;
    out->phase0_us               = phase0_us;
    out->exec_us                 = exec_us_acc;
    out->commit_us               = commit_us_acc;
    out->total_us                = t_end - t_start;
    out->m_committed_tx_per_sec  = (out->total_us > 0.0) ? ((double)B / out->total_us) : 0.0;
    out->g_eff_ops_per_sec       = (out->total_us > 0.0) ? ((double)total_instr_execs / (out->total_us * 1e3)) : 0.0;
    out->state_xor_64            = hash_state_mem(S, pc, mem, B, mem_words);

    if (cblocks) free_compiled_blocks(cblocks, n_blocks);
    free(S);
    free(mem);
    free(pc);
    return 0;
}
