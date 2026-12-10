#define _POSIX_C_SOURCE 200809L

#include "gno_v87_path_taint_cvar_isa.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V87_HAS_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define GNO_V87_HAS_AVX512 0
#define GNO_V87_HAS_AVX2   1
#else
#define GNO_V87_HAS_AVX512 0
#define GNO_V87_HAS_AVX2   0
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
    uint64_t m[GNO_V87_DIM][GNO_V87_DIM];
} Mat64;

typedef struct {
    uint32_t row_ptr[GNO_V87_DIM + 1u];
    uint8_t  col_idx[GNO_V87_DIM * GNO_V87_DIM];
    uint64_t val[GNO_V87_DIM * GNO_V87_DIM];
    uint32_t nnz;
    uint32_t nnz_non_id;
} Csr64;

static void mat64_identity(Mat64 *M) {
    memset(M, 0, sizeof(*M));
    for (uint32_t i = 0u; i < GNO_V87_DIM; i++) M->m[i][i] = 1ULL;
}

static void mat64_mul(const Mat64 *A, const Mat64 *B, Mat64 *C) {
    Mat64 out;
    memset(&out, 0, sizeof(out));
    for (uint32_t i = 0u; i < GNO_V87_DIM; i++) {
        uint64_t *ci = out.m[i];
        for (uint32_t k = 0u; k < GNO_V87_DIM; k++) {
            uint64_t aik = A->m[i][k];
            if (aik == 0ULL) continue;
            const uint64_t *bk = B->m[k];
            for (uint32_t j = 0u; j < GNO_V87_DIM; j++) {
                ci[j] += aik * bk[j];
            }
        }
    }
    *C = out;
}

static void mat64_to_csr(const Mat64 *M, Csr64 *csr) {
    uint32_t pos = 0u;
    uint32_t non_id = 0u;
    for (uint32_t r = 0u; r < GNO_V87_DIM; r++) {
        csr->row_ptr[r] = pos;
        for (uint32_t c = 0u; c < GNO_V87_DIM; c++) {
            uint64_t v = M->m[r][c];
            if (v != 0ULL) {
                csr->col_idx[pos] = (uint8_t)c;
                csr->val[pos] = v;
                pos++;
                if (!(r == c && v == 1ULL)) non_id++;
            }
        }
    }
    csr->row_ptr[GNO_V87_DIM] = pos;
    csr->nnz = pos;
    csr->nnz_non_id = non_id;
}

static inline int is_affine_op(uint8_t op) {
    return op <= GNO_V87_OP_LOADI;
}

static void mat64_apply_affine_instr(Mat64 *M, const GnoV87Instr *ins) {
    uint32_t dst = ins->dst;
    uint32_t src = ins->src;
    if (dst >= GNO_V87_CONST_LANE) return;
    switch (ins->op) {
        case GNO_V87_OP_MOV:
            if (src < GNO_V87_DIM) memcpy(M->m[dst], M->m[src], sizeof(uint64_t) * GNO_V87_DIM);
            break;
        case GNO_V87_OP_ADD:
            if (src < GNO_V87_DIM) {
                for (uint32_t c = 0u; c < GNO_V87_DIM; c++) M->m[dst][c] += M->m[src][c];
            }
            break;
        case GNO_V87_OP_SUB:
            if (src < GNO_V87_DIM) {
                for (uint32_t c = 0u; c < GNO_V87_DIM; c++) M->m[dst][c] -= M->m[src][c];
            }
            break;
        case GNO_V87_OP_ADDI:
            M->m[dst][GNO_V87_CONST_LANE] += ins->imm;
            break;
        case GNO_V87_OP_MULI:
            for (uint32_t c = 0u; c < GNO_V87_DIM; c++) M->m[dst][c] *= ins->imm;
            break;
        case GNO_V87_OP_MAC:
            if (src < GNO_V87_DIM) {
                for (uint32_t c = 0u; c < GNO_V87_DIM; c++) M->m[dst][c] += ins->imm * M->m[src][c];
            }
            break;
        case GNO_V87_OP_SWAP:
            if (src < GNO_V87_CONST_LANE && src != dst) {
                for (uint32_t c = 0u; c < GNO_V87_DIM; c++) {
                    uint64_t t = M->m[dst][c];
                    M->m[dst][c] = M->m[src][c];
                    M->m[src][c] = t;
                }
            }
            break;
        case GNO_V87_OP_LOADI:
            memset(M->m[dst], 0, sizeof(uint64_t) * GNO_V87_DIM);
            M->m[dst][GNO_V87_CONST_LANE] = ins->imm;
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
#if GNO_V87_HAS_AVX512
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
#elif GNO_V87_HAS_AVX2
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
#if GNO_V87_HAS_AVX512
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
    for (uint32_t r = 0u; r < GNO_V87_CONST_LANE; r++) {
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
    for (uint32_t r = 0u; r < GNO_V87_CONST_LANE; r++) {
        const uint64_t *mr = M->m[r];
        int is_id = 1;
        for (uint32_t c = 0u; c < GNO_V87_DIM; c++) {
            uint64_t expect = (c == r) ? 1ULL : 0ULL;
            if (mr[c] != expect) { is_id = 0; break; }
        }
        if (is_id) continue;
        dirty_mask |= (1ULL << r);
        uint64_t *out = S_tmp + (size_t)r * B;
        int first = 1;
        for (uint32_t c = 0u; c < GNO_V87_DIM; c++) {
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
#define TX_OP_ATOMIC_MIN  4u
#define TX_OP_ATOMIC_MAX  5u

#define ABORT_KIND_ADD_ONLY  1u
#define ABORT_KIND_XOR_ONLY  2u
#define ABORT_KIND_MIN_ONLY  3u
#define ABORT_KIND_MAX_ONLY  4u
#define ABORT_KIND_NON_COMM  5u

typedef struct {
    uint32_t r_addr[GNO_V87_MAX_TX_READS];
    uint32_t op_addr[GNO_V87_MAX_TX_OPS];
    uint64_t op_val[GNO_V87_MAX_TX_OPS];
    uint8_t  op_kind[GNO_V87_MAX_TX_OPS];
    uint8_t  n_reads;
    uint8_t  n_ops;
    uint8_t  read_overflow;
    uint8_t  op_overflow;
    uint8_t  tainted_barrier;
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
            if (log->n_reads < GNO_V87_MAX_TX_READS) {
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
            else if (log->op_kind[i] == TX_OP_ATOMIC_MIN) { if (log->op_val[i] < val) val = log->op_val[i]; }
            else if (log->op_kind[i] == TX_OP_ATOMIC_MAX) { if (log->op_val[i] > val) val = log->op_val[i]; }
        }
    }
    return val;
}

static inline void tx_append_op(TxLog *log, uint8_t kind, uint32_t addr, uint64_t val) {
    if (log->n_ops < GNO_V87_MAX_TX_OPS) {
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
static void compute_block_reaches_mem(
    const GnoV87BlockDesc *blocks,
    const uint8_t *block_has_mem,
    uint32_t n_blocks,
    uint8_t *reaches_mem
) {
    for (uint32_t k = 0u; k < n_blocks; k++) reaches_mem[k] = block_has_mem[k];
    for (uint32_t iter = 0u; iter < n_blocks; iter++) {
        int changed = 0;
        for (uint32_t k = 0u; k < n_blocks; k++) {
            if (reaches_mem[k]) continue;
            uint32_t tk = blocks[k].term_kind;
            if (tk == GNO_V87_TERM_JUMP) {
                uint32_t t = blocks[k].target_true;
                if (t < n_blocks && reaches_mem[t]) { reaches_mem[k] = 1u; changed = 1; }
            } else if (tk == GNO_V87_TERM_BRANCH_BIT ||
                       tk == GNO_V87_TERM_BRANCH_LT ||
                       tk == GNO_V87_TERM_LOOP_DEC) {
                uint32_t t1 = blocks[k].target_true;
                uint32_t t2 = blocks[k].target_false;
                if ((t1 < n_blocks && reaches_mem[t1]) || (t2 < n_blocks && reaches_mem[t2])) {
                    reaches_mem[k] = 1u;
                    changed = 1;
                }
            }
        }
        if (!changed) break;
    }
}

static uint32_t analyze_addr_load_taint(
    const GnoV87Instr *instrs,
    const GnoV87BlockDesc *blocks,
    uint32_t n_blocks,
    uint8_t has_any_mem_op,
    const uint8_t *reaches_mem /* NULL => v8.6 flow-insensitive; non-NULL => v8.7 reachability-refined */
) {
    if (!has_any_mem_op) return 0u;
    uint64_t taint = 0ULL;
    uint32_t tainted_addr_or_br = 0u;

    for (uint32_t iter = 0u; iter < GNO_V87_DIM; iter++) {
        uint64_t prev = taint;
        for (uint32_t k = 0u; k < n_blocks; k++) {
            uint32_t off = blocks[k].instr_offset;
            uint32_t n   = blocks[k].n_instr;
            for (uint32_t i = 0u; i < n; i++) {
                const GnoV87Instr *ins = &instrs[off + i];
                uint32_t dst = ins->dst;
                uint32_t src = ins->src;
                if (ins->op == GNO_V87_OP_LOAD_IND) {
                    if (src < GNO_V87_DIM && ((taint >> src) & 1ULL)) tainted_addr_or_br = 1u;
                    if (dst < GNO_V87_CONST_LANE) taint |= (1ULL << dst);
                } else if (ins->op == GNO_V87_OP_CAS_IND) {
                    if (dst < GNO_V87_DIM && ((taint >> dst) & 1ULL)) tainted_addr_or_br = 1u;
                    if (src < GNO_V87_CONST_LANE) taint |= (1ULL << src);
                } else if (ins->op == GNO_V87_OP_STORE_IND ||
                           ins->op == GNO_V87_OP_ATOMIC_ADD_IND ||
                           ins->op == GNO_V87_OP_ATOMIC_XOR_IND ||
                           ins->op == GNO_V87_OP_ATOMIC_MIN_IND ||
                           ins->op == GNO_V87_OP_ATOMIC_MAX_IND) {
                    if (dst < GNO_V87_DIM && ((taint >> dst) & 1ULL)) tainted_addr_or_br = 1u;
                } else if (dst < GNO_V87_CONST_LANE) {
                    switch (ins->op) {
                        case GNO_V87_OP_MOV:
                        case GNO_V87_OP_ADD:
                        case GNO_V87_OP_SUB:
                        case GNO_V87_OP_MAC:
                        case GNO_V87_OP_XOR:
                        case GNO_V87_OP_AND:
                        case GNO_V87_OP_OR:
                        case GNO_V87_OP_CMOV_LT:
                            if (src < GNO_V87_DIM && ((taint >> src) & 1ULL)) taint |= (1ULL << dst);
                            break;
                        case GNO_V87_OP_SWAP:
                            if (src < GNO_V87_CONST_LANE) {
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
            if ((blocks[k].term_kind == GNO_V87_TERM_BRANCH_BIT ||
                 blocks[k].term_kind == GNO_V87_TERM_BRANCH_LT ||
                 blocks[k].term_kind == GNO_V87_TERM_LOOP_DEC) &&
                blocks[k].cond_reg < GNO_V87_DIM &&
                ((taint >> blocks[k].cond_reg) & 1ULL)) {
                if (!reaches_mem) {
                    tainted_addr_or_br = 1u;
                } else {
                    uint32_t t1 = blocks[k].target_true;
                    uint32_t t2 = blocks[k].target_false;
                    if ((t1 < n_blocks && reaches_mem[t1]) || (t2 < n_blocks && reaches_mem[t2])) {
                        tainted_addr_or_br = 1u;
                    }
                }
            }
        }
        if (taint == prev || tainted_addr_or_br) break;
    }
    return tainted_addr_or_br;
}

/* =========================================================================
 * Lazy-Allocated Compiled Block & Multi-Block Affine Cycle Descriptors
 * ========================================================================= */
#define GNO_V87_MAX_SEGMENTS 16u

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
    CompiledSeg segs[GNO_V87_MAX_SEGMENTS];
    uint8_t     pure_affine;
    uint8_t     has_mem_op;
    uint8_t     has_load_op;
    uint8_t     has_store_op;
    uint32_t    cas_op_count;
    uint64_t    dirty_mask;
    uint64_t    read_mask;
    Mat64      *full_mat;
    uint8_t     is_cycle_entry;
    uint8_t     cycle_len;
    uint8_t     cycle_blocks[GNO_V87_MAX_CYCLE_LEN];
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
    const GnoV87Instr *instrs,
    const GnoV87BlockDesc *blk,
    const GnoV87Policy *pol,
    CompiledBlock *cb
) {
    memset(cb, 0, sizeof(*cb));
    cb->pure_affine = 1u;
    uint32_t off = blk->instr_offset;
    uint32_t n = blk->n_instr;

    for (uint32_t i = 0u; i < n; i++) {
        const GnoV87Instr *ins = &instrs[off + i];
        if (!is_affine_op(ins->op)) cb->pure_affine = 0u;
        if (ins->op == GNO_V87_OP_LOAD_IND) {
            cb->has_mem_op = 1u;
            cb->has_load_op = 1u;
            if (ins->dst < GNO_V87_CONST_LANE) cb->dirty_mask |= (1ULL << ins->dst);
            if (ins->src < GNO_V87_DIM) cb->read_mask |= (1ULL << ins->src);
        } else if (ins->op == GNO_V87_OP_CAS_IND) {
            cb->has_mem_op = 1u;
            cb->has_load_op = 1u;
            cb->has_store_op = 1u;
            cb->cas_op_count++;
            if (ins->dst < GNO_V87_DIM) cb->read_mask |= (1ULL << ins->dst);
            if (ins->src < GNO_V87_DIM) {
                cb->read_mask |= (1ULL << ins->src);
                if (ins->src < GNO_V87_CONST_LANE) cb->dirty_mask |= (1ULL << ins->src);
                uint32_t new_reg = (ins->src + 1u) & 63u;
                cb->read_mask |= (1ULL << new_reg);
            }
        } else if (ins->op == GNO_V87_OP_STORE_IND ||
                   ins->op == GNO_V87_OP_ATOMIC_ADD_IND ||
                   ins->op == GNO_V87_OP_ATOMIC_XOR_IND ||
                   ins->op == GNO_V87_OP_ATOMIC_MIN_IND ||
                   ins->op == GNO_V87_OP_ATOMIC_MAX_IND) {
            cb->has_mem_op = 1u;
            cb->has_store_op = 1u;
            if (ins->dst < GNO_V87_DIM) cb->read_mask |= (1ULL << ins->dst);
            if (ins->src < GNO_V87_DIM) cb->read_mask |= (1ULL << ins->src);
        } else {
            if (ins->dst < GNO_V87_CONST_LANE) cb->dirty_mask |= (1ULL << ins->dst);
            if (ins->op == GNO_V87_OP_SWAP && ins->src < GNO_V87_CONST_LANE) {
                cb->dirty_mask |= (1ULL << ins->src);
                cb->read_mask |= (1ULL << ins->src) | (1ULL << ins->dst);
            } else {
                if (ins->src < GNO_V87_DIM) cb->read_mask |= (1ULL << ins->src);
                if (ins->op != GNO_V87_OP_MOV && ins->op != GNO_V87_OP_LOADI && ins->dst < GNO_V87_DIM) {
                    cb->read_mask |= (1ULL << ins->dst);
                }
            }
        }
    }
    if (blk->term_kind == GNO_V87_TERM_LOOP_DEC && blk->cond_reg < GNO_V87_CONST_LANE) {
        cb->dirty_mask |= (1ULL << blk->cond_reg);
        cb->read_mask |= (1ULL << blk->cond_reg);
    } else if ((blk->term_kind == GNO_V87_TERM_BRANCH_BIT || blk->term_kind == GNO_V87_TERM_BRANCH_LT) &&
               blk->cond_reg < GNO_V87_DIM) {
        cb->read_mask |= (1ULL << blk->cond_reg);
    }

    uint32_t i = 0u;
    while (i < n && cb->n_segs < GNO_V87_MAX_SEGMENTS) {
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
            const GnoV87Instr *ins = &instrs[off + i];
            if (ins->dst < GNO_V87_CONST_LANE) seg_dirty |= (1ULL << ins->dst);
            if (ins->op == GNO_V87_OP_SWAP && ins->src < GNO_V87_CONST_LANE) seg_dirty |= (1ULL << ins->src);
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
                uint32_t dens = (seg->csr->nnz_non_id * 1000u) / (GNO_V87_CONST_LANE * GNO_V87_DIM);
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
    const GnoV87Instr *instrs,
    const GnoV87BlockDesc *blocks,
    uint32_t n_blocks,
    CompiledBlock *cblocks
) {
    for (uint32_t k0 = 0u; k0 < n_blocks; k0++) {
        if (!cblocks[k0].pure_affine || cblocks[k0].has_mem_op) continue;
        uint8_t chain[GNO_V87_MAX_CYCLE_LEN];
        uint32_t visited_mask = 0u;
        uint32_t cur = k0;
        uint32_t len = 0u;
        uint32_t instr_sum = 0u;
        int valid = 0;

        while (len < GNO_V87_MAX_CYCLE_LEN) {
            if (cur >= n_blocks || (visited_mask & (1u << cur))) break;
            if (!cblocks[cur].pure_affine || cblocks[cur].has_mem_op) break;
            visited_mask |= (1u << cur);
            chain[len++] = (uint8_t)cur;
            instr_sum += blocks[cur].n_instr;

            const GnoV87BlockDesc *b = &blocks[cur];
            if (b->term_kind == GNO_V87_TERM_JUMP) {
                cur = b->target_true;
            } else if (b->term_kind == GNO_V87_TERM_LOOP_DEC &&
                       b->target_true == k0 &&
                       b->cond_reg < GNO_V87_CONST_LANE) {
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
                const GnoV87Instr *ins = &instrs[off + j];
                if (ins->dst == creg || (ins->op == GNO_V87_OP_SWAP && ins->src == creg)) {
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
    if (max_bits > GNO_V87_MAX_POWERS) max_bits = GNO_V87_MAX_POWERS;
    cb->P_dense = (Mat64 *)malloc(sizeof(Mat64) * GNO_V87_MAX_POWERS);
    cb->P_csr   = (Csr64 *)malloc(sizeof(Csr64) * GNO_V87_MAX_POWERS);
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
