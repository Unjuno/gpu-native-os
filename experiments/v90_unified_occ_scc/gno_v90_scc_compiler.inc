/*
 * GNO-UNIFIED-OCC-SCC-IR (v9.0)
 *
 * Unifies:
 *   1. Active-Subspace Tarjan SCC Block-Triangular Exact Z/2^64Z Tensor-ISA Compiler
 *      with Reachability Gather-Amplification Adaptive Dispatch (rho <= rho_max fused
 *      indexed AVX-512 vs. rho > rho_max vectorized S_sub staging) and compact
 *      active-subspace O(log T) dyadic cycle power squaring (O(d_act^3) vs O(64^3)).
 *   2. Sound Flow-Sensitive, Kill-Aware, Backward-mem_reachable Load-Taint Analysis
 *      unlocking out-of-order independent-set commit on post-memory load-tainted
 *      branches and killed-taint register reuse while preserving 100% safety on
 *      true load-tainted addresses and pre-memory branches.
 *   3. 3-Channel Generation-Stamped OOO Conflict-Graph Independent-Set Commit with
 *      Commutative Atomic Bypass (ATOMIC_ADD / ATOMIC_XOR), L1-Tiled Blind-Write
 *      Fast Path, and Work-Weighted Adaptive Serial Fallback.
 *
 * All execution modes produce bit-for-bit identical strict-serial (0..B-1) state,
 * PC, and memory in Z/2^64Z.
 */

#include "gno_v90_unified_occ_scc.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V90_HAS_AVX512 1u
#else
#define GNO_V90_HAS_AVX512 0u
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
 * Dense 64x64 Matrix & CSR in Z/2^64Z (retained for v8.6 baseline parity)
 * ========================================================================= */
typedef struct {
    uint64_t a[GNO_V90_DIM][GNO_V90_DIM];
} Mat64;

typedef struct {
    uint16_t row_ptr[GNO_V90_DIM + 1u];
    uint8_t  col_idx[GNO_V90_DIM * GNO_V90_DIM];
    uint64_t val[GNO_V90_DIM * GNO_V90_DIM];
    uint64_t dirty_mask;
    uint32_t nnz_non_id;
} Csr64;

static void mat64_identity(Mat64 *M) {
    memset(M, 0, sizeof(*M));
    for (uint32_t i = 0u; i < GNO_V90_DIM; i++) M->a[i][i] = 1ULL;
}

static void mat64_mul(const Mat64 *A, const Mat64 *B, Mat64 *C) {
    memset(C, 0, sizeof(*C));
    for (uint32_t i = 0u; i < GNO_V90_DIM; i++) {
        for (uint32_t k = 0u; k < GNO_V90_DIM; k++) {
            uint64_t aik = A->a[i][k];
            if (aik == 0ULL) continue;
            const uint64_t *bk = B->a[k];
            uint64_t *ci = C->a[i];
            for (uint32_t j = 0u; j < GNO_V90_DIM; j++) {
                ci[j] += aik * bk[j];
            }
        }
    }
}

static void mat64_to_csr(const Mat64 *M, Csr64 *csr) {
    uint32_t p = 0u;
    csr->dirty_mask = 0ULL;
    csr->nnz_non_id = 0u;
    for (uint32_t r = 0u; r < GNO_V90_DIM; r++) {
        csr->row_ptr[r] = (uint16_t)p;
        int is_id = 1;
        for (uint32_t c = 0u; c < GNO_V90_DIM; c++) {
            uint64_t v = M->a[r][c];
            if ((c == r && v != 1ULL) || (c != r && v != 0ULL)) is_id = 0;
            if (v != 0ULL) {
                csr->col_idx[p] = (uint8_t)c;
                csr->val[p] = v;
                p++;
            }
        }
        if (!is_id && r < GNO_V90_CONST_LANE) {
            csr->dirty_mask |= (1ULL << r);
            csr->nnz_non_id += (p - (uint32_t)csr->row_ptr[r]);
        }
    }
    csr->row_ptr[GNO_V90_DIM] = (uint16_t)p;
}

static inline int is_affine_op(uint8_t op) {
    return (op <= GNO_V90_OP_LOADI);
}

static void mat64_apply_affine_instr(Mat64 *M, const GnoV90Instr *ins) {
    uint32_t dst = ins->dst;
    uint32_t src = ins->src;
    if (dst >= GNO_V90_CONST_LANE) return;
    switch (ins->op) {
        case GNO_V90_OP_MOV:
            if (src < GNO_V90_DIM) memcpy(M->a[dst], M->a[src], sizeof(M->a[dst]));
            break;
        case GNO_V90_OP_ADD:
            if (src < GNO_V90_DIM) {
                for (uint32_t j = 0u; j < GNO_V90_DIM; j++) M->a[dst][j] += M->a[src][j];
            }
            break;
        case GNO_V90_OP_SUB:
            if (src < GNO_V90_DIM) {
                for (uint32_t j = 0u; j < GNO_V90_DIM; j++) M->a[dst][j] -= M->a[src][j];
            }
            break;
        case GNO_V90_OP_ADDI:
            M->a[dst][GNO_V90_CONST_LANE] += ins->imm;
            break;
        case GNO_V90_OP_MULI:
            for (uint32_t j = 0u; j < GNO_V90_DIM; j++) M->a[dst][j] *= ins->imm;
            break;
        case GNO_V90_OP_MAC:
            if (src < GNO_V90_DIM) {
                uint64_t k = ins->imm;
                for (uint32_t j = 0u; j < GNO_V90_DIM; j++) M->a[dst][j] += k * M->a[src][j];
            }
            break;
        case GNO_V90_OP_SWAP:
            if (src < GNO_V90_CONST_LANE && src != dst) {
                for (uint32_t j = 0u; j < GNO_V90_DIM; j++) {
                    uint64_t t = M->a[dst][j];
                    M->a[dst][j] = M->a[src][j];
                    M->a[src][j] = t;
                }
            }
            break;
        case GNO_V90_OP_LOADI:
            memset(M->a[dst], 0, sizeof(M->a[dst]));
            M->a[dst][GNO_V90_CONST_LANE] = ins->imm;
            break;
        default:
            break;
    }
}

/* =========================================================================
 * Active-Subspace Tarjan SCC Block-Triangular Plan (v9.0)
 *
 * Stores ONLY modified rows (dirty rows) decomposed into Tarjan SCCs in
 * reverse topological order (dependents first, dependencies last) so that
 * applying each SCC in-place requires only d_c scratch rows instead of a
 * full 64-row state copy. Also precomputes the exact reachability gather-
 * amplification ratio rho = (sum_c d_c * |in_regs(c)|) / sum_c d_c?
 * Specifically, consistent with v8.9:
 *   total_d = sum_c d_c (number of active dirty rows)
 *   sum_in  = sum_c |in_regs(c)| (distinct non-const input registers needed
 *             by component c; note each component reads its input registers
 *             once per 8-lane tile in fused indexed mode, whereas staged mode
 *             gathers each union-live register once into S_sub).
 *   gather_amp_milli = (sum_in * 1000) / union_in_cnt  (>= 1000).
 * When a transitive chain has 8 sequential SCCs each reading prior SCCs,
 * the same registers are re-gathered across multiple SCCs -> high rho (>2500),
 * so staged mode wins; when SCCs are disjoint (WCC/mono), each register is
 * gathered once -> rho = 1000, so fused indexed mode wins!
 * ========================================================================= */
typedef struct {
    uint8_t  n_out;
    uint8_t  n_in;
    uint16_t out_off;                /* offset into plan->out_reg_slab / const_slab */
    uint16_t in_off;                 /* offset into plan->in_reg_slab */
    uint16_t coeff_off;              /* offset into plan->coeff_slab (n_out * n_in) */
} SccComp90;

typedef struct {
    uint32_t   n_comps;
    uint32_t   d_dirty;              /* number of dirty (non-identity) rows */
    uint32_t   d_union_in;           /* number of distinct non-const input regs across all SCCs */
    uint32_t   gather_amp_milli;     /* (sum_c n_in_c) * 1000 / max(1, d_union_in) */
    uint8_t    union_in_regs[GNO_V90_DIM];
    uint8_t    union_out_regs[GNO_V90_DIM];
    uint8_t    reg_to_sub[GNO_V90_DIM]; /* global reg -> compact sub_S slot (0..d_sub-1) */
    uint32_t   d_sub;                /* size of compact S_sub = |union_in U union_out| */
    uint8_t    sub_to_reg[GNO_V90_DIM];
    uint8_t    out_reg_slab[GNO_V90_DIM];
    uint64_t   const_slab[GNO_V90_DIM];
    SccComp90  comps[GNO_V90_DIM];   /* inline 512B; ordered dependents-first (reverse Tarjan) */
    uint8_t   *in_reg_slab;          /* exact size = sum_c n_in_c */
    uint64_t  *coeff_slab;           /* exact size = sum_c (n_out_c * n_in_c) */
} SccPlan90;

static void free_scc_plan(SccPlan90 *p) {
    if (!p) return;
    free(p->in_reg_slab);
    free(p->coeff_slab);
    p->in_reg_slab = NULL;
    p->coeff_slab = NULL;
    p->n_comps = 0u;
}

typedef struct {
    uint32_t n;
    uint64_t adj[GNO_V90_DIM];
    int32_t  index[GNO_V90_DIM];
    int32_t  lowlink[GNO_V90_DIM];
    uint8_t  on_stack[GNO_V90_DIM];
    uint32_t stack[GNO_V90_DIM];
    uint32_t sp;
    int32_t  cur_index;
    uint32_t n_sccs;
    uint8_t  scc_size[GNO_V90_DIM];
    uint8_t  scc_nodes[GNO_V90_DIM][GNO_V90_DIM];
} TarjanCtx90;

static void tarjan_dfs(TarjanCtx90 *t, uint32_t v) {
    t->index[v] = t->cur_index;
    t->lowlink[v] = t->cur_index;
    t->cur_index++;
    t->stack[t->sp++] = v;
    t->on_stack[v] = 1u;

    uint64_t edges = t->adj[v];
    while (edges) {
        uint32_t w = (uint32_t)__builtin_ctzll(edges);
        edges &= edges - 1ULL;
        if (t->index[w] == -1) {
            tarjan_dfs(t, w);
            if (t->lowlink[w] < t->lowlink[v]) t->lowlink[v] = t->lowlink[w];
        } else if (t->on_stack[w]) {
            if (t->index[w] < t->lowlink[v]) t->lowlink[v] = t->index[w];
        }
    }

    if (t->lowlink[v] == t->index[v]) {
        uint32_t cid = t->n_sccs++;
        uint8_t sz = 0u;
        for (;;) {
            uint32_t w = t->stack[--t->sp];
            t->on_stack[w] = 0u;
            t->scc_nodes[cid][sz++] = (uint8_t)w;
            if (w == v) break;
        }
        t->scc_size[cid] = sz;
    }
}

static int build_scc_plan_from_mat64(const Mat64 *M, SccPlan90 *plan) {
    memset(plan, 0, sizeof(*plan));
    uint8_t dirty_nodes[GNO_V90_DIM];
    uint8_t reg_to_dirty[GNO_V90_DIM];
    memset(reg_to_dirty, 0xFF, sizeof(reg_to_dirty));
    uint32_t d = 0u;

    for (uint32_t r = 0u; r < GNO_V90_CONST_LANE; r++) {
        int is_id = 1;
        for (uint32_t c = 0u; c < GNO_V90_DIM; c++) {
            uint64_t v = M->a[r][c];
            if ((c == r && v != 1ULL) || (c != r && v != 0ULL)) { is_id = 0; break; }
        }
        if (!is_id) {
            reg_to_dirty[r] = (uint8_t)d;
            dirty_nodes[d++] = (uint8_t)r;
        }
    }
    plan->d_dirty = d;
    if (d == 0u) {
        plan->gather_amp_milli = 1000u;
        return 0;
    }

    TarjanCtx90 tj;
    memset(&tj, 0, sizeof(tj));
    tj.n = d;
    for (uint32_t i = 0u; i < d; i++) {
        tj.index[i] = -1;
        uint32_t r = dirty_nodes[i];
        uint64_t mask = 0ULL;
        for (uint32_t j = 0u; j < d; j++) {
            uint32_t c = dirty_nodes[j];
            if (M->a[r][c] != 0ULL) mask |= (1ULL << j);
        }
        tj.adj[i] = mask;
    }
    for (uint32_t i = 0u; i < d; i++) {
        if (tj.index[i] == -1) tarjan_dfs(&tj, i);
    }

    plan->n_comps = tj.n_sccs;
    uint64_t union_in_mask = 0ULL;
    uint64_t union_out_mask = 0ULL;
    uint64_t comp_in_masks[GNO_V90_DIM];
    uint32_t sum_in = 0u;
    uint32_t sum_coeff = 0u;
    uint32_t out_cursor = 0u;

    /* Pass A: count exact slab sizes in REVERSE Tarjan order (dependents first) */
    for (uint32_t c = 0u; c < tj.n_sccs; c++) {
        uint32_t src_cid = tj.n_sccs - 1u - c;
        SccComp90 *comp = &plan->comps[c];
        uint8_t n_out = tj.scc_size[src_cid];
        comp->n_out = n_out;
        comp->out_off = (uint16_t)out_cursor;
        uint64_t cim = 0ULL;
        for (uint32_t i = 0u; i < n_out; i++) {
            uint8_t r = dirty_nodes[tj.scc_nodes[src_cid][i]];
            plan->out_reg_slab[out_cursor] = r;
            plan->const_slab[out_cursor] = M->a[r][GNO_V90_CONST_LANE];
            out_cursor++;
            union_out_mask |= (1ULL << r);
            for (uint32_t col = 0u; col < GNO_V90_CONST_LANE; col++) {
                if (M->a[r][col] != 0ULL) cim |= (1ULL << col);
            }
        }
        uint8_t n_in = (uint8_t)popcnt64(cim);
        comp->n_in = n_in;
        comp->in_off = (uint16_t)sum_in;
        comp->coeff_off = (uint16_t)sum_coeff;
        comp_in_masks[c] = cim;
        union_in_mask |= cim;
        sum_in += (uint32_t)n_in;
        sum_coeff += (uint32_t)n_out * (uint32_t)n_in;
    }

    if (sum_in > 0u) {
        plan->in_reg_slab = (uint8_t *)malloc((size_t)sum_in * sizeof(uint8_t));
        if (!plan->in_reg_slab) return -1;
    }
    if (sum_coeff > 0u) {
        plan->coeff_slab = (uint64_t *)malloc((size_t)sum_coeff * sizeof(uint64_t));
        if (!plan->coeff_slab) { free(plan->in_reg_slab); plan->in_reg_slab = NULL; return -1; }
    }

    /* Pass B: populate compact slabs */
    for (uint32_t c = 0u; c < tj.n_sccs; c++) {
        const SccComp90 *comp = &plan->comps[c];
        uint8_t *in_regs = plan->in_reg_slab + comp->in_off;
        uint64_t m = comp_in_masks[c];
        uint32_t j = 0u;
        while (m) {
            uint32_t col = (uint32_t)__builtin_ctzll(m);
            m &= m - 1ULL;
            in_regs[j++] = (uint8_t)col;
        }
        uint64_t *coeffs = plan->coeff_slab + comp->coeff_off;
        for (uint32_t i = 0u; i < comp->n_out; i++) {
            uint8_t r = plan->out_reg_slab[comp->out_off + i];
            for (uint32_t jj = 0u; jj < comp->n_in; jj++) {
                coeffs[i * comp->n_in + jj] = M->a[r][in_regs[jj]];
            }
        }
    }

    uint32_t u_in = 0u;
    uint64_t mi = union_in_mask;
    while (mi) {
        uint32_t r = (uint32_t)__builtin_ctzll(mi);
        mi &= mi - 1ULL;
        plan->union_in_regs[u_in++] = (uint8_t)r;
    }
    plan->d_union_in = u_in;

    uint32_t u_out = 0u;
    uint64_t mo = union_out_mask;
    while (mo) {
        uint32_t r = (uint32_t)__builtin_ctzll(mo);
        mo &= mo - 1ULL;
        plan->union_out_regs[u_out++] = (uint8_t)r;
    }

    memset(plan->reg_to_sub, 0xFF, sizeof(plan->reg_to_sub));
    uint32_t d_sub = 0u;
    uint64_t mu = union_in_mask | union_out_mask;
    while (mu) {
        uint32_t r = (uint32_t)__builtin_ctzll(mu);
        mu &= mu - 1ULL;
        plan->reg_to_sub[r] = (uint8_t)d_sub;
        plan->sub_to_reg[d_sub] = (uint8_t)r;
        d_sub++;
    }
    plan->d_sub = d_sub;
    plan->gather_amp_milli = (u_in > 0u) ? ((sum_in * 1000u) / u_in) : 1000u;
    return 0;
}

/* =========================================================================
 * Compact Active-Subspace Matrix Squaring for O(log T) Dyadic Cycles
 * Squares only the d_act x d_act active subspace (+ const lane) instead of
 * full 64x64 Mat64 -> O(d_act^3) vs O(64^3) (up to 64x faster compile!).
 * ========================================================================= */
static void compact_square_mat64(const Mat64 *A, Mat64 *Out, const uint8_t *act_regs, uint32_t d_act) {
    mat64_identity(Out);
    /* Include const lane at index d_act */
    for (uint32_t ii = 0u; ii < d_act; ii++) {
        uint32_t r = act_regs[ii];
        uint64_t *orow = Out->a[r];
        orow[r] = 0ULL;
        for (uint32_t kk = 0u; kk < d_act; kk++) {
            uint32_t k = act_regs[kk];
            uint64_t ark = A->a[r][k];
            if (ark == 0ULL) continue;
            const uint64_t *bk = A->a[k];
            for (uint32_t jj = 0u; jj < d_act; jj++) {
                uint32_t c = act_regs[jj];
                orow[c] += ark * bk[c];
            }
            orow[GNO_V90_CONST_LANE] += ark * bk[GNO_V90_CONST_LANE];
        }
        /* Constant lane contribution: A[r][63] * A[63][63] = A[r][63] */
        orow[GNO_V90_CONST_LANE] += A->a[r][GNO_V90_CONST_LANE];
    }
}

/* =========================================================================
 * Vectorized Row Operations (AVX-512DQ with Portable Scalar Fallback)
 * ========================================================================= */
static inline void vec_fmadd_u64(
    uint64_t *__restrict__ acc,
    const uint64_t *__restrict__ src,
    uint64_t coeff,
    uint32_t n
) {
    uint32_t i = 0u;
#if GNO_V90_HAS_AVX512
    __m512i vk = _mm512_set1_epi64((long long)coeff);
    if (coeff == 1ULL) {
        for (; i + 8u <= n; i += 8u) {
            __m512i va = _mm512_loadu_si512((const void *)(acc + i));
            __m512i vs = _mm512_loadu_si512((const void *)(src + i));
            _mm512_storeu_si512((void *)(acc + i), _mm512_add_epi64(va, vs));
        }
    } else {
        for (; i + 8u <= n; i += 8u) {
            __m512i va = _mm512_loadu_si512((const void *)(acc + i));
            __m512i vs = _mm512_loadu_si512((const void *)(src + i));
            _mm512_storeu_si512((void *)(acc + i), _mm512_add_epi64(va, _mm512_mullo_epi64(vk, vs)));
        }
    }
#endif
    if (coeff == 1ULL) {
        for (; i < n; i++) acc[i] += src[i];
    } else {
        for (; i < n; i++) acc[i] += coeff * src[i];
    }
}

static inline void vec_scale_u64(
    uint64_t *__restrict__ dst,
    const uint64_t *__restrict__ src,
    uint64_t coeff,
    uint32_t n
) {
    uint32_t i = 0u;
#if GNO_V90_HAS_AVX512
    __m512i vk = _mm512_set1_epi64((long long)coeff);
    for (; i + 8u <= n; i += 8u) {
        __m512i vs = _mm512_loadu_si512((const void *)(src + i));
        _mm512_storeu_si512((void *)(dst + i), _mm512_mullo_epi64(vk, vs));
    }
#endif
    for (; i < n; i++) dst[i] = coeff * src[i];
}

static void apply_csr_batch(const Csr64 *csr, uint64_t *S, uint64_t *S_tmp, uint32_t B) {
    uint64_t dm = csr->dirty_mask;
    while (dm) {
        uint32_t r = (uint32_t)__builtin_ctzll(dm);
        dm &= dm - 1ULL;
        uint16_t start = csr->row_ptr[r];
        uint16_t end   = csr->row_ptr[r + 1u];
        uint64_t *dst  = S_tmp + (size_t)r * B;
        if (start == end) {
            memset(dst, 0, (size_t)B * sizeof(uint64_t));
            continue;
        }
        uint64_t v0 = csr->val[start];
        const uint64_t *s0 = S + (size_t)csr->col_idx[start] * B;
        if (v0 == 1ULL) memcpy(dst, s0, (size_t)B * sizeof(uint64_t));
        else            vec_scale_u64(dst, s0, v0, B);
        for (uint16_t p = (uint16_t)(start + 1u); p < end; p++) {
            vec_fmadd_u64(dst, S + (size_t)csr->col_idx[p] * B, csr->val[p], B);
        }
    }
    dm = csr->dirty_mask;
    while (dm) {
        uint32_t r = (uint32_t)__builtin_ctzll(dm);
        dm &= dm - 1ULL;
        memcpy(S + (size_t)r * B, S_tmp + (size_t)r * B, (size_t)B * sizeof(uint64_t));
    }
}

static void apply_dense_batch(const Mat64 *M, uint64_t *S, uint64_t *S_tmp, uint32_t B) {
    for (uint32_t r = 0u; r < GNO_V90_CONST_LANE; r++) {
        uint64_t *dst = S_tmp + (size_t)r * B;
        int first = 1;
        for (uint32_t c = 0u; c < GNO_V90_DIM; c++) {
            uint64_t v = M->a[r][c];
            if (v == 0ULL) continue;
            const uint64_t *src = S + (size_t)c * B;
            if (first) {
                if (v == 1ULL) memcpy(dst, src, (size_t)B * sizeof(uint64_t));
                else           vec_scale_u64(dst, src, v, B);
                first = 0;
            } else {
                vec_fmadd_u64(dst, src, v, B);
            }
        }
        if (first) memset(dst, 0, (size_t)B * sizeof(uint64_t));
    }
    memcpy(S, S_tmp, (size_t)GNO_V90_CONST_LANE * B * sizeof(uint64_t));
}

/* =========================================================================
 * v9.0 Active-Subspace SCC Block-Triangular Application Kernels
 * ========================================================================= */
/* 1. Contiguous full-wave in-place SCC application (dependents first) */
static void apply_scc_contiguous_v90(
    const SccPlan90 *plan,
    uint64_t *S,
    uint64_t *S_tmp,
    uint32_t W
) {
    for (uint32_t c = 0u; c < plan->n_comps; c++) {
        const SccComp90 *comp = &plan->comps[c];
        uint32_t n_out = comp->n_out;
        uint32_t n_in  = comp->n_in;
        const uint8_t  *out_regs = plan->out_reg_slab + comp->out_off;
        const uint64_t *consts   = plan->const_slab   + comp->out_off;
        const uint8_t  *in_regs  = plan->in_reg_slab  + comp->in_off;
        const uint64_t *coeffs   = plan->coeff_slab   + comp->coeff_off;
        for (uint32_t i = 0u; i < n_out; i++) {
            uint64_t *dst = S_tmp + (size_t)i * W;
            uint64_t cst = consts[i];
            int first = 1;
            if (cst != 0ULL) {
                for (uint32_t k = 0u; k < W; k++) dst[k] = cst;
                first = 0;
            }
            const uint64_t *crow = coeffs + (size_t)i * n_in;
            for (uint32_t j = 0u; j < n_in; j++) {
                uint64_t v = crow[j];
                if (v == 0ULL) continue;
                const uint64_t *src = S + (size_t)in_regs[j] * W;
                if (first) {
                    if (v == 1ULL) memcpy(dst, src, (size_t)W * sizeof(uint64_t));
                    else           vec_scale_u64(dst, src, v, W);
                    first = 0;
                } else {
                    vec_fmadd_u64(dst, src, v, W);
                }
            }
            if (first) memset(dst, 0, (size_t)W * sizeof(uint64_t));
        }
        for (uint32_t i = 0u; i < n_out; i++) {
            memcpy(S + (size_t)out_regs[i] * W, S_tmp + (size_t)i * W, (size_t)W * sizeof(uint64_t));
        }
    }
}

/* 2. Fused Indexed AVX-512 Gather-Apply-Scatter directly on S (rho <= rho_max) */
static void apply_scc_indexed_fused_v90(
    const SccPlan90 *plan,
    uint64_t *S,
    uint32_t stride_W,
    const uint32_t *idx,
    uint32_t act_W
) {
    for (uint32_t c = 0u; c < plan->n_comps; c++) {
        const SccComp90 *comp = &plan->comps[c];
        uint32_t n_out = comp->n_out;
        uint32_t n_in  = comp->n_in;
        const uint8_t  *out_regs = plan->out_reg_slab + comp->out_off;
        const uint64_t *consts   = plan->const_slab   + comp->out_off;
        const uint8_t  *in_regs  = plan->in_reg_slab  + comp->in_off;
        const uint64_t *coeffs   = plan->coeff_slab   + comp->coeff_off;
        uint32_t p = 0u;
#if GNO_V90_HAS_AVX512
        __m512i v_in_buf[GNO_V90_DIM];
        __m512i v_out_buf[GNO_V90_DIM];
        for (; p + 8u <= act_W; p += 8u) {
            __m256i vidx = _mm256_loadu_si256((const __m256i *)(idx + p));
            for (uint32_t j = 0u; j < n_in; j++) {
                const uint64_t *src = S + (size_t)in_regs[j] * stride_W;
                v_in_buf[j] = _mm512_i32gather_epi64(vidx, (const void *)src, 8);
            }
            for (uint32_t i = 0u; i < n_out; i++) {
                __m512i acc = _mm512_set1_epi64((long long)consts[i]);
                const uint64_t *crow = coeffs + (size_t)i * n_in;
                for (uint32_t j = 0u; j < n_in; j++) {
                    uint64_t v = crow[j];
                    if (v == 0ULL) continue;
                    if (v == 1ULL) {
                        acc = _mm512_add_epi64(acc, v_in_buf[j]);
                    } else {
                        __m512i vk = _mm512_set1_epi64((long long)v);
                        acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vk, v_in_buf[j]));
                    }
                }
                v_out_buf[i] = acc;
            }
            for (uint32_t i = 0u; i < n_out; i++) {
                uint64_t *dst = S + (size_t)out_regs[i] * stride_W;
                _mm512_i32scatter_epi64((void *)dst, vidx, v_out_buf[i], 8);
            }
        }
#endif
        uint64_t s_in_buf[GNO_V90_DIM];
        uint64_t s_out_buf[GNO_V90_DIM];
        for (; p < act_W; p++) {
            uint32_t lane = idx[p];
            for (uint32_t j = 0u; j < n_in; j++) {
                s_in_buf[j] = S[(size_t)in_regs[j] * stride_W + lane];
            }
            for (uint32_t i = 0u; i < n_out; i++) {
                uint64_t acc = consts[i];
                const uint64_t *crow = coeffs + (size_t)i * n_in;
                for (uint32_t j = 0u; j < n_in; j++) {
                    uint64_t v = crow[j];
                    if (v != 0ULL) acc += v * s_in_buf[j];
                }
                s_out_buf[i] = acc;
            }
            for (uint32_t i = 0u; i < n_out; i++) {
                S[(size_t)out_regs[i] * stride_W + lane] = s_out_buf[i];
            }
        }
    }
}

/* 3. Vectorized AVX-512 S_sub Staged SCC Application (rho > rho_max) */
static void apply_scc_staged_v90(
    const SccPlan90 *plan,
    uint64_t *S,
    uint32_t stride_W,
    const uint32_t *idx,
    uint32_t act_W,
    uint64_t *sub_S,
    uint64_t *sub_tmp
) {
    /* Gather only union_in_regs once into compact sub_S slots */
    for (uint32_t u = 0u; u < plan->d_union_in; u++) {
        uint8_t r = plan->union_in_regs[u];
        uint8_t slot = plan->reg_to_sub[r];
        const uint64_t *src = S + (size_t)r * stride_W;
        uint64_t *dst = sub_S + (size_t)slot * act_W;
        uint32_t p = 0u;
#if GNO_V90_HAS_AVX512
        for (; p + 8u <= act_W; p += 8u) {
            __m256i vidx = _mm256_loadu_si256((const __m256i *)(idx + p));
            __m512i v = _mm512_i32gather_epi64(vidx, (const void *)src, 8);
            _mm512_storeu_si512((void *)(dst + p), v);
        }
#endif
        for (; p < act_W; p++) dst[p] = src[idx[p]];
    }

    /* Apply SCCs contiguously in compact sub_S */
    for (uint32_t c = 0u; c < plan->n_comps; c++) {
        const SccComp90 *comp = &plan->comps[c];
        uint32_t n_out = comp->n_out;
        uint32_t n_in  = comp->n_in;
        const uint8_t  *out_regs = plan->out_reg_slab + comp->out_off;
        const uint64_t *consts   = plan->const_slab   + comp->out_off;
        const uint8_t  *in_regs  = plan->in_reg_slab  + comp->in_off;
        const uint64_t *coeffs   = plan->coeff_slab   + comp->coeff_off;
        for (uint32_t i = 0u; i < n_out; i++) {
            uint64_t *dst = sub_tmp + (size_t)i * act_W;
            uint64_t cst = consts[i];
            int first = 1;
            if (cst != 0ULL) {
                for (uint32_t k = 0u; k < act_W; k++) dst[k] = cst;
                first = 0;
            }
            const uint64_t *crow = coeffs + (size_t)i * n_in;
            for (uint32_t j = 0u; j < n_in; j++) {
                uint64_t v = crow[j];
                if (v == 0ULL) continue;
                uint8_t in_slot = plan->reg_to_sub[in_regs[j]];
                const uint64_t *src = sub_S + (size_t)in_slot * act_W;
                if (first) {
                    if (v == 1ULL) memcpy(dst, src, (size_t)act_W * sizeof(uint64_t));
                    else           vec_scale_u64(dst, src, v, act_W);
                    first = 0;
                } else {
                    vec_fmadd_u64(dst, src, v, act_W);
                }
            }
            if (first) memset(dst, 0, (size_t)act_W * sizeof(uint64_t));
        }
        for (uint32_t i = 0u; i < n_out; i++) {
            uint8_t out_slot = plan->reg_to_sub[out_regs[i]];
            memcpy(sub_S + (size_t)out_slot * act_W, sub_tmp + (size_t)i * act_W, (size_t)act_W * sizeof(uint64_t));
        }
    }

    /* Scatter dirty output regs once back to S */
    for (uint32_t u = 0u; u < plan->d_dirty; u++) {
        uint8_t r = plan->union_out_regs[u];
        uint8_t slot = plan->reg_to_sub[r];
        const uint64_t *src = sub_S + (size_t)slot * act_W;
        uint64_t *dst = S + (size_t)r * stride_W;
        uint32_t p = 0u;
#if GNO_V90_HAS_AVX512
        for (; p + 8u <= act_W; p += 8u) {
            __m256i vidx = _mm256_loadu_si256((const __m256i *)(idx + p));
            __m512i v = _mm512_loadu_si512((const void *)(src + p));
            _mm512_i32scatter_epi64((void *)dst, vidx, v, 8);
        }
#endif
        for (; p < act_W; p++) dst[idx[p]] = src[p];
    }
}

/* =========================================================================
 * Speculative Transaction Log with Ordered Atomic Ops
 * ========================================================================= */
#define TX_OP_STORE       0u
#define TX_OP_ATOMIC_ADD  1u
#define TX_OP_ATOMIC_XOR  2u

#define ABORT_KIND_NONE     0u
#define ABORT_KIND_ADD_ONLY 1u
#define ABORT_KIND_XOR_ONLY 2u
#define ABORT_KIND_NON_COMM 3u

typedef struct {
    uint8_t  n_reads;
    uint8_t  n_ops;
    uint8_t  read_overflow;
    uint8_t  op_overflow;
    uint32_t r_addr[GNO_V90_MAX_TX_READS];
    uint32_t op_addr[GNO_V90_MAX_TX_OPS];
    uint8_t  op_kind[GNO_V90_MAX_TX_OPS];
    uint64_t op_val[GNO_V90_MAX_TX_OPS];
} TxLog;

static inline uint64_t tx_read_word(TxLog *log, const uint64_t *mem, uint32_t addr) {
    uint64_t val = 0ULL;
    int has_base_store = 0;
    uint32_t start_op = 0u;

    for (uint32_t i = log->n_ops; i > 0u; i--) {
        if (log->op_addr[i - 1u] == addr && log->op_kind[i - 1u] == TX_OP_STORE) {
            val = log->op_val[i - 1u];
            has_base_store = 1;
            start_op = i;
            break;
        }
    }

    if (!has_base_store) {
        val = mem[addr];
        int seen = 0;
        for (uint32_t i = 0u; i < log->n_reads; i++) {
            if (log->r_addr[i] == addr) { seen = 1; break; }
        }
        if (!seen) {
            if (log->n_reads < GNO_V90_MAX_TX_READS) {
                log->r_addr[log->n_reads++] = addr;
            } else {
                log->read_overflow = 1u;
            }
        }
    }

    for (uint32_t i = start_op; i < log->n_ops; i++) {
        if (log->op_addr[i] != addr) continue;
        if (log->op_kind[i] == TX_OP_ATOMIC_ADD)      val += log->op_val[i];
        else if (log->op_kind[i] == TX_OP_ATOMIC_XOR) val ^= log->op_val[i];
    }
    return val;
}

static inline void tx_append_op(TxLog *log, uint8_t kind, uint32_t addr, uint64_t val) {
    if (log->n_ops < GNO_V90_MAX_TX_OPS) {
        uint32_t idx = log->n_ops++;
        log->op_addr[idx] = addr;
        log->op_kind[idx] = kind;
        log->op_val[idx]  = val;
    } else {
        log->op_overflow = 1u;
    }
}

/* =========================================================================
 * Load-Taint Analysis:
 *   1. analyze_addr_load_taint_v86: global flow-insensitive baseline (v8.6)
 *   2. analyze_addr_load_taint_v90: flow-sensitive, kill-aware, backward-
 *      mem_reachable taint analysis (v9.0).
 * ========================================================================= */
static uint32_t analyze_addr_load_taint_v86(
    const GnoV90Instr *instrs,
    const GnoV90BlockDesc *blocks,
    uint32_t n_blocks,
    uint8_t has_any_mem_op
) {
    if (!has_any_mem_op) return 0u;
    uint64_t taint = 0ULL;
    uint32_t tainted_addr_or_br = 0u;

    for (uint32_t iter = 0u; iter < GNO_V90_DIM; iter++) {
        uint64_t prev = taint;
        for (uint32_t k = 0u; k < n_blocks; k++) {
            uint32_t off = blocks[k].instr_offset;
            uint32_t n   = blocks[k].n_instr;
            for (uint32_t i = 0u; i < n; i++) {
                const GnoV90Instr *ins = &instrs[off + i];
                uint32_t dst = ins->dst;
                uint32_t src = ins->src;
                if (ins->op == GNO_V90_OP_LOAD_IND) {
                    if (src < GNO_V90_DIM && ((taint >> src) & 1ULL)) tainted_addr_or_br = 1u;
                    if (dst < GNO_V90_CONST_LANE) taint |= (1ULL << dst);
                } else if (ins->op == GNO_V90_OP_STORE_IND ||
                           ins->op == GNO_V90_OP_ATOMIC_ADD_IND ||
                           ins->op == GNO_V90_OP_ATOMIC_XOR_IND) {
                    if (dst < GNO_V90_DIM && ((taint >> dst) & 1ULL)) tainted_addr_or_br = 1u;
                } else if (dst < GNO_V90_CONST_LANE) {
                    switch (ins->op) {
                        case GNO_V90_OP_MOV:
                        case GNO_V90_OP_ADD:
                        case GNO_V90_OP_SUB:
                        case GNO_V90_OP_MAC:
                        case GNO_V90_OP_XOR:
                        case GNO_V90_OP_AND:
                        case GNO_V90_OP_OR:
                        case GNO_V90_OP_CMOV_LT:
                            if (src < GNO_V90_DIM && ((taint >> src) & 1ULL)) taint |= (1ULL << dst);
                            break;
                        case GNO_V90_OP_SWAP:
                            if (src < GNO_V90_CONST_LANE) {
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
            if ((blocks[k].term_kind == GNO_V90_TERM_BRANCH_BIT ||
                 blocks[k].term_kind == GNO_V90_TERM_BRANCH_LT ||
                 blocks[k].term_kind == GNO_V90_TERM_LOOP_DEC) &&
                blocks[k].cond_reg < GNO_V90_DIM &&
                ((taint >> blocks[k].cond_reg) & 1ULL)) {
                tainted_addr_or_br = 1u;
            }
        }
        if (taint == prev || tainted_addr_or_br) break;
    }
    return tainted_addr_or_br;
}

static uint32_t analyze_addr_load_taint_v90(
    const GnoV90Instr *instrs,
    const GnoV90BlockDesc *blocks,
    uint32_t n_blocks,
    const uint8_t *block_has_mem,
    uint8_t has_any_mem_op
) {
    if (!has_any_mem_op) return 0u;

    /* Pass 1: Backward fixed-point computing can_reach_mem[k] */
    uint8_t can_reach_mem[GNO_V90_MAX_BLOCKS];
    for (uint32_t k = 0u; k < n_blocks; k++) can_reach_mem[k] = block_has_mem[k] ? 1u : 0u;
    for (uint32_t iter = 0u; iter < n_blocks; iter++) {
        int changed = 0;
        for (uint32_t k = 0u; k < n_blocks; k++) {
            if (can_reach_mem[k]) continue;
            const GnoV90BlockDesc *b = &blocks[k];
            uint8_t reach = 0u;
            if (b->term_kind == GNO_V90_TERM_JUMP) {
                if (b->target_true < n_blocks && can_reach_mem[b->target_true]) reach = 1u;
            } else if (b->term_kind == GNO_V90_TERM_BRANCH_BIT ||
                       b->term_kind == GNO_V90_TERM_BRANCH_LT ||
                       b->term_kind == GNO_V90_TERM_LOOP_DEC) {
                if (b->target_true < n_blocks && can_reach_mem[b->target_true]) reach = 1u;
                if (b->target_false < n_blocks && can_reach_mem[b->target_false]) reach = 1u;
            }
            if (reach) { can_reach_mem[k] = 1u; changed = 1; }
        }
        if (!changed) break;
    }

    /* Pass 2: Forward flow-sensitive, kill-aware fixed-point over blocks */
    uint64_t in_taint[GNO_V90_MAX_BLOCKS];
    uint64_t out_taint[GNO_V90_MAX_BLOCKS];
    memset(in_taint, 0, sizeof(in_taint));
    memset(out_taint, 0, sizeof(out_taint));

    uint32_t tainted_addr_or_mem_br = 0u;
    for (uint32_t iter = 0u; iter < n_blocks * 4u + 4u; iter++) {
        int changed = 0;
        for (uint32_t k = 0u; k < n_blocks; k++) {
            uint64_t t = in_taint[k];
            uint32_t off = blocks[k].instr_offset;
            uint32_t n   = blocks[k].n_instr;
            for (uint32_t i = 0u; i < n; i++) {
                const GnoV90Instr *ins = &instrs[off + i];
                uint32_t dst = ins->dst;
                uint32_t src = ins->src;
                if (ins->op == GNO_V90_OP_LOAD_IND) {
                    if (src < GNO_V90_DIM && ((t >> src) & 1ULL)) tainted_addr_or_mem_br = 1u;
                    if (dst < GNO_V90_CONST_LANE) t |= (1ULL << dst);
                } else if (ins->op == GNO_V90_OP_STORE_IND ||
                           ins->op == GNO_V90_OP_ATOMIC_ADD_IND ||
                           ins->op == GNO_V90_OP_ATOMIC_XOR_IND) {
                    if (dst < GNO_V90_DIM && ((t >> dst) & 1ULL)) tainted_addr_or_mem_br = 1u;
                } else if (dst < GNO_V90_CONST_LANE) {
                    switch (ins->op) {
                        case GNO_V90_OP_LOADI:
                            /* Exact KILL: overwrites dst with compile-time constant */
                            t &= ~(1ULL << dst);
                            break;
                        case GNO_V90_OP_MOV:
                            /* Exact COPY/KILL: dst inherits src taint */
                            if (src < GNO_V90_DIM && ((t >> src) & 1ULL)) t |= (1ULL << dst);
                            else                                          t &= ~(1ULL << dst);
                            break;
                        case GNO_V90_OP_SWAP:
                            /* Exact SWAP of taint bits */
                            if (src < GNO_V90_CONST_LANE && src != dst) {
                                uint64_t bd = (t >> dst) & 1ULL;
                                uint64_t bs = (t >> src) & 1ULL;
                                t = (t & ~((1ULL << dst) | (1ULL << src))) | (bs << dst) | (bd << src);
                            }
                            break;
                        case GNO_V90_OP_MULI:
                        case GNO_V90_OP_ANDI:
                            if (ins->imm == 0ULL) t &= ~(1ULL << dst);
                            break;
                        case GNO_V90_OP_ADD:
                        case GNO_V90_OP_SUB:
                        case GNO_V90_OP_MAC:
                        case GNO_V90_OP_XOR:
                        case GNO_V90_OP_AND:
                        case GNO_V90_OP_OR:
                        case GNO_V90_OP_CMOV_LT:
                            if (src < GNO_V90_DIM && ((t >> src) & 1ULL)) t |= (1ULL << dst);
                            break;
                        default:
                            break;
                    }
                }
            }

            /* Terminator check: tainted branch ONLY matters if a successor can reach memory! */
            const GnoV90BlockDesc *b = &blocks[k];
            if ((b->term_kind == GNO_V90_TERM_BRANCH_BIT ||
                 b->term_kind == GNO_V90_TERM_BRANCH_LT ||
                 b->term_kind == GNO_V90_TERM_LOOP_DEC) &&
                b->cond_reg < GNO_V90_DIM &&
                ((t >> b->cond_reg) & 1ULL)) {
                uint8_t tt = (b->target_true < n_blocks)  ? can_reach_mem[b->target_true]  : 0u;
                uint8_t tf = (b->target_false < n_blocks) ? can_reach_mem[b->target_false] : 0u;
                if (tt || tf) tainted_addr_or_mem_br = 1u;
            }

            if (t != out_taint[k]) {
                out_taint[k] = t;
                changed = 1;
            }
            if (b->term_kind == GNO_V90_TERM_JUMP) {
                if (b->target_true < n_blocks && (in_taint[b->target_true] | t) != in_taint[b->target_true]) {
                    in_taint[b->target_true] |= t;
                    changed = 1;
                }
            } else if (b->term_kind == GNO_V90_TERM_BRANCH_BIT ||
                       b->term_kind == GNO_V90_TERM_BRANCH_LT ||
                       b->term_kind == GNO_V90_TERM_LOOP_DEC) {
                if (b->target_true < n_blocks && (in_taint[b->target_true] | t) != in_taint[b->target_true]) {
                    in_taint[b->target_true] |= t;
                    changed = 1;
                }
                if (b->target_false < n_blocks && (in_taint[b->target_false] | t) != in_taint[b->target_false]) {
                    in_taint[b->target_false] |= t;
                    changed = 1;
                }
            }
        }
        if (!changed || tainted_addr_or_mem_br) break;
    }
    return tainted_addr_or_mem_br;
}
