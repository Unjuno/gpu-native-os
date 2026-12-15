/*
 * GNO-V97-REG4SCC-DIRECTPOW-OS-IR (v9.7)
 *
 * SCC Compiler, Block-Diagonal WCC Matrix Algebra (Squaring + Composite Multiply),
 * and Register-Resident Zero-S_tmp Micro-Kernels (Fused 1-SCC, 2-SCC, 3-SCC, 4-SCC).
 *
 * All 5 modes (M0..M4) produce bit-for-bit identical persistent OS memory and
 * cumulative stream state XOR hashes in Z/2^64Z.
 */

#include "gno_v98_slimplan_tripbucket.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V98_HAS_AVX512 1u
#else
#define GNO_V98_HAS_AVX512 0u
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

static inline uint32_t popcnt32(uint32_t x) {
    return (uint32_t)__builtin_popcount(x);
}

static inline uint32_t clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) {
    if (hi < lo) return hi;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* =========================================================================
 * Zero-Alloc 64-Byte Union-Find Register-Graph WCC Cost Model
 * ========================================================================= */
static inline uint8_t uf64_find(uint8_t parent[GNO_V98_DIM], uint8_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static inline void uf64_union(uint8_t parent[GNO_V98_DIM], uint8_t a, uint8_t b) {
    uint8_t ra = uf64_find(parent, a);
    uint8_t rb = uf64_find(parent, b);
    if (ra != rb) {
        if (ra < rb) parent[rb] = ra;
        else         parent[ra] = rb;
    }
}

static inline int affine_op_reads_src(uint8_t op) {
    return (op == GNO_V98_OP_MOV || op == GNO_V98_OP_ADD || op == GNO_V98_OP_SUB ||
            op == GNO_V98_OP_MAC || op == GNO_V98_OP_SWAP);
}

static uint32_t compute_affine_run_wcc_cost(
    const GnoV98Instr *instrs, uint32_t start, uint32_t K, uint32_t *out_r_dirty
) {
    uint8_t parent[GNO_V98_DIM];
    for (uint32_t i = 0u; i < GNO_V98_DIM; i++) parent[i] = (uint8_t)i;
    uint64_t dirty = 0ULL;

    for (uint32_t i = 0u; i < K; i++) {
        const GnoV98Instr *ins = &instrs[start + i];
        uint32_t dst = ins->dst;
        uint32_t src = ins->src;
        if (dst >= GNO_V98_CONST_LANE) continue;
        dirty |= (1ULL << dst);
        if (ins->op == GNO_V98_OP_SWAP) {
            if (src < GNO_V98_CONST_LANE && src != dst) {
                dirty |= (1ULL << src);
                uf64_union(parent, (uint8_t)dst, (uint8_t)src);
            }
        } else if (affine_op_reads_src(ins->op)) {
            if (src < GNO_V98_CONST_LANE) {
                uf64_union(parent, (uint8_t)dst, (uint8_t)src);
            }
        }
    }

    uint8_t comp_dirty[GNO_V98_DIM];
    memset(comp_dirty, 0, sizeof(comp_dirty));
    uint64_t dm = dirty;
    uint32_t r_total = 0u;
    while (dm) {
        uint32_t r = (uint32_t)__builtin_ctzll(dm);
        dm &= dm - 1ULL;
        r_total++;
        uint8_t root = uf64_find(parent, (uint8_t)r);
        comp_dirty[root]++;
    }

    uint32_t wcc_cost = 0u;
    for (uint32_t i = 0u; i < GNO_V98_CONST_LANE; i++) {
        uint32_t rc = comp_dirty[i];
        if (rc > 0u) wcc_cost += rc * rc;
    }
    if (out_r_dirty) *out_r_dirty = r_total;
    return wcc_cost;
}

/* =========================================================================
 * Dense 64x64 Matrix in Z/2^64Z
 * ========================================================================= */
typedef struct {
    uint64_t a[GNO_V98_DIM][GNO_V98_DIM];
} Mat64;

static void mat64_identity(Mat64 *M) {
    memset(M, 0, sizeof(*M));
    for (uint32_t i = 0u; i < GNO_V98_DIM; i++) M->a[i][i] = 1ULL;
}

static inline int is_affine_op(uint8_t op) { return (op <= GNO_V98_OP_LOADI); }

static void mat64_apply_affine_instr(Mat64 *M, const GnoV98Instr *ins) {
    uint32_t dst = ins->dst;
    uint32_t src = ins->src;
    if (dst >= GNO_V98_CONST_LANE) return;
    switch (ins->op) {
        case GNO_V98_OP_MOV:
            if (src < GNO_V98_DIM) memcpy(M->a[dst], M->a[src], sizeof(M->a[dst]));
            break;
        case GNO_V98_OP_ADD:
            if (src < GNO_V98_DIM) for (uint32_t j = 0u; j < GNO_V98_DIM; j++) M->a[dst][j] += M->a[src][j];
            break;
        case GNO_V98_OP_SUB:
            if (src < GNO_V98_DIM) for (uint32_t j = 0u; j < GNO_V98_DIM; j++) M->a[dst][j] -= M->a[src][j];
            break;
        case GNO_V98_OP_ADDI:
            M->a[dst][GNO_V98_CONST_LANE] += ins->imm;
            break;
        case GNO_V98_OP_MULI:
            for (uint32_t j = 0u; j < GNO_V98_DIM; j++) M->a[dst][j] *= ins->imm;
            break;
        case GNO_V98_OP_MAC:
            if (src < GNO_V98_DIM) {
                uint64_t k = ins->imm;
                for (uint32_t j = 0u; j < GNO_V98_DIM; j++) M->a[dst][j] += k * M->a[src][j];
            }
            break;
        case GNO_V98_OP_SWAP:
            if (src < GNO_V98_CONST_LANE && src != dst) {
                for (uint32_t j = 0u; j < GNO_V98_DIM; j++) {
                    uint64_t t = M->a[dst][j]; M->a[dst][j] = M->a[src][j]; M->a[src][j] = t;
                }
            }
            break;
        case GNO_V98_OP_LOADI:
            memset(M->a[dst], 0, sizeof(M->a[dst]));
            M->a[dst][GNO_V98_CONST_LANE] = ins->imm;
            break;
        default: break;
    }
}

/* =========================================================================
 * Flat-Slab Active-Subspace Tarjan SCC Plan (Consumer-Before-Producer Order)
 * ========================================================================= */
typedef struct {
    uint8_t  n_out;
    uint8_t  n_in;
    uint16_t out_off;
    uint16_t in_off;
    uint16_t coeff_off;
} SccComp98;

typedef struct {
    uint32_t  n_comps;
    uint32_t  d_dirty;
    uint32_t  d_union_in;
    uint32_t  gather_amp_milli;
    uint8_t   union_in_regs[GNO_V98_DIM];
    uint8_t   union_out_regs[GNO_V98_DIM];
    uint8_t   reg_to_sub[GNO_V98_DIM];
    uint32_t  d_sub;
    uint8_t   out_reg_slab[GNO_V98_DIM];
    uint64_t  const_slab[GNO_V98_DIM];
    SccComp98 comps[GNO_V98_DIM];
    uint8_t  *in_reg_slab;
    uint64_t *coeff_slab;
} SccPlan98;

static void free_scc_plan(SccPlan98 *p) {
    if (!p) return;
    free(p->in_reg_slab);
    free(p->coeff_slab);
    p->in_reg_slab = NULL;
    p->coeff_slab = NULL;
    p->n_comps = 0u;
}

typedef struct {
    uint32_t n;
    uint64_t adj[GNO_V98_DIM];
    int32_t  index[GNO_V98_DIM];
    int32_t  lowlink[GNO_V98_DIM];
    uint8_t  on_stack[GNO_V98_DIM];
    uint32_t stack[GNO_V98_DIM];
    uint32_t sp;
    int32_t  cur_index;
    uint32_t n_sccs;
    uint8_t  scc_size[GNO_V98_DIM];
    uint8_t  scc_nodes[GNO_V98_DIM][GNO_V98_DIM];
} TarjanCtx98;

static void tarjan_dfs(TarjanCtx98 *t, uint32_t v) {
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

/*
 * Builds Tarjan SCC plan from M in consumer-before-producer order.
 * No later SCC ever reads a register written by an earlier SCC, making
 * size-1, size-2, size-3, and size-4 SCCs safe to execute directly in-place
 * with zero S_tmp writes and zero memcpy copy-back.
 */
static int build_scc_plan_from_mat64(const Mat64 *M, SccPlan98 *plan) {
    memset(plan, 0, sizeof(*plan));
    uint8_t dirty_nodes[GNO_V98_DIM];
    uint32_t d = 0u;

    for (uint32_t r = 0u; r < GNO_V98_CONST_LANE; r++) {
        int is_id = 1;
        for (uint32_t c = 0u; c < GNO_V98_DIM; c++) {
            uint64_t v = M->a[r][c];
            if ((c == r && v != 1ULL) || (c != r && v != 0ULL)) { is_id = 0; break; }
        }
        if (!is_id) dirty_nodes[d++] = (uint8_t)r;
    }
    plan->d_dirty = d;
    if (d == 0u) { plan->gather_amp_milli = 1000u; return 0; }

    TarjanCtx98 tj;
    memset(&tj, 0, sizeof(tj));
    tj.n = d;
    for (uint32_t i = 0u; i < d; i++) {
        tj.index[i] = -1;
        uint32_t r = dirty_nodes[i];
        uint64_t mask = 0ULL;
        for (uint32_t j = 0u; j < d; j++) {
            if (M->a[r][dirty_nodes[j]] != 0ULL) mask |= (1ULL << j);
        }
        tj.adj[i] = mask;
    }
    for (uint32_t i = 0u; i < d; i++) if (tj.index[i] == -1) tarjan_dfs(&tj, i);

    plan->n_comps = tj.n_sccs;
    uint64_t union_in_mask = 0ULL;
    uint64_t union_out_mask = 0ULL;
    uint64_t comp_in_masks[GNO_V98_DIM];
    uint32_t sum_in = 0u;
    uint32_t sum_coeff = 0u;
    uint32_t out_cursor = 0u;

    for (uint32_t c = 0u; c < tj.n_sccs; c++) {
        uint32_t src_cid = tj.n_sccs - 1u - c;
        SccComp98 *comp = &plan->comps[c];
        uint8_t n_out = tj.scc_size[src_cid];
        comp->n_out = n_out;
        comp->out_off = (uint16_t)out_cursor;
        uint64_t cim = 0ULL;
        for (uint32_t i = 0u; i < n_out; i++) {
            uint8_t r = dirty_nodes[tj.scc_nodes[src_cid][i]];
            plan->out_reg_slab[out_cursor] = r;
            plan->const_slab[out_cursor] = M->a[r][GNO_V98_CONST_LANE];
            out_cursor++;
            union_out_mask |= (1ULL << r);
            for (uint32_t col = 0u; col < GNO_V98_CONST_LANE; col++) {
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

    for (uint32_t c = 0u; c < tj.n_sccs; c++) {
        const SccComp98 *comp = &plan->comps[c];
        uint8_t *in_regs = plan->in_reg_slab + comp->in_off;
        uint64_t m = comp_in_masks[c];
        uint32_t j = 0u;
        while (m) { uint32_t col = (uint32_t)__builtin_ctzll(m); m &= m - 1ULL; in_regs[j++] = (uint8_t)col; }
        uint64_t *coeffs = plan->coeff_slab + comp->coeff_off;
        for (uint32_t i = 0u; i < comp->n_out; i++) {
            uint8_t r = plan->out_reg_slab[comp->out_off + i];
            for (uint32_t jj = 0u; jj < comp->n_in; jj++) coeffs[i * comp->n_in + jj] = M->a[r][in_regs[jj]];
        }
    }

    uint32_t u_in = 0u;
    uint64_t mi = union_in_mask;
    while (mi) { uint32_t r = (uint32_t)__builtin_ctzll(mi); mi &= mi - 1ULL; plan->union_in_regs[u_in++] = (uint8_t)r; }
    plan->d_union_in = u_in;

    uint32_t u_out = 0u;
    uint64_t mo = union_out_mask;
    while (mo) { uint32_t r = (uint32_t)__builtin_ctzll(mo); mo &= mo - 1ULL; plan->union_out_regs[u_out++] = (uint8_t)r; }

    memset(plan->reg_to_sub, 0xFF, sizeof(plan->reg_to_sub));
    uint32_t d_sub = 0u;
    uint64_t mu = union_in_mask | union_out_mask;
    while (mu) {
        uint32_t r = (uint32_t)__builtin_ctzll(mu);
        mu &= mu - 1ULL;
        plan->reg_to_sub[r] = (uint8_t)d_sub++;
    }
    plan->d_sub = d_sub;
    plan->gather_amp_milli = (u_in > 0u) ? ((sum_in * 1000u) / u_in) : 1000u;
    return 0;
}

static void compact_square_mat64(const Mat64 *A, Mat64 *Out, const uint8_t *act_regs, uint32_t d_act) {
    mat64_identity(Out);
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
            orow[GNO_V98_CONST_LANE] += ark * bk[GNO_V98_CONST_LANE];
        }
        orow[GNO_V98_CONST_LANE] += A->a[r][GNO_V98_CONST_LANE];
    }
}

/* =========================================================================
 * Block-Diagonal WCC Dyadic Cycle Exponentiation & Composite Multiply
 * ========================================================================= */
typedef struct {
    uint32_t n_wcc;
    uint8_t  comp_size[GNO_V98_DIM];
    uint8_t  comp_regs[GNO_V98_DIM][GNO_V98_DIM];
    uint64_t macs_per_square;
} WccCyclePartition98;

static void build_wcc_cycle_partition(
    const Mat64 *M, const uint8_t *act_regs, uint32_t d_act, WccCyclePartition98 *part
) {
    memset(part, 0, sizeof(*part));
    if (d_act == 0u) return;

    uint8_t parent[GNO_V98_DIM];
    for (uint32_t i = 0u; i < GNO_V98_DIM; i++) parent[i] = (uint8_t)i;

    for (uint32_t ii = 0u; ii < d_act; ii++) {
        uint32_t r = act_regs[ii];
        for (uint32_t jj = 0u; jj < d_act; jj++) {
            uint32_t c = act_regs[jj];
            if (r != c && M->a[r][c] != 0ULL) {
                uf64_union(parent, (uint8_t)r, (uint8_t)c);
            }
        }
    }

    uint8_t root_to_cid[GNO_V98_DIM];
    memset(root_to_cid, 0xFF, sizeof(root_to_cid));
    uint32_t n_wcc = 0u;
    for (uint32_t ii = 0u; ii < d_act; ii++) {
        uint8_t r = act_regs[ii];
        uint8_t root = uf64_find(parent, r);
        uint8_t cid = root_to_cid[root];
        if (cid == 0xFFu) {
            cid = (uint8_t)n_wcc++;
            root_to_cid[root] = cid;
        }
        part->comp_regs[cid][part->comp_size[cid]++] = r;
    }
    part->n_wcc = n_wcc;

    uint64_t macs = 0ULL;
    for (uint32_t c = 0u; c < n_wcc; c++) {
        uint64_t dc = (uint64_t)part->comp_size[c];
        macs += dc * dc * (dc + 1ULL);
    }
    part->macs_per_square = macs;
}

static void wcc_mul_mat64(const Mat64 *A, const Mat64 *B, Mat64 *Out, const WccCyclePartition98 *part) {
    mat64_identity(Out);
    for (uint32_t c = 0u; c < part->n_wcc; c++) {
        uint32_t dc = part->comp_size[c];
        const uint8_t *regs = part->comp_regs[c];
        for (uint32_t ii = 0u; ii < dc; ii++) {
            uint32_t r = regs[ii];
            uint64_t *orow = Out->a[r];
            orow[r] = 0ULL;
            for (uint32_t kk = 0u; kk < dc; kk++) {
                uint32_t k = regs[kk];
                uint64_t ark = A->a[r][k];
                if (ark == 0ULL) continue;
                const uint64_t *bk = B->a[k];
                for (uint32_t jj = 0u; jj < dc; jj++) {
                    uint32_t col = regs[jj];
                    orow[col] += ark * bk[col];
                }
                orow[GNO_V98_CONST_LANE] += ark * bk[GNO_V98_CONST_LANE];
            }
            orow[GNO_V98_CONST_LANE] += A->a[r][GNO_V98_CONST_LANE];
        }
    }
}

static void wcc_square_mat64(const Mat64 *A, Mat64 *Out, const WccCyclePartition98 *part) {
    wcc_mul_mat64(A, A, Out, part);
}

/* =========================================================================
 * Vectorized Row Operations (AVX-512DQ with Portable Scalar Fallback)
 * ========================================================================= */
static inline void vec_set_u64(uint64_t *dst, uint64_t val, uint32_t n) {
    uint32_t i = 0u;
#if GNO_V98_HAS_AVX512
    __m512i vv = _mm512_set1_epi64((long long)val);
    for (; i + 8u <= n; i += 8u) {
        _mm512_storeu_si512((void *)(dst + i), vv);
    }
#endif
    for (; i < n; i++) dst[i] = val;
}

static inline void vec_addi_u64(uint64_t *dst, uint64_t cst, uint32_t n) {
    uint32_t i = 0u;
#if GNO_V98_HAS_AVX512
    __m512i vc = _mm512_set1_epi64((long long)cst);
    for (; i + 8u <= n; i += 8u) {
        __m512i vd = _mm512_loadu_si512((const void *)(dst + i));
        _mm512_storeu_si512((void *)(dst + i), _mm512_add_epi64(vd, vc));
    }
#endif
    for (; i < n; i++) dst[i] += cst;
}

static inline void vec_muli_addi_u64(uint64_t *dst, uint64_t coeff, uint64_t cst, uint32_t n) {
    uint32_t i = 0u;
#if GNO_V98_HAS_AVX512
    __m512i vk = _mm512_set1_epi64((long long)coeff);
    __m512i vc = _mm512_set1_epi64((long long)cst);
    for (; i + 8u <= n; i += 8u) {
        __m512i vd = _mm512_loadu_si512((const void *)(dst + i));
        _mm512_storeu_si512((void *)(dst + i), _mm512_add_epi64(_mm512_mullo_epi64(vk, vd), vc));
    }
#endif
    for (; i < n; i++) dst[i] = coeff * dst[i] + cst;
}

static inline void vec_fmadd_u64(uint64_t *acc, const uint64_t *src, uint64_t coeff, uint32_t n) {
    uint32_t i = 0u;
#if GNO_V98_HAS_AVX512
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
    if (coeff == 1ULL) { for (; i < n; i++) acc[i] += src[i]; }
    else               { for (; i < n; i++) acc[i] += coeff * src[i]; }
}

static inline void vec_scale_u64(uint64_t *dst, const uint64_t *src, uint64_t coeff, uint32_t n) {
    uint32_t i = 0u;
#if GNO_V98_HAS_AVX512
    __m512i vk = _mm512_set1_epi64((long long)coeff);
    for (; i + 8u <= n; i += 8u) {
        __m512i vs = _mm512_loadu_si512((const void *)(src + i));
        _mm512_storeu_si512((void *)(dst + i), _mm512_mullo_epi64(vk, vs));
    }
#endif
    for (; i < n; i++) dst[i] = coeff * src[i];
}

/* =========================================================================
 * Innovation A (v9.7): Fused Single-Pass 1-SCC + Register-Resident 2/3/4-SCC
 * ========================================================================= */
static inline void apply_1scc_fused_inplace(
    uint64_t *dst,
    uint64_t cst,
    uint64_t c_self,
    const uint64_t * const *ext_ptrs,
    const uint64_t *ext_c,
    uint32_t n_ext,
    uint32_t n
) {
    uint32_t p = 0u;
#if GNO_V98_HAS_AVX512
    __m512i vcst = _mm512_set1_epi64((long long)cst);
    __m512i vself = _mm512_set1_epi64((long long)c_self);
    __m512i vext[GNO_V98_DIM];
    for (uint32_t j = 0u; j < n_ext; j++) {
        vext[j] = _mm512_set1_epi64((long long)ext_c[j]);
    }
    for (; p + 8u <= n; p += 8u) {
        __m512i acc = vcst;
        if (c_self != 0ULL) {
            __m512i vs = _mm512_loadu_si512((const void *)(dst + p));
            if (c_self == 1ULL) acc = _mm512_add_epi64(acc, vs);
            else                acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vself, vs));
        }
        for (uint32_t j = 0u; j < n_ext; j++) {
            __m512i vx = _mm512_loadu_si512((const void *)(ext_ptrs[j] + p));
            if (ext_c[j] == 1ULL) acc = _mm512_add_epi64(acc, vx);
            else                  acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vext[j], vx));
        }
        _mm512_storeu_si512((void *)(dst + p), acc);
    }
#endif
    for (; p < n; p++) {
        uint64_t acc = cst;
        if (c_self != 0ULL) acc += c_self * dst[p];
        for (uint32_t j = 0u; j < n_ext; j++) acc += ext_c[j] * ext_ptrs[j][p];
        dst[p] = acc;
    }
}

static inline void apply_2scc_inplace(
    uint64_t *row0, uint64_t *row1,
    uint64_t cst0, uint64_t cst1,
    uint64_t c00, uint64_t c01, uint64_t c10, uint64_t c11,
    const uint64_t * const *ext_ptrs, const uint64_t *ext_c0, const uint64_t *ext_c1,
    uint32_t n_ext, uint32_t n
) {
    uint32_t p = 0u;
#if GNO_V98_HAS_AVX512
    __m512i vcst0 = _mm512_set1_epi64((long long)cst0);
    __m512i vcst1 = _mm512_set1_epi64((long long)cst1);
    __m512i vc00  = _mm512_set1_epi64((long long)c00);
    __m512i vc01  = _mm512_set1_epi64((long long)c01);
    __m512i vc10  = _mm512_set1_epi64((long long)c10);
    __m512i vc11  = _mm512_set1_epi64((long long)c11);
    __m512i vext0[GNO_V98_DIM];
    __m512i vext1[GNO_V98_DIM];
    for (uint32_t j = 0u; j < n_ext; j++) {
        vext0[j] = _mm512_set1_epi64((long long)ext_c0[j]);
        vext1[j] = _mm512_set1_epi64((long long)ext_c1[j]);
    }
    for (; p + 8u <= n; p += 8u) {
        __m512i v0 = _mm512_loadu_si512((const void *)(row0 + p));
        __m512i v1 = _mm512_loadu_si512((const void *)(row1 + p));
        __m512i acc0 = vcst0;
        __m512i acc1 = vcst1;
        if (c00 == 1ULL)      acc0 = _mm512_add_epi64(acc0, v0);
        else if (c00 != 0ULL) acc0 = _mm512_add_epi64(acc0, _mm512_mullo_epi64(vc00, v0));
        if (c01 == 1ULL)      acc0 = _mm512_add_epi64(acc0, v1);
        else if (c01 != 0ULL) acc0 = _mm512_add_epi64(acc0, _mm512_mullo_epi64(vc01, v1));
        if (c10 == 1ULL)      acc1 = _mm512_add_epi64(acc1, v0);
        else if (c10 != 0ULL) acc1 = _mm512_add_epi64(acc1, _mm512_mullo_epi64(vc10, v0));
        if (c11 == 1ULL)      acc1 = _mm512_add_epi64(acc1, v1);
        else if (c11 != 0ULL) acc1 = _mm512_add_epi64(acc1, _mm512_mullo_epi64(vc11, v1));
        for (uint32_t j = 0u; j < n_ext; j++) {
            __m512i vx = _mm512_loadu_si512((const void *)(ext_ptrs[j] + p));
            uint64_t k0 = ext_c0[j];
            uint64_t k1 = ext_c1[j];
            if (k0 == 1ULL)      acc0 = _mm512_add_epi64(acc0, vx);
            else if (k0 != 0ULL) acc0 = _mm512_add_epi64(acc0, _mm512_mullo_epi64(vext0[j], vx));
            if (k1 == 1ULL)      acc1 = _mm512_add_epi64(acc1, vx);
            else if (k1 != 0ULL) acc1 = _mm512_add_epi64(acc1, _mm512_mullo_epi64(vext1[j], vx));
        }
        _mm512_storeu_si512((void *)(row0 + p), acc0);
        _mm512_storeu_si512((void *)(row1 + p), acc1);
    }
#endif
    for (; p < n; p++) {
        uint64_t t0 = row0[p], t1 = row1[p];
        uint64_t acc0 = cst0 + c00 * t0 + c01 * t1;
        uint64_t acc1 = cst1 + c10 * t0 + c11 * t1;
        for (uint32_t j = 0u; j < n_ext; j++) {
            uint64_t vx = ext_ptrs[j][p];
            acc0 += ext_c0[j] * vx;
            acc1 += ext_c1[j] * vx;
        }
        row0[p] = acc0;
        row1[p] = acc1;
    }
}

static inline void apply_3scc_inplace(
    uint64_t *rows[3],
    const uint64_t cst[3],
    const uint64_t C[3][3],
    const uint64_t * const *ext_ptrs,
    const uint64_t ext_c[3][GNO_V98_DIM],
    uint32_t n_ext,
    uint32_t n
) {
    uint32_t p = 0u;
#if GNO_V98_HAS_AVX512
    __m512i vcst[3];
    __m512i vC[3][3];
    for (uint32_t i = 0u; i < 3u; i++) {
        vcst[i] = _mm512_set1_epi64((long long)cst[i]);
        for (uint32_t k = 0u; k < 3u; k++) vC[i][k] = _mm512_set1_epi64((long long)C[i][k]);
    }
    for (; p + 8u <= n; p += 8u) {
        __m512i v0 = _mm512_loadu_si512((const void *)(rows[0] + p));
        __m512i v1 = _mm512_loadu_si512((const void *)(rows[1] + p));
        __m512i v2 = _mm512_loadu_si512((const void *)(rows[2] + p));
        __m512i a0 = vcst[0], a1 = vcst[1], a2 = vcst[2];
        if (C[0][0] == 1ULL) a0 = _mm512_add_epi64(a0, v0); else if (C[0][0]) a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(vC[0][0], v0));
        if (C[0][1] == 1ULL) a0 = _mm512_add_epi64(a0, v1); else if (C[0][1]) a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(vC[0][1], v1));
        if (C[0][2] == 1ULL) a0 = _mm512_add_epi64(a0, v2); else if (C[0][2]) a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(vC[0][2], v2));
        if (C[1][0] == 1ULL) a1 = _mm512_add_epi64(a1, v0); else if (C[1][0]) a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(vC[1][0], v0));
        if (C[1][1] == 1ULL) a1 = _mm512_add_epi64(a1, v1); else if (C[1][1]) a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(vC[1][1], v1));
        if (C[1][2] == 1ULL) a1 = _mm512_add_epi64(a1, v2); else if (C[1][2]) a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(vC[1][2], v2));
        if (C[2][0] == 1ULL) a2 = _mm512_add_epi64(a2, v0); else if (C[2][0]) a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(vC[2][0], v0));
        if (C[2][1] == 1ULL) a2 = _mm512_add_epi64(a2, v1); else if (C[2][1]) a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(vC[2][1], v1));
        if (C[2][2] == 1ULL) a2 = _mm512_add_epi64(a2, v2); else if (C[2][2]) a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(vC[2][2], v2));
        for (uint32_t j = 0u; j < n_ext; j++) {
            __m512i vx = _mm512_loadu_si512((const void *)(ext_ptrs[j] + p));
            uint64_t k0 = ext_c[0][j], k1 = ext_c[1][j], k2 = ext_c[2][j];
            if (k0 == 1ULL) a0 = _mm512_add_epi64(a0, vx); else if (k0) a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(_mm512_set1_epi64((long long)k0), vx));
            if (k1 == 1ULL) a1 = _mm512_add_epi64(a1, vx); else if (k1) a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(_mm512_set1_epi64((long long)k1), vx));
            if (k2 == 1ULL) a2 = _mm512_add_epi64(a2, vx); else if (k2) a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(_mm512_set1_epi64((long long)k2), vx));
        }
        _mm512_storeu_si512((void *)(rows[0] + p), a0);
        _mm512_storeu_si512((void *)(rows[1] + p), a1);
        _mm512_storeu_si512((void *)(rows[2] + p), a2);
    }
#endif
    for (; p < n; p++) {
        uint64_t t0 = rows[0][p], t1 = rows[1][p], t2 = rows[2][p];
        uint64_t a0 = cst[0] + C[0][0] * t0 + C[0][1] * t1 + C[0][2] * t2;
        uint64_t a1 = cst[1] + C[1][0] * t0 + C[1][1] * t1 + C[1][2] * t2;
        uint64_t a2 = cst[2] + C[2][0] * t0 + C[2][1] * t1 + C[2][2] * t2;
        for (uint32_t j = 0u; j < n_ext; j++) {
            uint64_t vx = ext_ptrs[j][p];
            a0 += ext_c[0][j] * vx;
            a1 += ext_c[1][j] * vx;
            a2 += ext_c[2][j] * vx;
        }
        rows[0][p] = a0;
        rows[1][p] = a1;
        rows[2][p] = a2;
    }
}

static inline void apply_4scc_inplace(
    uint64_t *rows[4],
    const uint64_t cst[4],
    const uint64_t C[4][4],
    const uint64_t * const *ext_ptrs,
    const uint64_t ext_c[4][GNO_V98_DIM],
    uint32_t n_ext,
    uint32_t n
) {
    uint32_t p = 0u;
#if GNO_V98_HAS_AVX512
    __m512i vcst[4];
    __m512i vC[4][4];
    for (uint32_t i = 0u; i < 4u; i++) {
        vcst[i] = _mm512_set1_epi64((long long)cst[i]);
        for (uint32_t k = 0u; k < 4u; k++) vC[i][k] = _mm512_set1_epi64((long long)C[i][k]);
    }
    for (; p + 8u <= n; p += 8u) {
        __m512i v[4];
        v[0] = _mm512_loadu_si512((const void *)(rows[0] + p));
        v[1] = _mm512_loadu_si512((const void *)(rows[1] + p));
        v[2] = _mm512_loadu_si512((const void *)(rows[2] + p));
        v[3] = _mm512_loadu_si512((const void *)(rows[3] + p));
        __m512i a[4] = { vcst[0], vcst[1], vcst[2], vcst[3] };
        for (uint32_t i = 0u; i < 4u; i++) {
            for (uint32_t k = 0u; k < 4u; k++) {
                uint64_t c = C[i][k];
                if (c == 1ULL)      a[i] = _mm512_add_epi64(a[i], v[k]);
                else if (c != 0ULL) a[i] = _mm512_add_epi64(a[i], _mm512_mullo_epi64(vC[i][k], v[k]));
            }
        }
        for (uint32_t j = 0u; j < n_ext; j++) {
            __m512i vx = _mm512_loadu_si512((const void *)(ext_ptrs[j] + p));
            for (uint32_t i = 0u; i < 4u; i++) {
                uint64_t k = ext_c[i][j];
                if (k == 1ULL)      a[i] = _mm512_add_epi64(a[i], vx);
                else if (k != 0ULL) a[i] = _mm512_add_epi64(a[i], _mm512_mullo_epi64(_mm512_set1_epi64((long long)k), vx));
            }
        }
        _mm512_storeu_si512((void *)(rows[0] + p), a[0]);
        _mm512_storeu_si512((void *)(rows[1] + p), a[1]);
        _mm512_storeu_si512((void *)(rows[2] + p), a[2]);
        _mm512_storeu_si512((void *)(rows[3] + p), a[3]);
    }
#endif
    for (; p < n; p++) {
        uint64_t t[4] = { rows[0][p], rows[1][p], rows[2][p], rows[3][p] };
        uint64_t a[4];
        for (uint32_t i = 0u; i < 4u; i++) {
            a[i] = cst[i] + C[i][0] * t[0] + C[i][1] * t[1] + C[i][2] * t[2] + C[i][3] * t[3];
        }
        for (uint32_t j = 0u; j < n_ext; j++) {
            uint64_t vx = ext_ptrs[j][p];
            a[0] += ext_c[0][j] * vx;
            a[1] += ext_c[1][j] * vx;
            a[2] += ext_c[2][j] * vx;
            a[3] += ext_c[3][j] * vx;
        }
        rows[0][p] = a[0];
        rows[1][p] = a[1];
        rows[2][p] = a[2];
        rows[3][p] = a[3];
    }
}

/* =========================================================================
 * Unified In-Place Contiguous / Staged SCC Dispatcher (1/2/3/4-SCC + >=5-SCC)
 * ========================================================================= */
static void apply_scc_core_dense(
    const SccPlan98 *plan, uint64_t *base_S, uint64_t *base_tmp, uint32_t W,
    int use_sub_map,
    int use_inplace_1scc, int use_inplace_2scc, int use_reg4scc,
    uint64_t *scc_inplace_1reg_ops, uint64_t *scc_inplace_1reg_fused_ops,
    uint64_t *scc_inplace_2reg_ops, uint64_t *scc_inplace_3reg_ops,
    uint64_t *scc_inplace_4reg_ops, uint64_t *scc_tmp_copyback_saved
) {
    for (uint32_t c = 0u; c < plan->n_comps; c++) {
        const SccComp98 *comp = &plan->comps[c];
        uint32_t n_out = comp->n_out, n_in = comp->n_in;
        const uint8_t  *out_regs = plan->out_reg_slab + comp->out_off;
        const uint64_t *consts   = plan->const_slab   + comp->out_off;
        const uint8_t  *in_regs  = plan->in_reg_slab  + comp->in_off;
        const uint64_t *coeffs   = plan->coeff_slab   + comp->coeff_off;

        if (use_inplace_1scc && n_out == 1u) {
            uint8_t r = out_regs[0];
            uint32_t r_slot = use_sub_map ? plan->reg_to_sub[r] : (uint32_t)r;
            uint64_t cst = consts[0];
            uint64_t *dst = base_S + (size_t)r_slot * W;
            uint64_t c_rr = 0ULL;
            uint32_t self_j = n_in;
            const uint64_t *ext_ptrs[GNO_V98_DIM];
            uint64_t ext_c[GNO_V98_DIM];
            uint32_t n_ext = 0u;
            for (uint32_t j = 0u; j < n_in; j++) {
                if (in_regs[j] == r) {
                    c_rr = coeffs[j];
                    self_j = j;
                } else if (coeffs[j] != 0ULL) {
                    uint32_t islot = use_sub_map ? plan->reg_to_sub[in_regs[j]] : (uint32_t)in_regs[j];
                    ext_ptrs[n_ext] = base_S + (size_t)islot * W;
                    ext_c[n_ext] = coeffs[j];
                    n_ext++;
                }
            }
            if (use_reg4scc && n_ext >= 2u) {
                apply_1scc_fused_inplace(dst, cst, c_rr, ext_ptrs, ext_c, n_ext, W);
                if (scc_inplace_1reg_fused_ops) (*scc_inplace_1reg_fused_ops)++;
            } else if (c_rr == 0ULL) {
                int initialized = 0;
                if (cst != 0ULL) { vec_set_u64(dst, cst, W); initialized = 1; }
                for (uint32_t j = 0u; j < n_ext; j++) {
                    if (!initialized) {
                        if (ext_c[j] == 1ULL) memcpy(dst, ext_ptrs[j], (size_t)W * sizeof(uint64_t));
                        else                  vec_scale_u64(dst, ext_ptrs[j], ext_c[j], W);
                        initialized = 1;
                    } else {
                        vec_fmadd_u64(dst, ext_ptrs[j], ext_c[j], W);
                    }
                }
                if (!initialized) memset(dst, 0, (size_t)W * sizeof(uint64_t));
            } else if (c_rr == 1ULL) {
                if (cst != 0ULL) vec_addi_u64(dst, cst, W);
                for (uint32_t j = 0u; j < n_ext; j++) vec_fmadd_u64(dst, ext_ptrs[j], ext_c[j], W);
            } else {
                if (cst != 0ULL) vec_muli_addi_u64(dst, c_rr, cst, W);
                else             vec_scale_u64(dst, dst, c_rr, W);
                for (uint32_t j = 0u; j < n_ext; j++) vec_fmadd_u64(dst, ext_ptrs[j], ext_c[j], W);
            }
            (void)self_j;
            if (scc_inplace_1reg_ops) (*scc_inplace_1reg_ops)++;
            if (scc_tmp_copyback_saved) (*scc_tmp_copyback_saved) += (uint64_t)W;
            continue;
        }

        if (use_inplace_2scc && n_out == 2u) {
            uint8_t r0 = out_regs[0], r1 = out_regs[1];
            const uint64_t *crow0 = coeffs, *crow1 = coeffs + n_in;
            uint64_t c00 = 0ULL, c01 = 0ULL, c10 = 0ULL, c11 = 0ULL;
            const uint64_t *ext_ptrs[GNO_V98_DIM];
            uint64_t ext_c0[GNO_V98_DIM], ext_c1[GNO_V98_DIM];
            uint32_t n_ext = 0u;
            for (uint32_t j = 0u; j < n_in; j++) {
                uint8_t ir = in_regs[j];
                uint64_t a0 = crow0[j], a1 = crow1[j];
                if (ir == r0)      { c00 = a0; c10 = a1; }
                else if (ir == r1) { c01 = a0; c11 = a1; }
                else if (a0 != 0ULL || a1 != 0ULL) {
                    uint32_t islot = use_sub_map ? plan->reg_to_sub[ir] : (uint32_t)ir;
                    ext_ptrs[n_ext] = base_S + (size_t)islot * W;
                    ext_c0[n_ext] = a0; ext_c1[n_ext] = a1;
                    n_ext++;
                }
            }
            uint32_t s0 = use_sub_map ? plan->reg_to_sub[r0] : (uint32_t)r0;
            uint32_t s1 = use_sub_map ? plan->reg_to_sub[r1] : (uint32_t)r1;
            apply_2scc_inplace(
                base_S + (size_t)s0 * W, base_S + (size_t)s1 * W,
                consts[0], consts[1], c00, c01, c10, c11,
                ext_ptrs, ext_c0, ext_c1, n_ext, W
            );
            if (scc_inplace_2reg_ops) (*scc_inplace_2reg_ops)++;
            if (scc_tmp_copyback_saved) (*scc_tmp_copyback_saved) += 2ULL * (uint64_t)W;
            continue;
        }

        if (use_reg4scc && n_out == 3u) {
            uint64_t *rows[3];
            uint64_t C[3][3];
            memset(C, 0, sizeof(C));
            const uint64_t *ext_ptrs[GNO_V98_DIM];
            uint64_t ext_c[3][GNO_V98_DIM];
            uint32_t n_ext = 0u;
            for (uint32_t i = 0u; i < 3u; i++) {
                uint32_t sl = use_sub_map ? plan->reg_to_sub[out_regs[i]] : (uint32_t)out_regs[i];
                rows[i] = base_S + (size_t)sl * W;
            }
            for (uint32_t j = 0u; j < n_in; j++) {
                uint8_t ir = in_regs[j];
                uint64_t a0 = coeffs[j], a1 = coeffs[n_in + j], a2 = coeffs[2u * n_in + j];
                if (ir == out_regs[0])      { C[0][0] = a0; C[1][0] = a1; C[2][0] = a2; }
                else if (ir == out_regs[1]) { C[0][1] = a0; C[1][1] = a1; C[2][1] = a2; }
                else if (ir == out_regs[2]) { C[0][2] = a0; C[1][2] = a1; C[2][2] = a2; }
                else if (a0 || a1 || a2) {
                    uint32_t islot = use_sub_map ? plan->reg_to_sub[ir] : (uint32_t)ir;
                    ext_ptrs[n_ext] = base_S + (size_t)islot * W;
                    ext_c[0][n_ext] = a0; ext_c[1][n_ext] = a1; ext_c[2][n_ext] = a2;
                    n_ext++;
                }
            }
            apply_3scc_inplace(rows, consts, C, ext_ptrs, ext_c, n_ext, W);
            if (scc_inplace_3reg_ops) (*scc_inplace_3reg_ops)++;
            if (scc_tmp_copyback_saved) (*scc_tmp_copyback_saved) += 3ULL * (uint64_t)W;
            continue;
        }

        if (use_reg4scc && n_out == 4u) {
            uint64_t *rows[4];
            uint64_t C[4][4];
            memset(C, 0, sizeof(C));
            const uint64_t *ext_ptrs[GNO_V98_DIM];
            uint64_t ext_c[4][GNO_V98_DIM];
            uint32_t n_ext = 0u;
            for (uint32_t i = 0u; i < 4u; i++) {
                uint32_t sl = use_sub_map ? plan->reg_to_sub[out_regs[i]] : (uint32_t)out_regs[i];
                rows[i] = base_S + (size_t)sl * W;
            }
            for (uint32_t j = 0u; j < n_in; j++) {
                uint8_t ir = in_regs[j];
                uint64_t a0 = coeffs[j], a1 = coeffs[n_in + j], a2 = coeffs[2u * n_in + j], a3 = coeffs[3u * n_in + j];
                if (ir == out_regs[0])      { C[0][0] = a0; C[1][0] = a1; C[2][0] = a2; C[3][0] = a3; }
                else if (ir == out_regs[1]) { C[0][1] = a0; C[1][1] = a1; C[2][1] = a2; C[3][1] = a3; }
                else if (ir == out_regs[2]) { C[0][2] = a0; C[1][2] = a1; C[2][2] = a2; C[3][2] = a3; }
                else if (ir == out_regs[3]) { C[0][3] = a0; C[1][3] = a1; C[2][3] = a2; C[3][3] = a3; }
                else if (a0 || a1 || a2 || a3) {
                    uint32_t islot = use_sub_map ? plan->reg_to_sub[ir] : (uint32_t)ir;
                    ext_ptrs[n_ext] = base_S + (size_t)islot * W;
                    ext_c[0][n_ext] = a0; ext_c[1][n_ext] = a1; ext_c[2][n_ext] = a2; ext_c[3][n_ext] = a3;
                    n_ext++;
                }
            }
            apply_4scc_inplace(rows, consts, C, ext_ptrs, ext_c, n_ext, W);
            if (scc_inplace_4reg_ops) (*scc_inplace_4reg_ops)++;
            if (scc_tmp_copyback_saved) (*scc_tmp_copyback_saved) += 4ULL * (uint64_t)W;
            continue;
        }

        /* Size >= 5 cyclic SCC (or legacy non-inplace mode): stage outputs in tmp, then copy back */
        for (uint32_t i = 0u; i < n_out; i++) {
            uint64_t *dst = base_tmp + (size_t)i * W;
            uint64_t cst = consts[i];
            int first = 1;
            if (cst != 0ULL) { vec_set_u64(dst, cst, W); first = 0; }
            const uint64_t *crow = coeffs + (size_t)i * n_in;
            for (uint32_t j = 0u; j < n_in; j++) {
                uint64_t v = crow[j];
                if (v == 0ULL) continue;
                uint32_t islot = use_sub_map ? plan->reg_to_sub[in_regs[j]] : (uint32_t)in_regs[j];
                const uint64_t *src = base_S + (size_t)islot * W;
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
            uint32_t oslot = use_sub_map ? plan->reg_to_sub[out_regs[i]] : (uint32_t)out_regs[i];
            memcpy(base_S + (size_t)oslot * W, base_tmp + (size_t)i * W, (size_t)W * sizeof(uint64_t));
        }
    }
}

static void apply_scc_contiguous(
    const SccPlan98 *plan, uint64_t *S, uint64_t *S_tmp, uint32_t W,
    int use_inplace_1scc, int use_inplace_2scc, int use_reg4scc,
    uint64_t *scc_inplace_1reg_ops, uint64_t *scc_inplace_1reg_fused_ops,
    uint64_t *scc_inplace_2reg_ops, uint64_t *scc_inplace_3reg_ops,
    uint64_t *scc_inplace_4reg_ops, uint64_t *scc_tmp_copyback_saved
) {
    apply_scc_core_dense(
        plan, S, S_tmp, W, 0,
        use_inplace_1scc, use_inplace_2scc, use_reg4scc,
        scc_inplace_1reg_ops, scc_inplace_1reg_fused_ops,
        scc_inplace_2reg_ops, scc_inplace_3reg_ops,
        scc_inplace_4reg_ops, scc_tmp_copyback_saved
    );
}

static void apply_scc_indexed_fused(const SccPlan98 *plan, uint64_t *S, uint32_t stride_W, const uint32_t *idx, uint32_t act_W) {
    for (uint32_t c = 0u; c < plan->n_comps; c++) {
        const SccComp98 *comp = &plan->comps[c];
        uint32_t n_out = comp->n_out, n_in = comp->n_in;
        const uint8_t  *out_regs = plan->out_reg_slab + comp->out_off;
        const uint64_t *consts   = plan->const_slab   + comp->out_off;
        const uint8_t  *in_regs  = plan->in_reg_slab  + comp->in_off;
        const uint64_t *coeffs   = plan->coeff_slab   + comp->coeff_off;
        uint32_t p = 0u;
#if GNO_V98_HAS_AVX512
        __m512i v_in_buf[GNO_V98_DIM];
        __m512i v_out_buf[GNO_V98_DIM];
        for (; p + 8u <= act_W; p += 8u) {
            __m256i vidx = _mm256_loadu_si256((const __m256i *)(idx + p));
            for (uint32_t j = 0u; j < n_in; j++) {
                v_in_buf[j] = _mm512_i32gather_epi64(vidx, (const void *)(S + (size_t)in_regs[j] * stride_W), 8);
            }
            for (uint32_t i = 0u; i < n_out; i++) {
                __m512i acc = _mm512_set1_epi64((long long)consts[i]);
                const uint64_t *crow = coeffs + (size_t)i * n_in;
                for (uint32_t j = 0u; j < n_in; j++) {
                    uint64_t v = crow[j];
                    if (v == 0ULL) continue;
                    if (v == 1ULL) acc = _mm512_add_epi64(acc, v_in_buf[j]);
                    else           acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(_mm512_set1_epi64((long long)v), v_in_buf[j]));
                }
                v_out_buf[i] = acc;
            }
            for (uint32_t i = 0u; i < n_out; i++) {
                _mm512_i32scatter_epi64((void *)(S + (size_t)out_regs[i] * stride_W), vidx, v_out_buf[i], 8);
            }
        }
#endif
        uint64_t s_in_buf[GNO_V98_DIM], s_out_buf[GNO_V98_DIM];
        for (; p < act_W; p++) {
            uint32_t lane = idx[p];
            for (uint32_t j = 0u; j < n_in; j++) s_in_buf[j] = S[(size_t)in_regs[j] * stride_W + lane];
            for (uint32_t i = 0u; i < n_out; i++) {
                uint64_t acc = consts[i];
                const uint64_t *crow = coeffs + (size_t)i * n_in;
                for (uint32_t j = 0u; j < n_in; j++) if (crow[j] != 0ULL) acc += crow[j] * s_in_buf[j];
                s_out_buf[i] = acc;
            }
            for (uint32_t i = 0u; i < n_out; i++) S[(size_t)out_regs[i] * stride_W + lane] = s_out_buf[i];
        }
    }
}

static void apply_scc_staged(
    const SccPlan98 *plan, uint64_t *S, uint32_t stride_W,
    const uint32_t *idx, uint32_t act_W, uint64_t *sub_S, uint64_t *sub_tmp,
    int use_inplace_1scc, int use_inplace_2scc, int use_reg4scc,
    uint64_t *scc_inplace_1reg_ops, uint64_t *scc_inplace_1reg_fused_ops,
    uint64_t *scc_inplace_2reg_ops, uint64_t *scc_inplace_3reg_ops,
    uint64_t *scc_inplace_4reg_ops, uint64_t *scc_tmp_copyback_saved
) {
    for (uint32_t u = 0u; u < plan->d_union_in; u++) {
        uint8_t r = plan->union_in_regs[u], slot = plan->reg_to_sub[r];
        const uint64_t *src = S + (size_t)r * stride_W;
        uint64_t *dst = sub_S + (size_t)slot * act_W;
        uint32_t p = 0u;
#if GNO_V98_HAS_AVX512
        for (; p + 8u <= act_W; p += 8u) {
            __m256i vidx = _mm256_loadu_si256((const __m256i *)(idx + p));
            _mm512_storeu_si512((void *)(dst + p), _mm512_i32gather_epi64(vidx, (const void *)src, 8));
        }
#endif
        for (; p < act_W; p++) dst[p] = src[idx[p]];
    }
    apply_scc_core_dense(
        plan, sub_S, sub_tmp, act_W, 1,
        use_inplace_1scc, use_inplace_2scc, use_reg4scc,
        scc_inplace_1reg_ops, scc_inplace_1reg_fused_ops,
        scc_inplace_2reg_ops, scc_inplace_3reg_ops,
        scc_inplace_4reg_ops, scc_tmp_copyback_saved
    );
    for (uint32_t u = 0u; u < plan->d_dirty; u++) {
        uint8_t r = plan->union_out_regs[u], slot = plan->reg_to_sub[r];
        const uint64_t *src = sub_S + (size_t)slot * act_W;
        uint64_t *dst = S + (size_t)r * stride_W;
        uint32_t p = 0u;
#if GNO_V98_HAS_AVX512
        for (; p + 8u <= act_W; p += 8u) {
            __m256i vidx = _mm256_loadu_si256((const __m256i *)(idx + p));
            _mm512_i32scatter_epi64((void *)dst, vidx, _mm512_loadu_si512((const void *)(src + p)), 8);
        }
#endif
        for (; p < act_W; p++) dst[idx[p]] = src[p];
    }
}

/* =========================================================================
 * Speculative Transaction Log & Flow-Sensitive Taint Analysis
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
    uint32_t r_addr[GNO_V98_MAX_TX_READS];
    uint32_t op_addr[GNO_V98_MAX_TX_OPS];
    uint8_t  op_kind[GNO_V98_MAX_TX_OPS];
    uint64_t op_val[GNO_V98_MAX_TX_OPS];
} TxLog;

static inline uint64_t tx_read_word(TxLog *log, const uint64_t *mem, uint32_t addr) {
    uint64_t val = 0ULL;
    int has_base_store = 0;
    uint32_t start_op = 0u;
    for (uint32_t i = log->n_ops; i > 0u; i--) {
        if (log->op_addr[i - 1u] == addr && log->op_kind[i - 1u] == TX_OP_STORE) {
            val = log->op_val[i - 1u]; has_base_store = 1; start_op = i; break;
        }
    }
    if (!has_base_store) {
        val = mem[addr];
        int seen = 0;
        for (uint32_t i = 0u; i < log->n_reads; i++) if (log->r_addr[i] == addr) { seen = 1; break; }
        if (!seen) {
            if (log->n_reads < GNO_V98_MAX_TX_READS) log->r_addr[log->n_reads++] = addr;
            else                                     log->read_overflow = 1u;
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
    if (log->n_ops < GNO_V98_MAX_TX_OPS) {
        uint32_t idx = log->n_ops++;
        log->op_addr[idx] = addr; log->op_kind[idx] = kind; log->op_val[idx] = val;
    } else {
        log->op_overflow = 1u;
    }
}

static uint32_t analyze_taint_v90(
    const GnoV98Instr *instrs, const GnoV98BlockDesc *blocks, uint32_t n_blocks,
    const uint8_t *block_has_mem, uint8_t has_any_mem
) {
    if (!has_any_mem) return 0u;
    uint8_t can_reach_mem[GNO_V98_MAX_BLOCKS];
    for (uint32_t k = 0u; k < n_blocks; k++) can_reach_mem[k] = block_has_mem[k] ? 1u : 0u;
    for (uint32_t iter = 0u; iter < n_blocks; iter++) {
        int changed = 0;
        for (uint32_t k = 0u; k < n_blocks; k++) {
            if (can_reach_mem[k]) continue;
            const GnoV98BlockDesc *b = &blocks[k];
            uint8_t reach = 0u;
            if (b->term_kind == GNO_V98_TERM_JUMP) {
                if (b->target_true < n_blocks && can_reach_mem[b->target_true]) reach = 1u;
            } else if (b->term_kind >= GNO_V98_TERM_BRANCH_BIT && b->term_kind <= GNO_V98_TERM_LOOP_DEC) {
                if (b->target_true < n_blocks && can_reach_mem[b->target_true]) reach = 1u;
                if (b->target_false < n_blocks && can_reach_mem[b->target_false]) reach = 1u;
            }
            if (reach) { can_reach_mem[k] = 1u; changed = 1; }
        }
        if (!changed) break;
    }
    uint64_t in_taint[GNO_V98_MAX_BLOCKS], out_taint[GNO_V98_MAX_BLOCKS];
    memset(in_taint, 0, sizeof(in_taint));
    memset(out_taint, 0, sizeof(out_taint));
    uint32_t flagged = 0u;
    for (uint32_t iter = 0u; iter < n_blocks * 4u + 4u; iter++) {
        int changed = 0;
        for (uint32_t k = 0u; k < n_blocks; k++) {
            uint64_t t = in_taint[k];
            for (uint32_t i = 0u; i < blocks[k].n_instr; i++) {
                const GnoV98Instr *ins = &instrs[blocks[k].instr_offset + i];
                uint32_t dst = ins->dst, src = ins->src;
                if (ins->op == GNO_V98_OP_LOAD_IND) {
                    if (src < GNO_V98_DIM && ((t >> src) & 1ULL)) flagged = 1u;
                    if (dst < GNO_V98_CONST_LANE) t |= (1ULL << dst);
                } else if (ins->op >= GNO_V98_OP_STORE_IND && ins->op <= GNO_V98_OP_ATOMIC_XOR_IND) {
                    if (dst < GNO_V98_DIM && ((t >> dst) & 1ULL)) flagged = 1u;
                } else if (dst < GNO_V98_CONST_LANE) {
                    if (ins->op == GNO_V98_OP_LOADI) {
                        t &= ~(1ULL << dst);
                    } else if (ins->op == GNO_V98_OP_MOV) {
                        if (src < GNO_V98_DIM && ((t >> src) & 1ULL)) t |= (1ULL << dst);
                        else                                          t &= ~(1ULL << dst);
                    } else if (ins->op == GNO_V98_OP_SWAP && src < GNO_V98_CONST_LANE && src != dst) {
                        uint64_t bd = (t >> dst) & 1ULL, bs = (t >> src) & 1ULL;
                        t = (t & ~((1ULL << dst) | (1ULL << src))) | (bs << dst) | (bd << src);
                    } else if ((ins->op == GNO_V98_OP_MULI || ins->op == GNO_V98_OP_ANDI) && ins->imm == 0ULL) {
                        t &= ~(1ULL << dst);
                    } else if (ins->op == GNO_V98_OP_ADD || ins->op == GNO_V98_OP_SUB || ins->op == GNO_V98_OP_MAC ||
                               ins->op == GNO_V98_OP_XOR || ins->op == GNO_V98_OP_AND || ins->op == GNO_V98_OP_OR ||
                               ins->op == GNO_V98_OP_CMOV_LT) {
                        if (src < GNO_V98_DIM && ((t >> src) & 1ULL)) t |= (1ULL << dst);
                    }
                }
            }
            const GnoV98BlockDesc *b = &blocks[k];
            if ((b->term_kind >= GNO_V98_TERM_BRANCH_BIT && b->term_kind <= GNO_V98_TERM_LOOP_DEC) &&
                b->cond_reg < GNO_V98_DIM && ((t >> b->cond_reg) & 1ULL)) {
                uint8_t tt = (b->target_true < n_blocks)  ? can_reach_mem[b->target_true]  : 0u;
                uint8_t tf = (b->target_false < n_blocks) ? can_reach_mem[b->target_false] : 0u;
                if (tt || tf) flagged = 1u;
            }
            if (t != out_taint[k]) { out_taint[k] = t; changed = 1; }
            if (b->term_kind == GNO_V98_TERM_JUMP && b->target_true < n_blocks) {
                if ((in_taint[b->target_true] | t) != in_taint[b->target_true]) { in_taint[b->target_true] |= t; changed = 1; }
            } else if (b->term_kind >= GNO_V98_TERM_BRANCH_BIT && b->term_kind <= GNO_V98_TERM_LOOP_DEC) {
                if (b->target_true < n_blocks && (in_taint[b->target_true] | t) != in_taint[b->target_true]) { in_taint[b->target_true] |= t; changed = 1; }
                if (b->target_false < n_blocks && (in_taint[b->target_false] | t) != in_taint[b->target_false]) { in_taint[b->target_false] |= t; changed = 1; }
            }
        }
        if (!changed || flagged) break;
    }
    return flagged;
}
