#define _POSIX_C_SOURCE 200809L
#include "gno_v84_scc_ir.h"

#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double now_us_v84(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64_v84(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline int is_linear_op_v84(uint8_t op) {
    return op <= GNO_V84_OP_LOADI;
}

static inline uint32_t exact_matpow_muls(uint32_t T) {
    if (T <= 1u) return 0u;
    uint32_t floor_log2 = 31u - (uint32_t)__builtin_clz(T);
    uint32_t popc = (uint32_t)__builtin_popcount(T);
    return floor_log2 + (popc - 1u);
}

void gno_v84_default_cost_params(GnoV84CostParams *params) {
    if (!params) return;
    /* Calibrated defaults: updated after Train/Test calibration if needed */
    params->w_sq_milli = 1800u;
    params->w_apply_milli = 650u;
    params->w_compile_milli = 600u;
}

typedef struct {
    uint32_t d;                         /* mutable registers in this SCC */
    uint32_t b_off;                     /* offset into constant vector b[64] */
    uint8_t  regs[GNO_V84_DIM];         /* local idx -> architectural reg */
} SccSpec;

typedef struct {
    uint32_t n_sccs;
    uint32_t total_d;
    uint32_t max_d;
    uint32_t n_reach_blocks;
    uint32_t pool_used;
    uint64_t sq_macs;                   /* exact MACs per block-triangular matmul */
    uint64_t apply_macs;                /* exact MACs per lane in batch apply */
    uint64_t avg_reach_cols;            /* average reachable columns per active reg */
    uint64_t reach[GNO_V84_DIM];        /* bitmask of j <= i reaching SCC i */
    uint16_t blk_off[GNO_V84_DIM][GNO_V84_DIM]; /* pool offset of A_{i,j} */
    uint8_t  reg_to_scc[GNO_V84_DIM];
    uint8_t  reg_to_local[GNO_V84_DIM];
    SccSpec  sccs[GNO_V84_DIM];
} SccTriPlan;

typedef struct {
    uint64_t A[GNO_V84_DIM * GNO_V84_DIM]; /* packed reachable A_{i,j} blocks (<= 3969) */
    uint64_t b[GNO_V84_DIM];               /* affine constant vector (<= 63) */
} SccAffineMat;

static void finalize_scc_plan_metrics(SccTriPlan *plan) {
    uint32_t pool_off = 0u;
    uint32_t b_off = 0u;
    uint32_t n_reach = 0u;
    uint64_t apply_macs = 0ULL;
    uint64_t sq_macs = 0ULL;
    uint64_t sum_reach_cols = 0ULL;

    plan->max_d = 0u;
    for (uint32_t i = 0u; i < plan->n_sccs; i++) {
        uint32_t di = plan->sccs[i].d;
        if (di > plan->max_d) plan->max_d = di;
        plan->sccs[i].b_off = b_off;
        b_off += di;

        uint64_t ri = plan->reach[i];
        uint32_t rcols = 0u;
        uint64_t jm = ri;
        while (jm != 0ULL) {
            uint32_t j = (uint32_t)__builtin_ctzll(jm);
            uint32_t dj = plan->sccs[j].d;
            plan->blk_off[i][j] = (uint16_t)pool_off;
            pool_off += di * dj;
            n_reach++;
            rcols += dj;
            apply_macs += (uint64_t)di * (uint64_t)dj;

            /* Count k in reach[i] such that j in reach[k] */
            uint64_t km = ri;
            while (km != 0ULL) {
                uint32_t k = (uint32_t)__builtin_ctzll(km);
                if (plan->reach[k] & (1ULL << j)) {
                    uint32_t dk = plan->sccs[k].d;
                    sq_macs += (uint64_t)di * (uint64_t)dk * (uint64_t)dj;
                }
                km &= (km - 1ULL);
            }
            jm &= (jm - 1ULL);
        }
        sum_reach_cols += (uint64_t)di * (uint64_t)rcols;
    }

    plan->pool_used = pool_off;
    plan->n_reach_blocks = n_reach;
    plan->apply_macs = apply_macs;
    plan->sq_macs = sq_macs;
    plan->avg_reach_cols = (plan->total_d > 0u) ? (sum_reach_cols / plan->total_d) : 0ULL;
}

/* Iterative-safe Tarjan SCC (max 63 vertices, bounded stack depth <= 63) */
typedef struct {
    uint64_t out_adj[GNO_V84_CONST_LANE];
    uint8_t  idx[GNO_V84_CONST_LANE];
    uint8_t  low[GNO_V84_CONST_LANE];
    uint8_t  on_stack[GNO_V84_CONST_LANE];
    uint8_t  stack[GNO_V84_CONST_LANE];
    uint8_t  raw_scc[GNO_V84_CONST_LANE];
    uint32_t timer;
    uint32_t sp;
    uint32_t n_raw;
} TarjanCtx;

static void tarjan_dfs(TarjanCtx *ctx, uint32_t v) {
    ctx->idx[v] = ctx->low[v] = (uint8_t)(++ctx->timer);
    ctx->stack[ctx->sp++] = (uint8_t)v;
    ctx->on_stack[v] = 1u;

    uint64_t nbrs = ctx->out_adj[v];
    while (nbrs != 0ULL) {
        uint32_t w = (uint32_t)__builtin_ctzll(nbrs);
        if (ctx->idx[w] == 0u) {
            tarjan_dfs(ctx, w);
            if (ctx->low[w] < ctx->low[v]) ctx->low[v] = ctx->low[w];
        } else if (ctx->on_stack[w]) {
            if (ctx->idx[w] < ctx->low[v]) ctx->low[v] = ctx->idx[w];
        }
        nbrs &= (nbrs - 1ULL);
    }

    if (ctx->low[v] == ctx->idx[v]) {
        uint8_t cid = (uint8_t)(ctx->n_raw++);
        for (;;) {
            uint8_t w = ctx->stack[--ctx->sp];
            ctx->on_stack[w] = 0u;
            ctx->raw_scc[w] = cid;
            if (w == (uint8_t)v) break;
        }
    }
}

/* O(K + V + E) Tarjan SCC decomposition in topological order + reachability closure */
static void scan_scc_triangular(const GnoV84Instr *prog, uint32_t n_instr, SccTriPlan *plan) {
    TarjanCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    memset(plan->reg_to_scc, 0xFF, sizeof(plan->reg_to_scc));
    memset(plan->reg_to_local, 0xFF, sizeof(plan->reg_to_local));
    memset(plan->reach, 0, sizeof(plan->reach));

    uint64_t active_mask = 0ULL;
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        if (dst >= GNO_V84_CONST_LANE) continue;
        active_mask |= (1ULL << dst);
        if (op == GNO_V84_OP_MOV || op == GNO_V84_OP_ADD ||
            op == GNO_V84_OP_SUB || op == GNO_V84_OP_MAC) {
            if (src < GNO_V84_CONST_LANE) {
                active_mask |= (1ULL << src);
                if (src != dst) ctx.out_adj[src] |= (1ULL << dst);
            }
        } else if (op == GNO_V84_OP_SWAP) {
            if (src < GNO_V84_CONST_LANE) {
                active_mask |= (1ULL << src);
                if (src != dst) {
                    ctx.out_adj[src] |= (1ULL << dst);
                    ctx.out_adj[dst] |= (1ULL << src);
                }
            }
        }
    }

    if (active_mask == 0ULL) {
        plan->n_sccs = 0u;
        plan->total_d = 0u;
        plan->max_d = 0u;
        plan->n_reach_blocks = 0u;
        plan->pool_used = 0u;
        plan->sq_macs = 0ULL;
        plan->apply_macs = 0ULL;
        plan->avg_reach_cols = 0ULL;
        return;
    }

    uint64_t m = active_mask;
    while (m != 0ULL) {
        uint32_t v = (uint32_t)__builtin_ctzll(m);
        if (ctx.idx[v] == 0u) tarjan_dfs(&ctx, v);
        m &= (m - 1ULL);
    }

    plan->n_sccs = ctx.n_raw;
    plan->total_d = 0u;
    for (uint32_t i = 0u; i < plan->n_sccs; i++) {
        plan->sccs[i].d = 0u;
    }

    /* Reverse Tarjan raw_scc IDs so every edge u -> v satisfies topo[u] <= topo[v] */
    m = active_mask;
    while (m != 0ULL) {
        uint32_t r = (uint32_t)__builtin_ctzll(m);
        uint32_t topo = (plan->n_sccs - 1u) - (uint32_t)ctx.raw_scc[r];
        SccSpec *sp = &plan->sccs[topo];
        uint32_t loc = sp->d++;
        sp->regs[loc] = (uint8_t)r;
        plan->reg_to_scc[r] = (uint8_t)topo;
        plan->reg_to_local[r] = (uint8_t)loc;
        plan->total_d++;
        m &= (m - 1ULL);
    }

    /* Build condensation DAG direct incoming edges */
    uint64_t direct_in[GNO_V84_DIM];
    memset(direct_in, 0, sizeof(direct_in));
    m = active_mask;
    while (m != 0ULL) {
        uint32_t u = (uint32_t)__builtin_ctzll(m);
        uint32_t su = plan->reg_to_scc[u];
        uint64_t nbrs = ctx.out_adj[u];
        while (nbrs != 0ULL) {
            uint32_t v = (uint32_t)__builtin_ctzll(nbrs);
            uint32_t sv = plan->reg_to_scc[v];
            if (su != sv) direct_in[sv] |= (1ULL << su);
            nbrs &= (nbrs - 1ULL);
        }
        m &= (m - 1ULL);
    }

    /* Single forward pass computes exact transitive closure reach[i] */
    for (uint32_t i = 0u; i < plan->n_sccs; i++) {
        uint64_t rmask = (1ULL << i);
        uint64_t din = direct_in[i];
        while (din != 0ULL) {
            uint32_t j = (uint32_t)__builtin_ctzll(din);
            rmask |= plan->reach[j];
            din &= (din - 1ULL);
        }
        plan->reach[i] = rmask;
    }

    finalize_scc_plan_metrics(plan);
}

/* Undirected Union-Find WCC baseline (v8.3) sharing the exact same (A, b) kernel */
static inline uint8_t uf_find_v84(uint8_t *parent, uint8_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static inline void uf_union_v84(uint8_t *parent, uint8_t a, uint8_t b) {
    uint8_t ra = uf_find_v84(parent, a);
    uint8_t rb = uf_find_v84(parent, b);
    if (ra != rb) {
        if (ra < rb) parent[rb] = ra;
        else parent[ra] = rb;
    }
}

static void scan_wcc_v83_baseline(const GnoV84Instr *prog, uint32_t n_instr, SccTriPlan *plan) {
    uint8_t parent[GNO_V84_CONST_LANE];
    for (uint32_t r = 0u; r < GNO_V84_CONST_LANE; r++) parent[r] = (uint8_t)r;

    uint64_t active_mask = 0ULL;
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        if (dst >= GNO_V84_CONST_LANE) continue;
        active_mask |= (1ULL << dst);
        if (op == GNO_V84_OP_MOV || op == GNO_V84_OP_ADD ||
            op == GNO_V84_OP_SUB || op == GNO_V84_OP_MAC ||
            op == GNO_V84_OP_SWAP) {
            if (src < GNO_V84_CONST_LANE) {
                active_mask |= (1ULL << src);
                uf_union_v84(parent, (uint8_t)dst, (uint8_t)src);
            }
        }
    }

    memset(plan->reg_to_scc, 0xFF, sizeof(plan->reg_to_scc));
    memset(plan->reg_to_local, 0xFF, sizeof(plan->reg_to_local));
    memset(plan->reach, 0, sizeof(plan->reach));
    uint8_t root_to_blk[GNO_V84_CONST_LANE];
    memset(root_to_blk, 0xFF, sizeof(root_to_blk));

    plan->n_sccs = 0u;
    plan->total_d = 0u;
    uint64_t m = active_mask;
    while (m != 0ULL) {
        uint32_t r = (uint32_t)__builtin_ctzll(m);
        uint8_t root = uf_find_v84(parent, (uint8_t)r);
        uint8_t bi = root_to_blk[root];
        if (bi == 0xFFu) {
            bi = (uint8_t)(plan->n_sccs++);
            root_to_blk[root] = bi;
            plan->sccs[bi].d = 0u;
            plan->reach[bi] = (1ULL << bi);
        }
        SccSpec *sp = &plan->sccs[bi];
        uint32_t loc = sp->d++;
        sp->regs[loc] = (uint8_t)r;
        plan->reg_to_scc[r] = bi;
        plan->reg_to_local[r] = (uint8_t)loc;
        plan->total_d++;
        m &= (m - 1ULL);
    }

    finalize_scc_plan_metrics(plan);
}

/* Single-pass exact Z/2^64Z affine fusion onto the SCC block-triangular structure */
static void fuse_scc_triangular_linear(
    const GnoV84Instr *prog,
    uint32_t n_instr,
    const SccTriPlan *plan,
    SccAffineMat *out
) {
    if (plan->n_sccs == 0u) return;
    memset(out->A, 0, (size_t)plan->pool_used * sizeof(uint64_t));
    memset(out->b, 0, (size_t)plan->total_d * sizeof(uint64_t));
    for (uint32_t i = 0u; i < plan->n_sccs; i++) {
        uint32_t di = plan->sccs[i].d;
        uint64_t *Aii = &out->A[plan->blk_off[i][i]];
        for (uint32_t r = 0u; r < di; r++) Aii[r * di + r] = 1ULL;
    }

    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V84_CONST_LANE) continue;

        uint32_t si = plan->reg_to_scc[dst];
        uint32_t rd = plan->reg_to_local[dst];
        uint64_t *bd = &out->b[plan->sccs[si].b_off + rd];
        uint64_t ri = plan->reach[si];

        switch (op) {
            case GNO_V84_OP_ADDI:
                *bd += imm;
                break;

            case GNO_V84_OP_LOADI: {
                uint64_t mm = ri;
                while (mm != 0ULL) {
                    uint32_t m = (uint32_t)__builtin_ctzll(mm);
                    uint32_t dm = plan->sccs[m].d;
                    memset(&out->A[plan->blk_off[si][m] + rd * dm], 0, (size_t)dm * sizeof(uint64_t));
                    mm &= (mm - 1ULL);
                }
                *bd = imm;
                break;
            }

            case GNO_V84_OP_MULI: {
                uint64_t mm = ri;
                while (mm != 0ULL) {
                    uint32_t m = (uint32_t)__builtin_ctzll(mm);
                    uint32_t dm = plan->sccs[m].d;
                    uint64_t *row_d = &out->A[plan->blk_off[si][m] + rd * dm];
                    for (uint32_t c = 0u; c < dm; c++) row_d[c] *= imm;
                    mm &= (mm - 1ULL);
                }
                *bd *= imm;
                break;
            }

            case GNO_V84_OP_MOV:
                if (dst == src) break;
                if (src == GNO_V84_CONST_LANE) {
                    uint64_t mm = ri;
                    while (mm != 0ULL) {
                        uint32_t m = (uint32_t)__builtin_ctzll(mm);
                        uint32_t dm = plan->sccs[m].d;
                        memset(&out->A[plan->blk_off[si][m] + rd * dm], 0, (size_t)dm * sizeof(uint64_t));
                        mm &= (mm - 1ULL);
                    }
                    *bd = 1ULL;
                } else if (src < GNO_V84_CONST_LANE) {
                    uint32_t sj = plan->reg_to_scc[src];
                    uint32_t rs = plan->reg_to_local[src];
                    uint64_t rj = plan->reach[sj];
                    uint64_t mm = ri;
                    while (mm != 0ULL) {
                        uint32_t m = (uint32_t)__builtin_ctzll(mm);
                        uint32_t dm = plan->sccs[m].d;
                        uint64_t *row_d = &out->A[plan->blk_off[si][m] + rd * dm];
                        if (rj & (1ULL << m)) {
                            const uint64_t *row_s = &out->A[plan->blk_off[sj][m] + rs * dm];
                            memcpy(row_d, row_s, (size_t)dm * sizeof(uint64_t));
                        } else {
                            memset(row_d, 0, (size_t)dm * sizeof(uint64_t));
                        }
                        mm &= (mm - 1ULL);
                    }
                    *bd = out->b[plan->sccs[sj].b_off + rs];
                }
                break;

            case GNO_V84_OP_ADD:
                if (src == GNO_V84_CONST_LANE) {
                    *bd += 1ULL;
                } else if (src < GNO_V84_CONST_LANE) {
                    uint32_t sj = plan->reg_to_scc[src];
                    uint32_t rs = plan->reg_to_local[src];
                    uint64_t mm = plan->reach[sj];
                    while (mm != 0ULL) {
                        uint32_t m = (uint32_t)__builtin_ctzll(mm);
                        uint32_t dm = plan->sccs[m].d;
                        uint64_t *row_d = &out->A[plan->blk_off[si][m] + rd * dm];
                        const uint64_t *row_s = &out->A[plan->blk_off[sj][m] + rs * dm];
                        for (uint32_t c = 0u; c < dm; c++) row_d[c] += row_s[c];
                        mm &= (mm - 1ULL);
                    }
                    *bd += out->b[plan->sccs[sj].b_off + rs];
                }
                break;

            case GNO_V84_OP_SUB:
                if (src == GNO_V84_CONST_LANE) {
                    *bd -= 1ULL;
                } else if (src < GNO_V84_CONST_LANE) {
                    uint32_t sj = plan->reg_to_scc[src];
                    uint32_t rs = plan->reg_to_local[src];
                    uint64_t mm = plan->reach[sj];
                    while (mm != 0ULL) {
                        uint32_t m = (uint32_t)__builtin_ctzll(mm);
                        uint32_t dm = plan->sccs[m].d;
                        uint64_t *row_d = &out->A[plan->blk_off[si][m] + rd * dm];
                        const uint64_t *row_s = &out->A[plan->blk_off[sj][m] + rs * dm];
                        for (uint32_t c = 0u; c < dm; c++) row_d[c] -= row_s[c];
                        mm &= (mm - 1ULL);
                    }
                    *bd -= out->b[plan->sccs[sj].b_off + rs];
                }
                break;

            case GNO_V84_OP_MAC:
                if (src == GNO_V84_CONST_LANE) {
                    *bd += imm;
                } else if (src < GNO_V84_CONST_LANE) {
                    uint32_t sj = plan->reg_to_scc[src];
                    uint32_t rs = plan->reg_to_local[src];
                    uint64_t mm = plan->reach[sj];
                    while (mm != 0ULL) {
                        uint32_t m = (uint32_t)__builtin_ctzll(mm);
                        uint32_t dm = plan->sccs[m].d;
                        uint64_t *row_d = &out->A[plan->blk_off[si][m] + rd * dm];
                        const uint64_t *row_s = &out->A[plan->blk_off[sj][m] + rs * dm];
                        for (uint32_t c = 0u; c < dm; c++) row_d[c] += imm * row_s[c];
                        mm &= (mm - 1ULL);
                    }
                    *bd += imm * out->b[plan->sccs[sj].b_off + rs];
                }
                break;

            case GNO_V84_OP_SWAP:
                if (dst != src && src < GNO_V84_CONST_LANE) {
                    /* Bidirectional edge guarantees sj == si */
                    uint32_t rs = plan->reg_to_local[src];
                    uint64_t mm = ri;
                    while (mm != 0ULL) {
                        uint32_t m = (uint32_t)__builtin_ctzll(mm);
                        uint32_t dm = plan->sccs[m].d;
                        uint64_t *row_d = &out->A[plan->blk_off[si][m] + rd * dm];
                        uint64_t *row_s = &out->A[plan->blk_off[si][m] + rs * dm];
                        for (uint32_t c = 0u; c < dm; c++) {
                            uint64_t t = row_d[c]; row_d[c] = row_s[c]; row_s[c] = t;
                        }
                        mm &= (mm - 1ULL);
                    }
                    uint64_t *bs = &out->b[plan->sccs[si].b_off + rs];
                    uint64_t tb = *bd; *bd = *bs; *bs = tb;
                }
                break;

            default:
                break;
        }
    }
}

/* Accumulative dense block matmul: C(di x dj) += A(di x dk) * B(dk x dj) mod 2^64 */
static inline void block_mul_acc_u64(
    const uint64_t * __restrict__ A,
    const uint64_t * __restrict__ B,
    uint64_t * __restrict__ C,
    uint32_t di,
    uint32_t dk,
    uint32_t dj
) {
    for (uint32_t i = 0u; i < di; i++) {
        uint64_t *ci = &C[i * dj];
        const uint64_t *ai = &A[i * dk];
        for (uint32_t k = 0u; k < dk; k++) {
            uint64_t aik = ai[k];
            if (aik == 0ULL) continue;
            const uint64_t *bk = &B[k * dj];
            uint32_t j = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            __m512i va = _mm512_set1_epi64((long long)aik);
            for (; j + 8u <= dj; j += 8u) {
                __m512i vc = _mm512_loadu_si512((const void *)&ci[j]);
                __m512i vb = _mm512_loadu_si512((const void *)&bk[j]);
                _mm512_storeu_si512((void *)&ci[j], _mm512_add_epi64(vc, _mm512_mullo_epi64(va, vb)));
            }
#endif
            for (; j < dj; j++) ci[j] += aik * bk[j];
        }
    }
}

/* Block-triangular affine composition: R = P o Q = (P.A * Q.A, P.A * Q.b + P.b) */
static void scc_mat_mul_u64(
    const SccTriPlan *plan,
    const SccAffineMat * __restrict__ P,
    const SccAffineMat * __restrict__ Q,
    SccAffineMat * __restrict__ R
) {
    memset(R->A, 0, (size_t)plan->pool_used * sizeof(uint64_t));
    memcpy(R->b, P->b, (size_t)plan->total_d * sizeof(uint64_t));

    for (uint32_t i = 0u; i < plan->n_sccs; i++) {
        uint32_t di = plan->sccs[i].d;
        uint64_t ri = plan->reach[i];
        uint64_t *rb = &R->b[plan->sccs[i].b_off];

        /* Constant vector: rb += sum_{k in reach[i]} P_{i,k} * Q.b_k */
        uint64_t km_b = ri;
        while (km_b != 0ULL) {
            uint32_t k = (uint32_t)__builtin_ctzll(km_b);
            uint32_t dk = plan->sccs[k].d;
            const uint64_t *Pik = &P->A[plan->blk_off[i][k]];
            const uint64_t *qbk = &Q->b[plan->sccs[k].b_off];
            for (uint32_t r = 0u; r < di; r++) {
                uint64_t acc = 0ULL;
                const uint64_t *row = &Pik[r * dk];
                for (uint32_t c = 0u; c < dk; c++) acc += row[c] * qbk[c];
                rb[r] += acc;
            }
            km_b &= (km_b - 1ULL);
        }

        /* Reachable linear blocks: R_{i,j} = sum_{k in reach[i], j in reach[k]} P_{i,k} * Q_{k,j} */
        uint64_t jm = ri;
        while (jm != 0ULL) {
            uint32_t j = (uint32_t)__builtin_ctzll(jm);
            uint32_t dj = plan->sccs[j].d;
            uint64_t *Rij = &R->A[plan->blk_off[i][j]];

            uint64_t km = ri;
            while (km != 0ULL) {
                uint32_t k = (uint32_t)__builtin_ctzll(km);
                if (plan->reach[k] & (1ULL << j)) {
                    uint32_t dk = plan->sccs[k].d;
                    block_mul_acc_u64(
                        &P->A[plan->blk_off[i][k]],
                        &Q->A[plan->blk_off[k][j]],
                        Rij, di, dk, dj
                    );
                }
                km &= (km - 1ULL);
            }
            jm &= (jm - 1ULL);
        }
    }
}

/* Binary exponentiation M^T mod 2^64 (skips redundant first identity multiply) */
static void scc_mat_pow_u64(
    const SccTriPlan *plan,
    const SccAffineMat *base,
    uint32_t T,
    SccAffineMat *out
) {
    if (T == 0u) {
        memset(out->A, 0, (size_t)plan->pool_used * sizeof(uint64_t));
        memset(out->b, 0, (size_t)plan->total_d * sizeof(uint64_t));
        for (uint32_t i = 0u; i < plan->n_sccs; i++) {
            uint32_t di = plan->sccs[i].d;
            uint64_t *Aii = &out->A[plan->blk_off[i][i]];
            for (uint32_t r = 0u; r < di; r++) Aii[r * di + r] = 1ULL;
        }
        return;
    }
    if (T == 1u) {
        memcpy(out->A, base->A, (size_t)plan->pool_used * sizeof(uint64_t));
        memcpy(out->b, base->b, (size_t)plan->total_d * sizeof(uint64_t));
        return;
    }

    SccAffineMat res, cur, tmp;
    const size_t a_bytes = (size_t)plan->pool_used * sizeof(uint64_t);
    const size_t b_bytes = (size_t)plan->total_d * sizeof(uint64_t);
    memcpy(cur.A, base->A, a_bytes);
    memcpy(cur.b, base->b, b_bytes);

    int has_res = 0;
    uint32_t e = T;
    while (e > 0u) {
        if (e & 1u) {
            if (!has_res) {
                memcpy(res.A, cur.A, a_bytes);
                memcpy(res.b, cur.b, b_bytes);
                has_res = 1;
            } else {
                scc_mat_mul_u64(plan, &cur, &res, &tmp);
                memcpy(res.A, tmp.A, a_bytes);
                memcpy(res.b, tmp.b, b_bytes);
            }
        }
        e >>= 1u;
        if (e > 0u) {
            scc_mat_mul_u64(plan, &cur, &cur, &tmp);
            memcpy(cur.A, tmp.A, a_bytes);
            memcpy(cur.b, tmp.b, b_bytes);
        }
    }

    memcpy(out->A, res.A, a_bytes);
    memcpy(out->b, res.b, b_bytes);
}

static uint32_t scc_active_nnz(const SccTriPlan *plan, const SccAffineMat *M) {
    uint32_t active_nnz = 0u;
    for (uint32_t i = 0u; i < plan->n_sccs; i++) {
        uint32_t di = plan->sccs[i].d;
        uint64_t ri = plan->reach[i];
        const uint64_t *bi = &M->b[plan->sccs[i].b_off];
        for (uint32_t r = 0u; r < di; r++) {
            uint32_t row_nnz = (bi[r] != 0ULL) ? 1u : 0u;
            int is_ident = (bi[r] == 0ULL);
            uint64_t jm = ri;
            while (jm != 0ULL) {
                uint32_t j = (uint32_t)__builtin_ctzll(jm);
                uint32_t dj = plan->sccs[j].d;
                const uint64_t *row = &M->A[plan->blk_off[i][j] + r * dj];
                for (uint32_t c = 0u; c < dj; c++) {
                    if (row[c] != 0ULL) row_nnz++;
                    if (j == i && c == r) {
                        if (row[c] != 1ULL) is_ident = 0;
                    } else {
                        if (row[c] != 0ULL) is_ident = 0;
                    }
                }
                jm &= (jm - 1ULL);
            }
            if (!is_ident) active_nnz += row_nnz;
        }
    }
    return active_nnz;
}

static void exec_elementary_soa_v84(const GnoV84Instr *prog, uint32_t n_instr, uint64_t * __restrict__ S, uint32_t B) {
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V84_CONST_LANE) continue;
        uint64_t *rd = &S[(size_t)dst * B];
        uint64_t *rs = &S[(size_t)src * B];
        switch (op) {
            case GNO_V84_OP_MOV:
                if (dst != src && src < GNO_V84_DIM) memcpy(rd, rs, (size_t)B * sizeof(uint64_t));
                break;
            case GNO_V84_OP_ADD:
                if (src < GNO_V84_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] += rs[b];
                break;
            case GNO_V84_OP_SUB:
                if (src < GNO_V84_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] -= rs[b];
                break;
            case GNO_V84_OP_ADDI:
                for (uint32_t b = 0u; b < B; b++) rd[b] += imm;
                break;
            case GNO_V84_OP_MULI:
                for (uint32_t b = 0u; b < B; b++) rd[b] *= imm;
                break;
            case GNO_V84_OP_MAC:
                if (src < GNO_V84_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] += imm * rs[b];
                break;
            case GNO_V84_OP_SWAP:
                if (dst != src && src < GNO_V84_CONST_LANE) {
                    for (uint32_t b = 0u; b < B; b++) { uint64_t t = rd[b]; rd[b] = rs[b]; rs[b] = t; }
                }
                break;
            case GNO_V84_OP_LOADI:
                for (uint32_t b = 0u; b < B; b++) rd[b] = imm;
                break;
            case GNO_V84_OP_XOR:
                if (src < GNO_V84_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] ^= rs[b];
                break;
            case GNO_V84_OP_SHR: {
                uint32_t sh = (uint32_t)(imm & 63u);
                for (uint32_t b = 0u; b < B; b++) rd[b] >>= sh;
                break;
            }
            case GNO_V84_OP_ANDI:
                for (uint32_t b = 0u; b < B; b++) rd[b] &= imm;
                break;
            case GNO_V84_OP_CMOV_NZ:
                if (src < GNO_V84_DIM) {
                    for (uint32_t b = 0u; b < B; b++) {
                        if (rs[b] != 0ULL) rd[b] = imm;
                    }
                }
                break;
            default:
                break;
        }
    }
}

/* Reverse-topological in-place batch apply: zero extra batch allocation, exact mod 2^64 */
static void apply_scc_triangular_inplace(
    const SccTriPlan *plan,
    const SccAffineMat * __restrict__ M,
    uint64_t * __restrict__ S,
    uint32_t B
) {
    for (int idx = (int)plan->n_sccs - 1; idx >= 0; idx--) {
        uint32_t i = (uint32_t)idx;
        const SccSpec *si = &plan->sccs[i];
        uint32_t di = si->d;
        if (di == 0u) continue;
        uint64_t ri = plan->reach[i];
        const uint64_t *bi = &M->b[si->b_off];

        /* Fast path for decoupled 1D affine block */
        if (di == 1u && ri == (1ULL << i)) {
            uint64_t a = M->A[plan->blk_off[i][i]];
            uint64_t c = bi[0];
            uint64_t *row = &S[(size_t)si->regs[0] * B];
            for (uint32_t b = 0u; b < B; b++) row[b] = a * row[b] + c;
            continue;
        }

        /* Flatten reachable input registers and block pointers for SCC i */
        uint8_t  in_regs[GNO_V84_DIM];
        uint32_t blk_col_start[GNO_V84_DIM];
        uint32_t blk_j[GNO_V84_DIM];
        uint32_t n_in_blks = 0u;
        uint32_t total_in = 0u;

        uint64_t jm = ri;
        while (jm != 0ULL) {
            uint32_t j = (uint32_t)__builtin_ctzll(jm);
            const SccSpec *sj = &plan->sccs[j];
            blk_j[n_in_blks] = j;
            blk_col_start[n_in_blks] = total_in;
            for (uint32_t c = 0u; c < sj->d; c++) in_regs[total_in++] = sj->regs[c];
            n_in_blks++;
            jm &= (jm - 1ULL);
        }

        uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        __m512i tile_in[GNO_V84_DIM];
        for (; b + 8u <= B; b += 8u) {
            for (uint32_t c = 0u; c < total_in; c++) {
                tile_in[c] = _mm512_loadu_si512((const void *)&S[(size_t)in_regs[c] * B + b]);
            }

            uint32_t r = 0u;
            for (; r + 4u <= di; r += 4u) {
                __m512i a0 = _mm512_set1_epi64((long long)bi[r + 0u]);
                __m512i a1 = _mm512_set1_epi64((long long)bi[r + 1u]);
                __m512i a2 = _mm512_set1_epi64((long long)bi[r + 2u]);
                __m512i a3 = _mm512_set1_epi64((long long)bi[r + 3u]);

                for (uint32_t nb = 0u; nb < n_in_blks; nb++) {
                    uint32_t j = blk_j[nb];
                    uint32_t dj = plan->sccs[j].d;
                    uint32_t cs = blk_col_start[nb];
                    const uint64_t *Aij = &M->A[plan->blk_off[i][j]];
                    const uint64_t *m0 = &Aij[(r + 0u) * dj];
                    const uint64_t *m1 = &Aij[(r + 1u) * dj];
                    const uint64_t *m2 = &Aij[(r + 2u) * dj];
                    const uint64_t *m3 = &Aij[(r + 3u) * dj];
                    for (uint32_t c = 0u; c < dj; c++) {
                        __m512i vin = tile_in[cs + c];
                        a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m0[c]), vin));
                        a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m1[c]), vin));
                        a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m2[c]), vin));
                        a3 = _mm512_add_epi64(a3, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m3[c]), vin));
                    }
                }

                _mm512_storeu_si512((void *)&S[(size_t)si->regs[r + 0u] * B + b], a0);
                _mm512_storeu_si512((void *)&S[(size_t)si->regs[r + 1u] * B + b], a1);
                _mm512_storeu_si512((void *)&S[(size_t)si->regs[r + 2u] * B + b], a2);
                _mm512_storeu_si512((void *)&S[(size_t)si->regs[r + 3u] * B + b], a3);
            }
            for (; r < di; r++) {
                __m512i a0 = _mm512_set1_epi64((long long)bi[r]);
                for (uint32_t nb = 0u; nb < n_in_blks; nb++) {
                    uint32_t j = blk_j[nb];
                    uint32_t dj = plan->sccs[j].d;
                    uint32_t cs = blk_col_start[nb];
                    const uint64_t *mr = &M->A[plan->blk_off[i][j] + r * dj];
                    for (uint32_t c = 0u; c < dj; c++) {
                        a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(_mm512_set1_epi64((long long)mr[c]), tile_in[cs + c]));
                    }
                }
                _mm512_storeu_si512((void *)&S[(size_t)si->regs[r] * B + b], a0);
            }
        }
#endif
        uint64_t s_in[GNO_V84_DIM];
        for (; b < B; b++) {
            for (uint32_t c = 0u; c < total_in; c++) s_in[c] = S[(size_t)in_regs[c] * B + b];
            for (uint32_t r = 0u; r < di; r++) {
                uint64_t acc = bi[r];
                for (uint32_t nb = 0u; nb < n_in_blks; nb++) {
                    uint32_t j = blk_j[nb];
                    uint32_t dj = plan->sccs[j].d;
                    uint32_t cs = blk_col_start[nb];
                    const uint64_t *mr = &M->A[plan->blk_off[i][j] + r * dj];
                    for (uint32_t c = 0u; c < dj; c++) acc += mr[c] * s_in[cs + c];
                }
                S[(size_t)si->regs[r] * B + b] = acc;
            }
        }
    }
}

static void init_state_v84(uint64_t *S, uint32_t B, uint32_t seed) {
    uint64_t rng = (uint64_t)seed * 0x9e3779b97f4a7c15ULL + 1ULL;
    for (uint32_t r = 0u; r < GNO_V84_CONST_LANE; r++) {
        uint64_t *row = &S[(size_t)r * B];
        for (uint32_t b = 0u; b < B; b++) row[b] = splitmix64_v84(&rng);
    }
    for (uint32_t b = 0u; b < B; b++) S[(size_t)GNO_V84_CONST_LANE * B + b] = 1ULL;
}

static uint64_t hash_state_v84(const uint64_t *S, size_t words) {
    uint64_t x = 0ULL;
    for (size_t i = 0u; i < words; i++) {
        x ^= S[i] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
    }
    return x;
}

static int scc_auto_gate_should_fuse(
    const SccTriPlan *plan,
    uint32_t n_instr,
    uint32_t iters,
    uint32_t batch_size,
    const GnoV84CostParams *cp
) {
    if (plan->total_d == 0u || iters == 0u) return 0;
    uint64_t direct_milli = (uint64_t)n_instr * (uint64_t)iters * (uint64_t)batch_size * 1000ULL;
    uint64_t n_muls = (uint64_t)exact_matpow_muls(iters);
    uint64_t compile_ops = (uint64_t)n_instr * (plan->avg_reach_cols + 1ULL);
    uint64_t pred_milli =
        compile_ops * (uint64_t)cp->w_compile_milli +
        (n_muls * plan->sq_macs) * (uint64_t)cp->w_sq_milli +
        (plan->apply_macs * (uint64_t)batch_size) * (uint64_t)cp->w_apply_milli;
    return (pred_milli < direct_milli) ? 1 : 0;
}

int gno_v84_run_loop_bench(
    const GnoV84Instr *body,
    uint32_t n_instr,
    uint32_t iters,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    const GnoV84CostParams *cost_params,
    GnoV84BenchResult *out
) {
    if (!body || !out || batch_size == 0u || iters == 0u) return -1;
    memset(out, 0, sizeof(*out));
    GnoV84CostParams cp;
    if (cost_params) cp = *cost_params;
    else gno_v84_default_cost_params(&cp);

    const uint32_t D = GNO_V84_DIM;
    size_t words = (size_t)D * batch_size;
    size_t bytes = ((words * sizeof(uint64_t) + 63u) & ~(size_t)63u);
    uint64_t *S = (uint64_t *)aligned_alloc(64, bytes);
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, bytes);
    if (!S || !S_snap) { free(S); free(S_snap); return -2; }

    init_state_v84(S, batch_size, seed);
    memcpy(S_snap, S, words * sizeof(uint64_t));

    SccTriPlan plan;
    double t_compile = 0.0, t_exec = 0.0;
    uint32_t sel = mode;

    double tc0 = now_us_v84();
    if (mode == GNO_V84_MODE_V83_WCC) {
        scan_wcc_v83_baseline(body, n_instr, &plan);
    } else {
        scan_scc_triangular(body, n_instr, &plan);
    }
    double t_scan = now_us_v84() - tc0;

    if (mode == GNO_V84_MODE_AUTO) {
        t_compile += t_scan;
        if (iters <= 1u || !scc_auto_gate_should_fuse(&plan, n_instr, iters, batch_size, &cp)) {
            sel = GNO_V84_MODE_DIRECT;
        } else {
            sel = GNO_V84_MODE_SCC_TRI;
        }
    }

    if (sel == GNO_V84_MODE_DIRECT) {
        double te0 = now_us_v84();
        for (uint32_t t = 0u; t < iters; t++) {
            exec_elementary_soa_v84(body, n_instr, S, batch_size);
        }
        t_exec = now_us_v84() - te0;
    } else {
        SccAffineMat base_mat, pow_mat;
        double tf0 = now_us_v84();
        fuse_scc_triangular_linear(body, n_instr, &plan, &base_mat);
        scc_mat_pow_u64(&plan, &base_mat, iters, &pow_mat);
        t_compile += (mode == GNO_V84_MODE_AUTO) ? (now_us_v84() - tf0) : (t_scan + (now_us_v84() - tf0));

        double te0 = now_us_v84();
        apply_scc_triangular_inplace(&plan, &pow_mat, S, batch_size);
        t_exec = now_us_v84() - te0;
    }

    if (tx_abort_every > 0u) {
        for (uint32_t b = 0u; b < batch_size; b += tx_abort_every) {
            for (uint32_t r = 0u; r < D; r++) S[(size_t)r * batch_size + b] = S_snap[(size_t)r * batch_size + b];
        }
    }

    out->mode_requested = mode;
    out->mode_selected = sel;
    out->n_instr = n_instr;
    out->iters = iters;
    out->batch_size = batch_size;
    out->active_dim = plan.total_d;
    out->n_sccs = plan.n_sccs;
    out->max_scc_dim = plan.max_d;
    out->n_reach_blocks = plan.n_reach_blocks;
    out->n_segments = 1u;
    out->n_fused_segments = (sel != GNO_V84_MODE_DIRECT) ? 1u : 0u;
    out->n_gate_skipped = (mode == GNO_V84_MODE_AUTO && sel == GNO_V84_MODE_DIRECT) ? 1u : 0u;
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->total_us = t_compile + t_exec;
    out->g_eff_ops_per_sec = ((double)n_instr * (double)iters * (double)batch_size) / (out->total_us * 1e3);
    out->state_xor_64 = hash_state_v84(S, words);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    free(S); free(S_snap);
    return 0;
}

int gno_v84_run_mixed_ir_bench(
    const GnoV84Instr *prog,
    uint32_t n_instr,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    const GnoV84CostParams *cost_params,
    GnoV84BenchResult *out
) {
    if (!prog || !out || batch_size == 0u) return -1;
    memset(out, 0, sizeof(*out));
    GnoV84CostParams cp;
    if (cost_params) cp = *cost_params;
    else gno_v84_default_cost_params(&cp);

    const uint32_t D = GNO_V84_DIM;
    size_t words = (size_t)D * batch_size;
    size_t bytes = ((words * sizeof(uint64_t) + 63u) & ~(size_t)63u);
    uint64_t *S = (uint64_t *)aligned_alloc(64, bytes);
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, bytes);
    if (!S || !S_snap) { free(S); free(S_snap); return -2; }

    init_state_v84(S, batch_size, seed);
    memcpy(S_snap, S, words * sizeof(uint64_t));

    double t_compile = 0.0, t_exec = 0.0;
    uint32_t n_segs = 0u, n_fused = 0u, n_skipped = 0u;
    uint32_t max_d = 0u, max_sccs = 0u, max_scc_d = 0u, max_reach = 0u;

    if (mode == GNO_V84_MODE_DIRECT) {
        double te0 = now_us_v84();
        exec_elementary_soa_v84(prog, n_instr, S, batch_size);
        t_exec = now_us_v84() - te0;
        n_segs = 1u;
    } else {
        const int use_scc = (mode != GNO_V84_MODE_V83_WCC);
        SccTriPlan plan;
        SccAffineMat mat;
        uint32_t i = 0u;
        while (i < n_instr) {
            if (!is_linear_op_v84(prog[i].op)) {
                uint32_t j = i + 1u;
                while (j < n_instr && !is_linear_op_v84(prog[j].op)) j++;
                double te0 = now_us_v84();
                exec_elementary_soa_v84(&prog[i], j - i, S, batch_size);
                t_exec += (now_us_v84() - te0);
                n_segs++;
                i = j;
                continue;
            }
            uint32_t j = i + 1u;
            while (j < n_instr && is_linear_op_v84(prog[j].op)) j++;
            uint32_t span_len = j - i;
            n_segs++;

            double tc0 = now_us_v84();
            if (use_scc) scan_scc_triangular(&prog[i], span_len, &plan);
            else scan_wcc_v83_baseline(&prog[i], span_len, &plan);
            t_compile += (now_us_v84() - tc0);

            if (plan.total_d > max_d) max_d = plan.total_d;
            if (plan.n_sccs > max_sccs) max_sccs = plan.n_sccs;
            if (plan.max_d > max_scc_d) max_scc_d = plan.max_d;
            if (plan.n_reach_blocks > max_reach) max_reach = plan.n_reach_blocks;

            /* Pre-fusion algebraic gate using SCC apply_macs */
            int gate_pass = (plan.total_d > 0u) && (span_len >= 8u);
            if (gate_pass) {
                if (mode == GNO_V84_MODE_AUTO) {
                    gate_pass = scc_auto_gate_should_fuse(&plan, span_len, 1u, batch_size, &cp);
                } else {
                    /* Match v8.3 span gate: apply_macs <= span_len * 2 */
                    gate_pass = (plan.apply_macs <= (uint64_t)span_len * 2ULL);
                }
            }

            if (!gate_pass) {
                n_skipped++;
                double te0 = now_us_v84();
                exec_elementary_soa_v84(&prog[i], span_len, S, batch_size);
                t_exec += (now_us_v84() - te0);
            } else {
                double tf0 = now_us_v84();
                fuse_scc_triangular_linear(&prog[i], span_len, &plan, &mat);
                uint32_t nnz = scc_active_nnz(&plan, &mat);
                t_compile += (now_us_v84() - tf0);

                if (nnz <= span_len * 3u) {
                    n_fused++;
                    double te0 = now_us_v84();
                    apply_scc_triangular_inplace(&plan, &mat, S, batch_size);
                    t_exec += (now_us_v84() - te0);
                } else {
                    n_skipped++;
                    double te0 = now_us_v84();
                    exec_elementary_soa_v84(&prog[i], span_len, S, batch_size);
                    t_exec += (now_us_v84() - te0);
                }
            }
            i = j;
        }
    }

    if (tx_abort_every > 0u) {
        for (uint32_t b = 0u; b < batch_size; b += tx_abort_every) {
            for (uint32_t r = 0u; r < D; r++) S[(size_t)r * batch_size + b] = S_snap[(size_t)r * batch_size + b];
        }
    }

    out->mode_requested = mode;
    out->mode_selected = mode;
    out->n_instr = n_instr;
    out->iters = 1u;
    out->batch_size = batch_size;
    out->active_dim = max_d;
    out->n_sccs = max_sccs;
    out->max_scc_dim = max_scc_d;
    out->n_reach_blocks = max_reach;
    out->n_segments = n_segs;
    out->n_fused_segments = n_fused;
    out->n_gate_skipped = n_skipped;
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->total_us = t_compile + t_exec;
    out->g_eff_ops_per_sec = ((double)n_instr * (double)batch_size) / (out->total_us * 1e3);
    out->state_xor_64 = hash_state_v84(S, words);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    free(S); free(S_snap);
    return 0;
}
