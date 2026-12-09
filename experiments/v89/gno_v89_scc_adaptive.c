#define _POSIX_C_SOURCE 200809L
#include "gno_v89_scc_adaptive.h"

#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double now_us_v89(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64_v89(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void gno_v89_default_cost_params(GnoV89CostParams *params) {
    if (!params) return;
    /* Calibrated defaults from v8.8 coord_ascent_b24 + gather-amp crossover 2.5x */
    params->w_simt_milli         = 160u;
    params->w_sq_milli           = 600u;
    params->w_apply_milli        = 200u;
    params->w_gather_milli       = 200u;
    params->max_bucket_u         = 48u;
    params->max_gather_amp_milli = 2500u;
}

typedef struct {
    uint32_t d;
    uint32_t b_off;
    uint8_t  regs[GNO_V89_DIM];
} SccSpec89;

typedef struct {
    uint32_t  n_sccs;
    uint32_t  total_d;
    uint32_t  max_d;
    uint32_t  n_reach_blocks;
    uint32_t  pool_used;
    uint32_t  sum_in_regs;
    uint32_t  gather_amp_milli;
    uint64_t  sq_macs;
    uint64_t  apply_macs;
    uint64_t  active_mask;
    uint64_t  reach[GNO_V89_DIM];
    uint16_t  blk_off[GNO_V89_DIM][GNO_V89_DIM];
    uint8_t   reg_to_scc[GNO_V89_DIM];
    uint8_t   reg_to_local[GNO_V89_DIM];
    uint8_t   active_regs[GNO_V89_DIM];
    SccSpec89 sccs[GNO_V89_DIM];
} SccTriPlan89;

typedef struct {
    uint64_t A[GNO_V89_DIM * GNO_V89_DIM];
    uint64_t b[GNO_V89_DIM];
} SccAffineMat89;

typedef struct {
    uint16_t       keys[GNO_V89_BUCKET_CACHE_CAP];
    uint32_t       lru[GNO_V89_BUCKET_CACHE_CAP];
    uint32_t       count;
    uint32_t       clock;
    SccAffineMat89 mats[GNO_V89_BUCKET_CACHE_CAP];
} BucketCache89;

typedef struct {
    uint32_t        plan_ready;
    uint32_t        cached_bits;
    uint16_t        seen_keys[GNO_V89_SEEN_FILTER_CAP];
    uint32_t        seen_cnt;
    uint32_t        seen_cursor;
    SccTriPlan89    plan;
    SccAffineMat89 *basis;   /* lazily allocated [GNO_V89_MAX_BITS] */
    BucketCache89  *bcache;  /* lazily allocated per-segment LRU bucket-matrix cache */
} SegCache89;

typedef struct {
    uint16_t t;
    uint32_t lane;
} TripLane89;

typedef struct {
    uint64_t       *S;
    uint64_t       *S_snap;
    uint64_t       *S_sub;
    uint32_t       *idx_buf;
    uint32_t       *dyn_trips;
    TripLane89     *arr;
    TripLane89     *tmp;
    SccAffineMat89 *acc_m;
    SccAffineMat89 *mul_tmp;
} Scratch89;

static void finalize_plan_v89(SccTriPlan89 *plan) {
    uint32_t pool_off = 0u, b_off = 0u, n_reach = 0u, act_cnt = 0u, sum_in = 0u;
    uint64_t apply_macs = 0ULL, sq_macs = 0ULL, amask = 0ULL;
    plan->max_d = 0u;
    for (uint32_t i = 0u; i < plan->n_sccs; i++) {
        uint32_t di = plan->sccs[i].d;
        if (di > plan->max_d) plan->max_d = di;
        plan->sccs[i].b_off = b_off;
        b_off += di;
        for (uint32_t r = 0u; r < di; r++) {
            uint8_t reg = plan->sccs[i].regs[r];
            plan->active_regs[act_cnt++] = reg;
            amask |= (1ULL << reg);
        }

        uint64_t ri = plan->reach[i];
        uint64_t jm = ri;
        while (jm != 0ULL) {
            uint32_t j = (uint32_t)__builtin_ctzll(jm);
            uint32_t dj = plan->sccs[j].d;
            plan->blk_off[i][j] = (uint16_t)pool_off;
            pool_off += di * dj;
            n_reach++;
            sum_in += dj;
            apply_macs += (uint64_t)di * (uint64_t)dj;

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
    }
    plan->pool_used = pool_off;
    plan->n_reach_blocks = n_reach;
    plan->sum_in_regs = sum_in;
    plan->gather_amp_milli = (plan->total_d > 0u) ? ((sum_in * 1000u) / plan->total_d) : 1000u;
    plan->apply_macs = apply_macs;
    plan->sq_macs = sq_macs;
    plan->active_mask = amask;
}

typedef struct {
    uint64_t out_adj[GNO_V89_CONST_LANE];
    uint8_t  idx[GNO_V89_CONST_LANE];
    uint8_t  low[GNO_V89_CONST_LANE];
    uint8_t  on_stack[GNO_V89_CONST_LANE];
    uint8_t  stack[GNO_V89_CONST_LANE];
    uint8_t  raw_scc[GNO_V89_CONST_LANE];
    uint32_t timer;
    uint32_t sp;
    uint32_t n_raw;
} TarjanCtx89;

static void tarjan_dfs_v89(TarjanCtx89 *ctx, uint32_t v) {
    ctx->idx[v] = ctx->low[v] = (uint8_t)(++ctx->timer);
    ctx->stack[ctx->sp++] = (uint8_t)v;
    ctx->on_stack[v] = 1u;
    uint64_t nbrs = ctx->out_adj[v];
    while (nbrs != 0ULL) {
        uint32_t w = (uint32_t)__builtin_ctzll(nbrs);
        if (ctx->idx[w] == 0u) {
            tarjan_dfs_v89(ctx, w);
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

static void scan_scc_triangular_v89(const GnoV89Instr *prog, uint32_t n_instr, SccTriPlan89 *plan) {
    TarjanCtx89 ctx;
    memset(&ctx, 0, sizeof(ctx));
    memset(plan->reg_to_scc, 0xFF, sizeof(plan->reg_to_scc));
    memset(plan->reg_to_local, 0xFF, sizeof(plan->reg_to_local));
    memset(plan->reach, 0, sizeof(plan->reach));

    uint64_t active_mask = 0ULL;
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        if (dst >= GNO_V89_CONST_LANE) continue;
        active_mask |= (1ULL << dst);
        if (op == GNO_V89_OP_MOV || op == GNO_V89_OP_ADD ||
            op == GNO_V89_OP_SUB || op == GNO_V89_OP_MAC) {
            if (src < GNO_V89_CONST_LANE) {
                active_mask |= (1ULL << src);
                if (src != dst) ctx.out_adj[src] |= (1ULL << dst);
            }
        } else if (op == GNO_V89_OP_SWAP) {
            if (src < GNO_V89_CONST_LANE) {
                active_mask |= (1ULL << src);
                if (src != dst) {
                    ctx.out_adj[src] |= (1ULL << dst);
                    ctx.out_adj[dst] |= (1ULL << src);
                }
            }
        }
    }

    if (active_mask == 0ULL) {
        memset(plan, 0, sizeof(*plan));
        return;
    }

    uint64_t m = active_mask;
    while (m != 0ULL) {
        uint32_t v = (uint32_t)__builtin_ctzll(m);
        if (ctx.idx[v] == 0u) tarjan_dfs_v89(&ctx, v);
        m &= (m - 1ULL);
    }

    plan->n_sccs = ctx.n_raw;
    plan->total_d = 0u;
    for (uint32_t i = 0u; i < plan->n_sccs; i++) plan->sccs[i].d = 0u;

    m = active_mask;
    while (m != 0ULL) {
        uint32_t r = (uint32_t)__builtin_ctzll(m);
        uint32_t topo = (plan->n_sccs - 1u) - (uint32_t)ctx.raw_scc[r];
        SccSpec89 *sp = &plan->sccs[topo];
        uint32_t loc = sp->d++;
        sp->regs[loc] = (uint8_t)r;
        plan->reg_to_scc[r] = (uint8_t)topo;
        plan->reg_to_local[r] = (uint8_t)loc;
        plan->total_d++;
        m &= (m - 1ULL);
    }

    uint64_t direct_in[GNO_V89_DIM];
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

    finalize_plan_v89(plan);
}

static uint64_t scan_dirty_mask_fast_v89(const GnoV89Instr *prog, uint32_t n_instr) {
    uint64_t dm = 0ULL;
    for (uint32_t k = 0u; k < n_instr; k++) {
        if (prog[k].dst < GNO_V89_CONST_LANE) dm |= (1ULL << prog[k].dst);
        if (prog[k].op == GNO_V89_OP_SWAP && prog[k].src < GNO_V89_CONST_LANE) {
            dm |= (1ULL << prog[k].src);
        }
    }
    return dm;
}

static void fuse_scc_linear_v89(
    const GnoV89Instr *prog,
    uint32_t n_instr,
    const SccTriPlan89 *plan,
    SccAffineMat89 *out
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
        if (dst >= GNO_V89_CONST_LANE) continue;

        uint32_t si = plan->reg_to_scc[dst];
        uint32_t rd = plan->reg_to_local[dst];
        uint64_t *bd = &out->b[plan->sccs[si].b_off + rd];
        uint64_t ri = plan->reach[si];

        switch (op) {
            case GNO_V89_OP_ADDI:
                *bd += imm;
                break;
            case GNO_V89_OP_LOADI: {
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
            case GNO_V89_OP_MULI: {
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
            case GNO_V89_OP_MOV:
                if (dst == src) break;
                if (src == GNO_V89_CONST_LANE) {
                    uint64_t mm = ri;
                    while (mm != 0ULL) {
                        uint32_t m = (uint32_t)__builtin_ctzll(mm);
                        uint32_t dm = plan->sccs[m].d;
                        memset(&out->A[plan->blk_off[si][m] + rd * dm], 0, (size_t)dm * sizeof(uint64_t));
                        mm &= (mm - 1ULL);
                    }
                    *bd = 1ULL;
                } else if (src < GNO_V89_CONST_LANE) {
                    uint32_t sj = plan->reg_to_scc[src];
                    uint32_t rs = plan->reg_to_local[src];
                    uint64_t rj = plan->reach[sj];
                    uint64_t mm = ri;
                    while (mm != 0ULL) {
                        uint32_t m = (uint32_t)__builtin_ctzll(mm);
                        uint32_t dm = plan->sccs[m].d;
                        uint64_t *row_d = &out->A[plan->blk_off[si][m] + rd * dm];
                        if (rj & (1ULL << m)) {
                            memcpy(row_d, &out->A[plan->blk_off[sj][m] + rs * dm], (size_t)dm * sizeof(uint64_t));
                        } else {
                            memset(row_d, 0, (size_t)dm * sizeof(uint64_t));
                        }
                        mm &= (mm - 1ULL);
                    }
                    *bd = out->b[plan->sccs[sj].b_off + rs];
                }
                break;
            case GNO_V89_OP_ADD:
                if (src == GNO_V89_CONST_LANE) {
                    *bd += 1ULL;
                } else if (src < GNO_V89_CONST_LANE) {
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
            case GNO_V89_OP_SUB:
                if (src == GNO_V89_CONST_LANE) {
                    *bd -= 1ULL;
                } else if (src < GNO_V89_CONST_LANE) {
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
            case GNO_V89_OP_MAC:
                if (src == GNO_V89_CONST_LANE) {
                    *bd += imm;
                } else if (src < GNO_V89_CONST_LANE) {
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
            case GNO_V89_OP_SWAP:
                if (dst != src && src < GNO_V89_CONST_LANE) {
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

static inline void block_mul_acc_v89(
    const uint64_t * __restrict__ A,
    const uint64_t * __restrict__ B,
    uint64_t * __restrict__ C,
    uint32_t di, uint32_t dk, uint32_t dj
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

static void scc_mat_mul_v89(
    const SccTriPlan89 *plan,
    const SccAffineMat89 * __restrict__ P,
    const SccAffineMat89 * __restrict__ Q,
    SccAffineMat89 * __restrict__ R
) {
    memset(R->A, 0, (size_t)plan->pool_used * sizeof(uint64_t));
    memcpy(R->b, P->b, (size_t)plan->total_d * sizeof(uint64_t));

    for (uint32_t i = 0u; i < plan->n_sccs; i++) {
        uint32_t di = plan->sccs[i].d;
        uint64_t ri = plan->reach[i];
        uint64_t *rb = &R->b[plan->sccs[i].b_off];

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
                    block_mul_acc_v89(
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

static void apply_scc_triangular_dense_v89(
    const SccTriPlan89 *plan,
    const SccAffineMat89 * __restrict__ M,
    uint64_t * __restrict__ S,
    uint32_t cnt,
    uint32_t stride_B
) {
    for (int idx = (int)plan->n_sccs - 1; idx >= 0; idx--) {
        uint32_t i = (uint32_t)idx;
        const SccSpec89 *si = &plan->sccs[i];
        uint32_t di = si->d;
        if (di == 0u) continue;
        uint64_t ri = plan->reach[i];
        const uint64_t *bi = &M->b[si->b_off];

        if (di == 1u && ri == (1ULL << i)) {
            uint64_t a = M->A[plan->blk_off[i][i]];
            uint64_t c = bi[0];
            uint64_t *row = &S[(size_t)si->regs[0] * stride_B];
            for (uint32_t b = 0u; b < cnt; b++) row[b] = a * row[b] + c;
            continue;
        }

        uint8_t  in_regs[GNO_V89_DIM];
        uint32_t blk_col_start[GNO_V89_DIM];
        uint32_t blk_j[GNO_V89_DIM];
        uint32_t n_in_blks = 0u, total_in = 0u;

        uint64_t jm = ri;
        while (jm != 0ULL) {
            uint32_t j = (uint32_t)__builtin_ctzll(jm);
            const SccSpec89 *sj = &plan->sccs[j];
            blk_j[n_in_blks] = j;
            blk_col_start[n_in_blks] = total_in;
            for (uint32_t c = 0u; c < sj->d; c++) in_regs[total_in++] = sj->regs[c];
            n_in_blks++;
            jm &= (jm - 1ULL);
        }

        uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        __m512i tile_in[GNO_V89_DIM];
        for (; b + 8u <= cnt; b += 8u) {
            for (uint32_t c = 0u; c < total_in; c++) {
                tile_in[c] = _mm512_loadu_si512((const void *)&S[(size_t)in_regs[c] * stride_B + b]);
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
                _mm512_storeu_si512((void *)&S[(size_t)si->regs[r + 0u] * stride_B + b], a0);
                _mm512_storeu_si512((void *)&S[(size_t)si->regs[r + 1u] * stride_B + b], a1);
                _mm512_storeu_si512((void *)&S[(size_t)si->regs[r + 2u] * stride_B + b], a2);
                _mm512_storeu_si512((void *)&S[(size_t)si->regs[r + 3u] * stride_B + b], a3);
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
                _mm512_storeu_si512((void *)&S[(size_t)si->regs[r] * stride_B + b], a0);
            }
        }
#endif
        uint64_t s_in[GNO_V89_DIM];
        for (; b < cnt; b++) {
            for (uint32_t c = 0u; c < total_in; c++) s_in[c] = S[(size_t)in_regs[c] * stride_B + b];
            for (uint32_t r = 0u; r < di; r++) {
                uint64_t acc = bi[r];
                for (uint32_t nb = 0u; nb < n_in_blks; nb++) {
                    uint32_t j = blk_j[nb];
                    uint32_t dj = plan->sccs[j].d;
                    uint32_t cs = blk_col_start[nb];
                    const uint64_t *mr = &M->A[plan->blk_off[i][j] + r * dj];
                    for (uint32_t c = 0u; c < dj; c++) acc += mr[c] * s_in[cs + c];
                }
                S[(size_t)si->regs[r] * stride_B + b] = acc;
            }
        }
    }
}

static void apply_scc_triangular_indexed_v89(
    const SccTriPlan89 *plan,
    const SccAffineMat89 * __restrict__ M,
    uint64_t * __restrict__ S,
    uint32_t stride_B,
    const uint32_t * __restrict__ idx_arr,
    uint32_t cnt
) {
    for (int sidx = (int)plan->n_sccs - 1; sidx >= 0; sidx--) {
        uint32_t i = (uint32_t)sidx;
        const SccSpec89 *si = &plan->sccs[i];
        uint32_t di = si->d;
        if (di == 0u) continue;
        uint64_t ri = plan->reach[i];
        const uint64_t *bi = &M->b[si->b_off];

        if (di == 1u && ri == (1ULL << i)) {
            uint64_t a = M->A[plan->blk_off[i][i]];
            uint64_t c = bi[0];
            uint64_t *row = &S[(size_t)si->regs[0] * stride_B];
            for (uint32_t k = 0u; k < cnt; k++) {
                uint32_t lane = idx_arr[k];
                row[lane] = a * row[lane] + c;
            }
            continue;
        }

        uint8_t  in_regs[GNO_V89_DIM];
        uint32_t blk_col_start[GNO_V89_DIM];
        uint32_t blk_j[GNO_V89_DIM];
        uint32_t n_in_blks = 0u, total_in = 0u;

        uint64_t jm = ri;
        while (jm != 0ULL) {
            uint32_t j = (uint32_t)__builtin_ctzll(jm);
            const SccSpec89 *sj = &plan->sccs[j];
            blk_j[n_in_blks] = j;
            blk_col_start[n_in_blks] = total_in;
            for (uint32_t c = 0u; c < sj->d; c++) in_regs[total_in++] = sj->regs[c];
            n_in_blks++;
            jm &= (jm - 1ULL);
        }

        uint32_t k = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        __m512i tile_in[GNO_V89_DIM];
        for (; k + 8u <= cnt; k += 8u) {
            __m256i vidx = _mm256_loadu_si256((const __m256i *)&idx_arr[k]);
            for (uint32_t c = 0u; c < total_in; c++) {
                const long long *base_ptr = (const long long *)&S[(size_t)in_regs[c] * stride_B];
                tile_in[c] = _mm512_i32gather_epi64(vidx, base_ptr, 8);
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
                _mm512_i32scatter_epi64((void *)&S[(size_t)si->regs[r + 0u] * stride_B], vidx, a0, 8);
                _mm512_i32scatter_epi64((void *)&S[(size_t)si->regs[r + 1u] * stride_B], vidx, a1, 8);
                _mm512_i32scatter_epi64((void *)&S[(size_t)si->regs[r + 2u] * stride_B], vidx, a2, 8);
                _mm512_i32scatter_epi64((void *)&S[(size_t)si->regs[r + 3u] * stride_B], vidx, a3, 8);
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
                _mm512_i32scatter_epi64((void *)&S[(size_t)si->regs[r] * stride_B], vidx, a0, 8);
            }
        }
#endif
        uint64_t s_in[GNO_V89_DIM];
        for (; k < cnt; k++) {
            uint32_t lane = idx_arr[k];
            for (uint32_t c = 0u; c < total_in; c++) s_in[c] = S[(size_t)in_regs[c] * stride_B + lane];
            for (uint32_t r = 0u; r < di; r++) {
                uint64_t acc = bi[r];
                for (uint32_t nb = 0u; nb < n_in_blks; nb++) {
                    uint32_t j = blk_j[nb];
                    uint32_t dj = plan->sccs[j].d;
                    uint32_t cs = blk_col_start[nb];
                    const uint64_t *mr = &M->A[plan->blk_off[i][j] + r * dj];
                    for (uint32_t c = 0u; c < dj; c++) acc += mr[c] * s_in[cs + c];
                }
                S[(size_t)si->regs[r] * stride_B + lane] = acc;
            }
        }
    }
}

static void exec_direct_div_v89(
    const GnoV89Instr *body, uint32_t n_instr,
    const uint32_t *trip_counts,
    uint64_t * __restrict__ S, uint32_t B
) {
    uint64_t reg[GNO_V89_DIM];
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t tb = trip_counts[b];
        if (tb == 0u) continue;
        for (uint32_t r = 0u; r < GNO_V89_DIM; r++) reg[r] = S[(size_t)r * B + b];
        for (uint32_t t = 0u; t < tb; t++) {
            for (uint32_t k = 0u; k < n_instr; k++) {
                uint8_t op = body[k].op;
                uint32_t dst = body[k].dst;
                uint32_t src = body[k].src;
                uint64_t imm = body[k].imm;
                if (dst >= GNO_V89_CONST_LANE) continue;
                switch (op) {
                    case GNO_V89_OP_MOV:   if (src < GNO_V89_DIM) reg[dst] = reg[src]; break;
                    case GNO_V89_OP_ADD:   if (src < GNO_V89_DIM) reg[dst] += reg[src]; break;
                    case GNO_V89_OP_SUB:   if (src < GNO_V89_DIM) reg[dst] -= reg[src]; break;
                    case GNO_V89_OP_ADDI:  reg[dst] += imm; break;
                    case GNO_V89_OP_MULI:  reg[dst] *= imm; break;
                    case GNO_V89_OP_MAC:   if (src < GNO_V89_DIM) reg[dst] += imm * reg[src]; break;
                    case GNO_V89_OP_SWAP:
                        if (src < GNO_V89_CONST_LANE) {
                            uint64_t tmp = reg[dst]; reg[dst] = reg[src]; reg[src] = tmp;
                        }
                        break;
                    case GNO_V89_OP_LOADI: reg[dst] = imm; break;
                    default: break;
                }
            }
        }
        for (uint32_t r = 0u; r < GNO_V89_CONST_LANE; r++) S[(size_t)r * B + b] = reg[r];
    }
}

static void exec_simt_pred_v89(
    const GnoV89Instr *body, uint32_t n_instr,
    const uint32_t *trip_counts, uint32_t t_max,
    uint64_t * __restrict__ S, uint32_t B
) {
    for (uint32_t t = 0u; t < t_max; t++) {
        for (uint32_t k = 0u; k < n_instr; k++) {
            uint8_t op = body[k].op;
            uint32_t dst = body[k].dst;
            uint32_t src = body[k].src;
            uint64_t imm = body[k].imm;
            if (dst >= GNO_V89_CONST_LANE) continue;
            uint64_t *rd = &S[(size_t)dst * B];
            uint64_t *rs = (src < GNO_V89_DIM) ? &S[(size_t)src * B] : NULL;
            switch (op) {
                case GNO_V89_OP_MOV:
                    if (rs) for (uint32_t b = 0u; b < B; b++) if (t < trip_counts[b]) rd[b] = rs[b];
                    break;
                case GNO_V89_OP_ADD:
                    if (rs) for (uint32_t b = 0u; b < B; b++) if (t < trip_counts[b]) rd[b] += rs[b];
                    break;
                case GNO_V89_OP_SUB:
                    if (rs) for (uint32_t b = 0u; b < B; b++) if (t < trip_counts[b]) rd[b] -= rs[b];
                    break;
                case GNO_V89_OP_ADDI:
                    for (uint32_t b = 0u; b < B; b++) if (t < trip_counts[b]) rd[b] += imm;
                    break;
                case GNO_V89_OP_MULI:
                    for (uint32_t b = 0u; b < B; b++) if (t < trip_counts[b]) rd[b] *= imm;
                    break;
                case GNO_V89_OP_MAC:
                    if (rs) for (uint32_t b = 0u; b < B; b++) if (t < trip_counts[b]) rd[b] += imm * rs[b];
                    break;
                case GNO_V89_OP_SWAP:
                    if (rs && src < GNO_V89_CONST_LANE) {
                        for (uint32_t b = 0u; b < B; b++) {
                            if (t < trip_counts[b]) { uint64_t tmp = rd[b]; rd[b] = rs[b]; rs[b] = tmp; }
                        }
                    }
                    break;
                case GNO_V89_OP_LOADI:
                    for (uint32_t b = 0u; b < B; b++) if (t < trip_counts[b]) rd[b] = imm;
                    break;
                default:
                    break;
            }
        }
    }
}

static void exec_nonlinear_barrier_v89(
    const GnoV89Instr *prog, uint32_t n_instr,
    uint64_t * __restrict__ S, uint32_t B,
    uint64_t *dirty_mask_out
) {
    uint64_t dm = 0ULL;
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V89_CONST_LANE) continue;
        dm |= (1ULL << dst);
        uint64_t *rd = &S[(size_t)dst * B];
        uint64_t *rs = (src < GNO_V89_DIM) ? &S[(size_t)src * B] : NULL;
        switch (op) {
            case GNO_V89_OP_XOR:
                if (rs) for (uint32_t b = 0u; b < B; b++) rd[b] ^= rs[b];
                break;
            case GNO_V89_OP_SHR: {
                uint32_t sh = (uint32_t)(imm & 63ULL);
                for (uint32_t b = 0u; b < B; b++) rd[b] >>= sh;
                break;
            }
            case GNO_V89_OP_ANDI:
                for (uint32_t b = 0u; b < B; b++) rd[b] &= imm;
                break;
            case GNO_V89_OP_CMOV_NZ:
                if (rs) {
                    for (uint32_t b = 0u; b < B; b++) {
                        if (rs[b] != 0ULL) rd[b] = imm;
                    }
                }
                break;
            case GNO_V89_OP_ADD:
                if (rs) for (uint32_t b = 0u; b < B; b++) rd[b] += rs[b];
                break;
            case GNO_V89_OP_ADDI:
                for (uint32_t b = 0u; b < B; b++) rd[b] += imm;
                break;
            case GNO_V89_OP_MOV:
                if (rs) memcpy(rd, rs, (size_t)B * sizeof(uint64_t));
                break;
            case GNO_V89_OP_LOADI:
                for (uint32_t b = 0u; b < B; b++) rd[b] = imm;
                break;
            default:
                break;
        }
    }
    *dirty_mask_out |= dm;
}

/* Vectorized gather into contiguous S_sub for high gather-amplification graphs */
static void gather_active_v89(
    const SccTriPlan89 *plan, const uint64_t * __restrict__ S, uint32_t B,
    const uint32_t * __restrict__ idx, uint32_t cnt, uint64_t * __restrict__ S_sub
) {
    for (uint32_t a = 0u; a < plan->total_d; a++) {
        uint32_t r = plan->active_regs[a];
        const uint64_t *src = &S[(size_t)r * B];
        uint64_t *dst = &S_sub[(size_t)r * cnt];
        uint32_t j = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        for (; j + 8u <= cnt; j += 8u) {
            __m256i vidx = _mm256_loadu_si256((const __m256i *)&idx[j]);
            __m512i v = _mm512_i32gather_epi64(vidx, (const long long *)src, 8);
            _mm512_storeu_si512((void *)&dst[j], v);
        }
#endif
        for (; j < cnt; j++) dst[j] = src[idx[j]];
    }
}

static void scatter_active_v89(
    const SccTriPlan89 *plan, const uint64_t * __restrict__ S_sub, uint32_t cnt,
    const uint32_t * __restrict__ idx, uint64_t * __restrict__ S, uint32_t B
) {
    for (uint32_t a = 0u; a < plan->total_d; a++) {
        uint32_t r = plan->active_regs[a];
        const uint64_t *src = &S_sub[(size_t)r * cnt];
        uint64_t *dst = &S[(size_t)r * B];
        uint32_t j = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        for (; j + 8u <= cnt; j += 8u) {
            __m256i vidx = _mm256_loadu_si256((const __m256i *)&idx[j]);
            __m512i v = _mm512_loadu_si512((const void *)&src[j]);
            _mm512_i32scatter_epi64((void *)dst, vidx, v, 8);
        }
#endif
        for (; j < cnt; j++) dst[idx[j]] = src[j];
    }
}

static void exec_scc_dyadic_v89(
    const SccTriPlan89 *plan,
    const SccAffineMat89 *basis,
    uint32_t n_bits,
    const uint32_t *trip_counts,
    Scratch89 *sc,
    uint32_t B,
    int do_fused,
    GnoV89BenchResult *acc
) {
    uint64_t *S = sc->S;
    uint64_t *S_sub = sc->S_sub;
    uint32_t *idx_buf = sc->idx_buf;
    for (uint32_t p = 0u; p < n_bits; p++) {
        uint32_t mask = 1u << p;
        uint32_t cnt = 0u;
        for (uint32_t b = 0u; b < B; b++) {
            if (trip_counts[b] & mask) idx_buf[cnt++] = b;
        }
        if (cnt == 0u) continue;
        if (cnt == B) {
            apply_scc_triangular_dense_v89(plan, &basis[p], S, B, B);
        } else if (do_fused) {
            apply_scc_triangular_indexed_v89(plan, &basis[p], S, B, idx_buf, cnt);
            acc->n_apply_fused++;
        } else {
            gather_active_v89(plan, S, B, idx_buf, cnt, S_sub);
            apply_scc_triangular_dense_v89(plan, &basis[p], S_sub, cnt, cnt);
            scatter_active_v89(plan, S_sub, cnt, idx_buf, S, B);
            acc->n_apply_staged++;
        }
    }
}

static void radix_sort_trips_v89(TripLane89 *arr, TripLane89 *tmp, uint32_t n) {
    uint32_t cnt[256];
    memset(cnt, 0, sizeof(cnt));
    for (uint32_t i = 0u; i < n; i++) cnt[arr[i].t & 0xFFu]++;
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < 256u; i++) { uint32_t c = cnt[i]; cnt[i] = sum; sum += c; }
    for (uint32_t i = 0u; i < n; i++) tmp[cnt[arr[i].t & 0xFFu]++] = arr[i];

    memset(cnt, 0, sizeof(cnt));
    for (uint32_t i = 0u; i < n; i++) cnt[(tmp[i].t >> 8) & 0xFFu]++;
    sum = 0u;
    for (uint32_t i = 0u; i < 256u; i++) { uint32_t c = cnt[i]; cnt[i] = sum; sum += c; }
    for (uint32_t i = 0u; i < n; i++) arr[cnt[(tmp[i].t >> 8) & 0xFFu]++] = tmp[i];
}

static int bcache_contains_v89(const BucketCache89 *bc, uint32_t tu) {
    if (!bc) return 0;
    for (uint32_t i = 0u; i < bc->count; i++) {
        if ((uint32_t)bc->keys[i] == tu) return 1;
    }
    return 0;
}

static int seen_filter_check_and_mark_v89(SegCache89 *cache, uint32_t tu) {
    for (uint32_t i = 0u; i < cache->seen_cnt; i++) {
        if ((uint32_t)cache->seen_keys[i] == tu) return 1; /* already seen -> 2nd hit! */
    }
    if (cache->seen_cnt < GNO_V89_SEEN_FILTER_CAP) {
        cache->seen_keys[cache->seen_cnt++] = (uint16_t)tu;
    } else {
        cache->seen_keys[cache->seen_cursor & (GNO_V89_SEEN_FILTER_CAP - 1u)] = (uint16_t)tu;
        cache->seen_cursor++;
    }
    return 0; /* 1st occurrence -> do not allocate/admit yet */
}

static const SccAffineMat89 *bcache_get_or_compose_v89(
    SegCache89 *cache,
    const SccTriPlan89 *plan,
    const SccAffineMat89 *basis,
    uint32_t n_bits,
    uint32_t tu,
    Scratch89 *sc,
    int use_freq_gate,
    GnoV89BenchResult *acc
) {
    /* Fast hit check if cache already allocated */
    if (cache->bcache) {
        BucketCache89 *bc = cache->bcache;
        for (uint32_t i = 0u; i < bc->count; i++) {
            if ((uint32_t)bc->keys[i] == tu) {
                bc->lru[i] = ++bc->clock;
                acc->bucket_mat_hits++;
                return &bc->mats[i];
            }
        }
    }

    /* 2-hit frequency gate: skip allocation/caching on 1st occurrence of tu */
    if (use_freq_gate && !seen_filter_check_and_mark_v89(cache, tu)) {
        return NULL;
    }

    if (!cache->bcache) {
        cache->bcache = (BucketCache89 *)calloc(1u, sizeof(BucketCache89));
        if (!cache->bcache) return NULL;
        acc->bucket_cache_allocs++;
    }
    BucketCache89 *bc = cache->bcache;

    uint32_t slot = 0u;
    if (bc->count < GNO_V89_BUCKET_CACHE_CAP) {
        slot = bc->count++;
    } else {
        uint32_t best_lru = bc->lru[0];
        for (uint32_t i = 1u; i < GNO_V89_BUCKET_CACHE_CAP; i++) {
            if (bc->lru[i] < best_lru) {
                best_lru = bc->lru[i];
                slot = i;
            }
        }
    }

    const size_t a_bytes = (size_t)plan->pool_used * sizeof(uint64_t);
    const size_t b_bytes = (size_t)plan->total_d * sizeof(uint64_t);
    SccAffineMat89 *dst_m = &bc->mats[slot];
    SccAffineMat89 *mul_tmp = sc->mul_tmp;
    int has_acc = 0;
    for (uint32_t p = 0u; p < n_bits; p++) {
        if (tu & (1u << p)) {
            if (!has_acc) {
                memcpy(dst_m->A, basis[p].A, a_bytes);
                memcpy(dst_m->b, basis[p].b, b_bytes);
                has_acc = 1;
            } else {
                scc_mat_mul_v89(plan, &basis[p], dst_m, mul_tmp);
                memcpy(dst_m->A, mul_tmp->A, a_bytes);
                memcpy(dst_m->b, mul_tmp->b, b_bytes);
                acc->bucket_muls_executed++;
            }
        }
    }
    bc->keys[slot] = (uint16_t)tu;
    bc->lru[slot] = ++bc->clock;
    return dst_m;
}

static void exec_scc_bucket_v89(
    SegCache89 *cache,
    const SccTriPlan89 *plan,
    const SccAffineMat89 *basis,
    uint32_t n_bits,
    const uint32_t *trip_counts,
    Scratch89 *sc,
    uint32_t B,
    int use_bucket_cache,
    int use_freq_gate,
    int do_fused,
    GnoV89BenchResult *acc
) {
    TripLane89 *arr = sc->arr;
    TripLane89 *tmp = sc->tmp;
    SccAffineMat89 *acc_m = sc->acc_m;
    SccAffineMat89 *mul_tmp = sc->mul_tmp;
    uint64_t *S = sc->S;
    uint64_t *S_sub = sc->S_sub;
    uint32_t *idx_buf = sc->idx_buf;

    uint32_t nz = 0u;
    for (uint32_t b = 0u; b < B; b++) {
        if (trip_counts[b] > 0u) {
            arr[nz].t = (uint16_t)trip_counts[b];
            arr[nz].lane = b;
            nz++;
        }
    }
    if (nz > 1u) radix_sort_trips_v89(arr, tmp, nz);

    const size_t a_bytes = (size_t)plan->pool_used * sizeof(uint64_t);
    const size_t b_bytes = (size_t)plan->total_d * sizeof(uint64_t);

    uint32_t pos = 0u;
    while (pos < nz) {
        uint32_t tu = arr[pos].t;
        uint32_t end = pos + 1u;
        while (end < nz && arr[end].t == tu) end++;
        uint32_t cnt = end - pos;

        const SccAffineMat89 *use_mat = NULL;
        if ((tu & (tu - 1u)) == 0u) {
            uint32_t p = (uint32_t)__builtin_ctz(tu);
            use_mat = &basis[p];
        } else if (use_bucket_cache) {
            use_mat = bcache_get_or_compose_v89(cache, plan, basis, n_bits, tu, sc, use_freq_gate, acc);
        }
        if (!use_mat) {
            int has_acc = 0;
            for (uint32_t p = 0u; p < n_bits; p++) {
                if (tu & (1u << p)) {
                    if (!has_acc) {
                        memcpy(acc_m->A, basis[p].A, a_bytes);
                        memcpy(acc_m->b, basis[p].b, b_bytes);
                        has_acc = 1;
                    } else {
                        scc_mat_mul_v89(plan, &basis[p], acc_m, mul_tmp);
                        memcpy(acc_m->A, mul_tmp->A, a_bytes);
                        memcpy(acc_m->b, mul_tmp->b, b_bytes);
                        acc->bucket_muls_executed++;
                    }
                }
            }
            use_mat = acc_m;
        }

        if (cnt == B) {
            apply_scc_triangular_dense_v89(plan, use_mat, S, B, B);
        } else {
            for (uint32_t j = 0u; j < cnt; j++) idx_buf[j] = arr[pos + j].lane;
            if (do_fused) {
                apply_scc_triangular_indexed_v89(plan, use_mat, S, B, idx_buf, cnt);
                acc->n_apply_fused++;
            } else {
                gather_active_v89(plan, S, B, idx_buf, cnt, S_sub);
                apply_scc_triangular_dense_v89(plan, use_mat, S_sub, cnt, cnt);
                scatter_active_v89(plan, S_sub, cnt, idx_buf, S, B);
                acc->n_apply_staged++;
            }
        }
        pos = end;
    }
}

static void init_state_v89(uint64_t *S, uint32_t B, uint32_t seed) {
    uint64_t rng = (uint64_t)seed * 0x9e3779b97f4a7c15ULL + 1ULL;
    for (uint32_t r = 0u; r < GNO_V89_CONST_LANE; r++) {
        uint64_t *row = &S[(size_t)r * B];
        for (uint32_t b = 0u; b < B; b++) row[b] = splitmix64_v89(&rng);
    }
    for (uint32_t b = 0u; b < B; b++) S[(size_t)GNO_V89_CONST_LANE * B + b] = 1ULL;
}

static uint64_t hash_state_v89(const uint64_t *S, size_t words) {
    uint64_t x = 0ULL;
    for (size_t i = 0u; i < words; i++) {
        x ^= S[i] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
    }
    return x;
}

static void extract_dyn_trips_v89(
    const GnoV89Segment *seg,
    const uint64_t *S,
    uint32_t B,
    uint32_t *out_trips
) {
    uint32_t treg = (seg->trip_reg < GNO_V89_DIM) ? seg->trip_reg : 0u;
    const uint64_t *trow = &S[(size_t)treg * B];
    const uint64_t *prow = (seg->pred_reg < GNO_V89_CONST_LANE)
                           ? &S[(size_t)seg->pred_reg * B] : NULL;
    uint32_t sh = (uint32_t)(seg->trip_shift & 63u);
    uint64_t mask = (uint64_t)seg->trip_mask;
    uint32_t bias = seg->trip_bias;
    for (uint32_t b = 0u; b < B; b++) {
        if (prow && prow[b] == 0ULL) {
            out_trips[b] = 0u;
        } else {
            uint64_t v = ((trow[b] >> sh) & mask) + (uint64_t)bias;
            out_trips[b] = (v > 65535ULL) ? 65535u : (uint32_t)v;
        }
    }
}

static int run_linear_segment_v89(
    const GnoV89Instr *body,
    uint32_t n_instr,
    const uint32_t *trip_counts,
    uint32_t batch_size,
    uint32_t mode,
    const GnoV89CostParams *cp,
    SegCache89 *cache,
    Scratch89 *sc,
    uint64_t *dirty_mask_io,
    GnoV89BenchResult *acc
) {
    const int use_bucket_cache = (mode == GNO_V89_MODE_V88_FULL ||
                                  mode == GNO_V89_MODE_V89_AMP_ONLY ||
                                  mode == GNO_V89_MODE_V89_GATE_ONLY ||
                                  mode == GNO_V89_MODE_V89_FULL ||
                                  mode == GNO_V89_MODE_SCC_BUCKET_ADAPT);
    const int use_freq_gate = (mode == GNO_V89_MODE_V89_GATE_ONLY ||
                               mode == GNO_V89_MODE_V89_FULL ||
                               mode == GNO_V89_MODE_SCC_BUCKET_ADAPT);
    const int use_amp_dispatch = (mode == GNO_V89_MODE_V89_AMP_ONLY ||
                                  mode == GNO_V89_MODE_V89_FULL ||
                                  mode == GNO_V89_MODE_SCC_DYADIC_ADAPT ||
                                  mode == GNO_V89_MODE_SCC_BUCKET_ADAPT);
    const int always_fused = (mode == GNO_V89_MODE_V88_FULL ||
                              mode == GNO_V89_MODE_V89_GATE_ONLY);
    const int is_auto = (mode == GNO_V89_MODE_V87_CACHED ||
                         mode == GNO_V89_MODE_V88_FULL ||
                         mode == GNO_V89_MODE_V89_AMP_ONLY ||
                         mode == GNO_V89_MODE_V89_GATE_ONLY ||
                         mode == GNO_V89_MODE_V89_FULL);

    if (mode == GNO_V89_MODE_DIRECT_DIV || mode == GNO_V89_MODE_SIMT_PRED) {
        uint32_t t_max = 0u;
        uint64_t sum_t = 0ULL;
        for (uint32_t b = 0u; b < batch_size; b++) {
            uint32_t tb = trip_counts[b];
            if (tb > 65535u) return -3;
            if (tb > t_max) t_max = tb;
            sum_t += (uint64_t)tb;
        }
        *dirty_mask_io |= scan_dirty_mask_fast_v89(body, n_instr);
        double te0 = now_us_v89();
        if (mode == GNO_V89_MODE_DIRECT_DIV) {
            exec_direct_div_v89(body, n_instr, trip_counts, sc->S, batch_size);
            acc->n_tier_direct++;
        } else {
            exec_simt_pred_v89(body, n_instr, trip_counts, t_max, sc->S, batch_size);
            acc->n_tier_simt++;
        }
        acc->exec_us += now_us_v89() - te0;
        acc->mode_selected = mode;
        acc->n_linear_execs++;
        if (t_max > acc->t_max) acc->t_max = t_max;
        acc->sum_eff_ops += (uint64_t)n_instr * sum_t;
        return 0;
    }

    double tc0 = now_us_v89();
    uint32_t t_max = 0u, n_nonzero = 0u;
    uint64_t sum_t = 0ULL, sum_popc = 0ULL;
    uint32_t uniq_vals[64];
    uint32_t n_uniq = 0u;
    int uniq_overflow = 0;
    uint32_t cap = (cp->max_bucket_u <= 64u) ? cp->max_bucket_u : 64u;

    for (uint32_t b = 0u; b < batch_size; b++) {
        uint32_t tb = trip_counts[b];
        if (tb > 65535u) return -3;
        if (tb == 0u) continue;
        n_nonzero++;
        if (tb > t_max) t_max = tb;
        sum_t += (uint64_t)tb;
        sum_popc += (uint64_t)__builtin_popcount(tb);
        if (!uniq_overflow) {
            int found = 0;
            for (uint32_t u = 0u; u < n_uniq; u++) {
                if (uniq_vals[u] == tb) { found = 1; break; }
            }
            if (!found) {
                if (n_uniq < cap) uniq_vals[n_uniq++] = tb;
                else uniq_overflow = 1;
            }
        }
    }

    if (cache->plan_ready) {
        acc->plan_cache_hits++;
    } else {
        scan_scc_triangular_v89(body, n_instr, &cache->plan);
        cache->plan_ready = 1u;
    }
    SccTriPlan89 *plan = &cache->plan;
    double t_scan = now_us_v89() - tc0;

    *dirty_mask_io |= plan->active_mask;

    uint32_t n_bits = (t_max > 0u) ? (32u - (uint32_t)__builtin_clz(t_max)) : 0u;
    uint32_t sel = mode;
    double seg_compile = 0.0, seg_exec = 0.0;

    if (is_auto) {
        seg_compile += t_scan;
        if (t_max == 0u || plan->total_d == 0u) {
            sel = GNO_V89_MODE_DIRECT_DIV;
        } else {
            uint64_t cost_direct = sum_t * (uint64_t)n_instr * 1000ULL;
            uint64_t cost_simt   = (uint64_t)t_max * (uint64_t)batch_size * (uint64_t)n_instr * (uint64_t)cp->w_simt_milli;

            uint32_t cached_b = cache->cached_bits;
            uint64_t basis_muls = 0ULL;
            if (n_bits > cached_b) {
                basis_muls = (cached_b == 0u) ? (uint64_t)(n_bits - 1u) : (uint64_t)(n_bits - cached_b);
            }
            uint64_t per_lane_apply = plan->apply_macs * (uint64_t)cp->w_apply_milli +
                                      2ULL * (uint64_t)plan->total_d * (uint64_t)cp->w_gather_milli;
            uint64_t cost_dyadic = basis_muls * plan->sq_macs * (uint64_t)cp->w_sq_milli +
                                   sum_popc * per_lane_apply;

            uint64_t cost_bucket = ~0ULL;
            if (!uniq_overflow && n_uniq > 0u) {
                uint64_t extra_muls = 0ULL;
                for (uint32_t u = 0u; u < n_uniq; u++) {
                    uint32_t tu = uniq_vals[u];
                    uint32_t pc = (uint32_t)__builtin_popcount(tu);
                    if (pc > 1u && !(use_bucket_cache && bcache_contains_v89(cache->bcache, tu))) {
                        extra_muls += (uint64_t)(pc - 1u);
                    }
                }
                cost_bucket = (basis_muls + extra_muls) * plan->sq_macs * (uint64_t)cp->w_sq_milli +
                              (uint64_t)n_nonzero * per_lane_apply;
            }

            uint64_t best_c = cost_direct;
            sel = GNO_V89_MODE_DIRECT_DIV;
            if (cost_simt < best_c)   { best_c = cost_simt;   sel = GNO_V89_MODE_SIMT_PRED; }
            if (cost_dyadic < best_c) { best_c = cost_dyadic; sel = GNO_V89_MODE_SCC_DYADIC_ADAPT; }
            if (cost_bucket < best_c) { sel = GNO_V89_MODE_SCC_BUCKET_ADAPT; }
        }
    }

    int do_fused = 0;
    if (always_fused) {
        do_fused = 1;
    } else if (use_amp_dispatch) {
        do_fused = (plan->gather_amp_milli <= cp->max_gather_amp_milli) ? 1 : 0;
    }

    if (sel == GNO_V89_MODE_DIRECT_DIV) {
        double te0 = now_us_v89();
        exec_direct_div_v89(body, n_instr, trip_counts, sc->S, batch_size);
        seg_exec = now_us_v89() - te0;
        acc->n_tier_direct++;
    } else if (sel == GNO_V89_MODE_SIMT_PRED) {
        double te0 = now_us_v89();
        exec_simt_pred_v89(body, n_instr, trip_counts, t_max, sc->S, batch_size);
        seg_exec = now_us_v89() - te0;
        acc->n_tier_simt++;
    } else if (t_max > 0u && plan->total_d > 0u) {
        double tf0 = now_us_v89();
        if (!cache->basis) {
            cache->basis = (SccAffineMat89 *)malloc((size_t)GNO_V89_MAX_BITS * sizeof(SccAffineMat89));
            if (!cache->basis) return -2;
        }
        SccAffineMat89 *basis = cache->basis;
        if (n_bits <= cache->cached_bits) {
            acc->basis_cache_hits++;
        } else {
            uint32_t start_p = cache->cached_bits;
            if (start_p == 0u) {
                fuse_scc_linear_v89(body, n_instr, plan, &basis[0]);
                start_p = 1u;
            }
            for (uint32_t p = start_p; p < n_bits; p++) {
                scc_mat_mul_v89(plan, &basis[p - 1u], &basis[p - 1u], &basis[p]);
                acc->basis_muls_executed++;
            }
            cache->cached_bits = n_bits;
        }
        double t_fuse = now_us_v89() - tf0;
        seg_compile += is_auto ? t_fuse : (t_scan + t_fuse);

        double te0 = now_us_v89();
        if (sel == GNO_V89_MODE_SCC_BUCKET_ADAPT) {
            exec_scc_bucket_v89(
                cache, plan, basis, n_bits, trip_counts, sc, batch_size,
                use_bucket_cache, use_freq_gate, do_fused, acc
            );
            acc->n_tier_bucket++;
        } else {
            exec_scc_dyadic_v89(plan, basis, n_bits, trip_counts, sc, batch_size, do_fused, acc);
            acc->n_tier_dyadic++;
        }
        seg_exec = now_us_v89() - te0;
    }

    acc->mode_selected = sel;
    acc->n_linear_execs++;
    acc->active_dim = plan->total_d;
    acc->n_sccs = plan->n_sccs;
    acc->max_scc_dim = plan->max_d;
    acc->gather_amp_milli = plan->gather_amp_milli;
    if (t_max > acc->t_max) acc->t_max = t_max;
    acc->sum_eff_ops += (uint64_t)n_instr * sum_t;
    acc->compile_us += seg_compile;
    acc->exec_us += seg_exec;
    return 0;
}

int gno_v89_run_multi_epoch(
    const GnoV89Instr *instrs,
    uint32_t total_instrs,
    const GnoV89Segment *segments,
    uint32_t n_segments,
    const uint32_t *all_trip_counts,
    uint32_t batch_size,
    uint32_t n_epochs,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    const GnoV89CostParams *cost_params,
    GnoV89BenchResult *out
) {
    if (!instrs || !segments || !out || batch_size == 0u || n_segments == 0u || n_epochs == 0u) return -1;
    memset(out, 0, sizeof(*out));
    GnoV89CostParams cp;
    if (cost_params) cp = *cost_params;
    else gno_v89_default_cost_params(&cp);

    const uint32_t D = GNO_V89_DIM;
    size_t words = (size_t)D * batch_size;
    size_t bytes = ((words * sizeof(uint64_t) + 63u) & ~(size_t)63u);

    Scratch89 sc;
    memset(&sc, 0, sizeof(sc));
    sc.S         = (uint64_t *)aligned_alloc(64, bytes);
    sc.S_snap    = (uint64_t *)aligned_alloc(64, bytes);
    sc.S_sub     = (uint64_t *)aligned_alloc(64, bytes);
    sc.idx_buf   = (uint32_t *)malloc((size_t)batch_size * sizeof(uint32_t));
    sc.dyn_trips = (uint32_t *)malloc((size_t)batch_size * sizeof(uint32_t));
    sc.arr       = (TripLane89 *)malloc((size_t)batch_size * sizeof(TripLane89));
    sc.tmp       = (TripLane89 *)malloc((size_t)batch_size * sizeof(TripLane89));
    sc.acc_m     = (SccAffineMat89 *)malloc(sizeof(SccAffineMat89));
    sc.mul_tmp   = (SccAffineMat89 *)malloc(sizeof(SccAffineMat89));

    SegCache89 *caches = (SegCache89 *)calloc((size_t)n_segments, sizeof(SegCache89));
    if (!sc.S || !sc.S_snap || !sc.S_sub || !sc.idx_buf || !sc.dyn_trips ||
        !sc.arr || !sc.tmp || !sc.acc_m || !sc.mul_tmp || !caches) {
        free(sc.S); free(sc.S_snap); free(sc.S_sub); free(sc.idx_buf); free(sc.dyn_trips);
        free(sc.arr); free(sc.tmp); free(sc.acc_m); free(sc.mul_tmp); free(caches);
        return -2;
    }

    init_state_v89(sc.S, batch_size, seed);

    int rc = 0;
    for (uint32_t ep = 0u; ep < n_epochs; ep++) {
        if (tx_abort_every > 0u) {
            memcpy(sc.S_snap, sc.S, words * sizeof(uint64_t));
        }
        uint64_t dirty_mask = 0ULL;
        for (uint32_t s = 0u; s < n_segments; s++) {
            const GnoV89Segment *seg = &segments[s];
            if (seg->instr_offset + seg->n_instr > total_instrs) {
                rc = -4;
                goto cleanup;
            }
            const GnoV89Instr *body = &instrs[seg->instr_offset];
            if (seg->kind == GNO_V89_SEG_NONLINEAR_BARRIER) {
                double te0 = now_us_v89();
                exec_nonlinear_barrier_v89(body, seg->n_instr, sc.S, batch_size, &dirty_mask);
                out->exec_us += now_us_v89() - te0;
                out->sum_eff_ops += (uint64_t)seg->n_instr * (uint64_t)batch_size;
            } else {
                const uint32_t *tc = NULL;
                if (seg->kind == GNO_V89_SEG_LINEAR_DYN_REG) {
                    double td0 = now_us_v89();
                    extract_dyn_trips_v89(seg, sc.S, batch_size, sc.dyn_trips);
                    out->exec_us += now_us_v89() - td0;
                    tc = sc.dyn_trips;
                } else {
                    if (!all_trip_counts) { rc = -1; goto cleanup; }
                    tc = &all_trip_counts[seg->trip_offset];
                }
                rc = run_linear_segment_v89(
                    body, seg->n_instr, tc, batch_size, mode, &cp,
                    &caches[s], &sc, &dirty_mask, out
                );
                if (rc != 0) goto cleanup;
            }
        }

        if (tx_abort_every > 0u && dirty_mask != 0ULL) {
            uint8_t dirty_regs[GNO_V89_DIM];
            uint32_t nd = 0u;
            uint64_t dm = dirty_mask;
            while (dm != 0ULL) {
                dirty_regs[nd++] = (uint8_t)__builtin_ctzll(dm);
                dm &= (dm - 1ULL);
            }
            uint32_t abort_phase = ep % tx_abort_every;
            for (uint32_t b = abort_phase; b < batch_size; b += tx_abort_every) {
                for (uint32_t i = 0u; i < nd; i++) {
                    uint32_t r = dirty_regs[i];
                    sc.S[(size_t)r * batch_size + b] = sc.S_snap[(size_t)r * batch_size + b];
                }
            }
        }
    }

    out->mode_requested = mode;
    out->n_epochs = n_epochs;
    out->n_segments = n_segments;
    out->n_instr_total = total_instrs;
    out->batch_size = batch_size;
    out->total_us = out->compile_us + out->exec_us;
    out->g_eff_ops_per_sec = (out->total_us > 0.0)
                             ? ((double)out->sum_eff_ops / (out->total_us * 1e3))
                             : 0.0;
    out->state_xor_64 = hash_state_v89(sc.S, words);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif

cleanup:
    for (uint32_t s = 0u; s < n_segments; s++) {
        free(caches[s].basis);
        free(caches[s].bcache);
    }
    free(caches);
    free(sc.S); free(sc.S_snap); free(sc.S_sub); free(sc.idx_buf); free(sc.dyn_trips);
    free(sc.arr); free(sc.tmp); free(sc.acc_m); free(sc.mul_tmp);
    return rc;
}
