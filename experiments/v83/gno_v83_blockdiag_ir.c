#define _POSIX_C_SOURCE 200809L
#include "gno_v83_blockdiag_ir.h"

#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static inline int is_linear_op_v83(uint8_t op) {
    return op <= GNO_V83_OP_LOADI;
}

static inline uint32_t ilog2_ceil_v83(uint32_t x) {
    uint32_t r = 0u;
    uint32_t v = (x > 1u) ? (x - 1u) : 0u;
    while (v > 0u) { v >>= 1u; r++; }
    return (r > 0u) ? r : 1u;
}

typedef struct {
    uint32_t d;                         /* mutable registers in this block */
    uint32_t ds;                        /* d + 1 */
    uint32_t pool_offset;               /* offset into dense_pool[4096] */
    uint8_t  active_regs[GNO_V83_DIM];  /* compact idx -> architectural reg */
} BlockSpec;

typedef struct {
    uint32_t  n_blocks;
    uint32_t  total_d;
    uint32_t  max_d;
    uint64_t  sum_d2;                   /* sum_c d_c * (d_c + 1) */
    uint64_t  sum_d3;                   /* sum_c (d_c + 1)^3 */
    uint8_t   reg_to_block[GNO_V83_DIM];
    uint8_t   reg_to_local[GNO_V83_DIM];
    BlockSpec blocks[GNO_V83_DIM];
} BlockDiagPlan;

static inline uint8_t uf_find(uint8_t *parent, uint8_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static inline void uf_union(uint8_t *parent, uint8_t a, uint8_t b) {
    uint8_t ra = uf_find(parent, a);
    uint8_t rb = uf_find(parent, b);
    if (ra != rb) {
        if (ra < rb) parent[rb] = ra;
        else parent[ra] = rb;
    }
}

/* O(K * alpha(63)) Union-Find WCC decomposition into algebraically decoupled blocks */
static void scan_wcc_blocks(const GnoV83Instr *prog, uint32_t n_instr, BlockDiagPlan *plan) {
    uint8_t parent[GNO_V83_CONST_LANE];
    for (uint32_t r = 0u; r < GNO_V83_CONST_LANE; r++) parent[r] = (uint8_t)r;

    uint64_t active_mask = 0ULL;
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        if (dst >= GNO_V83_CONST_LANE) continue;
        active_mask |= (1ULL << dst);
        if (op == GNO_V83_OP_MOV || op == GNO_V83_OP_ADD ||
            op == GNO_V83_OP_SUB || op == GNO_V83_OP_MAC ||
            op == GNO_V83_OP_SWAP) {
            if (src < GNO_V83_CONST_LANE) {
                active_mask |= (1ULL << src);
                uf_union(parent, (uint8_t)dst, (uint8_t)src);
            }
        }
    }

    memset(plan->reg_to_block, 0xFF, sizeof(plan->reg_to_block));
    memset(plan->reg_to_local, 0xFF, sizeof(plan->reg_to_local));
    uint8_t root_to_block[GNO_V83_CONST_LANE];
    memset(root_to_block, 0xFF, sizeof(root_to_block));

    plan->n_blocks = 0u;
    plan->total_d = 0u;
    plan->max_d = 0u;
    plan->sum_d2 = 0ULL;
    plan->sum_d3 = 0ULL;

    uint64_t m = active_mask;
    while (m != 0ULL) {
        uint32_t r = (uint32_t)__builtin_ctzll(m);
        uint8_t root = uf_find(parent, (uint8_t)r);
        uint8_t bi = root_to_block[root];
        if (bi == 0xFFu) {
            bi = (uint8_t)plan->n_blocks++;
            root_to_block[root] = bi;
            plan->blocks[bi].d = 0u;
        }
        BlockSpec *blk = &plan->blocks[bi];
        uint32_t loc = blk->d++;
        blk->active_regs[loc] = (uint8_t)r;
        plan->reg_to_block[r] = bi;
        plan->reg_to_local[r] = (uint8_t)loc;
        plan->total_d++;
        m &= (m - 1ULL);
    }

    uint32_t offset = 0u;
    for (uint32_t b = 0u; b < plan->n_blocks; b++) {
        BlockSpec *blk = &plan->blocks[b];
        blk->ds = blk->d + 1u;
        blk->active_regs[blk->d] = (uint8_t)GNO_V83_CONST_LANE;
        blk->pool_offset = offset;
        offset += blk->ds * blk->ds;
        if (blk->d > plan->max_d) plan->max_d = blk->d;
        plan->sum_d2 += (uint64_t)blk->d * (uint64_t)blk->ds;
        plan->sum_d3 += (uint64_t)blk->ds * (uint64_t)blk->ds * (uint64_t)blk->ds;
    }
}

/* Single monolithic subspace plan (v8.2 baseline for head-to-head AB/BA comparison) */
static void scan_monolithic_subspace(const GnoV83Instr *prog, uint32_t n_instr, BlockDiagPlan *plan) {
    uint64_t active_mask = 0ULL;
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        if (dst >= GNO_V83_CONST_LANE) continue;
        active_mask |= (1ULL << dst);
        if (op == GNO_V83_OP_MOV || op == GNO_V83_OP_ADD ||
            op == GNO_V83_OP_SUB || op == GNO_V83_OP_MAC ||
            op == GNO_V83_OP_SWAP) {
            if (src < GNO_V83_CONST_LANE) active_mask |= (1ULL << src);
        }
    }
    memset(plan->reg_to_block, 0xFF, sizeof(plan->reg_to_block));
    memset(plan->reg_to_local, 0xFF, sizeof(plan->reg_to_local));
    if (active_mask == 0ULL) {
        plan->n_blocks = 0u; plan->total_d = 0u; plan->max_d = 0u;
        plan->sum_d2 = 0ULL; plan->sum_d3 = 0ULL;
        return;
    }
    plan->n_blocks = 1u;
    BlockSpec *blk = &plan->blocks[0];
    blk->d = 0u;
    uint64_t m = active_mask;
    while (m != 0ULL) {
        uint32_t r = (uint32_t)__builtin_ctzll(m);
        uint32_t loc = blk->d++;
        blk->active_regs[loc] = (uint8_t)r;
        plan->reg_to_block[r] = 0u;
        plan->reg_to_local[r] = (uint8_t)loc;
        m &= (m - 1ULL);
    }
    blk->ds = blk->d + 1u;
    blk->active_regs[blk->d] = (uint8_t)GNO_V83_CONST_LANE;
    blk->pool_offset = 0u;
    plan->total_d = blk->d;
    plan->max_d = blk->d;
    plan->sum_d2 = (uint64_t)blk->d * (uint64_t)blk->ds;
    plan->sum_d3 = (uint64_t)blk->ds * (uint64_t)blk->ds * (uint64_t)blk->ds;
}

/* Compile-time D=64 constant-stride fast path (eliminates v8.2 dynamic-stride compile overhead) */
static void fuse_full64_const_stride(const GnoV83Instr *prog, uint32_t n_instr, uint64_t * __restrict__ M) {
    const uint32_t D = 64u;
    memset(M, 0, D * D * sizeof(uint64_t));
    for (uint32_t i = 0u; i < D; i++) M[i * D + i] = 1ULL;

    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V83_CONST_LANE) continue;
        uint64_t *rd = &M[dst * 64u];
        switch (op) {
            case GNO_V83_OP_MOV:
                if (dst != src && src < 64u) memcpy(rd, &M[src * 64u], 64u * sizeof(uint64_t));
                break;
            case GNO_V83_OP_ADD:
                if (src < 64u) {
                    const uint64_t *rs = &M[src * 64u];
                    for (uint32_t c = 0u; c < 64u; c++) rd[c] += rs[c];
                }
                break;
            case GNO_V83_OP_SUB:
                if (src < 64u) {
                    const uint64_t *rs = &M[src * 64u];
                    for (uint32_t c = 0u; c < 64u; c++) rd[c] -= rs[c];
                }
                break;
            case GNO_V83_OP_ADDI:
                rd[63u] += imm;
                break;
            case GNO_V83_OP_MULI:
                for (uint32_t c = 0u; c < 64u; c++) rd[c] *= imm;
                break;
            case GNO_V83_OP_MAC:
                if (src < 64u) {
                    const uint64_t *rs = &M[src * 64u];
                    for (uint32_t c = 0u; c < 64u; c++) rd[c] += imm * rs[c];
                }
                break;
            case GNO_V83_OP_SWAP:
                if (dst != src && src < 63u) {
                    uint64_t *rm = &M[src * 64u];
                    for (uint32_t c = 0u; c < 64u; c++) { uint64_t t = rd[c]; rd[c] = rm[c]; rm[c] = t; }
                }
                break;
            case GNO_V83_OP_LOADI:
                memset(rd, 0, 64u * sizeof(uint64_t));
                rd[63u] = imm;
                break;
            default:
                break;
        }
    }
}

/* Single-pass multi-block algebraic fusion over Z/2^64Z */
static void fuse_blockdiag_linear(
    const GnoV83Instr *prog,
    uint32_t n_instr,
    const BlockDiagPlan *plan,
    uint64_t * __restrict__ dense_pool
) {
    if (plan->n_blocks == 0u) return;
    if (plan->n_blocks == 1u && plan->blocks[0].d == GNO_V83_CONST_LANE) {
        fuse_full64_const_stride(prog, n_instr, dense_pool);
        return;
    }

    for (uint32_t b = 0u; b < plan->n_blocks; b++) {
        const BlockSpec *blk = &plan->blocks[b];
        uint32_t ds = blk->ds;
        uint64_t *M = &dense_pool[blk->pool_offset];
        memset(M, 0, (size_t)ds * ds * sizeof(uint64_t));
        for (uint32_t i = 0u; i < ds; i++) M[i * ds + i] = 1ULL;
    }

    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V83_CONST_LANE) continue;

        uint32_t bi = plan->reg_to_block[dst];
        const BlockSpec *blk = &plan->blocks[bi];
        uint32_t d = blk->d;
        uint32_t ds = blk->ds;
        uint64_t *M = &dense_pool[blk->pool_offset];
        uint32_t di = plan->reg_to_local[dst];
        uint32_t si = (src == GNO_V83_CONST_LANE)
            ? d
            : ((src < GNO_V83_CONST_LANE && plan->reg_to_block[src] == bi) ? (uint32_t)plan->reg_to_local[src] : 0xFFu);
        uint64_t *rd = &M[di * ds];

        switch (op) {
            case GNO_V83_OP_MOV:
                if (dst != src && si < ds) memcpy(rd, &M[si * ds], (size_t)ds * sizeof(uint64_t));
                break;
            case GNO_V83_OP_ADD:
                if (si < ds) {
                    const uint64_t *rs = &M[si * ds];
                    for (uint32_t c = 0u; c < ds; c++) rd[c] += rs[c];
                }
                break;
            case GNO_V83_OP_SUB:
                if (si < ds) {
                    const uint64_t *rs = &M[si * ds];
                    for (uint32_t c = 0u; c < ds; c++) rd[c] -= rs[c];
                }
                break;
            case GNO_V83_OP_ADDI:
                rd[d] += imm;
                break;
            case GNO_V83_OP_MULI:
                for (uint32_t c = 0u; c < ds; c++) rd[c] *= imm;
                break;
            case GNO_V83_OP_MAC:
                if (si < ds) {
                    const uint64_t *rs = &M[si * ds];
                    for (uint32_t c = 0u; c < ds; c++) rd[c] += imm * rs[c];
                }
                break;
            case GNO_V83_OP_SWAP:
                if (dst != src && src < GNO_V83_CONST_LANE && si < ds) {
                    uint64_t *rm = &M[si * ds];
                    for (uint32_t c = 0u; c < ds; c++) { uint64_t t = rd[c]; rd[c] = rm[c]; rm[c] = t; }
                }
                break;
            case GNO_V83_OP_LOADI:
                memset(rd, 0, (size_t)ds * sizeof(uint64_t));
                rd[d] = imm;
                break;
            default:
                break;
        }
    }
}

static void mat_mul_u64_v83(
    const uint64_t * __restrict__ A,
    const uint64_t * __restrict__ B,
    uint64_t * __restrict__ C,
    uint32_t ds
) {
    const uint32_t d = ds - 1u;
    memset(C, 0, (size_t)ds * ds * sizeof(uint64_t));
    for (uint32_t i = 0u; i < d; i++) {
        uint64_t *ci = &C[i * ds];
        const uint64_t *ai = &A[i * ds];
        for (uint32_t k = 0u; k < ds; k++) {
            uint64_t aik = ai[k];
            if (aik == 0ULL) continue;
            const uint64_t *bk = &B[k * ds];
            uint32_t j = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            __m512i va = _mm512_set1_epi64((long long)aik);
            for (; j + 8u <= ds; j += 8u) {
                __m512i vc = _mm512_loadu_si512((const void *)&ci[j]);
                __m512i vb = _mm512_loadu_si512((const void *)&bk[j]);
                _mm512_storeu_si512((void *)&ci[j], _mm512_add_epi64(vc, _mm512_mullo_epi64(va, vb)));
            }
#endif
            for (; j < ds; j++) ci[j] += aik * bk[j];
        }
    }
    C[d * ds + d] = 1ULL;
}

static void mat_pow_u64_v83(const uint64_t *base, uint32_t ds, uint32_t T, uint64_t *out) {
    const size_t nbytes = (size_t)ds * ds * sizeof(uint64_t);
    uint64_t res[GNO_V83_DIM * GNO_V83_DIM];
    uint64_t cur[GNO_V83_DIM * GNO_V83_DIM];
    uint64_t tmp[GNO_V83_DIM * GNO_V83_DIM];

    memset(res, 0, nbytes);
    for (uint32_t i = 0u; i < ds; i++) res[i * ds + i] = 1ULL;
    memcpy(cur, base, nbytes);

    uint32_t e = T;
    while (e > 0u) {
        if (e & 1u) {
            mat_mul_u64_v83(cur, res, tmp, ds);
            memcpy(res, tmp, nbytes);
        }
        e >>= 1u;
        if (e > 0u) {
            mat_mul_u64_v83(cur, cur, tmp, ds);
            memcpy(cur, tmp, nbytes);
        }
    }
    memcpy(out, res, nbytes);
}

static void blockdiag_pow_u64(
    const BlockDiagPlan *plan,
    const uint64_t * __restrict__ base_pool,
    uint32_t T,
    uint64_t * __restrict__ out_pool
) {
    for (uint32_t b = 0u; b < plan->n_blocks; b++) {
        const BlockSpec *blk = &plan->blocks[b];
        mat_pow_u64_v83(&base_pool[blk->pool_offset], blk->ds, T, &out_pool[blk->pool_offset]);
    }
}

static uint32_t blockdiag_active_nnz(const BlockDiagPlan *plan, const uint64_t *pool) {
    uint32_t active_nnz = 0u;
    for (uint32_t b = 0u; b < plan->n_blocks; b++) {
        const BlockSpec *blk = &plan->blocks[b];
        uint32_t d = blk->d, ds = blk->ds;
        const uint64_t *M = &pool[blk->pool_offset];
        for (uint32_t r = 0u; r < d; r++) {
            const uint64_t *row = &M[r * ds];
            uint32_t row_nnz = 0u;
            for (uint32_t c = 0u; c < ds; c++) {
                if (row[c] != 0ULL) row_nnz++;
            }
            if (!(row_nnz == 1u && row[r] == 1ULL)) active_nnz += row_nnz;
        }
    }
    return active_nnz;
}

static void exec_elementary_soa_v83(const GnoV83Instr *prog, uint32_t n_instr, uint64_t * __restrict__ S, uint32_t B) {
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V83_CONST_LANE) continue;
        uint64_t *rd = &S[(size_t)dst * B];
        uint64_t *rs = &S[(size_t)src * B];
        switch (op) {
            case GNO_V83_OP_MOV:
                if (dst != src && src < GNO_V83_DIM) memcpy(rd, rs, (size_t)B * sizeof(uint64_t));
                break;
            case GNO_V83_OP_ADD:
                if (src < GNO_V83_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] += rs[b];
                break;
            case GNO_V83_OP_SUB:
                if (src < GNO_V83_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] -= rs[b];
                break;
            case GNO_V83_OP_ADDI:
                for (uint32_t b = 0u; b < B; b++) rd[b] += imm;
                break;
            case GNO_V83_OP_MULI:
                for (uint32_t b = 0u; b < B; b++) rd[b] *= imm;
                break;
            case GNO_V83_OP_MAC:
                if (src < GNO_V83_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] += imm * rs[b];
                break;
            case GNO_V83_OP_SWAP:
                if (dst != src && src < GNO_V83_CONST_LANE) {
                    for (uint32_t b = 0u; b < B; b++) { uint64_t t = rd[b]; rd[b] = rs[b]; rs[b] = t; }
                }
                break;
            case GNO_V83_OP_LOADI:
                for (uint32_t b = 0u; b < B; b++) rd[b] = imm;
                break;
            case GNO_V83_OP_XOR:
                if (src < GNO_V83_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] ^= rs[b];
                break;
            case GNO_V83_OP_SHR: {
                uint32_t sh = (uint32_t)(imm & 63u);
                for (uint32_t b = 0u; b < B; b++) rd[b] >>= sh;
                break;
            }
            case GNO_V83_OP_ANDI:
                for (uint32_t b = 0u; b < B; b++) rd[b] &= imm;
                break;
            case GNO_V83_OP_CMOV_NZ:
                if (src < GNO_V83_DIM) {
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

static void apply_single_block_inplace(
    const BlockSpec *blk,
    const uint64_t * __restrict__ M,
    uint64_t * __restrict__ S,
    uint32_t B
) {
    const uint32_t d = blk->d;
    const uint32_t ds = blk->ds;
    if (d == 0u) return;

    const uint8_t *regs = blk->active_regs;

    /* Fast path for 1D affine block r' = a * r + c */
    if (d == 1u) {
        uint64_t a = M[0], c = M[1];
        uint64_t *row = &S[(size_t)regs[0] * B];
        for (uint32_t b = 0u; b < B; b++) row[b] = a * row[b] + c;
        return;
    }

    uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    __m512i tile_in[GNO_V83_DIM];
    const __m512i v_one = _mm512_set1_epi64(1LL);
    for (; b + 8u <= B; b += 8u) {
        for (uint32_t c = 0u; c < d; c++) {
            tile_in[c] = _mm512_loadu_si512((const void *)&S[(size_t)regs[c] * B + b]);
        }
        tile_in[d] = v_one;

        uint32_t r = 0u;
        for (; r + 4u <= d; r += 4u) {
            __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
            const uint64_t *m0 = &M[(r + 0u) * ds], *m1 = &M[(r + 1u) * ds];
            const uint64_t *m2 = &M[(r + 2u) * ds], *m3 = &M[(r + 3u) * ds];
            for (uint32_t c = 0u; c < ds; c++) {
                __m512i vin = tile_in[c];
                a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m0[c]), vin));
                a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m1[c]), vin));
                a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m2[c]), vin));
                a3 = _mm512_add_epi64(a3, _mm512_mullo_epi64(_mm512_set1_epi64((long long)m3[c]), vin));
            }
            _mm512_storeu_si512((void *)&S[(size_t)regs[r + 0u] * B + b], a0);
            _mm512_storeu_si512((void *)&S[(size_t)regs[r + 1u] * B + b], a1);
            _mm512_storeu_si512((void *)&S[(size_t)regs[r + 2u] * B + b], a2);
            _mm512_storeu_si512((void *)&S[(size_t)regs[r + 3u] * B + b], a3);
        }
        for (; r < d; r++) {
            __m512i a0 = _mm512_setzero_si512();
            const uint64_t *mr = &M[r * ds];
            for (uint32_t c = 0u; c < ds; c++) {
                a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(_mm512_set1_epi64((long long)mr[c]), tile_in[c]));
            }
            _mm512_storeu_si512((void *)&S[(size_t)regs[r] * B + b], a0);
        }
    }
#endif
    uint64_t s_in[GNO_V83_DIM];
    for (; b < B; b++) {
        for (uint32_t c = 0u; c < d; c++) s_in[c] = S[(size_t)regs[c] * B + b];
        s_in[d] = 1ULL;
        for (uint32_t r = 0u; r < d; r++) {
            uint64_t acc = 0ULL;
            const uint64_t *mr = &M[r * ds];
            for (uint32_t c = 0u; c < ds; c++) acc += mr[c] * s_in[c];
            S[(size_t)regs[r] * B + b] = acc;
        }
    }
}

static void apply_blockdiag_inplace(
    const BlockDiagPlan *plan,
    const uint64_t * __restrict__ pool,
    uint64_t * __restrict__ S,
    uint32_t B
) {
    for (uint32_t b = 0u; b < plan->n_blocks; b++) {
        const BlockSpec *blk = &plan->blocks[b];
        apply_single_block_inplace(blk, &pool[blk->pool_offset], S, B);
    }
}

static void init_state_v83(uint64_t *S, uint32_t B, uint32_t seed) {
    uint64_t rng = (uint64_t)seed * 0x9e3779b97f4a7c15ULL + 1ULL;
    for (uint32_t r = 0u; r < GNO_V83_CONST_LANE; r++) {
        uint64_t *row = &S[(size_t)r * B];
        for (uint32_t b = 0u; b < B; b++) row[b] = splitmix64_v83(&rng);
    }
    for (uint32_t b = 0u; b < B; b++) S[(size_t)GNO_V83_CONST_LANE * B + b] = 1ULL;
}

static uint64_t hash_state_v83(const uint64_t *S, size_t words) {
    uint64_t x = 0ULL;
    for (size_t i = 0u; i < words; i++) {
        x ^= S[i] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
    }
    return x;
}

int gno_v83_run_loop_bench(
    const GnoV83Instr *body,
    uint32_t n_instr,
    uint32_t iters,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV83BenchResult *out
) {
    if (!body || !out || batch_size == 0u || iters == 0u) return -1;
    memset(out, 0, sizeof(*out));
    const uint32_t D = GNO_V83_DIM;
    size_t words = (size_t)D * batch_size;
    size_t bytes = ((words * sizeof(uint64_t) + 63u) & ~(size_t)63u);
    uint64_t *S = (uint64_t *)aligned_alloc(64, bytes);
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, bytes);
    if (!S || !S_snap) { free(S); free(S_snap); return -2; }

    init_state_v83(S, batch_size, seed);
    memcpy(S_snap, S, words * sizeof(uint64_t));

    BlockDiagPlan plan;
    double t_compile = 0.0, t_exec = 0.0;
    uint32_t sel = mode;

    double tc0 = now_us_v83();
    if (mode == GNO_V83_MODE_V82_SUBBLOCK) {
        scan_monolithic_subspace(body, n_instr, &plan);
    } else {
        scan_wcc_blocks(body, n_instr, &plan);
    }
    double t_scan = now_us_v83() - tc0;

    if (mode == GNO_V83_MODE_AUTO) {
        t_compile += t_scan;
        if (plan.total_d == 0u || iters <= 1u) {
            sel = GNO_V83_MODE_DIRECT;
        } else {
            uint64_t logT = (uint64_t)ilog2_ceil_v83(iters);
            uint64_t direct_work = (uint64_t)n_instr * (uint64_t)iters * (uint64_t)batch_size;
            uint64_t avg_ds = (plan.total_d > 0u) ? (plan.sum_d2 / plan.total_d + 1ULL) : 1ULL;
            uint64_t compile_work = (uint64_t)n_instr * avg_ds + plan.sum_d3 * logT;
            uint64_t apply_work = plan.sum_d2 * (uint64_t)batch_size;
            /* Calibrated SIMD/L1-tile throughput factor (fixes v8.2 d>=32 T=16 under-triggering) */
            sel = (((compile_work >> 1) + (apply_work / 3ULL)) < direct_work)
                ? GNO_V83_MODE_BLOCKDIAG
                : GNO_V83_MODE_DIRECT;
        }
    }

    if (sel == GNO_V83_MODE_DIRECT) {
        double te0 = now_us_v83();
        for (uint32_t t = 0u; t < iters; t++) {
            exec_elementary_soa_v83(body, n_instr, S, batch_size);
        }
        t_exec = now_us_v83() - te0;
    } else {
        uint64_t base_pool[GNO_V83_DIM * GNO_V83_DIM];
        uint64_t pow_pool[GNO_V83_DIM * GNO_V83_DIM];
        double tf0 = now_us_v83();
        fuse_blockdiag_linear(body, n_instr, &plan, base_pool);
        blockdiag_pow_u64(&plan, base_pool, iters, pow_pool);
        t_compile += (mode == GNO_V83_MODE_AUTO) ? (now_us_v83() - tf0) : (t_scan + (now_us_v83() - tf0));

        double te0 = now_us_v83();
        apply_blockdiag_inplace(&plan, pow_pool, S, batch_size);
        t_exec = now_us_v83() - te0;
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
    out->n_blocks = plan.n_blocks;
    out->max_block_dim = plan.max_d;
    out->n_segments = 1u;
    out->n_fused_segments = (sel != GNO_V83_MODE_DIRECT) ? 1u : 0u;
    out->n_gate_skipped = 0u;
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->total_us = t_compile + t_exec;
    out->g_eff_ops_per_sec = ((double)n_instr * (double)iters * (double)batch_size) / (out->total_us * 1e3);
    out->state_xor_64 = hash_state_v83(S, words);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    free(S); free(S_snap);
    return 0;
}

int gno_v83_run_mixed_ir_bench(
    const GnoV83Instr *prog,
    uint32_t n_instr,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV83BenchResult *out
) {
    if (!prog || !out || batch_size == 0u) return -1;
    memset(out, 0, sizeof(*out));
    const uint32_t D = GNO_V83_DIM;
    size_t words = (size_t)D * batch_size;
    size_t bytes = ((words * sizeof(uint64_t) + 63u) & ~(size_t)63u);
    uint64_t *S = (uint64_t *)aligned_alloc(64, bytes);
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, bytes);
    if (!S || !S_snap) { free(S); free(S_snap); return -2; }

    init_state_v83(S, batch_size, seed);
    memcpy(S_snap, S, words * sizeof(uint64_t));

    double t_compile = 0.0, t_exec = 0.0;
    uint32_t n_segs = 0u, n_fused = 0u, n_skipped = 0u;
    uint32_t max_d = 0u, max_blocks = 0u, max_blk_d = 0u;

    if (mode == GNO_V83_MODE_DIRECT) {
        double te0 = now_us_v83();
        exec_elementary_soa_v83(prog, n_instr, S, batch_size);
        t_exec = now_us_v83() - te0;
        n_segs = 1u;
    } else {
        const int use_wcc = (mode != GNO_V83_MODE_V82_SUBBLOCK);
        BlockDiagPlan plan;
        uint64_t dense_pool[GNO_V83_DIM * GNO_V83_DIM];
        uint32_t i = 0u;
        while (i < n_instr) {
            if (!is_linear_op_v83(prog[i].op)) {
                uint32_t j = i + 1u;
                while (j < n_instr && !is_linear_op_v83(prog[j].op)) j++;
                double te0 = now_us_v83();
                exec_elementary_soa_v83(&prog[i], j - i, S, batch_size);
                t_exec += (now_us_v83() - te0);
                n_segs++;
                i = j;
            } else {
                uint32_t j = i + 1u;
                while (j < n_instr && is_linear_op_v83(prog[j].op)) j++;
                uint32_t seg_len = j - i;
                n_segs++;
                if (seg_len < 64u) {
                    double te0 = now_us_v83();
                    exec_elementary_soa_v83(&prog[i], seg_len, S, batch_size);
                    t_exec += (now_us_v83() - te0);
                    n_skipped++;
                } else {
                    double tc0 = now_us_v83();
                    if (use_wcc) scan_wcc_blocks(&prog[i], seg_len, &plan);
                    else scan_monolithic_subspace(&prog[i], seg_len, &plan);

                    if (plan.total_d > max_d) max_d = plan.total_d;
                    if (plan.n_blocks > max_blocks) max_blocks = plan.n_blocks;
                    if (plan.max_d > max_blk_d) max_blk_d = plan.max_d;

                    /* Block-aware pre-fusion register-touch gate */
                    if (plan.total_d == 0u || seg_len < 4u * plan.max_d) {
                        t_compile += (now_us_v83() - tc0);
                        n_skipped++;
                        double te0 = now_us_v83();
                        exec_elementary_soa_v83(&prog[i], seg_len, S, batch_size);
                        t_exec += (now_us_v83() - te0);
                    } else {
                        fuse_blockdiag_linear(&prog[i], seg_len, &plan, dense_pool);
                        uint32_t annz = blockdiag_active_nnz(&plan, dense_pool);
                        t_compile += (now_us_v83() - tc0);
                        double te0 = now_us_v83();
                        if (seg_len <= annz + 16u) {
                            exec_elementary_soa_v83(&prog[i], seg_len, S, batch_size);
                        } else {
                            apply_blockdiag_inplace(&plan, dense_pool, S, batch_size);
                            n_fused++;
                        }
                        t_exec += (now_us_v83() - te0);
                    }
                }
                i = j;
            }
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
    out->n_blocks = max_blocks;
    out->max_block_dim = max_blk_d;
    out->n_segments = n_segs;
    out->n_fused_segments = n_fused;
    out->n_gate_skipped = n_skipped;
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->total_us = t_compile + t_exec;
    out->g_eff_ops_per_sec = ((double)n_instr * (double)batch_size) / (out->total_us * 1e3);
    out->state_xor_64 = hash_state_v83(S, words);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    free(S); free(S_snap);
    return 0;
}
