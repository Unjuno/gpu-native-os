#define _POSIX_C_SOURCE 200809L
#include "gno_v82_subblock_ir.h"

#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static inline int is_linear_op_v82(uint8_t op) {
    return op <= GNO_V82_OP_LOADI;
}

typedef struct {
    uint32_t d;                         /* active mutable register count (0..63) */
    uint32_t ds;                        /* d + 1 (includes homogeneous constant lane) */
    uint8_t  active_regs[GNO_V82_DIM];  /* compact idx -> architectural reg */
    uint8_t  reg_to_sub[GNO_V82_DIM];   /* architectural reg -> compact idx (or 0xFF) */
} SubspaceMap;

typedef struct {
    SubspaceMap map;
    uint32_t nnz;
    uint32_t active_nnz;
    uint32_t row_ptr[GNO_V82_DIM + 1u];
    uint16_t col_idx[GNO_V82_DIM * GNO_V82_DIM];
    uint64_t val[GNO_V82_DIM * GNO_V82_DIM];
    uint64_t dense[GNO_V82_DIM * GNO_V82_DIM]; /* compact ds x ds row-major */
} SubMatrix;

/* O(K) single-pass register-touch bitmask scan */
static void scan_active_subspace(const GnoV82Instr *prog, uint32_t n_instr, SubspaceMap *map) {
    uint64_t mask = 0ULL;
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        if (dst >= GNO_V82_CONST_LANE) continue;
        mask |= (1ULL << dst);
        if (op == GNO_V82_OP_MOV || op == GNO_V82_OP_ADD ||
            op == GNO_V82_OP_SUB || op == GNO_V82_OP_MAC ||
            op == GNO_V82_OP_SWAP) {
            if (src < GNO_V82_CONST_LANE) {
                mask |= (1ULL << src);
            }
        }
    }
    memset(map->reg_to_sub, 0xFF, sizeof(map->reg_to_sub));
    uint32_t d = 0u;
    uint64_t m = mask;
    while (m != 0ULL) {
        uint32_t r = (uint32_t)__builtin_ctzll(m);
        map->active_regs[d] = (uint8_t)r;
        map->reg_to_sub[r] = (uint8_t)d;
        d++;
        m &= (m - 1ULL);
    }
    map->d = d;
    map->ds = d + 1u;
    map->active_regs[d] = (uint8_t)GNO_V82_CONST_LANE;
    map->reg_to_sub[GNO_V82_CONST_LANE] = (uint8_t)d;
}

static void init_full64_map(SubspaceMap *map) {
    map->d = GNO_V82_CONST_LANE;
    map->ds = GNO_V82_DIM;
    for (uint32_t r = 0u; r < GNO_V82_DIM; r++) {
        map->active_regs[r] = (uint8_t)r;
        map->reg_to_sub[r] = (uint8_t)r;
    }
}

static void submat_extract_csr(SubMatrix *sm) {
    const uint32_t ds = sm->map.ds;
    const uint32_t d = sm->map.d;
    uint32_t nnz = 0u, id_rows = 0u;
    sm->row_ptr[0] = 0u;
    for (uint32_t r = 0u; r < d; r++) {
        const uint64_t *row = &sm->dense[r * ds];
        uint32_t p0 = nnz;
        for (uint32_t c = 0u; c < ds; c++) {
            uint64_t v = row[c];
            if (v != 0ULL) {
                sm->col_idx[nnz] = (uint16_t)c;
                sm->val[nnz] = v;
                nnz++;
            }
        }
        sm->row_ptr[r + 1u] = nnz;
        if (nnz == p0 + 1u && sm->col_idx[p0] == (uint16_t)r && sm->val[p0] == 1ULL) {
            id_rows++;
        }
    }
    /* Constant lane row d is always identity [0..0, 1] */
    sm->col_idx[nnz] = (uint16_t)d;
    sm->val[nnz] = 1ULL;
    nnz++;
    sm->row_ptr[ds] = nnz;
    id_rows++;

    sm->nnz = nnz;
    sm->active_nnz = (nnz > id_rows) ? (nnz - id_rows) : 0u;
}

static void submat_fuse_linear(const GnoV82Instr *prog, uint32_t n_instr, const SubspaceMap *map, SubMatrix *out) {
    out->map = *map;
    const uint32_t ds = map->ds;
    const uint32_t d = map->d;
    memset(out->dense, 0, (size_t)ds * ds * sizeof(uint64_t));
    for (uint32_t i = 0u; i < ds; i++) out->dense[i * ds + i] = 1ULL;

    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V82_CONST_LANE) continue;
        uint32_t di = map->reg_to_sub[dst];
        uint32_t si = (src < GNO_V82_DIM) ? (uint32_t)map->reg_to_sub[src] : 0xFFu;
        uint64_t *rd = &out->dense[di * ds];
        switch (op) {
            case GNO_V82_OP_MOV:
                if (dst != src && si < ds) memcpy(rd, &out->dense[si * ds], (size_t)ds * sizeof(uint64_t));
                break;
            case GNO_V82_OP_ADD:
                if (si < ds) {
                    const uint64_t *rs = &out->dense[si * ds];
                    uint32_t c = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    for (; c + 8u <= ds; c += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)&rd[c]);
                        __m512i vs = _mm512_loadu_si512((const void *)&rs[c]);
                        _mm512_storeu_si512((void *)&rd[c], _mm512_add_epi64(vd, vs));
                    }
#endif
                    for (; c < ds; c++) rd[c] += rs[c];
                }
                break;
            case GNO_V82_OP_SUB:
                if (si < ds) {
                    const uint64_t *rs = &out->dense[si * ds];
                    uint32_t c = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    for (; c + 8u <= ds; c += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)&rd[c]);
                        __m512i vs = _mm512_loadu_si512((const void *)&rs[c]);
                        _mm512_storeu_si512((void *)&rd[c], _mm512_sub_epi64(vd, vs));
                    }
#endif
                    for (; c < ds; c++) rd[c] -= rs[c];
                }
                break;
            case GNO_V82_OP_ADDI:
                rd[d] += imm;
                break;
            case GNO_V82_OP_MULI: {
                uint32_t c = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; c + 8u <= ds; c += 8u) {
                    __m512i vd = _mm512_loadu_si512((const void *)&rd[c]);
                    _mm512_storeu_si512((void *)&rd[c], _mm512_mullo_epi64(vd, vi));
                }
#endif
                for (; c < ds; c++) rd[c] *= imm;
                break;
            }
            case GNO_V82_OP_MAC:
                if (si < ds) {
                    const uint64_t *rs = &out->dense[si * ds];
                    uint32_t c = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; c + 8u <= ds; c += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)&rd[c]);
                        __m512i vs = _mm512_loadu_si512((const void *)&rs[c]);
                        _mm512_storeu_si512((void *)&rd[c], _mm512_add_epi64(vd, _mm512_mullo_epi64(vi, vs)));
                    }
#endif
                    for (; c < ds; c++) rd[c] += imm * rs[c];
                }
                break;
            case GNO_V82_OP_SWAP:
                if (dst != src && src < GNO_V82_CONST_LANE && si < ds) {
                    uint64_t *rm = &out->dense[si * ds];
                    for (uint32_t c = 0u; c < ds; c++) { uint64_t t = rd[c]; rd[c] = rm[c]; rm[c] = t; }
                }
                break;
            case GNO_V82_OP_LOADI:
                memset(rd, 0, (size_t)ds * sizeof(uint64_t));
                rd[d] = imm;
                break;
            default:
                break;
        }
    }
    submat_extract_csr(out);
}

static void submat_mul_u64(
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

static void submat_pow_u64(const SubMatrix *base, uint32_t T, SubMatrix *out) {
    out->map = base->map;
    const uint32_t ds = base->map.ds;
    const size_t nbytes = (size_t)ds * ds * sizeof(uint64_t);
    uint64_t res[GNO_V82_DIM * GNO_V82_DIM];
    uint64_t cur[GNO_V82_DIM * GNO_V82_DIM];
    uint64_t tmp[GNO_V82_DIM * GNO_V82_DIM];

    memset(res, 0, nbytes);
    for (uint32_t i = 0u; i < ds; i++) res[i * ds + i] = 1ULL;
    memcpy(cur, base->dense, nbytes);

    uint32_t e = T;
    while (e > 0u) {
        if (e & 1u) {
            submat_mul_u64(cur, res, tmp, ds);
            memcpy(res, tmp, nbytes);
        }
        e >>= 1u;
        if (e > 0u) {
            submat_mul_u64(cur, cur, tmp, ds);
            memcpy(cur, tmp, nbytes);
        }
    }
    memcpy(out->dense, res, nbytes);
    submat_extract_csr(out);
}

static void exec_elementary_soa_v82(const GnoV82Instr *prog, uint32_t n_instr, uint64_t * __restrict__ S, uint32_t B) {
    for (uint32_t k = 0u; k < n_instr; k++) {
        uint8_t op = prog[k].op;
        uint32_t dst = prog[k].dst;
        uint32_t src = prog[k].src;
        uint64_t imm = prog[k].imm;
        if (dst >= GNO_V82_CONST_LANE) continue;
        uint64_t *rd = &S[(size_t)dst * B];
        uint64_t *rs = &S[(size_t)src * B];
        switch (op) {
            case GNO_V82_OP_MOV:
                if (dst != src && src < GNO_V82_DIM) memcpy(rd, rs, (size_t)B * sizeof(uint64_t));
                break;
            case GNO_V82_OP_ADD:
                if (src < GNO_V82_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] += rs[b];
                break;
            case GNO_V82_OP_SUB:
                if (src < GNO_V82_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] -= rs[b];
                break;
            case GNO_V82_OP_ADDI:
                for (uint32_t b = 0u; b < B; b++) rd[b] += imm;
                break;
            case GNO_V82_OP_MULI:
                for (uint32_t b = 0u; b < B; b++) rd[b] *= imm;
                break;
            case GNO_V82_OP_MAC:
                if (src < GNO_V82_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] += imm * rs[b];
                break;
            case GNO_V82_OP_SWAP:
                if (dst != src && src < GNO_V82_CONST_LANE) {
                    for (uint32_t b = 0u; b < B; b++) { uint64_t t = rd[b]; rd[b] = rs[b]; rs[b] = t; }
                }
                break;
            case GNO_V82_OP_LOADI:
                for (uint32_t b = 0u; b < B; b++) rd[b] = imm;
                break;
            case GNO_V82_OP_XOR:
                if (src < GNO_V82_DIM) for (uint32_t b = 0u; b < B; b++) rd[b] ^= rs[b];
                break;
            case GNO_V82_OP_SHR: {
                uint32_t sh = (uint32_t)(imm & 63u);
                for (uint32_t b = 0u; b < B; b++) rd[b] >>= sh;
                break;
            }
            case GNO_V82_OP_ANDI:
                for (uint32_t b = 0u; b < B; b++) rd[b] &= imm;
                break;
            case GNO_V82_OP_CMOV_NZ:
                if (src < GNO_V82_DIM) {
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

/* L1-tiled in-place subspace apply: zero memory traffic on untouched registers */
static void apply_submat_inplace(const SubMatrix *sm, uint64_t * __restrict__ S, uint32_t B) {
    const uint32_t d = sm->map.d;
    const uint32_t ds = sm->map.ds;
    if (d == 0u) return;

    const uint8_t *regs = sm->map.active_regs;
    uint32_t b = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const uint32_t dens_pm = (uint32_t)((sm->nnz * 1000u) / (ds * ds));
    const int use_csr = (dens_pm < 400u && ds > 24u);
    __m512i tile_in[GNO_V82_DIM];
    const __m512i v_one = _mm512_set1_epi64(1LL);
    for (; b + 8u <= B; b += 8u) {
        for (uint32_t c = 0u; c < d; c++) {
            tile_in[c] = _mm512_loadu_si512((const void *)&S[(size_t)regs[c] * B + b]);
        }
        tile_in[d] = v_one;

        if (use_csr) {
            for (uint32_t r = 0u; r < d; r++) {
                uint32_t p0 = sm->row_ptr[r], p1 = sm->row_ptr[r + 1u];
                __m512i acc = _mm512_setzero_si512();
                for (uint32_t p = p0; p < p1; p++) {
                    __m512i vin = tile_in[sm->col_idx[p]];
                    uint64_t coef = sm->val[p];
                    acc = (coef == 1ULL)
                        ? _mm512_add_epi64(acc, vin)
                        : _mm512_add_epi64(acc, _mm512_mullo_epi64(_mm512_set1_epi64((long long)coef), vin));
                }
                _mm512_storeu_si512((void *)&S[(size_t)regs[r] * B + b], acc);
            }
        } else {
            const uint64_t *M = sm->dense;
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
    }
#endif
    uint64_t s_in[GNO_V82_DIM];
    for (; b < B; b++) {
        for (uint32_t c = 0u; c < d; c++) s_in[c] = S[(size_t)regs[c] * B + b];
        s_in[d] = 1ULL;
        const uint64_t *M = sm->dense;
        for (uint32_t r = 0u; r < d; r++) {
            uint64_t acc = 0ULL;
            const uint64_t *mr = &M[r * ds];
            for (uint32_t c = 0u; c < ds; c++) acc += mr[c] * s_in[c];
            S[(size_t)regs[r] * B + b] = acc;
        }
    }
}

static void init_state_v82(uint64_t *S, uint32_t B, uint32_t seed) {
    uint64_t rng = (uint64_t)seed * 0x9e3779b97f4a7c15ULL + 1ULL;
    for (uint32_t r = 0u; r < GNO_V82_CONST_LANE; r++) {
        uint64_t *row = &S[(size_t)r * B];
        for (uint32_t b = 0u; b < B; b++) row[b] = splitmix64_v82(&rng);
    }
    for (uint32_t b = 0u; b < B; b++) S[(size_t)GNO_V82_CONST_LANE * B + b] = 1ULL;
}

static uint64_t hash_state_v82(const uint64_t *S, size_t words) {
    uint64_t x = 0ULL;
    for (size_t i = 0u; i < words; i++) {
        x ^= S[i] + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
    }
    return x;
}

static inline uint32_t ilog2_ceil(uint32_t x) {
    uint32_t r = 0u;
    uint32_t v = (x > 1u) ? (x - 1u) : 0u;
    while (v > 0u) { v >>= 1u; r++; }
    return (r > 0u) ? r : 1u;
}

int gno_v82_run_loop_bench(
    const GnoV82Instr *body,
    uint32_t n_instr,
    uint32_t iters,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV82BenchResult *out
) {
    if (!body || !out || batch_size == 0u || iters == 0u) return -1;
    memset(out, 0, sizeof(*out));
    const uint32_t D = GNO_V82_DIM;
    size_t words = (size_t)D * batch_size;
    size_t bytes = ((words * sizeof(uint64_t) + 63u) & ~(size_t)63u);
    uint64_t *S = (uint64_t *)aligned_alloc(64, bytes);
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, bytes);
    if (!S || !S_snap) { free(S); free(S_snap); return -2; }

    init_state_v82(S, batch_size, seed);
    memcpy(S_snap, S, words * sizeof(uint64_t));

    SubspaceMap smap;
    double t_compile = 0.0, t_exec = 0.0;
    uint32_t nnz_final = 0u;
    uint32_t sel = mode;

    double tc_scan0 = now_us_v82();
    scan_active_subspace(body, n_instr, &smap);
    double t_scan = now_us_v82() - tc_scan0;

    if (mode == GNO_V82_MODE_AUTO) {
        t_compile += t_scan;
        if (smap.d == 0u || iters <= 1u) {
            sel = GNO_V82_MODE_DIRECT;
        } else {
            uint64_t ds = (uint64_t)smap.ds;
            uint64_t logT = (uint64_t)ilog2_ceil(iters);
            uint64_t direct_work = (uint64_t)n_instr * (uint64_t)iters * (uint64_t)batch_size;
            uint64_t compile_work = (uint64_t)n_instr * ds + ds * ds * ds * logT;
            uint64_t apply_work = (uint64_t)smap.d * ds * (uint64_t)batch_size;
            sel = (((compile_work >> 1) + (apply_work >> 1)) < direct_work)
                ? GNO_V82_MODE_SUBBLOCK
                : GNO_V82_MODE_DIRECT;
        }
    }

    if (sel == GNO_V82_MODE_DIRECT) {
        double te0 = now_us_v82();
        for (uint32_t t = 0u; t < iters; t++) {
            exec_elementary_soa_v82(body, n_instr, S, batch_size);
        }
        t_exec = now_us_v82() - te0;
    } else if (sel == GNO_V82_MODE_FULL64_MATPOW) {
        SubspaceMap fmap;
        init_full64_map(&fmap);
        SubMatrix m_body, m_pow;
        double tc0 = now_us_v82();
        submat_fuse_linear(body, n_instr, &fmap, &m_body);
        submat_pow_u64(&m_body, iters, &m_pow);
        t_compile = now_us_v82() - tc0;
        nnz_final = m_pow.nnz;

        double te0 = now_us_v82();
        apply_submat_inplace(&m_pow, S, batch_size);
        t_exec = now_us_v82() - te0;
    } else {
        /* GNO_V82_MODE_SUBBLOCK */
        SubMatrix m_body, m_pow;
        double tc0 = now_us_v82();
        if (mode != GNO_V82_MODE_AUTO) {
            scan_active_subspace(body, n_instr, &smap);
        }
        submat_fuse_linear(body, n_instr, &smap, &m_body);
        submat_pow_u64(&m_body, iters, &m_pow);
        t_compile += (now_us_v82() - tc0);
        nnz_final = m_pow.nnz;

        double te0 = now_us_v82();
        apply_submat_inplace(&m_pow, S, batch_size);
        t_exec = now_us_v82() - te0;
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
    out->active_dim = smap.d;
    out->n_segments = 1u;
    out->n_fused_segments = (sel != GNO_V82_MODE_DIRECT) ? 1u : 0u;
    out->n_gate_skipped = 0u;
    out->nnz_final = nnz_final;
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->total_us = t_compile + t_exec;
    out->g_eff_ops_per_sec = ((double)n_instr * (double)iters * (double)batch_size) / (out->total_us * 1e3);
    out->state_xor_64 = hash_state_v82(S, words);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    free(S); free(S_snap);
    return 0;
}

int gno_v82_run_mixed_ir_bench(
    const GnoV82Instr *prog,
    uint32_t n_instr,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV82BenchResult *out
) {
    if (!prog || !out || batch_size == 0u) return -1;
    memset(out, 0, sizeof(*out));
    const uint32_t D = GNO_V82_DIM;
    size_t words = (size_t)D * batch_size;
    size_t bytes = ((words * sizeof(uint64_t) + 63u) & ~(size_t)63u);
    uint64_t *S = (uint64_t *)aligned_alloc(64, bytes);
    uint64_t *S_snap = (uint64_t *)aligned_alloc(64, bytes);
    if (!S || !S_snap) { free(S); free(S_snap); return -2; }

    init_state_v82(S, batch_size, seed);
    memcpy(S_snap, S, words * sizeof(uint64_t));

    double t_compile = 0.0, t_exec = 0.0;
    uint32_t n_segs = 0u, n_fused = 0u, n_skipped = 0u, last_nnz = 0u, max_d = 0u;

    if (mode == GNO_V82_MODE_DIRECT) {
        double te0 = now_us_v82();
        exec_elementary_soa_v82(prog, n_instr, S, batch_size);
        t_exec = now_us_v82() - te0;
        n_segs = 1u;
    } else if (mode == GNO_V82_MODE_V81_AUTO) {
        /* v8.1 baseline behavior: full-64 matrix probe without pre-fusion bitmask gate */
        SubspaceMap fmap;
        init_full64_map(&fmap);
        SubMatrix seg_m;
        uint32_t i = 0u;
        while (i < n_instr) {
            if (!is_linear_op_v82(prog[i].op)) {
                uint32_t j = i + 1u;
                while (j < n_instr && !is_linear_op_v82(prog[j].op)) j++;
                double te0 = now_us_v82();
                exec_elementary_soa_v82(&prog[i], j - i, S, batch_size);
                t_exec += (now_us_v82() - te0);
                n_segs++;
                i = j;
            } else {
                uint32_t j = i + 1u;
                while (j < n_instr && is_linear_op_v82(prog[j].op)) j++;
                uint32_t seg_len = j - i;
                n_segs++;
                if (seg_len < 64u) {
                    double te0 = now_us_v82();
                    exec_elementary_soa_v82(&prog[i], seg_len, S, batch_size);
                    t_exec += (now_us_v82() - te0);
                } else {
                    double tc0 = now_us_v82();
                    submat_fuse_linear(&prog[i], seg_len, &fmap, &seg_m);
                    t_compile += (now_us_v82() - tc0);
                    last_nnz = seg_m.nnz;
                    double te0 = now_us_v82();
                    if (seg_len <= seg_m.active_nnz + 16u) {
                        exec_elementary_soa_v82(&prog[i], seg_len, S, batch_size);
                    } else {
                        apply_submat_inplace(&seg_m, S, batch_size);
                        n_fused++;
                    }
                    t_exec += (now_us_v82() - te0);
                }
                i = j;
            }
        }
        max_d = GNO_V82_CONST_LANE;
    } else {
        /* v8.2 AUTO / SUBBLOCK: O(K) pre-fusion register-touch bitmask gate + subspace fusion */
        SubMatrix seg_m;
        SubspaceMap smap;
        uint32_t i = 0u;
        while (i < n_instr) {
            if (!is_linear_op_v82(prog[i].op)) {
                uint32_t j = i + 1u;
                while (j < n_instr && !is_linear_op_v82(prog[j].op)) j++;
                double te0 = now_us_v82();
                exec_elementary_soa_v82(&prog[i], j - i, S, batch_size);
                t_exec += (now_us_v82() - te0);
                n_segs++;
                i = j;
            } else {
                uint32_t j = i + 1u;
                while (j < n_instr && is_linear_op_v82(prog[j].op)) j++;
                uint32_t seg_len = j - i;
                n_segs++;
                if (seg_len < 64u) {
                    double te0 = now_us_v82();
                    exec_elementary_soa_v82(&prog[i], seg_len, S, batch_size);
                    t_exec += (now_us_v82() - te0);
                    n_skipped++;
                } else {
                    double tc0 = now_us_v82();
                    scan_active_subspace(&prog[i], seg_len, &smap);
                    if (smap.d > max_d) max_d = smap.d;
                    /* Pre-fusion register-touch bitmask gate: skip fill-in segments before matrix fusion */
                    if (smap.d == 0u || seg_len < 4u * smap.d) {
                        t_compile += (now_us_v82() - tc0);
                        n_skipped++;
                        double te0 = now_us_v82();
                        exec_elementary_soa_v82(&prog[i], seg_len, S, batch_size);
                        t_exec += (now_us_v82() - te0);
                    } else {
                        submat_fuse_linear(&prog[i], seg_len, &smap, &seg_m);
                        t_compile += (now_us_v82() - tc0);
                        last_nnz = seg_m.nnz;
                        double te0 = now_us_v82();
                        if (seg_len <= seg_m.active_nnz + 16u) {
                            exec_elementary_soa_v82(&prog[i], seg_len, S, batch_size);
                        } else {
                            apply_submat_inplace(&seg_m, S, batch_size);
                            n_fused++;
                        }
                        t_exec += (now_us_v82() - te0);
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
    out->n_segments = n_segs;
    out->n_fused_segments = n_fused;
    out->n_gate_skipped = n_skipped;
    out->nnz_final = last_nnz;
    out->compile_us = t_compile;
    out->exec_us = t_exec;
    out->total_us = t_compile + t_exec;
    out->g_eff_ops_per_sec = ((double)n_instr * (double)batch_size) / (out->total_us * 1e3);
    out->state_xor_64 = hash_state_v82(S, words);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->avx512_active = 1u;
#else
    out->avx512_active = 0u;
#endif
    free(S); free(S_snap);
    return 0;
}
