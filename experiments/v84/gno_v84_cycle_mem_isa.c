#define _POSIX_C_SOURCE 200809L
#include "gno_v84_cycle_mem_isa.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V84_HAS_AVX512 1
#else
#define GNO_V84_HAS_AVX512 0
#endif

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline int is_affine_op(uint8_t op) { return op <= GNO_V84_OP_LOADI; }

static inline uint32_t popcount64(uint64_t x) {
    return (uint32_t)__builtin_popcountll(x);
}

/* ========================================================================= */
/* Per-context transactional sparse read/write set                           */
/* ========================================================================= */
typedef struct {
    uint32_t r_cnt;
    uint32_t w_cnt;
    uint32_t r_addr[GNO_V84_MAX_TX_READS];
    uint32_t w_addr[GNO_V84_MAX_TX_WRITES];
    uint64_t w_val[GNO_V84_MAX_TX_WRITES];
} TxLog;

static inline uint64_t tx_read(TxLog *log, const uint64_t *mem, uint32_t addr) {
    for (uint32_t i = log->w_cnt; i > 0u; i--) {
        if (log->w_addr[i - 1u] == addr) return log->w_val[i - 1u];
    }
    if (log->r_cnt < GNO_V84_MAX_TX_READS) {
        log->r_addr[log->r_cnt++] = addr;
    }
    return mem[addr];
}

static inline void tx_write(TxLog *log, uint32_t addr, uint64_t val) {
    for (uint32_t i = 0u; i < log->w_cnt; i++) {
        if (log->w_addr[i] == addr) {
            log->w_val[i] = val;
            return;
        }
    }
    if (log->w_cnt < GNO_V84_MAX_TX_WRITES) {
        uint32_t idx = log->w_cnt++;
        log->w_addr[idx] = addr;
        log->w_val[idx] = val;
    }
}

/* ========================================================================= */
/* Exact 64x64 mod 2^64 Matrix & CSR Representation                          */
/* ========================================================================= */
typedef struct {
    uint64_t a[GNO_V84_DIM][GNO_V84_DIM];
} Mat64;

typedef struct {
    uint32_t nnz;
    uint32_t density_permille;
    uint32_t row_ptr[GNO_V84_DIM + 1u];
    uint8_t  col_idx[GNO_V84_DIM * GNO_V84_DIM];
    uint64_t vals[GNO_V84_DIM * GNO_V84_DIM];
    uint64_t active_row_mask;
} Csr64;

static void mat_identity(Mat64 *M) {
    memset(M, 0, sizeof(*M));
    for (uint32_t i = 0u; i < GNO_V84_DIM; i++) M->a[i][i] = 1ULL;
}

static void mat_mul(Mat64 *out, const Mat64 *A, const Mat64 *B) {
    Mat64 C;
    memset(&C, 0, sizeof(C));
    for (uint32_t i = 0u; i < GNO_V84_DIM; i++) {
        for (uint32_t k = 0u; k < GNO_V84_DIM; k++) {
            uint64_t aik = A->a[i][k];
            if (!aik) continue;
            const uint64_t *bk = B->a[k];
            uint64_t *ci = C.a[i];
            for (uint32_t j = 0u; j < GNO_V84_DIM; j++) ci[j] += aik * bk[j];
        }
    }
    *out = C;
}

static void mat_to_csr(const Mat64 *M, Csr64 *csr) {
    uint32_t pos = 0u;
    uint64_t active = 0ULL;
    for (uint32_t r = 0u; r < GNO_V84_DIM; r++) {
        csr->row_ptr[r] = pos;
        int is_id = 1;
        for (uint32_t c = 0u; c < GNO_V84_DIM; c++) {
            uint64_t v = M->a[r][c];
            if (v) {
                csr->col_idx[pos] = (uint8_t)c;
                csr->vals[pos] = v;
                pos++;
                if ((c == r && v != 1ULL) || (c != r)) is_id = 0;
            } else if (c == r) {
                is_id = 0;
            }
        }
        if (!is_id && r < GNO_V84_CONST_LANE) active |= (1ULL << r);
    }
    csr->row_ptr[GNO_V84_DIM] = pos;
    csr->nnz = pos;
    csr->density_permille = (pos * 1000u) / (GNO_V84_DIM * GNO_V84_DIM);
    csr->active_row_mask = active;
}

static void fuse_affine_slice(const GnoV84Instr *prog, uint32_t start, uint32_t len, Mat64 *M) {
    mat_identity(M);
    for (uint32_t i = 0u; i < len; i++) {
        GnoV84Instr ins = prog[start + i];
        uint32_t d = ins.dst, s = ins.src;
        if (d >= GNO_V84_CONST_LANE) continue;
        switch (ins.op) {
            case GNO_V84_OP_MOV:
                if (s < GNO_V84_DIM) memcpy(M->a[d], M->a[s], GNO_V84_DIM * sizeof(uint64_t));
                break;
            case GNO_V84_OP_ADD:
                if (s < GNO_V84_DIM) {
                    for (uint32_t j = 0u; j < GNO_V84_DIM; j++) M->a[d][j] += M->a[s][j];
                }
                break;
            case GNO_V84_OP_SUB:
                if (s < GNO_V84_DIM) {
                    for (uint32_t j = 0u; j < GNO_V84_DIM; j++) M->a[d][j] -= M->a[s][j];
                }
                break;
            case GNO_V84_OP_ADDI:
                M->a[d][GNO_V84_CONST_LANE] += ins.imm;
                break;
            case GNO_V84_OP_MULI:
                for (uint32_t j = 0u; j < GNO_V84_DIM; j++) M->a[d][j] *= ins.imm;
                break;
            case GNO_V84_OP_MAC:
                if (s < GNO_V84_DIM) {
                    for (uint32_t j = 0u; j < GNO_V84_DIM; j++) M->a[d][j] += ins.imm * M->a[s][j];
                }
                break;
            case GNO_V84_OP_SWAP:
                if (s < GNO_V84_CONST_LANE && s != d) {
                    for (uint32_t j = 0u; j < GNO_V84_DIM; j++) {
                        uint64_t tmp = M->a[d][j];
                        M->a[d][j] = M->a[s][j];
                        M->a[s][j] = tmp;
                    }
                }
                break;
            case GNO_V84_OP_LOADI:
                memset(M->a[d], 0, GNO_V84_DIM * sizeof(uint64_t));
                M->a[d][GNO_V84_CONST_LANE] = ins.imm;
                break;
            default:
                break;
        }
    }
}

/* ========================================================================= */
/* Lightweight Lazy-Allocated Compiled Basic Block & Cycle Descriptor        */
/* ========================================================================= */
#define GNO_V84_MAX_SEGS_PER_BLK 8u

typedef struct {
    uint32_t is_fused;
    uint32_t start;
    uint32_t len;
    Mat64   *M;
    Csr64   *csr;
} BlockSeg;

typedef struct {
    uint32_t n_segs;
    uint32_t is_pure_affine;
    uint64_t live_mask;        /* Registers read or written by block (incl. CONST_LANE if fused) */
    uint64_t dirty_mask;       /* Registers written by block body */
    BlockSeg segs[GNO_V84_MAX_SEGS_PER_BLK];
    uint32_t is_cycle_header;
    uint32_t cycle_len;
    uint32_t cycle_cond_reg;
    uint32_t cycle_exit_pc;
    uint64_t cycle_live_mask;
    uint64_t cycle_dirty_mask;
    Mat64   *M_cycle;          /* Lazily allocated only if is_cycle_header == 1 */
    uint32_t dyadic_built;
    Mat64   *dyadic_M;         /* Lazily allocated array[GNO_V84_MAX_POWERS] */
    Csr64   *dyadic_csr;       /* Lazily allocated array[GNO_V84_MAX_POWERS] */
} CompiledBlock;

static void free_compiled_blocks(CompiledBlock *cblks, uint32_t n_blocks) {
    if (!cblks) return;
    for (uint32_t k = 0u; k < n_blocks; k++) {
        CompiledBlock *cb = &cblks[k];
        for (uint32_t s = 0u; s < cb->n_segs; s++) {
            free(cb->segs[s].M);
            free(cb->segs[s].csr);
        }
        free(cb->M_cycle);
        free(cb->dyadic_M);
        free(cb->dyadic_csr);
    }
    free(cblks);
}

static void compile_cfg_blocks(
    const GnoV84Instr *instrs,
    const GnoV84BlockDesc *blocks,
    uint32_t n_blocks,
    uint32_t min_blk_instr_for_fuse,
    CompiledBlock *cblks,
    uint64_t *out_global_dirty
) {
    uint64_t g_dirty = 0ULL;
    for (uint32_t k = 0u; k < n_blocks; k++) {
        CompiledBlock *cb = &cblks[k];
        uint32_t base = blocks[k].instr_offset;
        uint32_t n = blocks[k].n_instr;

        int pure_aff = 1;
        uint64_t b_dirty = 0ULL;
        uint64_t b_live = 0ULL;
        for (uint32_t i = 0u; i < n; i++) {
            uint8_t op = instrs[base + i].op;
            uint32_t d = instrs[base + i].dst;
            uint32_t s = instrs[base + i].src;
            if (!is_affine_op(op)) pure_aff = 0;
            if (d < GNO_V84_DIM) b_live |= (1ULL << d);
            if (s < GNO_V84_DIM) b_live |= (1ULL << s);
            if (op != GNO_V84_OP_STORE_IND) {
                if (d < GNO_V84_CONST_LANE) b_dirty |= (1ULL << d);
                if (op == GNO_V84_OP_SWAP && s < GNO_V84_CONST_LANE) b_dirty |= (1ULL << s);
            }
        }
        if (blocks[k].term_kind == GNO_V84_TERM_LOOP_DEC && blocks[k].cond_reg < GNO_V84_CONST_LANE) {
            b_dirty |= (1ULL << blocks[k].cond_reg);
            b_live |= (1ULL << blocks[k].cond_reg);
        }
        cb->is_pure_affine = (uint32_t)pure_aff;
        cb->dirty_mask = b_dirty;
        cb->live_mask = b_live;
        g_dirty |= b_dirty;

        if (pure_aff) {
            if (n > 0u) {
                uint64_t seg_touch = b_live & ~(1ULL << GNO_V84_CONST_LANE);
                uint32_t seg_r = popcount64(seg_touch);
                BlockSeg *sg = &cb->segs[cb->n_segs++];
                sg->start = base;
                sg->len = n;
                if (n >= min_blk_instr_for_fuse && seg_r * seg_r <= n * 2u) {
                    sg->M = (Mat64 *)malloc(sizeof(Mat64));
                    sg->csr = (Csr64 *)malloc(sizeof(Csr64));
                    if (sg->M && sg->csr) {
                        sg->is_fused = 1u;
                        fuse_affine_slice(instrs, base, n, sg->M);
                        mat_to_csr(sg->M, sg->csr);
                        cb->live_mask |= (1ULL << GNO_V84_CONST_LANE);
                    }
                }
            }
        } else {
            uint32_t pos = 0u;
            while (pos < n && cb->n_segs < GNO_V84_MAX_SEGS_PER_BLK) {
                if (is_affine_op(instrs[base + pos].op)) {
                    uint32_t s0 = pos;
                    uint64_t seg_touch = 0ULL;
                    while (pos < n && is_affine_op(instrs[base + pos].op)) {
                        if (instrs[base + pos].dst < GNO_V84_CONST_LANE) seg_touch |= (1ULL << instrs[base + pos].dst);
                        if (instrs[base + pos].src < GNO_V84_CONST_LANE) seg_touch |= (1ULL << instrs[base + pos].src);
                        pos++;
                    }
                    uint32_t len = pos - s0;
                    uint32_t seg_r = popcount64(seg_touch);
                    BlockSeg *sg = &cb->segs[cb->n_segs++];
                    sg->start = base + s0;
                    sg->len = len;
                    if (len >= min_blk_instr_for_fuse && seg_r * seg_r <= len * 2u) {
                        sg->M = (Mat64 *)malloc(sizeof(Mat64));
                        sg->csr = (Csr64 *)malloc(sizeof(Csr64));
                        if (sg->M && sg->csr) {
                            sg->is_fused = 1u;
                            fuse_affine_slice(instrs, sg->start, len, sg->M);
                            mat_to_csr(sg->M, sg->csr);
                            cb->live_mask |= (1ULL << GNO_V84_CONST_LANE);
                        }
                    }
                } else {
                    uint32_t s0 = pos;
                    while (pos < n && !is_affine_op(instrs[base + pos].op)) pos++;
                    BlockSeg *sg = &cb->segs[cb->n_segs++];
                    sg->start = base + s0;
                    sg->len = pos - s0;
                    sg->is_fused = 0u;
                }
            }
        }
    }

    /* Detect pure-affine single-block AND multi-block cycles */
    for (uint32_t h = 0u; h < n_blocks; h++) {
        if (!cblks[h].is_pure_affine) continue;
        uint32_t path[GNO_V84_MAX_CYCLE_LEN];
        uint32_t cur = h;
        uint32_t len = 0u;
        uint32_t visited_mask = 0u;
        int found = 0;

        while (len < GNO_V84_MAX_CYCLE_LEN && cur < n_blocks) {
            if (!cblks[cur].is_pure_affine) break;
            if (visited_mask & (1u << cur)) break;
            visited_mask |= (1u << cur);
            path[len++] = cur;

            uint32_t tk = blocks[cur].term_kind;
            if (tk == GNO_V84_TERM_LOOP_DEC) {
                if (blocks[cur].target_true == h) found = 1;
                break;
            } else if (tk == GNO_V84_TERM_JUMP) {
                cur = blocks[cur].target_true;
            } else {
                break;
            }
        }

        if (!found) continue;
        uint32_t latch = path[len - 1u];
        uint32_t cr = blocks[latch].cond_reg;
        if (cr >= GNO_V84_CONST_LANE) continue;

        int writes_cr = 0;
        uint64_t cyc_live = (1ULL << GNO_V84_CONST_LANE);
        uint64_t cyc_dirty = 0ULL;
        for (uint32_t p = 0u; p < len; p++) {
            uint32_t bk = path[p];
            cyc_live |= cblks[bk].live_mask;
            uint32_t base = blocks[bk].instr_offset;
            uint32_t ni = blocks[bk].n_instr;
            for (uint32_t i = 0u; i < ni; i++) {
                if (instrs[base + i].dst == cr) { writes_cr = 1; break; }
                if (instrs[base + i].op == GNO_V84_OP_SWAP && instrs[base + i].src == cr) { writes_cr = 1; break; }
                if (instrs[base + i].dst < GNO_V84_CONST_LANE) cyc_dirty |= (1ULL << instrs[base + i].dst);
                if (instrs[base + i].op == GNO_V84_OP_SWAP && instrs[base + i].src < GNO_V84_CONST_LANE) {
                    cyc_dirty |= (1ULL << instrs[base + i].src);
                }
            }
            if (writes_cr) break;
        }
        if (writes_cr) continue;

        Mat64 *Mc = (Mat64 *)malloc(sizeof(Mat64));
        if (!Mc) continue;
        fuse_affine_slice(instrs, blocks[path[0]].instr_offset, blocks[path[0]].n_instr, Mc);
        for (uint32_t p = 1u; p < len; p++) {
            Mat64 Mb, Mtmp;
            fuse_affine_slice(instrs, blocks[path[p]].instr_offset, blocks[path[p]].n_instr, &Mb);
            mat_mul(&Mtmp, &Mb, Mc);
            *Mc = Mtmp;
        }
        cblks[h].is_cycle_header = 1u;
        cblks[h].cycle_len = len;
        cblks[h].cycle_cond_reg = cr;
        cblks[h].cycle_exit_pc = blocks[latch].target_false;
        cblks[h].cycle_live_mask = cyc_live;
        cblks[h].cycle_dirty_mask = cyc_dirty;
        cblks[h].M_cycle = Mc;
    }

    *out_global_dirty = g_dirty;
}

static int ensure_dyadic_powers(CompiledBlock *cb, uint32_t max_bit) {
    if (max_bit >= GNO_V84_MAX_POWERS) max_bit = GNO_V84_MAX_POWERS - 1u;
    if (!cb->dyadic_M) {
        cb->dyadic_M = (Mat64 *)malloc(GNO_V84_MAX_POWERS * sizeof(Mat64));
        cb->dyadic_csr = (Csr64 *)malloc(GNO_V84_MAX_POWERS * sizeof(Csr64));
        if (!cb->dyadic_M || !cb->dyadic_csr) return 0;
    }
    if (cb->dyadic_built == 0u) {
        cb->dyadic_M[0] = *cb->M_cycle;
        mat_to_csr(&cb->dyadic_M[0], &cb->dyadic_csr[0]);
        cb->dyadic_built = 1u;
    }
    while (cb->dyadic_built <= max_bit) {
        uint32_t j = cb->dyadic_built;
        mat_mul(&cb->dyadic_M[j], &cb->dyadic_M[j - 1u], &cb->dyadic_M[j - 1u]);
        mat_to_csr(&cb->dyadic_M[j], &cb->dyadic_csr[j]);
        cb->dyadic_built = j + 1u;
    }
    return 1;
}

/* ========================================================================= */
/* Contiguous Micro-Batch Apply Kernels (AVX-512 / Scalar)                   */
/* ========================================================================= */
static void apply_mat_contig(
    const Mat64 *M,
    const Csr64 *csr,
    uint32_t density_thresh,
    const uint64_t * __restrict__ src,
    uint64_t * __restrict__ dst,
    uint32_t sub_B,
    uint64_t live_mask
) {
    uint64_t active = csr->active_row_mask;
    if (csr->density_permille < density_thresh) {
        for (uint32_t r = 0u; r < GNO_V84_CONST_LANE; r++) {
            if (!((live_mask >> r) & 1ULL)) continue;
            uint64_t *dr = dst + (size_t)r * sub_B;
            if (!((active >> r) & 1ULL)) {
                memcpy(dr, src + (size_t)r * sub_B, sub_B * sizeof(uint64_t));
                continue;
            }
            uint32_t p0 = csr->row_ptr[r], p1 = csr->row_ptr[r + 1u];
            if (p0 == p1) {
                memset(dr, 0, sub_B * sizeof(uint64_t));
                continue;
            }
            uint32_t c0 = csr->col_idx[p0];
            uint64_t v0 = csr->vals[p0];
            const uint64_t *s0 = src + (size_t)c0 * sub_B;
            uint32_t b = 0u;
#if GNO_V84_HAS_AVX512
            __m512i vv0 = _mm512_set1_epi64((long long)v0);
            for (; b + 8u <= sub_B; b += 8u) {
                __m512i x = _mm512_loadu_si512((const void *)(s0 + b));
                __m512i acc = (v0 == 1ULL) ? x : _mm512_mullo_epi64(x, vv0);
                for (uint32_t p = p0 + 1u; p < p1; p++) {
                    uint64_t vp = csr->vals[p];
                    const uint64_t *sp = src + (size_t)csr->col_idx[p] * sub_B;
                    __m512i xp = _mm512_loadu_si512((const void *)(sp + b));
                    if (vp == 1ULL) acc = _mm512_add_epi64(acc, xp);
                    else if (vp == (uint64_t)-1LL) acc = _mm512_sub_epi64(acc, xp);
                    else acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(xp, _mm512_set1_epi64((long long)vp)));
                }
                _mm512_storeu_si512((void *)(dr + b), acc);
            }
#endif
            for (; b < sub_B; b++) {
                uint64_t acc = v0 * s0[b];
                for (uint32_t p = p0 + 1u; p < p1; p++) {
                    acc += csr->vals[p] * src[(size_t)csr->col_idx[p] * sub_B + b];
                }
                dr[b] = acc;
            }
        }
    } else {
        for (uint32_t r = 0u; r < GNO_V84_CONST_LANE; r++) {
            if (!((live_mask >> r) & 1ULL)) continue;
            uint64_t *dr = dst + (size_t)r * sub_B;
            if (!((active >> r) & 1ULL)) {
                memcpy(dr, src + (size_t)r * sub_B, sub_B * sizeof(uint64_t));
                continue;
            }
            const uint64_t *mr = M->a[r];
            uint32_t b = 0u;
#if GNO_V84_HAS_AVX512
            for (; b + 8u <= sub_B; b += 8u) {
                __m512i acc = _mm512_setzero_si512();
                for (uint32_t c = 0u; c < GNO_V84_DIM; c++) {
                    uint64_t mc = mr[c];
                    if (!mc) continue;
                    __m512i xc = _mm512_loadu_si512((const void *)(src + (size_t)c * sub_B + b));
                    if (mc == 1ULL) acc = _mm512_add_epi64(acc, xc);
                    else acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(xc, _mm512_set1_epi64((long long)mc)));
                }
                _mm512_storeu_si512((void *)(dr + b), acc);
            }
#endif
            for (; b < sub_B; b++) {
                uint64_t acc = 0ULL;
                for (uint32_t c = 0u; c < GNO_V84_DIM; c++) {
                    if (mr[c]) acc += mr[c] * src[(size_t)c * sub_B + b];
                }
                dr[b] = acc;
            }
        }
    }
    if ((live_mask >> GNO_V84_CONST_LANE) & 1ULL) {
        memcpy(dst + (size_t)GNO_V84_CONST_LANE * sub_B, src + (size_t)GNO_V84_CONST_LANE * sub_B, sub_B * sizeof(uint64_t));
    }
}

static void exec_raw_slice_contig(
    const GnoV84Instr *prog,
    uint32_t start,
    uint32_t len,
    uint64_t *S,
    const uint32_t *orig_idx,
    TxLog *tx_logs,
    const uint64_t *mem,
    uint32_t mem_mask,
    uint32_t sub_B,
    uint64_t *io_mem_ops
) {
    uint64_t mem_ops = 0ULL;
    for (uint32_t i = 0u; i < len; i++) {
        GnoV84Instr ins = prog[start + i];
        uint32_t d = ins.dst, s = ins.src;
        uint64_t imm = ins.imm;

        if (ins.op == GNO_V84_OP_LOAD_IND) {
            if (d >= GNO_V84_CONST_LANE || s >= GNO_V84_DIM) continue;
            uint64_t *dr = S + (size_t)d * sub_B;
            const uint64_t *sr = S + (size_t)s * sub_B;
            for (uint32_t b = 0u; b < sub_B; b++) {
                uint32_t addr = (uint32_t)((sr[b] + imm) & (uint64_t)mem_mask);
                uint32_t cid = orig_idx ? orig_idx[b] : b;
                dr[b] = tx_read(&tx_logs[cid], mem, addr);
            }
            mem_ops += sub_B;
            continue;
        }
        if (ins.op == GNO_V84_OP_STORE_IND) {
            if (d >= GNO_V84_DIM || s >= GNO_V84_DIM) continue;
            const uint64_t *dr = S + (size_t)d * sub_B;
            const uint64_t *sr = S + (size_t)s * sub_B;
            for (uint32_t b = 0u; b < sub_B; b++) {
                uint32_t addr = (uint32_t)((dr[b] + imm) & (uint64_t)mem_mask);
                uint32_t cid = orig_idx ? orig_idx[b] : b;
                tx_write(&tx_logs[cid], addr, sr[b]);
            }
            mem_ops += sub_B;
            continue;
        }

        if (d >= GNO_V84_CONST_LANE) continue;
        uint64_t *dr = S + (size_t)d * sub_B;
        uint64_t *sr = (s < GNO_V84_DIM) ? (S + (size_t)s * sub_B) : NULL;
        uint32_t b = 0u;

        switch (ins.op) {
            case GNO_V84_OP_MOV:
                if (sr) memcpy(dr, sr, sub_B * sizeof(uint64_t));
                break;
            case GNO_V84_OP_ADD:
                if (sr) {
#if GNO_V84_HAS_AVX512
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512(dr + b, _mm512_add_epi64(_mm512_loadu_si512(dr + b), _mm512_loadu_si512(sr + b)));
#endif
                    for (; b < sub_B; b++) dr[b] += sr[b];
                }
                break;
            case GNO_V84_OP_SUB:
                if (sr) {
#if GNO_V84_HAS_AVX512
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512(dr + b, _mm512_sub_epi64(_mm512_loadu_si512(dr + b), _mm512_loadu_si512(sr + b)));
#endif
                    for (; b < sub_B; b++) dr[b] -= sr[b];
                }
                break;
            case GNO_V84_OP_ADDI: {
#if GNO_V84_HAS_AVX512
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512(dr + b, _mm512_add_epi64(_mm512_loadu_si512(dr + b), vi));
#endif
                for (; b < sub_B; b++) dr[b] += imm;
                break;
            }
            case GNO_V84_OP_MULI: {
#if GNO_V84_HAS_AVX512
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512(dr + b, _mm512_mullo_epi64(_mm512_loadu_si512(dr + b), vi));
#endif
                for (; b < sub_B; b++) dr[b] *= imm;
                break;
            }
            case GNO_V84_OP_MAC:
                if (sr) {
#if GNO_V84_HAS_AVX512
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512(dr + b, _mm512_add_epi64(_mm512_loadu_si512(dr + b), _mm512_mullo_epi64(_mm512_loadu_si512(sr + b), vi)));
#endif
                    for (; b < sub_B; b++) dr[b] += imm * sr[b];
                }
                break;
            case GNO_V84_OP_SWAP:
                if (s < GNO_V84_CONST_LANE && s != d && sr) {
                    for (uint32_t j = 0u; j < sub_B; j++) { uint64_t t = dr[j]; dr[j] = sr[j]; sr[j] = t; }
                }
                break;
            case GNO_V84_OP_LOADI:
                for (uint32_t j = 0u; j < sub_B; j++) dr[j] = imm;
                break;
            case GNO_V84_OP_XOR:
                if (sr) {
#if GNO_V84_HAS_AVX512
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512(dr + b, _mm512_xor_si512(_mm512_loadu_si512(dr + b), _mm512_loadu_si512(sr + b)));
#endif
                    for (; b < sub_B; b++) dr[b] ^= sr[b];
                }
                break;
            case GNO_V84_OP_XORI: {
#if GNO_V84_HAS_AVX512
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512(dr + b, _mm512_xor_si512(_mm512_loadu_si512(dr + b), vi));
#endif
                for (; b < sub_B; b++) dr[b] ^= imm;
                break;
            }
            case GNO_V84_OP_AND:
                if (sr) {
#if GNO_V84_HAS_AVX512
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512(dr + b, _mm512_and_si512(_mm512_loadu_si512(dr + b), _mm512_loadu_si512(sr + b)));
#endif
                    for (; b < sub_B; b++) dr[b] &= sr[b];
                }
                break;
            case GNO_V84_OP_ANDI: {
#if GNO_V84_HAS_AVX512
                __m512i vi = _mm512_set1_epi64((long long)imm);
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512(dr + b, _mm512_and_si512(_mm512_loadu_si512(dr + b), vi));
#endif
                for (; b < sub_B; b++) dr[b] &= imm;
                break;
            }
            case GNO_V84_OP_OR:
                if (sr) {
#if GNO_V84_HAS_AVX512
                    for (; b + 8u <= sub_B; b += 8u)
                        _mm512_storeu_si512(dr + b, _mm512_or_si512(_mm512_loadu_si512(dr + b), _mm512_loadu_si512(sr + b)));
#endif
                    for (; b < sub_B; b++) dr[b] |= sr[b];
                }
                break;
            case GNO_V84_OP_SHLI: {
                uint32_t sh = (uint32_t)(imm & 63ULL);
#if GNO_V84_HAS_AVX512
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512(dr + b, _mm512_slli_epi64(_mm512_loadu_si512(dr + b), sh));
#endif
                for (; b < sub_B; b++) dr[b] <<= sh;
                break;
            }
            case GNO_V84_OP_SHRI: {
                uint32_t sh = (uint32_t)(imm & 63ULL);
#if GNO_V84_HAS_AVX512
                for (; b + 8u <= sub_B; b += 8u)
                    _mm512_storeu_si512(dr + b, _mm512_srli_epi64(_mm512_loadu_si512(dr + b), sh));
#endif
                for (; b < sub_B; b++) dr[b] >>= sh;
                break;
            }
            case GNO_V84_OP_CMOV_LT:
                if (sr) {
                    for (uint32_t j = 0u; j < sub_B; j++) {
                        if (dr[j] < imm) dr[j] = sr[j];
                    }
                }
                break;
            default:
                break;
        }
    }
    *io_mem_ops += mem_ops;
}

static inline uint32_t eval_terminator(const GnoV84BlockDesc *blk, uint64_t *reg) {
    uint32_t cr = blk->cond_reg < GNO_V84_DIM ? blk->cond_reg : 0u;
    switch (blk->term_kind) {
        case GNO_V84_TERM_HALT:
            return GNO_V84_HALT_PC;
        case GNO_V84_TERM_JUMP:
            return blk->target_true;
        case GNO_V84_TERM_BRANCH_BIT:
            return ((reg[cr] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false;
        case GNO_V84_TERM_BRANCH_LT:
            return (reg[cr] < blk->cond_imm) ? blk->target_true : blk->target_false;
        case GNO_V84_TERM_LOOP_DEC:
            if (reg[cr] > 1ULL) {
                reg[cr] -= 1ULL;
                return blk->target_true;
            } else {
                reg[cr] = 0ULL;
                return blk->target_false;
            }
        default:
            return GNO_V84_HALT_PC;
    }
}

static inline void exec_scalar_instr(
    GnoV84Instr ins,
    uint64_t *reg,
    TxLog *log,
    const uint64_t *mem,
    uint32_t mem_mask,
    uint64_t *io_mem_ops
) {
    uint32_t d = ins.dst, s = ins.src;
    if (ins.op == GNO_V84_OP_LOAD_IND) {
        if (d < GNO_V84_CONST_LANE && s < GNO_V84_DIM) {
            uint32_t addr = (uint32_t)((reg[s] + ins.imm) & (uint64_t)mem_mask);
            reg[d] = tx_read(log, mem, addr);
            (*io_mem_ops)++;
        }
        return;
    }
    if (ins.op == GNO_V84_OP_STORE_IND) {
        if (d < GNO_V84_DIM && s < GNO_V84_DIM) {
            uint32_t addr = (uint32_t)((reg[d] + ins.imm) & (uint64_t)mem_mask);
            tx_write(log, addr, reg[s]);
            (*io_mem_ops)++;
        }
        return;
    }
    if (d >= GNO_V84_CONST_LANE) return;
    switch (ins.op) {
        case GNO_V84_OP_MOV:     if (s < GNO_V84_DIM) reg[d] = reg[s]; break;
        case GNO_V84_OP_ADD:     if (s < GNO_V84_DIM) reg[d] += reg[s]; break;
        case GNO_V84_OP_SUB:     if (s < GNO_V84_DIM) reg[d] -= reg[s]; break;
        case GNO_V84_OP_ADDI:    reg[d] += ins.imm; break;
        case GNO_V84_OP_MULI:    reg[d] *= ins.imm; break;
        case GNO_V84_OP_MAC:     if (s < GNO_V84_DIM) reg[d] += ins.imm * reg[s]; break;
        case GNO_V84_OP_SWAP:    if (s < GNO_V84_CONST_LANE && s != d) { uint64_t t = reg[d]; reg[d] = reg[s]; reg[s] = t; } break;
        case GNO_V84_OP_LOADI:   reg[d] = ins.imm; break;
        case GNO_V84_OP_XOR:     if (s < GNO_V84_DIM) reg[d] ^= reg[s]; break;
        case GNO_V84_OP_XORI:    reg[d] ^= ins.imm; break;
        case GNO_V84_OP_AND:     if (s < GNO_V84_DIM) reg[d] &= reg[s]; break;
        case GNO_V84_OP_ANDI:    reg[d] &= ins.imm; break;
        case GNO_V84_OP_OR:      if (s < GNO_V84_DIM) reg[d] |= reg[s]; break;
        case GNO_V84_OP_SHLI:    reg[d] <<= (ins.imm & 63ULL); break;
        case GNO_V84_OP_SHRI:    reg[d] >>= (ins.imm & 63ULL); break;
        case GNO_V84_OP_CMOV_LT: if (s < GNO_V84_DIM && reg[d] < ins.imm) reg[d] = reg[s]; break;
        default: break;
    }
}

static void gather_subbatch_masked(
    const uint64_t *S, uint32_t B, const uint32_t *idx, uint32_t sub_B, uint64_t mask, uint64_t *buf
) {
    uint64_t m = mask;
    while (m) {
        uint32_t r = (uint32_t)__builtin_ctzll(m);
        m &= m - 1ULL;
        const uint64_t *sr = S + (size_t)r * B;
        uint64_t *dr = buf + (size_t)r * sub_B;
        for (uint32_t i = 0u; i < sub_B; i++) dr[i] = sr[idx[i]];
    }
}

static void scatter_subbatch_masked(
    uint64_t *S, uint32_t B, const uint32_t *idx, uint32_t sub_B, uint64_t mask, const uint64_t *buf
) {
    uint64_t m = mask & ~(1ULL << GNO_V84_CONST_LANE);
    while (m) {
        uint32_t r = (uint32_t)__builtin_ctzll(m);
        m &= m - 1ULL;
        uint64_t *dr = S + (size_t)r * B;
        const uint64_t *sr = buf + (size_t)r * sub_B;
        for (uint32_t i = 0u; i < sub_B; i++) dr[idx[i]] = sr[i];
    }
}

/* ========================================================================= */
/* Main Public Entrypoint                                                    */
/* ========================================================================= */
int gno_v84_run_cfg_mem(
    const GnoV84Instr *instrs,
    uint32_t n_instrs,
    const GnoV84BlockDesc *blocks,
    uint32_t n_blocks,
    const uint32_t *init_pc,
    const uint32_t *init_loop_cnt,
    uint32_t batch_size,
    uint32_t mem_words,
    uint32_t max_steps,
    uint32_t mode,
    const GnoV84Policy *policy,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV84BenchResult *out
) {
    if (!instrs || !blocks || !init_pc || !out || batch_size == 0u || n_blocks == 0u || n_blocks > GNO_V84_MAX_BLOCKS) {
        return -1;
    }
    if (mem_words == 0u || (mem_words & (mem_words - 1u)) != 0u) return -1;
    (void)n_instrs;

    GnoV84Policy pol = {350u, 700u, 8u, 4u, 1u};
    if (policy) pol = *policy;

    const uint32_t B = batch_size;
    const uint32_t mem_mask = mem_words - 1u;

    uint64_t *S        = (uint64_t *)malloc((size_t)GNO_V84_DIM * B * sizeof(uint64_t));
    uint64_t *S_snap   = (uint64_t *)malloc((size_t)GNO_V84_DIM * B * sizeof(uint64_t));
    uint64_t *buf_a    = (uint64_t *)malloc((size_t)GNO_V84_DIM * B * sizeof(uint64_t));
    uint64_t *buf_b    = (uint64_t *)malloc((size_t)GNO_V84_DIM * B * sizeof(uint64_t));
    uint64_t *mem      = (uint64_t *)malloc((size_t)mem_words * sizeof(uint64_t));
    uint32_t *last_wr  = (uint32_t *)malloc((size_t)mem_words * sizeof(uint32_t));
    uint32_t *pc       = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    uint32_t *steps    = (uint32_t *)calloc((size_t)B, sizeof(uint32_t));
    uint32_t *bkt_idx  = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    uint32_t *sub_idx  = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    uint32_t *act_idx  = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    uint32_t *dyad_t   = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    uint8_t  *aborted  = (uint8_t  *)calloc((size_t)B, sizeof(uint8_t));
    TxLog    *tx_logs  = (TxLog    *)calloc((size_t)B, sizeof(TxLog));
    CompiledBlock *cblks = (CompiledBlock *)calloc(n_blocks, sizeof(CompiledBlock));

    if (!S || !S_snap || !buf_a || !buf_b || !mem || !last_wr || !pc || !steps || !bkt_idx || !sub_idx || !act_idx || !dyad_t || !aborted || !tx_logs || !cblks) {
        free(S); free(S_snap); free(buf_a); free(buf_b); free(mem); free(last_wr);
        free(pc); free(steps); free(bkt_idx); free(sub_idx); free(act_idx); free(dyad_t); free(aborted); free(tx_logs);
        free_compiled_blocks(cblks, n_blocks);
        return -2;
    }

    uint64_t rng = (uint64_t)seed * 0x9E3779B97F4A7C15ULL + 1ULL;
    for (uint32_t r = 0u; r < GNO_V84_CONST_LANE; r++) {
        for (uint32_t b = 0u; b < B; b++) S[(size_t)r * B + b] = splitmix64(&rng);
    }
    for (uint32_t b = 0u; b < B; b++) S[(size_t)GNO_V84_CONST_LANE * B + b] = 1ULL;
    if (init_loop_cnt) {
        for (uint32_t b = 0u; b < B; b++) S[b] = (uint64_t)init_loop_cnt[b];
    }
    for (uint32_t w = 0u; w < mem_words; w++) mem[w] = splitmix64(&rng);
    memcpy(pc, init_pc, (size_t)B * sizeof(uint32_t));

    /* Compile phase (lightweight: lazy-allocated matrices, ~5-15 us) */
    double t_c0 = now_us();
    uint64_t global_dirty = 0ULL;
    if (mode == GNO_V84_MODE_CFG_PC_COMPACT_MEM || mode == GNO_V84_MODE_CFG_CYCLE_DYADIC_MEM || mode == GNO_V84_MODE_AUTO) {
        compile_cfg_blocks(instrs, blocks, n_blocks, pol.min_blk_instr_for_fuse, cblks, &global_dirty);
    } else {
        for (uint32_t k = 0u; k < n_blocks; k++) {
            uint32_t base = blocks[k].instr_offset;
            for (uint32_t i = 0u; i < blocks[k].n_instr; i++) {
                uint8_t op = instrs[base + i].op;
                if (op != GNO_V84_OP_STORE_IND) {
                    if (instrs[base + i].dst < GNO_V84_CONST_LANE) global_dirty |= (1ULL << instrs[base + i].dst);
                    if (op == GNO_V84_OP_SWAP && instrs[base + i].src < GNO_V84_CONST_LANE) global_dirty |= (1ULL << instrs[base + i].src);
                }
            }
            if (blocks[k].term_kind == GNO_V84_TERM_LOOP_DEC && blocks[k].cond_reg < GNO_V84_CONST_LANE) {
                global_dirty |= (1ULL << blocks[k].cond_reg);
            }
        }
    }

    uint32_t sel_mode = mode;
    if (mode == GNO_V84_MODE_AUTO) {
        int has_cycle = 0;
        for (uint32_t k = 0u; k < n_blocks; k++) {
            if (cblks[k].is_cycle_header) { has_cycle = 1; break; }
        }
        if (B < 16u) {
            sel_mode = GNO_V84_MODE_SCALAR_CFG_MEM;
        } else if (has_cycle) {
            sel_mode = GNO_V84_MODE_CFG_CYCLE_DYADIC_MEM;
        } else {
            sel_mode = GNO_V84_MODE_CFG_PC_COMPACT_MEM;
        }
    }

    if (pol.delta_rollback) {
        uint64_t dm = global_dirty;
        while (dm) {
            uint32_t r = (uint32_t)__builtin_ctzll(dm);
            dm &= dm - 1ULL;
            memcpy(S_snap + (size_t)r * B, S + (size_t)r * B, B * sizeof(uint64_t));
        }
    } else {
        memcpy(S_snap, S, (size_t)GNO_V84_DIM * B * sizeof(uint64_t));
    }
    double t_c1 = now_us();

    /* Execution phase */
    double t_e0 = now_us();
    uint32_t supersteps = 0u;
    uint32_t cycle_collapses = 0u;
    uint32_t max_cycle_len_collapsed = 0u;
    uint64_t total_block_execs = 0ULL;
    uint64_t total_instr_execs = 0ULL;
    uint64_t total_mem_ops = 0ULL;

    if (sel_mode == GNO_V84_MODE_SCALAR_CFG_MEM) {
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t cur_pc = pc[b];
            if (cur_pc >= n_blocks) continue;
            uint64_t reg[GNO_V84_DIM];
            for (uint32_t r = 0u; r < GNO_V84_DIM; r++) reg[r] = S[(size_t)r * B + b];
            uint32_t st = 0u;
            while (cur_pc < n_blocks && st < max_steps) {
                const GnoV84BlockDesc *blk = &blocks[cur_pc];
                uint32_t base = blk->instr_offset;
                uint32_t ni = blk->n_instr;
                for (uint32_t i = 0u; i < ni; i++) {
                    exec_scalar_instr(instrs[base + i], reg, &tx_logs[b], mem, mem_mask, &total_mem_ops);
                }
                total_block_execs++;
                total_instr_execs += ni;
                cur_pc = eval_terminator(blk, reg);
                st++;
            }
            pc[b] = cur_pc;
            for (uint32_t r = 0u; r < GNO_V84_CONST_LANE; r++) S[(size_t)r * B + b] = reg[r];
        }
    } else if (sel_mode == GNO_V84_MODE_SIMT_DIVERGENT_MEM) {
        uint64_t reg[GNO_V84_DIM];
        for (uint32_t step = 0u; step < max_steps; step++) {
            uint32_t active_mask = 0u;
            for (uint32_t b = 0u; b < B; b++) {
                if (pc[b] < n_blocks) active_mask |= (1u << pc[b]);
            }
            if (active_mask == 0u) break;
            supersteps++;
            for (uint32_t k = 0u; k < n_blocks; k++) {
                if (!((active_mask >> k) & 1u)) continue;
                const GnoV84BlockDesc *blk = &blocks[k];
                uint32_t base = blk->instr_offset;
                uint32_t ni = blk->n_instr;
                for (uint32_t b = 0u; b < B; b++) {
                    if (pc[b] != k) continue;
                    for (uint32_t r = 0u; r < GNO_V84_DIM; r++) reg[r] = S[(size_t)r * B + b];
                    for (uint32_t i = 0u; i < ni; i++) {
                        exec_scalar_instr(instrs[base + i], reg, &tx_logs[b], mem, mem_mask, &total_mem_ops);
                    }
                    pc[b] = eval_terminator(blk, reg);
                    for (uint32_t r = 0u; r < GNO_V84_CONST_LANE; r++) S[(size_t)r * B + b] = reg[r];
                    total_block_execs++;
                    total_instr_execs += ni;
                }
            }
        }
    } else {
        int allow_dyadic = (sel_mode == GNO_V84_MODE_CFG_CYCLE_DYADIC_MEM);
        uint32_t bkt_cnt[GNO_V84_MAX_BLOCKS];
        uint32_t bkt_off[GNO_V84_MAX_BLOCKS];
        uint32_t bkt_cur[GNO_V84_MAX_BLOCKS];

        while (1) {
            memset(bkt_cnt, 0, n_blocks * sizeof(uint32_t));
            uint32_t active_total = 0u;
            for (uint32_t b = 0u; b < B; b++) {
                if (pc[b] < n_blocks && steps[b] < max_steps) {
                    bkt_cnt[pc[b]]++;
                    active_total++;
                }
            }
            if (active_total == 0u) break;
            supersteps++;

            uint32_t off = 0u;
            for (uint32_t k = 0u; k < n_blocks; k++) {
                bkt_off[k] = off;
                bkt_cur[k] = off;
                off += bkt_cnt[k];
            }
            for (uint32_t b = 0u; b < B; b++) {
                if (pc[b] < n_blocks && steps[b] < max_steps) {
                    bkt_idx[bkt_cur[pc[b]]++] = b;
                }
            }

            for (uint32_t k = 0u; k < n_blocks; k++) {
                uint32_t sub_B = bkt_cnt[k];
                if (sub_B == 0u) continue;
                const uint32_t *idx = bkt_idx + bkt_off[k];
                CompiledBlock *cb = &cblks[k];
                const GnoV84BlockDesc *blk = &blocks[k];

                if (allow_dyadic && cb->is_cycle_header) {
                    uint32_t m = cb->cycle_len;
                    uint32_t cr = cb->cycle_cond_reg;
                    uint32_t elig_B = 0u;
                    uint32_t t_max = 0u;
                    for (uint32_t i = 0u; i < sub_B; i++) {
                        uint32_t b = idx[i];
                        uint32_t rem = max_steps - steps[b];
                        if (rem < m) continue;
                        uint32_t q_max = rem / m;
                        uint64_t cval = S[(size_t)cr * B + b];
                        uint32_t tb;
                        if (cval <= 1ULL) tb = 1u;
                        else if (cval <= (uint64_t)q_max) tb = (uint32_t)cval;
                        else tb = q_max;
                        if (tb > t_max) t_max = tb;
                        dyad_t[elig_B] = tb;
                        sub_idx[elig_B++] = b;
                    }
                    if (elig_B > 0u && t_max >= pol.min_t_for_dyadic) {
                        uint32_t max_bit = 0u;
                        while (((1u << (max_bit + 1u)) <= t_max) && (max_bit + 1u < GNO_V84_MAX_POWERS)) max_bit++;
                        if (ensure_dyadic_powers(cb, max_bit)) {
                            cycle_collapses++;
                            if (m > max_cycle_len_collapsed) max_cycle_len_collapsed = m;

                            uint64_t cyc_instrs = 0ULL;
                            {
                                uint32_t ck = k;
                                for (uint32_t p = 0u; p < m; p++) {
                                    cyc_instrs += blocks[ck].n_instr;
                                    ck = blocks[ck].target_true;
                                }
                            }

                            for (uint32_t j = 0u; j <= max_bit; j++) {
                                uint32_t bit = 1u << j;
                                uint32_t act = 0u;
                                for (uint32_t i = 0u; i < elig_B; i++) {
                                    if (dyad_t[i] & bit) act_idx[act++] = sub_idx[i];
                                }
                                if (act == 0u) continue;
                                if (act == B) {
                                    apply_mat_contig(&cb->dyadic_M[j], &cb->dyadic_csr[j], pol.density_thresh_permille, S, buf_b, B, cb->cycle_live_mask);
                                    uint64_t dm = cb->cycle_dirty_mask;
                                    while (dm) {
                                        uint32_t r = (uint32_t)__builtin_ctzll(dm);
                                        dm &= dm - 1ULL;
                                        memcpy(S + (size_t)r * B, buf_b + (size_t)r * B, B * sizeof(uint64_t));
                                    }
                                } else {
                                    gather_subbatch_masked(S, B, act_idx, act, cb->cycle_live_mask, buf_a);
                                    apply_mat_contig(&cb->dyadic_M[j], &cb->dyadic_csr[j], pol.density_thresh_permille, buf_a, buf_b, act, cb->cycle_live_mask);
                                    scatter_subbatch_masked(S, B, act_idx, act, cb->cycle_dirty_mask, buf_b);
                                }
                            }

                            for (uint32_t i = 0u; i < elig_B; i++) {
                                uint32_t b = sub_idx[i];
                                uint32_t tb = dyad_t[i];
                                uint64_t cval = S[(size_t)cr * B + b];
                                steps[b] += tb * m;
                                total_block_execs += (uint64_t)tb * m;
                                total_instr_execs += (uint64_t)tb * cyc_instrs;
                                if (cval <= 1ULL || (uint64_t)tb >= cval) {
                                    S[(size_t)cr * B + b] = 0ULL;
                                    pc[b] = cb->cycle_exit_pc;
                                } else {
                                    S[(size_t)cr * B + b] = cval - (uint64_t)tb;
                                    pc[b] = k;
                                }
                            }
                            continue;
                        }
                    }
                }

                /* Zero-copy in-place fast path when all B contexts are in block k */
                if (sub_B == B) {
                    uint64_t *cur = S;
                    uint64_t *nxt = buf_b;
                    for (uint32_t s = 0u; s < cb->n_segs; s++) {
                        const BlockSeg *sg = &cb->segs[s];
                        if (sg->is_fused) {
                            apply_mat_contig(sg->M, sg->csr, pol.density_thresh_permille, cur, nxt, B, cb->live_mask);
                            uint64_t *tmp = cur; cur = nxt; nxt = tmp;
                        } else {
                            exec_raw_slice_contig(instrs, sg->start, sg->len, cur, NULL, tx_logs, mem, mem_mask, B, &total_mem_ops);
                        }
                    }
                    if (cur != S) {
                        uint64_t dm = cb->dirty_mask;
                        while (dm) {
                            uint32_t r = (uint32_t)__builtin_ctzll(dm);
                            dm &= dm - 1ULL;
                            memcpy(S + (size_t)r * B, cur + (size_t)r * B, B * sizeof(uint64_t));
                        }
                    }
                } else {
                    gather_subbatch_masked(S, B, idx, sub_B, cb->live_mask, buf_a);
                    uint64_t *cur = buf_a;
                    uint64_t *nxt = buf_b;
                    for (uint32_t s = 0u; s < cb->n_segs; s++) {
                        const BlockSeg *sg = &cb->segs[s];
                        if (sg->is_fused) {
                            apply_mat_contig(sg->M, sg->csr, pol.density_thresh_permille, cur, nxt, sub_B, cb->live_mask);
                            uint64_t *tmp = cur; cur = nxt; nxt = tmp;
                        } else {
                            exec_raw_slice_contig(instrs, sg->start, sg->len, cur, idx, tx_logs, mem, mem_mask, sub_B, &total_mem_ops);
                        }
                    }
                    scatter_subbatch_masked(S, B, idx, sub_B, cb->dirty_mask, cur);
                }

                uint32_t cr = blk->cond_reg < GNO_V84_DIM ? blk->cond_reg : 0u;
                for (uint32_t i = 0u; i < sub_B; i++) {
                    uint32_t b = idx[i];
                    uint64_t cv = S[(size_t)cr * B + b];
                    uint32_t npc = GNO_V84_HALT_PC;
                    switch (blk->term_kind) {
                        case GNO_V84_TERM_HALT:
                            npc = GNO_V84_HALT_PC;
                            break;
                        case GNO_V84_TERM_JUMP:
                            npc = blk->target_true;
                            break;
                        case GNO_V84_TERM_BRANCH_BIT:
                            npc = ((cv >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false;
                            break;
                        case GNO_V84_TERM_BRANCH_LT:
                            npc = (cv < blk->cond_imm) ? blk->target_true : blk->target_false;
                            break;
                        case GNO_V84_TERM_LOOP_DEC:
                            if (cv > 1ULL) {
                                S[(size_t)cr * B + b] = cv - 1ULL;
                                npc = blk->target_true;
                            } else {
                                S[(size_t)cr * B + b] = 0ULL;
                                npc = blk->target_false;
                            }
                            break;
                        default:
                            npc = GNO_V84_HALT_PC;
                            break;
                    }
                    pc[b] = npc;
                    steps[b]++;
                }
                total_block_execs += sub_B;
                total_instr_execs += (uint64_t)sub_B * blk->n_instr;
            }
        }
    }
    double t_e1 = now_us();

    /* Deterministic OCC Commit, Conflict Detection & Dirty-Register Delta Rollback */
    double t_a0 = now_us();
    for (uint32_t w = 0u; w < mem_words; w++) last_wr[w] = 0xFFFFFFFFu;
    uint32_t tx_aborted = 0u;
    uint32_t tx_conflicts = 0u;

    for (uint32_t b = 0u; b < B; b++) {
        int conflict = 0;
        const TxLog *lg = &tx_logs[b];
        for (uint32_t i = 0u; i < lg->r_cnt; i++) {
            if (last_wr[lg->r_addr[i]] != 0xFFFFFFFFu) { conflict = 1; break; }
        }
        if (!conflict) {
            for (uint32_t i = 0u; i < lg->w_cnt; i++) {
                if (last_wr[lg->w_addr[i]] != 0xFFFFFFFFu) { conflict = 1; break; }
            }
        }
        int fault_abort = (tx_abort_every > 0u && (b % tx_abort_every == 0u));
        if (conflict || fault_abort) {
            aborted[b] = 1u;
            tx_aborted++;
            if (conflict) tx_conflicts++;
            if (pol.delta_rollback) {
                uint64_t dm = global_dirty;
                while (dm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(dm);
                    dm &= dm - 1ULL;
                    S[(size_t)r * B + b] = S_snap[(size_t)r * B + b];
                }
            } else {
                for (uint32_t r = 0u; r < GNO_V84_DIM; r++) S[(size_t)r * B + b] = S_snap[(size_t)r * B + b];
            }
        } else {
            for (uint32_t i = 0u; i < lg->w_cnt; i++) {
                uint32_t addr = lg->w_addr[i];
                mem[addr] = lg->w_val[i];
                last_wr[addr] = b;
            }
        }
    }
    double t_a1 = now_us();

    uint64_t digest = 0ULL;
    for (uint32_t r = 0u; r < GNO_V84_DIM; r++) {
        const uint64_t *sr = S + (size_t)r * B;
        for (uint32_t b = 0u; b < B; b++) {
            digest ^= sr[b] + 0x9E3779B97F4A7C15ULL + (digest << 6) + (digest >> 2);
        }
    }
    for (uint32_t b = 0u; b < B; b++) {
        digest ^= (uint64_t)pc[b] + 0x9E3779B97F4A7C15ULL + (digest << 6) + (digest >> 2);
    }
    for (uint32_t w = 0u; w < mem_words; w++) {
        digest ^= mem[w] + 0x9E3779B97F4A7C15ULL + (digest << 6) + (digest >> 2);
    }
    for (uint32_t b = 0u; b < B; b++) {
        digest ^= (uint64_t)aborted[b] + 0x9E3779B97F4A7C15ULL + (digest << 6) + (digest >> 2);
    }

    double compile_us = t_c1 - t_c0;
    double exec_us = t_e1 - t_e0;
    double tx_commit_us = t_a1 - t_a0;
    double total_us = compile_us + exec_us + tx_commit_us;

    out->mode_requested = mode;
    out->mode_selected = sel_mode;
    out->n_blocks = n_blocks;
    out->batch_size = B;
    out->mem_words = mem_words;
    out->max_steps = max_steps;
    out->supersteps = supersteps;
    out->cycle_collapses = cycle_collapses;
    out->max_cycle_len_collapsed = max_cycle_len_collapsed;
    out->dirty_regs = popcount64(global_dirty);
    out->tx_aborted = tx_aborted;
    out->tx_conflicts = tx_conflicts;
    out->total_block_execs = total_block_execs;
    out->total_instr_execs = total_instr_execs;
    out->total_mem_ops = total_mem_ops;
    out->compile_us = compile_us;
    out->exec_us = exec_us;
    out->tx_commit_us = tx_commit_us;
    out->total_us = total_us;
    out->g_eff_ops_per_sec = (total_us > 0.0) ? ((double)total_instr_execs / (total_us * 1e3)) : 0.0;
    out->state_xor_64 = digest;
    out->avx512_active = (uint32_t)GNO_V84_HAS_AVX512;

    free(S); free(S_snap); free(buf_a); free(buf_b); free(mem); free(last_wr);
    free(pc); free(steps); free(bkt_idx); free(sub_idx); free(act_idx); free(dyad_t); free(aborted); free(tx_logs);
    free_compiled_blocks(cblks, n_blocks);
    return 0;
}
