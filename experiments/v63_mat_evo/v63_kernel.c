/* GPU-Native OS v6.3 Kernel (`GNO-MAT-EVO`):
 * Hierarchical Exact-Integer Matrix/Affine ISA over Z/2^64Z +
 * Level-0 Scalar Reference, Level-1 Dense 17x17 Matrix, Level-2 Sparse Delta-CSR +
 * Dynamic AVX-512DQ 8-Wide uint64 Batch Execution & Transactional Rollback.
 */
#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v63.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline int is_affine_op(uint8_t op) {
    return (op >= GNO63_OP_MOVI && op <= GNO63_OP_MACI64) || (op == GNO63_OP_NOP);
}

typedef struct {
    uint8_t  kind;
    uint8_t  pad[3];
    GnoV63Insn barrier;
    uint32_t insn_count;
    uint32_t nnz;
    uint64_t M[GNO_V63_DIM][GNO_V63_DIM];
    uint8_t  num_dirty_rows;
    uint8_t  dirty_row[GNO_V63_REGS];
    uint16_t row_ptr[GNO_V63_REGS + 1u];
    uint8_t  col_idx[GNO_V63_MAX_NNZ];
    uint64_t coeffs[GNO_V63_MAX_NNZ];
} CompiledBlock63;

static void mat_identity(uint64_t M[GNO_V63_DIM][GNO_V63_DIM]) {
    memset(M, 0, sizeof(uint64_t) * GNO_V63_DIM * GNO_V63_DIM);
    for (uint32_t i = 0u; i < GNO_V63_DIM; i++) M[i][i] = 1ULL;
}

static void compose_affine_op(uint64_t M[GNO_V63_DIM][GNO_V63_DIM], const GnoV63Insn *ins) {
    uint32_t rd = ins->rd & 15u;
    uint32_t rs1 = ins->rs1 & 15u;
    uint32_t rs2 = ins->rs2 & 15u;
    uint64_t uimm = (uint64_t)(int64_t)ins->imm;
    uint64_t new_row[GNO_V63_DIM];

    switch (ins->op) {
        case GNO63_OP_NOP:
            return;
        case GNO63_OP_MOVI:
            memset(new_row, 0, sizeof(new_row));
            new_row[16] = uimm;
            break;
        case GNO63_OP_COPY:
            memcpy(new_row, M[rs1], sizeof(new_row));
            break;
        case GNO63_OP_ADD64:
            for (uint32_t j = 0u; j < GNO_V63_DIM; j++) new_row[j] = M[rs1][j] + M[rs2][j];
            break;
        case GNO63_OP_SUB64:
            for (uint32_t j = 0u; j < GNO_V63_DIM; j++) new_row[j] = M[rs1][j] - M[rs2][j];
            break;
        case GNO63_OP_ADDI64:
            for (uint32_t j = 0u; j < GNO_V63_DIM; j++) new_row[j] = M[rs1][j];
            new_row[16] += uimm;
            break;
        case GNO63_OP_MULI64:
            for (uint32_t j = 0u; j < GNO_V63_DIM; j++) new_row[j] = M[rs1][j] * uimm;
            break;
        case GNO63_OP_MACI64:
            for (uint32_t j = 0u; j < GNO_V63_DIM; j++) new_row[j] = M[rd][j] + M[rs1][j] * uimm;
            break;
        default:
            return;
    }
    memcpy(M[rd], new_row, sizeof(new_row));
}

static void build_sparse_delta(CompiledBlock63 *blk) {
    uint8_t dr = 0u;
    uint16_t nnz = 0u;
    blk->row_ptr[0] = 0u;
    for (uint32_t r = 0u; r < GNO_V63_REGS; r++) {
        uint16_t start = nnz;
        for (uint32_t c = 0u; c < GNO_V63_DIM; c++) {
            uint64_t diff = blk->M[r][c] - ((r == c) ? 1ULL : 0ULL);
            if (diff != 0ULL) {
                blk->col_idx[nnz] = (uint8_t)c;
                blk->coeffs[nnz] = diff;
                nnz++;
            }
        }
        if (nnz > start) {
            blk->dirty_row[dr] = (uint8_t)r;
            dr++;
            blk->row_ptr[dr] = nnz;
        }
    }
    blk->num_dirty_rows = dr;
    blk->nnz = nnz;
}

static uint32_t compile_program_v63(
    const GnoV63Insn *prog, uint32_t prog_len, const GnoV63Config *cfg,
    CompiledBlock63 *blocks, uint32_t *out_dense, uint32_t *out_sparse, uint32_t *out_nnz
) {
    uint32_t nb = 0u, nd = 0u, ns = 0u, tot_nnz = 0u;
    uint32_t win = cfg->fusion_window;
    if (win == 0u) win = 1u;

    uint32_t pc = 0u;
    while (pc < prog_len && nb < GNO_V63_MAX_BLOCKS) {
        if (cfg->exec_mode == GNO_V63_EXEC_SCALAR || !is_affine_op(prog[pc].op)) {
            CompiledBlock63 *b = &blocks[nb++];
            memset(b, 0, sizeof(*b));
            b->kind = 0u;
            b->barrier = prog[pc];
            b->insn_count = 1u;
            pc++;
            continue;
        }
        CompiledBlock63 *b = &blocks[nb++];
        memset(b, 0, sizeof(*b));
        mat_identity(b->M);
        uint32_t fused = 0u;
        while (pc < prog_len && fused < win && is_affine_op(prog[pc].op)) {
            compose_affine_op(b->M, &prog[pc]);
            pc++;
            fused++;
        }
        b->insn_count = fused;
        build_sparse_delta(b);
        tot_nnz += b->nnz;
        if (cfg->exec_mode == GNO_V63_EXEC_DENSE) {
            b->kind = 1u;
            nd++;
        } else if (cfg->exec_mode == GNO_V63_EXEC_SPARSE) {
            b->kind = 2u;
            ns++;
        } else {
            if (b->nnz * 100u <= cfg->sparsity_pct * GNO_V63_MAX_NNZ) {
                b->kind = 2u;
                ns++;
            } else {
                b->kind = 1u;
                nd++;
            }
        }
    }
    *out_dense = nd;
    *out_sparse = ns;
    *out_nnz = tot_nnz;
    return nb;
}

static inline void vec_fmadd_u64(uint64_t *dst, const uint64_t *src, uint64_t coeff, uint32_t B, uint32_t simd_w) {
    uint32_t i = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (simd_w >= 8u) {
        __m512i cv = _mm512_set1_epi64((long long)coeff);
        for (; i + 8u <= B; i += 8u) {
            __m512i dv = _mm512_loadu_si512((const void *)&dst[i]);
            __m512i sv = _mm512_loadu_si512((const void *)&src[i]);
            __m512i res = _mm512_add_epi64(dv, _mm512_mullo_epi64(sv, cv));
            _mm512_storeu_si512((void *)&dst[i], res);
        }
    }
#endif
#if defined(__AVX2__)
    if (simd_w >= 4u && coeff == 1ULL) {
        for (; i + 4u <= B; i += 4u) {
            __m256i dv = _mm256_loadu_si256((const __m256i *)&dst[i]);
            __m256i sv = _mm256_loadu_si256((const __m256i *)&src[i]);
            _mm256_storeu_si256((__m256i *)&dst[i], _mm256_add_epi64(dv, sv));
        }
    }
#endif
    (void)simd_w;
    if (coeff == 1ULL) {
        for (; i < B; i++) dst[i] += src[i];
    } else if (coeff == ~0ULL) {
        for (; i < B; i++) dst[i] -= src[i];
    } else {
        for (; i < B; i++) dst[i] += src[i] * coeff;
    }
}

typedef struct {
    uint32_t addr;
    uint64_t old_val;
} TxUndo63;

typedef struct {
    const CompiledBlock63 *blocks;
    uint32_t               num_blocks;
    uint32_t               num_procs;
    uint64_t               seed;
    GnoV63Config           cfg;
    _Atomic uint32_t       next_proc;
    uint64_t               worker_reg_xor[4];
    uint64_t               worker_mem_xor[4];
    uint32_t               worker_tx_aborts[4];
    uint32_t               worker_insns[4];
} BatchWorkerCtx;

typedef struct {
    BatchWorkerCtx *ctx;
    uint32_t        wid;
} WorkerArg63;

static void exec_batch_chunk(BatchWorkerCtx *ctx, uint32_t wid, uint32_t p0, uint32_t B) {
    uint64_t regs[GNO_V63_DIM][64] __attribute__((aligned(64)));
    uint64_t tmp[GNO_V63_REGS][64] __attribute__((aligned(64)));
    uint64_t *mem = (uint64_t *)malloc((size_t)B * GNO_V63_MEM_WORDS * sizeof(uint64_t));
    if (!mem) return;

    for (uint32_t b = 0u; b < B; b++) {
        uint32_t pid = p0 + b;
        for (uint32_t r = 0u; r < GNO_V63_REGS; r++) {
            regs[r][b] = mix64(ctx->seed ^ ((uint64_t)pid << 32) ^ (uint64_t)r);
        }
        regs[16][b] = 1ULL;
        for (uint32_t m = 0u; m < GNO_V63_MEM_WORDS; m++) {
            mem[(size_t)b * GNO_V63_MEM_WORDS + m] = mix64(ctx->seed ^ ((uint64_t)pid << 40) ^ ((uint64_t)m << 8));
        }
    }

    TxUndo63 undo[64][32];
    uint32_t ulen[64];
    uint8_t  in_tx[64];
    memset(ulen, 0, sizeof(ulen));
    memset(in_tx, 0, sizeof(in_tx));

    uint32_t simd_w = ctx->cfg.simd_width;
    uint32_t aborts = 0u;
    uint32_t insns = 0u;

    for (uint32_t bi = 0u; bi < ctx->num_blocks; bi++) {
        const CompiledBlock63 *blk = &ctx->blocks[bi];
        insns += blk->insn_count * B;

        if (blk->kind == 1u) {
            for (uint32_t r = 0u; r < GNO_V63_REGS; r++) {
                memset(tmp[r], 0, (size_t)B * sizeof(uint64_t));
                for (uint32_t c = 0u; c < GNO_V63_DIM; c++) {
                    uint64_t coeff = blk->M[r][c];
                    if (coeff != 0ULL) {
                        vec_fmadd_u64(tmp[r], regs[c], coeff, B, simd_w);
                    }
                }
            }
            for (uint32_t r = 0u; r < GNO_V63_REGS; r++) {
                memcpy(regs[r], tmp[r], (size_t)B * sizeof(uint64_t));
            }
        } else if (blk->kind == 2u) {
            uint8_t ndr = blk->num_dirty_rows;
            for (uint8_t di = 0u; di < ndr; di++) {
                uint8_t r = blk->dirty_row[di];
                memcpy(tmp[di], regs[r], (size_t)B * sizeof(uint64_t));
                uint16_t p_start = blk->row_ptr[di];
                uint16_t p_end = blk->row_ptr[di + 1u];
                for (uint16_t nz = p_start; nz < p_end; nz++) {
                    vec_fmadd_u64(tmp[di], regs[blk->col_idx[nz]], blk->coeffs[nz], B, simd_w);
                }
            }
            for (uint8_t di = 0u; di < ndr; di++) {
                memcpy(regs[blk->dirty_row[di]], tmp[di], (size_t)B * sizeof(uint64_t));
            }
        } else {
            const GnoV63Insn *ins = &blk->barrier;
            uint32_t rd = ins->rd & 15u, rs1 = ins->rs1 & 15u, rs2 = ins->rs2 & 15u;
            uint64_t uimm = (uint64_t)(int64_t)ins->imm;
            switch (ins->op) {
                case GNO63_OP_NOP: break;
                case GNO63_OP_MOVI:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = uimm;
                    break;
                case GNO63_OP_COPY:
                    memcpy(regs[rd], regs[rs1], (size_t)B * sizeof(uint64_t));
                    break;
                case GNO63_OP_ADD64:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] + regs[rs2][b];
                    break;
                case GNO63_OP_SUB64:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] - regs[rs2][b];
                    break;
                case GNO63_OP_ADDI64:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] + uimm;
                    break;
                case GNO63_OP_MULI64:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] * uimm;
                    break;
                case GNO63_OP_MACI64:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rd][b] + regs[rs1][b] * uimm;
                    break;
                case GNO63_OP_ADD32:
                    for (uint32_t b = 0u; b < B; b++)
                        regs[rd][b] = (uint64_t)(uint32_t)((uint32_t)regs[rs1][b] + (uint32_t)regs[rs2][b]);
                    break;
                case GNO63_OP_XOR64:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] ^ regs[rs2][b];
                    break;
                case GNO63_OP_SHR64: {
                    uint32_t sh = (uint32_t)(ins->imm & 63);
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] >> sh;
                    break;
                }
                case GNO63_OP_LD64:
                    for (uint32_t b = 0u; b < B; b++) {
                        uint32_t addr = (uint32_t)((regs[rs1][b] + uimm) & (GNO_V63_MEM_WORDS - 1u));
                        regs[rd][b] = mem[(size_t)b * GNO_V63_MEM_WORDS + addr];
                    }
                    break;
                case GNO63_OP_ST64:
                    for (uint32_t b = 0u; b < B; b++) {
                        uint32_t addr = (uint32_t)((regs[rs1][b] + uimm) & (GNO_V63_MEM_WORDS - 1u));
                        size_t idx = (size_t)b * GNO_V63_MEM_WORDS + addr;
                        if (in_tx[b] && ulen[b] < 32u) {
                            undo[b][ulen[b]].addr = addr;
                            undo[b][ulen[b]].old_val = mem[idx];
                            ulen[b]++;
                        }
                        mem[idx] = regs[rs2][b];
                    }
                    break;
                case GNO63_OP_TX_BEGIN:
                    for (uint32_t b = 0u; b < B; b++) { in_tx[b] = 1u; ulen[b] = 0u; }
                    break;
                case GNO63_OP_TX_COMMIT:
                    for (uint32_t b = 0u; b < B; b++) { in_tx[b] = 0u; ulen[b] = 0u; }
                    break;
                case GNO63_OP_TX_ABORT:
                    for (uint32_t b = 0u; b < B; b++) {
                        while (ulen[b] > 0u) {
                            ulen[b]--;
                            mem[(size_t)b * GNO_V63_MEM_WORDS + undo[b][ulen[b]].addr] = undo[b][ulen[b]].old_val;
                        }
                        in_tx[b] = 0u;
                        aborts++;
                    }
                    break;
                case GNO63_OP_HALT:
                    bi = ctx->num_blocks;
                    break;
                default:
                    break;
            }
        }
    }

    uint64_t rx = 0ULL, mx = 0ULL;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t pid = p0 + b;
        for (uint32_t r = 0u; r < GNO_V63_REGS; r++) {
            rx ^= mix64(((uint64_t)pid << 40) ^ ((uint64_t)r << 32) ^ regs[r][b]);
        }
        for (uint32_t m = 0u; m < GNO_V63_MEM_WORDS; m++) {
            uint64_t v = mem[(size_t)b * GNO_V63_MEM_WORDS + m];
            mx ^= mix64(((uint64_t)pid << 40) ^ ((uint64_t)m << 20) ^ v);
        }
    }
    ctx->worker_reg_xor[wid] ^= rx;
    ctx->worker_mem_xor[wid] ^= mx;
    ctx->worker_tx_aborts[wid] += aborts;
    ctx->worker_insns[wid] += insns;
    free(mem);
}

static void *batch_worker_fn(void *arg) {
    WorkerArg63 *wa = (WorkerArg63 *)arg;
    BatchWorkerCtx *ctx = wa->ctx;
    uint32_t bs = ctx->cfg.batch_size;
    if (bs == 0u) bs = 16u;
    if (bs > 64u) bs = 64u;
    while (1) {
        uint32_t p0 = atomic_fetch_add_explicit(&ctx->next_proc, bs, memory_order_relaxed);
        if (p0 >= ctx->num_procs) break;
        uint32_t rem = ctx->num_procs - p0;
        uint32_t B = (rem < bs) ? rem : bs;
        exec_batch_chunk(ctx, wa->wid, p0, B);
    }
    return NULL;
}

int gno_v63_run_batch(
    const GnoV63Insn *prog,
    uint32_t prog_len,
    uint32_t num_procs,
    uint64_t seed,
    const GnoV63Config *cfg,
    GnoV63BatchResult *out
) {
    if (!prog || !cfg || !out || prog_len == 0u || num_procs == 0u) return -1;
    double t0 = now_us();

    CompiledBlock63 *blocks = (CompiledBlock63 *)calloc(GNO_V63_MAX_BLOCKS, sizeof(CompiledBlock63));
    if (!blocks) return -1;
    uint32_t nd = 0u, ns = 0u, tot_nnz = 0u;
    uint32_t nb = compile_program_v63(prog, prog_len, cfg, blocks, &nd, &ns, &tot_nnz);
    double t_comp = now_us() - t0;

    uint32_t workers = cfg->workers;
    if (workers == 0u) workers = 1u;
    if (workers > 4u) workers = 4u;

    BatchWorkerCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.blocks = blocks;
    ctx.num_blocks = nb;
    ctx.num_procs = num_procs;
    ctx.seed = seed;
    ctx.cfg = *cfg;
    atomic_store(&ctx.next_proc, 0u);

    double te0 = now_us();
    pthread_t th[4];
    WorkerArg63 args[4];
    for (uint32_t w = 0u; w < workers; w++) {
        args[w].ctx = &ctx;
        args[w].wid = w;
    }
    for (uint32_t w = 1u; w < workers; w++) pthread_create(&th[w], NULL, batch_worker_fn, &args[w]);
    batch_worker_fn(&args[0]);
    for (uint32_t w = 1u; w < workers; w++) pthread_join(th[w], NULL);
    double t_exec = now_us() - te0;
    double elapsed = now_us() - t0;

    uint64_t rx = 0ULL, mx = 0ULL;
    uint32_t aborts = 0u, insns = 0u;
    for (uint32_t w = 0u; w < workers; w++) {
        rx ^= ctx.worker_reg_xor[w];
        mx ^= ctx.worker_mem_xor[w];
        aborts += ctx.worker_tx_aborts[w];
        insns += ctx.worker_insns[w];
    }

    uint32_t bs = cfg->batch_size > 64u ? 64u : (cfg->batch_size ? cfg->batch_size : 16u);
    memset(out, 0, sizeof(*out));
    out->elapsed_us = elapsed;
    out->compile_us = t_comp;
    out->exec_us = t_exec;
    out->m_ops_per_sec = (double)insns / (elapsed > 1e-6 ? elapsed : 1e-6);
    out->num_procs = num_procs;
    out->total_insns_executed = insns;
    out->blocks_compiled = nb;
    out->blocks_dense = nd;
    out->blocks_sparse = ns;
    out->total_nnz = tot_nnz;
    out->total_tx_aborts = aborts;
    out->peak_mem_bytes = (uint64_t)nb * sizeof(CompiledBlock63)
                        + (uint64_t)workers * bs * (GNO_V63_MEM_WORDS + 2u * GNO_V63_DIM) * sizeof(uint64_t);
    out->reg_xor_64 = rx;
    out->mem_xor_64 = mx;

    free(blocks);
    return 0;
}
