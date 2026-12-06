/* GPU-Native OS v6.4 Kernel (`GNO-PERSIST-MAT`):
 * Persistent Lock-Free Spin-Barrier Warp Pool (Zero Per-Launch Fork & Zero Hot-Path Malloc) +
 * Hierarchical Exact-Integer Z/2^64Z Matrix & Sparse Delta-CSR ISA + AVX-512DQ 8-Wide Batching.
 */
#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v64.h"

#include <pthread.h>
#include <sched.h>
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

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    sched_yield();
#endif
}

static inline int is_affine_op(uint8_t op) {
    return (op >= GNO64_OP_MOVI && op <= GNO64_OP_MACI64) || (op == GNO64_OP_NOP);
}

typedef struct {
    uint8_t  kind;
    uint8_t  pad[3];
    GnoV64Insn barrier;
    uint32_t insn_count;
    uint32_t nnz;
    uint64_t M[GNO_V64_DIM][GNO_V64_DIM];
    uint8_t  num_dirty_rows;
    uint8_t  dirty_row[GNO_V64_REGS];
    uint16_t row_ptr[GNO_V64_REGS + 1u];
    uint8_t  col_idx[GNO_V64_MAX_NNZ];
    uint64_t coeffs[GNO_V64_MAX_NNZ];
} CompiledBlock64;

static void mat_identity(uint64_t M[GNO_V64_DIM][GNO_V64_DIM]) {
    memset(M, 0, sizeof(uint64_t) * GNO_V64_DIM * GNO_V64_DIM);
    for (uint32_t i = 0u; i < GNO_V64_DIM; i++) M[i][i] = 1ULL;
}

static void compose_affine_op(uint64_t M[GNO_V64_DIM][GNO_V64_DIM], const GnoV64Insn *ins, uint32_t fault) {
    uint32_t rd = ins->rd & 15u;
    uint32_t rs1 = ins->rs1 & 15u;
    uint32_t rs2 = ins->rs2 & 15u;
    uint64_t uimm = (uint64_t)(int64_t)ins->imm;
    uint64_t new_row[GNO_V64_DIM];

    switch (ins->op) {
        case GNO64_OP_NOP: return;
        case GNO64_OP_MOVI:
            memset(new_row, 0, sizeof(new_row));
            new_row[16] = uimm;
            break;
        case GNO64_OP_COPY:
            memcpy(new_row, M[rs1], sizeof(new_row));
            break;
        case GNO64_OP_ADD64:
            for (uint32_t j = 0u; j < GNO_V64_DIM; j++) {
                uint64_t v = M[rs1][j] + M[rs2][j];
                new_row[j] = (fault == GNO_V64_FAULT_TRUNC32) ? (uint64_t)(uint32_t)v : v;
            }
            break;
        case GNO64_OP_SUB64:
            for (uint32_t j = 0u; j < GNO_V64_DIM; j++) new_row[j] = M[rs1][j] - M[rs2][j];
            break;
        case GNO64_OP_ADDI64:
            for (uint32_t j = 0u; j < GNO_V64_DIM; j++) new_row[j] = M[rs1][j];
            new_row[16] += uimm;
            break;
        case GNO64_OP_MULI64:
            for (uint32_t j = 0u; j < GNO_V64_DIM; j++) new_row[j] = M[rs1][j] * uimm;
            break;
        case GNO64_OP_MACI64:
            for (uint32_t j = 0u; j < GNO_V64_DIM; j++) new_row[j] = M[rd][j] + M[rs1][j] * uimm;
            break;
        default: return;
    }
    memcpy(M[rd], new_row, sizeof(new_row));
}

static void build_sparse_delta(CompiledBlock64 *blk) {
    uint8_t dr = 0u;
    uint16_t nnz = 0u;
    blk->row_ptr[0] = 0u;
    for (uint32_t r = 0u; r < GNO_V64_REGS; r++) {
        uint16_t start = nnz;
        for (uint32_t c = 0u; c < GNO_V64_DIM; c++) {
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

static uint32_t compile_program_v64(
    const GnoV64Insn *prog, uint32_t prog_len, const GnoV64Config *cfg,
    CompiledBlock64 *blocks, uint32_t *out_dense, uint32_t *out_sparse, uint32_t *out_nnz
) {
    uint32_t nb = 0u, nd = 0u, ns = 0u, tot_nnz = 0u;
    uint32_t win = cfg->fusion_window ? cfg->fusion_window : 1u;
    uint32_t pc = 0u;

    while (pc < prog_len && nb < GNO_V64_MAX_BLOCKS) {
        if (cfg->exec_mode == GNO_V64_EXEC_SCALAR || !is_affine_op(prog[pc].op)) {
            CompiledBlock64 *b = &blocks[nb++];
            memset(b, 0, sizeof(*b));
            b->kind = 0u;
            b->barrier = prog[pc];
            b->insn_count = 1u;
            pc++;
            continue;
        }
        CompiledBlock64 *b = &blocks[nb++];
        memset(b, 0, sizeof(*b));
        mat_identity(b->M);
        uint32_t fused = 0u;
        while (pc < prog_len && fused < win && is_affine_op(prog[pc].op)) {
            compose_affine_op(b->M, &prog[pc], cfg->fault_inject);
            pc++;
            fused++;
        }
        b->insn_count = fused;
        build_sparse_delta(b);
        tot_nnz += b->nnz;
        if (cfg->exec_mode == GNO_V64_EXEC_DENSE) {
            b->kind = 1u; nd++;
        } else if (cfg->exec_mode == GNO_V64_EXEC_SPARSE) {
            b->kind = 2u; ns++;
        } else {
            if (b->nnz * 100u <= cfg->sparsity_pct * GNO_V64_MAX_NNZ) {
                b->kind = 2u; ns++;
            } else {
                b->kind = 1u; nd++;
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
            _mm512_storeu_si512((void *)&dst[i], _mm512_add_epi64(dv, _mm512_mullo_epi64(sv, cv)));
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
} TxUndo64;

typedef struct {
    const CompiledBlock64 *blocks;
    uint32_t               num_blocks;
    uint32_t               num_procs;
    uint64_t               seed;
    GnoV64Config           cfg;
    uint64_t              *worker_mem[4];
    _Atomic uint32_t       next_proc;
    uint64_t               worker_reg_xor[4];
    uint64_t               worker_mem_xor[4];
    uint32_t               worker_tx_aborts[4];
    uint32_t               worker_insns[4];
} JobCtx64;

static void exec_batch_chunk_v64(JobCtx64 *ctx, uint32_t wid, uint32_t p0, uint32_t B) {
    uint64_t regs[GNO_V64_DIM][64] __attribute__((aligned(64)));
    uint64_t tmp[GNO_V64_REGS][64] __attribute__((aligned(64)));
    uint64_t *mem = ctx->worker_mem[wid];
    int heap_alloc = 0;
    if (!mem) {
        mem = (uint64_t *)malloc((size_t)B * GNO_V64_MEM_WORDS * sizeof(uint64_t));
        if (!mem) return;
        heap_alloc = 1;
    }

    for (uint32_t b = 0u; b < B; b++) {
        uint32_t pid = p0 + b;
        for (uint32_t r = 0u; r < GNO_V64_REGS; r++) {
            regs[r][b] = mix64(ctx->seed ^ ((uint64_t)pid << 32) ^ (uint64_t)r);
        }
        regs[16][b] = 1ULL;
        for (uint32_t m = 0u; m < GNO_V64_MEM_WORDS; m++) {
            mem[(size_t)b * GNO_V64_MEM_WORDS + m] = mix64(ctx->seed ^ ((uint64_t)pid << 40) ^ ((uint64_t)m << 8));
        }
    }

    TxUndo64 undo[64][32];
    uint32_t ulen[64];
    uint8_t  in_tx[64];
    memset(ulen, 0, sizeof(ulen));
    memset(in_tx, 0, sizeof(in_tx));

    uint32_t simd_w = ctx->cfg.simd_width;
    uint32_t fault = ctx->cfg.fault_inject;
    uint32_t aborts = 0u, insns = 0u;

    for (uint32_t bi = 0u; bi < ctx->num_blocks; bi++) {
        const CompiledBlock64 *blk = &ctx->blocks[bi];
        insns += blk->insn_count * B;

        if (blk->kind == 1u) {
            for (uint32_t r = 0u; r < GNO_V64_REGS; r++) {
                memset(tmp[r], 0, (size_t)B * sizeof(uint64_t));
                for (uint32_t c = 0u; c < GNO_V64_DIM; c++) {
                    uint64_t coeff = blk->M[r][c];
                    if (coeff != 0ULL) vec_fmadd_u64(tmp[r], regs[c], coeff, B, simd_w);
                }
            }
            for (uint32_t r = 0u; r < GNO_V64_REGS; r++) memcpy(regs[r], tmp[r], (size_t)B * sizeof(uint64_t));
        } else if (blk->kind == 2u) {
            uint8_t ndr = blk->num_dirty_rows;
            for (uint8_t di = 0u; di < ndr; di++) {
                uint8_t r = blk->dirty_row[di];
                memcpy(tmp[di], regs[r], (size_t)B * sizeof(uint64_t));
                uint16_t p_start = blk->row_ptr[di];
                uint16_t p_end = blk->row_ptr[di + 1u];
                if (fault == GNO_V64_FAULT_SKIP_NNZ && p_end > p_start && di == (uint8_t)(ndr - 1u)) {
                    p_end--;
                }
                for (uint16_t nz = p_start; nz < p_end; nz++) {
                    vec_fmadd_u64(tmp[di], regs[blk->col_idx[nz]], blk->coeffs[nz], B, simd_w);
                }
            }
            for (uint8_t di = 0u; di < ndr; di++) memcpy(regs[blk->dirty_row[di]], tmp[di], (size_t)B * sizeof(uint64_t));
        } else {
            const GnoV64Insn *ins = &blk->barrier;
            uint32_t rd = ins->rd & 15u, rs1 = ins->rs1 & 15u, rs2 = ins->rs2 & 15u;
            uint64_t uimm = (uint64_t)(int64_t)ins->imm;
            switch (ins->op) {
                case GNO64_OP_NOP: break;
                case GNO64_OP_MOVI:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = uimm;
                    break;
                case GNO64_OP_COPY:
                    memcpy(regs[rd], regs[rs1], (size_t)B * sizeof(uint64_t));
                    break;
                case GNO64_OP_ADD64:
                    if (fault == GNO_V64_FAULT_TRUNC32) {
                        for (uint32_t b = 0u; b < B; b++)
                            regs[rd][b] = (uint64_t)(uint32_t)((uint32_t)regs[rs1][b] + (uint32_t)regs[rs2][b]);
                    } else {
                        for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] + regs[rs2][b];
                    }
                    break;
                case GNO64_OP_SUB64:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] - regs[rs2][b];
                    break;
                case GNO64_OP_ADDI64:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] + uimm;
                    break;
                case GNO64_OP_MULI64:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] * uimm;
                    break;
                case GNO64_OP_MACI64:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rd][b] + regs[rs1][b] * uimm;
                    break;
                case GNO64_OP_ADD32:
                    for (uint32_t b = 0u; b < B; b++)
                        regs[rd][b] = (uint64_t)(uint32_t)((uint32_t)regs[rs1][b] + (uint32_t)regs[rs2][b]);
                    break;
                case GNO64_OP_XOR64:
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] ^ regs[rs2][b];
                    break;
                case GNO64_OP_SHR64: {
                    uint32_t sh = (uint32_t)(ins->imm & 63);
                    for (uint32_t b = 0u; b < B; b++) regs[rd][b] = regs[rs1][b] >> sh;
                    break;
                }
                case GNO64_OP_LD64:
                    for (uint32_t b = 0u; b < B; b++) {
                        uint32_t addr = (uint32_t)((regs[rs1][b] + uimm) & (GNO_V64_MEM_WORDS - 1u));
                        regs[rd][b] = mem[(size_t)b * GNO_V64_MEM_WORDS + addr];
                    }
                    break;
                case GNO64_OP_ST64:
                    for (uint32_t b = 0u; b < B; b++) {
                        uint32_t addr = (uint32_t)((regs[rs1][b] + uimm) & (GNO_V64_MEM_WORDS - 1u));
                        size_t idx = (size_t)b * GNO_V64_MEM_WORDS + addr;
                        if (in_tx[b] && ulen[b] < 32u) {
                            undo[b][ulen[b]].addr = addr;
                            undo[b][ulen[b]].old_val = mem[idx];
                            ulen[b]++;
                        }
                        mem[idx] = regs[rs2][b];
                    }
                    break;
                case GNO64_OP_TX_BEGIN:
                    for (uint32_t b = 0u; b < B; b++) { in_tx[b] = 1u; ulen[b] = 0u; }
                    break;
                case GNO64_OP_TX_COMMIT:
                    for (uint32_t b = 0u; b < B; b++) { in_tx[b] = 0u; ulen[b] = 0u; }
                    break;
                case GNO64_OP_TX_ABORT:
                    for (uint32_t b = 0u; b < B; b++) {
                        if (fault != GNO_V64_FAULT_DROP_ABORT) {
                            while (ulen[b] > 0u) {
                                ulen[b]--;
                                mem[(size_t)b * GNO_V64_MEM_WORDS + undo[b][ulen[b]].addr] = undo[b][ulen[b]].old_val;
                            }
                        } else {
                            ulen[b] = 0u;
                        }
                        in_tx[b] = 0u;
                        aborts++;
                    }
                    break;
                case GNO64_OP_HALT:
                    bi = ctx->num_blocks;
                    break;
                default: break;
            }
        }
    }

    uint64_t rx = 0ULL, mx = 0ULL;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t pid = p0 + b;
        for (uint32_t r = 0u; r < GNO_V64_REGS; r++) {
            rx ^= mix64(((uint64_t)pid << 40) ^ ((uint64_t)r << 32) ^ regs[r][b]);
        }
        for (uint32_t m = 0u; m < GNO_V64_MEM_WORDS; m++) {
            mx ^= mix64(((uint64_t)pid << 40) ^ ((uint64_t)m << 20) ^ mem[(size_t)b * GNO_V64_MEM_WORDS + m]);
        }
    }
    ctx->worker_reg_xor[wid] ^= rx;
    ctx->worker_mem_xor[wid] ^= mx;
    ctx->worker_tx_aborts[wid] += aborts;
    ctx->worker_insns[wid] += insns;
    if (heap_alloc) free(mem);
}

static void run_worker_loop_v64(JobCtx64 *ctx, uint32_t wid) {
    uint32_t bs = ctx->cfg.batch_size;
    if (bs == 0u) bs = 16u;
    if (bs > 64u) bs = 64u;
    while (1) {
        uint32_t p0 = atomic_fetch_add_explicit(&ctx->next_proc, bs, memory_order_relaxed);
        if (p0 >= ctx->num_procs) break;
        uint32_t rem = ctx->num_procs - p0;
        exec_batch_chunk_v64(ctx, wid, p0, (rem < bs) ? rem : bs);
    }
}

struct GnoV64PersistPool {
    uint32_t          max_workers;
    pthread_t         threads[4];
    uint64_t         *worker_mem[4];
    CompiledBlock64  *blocks_buf;
    JobCtx64         *active_job;
    uint32_t          active_workers;
    _Atomic uint64_t  epoch;
    _Atomic uint32_t  done_count;
    _Atomic uint32_t  shutdown;
};

typedef struct {
    GnoV64PersistPool *pool;
    uint32_t           wid;
} PersistWorkerArg;

static PersistWorkerArg g_pargs[4];

static void *persist_worker_main(void *arg) {
    PersistWorkerArg *pa = (PersistWorkerArg *)arg;
    GnoV64PersistPool *pool = pa->pool;
    uint32_t wid = pa->wid;
    uint64_t seen_epoch = 0ULL;

    while (1) {
        uint64_t ep = atomic_load_explicit(&pool->epoch, memory_order_acquire);
        if (ep == seen_epoch) {
            if (atomic_load_explicit(&pool->shutdown, memory_order_acquire)) break;
            cpu_relax();
            continue;
        }
        seen_epoch = ep;
        if (atomic_load_explicit(&pool->shutdown, memory_order_acquire)) break;
        if (wid < pool->active_workers && pool->active_job != NULL) {
            run_worker_loop_v64(pool->active_job, wid);
        }
        atomic_fetch_add_explicit(&pool->done_count, 1u, memory_order_release);
    }
    return NULL;
}

GnoV64PersistPool *gno_v64_pool_create(uint32_t max_workers) {
    if (max_workers < 1u) max_workers = 1u;
    if (max_workers > 4u) max_workers = 4u;
    GnoV64PersistPool *pool = (GnoV64PersistPool *)calloc(1, sizeof(GnoV64PersistPool));
    if (!pool) return NULL;
    pool->max_workers = max_workers;
    pool->blocks_buf = (CompiledBlock64 *)calloc(GNO_V64_MAX_BLOCKS, sizeof(CompiledBlock64));
    if (!pool->blocks_buf) { free(pool); return NULL; }
    for (uint32_t w = 0u; w < max_workers; w++) {
        if (posix_memalign((void **)&pool->worker_mem[w], 64, 64u * GNO_V64_MEM_WORDS * sizeof(uint64_t)) != 0) {
            for (uint32_t j = 0u; j < w; j++) free(pool->worker_mem[j]);
            free(pool->blocks_buf);
            free(pool);
            return NULL;
        }
    }
    atomic_store(&pool->epoch, 0ULL);
    atomic_store(&pool->done_count, 0u);
    atomic_store(&pool->shutdown, 0u);
    for (uint32_t w = 1u; w < max_workers; w++) {
        g_pargs[w].pool = pool;
        g_pargs[w].wid = w;
        pthread_create(&pool->threads[w], NULL, persist_worker_main, &g_pargs[w]);
    }
    return pool;
}

void gno_v64_pool_destroy(GnoV64PersistPool *pool) {
    if (!pool) return;
    atomic_store_explicit(&pool->shutdown, 1u, memory_order_release);
    atomic_fetch_add_explicit(&pool->epoch, 1ULL, memory_order_release);
    for (uint32_t w = 1u; w < pool->max_workers; w++) {
        pthread_join(pool->threads[w], NULL);
    }
    for (uint32_t w = 0u; w < pool->max_workers; w++) free(pool->worker_mem[w]);
    free(pool->blocks_buf);
    free(pool);
}

typedef struct { JobCtx64 *ctx; uint32_t wid; } ForkArg64;
static void *fork_worker_fn(void *arg) {
    ForkArg64 *fa = (ForkArg64 *)arg;
    run_worker_loop_v64(fa->ctx, fa->wid);
    return NULL;
}

int gno_v64_run_batch(
    GnoV64PersistPool *pool,
    const GnoV64Insn *prog,
    uint32_t prog_len,
    uint32_t num_procs,
    uint64_t seed,
    const GnoV64Config *cfg,
    GnoV64BatchResult *out
) {
    if (!prog || !cfg || !out || prog_len == 0u || num_procs == 0u) return -1;
    double t0 = now_us();

    int use_pool = (pool != NULL && cfg->use_persist_pool != 0u);
    CompiledBlock64 *blocks = use_pool ? pool->blocks_buf
                                       : (CompiledBlock64 *)calloc(GNO_V64_MAX_BLOCKS, sizeof(CompiledBlock64));
    if (!blocks) return -1;

    uint32_t nd = 0u, ns = 0u, tot_nnz = 0u;
    uint32_t nb = compile_program_v64(prog, prog_len, cfg, blocks, &nd, &ns, &tot_nnz);
    double t_comp = now_us() - t0;

    uint32_t workers = cfg->workers ? cfg->workers : 1u;
    if (workers > 4u) workers = 4u;
    if (use_pool && workers > pool->max_workers) workers = pool->max_workers;

    JobCtx64 ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.blocks = blocks;
    ctx.num_blocks = nb;
    ctx.num_procs = num_procs;
    ctx.seed = seed;
    ctx.cfg = *cfg;
    atomic_store(&ctx.next_proc, 0u);
    if (use_pool) {
        for (uint32_t w = 0u; w < workers; w++) ctx.worker_mem[w] = pool->worker_mem[w];
    }

    double te0 = now_us();
    if (workers == 1u) {
        run_worker_loop_v64(&ctx, 0u);
    } else if (use_pool) {
        pool->active_job = &ctx;
        pool->active_workers = workers;
        atomic_store_explicit(&pool->done_count, 0u, memory_order_relaxed);
        atomic_fetch_add_explicit(&pool->epoch, 1ULL, memory_order_release);
        run_worker_loop_v64(&ctx, 0u);
        uint32_t expect = pool->max_workers - 1u;
        while (atomic_load_explicit(&pool->done_count, memory_order_acquire) < expect) {
            cpu_relax();
        }
        pool->active_job = NULL;
    } else {
        pthread_t th[4];
        ForkArg64 fargs[4];
        for (uint32_t w = 0u; w < workers; w++) { fargs[w].ctx = &ctx; fargs[w].wid = w; }
        for (uint32_t w = 1u; w < workers; w++) pthread_create(&th[w], NULL, fork_worker_fn, &fargs[w]);
        run_worker_loop_v64(&ctx, 0u);
        for (uint32_t w = 1u; w < workers; w++) pthread_join(th[w], NULL);
    }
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
    out->peak_mem_bytes = (uint64_t)nb * sizeof(CompiledBlock64)
                        + (uint64_t)workers * bs * (GNO_V64_MEM_WORDS + 2u * GNO_V64_DIM) * sizeof(uint64_t);
    out->reg_xor_64 = rx;
    out->mem_xor_64 = mx;

    if (!use_pool) free(blocks);
    return 0;
}
