#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v76.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V76_HAS_AVX512DQ 1
#else
#define GNO_V76_HAS_AVX512DQ 0
#endif

#define UNMAPPED_SLOT 0xFFFFFFFFU

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

static inline uint64_t fnv1a_step(uint64_t h, uint64_t v) {
    return (h ^ v) * 0x100000001b3ULL;
}

static inline uint64_t mix64_scalar(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#if GNO_V76_HAS_AVX512DQ
static inline __m512i mix64_avx512(__m512i z) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xbf58476d1ce4e5b9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94d049bb133111ebULL);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    return _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
}
#endif

static uint32_t compile_per_asid_collapse(
    const GnoV76Inst *prog, uint32_t len, GnoV76Inst *out,
    uint32_t asid_off[GNO_V76_NUM_ASIDS], uint32_t asid_len[GNO_V76_NUM_ASIDS],
    double asid_ir_cost[GNO_V76_NUM_ASIDS], int32_t mutant_id
) {
    GnoV76Inst *tmp = (GnoV76Inst *)malloc((size_t)(len + 8U) * sizeof(GnoV76Inst));
    if (!tmp) return 0;

    int has_p[GNO_V76_NUM_ASIDS] = {0, 0, 0, 0};
    uint64_t pA[GNO_V76_NUM_ASIDS] = {1ULL, 1ULL, 1ULL, 1ULL};
    uint64_t pB[GNO_V76_NUM_ASIDS] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint32_t n = 0;

    for (uint32_t i = 0; i < len; ++i) {
        GnoV76Inst inst = prog[i];
        uint8_t a = inst.asid & 3U;
        if (inst.opcode == GNO_V76_OP_AFFINE) {
            if (!has_p[a]) {
                pA[a] = inst.a; pB[a] = inst.b; has_p[a] = 1;
            } else {
                if (mutant_id == GNO_V76_MUTANT_BAD_AFFINE_COMPOSE) {
                    pB[a] = pA[a] * inst.b + pB[a];
                } else {
                    pB[a] = inst.a * pB[a] + inst.b;
                }
                pA[a] = inst.a * pA[a];
            }
        } else {
            if (has_p[a]) {
                GnoV76Inst f = {GNO_V76_OP_AFFINE, a, 0, 0, pA[a], pB[a]};
                tmp[n++] = f;
                has_p[a] = 0; pA[a] = 1ULL; pB[a] = 0ULL;
            }
            tmp[n++] = inst;
        }
    }
    for (uint8_t a = 0; a < GNO_V76_NUM_ASIDS; ++a) {
        if (has_p[a]) {
            GnoV76Inst f = {GNO_V76_OP_AFFINE, a, 0, 0, pA[a], pB[a]};
            tmp[n++] = f;
        }
    }

    uint32_t pos = 0;
    for (uint8_t a = 0; a < GNO_V76_NUM_ASIDS; ++a) {
        asid_off[a] = pos;
        double cost = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            if (tmp[i].asid == a) {
                out[pos++] = tmp[i];
                cost += (tmp[i].opcode == GNO_V76_OP_AFFINE) ? 1.0 : 12.0;
            }
        }
        asid_len[a] = pos - asid_off[a];
        asid_ir_cost[a] = cost;
    }
    free(tmp);
    return pos;
}

static inline void apply_page_fused(
    const uint64_t *src, uint64_t *dst,
    const GnoV76Inst *ir, uint32_t ir_len,
    uint32_t use_simd, int32_t mutant_id
) {
    uint32_t i = 0;
#if GNO_V76_HAS_AVX512DQ
    if (use_simd) {
        for (; i + 8U <= GNO_V76_PAGE_WORDS; i += 8U) {
            __m512i x = src ? _mm512_loadu_si512((const void *)(src + i)) : _mm512_setzero_si512();
            for (uint32_t k = 0; k < ir_len; ++k) {
                if (ir[k].opcode == GNO_V76_OP_AFFINE) {
                    __m512i va = _mm512_set1_epi64((long long)ir[k].a);
                    __m512i vb = _mm512_set1_epi64((long long)ir[k].b);
                    x = _mm512_add_epi64(_mm512_mullo_epi64(x, va), vb);
                } else {
                    __m512i vb = _mm512_set1_epi64((long long)ir[k].b);
                    x = mix64_avx512(_mm512_xor_si512(x, vb));
                }
            }
            _mm512_storeu_si512((void *)(dst + i), x);
        }
        if (mutant_id == GNO_V76_MUTANT_BAD_SIMD_LANE) dst[7] ^= 1ULL;
        return;
    }
#endif
    for (; i < GNO_V76_PAGE_WORDS; ++i) {
        uint64_t x = src ? src[i] : 0ULL;
        for (uint32_t k = 0; k < ir_len; ++k) {
            if (ir[k].opcode == GNO_V76_OP_AFFINE) x = x * ir[k].a + ir[k].b;
            else x = mix64_scalar(x ^ ir[k].b);
        }
        dst[i] = x;
    }
    if (use_simd && mutant_id == GNO_V76_MUTANT_BAD_SIMD_LANE) dst[7] ^= 1ULL;
}

typedef struct {
    uint16_t gp;
    uint8_t  asid;
    uint8_t  pad;
    uint32_t slot;
} PageTile;

typedef struct {
    const GnoV76Inst *ir;
    uint32_t          asid_off[GNO_V76_NUM_ASIDS];
    uint32_t          asid_len[GNO_V76_NUM_ASIDS];
    uint64_t         *slab;
    uint8_t          *page_gen;
    uint8_t          *page_init;
    const PageTile   *tiles;
    uint32_t          total_tiles;
    uint32_t          asid_tile_off[GNO_V76_NUM_ASIDS];
    uint32_t          asid_tile_cnt[GNO_V76_NUM_ASIDS];
    uint32_t          branch; /* GNO_V76_BRANCH_STATIC or GNO_V76_BRANCH_STEAL */
    uint32_t          batch;
    uint32_t          use_avx512;
    int32_t           mutant_id;
    uint32_t          num_threads;
    _Atomic uint32_t  next_tile;
    _Atomic uint64_t  steal_ops;
} TickJob;

static inline void exec_tile(const TickJob *job, uint32_t idx) {
    PageTile tw = job->tiles[idx];
    uint8_t g = job->page_gen[tw.gp];
    uint8_t dst_g = (job->mutant_id == GNO_V76_MUTANT_GEN_CORRUPT) ? g : (uint8_t)(g ^ 1U);
    const uint64_t *src = job->page_init[tw.gp]
        ? (job->slab + (size_t)(tw.slot * 2U + g) * GNO_V76_PAGE_WORDS)
        : NULL;
    uint64_t *dst = job->slab + (size_t)(tw.slot * 2U + dst_g) * GNO_V76_PAGE_WORDS;
    apply_page_fused(src, dst, job->ir + job->asid_off[tw.asid], job->asid_len[tw.asid],
                     job->use_avx512, job->mutant_id);
}

static void run_worker_tick(TickJob *job, uint32_t tid) {
    if (job->branch == GNO_V76_BRANCH_STATIC) {
        for (uint32_t a = tid; a < GNO_V76_NUM_ASIDS; a += job->num_threads) {
            uint32_t start = job->asid_tile_off[a];
            uint32_t end = start + job->asid_tile_cnt[a];
            for (uint32_t idx = start; idx < end; ++idx) exec_tile(job, idx);
        }
    } else {
        uint32_t b = job->batch ? job->batch : 1U;
        uint64_t ops = 0;
        for (;;) {
            uint32_t start = atomic_fetch_add_explicit(&job->next_tile, b, memory_order_relaxed);
            ops++;
            if (start >= job->total_tiles) break;
            uint32_t end = start + b;
            if (end > job->total_tiles) end = job->total_tiles;
            for (uint32_t idx = start; idx < end; ++idx) exec_tile(job, idx);
        }
        atomic_fetch_add_explicit(&job->steal_ops, ops, memory_order_relaxed);
    }
}

/* -------------------------------------------------------------------------
 * Persistent Worker Pool (Booted Once — Zero Per-Run Thread Spawn Cost)
 * ------------------------------------------------------------------------- */
typedef struct {
    GnoV76Pool *pool;
    uint32_t    tid;
} PoolWorkerArg;

/* Hybrid Park-Between-Bursts + Lock-Free Atomic Spin-Within-Burst Pool */
struct GnoV76Pool {
    uint32_t         num_threads;
    uint32_t         spawned;
    pthread_t        threads[8];
    PoolWorkerArg    args[8];
    pthread_mutex_t  mu;
    pthread_cond_t   cv_wake;
    uint64_t         burst_seq;
    _Atomic uint64_t epoch_seq;
    _Atomic uint32_t done_cnt;
    _Atomic int      in_burst;
    _Atomic int      stop;
    TickJob         *cur_job;
    /* Online contention-aware EWMA telemetry (us per unit work) */
    double           ewma_1t_upw;
    double           ewma_mt_upw;
    uint32_t         cnt_1t;
    uint32_t         cnt_mt;
};

static void *pool_worker_fn(void *arg) {
    PoolWorkerArg *wa = (PoolWorkerArg *)arg;
    GnoV76Pool *p = wa->pool;
    uint64_t my_burst = 0;
    uint64_t my_epoch = 0;
    for (;;) {
        /* Park cleanly with 0% CPU between OS bursts */
        pthread_mutex_lock(&p->mu);
        while (p->burst_seq == my_burst && !atomic_load_explicit(&p->stop, memory_order_acquire)) {
            pthread_cond_wait(&p->cv_wake, &p->mu);
        }
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) {
            pthread_mutex_unlock(&p->mu);
            return NULL;
        }
        my_burst = p->burst_seq;
        pthread_mutex_unlock(&p->mu);

        /* Inside a 16-tick burst: bounded-spin-then-yield prevents CFS preemption stalls */
        uint32_t spins = 0;
        while (atomic_load_explicit(&p->in_burst, memory_order_acquire)) {
            uint64_t cur_ep = atomic_load_explicit(&p->epoch_seq, memory_order_acquire);
            if (cur_ep != my_epoch) {
                my_epoch = cur_ep;
                spins = 0;
                run_worker_tick(p->cur_job, wa->tid);
                atomic_fetch_add_explicit(&p->done_cnt, 1U, memory_order_release);
            } else if (++spins < 256U) {
                cpu_relax();
            } else {
                sched_yield();
                spins = 0;
            }
        }
    }
}

GnoV76Pool *gno_v76_pool_create(uint32_t num_threads) {
    GnoV76Pool *p = (GnoV76Pool *)calloc(1, sizeof(GnoV76Pool));
    if (!p) return NULL;
    if (num_threads < 1U) num_threads = 1U;
    if (num_threads > 8U) num_threads = 8U;
    p->num_threads = num_threads;
    p->spawned = (num_threads > 1U) ? (num_threads - 1U) : 0U;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_wake, NULL);
    p->burst_seq = 0ULL;
    atomic_init(&p->epoch_seq, 0ULL);
    atomic_init(&p->done_cnt, 0U);
    atomic_init(&p->in_burst, 0);
    atomic_init(&p->stop, 0);
    for (uint32_t k = 0; k < p->spawned; ++k) {
        p->args[k].pool = p;
        p->args[k].tid = k + 1U;
        pthread_create(&p->threads[k], NULL, pool_worker_fn, &p->args[k]);
    }
    return p;
}

void gno_v76_pool_destroy(GnoV76Pool *pool) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    atomic_store_explicit(&pool->in_burst, 0, memory_order_release);
    atomic_store_explicit(&pool->stop, 1, memory_order_release);
    pthread_cond_broadcast(&pool->cv_wake);
    pthread_mutex_unlock(&pool->mu);
    for (uint32_t k = 0; k < pool->spawned; ++k) {
        pthread_join(pool->threads[k], NULL);
    }
    pthread_mutex_destroy(&pool->mu);
    pthread_cond_destroy(&pool->cv_wake);
    free(pool);
}

int gno_v76_run(
    GnoV76Pool *pool,
    const GnoV76OsDesc *desc,
    const GnoV76Inst *tick_prog,
    uint32_t prog_len,
    const uint32_t *active_pages,
    int32_t mode,
    int32_t mutant_id,
    GnoV76Stats *out_stats
) {
    if (!desc || !tick_prog || !active_pages || !out_stats || prog_len == 0) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    GnoV76Inst *ir_buf = (GnoV76Inst *)malloc((size_t)(prog_len + 8U) * sizeof(GnoV76Inst));
    if (!ir_buf) return -2;

    uint32_t asid_off[GNO_V76_NUM_ASIDS];
    uint32_t asid_len[GNO_V76_NUM_ASIDS];
    double asid_ir_cost[GNO_V76_NUM_ASIDS];

    double c0 = now_us();
    uint32_t ir_len = compile_per_asid_collapse(tick_prog, prog_len, ir_buf, asid_off, asid_len, asid_ir_cost, mutant_id);

    /* O(1) Autonomous Telemetry: total work volume W and ASID imbalance ratio S */
    double total_w = 0.0, max_w = 0.0;
    uint32_t total_tiles = 0;
    for (uint32_t a = 0; a < GNO_V76_NUM_ASIDS; ++a) {
        double wa = (double)desc->ap_counts[a] * asid_ir_cost[a];
        total_w += wa;
        if (wa > max_w) max_w = wa;
        total_tiles += desc->ap_counts[a];
    }
    double mean_w = (total_w > 0.0) ? (total_w / (double)GNO_V76_NUM_ASIDS) : 1.0;
    double skew_ratio = max_w / mean_w;

    uint32_t nt = (pool && pool->num_threads > 1U) ? pool->num_threads : 1U;
    uint32_t branch = GNO_V76_BRANCH_1T;
    uint32_t batch = desc->steal_batch ? desc->steal_batch : 16U;

    if (mode == GNO_V76_MODE_ZEROCOPY_1T) {
        branch = GNO_V76_BRANCH_1T;
    } else if (mode == GNO_V76_MODE_PERSIST_STATIC_MT) {
        branch = (nt > 1U) ? GNO_V76_BRANCH_STATIC : GNO_V76_BRANCH_1T;
    } else if (mode == GNO_V76_MODE_PERSIST_STEAL_MT || mode == GNO_V76_MODE_EPHEMERAL_STEAL) {
        branch = (nt > 1U) ? GNO_V76_BRANCH_STEAL : GNO_V76_BRANCH_1T;
    } else {
        /* Autonomous Telemetry Gate (W, S) + Online Contention Shedding (mode 5) */
        if (nt <= 1U || total_w < desc->gate_work_thresh) {
            branch = GNO_V76_BRANCH_1T;
        } else if (mode == GNO_V76_MODE_ONLINE_ADAPT_GATE && pool &&
                   pool->cnt_1t > 0U && pool->cnt_mt > 0U &&
                   pool->ewma_mt_upw >= pool->ewma_1t_upw * 0.98) {
            /* Contended host detected online: shed MT parallelism back to 1T */
            branch = GNO_V76_BRANCH_1T_SHED;
        } else if (mode == GNO_V76_MODE_ONLINE_ADAPT_GATE && pool && pool->cnt_1t == 0U) {
            /* First heavy calibration sample measures 1T baseline */
            branch = GNO_V76_BRANCH_1T_SHED;
        } else if (skew_ratio < desc->gate_skew_thresh) {
            branch = GNO_V76_BRANCH_STATIC;
        } else {
            branch = GNO_V76_BRANCH_STEAL;
            if (desc->steal_batch == 0U) {
                uint32_t ab = total_tiles / (4U * nt);
                if (ab < 4U) ab = 4U;
                if (ab > 32U) ab = 32U;
                batch = ab;
            }
        }
    }
    double c1 = now_us();

    uint32_t slot_dir[GNO_V76_TOTAL_PAGES];
    uint8_t  page_gen[GNO_V76_TOTAL_PAGES];
    uint8_t  page_init[GNO_V76_TOTAL_PAGES];
    for (uint32_t p = 0; p < GNO_V76_TOTAL_PAGES; ++p) {
        slot_dir[p] = UNMAPPED_SLOT;
        page_gen[p] = 0;
        page_init[p] = 0;
    }

    PageTile *tiles = (PageTile *)malloc((size_t)(total_tiles ? total_tiles : 1U) * sizeof(PageTile));
    if (!tiles) { free(ir_buf); return -2; }

    uint32_t slot_top = 0, tpos = 0;
    uint32_t asid_tile_off[GNO_V76_NUM_ASIDS];
    uint32_t asid_tile_cnt[GNO_V76_NUM_ASIDS];
    for (uint32_t a = 0; a < GNO_V76_NUM_ASIDS; ++a) {
        asid_tile_off[a] = tpos;
        const uint32_t *ap = active_pages + desc->ap_offsets[a];
        uint32_t cnt = desc->ap_counts[a];
        for (uint32_t j = 0; j < cnt; ++j) {
            uint32_t gp = a * GNO_V76_PAGES_PER_ASID + ap[j];
            uint32_t sl = slot_dir[gp];
            if (sl == UNMAPPED_SLOT) { sl = slot_top++; slot_dir[gp] = sl; }
            tiles[tpos].gp = (uint16_t)gp;
            tiles[tpos].asid = (uint8_t)a;
            tiles[tpos].pad = 0;
            tiles[tpos].slot = sl;
            tpos++;
        }
        asid_tile_cnt[a] = tpos - asid_tile_off[a];
    }

    uint64_t *slab = (uint64_t *)malloc((size_t)(slot_top ? slot_top : 1U) * 2U * GNO_V76_PAGE_WORDS * sizeof(uint64_t));
    if (!slab) { free(tiles); free(ir_buf); return -2; }

    TickJob job;
    memset(&job, 0, sizeof(job));
    job.ir = ir_buf;
    memcpy(job.asid_off, asid_off, sizeof(job.asid_off));
    memcpy(job.asid_len, asid_len, sizeof(job.asid_len));
    job.slab = slab;
    job.page_gen = page_gen;
    job.page_init = page_init;
    job.tiles = tiles;
    job.total_tiles = total_tiles;
    memcpy(job.asid_tile_off, asid_tile_off, sizeof(job.asid_tile_off));
    memcpy(job.asid_tile_cnt, asid_tile_cnt, sizeof(job.asid_tile_cnt));
    job.branch = branch;
    job.batch = batch;
    job.use_avx512 = desc->use_avx512;
    job.mutant_id = mutant_id;
    job.num_threads = nt;
    atomic_init(&job.next_tile, 0U);
    atomic_init(&job.steal_ops, 0ULL);

    double e0 = now_us();

    GnoV76Pool *ephemeral = NULL;
    GnoV76Pool *active_pool = pool;
    if (mode == GNO_V76_MODE_EPHEMERAL_STEAL && branch != GNO_V76_BRANCH_1T && branch != GNO_V76_BRANCH_1T_SHED) {
        ephemeral = gno_v76_pool_create(nt);
        active_pool = ephemeral;
    }

    int use_mt = (branch != GNO_V76_BRANCH_1T && branch != GNO_V76_BRANCH_1T_SHED && active_pool && active_pool->spawned > 0U);
    if (use_mt) {
        pthread_mutex_lock(&active_pool->mu);
        atomic_store_explicit(&active_pool->in_burst, 1, memory_order_release);
        active_pool->burst_seq++;
        pthread_cond_broadcast(&active_pool->cv_wake);
        pthread_mutex_unlock(&active_pool->mu);
    }

    uint32_t faults = 0;
    for (uint32_t t = 0; t < desc->num_ticks; ++t) {
        if (!use_mt) {
            for (uint32_t idx = 0; idx < total_tiles; ++idx) exec_tile(&job, idx);
        } else {
            atomic_store_explicit(&job.next_tile, 0U, memory_order_relaxed);
            active_pool->cur_job = &job;
            atomic_store_explicit(&active_pool->done_cnt, 0U, memory_order_relaxed);
            atomic_fetch_add_explicit(&active_pool->epoch_seq, 1ULL, memory_order_release);

            run_worker_tick(&job, 0U);

            uint32_t mspins = 0;
            while (atomic_load_explicit(&active_pool->done_cnt, memory_order_acquire) < active_pool->spawned) {
                if (++mspins < 256U) cpu_relax();
                else { sched_yield(); mspins = 0; }
            }
        }

        int32_t f_asid = (t == desc->fault_tick_a) ? 1 : ((t == desc->fault_tick_b) ? 3 : -1);
        if (f_asid >= 0) faults++;
        for (uint32_t a = 0; a < GNO_V76_NUM_ASIDS; ++a) {
            if ((int32_t)a == f_asid && mutant_id != GNO_V76_MUTANT_SKIP_FAULT_ROLLBACK) continue;
            uint32_t start = asid_tile_off[a];
            uint32_t end = start + asid_tile_cnt[a];
            for (uint32_t idx = start; idx < end; ++idx) {
                uint16_t gp = tiles[idx].gp;
                page_gen[gp] ^= 1U;
                page_init[gp] = 1U;
            }
        }
    }

    if (use_mt) {
        atomic_store_explicit(&active_pool->in_burst, 0, memory_order_release);
    }
    if (ephemeral) gno_v76_pool_destroy(ephemeral);

    double e1 = now_us();

    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t p = 0; p < GNO_V76_TOTAL_PAGES; ++p) {
        uint32_t sl = slot_dir[p];
        if (sl == UNMAPPED_SLOT || !page_init[p]) {
            for (uint32_t o = 0; o < GNO_V76_PAGE_WORDS; ++o) h = fnv1a_step(h, 0ULL);
        } else {
            const uint64_t *fr = slab + (size_t)(sl * 2U + page_gen[p]) * GNO_V76_PAGE_WORDS;
            for (uint32_t o = 0; o < GNO_V76_PAGE_WORDS; ++o) h = fnv1a_step(h, fr[o]);
        }
    }

    out_stats->compile_us = c1 - c0;
    out_stats->exec_us = e1 - e0;
    out_stats->total_us = out_stats->compile_us + out_stats->exec_us;

    /* Update online contention-aware EWMA telemetry on heavy workloads */
    if (mode == GNO_V76_MODE_ONLINE_ADAPT_GATE && pool && total_w >= desc->gate_work_thresh) {
        double upw = out_stats->exec_us / total_w;
        if (!use_mt) {
            pool->ewma_1t_upw = (pool->cnt_1t == 0U) ? upw : (0.7 * pool->ewma_1t_upw + 0.3 * upw);
            pool->cnt_1t++;
        } else {
            pool->ewma_mt_upw = (pool->cnt_mt == 0U) ? upw : (0.7 * pool->ewma_mt_upw + 0.3 * upw);
            pool->cnt_mt++;
        }
    }
    out_stats->work_volume = total_w;
    out_stats->skew_ratio = skew_ratio;
    out_stats->phys_bytes_peak = sizeof(slot_dir) + sizeof(page_gen) + sizeof(page_init)
                                 + (uint64_t)slot_top * 2ULL * GNO_V76_PAGE_WORDS * sizeof(uint64_t);
    out_stats->atomic_steal_ops = atomic_load_explicit(&job.steal_ops, memory_order_relaxed);
    out_stats->selected_branch = branch;
    out_stats->selected_batch = (branch == GNO_V76_BRANCH_STEAL) ? batch : 0U;
    out_stats->faults_trapped = faults;
    out_stats->collapsed_insts = ir_len;
    out_stats->used_avx512 = desc->use_avx512 ? GNO_V76_HAS_AVX512DQ : 0U;
    out_stats->state_hash = h;

    free(slab);
    free(tiles);
    free(ir_buf);
    return 0;
}
