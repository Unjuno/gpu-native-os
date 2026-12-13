#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v75.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V75_HAS_AVX512DQ 1
#else
#define GNO_V75_HAS_AVX512DQ 0
#endif

#define UNMAPPED_SLOT 0xFFFFFFFFU

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t fnv1a_step(uint64_t h, uint64_t v) {
    return (h ^ v) * 0x100000001b3ULL;
}

static inline uint64_t mix64_scalar(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#if GNO_V75_HAS_AVX512DQ
static inline __m512i mix64_avx512(__m512i z) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xbf58476d1ce4e5b9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94d049bb133111ebULL);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    return _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
}
#endif

/* Per-ASID Commutative GL_2(Z/2^64Z) Affine Collapse */
static uint32_t compile_per_asid_collapse(
    const GnoV75Inst *prog, uint32_t len, GnoV75Inst *out,
    uint32_t asid_off[GNO_V75_NUM_ASIDS], uint32_t asid_len[GNO_V75_NUM_ASIDS],
    int32_t mutant_id
) {
    /* Bucket collapsed IR per ASID so inner page loop scans ONLY that ASID's instructions */
    GnoV75Inst *tmp = (GnoV75Inst *)malloc((size_t)(len + 8U) * sizeof(GnoV75Inst));
    if (!tmp) return 0;

    int has_p[GNO_V75_NUM_ASIDS] = {0, 0, 0, 0};
    uint64_t pA[GNO_V75_NUM_ASIDS] = {1ULL, 1ULL, 1ULL, 1ULL};
    uint64_t pB[GNO_V75_NUM_ASIDS] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint32_t n = 0;

    for (uint32_t i = 0; i < len; ++i) {
        GnoV75Inst inst = prog[i];
        uint8_t a = inst.asid & 3U;
        if (inst.opcode == GNO_V75_OP_AFFINE) {
            if (!has_p[a]) {
                pA[a] = inst.a; pB[a] = inst.b; has_p[a] = 1;
            } else {
                if (mutant_id == GNO_V75_MUTANT_BAD_AFFINE_COMPOSE) {
                    pB[a] = pA[a] * inst.b + pB[a];
                } else {
                    pB[a] = inst.a * pB[a] + inst.b;
                }
                pA[a] = inst.a * pA[a];
            }
        } else {
            if (has_p[a]) {
                GnoV75Inst f = {GNO_V75_OP_AFFINE, a, 0, 0, pA[a], pB[a]};
                tmp[n++] = f;
                has_p[a] = 0; pA[a] = 1ULL; pB[a] = 0ULL;
            }
            tmp[n++] = inst;
        }
    }
    for (uint8_t a = 0; a < GNO_V75_NUM_ASIDS; ++a) {
        if (has_p[a]) {
            GnoV75Inst f = {GNO_V75_OP_AFFINE, a, 0, 0, pA[a], pB[a]};
            tmp[n++] = f;
        }
    }

    uint32_t pos = 0;
    for (uint8_t a = 0; a < GNO_V75_NUM_ASIDS; ++a) {
        asid_off[a] = pos;
        for (uint32_t i = 0; i < n; ++i) {
            if (tmp[i].asid == a) out[pos++] = tmp[i];
        }
        asid_len[a] = pos - asid_off[a];
    }
    free(tmp);
    return pos;
}

/* Fused Load -> Compute IR -> Store (src == NULL means zero-initialized demand page) */
static inline void apply_page_fused(
    const uint64_t *src, uint64_t *dst,
    const GnoV75Inst *ir, uint32_t ir_len,
    uint32_t use_simd, int32_t mutant_id
) {
    uint32_t i = 0;
#if GNO_V75_HAS_AVX512DQ
    if (use_simd) {
        for (; i + 8U <= GNO_V75_PAGE_WORDS; i += 8U) {
            __m512i x = src ? _mm512_loadu_si512((const void *)(src + i)) : _mm512_setzero_si512();
            for (uint32_t k = 0; k < ir_len; ++k) {
                if (ir[k].opcode == GNO_V75_OP_AFFINE) {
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
        if (mutant_id == GNO_V75_MUTANT_BAD_SIMD_LANE) dst[7] ^= 1ULL;
        return;
    }
#else
    if (use_simd && mutant_id == GNO_V75_MUTANT_BAD_SIMD_LANE) {
        /* Handled after scalar loop below */
    }
#endif
    for (; i < GNO_V75_PAGE_WORDS; ++i) {
        uint64_t x = src ? src[i] : 0ULL;
        for (uint32_t k = 0; k < ir_len; ++k) {
            if (ir[k].opcode == GNO_V75_OP_AFFINE) x = x * ir[k].a + ir[k].b;
            else x = mix64_scalar(x ^ ir[k].b);
        }
        dst[i] = x;
    }
    if (use_simd && mutant_id == GNO_V75_MUTANT_BAD_SIMD_LANE) dst[7] ^= 1ULL;
}

/* -------------------------------------------------------------------------
 * Mode 0: v7.4 Baseline (Sparse CoW + Per-Tick In-Place Slab Compaction, 1T)
 * ------------------------------------------------------------------------- */
static int run_v74_compact_baseline(
    const GnoV75OsDesc *desc, const GnoV75Inst *ir,
    const uint32_t asid_off[GNO_V75_NUM_ASIDS], const uint32_t asid_len[GNO_V75_NUM_ASIDS],
    const uint32_t *active_pages, int32_t mutant_id,
    GnoV75Stats *out_stats
) {
    uint32_t live_dir[GNO_V75_TOTAL_PAGES];
    uint32_t snap_dir[GNO_V75_TOTAL_PAGES];
    uint8_t  cow_flag[GNO_V75_TOTAL_PAGES];
    uint32_t owner[GNO_V75_TOTAL_PAGES * 2U];
    uint64_t tmp_page[GNO_V75_PAGE_WORDS];

    for (uint32_t p = 0; p < GNO_V75_TOTAL_PAGES; ++p) live_dir[p] = UNMAPPED_SLOT;
    uint64_t *slab = (uint64_t *)malloc((size_t)(2U * GNO_V75_TOTAL_PAGES) * GNO_V75_PAGE_WORDS * sizeof(uint64_t));
    if (!slab) return -2;

    uint32_t slab_top = 0, peak_frames = 0, faults = 0;
    uint64_t memcpy_bytes = 0;

    for (uint32_t t = 0; t < desc->num_ticks; ++t) {
        memcpy(snap_dir, live_dir, sizeof(live_dir));
        memcpy_bytes += sizeof(live_dir);
        for (uint32_t p = 0; p < GNO_V75_TOTAL_PAGES; ++p) {
            cow_flag[p] = (live_dir[p] != UNMAPPED_SLOT) ? 1U : 0U;
        }
        for (uint32_t a = 0; a < GNO_V75_NUM_ASIDS; ++a) {
            const uint32_t *ap = active_pages + desc->ap_offsets[a];
            uint32_t cnt = desc->ap_counts[a];
            const GnoV75Inst *air = ir + asid_off[a];
            uint32_t alen = asid_len[a];
            for (uint32_t j = 0; j < cnt; ++j) {
                uint32_t gp = a * GNO_V75_PAGES_PER_ASID + ap[j];
                uint32_t f = live_dir[gp];
                uint64_t *page = NULL;
                if (f == UNMAPPED_SLOT) {
                    f = slab_top++;
                    page = slab + (size_t)f * GNO_V75_PAGE_WORDS;
                    memset(page, 0, GNO_V75_PAGE_WORDS * sizeof(uint64_t));
                    memcpy_bytes += GNO_V75_PAGE_WORDS * sizeof(uint64_t);
                    live_dir[gp] = f;
                    cow_flag[gp] = 0;
                } else if (cow_flag[gp]) {
                    uint32_t nf = slab_top++;
                    page = slab + (size_t)nf * GNO_V75_PAGE_WORDS;
                    memcpy(page, slab + (size_t)f * GNO_V75_PAGE_WORDS, GNO_V75_PAGE_WORDS * sizeof(uint64_t));
                    memcpy_bytes += GNO_V75_PAGE_WORDS * sizeof(uint64_t);
                    live_dir[gp] = nf;
                    cow_flag[gp] = 0;
                } else {
                    page = slab + (size_t)f * GNO_V75_PAGE_WORDS;
                }
                apply_page_fused(page, page, air, alen, desc->use_avx512, mutant_id);
            }
        }
        if (slab_top > peak_frames) peak_frames = slab_top;

        int32_t f_asid = (t == desc->fault_tick_a) ? 1 : ((t == desc->fault_tick_b) ? 3 : -1);
        if (f_asid >= 0) {
            faults++;
            if (mutant_id != GNO_V75_MUTANT_SKIP_FAULT_ROLLBACK) {
                uint32_t p0 = (uint32_t)f_asid * GNO_V75_PAGES_PER_ASID;
                memcpy(live_dir + p0, snap_dir + p0, GNO_V75_PAGES_PER_ASID * sizeof(uint32_t));
                memcpy_bytes += GNO_V75_PAGES_PER_ASID * sizeof(uint32_t);
            }
        }

        /* Permutation-safe in-place slab compaction */
        for (uint32_t i = 0; i < slab_top; ++i) owner[i] = UNMAPPED_SLOT;
        for (uint32_t p = 0; p < GNO_V75_TOTAL_PAGES; ++p) {
            uint32_t f = live_dir[p];
            if (f != UNMAPPED_SLOT) owner[f] = p;
        }
        uint32_t new_top = 0;
        for (uint32_t p = 0; p < GNO_V75_TOTAL_PAGES; ++p) {
            uint32_t f = live_dir[p];
            if (f != UNMAPPED_SLOT) {
                if (f != new_top) {
                    uint32_t occ = owner[new_top];
                    if (occ != UNMAPPED_SLOT) {
                        memcpy(tmp_page, slab + (size_t)new_top * GNO_V75_PAGE_WORDS, GNO_V75_PAGE_WORDS * sizeof(uint64_t));
                        memcpy(slab + (size_t)new_top * GNO_V75_PAGE_WORDS, slab + (size_t)f * GNO_V75_PAGE_WORDS, GNO_V75_PAGE_WORDS * sizeof(uint64_t));
                        memcpy(slab + (size_t)f * GNO_V75_PAGE_WORDS, tmp_page, GNO_V75_PAGE_WORDS * sizeof(uint64_t));
                        memcpy_bytes += 3ULL * GNO_V75_PAGE_WORDS * sizeof(uint64_t);
                        live_dir[occ] = f;
                        owner[f] = occ;
                    } else {
                        memcpy(slab + (size_t)new_top * GNO_V75_PAGE_WORDS, slab + (size_t)f * GNO_V75_PAGE_WORDS, GNO_V75_PAGE_WORDS * sizeof(uint64_t));
                        memcpy_bytes += GNO_V75_PAGE_WORDS * sizeof(uint64_t);
                        owner[f] = UNMAPPED_SLOT;
                    }
                    live_dir[p] = new_top;
                    owner[new_top] = p;
                }
                new_top++;
            }
        }
        slab_top = new_top;
    }

    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t p = 0; p < GNO_V75_TOTAL_PAGES; ++p) {
        uint32_t f = live_dir[p];
        if (f == UNMAPPED_SLOT) {
            for (uint32_t o = 0; o < GNO_V75_PAGE_WORDS; ++o) h = fnv1a_step(h, 0ULL);
        } else {
            const uint64_t *fr = slab + (size_t)f * GNO_V75_PAGE_WORDS;
            for (uint32_t o = 0; o < GNO_V75_PAGE_WORDS; ++o) h = fnv1a_step(h, fr[o]);
        }
    }

    out_stats->phys_bytes_peak = 2ULL * sizeof(live_dir) + (uint64_t)peak_frames * GNO_V75_PAGE_WORDS * sizeof(uint64_t);
    out_stats->memcpy_bytes_total = memcpy_bytes;
    out_stats->atomic_steal_ops = 0;
    out_stats->faults_trapped = faults;
    out_stats->state_hash = h;
    free(slab);
    return 0;
}

/* -------------------------------------------------------------------------
 * Modes 1, 2, 3: Zero-Copy Dual-Generation Slab + Static-ASID / Lock-Free Steal
 * ------------------------------------------------------------------------- */
typedef struct {
    uint16_t gp;
    uint8_t  asid;
    uint8_t  pad;
    uint32_t slot;
} PageWorkTile;

typedef struct {
    const GnoV75OsDesc *desc;
    const GnoV75Inst   *ir;
    uint32_t            asid_off[GNO_V75_NUM_ASIDS];
    uint32_t            asid_len[GNO_V75_NUM_ASIDS];
    uint64_t           *slab; /* 2 frames per allocated slot: frame(slot, gen) = slab + ((slot*2 + gen)*64) */
    uint8_t            *page_gen; /* 0 or 1 committed generation per global page */
    uint8_t            *page_init; /* 1 if committed at least once */
    const PageWorkTile *tiles;
    uint32_t            total_tiles;
    uint32_t            asid_tile_off[GNO_V75_NUM_ASIDS];
    uint32_t            asid_tile_cnt[GNO_V75_NUM_ASIDS];
    int32_t             mode;
    int32_t             mutant_id;
    uint32_t            num_threads;
    uint32_t            steal_batch;

    /* Lock-free atomic spin-epoch barrier (mirrors GPU cooperative grid.sync()) */
    _Atomic uint32_t    epoch_seq;
    _Atomic uint32_t    done_cnt;
    _Atomic int         stop;
    _Atomic uint32_t    next_tile;
    _Atomic uint64_t    steal_ops;
} EpochStealCtx;

typedef struct {
    EpochStealCtx *ctx;
    uint32_t       tid;
} WorkerArg;

static inline void exec_tile(const EpochStealCtx *ctx, uint32_t idx) {
    PageWorkTile tw = ctx->tiles[idx];
    uint8_t g = ctx->page_gen[tw.gp];
    uint8_t dst_g = (ctx->mutant_id == GNO_V75_MUTANT_GEN_CORRUPT) ? g : (uint8_t)(g ^ 1U);
    const uint64_t *src = ctx->page_init[tw.gp]
        ? (ctx->slab + (size_t)(tw.slot * 2U + g) * GNO_V75_PAGE_WORDS)
        : NULL;
    uint64_t *dst = ctx->slab + (size_t)(tw.slot * 2U + dst_g) * GNO_V75_PAGE_WORDS;
    apply_page_fused(src, dst, ctx->ir + ctx->asid_off[tw.asid], ctx->asid_len[tw.asid],
                     ctx->desc->use_avx512, ctx->mutant_id);
}

static void worker_do_tick(EpochStealCtx *ctx, uint32_t tid) {
    if (ctx->mode == GNO_V75_MODE_STATIC_ASID_MT) {
        /* Static ASID partitioning: each thread owns ASIDs where (asid % num_threads == tid) */
        for (uint32_t a = tid; a < GNO_V75_NUM_ASIDS; a += ctx->num_threads) {
            uint32_t start = ctx->asid_tile_off[a];
            uint32_t end = start + ctx->asid_tile_cnt[a];
            for (uint32_t idx = start; idx < end; ++idx) {
                exec_tile(ctx, idx);
            }
        }
    } else {
        /* Lock-free dynamic page-tile work-stealing across ALL ASIDs */
        uint32_t b = ctx->steal_batch ? ctx->steal_batch : 1U;
        uint64_t local_ops = 0;
        for (;;) {
            uint32_t start = atomic_fetch_add_explicit(&ctx->next_tile, b, memory_order_relaxed);
            local_ops++;
            if (start >= ctx->total_tiles) break;
            uint32_t end = start + b;
            if (end > ctx->total_tiles) end = ctx->total_tiles;
            for (uint32_t idx = start; idx < end; ++idx) {
                exec_tile(ctx, idx);
            }
        }
        atomic_fetch_add_explicit(&ctx->steal_ops, local_ops, memory_order_relaxed);
    }
}

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

static void *steal_worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    EpochStealCtx *ctx = wa->ctx;
    uint32_t my_seq = 0;
    for (;;) {
        while (atomic_load_explicit(&ctx->epoch_seq, memory_order_acquire) == my_seq) {
            if (atomic_load_explicit(&ctx->stop, memory_order_acquire)) return NULL;
            cpu_relax();
        }
        my_seq = atomic_load_explicit(&ctx->epoch_seq, memory_order_acquire);
        worker_do_tick(ctx, wa->tid);
        atomic_fetch_add_explicit(&ctx->done_cnt, 1U, memory_order_release);
    }
}

static int run_epoch_steal_modes(
    const GnoV75OsDesc *desc, const GnoV75Inst *ir,
    const uint32_t asid_off[GNO_V75_NUM_ASIDS], const uint32_t asid_len[GNO_V75_NUM_ASIDS],
    const uint32_t *active_pages, int32_t mode, int32_t mutant_id,
    GnoV75Stats *out_stats
) {
    uint32_t slot_dir[GNO_V75_TOTAL_PAGES];
    uint8_t  page_gen[GNO_V75_TOTAL_PAGES];
    uint8_t  page_init[GNO_V75_TOTAL_PAGES];
    for (uint32_t p = 0; p < GNO_V75_TOTAL_PAGES; ++p) {
        slot_dir[p] = UNMAPPED_SLOT;
        page_gen[p] = 0;
        page_init[p] = 0;
    }

    uint32_t total_tiles = 0;
    for (uint32_t a = 0; a < GNO_V75_NUM_ASIDS; ++a) total_tiles += desc->ap_counts[a];
    PageWorkTile *tiles = (PageWorkTile *)malloc((size_t)(total_tiles ? total_tiles : 1U) * sizeof(PageWorkTile));
    if (!tiles) return -2;

    uint32_t slot_top = 0;
    uint32_t tpos = 0;
    uint32_t asid_tile_off[GNO_V75_NUM_ASIDS];
    uint32_t asid_tile_cnt[GNO_V75_NUM_ASIDS];
    for (uint32_t a = 0; a < GNO_V75_NUM_ASIDS; ++a) {
        asid_tile_off[a] = tpos;
        const uint32_t *ap = active_pages + desc->ap_offsets[a];
        uint32_t cnt = desc->ap_counts[a];
        for (uint32_t j = 0; j < cnt; ++j) {
            uint32_t gp = a * GNO_V75_PAGES_PER_ASID + ap[j];
            uint32_t sl = slot_dir[gp];
            if (sl == UNMAPPED_SLOT) {
                sl = slot_top++;
                slot_dir[gp] = sl;
            }
            tiles[tpos].gp = (uint16_t)gp;
            tiles[tpos].asid = (uint8_t)a;
            tiles[tpos].pad = 0;
            tiles[tpos].slot = sl;
            tpos++;
        }
        asid_tile_cnt[a] = tpos - asid_tile_off[a];
    }

    uint64_t *slab = (uint64_t *)malloc((size_t)(slot_top ? slot_top : 1U) * 2U * GNO_V75_PAGE_WORDS * sizeof(uint64_t));
    if (!slab) { free(tiles); return -2; }

    EpochStealCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.desc = desc;
    ctx.ir = ir;
    memcpy(ctx.asid_off, asid_off, sizeof(ctx.asid_off));
    memcpy(ctx.asid_len, asid_len, sizeof(ctx.asid_len));
    ctx.slab = slab;
    ctx.page_gen = page_gen;
    ctx.page_init = page_init;
    ctx.tiles = tiles;
    ctx.total_tiles = total_tiles;
    memcpy(ctx.asid_tile_off, asid_tile_off, sizeof(ctx.asid_tile_off));
    memcpy(ctx.asid_tile_cnt, asid_tile_cnt, sizeof(ctx.asid_tile_cnt));
    ctx.mode = mode;
    ctx.mutant_id = mutant_id;
    ctx.num_threads = (mode == GNO_V75_MODE_EPOCH_ZEROCOPY_1T || desc->num_threads <= 1U) ? 1U : desc->num_threads;
    if (ctx.num_threads > 8U) ctx.num_threads = 8U;
    ctx.steal_batch = desc->steal_batch ? desc->steal_batch : 1U;
    atomic_init(&ctx.epoch_seq, 0U);
    atomic_init(&ctx.done_cnt, 0U);
    atomic_init(&ctx.stop, 0);
    atomic_init(&ctx.next_tile, 0U);
    atomic_init(&ctx.steal_ops, 0ULL);

    pthread_t threads[8];
    WorkerArg wargs[8];
    uint32_t spawned = (ctx.num_threads > 1U) ? (ctx.num_threads - 1U) : 0U;
    if (spawned > 0U) {
        for (uint32_t k = 0; k < spawned; ++k) {
            wargs[k].ctx = &ctx;
            wargs[k].tid = k + 1U;
            pthread_create(&threads[k], NULL, steal_worker_fn, &wargs[k]);
        }
    }

    uint32_t faults = 0;
    for (uint32_t t = 0; t < desc->num_ticks; ++t) {
        if (spawned == 0U) {
            for (uint32_t idx = 0; idx < total_tiles; ++idx) exec_tile(&ctx, idx);
        } else {
            atomic_store_explicit(&ctx.next_tile, 0U, memory_order_relaxed);
            atomic_store_explicit(&ctx.done_cnt, 0U, memory_order_relaxed);
            atomic_fetch_add_explicit(&ctx.epoch_seq, 1U, memory_order_release);

            /* Main thread executes tid=0 concurrently with worker threads */
            worker_do_tick(&ctx, 0U);

            while (atomic_load_explicit(&ctx.done_cnt, memory_order_acquire) < spawned) {
                cpu_relax();
            }
        }

        int32_t f_asid = (t == desc->fault_tick_a) ? 1 : ((t == desc->fault_tick_b) ? 3 : -1);
        if (f_asid >= 0) faults++;

        /* O(1)-data per-ASID generation flip commit / zero-copy fault rollback */
        for (uint32_t a = 0; a < GNO_V75_NUM_ASIDS; ++a) {
            if ((int32_t)a == f_asid && mutant_id != GNO_V75_MUTANT_SKIP_FAULT_ROLLBACK) {
                continue; /* Faulting ASID discards alternate-gen writes in O(1) with 0 memcpy! */
            }
            uint32_t start = asid_tile_off[a];
            uint32_t end = start + asid_tile_cnt[a];
            for (uint32_t idx = start; idx < end; ++idx) {
                uint16_t gp = tiles[idx].gp;
                page_gen[gp] ^= 1U;
                page_init[gp] = 1U;
            }
        }
    }

    if (spawned > 0U) {
        atomic_store_explicit(&ctx.stop, 1, memory_order_release);
        for (uint32_t k = 0; k < spawned; ++k) pthread_join(threads[k], NULL);
    }

    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t p = 0; p < GNO_V75_TOTAL_PAGES; ++p) {
        uint32_t sl = slot_dir[p];
        if (sl == UNMAPPED_SLOT || !page_init[p]) {
            for (uint32_t o = 0; o < GNO_V75_PAGE_WORDS; ++o) h = fnv1a_step(h, 0ULL);
        } else {
            const uint64_t *fr = slab + (size_t)(sl * 2U + page_gen[p]) * GNO_V75_PAGE_WORDS;
            for (uint32_t o = 0; o < GNO_V75_PAGE_WORDS; ++o) h = fnv1a_step(h, fr[o]);
        }
    }

    /* Peak physical bytes: 4 KiB slot_dir + 2 KiB gen/init flags + 2 * slot_top * 512 B dual-gen slab */
    out_stats->phys_bytes_peak = sizeof(slot_dir) + sizeof(page_gen) + sizeof(page_init)
                                 + (uint64_t)slot_top * 2ULL * GNO_V75_PAGE_WORDS * sizeof(uint64_t);
    out_stats->memcpy_bytes_total = 0ULL; /* Zero CoW memcpy & zero compaction memcpy! */
    out_stats->atomic_steal_ops = atomic_load_explicit(&ctx.steal_ops, memory_order_relaxed);
    out_stats->faults_trapped = faults;
    out_stats->state_hash = h;

    free(slab);
    free(tiles);
    return 0;
}

int gno_v75_run_epoch_steal_os(
    const GnoV75OsDesc *desc,
    const GnoV75Inst *tick_prog,
    uint32_t prog_len,
    const uint32_t *active_pages,
    int32_t mode,
    int32_t mutant_id,
    GnoV75Stats *out_stats
) {
    if (!desc || !tick_prog || !active_pages || !out_stats || prog_len == 0) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    GnoV75Inst *ir_buf = (GnoV75Inst *)malloc((size_t)(prog_len + 8U) * sizeof(GnoV75Inst));
    if (!ir_buf) return -2;

    uint32_t asid_off[GNO_V75_NUM_ASIDS];
    uint32_t asid_len[GNO_V75_NUM_ASIDS];
    double c0 = now_us();
    uint32_t ir_len = compile_per_asid_collapse(tick_prog, prog_len, ir_buf, asid_off, asid_len, mutant_id);
    double c1 = now_us();

    double e0 = now_us();
    int rc = 0;
    if (mode == GNO_V75_MODE_V74_COMPACT_1T) {
        rc = run_v74_compact_baseline(desc, ir_buf, asid_off, asid_len, active_pages, mutant_id, out_stats);
    } else {
        rc = run_epoch_steal_modes(desc, ir_buf, asid_off, asid_len, active_pages, mode, mutant_id, out_stats);
    }
    double e1 = now_us();

    out_stats->compile_us = c1 - c0;
    out_stats->exec_us = e1 - e0;
    out_stats->total_us = out_stats->compile_us + out_stats->exec_us;
    out_stats->orig_insts = prog_len;
    out_stats->collapsed_insts = ir_len;
    out_stats->used_avx512 = desc->use_avx512 ? GNO_V75_HAS_AVX512DQ : 0U;

    free(ir_buf);
    return rc;
}
