#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v78.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V78_HAS_AVX512DQ 1
#else
#define GNO_V78_HAS_AVX512DQ 0
#endif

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

#if GNO_V78_HAS_AVX512DQ
static inline __m512i mix64_avx512(__m512i z) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xbf58476d1ce4e5b9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94d049bb133111ebULL);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    return _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
}
#endif

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#endif
static void exec_tx_scalar(const uint64_t *pa, const uint64_t *pb, uint64_t *dst, const GnoV78Tx *tx, uint32_t rounds) {
    if (tx->opcode == GNO_V78_OP_AFFINE_ADD) {
        uint64_t a = tx->a, b = tx->b;
        for (uint32_t w = 0; w < GNO_V78_PAGE_WORDS; ++w) {
            uint64_t x = pa[w] ^ pb[w];
            uint64_t xb = pb[w];
            for (uint32_t r = 0; r < rounds; ++r) x = x * a + xb + b;
            dst[w] = x;
        }
    } else {
        uint64_t b = tx->b;
        for (uint32_t w = 0; w < GNO_V78_PAGE_WORDS; ++w) {
            uint64_t x = pa[w] ^ pb[w];
            for (uint32_t r = 0; r < rounds; ++r) x = mix64_scalar(x ^ b);
            dst[w] = x;
        }
    }
}

static inline void exec_tx_simd(
    const uint64_t *pa, const uint64_t *pb, uint64_t *dst,
    const GnoV78Tx *tx, uint32_t rounds, int32_t mutant_id
) {
#if GNO_V78_HAS_AVX512DQ
    if (tx->opcode == GNO_V78_OP_AFFINE_ADD) {
        __m512i va = _mm512_set1_epi64((long long)tx->a);
        __m512i vb = _mm512_set1_epi64((long long)tx->b);
        for (uint32_t w = 0; w < GNO_V78_PAGE_WORDS; w += 8U) {
            __m512i xa = _mm512_loadu_si512((const void *)(pa + w));
            __m512i xb = _mm512_loadu_si512((const void *)(pb + w));
            __m512i x = _mm512_xor_si512(xa, xb);
            for (uint32_t r = 0; r < rounds; ++r) {
                x = _mm512_add_epi64(_mm512_add_epi64(_mm512_mullo_epi64(x, va), xb), vb);
            }
            _mm512_storeu_si512((void *)(dst + w), x);
        }
    } else {
        __m512i vb = _mm512_set1_epi64((long long)tx->b);
        for (uint32_t w = 0; w < GNO_V78_PAGE_WORDS; w += 8U) {
            __m512i xa = _mm512_loadu_si512((const void *)(pa + w));
            __m512i xb = _mm512_loadu_si512((const void *)(pb + w));
            __m512i x = _mm512_xor_si512(xa, xb);
            for (uint32_t r = 0; r < rounds; ++r) {
                x = mix64_avx512(_mm512_xor_si512(x, vb));
            }
            _mm512_storeu_si512((void *)(dst + w), x);
        }
    }
#else
    exec_tx_scalar(pa, pb, dst, tx, rounds);
#endif
    if (mutant_id == GNO_V78_MUTANT_BAD_SIMD_LANE) dst[7] ^= 1ULL;
}

/* Direct-write in-place execution for a TX inside a proven RAW/WAW/WAR-disjoint wavefront */
static inline void exec_tx_direct_inplace(
    uint64_t *mem, const GnoV78Tx *tx, uint32_t rounds, int32_t mutant_id
) {
    uint16_t sa = tx->src_a & 255U;
    uint16_t sb = tx->src_b & 255U;
    uint16_t d  = tx->dst   & 255U;
    const uint64_t *pa = mem + (size_t)sa * GNO_V78_PAGE_WORDS;
    const uint64_t *pb = mem + (size_t)sb * GNO_V78_PAGE_WORDS;
    uint64_t *pd = mem + (size_t)d * GNO_V78_PAGE_WORDS;

    /* Because SIMD processes 8 independent lanes with load->compute->store per 8-word chunk,
     * even self-loops (d == sa || d == sb) are lane-wise safe, EXCEPT mutant_id == UNSAFE_SELFLOOP
     * which simulates a cross-lane clobber bug on self-loop pages. */
    if ((d == sa || d == sb) && mutant_id == GNO_V78_MUTANT_UNSAFE_SELFLOOP) {
        pd[0] ^= 0xDEADULL;
    }
    exec_tx_simd(pa, pb, pd, tx, rounds, mutant_id);
}

static uint64_t hash_mem(const uint64_t *mem) {
    uint64_t h = 0xcbf29ce484222325ULL;
    uint32_t total = GNO_V78_NUM_PAGES * GNO_V78_PAGE_WORDS;
    for (uint32_t i = 0; i < total; ++i) h = fnv1a_step(h, mem[i]);
    return h;
}

/* -------------------------------------------------------------------------
 * Reusable Pre-Allocated Zero-Alloc CSR Wavefront Arena + Hybrid Worker Pool
 * ------------------------------------------------------------------------- */
typedef struct {
    GnoV78Arena *arena;
    uint32_t     tid;
} ArenaWorkerArg;

struct GnoV78Arena {
    uint64_t        *mem;
    uint32_t         tx_wave[GNO_V78_MAX_TX];
    uint32_t         wave_counts[GNO_V78_MAX_TX + 1U];
    uint32_t         wave_offsets[GNO_V78_MAX_TX + 1U];
    uint32_t         wave_cursor[GNO_V78_MAX_TX + 1U];
    uint32_t         csr_tx_ids[GNO_V78_MAX_TX];

    /* Persistent hybrid park/spin pool */
    uint32_t         num_threads;
    uint32_t         spawned;
    pthread_t        threads[8];
    ArenaWorkerArg   args[8];
    pthread_mutex_t  mu;
    pthread_cond_t   cv_wake;
    uint64_t         burst_seq;
    _Atomic uint64_t wave_seq;
    _Atomic uint32_t done_cnt;
    _Atomic int      in_burst;
    _Atomic int      stop;

    /* Active wave slice descriptor */
    const GnoV78Tx  *cur_txs;
    uint32_t         cur_start;
    uint32_t         cur_end;
    uint32_t         cur_rounds;
    int32_t          cur_mutant;
};

static inline void exec_wave_slice(GnoV78Arena *a, uint32_t tid) {
    uint32_t len = a->cur_end - a->cur_start;
    uint32_t nt = a->num_threads;
    uint32_t chunk = (len + nt - 1U) / nt;
    uint32_t s = a->cur_start + tid * chunk;
    uint32_t e = s + chunk;
    if (s >= a->cur_end) return;
    if (e > a->cur_end) e = a->cur_end;
    for (uint32_t k = s; k < e; ++k) {
        uint32_t idx = a->csr_tx_ids[k];
        exec_tx_direct_inplace(a->mem, &a->cur_txs[idx], a->cur_rounds, a->cur_mutant);
    }
}

static void *arena_worker_fn(void *arg) {
    ArenaWorkerArg *wa = (ArenaWorkerArg *)arg;
    GnoV78Arena *a = wa->arena;
    uint64_t my_burst = 0, my_wave = 0;
    for (;;) {
        pthread_mutex_lock(&a->mu);
        while (a->burst_seq == my_burst && !atomic_load_explicit(&a->stop, memory_order_acquire)) {
            pthread_cond_wait(&a->cv_wake, &a->mu);
        }
        if (atomic_load_explicit(&a->stop, memory_order_acquire)) {
            pthread_mutex_unlock(&a->mu);
            return NULL;
        }
        my_burst = a->burst_seq;
        pthread_mutex_unlock(&a->mu);

        uint32_t spins = 0;
        while (atomic_load_explicit(&a->in_burst, memory_order_acquire)) {
            uint64_t cw = atomic_load_explicit(&a->wave_seq, memory_order_acquire);
            if (cw != my_wave) {
                my_wave = cw;
                spins = 0;
                exec_wave_slice(a, wa->tid);
                atomic_fetch_add_explicit(&a->done_cnt, 1U, memory_order_release);
            } else if (++spins < 256U) {
                cpu_relax();
            } else {
                sched_yield();
                spins = 0;
            }
        }
    }
}

GnoV78Arena *gno_v78_arena_create(uint32_t num_threads) {
    GnoV78Arena *a = (GnoV78Arena *)calloc(1, sizeof(GnoV78Arena));
    if (!a) return NULL;
    a->mem = (uint64_t *)malloc((size_t)GNO_V78_NUM_PAGES * GNO_V78_PAGE_WORDS * sizeof(uint64_t));
    if (!a->mem) { free(a); return NULL; }
    if (num_threads < 1U) num_threads = 1U;
    if (num_threads > 8U) num_threads = 8U;
    a->num_threads = num_threads;
    a->spawned = (num_threads > 1U) ? (num_threads - 1U) : 0U;
    pthread_mutex_init(&a->mu, NULL);
    pthread_cond_init(&a->cv_wake, NULL);
    atomic_init(&a->wave_seq, 0ULL);
    atomic_init(&a->done_cnt, 0U);
    atomic_init(&a->in_burst, 0);
    atomic_init(&a->stop, 0);
    for (uint32_t k = 0; k < a->spawned; ++k) {
        a->args[k].arena = a;
        a->args[k].tid = k + 1U;
        pthread_create(&a->threads[k], NULL, arena_worker_fn, &a->args[k]);
    }
    return a;
}

void gno_v78_arena_destroy(GnoV78Arena *arena) {
    if (!arena) return;
    pthread_mutex_lock(&arena->mu);
    atomic_store_explicit(&arena->in_burst, 0, memory_order_release);
    atomic_store_explicit(&arena->stop, 1, memory_order_release);
    pthread_cond_broadcast(&arena->cv_wake);
    pthread_mutex_unlock(&arena->mu);
    for (uint32_t k = 0; k < arena->spawned; ++k) pthread_join(arena->threads[k], NULL);
    pthread_mutex_destroy(&arena->mu);
    pthread_cond_destroy(&arena->cv_wake);
    free(arena->mem);
    free(arena);
}

static uint32_t build_wave_coloring(
    const GnoV78Tx *txs, uint32_t num_tx, uint32_t *tx_wave, int32_t mutant_id
) {
    uint32_t page_ready[GNO_V78_NUM_PAGES];
    uint32_t page_read[GNO_V78_NUM_PAGES];
    memset(page_ready, 0, sizeof(page_ready));
    memset(page_read, 0, sizeof(page_read));

    uint32_t max_w = 0;
    for (uint32_t i = 0; i < num_tx; ++i) {
        uint16_t sa = txs[i].src_a & 255U;
        uint16_t sb = txs[i].src_b & 255U;
        uint16_t d  = txs[i].dst   & 255U;
        uint32_t w = page_ready[sa];
        if (page_ready[sb] > w) w = page_ready[sb];
        if (page_ready[d] > w)  w = page_ready[d];
        if (mutant_id != GNO_V78_MUTANT_SKIP_WAR_CHECK && page_read[d] > w) {
            w = page_read[d];
        }
        tx_wave[i] = w;
        if (w > max_w) max_w = w;
        if (w + 1U > page_read[sa]) page_read[sa] = w + 1U;
        if (w + 1U > page_read[sb]) page_read[sb] = w + 1U;
        page_ready[d] = w + 1U;
    }
    return max_w + 1U;
}

int gno_v78_run_wave_dag(
    GnoV78Arena *arena,
    const uint64_t *init_mem,
    const GnoV78Tx *txs,
    uint32_t num_tx,
    uint32_t rounds,
    int32_t mode,
    uint32_t mt_work_gate,
    int32_t mutant_id,
    GnoV78Stats *out_stats
) {
    if (!arena || !init_mem || !txs || !out_stats || num_tx == 0U || num_tx > GNO_V78_MAX_TX || rounds == 0U) {
        return -1;
    }
    memset(out_stats, 0, sizeof(*out_stats));

    size_t mem_bytes = (size_t)GNO_V78_NUM_PAGES * GNO_V78_PAGE_WORDS * sizeof(uint64_t);
    memcpy(arena->mem, init_mem, mem_bytes);

    uint64_t staging_bytes = 0;
    uint32_t heap_allocs = 0;
    uint32_t num_waves = 1;
    uint32_t parallel_waves = 0;

    double p0 = now_us();
    if (mode >= GNO_V78_MODE_CSR_DIRECT_1T) {
        num_waves = build_wave_coloring(txs, num_tx, arena->tx_wave, mutant_id);
        /* O(N) counting sort into pre-allocated CSR wavefront buckets (0 heap allocs!) */
        memset(arena->wave_counts, 0, (size_t)num_waves * sizeof(uint32_t));
        for (uint32_t i = 0; i < num_tx; ++i) arena->wave_counts[arena->tx_wave[i]]++;
        uint32_t acc = 0;
        for (uint32_t w = 0; w < num_waves; ++w) {
            arena->wave_offsets[w] = acc;
            arena->wave_cursor[w] = acc;
            acc += arena->wave_counts[w];
        }
        arena->wave_offsets[num_waves] = acc;
        for (uint32_t i = 0; i < num_tx; ++i) {
            uint32_t w = arena->tx_wave[i];
            arena->csr_tx_ids[arena->wave_cursor[w]++] = i;
        }
        if (mutant_id == GNO_V78_MUTANT_BAD_CSR_OFFSET && arena->wave_offsets[1] > arena->wave_offsets[0]) {
            arena->wave_offsets[1]--;
        }
    }
    double p1 = now_us();

    double e0 = now_us();
    if (mode == GNO_V78_MODE_SEQ_REF) {
        uint64_t tmp[GNO_V78_PAGE_WORDS];
        for (uint32_t i = 0; i < num_tx; ++i) {
            const uint64_t *pa = arena->mem + (size_t)(txs[i].src_a & 255U) * GNO_V78_PAGE_WORDS;
            const uint64_t *pb = arena->mem + (size_t)(txs[i].src_b & 255U) * GNO_V78_PAGE_WORDS;
            exec_tx_scalar(pa, pb, tmp, &txs[i], rounds);
            memcpy(arena->mem + (size_t)(txs[i].dst & 255U) * GNO_V78_PAGE_WORDS, tmp, sizeof(tmp));
        }
        num_waves = num_tx;
    } else if (mode == GNO_V78_MODE_V77_STAGING_WAVE) {
        /* v7.7 baseline: per-call malloc + 64 KiB staging buffer + O(W*N) scan */
        num_waves = build_wave_coloring(txs, num_tx, arena->tx_wave, mutant_id);
        uint64_t *wave_buf = (uint64_t *)malloc((size_t)num_tx * GNO_V78_PAGE_WORDS * sizeof(uint64_t));
        if (!wave_buf) return -2;
        heap_allocs = 1;
        for (uint32_t w = 0; w < num_waves; ++w) {
            for (uint32_t i = 0; i < num_tx; ++i) {
                if (arena->tx_wave[i] != w) continue;
                const uint64_t *pa = arena->mem + (size_t)(txs[i].src_a & 255U) * GNO_V78_PAGE_WORDS;
                const uint64_t *pb = arena->mem + (size_t)(txs[i].src_b & 255U) * GNO_V78_PAGE_WORDS;
                exec_tx_simd(pa, pb, wave_buf + (size_t)i * GNO_V78_PAGE_WORDS, &txs[i], rounds, mutant_id);
            }
            for (uint32_t i = 0; i < num_tx; ++i) {
                if (arena->tx_wave[i] != w) continue;
                memcpy(arena->mem + (size_t)(txs[i].dst & 255U) * GNO_V78_PAGE_WORDS,
                       wave_buf + (size_t)i * GNO_V78_PAGE_WORDS,
                       GNO_V78_PAGE_WORDS * sizeof(uint64_t));
                staging_bytes += GNO_V78_PAGE_WORDS * sizeof(uint64_t);
            }
        }
        free(wave_buf);
    } else if (mode == GNO_V78_MODE_CSR_DIRECT_1T || arena->spawned == 0U) {
        /* Zero-alloc CSR + Direct-Write In-Place Wavefronts (0 staging memcpy, 0 heap allocs!) */
        for (uint32_t w = 0; w < num_waves; ++w) {
            uint32_t s = arena->wave_offsets[w];
            uint32_t e = arena->wave_offsets[w + 1U];
            /* Legal wavefronts are order-invariant; executing reverse order exposes WAR violations */
            for (uint32_t k = e; k > s; --k) {
                uint32_t idx = arena->csr_tx_ids[k - 1U];
                exec_tx_direct_inplace(arena->mem, &txs[idx], rounds, mutant_id);
            }
        }
    } else {
        /* Mode 3: Gated Persistent-Pool Parallel CSR Direct-Write Wavefronts */
        int woke_pool = 0;
        for (uint32_t w = 0; w < num_waves; ++w) {
            uint32_t s = arena->wave_offsets[w];
            uint32_t e = arena->wave_offsets[w + 1U];
            uint32_t width = e - s;
            if (width >= 2U && width * rounds >= mt_work_gate) {
                if (!woke_pool) {
                    pthread_mutex_lock(&arena->mu);
                    atomic_store_explicit(&arena->in_burst, 1, memory_order_release);
                    arena->burst_seq++;
                    pthread_cond_broadcast(&arena->cv_wake);
                    pthread_mutex_unlock(&arena->mu);
                    woke_pool = 1;
                }
                parallel_waves++;
                arena->cur_txs = txs;
                arena->cur_start = s;
                arena->cur_end = e;
                arena->cur_rounds = rounds;
                arena->cur_mutant = mutant_id;
                atomic_store_explicit(&arena->done_cnt, 0U, memory_order_relaxed);
                atomic_fetch_add_explicit(&arena->wave_seq, 1ULL, memory_order_release);

                exec_wave_slice(arena, 0U);

                uint32_t mspins = 0;
                while (atomic_load_explicit(&arena->done_cnt, memory_order_acquire) < arena->spawned) {
                    if (++mspins < 256U) cpu_relax();
                    else { sched_yield(); mspins = 0; }
                }
            } else {
                for (uint32_t k = s; k < e; ++k) {
                    uint32_t idx = arena->csr_tx_ids[k];
                    exec_tx_direct_inplace(arena->mem, &txs[idx], rounds, mutant_id);
                }
            }
        }
        if (woke_pool) {
            atomic_store_explicit(&arena->in_burst, 0, memory_order_release);
        }
    }
    double e1 = now_us();

    out_stats->plan_us = p1 - p0;
    out_stats->exec_us = e1 - e0;
    out_stats->total_us = out_stats->plan_us + out_stats->exec_us;
    out_stats->staging_memcpy_bytes = staging_bytes;
    out_stats->heap_allocs = heap_allocs;
    out_stats->num_wavefronts = num_waves;
    out_stats->parallel_waves = parallel_waves;
    out_stats->used_avx512 = (mode == GNO_V78_MODE_SEQ_REF) ? 0U : GNO_V78_HAS_AVX512DQ;
    out_stats->state_hash = hash_mem(arena->mem);
    return 0;
}
