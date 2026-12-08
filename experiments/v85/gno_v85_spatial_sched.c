/*
 * GPU-Native OS v8.5 (GNO-SPATIAL-PARTITION-SCHED)
 * Persistent Lock-Free 2-Worker Spatial Partitioning & Dynamic Atomic Work-Stealing Wavefront Scheduler
 * (Resolving v7.4's micro-wave 2W negative via exact granularity crossover + skew-resilient work stealing)
 *
 * Compiles with: gcc -O3 -march=native -pthread -shared -fPIC gno_v85_spatial_sched.c -o libgno_v85.so
 *
 * Modes:
 *   0 = single_worker_1w      (Zero sync overhead; optimal for micro-waves < W*)
 *   1 = spatial_2w_static     (Persistent pinned 2W lock-free epoch barrier, static 50/50 split; stalls on skewed waves)
 *   2 = spatial_2w_work_steal (Persistent pinned 2W lock-free atomic chunk claiming; immune to actor-cost skew!)
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_HAS_AVX512DQ 1
#else
#define GNO_HAS_AVX512DQ 0
#endif

typedef struct {
    double elapsed_us;
    uint64_t state_digest;
    uint64_t w0_ops;
    uint64_t w1_ops;
    double load_imbalance; /* max(w0, w1) / avg(w0, w1) in [1.0, 2.0] */
    uint32_t atomic_claims;
} SpatialRunResult;

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline void cpu_relax_wait(uint32_t *spins) {
    if (*spins < 4096U) {
        (*spins)++;
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    } else {
        sched_yield();
    }
}

static void pin_current_thread(int cpu_id) {
#if defined(__linux__)
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu >= 2 && cpu_id >= 0 && cpu_id < ncpu) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu_id, &cs);
        (void)sched_setaffinity(0, sizeof(cs), &cs);
    }
#else
    (void)cpu_id;
#endif
}

/* Exact mod-2^64 variable-depth actor operator on an 8-word (64B) lane.
 * Different actors can have different `steps[actor]` (modeling skewed OS actor workloads!). */
static inline void eval_actor_lane(
    const uint64_t *in_lane,
    uint64_t *out_lane,
    int32_t steps,
    uint64_t a,
    uint64_t b
) {
#if GNO_HAS_AVX512DQ
    __m512i vx = _mm512_loadu_si512((const void *)in_lane);
    __m512i va = _mm512_set1_epi64((long long)a);
    __m512i vb = _mm512_set1_epi64((long long)b);
    for (int32_t s = 0; s < steps; ++s) {
        vx = _mm512_add_epi64(_mm512_mullo_epi64(_mm512_xor_si512(vx, va), va), vb);
    }
    _mm512_storeu_si512((void *)out_lane, vx);
#else
    uint64_t cur[8];
    memcpy(cur, in_lane, 64);
    for (int32_t s = 0; s < steps; ++s) {
        for (int j = 0; j < 8; ++j) {
            cur[j] = ((cur[j] ^ a) * a) + b;
        }
    }
    memcpy(out_lane, cur, 64);
#endif
}

/* Cache-line padded persistent worker context (zero false sharing!) */
typedef struct {
    _Alignas(64) atomic_uint wave_epoch;
    _Alignas(64) atomic_uint worker_done_epoch;
    _Alignas(64) atomic_uint next_chunk;
    _Alignas(64) atomic_int stop_flag;

    /* Shared read-only wave parameters */
    const uint64_t *in_buf;
    uint64_t *out_buf;
    const int32_t *actor_steps;
    int32_t num_actors;
    int32_t chunk_size;
    int32_t mode; /* 1=static, 2=work_steal */
    uint64_t coeff_a;
    uint64_t coeff_b;

    /* Per-worker telemetry (cache-line separated) */
    _Alignas(64) uint64_t w1_ops;
    _Alignas(64) uint32_t w1_claims;
} PersistentPool;

static void *worker_thread_fn(void *arg) {
    PersistentPool *p = (PersistentPool *)arg;
    pin_current_thread(1);
    uint32_t seen_epoch = 0;

    for (;;) {
        uint32_t spins = 0;
        uint32_t cur_epoch;
        while ((cur_epoch = atomic_load_explicit(&p->wave_epoch, memory_order_acquire)) == seen_epoch) {
            if (atomic_load_explicit(&p->stop_flag, memory_order_relaxed)) return NULL;
            cpu_relax_wait(&spins);
        }
        seen_epoch = cur_epoch;
        if (atomic_load_explicit(&p->stop_flag, memory_order_relaxed)) return NULL;

        uint64_t ops = 0;
        uint32_t claims = 0;
        int32_t N = p->num_actors;

        if (p->mode == 1) {
            /* Static 50/50 split: worker 1 takes [N/2, N) */
            int32_t start = N / 2;
            for (int32_t i = start; i < N; ++i) {
                int32_t st = p->actor_steps[i];
                eval_actor_lane(p->in_buf + (size_t)i * 8, p->out_buf + (size_t)i * 8, st, p->coeff_a, p->coeff_b);
                ops += (uint64_t)st * 8ULL;
            }
            claims = 1;
        } else {
            /* Lock-free atomic chunk work-stealing */
            int32_t cs = p->chunk_size;
            for (;;) {
                uint32_t base = atomic_fetch_add_explicit(&p->next_chunk, (uint32_t)cs, memory_order_relaxed);
                if ((int32_t)base >= N) break;
                claims++;
                int32_t end = ((int32_t)base + cs < N) ? ((int32_t)base + cs) : N;
                for (int32_t i = (int32_t)base; i < end; ++i) {
                    int32_t st = p->actor_steps[i];
                    eval_actor_lane(p->in_buf + (size_t)i * 8, p->out_buf + (size_t)i * 8, st, p->coeff_a, p->coeff_b);
                    ops += (uint64_t)st * 8ULL;
                }
            }
        }

        p->w1_ops = ops;
        p->w1_claims = claims;
        atomic_store_explicit(&p->worker_done_epoch, seen_epoch, memory_order_release);
    }
}

static uint64_t compute_digest(const uint64_t *buf, int32_t num_actors) {
    uint64_t h = 0xcbf29ce484222325ULL;
    size_t total = (size_t)num_actors * 8;
    for (size_t i = 0; i < total; ++i) {
        h ^= buf[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

int gno_v85_run_spatial(
    const uint64_t *in_buf,
    const int32_t *actor_steps,
    int32_t num_actors,
    int32_t mode,
    int32_t chunk_size,
    uint64_t coeff_a,
    uint64_t coeff_b,
    int32_t repeats,
    SpatialRunResult *out_res
) {
    if (num_actors <= 0 || repeats <= 0) return -1;
    if (chunk_size <= 0) chunk_size = 16;

    uint64_t *out_buf = (uint64_t *)aligned_alloc(64, (size_t)num_actors * 8 * sizeof(uint64_t));
    if (!out_buf) return -2;

    uint64_t w0_ops = 0, w1_ops = 0;
    uint32_t total_claims = 0;

    if (mode == 0) {
        /* 1W Serial: zero sync overhead */
        double t0 = now_us();
        for (int32_t r = 0; r < repeats; ++r) {
            w0_ops = 0;
            for (int32_t i = 0; i < num_actors; ++i) {
                int32_t st = actor_steps[i];
                eval_actor_lane(in_buf + (size_t)i * 8, out_buf + (size_t)i * 8, st, coeff_a, coeff_b);
                w0_ops += (uint64_t)st * 8ULL;
            }
        }
        double t1 = now_us();
        out_res->elapsed_us = (t1 - t0) / (double)repeats;
        out_res->state_digest = compute_digest(out_buf, num_actors);
        out_res->w0_ops = w0_ops;
        out_res->w1_ops = 0;
        out_res->load_imbalance = 1.0;
        out_res->atomic_claims = 0;
        free(out_buf);
        return 0;
    }

#if defined(__linux__)
    cpu_set_t orig_affinity;
    int have_orig_aff = (sched_getaffinity(0, sizeof(orig_affinity), &orig_affinity) == 0);
#endif
    pin_current_thread(0);

    /* Persistent 2W pool spawned ONCE outside the timed loop */
    PersistentPool *pool = (PersistentPool *)aligned_alloc(64, sizeof(PersistentPool));
    if (!pool) {
#if defined(__linux__)
        if (have_orig_aff) (void)sched_setaffinity(0, sizeof(orig_affinity), &orig_affinity);
#endif
        free(out_buf);
        return -3;
    }
    memset(pool, 0, sizeof(PersistentPool));
    atomic_init(&pool->wave_epoch, 0);
    atomic_init(&pool->worker_done_epoch, 0);
    atomic_init(&pool->next_chunk, 0);
    atomic_init(&pool->stop_flag, 0);
    pool->in_buf = in_buf;
    pool->out_buf = out_buf;
    pool->actor_steps = actor_steps;
    pool->num_actors = num_actors;
    pool->chunk_size = chunk_size;
    pool->mode = mode;
    pool->coeff_a = coeff_a;
    pool->coeff_b = coeff_b;

    pthread_t th;
    if (pthread_create(&th, NULL, worker_thread_fn, pool) != 0) {
        free(pool);
#if defined(__linux__)
        if (have_orig_aff) (void)sched_setaffinity(0, sizeof(orig_affinity), &orig_affinity);
#endif
        free(out_buf);
        return -4;
    }

    /* Warmup 1 wave so worker thread is awake and pinned on CPU 1 */
    atomic_store_explicit(&pool->next_chunk, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->wave_epoch, 1, memory_order_release);
    if (mode == 1) {
        int32_t mid = num_actors / 2;
        for (int32_t i = 0; i < mid; ++i) {
            eval_actor_lane(in_buf + (size_t)i * 8, out_buf + (size_t)i * 8, actor_steps[i], coeff_a, coeff_b);
        }
    } else {
        for (;;) {
            uint32_t base = atomic_fetch_add_explicit(&pool->next_chunk, (uint32_t)chunk_size, memory_order_relaxed);
            if ((int32_t)base >= num_actors) break;
            int32_t end = ((int32_t)base + chunk_size < num_actors) ? ((int32_t)base + chunk_size) : num_actors;
            for (int32_t i = (int32_t)base; i < end; ++i) {
                eval_actor_lane(in_buf + (size_t)i * 8, out_buf + (size_t)i * 8, actor_steps[i], coeff_a, coeff_b);
            }
        }
    }
    {
        uint32_t spins = 0;
        while (atomic_load_explicit(&pool->worker_done_epoch, memory_order_acquire) != 1) {
            cpu_relax_wait(&spins);
        }
    }

    /* Timed loop over repeats */
    double t0 = now_us();
    for (int32_t r = 0; r < repeats; ++r) {
        uint32_t ep = (uint32_t)(r + 2);
        atomic_store_explicit(&pool->next_chunk, 0, memory_order_relaxed);
        atomic_store_explicit(&pool->wave_epoch, ep, memory_order_release);

        w0_ops = 0;
        uint32_t w0_claims = 0;
        if (mode == 1) {
            int32_t mid = num_actors / 2;
            for (int32_t i = 0; i < mid; ++i) {
                int32_t st = actor_steps[i];
                eval_actor_lane(in_buf + (size_t)i * 8, out_buf + (size_t)i * 8, st, coeff_a, coeff_b);
                w0_ops += (uint64_t)st * 8ULL;
            }
            w0_claims = 1;
        } else {
            for (;;) {
                uint32_t base = atomic_fetch_add_explicit(&pool->next_chunk, (uint32_t)chunk_size, memory_order_relaxed);
                if ((int32_t)base >= num_actors) break;
                w0_claims++;
                int32_t end = ((int32_t)base + chunk_size < num_actors) ? ((int32_t)base + chunk_size) : num_actors;
                for (int32_t i = (int32_t)base; i < end; ++i) {
                    int32_t st = actor_steps[i];
                    eval_actor_lane(in_buf + (size_t)i * 8, out_buf + (size_t)i * 8, st, coeff_a, coeff_b);
                    w0_ops += (uint64_t)st * 8ULL;
                }
            }
        }

        uint32_t spins = 0;
        while (atomic_load_explicit(&pool->worker_done_epoch, memory_order_acquire) != ep) {
            cpu_relax_wait(&spins);
        }
        w1_ops = pool->w1_ops;
        total_claims = w0_claims + pool->w1_claims;
    }
    double t1 = now_us();

    atomic_store_explicit(&pool->stop_flag, 1, memory_order_release);
    atomic_fetch_add_explicit(&pool->wave_epoch, 1, memory_order_release);
    pthread_join(th, NULL);

#if defined(__linux__)
    if (have_orig_aff) (void)sched_setaffinity(0, sizeof(orig_affinity), &orig_affinity);
#endif

    double avg_ops = 0.5 * (double)(w0_ops + w1_ops);
    double max_ops = (w0_ops > w1_ops) ? (double)w0_ops : (double)w1_ops;
    double imb = (avg_ops > 0.0) ? (max_ops / avg_ops) : 1.0;

    out_res->elapsed_us = (t1 - t0) / (double)repeats;
    out_res->state_digest = compute_digest(out_buf, num_actors);
    out_res->w0_ops = w0_ops;
    out_res->w1_ops = w1_ops;
    out_res->load_imbalance = imb;
    out_res->atomic_claims = total_claims;

    free(pool);
    free(out_buf);
    return 0;
}
