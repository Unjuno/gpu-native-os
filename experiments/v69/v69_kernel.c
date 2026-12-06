/* GPU-Native OS v6.9 Native C11/AVX-512DQ Adaptive SIMT-Wavefront OCC Kernel
 * (`GNO-ADAPT-WAVE`)
 *
 * Key upgrades over v6.8:
 *   1. SoA (Structure-of-Arrays) TX layout (`src[]`, `dst[]`, `tx_seed[]`, `delta[]`)
 *      enabling contiguous 64B-aligned AVX-512DQ 8-wide `splitmix64_avx512` speculative
 *      Phase-1 compute with zero gather/scatter overhead!
 *   2. Compute-cost-aware adaptive 1W/2W dispatcher (`GNO_V69_MODE_ADAPT_WAVE`):
 *      dispatches `1W` for lightweight TXs (avoiding cross-core L2 transfer + barrier)
 *      and `2W` above the calibrated `n_tx * work_iters >= work_threshold` crossover.
 *   3. Preserves 0 mutexes, 0 aborts, 64-bit sum conservation, and 100% bit-exact
 *      serializability against the sequential Python oracle.
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v69.h"

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline __m512i splitmix64_avx512(__m512i x) {
    const __m512i c0 = _mm512_set1_epi64((long long)0x9E3779B97F4A7C15ULL);
    const __m512i c1 = _mm512_set1_epi64((long long)0xBF58476D1CE4E5B9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94D049BB133111EBULL);
    x = _mm512_add_epi64(x, c0);
    x = _mm512_mullo_epi64(_mm512_xor_si512(x, _mm512_srli_epi64(x, 30)), c1);
    x = _mm512_mullo_epi64(_mm512_xor_si512(x, _mm512_srli_epi64(x, 27)), c2);
    return _mm512_xor_si512(x, _mm512_srli_epi64(x, 31));
}
#endif

static inline uint64_t compute_tx_delta_scalar69(uint64_t tx_seed, uint32_t work_iters) {
    uint64_t h = tx_seed;
    for (uint32_t i = 0u; i < work_iters; i++) {
        h = splitmix64(h ^ (uint64_t)i);
    }
    return (h & 0x3FFULL) + 1ULL;
}

/* SoA TX Batch for zero-gather AVX-512DQ 8-wide SIMT speculative compute */
typedef struct {
    uint32_t *src;
    uint32_t *dst;
    uint64_t *tx_seed;
    uint64_t *delta;
    uint32_t  n_tx;
} TxSoa69;

static int alloc_tx_soa69(TxSoa69 *b, uint32_t n_tx) {
    memset(b, 0, sizeof(*b));
    b->n_tx = n_tx;
    size_t n_pad = ((size_t)n_tx + 7u) & ~(size_t)7u;
    if (posix_memalign((void **)&b->src, 64, n_pad * sizeof(uint32_t)) != 0) return -1;
    if (posix_memalign((void **)&b->dst, 64, n_pad * sizeof(uint32_t)) != 0) return -1;
    if (posix_memalign((void **)&b->tx_seed, 64, n_pad * sizeof(uint64_t)) != 0) return -1;
    if (posix_memalign((void **)&b->delta, 64, n_pad * sizeof(uint64_t)) != 0) return -1;
    return 0;
}

static void free_tx_soa69(TxSoa69 *b) {
    free(b->src);
    free(b->dst);
    free(b->tx_seed);
    free(b->delta);
}

static void generate_tx_soa69(TxSoa69 *b, uint32_t workload, uint32_t n_tx, uint32_t seed) {
    uint64_t rng = splitmix64(((uint64_t)seed << 32) ^ (uint64_t)workload ^ 0x8C8C8C8CULL);
    for (uint32_t i = 0u; i < n_tx; i++) {
        rng = splitmix64(rng + (uint64_t)i);
        uint32_t pct = (uint32_t)(rng % 100ULL);
        uint32_t src = 0u, dst = 0u;
        uint64_t r2 = splitmix64(rng ^ 0x12345678ULL);
        if (workload == GNO_V69_WL_UNIFORM_LOW) {
            src = (uint32_t)(rng & (GNO_V69_NUM_KEYS - 1u));
            dst = (uint32_t)(r2 & (GNO_V69_NUM_KEYS - 1u));
        } else if (workload == GNO_V69_WL_ZIPF_MED) {
            if (pct < 80u) {
                src = (uint32_t)(rng & 63u);
                dst = (uint32_t)(r2 & 63u);
            } else {
                src = (uint32_t)(rng & (GNO_V69_NUM_KEYS - 1u));
                dst = (uint32_t)(r2 & (GNO_V69_NUM_KEYS - 1u));
            }
        } else {
            if (pct < 90u) {
                src = (uint32_t)(rng & 7u);
                dst = (uint32_t)(r2 & 7u);
            } else {
                src = (uint32_t)(rng & (GNO_V69_NUM_KEYS - 1u));
                dst = (uint32_t)(r2 & (GNO_V69_NUM_KEYS - 1u));
            }
        }
        if (dst == src) dst = (src + 1u) & (GNO_V69_NUM_KEYS - 1u);
        b->src[i] = src;
        b->dst[i] = dst;
        b->tx_seed[i] = splitmix64(rng ^ ((uint64_t)src << 16) ^ (uint64_t)dst);
        b->delta[i] = 0ULL;
    }
}

typedef struct {
    _Alignas(64) uint64_t bal;
    pthread_mutex_t mu;
} Account69;

static Account69 *g_accts69 = NULL;
static int g_accts69_init = 0;

static int ensure_accts69(void) {
    if (!g_accts69) {
        void *p = NULL;
        if (posix_memalign(&p, 64, sizeof(Account69) * GNO_V69_NUM_KEYS) != 0 || !p) return -1;
        g_accts69 = (Account69 *)p;
    }
    if (!g_accts69_init) {
        for (uint32_t i = 0u; i < GNO_V69_NUM_KEYS; i++) pthread_mutex_init(&g_accts69[i].mu, NULL);
        g_accts69_init = 1;
    }
    for (uint32_t i = 0u; i < GNO_V69_NUM_KEYS; i++) g_accts69[i].bal = GNO_V69_INIT_BAL;
    return 0;
}

/* Persistent 1-Helper Worker Pool */
typedef void (*HelperFn69)(void *arg);

typedef struct {
    pthread_t tid;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint64_t gen_req;
    uint64_t gen_done;
    int stop;
    HelperFn69 fn;
    void *arg;
} Helper69;

static Helper69 g_helper69;
static int g_helper69_init = 0;

static void *helper_main69(void *arg) {
    Helper69 *hw = (Helper69 *)arg;
    pthread_mutex_lock(&hw->mu);
    while (!hw->stop) {
        while (!hw->stop && hw->gen_done == hw->gen_req) pthread_cond_wait(&hw->cv, &hw->mu);
        if (hw->stop) break;
        HelperFn69 fn = hw->fn;
        void *farg = hw->arg;
        pthread_mutex_unlock(&hw->mu);
        if (fn) fn(farg);
        pthread_mutex_lock(&hw->mu);
        hw->gen_done = hw->gen_req;
        pthread_cond_signal(&hw->cv);
    }
    pthread_mutex_unlock(&hw->mu);
    return NULL;
}

static void ensure_helper69(void) {
    if (g_helper69_init) return;
    memset(&g_helper69, 0, sizeof(g_helper69));
    pthread_mutex_init(&g_helper69.mu, NULL);
    pthread_cond_init(&g_helper69.cv, NULL);
    pthread_create(&g_helper69.tid, NULL, helper_main69, &g_helper69);
    g_helper69_init = 1;
}

static void run_with_helper69(HelperFn69 fn, void *arg0, void *arg1) {
    ensure_helper69();
    pthread_mutex_lock(&g_helper69.mu);
    g_helper69.fn = fn;
    g_helper69.arg = arg1;
    g_helper69.gen_req++;
    pthread_cond_signal(&g_helper69.cv);
    pthread_mutex_unlock(&g_helper69.mu);

    fn(arg0);

    pthread_mutex_lock(&g_helper69.mu);
    while (g_helper69.gen_done != g_helper69.gen_req) pthread_cond_wait(&g_helper69.cv, &g_helper69.mu);
    pthread_mutex_unlock(&g_helper69.mu);
}

void gno_v69_pool_shutdown(void) {
    if (!g_helper69_init) return;
    pthread_mutex_lock(&g_helper69.mu);
    g_helper69.stop = 1;
    pthread_cond_signal(&g_helper69.cv);
    pthread_mutex_unlock(&g_helper69.mu);
    pthread_join(g_helper69.tid, NULL);
    pthread_mutex_destroy(&g_helper69.mu);
    pthread_cond_destroy(&g_helper69.cv);
    g_helper69_init = 0;
}

/* Mode 0: 2-Worker Pessimistic 2PL */
typedef struct {
    const TxSoa69 *b;
    uint32_t start, end, work_iters;
    uint64_t comm, rej, macq;
} Arg2pl69;

static void fn_2pl69(void *arg) {
    Arg2pl69 *wa = (Arg2pl69 *)arg;
    uint64_t comm = 0ULL, rej = 0ULL, macq = 0ULL;
    for (uint32_t i = wa->start; i < wa->end; i++) {
        uint32_t s = wa->b->src[i], d = wa->b->dst[i];
        uint32_t lo = (s < d) ? s : d, hi = (s < d) ? d : s;
        pthread_mutex_lock(&g_accts69[lo].mu);
        pthread_mutex_lock(&g_accts69[hi].mu);
        macq += 2ULL;
        uint64_t delta = compute_tx_delta_scalar69(wa->b->tx_seed[i], wa->work_iters);
        if (g_accts69[s].bal >= delta) {
            g_accts69[s].bal -= delta;
            g_accts69[d].bal += delta;
            comm++;
        } else {
            rej++;
        }
        pthread_mutex_unlock(&g_accts69[hi].mu);
        pthread_mutex_unlock(&g_accts69[lo].mu);
    }
    wa->comm = comm; wa->rej = rej; wa->macq = macq;
}

/* Phase 1 Speculative Compute (Scalar or AVX-512DQ 8-Wide SIMT) */
typedef struct {
    const uint64_t *tx_seed;
    uint64_t *delta;
    uint32_t start, end, work_iters;
    int use_simd;
} SpecArg69;

static void fn_spec69(void *arg) {
    SpecArg69 *sa = (SpecArg69 *)arg;
    uint32_t i = sa->start;
    uint32_t end = sa->end;
    uint32_t iters = sa->work_iters;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (sa->use_simd) {
        const __m512i vmask = _mm512_set1_epi64(0x3FFLL);
        const __m512i vone = _mm512_set1_epi64(1LL);
        for (; i + 8u <= end; i += 8u) {
            __m512i vh = _mm512_loadu_si512((const void *)&sa->tx_seed[i]);
            for (uint32_t w = 0u; w < iters; w++) {
                vh = splitmix64_avx512(_mm512_xor_si512(vh, _mm512_set1_epi64((long long)w)));
            }
            __m512i vd = _mm512_add_epi64(_mm512_and_si512(vh, vmask), vone);
            _mm512_storeu_si512((void *)&sa->delta[i], vd);
        }
    }
#endif
    for (; i < end; i++) {
        sa->delta[i] = compute_tx_delta_scalar69(sa->tx_seed[i], iters);
    }
}

int gno_v69_run_bench(
    uint32_t mode, uint32_t workload, uint32_t n_tx, uint32_t seed,
    const GnoV69Config *cfg_in, GnoV69BenchResult *out
) {
    if (!out || ensure_accts69() != 0) return -1;
    GnoV69Config cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        cfg.wave_size = 256u;
        cfg.work_iters = 64u;
        cfg.work_threshold = 2000000ULL;
    }
    if (cfg.wave_size < 16u) cfg.wave_size = 16u;
    if (cfg.wave_size > 2048u) cfg.wave_size = 2048u;

    TxSoa69 b;
    if (alloc_tx_soa69(&b, n_tx) != 0) return -1;
    generate_tx_soa69(&b, workload, n_tx, seed);

    uint32_t *clean_idx = (uint32_t *)malloc((size_t)cfg.wave_size * sizeof(uint32_t));
    uint32_t *conf_idx = (uint32_t *)malloc((size_t)cfg.wave_size * sizeof(uint32_t));
    if (!clean_idx || !conf_idx) { free_tx_soa69(&b); free(clean_idx); free(conf_idx); return -1; }

    /* Resolve adaptive 1W/2W dispatch */
    uint32_t eff_mode = mode;
    if (mode == GNO_V69_MODE_ADAPT_WAVE) {
        uint64_t total_work = (uint64_t)n_tx * (uint64_t)cfg.work_iters;
        eff_mode = (total_work >= cfg.work_threshold) ? GNO_V69_MODE_VEC_WAVE_2W : GNO_V69_MODE_VEC_WAVE_1W;
    }
    uint32_t workers = (eff_mode == GNO_V69_MODE_POSIX_2PL_2W || eff_mode == GNO_V69_MODE_VEC_WAVE_2W) ? 2u : 1u;
    int use_simd = (eff_mode == GNO_V69_MODE_VEC_WAVE_1W || eff_mode == GNO_V69_MODE_VEC_WAVE_2W) ? 1 : 0;
    if (workers == 2u) ensure_helper69();

    uint64_t comm = 0ULL, rej = 0ULL, macq = 0ULL;
    double p1_us = 0.0, p2_us = 0.0;
    double t0 = now_us();

    if (eff_mode == GNO_V69_MODE_POSIX_2PL_2W) {
        uint32_t mid = n_tx / 2u;
        Arg2pl69 a0 = { &b, 0u, mid, cfg.work_iters, 0, 0, 0 };
        Arg2pl69 a1 = { &b, mid, n_tx, cfg.work_iters, 0, 0, 0 };
        run_with_helper69(fn_2pl69, &a0, &a1);
        comm = a0.comm + a1.comm; rej = a0.rej + a1.rej; macq = a0.macq + a1.macq;
        p1_us = now_us() - t0;
    } else {
        /* Phase 1: Speculative SIMT/Scalar Compute */
        if (workers == 2u) {
            uint32_t mid = (n_tx / 2u) & ~7u;
            SpecArg69 s0 = { b.tx_seed, b.delta, 0u, mid, cfg.work_iters, use_simd };
            SpecArg69 s1 = { b.tx_seed, b.delta, mid, n_tx, cfg.work_iters, use_simd };
            run_with_helper69(fn_spec69, &s0, &s1);
        } else {
            SpecArg69 s0 = { b.tx_seed, b.delta, 0u, n_tx, cfg.work_iters, use_simd };
            fn_spec69(&s0);
        }
        double tm = now_us();
        p1_us = tm - t0;

        /* Phase 2: Deterministic O(B) Wavefront Conflict-Bitmask Commit */
        uint64_t touched[GNO_V69_NUM_KEYS / 64u];
        for (uint32_t base = 0u; base < n_tx; base += cfg.wave_size) {
            uint32_t wend = base + cfg.wave_size;
            if (wend > n_tx) wend = n_tx;
            memset(touched, 0, sizeof(touched));
            uint32_t n_clean = 0u, n_conf = 0u;
            for (uint32_t i = base; i < wend; i++) {
                uint32_t s = b.src[i], d = b.dst[i];
                uint64_t sb = 1ULL << (s & 63u), db = 1ULL << (d & 63u);
                int hit = ((touched[s >> 6] & sb) != 0ULL) || ((touched[d >> 6] & db) != 0ULL);
                touched[s >> 6] |= sb;
                touched[d >> 6] |= db;
                if (!hit) clean_idx[n_clean++] = i;
                else      conf_idx[n_conf++] = i;
            }
            for (uint32_t k = 0u; k < n_clean; k++) {
                uint32_t idx = clean_idx[k];
                uint32_t s = b.src[idx], d = b.dst[idx];
                uint64_t dv = b.delta[idx];
                if (g_accts69[s].bal >= dv) { g_accts69[s].bal -= dv; g_accts69[d].bal += dv; comm++; }
                else rej++;
            }
            for (uint32_t k = 0u; k < n_conf; k++) {
                uint32_t idx = conf_idx[k];
                uint32_t s = b.src[idx], d = b.dst[idx];
                uint64_t dv = b.delta[idx];
                if (g_accts69[s].bal >= dv) { g_accts69[s].bal -= dv; g_accts69[d].bal += dv; comm++; }
                else rej++;
            }
        }
        p2_us = now_us() - tm;
    }

    double t1 = now_us();

    uint64_t state_xor = 0ULL, total_sum = 0ULL;
    for (uint32_t i = 0u; i < GNO_V69_NUM_KEYS; i++) {
        uint64_t bal = g_accts69[i].bal;
        total_sum += bal;
        state_xor ^= splitmix64(((uint64_t)i << 32) ^ bal);
    }

    free_tx_soa69(&b);
    free(clean_idx);
    free(conf_idx);

    double wall = t1 - t0;
    memset(out, 0, sizeof(*out));
    out->mode = mode;
    out->workload = workload;
    out->work_iters = cfg.work_iters;
    out->workers_used = workers;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->simd_width_bits = use_simd ? 512u : 64u;
#else
    out->simd_width_bits = 64u;
#endif
    out->elapsed_us = wall;
    out->phase1_us = p1_us;
    out->phase2_us = p2_us;
    out->m_tx_per_sec = (wall > 0.0) ? ((double)n_tx / wall) : 0.0;
    out->state_xor_64 = state_xor;
    out->total_sum_64 = total_sum;
    out->expected_sum_64 = (uint64_t)GNO_V69_NUM_KEYS * GNO_V69_INIT_BAL;
    out->tx_total = n_tx;
    out->tx_committed = comm;
    out->tx_overdraft_rejected = rej;
    out->mutex_acquires = macq;
    return 0;
}
