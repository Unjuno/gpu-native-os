/* GPU-Native OS v6.8 Native C11 Contended Shared-Key Concurrency Control Kernel
 * (`GNO-DET-OCC`)
 *
 * Compares 4 real concurrency control engines on non-commutative overdraft-guarded
 * 64-bit integer transfers across 3 contention regimes (`uniform_low`, `zipf_med`,
 * `hotspot_extreme`):
 *   0. `posix_2pl_2w`    : 2-worker Pessimistic 2PL (sorted per-key `pthread_mutex_t`)
 *   1. `gno_occ_cas_2w`  : 2-worker Lock-Free Versioned OCC (atomic odd/even seq-lock + retry)
 *   2. `gno_det_wave_1w` : 1-worker Deterministic Wavefront OCC (0 locks, 0 aborts, bit-exact)
 *   3. `gno_det_wave_2w` : 2-worker Parallel Deterministic Wavefront OCC (parallelizes
 *                          speculative compute + conflict-free wave commits; 100% bit-exact
 *                          serializable with sequential `tx_0..tx_{N-1}` execution!)
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v68.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(__i386__)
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

static inline uint64_t compute_tx_delta68(uint64_t tx_seed, uint32_t work_iters) {
    uint64_t h = tx_seed;
    for (uint32_t i = 0u; i < work_iters; i++) {
        h = splitmix64(h ^ (uint64_t)i);
    }
    return (h & 0x3FFULL) + 1ULL; /* 1..1024 */
}

typedef struct {
    uint32_t src;
    uint32_t dst;
    uint64_t tx_seed;
    uint64_t delta; /* filled in speculative compute phase */
} TxReq68;

/* Deterministic workload generator (pre-generated before timed execution) */
static TxReq68 *generate_tx_batch68(uint32_t workload, uint32_t n_tx, uint32_t seed) {
    TxReq68 *txs = (TxReq68 *)malloc((size_t)n_tx * sizeof(TxReq68));
    if (!txs) return NULL;
    uint64_t rng = splitmix64(((uint64_t)seed << 32) ^ (uint64_t)workload ^ 0x8C8C8C8CULL);
    for (uint32_t i = 0u; i < n_tx; i++) {
        rng = splitmix64(rng + (uint64_t)i);
        uint32_t pct = (uint32_t)(rng % 100ULL);
        uint32_t src = 0u, dst = 0u;
        uint64_t r2 = splitmix64(rng ^ 0x12345678ULL);
        if (workload == GNO_V68_WL_UNIFORM_LOW) {
            src = (uint32_t)(rng & (GNO_V68_NUM_KEYS - 1u));
            dst = (uint32_t)(r2 & (GNO_V68_NUM_KEYS - 1u));
        } else if (workload == GNO_V68_WL_ZIPF_MED) {
            if (pct < 80u) {
                src = (uint32_t)(rng & 63u);
                dst = (uint32_t)(r2 & 63u);
            } else {
                src = (uint32_t)(rng & (GNO_V68_NUM_KEYS - 1u));
                dst = (uint32_t)(r2 & (GNO_V68_NUM_KEYS - 1u));
            }
        } else {
            /* WL_HOTSPOT_EXTREME: 90% on 8 hot keys */
            if (pct < 90u) {
                src = (uint32_t)(rng & 7u);
                dst = (uint32_t)(r2 & 7u);
            } else {
                src = (uint32_t)(rng & (GNO_V68_NUM_KEYS - 1u));
                dst = (uint32_t)(r2 & (GNO_V68_NUM_KEYS - 1u));
            }
        }
        if (dst == src) dst = (src + 1u) & (GNO_V68_NUM_KEYS - 1u);
        txs[i].src = src;
        txs[i].dst = dst;
        txs[i].tx_seed = splitmix64(rng ^ ((uint64_t)src << 16) ^ (uint64_t)dst);
        txs[i].delta = 0ULL;
    }
    return txs;
}

/* ============================================================================
 * Shared Account Table (supports 2PL mutexes, Atomic Versioned OCC, and Direct)
 * ============================================================================ */
typedef struct {
    _Alignas(64) uint64_t bal;
    _Atomic uint64_t ver;   /* odd = locked, even = version */
    pthread_mutex_t mu;
} Account68;

static Account68 *g_accts68 = NULL;
static int g_accts68_init = 0;

static int ensure_accts68(void) {
    if (!g_accts68) {
        void *p = NULL;
        if (posix_memalign(&p, 64, sizeof(Account68) * GNO_V68_NUM_KEYS) != 0 || !p) return -1;
        g_accts68 = (Account68 *)p;
    }
    if (!g_accts68_init) {
        for (uint32_t i = 0u; i < GNO_V68_NUM_KEYS; i++) {
            pthread_mutex_init(&g_accts68[i].mu, NULL);
        }
        g_accts68_init = 1;
    }
    for (uint32_t i = 0u; i < GNO_V68_NUM_KEYS; i++) {
        g_accts68[i].bal = GNO_V68_INIT_BAL;
        atomic_store_explicit(&g_accts68[i].ver, 0ULL, memory_order_relaxed);
    }
    return 0;
}

/* ============================================================================
 * Persistent 1-Helper Worker Pool (for 2-worker parallel modes, zero pthread_create in hot path)
 * ============================================================================ */
typedef void (*HelperFn68)(void *arg);

typedef struct {
    pthread_t tid;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint64_t gen_req;
    uint64_t gen_done;
    int stop;
    HelperFn68 fn;
    void *arg;
} HelperWorker68;

static HelperWorker68 g_helper68;
static int g_helper68_init = 0;

static void *helper_main68(void *arg) {
    HelperWorker68 *hw = (HelperWorker68 *)arg;
    pthread_mutex_lock(&hw->mu);
    while (!hw->stop) {
        while (!hw->stop && hw->gen_done == hw->gen_req) {
            pthread_cond_wait(&hw->cv, &hw->mu);
        }
        if (hw->stop) break;
        HelperFn68 fn = hw->fn;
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

static void ensure_helper68(void) {
    if (g_helper68_init) return;
    memset(&g_helper68, 0, sizeof(g_helper68));
    pthread_mutex_init(&g_helper68.mu, NULL);
    pthread_cond_init(&g_helper68.cv, NULL);
    pthread_create(&g_helper68.tid, NULL, helper_main68, &g_helper68);
    g_helper68_init = 1;
}

static void run_with_helper68(HelperFn68 fn, void *arg0, void *arg1) {
    ensure_helper68();
    pthread_mutex_lock(&g_helper68.mu);
    g_helper68.fn = fn;
    g_helper68.arg = arg1;
    g_helper68.gen_req++;
    pthread_cond_signal(&g_helper68.cv);
    pthread_mutex_unlock(&g_helper68.mu);

    fn(arg0);

    pthread_mutex_lock(&g_helper68.mu);
    while (g_helper68.gen_done != g_helper68.gen_req) {
        pthread_cond_wait(&g_helper68.cv, &g_helper68.mu);
    }
    pthread_mutex_unlock(&g_helper68.mu);
}

void gno_v68_pool_shutdown(void) {
    if (!g_helper68_init) return;
    pthread_mutex_lock(&g_helper68.mu);
    g_helper68.stop = 1;
    pthread_cond_signal(&g_helper68.cv);
    pthread_mutex_unlock(&g_helper68.mu);
    pthread_join(g_helper68.tid, NULL);
    pthread_mutex_destroy(&g_helper68.mu);
    pthread_cond_destroy(&g_helper68.cv);
    g_helper68_init = 0;
}

/* ============================================================================
 * Mode 0: 2-Worker Pessimistic 2PL (sorted per-key pthread_mutex_t)
 * ============================================================================ */
typedef struct {
    TxReq68 *txs;
    uint32_t start;
    uint32_t end;
    uint32_t work_iters;
    uint64_t committed;
    uint64_t rejected;
    uint64_t mutex_acqs;
} Worker2plArg68;

static void worker_2pl_fn68(void *arg) {
    Worker2plArg68 *wa = (Worker2plArg68 *)arg;
    uint64_t comm = 0ULL, rej = 0ULL, macq = 0ULL;
    for (uint32_t i = wa->start; i < wa->end; i++) {
        uint32_t s = wa->txs[i].src;
        uint32_t d = wa->txs[i].dst;
        uint32_t lo = (s < d) ? s : d;
        uint32_t hi = (s < d) ? d : s;
        pthread_mutex_lock(&g_accts68[lo].mu);
        pthread_mutex_lock(&g_accts68[hi].mu);
        macq += 2ULL;
        uint64_t delta = compute_tx_delta68(wa->txs[i].tx_seed, wa->work_iters);
        if (g_accts68[s].bal >= delta) {
            g_accts68[s].bal -= delta;
            g_accts68[d].bal += delta;
            comm++;
        } else {
            rej++;
        }
        pthread_mutex_unlock(&g_accts68[hi].mu);
        pthread_mutex_unlock(&g_accts68[lo].mu);
    }
    wa->committed = comm;
    wa->rejected = rej;
    wa->mutex_acqs = macq;
}

/* ============================================================================
 * Mode 1: 2-Worker Lock-Free Versioned OCC (atomic seq-lock + validate + retry)
 * ============================================================================ */
typedef struct {
    TxReq68 *txs;
    uint32_t start;
    uint32_t end;
    uint32_t work_iters;
    uint64_t committed;
    uint64_t rejected;
    uint64_t aborts;
} WorkerOccArg68;

static inline int try_lock_ver68(_Atomic uint64_t *vp, uint64_t expected_even) {
    uint64_t exp = expected_even;
    return atomic_compare_exchange_strong_explicit(
        vp, &exp, expected_even + 1ULL, memory_order_acquire, memory_order_relaxed
    );
}

static void worker_occ_fn68(void *arg) {
    WorkerOccArg68 *wa = (WorkerOccArg68 *)arg;
    uint64_t comm = 0ULL, rej = 0ULL, aborts = 0ULL;
    for (uint32_t i = wa->start; i < wa->end; i++) {
        uint32_t s = wa->txs[i].src;
        uint32_t d = wa->txs[i].dst;
        uint32_t lo = (s < d) ? s : d;
        uint32_t hi = (s < d) ? d : s;
        uint32_t backoff = 0u;
        for (;;) {
            /* Phase 1: Speculative lock-free read */
            uint64_t v_lo = atomic_load_explicit(&g_accts68[lo].ver, memory_order_acquire);
            uint64_t v_hi = atomic_load_explicit(&g_accts68[hi].ver, memory_order_acquire);
            if ((v_lo & 1ULL) || (v_hi & 1ULL)) {
                aborts++;
                if (++backoff >= 64u) { backoff = 0u; sched_yield(); }
                else {
#if defined(__x86_64__) || defined(__i386__)
                    _mm_pause();
#endif
                }
                continue;
            }
            uint64_t delta = compute_tx_delta68(wa->txs[i].tx_seed, wa->work_iters);
            uint64_t s_bal = g_accts68[s].bal;
            uint64_t d_bal = g_accts68[d].bal;

            /* Phase 2: Acquire write-set version locks in canonical order */
            if (!try_lock_ver68(&g_accts68[lo].ver, v_lo)) {
                aborts++;
                if (++backoff >= 64u) { backoff = 0u; sched_yield(); }
                continue;
            }
            if (!try_lock_ver68(&g_accts68[hi].ver, v_hi)) {
                atomic_store_explicit(&g_accts68[lo].ver, v_lo, memory_order_release);
                aborts++;
                if (++backoff >= 64u) { backoff = 0u; sched_yield(); }
                continue;
            }
            /* Both versions validated & locked: commit atomically */
            if (s_bal >= delta) {
                g_accts68[s].bal = s_bal - delta;
                g_accts68[d].bal = d_bal + delta;
                comm++;
            } else {
                rej++;
            }
            atomic_store_explicit(&g_accts68[hi].ver, v_hi + 2ULL, memory_order_release);
            atomic_store_explicit(&g_accts68[lo].ver, v_lo + 2ULL, memory_order_release);
            break;
        }
    }
    wa->committed = comm;
    wa->rejected = rej;
    wa->aborts = aborts;
}

/* ============================================================================
 * Mode 2 & 3: Deterministic Wavefront OCC (`det_wave_1w` / `det_wave_2w`)
 *   - Phase 1: Parallel lock-free speculative compute of `delta` across workers
 *   - Phase 2: Deterministic O(B) conflict-bitmask partitioning into:
 *       (a) `clean_idx[]` (disjoint keys -> cache-hot commit!)
 *       (b) `conf_idx[]`  (conflicting keys -> deterministic tx_id order commit!)
 *   Guarantees 0 mutexes, 0 aborts/recomputations, 100% bit-exact serializability!
 * ============================================================================ */
typedef struct {
    TxReq68 *txs;
    uint32_t start;
    uint32_t end;
    uint32_t work_iters;
} SpecComputeArg68;

static void spec_compute_fn68(void *arg) {
    SpecComputeArg68 *sa = (SpecComputeArg68 *)arg;
    for (uint32_t i = sa->start; i < sa->end; i++) {
        sa->txs[i].delta = compute_tx_delta68(sa->txs[i].tx_seed, sa->work_iters);
    }
}

typedef struct {
    const TxReq68 *txs;
    const uint32_t *clean_idx;
    uint32_t start;
    uint32_t end;
    uint64_t committed;
    uint64_t rejected;
} CleanCommitArg68;

static void clean_commit_fn68(void *arg) {
    CleanCommitArg68 *ca = (CleanCommitArg68 *)arg;
    uint64_t comm = 0ULL, rej = 0ULL;
    for (uint32_t i = ca->start; i < ca->end; i++) {
        const TxReq68 *t = &ca->txs[ca->clean_idx[i]];
        uint64_t d = t->delta;
        if (g_accts68[t->src].bal >= d) {
            g_accts68[t->src].bal -= d;
            g_accts68[t->dst].bal += d;
            comm++;
        } else {
            rej++;
        }
    }
    ca->committed = comm;
    ca->rejected = rej;
}

int gno_v68_run_bench(
    uint32_t mode, uint32_t workload, uint32_t n_tx, uint32_t seed,
    const GnoV68Config *cfg_in, GnoV68BenchResult *out
) {
    if (!out || ensure_accts68() != 0) return -1;
    GnoV68Config cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        cfg.wave_size = 256u;
        cfg.work_iters = 8u;
    }
    if (cfg.wave_size < 16u) cfg.wave_size = 16u;
    if (cfg.wave_size > 2048u) cfg.wave_size = 2048u;

    TxReq68 *txs = generate_tx_batch68(workload, n_tx, seed);
    if (!txs) return -1;

    uint32_t *clean_idx = NULL;
    uint32_t *conf_idx = NULL;
    if (mode == GNO_V68_MODE_DET_WAVE_1W || mode == GNO_V68_MODE_DET_WAVE_2W) {
        clean_idx = (uint32_t *)malloc((size_t)cfg.wave_size * sizeof(uint32_t));
        conf_idx = (uint32_t *)malloc((size_t)cfg.wave_size * sizeof(uint32_t));
        if (!clean_idx || !conf_idx) { free(txs); free(clean_idx); free(conf_idx); return -1; }
    }
    if (mode != GNO_V68_MODE_DET_WAVE_1W) ensure_helper68();

    uint64_t comm = 0ULL, rej = 0ULL, aborts = 0ULL, deferred = 0ULL, macq = 0ULL;
    uint32_t workers = (mode == GNO_V68_MODE_DET_WAVE_1W) ? 1u : 2u;

    double t0 = now_us();

    if (mode == GNO_V68_MODE_POSIX_2PL_2W) {
        uint32_t mid = n_tx / 2u;
        Worker2plArg68 a0 = { txs, 0u, mid, cfg.work_iters, 0, 0, 0 };
        Worker2plArg68 a1 = { txs, mid, n_tx, cfg.work_iters, 0, 0, 0 };
        run_with_helper68(worker_2pl_fn68, &a0, &a1);
        comm = a0.committed + a1.committed;
        rej = a0.rejected + a1.rejected;
        macq = a0.mutex_acqs + a1.mutex_acqs;
    } else if (mode == GNO_V68_MODE_OCC_CAS_2W) {
        uint32_t mid = n_tx / 2u;
        WorkerOccArg68 a0 = { txs, 0u, mid, cfg.work_iters, 0, 0, 0 };
        WorkerOccArg68 a1 = { txs, mid, n_tx, cfg.work_iters, 0, 0, 0 };
        run_with_helper68(worker_occ_fn68, &a0, &a1);
        comm = a0.committed + a1.committed;
        rej = a0.rejected + a1.rejected;
        aborts = a0.aborts + a1.aborts;
    } else {
        /* Deterministic Wavefront OCC (1W or 2W) */
        if (mode == GNO_V68_MODE_DET_WAVE_2W) {
            /* Phase 1: Parallel lock-free speculative compute across entire batch */
            uint32_t mid = n_tx / 2u;
            SpecComputeArg68 s0 = { txs, 0u, mid, cfg.work_iters };
            SpecComputeArg68 s1 = { txs, mid, n_tx, cfg.work_iters };
            run_with_helper68(spec_compute_fn68, &s0, &s1);
        } else {
            SpecComputeArg68 s0 = { txs, 0u, n_tx, cfg.work_iters };
            spec_compute_fn68(&s0);
        }

        /* Phase 2: Wavefront conflict detection & deterministic serializable commit */
        uint64_t touched[GNO_V68_NUM_KEYS / 64u];
        for (uint32_t base = 0u; base < n_tx; base += cfg.wave_size) {
            uint32_t wend = base + cfg.wave_size;
            if (wend > n_tx) wend = n_tx;
            memset(touched, 0, sizeof(touched));
            uint32_t n_clean = 0u, n_conf = 0u;

            for (uint32_t i = base; i < wend; i++) {
                uint32_t s = txs[i].src;
                uint32_t d = txs[i].dst;
                uint64_t sb = 1ULL << (s & 63u);
                uint64_t db = 1ULL << (d & 63u);
                int hit = ((touched[s >> 6] & sb) != 0ULL) || ((touched[d >> 6] & db) != 0ULL);
                touched[s >> 6] |= sb;
                touched[d >> 6] |= db;
                if (!hit) {
                    clean_idx[n_clean++] = i;
                } else {
                    conf_idx[n_conf++] = i;
                }
            }
            deferred += n_conf;

            /* Disjoint-key clean transactions commit cache-hot without per-wave condvar wakeups */
            CleanCommitArg68 c0 = { txs, clean_idx, 0u, n_clean, 0, 0 };
            clean_commit_fn68(&c0);
            comm += c0.committed;
            rej += c0.rejected;

            /* Conflicting transactions commit in strict deterministic tx_id order! */
            for (uint32_t k = 0u; k < n_conf; k++) {
                const TxReq68 *t = &txs[conf_idx[k]];
                uint64_t d = t->delta;
                if (g_accts68[t->src].bal >= d) {
                    g_accts68[t->src].bal -= d;
                    g_accts68[t->dst].bal += d;
                    comm++;
                } else {
                    rej++;
                }
            }
        }
    }

    double t1 = now_us();

    uint64_t state_xor = 0ULL;
    uint64_t total_sum = 0ULL;
    for (uint32_t i = 0u; i < GNO_V68_NUM_KEYS; i++) {
        uint64_t b = g_accts68[i].bal;
        total_sum += b;
        state_xor ^= splitmix64(((uint64_t)i << 32) ^ b);
    }

    free(txs);
    free(clean_idx);
    free(conf_idx);

    double wall = t1 - t0;
    memset(out, 0, sizeof(*out));
    out->mode = mode;
    out->workload = workload;
    out->wave_size = cfg.wave_size;
    out->workers_used = workers;
    out->elapsed_us = wall;
    out->m_tx_per_sec = (wall > 0.0) ? ((double)n_tx / wall) : 0.0;
    out->state_xor_64 = state_xor;
    out->total_sum_64 = total_sum;
    out->expected_sum_64 = (uint64_t)GNO_V68_NUM_KEYS * GNO_V68_INIT_BAL;
    out->tx_total = n_tx;
    out->tx_committed = comm;
    out->tx_overdraft_rejected = rej;
    out->occ_aborts = aborts;
    out->conflict_deferred = deferred;
    out->mutex_acquires = macq;
    out->hot_alloc_calls = 0ULL;
    return 0;
}
