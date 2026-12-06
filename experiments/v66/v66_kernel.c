/* GPU-Native OS v6.6 Native C11/AVX-512DQ MPSC Capability Mesh & Hybrid Spin-Yield Kernel
 * (`GNO-XACTOR-MPMC-REG`)
 *
 * Implements:
 *   1. Adaptive Hybrid Spin-Then-`sched_yield()` Backoff (`yield_after_spins`) to crush
 *      2-vCPU container preemption P99 tail latency spikes without hurting P50.
 *   2. 4-Producer -> 1-Consumer Capability Service Mesh (`WL_MPSC_MESH`) comparing:
 *        - `posix_mpsc_mutex` : Single shared `pthread_mutex_t` + `malloc`/`memcpy`/`free`
 *        - `gno_mpsc_cas`     : Single shared lock-free MPSC CAS ring (`0 B` payload copy)
 *        - `gno_mpsc_sharded` : 4x 64B-padded lock-free SPSC arena mesh (zero CAS, `0 B` copy)
 *   3. 1P->1C `WL_EPOCH_REVOKE` & `WL_BIDIR_RPC` for P99 tail-latency and regularized search.
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v66.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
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

static inline void hybrid_backoff66(uint32_t *spin_cnt, uint32_t yield_after, uint64_t *yields) {
    (*spin_cnt)++;
    if (yield_after > 0u && (*spin_cnt) >= yield_after) {
        *spin_cnt = 0u;
        if (yields) (*yields)++;
        sched_yield();
    } else {
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#endif
    }
}

static inline uint32_t next_pow2_clamped(uint32_t v, uint32_t lo, uint32_t hi) {
    if (v <= lo) return lo;
    if (v >= hi) return hi;
    uint32_t p = 1u;
    while (p < v && p < hi) p <<= 1u;
    return p;
}

static inline uint32_t detect_simd_bits66(uint32_t mode, uint32_t use_simd) {
    if (mode == GNO_V66_MODE_POSIX_MUTEX || !use_simd) return 64u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    return 512u;
#else
    return 64u;
#endif
}

static inline void fill_payload66(uint64_t *dst, uint64_t msg_seed, uint32_t slice_len, int use_simd) {
    uint32_t j = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (use_simd && slice_len >= 8u) {
        const __m512i voff = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
        for (; j + 8u <= slice_len; j += 8u) {
            __m512i vbase = _mm512_set1_epi64((long long)(msg_seed + (uint64_t)j));
            __m512i vout = splitmix64_avx512(_mm512_add_epi64(vbase, voff));
            _mm512_storeu_si512((void *)&dst[j], vout);
        }
    }
#else
    (void)use_simd;
#endif
    for (; j < slice_len; j++) dst[j] = splitmix64(msg_seed + (uint64_t)j);
}

static inline uint64_t consume_payload66(const uint64_t *src, uint32_t cap_id, uint32_t base_key, uint32_t slice_len, int use_simd) {
    uint64_t cid_hi = (uint64_t)cap_id << 40;
    uint64_t acc = 0ULL;
    uint32_t j = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (use_simd && slice_len >= 8u) {
        const __m512i vcid = _mm512_set1_epi64((long long)cid_hi);
        const __m512i voff = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
        __m512i vacc = _mm512_setzero_si512();
        for (; j + 8u <= slice_len; j += 8u) {
            __m512i vk = _mm512_add_epi64(_mm512_set1_epi64((long long)((uint64_t)base_key + (uint64_t)j)), voff);
            __m512i vmac = splitmix64_avx512(_mm512_or_si512(vcid, vk));
            __m512i vval = _mm512_loadu_si512((const void *)&src[j]);
            vacc = _mm512_xor_si512(vacc, _mm512_xor_si512(vmac, vval));
        }
        uint64_t red[8] __attribute__((aligned(64)));
        _mm512_store_si512((void *)red, vacc);
        acc ^= (red[0] ^ red[1] ^ red[2] ^ red[3] ^ red[4] ^ red[5] ^ red[6] ^ red[7]);
    }
#else
    (void)use_simd;
#endif
    for (; j < slice_len; j++) {
        uint64_t k = (uint64_t)base_key + (uint64_t)j;
        acc ^= splitmix64(cid_hi | k) ^ src[j];
    }
    return acc;
}

static inline void rpc_transform66(uint64_t *dst, const uint64_t *src, uint32_t cap_id, uint32_t slice_len, int use_simd) {
    uint32_t j = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (use_simd && slice_len >= 8u) {
        const __m512i vmul = _mm512_set1_epi64((long long)0x9E3779B97F4A7C15ULL);
        const __m512i vcid = _mm512_set1_epi64((long long)cap_id);
        const __m512i voff = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
        for (; j + 8u <= slice_len; j += 8u) {
            __m512i vj = _mm512_add_epi64(_mm512_set1_epi64((long long)j), voff);
            __m512i vs = _mm512_loadu_si512((const void *)&src[j]);
            __m512i vo = _mm512_add_epi64(_mm512_mullo_epi64(vs, vmul), _mm512_xor_si512(vj, vcid));
            _mm512_storeu_si512((void *)&dst[j], vo);
        }
    }
#else
    (void)use_simd;
#endif
    for (; j < slice_len; j++) dst[j] = src[j] * 0x9E3779B97F4A7C15ULL + ((uint64_t)j ^ (uint64_t)cap_id);
}

#define GNO_D66_DATA    0u
#define GNO_D66_BARRIER 1u
#define GNO_D66_DONE    2u

typedef struct {
    uint32_t flags;
    uint32_t prod_id;
    uint32_t cap_id;
    uint32_t base_key;
    uint32_t slice_len;
    uint32_t epoch_id;
    uint32_t revoke_cap;
    uint32_t slot_idx;
} Desc66;

static inline uint32_t revoke_cap_for_epoch66(uint32_t workload, uint32_t epoch_idx, uint32_t num_epochs) {
    if (workload == GNO_V66_WL_BIDIR_RPC) {
        return (epoch_idx == (num_epochs / 2u) - 1u) ? 3u : 0u;
    }
    uint32_t q1 = (num_epochs >= 4u) ? (num_epochs / 4u) - 1u : 0u;
    uint32_t q2 = (num_epochs >= 4u) ? (num_epochs / 2u) - 1u : 1u;
    uint32_t q3 = (num_epochs >= 4u) ? ((3u * num_epochs) / 4u) - 1u : 2u;
    if (epoch_idx == q1) return 3u;
    if (epoch_idx == q2) return 5u;
    if (epoch_idx == q3) return 7u;
    return 0u;
}

/* ============================================================================
 * 1. Sharded 64B-Padded Lock-Free SPSC Arena Ring (used for 1P & 4P Sharded Mesh)
 * ============================================================================ */
typedef struct {
    _Alignas(64) _Atomic uint64_t tail;
    uint8_t _p0[64 - sizeof(_Atomic uint64_t)];
    _Alignas(64) _Atomic uint64_t head;
    uint8_t _p1[64 - sizeof(_Atomic uint64_t)];
    uint32_t mask;
    uint32_t ring_size;
    Desc66 descs[GNO_V66_MAX_RING_SIZE];
    _Alignas(64) uint64_t frames[GNO_V66_MAX_RING_SIZE][GNO_V66_MAX_SLICE_LEN];
} SpscRing66;

static SpscRing66 *g_spsc66[GNO_V66_MAX_PRODUCERS + 1u] = { NULL };

static int ensure_spsc66(uint32_t count) {
    for (uint32_t i = 0u; i < count; i++) {
        if (!g_spsc66[i]) {
            void *p = NULL;
            if (posix_memalign(&p, 64, sizeof(SpscRing66)) != 0 || !p) return -1;
            g_spsc66[i] = (SpscRing66 *)p;
        }
    }
    return 0;
}

static void spsc_init66(SpscRing66 *r, uint32_t ring_size) {
    r->ring_size = ring_size;
    r->mask = ring_size - 1u;
    atomic_store_explicit(&r->tail, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&r->head, 0ULL, memory_order_relaxed);
}

/* ============================================================================
 * 2. Shared Lock-Free MPSC Vyukov/CAS Ring (Zero-Copy Arena Slots)
 * ============================================================================ */
typedef struct {
    _Alignas(64) _Atomic uint64_t seq;
    Desc66 desc;
    _Alignas(64) uint64_t frame[GNO_V66_MAX_SLICE_LEN];
} CasSlot66;

typedef struct {
    _Alignas(64) _Atomic uint64_t enqueue_pos;
    uint8_t _p0[64 - sizeof(_Atomic uint64_t)];
    _Alignas(64) _Atomic uint64_t dequeue_pos;
    uint8_t _p1[64 - sizeof(_Atomic uint64_t)];
    uint32_t mask;
    uint32_t ring_size;
    CasSlot66 slots[GNO_V66_MAX_RING_SIZE];
} MpscCasRing66;

static MpscCasRing66 *g_cas66 = NULL;

static int ensure_cas66(void) {
    if (!g_cas66) {
        void *p = NULL;
        if (posix_memalign(&p, 64, sizeof(MpscCasRing66)) != 0 || !p) return -1;
        g_cas66 = (MpscCasRing66 *)p;
    }
    return 0;
}

static void cas_init66(MpscCasRing66 *r, uint32_t ring_size) {
    r->ring_size = ring_size;
    r->mask = ring_size - 1u;
    atomic_store_explicit(&r->enqueue_pos, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&r->dequeue_pos, 0ULL, memory_order_relaxed);
    for (uint32_t i = 0u; i < ring_size; i++) {
        atomic_store_explicit(&r->slots[i].seq, (uint64_t)i, memory_order_relaxed);
    }
}

/* ============================================================================
 * 3. Shared POSIX Mutex + Malloc Copy Queue Baseline
 * ============================================================================ */
typedef struct {
    Desc66 desc;
    uint64_t *copied_payload;
} MqItem66;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_not_empty;
    pthread_cond_t cv_not_full;
    uint32_t head;
    uint32_t tail;
    uint32_t count;
    uint32_t cap;
    MqItem66 items[GNO_V66_MAX_RING_SIZE];
} Mq66;

static void mq66_init(Mq66 *q, uint32_t cap) {
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->cv_not_empty, NULL);
    pthread_cond_init(&q->cv_not_full, NULL);
    q->head = q->tail = q->count = 0u;
    q->cap = cap;
}

static void mq66_destroy(Mq66 *q) {
    pthread_mutex_destroy(&q->mu);
    pthread_cond_destroy(&q->cv_not_empty);
    pthread_cond_destroy(&q->cv_not_full);
}

static void mq66_push(Mq66 *q, const MqItem66 *it) {
    pthread_mutex_lock(&q->mu);
    while (q->count == q->cap) pthread_cond_wait(&q->cv_not_full, &q->mu);
    q->items[q->tail] = *it;
    q->tail = (q->tail + 1u) % q->cap;
    q->count++;
    pthread_cond_signal(&q->cv_not_empty);
    pthread_mutex_unlock(&q->mu);
}

static void mq66_pop(Mq66 *q, MqItem66 *out) {
    pthread_mutex_lock(&q->mu);
    while (q->count == 0u) pthread_cond_wait(&q->cv_not_empty, &q->mu);
    *out = q->items[q->head];
    q->head = (q->head + 1u) % q->cap;
    q->count--;
    pthread_cond_signal(&q->cv_not_full);
    pthread_mutex_unlock(&q->mu);
}

/* ============================================================================
 * MPSC Producer Thread (used for WL_MPSC_MESH, N = 4 producers -> 1 consumer)
 * ============================================================================ */
typedef struct {
    uint32_t prod_id;
    uint32_t mode;
    uint32_t workload;
    uint32_t n_msgs;
    uint32_t seed;
    GnoV66Config cfg;
    SpscRing66 *spsc;
    MpscCasRing66 *cas_ring;
    Mq66 *mq;
    uint64_t copied_bytes;
    uint64_t atomic_pubs;
    uint64_t cas_retries;
    uint64_t allocs;
    uint64_t yields;
} MpscProdArg66;

static void *mpsc_producer_thread66(void *arg) {
    MpscProdArg66 *pa = (MpscProdArg66 *)arg;
    uint32_t n_msgs = pa->n_msgs;
    uint32_t slen = pa->cfg.slice_len;
    uint32_t num_epochs = pa->cfg.num_epochs;
    uint32_t epoch_stride = (n_msgs >= num_epochs) ? (n_msgs / num_epochs) : n_msgs;
    if (epoch_stride == 0u) epoch_stride = 1u;
    uint32_t ya = pa->cfg.yield_after_spins;
    int use_simd = (pa->mode != GNO_V66_MODE_POSIX_MUTEX && pa->cfg.use_simd_payload) ? 1 : 0;

    uint64_t rng = splitmix64(((uint64_t)(pa->seed + pa->prod_id) << 32) ^ (uint64_t)pa->workload ^ 0x6A6A6A6AULL);
    uint64_t copied = 0ULL, apubs = 0ULL, retries = 0ULL, allocs = 0ULL, yields = 0ULL;
    uint32_t epoch_idx = 0u;

    if (pa->mode == GNO_V66_MODE_GNO_SHARDED) {
        SpscRing66 *r = pa->spsc;
        uint64_t local_tail = 0ULL, cached_head = 0ULL;
        uint32_t pending = 0u, spin = 0u;
        for (uint32_t i = 0u; i < n_msgs; i++) {
            rng = splitmix64(rng + (uint64_t)i);
            uint32_t base_key = (uint32_t)(rng & 0x0FFFu) + 1u;
            uint32_t cap_id = 2u + (i & 7u);
            uint64_t msg_seed = splitmix64(rng ^ ((uint64_t)base_key << 16));

            while (local_tail - cached_head >= (uint64_t)r->ring_size) {
                if (pending > 0u) {
                    atomic_store_explicit(&r->tail, local_tail, memory_order_release);
                    apubs++; pending = 0u;
                }
                cached_head = atomic_load_explicit(&r->head, memory_order_acquire);
                if (local_tail - cached_head >= (uint64_t)r->ring_size) hybrid_backoff66(&spin, ya, &yields);
            }
            spin = 0u;
            uint32_t slot = (uint32_t)(local_tail & (uint64_t)r->mask);
            fill_payload66(r->frames[slot], msg_seed, slen, use_simd);
            r->descs[slot] = (Desc66){ GNO_D66_DATA, pa->prod_id, cap_id, base_key, slen, epoch_idx, 0u, slot };
            local_tail++;
            pending++;

            int hit_epoch = (((i + 1u) % epoch_stride) == 0u && epoch_idx < num_epochs);
            if (pending >= pa->cfg.batch_size || hit_epoch) {
                atomic_store_explicit(&r->tail, local_tail, memory_order_release);
                apubs++; pending = 0u;
            }
            if (hit_epoch) {
                while (local_tail - cached_head >= (uint64_t)r->ring_size) {
                    cached_head = atomic_load_explicit(&r->head, memory_order_acquire);
                    if (local_tail - cached_head >= (uint64_t)r->ring_size) hybrid_backoff66(&spin, ya, &yields);
                }
                spin = 0u;
                uint32_t se = (uint32_t)(local_tail & (uint64_t)r->mask);
                uint32_t rc = revoke_cap_for_epoch66(pa->workload, epoch_idx, num_epochs);
                r->descs[se] = (Desc66){ GNO_D66_BARRIER, pa->prod_id, 0u, 0u, 0u, epoch_idx, rc, se };
                local_tail++;
                atomic_store_explicit(&r->tail, local_tail, memory_order_release);
                apubs++; pending = 0u;
                epoch_idx++;
            }
        }
        while (local_tail - cached_head >= (uint64_t)r->ring_size) {
            cached_head = atomic_load_explicit(&r->head, memory_order_acquire);
            if (local_tail - cached_head >= (uint64_t)r->ring_size) hybrid_backoff66(&spin, ya, &yields);
        }
        uint32_t sd = (uint32_t)(local_tail & (uint64_t)r->mask);
        r->descs[sd] = (Desc66){ GNO_D66_DONE, pa->prod_id, 0u, 0u, 0u, 0u, 0u, sd };
        atomic_store_explicit(&r->tail, local_tail + 1ULL, memory_order_release);
        apubs++;
    } else if (pa->mode == GNO_V66_MODE_GNO_CAS) {
        MpscCasRing66 *r = pa->cas_ring;
        uint32_t spin = 0u;
        for (uint32_t i = 0u; i < n_msgs; i++) {
            rng = splitmix64(rng + (uint64_t)i);
            uint32_t base_key = (uint32_t)(rng & 0x0FFFu) + 1u;
            uint32_t cap_id = 2u + (i & 7u);
            uint64_t msg_seed = splitmix64(rng ^ ((uint64_t)base_key << 16));

            /* Reserve slot via bounded Vyukov CAS */
            uint64_t pos = atomic_load_explicit(&r->enqueue_pos, memory_order_relaxed);
            CasSlot66 *sl = NULL;
            for (;;) {
                sl = &r->slots[pos & (uint64_t)r->mask];
                uint64_t seq = atomic_load_explicit(&sl->seq, memory_order_acquire);
                int64_t diff = (int64_t)seq - (int64_t)pos;
                if (diff == 0) {
                    if (atomic_compare_exchange_weak_explicit(&r->enqueue_pos, &pos, pos + 1ULL,
                                                              memory_order_relaxed, memory_order_relaxed)) {
                        break;
                    }
                    retries++;
                } else if (diff < 0) {
                    hybrid_backoff66(&spin, ya, &yields);
                    pos = atomic_load_explicit(&r->enqueue_pos, memory_order_relaxed);
                } else {
                    pos = atomic_load_explicit(&r->enqueue_pos, memory_order_relaxed);
                    retries++;
                }
            }
            spin = 0u;
            fill_payload66(sl->frame, msg_seed, slen, use_simd);
            sl->desc = (Desc66){ GNO_D66_DATA, pa->prod_id, cap_id, base_key, slen, epoch_idx, 0u, 0u };
            atomic_store_explicit(&sl->seq, pos + 1ULL, memory_order_release);
            apubs++;

            int hit_epoch = (((i + 1u) % epoch_stride) == 0u && epoch_idx < num_epochs);
            if (hit_epoch) {
                pos = atomic_load_explicit(&r->enqueue_pos, memory_order_relaxed);
                for (;;) {
                    sl = &r->slots[pos & (uint64_t)r->mask];
                    uint64_t seq = atomic_load_explicit(&sl->seq, memory_order_acquire);
                    int64_t diff = (int64_t)seq - (int64_t)pos;
                    if (diff == 0) {
                        if (atomic_compare_exchange_weak_explicit(&r->enqueue_pos, &pos, pos + 1ULL,
                                                                  memory_order_relaxed, memory_order_relaxed)) break;
                        retries++;
                    } else if (diff < 0) {
                        hybrid_backoff66(&spin, ya, &yields);
                        pos = atomic_load_explicit(&r->enqueue_pos, memory_order_relaxed);
                    } else {
                        pos = atomic_load_explicit(&r->enqueue_pos, memory_order_relaxed);
                        retries++;
                    }
                }
                spin = 0u;
                uint32_t rc = revoke_cap_for_epoch66(pa->workload, epoch_idx, num_epochs);
                sl->desc = (Desc66){ GNO_D66_BARRIER, pa->prod_id, 0u, 0u, 0u, epoch_idx, rc, 0u };
                atomic_store_explicit(&sl->seq, pos + 1ULL, memory_order_release);
                apubs++;
                epoch_idx++;
            }
        }
        /* Push DONE */
        uint64_t pos = atomic_load_explicit(&r->enqueue_pos, memory_order_relaxed);
        CasSlot66 *sl = NULL;
        for (;;) {
            sl = &r->slots[pos & (uint64_t)r->mask];
            uint64_t seq = atomic_load_explicit(&sl->seq, memory_order_acquire);
            int64_t diff = (int64_t)seq - (int64_t)pos;
            if (diff == 0) {
                if (atomic_compare_exchange_weak_explicit(&r->enqueue_pos, &pos, pos + 1ULL,
                                                          memory_order_relaxed, memory_order_relaxed)) break;
                retries++;
            } else if (diff < 0) {
                hybrid_backoff66(&spin, ya, &yields);
                pos = atomic_load_explicit(&r->enqueue_pos, memory_order_relaxed);
            } else {
                pos = atomic_load_explicit(&r->enqueue_pos, memory_order_relaxed);
                retries++;
            }
        }
        sl->desc = (Desc66){ GNO_D66_DONE, pa->prod_id, 0u, 0u, 0u, 0u, 0u, 0u };
        atomic_store_explicit(&sl->seq, pos + 1ULL, memory_order_release);
        apubs++;
    } else {
        /* GNO_V66_MODE_POSIX_MUTEX */
        uint64_t tmp[GNO_V66_MAX_SLICE_LEN];
        size_t pbytes = (size_t)slen * sizeof(uint64_t);
        for (uint32_t i = 0u; i < n_msgs; i++) {
            rng = splitmix64(rng + (uint64_t)i);
            uint32_t base_key = (uint32_t)(rng & 0x0FFFu) + 1u;
            uint32_t cap_id = 2u + (i & 7u);
            uint64_t msg_seed = splitmix64(rng ^ ((uint64_t)base_key << 16));
            fill_payload66(tmp, msg_seed, slen, 0);
            uint64_t *cbuf = (uint64_t *)malloc(pbytes);
            allocs++;
            memcpy(cbuf, tmp, pbytes);
            copied += (uint64_t)pbytes;
            MqItem66 it = { { GNO_D66_DATA, pa->prod_id, cap_id, base_key, slen, epoch_idx, 0u, 0u }, cbuf };
            mq66_push(pa->mq, &it);
            if (((i + 1u) % epoch_stride) == 0u && epoch_idx < num_epochs) {
                uint32_t rc = revoke_cap_for_epoch66(pa->workload, epoch_idx, num_epochs);
                MqItem66 eit = { { GNO_D66_BARRIER, pa->prod_id, 0u, 0u, 0u, epoch_idx, rc, 0u }, NULL };
                mq66_push(pa->mq, &eit);
                epoch_idx++;
            }
        }
        MqItem66 dit = { { GNO_D66_DONE, pa->prod_id, 0u, 0u, 0u, 0u, 0u, 0u }, NULL };
        mq66_push(pa->mq, &dit);
    }

    pa->copied_bytes = copied;
    pa->atomic_pubs = apubs;
    pa->cas_retries = retries;
    pa->allocs = allocs;
    pa->yields = yields;
    return NULL;
}

/* ============================================================================
 * 1P -> 1C Consumer (for WL_EPOCH_REVOKE & WL_BIDIR_RPC P99 & Search tests)
 * ============================================================================ */
typedef struct {
    uint32_t workload;
    GnoV66Config cfg;
    SpscRing66 *ra;
    SpscRing66 *rb;
    uint64_t ipc_xor_64;
    uint64_t epoch_xor_64;
    uint64_t delivered;
    uint64_t faults;
    uint64_t epochs;
    uint64_t apubs;
    uint64_t yields;
} SpscConsArg66;

static void *spsc_consumer_thread66(void *arg) {
    SpscConsArg66 *ca = (SpscConsArg66 *)arg;
    uint8_t rev[GNO_V66_MAX_CAPS];
    memset(rev, 0, sizeof(rev));
    int is_rpc = (ca->workload == GNO_V66_WL_BIDIR_RPC) ? 1 : 0;
    int use_simd = (ca->cfg.use_simd_payload != 0u) ? 1 : 0;
    uint32_t batch = ca->cfg.batch_size;
    uint32_t ya = ca->cfg.yield_after_spins;

    SpscRing66 *ra = ca->ra;
    SpscRing66 *rb = ca->rb;
    uint64_t local_head = 0ULL, cached_tail = 0ULL;
    uint64_t resp_tail = 0ULL, resp_cached_head = 0ULL;
    uint32_t pending_h = 0u, pending_r = 0u, spin = 0u;
    uint64_t ipc_xor = 0ULL, epoch_xor = 0ULL, epoch_acc = 0ULL;
    uint64_t delivered = 0ULL, faults = 0ULL, epochs = 0ULL, apubs = 0ULL, yields = 0ULL;

    for (;;) {
        while (local_head == cached_tail) {
            if (pending_h > 0u) { atomic_store_explicit(&ra->head, local_head, memory_order_release); apubs++; pending_h = 0u; }
            if (is_rpc && pending_r > 0u) { atomic_store_explicit(&rb->tail, resp_tail, memory_order_release); apubs++; pending_r = 0u; }
            cached_tail = atomic_load_explicit(&ra->tail, memory_order_acquire);
            if (local_head == cached_tail) hybrid_backoff66(&spin, ya, &yields);
        }
        spin = 0u;
        uint32_t idx = (uint32_t)(local_head & (uint64_t)ra->mask);
        Desc66 d = ra->descs[idx];

        if (d.flags == GNO_D66_DONE) {
            local_head++;
            atomic_store_explicit(&ra->head, local_head, memory_order_release); apubs++;
            if (is_rpc) {
                while (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) {
                    resp_cached_head = atomic_load_explicit(&rb->head, memory_order_acquire);
                    if (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) hybrid_backoff66(&spin, ya, &yields);
                }
                rb->descs[resp_tail & (uint64_t)rb->mask] = d;
                atomic_store_explicit(&rb->tail, resp_tail + 1ULL, memory_order_release); apubs++;
            }
            break;
        } else if (d.flags == GNO_D66_BARRIER) {
            epoch_xor ^= splitmix64(epoch_acc ^ (uint64_t)d.epoch_id);
            epoch_acc = 0ULL; epochs++;
            if (d.revoke_cap > 0u && d.revoke_cap < GNO_V66_MAX_CAPS) rev[d.revoke_cap] = 1u;
            local_head++; pending_h++;
            if (is_rpc) {
                while (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) {
                    resp_cached_head = atomic_load_explicit(&rb->head, memory_order_acquire);
                    if (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) hybrid_backoff66(&spin, ya, &yields);
                }
                rb->descs[resp_tail & (uint64_t)rb->mask] = d;
                resp_tail++;
                atomic_store_explicit(&rb->tail, resp_tail, memory_order_release); apubs++; pending_r = 0u;
            }
            atomic_store_explicit(&ra->head, local_head, memory_order_release); apubs++; pending_h = 0u;
        } else {
            const uint64_t *frame = ra->frames[d.slot_idx];
            if (d.cap_id >= GNO_V66_MAX_CAPS || rev[d.cap_id]) {
                faults++;
                if (is_rpc) {
                    while (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) {
                        resp_cached_head = atomic_load_explicit(&rb->head, memory_order_acquire);
                        if (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) hybrid_backoff66(&spin, ya, &yields);
                    }
                    uint32_t ridx = (uint32_t)(resp_tail & (uint64_t)rb->mask);
                    Desc66 rd = d; rd.slot_idx = ridx; rd.slice_len = 0u;
                    rb->descs[ridx] = rd; resp_tail++; pending_r++;
                }
            } else {
                uint64_t acc = consume_payload66(frame, d.cap_id, d.base_key, d.slice_len, use_simd);
                ipc_xor ^= acc; epoch_acc ^= acc; delivered++;
                if (is_rpc) {
                    while (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) {
                        resp_cached_head = atomic_load_explicit(&rb->head, memory_order_acquire);
                        if (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) hybrid_backoff66(&spin, ya, &yields);
                    }
                    uint32_t ridx = (uint32_t)(resp_tail & (uint64_t)rb->mask);
                    rpc_transform66(rb->frames[ridx], frame, d.cap_id, d.slice_len, use_simd);
                    Desc66 rd = d; rd.slot_idx = ridx;
                    rb->descs[ridx] = rd; resp_tail++; pending_r++;
                }
            }
            local_head++; pending_h++;
            if (pending_h >= batch) { atomic_store_explicit(&ra->head, local_head, memory_order_release); apubs++; pending_h = 0u; }
            if (is_rpc && pending_r >= batch) { atomic_store_explicit(&rb->tail, resp_tail, memory_order_release); apubs++; pending_r = 0u; }
        }
    }
    ca->ipc_xor_64 = ipc_xor; ca->epoch_xor_64 = epoch_xor;
    ca->delivered = delivered; ca->faults = faults; ca->epochs = epochs;
    ca->apubs = apubs; ca->yields = yields;
    return NULL;
}

int gno_v66_run_bench(
    uint32_t mode, uint32_t workload, uint32_t n_msgs, uint32_t seed,
    const GnoV66Config *cfg_in, GnoV66BenchResult *out
) {
    if (!out) return -1;
    GnoV66Config cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        cfg.num_producers = (workload == GNO_V66_WL_MPSC_MESH) ? 4u : 1u;
        cfg.ring_size = 1024u;
        cfg.batch_size = 64u;
        cfg.slice_len = 16u;
        cfg.num_epochs = 8u;
        cfg.yield_after_spins = 256u;
        cfg.use_simd_payload = 1u;
    }
    cfg.ring_size = next_pow2_clamped(cfg.ring_size, 64u, GNO_V66_MAX_RING_SIZE);
    if (cfg.batch_size < 1u) cfg.batch_size = 1u;
    if (cfg.batch_size > 128u) cfg.batch_size = 128u;
    if (cfg.batch_size > cfg.ring_size / 2u) cfg.batch_size = cfg.ring_size / 2u;
    if (cfg.slice_len < 1u) cfg.slice_len = 16u;
    if (cfg.slice_len > GNO_V66_MAX_SLICE_LEN) cfg.slice_len = GNO_V66_MAX_SLICE_LEN;
    if (cfg.num_epochs == 0u) cfg.num_epochs = 8u;

    if (workload == GNO_V66_WL_MPSC_MESH) {
        uint32_t np = (cfg.num_producers < 1u) ? 4u : cfg.num_producers;
        if (np > GNO_V66_MAX_PRODUCERS) np = GNO_V66_MAX_PRODUCERS;
        uint32_t msgs_per_p = n_msgs / np;
        if (msgs_per_p == 0u) msgs_per_p = 1u;
        uint32_t total_msgs = msgs_per_p * np;

        Mq66 *mq = NULL;
        if (mode == GNO_V66_MODE_GNO_SHARDED) {
            if (ensure_spsc66(np) != 0) return -1;
            for (uint32_t p = 0u; p < np; p++) spsc_init66(g_spsc66[p], cfg.ring_size);
        } else if (mode == GNO_V66_MODE_GNO_CAS) {
            if (ensure_cas66() != 0) return -1;
            cas_init66(g_cas66, cfg.ring_size);
        } else {
            mq = (Mq66 *)malloc(sizeof(Mq66));
            if (!mq) return -1;
            mq66_init(mq, cfg.ring_size);
        }

        pthread_t ptids[GNO_V66_MAX_PRODUCERS];
        MpscProdArg66 pargs[GNO_V66_MAX_PRODUCERS];
        memset(pargs, 0, sizeof(pargs));

        double t0 = now_us();
        for (uint32_t p = 0u; p < np; p++) {
            pargs[p].prod_id = p;
            pargs[p].mode = mode;
            pargs[p].workload = workload;
            pargs[p].n_msgs = msgs_per_p;
            pargs[p].seed = seed;
            pargs[p].cfg = cfg;
            pargs[p].spsc = (mode == GNO_V66_MODE_GNO_SHARDED) ? g_spsc66[p] : NULL;
            pargs[p].cas_ring = (mode == GNO_V66_MODE_GNO_CAS) ? g_cas66 : NULL;
            pargs[p].mq = mq;
            pthread_create(&ptids[p], NULL, mpsc_producer_thread66, &pargs[p]);
        }

        /* Service Consumer runs on main thread: maintains per-producer capability revocation tables! */
        uint8_t rev[GNO_V66_MAX_PRODUCERS][GNO_V66_MAX_CAPS];
        uint64_t ep_acc[GNO_V66_MAX_PRODUCERS];
        memset(rev, 0, sizeof(rev));
        memset(ep_acc, 0, sizeof(ep_acc));
        uint64_t ipc_xor = 0ULL, epoch_xor = 0ULL;
        uint64_t delivered = 0ULL, faults = 0ULL, epochs = 0ULL;
        uint64_t cons_apubs = 0ULL, cons_yields = 0ULL;
        uint32_t done_cnt = 0u;
        int use_simd = (mode != GNO_V66_MODE_POSIX_MUTEX && cfg.use_simd_payload) ? 1 : 0;
        uint32_t ya = cfg.yield_after_spins;

        if (mode == GNO_V66_MODE_GNO_SHARDED) {
            uint64_t lhead[GNO_V66_MAX_PRODUCERS];
            uint64_t ctail[GNO_V66_MAX_PRODUCERS];
            uint32_t pend[GNO_V66_MAX_PRODUCERS];
            uint8_t pdone[GNO_V66_MAX_PRODUCERS];
            memset(lhead, 0, sizeof(lhead));
            memset(ctail, 0, sizeof(ctail));
            memset(pend, 0, sizeof(pend));
            memset(pdone, 0, sizeof(pdone));
            uint32_t spin = 0u;

            while (done_cnt < np) {
                int progressed = 0;
                for (uint32_t p = 0u; p < np; p++) {
                    if (pdone[p]) continue;
                    SpscRing66 *r = g_spsc66[p];
                    if (lhead[p] == ctail[p]) {
                        ctail[p] = atomic_load_explicit(&r->tail, memory_order_acquire);
                    }
                    uint32_t drained = 0u;
                    while (lhead[p] < ctail[p] && drained < cfg.batch_size) {
                        uint32_t idx = (uint32_t)(lhead[p] & (uint64_t)r->mask);
                        Desc66 d = r->descs[idx];
                        progressed = 1;
                        drained++;
                        if (d.flags == GNO_D66_DONE) {
                            lhead[p]++;
                            atomic_store_explicit(&r->head, lhead[p], memory_order_release);
                            cons_apubs++; pend[p] = 0u; pdone[p] = 1u; done_cnt++;
                            break;
                        } else if (d.flags == GNO_D66_BARRIER) {
                            epoch_xor ^= splitmix64(ep_acc[p] ^ ((uint64_t)p << 32) ^ (uint64_t)d.epoch_id);
                            ep_acc[p] = 0ULL; epochs++;
                            if (d.revoke_cap > 0u && d.revoke_cap < GNO_V66_MAX_CAPS) rev[p][d.revoke_cap] = 1u;
                            lhead[p]++; pend[p]++;
                        } else {
                            if (d.cap_id >= GNO_V66_MAX_CAPS || rev[p][d.cap_id]) {
                                faults++;
                            } else {
                                uint64_t acc = consume_payload66(r->frames[d.slot_idx], d.cap_id, d.base_key, d.slice_len, use_simd);
                                ipc_xor ^= acc; ep_acc[p] ^= acc; delivered++;
                            }
                            lhead[p]++; pend[p]++;
                        }
                    }
                    if (!pdone[p] && pend[p] > 0u && (pend[p] >= cfg.batch_size || lhead[p] == ctail[p])) {
                        atomic_store_explicit(&r->head, lhead[p], memory_order_release);
                        cons_apubs++; pend[p] = 0u;
                    }
                }
                if (!progressed) hybrid_backoff66(&spin, ya, &cons_yields);
                else spin = 0u;
            }
        } else if (mode == GNO_V66_MODE_GNO_CAS) {
            MpscCasRing66 *r = g_cas66;
            uint64_t dpos = 0ULL;
            uint32_t spin = 0u;
            while (done_cnt < np) {
                CasSlot66 *sl = &r->slots[dpos & (uint64_t)r->mask];
                uint64_t seq = atomic_load_explicit(&sl->seq, memory_order_acquire);
                if ((int64_t)seq - (int64_t)(dpos + 1ULL) != 0) {
                    hybrid_backoff66(&spin, ya, &cons_yields);
                    continue;
                }
                spin = 0u;
                Desc66 d = sl->desc;
                uint32_t p = d.prod_id;
                if (d.flags == GNO_D66_DONE) {
                    done_cnt++;
                } else if (d.flags == GNO_D66_BARRIER) {
                    epoch_xor ^= splitmix64(ep_acc[p] ^ ((uint64_t)p << 32) ^ (uint64_t)d.epoch_id);
                    ep_acc[p] = 0ULL; epochs++;
                    if (d.revoke_cap > 0u && d.revoke_cap < GNO_V66_MAX_CAPS) rev[p][d.revoke_cap] = 1u;
                } else {
                    if (d.cap_id >= GNO_V66_MAX_CAPS || rev[p][d.cap_id]) {
                        faults++;
                    } else {
                        uint64_t acc = consume_payload66(sl->frame, d.cap_id, d.base_key, d.slice_len, use_simd);
                        ipc_xor ^= acc; ep_acc[p] ^= acc; delivered++;
                    }
                }
                atomic_store_explicit(&sl->seq, dpos + (uint64_t)r->ring_size, memory_order_release);
                dpos++;
                cons_apubs++;
            }
        } else {
            while (done_cnt < np) {
                MqItem66 it;
                mq66_pop(mq, &it);
                Desc66 d = it.desc;
                uint32_t p = d.prod_id;
                if (d.flags == GNO_D66_DONE) {
                    done_cnt++;
                } else if (d.flags == GNO_D66_BARRIER) {
                    epoch_xor ^= splitmix64(ep_acc[p] ^ ((uint64_t)p << 32) ^ (uint64_t)d.epoch_id);
                    ep_acc[p] = 0ULL; epochs++;
                    if (d.revoke_cap > 0u && d.revoke_cap < GNO_V66_MAX_CAPS) rev[p][d.revoke_cap] = 1u;
                } else {
                    if (d.cap_id >= GNO_V66_MAX_CAPS || rev[p][d.cap_id]) {
                        faults++;
                    } else {
                        uint64_t acc = consume_payload66(it.copied_payload, d.cap_id, d.base_key, d.slice_len, 0);
                        ipc_xor ^= acc; ep_acc[p] ^= acc; delivered++;
                    }
                    free(it.copied_payload);
                }
            }
        }

        uint64_t tot_copied = 0ULL, tot_apubs = cons_apubs, tot_retries = 0ULL, tot_allocs = 0ULL, tot_yields = cons_yields;
        for (uint32_t p = 0u; p < np; p++) {
            pthread_join(ptids[p], NULL);
            tot_copied += pargs[p].copied_bytes;
            tot_apubs += pargs[p].atomic_pubs;
            tot_retries += pargs[p].cas_retries;
            tot_allocs += pargs[p].allocs;
            tot_yields += pargs[p].yields;
        }
        double t1 = now_us();
        if (mq) { mq66_destroy(mq); free(mq); }

        double wall = t1 - t0;
        uint64_t logical_bytes = (uint64_t)total_msgs * (uint64_t)cfg.slice_len * 8ULL;
        memset(out, 0, sizeof(*out));
        out->mode = mode; out->workload = workload; out->num_producers = np;
        out->ring_size = cfg.ring_size; out->batch_size = cfg.batch_size;
        out->slice_len = cfg.slice_len; out->yield_after_spins = cfg.yield_after_spins;
        out->simd_width_bits = detect_simd_bits66(mode, cfg.use_simd_payload);
        out->elapsed_us = wall;
        out->msgs_per_sec = (wall > 0.0) ? ((double)total_msgs * 1e6 / wall) : 0.0;
        out->effective_gb_per_sec = (wall > 0.0) ? ((double)logical_bytes / (wall * 1e3)) : 0.0;
        out->ipc_xor_64 = ipc_xor; out->epoch_xor_64 = epoch_xor;
        out->msgs_sent = total_msgs; out->msgs_delivered = delivered;
        out->cap_faults = faults; out->epochs_synced = epochs;
        out->payload_copied_bytes = tot_copied; out->atomic_pubs = tot_apubs;
        out->cas_retries = tot_retries; out->hot_alloc_calls = tot_allocs;
        out->yields_issued = tot_yields;
        return 0;
    }

    /* 1P -> 1C (WL_EPOCH_REVOKE / WL_BIDIR_RPC) with Hybrid Spin-Yield Backoff */
    if (ensure_spsc66(2u) != 0) return -1;
    spsc_init66(g_spsc66[0], cfg.ring_size);
    spsc_init66(g_spsc66[1], cfg.ring_size);

    SpscConsArg66 ca;
    memset(&ca, 0, sizeof(ca));
    ca.workload = workload; ca.cfg = cfg;
    ca.ra = g_spsc66[0]; ca.rb = g_spsc66[1];

    pthread_t ctid;
    if (pthread_create(&ctid, NULL, spsc_consumer_thread66, &ca) != 0) return -1;

    int is_rpc = (workload == GNO_V66_WL_BIDIR_RPC) ? 1 : 0;
    int use_simd = (cfg.use_simd_payload != 0u) ? 1 : 0;
    uint32_t ya = cfg.yield_after_spins;
    uint32_t epoch_stride = (n_msgs >= cfg.num_epochs) ? (n_msgs / cfg.num_epochs) : n_msgs;
    if (epoch_stride == 0u) epoch_stride = 1u;
    uint32_t rpc_win = (cfg.batch_size < 16u) ? cfg.batch_size : 16u;
    if (rpc_win < 1u) rpc_win = 1u;

    SpscRing66 *ra = g_spsc66[0];
    SpscRing66 *rb = g_spsc66[1];
    uint64_t rng = splitmix64(((uint64_t)seed << 32) ^ (uint64_t)workload ^ 0x5A5A5A5AULL);
    uint64_t local_tail = 0ULL, cached_head = 0ULL;
    uint64_t resp_head = 0ULL, resp_cached_tail = 0ULL;
    uint32_t pending = 0u, in_flight = 0u, epoch_idx = 0u, spin = 0u;
    uint64_t rpc_xor = 0ULL, prod_apubs = 0ULL, prod_yields = 0ULL;

    double t0 = now_us();
    for (uint32_t i = 0u; i < n_msgs; i++) {
        rng = splitmix64(rng + (uint64_t)i);
        uint32_t base_key = (uint32_t)(rng & 0x0FFFu) + 1u;
        uint32_t cap_id = 2u + (i & 7u);
        uint64_t msg_seed = splitmix64(rng ^ ((uint64_t)base_key << 16));

        while (local_tail - cached_head >= (uint64_t)ra->ring_size) {
            if (pending > 0u) { atomic_store_explicit(&ra->tail, local_tail, memory_order_release); prod_apubs++; pending = 0u; }
            cached_head = atomic_load_explicit(&ra->head, memory_order_acquire);
            if (local_tail - cached_head >= (uint64_t)ra->ring_size) hybrid_backoff66(&spin, ya, &prod_yields);
        }
        spin = 0u;
        uint32_t slot = (uint32_t)(local_tail & (uint64_t)ra->mask);
        fill_payload66(ra->frames[slot], msg_seed, cfg.slice_len, use_simd);
        ra->descs[slot] = (Desc66){ GNO_D66_DATA, 0u, cap_id, base_key, cfg.slice_len, epoch_idx, 0u, slot };
        local_tail++; pending++; in_flight++;

        int hit_epoch = (((i + 1u) % epoch_stride) == 0u && epoch_idx < cfg.num_epochs);
        if (pending >= cfg.batch_size || hit_epoch || (is_rpc && in_flight >= rpc_win)) {
            atomic_store_explicit(&ra->tail, local_tail, memory_order_release);
            prod_apubs++; pending = 0u;
        }
        if (is_rpc && (in_flight >= rpc_win || hit_epoch || i + 1u == n_msgs)) {
            while (in_flight > 0u) {
                while (resp_head == resp_cached_tail) {
                    resp_cached_tail = atomic_load_explicit(&rb->tail, memory_order_acquire);
                    if (resp_head == resp_cached_tail) hybrid_backoff66(&spin, ya, &prod_yields);
                }
                spin = 0u;
                Desc66 rd = rb->descs[resp_head & (uint64_t)rb->mask];
                if (rd.flags == GNO_D66_DATA && rd.slice_len > 0u) {
                    rpc_xor ^= consume_payload66(rb->frames[rd.slot_idx], rd.cap_id, rd.base_key, rd.slice_len, use_simd);
                }
                resp_head++; in_flight--;
            }
            atomic_store_explicit(&rb->head, resp_head, memory_order_release); prod_apubs++;
        }
        if (hit_epoch) {
            while (local_tail - cached_head >= (uint64_t)ra->ring_size) {
                cached_head = atomic_load_explicit(&ra->head, memory_order_acquire);
                if (local_tail - cached_head >= (uint64_t)ra->ring_size) hybrid_backoff66(&spin, ya, &prod_yields);
            }
            spin = 0u;
            uint32_t se = (uint32_t)(local_tail & (uint64_t)ra->mask);
            uint32_t rc = revoke_cap_for_epoch66(workload, epoch_idx, cfg.num_epochs);
            ra->descs[se] = (Desc66){ GNO_D66_BARRIER, 0u, 0u, 0u, 0u, epoch_idx, rc, se };
            local_tail++;
            atomic_store_explicit(&ra->tail, local_tail, memory_order_release); prod_apubs++; pending = 0u;
            if (is_rpc) {
                while (resp_head == resp_cached_tail) {
                    resp_cached_tail = atomic_load_explicit(&rb->tail, memory_order_acquire);
                    if (resp_head == resp_cached_tail) hybrid_backoff66(&spin, ya, &prod_yields);
                }
                spin = 0u; resp_head++;
                atomic_store_explicit(&rb->head, resp_head, memory_order_release); prod_apubs++;
            }
            epoch_idx++;
        }
    }
    while (local_tail - cached_head >= (uint64_t)ra->ring_size) {
        cached_head = atomic_load_explicit(&ra->head, memory_order_acquire);
        if (local_tail - cached_head >= (uint64_t)ra->ring_size) hybrid_backoff66(&spin, ya, &prod_yields);
    }
    uint32_t sd = (uint32_t)(local_tail & (uint64_t)ra->mask);
    ra->descs[sd] = (Desc66){ GNO_D66_DONE, 0u, 0u, 0u, 0u, 0u, 0u, sd };
    atomic_store_explicit(&ra->tail, local_tail + 1ULL, memory_order_release); prod_apubs++;
    if (is_rpc) {
        while (resp_head == resp_cached_tail) {
            resp_cached_tail = atomic_load_explicit(&rb->tail, memory_order_acquire);
            if (resp_head == resp_cached_tail) hybrid_backoff66(&spin, ya, &prod_yields);
        }
        atomic_store_explicit(&rb->head, resp_head + 1ULL, memory_order_release); prod_apubs++;
    }
    pthread_join(ctid, NULL);
    double t1 = now_us();

    double wall = t1 - t0;
    uint64_t logical_bytes = (uint64_t)n_msgs * (uint64_t)cfg.slice_len * 8ULL * (is_rpc ? 2ULL : 1ULL);
    memset(out, 0, sizeof(*out));
    out->mode = mode; out->workload = workload; out->num_producers = 1u;
    out->ring_size = cfg.ring_size; out->batch_size = cfg.batch_size;
    out->slice_len = cfg.slice_len; out->yield_after_spins = cfg.yield_after_spins;
    out->simd_width_bits = detect_simd_bits66(mode, cfg.use_simd_payload);
    out->elapsed_us = wall;
    out->msgs_per_sec = (wall > 0.0) ? ((double)n_msgs * 1e6 / wall) : 0.0;
    out->effective_gb_per_sec = (wall > 0.0) ? ((double)logical_bytes / (wall * 1e3)) : 0.0;
    out->ipc_xor_64 = ca.ipc_xor_64; out->rpc_xor_64 = rpc_xor; out->epoch_xor_64 = ca.epoch_xor_64;
    out->msgs_sent = n_msgs; out->msgs_delivered = ca.delivered;
    out->cap_faults = ca.faults; out->epochs_synced = ca.epochs;
    out->atomic_pubs = prod_apubs + ca.apubs;
    out->yields_issued = prod_yields + ca.yields;
    return 0;
}
