/* GPU-Native OS v6.5 Native C11/AVX-512DQ Cross-Actor IPC Kernel (`GNO-XACTOR-IPC`)
 *
 * Implements three real cross-thread IPC architectures under identical bit-exact
 * 64-bit integer semantics and deterministic in-band epoch capability revocation:
 *   1. `posix_pipe`  : Real Linux `pipe()` syscalls (`write`/`read`) + kernel copies
 *   2. `posix_mutex` : `pthread_mutex_t`/`pthread_cond_t` + `malloc`/`memcpy`/`free`
 *   3. `gno_lf_ring` : 64B-padded C11 `_Atomic` lock-free capability arena ring
 *                      (`0 B` payload copy, `0` hot allocs, `0` syscalls, batched release/acquire)
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v65.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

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

static inline void cpu_relax(int do_pause) {
    if (!do_pause) return;
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#endif
}

static inline uint32_t next_pow2_clamped(uint32_t v, uint32_t lo, uint32_t hi) {
    if (v <= lo) return lo;
    if (v >= hi) return hi;
    uint32_t p = 1u;
    while (p < v && p < hi) p <<= 1u;
    return p;
}

static inline uint32_t detect_simd_bits65(uint32_t mode, uint32_t use_simd) {
    if (mode != GNO_V65_MODE_GNO_LF_RING || !use_simd) return 64u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    return 512u;
#else
    return 64u;
#endif
}

/* Exact 64-bit payload generation: writes `slice_len` words into `dst` */
static inline void fill_payload65(uint64_t *dst, uint64_t msg_seed, uint32_t slice_len, int use_simd) {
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
    for (; j < slice_len; j++) {
        dst[j] = splitmix64(msg_seed + (uint64_t)j);
    }
}

/* Exact 64-bit consumer MAC reduction over `src[0..slice_len-1]` */
static inline uint64_t consume_payload65(const uint64_t *src, uint32_t cap_id, uint32_t base_key, uint32_t slice_len, int use_simd) {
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

/* Exact 64-bit RPC transform: `dst[j] = src[j] * 0x9E3779B97F4A7C15ULL + (j ^ cap_id)` */
static inline void rpc_transform65(uint64_t *dst, const uint64_t *src, uint32_t cap_id, uint32_t slice_len, int use_simd) {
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
    for (; j < slice_len; j++) {
        dst[j] = src[j] * 0x9E3779B97F4A7C15ULL + ((uint64_t)j ^ (uint64_t)cap_id);
    }
}

/* Descriptor flags */
#define GNO_DESC_DATA          0u
#define GNO_DESC_EPOCH_BARRIER 1u
#define GNO_DESC_DONE          2u

typedef struct {
    uint32_t flags;
    uint32_t cap_id;
    uint32_t base_key;
    uint32_t slice_len;
    uint32_t epoch_id;
    uint32_t revoke_cap;   /* non-zero cap_id to revoke on EPOCH_BARRIER */
    uint32_t slot_idx;     /* zero-copy arena frame index (GNO_LF_RING) */
    uint32_t _pad;
} XActorDesc65;

/* ============================================================================
 * 1. Lock-Free 64B-Padded Capability Arena Ring (`GNO-XACTOR-IPC`)
 * ============================================================================ */
typedef struct {
    _Alignas(64) _Atomic uint64_t tail;
    uint8_t _pad0[64 - sizeof(_Atomic uint64_t)];
    _Alignas(64) _Atomic uint64_t head;
    uint8_t _pad1[64 - sizeof(_Atomic uint64_t)];
    uint32_t mask;
    uint32_t ring_size;
    XActorDesc65 descs[GNO_V65_MAX_RING_SIZE];
    _Alignas(64) uint64_t frames[GNO_V65_MAX_RING_SIZE][GNO_V65_MAX_SLICE_LEN];
} LfCapRing65;

static LfCapRing65 *g_lf_ring_a = NULL;
static LfCapRing65 *g_lf_ring_b = NULL;

static int ensure_lf_rings65(void) {
    if (!g_lf_ring_a) {
        void *p = NULL;
        if (posix_memalign(&p, 64, sizeof(LfCapRing65)) != 0 || !p) return -1;
        g_lf_ring_a = (LfCapRing65 *)p;
    }
    if (!g_lf_ring_b) {
        void *p = NULL;
        if (posix_memalign(&p, 64, sizeof(LfCapRing65)) != 0 || !p) return -1;
        g_lf_ring_b = (LfCapRing65 *)p;
    }
    return 0;
}

static void lf_ring_init65(LfCapRing65 *r, uint32_t ring_size) {
    r->ring_size = ring_size;
    r->mask = ring_size - 1u;
    atomic_store_explicit(&r->tail, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&r->head, 0ULL, memory_order_relaxed);
}

/* ============================================================================
 * 2. POSIX Mutex + Malloc Copy Queue Baseline
 * ============================================================================ */
typedef struct {
    XActorDesc65 desc;
    uint64_t *copied_payload;
} MutexItem65;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_not_empty;
    pthread_cond_t cv_not_full;
    uint32_t head;
    uint32_t tail;
    uint32_t count;
    uint32_t cap;
    MutexItem65 items[GNO_V65_MAX_RING_SIZE];
} MutexQueue65;

static void mq_init65(MutexQueue65 *q, uint32_t cap) {
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->cv_not_empty, NULL);
    pthread_cond_init(&q->cv_not_full, NULL);
    q->head = 0u;
    q->tail = 0u;
    q->count = 0u;
    q->cap = cap;
}

static void mq_destroy65(MutexQueue65 *q) {
    pthread_mutex_destroy(&q->mu);
    pthread_cond_destroy(&q->cv_not_empty);
    pthread_cond_destroy(&q->cv_not_full);
}

static void mq_push65(MutexQueue65 *q, const MutexItem65 *it) {
    pthread_mutex_lock(&q->mu);
    while (q->count == q->cap) {
        pthread_cond_wait(&q->cv_not_full, &q->mu);
    }
    q->items[q->tail] = *it;
    q->tail = (q->tail + 1u) % q->cap;
    q->count++;
    pthread_cond_signal(&q->cv_not_empty);
    pthread_mutex_unlock(&q->mu);
}

static void mq_pop65(MutexQueue65 *q, MutexItem65 *out) {
    pthread_mutex_lock(&q->mu);
    while (q->count == 0u) {
        pthread_cond_wait(&q->cv_not_empty, &q->mu);
    }
    *out = q->items[q->head];
    q->head = (q->head + 1u) % q->cap;
    q->count--;
    pthread_cond_signal(&q->cv_not_full);
    pthread_mutex_unlock(&q->mu);
}

/* ============================================================================
 * 3. Real Linux OS `pipe()` Syscall Helpers
 * ============================================================================ */
static int write_all65(int fd, const void *buf, size_t n, uint64_t *syscalls) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = n;
    while (rem > 0u) {
        ssize_t w = write(fd, p, rem);
        if (syscalls) (*syscalls)++;
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += (size_t)w;
        rem -= (size_t)w;
    }
    return 0;
}

static int read_all65(int fd, void *buf, size_t n, uint64_t *syscalls) {
    uint8_t *p = (uint8_t *)buf;
    size_t rem = n;
    while (rem > 0u) {
        ssize_t r = read(fd, p, rem);
        if (syscalls) (*syscalls)++;
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        p += (size_t)r;
        rem -= (size_t)r;
    }
    return 0;
}

/* Deterministic revocation schedule per workload & epoch */
static inline uint32_t revoke_cap_for_epoch65(uint32_t workload, uint32_t epoch_idx, uint32_t num_epochs) {
    if (workload == GNO_V65_WL_SPSC_PIPE || workload == GNO_V65_WL_BIDIR_RPC) {
        if (epoch_idx == (num_epochs / 2u) - 1u) return 3u;
        return 0u;
    }
    /* WL_EPOCH_REVOKE: progressive revocation of caps 3, 5, 7 */
    uint32_t q1 = (num_epochs >= 4u) ? (num_epochs / 4u) - 1u : 0u;
    uint32_t q2 = (num_epochs >= 4u) ? (num_epochs / 2u) - 1u : 1u;
    uint32_t q3 = (num_epochs >= 4u) ? ((3u * num_epochs) / 4u) - 1u : 2u;
    if (epoch_idx == q1) return 3u;
    if (epoch_idx == q2) return 5u;
    if (epoch_idx == q3) return 7u;
    return 0u;
}

typedef struct {
    uint32_t mode;
    uint32_t workload;
    uint32_t n_msgs;
    uint32_t seed;
    GnoV65Config cfg;
    LfCapRing65 *ring_a;
    LfCapRing65 *ring_b;
    MutexQueue65 *mq_a;
    MutexQueue65 *mq_b;
    int pipe_a[2];
    int pipe_b[2];
    /* Consumer outputs */
    uint64_t ipc_xor_64;
    uint64_t epoch_xor_64;
    uint64_t msgs_delivered;
    uint64_t cap_faults;
    uint64_t epochs_synced;
    uint64_t payload_copied_bytes;
    uint64_t syscalls_issued;
    uint64_t atomic_pubs;
    uint64_t hot_alloc_calls;
    uint64_t spin_waits;
} ConsumerArg65;

/* ============================================================================
 * Consumer Thread (Worker 1)
 * ============================================================================ */
static void *consumer_thread65(void *arg) {
    ConsumerArg65 *ca = (ConsumerArg65 *)arg;
    uint8_t cap_revoked[GNO_V65_MAX_CAPS];
    memset(cap_revoked, 0, sizeof(cap_revoked));

    uint64_t ipc_xor = 0ULL;
    uint64_t epoch_xor = 0ULL;
    uint64_t epoch_acc = 0ULL;
    uint64_t delivered = 0ULL;
    uint64_t faults = 0ULL;
    uint64_t epochs = 0ULL;
    uint64_t copied = 0ULL;
    uint64_t syscalls = 0ULL;
    uint64_t apubs = 0ULL;
    uint64_t allocs = 0ULL;
    uint64_t spins = 0ULL;

    int is_rpc = (ca->workload == GNO_V65_WL_BIDIR_RPC) ? 1 : 0;
    int use_simd = (ca->mode == GNO_V65_MODE_GNO_LF_RING && ca->cfg.use_simd_payload) ? 1 : 0;
    uint32_t batch = ca->cfg.batch_size;
    int do_pause = (ca->cfg.spin_pause != 0u) ? 1 : 0;

    if (ca->mode == GNO_V65_MODE_GNO_LF_RING) {
        LfCapRing65 *ra = ca->ring_a;
        LfCapRing65 *rb = ca->ring_b;
        uint64_t local_head = 0ULL;
        uint64_t cached_tail = 0ULL;
        uint32_t pending_head = 0u;

        uint64_t resp_tail = 0ULL;
        uint64_t resp_cached_head = 0ULL;
        uint32_t pending_resp = 0u;

        for (;;) {
            while (local_head == cached_tail) {
                if (pending_head > 0u) {
                    atomic_store_explicit(&ra->head, local_head, memory_order_release);
                    apubs++;
                    pending_head = 0u;
                }
                if (is_rpc && pending_resp > 0u) {
                    atomic_store_explicit(&rb->tail, resp_tail, memory_order_release);
                    apubs++;
                    pending_resp = 0u;
                }
                cached_tail = atomic_load_explicit(&ra->tail, memory_order_acquire);
                if (local_head == cached_tail) {
                    spins++;
                    cpu_relax(do_pause);
                }
            }
            uint32_t idx = (uint32_t)(local_head & (uint64_t)ra->mask);
            XActorDesc65 d = ra->descs[idx];

            if (d.flags == GNO_DESC_DONE) {
                local_head++;
                atomic_store_explicit(&ra->head, local_head, memory_order_release);
                apubs++;
                if (is_rpc) {
                    while (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) {
                        resp_cached_head = atomic_load_explicit(&rb->head, memory_order_acquire);
                        spins++;
                        cpu_relax(do_pause);
                    }
                    uint32_t ridx = (uint32_t)(resp_tail & (uint64_t)rb->mask);
                    rb->descs[ridx] = d;
                    resp_tail++;
                    atomic_store_explicit(&rb->tail, resp_tail, memory_order_release);
                    apubs++;
                }
                break;
            } else if (d.flags == GNO_DESC_EPOCH_BARRIER) {
                epoch_xor ^= splitmix64(epoch_acc ^ (uint64_t)d.epoch_id);
                epoch_acc = 0ULL;
                epochs++;
                if (d.revoke_cap > 0u && d.revoke_cap < GNO_V65_MAX_CAPS) {
                    cap_revoked[d.revoke_cap] = 1u;
                }
                local_head++;
                pending_head++;
                if (is_rpc) {
                    while (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) {
                        resp_cached_head = atomic_load_explicit(&rb->head, memory_order_acquire);
                        spins++;
                        cpu_relax(do_pause);
                    }
                    uint32_t ridx = (uint32_t)(resp_tail & (uint64_t)rb->mask);
                    rb->descs[ridx] = d;
                    resp_tail++;
                    atomic_store_explicit(&rb->tail, resp_tail, memory_order_release);
                    apubs++;
                    pending_resp = 0u;
                }
                atomic_store_explicit(&ra->head, local_head, memory_order_release);
                apubs++;
                pending_head = 0u;
            } else {
                const uint64_t *frame = ra->frames[d.slot_idx];
                if (d.cap_id >= GNO_V65_MAX_CAPS || cap_revoked[d.cap_id]) {
                    faults++;
                    if (is_rpc) {
                        while (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) {
                            resp_cached_head = atomic_load_explicit(&rb->head, memory_order_acquire);
                            spins++;
                            cpu_relax(do_pause);
                        }
                        uint32_t ridx = (uint32_t)(resp_tail & (uint64_t)rb->mask);
                        XActorDesc65 rd = d;
                        rd.slot_idx = ridx;
                        rd.slice_len = 0u; /* faulted RPC response */
                        rb->descs[ridx] = rd;
                        resp_tail++;
                        pending_resp++;
                    }
                } else {
                    uint64_t acc = consume_payload65(frame, d.cap_id, d.base_key, d.slice_len, use_simd);
                    ipc_xor ^= acc;
                    epoch_acc ^= acc;
                    delivered++;
                    if (is_rpc) {
                        while (resp_tail - resp_cached_head >= (uint64_t)rb->ring_size) {
                            resp_cached_head = atomic_load_explicit(&rb->head, memory_order_acquire);
                            spins++;
                            cpu_relax(do_pause);
                        }
                        uint32_t ridx = (uint32_t)(resp_tail & (uint64_t)rb->mask);
                        rpc_transform65(rb->frames[ridx], frame, d.cap_id, d.slice_len, use_simd);
                        XActorDesc65 rd = d;
                        rd.slot_idx = ridx;
                        rb->descs[ridx] = rd;
                        resp_tail++;
                        pending_resp++;
                    }
                }
                local_head++;
                pending_head++;
                if (pending_head >= batch) {
                    atomic_store_explicit(&ra->head, local_head, memory_order_release);
                    apubs++;
                    pending_head = 0u;
                }
                if (is_rpc && pending_resp >= batch) {
                    atomic_store_explicit(&rb->tail, resp_tail, memory_order_release);
                    apubs++;
                    pending_resp = 0u;
                }
            }
        }
    } else if (ca->mode == GNO_V65_MODE_POSIX_MUTEX) {
        for (;;) {
            MutexItem65 it;
            mq_pop65(ca->mq_a, &it);
            XActorDesc65 d = it.desc;
            if (d.flags == GNO_DESC_DONE) {
                if (is_rpc) {
                    MutexItem65 rit = { d, NULL };
                    mq_push65(ca->mq_b, &rit);
                }
                break;
            } else if (d.flags == GNO_DESC_EPOCH_BARRIER) {
                epoch_xor ^= splitmix64(epoch_acc ^ (uint64_t)d.epoch_id);
                epoch_acc = 0ULL;
                epochs++;
                if (d.revoke_cap > 0u && d.revoke_cap < GNO_V65_MAX_CAPS) {
                    cap_revoked[d.revoke_cap] = 1u;
                }
                if (is_rpc) {
                    MutexItem65 rit = { d, NULL };
                    mq_push65(ca->mq_b, &rit);
                }
            } else {
                if (d.cap_id >= GNO_V65_MAX_CAPS || cap_revoked[d.cap_id]) {
                    faults++;
                    if (is_rpc) {
                        XActorDesc65 rd = d;
                        rd.slice_len = 0u;
                        MutexItem65 rit = { rd, NULL };
                        mq_push65(ca->mq_b, &rit);
                    }
                } else {
                    uint64_t acc = consume_payload65(it.copied_payload, d.cap_id, d.base_key, d.slice_len, 0);
                    ipc_xor ^= acc;
                    epoch_acc ^= acc;
                    delivered++;
                    if (is_rpc) {
                        uint64_t *rbuf = (uint64_t *)malloc((size_t)d.slice_len * sizeof(uint64_t));
                        allocs++;
                        rpc_transform65(rbuf, it.copied_payload, d.cap_id, d.slice_len, 0);
                        copied += (uint64_t)d.slice_len * 8ULL;
                        MutexItem65 rit = { d, rbuf };
                        mq_push65(ca->mq_b, &rit);
                    }
                }
                free(it.copied_payload);
            }
        }
    } else {
        /* GNO_V65_MODE_POSIX_PIPE: real Linux OS pipe() read/write syscalls */
        uint64_t tmp_in[GNO_V65_MAX_SLICE_LEN];
        uint64_t tmp_out[GNO_V65_MAX_SLICE_LEN];
        for (;;) {
            XActorDesc65 d;
            if (read_all65(ca->pipe_a[0], &d, sizeof(d), &syscalls) != 0) break;
            if (d.flags == GNO_DESC_DONE) {
                if (is_rpc) write_all65(ca->pipe_b[1], &d, sizeof(d), &syscalls);
                break;
            } else if (d.flags == GNO_DESC_EPOCH_BARRIER) {
                epoch_xor ^= splitmix64(epoch_acc ^ (uint64_t)d.epoch_id);
                epoch_acc = 0ULL;
                epochs++;
                if (d.revoke_cap > 0u && d.revoke_cap < GNO_V65_MAX_CAPS) {
                    cap_revoked[d.revoke_cap] = 1u;
                }
                if (is_rpc) write_all65(ca->pipe_b[1], &d, sizeof(d), &syscalls);
            } else {
                size_t pbytes = (size_t)d.slice_len * sizeof(uint64_t);
                if (read_all65(ca->pipe_a[0], tmp_in, pbytes, &syscalls) != 0) break;
                copied += (uint64_t)pbytes;
                if (d.cap_id >= GNO_V65_MAX_CAPS || cap_revoked[d.cap_id]) {
                    faults++;
                    if (is_rpc) {
                        XActorDesc65 rd = d;
                        rd.slice_len = 0u;
                        write_all65(ca->pipe_b[1], &rd, sizeof(rd), &syscalls);
                    }
                } else {
                    uint64_t acc = consume_payload65(tmp_in, d.cap_id, d.base_key, d.slice_len, 0);
                    ipc_xor ^= acc;
                    epoch_acc ^= acc;
                    delivered++;
                    if (is_rpc) {
                        rpc_transform65(tmp_out, tmp_in, d.cap_id, d.slice_len, 0);
                        write_all65(ca->pipe_b[1], &d, sizeof(d), &syscalls);
                        write_all65(ca->pipe_b[1], tmp_out, pbytes, &syscalls);
                        copied += (uint64_t)pbytes;
                    }
                }
            }
        }
    }

    ca->ipc_xor_64 = ipc_xor;
    ca->epoch_xor_64 = epoch_xor;
    ca->msgs_delivered = delivered;
    ca->cap_faults = faults;
    ca->epochs_synced = epochs;
    ca->payload_copied_bytes = copied;
    ca->syscalls_issued = syscalls;
    ca->atomic_pubs = apubs;
    ca->hot_alloc_calls = allocs;
    ca->spin_waits = spins;
    return NULL;
}

/* ============================================================================
 * Main Benchmark Entrypoint (Producer on Worker 0, Consumer on Worker 1)
 * ============================================================================ */
int gno_v65_run_bench(
    uint32_t mode, uint32_t workload, uint32_t n_msgs, uint32_t seed,
    const GnoV65Config *cfg_in, GnoV65BenchResult *out
) {
    if (!out) return -1;
    GnoV65Config cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        cfg.ring_size = 1024u;
        cfg.batch_size = 16u;
        cfg.slice_len = 16u;
        cfg.num_epochs = 8u;
        cfg.spin_pause = 1u;
        cfg.use_simd_payload = 1u;
    }
    cfg.ring_size = next_pow2_clamped(cfg.ring_size, 64u, GNO_V65_MAX_RING_SIZE);
    if (cfg.batch_size < 1u) cfg.batch_size = 1u;
    if (cfg.batch_size > 128u) cfg.batch_size = 128u;
    if (cfg.batch_size > cfg.ring_size / 2u) cfg.batch_size = cfg.ring_size / 2u;
    if (cfg.slice_len < 1u) cfg.slice_len = 16u;
    if (cfg.slice_len > GNO_V65_MAX_SLICE_LEN) cfg.slice_len = GNO_V65_MAX_SLICE_LEN;
    if (cfg.num_epochs == 0u) cfg.num_epochs = 8u;

    if (mode == GNO_V65_MODE_GNO_LF_RING) {
        if (ensure_lf_rings65() != 0) return -1;
        lf_ring_init65(g_lf_ring_a, cfg.ring_size);
        lf_ring_init65(g_lf_ring_b, cfg.ring_size);
    }

    MutexQueue65 *mq_a = NULL;
    MutexQueue65 *mq_b = NULL;
    if (mode == GNO_V65_MODE_POSIX_MUTEX) {
        mq_a = (MutexQueue65 *)malloc(sizeof(MutexQueue65));
        mq_b = (MutexQueue65 *)malloc(sizeof(MutexQueue65));
        if (!mq_a || !mq_b) { free(mq_a); free(mq_b); return -1; }
        mq_init65(mq_a, cfg.ring_size);
        mq_init65(mq_b, cfg.ring_size);
    }

    ConsumerArg65 ca;
    memset(&ca, 0, sizeof(ca));
    ca.mode = mode;
    ca.workload = workload;
    ca.n_msgs = n_msgs;
    ca.seed = seed;
    ca.cfg = cfg;
    ca.ring_a = g_lf_ring_a;
    ca.ring_b = g_lf_ring_b;
    ca.mq_a = mq_a;
    ca.mq_b = mq_b;
    ca.pipe_a[0] = ca.pipe_a[1] = -1;
    ca.pipe_b[0] = ca.pipe_b[1] = -1;

    if (mode == GNO_V65_MODE_POSIX_PIPE) {
        if (pipe(ca.pipe_a) != 0) return -1;
        if (workload == GNO_V65_WL_BIDIR_RPC) {
            if (pipe(ca.pipe_b) != 0) {
                close(ca.pipe_a[0]); close(ca.pipe_a[1]);
                return -1;
            }
        }
    }

    pthread_t ctid;
    if (pthread_create(&ctid, NULL, consumer_thread65, &ca) != 0) {
        if (ca.pipe_a[0] >= 0) { close(ca.pipe_a[0]); close(ca.pipe_a[1]); }
        if (ca.pipe_b[0] >= 0) { close(ca.pipe_b[0]); close(ca.pipe_b[1]); }
        if (mq_a) { mq_destroy65(mq_a); free(mq_a); }
        if (mq_b) { mq_destroy65(mq_b); free(mq_b); }
        return -1;
    }

    int is_rpc = (workload == GNO_V65_WL_BIDIR_RPC) ? 1 : 0;
    int use_simd = (mode == GNO_V65_MODE_GNO_LF_RING && cfg.use_simd_payload) ? 1 : 0;
    int do_pause = (cfg.spin_pause != 0u) ? 1 : 0;
    uint32_t epoch_stride = (n_msgs >= cfg.num_epochs) ? (n_msgs / cfg.num_epochs) : n_msgs;
    if (epoch_stride == 0u) epoch_stride = 1u;
    uint32_t rpc_win = (cfg.batch_size < 16u) ? cfg.batch_size : 16u;
    if (rpc_win < 1u) rpc_win = 1u;

    uint64_t rng = splitmix64(((uint64_t)seed << 32) ^ (uint64_t)workload ^ 0x5A5A5A5AULL);
    uint64_t rpc_xor = 0ULL;
    uint64_t prod_copied = 0ULL;
    uint64_t prod_syscalls = 0ULL;
    uint64_t prod_apubs = 0ULL;
    uint64_t prod_allocs = 0ULL;
    uint64_t prod_spins = 0ULL;

    double t0 = now_us();

    if (mode == GNO_V65_MODE_GNO_LF_RING) {
        LfCapRing65 *ra = g_lf_ring_a;
        LfCapRing65 *rb = g_lf_ring_b;
        uint64_t local_tail = 0ULL;
        uint64_t cached_head = 0ULL;
        uint32_t pending = 0u;

        uint64_t resp_head = 0ULL;
        uint64_t resp_cached_tail = 0ULL;
        uint32_t in_flight = 0u;
        uint32_t epoch_idx = 0u;

        for (uint32_t i = 0u; i < n_msgs; i++) {
            rng = splitmix64(rng + (uint64_t)i);
            uint32_t base_key = (uint32_t)(rng & 0x0FFFu) + 1u;
            uint32_t cap_id = 2u + (i & 7u);
            uint64_t msg_seed = splitmix64(rng ^ ((uint64_t)base_key << 16));

            while (local_tail - cached_head >= (uint64_t)ra->ring_size) {
                if (pending > 0u) {
                    atomic_store_explicit(&ra->tail, local_tail, memory_order_release);
                    prod_apubs++;
                    pending = 0u;
                }
                cached_head = atomic_load_explicit(&ra->head, memory_order_acquire);
                if (local_tail - cached_head >= (uint64_t)ra->ring_size) {
                    prod_spins++;
                    cpu_relax(do_pause);
                }
            }

            uint32_t slot = (uint32_t)(local_tail & (uint64_t)ra->mask);
            fill_payload65(ra->frames[slot], msg_seed, cfg.slice_len, use_simd);
            ra->descs[slot].flags = GNO_DESC_DATA;
            ra->descs[slot].cap_id = cap_id;
            ra->descs[slot].base_key = base_key;
            ra->descs[slot].slice_len = cfg.slice_len;
            ra->descs[slot].epoch_id = epoch_idx;
            ra->descs[slot].revoke_cap = 0u;
            ra->descs[slot].slot_idx = slot;
            local_tail++;
            pending++;
            in_flight++;

            int hit_epoch = (((i + 1u) % epoch_stride) == 0u && epoch_idx < cfg.num_epochs);
            if (pending >= cfg.batch_size || hit_epoch || (is_rpc && in_flight >= rpc_win)) {
                atomic_store_explicit(&ra->tail, local_tail, memory_order_release);
                prod_apubs++;
                pending = 0u;
            }

            if (is_rpc && (in_flight >= rpc_win || hit_epoch || i + 1u == n_msgs)) {
                while (in_flight > 0u) {
                    while (resp_head == resp_cached_tail) {
                        resp_cached_tail = atomic_load_explicit(&rb->tail, memory_order_acquire);
                        if (resp_head == resp_cached_tail) {
                            prod_spins++;
                            cpu_relax(do_pause);
                        }
                    }
                    uint32_t ridx = (uint32_t)(resp_head & (uint64_t)rb->mask);
                    XActorDesc65 rd = rb->descs[ridx];
                    if (rd.flags == GNO_DESC_DATA && rd.slice_len > 0u) {
                        rpc_xor ^= consume_payload65(rb->frames[rd.slot_idx], rd.cap_id, rd.base_key, rd.slice_len, use_simd);
                    }
                    resp_head++;
                    in_flight--;
                }
                atomic_store_explicit(&rb->head, resp_head, memory_order_release);
                prod_apubs++;
            }

            if (hit_epoch) {
                while (local_tail - cached_head >= (uint64_t)ra->ring_size) {
                    cached_head = atomic_load_explicit(&ra->head, memory_order_acquire);
                    prod_spins++;
                    cpu_relax(do_pause);
                }
                uint32_t slot_e = (uint32_t)(local_tail & (uint64_t)ra->mask);
                ra->descs[slot_e].flags = GNO_DESC_EPOCH_BARRIER;
                ra->descs[slot_e].cap_id = 0u;
                ra->descs[slot_e].base_key = 0u;
                ra->descs[slot_e].slice_len = 0u;
                ra->descs[slot_e].epoch_id = epoch_idx;
                ra->descs[slot_e].revoke_cap = revoke_cap_for_epoch65(workload, epoch_idx, cfg.num_epochs);
                ra->descs[slot_e].slot_idx = slot_e;
                local_tail++;
                atomic_store_explicit(&ra->tail, local_tail, memory_order_release);
                prod_apubs++;
                pending = 0u;
                if (is_rpc) {
                    while (resp_head == resp_cached_tail) {
                        resp_cached_tail = atomic_load_explicit(&rb->tail, memory_order_acquire);
                        if (resp_head == resp_cached_tail) { prod_spins++; cpu_relax(do_pause); }
                    }
                    resp_head++;
                    atomic_store_explicit(&rb->head, resp_head, memory_order_release);
                    prod_apubs++;
                }
                epoch_idx++;
            }
        }
        /* Send DONE sentinel */
        while (local_tail - cached_head >= (uint64_t)ra->ring_size) {
            cached_head = atomic_load_explicit(&ra->head, memory_order_acquire);
            prod_spins++;
            cpu_relax(do_pause);
        }
        uint32_t slot_d = (uint32_t)(local_tail & (uint64_t)ra->mask);
        memset(&ra->descs[slot_d], 0, sizeof(XActorDesc65));
        ra->descs[slot_d].flags = GNO_DESC_DONE;
        local_tail++;
        atomic_store_explicit(&ra->tail, local_tail, memory_order_release);
        prod_apubs++;
        if (is_rpc) {
            while (resp_head == resp_cached_tail) {
                resp_cached_tail = atomic_load_explicit(&rb->tail, memory_order_acquire);
                if (resp_head == resp_cached_tail) { prod_spins++; cpu_relax(do_pause); }
            }
            resp_head++;
            atomic_store_explicit(&rb->head, resp_head, memory_order_release);
            prod_apubs++;
        }
    } else if (mode == GNO_V65_MODE_POSIX_MUTEX) {
        uint64_t tmp_local[GNO_V65_MAX_SLICE_LEN];
        uint32_t in_flight = 0u;
        uint32_t epoch_idx = 0u;
        for (uint32_t i = 0u; i < n_msgs; i++) {
            rng = splitmix64(rng + (uint64_t)i);
            uint32_t base_key = (uint32_t)(rng & 0x0FFFu) + 1u;
            uint32_t cap_id = 2u + (i & 7u);
            uint64_t msg_seed = splitmix64(rng ^ ((uint64_t)base_key << 16));
            fill_payload65(tmp_local, msg_seed, cfg.slice_len, 0);

            size_t pbytes = (size_t)cfg.slice_len * sizeof(uint64_t);
            uint64_t *cbuf = (uint64_t *)malloc(pbytes);
            prod_allocs++;
            memcpy(cbuf, tmp_local, pbytes);
            prod_copied += (uint64_t)pbytes;

            MutexItem65 it;
            memset(&it, 0, sizeof(it));
            it.desc.flags = GNO_DESC_DATA;
            it.desc.cap_id = cap_id;
            it.desc.base_key = base_key;
            it.desc.slice_len = cfg.slice_len;
            it.desc.epoch_id = epoch_idx;
            it.copied_payload = cbuf;
            mq_push65(mq_a, &it);
            in_flight++;

            int hit_epoch = (((i + 1u) % epoch_stride) == 0u && epoch_idx < cfg.num_epochs);
            if (is_rpc && (in_flight >= rpc_win || hit_epoch || i + 1u == n_msgs)) {
                while (in_flight > 0u) {
                    MutexItem65 rit;
                    mq_pop65(mq_b, &rit);
                    if (rit.desc.flags == GNO_DESC_DATA && rit.desc.slice_len > 0u && rit.copied_payload) {
                        rpc_xor ^= consume_payload65(rit.copied_payload, rit.desc.cap_id, rit.desc.base_key, rit.desc.slice_len, 0);
                    }
                    free(rit.copied_payload);
                    in_flight--;
                }
            }
            if (hit_epoch) {
                MutexItem65 eit;
                memset(&eit, 0, sizeof(eit));
                eit.desc.flags = GNO_DESC_EPOCH_BARRIER;
                eit.desc.epoch_id = epoch_idx;
                eit.desc.revoke_cap = revoke_cap_for_epoch65(workload, epoch_idx, cfg.num_epochs);
                mq_push65(mq_a, &eit);
                if (is_rpc) {
                    MutexItem65 rit;
                    mq_pop65(mq_b, &rit);
                }
                epoch_idx++;
            }
        }
        MutexItem65 dit;
        memset(&dit, 0, sizeof(dit));
        dit.desc.flags = GNO_DESC_DONE;
        mq_push65(mq_a, &dit);
        if (is_rpc) {
            MutexItem65 rit;
            mq_pop65(mq_b, &rit);
        }
    } else {
        /* GNO_V65_MODE_POSIX_PIPE: real Linux pipe() syscalls */
        uint64_t tmp_out[GNO_V65_MAX_SLICE_LEN];
        uint64_t tmp_in[GNO_V65_MAX_SLICE_LEN];
        uint32_t in_flight = 0u;
        uint32_t epoch_idx = 0u;
        size_t pbytes = (size_t)cfg.slice_len * sizeof(uint64_t);

        for (uint32_t i = 0u; i < n_msgs; i++) {
            rng = splitmix64(rng + (uint64_t)i);
            uint32_t base_key = (uint32_t)(rng & 0x0FFFu) + 1u;
            uint32_t cap_id = 2u + (i & 7u);
            uint64_t msg_seed = splitmix64(rng ^ ((uint64_t)base_key << 16));
            fill_payload65(tmp_out, msg_seed, cfg.slice_len, 0);

            XActorDesc65 d;
            memset(&d, 0, sizeof(d));
            d.flags = GNO_DESC_DATA;
            d.cap_id = cap_id;
            d.base_key = base_key;
            d.slice_len = cfg.slice_len;
            d.epoch_id = epoch_idx;
            write_all65(ca.pipe_a[1], &d, sizeof(d), &prod_syscalls);
            write_all65(ca.pipe_a[1], tmp_out, pbytes, &prod_syscalls);
            prod_copied += (uint64_t)pbytes;
            in_flight++;

            int hit_epoch = (((i + 1u) % epoch_stride) == 0u && epoch_idx < cfg.num_epochs);
            if (is_rpc && (in_flight >= rpc_win || hit_epoch || i + 1u == n_msgs)) {
                while (in_flight > 0u) {
                    XActorDesc65 rd;
                    if (read_all65(ca.pipe_b[0], &rd, sizeof(rd), &prod_syscalls) != 0) break;
                    if (rd.flags == GNO_DESC_DATA && rd.slice_len > 0u) {
                        size_t rb = (size_t)rd.slice_len * sizeof(uint64_t);
                        read_all65(ca.pipe_b[0], tmp_in, rb, &prod_syscalls);
                        prod_copied += (uint64_t)rb;
                        rpc_xor ^= consume_payload65(tmp_in, rd.cap_id, rd.base_key, rd.slice_len, 0);
                    }
                    in_flight--;
                }
            }
            if (hit_epoch) {
                XActorDesc65 ed;
                memset(&ed, 0, sizeof(ed));
                ed.flags = GNO_DESC_EPOCH_BARRIER;
                ed.epoch_id = epoch_idx;
                ed.revoke_cap = revoke_cap_for_epoch65(workload, epoch_idx, cfg.num_epochs);
                write_all65(ca.pipe_a[1], &ed, sizeof(ed), &prod_syscalls);
                if (is_rpc) {
                    XActorDesc65 rd;
                    read_all65(ca.pipe_b[0], &rd, sizeof(rd), &prod_syscalls);
                }
                epoch_idx++;
            }
        }
        XActorDesc65 dd;
        memset(&dd, 0, sizeof(dd));
        dd.flags = GNO_DESC_DONE;
        write_all65(ca.pipe_a[1], &dd, sizeof(dd), &prod_syscalls);
        if (is_rpc) {
            XActorDesc65 rd;
            read_all65(ca.pipe_b[0], &rd, sizeof(rd), &prod_syscalls);
        }
    }

    pthread_join(ctid, NULL);
    double t1 = now_us();

    if (ca.pipe_a[0] >= 0) { close(ca.pipe_a[0]); close(ca.pipe_a[1]); }
    if (ca.pipe_b[0] >= 0) { close(ca.pipe_b[0]); close(ca.pipe_b[1]); }
    if (mq_a) { mq_destroy65(mq_a); free(mq_a); }
    if (mq_b) { mq_destroy65(mq_b); free(mq_b); }

    double wall = t1 - t0;
    uint64_t logical_bytes = (uint64_t)n_msgs * (uint64_t)cfg.slice_len * 8ULL * (is_rpc ? 2ULL : 1ULL);

    memset(out, 0, sizeof(*out));
    out->mode = mode;
    out->workload = workload;
    out->ring_size = cfg.ring_size;
    out->batch_size = cfg.batch_size;
    out->slice_len = cfg.slice_len;
    out->simd_width_bits = detect_simd_bits65(mode, cfg.use_simd_payload);
    out->elapsed_us = wall;
    out->msgs_per_sec = (wall > 0.0) ? ((double)n_msgs * 1e6 / wall) : 0.0;
    out->effective_gb_per_sec = (wall > 0.0) ? ((double)logical_bytes / (wall * 1e3)) : 0.0;
    out->ipc_xor_64 = ca.ipc_xor_64;
    out->rpc_xor_64 = rpc_xor;
    out->epoch_xor_64 = ca.epoch_xor_64;
    out->msgs_sent = n_msgs;
    out->msgs_delivered = ca.msgs_delivered;
    out->cap_faults = ca.cap_faults;
    out->epochs_synced = ca.epochs_synced;
    out->payload_copied_bytes = prod_copied + ca.payload_copied_bytes;
    out->syscalls_issued = prod_syscalls + ca.syscalls_issued;
    out->atomic_pubs = prod_apubs + ca.atomic_pubs;
    out->hot_alloc_calls = prod_allocs + ca.hot_alloc_calls;
    out->spin_waits = prod_spins + ca.spin_waits;
    return 0;
}
