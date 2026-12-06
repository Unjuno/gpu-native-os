/* GPU-Native OS v6.7 Native C11/AVX-512DQ Unified End-to-End Microkernel
 * (`GNO-MICROKERNEL-E2E`)
 *
 * Integrates:
 *   - 3 concurrent Client Actor threads -> 1 Unified Kernel Service Router thread
 *   - Sharded 64B-padded lock-free MPSC capability arena mesh (`0 B` IPC copy, `0` allocs)
 *   - Hybrid spin-then-yield P99 tail control (`yield_after_spins = 256`)
 *   - AVX-512 16-way `KeyBlock16` transactional KV with O(1) slot-direct undo
 *   - AVX-512DQ 8-wide exact 64-bit `TENSOR_MAC` + direct 64x64 Framebuffer blit
 *   - O(K_dirty) 1-bit dirty bitmap epoch snapshots + O(1) slot-direct reverse recovery
 *   - Real POSIX multi-threaded microkernel baseline (`pthread_mutex` + `malloc`/`memcpy`
 *     IPC + full-table CRIU snapshot) under 100% bit-exact 64-bit semantics.
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v67.h"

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

static inline void hybrid_backoff67(uint32_t *spin, uint32_t ya, uint64_t *yields) {
    (*spin)++;
    if (ya > 0u && (*spin) >= ya) {
        *spin = 0u;
        if (yields) (*yields)++;
        sched_yield();
    } else {
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#endif
    }
}

/* Service Request Types */
#define GNO_SVC_TX_KV    0u
#define GNO_SVC_FB_BLIT  1u
#define GNO_SVC_TENSOR   2u
#define GNO_SVC_BARRIER  3u
#define GNO_SVC_DONE     4u

typedef struct {
    uint32_t svc_type;
    uint32_t client_id;
    uint32_t cap_id;
    uint32_t param0;      /* TX: abort_flag | FB: base_pix | TENSOR: base_idx | BARRIER: epoch_id */
    uint32_t param1;      /* BARRIER: revoke_cap | TENSOR: bias_lo */
    uint32_t slot_idx;
} SvcDesc67;

/* ============================================================================
 * Unified Kernel Service State Slab (KV + FB + Tensor + Undo + Epoch Snapshot)
 * ============================================================================ */
typedef struct __attribute__((aligned(64))) {
    uint32_t keys[GNO_V67_BUCKET_WAYS];
} KeyBlock67;

typedef struct __attribute__((aligned(64))) {
    uint64_t vals[GNO_V67_BUCKET_WAYS];
} ValBlock67;

typedef struct {
    uint32_t flat_slot;
    uint32_t old_key;
    uint64_t old_val;
    uint8_t  old_dirty;
    uint8_t  existed;
} Undo67;

typedef struct {
    uint32_t key;
    uint32_t flat_slot;
    uint64_t val;
} Ckpt67;

#define GNO_V67_BM_WORDS  (GNO_V67_MAX_SLOTS / 64u)
#define GNO_V67_CKPT_CAP  (GNO_V67_MAX_SLOTS * 4u)

typedef struct {
    KeyBlock67 kblocks[GNO_V67_BUCKETS];
    ValBlock67 vblocks[GNO_V67_BUCKETS];
    uint64_t   dirty_bm[GNO_V67_BM_WORDS];
    uint32_t   fb[GNO_V67_FB_PIXELS];
    uint64_t   tensor_w[GNO_V67_TENSOR_LEN];
    Ckpt67     ckpt_slab[GNO_V67_CKPT_CAP];
    KeyBlock67 rec_keys[GNO_V67_BUCKETS];
    ValBlock67 rec_vals[GNO_V67_BUCKETS];
} KernelSlab67;

static KernelSlab67 *g_kslab67 = NULL;

/* ============================================================================
 * Sharded 64B-Padded Lock-Free SPSC Channel (1 per client -> service router)
 * ============================================================================ */
typedef struct {
    _Alignas(64) _Atomic uint64_t tail;
    uint8_t _p0[64 - sizeof(_Atomic uint64_t)];
    _Alignas(64) _Atomic uint64_t head;
    uint8_t _p1[64 - sizeof(_Atomic uint64_t)];
    SvcDesc67 descs[GNO_V67_RING_SIZE];
    _Alignas(64) uint64_t frames[GNO_V67_RING_SIZE][GNO_V67_SLICE_WORDS];
} SvcRing67;

static SvcRing67 *g_rings67[GNO_V67_NUM_CLIENTS] = { NULL, NULL, NULL };

static int ensure_resources67(void) {
    if (!g_kslab67) {
        void *p = NULL;
        if (posix_memalign(&p, 64, sizeof(KernelSlab67)) != 0 || !p) return -1;
        g_kslab67 = (KernelSlab67 *)p;
    }
    for (uint32_t c = 0u; c < GNO_V67_NUM_CLIENTS; c++) {
        if (!g_rings67[c]) {
            void *p = NULL;
            if (posix_memalign(&p, 64, sizeof(SvcRing67)) != 0 || !p) return -1;
            g_rings67[c] = (SvcRing67 *)p;
        }
    }
    return 0;
}

/* ============================================================================
 * POSIX Mutex + Malloc Copy Queue Baseline
 * ============================================================================ */
typedef struct {
    SvcDesc67 desc;
    uint64_t *copied_buf;
} PosixItem67;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_ne;
    pthread_cond_t cv_nf;
    uint32_t head, tail, count;
    PosixItem67 items[GNO_V67_RING_SIZE];
} PosixMq67;

static void pmq_init67(PosixMq67 *q) {
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->cv_ne, NULL);
    pthread_cond_init(&q->cv_nf, NULL);
    q->head = q->tail = q->count = 0u;
}

static void pmq_destroy67(PosixMq67 *q) {
    pthread_mutex_destroy(&q->mu);
    pthread_cond_destroy(&q->cv_ne);
    pthread_cond_destroy(&q->cv_nf);
}

static void pmq_push67(PosixMq67 *q, const PosixItem67 *it) {
    pthread_mutex_lock(&q->mu);
    while (q->count == GNO_V67_RING_SIZE) pthread_cond_wait(&q->cv_nf, &q->mu);
    q->items[q->tail] = *it;
    q->tail = (q->tail + 1u) & (GNO_V67_RING_SIZE - 1u);
    q->count++;
    pthread_cond_signal(&q->cv_ne);
    pthread_mutex_unlock(&q->mu);
}

static void pmq_pop67(PosixMq67 *q, PosixItem67 *out) {
    pthread_mutex_lock(&q->mu);
    while (q->count == 0u) pthread_cond_wait(&q->cv_ne, &q->mu);
    *out = q->items[q->head];
    q->head = (q->head + 1u) & (GNO_V67_RING_SIZE - 1u);
    q->count--;
    pthread_cond_signal(&q->cv_nf);
    pthread_mutex_unlock(&q->mu);
}

/* ============================================================================
 * KV Probe/Put + Tensor MAC + Payload Fill Helpers
 * ============================================================================ */
static inline int probe_bucket67(const KeyBlock67 *kb, uint32_t key, int *out_empty, int use_simd) {
#if defined(__AVX512F__)
    if (use_simd) {
        __m512i kv = _mm512_load_si512((const void *)kb->keys);
        __mmask16 hm = _mm512_cmpeq_epi32_mask(kv, _mm512_set1_epi32((int)key));
        if (hm != 0) return __builtin_ctz((unsigned int)hm);
        if (out_empty) {
            __mmask16 em = _mm512_cmpeq_epi32_mask(kv, _mm512_setzero_si512());
            *out_empty = (em != 0) ? __builtin_ctz((unsigned int)em) : -1;
        }
        return -1;
    }
#else
    (void)use_simd;
#endif
    int empty = -1;
    for (int i = 0; i < (int)GNO_V67_BUCKET_WAYS; i++) {
        uint32_t k = kb->keys[i];
        if (k == key) return i;
        if (k == 0u && empty < 0) empty = i;
    }
    if (out_empty) *out_empty = empty;
    return -1;
}

static inline uint32_t kv_put67(
    KeyBlock67 *kblocks, ValBlock67 *vblocks, uint64_t *dirty_bm,
    uint32_t key, uint64_t val, int use_simd, Undo67 *undo_out
) {
    const uint32_t b_mask = GNO_V67_BUCKETS - 1u;
    uint32_t b = ((key * 2654435761u) >> 4) & b_mask;
    uint32_t step = 1u;
    for (uint32_t p = 0u; p <= b_mask; p++) {
        int empty = -1;
        int sl = probe_bucket67(&kblocks[b], key, &empty, use_simd);
        if (sl >= 0) {
            uint32_t flat = (b << 4) | (uint32_t)sl;
            if (undo_out) {
                undo_out->flat_slot = flat;
                undo_out->old_key = kblocks[b].keys[sl];
                undo_out->old_val = vblocks[b].vals[sl];
                undo_out->old_dirty = (uint8_t)((dirty_bm[flat >> 6] >> (flat & 63u)) & 1ULL);
                undo_out->existed = 1u;
            }
            vblocks[b].vals[sl] = val;
            dirty_bm[flat >> 6] |= (1ULL << (flat & 63u));
            return flat;
        }
        if (empty >= 0) {
            uint32_t flat = (b << 4) | (uint32_t)empty;
            if (undo_out) {
                undo_out->flat_slot = flat;
                undo_out->old_key = 0u;
                undo_out->old_val = 0ULL;
                undo_out->old_dirty = (uint8_t)((dirty_bm[flat >> 6] >> (flat & 63u)) & 1ULL);
                undo_out->existed = 0u;
            }
            kblocks[b].keys[empty] = key;
            vblocks[b].vals[empty] = val;
            dirty_bm[flat >> 6] |= (1ULL << (flat & 63u));
            return flat;
        }
        b = (b + step++) & b_mask;
    }
    return 0xFFFFFFFFu;
}

static inline uint64_t tensor_mac16_67(const uint64_t *weights, const uint64_t *in_vec, uint32_t base_idx, uint64_t bias, int use_simd) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (use_simd && (base_idx + 16u) <= GNO_V67_TENSOR_LEN) {
        __m512i vbias = _mm512_set1_epi64((long long)bias);
        __m512i va0 = _mm512_loadu_si512((const void *)&weights[base_idx]);
        __m512i vb0 = _mm512_loadu_si512((const void *)&in_vec[0]);
        __m512i va1 = _mm512_loadu_si512((const void *)&weights[base_idx + 8u]);
        __m512i vb1 = _mm512_loadu_si512((const void *)&in_vec[8]);
        __m512i s0 = _mm512_add_epi64(_mm512_mullo_epi64(va0, vb0), vbias);
        __m512i s1 = _mm512_add_epi64(_mm512_mullo_epi64(va1, vb1), vbias);
        return (uint64_t)_mm512_reduce_add_epi64(_mm512_add_epi64(s0, s1));
    }
#else
    (void)use_simd;
#endif
    uint64_t acc = 0ULL;
    for (uint32_t j = 0u; j < 16u; j++) {
        uint32_t idx = (base_idx + j) & (GNO_V67_TENSOR_LEN - 1u);
        acc += weights[idx] * in_vec[j] + bias;
    }
    return acc;
}

static inline void fill_slice16_67(uint64_t *dst, uint64_t s, int use_simd) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (use_simd) {
        const __m512i voff = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
        _mm512_storeu_si512((void *)&dst[0], splitmix64_avx512(_mm512_add_epi64(_mm512_set1_epi64((long long)s), voff)));
        _mm512_storeu_si512((void *)&dst[8], splitmix64_avx512(_mm512_add_epi64(_mm512_set1_epi64((long long)(s + 8ULL)), voff)));
        return;
    }
#else
    (void)use_simd;
#endif
    for (uint32_t j = 0u; j < 16u; j++) dst[j] = splitmix64(s + (uint64_t)j);
}

static inline uint32_t revoke_for_epoch67(uint32_t ep, uint32_t num_epochs) {
    uint32_t q1 = (num_epochs >= 4u) ? (num_epochs / 4u) - 1u : 0u;
    uint32_t q2 = (num_epochs >= 4u) ? (num_epochs / 2u) - 1u : 1u;
    uint32_t q3 = (num_epochs >= 4u) ? ((3u * num_epochs) / 4u) - 1u : 2u;
    if (ep == q1) return 3u;
    if (ep == q2) return 5u;
    if (ep == q3) return 7u;
    return 0u;
}

static inline uint32_t svc_for_req67(uint32_t wl, uint32_t i) {
    if (wl == GNO_V67_WL_TX_HEAVY) {
        uint32_t m = i & 3u;
        if (m < 3u) return GNO_SVC_TX_KV;
        return ((i >> 2) & 1u) ? GNO_SVC_TENSOR : GNO_SVC_FB_BLIT;
    }
    if (wl == GNO_V67_WL_AI_DISPLAY) {
        return (i & 1u) ? GNO_SVC_TENSOR : GNO_SVC_FB_BLIT;
    }
    /* WL_MIXED_MICROKERNEL: 50% TX_KV, 25% FB_BLIT, 25% TENSOR */
    uint32_t m = i & 3u;
    if (m == 0u || m == 1u) return GNO_SVC_TX_KV;
    return (m == 2u) ? GNO_SVC_FB_BLIT : GNO_SVC_TENSOR;
}

/* ============================================================================
 * Client Actor Thread (Clients 0, 1, 2)
 * ============================================================================ */
typedef struct {
    uint32_t client_id;
    uint32_t mode;
    uint32_t workload;
    uint32_t n_reqs;
    uint32_t seed;
    GnoV67Config cfg;
    SvcRing67 *ring;
    PosixMq67 *pmq;
    uint64_t copied_bytes;
    uint64_t allocs;
    uint64_t apubs;
    uint64_t yields;
} ClientArg67;

static void *client_actor_thread67(void *arg) {
    ClientArg67 *ca = (ClientArg67 *)arg;
    uint32_t cid = ca->client_id;
    uint32_t n_reqs = ca->n_reqs;
    uint32_t num_epochs = ca->cfg.num_epochs;
    uint32_t ep_stride = (n_reqs >= num_epochs) ? (n_reqs / num_epochs) : n_reqs;
    if (ep_stride == 0u) ep_stride = 1u;
    int is_posix = (ca->mode == GNO_V67_MODE_POSIX_UKERNEL) ? 1 : 0;
    int use_simd = (!is_posix && ca->cfg.use_simd) ? 1 : 0;
    uint32_t ya = ca->cfg.yield_after_spins;

    uint64_t rng = splitmix64(((uint64_t)(ca->seed + cid) << 32) ^ (uint64_t)ca->workload ^ 0x7B7B7B7BULL);
    uint64_t copied = 0ULL, allocs = 0ULL, apubs = 0ULL, yields = 0ULL;
    uint32_t ep_idx = 0u;

    uint64_t local_tail = 0ULL, cached_head = 0ULL;
    uint32_t pending = 0u, spin = 0u;
    uint64_t tmp[GNO_V67_SLICE_WORDS];

    for (uint32_t i = 0u; i < n_reqs; i++) {
        rng = splitmix64(rng + (uint64_t)i);
        uint32_t svc = svc_for_req67(ca->workload, i);
        uint32_t cap_id = 2u + (i & 7u);
        uint32_t p0 = 0u, p1 = 0u;
        uint64_t *dst_frame = tmp;

        if (!is_posix) {
            SvcRing67 *r = ca->ring;
            while (local_tail - cached_head >= (uint64_t)GNO_V67_RING_SIZE) {
                if (pending > 0u) {
                    atomic_store_explicit(&r->tail, local_tail, memory_order_release);
                    apubs++; pending = 0u;
                }
                cached_head = atomic_load_explicit(&r->head, memory_order_acquire);
                if (local_tail - cached_head >= (uint64_t)GNO_V67_RING_SIZE) hybrid_backoff67(&spin, ya, &yields);
            }
            spin = 0u;
            dst_frame = r->frames[local_tail & (GNO_V67_RING_SIZE - 1u)];
        }

        if (svc == GNO_SVC_TX_KV) {
            /* Pack 4 (key, val) pairs into dst_frame[0..7]; keys disjoint per client! */
            p0 = ((i & 3u) == 3u) ? 1u : 0u; /* 25% TX abort rate */
            for (uint32_t j = 0u; j < 4u; j++) {
                uint64_t rk = splitmix64(rng ^ ((uint64_t)j << 8));
                uint32_t local_k = (uint32_t)(rk & 0x03FFu) + 1u; /* 1..1024 */
                uint32_t full_k = (cid << 12) | local_k;
                dst_frame[j * 2u] = (uint64_t)full_k;
                dst_frame[j * 2u + 1u] = splitmix64(rk ^ (uint64_t)full_k);
            }
        } else if (svc == GNO_SVC_FB_BLIT) {
            /* Disjoint 1024-pixel band per client, aligned to 16 pixels */
            uint32_t band_off = (uint32_t)(rng & 0x3F0u); /* 0..1008 step 16 */
            p0 = cid * 1024u + band_off;
            fill_slice16_67(dst_frame, splitmix64(rng ^ 0xFBFBULL), use_simd);
        } else {
            /* TENSOR_MAC over 16 words */
            p0 = (uint32_t)(rng & 0x0FF0u); /* aligned to 16 within 4096 */
            p1 = (uint32_t)(rng >> 32);
            fill_slice16_67(dst_frame, splitmix64(rng ^ 0xA1A1ULL), use_simd);
        }

        if (is_posix) {
            size_t pbytes = (svc == GNO_SVC_TX_KV) ? (8u * sizeof(uint64_t)) : (16u * sizeof(uint64_t));
            uint64_t *cbuf = (uint64_t *)malloc(pbytes);
            allocs++;
            memcpy(cbuf, tmp, pbytes);
            copied += (uint64_t)pbytes;
            PosixItem67 it = { { svc, cid, cap_id, p0, p1, 0u }, cbuf };
            pmq_push67(ca->pmq, &it);
        } else {
            SvcRing67 *r = ca->ring;
            uint32_t slot = (uint32_t)(local_tail & (GNO_V67_RING_SIZE - 1u));
            r->descs[slot] = (SvcDesc67){ svc, cid, cap_id, p0, p1, slot };
            local_tail++;
            pending++;
            int hit_ep = (((i + 1u) % ep_stride) == 0u && ep_idx < num_epochs);
            if (pending >= ca->cfg.batch_size || hit_ep) {
                atomic_store_explicit(&r->tail, local_tail, memory_order_release);
                apubs++; pending = 0u;
            }
        }

        if (((i + 1u) % ep_stride) == 0u && ep_idx < num_epochs) {
            uint32_t rcap = revoke_for_epoch67(ep_idx, num_epochs);
            if (is_posix) {
                PosixItem67 eit = { { GNO_SVC_BARRIER, cid, 0u, ep_idx, rcap, 0u }, NULL };
                pmq_push67(ca->pmq, &eit);
            } else {
                SvcRing67 *r = ca->ring;
                while (local_tail - cached_head >= (uint64_t)GNO_V67_RING_SIZE) {
                    cached_head = atomic_load_explicit(&r->head, memory_order_acquire);
                    if (local_tail - cached_head >= (uint64_t)GNO_V67_RING_SIZE) hybrid_backoff67(&spin, ya, &yields);
                }
                spin = 0u;
                uint32_t slot = (uint32_t)(local_tail & (GNO_V67_RING_SIZE - 1u));
                r->descs[slot] = (SvcDesc67){ GNO_SVC_BARRIER, cid, 0u, ep_idx, rcap, slot };
                local_tail++;
                atomic_store_explicit(&r->tail, local_tail, memory_order_release);
                apubs++; pending = 0u;
            }
            ep_idx++;
        }
    }

    if (is_posix) {
        PosixItem67 dit = { { GNO_SVC_DONE, cid, 0u, 0u, 0u, 0u }, NULL };
        pmq_push67(ca->pmq, &dit);
    } else {
        SvcRing67 *r = ca->ring;
        while (local_tail - cached_head >= (uint64_t)GNO_V67_RING_SIZE) {
            cached_head = atomic_load_explicit(&r->head, memory_order_acquire);
            if (local_tail - cached_head >= (uint64_t)GNO_V67_RING_SIZE) hybrid_backoff67(&spin, ya, &yields);
        }
        uint32_t slot = (uint32_t)(local_tail & (GNO_V67_RING_SIZE - 1u));
        r->descs[slot] = (SvcDesc67){ GNO_SVC_DONE, cid, 0u, 0u, 0u, slot };
        atomic_store_explicit(&r->tail, local_tail + 1ULL, memory_order_release);
        apubs++;
    }

    ca->copied_bytes = copied;
    ca->allocs = allocs;
    ca->apubs = apubs;
    ca->yields = yields;
    return NULL;
}

/* ============================================================================
 * Service Router Execution Helper (processes 1 request on KernelSlab67)
 * ============================================================================ */
typedef struct {
    KernelSlab67 *ks;
    int is_posix;
    int use_simd;
    uint8_t rev[GNO_V67_NUM_CLIENTS][GNO_V67_MAX_CAPS];
    uint64_t ep_acc[GNO_V67_NUM_CLIENTS];
    uint32_t ep_arrived[64];
    uint32_t ckpt_len;
    Ckpt67 *posix_snap;
    uint32_t posix_snap_len;
    double ckpt_us;
    uint64_t kv_xor;
    uint64_t tensor_xor;
    uint64_t epoch_xor;
    uint64_t served;
    uint64_t committed_tx;
    uint64_t aborted_tx;
    uint64_t undos;
    uint64_t fb_pix;
    uint64_t tensor_macs;
    uint64_t cap_faults;
    uint64_t epochs_synced;
    uint64_t ckpt_bytes;
    uint64_t allocs;
} SvcCtx67;

static inline void take_epoch_snapshot67(SvcCtx67 *sc) {
    double tc0 = now_us();
    KernelSlab67 *ks = sc->ks;
    if (sc->is_posix) {
        Ckpt67 *snap = (Ckpt67 *)malloc((size_t)GNO_V67_MAX_SLOTS * sizeof(Ckpt67));
        sc->allocs++;
        uint32_t cnt = 0u;
        if (snap) {
            for (uint32_t b = 0u; b < GNO_V67_BUCKETS; b++) {
                for (uint32_t sl = 0u; sl < GNO_V67_BUCKET_WAYS; sl++) {
                    uint32_t k = ks->kblocks[b].keys[sl];
                    if (k != 0u) {
                        snap[cnt].key = k;
                        snap[cnt].flat_slot = (b << 4) | sl;
                        snap[cnt].val = ks->vblocks[b].vals[sl];
                        cnt++;
                    }
                }
            }
            free(sc->posix_snap);
            sc->posix_snap = snap;
            sc->posix_snap_len = cnt;
            sc->ckpt_bytes += (uint64_t)GNO_V67_MAX_SLOTS * (uint64_t)sizeof(Ckpt67);
        }
    } else {
        uint32_t written = 0u;
        for (uint32_t w = 0u; w < GNO_V67_BM_WORDS; w++) {
            uint64_t word = ks->dirty_bm[w];
            if (word == 0ULL) continue;
            ks->dirty_bm[w] = 0ULL;
            while (word != 0ULL) {
                uint32_t bit = (uint32_t)__builtin_ctzll(word);
                word &= (word - 1ULL);
                uint32_t flat = (w << 6) | bit;
                uint32_t b = flat >> 4;
                uint32_t sl = flat & 15u;
                uint32_t k = ks->kblocks[b].keys[sl];
                if (k != 0u && sc->ckpt_len < GNO_V67_CKPT_CAP) {
                    ks->ckpt_slab[sc->ckpt_len].key = k;
                    ks->ckpt_slab[sc->ckpt_len].flat_slot = flat;
                    ks->ckpt_slab[sc->ckpt_len].val = ks->vblocks[b].vals[sl];
                    sc->ckpt_len++;
                    written++;
                }
            }
        }
        sc->ckpt_bytes += (uint64_t)written * (uint64_t)sizeof(Ckpt67);
    }
    sc->ckpt_us += (now_us() - tc0);
}

static inline void process_svc_req67(SvcCtx67 *sc, const SvcDesc67 *d, const uint64_t *frame) {
    uint32_t c = d->client_id;
    if (d->svc_type == GNO_SVC_BARRIER) {
        sc->epoch_xor ^= splitmix64(sc->ep_acc[c] ^ ((uint64_t)c << 32) ^ (uint64_t)d->param0);
        sc->ep_acc[c] = 0ULL;
        if (d->param1 > 0u && d->param1 < GNO_V67_MAX_CAPS) sc->rev[c][d->param1] = 1u;
        uint32_t ep = d->param0 & 63u;
        sc->ep_arrived[ep]++;
        if (sc->ep_arrived[ep] == GNO_V67_NUM_CLIENTS) {
            take_epoch_snapshot67(sc);
            sc->epochs_synced++;
        }
        return;
    }
    if (d->cap_id >= GNO_V67_MAX_CAPS || sc->rev[c][d->cap_id]) {
        sc->cap_faults++;
        return;
    }
    sc->served++;
    KernelSlab67 *ks = sc->ks;

    if (d->svc_type == GNO_SVC_TX_KV) {
        Undo67 undo[4];
        uint32_t ulen = 0u;
        uint64_t tx_hash = 0ULL;
        for (uint32_t j = 0u; j < 4u; j++) {
            uint32_t k = (uint32_t)frame[j * 2u];
            uint64_t v = frame[j * 2u + 1u];
            uint32_t flat = kv_put67(ks->kblocks, ks->vblocks, ks->dirty_bm, k, v, sc->use_simd, &undo[ulen]);
            if (flat != 0xFFFFFFFFu) {
                ulen++;
                tx_hash ^= splitmix64(((uint64_t)k << 32) ^ v);
            }
        }
        if (d->param0 != 0u) {
            /* Live O(1) slot-direct undo rollback! */
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t b = undo[u].flat_slot >> 4;
                uint32_t sl = undo[u].flat_slot & 15u;
                if (undo[u].existed) {
                    ks->kblocks[b].keys[sl] = undo[u].old_key;
                    ks->vblocks[b].vals[sl] = undo[u].old_val;
                } else {
                    ks->kblocks[b].keys[sl] = 0u;
                    ks->vblocks[b].vals[sl] = 0ULL;
                }
                if (!undo[u].old_dirty) ks->dirty_bm[undo[u].flat_slot >> 6] &= ~(1ULL << (undo[u].flat_slot & 63u));
                sc->undos++;
            }
            sc->aborted_tx++;
        } else {
            sc->committed_tx++;
            sc->kv_xor ^= tx_hash;
            sc->ep_acc[c] ^= tx_hash;
        }
    } else if (d->svc_type == GNO_SVC_FB_BLIT) {
        uint32_t base_pix = d->param0 & (GNO_V67_FB_PIXELS - 1u);
        uint64_t fbh = 0ULL;
        for (uint32_t j = 0u; j < 16u; j++) {
            uint32_t pix = (base_pix + j) & (GNO_V67_FB_PIXELS - 1u);
            uint32_t rgba = (uint32_t)(frame[j] & 0xFFFFFFFFu) | 0xFF000000u;
            ks->fb[pix] = rgba;
            fbh ^= splitmix64(((uint64_t)pix << 32) | (uint64_t)rgba);
        }
        sc->ep_acc[c] ^= fbh;
        sc->fb_pix += 16ULL;
    } else if (d->svc_type == GNO_SVC_TENSOR) {
        uint32_t base_idx = d->param0 & (GNO_V67_TENSOR_LEN - 1u);
        uint64_t bias = (uint64_t)d->param1;
        uint64_t acc = tensor_mac16_67(ks->tensor_w, frame, base_idx, bias, sc->use_simd);
        uint64_t th = splitmix64(acc ^ ((uint64_t)c << 32) ^ (uint64_t)base_idx);
        sc->tensor_xor ^= th;
        sc->ep_acc[c] ^= th;
        sc->tensor_macs += 16ULL;
    }
}

int gno_v67_run_bench(
    uint32_t mode, uint32_t workload, uint32_t n_reqs, uint32_t seed,
    const GnoV67Config *cfg_in, GnoV67BenchResult *out
) {
    if (!out || ensure_resources67() != 0) return -1;
    GnoV67Config cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        cfg.batch_size = (mode == GNO_V67_MODE_GNO_OPT) ? 64u : 1u;
        cfg.yield_after_spins = (mode == GNO_V67_MODE_GNO_OPT) ? 256u : 0u;
        cfg.use_simd = (mode == GNO_V67_MODE_GNO_OPT) ? 1u : 0u;
        cfg.num_epochs = 8u;
    }
    if (cfg.batch_size < 1u) cfg.batch_size = 1u;
    if (cfg.batch_size > 128u) cfg.batch_size = 128u;
    if (cfg.num_epochs == 0u) cfg.num_epochs = 8u;

    int is_posix = (mode == GNO_V67_MODE_POSIX_UKERNEL) ? 1 : 0;
    int use_simd = (!is_posix && cfg.use_simd != 0u) ? 1 : 0;

    KernelSlab67 *ks = g_kslab67;
    memset(ks->kblocks, 0, sizeof(ks->kblocks));
    memset(ks->dirty_bm, 0, sizeof(ks->dirty_bm));
    memset(ks->fb, 0, sizeof(ks->fb));
    for (uint32_t i = 0u; i < GNO_V67_TENSOR_LEN; i++) {
        ks->tensor_w[i] = splitmix64(((uint64_t)seed << 32) | (uint64_t)i);
    }

    PosixMq67 *pmq = NULL;
    if (is_posix) {
        pmq = (PosixMq67 *)malloc(sizeof(PosixMq67));
        if (!pmq) return -1;
        pmq_init67(pmq);
    } else {
        for (uint32_t c = 0u; c < GNO_V67_NUM_CLIENTS; c++) {
            atomic_store_explicit(&g_rings67[c]->tail, 0ULL, memory_order_relaxed);
            atomic_store_explicit(&g_rings67[c]->head, 0ULL, memory_order_relaxed);
        }
    }

    uint32_t reqs_per_c = n_reqs / GNO_V67_NUM_CLIENTS;
    if (reqs_per_c == 0u) reqs_per_c = 1u;
    uint32_t total_reqs = reqs_per_c * GNO_V67_NUM_CLIENTS;

    SvcCtx67 sc;
    memset(&sc, 0, sizeof(sc));
    sc.ks = ks;
    sc.is_posix = is_posix;
    sc.use_simd = use_simd;

    pthread_t ctids[GNO_V67_NUM_CLIENTS];
    ClientArg67 cargs[GNO_V67_NUM_CLIENTS];
    memset(cargs, 0, sizeof(cargs));

    double t0 = now_us();
    for (uint32_t c = 0u; c < GNO_V67_NUM_CLIENTS; c++) {
        cargs[c].client_id = c;
        cargs[c].mode = mode;
        cargs[c].workload = workload;
        cargs[c].n_reqs = reqs_per_c;
        cargs[c].seed = seed;
        cargs[c].cfg = cfg;
        cargs[c].ring = g_rings67[c];
        cargs[c].pmq = pmq;
        pthread_create(&ctids[c], NULL, client_actor_thread67, &cargs[c]);
    }

    uint64_t cons_apubs = 0ULL, cons_yields = 0ULL;
    uint32_t done_cnt = 0u;
    if (is_posix) {
        while (done_cnt < GNO_V67_NUM_CLIENTS) {
            PosixItem67 it;
            pmq_pop67(pmq, &it);
            if (it.desc.svc_type == GNO_SVC_DONE) {
                done_cnt++;
            } else {
                process_svc_req67(&sc, &it.desc, it.copied_buf);
                free(it.copied_buf);
            }
        }
    } else {
        uint64_t lhead[GNO_V67_NUM_CLIENTS] = { 0, 0, 0 };
        uint64_t ctail[GNO_V67_NUM_CLIENTS] = { 0, 0, 0 };
        uint32_t pend[GNO_V67_NUM_CLIENTS]  = { 0, 0, 0 };
        uint8_t  cdone[GNO_V67_NUM_CLIENTS] = { 0, 0, 0 };
        uint32_t spin = 0u;
        uint32_t ya = cfg.yield_after_spins;

        while (done_cnt < GNO_V67_NUM_CLIENTS) {
            int progressed = 0;
            for (uint32_t c = 0u; c < GNO_V67_NUM_CLIENTS; c++) {
                if (cdone[c]) continue;
                SvcRing67 *r = g_rings67[c];
                if (lhead[c] == ctail[c]) {
                    ctail[c] = atomic_load_explicit(&r->tail, memory_order_acquire);
                }
                uint32_t drained = 0u;
                while (lhead[c] < ctail[c] && drained < cfg.batch_size) {
                    uint32_t idx = (uint32_t)(lhead[c] & (GNO_V67_RING_SIZE - 1u));
                    SvcDesc67 d = r->descs[idx];
                    progressed = 1;
                    drained++;
                    if (d.svc_type == GNO_SVC_DONE) {
                        lhead[c]++;
                        atomic_store_explicit(&r->head, lhead[c], memory_order_release);
                        cons_apubs++; pend[c] = 0u; cdone[c] = 1u; done_cnt++;
                        break;
                    }
                    process_svc_req67(&sc, &d, r->frames[d.slot_idx]);
                    lhead[c]++;
                    pend[c]++;
                }
                if (!cdone[c] && pend[c] > 0u && (pend[c] >= cfg.batch_size || lhead[c] == ctail[c])) {
                    atomic_store_explicit(&r->head, lhead[c], memory_order_release);
                    cons_apubs++; pend[c] = 0u;
                }
            }
            if (!progressed) hybrid_backoff67(&spin, ya, &cons_yields);
            else spin = 0u;
        }
    }

    uint64_t tot_copied = 0ULL, tot_allocs = sc.allocs, tot_apubs = cons_apubs, tot_yields = cons_yields;
    for (uint32_t c = 0u; c < GNO_V67_NUM_CLIENTS; c++) {
        pthread_join(ctids[c], NULL);
        tot_copied += cargs[c].copied_bytes;
        tot_allocs += cargs[c].allocs;
        tot_apubs  += cargs[c].apubs;
        tot_yields += cargs[c].yields;
    }
    double t1 = now_us();

    /* Final Framebuffer XOR */
    uint64_t fb_xor = 0ULL;
    for (uint32_t i = 0u; i < GNO_V67_FB_PIXELS; i++) {
        if (ks->fb[i] != 0u) fb_xor ^= splitmix64(((uint64_t)i << 32) | (uint64_t)ks->fb[i]);
    }

    /* Crash Recovery from Epoch Snapshots */
    double tr0 = now_us();
    memset(ks->rec_keys, 0, sizeof(ks->rec_keys));
    uint64_t dummy_bm[GNO_V67_BM_WORDS];
    memset(dummy_bm, 0, sizeof(dummy_bm));
    if (is_posix) {
        if (sc.posix_snap) {
            for (uint32_t i = 0u; i < sc.posix_snap_len; i++) {
                kv_put67(ks->rec_keys, ks->rec_vals, dummy_bm, sc.posix_snap[i].key, sc.posix_snap[i].val, 0, NULL);
            }
            free(sc.posix_snap);
            sc.posix_snap = NULL;
        }
    } else {
        /* O(1) slot-direct reverse-order recovery */
        for (int i = (int)sc.ckpt_len - 1; i >= 0; i--) {
            uint32_t flat = ks->ckpt_slab[i].flat_slot;
            if (flat < GNO_V67_MAX_SLOTS) {
                uint32_t b = flat >> 4;
                uint32_t sl = flat & 15u;
                if (ks->rec_keys[b].keys[sl] == 0u) {
                    ks->rec_keys[b].keys[sl] = ks->ckpt_slab[i].key;
                    ks->rec_vals[b].vals[sl] = ks->ckpt_slab[i].val;
                }
            }
        }
    }
    uint64_t rx0 = 0ULL, rx1 = 0ULL, rx2 = 0ULL, rx3 = 0ULL;
    for (uint32_t b = 0u; b < GNO_V67_BUCKETS; b++) {
        const uint32_t *k_p = ks->rec_keys[b].keys;
        const uint64_t *v_p = ks->rec_vals[b].vals;
        for (uint32_t sl = 0u; sl < GNO_V67_BUCKET_WAYS; sl += 4u) {
            if (k_p[sl + 0u] != 0u) rx0 ^= splitmix64(((uint64_t)k_p[sl + 0u] << 32) ^ v_p[sl + 0u]);
            if (k_p[sl + 1u] != 0u) rx1 ^= splitmix64(((uint64_t)k_p[sl + 1u] << 32) ^ v_p[sl + 1u]);
            if (k_p[sl + 2u] != 0u) rx2 ^= splitmix64(((uint64_t)k_p[sl + 2u] << 32) ^ v_p[sl + 2u]);
            if (k_p[sl + 3u] != 0u) rx3 ^= splitmix64(((uint64_t)k_p[sl + 3u] << 32) ^ v_p[sl + 3u]);
        }
    }
    uint64_t rec_xor = rx0 ^ rx1 ^ rx2 ^ rx3;
    double tr1 = now_us();

    if (pmq) { pmq_destroy67(pmq); free(pmq); }

    double svc_wall = t1 - t0;
    double rec_us = tr1 - tr0;
    double tot_us = svc_wall + rec_us;
    double pure_svc = svc_wall - sc.ckpt_us;
    if (pure_svc < 0.0) pure_svc = 0.0;

    memset(out, 0, sizeof(*out));
    out->mode = mode;
    out->workload = workload;
    out->num_clients = GNO_V67_NUM_CLIENTS;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    out->simd_width_bits = use_simd ? 512u : 64u;
#else
    out->simd_width_bits = 64u;
#endif
    out->elapsed_us = tot_us;
    out->service_us = pure_svc;
    out->ckpt_us = sc.ckpt_us;
    out->recover_us = rec_us;
    out->reqs_per_sec = (tot_us > 0.0) ? ((double)total_reqs * 1e6 / tot_us) : 0.0;
    out->kv_xor_64 = sc.kv_xor;
    out->fb_xor_64 = fb_xor;
    out->tensor_xor_64 = sc.tensor_xor;
    out->epoch_xor_64 = sc.epoch_xor;
    out->recovered_xor_64 = rec_xor;
    out->reqs_sent = total_reqs;
    out->reqs_served = sc.served;
    out->committed_tx = sc.committed_tx;
    out->aborted_tx = sc.aborted_tx;
    out->slot_direct_undos = sc.undos;
    out->fb_pixels_blitted = sc.fb_pix;
    out->tensor_macs = sc.tensor_macs;
    out->cap_faults = sc.cap_faults;
    out->epochs_synced = sc.epochs_synced;
    out->ckpt_bytes_written = sc.ckpt_bytes;
    out->ipc_copied_bytes = tot_copied;
    out->hot_alloc_calls = tot_allocs;
    out->atomic_pubs = tot_apubs;
    out->yields_issued = tot_yields;
    return 0;
}
