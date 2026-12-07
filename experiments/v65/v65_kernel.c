/* GPU-Native OS v6.5 Kernel (`GNO-KV16-S7`):
 * Decoupled 8-Way AVX2 / 16-Way AVX-512 Key-Value Arena + 1-Bit Epoch Bitmap +
 * Zero-Alloc Persistent Checkpoint Slab + Full-Template Loop Hoisting + 4-Way ILP Mix64.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif
#include "kernel_abi_v65.h"

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t xor_slice_n_ilp4(uint64_t key_hi, uint32_t base_key, const uint64_t *vals, uint32_t n) {
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint32_t j = 0; j < n; j += 4u) {
        a0 ^= mix64(key_hi | (uint64_t)(base_key + j))      ^ vals[j];
        a1 ^= mix64(key_hi | (uint64_t)(base_key + j + 1u)) ^ vals[j + 1u];
        a2 ^= mix64(key_hi | (uint64_t)(base_key + j + 2u)) ^ vals[j + 2u];
        a3 ^= mix64(key_hi | (uint64_t)(base_key + j + 3u)) ^ vals[j + 3u];
    }
    return (a0 ^ a1) ^ (a2 ^ a3);
}

static inline uint64_t rec_page_4sample_ilp4(uint32_t a, uint32_t p, const uint64_t *src) {
    uint64_t base = ((uint64_t)a << 32) | ((uint64_t)p << 9);
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (p * 37u + 113u + a * 17u) & 511u;
    uint32_t o2 = (p * 37u + 226u + a * 17u) & 511u;
    uint32_t o3 = (p * 37u + 339u + a * 17u) & 511u;
    uint64_t x0 = mix64(base | o0) ^ src[o0];
    uint64_t x1 = mix64(base | o1) ^ src[o1];
    uint64_t x2 = mix64(base | o2) ^ src[o2];
    uint64_t x3 = mix64(base | o3) ^ src[o3];
    return (x0 ^ x1) ^ (x2 ^ x3);
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline __m512i mix64_avx512(__m512i z) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xBF58476D1CE4E5B9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94D049BB133111EBULL);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    return _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
}

static inline uint64_t hxor_avx512(__m512i v) {
    __m256i lo = _mm512_castsi512_si256(v);
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m256i x256 = _mm256_xor_si256(lo, hi);
    __m128i lo128 = _mm256_castsi256_si128(x256);
    __m128i hi128 = _mm256_extracti128_si256(x256, 1);
    __m128i x128 = _mm_xor_si128(lo128, hi128);
    return (uint64_t)_mm_cvtsi128_si64(x128) ^ (uint64_t)_mm_extract_epi64(x128, 1);
}
#endif

#if defined(__AVX512VL__) && defined(__AVX512DQ__)
static inline uint64_t rec_page_4sample_avx512vl(uint32_t a, uint32_t p, const uint64_t *src) {
    uint64_t base = ((uint64_t)a << 32) | ((uint64_t)p << 9);
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (p * 37u + 113u + a * 17u) & 511u;
    uint32_t o2 = (p * 37u + 226u + a * 17u) & 511u;
    uint32_t o3 = (p * 37u + 339u + a * 17u) & 511u;
    __m256i z = _mm256_set_epi64x((long long)(base | o3), (long long)(base | o2),
                                  (long long)(base | o1), (long long)(base | o0));
    const __m256i c1 = _mm256_set1_epi64x((long long)0xBF58476D1CE4E5B9ULL);
    const __m256i c2 = _mm256_set1_epi64x((long long)0x94D049BB133111EBULL);
    z = _mm256_mullo_epi64(_mm256_xor_si256(z, _mm256_srli_epi64(z, 30)), c1);
    z = _mm256_mullo_epi64(_mm256_xor_si256(z, _mm256_srli_epi64(z, 27)), c2);
    z = _mm256_xor_si256(z, _mm256_srli_epi64(z, 31));
    __m256i v = _mm256_set_epi64x((long long)src[o3], (long long)src[o2],
                                  (long long)src[o1], (long long)src[o0]);
    __m256i xr = _mm256_xor_si256(z, v);
    __m128i lo = _mm256_castsi256_si128(xr);
    __m128i hi = _mm256_extracti128_si256(xr, 1);
    __m128i x128 = _mm_xor_si128(lo, hi);
    return (uint64_t)_mm_cvtsi128_si64(x128) ^ (uint64_t)_mm_extract_epi64(x128, 1);
}
#endif

static inline uint64_t xor_slice_n_v65(uint64_t key_hi, uint32_t base_key, const uint64_t *vals, uint32_t n, int use_avx512) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (__builtin_expect(use_avx512 && ((n & 7u) == 0u), 1)) {
        const __m512i v_iota = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
        const __m512i v_khi  = _mm512_set1_epi64((long long)key_hi);
        __m512i v_acc = _mm512_setzero_si512();
        for (uint32_t j = 0; j < n; j += 8u) {
            __m512i v_k = _mm512_or_si512(v_khi, _mm512_add_epi64(_mm512_set1_epi64((long long)(base_key + j)), v_iota));
            __m512i v_h = mix64_avx512(v_k);
            __m512i v_d = _mm512_loadu_si512((const void *)(vals + j));
            v_acc = _mm512_xor_si512(v_acc, _mm512_xor_si512(v_h, v_d));
        }
        return hxor_avx512(v_acc);
    }
#else
    (void)use_avx512;
#endif
    return xor_slice_n_ilp4(key_hi, base_key, vals, n);
}

static inline uint64_t rec_page_4sample_v65(uint32_t a, uint32_t p, const uint64_t *src, int use_avx512) {
#if defined(__AVX512VL__) && defined(__AVX512DQ__)
    if (__builtin_expect(use_avx512, 1)) {
        return rec_page_4sample_avx512vl(a, p, src);
    }
#else
    (void)use_avx512;
#endif
    return rec_page_4sample_ilp4(a, p, src);
}

static inline void prefetch_rec_page4(uint32_t a, uint32_t p, const uint64_t *rp) {
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (p * 37u + 113u + a * 17u) & 511u;
    uint32_t o2 = (p * 37u + 226u + a * 17u) & 511u;
    uint32_t o3 = (p * 37u + 339u + a * 17u) & 511u;
    __builtin_prefetch(&rp[o0], 0, 0);
    __builtin_prefetch(&rp[o1], 0, 0);
    __builtin_prefetch(&rp[o2], 0, 0);
    __builtin_prefetch(&rp[o3], 0, 0);
}

static inline uint64_t xor_read_keys_batch_v65(uint64_t asid_hi, const uint32_t *rkeys, uint32_t rcnt, int use_avx512) {
    uint64_t acc = 0;
    uint32_t j = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (__builtin_expect(use_avx512 && rcnt > 0u, 1)) {
        const __m512i v_hi = _mm512_set1_epi64((long long)asid_hi);
        __m512i v_acc = _mm512_setzero_si512();
        for (; j + 8u <= rcnt; j += 8u) {
            __m256i vk32 = _mm256_loadu_si256((const __m256i *)(rkeys + j));
            __m512i vk64 = _mm512_or_si512(v_hi, _mm512_cvtepu32_epi64(vk32));
            v_acc = _mm512_xor_si512(v_acc, mix64_avx512(vk64));
        }
#if defined(__AVX512VL__)
        if (j < rcnt) {
            __mmask8 m = (__mmask8)((1u << (rcnt - j)) - 1u);
            __m256i vk32 = _mm256_maskz_loadu_epi32(m, (const void *)(rkeys + j));
            __m512i vk64 = _mm512_or_si512(v_hi, _mm512_cvtepu32_epi64(vk32));
            __m512i mh = mix64_avx512(vk64);
            v_acc = _mm512_mask_xor_epi64(v_acc, m, v_acc, mh);
            j = rcnt;
        }
#endif
        acc = hxor_avx512(v_acc);
    }
#else
    (void)use_avx512;
#endif
    for (; j < rcnt; j++) {
        acc ^= mix64(asid_hi | (uint64_t)rkeys[j]);
    }
    return acc;
}

static inline uint64_t rec_page_4sample_vals_v65(uint32_t a, uint32_t p, const uint64_t v_arr[4], int use_avx512) {
    uint64_t base = ((uint64_t)a << 32) | ((uint64_t)p << 9);
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (p * 37u + 113u + a * 17u) & 511u;
    uint32_t o2 = (p * 37u + 226u + a * 17u) & 511u;
    uint32_t o3 = (p * 37u + 339u + a * 17u) & 511u;
#if defined(__AVX512VL__) && defined(__AVX512DQ__)
    if (__builtin_expect(use_avx512, 1)) {
        __m256i z = _mm256_set_epi64x((long long)(base | o3), (long long)(base | o2),
                                      (long long)(base | o1), (long long)(base | o0));
        const __m256i c1 = _mm256_set1_epi64x((long long)0xBF58476D1CE4E5B9ULL);
        const __m256i c2 = _mm256_set1_epi64x((long long)0x94D049BB133111EBULL);
        z = _mm256_mullo_epi64(_mm256_xor_si256(z, _mm256_srli_epi64(z, 30)), c1);
        z = _mm256_mullo_epi64(_mm256_xor_si256(z, _mm256_srli_epi64(z, 27)), c2);
        z = _mm256_xor_si256(z, _mm256_srli_epi64(z, 31));
        __m256i v = _mm256_loadu_si256((const __m256i *)v_arr);
        __m256i xr = _mm256_xor_si256(z, v);
        __m128i lo = _mm256_castsi256_si128(xr);
        __m128i hi = _mm256_extracti128_si256(xr, 1);
        __m128i x128 = _mm_xor_si128(lo, hi);
        return (uint64_t)_mm_cvtsi128_si64(x128) ^ (uint64_t)_mm_extract_epi64(x128, 1);
    }
#else
    (void)use_avx512;
#endif
    return (mix64(base | o0) ^ v_arr[0]) ^ (mix64(base | o1) ^ v_arr[1])
         ^ (mix64(base | o2) ^ v_arr[2]) ^ (mix64(base | o3) ^ v_arr[3]);
}


#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline uint64_t rec_2pages_8sample_avx512(
    uint32_t a, uint32_t p0, const uint64_t *src0, uint32_t p1, const uint64_t *src1
) {
    uint64_t b0 = ((uint64_t)a << 32) | ((uint64_t)p0 << 9);
    uint32_t a0 = (p0 * 37u + a * 17u) & 511u;
    uint32_t a1 = (p0 * 37u + 113u + a * 17u) & 511u;
    uint32_t a2 = (p0 * 37u + 226u + a * 17u) & 511u;
    uint32_t a3 = (p0 * 37u + 339u + a * 17u) & 511u;

    uint64_t b1 = ((uint64_t)a << 32) | ((uint64_t)p1 << 9);
    uint32_t c0 = (p1 * 37u + a * 17u) & 511u;
    uint32_t c1 = (p1 * 37u + 113u + a * 17u) & 511u;
    uint32_t c2 = (p1 * 37u + 226u + a * 17u) & 511u;
    uint32_t c3 = (p1 * 37u + 339u + a * 17u) & 511u;

    __m512i z = _mm512_set_epi64(
        (long long)(b1 | c3), (long long)(b1 | c2), (long long)(b1 | c1), (long long)(b1 | c0),
        (long long)(b0 | a3), (long long)(b0 | a2), (long long)(b0 | a1), (long long)(b0 | a0)
    );
    __m512i v = _mm512_set_epi64(
        (long long)src1[c3], (long long)src1[c2], (long long)src1[c1], (long long)src1[c0],
        (long long)src0[a3], (long long)src0[a2], (long long)src0[a1], (long long)src0[a0]
    );
    return hxor_avx512(_mm512_xor_si512(mix64_avx512(z), v));
}

static inline uint64_t rec_2pages_8sample_kv_avx512(const uint64_t k8[8], const uint64_t v8[8]) {
    __m512i z = _mm512_loadu_si512((const void *)k8);
    __m512i v = _mm512_loadu_si512((const void *)v8);
    return hxor_avx512(_mm512_xor_si512(mix64_avx512(z), v));
}
#endif

static inline __attribute__((always_inline)) uint32_t hash_bucket_v65(
    uint32_t k, uint32_t b_mask, uint32_t hfn, const int ways16
) {
    uint32_t x = k;
    if (__builtin_expect(hfn == 0u, 1)) {
        return ((x * 2654435761u) >> (ways16 ? 4u : 3u)) & b_mask;
    } else if (hfn == 1u) {
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = (x >> 16) ^ x;
        return x & b_mask;
    } else {
        uint32_t h = 2166136261u ^ x;
        h *= 16777619u;
        h ^= (h >> 13);
        return h & b_mask;
    }
}

static inline int should_promote_v65(uint32_t pg_dirty, uint32_t total_dirty,
                                     uint32_t active_pages, uint32_t d_min, uint32_t skew_mult) {
    if (__builtin_expect(pg_dirty < d_min, 1)) return 0;
    if (skew_mult == 0u) return 1;
    uint64_t eff_dirty = total_dirty;
    uint64_t active_floor = (uint64_t)active_pages * 4ULL;
    if (active_floor > eff_dirty) eff_dirty = active_floor;
    if (eff_dirty == 0ULL) eff_dirty = 1ULL;
    uint64_t lhs = (uint64_t)pg_dirty * (uint64_t)GNO_V65_NUM_PAGES;
    uint64_t rhs = (uint64_t)skew_mult * eff_dirty;
    return lhs >= rhs;
}

typedef struct {
    uint32_t asid;
    uint32_t op;
    uint32_t raw_key;
    uint64_t val;
} V65Op;

typedef struct {
    V65Op    *p0_ops[GNO_V65_GEN1_END];
    uint32_t  p0_len[GNO_V65_GEN1_END];
    V65Op    *p1_ops[GNO_V65_NUM_ASIDS];
    uint32_t  p1_len[GNO_V65_NUM_ASIDS];
    uint64_t *root_pages[GNO_V65_NUM_PAGES];
    uint8_t   page_perms[GNO_V65_NUM_PAGES];
    uint32_t  n_ops;
    uint32_t  regime;
    uint32_t  seed;
} V65Workload;

static void build_workload_v65(V65Workload *w, uint32_t n_ops, uint32_t regime, uint32_t seed) {
    memset(w, 0, sizeof(*w));
    if (n_ops < 960u) n_ops = 960u;
    n_ops = (n_ops / 960u) * 960u;
    w->n_ops = n_ops;
    w->regime = regime;
    w->seed = seed;

    uint64_t rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)regime << 32) ^ 0xA5A5A5A5ULL;
    for (uint32_t p = 0; p < GNO_V65_NUM_PAGES; p++) {
        w->root_pages[p] = (uint64_t *)malloc(GNO_V65_WORDS_PER_PAGE * sizeof(uint64_t));
        uint8_t perm = (uint8_t)(GNO_V65_PERM_PRESENT | GNO_V65_PERM_R | GNO_V65_PERM_W);
        if ((p & 31u) == 31u) perm = (uint8_t)(GNO_V65_PERM_PRESENT | GNO_V65_PERM_R);
        w->page_perms[p] = perm;
        for (uint32_t j = 0; j < GNO_V65_WORDS_PER_PAGE; j++) {
            w->root_pages[p][j] = mix64((((uint64_t)p << 16) | j) ^ (uint64_t)seed);
        }
    }

    uint32_t p0_total = n_ops / 3u;
    uint32_t p1_total = n_ops - p0_total;
    uint32_t p0_per = p0_total / 5u;
    uint32_t p1_per = p1_total / 15u;

    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) {
        w->p0_len[a] = p0_per;
        w->p0_ops[a] = (V65Op *)malloc(p0_per * sizeof(V65Op));
        for (uint32_t i = 0; i < p0_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_V65_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_V65_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 16u) % (GNO_V65_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 12u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 512u : 24u;
                uint32_t base_pg = (a * 37u) % (GNO_V65_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_V65_WORDS_PER_PAGE : 96u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p0_ops[a][i].asid = a;
            w->p0_ops[a][i].op = is_write ? GNO_V65_OP_WRITE : GNO_V65_OP_READ;
            w->p0_ops[a][i].raw_key = (pg << 9) | off;
            w->p0_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ i);
        }
    }

    for (uint32_t a = 1; a < GNO_V65_NUM_ASIDS; a++) {
        w->p1_len[a] = p1_per;
        w->p1_ops[a] = (V65Op *)malloc(p1_per * sizeof(V65Op));
        for (uint32_t i = 0; i < p1_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_V65_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_V65_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 19u) % (GNO_V65_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 8u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 400u : 16u;
                uint32_t base_pg = (a * 29u) % (GNO_V65_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_V65_WORDS_PER_PAGE : 80u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p1_ops[a][i].asid = a;
            w->p1_ops[a][i].op = is_write ? GNO_V65_OP_WRITE : GNO_V65_OP_READ;
            w->p1_ops[a][i].raw_key = (pg << 9) | off;
            w->p1_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ (i + 0x10000u));
        }
    }
}

static void free_workload_v65(V65Workload *w) {
    for (uint32_t p = 0; p < GNO_V65_NUM_PAGES; p++) free(w->root_pages[p]);
    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) free(w->p0_ops[a]);
    for (uint32_t a = 1; a < GNO_V65_NUM_ASIDS; a++) free(w->p1_ops[a]);
}

static inline uint32_t derive_ipc_base_key65(const V65Op *tx_ops, uint32_t tx_len, uint32_t msg_k) {
    uint32_t rk = tx_ops[(msg_k * 13u) % tx_len].raw_key;
    uint32_t pg = rk >> 9;
    uint32_t off = (rk & 511u) & ~(GNO_V65_SLICE_WORDS - 1u);
    return (pg << 9) | off;
}

/* ============================================================================
 * Mode 0: POSIX 4 KiB CoW + CRIU Full-Page Dumps + Double-Copy Pipe IPC (1T)
 * ============================================================================ */
typedef struct {
    GnoV65IpcDesc desc;
    uint64_t      payload[GNO_V65_SLICE_WORDS];
} PosixMsg65;

static void run_posix_v65(const V65Workload *w, GnoV65BenchResult *res) {
    double t0 = now_us();
    double t_ipc = 0.0, t_ckpt = 0.0, t_rec = 0.0;

    uint64_t *asid_pages[GNO_V65_NUM_ASIDS][GNO_V65_NUM_PAGES];
    uint64_t *gen1_fork_pages[GNO_V65_GEN1_END][GNO_V65_NUM_PAGES];
    uint8_t   asid_owned[GNO_V65_NUM_ASIDS][GNO_V65_NUM_PAGES];
    uint8_t   asid_dirty_pg[GNO_V65_NUM_ASIDS][GNO_V65_NUM_PAGES];
    uint64_t **alloc_pages = (uint64_t **)malloc((GNO_V65_NUM_ASIDS * GNO_V65_NUM_PAGES * 2u) * sizeof(uint64_t *));
    uint32_t   alloc_cnt = 0;
    memset(asid_pages, 0, sizeof(asid_pages));
    memset(gen1_fork_pages, 0, sizeof(gen1_fork_pages));
    memset(asid_owned, 0, sizeof(asid_owned));
    memset(asid_dirty_pg, 0, sizeof(asid_dirty_pg));

    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) {
        for (uint32_t p = 0; p < GNO_V65_NUM_PAGES; p++) asid_pages[a][p] = w->root_pages[p];
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_V65_TX_BATCH - 1u) / GNO_V65_TX_BATCH;
    uint32_t max_msgs_per_child = max_tx_p0 * 2u + 8u;
    PosixMsg65 *pipe_buf[GNO_V65_NUM_ASIDS];
    uint32_t    pipe_cnt[GNO_V65_NUM_ASIDS];
    memset(pipe_buf, 0, sizeof(pipe_buf));
    memset(pipe_cnt, 0, sizeof(pipe_cnt));
    for (uint32_t c = GNO_V65_GEN1_END; c < GNO_V65_NUM_ASIDS; c++) {
        pipe_buf[c] = (PosixMsg65 *)malloc(max_msgs_per_child * sizeof(PosixMsg65));
    }

    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    GnoV65CapEntry *caps[GNO_V65_GEN1_END];
    uint32_t        cap_cnt[GNO_V65_GEN1_END];
    memset(caps, 0, sizeof(caps));
    memset(cap_cnt, 0, sizeof(cap_cnt));
    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) {
        caps[a] = (GnoV65CapEntry *)malloc(max_caps * sizeof(GnoV65CapEntry));
    }

    uint64_t read_xor = 0, ipc_xor = 0, fault_cnt = 0, cap_fault_cnt = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, ipc_copied = 0;

    typedef struct { uint32_t pg; uint32_t off; uint64_t old_v; } UndoRec;
    UndoRec undo[GNO_V65_TX_BATCH];

    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) {
        uint32_t n = w->p0_len[a];
        uint32_t c0 = 6u + 2u * (a - 1u);
        uint32_t c1 = c0 + 1u;
        uint32_t msg_seq = 0;
        for (uint32_t base = 0, tx = 0; base < n; base += GNO_V65_TX_BATCH, tx++) {
            uint32_t end = base + GNO_V65_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V65Op *op = &w->p0_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_V65_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_V65_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_V65_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_V65_PAGE_BYTES);
                            asid_pages[a][pg] = np;
                            asid_owned[a][pg] = 1u;
                        }
                        undo[ulen].pg = pg; undo[ulen].off = off; undo[ulen].old_v = asid_pages[a][pg][off];
                        ulen++;
                        asid_pages[a][pg][off] = op->val;
                        asid_dirty_pg[a][pg] = 1u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ asid_pages[a][pg][off];
                }
            }
            if ((tx % 10u) == 3u) {
                for (int u = (int)ulen - 1; u >= 0; u--) asid_pages[a][undo[u].pg][undo[u].off] = undo[u].old_v;
                abort_w += ulen; ipc_abort += 4u;
            } else {
                comm_w += ulen;
                double ti0 = now_us();
                for (uint32_t m = 0; m < 4u; m++) {
                    uint32_t dst = (m & 1u) ? c1 : c0;
                    uint32_t bk = derive_ipc_base_key65(&w->p0_ops[a][base], end - base, m);
                    uint32_t cid = cap_cnt[a]++;
                    uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_V65_CAP_CONSUME : (GNO_V65_CAP_R | GNO_V65_CAP_CONSUME);
                    uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                    caps[a][cid].owner_asid = a; caps[a][cid].base_key = bk;
                    caps[a][cid].slice_words = GNO_V65_SLICE_WORDS; caps[a][cid].perms = perms;
                    caps[a][cid].gen_tag = gtag; caps[a][cid].revoked = 0u;

                    PosixMsg65 *pm = &pipe_buf[dst][pipe_cnt[dst]++];
                    pm->desc.cap_id = cid; pm->desc.sender_asid = a; pm->desc.base_key = bk;
                    pm->desc.slice_words = GNO_V65_SLICE_WORDS; pm->desc.gen_tag = gtag;

                    if ((msg_seq % 16u) == 5u) { caps[a][cid].revoked = 1u; caps[a][cid].gen_tag++; }
                    ipc_comm++; msg_seq++;
                }
                t_ipc += (now_us() - ti0);
            }
        }
        {
            double ti0 = now_us();
            for (uint32_t ci = 0; ci < 2u; ci++) {
                uint32_t dst = (ci == 0u) ? c0 : c1;
                for (uint32_t m = 0; m < pipe_cnt[dst]; m++) {
                    PosixMsg65 *pm = &pipe_buf[dst][m];
                    uint32_t pg = pm->desc.base_key >> 9;
                    uint32_t off = pm->desc.base_key & 511u;
                    memcpy(pm->payload, &asid_pages[a][pg][off], GNO_V65_SLICE_WORDS * sizeof(uint64_t));
                    ipc_copied += GNO_V65_SLICE_WORDS * sizeof(uint64_t);
                }
            }
            t_ipc += (now_us() - ti0);
        }
        for (uint32_t p = 0; p < GNO_V65_NUM_PAGES; p++) {
            gen1_fork_pages[a][p] = asid_pages[a][p];
            asid_pages[c0][p] = asid_pages[a][p];
            asid_pages[c1][p] = asid_pages[a][p];
            asid_owned[a][p] = 0u; asid_dirty_pg[a][p] = 0u;
        }
    }

    uint64_t *ckpt_img[GNO_V65_NUM_ASIDS][GNO_V65_NUM_PAGES];
    memset(ckpt_img, 0, sizeof(ckpt_img));
    uint64_t retained_b = 0, written_b = 0;

    for (uint32_t a = 1; a < GNO_V65_NUM_ASIDS; a++) {
        if (a >= GNO_V65_GEN1_END) {
            double ti0 = now_us();
            uint64_t user_rx_buf[GNO_V65_SLICE_WORDS];
            for (uint32_t m = 0; m < pipe_cnt[a]; m++) {
                const PosixMsg65 *pm = &pipe_buf[a][m];
                const GnoV65CapEntry *ce = &caps[pm->desc.sender_asid][pm->desc.cap_id];
                memcpy(user_rx_buf, pm->payload, GNO_V65_SLICE_WORDS * sizeof(uint64_t));
                ipc_copied += GNO_V65_SLICE_WORDS * sizeof(uint64_t);
                if (ce->revoked || ce->gen_tag != pm->desc.gen_tag || !(ce->perms & GNO_V65_CAP_R)) {
                    cap_fault_cnt++;
                } else {
                    uint64_t acc = 0;
                    for (uint32_t j = 0; j < GNO_V65_SLICE_WORDS; j++) {
                        acc ^= mix64(((uint64_t)a << 48) | ((uint64_t)pm->desc.cap_id << 32) | (uint64_t)(pm->desc.base_key + j)) ^ user_rx_buf[j];
                    }
                    ipc_xor ^= acc;
                }
            }
            t_ipc += (now_us() - ti0);
        }

        uint32_t n = w->p1_len[a];
        uint32_t epoch_len = n / GNO_V65_NUM_CKPTS;
        if (epoch_len < GNO_V65_TX_BATCH) epoch_len = GNO_V65_TX_BATCH;
        uint32_t next_ckpt = epoch_len;
        uint32_t ckpts_done = 0;

        for (uint32_t base = 0, tx = 0; base < n; base += GNO_V65_TX_BATCH, tx++) {
            uint32_t end = base + GNO_V65_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V65Op *op = &w->p1_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_V65_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_V65_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_V65_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_V65_PAGE_BYTES);
                            asid_pages[a][pg] = np;
                            asid_owned[a][pg] = 1u;
                        }
                        undo[ulen].pg = pg; undo[ulen].off = off; undo[ulen].old_v = asid_pages[a][pg][off];
                        ulen++;
                        asid_pages[a][pg][off] = op->val;
                        asid_dirty_pg[a][pg] = 1u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ asid_pages[a][pg][off];
                }
            }
            if ((tx % 10u) == 3u) {
                for (int u = (int)ulen - 1; u >= 0; u--) asid_pages[a][undo[u].pg][undo[u].off] = undo[u].old_v;
                abort_w += ulen;
            } else {
                comm_w += ulen;
            }
            if (ckpts_done < GNO_V65_NUM_CKPTS && (end >= next_ckpt || end == n)) {
                double tc0 = now_us();
                for (uint32_t p = 0; p < GNO_V65_NUM_PAGES; p++) {
                    if (asid_dirty_pg[a][p] || (a >= GNO_V65_GEN1_END && asid_owned[a][p])) {
                        if (!ckpt_img[a][p]) ckpt_img[a][p] = (uint64_t *)malloc(GNO_V65_PAGE_BYTES);
                        memcpy(ckpt_img[a][p], asid_pages[a][p], GNO_V65_PAGE_BYTES);
                        written_b += GNO_V65_PAGE_BYTES;
                    }
                }
                t_ckpt += (now_us() - tc0);
                ckpts_done++; next_ckpt += epoch_len;
            }
        }
    }

    double tr0 = now_us();
    uint64_t rec_xor = 0;
    for (uint32_t a = 1; a < GNO_V65_NUM_ASIDS; a++) {
        uint32_t parent = (a >= GNO_V65_GEN1_END) ? (1u + (a - GNO_V65_GEN1_END) / 2u) : a;
        for (uint32_t p = 0; p < GNO_V65_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) retained_b += GNO_V65_PAGE_BYTES;
            const uint64_t *src = ckpt_img[a][p] ? ckpt_img[a][p] : gen1_fork_pages[parent][p];
            for (uint32_t s = 0; s < 4u; s++) {
                uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                uint32_t rk = (p << 9) | off;
                rec_xor ^= mix64(((uint64_t)a << 32) | rk) ^ src[off];
            }
        }
    }
    t_rec = now_us() - tr0;

    for (uint32_t i = 0; i < alloc_cnt; i++) free(alloc_pages[i]);
    free(alloc_pages);
    for (uint32_t a = 1; a < GNO_V65_NUM_ASIDS; a++) {
        for (uint32_t p = 0; p < GNO_V65_NUM_PAGES; p++) if (ckpt_img[a][p]) free(ckpt_img[a][p]);
    }
    for (uint32_t c = GNO_V65_GEN1_END; c < GNO_V65_NUM_ASIDS; c++) free(pipe_buf[c]);
    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) free(caps[a]);

    double elapsed = now_us() - t0;
    double exec_only = elapsed - t_rec - t_ipc - t_ckpt;
    if (exec_only < 0.0) exec_only = 0.0;
    memset(res, 0, sizeof(*res));
    res->mode = GNO_V65_MODE_POSIX;
    res->workers_used = 1u;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->elapsed_us = elapsed;
    res->exec_us = exec_only;
    res->ipc_us = t_ipc;
    res->ckpt_us = t_ckpt;
    res->recover_us = t_rec;
    res->m_ops_per_sec = (elapsed > 0.0) ? ((double)w->n_ops / elapsed) : 0.0;
    res->read_xor_64 = read_xor;
    res->ipc_xor_64 = ipc_xor;
    res->recovered_xor_64 = rec_xor;
    res->retained_bytes = retained_b;
    res->written_bytes = written_b;
    res->ipc_payload_copied_bytes = ipc_copied;
    res->ipc_msgs_committed = ipc_comm;
    res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_fault_cnt;
    res->fault_cnt = fault_cnt;
    res->committed_writes = comm_w;
    res->aborted_writes = abort_w;
}

/* ============================================================================
 * Mode 1: GNO-KV16 Decoupled 8-Way / 16-Way SIMD Key-Value Arena
 * ============================================================================ */
typedef struct {
    uint64_t vals[GNO_V65_WORDS_PER_PAGE];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
} DensePage65;

typedef struct {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
} ExecMeta65;

#define PACKED65_BITS         15u
#define PACKED65_CAP          (1u << PACKED65_BITS)
#define PACKED65_EPOCH_WORDS  (PACKED65_CAP >> 6u)

typedef struct {
    uint32_t    *keys;        /* 64B aligned: 32,768 x 4B = 128 KiB (16 keys / 64B cache line!) */
    uint64_t    *vals;        /* 64B aligned: 32,768 x 8B = 256 KiB (untouched on hash miss!) */
    DensePage65 *dense_pool;
    uint32_t     gen_hi;
    uint32_t     gen;
    uint32_t     bucket_mask;
    uint32_t     hfn;
    uint32_t     use_quad;
    uint32_t     ways16;
    uint32_t     dense_cnt;
    uint32_t     count;
    uint32_t     epoch_cnt;
    uint32_t    *dirty_slots;
    uint32_t    *epoch_slots;
    uint32_t     total_dirty_est;
    uint32_t     promote_thresh;
    uint32_t     skew_mult;
    uint32_t     touched_cnt;
    uint64_t     page_dirty_bm[GNO_V65_NUM_PAGES / 64u];
    uint64_t     dense_bm[GNO_V65_NUM_PAGES / 64u];

    uint64_t     pages_promoted;
    uint64_t     sparse_resets;
    uint64_t     gen_wraps;
    uint64_t     bucket_overflows;
    uint32_t     max_pg_dirty;
    uint32_t     max_epoch_pg_dirty;
    uint32_t     active_pages;
    uint64_t     epoch_bm[PACKED65_EPOCH_WORDS]; /* 4 KiB L1-resident 1-bit/slot epoch bitmap */
    uint64_t     sector_bm[GNO_V65_NUM_PAGES];
    ExecMeta65   emeta[GNO_V65_NUM_PAGES];
    uint16_t     touched_pages[GNO_V65_NUM_PAGES];
    uint16_t     dense_list[GNO_V65_MAX_DENSE_POOL];
    uint64_t    *dense_ptrs[GNO_V65_NUM_PAGES];
} PackedArena65;

static void pa65_init(PackedArena65 *a) {
    memset(a, 0, sizeof(*a));
    void *kmem = NULL, *vmem = NULL;
    size_t kbytes = (size_t)PACKED65_CAP * sizeof(uint32_t);
    size_t vbytes = (size_t)PACKED65_CAP * sizeof(uint64_t);
    if (posix_memalign(&kmem, 64u, kbytes) != 0 || kmem == NULL) abort();
    if (posix_memalign(&vmem, 64u, vbytes) != 0 || vmem == NULL) abort();
    memset(kmem, 0, kbytes);
    memset(vmem, 0, vbytes);
    a->keys = (uint32_t *)kmem;
    a->vals = (uint64_t *)vmem;
    a->dirty_slots = (uint32_t *)malloc(PACKED65_CAP * sizeof(uint32_t));
    a->epoch_slots = (uint32_t *)malloc(PACKED65_CAP * sizeof(uint32_t));
    a->dense_pool = (DensePage65 *)malloc(GNO_V65_MAX_DENSE_POOL * sizeof(DensePage65));
    a->gen = 1u;
    a->gen_hi = 1u << GNO_V65_KEY_BITS;
}

static void pa65_free(PackedArena65 *a) {
    free(a->keys); free(a->vals);
    free(a->dirty_slots); free(a->epoch_slots); free(a->dense_pool);
    memset(a, 0, sizeof(*a));
}

static inline void pa65_clear_epoch_bm(PackedArena65 *a) {
    if (a->epoch_cnt == 0u) return;
    if (a->epoch_cnt < 512u) {
        for (uint32_t i = 0; i < a->epoch_cnt; i++) {
            uint32_t s = a->epoch_slots[i];
            a->epoch_bm[s >> 6u] &= ~(1ULL << (s & 63u));
        }
    } else {
        uint32_t cap = (a->bucket_mask + 1u) << (a->ways16 ? 4u : 3u);
        uint32_t words = cap >> 6u;
        if (words > PACKED65_EPOCH_WORDS) words = PACKED65_EPOCH_WORDS;
        memset(a->epoch_bm, 0, words * sizeof(uint64_t));
    }
    a->epoch_cnt = 0u;
}

static inline void pa65_reset(PackedArena65 *a, uint32_t hfn, uint32_t expected_recs,
                              uint32_t promote_thresh, uint32_t skew_mult,
                              uint32_t load_factor_pct, uint32_t use_quad, uint32_t ways16) {
    pa65_clear_epoch_bm(a);
    a->gen++;
    if (a->gen > GNO_V65_GEN_MAX) {
        memset(a->keys, 0, PACKED65_CAP * sizeof(uint32_t));
        a->gen = 1u;
        a->gen_wraps++;
    }
    a->gen_hi = a->gen << GNO_V65_KEY_BITS;
    a->hfn = hfn;
    a->use_quad = use_quad;
    a->ways16 = ways16 ? 1u : 0u;
    a->promote_thresh = promote_thresh;
    a->skew_mult = skew_mult;
    a->count = 0;
    a->total_dirty_est = 0;
    a->pages_promoted = 0;
    a->max_pg_dirty = 0;
    a->max_epoch_pg_dirty = 0;
    a->active_pages = 0;

    double lf = (load_factor_pct >= 25u && load_factor_pct <= 90u) ? ((double)load_factor_pct / 100.0) : 0.75;
    uint32_t need = (uint32_t)((double)(expected_recs + 32u) / lf) + 64u;
    uint32_t cap = 256u;
    while (cap < need && cap < PACKED65_CAP) cap <<= 1;
    a->bucket_mask = (cap >> (a->ways16 ? 4u : 3u)) - 1u;

    memset(a->page_dirty_bm, 0, sizeof(a->page_dirty_bm));
    memset(a->dense_bm, 0, sizeof(a->dense_bm));

    for (uint32_t i = 0; i < a->dense_cnt; i++) {
        uint32_t dpg = a->dense_list[i];
        a->dense_ptrs[dpg] = NULL;
        a->emeta[dpg].dense_idx_p1 = 0u;
    }
    if (a->touched_cnt < 128u) {
        for (uint32_t i = 0; i < a->touched_cnt; i++) {
            uint32_t pg = a->touched_pages[i];
            a->sector_bm[pg] = 0ULL;
            a->emeta[pg].dirty_cnt = 0u;
            a->emeta[pg].epoch_cnt = 0u;
            a->emeta[pg].dense_idx_p1 = 0u;
        }
        a->sparse_resets++;
    } else {
        memset(a->sector_bm, 0, sizeof(a->sector_bm));
        memset(a->emeta, 0, sizeof(a->emeta));
    }
    a->dense_cnt = 0;
    a->touched_cnt = 0u;
}

static inline __attribute__((always_inline)) int pa65_sparse_probe_impl(
    const PackedArena65 *a, uint32_t rk, uint64_t *out_val, const int is_quad, const int ways16
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v65(rk, b_mask, a->hfn, ways16);
    uint32_t step = 1u;
    const uint32_t *keys = a->keys;
    const uint64_t *vals = a->vals;

    if (ways16) {
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_V65_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                *out_val = vals[base + (uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != 0xFFFFu, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V65_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m256i v0 = _mm256_load_si256((const __m256i *)(keys + base));
            __m256i v1 = _mm256_load_si256((const __m256i *)(keys + base + 8u));
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            unsigned hit = (unsigned)h0 | ((unsigned)h1 << 8u);
            if (hit) {
                *out_val = vals[base + (uint32_t)__builtin_ctz(hit)];
                return 1;
            }
            int l0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            int l1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            if (__builtin_expect((l0 & l1) != 0xFF, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 4u;
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t kg = keys[base + lane];
                if (kg == target) { *out_val = vals[base + lane]; return 1; }
                if ((kg & ~GNO_V65_KEY_MASK) != g_hi) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
#if defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V65_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 3u;
            __m256i v_kg = _mm256_load_si256((const __m256i *)(keys + base));
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                *out_val = vals[base + (uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 3u;
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = keys[base + lane];
                if (kg == target) { *out_val = vals[base + lane]; return 1; }
                if ((kg & ~GNO_V65_KEY_MASK) != g_hi) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

static inline __attribute__((always_inline)) uint64_t pa65_read_with_parent_impl(
    const V65Workload *w, const PackedArena65 *pa, const PackedArena65 *parent_pa,
    uint32_t rk, uint32_t filter_gran, const int is_quad, const int parent_quad, const int ways16,
    int dense_ptr_fast
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    uint64_t pbit = 1ULL << (pg & 63u);
    uint32_t pword = pg >> 6;
    if (pa) {
        if (dense_ptr_fast) {
            if (__builtin_expect(pa->dense_cnt != 0u, 0)) {
                const uint64_t *dpv = pa->dense_ptrs[pg];
                if (dpv != NULL) return dpv[off];
            }
        } else if (__builtin_expect((pa->dense_bm[pword] & pbit) != 0ULL, 0)) {
            return pa->dense_pool[pa->emeta[pg].dense_idx_p1 - 1u].vals[off];
        }
        int may_hit;
        if (__builtin_expect(filter_gran == GNO_V65_FILTER_SECTOR64, 1)) {
            may_hit = (pa->sector_bm[pg] & (1ULL << (off >> 3))) != 0ULL;
        } else if (filter_gran == GNO_V65_FILTER_LINE128) {
            may_hit = (pa->sector_bm[pg] & (1ULL << (off >> 4))) != 0ULL;
        } else {
            may_hit = (pa->page_dirty_bm[pword] & pbit) != 0ULL;
        }
        if (may_hit) {
            uint64_t v = 0;
            if (pa65_sparse_probe_impl(pa, rk, &v, is_quad, ways16)) return v;
        }
    }
    if (parent_pa) {
        if (dense_ptr_fast) {
            if (__builtin_expect(parent_pa->dense_cnt != 0u, 0)) {
                const uint64_t *pdpv = parent_pa->dense_ptrs[pg];
                if (pdpv != NULL) return pdpv[off];
            }
        } else if (__builtin_expect((parent_pa->dense_bm[pword] & pbit) != 0ULL, 0)) {
            return parent_pa->dense_pool[parent_pa->emeta[pg].dense_idx_p1 - 1u].vals[off];
        }
        int may_hit;
        if (__builtin_expect(filter_gran == GNO_V65_FILTER_SECTOR64, 1)) {
            may_hit = (parent_pa->sector_bm[pg] & (1ULL << (off >> 3))) != 0ULL;
        } else if (filter_gran == GNO_V65_FILTER_LINE128) {
            may_hit = (parent_pa->sector_bm[pg] & (1ULL << (off >> 4))) != 0ULL;
        } else {
            may_hit = (parent_pa->page_dirty_bm[pword] & pbit) != 0ULL;
        }
        if (may_hit) {
            uint64_t v = 0;
            if (pa65_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) return v;
        }
    }
    return w->root_pages[pg][off];
}

static void pa65_copy_parent_page(uint64_t *dst_vals, uint32_t pg, const V65Workload *w,
                                  const PackedArena65 *parent_pa) {
    if (parent_pa) {
        uint32_t di = parent_pa->emeta[pg].dense_idx_p1;
        if (di != 0u) {
            memcpy(dst_vals, parent_pa->dense_pool[di - 1u].vals, GNO_V65_PAGE_BYTES);
        } else {
            memcpy(dst_vals, w->root_pages[pg], GNO_V65_PAGE_BYTES);
            if (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                for (uint32_t i = 0; i < parent_pa->count; i++) {
                    uint32_t s = parent_pa->dirty_slots[i];
                    uint32_t rk = parent_pa->keys[s] & GNO_V65_KEY_MASK;
                    if ((rk >> 9) == pg) dst_vals[rk & 511u] = parent_pa->vals[s];
                }
            }
        }
    } else {
        memcpy(dst_vals, w->root_pages[pg], GNO_V65_PAGE_BYTES);
    }
}

static void pa65_promote_page(PackedArena65 *a, uint32_t pg, const V65Workload *w,
                              const PackedArena65 *parent_pa) {
    if (a->dense_cnt >= GNO_V65_MAX_DENSE_POOL) return;
    uint32_t idx = a->dense_cnt;
    DensePage65 *dp = &a->dense_pool[idx];
    memset(dp->dirty_bm, 0, sizeof(dp->dirty_bm));
    memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
    dp->dirty_cnt = 0;
    dp->epoch_cnt = 0;

    pa65_copy_parent_page(dp->vals, pg, w, parent_pa);

    for (uint32_t i = 0; i < a->count; i++) {
        uint32_t s = a->dirty_slots[i];
        uint32_t rk = a->keys[s] & GNO_V65_KEY_MASK;
        if ((rk >> 9) == pg) {
            uint32_t off = rk & 511u;
            dp->vals[off] = a->vals[s];
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) { dp->dirty_bm[off >> 6] |= bit; dp->dirty_cnt++; }
            if ((a->epoch_bm[s >> 6u] & (1ULL << (s & 63u))) && !(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit; dp->epoch_cnt++;
            }
        }
    }
    a->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
    a->dense_ptrs[pg] = dp->vals;
    a->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
    a->dense_list[a->dense_cnt++] = (uint16_t)pg;
    a->pages_promoted++;
}

static inline __attribute__((always_inline)) void pa65_mark_insert_meta(
    PackedArena65 *a, ExecMeta65 *em, uint32_t slot, uint32_t pg, uint32_t off,
    const V65Workload *w, const PackedArena65 *parent_pa, uint32_t filter_gran
) {
    a->dirty_slots[a->count++] = slot;
    a->epoch_bm[slot >> 6u] |= (1ULL << (slot & 63u));
    a->epoch_slots[a->epoch_cnt++] = slot;
    uint32_t pe = ++em->epoch_cnt;
    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
    uint64_t pbit = 1ULL << (pg & 63u);
    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
        a->page_dirty_bm[pg >> 6] |= pbit;
        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
    }
    if (__builtin_expect(filter_gran == GNO_V65_FILTER_SECTOR64, 1)) {
        a->sector_bm[pg] |= (1ULL << (off >> 3));
    } else if (filter_gran == GNO_V65_FILTER_LINE128) {
        a->sector_bm[pg] |= (1ULL << (off >> 4));
    }
    uint32_t pd = ++em->dirty_cnt;
    if (pd == 1u) a->active_pages++;
    a->total_dirty_est++;
    if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
    if (__builtin_expect(should_promote_v65(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult), 0)) {
        pa65_promote_page(a, pg, w, parent_pa);
    }
}

static inline __attribute__((always_inline)) uint32_t pa65_exec_put_impl(
    PackedArena65 *a, uint32_t rk, uint64_t val, const V65Workload *w,
    const PackedArena65 *parent_pa, uint32_t filter_gran,
    int *existed, uint64_t *old_val, const int is_quad, const int ways16
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    ExecMeta65 *em = &a->emeta[pg];
    if (__builtin_expect(a->dense_cnt != 0u, 0)) {
        uint32_t di = em->dense_idx_p1;
        if (di != 0u) {
        DensePage65 *dp = &a->dense_pool[di - 1u];
        *existed = 1;
        *old_val = dp->vals[off];
        dp->vals[off] = val;
        uint64_t bit = 1ULL << (off & 63u);
        if (!(dp->dirty_bm[off >> 6] & bit)) {
            dp->dirty_bm[off >> 6] |= bit;
            dp->dirty_cnt++;
            a->total_dirty_est++;
            if (dp->dirty_cnt > a->max_pg_dirty) a->max_pg_dirty = dp->dirty_cnt;
        }
        if (!(dp->epoch_bm[off >> 6] & bit)) {
            dp->epoch_bm[off >> 6] |= bit;
            dp->epoch_cnt++;
            if (dp->epoch_cnt > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = dp->epoch_cnt;
        }
        return UINT32_MAX;
        }
    }

    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v65(rk, b_mask, a->hfn, ways16);
    uint32_t step = 1u;
    uint32_t *keys = a->keys;
    uint64_t *vals = a->vals;

    if (ways16) {
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_V65_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)hit);
                *existed = 1;
                *old_val = vals[slot];
                vals[slot] = val;
                uint64_t ebit = 1ULL << (slot & 63u);
                if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                    a->epoch_bm[slot >> 6u] |= ebit;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != 0xFFFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
                uint32_t slot = base + lane;
                keys[slot] = target;
                vals[slot] = val;
                *existed = 0;
                pa65_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V65_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m256i v0 = _mm256_load_si256((const __m256i *)(keys + base));
            __m256i v1 = _mm256_load_si256((const __m256i *)(keys + base + 8u));
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            unsigned hit = (unsigned)h0 | ((unsigned)h1 << 8u);
            if (hit) {
                uint32_t slot = base + (uint32_t)__builtin_ctz(hit);
                *existed = 1;
                *old_val = vals[slot];
                vals[slot] = val;
                uint64_t ebit = 1ULL << (slot & 63u);
                if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                    a->epoch_bm[slot >> 6u] |= ebit;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            unsigned l0 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            unsigned l1 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            unsigned live = l0 | (l1 << 8u);
            if (__builtin_expect(live != 0xFFFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((~live) & 0xFFFFu);
                uint32_t slot = base + lane;
                keys[slot] = target;
                vals[slot] = val;
                *existed = 0;
                pa65_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 4u;
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t slot = base + lane;
                uint32_t kg = keys[slot];
                if (kg == target) {
                    *existed = 1;
                    *old_val = vals[slot];
                    vals[slot] = val;
                    uint64_t ebit = 1ULL << (slot & 63u);
                    if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                        a->epoch_bm[slot >> 6u] |= ebit;
                        a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot;
                }
                if ((kg & ~GNO_V65_KEY_MASK) != g_hi) {
                    keys[slot] = target;
                    vals[slot] = val;
                    *existed = 0;
                    pa65_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                    return slot;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
#if defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V65_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 3u;
            __m256i v_kg = _mm256_load_si256((const __m256i *)(keys + base));
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)hit);
                *existed = 1;
                *old_val = vals[slot];
                vals[slot] = val;
                uint64_t ebit = 1ULL << (slot & 63u);
                if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                    a->epoch_bm[slot >> 6u] |= ebit;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFu));
                uint32_t slot = base + lane;
                keys[slot] = target;
                vals[slot] = val;
                *existed = 0;
                pa65_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 3u;
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t slot = base + lane;
                uint32_t kg = keys[slot];
                if (kg == target) {
                    *existed = 1;
                    *old_val = vals[slot];
                    vals[slot] = val;
                    uint64_t ebit = 1ULL << (slot & 63u);
                    if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                        a->epoch_bm[slot >> 6u] |= ebit;
                        a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot;
                }
                if ((kg & ~GNO_V65_KEY_MASK) != g_hi) {
                    keys[slot] = target;
                    vals[slot] = val;
                    *existed = 0;
                    pa65_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                    return slot;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

static inline __attribute__((always_inline)) void pa65_rec_put_impl(
    PackedArena65 *a, uint32_t rk, uint64_t val, uint32_t filter_gran, const int is_quad, const int ways16
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v65(rk, b_mask, a->hfn, ways16);
    uint32_t step = 1u;
    uint32_t *keys = a->keys;
    uint64_t *vals = a->vals;

    if (ways16) {
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_V65_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                vals[base + (uint32_t)__builtin_ctz((unsigned)hit)] = val;
                return;
            }
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != 0xFFFFu, 1)) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
                keys[slot] = target;
                vals[slot] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (__builtin_expect(filter_gran == GNO_V65_FILTER_SECTOR64, 1)) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_V65_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V65_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m256i v0 = _mm256_load_si256((const __m256i *)(keys + base));
            __m256i v1 = _mm256_load_si256((const __m256i *)(keys + base + 8u));
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            unsigned hit = (unsigned)h0 | ((unsigned)h1 << 8u);
            if (hit) {
                vals[base + (uint32_t)__builtin_ctz(hit)] = val;
                return;
            }
            unsigned l0 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            unsigned l1 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            unsigned live = l0 | (l1 << 8u);
            if (__builtin_expect(live != 0xFFFFu, 1)) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((~live) & 0xFFFFu);
                keys[slot] = target;
                vals[slot] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (__builtin_expect(filter_gran == GNO_V65_FILTER_SECTOR64, 1)) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_V65_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 4u;
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t slot = base + lane;
                uint32_t kg = keys[slot];
                if (kg == target) { vals[slot] = val; return; }
                if ((kg & ~GNO_V65_KEY_MASK) != g_hi) {
                    keys[slot] = target; vals[slot] = val;
                    uint32_t pg = rk >> 9;
                    uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                        a->page_dirty_bm[pg >> 6] |= pbit;
                        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                    }
                    if (filter_gran == GNO_V65_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_V65_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
#if defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V65_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 3u;
            __m256i v_kg = _mm256_load_si256((const __m256i *)(keys + base));
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                vals[base + (uint32_t)__builtin_ctz((unsigned)hit)] = val;
                return;
            }
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFu));
                keys[slot] = target;
                vals[slot] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (__builtin_expect(filter_gran == GNO_V65_FILTER_SECTOR64, 1)) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_V65_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 3u;
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t slot = base + lane;
                uint32_t kg = keys[slot];
                if (kg == target) { vals[slot] = val; return; }
                if ((kg & ~GNO_V65_KEY_MASK) != g_hi) {
                    keys[slot] = target; vals[slot] = val;
                    uint32_t pg = rk >> 9;
                    uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                        a->page_dirty_bm[pg >> 6] |= pbit;
                        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                    }
                    if (filter_gran == GNO_V65_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_V65_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

static inline uint32_t pa65_total_unique_dirty(const PackedArena65 *pa) {
    uint32_t total = 0;
    if (pa->dense_cnt == 0u) return pa->count;
    for (uint32_t i = 0; i < pa->count; i++) {
        uint32_t s = pa->dirty_slots[i];
        uint32_t rk = pa->keys[s] & GNO_V65_KEY_MASK;
        if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) total++;
    }
    for (uint32_t i = 0; i < pa->dense_cnt; i++) total += pa->dense_pool[i].dirty_cnt;
    return total;
}

/* Lock-free segmented IPC descriptor ring */
typedef struct Kv16RingSeg {
    GnoV65IpcDesc      *descs;
    uint32_t            count;
    struct Kv16RingSeg *next;
} Kv16RingSeg;

typedef struct {
    Kv16RingSeg *head;
    Kv16RingSeg *tail;
    uint32_t     seg_cap;
} Kv16Ring;

static void kv16_ring_init(Kv16Ring *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    Kv16RingSeg *s = (Kv16RingSeg *)calloc(1, sizeof(Kv16RingSeg));
    s->descs = (GnoV65IpcDesc *)malloc(r->seg_cap * sizeof(GnoV65IpcDesc));
    r->head = r->tail = s;
}

static inline void kv16_ring_push(Kv16Ring *r, const GnoV65IpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        Kv16RingSeg *ns = (Kv16RingSeg *)calloc(1, sizeof(Kv16RingSeg));
        ns->descs = (GnoV65IpcDesc *)malloc(r->seg_cap * sizeof(GnoV65IpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}

static void kv16_ring_free(Kv16Ring *r) {
    Kv16RingSeg *s = r->head;
    while (s) {
        Kv16RingSeg *nx = s->next;
        free(s->descs); free(s);
        s = nx;
    }
}

/* Zero-Allocation Persistent Checkpoint Slab */
typedef struct {
    uint32_t raw_key;
    uint64_t val;
} Kv16CkptRec;

typedef struct {
    Kv16CkptRec *recs;
    uint32_t     len;
    int          heap_owned;
} Kv16CkptSeg;

typedef struct {
    Kv16CkptSeg  segs[GNO_V65_NUM_CKPTS + 1u];
    uint32_t     num_segs;
    uint32_t     total_recs;
    uint32_t     max_pg_dirty_hint;
    uint32_t     active_pages_hint;
    uint64_t     compactions;
    uint64_t     written_bytes;
    uint64_t     alloc_calls;
    Kv16CkptRec *slab_base;
    uint32_t     slab_cap;
    uint32_t     slab_used;
} Kv16CkptChain;

static void kv16_ckpt_reset_chain(Kv16CkptChain *c) {
    for (uint32_t i = 0; i < c->num_segs; i++) {
        if (c->segs[i].heap_owned) free(c->segs[i].recs);
    }
    c->num_segs = 0;
    c->total_recs = 0;
    c->max_pg_dirty_hint = 0;
    c->active_pages_hint = 0;
    c->slab_used = 0;
}

static inline Kv16CkptRec *kv16_ckpt_alloc(Kv16CkptChain *c, uint32_t count, int *out_heap) {
    uint32_t n = count ? count : 1u;
    if (__builtin_expect(c->slab_base != NULL && (c->slab_used + n) <= c->slab_cap, 1)) {
        Kv16CkptRec *p = c->slab_base + c->slab_used;
        c->slab_used += n;
        *out_heap = 0;
        return p;
    }
    c->alloc_calls++;
    *out_heap = 1;
    return (Kv16CkptRec *)malloc(n * sizeof(Kv16CkptRec));
}

static void kv16_ckpt_emit(Kv16CkptChain *c, PackedArena65 *pa, uint32_t rho_thresh_pct, uint32_t ckpt_pf) {
    uint32_t k_unique = 0, k_epoch = 0;
    if (pa->dense_cnt == 0u) {
        k_unique = pa->count;
        k_epoch = pa->epoch_cnt;
    } else {
        for (uint32_t i = 0; i < pa->count; i++) {
            uint32_t s = pa->dirty_slots[i];
            uint32_t rk = pa->keys[s] & GNO_V65_KEY_MASK;
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_unique++;
        }
        for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
            uint32_t s = pa->epoch_slots[i];
            uint32_t rk = pa->keys[s] & GNO_V65_KEY_MASK;
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_epoch++;
        }
        for (uint32_t i = 0; i < pa->dense_cnt; i++) {
            DensePage65 *dp = &pa->dense_pool[i];
            k_unique += dp->dirty_cnt;
            k_epoch += dp->epoch_cnt;
        }
    }

    uint32_t prosp = c->total_recs + k_epoch;
    uint32_t rho_pct = (k_unique > 0u) ? (uint32_t)(((uint64_t)prosp * 100ULL) / (uint64_t)k_unique) : 100u;
    int do_compact = (c->total_recs > 0u && rho_pct >= rho_thresh_pct);

    if (do_compact) {
        kv16_ckpt_reset_chain(c);
        int heap_owned = 0;
        Kv16CkptRec *buf = kv16_ckpt_alloc(c, k_unique, &heap_owned);
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->count; i++) {
                if (ckpt_pf && (i + 4u) < pa->count) {
                    uint32_t ns = pa->dirty_slots[i + 4u];
                    __builtin_prefetch(&pa->keys[ns], 0, 1);
                    __builtin_prefetch(&pa->vals[ns], 0, 1);
                }
                uint32_t s = pa->dirty_slots[i];
                buf[idx].raw_key = pa->keys[s] & GNO_V65_KEY_MASK;
                buf[idx].val = pa->vals[s];
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t s = pa->dirty_slots[i];
                uint32_t rk = pa->keys[s] & GNO_V65_KEY_MASK;
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    buf[idx].raw_key = rk; buf[idx].val = pa->vals[s]; idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage65 *dp = &pa->dense_pool[i];
                for (uint32_t b = 0; b < 8u; b++) {
                    uint64_t m = dp->dirty_bm[b];
                    while (m) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(m);
                        uint32_t off = (b << 6) | bit;
                        buf[idx].raw_key = (pg << 9) | off; buf[idx].val = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->segs[0].recs = buf; c->segs[0].len = idx; c->segs[0].heap_owned = heap_owned;
        c->num_segs = 1u; c->total_recs = idx;
        c->max_pg_dirty_hint = pa->max_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->compactions++;
        c->written_bytes += (uint64_t)idx * 16ULL;
    } else {
        int heap_owned = 0;
        Kv16CkptRec *buf = kv16_ckpt_alloc(c, k_epoch, &heap_owned);
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                if (ckpt_pf && (i + 4u) < pa->epoch_cnt) {
                    uint32_t ns = pa->epoch_slots[i + 4u];
                    __builtin_prefetch(&pa->keys[ns], 0, 1);
                    __builtin_prefetch(&pa->vals[ns], 0, 1);
                }
                uint32_t s = pa->epoch_slots[i];
                buf[idx].raw_key = pa->keys[s] & GNO_V65_KEY_MASK;
                buf[idx].val = pa->vals[s];
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t s = pa->epoch_slots[i];
                uint32_t rk = pa->keys[s] & GNO_V65_KEY_MASK;
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    buf[idx].raw_key = rk; buf[idx].val = pa->vals[s]; idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage65 *dp = &pa->dense_pool[i];
                if (dp->epoch_cnt == 0u) continue;
                for (uint32_t b = 0; b < 8u; b++) {
                    uint64_t m = dp->epoch_bm[b];
                    while (m) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(m);
                        uint32_t off = (b << 6) | bit;
                        buf[idx].raw_key = (pg << 9) | off; buf[idx].val = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->segs[c->num_segs].recs = buf; c->segs[c->num_segs].len = idx; c->segs[c->num_segs].heap_owned = heap_owned;
        c->num_segs++;
        c->total_recs += idx;
        c->max_pg_dirty_hint += pa->max_epoch_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->written_bytes += (uint64_t)idx * 16ULL;
    }

    if (pa->epoch_cnt > 0u) {
        pa65_clear_epoch_bm(pa);
        for (uint32_t i = 0; i < pa->touched_cnt; i++) {
            pa->emeta[pa->touched_pages[i]].epoch_cnt = 0u;
        }
    }
    pa->max_epoch_pg_dirty = 0;
    for (uint32_t i = 0; i < pa->dense_cnt; i++) {
        DensePage65 *dp = &pa->dense_pool[i];
        memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
        dp->epoch_cnt = 0;
    }
}

typedef struct {
    const V65Workload *w;
    GnoV65Config       cfg;
    uint32_t           mode;
    uint32_t           filter_gran;
    uint32_t           ways16;
    PackedArena65     *gen1_pa[GNO_V65_GEN1_END];
    GnoV65CapEntry    *caps[GNO_V65_GEN1_END];
    uint32_t           cap_cnt[GNO_V65_GEN1_END];
    Kv16Ring           rings[GNO_V65_NUM_ASIDS];
    Kv16CkptChain      chains[GNO_V65_NUM_ASIDS];

    uint32_t           dag_q[32];
    _Atomic uint32_t   dag_ready[32];
    _Atomic uint32_t   dag_head;
    _Atomic uint32_t   dag_tail;
    _Atomic uint32_t   dag_done;
    _Atomic uint64_t   p0_dirty_sum;
    _Atomic uint64_t   p0_active_pages_sum;
    _Atomic uint32_t   p0_done_cnt;

    _Atomic uint32_t   rec_next_asid;
    uint64_t           asid_rec_xor[GNO_V65_NUM_ASIDS];
    uint64_t           asid_rec_promoted[GNO_V65_NUM_ASIDS];
    uint64_t           asid_pass0_skips[GNO_V65_NUM_ASIDS];
    uint64_t           asid_filter_ipc_skips[GNO_V65_NUM_ASIDS];
    uint64_t           asid_filter_rec_skips[GNO_V65_NUM_ASIDS];
    uint64_t           asid_slot_undos[GNO_V65_NUM_ASIDS];
    uint64_t           asid_adaptive_quad[GNO_V65_NUM_ASIDS];

    uint64_t asid_read_xor[GNO_V65_NUM_ASIDS];
    uint64_t asid_ipc_xor[GNO_V65_NUM_ASIDS];
    uint64_t asid_faults[GNO_V65_NUM_ASIDS];
    uint64_t asid_cap_faults[GNO_V65_NUM_ASIDS];
    uint64_t asid_comm_w[GNO_V65_NUM_ASIDS];
    uint64_t asid_abort_w[GNO_V65_NUM_ASIDS];
    uint64_t asid_ipc_comm[GNO_V65_NUM_ASIDS];
    uint64_t asid_ipc_abort[GNO_V65_NUM_ASIDS];
    uint64_t asid_exec_promoted[GNO_V65_NUM_ASIDS];
    double   asid_ipc_us[GNO_V65_NUM_ASIDS];
    double   asid_ckpt_us[GNO_V65_NUM_ASIDS];
} V65Shared;

static inline uint32_t predict_recs_v65(const V65Shared *sh, uint32_t asid) {
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 2048u;
    double avg_dirty = (double)atomic_load_explicit(&sh->p0_dirty_sum, memory_order_relaxed) / (double)done;
    double ratio = (double)sh->w->p1_len[asid] / (double)(sh->w->p0_len[1] ? sh->w->p0_len[1] : 1u);
    double pred = avg_dirty * pow(ratio > 0.1 ? ratio : 0.1, 0.85) * ((double)sh->cfg.headroom_pct / 100.0);
    return (uint32_t)pred + 64u;
}

static inline uint32_t resolve_quad_v65(const V65Shared *sh) {
    if (sh->cfg.probe_step_mode == GNO_V65_PROBE_LINEAR) return 0u;
    if (sh->cfg.probe_step_mode == GNO_V65_PROBE_QUAD) return 1u;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 0u;
    uint64_t avg_active = atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
    return (avg_active < 640ULL) ? 1u : 0u;
}

static inline void dag_enqueue_v65(V65Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

typedef struct {
    uint32_t raw_key;
    uint32_t slot;
    int      existed;
    uint64_t old_val;
} Kv16Undo;

static inline __attribute__((always_inline)) void exec_phase0_loop_impl65(
    V65Shared *sh, uint32_t a, PackedArena65 *pa, const int is_quad, const int ways16
) {
    const V65Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p0_len[a];
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t msg_seq = 0;

    Kv16Undo undo[GNO_V65_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, slot_undos = 0;
    double t_ipc = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_V65_TX_BATCH, tx++) {
        uint32_t end = base + GNO_V65_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0, rcnt = 0;
        uint32_t rkeys[GNO_V65_TX_BATCH + 8u];
        uint32_t bm_cfg = sh->cfg.batch_read_mix;
        int batch_mix = (bm_cfg == GNO_V65_BATCHMIX_ALWAYS) || (bm_cfg == GNO_V65_BATCHMIX_DUALGATE && pa->dense_cnt == 0u && pa->bucket_mask >= 63u);
        int dp_fast = (int)sh->cfg.dense_ptr_fast;
        uint32_t pf_dist = (pa->dense_cnt == 0u && pa->bucket_mask >= 63u) ? sh->cfg.prefetch_dist : 0u;
        for (uint32_t i = base; i < end; i++) {
            if (pf_dist > 0u && (i + pf_dist) < end) {
                const V65Op *pf = &w->p0_ops[a][i + pf_dist];
                uint32_t pf_rk = pf->raw_key;
                uint32_t pf_pg = pf_rk >> 9;
                uint32_t pf_b = hash_bucket_v65(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                int is_w = (pf->op == GNO_V65_OP_WRITE);
                if (is_w) {
                    __builtin_prefetch(pa->keys + pf_b, 1, 3);
                    __builtin_prefetch(&pa->sector_bm[pf_pg], 1, 3);
                } else {
                    __builtin_prefetch(pa->keys + pf_b, 0, 3);
                    __builtin_prefetch(&pa->sector_bm[pf_pg], 0, 3);
                    __builtin_prefetch(&w->root_pages[pf_pg][pf_rk & 511u], 0, 1);
                }
            }
            const V65Op *op = &w->p0_ops[a][i];
            uint32_t pg = op->raw_key >> 9;
            if (op->op == GNO_V65_OP_WRITE) {
                if (__builtin_expect(!(w->page_perms[pg] & GNO_V65_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa65_exec_put_impl(pa, op->raw_key, op->val, w, NULL, fgran, &ex, &ov, is_quad, ways16);
                    undo[ulen].raw_key = op->raw_key;
                    undo[ulen].slot = slot;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = pa65_read_with_parent_impl(w, pa, NULL, op->raw_key, fgran, is_quad, 0, ways16, dp_fast);
                if (batch_mix) {
                    rkeys[rcnt++] = op->raw_key;
                    read_xor ^= v;
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
                }
            }
        }
        if (batch_mix && rcnt > 0u) {
            read_xor ^= xor_read_keys_batch_v65((uint64_t)a << 32, rkeys, rcnt, (int)sh->cfg.use_avx512_mix);
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint64_t rv = undo[u].existed ? undo[u].old_val : w->root_pages[pg][off];
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) {
                    pa->dense_pool[di - 1u].vals[off] = rv;
                } else {
                    pa->vals[undo[u].slot] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen; ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key65(&w->p0_ops[a][base], end - base, m);
                uint32_t cid = sh->cap_cnt[a]++;
                uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_V65_CAP_CONSUME : (GNO_V65_CAP_R | GNO_V65_CAP_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a; sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_V65_SLICE_WORDS; sh->caps[a][cid].perms = perms;
                sh->caps[a][cid].gen_tag = gtag; sh->caps[a][cid].revoked = 0u;

                GnoV65IpcDesc d;
                d.cap_id = cid; d.sender_asid = a; d.base_key = bk;
                d.slice_words = GNO_V65_SLICE_WORDS; d.gen_tag = gtag;
                kv16_ring_push(&sh->rings[dst], &d);

                if ((msg_seq % 16u) == 5u) { sh->caps[a][cid].revoked = 1u; sh->caps[a][cid].gen_tag++; }
                ipc_comm++; msg_seq++;
            }
            t_ipc += (now_us() - ti0);
        }
    }

    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_ipc_comm[a] += ipc_comm;
    sh->asid_ipc_abort[a] += ipc_abort;
    sh->asid_ipc_us[a] += t_ipc;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
}

static __attribute__((noinline)) void exec_p0_w8_lin(V65Shared *sh, uint32_t a, PackedArena65 *pa)  { exec_phase0_loop_impl65(sh, a, pa, 0, 0); }
static __attribute__((noinline)) void exec_p0_w8_quad(V65Shared *sh, uint32_t a, PackedArena65 *pa) { exec_phase0_loop_impl65(sh, a, pa, 1, 0); }
static __attribute__((noinline)) void exec_p0_w16_lin(V65Shared *sh, uint32_t a, PackedArena65 *pa) { exec_phase0_loop_impl65(sh, a, pa, 0, 1); }
static __attribute__((noinline)) void exec_p0_w16_quad(V65Shared *sh, uint32_t a, PackedArena65 *pa){ exec_phase0_loop_impl65(sh, a, pa, 1, 1); }

static void exec_phase0_v65(V65Shared *sh, uint32_t a) {
    PackedArena65 *pa = sh->gen1_pa[a];
    uint32_t est_w = (sh->w->p0_len[a] * 60u) / 100u + 64u;
    uint32_t p0_quad = (sh->cfg.probe_step_mode == GNO_V65_PROBE_QUAD) ? 1u : 0u;
    pa65_reset(pa, sh->cfg.hash_fn, est_w, sh->cfg.promote_thresh, sh->cfg.skew_mult, sh->cfg.load_factor_pct, p0_quad, sh->ways16);
    if (sh->ways16) {
        if (p0_quad) exec_p0_w16_quad(sh, a, pa);
        else         exec_p0_w16_lin(sh, a, pa);
    } else {
        if (p0_quad) exec_p0_w8_quad(sh, a, pa);
        else         exec_p0_w8_lin(sh, a, pa);
    }

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, pa65_total_unique_dirty(pa), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    uint32_t c0 = 6u + 2u * (a - 1u);
    dag_enqueue_v65(sh, a);
    dag_enqueue_v65(sh, c0);
    dag_enqueue_v65(sh, c0 + 1u);
}

static inline __attribute__((always_inline)) void exec_phase1_tx_loop_impl65(
    V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *parent_pa,
    const int is_quad, const int parent_quad, const int ways16
) {
    const V65Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_V65_NUM_CKPTS;
    if (epoch_len < GNO_V65_TX_BATCH) epoch_len = GNO_V65_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;

    Kv16Undo undo[GNO_V65_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, slot_undos = 0;
    double t_ckpt = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_V65_TX_BATCH, tx++) {
        uint32_t end = base + GNO_V65_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0, rcnt = 0;
        uint32_t rkeys[GNO_V65_TX_BATCH + 8u];
        uint32_t bm_cfg = sh->cfg.batch_read_mix;
        int batch_mix = (bm_cfg == GNO_V65_BATCHMIX_ALWAYS) || (bm_cfg == GNO_V65_BATCHMIX_DUALGATE && pa->dense_cnt == 0u && parent_pa->dense_cnt == 0u && pa->bucket_mask >= 63u);
        int dp_fast = (int)sh->cfg.dense_ptr_fast;
        uint32_t pf_dist = (pa->dense_cnt == 0u && pa->bucket_mask >= 63u) ? sh->cfg.prefetch_dist : 0u;
        for (uint32_t i = base; i < end; i++) {
            if (pf_dist > 0u && (i + pf_dist) < end) {
                const V65Op *pf = &w->p1_ops[a][i + pf_dist];
                uint32_t pf_rk = pf->raw_key;
                uint32_t pf_pg = pf_rk >> 9;
                uint32_t pf_b = hash_bucket_v65(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                int is_w = (pf->op == GNO_V65_OP_WRITE);
                if (is_w) {
                    __builtin_prefetch(pa->keys + pf_b, 1, 3);
                    __builtin_prefetch(&pa->sector_bm[pf_pg], 1, 3);
                } else {
                    __builtin_prefetch(pa->keys + pf_b, 0, 3);
                    __builtin_prefetch(&pa->sector_bm[pf_pg], 0, 3);
                    __builtin_prefetch(&w->root_pages[pf_pg][pf_rk & 511u], 0, 1);
                    if (sh->cfg.p1_parent_pf) {
                        __builtin_prefetch(&parent_pa->sector_bm[pf_pg], 0, 3);
                        if (parent_pa->bucket_mask >= 63u) {
                            uint32_t ppf_b = hash_bucket_v65(pf_rk, parent_pa->bucket_mask, parent_pa->hfn, ways16) << (ways16 ? 4u : 3u);
                            __builtin_prefetch(parent_pa->keys + ppf_b, 0, 3);
                        }
                    }
                }
            }
            const V65Op *op = &w->p1_ops[a][i];
            uint32_t pg = op->raw_key >> 9;
            if (op->op == GNO_V65_OP_WRITE) {
                if (__builtin_expect(!(w->page_perms[pg] & GNO_V65_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa65_exec_put_impl(pa, op->raw_key, op->val, w, parent_pa, fgran, &ex, &ov, is_quad, ways16);
                    undo[ulen].raw_key = op->raw_key;
                    undo[ulen].slot = slot;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = pa65_read_with_parent_impl(w, pa, parent_pa, op->raw_key, fgran, is_quad, parent_quad, ways16, dp_fast);
                if (batch_mix) {
                    rkeys[rcnt++] = op->raw_key;
                    read_xor ^= v;
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
                }
            }
        }
        if (batch_mix && rcnt > 0u) {
            read_xor ^= xor_read_keys_batch_v65((uint64_t)a << 32, rkeys, rcnt, (int)sh->cfg.use_avx512_mix);
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint64_t rv = undo[u].existed
                    ? undo[u].old_val
                    : pa65_read_with_parent_impl(w, NULL, parent_pa, rk, fgran, is_quad, parent_quad, ways16, dp_fast);
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) {
                    pa->dense_pool[di - 1u].vals[off] = rv;
                } else {
                    pa->vals[undo[u].slot] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_V65_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            kv16_ckpt_emit(&sh->chains[a], pa, sh->cfg.rho_thresh_pct, sh->cfg.ckpt_pf);
            t_ckpt += (now_us() - tc0);
            ckpts_done++; next_ckpt += epoch_len;
        }
    }

    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_ckpt_us[a] += t_ckpt;
}

static __attribute__((noinline)) void exec_p1_w8_ll(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl65(sh, a, pa, p, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_ql(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl65(sh, a, pa, p, 1, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_qq(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl65(sh, a, pa, p, 1, 1, 0); }
static __attribute__((noinline)) void exec_p1_w16_ll(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl65(sh, a, pa, p, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_ql(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl65(sh, a, pa, p, 1, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_qq(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl65(sh, a, pa, p, 1, 1, 1); }

static inline __attribute__((always_inline)) void exec_ipc_consume_impl65(
    V65Shared *sh, uint32_t a, const int ways16
) {
    const V65Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint64_t ipc_xor = 0, cap_faults = 0, ipc_chunks_skipped = 0;
    double ti0 = now_us();

    uint32_t ipc_pf = sh->cfg.prefetch_dist;
    for (Kv16RingSeg *seg = sh->rings[a].head; seg; seg = seg->next) {
        for (uint32_t m = 0; m < seg->count; m++) {
            if (ipc_pf > 0u && (m + 2u) < seg->count) {
                const GnoV65IpcDesc *nd = &seg->descs[m + 2u];
                uint32_t npg = nd->base_key >> 9;
                uint32_t noff = nd->base_key & 511u;
                const uint64_t *nrp = w->root_pages[npg] + noff;
                __builtin_prefetch(nrp, 0, 0);
                __builtin_prefetch(nrp + 16, 0, 0);
                __builtin_prefetch(nrp + 32, 0, 0);
                __builtin_prefetch(nrp + 48, 0, 0);
            }
            const GnoV65IpcDesc *d = &seg->descs[m];
            const GnoV65CapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
            if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_V65_CAP_R)) {
                cap_faults++;
                continue;
            }
            uint64_t acc = 0;
            uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
            uint32_t pg = d->base_key >> 9;
            uint32_t off = d->base_key & 511u;
            const PackedArena65 *spa = sh->gen1_pa[d->sender_asid];
            int sq = spa->use_quad ? 1 : 0;
            if (__builtin_expect((spa->dense_bm[pg >> 6] & (1ULL << (pg & 63u))) != 0ULL, 0)) {
                uint32_t sdi = spa->emeta[pg].dense_idx_p1;
                acc = xor_slice_n_v65(key_hi, d->base_key, &spa->dense_pool[sdi - 1u].vals[off], GNO_V65_SLICE_WORDS, (int)sh->cfg.use_avx512_mix);
            } else if (fgran == GNO_V65_FILTER_SECTOR64) {
                uint32_t sbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 3)) & 0xFFULL);
                const uint64_t *rp = w->root_pages[pg];
                if (sbm == 0u) {
                    ipc_chunks_skipped += 8ULL;
                    acc = xor_slice_n_v65(key_hi, d->base_key, &rp[off], GNO_V65_SLICE_WORDS, (int)sh->cfg.use_avx512_mix);
                } else {
                    for (uint32_t c = 0; c < 8u; c++) {
                        uint32_t coff = off + (c << 3);
                        uint32_t cbase = d->base_key + (c << 3);
                        if (!(sbm & (1u << c))) {
                            ipc_chunks_skipped++;
                            acc ^= xor_slice_n_v65(key_hi, cbase, &rp[coff], 8u, (int)sh->cfg.use_avx512_mix);
                        } else if (sh->cfg.ipc_zmm8 && sh->cfg.use_avx512_mix) {
                            uint64_t v_tmp[8];
                            if (sq) {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 1, ways16)) v = rp[coff + j];
                                    v_tmp[j] = v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 0, ways16)) v = rp[coff + j];
                                    v_tmp[j] = v;
                                }
                            }
                            acc ^= xor_slice_n_v65(key_hi, cbase, v_tmp, 8u, 1);
                        } else if (sq) {
                            for (uint32_t j = 0; j < 8u; j++) {
                                uint64_t v = 0;
                                if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 1, ways16)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        } else {
                            for (uint32_t j = 0; j < 8u; j++) {
                                uint64_t v = 0;
                                if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 0, ways16)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        }
                    }
                }
            } else if (fgran == GNO_V65_FILTER_LINE128) {
                uint32_t lbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 4)) & 0xFULL);
                const uint64_t *rp = w->root_pages[pg];
                if (lbm == 0u) {
                    ipc_chunks_skipped += 4ULL;
                    acc = xor_slice_n_v65(key_hi, d->base_key, &rp[off], GNO_V65_SLICE_WORDS, (int)sh->cfg.use_avx512_mix);
                } else {
                    for (uint32_t c = 0; c < 4u; c++) {
                        uint32_t coff = off + (c << 4);
                        uint32_t cbase = d->base_key + (c << 4);
                        if (!(lbm & (1u << c))) {
                            ipc_chunks_skipped++;
                            acc ^= xor_slice_n_v65(key_hi, cbase, &rp[coff], 16u, (int)sh->cfg.use_avx512_mix);
                        } else if (sh->cfg.ipc_zmm8 && sh->cfg.use_avx512_mix) {
                            uint64_t v_tmp[16];
                            if (sq) {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 1, ways16)) v = rp[coff + j];
                                    v_tmp[j] = v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 0, ways16)) v = rp[coff + j];
                                    v_tmp[j] = v;
                                }
                            }
                            acc ^= xor_slice_n_v65(key_hi, cbase, v_tmp, 16u, 1);
                        } else if (sq) {
                            for (uint32_t j = 0; j < 16u; j++) {
                                uint64_t v = 0;
                                if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 1, ways16)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        } else {
                            for (uint32_t j = 0; j < 16u; j++) {
                                uint64_t v = 0;
                                if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 0, ways16)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        }
                    }
                }
            } else if (!(spa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                acc = xor_slice_n_v65(key_hi, d->base_key, &w->root_pages[pg][off], GNO_V65_SLICE_WORDS, (int)sh->cfg.use_avx512_mix);
            } else {
                for (uint32_t j = 0; j < GNO_V65_SLICE_WORDS; j++) {
                    uint64_t v = sq
                        ? pa65_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_V65_FILTER_PAGE, 0, 1, ways16, (int)sh->cfg.dense_ptr_fast)
                        : pa65_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_V65_FILTER_PAGE, 0, 0, ways16, (int)sh->cfg.dense_ptr_fast);
                    acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ v;
                }
            }
            ipc_xor ^= acc;
        }
    }
    sh->asid_ipc_xor[a] ^= ipc_xor;
    sh->asid_cap_faults[a] += cap_faults;
    sh->asid_filter_ipc_skips[a] += ipc_chunks_skipped;
    sh->asid_ipc_us[a] += (now_us() - ti0);
}

static __attribute__((noinline)) void exec_ipc_w8(V65Shared *sh, uint32_t a)  { exec_ipc_consume_impl65(sh, a, 0); }
static __attribute__((noinline)) void exec_ipc_w16(V65Shared *sh, uint32_t a) { exec_ipc_consume_impl65(sh, a, 1); }

static void exec_phase1_v65(V65Shared *sh, uint32_t a, PackedArena65 *pa) {
    const V65Workload *w = sh->w;
    uint32_t parent_idx = (a >= GNO_V65_GEN1_END) ? (1u + (a - GNO_V65_GEN1_END) / 2u) : a;
    const PackedArena65 *parent_pa = sh->gen1_pa[parent_idx];
    int p_quad = parent_pa->use_quad ? 1 : 0;

    if (a >= GNO_V65_GEN1_END) {
        if (sh->ways16) exec_ipc_w16(sh, a);
        else            exec_ipc_w8(sh, a);
    }

    uint32_t expected = predict_recs_v65(sh, a);
    uint32_t safe_exp = expected * 2u;
    uint32_t cap_writes = (w->p1_len[a] * 60u) / 100u + 64u;
    if (safe_exp > cap_writes) safe_exp = cap_writes;
    uint32_t use_quad = resolve_quad_v65(sh);
    if (sh->cfg.probe_step_mode == GNO_V65_PROBE_ADAPTIVE && use_quad) {
        sh->asid_adaptive_quad[a]++;
    }
    pa65_reset(pa, sh->cfg.hash_fn, safe_exp, sh->cfg.promote_thresh, sh->cfg.skew_mult,
               sh->cfg.load_factor_pct, use_quad, sh->ways16);

    if (sh->ways16) {
        if (!use_quad)     exec_p1_w16_ll(sh, a, pa, parent_pa);
        else if (!p_quad)  exec_p1_w16_ql(sh, a, pa, parent_pa);
        else               exec_p1_w16_qq(sh, a, pa, parent_pa);
    } else {
        if (!use_quad)     exec_p1_w8_ll(sh, a, pa, parent_pa);
        else if (!p_quad)  exec_p1_w8_ql(sh, a, pa, parent_pa);
        else               exec_p1_w8_qq(sh, a, pa, parent_pa);
    }
}

static void exec_dag_loop_v65(V65Shared *sh, PackedArena65 *pa) {
    const uint32_t total_tasks = 20u;
    while (1) {
        if (atomic_load_explicit(&sh->dag_done, memory_order_acquire) >= total_tasks) break;
        uint32_t head = atomic_load_explicit(&sh->dag_head, memory_order_acquire);
        uint32_t tail = atomic_load_explicit(&sh->dag_tail, memory_order_acquire);
        if (head >= tail) { sched_yield(); continue; }
        if (atomic_compare_exchange_weak_explicit(&sh->dag_head, &head, head + 1u,
                                                  memory_order_acq_rel, memory_order_relaxed)) {
            while (!atomic_load_explicit(&sh->dag_ready[head], memory_order_acquire)) {}
            uint32_t task = sh->dag_q[head];
            if (task & 0x100u) exec_phase0_v65(sh, task & 0xFFu);
            else exec_phase1_v65(sh, task, pa);
            atomic_fetch_add_explicit(&sh->dag_done, 1u, memory_order_release);
        }
    }
}

static inline __attribute__((always_inline)) void recover_asid_body_impl65(
    V65Shared *sh, uint32_t a, PackedArena65 *arena, const PackedArena65 *parent_pa,
    const int is_quad, const int parent_quad, const int ways16
) {
    const V65Workload *w = sh->w;
    const Kv16CkptChain *ch = &sh->chains[a];
    uint32_t fgran = sh->filter_gran;
    uint64_t promoted = 0, pass0_skipped = 0, rec_probes_skipped = 0;

    int can_promote = (sh->cfg.pre_promote_rec && sh->cfg.promote_thresh < 512u &&
                       should_promote_v65(ch->max_pg_dirty_hint, ch->total_recs, ch->active_pages_hint,
                                          sh->cfg.promote_thresh, sh->cfg.skew_mult));

    if (!can_promote) {
        pass0_skipped = 1ULL;
    } else {
        uint16_t pg_cnt[GNO_V65_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_V65_NUM_PAGES];
        uint32_t touched_cnt = 0;
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Kv16CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t pg = recs[i].raw_key >> 9;
                if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                pg_cnt[pg]++;
            }
        }
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (should_promote_v65(pg_cnt[pg], ch->total_recs, touched_cnt, sh->cfg.promote_thresh, sh->cfg.skew_mult) &&
                arena->dense_cnt < GNO_V65_MAX_DENSE_POOL) {
                uint32_t idx = arena->dense_cnt;
                DensePage65 *dp = &arena->dense_pool[idx];
                pa65_copy_parent_page(dp->vals, pg, w, parent_pa);
                arena->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
                arena->dense_ptrs[pg] = dp->vals;
                arena->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
                arena->dense_list[arena->dense_cnt++] = (uint16_t)pg;
                promoted++;
            }
        }
    }

    uint32_t pf_dist = sh->cfg.prefetch_dist;
    int use_avx512 = (int)sh->cfg.use_avx512_mix;
    if (arena->dense_cnt == 0u) {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Kv16CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                if (pf_dist > 0u && (i + pf_dist) < len) {
                    uint32_t pf_rk = recs[i + pf_dist].raw_key;
                    uint32_t pf_b = hash_bucket_v65(pf_rk, arena->bucket_mask, arena->hfn, ways16) << (ways16 ? 4u : 3u);
                    __builtin_prefetch(arena->keys + pf_b, 1, 1);
                    __builtin_prefetch(arena->vals + pf_b, 1, 1);
                }
                pa65_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, is_quad, ways16);
            }
        }
    } else {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Kv16CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t rk = recs[i].raw_key;
                uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                if (di != 0u) arena->dense_pool[di - 1u].vals[rk & 511u] = recs[i].val;
                else pa65_rec_put_impl(arena, rk, recs[i].val, fgran, is_quad, ways16);
            }
        }
    }

    uint64_t rxor = 0;
    uint32_t shift = (fgran == GNO_V65_FILTER_SECTOR64) ? 3u : 4u;
    for (uint32_t blk = 0; blk < (GNO_V65_NUM_PAGES / 64u); blk++) {
        uint64_t a_dbm = arena->dense_bm[blk];
        uint64_t a_sbm = arena->page_dirty_bm[blk];
        uint64_t p_dbm = parent_pa->dense_bm[blk];
        uint64_t p_sbm = parent_pa->page_dirty_bm[blk];
        uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;
        uint32_t base_p = blk << 6;
        if (any_bm == 0ULL) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (sh->cfg.rec_wide8 && use_avx512) {
                for (uint32_t k = 0; k < 64u; k += 2u) {
                    uint32_t p0 = base_p + k;
                    uint32_t p1 = p0 + 1u;
                    if (pf_dist > 0u && (k + 4u) < 64u) {
                        prefetch_rec_page4(a, p0 + 4u, w->root_pages[p0 + 4u]);
                        prefetch_rec_page4(a, p1 + 4u, w->root_pages[p1 + 4u]);
                    }
                    rxor ^= rec_2pages_8sample_avx512(a, p0, w->root_pages[p0], p1, w->root_pages[p1]);
                }
                continue;
            }
#endif
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                if (pf_dist > 0u && (k + 4u) < 64u) prefetch_rec_page4(a, p + 4u, w->root_pages[p + 4u]);
                rxor ^= rec_page_4sample_v65(a, p, w->root_pages[p], use_avx512);
            }
            continue;
        }
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (sh->cfg.rec_wide8 == GNO_V65_RECWIDE_ANYBLOCK && use_avx512) {
            uint64_t k8[8];
            uint64_t v8[8];
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                if (pf_dist > 0u && (k + 4u) < 64u) prefetch_rec_page4(a, p + 4u, w->root_pages[p + 4u]);
                uint32_t off4 = (k & 1u) << 2u;
                uint64_t base = ((uint64_t)a << 32) | ((uint64_t)p << 9);
                uint32_t o0 = (p * 37u + a * 17u) & 511u;
                uint32_t o1 = (p * 37u + 113u + a * 17u) & 511u;
                uint32_t o2 = (p * 37u + 226u + a * 17u) & 511u;
                uint32_t o3 = (p * 37u + 339u + a * 17u) & 511u;
                k8[off4 + 0u] = base | o0;
                k8[off4 + 1u] = base | o1;
                k8[off4 + 2u] = base | o2;
                k8[off4 + 3u] = base | o3;
                uint64_t bit = 1ULL << k;
                if (!(any_bm & bit)) {
                    const uint64_t *rp = w->root_pages[p];
                    v8[off4 + 0u] = rp[o0];
                    v8[off4 + 1u] = rp[o1];
                    v8[off4 + 2u] = rp[o2];
                    v8[off4 + 3u] = rp[o3];
                } else if (a_dbm & bit) {
                    const uint64_t *dpv = arena->dense_pool[arena->emeta[p].dense_idx_p1 - 1u].vals;
                    v8[off4 + 0u] = dpv[o0];
                    v8[off4 + 1u] = dpv[o1];
                    v8[off4 + 2u] = dpv[o2];
                    v8[off4 + 3u] = dpv[o3];
                } else {
                    uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_V65_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_V65_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p].dense_idx_p1 - 1u].vals : w->root_pages[p];
                    const uint32_t offs[4] = { o0, o1, o2, o3 };
                    for (uint32_t s = 0; s < 4u; s++) {
                        uint32_t off = offs[s];
                        uint32_t rk = (p << 9) | off;
                        uint64_t sbit = 1ULL << (off >> shift);
                        uint64_t v = 0;
                        int found = 0;
                        if (asbm & sbit) {
                            found = pa65_sparse_probe_impl(arena, rk, &v, is_quad, ways16);
                        } else if (a_sbm & bit) {
                            rec_probes_skipped++;
                        }
                        if (!found) {
                            if (p_is_dense) {
                                v = base_ptr[off];
                            } else if (psbm & sbit) {
                                if (!pa65_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) v = base_ptr[off];
                            } else {
                                if (p_sbm & bit) rec_probes_skipped++;
                                v = base_ptr[off];
                            }
                        }
                        v8[off4 + s] = v;
                    }
                }
                if (k & 1u) {
                    rxor ^= rec_2pages_8sample_kv_avx512(k8, v8);
                }
            }
            continue;
        }
#endif
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t p = base_p + k;
            if (pf_dist > 0u && (k + 4u) < 64u) prefetch_rec_page4(a, p + 4u, w->root_pages[p + 4u]);
            uint64_t bit = 1ULL << k;
            if (!(any_bm & bit)) {
                rxor ^= rec_page_4sample_v65(a, p, w->root_pages[p], use_avx512);
            } else if (a_dbm & bit) {
                const uint64_t *dpv = arena->dense_pool[arena->emeta[p].dense_idx_p1 - 1u].vals;
                rxor ^= rec_page_4sample_v65(a, p, dpv, use_avx512);
            } else {
                uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_V65_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                int p_is_dense = (p_dbm & bit) ? 1 : 0;
                uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_V65_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p].dense_idx_p1 - 1u].vals : w->root_pages[p];
                uint64_t v_arr[4];
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    uint32_t rk = (p << 9) | off;
                    uint64_t sbit = 1ULL << (off >> shift);
                    uint64_t v = 0;
                    int found = 0;
                    if (asbm & sbit) {
                        found = pa65_sparse_probe_impl(arena, rk, &v, is_quad, ways16);
                    } else if (a_sbm & bit) {
                        rec_probes_skipped++;
                    }
                    if (!found) {
                        if (p_is_dense) {
                            v = base_ptr[off];
                        } else if (psbm & sbit) {
                            if (!pa65_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) v = base_ptr[off];
                        } else {
                            if (p_sbm & bit) rec_probes_skipped++;
                            v = base_ptr[off];
                        }
                    }
                    v_arr[s] = v;
                }
                rxor ^= rec_page_4sample_vals_v65(a, p, v_arr, use_avx512);
            }
        }
    }

    sh->asid_rec_xor[a] = rxor;
    sh->asid_rec_promoted[a] = promoted;
    sh->asid_pass0_skips[a] = pass0_skipped;
    sh->asid_filter_rec_skips[a] = rec_probes_skipped;
}

static __attribute__((noinline)) void rec_w8_ll(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p)  { recover_asid_body_impl65(sh, a, ar, p, 0, 0, 0); }
static __attribute__((noinline)) void rec_w8_ql(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p)  { recover_asid_body_impl65(sh, a, ar, p, 1, 0, 0); }
static __attribute__((noinline)) void rec_w8_qq(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p)  { recover_asid_body_impl65(sh, a, ar, p, 1, 1, 0); }
static __attribute__((noinline)) void rec_w16_ll(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p) { recover_asid_body_impl65(sh, a, ar, p, 0, 0, 1); }
static __attribute__((noinline)) void rec_w16_ql(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p) { recover_asid_body_impl65(sh, a, ar, p, 1, 0, 1); }
static __attribute__((noinline)) void rec_w16_qq(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p) { recover_asid_body_impl65(sh, a, ar, p, 1, 1, 1); }

static void recover_asid_v65(V65Shared *sh, uint32_t a, PackedArena65 *arena) {
    uint32_t parent_idx = (a >= GNO_V65_GEN1_END) ? (1u + (a - GNO_V65_GEN1_END) / 2u) : a;
    const PackedArena65 *parent_pa = sh->gen1_pa[parent_idx];
    uint32_t use_quad = resolve_quad_v65(sh);
    if (sh->cfg.probe_step_mode == GNO_V65_PROBE_ADAPTIVE && use_quad) {
        sh->asid_adaptive_quad[a]++;
    }
    pa65_reset(arena, sh->cfg.hash_fn, sh->chains[a].total_recs, sh->cfg.promote_thresh,
               sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad, sh->ways16);

    if (sh->ways16) {
        if (!use_quad)                 rec_w16_ll(sh, a, arena, parent_pa);
        else if (!parent_pa->use_quad) rec_w16_ql(sh, a, arena, parent_pa);
        else                           rec_w16_qq(sh, a, arena, parent_pa);
    } else {
        if (!use_quad)                 rec_w8_ll(sh, a, arena, parent_pa);
        else if (!parent_pa->use_quad) rec_w8_ql(sh, a, arena, parent_pa);
        else                           rec_w8_qq(sh, a, arena, parent_pa);
    }
}

#define CKPT_SLAB_CAP_PER_ASID 32768u

typedef struct {
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    pthread_t        threads[GNO_V65_MAX_WORKERS];
    PackedArena65    gen1_bank[GNO_V65_GEN1_END];
    PackedArena65    worker_arenas[GNO_V65_MAX_WORKERS];
    Kv16CkptRec     *ckpt_slabs[GNO_V65_NUM_ASIDS];
    uint32_t         n_spawned;
    int              initialized;
    _Atomic int      shutdown;
    _Atomic uint64_t job_epoch;
    _Atomic uint32_t job_kind;
    _Atomic uint32_t active_workers;
    _Atomic uint32_t workers_done;
    V65Shared       *cur_sh;
} GnoV65Pool;

static GnoV65Pool g_pool65;

static void *persistent_worker_v65(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint64_t last_epoch = 0;
    while (1) {
        uint64_t ep = atomic_load_explicit(&g_pool65.job_epoch, memory_order_acquire);
        if (ep == last_epoch) {
            for (int spin = 0; spin < 4000; spin++) {
                ep = atomic_load_explicit(&g_pool65.job_epoch, memory_order_acquire);
                if (ep != last_epoch || atomic_load_explicit(&g_pool65.shutdown, memory_order_acquire)) break;
            }
            if (ep == last_epoch) {
                pthread_mutex_lock(&g_pool65.mu);
                while ((ep = atomic_load_explicit(&g_pool65.job_epoch, memory_order_acquire)) == last_epoch &&
                       !atomic_load_explicit(&g_pool65.shutdown, memory_order_acquire)) {
                    pthread_cond_wait(&g_pool65.cv, &g_pool65.mu);
                }
                pthread_mutex_unlock(&g_pool65.mu);
            }
        }
        if (atomic_load_explicit(&g_pool65.shutdown, memory_order_acquire)) break;
        last_epoch = ep;

        uint32_t aw = atomic_load_explicit(&g_pool65.active_workers, memory_order_acquire);
        if (tid < aw) {
            V65Shared *sh = g_pool65.cur_sh;
            uint32_t kind = atomic_load_explicit(&g_pool65.job_kind, memory_order_acquire);
            if (kind == 1u) {
                exec_dag_loop_v65(sh, &g_pool65.worker_arenas[tid]);
            } else if (kind == 2u) {
                while (1) {
                    uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                    if (a >= GNO_V65_NUM_ASIDS) break;
                    recover_asid_v65(sh, a, &g_pool65.worker_arenas[tid]);
                }
            }
            atomic_fetch_add_explicit(&g_pool65.workers_done, 1u, memory_order_release);
        }
    }
    return NULL;
}

static void pool65_ensure(uint32_t workers) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_V65_MAX_WORKERS) workers = GNO_V65_MAX_WORKERS;
    if (!g_pool65.initialized) {
        memset(&g_pool65, 0, sizeof(g_pool65));
        pthread_mutex_init(&g_pool65.mu, NULL);
        pthread_cond_init(&g_pool65.cv, NULL);
        for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) pa65_init(&g_pool65.gen1_bank[a]);
        for (uint32_t a = 1; a < GNO_V65_NUM_ASIDS; a++) {
            g_pool65.ckpt_slabs[a] = (Kv16CkptRec *)malloc(CKPT_SLAB_CAP_PER_ASID * sizeof(Kv16CkptRec));
        }
        pa65_init(&g_pool65.worker_arenas[0]);
        g_pool65.n_spawned = 1u;
        g_pool65.initialized = 1;
    }
    while (g_pool65.n_spawned < workers) {
        uint32_t tid = g_pool65.n_spawned;
        pa65_init(&g_pool65.worker_arenas[tid]);
        pthread_create(&g_pool65.threads[tid], NULL, persistent_worker_v65, (void *)(uintptr_t)tid);
        g_pool65.n_spawned++;
    }
}

void gno_v65_pool_shutdown(void) {
    if (!g_pool65.initialized) return;
    pthread_mutex_lock(&g_pool65.mu);
    atomic_store_explicit(&g_pool65.shutdown, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool65.cv);
    pthread_mutex_unlock(&g_pool65.mu);
    for (uint32_t t = 1; t < g_pool65.n_spawned; t++) {
        pthread_join(g_pool65.threads[t], NULL);
        pa65_free(&g_pool65.worker_arenas[t]);
    }
    pa65_free(&g_pool65.worker_arenas[0]);
    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) pa65_free(&g_pool65.gen1_bank[a]);
    for (uint32_t a = 1; a < GNO_V65_NUM_ASIDS; a++) free(g_pool65.ckpt_slabs[a]);
    pthread_cond_destroy(&g_pool65.cv);
    pthread_mutex_destroy(&g_pool65.mu);
    g_pool65.initialized = 0;
    g_pool65.n_spawned = 0;
}

static void pool65_dispatch(V65Shared *sh, uint32_t workers, uint32_t kind) {
    if (workers <= 1u) {
        if (kind == 1u) {
            exec_dag_loop_v65(sh, &g_pool65.worker_arenas[0]);
        } else {
            while (1) {
                uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                if (a >= GNO_V65_NUM_ASIDS) break;
                recover_asid_v65(sh, a, &g_pool65.worker_arenas[0]);
            }
        }
        return;
    }
    g_pool65.cur_sh = sh;
    atomic_store_explicit(&g_pool65.job_kind, kind, memory_order_relaxed);
    atomic_store_explicit(&g_pool65.active_workers, workers, memory_order_relaxed);
    atomic_store_explicit(&g_pool65.workers_done, 0u, memory_order_release);

    pthread_mutex_lock(&g_pool65.mu);
    atomic_fetch_add_explicit(&g_pool65.job_epoch, 1ULL, memory_order_release);
    pthread_cond_broadcast(&g_pool65.cv);
    pthread_mutex_unlock(&g_pool65.mu);

    if (kind == 1u) {
        exec_dag_loop_v65(sh, &g_pool65.worker_arenas[0]);
    } else {
        while (1) {
            uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
            if (a >= GNO_V65_NUM_ASIDS) break;
            recover_asid_v65(sh, a, &g_pool65.worker_arenas[0]);
        }
    }
    uint32_t need = workers - 1u;
    uint32_t spins = 0;
    while (atomic_load_explicit(&g_pool65.workers_done, memory_order_acquire) < need) {
        if (++spins > 2048u) { sched_yield(); spins = 0; }
    }
}

static void run_v65_kernel(const V65Workload *w, const GnoV65Config *cfg, uint32_t mode,
                           uint32_t workers, GnoV65BenchResult *res) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_V65_MAX_WORKERS) workers = GNO_V65_MAX_WORKERS;
    pool65_ensure(workers);

    uint64_t sparse_resets_before = 0, wraps_before = 0, overflows_before = 0;
    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) {
        sparse_resets_before += g_pool65.gen1_bank[a].sparse_resets;
        wraps_before += g_pool65.gen1_bank[a].gen_wraps;
        overflows_before += g_pool65.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_before += g_pool65.worker_arenas[t].sparse_resets;
        wraps_before += g_pool65.worker_arenas[t].gen_wraps;
        overflows_before += g_pool65.worker_arenas[t].bucket_overflows;
    }

    double t0 = now_us();
    V65Shared *sh = (V65Shared *)calloc(1, sizeof(V65Shared));
    sh->w = w;
    sh->cfg = *cfg;
    sh->mode = mode;
    sh->filter_gran = cfg->filter_gran;
    sh->ways16 = (cfg->bucket_ways == 16u) ? 1u : 0u;
    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) sh->gen1_pa[a] = &g_pool65.gen1_bank[a];
    for (uint32_t a = 1; a < GNO_V65_NUM_ASIDS; a++) {
        sh->chains[a].slab_base = g_pool65.ckpt_slabs[a];
        sh->chains[a].slab_cap = CKPT_SLAB_CAP_PER_ASID;
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_V65_TX_BATCH - 1u) / GNO_V65_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) {
        sh->caps[a] = (GnoV65CapEntry *)malloc(max_caps * sizeof(GnoV65CapEntry));
    }
    for (uint32_t c = GNO_V65_GEN1_END; c < GNO_V65_NUM_ASIDS; c++) {
        kv16_ring_init(&sh->rings[c], cfg->ipc_ring_bits);
    }
    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) {
        dag_enqueue_v65(sh, 0x100u | a);
    }

    pool65_dispatch(sh, workers, 1u);

    double tr0 = now_us();
    atomic_store_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
    pool65_dispatch(sh, workers, 2u);
    double t_rec = now_us() - tr0;

    uint64_t read_xor = 0, ipc_xor = 0, rec_xor = 0, faults = 0, cap_faults = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t prom_ex = 0, prom_rec = 0, pass0_skips = 0, ckpt_allocs = 0;
    uint64_t ipc_skips = 0, rec_skips = 0, slot_undos = 0, adapt_quad = 0;
    uint64_t retained_b = 0, written_b = 0, compactions = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;

    for (uint32_t a = 1; a < GNO_V65_NUM_ASIDS; a++) {
        read_xor ^= sh->asid_read_xor[a];
        ipc_xor ^= sh->asid_ipc_xor[a];
        rec_xor ^= sh->asid_rec_xor[a];
        faults += sh->asid_faults[a];
        cap_faults += sh->asid_cap_faults[a];
        comm_w += sh->asid_comm_w[a];
        abort_w += sh->asid_abort_w[a];
        ipc_comm += sh->asid_ipc_comm[a];
        ipc_abort += sh->asid_ipc_abort[a];
        prom_ex += sh->asid_exec_promoted[a];
        prom_rec += sh->asid_rec_promoted[a];
        pass0_skips += sh->asid_pass0_skips[a];
        ipc_skips += sh->asid_filter_ipc_skips[a];
        rec_skips += sh->asid_filter_rec_skips[a];
        slot_undos += sh->asid_slot_undos[a];
        adapt_quad += sh->asid_adaptive_quad[a];
        retained_b += (uint64_t)sh->chains[a].total_recs * 16ULL;
        written_b += sh->chains[a].written_bytes;
        compactions += sh->chains[a].compactions;
        ckpt_allocs += sh->chains[a].alloc_calls;
        t_ipc += sh->asid_ipc_us[a];
        t_ckpt += sh->asid_ckpt_us[a];
        kv16_ckpt_reset_chain(&sh->chains[a]);
    }
    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) free(sh->caps[a]);
    for (uint32_t c = GNO_V65_GEN1_END; c < GNO_V65_NUM_ASIDS; c++) kv16_ring_free(&sh->rings[c]);
    free(sh);

    uint64_t sparse_resets_after = 0, wraps_after = 0, overflows_after = 0;
    for (uint32_t a = 1; a < GNO_V65_GEN1_END; a++) {
        sparse_resets_after += g_pool65.gen1_bank[a].sparse_resets;
        wraps_after += g_pool65.gen1_bank[a].gen_wraps;
        overflows_after += g_pool65.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_after += g_pool65.worker_arenas[t].sparse_resets;
        wraps_after += g_pool65.worker_arenas[t].gen_wraps;
        overflows_after += g_pool65.worker_arenas[t].bucket_overflows;
    }

    double elapsed = now_us() - t0;
    double ipc_norm = t_ipc / (double)workers;
    double ckpt_norm = t_ckpt / (double)workers;
    double exec_only = elapsed - t_rec - ipc_norm - ckpt_norm;
    if (exec_only < 0.0) exec_only = 0.0;

    memset(res, 0, sizeof(*res));
    res->mode = mode;
    res->workers_used = workers;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->elapsed_us = elapsed;
    res->exec_us = exec_only;
    res->ipc_us = ipc_norm;
    res->ckpt_us = ckpt_norm;
    res->recover_us = t_rec;
    res->m_ops_per_sec = (elapsed > 0.0) ? ((double)w->n_ops / elapsed) : 0.0;
    res->read_xor_64 = read_xor;
    res->ipc_xor_64 = ipc_xor;
    res->recovered_xor_64 = rec_xor;
    res->retained_bytes = retained_b;
    res->written_bytes = written_b;
    res->ipc_payload_copied_bytes = 0ULL;
    res->pages_promoted_exec = prom_ex;
    res->pages_promoted_rec = prom_rec;
    res->ckpt_alloc_calls = ckpt_allocs;
    res->rec_pass0_skips = pass0_skips;
    res->filter_ipc_chunks_skipped = ipc_skips;
    res->filter_rec_probes_skipped = rec_skips;
    res->slot_direct_undos = slot_undos;
    res->sparse_resets = sparse_resets_after - sparse_resets_before;
    res->gen_wraps = wraps_after - wraps_before;
    res->bucket_overflows = overflows_after - overflows_before;
    res->adaptive_quad_selected = adapt_quad;
    res->ipc_msgs_committed = ipc_comm;
    res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_faults;
    res->compactions = compactions;
    res->fault_cnt = faults;
    res->committed_writes = comm_w;
    res->aborted_writes = abort_w;
}

int gno_v65_run_kv16s7_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                           uint32_t seed, const GnoV65Config *cfg, GnoV65BenchResult *out) {
    V65Workload w;
    build_workload_v65(&w, n_ops, regime, seed);
    if (mode == GNO_V65_MODE_POSIX) {
        run_posix_v65(&w, out);
    } else {
        run_v65_kernel(&w, cfg, mode, workers, out);
    }
    free_workload_v65(&w);
    return 0;
}
