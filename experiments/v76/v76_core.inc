/* GPU-Native OS v7.2 Kernel (`GNO-KV16-S18`):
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
#include "kernel_abi_v76.h"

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

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline uint64_t xor_slice_8reg_avx512(
    uint64_t key_hi, uint32_t base_key,
    uint64_t v0, uint64_t v1, uint64_t v2, uint64_t v3,
    uint64_t v4, uint64_t v5, uint64_t v6, uint64_t v7
) {
    const __m512i v_iota = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    const __m512i v_k = _mm512_or_si512(
        _mm512_set1_epi64((long long)key_hi),
        _mm512_add_epi64(_mm512_set1_epi64((long long)base_key), v_iota)
    );
    const __m512i v_d = _mm512_set_epi64(
        (long long)v7, (long long)v6, (long long)v5, (long long)v4,
        (long long)v3, (long long)v2, (long long)v1, (long long)v0
    );
    return hxor_avx512(_mm512_xor_si512(mix64_avx512(v_k), v_d));
}
#endif

static inline uint64_t xor_slice_n_v76(uint64_t key_hi, uint32_t base_key, const uint64_t *vals, uint32_t n, int use_avx512) {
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

static inline uint64_t rec_page_4sample_v76(uint32_t a, uint32_t p, const uint64_t *src, int use_avx512) {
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

static inline uint64_t xor_read_keys_batch_v76(uint64_t asid_hi, const uint32_t *rkeys, uint32_t rcnt, int use_avx512) {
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

static inline uint64_t rec_page_4sample_vals_v76(uint32_t a, uint32_t p, const uint64_t v_arr[4], int use_avx512) {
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

static inline uint64_t rec_2pages_8sample_ymm_avx512(
    __m256i k_lo, __m256i k_hi, __m256i v_lo, __m256i v_hi
) {
    __m512i z = _mm512_inserti64x4(_mm512_castsi256_si512(k_lo), k_hi, 1);
    __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(v_lo), v_hi, 1);
    return hxor_avx512(_mm512_xor_si512(mix64_avx512(z), v));
}

static inline __m512i rec_2pages_8sample_avx512_vec(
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
    return _mm512_xor_si512(mix64_avx512(z), v);
}

static inline __m512i rec_2pages_8sample_ymm_avx512_vec(
    __m256i k_lo, __m256i k_hi, __m256i v_lo, __m256i v_hi
) {
    __m512i z = _mm512_inserti64x4(_mm512_castsi256_si512(k_lo), k_hi, 1);
    __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(v_lo), v_hi, 1);
    return _mm512_xor_si512(mix64_avx512(z), v);
}
#endif

static inline __attribute__((always_inline)) uint32_t hash_bucket_v76(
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

static inline int should_promote_v76(uint32_t pg_dirty, uint32_t total_dirty,
                                     uint32_t active_pages, uint32_t d_min, uint32_t skew_mult) {
    if (__builtin_expect(pg_dirty < d_min, 1)) return 0;
    if (skew_mult == 0u) return 1;
    uint64_t eff_dirty = total_dirty;
    uint64_t active_floor = (uint64_t)active_pages * 4ULL;
    if (active_floor > eff_dirty) eff_dirty = active_floor;
    if (eff_dirty == 0ULL) eff_dirty = 1ULL;
    uint64_t lhs = (uint64_t)pg_dirty * (uint64_t)GNO_V76_NUM_PAGES;
    uint64_t rhs = (uint64_t)skew_mult * eff_dirty;
    return lhs >= rhs;
}

typedef struct {
    uint32_t asid;
    uint32_t op;
    uint32_t raw_key;
    uint64_t val;
} V76Op;

typedef struct {
    V76Op    *p0_ops[GNO_V76_GEN1_END];
    uint32_t  p0_len[GNO_V76_GEN1_END];
    V76Op    *p1_ops[GNO_V76_NUM_ASIDS];
    uint32_t  p1_len[GNO_V76_NUM_ASIDS];
    uint64_t *root_pages[GNO_V76_NUM_PAGES];
    uint8_t   page_perms[GNO_V76_NUM_PAGES];
    uint32_t  n_ops;
    uint32_t  regime;
    uint32_t  seed;
} V76Workload;

static void build_workload_v76(V76Workload *w, uint32_t n_ops, uint32_t regime, uint32_t seed) {
    memset(w, 0, sizeof(*w));
    if (n_ops < 960u) n_ops = 960u;
    n_ops = (n_ops / 960u) * 960u;
    w->n_ops = n_ops;
    w->regime = regime;
    w->seed = seed;

    uint64_t rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)regime << 32) ^ 0xA5A5A5A5ULL;
    for (uint32_t p = 0; p < GNO_V76_NUM_PAGES; p++) {
        w->root_pages[p] = (uint64_t *)malloc(GNO_V76_WORDS_PER_PAGE * sizeof(uint64_t));
        uint8_t perm = (uint8_t)(GNO_V76_PERM_PRESENT | GNO_V76_PERM_R | GNO_V76_PERM_W);
        if ((p & 31u) == 31u) perm = (uint8_t)(GNO_V76_PERM_PRESENT | GNO_V76_PERM_R);
        w->page_perms[p] = perm;
        for (uint32_t j = 0; j < GNO_V76_WORDS_PER_PAGE; j++) {
            w->root_pages[p][j] = mix64((((uint64_t)p << 16) | j) ^ (uint64_t)seed);
        }
    }

    uint32_t p0_total = n_ops / 3u;
    uint32_t p1_total = n_ops - p0_total;
    uint32_t p0_per = p0_total / 5u;
    uint32_t p1_per = p1_total / 15u;

    for (uint32_t a = 1; a < GNO_V76_GEN1_END; a++) {
        w->p0_len[a] = p0_per;
        w->p0_ops[a] = (V76Op *)malloc(p0_per * sizeof(V76Op));
        for (uint32_t i = 0; i < p0_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_V76_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_V76_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 16u) % (GNO_V76_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 12u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 512u : 24u;
                uint32_t base_pg = (a * 37u) % (GNO_V76_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_V76_WORDS_PER_PAGE : 96u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p0_ops[a][i].asid = a;
            w->p0_ops[a][i].op = is_write ? GNO_V76_OP_WRITE : GNO_V76_OP_READ;
            w->p0_ops[a][i].raw_key = (pg << 9) | off;
            w->p0_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ i);
        }
    }

    for (uint32_t a = 1; a < GNO_V76_NUM_ASIDS; a++) {
        w->p1_len[a] = p1_per;
        w->p1_ops[a] = (V76Op *)malloc(p1_per * sizeof(V76Op));
        for (uint32_t i = 0; i < p1_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_V76_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_V76_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 19u) % (GNO_V76_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 8u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 400u : 16u;
                uint32_t base_pg = (a * 29u) % (GNO_V76_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_V76_WORDS_PER_PAGE : 80u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p1_ops[a][i].asid = a;
            w->p1_ops[a][i].op = is_write ? GNO_V76_OP_WRITE : GNO_V76_OP_READ;
            w->p1_ops[a][i].raw_key = (pg << 9) | off;
            w->p1_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ (i + 0x10000u));
        }
    }
}

static void free_workload_v76(V76Workload *w) {
    for (uint32_t p = 0; p < GNO_V76_NUM_PAGES; p++) free(w->root_pages[p]);
    for (uint32_t a = 1; a < GNO_V76_GEN1_END; a++) free(w->p0_ops[a]);
    for (uint32_t a = 1; a < GNO_V76_NUM_ASIDS; a++) free(w->p1_ops[a]);
}

static inline uint32_t derive_ipc_base_key71(const V76Op *tx_ops, uint32_t tx_len, uint32_t msg_k) {
    uint32_t rk = tx_ops[(msg_k * 13u) % tx_len].raw_key;
    uint32_t pg = rk >> 9;
    uint32_t off = (rk & 511u) & ~(GNO_V76_SLICE_WORDS - 1u);
    return (pg << 9) | off;
}

/* ============================================================================
 * Mode 0: POSIX 4 KiB CoW + CRIU Full-Page Dumps + Double-Copy Pipe IPC (1T)
 * ============================================================================ */
typedef struct {
    GnoV76IpcDesc desc;
    uint64_t      payload[GNO_V76_SLICE_WORDS];
} PosixMsg65;

static void run_posix_v76(const V76Workload *w, GnoV76BenchResult *res) {
    double t0 = now_us();
    double t_ipc = 0.0, t_ckpt = 0.0, t_rec = 0.0;

    uint64_t *asid_pages[GNO_V76_NUM_ASIDS][GNO_V76_NUM_PAGES];
    uint64_t *gen1_fork_pages[GNO_V76_GEN1_END][GNO_V76_NUM_PAGES];
    uint8_t   asid_owned[GNO_V76_NUM_ASIDS][GNO_V76_NUM_PAGES];
    uint8_t   asid_dirty_pg[GNO_V76_NUM_ASIDS][GNO_V76_NUM_PAGES];
    uint64_t **alloc_pages = (uint64_t **)malloc((GNO_V76_NUM_ASIDS * GNO_V76_NUM_PAGES * 2u) * sizeof(uint64_t *));
    uint32_t   alloc_cnt = 0;
    memset(asid_pages, 0, sizeof(asid_pages));
    memset(gen1_fork_pages, 0, sizeof(gen1_fork_pages));
    memset(asid_owned, 0, sizeof(asid_owned));
    memset(asid_dirty_pg, 0, sizeof(asid_dirty_pg));

    for (uint32_t a = 1; a < GNO_V76_GEN1_END; a++) {
        for (uint32_t p = 0; p < GNO_V76_NUM_PAGES; p++) asid_pages[a][p] = w->root_pages[p];
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_V76_TX_BATCH - 1u) / GNO_V76_TX_BATCH;
    uint32_t max_msgs_per_child = max_tx_p0 * 2u + 8u;
    PosixMsg65 *pipe_buf[GNO_V76_NUM_ASIDS];
    uint32_t    pipe_cnt[GNO_V76_NUM_ASIDS];
    memset(pipe_buf, 0, sizeof(pipe_buf));
    memset(pipe_cnt, 0, sizeof(pipe_cnt));
    for (uint32_t c = GNO_V76_GEN1_END; c < GNO_V76_NUM_ASIDS; c++) {
        pipe_buf[c] = (PosixMsg65 *)malloc(max_msgs_per_child * sizeof(PosixMsg65));
    }

    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    GnoV76CapEntry *caps[GNO_V76_GEN1_END];
    uint32_t        cap_cnt[GNO_V76_GEN1_END];
    memset(caps, 0, sizeof(caps));
    memset(cap_cnt, 0, sizeof(cap_cnt));
    for (uint32_t a = 1; a < GNO_V76_GEN1_END; a++) {
        caps[a] = (GnoV76CapEntry *)malloc(max_caps * sizeof(GnoV76CapEntry));
    }

    uint64_t read_xor = 0, ipc_xor = 0, fault_cnt = 0, cap_fault_cnt = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, ipc_copied = 0;

    typedef struct { uint32_t pg; uint32_t off; uint64_t old_v; } UndoRec;
    UndoRec undo[GNO_V76_TX_BATCH];

    for (uint32_t a = 1; a < GNO_V76_GEN1_END; a++) {
        uint32_t n = w->p0_len[a];
        uint32_t c0 = 6u + 2u * (a - 1u);
        uint32_t c1 = c0 + 1u;
        uint32_t msg_seq = 0;
        for (uint32_t base = 0, tx = 0; base < n; base += GNO_V76_TX_BATCH, tx++) {
            uint32_t end = base + GNO_V76_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V76Op *op = &w->p0_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_V76_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_V76_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_V76_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_V76_PAGE_BYTES);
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
                    uint32_t bk = derive_ipc_base_key71(&w->p0_ops[a][base], end - base, m);
                    uint32_t cid = cap_cnt[a]++;
                    uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_V76_CAP_CONSUME : (GNO_V76_CAP_R | GNO_V76_CAP_CONSUME);
                    uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                    caps[a][cid].owner_asid = a; caps[a][cid].base_key = bk;
                    caps[a][cid].slice_words = GNO_V76_SLICE_WORDS; caps[a][cid].perms = perms;
                    caps[a][cid].gen_tag = gtag; caps[a][cid].revoked = 0u;

                    PosixMsg65 *pm = &pipe_buf[dst][pipe_cnt[dst]++];
                    pm->desc.cap_id = cid; pm->desc.sender_asid = a; pm->desc.base_key = bk;
                    pm->desc.slice_words = GNO_V76_SLICE_WORDS; pm->desc.gen_tag = gtag;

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
                    memcpy(pm->payload, &asid_pages[a][pg][off], GNO_V76_SLICE_WORDS * sizeof(uint64_t));
                    ipc_copied += GNO_V76_SLICE_WORDS * sizeof(uint64_t);
                }
            }
            t_ipc += (now_us() - ti0);
        }
        for (uint32_t p = 0; p < GNO_V76_NUM_PAGES; p++) {
            gen1_fork_pages[a][p] = asid_pages[a][p];
            asid_pages[c0][p] = asid_pages[a][p];
            asid_pages[c1][p] = asid_pages[a][p];
            asid_owned[a][p] = 0u; asid_dirty_pg[a][p] = 0u;
        }
    }

    uint64_t *ckpt_img[GNO_V76_NUM_ASIDS][GNO_V76_NUM_PAGES];
    memset(ckpt_img, 0, sizeof(ckpt_img));
    uint64_t retained_b = 0, written_b = 0;

    for (uint32_t a = 1; a < GNO_V76_NUM_ASIDS; a++) {
        if (a >= GNO_V76_GEN1_END) {
            double ti0 = now_us();
            uint64_t user_rx_buf[GNO_V76_SLICE_WORDS];
            for (uint32_t m = 0; m < pipe_cnt[a]; m++) {
                const PosixMsg65 *pm = &pipe_buf[a][m];
                const GnoV76CapEntry *ce = &caps[pm->desc.sender_asid][pm->desc.cap_id];
                memcpy(user_rx_buf, pm->payload, GNO_V76_SLICE_WORDS * sizeof(uint64_t));
                ipc_copied += GNO_V76_SLICE_WORDS * sizeof(uint64_t);
                if (ce->revoked || ce->gen_tag != pm->desc.gen_tag || !(ce->perms & GNO_V76_CAP_R)) {
                    cap_fault_cnt++;
                } else {
                    uint64_t acc = 0;
                    for (uint32_t j = 0; j < GNO_V76_SLICE_WORDS; j++) {
                        acc ^= mix64(((uint64_t)a << 48) | ((uint64_t)pm->desc.cap_id << 32) | (uint64_t)(pm->desc.base_key + j)) ^ user_rx_buf[j];
                    }
                    ipc_xor ^= acc;
                }
            }
            t_ipc += (now_us() - ti0);
        }

        uint32_t n = w->p1_len[a];
        uint32_t epoch_len = n / GNO_V76_NUM_CKPTS;
        if (epoch_len < GNO_V76_TX_BATCH) epoch_len = GNO_V76_TX_BATCH;
        uint32_t next_ckpt = epoch_len;
        uint32_t ckpts_done = 0;

        for (uint32_t base = 0, tx = 0; base < n; base += GNO_V76_TX_BATCH, tx++) {
            uint32_t end = base + GNO_V76_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V76Op *op = &w->p1_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_V76_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_V76_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_V76_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_V76_PAGE_BYTES);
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
            if (ckpts_done < GNO_V76_NUM_CKPTS && (end >= next_ckpt || end == n)) {
                double tc0 = now_us();
                for (uint32_t p = 0; p < GNO_V76_NUM_PAGES; p++) {
                    if (asid_dirty_pg[a][p] || (a >= GNO_V76_GEN1_END && asid_owned[a][p])) {
                        if (!ckpt_img[a][p]) ckpt_img[a][p] = (uint64_t *)malloc(GNO_V76_PAGE_BYTES);
                        memcpy(ckpt_img[a][p], asid_pages[a][p], GNO_V76_PAGE_BYTES);
                        written_b += GNO_V76_PAGE_BYTES;
                    }
                }
                t_ckpt += (now_us() - tc0);
                ckpts_done++; next_ckpt += epoch_len;
            }
        }
    }

    double tr0 = now_us();
    uint64_t rec_xor = 0;
    for (uint32_t a = 1; a < GNO_V76_NUM_ASIDS; a++) {
        uint32_t parent = (a >= GNO_V76_GEN1_END) ? (1u + (a - GNO_V76_GEN1_END) / 2u) : a;
        for (uint32_t p = 0; p < GNO_V76_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) retained_b += GNO_V76_PAGE_BYTES;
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
    for (uint32_t a = 1; a < GNO_V76_NUM_ASIDS; a++) {
        for (uint32_t p = 0; p < GNO_V76_NUM_PAGES; p++) if (ckpt_img[a][p]) free(ckpt_img[a][p]);
    }
    for (uint32_t c = GNO_V76_GEN1_END; c < GNO_V76_NUM_ASIDS; c++) free(pipe_buf[c]);
    for (uint32_t a = 1; a < GNO_V76_GEN1_END; a++) free(caps[a]);

    double elapsed = now_us() - t0;
    double exec_only = elapsed - t_rec - t_ipc - t_ckpt;
    if (exec_only < 0.0) exec_only = 0.0;
    memset(res, 0, sizeof(*res));
    res->mode = GNO_V76_MODE_POSIX;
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
    uint64_t vals[GNO_V76_WORDS_PER_PAGE];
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
#define PACKED68_OVF_WORDS    (PACKED65_CAP >> 9u)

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
    uint32_t     probe_ovf_skip;
    uint32_t     has_overflow;
    uint32_t     bucket_cnt_fast;
    uint32_t     dense_write_fast;
    uint32_t     dense_cnt;
    uint32_t     count;
    uint32_t     epoch_cnt;
    uint32_t    *dirty_slots;
    uint32_t    *epoch_slots;
    uint32_t     total_dirty_est;
    uint32_t     promote_thresh;
    uint32_t     skew_mult;
    uint32_t     touched_cnt;
    uint64_t     page_dirty_bm[GNO_V76_NUM_PAGES / 64u];
    uint64_t     dense_bm[GNO_V76_NUM_PAGES / 64u];

    uint64_t     pages_promoted;
    uint64_t     sparse_resets;
    uint64_t     gen_wraps;
    uint64_t     bucket_overflows;
    uint32_t     max_pg_dirty;
    uint32_t     max_epoch_pg_dirty;
    uint32_t     active_pages;
    uint64_t     epoch_bm[PACKED65_EPOCH_WORDS]; /* 4 KiB L1-resident 1-bit/slot epoch bitmap */
    uint64_t     overflow_bm[PACKED68_OVF_WORDS]; /* 512 B per-bucket overflow bitmap (cleared only if has_overflow) */
    uint8_t      bucket_cnt[PACKED65_CAP >> 3u];  /* 4 KiB max (<=2 KiB for 16-way) L1 1B per-bucket occupancy */
    uint64_t     sector_bm[GNO_V76_NUM_PAGES];
    ExecMeta65   emeta[GNO_V76_NUM_PAGES];
    uint16_t     touched_pages[GNO_V76_NUM_PAGES];
    uint16_t     dense_list[GNO_V76_MAX_DENSE_POOL];
    uint64_t    *dense_ptrs[GNO_V76_NUM_PAGES];
} PackedArena72;

static void pa71_init(PackedArena72 *a) {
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
    a->dense_pool = (DensePage65 *)malloc(GNO_V76_MAX_DENSE_POOL * sizeof(DensePage65));
    a->gen = 1u;
    a->gen_hi = 1u << GNO_V76_KEY_BITS;
}

static void pa71_free(PackedArena72 *a) {
    free(a->keys); free(a->vals);
    free(a->dirty_slots); free(a->epoch_slots); free(a->dense_pool);
    memset(a, 0, sizeof(*a));
}

static inline void pa71_clear_epoch_bm(PackedArena72 *a) {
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

static inline void pa71_reset(PackedArena72 *a, uint32_t hfn, uint32_t expected_recs,
                              uint32_t promote_thresh, uint32_t skew_mult,
                              uint32_t load_factor_pct, uint32_t use_quad, uint32_t ways16,
                              uint32_t probe_ovf_skip, uint32_t bucket_cnt_fast,
                              uint32_t dense_write_fast) {
    pa71_clear_epoch_bm(a);
    a->gen++;
    if (a->gen > GNO_V76_GEN_MAX) {
        memset(a->keys, 0, PACKED65_CAP * sizeof(uint32_t));
        a->gen = 1u;
        a->gen_wraps++;
    }
    a->gen_hi = a->gen << GNO_V76_KEY_BITS;
    a->hfn = hfn;
    a->use_quad = use_quad;
    a->ways16 = ways16 ? 1u : 0u;
    a->probe_ovf_skip = probe_ovf_skip ? 1u : 0u;
    a->bucket_cnt_fast = bucket_cnt_fast ? 1u : 0u;
    a->dense_write_fast = dense_write_fast ? 1u : 0u;
    if (a->has_overflow) {
        memset(a->overflow_bm, 0, sizeof(a->overflow_bm));
        a->has_overflow = 0u;
    }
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
    if (a->bucket_cnt_fast) {
        memset(a->bucket_cnt, 0, (size_t)(a->bucket_mask + 1u));
    }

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

static inline __attribute__((always_inline)) int pa71_sparse_probe_impl(
    const PackedArena72 *a, uint32_t rk, uint64_t *out_val, const int is_quad, const int ways16
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v76(rk, b_mask, a->hfn, ways16);
    uint32_t step = 1u;
    const uint32_t *keys = a->keys;
    const uint64_t *vals = a->vals;

    if (ways16) {
#if defined(__AVX512F__)
        if (a->bucket_cnt_fast) {
            uint8_t cnt = a->bucket_cnt[b_idx];
            if (__builtin_expect(cnt == 0u, 0)) return 0;
            uint32_t base = b_idx << 4u;
            const __m512i v_target = _mm512_set1_epi32((int)target);
            __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                *out_val = vals[base + (uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            if (__builtin_expect(cnt < 16u, 1)) return 0;
            if (a->probe_ovf_skip) {
                if (__builtin_expect(!a->has_overflow, 1)) return 0;
                if (__builtin_expect(!(a->overflow_bm[b_idx >> 6u] & (1ULL << (b_idx & 63u))), 1)) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
            while (1) {
                uint8_t c2 = a->bucket_cnt[b_idx];
                if (c2 == 0u) return 0;
                uint32_t base2 = b_idx << 4u;
                __m512i v2 = _mm512_load_si512((const void *)(keys + base2));
                __mmask16 h2 = _mm512_cmpeq_epi32_mask(v2, v_target);
                if (h2) {
                    *out_val = vals[base2 + (uint32_t)__builtin_ctz((unsigned)h2)];
                    return 1;
                }
                if (__builtin_expect(c2 < 16u, 1)) return 0;
                if (is_quad) b_idx = (b_idx + step++) & b_mask;
                else         b_idx = (b_idx + 1u) & b_mask;
            }
        }
        const __m512i v_target = _mm512_set1_epi32((int)target);
        if (a->probe_ovf_skip) {
            uint32_t base = b_idx << 4u;
            __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                *out_val = vals[base + (uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            if (__builtin_expect(!a->has_overflow, 1)) return 0;
            if (__builtin_expect(!(a->overflow_bm[b_idx >> 6u] & (1ULL << (b_idx & 63u))), 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_V76_KEY_MASK));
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
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V76_KEY_MASK));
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
                if ((kg & ~GNO_V76_KEY_MASK) != g_hi) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
#if defined(__AVX2__)
        if (a->bucket_cnt_fast) {
            uint8_t cnt = a->bucket_cnt[b_idx];
            if (__builtin_expect(cnt == 0u, 0)) return 0;
            uint32_t base = b_idx << 3u;
            const __m256i v_target = _mm256_set1_epi32((int)target);
            __m256i v_kg = _mm256_load_si256((const __m256i *)(keys + base));
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                *out_val = vals[base + (uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            if (__builtin_expect(cnt < 8u, 1)) return 0;
            if (a->probe_ovf_skip) {
                if (__builtin_expect(!a->has_overflow, 1)) return 0;
                if (__builtin_expect(!(a->overflow_bm[b_idx >> 6u] & (1ULL << (b_idx & 63u))), 1)) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
            while (1) {
                uint8_t c2 = a->bucket_cnt[b_idx];
                if (c2 == 0u) return 0;
                uint32_t base2 = b_idx << 3u;
                __m256i v2 = _mm256_load_si256((const __m256i *)(keys + base2));
                int h2 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v2, v_target)));
                if (h2) {
                    *out_val = vals[base2 + (uint32_t)__builtin_ctz((unsigned)h2)];
                    return 1;
                }
                if (__builtin_expect(c2 < 8u, 1)) return 0;
                if (is_quad) b_idx = (b_idx + step++) & b_mask;
                else         b_idx = (b_idx + 1u) & b_mask;
            }
        }
        const __m256i v_target = _mm256_set1_epi32((int)target);
        if (a->probe_ovf_skip) {
            uint32_t base = b_idx << 3u;
            __m256i v_kg = _mm256_load_si256((const __m256i *)(keys + base));
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                *out_val = vals[base + (uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            if (__builtin_expect(!a->has_overflow, 1)) return 0;
            if (__builtin_expect(!(a->overflow_bm[b_idx >> 6u] & (1ULL << (b_idx & 63u))), 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V76_KEY_MASK));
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
                if ((kg & ~GNO_V76_KEY_MASK) != g_hi) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

static inline __attribute__((always_inline)) uint64_t pa71_read_with_parent_impl(
    const V76Workload *w, const PackedArena72 *pa, const PackedArena72 *parent_pa,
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
        if (__builtin_expect(filter_gran == GNO_V76_FILTER_SECTOR64, 1)) {
            may_hit = (pa->sector_bm[pg] & (1ULL << (off >> 3))) != 0ULL;
        } else if (filter_gran == GNO_V76_FILTER_LINE128) {
            may_hit = (pa->sector_bm[pg] & (1ULL << (off >> 4))) != 0ULL;
        } else {
            may_hit = (pa->page_dirty_bm[pword] & pbit) != 0ULL;
        }
        if (may_hit) {
            uint64_t v = 0;
            if (pa71_sparse_probe_impl(pa, rk, &v, is_quad, ways16)) return v;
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
        if (__builtin_expect(filter_gran == GNO_V76_FILTER_SECTOR64, 1)) {
            may_hit = (parent_pa->sector_bm[pg] & (1ULL << (off >> 3))) != 0ULL;
        } else if (filter_gran == GNO_V76_FILTER_LINE128) {
            may_hit = (parent_pa->sector_bm[pg] & (1ULL << (off >> 4))) != 0ULL;
        } else {
            may_hit = (parent_pa->page_dirty_bm[pword] & pbit) != 0ULL;
        }
        if (may_hit) {
            uint64_t v = 0;
            if (pa71_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) return v;
        }
    }
    return w->root_pages[pg][off];
}

static inline __attribute__((always_inline)) uint64_t pa71_read_s64_nodense_impl(
    const V76Workload *w, const PackedArena72 *pa, const PackedArena72 *parent_pa,
    uint32_t rk, const int is_quad, const int parent_quad, const int ways16
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    uint64_t sbit = 1ULL << (off >> 3);
    if (pa && (pa->sector_bm[pg] & sbit)) {
        uint64_t v = 0;
        if (pa71_sparse_probe_impl(pa, rk, &v, is_quad, ways16)) return v;
    }
    if (parent_pa && (parent_pa->sector_bm[pg] & sbit)) {
        uint64_t v = 0;
        if (pa71_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) return v;
    }
    return w->root_pages[pg][off];
}

#if defined(__AVX512F__)
static inline __attribute__((always_inline)) int pa73_sparse_probe_knuth16_impl(
    const PackedArena72 *a, uint32_t rk, uint32_t kh, uint64_t *out_val, const int is_quad
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = kh & b_mask;
    const uint32_t *keys = a->keys;
    const uint64_t *vals = a->vals;
    const __m512i v_target = _mm512_set1_epi32((int)target);
    uint32_t base = b_idx << 4u;
    __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
    __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
    if (hit) {
        *out_val = vals[base + (uint32_t)__builtin_ctz((unsigned)hit)];
        return 1;
    }
    if (__builtin_expect(!a->has_overflow, 1)) return 0;
    if (__builtin_expect(!(a->overflow_bm[b_idx >> 6u] & (1ULL << (b_idx & 63u))), 1)) return 0;
    uint32_t step = 1u;
    if (is_quad) b_idx = (b_idx + step++) & b_mask;
    else         b_idx = (b_idx + 1u) & b_mask;
    const __m512i v_gmask = _mm512_set1_epi32((int)(~GNO_V76_KEY_MASK));
    const __m512i v_ghi   = _mm512_set1_epi32((int)g_hi);
    while (1) {
        uint32_t b2 = b_idx << 4u;
        __m512i vk2 = _mm512_load_si512((const void *)(keys + b2));
        __mmask16 h2 = _mm512_cmpeq_epi32_mask(vk2, v_target);
        if (h2) {
            *out_val = vals[b2 + (uint32_t)__builtin_ctz((unsigned)h2)];
            return 1;
        }
        __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(vk2, v_gmask), v_ghi);
        if (__builtin_expect(live != 0xFFFFu, 1)) return 0;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
}

static inline __attribute__((always_inline)) uint64_t pa73_read_s64_knuth16_impl(
    const V76Workload *w, const PackedArena72 *pa, const PackedArena72 *parent_pa,
    uint32_t rk, const int is_quad, const int parent_quad
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    uint64_t sbit = 1ULL << (off >> 3);
    uint64_t m_pa = pa ? (pa->sector_bm[pg] & sbit) : 0ULL;
    uint64_t m_pp = parent_pa ? (parent_pa->sector_bm[pg] & sbit) : 0ULL;
    if (__builtin_expect((m_pa | m_pp) == 0ULL, 1)) {
        return w->root_pages[pg][off];
    }
    uint32_t kh = (rk * 2654435761u) >> 4u;
    if (m_pa) {
        uint64_t v = 0;
        if (pa73_sparse_probe_knuth16_impl(pa, rk, kh, &v, is_quad)) return v;
    }
    if (m_pp) {
        uint64_t v = 0;
        if (pa73_sparse_probe_knuth16_impl(parent_pa, rk, kh, &v, parent_quad)) return v;
    }
    return w->root_pages[pg][off];
}
#endif

static void pa71_copy_parent_page(uint64_t *dst_vals, uint32_t pg, const V76Workload *w,
                                  const PackedArena72 *parent_pa) {
    if (parent_pa) {
        uint32_t di = parent_pa->emeta[pg].dense_idx_p1;
        if (di != 0u) {
            memcpy(dst_vals, parent_pa->dense_pool[di - 1u].vals, GNO_V76_PAGE_BYTES);
        } else {
            memcpy(dst_vals, w->root_pages[pg], GNO_V76_PAGE_BYTES);
            if (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                for (uint32_t i = 0; i < parent_pa->count; i++) {
                    uint32_t s = parent_pa->dirty_slots[i];
                    uint32_t rk = parent_pa->keys[s] & GNO_V76_KEY_MASK;
                    if ((rk >> 9) == pg) dst_vals[rk & 511u] = parent_pa->vals[s];
                }
            }
        }
    } else {
        memcpy(dst_vals, w->root_pages[pg], GNO_V76_PAGE_BYTES);
    }
}

static void pa71_promote_page(PackedArena72 *a, uint32_t pg, const V76Workload *w,
                              const PackedArena72 *parent_pa) {
    if (a->dense_cnt >= GNO_V76_MAX_DENSE_POOL) return;
    uint32_t idx = a->dense_cnt;
    DensePage65 *dp = &a->dense_pool[idx];
    memset(dp->dirty_bm, 0, sizeof(dp->dirty_bm));
    memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
    dp->dirty_cnt = 0;
    dp->epoch_cnt = 0;

    pa71_copy_parent_page(dp->vals, pg, w, parent_pa);

    for (uint32_t i = 0; i < a->count; i++) {
        uint32_t s = a->dirty_slots[i];
        uint32_t rk = a->keys[s] & GNO_V76_KEY_MASK;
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

