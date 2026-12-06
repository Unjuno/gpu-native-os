/* GPU-Native OS v6.5 Kernel (`GNO-UNION16`): Coalesced 8 KiB L1d Union Sector Filter & Batched 8-Wide AVX-512DQ Execution Read Hashing */
#define _GNU_SOURCE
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
#include <sys/mman.h>
#if defined(__AVX512F__) || defined(__AVX512VL__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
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

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline __m512i mix64_x8_avx512(__m512i z) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xBF58476D1CE4E5B9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94D049BB133111EBULL);
    z = _mm512_xor_si512(z, _mm512_srli_epi64(z, 30));
    z = _mm512_mullo_epi64(z, c1);
    z = _mm512_xor_si512(z, _mm512_srli_epi64(z, 27));
    z = _mm512_mullo_epi64(z, c2);
    z = _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
    return z;
}

static inline uint64_t hxor512_u64(__m512i v) {
    __m256i lo256 = _mm512_castsi512_si256(v);
    __m256i hi256 = _mm512_extracti64x4_epi64(v, 1);
    __m256i x256  = _mm256_xor_si256(lo256, hi256);
    __m128i lo128 = _mm256_castsi256_si128(x256);
    __m128i hi128 = _mm256_extracti128_si256(x256, 1);
    __m128i x128  = _mm_xor_si128(lo128, hi128);
    return (uint64_t)_mm_cvtsi128_si64(x128) ^ (uint64_t)_mm_extract_epi64(x128, 1);
}

static inline uint64_t xor_sector8_vec(uint64_t key_hi, uint32_t cbase, const uint64_t *vals) {
    const __m512i v_inc = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    __m512i v_k = _mm512_or_si512(_mm512_set1_epi64((long long)key_hi),
                                  _mm512_add_epi64(_mm512_set1_epi64((long long)cbase), v_inc));
    __m512i v_v = _mm512_loadu_si512((const void *)vals);
    return hxor512_u64(_mm512_xor_si512(mix64_x8_avx512(v_k), v_v));
}

static inline uint64_t xor_sector16_vec(uint64_t key_hi, uint32_t cbase, const uint64_t *vals) {
    const __m512i v_inc0 = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i v_inc1 = _mm512_setr_epi64(8, 9, 10, 11, 12, 13, 14, 15);
    __m512i v_khi = _mm512_set1_epi64((long long)key_hi);
    __m512i v_cb  = _mm512_set1_epi64((long long)cbase);
    __m512i v_k0  = _mm512_or_si512(v_khi, _mm512_add_epi64(v_cb, v_inc0));
    __m512i v_k1  = _mm512_or_si512(v_khi, _mm512_add_epi64(v_cb, v_inc1));
    __m512i r0 = _mm512_xor_si512(mix64_x8_avx512(v_k0), _mm512_loadu_si512((const void *)vals));
    __m512i r1 = _mm512_xor_si512(mix64_x8_avx512(v_k1), _mm512_loadu_si512((const void *)(vals + 8)));
    return hxor512_u64(_mm512_xor_si512(r0, r1));
}

static inline uint64_t xor_slice64_ilp4(uint64_t key_hi, uint32_t base_key, const uint64_t *vals) {
    const __m512i v_khi  = _mm512_set1_epi64((long long)key_hi);
    const __m512i v_inc0 = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i v_step8 = _mm512_set1_epi64(8);
    __m512i v_bk = _mm512_add_epi64(_mm512_set1_epi64((long long)base_key), v_inc0);
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    for (uint32_t j = 0; j < GNO_UNION16_SLICE_WORDS; j += 16u) {
        __m512i v_k0 = _mm512_or_si512(v_khi, v_bk);
        __m512i v_bk1 = _mm512_add_epi64(v_bk, v_step8);
        __m512i v_k1 = _mm512_or_si512(v_khi, v_bk1);
        __m512i v_v0 = _mm512_loadu_si512((const void *)(vals + j));
        __m512i v_v1 = _mm512_loadu_si512((const void *)(vals + j + 8u));
        acc0 = _mm512_xor_si512(acc0, _mm512_xor_si512(mix64_x8_avx512(v_k0), v_v0));
        acc1 = _mm512_xor_si512(acc1, _mm512_xor_si512(mix64_x8_avx512(v_k1), v_v1));
        v_bk = _mm512_add_epi64(v_bk1, v_step8);
    }
    return hxor512_u64(_mm512_xor_si512(acc0, acc1));
}

static inline uint64_t rec_verify_page4_x2_vec(uint32_t a, uint32_t p0, const uint64_t *vals0,
                                               uint32_t p1, const uint64_t *vals1) {
    uint64_t bk0 = ((uint64_t)a << 32) | ((uint64_t)p0 << 9);
    uint64_t bk1 = ((uint64_t)a << 32) | ((uint64_t)p1 << 9);
    uint32_t o00 = (p0 * 37u + a * 17u) & 511u;
    uint32_t o01 = (o00 + 113u) & 511u;
    uint32_t o02 = (o00 + 226u) & 511u;
    uint32_t o03 = (o00 + 339u) & 511u;
    uint32_t o10 = (p1 * 37u + a * 17u) & 511u;
    uint32_t o11 = (o10 + 113u) & 511u;
    uint32_t o12 = (o10 + 226u) & 511u;
    uint32_t o13 = (o10 + 339u) & 511u;
    __m512i v_k = _mm512_setr_epi64(
        (long long)(bk0 | o00), (long long)(bk0 | o01), (long long)(bk0 | o02), (long long)(bk0 | o03),
        (long long)(bk1 | o10), (long long)(bk1 | o11), (long long)(bk1 | o12), (long long)(bk1 | o13));
    __m512i v_v = _mm512_setr_epi64(
        (long long)vals0[o00], (long long)vals0[o01], (long long)vals0[o02], (long long)vals0[o03],
        (long long)vals1[o10], (long long)vals1[o11], (long long)vals1[o12], (long long)vals1[o13]);
    return hxor512_u64(_mm512_xor_si512(mix64_x8_avx512(v_k), v_v));
}

static inline uint64_t rec_verify_page4_ilp4(uint32_t a, uint32_t p, const uint64_t *vals) {
    uint64_t base_k = ((uint64_t)a << 32) | ((uint64_t)p << 9);
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (o0 + 113u) & 511u;
    uint32_t o2 = (o0 + 226u) & 511u;
    uint32_t o3 = (o0 + 339u) & 511u;
    uint64_t r0 = mix64(base_k | o0) ^ vals[o0];
    uint64_t r1 = mix64(base_k | o1) ^ vals[o1];
    uint64_t r2 = mix64(base_k | o2) ^ vals[o2];
    uint64_t r3 = mix64(base_k | o3) ^ vals[o3];
    return (r0 ^ r1) ^ (r2 ^ r3);
}
static inline uint64_t rec_hash_buf8_vec(uint32_t a, const uint32_t *rk_buf, const uint64_t *v_buf) {
    __m512i v_ahi = _mm512_set1_epi64((long long)((uint64_t)a << 32));
    __m256i v_rk32 = _mm256_loadu_si256((const __m256i *)rk_buf);
    __m512i v_k = _mm512_or_si512(v_ahi, _mm512_cvtepu32_epi64(v_rk32));
    __m512i v_v = _mm512_loadu_si512((const void *)v_buf);
    return hxor512_u64(_mm512_xor_si512(mix64_x8_avx512(v_k), v_v));
}
#elif defined(__AVX2__)
static inline __m256i mullo_epi64_avx2(__m256i a, __m256i b) {
    __m256i a_hi = _mm256_srli_epi64(a, 32);
    __m256i b_hi = _mm256_srli_epi64(b, 32);
    __m256i lo   = _mm256_mul_epu32(a, b);
    __m256i mid  = _mm256_add_epi64(_mm256_mul_epu32(a, b_hi), _mm256_mul_epu32(a_hi, b));
    return _mm256_add_epi64(lo, _mm256_slli_epi64(mid, 32));
}
static inline __m256i mix64_x4_avx2(__m256i z) {
    const __m256i c1 = _mm256_set1_epi64x((long long)0xBF58476D1CE4E5B9ULL);
    const __m256i c2 = _mm256_set1_epi64x((long long)0x94D049BB133111EBULL);
    z = _mm256_xor_si256(z, _mm256_srli_epi64(z, 30));
    z = mullo_epi64_avx2(z, c1);
    z = _mm256_xor_si256(z, _mm256_srli_epi64(z, 27));
    z = mullo_epi64_avx2(z, c2);
    z = _mm256_xor_si256(z, _mm256_srli_epi64(z, 31));
    return z;
}
static inline uint64_t hxor256_u64(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i x  = _mm_xor_si128(lo, hi);
    return (uint64_t)_mm_cvtsi128_si64(x) ^ (uint64_t)_mm_extract_epi64(x, 1);
}
static inline uint64_t xor_sector8_vec(uint64_t key_hi, uint32_t cbase, const uint64_t *vals) {
    const __m256i v_khi = _mm256_set1_epi64x((long long)key_hi);
    __m256i v_k0 = _mm256_or_si256(v_khi, _mm256_setr_epi64x((long long)cbase, (long long)(cbase+1u), (long long)(cbase+2u), (long long)(cbase+3u)));
    __m256i v_k1 = _mm256_or_si256(v_khi, _mm256_setr_epi64x((long long)(cbase+4u), (long long)(cbase+5u), (long long)(cbase+6u), (long long)(cbase+7u)));
    __m256i r0 = _mm256_xor_si256(mix64_x4_avx2(v_k0), _mm256_loadu_si256((const __m256i *)vals));
    __m256i r1 = _mm256_xor_si256(mix64_x4_avx2(v_k1), _mm256_loadu_si256((const __m256i *)(vals + 4)));
    return hxor256_u64(_mm256_xor_si256(r0, r1));
}
static inline uint64_t xor_sector16_vec(uint64_t key_hi, uint32_t cbase, const uint64_t *vals) {
    return xor_sector8_vec(key_hi, cbase, vals) ^ xor_sector8_vec(key_hi, cbase + 8u, vals + 8u);
}
static inline uint64_t xor_slice64_ilp4(uint64_t key_hi, uint32_t base_key, const uint64_t *vals) {
    const __m256i v_khi = _mm256_set1_epi64x((long long)key_hi);
    const __m256i v_inc = _mm256_setr_epi64x(0, 1, 2, 3);
    const __m256i v_step = _mm256_set1_epi64x(4);
    __m256i v_bk = _mm256_add_epi64(_mm256_set1_epi64x((long long)base_key), v_inc);
    __m256i acc = _mm256_setzero_si256();
    for (uint32_t j = 0; j < GNO_UNION16_SLICE_WORDS; j += 4u) {
        __m256i v_k = _mm256_or_si256(v_khi, v_bk);
        acc = _mm256_xor_si256(acc, _mm256_xor_si256(mix64_x4_avx2(v_k), _mm256_loadu_si256((const __m256i *)(vals + j))));
        v_bk = _mm256_add_epi64(v_bk, v_step);
    }
    return hxor256_u64(acc);
}
static inline uint64_t rec_verify_page4_ilp4(uint32_t a, uint32_t p, const uint64_t *vals) {
    uint64_t base_k = ((uint64_t)a << 32) | ((uint64_t)p << 9);
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (o0 + 113u) & 511u;
    uint32_t o2 = (o0 + 226u) & 511u;
    uint32_t o3 = (o0 + 339u) & 511u;
    __m256i v_k = _mm256_setr_epi64x((long long)(base_k|o0), (long long)(base_k|o1), (long long)(base_k|o2), (long long)(base_k|o3));
    __m256i v_v = _mm256_setr_epi64x((long long)vals[o0], (long long)vals[o1], (long long)vals[o2], (long long)vals[o3]);
    return hxor256_u64(_mm256_xor_si256(mix64_x4_avx2(v_k), v_v));
}
static inline uint64_t rec_verify_page4_x2_vec(uint32_t a, uint32_t p0, const uint64_t *vals0,
                                               uint32_t p1, const uint64_t *vals1) {
    return rec_verify_page4_ilp4(a, p0, vals0) ^ rec_verify_page4_ilp4(a, p1, vals1);
}
static inline uint64_t rec_hash_buf8_vec(uint32_t a, const uint32_t *rk_buf, const uint64_t *v_buf) {
    __m256i v_ahi = _mm256_set1_epi64x((long long)((uint64_t)a << 32));
    __m256i v_k0 = _mm256_or_si256(v_ahi, _mm256_cvtepu32_epi64(_mm_loadu_si128((const __m128i *)rk_buf)));
    __m256i v_k1 = _mm256_or_si256(v_ahi, _mm256_cvtepu32_epi64(_mm_loadu_si128((const __m128i *)(rk_buf + 4))));
    __m256i r0 = _mm256_xor_si256(mix64_x4_avx2(v_k0), _mm256_loadu_si256((const __m256i *)v_buf));
    __m256i r1 = _mm256_xor_si256(mix64_x4_avx2(v_k1), _mm256_loadu_si256((const __m256i *)(v_buf + 4)));
    return hxor256_u64(_mm256_xor_si256(r0, r1));
}
#else
static inline uint64_t xor_sector8_vec(uint64_t key_hi, uint32_t cbase, const uint64_t *vals) {
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    a0 ^= mix64(key_hi | (uint64_t)(cbase + 0u)) ^ vals[0];
    a1 ^= mix64(key_hi | (uint64_t)(cbase + 1u)) ^ vals[1];
    a2 ^= mix64(key_hi | (uint64_t)(cbase + 2u)) ^ vals[2];
    a3 ^= mix64(key_hi | (uint64_t)(cbase + 3u)) ^ vals[3];
    a0 ^= mix64(key_hi | (uint64_t)(cbase + 4u)) ^ vals[4];
    a1 ^= mix64(key_hi | (uint64_t)(cbase + 5u)) ^ vals[5];
    a2 ^= mix64(key_hi | (uint64_t)(cbase + 6u)) ^ vals[6];
    a3 ^= mix64(key_hi | (uint64_t)(cbase + 7u)) ^ vals[7];
    return (a0 ^ a1) ^ (a2 ^ a3);
}
static inline uint64_t xor_sector16_vec(uint64_t key_hi, uint32_t cbase, const uint64_t *vals) {
    return xor_sector8_vec(key_hi, cbase, vals) ^ xor_sector8_vec(key_hi, cbase + 8u, vals + 8u);
}
static inline uint64_t xor_slice64_ilp4(uint64_t key_hi, uint32_t base_key, const uint64_t *vals) {
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint32_t j = 0; j < GNO_UNION16_SLICE_WORDS; j += 4u) {
        a0 ^= mix64(key_hi | (uint64_t)(base_key + j))      ^ vals[j];
        a1 ^= mix64(key_hi | (uint64_t)(base_key + j + 1u)) ^ vals[j + 1u];
        a2 ^= mix64(key_hi | (uint64_t)(base_key + j + 2u)) ^ vals[j + 2u];
        a3 ^= mix64(key_hi | (uint64_t)(base_key + j + 3u)) ^ vals[j + 3u];
    }
    return (a0 ^ a1) ^ (a2 ^ a3);
}
static inline uint64_t rec_verify_page4_ilp4(uint32_t a, uint32_t p, const uint64_t *vals) {
    uint64_t base_k = ((uint64_t)a << 32) | ((uint64_t)p << 9);
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (o0 + 113u) & 511u;
    uint32_t o2 = (o0 + 226u) & 511u;
    uint32_t o3 = (o0 + 339u) & 511u;
    uint64_t r0 = mix64(base_k | o0) ^ vals[o0];
    uint64_t r1 = mix64(base_k | o1) ^ vals[o1];
    uint64_t r2 = mix64(base_k | o2) ^ vals[o2];
    uint64_t r3 = mix64(base_k | o3) ^ vals[o3];
    return (r0 ^ r1) ^ (r2 ^ r3);
}
static inline uint64_t rec_verify_page4_x2_vec(uint32_t a, uint32_t p0, const uint64_t *vals0,
                                               uint32_t p1, const uint64_t *vals1) {
    return rec_verify_page4_ilp4(a, p0, vals0) ^ rec_verify_page4_ilp4(a, p1, vals1);
}
static inline uint64_t rec_hash_buf8_vec(uint32_t a, const uint32_t *rk_buf, const uint64_t *v_buf) {
    uint64_t ahi = (uint64_t)a << 32;
    uint64_t a0 = mix64(ahi | rk_buf[0]) ^ v_buf[0];
    uint64_t a1 = mix64(ahi | rk_buf[1]) ^ v_buf[1];
    uint64_t a2 = mix64(ahi | rk_buf[2]) ^ v_buf[2];
    uint64_t a3 = mix64(ahi | rk_buf[3]) ^ v_buf[3];
    a0 ^= mix64(ahi | rk_buf[4]) ^ v_buf[4];
    a1 ^= mix64(ahi | rk_buf[5]) ^ v_buf[5];
    a2 ^= mix64(ahi | rk_buf[6]) ^ v_buf[6];
    a3 ^= mix64(ahi | rk_buf[7]) ^ v_buf[7];
    return (a0 ^ a1) ^ (a2 ^ a3);
}
#endif

static inline uint64_t rec_hash_buf_tail(uint32_t a, const uint32_t *rk_buf,
                                         const uint64_t *v_buf, uint32_t n) {
    uint64_t ahi = (uint64_t)a << 32;
    uint64_t acc = 0ULL;
    for (uint32_t i = 0; i < n; i++) {
        acc ^= mix64(ahi | (uint64_t)rk_buf[i]) ^ v_buf[i];
    }
    return acc;
}

static inline uint32_t hash_bucket_v65(uint32_t k, uint32_t b_mask, uint32_t hfn, const int is_w16) {
    uint32_t x = k;
    if (__builtin_expect(hfn == 0u, 1)) {
        return ((x * 2654435761u) >> (is_w16 ? 4u : 3u)) & b_mask;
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

static inline uint32_t scale_promote_thresh_v65(uint32_t tau0, uint32_t n_ops) {
    if (tau0 > 32u || n_ops >= 184320u) return tau0;
    uint32_t eff = (uint32_t)((double)tau0 * sqrt((double)n_ops / 184320.0));
    if (eff < 4u) eff = 4u;
    if (eff > 32u) eff = 32u;
    return eff;
}

static inline int should_promote_v65(uint32_t pg_dirty, uint32_t total_dirty,
                                     uint32_t active_pages, uint32_t d_min, uint32_t skew_mult) {
    if (pg_dirty < d_min) return 0;
    if (skew_mult == 0u) return 1;
    uint64_t eff_dirty = total_dirty;
    uint64_t active_floor = (uint64_t)active_pages * 4ULL;
    if (active_floor > eff_dirty) eff_dirty = active_floor;
    if (eff_dirty == 0ULL) eff_dirty = 1ULL;
    uint64_t lhs = (uint64_t)pg_dirty * (uint64_t)GNO_UNION16_NUM_PAGES;
    uint64_t rhs = (uint64_t)skew_mult * eff_dirty;
    return lhs >= rhs;
}

typedef struct {
    uint32_t *p0_key_op[GNO_UNION16_GEN1_END];
    uint64_t *p0_vals[GNO_UNION16_GEN1_END];
    uint32_t  p0_len[GNO_UNION16_GEN1_END];
    uint32_t *p1_key_op[GNO_UNION16_NUM_ASIDS];
    uint64_t *p1_vals[GNO_UNION16_NUM_ASIDS];
    uint32_t  p1_len[GNO_UNION16_NUM_ASIDS];
    uint64_t *root_flat; /* 4 MiB contiguous: GNO_UNION16_NUM_PAGES * GNO_UNION16_WORDS_PER_PAGE */
    uint8_t   page_perms[GNO_UNION16_NUM_PAGES];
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
    size_t root_bytes = (size_t)GNO_UNION16_NUM_PAGES * (size_t)GNO_UNION16_WORDS_PER_PAGE * sizeof(uint64_t);
    void *rf = NULL;
    if (posix_memalign(&rf, 2u << 20, root_bytes) != 0 || rf == NULL) {
        if (posix_memalign(&rf, 64u, root_bytes) != 0 || rf == NULL) abort();
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    (void)madvise(rf, root_bytes, MADV_HUGEPAGE);
#endif
    w->root_flat = (uint64_t *)rf;
    for (uint32_t p = 0; p < GNO_UNION16_NUM_PAGES; p++) {
        uint8_t perm = (uint8_t)(GNO_UNION16_PERM_PRESENT | GNO_UNION16_PERM_R | GNO_UNION16_PERM_W);
        if ((p & 31u) == 31u) perm = (uint8_t)(GNO_UNION16_PERM_PRESENT | GNO_UNION16_PERM_R);
        w->page_perms[p] = perm;
        uint64_t *rp = w->root_flat + ((size_t)p << 9);
        for (uint32_t j = 0; j < GNO_UNION16_WORDS_PER_PAGE; j++) {
            rp[j] = mix64((((uint64_t)p << 16) | j) ^ (uint64_t)seed);
        }
    }

    uint32_t p0_total = n_ops / 3u;
    uint32_t p1_total = n_ops - p0_total;
    uint32_t p0_per = p0_total / 5u;
    uint32_t p1_per = p1_total / 15u;

    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) {
        w->p0_len[a] = p0_per;
        void *ko_mem = NULL, *vl_mem = NULL;
        if (posix_memalign(&ko_mem, 64u, (size_t)(p0_per + 16u) * sizeof(uint32_t)) != 0 || ko_mem == NULL) abort();
        if (posix_memalign(&vl_mem, 64u, (size_t)(p0_per + 16u) * sizeof(uint64_t)) != 0 || vl_mem == NULL) abort();
        w->p0_key_op[a] = (uint32_t *)ko_mem;
        w->p0_vals[a]   = (uint64_t *)vl_mem;
        memset(w->p0_key_op[a] + p0_per, 0, 16u * sizeof(uint32_t));
        memset(w->p0_vals[a] + p0_per, 0, 16u * sizeof(uint64_t));
        for (uint32_t i = 0; i < p0_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_UNION16_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_UNION16_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 16u) % (GNO_UNION16_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 12u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 512u : 24u;
                uint32_t base_pg = (a * 37u) % (GNO_UNION16_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_UNION16_WORDS_PER_PAGE : 96u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            uint32_t rk = (pg << 9) | off;
            w->p0_key_op[a][i] = (is_write ? GNO_UNION16_OP_WRITE_BIT : 0u) | rk;
            w->p0_vals[a][i]   = mix64(r ^ ((uint64_t)a << 40) ^ i);
        }
    }

    for (uint32_t a = 1; a < GNO_UNION16_NUM_ASIDS; a++) {
        w->p1_len[a] = p1_per;
        void *ko_mem = NULL, *vl_mem = NULL;
        if (posix_memalign(&ko_mem, 64u, (size_t)(p1_per + 16u) * sizeof(uint32_t)) != 0 || ko_mem == NULL) abort();
        if (posix_memalign(&vl_mem, 64u, (size_t)(p1_per + 16u) * sizeof(uint64_t)) != 0 || vl_mem == NULL) abort();
        w->p1_key_op[a] = (uint32_t *)ko_mem;
        w->p1_vals[a]   = (uint64_t *)vl_mem;
        memset(w->p1_key_op[a] + p1_per, 0, 16u * sizeof(uint32_t));
        memset(w->p1_vals[a] + p1_per, 0, 16u * sizeof(uint64_t));
        for (uint32_t i = 0; i < p1_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_UNION16_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_UNION16_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 19u) % (GNO_UNION16_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 8u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 400u : 16u;
                uint32_t base_pg = (a * 29u) % (GNO_UNION16_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_UNION16_WORDS_PER_PAGE : 80u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            uint32_t rk = (pg << 9) | off;
            w->p1_key_op[a][i] = (is_write ? GNO_UNION16_OP_WRITE_BIT : 0u) | rk;
            w->p1_vals[a][i]   = mix64(r ^ ((uint64_t)a << 40) ^ (i + 0x10000u));
        }
    }
}

static void free_workload_v65(V65Workload *w) {
    free(w->root_flat);
    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) { free(w->p0_key_op[a]); free(w->p0_vals[a]); }
    for (uint32_t a = 1; a < GNO_UNION16_NUM_ASIDS; a++) { free(w->p1_key_op[a]); free(w->p1_vals[a]); }
}

static inline uint32_t derive_ipc_base_key65(const uint32_t *tx_key_op, uint32_t tx_len, uint32_t msg_k) {
    uint32_t rk = tx_key_op[(msg_k * 13u) % tx_len] & GNO_UNION16_KEY_MASK;
    uint32_t pg = rk >> 9;
    uint32_t off = (rk & 511u) & ~(GNO_UNION16_SLICE_WORDS - 1u);
    return (pg << 9) | off;
}

typedef struct {
    GnoUnion16IpcDesc desc;
    uint64_t         payload[GNO_UNION16_SLICE_WORDS];
} PosixMsg65;

static void run_posix_v65(const V65Workload *w, GnoUnion16BenchResult *res) {
    double t0 = now_us();
    double t_ipc = 0.0, t_ckpt = 0.0, t_rec = 0.0;

    uint64_t *asid_pages[GNO_UNION16_NUM_ASIDS][GNO_UNION16_NUM_PAGES];
    uint64_t *gen1_fork_pages[GNO_UNION16_GEN1_END][GNO_UNION16_NUM_PAGES];
    uint8_t   asid_owned[GNO_UNION16_NUM_ASIDS][GNO_UNION16_NUM_PAGES];
    uint8_t   asid_dirty_pg[GNO_UNION16_NUM_ASIDS][GNO_UNION16_NUM_PAGES];
    uint64_t **alloc_pages = (uint64_t **)malloc((GNO_UNION16_NUM_ASIDS * GNO_UNION16_NUM_PAGES * 2u) * sizeof(uint64_t *));
    uint32_t   alloc_cnt = 0;
    memset(asid_pages, 0, sizeof(asid_pages));
    memset(gen1_fork_pages, 0, sizeof(gen1_fork_pages));
    memset(asid_owned, 0, sizeof(asid_owned));
    memset(asid_dirty_pg, 0, sizeof(asid_dirty_pg));

    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) {
        for (uint32_t p = 0; p < GNO_UNION16_NUM_PAGES; p++) asid_pages[a][p] = w->root_flat + ((size_t)p << 9);
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_UNION16_TX_BATCH - 1u) / GNO_UNION16_TX_BATCH;
    uint32_t max_msgs_per_child = max_tx_p0 * 2u + 8u;
    PosixMsg65 *pipe_buf[GNO_UNION16_NUM_ASIDS];
    uint32_t    pipe_cnt[GNO_UNION16_NUM_ASIDS];
    memset(pipe_buf, 0, sizeof(pipe_buf));
    memset(pipe_cnt, 0, sizeof(pipe_cnt));
    for (uint32_t c = GNO_UNION16_GEN1_END; c < GNO_UNION16_NUM_ASIDS; c++) {
        pipe_buf[c] = (PosixMsg65 *)malloc(max_msgs_per_child * sizeof(PosixMsg65));
    }

    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    GnoUnion16CapEntry *caps[GNO_UNION16_GEN1_END];
    uint32_t           cap_cnt[GNO_UNION16_GEN1_END];
    memset(caps, 0, sizeof(caps));
    memset(cap_cnt, 0, sizeof(cap_cnt));
    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) {
        caps[a] = (GnoUnion16CapEntry *)malloc(max_caps * sizeof(GnoUnion16CapEntry));
    }

    uint64_t read_xor = 0, ipc_xor = 0, fault_cnt = 0, cap_fault_cnt = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, ipc_copied = 0;

    typedef struct { uint32_t pg; uint32_t off; uint64_t old_v; } UndoRec;
    UndoRec undo[GNO_UNION16_TX_BATCH];

    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) {
        uint32_t n = w->p0_len[a];
        uint32_t c0 = 6u + 2u * (a - 1u);
        uint32_t c1 = c0 + 1u;
        uint32_t msg_seq = 0;
        for (uint32_t base = 0, tx = 0; base < n; base += GNO_UNION16_TX_BATCH, tx++) {
            uint32_t end = base + GNO_UNION16_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                int32_t ko = (int32_t)w->p0_key_op[a][i];
                uint32_t rk = (uint32_t)ko & GNO_UNION16_KEY_MASK;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                if (ko < 0) {
                    if (!(w->page_perms[pg] & GNO_UNION16_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_UNION16_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_UNION16_PAGE_BYTES);
                            asid_pages[a][pg] = np;
                            asid_owned[a][pg] = 1u;
                        }
                        undo[ulen].pg = pg; undo[ulen].off = off; undo[ulen].old_v = asid_pages[a][pg][off];
                        ulen++;
                        asid_pages[a][pg][off] = w->p0_vals[a][i];
                        asid_dirty_pg[a][pg] = 1u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | rk) ^ asid_pages[a][pg][off];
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
                    uint32_t bk = derive_ipc_base_key65(&w->p0_key_op[a][base], end - base, m);
                    uint32_t cid = cap_cnt[a]++;
                    uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_UNION16_CAP_CONSUME : (GNO_UNION16_CAP_R | GNO_UNION16_CAP_CONSUME);
                    uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                    caps[a][cid].owner_asid = a; caps[a][cid].base_key = bk;
                    caps[a][cid].slice_words = GNO_UNION16_SLICE_WORDS; caps[a][cid].perms = perms;
                    caps[a][cid].gen_tag = gtag; caps[a][cid].revoked = 0u;

                    PosixMsg65 *pm = &pipe_buf[dst][pipe_cnt[dst]++];
                    pm->desc.cap_id = cid; pm->desc.sender_asid = a; pm->desc.base_key = bk;
                    pm->desc.slice_words = GNO_UNION16_SLICE_WORDS; pm->desc.gen_tag = gtag;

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
                    memcpy(pm->payload, &asid_pages[a][pg][off], GNO_UNION16_SLICE_WORDS * sizeof(uint64_t));
                    ipc_copied += GNO_UNION16_SLICE_WORDS * sizeof(uint64_t);
                }
            }
            t_ipc += (now_us() - ti0);
        }
        for (uint32_t p = 0; p < GNO_UNION16_NUM_PAGES; p++) {
            gen1_fork_pages[a][p] = asid_pages[a][p];
            asid_pages[c0][p] = asid_pages[a][p];
            asid_pages[c1][p] = asid_pages[a][p];
            asid_owned[a][p] = 0u; asid_dirty_pg[a][p] = 0u;
        }
    }

    uint64_t *ckpt_img[GNO_UNION16_NUM_ASIDS][GNO_UNION16_NUM_PAGES];
    memset(ckpt_img, 0, sizeof(ckpt_img));
    uint64_t retained_b = 0, written_b = 0;

    for (uint32_t a = 1; a < GNO_UNION16_NUM_ASIDS; a++) {
        if (a >= GNO_UNION16_GEN1_END) {
            double ti0 = now_us();
            uint64_t user_rx_buf[GNO_UNION16_SLICE_WORDS];
            for (uint32_t m = 0; m < pipe_cnt[a]; m++) {
                const PosixMsg65 *pm = &pipe_buf[a][m];
                const GnoUnion16CapEntry *ce = &caps[pm->desc.sender_asid][pm->desc.cap_id];
                memcpy(user_rx_buf, pm->payload, GNO_UNION16_SLICE_WORDS * sizeof(uint64_t));
                ipc_copied += GNO_UNION16_SLICE_WORDS * sizeof(uint64_t);
                if (ce->revoked || ce->gen_tag != pm->desc.gen_tag || !(ce->perms & GNO_UNION16_CAP_R)) {
                    cap_fault_cnt++;
                } else {
                    uint64_t acc = 0;
                    for (uint32_t j = 0; j < GNO_UNION16_SLICE_WORDS; j++) {
                        acc ^= mix64(((uint64_t)a << 48) | ((uint64_t)pm->desc.cap_id << 32) | (uint64_t)(pm->desc.base_key + j)) ^ user_rx_buf[j];
                    }
                    ipc_xor ^= acc;
                }
            }
            t_ipc += (now_us() - ti0);
        }

        uint32_t n = w->p1_len[a];
        uint32_t epoch_len = n / GNO_UNION16_NUM_CKPTS;
        if (epoch_len < GNO_UNION16_TX_BATCH) epoch_len = GNO_UNION16_TX_BATCH;
        uint32_t next_ckpt = epoch_len;
        uint32_t ckpts_done = 0;

        for (uint32_t base = 0, tx = 0; base < n; base += GNO_UNION16_TX_BATCH, tx++) {
            uint32_t end = base + GNO_UNION16_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                int32_t ko = (int32_t)w->p1_key_op[a][i];
                uint32_t rk = (uint32_t)ko & GNO_UNION16_KEY_MASK;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                if (ko < 0) {
                    if (!(w->page_perms[pg] & GNO_UNION16_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_UNION16_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_UNION16_PAGE_BYTES);
                            asid_pages[a][pg] = np;
                            asid_owned[a][pg] = 1u;
                        }
                        undo[ulen].pg = pg; undo[ulen].off = off; undo[ulen].old_v = asid_pages[a][pg][off];
                        ulen++;
                        asid_pages[a][pg][off] = w->p1_vals[a][i];
                        asid_dirty_pg[a][pg] = 1u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | rk) ^ asid_pages[a][pg][off];
                }
            }
            if ((tx % 10u) == 3u) {
                for (int u = (int)ulen - 1; u >= 0; u--) asid_pages[a][undo[u].pg][undo[u].off] = undo[u].old_v;
                abort_w += ulen;
            } else {
                comm_w += ulen;
            }
            if (ckpts_done < GNO_UNION16_NUM_CKPTS && (end >= next_ckpt || end == n)) {
                double tc0 = now_us();
                for (uint32_t p = 0; p < GNO_UNION16_NUM_PAGES; p++) {
                    if (asid_dirty_pg[a][p] || (a >= GNO_UNION16_GEN1_END && asid_owned[a][p])) {
                        if (!ckpt_img[a][p]) ckpt_img[a][p] = (uint64_t *)malloc(GNO_UNION16_PAGE_BYTES);
                        memcpy(ckpt_img[a][p], asid_pages[a][p], GNO_UNION16_PAGE_BYTES);
                        written_b += GNO_UNION16_PAGE_BYTES;
                    }
                }
                t_ckpt += (now_us() - tc0);
                ckpts_done++; next_ckpt += epoch_len;
            }
        }
    }

    double tr0 = now_us();
    uint64_t rec_xor = 0;
    for (uint32_t a = 1; a < GNO_UNION16_NUM_ASIDS; a++) {
        uint32_t parent = (a >= GNO_UNION16_GEN1_END) ? (1u + (a - GNO_UNION16_GEN1_END) / 2u) : a;
        for (uint32_t p = 0; p < GNO_UNION16_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) retained_b += GNO_UNION16_PAGE_BYTES;
            const uint64_t *src = ckpt_img[a][p] ? ckpt_img[a][p] : gen1_fork_pages[parent][p];
            rec_xor ^= rec_verify_page4_ilp4(a, p, src);
        }
    }
    t_rec = now_us() - tr0;

    for (uint32_t i = 0; i < alloc_cnt; i++) free(alloc_pages[i]);
    free(alloc_pages);
    for (uint32_t a = 1; a < GNO_UNION16_NUM_ASIDS; a++) {
        for (uint32_t p = 0; p < GNO_UNION16_NUM_PAGES; p++) if (ckpt_img[a][p]) free(ckpt_img[a][p]);
    }
    for (uint32_t c = GNO_UNION16_GEN1_END; c < GNO_UNION16_NUM_ASIDS; c++) free(pipe_buf[c]);
    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) free(caps[a]);

    double elapsed = now_us() - t0;
    double exec_only = elapsed - t_rec - t_ipc - t_ckpt;
    if (exec_only < 0.0) exec_only = 0.0;
    memset(res, 0, sizeof(*res));
    res->mode = GNO_UNION16_MODE_POSIX;
    res->workers_used = 1u;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->bucket_way_used = 0u;
    res->adapt_pf_mode_used = 0u;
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

typedef struct {
    uint64_t vals[GNO_UNION16_WORDS_PER_PAGE];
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

#define PACKED65_BITS           15u
#define PACKED65_CAP            (1u << PACKED65_BITS)
#define PACKED65_NUM_BUCKETS8   (PACKED65_CAP >> 3u)
#define PACKED65_NUM_BUCKETS16  (PACKED65_CAP >> 4u)

typedef struct __attribute__((aligned(128))) {
    uint32_t key_gen[8];
    uint32_t epoch_stamp[8];
    uint64_t val[8];
} Bucket8_65;

typedef struct __attribute__((aligned(128))) {
    uint32_t key_gen[16];     /* 64 B = 1 x86 cache line = 2 GPU L2 sectors */
    uint32_t epoch_stamp[16]; /* 64 B = completes 1st 128B L1 line */
    uint64_t val[16];         /* 128 B = dedicated 2nd 128B L1 line */
} Bucket16_65;

_Static_assert(sizeof(Bucket8_65)  == 128u, "Bucket8_65 must be 128 bytes");
_Static_assert(sizeof(Bucket16_65) == 256u, "Bucket16_65 must be 256 bytes");

typedef struct {
    void        *bucket_mem;  /* 512 KiB 128B-aligned: Bucket8_65* or Bucket16_65* */
    DensePage65 *dense_pool;
    uint32_t     gen_hi;
    uint32_t     gen;
    uint32_t     epoch_gen;
    uint32_t     bucket_mask;
    uint32_t     hfn;
    uint32_t     use_quad;
    uint32_t     is_w16;      /* 0 = 8-way (128B), 1 = 16-way (256B) */
    uint32_t     dense_cnt;
    uint32_t     count;
    uint32_t     epoch_cnt;
    uint32_t    *dirty_slots;
    uint32_t    *epoch_slots;
    uint32_t     total_dirty_est;
    uint32_t     promote_thresh;
    uint32_t     skew_mult;
    uint32_t     touched_cnt;
    uint64_t     page_dirty_bm[GNO_UNION16_NUM_PAGES / 64u];
    uint64_t     dense_bm[GNO_UNION16_NUM_PAGES / 64u];

    uint64_t     pages_promoted;
    uint64_t     sparse_resets;
    uint64_t     gen_wraps;
    uint64_t     bucket_overflows;
    uint32_t     max_pg_dirty;
    uint32_t     max_epoch_pg_dirty;
    uint32_t     active_pages;
    uint64_t     sector_bm[GNO_UNION16_NUM_PAGES];
    uint64_t     union_sector_bm[GNO_UNION16_NUM_PAGES] __attribute__((aligned(64)));
    uint32_t     union_enabled;
    ExecMeta65   emeta[GNO_UNION16_NUM_PAGES];
    uint16_t     touched_pages[GNO_UNION16_NUM_PAGES];
    uint16_t     dense_list[GNO_UNION16_MAX_DENSE_POOL];
} PackedArena65;

static void pa65_init(PackedArena65 *a) {
    memset(a, 0, sizeof(*a));
    void *mem = NULL;
    size_t bbytes = (size_t)PACKED65_NUM_BUCKETS16 * sizeof(Bucket16_65);
    if (posix_memalign(&mem, 128u, bbytes) != 0 || mem == NULL) abort();
    memset(mem, 0, bbytes);
    a->bucket_mem = mem;
    a->dirty_slots = (uint32_t *)malloc(PACKED65_CAP * sizeof(uint32_t));
    a->epoch_slots = (uint32_t *)malloc(PACKED65_CAP * sizeof(uint32_t));
    a->dense_pool = (DensePage65 *)malloc(GNO_UNION16_MAX_DENSE_POOL * sizeof(DensePage65));
    a->gen = 1u;
    a->gen_hi = 1u << GNO_UNION16_KEY_BITS;
    a->epoch_gen = 1u;
}

static void pa65_free(PackedArena65 *a) {
    free(a->bucket_mem); free(a->dirty_slots);
    free(a->epoch_slots); free(a->dense_pool);
    memset(a, 0, sizeof(*a));
}

static inline void pa65_reset(PackedArena65 *a, uint32_t hfn, uint32_t expected_recs,
                              uint32_t promote_thresh, uint32_t skew_mult,
                              uint32_t load_factor_pct, uint32_t use_quad, uint32_t is_w16) {
    if (a->is_w16 != is_w16) {
        memset(a->bucket_mem, 0, (size_t)PACKED65_NUM_BUCKETS16 * sizeof(Bucket16_65));
        a->is_w16 = is_w16;
        a->gen = 1u;
        a->epoch_gen = 1u;
    } else {
        a->gen++;
        if (a->gen > GNO_UNION16_GEN_MAX) {
            if (is_w16) {
                Bucket16_65 *b16 = (Bucket16_65 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED65_NUM_BUCKETS16; i++) memset(b16[i].key_gen, 0, sizeof(b16[i].key_gen));
            } else {
                Bucket8_65 *b8 = (Bucket8_65 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED65_NUM_BUCKETS8; i++) memset(b8[i].key_gen, 0, sizeof(b8[i].key_gen));
            }
            a->gen = 1u;
            a->gen_wraps++;
        }
        a->epoch_gen++;
        if (a->epoch_gen == 0u) {
            if (is_w16) {
                Bucket16_65 *b16 = (Bucket16_65 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED65_NUM_BUCKETS16; i++) memset(b16[i].epoch_stamp, 0, sizeof(b16[i].epoch_stamp));
            } else {
                Bucket8_65 *b8 = (Bucket8_65 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED65_NUM_BUCKETS8; i++) memset(b8[i].epoch_stamp, 0, sizeof(b8[i].epoch_stamp));
            }
            a->epoch_gen = 1u;
        }
    }
    a->gen_hi = a->gen << GNO_UNION16_KEY_BITS;
    a->hfn = hfn;
    a->use_quad = use_quad;
    a->promote_thresh = promote_thresh;
    a->skew_mult = skew_mult;
    a->count = 0;
    a->epoch_cnt = 0;
    a->total_dirty_est = 0;
    a->pages_promoted = 0;
    a->max_pg_dirty = 0;
    a->max_epoch_pg_dirty = 0;
    a->active_pages = 0;

    double lf = (load_factor_pct >= 25u && load_factor_pct <= 85u) ? ((double)load_factor_pct / 100.0) : 0.80;
    uint32_t need = (uint32_t)((double)(expected_recs + 32u) / lf) + 64u;
    uint32_t cap = 256u;
    while (cap < need && cap < PACKED65_CAP) cap <<= 1;
    a->bucket_mask = is_w16 ? ((cap >> 4u) - 1u) : ((cap >> 3u) - 1u);

    memset(a->page_dirty_bm, 0, sizeof(a->page_dirty_bm));
    memset(a->dense_bm, 0, sizeof(a->dense_bm));

    if (a->touched_cnt < 128u) {
        for (uint32_t i = 0; i < a->touched_cnt; i++) {
            uint32_t pg = a->touched_pages[i];
            a->sector_bm[pg] = 0ULL;
            a->emeta[pg].dirty_cnt = 0u;
            a->emeta[pg].epoch_cnt = 0u;
            a->emeta[pg].dense_idx_p1 = 0u;
        }
        for (uint32_t i = 0; i < a->dense_cnt; i++) {
            a->emeta[a->dense_list[i]].dense_idx_p1 = 0u;
        }
        a->sparse_resets++;
    } else {
        memset(a->sector_bm, 0, sizeof(a->sector_bm));
        memset(a->emeta, 0, sizeof(a->emeta));
    }
    a->dense_cnt = 0;
    a->touched_cnt = 0u;
    a->union_enabled = 0u;
}

static inline uint32_t pa65_slot_key(const PackedArena65 *a, uint32_t s) {
    if (a->is_w16) {
        return ((const Bucket16_65 *)a->bucket_mem)[s >> 4u].key_gen[s & 15u] & GNO_UNION16_KEY_MASK;
    } else {
        return ((const Bucket8_65 *)a->bucket_mem)[s >> 3u].key_gen[s & 7u] & GNO_UNION16_KEY_MASK;
    }
}

static inline uint64_t pa65_slot_val(const PackedArena65 *a, uint32_t s) {
    if (a->is_w16) return ((const Bucket16_65 *)a->bucket_mem)[s >> 4u].val[s & 15u];
    else           return ((const Bucket8_65 *)a->bucket_mem)[s >> 3u].val[s & 7u];
}

static inline uint32_t pa65_slot_epoch(const PackedArena65 *a, uint32_t s) {
    if (a->is_w16) return ((const Bucket16_65 *)a->bucket_mem)[s >> 4u].epoch_stamp[s & 15u];
    else           return ((const Bucket8_65 *)a->bucket_mem)[s >> 3u].epoch_stamp[s & 7u];
}

static inline __attribute__((always_inline)) void pa65_prefetch_op(
    const V65Workload *w, const PackedArena65 *pa, const PackedArena65 *parent_pa,
    uint32_t next_ko, uint32_t filter_gran, const int is_w16, const int use_union
) {
    uint32_t rk = next_ko & GNO_UNION16_KEY_MASK;
    uint32_t pg = rk >> 9;
    /* Adaptive dense-skip: do not waste hash/load-port cycles prefetching sparse buckets for L1-resident dense pages */
    if (pa->dense_cnt != 0u && pa->emeta[pg].dense_idx_p1 != 0u) return;
    if ((int32_t)next_ko < 0) {
        uint32_t b_idx = hash_bucket_v65(rk, pa->bucket_mask, pa->hfn, is_w16);
        if (is_w16) __builtin_prefetch(&((const Bucket16_65 *)pa->bucket_mem)[b_idx].key_gen[0], 1, 3);
        else        __builtin_prefetch(&((const Bucket8_65 *)pa->bucket_mem)[b_idx].key_gen[0], 1, 3);
    } else {
        uint64_t sbit = __builtin_expect(filter_gran == GNO_UNION16_FILTER_SECTOR64, 1)
            ? (1ULL << ((rk & 511u) >> 3))
            : ((filter_gran == GNO_UNION16_FILTER_LINE128) ? (1ULL << ((rk & 511u) >> 4)) : 1ULL);
        if (use_union && ((pa->union_sector_bm[pg] & sbit) == 0ULL)) {
            __builtin_prefetch(&w->root_flat[rk], 0, 3);
            return;
        }
        if ((pa->sector_bm[pg] & sbit) != 0ULL) {
            uint32_t b_idx = hash_bucket_v65(rk, pa->bucket_mask, pa->hfn, is_w16);
            if (is_w16) __builtin_prefetch(&((const Bucket16_65 *)pa->bucket_mem)[b_idx].key_gen[0], 0, 3);
            else        __builtin_prefetch(&((const Bucket8_65 *)pa->bucket_mem)[b_idx].key_gen[0], 0, 3);
        } else if (parent_pa != NULL && parent_pa->dense_cnt != 0u && parent_pa->emeta[pg].dense_idx_p1 != 0u) {
            __builtin_prefetch(&parent_pa->dense_pool[parent_pa->emeta[pg].dense_idx_p1 - 1u].vals[rk & 511u], 0, 3);
        } else if (parent_pa != NULL && (parent_pa->sector_bm[pg] & sbit) != 0ULL) {
            uint32_t pb_idx = hash_bucket_v65(rk, parent_pa->bucket_mask, parent_pa->hfn, is_w16);
            if (is_w16) __builtin_prefetch(&((const Bucket16_65 *)parent_pa->bucket_mem)[pb_idx].key_gen[0], 0, 3);
            else        __builtin_prefetch(&((const Bucket8_65 *)parent_pa->bucket_mem)[pb_idx].key_gen[0], 0, 3);
        } else {
            __builtin_prefetch(&w->root_flat[rk], 0, 3);
        }
    }
}

static inline __attribute__((always_inline)) int pa65_sparse_probe_impl(
    const PackedArena65 *a, uint32_t rk, uint64_t *out_val, const int is_w16, const int is_quad
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v65(rk, b_mask, a->hfn, is_w16);
    uint32_t step = 1u;

    if (is_w16) {
        const Bucket16_65 *buckets = (const Bucket16_65 *)a->bucket_mem;
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            const Bucket16_65 *b = &buckets[b_idx];
            __m512i v_kg = _mm512_load_si512((const void *)b->key_gen);
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask16)0xFFFFu, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            const Bucket16_65 *b = &buckets[b_idx];
            __m256i v0 = _mm256_load_si256((const __m256i *)&b->key_gen[0]);
            __m256i v1 = _mm256_load_si256((const __m256i *)&b->key_gen[8]);
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            int hit = h0 | (h1 << 8);
            if (hit) {
                *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            int l0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            int l1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            if (__builtin_expect((l0 | (l1 << 8)) != 0xFFFF, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            const Bucket16_65 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { *out_val = b->val[lane]; return 1; }
                if ((kg & ~GNO_UNION16_KEY_MASK) != g_hi) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
        const Bucket8_65 *buckets = (const Bucket8_65 *)a->bucket_mem;
#if defined(__AVX512VL__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            const Bucket8_65 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            __mmask8 hit = _mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            __mmask8 live = _mm256_cmpeq_epi32_mask(_mm256_and_si256(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask8)0xFFu, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            const Bucket8_65 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            const Bucket8_65 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { *out_val = b->val[lane]; return 1; }
                if ((kg & ~GNO_UNION16_KEY_MASK) != g_hi) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

static inline __attribute__((always_inline)) uint64_t pa65_read_with_parent_impl(
    const V65Workload *w, const PackedArena65 *pa, const PackedArena65 *parent_pa,
    uint32_t rk, uint32_t filter_gran, const int is_w16, const int is_quad, const int parent_quad,
    const int use_union, uint64_t *union_hits
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (use_union) {
        uint64_t sbit = __builtin_expect(filter_gran == GNO_UNION16_FILTER_SECTOR64, 1)
            ? (1ULL << (off >> 3))
            : ((filter_gran == GNO_UNION16_FILTER_LINE128) ? (1ULL << (off >> 4)) : 1ULL);
        if (__builtin_expect((pa->union_sector_bm[pg] & sbit) == 0ULL, 1)) {
            (*union_hits)++;
            return w->root_flat[rk];
        }
    }
    uint64_t pbit = 1ULL << (pg & 63u);
    uint32_t pword = pg >> 6;
    if (pa) {
        if ((pa->dense_bm[pword] & pbit) != 0ULL) {
            return pa->dense_pool[pa->emeta[pg].dense_idx_p1 - 1u].vals[off];
        }
        int may_hit;
        if (__builtin_expect(filter_gran == GNO_UNION16_FILTER_SECTOR64, 1)) {
            may_hit = (pa->sector_bm[pg] & (1ULL << (off >> 3))) != 0ULL;
        } else if (filter_gran == GNO_UNION16_FILTER_LINE128) {
            may_hit = (pa->sector_bm[pg] & (1ULL << (off >> 4))) != 0ULL;
        } else {
            may_hit = (pa->page_dirty_bm[pword] & pbit) != 0ULL;
        }
        if (may_hit) {
            uint64_t v = 0;
            if (pa65_sparse_probe_impl(pa, rk, &v, is_w16, is_quad)) return v;
        }
    }
    if (parent_pa) {
        if ((parent_pa->dense_bm[pword] & pbit) != 0ULL) {
            return parent_pa->dense_pool[parent_pa->emeta[pg].dense_idx_p1 - 1u].vals[off];
        }
        int may_hit;
        if (__builtin_expect(filter_gran == GNO_UNION16_FILTER_SECTOR64, 1)) {
            may_hit = (parent_pa->sector_bm[pg] & (1ULL << (off >> 3))) != 0ULL;
        } else if (filter_gran == GNO_UNION16_FILTER_LINE128) {
            may_hit = (parent_pa->sector_bm[pg] & (1ULL << (off >> 4))) != 0ULL;
        } else {
            may_hit = (parent_pa->page_dirty_bm[pword] & pbit) != 0ULL;
        }
        if (may_hit) {
            uint64_t v = 0;
            if (pa65_sparse_probe_impl(parent_pa, rk, &v, is_w16, parent_quad)) return v;
        }
    }
    return w->root_flat[rk];
}

static void pa65_copy_parent_page(uint64_t *dst_vals, uint32_t pg, const V65Workload *w,
                                  const PackedArena65 *parent_pa) {
    if (parent_pa) {
        uint32_t di = parent_pa->emeta[pg].dense_idx_p1;
        if (di != 0u) {
            memcpy(dst_vals, parent_pa->dense_pool[di - 1u].vals, GNO_UNION16_PAGE_BYTES);
        } else {
            memcpy(dst_vals, (w->root_flat + ((size_t)pg << 9)), GNO_UNION16_PAGE_BYTES);
            if (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                for (uint32_t i = 0; i < parent_pa->count; i++) {
                    uint32_t s = parent_pa->dirty_slots[i];
                    uint32_t rk = pa65_slot_key(parent_pa, s);
                    if ((rk >> 9) == pg) dst_vals[rk & 511u] = pa65_slot_val(parent_pa, s);
                }
            }
        }
    } else {
        memcpy(dst_vals, (w->root_flat + ((size_t)pg << 9)), GNO_UNION16_PAGE_BYTES);
    }
}

static void pa65_promote_page(PackedArena65 *a, uint32_t pg, const V65Workload *w,
                              const PackedArena65 *parent_pa) {
    if (a->dense_cnt >= GNO_UNION16_MAX_DENSE_POOL) return;
    uint32_t idx = a->dense_cnt;
    DensePage65 *dp = &a->dense_pool[idx];
    memset(dp->dirty_bm, 0, sizeof(dp->dirty_bm));
    memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
    dp->dirty_cnt = 0;
    dp->epoch_cnt = 0;

    pa65_copy_parent_page(dp->vals, pg, w, parent_pa);

    uint32_t eg = a->epoch_gen;
    for (uint32_t i = 0; i < a->count; i++) {
        uint32_t s = a->dirty_slots[i];
        uint32_t rk = pa65_slot_key(a, s);
        if ((rk >> 9) == pg) {
            uint32_t off = rk & 511u;
            dp->vals[off] = pa65_slot_val(a, s);
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) { dp->dirty_bm[off >> 6] |= bit; dp->dirty_cnt++; }
            if (pa65_slot_epoch(a, s) == eg && !(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit; dp->epoch_cnt++;
            }
        }
    }
    a->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
    a->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
    a->dense_list[a->dense_cnt++] = (uint16_t)pg;
    if (a->union_enabled) a->union_sector_bm[pg] = ~0ULL;
    a->pages_promoted++;
}

static inline __attribute__((always_inline)) void pa65_record_new_slot(
    PackedArena65 *a, uint32_t pg, uint32_t off, uint32_t slot, ExecMeta65 *em,
    const V65Workload *w, const PackedArena65 *parent_pa, uint32_t filter_gran
) {
    a->dirty_slots[a->count++] = slot;
    a->epoch_slots[a->epoch_cnt++] = slot;
    uint32_t pe = ++em->epoch_cnt;
    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
    uint64_t pbit = 1ULL << (pg & 63u);
    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
        a->page_dirty_bm[pg >> 6] |= pbit;
        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
    }
    if (__builtin_expect(filter_gran == GNO_UNION16_FILTER_SECTOR64, 1)) {
        uint64_t sb = 1ULL << (off >> 3);
        a->sector_bm[pg] |= sb;
        if (a->union_enabled) a->union_sector_bm[pg] |= sb;
    } else if (filter_gran == GNO_UNION16_FILTER_LINE128) {
        uint64_t sb = 1ULL << (off >> 4);
        a->sector_bm[pg] |= sb;
        if (a->union_enabled) a->union_sector_bm[pg] |= sb;
    } else {
        if (a->union_enabled) a->union_sector_bm[pg] = ~0ULL;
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
    int *existed, uint64_t *old_val, const int is_w16, const int is_quad
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    ExecMeta65 *em = &a->emeta[pg];
    uint32_t di = em->dense_idx_p1;
    if (di != 0u) {
        /* Branchless dense-page dirty & epoch bitmask update */
        DensePage65 *dp = &a->dense_pool[di - 1u];
        *existed = 1;
        *old_val = dp->vals[off];
        dp->vals[off] = val;
        uint32_t widx = off >> 6;
        uint64_t bit = 1ULL << (off & 63u);
        uint64_t old_db = dp->dirty_bm[widx];
        uint64_t old_eb = dp->epoch_bm[widx];
        uint32_t new_d = ((old_db & bit) == 0ULL);
        uint32_t new_e = ((old_eb & bit) == 0ULL);
        dp->dirty_bm[widx] = old_db | bit;
        dp->epoch_bm[widx] = old_eb | bit;
        uint32_t dc = dp->dirty_cnt + new_d;
        uint32_t ec = dp->epoch_cnt + new_e;
        dp->dirty_cnt = dc;
        dp->epoch_cnt = ec;
        a->total_dirty_est += new_d;
        if (dc > a->max_pg_dirty) a->max_pg_dirty = dc;
        if (ec > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = ec;
        return UINT32_MAX;
    }

    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t eg = a->epoch_gen;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v65(rk, b_mask, a->hfn, is_w16);
    uint32_t step = 1u;

    if (is_w16) {
        Bucket16_65 *buckets = (Bucket16_65 *)a->bucket_mem;
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            Bucket16_65 *b = &buckets[b_idx];
            __m512i v_kg = _mm512_load_si512((const void *)b->key_gen);
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 4u) | lane;
                *existed = 1;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask16)0xFFFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
                uint32_t slot = (b_idx << 4u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                *existed = 0;
                pa65_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket16_65 *b = &buckets[b_idx];
            __m256i v0 = _mm256_load_si256((const __m256i *)&b->key_gen[0]);
            __m256i v1 = _mm256_load_si256((const __m256i *)&b->key_gen[8]);
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            int hit = h0 | (h1 << 8);
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 4u) | lane;
                *existed = 1;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            int l0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            int l1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            int live = l0 | (l1 << 8);
            if (__builtin_expect(live != 0xFFFF, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFF));
                uint32_t slot = (b_idx << 4u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                *existed = 0;
                pa65_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket16_65 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) {
                    uint32_t slot = (b_idx << 4u) | lane;
                    *existed = 1; *old_val = b->val[lane]; b->val[lane] = val;
                    if (b->epoch_stamp[lane] != eg) {
                        b->epoch_stamp[lane] = eg; a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot;
                }
                if ((kg & ~GNO_UNION16_KEY_MASK) != g_hi) {
                    uint32_t slot = (b_idx << 4u) | lane;
                    b->key_gen[lane] = target; b->epoch_stamp[lane] = eg; b->val[lane] = val;
                    *existed = 0;
                    pa65_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                    return slot;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
        Bucket8_65 *buckets = (Bucket8_65 *)a->bucket_mem;
#if defined(__AVX512VL__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket8_65 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            __mmask8 hit = _mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 3u) | lane;
                *existed = 1;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            __mmask8 live = _mm256_cmpeq_epi32_mask(_mm256_and_si256(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask8)0xFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFu));
                uint32_t slot = (b_idx << 3u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                *existed = 0;
                pa65_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket8_65 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 3u) | lane;
                *existed = 1; *old_val = b->val[lane]; b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg; a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
                uint32_t slot = (b_idx << 3u) | lane;
                b->key_gen[lane] = target; b->epoch_stamp[lane] = eg; b->val[lane] = val;
                *existed = 0;
                pa65_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket8_65 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) {
                    uint32_t slot = (b_idx << 3u) | lane;
                    *existed = 1; *old_val = b->val[lane]; b->val[lane] = val;
                    if (b->epoch_stamp[lane] != eg) {
                        b->epoch_stamp[lane] = eg; a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot;
                }
                if ((kg & ~GNO_UNION16_KEY_MASK) != g_hi) {
                    uint32_t slot = (b_idx << 3u) | lane;
                    b->key_gen[lane] = target; b->epoch_stamp[lane] = eg; b->val[lane] = val;
                    *existed = 0;
                    pa65_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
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
    PackedArena65 *a, uint32_t rk, uint64_t val, uint32_t filter_gran, const int is_w16, const int is_quad
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v65(rk, b_mask, a->hfn, is_w16);
    uint32_t step = 1u;

    if (is_w16) {
        Bucket16_65 *buckets = (Bucket16_65 *)a->bucket_mem;
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            Bucket16_65 *b = &buckets[b_idx];
            __m512i v_kg = _mm512_load_si512((const void *)b->key_gen);
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask16)0xFFFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_UNION16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_UNION16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket16_65 *b = &buckets[b_idx];
            __m256i v0 = _mm256_load_si256((const __m256i *)&b->key_gen[0]);
            __m256i v1 = _mm256_load_si256((const __m256i *)&b->key_gen[8]);
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            int hit = h0 | (h1 << 8);
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            int l0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            int l1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            int live = l0 | (l1 << 8);
            if (__builtin_expect(live != 0xFFFF, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFF));
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_UNION16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_UNION16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket16_65 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { b->val[lane] = val; return; }
                if ((kg & ~GNO_UNION16_KEY_MASK) != g_hi) {
                    b->key_gen[lane] = target; b->val[lane] = val;
                    uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                    if (filter_gran == GNO_UNION16_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_UNION16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
        Bucket8_65 *buckets = (Bucket8_65 *)a->bucket_mem;
#if defined(__AVX512VL__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket8_65 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            __mmask8 hit = _mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            __mmask8 live = _mm256_cmpeq_epi32_mask(_mm256_and_si256(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask8)0xFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFu));
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_UNION16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_UNION16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_UNION16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket8_65 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_UNION16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_UNION16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket8_65 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { b->val[lane] = val; return; }
                if ((kg & ~GNO_UNION16_KEY_MASK) != g_hi) {
                    b->key_gen[lane] = target; b->val[lane] = val;
                    uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                    if (filter_gran == GNO_UNION16_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_UNION16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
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
        uint32_t rk = pa65_slot_key(pa, pa->dirty_slots[i]);
        if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) total++;
    }
    for (uint32_t i = 0; i < pa->dense_cnt; i++) total += pa->dense_pool[i].dirty_cnt;
    return total;
}

static inline size_t pa65_bucket_table_bytes(const PackedArena65 *pa) {
    return (size_t)(pa->bucket_mask + 1u) << (pa->is_w16 ? 8u : 7u);
}

typedef struct Union16RingSeg {
    GnoUnion16IpcDesc     *descs;
    uint32_t              count;
    struct Union16RingSeg *next;
} Union16RingSeg;

typedef struct {
    Union16RingSeg *head;
    Union16RingSeg *tail;
    uint32_t       seg_cap;
} Union16Ring;

static void union16_ring_init(Union16Ring *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    Union16RingSeg *s = (Union16RingSeg *)calloc(1, sizeof(Union16RingSeg));
    s->descs = (GnoUnion16IpcDesc *)malloc(r->seg_cap * sizeof(GnoUnion16IpcDesc));
    r->head = r->tail = s;
}

static inline void union16_ring_push(Union16Ring *r, const GnoUnion16IpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        Union16RingSeg *ns = (Union16RingSeg *)calloc(1, sizeof(Union16RingSeg));
        ns->descs = (GnoUnion16IpcDesc *)malloc(r->seg_cap * sizeof(GnoUnion16IpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}

static void union16_ring_free(Union16Ring *r) {
    Union16RingSeg *s = r->head;
    while (s) { Union16RingSeg *nx = s->next; free(s->descs); free(s); s = nx; }
}

typedef struct {
    uint32_t off_recs; /* multiple of 16 -> 64B aligned in keys[], 128B aligned in vals[] */
    uint32_t len;
} Union16CkptSeg;

typedef struct __attribute__((aligned(64))) {
    uint32_t *keys;         /* 64B-aligned, cap_recs + 16 elements (4 B/rec) */
    uint64_t *vals;         /* 64B-aligned, cap_recs + 16 elements (8 B/rec) */
    uint32_t  cap_recs;
    uint32_t  used_recs;
    uint64_t  slab_allocs;
    uint64_t  malloc_calls;
} CkptSlab65;

static void ckpt_slab65_init(CkptSlab65 *s, uint32_t init_recs) {
    memset(s, 0, sizeof(*s));
    void *km = NULL, *vm = NULL;
    size_t kbytes = (size_t)(init_recs + GNO_UNION16_CKPT_TAIL_PAD) * sizeof(uint32_t);
    size_t vbytes = (size_t)(init_recs + GNO_UNION16_CKPT_TAIL_PAD) * sizeof(uint64_t);
    if (posix_memalign(&km, 64u, kbytes) != 0 || km == NULL) abort();
    if (posix_memalign(&vm, 64u, vbytes) != 0 || vm == NULL) abort();
    memset((uint32_t *)km + init_recs, 0, GNO_UNION16_CKPT_TAIL_PAD * sizeof(uint32_t));
    memset((uint64_t *)vm + init_recs, 0, GNO_UNION16_CKPT_TAIL_PAD * sizeof(uint64_t));
    s->keys = (uint32_t *)km;
    s->vals = (uint64_t *)vm;
    s->cap_recs = init_recs;
    s->used_recs = 0u;
}

static void ckpt_slab65_free(CkptSlab65 *s) {
    free(s->keys);
    free(s->vals);
    memset(s, 0, sizeof(*s));
}

static inline uint32_t ckpt_slab65_alloc(CkptSlab65 *s, uint32_t n_recs) {
    uint32_t need    = (n_recs ? n_recs : 1u);
    uint32_t aligned = (need + 15u) & ~15u; /* 16-rec alignment: 64B in keys[], 128B in vals[] */
    if (__builtin_expect(s->used_recs + aligned > s->cap_recs, 0)) {
        uint32_t new_cap = s->cap_recs ? (s->cap_recs * 2u) : GNO_UNION16_CKPT_INIT_RECS;
        while (new_cap < s->used_recs + aligned) new_cap *= 2u;
        void *nk = NULL, *nv = NULL;
        if (posix_memalign(&nk, 64u, (size_t)(new_cap + GNO_UNION16_CKPT_TAIL_PAD) * sizeof(uint32_t)) != 0 || !nk) abort();
        if (posix_memalign(&nv, 64u, (size_t)(new_cap + GNO_UNION16_CKPT_TAIL_PAD) * sizeof(uint64_t)) != 0 || !nv) abort();
        if (s->used_recs > 0u) {
            memcpy(nk, s->keys, (size_t)s->used_recs * sizeof(uint32_t));
            memcpy(nv, s->vals, (size_t)s->used_recs * sizeof(uint64_t));
        }
        memset((uint32_t *)nk + new_cap, 0, GNO_UNION16_CKPT_TAIL_PAD * sizeof(uint32_t));
        memset((uint64_t *)nv + new_cap, 0, GNO_UNION16_CKPT_TAIL_PAD * sizeof(uint64_t));
        free(s->keys);
        free(s->vals);
        s->keys = (uint32_t *)nk;
        s->vals = (uint64_t *)nv;
        s->cap_recs = new_cap;
        s->malloc_calls++;
    }
    uint32_t off = s->used_recs;
    s->used_recs += aligned;
    s->slab_allocs++;
    return off;
}

typedef struct {
    CkptSlab65     *slab;
    Union16CkptSeg  segs[GNO_UNION16_NUM_CKPTS + 1u];
    uint32_t        num_segs;
    uint32_t        total_recs;
    uint32_t        max_pg_dirty_hint;
    uint32_t        active_pages_hint;
    uint64_t        compactions;
    uint64_t        written_bytes;
} Union16CkptChain;

static void union16_ckpt_reset(Union16CkptChain *c) {
    if (c->slab) c->slab->used_recs = 0u;
    c->num_segs = 0; c->total_recs = 0; c->max_pg_dirty_hint = 0; c->active_pages_hint = 0;
}

static void union16_ckpt_emit(Union16CkptChain *c, PackedArena65 *pa, uint32_t rho_thresh_pct) {
    uint32_t k_unique = 0, k_epoch = 0;
    if (pa->dense_cnt == 0u) {
        k_unique = pa->count;
        k_epoch = pa->epoch_cnt;
    } else {
        for (uint32_t i = 0; i < pa->count; i++) {
            uint32_t rk = pa65_slot_key(pa, pa->dirty_slots[i]);
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_unique++;
        }
        for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
            uint32_t rk = pa65_slot_key(pa, pa->epoch_slots[i]);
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
        c->slab->used_recs = 0u;
        c->num_segs = 0; c->total_recs = 0;
        uint32_t off_recs = ckpt_slab65_alloc(c->slab, k_unique);
        uint32_t * __restrict kbuf = c->slab->keys + off_recs;
        uint64_t * __restrict vbuf = c->slab->vals + off_recs;
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t sl = pa->dirty_slots[i];
                kbuf[idx] = pa65_slot_key(pa, sl);
                vbuf[idx] = pa65_slot_val(pa, sl);
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t sl = pa->dirty_slots[i];
                uint32_t rk = pa65_slot_key(pa, sl);
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    kbuf[idx] = rk; vbuf[idx] = pa65_slot_val(pa, sl); idx++;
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
                        kbuf[idx] = (pg << 9) | off; vbuf[idx] = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->segs[0].off_recs = off_recs; c->segs[0].len = idx; c->num_segs = 1u; c->total_recs = idx;
        c->max_pg_dirty_hint = pa->max_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->compactions++;
        c->written_bytes += (uint64_t)idx * GNO_UNION16_CKPT_REC_BYTES;
    } else {
        uint32_t off_recs = ckpt_slab65_alloc(c->slab, k_epoch);
        uint32_t * __restrict kbuf = c->slab->keys + off_recs;
        uint64_t * __restrict vbuf = c->slab->vals + off_recs;
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t sl = pa->epoch_slots[i];
                kbuf[idx] = pa65_slot_key(pa, sl);
                vbuf[idx] = pa65_slot_val(pa, sl);
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t sl = pa->epoch_slots[i];
                uint32_t rk = pa65_slot_key(pa, sl);
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    kbuf[idx] = rk; vbuf[idx] = pa65_slot_val(pa, sl); idx++;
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
                        kbuf[idx] = (pg << 9) | off; vbuf[idx] = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->segs[c->num_segs].off_recs = off_recs; c->segs[c->num_segs].len = idx; c->num_segs++;
        c->total_recs += idx;
        c->max_pg_dirty_hint += pa->max_epoch_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->written_bytes += (uint64_t)idx * GNO_UNION16_CKPT_REC_BYTES;
    }

    if (pa->epoch_cnt > 0u) {
        pa->epoch_gen++;
        if (pa->epoch_gen == 0u) {
            if (pa->is_w16) {
                Bucket16_65 *b16 = (Bucket16_65 *)pa->bucket_mem;
                for (uint32_t i = 0; i < PACKED65_NUM_BUCKETS16; i++) memset(b16[i].epoch_stamp, 0, sizeof(b16[i].epoch_stamp));
            } else {
                Bucket8_65 *b8 = (Bucket8_65 *)pa->bucket_mem;
                for (uint32_t i = 0; i < PACKED65_NUM_BUCKETS8; i++) memset(b8[i].epoch_stamp, 0, sizeof(b8[i].epoch_stamp));
            }
            pa->epoch_gen = 1u;
        }
        pa->epoch_cnt = 0;
        for (uint32_t i = 0; i < pa->touched_cnt; i++) pa->emeta[pa->touched_pages[i]].epoch_cnt = 0u;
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
    GnoUnion16Config    cfg;
    uint32_t           mode;
    uint32_t           filter_gran;
    uint32_t           is_w16;
    uint32_t           adapt_pf_mode;
    uint32_t           rec_m4;
    uint32_t           union_filter_mode;
    uint32_t           read_hash_mode;
    uint32_t           eff_promote_thresh;
    PackedArena65     *gen1_pa[GNO_UNION16_GEN1_END];
    GnoUnion16CapEntry *caps[GNO_UNION16_GEN1_END];
    uint32_t           cap_cnt[GNO_UNION16_GEN1_END];
    Union16Ring         rings[GNO_UNION16_NUM_ASIDS];
    Union16CkptChain    chains[GNO_UNION16_NUM_ASIDS];

    uint32_t           dag_q[32];
    _Atomic uint32_t   dag_ready[32];
    _Atomic uint32_t   dag_head;
    _Atomic uint32_t   dag_tail;
    _Atomic uint32_t   dag_done;
    _Atomic uint64_t   p0_dirty_sum;
    _Atomic uint64_t   p0_active_pages_sum;
    _Atomic uint32_t   p0_done_cnt;

    _Atomic uint32_t   rec_next_asid;
    uint64_t           asid_rec_xor[GNO_UNION16_NUM_ASIDS];
    uint64_t           asid_rec_promoted[GNO_UNION16_NUM_ASIDS];
    uint64_t           asid_pass0_skips[GNO_UNION16_NUM_ASIDS];
    uint64_t           asid_rec_fast_pairs[GNO_UNION16_NUM_ASIDS];
    uint64_t           asid_rec_m4_fast_pages[GNO_UNION16_NUM_ASIDS];
    uint64_t           asid_filter_ipc_skips[GNO_UNION16_NUM_ASIDS];
    uint64_t           asid_filter_rec_skips[GNO_UNION16_NUM_ASIDS];
    uint64_t           asid_slot_undos[GNO_UNION16_NUM_ASIDS];
    uint64_t           asid_adaptive_quad[GNO_UNION16_NUM_ASIDS];

    uint64_t asid_read_xor[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_ipc_xor[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_faults[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_cap_faults[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_comm_w[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_abort_w[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_ipc_comm[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_ipc_abort[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_exec_promoted[GNO_UNION16_NUM_ASIDS];
    double   asid_ipc_us[GNO_UNION16_NUM_ASIDS];
    double   asid_ckpt_us[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_pf_enabled_p0[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_pf_enabled_p1[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_pf_enabled_rec[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_union_enabled_p1[GNO_UNION16_NUM_ASIDS];
    uint64_t asid_union_read_hits[GNO_UNION16_NUM_ASIDS];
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
    if (sh->cfg.probe_step_mode == GNO_UNION16_PROBE_LINEAR) return 0u;
    if (sh->cfg.probe_step_mode == GNO_UNION16_PROBE_QUAD) return 1u;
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

typedef struct { uint32_t raw_key; uint32_t slot; int existed; uint64_t old_val; } Union16Undo;

typedef struct {
    uint32_t tx;
    uint32_t msg_seq;
    uint64_t read_xor;
    uint64_t faults;
    uint64_t comm_w;
    uint64_t abort_w;
    uint64_t ipc_comm;
    uint64_t ipc_abort;
    uint64_t slot_undos;
    double   t_ipc;
} V65Phase0State;

static inline __attribute__((always_inline)) void exec_phase0_loop_range_impl(
    V65Shared *sh, uint32_t a, PackedArena65 *pa, V65Phase0State *st,
    uint32_t start_base, uint32_t limit_n,
    const int is_w16, const int is_quad, const int pf_dist
) {
    const V65Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t tx = st->tx;
    uint32_t msg_seq = st->msg_seq;

    Union16Undo undo[GNO_UNION16_TX_BATCH];
    uint64_t read_xor = st->read_xor, faults = st->faults, comm_w = st->comm_w;
    uint64_t abort_w = st->abort_w, ipc_comm = st->ipc_comm, ipc_abort = st->ipc_abort;
    uint64_t slot_undos = st->slot_undos;
    double t_ipc = st->t_ipc;
    const int vec_rhash = (sh->read_hash_mode != GNO_UNION16_RHASH_SCALAR);
    uint32_t rk_rbuf[8] __attribute__((aligned(64)));
    uint64_t v_rbuf[8]  __attribute__((aligned(64)));
    uint32_t rbuf_n = 0u;

    for (uint32_t base = start_base; base < limit_n; base += GNO_UNION16_TX_BATCH, tx++) {
        uint32_t end = base + GNO_UNION16_TX_BATCH;
        if (end > limit_n) end = limit_n;
        uint32_t ulen = 0;
        const uint32_t * __restrict key_op = w->p0_key_op[a];
        const uint64_t * __restrict vals   = w->p0_vals[a];
        for (uint32_t i = base; i < end; i++) {
            if (pf_dist > 0) {
                pa65_prefetch_op(w, pa, NULL, key_op[i + (uint32_t)pf_dist], fgran, is_w16, 0);
            }
            int32_t  ko = (int32_t)key_op[i];
            uint32_t rk = (uint32_t)ko & GNO_UNION16_KEY_MASK;
            uint32_t pg = rk >> 9;
            if (ko < 0) {
                if (__builtin_expect(!(w->page_perms[pg] & GNO_UNION16_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa65_exec_put_impl(pa, rk, vals[i], w, NULL, fgran, &ex, &ov, is_w16, is_quad);
                    undo[ulen].raw_key = rk; undo[ulen].slot = slot;
                    undo[ulen].existed = ex; undo[ulen].old_val = ov; ulen++;
                }
            } else {
                uint64_t v = pa65_read_with_parent_impl(w, pa, NULL, rk, fgran, is_w16, is_quad, 0, 0, NULL);
                if (vec_rhash) {
                    rk_rbuf[rbuf_n] = rk;
                    v_rbuf[rbuf_n]  = v;
                    if (++rbuf_n == 8u) {
                        read_xor ^= rec_hash_buf8_vec(a, rk_rbuf, v_rbuf);
                        rbuf_n = 0u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | rk) ^ v;
                }
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9, off = rk & 511u;
                uint64_t rv = undo[u].existed ? undo[u].old_val : w->root_flat[rk];
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) pa->dense_pool[di - 1u].vals[off] = rv;
                else {
                    uint32_t sl = undo[u].slot;
                    if (is_w16) ((Bucket16_65 *)pa->bucket_mem)[sl >> 4u].val[sl & 15u] = rv;
                    else        ((Bucket8_65 *)pa->bucket_mem)[sl >> 3u].val[sl & 7u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen; ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key65(&w->p0_key_op[a][base], end - base, m);
                uint32_t cid = sh->cap_cnt[a]++;
                uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_UNION16_CAP_CONSUME : (GNO_UNION16_CAP_R | GNO_UNION16_CAP_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a; sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_UNION16_SLICE_WORDS; sh->caps[a][cid].perms = perms;
                sh->caps[a][cid].gen_tag = gtag; sh->caps[a][cid].revoked = 0u;
                GnoUnion16IpcDesc d = { cid, a, bk, GNO_UNION16_SLICE_WORDS, gtag, 0u };
                union16_ring_push(&sh->rings[dst], &d);
                if ((msg_seq % 16u) == 5u) { sh->caps[a][cid].revoked = 1u; sh->caps[a][cid].gen_tag++; }
                ipc_comm++; msg_seq++;
            }
            t_ipc += (now_us() - ti0);
        }
    }

    if (rbuf_n > 0u) {
        read_xor ^= rec_hash_buf_tail(a, rk_rbuf, v_rbuf, rbuf_n);
    }
    st->tx = tx; st->msg_seq = msg_seq;
    st->read_xor = read_xor; st->faults = faults; st->comm_w = comm_w;
    st->abort_w = abort_w; st->ipc_comm = ipc_comm; st->ipc_abort = ipc_abort;
    st->slot_undos = slot_undos; st->t_ipc = t_ipc;
}

static __attribute__((noinline)) void exec_p0_w8_lin_pf0(V65Shared *sh, uint32_t a, PackedArena65 *pa, V65Phase0State *st, uint32_t sb, uint32_t lim)  { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 0, 0, 0); }
static __attribute__((noinline)) void exec_p0_w8_lin_pf4(V65Shared *sh, uint32_t a, PackedArena65 *pa, V65Phase0State *st, uint32_t sb, uint32_t lim)  { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 0, 0, 4); }
static __attribute__((noinline)) void exec_p0_w8_quad_pf0(V65Shared *sh, uint32_t a, PackedArena65 *pa, V65Phase0State *st, uint32_t sb, uint32_t lim) { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 0, 1, 0); }
static __attribute__((noinline)) void exec_p0_w16_lin_pf0(V65Shared *sh, uint32_t a, PackedArena65 *pa, V65Phase0State *st, uint32_t sb, uint32_t lim) { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 1, 0, 0); }
static __attribute__((noinline)) void exec_p0_w16_lin_pf4(V65Shared *sh, uint32_t a, PackedArena65 *pa, V65Phase0State *st, uint32_t sb, uint32_t lim) { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 1, 0, 4); }
static __attribute__((noinline)) void exec_p0_w16_quad_pf0(V65Shared *sh, uint32_t a, PackedArena65 *pa, V65Phase0State *st, uint32_t sb, uint32_t lim){ exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 1, 1, 0); }

static void exec_phase0_v65(V65Shared *sh, uint32_t a) {
    PackedArena65 *pa = sh->gen1_pa[a];
    uint32_t n = sh->w->p0_len[a];
    uint32_t est_w = (n * 60u) / 100u + 64u;
    uint32_t p0_quad = (sh->cfg.probe_step_mode == GNO_UNION16_PROBE_QUAD) ? 1u : 0u;
    pa65_reset(pa, sh->cfg.hash_fn, est_w, sh->eff_promote_thresh, sh->cfg.skew_mult,
               sh->cfg.load_factor_pct, p0_quad, sh->is_w16);

    V65Phase0State st;
    memset(&st, 0, sizeof(st));

    if (p0_quad || sh->adapt_pf_mode == GNO_UNION16_PF_OFF) {
        if (sh->is_w16) {
            if (p0_quad) exec_p0_w16_quad_pf0(sh, a, pa, &st, 0u, n);
            else         exec_p0_w16_lin_pf0(sh, a, pa, &st, 0u, n);
        } else {
            if (p0_quad) exec_p0_w8_quad_pf0(sh, a, pa, &st, 0u, n);
            else         exec_p0_w8_lin_pf0(sh, a, pa, &st, 0u, n);
        }
    } else if (sh->adapt_pf_mode == GNO_UNION16_PF_ALWAYS4) {
        sh->asid_pf_enabled_p0[a] = 1u;
        if (sh->is_w16) exec_p0_w16_lin_pf4(sh, a, pa, &st, 0u, n);
        else            exec_p0_w8_lin_pf4(sh, a, pa, &st, 0u, n);
    } else {
        /* Per-ASID adaptive 2-stage split: W=256 warmup with pf0, then gate remaining ops */
        uint32_t w_end = (n < GNO_UNION16_PF_P0_WARMUP_OPS) ? n : GNO_UNION16_PF_P0_WARMUP_OPS;
        if (sh->is_w16) exec_p0_w16_lin_pf0(sh, a, pa, &st, 0u, w_end);
        else            exec_p0_w8_lin_pf0(sh, a, pa, &st, 0u, w_end);
        if (w_end < n) {
            int use_pf4 = (pa->active_pages >= GNO_UNION16_PF_P0_ACTIVE_THRESH) &&
                          (pa65_bucket_table_bytes(pa) >= GNO_UNION16_PF_P0_TABLE_BYTES_THRESH);
            if (use_pf4) {
                sh->asid_pf_enabled_p0[a] = 1u;
                if (sh->is_w16) exec_p0_w16_lin_pf4(sh, a, pa, &st, w_end, n);
                else            exec_p0_w8_lin_pf4(sh, a, pa, &st, w_end, n);
            } else {
                if (sh->is_w16) exec_p0_w16_lin_pf0(sh, a, pa, &st, w_end, n);
                else            exec_p0_w8_lin_pf0(sh, a, pa, &st, w_end, n);
            }
        }
    }

    sh->asid_read_xor[a] ^= st.read_xor; sh->asid_faults[a] += st.faults;
    sh->asid_comm_w[a] += st.comm_w; sh->asid_abort_w[a] += st.abort_w;
    sh->asid_slot_undos[a] += st.slot_undos; sh->asid_ipc_comm[a] += st.ipc_comm;
    sh->asid_ipc_abort[a] += st.ipc_abort; sh->asid_ipc_us[a] += st.t_ipc;
    sh->asid_exec_promoted[a] += pa->pages_promoted;

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, pa65_total_unique_dirty(pa), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    uint32_t c0 = 6u + 2u * (a - 1u);
    dag_enqueue_v65(sh, a);
    dag_enqueue_v65(sh, c0);
    dag_enqueue_v65(sh, c0 + 1u);
}

static inline __attribute__((always_inline)) void exec_phase1_tx_loop_impl(
    V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *parent_pa,
    const int is_w16, const int is_quad, const int parent_quad, const int pf_dist, const int use_union
) {
    const V65Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_UNION16_NUM_CKPTS;
    if (epoch_len < GNO_UNION16_TX_BATCH) epoch_len = GNO_UNION16_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;

    Union16Undo undo[GNO_UNION16_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, slot_undos = 0, union_hits = 0;
    double t_ckpt = 0.0;
    const int vec_rhash = (sh->read_hash_mode != GNO_UNION16_RHASH_SCALAR);
    uint32_t rk_rbuf[8] __attribute__((aligned(64)));
    uint64_t v_rbuf[8]  __attribute__((aligned(64)));
    uint32_t rbuf_n = 0u;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_UNION16_TX_BATCH, tx++) {
        uint32_t end = base + GNO_UNION16_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        const uint32_t * __restrict key_op = w->p1_key_op[a];
        const uint64_t * __restrict vals   = w->p1_vals[a];
        for (uint32_t i = base; i < end; i++) {
            if (pf_dist > 0) {
                pa65_prefetch_op(w, pa, parent_pa, key_op[i + (uint32_t)pf_dist], fgran, is_w16, use_union);
            }
            int32_t  ko = (int32_t)key_op[i];
            uint32_t rk = (uint32_t)ko & GNO_UNION16_KEY_MASK;
            uint32_t pg = rk >> 9;
            if (ko < 0) {
                if (__builtin_expect(!(w->page_perms[pg] & GNO_UNION16_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa65_exec_put_impl(pa, rk, vals[i], w, parent_pa, fgran, &ex, &ov, is_w16, is_quad);
                    undo[ulen].raw_key = rk; undo[ulen].slot = slot;
                    undo[ulen].existed = ex; undo[ulen].old_val = ov; ulen++;
                }
            } else {
                uint64_t v = pa65_read_with_parent_impl(w, pa, parent_pa, rk, fgran, is_w16, is_quad, parent_quad, use_union, &union_hits);
                if (vec_rhash) {
                    rk_rbuf[rbuf_n] = rk;
                    v_rbuf[rbuf_n]  = v;
                    if (++rbuf_n == 8u) {
                        read_xor ^= rec_hash_buf8_vec(a, rk_rbuf, v_rbuf);
                        rbuf_n = 0u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | rk) ^ v;
                }
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9, off = rk & 511u;
                uint64_t rv = undo[u].existed
                    ? undo[u].old_val
                    : pa65_read_with_parent_impl(w, NULL, parent_pa, rk, fgran, is_w16, is_quad, parent_quad, 0, NULL);
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) pa->dense_pool[di - 1u].vals[off] = rv;
                else {
                    uint32_t s = undo[u].slot;
                    if (is_w16) ((Bucket16_65 *)pa->bucket_mem)[s >> 4u].val[s & 15u] = rv;
                    else        ((Bucket8_65 *)pa->bucket_mem)[s >> 3u].val[s & 7u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_UNION16_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            union16_ckpt_emit(&sh->chains[a], pa, sh->cfg.rho_thresh_pct);
            t_ckpt += (now_us() - tc0);
            ckpts_done++; next_ckpt += epoch_len;
        }
    }

    if (rbuf_n > 0u) {
        read_xor ^= rec_hash_buf_tail(a, rk_rbuf, v_rbuf, rbuf_n);
    }
    sh->asid_read_xor[a] ^= read_xor; sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w; sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos; sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_ckpt_us[a] += t_ckpt;
    sh->asid_union_read_hits[a] += union_hits;
}

static __attribute__((noinline)) void exec_p1_w8_ll_pf0_u0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf0_u1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf4_u0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 4, 0); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf4_u1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 4, 1); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf0_u0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf0_u1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf4_u0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 4, 0); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf4_u1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 4, 1); }
static __attribute__((noinline)) void exec_p1_w8_qq_pf0_u0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 1, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_qq_pf0_u1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 1, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf0_u0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf0_u1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf4_u0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 4, 0); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf4_u1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 4, 1); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf0_u0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf0_u1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf4_u0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 4, 0); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf4_u1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 4, 1); }
static __attribute__((noinline)) void exec_p1_w16_qq_pf0_u0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 1, 0, 0); }
static __attribute__((noinline)) void exec_p1_w16_qq_pf0_u1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 1, 0, 1); }

static inline __attribute__((always_inline)) void exec_phase1_ipc_impl(
    V65Shared *sh, uint32_t a, const int is_w16
) {
    const V65Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint64_t ipc_xor = 0, cap_faults = 0, ipc_chunks_skipped = 0;
    double ti0 = now_us();

    for (Union16RingSeg *seg = sh->rings[a].head; seg; seg = seg->next) {
        for (uint32_t m = 0; m < seg->count; m++) {
            /* H2(b): 2-ahead IPC descriptor prefetch */
            if (m + 2u < seg->count) {
                const GnoUnion16IpcDesc *nd = &seg->descs[m + 2u];
                __builtin_prefetch(&sh->caps[nd->sender_asid][nd->cap_id], 0, 3);
                const PackedArena65 *nspa = sh->gen1_pa[nd->sender_asid];
                uint32_t npg = nd->base_key >> 9;
                __builtin_prefetch(&nspa->sector_bm[npg], 0, 3);
                __builtin_prefetch(&w->root_flat[nd->base_key], 0, 3);
            }
            const GnoUnion16IpcDesc *d = &seg->descs[m];
            const GnoUnion16CapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
            if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_UNION16_CAP_R)) {
                cap_faults++; continue;
            }
            uint64_t acc = 0;
            uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
            uint32_t pg = d->base_key >> 9;
            uint32_t off = d->base_key & 511u;
            const PackedArena65 *spa = sh->gen1_pa[d->sender_asid];
            int sq = spa->use_quad ? 1 : 0;
            if ((spa->dense_bm[pg >> 6] & (1ULL << (pg & 63u))) != 0ULL) {
                uint32_t sdi = spa->emeta[pg].dense_idx_p1;
                acc = xor_slice64_ilp4(key_hi, d->base_key, &spa->dense_pool[sdi - 1u].vals[off]);
            } else if (fgran == GNO_UNION16_FILTER_SECTOR64) {
                uint32_t sbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 3)) & 0xFFULL);
                const uint64_t *rp = (w->root_flat + ((size_t)pg << 9));
                if (sbm == 0u) {
                    ipc_chunks_skipped += 8ULL;
                    acc = xor_slice64_ilp4(key_hi, d->base_key, &rp[off]);
                } else {
                    for (uint32_t c = 0; c < 8u; c++) {
                        uint32_t coff = off + (c << 3);
                        uint32_t cbase = d->base_key + (c << 3);
                        if (!(sbm & (1u << c))) {
                            ipc_chunks_skipped++;
                            acc ^= xor_sector8_vec(key_hi, cbase, &rp[coff]);
                        } else {
                            /* H2(b): 100%-vectorized dirty-sector IPC hashing */
                            uint64_t tmp[8] __attribute__((aligned(64)));
                            if (sq) {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, is_w16, 1)) v = rp[coff + j];
                                    tmp[j] = v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, is_w16, 0)) v = rp[coff + j];
                                    tmp[j] = v;
                                }
                            }
                            acc ^= xor_sector8_vec(key_hi, cbase, tmp);
                        }
                    }
                }
            } else if (fgran == GNO_UNION16_FILTER_LINE128) {
                uint32_t lbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 4)) & 0xFULL);
                const uint64_t *rp = (w->root_flat + ((size_t)pg << 9));
                if (lbm == 0u) {
                    ipc_chunks_skipped += 4ULL;
                    acc = xor_slice64_ilp4(key_hi, d->base_key, &rp[off]);
                } else {
                    for (uint32_t c = 0; c < 4u; c++) {
                        uint32_t coff = off + (c << 4);
                        uint32_t cbase = d->base_key + (c << 4);
                        if (!(lbm & (1u << c))) {
                            ipc_chunks_skipped++;
                            acc ^= xor_sector16_vec(key_hi, cbase, &rp[coff]);
                        } else {
                            uint64_t tmp[16] __attribute__((aligned(64)));
                            if (sq) {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, is_w16, 1)) v = rp[coff + j];
                                    tmp[j] = v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, is_w16, 0)) v = rp[coff + j];
                                    tmp[j] = v;
                                }
                            }
                            acc ^= xor_sector16_vec(key_hi, cbase, tmp);
                        }
                    }
                }
            } else if (!(spa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                acc = xor_slice64_ilp4(key_hi, d->base_key, &w->root_flat[d->base_key]);
            } else {
                uint64_t tmp[GNO_UNION16_SLICE_WORDS] __attribute__((aligned(64)));
                if (sq) {
                    for (uint32_t j = 0; j < GNO_UNION16_SLICE_WORDS; j++) {
                        tmp[j] = pa65_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_UNION16_FILTER_PAGE, is_w16, 0, 1, 0, NULL);
                    }
                } else {
                    for (uint32_t j = 0; j < GNO_UNION16_SLICE_WORDS; j++) {
                        tmp[j] = pa65_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_UNION16_FILTER_PAGE, is_w16, 0, 0, 0, NULL);
                    }
                }
                acc = xor_slice64_ilp4(key_hi, d->base_key, tmp);
            }
            ipc_xor ^= acc;
        }
    }
    sh->asid_ipc_xor[a] ^= ipc_xor; sh->asid_cap_faults[a] += cap_faults;
    sh->asid_filter_ipc_skips[a] += ipc_chunks_skipped; sh->asid_ipc_us[a] += (now_us() - ti0);
}

static __attribute__((noinline)) void exec_p1_ipc_w8(V65Shared *sh, uint32_t a)  { exec_phase1_ipc_impl(sh, a, 0); }
static __attribute__((noinline)) void exec_p1_ipc_w16(V65Shared *sh, uint32_t a) { exec_phase1_ipc_impl(sh, a, 1); }

static inline int decide_p1_pf4(const V65Shared *sh, const PackedArena65 *pa,
                                const PackedArena65 *parent_pa, uint32_t use_quad, int p_quad) {
    if (use_quad && p_quad) return 0;
    if (sh->adapt_pf_mode == GNO_UNION16_PF_OFF)     return 0;
    if (sh->adapt_pf_mode == GNO_UNION16_PF_ALWAYS4) return 1;
    uint32_t parent_sparse_pages = (parent_pa->active_pages > parent_pa->dense_cnt)
        ? (parent_pa->active_pages - parent_pa->dense_cnt) : 0u;
    size_t tbl_bytes = pa65_bucket_table_bytes(pa);
    return (parent_sparse_pages >= GNO_UNION16_PF_P1_PARENT_SPARSE_THRESH) &&
           (tbl_bytes >= GNO_UNION16_PF_P1_TABLE_BYTES_THRESH);
}

static void exec_phase1_v65(V65Shared *sh, uint32_t a, PackedArena65 *pa) {
    const V65Workload *w = sh->w;
    uint32_t parent_idx = (a >= GNO_UNION16_GEN1_END) ? (1u + (a - GNO_UNION16_GEN1_END) / 2u) : a;
    const PackedArena65 *parent_pa = sh->gen1_pa[parent_idx];
    int p_quad = parent_pa->use_quad ? 1 : 0;

    if (a >= GNO_UNION16_GEN1_END) {
        if (sh->is_w16) exec_p1_ipc_w16(sh, a);
        else            exec_p1_ipc_w8(sh, a);
    }

    uint32_t expected = predict_recs_v65(sh, a);
    uint32_t safe_exp = expected * 2u;
    uint32_t cap_writes = (w->p1_len[a] * 60u) / 100u + 64u;
    if (safe_exp > cap_writes) safe_exp = cap_writes;
    uint32_t use_quad = resolve_quad_v65(sh);
    if (sh->cfg.probe_step_mode == GNO_UNION16_PROBE_ADAPTIVE && use_quad) sh->asid_adaptive_quad[a]++;
    pa65_reset(pa, sh->cfg.hash_fn, safe_exp, sh->eff_promote_thresh, sh->cfg.skew_mult,
               sh->cfg.load_factor_pct, use_quad, sh->is_w16);

    int use_pf4 = decide_p1_pf4(sh, pa, parent_pa, use_quad, p_quad);
    if (use_pf4) sh->asid_pf_enabled_p1[a] = 1u;

    uint32_t parent_sparse_pages = (parent_pa->active_pages > parent_pa->dense_cnt)
        ? (parent_pa->active_pages - parent_pa->dense_cnt) : 0u;
    int use_union = (sh->union_filter_mode == GNO_UNION16_UNION_ALWAYS) ||
                    (sh->union_filter_mode == GNO_UNION16_UNION_ADAPTIVE &&
                     parent_sparse_pages >= GNO_UNION16_UNION_MIN_SPARSE_THRESH);
    pa->union_enabled = (uint32_t)use_union;
    if (use_union) {
        sh->asid_union_enabled_p1[a] = 1u;
        if (sh->filter_gran == GNO_UNION16_FILTER_PAGE) {
            memset(pa->union_sector_bm, 0, sizeof(pa->union_sector_bm));
            for (uint32_t i = 0; i < parent_pa->touched_cnt; i++) {
                pa->union_sector_bm[parent_pa->touched_pages[i]] = ~0ULL;
            }
            for (uint32_t i = 0; i < parent_pa->dense_cnt; i++) {
                pa->union_sector_bm[parent_pa->dense_list[i]] = ~0ULL;
            }
        } else {
            memcpy(pa->union_sector_bm, parent_pa->sector_bm, sizeof(pa->union_sector_bm));
            for (uint32_t i = 0; i < parent_pa->dense_cnt; i++) {
                pa->union_sector_bm[parent_pa->dense_list[i]] = ~0ULL;
            }
        }
    }

    if (sh->is_w16) {
        if (!use_quad) {
            if (use_pf4) {
                if (use_union) exec_p1_w16_ll_pf4_u1(sh, a, pa, parent_pa);
                else           exec_p1_w16_ll_pf4_u0(sh, a, pa, parent_pa);
            } else {
                if (use_union) exec_p1_w16_ll_pf0_u1(sh, a, pa, parent_pa);
                else           exec_p1_w16_ll_pf0_u0(sh, a, pa, parent_pa);
            }
        } else if (!p_quad) {
            if (use_pf4) {
                if (use_union) exec_p1_w16_ql_pf4_u1(sh, a, pa, parent_pa);
                else           exec_p1_w16_ql_pf4_u0(sh, a, pa, parent_pa);
            } else {
                if (use_union) exec_p1_w16_ql_pf0_u1(sh, a, pa, parent_pa);
                else           exec_p1_w16_ql_pf0_u0(sh, a, pa, parent_pa);
            }
        } else {
            if (use_union) exec_p1_w16_qq_pf0_u1(sh, a, pa, parent_pa);
            else           exec_p1_w16_qq_pf0_u0(sh, a, pa, parent_pa);
        }
    } else {
        if (!use_quad) {
            if (use_pf4) {
                if (use_union) exec_p1_w8_ll_pf4_u1(sh, a, pa, parent_pa);
                else           exec_p1_w8_ll_pf4_u0(sh, a, pa, parent_pa);
            } else {
                if (use_union) exec_p1_w8_ll_pf0_u1(sh, a, pa, parent_pa);
                else           exec_p1_w8_ll_pf0_u0(sh, a, pa, parent_pa);
            }
        } else if (!p_quad) {
            if (use_pf4) {
                if (use_union) exec_p1_w8_ql_pf4_u1(sh, a, pa, parent_pa);
                else           exec_p1_w8_ql_pf4_u0(sh, a, pa, parent_pa);
            } else {
                if (use_union) exec_p1_w8_ql_pf0_u1(sh, a, pa, parent_pa);
                else           exec_p1_w8_ql_pf0_u0(sh, a, pa, parent_pa);
            }
        } else {
            if (use_union) exec_p1_w8_qq_pf0_u1(sh, a, pa, parent_pa);
            else           exec_p1_w8_qq_pf0_u0(sh, a, pa, parent_pa);
        }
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

static inline __attribute__((always_inline)) void recover_asid_body_impl(
    V65Shared *sh, uint32_t a, PackedArena65 *arena, const PackedArena65 *parent_pa,
    const int is_w16, const int is_quad, const int parent_quad, const int pf_dist
) {
    const V65Workload *w = sh->w;
    const Union16CkptChain *ch = &sh->chains[a];
    uint32_t fgran = sh->filter_gran;
    uint64_t promoted = 0, pass0_skipped = 0, rec_probes_skipped = 0;

    int can_promote = (sh->cfg.pre_promote_rec && sh->eff_promote_thresh < 512u &&
                       should_promote_v65(ch->max_pg_dirty_hint, ch->total_recs, ch->active_pages_hint,
                                          sh->eff_promote_thresh, sh->cfg.skew_mult));

    if (!can_promote) {
        pass0_skipped = 1ULL;
    } else {
        uint16_t pg_cnt[GNO_UNION16_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_UNION16_NUM_PAGES];
        uint32_t touched_cnt = 0;
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            /* H2(a): Pass-0 reads only compact 4B/rec keys[] (4x less traffic than 16B AoS) */
            const uint32_t * __restrict keys = ch->slab->keys + ch->segs[s].off_recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t pg = keys[i] >> 9;
                if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                pg_cnt[pg]++;
            }
        }
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (should_promote_v65(pg_cnt[pg], ch->total_recs, touched_cnt, sh->eff_promote_thresh, sh->cfg.skew_mult) &&
                arena->dense_cnt < GNO_UNION16_MAX_DENSE_POOL) {
                uint32_t idx = arena->dense_cnt;
                DensePage65 *dp = &arena->dense_pool[idx];
                pa65_copy_parent_page(dp->vals, pg, w, parent_pa);
                arena->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
                arena->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
                arena->dense_list[arena->dense_cnt++] = (uint16_t)pg;
                promoted++;
            }
        }
    }

    if (arena->dense_cnt == 0u) {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const uint32_t * __restrict keys = ch->slab->keys + ch->segs[s].off_recs;
            const uint64_t * __restrict vals = ch->slab->vals + ch->segs[s].off_recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                if (pf_dist > 0 && i + (uint32_t)pf_dist < len) {
                    uint32_t b_idx = hash_bucket_v65(keys[i + (uint32_t)pf_dist], arena->bucket_mask, arena->hfn, is_w16);
                    if (is_w16) __builtin_prefetch(&((const Bucket16_65 *)arena->bucket_mem)[b_idx].key_gen[0], 1, 3);
                    else        __builtin_prefetch(&((const Bucket8_65 *)arena->bucket_mem)[b_idx].key_gen[0], 1, 3);
                }
                pa65_rec_put_impl(arena, keys[i], vals[i], fgran, is_w16, is_quad);
            }
        }
    } else {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const uint32_t * __restrict keys = ch->slab->keys + ch->segs[s].off_recs;
            const uint64_t * __restrict vals = ch->slab->vals + ch->segs[s].off_recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                if (pf_dist > 0 && i + (uint32_t)pf_dist < len) {
                    uint32_t prk = keys[i + (uint32_t)pf_dist];
                    if (arena->emeta[prk >> 9].dense_idx_p1 == 0u) {
                        uint32_t b_idx = hash_bucket_v65(prk, arena->bucket_mask, arena->hfn, is_w16);
                        if (is_w16) __builtin_prefetch(&((const Bucket16_65 *)arena->bucket_mem)[b_idx].key_gen[0], 1, 3);
                        else        __builtin_prefetch(&((const Bucket8_65 *)arena->bucket_mem)[b_idx].key_gen[0], 1, 3);
                    }
                }
                uint32_t rk = keys[i];
                uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                if (di != 0u) arena->dense_pool[di - 1u].vals[rk & 511u] = vals[i];
                else pa65_rec_put_impl(arena, rk, vals[i], fgran, is_w16, is_quad);
            }
        }
    }

    uint64_t rxor = 0, fast_pairs = 0, m4_fast_pages = 0;
    uint32_t shift = (fgran == GNO_UNION16_FILTER_SECTOR64) ? 3u : 4u;
    int use_m4 = (sh->rec_m4 != 0u);
    int pending_p = -1;
    const uint64_t *pending_ptr = NULL;
    uint32_t rk_buf[8] __attribute__((aligned(64)));
    uint64_t v_buf[8]  __attribute__((aligned(64)));
    uint32_t buf_n = 0u;

    for (uint32_t blk = 0; blk < (GNO_UNION16_NUM_PAGES / 64u); blk++) {
        uint64_t a_dbm = arena->dense_bm[blk];
        uint64_t a_sbm = arena->page_dirty_bm[blk];
        uint64_t p_dbm = parent_pa->dense_bm[blk];
        uint64_t p_sbm = parent_pa->page_dirty_bm[blk];
        uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;
        uint32_t base_p = blk << 6;
        if (any_bm == 0ULL) {
            for (uint32_t k = 0; k < 64u; k += 2u) {
                if (k + 4u < 64u) {
                    uint32_t np0 = base_p + k + 4u;
                    uint32_t np1 = base_p + k + 5u;
                    __builtin_prefetch((w->root_flat + ((size_t)np0 << 9)) + ((np0 * 37u + a * 17u) & 511u), 0, 3);
                    __builtin_prefetch((w->root_flat + ((size_t)np1 << 9)) + ((np1 * 37u + a * 17u) & 511u), 0, 3);
                }
                rxor ^= rec_verify_page4_x2_vec(a, base_p + k, w->root_flat + ((size_t)(base_p + k) << 9),
                                                base_p + k + 1u, w->root_flat + ((size_t)(base_p + k + 1u) << 9));
            }
            fast_pairs += 32ULL;
            m4_fast_pages += 64ULL;
            continue;
        }
        if (use_m4) {
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                uint64_t bit = 1ULL << k;
                const uint64_t *fast_ptr = NULL;
                if (!(any_bm & bit)) {
                    fast_ptr = w->root_flat + ((size_t)p << 9);
                } else if (a_dbm & bit) {
                    fast_ptr = arena->dense_pool[arena->emeta[p].dense_idx_p1 - 1u].vals;
                } else {
                    uint32_t o0 = (p * 37u + a * 17u) & 511u;
                    uint32_t o1 = (o0 + 113u) & 511u;
                    uint32_t o2 = (o0 + 226u) & 511u;
                    uint32_t o3 = (o0 + 339u) & 511u;
                    uint64_t m4 = (1ULL << (o0 >> shift)) | (1ULL << (o1 >> shift)) |
                                  (1ULL << (o2 >> shift)) | (1ULL << (o3 >> shift));
                    uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_UNION16_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit) ? 1 : 0;
                    if (p_is_dense) {
                        if ((asbm & m4) == 0ULL) {
                            if (a_sbm & bit) rec_probes_skipped += 4ULL;
                            fast_ptr = parent_pa->dense_pool[parent_pa->emeta[p].dense_idx_p1 - 1u].vals;
                        }
                    } else {
                        uint64_t psbm = (p_sbm & bit) ? ((fgran != GNO_UNION16_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                        if (((asbm | psbm) & m4) == 0ULL) {
                            if (a_sbm & bit) rec_probes_skipped += 4ULL;
                            if (p_sbm & bit) rec_probes_skipped += 4ULL;
                            fast_ptr = w->root_flat + ((size_t)p << 9);
                        }
                    }
                }
                if (__builtin_expect(fast_ptr != NULL, 1)) {
                    m4_fast_pages++;
                    if (pending_p < 0) {
                        pending_p = (int)p;
                        pending_ptr = fast_ptr;
                    } else {
                        rxor ^= rec_verify_page4_x2_vec(a, (uint32_t)pending_p, pending_ptr, p, fast_ptr);
                        fast_pairs++;
                        pending_p = -1;
                    }
                } else {
                    /* H2(c): Buffered 8-wide AVX-512DQ m4-fallback hashing */
                    uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_UNION16_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_UNION16_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p].dense_idx_p1 - 1u].vals : (w->root_flat + ((size_t)p << 9));
                    for (uint32_t s = 0; s < 4u; s++) {
                        uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                        uint32_t rk = (p << 9) | off;
                        uint64_t sbit = 1ULL << (off >> shift);
                        uint64_t v = 0;
                        int found = 0;
                        if (asbm & sbit) found = pa65_sparse_probe_impl(arena, rk, &v, is_w16, is_quad);
                        else if (a_sbm & bit) rec_probes_skipped++;
                        if (!found) {
                            if (p_is_dense) v = base_ptr[off];
                            else if (psbm & sbit) { if (!pa65_sparse_probe_impl(parent_pa, rk, &v, is_w16, parent_quad)) v = base_ptr[off]; }
                            else { if (p_sbm & bit) rec_probes_skipped++; v = base_ptr[off]; }
                        }
                        rk_buf[buf_n] = rk;
                        v_buf[buf_n]  = v;
                        buf_n++;
                    }
                    if (buf_n == 8u) {
                        rxor ^= rec_hash_buf8_vec(a, rk_buf, v_buf);
                        buf_n = 0u;
                    }
                }
            }
        } else {
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                uint64_t bit = 1ULL << k;
                if (!(any_bm & bit)) {
                    rxor ^= rec_verify_page4_ilp4(a, p, w->root_flat + ((size_t)p << 9));
                } else if (a_dbm & bit) {
                    rxor ^= rec_verify_page4_ilp4(a, p, arena->dense_pool[arena->emeta[p].dense_idx_p1 - 1u].vals);
                } else {
                    uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_UNION16_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_UNION16_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p].dense_idx_p1 - 1u].vals : (w->root_flat + ((size_t)p << 9));
                    uint64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
                    for (uint32_t s = 0; s < 4u; s++) {
                        uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                        uint32_t rk = (p << 9) | off;
                        uint64_t sbit = 1ULL << (off >> shift);
                        uint64_t v = 0;
                        int found = 0;
                        if (asbm & sbit) found = pa65_sparse_probe_impl(arena, rk, &v, is_w16, is_quad);
                        else if (a_sbm & bit) rec_probes_skipped++;
                        if (!found) {
                            if (p_is_dense) v = base_ptr[off];
                            else if (psbm & sbit) { if (!pa65_sparse_probe_impl(parent_pa, rk, &v, is_w16, parent_quad)) v = base_ptr[off]; }
                            else { if (p_sbm & bit) rec_probes_skipped++; v = base_ptr[off]; }
                        }
                        uint64_t term = mix64(((uint64_t)a << 32) | rk) ^ v;
                        if (s == 0u) r0 = term; else if (s == 1u) r1 = term; else if (s == 2u) r2 = term; else r3 = term;
                    }
                    rxor ^= (r0 ^ r1) ^ (r2 ^ r3);
                }
            }
        }
    }
    if (pending_p >= 0) {
        rxor ^= rec_verify_page4_ilp4(a, (uint32_t)pending_p, pending_ptr);
    }
    if (buf_n > 0u) {
        rxor ^= rec_hash_buf_tail(a, rk_buf, v_buf, buf_n);
        buf_n = 0u;
    }

    sh->asid_rec_xor[a] = rxor; sh->asid_rec_promoted[a] = promoted;
    sh->asid_pass0_skips[a] = pass0_skipped; sh->asid_filter_rec_skips[a] = rec_probes_skipped;
    sh->asid_rec_fast_pairs[a] = fast_pairs; sh->asid_rec_m4_fast_pages[a] = m4_fast_pages;
}

static __attribute__((noinline)) void rec_w8_ll_pf0(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p)  { recover_asid_body_impl(sh, a, ar, p, 0, 0, 0, 0); }
static __attribute__((noinline)) void rec_w8_ll_pf4(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p)  { recover_asid_body_impl(sh, a, ar, p, 0, 0, 0, 4); }
static __attribute__((noinline)) void rec_w8_ql_pf0(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p)  { recover_asid_body_impl(sh, a, ar, p, 0, 1, 0, 0); }
static __attribute__((noinline)) void rec_w8_qq_pf0(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p)  { recover_asid_body_impl(sh, a, ar, p, 0, 1, 1, 0); }
static __attribute__((noinline)) void rec_w16_ll_pf0(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p) { recover_asid_body_impl(sh, a, ar, p, 1, 0, 0, 0); }
static __attribute__((noinline)) void rec_w16_ll_pf4(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p) { recover_asid_body_impl(sh, a, ar, p, 1, 0, 0, 4); }
static __attribute__((noinline)) void rec_w16_ql_pf0(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p) { recover_asid_body_impl(sh, a, ar, p, 1, 1, 0, 0); }
static __attribute__((noinline)) void rec_w16_qq_pf0(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p) { recover_asid_body_impl(sh, a, ar, p, 1, 1, 1, 0); }

static inline int decide_rec_pf4(const V65Shared *sh, const PackedArena65 *arena, uint32_t use_quad) {
    if (use_quad) return 0;
    if (sh->adapt_pf_mode == GNO_UNION16_PF_OFF)     return 0;
    if (sh->adapt_pf_mode == GNO_UNION16_PF_ALWAYS4) return 1;
    return (pa65_bucket_table_bytes(arena) >= GNO_UNION16_PF_REC_TABLE_BYTES_THRESH);
}

static void recover_asid_v65(V65Shared *sh, uint32_t a, PackedArena65 *arena) {
    uint32_t parent_idx = (a >= GNO_UNION16_GEN1_END) ? (1u + (a - GNO_UNION16_GEN1_END) / 2u) : a;
    const PackedArena65 *parent_pa = sh->gen1_pa[parent_idx];
    uint32_t use_quad = resolve_quad_v65(sh);
    if (sh->cfg.probe_step_mode == GNO_UNION16_PROBE_ADAPTIVE && use_quad) sh->asid_adaptive_quad[a]++;
    pa65_reset(arena, sh->cfg.hash_fn, sh->chains[a].total_recs, sh->eff_promote_thresh,
               sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad, sh->is_w16);

    int use_pf4 = decide_rec_pf4(sh, arena, use_quad);
    if (use_pf4) sh->asid_pf_enabled_rec[a] = 1u;

    if (sh->is_w16) {
        if (!use_quad) {
            if (use_pf4) rec_w16_ll_pf4(sh, a, arena, parent_pa);
            else         rec_w16_ll_pf0(sh, a, arena, parent_pa);
        } else if (!parent_pa->use_quad) rec_w16_ql_pf0(sh, a, arena, parent_pa);
        else                             rec_w16_qq_pf0(sh, a, arena, parent_pa);
    } else {
        if (!use_quad) {
            if (use_pf4) rec_w8_ll_pf4(sh, a, arena, parent_pa);
            else         rec_w8_ll_pf0(sh, a, arena, parent_pa);
        } else if (!parent_pa->use_quad) rec_w8_ql_pf0(sh, a, arena, parent_pa);
        else                             rec_w8_qq_pf0(sh, a, arena, parent_pa);
    }
}

typedef struct {
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    pthread_t        threads[GNO_UNION16_MAX_WORKERS];
    PackedArena65    gen1_bank[GNO_UNION16_GEN1_END];
    PackedArena65    worker_arenas[GNO_UNION16_MAX_WORKERS];
    CkptSlab65       ckpt_slabs[GNO_UNION16_NUM_ASIDS];
    uint32_t         n_spawned;
    int              initialized;
    _Atomic int      shutdown;
    _Atomic uint64_t job_epoch;
    _Atomic uint32_t job_kind;
    _Atomic uint32_t active_workers;
    _Atomic uint32_t workers_done;
    V65Shared       *cur_sh;
} GnoUnion16Pool;

static GnoUnion16Pool g_pool65;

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
                    if (a >= GNO_UNION16_NUM_ASIDS) break;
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
    if (workers > GNO_UNION16_MAX_WORKERS) workers = GNO_UNION16_MAX_WORKERS;
    if (!g_pool65.initialized) {
        memset(&g_pool65, 0, sizeof(g_pool65));
        pthread_mutex_init(&g_pool65.mu, NULL);
        pthread_cond_init(&g_pool65.cv, NULL);
        for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) pa65_init(&g_pool65.gen1_bank[a]);
        for (uint32_t a = 1; a < GNO_UNION16_NUM_ASIDS; a++) ckpt_slab65_init(&g_pool65.ckpt_slabs[a], 16384u);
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
    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) pa65_free(&g_pool65.gen1_bank[a]);
    for (uint32_t a = 1; a < GNO_UNION16_NUM_ASIDS; a++) ckpt_slab65_free(&g_pool65.ckpt_slabs[a]);
    pthread_cond_destroy(&g_pool65.cv);
    pthread_mutex_destroy(&g_pool65.mu);
    g_pool65.initialized = 0;
    g_pool65.n_spawned = 0;
}

static void pool65_dispatch(V65Shared *sh, uint32_t workers, uint32_t kind) {
    if (workers <= 1u) {
        if (kind == 1u) exec_dag_loop_v65(sh, &g_pool65.worker_arenas[0]);
        else {
            while (1) {
                uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                if (a >= GNO_UNION16_NUM_ASIDS) break;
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

    if (kind == 1u) exec_dag_loop_v65(sh, &g_pool65.worker_arenas[0]);
    else {
        while (1) {
            uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
            if (a >= GNO_UNION16_NUM_ASIDS) break;
            recover_asid_v65(sh, a, &g_pool65.worker_arenas[0]);
        }
    }
    uint32_t need = workers - 1u, spins = 0;
    while (atomic_load_explicit(&g_pool65.workers_done, memory_order_acquire) < need) {
        if (++spins > 2048u) { sched_yield(); spins = 0; }
    }
}

static void run_v65_kernel(const V65Workload *w, const GnoUnion16Config *cfg, uint32_t mode,
                           uint32_t workers, GnoUnion16BenchResult *res) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_UNION16_MAX_WORKERS) workers = GNO_UNION16_MAX_WORKERS;
    pool65_ensure(workers);

    uint32_t is_w16 = (cfg->bucket_way == 16u) ? 1u : 0u;
    uint32_t adapt_pf_mode = (cfg->adapt_pf_mode <= 2u) ? cfg->adapt_pf_mode : GNO_UNION16_PF_ADAPTIVE;
    uint32_t rec_m4 = cfg->rec_m4_mode ? 1u : 0u;
    uint32_t union_filter_mode = (cfg->union_filter_mode <= 2u) ? cfg->union_filter_mode : GNO_UNION16_UNION_ADAPTIVE;
    uint32_t read_hash_mode = cfg->read_hash_mode ? GNO_UNION16_RHASH_VEC8 : GNO_UNION16_RHASH_SCALAR;

    uint64_t sparse_resets_before = 0, wraps_before = 0, overflows_before = 0;
    uint64_t slab_allocs_before = 0, ckpt_mallocs_before = 0;
    for (uint32_t a = 1; a < GNO_UNION16_NUM_ASIDS; a++) {
        slab_allocs_before += g_pool65.ckpt_slabs[a].slab_allocs;
        ckpt_mallocs_before += g_pool65.ckpt_slabs[a].malloc_calls;
        g_pool65.ckpt_slabs[a].used_recs = 0u;
    }
    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) {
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
    sh->w = w; sh->cfg = *cfg; sh->mode = mode;
    sh->filter_gran = cfg->filter_gran;
    sh->is_w16 = is_w16;
    sh->adapt_pf_mode = adapt_pf_mode;
    sh->rec_m4 = rec_m4;
    sh->union_filter_mode = union_filter_mode;
    sh->read_hash_mode = read_hash_mode;
    sh->eff_promote_thresh = scale_promote_thresh_v65(cfg->promote_thresh, w->n_ops);
    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) sh->gen1_pa[a] = &g_pool65.gen1_bank[a];
    for (uint32_t a = 1; a < GNO_UNION16_NUM_ASIDS; a++) sh->chains[a].slab = &g_pool65.ckpt_slabs[a];

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_UNION16_TX_BATCH - 1u) / GNO_UNION16_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) sh->caps[a] = (GnoUnion16CapEntry *)malloc(max_caps * sizeof(GnoUnion16CapEntry));
    for (uint32_t c = GNO_UNION16_GEN1_END; c < GNO_UNION16_NUM_ASIDS; c++) union16_ring_init(&sh->rings[c], cfg->ipc_ring_bits);
    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) dag_enqueue_v65(sh, 0x100u | a);

    pool65_dispatch(sh, workers, 1u);

    double tr0 = now_us();
    atomic_store_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
    pool65_dispatch(sh, workers, 2u);
    double t_rec = now_us() - tr0;

    uint64_t read_xor = 0, ipc_xor = 0, rec_xor = 0, faults = 0, cap_faults = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t prom_ex = 0, prom_rec = 0, pass0_skips = 0, rec_fast_pairs = 0, rec_m4_fast_pages = 0;
    uint64_t ipc_skips = 0, rec_skips = 0, slot_undos = 0, adapt_quad = 0;
    uint64_t retained_b = 0, written_b = 0, compactions = 0;
    uint64_t pf_p0_cnt = 0, pf_p1_cnt = 0, pf_rec_cnt = 0, union_p1_cnt = 0, union_hits_tot = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;

    for (uint32_t a = 1; a < GNO_UNION16_NUM_ASIDS; a++) {
        read_xor ^= sh->asid_read_xor[a]; ipc_xor ^= sh->asid_ipc_xor[a]; rec_xor ^= sh->asid_rec_xor[a];
        faults += sh->asid_faults[a]; cap_faults += sh->asid_cap_faults[a];
        comm_w += sh->asid_comm_w[a]; abort_w += sh->asid_abort_w[a];
        ipc_comm += sh->asid_ipc_comm[a]; ipc_abort += sh->asid_ipc_abort[a];
        prom_ex += sh->asid_exec_promoted[a]; prom_rec += sh->asid_rec_promoted[a];
        pass0_skips += sh->asid_pass0_skips[a]; rec_fast_pairs += sh->asid_rec_fast_pairs[a]; rec_m4_fast_pages += sh->asid_rec_m4_fast_pages[a]; ipc_skips += sh->asid_filter_ipc_skips[a];
        rec_skips += sh->asid_filter_rec_skips[a]; slot_undos += sh->asid_slot_undos[a];
        adapt_quad += sh->asid_adaptive_quad[a];
        retained_b += (uint64_t)sh->chains[a].total_recs * GNO_UNION16_CKPT_REC_BYTES;
        pf_p0_cnt += sh->asid_pf_enabled_p0[a]; pf_p1_cnt += sh->asid_pf_enabled_p1[a]; pf_rec_cnt += sh->asid_pf_enabled_rec[a];
        union_p1_cnt += sh->asid_union_enabled_p1[a]; union_hits_tot += sh->asid_union_read_hits[a];
        written_b += sh->chains[a].written_bytes; compactions += sh->chains[a].compactions;
        t_ipc += sh->asid_ipc_us[a]; t_ckpt += sh->asid_ckpt_us[a];
        union16_ckpt_reset(&sh->chains[a]);
    }
    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) free(sh->caps[a]);
    for (uint32_t c = GNO_UNION16_GEN1_END; c < GNO_UNION16_NUM_ASIDS; c++) union16_ring_free(&sh->rings[c]);
    free(sh);

    uint64_t sparse_resets_after = 0, wraps_after = 0, overflows_after = 0;
    uint64_t slab_allocs_after = 0, ckpt_mallocs_after = 0;
    for (uint32_t a = 1; a < GNO_UNION16_NUM_ASIDS; a++) {
        slab_allocs_after += g_pool65.ckpt_slabs[a].slab_allocs;
        ckpt_mallocs_after += g_pool65.ckpt_slabs[a].malloc_calls;
    }
    for (uint32_t a = 1; a < GNO_UNION16_GEN1_END; a++) {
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
    res->mode = mode; res->workers_used = workers; res->n_ops = w->n_ops; res->regime = w->regime;
    res->bucket_way_used = is_w16 ? 16u : 8u;
    res->adapt_pf_mode_used = adapt_pf_mode;
    res->rec_m4_used = rec_m4;
    res->union_filter_mode_used = union_filter_mode;
    res->read_hash_mode_used = read_hash_mode;
    res->ckpt_slab_allocs = slab_allocs_after - slab_allocs_before;
    res->ckpt_malloc_calls = ckpt_mallocs_after - ckpt_mallocs_before;
    res->elapsed_us = elapsed; res->exec_us = exec_only; res->ipc_us = ipc_norm;
    res->ckpt_us = ckpt_norm; res->recover_us = t_rec;
    res->m_ops_per_sec = (elapsed > 0.0) ? ((double)w->n_ops / elapsed) : 0.0;
    res->read_xor_64 = read_xor; res->ipc_xor_64 = ipc_xor; res->recovered_xor_64 = rec_xor;
    res->retained_bytes = retained_b; res->written_bytes = written_b; res->ipc_payload_copied_bytes = 0ULL;
    res->pages_promoted_exec = prom_ex; res->pages_promoted_rec = prom_rec;
    res->rec_pass0_skips = pass0_skips; res->rec_fast_pairs = rec_fast_pairs; res->rec_m4_fast_pages = rec_m4_fast_pages; res->filter_ipc_chunks_skipped = ipc_skips;
    res->filter_rec_probes_skipped = rec_skips; res->slot_direct_undos = slot_undos;
    res->sparse_resets = sparse_resets_after - sparse_resets_before;
    res->gen_wraps = wraps_after - wraps_before;
    res->bucket_overflows = overflows_after - overflows_before;
    res->adaptive_quad_selected = adapt_quad;
    res->ipc_msgs_committed = ipc_comm; res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_faults; res->compactions = compactions; res->fault_cnt = faults;
    res->committed_writes = comm_w; res->aborted_writes = abort_w;
    res->asid_pf_enabled_p0 = pf_p0_cnt; res->asid_pf_enabled_p1 = pf_p1_cnt; res->asid_pf_enabled_rec = pf_rec_cnt;
    res->asid_union_enabled_p1 = union_p1_cnt; res->union_read_fast_hits = union_hits_tot;
}

int gno_v65_run_union16_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                             uint32_t seed, const GnoUnion16Config *cfg, GnoUnion16BenchResult *out) {
    V65Workload w;
    build_workload_v65(&w, n_ops, regime, seed);
    if (mode == GNO_UNION16_MODE_POSIX) run_posix_v65(&w, out);
    else run_v65_kernel(&w, cfg, mode, workers, out);
    free_workload_v65(&w);
    return 0;
}
