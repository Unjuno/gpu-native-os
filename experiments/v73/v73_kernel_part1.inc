/* GPU-Native OS v7.3 Kernel (`GNO-COMMUTE16`): Compile-Time Specialized `vec8` Read Hashing & Zero-Malloc Flat IPC Ring */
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
#include "kernel_abi_v73.h"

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
    for (uint32_t j = 0; j < GNO_COMMUTE16_SLICE_WORDS; j += 16u) {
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

static inline __attribute__((always_inline)) void
mix64_x8_ilp2_avx512(__m512i *z0_io, __m512i *z1_io) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xBF58476D1CE4E5B9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94D049BB133111EBULL);
    __m512i z0 = *z0_io, z1 = *z1_io;
    z0 = _mm512_xor_si512(z0, _mm512_srli_epi64(z0, 30));
    z1 = _mm512_xor_si512(z1, _mm512_srli_epi64(z1, 30));
    z0 = _mm512_mullo_epi64(z0, c1);
    z1 = _mm512_mullo_epi64(z1, c1);
    z0 = _mm512_xor_si512(z0, _mm512_srli_epi64(z0, 27));
    z1 = _mm512_xor_si512(z1, _mm512_srli_epi64(z1, 27));
    z0 = _mm512_mullo_epi64(z0, c2);
    z1 = _mm512_mullo_epi64(z1, c2);
    z0 = _mm512_xor_si512(z0, _mm512_srli_epi64(z0, 31));
    z1 = _mm512_xor_si512(z1, _mm512_srli_epi64(z1, 31));
    *z0_io = z0;
    *z1_io = z1;
}

static inline uint64_t rec_verify_page4_x4_ilp2_vec(
    uint32_t a,
    uint32_t p0, const uint64_t *vals0, uint32_t p1, const uint64_t *vals1,
    uint32_t p2, const uint64_t *vals2, uint32_t p3, const uint64_t *vals3
) {
    const uint64_t ahi = (uint64_t)a << 32;
    const uint32_t a17 = a * 17u;
    const uint64_t bk0 = ahi | ((uint64_t)p0 << 9), bk1 = ahi | ((uint64_t)p1 << 9);
    const uint64_t bk2 = ahi | ((uint64_t)p2 << 9), bk3 = ahi | ((uint64_t)p3 << 9);
    uint32_t o00 = (p0 * 37u + a17) & 511u, o01 = (o00 + 113u) & 511u, o02 = (o00 + 226u) & 511u, o03 = (o00 + 339u) & 511u;
    uint32_t o10 = (p1 * 37u + a17) & 511u, o11 = (o10 + 113u) & 511u, o12 = (o10 + 226u) & 511u, o13 = (o10 + 339u) & 511u;
    uint32_t o20 = (p2 * 37u + a17) & 511u, o21 = (o20 + 113u) & 511u, o22 = (o20 + 226u) & 511u, o23 = (o20 + 339u) & 511u;
    uint32_t o30 = (p3 * 37u + a17) & 511u, o31 = (o30 + 113u) & 511u, o32 = (o30 + 226u) & 511u, o33 = (o30 + 339u) & 511u;
    __m512i z0 = _mm512_setr_epi64(
        (long long)(bk0 | o00), (long long)(bk0 | o01), (long long)(bk0 | o02), (long long)(bk0 | o03),
        (long long)(bk1 | o10), (long long)(bk1 | o11), (long long)(bk1 | o12), (long long)(bk1 | o13));
    __m512i z1 = _mm512_setr_epi64(
        (long long)(bk2 | o20), (long long)(bk2 | o21), (long long)(bk2 | o22), (long long)(bk2 | o23),
        (long long)(bk3 | o30), (long long)(bk3 | o31), (long long)(bk3 | o32), (long long)(bk3 | o33));
    __m512i v0 = _mm512_setr_epi64(
        (long long)vals0[o00], (long long)vals0[o01], (long long)vals0[o02], (long long)vals0[o03],
        (long long)vals1[o10], (long long)vals1[o11], (long long)vals1[o12], (long long)vals1[o13]);
    __m512i v1 = _mm512_setr_epi64(
        (long long)vals2[o20], (long long)vals2[o21], (long long)vals2[o22], (long long)vals2[o23],
        (long long)vals3[o30], (long long)vals3[o31], (long long)vals3[o32], (long long)vals3[o33]);
    mix64_x8_ilp2_avx512(&z0, &z1);
    return hxor512_u64(_mm512_xor_si512(_mm512_xor_si512(z0, v0), _mm512_xor_si512(z1, v1)));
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
    for (uint32_t j = 0; j < GNO_COMMUTE16_SLICE_WORDS; j += 4u) {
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

static inline __attribute__((always_inline)) void
mix64_x4_ilp2_avx2(__m256i *z0_io, __m256i *z1_io) {
    const __m256i c1 = _mm256_set1_epi64x((long long)0xBF58476D1CE4E5B9ULL);
    const __m256i c2 = _mm256_set1_epi64x((long long)0x94D049BB133111EBULL);
    __m256i z0 = *z0_io, z1 = *z1_io;
    z0 = _mm256_xor_si256(z0, _mm256_srli_epi64(z0, 30));
    z1 = _mm256_xor_si256(z1, _mm256_srli_epi64(z1, 30));
    z0 = mullo_epi64_avx2(z0, c1);
    z1 = mullo_epi64_avx2(z1, c1);
    z0 = _mm256_xor_si256(z0, _mm256_srli_epi64(z0, 27));
    z1 = _mm256_xor_si256(z1, _mm256_srli_epi64(z1, 27));
    z0 = mullo_epi64_avx2(z0, c2);
    z1 = mullo_epi64_avx2(z1, c2);
    z0 = _mm256_xor_si256(z0, _mm256_srli_epi64(z0, 31));
    z1 = _mm256_xor_si256(z1, _mm256_srli_epi64(z1, 31));
    *z0_io = z0; *z1_io = z1;
}

static inline uint64_t rec_verify_page4_x4_ilp2_vec(
    uint32_t a,
    uint32_t p0, const uint64_t *vals0, uint32_t p1, const uint64_t *vals1,
    uint32_t p2, const uint64_t *vals2, uint32_t p3, const uint64_t *vals3
) {
    const uint64_t ahi = (uint64_t)a << 32;
    const uint32_t a17 = a * 17u;
    const uint64_t bk0 = ahi | ((uint64_t)p0 << 9), bk1 = ahi | ((uint64_t)p1 << 9);
    const uint64_t bk2 = ahi | ((uint64_t)p2 << 9), bk3 = ahi | ((uint64_t)p3 << 9);
    uint32_t o00 = (p0 * 37u + a17) & 511u, o01 = (o00 + 113u) & 511u, o02 = (o00 + 226u) & 511u, o03 = (o00 + 339u) & 511u;
    uint32_t o10 = (p1 * 37u + a17) & 511u, o11 = (o10 + 113u) & 511u, o12 = (o10 + 226u) & 511u, o13 = (o10 + 339u) & 511u;
    uint32_t o20 = (p2 * 37u + a17) & 511u, o21 = (o20 + 113u) & 511u, o22 = (o20 + 226u) & 511u, o23 = (o20 + 339u) & 511u;
    uint32_t o30 = (p3 * 37u + a17) & 511u, o31 = (o30 + 113u) & 511u, o32 = (o30 + 226u) & 511u, o33 = (o30 + 339u) & 511u;
    __m256i z0 = _mm256_setr_epi64x((long long)(bk0|o00), (long long)(bk0|o01), (long long)(bk0|o02), (long long)(bk0|o03));
    __m256i z1 = _mm256_setr_epi64x((long long)(bk1|o10), (long long)(bk1|o11), (long long)(bk1|o12), (long long)(bk1|o13));
    __m256i v0 = _mm256_setr_epi64x((long long)vals0[o00], (long long)vals0[o01], (long long)vals0[o02], (long long)vals0[o03]);
    __m256i v1 = _mm256_setr_epi64x((long long)vals1[o10], (long long)vals1[o11], (long long)vals1[o12], (long long)vals1[o13]);
    mix64_x4_ilp2_avx2(&z0, &z1);
    __m256i acc0 = _mm256_xor_si256(_mm256_xor_si256(z0, v0), _mm256_xor_si256(z1, v1));
    __m256i z2 = _mm256_setr_epi64x((long long)(bk2|o20), (long long)(bk2|o21), (long long)(bk2|o22), (long long)(bk2|o23));
    __m256i z3 = _mm256_setr_epi64x((long long)(bk3|o30), (long long)(bk3|o31), (long long)(bk3|o32), (long long)(bk3|o33));
    __m256i v2 = _mm256_setr_epi64x((long long)vals2[o20], (long long)vals2[o21], (long long)vals2[o22], (long long)vals2[o23]);
    __m256i v3 = _mm256_setr_epi64x((long long)vals3[o30], (long long)vals3[o31], (long long)vals3[o32], (long long)vals3[o33]);
    mix64_x4_ilp2_avx2(&z2, &z3);
    __m256i acc1 = _mm256_xor_si256(_mm256_xor_si256(z2, v2), _mm256_xor_si256(z3, v3));
    return hxor256_u64(_mm256_xor_si256(acc0, acc1));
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
    for (uint32_t j = 0; j < GNO_COMMUTE16_SLICE_WORDS; j += 4u) {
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

static inline uint64_t rec_verify_page4_x4_ilp2_vec(
    uint32_t a,
    uint32_t p0, const uint64_t *vals0, uint32_t p1, const uint64_t *vals1,
    uint32_t p2, const uint64_t *vals2, uint32_t p3, const uint64_t *vals3
) {
    const uint64_t ahi = (uint64_t)a << 32;
    const uint32_t a17 = a * 17u;
    const uint64_t bk0 = ahi | ((uint64_t)p0 << 9), bk1 = ahi | ((uint64_t)p1 << 9);
    const uint64_t bk2 = ahi | ((uint64_t)p2 << 9), bk3 = ahi | ((uint64_t)p3 << 9);
    uint32_t o0 = (p0 * 37u + a17) & 511u, o1 = (p1 * 37u + a17) & 511u;
    uint32_t o2 = (p2 * 37u + a17) & 511u, o3 = (p3 * 37u + a17) & 511u;
    uint64_t a0 = 0ULL, a1 = 0ULL, a2 = 0ULL, a3 = 0ULL;
    for (uint32_t s = 0; s < 4u; s++) {
        uint32_t d = s * 113u;
        uint32_t i0 = (o0 + d) & 511u, i1 = (o1 + d) & 511u;
        uint32_t i2 = (o2 + d) & 511u, i3 = (o3 + d) & 511u;
        a0 ^= mix64(bk0 | i0) ^ vals0[i0];
        a1 ^= mix64(bk1 | i1) ^ vals1[i1];
        a2 ^= mix64(bk2 | i2) ^ vals2[i2];
        a3 ^= mix64(bk3 | i3) ^ vals3[i3];
    }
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

static inline uint32_t hash_bucket_v73(uint32_t k, uint32_t b_mask, uint32_t hfn, const int is_w16) {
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


static inline void hash_bucket_batch_v73(const uint32_t * __restrict keys, uint32_t cnt,
                                         uint32_t b_mask, uint32_t hfn, const int is_w16,
                                         uint32_t * __restrict out_bidx) {
    uint32_t i = 0u;
    if (__builtin_expect(hfn == 0u, 1)) {
        const unsigned int sh = is_w16 ? 4u : 3u;
#if defined(__AVX512F__)
        const __m512i v_knuth = _mm512_set1_epi32((int)2654435761u);
        const __m512i v_mask  = _mm512_set1_epi32((int)b_mask);
        for (; i + 16u <= cnt; i += 16u) {
            __m512i v = _mm512_loadu_si512((const void *)(keys + i));
            v = _mm512_mullo_epi32(v, v_knuth);
            v = _mm512_srli_epi32(v, sh);
            v = _mm512_and_si512(v, v_mask);
            _mm512_storeu_si512((void *)(out_bidx + i), v);
        }
#endif
#if defined(__AVX2__)
        const __m256i v2_knuth = _mm256_set1_epi32((int)2654435761u);
        const __m256i v2_mask  = _mm256_set1_epi32((int)b_mask);
        for (; i + 8u <= cnt; i += 8u) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(keys + i));
            v = _mm256_mullo_epi32(v, v2_knuth);
            v = _mm256_srli_epi32(v, (int)sh);
            v = _mm256_and_si256(v, v2_mask);
            _mm256_storeu_si256((__m256i *)(void *)(out_bidx + i), v);
        }
#endif
        for (; i < cnt; i++) {
            out_bidx[i] = ((keys[i] * 2654435761u) >> sh) & b_mask;
        }
        return;
    }
    if (hfn == 1u) {
#if defined(__AVX512F__)
        const __m512i v_c    = _mm512_set1_epi32((int)0x45d9f3bu);
        const __m512i v_mask = _mm512_set1_epi32((int)b_mask);
        for (; i + 16u <= cnt; i += 16u) {
            __m512i x = _mm512_loadu_si512((const void *)(keys + i));
            x = _mm512_mullo_epi32(_mm512_xor_si512(_mm512_srli_epi32(x, 16), x), v_c);
            x = _mm512_mullo_epi32(_mm512_xor_si512(_mm512_srli_epi32(x, 16), x), v_c);
            x = _mm512_and_si512(_mm512_xor_si512(_mm512_srli_epi32(x, 16), x), v_mask);
            _mm512_storeu_si512((void *)(out_bidx + i), x);
        }
#endif
#if defined(__AVX2__)
        const __m256i v2_c    = _mm256_set1_epi32((int)0x45d9f3bu);
        const __m256i v2_mask = _mm256_set1_epi32((int)b_mask);
        for (; i + 8u <= cnt; i += 8u) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(keys + i));
            x = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_srli_epi32(x, 16), x), v2_c);
            x = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_srli_epi32(x, 16), x), v2_c);
            x = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(x, 16), x), v2_mask);
            _mm256_storeu_si256((__m256i *)(void *)(out_bidx + i), x);
        }
#endif
        for (; i < cnt; i++) {
            uint32_t x = keys[i];
            x = ((x >> 16) ^ x) * 0x45d9f3bu;
            x = ((x >> 16) ^ x) * 0x45d9f3bu;
            x = (x >> 16) ^ x;
            out_bidx[i] = x & b_mask;
        }
        return;
    }
#if defined(__AVX512F__)
    const __m512i v_off   = _mm512_set1_epi32((int)2166136261u);
    const __m512i v_prime = _mm512_set1_epi32((int)16777619u);
    const __m512i v_mask  = _mm512_set1_epi32((int)b_mask);
    for (; i + 16u <= cnt; i += 16u) {
        __m512i h = _mm512_xor_si512(v_off, _mm512_loadu_si512((const void *)(keys + i)));
        h = _mm512_mullo_epi32(h, v_prime);
        h = _mm512_and_si512(_mm512_xor_si512(h, _mm512_srli_epi32(h, 13)), v_mask);
        _mm512_storeu_si512((void *)(out_bidx + i), h);
    }
#endif
#if defined(__AVX2__)
    const __m256i v2_off   = _mm256_set1_epi32((int)2166136261u);
    const __m256i v2_prime = _mm256_set1_epi32((int)16777619u);
    const __m256i v2_mask  = _mm256_set1_epi32((int)b_mask);
    for (; i + 8u <= cnt; i += 8u) {
        __m256i h = _mm256_xor_si256(v2_off, _mm256_loadu_si256((const __m256i *)(const void *)(keys + i)));
        h = _mm256_mullo_epi32(h, v2_prime);
        h = _mm256_and_si256(_mm256_xor_si256(h, _mm256_srli_epi32(h, 13)), v2_mask);
        _mm256_storeu_si256((__m256i *)(void *)(out_bidx + i), h);
    }
#endif
    for (; i < cnt; i++) {
        uint32_t h = 2166136261u ^ keys[i];
        h *= 16777619u;
        h ^= (h >> 13);
        out_bidx[i] = h & b_mask;
    }
}

static inline uint32_t scale_promote_thresh_v73(uint32_t tau0, uint32_t n_ops) {
    if (tau0 > 32u || n_ops >= 184320u) return tau0;
    uint32_t eff = (uint32_t)((double)tau0 * sqrt((double)n_ops / 184320.0));
    if (eff < 4u) eff = 4u;
    if (eff > 32u) eff = 32u;
    return eff;
}

static inline int should_promote_v73(uint32_t pg_dirty, uint32_t total_dirty,
                                     uint32_t active_pages, uint32_t d_min, uint32_t skew_mult) {
    if (pg_dirty < d_min) return 0;
    if (skew_mult == 0u) return 1;
    uint64_t eff_dirty = total_dirty;
    uint64_t active_floor = (uint64_t)active_pages * 4ULL;
    if (active_floor > eff_dirty) eff_dirty = active_floor;
    if (eff_dirty == 0ULL) eff_dirty = 1ULL;
    uint64_t lhs = (uint64_t)pg_dirty * (uint64_t)GNO_COMMUTE16_NUM_PAGES;
    uint64_t rhs = (uint64_t)skew_mult * eff_dirty;
    return lhs >= rhs;
}

typedef struct {
    uint32_t *p0_key_op[GNO_COMMUTE16_GEN1_END];
    uint64_t *p0_vals[GNO_COMMUTE16_GEN1_END];
    uint32_t  p0_len[GNO_COMMUTE16_GEN1_END];
    uint32_t *p1_key_op[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t *p1_vals[GNO_COMMUTE16_NUM_ASIDS];
    uint32_t  p1_len[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t *root_flat; /* 4 MiB contiguous: GNO_COMMUTE16_NUM_PAGES * GNO_COMMUTE16_WORDS_PER_PAGE */
    uint8_t   page_perms[GNO_COMMUTE16_NUM_PAGES];
    uint32_t  n_ops;
    uint32_t  regime;
    uint32_t  seed;
} V73Workload;

static void build_workload_v73(V73Workload *w, uint32_t n_ops, uint32_t regime, uint32_t seed) {
    memset(w, 0, sizeof(*w));
    if (n_ops < 960u) n_ops = 960u;
    n_ops = (n_ops / 960u) * 960u;
    w->n_ops = n_ops;
    w->regime = regime;
    w->seed = seed;

    uint64_t rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)regime << 32) ^ 0xA5A5A5A5ULL;
    size_t root_bytes = (size_t)GNO_COMMUTE16_NUM_PAGES * (size_t)GNO_COMMUTE16_WORDS_PER_PAGE * sizeof(uint64_t);
    void *rf = NULL;
    if (posix_memalign(&rf, 2u << 20, root_bytes) != 0 || rf == NULL) {
        if (posix_memalign(&rf, 64u, root_bytes) != 0 || rf == NULL) abort();
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    (void)madvise(rf, root_bytes, MADV_HUGEPAGE);
#endif
    w->root_flat = (uint64_t *)rf;
    for (uint32_t p = 0; p < GNO_COMMUTE16_NUM_PAGES; p++) {
        uint8_t perm = (uint8_t)(GNO_COMMUTE16_PERM_PRESENT | GNO_COMMUTE16_PERM_R | GNO_COMMUTE16_PERM_W);
        if ((p & 31u) == 31u) perm = (uint8_t)(GNO_COMMUTE16_PERM_PRESENT | GNO_COMMUTE16_PERM_R);
        w->page_perms[p] = perm;
        uint64_t *rp = w->root_flat + ((size_t)p << 9);
        for (uint32_t j = 0; j < GNO_COMMUTE16_WORDS_PER_PAGE; j++) {
            rp[j] = mix64((((uint64_t)p << 16) | j) ^ (uint64_t)seed);
        }
    }

    uint32_t p0_total = n_ops / 3u;
    uint32_t p1_total = n_ops - p0_total;
    uint32_t p0_per = p0_total / 5u;
    uint32_t p1_per = p1_total / 15u;

    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) {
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
                pg = (uint32_t)(r % GNO_COMMUTE16_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_COMMUTE16_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 16u) % (GNO_COMMUTE16_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 12u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 512u : 24u;
                uint32_t base_pg = (a * 37u) % (GNO_COMMUTE16_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_COMMUTE16_WORDS_PER_PAGE : 96u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            uint32_t rk = (pg << 9) | off;
            w->p0_key_op[a][i] = (is_write ? GNO_COMMUTE16_OP_WRITE_BIT : 0u) | rk;
            w->p0_vals[a][i]   = mix64(r ^ ((uint64_t)a << 40) ^ i);
        }
    }

    for (uint32_t a = 1; a < GNO_COMMUTE16_NUM_ASIDS; a++) {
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
                pg = (uint32_t)(r % GNO_COMMUTE16_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_COMMUTE16_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 19u) % (GNO_COMMUTE16_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 8u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 400u : 16u;
                uint32_t base_pg = (a * 29u) % (GNO_COMMUTE16_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_COMMUTE16_WORDS_PER_PAGE : 80u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            uint32_t rk = (pg << 9) | off;
            w->p1_key_op[a][i] = (is_write ? GNO_COMMUTE16_OP_WRITE_BIT : 0u) | rk;
            w->p1_vals[a][i]   = mix64(r ^ ((uint64_t)a << 40) ^ (i + 0x10000u));
        }
    }
}

static void free_workload_v73(V73Workload *w) {
    free(w->root_flat);
    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) { free(w->p0_key_op[a]); free(w->p0_vals[a]); }
    for (uint32_t a = 1; a < GNO_COMMUTE16_NUM_ASIDS; a++) { free(w->p1_key_op[a]); free(w->p1_vals[a]); }
}

static inline uint32_t derive_ipc_base_key73(const uint32_t *tx_key_op, uint32_t tx_len, uint32_t msg_k) {
    uint32_t rk = tx_key_op[(msg_k * 13u) % tx_len] & GNO_COMMUTE16_KEY_MASK;
    uint32_t pg = rk >> 9;
    uint32_t off = (rk & 511u) & ~(GNO_COMMUTE16_SLICE_WORDS - 1u);
    return (pg << 9) | off;
}

typedef struct {
    GnoCommute16IpcDesc desc;
    uint64_t         payload[GNO_COMMUTE16_SLICE_WORDS];
} PosixMsg69;

static void run_posix_v73(const V73Workload *w, GnoCommute16BenchResult *res) {
    double t0 = now_us();
    double t_ipc = 0.0, t_ckpt = 0.0, t_rec = 0.0;

    uint64_t *asid_pages[GNO_COMMUTE16_NUM_ASIDS][GNO_COMMUTE16_NUM_PAGES];
    uint64_t *gen1_fork_pages[GNO_COMMUTE16_GEN1_END][GNO_COMMUTE16_NUM_PAGES];
    uint8_t   asid_owned[GNO_COMMUTE16_NUM_ASIDS][GNO_COMMUTE16_NUM_PAGES];
    uint8_t   asid_dirty_pg[GNO_COMMUTE16_NUM_ASIDS][GNO_COMMUTE16_NUM_PAGES];
    uint64_t **alloc_pages = (uint64_t **)malloc((GNO_COMMUTE16_NUM_ASIDS * GNO_COMMUTE16_NUM_PAGES * 2u) * sizeof(uint64_t *));
    uint32_t   alloc_cnt = 0;
    memset(asid_pages, 0, sizeof(asid_pages));
    memset(gen1_fork_pages, 0, sizeof(gen1_fork_pages));
    memset(asid_owned, 0, sizeof(asid_owned));
    memset(asid_dirty_pg, 0, sizeof(asid_dirty_pg));

    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) {
        for (uint32_t p = 0; p < GNO_COMMUTE16_NUM_PAGES; p++) asid_pages[a][p] = w->root_flat + ((size_t)p << 9);
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_COMMUTE16_TX_BATCH - 1u) / GNO_COMMUTE16_TX_BATCH;
    uint32_t max_msgs_per_child = max_tx_p0 * 2u + 8u;
    PosixMsg69 *pipe_buf[GNO_COMMUTE16_NUM_ASIDS];
    uint32_t    pipe_cnt[GNO_COMMUTE16_NUM_ASIDS];
    memset(pipe_buf, 0, sizeof(pipe_buf));
    memset(pipe_cnt, 0, sizeof(pipe_cnt));
    for (uint32_t c = GNO_COMMUTE16_GEN1_END; c < GNO_COMMUTE16_NUM_ASIDS; c++) {
        pipe_buf[c] = (PosixMsg69 *)malloc(max_msgs_per_child * sizeof(PosixMsg69));
    }

    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    GnoCommute16CapEntry *caps[GNO_COMMUTE16_GEN1_END];
    uint32_t           cap_cnt[GNO_COMMUTE16_GEN1_END];
    memset(caps, 0, sizeof(caps));
    memset(cap_cnt, 0, sizeof(cap_cnt));
    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) {
        caps[a] = (GnoCommute16CapEntry *)malloc(max_caps * sizeof(GnoCommute16CapEntry));
    }

    uint64_t read_xor = 0, ipc_xor = 0, fault_cnt = 0, cap_fault_cnt = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, ipc_copied = 0;

    typedef struct { uint32_t pg; uint32_t off; uint64_t old_v; } UndoRec;
    UndoRec undo[GNO_COMMUTE16_TX_BATCH];

    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) {
        uint32_t n = w->p0_len[a];
        uint32_t c0 = 6u + 2u * (a - 1u);
        uint32_t c1 = c0 + 1u;
        uint32_t msg_seq = 0;
        for (uint32_t base = 0, tx = 0; base < n; base += GNO_COMMUTE16_TX_BATCH, tx++) {
            uint32_t end = base + GNO_COMMUTE16_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                int32_t ko = (int32_t)w->p0_key_op[a][i];
                uint32_t rk = (uint32_t)ko & GNO_COMMUTE16_KEY_MASK;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                if (ko < 0) {
                    if (!(w->page_perms[pg] & GNO_COMMUTE16_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_COMMUTE16_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_COMMUTE16_PAGE_BYTES);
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
                    uint32_t bk = derive_ipc_base_key73(&w->p0_key_op[a][base], end - base, m);
                    uint32_t cid = cap_cnt[a]++;
                    uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_COMMUTE16_CAP_CONSUME : (GNO_COMMUTE16_CAP_R | GNO_COMMUTE16_CAP_CONSUME);
                    uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                    caps[a][cid].owner_asid = a; caps[a][cid].base_key = bk;
                    caps[a][cid].slice_words = GNO_COMMUTE16_SLICE_WORDS; caps[a][cid].perms = perms;
                    caps[a][cid].gen_tag = gtag; caps[a][cid].revoked = 0u;

                    PosixMsg69 *pm = &pipe_buf[dst][pipe_cnt[dst]++];
                    pm->desc.cap_id = cid; pm->desc.sender_asid = a; pm->desc.base_key = bk;
                    pm->desc.slice_words = GNO_COMMUTE16_SLICE_WORDS; pm->desc.gen_tag = gtag;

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
                    PosixMsg69 *pm = &pipe_buf[dst][m];
                    uint32_t pg = pm->desc.base_key >> 9;
                    uint32_t off = pm->desc.base_key & 511u;
                    memcpy(pm->payload, &asid_pages[a][pg][off], GNO_COMMUTE16_SLICE_WORDS * sizeof(uint64_t));
                    ipc_copied += GNO_COMMUTE16_SLICE_WORDS * sizeof(uint64_t);
                }
            }
            t_ipc += (now_us() - ti0);
        }
        for (uint32_t p = 0; p < GNO_COMMUTE16_NUM_PAGES; p++) {
            gen1_fork_pages[a][p] = asid_pages[a][p];
            asid_pages[c0][p] = asid_pages[a][p];
            asid_pages[c1][p] = asid_pages[a][p];
            asid_owned[a][p] = 0u; asid_dirty_pg[a][p] = 0u;
        }
    }

    uint64_t *ckpt_img[GNO_COMMUTE16_NUM_ASIDS][GNO_COMMUTE16_NUM_PAGES];
    memset(ckpt_img, 0, sizeof(ckpt_img));
    uint64_t retained_b = 0, written_b = 0;

    for (uint32_t a = 1; a < GNO_COMMUTE16_NUM_ASIDS; a++) {
        if (a >= GNO_COMMUTE16_GEN1_END) {
            double ti0 = now_us();
            uint64_t user_rx_buf[GNO_COMMUTE16_SLICE_WORDS];
            for (uint32_t m = 0; m < pipe_cnt[a]; m++) {
                const PosixMsg69 *pm = &pipe_buf[a][m];
                const GnoCommute16CapEntry *ce = &caps[pm->desc.sender_asid][pm->desc.cap_id];
                memcpy(user_rx_buf, pm->payload, GNO_COMMUTE16_SLICE_WORDS * sizeof(uint64_t));
                ipc_copied += GNO_COMMUTE16_SLICE_WORDS * sizeof(uint64_t);
                if (ce->revoked || ce->gen_tag != pm->desc.gen_tag || !(ce->perms & GNO_COMMUTE16_CAP_R)) {
                    cap_fault_cnt++;
                } else {
                    uint64_t acc = 0;
                    for (uint32_t j = 0; j < GNO_COMMUTE16_SLICE_WORDS; j++) {
                        acc ^= mix64(((uint64_t)a << 48) | ((uint64_t)pm->desc.cap_id << 32) | (uint64_t)(pm->desc.base_key + j)) ^ user_rx_buf[j];
                    }
                    ipc_xor ^= acc;
                }
            }
            t_ipc += (now_us() - ti0);
        }

        uint32_t n = w->p1_len[a];
        uint32_t epoch_len = n / GNO_COMMUTE16_NUM_CKPTS;
        if (epoch_len < GNO_COMMUTE16_TX_BATCH) epoch_len = GNO_COMMUTE16_TX_BATCH;
        uint32_t next_ckpt = epoch_len;
        uint32_t ckpts_done = 0;

        for (uint32_t base = 0, tx = 0; base < n; base += GNO_COMMUTE16_TX_BATCH, tx++) {
            uint32_t end = base + GNO_COMMUTE16_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                int32_t ko = (int32_t)w->p1_key_op[a][i];
                uint32_t rk = (uint32_t)ko & GNO_COMMUTE16_KEY_MASK;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                if (ko < 0) {
                    if (!(w->page_perms[pg] & GNO_COMMUTE16_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_COMMUTE16_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_COMMUTE16_PAGE_BYTES);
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
            if (ckpts_done < GNO_COMMUTE16_NUM_CKPTS && (end >= next_ckpt || end == n)) {
                double tc0 = now_us();
                for (uint32_t p = 0; p < GNO_COMMUTE16_NUM_PAGES; p++) {
                    if (asid_dirty_pg[a][p] || (a >= GNO_COMMUTE16_GEN1_END && asid_owned[a][p])) {
                        if (!ckpt_img[a][p]) ckpt_img[a][p] = (uint64_t *)malloc(GNO_COMMUTE16_PAGE_BYTES);
                        memcpy(ckpt_img[a][p], asid_pages[a][p], GNO_COMMUTE16_PAGE_BYTES);
                        written_b += GNO_COMMUTE16_PAGE_BYTES;
                    }
                }
                t_ckpt += (now_us() - tc0);
                ckpts_done++; next_ckpt += epoch_len;
            }
        }
    }

    double tr0 = now_us();
    uint64_t rec_xor = 0;
    for (uint32_t a = 1; a < GNO_COMMUTE16_NUM_ASIDS; a++) {
        uint32_t parent = (a >= GNO_COMMUTE16_GEN1_END) ? (1u + (a - GNO_COMMUTE16_GEN1_END) / 2u) : a;
        for (uint32_t p = 0; p < GNO_COMMUTE16_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) retained_b += GNO_COMMUTE16_PAGE_BYTES;
            const uint64_t *src = ckpt_img[a][p] ? ckpt_img[a][p] : gen1_fork_pages[parent][p];
            rec_xor ^= rec_verify_page4_ilp4(a, p, src);
        }
    }
    t_rec = now_us() - tr0;

    for (uint32_t i = 0; i < alloc_cnt; i++) free(alloc_pages[i]);
    free(alloc_pages);
    for (uint32_t a = 1; a < GNO_COMMUTE16_NUM_ASIDS; a++) {
        for (uint32_t p = 0; p < GNO_COMMUTE16_NUM_PAGES; p++) if (ckpt_img[a][p]) free(ckpt_img[a][p]);
    }
    for (uint32_t c = GNO_COMMUTE16_GEN1_END; c < GNO_COMMUTE16_NUM_ASIDS; c++) free(pipe_buf[c]);
    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) free(caps[a]);

    double elapsed = now_us() - t0;
    double exec_only = elapsed - t_rec - t_ipc - t_ckpt;
    if (exec_only < 0.0) exec_only = 0.0;
    memset(res, 0, sizeof(*res));
    res->mode = GNO_COMMUTE16_MODE_POSIX;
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
    uint64_t vals[GNO_COMMUTE16_WORDS_PER_PAGE];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
} DensePage73;

typedef struct {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
} ExecMeta73;

#define PACKED70_BITS           15u
#define PACKED70_CAP            (1u << PACKED70_BITS)
#define PACKED70_NUM_BUCKETS8   (PACKED70_CAP >> 3u)
#define PACKED70_NUM_BUCKETS16  (PACKED70_CAP >> 4u)

typedef struct __attribute__((aligned(128))) {
    uint32_t key_gen[8];
    uint32_t epoch_stamp[8];
    uint64_t val[8];
} Bucket8_73;

typedef struct __attribute__((aligned(128))) {
    uint32_t key_gen[16];     /* 64 B = 1 x86 cache line = 2 GPU L2 sectors */
    uint32_t epoch_stamp[16]; /* 64 B = completes 1st 128B L1 line */
    uint64_t val[16];         /* 128 B = dedicated 2nd 128B L1 line */
} Bucket16_73;

_Static_assert(sizeof(Bucket8_73)  == 128u, "Bucket8_73 must be 128 bytes");
_Static_assert(sizeof(Bucket16_73) == 256u, "Bucket16_73 must be 256 bytes");

typedef struct {
    void        *bucket_mem;  /* 512 KiB 128B-aligned: Bucket8_73* or Bucket16_73* */
    DensePage73 *dense_pool;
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
    uint64_t     page_dirty_bm[GNO_COMMUTE16_NUM_PAGES / 64u];
    uint64_t     dense_bm[GNO_COMMUTE16_NUM_PAGES / 64u];

    uint64_t     pages_promoted;
    uint64_t     sparse_resets;
    uint64_t     gen_wraps;
    uint64_t     bucket_overflows;
    uint32_t     max_pg_dirty;
    uint32_t     max_epoch_pg_dirty;
    uint32_t     active_pages;
    uint64_t     sector_bm[GNO_COMMUTE16_NUM_PAGES];
    uint64_t     union_sector_bm[GNO_COMMUTE16_NUM_PAGES] __attribute__((aligned(64)));
    uint32_t     union_enabled;
    ExecMeta73   emeta[GNO_COMMUTE16_NUM_PAGES];
    uint16_t     touched_pages[GNO_COMMUTE16_NUM_PAGES];
    uint16_t     dense_list[GNO_COMMUTE16_MAX_DENSE_POOL];
    DensePage73 *dense_ptrs[GNO_COMMUTE16_NUM_PAGES];
    int32_t     *pg_slot_head;
    int32_t     *slot_next;
    uint32_t     use_slot_chain;
    uint32_t     opt_promo_dense_mode;
    uint64_t     promo_slot_scans;
    uint32_t     dense_dirty_synced;
    uint32_t     dense_lazy_meta;
    uint32_t     epoch_only_bm;
    uint64_t     epoch_only_bm_folds;
    uint64_t     dense_meta_syncs;
} PackedArena73;

static void pa73_init(PackedArena73 *a) {
    memset(a, 0, sizeof(*a));
    void *mem = NULL;
    size_t bbytes = (size_t)PACKED70_NUM_BUCKETS16 * sizeof(Bucket16_73);
    if (posix_memalign(&mem, 128u, bbytes) != 0 || mem == NULL) abort();
    memset(mem, 0, bbytes);
    a->bucket_mem = mem;
    a->dirty_slots = (uint32_t *)malloc(PACKED70_CAP * sizeof(uint32_t));
    a->epoch_slots = (uint32_t *)malloc(PACKED70_CAP * sizeof(uint32_t));
    a->dense_pool = (DensePage73 *)malloc(GNO_COMMUTE16_MAX_DENSE_POOL * sizeof(DensePage73));
    a->gen = 1u;
    a->gen_hi = 1u << GNO_COMMUTE16_KEY_BITS;
    a->epoch_gen = 1u;
    a->pg_slot_head = (int32_t *)malloc(GNO_COMMUTE16_NUM_PAGES * sizeof(int32_t));
    a->slot_next    = (int32_t *)malloc(PACKED70_CAP * sizeof(int32_t));
    if (!a->pg_slot_head || !a->slot_next) abort();
    memset(a->pg_slot_head, 0xFF, GNO_COMMUTE16_NUM_PAGES * sizeof(int32_t));
}
