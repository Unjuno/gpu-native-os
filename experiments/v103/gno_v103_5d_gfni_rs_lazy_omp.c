/*
 * GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GFNI-RS-LAZY-SCRUB-122BIT)
 *
 * First-Principles Breakthroughs over v10.2:
 *   1. 5th Algebraic Axis: Byte-Parallel GF(2^8) Reed-Solomon Weighted Row Parity
 *      rs_row_p[i] = XOR_{p=0}^{K_live-1} (beta_p *_GF(2^8) W[i, p]),
 *      over AES field GF(2^8) = F_2[x]/(x^8 + x^4 + x^3 + x + 1) (poly 0x11B),
 *      with primitive generator g = 0x03 (order 255), beta_p = g^(p mod 255).
 *      - Native AVX-512+GFNI: 1 single instruction (_mm512_gf2p8mul_epi8) per 8 rows!
 *      - Portable AVX-512BW fallback (no GFNI): 4-bit nibble vpshufb LUT (bit-exact).
 *      - Pure Scalar fallback (-mno-avx512ifma -mno-gfni): bytewise GF(2^8) LUT (bit-exact).
 *      - Footprint: +N*8 B (+512 B at 64 KB, +4 KB at 4 MB, +1 MB / 0.0977% at 1 GB).
 *
 *   2. Step 5b: Bounded 8-Byte-Parallel GF(2^8) Gauss-Jordan Solver (V <= 24):
 *      - Unifies all 5 axes (row, col, diag, anti-diag with coeff 1; rs_row with coeff beta_c)
 *        into a single GF(2^8) linear system over V <= 24 pruned candidates.
 *      - Shatters v10.2's unsolvable 8-word 4x4 octagonal kernel (rank 7/8 -> 8/8),
 *        12-word 4x4 hollow-diagonal 3-per-row/col burst (rank 11/12 -> 12/12),
 *        and 16-word (128-byte) solid 4x4 tile wipeout (rank 15/16 -> 16/16)!
 *      - Strictly enforces full column rank (rank_GF(2^8) == V) and zero residual across
 *        all 5 axes + 122-bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate.
 *      - Strictly rejects rank-deficient 5D kernels (20-word 5x5 hollow-diag, rank 19/20)
 *        and all adversarial attacks with 0 silent corruption.
 *
 *   3. Lazy-Axis Clean-Fast-Path Scrubbing (Lazy-Axis-Scrub):
 *      - Because the 122-bit Dual-F_{2^61-1}^2 row MACs (row_tag_a, row_tag_b) already
 *        authenticate every row with forgery probability <= 2^-122, clean scrubs compute
 *        ONLY row_p, row_tag_a, row_tag_b purely in AVX-512 registers — ZERO e_col,
 *        ZERO e_diag, ZERO e_anti, and ZERO e_rs_row memory traffic on clean scrubs!
 *      - Only when an anomaly is detected (bad_r_cnt > 0 || bad_tag_cnt > 0) does the
 *        engine invoke a lightweight parity-only pass (no IFMA MACs) to reconstruct
 *        (e_col, e_diag, e_anti, e_rs_row) for peeling / Step 5a / Step 5b repair.
 *
 * Tiers (0..8):
 *   0: T2p_rowmajor_unkeyed          (v9.6 unkeyed AoS, single-word ECC)
 *   1: T2a122_aosoa_v99_single_ecc   (v9.9 8x8 AoSoA, 122-bit, single-word ECC)
 *   2: T2a122_aosoa_v100_2d_peel     (v10.0 2D peeling)
 *   3: T2a122_aosoa_v101_3d_diag     (v10.1 3D diagonal peeling)
 *   4: T2a122_aosoa_v102_4d_gf2      (v10.2 4D anti-diagonal + GF(2) + AUTO-OMP-v2)
 *   5: T2a122_aosoa_5d_rs_scalar     (v10.3 5D + RS-GF(2^8) pure scalar, 1T)
 *   6: T2a122_aosoa_5d_rs_eager_simd (v10.3 5D + RS-GF(2^8) eager single-pass SIMD + AUTO-OMP-v2)
 *   7: T2a122_aosoa_5d_rs_lazy_omp   (v10.3 5D + RS-GF(2^8) Lazy-Axis Clean-Fast-Path + AUTO-OMP-v2)
 *   8: T2a122_aosoa_5d_rs_lazy_adapt (v10.3 5D + RS-GF(2^8) Lazy-Axis + Adaptive S8<->S1 + AUTO-OMP-v2)
 *
 * Build (Native AVX-512 IFMA + GFNI + OpenMP):
 *   gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC \
 *       experiments/v103/gno_v103_5d_gfni_rs_lazy_omp.c -o experiments/v103/libgno_v103.so
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512IFMA__) || defined(__AVX512F__) || defined(__GFNI__)
#include <immintrin.h>
#endif

static const uint64_t MERSENNE61 = (1ULL << 61) - 1ULL;
static const uint64_t MASK52 = (1ULL << 52) - 1ULL;
static const uint64_t KEY_B_XOR0 = 0x55AA55AA55AA55AAULL;
static const uint64_t KEY_B_XOR1 = 0xAA55AA55AA55AA55ULL;

#define MAX_BAD 64
#define MAX_UNDO 64
#define MAX_GF_VARS 24
#define MAX_GF_EQ 128

#define OMP_SCRUB_MIN_BYTES (8ULL * 1024ULL * 1024ULL)
#define OMP_DIRTY_MIN_BYTES (1024ULL * 1024ULL)

typedef struct {
    double elapsed_us;
    uint64_t output_digest;
    uint64_t ecc_meta_bytes;
    uint64_t traffic_bytes;
    int32_t faults_repaired;
    int32_t burst_events_repaired;
    int32_t uncorrectable_detected;
    int32_t gf2_solves;
    int32_t gf256_solves;
    int32_t lazy_fast_exits;
    int32_t lazy_parity_passes;
    int32_t scrub_count;
    int32_t rekey_count;
    int32_t avx512_ifma_used;
    int32_t gfni_used;
    int32_t aosoa_used;
    int32_t rekey_used;
    int32_t peel_used;
    int32_t diag_3d_used;
    int32_t anti_4d_used;
    int32_t rs_5d_used;
    int32_t lazy_scrub_used;
    int32_t auto_omp_v2_used;
    int32_t threads_used;
    int32_t auth_bits;
} GFNIRSLazyResult;

typedef struct {
    int32_t r;
    int32_t c;
    uint64_t old_val;
} UndoEntry;

/* =========================================================================
 * GF(2^8) Arithmetic over AES Field F_2[x]/(x^8 + x^4 + x^3 + x + 1) (0x11B)
 * Bit-for-bit identical to x86 GFNI _mm512_gf2p8mul_epi8!
 * ========================================================================= */
static uint8_t GF_EXP[512];
static uint8_t GF_LOG[256];
static uint8_t GF_MUL_TAB[256][256];
static int32_t GF_TABLES_READY = 0;

static uint8_t gf256_mul_raw(uint8_t a, uint8_t b) {
    uint8_t res = 0U;
    for (int i = 0; i < 8; ++i) {
        if (b & 1U) res ^= a;
        uint8_t hi = (uint8_t)(a & 0x80U);
        a = (uint8_t)(a << 1);
        if (hi) a ^= 0x1BU;
        b >>= 1;
    }
    return res;
}

static void gf256_init_tables(void) {
    if (GF_TABLES_READY) return;
    /* Primitive element g = 0x03 has order 255 in GF(2^8) mod 0x11B */
    uint8_t x = 1U;
    for (int i = 0; i < 255; ++i) {
        GF_EXP[i] = x;
        GF_EXP[i + 255] = x;
        GF_LOG[x] = (uint8_t)i;
        x = gf256_mul_raw(x, 0x03U);
    }
    GF_EXP[510] = GF_EXP[0];
    GF_EXP[511] = GF_EXP[1];
    GF_LOG[0] = 0U;
    for (int a = 0; a < 256; ++a) {
        for (int b = 0; b < 256; ++b) {
            GF_MUL_TAB[a][b] = gf256_mul_raw((uint8_t)a, (uint8_t)b);
        }
    }
    GF_TABLES_READY = 1;
}

static inline uint8_t gf256_mul(uint8_t a, uint8_t b) {
    return GF_MUL_TAB[a][b];
}

static inline uint8_t gf256_inv(uint8_t a) {
    if (a == 0U) return 0U;
    return GF_EXP[255 - (int)GF_LOG[a]];
}

static inline uint64_t gf256_mul_u64(uint64_t w, uint8_t beta) {
    if (beta == 1U) return w;
    if (beta == 0U) return 0ULL;
    const uint8_t *tab = GF_MUL_TAB[beta];
    uint64_t out = 0ULL;
    out |= (uint64_t)tab[(w >> 0) & 0xFFULL] << 0;
    out |= (uint64_t)tab[(w >> 8) & 0xFFULL] << 8;
    out |= (uint64_t)tab[(w >> 16) & 0xFFULL] << 16;
    out |= (uint64_t)tab[(w >> 24) & 0xFFULL] << 24;
    out |= (uint64_t)tab[(w >> 32) & 0xFFULL] << 32;
    out |= (uint64_t)tab[(w >> 40) & 0xFFULL] << 40;
    out |= (uint64_t)tab[(w >> 48) & 0xFFULL] << 48;
    out |= (uint64_t)tab[(w >> 56) & 0xFFULL] << 56;
    return out;
}

#ifdef __AVX512IFMA__
static inline __m512i gf256_mul_m512(__m512i v, uint8_t beta) {
    if (beta == 1U) return v;
    if (beta == 0U) return _mm512_setzero_si512();
#ifdef __GFNI__
    return _mm512_gf2p8mul_epi8(v, _mm512_set1_epi8((char)beta));
#elif defined(__AVX512BW__)
    uint8_t lo_arr[16];
    uint8_t hi_arr[16];
    const uint8_t *tab = GF_MUL_TAB[beta];
    for (int n = 0; n < 16; ++n) {
        lo_arr[n] = tab[n];
        hi_arr[n] = tab[n << 4];
    }
    __m128i t_lo128 = _mm_loadu_si128((const __m128i *)lo_arr);
    __m128i t_hi128 = _mm_loadu_si128((const __m128i *)hi_arr);
    __m512i lut_lo = _mm512_broadcast_i32x4(t_lo128);
    __m512i lut_hi = _mm512_broadcast_i32x4(t_hi128);
    __m512i v_0f = _mm512_set1_epi8(0x0F);
    __m512i lo = _mm512_and_si512(v, v_0f);
    __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), v_0f);
    return _mm512_xor_si512(_mm512_shuffle_epi8(lut_lo, lo), _mm512_shuffle_epi8(lut_hi, hi));
#else
    uint64_t lanes[8] __attribute__((aligned(64)));
    _mm512_store_si512((void *)lanes, v);
    for (int i = 0; i < 8; ++i) lanes[i] = gf256_mul_u64(lanes[i], beta);
    return _mm512_load_si512((const void *)lanes);
#endif
}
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

static inline uint64_t nonzero_mask(uint64_t seed) {
    uint64_t m = splitmix64(seed);
    return (m == 0ULL) ? 0x1000000000000001ULL : m;
}

static inline int32_t anti_idx(int32_t i, int32_t p, int32_t K_live) {
    int32_t a = (p - i) % K_live;
    return (a < 0) ? (a + K_live) : a;
}

static inline uint64_t mod_m61_u128(__uint128_t x) {
    __uint128_t s = (x & (__uint128_t)MERSENNE61) + (x >> 61);
    s = (s & (__uint128_t)MERSENNE61) + (s >> 61);
    uint64_t r = (uint64_t)s;
    if (r >= MERSENNE61) r -= MERSENNE61;
    return r;
}

static inline uint64_t add_m61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= MERSENNE61) ? (s - MERSENNE61) : s;
}

static inline uint64_t sub_m61(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + MERSENNE61 - b);
}

static inline uint64_t word_contrib_m61(uint64_t v, uint64_t kl, uint64_t kh) {
    __uint128_t acc = (__uint128_t)(v & 0xFFFFFFFFULL) * (__uint128_t)kl
                    + (__uint128_t)(v >> 32) * (__uint128_t)kh;
    return mod_m61_u128(acc);
}

static inline uint64_t epoch_pad_m61(uint64_t k1, int32_t ep, int32_t i) {
    uint64_t h = splitmix64(k1 ^ ((uint64_t)(uint32_t)(ep + 1) * 0xD1B54A32D192ED03ULL) ^ (uint64_t)i);
    return mod_m61_u128((__uint128_t)h);
}

static inline size_t aosoa_index(int32_t i, int32_t p, int32_t n_cblk) {
    size_t rb = (size_t)(i >> 3);
    size_t r = (size_t)(i & 7);
    size_t cb = (size_t)(p >> 3);
    size_t c = (size_t)(p & 7);
    return ((rb * (size_t)n_cblk + cb) * 8ULL + c) * 8ULL + r;
}

static inline size_t round_up_64(size_t bytes) {
    size_t r = (bytes + 63ULL) & ~63ULL;
    return r ? r : 64ULL;
}

static inline int32_t is_already_peeled(const UndoEntry *undo_log, int32_t undo_cnt, int32_t r, int32_t c) {
    for (int32_t u = 0; u < undo_cnt; ++u) {
        if (undo_log[u].r == r && undo_log[u].c == c) return 1;
    }
    return 0;
}

static void derive_m61_keys(
    uint64_t k0, uint64_t k1, int32_t N, int32_t K_live,
    uint64_t *KL, uint64_t *KH, uint64_t *Kpad,
    uint64_t *KL0, uint64_t *KL1, uint64_t *KH0, uint64_t *KH1
) {
    for (int32_t p = 0; p < K_live; ++p) {
        uint64_t raw_l = splitmix64(k0 ^ ((uint64_t)(p + 1) * 0x9E3779B97F4A7C15ULL));
        uint64_t raw_h = splitmix64(k0 ^ ((uint64_t)(p + 1) * 0xBF58476D1CE4E5B9ULL) ^ 0xA5A5A5A5A5A5A5A5ULL);
        uint64_t kl = mod_m61_u128((__uint128_t)raw_l);
        uint64_t kh = mod_m61_u128((__uint128_t)raw_h);
        if (kl == 0ULL) kl = 1ULL;
        if (kh == 0ULL) kh = 1ULL;
        KL[p] = kl;
        KH[p] = kh;
        if (KL0) {
            KL0[p] = kl & MASK52;
            KL1[p] = kl >> 52;
            KH0[p] = kh & MASK52;
            KH1[p] = kh >> 52;
        }
    }
    for (int32_t i = 0; i < N; ++i) {
        Kpad[i] = mod_m61_u128((__uint128_t)splitmix64(k1 ^ (uint64_t)i));
    }
}

static inline uint64_t aosoa_row_m61_only_scalar(
    const uint64_t * restrict aosoa, int32_t n_cblk, int32_t i,
    const uint64_t * restrict KL, const uint64_t * restrict KH,
    uint64_t kpad_i, int32_t K_live
) {
    size_t rb = (size_t)(i >> 3);
    size_t r = (size_t)(i & 7);
    const uint64_t *rb_ptr = aosoa + rb * (size_t)n_cblk * 64ULL + r;
    __uint128_t acc = (__uint128_t)kpad_i;
    for (int32_t p = 0; p < K_live; ++p) {
        size_t cb = (size_t)(p >> 3);
        size_t c = (size_t)(p & 7);
        uint64_t v = rb_ptr[cb * 64ULL + c * 8ULL];
        acc += (__uint128_t)(v & 0xFFFFFFFFULL) * (__uint128_t)KL[p]
             + (__uint128_t)(v >> 32) * (__uint128_t)KH[p];
        if ((p & 1023) == 1023) acc = (__uint128_t)mod_m61_u128(acc);
    }
    return mod_m61_u128(acc);
}

static inline void aosoa_row_dual_m61_only_scalar(
    const uint64_t * restrict aosoa, int32_t n_cblk, int32_t i,
    const uint64_t * restrict KL_a, const uint64_t * restrict KH_a, uint64_t kpad_a_i,
    const uint64_t * restrict KL_b, const uint64_t * restrict KH_b, uint64_t kpad_b_i,
    int32_t K_live, uint64_t *out_a, uint64_t *out_b
) {
    size_t rb = (size_t)(i >> 3);
    size_t r = (size_t)(i & 7);
    const uint64_t *rb_ptr = aosoa + rb * (size_t)n_cblk * 64ULL + r;
    __uint128_t acc_a = (__uint128_t)kpad_a_i;
    __uint128_t acc_b = (__uint128_t)kpad_b_i;
    for (int32_t p = 0; p < K_live; ++p) {
        size_t cb = (size_t)(p >> 3);
        size_t c = (size_t)(p & 7);
        uint64_t v = rb_ptr[cb * 64ULL + c * 8ULL];
        uint64_t vlo = v & 0xFFFFFFFFULL;
        uint64_t vhi = v >> 32;
        acc_a += (__uint128_t)vlo * (__uint128_t)KL_a[p] + (__uint128_t)vhi * (__uint128_t)KH_a[p];
        acc_b += (__uint128_t)vlo * (__uint128_t)KL_b[p] + (__uint128_t)vhi * (__uint128_t)KH_b[p];
        if ((p & 1023) == 1023) {
            acc_a = (__uint128_t)mod_m61_u128(acc_a);
            acc_b = (__uint128_t)mod_m61_u128(acc_b);
        }
    }
    *out_a = mod_m61_u128(acc_a);
    *out_b = mod_m61_u128(acc_b);
}

static inline void fold_padded_parity_tail(uint64_t * restrict buf, int32_t K_live) {
    for (int32_t k = 0; k < 8; ++k) {
        uint64_t tail_v = buf[K_live + k];
        if (tail_v != 0ULL) {
            buf[k % K_live] ^= tail_v;
            buf[K_live + k] = 0ULL;
        }
    }
}

/* =========================================================================
 * Scalar AoSoA Passes (Full / Clean-Fast / Parity-Only)
 * ========================================================================= */
static void aosoa_pass_dual_scalar(
    const uint64_t * restrict aosoa, int32_t N, int32_t K_live,
    int32_t n_rblk, int32_t n_cblk,
    const uint64_t * restrict KL_a, const uint64_t * restrict KH_a, const uint64_t * restrict Kpad_a,
    const uint64_t * restrict KL_b, const uint64_t * restrict KH_b, const uint64_t * restrict Kpad_b,
    const uint8_t * restrict beta_col,
    uint64_t * restrict out_rp, uint64_t * restrict out_tag_a, uint64_t * restrict out_tag_b,
    uint64_t * restrict out_col_xor, uint64_t * restrict out_diag_xor,
    uint64_t * restrict out_anti_xor, uint64_t * restrict out_rs_row,
    uint64_t * restrict tl_col_xor, uint64_t * restrict tl_diag_xor, uint64_t * restrict tl_anti_xor,
    int32_t K_pad, int32_t K_diag_stride, int32_t eff_threads
) {
    const int32_t do_mac = (out_tag_a != NULL);
    const int32_t do_col = (out_col_xor != NULL);
    const int32_t do_diag = (out_diag_xor != NULL);
    const int32_t do_anti = (out_anti_xor != NULL);
    const int32_t do_rs = (out_rs_row != NULL);

    if (eff_threads <= 1 || n_rblk < 8) {
        if (do_col) memset(out_col_xor, 0, (size_t)K_live * sizeof(uint64_t));
        if (do_diag) memset(out_diag_xor, 0, (size_t)K_live * sizeof(uint64_t));
        if (do_anti) memset(out_anti_xor, 0, (size_t)K_live * sizeof(uint64_t));
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            uint64_t rp[8] = {0}, rs[8] = {0};
            __uint128_t acc_a[8] = {0}, acc_b[8] = {0};
            if (do_mac) {
                for (int32_t r = 0; r < r_lim; ++r) {
                    acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
                    acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
                }
            }
            for (int32_t cb = 0; cb < n_cblk; ++cb) {
                const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
                int32_t p_base = cb * 8;
                int32_t c_lim = K_live - p_base;
                if (c_lim > 8) c_lim = 8;
                for (int32_t c = 0; c < c_lim; ++c) {
                    int32_t p = p_base + c;
                    uint64_t kla = do_mac ? KL_a[p] : 0ULL;
                    uint64_t kha = do_mac ? KH_a[p] : 0ULL;
                    uint64_t klb = do_mac ? KL_b[p] : 0ULL;
                    uint64_t khb = do_mac ? KH_b[p] : 0ULL;
                    uint8_t bp = do_rs ? beta_col[p] : 1U;
                    uint64_t col_acc = 0ULL;
                    const uint64_t *col8 = tile + (size_t)c * 8ULL;
                    for (int32_t r = 0; r < r_lim; ++r) {
                        uint64_t v = col8[r];
                        if (out_rp) rp[r] ^= v;
                        if (do_col) col_acc ^= v;
                        if (do_diag) out_diag_xor[(r_base + r + p) % K_live] ^= v;
                        if (do_anti) out_anti_xor[anti_idx(r_base + r, p, K_live)] ^= v;
                        if (do_rs) rs[r] ^= gf256_mul_u64(v, bp);
                        if (do_mac) {
                            uint64_t vlo = v & 0xFFFFFFFFULL;
                            uint64_t vhi = v >> 32;
                            acc_a[r] += (__uint128_t)vlo * (__uint128_t)kla + (__uint128_t)vhi * (__uint128_t)kha;
                            acc_b[r] += (__uint128_t)vlo * (__uint128_t)klb + (__uint128_t)vhi * (__uint128_t)khb;
                        }
                    }
                    if (do_col) out_col_xor[p] ^= col_acc;
                }
                if (do_mac && ((cb & 127) == 127)) {
                    for (int32_t r = 0; r < r_lim; ++r) {
                        acc_a[r] = (__uint128_t)mod_m61_u128(acc_a[r]);
                        acc_b[r] = (__uint128_t)mod_m61_u128(acc_b[r]);
                    }
                }
            }
            for (int32_t r = 0; r < r_lim; ++r) {
                if (out_rp) out_rp[r_base + r] = rp[r];
                if (do_rs) out_rs_row[r_base + r] = rs[r];
                if (do_mac) {
                    out_tag_a[r_base + r] = mod_m61_u128(acc_a[r]);
                    out_tag_b[r_base + r] = mod_m61_u128(acc_b[r]);
                }
            }
        }
        return;
    }

#ifdef _OPENMP
    int32_t actual_t = 1;
    #pragma omp parallel num_threads(eff_threads)
    {
        int32_t tid = omp_get_thread_num();
        #pragma omp single
        { actual_t = omp_get_num_threads(); }
        uint64_t * restrict my_col = do_col ? (tl_col_xor + (size_t)tid * (size_t)K_pad) : NULL;
        if (do_col) memset(my_col, 0, (size_t)K_live * sizeof(uint64_t));
        uint64_t * restrict my_diag = do_diag ? (tl_diag_xor + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_diag) memset(my_diag, 0, (size_t)K_live * sizeof(uint64_t));
        uint64_t * restrict my_anti = do_anti ? (tl_anti_xor + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_anti) memset(my_anti, 0, (size_t)K_live * sizeof(uint64_t));

        #pragma omp for schedule(static)
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            uint64_t rp[8] = {0}, rs[8] = {0};
            __uint128_t acc_a[8] = {0}, acc_b[8] = {0};
            if (do_mac) {
                for (int32_t r = 0; r < r_lim; ++r) {
                    acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
                    acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
                }
            }
            for (int32_t cb = 0; cb < n_cblk; ++cb) {
                const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
                int32_t p_base = cb * 8;
                int32_t c_lim = K_live - p_base;
                if (c_lim > 8) c_lim = 8;
                for (int32_t c = 0; c < c_lim; ++c) {
                    int32_t p = p_base + c;
                    uint64_t kla = do_mac ? KL_a[p] : 0ULL;
                    uint64_t kha = do_mac ? KH_a[p] : 0ULL;
                    uint64_t klb = do_mac ? KL_b[p] : 0ULL;
                    uint64_t khb = do_mac ? KH_b[p] : 0ULL;
                    uint8_t bp = do_rs ? beta_col[p] : 1U;
                    uint64_t col_acc = 0ULL;
                    const uint64_t *col8 = tile + (size_t)c * 8ULL;
                    for (int32_t r = 0; r < r_lim; ++r) {
                        uint64_t v = col8[r];
                        if (out_rp) rp[r] ^= v;
                        if (do_col) col_acc ^= v;
                        if (do_diag) my_diag[(r_base + r + p) % K_live] ^= v;
                        if (do_anti) my_anti[anti_idx(r_base + r, p, K_live)] ^= v;
                        if (do_rs) rs[r] ^= gf256_mul_u64(v, bp);
                        if (do_mac) {
                            uint64_t vlo = v & 0xFFFFFFFFULL;
                            uint64_t vhi = v >> 32;
                            acc_a[r] += (__uint128_t)vlo * (__uint128_t)kla + (__uint128_t)vhi * (__uint128_t)kha;
                            acc_b[r] += (__uint128_t)vlo * (__uint128_t)klb + (__uint128_t)vhi * (__uint128_t)khb;
                        }
                    }
                    if (do_col) my_col[p] ^= col_acc;
                }
                if (do_mac && ((cb & 127) == 127)) {
                    for (int32_t r = 0; r < r_lim; ++r) {
                        acc_a[r] = (__uint128_t)mod_m61_u128(acc_a[r]);
                        acc_b[r] = (__uint128_t)mod_m61_u128(acc_b[r]);
                    }
                }
            }
            for (int32_t r = 0; r < r_lim; ++r) {
                if (out_rp) out_rp[r_base + r] = rp[r];
                if (do_rs) out_rs_row[r_base + r] = rs[r];
                if (do_mac) {
                    out_tag_a[r_base + r] = mod_m61_u128(acc_a[r]);
                    out_tag_b[r_base + r] = mod_m61_u128(acc_b[r]);
                }
            }
        }
    }
    if (do_col) {
        for (int32_t p = 0; p < K_live; ++p) {
            uint64_t acc = 0ULL;
            for (int32_t t = 0; t < actual_t; ++t) acc ^= tl_col_xor[(size_t)t * (size_t)K_pad + (size_t)p];
            out_col_xor[p] = acc;
        }
    }
    if (do_diag) {
        for (int32_t d = 0; d < K_live; ++d) {
            uint64_t acc = 0ULL;
            for (int32_t t = 0; t < actual_t; ++t) acc ^= tl_diag_xor[(size_t)t * (size_t)K_diag_stride + (size_t)d];
            out_diag_xor[d] = acc;
        }
    }
    if (do_anti) {
        for (int32_t a = 0; a < K_live; ++a) {
            uint64_t acc = 0ULL;
            for (int32_t t = 0; t < actual_t; ++t) acc ^= tl_anti_xor[(size_t)t * (size_t)K_diag_stride + (size_t)a];
            out_anti_xor[a] = acc;
        }
    }
#else
    (void)tl_col_xor; (void)tl_diag_xor; (void)tl_anti_xor; (void)K_pad; (void)K_diag_stride;
#endif
}

static inline uint64_t dirty_col_update_aosoa_scalar(
    uint64_t * restrict aosoa, uint64_t * restrict row_p,
    uint64_t * restrict row_tag_a, uint64_t * restrict row_tag_b,
    uint64_t * restrict diag_p, uint64_t * restrict anti_p, uint64_t * restrict rs_row_p,
    int32_t N, int32_t K_live, int32_t n_cblk, int32_t p,
    uint64_t base, uint64_t kl_a, uint64_t kh_a, uint64_t kl_b, uint64_t kh_b, uint8_t beta_p
) {
    size_t cb = (size_t)(p >> 3);
    size_t c = (size_t)(p & 7);
    size_t rb_stride = (size_t)n_cblk * 64ULL;
    uint64_t *col_base = aosoa + (cb * 8ULL + c) * 8ULL;
    uint64_t col_acc = 0ULL;
    int32_t d = p;
    int32_t a = p;
    for (int32_t i = 0; i < N; ++i) {
        size_t rb = (size_t)(i >> 3);
        size_t r = (size_t)(i & 7);
        uint64_t *cell = col_base + rb * rb_stride + r;
        uint64_t delta = base + (uint64_t)i * 7ULL;
        uint64_t oldv = *cell;
        uint64_t newv = oldv ^ delta;
        *cell = newv;
        row_p[i] ^= delta;
        col_acc ^= delta;
        if (diag_p) diag_p[d] ^= delta;
        if (anti_p) anti_p[a] ^= delta;
        if (rs_row_p) rs_row_p[i] ^= gf256_mul_u64(delta, beta_p);
        uint64_t old_ca = word_contrib_m61(oldv, kl_a, kh_a);
        uint64_t new_ca = word_contrib_m61(newv, kl_a, kh_a);
        row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], old_ca), new_ca);
        uint64_t old_cb = word_contrib_m61(oldv, kl_b, kh_b);
        uint64_t new_cb = word_contrib_m61(newv, kl_b, kh_b);
        row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], old_cb), new_cb);
        d++; if (d == K_live) d = 0;
        a--; if (a < 0) a = K_live - 1;
    }
    return col_acc;
}

static inline void epoch_rekey_dual_scalar(
    uint64_t * restrict row_tag_a, uint64_t * restrict row_tag_b,
    uint64_t * restrict Kpad_a, uint64_t * restrict Kpad_b,
    int32_t N, int32_t ep, uint64_t k1_a, uint64_t k1_b
) {
    for (int32_t i = 0; i < N; ++i) {
        uint64_t new_a = epoch_pad_m61(k1_a, ep, i);
        row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], Kpad_a[i]), new_a);
        Kpad_a[i] = new_a;
        uint64_t new_b = epoch_pad_m61(k1_b, ep, i);
        row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], Kpad_b[i]), new_b);
        Kpad_b[i] = new_b;
    }
}

/* =========================================================================
 * AVX-512 IFMA (+ GFNI / AVX-512BW) Kernels
 * ========================================================================= */
#ifdef __AVX512IFMA__
static inline uint64_t hxor_m512_u64(__m512i v) {
    uint64_t tmp[8] __attribute__((aligned(64)));
    _mm512_store_si512((void *)tmp, v);
    return (tmp[0] ^ tmp[1]) ^ (tmp[2] ^ tmp[3]) ^ (tmp[4] ^ tmp[5]) ^ (tmp[6] ^ tmp[7]);
}

static inline __m512i word_contrib_m61_vec(
    __m512i v, __m512i kl0, __m512i kl1, __m512i kh0, __m512i kh1,
    __m512i v_mask32, __m512i v_mask9, __m512i v_m61
) {
    __m512i v_lo = _mm512_and_si512(v, v_mask32);
    __m512i v_hi = _mm512_srli_epi64(v, 32);
    __m512i lo = _mm512_madd52lo_epu64(_mm512_setzero_si512(), v_lo, kl0);
    __m512i hi = _mm512_madd52hi_epu64(_mm512_setzero_si512(), v_lo, kl0);
    hi = _mm512_madd52lo_epu64(hi, v_lo, kl1);
    lo = _mm512_madd52lo_epu64(lo, v_hi, kh0);
    hi = _mm512_madd52hi_epu64(hi, v_hi, kh0);
    hi = _mm512_madd52lo_epu64(hi, v_hi, kh1);
    __m512i carry_lo = _mm512_srli_epi64(lo, 52);
    lo = _mm512_and_si512(lo, _mm512_set1_epi64(MASK52));
    hi = _mm512_add_epi64(hi, carry_lo);
    __m512i hi_low9 = _mm512_and_si512(hi, v_mask9);
    __m512i hi_top = _mm512_srli_epi64(hi, 9);
    __m512i low61 = _mm512_or_si512(lo, _mm512_slli_epi64(hi_low9, 52));
    __m512i s = _mm512_add_epi64(low61, hi_top);
    s = _mm512_add_epi64(_mm512_and_si512(s, v_m61), _mm512_srli_epi64(s, 61));
    __mmask8 ge = _mm512_cmpge_epu64_mask(s, v_m61);
    return _mm512_mask_sub_epi64(s, ge, s, v_m61);
}

static inline __m512i sub_m61_vec(__m512i a, __m512i b, __m512i v_m61) {
    __mmask8 lt = _mm512_cmplt_epu64_mask(a, b);
    __m512i a_adj = _mm512_mask_add_epi64(a, lt, a, v_m61);
    return _mm512_sub_epi64(a_adj, b);
}

static inline __m512i add_m61_vec(__m512i a, __m512i b, __m512i v_m61) {
    __m512i s = _mm512_add_epi64(a, b);
    __mmask8 ge = _mm512_cmpge_epu64_mask(s, v_m61);
    return _mm512_mask_sub_epi64(s, ge, s, v_m61);
}

static void epoch_rekey_and_dirty_aosoa_avx512(
    uint64_t * restrict aosoa, uint64_t * restrict row_p,
    uint64_t * restrict row_tag_a, uint64_t * restrict row_tag_b,
    uint64_t * restrict Kpad_a, uint64_t * restrict Kpad_b,
    uint64_t * restrict col_p, uint64_t * restrict diag_p,
    uint64_t * restrict anti_p, uint64_t * restrict rs_row_p,
    const uint64_t * restrict KL_a, const uint64_t * restrict KH_a,
    const uint64_t * restrict KL_b, const uint64_t * restrict KH_b,
    const uint8_t * restrict beta_col,
    int32_t N, int32_t K_live, int32_t n_rblk, int32_t n_cblk,
    int32_t ep, int32_t dirty_per_epoch, uint64_t k1_a, uint64_t k1_b,
    uint64_t * restrict tl_dirty_acc, uint64_t * restrict tl_diag_buf,
    uint64_t * restrict tl_anti_buf, int32_t K_diag_stride, int32_t eff_threads
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i v_mask9 = _mm512_set1_epi64(0x1FFULL);
    const __m512i v_m61 = _mm512_set1_epi64(MERSENNE61);
    const __m512i v_ramp = _mm512_set_epi64(49ULL, 42ULL, 35ULL, 28ULL, 21ULL, 14ULL, 7ULL, 0ULL);
    const __m512i v_rev_idx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
    const size_t rb_stride = (size_t)n_cblk * 64ULL;
    const int32_t do_diag = (diag_p != NULL);
    const int32_t do_anti = (anti_p != NULL);
    const int32_t do_rs = (rs_row_p != NULL);

    if (eff_threads <= 1 || n_rblk < 8) {
        uint64_t new_a_buf[8] __attribute__((aligned(64)));
        uint64_t new_b_buf[8] __attribute__((aligned(64)));
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            for (int32_t r = 0; r < r_lim; ++r) {
                new_a_buf[r] = epoch_pad_m61(k1_a, ep, r_base + r);
                new_b_buf[r] = epoch_pad_m61(k1_b, ep, r_base + r);
            }
            for (int32_t r = r_lim; r < 8; ++r) { new_a_buf[r] = 0ULL; new_b_buf[r] = 0ULL; }
            __m512i v_na = _mm512_load_si512((const void *)new_a_buf);
            __m512i v_oa = _mm512_load_si512((const void *)(Kpad_a + r_base));
            __m512i v_ta = _mm512_load_si512((const void *)(row_tag_a + r_base));
            _mm512_store_si512((void *)(row_tag_a + r_base), add_m61_vec(sub_m61_vec(v_ta, v_oa, v_m61), v_na, v_m61));
            _mm512_store_si512((void *)(Kpad_a + r_base), v_na);

            __m512i v_nb = _mm512_load_si512((const void *)new_b_buf);
            __m512i v_ob = _mm512_load_si512((const void *)(Kpad_b + r_base));
            __m512i v_tb = _mm512_load_si512((const void *)(row_tag_b + r_base));
            _mm512_store_si512((void *)(row_tag_b + r_base), add_m61_vec(sub_m61_vec(v_tb, v_ob, v_m61), v_nb, v_m61));
            _mm512_store_si512((void *)(Kpad_b + r_base), v_nb);
        }

        const __m512i v_step56 = _mm512_set1_epi64(56ULL);
        int32_t full_rblk = N >> 3;
        int32_t tail = N & 7;
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            int32_t p = (ep * dirty_per_epoch + m) % K_live;
            uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
            uint64_t kl_a = KL_a[p], kh_a = KH_a[p], kl_b = KL_b[p], kh_b = KH_b[p];
            uint8_t bp = do_rs ? beta_col[p] : 1U;
            const __m512i v_kl0a = _mm512_set1_epi64(kl_a & MASK52), v_kl1a = _mm512_set1_epi64(kl_a >> 52);
            const __m512i v_kh0a = _mm512_set1_epi64(kh_a & MASK52), v_kh1a = _mm512_set1_epi64(kh_a >> 52);
            const __m512i v_kl0b = _mm512_set1_epi64(kl_b & MASK52), v_kl1b = _mm512_set1_epi64(kl_b >> 52);
            const __m512i v_kh0b = _mm512_set1_epi64(kh_b & MASK52), v_kh1b = _mm512_set1_epi64(kh_b >> 52);

            __m512i v_delta = _mm512_add_epi64(_mm512_set1_epi64(base), v_ramp);
            __m512i v_col_acc = _mm512_setzero_si512();
            size_t cb = (size_t)(p >> 3), c = (size_t)(p & 7);
            uint64_t *col_base = aosoa + (cb * 8ULL + c) * 8ULL;
            int32_t d = p;
            int32_t a_lo = anti_idx(7, p, K_live);

            for (int32_t rb = 0; rb < full_rblk; ++rb) {
                uint64_t *col8 = col_base + (size_t)rb * rb_stride;
                int32_t i = rb << 3;
                __m512i v_old = _mm512_load_si512((const void *)col8);
                __m512i v_new = _mm512_xor_si512(v_old, v_delta);
                _mm512_store_si512((void *)col8, v_new);

                __m512i v_rp = _mm512_load_si512((const void *)(row_p + i));
                _mm512_store_si512((void *)(row_p + i), _mm512_xor_si512(v_rp, v_delta));
                v_col_acc = _mm512_xor_si512(v_col_acc, v_delta);

                if (do_rs) {
                    __m512i v_rs = _mm512_load_si512((const void *)(rs_row_p + i));
                    _mm512_store_si512((void *)(rs_row_p + i), _mm512_xor_si512(v_rs, gf256_mul_m512(v_delta, bp)));
                }
                if (do_diag) {
                    __m512i vd = _mm512_loadu_si512((const void *)(diag_p + d));
                    _mm512_storeu_si512((void *)(diag_p + d), _mm512_xor_si512(vd, v_delta));
                    d += 8; if (d >= K_live) d -= K_live;
                }
                if (do_anti) {
                    __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v_delta);
                    __m512i va = _mm512_loadu_si512((const void *)(anti_p + a_lo));
                    _mm512_storeu_si512((void *)(anti_p + a_lo), _mm512_xor_si512(va, v_rev));
                    a_lo -= 8; if (a_lo < 0) a_lo += K_live;
                }
                __m512i v_ta = _mm512_load_si512((const void *)(row_tag_a + i));
                __m512i old_ca = word_contrib_m61_vec(v_old, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask32, v_mask9, v_m61);
                __m512i new_ca = word_contrib_m61_vec(v_new, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask32, v_mask9, v_m61);
                _mm512_store_si512((void *)(row_tag_a + i), add_m61_vec(sub_m61_vec(v_ta, old_ca, v_m61), new_ca, v_m61));

                __m512i v_tb = _mm512_load_si512((const void *)(row_tag_b + i));
                __m512i old_cb = word_contrib_m61_vec(v_old, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask32, v_mask9, v_m61);
                __m512i new_cb = word_contrib_m61_vec(v_new, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask32, v_mask9, v_m61);
                _mm512_store_si512((void *)(row_tag_b + i), add_m61_vec(sub_m61_vec(v_tb, old_cb, v_m61), new_cb, v_m61));
                v_delta = _mm512_add_epi64(v_delta, v_step56);
            }
            if (do_diag) fold_padded_parity_tail(diag_p, K_live);
            if (do_anti) fold_padded_parity_tail(anti_p, K_live);
            uint64_t col_xor = hxor_m512_u64(v_col_acc);
            if (tail > 0) {
                int32_t i_base = full_rblk << 3;
                uint64_t *col8 = col_base + (size_t)full_rblk * rb_stride;
                for (int32_t r = 0; r < tail; ++r) {
                    int32_t i = i_base + r;
                    uint64_t delta = base + (uint64_t)i * 7ULL;
                    uint64_t oldv = col8[r], newv = oldv ^ delta;
                    col8[r] = newv;
                    row_p[i] ^= delta;
                    col_xor ^= delta;
                    if (do_rs) rs_row_p[i] ^= gf256_mul_u64(delta, bp);
                    if (do_diag) diag_p[(i + p) % K_live] ^= delta;
                    if (do_anti) anti_p[anti_idx(i, p, K_live)] ^= delta;
                    row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], word_contrib_m61(oldv, kl_a, kh_a)), word_contrib_m61(newv, kl_a, kh_a));
                    row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], word_contrib_m61(oldv, kl_b, kh_b)), word_contrib_m61(newv, kl_b, kh_b));
                }
            }
            col_p[p] ^= col_xor;
        }
        return;
    }

#ifdef _OPENMP
    int32_t dirty_stride = ((dirty_per_epoch + 7) / 8) * 8;
    if (dirty_stride < 8) dirty_stride = 8;
    int32_t actual_t = 1;
    #pragma omp parallel num_threads(eff_threads)
    {
        int32_t tid = omp_get_thread_num();
        #pragma omp single
        { actual_t = omp_get_num_threads(); }
        uint64_t * restrict my_acc = tl_dirty_acc + (size_t)tid * (size_t)dirty_stride;
        for (int32_t m = 0; m < dirty_per_epoch; ++m) my_acc[m] = 0ULL;
        uint64_t * restrict my_diag = do_diag ? (tl_diag_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_diag) memset(my_diag, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        uint64_t * restrict my_anti = do_anti ? (tl_anti_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_anti) memset(my_anti, 0, (size_t)(K_live + 8) * sizeof(uint64_t));

        uint64_t new_a_buf[8] __attribute__((aligned(64)));
        uint64_t new_b_buf[8] __attribute__((aligned(64)));
        #pragma omp for schedule(static)
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            for (int32_t r = 0; r < r_lim; ++r) {
                new_a_buf[r] = epoch_pad_m61(k1_a, ep, r_base + r);
                new_b_buf[r] = epoch_pad_m61(k1_b, ep, r_base + r);
            }
            for (int32_t r = r_lim; r < 8; ++r) { new_a_buf[r] = 0ULL; new_b_buf[r] = 0ULL; }
            __m512i v_na = _mm512_load_si512((const void *)new_a_buf);
            __m512i v_oa = _mm512_load_si512((const void *)(Kpad_a + r_base));
            __m512i v_ta = _mm512_load_si512((const void *)(row_tag_a + r_base));
            __m512i v_nb = _mm512_load_si512((const void *)new_b_buf);
            __m512i v_ob = _mm512_load_si512((const void *)(Kpad_b + r_base));
            __m512i v_tb = _mm512_load_si512((const void *)(row_tag_b + r_base));
            v_ta = add_m61_vec(sub_m61_vec(v_ta, v_oa, v_m61), v_na, v_m61);
            v_tb = add_m61_vec(sub_m61_vec(v_tb, v_ob, v_m61), v_nb, v_m61);
            _mm512_store_si512((void *)(Kpad_a + r_base), v_na);
            _mm512_store_si512((void *)(Kpad_b + r_base), v_nb);

            __m512i v_rp = _mm512_load_si512((const void *)(row_p + r_base));
            __m512i v_rs = do_rs ? _mm512_load_si512((const void *)(rs_row_p + r_base)) : _mm512_setzero_si512();
            uint64_t *rb_ptr = aosoa + (size_t)rb * rb_stride;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;

            if (r_lim == 8) {
                for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                    int32_t p = (ep * dirty_per_epoch + m) % K_live;
                    uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                    uint64_t kl_a = KL_a[p], kh_a = KH_a[p], kl_b = KL_b[p], kh_b = KH_b[p];
                    uint8_t bp = do_rs ? beta_col[p] : 1U;
                    size_t cb = (size_t)(p >> 3), c = (size_t)(p & 7);
                    uint64_t *col8 = rb_ptr + (cb * 8ULL + c) * 8ULL;
                    __m512i v_delta = _mm512_add_epi64(_mm512_set1_epi64(base + (uint64_t)r_base * 7ULL), v_ramp);
                    __m512i v_old = _mm512_load_si512((const void *)col8);
                    __m512i v_new = _mm512_xor_si512(v_old, v_delta);
                    _mm512_store_si512((void *)col8, v_new);
                    v_rp = _mm512_xor_si512(v_rp, v_delta);
                    if (do_rs) v_rs = _mm512_xor_si512(v_rs, gf256_mul_m512(v_delta, bp));
                    my_acc[m] ^= hxor_m512_u64(v_delta);
                    if (do_diag) {
                        int32_t d = d_row + p; if (d >= K_live) d -= K_live;
                        __m512i vd = _mm512_loadu_si512((const void *)(my_diag + d));
                        _mm512_storeu_si512((void *)(my_diag + d), _mm512_xor_si512(vd, v_delta));
                    }
                    if (do_anti) {
                        int32_t a_lo = a_row + p; if (a_lo >= K_live) a_lo -= K_live;
                        __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v_delta);
                        __m512i va = _mm512_loadu_si512((const void *)(my_anti + a_lo));
                        _mm512_storeu_si512((void *)(my_anti + a_lo), _mm512_xor_si512(va, v_rev));
                    }
                    __m512i v_kl0a = _mm512_set1_epi64(kl_a & MASK52), v_kl1a = _mm512_set1_epi64(kl_a >> 52);
                    __m512i v_kh0a = _mm512_set1_epi64(kh_a & MASK52), v_kh1a = _mm512_set1_epi64(kh_a >> 52);
                    __m512i v_kl0b = _mm512_set1_epi64(kl_b & MASK52), v_kl1b = _mm512_set1_epi64(kl_b >> 52);
                    __m512i v_kh0b = _mm512_set1_epi64(kh_b & MASK52), v_kh1b = _mm512_set1_epi64(kh_b >> 52);
                    v_ta = add_m61_vec(sub_m61_vec(v_ta, word_contrib_m61_vec(v_old, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask32, v_mask9, v_m61), v_m61),
                                       word_contrib_m61_vec(v_new, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask32, v_mask9, v_m61), v_m61);
                    v_tb = add_m61_vec(sub_m61_vec(v_tb, word_contrib_m61_vec(v_old, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask32, v_mask9, v_m61), v_m61),
                                       word_contrib_m61_vec(v_new, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask32, v_mask9, v_m61), v_m61);
                }
                _mm512_store_si512((void *)(row_p + r_base), v_rp);
                if (do_rs) _mm512_store_si512((void *)(rs_row_p + r_base), v_rs);
                _mm512_store_si512((void *)(row_tag_a + r_base), v_ta);
                _mm512_store_si512((void *)(row_tag_b + r_base), v_tb);
            } else {
                _mm512_store_si512((void *)(row_tag_a + r_base), v_ta);
                _mm512_store_si512((void *)(row_tag_b + r_base), v_tb);
                for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                    int32_t p = (ep * dirty_per_epoch + m) % K_live;
                    uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                    uint64_t kl_a = KL_a[p], kh_a = KH_a[p], kl_b = KL_b[p], kh_b = KH_b[p];
                    uint8_t bp = do_rs ? beta_col[p] : 1U;
                    size_t cb = (size_t)(p >> 3), c = (size_t)(p & 7);
                    uint64_t *col8 = rb_ptr + (cb * 8ULL + c) * 8ULL;
                    for (int32_t r = 0; r < r_lim; ++r) {
                        int32_t i = r_base + r;
                        uint64_t delta = base + (uint64_t)i * 7ULL;
                        uint64_t oldv = col8[r], newv = oldv ^ delta;
                        col8[r] = newv;
                        row_p[i] ^= delta;
                        if (do_rs) rs_row_p[i] ^= gf256_mul_u64(delta, bp);
                        my_acc[m] ^= delta;
                        if (do_diag) my_diag[(i + p) % K_live] ^= delta;
                        if (do_anti) my_anti[anti_idx(i, p, K_live)] ^= delta;
                        row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], word_contrib_m61(oldv, kl_a, kh_a)), word_contrib_m61(newv, kl_a, kh_a));
                        row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], word_contrib_m61(oldv, kl_b, kh_b)), word_contrib_m61(newv, kl_b, kh_b));
                    }
                }
            }
        }
        if (do_diag) fold_padded_parity_tail(my_diag, K_live);
        if (do_anti) fold_padded_parity_tail(my_anti, K_live);
    }
    for (int32_t m = 0; m < dirty_per_epoch; ++m) {
        int32_t p = (ep * dirty_per_epoch + m) % K_live;
        uint64_t acc = 0ULL;
        for (int32_t t = 0; t < actual_t; ++t) acc ^= tl_dirty_acc[(size_t)t * (size_t)dirty_stride + (size_t)m];
        col_p[p] ^= acc;
    }
    if (do_diag) {
        for (int32_t d = 0; d < K_live; ++d) {
            uint64_t acc = 0ULL;
            for (int32_t t = 0; t < actual_t; ++t) acc ^= tl_diag_buf[(size_t)t * (size_t)K_diag_stride + (size_t)d];
            diag_p[d] ^= acc;
        }
    }
    if (do_anti) {
        for (int32_t a = 0; a < K_live; ++a) {
            uint64_t acc = 0ULL;
            for (int32_t t = 0; t < actual_t; ++t) acc ^= tl_anti_buf[(size_t)t * (size_t)K_diag_stride + (size_t)a];
            anti_p[a] ^= acc;
        }
    }
#else
    (void)tl_dirty_acc; (void)tl_diag_buf; (void)tl_anti_buf; (void)K_diag_stride;
#endif
}

/*
 * AVX-512 Clean-Fast-Path Pass (Lazy-Axis-Scrub):
 * Computes ONLY out_rp, out_tag_a, out_tag_b purely in AVX-512 registers!
 * ZERO writes to e_col_vec, ZERO unaligned loads/stores to e_diag/e_anti,
 * ZERO GF(2^8) work on clean scrubs!
 */
static void aosoa_pass_clean_fast_avx512(
    const uint64_t * restrict aosoa, int32_t N, int32_t K_live,
    int32_t n_rblk, int32_t n_cblk,
    const uint64_t * restrict KL0_a, const uint64_t * restrict KL1_a,
    const uint64_t * restrict KH0_a, const uint64_t * restrict KH1_a,
    const uint64_t * restrict Kpad_a,
    const uint64_t * restrict KL0_b, const uint64_t * restrict KL1_b,
    const uint64_t * restrict KH0_b, const uint64_t * restrict KH1_b,
    const uint64_t * restrict Kpad_b,
    uint64_t * restrict out_rp, uint64_t * restrict out_tag_a, uint64_t * restrict out_tag_b,
    int32_t eff_threads
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads) if (eff_threads > 1 && n_rblk >= 8)
#endif
    {
        uint64_t alo[8] __attribute__((aligned(64)));
        uint64_t ahi[8] __attribute__((aligned(64)));
        uint64_t blo[8] __attribute__((aligned(64)));
        uint64_t bhi[8] __attribute__((aligned(64)));
        uint64_t rp_lanes[8] __attribute__((aligned(64)));

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;

            __m512i v_rp = _mm512_setzero_si512();
            __uint128_t row_acc_a[8], row_acc_b[8];
            for (int32_t r = 0; r < r_lim; ++r) {
                row_acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
                row_acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
            }

            for (int32_t cb_start = 0; cb_start < n_cblk; cb_start += 128) {
                int32_t cb_end = cb_start + 128;
                if (cb_end > n_cblk) cb_end = n_cblk;
                __m512i acc_a_lo = _mm512_setzero_si512(), acc_a_hi = _mm512_setzero_si512();
                __m512i acc_b_lo = _mm512_setzero_si512(), acc_b_hi = _mm512_setzero_si512();

                for (int32_t cb = cb_start; cb < cb_end; ++cb) {
                    const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
                    int32_t p_base = cb * 8;
                    int32_t c_lim = K_live - p_base;
                    if (c_lim > 8) c_lim = 8;
                    for (int32_t c = 0; c < c_lim; ++c) {
                        int32_t p = p_base + c;
                        __m512i v = _mm512_load_si512((const void *)(tile + (size_t)c * 8ULL));
                        v_rp = _mm512_xor_si512(v_rp, v);

                        __m512i v_lo = _mm512_and_si512(v, v_mask32);
                        __m512i v_hi = _mm512_srli_epi64(v, 32);

                        __m512i kl0a = _mm512_set1_epi64(KL0_a[p]);
                        __m512i kl1a = _mm512_set1_epi64(KL1_a[p]);
                        __m512i kh0a = _mm512_set1_epi64(KH0_a[p]);
                        __m512i kh1a = _mm512_set1_epi64(KH1_a[p]);
                        acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_lo, kl0a);
                        acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_lo, kl0a);
                        acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_lo, kl1a);
                        acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_hi, kh0a);
                        acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_hi, kh0a);
                        acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_hi, kh1a);

                        __m512i kl0b = _mm512_set1_epi64(KL0_b[p]);
                        __m512i kl1b = _mm512_set1_epi64(KL1_b[p]);
                        __m512i kh0b = _mm512_set1_epi64(KH0_b[p]);
                        __m512i kh1b = _mm512_set1_epi64(KH1_b[p]);
                        acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_lo, kl0b);
                        acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_lo, kl0b);
                        acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_lo, kl1b);
                        acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_hi, kh0b);
                        acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_hi, kh0b);
                        acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_hi, kh1b);
                    }
                }
                _mm512_store_si512((void *)alo, acc_a_lo);
                _mm512_store_si512((void *)ahi, acc_a_hi);
                _mm512_store_si512((void *)blo, acc_b_lo);
                _mm512_store_si512((void *)bhi, acc_b_hi);
                for (int32_t r = 0; r < r_lim; ++r) {
                    row_acc_a[r] = mod_m61_u128(row_acc_a[r] + (__uint128_t)alo[r] + ((__uint128_t)ahi[r] << 52));
                    row_acc_b[r] = mod_m61_u128(row_acc_b[r] + (__uint128_t)blo[r] + ((__uint128_t)bhi[r] << 52));
                }
            }
            _mm512_store_si512((void *)rp_lanes, v_rp);
            for (int32_t r = 0; r < r_lim; ++r) {
                out_rp[r_base + r] = rp_lanes[r];
                out_tag_a[r_base + r] = mod_m61_u128(row_acc_a[r]);
                out_tag_b[r_base + r] = mod_m61_u128(row_acc_b[r]);
            }
        }
    }
    (void)eff_threads;
}

/*
 * AVX-512 Parity-Only Pass (triggered ONLY on faulted epochs under Lazy-Axis-Scrub):
 * Computes e_col, e_diag, e_anti, and e_rs_row WITHOUT recomputing IFMA MACs!
 */
static void aosoa_pass_parity_only_avx512(
    const uint64_t * restrict aosoa, int32_t N, int32_t K_live,
    int32_t n_rblk, int32_t n_cblk, const uint8_t * restrict beta_col,
    __m512i * restrict e_col_vec_all,
    uint64_t * restrict tl_diag_xor_buf, uint64_t * restrict tl_anti_xor_buf,
    int32_t K_pad, int32_t K_diag_stride,
    uint64_t * restrict out_col_xor, uint64_t * restrict out_diag_xor,
    uint64_t * restrict out_anti_xor, uint64_t * restrict out_rs_row,
    int32_t eff_threads
) {
    const __m512i v_rev_idx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
    const int32_t do_diag = (out_diag_xor != NULL);
    const int32_t do_anti = (out_anti_xor != NULL);
    const int32_t do_rs = (out_rs_row != NULL);

    if (eff_threads <= 1 || n_rblk < 8) {
        __m512i * restrict e_col_vec = e_col_vec_all;
        memset(e_col_vec, 0, (size_t)K_live * sizeof(__m512i));
        if (do_diag) memset(out_diag_xor, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        if (do_anti) memset(out_anti_xor, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        uint64_t rs_lanes[8] __attribute__((aligned(64)));

        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;
            __m512i v_rs = _mm512_setzero_si512();

            for (int32_t cb = 0; cb < n_cblk; ++cb) {
                const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
                int32_t p_base = cb * 8;
                int32_t c_lim = K_live - p_base;
                if (c_lim > 8) c_lim = 8;
                for (int32_t c = 0; c < c_lim; ++c) {
                    int32_t p = p_base + c;
                    __m512i v = _mm512_load_si512((const void *)(tile + (size_t)c * 8ULL));
                    e_col_vec[p] = _mm512_xor_si512(e_col_vec[p], v);
                    if (do_rs) v_rs = _mm512_xor_si512(v_rs, gf256_mul_m512(v, beta_col[p]));
                    if (do_diag) {
                        int32_t d = d_row + p; if (d >= K_live) d -= K_live;
                        __m512i vd = _mm512_loadu_si512((const void *)(out_diag_xor + d));
                        _mm512_storeu_si512((void *)(out_diag_xor + d), _mm512_xor_si512(vd, v));
                    }
                    if (do_anti) {
                        int32_t a_lo = a_row + p; if (a_lo >= K_live) a_lo -= K_live;
                        __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v);
                        __m512i va = _mm512_loadu_si512((const void *)(out_anti_xor + a_lo));
                        _mm512_storeu_si512((void *)(out_anti_xor + a_lo), _mm512_xor_si512(va, v_rev));
                    }
                }
            }
            if (do_rs) {
                _mm512_store_si512((void *)rs_lanes, v_rs);
                for (int32_t r = 0; r < r_lim; ++r) out_rs_row[r_base + r] = rs_lanes[r];
            }
        }
        for (int32_t p = 0; p < K_live; ++p) out_col_xor[p] = hxor_m512_u64(e_col_vec[p]);
        if (do_diag) fold_padded_parity_tail(out_diag_xor, K_live);
        if (do_anti) fold_padded_parity_tail(out_anti_xor, K_live);
        return;
    }

#ifdef _OPENMP
    int32_t actual_t = 1;
    #pragma omp parallel num_threads(eff_threads)
    {
        int32_t tid = omp_get_thread_num();
        #pragma omp single
        { actual_t = omp_get_num_threads(); }
        __m512i * restrict my_ecol = e_col_vec_all + (size_t)tid * (size_t)K_pad;
        memset(my_ecol, 0, (size_t)K_live * sizeof(__m512i));
        uint64_t * restrict my_ediag = do_diag ? (tl_diag_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_diag) memset(my_ediag, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        uint64_t * restrict my_eanti = do_anti ? (tl_anti_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_anti) memset(my_eanti, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        uint64_t rs_lanes[8] __attribute__((aligned(64)));

        #pragma omp for schedule(static)
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;
            __m512i v_rs = _mm512_setzero_si512();

            for (int32_t cb = 0; cb < n_cblk; ++cb) {
                const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
                int32_t p_base = cb * 8;
                int32_t c_lim = K_live - p_base;
                if (c_lim > 8) c_lim = 8;
                for (int32_t c = 0; c < c_lim; ++c) {
                    int32_t p = p_base + c;
                    __m512i v = _mm512_load_si512((const void *)(tile + (size_t)c * 8ULL));
                    my_ecol[p] = _mm512_xor_si512(my_ecol[p], v);
                    if (do_rs) v_rs = _mm512_xor_si512(v_rs, gf256_mul_m512(v, beta_col[p]));
                    if (do_diag) {
                        int32_t d = d_row + p; if (d >= K_live) d -= K_live;
                        __m512i vd = _mm512_loadu_si512((const void *)(my_ediag + d));
                        _mm512_storeu_si512((void *)(my_ediag + d), _mm512_xor_si512(vd, v));
                    }
                    if (do_anti) {
                        int32_t a_lo = a_row + p; if (a_lo >= K_live) a_lo -= K_live;
                        __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v);
                        __m512i va = _mm512_loadu_si512((const void *)(my_eanti + a_lo));
                        _mm512_storeu_si512((void *)(my_eanti + a_lo), _mm512_xor_si512(va, v_rev));
                    }
                }
            }
            if (do_rs) {
                _mm512_store_si512((void *)rs_lanes, v_rs);
                for (int32_t r = 0; r < r_lim; ++r) out_rs_row[r_base + r] = rs_lanes[r];
            }
        }
        if (do_diag) fold_padded_parity_tail(my_ediag, K_live);
        if (do_anti) fold_padded_parity_tail(my_eanti, K_live);
    }
    for (int32_t p = 0; p < K_live; ++p) {
        __m512i acc = e_col_vec_all[p];
        for (int32_t t = 1; t < actual_t; ++t) acc = _mm512_xor_si512(acc, e_col_vec_all[(size_t)t * (size_t)K_pad + (size_t)p]);
        out_col_xor[p] = hxor_m512_u64(acc);
    }
    if (do_diag) {
        for (int32_t d = 0; d < K_live; ++d) {
            uint64_t acc = 0ULL;
            for (int32_t t = 0; t < actual_t; ++t) acc ^= tl_diag_xor_buf[(size_t)t * (size_t)K_diag_stride + (size_t)d];
            out_diag_xor[d] = acc;
        }
    }
    if (do_anti) {
        for (int32_t a = 0; a < K_live; ++a) {
            uint64_t acc = 0ULL;
            for (int32_t t = 0; t < actual_t; ++t) acc ^= tl_anti_xor_buf[(size_t)t * (size_t)K_diag_stride + (size_t)a];
            out_anti_xor[a] = acc;
        }
    }
#else
    (void)tl_diag_xor_buf; (void)tl_anti_xor_buf; (void)K_pad; (void)K_diag_stride;
#endif
}

/*
 * AVX-512 Full Single-Pass (Initial construction + Eager 5D / v99-v102 tiers)
 */
static void aosoa_pass_dual_avx512(
    const uint64_t * restrict aosoa, int32_t N, int32_t K_live,
    int32_t n_rblk, int32_t n_cblk,
    const uint64_t * restrict KL0_a, const uint64_t * restrict KL1_a,
    const uint64_t * restrict KH0_a, const uint64_t * restrict KH1_a,
    const uint64_t * restrict Kpad_a,
    const uint64_t * restrict KL0_b, const uint64_t * restrict KL1_b,
    const uint64_t * restrict KH0_b, const uint64_t * restrict KH1_b,
    const uint64_t * restrict Kpad_b,
    const uint8_t * restrict beta_col,
    __m512i * restrict e_col_vec_all,
    uint64_t * restrict tl_diag_xor_buf, uint64_t * restrict tl_anti_xor_buf,
    int32_t K_pad, int32_t K_diag_stride,
    uint64_t * restrict out_rp, uint64_t * restrict out_tag_a, uint64_t * restrict out_tag_b,
    uint64_t * restrict out_col_xor, uint64_t * restrict out_diag_xor,
    uint64_t * restrict out_anti_xor, uint64_t * restrict out_rs_row,
    int32_t eff_threads
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i v_rev_idx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
    const int32_t do_diag = (out_diag_xor != NULL);
    const int32_t do_anti = (out_anti_xor != NULL);
    const int32_t do_rs = (out_rs_row != NULL);

    if (eff_threads <= 1 || n_rblk < 8) {
        __m512i * restrict e_col_vec = e_col_vec_all;
        memset(e_col_vec, 0, (size_t)K_live * sizeof(__m512i));
        if (do_diag) memset(out_diag_xor, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        if (do_anti) memset(out_anti_xor, 0, (size_t)(K_live + 8) * sizeof(uint64_t));

        uint64_t alo[8] __attribute__((aligned(64))), ahi[8] __attribute__((aligned(64)));
        uint64_t blo[8] __attribute__((aligned(64))), bhi[8] __attribute__((aligned(64)));
        uint64_t rp_lanes[8] __attribute__((aligned(64))), rs_lanes[8] __attribute__((aligned(64)));

        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;

            __m512i v_rp = _mm512_setzero_si512();
            __m512i v_rs = _mm512_setzero_si512();
            __uint128_t row_acc_a[8], row_acc_b[8];
            for (int32_t r = 0; r < r_lim; ++r) {
                row_acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
                row_acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
            }

            for (int32_t cb_start = 0; cb_start < n_cblk; cb_start += 128) {
                int32_t cb_end = cb_start + 128;
                if (cb_end > n_cblk) cb_end = n_cblk;
                __m512i acc_a_lo = _mm512_setzero_si512(), acc_a_hi = _mm512_setzero_si512();
                __m512i acc_b_lo = _mm512_setzero_si512(), acc_b_hi = _mm512_setzero_si512();

                for (int32_t cb = cb_start; cb < cb_end; ++cb) {
                    const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
                    int32_t p_base = cb * 8;
                    int32_t c_lim = K_live - p_base;
                    if (c_lim > 8) c_lim = 8;
                    for (int32_t c = 0; c < c_lim; ++c) {
                        int32_t p = p_base + c;
                        __m512i v = _mm512_load_si512((const void *)(tile + (size_t)c * 8ULL));
                        v_rp = _mm512_xor_si512(v_rp, v);
                        e_col_vec[p] = _mm512_xor_si512(e_col_vec[p], v);
                        if (do_rs) v_rs = _mm512_xor_si512(v_rs, gf256_mul_m512(v, beta_col[p]));
                        if (do_diag) {
                            int32_t d = d_row + p; if (d >= K_live) d -= K_live;
                            __m512i vd = _mm512_loadu_si512((const void *)(out_diag_xor + d));
                            _mm512_storeu_si512((void *)(out_diag_xor + d), _mm512_xor_si512(vd, v));
                        }
                        if (do_anti) {
                            int32_t a_lo = a_row + p; if (a_lo >= K_live) a_lo -= K_live;
                            __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v);
                            __m512i va = _mm512_loadu_si512((const void *)(out_anti_xor + a_lo));
                            _mm512_storeu_si512((void *)(out_anti_xor + a_lo), _mm512_xor_si512(va, v_rev));
                        }
                        __m512i v_lo = _mm512_and_si512(v, v_mask32);
                        __m512i v_hi = _mm512_srli_epi64(v, 32);
                        __m512i kl0a = _mm512_set1_epi64(KL0_a[p]), kl1a = _mm512_set1_epi64(KL1_a[p]);
                        __m512i kh0a = _mm512_set1_epi64(KH0_a[p]), kh1a = _mm512_set1_epi64(KH1_a[p]);
                        acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_lo, kl0a);
                        acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_lo, kl0a);
                        acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_lo, kl1a);
                        acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_hi, kh0a);
                        acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_hi, kh0a);
                        acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_hi, kh1a);

                        __m512i kl0b = _mm512_set1_epi64(KL0_b[p]), kl1b = _mm512_set1_epi64(KL1_b[p]);
                        __m512i kh0b = _mm512_set1_epi64(KH0_b[p]), kh1b = _mm512_set1_epi64(KH1_b[p]);
                        acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_lo, kl0b);
                        acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_lo, kl0b);
                        acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_lo, kl1b);
                        acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_hi, kh0b);
                        acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_hi, kh0b);
                        acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_hi, kh1b);
                    }
                }
                _mm512_store_si512((void *)alo, acc_a_lo);
                _mm512_store_si512((void *)ahi, acc_a_hi);
                _mm512_store_si512((void *)blo, acc_b_lo);
                _mm512_store_si512((void *)bhi, acc_b_hi);
                for (int32_t r = 0; r < r_lim; ++r) {
                    row_acc_a[r] = mod_m61_u128(row_acc_a[r] + (__uint128_t)alo[r] + ((__uint128_t)ahi[r] << 52));
                    row_acc_b[r] = mod_m61_u128(row_acc_b[r] + (__uint128_t)blo[r] + ((__uint128_t)bhi[r] << 52));
                }
            }
            _mm512_store_si512((void *)rp_lanes, v_rp);
            if (do_rs) _mm512_store_si512((void *)rs_lanes, v_rs);
            for (int32_t r = 0; r < r_lim; ++r) {
                out_rp[r_base + r] = rp_lanes[r];
                if (do_rs) out_rs_row[r_base + r] = rs_lanes[r];
                out_tag_a[r_base + r] = mod_m61_u128(row_acc_a[r]);
                out_tag_b[r_base + r] = mod_m61_u128(row_acc_b[r]);
            }
        }
        for (int32_t p = 0; p < K_live; ++p) out_col_xor[p] = hxor_m512_u64(e_col_vec[p]);
        if (do_diag) fold_padded_parity_tail(out_diag_xor, K_live);
        if (do_anti) fold_padded_parity_tail(out_anti_xor, K_live);
        return;
    }

#ifdef _OPENMP
    int32_t actual_t = 1;
    #pragma omp parallel num_threads(eff_threads)
    {
        int32_t tid = omp_get_thread_num();
        #pragma omp single
        { actual_t = omp_get_num_threads(); }
        __m512i * restrict my_ecol = e_col_vec_all + (size_t)tid * (size_t)K_pad;
        memset(my_ecol, 0, (size_t)K_live * sizeof(__m512i));
        uint64_t * restrict my_ediag = do_diag ? (tl_diag_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_diag) memset(my_ediag, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        uint64_t * restrict my_eanti = do_anti ? (tl_anti_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_anti) memset(my_eanti, 0, (size_t)(K_live + 8) * sizeof(uint64_t));

        uint64_t alo[8] __attribute__((aligned(64))), ahi[8] __attribute__((aligned(64)));
        uint64_t blo[8] __attribute__((aligned(64))), bhi[8] __attribute__((aligned(64)));
        uint64_t rp_lanes[8] __attribute__((aligned(64))), rs_lanes[8] __attribute__((aligned(64)));

        #pragma omp for schedule(static)
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;

            __m512i v_rp = _mm512_setzero_si512();
            __m512i v_rs = _mm512_setzero_si512();
            __uint128_t row_acc_a[8], row_acc_b[8];
            for (int32_t r = 0; r < r_lim; ++r) {
                row_acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
                row_acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
            }

            for (int32_t cb_start = 0; cb_start < n_cblk; cb_start += 128) {
                int32_t cb_end = cb_start + 128;
                if (cb_end > n_cblk) cb_end = n_cblk;
                __m512i acc_a_lo = _mm512_setzero_si512(), acc_a_hi = _mm512_setzero_si512();
                __m512i acc_b_lo = _mm512_setzero_si512(), acc_b_hi = _mm512_setzero_si512();

                for (int32_t cb = cb_start; cb < cb_end; ++cb) {
                    const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
                    int32_t p_base = cb * 8;
                    int32_t c_lim = K_live - p_base;
                    if (c_lim > 8) c_lim = 8;
                    for (int32_t c = 0; c < c_lim; ++c) {
                        int32_t p = p_base + c;
                        __m512i v = _mm512_load_si512((const void *)(tile + (size_t)c * 8ULL));
                        v_rp = _mm512_xor_si512(v_rp, v);
                        my_ecol[p] = _mm512_xor_si512(my_ecol[p], v);
                        if (do_rs) v_rs = _mm512_xor_si512(v_rs, gf256_mul_m512(v, beta_col[p]));
                        if (do_diag) {
                            int32_t d = d_row + p; if (d >= K_live) d -= K_live;
                            __m512i vd = _mm512_loadu_si512((const void *)(my_ediag + d));
                            _mm512_storeu_si512((void *)(my_ediag + d), _mm512_xor_si512(vd, v));
                        }
                        if (do_anti) {
                            int32_t a_lo = a_row + p; if (a_lo >= K_live) a_lo -= K_live;
                            __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v);
                            __m512i va = _mm512_loadu_si512((const void *)(my_eanti + a_lo));
                            _mm512_storeu_si512((void *)(my_eanti + a_lo), _mm512_xor_si512(va, v_rev));
                        }
                        __m512i v_lo = _mm512_and_si512(v, v_mask32);
                        __m512i v_hi = _mm512_srli_epi64(v, 32);
                        __m512i kl0a = _mm512_set1_epi64(KL0_a[p]), kl1a = _mm512_set1_epi64(KL1_a[p]);
                        __m512i kh0a = _mm512_set1_epi64(KH0_a[p]), kh1a = _mm512_set1_epi64(KH1_a[p]);
                        acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_lo, kl0a);
                        acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_lo, kl0a);
                        acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_lo, kl1a);
                        acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_hi, kh0a);
                        acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_hi, kh0a);
                        acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_hi, kh1a);

                        __m512i kl0b = _mm512_set1_epi64(KL0_b[p]), kl1b = _mm512_set1_epi64(KL1_b[p]);
                        __m512i kh0b = _mm512_set1_epi64(KH0_b[p]), kh1b = _mm512_set1_epi64(KH1_b[p]);
                        acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_lo, kl0b);
                        acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_lo, kl0b);
                        acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_lo, kl1b);
                        acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_hi, kh0b);
                        acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_hi, kh0b);
                        acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_hi, kh1b);
                    }
                }
                _mm512_store_si512((void *)alo, acc_a_lo);
                _mm512_store_si512((void *)ahi, acc_a_hi);
                _mm512_store_si512((void *)blo, acc_b_lo);
                _mm512_store_si512((void *)bhi, acc_b_hi);
                for (int32_t r = 0; r < r_lim; ++r) {
                    row_acc_a[r] = mod_m61_u128(row_acc_a[r] + (__uint128_t)alo[r] + ((__uint128_t)ahi[r] << 52));
                    row_acc_b[r] = mod_m61_u128(row_acc_b[r] + (__uint128_t)blo[r] + ((__uint128_t)bhi[r] << 52));
                }
            }
            _mm512_store_si512((void *)rp_lanes, v_rp);
            if (do_rs) _mm512_store_si512((void *)rs_lanes, v_rs);
            for (int32_t r = 0; r < r_lim; ++r) {
                out_rp[r_base + r] = rp_lanes[r];
                if (do_rs) out_rs_row[r_base + r] = rs_lanes[r];
                out_tag_a[r_base + r] = mod_m61_u128(row_acc_a[r]);
                out_tag_b[r_base + r] = mod_m61_u128(row_acc_b[r]);
            }
        }
        if (do_diag) fold_padded_parity_tail(my_ediag, K_live);
        if (do_anti) fold_padded_parity_tail(my_eanti, K_live);
    }
    for (int32_t p = 0; p < K_live; ++p) {
        __m512i acc = e_col_vec_all[p];
        for (int32_t t = 1; t < actual_t; ++t) acc = _mm512_xor_si512(acc, e_col_vec_all[(size_t)t * (size_t)K_pad + (size_t)p]);
        out_col_xor[p] = hxor_m512_u64(acc);
    }
    if (do_diag) {
        for (int32_t d = 0; d < K_live; ++d) {
            uint64_t acc = 0ULL;
            for (int32_t t = 0; t < actual_t; ++t) acc ^= tl_diag_xor_buf[(size_t)t * (size_t)K_diag_stride + (size_t)d];
            out_diag_xor[d] = acc;
        }
    }
    if (do_anti) {
        for (int32_t a = 0; a < K_live; ++a) {
            uint64_t acc = 0ULL;
            for (int32_t t = 0; t < actual_t; ++t) acc ^= tl_anti_xor_buf[(size_t)t * (size_t)K_diag_stride + (size_t)a];
            out_anti_xor[a] = acc;
        }
    }
#else
    (void)tl_diag_xor_buf; (void)tl_anti_xor_buf; (void)K_pad; (void)K_diag_stride;
#endif
}
#endif /* __AVX512IFMA__ */

static inline uint64_t read_word(
    const uint64_t *state, const uint64_t *aosoa, int32_t use_aosoa,
    int32_t K_live, int32_t n_cblk, int32_t r, int32_t c
) {
    if (use_aosoa) return aosoa[aosoa_index(r, c, n_cblk)];
    return state[(size_t)r * (size_t)K_live + (size_t)c];
}

static inline void write_word(
    uint64_t *state, uint64_t *aosoa, int32_t use_aosoa,
    int32_t K_live, int32_t n_cblk, int32_t r, int32_t c, uint64_t val
) {
    if (use_aosoa) aosoa[aosoa_index(r, c, n_cblk)] = val;
    else state[(size_t)r * (size_t)K_live + (size_t)c] = val;
}

static inline void xor_word(
    uint64_t *state, uint64_t *aosoa, int32_t use_aosoa,
    int32_t K_live, int32_t n_cblk, int32_t r, int32_t c, uint64_t mask
) {
    if (use_aosoa) aosoa[aosoa_index(r, c, n_cblk)] ^= mask;
    else state[(size_t)r * (size_t)K_live + (size_t)c] ^= mask;
}

/* =========================================================================
 * Main Entry Point: gno_v103_run_5d_gfni_rs_lazy
 * ========================================================================= */
int gno_v103_run_5d_gfni_rs_lazy(
    int32_t N,
    int32_t K_live,
    int32_t epochs,
    int32_t dirty_per_epoch,
    int32_t scrub_interval,
    int32_t tier,
    int32_t fault_mode,
    int32_t n_threads,
    uint64_t secret_k0,
    uint64_t secret_k1,
    const uint64_t *X_init,
    GFNIRSLazyResult *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0 || scrub_interval <= 0) return -1;
    if (tier < 0 || tier > 8 || fault_mode < 0 || fault_mode > 19) return -1;
    if (!X_init || !out) return -1;

    gf256_init_tables();

    const int32_t is_dual = (tier >= 1);
    const int32_t use_aosoa = (tier >= 1);
    const int32_t want_ifma = (tier == 1 || tier == 2 || tier == 3 || tier == 4 || tier >= 6);
    const int32_t use_rekey = (tier >= 1);
    const int32_t use_peel = (tier >= 2);
    const int32_t use_3d_diag = (tier >= 3);
    const int32_t use_4d_anti = (tier >= 4);
    const int32_t use_5d_rs = (tier >= 5);
    const int32_t use_lazy_scrub = (tier >= 7);
    const int32_t auto_omp_v2 = (tier == 4 || tier >= 6);
    const int32_t is_adaptive = (tier == 8);

    const int32_t N_pad = ((N + 7) / 8) * 8;
    const int32_t K_pad = ((K_live + 7) / 8) * 8;
    const int32_t K_diag_stride = ((K_live + 8 + 7) / 8) * 8;
    const int32_t n_rblk = N_pad / 8;
    const int32_t n_cblk = K_pad / 8;

    size_t n_words = (size_t)N * (size_t)K_live;
    uint64_t state_bytes = (uint64_t)n_words * 8ULL;
    uint64_t dirty_work_bytes = (uint64_t)dirty_per_epoch * (uint64_t)N * 16ULL;

    int32_t eff_threads = 1;
    if (auto_omp_v2 && n_threads > 1) {
#ifdef _OPENMP
        int32_t max_t = omp_get_max_threads();
        eff_threads = (n_threads > max_t) ? max_t : n_threads;
        if (eff_threads < 1) eff_threads = 1;
#endif
    }

    int32_t init_iv = is_adaptive ? 8 : scrub_interval;
    int32_t init_scrub_threads = 1;
    int32_t dirty_threads = 1;
    if (auto_omp_v2) {
        init_scrub_threads = (state_bytes >= OMP_SCRUB_MIN_BYTES && n_rblk >= 8 && init_iv >= 2) ? eff_threads : 1;
        dirty_threads = (dirty_work_bytes >= OMP_DIRTY_MIN_BYTES && n_rblk >= 8) ? eff_threads : 1;
    }

    int32_t max_req_threads = (init_scrub_threads > dirty_threads) ? init_scrub_threads : dirty_threads;
    int32_t threads_used = 1;
    if (max_req_threads > 1) {
#ifdef _OPENMP
        #pragma omp parallel num_threads(max_req_threads)
        {
            #pragma omp single
            { threads_used = omp_get_num_threads(); }
        }
#endif
    }

    size_t state_bytes_alloc = round_up_64(n_words * sizeof(uint64_t));
    size_t aosoa_bytes_alloc = (size_t)N_pad * (size_t)K_pad * sizeof(uint64_t);
    size_t n_bytes_alloc = (size_t)N_pad * sizeof(uint64_t);
    size_t k_bytes_alloc = (size_t)K_pad * sizeof(uint64_t);
    size_t k_diag_bytes_alloc = (size_t)K_diag_stride * sizeof(uint64_t);

    uint64_t * restrict state = (!use_aosoa) ? (uint64_t *)aligned_alloc(64, state_bytes_alloc) : NULL;
    uint64_t * restrict aosoa = use_aosoa ? (uint64_t *)aligned_alloc(64, aosoa_bytes_alloc) : NULL;
    uint64_t * restrict row_p = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict row_tag_a = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict row_tag_b = is_dual ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict col_p = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict diag_p = use_3d_diag ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint64_t * restrict anti_p = use_4d_anti ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint64_t * restrict rs_row_p = use_5d_rs ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict e_row = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict e_col = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict e_diag = use_3d_diag ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint64_t * restrict e_anti = use_4d_anti ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint64_t * restrict e_rs_row = use_5d_rs ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint8_t * restrict tag_bad_row = (uint8_t *)aligned_alloc(64, round_up_64((size_t)N_pad));
    uint8_t * restrict beta_col = use_5d_rs ? (uint8_t *)aligned_alloc(64, round_up_64((size_t)K_pad)) : NULL;

    uint64_t * restrict scrub_rp = use_aosoa ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict scrub_tag_a = use_aosoa ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict scrub_tag_b = use_aosoa ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;

    uint64_t * restrict W = (tier == 0) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KL_a = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH_a = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict Kpad_a = is_dual ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict KL0_a = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KL1_a = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH0_a = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH1_a = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;

    uint64_t * restrict KL_b = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH_b = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict Kpad_b = is_dual ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict KL0_b = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KL1_b = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH0_b = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH1_b = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;

    uint64_t * restrict stale_row = (fault_mode == 12) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;

    int32_t dirty_stride = ((dirty_per_epoch + 7) / 8) * 8;
    if (dirty_stride < 8) dirty_stride = 8;
    uint64_t * restrict tl_dirty_acc = (use_aosoa && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, (size_t)max_req_threads * (size_t)dirty_stride * sizeof(uint64_t)) : NULL;
    uint64_t * restrict tl_col_xor_scalar = (use_aosoa && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, (size_t)max_req_threads * (size_t)K_pad * sizeof(uint64_t)) : NULL;
    uint64_t * restrict tl_diag_xor_buf = (use_aosoa && use_3d_diag && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, (size_t)max_req_threads * (size_t)K_diag_stride * sizeof(uint64_t)) : NULL;
    uint64_t * restrict tl_anti_xor_buf = (use_aosoa && use_4d_anti && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, (size_t)max_req_threads * (size_t)K_diag_stride * sizeof(uint64_t)) : NULL;

#ifdef __AVX512IFMA__
    __m512i * restrict e_col_vec_all = (use_aosoa && want_ifma)
        ? (__m512i *)aligned_alloc(64, (size_t)max_req_threads * (size_t)K_pad * sizeof(__m512i)) : NULL;
#else
    void *e_col_vec_all = NULL;
#endif

    if ((!use_aosoa && !state) || (use_aosoa && !aosoa) ||
        !row_p || !row_tag_a || (is_dual && !row_tag_b) || !col_p ||
        (use_3d_diag && (!diag_p || !e_diag)) ||
        (use_4d_anti && (!anti_p || !e_anti)) ||
        (use_5d_rs && (!rs_row_p || !e_rs_row || !beta_col)) ||
        !e_row || !e_col || !tag_bad_row ||
        (use_aosoa && (!scrub_rp || !scrub_tag_a || !scrub_tag_b)) ||
        (tier == 0 && !W) ||
        (is_dual && (!KL_a || !KH_a || !Kpad_a || !KL_b || !KH_b || !Kpad_b)) ||
        (is_dual && want_ifma && (!KL0_a || !KL1_a || !KH0_a || !KH1_a || !KL0_b || !KL1_b || !KH0_b || !KH1_b)) ||
        (fault_mode == 12 && !stale_row) ||
        (use_aosoa && max_req_threads > 1 && (!tl_dirty_acc || !tl_col_xor_scalar)) ||
        (use_aosoa && use_3d_diag && max_req_threads > 1 && !tl_diag_xor_buf) ||
        (use_aosoa && use_4d_anti && max_req_threads > 1 && !tl_anti_xor_buf)
#ifdef __AVX512IFMA__
        || (use_aosoa && want_ifma && !e_col_vec_all)
#endif
    ) {
        free(state); free(aosoa); free(row_p); free(row_tag_a); free(row_tag_b);
        free(col_p); free(diag_p); free(anti_p); free(rs_row_p);
        free(e_row); free(e_col); free(e_diag); free(e_anti); free(e_rs_row);
        free(tag_bad_row); free(beta_col);
        free(scrub_rp); free(scrub_tag_a); free(scrub_tag_b); free(W);
        free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
        free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
        free(stale_row); free(tl_dirty_acc); free(tl_col_xor_scalar);
        free(tl_diag_xor_buf); free(tl_anti_xor_buf); free(e_col_vec_all);
        return -2;
    }

    memset(row_p, 0, n_bytes_alloc);
    memset(row_tag_a, 0, n_bytes_alloc);
    if (is_dual) memset(row_tag_b, 0, n_bytes_alloc);
    memset(col_p, 0, k_bytes_alloc);
    if (use_3d_diag) { memset(diag_p, 0, k_diag_bytes_alloc); memset(e_diag, 0, k_diag_bytes_alloc); }
    if (use_4d_anti) { memset(anti_p, 0, k_diag_bytes_alloc); memset(e_anti, 0, k_diag_bytes_alloc); }
    if (use_5d_rs) {
        memset(rs_row_p, 0, n_bytes_alloc);
        memset(e_rs_row, 0, n_bytes_alloc);
        for (int32_t p = 0; p < K_live; ++p) beta_col[p] = GF_EXP[p % 255];
        for (int32_t p = K_live; p < K_pad; ++p) beta_col[p] = 1U;
    }
    memset(e_row, 0, n_bytes_alloc);
    memset(e_col, 0, k_bytes_alloc);
    memset(tag_bad_row, 0, round_up_64((size_t)N_pad));

    if (use_aosoa) {
        memset(aosoa, 0, aosoa_bytes_alloc);
        for (int32_t i = 0; i < N; ++i) {
            size_t rb = (size_t)(i >> 3), r = (size_t)(i & 7);
            const uint64_t *src = X_init + (size_t)i * (size_t)K_live;
            size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
            for (int32_t p = 0; p < K_live; ++p) {
                size_t cb = (size_t)(p >> 3), c = (size_t)(p & 7);
                aosoa[rb_base + cb * 64ULL + c * 8ULL] = src[p];
            }
        }
    } else {
        memcpy(state, X_init, n_words * sizeof(uint64_t));
    }

    const uint64_t k0_a = secret_k0, k1_a = secret_k1;
    const uint64_t k0_b = secret_k0 ^ KEY_B_XOR0, k1_b = secret_k1 ^ KEY_B_XOR1;

    if (tier == 0) {
        memset(W, 0, k_bytes_alloc);
        for (int32_t p = 0; p < K_live; ++p) W[p] = splitmix64((uint64_t)(p + 1) * 0x9E3779B97F4A7C15ULL) | 1ULL;
    } else {
        memset(KL_a, 0, k_bytes_alloc); memset(KH_a, 0, k_bytes_alloc); memset(Kpad_a, 0, n_bytes_alloc);
        memset(KL_b, 0, k_bytes_alloc); memset(KH_b, 0, k_bytes_alloc); memset(Kpad_b, 0, n_bytes_alloc);
        if (want_ifma) {
            memset(KL0_a, 0, k_bytes_alloc); memset(KL1_a, 0, k_bytes_alloc);
            memset(KH0_a, 0, k_bytes_alloc); memset(KH1_a, 0, k_bytes_alloc);
            memset(KL0_b, 0, k_bytes_alloc); memset(KL1_b, 0, k_bytes_alloc);
            memset(KH0_b, 0, k_bytes_alloc); memset(KH1_b, 0, k_bytes_alloc);
        }
        derive_m61_keys(k0_a, k1_a, N, K_live, KL_a, KH_a, Kpad_a, KL0_a, KL1_a, KH0_a, KH1_a);
        derive_m61_keys(k0_b, k1_b, N, K_live, KL_b, KH_b, Kpad_b, KL0_b, KL1_b, KH0_b, KH1_b);
    }

    uint64_t ecc_meta_bytes = 0ULL;
    if (!is_dual) ecc_meta_bytes = (uint64_t)(2 * N + K_live) * 8ULL;
    else if (!use_3d_diag) ecc_meta_bytes = (uint64_t)(3 * N + K_live) * 8ULL;
    else if (!use_4d_anti) ecc_meta_bytes = (uint64_t)(3 * N + 2 * K_live) * 8ULL;
    else if (!use_5d_rs) ecc_meta_bytes = (uint64_t)(3 * N + 3 * K_live) * 8ULL;
    else ecc_meta_bytes = (uint64_t)(4 * N + 3 * K_live) * 8ULL;

    uint64_t traffic_bytes = 0ULL;
    int32_t faults_repaired = 0, burst_events_repaired = 0, uncorrectable_detected = 0;
    int32_t gf2_solves = 0, gf256_solves = 0;
    int32_t lazy_fast_exits = 0, lazy_parity_passes = 0;
    int32_t scrub_count = 0, rekey_count = 0;

    int32_t avx512_used = 0, gfni_used = 0;
#ifdef __AVX512IFMA__
    if (want_ifma) avx512_used = 1;
#ifdef __GFNI__
    if (want_ifma && use_5d_rs) gfni_used = 1;
#endif
#endif

    double t0 = now_us();

    /* Initial single-pass ECC / MAC metadata construction */
    if (tier == 0) {
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t * restrict row = state + (size_t)i * (size_t)K_live;
            uint64_t rp = 0ULL, ws = 0ULL;
            for (int32_t p = 0; p < K_live; ++p) {
                uint64_t v = row[p];
                rp ^= v; col_p[p] ^= v; ws += v * W[p];
            }
            row_p[i] = rp; row_tag_a[i] = ws;
        }
    } else if (tier == 5) {
        aosoa_pass_dual_scalar(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b, beta_col,
            row_p, row_tag_a, row_tag_b, col_p, diag_p, anti_p, rs_row_p,
            tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
            K_pad, K_diag_stride, 1
        );
    } else {
#ifdef __AVX512IFMA__
        aosoa_pass_dual_avx512(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
            KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b, beta_col,
            e_col_vec_all, tl_diag_xor_buf, tl_anti_xor_buf,
            K_pad, K_diag_stride,
            row_p, row_tag_a, row_tag_b, col_p, diag_p, anti_p, rs_row_p, init_scrub_threads
        );
#else
        aosoa_pass_dual_scalar(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b, beta_col,
            row_p, row_tag_a, row_tag_b, col_p, diag_p, anti_p, rs_row_p,
            tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
            K_pad, K_diag_stride, init_scrub_threads
        );
#endif
    }
    traffic_bytes += state_bytes + ecc_meta_bytes;

    int32_t inject_ep = epochs / 2;
    int32_t cur_iv = init_iv;
    int32_t epochs_since_scrub = 0, clean_streak = 0;

    uint64_t stale_rp = 0ULL, stale_tag_a = 0ULL, stale_tag_b = 0ULL;
    int32_t stale_captured = 0;

    for (int32_t ep = 0; ep < epochs; ++ep) {
        /* 0 + 1. Epoch Re-Keying + Incremental Dirty-Column Updates */
        if (tier == 0) {
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                uint64_t wp = W[p], col_acc = 0ULL;
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t delta = base + (uint64_t)i * 7ULL;
                    size_t idx = (size_t)i * (size_t)K_live + (size_t)p;
                    uint64_t oldv = state[idx], newv = oldv ^ delta;
                    state[idx] = newv; row_p[i] ^= delta; col_acc ^= delta;
                    row_tag_a[i] += (newv - oldv) * wp;
                }
                col_p[p] ^= col_acc;
            }
            traffic_bytes += (uint64_t)dirty_per_epoch * (uint64_t)N * 16ULL;
        } else if (tier == 5) {
            epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
            rekey_count++;
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                col_p[p] ^= dirty_col_update_aosoa_scalar(
                    aosoa, row_p, row_tag_a, row_tag_b, diag_p, anti_p, rs_row_p,
                    N, K_live, n_cblk, p, base, KL_a[p], KH_a[p], KL_b[p], KH_b[p], beta_col[p]
                );
            }
            traffic_bytes += (uint64_t)N * 32ULL + (uint64_t)dirty_per_epoch * (uint64_t)N * 16ULL;
        } else {
#ifdef __AVX512IFMA__
            epoch_rekey_and_dirty_aosoa_avx512(
                aosoa, row_p, row_tag_a, row_tag_b, Kpad_a, Kpad_b,
                col_p, diag_p, anti_p, rs_row_p,
                KL_a, KH_a, KL_b, KH_b, beta_col,
                N, K_live, n_rblk, n_cblk, ep, dirty_per_epoch, k1_a, k1_b,
                tl_dirty_acc, tl_diag_xor_buf, tl_anti_xor_buf, K_diag_stride, dirty_threads
            );
#else
            epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                col_p[p] ^= dirty_col_update_aosoa_scalar(
                    aosoa, row_p, row_tag_a, row_tag_b, diag_p, anti_p, rs_row_p,
                    N, K_live, n_cblk, p, base, KL_a[p], KH_a[p], KL_b[p], KH_b[p],
                    use_5d_rs ? beta_col[p] : 1U
                );
            }
#endif
            rekey_count++;
            traffic_bytes += (uint64_t)N * 32ULL + (uint64_t)dirty_per_epoch * (uint64_t)N * 16ULL;
        }

        /* Capture stale row at ep == 0 for mode 12 */
        if (fault_mode == 12 && ep == 0) {
            int32_t sr = N / 3;
            for (int32_t p = 0; p < K_live; ++p) stale_row[p] = read_word(state, aosoa, use_aosoa, K_live, n_cblk, sr, p);
            stale_rp = row_p[sr]; stale_tag_a = row_tag_a[sr];
            stale_tag_b = is_dual ? row_tag_b[sr] : 0ULL;
            stale_captured = 1;
        }

        /* 2. Fault / Adversarial Injection */
        if (fault_mode == 12 && ep == inject_ep && stale_captured) {
            int32_t sr = N / 3;
            for (int32_t p = 0; p < K_live; ++p) write_word(state, aosoa, use_aosoa, K_live, n_cblk, sr, p, stale_row[p]);
            row_p[sr] = stale_rp; row_tag_a[sr] = stale_tag_a;
            if (is_dual) row_tag_b[sr] = stale_tag_b;
        } else if (fault_mode > 0 && fault_mode <= 18 && fault_mode != 12 && ep == inject_ep) {
            int32_t r1 = N / 3;
            int32_t r2 = (2 * N) / 3;
            if (r2 == r1) r2 = (r1 + 1) % N;
            int32_t c1 = K_live / 3;
            int32_t c2 = (2 * K_live) / 3;
            if (c2 == c1) c2 = (c1 + 1) % K_live;
            int32_t dirty_cur = (inject_ep * dirty_per_epoch) % K_live;
            int32_t c0 = ((dirty_cur >= 8) ? (dirty_cur - 8) : 0) & ~7;
            if (c0 + 8 > K_live) c0 = 0;

            if (fault_mode == 1) {
                int32_t cs = (c0 + 2 < K_live) ? (c0 + 2) : c1;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cs, 0xA5A5F00D12345678ULL);
            } else if (fault_mode == 2) {
                int32_t ca = c0;
                int32_t cb_i = (c0 + 5) % K_live;
                if (cb_i == ca) cb_i = (ca + 1) % K_live;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, 0xA5A5F00D12345678ULL);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, 0x13579BDF2468ACE0ULL);
            } else if (fault_mode == 3) {
                int32_t w_cnt = (K_live >= 8) ? 8 : K_live;
                uint64_t xsum = 0ULL;
                for (int32_t k = 0; k < w_cnt; ++k) {
                    int32_t c = (c0 + k) % K_live;
                    uint64_t m = nonzero_mask(0x10001ULL + (uint64_t)k * 17ULL);
                    if (k == w_cnt - 1 && (xsum ^ m) == 0ULL) m ^= 1ULL;
                    xsum ^= m;
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c, m);
                }
            } else if (fault_mode == 4) {
                int32_t h_cnt = (N >= 8) ? 8 : N;
                int32_t r0 = (r1 / 8) * 8;
                uint64_t xsum = 0ULL;
                for (int32_t k = 0; k < h_cnt; ++k) {
                    int32_t r = (r0 + k) % N;
                    uint64_t m = nonzero_mask(0x20002ULL + (uint64_t)k * 23ULL);
                    if (k == h_cnt - 1 && (xsum ^ m) == 0ULL) m ^= 1ULL;
                    xsum ^= m;
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r, (c0 + 2 < K_live) ? (c0 + 2) : c1, m);
                }
            } else if (fault_mode == 5) {
                int32_t rows4[4] = { (N / 8) % N, (3 * N / 8) % N, (5 * N / 8) % N, (7 * N / 8) % N };
                int32_t cols4[4] = { (c0 + 0) % K_live, (c0 + 2) % K_live, (c0 + 4) % K_live, (c0 + 6) % K_live };
                for (int32_t k = 0; k < 4; ++k) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rows4[k], cols4[k], nonzero_mask(0x30003ULL + (uint64_t)k * 29ULL));
                }
            } else if (fault_mode == 6) {
                int32_t ra = (N / 4) % N, rb_i = (ra + 3) % N, rc_i = (ra + 6) % N;
                uint64_t m1 = nonzero_mask(0xA1B2C3D4E5F60718ULL), m2 = nonzero_mask(0x293A4B5C6D7E8F90ULL), m3 = nonzero_mask(0xF0E1D2C3B4A59687ULL);
                if ((m1 ^ m2 ^ m3) == 0ULL) m3 ^= 1ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, ra, (c0 + 0) % K_live, m1);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, ra, (c0 + 1) % K_live, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, ra, (c0 + 2) % K_live, m3);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rb_i, (c0 + 4) % K_live, nonzero_mask(0x13572468ACE0BDF1ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rc_i, (c0 + 6) % K_live, nonzero_mask(0x9876543210FEDCBAULL));
            } else if (fault_mode == 7) {
                int32_t ca = c0, cb_i = (c0 + 5) % K_live; if (cb_i == ca) cb_i = (ca + 1) % K_live;
                uint64_t m1 = 0xA5A5F00D12345678ULL, m2 = 0x13579BDF2468ACE0ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, m1);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, ca, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, cb_i, m1);
            } else if (fault_mode == 8) {
                int32_t ca = c0, cb_i = (c0 + 5) % K_live; if (cb_i == ca) cb_i = (ca + 1) % K_live;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, nonzero_mask(0x1020304050607080ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, nonzero_mask(0x2132435465768798ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, ca, nonzero_mask(0x32435465768798A9ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, cb_i, nonzero_mask(0x435465768798A9BAULL));
            } else if (fault_mode == 9) {
                int32_t ca = (c0 + 0) % K_live, cb_i = (c0 + 1) % K_live, cc_i = (c0 + 2) % K_live;
                uint64_t m00 = nonzero_mask(0xAA11BB22CC33DD44ULL), m01 = nonzero_mask(0xBB22CC33DD44EE55ULL), m02 = nonzero_mask(0xCC33DD44EE55FF66ULL);
                uint64_t m10 = nonzero_mask(0xDD44EE55FF660077ULL), m11 = nonzero_mask(0xEE55FF6600771188ULL), m12 = nonzero_mask(0xFF66007711882299ULL);
                if ((m00 ^ m01 ^ m02) == 0ULL) m02 ^= 1ULL;
                if ((m10 ^ m11 ^ m12) == 0ULL) m12 ^= 1ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, m00);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, m01);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cc_i, m02);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, ca, m10);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, cb_i, m11);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, cc_i, m12);
            } else if (fault_mode == 10) {
                uint64_t msb = 0x8000000000000000ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c1, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c2, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c1, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c2, msb);
            } else if (fault_mode == 11) {
                uint64_t msb = 0x8000000000000000ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c1, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c2, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c1, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c2, msb);
                if (is_dual) {
                    row_tag_a[r1] = aosoa_row_m61_only_scalar(aosoa, n_cblk, r1, KL_a, KH_a, Kpad_a[r1], K_live);
                    row_tag_a[r2] = aosoa_row_m61_only_scalar(aosoa, n_cblk, r2, KL_a, KH_a, Kpad_a[r2], K_live);
                }
            } else if (fault_mode == 13) {
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                static const int32_t dr[6] = {0, 0, 1, 1, 3, 3};
                static const int32_t dc[6] = {1, 3, 0, 3, 0, 1};
                for (int32_t k = 0; k < 6; ++k) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[k]) % N, (hc0 + dc[k]) % K_live,
                             nonzero_mask(0x6001112223334445ULL + (uint64_t)k * 0x11111111111111ULL));
                }
            } else if (fault_mode == 14) {
                static const int32_t dr[10] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
                static const int32_t dc[10] = {2, 3, 3, 4, 0, 4, 0, 1, 1, 2};
                int32_t hr0 = (N >= 8) ? (N / 4) : 0, hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t k = 0; k < 10; ++k) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[k]) % N, (hc0 + dc[k]) % K_live,
                             nonzero_mask(0x7001122334455667ULL ^ ((uint64_t)(k + 1) * 0x9E3779B97F4A7C15ULL)));
                }
            } else if (fault_mode == 15) {
                /* 8-word 4x4 octagon: FAILS v10.2 (rank_GF2=7<8), REPAIRED 8/8 in v10.3 (rank_GF256=8/8)! */
                static const int32_t dr[8] = {0, 0, 1, 1, 2, 2, 3, 3};
                static const int32_t dc[8] = {1, 2, 0, 3, 0, 3, 1, 2};
                int32_t hr0 = (N >= 8) ? (N / 4) : 0, hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t k = 0; k < 8; ++k) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[k]) % N, (hc0 + dc[k]) % K_live,
                             nonzero_mask(0x8001122334455667ULL ^ ((uint64_t)(k + 1) * 0xBF58476D1CE4E5B9ULL)));
                }
            } else if (fault_mode == 16) {
                /* 12-word 4x4 hollow-diagonal (3-per-row/col): FAILS v10.2 (rank_GF2=11<12), REPAIRED 12/12 in v10.3! */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0, hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t dr = 0; dr < 4; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        if (dr == dc) continue;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0x9001122334455667ULL ^ ((uint64_t)(k + 1) * 0x94D049BB133111EBULL)));
                        k++;
                    }
                }
            } else if (fault_mode == 17) {
                /* 16-word (128-byte) solid 4x4 tile wipeout: FAILS v10.2 (rank_GF2=15<16), REPAIRED 16/16 in v10.3! */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0, hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t dr = 0; dr < 4; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xA001122334455667ULL ^ ((uint64_t)(k + 1) * 0x9E3779B97F4A7C15ULL)));
                        k++;
                    }
                }
            } else if (fault_mode == 18) {
                /* 20-word 5x5 hollow-diagonal: rank_GF(2^8)=19 < 20 -> STRICTLY REJECTED (0 silent corruption)! */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0, hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 5; ++dc) {
                        if (dr == dc) continue;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xB001122334455667ULL ^ ((uint64_t)(k + 1) * 0xBF58476D1CE4E5B9ULL)));
                        k++;
                    }
                }
            }
        } else if (fault_mode == 19 && ep >= 7 && ep < 15) {
            /*
             * mixed_5d_block_storm: 8 consecutive bursts (ep=7..14) = 82 corrupted words total:
             *   k=0 (ep=7):  6-word 3D hex cycle
             *   k=1 (ep=8):  8-word 4x4 octagon (FAILS v10.2)
             *   k=2 (ep=9):  10-word 5x5 4D 2-core
             *   k=3 (ep=10): 12-word 4x4 hollow-diag (FAILS v10.2)
             *   k=4 (ep=11): 16-word 4x4 solid tile wipeout (FAILS v10.2)
             *   k=5 (ep=12): 8-word 4x4 octagon (FAILS v10.2)
             *   k=6 (ep=13): 10-word 5x5 4D 2-core
             *   k=7 (ep=14): 12-word 4x4 hollow-diag (FAILS v10.2)
             */
            int32_t k = ep - 7;
            int32_t hr0 = (N / 4 + k * 6) % N;
            int32_t hc0 = (K_live / 4 + k * 5) % K_live;
            if (k == 0) {
                static const int32_t dr[6] = {0, 0, 1, 1, 3, 3};
                static const int32_t dc[6] = {1, 3, 0, 3, 0, 1};
                for (int32_t j = 0; j < 6; ++j)
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[j]) % N, (hc0 + dc[j]) % K_live,
                             nonzero_mask(0xC001000000000001ULL ^ ((uint64_t)(k * 32 + j) * 0x9E3779B97F4A7C15ULL)));
            } else if (k == 1 || k == 5) {
                static const int32_t dr[8] = {0, 0, 1, 1, 2, 2, 3, 3};
                static const int32_t dc[8] = {1, 2, 0, 3, 0, 3, 1, 2};
                for (int32_t j = 0; j < 8; ++j)
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[j]) % N, (hc0 + dc[j]) % K_live,
                             nonzero_mask(0xC002000000000001ULL ^ ((uint64_t)(k * 32 + j) * 0xBF58476D1CE4E5B9ULL)));
            } else if (k == 2 || k == 6) {
                static const int32_t dr[10] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
                static const int32_t dc[10] = {2, 3, 3, 4, 0, 4, 0, 1, 1, 2};
                for (int32_t j = 0; j < 10; ++j)
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[j]) % N, (hc0 + dc[j]) % K_live,
                             nonzero_mask(0xC003000000000001ULL ^ ((uint64_t)(k * 32 + j) * 0x94D049BB133111EBULL)));
            } else if (k == 3 || k == 7) {
                int32_t j = 0;
                for (int32_t dr = 0; dr < 4; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        if (dr == dc) continue;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xC004000000000001ULL ^ ((uint64_t)(k * 32 + j) * 0x9E3779B97F4A7C15ULL)));
                        j++;
                    }
                }
            } else { /* k == 4: 16-word solid 4x4 tile wipeout */
                int32_t j = 0;
                for (int32_t dr = 0; dr < 4; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xC005000000000001ULL ^ ((uint64_t)(k * 32 + j) * 0xBF58476D1CE4E5B9ULL)));
                        j++;
                    }
                }
            }
        }

        /* 3. Scrub (Eager Single-Pass or Lazy-Axis Clean-Fast-Path) */
        epochs_since_scrub++;
        int32_t do_scrub = is_adaptive ? (epochs_since_scrub >= cur_iv || ep == epochs - 1)
                                       : ((ep + 1) % scrub_interval == 0 || ep == epochs - 1);

        if (do_scrub) {
            scrub_count++;
            epochs_since_scrub = 0;
            int32_t cur_scrub_threads = 1;
            if (auto_omp_v2) {
                cur_scrub_threads = (state_bytes >= OMP_SCRUB_MIN_BYTES && n_rblk >= 8 && cur_iv >= 2) ? eff_threads : 1;
            }

            int32_t bad_rows[MAX_BAD], bad_cols[MAX_BAD];
            int32_t bad_r_cnt = 0, bad_c_cnt = 0, bad_d_cnt = 0, bad_a_cnt = 0, bad_rs_cnt = 0, bad_tag_cnt = 0;
            int32_t anomaly_seen = 0;

            if (tier == 0) {
                memset(e_col, 0, (size_t)K_live * sizeof(uint64_t));
                for (int32_t i = 0; i < N; ++i) {
                    const uint64_t * restrict row = state + (size_t)i * (size_t)K_live;
                    uint64_t rp = 0ULL, ws = 0ULL;
                    for (int32_t p = 0; p < K_live; ++p) {
                        uint64_t v = row[p]; rp ^= v; e_col[p] ^= v; ws += v * W[p];
                    }
                    uint64_t syn = rp ^ row_p[i];
                    e_row[i] = syn;
                    if (syn != 0ULL) { if (bad_r_cnt < MAX_BAD) bad_rows[bad_r_cnt] = i; bad_r_cnt++; }
                    uint8_t tb = (ws != row_tag_a[i]) ? 1U : 0U;
                    tag_bad_row[i] = tb; bad_tag_cnt += (int32_t)tb;
                }
                traffic_bytes += state_bytes;
                for (int32_t p = 0; p < K_live; ++p) {
                    e_col[p] ^= col_p[p];
                    if (e_col[p] != 0ULL) { if (bad_c_cnt < MAX_BAD) bad_cols[bad_c_cnt] = p; bad_c_cnt++; }
                }
                anomaly_seen = (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_tag_cnt > 0);
            } else if (use_lazy_scrub) {
                /* LAZY-AXIS CLEAN-FAST-PATH: register-only row_p + 122-bit Dual-M61 MAC */
#ifdef __AVX512IFMA__
                aosoa_pass_clean_fast_avx512(
                    aosoa, N, K_live, n_rblk, n_cblk,
                    KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                    KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
                    scrub_rp, scrub_tag_a, scrub_tag_b, cur_scrub_threads
                );
#else
                aosoa_pass_dual_scalar(
                    aosoa, N, K_live, n_rblk, n_cblk,
                    KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b, NULL,
                    scrub_rp, scrub_tag_a, scrub_tag_b, NULL, NULL, NULL, NULL,
                    NULL, NULL, NULL, K_pad, K_diag_stride, cur_scrub_threads
                );
#endif
                traffic_bytes += state_bytes;
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t syn = scrub_rp[i] ^ row_p[i];
                    e_row[i] = syn;
                    if (syn != 0ULL) { if (bad_r_cnt < MAX_BAD) bad_rows[bad_r_cnt] = i; bad_r_cnt++; }
                    uint8_t tb = (scrub_tag_a[i] != row_tag_a[i] || scrub_tag_b[i] != row_tag_b[i]) ? 1U : 0U;
                    tag_bad_row[i] = tb; bad_tag_cnt += (int32_t)tb;
                }
                if (bad_r_cnt == 0 && bad_tag_cnt == 0) {
                    /* 122-bit cryptographically verified CLEAN FAST EXIT! */
                    lazy_fast_exits++;
                    anomaly_seen = 0;
                } else {
                    /* Rare fault path: reconstruct 5-axis parity syndromes WITHOUT recomputing MACs */
                    lazy_parity_passes++;
#ifdef __AVX512IFMA__
                    aosoa_pass_parity_only_avx512(
                        aosoa, N, K_live, n_rblk, n_cblk, beta_col,
                        e_col_vec_all, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride, e_col, e_diag, e_anti, e_rs_row, cur_scrub_threads
                    );
#else
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        NULL, NULL, NULL, NULL, NULL, NULL, beta_col,
                        NULL, NULL, NULL, e_col, e_diag, e_anti, e_rs_row,
                        tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride, cur_scrub_threads
                    );
#endif
                    traffic_bytes += state_bytes;
                    for (int32_t p = 0; p < K_live; ++p) {
                        e_col[p] ^= col_p[p];
                        if (e_col[p] != 0ULL) { if (bad_c_cnt < MAX_BAD) bad_cols[bad_c_cnt] = p; bad_c_cnt++; }
                    }
                    for (int32_t d = 0; d < K_live; ++d) { e_diag[d] ^= diag_p[d]; if (e_diag[d] != 0ULL) bad_d_cnt++; }
                    for (int32_t a = 0; a < K_live; ++a) { e_anti[a] ^= anti_p[a]; if (e_anti[a] != 0ULL) bad_a_cnt++; }
                    for (int32_t i = 0; i < N; ++i) { e_rs_row[i] ^= rs_row_p[i]; if (e_rs_row[i] != 0ULL) bad_rs_cnt++; }
                    anomaly_seen = 1;
                }
            } else {
                /* Eager single-pass scrub (Tiers 1..6) */
                if (tier == 5) {
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b, beta_col,
                        scrub_rp, scrub_tag_a, scrub_tag_b, e_col, e_diag, e_anti, e_rs_row,
                        tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride, 1
                    );
                } else {
#ifdef __AVX512IFMA__
                    aosoa_pass_dual_avx512(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                        KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b, beta_col,
                        e_col_vec_all, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride,
                        scrub_rp, scrub_tag_a, scrub_tag_b, e_col, e_diag, e_anti, e_rs_row, cur_scrub_threads
                    );
#else
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b, beta_col,
                        scrub_rp, scrub_tag_a, scrub_tag_b, e_col, e_diag, e_anti, e_rs_row,
                        tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride, cur_scrub_threads
                    );
#endif
                }
                traffic_bytes += state_bytes;
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t syn = scrub_rp[i] ^ row_p[i];
                    e_row[i] = syn;
                    if (syn != 0ULL) { if (bad_r_cnt < MAX_BAD) bad_rows[bad_r_cnt] = i; bad_r_cnt++; }
                    uint8_t tb = (scrub_tag_a[i] != row_tag_a[i] || scrub_tag_b[i] != row_tag_b[i]) ? 1U : 0U;
                    tag_bad_row[i] = tb; bad_tag_cnt += (int32_t)tb;
                }
                for (int32_t p = 0; p < K_live; ++p) {
                    e_col[p] ^= col_p[p];
                    if (e_col[p] != 0ULL) { if (bad_c_cnt < MAX_BAD) bad_cols[bad_c_cnt] = p; bad_c_cnt++; }
                }
                if (use_3d_diag) { for (int32_t d = 0; d < K_live; ++d) { e_diag[d] ^= diag_p[d]; if (e_diag[d] != 0ULL) bad_d_cnt++; } }
                if (use_4d_anti) { for (int32_t a = 0; a < K_live; ++a) { e_anti[a] ^= anti_p[a]; if (e_anti[a] != 0ULL) bad_a_cnt++; } }
                if (use_5d_rs) { for (int32_t i = 0; i < N; ++i) { e_rs_row[i] ^= rs_row_p[i]; if (e_rs_row[i] != 0ULL) bad_rs_cnt++; } }
                anomaly_seen = (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_d_cnt > 0 || bad_a_cnt > 0 || bad_rs_cnt > 0 || bad_tag_cnt > 0);
            }

            /* 4. Repair + Atomic Commit-or-Rollback Gate */
            if (!use_peel) {
                if (bad_r_cnt == 1 && bad_c_cnt == 1 && bad_tag_cnt <= 1 && e_row[bad_rows[0]] == e_col[bad_cols[0]]) {
                    int32_t br = bad_rows[0], bc = bad_cols[0];
                    uint64_t bad_val = read_word(state, aosoa, use_aosoa, K_live, n_cblk, br, bc);
                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, br, bc, bad_val ^ e_row[br]);
                    int32_t ok = 0;
                    if (bad_tag_cnt - (int32_t)tag_bad_row[br] == 0) {
                        if (tier == 0) {
                            const uint64_t * restrict row = state + (size_t)br * (size_t)K_live;
                            uint64_t recheck = 0ULL;
                            for (int32_t p = 0; p < K_live; ++p) recheck += row[p] * W[p];
                            ok = (recheck == row_tag_a[br]);
                        } else {
                            uint64_t ra = 0ULL, rb_t = 0ULL;
                            aosoa_row_dual_m61_only_scalar(aosoa, n_cblk, br, KL_a, KH_a, Kpad_a[br], KL_b, KH_b, Kpad_b[br], K_live, &ra, &rb_t);
                            ok = (ra == row_tag_a[br] && rb_t == row_tag_b[br]);
                        }
                    }
                    if (ok) { faults_repaired++; burst_events_repaired++; }
                    else { write_word(state, aosoa, use_aosoa, K_live, n_cblk, br, bc, bad_val); uncorrectable_detected++; }
                } else if (anomaly_seen) {
                    uncorrectable_detected++;
                }
            } else if (anomaly_seen) {
                if (bad_r_cnt > 0 && bad_c_cnt > 0 && bad_r_cnt <= MAX_BAD && bad_c_cnt <= MAX_BAD) {
                    int32_t active_r[MAX_BAD], active_c[MAX_BAD];
                    int32_t rem_r = bad_r_cnt, rem_c = bad_c_cnt;
                    for (int32_t idx = 0; idx < rem_r; ++idx) active_r[idx] = bad_rows[idx];
                    for (int32_t idx = 0; idx < rem_c; ++idx) active_c[idx] = bad_cols[idx];

                    UndoEntry undo_log[MAX_UNDO];
                    int32_t undo_cnt = 0;
                    int32_t used_gf2_this = 0, used_gf256_this = 0;

                    while (rem_r > 0 && rem_c > 0) {
                        int32_t progress = 0;

                        /* Step 1a: Unique Syndrome Match */
                        for (int32_t ri = 0; ri < rem_r; ++ri) {
                            int32_t r = active_r[ri]; uint64_t mr = e_row[r];
                            int32_t cnt_r = 0;
                            for (int32_t ri2 = 0; ri2 < rem_r; ++ri2) if (e_row[active_r[ri2]] == mr) cnt_r++;
                            if (cnt_r != 1) continue;
                            int32_t cnt_c = 0, match_ci = -1;
                            for (int32_t ci = 0; ci < rem_c; ++ci) if (e_col[active_c[ci]] == mr) { cnt_c++; match_ci = ci; }
                            if (cnt_c == 1 && undo_cnt < MAX_UNDO) {
                                int32_t c = active_c[match_ci];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                if (use_3d_diag && e_diag[(r + c) % K_live] != mr) continue;
                                if (use_4d_anti && e_anti[anti_idx(r, c, K_live)] != mr) continue;
                                uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                e_row[r] = 0ULL; e_col[c] = 0ULL;
                                if (use_3d_diag) e_diag[(r + c) % K_live] ^= mr;
                                if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mr;
                                if (use_5d_rs) e_rs_row[r] ^= gf256_mul_u64(mr, beta_col[c]);
                                active_r[ri] = active_r[--rem_r]; active_c[match_ci] = active_c[--rem_c];
                                progress = 1; break;
                            }
                        }
                        if (progress) continue;

                        /* Step 2: Single-Row Burst Collapse */
                        if (rem_r == 1 && rem_c >= 1) {
                            int32_t r = active_r[0]; uint64_t xsum = 0ULL; int32_t any_p = 0;
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                int32_t c = active_c[ci]; xsum ^= e_col[c];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) any_p = 1;
                            }
                            if (!any_p && xsum == e_row[r] && undo_cnt + rem_c <= MAX_UNDO) {
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    int32_t c = active_c[ci]; uint64_t mc = e_col[c];
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mc);
                                    e_col[c] = 0ULL;
                                    if (use_3d_diag) e_diag[(r + c) % K_live] ^= mc;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mc;
                                    if (use_5d_rs) e_rs_row[r] ^= gf256_mul_u64(mc, beta_col[c]);
                                }
                                e_row[r] = 0ULL; rem_r = 0; rem_c = 0; progress = 1; break;
                            }
                        }

                        /* Step 3: Single-Column Burst Collapse */
                        if (rem_c == 1 && rem_r >= 1) {
                            int32_t c = active_c[0]; uint64_t xsum = 0ULL; int32_t any_p = 0;
                            for (int32_t ri = 0; ri < rem_r; ++ri) {
                                int32_t r = active_r[ri]; xsum ^= e_row[r];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) any_p = 1;
                            }
                            if (!any_p && xsum == e_col[c] && undo_cnt + rem_r <= MAX_UNDO) {
                                for (int32_t ri = 0; ri < rem_r; ++ri) {
                                    int32_t r = active_r[ri]; uint64_t mr = e_row[r];
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                    e_row[r] = 0ULL;
                                    if (use_3d_diag) e_diag[(r + c) % K_live] ^= mr;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mr;
                                    if (use_5d_rs) e_rs_row[r] ^= gf256_mul_u64(mr, beta_col[c]);
                                }
                                e_col[c] = 0ULL; rem_r = 0; rem_c = 0; progress = 1; break;
                            }
                        }

                        /* Step 4a: 3D Main-Diagonal Peel */
                        if (!progress && use_3d_diag && undo_cnt < MAX_UNDO) {
                            for (int32_t ri = 0; ri < rem_r && !progress; ++ri) {
                                int32_t r = active_r[ri];
                                for (int32_t ci = 0; ci < rem_c && !progress; ++ci) {
                                    int32_t c = active_c[ci];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    int32_t d = (r + c) % K_live; uint64_t md = e_diag[d];
                                    if (md == 0ULL) continue;
                                    int32_t d_cnt = 0;
                                    for (int32_t ri2 = 0; ri2 < rem_r && d_cnt <= 1; ++ri2)
                                        for (int32_t ci2 = 0; ci2 < rem_c && d_cnt <= 1; ++ci2)
                                            if ((active_r[ri2] + active_c[ci2]) % K_live == d &&
                                                !is_already_peeled(undo_log, undo_cnt, active_r[ri2], active_c[ci2])) d_cnt++;
                                    if (d_cnt == 1) {
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ md);
                                        e_row[r] ^= md; e_col[c] ^= md; e_diag[d] = 0ULL;
                                        if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= md;
                                        if (use_5d_rs) e_rs_row[r] ^= gf256_mul_u64(md, beta_col[c]);
                                        if (e_row[r] == 0ULL) active_r[ri] = active_r[--rem_r];
                                        if (e_col[c] == 0ULL) active_c[ci] = active_c[--rem_c];
                                        progress = 1;
                                    }
                                }
                            }
                        }
                        if (progress) continue;

                        /* Step 4b: 4D Anti-Diagonal Peel */
                        if (!progress && use_4d_anti && undo_cnt < MAX_UNDO) {
                            for (int32_t ri = 0; ri < rem_r && !progress; ++ri) {
                                int32_t r = active_r[ri];
                                for (int32_t ci = 0; ci < rem_c && !progress; ++ci) {
                                    int32_t c = active_c[ci];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    int32_t a = anti_idx(r, c, K_live); uint64_t ma = e_anti[a];
                                    if (ma == 0ULL) continue;
                                    int32_t a_cnt = 0;
                                    for (int32_t ri2 = 0; ri2 < rem_r && a_cnt <= 1; ++ri2)
                                        for (int32_t ci2 = 0; ci2 < rem_c && a_cnt <= 1; ++ci2)
                                            if (anti_idx(active_r[ri2], active_c[ci2], K_live) == a &&
                                                !is_already_peeled(undo_log, undo_cnt, active_r[ri2], active_c[ci2])) a_cnt++;
                                    if (a_cnt == 1) {
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ ma);
                                        e_row[r] ^= ma; e_col[c] ^= ma;
                                        e_diag[(r + c) % K_live] ^= ma; e_anti[a] = 0ULL;
                                        if (use_5d_rs) e_rs_row[r] ^= gf256_mul_u64(ma, beta_col[c]);
                                        if (e_row[r] == 0ULL) active_r[ri] = active_r[--rem_r];
                                        if (e_col[c] == 0ULL) active_c[ci] = active_c[--rem_c];
                                        progress = 1;
                                    }
                                }
                            }
                        }
                        if (progress) continue;

                        /* Step 1b: 2D fallback unique syndrome match */
                        if (use_3d_diag) {
                            for (int32_t ri = 0; ri < rem_r; ++ri) {
                                int32_t r = active_r[ri]; uint64_t mr = e_row[r];
                                int32_t cnt_r = 0;
                                for (int32_t ri2 = 0; ri2 < rem_r; ++ri2) if (e_row[active_r[ri2]] == mr) cnt_r++;
                                if (cnt_r != 1) continue;
                                int32_t cnt_c = 0, match_ci = -1;
                                for (int32_t ci = 0; ci < rem_c; ++ci) if (e_col[active_c[ci]] == mr) { cnt_c++; match_ci = ci; }
                                if (cnt_c == 1 && undo_cnt < MAX_UNDO) {
                                    int32_t c = active_c[match_ci];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                    e_row[r] = 0ULL; e_col[c] = 0ULL;
                                    e_diag[(r + c) % K_live] ^= mr;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mr;
                                    if (use_5d_rs) e_rs_row[r] ^= gf256_mul_u64(mr, beta_col[c]);
                                    active_r[ri] = active_r[--rem_r]; active_c[match_ci] = active_c[--rem_c];
                                    progress = 1; break;
                                }
                            }
                        }
                        if (!progress) break;
                    }

                    /* Step 5a: Bounded 64-Bit-Parallel GF(2) Solver (4 axes) */
                    if (use_4d_anti && rem_r > 0 && rem_c > 0) {
                        int32_t cand_r[MAX_GF_VARS], cand_c[MAX_GF_VARS], V = 0, too_many = 0;
                        for (int32_t ri = 0; ri < rem_r && !too_many; ++ri) {
                            int32_t r = active_r[ri];
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                int32_t c = active_c[ci];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                if (e_diag[(r + c) % K_live] != 0ULL && e_anti[anti_idx(r, c, K_live)] != 0ULL) {
                                    if (V < MAX_GF_VARS) { cand_r[V] = r; cand_c[V] = c; V++; }
                                    else { too_many = 1; break; }
                                }
                            }
                        }

                        if (!too_many && V >= 1 && V <= MAX_GF_VARS) {
                            uint32_t row_mask[MAX_GF_EQ];
                            uint64_t rhs[MAX_GF_EQ];
                            int32_t n_eq = 0;
                            for (int32_t ri = 0; ri < rem_r && n_eq < MAX_GF_EQ; ++ri) {
                                int32_t r = active_r[ri]; uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) if (cand_r[j] == r) mask |= (1U << j);
                                row_mask[n_eq] = mask; rhs[n_eq] = e_row[r]; n_eq++;
                            }
                            for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF_EQ; ++ci) {
                                int32_t c = active_c[ci]; uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) if (cand_c[j] == c) mask |= (1U << j);
                                row_mask[n_eq] = mask; rhs[n_eq] = e_col[c]; n_eq++;
                            }
                            int32_t uniq_d[MAX_GF_VARS], n_ud = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t d = (cand_r[j] + cand_c[j]) % K_live, seen = 0;
                                for (int32_t u = 0; u < n_ud; ++u) if (uniq_d[u] == d) { seen = 1; break; }
                                if (!seen) uniq_d[n_ud++] = d;
                            }
                            for (int32_t u = 0; u < n_ud && n_eq < MAX_GF_EQ; ++u) {
                                int32_t d = uniq_d[u]; uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) if ((cand_r[j] + cand_c[j]) % K_live == d) mask |= (1U << j);
                                row_mask[n_eq] = mask; rhs[n_eq] = e_diag[d]; n_eq++;
                            }
                            int32_t uniq_a[MAX_GF_VARS], n_ua = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t a = anti_idx(cand_r[j], cand_c[j], K_live), seen = 0;
                                for (int32_t u = 0; u < n_ua; ++u) if (uniq_a[u] == a) { seen = 1; break; }
                                if (!seen) uniq_a[n_ua++] = a;
                            }
                            for (int32_t u = 0; u < n_ua && n_eq < MAX_GF_EQ; ++u) {
                                int32_t a = uniq_a[u]; uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) if (anti_idx(cand_r[j], cand_c[j], K_live) == a) mask |= (1U << j);
                                row_mask[n_eq] = mask; rhs[n_eq] = e_anti[a]; n_eq++;
                            }

                            int32_t rank = 0;
                            for (int32_t col = 0; col < V; ++col) {
                                uint32_t bit = 1U << col; int32_t piv = -1;
                                for (int32_t e = rank; e < n_eq; ++e) if (row_mask[e] & bit) { piv = e; break; }
                                if (piv < 0) continue;
                                if (piv != rank) {
                                    uint32_t tm = row_mask[rank]; row_mask[rank] = row_mask[piv]; row_mask[piv] = tm;
                                    uint64_t tr = rhs[rank]; rhs[rank] = rhs[piv]; rhs[piv] = tr;
                                }
                                for (int32_t e = 0; e < n_eq; ++e) {
                                    if (e != rank && (row_mask[e] & bit)) { row_mask[e] ^= row_mask[rank]; rhs[e] ^= rhs[rank]; }
                                }
                                rank++;
                            }
                            int32_t consistent = (rank == V);
                            if (consistent) {
                                for (int32_t e = rank; e < n_eq; ++e) if (row_mask[e] != 0U || rhs[e] != 0ULL) { consistent = 0; break; }
                            }
                            if (consistent) {
                                int32_t nz_cnt = 0;
                                for (int32_t j = 0; j < V; ++j) if (rhs[j] != 0ULL) nz_cnt++;
                                if (nz_cnt > 0 && undo_cnt + nz_cnt <= MAX_UNDO) {
                                    for (int32_t j = 0; j < V; ++j) {
                                        uint64_t xj = rhs[j]; if (xj == 0ULL) continue;
                                        int32_t r = cand_r[j], c = cand_c[j];
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ xj);
                                        e_row[r] ^= xj; e_col[c] ^= xj;
                                        e_diag[(r + c) % K_live] ^= xj;
                                        e_anti[anti_idx(r, c, K_live)] ^= xj;
                                        if (use_5d_rs) e_rs_row[r] ^= gf256_mul_u64(xj, beta_col[c]);
                                    }
                                    int32_t nr = 0, nc = 0;
                                    for (int32_t ri = 0; ri < rem_r; ++ri) if (e_row[active_r[ri]] != 0ULL) active_r[nr++] = active_r[ri];
                                    for (int32_t ci = 0; ci < rem_c; ++ci) if (e_col[active_c[ci]] != 0ULL) active_c[nc++] = active_c[ci];
                                    rem_r = nr; rem_c = nc;
                                    used_gf2_this = 1;
                                }
                            }
                        }
                    }

                    /* Step 5b (NEW in v10.3!): Bounded 8-Byte-Parallel GF(2^8) Gauss-Jordan Solver (5 axes!) */
                    if (use_5d_rs && rem_r > 0 && rem_c > 0) {
                        int32_t cand_r[MAX_GF_VARS], cand_c[MAX_GF_VARS], V = 0, too_many = 0;
                        for (int32_t ri = 0; ri < rem_r && !too_many; ++ri) {
                            int32_t r = active_r[ri];
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                int32_t c = active_c[ci];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                if (e_diag[(r + c) % K_live] != 0ULL && e_anti[anti_idx(r, c, K_live)] != 0ULL) {
                                    if (V < MAX_GF_VARS) { cand_r[V] = r; cand_c[V] = c; V++; }
                                    else { too_many = 1; break; }
                                }
                            }
                        }

                        if (!too_many && V >= 1 && V <= MAX_GF_VARS) {
                            uint8_t A[MAX_GF_EQ][MAX_GF_VARS];
                            uint64_t B[MAX_GF_EQ];
                            int32_t n_eq = 0;

                            /* Row XOR equations (coeff 1) */
                            for (int32_t ri = 0; ri < rem_r && n_eq < MAX_GF_EQ; ++ri) {
                                int32_t r = active_r[ri];
                                for (int32_t j = 0; j < V; ++j) A[n_eq][j] = (cand_r[j] == r) ? 1U : 0U;
                                B[n_eq] = e_row[r]; n_eq++;
                            }
                            /* Col XOR equations (coeff 1) */
                            for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF_EQ; ++ci) {
                                int32_t c = active_c[ci];
                                for (int32_t j = 0; j < V; ++j) A[n_eq][j] = (cand_c[j] == c) ? 1U : 0U;
                                B[n_eq] = e_col[c]; n_eq++;
                            }
                            /* Diag XOR equations (coeff 1) */
                            int32_t uniq_d[MAX_GF_VARS], n_ud = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t d = (cand_r[j] + cand_c[j]) % K_live, seen = 0;
                                for (int32_t u = 0; u < n_ud; ++u) if (uniq_d[u] == d) { seen = 1; break; }
                                if (!seen) uniq_d[n_ud++] = d;
                            }
                            for (int32_t u = 0; u < n_ud && n_eq < MAX_GF_EQ; ++u) {
                                int32_t d = uniq_d[u];
                                for (int32_t j = 0; j < V; ++j) A[n_eq][j] = ((cand_r[j] + cand_c[j]) % K_live == d) ? 1U : 0U;
                                B[n_eq] = e_diag[d]; n_eq++;
                            }
                            /* Anti-Diag XOR equations (coeff 1) */
                            int32_t uniq_a[MAX_GF_VARS], n_ua = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t a = anti_idx(cand_r[j], cand_c[j], K_live), seen = 0;
                                for (int32_t u = 0; u < n_ua; ++u) if (uniq_a[u] == a) { seen = 1; break; }
                                if (!seen) uniq_a[n_ua++] = a;
                            }
                            for (int32_t u = 0; u < n_ua && n_eq < MAX_GF_EQ; ++u) {
                                int32_t a = uniq_a[u];
                                for (int32_t j = 0; j < V; ++j) A[n_eq][j] = (anti_idx(cand_r[j], cand_c[j], K_live) == a) ? 1U : 0U;
                                B[n_eq] = e_anti[a]; n_eq++;
                            }
                            /* 5th Axis: RS-GF(2^8) Weighted Row equations (coeff beta_col[c]) */
                            for (int32_t ri = 0; ri < rem_r && n_eq < MAX_GF_EQ; ++ri) {
                                int32_t r = active_r[ri];
                                for (int32_t j = 0; j < V; ++j) A[n_eq][j] = (cand_r[j] == r) ? beta_col[cand_c[j]] : 0U;
                                B[n_eq] = e_rs_row[r]; n_eq++;
                            }

                            /* Exact Gauss-Jordan over GF(2^8) across all 8 bytes in parallel */
                            int32_t rank = 0;
                            for (int32_t col = 0; col < V; ++col) {
                                int32_t piv = -1;
                                for (int32_t e = rank; e < n_eq; ++e) if (A[e][col] != 0U) { piv = e; break; }
                                if (piv < 0) continue;
                                if (piv != rank) {
                                    for (int32_t j = col; j < V; ++j) {
                                        uint8_t tmp = A[rank][j]; A[rank][j] = A[piv][j]; A[piv][j] = tmp;
                                    }
                                    uint64_t tb = B[rank]; B[rank] = B[piv]; B[piv] = tb;
                                }
                                uint8_t inv_p = gf256_inv(A[rank][col]);
                                if (inv_p != 1U) {
                                    for (int32_t j = col; j < V; ++j) A[rank][j] = gf256_mul(A[rank][j], inv_p);
                                    B[rank] = gf256_mul_u64(B[rank], inv_p);
                                }
                                for (int32_t e = 0; e < n_eq; ++e) {
                                    if (e != rank && A[e][col] != 0U) {
                                        uint8_t f = A[e][col];
                                        for (int32_t j = col; j < V; ++j) A[e][j] ^= gf256_mul(f, A[rank][j]);
                                        B[e] ^= gf256_mul_u64(B[rank], f);
                                    }
                                }
                                rank++;
                            }

                            int32_t consistent = (rank == V);
                            if (consistent) {
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (B[e] != 0ULL) { consistent = 0; break; }
                                    for (int32_t j = 0; j < V; ++j) if (A[e][j] != 0U) { consistent = 0; break; }
                                    if (!consistent) break;
                                }
                            }

                            if (consistent) {
                                int32_t nz_cnt = 0;
                                for (int32_t j = 0; j < V; ++j) if (B[j] != 0ULL) nz_cnt++;
                                if (nz_cnt > 0 && undo_cnt + nz_cnt <= MAX_UNDO) {
                                    for (int32_t j = 0; j < V; ++j) {
                                        uint64_t xj = B[j]; if (xj == 0ULL) continue;
                                        int32_t r = cand_r[j], c = cand_c[j];
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ xj);
                                        e_row[r] ^= xj; e_col[c] ^= xj;
                                        e_diag[(r + c) % K_live] ^= xj;
                                        e_anti[anti_idx(r, c, K_live)] ^= xj;
                                        e_rs_row[r] ^= gf256_mul_u64(xj, beta_col[c]);
                                    }
                                    int32_t nr = 0, nc = 0;
                                    for (int32_t ri = 0; ri < rem_r; ++ri) if (e_row[active_r[ri]] != 0ULL) active_r[nr++] = active_r[ri];
                                    for (int32_t ci = 0; ci < rem_c; ++ci) if (e_col[active_c[ci]] != 0ULL) active_c[nc++] = active_c[ci];
                                    rem_r = nr; rem_c = nc;
                                    used_gf256_this = 1;
                                }
                            }
                        }
                    }

                    /* Verify ALL 5 syndrome axes are 100% zero */
                    int32_t axes_all_zero = (rem_r == 0 && rem_c == 0);
                    if (axes_all_zero && use_3d_diag) {
                        for (int32_t d = 0; d < K_live; ++d) if (e_diag[d] != 0ULL) { axes_all_zero = 0; break; }
                    }
                    if (axes_all_zero && use_4d_anti) {
                        for (int32_t a = 0; a < K_live; ++a) if (e_anti[a] != 0ULL) { axes_all_zero = 0; break; }
                    }
                    if (axes_all_zero && use_5d_rs) {
                        for (int32_t i = 0; i < N; ++i) if (e_rs_row[i] != 0ULL) { axes_all_zero = 0; break; }
                    }

                    /* 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate */
                    int32_t commit_ok = 0;
                    if (axes_all_zero && undo_cnt > 0) {
                        int32_t uniq_rows[MAX_UNDO], n_uniq = 0;
                        for (int32_t u = 0; u < undo_cnt; ++u) {
                            int32_t r = undo_log[u].r, seen = 0;
                            for (int32_t q = 0; q < n_uniq; ++q) if (uniq_rows[q] == r) { seen = 1; break; }
                            if (!seen) uniq_rows[n_uniq++] = r;
                        }
                        int32_t touched_bad = 0;
                        for (int32_t q = 0; q < n_uniq; ++q) touched_bad += (int32_t)tag_bad_row[uniq_rows[q]];
                        if (bad_tag_cnt - touched_bad == 0) {
                            commit_ok = 1;
                            for (int32_t q = 0; q < n_uniq; ++q) {
                                int32_t r = uniq_rows[q];
                                uint64_t ra = 0ULL, rb_t = 0ULL;
                                aosoa_row_dual_m61_only_scalar(aosoa, n_cblk, r, KL_a, KH_a, Kpad_a[r], KL_b, KH_b, Kpad_b[r], K_live, &ra, &rb_t);
                                if (ra != row_tag_a[r] || rb_t != row_tag_b[r]) { commit_ok = 0; break; }
                            }
                        }
                    }

                    if (commit_ok) {
                        faults_repaired += undo_cnt;
                        burst_events_repaired++;
                        if (used_gf2_this) gf2_solves++;
                        if (used_gf256_this) gf256_solves++;
                    } else {
                        for (int32_t u = undo_cnt - 1; u >= 0; --u) {
                            write_word(state, aosoa, use_aosoa, K_live, n_cblk, undo_log[u].r, undo_log[u].c, undo_log[u].old_val);
                        }
                        uncorrectable_detected++;
                    }
                } else {
                    uncorrectable_detected++;
                }
            }

            if (is_adaptive) {
                if (anomaly_seen) { cur_iv = 1; clean_streak = 0; }
                else { clean_streak++; if (cur_iv == 1 && clean_streak >= 8) cur_iv = 8; }
            }
        }
    }

    double elapsed_us = now_us() - t0;

    uint64_t h = 0xCBF29CE484222325ULL;
    for (int32_t i = 0; i < N; ++i) {
        if (use_aosoa) {
            size_t rb = (size_t)(i >> 3), r = (size_t)(i & 7);
            const uint64_t *rb_ptr = aosoa + rb * (size_t)n_cblk * 64ULL + r;
            for (int32_t p = 0; p < K_live; ++p) {
                size_t cb = (size_t)(p >> 3), c = (size_t)(p & 7);
                h = splitmix64(h ^ rb_ptr[cb * 64ULL + c * 8ULL]);
            }
        } else {
            const uint64_t *row = state + (size_t)i * (size_t)K_live;
            for (int32_t p = 0; p < K_live; ++p) h = splitmix64(h ^ row[p]);
        }
    }

    out->elapsed_us = elapsed_us;
    out->output_digest = h;
    out->ecc_meta_bytes = ecc_meta_bytes;
    out->traffic_bytes = traffic_bytes;
    out->faults_repaired = faults_repaired;
    out->burst_events_repaired = burst_events_repaired;
    out->uncorrectable_detected = uncorrectable_detected;
    out->gf2_solves = gf2_solves;
    out->gf256_solves = gf256_solves;
    out->lazy_fast_exits = lazy_fast_exits;
    out->lazy_parity_passes = lazy_parity_passes;
    out->scrub_count = scrub_count;
    out->rekey_count = rekey_count;
    out->avx512_ifma_used = avx512_used;
    out->gfni_used = gfni_used;
    out->aosoa_used = use_aosoa;
    out->rekey_used = use_rekey;
    out->peel_used = use_peel;
    out->diag_3d_used = use_3d_diag;
    out->anti_4d_used = use_4d_anti;
    out->rs_5d_used = use_5d_rs;
    out->lazy_scrub_used = use_lazy_scrub;
    out->auto_omp_v2_used = auto_omp_v2;
    out->threads_used = threads_used;
    out->auth_bits = is_dual ? 122 : 64;

    free(state); free(aosoa); free(row_p); free(row_tag_a); free(row_tag_b);
    free(col_p); free(diag_p); free(anti_p); free(rs_row_p);
    free(e_row); free(e_col); free(e_diag); free(e_anti); free(e_rs_row);
    free(tag_bad_row); free(beta_col);
    free(scrub_rp); free(scrub_tag_a); free(scrub_tag_b); free(W);
    free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
    free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
    free(stale_row); free(tl_dirty_acc); free(tl_col_xor_scalar);
    free(tl_diag_xor_buf); free(tl_anti_xor_buf); free(e_col_vec_all);
    return 0;
}
