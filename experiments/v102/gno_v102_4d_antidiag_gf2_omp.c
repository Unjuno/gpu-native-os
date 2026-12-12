/*
 * GPU-Native OS v10.2 (GNO-V102-AOSOA-4D-ANTIDIAG-GF2-AUTO-OMP-V2-122BIT)
 * 4D Anti-Diagonal Peeling + Bounded 64-Bit-Parallel GF(2) Gaussian Elimination ECC Solver
 * & Contention-Aware Adaptive OpenMP Dispatch (AUTO-OMP-v2) on 8x8 Tiled-AoSoA
 * with AVX-512 IFMA Dual F_{2^61-1}^2 122-Bit MAC, O(N) Zero-State-Read Epoch Re-Keying,
 * and Reactive Adaptive_S8_S1 Scrubbing.
 *
 * Three First-Principles Breakthroughs over v10.1:
 *   1. 4D Anti-Diagonal Parity (anti_p[K_live]):
 *      - Maps cell (i, p) to anti-diagonal index a = ((p - i) % K_live + K_live) % K_live.
 *      - Metadata footprint: (3*N + 3*K_live) * 8 B (+K_live * 8 B over v10.1:
 *        +1 KB at 64 KB, +8 KB at 4 MB / 16 MB).
 *      - Single-pass AVX-512 IFMA AoSoA init/scrub computes row_p, col_p, diag_p, anti_p,
 *        and dual 61-bit MAC tags in the exact same pass over aosoa using
 *        _mm512_permutexvar_epi64(v_rev_idx, v) into a (K_live + 8)-padded thread-local
 *        e_anti buffer + single post-loop 8-slot tail fold.
 *   2. 4D Peeling + Step 5 Bounded 64-Bit-Parallel GF(2) Gaussian Elimination Fallback:
 *      - Step 4b (4D anti-diagonal peel) breaks the 3D hexagonal 6-word cycle that stalls v10.1.
 *      - Step 5 (bounded V <= 24 exact GF(2) Gauss-Jordan over uint32_t masks + uint64_t RHS)
 *        solves full-rank 4D hypergraph 2-cores (e.g., 10-word 5x5 full-rank 4D 2-core where
 *        every row/col/diag/anti has degree >= 2) while strictly rejecting rank-deficient
 *        nullspaces (e.g., 8-word 4x4 octagonal kernel with rank 7 < 8) with 0 silent corruption.
 *   3. Contention-Aware AUTO-OMP-v2:
 *      - At state_bytes < 8 MB (64 KB, 4 MB): scrub_threads = 1.
 *      - At state_bytes >= 8 MB (16 MB+): scrub_threads = eff_threads ONLY when cur_iv >= 2;
 *        drops to 1T when cur_iv == 1 (continuous-scrub s1/storm regime) to eliminate 2-vCPU
 *        KVM memory-controller contention observed in v10.1.
 *
 * Compiles cleanly with:
 *   gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC \
 *       experiments/v102/gno_v102_4d_antidiag_gf2_omp.c -o experiments/v102/libgno_v102.so
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __AVX512IFMA__
#include <immintrin.h>
#endif

#define MAX_BAD 64
#define MAX_UNDO (MAX_BAD * 2)
#define MAX_GF2_VARS 24
#define MAX_GF2_EQ 192

#define OMP_SCRUB_MIN_BYTES (8ULL * 1024ULL * 1024ULL)
#define OMP_DIRTY_MIN_BYTES (2ULL * 1024ULL * 1024ULL)

static const uint64_t MERSENNE61 = (1ULL << 61) - 1ULL;
static const uint64_t MASK52 = (1ULL << 52) - 1ULL;
static const uint64_t KEY_B_XOR0 = 0x55AA55AA55AA55AAULL;
static const uint64_t KEY_B_XOR1 = 0xAA55AA55AA55AA55ULL;

typedef struct {
    double elapsed_us;
    uint64_t output_digest;
    uint64_t ecc_meta_bytes;
    uint64_t traffic_bytes;
    int32_t faults_repaired;
    int32_t burst_events_repaired;
    int32_t uncorrectable_detected;
    int32_t gf2_solves;
    int32_t scrub_count;
    int32_t rekey_count;
    int32_t avx512_ifma_used;
    int32_t aosoa_used;
    int32_t rekey_used;
    int32_t peel_used;
    int32_t diag_3d_used;
    int32_t anti_4d_used;
    int32_t auto_omp_v2_used;
    int32_t threads_used;
    int32_t auth_bits;
} AntiDiagGF2Result;

typedef struct {
    int32_t r;
    int32_t c;
    uint64_t old_val;
} UndoEntry;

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
    return (m == 0ULL) ? 0xA5A5F00D12345678ULL : m;
}

static inline int32_t anti_idx(int32_t i, int32_t p, int32_t K_live) {
    int32_t a = (p - i) % K_live;
    return (a < 0) ? (a + K_live) : a;
}

static inline uint64_t mod_m61_u128(__uint128_t x) {
    uint64_t lo = (uint64_t)(x & MERSENNE61);
    uint64_t hi = (uint64_t)(x >> 61);
    uint64_t s = lo + hi;
    s = (s & MERSENNE61) + (s >> 61);
    return (s >= MERSENNE61) ? (s - MERSENNE61) : s;
}

static inline uint64_t add_m61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= MERSENNE61) ? (s - MERSENNE61) : s;
}

static inline uint64_t sub_m61(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + MERSENNE61 - b);
}

static inline uint64_t word_contrib_m61(uint64_t v, uint64_t kl, uint64_t kh) {
    uint64_t lo = v & 0xFFFFFFFFULL;
    uint64_t hi = v >> 32;
    __uint128_t acc = (__uint128_t)lo * (__uint128_t)kl + (__uint128_t)hi * (__uint128_t)kh;
    return mod_m61_u128(acc);
}

static inline uint64_t epoch_pad_m61(uint64_t k1, int32_t ep, int32_t i) {
    uint64_t pad = splitmix64(k1 ^ ((uint64_t)(ep + 1) << 32) ^ (uint64_t)(i + 1)) & MERSENNE61;
    return (pad >= MERSENNE61) ? 0ULL : pad;
}

static inline size_t aosoa_index(int32_t i, int32_t p, int32_t n_cblk) {
    size_t rb = (size_t)(i >> 3);
    size_t r = (size_t)(i & 7);
    size_t cb = (size_t)(p >> 3);
    size_t c = (size_t)(p & 7);
    return (((rb * (size_t)n_cblk + cb) * 8ULL + c) * 8ULL) + r;
}

static inline size_t round_up_64(size_t bytes) {
    return ((bytes + 63ULL) / 64ULL) * 64ULL;
}

static inline int32_t is_already_peeled(const UndoEntry *undo_log, int32_t undo_cnt, int32_t r, int32_t c) {
    for (int32_t u = 0; u < undo_cnt; ++u) {
        if (undo_log[u].r == r && undo_log[u].c == c) return 1;
    }
    return 0;
}

static void derive_m61_keys(
    uint64_t k0,
    uint64_t k1,
    int32_t N,
    int32_t K_live,
    uint64_t *KL,
    uint64_t *KH,
    uint64_t *Kpad,
    uint64_t *KL0,
    uint64_t *KL1,
    uint64_t *KH0,
    uint64_t *KH1
) {
    for (int32_t p = 0; p < K_live; ++p) {
        uint64_t kl = splitmix64(k0 ^ ((uint64_t)p * 2ULL + 1ULL)) & MERSENNE61;
        uint64_t kh = splitmix64(k0 ^ ((uint64_t)p * 2ULL + 2ULL)) & MERSENNE61;
        KL[p] = (kl == 0ULL || kl == MERSENNE61) ? 1ULL : kl;
        KH[p] = (kh == 0ULL || kh == MERSENNE61) ? 3ULL : kh;
        if (KL0) {
            KL0[p] = KL[p] & MASK52;
            KL1[p] = KL[p] >> 52;
            KH0[p] = KH[p] & MASK52;
            KH1[p] = KH[p] >> 52;
        }
    }
    for (int32_t i = 0; i < N; ++i) {
        uint64_t pad = splitmix64(k1 ^ (uint64_t)(i + 1)) & MERSENNE61;
        Kpad[i] = (pad >= MERSENNE61) ? 0ULL : pad;
    }
}

/* ======================== Scalar Helpers ======================== */

static inline uint64_t aosoa_row_m61_only_scalar(
    const uint64_t * restrict aosoa,
    int32_t n_cblk,
    int32_t row_idx,
    const uint64_t * restrict KL,
    const uint64_t * restrict KH,
    uint64_t kpad,
    int32_t K_live
) {
    size_t rb = (size_t)(row_idx >> 3);
    size_t r = (size_t)(row_idx & 7);
    size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
    __uint128_t acc = (__uint128_t)kpad;
    for (int32_t p = 0; p < K_live; ++p) {
        size_t cb = (size_t)(p >> 3);
        size_t c = (size_t)(p & 7);
        uint64_t v = aosoa[rb_base + cb * 64ULL + c * 8ULL];
        acc += (__uint128_t)(v & 0xFFFFFFFFULL) * (__uint128_t)KL[p] +
               (__uint128_t)(v >> 32) * (__uint128_t)KH[p];
        if ((p & 63) == 63) acc = mod_m61_u128(acc);
    }
    return mod_m61_u128(acc);
}

static inline void aosoa_row_dual_m61_only_scalar(
    const uint64_t * restrict aosoa,
    int32_t n_cblk,
    int32_t row_idx,
    const uint64_t * restrict KL_a,
    const uint64_t * restrict KH_a,
    uint64_t kpad_a,
    const uint64_t * restrict KL_b,
    const uint64_t * restrict KH_b,
    uint64_t kpad_b,
    int32_t K_live,
    uint64_t *out_tag_a,
    uint64_t *out_tag_b
) {
    size_t rb = (size_t)(row_idx >> 3);
    size_t r = (size_t)(row_idx & 7);
    size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
    __uint128_t acc_a = (__uint128_t)kpad_a;
    __uint128_t acc_b = (__uint128_t)kpad_b;
    for (int32_t p = 0; p < K_live; ++p) {
        size_t cb = (size_t)(p >> 3);
        size_t c = (size_t)(p & 7);
        uint64_t v = aosoa[rb_base + cb * 64ULL + c * 8ULL];
        uint64_t lo = v & 0xFFFFFFFFULL;
        uint64_t hi = v >> 32;
        acc_a += (__uint128_t)lo * (__uint128_t)KL_a[p] + (__uint128_t)hi * (__uint128_t)KH_a[p];
        acc_b += (__uint128_t)lo * (__uint128_t)KL_b[p] + (__uint128_t)hi * (__uint128_t)KH_b[p];
        if ((p & 63) == 63) {
            acc_a = mod_m61_u128(acc_a);
            acc_b = mod_m61_u128(acc_b);
        }
    }
    *out_tag_a = mod_m61_u128(acc_a);
    *out_tag_b = mod_m61_u128(acc_b);
}

static inline void fold_padded_parity_tail(uint64_t * restrict buf, int32_t K_live) {
    if (K_live >= 8) {
        for (int32_t k = 0; k < 8; ++k) {
            buf[k] ^= buf[K_live + k];
            buf[K_live + k] = 0ULL;
        }
    } else {
        for (int32_t k = 0; k < 8; ++k) {
            buf[k % K_live] ^= buf[K_live + k];
            buf[K_live + k] = 0ULL;
        }
    }
}

static void aosoa_pass_dual_scalar(
    const uint64_t * restrict aosoa,
    int32_t N,
    int32_t K_live,
    int32_t n_rblk,
    int32_t n_cblk,
    const uint64_t * restrict KL_a,
    const uint64_t * restrict KH_a,
    const uint64_t * restrict Kpad_a,
    const uint64_t * restrict KL_b,
    const uint64_t * restrict KH_b,
    const uint64_t * restrict Kpad_b,
    uint64_t * restrict out_rp,
    uint64_t * restrict out_tag_a,
    uint64_t * restrict out_tag_b,
    uint64_t * restrict out_col_xor,
    uint64_t * restrict out_diag_xor,
    uint64_t * restrict out_anti_xor,
    uint64_t * restrict tl_col_xor_buf,
    uint64_t * restrict tl_diag_xor_buf,
    uint64_t * restrict tl_anti_xor_buf,
    int32_t K_pad,
    int32_t K_diag_stride,
    int32_t eff_threads
) {
    const int32_t do_diag = (out_diag_xor != NULL);
    const int32_t do_anti = (out_anti_xor != NULL);

    if (eff_threads <= 1 || n_rblk < 8) {
        memset(out_col_xor, 0, (size_t)K_live * sizeof(uint64_t));
        if (do_diag) memset(out_diag_xor, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        if (do_anti) memset(out_anti_xor, 0, (size_t)(K_live + 8) * sizeof(uint64_t));

        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;

            uint64_t rp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            __uint128_t acc_a[8];
            __uint128_t acc_b[8];
            for (int32_t r = 0; r < r_lim; ++r) {
                acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
                acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
            }

            for (int32_t cb = 0; cb < n_cblk; ++cb) {
                const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
                int32_t p_base = cb * 8;
                int32_t c_lim = K_live - p_base;
                if (c_lim > 8) c_lim = 8;
                for (int32_t c = 0; c < c_lim; ++c) {
                    int32_t p = p_base + c;
                    const uint64_t *col8 = tile + (size_t)c * 8ULL;
                    uint64_t kla = KL_a[p], kha = KH_a[p];
                    uint64_t klb = KL_b[p], khb = KH_b[p];
                    uint64_t cx = out_col_xor[p];
                    int32_t d = d_row + p;
                    if (d >= K_live) d -= K_live;
                    int32_t a_lo = a_row + p;
                    if (a_lo >= K_live) a_lo -= K_live;

                    if (do_diag && do_anti) {
                        for (int32_t r = 0; r < r_lim; ++r) {
                            uint64_t v = col8[r];
                            rp[r] ^= v;
                            cx ^= v;
                            out_diag_xor[d + r] ^= v;
                            out_anti_xor[a_lo + (7 - r)] ^= v;
                            uint64_t lo = v & 0xFFFFFFFFULL;
                            uint64_t hi = v >> 32;
                            acc_a[r] += (__uint128_t)lo * (__uint128_t)kla + (__uint128_t)hi * (__uint128_t)kha;
                            acc_b[r] += (__uint128_t)lo * (__uint128_t)klb + (__uint128_t)hi * (__uint128_t)khb;
                        }
                    } else if (do_diag) {
                        for (int32_t r = 0; r < r_lim; ++r) {
                            uint64_t v = col8[r];
                            rp[r] ^= v;
                            cx ^= v;
                            out_diag_xor[d + r] ^= v;
                            uint64_t lo = v & 0xFFFFFFFFULL;
                            uint64_t hi = v >> 32;
                            acc_a[r] += (__uint128_t)lo * (__uint128_t)kla + (__uint128_t)hi * (__uint128_t)kha;
                            acc_b[r] += (__uint128_t)lo * (__uint128_t)klb + (__uint128_t)hi * (__uint128_t)khb;
                        }
                    } else {
                        for (int32_t r = 0; r < r_lim; ++r) {
                            uint64_t v = col8[r];
                            rp[r] ^= v;
                            cx ^= v;
                            uint64_t lo = v & 0xFFFFFFFFULL;
                            uint64_t hi = v >> 32;
                            acc_a[r] += (__uint128_t)lo * (__uint128_t)kla + (__uint128_t)hi * (__uint128_t)kha;
                            acc_b[r] += (__uint128_t)lo * (__uint128_t)klb + (__uint128_t)hi * (__uint128_t)khb;
                        }
                    }
                    out_col_xor[p] = cx;
                    if ((p & 63) == 63) {
                        for (int32_t r = 0; r < r_lim; ++r) {
                            acc_a[r] = mod_m61_u128(acc_a[r]);
                            acc_b[r] = mod_m61_u128(acc_b[r]);
                        }
                    }
                }
            }
            for (int32_t r = 0; r < r_lim; ++r) {
                out_rp[r_base + r] = rp[r];
                out_tag_a[r_base + r] = mod_m61_u128(acc_a[r]);
                out_tag_b[r_base + r] = mod_m61_u128(acc_b[r]);
            }
        }
        if (do_diag) fold_padded_parity_tail(out_diag_xor, K_live);
        if (do_anti) fold_padded_parity_tail(out_anti_xor, K_live);
        return;
    }

    int32_t actual_t = 1;
#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
    {
        int32_t tid = omp_get_thread_num();
        #pragma omp single
        {
            actual_t = omp_get_num_threads();
        }
        uint64_t *my_col = tl_col_xor_buf + (size_t)tid * (size_t)K_pad;
        memset(my_col, 0, (size_t)K_live * sizeof(uint64_t));
        uint64_t *my_diag = do_diag ? (tl_diag_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_diag) memset(my_diag, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        uint64_t *my_anti = do_anti ? (tl_anti_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_anti) memset(my_anti, 0, (size_t)(K_live + 8) * sizeof(uint64_t));

        #pragma omp for schedule(static)
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;

            uint64_t rp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            __uint128_t acc_a[8];
            __uint128_t acc_b[8];
            for (int32_t r = 0; r < r_lim; ++r) {
                acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
                acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
            }

            for (int32_t cb = 0; cb < n_cblk; ++cb) {
                const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
                int32_t p_base = cb * 8;
                int32_t c_lim = K_live - p_base;
                if (c_lim > 8) c_lim = 8;
                for (int32_t c = 0; c < c_lim; ++c) {
                    int32_t p = p_base + c;
                    const uint64_t *col8 = tile + (size_t)c * 8ULL;
                    uint64_t kla = KL_a[p], kha = KH_a[p];
                    uint64_t klb = KL_b[p], khb = KH_b[p];
                    uint64_t cx = my_col[p];
                    int32_t d = d_row + p;
                    if (d >= K_live) d -= K_live;
                    int32_t a_lo = a_row + p;
                    if (a_lo >= K_live) a_lo -= K_live;

                    if (do_diag && do_anti) {
                        for (int32_t r = 0; r < r_lim; ++r) {
                            uint64_t v = col8[r];
                            rp[r] ^= v;
                            cx ^= v;
                            my_diag[d + r] ^= v;
                            my_anti[a_lo + (7 - r)] ^= v;
                            uint64_t lo = v & 0xFFFFFFFFULL;
                            uint64_t hi = v >> 32;
                            acc_a[r] += (__uint128_t)lo * (__uint128_t)kla + (__uint128_t)hi * (__uint128_t)kha;
                            acc_b[r] += (__uint128_t)lo * (__uint128_t)klb + (__uint128_t)hi * (__uint128_t)khb;
                        }
                    } else if (do_diag) {
                        for (int32_t r = 0; r < r_lim; ++r) {
                            uint64_t v = col8[r];
                            rp[r] ^= v;
                            cx ^= v;
                            my_diag[d + r] ^= v;
                            uint64_t lo = v & 0xFFFFFFFFULL;
                            uint64_t hi = v >> 32;
                            acc_a[r] += (__uint128_t)lo * (__uint128_t)kla + (__uint128_t)hi * (__uint128_t)kha;
                            acc_b[r] += (__uint128_t)lo * (__uint128_t)klb + (__uint128_t)hi * (__uint128_t)khb;
                        }
                    } else {
                        for (int32_t r = 0; r < r_lim; ++r) {
                            uint64_t v = col8[r];
                            rp[r] ^= v;
                            cx ^= v;
                            uint64_t lo = v & 0xFFFFFFFFULL;
                            uint64_t hi = v >> 32;
                            acc_a[r] += (__uint128_t)lo * (__uint128_t)kla + (__uint128_t)hi * (__uint128_t)kha;
                            acc_b[r] += (__uint128_t)lo * (__uint128_t)klb + (__uint128_t)hi * (__uint128_t)khb;
                        }
                    }
                    my_col[p] = cx;
                    if ((p & 63) == 63) {
                        for (int32_t r = 0; r < r_lim; ++r) {
                            acc_a[r] = mod_m61_u128(acc_a[r]);
                            acc_b[r] = mod_m61_u128(acc_b[r]);
                        }
                    }
                }
            }
            for (int32_t r = 0; r < r_lim; ++r) {
                out_rp[r_base + r] = rp[r];
                out_tag_a[r_base + r] = mod_m61_u128(acc_a[r]);
                out_tag_b[r_base + r] = mod_m61_u128(acc_b[r]);
            }
        }

        if (do_diag) fold_padded_parity_tail(my_diag, K_live);
        if (do_anti) fold_padded_parity_tail(my_anti, K_live);

        #pragma omp barrier

        #pragma omp for schedule(static)
        for (int32_t p = 0; p < K_live; ++p) {
            uint64_t acc_c = 0ULL;
            for (int32_t t = 0; t < actual_t; ++t) {
                acc_c ^= tl_col_xor_buf[(size_t)t * (size_t)K_pad + (size_t)p];
            }
            out_col_xor[p] = acc_c;
            if (do_diag) {
                uint64_t acc_d = 0ULL;
                for (int32_t t = 0; t < actual_t; ++t) {
                    acc_d ^= tl_diag_xor_buf[(size_t)t * (size_t)K_diag_stride + (size_t)p];
                }
                out_diag_xor[p] = acc_d;
            }
            if (do_anti) {
                uint64_t acc_a = 0ULL;
                for (int32_t t = 0; t < actual_t; ++t) {
                    acc_a ^= tl_anti_xor_buf[(size_t)t * (size_t)K_diag_stride + (size_t)p];
                }
                out_anti_xor[p] = acc_a;
            }
        }
    }
#else
    (void)tl_col_xor_buf;
    (void)tl_diag_xor_buf;
    (void)tl_anti_xor_buf;
    (void)K_pad;
    (void)K_diag_stride;
    (void)actual_t;
#endif
}

static inline uint64_t dirty_col_update_aosoa_scalar(
    uint64_t * restrict aosoa,
    uint64_t * restrict row_p,
    uint64_t * restrict row_tag_a,
    uint64_t * restrict row_tag_b,
    uint64_t * restrict diag_p,
    uint64_t * restrict anti_p,
    int32_t N,
    int32_t K_live,
    int32_t n_rblk,
    int32_t n_cblk,
    int32_t p,
    uint64_t base,
    uint64_t kla,
    uint64_t kha,
    uint64_t klb,
    uint64_t khb
) {
    size_t cb = (size_t)(p >> 3);
    size_t c = (size_t)(p & 7);
    uint64_t *col_base = aosoa + (cb * 8ULL + c) * 8ULL;
    size_t rb_stride = (size_t)n_cblk * 64ULL;
    uint64_t col_acc = 0ULL;
    int32_t d = p;
    int32_t a = p;

    for (int32_t rb = 0; rb < n_rblk; ++rb) {
        int32_t r_base = rb * 8;
        int32_t r_lim = N - r_base;
        if (r_lim > 8) r_lim = 8;
        uint64_t *col8 = col_base + (size_t)rb * rb_stride;
        for (int32_t r = 0; r < r_lim; ++r) {
            int32_t i = r_base + r;
            uint64_t delta = base + (uint64_t)i * 7ULL;
            uint64_t oldv = col8[r];
            uint64_t newv = oldv ^ delta;
            col8[r] = newv;
            row_p[i] ^= delta;
            if (diag_p) {
                diag_p[d] ^= delta;
                d++;
                if (d == K_live) d = 0;
            }
            if (anti_p) {
                anti_p[a] ^= delta;
                a--;
                if (a < 0) a = K_live - 1;
            }
            row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], word_contrib_m61(oldv, kla, kha)),
                                   word_contrib_m61(newv, kla, kha));
            row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], word_contrib_m61(oldv, klb, khb)),
                                   word_contrib_m61(newv, klb, khb));
            col_acc ^= delta;
        }
    }
    return col_acc;
}

static inline void epoch_rekey_dual_scalar(
    uint64_t * restrict row_tag_a,
    uint64_t * restrict row_tag_b,
    uint64_t * restrict Kpad_a,
    uint64_t * restrict Kpad_b,
    int32_t N,
    int32_t ep,
    uint64_t k1_a,
    uint64_t k1_b
) {
    for (int32_t i = 0; i < N; ++i) {
        uint64_t new_a = epoch_pad_m61(k1_a, ep, i);
        uint64_t new_b = epoch_pad_m61(k1_b, ep, i);
        row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], Kpad_a[i]), new_a);
        row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], Kpad_b[i]), new_b);
        Kpad_a[i] = new_a;
        Kpad_b[i] = new_b;
    }
}

/* ======================== AVX-512 IFMA + OpenMP Kernels ======================== */

#ifdef __AVX512IFMA__
static inline uint64_t hxor_m512_u64(__m512i v) {
    uint64_t lanes[8] __attribute__((aligned(64)));
    _mm512_store_si512((void *)lanes, v);
    return (lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3]) ^
           (lanes[4] ^ lanes[5] ^ lanes[6] ^ lanes[7]);
}

static inline __m512i word_contrib_m61_vec(
    __m512i v_lo,
    __m512i v_hi,
    __m512i kl0,
    __m512i kl1,
    __m512i kh0,
    __m512i kh1,
    __m512i v_mask9,
    __m512i v_m61
) {
    __m512i zero = _mm512_setzero_si512();
    __m512i acc_lo = _mm512_madd52lo_epu64(zero, v_lo, kl0);
    acc_lo = _mm512_madd52lo_epu64(acc_lo, v_hi, kh0);

    __m512i acc_hi = _mm512_madd52hi_epu64(zero, v_lo, kl0);
    acc_hi = _mm512_madd52lo_epu64(acc_hi, v_lo, kl1);
    acc_hi = _mm512_madd52hi_epu64(acc_hi, v_hi, kh0);
    acc_hi = _mm512_madd52lo_epu64(acc_hi, v_hi, kh1);

    __m512i hi_lo9 = _mm512_slli_epi64(_mm512_and_si512(acc_hi, v_mask9), 52);
    __m512i hi_top = _mm512_srli_epi64(acc_hi, 9);
    __m512i s = _mm512_add_epi64(_mm512_add_epi64(acc_lo, hi_lo9), hi_top);

    s = _mm512_add_epi64(_mm512_and_si512(s, v_m61), _mm512_srli_epi64(s, 61));
    __mmask8 ge = _mm512_cmpge_epu64_mask(s, v_m61);
    return _mm512_mask_sub_epi64(s, ge, s, v_m61);
}

static inline __m512i sub_m61_vec(__m512i a, __m512i b, __m512i v_m61) {
    __mmask8 lt = _mm512_cmplt_epu64_mask(a, b);
    __m512i diff = _mm512_sub_epi64(a, b);
    return _mm512_mask_add_epi64(diff, lt, diff, v_m61);
}

static inline __m512i add_m61_vec(__m512i a, __m512i b, __m512i v_m61) {
    __m512i s = _mm512_add_epi64(a, b);
    __mmask8 ge = _mm512_cmpge_epu64_mask(s, v_m61);
    return _mm512_mask_sub_epi64(s, ge, s, v_m61);
}

static inline void diag_xor_vec8(uint64_t * restrict dp, int32_t d, int32_t K_live, __m512i v_delta) {
    if (d + 8 <= K_live) {
        __m512i v_cur = _mm512_loadu_si512((const void *)(dp + d));
        _mm512_storeu_si512((void *)(dp + d), _mm512_xor_si512(v_cur, v_delta));
    } else {
        uint64_t lanes[8] __attribute__((aligned(64)));
        _mm512_store_si512((void *)lanes, v_delta);
        for (int32_t r = 0; r < 8; ++r) {
            dp[(d + r) % K_live] ^= lanes[r];
        }
    }
}

static void epoch_rekey_and_dirty_aosoa_avx512(
    uint64_t * restrict aosoa,
    uint64_t * restrict row_p,
    uint64_t * restrict row_tag_a,
    uint64_t * restrict row_tag_b,
    uint64_t * restrict Kpad_a,
    uint64_t * restrict Kpad_b,
    uint64_t * restrict col_p,
    uint64_t * restrict diag_p,
    uint64_t * restrict anti_p,
    const uint64_t * restrict KL_a,
    const uint64_t * restrict KH_a,
    const uint64_t * restrict KL_b,
    const uint64_t * restrict KH_b,
    int32_t N,
    int32_t K_live,
    int32_t n_rblk,
    int32_t n_cblk,
    int32_t ep,
    int32_t dirty_per_epoch,
    uint64_t k1_a,
    uint64_t k1_b,
    uint64_t * restrict tl_dirty_acc,
    uint64_t * restrict tl_diag_buf,
    uint64_t * restrict tl_anti_buf,
    int32_t K_diag_stride,
    int32_t eff_threads
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i v_mask9 = _mm512_set1_epi64(0x1FFULL);
    const __m512i v_m61 = _mm512_set1_epi64(MERSENNE61);
    const __m512i v_ramp = _mm512_set_epi64(49ULL, 42ULL, 35ULL, 28ULL, 21ULL, 14ULL, 7ULL, 0ULL);
    const __m512i v_rev_idx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
    const size_t rb_stride = (size_t)n_cblk * 64ULL;
    const int32_t do_diag = (diag_p != NULL);
    const int32_t do_anti = (anti_p != NULL);

    if (eff_threads <= 1 || n_rblk < 8) {
        /* 1. Rekey */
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
            for (int32_t r = r_lim; r < 8; ++r) {
                new_a_buf[r] = 0ULL;
                new_b_buf[r] = 0ULL;
            }
            __m512i v_new_a = _mm512_load_si512((const void *)new_a_buf);
            __m512i v_old_a = _mm512_load_si512((const void *)(Kpad_a + r_base));
            __m512i v_tag_a = _mm512_load_si512((const void *)(row_tag_a + r_base));
            v_tag_a = add_m61_vec(sub_m61_vec(v_tag_a, v_old_a, v_m61), v_new_a, v_m61);
            _mm512_store_si512((void *)(row_tag_a + r_base), v_tag_a);
            _mm512_store_si512((void *)(Kpad_a + r_base), v_new_a);

            __m512i v_new_b = _mm512_load_si512((const void *)new_b_buf);
            __m512i v_old_b = _mm512_load_si512((const void *)(Kpad_b + r_base));
            __m512i v_tag_b = _mm512_load_si512((const void *)(row_tag_b + r_base));
            v_tag_b = add_m61_vec(sub_m61_vec(v_tag_b, v_old_b, v_m61), v_new_b, v_m61);
            _mm512_store_si512((void *)(row_tag_b + r_base), v_tag_b);
            _mm512_store_si512((void *)(Kpad_b + r_base), v_new_b);
        }

        /* 2. Dirty columns */
        const __m512i v_step56 = _mm512_set1_epi64(56ULL);
        int32_t full_rblk = N >> 3;
        int32_t tail = N & 7;
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            int32_t p = (ep * dirty_per_epoch + m) % K_live;
            uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
            uint64_t kl_a = KL_a[p], kh_a = KH_a[p], kl_b = KL_b[p], kh_b = KH_b[p];
            const __m512i v_kl0a = _mm512_set1_epi64(kl_a & MASK52);
            const __m512i v_kl1a = _mm512_set1_epi64(kl_a >> 52);
            const __m512i v_kh0a = _mm512_set1_epi64(kh_a & MASK52);
            const __m512i v_kh1a = _mm512_set1_epi64(kh_a >> 52);
            const __m512i v_kl0b = _mm512_set1_epi64(kl_b & MASK52);
            const __m512i v_kl1b = _mm512_set1_epi64(kl_b >> 52);
            const __m512i v_kh0b = _mm512_set1_epi64(kh_b & MASK52);
            const __m512i v_kh1b = _mm512_set1_epi64(kh_b >> 52);

            __m512i v_delta = _mm512_add_epi64(_mm512_set1_epi64(base), v_ramp);
            __m512i v_col_acc = _mm512_setzero_si512();
            size_t cb = (size_t)(p >> 3);
            size_t c = (size_t)(p & 7);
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

                if (do_diag) {
                    diag_xor_vec8(diag_p, d, K_live, v_delta);
                    d += 8;
                    if (d >= K_live) d %= K_live;
                }
                if (do_anti) {
                    __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v_delta);
                    diag_xor_vec8(anti_p, a_lo, K_live, v_rev);
                    a_lo -= 8;
                    if (a_lo < 0) a_lo = ((a_lo % K_live) + K_live) % K_live;
                }

                __m512i old_lo = _mm512_and_si512(v_old, v_mask32);
                __m512i old_hi = _mm512_srli_epi64(v_old, 32);
                __m512i new_lo = _mm512_and_si512(v_new, v_mask32);
                __m512i new_hi = _mm512_srli_epi64(v_new, 32);

                __m512i c_old_a = word_contrib_m61_vec(old_lo, old_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
                __m512i c_new_a = word_contrib_m61_vec(new_lo, new_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
                __m512i tag_a = _mm512_load_si512((const void *)(row_tag_a + i));
                tag_a = add_m61_vec(sub_m61_vec(tag_a, c_old_a, v_m61), c_new_a, v_m61);
                _mm512_store_si512((void *)(row_tag_a + i), tag_a);

                __m512i c_old_b = word_contrib_m61_vec(old_lo, old_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
                __m512i c_new_b = word_contrib_m61_vec(new_lo, new_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
                __m512i tag_b = _mm512_load_si512((const void *)(row_tag_b + i));
                tag_b = add_m61_vec(sub_m61_vec(tag_b, c_old_b, v_m61), c_new_b, v_m61);
                _mm512_store_si512((void *)(row_tag_b + i), tag_b);

                v_col_acc = _mm512_xor_si512(v_col_acc, v_delta);
                v_delta = _mm512_add_epi64(v_delta, v_step56);
            }
            if (tail != 0) {
                __mmask8 mask = (__mmask8)((1U << tail) - 1U);
                __m512i v_delta_m = _mm512_maskz_mov_epi64(mask, v_delta);
                uint64_t *col8 = col_base + (size_t)full_rblk * rb_stride;
                int32_t i = full_rblk << 3;

                __m512i v_old = _mm512_load_si512((const void *)col8);
                __m512i v_new = _mm512_xor_si512(v_old, v_delta_m);
                _mm512_store_si512((void *)col8, v_new);

                __m512i v_rp = _mm512_load_si512((const void *)(row_p + i));
                _mm512_store_si512((void *)(row_p + i), _mm512_xor_si512(v_rp, v_delta_m));

                if (do_diag) {
                    diag_xor_vec8(diag_p, d, K_live, v_delta_m);
                }
                if (do_anti) {
                    __m512i v_rev_m = _mm512_permutexvar_epi64(v_rev_idx, v_delta_m);
                    diag_xor_vec8(anti_p, a_lo, K_live, v_rev_m);
                }

                __m512i old_lo = _mm512_and_si512(v_old, v_mask32);
                __m512i old_hi = _mm512_srli_epi64(v_old, 32);
                __m512i new_lo = _mm512_and_si512(v_new, v_mask32);
                __m512i new_hi = _mm512_srli_epi64(v_new, 32);

                __m512i c_old_a = word_contrib_m61_vec(old_lo, old_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
                __m512i c_new_a = word_contrib_m61_vec(new_lo, new_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
                __m512i tag_a = _mm512_load_si512((const void *)(row_tag_a + i));
                tag_a = _mm512_mask_mov_epi64(tag_a, mask, add_m61_vec(sub_m61_vec(tag_a, c_old_a, v_m61), c_new_a, v_m61));
                _mm512_store_si512((void *)(row_tag_a + i), tag_a);

                __m512i c_old_b = word_contrib_m61_vec(old_lo, old_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
                __m512i c_new_b = word_contrib_m61_vec(new_lo, new_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
                __m512i tag_b = _mm512_load_si512((const void *)(row_tag_b + i));
                tag_b = _mm512_mask_mov_epi64(tag_b, mask, add_m61_vec(sub_m61_vec(tag_b, c_old_b, v_m61), c_new_b, v_m61));
                _mm512_store_si512((void *)(row_tag_b + i), tag_b);

                v_col_acc = _mm512_xor_si512(v_col_acc, v_delta_m);
            }
            col_p[p] ^= hxor_m512_u64(v_col_acc);
        }
        return;
    }

#ifdef _OPENMP
    int32_t actual_t = 1;
    int32_t dirty_stride = ((dirty_per_epoch + 7) / 8) * 8;
    if (dirty_stride < 8) dirty_stride = 8;

    #pragma omp parallel num_threads(eff_threads)
    {
        int32_t tid = omp_get_thread_num();
        int32_t nt = omp_get_num_threads();
        #pragma omp single
        {
            actual_t = nt;
        }
        uint64_t *my_acc = tl_dirty_acc + (size_t)tid * (size_t)dirty_stride;
        for (int32_t m = 0; m < dirty_per_epoch; ++m) my_acc[m] = 0ULL;

        uint64_t *my_diag = do_diag ? (tl_diag_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_diag) memset(my_diag, 0, (size_t)K_live * sizeof(uint64_t));
        uint64_t *my_anti = do_anti ? (tl_anti_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_anti) memset(my_anti, 0, (size_t)K_live * sizeof(uint64_t));

        int32_t rb_start = (int32_t)(((int64_t)n_rblk * tid) / nt);
        int32_t rb_end = (int32_t)(((int64_t)n_rblk * (tid + 1)) / nt);

        uint64_t new_a_buf[8] __attribute__((aligned(64)));
        uint64_t new_b_buf[8] __attribute__((aligned(64)));

        /* 1. Per-thread epoch re-key on disjoint rb slice */
        for (int32_t rb = rb_start; rb < rb_end; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            for (int32_t r = 0; r < r_lim; ++r) {
                new_a_buf[r] = epoch_pad_m61(k1_a, ep, r_base + r);
                new_b_buf[r] = epoch_pad_m61(k1_b, ep, r_base + r);
            }
            for (int32_t r = r_lim; r < 8; ++r) {
                new_a_buf[r] = 0ULL;
                new_b_buf[r] = 0ULL;
            }
            __m512i v_new_a = _mm512_load_si512((const void *)new_a_buf);
            __m512i v_old_a = _mm512_load_si512((const void *)(Kpad_a + r_base));
            __m512i v_tag_a = _mm512_load_si512((const void *)(row_tag_a + r_base));
            v_tag_a = add_m61_vec(sub_m61_vec(v_tag_a, v_old_a, v_m61), v_new_a, v_m61);
            _mm512_store_si512((void *)(row_tag_a + r_base), v_tag_a);
            _mm512_store_si512((void *)(Kpad_a + r_base), v_new_a);

            __m512i v_new_b = _mm512_load_si512((const void *)new_b_buf);
            __m512i v_old_b = _mm512_load_si512((const void *)(Kpad_b + r_base));
            __m512i v_tag_b = _mm512_load_si512((const void *)(row_tag_b + r_base));
            v_tag_b = add_m61_vec(sub_m61_vec(v_tag_b, v_old_b, v_m61), v_new_b, v_m61);
            _mm512_store_si512((void *)(row_tag_b + r_base), v_tag_b);
            _mm512_store_si512((void *)(Kpad_b + r_base), v_new_b);
        }

        /* 2. Per-thread dirty-column updates on the exact same rb slice */
        const __m512i v_step56 = _mm512_set1_epi64(56ULL);
        int32_t full_rblk = N >> 3;
        int32_t tail = N & 7;
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            int32_t p = (ep * dirty_per_epoch + m) % K_live;
            uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
            uint64_t kl_a = KL_a[p], kh_a = KH_a[p], kl_b = KL_b[p], kh_b = KH_b[p];
            const __m512i v_kl0a = _mm512_set1_epi64(kl_a & MASK52);
            const __m512i v_kl1a = _mm512_set1_epi64(kl_a >> 52);
            const __m512i v_kh0a = _mm512_set1_epi64(kh_a & MASK52);
            const __m512i v_kh1a = _mm512_set1_epi64(kh_a >> 52);
            const __m512i v_kl0b = _mm512_set1_epi64(kl_b & MASK52);
            const __m512i v_kl1b = _mm512_set1_epi64(kl_b >> 52);
            const __m512i v_kh0b = _mm512_set1_epi64(kh_b & MASK52);
            const __m512i v_kh1b = _mm512_set1_epi64(kh_b >> 52);

            uint64_t start_base = base + (uint64_t)rb_start * 56ULL;
            __m512i v_delta = _mm512_add_epi64(_mm512_set1_epi64(start_base), v_ramp);
            __m512i v_col_acc = _mm512_setzero_si512();

            size_t cb = (size_t)(p >> 3);
            size_t c = (size_t)(p & 7);
            uint64_t *col_base = aosoa + (cb * 8ULL + c) * 8ULL;
            int32_t d = ((rb_start << 3) + p) % K_live;
            int32_t a_lo = anti_idx((rb_start << 3) + 7, p, K_live);

            int32_t rb_full_end = (rb_end < full_rblk) ? rb_end : full_rblk;
            for (int32_t rb = rb_start; rb < rb_full_end; ++rb) {
                uint64_t *col8 = col_base + (size_t)rb * rb_stride;
                int32_t i = rb << 3;

                __m512i v_old = _mm512_load_si512((const void *)col8);
                __m512i v_new = _mm512_xor_si512(v_old, v_delta);
                _mm512_store_si512((void *)col8, v_new);

                __m512i v_rp = _mm512_load_si512((const void *)(row_p + i));
                _mm512_store_si512((void *)(row_p + i), _mm512_xor_si512(v_rp, v_delta));

                if (do_diag) {
                    diag_xor_vec8(my_diag, d, K_live, v_delta);
                    d += 8;
                    if (d >= K_live) d %= K_live;
                }
                if (do_anti) {
                    __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v_delta);
                    diag_xor_vec8(my_anti, a_lo, K_live, v_rev);
                    a_lo -= 8;
                    if (a_lo < 0) a_lo = ((a_lo % K_live) + K_live) % K_live;
                }

                __m512i old_lo = _mm512_and_si512(v_old, v_mask32);
                __m512i old_hi = _mm512_srli_epi64(v_old, 32);
                __m512i new_lo = _mm512_and_si512(v_new, v_mask32);
                __m512i new_hi = _mm512_srli_epi64(v_new, 32);

                __m512i c_old_a = word_contrib_m61_vec(old_lo, old_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
                __m512i c_new_a = word_contrib_m61_vec(new_lo, new_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
                __m512i tag_a = _mm512_load_si512((const void *)(row_tag_a + i));
                tag_a = add_m61_vec(sub_m61_vec(tag_a, c_old_a, v_m61), c_new_a, v_m61);
                _mm512_store_si512((void *)(row_tag_a + i), tag_a);

                __m512i c_old_b = word_contrib_m61_vec(old_lo, old_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
                __m512i c_new_b = word_contrib_m61_vec(new_lo, new_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
                __m512i tag_b = _mm512_load_si512((const void *)(row_tag_b + i));
                tag_b = add_m61_vec(sub_m61_vec(tag_b, c_old_b, v_m61), c_new_b, v_m61);
                _mm512_store_si512((void *)(row_tag_b + i), tag_b);

                v_col_acc = _mm512_xor_si512(v_col_acc, v_delta);
                v_delta = _mm512_add_epi64(v_delta, v_step56);
            }

            if (tail != 0 && rb_end == n_rblk && rb_start <= full_rblk) {
                __mmask8 mask = (__mmask8)((1U << tail) - 1U);
                __m512i v_delta_m = _mm512_maskz_mov_epi64(mask, v_delta);
                uint64_t *col8 = col_base + (size_t)full_rblk * rb_stride;
                int32_t i = full_rblk << 3;

                __m512i v_old = _mm512_load_si512((const void *)col8);
                __m512i v_new = _mm512_xor_si512(v_old, v_delta_m);
                _mm512_store_si512((void *)col8, v_new);

                __m512i v_rp = _mm512_load_si512((const void *)(row_p + i));
                _mm512_store_si512((void *)(row_p + i), _mm512_xor_si512(v_rp, v_delta_m));

                if (do_diag) {
                    diag_xor_vec8(my_diag, d, K_live, v_delta_m);
                }
                if (do_anti) {
                    __m512i v_rev_m = _mm512_permutexvar_epi64(v_rev_idx, v_delta_m);
                    diag_xor_vec8(my_anti, a_lo, K_live, v_rev_m);
                }

                __m512i old_lo = _mm512_and_si512(v_old, v_mask32);
                __m512i old_hi = _mm512_srli_epi64(v_old, 32);
                __m512i new_lo = _mm512_and_si512(v_new, v_mask32);
                __m512i new_hi = _mm512_srli_epi64(v_new, 32);

                __m512i c_old_a = word_contrib_m61_vec(old_lo, old_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
                __m512i c_new_a = word_contrib_m61_vec(new_lo, new_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
                __m512i tag_a = _mm512_load_si512((const void *)(row_tag_a + i));
                tag_a = _mm512_mask_mov_epi64(tag_a, mask, add_m61_vec(sub_m61_vec(tag_a, c_old_a, v_m61), c_new_a, v_m61));
                _mm512_store_si512((void *)(row_tag_a + i), tag_a);

                __m512i c_old_b = word_contrib_m61_vec(old_lo, old_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
                __m512i c_new_b = word_contrib_m61_vec(new_lo, new_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
                __m512i tag_b = _mm512_load_si512((const void *)(row_tag_b + i));
                tag_b = _mm512_mask_mov_epi64(tag_b, mask, add_m61_vec(sub_m61_vec(tag_b, c_old_b, v_m61), c_new_b, v_m61));
                _mm512_store_si512((void *)(row_tag_b + i), tag_b);

                v_col_acc = _mm512_xor_si512(v_col_acc, v_delta_m);
            }

            my_acc[m] = hxor_m512_u64(v_col_acc);
        }

        if (do_diag || do_anti) {
            #pragma omp barrier
            #pragma omp for schedule(static)
            for (int32_t dd = 0; dd < K_live; ++dd) {
                if (do_diag) {
                    uint64_t acc = 0ULL;
                    for (int32_t t = 0; t < actual_t; ++t) {
                        acc ^= tl_diag_buf[(size_t)t * (size_t)K_diag_stride + (size_t)dd];
                    }
                    diag_p[dd] ^= acc;
                }
                if (do_anti) {
                    uint64_t acc = 0ULL;
                    for (int32_t t = 0; t < actual_t; ++t) {
                        acc ^= tl_anti_buf[(size_t)t * (size_t)K_diag_stride + (size_t)dd];
                    }
                    anti_p[dd] ^= acc;
                }
            }
        }
    }

    for (int32_t m = 0; m < dirty_per_epoch; ++m) {
        int32_t p = (ep * dirty_per_epoch + m) % K_live;
        uint64_t acc = 0ULL;
        for (int32_t t = 0; t < actual_t; ++t) {
            acc ^= tl_dirty_acc[(size_t)t * (size_t)dirty_stride + (size_t)m];
        }
        col_p[p] ^= acc;
    }
#else
    (void)tl_dirty_acc;
    (void)tl_diag_buf;
    (void)tl_anti_buf;
    (void)K_diag_stride;
#endif
}

/*
 * Lock-Free OpenMP + AVX-512 IFMA Zero-Transpose Single-Pass AoSoA Init/Scrub
 * with Branch-Free Padded 3D-Diagonal & 4D Anti-Diagonal Parity
 * (e_diag[K_live + 8], e_anti[K_live + 8] via _mm512_permutexvar_epi64 + post-loop tail fold).
 */
static void aosoa_pass_dual_avx512(
    const uint64_t * restrict aosoa,
    int32_t N,
    int32_t K_live,
    int32_t n_rblk,
    int32_t n_cblk,
    const uint64_t * restrict KL0_a,
    const uint64_t * restrict KL1_a,
    const uint64_t * restrict KH0_a,
    const uint64_t * restrict KH1_a,
    const uint64_t * restrict Kpad_a,
    const uint64_t * restrict KL0_b,
    const uint64_t * restrict KL1_b,
    const uint64_t * restrict KH0_b,
    const uint64_t * restrict KH1_b,
    const uint64_t * restrict Kpad_b,
    __m512i * restrict e_col_vec_all,
    uint64_t * restrict tl_diag_xor_buf,
    uint64_t * restrict tl_anti_xor_buf,
    int32_t K_pad,
    int32_t K_diag_stride,
    uint64_t * restrict out_rp,
    uint64_t * restrict out_tag_a,
    uint64_t * restrict out_tag_b,
    uint64_t * restrict out_col_xor,
    uint64_t * restrict out_diag_xor,
    uint64_t * restrict out_anti_xor,
    int32_t eff_threads
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i v_rev_idx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
    const int32_t do_diag = (out_diag_xor != NULL);
    const int32_t do_anti = (out_anti_xor != NULL);

    if (eff_threads <= 1 || n_rblk < 8) {
        __m512i * restrict e_col_vec = e_col_vec_all;
        memset(e_col_vec, 0, (size_t)K_live * sizeof(__m512i));
        if (do_diag) memset(out_diag_xor, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        if (do_anti) memset(out_anti_xor, 0, (size_t)(K_live + 8) * sizeof(uint64_t));

        uint64_t alo[8] __attribute__((aligned(64)));
        uint64_t ahi[8] __attribute__((aligned(64)));
        uint64_t blo[8] __attribute__((aligned(64)));
        uint64_t bhi[8] __attribute__((aligned(64)));
        uint64_t rp_lanes[8] __attribute__((aligned(64)));

        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;

            __m512i v_rp = _mm512_setzero_si512();
            __uint128_t row_acc_a[8];
            __uint128_t row_acc_b[8];
            for (int32_t r = 0; r < r_lim; ++r) {
                row_acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
                row_acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
            }

            for (int32_t cb_start = 0; cb_start < n_cblk; cb_start += 128) {
                int32_t cb_end = cb_start + 128;
                if (cb_end > n_cblk) cb_end = n_cblk;

                __m512i acc_a_lo = _mm512_setzero_si512();
                __m512i acc_a_hi = _mm512_setzero_si512();
                __m512i acc_b_lo = _mm512_setzero_si512();
                __m512i acc_b_hi = _mm512_setzero_si512();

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

                        if (do_diag) {
                            int32_t d = d_row + p;
                            if (d >= K_live) d -= K_live;
                            __m512i vd = _mm512_loadu_si512((const void *)(out_diag_xor + d));
                            _mm512_storeu_si512((void *)(out_diag_xor + d), _mm512_xor_si512(vd, v));
                        }
                        if (do_anti) {
                            int32_t a_lo = a_row + p;
                            if (a_lo >= K_live) a_lo -= K_live;
                            __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v);
                            __m512i va = _mm512_loadu_si512((const void *)(out_anti_xor + a_lo));
                            _mm512_storeu_si512((void *)(out_anti_xor + a_lo), _mm512_xor_si512(va, v_rev));
                        }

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

        for (int32_t p = 0; p < K_live; ++p) {
            out_col_xor[p] = hxor_m512_u64(e_col_vec[p]);
        }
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
        {
            actual_t = omp_get_num_threads();
        }
        __m512i * restrict my_ecol = e_col_vec_all + (size_t)tid * (size_t)K_pad;
        memset(my_ecol, 0, (size_t)K_live * sizeof(__m512i));
        uint64_t * restrict my_ediag = do_diag ? (tl_diag_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_diag) memset(my_ediag, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        uint64_t * restrict my_eanti = do_anti ? (tl_anti_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_anti) memset(my_eanti, 0, (size_t)(K_live + 8) * sizeof(uint64_t));

        uint64_t alo[8] __attribute__((aligned(64)));
        uint64_t ahi[8] __attribute__((aligned(64)));
        uint64_t blo[8] __attribute__((aligned(64)));
        uint64_t bhi[8] __attribute__((aligned(64)));
        uint64_t rp_lanes[8] __attribute__((aligned(64)));

        #pragma omp for schedule(static)
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;

            __m512i v_rp = _mm512_setzero_si512();
            __uint128_t row_acc_a[8];
            __uint128_t row_acc_b[8];
            for (int32_t r = 0; r < r_lim; ++r) {
                row_acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
                row_acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
            }

            for (int32_t cb_start = 0; cb_start < n_cblk; cb_start += 128) {
                int32_t cb_end = cb_start + 128;
                if (cb_end > n_cblk) cb_end = n_cblk;

                __m512i acc_a_lo = _mm512_setzero_si512();
                __m512i acc_a_hi = _mm512_setzero_si512();
                __m512i acc_b_lo = _mm512_setzero_si512();
                __m512i acc_b_hi = _mm512_setzero_si512();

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

                        if (do_diag) {
                            int32_t d = d_row + p;
                            if (d >= K_live) d -= K_live;
                            __m512i vd = _mm512_loadu_si512((const void *)(my_ediag + d));
                            _mm512_storeu_si512((void *)(my_ediag + d), _mm512_xor_si512(vd, v));
                        }
                        if (do_anti) {
                            int32_t a_lo = a_row + p;
                            if (a_lo >= K_live) a_lo -= K_live;
                            __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v);
                            __m512i va = _mm512_loadu_si512((const void *)(my_eanti + a_lo));
                            _mm512_storeu_si512((void *)(my_eanti + a_lo), _mm512_xor_si512(va, v_rev));
                        }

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

        if (do_diag) fold_padded_parity_tail(my_ediag, K_live);
        if (do_anti) fold_padded_parity_tail(my_eanti, K_live);

        #pragma omp barrier

        /* Lock-free thread-local e_col_vec, e_diag & e_anti reduction */
        #pragma omp for schedule(static)
        for (int32_t p = 0; p < K_live; ++p) {
            __m512i acc_c = _mm512_setzero_si512();
            for (int32_t t = 0; t < actual_t; ++t) {
                acc_c = _mm512_xor_si512(acc_c, e_col_vec_all[(size_t)t * (size_t)K_pad + (size_t)p]);
            }
            out_col_xor[p] = hxor_m512_u64(acc_c);
            if (do_diag) {
                uint64_t acc_d = 0ULL;
                for (int32_t t = 0; t < actual_t; ++t) {
                    acc_d ^= tl_diag_xor_buf[(size_t)t * (size_t)K_diag_stride + (size_t)p];
                }
                out_diag_xor[p] = acc_d;
            }
            if (do_anti) {
                uint64_t acc_a = 0ULL;
                for (int32_t t = 0; t < actual_t; ++t) {
                    acc_a ^= tl_anti_xor_buf[(size_t)t * (size_t)K_diag_stride + (size_t)p];
                }
                out_anti_xor[p] = acc_a;
            }
        }
    }
#else
    (void)tl_diag_xor_buf;
    (void)tl_anti_xor_buf;
    (void)K_pad;
    (void)K_diag_stride;
#endif
}
#endif

/* ======================== Unified State Accessors ======================== */

static inline uint64_t read_word(
    const uint64_t *state,
    const uint64_t *aosoa,
    int32_t use_aosoa,
    int32_t K_live,
    int32_t n_cblk,
    int32_t i,
    int32_t p
) {
    if (use_aosoa) return aosoa[aosoa_index(i, p, n_cblk)];
    return state[(size_t)i * (size_t)K_live + (size_t)p];
}

static inline void write_word(
    uint64_t *state,
    uint64_t *aosoa,
    int32_t use_aosoa,
    int32_t K_live,
    int32_t n_cblk,
    int32_t i,
    int32_t p,
    uint64_t v
) {
    if (use_aosoa) {
        aosoa[aosoa_index(i, p, n_cblk)] = v;
    } else {
        state[(size_t)i * (size_t)K_live + (size_t)p] = v;
    }
}

static inline void xor_word(
    uint64_t *state,
    uint64_t *aosoa,
    int32_t use_aosoa,
    int32_t K_live,
    int32_t n_cblk,
    int32_t i,
    int32_t p,
    uint64_t mask
) {
    if (use_aosoa) {
        aosoa[aosoa_index(i, p, n_cblk)] ^= mask;
    } else {
        state[(size_t)i * (size_t)K_live + (size_t)p] ^= mask;
    }
}

/*
 * tier:
 *   0 = T2p_rowmajor_unkeyed                     (0-bit baseline, 1T)
 *   1 = T2a122_aosoa_v99_single_ecc              (v9.9 single-word ECC, 1T)
 *   2 = T2a122_aosoa_v100_2d_peel                (v10.0 2D peeling ECC, 1T)
 *   3 = T2a122_aosoa_v101_3d_diag                (v10.1 3D-Diagonal peeling ECC, AVX-512 IFMA 1T)
 *   4 = T2a122_aosoa_4d_gf2_scalar               (v10.2 4D Anti-Diag + GF(2) ECC, scalar 1T)
 *   5 = T2a122_aosoa_4d_gf2_simd_1T              (v10.2 4D Anti-Diag + GF(2) ECC, AVX-512 IFMA 1T)
 *   6 = T2a122_aosoa_4d_gf2_auto_omp_v2          (v10.2 4D Anti-Diag + GF(2) ECC, AVX-512 IFMA + AUTO-OMP-v2)
 *   7 = T2a122_aosoa_4d_gf2_adaptive_auto_omp_v2 (v10.2 4D Anti-Diag + GF(2) + AUTO-OMP-v2 + Adaptive_S8_S1)
 *
 * fault_mode:
 *   0  = none
 *   1  = single_word_64bit_burst
 *   2  = two_word_same_row
 *   3  = row_cacheline_8word_burst
 *   4  = col_tile_8word_burst
 *   5  = scattered_4word_burst
 *   6  = l_shaped_peel_5word_burst
 *   7  = non_peelable_2x2_ambiguous_collision   (repaired 4/4 in v10.1 & v10.2)
 *   8  = distinct_2x2_cycle_4word_burst         (repaired 4/4 in v10.1 & v10.2)
 *   9  = double_2x2_cluster_6word_burst         (repaired 6/6 in v10.1 & v10.2)
 *   10 = four_corner_msb_involution             (adversarial: detected, 0 silent)
 *   11 = forged_tag_a_bypass_test               (adversarial: detected, 0 silent)
 *   12 = stale_epoch_replay_attack              (adversarial: detected, 0 silent)
 *   13 = non_peelable_3d_hexagonal_6word_cycle  (FAILS v9.9..v10.1, REPAIRED 6/6 by v10.2 Step 4b 4D anti-diag peel)
 *   14 = full_rank_4d_2core_gf2_burst           (10-word 5x5 full-rank 4D 2-core: stalls 4D peel, REPAIRED 10/10 by Step 5 GF(2))
 *   15 = non_solvable_4d_octagonal_8word_kernel (8-word 4x4 octagon, rank 7<8: rejected cleanly by Step 5, 0 silent)
 *   16 = mixed_4d_cycle_storm                   (8 epochs ep=7..14 alternating 6-word 3D hex & 4-word 2x2 cycles = 40 words)
 */
int gno_v102_run_4d_antidiag_gf2(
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
    AntiDiagGF2Result *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0 || scrub_interval <= 0) return -1;
    if (tier < 0 || tier > 7 || fault_mode < 0 || fault_mode > 16) return -1;
    if (!X_init || !out) return -1;

    const int32_t is_dual = (tier >= 1);
    const int32_t use_aosoa = (tier >= 1);
    const int32_t want_ifma = (tier == 1 || tier == 2 || tier == 3 || tier >= 5);
    const int32_t use_rekey = (tier >= 1);
    const int32_t use_peel = (tier >= 2);
    const int32_t use_3d_diag = (tier >= 3);
    const int32_t use_4d_anti = (tier >= 4);
    const int32_t auto_omp_v2 = (tier >= 6);
    const int32_t is_adaptive = (tier == 7);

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
#else
        eff_threads = 1;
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
            {
                threads_used = omp_get_num_threads();
            }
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
    uint64_t * restrict e_row = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict e_col = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict e_diag = use_3d_diag ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint64_t * restrict e_anti = use_4d_anti ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint8_t * restrict tag_bad_row = (uint8_t *)aligned_alloc(64, round_up_64((size_t)N_pad));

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
        ? (uint64_t *)aligned_alloc(64, (size_t)max_req_threads * (size_t)dirty_stride * sizeof(uint64_t))
        : NULL;
    uint64_t * restrict tl_col_xor_scalar = (use_aosoa && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, (size_t)max_req_threads * (size_t)K_pad * sizeof(uint64_t))
        : NULL;
    uint64_t * restrict tl_diag_xor_buf = (use_aosoa && use_3d_diag && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, (size_t)max_req_threads * (size_t)K_diag_stride * sizeof(uint64_t))
        : NULL;
    uint64_t * restrict tl_anti_xor_buf = (use_aosoa && use_4d_anti && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, (size_t)max_req_threads * (size_t)K_diag_stride * sizeof(uint64_t))
        : NULL;

#ifdef __AVX512IFMA__
    __m512i * restrict e_col_vec_all = (use_aosoa && want_ifma)
        ? (__m512i *)aligned_alloc(64, (size_t)max_req_threads * (size_t)K_pad * sizeof(__m512i))
        : NULL;
#else
    void *e_col_vec_all = NULL;
#endif

    if ((!use_aosoa && !state) || (use_aosoa && !aosoa) ||
        !row_p || !row_tag_a || (is_dual && !row_tag_b) || !col_p ||
        (use_3d_diag && (!diag_p || !e_diag)) ||
        (use_4d_anti && (!anti_p || !e_anti)) ||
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
        free(col_p); free(diag_p); free(anti_p); free(e_row); free(e_col);
        free(e_diag); free(e_anti); free(tag_bad_row);
        free(scrub_rp); free(scrub_tag_a); free(scrub_tag_b); free(W);
        free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
        free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
        free(stale_row); free(tl_dirty_acc); free(tl_col_xor_scalar);
        free(tl_diag_xor_buf); free(tl_anti_xor_buf);
        free(e_col_vec_all);
        return -2;
    }

    memset(row_p, 0, n_bytes_alloc);
    memset(row_tag_a, 0, n_bytes_alloc);
    if (is_dual) memset(row_tag_b, 0, n_bytes_alloc);
    memset(col_p, 0, k_bytes_alloc);
    if (use_3d_diag) {
        memset(diag_p, 0, k_diag_bytes_alloc);
        memset(e_diag, 0, k_diag_bytes_alloc);
    }
    if (use_4d_anti) {
        memset(anti_p, 0, k_diag_bytes_alloc);
        memset(e_anti, 0, k_diag_bytes_alloc);
    }
    memset(e_row, 0, n_bytes_alloc);
    memset(e_col, 0, k_bytes_alloc);
    memset(tag_bad_row, 0, round_up_64((size_t)N_pad));

    if (use_aosoa) {
        memset(aosoa, 0, aosoa_bytes_alloc);
        for (int32_t i = 0; i < N; ++i) {
            size_t rb = (size_t)(i >> 3);
            size_t r = (size_t)(i & 7);
            const uint64_t *src = X_init + (size_t)i * (size_t)K_live;
            size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
            for (int32_t p = 0; p < K_live; ++p) {
                size_t cb = (size_t)(p >> 3);
                size_t c = (size_t)(p & 7);
                aosoa[rb_base + cb * 64ULL + c * 8ULL] = src[p];
            }
        }
    } else {
        memcpy(state, X_init, n_words * sizeof(uint64_t));
    }

    const uint64_t k0_a = secret_k0;
    const uint64_t k1_a = secret_k1;
    const uint64_t k0_b = secret_k0 ^ KEY_B_XOR0;
    const uint64_t k1_b = secret_k1 ^ KEY_B_XOR1;

    if (tier == 0) {
        memset(W, 0, k_bytes_alloc);
        for (int32_t p = 0; p < K_live; ++p) {
            W[p] = splitmix64((uint64_t)(p + 1) * 0x9E3779B97F4A7C15ULL) | 1ULL;
        }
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
    if (!is_dual) {
        ecc_meta_bytes = (uint64_t)(2 * N + K_live) * 8ULL;
    } else if (!use_3d_diag) {
        ecc_meta_bytes = (uint64_t)(3 * N + K_live) * 8ULL;
    } else if (!use_4d_anti) {
        ecc_meta_bytes = (uint64_t)(3 * N + 2 * K_live) * 8ULL;
    } else {
        ecc_meta_bytes = (uint64_t)(3 * N + 3 * K_live) * 8ULL;
    }

    uint64_t traffic_bytes = 0ULL;
    int32_t faults_repaired = 0;
    int32_t burst_events_repaired = 0;
    int32_t uncorrectable_detected = 0;
    int32_t gf2_solves = 0;
    int32_t scrub_count = 0;
    int32_t rekey_count = 0;

    int32_t avx512_used = 0;
#ifdef __AVX512IFMA__
    if (want_ifma) avx512_used = 1;
#endif

    double t0 = now_us();

    /* Initial single-pass ECC / MAC metadata construction */
    if (tier == 0) {
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t * restrict row = state + (size_t)i * (size_t)K_live;
            uint64_t rp = 0ULL, ws = 0ULL;
            for (int32_t p = 0; p < K_live; ++p) {
                uint64_t v = row[p];
                rp ^= v;
                col_p[p] ^= v;
                ws += v * W[p];
            }
            row_p[i] = rp;
            row_tag_a[i] = ws;
        }
    } else if (tier == 4) {
        aosoa_pass_dual_scalar(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
            row_p, row_tag_a, row_tag_b, col_p, diag_p, anti_p,
            tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
            K_pad, K_diag_stride, 1
        );
    } else {
#ifdef __AVX512IFMA__
        aosoa_pass_dual_avx512(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
            KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
            e_col_vec_all, tl_diag_xor_buf, tl_anti_xor_buf,
            K_pad, K_diag_stride,
            row_p, row_tag_a, row_tag_b, col_p, diag_p, anti_p, init_scrub_threads
        );
#else
        aosoa_pass_dual_scalar(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
            row_p, row_tag_a, row_tag_b, col_p, diag_p, anti_p,
            tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
            K_pad, K_diag_stride, init_scrub_threads
        );
#endif
    }
    traffic_bytes += state_bytes + ecc_meta_bytes;

    int32_t inject_ep = epochs / 2;
    int32_t cur_iv = init_iv;
    int32_t epochs_since_scrub = 0;
    int32_t clean_streak = 0;

    uint64_t stale_rp = 0ULL;
    uint64_t stale_tag_a = 0ULL;
    uint64_t stale_tag_b = 0ULL;
    int32_t stale_captured = 0;

    for (int32_t ep = 0; ep < epochs; ++ep) {
        /* 0 + 1. Epoch Re-Keying + Incremental Dirty-Column Updates */
        if (tier == 0) {
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                uint64_t wp = W[p];
                uint64_t col_acc = 0ULL;
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t delta = base + (uint64_t)i * 7ULL;
                    size_t idx = (size_t)i * (size_t)K_live + (size_t)p;
                    uint64_t oldv = state[idx];
                    uint64_t newv = oldv ^ delta;
                    state[idx] = newv;
                    row_p[i] ^= delta;
                    row_tag_a[i] += (newv - oldv) * wp;
                    col_acc ^= delta;
                }
                col_p[p] ^= col_acc;
                traffic_bytes += (uint64_t)N * 16ULL;
            }
        } else if (tier == 4) {
            epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
            rekey_count++;
            traffic_bytes += (uint64_t)N * 32ULL;
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                uint64_t col_acc = dirty_col_update_aosoa_scalar(
                    aosoa, row_p, row_tag_a, row_tag_b, diag_p, anti_p,
                    N, K_live, n_rblk, n_cblk, p, base,
                    KL_a[p], KH_a[p], KL_b[p], KH_b[p]
                );
                col_p[p] ^= col_acc;
                traffic_bytes += (uint64_t)N * 16ULL;
            }
        } else {
#ifdef __AVX512IFMA__
            epoch_rekey_and_dirty_aosoa_avx512(
                aosoa, row_p, row_tag_a, row_tag_b, Kpad_a, Kpad_b, col_p, diag_p, anti_p,
                KL_a, KH_a, KL_b, KH_b, N, K_live, n_rblk, n_cblk,
                ep, dirty_per_epoch, k1_a, k1_b, tl_dirty_acc,
                tl_diag_xor_buf, tl_anti_xor_buf, K_diag_stride, dirty_threads
            );
#else
            epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                uint64_t col_acc = dirty_col_update_aosoa_scalar(
                    aosoa, row_p, row_tag_a, row_tag_b, diag_p, anti_p,
                    N, K_live, n_rblk, n_cblk, p, base,
                    KL_a[p], KH_a[p], KL_b[p], KH_b[p]
                );
                col_p[p] ^= col_acc;
            }
#endif
            rekey_count++;
            traffic_bytes += (uint64_t)N * 32ULL + dirty_work_bytes;
        }

        /* 2. Fault / Adversarial Injection */
        if (fault_mode == 12) {
            /* stale_epoch_replay_attack */
            int32_t r1 = N / 3;
            if (ep == 2) {
                for (int32_t p = 0; p < K_live; ++p) {
                    stale_row[p] = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, p);
                }
                stale_rp = row_p[r1];
                stale_tag_a = row_tag_a[r1];
                if (is_dual) stale_tag_b = row_tag_b[r1];
                stale_captured = 1;
            } else if (ep == inject_ep && stale_captured) {
                for (int32_t p = 0; p < K_live; ++p) {
                    uint64_t curr_val = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, p);
                    uint64_t stale_val = stale_row[p];
                    uint64_t diff = curr_val ^ stale_val;
                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, p, stale_val);
                    col_p[p] ^= diff;
                    if (use_3d_diag) diag_p[(r1 + p) % K_live] ^= diff;
                    if (use_4d_anti) anti_p[anti_idx(r1, p, K_live)] ^= diff;
                }
                row_p[r1] = stale_rp;
                row_tag_a[r1] = stale_tag_a;
                if (is_dual) row_tag_b[r1] = stale_tag_b;
            }
        } else if (fault_mode >= 1 && fault_mode <= 15 && ep == inject_ep) {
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
                /* single_word_64bit_burst */
                int32_t cs = (c0 + 2 < K_live) ? (c0 + 2) : c1;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cs, 0xA5A5F00D12345678ULL);
            } else if (fault_mode == 2) {
                /* two_word_same_row */
                int32_t ca = c0;
                int32_t cb_i = (c0 + 5) % K_live;
                if (cb_i == ca) cb_i = (ca + 1) % K_live;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, 0xA5A5F00D12345678ULL);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, 0x13579BDF2468ACE0ULL);
            } else if (fault_mode == 3) {
                /* row_cacheline_8word_burst */
                int32_t wcnt = (K_live - c0 >= 8) ? 8 : (K_live - c0);
                uint64_t xsum = 0ULL;
                for (int32_t k = 0; k < wcnt; ++k) {
                    uint64_t m = nonzero_mask(0x1122334455667788ULL ^ (uint64_t)(k + 1));
                    if (k == wcnt - 1 && (xsum ^ m) == 0ULL) m ^= 1ULL;
                    xsum ^= m;
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c0 + k, m);
                }
            } else if (fault_mode == 4) {
                /* col_tile_8word_burst */
                int32_t r0 = (N >= 16) ? ((N / 3) & ~7) : 0;
                int32_t rcnt = (N - r0 >= 8) ? 8 : (N - r0);
                int32_t cs = (c0 + 2 < K_live) ? (c0 + 2) : c1;
                uint64_t xsum = 0ULL;
                for (int32_t k = 0; k < rcnt; ++k) {
                    uint64_t m = nonzero_mask(0x8877665544332211ULL ^ (uint64_t)(k + 1));
                    if (k == rcnt - 1 && (xsum ^ m) == 0ULL) m ^= 1ULL;
                    xsum ^= m;
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r0 + k, cs, m);
                }
            } else if (fault_mode == 5) {
                /* scattered_4word_burst */
                int32_t rs[4] = {
                    (N / 5) % N,
                    (N / 5 + 2) % N,
                    (N / 5 + 5) % N,
                    (N / 5 + 8) % N
                };
                int32_t cs[4] = {
                    (c0 + 0) % K_live,
                    (c0 + 2) % K_live,
                    (c0 + 4) % K_live,
                    (c0 + 6) % K_live
                };
                for (int32_t k = 0; k < 4; ++k) {
                    uint64_t m = nonzero_mask(0x554433221100FFEEULL ^ (uint64_t)(k + 1));
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rs[k], cs[k], m);
                }
            } else if (fault_mode == 6) {
                /* l_shaped_peel_5word_burst */
                int32_t ra = (N / 4) % N;
                int32_t rb_i = (ra + 3) % N;
                int32_t rc_i = (ra + 6) % N;
                int32_t ca = (c0 + 0) % K_live;
                int32_t cb_i = (c0 + 1) % K_live;
                int32_t cc_i = (c0 + 2) % K_live;
                int32_t cd_i = (c0 + 4) % K_live;
                int32_t ce_i = (c0 + 6) % K_live;
                uint64_t m1 = nonzero_mask(0xA1B2C3D4E5F60718ULL);
                uint64_t m2 = nonzero_mask(0x293A4B5C6D7E8F90ULL);
                uint64_t m3 = nonzero_mask(0xF0E1D2C3B4A59687ULL);
                if ((m1 ^ m2 ^ m3) == 0ULL) m3 ^= 1ULL;
                uint64_t m4 = nonzero_mask(0x13572468ACE0BDF1ULL);
                uint64_t m5 = nonzero_mask(0x9876543210FEDCBAULL);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, ra, ca, m1);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, ra, cb_i, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, ra, cc_i, m3);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rb_i, cd_i, m4);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rc_i, ce_i, m5);
            } else if (fault_mode == 7) {
                /* non_peelable_2x2_ambiguous_collision */
                int32_t ca = c0;
                int32_t cb_i = (c0 + 5) % K_live;
                if (cb_i == ca) cb_i = (ca + 1) % K_live;
                uint64_t m1 = 0xA5A5F00D12345678ULL;
                uint64_t m2 = 0x13579BDF2468ACE0ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, m1);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, ca, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, cb_i, m1);
            } else if (fault_mode == 8) {
                /* distinct_2x2_cycle_4word_burst */
                int32_t ca = c0;
                int32_t cb_i = (c0 + 5) % K_live;
                if (cb_i == ca) cb_i = (ca + 1) % K_live;
                uint64_t m1 = nonzero_mask(0x1020304050607080ULL);
                uint64_t m2 = nonzero_mask(0x2132435465768798ULL);
                uint64_t m3 = nonzero_mask(0x32435465768798A9ULL);
                uint64_t m4 = nonzero_mask(0x435465768798A9BAULL);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, m1);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, ca, m3);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, cb_i, m4);
            } else if (fault_mode == 9) {
                /* double_2x2_cluster_6word_burst (2x3 dense cluster) */
                int32_t ca = (c0 + 0) % K_live;
                int32_t cb_i = (c0 + 1) % K_live;
                int32_t cc_i = (c0 + 2) % K_live;
                uint64_t m00 = nonzero_mask(0xAA11BB22CC33DD44ULL);
                uint64_t m01 = nonzero_mask(0xBB22CC33DD44EE55ULL);
                uint64_t m02 = nonzero_mask(0xCC33DD44EE55FF66ULL);
                uint64_t m10 = nonzero_mask(0xDD44EE55FF660077ULL);
                uint64_t m11 = nonzero_mask(0xEE55FF6600771188ULL);
                uint64_t m12 = nonzero_mask(0xFF66007711882299ULL);
                if ((m00 ^ m01 ^ m02) == 0ULL) m02 ^= 1ULL;
                if ((m10 ^ m11 ^ m12) == 0ULL) m12 ^= 1ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, m00);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, m01);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cc_i, m02);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, ca, m10);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, cb_i, m11);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, cc_i, m12);
            } else if (fault_mode == 10) {
                /* four_corner_msb_involution */
                uint64_t msb = 0x8000000000000000ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c1, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c2, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c1, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c2, msb);
            } else if (fault_mode == 11) {
                /* forged_tag_a_bypass_test */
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
                /*
                 * non_peelable_3d_hexagonal_6word_cycle:
                 * FAILS v9.9, v10.0, AND v10.1 3D-diagonal peeling;
                 * REPAIRED 6/6 by v10.2 Step 4b (6 unique degree-1 anti-diagonals)!
                 */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hr1 = (hr0 + 1) % N;
                int32_t hr2 = (hr0 + 3) % N;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t hc1 = (hc0 + 1) % K_live;
                int32_t hc2 = (hc0 + 3) % K_live;

                uint64_t m1 = nonzero_mask(0x6001112223334445ULL);
                uint64_t m2 = nonzero_mask(0x6002223334445556ULL);
                uint64_t m3 = nonzero_mask(0x6003334445556667ULL);
                uint64_t m4 = nonzero_mask(0x6004445556667778ULL);
                uint64_t m5 = nonzero_mask(0x6005556667778889ULL);
                uint64_t m6 = nonzero_mask(0x600666777888999AULL);

                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr0, hc1, m1);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr0, hc2, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr1, hc0, m3);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr1, hc2, m4);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr2, hc0, m5);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr2, hc1, m6);
            } else if (fault_mode == 14) {
                /*
                 * full_rank_4d_2core_gf2_burst (NEW in v10.2!):
                 * 10-word 5x5 full-rank 4D hypergraph 2-core:
                 *   {(0,2),(0,3),(1,3),(1,4),(2,0),(2,4),(3,0),(3,1),(4,1),(4,2)}
                 * Every active row (5), col (5), diag (5) has degree 2; anti-diags (4) have
                 * degrees {2,3,3,2} -> stalls 4D peeling completely (0 cells peeled), yet
                 * V=10, eqs=19, rank_GF2(H)=10 == V -> solved 10/10 by Step 5 GF(2)!
                 */
                static const int32_t dr[10] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
                static const int32_t dc[10] = {2, 3, 3, 4, 0, 4, 0, 1, 1, 2};
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t k = 0; k < 10; ++k) {
                    int32_t rr = (hr0 + dr[k]) % N;
                    int32_t cc = (hc0 + dc[k]) % K_live;
                    uint64_t m = nonzero_mask(0x7001122334455667ULL ^ ((uint64_t)(k + 1) * 0x9E3779B97F4A7C15ULL));
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, m);
                }
            } else if (fault_mode == 15) {
                /*
                 * non_solvable_4d_octagonal_8word_kernel (NEW in v10.2!):
                 * 8-word 4x4 octagon {(0,1),(0,2),(1,0),(1,3),(2,0),(2,3),(3,1),(3,2)}.
                 * Degree 2 on all 4 axes AND rank_GF2(H) == 7 < 8 (all-ones nullspace).
                 * Step 5 strictly rejects (rank < V) -> rep=0, det>=1, sil=0!
                 */
                static const int32_t dr[8] = {0, 0, 1, 1, 2, 2, 3, 3};
                static const int32_t dc[8] = {1, 2, 0, 3, 0, 3, 1, 2};
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t k = 0; k < 8; ++k) {
                    int32_t rr = (hr0 + dr[k]) % N;
                    int32_t cc = (hc0 + dc[k]) % K_live;
                    uint64_t m = nonzero_mask(0x8001122334455667ULL ^ ((uint64_t)(k + 1) * 0xBF58476D1CE4E5B9ULL));
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, m);
                }
            }
        } else if (fault_mode == 16 && ep >= 7 && ep < 15) {
            /*
             * mixed_4d_cycle_storm: 8 consecutive epochs (ep=7..14):
             *   Even k (ep=7,9,11,13): 6-word 3D hexagonal cycle (4 * 6 = 24 words).
             *   Odd  k (ep=8,10,12,14): 4-word 2x2 colliding cycle (4 * 4 = 16 words).
             * Total = 40 corrupted words across 8 burst events.
             *   - k=1 (ep=8) and k=3 (ep=10) are disjoint 4-word 2x2 cycles whose union forms
             *     the 8-word 4x4 octagonal rank-deficient kernel when unscrubbed under s8!
             *   - v9.9 / v10.0 / v10.1 (s1): FAIL on 6-word 3D hexagonal cycles.
             *   - v10.2 s8: repairs ep=7 (6 words), then ep=8..14 accumulate the 4D octagonal kernel -> FAILS.
             *   - v10.2 s1 & adaptive_auto_omp_v2: repair 40/40 words (8/8 events), ora=1, det=0, sil=0!
             */
            int32_t k = ep - 7;
            int32_t c_base = 0;
            if ((k & 1) == 0) {
                int32_t hr0 = (N / 4 + (k >> 1) * 5) % N;
                int32_t hr1 = (hr0 + 1) % N;
                int32_t hr2 = (hr0 + 3) % N;
                int32_t hc0 = c_base;
                int32_t hc1 = (hc0 + 1) % K_live;
                int32_t hc2 = (hc0 + 3) % K_live;
                uint64_t m1 = nonzero_mask(0x6101000000000001ULL ^ ((uint64_t)k << 16));
                uint64_t m2 = nonzero_mask(0x6102000000000002ULL ^ ((uint64_t)k << 16));
                uint64_t m3 = nonzero_mask(0x6103000000000003ULL ^ ((uint64_t)k << 16));
                uint64_t m4 = nonzero_mask(0x6104000000000004ULL ^ ((uint64_t)k << 16));
                uint64_t m5 = nonzero_mask(0x6105000000000005ULL ^ ((uint64_t)k << 16));
                uint64_t m6 = nonzero_mask(0x6106000000000006ULL ^ ((uint64_t)k << 16));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr0, hc1, m1);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr0, hc2, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr1, hc0, m3);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr1, hc2, m4);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr2, hc0, m5);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr2, hc1, m6);
            } else {
                int32_t r0_oct = (3 * N) / 4;
                int32_t r1, r2, ca, cb_i;
                if (k == 1) {
                    r1 = r0_oct % N;
                    r2 = (r0_oct + 3) % N;
                    ca = (c_base + 1) % K_live;
                    cb_i = (c_base + 2) % K_live;
                } else if (k == 3) {
                    r1 = (r0_oct + 1) % N;
                    r2 = (r0_oct + 2) % N;
                    ca = c_base;
                    cb_i = (c_base + 3) % K_live;
                } else {
                    r1 = (r0_oct + 4 + k) % N;
                    r2 = (r1 + 2) % N;
                    ca = c_base;
                    cb_i = (c_base + 3) % K_live;
                }
                uint64_t m1 = nonzero_mask(0xCAFEBABE00000001ULL ^ ((uint64_t)k << 8));
                uint64_t m2 = nonzero_mask(0xDEADBEEF00000002ULL ^ ((uint64_t)k << 8));
                if (m1 == m2) m2 ^= 1ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, m1);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, ca, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, cb_i, m1);
            }
        }

        /* 3. Fused Single-Pass Scrub (static or reactive Adaptive_S8_S1 with AUTO-OMP-v2) */
        epochs_since_scrub++;
        int32_t do_scrub = 0;
        if (is_adaptive) {
            do_scrub = (epochs_since_scrub >= cur_iv || ep == epochs - 1);
        } else {
            do_scrub = ((ep + 1) % scrub_interval == 0 || ep == epochs - 1);
        }

        if (do_scrub) {
            scrub_count++;
            epochs_since_scrub = 0;

            /* Contention-Aware AUTO-OMP-v2 thread dispatch:
             * 1T at <8 MB OR when cur_iv == 1 (continuous-scrub storm/s1 regime);
             * eff_threads at >=8 MB when cur_iv >= 2. */
            int32_t cur_scrub_threads = 1;
            if (auto_omp_v2 && state_bytes >= OMP_SCRUB_MIN_BYTES && n_rblk >= 8 && cur_iv >= 2) {
                cur_scrub_threads = eff_threads;
            }

            int32_t bad_rows[MAX_BAD];
            int32_t bad_cols[MAX_BAD];
            int32_t bad_r_cnt = 0;
            int32_t bad_c_cnt = 0;
            int32_t bad_d_cnt = 0;
            int32_t bad_a_cnt = 0;
            int32_t bad_tag_cnt = 0;

            if (!use_aosoa) {
                memset(e_col, 0, k_bytes_alloc);
                for (int32_t i = 0; i < N; ++i) {
                    const uint64_t * restrict row = state + (size_t)i * (size_t)K_live;
                    uint64_t rp = 0ULL, ws = 0ULL;
                    for (int32_t p = 0; p < K_live; ++p) {
                        uint64_t v = row[p];
                        rp ^= v;
                        e_col[p] ^= v;
                        ws += v * W[p];
                    }
                    uint64_t syn = rp ^ row_p[i];
                    e_row[i] = syn;
                    if (syn != 0ULL) {
                        if (bad_r_cnt < MAX_BAD) bad_rows[bad_r_cnt] = i;
                        bad_r_cnt++;
                    }
                    uint8_t tb = (ws != row_tag_a[i]) ? 1U : 0U;
                    tag_bad_row[i] = tb;
                    bad_tag_cnt += (int32_t)tb;
                }
            } else {
                if (tier == 4) {
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                        scrub_rp, scrub_tag_a, scrub_tag_b, e_col, e_diag, e_anti,
                        tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride, 1
                    );
                } else {
#ifdef __AVX512IFMA__
                    aosoa_pass_dual_avx512(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                        KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
                        e_col_vec_all, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride,
                        scrub_rp, scrub_tag_a, scrub_tag_b, e_col, e_diag, e_anti,
                        cur_scrub_threads
                    );
#else
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                        scrub_rp, scrub_tag_a, scrub_tag_b, e_col, e_diag, e_anti,
                        tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride, cur_scrub_threads
                    );
#endif
                }
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t syn = scrub_rp[i] ^ row_p[i];
                    e_row[i] = syn;
                    if (syn != 0ULL) {
                        if (bad_r_cnt < MAX_BAD) bad_rows[bad_r_cnt] = i;
                        bad_r_cnt++;
                    }
                    uint8_t tb = (scrub_tag_a[i] != row_tag_a[i] || scrub_tag_b[i] != row_tag_b[i]) ? 1U : 0U;
                    tag_bad_row[i] = tb;
                    bad_tag_cnt += (int32_t)tb;
                }
            }

            for (int32_t p = 0; p < K_live; ++p) {
                e_col[p] ^= col_p[p];
                if (e_col[p] != 0ULL) {
                    if (bad_c_cnt < MAX_BAD) bad_cols[bad_c_cnt] = p;
                    bad_c_cnt++;
                }
            }
            if (use_3d_diag) {
                for (int32_t d = 0; d < K_live; ++d) {
                    e_diag[d] ^= diag_p[d];
                    if (e_diag[d] != 0ULL) bad_d_cnt++;
                }
            }
            if (use_4d_anti) {
                for (int32_t a = 0; a < K_live; ++a) {
                    e_anti[a] ^= anti_p[a];
                    if (e_anti[a] != 0ULL) bad_a_cnt++;
                }
            }
            traffic_bytes += state_bytes;

            int32_t anomaly_seen = (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_d_cnt > 0 || bad_a_cnt > 0 || bad_tag_cnt > 0);

            if (!use_peel) {
                /* Single-word ECC only (Tier 0 and Tier 1 v9.9 baseline) */
                if (bad_r_cnt == 1 && bad_c_cnt == 1 && bad_tag_cnt <= 1 &&
                    e_row[bad_rows[0]] == e_col[bad_cols[0]]) {
                    int32_t br = bad_rows[0];
                    int32_t bc = bad_cols[0];
                    uint64_t bad_val = read_word(state, aosoa, use_aosoa, K_live, n_cblk, br, bc);
                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, br, bc, bad_val ^ e_row[br]);
                    int32_t ok = 0;
                    int32_t untouched_bad = bad_tag_cnt - (int32_t)tag_bad_row[br];
                    if (untouched_bad == 0) {
                        if (tier == 0) {
                            const uint64_t * restrict row = state + (size_t)br * (size_t)K_live;
                            uint64_t recheck = 0ULL;
                            for (int32_t p = 0; p < K_live; ++p) recheck += row[p] * W[p];
                            ok = (recheck == row_tag_a[br]);
                        } else {
                            uint64_t ra = 0ULL, rb_t = 0ULL;
                            aosoa_row_dual_m61_only_scalar(
                                aosoa, n_cblk, br,
                                KL_a, KH_a, Kpad_a[br], KL_b, KH_b, Kpad_b[br], K_live, &ra, &rb_t
                            );
                            ok = (ra == row_tag_a[br] && rb_t == row_tag_b[br]);
                        }
                    }
                    if (ok) {
                        faults_repaired++;
                        burst_events_repaired++;
                    } else {
                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, br, bc, bad_val);
                        uncorrectable_detected++;
                    }
                } else if (anomaly_seen) {
                    uncorrectable_detected++;
                }
            } else if (anomaly_seen) {
                /*
                 * Iterative 2D / 3D / 4D Peeling + Step 5 Bounded 64-Bit-Parallel GF(2) Solver
                 * with 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate.
                 */
                if (bad_r_cnt > 0 && bad_c_cnt > 0 &&
                    bad_r_cnt <= MAX_BAD && bad_c_cnt <= MAX_BAD) {
                    int32_t active_r[MAX_BAD];
                    int32_t active_c[MAX_BAD];
                    int32_t rem_r = bad_r_cnt;
                    int32_t rem_c = bad_c_cnt;
                    for (int32_t idx = 0; idx < rem_r; ++idx) active_r[idx] = bad_rows[idx];
                    for (int32_t idx = 0; idx < rem_c; ++idx) active_c[idx] = bad_cols[idx];

                    UndoEntry undo_log[MAX_UNDO];
                    int32_t undo_cnt = 0;
                    int32_t used_gf2_this_scrub = 0;

                    while (rem_r > 0 && rem_c > 0) {
                        int32_t progress = 0;

                        /* Step 1a: Unique Syndrome Match (3D/4D-verified when enabled) */
                        for (int32_t ri = 0; ri < rem_r; ++ri) {
                            int32_t r = active_r[ri];
                            uint64_t mr = e_row[r];
                            int32_t cnt_r = 0;
                            for (int32_t ri2 = 0; ri2 < rem_r; ++ri2) {
                                if (e_row[active_r[ri2]] == mr) cnt_r++;
                            }
                            if (cnt_r != 1) continue;

                            int32_t cnt_c = 0;
                            int32_t match_ci = -1;
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                if (e_col[active_c[ci]] == mr) {
                                    cnt_c++;
                                    match_ci = ci;
                                }
                            }
                            if (cnt_c == 1 && undo_cnt < MAX_UNDO) {
                                int32_t c = active_c[match_ci];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                if (use_3d_diag && e_diag[(r + c) % K_live] != mr) continue;
                                if (use_4d_anti && e_anti[anti_idx(r, c, K_live)] != mr) continue;
                                uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                undo_log[undo_cnt].r = r;
                                undo_log[undo_cnt].c = c;
                                undo_log[undo_cnt].old_val = oldv;
                                undo_cnt++;
                                write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                e_row[r] = 0ULL;
                                e_col[c] = 0ULL;
                                if (use_3d_diag) e_diag[(r + c) % K_live] ^= mr;
                                if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mr;
                                active_r[ri] = active_r[--rem_r];
                                active_c[match_ci] = active_c[--rem_c];
                                progress = 1;
                                break;
                            }
                        }
                        if (progress) continue;

                        /* Step 2: Horizontal Single-Row Burst Collapse */
                        if (rem_r == 1 && rem_c >= 1) {
                            int32_t r = active_r[0];
                            uint64_t xsum = 0ULL;
                            int32_t any_peeled = 0;
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                int32_t c = active_c[ci];
                                xsum ^= e_col[c];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) any_peeled = 1;
                            }
                            if (!any_peeled && xsum == e_row[r] && undo_cnt + rem_c <= MAX_UNDO) {
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    int32_t c = active_c[ci];
                                    uint64_t mc = e_col[c];
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt].r = r;
                                    undo_log[undo_cnt].c = c;
                                    undo_log[undo_cnt].old_val = oldv;
                                    undo_cnt++;
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mc);
                                    e_col[c] = 0ULL;
                                    if (use_3d_diag) e_diag[(r + c) % K_live] ^= mc;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mc;
                                }
                                e_row[r] = 0ULL;
                                rem_r = 0;
                                rem_c = 0;
                                progress = 1;
                                break;
                            }
                        }

                        /* Step 3: Vertical Single-Column Burst Collapse */
                        if (rem_c == 1 && rem_r >= 1) {
                            int32_t c = active_c[0];
                            uint64_t xsum = 0ULL;
                            int32_t any_peeled = 0;
                            for (int32_t ri = 0; ri < rem_r; ++ri) {
                                int32_t r = active_r[ri];
                                xsum ^= e_row[r];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) any_peeled = 1;
                            }
                            if (!any_peeled && xsum == e_col[c] && undo_cnt + rem_r <= MAX_UNDO) {
                                for (int32_t ri = 0; ri < rem_r; ++ri) {
                                    int32_t r = active_r[ri];
                                    uint64_t mr = e_row[r];
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt].r = r;
                                    undo_log[undo_cnt].c = c;
                                    undo_log[undo_cnt].old_val = oldv;
                                    undo_cnt++;
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                    e_row[r] = 0ULL;
                                    if (use_3d_diag) e_diag[(r + c) % K_live] ^= mr;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mr;
                                }
                                e_col[c] = 0ULL;
                                rem_r = 0;
                                rem_c = 0;
                                progress = 1;
                                break;
                            }
                        }

                        /* Step 4a: 3D Main-Diagonal Peel */
                        if (!progress && use_3d_diag && undo_cnt < MAX_UNDO) {
                            for (int32_t ri = 0; ri < rem_r && !progress; ++ri) {
                                int32_t r = active_r[ri];
                                for (int32_t ci = 0; ci < rem_c && !progress; ++ci) {
                                    int32_t c = active_c[ci];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    int32_t d = (r + c) % K_live;
                                    uint64_t md = e_diag[d];
                                    if (md == 0ULL) continue;

                                    int32_t d_cnt = 0;
                                    for (int32_t ri2 = 0; ri2 < rem_r && d_cnt <= 1; ++ri2) {
                                        int32_t r2 = active_r[ri2];
                                        for (int32_t ci2 = 0; ci2 < rem_c && d_cnt <= 1; ++ci2) {
                                            int32_t c2 = active_c[ci2];
                                            if ((r2 + c2) % K_live == d &&
                                                !is_already_peeled(undo_log, undo_cnt, r2, c2)) {
                                                d_cnt++;
                                            }
                                        }
                                    }

                                    if (d_cnt == 1) {
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt].r = r;
                                        undo_log[undo_cnt].c = c;
                                        undo_log[undo_cnt].old_val = oldv;
                                        undo_cnt++;
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ md);
                                        e_row[r] ^= md;
                                        e_col[c] ^= md;
                                        e_diag[d] = 0ULL;
                                        if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= md;
                                        if (e_row[r] == 0ULL) {
                                            active_r[ri] = active_r[--rem_r];
                                        }
                                        if (e_col[c] == 0ULL) {
                                            active_c[ci] = active_c[--rem_c];
                                        }
                                        progress = 1;
                                    }
                                }
                            }
                        }
                        if (progress) continue;

                        /* Step 4b: 4D Anti-Diagonal Peel (NEW in v10.2!) */
                        if (!progress && use_4d_anti && undo_cnt < MAX_UNDO) {
                            for (int32_t ri = 0; ri < rem_r && !progress; ++ri) {
                                int32_t r = active_r[ri];
                                for (int32_t ci = 0; ci < rem_c && !progress; ++ci) {
                                    int32_t c = active_c[ci];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    int32_t a = anti_idx(r, c, K_live);
                                    uint64_t ma = e_anti[a];
                                    if (ma == 0ULL) continue;

                                    int32_t a_cnt = 0;
                                    for (int32_t ri2 = 0; ri2 < rem_r && a_cnt <= 1; ++ri2) {
                                        int32_t r2 = active_r[ri2];
                                        for (int32_t ci2 = 0; ci2 < rem_c && a_cnt <= 1; ++ci2) {
                                            int32_t c2 = active_c[ci2];
                                            if (anti_idx(r2, c2, K_live) == a &&
                                                !is_already_peeled(undo_log, undo_cnt, r2, c2)) {
                                                a_cnt++;
                                            }
                                        }
                                    }

                                    if (a_cnt == 1) {
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt].r = r;
                                        undo_log[undo_cnt].c = c;
                                        undo_log[undo_cnt].old_val = oldv;
                                        undo_cnt++;
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ ma);
                                        e_row[r] ^= ma;
                                        e_col[c] ^= ma;
                                        e_diag[(r + c) % K_live] ^= ma;
                                        e_anti[a] = 0ULL;
                                        if (e_row[r] == 0ULL) {
                                            active_r[ri] = active_r[--rem_r];
                                        }
                                        if (e_col[c] == 0ULL) {
                                            active_c[ci] = active_c[--rem_c];
                                        }
                                        progress = 1;
                                    }
                                }
                            }
                        }
                        if (progress) continue;

                        /* Step 1b: 2D fallback unique syndrome match */
                        if (use_3d_diag) {
                            for (int32_t ri = 0; ri < rem_r; ++ri) {
                                int32_t r = active_r[ri];
                                uint64_t mr = e_row[r];
                                int32_t cnt_r = 0;
                                for (int32_t ri2 = 0; ri2 < rem_r; ++ri2) {
                                    if (e_row[active_r[ri2]] == mr) cnt_r++;
                                }
                                if (cnt_r != 1) continue;

                                int32_t cnt_c = 0;
                                int32_t match_ci = -1;
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    if (e_col[active_c[ci]] == mr) {
                                        cnt_c++;
                                        match_ci = ci;
                                    }
                                }
                                if (cnt_c == 1 && undo_cnt < MAX_UNDO) {
                                    int32_t c = active_c[match_ci];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt].r = r;
                                    undo_log[undo_cnt].c = c;
                                    undo_log[undo_cnt].old_val = oldv;
                                    undo_cnt++;
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                    e_row[r] = 0ULL;
                                    e_col[c] = 0ULL;
                                    e_diag[(r + c) % K_live] ^= mr;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mr;
                                    active_r[ri] = active_r[--rem_r];
                                    active_c[match_ci] = active_c[--rem_c];
                                    progress = 1;
                                    break;
                                }
                            }
                        }

                        if (!progress) break;
                    }

                    /* Step 5 (NEW in v10.2!): Bounded 64-Bit-Parallel GF(2) Gaussian Elimination Fallback */
                    if (use_4d_anti && rem_r > 0 && rem_c > 0) {
                        int32_t cand_r[MAX_GF2_VARS];
                        int32_t cand_c[MAX_GF2_VARS];
                        int32_t V = 0;
                        int32_t too_many = 0;

                        for (int32_t ri = 0; ri < rem_r && !too_many; ++ri) {
                            int32_t r = active_r[ri];
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                int32_t c = active_c[ci];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                int32_t d = (r + c) % K_live;
                                int32_t a = anti_idx(r, c, K_live);
                                if (e_diag[d] != 0ULL && e_anti[a] != 0ULL) {
                                    if (V < MAX_GF2_VARS) {
                                        cand_r[V] = r;
                                        cand_c[V] = c;
                                        V++;
                                    } else {
                                        too_many = 1;
                                        break;
                                    }
                                }
                            }
                        }

                        if (!too_many && V >= 1 && V <= MAX_GF2_VARS) {
                            uint32_t row_mask[MAX_GF2_EQ];
                            uint64_t rhs[MAX_GF2_EQ];
                            int32_t n_eq = 0;

                            /* Active row equations */
                            for (int32_t ri = 0; ri < rem_r && n_eq < MAX_GF2_EQ; ++ri) {
                                int32_t r = active_r[ri];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) {
                                    if (cand_r[j] == r) mask |= (1U << j);
                                }
                                row_mask[n_eq] = mask;
                                rhs[n_eq] = e_row[r];
                                n_eq++;
                            }
                            /* Active col equations */
                            for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF2_EQ; ++ci) {
                                int32_t c = active_c[ci];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) {
                                    if (cand_c[j] == c) mask |= (1U << j);
                                }
                                row_mask[n_eq] = mask;
                                rhs[n_eq] = e_col[c];
                                n_eq++;
                            }
                            /* Unique nonzero diagonal equations among candidates */
                            int32_t uniq_d[MAX_GF2_VARS];
                            int32_t n_ud = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t d = (cand_r[j] + cand_c[j]) % K_live;
                                int32_t seen = 0;
                                for (int32_t u = 0; u < n_ud; ++u) {
                                    if (uniq_d[u] == d) { seen = 1; break; }
                                }
                                if (!seen) uniq_d[n_ud++] = d;
                            }
                            for (int32_t u = 0; u < n_ud && n_eq < MAX_GF2_EQ; ++u) {
                                int32_t d = uniq_d[u];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) {
                                    if ((cand_r[j] + cand_c[j]) % K_live == d) mask |= (1U << j);
                                }
                                row_mask[n_eq] = mask;
                                rhs[n_eq] = e_diag[d];
                                n_eq++;
                            }
                            /* Unique nonzero anti-diagonal equations among candidates */
                            int32_t uniq_a[MAX_GF2_VARS];
                            int32_t n_ua = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t a = anti_idx(cand_r[j], cand_c[j], K_live);
                                int32_t seen = 0;
                                for (int32_t u = 0; u < n_ua; ++u) {
                                    if (uniq_a[u] == a) { seen = 1; break; }
                                }
                                if (!seen) uniq_a[n_ua++] = a;
                            }
                            for (int32_t u = 0; u < n_ua && n_eq < MAX_GF2_EQ; ++u) {
                                int32_t a = uniq_a[u];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) {
                                    if (anti_idx(cand_r[j], cand_c[j], K_live) == a) mask |= (1U << j);
                                }
                                row_mask[n_eq] = mask;
                                rhs[n_eq] = e_anti[a];
                                n_eq++;
                            }

                            /* Exact GF(2) Gauss-Jordan elimination across all 64 bits in parallel */
                            int32_t rank = 0;
                            for (int32_t col = 0; col < V; ++col) {
                                uint32_t bit = 1U << col;
                                int32_t piv = -1;
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (row_mask[e] & bit) {
                                        piv = e;
                                        break;
                                    }
                                }
                                if (piv < 0) continue;
                                if (piv != rank) {
                                    uint32_t tm = row_mask[rank]; row_mask[rank] = row_mask[piv]; row_mask[piv] = tm;
                                    uint64_t tr = rhs[rank]; rhs[rank] = rhs[piv]; rhs[piv] = tr;
                                }
                                for (int32_t e = 0; e < n_eq; ++e) {
                                    if (e != rank && (row_mask[e] & bit)) {
                                        row_mask[e] ^= row_mask[rank];
                                        rhs[e] ^= rhs[rank];
                                    }
                                }
                                rank++;
                            }

                            /* Strict full-column-rank + consistency check (zero guessing on nullspaces!) */
                            int32_t consistent = (rank == V);
                            if (consistent) {
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (row_mask[e] != 0U || rhs[e] != 0ULL) {
                                        consistent = 0;
                                        break;
                                    }
                                }
                            }

                            if (consistent) {
                                int32_t nz_cnt = 0;
                                for (int32_t j = 0; j < V; ++j) {
                                    if (rhs[j] != 0ULL) nz_cnt++;
                                }
                                if (nz_cnt > 0 && undo_cnt + nz_cnt <= MAX_UNDO) {
                                    for (int32_t j = 0; j < V; ++j) {
                                        uint64_t xj = rhs[j];
                                        if (xj == 0ULL) continue;
                                        int32_t r = cand_r[j];
                                        int32_t c = cand_c[j];
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt].r = r;
                                        undo_log[undo_cnt].c = c;
                                        undo_log[undo_cnt].old_val = oldv;
                                        undo_cnt++;
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ xj);
                                        e_row[r] ^= xj;
                                        e_col[c] ^= xj;
                                        e_diag[(r + c) % K_live] ^= xj;
                                        e_anti[anti_idx(r, c, K_live)] ^= xj;
                                    }
                                    int32_t new_rem_r = 0;
                                    for (int32_t ri = 0; ri < rem_r; ++ri) {
                                        if (e_row[active_r[ri]] != 0ULL) active_r[new_rem_r++] = active_r[ri];
                                    }
                                    rem_r = new_rem_r;
                                    int32_t new_rem_c = 0;
                                    for (int32_t ci = 0; ci < rem_c; ++ci) {
                                        if (e_col[active_c[ci]] != 0ULL) active_c[new_rem_c++] = active_c[ci];
                                    }
                                    rem_c = new_rem_c;
                                    used_gf2_this_scrub = 1;
                                }
                            }
                        }
                    }

                    /* Verify all e_diag[d] == 0 and e_anti[a] == 0 when enabled */
                    int32_t diag_all_zero = 1;
                    if (use_3d_diag) {
                        for (int32_t d = 0; d < K_live; ++d) {
                            if (e_diag[d] != 0ULL) {
                                diag_all_zero = 0;
                                break;
                            }
                        }
                    }
                    int32_t anti_all_zero = 1;
                    if (use_4d_anti) {
                        for (int32_t a = 0; a < K_live; ++a) {
                            if (e_anti[a] != 0ULL) {
                                anti_all_zero = 0;
                                break;
                            }
                        }
                    }

                    /* 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate */
                    int32_t committed = 0;
                    if (rem_r == 0 && rem_c == 0 && diag_all_zero && anti_all_zero && undo_cnt > 0) {
                        int32_t touched_rows[MAX_BAD];
                        int32_t touched_cnt = 0;
                        for (int32_t u = 0; u < undo_cnt; ++u) {
                            int32_t r = undo_log[u].r;
                            int32_t seen = 0;
                            for (int32_t t = 0; t < touched_cnt; ++t) {
                                if (touched_rows[t] == r) {
                                    seen = 1;
                                    break;
                                }
                            }
                            if (!seen && touched_cnt < MAX_BAD) {
                                touched_rows[touched_cnt++] = r;
                            }
                        }

                        int32_t all_ok = 1;
                        int32_t touched_bad_tags = 0;
                        for (int32_t t = 0; t < touched_cnt; ++t) {
                            int32_t r = touched_rows[t];
                            if (tag_bad_row[r]) touched_bad_tags++;
                            uint64_t ra = 0ULL, rb_t = 0ULL;
                            aosoa_row_dual_m61_only_scalar(
                                aosoa, n_cblk, r,
                                KL_a, KH_a, Kpad_a[r], KL_b, KH_b, Kpad_b[r], K_live, &ra, &rb_t
                            );
                            if (ra != row_tag_a[r] || rb_t != row_tag_b[r]) {
                                all_ok = 0;
                                break;
                            }
                        }

                        if (all_ok && touched_bad_tags == bad_tag_cnt) {
                            committed = 1;
                            faults_repaired += undo_cnt;
                            burst_events_repaired++;
                            if (used_gf2_this_scrub) gf2_solves++;
                        }
                    }

                    if (!committed) {
                        for (int32_t u = undo_cnt - 1; u >= 0; --u) {
                            write_word(state, aosoa, use_aosoa, K_live, n_cblk,
                                       undo_log[u].r, undo_log[u].c, undo_log[u].old_val);
                        }
                        uncorrectable_detected++;
                    }
                } else {
                    uncorrectable_detected++;
                }
            }

            /* Reactive Adaptive_S8_S1 state machine */
            if (is_adaptive) {
                if (anomaly_seen) {
                    cur_iv = 1;
                    clean_streak = 0;
                } else {
                    clean_streak++;
                    if (clean_streak >= 2 && cur_iv < 8) {
                        cur_iv *= 2;
                        if (cur_iv > 8) cur_iv = 8;
                        clean_streak = 0;
                    }
                }
            }
        }
    }

    double t1 = now_us();

    /* SplitMix64 avalanche digest in canonical row-major order */
    uint64_t h = 0xcbf29ce484222325ULL;
    if (use_aosoa) {
        for (int32_t i = 0; i < N; ++i) {
            size_t rb = (size_t)(i >> 3);
            size_t r = (size_t)(i & 7);
            size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
            for (int32_t p = 0; p < K_live; ++p) {
                size_t cb = (size_t)(p >> 3);
                size_t c = (size_t)(p & 7);
                h = splitmix64(h ^ aosoa[rb_base + cb * 64ULL + c * 8ULL]);
            }
        }
    } else {
        for (size_t idx = 0; idx < n_words; ++idx) {
            h = splitmix64(h ^ state[idx]);
        }
    }

    free(state); free(aosoa); free(row_p); free(row_tag_a); free(row_tag_b);
    free(col_p); free(diag_p); free(anti_p); free(e_row); free(e_col);
    free(e_diag); free(e_anti); free(tag_bad_row);
    free(scrub_rp); free(scrub_tag_a); free(scrub_tag_b); free(W);
    free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
    free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
    free(stale_row); free(tl_dirty_acc); free(tl_col_xor_scalar);
    free(tl_diag_xor_buf); free(tl_anti_xor_buf);
    free(e_col_vec_all);

    out->elapsed_us = t1 - t0;
    out->output_digest = h;
    out->ecc_meta_bytes = ecc_meta_bytes;
    out->traffic_bytes = traffic_bytes;
    out->faults_repaired = faults_repaired;
    out->burst_events_repaired = burst_events_repaired;
    out->uncorrectable_detected = uncorrectable_detected;
    out->gf2_solves = gf2_solves;
    out->scrub_count = scrub_count;
    out->rekey_count = rekey_count;
    out->avx512_ifma_used = avx512_used;
    out->aosoa_used = use_aosoa;
    out->rekey_used = use_rekey;
    out->peel_used = use_peel;
    out->diag_3d_used = use_3d_diag;
    out->anti_4d_used = use_4d_anti;
    out->auto_omp_v2_used = auto_omp_v2;
    out->threads_used = threads_used;
    out->auth_bits = is_dual ? 122 : 0;
    return 0;
}
