#include "gno_v104_math_scalar.h"
#include "gno_v104_avx512_gfni.h"

int gno_v104_run_6d_aesinv_rs(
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
    GF256RS6DResult *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0 || scrub_interval <= 0) return -1;
    if (tier < 0 || tier > 13 || fault_mode < 0 || fault_mode > 23) return -1;
    if (!X_init || !out) return -1;

    /*
     * Tiers:
     *   0 = v99_single (legacy unkeyed 64-bit weighted-sum)
     *   1 = v99_aosoa_dual_122b (single-word ECC, 122-bit Dual-M61)
     *   2 = v100_2d_peel (2D peeling + line-burst)
     *   3 = v101_3d_diag (3D main-diagonal peeling)
     *   4 = v102_4d_gf2 (4D anti-diagonal + Step 5 GF(2), AVX-512 IFMA 1T)
     *   5 = v103_5d_gf256_scalar (5D GF(2^8) weighted-col + Step 6 GF(2^8), scalar 1T)
     *   6 = v103_5d_gf256_gfni_1T (5D GF(2^8) + AVX-512 GFNI 1T)
     *   7 = v103_5d_gf256_auto_omp_v2 (5D GF(2^8) + GFNI + Contention-Aware AUTO-OMP-v2)
     *   8 = v103_5d_gf256_adaptive_auto_omp_v2 (5D GF(2^8) + GFNI + AUTO-OMP-v2 + Adaptive_S8_S1)
     */
    const int32_t is_dual = (tier >= 1);
    const int32_t use_aosoa = (tier >= 1);
    const int32_t want_ifma = (tier == 1 || tier == 2 || tier == 3 || tier == 4 ||
                               tier == 6 || tier == 7 || tier == 8 ||
                               tier == 9 || tier >= 11);
    const int32_t use_rekey = (tier >= 1);
    const int32_t use_peel = (tier >= 2);
    const int32_t use_3d_diag = (tier >= 3);
    const int32_t use_4d_anti = (tier >= 4);
    const int32_t use_5d_gf256 = (tier >= 5);
    const int32_t use_6d_wrow = (tier >= 9);
    const int32_t use_aesinv = (tier >= 10);
    const int32_t auto_omp_v2 = (tier == 7 || tier == 8 || tier >= 12);
    const int32_t is_adaptive = (tier == 8 || tier == 13);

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
    uint64_t * restrict wcol_p = use_5d_gf256 ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict wrow_p = use_6d_wrow ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict e_row = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict e_col = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict e_diag = use_3d_diag ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint64_t * restrict e_anti = use_4d_anti ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint64_t * restrict e_wcol = use_5d_gf256 ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict e_wrow = use_6d_wrow ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint8_t * restrict w_row = use_5d_gf256 ? (uint8_t *)aligned_alloc(64, round_up_64((size_t)N_pad)) : NULL;
    uint8_t * restrict w_col = use_6d_wrow ? (uint8_t *)aligned_alloc(64, round_up_64((size_t)K_pad)) : NULL;
#ifdef __AVX512IFMA__
    __m512i * restrict w_row_vec = (use_5d_gf256 && want_ifma)
        ? (__m512i *)aligned_alloc(64, round_up_64((size_t)n_rblk * sizeof(__m512i))) : NULL;
#endif
    uint8_t * restrict tag_bad_row = (uint8_t *)aligned_alloc(64, round_up_64((size_t)N_pad));

    uint64_t * restrict scrub_rp = use_aosoa ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict scrub_wrow = use_6d_wrow ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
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
        ? (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_req_threads * (size_t)dirty_stride * sizeof(uint64_t))) : NULL;
    uint64_t * restrict tl_wcol_dirty_acc = (use_aosoa && use_5d_gf256 && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_req_threads * (size_t)dirty_stride * sizeof(uint64_t))) : NULL;
    uint64_t * restrict tl_col_xor_scalar = (use_aosoa && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_req_threads * (size_t)K_pad * sizeof(uint64_t))) : NULL;
    uint64_t * restrict tl_wcol_xor_scalar = (use_aosoa && use_5d_gf256 && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_req_threads * (size_t)K_pad * sizeof(uint64_t))) : NULL;
    uint64_t * restrict tl_diag_xor_buf = (use_aosoa && use_3d_diag && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_req_threads * (size_t)K_diag_stride * sizeof(uint64_t))) : NULL;
    uint64_t * restrict tl_anti_xor_buf = (use_aosoa && use_4d_anti && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_req_threads * (size_t)K_diag_stride * sizeof(uint64_t))) : NULL;
#ifdef __AVX512IFMA__
    __m512i * restrict e_col_vec_all = (want_ifma)
        ? (__m512i *)aligned_alloc(64, round_up_64((size_t)max_req_threads * (size_t)K_pad * sizeof(__m512i))) : NULL;
    __m512i * restrict e_wcol_vec_all = (want_ifma && use_5d_gf256)
        ? (__m512i *)aligned_alloc(64, round_up_64((size_t)max_req_threads * (size_t)K_pad * sizeof(__m512i))) : NULL;
#else
    void *e_col_vec_all = NULL;
    void *e_wcol_vec_all = NULL;
#endif

    if ((!use_aosoa && !state) || (use_aosoa && !aosoa) ||
        !row_p || !row_tag_a || (is_dual && !row_tag_b) || !col_p ||
        (use_3d_diag && (!diag_p || !e_diag)) ||
        (use_4d_anti && (!anti_p || !e_anti)) ||
        (use_5d_gf256 && (!wcol_p || !e_wcol || !w_row)) ||
        (use_6d_wrow && (!wrow_p || !e_wrow || !scrub_wrow || !w_col)) ||
        (use_aosoa && use_5d_gf256 && max_req_threads > 1 && (!tl_wcol_dirty_acc || !tl_wcol_xor_scalar)) ||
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
        free(col_p); free(diag_p); free(anti_p); free(wcol_p); free(wrow_p); free(e_wrow); free(scrub_wrow); free(w_col); free(e_row); free(e_col);
        free(e_diag); free(e_anti); free(e_wcol); free(w_row); free(tag_bad_row);
#ifdef __AVX512IFMA__
        free(w_row_vec);
#endif
        free(tl_wcol_dirty_acc); free(tl_wcol_xor_scalar); free(e_wcol_vec_all);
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
    uint8_t gf_pow[256];
    uint8_t gf_inv[256];
    uint8_t wrow_lut[255];
    uint8_t wcol_lut[255];
    gf256_init_tables(gf_pow, gf_inv);
    gf256_init_v104_weights(gf_pow, gf_inv, use_aesinv, wrow_lut, wcol_lut);
    if (use_5d_gf256) {
        memset(wcol_p, 0, k_bytes_alloc);
        memset(e_wcol, 0, k_bytes_alloc);
        memset(w_row, 0, round_up_64((size_t)N_pad));
        for (int32_t i = 0; i < N; ++i) {
            w_row[i] = wrow_lut[i % 255];
        }
        if (use_6d_wrow) {
            memset(wrow_p, 0, n_bytes_alloc);
            memset(e_wrow, 0, n_bytes_alloc);
            memset(scrub_wrow, 0, n_bytes_alloc);
            memset(w_col, 0, round_up_64((size_t)K_pad));
            for (int32_t p = 0; p < K_live; ++p) {
                w_col[p] = wcol_lut[p % 255];
            }
        }
#ifdef __AVX512IFMA__
        if (want_ifma && w_row_vec) {
            uint64_t wl[8] __attribute__((aligned(64)));
            for (int32_t rb = 0; rb < n_rblk; ++rb) {
                for (int32_t r = 0; r < 8; ++r) {
                    int32_t i = rb * 8 + r;
                    uint8_t wv = (i < N) ? w_row[i] : 0U;
                    wl[r] = 0x0101010101010101ULL * (uint64_t)wv;
                }
                w_row_vec[rb] = _mm512_load_si512((const void *)wl);
            }
        }
#endif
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
    } else if (!use_5d_gf256) {
        ecc_meta_bytes = (uint64_t)(3 * N + 3 * K_live) * 8ULL;
    } else if (!use_6d_wrow) {
        ecc_meta_bytes = (uint64_t)(3 * N + 4 * K_live) * 8ULL;
    } else {
        ecc_meta_bytes = (uint64_t)(4 * N + 4 * K_live) * 8ULL;
    }

    uint64_t traffic_bytes = 0ULL;
    int32_t faults_repaired = 0;
    int32_t burst_events_repaired = 0;
    int32_t uncorrectable_detected = 0;
    int32_t gf2_solves = 0;
    int32_t gf256_solves = 0;
    int32_t scrub_count = 0;
    int32_t rekey_count = 0;

    int32_t avx512_used = 0;
    int32_t gfni_used = 0;
#ifdef __AVX512IFMA__
    if (want_ifma) avx512_used = 1;
#ifdef __GFNI__
    if (want_ifma && use_5d_gf256) gfni_used = 1;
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
                rp ^= v;
                col_p[p] ^= v;
                ws += v * W[p];
            }
            row_p[i] = rp;
            row_tag_a[i] = ws;
        }
    } else if (!want_ifma) {
        aosoa_pass_dual_scalar(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
            row_p, row_tag_a, row_tag_b, col_p, diag_p, anti_p, wcol_p, wrow_p, w_row, w_col,
            tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf, tl_wcol_xor_scalar,
            K_pad, K_diag_stride, 1
        );
    } else {
#ifdef __AVX512IFMA__
        aosoa_pass_dual_avx512(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
            KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
            e_col_vec_all, e_wcol_vec_all, w_row_vec, w_col, tl_diag_xor_buf, tl_anti_xor_buf,
            K_pad, K_diag_stride,
            row_p, row_tag_a, row_tag_b, col_p, diag_p, anti_p, wcol_p, wrow_p, init_scrub_threads
        );
#else
        aosoa_pass_dual_scalar(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
            row_p, row_tag_a, row_tag_b, col_p, diag_p, anti_p, wcol_p, wrow_p, w_row, w_col,
            tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf, tl_wcol_xor_scalar,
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
        } else if (!want_ifma) {
            epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
            rekey_count++;
            traffic_bytes += (uint64_t)N * 32ULL;
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                uint64_t col_acc = dirty_col_update_aosoa_scalar(
                    aosoa, row_p, row_tag_a, row_tag_b, diag_p, anti_p, wcol_p, wrow_p, w_row, w_col,
                    N, K_live, n_rblk, n_cblk, p, base,
                    KL_a[p], KH_a[p], KL_b[p], KH_b[p]
                );
                col_p[p] ^= col_acc;
                traffic_bytes += (uint64_t)N * 16ULL;
            }
        } else {
#ifdef __AVX512IFMA__
            epoch_rekey_and_dirty_aosoa_avx512(
                aosoa, row_p, row_tag_a, row_tag_b, Kpad_a, Kpad_b, col_p, diag_p, anti_p, wcol_p, wrow_p, w_row_vec, w_col,
                KL_a, KH_a, KL_b, KH_b, N, K_live, n_rblk, n_cblk,
                ep, dirty_per_epoch, k1_a, k1_b, tl_dirty_acc, tl_wcol_dirty_acc,
                tl_diag_xor_buf, tl_anti_xor_buf, K_diag_stride, dirty_threads
            );
#else
            epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                uint64_t col_acc = dirty_col_update_aosoa_scalar(
                    aosoa, row_p, row_tag_a, row_tag_b, diag_p, anti_p, wcol_p, wrow_p, w_row, w_col,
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
#include "gno_v104_fault_inject.inc"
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
                if (!want_ifma) {
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                        scrub_rp, scrub_tag_a, scrub_tag_b, e_col, e_diag, e_anti, e_wcol, scrub_wrow, w_row, w_col,
                        tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf, tl_wcol_xor_scalar,
                        K_pad, K_diag_stride, 1
                    );
                } else {
#ifdef __AVX512IFMA__
                    aosoa_pass_dual_avx512(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                        KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
                        e_col_vec_all, e_wcol_vec_all, w_row_vec, w_col, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride,
                        scrub_rp, scrub_tag_a, scrub_tag_b, e_col, e_diag, e_anti, e_wcol, scrub_wrow,
                        cur_scrub_threads
                    );
#else
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                        scrub_rp, scrub_tag_a, scrub_tag_b, e_col, e_diag, e_anti, e_wcol, scrub_wrow, w_row, w_col,
                        tl_col_xor_scalar, tl_diag_xor_buf, tl_anti_xor_buf, tl_wcol_xor_scalar,
                        K_pad, K_diag_stride, cur_scrub_threads
                    );
#endif
                }
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t syn = scrub_rp[i] ^ row_p[i];
                    e_row[i] = syn;
                    uint64_t wsyn = 0ULL;
                    if (use_6d_wrow) {
                        wsyn = scrub_wrow[i] ^ wrow_p[i];
                        e_wrow[i] = wsyn;
                    }
                    if (syn != 0ULL || wsyn != 0ULL) {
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
            int32_t bad_w_cnt = 0;
            if (use_5d_gf256) {
                for (int32_t p = 0; p < K_live; ++p) {
                    e_wcol[p] ^= wcol_p[p];
                    if (e_wcol[p] != 0ULL) bad_w_cnt++;
                }
            }
            traffic_bytes += state_bytes;

            int32_t anomaly_seen = (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_d_cnt > 0 || bad_a_cnt > 0 || bad_w_cnt > 0 || bad_tag_cnt > 0);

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
                    int32_t used_gf256_this_scrub = 0;

                    while (rem_r > 0 && rem_c > 0) {
                        int32_t progress = 0;

#include "gno_v104_4d_peel.inc"
#include "gno_v104_gf256_solve.inc"
                    /* Verify all e_diag[d] == 0, e_anti[a] == 0, and e_wcol[p] == 0 when enabled */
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

                    int32_t wcol_all_zero = 1;
                    if (use_5d_gf256) {
                        for (int32_t p = 0; p < K_live; ++p) {
                            if (e_wcol[p] != 0ULL) {
                                wcol_all_zero = 0;
                                break;
                            }
                        }
                    }
                    int32_t wrow_all_zero = 1;
                    if (use_6d_wrow) {
                        for (int32_t i = 0; i < N; ++i) {
                            if (e_wrow[i] != 0ULL) {
                                wrow_all_zero = 0;
                                break;
                            }
                        }
                    }

                    /* 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate */
                    int32_t committed = 0;
                    if (rem_r == 0 && rem_c == 0 && diag_all_zero && anti_all_zero && wcol_all_zero && wrow_all_zero && undo_cnt > 0) {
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
                            if (used_gf256_this_scrub) gf256_solves++;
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
    free(col_p); free(diag_p); free(anti_p); free(wcol_p); free(wrow_p); free(e_wrow); free(scrub_wrow); free(w_col); free(e_row); free(e_col);
    free(e_diag); free(e_anti); free(e_wcol); free(w_row); free(tag_bad_row);
#ifdef __AVX512IFMA__
    free(w_row_vec);
#endif
    free(scrub_rp); free(scrub_tag_a); free(scrub_tag_b); free(W);
    free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
    free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
    free(stale_row); free(tl_dirty_acc); free(tl_wcol_dirty_acc); free(tl_col_xor_scalar);
    free(tl_wcol_xor_scalar); free(tl_diag_xor_buf); free(tl_anti_xor_buf);
    free(e_col_vec_all); free(e_wcol_vec_all);

    out->elapsed_us = t1 - t0;
    out->output_digest = h;
    out->ecc_meta_bytes = ecc_meta_bytes;
    out->traffic_bytes = traffic_bytes;
    out->faults_repaired = faults_repaired;
    out->burst_events_repaired = burst_events_repaired;
    out->uncorrectable_detected = uncorrectable_detected;
    out->gf2_solves = gf2_solves;
    out->gf256_solves = gf256_solves;
    out->scrub_count = scrub_count;
    out->rekey_count = rekey_count;
    out->avx512_ifma_used = avx512_used;
    out->gfni_used = gfni_used;
    out->aosoa_used = use_aosoa;
    out->rekey_used = use_rekey;
    out->peel_used = use_peel;
    out->diag_3d_used = use_3d_diag;
    out->anti_4d_used = use_4d_anti;
    out->gf256_5d_used = use_5d_gf256;
    out->auto_omp_v2_used = auto_omp_v2;
    out->threads_used = threads_used;
    out->auth_bits = is_dual ? 122 : 0;
    out->gf256_6d_used = use_6d_wrow;
    out->aesinv_weights_used = use_aesinv;
    return 0;
}
