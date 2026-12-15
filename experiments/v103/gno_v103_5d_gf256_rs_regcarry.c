#include "gno_v103_kernels.h"

int gno_v103_run_5d_gf256_rs(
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
    GF256RSResult *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0 || scrub_interval <= 0) return -1;
    if (tier < 0 || tier > 8 || fault_mode < 0 || fault_mode > 18) return -1;
    if (!X_init || !out) return -1;

    gf256_init_tables();

    const int32_t is_dual = (tier >= 1);
    const int32_t use_aosoa = (tier >= 1);
    const int32_t want_ifma = (tier >= 1 && tier <= 4) || (tier >= 6);
    const int32_t use_rekey = (tier >= 1);
    const int32_t use_peel = (tier >= 2);
    const int32_t use_3d_diag = (tier >= 3);
    const int32_t use_4d_anti = (tier >= 4);
    const int32_t use_5d_gf256 = (tier >= 5);
    const int32_t use_regcarry = (tier >= 6);
    const int32_t auto_omp_v2 = (tier >= 7);
    const int32_t is_adaptive = (tier == 8);

    const int32_t N_pad = ((N + 7) / 8) * 8;
    const int32_t K_pad = ((K_live + 7) / 8) * 8;
    const int32_t K_diag_stride = ((K_live + 16 + 7) / 8) * 8;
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
    if (auto_omp_v2) {
        init_scrub_threads = (state_bytes >= OMP_SCRUB_MIN_BYTES && n_rblk >= 8 && init_iv >= 2) ? eff_threads : 1;
    }

    int32_t threads_used = 1;
    if (init_scrub_threads > 1) {
#ifdef _OPENMP
        #pragma omp parallel num_threads(init_scrub_threads)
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
    uint64_t * restrict wcol_p = use_5d_gf256 ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;

    uint64_t * restrict e_row = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict e_col = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict e_diag = use_3d_diag ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint64_t * restrict e_anti = use_4d_anti ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint64_t * restrict e_wcol = use_5d_gf256 ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint8_t * restrict tag_bad_row = (uint8_t *)aligned_alloc(64, round_up_64((size_t)N));

    uint64_t * restrict scrub_rp = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict scrub_tag_a = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict scrub_tag_b = is_dual ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;

    uint64_t * restrict W = (!is_dual) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KL_a = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH_a = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict Kpad_a = is_dual ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict KL0_a = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KL1_a = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH0_a = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH1_a = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;

    uint64_t * restrict KL_b = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH_b = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict Kpad_b = is_dual ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict KL0_b = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KL1_b = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH0_b = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH1_b = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;

    uint64_t * restrict stale_row = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict tl_diag_xor_buf = use_3d_diag ? (uint64_t *)aligned_alloc(64, (size_t)eff_threads * k_diag_bytes_alloc) : NULL;
    uint64_t * restrict tl_anti_xor_buf = use_4d_anti ? (uint64_t *)aligned_alloc(64, (size_t)eff_threads * k_diag_bytes_alloc) : NULL;

#if defined(__AVX512F__) && defined(__AVX512IFMA__)
    __m512i * restrict e_col_vec_all = (want_ifma && use_aosoa)
        ? (__m512i *)aligned_alloc(64, (size_t)eff_threads * (size_t)K_pad * sizeof(__m512i))
        : NULL;
    __m512i * restrict e_wcol_vec_all = (want_ifma && use_aosoa && use_5d_gf256)
        ? (__m512i *)aligned_alloc(64, (size_t)eff_threads * (size_t)K_pad * sizeof(__m512i))
        : NULL;
    int32_t avx512_used = (want_ifma && use_aosoa) ? 1 : 0;
#ifdef __GFNI__
    int32_t gfni_used = (avx512_used && use_5d_gf256) ? 1 : 0;
#else
    int32_t gfni_used = 0;
#endif
#else
    (void)want_ifma;
    void *e_col_vec_all = NULL;
    void *e_wcol_vec_all = NULL;
    int32_t avx512_used = 0;
    int32_t gfni_used = 0;
#endif

    memset(row_p, 0, n_bytes_alloc);
    memset(row_tag_a, 0, n_bytes_alloc);
    if (row_tag_b) memset(row_tag_b, 0, n_bytes_alloc);
    memset(col_p, 0, k_bytes_alloc);
    if (diag_p) memset(diag_p, 0, k_diag_bytes_alloc);
    if (anti_p) memset(anti_p, 0, k_diag_bytes_alloc);
    if (wcol_p) memset(wcol_p, 0, k_bytes_alloc);

    if (!use_aosoa) {
        memcpy(state, X_init, n_words * sizeof(uint64_t));
    } else {
        memset(aosoa, 0, aosoa_bytes_alloc);
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t *src = X_init + (size_t)i * (size_t)K_live;
            size_t rb = (size_t)(i >> 3);
            size_t r = (size_t)(i & 7);
            size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
            for (int32_t p = 0; p < K_live; ++p) {
                size_t cb = (size_t)(p >> 3);
                size_t c = (size_t)(p & 7);
                aosoa[rb_base + cb * 64ULL + c * 8ULL] = src[p];
            }
        }
    }

    uint64_t k0_a = secret_k0;
    uint64_t k1_a = secret_k1;
    uint64_t k0_b = secret_k0 ^ KEY_B_XOR0;
    uint64_t k1_b = secret_k1 ^ KEY_B_XOR1;

    if (!is_dual) {
        for (int32_t p = 0; p < K_live; ++p) W[p] = (uint64_t)(p + 1) * 0x9E3779B97F4A7C15ULL;
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t *row = state + (size_t)i * (size_t)K_live;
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
    } else {
        derive_m61_keys(k0_a, k1_a, N, K_live, KL_a, KH_a, Kpad_a, KL0_a, KL1_a, KH0_a, KH1_a);
        derive_m61_keys(k0_b, k1_b, N, K_live, KL_b, KH_b, Kpad_b, KL0_b, KL1_b, KH0_b, KH1_b);
        aosoa_pass_dual_scalar(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
            row_p, row_tag_a, row_tag_b, col_p, diag_p, anti_p, wcol_p
        );
    }

    uint64_t ecc_meta_bytes = (uint64_t)N * (is_dual ? 24ULL : 16ULL) + (uint64_t)K_live * 8ULL;
    if (use_3d_diag) ecc_meta_bytes += (uint64_t)K_live * 8ULL;
    if (use_4d_anti) ecc_meta_bytes += (uint64_t)K_live * 8ULL;
    if (use_5d_gf256) ecc_meta_bytes += (uint64_t)K_live * 8ULL;

    uint64_t traffic_bytes = 0ULL;
    int32_t faults_repaired = 0;
    int32_t burst_events_repaired = 0;
    int32_t uncorrectable_detected = 0;
    int32_t gf2_solves = 0;
    int32_t gf256_solves = 0;
    int32_t scrub_count = 0;
    int32_t rekey_count = 0;

    int32_t cur_iv = init_iv;
    int32_t epochs_since_scrub = 0;
    int32_t clean_streak = 0;
    int32_t inject_ep = (epochs >= 8) ? (epochs / 2) : (epochs - 1);

    uint64_t stale_rp = 0ULL, stale_tag_a = 0ULL, stale_tag_b = 0ULL;
    int32_t stale_captured = 0;

    double t0 = now_us();

    for (int32_t ep = 0; ep < epochs; ++ep) {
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
        } else if (!avx512_used) {
            epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
            rekey_count++;
            traffic_bytes += (uint64_t)N * 32ULL;
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                uint64_t col_acc = 0ULL, wcol_acc = 0ULL;
                dirty_col_update_aosoa_scalar(
                    aosoa, row_p, row_tag_a, row_tag_b, diag_p, anti_p,
                    N, K_live, n_rblk, n_cblk, p, base,
                    KL_a[p], KH_a[p], KL_b[p], KH_b[p],
                    use_5d_gf256, &col_acc, &wcol_acc
                );
                col_p[p] ^= col_acc;
                if (use_5d_gf256) wcol_p[p] ^= wcol_acc;
                traffic_bytes += (uint64_t)N * 16ULL;
            }
        } else {
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
            epoch_rekey_and_dirty_aosoa_avx512(
                aosoa, row_p, row_tag_a, row_tag_b, Kpad_a, Kpad_b, col_p, diag_p, anti_p, wcol_p,
                KL_a, KH_a, KL_b, KH_b, N, K_live, n_rblk, n_cblk,
                ep, dirty_per_epoch, k1_a, k1_b,
                tl_diag_xor_buf, tl_anti_xor_buf, K_diag_stride
            );
#endif
            rekey_count++;
            traffic_bytes += (uint64_t)N * 32ULL + dirty_work_bytes;
        }

        /* 2. Fault / Adversarial Injection */
        if (fault_mode == 12) {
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
                    if (use_5d_gf256) wcol_p[p] ^= gf256_mul_u64_by_u8(diff, row_alpha_u8(r1));
                }
                row_p[r1] = stale_rp;
                row_tag_a[r1] = stale_tag_a;
                if (is_dual) row_tag_b[r1] = stale_tag_b;
            }
        } else if (fault_mode >= 1 && fault_mode <= 17 && ep == inject_ep) {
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
                int32_t ca = c0, cb_i = (c0 + 5) % K_live;
                if (cb_i == ca) cb_i = (ca + 1) % K_live;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, 0xA5A5F00D12345678ULL);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, 0x13579BDF2468ACE0ULL);
            } else if (fault_mode == 3) {
                int32_t wcnt = (K_live - c0 >= 8) ? 8 : (K_live - c0);
                uint64_t xsum = 0ULL;
                for (int32_t k = 0; k < wcnt; ++k) {
                    uint64_t m = nonzero_mask(0x1122334455667788ULL ^ (uint64_t)(k + 1));
                    if (k == wcnt - 1 && (xsum ^ m) == 0ULL) m ^= 1ULL;
                    xsum ^= m;
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c0 + k, m);
                }
            } else if (fault_mode == 4) {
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
                int32_t rs[4] = {(N/5)%N, (N/5+2)%N, (N/5+5)%N, (N/5+8)%N};
                int32_t cs[4] = {(c0+0)%K_live, (c0+2)%K_live, (c0+4)%K_live, (c0+6)%K_live};
                for (int32_t k = 0; k < 4; ++k) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rs[k], cs[k],
                             nonzero_mask(0x554433221100FFEEULL ^ (uint64_t)(k + 1)));
                }
            } else if (fault_mode == 6) {
                int32_t ra = (N/4)%N, rb_i = (ra+3)%N, rc_i = (ra+6)%N;
                int32_t ca = c0%K_live, cb_i = (c0+1)%K_live, cc_i = (c0+2)%K_live, cd_i = (c0+4)%K_live, ce_i = (c0+6)%K_live;
                uint64_t m1 = nonzero_mask(0xA1B2C3D4E5F60718ULL);
                uint64_t m2 = nonzero_mask(0x293A4B5C6D7E8F90ULL);
                uint64_t m3 = nonzero_mask(0xF0E1D2C3B4A59687ULL);
                if ((m1 ^ m2 ^ m3) == 0ULL) m3 ^= 1ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, ra, ca, m1);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, ra, cb_i, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, ra, cc_i, m3);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rb_i, cd_i, nonzero_mask(0x13572468ACE0BDF1ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rc_i, ce_i, nonzero_mask(0x9876543210FEDCBAULL));
            } else if (fault_mode == 7) {
                int32_t ca = c0, cb_i = (c0 + 5) % K_live;
                if (cb_i == ca) cb_i = (ca + 1) % K_live;
                uint64_t m1 = 0xA5A5F00D12345678ULL, m2 = 0x13579BDF2468ACE0ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, m1);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, ca, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, cb_i, m1);
            } else if (fault_mode == 8) {
                int32_t ca = c0, cb_i = (c0 + 5) % K_live;
                if (cb_i == ca) cb_i = (ca + 1) % K_live;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, ca, nonzero_mask(0x1020304050607080ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, cb_i, nonzero_mask(0x2132435465768798ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, ca, nonzero_mask(0x32435465768798A9ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, cb_i, nonzero_mask(0x435465768798A9BAULL));
            } else if (fault_mode == 9) {
                int32_t ca = c0%K_live, cb_i = (c0+1)%K_live, cc_i = (c0+2)%K_live;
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
                int32_t hr1 = (hr0 + 1) % N, hr2 = (hr0 + 3) % N;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t hc1 = (hc0 + 1) % K_live, hc2 = (hc0 + 3) % K_live;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr0, hc1, nonzero_mask(0x6001112223334445ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr0, hc2, nonzero_mask(0x6002223334445556ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr1, hc0, nonzero_mask(0x6003334445556667ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr1, hc2, nonzero_mask(0x6004445556667778ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr2, hc0, nonzero_mask(0x6005556667778889ULL));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr2, hc1, nonzero_mask(0x600666777888999AULL));
            } else if (fault_mode == 14) {
                static const int32_t dr[10] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
                static const int32_t dc[10] = {2, 3, 3, 4, 0, 4, 0, 1, 1, 2};
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t k = 0; k < 10; ++k) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[k]) % N, (hc0 + dc[k]) % K_live,
                             nonzero_mask(0x7001122334455667ULL ^ ((uint64_t)(k + 1) * 0x9E3779B97F4A7C15ULL)));
                }
            } else if (fault_mode == 15) {
                static const int32_t dr[8] = {0, 0, 1, 1, 2, 2, 3, 3};
                static const int32_t dc[8] = {1, 2, 0, 3, 0, 3, 1, 2};
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t k = 0; k < 8; ++k) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[k]) % N, (hc0 + dc[k]) % K_live,
                             nonzero_mask(0x8001122334455667ULL ^ ((uint64_t)(k + 1) * 0xBF58476D1CE4E5B9ULL)));
                }
            } else if (fault_mode == 16) {
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t r = 0; r < 4; ++r) {
                    for (int32_t c = 0; c < 5; ++c) {
                        if ((r == 0 || r == 3) && (c == 0 || c == 4)) continue;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + r) % N, (hc0 + c) % K_live,
                                 nonzero_mask(0x9101122334455667ULL ^ ((uint64_t)(++k) * 0x9E3779B97F4A7C15ULL)));
                    }
                }
            } else if (fault_mode == 17) {
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t r = 0; r < 5; ++r) {
                    for (int32_t c = 0; c < 4; ++c) {
                        if ((r == 0 || r == 4) && (c == 0 || c == 3)) continue;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + r) % N, (hc0 + c) % K_live,
                                 nonzero_mask(0xA201122334455667ULL ^ ((uint64_t)(++k) * 0xBF58476D1CE4E5B9ULL)));
                    }
                }
            }
        } else if (fault_mode == 18 && ep >= 7 && ep < 15) {
            int32_t k = ep - 7;
            int32_t c_base = (k * 8) % (K_live >= 64 ? 64 : K_live);
            if (k == 0 || k == 4) {
                int32_t hr0 = (N / 4 + k * 6) % N;
                int32_t hr1 = (hr0 + 1) % N, hr2 = (hr0 + 3) % N;
                int32_t hc0 = c_base, hc1 = (hc0 + 1) % K_live, hc2 = (hc0 + 3) % K_live;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr0, hc1, nonzero_mask(0x6101000000000001ULL ^ ((uint64_t)k << 16)));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr0, hc2, nonzero_mask(0x6102000000000002ULL ^ ((uint64_t)k << 16)));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr1, hc0, nonzero_mask(0x6103000000000003ULL ^ ((uint64_t)k << 16)));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr1, hc2, nonzero_mask(0x6104000000000004ULL ^ ((uint64_t)k << 16)));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr2, hc0, nonzero_mask(0x6105000000000005ULL ^ ((uint64_t)k << 16)));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr2, hc1, nonzero_mask(0x6106000000000006ULL ^ ((uint64_t)k << 16)));
            } else if (k == 1 || k == 5) {
                static const int32_t dr[10] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
                static const int32_t dc[10] = {2, 3, 3, 4, 0, 4, 0, 1, 1, 2};
                int32_t hr0 = (N / 4 + k * 6) % N;
                for (int32_t j = 0; j < 10; ++j) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[j]) % N, (c_base + dc[j]) % K_live,
                             nonzero_mask(0x7101000000000000ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(j + 1) * 0x9E3779B97F4A7C15ULL)));
                }
            } else {
                static const int32_t dr[8] = {0, 0, 1, 1, 2, 2, 3, 3};
                static const int32_t dc[8] = {1, 2, 0, 3, 0, 3, 1, 2};
                int32_t hr0 = (N / 2 + k * 5) % N;
                for (int32_t j = 0; j < 8; ++j) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[j]) % N, (c_base + dc[j]) % K_live,
                             nonzero_mask(0x8101000000000000ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(j + 1) * 0xBF58476D1CE4E5B9ULL)));
                }
            }
        }

        /* 3. Fused Single-Pass Scrub */
        epochs_since_scrub++;
        int32_t do_scrub = is_adaptive
            ? (epochs_since_scrub >= cur_iv || ep == epochs - 1)
            : ((ep + 1) % scrub_interval == 0 || ep == epochs - 1);

        if (do_scrub) {
            scrub_count++;
            epochs_since_scrub = 0;

            int32_t cur_scrub_threads = 1;
            if (auto_omp_v2 && state_bytes >= OMP_SCRUB_MIN_BYTES && n_rblk >= 8 && cur_iv >= 2) {
                cur_scrub_threads = eff_threads;
            }

            int32_t bad_rows[MAX_BAD];
            int32_t bad_cols[MAX_BAD];
            int32_t bad_r_cnt = 0, bad_c_cnt = 0, bad_d_cnt = 0, bad_a_cnt = 0, bad_w_cnt = 0, bad_tag_cnt = 0;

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
                    uint8_t tb = (ws != row_tag_a[i]) ? 1 : 0;
                    tag_bad_row[i] = tb;
                    if (tb) bad_tag_cnt++;
                }
                for (int32_t p = 0; p < K_live; ++p) {
                    e_col[p] ^= col_p[p];
                    if (e_col[p] != 0ULL) {
                        if (bad_c_cnt < MAX_BAD) bad_cols[bad_c_cnt] = p;
                        bad_c_cnt++;
                    }
                }
            } else {
                if (avx512_used) {
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
                    aosoa_pass_dual_avx512(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                        KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
                        e_col_vec_all, e_wcol_vec_all,
                        tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride,
                        scrub_rp, scrub_tag_a, scrub_tag_b,
                        e_col, e_diag, e_anti, e_wcol,
                        use_regcarry, cur_scrub_threads
                    );
#endif
                } else {
                    (void)cur_scrub_threads;
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                        scrub_rp, scrub_tag_a, scrub_tag_b,
                        e_col, e_diag, e_anti, e_wcol
                    );
                }
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t syn = scrub_rp[i] ^ row_p[i];
                    e_row[i] = syn;
                    if (syn != 0ULL) {
                        if (bad_r_cnt < MAX_BAD) bad_rows[bad_r_cnt] = i;
                        bad_r_cnt++;
                    }
                    uint8_t tb = (scrub_tag_a[i] != row_tag_a[i] || scrub_tag_b[i] != row_tag_b[i]) ? 1 : 0;
                    tag_bad_row[i] = tb;
                    if (tb) bad_tag_cnt++;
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
                if (use_5d_gf256) {
                    for (int32_t p = 0; p < K_live; ++p) {
                        e_wcol[p] ^= wcol_p[p];
                        if (e_wcol[p] != 0ULL) bad_w_cnt++;
                    }
                }
            }
            traffic_bytes += state_bytes + ecc_meta_bytes;

            int32_t anomaly_seen = (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_d_cnt > 0 ||
                                    bad_a_cnt > 0 || bad_w_cnt > 0 || bad_tag_cnt > 0);
            if (anomaly_seen) {
                if (!use_peel) {
                    if (bad_r_cnt == 1 && bad_c_cnt == 1 && e_row[bad_rows[0]] == e_col[bad_cols[0]]) {
                        int32_t r = bad_rows[0], c = bad_cols[0];
                        uint64_t m = e_row[r];
                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ m);
                        int32_t ok = 0;
                        if (!is_dual) {
                            uint64_t ws = 0ULL;
                            const uint64_t *row = state + (size_t)r * (size_t)K_live;
                            for (int32_t p = 0; p < K_live; ++p) ws += row[p] * W[p];
                            ok = (ws == row_tag_a[r] && bad_tag_cnt <= 1);
                        } else {
                            uint64_t ra = 0ULL, rb_t = 0ULL;
                            aosoa_row_dual_m61_only_scalar(aosoa, n_cblk, r, KL_a, KH_a, Kpad_a[r], KL_b, KH_b, Kpad_b[r], K_live, &ra, &rb_t);
                            ok = (ra == row_tag_a[r] && rb_t == row_tag_b[r] && bad_tag_cnt == (tag_bad_row[r] ? 1 : 0));
                        }
                        if (ok) { faults_repaired += 1; burst_events_repaired++; }
                        else { write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv); uncorrectable_detected++; }
                    } else {
                        uncorrectable_detected++;
                    }
                } else if (bad_r_cnt > 0 && bad_c_cnt > 0 && bad_r_cnt <= MAX_BAD && bad_c_cnt <= MAX_BAD) {
                    int32_t active_r[MAX_BAD], active_c[MAX_BAD];
                    int32_t rem_r = bad_r_cnt, rem_c = bad_c_cnt;
                    memcpy(active_r, bad_rows, (size_t)rem_r * sizeof(int32_t));
                    memcpy(active_c, bad_cols, (size_t)rem_c * sizeof(int32_t));

                    UndoEntry undo_log[MAX_UNDO];
                    int32_t undo_cnt = 0;
                    int32_t used_gf2_this_scrub = 0;
                    int32_t used_gf256_this_scrub = 0;

                    while (rem_r > 0 && rem_c > 0) {
                        int32_t progress = 0;

                        if (!use_3d_diag) {
                            for (int32_t ri = 0; ri < rem_r; ++ri) {
                                int32_t r = active_r[ri];
                                uint64_t mr = e_row[r];
                                int32_t cnt_r = 0;
                                for (int32_t ri2 = 0; ri2 < rem_r; ++ri2) if (e_row[active_r[ri2]] == mr) cnt_r++;
                                if (cnt_r != 1) continue;
                                int32_t cnt_c = 0, match_ci = -1;
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    if (e_col[active_c[ci]] == mr) { cnt_c++; match_ci = ci; }
                                }
                                if (cnt_c == 1 && undo_cnt < MAX_UNDO) {
                                    int32_t c = active_c[match_ci];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                    e_row[r] = 0ULL; e_col[c] = 0ULL;
                                    active_r[ri] = active_r[--rem_r];
                                    active_c[match_ci] = active_c[--rem_c];
                                    progress = 1; break;
                                }
                            }
                            if (progress) continue;
                        }

                        if (rem_r == 1 && rem_c >= 1) {
                            int32_t r = active_r[0];
                            uint64_t xsum = 0ULL;
                            int32_t any_p = 0;
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                xsum ^= e_col[active_c[ci]];
                                if (is_already_peeled(undo_log, undo_cnt, r, active_c[ci])) any_p = 1;
                            }
                            if (!any_p && xsum == e_row[r] && undo_cnt + rem_c <= MAX_UNDO) {
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    int32_t c = active_c[ci];
                                    uint64_t mc = e_col[c];
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mc);
                                    e_col[c] = 0ULL;
                                    if (use_3d_diag) e_diag[(r + c) % K_live] ^= mc;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mc;
                                    if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(mc, row_alpha_u8(r));
                                }
                                e_row[r] = 0ULL; rem_r = 0; rem_c = 0; progress = 1; break;
                            }
                        }

                        if (rem_c == 1 && rem_r >= 1) {
                            int32_t c = active_c[0];
                            uint64_t xsum = 0ULL;
                            int32_t any_p = 0;
                            for (int32_t ri = 0; ri < rem_r; ++ri) {
                                xsum ^= e_row[active_r[ri]];
                                if (is_already_peeled(undo_log, undo_cnt, active_r[ri], c)) any_p = 1;
                            }
                            if (!any_p && xsum == e_col[c] && undo_cnt + rem_r <= MAX_UNDO) {
                                for (int32_t ri = 0; ri < rem_r; ++ri) {
                                    int32_t r = active_r[ri];
                                    uint64_t mr = e_row[r];
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                    e_row[r] = 0ULL;
                                    if (use_3d_diag) e_diag[(r + c) % K_live] ^= mr;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mr;
                                    if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(mr, row_alpha_u8(r));
                                }
                                e_col[c] = 0ULL; rem_r = 0; rem_c = 0; progress = 1; break;
                            }
                        }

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
                                        for (int32_t ci2 = 0; ci2 < rem_c && d_cnt <= 1; ++ci2) {
                                            if ((active_r[ri2] + active_c[ci2]) % K_live == d &&
                                                !is_already_peeled(undo_log, undo_cnt, active_r[ri2], active_c[ci2])) {
                                                d_cnt++;
                                            }
                                        }
                                    }
                                    if (d_cnt == 1) {
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ md);
                                        e_row[r] ^= md; e_col[c] ^= md; e_diag[d] = 0ULL;
                                        if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= md;
                                        if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(md, row_alpha_u8(r));
                                        if (e_row[r] == 0ULL) active_r[ri] = active_r[--rem_r];
                                        if (e_col[c] == 0ULL) active_c[ci] = active_c[--rem_c];
                                        progress = 1;
                                    }
                                }
                            }
                        }
                        if (progress) continue;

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
                                        for (int32_t ci2 = 0; ci2 < rem_c && a_cnt <= 1; ++ci2) {
                                            if (anti_idx(active_r[ri2], active_c[ci2], K_live) == a &&
                                                !is_already_peeled(undo_log, undo_cnt, active_r[ri2], active_c[ci2])) {
                                                a_cnt++;
                                            }
                                        }
                                    }
                                    if (a_cnt == 1) {
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ ma);
                                        e_row[r] ^= ma; e_col[c] ^= ma;
                                        e_diag[(r + c) % K_live] ^= ma; e_anti[a] = 0ULL;
                                        if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(ma, row_alpha_u8(r));
                                        if (e_row[r] == 0ULL) active_r[ri] = active_r[--rem_r];
                                        if (e_col[c] == 0ULL) active_c[ci] = active_c[--rem_c];
                                        progress = 1;
                                    }
                                }
                            }
                        }
                        if (progress) continue;

                        if (use_3d_diag) {
                            for (int32_t ri = 0; ri < rem_r; ++ri) {
                                int32_t r = active_r[ri];
                                uint64_t mr = e_row[r];
                                int32_t cnt_r = 0;
                                for (int32_t ri2 = 0; ri2 < rem_r; ++ri2) if (e_row[active_r[ri2]] == mr) cnt_r++;
                                if (cnt_r != 1) continue;
                                int32_t cnt_c = 0, match_ci = -1;
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    if (e_col[active_c[ci]] == mr) { cnt_c++; match_ci = ci; }
                                }
                                if (cnt_c == 1 && undo_cnt < MAX_UNDO) {
                                    int32_t c = active_c[match_ci];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                    e_row[r] = 0ULL; e_col[c] = 0ULL;
                                    e_diag[(r + c) % K_live] ^= mr;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mr;
                                    if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(mr, row_alpha_u8(r));
                                    active_r[ri] = active_r[--rem_r];
                                    active_c[match_ci] = active_c[--rem_c];
                                    progress = 1; break;
                                }
                            }
                        }
                        if (!progress) break;
                    }

                    /* Step 5: Bounded GF(2) RREF + Step 6: Nullspace-Projected GF(2^8) RS Solver */
                    if (use_4d_anti && rem_r > 0 && rem_c > 0) {
                        int32_t cand_r[MAX_GF2_VARS], cand_c[MAX_GF2_VARS];
                        int32_t V = 0, too_many = 0;
                        for (int32_t ri = 0; ri < rem_r && !too_many; ++ri) {
                            int32_t r = active_r[ri];
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                int32_t c = active_c[ci];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                if (e_diag[(r + c) % K_live] != 0ULL && e_anti[anti_idx(r, c, K_live)] != 0ULL) {
                                    if (V < MAX_GF2_VARS) { cand_r[V] = r; cand_c[V] = c; V++; }
                                    else { too_many = 1; break; }
                                }
                            }
                        }

                        if (!too_many && V >= 1 && V <= MAX_GF2_VARS) {
                            uint32_t row_mask[MAX_GF2_EQ];
                            uint64_t rhs[MAX_GF2_EQ];
                            int32_t n_eq = 0;

                            for (int32_t ri = 0; ri < rem_r && n_eq < MAX_GF2_EQ; ++ri) {
                                int32_t r = active_r[ri];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) if (cand_r[j] == r) mask |= (1U << j);
                                row_mask[n_eq] = mask; rhs[n_eq] = e_row[r]; n_eq++;
                            }
                            for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF2_EQ; ++ci) {
                                int32_t c = active_c[ci];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) if (cand_c[j] == c) mask |= (1U << j);
                                row_mask[n_eq] = mask; rhs[n_eq] = e_col[c]; n_eq++;
                            }
                            int32_t uniq_d[MAX_GF2_VARS], n_ud = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t d = (cand_r[j] + cand_c[j]) % K_live, seen = 0;
                                for (int32_t u = 0; u < n_ud; ++u) if (uniq_d[u] == d) { seen = 1; break; }
                                if (!seen) uniq_d[n_ud++] = d;
                            }
                            for (int32_t u = 0; u < n_ud && n_eq < MAX_GF2_EQ; ++u) {
                                int32_t d = uniq_d[u];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) if ((cand_r[j] + cand_c[j]) % K_live == d) mask |= (1U << j);
                                row_mask[n_eq] = mask; rhs[n_eq] = e_diag[d]; n_eq++;
                            }
                            int32_t uniq_a[MAX_GF2_VARS], n_ua = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t a = anti_idx(cand_r[j], cand_c[j], K_live), seen = 0;
                                for (int32_t u = 0; u < n_ua; ++u) if (uniq_a[u] == a) { seen = 1; break; }
                                if (!seen) uniq_a[n_ua++] = a;
                            }
                            for (int32_t u = 0; u < n_ua && n_eq < MAX_GF2_EQ; ++u) {
                                int32_t a = uniq_a[u];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) if (anti_idx(cand_r[j], cand_c[j], K_live) == a) mask |= (1U << j);
                                row_mask[n_eq] = mask; rhs[n_eq] = e_anti[a]; n_eq++;
                            }

                            int32_t piv_col[MAX_GF2_VARS];
                            uint8_t is_piv[MAX_GF2_VARS];
                            memset(is_piv, 0, sizeof(is_piv));
                            int32_t rank = 0;
                            for (int32_t col = 0; col < V; ++col) {
                                uint32_t bit = 1U << col;
                                int32_t piv = -1;
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (row_mask[e] & bit) { piv = e; break; }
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
                                piv_col[rank] = col;
                                is_piv[col] = 1;
                                rank++;
                            }

                            int32_t xor_consistent = 1;
                            for (int32_t e = rank; e < n_eq; ++e) {
                                if (row_mask[e] != 0U || rhs[e] != 0ULL) { xor_consistent = 0; break; }
                            }

                            uint64_t sol[MAX_GF2_VARS];
                            int32_t solved_ok = 0;

                            if (xor_consistent && rank == V) {
                                for (int32_t j = 0; j < V; ++j) sol[j] = rhs[j];
                                solved_ok = 1;
                                used_gf2_this_scrub = 1;
                            } else if (xor_consistent && use_5d_gf256 && rank < V && (V - rank) <= MAX_NULLITY) {
                                int32_t free_col[MAX_NULLITY];
                                int32_t nullity = 0;
                                for (int32_t col = 0; col < V; ++col) {
                                    if (!is_piv[col]) free_col[nullity++] = col;
                                }

                                uint64_t part[MAX_GF2_VARS];
                                memset(part, 0, sizeof(part));
                                for (int32_t e = 0; e < rank; ++e) part[piv_col[e]] = rhs[e];

                                uint32_t null_mask[MAX_NULLITY];
                                for (int32_t u = 0; u < nullity; ++u) {
                                    uint32_t nm = (1U << free_col[u]);
                                    for (int32_t e = 0; e < rank; ++e) {
                                        if ((row_mask[e] >> free_col[u]) & 1U) nm |= (1U << piv_col[e]);
                                    }
                                    null_mask[u] = nm;
                                }

                                uint8_t M[MAX_BAD][MAX_NULLITY];
                                uint64_t y[MAX_BAD];
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    int32_t c = active_c[ci];
                                    uint64_t yc = e_wcol[c];
                                    for (int32_t j = 0; j < V; ++j) {
                                        if (cand_c[j] == c && part[j] != 0ULL) {
                                            yc ^= gf256_mul_u64_by_u8(part[j], row_alpha_u8(cand_r[j]));
                                        }
                                    }
                                    y[ci] = yc;
                                    for (int32_t u = 0; u < nullity; ++u) {
                                        uint8_t coeff = 0;
                                        for (int32_t j = 0; j < V; ++j) {
                                            if (cand_c[j] == c && ((null_mask[u] >> j) & 1U)) {
                                                coeff ^= row_alpha_u8(cand_r[j]);
                                            }
                                        }
                                        M[ci][u] = coeff;
                                    }
                                }

                                int32_t rk256 = 0;
                                for (int32_t col = 0; col < nullity; ++col) {
                                    int32_t piv = -1;
                                    for (int32_t e = rk256; e < rem_c; ++e) {
                                        if (M[e][col] != 0) { piv = e; break; }
                                    }
                                    if (piv < 0) continue;
                                    if (piv != rk256) {
                                        for (int32_t k = col; k < nullity; ++k) {
                                            uint8_t tmp = M[rk256][k]; M[rk256][k] = M[piv][k]; M[piv][k] = tmp;
                                        }
                                        uint64_t ty = y[rk256]; y[rk256] = y[piv]; y[piv] = ty;
                                    }
                                    uint8_t inv_p = GF256_INV[M[rk256][col]];
                                    for (int32_t k = col; k < nullity; ++k) {
                                        M[rk256][k] = GF256_MUL[M[rk256][k]][inv_p];
                                    }
                                    y[rk256] = gf256_mul_u64_by_u8(y[rk256], inv_p);

                                    for (int32_t e = 0; e < rem_c; ++e) {
                                        if (e != rk256 && M[e][col] != 0) {
                                            uint8_t fac = M[e][col];
                                            for (int32_t k = col; k < nullity; ++k) {
                                                M[e][k] ^= GF256_MUL[fac][M[rk256][k]];
                                            }
                                            y[e] ^= gf256_mul_u64_by_u8(y[rk256], fac);
                                        }
                                    }
                                    rk256++;
                                }

                                int32_t gf256_ok = (rk256 == nullity);
                                if (gf256_ok) {
                                    for (int32_t e = rk256; e < rem_c; ++e) {
                                        if (y[e] != 0ULL) { gf256_ok = 0; break; }
                                    }
                                }
                                if (gf256_ok) {
                                    for (int32_t j = 0; j < V; ++j) sol[j] = part[j];
                                    for (int32_t u = 0; u < nullity; ++u) {
                                        uint64_t tu = y[u];
                                        for (int32_t j = 0; j < V; ++j) {
                                            if ((null_mask[u] >> j) & 1U) sol[j] ^= tu;
                                        }
                                    }
                                    solved_ok = 1;
                                    used_gf256_this_scrub = 1;
                                }
                            }

                            if (solved_ok) {
                                int32_t nz_cnt = 0;
                                for (int32_t j = 0; j < V; ++j) if (sol[j] != 0ULL) nz_cnt++;
                                if (nz_cnt > 0 && undo_cnt + nz_cnt <= MAX_UNDO) {
                                    for (int32_t j = 0; j < V; ++j) {
                                        uint64_t xj = sol[j];
                                        if (xj == 0ULL) continue;
                                        int32_t r = cand_r[j], c = cand_c[j];
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ xj);
                                        e_row[r] ^= xj; e_col[c] ^= xj;
                                        e_diag[(r + c) % K_live] ^= xj;
                                        e_anti[anti_idx(r, c, K_live)] ^= xj;
                                        if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(xj, row_alpha_u8(r));
                                    }
                                    int32_t new_rem_r = 0;
                                    for (int32_t ri = 0; ri < rem_r; ++ri) if (e_row[active_r[ri]] != 0ULL) active_r[new_rem_r++] = active_r[ri];
                                    rem_r = new_rem_r;
                                    int32_t new_rem_c = 0;
                                    for (int32_t ci = 0; ci < rem_c; ++ci) if (e_col[active_c[ci]] != 0ULL) active_c[new_rem_c++] = active_c[ci];
                                    rem_c = new_rem_c;
                                } else {
                                    used_gf2_this_scrub = 0;
                                    used_gf256_this_scrub = 0;
                                }
                            }
                        }
                    }

                    int32_t diag_all_zero = 1, anti_all_zero = 1, wcol_all_zero = 1;
                    if (use_3d_diag) {
                        for (int32_t d = 0; d < K_live; ++d) if (e_diag[d] != 0ULL) { diag_all_zero = 0; break; }
                    }
                    if (use_4d_anti) {
                        for (int32_t a = 0; a < K_live; ++a) if (e_anti[a] != 0ULL) { anti_all_zero = 0; break; }
                    }
                    if (use_5d_gf256) {
                        for (int32_t p = 0; p < K_live; ++p) if (e_wcol[p] != 0ULL) { wcol_all_zero = 0; break; }
                    }

                    int32_t committed = 0;
                    if (rem_r == 0 && rem_c == 0 && diag_all_zero && anti_all_zero && wcol_all_zero && undo_cnt > 0) {
                        int32_t touched_rows[MAX_BAD], touched_cnt = 0;
                        for (int32_t u = 0; u < undo_cnt; ++u) {
                            int32_t r = undo_log[u].r, seen = 0;
                            for (int32_t t = 0; t < touched_cnt; ++t) if (touched_rows[t] == r) { seen = 1; break; }
                            if (!seen && touched_cnt < MAX_BAD) touched_rows[touched_cnt++] = r;
                        }
                        int32_t all_ok = 1, touched_bad_tags = 0;
                        for (int32_t t = 0; t < touched_cnt; ++t) {
                            int32_t r = touched_rows[t];
                            if (tag_bad_row[r]) touched_bad_tags++;
                            uint64_t ra = 0ULL, rb_t = 0ULL;
                            aosoa_row_dual_m61_only_scalar(
                                aosoa, n_cblk, r,
                                KL_a, KH_a, Kpad_a[r], KL_b, KH_b, Kpad_b[r], K_live, &ra, &rb_t
                            );
                            if (ra != row_tag_a[r] || rb_t != row_tag_b[r]) { all_ok = 0; break; }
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

    uint64_t h = 0xcbf29ce484222325ULL;
    if (use_aosoa) {
        for (int32_t i = 0; i < N; ++i) {
            size_t rb = (size_t)(i >> 3), r = (size_t)(i & 7);
            size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
            for (int32_t p = 0; p < K_live; ++p) {
                size_t cb = (size_t)(p >> 3), c = (size_t)(p & 7);
                h = splitmix64(h ^ aosoa[rb_base + cb * 64ULL + c * 8ULL]);
            }
        }
    } else {
        for (size_t idx = 0; idx < n_words; ++idx) h = splitmix64(h ^ state[idx]);
    }

    free(state); free(aosoa); free(row_p); free(row_tag_a); free(row_tag_b);
    free(col_p); free(diag_p); free(anti_p); free(wcol_p);
    free(e_row); free(e_col); free(e_diag); free(e_anti); free(e_wcol); free(tag_bad_row);
    free(scrub_rp); free(scrub_tag_a); free(scrub_tag_b); free(W);
    free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
    free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
    free(stale_row); free(tl_diag_xor_buf); free(tl_anti_xor_buf);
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
    out->regcarry_used = (avx512_used && use_regcarry) ? 1 : 0;
    out->aosoa_used = use_aosoa;
    out->rekey_used = use_rekey;
    out->peel_used = use_peel;
    out->diag_3d_used = use_3d_diag;
    out->anti_4d_used = use_4d_anti;
    out->wcol_5d_used = use_5d_gf256;
    out->auto_omp_v2_used = auto_omp_v2;
    out->threads_used = threads_used;
    out->auth_bits = is_dual ? 122 : 0;
    return 0;
}
