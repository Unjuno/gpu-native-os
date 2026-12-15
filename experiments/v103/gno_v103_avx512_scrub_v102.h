#ifdef __AVX512IFMA__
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

#endif /* __AVX512IFMA__ */
