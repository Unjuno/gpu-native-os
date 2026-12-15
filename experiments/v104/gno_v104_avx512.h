#ifdef __AVX512IFMA__
static inline __m512i load_beta_vec_rb(const uint8_t * restrict beta_row, int32_t r_base, int32_t r_lim) {
    uint64_t b[8] __attribute__((aligned(64)));
    for (int32_t r = 0; r < 8; ++r) {
        uint8_t bv = (r < r_lim) ? beta_row[r_base + r] : 0U;
        b[r] = (uint64_t)bv * 0x0101010101010101ULL;
    }
    return _mm512_load_si512((const void *)b);
}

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
    uint64_t * restrict rs_row_q,
    uint64_t * restrict row_tag_a,
    uint64_t * restrict row_tag_b,
    uint64_t * restrict Kpad_a,
    uint64_t * restrict Kpad_b,
    uint64_t * restrict col_p,
    uint64_t * restrict rs_col_q,
    uint64_t * restrict diag_p,
    uint64_t * restrict anti_p,
    const uint8_t * restrict alpha_col,
    const uint8_t * restrict beta_row,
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
    uint64_t * restrict tl_dirty_q_acc,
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
    const int32_t do_rs = (rs_row_q != NULL && alpha_col != NULL);
    const int32_t do_col_rs = (rs_col_q != NULL && beta_row != NULL);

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
            const uint8_t ap_cur = do_rs ? alpha_col[p] : 0U;
#ifdef __GFNI__
            const __m512i v_alpha = _mm512_set1_epi8((char)ap_cur);
#endif

            __m512i v_delta = _mm512_add_epi64(_mm512_set1_epi64(base), v_ramp);
            __m512i v_col_acc = _mm512_setzero_si512();
            __m512i v_col_q_acc = _mm512_setzero_si512();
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
                if (do_rs) {
#ifdef __GFNI__
                    __m512i v_rq = _mm512_load_si512((const void *)(rs_row_q + i));
                    _mm512_store_si512((void *)(rs_row_q + i), _mm512_xor_si512(v_rq, _mm512_gf2p8mul_epi8(v_delta, v_alpha)));
#else
                    uint64_t dl[8] __attribute__((aligned(64)));
                    _mm512_store_si512((void *)dl, v_delta);
                    for (int32_t rr = 0; rr < 8; ++rr) rs_row_q[i + rr] ^= gf256_mul64(dl[rr], ap_cur);
#endif
                }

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
                if (do_col_rs) {
#ifdef __GFNI__
                    __m512i v_beta = load_beta_vec_rb(beta_row, i, 8);
                    v_col_q_acc = _mm512_xor_si512(v_col_q_acc, _mm512_gf2p8mul_epi8(v_delta, v_beta));
#else
                    uint64_t dl[8] __attribute__((aligned(64)));
                    _mm512_store_si512((void *)dl, v_delta);
                    uint64_t qtmp = 0ULL;
                    for (int32_t rr = 0; rr < 8; ++rr) qtmp ^= gf256_mul64(dl[rr], beta_row[i + rr]);
                    v_col_q_acc = _mm512_xor_si512(v_col_q_acc, _mm512_set_epi64(0,0,0,0,0,0,0,(long long)qtmp));
#endif
                }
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
                if (do_rs) {
#ifdef __GFNI__
                    __m512i v_rq = _mm512_load_si512((const void *)(rs_row_q + i));
                    _mm512_store_si512((void *)(rs_row_q + i), _mm512_xor_si512(v_rq, _mm512_gf2p8mul_epi8(v_delta_m, v_alpha)));
#else
                    uint64_t dl[8] __attribute__((aligned(64)));
                    _mm512_store_si512((void *)dl, v_delta_m);
                    for (int32_t rr = 0; rr < tail; ++rr) rs_row_q[i + rr] ^= gf256_mul64(dl[rr], ap_cur);
#endif
                }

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
                if (do_col_rs) {
#ifdef __GFNI__
                    __m512i v_beta = load_beta_vec_rb(beta_row, i, tail);
                    v_col_q_acc = _mm512_xor_si512(v_col_q_acc, _mm512_gf2p8mul_epi8(v_delta_m, v_beta));
#else
                    uint64_t dl[8] __attribute__((aligned(64)));
                    _mm512_store_si512((void *)dl, v_delta_m);
                    uint64_t qtmp = 0ULL;
                    for (int32_t rr = 0; rr < tail; ++rr) qtmp ^= gf256_mul64(dl[rr], beta_row[i + rr]);
                    v_col_q_acc = _mm512_xor_si512(v_col_q_acc, _mm512_set_epi64(0,0,0,0,0,0,0,(long long)qtmp));
#endif
                }
            }
            col_p[p] ^= hxor_m512_u64(v_col_acc);
            if (do_col_rs) rs_col_q[p] ^= hxor_m512_u64(v_col_q_acc);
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
        uint64_t *my_q_acc = do_col_rs ? (tl_dirty_q_acc + (size_t)tid * (size_t)dirty_stride) : NULL;
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            my_acc[m] = 0ULL;
            if (do_col_rs) my_q_acc[m] = 0ULL;
        }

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
            const uint8_t ap_cur = do_rs ? alpha_col[p] : 0U;
#ifdef __GFNI__
            const __m512i v_alpha = _mm512_set1_epi8((char)ap_cur);
#endif

            uint64_t start_base = base + (uint64_t)rb_start * 56ULL;
            __m512i v_delta = _mm512_add_epi64(_mm512_set1_epi64(start_base), v_ramp);
            __m512i v_col_acc = _mm512_setzero_si512();
            __m512i v_col_q_acc = _mm512_setzero_si512();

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
                if (do_rs) {
#ifdef __GFNI__
                    __m512i v_rq = _mm512_load_si512((const void *)(rs_row_q + i));
                    _mm512_store_si512((void *)(rs_row_q + i), _mm512_xor_si512(v_rq, _mm512_gf2p8mul_epi8(v_delta, v_alpha)));
#else
                    uint64_t dl[8] __attribute__((aligned(64)));
                    _mm512_store_si512((void *)dl, v_delta);
                    for (int32_t rr = 0; rr < 8; ++rr) rs_row_q[i + rr] ^= gf256_mul64(dl[rr], ap_cur);
#endif
                }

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
                if (do_col_rs) {
#ifdef __GFNI__
                    __m512i v_beta = load_beta_vec_rb(beta_row, i, 8);
                    v_col_q_acc = _mm512_xor_si512(v_col_q_acc, _mm512_gf2p8mul_epi8(v_delta, v_beta));
#else
                    uint64_t dl[8] __attribute__((aligned(64)));
                    _mm512_store_si512((void *)dl, v_delta);
                    uint64_t qtmp = 0ULL;
                    for (int32_t rr = 0; rr < 8; ++rr) qtmp ^= gf256_mul64(dl[rr], beta_row[i + rr]);
                    v_col_q_acc = _mm512_xor_si512(v_col_q_acc, _mm512_set_epi64(0,0,0,0,0,0,0,(long long)qtmp));
#endif
                }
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
                if (do_rs) {
#ifdef __GFNI__
                    __m512i v_rq = _mm512_load_si512((const void *)(rs_row_q + i));
                    _mm512_store_si512((void *)(rs_row_q + i), _mm512_xor_si512(v_rq, _mm512_gf2p8mul_epi8(v_delta_m, v_alpha)));
#else
                    uint64_t dl[8] __attribute__((aligned(64)));
                    _mm512_store_si512((void *)dl, v_delta_m);
                    for (int32_t rr = 0; rr < tail; ++rr) rs_row_q[i + rr] ^= gf256_mul64(dl[rr], ap_cur);
#endif
                }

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
                if (do_col_rs) {
#ifdef __GFNI__
                    __m512i v_beta = load_beta_vec_rb(beta_row, i, tail);
                    v_col_q_acc = _mm512_xor_si512(v_col_q_acc, _mm512_gf2p8mul_epi8(v_delta_m, v_beta));
#else
                    uint64_t dl[8] __attribute__((aligned(64)));
                    _mm512_store_si512((void *)dl, v_delta_m);
                    uint64_t qtmp = 0ULL;
                    for (int32_t rr = 0; rr < tail; ++rr) qtmp ^= gf256_mul64(dl[rr], beta_row[i + rr]);
                    v_col_q_acc = _mm512_xor_si512(v_col_q_acc, _mm512_set_epi64(0,0,0,0,0,0,0,(long long)qtmp));
#endif
                }
            }

            my_acc[m] = hxor_m512_u64(v_col_acc);
            if (do_col_rs) my_q_acc[m] = hxor_m512_u64(v_col_q_acc);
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
        uint64_t qacc = 0ULL;
        for (int32_t t = 0; t < actual_t; ++t) {
            acc ^= tl_dirty_acc[(size_t)t * (size_t)dirty_stride + (size_t)m];
            if (do_col_rs) qacc ^= tl_dirty_q_acc[(size_t)t * (size_t)dirty_stride + (size_t)m];
        }
        col_p[p] ^= acc;
        if (do_col_rs) rs_col_q[p] ^= qacc;
    }
#else
    (void)tl_dirty_acc;
    (void)tl_dirty_q_acc;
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
#define GNO_V104_MAC_AND_RS_COL(v_reg, p_idx) do { \
    v_rp = _mm512_xor_si512(v_rp, (v_reg)); \
    ecol_ptr[(p_idx)] = _mm512_xor_si512(ecol_ptr[(p_idx)], (v_reg)); \
    if (do_rs) { \
        v_rq = _mm512_xor_si512(v_rq, _mm512_gf2p8mul_epi8((v_reg), _mm512_set1_epi8((char)alpha_col[(p_idx)]))); \
    } \
    if (do_col_rs) { \
        ecol_q_ptr[(p_idx)] = _mm512_xor_si512(ecol_q_ptr[(p_idx)], _mm512_gf2p8mul_epi8((v_reg), v_beta_rb)); \
    } \
    __m512i v_lo = _mm512_and_si512((v_reg), v_mask32); \
    __m512i v_hi = _mm512_srli_epi64((v_reg), 32); \
    __m512i kl0a = _mm512_set1_epi64(KL0_a[(p_idx)]); \
    __m512i kl1a = _mm512_set1_epi64(KL1_a[(p_idx)]); \
    __m512i kh0a = _mm512_set1_epi64(KH0_a[(p_idx)]); \
    __m512i kh1a = _mm512_set1_epi64(KH1_a[(p_idx)]); \
    acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_lo, kl0a); \
    acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_lo, kl0a); \
    acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_lo, kl1a); \
    acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_hi, kh0a); \
    acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_hi, kh0a); \
    acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_hi, kh1a); \
    __m512i kl0b = _mm512_set1_epi64(KL0_b[(p_idx)]); \
    __m512i kl1b = _mm512_set1_epi64(KL1_b[(p_idx)]); \
    __m512i kh0b = _mm512_set1_epi64(KH0_b[(p_idx)]); \
    __m512i kh1b = _mm512_set1_epi64(KH1_b[(p_idx)]); \
    acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_lo, kl0b); \
    acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_lo, kl0b); \
    acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_lo, kl1b); \
    acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_hi, kh0b); \
    acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_hi, kh0b); \
    acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_hi, kh1b); \
} while (0)

static void aosoa_pass_dual_avx512_rb_worker(
    const uint64_t * restrict aosoa,
    int32_t rb,
    int32_t N,
    int32_t K_live,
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
    const uint8_t * restrict alpha_col,
    const uint8_t * restrict beta_row,
    __m512i * restrict ecol_ptr,
    __m512i * restrict ecol_q_ptr,
    uint64_t * restrict diag_buf,
    uint64_t * restrict anti_buf,
    uint64_t * restrict out_rp,
    uint64_t * restrict out_rs_row,
    uint64_t * restrict out_tag_a,
    uint64_t * restrict out_tag_b,
    int32_t do_diag,
    int32_t do_anti,
    int32_t do_rs,
    int32_t do_col_rs,
    int32_t use_carry_skew
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i v_rev_idx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
    const __m512i v_zero = _mm512_setzero_si512();

    uint64_t alo[8] __attribute__((aligned(64)));
    uint64_t ahi[8] __attribute__((aligned(64)));
    uint64_t blo[8] __attribute__((aligned(64)));
    uint64_t bhi[8] __attribute__((aligned(64)));
    uint64_t rp_lanes[8] __attribute__((aligned(64)));
    uint64_t rq_lanes[8] __attribute__((aligned(64))) = {0, 0, 0, 0, 0, 0, 0, 0};

    int32_t r_base = rb * 8;
    int32_t r_lim = N - r_base;
    if (r_lim > 8) r_lim = 8;
    int32_t d_row = r_base % K_live;
    int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;

    __m512i v_rp = _mm512_setzero_si512();
    __m512i v_rq = _mm512_setzero_si512();
    const __m512i v_beta_rb = do_col_rs ? load_beta_vec_rb(beta_row, r_base, r_lim) : _mm512_setzero_si512();
    (void)v_beta_rb;
    __m512i v_diag_carry = _mm512_setzero_si512();
    __m512i v_anti_carry = _mm512_setzero_si512();
    int32_t full_cblk = K_live >> 3;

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

#ifdef __GFNI__
            if (use_carry_skew && c_lim == 8 && do_diag && do_anti) {
                __m512i v0 = _mm512_load_si512((const void *)(tile + 0));
                __m512i vr0 = _mm512_permutexvar_epi64(v_rev_idx, v0);
                __m512i v_d0 = v0;
                __m512i v_d1 = v_zero;
                __m512i v_a0 = vr0;
                __m512i v_a1 = v_zero;
                GNO_V104_MAC_AND_RS_COL(v0, p_base + 0);

                #define GNO_CARRY_COL(C_IDX, IMM_SH) do { \
                    __m512i vc = _mm512_load_si512((const void *)(tile + (size_t)(C_IDX) * 8ULL)); \
                    __m512i vrc = _mm512_permutexvar_epi64(v_rev_idx, vc); \
                    v_d0 = _mm512_xor_si512(v_d0, _mm512_alignr_epi64(vc, v_zero, (IMM_SH))); \
                    v_d1 = _mm512_xor_si512(v_d1, _mm512_alignr_epi64(v_zero, vc, (IMM_SH))); \
                    v_a0 = _mm512_xor_si512(v_a0, _mm512_alignr_epi64(vrc, v_zero, (IMM_SH))); \
                    v_a1 = _mm512_xor_si512(v_a1, _mm512_alignr_epi64(v_zero, vrc, (IMM_SH))); \
                    GNO_V104_MAC_AND_RS_COL(vc, p_base + (C_IDX)); \
                } while (0)

                GNO_CARRY_COL(1, 7);
                GNO_CARRY_COL(2, 6);
                GNO_CARRY_COL(3, 5);
                GNO_CARRY_COL(4, 4);
                GNO_CARRY_COL(5, 3);
                GNO_CARRY_COL(6, 2);
                GNO_CARRY_COL(7, 1);
                #undef GNO_CARRY_COL

                int32_t d_pos = d_row + p_base;
                __m512i vd_out = _mm512_xor_si512(v_d0, v_diag_carry);
                __m512i vd_old = _mm512_loadu_si512((const void *)(diag_buf + d_pos));
                _mm512_storeu_si512((void *)(diag_buf + d_pos), _mm512_xor_si512(vd_old, vd_out));
                v_diag_carry = v_d1;

                int32_t a_pos = a_row + p_base;
                __m512i va_out = _mm512_xor_si512(v_a0, v_anti_carry);
                __m512i va_old = _mm512_loadu_si512((const void *)(anti_buf + a_pos));
                _mm512_storeu_si512((void *)(anti_buf + a_pos), _mm512_xor_si512(va_old, va_out));
                v_anti_carry = v_a1;
                continue;
            }
#endif
            for (int32_t c = 0; c < c_lim; ++c) {
                int32_t p = p_base + c;
                __m512i v = _mm512_load_si512((const void *)(tile + (size_t)c * 8ULL));
                v_rp = _mm512_xor_si512(v_rp, v);
                ecol_ptr[p] = _mm512_xor_si512(ecol_ptr[p], v);

                if (do_rs) {
#ifdef __GFNI__
                    v_rq = _mm512_xor_si512(v_rq, _mm512_gf2p8mul_epi8(v, _mm512_set1_epi8((char)alpha_col[p])));
#else
                    uint64_t vl[8] __attribute__((aligned(64)));
                    _mm512_store_si512((void *)vl, v);
                    uint8_t ap = alpha_col[p];
                    for (int32_t rr = 0; rr < r_lim; ++rr) rq_lanes[rr] ^= gf256_mul64(vl[rr], ap);
#endif
                }
                if (do_col_rs) {
#ifdef __GFNI__
                    ecol_q_ptr[p] = _mm512_xor_si512(ecol_q_ptr[p], _mm512_gf2p8mul_epi8(v, v_beta_rb));
#else
                    uint64_t vl[8] __attribute__((aligned(64)));
                    uint64_t ql[8] __attribute__((aligned(64)));
                    _mm512_store_si512((void *)vl, v);
                    for (int32_t rr = 0; rr < 8; ++rr) ql[rr] = (rr < r_lim) ? gf256_mul64(vl[rr], beta_row[r_base + rr]) : 0ULL;
                    ecol_q_ptr[p] = _mm512_xor_si512(ecol_q_ptr[p], _mm512_load_si512((const void *)ql));
#endif
                }

                if (do_diag) {
                    int32_t d = use_carry_skew ? (d_row + p) : ((d_row + p >= K_live) ? (d_row + p - K_live) : (d_row + p));
                    __m512i vd = _mm512_loadu_si512((const void *)(diag_buf + d));
                    _mm512_storeu_si512((void *)(diag_buf + d), _mm512_xor_si512(vd, v));
                }
                if (do_anti) {
                    int32_t a_lo = use_carry_skew ? (a_row + p) : ((a_row + p >= K_live) ? (a_row + p - K_live) : (a_row + p));
                    __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v);
                    __m512i va = _mm512_loadu_si512((const void *)(anti_buf + a_lo));
                    _mm512_storeu_si512((void *)(anti_buf + a_lo), _mm512_xor_si512(va, v_rev));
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

#ifdef __GFNI__
    if (use_carry_skew && full_cblk > 0 && do_diag && do_anti) {
        int32_t d_tail = d_row + full_cblk * 8;
        __m512i vd_old = _mm512_loadu_si512((const void *)(diag_buf + d_tail));
        _mm512_storeu_si512((void *)(diag_buf + d_tail), _mm512_xor_si512(vd_old, v_diag_carry));

        int32_t a_tail = a_row + full_cblk * 8;
        __m512i va_old = _mm512_loadu_si512((const void *)(anti_buf + a_tail));
        _mm512_storeu_si512((void *)(anti_buf + a_tail), _mm512_xor_si512(va_old, v_anti_carry));
    }
#else
    (void)v_diag_carry;
    (void)v_anti_carry;
    (void)full_cblk;
    (void)v_zero;
#endif

    _mm512_store_si512((void *)rp_lanes, v_rp);
    if (do_rs) {
#ifdef __GFNI__
        _mm512_store_si512((void *)rq_lanes, v_rq);
#endif
    } else {
        (void)v_rq;
    }
    for (int32_t r = 0; r < r_lim; ++r) {
        out_rp[r_base + r] = rp_lanes[r];
        if (do_rs) out_rs_row[r_base + r] = rq_lanes[r];
        out_tag_a[r_base + r] = mod_m61_u128(row_acc_a[r]);
        out_tag_b[r_base + r] = mod_m61_u128(row_acc_b[r]);
    }
}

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
    const uint8_t * restrict alpha_col,
    const uint8_t * restrict beta_row,
    __m512i * restrict e_col_vec_all,
    __m512i * restrict e_col_q_vec_all,
    uint64_t * restrict tl_diag_xor_buf,
    uint64_t * restrict tl_anti_xor_buf,
    int32_t K_pad,
    int32_t K_diag_stride,
    uint64_t * restrict out_rp,
    uint64_t * restrict out_rs_row,
    uint64_t * restrict out_tag_a,
    uint64_t * restrict out_tag_b,
    uint64_t * restrict out_col_xor,
    uint64_t * restrict out_rs_col,
    uint64_t * restrict out_diag_xor,
    uint64_t * restrict out_anti_xor,
    int32_t use_carry_skew,
    int32_t eff_threads
) {
    const int32_t do_diag = (out_diag_xor != NULL);
    const int32_t do_anti = (out_anti_xor != NULL);
    const int32_t do_rs = (out_rs_row != NULL && alpha_col != NULL);
    const int32_t do_col_rs = (out_rs_col != NULL && beta_row != NULL);
    const size_t diag_clear_len = use_carry_skew ? (size_t)(2 * K_live + 16) : (size_t)(K_live + 8);

    if (eff_threads <= 1 || n_rblk < 8) {
        __m512i * restrict e_col_vec = e_col_vec_all;
        __m512i * restrict e_col_q_vec = do_col_rs ? e_col_q_vec_all : NULL;
        memset(e_col_vec, 0, (size_t)K_live * sizeof(__m512i));
        if (do_col_rs) memset(e_col_q_vec, 0, (size_t)K_live * sizeof(__m512i));
        if (do_diag) memset(out_diag_xor, 0, diag_clear_len * sizeof(uint64_t));
        if (do_anti) memset(out_anti_xor, 0, diag_clear_len * sizeof(uint64_t));

        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            aosoa_pass_dual_avx512_rb_worker(
                aosoa, rb, N, K_live, n_cblk,
                KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
                alpha_col, beta_row, e_col_vec, e_col_q_vec, out_diag_xor, out_anti_xor,
                out_rp, out_rs_row, out_tag_a, out_tag_b,
                do_diag, do_anti, do_rs, do_col_rs, use_carry_skew
            );
        }

        for (int32_t p = 0; p < K_live; ++p) {
            out_col_xor[p] = hxor_m512_u64(e_col_vec[p]);
            if (do_col_rs) out_rs_col[p] = hxor_m512_u64(e_col_q_vec[p]);
        }
        if (do_diag) {
            if (use_carry_skew) fold_double_parity_buf(out_diag_xor, K_live);
            else fold_padded_parity_tail(out_diag_xor, K_live);
        }
        if (do_anti) {
            if (use_carry_skew) fold_double_parity_buf(out_anti_xor, K_live);
            else fold_padded_parity_tail(out_anti_xor, K_live);
        }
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
        __m512i * restrict my_ecol_q = do_col_rs ? (e_col_q_vec_all + (size_t)tid * (size_t)K_pad) : NULL;
        memset(my_ecol, 0, (size_t)K_live * sizeof(__m512i));
        if (do_col_rs) memset(my_ecol_q, 0, (size_t)K_live * sizeof(__m512i));
        uint64_t * restrict my_ediag = do_diag ? (tl_diag_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_diag) memset(my_ediag, 0, diag_clear_len * sizeof(uint64_t));
        uint64_t * restrict my_eanti = do_anti ? (tl_anti_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_anti) memset(my_eanti, 0, diag_clear_len * sizeof(uint64_t));

        #pragma omp for schedule(static)
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            aosoa_pass_dual_avx512_rb_worker(
                aosoa, rb, N, K_live, n_cblk,
                KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
                alpha_col, beta_row, my_ecol, my_ecol_q, my_ediag, my_eanti,
                out_rp, out_rs_row, out_tag_a, out_tag_b,
                do_diag, do_anti, do_rs, do_col_rs, use_carry_skew
            );
        }

        if (do_diag) {
            if (use_carry_skew) fold_double_parity_buf(my_ediag, K_live);
            else fold_padded_parity_tail(my_ediag, K_live);
        }
        if (do_anti) {
            if (use_carry_skew) fold_double_parity_buf(my_eanti, K_live);
            else fold_padded_parity_tail(my_eanti, K_live);
        }

        #pragma omp barrier

        #pragma omp for schedule(static)
        for (int32_t p = 0; p < K_live; ++p) {
            __m512i acc_c = _mm512_setzero_si512();
            __m512i cq_acc = _mm512_setzero_si512();
            for (int32_t t = 0; t < actual_t; ++t) {
                acc_c = _mm512_xor_si512(acc_c, e_col_vec_all[(size_t)t * (size_t)K_pad + (size_t)p]);
                if (do_col_rs) cq_acc = _mm512_xor_si512(cq_acc, e_col_q_vec_all[(size_t)t * (size_t)K_pad + (size_t)p]);
            }
            out_col_xor[p] = hxor_m512_u64(acc_c);
            if (do_col_rs) out_rs_col[p] = hxor_m512_u64(cq_acc);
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

