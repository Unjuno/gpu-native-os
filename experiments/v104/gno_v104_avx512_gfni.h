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

/* Exact 64-byte-parallel GF(2^8) multiply mod 0x11B: hardware AVX-512 GFNI or bit-exact SWAR */
static inline __m512i gf256_mul_m512(__m512i v, __m512i v_w) {
#ifdef __GFNI__
    return _mm512_gf2p8mul_epi8(v, v_w);
#else
    uint64_t lanes[8] __attribute__((aligned(64)));
    uint64_t wlanes[8] __attribute__((aligned(64)));
    _mm512_store_si512((void *)lanes, v);
    _mm512_store_si512((void *)wlanes, v_w);
    for (int32_t r = 0; r < 8; ++r) {
        lanes[r] = gf256_mul_u64_by_u8(lanes[r], (uint8_t)(wlanes[r] & 0xFFULL));
    }
    return _mm512_load_si512((const void *)lanes);
#endif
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
    uint64_t * restrict wcol_p,
    uint64_t * restrict wrow_p,
    const __m512i * restrict w_row_vec,
    const uint8_t * restrict w_col,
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
    uint64_t * restrict tl_wcol_dirty_acc,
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
    const int32_t do_wcol = (wcol_p != NULL && w_row_vec != NULL);
    const int32_t do_wrow = (wrow_p != NULL && w_col != NULL);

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
            __m512i v_wcol_acc = _mm512_setzero_si512();
            __m512i v_wc = do_wrow ? _mm512_set1_epi8((char)w_col[p]) : _mm512_setzero_si512();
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
                if (do_wcol) {
                    v_wcol_acc = _mm512_xor_si512(v_wcol_acc, gf256_mul_m512(v_delta, w_row_vec[rb]));
                }
                if (do_wrow) {
                    __m512i v_wr = _mm512_load_si512((const void *)(wrow_p + i));
                    _mm512_store_si512((void *)(wrow_p + i), _mm512_xor_si512(v_wr, gf256_mul_m512(v_delta, v_wc)));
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
                if (do_wcol) {
                    v_wcol_acc = _mm512_xor_si512(v_wcol_acc, gf256_mul_m512(v_delta_m, w_row_vec[full_rblk]));
                }
                if (do_wrow) {
                    __m512i v_wr = _mm512_load_si512((const void *)(wrow_p + i));
                    _mm512_store_si512((void *)(wrow_p + i), _mm512_xor_si512(v_wr, gf256_mul_m512(v_delta_m, v_wc)));
                }
            }
            col_p[p] ^= hxor_m512_u64(v_col_acc);
            if (do_wcol) wcol_p[p] ^= hxor_m512_u64(v_wcol_acc);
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
        uint64_t *my_wacc = do_wcol ? (tl_wcol_dirty_acc + (size_t)tid * (size_t)dirty_stride) : NULL;
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            my_acc[m] = 0ULL;
            if (do_wcol) my_wacc[m] = 0ULL;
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

            uint64_t start_base = base + (uint64_t)rb_start * 56ULL;
            __m512i v_delta = _mm512_add_epi64(_mm512_set1_epi64(start_base), v_ramp);
            __m512i v_col_acc = _mm512_setzero_si512();
            __m512i v_wcol_acc = _mm512_setzero_si512();
            __m512i v_wc = do_wrow ? _mm512_set1_epi8((char)w_col[p]) : _mm512_setzero_si512();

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
                if (do_wcol) {
                    v_wcol_acc = _mm512_xor_si512(v_wcol_acc, gf256_mul_m512(v_delta, w_row_vec[rb]));
                }
                if (do_wrow) {
                    __m512i v_wr = _mm512_load_si512((const void *)(wrow_p + i));
                    _mm512_store_si512((void *)(wrow_p + i), _mm512_xor_si512(v_wr, gf256_mul_m512(v_delta, v_wc)));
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
                if (do_wcol) {
                    v_wcol_acc = _mm512_xor_si512(v_wcol_acc, gf256_mul_m512(v_delta_m, w_row_vec[full_rblk]));
                }
                if (do_wrow) {
                    __m512i v_wr = _mm512_load_si512((const void *)(wrow_p + i));
                    _mm512_store_si512((void *)(wrow_p + i), _mm512_xor_si512(v_wr, gf256_mul_m512(v_delta_m, v_wc)));
                }
            }

            my_acc[m] = hxor_m512_u64(v_col_acc);
            if (do_wcol) my_wacc[m] = hxor_m512_u64(v_wcol_acc);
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
        uint64_t wacc = 0ULL;
        for (int32_t t = 0; t < actual_t; ++t) {
            acc ^= tl_dirty_acc[(size_t)t * (size_t)dirty_stride + (size_t)m];
            if (do_wcol) wacc ^= tl_wcol_dirty_acc[(size_t)t * (size_t)dirty_stride + (size_t)m];
        }
        col_p[p] ^= acc;
        if (do_wcol) wcol_p[p] ^= wacc;
    }
#else
    (void)tl_dirty_acc;
    (void)tl_wcol_dirty_acc;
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
    __m512i * restrict e_wcol_vec_all,
    const __m512i * restrict w_row_vec,
    const uint8_t * restrict w_col,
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
    uint64_t * restrict out_wcol_xor,
    uint64_t * restrict out_wrow,
    int32_t eff_threads
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i v_rev_idx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
    const int32_t do_diag = (out_diag_xor != NULL);
    const int32_t do_anti = (out_anti_xor != NULL);
    const int32_t do_wcol = (out_wcol_xor != NULL && w_row_vec != NULL && e_wcol_vec_all != NULL);
    const int32_t do_wrow = (out_wrow != NULL && w_col != NULL);

    if (eff_threads <= 1 || n_rblk < 8) {
        __m512i * restrict e_col_vec = e_col_vec_all;
        __m512i * restrict e_wcol_vec = e_wcol_vec_all;
        memset(e_col_vec, 0, (size_t)K_live * sizeof(__m512i));
        if (do_wcol) memset(e_wcol_vec, 0, (size_t)K_live * sizeof(__m512i));
        if (do_diag) memset(out_diag_xor, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        if (do_anti) memset(out_anti_xor, 0, (size_t)(K_live + 8) * sizeof(uint64_t));

        uint64_t alo[8] __attribute__((aligned(64)));
        uint64_t ahi[8] __attribute__((aligned(64)));
        uint64_t blo[8] __attribute__((aligned(64)));
        uint64_t bhi[8] __attribute__((aligned(64)));
        uint64_t rp_lanes[8] __attribute__((aligned(64)));
        uint64_t wrow_lanes[8] __attribute__((aligned(64)));

        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;
            __m512i v_w = do_wcol ? w_row_vec[rb] : _mm512_setzero_si512();

            __m512i v_rp = _mm512_setzero_si512();
            __m512i v_wrow = _mm512_setzero_si512();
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
                        if (do_wcol) {
                            e_wcol_vec[p] = _mm512_xor_si512(e_wcol_vec[p], gf256_mul_m512(v, v_w));
                        }
                        if (do_wrow) {
                            __m512i v_wc = _mm512_set1_epi8((char)w_col[p]);
                            v_wrow = _mm512_xor_si512(v_wrow, gf256_mul_m512(v, v_wc));
                        }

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
            if (do_wrow) _mm512_store_si512((void *)wrow_lanes, v_wrow);
            for (int32_t r = 0; r < r_lim; ++r) {
                out_rp[r_base + r] = rp_lanes[r];
                if (do_wrow) out_wrow[r_base + r] = wrow_lanes[r];
                out_tag_a[r_base + r] = mod_m61_u128(row_acc_a[r]);
                out_tag_b[r_base + r] = mod_m61_u128(row_acc_b[r]);
            }
        }

        for (int32_t p = 0; p < K_live; ++p) {
            out_col_xor[p] = hxor_m512_u64(e_col_vec[p]);
            if (do_wcol) out_wcol_xor[p] = hxor_m512_u64(e_wcol_vec[p]);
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
        __m512i * restrict my_ewcol = do_wcol ? (e_wcol_vec_all + (size_t)tid * (size_t)K_pad) : NULL;
        if (do_wcol) memset(my_ewcol, 0, (size_t)K_live * sizeof(__m512i));
        uint64_t * restrict my_ediag = do_diag ? (tl_diag_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_diag) memset(my_ediag, 0, (size_t)(K_live + 8) * sizeof(uint64_t));
        uint64_t * restrict my_eanti = do_anti ? (tl_anti_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        if (do_anti) memset(my_eanti, 0, (size_t)(K_live + 8) * sizeof(uint64_t));

        uint64_t alo[8] __attribute__((aligned(64)));
        uint64_t ahi[8] __attribute__((aligned(64)));
        uint64_t blo[8] __attribute__((aligned(64)));
        uint64_t bhi[8] __attribute__((aligned(64)));
        uint64_t rp_lanes[8] __attribute__((aligned(64)));
        uint64_t wrow_lanes[8] __attribute__((aligned(64)));

        #pragma omp for schedule(static)
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;
            __m512i v_w = do_wcol ? w_row_vec[rb] : _mm512_setzero_si512();

            __m512i v_rp = _mm512_setzero_si512();
            __m512i v_wrow = _mm512_setzero_si512();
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
                        if (do_wcol) {
                            my_ewcol[p] = _mm512_xor_si512(my_ewcol[p], gf256_mul_m512(v, v_w));
                        }
                        if (do_wrow) {
                            __m512i v_wc = _mm512_set1_epi8((char)w_col[p]);
                            v_wrow = _mm512_xor_si512(v_wrow, gf256_mul_m512(v, v_wc));
                        }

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
            if (do_wrow) _mm512_store_si512((void *)wrow_lanes, v_wrow);
            for (int32_t r = 0; r < r_lim; ++r) {
                out_rp[r_base + r] = rp_lanes[r];
                if (do_wrow) out_wrow[r_base + r] = wrow_lanes[r];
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
            if (do_wcol) {
                __m512i acc_w = _mm512_setzero_si512();
                for (int32_t t = 0; t < actual_t; ++t) {
                    acc_w = _mm512_xor_si512(acc_w, e_wcol_vec_all[(size_t)t * (size_t)K_pad + (size_t)p]);
                }
                out_wcol_xor[p] = hxor_m512_u64(acc_w);
            }
        }
    }
#else
    (void)e_wcol_vec_all;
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
