#ifdef __AVX512IFMA__
static inline __m512i gf256_mul_m512(__m512i v, uint8_t w) {
#ifdef __GFNI__
    return _mm512_gf2p8mul_epi8(v, _mm512_set1_epi8((char)w));
#else
    if (w == 0U) return _mm512_setzero_si512();
    if (w == 1U) return v;
    const __m512i v_mask_hi = _mm512_set1_epi8((char)0x80U);
    const __m512i v_mask_fe = _mm512_set1_epi8((char)0xFEU);
    const __m512i v_poly    = _mm512_set1_epi8((char)0x1BU);
    __m512i res = _mm512_setzero_si512();
    __m512i a = v;
    for (int bit = 0; bit < 8; ++bit) {
        if (w & (1U << bit)) res = _mm512_xor_si512(res, a);
        __mmask64 m_hi = _mm512_test_epi8_mask(a, v_mask_hi);
        a = _mm512_and_si512(_mm512_slli_epi16(a, 1), v_mask_fe);
        a = _mm512_xor_si512(a, _mm512_maskz_mov_epi8(m_hi, v_poly));
    }
    return res;
#endif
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
    uint64_t * restrict gf_row_p,
    const uint8_t * restrict gf_w,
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
    const int32_t do_gf = (gf_row_p != NULL && gf_w != NULL);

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
                if (do_gf) {
                    __m512i v_gf = _mm512_load_si512((const void *)(gf_row_p + i));
                    _mm512_store_si512((void *)(gf_row_p + i), _mm512_xor_si512(v_gf, gf256_mul_m512(v_delta, gf_w[p])));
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
                if (do_gf) {
                    __m512i v_gf = _mm512_load_si512((const void *)(gf_row_p + i));
                    _mm512_store_si512((void *)(gf_row_p + i), _mm512_xor_si512(v_gf, gf256_mul_m512(v_delta_m, gf_w[p])));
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
                if (do_gf) {
                    __m512i v_gf = _mm512_load_si512((const void *)(gf_row_p + i));
                    _mm512_store_si512((void *)(gf_row_p + i), _mm512_xor_si512(v_gf, gf256_mul_m512(v_delta, gf_w[p])));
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
                if (do_gf) {
                    __m512i v_gf = _mm512_load_si512((const void *)(gf_row_p + i));
                    _mm512_store_si512((void *)(gf_row_p + i), _mm512_xor_si512(v_gf, gf256_mul_m512(v_delta_m, gf_w[p])));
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
#endif /* __AVX512IFMA__ */
