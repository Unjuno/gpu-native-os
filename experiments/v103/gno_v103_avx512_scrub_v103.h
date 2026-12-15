#ifdef __AVX512IFMA__
/*
 * NEW in v10.3: STLF-Free Register-Carry (valignq) + Hardware GFNI Single-Pass AoSoA Scrub!
 * - Eliminates the 15-cycle Store-to-Load Forwarding (STLF) stall in v10.1/v10.2's diag_p
 *   and anti_p inner loops by accumulating each 8x8 tile's 8 columns in two ZMM registers
 *   (acc_lo, acc_hi) via single-cycle _mm512_alignr_epi64 (valignq) + register carry across tiles,
 *   cutting L1d diag/anti loads & stores by 8x and removing all wrap-around branches via a
 *   double-sized (2*K_live + 16) buffer folded once post-loop.
 * - Simultaneously computes 5th-axis GF(2^8) weighted row parity (out_gf_row) in ONE ZMM
 *   register via single-cycle hardware AVX-512 GFNI (_mm512_gf2p8mul_epi8).
 */
#define GNO_V103_COL_BODY(C_IDX, V_VAR) do { \
    int32_t _p = p_base + (C_IDX); \
    v_rp = _mm512_xor_si512(v_rp, (V_VAR)); \
    v_gf = _mm512_xor_si512(v_gf, gf256_mul_m512((V_VAR), gf_w[_p])); \
    my_ecol[_p] = _mm512_xor_si512(my_ecol[_p], (V_VAR)); \
    __m512i _v_lo = _mm512_and_si512((V_VAR), v_mask32); \
    __m512i _v_hi = _mm512_srli_epi64((V_VAR), 32); \
    __m512i _kl0a = _mm512_set1_epi64(KL0_a[_p]); \
    __m512i _kl1a = _mm512_set1_epi64(KL1_a[_p]); \
    __m512i _kh0a = _mm512_set1_epi64(KH0_a[_p]); \
    __m512i _kh1a = _mm512_set1_epi64(KH1_a[_p]); \
    acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, _v_lo, _kl0a); \
    acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, _v_lo, _kl0a); \
    acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, _v_lo, _kl1a); \
    acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, _v_hi, _kh0a); \
    acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, _v_hi, _kh0a); \
    acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, _v_hi, _kh1a); \
    __m512i _kl0b = _mm512_set1_epi64(KL0_b[_p]); \
    __m512i _kl1b = _mm512_set1_epi64(KL1_b[_p]); \
    __m512i _kh0b = _mm512_set1_epi64(KH0_b[_p]); \
    __m512i _kh1b = _mm512_set1_epi64(KH1_b[_p]); \
    acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, _v_lo, _kl0b); \
    acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, _v_lo, _kl0b); \
    acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, _v_lo, _kl1b); \
    acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, _v_hi, _kh0b); \
    acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, _v_hi, _kh0b); \
    acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, _v_hi, _kh1b); \
} while (0)

static void aosoa_pass_dual_stlf_free_gfni_avx512(
    const uint64_t * restrict aosoa,
    int32_t N,
    int32_t K_live,
    int32_t n_rblk,
    int32_t n_cblk,
    const uint8_t * restrict gf_w,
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
    uint64_t * restrict out_gf_row,
    uint64_t * restrict out_tag_a,
    uint64_t * restrict out_tag_b,
    uint64_t * restrict out_col_xor,
    uint64_t * restrict out_diag_xor,
    uint64_t * restrict out_anti_xor,
    int32_t eff_threads
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i v_rev_idx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
    const __m512i v_zero = _mm512_setzero_si512();
    const int32_t fold_len = 2 * K_live + 16;

    if (eff_threads <= 1 || n_rblk < 8) {
        __m512i * restrict my_ecol = e_col_vec_all;
        memset(my_ecol, 0, (size_t)K_live * sizeof(__m512i));
        memset(out_diag_xor, 0, (size_t)fold_len * sizeof(uint64_t));
        memset(out_anti_xor, 0, (size_t)fold_len * sizeof(uint64_t));

        uint64_t alo[8] __attribute__((aligned(64)));
        uint64_t ahi[8] __attribute__((aligned(64)));
        uint64_t blo[8] __attribute__((aligned(64)));
        uint64_t bhi[8] __attribute__((aligned(64)));
        uint64_t rp_lanes[8] __attribute__((aligned(64)));
        uint64_t gf_lanes[8] __attribute__((aligned(64)));

        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;

            __m512i v_rp = _mm512_setzero_si512();
            __m512i v_gf = _mm512_setzero_si512();
            __m512i carry_diag = _mm512_setzero_si512();
            __m512i carry_anti = _mm512_setzero_si512();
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
                    if (cb < full_cblk) {
                        __m512i v0 = _mm512_load_si512((const void *)(tile + 0));
                        __m512i v1 = _mm512_load_si512((const void *)(tile + 8));
                        __m512i v2 = _mm512_load_si512((const void *)(tile + 16));
                        __m512i v3 = _mm512_load_si512((const void *)(tile + 24));
                        __m512i v4 = _mm512_load_si512((const void *)(tile + 32));
                        __m512i v5 = _mm512_load_si512((const void *)(tile + 40));
                        __m512i v6 = _mm512_load_si512((const void *)(tile + 48));
                        __m512i v7 = _mm512_load_si512((const void *)(tile + 56));

                        GNO_V103_COL_BODY(0, v0);
                        GNO_V103_COL_BODY(1, v1);
                        GNO_V103_COL_BODY(2, v2);
                        GNO_V103_COL_BODY(3, v3);
                        GNO_V103_COL_BODY(4, v4);
                        GNO_V103_COL_BODY(5, v5);
                        GNO_V103_COL_BODY(6, v6);
                        GNO_V103_COL_BODY(7, v7);

                        /* STLF-Free valignq 8x8 tile accumulation for diag_p */
                        __m512i d_lo = _mm512_xor_si512(carry_diag, v0);
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v1, v_zero, 7));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v2, v_zero, 6));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v3, v_zero, 5));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v4, v_zero, 4));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v5, v_zero, 3));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v6, v_zero, 2));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v7, v_zero, 1));
                        __m512i d_old = _mm512_loadu_si512((const void *)(out_diag_xor + d_row + p_base));
                        _mm512_storeu_si512((void *)(out_diag_xor + d_row + p_base), _mm512_xor_si512(d_old, d_lo));

                        carry_diag = _mm512_alignr_epi64(v_zero, v1, 7);
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v2, 6));
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v3, 5));
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v4, 4));
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v5, 3));
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v6, 2));
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v7, 1));

                        /* STLF-Free valignq 8x8 tile accumulation for anti_p */
                        __m512i r0 = _mm512_permutexvar_epi64(v_rev_idx, v0);
                        __m512i r1 = _mm512_permutexvar_epi64(v_rev_idx, v1);
                        __m512i r2 = _mm512_permutexvar_epi64(v_rev_idx, v2);
                        __m512i r3 = _mm512_permutexvar_epi64(v_rev_idx, v3);
                        __m512i r4 = _mm512_permutexvar_epi64(v_rev_idx, v4);
                        __m512i r5 = _mm512_permutexvar_epi64(v_rev_idx, v5);
                        __m512i r6 = _mm512_permutexvar_epi64(v_rev_idx, v6);
                        __m512i r7 = _mm512_permutexvar_epi64(v_rev_idx, v7);

                        __m512i a_lo = _mm512_xor_si512(carry_anti, r0);
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r1, v_zero, 7));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r2, v_zero, 6));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r3, v_zero, 5));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r4, v_zero, 4));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r5, v_zero, 3));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r6, v_zero, 2));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r7, v_zero, 1));
                        __m512i a_old = _mm512_loadu_si512((const void *)(out_anti_xor + a_row + p_base));
                        _mm512_storeu_si512((void *)(out_anti_xor + a_row + p_base), _mm512_xor_si512(a_old, a_lo));

                        carry_anti = _mm512_alignr_epi64(v_zero, r1, 7);
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r2, 6));
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r3, 5));
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r4, 4));
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r5, 3));
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r6, 2));
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r7, 1));
                    } else {
                        /* Partial tail column-block (K_live % 8 != 0) */
                        int32_t c_lim = K_live - p_base;
                        for (int32_t c = 0; c < c_lim; ++c) {
                            __m512i vc = _mm512_load_si512((const void *)(tile + (size_t)c * 8ULL));
                            GNO_V103_COL_BODY(c, vc);
                            __m512i vd = _mm512_loadu_si512((const void *)(out_diag_xor + d_row + p_base + c));
                            _mm512_storeu_si512((void *)(out_diag_xor + d_row + p_base + c), _mm512_xor_si512(vd, vc));
                            __m512i vrev = _mm512_permutexvar_epi64(v_rev_idx, vc);
                            __m512i va = _mm512_loadu_si512((const void *)(out_anti_xor + a_row + p_base + c));
                            _mm512_storeu_si512((void *)(out_anti_xor + a_row + p_base + c), _mm512_xor_si512(va, vrev));
                        }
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

            /* Flush register carry for diag_p and anti_p at full_cblk * 8 */
            if (full_cblk > 0) {
                int32_t d_end = d_row + full_cblk * 8;
                int32_t a_end = a_row + full_cblk * 8;
                __m512i d_old = _mm512_loadu_si512((const void *)(out_diag_xor + d_end));
                _mm512_storeu_si512((void *)(out_diag_xor + d_end), _mm512_xor_si512(d_old, carry_diag));
                __m512i a_old = _mm512_loadu_si512((const void *)(out_anti_xor + a_end));
                _mm512_storeu_si512((void *)(out_anti_xor + a_end), _mm512_xor_si512(a_old, carry_anti));
            }

            _mm512_store_si512((void *)rp_lanes, v_rp);
            _mm512_store_si512((void *)gf_lanes, v_gf);
            for (int32_t r = 0; r < r_lim; ++r) {
                out_rp[r_base + r] = rp_lanes[r];
                out_gf_row[r_base + r] = gf_lanes[r];
                out_tag_a[r_base + r] = mod_m61_u128(row_acc_a[r]);
                out_tag_b[r_base + r] = mod_m61_u128(row_acc_b[r]);
            }
        }

        for (int32_t p = 0; p < K_live; ++p) {
            out_col_xor[p] = hxor_m512_u64(my_ecol[p]);
        }
        fold_double_parity_tail(out_diag_xor, K_live, fold_len);
        fold_double_parity_tail(out_anti_xor, K_live, fold_len);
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
        uint64_t * restrict my_ediag = tl_diag_xor_buf + (size_t)tid * (size_t)K_diag_stride;
        memset(my_ediag, 0, (size_t)fold_len * sizeof(uint64_t));
        uint64_t * restrict my_eanti = tl_anti_xor_buf + (size_t)tid * (size_t)K_diag_stride;
        memset(my_eanti, 0, (size_t)fold_len * sizeof(uint64_t));

        uint64_t alo[8] __attribute__((aligned(64)));
        uint64_t ahi[8] __attribute__((aligned(64)));
        uint64_t blo[8] __attribute__((aligned(64)));
        uint64_t bhi[8] __attribute__((aligned(64)));
        uint64_t rp_lanes[8] __attribute__((aligned(64)));
        uint64_t gf_lanes[8] __attribute__((aligned(64)));
        int32_t full_cblk = K_live >> 3;

        #pragma omp for schedule(static)
        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            int32_t d_row = r_base % K_live;
            int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;

            __m512i v_rp = _mm512_setzero_si512();
            __m512i v_gf = _mm512_setzero_si512();
            __m512i carry_diag = _mm512_setzero_si512();
            __m512i carry_anti = _mm512_setzero_si512();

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
                    if (cb < full_cblk) {
                        __m512i v0 = _mm512_load_si512((const void *)(tile + 0));
                        __m512i v1 = _mm512_load_si512((const void *)(tile + 8));
                        __m512i v2 = _mm512_load_si512((const void *)(tile + 16));
                        __m512i v3 = _mm512_load_si512((const void *)(tile + 24));
                        __m512i v4 = _mm512_load_si512((const void *)(tile + 32));
                        __m512i v5 = _mm512_load_si512((const void *)(tile + 40));
                        __m512i v6 = _mm512_load_si512((const void *)(tile + 48));
                        __m512i v7 = _mm512_load_si512((const void *)(tile + 56));

                        GNO_V103_COL_BODY(0, v0);
                        GNO_V103_COL_BODY(1, v1);
                        GNO_V103_COL_BODY(2, v2);
                        GNO_V103_COL_BODY(3, v3);
                        GNO_V103_COL_BODY(4, v4);
                        GNO_V103_COL_BODY(5, v5);
                        GNO_V103_COL_BODY(6, v6);
                        GNO_V103_COL_BODY(7, v7);

                        __m512i d_lo = _mm512_xor_si512(carry_diag, v0);
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v1, v_zero, 7));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v2, v_zero, 6));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v3, v_zero, 5));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v4, v_zero, 4));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v5, v_zero, 3));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v6, v_zero, 2));
                        d_lo = _mm512_xor_si512(d_lo, _mm512_alignr_epi64(v7, v_zero, 1));
                        __m512i d_old = _mm512_loadu_si512((const void *)(my_ediag + d_row + p_base));
                        _mm512_storeu_si512((void *)(my_ediag + d_row + p_base), _mm512_xor_si512(d_old, d_lo));

                        carry_diag = _mm512_alignr_epi64(v_zero, v1, 7);
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v2, 6));
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v3, 5));
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v4, 4));
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v5, 3));
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v6, 2));
                        carry_diag = _mm512_xor_si512(carry_diag, _mm512_alignr_epi64(v_zero, v7, 1));

                        __m512i r0 = _mm512_permutexvar_epi64(v_rev_idx, v0);
                        __m512i r1 = _mm512_permutexvar_epi64(v_rev_idx, v1);
                        __m512i r2 = _mm512_permutexvar_epi64(v_rev_idx, v2);
                        __m512i r3 = _mm512_permutexvar_epi64(v_rev_idx, v3);
                        __m512i r4 = _mm512_permutexvar_epi64(v_rev_idx, v4);
                        __m512i r5 = _mm512_permutexvar_epi64(v_rev_idx, v5);
                        __m512i r6 = _mm512_permutexvar_epi64(v_rev_idx, v6);
                        __m512i r7 = _mm512_permutexvar_epi64(v_rev_idx, v7);

                        __m512i a_lo = _mm512_xor_si512(carry_anti, r0);
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r1, v_zero, 7));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r2, v_zero, 6));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r3, v_zero, 5));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r4, v_zero, 4));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r5, v_zero, 3));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r6, v_zero, 2));
                        a_lo = _mm512_xor_si512(a_lo, _mm512_alignr_epi64(r7, v_zero, 1));
                        __m512i a_old = _mm512_loadu_si512((const void *)(my_eanti + a_row + p_base));
                        _mm512_storeu_si512((void *)(my_eanti + a_row + p_base), _mm512_xor_si512(a_old, a_lo));

                        carry_anti = _mm512_alignr_epi64(v_zero, r1, 7);
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r2, 6));
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r3, 5));
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r4, 4));
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r5, 3));
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r6, 2));
                        carry_anti = _mm512_xor_si512(carry_anti, _mm512_alignr_epi64(v_zero, r7, 1));
                    } else {
                        int32_t c_lim = K_live - p_base;
                        for (int32_t c = 0; c < c_lim; ++c) {
                            __m512i vc = _mm512_load_si512((const void *)(tile + (size_t)c * 8ULL));
                            GNO_V103_COL_BODY(c, vc);
                            __m512i vd = _mm512_loadu_si512((const void *)(my_ediag + d_row + p_base + c));
                            _mm512_storeu_si512((void *)(my_ediag + d_row + p_base + c), _mm512_xor_si512(vd, vc));
                            __m512i vrev = _mm512_permutexvar_epi64(v_rev_idx, vc);
                            __m512i va = _mm512_loadu_si512((const void *)(my_eanti + a_row + p_base + c));
                            _mm512_storeu_si512((void *)(my_eanti + a_row + p_base + c), _mm512_xor_si512(va, vrev));
                        }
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

            if (full_cblk > 0) {
                int32_t d_end = d_row + full_cblk * 8;
                int32_t a_end = a_row + full_cblk * 8;
                __m512i d_old = _mm512_loadu_si512((const void *)(my_ediag + d_end));
                _mm512_storeu_si512((void *)(my_ediag + d_end), _mm512_xor_si512(d_old, carry_diag));
                __m512i a_old = _mm512_loadu_si512((const void *)(my_eanti + a_end));
                _mm512_storeu_si512((void *)(my_eanti + a_end), _mm512_xor_si512(a_old, carry_anti));
            }

            _mm512_store_si512((void *)rp_lanes, v_rp);
            _mm512_store_si512((void *)gf_lanes, v_gf);
            for (int32_t r = 0; r < r_lim; ++r) {
                out_rp[r_base + r] = rp_lanes[r];
                out_gf_row[r_base + r] = gf_lanes[r];
                out_tag_a[r_base + r] = mod_m61_u128(row_acc_a[r]);
                out_tag_b[r_base + r] = mod_m61_u128(row_acc_b[r]);
            }
        }

        fold_double_parity_tail(my_ediag, K_live, fold_len);
        fold_double_parity_tail(my_eanti, K_live, fold_len);

        #pragma omp barrier

        #pragma omp for schedule(static)
        for (int32_t p = 0; p < K_live; ++p) {
            __m512i acc_c = _mm512_setzero_si512();
            uint64_t acc_d = 0ULL;
            uint64_t acc_a = 0ULL;
            for (int32_t t = 0; t < actual_t; ++t) {
                acc_c = _mm512_xor_si512(acc_c, e_col_vec_all[(size_t)t * (size_t)K_pad + (size_t)p]);
                acc_d ^= tl_diag_xor_buf[(size_t)t * (size_t)K_diag_stride + (size_t)p];
                acc_a ^= tl_anti_xor_buf[(size_t)t * (size_t)K_diag_stride + (size_t)p];
            }
            out_col_xor[p] = hxor_m512_u64(acc_c);
            out_diag_xor[p] = acc_d;
            out_anti_xor[p] = acc_a;
        }
    }
#else
    (void)tl_diag_xor_buf;
    (void)tl_anti_xor_buf;
    (void)K_pad;
    (void)K_diag_stride;
#endif
}
#undef GNO_V103_COL_BODY
#endif
