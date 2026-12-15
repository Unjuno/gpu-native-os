/* GPU-Native OS v10.3 Main Runtime, Peeling + Step 5b Unified GF(2^8) Solver & 122-Bit Gate */
#include "gno_v105_6d_nongeom_kernels.h"
/* ======================== Main Experiment Entrypoint ======================== */
/*
 * Tiers:
 *   0 = plain_unprotected
 *   1 = v99_single_ecc_122bit
 *   2 = v100_2d_peel_122bit
 *   3 = v101_3d_diag_122bit
 *   4 = v102_4d_gf2_122bit           (v10.2 baseline, non-sliding)
 *   5 = v103_5d_rs_scalar            (5D GF(2^8) RS + Step 5b Unified GF(2^8), pure scalar)
 *   6 = v103_5d_rs_sliding_simd_1T   (5D GF(2^8) RS + Sliding-Tile Zero-STLF + GFNI/AVX-512, 1T)
 *   7 = v103_5d_rs_sliding_auto_omp  (5D GF(2^8) RS + Sliding-Tile + AUTO-OMP-v2, static scrub)
 *   8 = v103_5d_rs_sliding_adaptive  (Full v10.3: Adaptive_S8_S1 + Sliding-Tile + 5D RS + AUTO-OMP-v2)
 *
 * Fault Modes:
 *   0..15 = v10.2 modes (15 = 4d_octagonal_8word_kernel -> REPAIRED 8/8 in v10.3!)
 *   16 = dense_4x4_16word_rs_burst              (16-word 4x4 full dense -> REPAIRED 16/16 in v10.3!)
 *   17 = dense_4x5_20word_rs_burst              (20-word 4x5 full dense -> REPAIRED 20/20 in v10.3!)
 *   18 = non_solvable_5x4_20word_rs_kernel      (20-word 5x4 rank=19<20 -> STRICTLY REJECTED, sil=0!)
 *   19 = mixed_5d_rs_cycle_storm                (8 epochs ep=7..14 alternating 8-word octagon & 16-word 4x4 dense = 96 words!)
 */
int gno_v105_run_6d_nongeom_rs(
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
    NonGeom6DRSResult *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0 || scrub_interval <= 0) return -1;
    if (tier < 0 || tier > 8 || fault_mode < 0 || fault_mode > 26) return -1;
    if (!X_init || !out) return -1;

    init_gf256_tables();
#ifdef __AVX512IFMA__
    init_gf256_col_vec_ctx();
#endif

    const int32_t is_dual = (tier >= 1);
    const int32_t use_aosoa = (tier >= 1);
    const int32_t want_ifma = (tier == 1 || tier == 2 || tier == 3 || tier == 4 || tier == 5 || tier >= 7);
    const int32_t use_rekey = (tier >= 1);
    const int32_t use_peel = (tier >= 2);
    const int32_t use_3d_diag = (tier >= 3);
    const int32_t use_4d_anti = (tier >= 4);
    const int32_t use_5d_rs = (tier >= 5);
    const int32_t use_6d_rrow = (tier >= 5);
    const int32_t use_ng = (tier >= 6);
    const int32_t use_sliding = (tier == 5 || tier >= 7);
    const int32_t auto_omp_v2 = (tier >= 7);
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
            { threads_used = omp_get_num_threads(); }
        }
#else
        threads_used = 1;
#endif
    }
    int32_t max_t_alloc = (eff_threads > 1) ? eff_threads : 1;

    uint64_t *state = NULL;
    uint64_t *aosoa = NULL;
    if (use_aosoa) {
        size_t aosoa_words = (size_t)n_rblk * (size_t)n_cblk * 64ULL;
        aosoa = (uint64_t *)aligned_alloc(64, round_up_64(aosoa_words * sizeof(uint64_t)));
        if (!aosoa) return -2;
        memset(aosoa, 0, aosoa_words * sizeof(uint64_t));
        for (int32_t i = 0; i < N; ++i) {
            for (int32_t p = 0; p < K_live; ++p) {
                aosoa[aosoa_index(i, p, n_cblk)] = X_init[(size_t)i * (size_t)K_live + (size_t)p];
            }
        }
    } else {
        state = (uint64_t *)malloc(n_words * sizeof(uint64_t));
        if (!state) return -2;
        memcpy(state, X_init, n_words * sizeof(uint64_t));
    }

    uint64_t *row_p = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));
    uint64_t *row_tag_a = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));
    uint64_t *row_tag_b = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));
    uint64_t *col_p = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *diag_p = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_diag_stride * sizeof(uint64_t)));
    uint64_t *anti_p = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_diag_stride * sizeof(uint64_t)));
    uint64_t *rcol_p = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *rrow_p = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));

    uint64_t *KL_a = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *KH_a = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *Kpad_a = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));
    uint64_t *KL0_a = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *KL1_a = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *KH0_a = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *KH1_a = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));

    uint64_t *KL_b = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *KH_b = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *Kpad_b = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));
    uint64_t *KL0_b = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *KL1_b = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *KH0_b = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *KH1_b = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));

    uint64_t *sc_rp = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));
    uint64_t *sc_ta = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));
    uint64_t *sc_tb = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));
    uint64_t *e_row = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));
    uint64_t *e_col = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *e_diag = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_diag_stride * sizeof(uint64_t)));
    uint64_t *e_anti = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_diag_stride * sizeof(uint64_t)));
    uint64_t *e_rcol = (uint64_t *)aligned_alloc(64, round_up_64((size_t)K_pad * sizeof(uint64_t)));
    uint64_t *sc_rrow = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));
    uint64_t *e_rrow = (uint64_t *)aligned_alloc(64, round_up_64((size_t)N_pad * sizeof(uint64_t)));
    uint8_t *tag_bad_row = (uint8_t *)calloc((size_t)N_pad, 1);
    uint64_t *stale_row = (uint64_t *)malloc((size_t)K_live * sizeof(uint64_t));

    uint64_t *tl_col_buf = (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_t_alloc * (size_t)K_pad * sizeof(uint64_t)));
    uint64_t *tl_rcol_buf = (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_t_alloc * (size_t)K_pad * sizeof(uint64_t)));
    uint64_t *tl_diag_buf = (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_t_alloc * (size_t)K_diag_stride * sizeof(uint64_t)));
    uint64_t *tl_anti_buf = (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_t_alloc * (size_t)K_diag_stride * sizeof(uint64_t)));
    size_t d_alloc = (dirty_per_epoch > 0) ? (size_t)dirty_per_epoch : 1ULL;
    uint64_t *tl_dirty_acc = (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_t_alloc * d_alloc * sizeof(uint64_t)));
    uint64_t *tl_rcol_dirty_acc = (uint64_t *)aligned_alloc(64, round_up_64((size_t)max_t_alloc * d_alloc * sizeof(uint64_t)));

#ifdef __AVX512IFMA__
    __m512i *e_col_vec_all = (__m512i *)aligned_alloc(64, round_up_64((size_t)max_t_alloc * (size_t)K_pad * sizeof(__m512i)));
    __m512i *e_rcol_vec_all = (__m512i *)aligned_alloc(64, round_up_64((size_t)max_t_alloc * (size_t)K_pad * sizeof(__m512i)));
#else
    (void)want_ifma;
    (void)use_sliding;
#endif

    if (!row_p || !row_tag_a || !row_tag_b || !col_p || !diag_p || !anti_p || !rcol_p || !rrow_p ||
        !KL_a || !KH_a || !Kpad_a || !KL0_a || !KL1_a || !KH0_a || !KH1_a ||
        !KL_b || !KH_b || !Kpad_b || !KL0_b || !KL1_b || !KH0_b || !KH1_b ||
        !sc_rp || !sc_ta || !sc_tb || !e_row || !e_col || !e_diag || !e_anti || !e_rcol || !sc_rrow || !e_rrow ||
        !tag_bad_row || !stale_row || !tl_col_buf || !tl_rcol_buf || !tl_diag_buf || !tl_anti_buf ||
        !tl_dirty_acc || !tl_rcol_dirty_acc
#ifdef __AVX512IFMA__
        || !e_col_vec_all || !e_rcol_vec_all
#endif
    ) {
        free(state); free(aosoa);
        free(row_p); free(row_tag_a); free(row_tag_b); free(col_p); free(diag_p); free(anti_p); free(rcol_p); free(rrow_p);
        free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
        free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
        free(sc_rp); free(sc_ta); free(sc_tb); free(e_row); free(e_col); free(e_diag); free(e_anti); free(e_rcol); free(sc_rrow); free(e_rrow);
        free(tag_bad_row); free(stale_row);
        free(tl_col_buf); free(tl_rcol_buf); free(tl_diag_buf); free(tl_anti_buf);
        free(tl_dirty_acc); free(tl_rcol_dirty_acc);
#ifdef __AVX512IFMA__
        free(e_col_vec_all); free(e_rcol_vec_all);
#endif
        return -2;
    }

    memset(row_p, 0, (size_t)N_pad * sizeof(uint64_t));
    memset(row_tag_a, 0, (size_t)N_pad * sizeof(uint64_t));
    memset(row_tag_b, 0, (size_t)N_pad * sizeof(uint64_t));
    memset(col_p, 0, (size_t)K_pad * sizeof(uint64_t));
    memset(diag_p, 0, (size_t)K_diag_stride * sizeof(uint64_t));
    memset(anti_p, 0, (size_t)K_diag_stride * sizeof(uint64_t));
    memset(rcol_p, 0, (size_t)K_pad * sizeof(uint64_t));
    memset(rrow_p, 0, (size_t)N_pad * sizeof(uint64_t));
    memset(sc_rrow, 0, (size_t)N_pad * sizeof(uint64_t));
    memset(e_rrow, 0, (size_t)N_pad * sizeof(uint64_t));
    memset(Kpad_a, 0, (size_t)N_pad * sizeof(uint64_t));
    memset(Kpad_b, 0, (size_t)N_pad * sizeof(uint64_t));

    uint64_t k0_a = secret_k0, k1_a = secret_k1;
    uint64_t k0_b = secret_k0 ^ KEY_B_XOR0, k1_b = secret_k1 ^ KEY_B_XOR1;
    if (is_dual) {
        derive_m61_keys(k0_a, k1_a, N, K_live, KL_a, KH_a, Kpad_a, KL0_a, KL1_a, KH0_a, KH1_a);
        derive_m61_keys(k0_b, k1_b, N, K_live, KL_b, KH_b, Kpad_b, KL0_b, KL1_b, KH0_b, KH1_b);
    }

    int32_t avx512_ifma_used = 0;
    int32_t gfni_used = 0;
    int32_t sliding_tile_used = 0;
#ifdef __AVX512IFMA__
    if (want_ifma && use_aosoa) {
        avx512_ifma_used = 1;
        if (use_sliding) sliding_tile_used = 1;
#ifdef __GFNI__
        if (use_5d_rs) gfni_used = 1;
#endif
    }
#endif

    uint64_t ecc_meta_bytes = 0ULL;
    if (is_dual) {
        int32_t k_arrays = 1 + (use_3d_diag ? 1 : 0) + (use_4d_anti ? 1 : 0) + (use_5d_rs ? 1 : 0);
        int32_t n_arrays = 3 + (use_6d_rrow ? 1 : 0);
        ecc_meta_bytes = ((uint64_t)N * (uint64_t)n_arrays + (uint64_t)K_live * (uint64_t)k_arrays) * 8ULL;
    }

    uint64_t traffic_bytes = 0ULL;
    int32_t faults_repaired = 0;
    int32_t burst_events_repaired = 0;
    int32_t uncorrectable_detected = 0;
    int32_t gf2_solves = 0;
    int32_t gf256_solves = 0;
    int32_t scrub_count = 0;
    int32_t rekey_count = 0;

    uint64_t stale_rp = 0ULL, stale_tag_a = 0ULL, stale_tag_b = 0ULL;
    int32_t stale_captured = 0;

    int32_t inject_ep = (epochs > 8) ? 8 : (epochs / 2);
    int32_t cur_iv = is_adaptive ? 8 : scrub_interval;
    int32_t clean_streak = 0;

    double t0 = now_us();

    /* Initial parity + MAC build */
    if (is_dual) {
#ifdef __AVX512IFMA__
        if (avx512_ifma_used) {
            aosoa_pass_dual_avx512(
                aosoa, N, K_live, n_rblk, n_cblk,
                KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
                e_col_vec_all, use_5d_rs ? e_rcol_vec_all : NULL,
                use_3d_diag ? tl_diag_buf : NULL, use_4d_anti ? tl_anti_buf : NULL,
                K_pad, K_diag_stride,
                row_p, row_tag_a, row_tag_b, use_6d_rrow ? rrow_p : NULL, col_p,
                use_3d_diag ? diag_p : NULL, use_4d_anti ? anti_p : NULL,
                use_5d_rs ? rcol_p : NULL,
                use_ng, use_sliding, init_scrub_threads
            );
        } else
#endif
        {
            aosoa_pass_dual_scalar(
                aosoa, N, K_live, n_rblk, n_cblk,
                KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                tl_col_buf, use_3d_diag ? tl_diag_buf : NULL,
                use_4d_anti ? tl_anti_buf : NULL, use_5d_rs ? tl_rcol_buf : NULL,
                K_pad, K_diag_stride,
                row_p, row_tag_a, row_tag_b, use_6d_rrow ? rrow_p : NULL, col_p,
                use_3d_diag ? diag_p : NULL, use_4d_anti ? anti_p : NULL,
                use_5d_rs ? rcol_p : NULL,
                use_ng, init_scrub_threads
            );
        }
        traffic_bytes += state_bytes + ecc_meta_bytes;
    }

    for (int32_t ep = 0; ep < epochs; ++ep) {
        /* 1. Epoch Re-Keying + Dirty Updates */
        if (!is_dual) {
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                for (int32_t i = 0; i < N; ++i) {
                    state[(size_t)i * (size_t)K_live + (size_t)p] ^= (base + (uint64_t)i * 7ULL);
                }
            }
            traffic_bytes += dirty_work_bytes;
        } else {
#ifdef __AVX512IFMA__
            if (avx512_ifma_used) {
                epoch_rekey_and_dirty_aosoa_avx512(
                    aosoa, row_p, row_tag_a, row_tag_b, Kpad_a, Kpad_b, use_6d_rrow ? rrow_p : NULL,
                    col_p, use_3d_diag ? diag_p : NULL, use_4d_anti ? anti_p : NULL,
                    use_5d_rs ? rcol_p : NULL,
                    KL_a, KH_a, KL_b, KH_b,
                    N, K_live, n_rblk, n_cblk, ep, dirty_per_epoch,
                    k1_a, k1_b, tl_dirty_acc, use_5d_rs ? tl_rcol_dirty_acc : NULL,
                    use_3d_diag ? tl_diag_buf : NULL, use_4d_anti ? tl_anti_buf : NULL,
                    K_diag_stride, use_ng, dirty_threads
                );
            } else
#endif
            {
                epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
                for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                    int32_t p = (ep * dirty_per_epoch + m) % K_live;
                    uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                    dirty_col_update_aosoa_scalar(
                        aosoa, row_p, row_tag_a, row_tag_b, use_6d_rrow ? rrow_p : NULL, col_p,
                        use_3d_diag ? diag_p : NULL, use_4d_anti ? anti_p : NULL,
                        use_5d_rs ? rcol_p : NULL,
                        N, K_live, n_rblk, n_cblk, p, base,
                        KL_a[p], KH_a[p], KL_b[p], KH_b[p], use_ng
                    );
                }
            }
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
                uint8_t wr1 = row_weight_gf256(r1, use_ng);
                for (int32_t p = 0; p < K_live; ++p) {
                    uint64_t curr_val = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, p);
                    uint64_t stale_val = stale_row[p];
                    uint64_t diff = curr_val ^ stale_val;
                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, p, stale_val);
                    col_p[p] ^= diff;
                    if (use_3d_diag) diag_p[(r1 + p) % K_live] ^= diff;
                    if (use_4d_anti) anti_p[anti_idx(r1, p, K_live)] ^= diff;
                    if (use_5d_rs) rcol_p[p] ^= gf256_mul_u64(diff, wr1);
                }
                row_p[r1] = stale_rp;
                row_tag_a[r1] = stale_tag_a;
                if (is_dual) row_tag_b[r1] = stale_tag_b;
            }
        } else if (fault_mode >= 1 && fault_mode <= 25 && ep == inject_ep) {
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
                int32_t rs[4] = {(N / 5) % N, (N / 5 + 2) % N, (N / 5 + 5) % N, (N / 5 + 8) % N};
                int32_t cs[4] = {(c0 + 0) % K_live, (c0 + 2) % K_live, (c0 + 4) % K_live, (c0 + 6) % K_live};
                for (int32_t k = 0; k < 4; ++k) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rs[k], cs[k],
                             nonzero_mask(0x554433221100FFEEULL ^ (uint64_t)(k + 1)));
                }
            } else if (fault_mode == 6) {
                int32_t ra = (N / 4) % N, rb_i = (ra + 3) % N, rc_i = (ra + 6) % N;
                int32_t ca = (c0 + 0) % K_live, cb_i = (c0 + 1) % K_live, cc_i = (c0 + 2) % K_live;
                int32_t cd_i = (c0 + 4) % K_live, ce_i = (c0 + 6) % K_live;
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
                /* 8-word 4D octagonal kernel: v10.2 FAILS (rank 7/8), v10.3 Step 5b REPAIRS 8/8! */
                static const int32_t dr[8] = {0, 0, 1, 1, 2, 2, 3, 3};
                static const int32_t dc[8] = {1, 2, 0, 3, 0, 3, 1, 2};
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t k = 0; k < 8; ++k) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[k]) % N, (hc0 + dc[k]) % K_live,
                             nonzero_mask(0x8001122334455667ULL ^ ((uint64_t)(k + 1) * 0xBF58476D1CE4E5B9ULL)));
                }
            } else if (fault_mode == 16) {
                /* NEW v10.3: 16-word 4x4 full dense tile burst (rank_GF2=15/16 -> rank_GF256=16/16 -> REPAIRED 16/16!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t dr = 0; dr < 4; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        int32_t idx = dr * 4 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0x9100112233445566ULL ^ ((uint64_t)(idx + 1) * 0x94D049BB133111EBULL)));
                    }
                }
            } else if (fault_mode == 17) {
                /* NEW v10.3: 20-word 4x5 full dense burst (rank_GF2=18/20 -> rank_GF256=20/20 -> REPAIRED 20/20!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t dr = 0; dr < 4; ++dr) {
                    for (int32_t dc = 0; dc < 5; ++dc) {
                        int32_t idx = dr * 5 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xA200112233445566ULL ^ ((uint64_t)(idx + 1) * 0xBF58476D1CE4E5B9ULL)));
                    }
                }
            } else if (fault_mode == 18) {
                /* v10.3 FAIL (5D rank 19/20) -> v10.4 REPAIRED 20/20 (6D Bipartite RS rank 20/20!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        int32_t idx = dr * 4 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xB300112233445566ULL ^ ((uint64_t)(idx + 1) * 0x9E3779B97F4A7C15ULL)));
                    }
                }
            } else if (fault_mode == 19) {
                /* NEW v10.4: 24-word 6x4 full dense burst (5D rank 22/24 FAIL -> 6D Bipartite RS rank 24/24 REPAIRED!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t dr = 0; dr < 6; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        int32_t idx = dr * 4 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xC400112233445566ULL ^ ((uint64_t)(idx + 1) * 0xBF58476D1CE4E5B9ULL)));
                    }
                }
            } else if (fault_mode == 20) {
                /* NEW v10.4 Honest 6D Algebraic Boundary: 24-word 5x5 minus 1 corner (V=24 <= 24, rank_6D=23 < 24 -> REJECTED!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t idx = 0;
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 5; ++dc) {
                        if (dr == 4 && dc == 4) continue;
                        idx++;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xD500112233445566ULL ^ ((uint64_t)idx * 0x94D049BB133111EBULL)));
                    }
                }
            } else if (fault_mode == 21) {
                /* NEW v10.5: 25-word 5x5 full dense burst (v10.4 geom rank 24/25 FAIL -> v10.5 non-geom 25/25 REPAIRED!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 5; ++dc) {
                        int32_t idx = dr * 5 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xE100112233445566ULL ^ ((uint64_t)(idx + 1) * 0x9E3779B97F4A7C15ULL)));
                    }
                }
            } else if (fault_mode == 22) {
                /* NEW v10.5: 30-word 5x6 full dense burst (v10.4 geom rank 28/30 FAIL -> v10.5 non-geom 30/30 REPAIRED!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 6; ++dc) {
                        int32_t idx = dr * 6 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xE200112233445566ULL ^ ((uint64_t)(idx + 1) * 0xBF58476D1CE4E5B9ULL)));
                    }
                }
            } else if (fault_mode == 23) {
                /* NEW v10.5: 30-word 6x5 full dense burst (v10.4 geom rank 28/30 FAIL -> v10.5 non-geom 30/30 REPAIRED!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t dr = 0; dr < 6; ++dr) {
                    for (int32_t dc = 0; dc < 5; ++dc) {
                        int32_t idx = dr * 5 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xE300112233445566ULL ^ ((uint64_t)(idx + 1) * 0x94D049BB133111EBULL)));
                    }
                }
            } else if (fault_mode == 24) {
                /* NEW v10.5: 35-word 5x7 full dense burst (280 bytes! v10.4 FAILS -> v10.5 non-geom 35/35 REPAIRED!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 7; ++dc) {
                        int32_t idx = dr * 7 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xE400112233445566ULL ^ ((uint64_t)(idx + 1) * 0x9E3779B97F4A7C15ULL)));
                    }
                }
            } else if (fault_mode == 25) {
                /* NEW v10.5 Honest Universal 6D Algebraic Ceiling: 36-word 6x6 dense burst (max rank = 35/36 over ANY field -> STRICTLY REJECTED!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t dr = 0; dr < 6; ++dr) {
                    for (int32_t dc = 0; dc < 6; ++dc) {
                        int32_t idx = dr * 6 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (hc0 + dc) % K_live,
                                 nonzero_mask(0xE500112233445566ULL ^ ((uint64_t)(idx + 1) * 0xBF58476D1CE4E5B9ULL)));
                    }
                }
            }
        } else if (fault_mode == 26 && ep >= 7 && ep < 15) {
            /*
             * mixed_6d_nongeom_rs_storm_240w: 8 consecutive epochs (ep=7..14):
             *   k=0,4: 25-word 5x5 dense burst (2 * 25 = 50 words)
             *   k=1,5: 30-word 5x6 dense burst (2 * 30 = 60 words)
             *   k=2,6: 30-word 6x5 dense burst (2 * 30 = 60 words)
             *   k=3,7: 35-word 5x7 dense burst (2 * 35 = 70 words)
             * Total = 240 corrupted words (1,920 bytes) across 8 dense 2D burst events!
             * v10.4 (Geometric 6D RS) FAILS on ALL 8/8 bursts (0/240 repaired); v10.5 REPAIRS 240/240!
             */
            int32_t k = ep - 7;
            int32_t c_base = 0;
            int32_t kind = k & 3;
            int32_t hr0 = (N / 4 + k * 8) % N;
            int32_t H = (kind == 0) ? 5 : ((kind == 1) ? 5 : ((kind == 2) ? 6 : 5));
            int32_t W = (kind == 0) ? 5 : ((kind == 1) ? 6 : ((kind == 2) ? 5 : 7));
            for (int32_t dr = 0; dr < H; ++dr) {
                for (int32_t dc = 0; dc < W; ++dc) {
                    int32_t j = dr * W + dc;
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (c_base + dc) % K_live,
                             nonzero_mask(0xF001000000000000ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(j + 1) * 0x94D049BB133111EBULL)));
                }
            }
        } else if (0) {
            /*
             * mixed_6d_bipartite_rs_storm_136w: 8 consecutive epochs (ep=7..14):
             *   k=0,4: 8-word 4D octagonal kernel (2 * 8 = 16 words)
             *   k=1,5: 16-word 4x4 full dense tile burst (2 * 16 = 32 words)
             *   k=2,6: 20-word 5x4 dense burst (v10.3 FAILS -> v10.4 REPAIRS, 2 * 20 = 40 words)
             *   k=3,7: 24-word 6x4 dense burst (v10.3 FAILS -> v10.4 REPAIRS, 2 * 24 = 48 words)
             * Total = 136 corrupted words across 8 burst events!
             */
            int32_t k = ep - 7;
            int32_t c_base = 0;
            int32_t kind = k & 3;
            int32_t hr0 = (N / 4 + k * 8) % N;
            if (kind == 0) {
                static const int32_t dr[8] = {0, 0, 1, 1, 2, 2, 3, 3};
                static const int32_t dc[8] = {1, 2, 0, 3, 0, 3, 1, 2};
                for (int32_t j = 0; j < 8; ++j) {
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr[j]) % N, (c_base + dc[j]) % K_live,
                             nonzero_mask(0x8801000000000000ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(j + 1) * 0xBF58476D1CE4E5B9ULL)));
                }
            } else if (kind == 1) {
                for (int32_t dr = 0; dr < 4; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        int32_t j = dr * 4 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (c_base + dc) % K_live,
                                 nonzero_mask(0x9902000000000000ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(j + 1) * 0x94D049BB133111EBULL)));
                    }
                }
            } else if (kind == 2) {
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        int32_t j = dr * 4 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (c_base + dc) % K_live,
                                 nonzero_mask(0xAA03000000000000ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(j + 1) * 0x9E3779B97F4A7C15ULL)));
                    }
                }
            } else {
                for (int32_t dr = 0; dr < 6; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        int32_t j = dr * 4 + dc;
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (c_base + dc) % K_live,
                                 nonzero_mask(0xBB04000000000000ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(j + 1) * 0xBF58476D1CE4E5B9ULL)));
                    }
                }
            }
        }

        /* 3. Fused Single-Pass Scrub */
        int32_t do_scrub = 0;
        if (is_dual) {
            if (is_adaptive) {
                do_scrub = (((ep + 1) % cur_iv) == 0 || ep == epochs - 1);
            } else {
                do_scrub = (((ep + 1) % scrub_interval) == 0 || ep == epochs - 1);
            }
        }

        if (do_scrub) {
            scrub_count++;
            int32_t cur_scrub_threads = 1;
            if (auto_omp_v2) {
                cur_scrub_threads = (state_bytes >= OMP_SCRUB_MIN_BYTES && n_rblk >= 8 && cur_iv >= 2) ? eff_threads : 1;
            }
#ifdef __AVX512IFMA__
            if (avx512_ifma_used) {
                aosoa_pass_dual_avx512(
                    aosoa, N, K_live, n_rblk, n_cblk,
                    KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                    KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
                    e_col_vec_all, use_5d_rs ? e_rcol_vec_all : NULL,
                    use_3d_diag ? tl_diag_buf : NULL, use_4d_anti ? tl_anti_buf : NULL,
                    K_pad, K_diag_stride,
                    sc_rp, sc_ta, sc_tb, use_6d_rrow ? sc_rrow : NULL, e_col,
                    use_3d_diag ? e_diag : NULL, use_4d_anti ? e_anti : NULL,
                    use_5d_rs ? e_rcol : NULL,
                    use_ng, use_sliding, cur_scrub_threads
                );
            } else
#endif
            {
                aosoa_pass_dual_scalar(
                    aosoa, N, K_live, n_rblk, n_cblk,
                    KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                    tl_col_buf, use_3d_diag ? tl_diag_buf : NULL,
                    use_4d_anti ? tl_anti_buf : NULL, use_5d_rs ? tl_rcol_buf : NULL,
                    K_pad, K_diag_stride,
                    sc_rp, sc_ta, sc_tb, use_6d_rrow ? sc_rrow : NULL, e_col,
                    use_3d_diag ? e_diag : NULL, use_4d_anti ? e_anti : NULL,
                    use_5d_rs ? e_rcol : NULL,
                    use_ng, cur_scrub_threads
                );
            }
            traffic_bytes += state_bytes + ecc_meta_bytes;

            int32_t bad_r[MAX_BAD];
            int32_t bad_r_cnt = 0;
            int32_t bad_r_overflow = 0;
            int32_t bad_tag_cnt = 0;
            int32_t bad_c[MAX_BAD];
            int32_t bad_c_cnt = 0;
            int32_t bad_c_overflow = 0;

            for (int32_t i = 0; i < N; ++i) {
                uint64_t er = sc_rp[i] ^ row_p[i];
                e_row[i] = er;
                uint64_t err_w = 0ULL;
                if (use_6d_rrow) {
                    err_w = sc_rrow[i] ^ rrow_p[i];
                    e_rrow[i] = err_w;
                }
                int32_t tbad = (sc_ta[i] != row_tag_a[i] || sc_tb[i] != row_tag_b[i]);
                tag_bad_row[i] = (uint8_t)tbad;
                if (tbad) bad_tag_cnt++;
                if (er != 0ULL || (use_6d_rrow && err_w != 0ULL)) {
                    if (bad_r_cnt < MAX_BAD) bad_r[bad_r_cnt++] = i;
                    else bad_r_overflow = 1;
                }
            }
            for (int32_t p = 0; p < K_live; ++p) {
                e_col[p] ^= col_p[p];
                if (use_3d_diag) e_diag[p] ^= diag_p[p];
                if (use_4d_anti) e_anti[p] ^= anti_p[p];
                if (use_5d_rs) e_rcol[p] ^= rcol_p[p];
                if (e_col[p] != 0ULL || (use_5d_rs && e_rcol[p] != 0ULL)) {
                    if (bad_c_cnt < MAX_BAD) bad_c[bad_c_cnt++] = p;
                    else bad_c_overflow = 1;
                }
            }

            int32_t any_diag_err = 0, any_anti_err = 0;
            if (use_3d_diag) {
                for (int32_t d = 0; d < K_live; ++d) { if (e_diag[d] != 0ULL) { any_diag_err = 1; break; } }
            }
            if (use_4d_anti) {
                for (int32_t a = 0; a < K_live; ++a) { if (e_anti[a] != 0ULL) { any_anti_err = 1; break; } }
            }

            int32_t event_this_scrub = 0;
            if (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_tag_cnt > 0 || any_diag_err || any_anti_err) {
                event_this_scrub = 1;
                if (!use_peel) {
                    if (!bad_r_overflow && !bad_c_overflow && bad_r_cnt == 1 && bad_c_cnt == 1 &&
                        e_row[bad_r[0]] == e_col[bad_c[0]] && bad_tag_cnt <= 1) {
                        int32_t r = bad_r[0], c = bad_c[0];
                        uint64_t mask = e_row[r];
                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mask);
                        uint64_t ra = 0ULL, rb_t = 0ULL;
                        aosoa_row_dual_m61_only_scalar(aosoa, n_cblk, r, KL_a, KH_a, Kpad_a[r], KL_b, KH_b, Kpad_b[r], K_live, &ra, &rb_t);
                        if (ra == row_tag_a[r] && rb_t == row_tag_b[r]) {
                            faults_repaired++;
                            burst_events_repaired++;
                        } else {
                            write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv);
                            uncorrectable_detected++;
                        }
                    } else {
                        uncorrectable_detected++;
                    }
                } else if (!bad_r_overflow && !bad_c_overflow && bad_r_cnt > 0 && bad_c_cnt > 0) {
                    UndoEntry undo_log[MAX_UNDO];
                    int32_t undo_cnt = 0;
                    int32_t active_r[MAX_BAD], active_c[MAX_BAD];
                    int32_t rem_r = bad_r_cnt, rem_c = bad_c_cnt;
                    int32_t used_gf2_this_scrub = 0;
                    int32_t used_gf256_this_scrub = 0;
                    for (int32_t k = 0; k < rem_r; ++k) active_r[k] = bad_r[k];
                    for (int32_t k = 0; k < rem_c; ++k) active_c[k] = bad_c[k];

                    /* Helper macro to apply a single-cell repair and update all active syndromes */
                    #define APPLY_CELL_REPAIR(R_IDX, C_IDX, MASK_VAL) do { \
                        uint64_t _m = (MASK_VAL); \
                        uint64_t _old = read_word(state, aosoa, use_aosoa, K_live, n_cblk, (R_IDX), (C_IDX)); \
                        undo_log[undo_cnt].r = (R_IDX); \
                        undo_log[undo_cnt].c = (C_IDX); \
                        undo_log[undo_cnt].old_val = _old; \
                        undo_cnt++; \
                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, (R_IDX), (C_IDX), _old ^ _m); \
                        e_row[(R_IDX)] ^= _m; \
                        e_col[(C_IDX)] ^= _m; \
                        if (use_3d_diag) e_diag[((R_IDX) + (C_IDX)) % K_live] ^= _m; \
                        if (use_4d_anti) e_anti[anti_idx((R_IDX), (C_IDX), K_live)] ^= _m; \
                        if (use_5d_rs) e_rcol[(C_IDX)] ^= gf256_mul_u64(_m, row_weight_gf256((R_IDX), use_ng)); \
                        if (use_6d_rrow) e_rrow[(R_IDX)] ^= gf256_mul_u64(_m, col_weight_gf256((C_IDX), use_ng)); \
                    } while (0)

                    for (int32_t iter = 0; iter < MAX_UNDO && (rem_r > 0 || rem_c > 0); ++iter) {
                        int32_t progress = 0;

                        /* Step 1a: Multi-Axis Unique Syndrome Match */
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
                                if (use_3d_diag && e_diag[(r + c) % K_live] != mr) continue;
                                if (use_4d_anti && e_anti[anti_idx(r, c, K_live)] != mr) continue;
                                APPLY_CELL_REPAIR(r, c, mr);
                                if (e_row[r] == 0ULL && (!use_6d_rrow || e_rrow[r] == 0ULL)) active_r[ri] = active_r[--rem_r];
                                if (e_col[c] == 0ULL && (!use_5d_rs || e_rcol[c] == 0ULL)) {
                                    active_c[match_ci] = active_c[--rem_c];
                                }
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
                                xsum ^= e_col[active_c[ci]];
                                if (is_already_peeled(undo_log, undo_cnt, r, active_c[ci])) any_peeled = 1;
                            }
                            if (!any_peeled && xsum == e_row[r] && undo_cnt + rem_c <= MAX_UNDO) {
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    int32_t c = active_c[ci];
                                    APPLY_CELL_REPAIR(r, c, e_col[c]);
                                }
                                rem_r = 0; rem_c = 0; progress = 1; break;
                            }
                        }

                        /* Step 3: Vertical Single-Column Burst Collapse */
                        if (rem_c == 1 && rem_r >= 1) {
                            int32_t c = active_c[0];
                            uint64_t xsum = 0ULL;
                            int32_t any_peeled = 0;
                            for (int32_t ri = 0; ri < rem_r; ++ri) {
                                xsum ^= e_row[active_r[ri]];
                                if (is_already_peeled(undo_log, undo_cnt, active_r[ri], c)) any_peeled = 1;
                            }
                            if (!any_peeled && xsum == e_col[c] && undo_cnt + rem_r <= MAX_UNDO) {
                                for (int32_t ri = 0; ri < rem_r; ++ri) {
                                    int32_t r = active_r[ri];
                                    APPLY_CELL_REPAIR(r, c, e_row[r]);
                                }
                                rem_r = 0; rem_c = 0; progress = 1; break;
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
                                        for (int32_t ci2 = 0; ci2 < rem_c && d_cnt <= 1; ++ci2) {
                                            if ((active_r[ri2] + active_c[ci2]) % K_live == d &&
                                                !is_already_peeled(undo_log, undo_cnt, active_r[ri2], active_c[ci2])) d_cnt++;
                                        }
                                    }
                                    if (d_cnt == 1) {
                                        APPLY_CELL_REPAIR(r, c, md);
                                        if (e_row[r] == 0ULL && (!use_6d_rrow || e_rrow[r] == 0ULL)) active_r[ri] = active_r[--rem_r];
                                        if (e_col[c] == 0ULL && (!use_5d_rs || e_rcol[c] == 0ULL)) active_c[ci] = active_c[--rem_c];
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
                                    int32_t a = anti_idx(r, c, K_live);
                                    uint64_t ma = e_anti[a];
                                    if (ma == 0ULL) continue;
                                    int32_t a_cnt = 0;
                                    for (int32_t ri2 = 0; ri2 < rem_r && a_cnt <= 1; ++ri2) {
                                        for (int32_t ci2 = 0; ci2 < rem_c && a_cnt <= 1; ++ci2) {
                                            if (anti_idx(active_r[ri2], active_c[ci2], K_live) == a &&
                                                !is_already_peeled(undo_log, undo_cnt, active_r[ri2], active_c[ci2])) a_cnt++;
                                        }
                                    }
                                    if (a_cnt == 1) {
                                        APPLY_CELL_REPAIR(r, c, ma);
                                        if (e_row[r] == 0ULL && (!use_6d_rrow || e_rrow[r] == 0ULL)) active_r[ri] = active_r[--rem_r];
                                        if (e_col[c] == 0ULL && (!use_5d_rs || e_rcol[c] == 0ULL)) active_c[ci] = active_c[--rem_c];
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
                                for (int32_t ri2 = 0; ri2 < rem_r; ++ri2) if (e_row[active_r[ri2]] == mr) cnt_r++;
                                if (cnt_r != 1) continue;
                                int32_t cnt_c = 0, match_ci = -1;
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    if (e_col[active_c[ci]] == mr) { cnt_c++; match_ci = ci; }
                                }
                                if (cnt_c == 1 && undo_cnt < MAX_UNDO) {
                                    int32_t c = active_c[match_ci];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    APPLY_CELL_REPAIR(r, c, mr);
                                    if (e_row[r] == 0ULL && (!use_6d_rrow || e_rrow[r] == 0ULL)) active_r[ri] = active_r[--rem_r];
                                    if (e_col[c] == 0ULL && (!use_5d_rs || e_rcol[c] == 0ULL)) active_c[match_ci] = active_c[--rem_c];
                                    progress = 1;
                                    break;
                                }
                            }
                        }
                        if (!progress) break;
                    }

                    /* Step 5a (GF(2)) & Step 5b (NEW v10.3 Unified GF(2^8) RS Solver!) */
                    if (use_4d_anti && rem_r > 0 && rem_c > 0) {
                        int32_t cand_r[MAX_SOLVE_VARS], cand_c[MAX_SOLVE_VARS];
                        int32_t V = 0, too_many = 0;
                        for (int32_t ri = 0; ri < rem_r && !too_many; ++ri) {
                            int32_t r = active_r[ri];
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                int32_t c = active_c[ci];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                if (e_diag[(r + c) % K_live] != 0ULL && e_anti[anti_idx(r, c, K_live)] != 0ULL) {
                                    if (V < MAX_SOLVE_VARS) { cand_r[V] = r; cand_c[V] = c; V++; }
                                    else { too_many = 1; break; }
                                }
                            }
                        }

                        if (!too_many && V >= 1 && V <= MAX_SOLVE_VARS) {
                            /* Collect unique active diags & antis among candidates */
                            int32_t uniq_d[MAX_SOLVE_VARS], n_ud = 0;
                            int32_t uniq_a[MAX_SOLVE_VARS], n_ua = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t d = (cand_r[j] + cand_c[j]) % K_live;
                                int32_t seen = 0;
                                for (int32_t u = 0; u < n_ud; ++u) if (uniq_d[u] == d) { seen = 1; break; }
                                if (!seen) uniq_d[n_ud++] = d;
                                int32_t a = anti_idx(cand_r[j], cand_c[j], K_live);
                                seen = 0;
                                for (int32_t u = 0; u < n_ua; ++u) if (uniq_a[u] == a) { seen = 1; break; }
                                if (!seen) uniq_a[n_ua++] = a;
                            }

                            /* Step 5a: Fast 64-Bit-Parallel GF(2) Gauss-Jordan */
                            uint64_t row_mask[MAX_SOLVE_EQ];
                            uint64_t rhs[MAX_SOLVE_EQ];
                            int32_t n_eq = 0;
                            for (int32_t ri = 0; ri < rem_r && n_eq < MAX_SOLVE_EQ; ++ri) {
                                uint64_t m = 0ULL;
                                for (int32_t j = 0; j < V; ++j) if (cand_r[j] == active_r[ri]) m |= (1ULL << j);
                                row_mask[n_eq] = m; rhs[n_eq] = e_row[active_r[ri]]; n_eq++;
                            }
                            for (int32_t ci = 0; ci < rem_c && n_eq < MAX_SOLVE_EQ; ++ci) {
                                uint64_t m = 0ULL;
                                for (int32_t j = 0; j < V; ++j) if (cand_c[j] == active_c[ci]) m |= (1ULL << j);
                                row_mask[n_eq] = m; rhs[n_eq] = e_col[active_c[ci]]; n_eq++;
                            }
                            for (int32_t u = 0; u < n_ud && n_eq < MAX_SOLVE_EQ; ++u) {
                                uint64_t m = 0ULL;
                                for (int32_t j = 0; j < V; ++j) if ((cand_r[j] + cand_c[j]) % K_live == uniq_d[u]) m |= (1ULL << j);
                                row_mask[n_eq] = m; rhs[n_eq] = e_diag[uniq_d[u]]; n_eq++;
                            }
                            for (int32_t u = 0; u < n_ua && n_eq < MAX_SOLVE_EQ; ++u) {
                                uint64_t m = 0ULL;
                                for (int32_t j = 0; j < V; ++j) if (anti_idx(cand_r[j], cand_c[j], K_live) == uniq_a[u]) m |= (1ULL << j);
                                row_mask[n_eq] = m; rhs[n_eq] = e_anti[uniq_a[u]]; n_eq++;
                            }

                            int32_t rank = 0;
                            for (int32_t col = 0; col < V; ++col) {
                                uint64_t bit = 1ULL << col;
                                int32_t piv = -1;
                                for (int32_t e = rank; e < n_eq; ++e) if (row_mask[e] & bit) { piv = e; break; }
                                if (piv < 0) continue;
                                if (piv != rank) {
                                    uint64_t tm = row_mask[rank]; row_mask[rank] = row_mask[piv]; row_mask[piv] = tm;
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

                            int32_t solved = 0;
                            if (rank == V) {
                                int32_t consistent = 1;
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (row_mask[e] != 0ULL || rhs[e] != 0ULL) { consistent = 0; break; }
                                }
                                if (consistent) {
                                    int32_t nz = 0;
                                    for (int32_t j = 0; j < V; ++j) if (rhs[j] != 0ULL) nz++;
                                    if (nz > 0 && undo_cnt + nz <= MAX_UNDO) {
                                        for (int32_t j = 0; j < V; ++j) {
                                            if (rhs[j] != 0ULL) APPLY_CELL_REPAIR(cand_r[j], cand_c[j], rhs[j]);
                                        }
                                        used_gf2_this_scrub = 1;
                                        solved = 1;
                                    }
                                }
                            }

                            /* Step 5b (NEW v10.3): Unified Byte-Parallel GF(2^8) Gauss-Jordan Solver */
                            if (!solved && use_5d_rs) {
                                uint8_t A[MAX_SOLVE_EQ][MAX_SOLVE_VARS];
                                uint64_t rhs256[MAX_SOLVE_EQ];
                                int32_t neq256 = 0;

                                /* 4D XOR equations (embedded in GF(2) subset GF(2^8)) */
                                for (int32_t ri = 0; ri < rem_r && neq256 < MAX_SOLVE_EQ; ++ri) {
                                    for (int32_t j = 0; j < V; ++j) A[neq256][j] = (cand_r[j] == active_r[ri]) ? 1U : 0U;
                                    rhs256[neq256] = e_row[active_r[ri]];
                                    neq256++;
                                }
                                for (int32_t ci = 0; ci < rem_c && neq256 < MAX_SOLVE_EQ; ++ci) {
                                    for (int32_t j = 0; j < V; ++j) A[neq256][j] = (cand_c[j] == active_c[ci]) ? 1U : 0U;
                                    rhs256[neq256] = e_col[active_c[ci]];
                                    neq256++;
                                }
                                for (int32_t u = 0; u < n_ud && neq256 < MAX_SOLVE_EQ; ++u) {
                                    for (int32_t j = 0; j < V; ++j) A[neq256][j] = ((cand_r[j] + cand_c[j]) % K_live == uniq_d[u]) ? 1U : 0U;
                                    rhs256[neq256] = e_diag[uniq_d[u]];
                                    neq256++;
                                }
                                for (int32_t u = 0; u < n_ua && neq256 < MAX_SOLVE_EQ; ++u) {
                                    for (int32_t j = 0; j < V; ++j) A[neq256][j] = (anti_idx(cand_r[j], cand_c[j], K_live) == uniq_a[u]) ? 1U : 0U;
                                    rhs256[neq256] = e_anti[uniq_a[u]];
                                    neq256++;
                                }
                                /* 5th-Axis Weighted GF(2^8) Reed-Solomon Column Equations */
                                for (int32_t ci = 0; ci < rem_c && neq256 < MAX_SOLVE_EQ; ++ci) {
                                    int32_t cc = active_c[ci];
                                    for (int32_t j = 0; j < V; ++j) {
                                        A[neq256][j] = (cand_c[j] == cc) ? row_weight_gf256(cand_r[j], use_ng) : 0U;
                                    }
                                    rhs256[neq256] = e_rcol[cc];
                                    neq256++;
                                }
                                /* 6th-Axis Weighted GF(2^8) Reed-Solomon Row Equations (NEW v10.4!) */
                                if (use_6d_rrow) {
                                    for (int32_t ri = 0; ri < rem_r && neq256 < MAX_SOLVE_EQ; ++ri) {
                                        int32_t rr = active_r[ri];
                                        for (int32_t j = 0; j < V; ++j) {
                                            A[neq256][j] = (cand_r[j] == rr) ? col_weight_gf256(cand_c[j], use_ng) : 0U;
                                        }
                                        rhs256[neq256] = e_rrow[rr];
                                        neq256++;
                                    }
                                }

                                int32_t rank256 = 0;
                                for (int32_t col = 0; col < V; ++col) {
                                    int32_t piv = -1;
                                    for (int32_t e = rank256; e < neq256; ++e) {
                                        if (A[e][col] != 0U) { piv = e; break; }
                                    }
                                    if (piv < 0) continue;
                                    if (piv != rank256) {
                                        for (int32_t j = col; j < V; ++j) {
                                            uint8_t ta = A[rank256][j]; A[rank256][j] = A[piv][j]; A[piv][j] = ta;
                                        }
                                        uint64_t tr = rhs256[rank256]; rhs256[rank256] = rhs256[piv]; rhs256[piv] = tr;
                                    }
                                    uint8_t inv_p = gf256_inv(A[rank256][col]);
                                    if (inv_p != 1U) {
                                        for (int32_t j = col; j < V; ++j) {
                                            A[rank256][j] = gf256_mul(A[rank256][j], inv_p);
                                        }
                                        rhs256[rank256] = gf256_mul_u64(rhs256[rank256], inv_p);
                                    }
                                    for (int32_t e = 0; e < neq256; ++e) {
                                        if (e != rank256 && A[e][col] != 0U) {
                                            uint8_t f = A[e][col];
                                            for (int32_t j = col; j < V; ++j) {
                                                A[e][j] ^= gf256_mul(f, A[rank256][j]);
                                            }
                                            rhs256[e] ^= gf256_mul_u64(rhs256[rank256], f);
                                        }
                                    }
                                    rank256++;
                                }

                                /* Strict full-column-rank + zero-residual check (0 guessing on rank-deficient kernels!) */
                                int32_t ok256 = (rank256 == V);
                                if (ok256) {
                                    for (int32_t e = rank256; e < neq256; ++e) {
                                        if (rhs256[e] != 0ULL) { ok256 = 0; break; }
                                    }
                                }
                                if (ok256) {
                                    int32_t nz = 0;
                                    for (int32_t j = 0; j < V; ++j) if (rhs256[j] != 0ULL) nz++;
                                    if (nz > 0 && undo_cnt + nz <= MAX_UNDO) {
                                        for (int32_t j = 0; j < V; ++j) {
                                            if (rhs256[j] != 0ULL) APPLY_CELL_REPAIR(cand_r[j], cand_c[j], rhs256[j]);
                                        }
                                        used_gf256_this_scrub = 1;
                                        solved = 1;
                                    }
                                }
                            }

                            if (solved) {
                                int32_t nr = 0;
                                for (int32_t ri = 0; ri < rem_r; ++ri) { int32_t rr = active_r[ri]; if (e_row[rr] != 0ULL || (use_6d_rrow && e_rrow[rr] != 0ULL)) active_r[nr++] = rr; }
                                rem_r = nr;
                                int32_t nc = 0;
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    int32_t c = active_c[ci];
                                    if (e_col[c] != 0ULL || (use_5d_rs && e_rcol[c] != 0ULL)) active_c[nc++] = c;
                                }
                                rem_c = nc;
                            }
                        }
                    }

                    #undef APPLY_CELL_REPAIR

                    /* Verify all 5 axes syndromes are strictly zero */
                    int32_t diag_all_zero = 1, anti_all_zero = 1, rcol_all_zero = 1, rrow_all_zero = 1;
                    if (use_3d_diag) { for (int32_t d = 0; d < K_live; ++d) if (e_diag[d] != 0ULL) { diag_all_zero = 0; break; } }
                    if (use_4d_anti) { for (int32_t a = 0; a < K_live; ++a) if (e_anti[a] != 0ULL) { anti_all_zero = 0; break; } }
                    if (use_5d_rs)   { for (int32_t p = 0; p < K_live; ++p) if (e_rcol[p] != 0ULL) { rcol_all_zero = 0; break; } }
                    if (use_6d_rrow) { for (int32_t i = 0; i < N; ++i) if (e_rrow[i] != 0ULL) { rrow_all_zero = 0; break; } }

                    /* 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate */
                    int32_t committed = 0;
                    if (rem_r == 0 && rem_c == 0 && diag_all_zero && anti_all_zero && rcol_all_zero && rrow_all_zero && undo_cnt > 0) {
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
                            write_word(state, aosoa, use_aosoa, K_live, n_cblk, undo_log[u].r, undo_log[u].c, undo_log[u].old_val);
                        }
                        uncorrectable_detected++;
                    }
                } else {
                    uncorrectable_detected++;
                }
            }

            if (is_adaptive) {
                if (event_this_scrub) { cur_iv = 1; clean_streak = 0; }
                else if (cur_iv == 1) { if (++clean_streak >= 8) { cur_iv = 8; clean_streak = 0; } }
            }
        }
    }

    double t1 = now_us();

    uint64_t digest = 0x123456789ABCDEF0ULL;
    for (int32_t i = 0; i < N; ++i) {
        for (int32_t p = 0; p < K_live; ++p) {
            uint64_t v = read_word(state, aosoa, use_aosoa, K_live, n_cblk, i, p);
            digest = splitmix64(digest ^ v);
        }
    }

    out->elapsed_us = t1 - t0;
    out->output_digest = digest;
    out->ecc_meta_bytes = ecc_meta_bytes;
    out->traffic_bytes = traffic_bytes;
    out->faults_repaired = faults_repaired;
    out->burst_events_repaired = burst_events_repaired;
    out->uncorrectable_detected = uncorrectable_detected;
    out->gf2_solves = gf2_solves;
    out->gf256_solves = gf256_solves;
    out->scrub_count = scrub_count;
    out->rekey_count = rekey_count;
    out->avx512_ifma_used = avx512_ifma_used;
    out->gfni_used = gfni_used;
    out->sliding_tile_used = sliding_tile_used;
    out->aosoa_used = use_aosoa;
    out->rekey_used = use_rekey;
    out->peel_used = use_peel;
    out->diag_3d_used = use_3d_diag;
    out->anti_4d_used = use_4d_anti;
    out->rs_5d_used = use_5d_rs;
    out->rs_6d_rrow_used = use_6d_rrow;
    out->nongeom_6d_used = use_ng;
    out->auto_omp_v2_used = auto_omp_v2;
    out->threads_used = threads_used;
    out->auth_bits = is_dual ? 122 : 0;

    free(state); free(aosoa);
    free(row_p); free(row_tag_a); free(row_tag_b); free(col_p); free(diag_p); free(anti_p); free(rcol_p); free(rrow_p);
    free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
    free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
    free(sc_rp); free(sc_ta); free(sc_tb); free(e_row); free(e_col); free(e_diag); free(e_anti); free(e_rcol); free(sc_rrow); free(e_rrow);
    free(tag_bad_row); free(stale_row);
    free(tl_col_buf); free(tl_rcol_buf); free(tl_diag_buf); free(tl_anti_buf);
    free(tl_dirty_acc); free(tl_rcol_dirty_acc);
#ifdef __AVX512IFMA__
    free(e_col_vec_all); free(e_rcol_vec_all);
#endif
    return 0;
}
