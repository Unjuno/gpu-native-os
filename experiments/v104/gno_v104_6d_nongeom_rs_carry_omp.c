#include "gno_v104_common.h"
#include "gno_v104_avx512.h"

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
int gno_v104_run_6d_nongeom_rs(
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
    GF256NonGeom6DResult *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0 || scrub_interval <= 0) return -1;
    if (tier < 0 || tier > 10 || fault_mode < 0 || fault_mode > 23) return -1;
    gf256_init_tables();
    if (!X_init || !out) return -1;

    const int32_t is_dual = (tier >= 1);
    const int32_t use_aosoa = (tier >= 1);
    const int32_t want_ifma = (tier != 0 && tier != 6);
    const int32_t use_rekey = (tier >= 1);
    const int32_t use_peel = (tier >= 2);
    const int32_t use_3d_diag = (tier >= 3);
    const int32_t use_4d_anti = (tier >= 4);
    const int32_t use_5d_rs = (tier >= 5);
    const int32_t use_6d_col_rs = (tier >= 6);
    const int32_t geom_ablation = (tier == 10);
    const int32_t use_carry_skew = (tier >= 5 && tier != 6);
    (void)use_carry_skew;
    const int32_t auto_omp_v2 = (tier == 8 || tier == 9);
    const int32_t is_adaptive = (tier == 9);

    const int32_t N_pad = ((N + 7) / 8) * 8;
    const int32_t K_pad = ((K_live + 7) / 8) * 8;
    const int32_t K_diag_stride = ((2 * K_live + 16 + 7) / 8) * 8;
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
    uint64_t * restrict rs_row_q = use_5d_rs ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict e_rs_row = use_5d_rs ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict scrub_rs_row = use_5d_rs ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint8_t * restrict alpha_col = use_5d_rs ? (uint8_t *)aligned_alloc(64, round_up_64((size_t)K_pad)) : NULL;
    uint64_t * restrict rs_col_q = use_6d_col_rs ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict e_rs_col = use_6d_col_rs ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict scrub_rs_col = use_6d_col_rs ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint8_t * restrict beta_row = use_6d_col_rs ? (uint8_t *)aligned_alloc(64, round_up_64((size_t)N_pad)) : NULL;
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
    uint64_t * restrict tl_dirty_q_acc = (use_aosoa && use_6d_col_rs && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, (size_t)max_req_threads * (size_t)dirty_stride * sizeof(uint64_t))
        : NULL;
    uint64_t * restrict tl_col_xor_scalar = (use_aosoa && max_req_threads > 1)
        ? (uint64_t *)aligned_alloc(64, (size_t)max_req_threads * (size_t)K_pad * sizeof(uint64_t))
        : NULL;
    uint64_t * restrict tl_rs_col_scalar = (use_aosoa && use_6d_col_rs && max_req_threads > 1)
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
    __m512i * restrict e_col_q_vec_all = (use_aosoa && want_ifma && use_6d_col_rs)
        ? (__m512i *)aligned_alloc(64, (size_t)max_req_threads * (size_t)K_pad * sizeof(__m512i))
        : NULL;
#else
    void *e_col_vec_all = NULL;
    void *e_col_q_vec_all = NULL;
#endif

    if ((!use_aosoa && !state) || (use_aosoa && !aosoa) ||
        !row_p || !row_tag_a || (is_dual && !row_tag_b) || !col_p ||
        (use_3d_diag && (!diag_p || !e_diag)) ||
        (use_4d_anti && (!anti_p || !e_anti)) ||
        (use_5d_rs && (!rs_row_q || !e_rs_row || !scrub_rs_row || !alpha_col)) ||
        (use_6d_col_rs && (!rs_col_q || !e_rs_col || !scrub_rs_col || !beta_row)) ||
        (use_aosoa && use_6d_col_rs && max_req_threads > 1 && (!tl_dirty_q_acc || !tl_rs_col_scalar)) ||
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
        || (use_aosoa && want_ifma && (!e_col_vec_all || (use_6d_col_rs && !e_col_q_vec_all)))
#endif
    ) {
        free(state); free(aosoa); free(row_p); free(rs_row_q); free(e_rs_row); free(scrub_rs_row); free(alpha_col); free(rs_col_q); free(e_rs_col); free(scrub_rs_col); free(beta_row); free(tl_dirty_q_acc); free(tl_rs_col_scalar); free(row_tag_a); free(row_tag_b);
        free(col_p); free(diag_p); free(anti_p); free(e_row); free(e_col);
        free(e_diag); free(e_anti); free(tag_bad_row);
        free(scrub_rp); free(scrub_tag_a); free(scrub_tag_b); free(W);
        free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
        free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
        free(stale_row); free(tl_dirty_acc); free(tl_col_xor_scalar);
        free(tl_diag_xor_buf); free(tl_anti_xor_buf);
        free(e_col_vec_all); free(e_col_q_vec_all);
        return -2;
    }

    memset(row_p, 0, n_bytes_alloc);
    if (use_5d_rs) {
        memset(rs_row_q, 0, n_bytes_alloc);
        memset(e_rs_row, 0, n_bytes_alloc);
        memset(scrub_rs_row, 0, n_bytes_alloc);
        memset(alpha_col, 0, round_up_64((size_t)K_pad));
        for (int32_t p = 0; p < K_live; ++p) alpha_col[p] = gf256_alpha(p);
    }
    if (use_6d_col_rs) {
        memset(rs_col_q, 0, k_bytes_alloc);
        memset(e_rs_col, 0, k_bytes_alloc);
        memset(scrub_rs_col, 0, k_bytes_alloc);
        for (int32_t i = 0; i < N; ++i) beta_row[i] = gf256_beta(i, geom_ablation);
    }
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
    } else if (!use_5d_rs) {
        ecc_meta_bytes = (uint64_t)(3 * N + 3 * K_live) * 8ULL;
    } else if (!use_6d_col_rs) {
        ecc_meta_bytes = (uint64_t)(4 * N + 3 * K_live) * 8ULL;
    } else {
        ecc_meta_bytes = (uint64_t)(4 * N + 4 * K_live) * 8ULL;
    }

    uint64_t traffic_bytes = 0ULL;
    int32_t faults_repaired = 0;
    int32_t burst_events_repaired = 0;
    int32_t uncorrectable_detected = 0;
    int32_t gf2_solves = 0;
    int32_t rs_deg2_peels = 0;
    int32_t rs_col_deg2_peels = 0;
    int32_t gf256_solves = 0;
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
    } else if (tier == 6) {
        aosoa_pass_dual_scalar(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b, alpha_col, beta_row,
            row_p, rs_row_q, row_tag_a, row_tag_b, col_p, rs_col_q, diag_p, anti_p,
            tl_col_xor_scalar, tl_rs_col_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
            K_pad, K_diag_stride, 1
        );
    } else {
#ifdef __AVX512IFMA__
        aosoa_pass_dual_avx512(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
            KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b, alpha_col, beta_row,
            e_col_vec_all, e_col_q_vec_all, tl_diag_xor_buf, tl_anti_xor_buf,
            K_pad, K_diag_stride,
            row_p, rs_row_q, row_tag_a, row_tag_b, col_p, rs_col_q, diag_p, anti_p,
            use_carry_skew, init_scrub_threads
        );
#else
        aosoa_pass_dual_scalar(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b, alpha_col, beta_row,
            row_p, rs_row_q, row_tag_a, row_tag_b, col_p, rs_col_q, diag_p, anti_p,
            tl_col_xor_scalar, tl_rs_col_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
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
    uint64_t stale_rs_q = 0ULL;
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
        } else if (tier == 6) {
            epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
            rekey_count++;
            traffic_bytes += (uint64_t)N * 32ULL;
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                uint64_t col_q_acc = 0ULL;
                uint64_t col_acc = dirty_col_update_aosoa_scalar(
                    aosoa, row_p, rs_row_q, row_tag_a, row_tag_b, diag_p, anti_p,
                    use_5d_rs ? alpha_col[p] : 0U,
                    beta_row, use_6d_col_rs ? &col_q_acc : NULL,
                    N, K_live, n_rblk, n_cblk, p, base,
                    KL_a[p], KH_a[p], KL_b[p], KH_b[p]
                );
                col_p[p] ^= col_acc;
                if (use_6d_col_rs) rs_col_q[p] ^= col_q_acc;
                traffic_bytes += (uint64_t)N * 16ULL;
            }
        } else {
#ifdef __AVX512IFMA__
            epoch_rekey_and_dirty_aosoa_avx512(
                aosoa, row_p, rs_row_q, row_tag_a, row_tag_b, Kpad_a, Kpad_b,
                col_p, rs_col_q, diag_p, anti_p, alpha_col, beta_row, KL_a, KH_a, KL_b, KH_b,
                N, K_live, n_rblk, n_cblk, ep, dirty_per_epoch, k1_a, k1_b,
                tl_dirty_acc, tl_dirty_q_acc, tl_diag_xor_buf, tl_anti_xor_buf, K_diag_stride, dirty_threads
            );
#else
            epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                uint64_t col_q_acc = 0ULL;
                uint64_t col_acc = dirty_col_update_aosoa_scalar(
                    aosoa, row_p, rs_row_q, row_tag_a, row_tag_b, diag_p, anti_p,
                    use_5d_rs ? alpha_col[p] : 0U,
                    beta_row, use_6d_col_rs ? &col_q_acc : NULL,
                    N, K_live, n_rblk, n_cblk, p, base,
                    KL_a[p], KH_a[p], KL_b[p], KH_b[p]
                );
                col_p[p] ^= col_acc;
                if (use_6d_col_rs) rs_col_q[p] ^= col_q_acc;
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
                if (use_5d_rs) stale_rs_q = rs_row_q[r1];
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
                if (use_5d_rs) rs_row_q[r1] = stale_rs_q;
                row_tag_a[r1] = stale_tag_a;
                if (is_dual) row_tag_b[r1] = stale_tag_b;
            }
        } else if (fault_mode >= 1 && fault_mode <= 22 && ep == inject_ep) {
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
            } else if (fault_mode == 16) {
                static const int32_t dr[15] = {0,0,0, 1,1,1, 2,2,2, 3,3,3, 4,4,4};
                static const int32_t dc[15] = {1,2,3, 0,2,4, 0,3,4, 0,2,4, 1,2,3};
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t k = 0; k < 15; ++k) {
                    int32_t rr = (hr0 + dr[k]) % N;
                    int32_t cc = (hc0 + dc[k]) % K_live;
                    uint64_t m = nonzero_mask(0x9001122334455667ULL ^ ((uint64_t)(k + 1) * 0x94D049BB133111EBULL));
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, m);
                }
            } else if (fault_mode == 17) {
                static const int32_t dr[21] = {
                    0,0,0, 1,1,1,1,1, 2,2,2,2,2, 3,3,3,3,3, 4,4,4
                };
                static const int32_t dc[21] = {
                    1,2,3, 0,1,2,3,4, 0,1,2,3,4, 0,1,2,3,4, 1,2,3
                };
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t k = 0; k < 21; ++k) {
                    int32_t rr = (hr0 + dr[k]) % N;
                    int32_t cc = (hc0 + dc[k]) % K_live;
                    uint64_t m = nonzero_mask(0xA001122334455667ULL ^ ((uint64_t)(k + 1) * 0xBF58476D1CE4E5B9ULL));
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, m);
                }
            } else if (fault_mode == 18) {
                /* Mode 18: 20-word 5x4 solid rectangle (v10.3 FAILS 0/20 -> v10.4 REPAIRS 20/20) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t idx = 0;
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        int32_t rr = (hr0 + dr) % N;
                        int32_t cc = (hc0 + dc) % K_live;
                        uint64_t mk = nonzero_mask(0x1818181800000000ULL ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL));
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, mk);
                        idx++;
                    }
                }
            } else if (fault_mode == 19) {
                /* Mode 19: 24-word 6x4 solid rectangle (v10.3 FAILS 0/24 -> v10.4 REPAIRS 24/24) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t idx = 0;
                for (int32_t dr = 0; dr < 6; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        int32_t rr = (hr0 + dr) % N;
                        int32_t cc = (hc0 + dc) % K_live;
                        uint64_t mk = nonzero_mask(0x1919191900000000ULL ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL));
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, mk);
                        idx++;
                    }
                }
            } else if (fault_mode == 20) {
                /* Mode 20: 24-word 5x5 minus 1 corner intra-tile (v10.3 AND geom 6D RS FAIL -> v10.4 Non-Geom REPAIRS 24/24!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t idx = 0;
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 5; ++dc) {
                        if (dr == 4 && dc == 4) continue;
                        int32_t rr = (hr0 + dr) % N;
                        int32_t cc = (hc0 + dc) % K_live;
                        uint64_t mk = nonzero_mask(0x2020202000000000ULL ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL));
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, mk);
                        idx++;
                    }
                }
            } else if (fault_mode == 21) {
                /* Mode 21: 25-word SOLID 5x5 tile = 200 contiguous bytes!
                 * v10.3 FAILS (rank 23/25), geom 6D RS FAILS (rank 24/25) ->
                 * v10.4 Non-Geometric Bijective 6D RS REPAIRS 25/25! */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t idx = 0;
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 5; ++dc) {
                        int32_t rr = (hr0 + dr) % N;
                        int32_t cc = (hc0 + dc) % K_live;
                        uint64_t mk = nonzero_mask(0x2121212100000000ULL ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL));
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, mk);
                        idx++;
                    }
                }
            } else if (fault_mode == 22) {
                /* Mode 22: 30-word 6x5 solid rectangle (rank=29<30, V=30>28 -> strictly rejected, 0 silent!) */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t idx = 0;
                for (int32_t dr = 0; dr < 6; ++dr) {
                    for (int32_t dc = 0; dc < 5; ++dc) {
                        int32_t rr = (hr0 + dr) % N;
                        int32_t cc = (hc0 + dc) % K_live;
                        uint64_t mk = nonzero_mask(0x2222222200000000ULL ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL));
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, mk);
                        idx++;
                    }
                }
            }
        } else if (fault_mode == 23 && ep >= 7 && ep < 15) {
            /* Mode 23: mixed_6d_solid5x5_storm across 8 epochs (188 words total:
             * 2x 21w Mode 17 + 2x 24w Mode 20 + 2x 25w Mode 21 + 2x 24w Mode 19 = 188w). */
            int32_t k = ep - 7;
            int32_t c_base = (k * 9) % ((K_live > 10) ? (K_live - 10) : 1);
            int32_t hr0 = (N / 4 + k * 7) % N;
            int32_t phase = k & 3;
            int32_t idx = 0;
            if (phase == 0) {
                static const int32_t dr21[21] = {0,0,0, 1,1,1,1,1, 2,2,2,2,2, 3,3,3,3,3, 4,4,4};
                static const int32_t dc21[21] = {1,2,3, 0,1,2,3,4, 0,1,2,3,4, 0,1,2,3,4, 1,2,3};
                for (int32_t j = 0; j < 21; ++j) {
                    uint64_t mk = nonzero_mask(0xA700000000000000ULL ^ ((uint64_t)(k * 31 + j) * 0x9E3779B97F4A7C15ULL));
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr21[j]) % N, (c_base + dc21[j]) % K_live, mk);
                }
            } else if (phase == 1) {
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 5; ++dc) {
                        if (dr == 4 && dc == 4) continue;
                        uint64_t mk = nonzero_mask(0xB700000000000000ULL ^ ((uint64_t)(k * 31 + idx) * 0x9E3779B97F4A7C15ULL));
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (c_base + dc) % K_live, mk);
                        idx++;
                    }
                }
            } else if (phase == 2) {
                for (int32_t dr = 0; dr < 5; ++dr) {
                    for (int32_t dc = 0; dc < 5; ++dc) {
                        uint64_t mk = nonzero_mask(0xC700000000000000ULL ^ ((uint64_t)(k * 31 + idx) * 0x9E3779B97F4A7C15ULL));
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (c_base + dc) % K_live, mk);
                        idx++;
                    }
                }
            } else {
                for (int32_t dr = 0; dr < 6; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        uint64_t mk = nonzero_mask(0xD700000000000000ULL ^ ((uint64_t)(k * 31 + idx) * 0x9E3779B97F4A7C15ULL));
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, (hr0 + dr) % N, (c_base + dc) % K_live, mk);
                        idx++;
                    }
                }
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
            int32_t bad_rs_cnt = 0;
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
                if (tier == 6) {
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b, alpha_col, beta_row,
                        scrub_rp, scrub_rs_row, scrub_tag_a, scrub_tag_b, e_col, scrub_rs_col, e_diag, e_anti,
                        tl_col_xor_scalar, tl_rs_col_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride, 1
                    );
                } else {
#ifdef __AVX512IFMA__
                    aosoa_pass_dual_avx512(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                        KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b, alpha_col, beta_row,
                        e_col_vec_all, e_col_q_vec_all, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride,
                        scrub_rp, scrub_rs_row, scrub_tag_a, scrub_tag_b, e_col, scrub_rs_col, e_diag, e_anti,
                        use_carry_skew, cur_scrub_threads
                    );
#else
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b, alpha_col, beta_row,
                        scrub_rp, scrub_rs_row, scrub_tag_a, scrub_tag_b, e_col, scrub_rs_col, e_diag, e_anti,
                        tl_col_xor_scalar, tl_rs_col_scalar, tl_diag_xor_buf, tl_anti_xor_buf,
                        K_pad, K_diag_stride, cur_scrub_threads
                    );
#endif
                }
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t syn = scrub_rp[i] ^ row_p[i];
                    if (use_5d_rs) {
                        e_rs_row[i] = scrub_rs_row[i] ^ rs_row_q[i];
                        if (e_rs_row[i] != 0ULL) bad_rs_cnt++;
                    }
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
                if (use_6d_col_rs) e_rs_col[p] = scrub_rs_col[p] ^ rs_col_q[p];
                if (e_col[p] != 0ULL || (use_6d_col_rs && e_rs_col[p] != 0ULL)) {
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

            int32_t anomaly_seen = (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_d_cnt > 0 || bad_a_cnt > 0 || bad_rs_cnt > 0 || bad_tag_cnt > 0);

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
                    int32_t rs_deg2_this_scrub = 0;
                int32_t rs_col_deg2_this_scrub = 0;
                    int32_t used_gf256_this_scrub = 0;

#include "gno_v104_solver_body.h"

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

    free(state); free(aosoa); free(row_p); free(rs_row_q); free(e_rs_row); free(scrub_rs_row); free(alpha_col); free(rs_col_q); free(e_rs_col); free(scrub_rs_col); free(beta_row); free(tl_dirty_q_acc); free(tl_rs_col_scalar); free(row_tag_a); free(row_tag_b);
    free(col_p); free(diag_p); free(anti_p); free(e_row); free(e_col);
    free(e_diag); free(e_anti); free(tag_bad_row);
    free(scrub_rp); free(scrub_tag_a); free(scrub_tag_b); free(W);
    free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
    free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
    free(stale_row); free(tl_dirty_acc); free(tl_col_xor_scalar);
    free(tl_diag_xor_buf); free(tl_anti_xor_buf);
    free(e_col_vec_all); free(e_col_q_vec_all);

    out->elapsed_us = t1 - t0;
    out->output_digest = h;
    out->ecc_meta_bytes = ecc_meta_bytes;
    out->traffic_bytes = traffic_bytes;
    out->faults_repaired = faults_repaired;
    out->burst_events_repaired = burst_events_repaired;
    out->uncorrectable_detected = uncorrectable_detected;
    out->gf2_solves = gf2_solves;
    out->rs_deg2_peels = rs_deg2_peels;
    out->rs_col_deg2_peels = rs_col_deg2_peels;
    out->rs_6d_used = use_6d_col_rs;
    out->nongeom_beta_used = (use_6d_col_rs && !geom_ablation) ? 1 : 0;
    out->gf256_solves = gf256_solves;
    out->scrub_count = scrub_count;
    out->rekey_count = rekey_count;
    out->avx512_ifma_used = avx512_used;
#ifdef __GFNI__
    out->gfni_used = (use_5d_rs && avx512_used) ? 1 : 0;
    out->carry_skew_used = (use_carry_skew && avx512_used) ? 1 : 0;
#else
    out->gfni_used = 0;
    out->carry_skew_used = 0;
#endif
    out->aosoa_used = use_aosoa;
    out->rekey_used = use_rekey;
    out->peel_used = use_peel;
    out->diag_3d_used = use_3d_diag;
    out->anti_4d_used = use_4d_anti;
    out->rs_5d_used = use_5d_rs;
    out->auto_omp_v2_used = auto_omp_v2;
    out->threads_used = threads_used;
    out->auth_bits = is_dual ? 122 : 0;
    return 0;
}
