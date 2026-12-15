#include "gno_v103_cuda_5d_helpers.cuh"
#ifdef __CUDACC__
__device__ int32_t dev_5d_gf256_rs_repair(
    uint64_t * __restrict__ aosoa,
    const uint64_t * __restrict__ row_p,
    const uint64_t * __restrict__ row_tag_a,
    const uint64_t * __restrict__ row_tag_b,
    const uint64_t * __restrict__ KL_a,
    const uint64_t * __restrict__ KH_a,
    const uint64_t * __restrict__ Kpad_a,
    const uint64_t * __restrict__ KL_b,
    const uint64_t * __restrict__ KH_b,
    const uint64_t * __restrict__ Kpad_b,
    uint64_t * __restrict__ e_row,
    uint64_t * __restrict__ e_col,
    uint64_t * __restrict__ e_diag,
    uint64_t * __restrict__ e_anti,
    uint64_t * __restrict__ e_wcol,
    GnoAdaptiveCtrl * __restrict__ ctrl,
    size_t n_cblk
) {
    const int32_t nr = ctrl->bad_r_cnt;
    const int32_t nc = ctrl->bad_c_cnt;
    const int32_t nd = ctrl->bad_d_cnt;
    const int32_t na = ctrl->bad_a_cnt;
    const int32_t ntag = ctrl->bad_tag_cnt;
    const int32_t K_live = ctrl->K_live;

    if (nr == 0 && nc == 0 && nd == 0 && na == 0 && ntag == 0) {
        return 0;
    }

    /* Exceeding bounded active-syndrome capacity triggers safe checkpoint rollback */
    if (ctrl->bad_r_overflow != 0 || ctrl->bad_c_overflow != 0 ||
        ctrl->bad_d_overflow != 0 || ctrl->bad_a_overflow != 0 ||
        ctrl->bad_tag_overflow != 0 ||
        nr > GNO_MAX_BAD || nc > GNO_MAX_BAD ||
        nd > GNO_MAX_BAD || na > GNO_MAX_BAD || ntag > GNO_MAX_BAD) {
        ctrl->uncorrectable_detected++;
        ctrl->rollback_flag = 1;
        return -1;
    }

    int32_t r_idx[GNO_MAX_BAD];
    uint64_t r_syn[GNO_MAX_BAD];
    int32_t c_idx[GNO_MAX_BAD];
    uint64_t c_syn[GNO_MAX_BAD];

    for (int32_t i = 0; i < nr; ++i) {
        r_idx[i] = ctrl->bad_r_list[i];
        r_syn[i] = e_row[r_idx[i]];
    }
    for (int32_t j = 0; j < nc; ++j) {
        c_idx[j] = ctrl->bad_c_list[j];
        c_syn[j] = e_col[c_idx[j]];
    }

    GnoUndoEntry undo_log[GNO_MAX_UNDO];
    int32_t n_undo = 0;
    int32_t touched_rows[GNO_MAX_UNDO];
    int32_t n_touched = 0;
    int32_t diag_steps_local = 0;
    int32_t antidiag_steps_local = 0;
    int32_t gf2_vars_local = 0;
    int32_t gf256_vars_local = 0;
    bool solver_failed = false;

    /*
     * Iterative 4D-AntiDiag Peeling Loop:
     *   Step 1a: Unique 2D syndrome match (e_row[r] == e_col[c])
     *   Step 2 : Horizontal single-row multi-word burst collapse (2a & 2b)
     *   Step 3 : Vertical single-column multi-row burst collapse
     *   Step 4a: 3D Main-Diagonal Peel ((r + c) % K_live == d, degree 1)
     *   Step 4b: 4D Anti-Diagonal Peel (((c - r) % K_live + K_live) % K_live == a, degree 1)
     *   Step 1b: 4-Axis Disambiguated Duplicate-Syndrome Match
     */
    bool progressed = true;
    while (progressed && !solver_failed) {
        progressed = false;

        /* Step 1a: Unique e_row[r] == e_col[c] syndrome matching */
        for (int32_t i = 0; i < nr && !solver_failed; ++i) {
            const uint64_t val = r_syn[i];
            if (val == 0ULL) {
                continue;
            }
            int32_t match_r = 0;
            for (int32_t i2 = 0; i2 < nr; ++i2) {
                if (r_syn[i2] == val) {
                    match_r++;
                }
            }
            if (match_r != 1) {
                continue;
            }
            int32_t match_c = 0;
            int32_t col_pos = -1;
            for (int32_t j = 0; j < nc; ++j) {
                if (c_syn[j] == val) {
                    match_c++;
                    col_pos = j;
                }
            }
            if (match_c == 1 && col_pos >= 0) {
                if (!dev_apply_tentative_word_5d(
                        aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk,
                        r_idx[i], c_idx[col_pos], val,
                        undo_log, &n_undo, touched_rows, &n_touched)) {
                    solver_failed = true;
                    break;
                }
                r_syn[i] = 0ULL;
                c_syn[col_pos] = 0ULL;
                progressed = true;
            }
        }
        if (progressed || solver_failed) {
            continue;
        }

        /* Count remaining active rows and active columns */
        int32_t active_r = 0;
        int32_t last_r_pos = -1;
        for (int32_t i = 0; i < nr; ++i) {
            if (r_syn[i] != 0ULL) {
                active_r++;
                last_r_pos = i;
            }
        }
        int32_t active_c = 0;
        int32_t last_c_pos = -1;
        for (int32_t j = 0; j < nc; ++j) {
            if (c_syn[j] != 0ULL) {
                active_c++;
                last_c_pos = j;
            }
        }

        /* Step 2a: Horizontal single-row multi-word burst collapse (active_r == 1) */
        if (active_r == 1 && active_c >= 1) {
            uint64_t col_xor = 0ULL;
            for (int32_t j = 0; j < nc; ++j) {
                col_xor ^= c_syn[j];
            }
            if (col_xor == r_syn[last_r_pos]) {
                const int32_t target_r = r_idx[last_r_pos];
                for (int32_t j = 0; j < nc; ++j) {
                    if (c_syn[j] != 0ULL) {
                        if (!dev_apply_tentative_word_5d(
                                aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk,
                                target_r, c_idx[j], c_syn[j],
                                undo_log, &n_undo, touched_rows, &n_touched)) {
                            solver_failed = true;
                            break;
                        }
                        c_syn[j] = 0ULL;
                    }
                }
                r_syn[last_r_pos] = 0ULL;
                progressed = true;
                continue;
            }
        }

        /*
         * Step 2b: XOR-cancelling horizontal single-row burst collapse
         * (active_r == 0, active_c >= 2, unique bad_tag_rows[0] identifies row r
         * and XOR_{c in active_c} e_col[c] == 0).
         */
        if (active_r == 0 && active_c >= 2 && ntag == 1) {
            uint64_t col_xor = 0ULL;
            for (int32_t j = 0; j < nc; ++j) {
                col_xor ^= c_syn[j];
            }
            if (col_xor == 0ULL) {
                const int32_t target_r = ctrl->bad_tag_rows[0];
                for (int32_t j = 0; j < nc; ++j) {
                    if (c_syn[j] != 0ULL) {
                        if (!dev_apply_tentative_word_5d(
                                aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk,
                                target_r, c_idx[j], c_syn[j],
                                undo_log, &n_undo, touched_rows, &n_touched)) {
                            solver_failed = true;
                            break;
                        }
                        c_syn[j] = 0ULL;
                    }
                }
                progressed = true;
                continue;
            }
        }

        /* Step 3: Vertical single-column multi-row burst collapse (active_c == 1) */
        if (active_c == 1 && active_r >= 1) {
            uint64_t row_xor = 0ULL;
            for (int32_t i = 0; i < nr; ++i) {
                row_xor ^= r_syn[i];
            }
            if (row_xor == c_syn[last_c_pos]) {
                const int32_t target_c = c_idx[last_c_pos];
                for (int32_t i = 0; i < nr; ++i) {
                    if (r_syn[i] != 0ULL) {
                        if (!dev_apply_tentative_word_5d(
                                aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk,
                                r_idx[i], target_c, r_syn[i],
                                undo_log, &n_undo, touched_rows, &n_touched)) {
                            solver_failed = true;
                            break;
                        }
                        r_syn[i] = 0ULL;
                    }
                }
                c_syn[last_c_pos] = 0ULL;
                progressed = true;
                continue;
            }
        }

        /* Step 4a: 3D Main-Diagonal Peel ((r + c) % K_live == d, degree 1) */
        if (active_r >= 1 && active_c >= 1) {
            bool peeled_diag = false;
            for (int32_t i = 0; i < nr && !peeled_diag && !solver_failed; ++i) {
                if (r_syn[i] == 0ULL) {
                    continue;
                }
                for (int32_t j = 0; j < nc && !peeled_diag && !solver_failed; ++j) {
                    if (c_syn[j] == 0ULL) {
                        continue;
                    }
                    const int32_t d = gno_diag_idx(r_idx[i], c_idx[j], K_live);
                    const uint64_t d_mask = e_diag[d];
                    if (d_mask == 0ULL) {
                        continue;
                    }

                    int32_t diag_cand_cnt = 0;
                    for (int32_t i2 = 0; i2 < nr && diag_cand_cnt <= 1; ++i2) {
                        if (r_syn[i2] == 0ULL) {
                            continue;
                        }
                        for (int32_t j2 = 0; j2 < nc && diag_cand_cnt <= 1; ++j2) {
                            if (c_syn[j2] == 0ULL) {
                                continue;
                            }
                            if (gno_diag_idx(r_idx[i2], c_idx[j2], K_live) == d) {
                                diag_cand_cnt++;
                            }
                        }
                    }

                    if (diag_cand_cnt == 1) {
                        if (!dev_apply_tentative_word_5d(
                                aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk,
                                r_idx[i], c_idx[j], d_mask,
                                undo_log, &n_undo, touched_rows, &n_touched)) {
                            solver_failed = true;
                            break;
                        }
                        r_syn[i] ^= d_mask;
                        c_syn[j] ^= d_mask;
                        diag_steps_local++;
                        peeled_diag = true;
                        progressed = true;
                    }
                }
            }
            if (progressed || solver_failed) {
                continue;
            }
        }

        /* Step 4b: 4D Anti-Diagonal Peel (((c - r) % K_live + K_live) % K_live == a, degree 1) */
        if (active_r >= 1 && active_c >= 1) {
            bool peeled_anti = false;
            for (int32_t i = 0; i < nr && !peeled_anti && !solver_failed; ++i) {
                if (r_syn[i] == 0ULL) {
                    continue;
                }
                for (int32_t j = 0; j < nc && !peeled_anti && !solver_failed; ++j) {
                    if (c_syn[j] == 0ULL) {
                        continue;
                    }
                    const int32_t a = gno_anti_idx(r_idx[i], c_idx[j], K_live);
                    const uint64_t a_mask = e_anti[a];
                    if (a_mask == 0ULL) {
                        continue;
                    }

                    int32_t anti_cand_cnt = 0;
                    for (int32_t i2 = 0; i2 < nr && anti_cand_cnt <= 1; ++i2) {
                        if (r_syn[i2] == 0ULL) {
                            continue;
                        }
                        for (int32_t j2 = 0; j2 < nc && anti_cand_cnt <= 1; ++j2) {
                            if (c_syn[j2] == 0ULL) {
                                continue;
                            }
                            if (gno_anti_idx(r_idx[i2], c_idx[j2], K_live) == a) {
                                anti_cand_cnt++;
                            }
                        }
                    }

                    if (anti_cand_cnt == 1) {
                        if (!dev_apply_tentative_word_5d(
                                aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk,
                                r_idx[i], c_idx[j], a_mask,
                                undo_log, &n_undo, touched_rows, &n_touched)) {
                            solver_failed = true;
                            break;
                        }
                        r_syn[i] ^= a_mask;
                        c_syn[j] ^= a_mask;
                        antidiag_steps_local++;
                        peeled_anti = true;
                        progressed = true;
                    }
                }
            }
            if (progressed || solver_failed) {
                continue;
            }
        }

        /*
         * Step 1b: 4-Axis Disambiguated Duplicate-Syndrome Match.
         * When Step 1a skipped a fault because multiple active rows/cols shared
         * the same error mask val, peel (r, c) if it is the unique active pair
         * in row i and col j matching r_syn[i] == c_syn[j] == e_diag[d] == e_anti[a].
         */
        if (active_r >= 1 && active_c >= 1) {
            bool peeled_1b = false;
            for (int32_t i = 0; i < nr && !peeled_1b && !solver_failed; ++i) {
                const uint64_t val = r_syn[i];
                if (val == 0ULL) {
                    continue;
                }
                int32_t row_matches = 0;
                int32_t best_j = -1;
                for (int32_t j = 0; j < nc; ++j) {
                    if (c_syn[j] != val) {
                        continue;
                    }
                    const int32_t d = gno_diag_idx(r_idx[i], c_idx[j], K_live);
                    const int32_t a = gno_anti_idx(r_idx[i], c_idx[j], K_live);
                    if (e_diag[d] == val && e_anti[a] == val) {
                        row_matches++;
                        best_j = j;
                    }
                }
                if (row_matches == 1 && best_j >= 0) {
                    int32_t col_matches = 0;
                    for (int32_t i2 = 0; i2 < nr; ++i2) {
                        if (r_syn[i2] != val) {
                            continue;
                        }
                        const int32_t d2 = gno_diag_idx(r_idx[i2], c_idx[best_j], K_live);
                        const int32_t a2 = gno_anti_idx(r_idx[i2], c_idx[best_j], K_live);
                        if (e_diag[d2] == val && e_anti[a2] == val) {
                            col_matches++;
                        }
                    }
                    if (col_matches == 1) {
                        if (!dev_apply_tentative_word_5d(
                                aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk,
                                r_idx[i], c_idx[best_j], val,
                                undo_log, &n_undo, touched_rows, &n_touched)) {
                            solver_failed = true;
                            break;
                        }
                        r_syn[i] = 0ULL;
                        c_syn[best_j] = 0ULL;
                        peeled_1b = true;
                        progressed = true;
                    }
                }
            }
            if (progressed || solver_failed) {
                continue;
            }
        }
    }

    /* Check if iterative 4D peeling left residual syndromes -> invoke Step 5 GF(2) fallback */
    int32_t rem_r = 0;
    for (int32_t i = 0; i < nr; ++i) {
        if (r_syn[i] != 0ULL) {
            rem_r++;
        }
    }
    int32_t rem_c = 0;
    for (int32_t j = 0; j < nc; ++j) {
        if (c_syn[j] != 0ULL) {
            rem_c++;
        }
    }

    if (!solver_failed && (rem_r > 0 || rem_c > 0 || ctrl->bad_w_cnt > 0)) {
        const bool gf2_ok = dev_step5_gf2_fallback(
            aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk,
            r_idx, r_syn, nr,
            c_idx, c_syn, nc,
            ctrl->bad_tag_rows, ntag,
            undo_log, &n_undo, touched_rows, &n_touched,
            &gf2_vars_local);
        if (!gf2_ok) {
            if (!dev_step6_gf256_rs_fallback(
                    aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk,
                    r_idx, r_syn, nr,
                    c_idx, c_syn, nc,
                    ctrl->bad_tag_rows, ntag,
                    undo_log, &n_undo, touched_rows, &n_touched,
                    &gf256_vars_local)) {
                solver_failed = true;
            }
        }
    }

    /* Residual zero verification across ALL 4 axes (e_row, e_col, e_diag, e_anti) */
    rem_r = 0;
    for (int32_t i = 0; i < nr; ++i) {
        if (r_syn[i] != 0ULL) {
            rem_r++;
        }
    }
    rem_c = 0;
    for (int32_t j = 0; j < nc; ++j) {
        if (c_syn[j] != 0ULL) {
            rem_c++;
        }
    }

    bool commit_ok = (!solver_failed && n_undo > 0 && rem_r == 0 && rem_c == 0);
    if (commit_ok) {
        for (int32_t d = 0; d < K_live; ++d) {
            if (e_diag[d] != 0ULL || e_anti[d] != 0ULL || e_wcol[d] != 0ULL) {
                commit_ok = false;
                break;
            }
        }
    }

    /*
     * 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate:
     *   (1) Ensure ZERO untouched rows had tag mismatches.
     *   (2) Recompute BOTH epoch-rotated MAC lanes (row_tag_a, row_tag_b) and
     *       row parity (row_p) across every touched row.
     */
    if (commit_ok) {
        for (int32_t t = 0; t < ntag; ++t) {
            if (!dev_contains_i32(touched_rows, n_touched, ctrl->bad_tag_rows[t])) {
                commit_ok = false;
                break;
            }
        }
    }

    if (commit_ok) {
        for (int32_t tr = 0; tr < n_touched; ++tr) {
            const int32_t r = touched_rows[tr];
            uint64_t rp = 0ULL;
            unsigned __int128 acc_a = (unsigned __int128)Kpad_a[r];
            unsigned __int128 acc_b = (unsigned __int128)Kpad_b[r];

            for (int32_t p = 0; p < K_live; ++p) {
                const uint64_t v = aosoa[gno_aosoa_idx(r, p, n_cblk)];
                rp ^= v;
                const uint64_t lo = v & 0xFFFFFFFFULL;
                const uint64_t hi = v >> 32;
                acc_a += (unsigned __int128)lo * (unsigned __int128)KL_a[p] +
                         (unsigned __int128)hi * (unsigned __int128)KH_a[p];
                acc_b += (unsigned __int128)lo * (unsigned __int128)KL_b[p] +
                         (unsigned __int128)hi * (unsigned __int128)KH_b[p];
                if ((p & 63) == 63) {
                    acc_a = dev_mod_m61(acc_a);
                    acc_b = dev_mod_m61(acc_b);
                }
            }

            const uint64_t check_tag_a = dev_mod_m61(acc_a);
            const uint64_t check_tag_b = dev_mod_m61(acc_b);
            if (rp != row_p[r] ||
                check_tag_a != row_tag_a[r] ||
                check_tag_b != row_tag_b[r]) {
                commit_ok = false;
                break;
            }
        }
    }

    if (commit_ok) {
        /* Commit: clear resolved row/col syndromes (all e_diag & e_anti already verified 0) */
        for (int32_t i = 0; i < nr; ++i) {
            e_row[r_idx[i]] = 0ULL;
        }
        for (int32_t j = 0; j < nc; ++j) {
            e_col[c_idx[j]] = 0ULL;
        }
        ctrl->faults_repaired++;
        ctrl->words_repaired += n_undo;
        if (n_undo > 1) {
            ctrl->peel_burst_events_repaired++;
        }
        if (diag_steps_local > 0) {
            ctrl->diag_peel_events_repaired++;
            ctrl->diag_peel_steps_executed += diag_steps_local;
        }
        if (antidiag_steps_local > 0) {
            ctrl->antidiag_peel_events_repaired++;
            ctrl->antidiag_peel_steps_executed += antidiag_steps_local;
        }
        if (gf2_vars_local > 0) {
            ctrl->gf2_fallback_events_repaired++;
            ctrl->gf2_fallback_vars_solved += gf2_vars_local;
        }
        if (gf256_vars_local > 0) {
            ctrl->gf256_fallback_events_repaired++;
            ctrl->gf256_fallback_vars_solved += gf256_vars_local;
        }
        return 1;
    }

    /*
     * Atomic rollback (e.g., rank-deficient 4D cycle, V > 24, or forged tag):
     * revert all tentative writes and main/anti-diagonal syndrome deltas, then
     * signal checkpoint reload with 0 silent corruption.
     */
    dev_revert_tentative_writes_5d(aosoa, e_diag, e_anti, e_wcol, K_live, n_cblk, undo_log, n_undo);
    ctrl->uncorrectable_detected++;
    ctrl->rollback_flag = 1;
    return -1;
}

/*
 * Host-CPU-free persistent cooperative kernel:
 *   32x32 Tiled-AoSoA + 122-bit Dual-F_{2^61-1}^2 Auth + O(N) Epoch Nonce Rekey
 *   + Device-Resident 4D-AntiDiag Peeling + Bounded GF(2) ECC Solver
 *     (GNO-4D-ANTIDIAG-GF2-122BIT)
 *
 * Preconditions:
 *   - (N & 31) == 0 and (K_live & 31) == 0.
 *   - Dynamic shared memory >= 4 * (size_t)K_live * sizeof(uint64_t) for
 *     s_col[K_live], s_diag[K_live], s_anti[K_live], and s_wcol[K_live] (32 KB at K_live = 1024).
 *   - Launched via cudaLaunchCooperativeKernel so grid.sync() is valid.
 */
extern "C" __global__ void gno_v103_cuda_5d_gf256_rs_kernel(
    uint64_t * __restrict__ aosoa,        /* [N * K_live] 32x32 Tiled-AoSoA actor state */
    uint64_t * __restrict__ row_p,        /* [N] 2D-XOR row parity */
    uint64_t * __restrict__ row_tag_a,    /* [N] F_{2^61-1} Lane A Carter-Wegman row MAC */
    uint64_t * __restrict__ row_tag_b,    /* [N] F_{2^61-1} Lane B Carter-Wegman row MAC */
    uint64_t * __restrict__ col_p,        /* [K_live] 2D-XOR column parity */
    uint64_t * __restrict__ diag_p,       /* [K_live] 3D cyclic main-diag parity d=(i+p)%K_live */
    uint64_t * __restrict__ anti_p,       /* [K_live] 4D cyclic anti-diag parity a=((p-i)%K+K)%K */
    uint64_t * __restrict__ wcol_p,       /* [K_live] 5D GF(2^8)-weighted col parity w_i=0x03^(i%255) */
    const uint64_t * __restrict__ KL_a,   /* [K_live] Lane A low-32 secret keys in F_{2^61-1} */
    const uint64_t * __restrict__ KH_a,   /* [K_live] Lane A high-32 secret keys in F_{2^61-1} */
    uint64_t * __restrict__ Kpad_a,       /* [N] Lane A epoch-rotated per-row nonce pad */
    const uint64_t * __restrict__ KL_b,   /* [K_live] Lane B low-32 secret keys in F_{2^61-1} */
    const uint64_t * __restrict__ KH_b,   /* [K_live] Lane B high-32 secret keys in F_{2^61-1} */
    uint64_t * __restrict__ Kpad_b,       /* [N] Lane B epoch-rotated per-row nonce pad */
    uint64_t * __restrict__ e_row,        /* [N] row XOR syndromes */
    uint64_t * __restrict__ e_col,        /* [K_live] column XOR syndromes */
    uint64_t * __restrict__ e_diag,       /* [K_live] cyclic main-diagonal XOR syndromes */
    uint64_t * __restrict__ e_anti,       /* [K_live] cyclic anti-diagonal XOR syndromes */
    uint64_t * __restrict__ e_wcol,       /* [K_live] GF(2^8)-weighted column XOR syndromes */
    GnoAdaptiveCtrl * __restrict__ ctrl   /* device-resident Adaptive_S8_S1 + 4D GF(2) controller */
) {
    extern __shared__ uint64_t s_mem[];
    cg::grid_group grid = cg::this_grid();

    const int32_t tid = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t total_threads = (int32_t)(gridDim.x * blockDim.x);
    const int32_t lane = (int32_t)(threadIdx.x & 31);
    const int32_t warp_in_blk = (int32_t)(threadIdx.x >> 5);
    const int32_t warps_per_blk = (int32_t)(blockDim.x >> 5);
    const int32_t global_warp = (int32_t)blockIdx.x * warps_per_blk + warp_in_blk;
    const int32_t total_warps = (int32_t)gridDim.x * warps_per_blk;
    const bool is_ctrl_leader = (blockIdx.x == 0 && threadIdx.x == 0);

    const int32_t N = ctrl->N;
    const int32_t K_live = ctrl->K_live;
    const int32_t epochs = ctrl->epochs;
    const int32_t dirty_per_epoch = ctrl->dirty_per_epoch;
    const uint64_t k1_a = ctrl->rekey_k1_a;
    const uint64_t k1_b = ctrl->rekey_k1_b;

    uint64_t *s_col = s_mem;
    uint64_t *s_diag = s_mem + K_live;
    uint64_t *s_anti = s_mem + 2 * K_live;
    uint64_t *s_wcol = s_mem + 3 * K_live;

    const int32_t n_rblk = N >> 5;
    const size_t n_cblk = (size_t)(K_live >> 5);

    for (int32_t ep = 0; ep < epochs; ++ep) {
        if (ctrl->rollback_flag != 0) {
            break;
        }

        /*
         * Phase 1: 100% Coalesced Dirty Column Updates on 32x32 Tiled-AoSoA.
         * Each warp updates 32 consecutive rows (r = lane) in column p = cb*32 + c
         * via a single contiguous 256-byte load + 256-byte store (0 strided waste),
         * plus warp-coalesced atomicXor into diag_p[d] and anti_p[a].
         */
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            const int32_t p = (ep * dirty_per_epoch + m) % K_live;
            const size_t cb = (size_t)(p >> 5);
            const size_t c = (size_t)(p & 31);
            const uint64_t base =
                0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
            const uint64_t kl_a = KL_a[p];
            const uint64_t kh_a = KH_a[p];
            const uint64_t kl_b = KL_b[p];
            const uint64_t kh_b = KH_b[p];
            uint64_t local_col_acc = 0ULL;
            uint64_t local_wcol_acc = 0ULL;

            for (int32_t rb = global_warp; rb < n_rblk; rb += total_warps) {
                const int32_t i = (rb << 5) | lane;
                const size_t idx =
                    ((((size_t)rb * n_cblk + cb) * 32ULL + c) * 32ULL) + (size_t)lane;

                const uint64_t delta = base + (uint64_t)i * 7ULL;
                const uint64_t oldv = aosoa[idx];
                const uint64_t newv = oldv ^ delta;
                aosoa[idx] = newv;

                /* Coalesced O(1) row parity, 4D diag/anti-diag parity, and dual M61 tag updates */
                row_p[i] ^= delta;

                const int32_t d = gno_diag_idx(i, p, K_live);
                atomicXor((unsigned long long *)&diag_p[d], (unsigned long long)delta);

                const int32_t a = gno_anti_idx(i, p, K_live);
                atomicXor((unsigned long long *)&anti_p[a], (unsigned long long)delta);

                const uint64_t old_term_a = dev_word_mac_term(oldv, kl_a, kh_a);
                const uint64_t new_term_a = dev_word_mac_term(newv, kl_a, kh_a);
                row_tag_a[i] = dev_add_m61(row_tag_a[i], dev_sub_m61(new_term_a, old_term_a));

                const uint64_t old_term_b = dev_word_mac_term(oldv, kl_b, kh_b);
                const uint64_t new_term_b = dev_word_mac_term(newv, kl_b, kh_b);
                row_tag_b[i] = dev_add_m61(row_tag_b[i], dev_sub_m61(new_term_b, old_term_b));

                local_col_acc ^= delta;
                local_wcol_acc ^= gno_gf256_mul_u64_by_u8(delta, gno_gf256_w_row(i));
            }

            local_col_acc = warp_xor64(local_col_acc);
            if (lane == 0 && local_col_acc != 0ULL) {
                atomicXor((unsigned long long *)&col_p[p], (unsigned long long)local_col_acc);
            }
            local_wcol_acc = warp_xor64(local_wcol_acc);
            if (lane == 0 && local_wcol_acc != 0ULL) {
                atomicXor((unsigned long long *)&wcol_p[p], (unsigned long long)local_wcol_acc);
            }
        }
        grid.sync();

        /*
         * Phase 1b: O(N) Zero-State-Read Homomorphic Epoch Nonce Rotation.
         * Rotates Kpad_a[i] and Kpad_b[i] using SplitMix64(k1 ^ ((ep+1)<<32) ^ (i+1)) mod M61
         * and updates row_tag_a[i], row_tag_b[i] without reading aosoa state.
         */
        for (int32_t i = tid; i < N; i += total_threads) {
            const uint64_t old_pad_a = Kpad_a[i];
            const uint64_t new_pad_a = gno_epoch_nonce_pad(k1_a, ep, i);
            Kpad_a[i] = new_pad_a;
            row_tag_a[i] = dev_add_m61(row_tag_a[i], dev_sub_m61(new_pad_a, old_pad_a));

            const uint64_t old_pad_b = Kpad_b[i];
            const uint64_t new_pad_b = gno_epoch_nonce_pad(k1_b, ep, i);
            Kpad_b[i] = new_pad_b;
            row_tag_b[i] = dev_add_m61(row_tag_b[i], dev_sub_m61(new_pad_b, old_pad_b));
        }
        if (is_ctrl_leader) {
            ctrl->current_epoch = ep + 1;
            ctrl->rekeys_executed++;
            ctrl->epochs_since_scrub++;
        }
        grid.sync();

        /* Phase 2: Device-autonomous Adaptive_S8_S1 scrub trigger */
        const bool do_scrub =
            (ctrl->epochs_since_scrub >= ctrl->cur_iv) || (ep == epochs - 1);
        if (!do_scrub) {
            continue;
        }

        /* Phase 3: Reset global col/diag/anti syndromes and per-scrub active lists */
        for (int32_t p = tid; p < K_live; p += total_threads) {
            e_col[p] = 0ULL;
            e_diag[p] = 0ULL;
            e_anti[p] = 0ULL;
            e_wcol[p] = 0ULL;
        }
        if (is_ctrl_leader) {
            ctrl->epochs_since_scrub = 0;
            ctrl->scrubs_executed++;
            ctrl->bad_r_cnt = 0;
            ctrl->bad_r_overflow = 0;
            ctrl->bad_c_cnt = 0;
            ctrl->bad_c_overflow = 0;
            ctrl->bad_d_cnt = 0;
            ctrl->bad_d_overflow = 0;
            ctrl->bad_a_cnt = 0;
            ctrl->bad_a_overflow = 0;
            ctrl->bad_w_cnt = 0;
            ctrl->bad_w_overflow = 0;
            ctrl->bad_tag_a_cnt = 0;
            ctrl->bad_tag_b_cnt = 0;
            ctrl->bad_tag_cnt = 0;
            ctrl->bad_tag_overflow = 0;
        }
        grid.sync();

        /*
         * Phase 4: Single-Pass Fused AoSoA 4D Scrub + CTA Shared-Memory
         *          s_col[K_live], s_diag[K_live], s_anti[K_live] Reductions.
         * Each warp owns a 32-row block (rb); each lane owns one full row i = (rb<<5)|lane.
         * Every column load aosoa[idx] across the 32 lanes is a contiguous 256-byte
         * coalesced transaction, reading state EXACTLY ONCE per scrub pass.
         */
        for (int32_t p = (int32_t)threadIdx.x; p < K_live; p += (int32_t)blockDim.x) {
            s_col[p] = 0ULL;
            s_diag[p] = 0ULL;
            s_anti[p] = 0ULL;
            s_wcol[p] = 0ULL;
        }
        __syncthreads();

        for (int32_t rb = global_warp; rb < n_rblk; rb += total_warps) {
            const int32_t i = (rb << 5) | lane;
            const uint8_t wi = gno_gf256_w_row(i);
            uint64_t rp = 0ULL;
            unsigned __int128 acc_a = (unsigned __int128)Kpad_a[i];
            unsigned __int128 acc_b = (unsigned __int128)Kpad_b[i];
            int32_t step = 0;

            for (size_t cb = 0; cb < n_cblk; ++cb) {
                const size_t tile_base = ((size_t)rb * n_cblk + cb) * 1024ULL;
                for (size_t c = 0; c < 32ULL; ++c) {
                    const int32_t p = (int32_t)((cb << 5) | c);
                    const uint64_t v = aosoa[tile_base + c * 32ULL + (size_t)lane];

                    rp ^= v;

                    /* Warp-reduce column XOR before CTA shared-memory atomicXor (32x less contention) */
                    const uint64_t warp_col_xor = warp_xor64(v);
                    if (lane == 0 && warp_col_xor != 0ULL) {
                        atomicXor(
                            (unsigned long long *)&s_col[p],
                            (unsigned long long)warp_col_xor
                        );
                    }
                    const uint64_t wv = gno_gf256_mul_u64_by_u8(v, wi);
                    const uint64_t warp_wcol_xor = warp_xor64(wv);
                    if (lane == 0 && warp_wcol_xor != 0ULL) {
                        atomicXor(
                            (unsigned long long *)&s_wcol[p],
                            (unsigned long long)warp_wcol_xor
                        );
                    }

                    /* Accumulate cyclic main-diag & anti-diag XOR in CTA shared memory */
                    if (v != 0ULL) {
                        const int32_t d = gno_diag_idx(i, p, K_live);
                        atomicXor(
                            (unsigned long long *)&s_diag[d],
                            (unsigned long long)v
                        );
                        const int32_t a = gno_anti_idx(i, p, K_live);
                        atomicXor(
                            (unsigned long long *)&s_anti[a],
                            (unsigned long long)v
                        );
                    }

                    const uint64_t lo = v & 0xFFFFFFFFULL;
                    const uint64_t hi = v >> 32;
                    acc_a += (unsigned __int128)lo * (unsigned __int128)KL_a[p] +
                             (unsigned __int128)hi * (unsigned __int128)KH_a[p];
                    acc_b += (unsigned __int128)lo * (unsigned __int128)KL_b[p] +
                             (unsigned __int128)hi * (unsigned __int128)KH_b[p];

                    if ((++step & 63) == 0) {
                        acc_a = dev_mod_m61(acc_a);
                        acc_b = dev_mod_m61(acc_b);
                    }
                }
            }

            const uint64_t tag_a = dev_mod_m61(acc_a);
            const uint64_t tag_b = dev_mod_m61(acc_b);

            const uint64_t syn = rp ^ row_p[i];
            e_row[i] = syn;
            if (syn != 0ULL) {
                const int32_t slot = atomicAdd(&ctrl->bad_r_cnt, 1);
                if (slot < GNO_MAX_BAD) {
                    ctrl->bad_r_list[slot] = i;
                } else {
                    ctrl->bad_r_overflow = 1;
                }
            }

            const bool mismatch_a = (tag_a != row_tag_a[i]);
            const bool mismatch_b = (tag_b != row_tag_b[i]);
            if (mismatch_a) {
                atomicAdd(&ctrl->bad_tag_a_cnt, 1);
            }
            if (mismatch_b) {
                atomicAdd(&ctrl->bad_tag_b_cnt, 1);
            }
            if (mismatch_a || mismatch_b) {
                const int32_t tslot = atomicAdd(&ctrl->bad_tag_cnt, 1);
                if (tslot < GNO_MAX_BAD) {
                    ctrl->bad_tag_rows[tslot] = i;
                } else {
                    ctrl->bad_tag_overflow = 1;
                }
            }
        }
        __syncthreads();

        /* Single flush per column, main-diag & anti-diag from CTA shared memory to global */
        for (int32_t p = (int32_t)threadIdx.x; p < K_live; p += (int32_t)blockDim.x) {
            const uint64_t vc = s_col[p];
            if (vc != 0ULL) {
                atomicXor((unsigned long long *)&e_col[p], (unsigned long long)vc);
            }
            const uint64_t vd = s_diag[p];
            if (vd != 0ULL) {
                atomicXor((unsigned long long *)&e_diag[p], (unsigned long long)vd);
            }
            const uint64_t va = s_anti[p];
            if (va != 0ULL) {
                atomicXor((unsigned long long *)&e_anti[p], (unsigned long long)va);
            }
            const uint64_t vw = s_wcol[p];
            if (vw != 0ULL) {
                atomicXor((unsigned long long *)&e_wcol[p], (unsigned long long)vw);
            }
        }
        grid.sync();

        /* Phase 5: Finalize col, main-diag, and anti-diag XOR syndromes and record bad lists */
        for (int32_t p = tid; p < K_live; p += total_threads) {
            const uint64_t cs = e_col[p] ^ col_p[p];
            e_col[p] = cs;
            if (cs != 0ULL) {
                const int32_t slot = atomicAdd(&ctrl->bad_c_cnt, 1);
                if (slot < GNO_MAX_BAD) {
                    ctrl->bad_c_list[slot] = p;
                } else {
                    ctrl->bad_c_overflow = 1;
                }
            }

            const uint64_t ds = e_diag[p] ^ diag_p[p];
            e_diag[p] = ds;
            if (ds != 0ULL) {
                const int32_t dslot = atomicAdd(&ctrl->bad_d_cnt, 1);
                if (dslot < GNO_MAX_BAD) {
                    ctrl->bad_d_list[dslot] = p;
                } else {
                    ctrl->bad_d_overflow = 1;
                }
            }

            const uint64_t as = e_anti[p] ^ anti_p[p];
            e_anti[p] = as;
            if (as != 0ULL) {
                const int32_t aslot = atomicAdd(&ctrl->bad_a_cnt, 1);
                if (aslot < GNO_MAX_BAD) {
                    ctrl->bad_a_list[aslot] = p;
                } else {
                    ctrl->bad_a_overflow = 1;
                }
            }

            const uint64_t ws = e_wcol[p] ^ wcol_p[p];
            e_wcol[p] = ws;
            if (ws != 0ULL) {
                const int32_t wslot = atomicAdd(&ctrl->bad_w_cnt, 1);
                if (wslot < GNO_MAX_BAD) {
                    ctrl->bad_w_list[wslot] = p;
                } else {
                    ctrl->bad_w_overflow = 1;
                }
            }
        }
        grid.sync();

        /*
         * Phase 6: Device-Resident 4D-AntiDiag Peeling + Bounded GF(2) ECC Solver
         *          (GNO-4D-ANTIDIAG-GF2-122BIT) + 122-Bit Dual-F_{2^61-1}^2 Atomic
         *          Commit-or-Rollback Gate + GPU-Resident Adaptive_S8_S1 Update.
         *          Executed directly by block 0 thread 0 with ZERO host-CPU
         *          round-trips.
         */
        if (is_ctrl_leader) {
            const int32_t repair_status = dev_5d_gf256_rs_repair(
                aosoa,
                row_p,
                row_tag_a,
                row_tag_b,
                KL_a,
                KH_a,
                Kpad_a,
                KL_b,
                KH_b,
                Kpad_b,
                e_row,
                e_col,
                e_diag,
                e_anti,
                e_wcol,
                ctrl,
                n_cblk
            );

            if (repair_status != 0) {
                ctrl->cur_iv = 1;
                ctrl->clean_streak = 0;
            } else {
                ctrl->clean_streak++;
                if (ctrl->cur_iv < 8 && ctrl->clean_streak >= 4) {
                    const int32_t next_iv = ctrl->cur_iv * 2;
                    ctrl->cur_iv = (next_iv > 8) ? 8 : next_iv;
                    ctrl->clean_streak = 0;
                }
            }
        }
        grid.sync();
    }
}
#endif /* __CUDACC__ */
