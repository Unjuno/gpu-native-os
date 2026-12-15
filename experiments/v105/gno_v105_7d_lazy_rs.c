#include "gno_v105_kernels.h"

static int32_t attempt_peel_and_solve(
    uint64_t * restrict aosoa,
    int32_t N, int32_t K_live, int32_t n_cblk,
    const uint64_t * restrict KL_a, const uint64_t * restrict KH_a, const uint64_t * restrict Kpad_a,
    const uint64_t * restrict KL_b, const uint64_t * restrict KH_b, const uint64_t * restrict Kpad_b,
    const uint64_t * restrict row_tag_a, const uint64_t * restrict row_tag_b,
    const uint8_t * restrict tag_bad_row, int32_t bad_tag_cnt,
    uint64_t * restrict e_row, uint64_t * restrict e_col,
    uint64_t * restrict e_diag, uint64_t * restrict e_anti,
    uint64_t * restrict e_wcol, uint64_t * restrict e_wrow, uint64_t * restrict e_wdiag,
    const int32_t *bad_rows, int32_t bad_r_cnt,
    const int32_t *bad_cols, int32_t bad_c_cnt,
    int32_t use_5d_wcol, int32_t use_6d_wrow, int32_t use_7d_wdiag,
    int32_t use_nongeom,
    UndoEntry *undo_log, int32_t *out_undo_cnt,
    int32_t *out_used_gf2, int32_t *out_used_gf256
) {
    int32_t active_r[MAX_BAD], active_c[MAX_BAD];
    int32_t rem_r = bad_r_cnt, rem_c = bad_c_cnt;
    memcpy(active_r, bad_rows, (size_t)rem_r * sizeof(int32_t));
    memcpy(active_c, bad_cols, (size_t)rem_c * sizeof(int32_t));

    int32_t undo_cnt = 0;
    int32_t used_gf2 = 0;
    int32_t used_gf256 = 0;

    while (rem_r > 0 && rem_c > 0) {
        int32_t progress = 0;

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
                    uint64_t oldv = read_word_aosoa(aosoa, n_cblk, r, c);
                    undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                    write_word_aosoa(aosoa, n_cblk, r, c, oldv ^ mc);
                    e_col[c] = 0ULL;
                    e_diag[(r + c) % K_live] ^= mc;
                    e_anti[anti_idx(r, c, K_live)] ^= mc;
                    if (use_5d_wcol) e_wcol[c] ^= gf256_mul_u64_by_u8(mc, weight_u8(r, use_nongeom));
                    if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(mc, weight_u8(c, use_nongeom));
                    if (use_7d_wdiag) e_wdiag[(r + c) % K_live] ^= gf256_mul_u64_by_u8(mc, weight_u8(r, use_nongeom));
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
                    uint64_t oldv = read_word_aosoa(aosoa, n_cblk, r, c);
                    undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                    write_word_aosoa(aosoa, n_cblk, r, c, oldv ^ mr);
                    e_row[r] = 0ULL;
                    e_diag[(r + c) % K_live] ^= mr;
                    e_anti[anti_idx(r, c, K_live)] ^= mr;
                    if (use_5d_wcol) e_wcol[c] ^= gf256_mul_u64_by_u8(mr, weight_u8(r, use_nongeom));
                    if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(mr, weight_u8(c, use_nongeom));
                    if (use_7d_wdiag) e_wdiag[(r + c) % K_live] ^= gf256_mul_u64_by_u8(mr, weight_u8(r, use_nongeom));
                }
                e_col[c] = 0ULL; rem_r = 0; rem_c = 0; progress = 1; break;
            }
        }

        if (!progress && undo_cnt < MAX_UNDO) {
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
                        uint64_t oldv = read_word_aosoa(aosoa, n_cblk, r, c);
                        undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                        write_word_aosoa(aosoa, n_cblk, r, c, oldv ^ md);
                        e_row[r] ^= md; e_col[c] ^= md; e_diag[d] = 0ULL;
                        e_anti[anti_idx(r, c, K_live)] ^= md;
                        if (use_5d_wcol) e_wcol[c] ^= gf256_mul_u64_by_u8(md, weight_u8(r, use_nongeom));
                        if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(md, weight_u8(c, use_nongeom));
                        if (use_7d_wdiag) e_wdiag[d] ^= gf256_mul_u64_by_u8(md, weight_u8(r, use_nongeom));
                        if (e_row[r] == 0ULL) active_r[ri] = active_r[--rem_r];
                        if (e_col[c] == 0ULL) active_c[ci] = active_c[--rem_c];
                        progress = 1;
                    }
                }
            }
        }
        if (progress) continue;

        if (!progress && undo_cnt < MAX_UNDO) {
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
                        uint64_t oldv = read_word_aosoa(aosoa, n_cblk, r, c);
                        undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                        write_word_aosoa(aosoa, n_cblk, r, c, oldv ^ ma);
                        e_row[r] ^= ma; e_col[c] ^= ma;
                        e_diag[(r + c) % K_live] ^= ma; e_anti[a] = 0ULL;
                        if (use_5d_wcol) e_wcol[c] ^= gf256_mul_u64_by_u8(ma, weight_u8(r, use_nongeom));
                        if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(ma, weight_u8(c, use_nongeom));
                        if (use_7d_wdiag) e_wdiag[(r + c) % K_live] ^= gf256_mul_u64_by_u8(ma, weight_u8(r, use_nongeom));
                        if (e_row[r] == 0ULL) active_r[ri] = active_r[--rem_r];
                        if (e_col[c] == 0ULL) active_c[ci] = active_c[--rem_c];
                        progress = 1;
                    }
                }
            }
        }
        if (progress) continue;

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
                uint64_t oldv = read_word_aosoa(aosoa, n_cblk, r, c);
                undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                write_word_aosoa(aosoa, n_cblk, r, c, oldv ^ mr);
                e_row[r] = 0ULL; e_col[c] = 0ULL;
                e_diag[(r + c) % K_live] ^= mr;
                e_anti[anti_idx(r, c, K_live)] ^= mr;
                if (use_5d_wcol) e_wcol[c] ^= gf256_mul_u64_by_u8(mr, weight_u8(r, use_nongeom));
                if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(mr, weight_u8(c, use_nongeom));
                if (use_7d_wdiag) e_wdiag[(r + c) % K_live] ^= gf256_mul_u64_by_u8(mr, weight_u8(r, use_nongeom));
                active_r[ri] = active_r[--rem_r];
                active_c[match_ci] = active_c[--rem_c];
                progress = 1; break;
            }
        }
        if (!progress) break;
    }

    /* Step 5: 4D GF(2) RREF + Step 6/7: 5D/6D/7D Nullspace-Projected GF(2^8) RS Solver (V <= 64, nullity <= 24) */
    if (rem_r > 0 && rem_c > 0) {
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
            uint64_t row_mask[MAX_GF2_EQ];
            uint64_t rhs[MAX_GF2_EQ];
            int32_t n_eq = 0;

            for (int32_t ri = 0; ri < rem_r && n_eq < MAX_GF2_EQ; ++ri) {
                int32_t r = active_r[ri];
                uint64_t mask = 0ULL;
                for (int32_t j = 0; j < V; ++j) if (cand_r[j] == r) mask |= (1ULL << j);
                row_mask[n_eq] = mask; rhs[n_eq] = e_row[r]; n_eq++;
            }
            for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF2_EQ; ++ci) {
                int32_t c = active_c[ci];
                uint64_t mask = 0ULL;
                for (int32_t j = 0; j < V; ++j) if (cand_c[j] == c) mask |= (1ULL << j);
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
                uint64_t mask = 0ULL;
                for (int32_t j = 0; j < V; ++j) if ((cand_r[j] + cand_c[j]) % K_live == d) mask |= (1ULL << j);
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
                uint64_t mask = 0ULL;
                for (int32_t j = 0; j < V; ++j) if (anti_idx(cand_r[j], cand_c[j], K_live) == a) mask |= (1ULL << j);
                row_mask[n_eq] = mask; rhs[n_eq] = e_anti[a]; n_eq++;
            }

            int32_t piv_col[MAX_GF2_VARS];
            uint8_t is_piv[MAX_GF2_VARS];
            memset(is_piv, 0, sizeof(is_piv));
            int32_t rank = 0;
            for (int32_t col = 0; col < V; ++col) {
                uint64_t bit = 1ULL << col;
                int32_t piv = -1;
                for (int32_t e = rank; e < n_eq; ++e) {
                    if (row_mask[e] & bit) { piv = e; break; }
                }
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
                piv_col[rank] = col;
                is_piv[col] = 1;
                rank++;
            }

            int32_t xor_consistent = 1;
            for (int32_t e = rank; e < n_eq; ++e) {
                if (row_mask[e] != 0ULL || rhs[e] != 0ULL) { xor_consistent = 0; break; }
            }

            uint64_t sol[MAX_GF2_VARS];
            int32_t solved_ok = 0;

            if (xor_consistent && rank == V) {
                for (int32_t j = 0; j < V; ++j) sol[j] = rhs[j];
                solved_ok = 1;
                used_gf2 = 1;
            } else if (xor_consistent && use_5d_wcol && rank < V && (V - rank) <= MAX_NULLITY) {
                int32_t free_col[MAX_NULLITY];
                int32_t nullity = 0;
                for (int32_t col = 0; col < V; ++col) {
                    if (!is_piv[col]) free_col[nullity++] = col;
                }

                uint64_t part[MAX_GF2_VARS];
                memset(part, 0, sizeof(part));
                for (int32_t e = 0; e < rank; ++e) part[piv_col[e]] = rhs[e];

                uint64_t null_mask[MAX_NULLITY];
                for (int32_t u = 0; u < nullity; ++u) {
                    uint64_t nm = (1ULL << free_col[u]);
                    for (int32_t e = 0; e < rank; ++e) {
                        if ((row_mask[e] >> free_col[u]) & 1ULL) nm |= (1ULL << piv_col[e]);
                    }
                    null_mask[u] = nm;
                }

                uint8_t M[MAX_BAD * 4][MAX_NULLITY];
                uint64_t y[MAX_BAD * 4];
                int32_t n_eq256 = 0;

                /* 5th-axis column-RS equations */
                for (int32_t ci = 0; ci < rem_c && n_eq256 < MAX_BAD * 4; ++ci) {
                    int32_t c = active_c[ci];
                    uint64_t yc = e_wcol[c];
                    for (int32_t j = 0; j < V; ++j) {
                        if (cand_c[j] == c && part[j] != 0ULL) {
                            yc ^= gf256_mul_u64_by_u8(part[j], weight_u8(cand_r[j], use_nongeom));
                        }
                    }
                    y[n_eq256] = yc;
                    for (int32_t u = 0; u < nullity; ++u) {
                        uint8_t coeff = 0;
                        for (int32_t j = 0; j < V; ++j) {
                            if (cand_c[j] == c && ((null_mask[u] >> j) & 1ULL)) {
                                coeff ^= weight_u8(cand_r[j], use_nongeom);
                            }
                        }
                        M[n_eq256][u] = coeff;
                    }
                    n_eq256++;
                }

                /* 6th-axis symmetric row-RS equations */
                if (use_6d_wrow) {
                    for (int32_t ri = 0; ri < rem_r && n_eq256 < MAX_BAD * 4; ++ri) {
                        int32_t r = active_r[ri];
                        uint64_t yr = e_wrow[r];
                        for (int32_t j = 0; j < V; ++j) {
                            if (cand_r[j] == r && part[j] != 0ULL) {
                                yr ^= gf256_mul_u64_by_u8(part[j], weight_u8(cand_c[j], use_nongeom));
                            }
                        }
                        y[n_eq256] = yr;
                        for (int32_t u = 0; u < nullity; ++u) {
                            uint8_t coeff = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                if (cand_r[j] == r && ((null_mask[u] >> j) & 1ULL)) {
                                    coeff ^= weight_u8(cand_c[j], use_nongeom);
                                }
                            }
                            M[n_eq256][u] = coeff;
                        }
                        n_eq256++;
                    }
                }

                /* 7th-axis diagonal-RS equations */
                if (use_7d_wdiag) {
                    for (int32_t u_d = 0; u_d < n_ud && n_eq256 < MAX_BAD * 4; ++u_d) {
                        int32_t d = uniq_d[u_d];
                        uint64_t yd = e_wdiag[d];
                        for (int32_t j = 0; j < V; ++j) {
                            if ((cand_r[j] + cand_c[j]) % K_live == d && part[j] != 0ULL) {
                                yd ^= gf256_mul_u64_by_u8(part[j], weight_u8(cand_r[j], use_nongeom));
                            }
                        }
                        y[n_eq256] = yd;
                        for (int32_t u = 0; u < nullity; ++u) {
                            uint8_t coeff = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                if ((cand_r[j] + cand_c[j]) % K_live == d && ((null_mask[u] >> j) & 1ULL)) {
                                    coeff ^= weight_u8(cand_r[j], use_nongeom);
                                }
                            }
                            M[n_eq256][u] = coeff;
                        }
                        n_eq256++;
                    }
                }

                int32_t rk256 = 0;
                for (int32_t col = 0; col < nullity; ++col) {
                    int32_t piv = -1;
                    for (int32_t e = rk256; e < n_eq256; ++e) {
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

                    for (int32_t e = 0; e < n_eq256; ++e) {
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
                    for (int32_t e = rk256; e < n_eq256; ++e) {
                        if (y[e] != 0ULL) { gf256_ok = 0; break; }
                    }
                }
                if (gf256_ok) {
                    for (int32_t j = 0; j < V; ++j) sol[j] = part[j];
                    for (int32_t u = 0; u < nullity; ++u) {
                        uint64_t tu = y[u];
                        for (int32_t j = 0; j < V; ++j) {
                            if ((null_mask[u] >> j) & 1ULL) sol[j] ^= tu;
                        }
                    }
                    solved_ok = 1;
                    used_gf256 = 1;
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
                        uint64_t oldv = read_word_aosoa(aosoa, n_cblk, r, c);
                        undo_log[undo_cnt++] = (UndoEntry){r, c, oldv};
                        write_word_aosoa(aosoa, n_cblk, r, c, oldv ^ xj);
                        e_row[r] ^= xj; e_col[c] ^= xj;
                        e_diag[(r + c) % K_live] ^= xj;
                        e_anti[anti_idx(r, c, K_live)] ^= xj;
                        if (use_5d_wcol) e_wcol[c] ^= gf256_mul_u64_by_u8(xj, weight_u8(r, use_nongeom));
                        if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(xj, weight_u8(c, use_nongeom));
                        if (use_7d_wdiag) e_wdiag[(r + c) % K_live] ^= gf256_mul_u64_by_u8(xj, weight_u8(r, use_nongeom));
                    }
                    int32_t new_rem_r = 0;
                    for (int32_t ri = 0; ri < rem_r; ++ri) if (e_row[active_r[ri]] != 0ULL) active_r[new_rem_r++] = active_r[ri];
                    rem_r = new_rem_r;
                    int32_t new_rem_c = 0;
                    for (int32_t ci = 0; ci < rem_c; ++ci) if (e_col[active_c[ci]] != 0ULL) active_c[new_rem_c++] = active_c[ci];
                    rem_c = new_rem_c;
                } else {
                    used_gf2 = 0;
                    used_gf256 = 0;
                }
            }
        }
    }

    int32_t diag_all_zero = 1, anti_all_zero = 1, wcol_all_zero = 1, wrow_all_zero = 1, wdiag_all_zero = 1;
    for (int32_t d = 0; d < K_live; ++d) if (e_diag[d] != 0ULL) { diag_all_zero = 0; break; }
    for (int32_t a = 0; a < K_live; ++a) if (e_anti[a] != 0ULL) { anti_all_zero = 0; break; }
    if (use_5d_wcol) {
        for (int32_t p = 0; p < K_live; ++p) if (e_wcol[p] != 0ULL) { wcol_all_zero = 0; break; }
    }
    if (use_6d_wrow) {
        for (int32_t i = 0; i < N; ++i) if (e_wrow[i] != 0ULL) { wrow_all_zero = 0; break; }
    }
    if (use_7d_wdiag) {
        for (int32_t d = 0; d < K_live; ++d) if (e_wdiag[d] != 0ULL) { wdiag_all_zero = 0; break; }
    }

    int32_t committed = 0;
    if (rem_r == 0 && rem_c == 0 && diag_all_zero && anti_all_zero &&
        wcol_all_zero && wrow_all_zero && wdiag_all_zero && undo_cnt > 0) {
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
        }
    }

    *out_undo_cnt = undo_cnt;
    *out_used_gf2 = used_gf2;
    *out_used_gf256 = used_gf256;
    return committed;
}

int gno_v105_run_7d_lazy_rs(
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
    V105Result *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0 || scrub_interval <= 0) return -1;
    if (tier < 0 || tier > 6 || fault_mode < 0 || fault_mode > 25) return -1;
    if (!X_init || !out) return -1;

    gf256_init_tables();

    const int32_t want_ifma = (tier != 6);
    const int32_t use_5d_gf256 = (tier >= 1);
    const int32_t use_6d_wrow = (tier >= 2);
    const int32_t use_7d_wdiag = (tier >= 3);
    const int32_t is_lazy_7d = (tier == 4 || tier == 5);
    const int32_t use_nongeom = (tier >= 2);
    const int32_t use_regcarry = (tier >= 1 && tier != 6);
    const int32_t auto_omp_v2 = (tier == 5);
    const int32_t is_adaptive = (tier == 5);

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

    size_t aosoa_bytes_alloc = (size_t)N_pad * (size_t)K_pad * sizeof(uint64_t);
    size_t n_bytes_alloc = (size_t)N_pad * sizeof(uint64_t);
    size_t k_bytes_alloc = (size_t)K_pad * sizeof(uint64_t);
    size_t k_diag_bytes_alloc = (size_t)K_diag_stride * sizeof(uint64_t);

    uint64_t * restrict aosoa = (uint64_t *)aligned_alloc(64, aosoa_bytes_alloc);
    uint64_t * restrict row_p = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict wrow_p = use_6d_wrow ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict row_tag_a = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict row_tag_b = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict col_p = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict diag_p = (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc);
    uint64_t * restrict anti_p = (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc);
    uint64_t * restrict wcol_p = use_5d_gf256 ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict wdiag_p = use_7d_wdiag ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;

    uint64_t * restrict e_row = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict e_wrow = use_6d_wrow ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict e_col = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict e_diag = (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc);
    uint64_t * restrict e_anti = (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc);
    uint64_t * restrict e_wcol = use_5d_gf256 ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict e_wdiag = use_7d_wdiag ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint8_t * restrict tag_bad_row = (uint8_t *)aligned_alloc(64, round_up_64((size_t)N));

    uint64_t * restrict bak_e_row = is_lazy_7d ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict bak_e_col = is_lazy_7d ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict bak_e_diag = is_lazy_7d ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint64_t * restrict bak_e_anti = is_lazy_7d ? (uint64_t *)aligned_alloc(64, k_diag_bytes_alloc) : NULL;
    uint64_t * restrict bak_e_wcol = is_lazy_7d ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;

    uint64_t * restrict scrub_rp = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict scrub_wrow = use_6d_wrow ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict scrub_tag_a = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict scrub_tag_b = (uint64_t *)aligned_alloc(64, n_bytes_alloc);

    uint64_t * restrict KL_a = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict KH_a = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict Kpad_a = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict KL0_a = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict KL1_a = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict KH0_a = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict KH1_a = (uint64_t *)aligned_alloc(64, k_bytes_alloc);

    uint64_t * restrict KL_b = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict KH_b = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict Kpad_b = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict KL0_b = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict KL1_b = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict KH0_b = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict KH1_b = (uint64_t *)aligned_alloc(64, k_bytes_alloc);

    uint64_t * restrict stale_row = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict tl_diag_xor_buf = (uint64_t *)aligned_alloc(64, (size_t)eff_threads * k_diag_bytes_alloc);
    uint64_t * restrict tl_anti_xor_buf = (uint64_t *)aligned_alloc(64, (size_t)eff_threads * k_diag_bytes_alloc);
    uint64_t * restrict tl_wdiag_xor_buf = use_7d_wdiag ? (uint64_t *)aligned_alloc(64, (size_t)eff_threads * k_diag_bytes_alloc) : NULL;

#if defined(__AVX512F__) && defined(__AVX512IFMA__)
    __m512i * restrict e_col_vec_all = want_ifma
        ? (__m512i *)aligned_alloc(64, (size_t)eff_threads * (size_t)K_pad * sizeof(__m512i))
        : NULL;
    __m512i * restrict e_wcol_vec_all = (want_ifma && use_5d_gf256)
        ? (__m512i *)aligned_alloc(64, (size_t)eff_threads * (size_t)K_pad * sizeof(__m512i))
        : NULL;
    int32_t avx512_used = want_ifma ? 1 : 0;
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
    if (wrow_p) memset(wrow_p, 0, n_bytes_alloc);
    memset(row_tag_a, 0, n_bytes_alloc);
    memset(row_tag_b, 0, n_bytes_alloc);
    memset(col_p, 0, k_bytes_alloc);
    memset(diag_p, 0, k_diag_bytes_alloc);
    memset(anti_p, 0, k_diag_bytes_alloc);
    if (wcol_p) memset(wcol_p, 0, k_bytes_alloc);
    if (wdiag_p) memset(wdiag_p, 0, k_diag_bytes_alloc);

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

    uint64_t k0_a = secret_k0;
    uint64_t k1_a = secret_k1;
    uint64_t k0_b = secret_k0 ^ KEY_B_XOR0;
    uint64_t k1_b = secret_k1 ^ KEY_B_XOR1;

    derive_m61_keys(k0_a, k1_a, N, K_live, KL_a, KH_a, Kpad_a, KL0_a, KL1_a, KH0_a, KH1_a);
    derive_m61_keys(k0_b, k1_b, N, K_live, KL_b, KH_b, Kpad_b, KL0_b, KL1_b, KH0_b, KH1_b);
    aosoa_pass_dual_scalar(
        aosoa, N, K_live, n_rblk, n_cblk,
        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
        row_p, wrow_p, row_tag_a, row_tag_b, col_p, diag_p, anti_p, wcol_p, wdiag_p, use_nongeom
    );

    uint64_t ecc_meta_bytes = (uint64_t)N * 24ULL + (uint64_t)K_live * 24ULL;
    if (use_5d_gf256) ecc_meta_bytes += (uint64_t)K_live * 8ULL;
    if (use_6d_wrow) ecc_meta_bytes += (uint64_t)N * 8ULL;
    if (use_7d_wdiag) ecc_meta_bytes += (uint64_t)K_live * 8ULL;

    uint64_t fast_meta_bytes = is_lazy_7d
        ? ((uint64_t)N * 24ULL + (uint64_t)K_live * 32ULL)
        : ecc_meta_bytes;

    uint64_t traffic_bytes = 0ULL;
    int32_t faults_repaired = 0;
    int32_t burst_events_repaired = 0;
    int32_t uncorrectable_detected = 0;
    int32_t gf2_solves = 0;
    int32_t gf256_solves = 0;
    int32_t escalations_7d = 0;
    int32_t scrub_count = 0;
    int32_t rekey_count = 0;

    int32_t cur_iv = init_iv;
    int32_t epochs_since_scrub = 0;
    int32_t clean_streak = 0;
    int32_t inject_ep = (epochs >= 8) ? (epochs / 2) : (epochs - 1);

    uint64_t stale_rp = 0ULL, stale_wrow = 0ULL, stale_tag_a = 0ULL, stale_tag_b = 0ULL;
    int32_t stale_captured = 0;

    double t0 = now_us();

    for (int32_t ep = 0; ep < epochs; ++ep) {
        if (!avx512_used) {
            epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
            rekey_count++;
            traffic_bytes += (uint64_t)N * 32ULL;
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = (ep * dirty_per_epoch + m) % K_live;
                uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
                uint64_t col_acc = 0ULL, wcol_acc = 0ULL;
                dirty_col_update_aosoa_scalar(
                    aosoa, row_p, wrow_p, row_tag_a, row_tag_b, diag_p, anti_p, wdiag_p,
                    N, K_live, n_rblk, n_cblk, p, base,
                    KL_a[p], KH_a[p], KL_b[p], KH_b[p],
                    use_5d_gf256, use_nongeom, &col_acc, &wcol_acc
                );
                col_p[p] ^= col_acc;
                if (use_5d_gf256) wcol_p[p] ^= wcol_acc;
                traffic_bytes += (uint64_t)N * 16ULL;
            }
        } else {
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
            epoch_rekey_and_dirty_aosoa_avx512(
                aosoa, row_p, wrow_p, row_tag_a, row_tag_b, Kpad_a, Kpad_b,
                col_p, diag_p, anti_p, wcol_p, wdiag_p,
                KL_a, KH_a, KL_b, KH_b, N, K_live, n_rblk, n_cblk,
                ep, dirty_per_epoch, k1_a, k1_b,
                tl_diag_xor_buf, tl_anti_xor_buf, tl_wdiag_xor_buf, K_diag_stride, use_nongeom
            );
#endif
            rekey_count++;
            traffic_bytes += (uint64_t)N * 32ULL + dirty_work_bytes;
        }

        /* 2. Fault / Adversarial Injection */
        if (fault_mode == 12) {
            int32_t r1 = N / 3;
            if (ep == 2) {
                for (int32_t p = 0; p < K_live; ++p) stale_row[p] = read_word_aosoa(aosoa, n_cblk, r1, p);
                stale_rp = row_p[r1];
                if (use_6d_wrow) stale_wrow = wrow_p[r1];
                stale_tag_a = row_tag_a[r1];
                stale_tag_b = row_tag_b[r1];
                stale_captured = 1;
            } else if (ep == inject_ep && stale_captured) {
                for (int32_t p = 0; p < K_live; ++p) {
                    uint64_t curr_val = read_word_aosoa(aosoa, n_cblk, r1, p);
                    uint64_t stale_val = stale_row[p];
                    uint64_t diff = curr_val ^ stale_val;
                    write_word_aosoa(aosoa, n_cblk, r1, p, stale_val);
                    col_p[p] ^= diff;
                    diag_p[(r1 + p) % K_live] ^= diff;
                    anti_p[anti_idx(r1, p, K_live)] ^= diff;
                    if (use_5d_gf256) wcol_p[p] ^= gf256_mul_u64_by_u8(diff, weight_u8(r1, use_nongeom));
                    if (use_7d_wdiag) wdiag_p[(r1 + p) % K_live] ^= gf256_mul_u64_by_u8(diff, weight_u8(r1, use_nongeom));
                }
                row_p[r1] = stale_rp;
                if (use_6d_wrow) wrow_p[r1] = stale_wrow;
                row_tag_a[r1] = stale_tag_a;
                row_tag_b[r1] = stale_tag_b;
            }
        } else if (fault_mode >= 1 && fault_mode <= 24 && ep == inject_ep) {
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
                xor_word_aosoa(aosoa, n_cblk, r1, (c0 + 2 < K_live) ? (c0 + 2) : c1, 0xA5A5F00D12345678ULL);
            } else if (fault_mode == 2) {
                int32_t ca = c0, cb_i = (c0 + 5) % K_live;
                if (cb_i == ca) cb_i = (ca + 1) % K_live;
                xor_word_aosoa(aosoa, n_cblk, r1, ca, 0xA5A5F00D12345678ULL);
                xor_word_aosoa(aosoa, n_cblk, r1, cb_i, 0x13579BDF2468ACE0ULL);
            } else if (fault_mode == 3) {
                int32_t wcnt = (K_live - c0 >= 8) ? 8 : (K_live - c0);
                uint64_t xsum = 0ULL;
                for (int32_t k = 0; k < wcnt; ++k) {
                    uint64_t m = nonzero_mask(0x1122334455667788ULL ^ (uint64_t)(k + 1));
                    if (k == wcnt - 1 && (xsum ^ m) == 0ULL) m ^= 1ULL;
                    xsum ^= m;
                    xor_word_aosoa(aosoa, n_cblk, r1, c0 + k, m);
                }
            } else if (fault_mode == 4) {
                xor_word_aosoa(aosoa, n_cblk, r1, c1, 0x1111222233334444ULL);
                xor_word_aosoa(aosoa, n_cblk, r1, c2, 0x5555666677778888ULL);
                xor_word_aosoa(aosoa, n_cblk, r2, c1, 0x9999AAAABBBBCCCCULL);
                xor_word_aosoa(aosoa, n_cblk, r2, c2, 0xDDDDEEEEFFFF1234ULL);
            } else if (fault_mode == 10) {
                xor_word_aosoa(aosoa, n_cblk, r1, c1, (1ULL << 63));
                xor_word_aosoa(aosoa, n_cblk, r1, c2, (1ULL << 63));
            } else if (fault_mode == 11) {
                row_tag_a[r1] = add_m61(row_tag_a[r1], 1ULL);
            } else if (fault_mode == 13) {
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hr1 = (hr0 + 1) % N, hr2 = (hr0 + 3) % N;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t hc1 = (hc0 + 1) % K_live, hc2 = (hc0 + 3) % K_live;
                xor_word_aosoa(aosoa, n_cblk, hr0, hc1, nonzero_mask(0x6101ULL));
                xor_word_aosoa(aosoa, n_cblk, hr0, hc2, nonzero_mask(0x6102ULL));
                xor_word_aosoa(aosoa, n_cblk, hr1, hc0, nonzero_mask(0x6103ULL));
                xor_word_aosoa(aosoa, n_cblk, hr1, hc2, nonzero_mask(0x6104ULL));
                xor_word_aosoa(aosoa, n_cblk, hr2, hc0, nonzero_mask(0x6105ULL));
                xor_word_aosoa(aosoa, n_cblk, hr2, hc1, nonzero_mask(0x6106ULL));
            } else if (fault_mode == 14) {
                static const int32_t dr[10] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
                static const int32_t dc[10] = {2, 3, 3, 4, 0, 4, 0, 1, 1, 2};
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t k = 0; k < 10; ++k) {
                    xor_word_aosoa(aosoa, n_cblk, (hr0 + dr[k]) % N, (hc0 + dc[k]) % K_live,
                                   nonzero_mask(0x7101000000000000ULL ^ ((uint64_t)(k + 1) * 0x9E3779B97F4A7C15ULL)));
                }
            } else if (fault_mode == 15) {
                static const int32_t dr[8] = {0, 0, 1, 1, 2, 2, 3, 3};
                static const int32_t dc[8] = {1, 2, 0, 3, 0, 3, 1, 2};
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t k = 0; k < 8; ++k) {
                    xor_word_aosoa(aosoa, n_cblk, (hr0 + dr[k]) % N, (hc0 + dc[k]) % K_live,
                                   nonzero_mask(0x8101000000000000ULL ^ ((uint64_t)(k + 1) * 0xBF58476D1CE4E5B9ULL)));
                }
            } else if (fault_mode == 16) {
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t r = 0; r < 4; ++r) {
                    for (int32_t c = 0; c < 5; ++c) {
                        if ((r == 0 || r == 3) && (c == 0 || c == 4)) continue;
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (hc0 + c) % K_live,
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
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (hc0 + c) % K_live,
                                       nonzero_mask(0xA201122334455667ULL ^ ((uint64_t)(++k) * 0xBF58476D1CE4E5B9ULL)));
                    }
                }
            } else if (fault_mode == 18) {
                int32_t hr0 = (N >= 16) ? 8 : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t r = 0; r < 5; ++r) {
                    for (int32_t c = 0; c < 5; ++c) {
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (hc0 + c) % K_live,
                                       nonzero_mask(0xB301122334455667ULL ^ ((uint64_t)(++k) * 0x9E3779B97F4A7C15ULL)));
                    }
                }
            } else if (fault_mode == 19) {
                int32_t hr0 = (N >= 16) ? 8 : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t r = 0; r < 5; ++r) {
                    for (int32_t c = 0; c < 6; ++c) {
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (hc0 + c) % K_live,
                                       nonzero_mask(0xC401122334455667ULL ^ ((uint64_t)(++k) * 0xBF58476D1CE4E5B9ULL)));
                    }
                }
            } else if (fault_mode == 20) {
                int32_t hr0 = (N >= 16) ? 8 : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t r = 0; r < 6; ++r) {
                    for (int32_t c = 0; c < 5; ++c) {
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (hc0 + c) % K_live,
                                       nonzero_mask(0xD501122334455667ULL ^ ((uint64_t)(++k) * 0x94D049BB133111EBULL)));
                    }
                }
            } else if (fault_mode == 21) {
                /* 6x6 dense 36w (v10.4 FAIL 34/36 -> v10.5 7D PASS 36/36) */
                int32_t hr0 = (N >= 16) ? 8 : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t r = 0; r < 6; ++r) {
                    for (int32_t c = 0; c < 6; ++c) {
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (hc0 + c) % K_live,
                                       nonzero_mask(0xE601122334455667ULL ^ ((uint64_t)(++k) * 0x9E3779B97F4A7C15ULL)));
                    }
                }
            } else if (fault_mode == 22) {
                /* 7x7 dense 49w (nullity=16, V=49 -> v10.5 7D PASS 49/49) */
                int32_t hr0 = (N >= 16) ? 8 : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t r = 0; r < 7; ++r) {
                    for (int32_t c = 0; c < 7; ++c) {
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (hc0 + c) % K_live,
                                       nonzero_mask(0xF701122334455667ULL ^ ((uint64_t)(++k) * 0xBF58476D1CE4E5B9ULL)));
                    }
                }
            } else if (fault_mode == 23) {
                /* 7x8 dense 56w (nullity=20, V=56 -> v10.5 7D PASS 56/56) */
                int32_t hr0 = (N >= 16) ? 8 : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t r = 0; r < 7; ++r) {
                    for (int32_t c = 0; c < 8; ++c) {
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (hc0 + c) % K_live,
                                       nonzero_mask(0x1801122334455667ULL ^ ((uint64_t)(++k) * 0x94D049BB133111EBULL)));
                    }
                }
            } else if (fault_mode == 24) {
                /* 8x8 dense 64w (nullity=25, rank=24/25 -> STRICT REJECT) */
                int32_t hr0 = (N >= 16) ? 8 : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                int32_t k = 0;
                for (int32_t r = 0; r < 8; ++r) {
                    for (int32_t c = 0; c < 8; ++c) {
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (hc0 + c) % K_live,
                                       nonzero_mask(0x2901122334455667ULL ^ ((uint64_t)(++k) * 0x9E3779B97F4A7C15ULL)));
                    }
                }
            }
        } else if (fault_mode == 25 && ep >= 7 && ep < 15) {
            /* Mixed 7D 6x6/7x7/7x8 storm: 2*(25 + 36 + 49 + 56) = 332 corrupted words across 8 epochs */
            int32_t k = ep - 7;
            int32_t c_base = (k * 8) % (K_live >= 64 ? 64 : K_live);
            int32_t hr0 = (8 + k * 7) % (N >= 16 ? (N - 8) : 1);
            if (k == 0 || k == 4) {
                int32_t cnt = 0;
                for (int32_t r = 0; r < 5; ++r) {
                    for (int32_t c = 0; c < 5; ++c) {
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (c_base + c) % K_live,
                                       nonzero_mask(0xB301000000000000ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(++cnt) * 0x9E3779B97F4A7C15ULL)));
                    }
                }
            } else if (k == 1 || k == 5) {
                int32_t cnt = 0;
                for (int32_t r = 0; r < 6; ++r) {
                    for (int32_t c = 0; c < 6; ++c) {
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (c_base + c) % K_live,
                                       nonzero_mask(0xE601000000000000ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(++cnt) * 0xBF58476D1CE4E5B9ULL)));
                    }
                }
            } else if (k == 2 || k == 6) {
                int32_t cnt = 0;
                for (int32_t r = 0; r < 7; ++r) {
                    for (int32_t c = 0; c < 7; ++c) {
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (c_base + c) % K_live,
                                       nonzero_mask(0xF701000000000000ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(++cnt) * 0x94D049BB133111EBULL)));
                    }
                }
            } else {
                int32_t cnt = 0;
                for (int32_t r = 0; r < 7; ++r) {
                    for (int32_t c = 0; c < 8; ++c) {
                        xor_word_aosoa(aosoa, n_cblk, (hr0 + r) % N, (c_base + c) % K_live,
                                       nonzero_mask(0x1801000000000000ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(++cnt) * 0x9E3779B97F4A7C15ULL)));
                    }
                }
            }
        }

        /* 3. Fused Single-Pass Scrub (5D Fast-Path when is_lazy_7d, or Eager 6D/7D) */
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

            const int32_t scan_6d = (use_6d_wrow && !is_lazy_7d);
            const int32_t scan_7d = (use_7d_wdiag && !is_lazy_7d);

            int32_t bad_rows[MAX_BAD];
            int32_t bad_cols[MAX_BAD];
            int32_t bad_r_cnt = 0, bad_c_cnt = 0, bad_d_cnt = 0, bad_a_cnt = 0;
            int32_t bad_wc_cnt = 0, bad_wr_cnt = 0, bad_wd_cnt = 0, bad_tag_cnt = 0;

            if (avx512_used) {
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
                aosoa_pass_dual_avx512(
                    aosoa, N, K_live, n_rblk, n_cblk,
                    KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                    KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
                    e_col_vec_all, e_wcol_vec_all,
                    tl_diag_xor_buf, tl_anti_xor_buf, tl_wdiag_xor_buf,
                    K_pad, K_diag_stride,
                    scrub_rp, scan_6d ? scrub_wrow : NULL, scrub_tag_a, scrub_tag_b,
                    e_col, e_diag, e_anti, e_wcol, scan_7d ? e_wdiag : NULL,
                    use_nongeom, use_regcarry, cur_scrub_threads
                );
#endif
            } else {
                (void)cur_scrub_threads;
                aosoa_pass_dual_scalar(
                    aosoa, N, K_live, n_rblk, n_cblk,
                    KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                    scrub_rp, scan_6d ? scrub_wrow : NULL, scrub_tag_a, scrub_tag_b,
                    e_col, e_diag, e_anti, e_wcol, scan_7d ? e_wdiag : NULL, use_nongeom
                );
            }

            for (int32_t i = 0; i < N; ++i) {
                uint64_t syn = scrub_rp[i] ^ row_p[i];
                e_row[i] = syn;
                if (syn != 0ULL) {
                    if (bad_r_cnt < MAX_BAD) bad_rows[bad_r_cnt] = i;
                    bad_r_cnt++;
                }
                if (scan_6d) {
                    uint64_t wsyn = scrub_wrow[i] ^ wrow_p[i];
                    e_wrow[i] = wsyn;
                    if (wsyn != 0ULL) bad_wr_cnt++;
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
            for (int32_t d = 0; d < K_live; ++d) {
                e_diag[d] ^= diag_p[d];
                if (e_diag[d] != 0ULL) bad_d_cnt++;
            }
            for (int32_t a = 0; a < K_live; ++a) {
                e_anti[a] ^= anti_p[a];
                if (e_anti[a] != 0ULL) bad_a_cnt++;
            }
            if (use_5d_gf256) {
                for (int32_t p = 0; p < K_live; ++p) {
                    e_wcol[p] ^= wcol_p[p];
                    if (e_wcol[p] != 0ULL) bad_wc_cnt++;
                }
            }
            if (scan_7d) {
                for (int32_t d = 0; d < K_live; ++d) {
                    e_wdiag[d] ^= wdiag_p[d];
                    if (e_wdiag[d] != 0ULL) bad_wd_cnt++;
                }
            }
            traffic_bytes += state_bytes + fast_meta_bytes;

            int32_t anomaly_seen = (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_d_cnt > 0 ||
                                    bad_a_cnt > 0 || bad_wc_cnt > 0 || bad_wr_cnt > 0 ||
                                    bad_wd_cnt > 0 || bad_tag_cnt > 0);
            if (anomaly_seen) {
                if (bad_r_cnt > 0 && bad_c_cnt > 0 && bad_r_cnt <= MAX_BAD && bad_c_cnt <= MAX_BAD) {
                    if (is_lazy_7d) {
                        memcpy(bak_e_row, e_row, (size_t)N * sizeof(uint64_t));
                        memcpy(bak_e_col, e_col, (size_t)K_live * sizeof(uint64_t));
                        memcpy(bak_e_diag, e_diag, (size_t)K_live * sizeof(uint64_t));
                        memcpy(bak_e_anti, e_anti, (size_t)K_live * sizeof(uint64_t));
                        memcpy(bak_e_wcol, e_wcol, (size_t)K_live * sizeof(uint64_t));
                    }

                    UndoEntry undo_log[MAX_UNDO];
                    int32_t undo_cnt = 0;
                    int32_t used_gf2_this_scrub = 0;
                    int32_t used_gf256_this_scrub = 0;

                    int32_t committed = attempt_peel_and_solve(
                        aosoa, N, K_live, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                        row_tag_a, row_tag_b, tag_bad_row, bad_tag_cnt,
                        e_row, e_col, e_diag, e_anti, e_wcol,
                        scan_6d ? e_wrow : NULL, scan_7d ? e_wdiag : NULL,
                        bad_rows, bad_r_cnt, bad_cols, bad_c_cnt,
                        use_5d_gf256, scan_6d, scan_7d, use_nongeom,
                        undo_log, &undo_cnt, &used_gf2_this_scrub, &used_gf256_this_scrub
                    );

                    if (!committed && is_lazy_7d) {
                        /* Rollback partial 5D attempt and escalate on-demand to 7D wrow+wdiag pass */
                        for (int32_t u = undo_cnt - 1; u >= 0; --u) {
                            write_word_aosoa(aosoa, n_cblk, undo_log[u].r, undo_log[u].c, undo_log[u].old_val);
                        }
                        memcpy(e_row, bak_e_row, (size_t)N * sizeof(uint64_t));
                        memcpy(e_col, bak_e_col, (size_t)K_live * sizeof(uint64_t));
                        memcpy(e_diag, bak_e_diag, (size_t)K_live * sizeof(uint64_t));
                        memcpy(e_anti, bak_e_anti, (size_t)K_live * sizeof(uint64_t));
                        memcpy(e_wcol, bak_e_wcol, (size_t)K_live * sizeof(uint64_t));

                        escalations_7d++;
                        if (avx512_used) {
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
                            aosoa_pass_wrow_wdiag_only_avx512(
                                aosoa, N, K_live, n_rblk, n_cblk,
                                tl_wdiag_xor_buf, scrub_wrow, e_wdiag,
                                use_nongeom, use_regcarry
                            );
#endif
                        } else {
                            aosoa_pass_wrow_wdiag_only_scalar(
                                aosoa, N, K_live, n_rblk, n_cblk,
                                scrub_wrow, e_wdiag, use_nongeom
                            );
                        }
                        for (int32_t i = 0; i < N; ++i) e_wrow[i] = scrub_wrow[i] ^ wrow_p[i];
                        for (int32_t d = 0; d < K_live; ++d) e_wdiag[d] ^= wdiag_p[d];
                        traffic_bytes += state_bytes + (uint64_t)N * 8ULL + (uint64_t)K_live * 8ULL;

                        undo_cnt = 0;
                        used_gf2_this_scrub = 0;
                        used_gf256_this_scrub = 0;
                        committed = attempt_peel_and_solve(
                            aosoa, N, K_live, n_cblk,
                            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                            row_tag_a, row_tag_b, tag_bad_row, bad_tag_cnt,
                            e_row, e_col, e_diag, e_anti, e_wcol, e_wrow, e_wdiag,
                            bad_rows, bad_r_cnt, bad_cols, bad_c_cnt,
                            1, 1, 1, use_nongeom,
                            undo_log, &undo_cnt, &used_gf2_this_scrub, &used_gf256_this_scrub
                        );
                    }

                    if (committed) {
                        faults_repaired += undo_cnt;
                        burst_events_repaired++;
                        if (used_gf2_this_scrub) gf2_solves++;
                        if (used_gf256_this_scrub) gf256_solves++;
                    } else {
                        for (int32_t u = undo_cnt - 1; u >= 0; --u) {
                            write_word_aosoa(aosoa, n_cblk, undo_log[u].r, undo_log[u].c, undo_log[u].old_val);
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
    for (int32_t i = 0; i < N; ++i) {
        size_t rb = (size_t)(i >> 3), r = (size_t)(i & 7);
        size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
        for (int32_t p = 0; p < K_live; ++p) {
            size_t cb = (size_t)(p >> 3), c = (size_t)(p & 7);
            h = splitmix64(h ^ aosoa[rb_base + cb * 64ULL + c * 8ULL]);
        }
    }

    free(aosoa); free(row_p); free(wrow_p); free(row_tag_a); free(row_tag_b);
    free(col_p); free(diag_p); free(anti_p); free(wcol_p); free(wdiag_p);
    free(e_row); free(e_wrow); free(e_col); free(e_diag); free(e_anti); free(e_wcol); free(e_wdiag);
    free(tag_bad_row);
    free(bak_e_row); free(bak_e_col); free(bak_e_diag); free(bak_e_anti); free(bak_e_wcol);
    free(scrub_rp); free(scrub_wrow); free(scrub_tag_a); free(scrub_tag_b);
    free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
    free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
    free(stale_row); free(tl_diag_xor_buf); free(tl_anti_xor_buf); free(tl_wdiag_xor_buf);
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
    out->escalations_7d = escalations_7d;
    out->scrub_count = scrub_count;
    out->rekey_count = rekey_count;
    out->avx512_ifma_used = avx512_used;
    out->gfni_used = gfni_used;
    out->regcarry_used = (avx512_used && use_regcarry) ? 1 : 0;
    out->wcol_5d_used = use_5d_gf256;
    out->wrow_6d_used = use_6d_wrow;
    out->wdiag_7d_used = use_7d_wdiag;
    out->lazy_7d_used = is_lazy_7d;
    out->nongeom_weights_used = use_nongeom;
    out->auto_omp_v2_used = auto_omp_v2;
    out->threads_used = threads_used;
    out->auth_bits = 122;
    return 0;
}
