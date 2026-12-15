                    while (rem_r > 0 && rem_c > 0) {
                        int32_t progress = 0;

                        /* Step 1a: Unique Syndrome Match (3D/4D-verified when enabled) */
                        for (int32_t ri = 0; ri < rem_r; ++ri) {
                            int32_t r = active_r[ri];
                            uint64_t mr = e_row[r];
                            int32_t cnt_r = 0;
                            for (int32_t ri2 = 0; ri2 < rem_r; ++ri2) {
                                if (e_row[active_r[ri2]] == mr) cnt_r++;
                            }
                            if (cnt_r != 1) continue;

                            int32_t cnt_c = 0;
                            int32_t match_ci = -1;
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                if (e_col[active_c[ci]] == mr) {
                                    cnt_c++;
                                    match_ci = ci;
                                }
                            }
                            if (cnt_c == 1 && undo_cnt < MAX_UNDO) {
                                int32_t c = active_c[match_ci];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                if (use_3d_diag && e_diag[(r + c) % K_live] != mr) continue;
                                if (use_4d_anti && e_anti[anti_idx(r, c, K_live)] != mr) continue;
                                uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                undo_log[undo_cnt].r = r;
                                undo_log[undo_cnt].c = c;
                                undo_log[undo_cnt].old_val = oldv;
                                undo_cnt++;
                                write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                e_row[r] = 0ULL;
                                e_col[c] = 0ULL;
                                if (use_3d_diag) e_diag[(r + c) % K_live] ^= mr;
                                if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mr;
                                if (use_5d_rs) e_rs_row[r] ^= gf256_mul64(mr, alpha_col[c]);
                                if (use_6d_col_rs) e_rs_col[c] ^= gf256_mul64(mr, beta_row[r]);
                                active_r[ri] = active_r[--rem_r];
                                active_c[match_ci] = active_c[--rem_c];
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
                                int32_t c = active_c[ci];
                                xsum ^= e_col[c];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) any_peeled = 1;
                            }
                            if (!any_peeled && xsum == e_row[r] && undo_cnt + rem_c <= MAX_UNDO) {
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    int32_t c = active_c[ci];
                                    uint64_t mc = e_col[c];
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt].r = r;
                                    undo_log[undo_cnt].c = c;
                                    undo_log[undo_cnt].old_val = oldv;
                                    undo_cnt++;
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mc);
                                    e_col[c] = 0ULL;
                                    if (use_3d_diag) e_diag[(r + c) % K_live] ^= mc;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mc;
                                    if (use_5d_rs) e_rs_row[r] ^= gf256_mul64(mc, alpha_col[c]);
                                    if (use_6d_col_rs) e_rs_col[c] ^= gf256_mul64(mc, beta_row[r]);
                                }
                                e_row[r] = 0ULL;
                                rem_r = 0;
                                rem_c = 0;
                                progress = 1;
                                break;
                            }
                        }

                        /* Step 3: Vertical Single-Column Burst Collapse */
                        if (rem_c == 1 && rem_r >= 1) {
                            int32_t c = active_c[0];
                            uint64_t xsum = 0ULL;
                            int32_t any_peeled = 0;
                            for (int32_t ri = 0; ri < rem_r; ++ri) {
                                int32_t r = active_r[ri];
                                xsum ^= e_row[r];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) any_peeled = 1;
                            }
                            if (!any_peeled && xsum == e_col[c] && undo_cnt + rem_r <= MAX_UNDO) {
                                for (int32_t ri = 0; ri < rem_r; ++ri) {
                                    int32_t r = active_r[ri];
                                    uint64_t mr = e_row[r];
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt].r = r;
                                    undo_log[undo_cnt].c = c;
                                    undo_log[undo_cnt].old_val = oldv;
                                    undo_cnt++;
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                    e_row[r] = 0ULL;
                                    if (use_3d_diag) e_diag[(r + c) % K_live] ^= mr;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mr;
                                if (use_5d_rs) e_rs_row[r] ^= gf256_mul64(mr, alpha_col[c]);
                                if (use_6d_col_rs) e_rs_col[c] ^= gf256_mul64(mr, beta_row[r]);
                                }
                                e_col[c] = 0ULL;
                                rem_r = 0;
                                rem_c = 0;
                                progress = 1;
                                break;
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
                                        int32_t r2 = active_r[ri2];
                                        for (int32_t ci2 = 0; ci2 < rem_c && d_cnt <= 1; ++ci2) {
                                            int32_t c2 = active_c[ci2];
                                            if ((r2 + c2) % K_live == d &&
                                                !is_already_peeled(undo_log, undo_cnt, r2, c2)) {
                                                d_cnt++;
                                            }
                                        }
                                    }

                                    if (d_cnt == 1) {
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt].r = r;
                                        undo_log[undo_cnt].c = c;
                                        undo_log[undo_cnt].old_val = oldv;
                                        undo_cnt++;
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ md);
                                        e_row[r] ^= md;
                                        e_col[c] ^= md;
                                        e_diag[d] = 0ULL;
                                        if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= md;
                                        if (use_5d_rs) e_rs_row[r] ^= gf256_mul64(md, alpha_col[c]);
                                        if (use_6d_col_rs) e_rs_col[c] ^= gf256_mul64(md, beta_row[r]);
                                        if (e_row[r] == 0ULL) {
                                            active_r[ri] = active_r[--rem_r];
                                        }
                                        if (e_col[c] == 0ULL) {
                                            active_c[ci] = active_c[--rem_c];
                                        }
                                        progress = 1;
                                    }
                                }
                            }
                        }
                        if (progress) continue;

                        /* Step 4b: 4D Anti-Diagonal Peel (NEW in v10.2!) */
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
                                        int32_t r2 = active_r[ri2];
                                        for (int32_t ci2 = 0; ci2 < rem_c && a_cnt <= 1; ++ci2) {
                                            int32_t c2 = active_c[ci2];
                                            if (anti_idx(r2, c2, K_live) == a &&
                                                !is_already_peeled(undo_log, undo_cnt, r2, c2)) {
                                                a_cnt++;
                                            }
                                        }
                                    }

                                    if (a_cnt == 1) {
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt].r = r;
                                        undo_log[undo_cnt].c = c;
                                        undo_log[undo_cnt].old_val = oldv;
                                        undo_cnt++;
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ ma);
                                        e_row[r] ^= ma;
                                        e_col[c] ^= ma;
                                        e_diag[(r + c) % K_live] ^= ma;
                                        e_anti[a] = 0ULL;
                                        if (use_5d_rs) e_rs_row[r] ^= gf256_mul64(ma, alpha_col[c]);
                                        if (use_6d_col_rs) e_rs_col[c] ^= gf256_mul64(ma, beta_row[r]);
                                        if (e_row[r] == 0ULL) {
                                            active_r[ri] = active_r[--rem_r];
                                        }
                                        if (e_col[c] == 0ULL) {
                                            active_c[ci] = active_c[--rem_c];
                                        }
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
                                for (int32_t ri2 = 0; ri2 < rem_r; ++ri2) {
                                    if (e_row[active_r[ri2]] == mr) cnt_r++;
                                }
                                if (cnt_r != 1) continue;

                                int32_t cnt_c = 0;
                                int32_t match_ci = -1;
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    if (e_col[active_c[ci]] == mr) {
                                        cnt_c++;
                                        match_ci = ci;
                                    }
                                }
                                if (cnt_c == 1 && undo_cnt < MAX_UNDO) {
                                    int32_t c = active_c[match_ci];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                    undo_log[undo_cnt].r = r;
                                    undo_log[undo_cnt].c = c;
                                    undo_log[undo_cnt].old_val = oldv;
                                    undo_cnt++;
                                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ mr);
                                    e_row[r] = 0ULL;
                                    e_col[c] = 0ULL;
                                    e_diag[(r + c) % K_live] ^= mr;
                                    if (use_4d_anti) e_anti[anti_idx(r, c, K_live)] ^= mr;
                                if (use_5d_rs) e_rs_row[r] ^= gf256_mul64(mr, alpha_col[c]);
                                if (use_6d_col_rs) e_rs_col[c] ^= gf256_mul64(mr, beta_row[r]);
                                    active_r[ri] = active_r[--rem_r];
                                    active_c[match_ci] = active_c[--rem_c];
                                    progress = 1;
                                    break;
                                }
                            }
                        }


                        /* Step 4c (NEW in v10.4!): O(1) Degree-2 Row-RS Vandermonde Peeling */
                        if (!progress && use_5d_rs && undo_cnt + 2 <= MAX_UNDO) {
                            for (int32_t ri = 0; ri < rem_r && !progress; ++ri) {
                                int32_t r = active_r[ri];
                                int32_t c_idx[2];
                                int32_t deg = 0;
                                for (int32_t ci = 0; ci < rem_c; ++ci) {
                                    int32_t c = active_c[ci];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    int32_t d = (r + c) % K_live;
                                    int32_t a = anti_idx(r, c, K_live);
                                    if (e_diag[d] != 0ULL && e_anti[a] != 0ULL) {
                                        if (deg < 2) c_idx[deg] = ci;
                                        deg++;
                                        if (deg > 2) break;
                                    }
                                }
                                if (deg == 2) {
                                    int32_t c1 = active_c[c_idx[0]];
                                    int32_t c2 = active_c[c_idx[1]];
                                    uint8_t a1 = alpha_col[c1];
                                    uint8_t a2 = alpha_col[c2];
                                    if (a1 != a2) {
                                        uint8_t inv_diff = gf256_inv((uint8_t)(a1 ^ a2));
                                        uint64_t P = e_row[r];
                                        uint64_t Q = e_rs_row[r];
                                        uint64_t e2 = gf256_mul64(gf256_mul64(P, a1) ^ Q, inv_diff);
                                        uint64_t e1 = P ^ e2;
                                        if (e1 != 0ULL || e2 != 0ULL) {
                                            if (e1 != 0ULL) {
                                                uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c1);
                                                undo_log[undo_cnt].r = r;
                                                undo_log[undo_cnt].c = c1;
                                                undo_log[undo_cnt].old_val = oldv;
                                                undo_cnt++;
                                                write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c1, oldv ^ e1);
                                                e_row[r] ^= e1;
                                                e_col[c1] ^= e1;
                                                e_diag[(r + c1) % K_live] ^= e1;
                                                e_anti[anti_idx(r, c1, K_live)] ^= e1;
                                                e_rs_row[r] ^= gf256_mul64(e1, a1);
                                                if (use_6d_col_rs) e_rs_col[c1] ^= gf256_mul64(e1, beta_row[r]);
                                            }
                                            if (e2 != 0ULL) {
                                                uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c2);
                                                undo_log[undo_cnt].r = r;
                                                undo_log[undo_cnt].c = c2;
                                                undo_log[undo_cnt].old_val = oldv;
                                                undo_cnt++;
                                                write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c2, oldv ^ e2);
                                                e_row[r] ^= e2;
                                                e_col[c2] ^= e2;
                                                e_diag[(r + c2) % K_live] ^= e2;
                                                e_anti[anti_idx(r, c2, K_live)] ^= e2;
                                                e_rs_row[r] ^= gf256_mul64(e2, a2);
                                                if (use_6d_col_rs) e_rs_col[c2] ^= gf256_mul64(e2, beta_row[r]);
                                            }
                                            int32_t new_rr = 0;
                                            for (int32_t k = 0; k < rem_r; ++k) {
                                                if (e_row[active_r[k]] != 0ULL) active_r[new_rr++] = active_r[k];
                                            }
                                            rem_r = new_rr;
                                            int32_t new_rc = 0;
                                            for (int32_t k = 0; k < rem_c; ++k) {
                                                if (e_col[active_c[k]] != 0ULL) active_c[new_rc++] = active_c[k];
                                            }
                                            rem_c = new_rc;
                                            rs_deg2_this_scrub++;
                                            progress = 1;
                                        }
                                    }
                                }
                            }
                        }


                        /* Step 4d (NEW in v10.4!): O(1) Degree-2 Col-RS Vandermonde Peeling */
                        if (!progress && use_6d_col_rs) {
                            for (int32_t ci = 0; ci < rem_c && !progress; ++ci) {
                                int32_t c = active_c[ci];
                                if (e_col[c] == 0ULL && e_rs_col[c] == 0ULL) continue;
                                int32_t cand_rs[3];
                                int32_t deg = 0;
                                for (int32_t ri = 0; ri < rem_r; ++ri) {
                                    int32_t r = active_r[ri];
                                    if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                    int32_t d = (r + c) % K_live;
                                    int32_t a = anti_idx(r, c, K_live);
                                    if (e_diag[d] != 0ULL && e_anti[a] != 0ULL) {
                                        if (deg < 3) cand_rs[deg] = r;
                                        deg++;
                                    }
                                }
                                if (deg == 2 && undo_cnt + 2 <= MAX_UNDO) {
                                    int32_t r1 = cand_rs[0];
                                    int32_t r2 = cand_rs[1];
                                    uint8_t b1 = beta_row[r1];
                                    uint8_t b2 = beta_row[r2];
                                    if (b1 != b2) {
                                        uint64_t P = e_col[c];
                                        uint64_t Q = e_rs_col[c];
                                        uint8_t inv_diff = gf256_inv((uint8_t)(b1 ^ b2));
                                        uint64_t e2 = gf256_mul64(gf256_mul64(P, b1) ^ Q, inv_diff);
                                        uint64_t e1 = P ^ e2;
                                        if (e1 != 0ULL || e2 != 0ULL) {
                                            if (e1 != 0ULL) {
                                                uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c);
                                                undo_log[undo_cnt].r = r1;
                                                undo_log[undo_cnt].c = c;
                                                undo_log[undo_cnt].old_val = oldv;
                                                undo_cnt++;
                                                write_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c, oldv ^ e1);
                                                e_row[r1] ^= e1;
                                                e_col[c] ^= e1;
                                                e_diag[(r1 + c) % K_live] ^= e1;
                                                e_anti[anti_idx(r1, c, K_live)] ^= e1;
                                                if (use_5d_rs) e_rs_row[r1] ^= gf256_mul64(e1, alpha_col[c]);
                                                e_rs_col[c] ^= gf256_mul64(e1, b1);
                                            }
                                            if (e2 != 0ULL) {
                                                uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c);
                                                undo_log[undo_cnt].r = r2;
                                                undo_log[undo_cnt].c = c;
                                                undo_log[undo_cnt].old_val = oldv;
                                                undo_cnt++;
                                                write_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c, oldv ^ e2);
                                                e_row[r2] ^= e2;
                                                e_col[c] ^= e2;
                                                e_diag[(r2 + c) % K_live] ^= e2;
                                                e_anti[anti_idx(r2, c, K_live)] ^= e2;
                                                if (use_5d_rs) e_rs_row[r2] ^= gf256_mul64(e2, alpha_col[c]);
                                                e_rs_col[c] ^= gf256_mul64(e2, b2);
                                            }
                                            int32_t new_rr = 0;
                                            for (int32_t k = 0; k < rem_r; ++k) {
                                                if (e_row[active_r[k]] != 0ULL) active_r[new_rr++] = active_r[k];
                                            }
                                            rem_r = new_rr;
                                            int32_t new_rc = 0;
                                            for (int32_t k = 0; k < rem_c; ++k) {
                                                if (e_col[active_c[k]] != 0ULL) active_c[new_rc++] = active_c[k];
                                            }
                                            rem_c = new_rc;
                                            rs_col_deg2_this_scrub++;
                                            progress = 1;
                                        }
                                    }
                                }
                            }
                        }

                        if (!progress) break;
                    }

                    /* Step 5 (NEW in v10.2!): Bounded 64-Bit-Parallel GF(2) Gaussian Elimination Fallback */
                    if (use_4d_anti && rem_r > 0 && rem_c > 0) {
                        int32_t cand_r[MAX_GF2_VARS];
                        int32_t cand_c[MAX_GF2_VARS];
                        int32_t V = 0;
                        int32_t too_many = 0;

                        for (int32_t ri = 0; ri < rem_r && !too_many; ++ri) {
                            int32_t r = active_r[ri];
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                int32_t c = active_c[ci];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                int32_t d = (r + c) % K_live;
                                int32_t a = anti_idx(r, c, K_live);
                                if (e_diag[d] != 0ULL && e_anti[a] != 0ULL) {
                                    if (V < MAX_GF2_VARS) {
                                        cand_r[V] = r;
                                        cand_c[V] = c;
                                        V++;
                                    } else {
                                        too_many = 1;
                                        break;
                                    }
                                }
                            }
                        }

                        if (!too_many && V >= 1 && V <= MAX_GF2_VARS) {
                            uint32_t row_mask[MAX_GF2_EQ];
                            uint64_t rhs[MAX_GF2_EQ];
                            int32_t n_eq = 0;

                            /* Active row equations */
                            for (int32_t ri = 0; ri < rem_r && n_eq < MAX_GF2_EQ; ++ri) {
                                int32_t r = active_r[ri];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) {
                                    if (cand_r[j] == r) mask |= (1U << j);
                                }
                                row_mask[n_eq] = mask;
                                rhs[n_eq] = e_row[r];
                                n_eq++;
                            }
                            /* Active col equations */
                            for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF2_EQ; ++ci) {
                                int32_t c = active_c[ci];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) {
                                    if (cand_c[j] == c) mask |= (1U << j);
                                }
                                row_mask[n_eq] = mask;
                                rhs[n_eq] = e_col[c];
                                n_eq++;
                            }
                            /* Unique nonzero diagonal equations among candidates */
                            int32_t uniq_d[MAX_GF2_VARS];
                            int32_t n_ud = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t d = (cand_r[j] + cand_c[j]) % K_live;
                                int32_t seen = 0;
                                for (int32_t u = 0; u < n_ud; ++u) {
                                    if (uniq_d[u] == d) { seen = 1; break; }
                                }
                                if (!seen) uniq_d[n_ud++] = d;
                            }
                            for (int32_t u = 0; u < n_ud && n_eq < MAX_GF2_EQ; ++u) {
                                int32_t d = uniq_d[u];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) {
                                    if ((cand_r[j] + cand_c[j]) % K_live == d) mask |= (1U << j);
                                }
                                row_mask[n_eq] = mask;
                                rhs[n_eq] = e_diag[d];
                                n_eq++;
                            }
                            /* Unique nonzero anti-diagonal equations among candidates */
                            int32_t uniq_a[MAX_GF2_VARS];
                            int32_t n_ua = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t a = anti_idx(cand_r[j], cand_c[j], K_live);
                                int32_t seen = 0;
                                for (int32_t u = 0; u < n_ua; ++u) {
                                    if (uniq_a[u] == a) { seen = 1; break; }
                                }
                                if (!seen) uniq_a[n_ua++] = a;
                            }
                            for (int32_t u = 0; u < n_ua && n_eq < MAX_GF2_EQ; ++u) {
                                int32_t a = uniq_a[u];
                                uint32_t mask = 0U;
                                for (int32_t j = 0; j < V; ++j) {
                                    if (anti_idx(cand_r[j], cand_c[j], K_live) == a) mask |= (1U << j);
                                }
                                row_mask[n_eq] = mask;
                                rhs[n_eq] = e_anti[a];
                                n_eq++;
                            }

                            /* Exact GF(2) Gauss-Jordan elimination across all 64 bits in parallel */
                            int32_t rank = 0;
                            for (int32_t col = 0; col < V; ++col) {
                                uint32_t bit = 1U << col;
                                int32_t piv = -1;
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (row_mask[e] & bit) {
                                        piv = e;
                                        break;
                                    }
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
                                rank++;
                            }

                            /* Strict full-column-rank + consistency check (zero guessing on nullspaces!) */
                            int32_t consistent = (rank == V);
                            if (consistent) {
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (row_mask[e] != 0U || rhs[e] != 0ULL) {
                                        consistent = 0;
                                        break;
                                    }
                                }
                            }

                            if (consistent) {
                                int32_t nz_cnt = 0;
                                for (int32_t j = 0; j < V; ++j) {
                                    if (rhs[j] != 0ULL) nz_cnt++;
                                }
                                if (nz_cnt > 0 && undo_cnt + nz_cnt <= MAX_UNDO) {
                                    for (int32_t j = 0; j < V; ++j) {
                                        uint64_t xj = rhs[j];
                                        if (xj == 0ULL) continue;
                                        int32_t r = cand_r[j];
                                        int32_t c = cand_c[j];
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt].r = r;
                                        undo_log[undo_cnt].c = c;
                                        undo_log[undo_cnt].old_val = oldv;
                                        undo_cnt++;
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ xj);
                                        e_row[r] ^= xj;
                                        e_col[c] ^= xj;
                                        e_diag[(r + c) % K_live] ^= xj;
                                        e_anti[anti_idx(r, c, K_live)] ^= xj;
                                        if (use_5d_rs) e_rs_row[r] ^= gf256_mul64(xj, alpha_col[c]);
                                        if (use_6d_col_rs) e_rs_col[c] ^= gf256_mul64(xj, beta_row[r]);
                                    }
                                    int32_t new_rem_r = 0;
                                    for (int32_t ri = 0; ri < rem_r; ++ri) {
                                        if (e_row[active_r[ri]] != 0ULL) active_r[new_rem_r++] = active_r[ri];
                                    }
                                    rem_r = new_rem_r;
                                    int32_t new_rem_c = 0;
                                    for (int32_t ci = 0; ci < rem_c; ++ci) {
                                        if (e_col[active_c[ci]] != 0ULL) active_c[new_rem_c++] = active_c[ci];
                                    }
                                    rem_c = new_rem_c;
                                    used_gf2_this_scrub = 1;
                                }
                            }
                        }
                    }

                    /* Step 5b (NEW in v10.4!): Unified 5-Axis 8-Byte-Parallel GF(2^8) Gauss-Jordan Fallback */
                    if (use_5d_rs && rem_r > 0 && rem_c > 0) {
                        int32_t cand_r[MAX_GF2_VARS];
                        int32_t cand_c[MAX_GF2_VARS];
                        int32_t V = 0;
                        int32_t too_many = 0;

                        for (int32_t ri = 0; ri < rem_r && !too_many; ++ri) {
                            int32_t r = active_r[ri];
                            for (int32_t ci = 0; ci < rem_c; ++ci) {
                                int32_t c = active_c[ci];
                                if (is_already_peeled(undo_log, undo_cnt, r, c)) continue;
                                int32_t d = (r + c) % K_live;
                                int32_t a = anti_idx(r, c, K_live);
                                if (e_diag[d] != 0ULL && e_anti[a] != 0ULL) {
                                    if (V < MAX_GF2_VARS) {
                                        cand_r[V] = r;
                                        cand_c[V] = c;
                                        V++;
                                    } else {
                                        too_many = 1;
                                        break;
                                    }
                                }
                            }
                        }

                        if (!too_many && V >= 1 && V <= MAX_GF2_VARS) {
                            uint8_t A[MAX_GF2_EQ][MAX_GF2_VARS];
                            uint64_t rhs[MAX_GF2_EQ];
                            int32_t n_eq = 0;

                            for (int32_t ri = 0; ri < rem_r && n_eq < MAX_GF2_EQ; ++ri) {
                                int32_t r = active_r[ri];
                                memset(A[n_eq], 0, (size_t)V);
                                for (int32_t j = 0; j < V; ++j) {
                                    if (cand_r[j] == r) A[n_eq][j] = 1U;
                                }
                                rhs[n_eq] = e_row[r];
                                n_eq++;
                            }
                            for (int32_t ri = 0; ri < rem_r && n_eq < MAX_GF2_EQ; ++ri) {
                                int32_t r = active_r[ri];
                                memset(A[n_eq], 0, (size_t)V);
                                for (int32_t j = 0; j < V; ++j) {
                                    if (cand_r[j] == r) A[n_eq][j] = alpha_col[cand_c[j]];
                                }
                                rhs[n_eq] = e_rs_row[r];
                                n_eq++;
                            }
                            for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF2_EQ; ++ci) {
                                int32_t c = active_c[ci];
                                memset(A[n_eq], 0, (size_t)V);
                                for (int32_t j = 0; j < V; ++j) {
                                    if (cand_c[j] == c) A[n_eq][j] = 1U;
                                }
                                rhs[n_eq] = e_col[c];
                                n_eq++;
                            }
                            if (use_6d_col_rs) {
                                for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF2_EQ; ++ci) {
                                    int32_t c = active_c[ci];
                                    memset(A[n_eq], 0, (size_t)V);
                                    for (int32_t j = 0; j < V; ++j) {
                                        if (cand_c[j] == c) A[n_eq][j] = beta_row[cand_r[j]];
                                    }
                                    rhs[n_eq] = e_rs_col[c];
                                    n_eq++;
                                }
                            }
                            int32_t uniq_d[MAX_GF2_VARS];
                            int32_t n_ud = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t d = (cand_r[j] + cand_c[j]) % K_live;
                                int32_t seen = 0;
                                for (int32_t u = 0; u < n_ud; ++u) {
                                    if (uniq_d[u] == d) { seen = 1; break; }
                                }
                                if (!seen) uniq_d[n_ud++] = d;
                            }
                            for (int32_t u = 0; u < n_ud && n_eq < MAX_GF2_EQ; ++u) {
                                int32_t d = uniq_d[u];
                                memset(A[n_eq], 0, (size_t)V);
                                for (int32_t j = 0; j < V; ++j) {
                                    if ((cand_r[j] + cand_c[j]) % K_live == d) A[n_eq][j] = 1U;
                                }
                                rhs[n_eq] = e_diag[d];
                                n_eq++;
                            }
                            int32_t uniq_a[MAX_GF2_VARS];
                            int32_t n_ua = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t a = anti_idx(cand_r[j], cand_c[j], K_live);
                                int32_t seen = 0;
                                for (int32_t u = 0; u < n_ua; ++u) {
                                    if (uniq_a[u] == a) { seen = 1; break; }
                                }
                                if (!seen) uniq_a[n_ua++] = a;
                            }
                            for (int32_t u = 0; u < n_ua && n_eq < MAX_GF2_EQ; ++u) {
                                int32_t a = uniq_a[u];
                                memset(A[n_eq], 0, (size_t)V);
                                for (int32_t j = 0; j < V; ++j) {
                                    if (anti_idx(cand_r[j], cand_c[j], K_live) == a) A[n_eq][j] = 1U;
                                }
                                rhs[n_eq] = e_anti[a];
                                n_eq++;
                            }

                            int32_t rank = 0;
                            for (int32_t col = 0; col < V; ++col) {
                                int32_t piv = -1;
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (A[e][col] != 0U) {
                                        piv = e;
                                        break;
                                    }
                                }
                                if (piv < 0) continue;
                                if (piv != rank) {
                                    for (int32_t j = col; j < V; ++j) {
                                        uint8_t t = A[rank][j]; A[rank][j] = A[piv][j]; A[piv][j] = t;
                                    }
                                    uint64_t tr = rhs[rank]; rhs[rank] = rhs[piv]; rhs[piv] = tr;
                                }
                                uint8_t inv_p = gf256_inv(A[rank][col]);
                                if (inv_p != 1U) {
                                    for (int32_t j = col; j < V; ++j) {
                                        A[rank][j] = gf256_mul(A[rank][j], inv_p);
                                    }
                                    rhs[rank] = gf256_mul64(rhs[rank], inv_p);
                                }
                                for (int32_t e = 0; e < n_eq; ++e) {
                                    uint8_t f = A[e][col];
                                    if (e != rank && f != 0U) {
                                        for (int32_t j = col; j < V; ++j) {
                                            A[e][j] ^= gf256_mul(f, A[rank][j]);
                                        }
                                        rhs[e] ^= gf256_mul64(rhs[rank], f);
                                    }
                                }
                                rank++;
                            }

                            int32_t consistent = (rank == V);
                            if (consistent) {
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (rhs[e] != 0ULL) {
                                        consistent = 0;
                                        break;
                                    }
                                }
                            }

                            if (consistent) {
                                int32_t nz_cnt = 0;
                                for (int32_t j = 0; j < V; ++j) {
                                    if (rhs[j] != 0ULL) nz_cnt++;
                                }
                                if (nz_cnt > 0 && undo_cnt + nz_cnt <= MAX_UNDO) {
                                    for (int32_t j = 0; j < V; ++j) {
                                        uint64_t xj = rhs[j];
                                        if (xj == 0ULL) continue;
                                        int32_t r = cand_r[j];
                                        int32_t c = cand_c[j];
                                        uint64_t oldv = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c);
                                        undo_log[undo_cnt].r = r;
                                        undo_log[undo_cnt].c = c;
                                        undo_log[undo_cnt].old_val = oldv;
                                        undo_cnt++;
                                        write_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, oldv ^ xj);
                                        e_row[r] ^= xj;
                                        e_col[c] ^= xj;
                                        e_diag[(r + c) % K_live] ^= xj;
                                        e_anti[anti_idx(r, c, K_live)] ^= xj;
                                        e_rs_row[r] ^= gf256_mul64(xj, alpha_col[c]);
                                        if (use_6d_col_rs) e_rs_col[c] ^= gf256_mul64(xj, beta_row[r]);
                                    }
                                    int32_t new_rem_r = 0;
                                    for (int32_t ri = 0; ri < rem_r; ++ri) {
                                        if (e_row[active_r[ri]] != 0ULL) active_r[new_rem_r++] = active_r[ri];
                                    }
                                    rem_r = new_rem_r;
                                    int32_t new_rem_c = 0;
                                    for (int32_t ci = 0; ci < rem_c; ++ci) {
                                        if (e_col[active_c[ci]] != 0ULL) active_c[new_rem_c++] = active_c[ci];
                                    }
                                    rem_c = new_rem_c;
                                    used_gf256_this_scrub = 1;
                                }
                            }
                        }
                    }

                    /* Verify all e_diag[d] == 0, e_anti[a] == 0, and e_rs_row[r] == 0 when enabled */
                    int32_t diag_all_zero = 1;
                    if (use_3d_diag) {
                        for (int32_t d = 0; d < K_live; ++d) {
                            if (e_diag[d] != 0ULL) {
                                diag_all_zero = 0;
                                break;
                            }
                        }
                    }
                    int32_t anti_all_zero = 1;
                    if (use_4d_anti) {
                        for (int32_t a = 0; a < K_live; ++a) {
                            if (e_anti[a] != 0ULL) {
                                anti_all_zero = 0;
                                break;
                            }
                        }
                    }

                    /* 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate */
                    int32_t committed = 0;
                    int32_t rs_all_zero = 1;
                    if (use_5d_rs) {
                        for (int32_t i = 0; i < N; ++i) {
                            if (e_rs_row[i] != 0ULL) {
                                rs_all_zero = 0;
                                break;
                            }
                        }
                    }
                    if (use_6d_col_rs && rs_all_zero) {
                        for (int32_t p = 0; p < K_live; ++p) {
                            if (e_rs_col[p] != 0ULL) {
                                rs_all_zero = 0;
                                break;
                            }
                        }
                    }
                    if (rem_r == 0 && rem_c == 0 && diag_all_zero && anti_all_zero && rs_all_zero && undo_cnt > 0) {
                        int32_t touched_rows[MAX_BAD];
                        int32_t touched_cnt = 0;
                        for (int32_t u = 0; u < undo_cnt; ++u) {
                            int32_t r = undo_log[u].r;
                            int32_t seen = 0;
                            for (int32_t t = 0; t < touched_cnt; ++t) {
                                if (touched_rows[t] == r) {
                                    seen = 1;
                                    break;
                                }
                            }
                            if (!seen && touched_cnt < MAX_BAD) {
                                touched_rows[touched_cnt++] = r;
                            }
                        }

                        int32_t all_ok = 1;
                        int32_t touched_bad_tags = 0;
                        for (int32_t t = 0; t < touched_cnt; ++t) {
                            int32_t r = touched_rows[t];
                            if (tag_bad_row[r]) touched_bad_tags++;
                            uint64_t ra = 0ULL, rb_t = 0ULL;
                            aosoa_row_dual_m61_only_scalar(
                                aosoa, n_cblk, r,
                                KL_a, KH_a, Kpad_a[r], KL_b, KH_b, Kpad_b[r], K_live, &ra, &rb_t
                            );
                            if (ra != row_tag_a[r] || rb_t != row_tag_b[r]) {
                                all_ok = 0;
                                break;
                            }
                        }

                        if (all_ok && touched_bad_tags == bad_tag_cnt) {
                            committed = 1;
                            faults_repaired += undo_cnt;
                            burst_events_repaired++;
                            if (used_gf2_this_scrub) gf2_solves++;
                            rs_deg2_peels += rs_deg2_this_scrub;
                        rs_col_deg2_peels += rs_col_deg2_this_scrub;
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
