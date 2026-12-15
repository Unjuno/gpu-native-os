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
                                if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(mr, w_row[r]);
                                if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(mr, w_col[c]);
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
                                    if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(mc, w_row[r]);
                                if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(mc, w_col[c]);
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
                                if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(mr, w_row[r]);
                                if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(mr, w_col[c]);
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
                                        if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(md, w_row[r]);
                                if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(md, w_col[c]);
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
                                        if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(ma, w_row[r]);
                                if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(ma, w_col[c]);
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
                                if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(mr, w_row[r]);
                                if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(mr, w_col[c]);
                                    active_r[ri] = active_r[--rem_r];
                                    active_c[match_ci] = active_c[--rem_c];
                                    progress = 1;
                                    break;
                                }
                            }
                        }

                        if (!progress) break;
                    }

