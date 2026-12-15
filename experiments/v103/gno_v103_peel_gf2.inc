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
                    int32_t used_gf256_this_scrub = 0;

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
                                        if (use_5d_gf256) e_gf_row[r] ^= gf256_mul_u64_tbl(mr, gf_w[c]);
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
                                        if (use_5d_gf256) e_gf_row[r] ^= gf256_mul_u64_tbl(mc, gf_w[c]);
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
                                        if (use_5d_gf256) e_gf_row[r] ^= gf256_mul_u64_tbl(mr, gf_w[c]);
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
                                        if (use_5d_gf256) e_gf_row[r] ^= gf256_mul_u64_tbl(md, gf_w[c]);
                                        if (e_row[r] == 0ULL && (!use_5d_gf256 || e_gf_row[r] == 0ULL)) {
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
                                        if (use_5d_gf256) e_gf_row[r] ^= gf256_mul_u64_tbl(ma, gf_w[c]);
                                        if (e_row[r] == 0ULL && (!use_5d_gf256 || e_gf_row[r] == 0ULL)) {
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
                                        if (use_5d_gf256) e_gf_row[r] ^= gf256_mul_u64_tbl(mr, gf_w[c]);
                                    active_r[ri] = active_r[--rem_r];
                                    active_c[match_ci] = active_c[--rem_c];
                                    progress = 1;
                                    break;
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
                                        if (use_5d_gf256) e_gf_row[r] ^= gf256_mul_u64_tbl(xj, gf_w[c]);
                                    }
                                    int32_t new_rem_r = 0;
                                    for (int32_t ri = 0; ri < rem_r; ++ri) {
                                        if (e_row[active_r[ri]] != 0ULL || (use_5d_gf256 && e_gf_row[active_r[ri]] != 0ULL)) active_r[new_rem_r++] = active_r[ri];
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
