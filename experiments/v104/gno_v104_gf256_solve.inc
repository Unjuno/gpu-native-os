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
                                        if (use_5d_gf256) e_wcol[c] ^= gf256_mul_u64_by_u8(xj, w_row[r]);
                                        if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(xj, w_col[c]);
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

                    /* Step 6 (NEW in v10.3!): Bounded 8-Byte-Parallel GF(2^8) 5-Axis Reed-Solomon Gauss-Jordan */
                    if (use_5d_gf256 && rem_r > 0 && rem_c > 0) {
                        int32_t cand_r[MAX_GF256_VARS];
                        int32_t cand_c[MAX_GF256_VARS];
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
                                    if (V < MAX_GF256_VARS) {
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

                        if (!too_many && V >= 1 && V <= MAX_GF256_VARS) {
                            uint8_t mat[MAX_GF256_EQ][MAX_GF256_VARS];
                            uint64_t rhs[MAX_GF256_EQ];
                            int32_t n_eq = 0;

                            for (int32_t ri = 0; ri < rem_r && n_eq < MAX_GF256_EQ; ++ri) {
                                int32_t r = active_r[ri];
                                for (int32_t j = 0; j < V; ++j) mat[n_eq][j] = (cand_r[j] == r) ? 1U : 0U;
                                rhs[n_eq] = e_row[r];
                                n_eq++;
                            }
                            for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF256_EQ; ++ci) {
                                int32_t c = active_c[ci];
                                for (int32_t j = 0; j < V; ++j) mat[n_eq][j] = (cand_c[j] == c) ? 1U : 0U;
                                rhs[n_eq] = e_col[c];
                                n_eq++;
                            }
                            for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF256_EQ; ++ci) {
                                int32_t c = active_c[ci];
                                for (int32_t j = 0; j < V; ++j) {
                                    mat[n_eq][j] = (cand_c[j] == c) ? w_row[cand_r[j]] : 0U;
                                }
                                rhs[n_eq] = e_wcol[c];
                                n_eq++;
                            }
                            if (use_6d_wrow) {
                                for (int32_t ri = 0; ri < rem_r && n_eq < MAX_GF256_EQ; ++ri) {
                                    int32_t r = active_r[ri];
                                    for (int32_t j = 0; j < V; ++j) {
                                        mat[n_eq][j] = (cand_r[j] == r) ? w_col[cand_c[j]] : 0U;
                                    }
                                    rhs[n_eq] = e_wrow[r];
                                    n_eq++;
                                }
                            }
                            int32_t uniq_d[MAX_GF256_VARS];
                            int32_t n_ud = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t d = (cand_r[j] + cand_c[j]) % K_live;
                                int32_t seen = 0;
                                for (int32_t u = 0; u < n_ud; ++u) {
                                    if (uniq_d[u] == d) { seen = 1; break; }
                                }
                                if (!seen) uniq_d[n_ud++] = d;
                            }
                            for (int32_t u = 0; u < n_ud && n_eq < MAX_GF256_EQ; ++u) {
                                int32_t d = uniq_d[u];
                                for (int32_t j = 0; j < V; ++j) {
                                    mat[n_eq][j] = ((cand_r[j] + cand_c[j]) % K_live == d) ? 1U : 0U;
                                }
                                rhs[n_eq] = e_diag[d];
                                n_eq++;
                            }
                            int32_t uniq_a[MAX_GF256_VARS];
                            int32_t n_ua = 0;
                            for (int32_t j = 0; j < V; ++j) {
                                int32_t a = anti_idx(cand_r[j], cand_c[j], K_live);
                                int32_t seen = 0;
                                for (int32_t u = 0; u < n_ua; ++u) {
                                    if (uniq_a[u] == a) { seen = 1; break; }
                                }
                                if (!seen) uniq_a[n_ua++] = a;
                            }
                            for (int32_t u = 0; u < n_ua && n_eq < MAX_GF256_EQ; ++u) {
                                int32_t a = uniq_a[u];
                                for (int32_t j = 0; j < V; ++j) {
                                    mat[n_eq][j] = (anti_idx(cand_r[j], cand_c[j], K_live) == a) ? 1U : 0U;
                                }
                                rhs[n_eq] = e_anti[a];
                                n_eq++;
                            }

                            /* Exact GF(2^8) Gauss-Jordan elimination across all 8 bytes in parallel */
                            int32_t rank = 0;
                            for (int32_t col = 0; col < V; ++col) {
                                int32_t piv = -1;
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (mat[e][col] != 0U) {
                                        piv = e;
                                        break;
                                    }
                                }
                                if (piv < 0) continue;
                                if (piv != rank) {
                                    for (int32_t j = 0; j < V; ++j) {
                                        uint8_t tmp = mat[rank][j];
                                        mat[rank][j] = mat[piv][j];
                                        mat[piv][j] = tmp;
                                    }
                                    uint64_t tr = rhs[rank];
                                    rhs[rank] = rhs[piv];
                                    rhs[piv] = tr;
                                }
                                uint8_t pv = mat[rank][col];
                                if (pv != 1U) {
                                    uint8_t iv = gf_inv[pv];
                                    for (int32_t j = col; j < V; ++j) {
                                        mat[rank][j] = gf256_mul_u8(mat[rank][j], iv);
                                    }
                                    rhs[rank] = gf256_mul_u64_by_u8(rhs[rank], iv);
                                }
                                for (int32_t e = 0; e < n_eq; ++e) {
                                    if (e != rank && mat[e][col] != 0U) {
                                        uint8_t f = mat[e][col];
                                        for (int32_t j = col; j < V; ++j) {
                                            mat[e][j] ^= gf256_mul_u8(f, mat[rank][j]);
                                        }
                                        rhs[e] ^= gf256_mul_u64_by_u8(rhs[rank], f);
                                    }
                                }
                                rank++;
                            }

                            /* Strict full-column-rank + zero-residual check (0 guessing on nullspaces!) */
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
                                        e_wcol[c] ^= gf256_mul_u64_by_u8(xj, w_row[r]);
                                        if (use_6d_wrow) e_wrow[r] ^= gf256_mul_u64_by_u8(xj, w_col[c]);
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

