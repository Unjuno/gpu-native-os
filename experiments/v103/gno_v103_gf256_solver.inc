                    /* Step 5B (NEW in v10.3!): Bounded 8-Byte-Parallel GF(2^8) Gauss-Jordan Solver */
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
                            uint8_t H[MAX_GF256_EQ][MAX_GF256_VARS];
                            uint64_t rhs[MAX_GF256_EQ];
                            int32_t n_eq = 0;

                            /* Active row XOR equations (coeff 1) + GF(2^8) weighted row equations (coeff gf_w[c]) */
                            for (int32_t ri = 0; ri < rem_r && n_eq + 2 <= MAX_GF256_EQ; ++ri) {
                                int32_t r = active_r[ri];
                                for (int32_t j = 0; j < V; ++j) {
                                    H[n_eq][j] = (cand_r[j] == r) ? 1U : 0U;
                                }
                                rhs[n_eq] = e_row[r];
                                n_eq++;

                                for (int32_t j = 0; j < V; ++j) {
                                    H[n_eq][j] = (cand_r[j] == r) ? gf_w[cand_c[j]] : 0U;
                                }
                                rhs[n_eq] = e_gf_row[r];
                                n_eq++;
                            }
                            /* Active col XOR equations */
                            for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF256_EQ; ++ci) {
                                int32_t c = active_c[ci];
                                for (int32_t j = 0; j < V; ++j) {
                                    H[n_eq][j] = (cand_c[j] == c) ? 1U : 0U;
                                }
                                rhs[n_eq] = e_col[c];
                                n_eq++;
                            }
                            /* Unique active main-diag XOR equations */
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
                                    H[n_eq][j] = ((cand_r[j] + cand_c[j]) % K_live == d) ? 1U : 0U;
                                }
                                rhs[n_eq] = e_diag[d];
                                n_eq++;
                            }
                            /* Unique active anti-diag XOR equations */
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
                                    H[n_eq][j] = (anti_idx(cand_r[j], cand_c[j], K_live) == a) ? 1U : 0U;
                                }
                                rhs[n_eq] = e_anti[a];
                                n_eq++;
                            }

                            /* Exact GF(2^8) Gauss-Jordan elimination across all 8 bytes in parallel */
                            int32_t rank = 0;
                            for (int32_t col = 0; col < V; ++col) {
                                int32_t piv = -1;
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (H[e][col] != 0U) { piv = e; break; }
                                }
                                if (piv < 0) continue;
                                if (piv != rank) {
                                    for (int32_t j = 0; j < V; ++j) {
                                        uint8_t tmp = H[rank][j]; H[rank][j] = H[piv][j]; H[piv][j] = tmp;
                                    }
                                    uint64_t tr = rhs[rank]; rhs[rank] = rhs[piv]; rhs[piv] = tr;
                                }
                                uint8_t inv = GF256_INV_TBL[H[rank][col]];
                                if (inv != 1U) {
                                    for (int32_t j = col; j < V; ++j) {
                                        H[rank][j] = GF256_MUL_TBL[H[rank][j]][inv];
                                    }
                                    rhs[rank] = gf256_mul_u64_tbl(rhs[rank], inv);
                                }
                                for (int32_t e = 0; e < n_eq; ++e) {
                                    if (e != rank && H[e][col] != 0U) {
                                        uint8_t f = H[e][col];
                                        for (int32_t j = col; j < V; ++j) {
                                            H[e][j] ^= GF256_MUL_TBL[f][H[rank][j]];
                                        }
                                        rhs[e] ^= gf256_mul_u64_tbl(rhs[rank], f);
                                    }
                                }
                                rank++;
                            }

                            /* Strict full-column-rank + zero-residual check (zero guessing on nullspaces!) */
                            int32_t consistent = (rank == V);
                            if (consistent) {
                                for (int32_t e = rank; e < n_eq; ++e) {
                                    if (rhs[e] != 0ULL) { consistent = 0; break; }
                                    for (int32_t j = 0; j < V; ++j) {
                                        if (H[e][j] != 0U) { consistent = 0; break; }
                                    }
                                    if (!consistent) break;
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
                                        e_gf_row[r] ^= gf256_mul_u64_tbl(xj, gf_w[c]);
                                        e_col[c] ^= xj;
                                        e_diag[(r + c) % K_live] ^= xj;
                                        e_anti[anti_idx(r, c, K_live)] ^= xj;
                                    }
                                    int32_t new_rem_r = 0;
                                    for (int32_t ri = 0; ri < rem_r; ++ri) {
                                        int32_t rr = active_r[ri];
                                        if (e_row[rr] != 0ULL || e_gf_row[rr] != 0ULL) active_r[new_rem_r++] = rr;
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

                    /* Verify all e_diag[d] == 0, e_anti[a] == 0, and e_gf_row[i] == 0 when enabled */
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

                    int32_t gf_row_all_zero = 1;
                    if (use_5d_gf256) {
                        for (int32_t i = 0; i < N; ++i) {
                            if (e_gf_row[i] != 0ULL) { gf_row_all_zero = 0; break; }
                        }
                    }

                    /* 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate */
                    int32_t committed = 0;
                    if (rem_r == 0 && rem_c == 0 && diag_all_zero && anti_all_zero && gf_row_all_zero && undo_cnt > 0) {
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

            /* Reactive Adaptive_S8_S1 state machine */
            if (is_adaptive) {
                if (anomaly_seen) {
