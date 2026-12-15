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
                /*
                 * full_dense_4x4_16word_square_burst (NEW in v10.3!):
                 * Entire 4x4 contiguous sub-tile (16 words = 128 B) simultaneously corrupted!
                 * FAILS v9.9..v10.2 (rank_GF2 < 16); REPAIRED 16/16 by v10.3 Step 5B GF(2^8)
                 * (V=16, eqs=26, rank_GF256(H)=16 == V)!
                 */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t dr = 0; dr < 4; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        int32_t rr = (hr0 + dr) % N;
                        int32_t cc = (hc0 + dc) % K_live;
                        int32_t k = dr * 4 + dc;
                        uint64_t m = nonzero_mask(0x9001122334455667ULL ^ ((uint64_t)(k + 1) * 0x94D049BB133111EBULL));
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, m);
                    }
                }
            } else if (fault_mode == 17) {
                /*
                 * non_solvable_4x5_20word_rect_kernel (NEW in v10.3!):
                 * 20-word 4x5 dense rectangle (V=20, eqs=29, rank_GF256(H)=19 < 20).
                 * Honest algebraic rank-deficiency boundary of 5D GF(2^8): strictly rejected
                 * (rep=0, gf256_solves=0, det>=1, sil=0)!
                 */
                int32_t hr0 = (N >= 8) ? (N / 4) : 0;
                int32_t hc0 = (K_live >= 8) ? c0 : 0;
                for (int32_t dr = 0; dr < 4; ++dr) {
                    for (int32_t dc = 0; dc < 5; ++dc) {
                        int32_t rr = (hr0 + dr) % N;
                        int32_t cc = (hc0 + dc) % K_live;
                        int32_t k = dr * 5 + dc;
                        uint64_t m = nonzero_mask(0xA001122334455667ULL ^ ((uint64_t)(k + 1) * 0x9E3779B97F4A7C15ULL));
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, m);
                    }
                }
            }
        } else if (fault_mode == 18 && ep >= 7 && ep < 15) {
            /*
             * mixed_5d_dense_burst_storm (NEW in v10.3!): 8 consecutive burst epochs (ep=7..14):
             *   k % 4 == 0 (ep=7, 11):  8-word 4D octagonal kernel (FAILS v10.2!)      = 16 words
             *   k % 4 == 1 (ep=8, 12): 16-word 4x4 full dense square (FAILS v10.2!)    = 32 words
             *   k % 4 == 2 (ep=9, 13): 10-word 5x5 full-rank 4D 2-core                 = 20 words
             *   k % 4 == 3 (ep=10,14):  6-word 3D hexagonal cycle                      = 12 words
             * Total = 80 corrupted words across 8 burst events!
             */
            int32_t k = ep - 7;
            int32_t kind = k & 3;
            int32_t hr0 = (N / 4 + k * 6) % N;
            int32_t hc0 = (k * 7) % K_live;
            if (kind == 0) {
                static const int32_t dr[8] = {0, 0, 1, 1, 2, 2, 3, 3};
                static const int32_t dc[8] = {1, 2, 0, 3, 0, 3, 1, 2};
                for (int32_t i = 0; i < 8; ++i) {
                    int32_t rr = (hr0 + dr[i]) % N;
                    int32_t cc = (hc0 + dc[i]) % K_live;
                    uint64_t m = nonzero_mask(0xB100000000000001ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(i + 1) * 0xBF58476D1CE4E5B9ULL));
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, m);
                }
            } else if (kind == 1) {
                for (int32_t dr = 0; dr < 4; ++dr) {
                    for (int32_t dc = 0; dc < 4; ++dc) {
                        int32_t rr = (hr0 + dr) % N;
                        int32_t cc = (hc0 + dc) % K_live;
                        int32_t i = dr * 4 + dc;
                        uint64_t m = nonzero_mask(0xB200000000000001ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(i + 1) * 0x94D049BB133111EBULL));
                        xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, m);
                    }
                }
            } else if (kind == 2) {
                static const int32_t dr[10] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
                static const int32_t dc[10] = {2, 3, 3, 4, 0, 4, 0, 1, 1, 2};
                for (int32_t i = 0; i < 10; ++i) {
                    int32_t rr = (hr0 + dr[i]) % N;
                    int32_t cc = (hc0 + dc[i]) % K_live;
                    uint64_t m = nonzero_mask(0xB300000000000001ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL));
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, m);
                }
            } else {
                static const int32_t dr[6] = {0, 0, 1, 1, 3, 3};
                static const int32_t dc[6] = {1, 3, 0, 3, 0, 1};
                for (int32_t i = 0; i < 6; ++i) {
                    int32_t rr = (hr0 + dr[i]) % N;
                    int32_t cc = (hc0 + dc[i]) % K_live;
                    uint64_t m = nonzero_mask(0xB400000000000001ULL ^ ((uint64_t)k << 16) ^ ((uint64_t)(i + 1) * 0x517CC1B727220A95ULL));
                    xor_word(state, aosoa, use_aosoa, K_live, n_cblk, rr, cc, m);
                }
            }
        } else if (fault_mode == 9999) {
            /*
             * mixed_4d_cycle_storm: 8 consecutive epochs (ep=7..14):
             *   Even k (ep=7,9,11,13): 6-word 3D hexagonal cycle (4 * 6 = 24 words).
             *   Odd  k (ep=8,10,12,14): 4-word 2x2 colliding cycle (4 * 4 = 16 words).
             * Total = 40 corrupted words across 8 burst events.
             *   - k=1 (ep=8) and k=3 (ep=10) are disjoint 4-word 2x2 cycles whose union forms
             *     the 8-word 4x4 octagonal rank-deficient kernel when unscrubbed under s8!
             *   - v9.9 / v10.0 / v10.1 (s1): FAIL on 6-word 3D hexagonal cycles.
             *   - v10.2 s8: repairs ep=7 (6 words), then ep=8..14 accumulate the 4D octagonal kernel -> FAILS.
             *   - v10.2 s1 & adaptive_auto_omp_v2: repair 40/40 words (8/8 events), ora=1, det=0, sil=0!
             */
            int32_t k = ep - 7;
            int32_t c_base = 0;
            if ((k & 1) == 0) {
                int32_t hr0 = (N / 4 + (k >> 1) * 5) % N;
                int32_t hr1 = (hr0 + 1) % N;
                int32_t hr2 = (hr0 + 3) % N;
                int32_t hc0 = c_base;
                int32_t hc1 = (hc0 + 1) % K_live;
                int32_t hc2 = (hc0 + 3) % K_live;
                uint64_t m1 = nonzero_mask(0x6101000000000001ULL ^ ((uint64_t)k << 16));
                uint64_t m2 = nonzero_mask(0x6102000000000002ULL ^ ((uint64_t)k << 16));
                uint64_t m3 = nonzero_mask(0x6103000000000003ULL ^ ((uint64_t)k << 16));
                uint64_t m4 = nonzero_mask(0x6104000000000004ULL ^ ((uint64_t)k << 16));
                uint64_t m5 = nonzero_mask(0x6105000000000005ULL ^ ((uint64_t)k << 16));
                uint64_t m6 = nonzero_mask(0x6106000000000006ULL ^ ((uint64_t)k << 16));
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr0, hc1, m1);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr0, hc2, m2);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr1, hc0, m3);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr1, hc2, m4);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr2, hc0, m5);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, hr2, hc1, m6);
            } else {
                int32_t r0_oct = (3 * N) / 4;
                int32_t r1, r2, ca, cb_i;
                if (k == 1) {
                    r1 = r0_oct % N;
                    r2 = (r0_oct + 3) % N;
                    ca = (c_base + 1) % K_live;
                    cb_i = (c_base + 2) % K_live;
                } else if (k == 3) {
                    r1 = (r0_oct + 1) % N;
                    r2 = (r0_oct + 2) % N;
                    ca = c_base;
                    cb_i = (c_base + 3) % K_live;
                } else {
                    r1 = (r0_oct + 4 + k) % N;
                    r2 = (r1 + 2) % N;
                    ca = c_base;
                    cb_i = (c_base + 3) % K_live;
                }
