#ifndef GNO_V75_REC_PHASE_B_H
#define GNO_V75_REC_PHASE_B_H

static inline __attribute__((always_inline)) void recover_asid_body_impl(
    V75Shared *sh, uint32_t a, PackedArena75 *arena, const PackedArena75 *parent_pa, int do_pf_a, int do_pf_b,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int bmode_c, const int pbmode_c, const int hfn_c,
    const int cmpge_c, const int flat_c, const int ipc_rec_opt_c, const int rec_fast_c, const int dense_ptr_c,
    const int rec_pf_val_all_c
) {
    const V75Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    const uint32_t hfn = arena->hfn;
    const uint32_t phfn = parent_pa->hfn;
    const uint32_t b_mask = arena->bucket_mask;
    const uint32_t b_shift = arena->bucket_shift;
    const uint32_t pb_mask = parent_pa->bucket_mask;
    const uint32_t pb_shift = parent_pa->bucket_shift;
    const uint32_t a_bm = (bmode_c > 0) ? (uint32_t)bmode_c : arena->bucket_mode;
    const uint32_t a_sh = (a_bm == GNO_GT_MODE_GT_B16) ? 4u : ((a_bm == GNO_GT_MODE_GT_B8) ? 3u : 2u);
    const uint32_t p_bm = (pbmode_c > 0) ? (uint32_t)pbmode_c : parent_pa->bucket_mode;
    const uint32_t p_sh = (p_bm == GNO_GT_MODE_GT_B16) ? 4u : ((p_bm == GNO_GT_MODE_GT_B8) ? 3u : 2u);
    const int rec_b16 = (sh->cfg.rec_batch16_mode != 0u) ? 1 : 0;
    V75RecPhaseAStats st;
    recover_pass0_phaseA_impl(
        sh, a, arena, parent_pa, do_pf_a, is_quad, is_sec64, bmode_c, hfn_c,
        cmpge_c, ipc_rec_opt_c, rec_fast_c, dense_ptr_c, rec_pf_val_all_c, &st
    );
    uint64_t promoted = st.promoted;
    uint64_t pass0_skipped = st.pass0_skipped;
    uint64_t rec_probes_skipped = 0, vec_blocks = 0;
    uint64_t rec_pf_b = st.rec_pf_b;
    uint64_t pipe_prehash_b = st.pipe_prehash_b;
    uint64_t rec_unique_ins = st.rec_unique_ins;
    uint64_t rec_pf_pgs = 0, flat_reads = 0;
    uint64_t rec_b16_ms_b = st.rec_b16_ms_b;
    uint64_t rec_rev_skips = st.rec_rev_skips;
    uint64_t rec_ver_m4_skips = 0, rec_sr_ver_pages = 0;
    uint64_t rec_bl_commits = st.rec_bl_commits;
    uint64_t rec_dense_rev_skips = st.rec_dense_rev_skips;
    uint64_t rec_ver_df_blks = 0;
    uint64_t rec_pf_dec_batches = st.rec_pf_dec_batches;
    uint64_t rec_pf_val_lines = st.rec_pf_val_lines;
    uint64_t rec_pf_older_val_lines = st.rec_pf_older_val_lines;
    uint64_t rec_deferred_promos = st.rec_deferred_promos;
    uint64_t rec_phb_pf_blks = 0, rec_phb_hoisted_vecs = 0;
    const int rec_phb_rt = (sh->cfg.rec_phb_simd_pf_mode != 0u) ? 1 : 0;

    uint64_t rxor = 0;
#if defined(__AVX512DQ__) && defined(__AVX512F__)
    __m512i v_rxor_asid = _mm512_setzero_si512();
#endif
    uint64_t kbuf[8] __attribute__((aligned(64))), vbuf[8] __attribute__((aligned(64)));
    uint32_t bcnt = 0;
    uint64_t a_hi = (uint64_t)a << 32;
    uint32_t shift = (is_sec64 || fgran == GNO_GT_FILTER_SECTOR64) ? 3u : 4u;
    const uint64_t * restrict rslab = w->root_slab;

    for (uint32_t blk = 0; blk < (GNO_GT_NUM_PAGES / 64u); blk++) {
        uint64_t a_dbm = arena->dense_bm[blk];
        uint64_t a_sbm = arena->page_dirty_bm[blk];
        uint64_t p_dbm = parent_pa->dense_bm[blk];
        uint64_t p_sbm = parent_pa->page_dirty_bm[blk];
        uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;
        uint32_t base_p = blk << 6;
        if (any_bm == 0ULL) {
            if (flat_c) flat_reads += 256ULL;
            uint32_t sr_o0 = (base_p * 37u + a * 17u) & 511u;
            for (uint32_t k = 0; k < 64u; k += 2u) {
                uint32_t p0 = base_p + k, p1 = p0 + 1u;
                uint32_t o00, o01, o02, o03, o10, o11, o12, o13;
                if (ipc_rec_opt_c) {
                    o00 = sr_o0;
                    o01 = (o00 + 113u) & 511u;
                    o02 = (o01 + 113u) & 511u;
                    o03 = (o02 + 113u) & 511u;
                    o10 = (o00 + 37u) & 511u;
                    o11 = (o10 + 113u) & 511u;
                    o12 = (o11 + 113u) & 511u;
                    o13 = (o12 + 113u) & 511u;
                    sr_o0 = (o10 + 37u) & 511u;
                    rec_sr_ver_pages += 2ULL;
                } else {
                    o00 = (p0 * 37u + 0u * 113u + a * 17u) & 511u;
                    o01 = (p0 * 37u + 1u * 113u + a * 17u) & 511u;
                    o02 = (p0 * 37u + 2u * 113u + a * 17u) & 511u;
                    o03 = (p0 * 37u + 3u * 113u + a * 17u) & 511u;
                    o10 = (p1 * 37u + 0u * 113u + a * 17u) & 511u;
                    o11 = (p1 * 37u + 1u * 113u + a * 17u) & 511u;
                    o12 = (p1 * 37u + 2u * 113u + a * 17u) & 511u;
                    o13 = (p1 * 37u + 3u * 113u + a * 17u) & 511u;
                }
                uint64_t ks[8] = {
                    a_hi | ((uint64_t)p0 << 9) | o00, a_hi | ((uint64_t)p0 << 9) | o01,
                    a_hi | ((uint64_t)p0 << 9) | o02, a_hi | ((uint64_t)p0 << 9) | o03,
                    a_hi | ((uint64_t)p1 << 9) | o10, a_hi | ((uint64_t)p1 << 9) | o11,
                    a_hi | ((uint64_t)p1 << 9) | o12, a_hi | ((uint64_t)p1 << 9) | o13
                };
                if (flat_c) {
                    const uint32_t rk0 = p0 << 9, rk1 = p1 << 9;
                    uint64_t vs[8] = {
                        rslab[rk0 | o00], rslab[rk0 | o01], rslab[rk0 | o02], rslab[rk0 | o03],
                        rslab[rk1 | o10], rslab[rk1 | o11], rslab[rk1 | o12], rslab[rk1 | o13]
                    };
                    if (rec_phb_rt) {
#if defined(__AVX512DQ__) && defined(__AVX512F__)
                        v_rxor_asid = _mm512_xor_si512(v_rxor_asid, _mm512_xor_si512(
                            mix64_x8(_mm512_loadu_si512((const void *)ks)),
                            _mm512_loadu_si512((const void *)vs)));
                        vec_blocks++;
                        rec_phb_hoisted_vecs++;
#else
                        flush_rec_vec8(ks, vs, &rxor, &vec_blocks);
                        rec_phb_hoisted_vecs++;
#endif
                    } else {
                        flush_rec_vec8(ks, vs, &rxor, &vec_blocks);
                    }
                } else {
                    const uint64_t *rp0 = w->root_pages[p0], *rp1 = w->root_pages[p1];
                    uint64_t vs[8] = {
                        rp0[o00], rp0[o01], rp0[o02], rp0[o03],
                        rp1[o10], rp1[o11], rp1[o12], rp1[o13]
                    };
                    flush_rec_vec8(ks, vs, &rxor, &vec_blocks);
                }
            }
            continue;
        }
        if (rec_fast_c && (a_dbm | p_dbm) == 0ULL) {
            /* v7.0 Phase-B Hoisted Dense-Free 64-Page Block Verification:
             * 2 pages per iteration (k += 2) with unconditional flush_rec_vec8 and zero a_dbm/p_is_dense checks. */
            rec_ver_df_blks++;
            if (flat_c) flat_reads += 256ULL;
            uint32_t sr_o0 = (base_p * 37u + a * 17u) & 511u;
            if (rec_phb_rt && flat_c) rec_phb_pf_blks++;
#if defined(__AVX512DQ__) && defined(__AVX512F__)
            __m512i v_df_acc = _mm512_setzero_si512();
#endif
            for (uint32_t k = 0; k < 64u; k += 2u) {
                if (rec_phb_rt && flat_c && k + 4u < 64u) {
                    const uint32_t pf_p0 = base_p + k + 4u, pf_p1 = pf_p0 + 1u;
                    const uint32_t pf_o00 = (sr_o0 + 4u * 37u) & 511u;
                    const uint32_t pf_o01 = (pf_o00 + 113u) & 511u;
                    const uint32_t pf_o02 = (pf_o01 + 113u) & 511u;
                    const uint32_t pf_o03 = (pf_o02 + 113u) & 511u;
                    const uint32_t pf_o10 = (pf_o00 + 37u) & 511u;
                    const uint32_t pf_o11 = (pf_o10 + 113u) & 511u;
                    const uint32_t pf_o12 = (pf_o11 + 113u) & 511u;
                    const uint32_t pf_o13 = (pf_o12 + 113u) & 511u;
                    const uint32_t pf_rk0 = pf_p0 << 9, pf_rk1 = pf_p1 << 9;
                    __builtin_prefetch(&rslab[pf_rk0 | pf_o00], 0, 1);
                    __builtin_prefetch(&rslab[pf_rk0 | pf_o01], 0, 1);
                    __builtin_prefetch(&rslab[pf_rk0 | pf_o02], 0, 1);
                    __builtin_prefetch(&rslab[pf_rk0 | pf_o03], 0, 1);
                    __builtin_prefetch(&rslab[pf_rk1 | pf_o10], 0, 1);
                    __builtin_prefetch(&rslab[pf_rk1 | pf_o11], 0, 1);
                    __builtin_prefetch(&rslab[pf_rk1 | pf_o12], 0, 1);
                    __builtin_prefetch(&rslab[pf_rk1 | pf_o13], 0, 1);
                }
                uint64_t ks[8], vs[8];
                for (uint32_t u = 0; u < 2u; u++) {
                    const uint32_t ku = k + u;
                    const uint32_t p = base_p + ku;
                    const uint64_t bit = 1ULL << ku;
                    const uint32_t b_off = u << 2u;
                    uint32_t o0, o1, o2, o3;
                    if (ipc_rec_opt_c) {
                        o0 = sr_o0;
                        o1 = (o0 + 113u) & 511u;
                        o2 = (o1 + 113u) & 511u;
                        o3 = (o2 + 113u) & 511u;
                        sr_o0 = (sr_o0 + 37u) & 511u;
                        rec_sr_ver_pages++;
                    } else {
                        o0 = (p * 37u + 0u * 113u + a * 17u) & 511u;
                        o1 = (p * 37u + 1u * 113u + a * 17u) & 511u;
                        o2 = (p * 37u + 2u * 113u + a * 17u) & 511u;
                        o3 = (p * 37u + 3u * 113u + a * 17u) & 511u;
                    }
                    const uint64_t p_hi = a_hi | ((uint64_t)p << 9);
                    const uint64_t *base_ptr = flat_c ? (rslab + ((size_t)p << 9)) : w->root_pages[p];
                    if (!(any_bm & bit)) {
                        ks[b_off + 0u] = p_hi | o0; vs[b_off + 0u] = base_ptr[o0];
                        ks[b_off + 1u] = p_hi | o1; vs[b_off + 1u] = base_ptr[o1];
                        ks[b_off + 2u] = p_hi | o2; vs[b_off + 2u] = base_ptr[o2];
                        ks[b_off + 3u] = p_hi | o3; vs[b_off + 3u] = base_ptr[o3];
                    } else {
                        const uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_GT_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                        const uint64_t psbm = (p_sbm & bit) ? ((fgran != GNO_GT_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                        const uint32_t offs[4] = {o0, o1, o2, o3};
                        const uint32_t rks[4]  = {(p << 9) | o0, (p << 9) | o1, (p << 9) | o2, (p << 9) | o3};
                        const uint64_t m4 = (1ULL << (o0 >> shift)) | (1ULL << (o1 >> shift))
                                          | (1ULL << (o2 >> shift)) | (1ULL << (o3 >> shift));
                        if (rec_b16 && __builtin_expect(((asbm | psbm) & m4) == 0ULL, 1)) {
                            rec_probes_skipped += ((a_sbm & bit) ? 4ULL : 0ULL)
                                                + ((p_sbm & bit) ? 4ULL : 0ULL);
                            ks[b_off + 0u] = p_hi | o0; vs[b_off + 0u] = base_ptr[o0];
                            ks[b_off + 1u] = p_hi | o1; vs[b_off + 1u] = base_ptr[o1];
                            ks[b_off + 2u] = p_hi | o2; vs[b_off + 2u] = base_ptr[o2];
                            ks[b_off + 3u] = p_hi | o3; vs[b_off + 3u] = base_ptr[o3];
                            rec_ver_m4_skips++;
                        } else if (do_pf_b) {
                            uint64_t sbits[4] = {
                                1ULL << (o0 >> shift), 1ULL << (o1 >> shift),
                                1ULL << (o2 >> shift), 1ULL << (o3 >> shift)
                            };
                            uint32_t a_bi[4], p_bi[4];
                            uint8_t  a_need[4], p_need[4];
                            for (uint32_t s = 0; s < 4u; s++) {
                                a_need[s] = (asbm & sbits[s]) ? 1u : 0u;
                                if (a_need[s]) {
                                    a_bi[s] = hash_bucket_v75_c(rks[s], b_mask, b_shift, hfn, a_sh, hfn_c);
                                    __builtin_prefetch(&arena->slab->key_gen[a_bi[s] << a_sh], 0, 2);
                                }
                                p_need[s] = (psbm & sbits[s]) ? 1u : 0u;
                                if (p_need[s]) {
                                    p_bi[s] = hash_bucket_v75_c(rks[s], pb_mask, pb_shift, phfn, p_sh, hfn_c);
                                    __builtin_prefetch(&parent_pa->slab->key_gen[p_bi[s] << p_sh], 0, 2);
                                }
                            }
                            rec_pf_pgs++;
                            for (uint32_t s = 0; s < 4u; s++) {
                                uint32_t off = offs[s];
                                uint32_t rk = rks[s];
                                uint64_t v = 0;
                                int found = 0;
                                if (a_need[s]) {
                                    found = pa75_sparse_probe_prehashed_impl(arena, rk, &v, is_quad, bmode_c, a_bi[s], cmpge_c);
                                } else if (a_sbm & bit) {
                                    rec_probes_skipped++;
                                }
                                if (!found) {
                                    if (p_need[s]) {
                                        if (!pa75_sparse_probe_prehashed_impl(parent_pa, rk, &v, parent_quad, pbmode_c, p_bi[s], cmpge_c)) {
                                            v = base_ptr[off];
                                        }
                                    } else {
                                        if (p_sbm & bit) rec_probes_skipped++;
                                        v = base_ptr[off];
                                    }
                                }
                                ks[b_off + s] = p_hi | off; vs[b_off + s] = v;
                            }
                        } else {
                            for (uint32_t s = 0; s < 4u; s++) {
                                uint32_t off = offs[s];
                                uint32_t rk = rks[s];
                                uint64_t sbit = 1ULL << (off >> shift);
                                uint64_t v = 0;
                                int found = 0;
                                if (asbm & sbit) {
                                    found = pa75_sparse_probe_impl(arena, rk, &v, hfn, is_quad, bmode_c, hfn_c, cmpge_c);
                                } else if (a_sbm & bit) {
                                    rec_probes_skipped++;
                                }
                                if (!found) {
                                    if (psbm & sbit) {
                                        if (!pa75_sparse_probe_impl(parent_pa, rk, &v, phfn, parent_quad, pbmode_c, hfn_c, cmpge_c)) {
                                            v = base_ptr[off];
                                        }
                                    } else {
                                        if (p_sbm & bit) rec_probes_skipped++;
                                        v = base_ptr[off];
                                    }
                                }
                                ks[b_off + s] = p_hi | off; vs[b_off + s] = v;
                            }
                        }
                    }
                }
                if (rec_phb_rt) {
#if defined(__AVX512DQ__) && defined(__AVX512F__)
                    v_df_acc = _mm512_xor_si512(v_df_acc, _mm512_xor_si512(
                        mix64_x8(_mm512_loadu_si512((const void *)ks)),
                        _mm512_loadu_si512((const void *)vs)));
                    vec_blocks++;
                    rec_phb_hoisted_vecs++;
#else
                    flush_rec_vec8(ks, vs, &rxor, &vec_blocks);
                    rec_phb_hoisted_vecs++;
#endif
                } else {
                    flush_rec_vec8(ks, vs, &rxor, &vec_blocks);
                }
            }
#if defined(__AVX512DQ__) && defined(__AVX512F__)
            if (rec_phb_rt) v_rxor_asid = _mm512_xor_si512(v_rxor_asid, v_df_acc);
#endif
            continue;
        }
        uint32_t sr_o0 = (base_p * 37u + a * 17u) & 511u;
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t p = base_p + k;
            uint64_t bit = 1ULL << k;
            uint32_t o0, o1, o2, o3;
            if (ipc_rec_opt_c) {
                o0 = sr_o0;
                o1 = (o0 + 113u) & 511u;
                o2 = (o1 + 113u) & 511u;
                o3 = (o2 + 113u) & 511u;
                sr_o0 = (sr_o0 + 37u) & 511u;
                rec_sr_ver_pages++;
            } else {
                o0 = (p * 37u + 0u * 113u + a * 17u) & 511u;
                o1 = (p * 37u + 1u * 113u + a * 17u) & 511u;
                o2 = (p * 37u + 2u * 113u + a * 17u) & 511u;
                o3 = (p * 37u + 3u * 113u + a * 17u) & 511u;
            }
            uint64_t p_hi = a_hi | ((uint64_t)p << 9);
            if (!(any_bm & bit)) {
                if (flat_c) {
                    const uint32_t rkp = p << 9;
                    kbuf[bcnt] = p_hi | o0; vbuf[bcnt] = rslab[rkp | o0]; bcnt++;
                    kbuf[bcnt] = p_hi | o1; vbuf[bcnt] = rslab[rkp | o1]; bcnt++;
                    kbuf[bcnt] = p_hi | o2; vbuf[bcnt] = rslab[rkp | o2]; bcnt++;
                    kbuf[bcnt] = p_hi | o3; vbuf[bcnt] = rslab[rkp | o3]; bcnt++;
                    flat_reads += 4ULL;
                } else {
                    const uint64_t *rp = w->root_pages[p];
                    kbuf[bcnt] = p_hi | o0; vbuf[bcnt] = rp[o0]; bcnt++;
                    kbuf[bcnt] = p_hi | o1; vbuf[bcnt] = rp[o1]; bcnt++;
                    kbuf[bcnt] = p_hi | o2; vbuf[bcnt] = rp[o2]; bcnt++;
                    kbuf[bcnt] = p_hi | o3; vbuf[bcnt] = rp[o3]; bcnt++;
                }
            } else if (a_dbm & bit) {
                const uint64_t *dpv = dense_ptr_c ? arena->dense_ptr[p]->vals : arena->dense_pool[arena->dense_slot[p] - 1u].vals;
                kbuf[bcnt] = p_hi | o0; vbuf[bcnt] = dpv[o0]; bcnt++;
                kbuf[bcnt] = p_hi | o1; vbuf[bcnt] = dpv[o1]; bcnt++;
                kbuf[bcnt] = p_hi | o2; vbuf[bcnt] = dpv[o2]; bcnt++;
                kbuf[bcnt] = p_hi | o3; vbuf[bcnt] = dpv[o3]; bcnt++;
            } else {
                uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_GT_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                int p_is_dense = (p_dbm & bit) ? 1 : 0;
                uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_GT_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                const uint64_t *base_ptr = p_is_dense
                    ? (dense_ptr_c ? parent_pa->dense_ptr[p]->vals : parent_pa->dense_pool[parent_pa->dense_slot[p] - 1u].vals)
                    : (flat_c ? (rslab + ((size_t)p << 9)) : w->root_pages[p]);
                if (flat_c && !p_is_dense) flat_reads += 4ULL;
                uint32_t offs[4] = {o0, o1, o2, o3};
                uint32_t rks[4]  = {(p << 9) | o0, (p << 9) | o1, (p << 9) | o2, (p << 9) | o3};

                /* v7.1: Evaluate 4-Offset m4 Sector-Mask Fast-Skip BEFORE do_pf_b */
                const uint64_t m4 = (1ULL << (o0 >> shift)) | (1ULL << (o1 >> shift))
                                  | (1ULL << (o2 >> shift)) | (1ULL << (o3 >> shift));
                if (rec_b16 && __builtin_expect(((asbm | psbm) & m4) == 0ULL, 1)) {
                    rec_probes_skipped += ((a_sbm & bit) ? 4ULL : 0ULL)
                                        + ((!p_is_dense && (p_sbm & bit)) ? 4ULL : 0ULL);
                    kbuf[bcnt] = p_hi | o0; vbuf[bcnt] = base_ptr[o0]; bcnt++;
                    kbuf[bcnt] = p_hi | o1; vbuf[bcnt] = base_ptr[o1]; bcnt++;
                    kbuf[bcnt] = p_hi | o2; vbuf[bcnt] = base_ptr[o2]; bcnt++;
                    kbuf[bcnt] = p_hi | o3; vbuf[bcnt] = base_ptr[o3]; bcnt++;
                    rec_ver_m4_skips++;
                } else if (do_pf_b) {
                    /* 4-Way Prefetched Dirty-Page Recovery Verification Scan (m4-guarded) */
                    uint64_t sbits[4] = {
                        1ULL << (o0 >> shift), 1ULL << (o1 >> shift),
                        1ULL << (o2 >> shift), 1ULL << (o3 >> shift)
                    };
                    uint32_t a_bi[4], p_bi[4];
                    uint8_t  a_need[4], p_need[4];

                    for (uint32_t s = 0; s < 4u; s++) {
                        a_need[s] = (asbm & sbits[s]) ? 1u : 0u;
                        if (a_need[s]) {
                            a_bi[s] = hash_bucket_v75_c(rks[s], b_mask, b_shift, hfn, a_sh, hfn_c);
                            __builtin_prefetch(&arena->slab->key_gen[a_bi[s] << a_sh], 0, 2);
                        }
                        p_need[s] = (!p_is_dense && (psbm & sbits[s])) ? 1u : 0u;
                        if (p_need[s]) {
                            p_bi[s] = hash_bucket_v75_c(rks[s], pb_mask, pb_shift, phfn, p_sh, hfn_c);
                            __builtin_prefetch(&parent_pa->slab->key_gen[p_bi[s] << p_sh], 0, 2);
                        }
                    }
                    rec_pf_pgs++;

                    for (uint32_t s = 0; s < 4u; s++) {
                        uint32_t off = offs[s];
                        uint32_t rk = rks[s];
                        uint64_t v = 0;
                        int found = 0;
                        if (a_need[s]) {
                            found = pa75_sparse_probe_prehashed_impl(arena, rk, &v, is_quad, bmode_c, a_bi[s], cmpge_c);
                        } else if (a_sbm & bit) {
                            rec_probes_skipped++;
                        }
                        if (!found) {
                            if (p_is_dense) {
                                v = base_ptr[off];
                            } else if (p_need[s]) {
                                if (!pa75_sparse_probe_prehashed_impl(parent_pa, rk, &v, parent_quad, pbmode_c, p_bi[s], cmpge_c)) {
                                    v = base_ptr[off];
                                }
                            } else {
                                if (p_sbm & bit) rec_probes_skipped++;
                                v = base_ptr[off];
                            }
                        }
                        kbuf[bcnt] = p_hi | off; vbuf[bcnt] = v; bcnt++;
                    }
                } else {
                    for (uint32_t s = 0; s < 4u; s++) {
                        uint32_t off = offs[s];
                        uint32_t rk = rks[s];
                        uint64_t sbit = 1ULL << (off >> shift);
                        uint64_t v = 0;
                        int found = 0;
                        if (asbm & sbit) {
                            found = pa75_sparse_probe_impl(arena, rk, &v, hfn, is_quad, bmode_c, hfn_c, cmpge_c);
                        } else if (a_sbm & bit) {
                            rec_probes_skipped++;
                        }
                        if (!found) {
                            if (p_is_dense) {
                                v = base_ptr[off];
                            } else if (psbm & sbit) {
                                if (!pa75_sparse_probe_impl(parent_pa, rk, &v, phfn, parent_quad, pbmode_c, hfn_c, cmpge_c)) {
                                    v = base_ptr[off];
                                }
                            } else {
                                if (p_sbm & bit) rec_probes_skipped++;
                                v = base_ptr[off];
                            }
                        }
                        kbuf[bcnt] = p_hi | off; vbuf[bcnt] = v; bcnt++;
                    }
                }
            }
            if (bcnt == 8u) {
                if (rec_phb_rt) {
#if defined(__AVX512DQ__) && defined(__AVX512F__)
                    v_rxor_asid = _mm512_xor_si512(v_rxor_asid, _mm512_xor_si512(
                        mix64_x8(_mm512_load_si512((const void *)kbuf)),
                        _mm512_load_si512((const void *)vbuf)));
                    vec_blocks++;
                    rec_phb_hoisted_vecs++;
#else
                    flush_rec_vec8(kbuf, vbuf, &rxor, &vec_blocks);
                    rec_phb_hoisted_vecs++;
#endif
                } else {
                    flush_rec_vec8(kbuf, vbuf, &rxor, &vec_blocks);
                }
                bcnt = 0u;
            }
        }
    }
#if defined(__AVX512DQ__) && defined(__AVX512F__)
    if (rec_phb_rt) rxor ^= hxor_m512i(v_rxor_asid);
#endif
    for (uint32_t i = 0; i < bcnt; i++) rxor ^= mix64(kbuf[i]) ^ vbuf[i];

    sh->asid_rec_xor[a] = rxor;
    sh->asid_rec_promoted[a] = promoted;
    sh->asid_pass0_skips[a] = pass0_skipped;
    sh->asid_filter_rec_skips[a] = rec_probes_skipped;
    sh->asid_vec_blocks[a] += vec_blocks;
    sh->asid_rec_pf_batches[a] += rec_pf_b;
    sh->asid_pipe_prehash_batches[a] += pipe_prehash_b;
    sh->asid_rec_unique_inserts[a] += rec_unique_ins;
    sh->asid_rec_pf_pages[a] += rec_pf_pgs;
    sh->asid_flat_root_reads[a] += flat_reads;
    sh->asid_rec_batch16_multiseg[a] += rec_b16_ms_b;
    sh->asid_rec_rev_hit_skips[a] += rec_rev_skips;
    sh->asid_rec_ver_m4_fast_skips[a] += rec_ver_m4_skips;
    sh->asid_rec_sr_ver_pages[a] += rec_sr_ver_pages;
    sh->asid_rec_branchless_commits[a] += rec_bl_commits;
    sh->asid_rec_dense_rev_skips[a] += rec_dense_rev_skips;
    sh->asid_rec_ver_dense_free_blks[a] += rec_ver_df_blks;
    sh->asid_rec_pf_decoupled_batches[a] += rec_pf_dec_batches;
    sh->asid_rec_pf_val_lines[a] += rec_pf_val_lines;
    sh->asid_rec_pf_older_val_lines[a] += rec_pf_older_val_lines;
    sh->asid_rec_phb_pf_blks[a] += rec_phb_pf_blks;
    sh->asid_rec_phb_hoisted_vecs[a] += rec_phb_hoisted_vecs;
    sh->asid_rec_deferred_promos[a] += rec_deferred_promos;
}

#define DEFINE_REC_S64_PAIR(name, BM_C, PBM_C, suf, HFN_C, CMPGE_C, FLAT_C, IPC_REC_OPT_C, REC_FAST_C, DENSE_PTR_C, REC_PF_VAL_ALL_C) \
static __attribute__((noinline)) void rec_##name##_ll_##suf(V75Shared *sh, uint32_t a, PackedArena75 *ar, const PackedArena75 *p, int dpa, int dpb) { recover_asid_body_impl(sh, a, ar, p, dpa, dpb, 0, 0, 1, (BM_C), (PBM_C), (HFN_C), (CMPGE_C), (FLAT_C), (IPC_REC_OPT_C), (REC_FAST_C), (DENSE_PTR_C), (REC_PF_VAL_ALL_C)); } \
static __attribute__((noinline)) void rec_##name##_ql_##suf(V75Shared *sh, uint32_t a, PackedArena75 *ar, const PackedArena75 *p, int dpa, int dpb) { recover_asid_body_impl(sh, a, ar, p, dpa, dpb, 1, 0, 1, (BM_C), (PBM_C), (HFN_C), (CMPGE_C), (FLAT_C), (IPC_REC_OPT_C), (REC_FAST_C), (DENSE_PTR_C), (REC_PF_VAL_ALL_C)); } \
static __attribute__((noinline)) void rec_##name##_qq_##suf(V75Shared *sh, uint32_t a, PackedArena75 *ar, const PackedArena75 *p, int dpa, int dpb) { recover_asid_body_impl(sh, a, ar, p, dpa, dpb, 1, 1, 1, (BM_C), (PBM_C), (HFN_C), (CMPGE_C), (FLAT_C), (IPC_REC_OPT_C), (REC_FAST_C), (DENSE_PTR_C), (REC_PF_VAL_ALL_C)); }

DEFINE_REC_S64_PAIR(b4_p4,   (int)GNO_GT_MODE_GT_B4,  (int)GNO_GT_MODE_GT_B4,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b8_p8,   (int)GNO_GT_MODE_GT_B8,  (int)GNO_GT_MODE_GT_B8,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b4_p4,   (int)GNO_GT_MODE_GT_B4,  (int)GNO_GT_MODE_GT_B4,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b8_p8,   (int)GNO_GT_MODE_GT_B8,  (int)GNO_GT_MODE_GT_B8,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1)

static __attribute__((noinline)) void rec_gen_cf(V75Shared *sh, uint32_t a, PackedArena75 *ar, const PackedArena75 *p, int dpa, int dpb, int q, int pq, int cmpge, int flat, int ipc_rec_opt, int rec_fast, int dense_ptr, int rec_pf_val_all) {
    recover_asid_body_impl(sh, a, ar, p, dpa, dpb, q, pq, 0, 0, 0, -1, cmpge, flat, ipc_rec_opt, rec_fast, dense_ptr, rec_pf_val_all);
}

static void recover_asid_v75(V75Shared *sh, uint32_t a, PackedArena75 *arena) {
    uint32_t parent_idx = (a >= GNO_GT_GEN1_END) ? (1u + (a - GNO_GT_GEN1_END) / 2u) : a;
    const PackedArena75 *parent_pa = sh->gen1_pa[parent_idx];
    uint32_t use_quad = resolve_quad_v75(sh);
    int gate_fired = 0;
    uint32_t bmode = resolve_bmode_v75(sh, 0, &gate_fired);
    int cmpge = (sh->cfg.cmpge_live_mode != 0u) ? 1 : 0;
    int flat  = (sh->cfg.flat_root_mode != 0u) ? 1 : 0;
    int ipc_rec_opt = (sh->cfg.ipc_rec_opt_mode != 0u) ? 1 : 0;
    int rec_fast = (sh->cfg.rec_fast_opt_mode != 0u) ? 1 : 0;
    int dense_ptr = (sh->cfg.dense_ptr_mode != 0u) ? 1 : 0;
    int rec_pf_val_all = (sh->cfg.rec_pf_val_all_mode != 0u) ? 1 : 0;
    if (sh->cfg.probe_step_mode == GNO_GT_PROBE_ADAPTIVE && use_quad) {
        sh->asid_adaptive_quad[a]++;
    }
    if (gate_fired) {
        sh->asid_adaptive_b16[a]++;
        sh->asid_b16_gate_triggered[a]++;
    }
    if (bmode == GNO_GT_MODE_GT_B16) sh->asid_b16_executed[a]++;
    if (cmpge) sh->asid_cmpge_fastpath[a]++;
    pa75_reset(arena, sh->cfg.hash_fn, sh->chains[a]->total_recs, sh->cfg.promote_thresh,
               sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad, bmode, sh->cfg.epoch_slot_bm_mode);

    uint32_t dummy_gate = 0u;
    int exec_do_pf = resolve_pf_v75(sh, &dummy_gate);
    int do_pf_a = 0, do_pf_b = 0;
    resolve_rec_pf_v75(sh, sh->chains[a]->total_recs, exec_do_pf, &do_pf_a, &do_pf_b);
    int is_sec64 = (sh->filter_gran == GNO_GT_FILTER_SECTOR64);
    int pq = parent_pa->use_quad ? 1 : 0;
    uint32_t pbmode = parent_pa->bucket_mode;
    uint32_t hfn = sh->cfg.hash_fn;

    int dispatched = 0;
    if (rec_pf_val_all && dense_ptr && rec_fast && ipc_rec_opt && cmpge && flat && is_sec64 && (hfn == GNO_GT_HASH_FIB_HIGH || hfn == GNO_GT_HASH_MURMUR3)) {
        int is_fh = (hfn == GNO_GT_HASH_FIB_HIGH);
        if (bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
            dispatched = 1;
            if (is_fh) { if (!use_quad) rec_b16_p16_ll_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p16_ql_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p16_qq_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); }
            else       { if (!use_quad) rec_b16_p16_ll_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p16_ql_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p16_qq_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); }
        } else if (bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
            dispatched = 1;
            if (is_fh) { if (!use_quad) rec_b16_p4_ll_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p4_ql_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p4_qq_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); }
            else       { if (!use_quad) rec_b16_p4_ll_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p4_ql_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p4_qq_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); }
        } else if (bmode == GNO_GT_MODE_GT_B8 && pbmode == GNO_GT_MODE_GT_B8) {
            dispatched = 1;
            if (is_fh) { if (!use_quad) rec_b8_p8_ll_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b8_p8_ql_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b8_p8_qq_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); }
            else       { if (!use_quad) rec_b8_p8_ll_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b8_p8_ql_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b8_p8_qq_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); }
        } else if (bmode == GNO_GT_MODE_GT_B4 && pbmode == GNO_GT_MODE_GT_B4) {
            dispatched = 1;
            if (is_fh) { if (!use_quad) rec_b4_p4_ll_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b4_p4_ql_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b4_p4_qq_fh(sh, a, arena, parent_pa, do_pf_a, do_pf_b); }
            else       { if (!use_quad) rec_b4_p4_ll_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b4_p4_ql_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b4_p4_qq_m3(sh, a, arena, parent_pa, do_pf_a, do_pf_b); }
        }
    }
    if (dispatched) {
        sh->asid_hash_fastpath[a]++;
    } else {
        sh->asid_hash_fallback[a]++;
        rec_gen_cf(sh, a, arena, parent_pa, do_pf_a, do_pf_b, (int)use_quad, pq, cmpge, flat, ipc_rec_opt, rec_fast, dense_ptr, rec_pf_val_all);
    }
}

typedef struct {
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    pthread_t        threads[GNO_GT_MAX_WORKERS];
    PackedArena75    gen1_bank[GNO_GT_GEN1_END];
    PackedArena75    worker_arenas[GNO_GT_MAX_WORKERS];
    CkptSlab75       ckpt_slabs[GNO_GT_NUM_ASIDS];
    uint32_t         n_spawned;
    int              initialized;
    _Atomic int      shutdown;
    _Atomic uint64_t job_epoch;
    _Atomic uint32_t job_kind;
    _Atomic uint32_t active_workers;
    _Atomic uint32_t workers_done;
    V75Shared       *cur_sh;
} GnoGtPool75;

static GnoGtPool75 g_pool75;

#endif /* GNO_V75_REC_PHASE_B_H */
