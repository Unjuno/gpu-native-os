#ifndef GNO_V75_IPC_DAG_H
#define GNO_V75_IPC_DAG_H

#if defined(__AVX512DQ__) && defined(__AVX512F__)
static inline __attribute__((always_inline)) __m512i xor_sector8_vec8_acc75(
    __m512i v_acc, uint64_t key_hi, uint32_t base_key, const uint64_t * restrict vals
) {
    const __m512i v_lane = _mm512_setr_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
    __m512i vk = _mm512_add_epi64(_mm512_set1_epi64((long long)(key_hi | (uint64_t)base_key)), v_lane);
    __m512i vv = _mm512_loadu_si512((const void *)vals);
    return _mm512_xor_si512(v_acc, _mm512_xor_si512(mix64_x8(vk), vv));
}

static inline __attribute__((always_inline)) __m512i xor_slice64_vec8_acc75(
    __m512i v_acc, uint64_t key_hi, uint32_t base_key, const uint64_t * restrict vals
) {
    const __m512i v_lane = _mm512_setr_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
    const __m512i v_step = _mm512_set1_epi64(8LL);
    __m512i vk = _mm512_add_epi64(_mm512_set1_epi64((long long)(key_hi | (uint64_t)base_key)), v_lane);
    for (uint32_t c = 0u; c < 64u; c += 8u) {
        __m512i vv = _mm512_loadu_si512((const void *)(vals + c));
        v_acc = _mm512_xor_si512(v_acc, _mm512_xor_si512(mix64_x8(vk), vv));
        vk = _mm512_add_epi64(vk, v_step);
    }
    return v_acc;
}
#endif


static inline __attribute__((always_inline)) uint64_t ipc_consume_sector64_impl(
    const V75Workload *w, const PackedArena75 *spa, uint64_t key_hi,
    uint32_t base_key, uint32_t shfn,
    uint64_t *ipc_chunks_skipped, uint64_t *vec_blocks, uint64_t *ipc_inc_hash_sectors,
    void *v_ipc_ptr, const int ipc_opt75,
    const int sbmode_c, const int sq, const int hfn_c, const int cmpge_c, const int flat_c,
    const int ipc_rec_opt_c
) {
    (void)v_ipc_ptr;
    const uint32_t pg  = base_key >> 9;
    const uint32_t off = base_key & 511u;
    const uint64_t *rp_base = flat_c ? (w->root_slab + base_key) : &w->root_pages[pg][off];
    const uint32_t sbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 3)) & 0xFFULL);
    if (sbm == 0u) {
        *ipc_chunks_skipped += 8ULL;
        *vec_blocks += 8ULL;
#if defined(__AVX512DQ__) && defined(__AVX512F__)
        if (ipc_opt75) {
            *(__m512i *)v_ipc_ptr = xor_slice64_vec8_acc75(*(__m512i *)v_ipc_ptr, key_hi, base_key, rp_base);
            return 0ULL;
        }
#endif
        return xor_slice64_vec8(key_hi, base_key, rp_base);
    }
    uint64_t acc = 0ULL;
    const uint32_t b_shift = spa->bucket_shift;
    for (uint32_t c = 0u; c < 8u; c++) {
        const uint32_t coff  = c << 3;
        const uint32_t cbase = base_key + coff;
        if (!(sbm & (1u << c))) {
            (*ipc_chunks_skipped)++;
#if defined(__AVX512DQ__) && defined(__AVX512F__)
            if (ipc_opt75) {
                *(__m512i *)v_ipc_ptr = xor_sector8_vec8_acc75(*(__m512i *)v_ipc_ptr, key_hi, cbase, &rp_base[coff]);
            } else
#endif
            acc ^= xor_sector8_vec8(key_hi, cbase, &rp_base[coff]);
        } else {
            uint64_t vbuf[8] __attribute__((aligned(64)));
            if (ipc_rec_opt_c && (hfn_c == (int)GNO_GT_HASH_FIB_HIGH || (hfn_c < 0 && shfn == GNO_GT_HASH_FIB_HIGH))) {
                if (ipc_opt75) {
                    uint32_t bis[8];
                    uint32_t h = cbase * 2654435761u;
                    const uint32_t s_sh = (sbmode_c == (int)GNO_GT_MODE_GT_B16) ? 4u : ((sbmode_c == (int)GNO_GT_MODE_GT_B8) ? 3u : 2u);
                    const uint32_t * restrict skg = spa->slab->key_gen;
                    for (uint32_t j = 0u; j < 8u; j++) {
                        bis[j] = h >> b_shift;
                        h += 2654435761u;
                        __builtin_prefetch(&skg[bis[j] << s_sh], 0, 2);
                    }
                    for (uint32_t j = 0u; j < 8u; j++) {
                        uint64_t v = 0ULL;
                        if (!pa75_sparse_probe_prehashed_impl(spa, cbase + j, &v, sq, sbmode_c, bis[j], cmpge_c)) v = rp_base[coff + j];
                        vbuf[j] = v;
                    }
                } else {
                    uint32_t h = cbase * 2654435761u;
                    for (uint32_t j = 0u; j < 8u; j++) {
                        uint32_t bi = h >> b_shift;
                        h += 2654435761u;
                        uint64_t v = 0ULL;
                        if (!pa75_sparse_probe_prehashed_impl(spa, cbase + j, &v, sq, sbmode_c, bi, cmpge_c)) v = rp_base[coff + j];
                        vbuf[j] = v;
                    }
                }
                (*ipc_inc_hash_sectors)++;
            } else {
                for (uint32_t j = 0u; j < 8u; j++) {
                    uint64_t v = 0ULL;
                    if (!pa75_sparse_probe_impl(spa, cbase + j, &v, shfn, sq, sbmode_c, hfn_c, cmpge_c)) v = rp_base[coff + j];
                    vbuf[j] = v;
                }
            }
#if defined(__AVX512DQ__) && defined(__AVX512F__)
            if (ipc_opt75) {
                *(__m512i *)v_ipc_ptr = xor_sector8_vec8_acc75(*(__m512i *)v_ipc_ptr, key_hi, cbase, vbuf);
            } else
#endif
            acc ^= xor_sector8_vec8(key_hi, cbase, vbuf);
        }
        (*vec_blocks)++;
    }
    return acc;
}

static inline __attribute__((always_inline)) uint64_t ipc_consume_line128_impl(
    const V75Workload *w, const PackedArena75 *spa, uint64_t key_hi,
    uint32_t base_key, uint32_t shfn,
    uint64_t *ipc_chunks_skipped, uint64_t *vec_blocks,
    const int sbmode_c, const int sq, const int hfn_c, const int cmpge_c, const int flat_c
) {
    const uint32_t pg  = base_key >> 9;
    const uint32_t off = base_key & 511u;
    const uint64_t *rp_base = flat_c ? (w->root_slab + base_key) : &w->root_pages[pg][off];
    const uint32_t lbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 4)) & 0xFULL);
    if (lbm == 0u) {
        *ipc_chunks_skipped += 4ULL;
        *vec_blocks += 8ULL;
        return xor_slice64_vec8(key_hi, base_key, rp_base);
    }
    uint64_t acc = 0ULL;
    for (uint32_t c = 0u; c < 4u; c++) {
        const uint32_t coff  = c << 4;
        const uint32_t cbase = base_key + coff;
        if (!(lbm & (1u << c))) {
            (*ipc_chunks_skipped)++;
            acc ^= xor_sector8_vec8(key_hi, cbase, &rp_base[coff]);
            acc ^= xor_sector8_vec8(key_hi, cbase + 8u, &rp_base[coff + 8u]);
        } else {
            uint64_t vbuf[16] __attribute__((aligned(64)));
            for (uint32_t j = 0u; j < 16u; j++) {
                uint64_t v = 0ULL;
                if (!pa75_sparse_probe_impl(spa, cbase + j, &v, shfn, sq, sbmode_c, hfn_c, cmpge_c)) v = rp_base[coff + j];
                vbuf[j] = v;
            }
            acc ^= xor_sector8_vec8(key_hi, cbase, vbuf);
            acc ^= xor_sector8_vec8(key_hi, cbase + 8u, vbuf + 8);
        }
        *vec_blocks += 2ULL;
    }
    return acc;
}

static inline __attribute__((always_inline)) void ipc_consume_ring_impl(
    const V75Shared *sh, uint32_t a,
    uint64_t *out_ipc_xor, uint64_t *out_cap_faults,
    uint64_t *out_chunks_skipped, uint64_t *out_vec_blocks,
    uint64_t *out_fastpath_slices, uint64_t *out_flat_reads,
    uint64_t *out_inc_hash_sectors,
    const int fgran_c, const int sbmode_c, const int sq, const int hfn_c,
    const int cmpge_c, const int flat_c, const int ipc_rec_opt_c, const int dense_ptr_c
) {
    const V75Workload *w = sh->w;
    uint64_t ipc_xor = 0, cap_faults = 0, skips = 0, vblks = 0, fp_slices = 0, flat_reads = 0, inc_hash_sec = 0;
    const int ipc_opt75 = (sh->cfg.ipc_hoist_pf_mode != 0u) ? 1 : 0;
#if defined(__AVX512DQ__) && defined(__AVX512F__)
    __m512i v_ipc_acc = _mm512_setzero_si512();
#else
    uint64_t v_ipc_acc = 0ULL;
#endif
    const PackedArena75 *hoisted_spa = (a >= GNO_GT_GEN1_END) ? sh->gen1_pa[1u + (a - GNO_GT_GEN1_END) / 2u] : NULL;
    const int hoisted_spa_has_dense = (hoisted_spa != NULL && hoisted_spa->dense_cnt != 0u) ? 1 : 0;
    for (const VecRingSeg73 *seg = sh->rings[a].head; seg; seg = seg->next) {
        for (uint32_t m = 0; m < seg->count; m++) {
            const GnoGtIpcDesc *d = &seg->descs[m];
            if (ipc_opt75 && flat_c && m + 2u < seg->count) {
                const uint32_t nbk = seg->descs[m + 2u].base_key;
                __builtin_prefetch(&w->root_slab[nbk], 0, 1);
                __builtin_prefetch(&w->root_slab[nbk + 32u], 0, 1);
            }
            const GnoGtCapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
            if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_GT_CAP_R)) {
                cap_faults++;
                continue;
            }
            const PackedArena75 *spa = sh->gen1_pa[d->sender_asid];
            const uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
            const uint32_t pg  = d->base_key >> 9;
            const uint32_t off = d->base_key & 511u;
            const uint32_t shfn = spa->hfn;
            const int eff_sq = (sq >= 0) ? sq : (spa->use_quad ? 1 : 0);
            const int spa_has_dense = ipc_rec_opt_c
                ? ((spa == hoisted_spa) ? hoisted_spa_has_dense : (spa->dense_cnt != 0u))
                : (spa->dense_cnt != 0u);
            const uint64_t *dense_vals_ptr = NULL;
            if (dense_ptr_c) {
                const DensePage75 *sdp = spa_has_dense ? spa->dense_ptr[pg] : NULL;
                if (__builtin_expect(sdp != NULL, 0)) dense_vals_ptr = sdp->vals;
            } else {
                uint16_t sdi = spa_has_dense ? spa->dense_slot[pg] : 0u;
                if (__builtin_expect(sdi != 0u, 0)) dense_vals_ptr = spa->dense_pool[sdi - 1u].vals;
            }
            uint64_t acc;
            if (__builtin_expect(dense_vals_ptr != NULL, 0)) {
#if defined(__AVX512DQ__) && defined(__AVX512F__)
                if (ipc_opt75) { v_ipc_acc = xor_slice64_vec8_acc75(v_ipc_acc, key_hi, d->base_key, &dense_vals_ptr[off]); acc = 0ULL; } else
#endif
                acc = xor_slice64_vec8(key_hi, d->base_key, &dense_vals_ptr[off]);
                vblks += 8ULL;
                if (hfn_c >= 0 && fgran_c == (int)GNO_GT_FILTER_SECTOR64) fp_slices++;
            } else if (fgran_c == (int)GNO_GT_FILTER_SECTOR64 || (fgran_c < 0 && sh->filter_gran == GNO_GT_FILTER_SECTOR64)) {
                acc = ipc_consume_sector64_impl(w, spa, key_hi, d->base_key, shfn, &skips, &vblks, &inc_hash_sec, &v_ipc_acc, ipc_opt75, sbmode_c, eff_sq, hfn_c, cmpge_c, flat_c, ipc_rec_opt_c);
                if (flat_c) flat_reads += GNO_GT_SLICE_WORDS;
                if (hfn_c >= 0 && fgran_c == (int)GNO_GT_FILTER_SECTOR64) fp_slices++;
            } else if (fgran_c == (int)GNO_GT_FILTER_LINE128 || (fgran_c < 0 && sh->filter_gran == GNO_GT_FILTER_LINE128)) {
                acc = ipc_consume_line128_impl(w, spa, key_hi, d->base_key, shfn, &skips, &vblks, sbmode_c, eff_sq, hfn_c, cmpge_c, flat_c);
                if (flat_c) flat_reads += GNO_GT_SLICE_WORDS;
            } else {
                const uint64_t *rp_base = flat_c ? (w->root_slab + d->base_key) : &w->root_pages[pg][off];
                if (flat_c) flat_reads += GNO_GT_SLICE_WORDS;
                if (!(spa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                    acc = xor_slice64_vec8(key_hi, d->base_key, rp_base);
                } else {
                    uint64_t vbuf[GNO_GT_SLICE_WORDS] __attribute__((aligned(64)));
                    for (uint32_t j = 0u; j < GNO_GT_SLICE_WORDS; j++) {
                        uint64_t v = 0ULL;
                        if (!pa75_sparse_probe_impl(spa, d->base_key + j, &v, shfn, eff_sq, sbmode_c, hfn_c, cmpge_c)) v = rp_base[j];
                        vbuf[j] = v;
                    }
                    acc = xor_slice64_vec8(key_hi, d->base_key, vbuf);
                }
                vblks += 8ULL;
            }
            ipc_xor ^= acc;
        }
    }
#if defined(__AVX512DQ__) && defined(__AVX512F__)
    if (ipc_opt75) ipc_xor ^= hxor_m512i(v_ipc_acc);
#else
    (void)v_ipc_acc;
#endif
    *out_ipc_xor ^= ipc_xor;
    *out_cap_faults += cap_faults;
    *out_chunks_skipped += skips;
    *out_vec_blocks += vblks;
    *out_fastpath_slices += fp_slices;
    *out_flat_reads += flat_reads;
    *out_inc_hash_sectors += inc_hash_sec;
}

#define DEFINE_IPC_S64_BM(bname, BM_C, suf, HFN_C, CMPGE_C, FLAT_C, IPC_OPT_C, DENSE_PTR_C) \
static __attribute__((noinline)) void ipc_ring_s64_##bname##_l_##suf(const V75Shared *sh, uint32_t a, uint64_t *ix, uint64_t *cf, uint64_t *sk, uint64_t *vb, uint64_t *fp, uint64_t *fr, uint64_t *ihs) { ipc_consume_ring_impl(sh, a, ix, cf, sk, vb, fp, fr, ihs, (int)GNO_GT_FILTER_SECTOR64, (BM_C), 0, (HFN_C), (CMPGE_C), (FLAT_C), (IPC_OPT_C), (DENSE_PTR_C)); } \
static __attribute__((noinline)) void ipc_ring_s64_##bname##_q_##suf(const V75Shared *sh, uint32_t a, uint64_t *ix, uint64_t *cf, uint64_t *sk, uint64_t *vb, uint64_t *fp, uint64_t *fr, uint64_t *ihs) { ipc_consume_ring_impl(sh, a, ix, cf, sk, vb, fp, fr, ihs, (int)GNO_GT_FILTER_SECTOR64, (BM_C), 1, (HFN_C), (CMPGE_C), (FLAT_C), (IPC_OPT_C), (DENSE_PTR_C)); }

DEFINE_IPC_S64_BM(b4,  (int)GNO_GT_MODE_GT_B4,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1)
DEFINE_IPC_S64_BM(b8,  (int)GNO_GT_MODE_GT_B8,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1)
DEFINE_IPC_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1)
DEFINE_IPC_S64_BM(b4,  (int)GNO_GT_MODE_GT_B4,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1)
DEFINE_IPC_S64_BM(b8,  (int)GNO_GT_MODE_GT_B8,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1)
DEFINE_IPC_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1)

static __attribute__((noinline)) void ipc_ring_gen_cf(const V75Shared *sh, uint32_t a, uint64_t *ix, uint64_t *cf, uint64_t *sk, uint64_t *vb, uint64_t *fp, uint64_t *fr, uint64_t *ihs, int cmpge, int flat, int ipc_opt, int dense_ptr) {
    ipc_consume_ring_impl(sh, a, ix, cf, sk, vb, fp, fr, ihs, -1, 0, -1, -1, cmpge, flat, ipc_opt, dense_ptr);
}

static void exec_phase1_v75(V75Shared *sh, uint32_t a, PackedArena75 *pa) {
    const V75Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    int gate_fired = 0;
    uint32_t bmode = resolve_bmode_v75(sh, 0, &gate_fired);
    int cmpge = (sh->cfg.cmpge_live_mode != 0u) ? 1 : 0;
    int flat  = (sh->cfg.flat_root_mode != 0u) ? 1 : 0;
    int dense_opt = (sh->cfg.dense_opt_mode != 0u) ? 1 : 0;
    int ipc_rec_opt = (sh->cfg.ipc_rec_opt_mode != 0u) ? 1 : 0;
    int dense_hot = (sh->cfg.dense_hot_spec_mode != 0u) ? 1 : 0;
    int dense_ptr = (sh->cfg.dense_ptr_mode != 0u) ? 1 : 0;
    int lazy_bm    = (sh->cfg.lazy_dense_bm_mode != 0u) ? 1 : 0;
    int epoch_bm   = (sh->cfg.epoch_slot_bm_mode != 0u) ? 1 : 0;
    int pred_dense = (sh->cfg.pred_dense_exec_mode != 0u) ? 1 : 0;
    if (gate_fired) {
        sh->asid_adaptive_b16[a]++;
        sh->asid_b16_gate_triggered[a]++;
    }
    if (bmode == GNO_GT_MODE_GT_B16) sh->asid_b16_executed[a]++;
    if (cmpge) sh->asid_cmpge_fastpath[a]++;

    uint32_t parent_idx = (a >= GNO_GT_GEN1_END) ? (1u + (a - GNO_GT_GEN1_END) / 2u) : a;
    const PackedArena75 *parent_pa = sh->gen1_pa[parent_idx];
    int p_quad = parent_pa->use_quad ? 1 : 0;
    uint32_t pbmode = parent_pa->bucket_mode;
    uint32_t hfn = sh->cfg.hash_fn;

    uint64_t ipc_xor = 0, cap_faults = 0, ipc_chunks_skipped = 0, vec_blocks = 0, ipc_fp_slices = 0, ipc_flat_reads = 0, ipc_inc_sec = 0;
    double t_ipc = 0.0;

    if (a >= GNO_GT_GEN1_END) {
        double ti0 = now_us();
        if (dense_ptr && ipc_rec_opt && cmpge && flat && fgran == GNO_GT_FILTER_SECTOR64 && hfn == GNO_GT_HASH_FIB_HIGH) {
            if (pbmode == GNO_GT_MODE_GT_B16) {
                if (p_quad) ipc_ring_s64_b16_q_fh(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
                else        ipc_ring_s64_b16_l_fh(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            } else if (pbmode == GNO_GT_MODE_GT_B8) {
                if (p_quad) ipc_ring_s64_b8_q_fh(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
                else        ipc_ring_s64_b8_l_fh(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            } else {
                if (p_quad) ipc_ring_s64_b4_q_fh(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
                else        ipc_ring_s64_b4_l_fh(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            }
        } else if (dense_ptr && ipc_rec_opt && cmpge && flat && fgran == GNO_GT_FILTER_SECTOR64 && hfn == GNO_GT_HASH_MURMUR3) {
            if (pbmode == GNO_GT_MODE_GT_B16) {
                if (p_quad) ipc_ring_s64_b16_q_m3(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
                else        ipc_ring_s64_b16_l_m3(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            } else if (pbmode == GNO_GT_MODE_GT_B8) {
                if (p_quad) ipc_ring_s64_b8_q_m3(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
                else        ipc_ring_s64_b8_l_m3(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            } else {
                if (p_quad) ipc_ring_s64_b4_q_m3(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
                else        ipc_ring_s64_b4_l_m3(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            }
        } else {
            ipc_ring_gen_cf(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec, cmpge, flat, ipc_rec_opt, dense_ptr);
        }
        t_ipc = now_us() - ti0;
    }

    uint32_t expected = predict_recs_v75(sh, a);
    uint32_t safe_exp = expected * 2u;
    uint32_t cap_writes = (w->p1_len[a] * 60u) / 100u + 64u;
    if (safe_exp > cap_writes) safe_exp = cap_writes;
    uint32_t use_quad = resolve_quad_v75(sh);
    if (sh->cfg.probe_step_mode == GNO_GT_PROBE_ADAPTIVE && use_quad) {
        sh->asid_adaptive_quad[a]++;
    }
    pa75_reset(pa, sh->cfg.hash_fn, safe_exp, sh->cfg.promote_thresh, sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad, bmode, (uint32_t)epoch_bm);

    uint32_t tx_gate = 0u;
    int do_pf = resolve_pf_v75(sh, &tx_gate);
    if (do_pf) sh->asid_pf_gate_enabled[a]++;
    else       sh->asid_pf_gate_bypassed[a]++;

    int is_sec64 = (fgran == GNO_GT_FILTER_SECTOR64);
    int dispatched = 0;
    const int p_df_spec = (sh->cfg.parent_df_spec_mode != 0u && parent_pa->dense_cnt == 0u) ? 1 : 0;

    if (pred_dense && lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && (hfn == GNO_GT_HASH_FIB_HIGH || hfn == GNO_GT_HASH_MURMUR3)) {
        int is_fh = (hfn == GNO_GT_HASH_FIB_HIGH);
        if (bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
            dispatched = 1;
            if (is_fh) {
                if (do_pf) { if (!use_quad) exec_p1_b16_p16_ll_pf1_fh(sh, a, pa, parent_pa, tx_gate); else if (!p_quad) exec_p1_b16_p16_ql_pf1_fh(sh, a, pa, parent_pa, tx_gate); else exec_p1_b16_p16_qq_pf1_fh(sh, a, pa, parent_pa, tx_gate); }
                else if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_pdf(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_pdf(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_pdf(sh, a, pa, parent_pa); }
                else       { if (!use_quad) exec_p1_b16_p16_ll_pf0_fh(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh(sh, a, pa, parent_pa); }
            } else {
                if (do_pf) { if (!use_quad) exec_p1_b16_p16_ll_pf1_m3(sh, a, pa, parent_pa, tx_gate); else if (!p_quad) exec_p1_b16_p16_ql_pf1_m3(sh, a, pa, parent_pa, tx_gate); else exec_p1_b16_p16_qq_pf1_m3(sh, a, pa, parent_pa, tx_gate); }
                else       { if (!use_quad) exec_p1_b16_p16_ll_pf0_m3(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_m3(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_m3(sh, a, pa, parent_pa); }
            }
        } else if (bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
            dispatched = 1;
            if (is_fh) {
                if (do_pf) { if (!use_quad) exec_p1_b16_p4_ll_pf1_fh(sh, a, pa, parent_pa, tx_gate); else if (!p_quad) exec_p1_b16_p4_ql_pf1_fh(sh, a, pa, parent_pa, tx_gate); else exec_p1_b16_p4_qq_pf1_fh(sh, a, pa, parent_pa, tx_gate); }
                else if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_pdf(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_pdf(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_pdf(sh, a, pa, parent_pa); }
                else       { if (!use_quad) exec_p1_b16_p4_ll_pf0_fh(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh(sh, a, pa, parent_pa); }
            } else {
                if (do_pf) { if (!use_quad) exec_p1_b16_p4_ll_pf1_m3(sh, a, pa, parent_pa, tx_gate); else if (!p_quad) exec_p1_b16_p4_ql_pf1_m3(sh, a, pa, parent_pa, tx_gate); else exec_p1_b16_p4_qq_pf1_m3(sh, a, pa, parent_pa, tx_gate); }
                else       { if (!use_quad) exec_p1_b16_p4_ll_pf0_m3(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_m3(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_m3(sh, a, pa, parent_pa); }
            }
        } else if (bmode == GNO_GT_MODE_GT_B8 && pbmode == GNO_GT_MODE_GT_B8) {
            dispatched = 1;
            if (is_fh) {
                if (do_pf) { if (!use_quad) exec_p1_b8_p8_ll_pf1_fh(sh, a, pa, parent_pa, tx_gate); else if (!p_quad) exec_p1_b8_p8_ql_pf1_fh(sh, a, pa, parent_pa, tx_gate); else exec_p1_b8_p8_qq_pf1_fh(sh, a, pa, parent_pa, tx_gate); }
                else       { if (!use_quad) exec_p1_b8_p8_ll_pf0_fh(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b8_p8_ql_pf0_fh(sh, a, pa, parent_pa); else exec_p1_b8_p8_qq_pf0_fh(sh, a, pa, parent_pa); }
            } else {
                if (do_pf) { if (!use_quad) exec_p1_b8_p8_ll_pf1_m3(sh, a, pa, parent_pa, tx_gate); else if (!p_quad) exec_p1_b8_p8_ql_pf1_m3(sh, a, pa, parent_pa, tx_gate); else exec_p1_b8_p8_qq_pf1_m3(sh, a, pa, parent_pa, tx_gate); }
                else       { if (!use_quad) exec_p1_b8_p8_ll_pf0_m3(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b8_p8_ql_pf0_m3(sh, a, pa, parent_pa); else exec_p1_b8_p8_qq_pf0_m3(sh, a, pa, parent_pa); }
            }
        } else if (bmode == GNO_GT_MODE_GT_B4 && pbmode == GNO_GT_MODE_GT_B4) {
            dispatched = 1;
            if (is_fh) {
                if (do_pf) { if (!use_quad) exec_p1_b4_p4_ll_pf1_fh(sh, a, pa, parent_pa, tx_gate); else if (!p_quad) exec_p1_b4_p4_ql_pf1_fh(sh, a, pa, parent_pa, tx_gate); else exec_p1_b4_p4_qq_pf1_fh(sh, a, pa, parent_pa, tx_gate); }
                else       { if (!use_quad) exec_p1_b4_p4_ll_pf0_fh(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b4_p4_ql_pf0_fh(sh, a, pa, parent_pa); else exec_p1_b4_p4_qq_pf0_fh(sh, a, pa, parent_pa); }
            } else {
                if (do_pf) { if (!use_quad) exec_p1_b4_p4_ll_pf1_m3(sh, a, pa, parent_pa, tx_gate); else if (!p_quad) exec_p1_b4_p4_ql_pf1_m3(sh, a, pa, parent_pa, tx_gate); else exec_p1_b4_p4_qq_pf1_m3(sh, a, pa, parent_pa, tx_gate); }
                else       { if (!use_quad) exec_p1_b4_p4_ll_pf0_m3(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b4_p4_ql_pf0_m3(sh, a, pa, parent_pa); else exec_p1_b4_p4_qq_pf0_m3(sh, a, pa, parent_pa); }
            }
        }
    }
    if (dispatched) {
        sh->asid_hash_fastpath[a]++;
    } else {
        sh->asid_hash_fallback[a]++;
        exec_p1_gen_cf(sh, a, pa, parent_pa, tx_gate, (int)use_quad, p_quad, do_pf, cmpge, flat, dense_opt, dense_hot, dense_ptr, lazy_bm, epoch_bm, pred_dense);
    }

    sh->asid_ipc_xor[a] ^= ipc_xor;
    sh->asid_cap_faults[a] += cap_faults;
    sh->asid_filter_ipc_skips[a] += ipc_chunks_skipped;
    sh->asid_vec_blocks[a] += vec_blocks;
    if (sh->cfg.ipc_hoist_pf_mode != 0u) sh->asid_ipc_hoisted_vecs[a] += vec_blocks;
    sh->asid_ipc_fastpath_slices[a] += ipc_fp_slices;
    sh->asid_flat_root_reads[a] += ipc_flat_reads;
    sh->asid_ipc_inc_hash_sectors[a] += ipc_inc_sec;
    sh->asid_ipc_us[a] += t_ipc;
}

static void exec_dag_loop_v75(V75Shared *sh, PackedArena75 *pa) {
    const uint32_t total_tasks = 20u;
    while (1) {
        if (atomic_load_explicit(&sh->dag_done, memory_order_acquire) >= total_tasks) break;
        uint32_t head = atomic_load_explicit(&sh->dag_head, memory_order_acquire);
        uint32_t tail = atomic_load_explicit(&sh->dag_tail, memory_order_acquire);
        if (head >= tail) { sched_yield(); continue; }
        if (atomic_compare_exchange_weak_explicit(&sh->dag_head, &head, head + 1u,
                                                  memory_order_acq_rel, memory_order_relaxed)) {
            while (!atomic_load_explicit(&sh->dag_ready[head], memory_order_acquire)) {}
            uint32_t task = sh->dag_q[head];
            if (task & 0x100u) exec_phase0_v75(sh, task & 0xFFu);
            else exec_phase1_v75(sh, task, pa);
            atomic_fetch_add_explicit(&sh->dag_done, 1u, memory_order_release);
        }
    }
}

#endif /* GNO_V75_IPC_DAG_H */
