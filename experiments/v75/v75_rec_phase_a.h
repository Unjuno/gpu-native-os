#ifndef GNO_V75_REC_PHASE_A_H
#define GNO_V75_REC_PHASE_A_H



static inline __attribute__((always_inline)) void flush_rec_vec8(
    uint64_t *keys8, uint64_t *vals8, uint64_t *rxor, uint64_t *vec_blocks
) {
#if defined(__AVX512DQ__) && defined(__AVX512F__)
    __m512i vk = _mm512_loadu_si512((const void *)keys8);
    __m512i vv = _mm512_loadu_si512((const void *)vals8);
    *rxor ^= hxor_m512i(_mm512_xor_si512(mix64_x8(vk), vv));
#else
    uint64_t a0 = mix64(keys8[0]) ^ vals8[0];
    uint64_t a1 = mix64(keys8[1]) ^ vals8[1];
    uint64_t a2 = mix64(keys8[2]) ^ vals8[2];
    uint64_t a3 = mix64(keys8[3]) ^ vals8[3];
    a0 ^= mix64(keys8[4]) ^ vals8[4];
    a1 ^= mix64(keys8[5]) ^ vals8[5];
    a2 ^= mix64(keys8[6]) ^ vals8[6];
    a3 ^= mix64(keys8[7]) ^ vals8[7];
    *rxor ^= (a0 ^ a1) ^ (a2 ^ a3);
#endif
    (*vec_blocks)++;
}


typedef struct {
    uint64_t promoted;
    uint64_t pass0_skipped;
    uint64_t rec_pf_b;
    uint64_t pipe_prehash_b;
    uint64_t rec_unique_ins;
    uint64_t rec_b16_ms_b;
    uint64_t rec_rev_skips;
    uint64_t rec_bl_commits;
    uint64_t rec_dense_rev_skips;
    uint64_t rec_pf_dec_batches;
    uint64_t rec_pf_val_lines;
    uint64_t rec_pf_older_val_lines;
    uint64_t rec_deferred_promos;
} V75RecPhaseAStats;

static inline __attribute__((always_inline)) void recover_pass0_phaseA_impl(
    V75Shared *sh, uint32_t a, PackedArena75 *arena, const PackedArena75 *parent_pa, int do_pf_a,
    const int is_quad, const int is_sec64,
    const int bmode_c, const int hfn_c,
    const int cmpge_c, const int ipc_rec_opt_c, const int rec_fast_c, const int dense_ptr_c,
    const int rec_pf_val_all_c,
    V75RecPhaseAStats *st
) {
    const V75Workload *w = sh->w;
    const CkptSlab75 *ch = sh->chains[a];
    uint32_t fgran = sh->filter_gran;
    const uint32_t hfn = arena->hfn;
    const uint32_t b_mask = arena->bucket_mask;
    const uint32_t b_shift = arena->bucket_shift;
    const uint32_t pf_d = sh->cfg.prefetch_dist;
    uint64_t promoted = 0, pass0_skipped = 0, rec_pf_b = 0;
    uint64_t pipe_prehash_b = 0, rec_unique_ins = 0;
    uint64_t rec_b16_ms_b = 0, rec_rev_skips = 0;
    uint64_t rec_bl_commits = 0, rec_dense_rev_skips = 0;
    uint64_t rec_pf_dec_batches = 0, rec_pf_val_lines = 0, rec_pf_older_val_lines = 0, rec_deferred_promos = 0;
    const int rec_b16 = (sh->cfg.rec_batch16_mode != 0u) ? 1 : 0;

    int want_promote = (sh->cfg.pre_promote_rec && sh->cfg.promote_thresh < 512u &&
                        should_promote_v75(ch->max_pg_dirty_hint, ch->total_recs, ch->active_pages_hint,
                                           sh->cfg.promote_thresh, sh->cfg.skew_mult));
    int can_promote = want_promote && (sh->cfg.rec_defer_promo_mode == 0u);
    if (want_promote && !can_promote) rec_deferred_promos = 1ULL;

    if (!can_promote) {
        pass0_skipped = 1ULL;
    } else {
        uint16_t pg_cnt[GNO_GT_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_GT_NUM_PAGES];
        uint32_t touched_cnt = 0;
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const VecCkptRec74 *recs = ch->buf + ch->seg_off[s];
            uint32_t len = ch->seg_len[s];
            for (uint32_t i = 0; i < len; i++) {
                uint32_t pg = recs[i].raw_key >> 9;
                if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                pg_cnt[pg]++;
            }
        }
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (should_promote_v75(pg_cnt[pg], ch->total_recs, touched_cnt, sh->cfg.promote_thresh, sh->cfg.skew_mult) &&
                arena->dense_cnt < GNO_GT_MAX_DENSE_POOL) {
                uint32_t idx = arena->dense_cnt;
                DensePage75 *dp = &arena->dense_pool[idx];
                pa75_copy_parent_page(dp->vals, pg, w, parent_pa);
                if (rec_fast_c) {
                    memset(dp->dirty_bm, 0, sizeof(dp->dirty_bm));
                }
                arena->dense_slot[pg] = (uint16_t)(idx + 1u);
                arena->dense_ptr[pg] = dp;
                arena->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
                arena->dense_list[arena->dense_cnt++] = (uint16_t)pg;
                promoted++;
            }
        }
    }

    if (rec_fast_c) {
        arena->touched_cnt = 128u;
    }

    const uint32_t a_bm = (bmode_c > 0) ? (uint32_t)bmode_c : arena->bucket_mode;
    const uint32_t a_sh = (a_bm == GNO_GT_MODE_GT_B16) ? 4u : ((a_bm == GNO_GT_MODE_GT_B8) ? 3u : 2u);

    if (arena->dense_cnt == 0u) {
        if (rec_b16 && ch->num_segs >= 1u) {
            /* v6.8-v7.0 Multi-Segment Reverse-Order Batch-16 AVX-512 Replay:
             * Newest segment (num_segs - 1) uses unique-key insert; older segments use skip-on-hit. */
            if (hfn_c == (int)GNO_GT_HASH_FIB_HIGH || (hfn_c < 0 && hfn == GNO_GT_HASH_FIB_HIGH)) {
                uint32_t rk_buf[64] __attribute__((aligned(64)));
                uint32_t bidx_buf[64] __attribute__((aligned(64)));
                const uint32_t * restrict kg_base = arena->slab->key_gen;
                const uint64_t * restrict val_base = arena->slab->val;
                for (int s = (int)ch->num_segs - 1; s >= 0; s--) {
                    const VecCkptRec74 *recs = ch->buf + ch->seg_off[s];
                    const uint32_t len = ch->seg_len[s];
                    const int is_newest = (s == (int)ch->num_segs - 1);
                    for (uint32_t base = 0u; base < len; base += 64u) {
                        const uint32_t chunk = (len - base < 64u) ? (len - base) : 64u;
                        for (uint32_t k = 0u; k < chunk; k++) rk_buf[k] = recs[base + k].raw_key;
                        uint32_t c = 0u;
                        for (; c + 16u <= chunk; c += 16u) {
                            hash_batch16_fib_high_v75(&rk_buf[c], &bidx_buf[c], b_shift);
                            pipe_prehash_b++;
                            rec_b16_ms_b++;
                        }
                        for (; c < chunk; c++) {
                            bidx_buf[c] = (rk_buf[c] * 2654435761u) >> b_shift;
                        }
                        if (is_newest) {
                            if (do_pf_a) {
                                const uint32_t prime = (chunk < GNO_GT_REC_PF_DIST_A) ? chunk : GNO_GT_REC_PF_DIST_A;
                                for (uint32_t k = 0u; k < prime; k++) {
                                    const uint32_t pbase = bidx_buf[k] << a_sh;
                                    __builtin_prefetch(&kg_base[pbase], 1, 2);
                                    __builtin_prefetch(&val_base[pbase], 1, 2);
                                }
                                for (uint32_t k = 0u; k < chunk; k++) {
                                    if (k + GNO_GT_REC_PF_DIST_A < chunk) {
                                        const uint32_t pbase = bidx_buf[k + GNO_GT_REC_PF_DIST_A] << a_sh;
                                        __builtin_prefetch(&kg_base[pbase], 1, 2);
                                        __builtin_prefetch(&val_base[pbase], 1, 2);
                                    }
                                    pa75_rec_put_unique_prehashed_impl(
                                        arena, rk_buf[k], recs[base + k].val, bidx_buf[k],
                                        fgran, is_quad, is_sec64, bmode_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                                }
                                rec_pf_dec_batches++;
                                rec_pf_val_lines += (uint64_t)chunk;
                            } else {
                                for (uint32_t k = 0u; k < chunk; k++) {
                                    pa75_rec_put_unique_prehashed_impl(
                                        arena, rk_buf[k], recs[base + k].val, bidx_buf[k],
                                        fgran, is_quad, is_sec64, bmode_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                                }
                            }
                        } else {
                            if (do_pf_a) {
                                const uint32_t prime = (chunk < GNO_GT_REC_PF_DIST_A) ? chunk : GNO_GT_REC_PF_DIST_A;
                                if (rec_pf_val_all_c) {
                                    for (uint32_t k = 0u; k < prime; k++) {
                                        const uint32_t pbase = bidx_buf[k] << a_sh;
                                        __builtin_prefetch(&kg_base[pbase], 1, 2);
                                        __builtin_prefetch(&val_base[pbase], 1, 2);
                                    }
                                    for (uint32_t k = 0u; k < chunk; k++) {
                                        if (k + GNO_GT_REC_PF_DIST_A < chunk) {
                                            const uint32_t pbase = bidx_buf[k + GNO_GT_REC_PF_DIST_A] << a_sh;
                                            __builtin_prefetch(&kg_base[pbase], 1, 2);
                                            __builtin_prefetch(&val_base[pbase], 1, 2);
                                        }
                                        rec_rev_skips += (uint64_t)pa75_rec_put_if_absent_prehashed_impl(
                                            arena, rk_buf[k], recs[base + k].val, bidx_buf[k],
                                            fgran, is_quad, is_sec64, bmode_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                                    }
                                    rec_pf_dec_batches++;
                                    rec_pf_older_val_lines += (uint64_t)chunk;
                                    rec_pf_val_lines += (uint64_t)chunk;
                                } else {
                                    for (uint32_t k = 0u; k < prime; k++) {
                                        __builtin_prefetch(&kg_base[bidx_buf[k] << a_sh], 0, 2);
                                    }
                                    for (uint32_t k = 0u; k < chunk; k++) {
                                        if (k + GNO_GT_REC_PF_DIST_A < chunk) {
                                            const uint32_t nk = k + GNO_GT_REC_PF_DIST_A;
                                            __builtin_prefetch(&kg_base[bidx_buf[nk] << a_sh], 0, 2);
                                        }
                                        rec_rev_skips += (uint64_t)pa75_rec_put_if_absent_prehashed_impl(
                                            arena, rk_buf[k], recs[base + k].val, bidx_buf[k],
                                            fgran, is_quad, is_sec64, bmode_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                                    }
                                    rec_pf_dec_batches++;
                                }
                            } else {
                                for (uint32_t k = 0u; k < chunk; k++) {
                                    rec_rev_skips += (uint64_t)pa75_rec_put_if_absent_prehashed_impl(
                                        arena, rk_buf[k], recs[base + k].val, bidx_buf[k],
                                        fgran, is_quad, is_sec64, bmode_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                                }
                            }
                        }
                    }
                    if (is_newest) rec_unique_ins += (uint64_t)len;
                }
            } else {
                for (int s = (int)ch->num_segs - 1; s >= 0; s--) {
                    const VecCkptRec74 *recs = ch->buf + ch->seg_off[s];
                    const uint32_t len = ch->seg_len[s];
                    if (s == (int)ch->num_segs - 1) {
                        for (uint32_t i = 0; i < len; i++) {
                            pa75_rec_put_unique_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                        }
                        rec_unique_ins += (uint64_t)len;
                    } else {
                        for (uint32_t i = 0; i < len; i++) {
                            rec_rev_skips += (uint64_t)pa75_rec_put_if_absent_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                        }
                    }
                }
            }
        } else if (sh->cfg.unique_rec_fastpath != 0u && ch->num_segs == 1u) {
            const VecCkptRec74 *recs = ch->buf + ch->seg_off[0];
            const uint32_t len = ch->seg_len[0];
            if (hfn_c == (int)GNO_GT_HASH_FIB_HIGH || (hfn_c < 0 && hfn == GNO_GT_HASH_FIB_HIGH)) {
                uint32_t rk_buf[64] __attribute__((aligned(64)));
                uint32_t bidx_buf[64] __attribute__((aligned(64)));
                const uint32_t * restrict kg_base = arena->slab->key_gen;
                for (uint32_t base = 0u; base < len; base += 64u) {
                    const uint32_t chunk = (len - base < 64u) ? (len - base) : 64u;
                    for (uint32_t k = 0u; k < chunk; k++) rk_buf[k] = recs[base + k].raw_key;
                    uint32_t c = 0u;
                    for (; c + 16u <= chunk; c += 16u) {
                        hash_batch16_fib_high_v75(&rk_buf[c], &bidx_buf[c], b_shift);
                        pipe_prehash_b++;
                    }
                    for (; c < chunk; c++) {
                        bidx_buf[c] = (rk_buf[c] * 2654435761u) >> b_shift;
                    }
                    if (do_pf_a) {
                        const uint32_t prime = (chunk < GNO_GT_REC_PF_DIST_A) ? chunk : GNO_GT_REC_PF_DIST_A;
                        for (uint32_t k = 0u; k < prime; k++) {
                            __builtin_prefetch(&kg_base[bidx_buf[k] << a_sh], 1, 2);
                        }
                        for (uint32_t k = 0u; k < chunk; k++) {
                            if (k + 8u < chunk) {
                                __builtin_prefetch(&kg_base[bidx_buf[k + 8u] << a_sh], 1, 2);
                            }
                            pa75_rec_put_unique_prehashed_impl(
                                arena, rk_buf[k], recs[base + k].val, bidx_buf[k],
                                fgran, is_quad, is_sec64, bmode_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                        }
                    } else {
                        for (uint32_t k = 0u; k < chunk; k++) {
                            pa75_rec_put_unique_prehashed_impl(
                                arena, rk_buf[k], recs[base + k].val, bidx_buf[k],
                                fgran, is_quad, is_sec64, bmode_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                        }
                    }
                }
                rec_unique_ins += (uint64_t)len;
            } else {
                if (do_pf_a && ch->total_recs >= GNO_GT_REC_PF_MIN_RECS) {
                    rec_pf_b++;
                    uint32_t pf_lim = (len > pf_d) ? (len - pf_d) : 0u;
                    for (uint32_t i = 0; i < len; i++) {
                        if (i < pf_lim) {
                            uint32_t prk = recs[i + pf_d].raw_key;
                            uint32_t bi = hash_bucket_v75_c(prk, b_mask, b_shift, hfn, a_sh, hfn_c);
                            __builtin_prefetch(&arena->slab->key_gen[bi << a_sh], 1, 2);
                        }
                        pa75_rec_put_unique_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                    }
                } else {
                    for (uint32_t i = 0; i < len; i++) {
                        pa75_rec_put_unique_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                    }
                }
                rec_unique_ins += (uint64_t)len;
            }
        } else if (do_pf_a && ch->total_recs >= GNO_GT_REC_PF_MIN_RECS) {
            rec_pf_b++;
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const VecCkptRec74 *recs = ch->buf + ch->seg_off[s];
                uint32_t len = ch->seg_len[s];
                uint32_t pf_lim = (len > pf_d) ? (len - pf_d) : 0u;
                for (uint32_t i = 0; i < len; i++) {
                    if (i < pf_lim) {
                        uint32_t prk = recs[i + pf_d].raw_key;
                        uint32_t bi = hash_bucket_v75_c(prk, b_mask, b_shift, hfn, a_sh, hfn_c);
                        __builtin_prefetch(&arena->slab->key_gen[bi << a_sh], 1, 2);
                    }
                    pa75_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                }
            }
        } else {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const VecCkptRec74 *recs = ch->buf + ch->seg_off[s];
                uint32_t len = ch->seg_len[s];
                for (uint32_t i = 0; i < len; i++) {
                    pa75_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                }
            }
        }
    } else {
        if (rec_fast_c && ch->num_segs >= 1u) {
            /* v7.0 Dense-Hybrid Multi-Segment Reverse-Order Skip-on-Hit Replay:
             * Newest segment writes dense vals + sets dp->dirty_bm bit (sparse uses unique insert);
             * older segments skip dense writes if dp->dirty_bm bit is already set (sparse uses if_absent). */
            for (int s = (int)ch->num_segs - 1; s >= 0; s--) {
                const VecCkptRec74 *recs = ch->buf + ch->seg_off[s];
                const uint32_t len = ch->seg_len[s];
                if (s == (int)ch->num_segs - 1) {
                    uint64_t sparse_unique = 0;
                    for (uint32_t i = 0; i < len; i++) {
                        uint32_t rk = recs[i].raw_key;
                        DensePage75 *dp = dense_ptr_c
                            ? arena->dense_ptr[rk >> 9]
                            : (arena->dense_slot[rk >> 9] ? &arena->dense_pool[arena->dense_slot[rk >> 9] - 1u] : NULL);
                        if (dp != NULL) {
                            uint32_t off = rk & 511u;
                            dp->vals[off] = recs[i].val;
                            dp->dirty_bm[off >> 6] |= (1ULL << (off & 63u));
                        } else {
                            pa75_rec_put_unique_impl(arena, rk, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, 1, &rec_bl_commits);
                            sparse_unique++;
                        }
                    }
                    rec_unique_ins += sparse_unique;
                } else {
                    for (uint32_t i = 0; i < len; i++) {
                        uint32_t rk = recs[i].raw_key;
                        DensePage75 *dp = dense_ptr_c
                            ? arena->dense_ptr[rk >> 9]
                            : (arena->dense_slot[rk >> 9] ? &arena->dense_pool[arena->dense_slot[rk >> 9] - 1u] : NULL);
                        if (dp != NULL) {
                            uint32_t off = rk & 511u;
                            uint64_t dbit = 1ULL << (off & 63u);
                            if (dp->dirty_bm[off >> 6] & dbit) {
                                rec_dense_rev_skips++;
                            } else {
                                dp->vals[off] = recs[i].val;
                                dp->dirty_bm[off >> 6] |= dbit;
                            }
                        } else {
                            rec_rev_skips += (uint64_t)pa75_rec_put_if_absent_impl(arena, rk, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, 1, &rec_bl_commits);
                        }
                    }
                }
            }
        } else if (ipc_rec_opt_c && ch->num_segs == 1u) {
            /* v6.9 Dense-Hybrid Single-Segment Unique Replay */
            const VecCkptRec74 *recs = ch->buf + ch->seg_off[0];
            uint32_t len = ch->seg_len[0];
            uint64_t sparse_unique = 0;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t rk = recs[i].raw_key;
                uint16_t di = arena->dense_slot[rk >> 9];
                if (di != 0u) {
                    arena->dense_pool[di - 1u].vals[rk & 511u] = recs[i].val;
                } else {
                    pa75_rec_put_unique_impl(arena, rk, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                    sparse_unique++;
                }
            }
            rec_unique_ins += sparse_unique;
        } else {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const VecCkptRec74 *recs = ch->buf + ch->seg_off[s];
                uint32_t len = ch->seg_len[s];
                for (uint32_t i = 0; i < len; i++) {
                    uint32_t rk = recs[i].raw_key;
                    uint16_t di = arena->dense_slot[rk >> 9];
                    if (di != 0u) arena->dense_pool[di - 1u].vals[rk & 511u] = recs[i].val;
                    else pa75_rec_put_impl(arena, rk, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                }
            }
        }
    }


    st->promoted = promoted;
    st->pass0_skipped = pass0_skipped;
    st->rec_pf_b = rec_pf_b;
    st->pipe_prehash_b = pipe_prehash_b;
    st->rec_unique_ins = rec_unique_ins;
    st->rec_b16_ms_b = rec_b16_ms_b;
    st->rec_rev_skips = rec_rev_skips;
    st->rec_bl_commits = rec_bl_commits;
    st->rec_dense_rev_skips = rec_dense_rev_skips;
    st->rec_pf_dec_batches = rec_pf_dec_batches;
    st->rec_pf_val_lines = rec_pf_val_lines;
    st->rec_pf_older_val_lines = rec_pf_older_val_lines;
    st->rec_deferred_promos = rec_deferred_promos;
}

#endif /* GNO_V75_REC_PHASE_A_H */
