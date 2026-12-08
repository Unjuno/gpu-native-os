static __attribute__((noinline)) void exec_p1_w8_ll(V74Shared *sh, uint32_t a, PackedArena72 *pa, const PackedArena72 *p)  { exec_phase1_tx_loop_impl71(sh, a, pa, p, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_ql(V74Shared *sh, uint32_t a, PackedArena72 *pa, const PackedArena72 *p)  { exec_phase1_tx_loop_impl71(sh, a, pa, p, 1, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_qq(V74Shared *sh, uint32_t a, PackedArena72 *pa, const PackedArena72 *p)  { exec_phase1_tx_loop_impl71(sh, a, pa, p, 1, 1, 0); }
static __attribute__((noinline)) void exec_p1_w16_ll(V74Shared *sh, uint32_t a, PackedArena72 *pa, const PackedArena72 *p) { exec_phase1_tx_loop_impl71(sh, a, pa, p, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_ql(V74Shared *sh, uint32_t a, PackedArena72 *pa, const PackedArena72 *p) { exec_phase1_tx_loop_impl71(sh, a, pa, p, 1, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_qq(V74Shared *sh, uint32_t a, PackedArena72 *pa, const PackedArena72 *p) { exec_phase1_tx_loop_impl71(sh, a, pa, p, 1, 1, 1); }

static inline __attribute__((always_inline)) void exec_ipc_consume_impl71(
    V74Shared *sh, uint32_t a, const int ways16
) {
    const V74Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint64_t ipc_xor = 0, cap_faults = 0, ipc_chunks_skipped = 0;
    double ti0 = now_us();

    uint32_t ipc_pf = sh->cfg.prefetch_dist;
    for (Kv16RingSeg *seg = sh->rings[a].head; seg; seg = seg->next) {
        for (uint32_t m = 0; m < seg->count; m++) {
            if (ipc_pf > 0u && (m + 2u) < seg->count) {
                const GnoV74IpcDesc *nd = &seg->descs[m + 2u];
                uint32_t npg = nd->base_key >> 9;
                uint32_t noff = nd->base_key & 511u;
                const uint64_t *nrp = w->root_pages[npg] + noff;
                __builtin_prefetch(nrp, 0, 0);
                __builtin_prefetch(nrp + 16, 0, 0);
                __builtin_prefetch(nrp + 32, 0, 0);
                __builtin_prefetch(nrp + 48, 0, 0);
                if (sh->cfg.ipc_fused_zmm) {
                    __builtin_prefetch(&sh->gen1_pa[nd->sender_asid]->sector_bm[npg], 0, 3);
                }
            }
            const GnoV74IpcDesc *d = &seg->descs[m];
            const GnoV74CapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
            if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_V74_CAP_R)) {
                cap_faults++;
                continue;
            }
            uint64_t acc = 0;
            uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
            uint32_t pg = d->base_key >> 9;
            uint32_t off = d->base_key & 511u;
            const PackedArena72 *spa = sh->gen1_pa[d->sender_asid];
            int sq = spa->use_quad ? 1 : 0;
            if (__builtin_expect((spa->dense_bm[pg >> 6] & (1ULL << (pg & 63u))) != 0ULL, 0)) {
                uint32_t sdi = spa->emeta[pg].dense_idx_p1;
                acc = xor_slice_n_v74(key_hi, d->base_key, &spa->dense_pool[sdi - 1u].vals[off], GNO_V74_SLICE_WORDS, (int)sh->cfg.use_avx512_mix);
            } else if (fgran == GNO_V74_FILTER_SECTOR64) {
                uint32_t sbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 3)) & 0xFFULL);
                const uint64_t *rp = w->root_pages[pg];
                if (sbm == 0u) {
                    ipc_chunks_skipped += 8ULL;
                    acc = xor_slice_n_v74(key_hi, d->base_key, &rp[off], GNO_V74_SLICE_WORDS, (int)sh->cfg.use_avx512_mix);
                } else {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    if (sh->cfg.ipc_fused_zmm && sh->cfg.use_avx512_mix && sh->cfg.ipc_zmm8 == GNO_V74_IPCZMM_REG) {
                        const __m512i v_iota = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
                        const __m512i v_khi  = _mm512_set1_epi64((long long)key_hi);
                        __m512i v_acc = _mm512_setzero_si512();
                        for (uint32_t c = 0; c < 8u; c++) {
                            uint32_t coff = off + (c << 3);
                            uint32_t cbase = d->base_key + (c << 3);
                            __m512i v_k = _mm512_or_si512(v_khi, _mm512_add_epi64(_mm512_set1_epi64((long long)cbase), v_iota));
                            __m512i v_d;
                            if (!(sbm & (1u << c))) {
                                ipc_chunks_skipped++;
                                v_d = _mm512_loadu_si512((const void *)(rp + coff));
                            } else {
                                uint64_t v0, v1, v2, v3, v4, v5, v6, v7;
                                if (sq) {
                                    if (!pa71_sparse_probe_impl(spa, cbase + 0u, &v0, 1, ways16)) v0 = rp[coff + 0u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 1u, &v1, 1, ways16)) v1 = rp[coff + 1u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 2u, &v2, 1, ways16)) v2 = rp[coff + 2u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 3u, &v3, 1, ways16)) v3 = rp[coff + 3u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 4u, &v4, 1, ways16)) v4 = rp[coff + 4u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 5u, &v5, 1, ways16)) v5 = rp[coff + 5u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 6u, &v6, 1, ways16)) v6 = rp[coff + 6u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 7u, &v7, 1, ways16)) v7 = rp[coff + 7u];
                                } else {
                                    if (!pa71_sparse_probe_impl(spa, cbase + 0u, &v0, 0, ways16)) v0 = rp[coff + 0u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 1u, &v1, 0, ways16)) v1 = rp[coff + 1u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 2u, &v2, 0, ways16)) v2 = rp[coff + 2u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 3u, &v3, 0, ways16)) v3 = rp[coff + 3u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 4u, &v4, 0, ways16)) v4 = rp[coff + 4u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 5u, &v5, 0, ways16)) v5 = rp[coff + 5u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 6u, &v6, 0, ways16)) v6 = rp[coff + 6u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + 7u, &v7, 0, ways16)) v7 = rp[coff + 7u];
                                }
                                v_d = _mm512_set_epi64(
                                    (long long)v7, (long long)v6, (long long)v5, (long long)v4,
                                    (long long)v3, (long long)v2, (long long)v1, (long long)v0
                                );
                            }
                            v_acc = _mm512_xor_si512(v_acc, _mm512_xor_si512(mix64_avx512(v_k), v_d));
                        }
                        acc = hxor_avx512(v_acc);
                    } else
#endif
                    for (uint32_t c = 0; c < 8u; c++) {
                        uint32_t coff = off + (c << 3);
                        uint32_t cbase = d->base_key + (c << 3);
                        if (!(sbm & (1u << c))) {
                            ipc_chunks_skipped++;
                            acc ^= xor_slice_n_v74(key_hi, cbase, &rp[coff], 8u, (int)sh->cfg.use_avx512_mix);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                        } else if (sh->cfg.ipc_zmm8 == GNO_V74_IPCZMM_REG && sh->cfg.use_avx512_mix) {
                            uint64_t v0, v1, v2, v3, v4, v5, v6, v7;
                            if (sq) {
                                if (!pa71_sparse_probe_impl(spa, cbase + 0u, &v0, 1, ways16)) v0 = rp[coff + 0u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 1u, &v1, 1, ways16)) v1 = rp[coff + 1u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 2u, &v2, 1, ways16)) v2 = rp[coff + 2u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 3u, &v3, 1, ways16)) v3 = rp[coff + 3u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 4u, &v4, 1, ways16)) v4 = rp[coff + 4u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 5u, &v5, 1, ways16)) v5 = rp[coff + 5u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 6u, &v6, 1, ways16)) v6 = rp[coff + 6u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 7u, &v7, 1, ways16)) v7 = rp[coff + 7u];
                            } else {
                                if (!pa71_sparse_probe_impl(spa, cbase + 0u, &v0, 0, ways16)) v0 = rp[coff + 0u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 1u, &v1, 0, ways16)) v1 = rp[coff + 1u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 2u, &v2, 0, ways16)) v2 = rp[coff + 2u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 3u, &v3, 0, ways16)) v3 = rp[coff + 3u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 4u, &v4, 0, ways16)) v4 = rp[coff + 4u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 5u, &v5, 0, ways16)) v5 = rp[coff + 5u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 6u, &v6, 0, ways16)) v6 = rp[coff + 6u];
                                if (!pa71_sparse_probe_impl(spa, cbase + 7u, &v7, 0, ways16)) v7 = rp[coff + 7u];
                            }
                            acc ^= xor_slice_8reg_avx512(key_hi, cbase, v0, v1, v2, v3, v4, v5, v6, v7);
#endif
                        } else if (sh->cfg.ipc_zmm8 && sh->cfg.use_avx512_mix) {
                            uint64_t v_tmp[8];
                            if (sq) {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa71_sparse_probe_impl(spa, cbase + j, &v, 1, ways16)) v = rp[coff + j];
                                    v_tmp[j] = v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa71_sparse_probe_impl(spa, cbase + j, &v, 0, ways16)) v = rp[coff + j];
                                    v_tmp[j] = v;
                                }
                            }
                            acc ^= xor_slice_n_v74(key_hi, cbase, v_tmp, 8u, 1);
                        } else if (sq) {
                            for (uint32_t j = 0; j < 8u; j++) {
                                uint64_t v = 0;
                                if (!pa71_sparse_probe_impl(spa, cbase + j, &v, 1, ways16)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        } else {
                            for (uint32_t j = 0; j < 8u; j++) {
                                uint64_t v = 0;
                                if (!pa71_sparse_probe_impl(spa, cbase + j, &v, 0, ways16)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        }
                    }
                }
            } else if (fgran == GNO_V74_FILTER_LINE128) {
                uint32_t lbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 4)) & 0xFULL);
                const uint64_t *rp = w->root_pages[pg];
                if (lbm == 0u) {
                    ipc_chunks_skipped += 4ULL;
                    acc = xor_slice_n_v74(key_hi, d->base_key, &rp[off], GNO_V74_SLICE_WORDS, (int)sh->cfg.use_avx512_mix);
                } else {
                    for (uint32_t c = 0; c < 4u; c++) {
                        uint32_t coff = off + (c << 4);
                        uint32_t cbase = d->base_key + (c << 4);
                        if (!(lbm & (1u << c))) {
                            ipc_chunks_skipped++;
                            acc ^= xor_slice_n_v74(key_hi, cbase, &rp[coff], 16u, (int)sh->cfg.use_avx512_mix);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                        } else if (sh->cfg.ipc_zmm8 == GNO_V74_IPCZMM_REG && sh->cfg.use_avx512_mix) {
                            for (uint32_t h = 0; h < 16u; h += 8u) {
                                uint64_t v0, v1, v2, v3, v4, v5, v6, v7;
                                if (sq) {
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 0u, &v0, 1, ways16)) v0 = rp[coff + h + 0u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 1u, &v1, 1, ways16)) v1 = rp[coff + h + 1u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 2u, &v2, 1, ways16)) v2 = rp[coff + h + 2u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 3u, &v3, 1, ways16)) v3 = rp[coff + h + 3u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 4u, &v4, 1, ways16)) v4 = rp[coff + h + 4u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 5u, &v5, 1, ways16)) v5 = rp[coff + h + 5u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 6u, &v6, 1, ways16)) v6 = rp[coff + h + 6u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 7u, &v7, 1, ways16)) v7 = rp[coff + h + 7u];
                                } else {
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 0u, &v0, 0, ways16)) v0 = rp[coff + h + 0u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 1u, &v1, 0, ways16)) v1 = rp[coff + h + 1u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 2u, &v2, 0, ways16)) v2 = rp[coff + h + 2u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 3u, &v3, 0, ways16)) v3 = rp[coff + h + 3u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 4u, &v4, 0, ways16)) v4 = rp[coff + h + 4u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 5u, &v5, 0, ways16)) v5 = rp[coff + h + 5u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 6u, &v6, 0, ways16)) v6 = rp[coff + h + 6u];
                                    if (!pa71_sparse_probe_impl(spa, cbase + h + 7u, &v7, 0, ways16)) v7 = rp[coff + h + 7u];
                                }
                                acc ^= xor_slice_8reg_avx512(key_hi, cbase + h, v0, v1, v2, v3, v4, v5, v6, v7);
                            }
#endif
                        } else if (sh->cfg.ipc_zmm8 && sh->cfg.use_avx512_mix) {
                            uint64_t v_tmp[16];
                            if (sq) {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa71_sparse_probe_impl(spa, cbase + j, &v, 1, ways16)) v = rp[coff + j];
                                    v_tmp[j] = v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa71_sparse_probe_impl(spa, cbase + j, &v, 0, ways16)) v = rp[coff + j];
                                    v_tmp[j] = v;
                                }
                            }
                            acc ^= xor_slice_n_v74(key_hi, cbase, v_tmp, 16u, 1);
                        } else if (sq) {
                            for (uint32_t j = 0; j < 16u; j++) {
                                uint64_t v = 0;
                                if (!pa71_sparse_probe_impl(spa, cbase + j, &v, 1, ways16)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        } else {
                            for (uint32_t j = 0; j < 16u; j++) {
                                uint64_t v = 0;
                                if (!pa71_sparse_probe_impl(spa, cbase + j, &v, 0, ways16)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        }
                    }
                }
            } else if (!(spa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                acc = xor_slice_n_v74(key_hi, d->base_key, &w->root_pages[pg][off], GNO_V74_SLICE_WORDS, (int)sh->cfg.use_avx512_mix);
            } else {
                for (uint32_t j = 0; j < GNO_V74_SLICE_WORDS; j++) {
                    uint64_t v = sq
                        ? pa71_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_V74_FILTER_PAGE, 0, 1, ways16, (int)sh->cfg.dense_ptr_fast)
                        : pa71_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_V74_FILTER_PAGE, 0, 0, ways16, (int)sh->cfg.dense_ptr_fast);
                    acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ v;
                }
            }
            ipc_xor ^= acc;
        }
    }
    sh->asid_ipc_xor[a] ^= ipc_xor;
    sh->asid_cap_faults[a] += cap_faults;
    sh->asid_filter_ipc_skips[a] += ipc_chunks_skipped;
    sh->asid_ipc_us[a] += (now_us() - ti0);
}

static __attribute__((noinline)) void exec_ipc_w8(V74Shared *sh, uint32_t a)  { exec_ipc_consume_impl71(sh, a, 0); }
static __attribute__((noinline)) void exec_ipc_w16(V74Shared *sh, uint32_t a) { exec_ipc_consume_impl71(sh, a, 1); }

static void exec_phase1_v74(V74Shared *sh, uint32_t a, PackedArena72 *pa) {
    const V74Workload *w = sh->w;
    uint32_t parent_idx = (a >= GNO_V74_GEN1_END) ? (1u + (a - GNO_V74_GEN1_END) / 2u) : a;
    const PackedArena72 *parent_pa = sh->gen1_pa[parent_idx];
    int p_quad = parent_pa->use_quad ? 1 : 0;

    if (a >= GNO_V74_GEN1_END) {
        if (sh->ways16) exec_ipc_w16(sh, a);
        else            exec_ipc_w8(sh, a);
    }

    uint32_t expected = predict_recs_v74(sh, a);
    uint32_t safe_exp = expected * 2u;
    uint32_t cap_writes = (w->p1_len[a] * 60u) / 100u + 64u;
    if (safe_exp > cap_writes) safe_exp = cap_writes;
    uint32_t use_quad = resolve_quad_v74(sh);
    if (sh->cfg.probe_step_mode == GNO_V74_PROBE_ADAPTIVE && use_quad) {
        sh->asid_adaptive_quad[a]++;
    }
    pa71_reset(pa, sh->cfg.hash_fn, safe_exp, sh->cfg.promote_thresh, sh->cfg.skew_mult,
               sh->cfg.load_factor_pct, use_quad, sh->ways16, sh->cfg.probe_ovf_skip,
               sh->cfg.bucket_cnt_fast, sh->cfg.dense_write_fast);

    if (sh->ways16) {
        if (!use_quad)     exec_p1_w16_ll(sh, a, pa, parent_pa);
        else if (!p_quad)  exec_p1_w16_ql(sh, a, pa, parent_pa);
        else               exec_p1_w16_qq(sh, a, pa, parent_pa);
    } else {
        if (!use_quad)     exec_p1_w8_ll(sh, a, pa, parent_pa);
        else if (!p_quad)  exec_p1_w8_ql(sh, a, pa, parent_pa);
        else               exec_p1_w8_qq(sh, a, pa, parent_pa);
    }
}

static void exec_dag_loop_v74(V74Shared *sh, PackedArena72 *pa) {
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
            if (task & 0x100u) exec_phase0_v74(sh, task & 0xFFu);
            else exec_phase1_v74(sh, task, pa);
            atomic_fetch_add_explicit(&sh->dag_done, 1u, memory_order_release);
        }
    }
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static __attribute__((noinline)) uint64_t rec_hash_fused_compact_v74(
    const V74Shared *sh, uint32_t a, const PackedArena72 *arena, const PackedArena72 *parent_pa,
    uint32_t fgran, uint32_t pf_dist, const int is_quad, const int parent_quad, const int ways16,
    uint64_t *out_probes_skipped
) {
    const V74Workload *w = sh->w;
    uint32_t shift = (fgran == GNO_V74_FILTER_SECTOR64) ? 3u : 4u;
    uint64_t rec_probes_skipped = 0ULL;
        __m512i v_rxor = _mm512_setzero_si512();
        const int nodense_s64 = (arena->dense_cnt == 0u && parent_pa->dense_cnt == 0u &&
                                 fgran == GNO_V74_FILTER_SECTOR64 && sh->cfg.rec_page_fastskip);
        for (uint32_t blk = 0; blk < (GNO_V74_NUM_PAGES / 64u); blk++) {
            uint64_t a_dbm = arena->dense_bm[blk];
            uint64_t a_sbm = arena->page_dirty_bm[blk];
            uint64_t p_dbm = parent_pa->dense_bm[blk];
            uint64_t p_sbm = parent_pa->page_dirty_bm[blk];
            uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;
            uint32_t base_p = blk << 6;
            if (any_bm == 0ULL) {
                for (uint32_t k = 0; k < 64u; k += 2u) {
                    uint32_t p0 = base_p + k;
                    uint32_t p1 = p0 + 1u;
                    if (pf_dist > 0u && (k + 4u) < 64u) {
                        prefetch_rec_page4(a, p0 + 4u, w->root_pages[p0 + 4u]);
                        prefetch_rec_page4(a, p1 + 4u, w->root_pages[p1 + 4u]);
                    }
                    v_rxor = _mm512_xor_si512(v_rxor, rec_2pages_8sample_avx512_vec(a, p0, w->root_pages[p0], p1, w->root_pages[p1]));
                }
                continue;
            }
            if (nodense_s64) {
                for (uint32_t k = 0; k < 64u; k += 2u) {
                    uint32_t p0 = base_p + k;
                    uint32_t p1 = p0 + 1u;
                    if (pf_dist > 0u && (k + 4u) < 64u) {
                        prefetch_rec_page4(a, p0 + 4u, w->root_pages[p0 + 4u]);
                        prefetch_rec_page4(a, p1 + 4u, w->root_pages[p1 + 4u]);
                    }
                    uint64_t b0 = ((uint64_t)a << 32) | ((uint64_t)p0 << 9);
                    uint32_t a0 = (p0 * 37u + a * 17u) & 511u;
                    uint32_t a1 = (p0 * 37u + 113u + a * 17u) & 511u;
                    uint32_t a2 = (p0 * 37u + 226u + a * 17u) & 511u;
                    uint32_t a3 = (p0 * 37u + 339u + a * 17u) & 511u;
                    __m256i k_lo = _mm256_set_epi64x((long long)(b0 | a3), (long long)(b0 | a2), (long long)(b0 | a1), (long long)(b0 | a0));
                    __m256i v_lo;
                    const uint64_t *rp0 = w->root_pages[p0];
                    uint64_t asbm0 = arena->sector_bm[p0];
                    uint64_t psbm0 = parent_pa->sector_bm[p0];
                    uint64_t s_mask0 = (1ULL << (a0 >> 3u)) | (1ULL << (a1 >> 3u)) | (1ULL << (a2 >> 3u)) | (1ULL << (a3 >> 3u));
                    uint64_t bit0 = 1ULL << k;
                    if (__builtin_expect(((asbm0 | psbm0) & s_mask0) == 0ULL, 1)) {
                        v_lo = _mm256_set_epi64x((long long)rp0[a3], (long long)rp0[a2], (long long)rp0[a1], (long long)rp0[a0]);
                        if (a_sbm & bit0) rec_probes_skipped += 4ULL;
                        if (p_sbm & bit0) rec_probes_skipped += 4ULL;
                    } else {
                        uint64_t vv0 = 0, vv1 = 0, vv2 = 0, vv3 = 0;
                        const uint32_t offs0[4] = { a0, a1, a2, a3 };
                        for (uint32_t s = 0; s < 4u; s++) {
                            uint32_t off = offs0[s];
                            uint32_t rk = (p0 << 9) | off;
                            uint64_t sbit = 1ULL << (off >> 3u);
                            uint64_t v = 0;
                            int found = 0;
                            if (asbm0 & sbit) found = pa71_sparse_probe_impl(arena, rk, &v, is_quad, ways16);
                            else if (a_sbm & bit0) rec_probes_skipped++;
                            if (!found) {
                                if (psbm0 & sbit) {
                                    if (!pa71_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) v = rp0[off];
                                } else {
                                    if (p_sbm & bit0) rec_probes_skipped++;
                                    v = rp0[off];
                                }
                            }
                            if (s == 0u) vv0 = v; else if (s == 1u) vv1 = v; else if (s == 2u) vv2 = v; else vv3 = v;
                        }
                        v_lo = _mm256_set_epi64x((long long)vv3, (long long)vv2, (long long)vv1, (long long)vv0);
                    }

                    uint64_t b1 = ((uint64_t)a << 32) | ((uint64_t)p1 << 9);
                    uint32_t c0 = (p1 * 37u + a * 17u) & 511u;
                    uint32_t c1 = (p1 * 37u + 113u + a * 17u) & 511u;
                    uint32_t c2 = (p1 * 37u + 226u + a * 17u) & 511u;
                    uint32_t c3 = (p1 * 37u + 339u + a * 17u) & 511u;
                    __m256i k_hi = _mm256_set_epi64x((long long)(b1 | c3), (long long)(b1 | c2), (long long)(b1 | c1), (long long)(b1 | c0));
                    __m256i v_hi;
                    const uint64_t *rp1 = w->root_pages[p1];
                    uint64_t asbm1 = arena->sector_bm[p1];
                    uint64_t psbm1 = parent_pa->sector_bm[p1];
                    uint64_t s_mask1 = (1ULL << (c0 >> 3u)) | (1ULL << (c1 >> 3u)) | (1ULL << (c2 >> 3u)) | (1ULL << (c3 >> 3u));
                    uint64_t bit1 = 1ULL << (k + 1u);
                    if (__builtin_expect(((asbm1 | psbm1) & s_mask1) == 0ULL, 1)) {
                        v_hi = _mm256_set_epi64x((long long)rp1[c3], (long long)rp1[c2], (long long)rp1[c1], (long long)rp1[c0]);
                        if (a_sbm & bit1) rec_probes_skipped += 4ULL;
                        if (p_sbm & bit1) rec_probes_skipped += 4ULL;
                    } else {
                        uint64_t vv0 = 0, vv1 = 0, vv2 = 0, vv3 = 0;
                        const uint32_t offs1[4] = { c0, c1, c2, c3 };
                        for (uint32_t s = 0; s < 4u; s++) {
                            uint32_t off = offs1[s];
                            uint32_t rk = (p1 << 9) | off;
                            uint64_t sbit = 1ULL << (off >> 3u);
                            uint64_t v = 0;
                            int found = 0;
                            if (asbm1 & sbit) found = pa71_sparse_probe_impl(arena, rk, &v, is_quad, ways16);
                            else if (a_sbm & bit1) rec_probes_skipped++;
                            if (!found) {
                                if (psbm1 & sbit) {
                                    if (!pa71_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) v = rp1[off];
                                } else {
                                    if (p_sbm & bit1) rec_probes_skipped++;
                                    v = rp1[off];
                                }
                            }
                            if (s == 0u) vv0 = v; else if (s == 1u) vv1 = v; else if (s == 2u) vv2 = v; else vv3 = v;
                        }
                        v_hi = _mm256_set_epi64x((long long)vv3, (long long)vv2, (long long)vv1, (long long)vv0);
                    }
                    v_rxor = _mm512_xor_si512(v_rxor, rec_2pages_8sample_ymm_avx512_vec(k_lo, k_hi, v_lo, v_hi));
                }
                continue;
            }
            for (uint32_t k = 0; k < 64u; k += 2u) {
                uint32_t p0 = base_p + k;
                uint32_t p1 = p0 + 1u;
                if (pf_dist > 0u && (k + 4u) < 64u) {
                    prefetch_rec_page4(a, p0 + 4u, w->root_pages[p0 + 4u]);
                    prefetch_rec_page4(a, p1 + 4u, w->root_pages[p1 + 4u]);
                }
                if (!(any_bm & (3ULL << k))) {
                    v_rxor = _mm512_xor_si512(v_rxor, rec_2pages_8sample_avx512_vec(a, p0, w->root_pages[p0], p1, w->root_pages[p1]));
                    continue;
                }
                uint64_t b0 = ((uint64_t)a << 32) | ((uint64_t)p0 << 9);
                uint32_t a0 = (p0 * 37u + a * 17u) & 511u;
                uint32_t a1 = (p0 * 37u + 113u + a * 17u) & 511u;
                uint32_t a2 = (p0 * 37u + 226u + a * 17u) & 511u;
                uint32_t a3 = (p0 * 37u + 339u + a * 17u) & 511u;
                __m256i k_lo = _mm256_set_epi64x((long long)(b0 | a3), (long long)(b0 | a2), (long long)(b0 | a1), (long long)(b0 | a0));
                __m256i v_lo;
                uint64_t bit0 = 1ULL << k;
                if (!(any_bm & bit0)) {
                    const uint64_t *rp = w->root_pages[p0];
                    v_lo = _mm256_set_epi64x((long long)rp[a3], (long long)rp[a2], (long long)rp[a1], (long long)rp[a0]);
                } else if (a_dbm & bit0) {
                    const uint64_t *dpv = arena->dense_pool[arena->emeta[p0].dense_idx_p1 - 1u].vals;
                    v_lo = _mm256_set_epi64x((long long)dpv[a3], (long long)dpv[a2], (long long)dpv[a1], (long long)dpv[a0]);
                } else {
                    uint64_t asbm = (a_sbm & bit0) ? ((fgran != GNO_V74_FILTER_PAGE) ? arena->sector_bm[p0] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit0) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit0)) ? ((fgran != GNO_V74_FILTER_PAGE) ? parent_pa->sector_bm[p0] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p0].dense_idx_p1 - 1u].vals : w->root_pages[p0];
                    uint64_t s_mask0 = (1ULL << (a0 >> shift)) | (1ULL << (a1 >> shift)) | (1ULL << (a2 >> shift)) | (1ULL << (a3 >> shift));
                    if (sh->cfg.rec_page_fastskip && __builtin_expect(((asbm | psbm) & s_mask0) == 0ULL, 1)) {
                        v_lo = _mm256_set_epi64x((long long)base_ptr[a3], (long long)base_ptr[a2], (long long)base_ptr[a1], (long long)base_ptr[a0]);
                        if (a_sbm & bit0) rec_probes_skipped += 4ULL;
                        if (!p_is_dense && (p_sbm & bit0)) rec_probes_skipped += 4ULL;
                    } else {
                        uint64_t vv0 = 0, vv1 = 0, vv2 = 0, vv3 = 0;
                        const uint32_t offs0[4] = { a0, a1, a2, a3 };
                        for (uint32_t s = 0; s < 4u; s++) {
                            uint32_t off = offs0[s];
                            uint32_t rk = (p0 << 9) | off;
                            uint64_t sbit = 1ULL << (off >> shift);
                            uint64_t v = 0;
                            int found = 0;
                            if (asbm & sbit) found = pa71_sparse_probe_impl(arena, rk, &v, is_quad, ways16);
                            else if (a_sbm & bit0) rec_probes_skipped++;
                            if (!found) {
                                if (p_is_dense) v = base_ptr[off];
                                else if (psbm & sbit) { if (!pa71_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) v = base_ptr[off]; }
                                else { if (p_sbm & bit0) rec_probes_skipped++; v = base_ptr[off]; }
                            }
                            if (s == 0u) vv0 = v; else if (s == 1u) vv1 = v; else if (s == 2u) vv2 = v; else vv3 = v;
                        }
                        v_lo = _mm256_set_epi64x((long long)vv3, (long long)vv2, (long long)vv1, (long long)vv0);
                    }
                }
                uint64_t b1 = ((uint64_t)a << 32) | ((uint64_t)p1 << 9);
                uint32_t c0 = (p1 * 37u + a * 17u) & 511u;
                uint32_t c1 = (p1 * 37u + 113u + a * 17u) & 511u;
                uint32_t c2 = (p1 * 37u + 226u + a * 17u) & 511u;
                uint32_t c3 = (p1 * 37u + 339u + a * 17u) & 511u;
                __m256i k_hi = _mm256_set_epi64x((long long)(b1 | c3), (long long)(b1 | c2), (long long)(b1 | c1), (long long)(b1 | c0));
                __m256i v_hi;
                uint64_t bit1 = 1ULL << (k + 1u);
                if (!(any_bm & bit1)) {
                    const uint64_t *rp = w->root_pages[p1];
                    v_hi = _mm256_set_epi64x((long long)rp[c3], (long long)rp[c2], (long long)rp[c1], (long long)rp[c0]);
                } else if (a_dbm & bit1) {
                    const uint64_t *dpv = arena->dense_pool[arena->emeta[p1].dense_idx_p1 - 1u].vals;
                    v_hi = _mm256_set_epi64x((long long)dpv[c3], (long long)dpv[c2], (long long)dpv[c1], (long long)dpv[c0]);
                } else {
                    uint64_t asbm = (a_sbm & bit1) ? ((fgran != GNO_V74_FILTER_PAGE) ? arena->sector_bm[p1] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit1) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit1)) ? ((fgran != GNO_V74_FILTER_PAGE) ? parent_pa->sector_bm[p1] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p1].dense_idx_p1 - 1u].vals : w->root_pages[p1];
                    uint64_t s_mask1 = (1ULL << (c0 >> shift)) | (1ULL << (c1 >> shift)) | (1ULL << (c2 >> shift)) | (1ULL << (c3 >> shift));
                    if (sh->cfg.rec_page_fastskip && __builtin_expect(((asbm | psbm) & s_mask1) == 0ULL, 1)) {
                        v_hi = _mm256_set_epi64x((long long)base_ptr[c3], (long long)base_ptr[c2], (long long)base_ptr[c1], (long long)base_ptr[c0]);
                        if (a_sbm & bit1) rec_probes_skipped += 4ULL;
                        if (!p_is_dense && (p_sbm & bit1)) rec_probes_skipped += 4ULL;
                    } else {
                        uint64_t vv0 = 0, vv1 = 0, vv2 = 0, vv3 = 0;
                        const uint32_t offs1[4] = { c0, c1, c2, c3 };
                        for (uint32_t s = 0; s < 4u; s++) {
                            uint32_t off = offs1[s];
                            uint32_t rk = (p1 << 9) | off;
                            uint64_t sbit = 1ULL << (off >> shift);
                            uint64_t v = 0;
                            int found = 0;
                            if (asbm & sbit) found = pa71_sparse_probe_impl(arena, rk, &v, is_quad, ways16);
                            else if (a_sbm & bit1) rec_probes_skipped++;
                            if (!found) {
                                if (p_is_dense) v = base_ptr[off];
                                else if (psbm & sbit) { if (!pa71_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) v = base_ptr[off]; }
                                else { if (p_sbm & bit1) rec_probes_skipped++; v = base_ptr[off]; }
                            }
                            if (s == 0u) vv0 = v; else if (s == 1u) vv1 = v; else if (s == 2u) vv2 = v; else vv3 = v;
                        }
                        v_hi = _mm256_set_epi64x((long long)vv3, (long long)vv2, (long long)vv1, (long long)vv0);
                    }
                }
                v_rxor = _mm512_xor_si512(v_rxor, rec_2pages_8sample_ymm_avx512_vec(k_lo, k_hi, v_lo, v_hi));
            }
        }

    *out_probes_skipped += rec_probes_skipped;
    return hxor_avx512(v_rxor);
}
#endif

static inline __attribute__((always_inline)) void recover_asid_body_impl71(
    V74Shared *sh, uint32_t a, PackedArena72 *arena, const PackedArena72 *parent_pa,
    const int is_quad, const int parent_quad, const int ways16
) {
    const V74Workload *w = sh->w;
    const Kv16CkptChain *ch = &sh->chains[a];
    uint32_t fgran = sh->filter_gran;
    uint64_t promoted = 0, pass0_skipped = 0, rec_probes_skipped = 0;

    int can_promote = (sh->cfg.pre_promote_rec && sh->cfg.promote_thresh < 512u &&
                       should_promote_v74(ch->max_pg_dirty_hint, ch->total_recs, ch->active_pages_hint,
                                          sh->cfg.promote_thresh, sh->cfg.skew_mult));

    if (!can_promote) {
        pass0_skipped = 1ULL;
    } else {
        uint16_t pg_cnt[GNO_V74_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_V74_NUM_PAGES];
        uint32_t touched_cnt = 0;
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Kv16CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t pg = recs[i].raw_key >> 9;
                if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                pg_cnt[pg]++;
            }
        }
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (should_promote_v74(pg_cnt[pg], ch->total_recs, touched_cnt, sh->cfg.promote_thresh, sh->cfg.skew_mult) &&
                arena->dense_cnt < GNO_V74_MAX_DENSE_POOL) {
                uint32_t idx = arena->dense_cnt;
                DensePage65 *dp = &arena->dense_pool[idx];
                pa71_copy_parent_page(dp->vals, pg, w, parent_pa);
                arena->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
                arena->dense_ptrs[pg] = dp->vals;
                arena->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
                arena->dense_list[arena->dense_cnt++] = (uint16_t)pg;
                promoted++;
            }
        }
    }

    uint32_t pf_dist = sh->cfg.prefetch_dist;
    int use_avx512 = (int)sh->cfg.use_avx512_mix;
    if (arena->dense_cnt == 0u) {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Kv16CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            if (sh->cfg.rec_seg0_uniq && s == 0u) {
                if (pf_dist > 0u && len > pf_dist) {
                    uint32_t pf_end = len - pf_dist;
                    for (uint32_t i = 0; i < pf_end; i++) {
                        uint32_t pf_rk = recs[i + pf_dist].raw_key;
                        uint32_t pf_b = hash_bucket_v74(pf_rk, arena->bucket_mask, arena->hfn, ways16) << (ways16 ? 4u : 3u);
                        __builtin_prefetch(arena->keys + pf_b, 1, 1);
                        __builtin_prefetch(arena->vals + pf_b, 1, 1);
                        pa71_rec_put_seg0_impl(arena, recs[i].raw_key, recs[i].val, fgran, is_quad, ways16);
                    }
                    for (uint32_t i = pf_end; i < len; i++) {
                        pa71_rec_put_seg0_impl(arena, recs[i].raw_key, recs[i].val, fgran, is_quad, ways16);
                    }
                } else {
                    for (uint32_t i = 0; i < len; i++) {
                        pa71_rec_put_seg0_impl(arena, recs[i].raw_key, recs[i].val, fgran, is_quad, ways16);
                    }
                }
            } else if ((sh->cfg.rec_fused_compact || sh->cfg.rec_fused_zmm) && pf_dist > 0u && len > pf_dist) {
                uint32_t pf_end = len - pf_dist;
                for (uint32_t i = 0; i < pf_end; i++) {
                    uint32_t pf_rk = recs[i + pf_dist].raw_key;
                    uint32_t pf_b = hash_bucket_v74(pf_rk, arena->bucket_mask, arena->hfn, ways16) << (ways16 ? 4u : 3u);
                    __builtin_prefetch(arena->keys + pf_b, 1, 1);
                    __builtin_prefetch(arena->vals + pf_b, 1, 1);
                    pa71_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, is_quad, ways16);
                }
                for (uint32_t i = pf_end; i < len; i++) {
                    pa71_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, is_quad, ways16);
                }
            } else {
                for (uint32_t i = 0; i < len; i++) {
                    if (pf_dist > 0u && (i + pf_dist) < len) {
                        uint32_t pf_rk = recs[i + pf_dist].raw_key;
                        uint32_t pf_b = hash_bucket_v74(pf_rk, arena->bucket_mask, arena->hfn, ways16) << (ways16 ? 4u : 3u);
                        __builtin_prefetch(arena->keys + pf_b, 1, 1);
                        __builtin_prefetch(arena->vals + pf_b, 1, 1);
                    }
                    pa71_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, is_quad, ways16);
                }
            }
        }
    } else {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Kv16CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            if (sh->cfg.rec_seg0_uniq && s == 0u) {
                for (uint32_t i = 0; i < len; i++) {
                    uint32_t rk = recs[i].raw_key;
                    uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                    if (di != 0u) arena->dense_pool[di - 1u].vals[rk & 511u] = recs[i].val;
                    else pa71_rec_put_seg0_impl(arena, rk, recs[i].val, fgran, is_quad, ways16);
                }
            } else {
                for (uint32_t i = 0; i < len; i++) {
                    uint32_t rk = recs[i].raw_key;
                    uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                    if (di != 0u) arena->dense_pool[di - 1u].vals[rk & 511u] = recs[i].val;
                    else pa71_rec_put_impl(arena, rk, recs[i].val, fgran, is_quad, ways16);
                }
            }
        }
    }

    uint64_t rxor = 0;
    uint32_t shift = (fgran == GNO_V74_FILTER_SECTOR64) ? 3u : 4u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if ((sh->cfg.rec_fused_compact || sh->cfg.rec_fused_zmm) && sh->cfg.rec_wide8 == GNO_V74_RECWIDE_REG_ANYBLOCK && use_avx512) {
        rxor = rec_hash_fused_compact_v74(sh, a, arena, parent_pa, fgran, pf_dist, is_quad, parent_quad, ways16, &rec_probes_skipped);
    } else
#endif
    for (uint32_t blk = 0; blk < (GNO_V74_NUM_PAGES / 64u); blk++) {
        uint64_t a_dbm = arena->dense_bm[blk];
        uint64_t a_sbm = arena->page_dirty_bm[blk];
        uint64_t p_dbm = parent_pa->dense_bm[blk];
        uint64_t p_sbm = parent_pa->page_dirty_bm[blk];
        uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;
        uint32_t base_p = blk << 6;
        if (any_bm == 0ULL) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (sh->cfg.rec_wide8 && use_avx512) {
                for (uint32_t k = 0; k < 64u; k += 2u) {
                    uint32_t p0 = base_p + k;
                    uint32_t p1 = p0 + 1u;
                    if (pf_dist > 0u && (k + 4u) < 64u) {
                        prefetch_rec_page4(a, p0 + 4u, w->root_pages[p0 + 4u]);
                        prefetch_rec_page4(a, p1 + 4u, w->root_pages[p1 + 4u]);
                    }
                    rxor ^= rec_2pages_8sample_avx512(a, p0, w->root_pages[p0], p1, w->root_pages[p1]);
                }
                continue;
            }
#endif
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                if (pf_dist > 0u && (k + 4u) < 64u) prefetch_rec_page4(a, p + 4u, w->root_pages[p + 4u]);
                rxor ^= rec_page_4sample_v74(a, p, w->root_pages[p], use_avx512);
            }
            continue;
        }
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        if (sh->cfg.rec_wide8 == GNO_V74_RECWIDE_REG_ANYBLOCK && use_avx512) {
            for (uint32_t k = 0; k < 64u; k += 2u) {
                uint32_t p0 = base_p + k;
                uint32_t p1 = p0 + 1u;
                if (pf_dist > 0u && (k + 4u) < 64u) {
                    prefetch_rec_page4(a, p0 + 4u, w->root_pages[p0 + 4u]);
                    prefetch_rec_page4(a, p1 + 4u, w->root_pages[p1 + 4u]);
                }
                if (!(any_bm & (3ULL << k))) {
                    rxor ^= rec_2pages_8sample_avx512(a, p0, w->root_pages[p0], p1, w->root_pages[p1]);
                    continue;
                }
                uint64_t b0 = ((uint64_t)a << 32) | ((uint64_t)p0 << 9);
                uint32_t a0 = (p0 * 37u + a * 17u) & 511u;
                uint32_t a1 = (p0 * 37u + 113u + a * 17u) & 511u;
                uint32_t a2 = (p0 * 37u + 226u + a * 17u) & 511u;
                uint32_t a3 = (p0 * 37u + 339u + a * 17u) & 511u;
                __m256i k_lo = _mm256_set_epi64x(
                    (long long)(b0 | a3), (long long)(b0 | a2), (long long)(b0 | a1), (long long)(b0 | a0)
                );
                __m256i v_lo;
                uint64_t bit0 = 1ULL << k;
                if (!(any_bm & bit0)) {
                    const uint64_t *rp = w->root_pages[p0];
                    v_lo = _mm256_set_epi64x((long long)rp[a3], (long long)rp[a2], (long long)rp[a1], (long long)rp[a0]);
                } else if (a_dbm & bit0) {
                    const uint64_t *dpv = arena->dense_pool[arena->emeta[p0].dense_idx_p1 - 1u].vals;
                    v_lo = _mm256_set_epi64x((long long)dpv[a3], (long long)dpv[a2], (long long)dpv[a1], (long long)dpv[a0]);
                } else {
                    uint64_t asbm = (a_sbm & bit0) ? ((fgran != GNO_V74_FILTER_PAGE) ? arena->sector_bm[p0] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit0) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit0)) ? ((fgran != GNO_V74_FILTER_PAGE) ? parent_pa->sector_bm[p0] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p0].dense_idx_p1 - 1u].vals : w->root_pages[p0];
                    uint64_t s_mask0 = (1ULL << (a0 >> shift)) | (1ULL << (a1 >> shift)) | (1ULL << (a2 >> shift)) | (1ULL << (a3 >> shift));
                    if (sh->cfg.rec_page_fastskip && __builtin_expect(((asbm | psbm) & s_mask0) == 0ULL, 1)) {
                        v_lo = _mm256_set_epi64x((long long)base_ptr[a3], (long long)base_ptr[a2], (long long)base_ptr[a1], (long long)base_ptr[a0]);
                        if (a_sbm & bit0) rec_probes_skipped += 4ULL;
                        if (!p_is_dense && (p_sbm & bit0)) rec_probes_skipped += 4ULL;
                    } else {
                        uint64_t vv0 = 0, vv1 = 0, vv2 = 0, vv3 = 0;
                        const uint32_t offs0[4] = { a0, a1, a2, a3 };
                        for (uint32_t s = 0; s < 4u; s++) {
                            uint32_t off = offs0[s];
                            uint32_t rk = (p0 << 9) | off;
                            uint64_t sbit = 1ULL << (off >> shift);
                            uint64_t v = 0;
                            int found = 0;
                            if (asbm & sbit) {
                                found = pa71_sparse_probe_impl(arena, rk, &v, is_quad, ways16);
                            } else if (a_sbm & bit0) {
                                rec_probes_skipped++;
                            }
                            if (!found) {
                                if (p_is_dense) {
                                    v = base_ptr[off];
                                } else if (psbm & sbit) {
                                    if (!pa71_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) v = base_ptr[off];
                                } else {
                                    if (p_sbm & bit0) rec_probes_skipped++;
                                    v = base_ptr[off];
                                }
                            }
                            if (s == 0u) vv0 = v; else if (s == 1u) vv1 = v; else if (s == 2u) vv2 = v; else vv3 = v;
                        }
                        v_lo = _mm256_set_epi64x((long long)vv3, (long long)vv2, (long long)vv1, (long long)vv0);
                    }
                }

                uint64_t b1 = ((uint64_t)a << 32) | ((uint64_t)p1 << 9);
                uint32_t c0 = (p1 * 37u + a * 17u) & 511u;
                uint32_t c1 = (p1 * 37u + 113u + a * 17u) & 511u;
                uint32_t c2 = (p1 * 37u + 226u + a * 17u) & 511u;
                uint32_t c3 = (p1 * 37u + 339u + a * 17u) & 511u;
                __m256i k_hi = _mm256_set_epi64x(
                    (long long)(b1 | c3), (long long)(b1 | c2), (long long)(b1 | c1), (long long)(b1 | c0)
                );
                __m256i v_hi;
                uint64_t bit1 = 1ULL << (k + 1u);
                if (!(any_bm & bit1)) {
                    const uint64_t *rp = w->root_pages[p1];
                    v_hi = _mm256_set_epi64x((long long)rp[c3], (long long)rp[c2], (long long)rp[c1], (long long)rp[c0]);
                } else if (a_dbm & bit1) {
                    const uint64_t *dpv = arena->dense_pool[arena->emeta[p1].dense_idx_p1 - 1u].vals;
                    v_hi = _mm256_set_epi64x((long long)dpv[c3], (long long)dpv[c2], (long long)dpv[c1], (long long)dpv[c0]);
                } else {
                    uint64_t asbm = (a_sbm & bit1) ? ((fgran != GNO_V74_FILTER_PAGE) ? arena->sector_bm[p1] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit1) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit1)) ? ((fgran != GNO_V74_FILTER_PAGE) ? parent_pa->sector_bm[p1] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p1].dense_idx_p1 - 1u].vals : w->root_pages[p1];
                    uint64_t s_mask1 = (1ULL << (c0 >> shift)) | (1ULL << (c1 >> shift)) | (1ULL << (c2 >> shift)) | (1ULL << (c3 >> shift));
                    if (sh->cfg.rec_page_fastskip && __builtin_expect(((asbm | psbm) & s_mask1) == 0ULL, 1)) {
                        v_hi = _mm256_set_epi64x((long long)base_ptr[c3], (long long)base_ptr[c2], (long long)base_ptr[c1], (long long)base_ptr[c0]);
                        if (a_sbm & bit1) rec_probes_skipped += 4ULL;
                        if (!p_is_dense && (p_sbm & bit1)) rec_probes_skipped += 4ULL;
                    } else {
                        uint64_t vv0 = 0, vv1 = 0, vv2 = 0, vv3 = 0;
                        const uint32_t offs1[4] = { c0, c1, c2, c3 };
                        for (uint32_t s = 0; s < 4u; s++) {
                            uint32_t off = offs1[s];
                            uint32_t rk = (p1 << 9) | off;
                            uint64_t sbit = 1ULL << (off >> shift);
                            uint64_t v = 0;
                            int found = 0;
                            if (asbm & sbit) {
                                found = pa71_sparse_probe_impl(arena, rk, &v, is_quad, ways16);
                            } else if (a_sbm & bit1) {
                                rec_probes_skipped++;
                            }
                            if (!found) {
                                if (p_is_dense) {
                                    v = base_ptr[off];
                                } else if (psbm & sbit) {
                                    if (!pa71_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) v = base_ptr[off];
                                } else {
                                    if (p_sbm & bit1) rec_probes_skipped++;
                                    v = base_ptr[off];
                                }
                            }
                            if (s == 0u) vv0 = v; else if (s == 1u) vv1 = v; else if (s == 2u) vv2 = v; else vv3 = v;
                        }
                        v_hi = _mm256_set_epi64x((long long)vv3, (long long)vv2, (long long)vv1, (long long)vv0);
                    }
                }
                rxor ^= rec_2pages_8sample_ymm_avx512(k_lo, k_hi, v_lo, v_hi);
            }
            continue;
        }
        if (sh->cfg.rec_wide8 == GNO_V74_RECWIDE_ANYBLOCK && use_avx512) {
            uint64_t k8[8];
            uint64_t v8[8];
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                if (pf_dist > 0u && (k + 4u) < 64u) prefetch_rec_page4(a, p + 4u, w->root_pages[p + 4u]);
                uint32_t off4 = (k & 1u) << 2u;
                uint64_t base = ((uint64_t)a << 32) | ((uint64_t)p << 9);
                uint32_t o0 = (p * 37u + a * 17u) & 511u;
                uint32_t o1 = (p * 37u + 113u + a * 17u) & 511u;
                uint32_t o2 = (p * 37u + 226u + a * 17u) & 511u;
                uint32_t o3 = (p * 37u + 339u + a * 17u) & 511u;
                k8[off4 + 0u] = base | o0;
                k8[off4 + 1u] = base | o1;
                k8[off4 + 2u] = base | o2;
                k8[off4 + 3u] = base | o3;
                uint64_t bit = 1ULL << k;
                if (!(any_bm & bit)) {
                    const uint64_t *rp = w->root_pages[p];
                    v8[off4 + 0u] = rp[o0];
                    v8[off4 + 1u] = rp[o1];
                    v8[off4 + 2u] = rp[o2];
                    v8[off4 + 3u] = rp[o3];
                } else if (a_dbm & bit) {
                    const uint64_t *dpv = arena->dense_pool[arena->emeta[p].dense_idx_p1 - 1u].vals;
                    v8[off4 + 0u] = dpv[o0];
                    v8[off4 + 1u] = dpv[o1];
                    v8[off4 + 2u] = dpv[o2];
                    v8[off4 + 3u] = dpv[o3];
                } else {
                    uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_V74_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_V74_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p].dense_idx_p1 - 1u].vals : w->root_pages[p];
                    const uint32_t offs[4] = { o0, o1, o2, o3 };
                    for (uint32_t s = 0; s < 4u; s++) {
                        uint32_t off = offs[s];
                        uint32_t rk = (p << 9) | off;
                        uint64_t sbit = 1ULL << (off >> shift);
                        uint64_t v = 0;
                        int found = 0;
                        if (asbm & sbit) {
                            found = pa71_sparse_probe_impl(arena, rk, &v, is_quad, ways16);
                        } else if (a_sbm & bit) {
                            rec_probes_skipped++;
                        }
                        if (!found) {
                            if (p_is_dense) {
                                v = base_ptr[off];
                            } else if (psbm & sbit) {
                                if (!pa71_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) v = base_ptr[off];
                            } else {
                                if (p_sbm & bit) rec_probes_skipped++;
                                v = base_ptr[off];
                            }
                        }
                        v8[off4 + s] = v;
                    }
                }
                if (k & 1u) {
                    rxor ^= rec_2pages_8sample_kv_avx512(k8, v8);
                }
            }
            continue;
        }
#endif
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t p = base_p + k;
            if (pf_dist > 0u && (k + 4u) < 64u) prefetch_rec_page4(a, p + 4u, w->root_pages[p + 4u]);
            uint64_t bit = 1ULL << k;
            if (!(any_bm & bit)) {
                rxor ^= rec_page_4sample_v74(a, p, w->root_pages[p], use_avx512);
            } else if (a_dbm & bit) {
                const uint64_t *dpv = arena->dense_pool[arena->emeta[p].dense_idx_p1 - 1u].vals;
                rxor ^= rec_page_4sample_v74(a, p, dpv, use_avx512);
            } else {
                uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_V74_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                int p_is_dense = (p_dbm & bit) ? 1 : 0;
                uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_V74_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p].dense_idx_p1 - 1u].vals : w->root_pages[p];
                uint64_t v_arr[4];
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    uint32_t rk = (p << 9) | off;
                    uint64_t sbit = 1ULL << (off >> shift);
                    uint64_t v = 0;
                    int found = 0;
                    if (asbm & sbit) {
                        found = pa71_sparse_probe_impl(arena, rk, &v, is_quad, ways16);
                    } else if (a_sbm & bit) {
                        rec_probes_skipped++;
                    }
                    if (!found) {
                        if (p_is_dense) {
                            v = base_ptr[off];
                        } else if (psbm & sbit) {
                            if (!pa71_sparse_probe_impl(parent_pa, rk, &v, parent_quad, ways16)) v = base_ptr[off];
                        } else {
                            if (p_sbm & bit) rec_probes_skipped++;
                            v = base_ptr[off];
                        }
                    }
                    v_arr[s] = v;
                }
                rxor ^= rec_page_4sample_vals_v74(a, p, v_arr, use_avx512);
            }
        }
    }

    sh->asid_rec_xor[a] = rxor;
    sh->asid_rec_promoted[a] = promoted;
    sh->asid_pass0_skips[a] = pass0_skipped;
    sh->asid_filter_rec_skips[a] = rec_probes_skipped;
}

static __attribute__((noinline)) void rec_w8_ll(V74Shared *sh, uint32_t a, PackedArena72 *ar, const PackedArena72 *p)  { recover_asid_body_impl71(sh, a, ar, p, 0, 0, 0); }
static __attribute__((noinline)) void rec_w8_ql(V74Shared *sh, uint32_t a, PackedArena72 *ar, const PackedArena72 *p)  { recover_asid_body_impl71(sh, a, ar, p, 1, 0, 0); }
static __attribute__((noinline)) void rec_w8_qq(V74Shared *sh, uint32_t a, PackedArena72 *ar, const PackedArena72 *p)  { recover_asid_body_impl71(sh, a, ar, p, 1, 1, 0); }
static __attribute__((noinline)) void rec_w16_ll(V74Shared *sh, uint32_t a, PackedArena72 *ar, const PackedArena72 *p) { recover_asid_body_impl71(sh, a, ar, p, 0, 0, 1); }
static __attribute__((noinline)) void rec_w16_ql(V74Shared *sh, uint32_t a, PackedArena72 *ar, const PackedArena72 *p) { recover_asid_body_impl71(sh, a, ar, p, 1, 0, 1); }
static __attribute__((noinline)) void rec_w16_qq(V74Shared *sh, uint32_t a, PackedArena72 *ar, const PackedArena72 *p) { recover_asid_body_impl71(sh, a, ar, p, 1, 1, 1); }

static void recover_asid_v74(V74Shared *sh, uint32_t a, PackedArena72 *arena) {
    uint32_t parent_idx = (a >= GNO_V74_GEN1_END) ? (1u + (a - GNO_V74_GEN1_END) / 2u) : a;
    const PackedArena72 *parent_pa = sh->gen1_pa[parent_idx];
    uint32_t use_quad = resolve_quad_v74(sh);
    if (sh->cfg.probe_step_mode == GNO_V74_PROBE_ADAPTIVE && use_quad) {
        sh->asid_adaptive_quad[a]++;
    }
    pa71_reset(arena, sh->cfg.hash_fn, sh->chains[a].total_recs, sh->cfg.promote_thresh,
               sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad, sh->ways16, sh->cfg.probe_ovf_skip,
               sh->cfg.bucket_cnt_fast, sh->cfg.dense_write_fast);

    if (sh->ways16) {
        if (!use_quad)                 rec_w16_ll(sh, a, arena, parent_pa);
        else if (!parent_pa->use_quad) rec_w16_ql(sh, a, arena, parent_pa);
        else                           rec_w16_qq(sh, a, arena, parent_pa);
    } else {
        if (!use_quad)                 rec_w8_ll(sh, a, arena, parent_pa);
        else if (!parent_pa->use_quad) rec_w8_ql(sh, a, arena, parent_pa);
        else                           rec_w8_qq(sh, a, arena, parent_pa);
    }
}

#define CKPT_SLAB_CAP_PER_ASID 32768u

typedef struct {
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    pthread_t        threads[GNO_V74_MAX_WORKERS];
    PackedArena72    gen1_bank[GNO_V74_GEN1_END];
    PackedArena72    worker_arenas[GNO_V74_MAX_WORKERS];
    Kv16CkptRec     *ckpt_slabs[GNO_V74_NUM_ASIDS];
    uint32_t         n_spawned;
    int              initialized;
    _Atomic int      shutdown;
    _Atomic uint64_t job_epoch;
    _Atomic uint32_t job_kind;
    _Atomic uint32_t active_workers;
    _Atomic uint32_t workers_done;
    V74Shared       *cur_sh;
} GnoV74Pool;

static GnoV74Pool g_pool65;

static void *persistent_worker_v74(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint64_t last_epoch = 0;
    while (1) {
        uint64_t ep = atomic_load_explicit(&g_pool65.job_epoch, memory_order_acquire);
        if (ep == last_epoch) {
            for (int spin = 0; spin < 4000; spin++) {
                ep = atomic_load_explicit(&g_pool65.job_epoch, memory_order_acquire);
                if (ep != last_epoch || atomic_load_explicit(&g_pool65.shutdown, memory_order_acquire)) break;
            }
            if (ep == last_epoch) {
                pthread_mutex_lock(&g_pool65.mu);
                while ((ep = atomic_load_explicit(&g_pool65.job_epoch, memory_order_acquire)) == last_epoch &&
                       !atomic_load_explicit(&g_pool65.shutdown, memory_order_acquire)) {
                    pthread_cond_wait(&g_pool65.cv, &g_pool65.mu);
                }
                pthread_mutex_unlock(&g_pool65.mu);
            }
        }
        if (atomic_load_explicit(&g_pool65.shutdown, memory_order_acquire)) break;
        last_epoch = ep;

        uint32_t aw = atomic_load_explicit(&g_pool65.active_workers, memory_order_acquire);
        if (tid < aw) {
            V74Shared *sh = g_pool65.cur_sh;
            uint32_t kind = atomic_load_explicit(&g_pool65.job_kind, memory_order_acquire);
            if (kind == 1u) {
                exec_dag_loop_v74(sh, &g_pool65.worker_arenas[tid]);
            } else if (kind == 2u) {
                while (1) {
                    uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                    if (a >= GNO_V74_NUM_ASIDS) break;
                    recover_asid_v74(sh, a, &g_pool65.worker_arenas[tid]);
                }
            }
            atomic_fetch_add_explicit(&g_pool65.workers_done, 1u, memory_order_release);
        }
    }
    return NULL;
}

static void pool65_ensure(uint32_t workers) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_V74_MAX_WORKERS) workers = GNO_V74_MAX_WORKERS;
    if (!g_pool65.initialized) {
        memset(&g_pool65, 0, sizeof(g_pool65));
        pthread_mutex_init(&g_pool65.mu, NULL);
        pthread_cond_init(&g_pool65.cv, NULL);
        for (uint32_t a = 1; a < GNO_V74_GEN1_END; a++) pa71_init(&g_pool65.gen1_bank[a]);
        for (uint32_t a = 1; a < GNO_V74_NUM_ASIDS; a++) {
            g_pool65.ckpt_slabs[a] = (Kv16CkptRec *)malloc(CKPT_SLAB_CAP_PER_ASID * sizeof(Kv16CkptRec));
        }
        pa71_init(&g_pool65.worker_arenas[0]);
        g_pool65.n_spawned = 1u;
        g_pool65.initialized = 1;
    }
    while (g_pool65.n_spawned < workers) {
        uint32_t tid = g_pool65.n_spawned;
        pa71_init(&g_pool65.worker_arenas[tid]);
        pthread_create(&g_pool65.threads[tid], NULL, persistent_worker_v74, (void *)(uintptr_t)tid);
        g_pool65.n_spawned++;
    }
}

void gno_v74_pool_shutdown(void) {
    if (!g_pool65.initialized) return;
    pthread_mutex_lock(&g_pool65.mu);
    atomic_store_explicit(&g_pool65.shutdown, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool65.cv);
    pthread_mutex_unlock(&g_pool65.mu);
    for (uint32_t t = 1; t < g_pool65.n_spawned; t++) {
        pthread_join(g_pool65.threads[t], NULL);
        pa71_free(&g_pool65.worker_arenas[t]);
    }
    pa71_free(&g_pool65.worker_arenas[0]);
    for (uint32_t a = 1; a < GNO_V74_GEN1_END; a++) pa71_free(&g_pool65.gen1_bank[a]);
    for (uint32_t a = 1; a < GNO_V74_NUM_ASIDS; a++) free(g_pool65.ckpt_slabs[a]);
    pthread_cond_destroy(&g_pool65.cv);
    pthread_mutex_destroy(&g_pool65.mu);
    g_pool65.initialized = 0;
    g_pool65.n_spawned = 0;
}

static void pool65_dispatch(V74Shared *sh, uint32_t workers, uint32_t kind) {
    if (workers <= 1u) {
        if (kind == 1u) {
            exec_dag_loop_v74(sh, &g_pool65.worker_arenas[0]);
        } else {
            while (1) {
                uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                if (a >= GNO_V74_NUM_ASIDS) break;
                recover_asid_v74(sh, a, &g_pool65.worker_arenas[0]);
            }
        }
        return;
    }
    g_pool65.cur_sh = sh;
    atomic_store_explicit(&g_pool65.job_kind, kind, memory_order_relaxed);
    atomic_store_explicit(&g_pool65.active_workers, workers, memory_order_relaxed);
    atomic_store_explicit(&g_pool65.workers_done, 0u, memory_order_release);

    pthread_mutex_lock(&g_pool65.mu);
    atomic_fetch_add_explicit(&g_pool65.job_epoch, 1ULL, memory_order_release);
    pthread_cond_broadcast(&g_pool65.cv);
    pthread_mutex_unlock(&g_pool65.mu);

    if (kind == 1u) {
        exec_dag_loop_v74(sh, &g_pool65.worker_arenas[0]);
    } else {
        while (1) {
            uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
            if (a >= GNO_V74_NUM_ASIDS) break;
            recover_asid_v74(sh, a, &g_pool65.worker_arenas[0]);
        }
    }
    uint32_t need = workers - 1u;
    uint32_t spins = 0;
    while (atomic_load_explicit(&g_pool65.workers_done, memory_order_acquire) < need) {
        if (++spins > 2048u) { sched_yield(); spins = 0; }
    }
}

static void run_v74_kernel(const V74Workload *w, const GnoV74Config *cfg, uint32_t mode,
                           uint32_t workers, GnoV74BenchResult *res) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_V74_MAX_WORKERS) workers = GNO_V74_MAX_WORKERS;
    pool65_ensure(workers);

    uint64_t sparse_resets_before = 0, wraps_before = 0, overflows_before = 0;
    for (uint32_t a = 1; a < GNO_V74_GEN1_END; a++) {
        sparse_resets_before += g_pool65.gen1_bank[a].sparse_resets;
        wraps_before += g_pool65.gen1_bank[a].gen_wraps;
        overflows_before += g_pool65.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_before += g_pool65.worker_arenas[t].sparse_resets;
        wraps_before += g_pool65.worker_arenas[t].gen_wraps;
        overflows_before += g_pool65.worker_arenas[t].bucket_overflows;
    }

    double t0 = now_us();
    V74Shared *sh = (V74Shared *)calloc(1, sizeof(V74Shared));
    sh->w = w;
    sh->cfg = *cfg;
    sh->mode = mode;
    sh->filter_gran = cfg->filter_gran;
    sh->ways16 = (cfg->bucket_ways == 16u) ? 1u : 0u;
    for (uint32_t a = 1; a < GNO_V74_GEN1_END; a++) sh->gen1_pa[a] = &g_pool65.gen1_bank[a];
    for (uint32_t a = 1; a < GNO_V74_NUM_ASIDS; a++) {
        sh->chains[a].slab_base = g_pool65.ckpt_slabs[a];
        sh->chains[a].slab_cap = CKPT_SLAB_CAP_PER_ASID;
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_V74_TX_BATCH - 1u) / GNO_V74_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    for (uint32_t a = 1; a < GNO_V74_GEN1_END; a++) {
        sh->caps[a] = (GnoV74CapEntry *)malloc(max_caps * sizeof(GnoV74CapEntry));
    }
    for (uint32_t c = GNO_V74_GEN1_END; c < GNO_V74_NUM_ASIDS; c++) {
        kv16_ring_init(&sh->rings[c], cfg->ipc_ring_bits);
    }
    for (uint32_t a = 1; a < GNO_V74_GEN1_END; a++) {
        dag_enqueue_v74(sh, 0x100u | a);
    }

    pool65_dispatch(sh, workers, 1u);

    double tr0 = now_us();
    atomic_store_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
    pool65_dispatch(sh, workers, 2u);
    double t_rec = now_us() - tr0;

    uint64_t read_xor = 0, ipc_xor = 0, rec_xor = 0, faults = 0, cap_faults = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t prom_ex = 0, prom_rec = 0, pass0_skips = 0, ckpt_allocs = 0;
    uint64_t ipc_skips = 0, rec_skips = 0, slot_undos = 0, adapt_quad = 0;
    uint64_t retained_b = 0, written_b = 0, compactions = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;

    for (uint32_t a = 1; a < GNO_V74_NUM_ASIDS; a++) {
        read_xor ^= sh->asid_read_xor[a];
        ipc_xor ^= sh->asid_ipc_xor[a];
        rec_xor ^= sh->asid_rec_xor[a];
        faults += sh->asid_faults[a];
        cap_faults += sh->asid_cap_faults[a];
        comm_w += sh->asid_comm_w[a];
        abort_w += sh->asid_abort_w[a];
        ipc_comm += sh->asid_ipc_comm[a];
        ipc_abort += sh->asid_ipc_abort[a];
        prom_ex += sh->asid_exec_promoted[a];
        prom_rec += sh->asid_rec_promoted[a];
        pass0_skips += sh->asid_pass0_skips[a];
        ipc_skips += sh->asid_filter_ipc_skips[a];
        rec_skips += sh->asid_filter_rec_skips[a];
        slot_undos += sh->asid_slot_undos[a];
        adapt_quad += sh->asid_adaptive_quad[a];
        retained_b += (uint64_t)sh->chains[a].total_recs * 16ULL;
        written_b += sh->chains[a].written_bytes;
        compactions += sh->chains[a].compactions;
        ckpt_allocs += sh->chains[a].alloc_calls;
        t_ipc += sh->asid_ipc_us[a];
        t_ckpt += sh->asid_ckpt_us[a];
        kv16_ckpt_reset_chain(&sh->chains[a]);
    }
    for (uint32_t a = 1; a < GNO_V74_GEN1_END; a++) free(sh->caps[a]);
    for (uint32_t c = GNO_V74_GEN1_END; c < GNO_V74_NUM_ASIDS; c++) kv16_ring_free(&sh->rings[c]);
    free(sh);

    uint64_t sparse_resets_after = 0, wraps_after = 0, overflows_after = 0;
    for (uint32_t a = 1; a < GNO_V74_GEN1_END; a++) {
        sparse_resets_after += g_pool65.gen1_bank[a].sparse_resets;
        wraps_after += g_pool65.gen1_bank[a].gen_wraps;
        overflows_after += g_pool65.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_after += g_pool65.worker_arenas[t].sparse_resets;
        wraps_after += g_pool65.worker_arenas[t].gen_wraps;
        overflows_after += g_pool65.worker_arenas[t].bucket_overflows;
    }

    double elapsed = now_us() - t0;
    double ipc_norm = t_ipc / (double)workers;
    double ckpt_norm = t_ckpt / (double)workers;
    double exec_only = elapsed - t_rec - ipc_norm - ckpt_norm;
    if (exec_only < 0.0) exec_only = 0.0;

    memset(res, 0, sizeof(*res));
    res->mode = mode;
    res->workers_used = workers;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->elapsed_us = elapsed;
    res->exec_us = exec_only;
    res->ipc_us = ipc_norm;
    res->ckpt_us = ckpt_norm;
    res->recover_us = t_rec;
    res->m_ops_per_sec = (elapsed > 0.0) ? ((double)w->n_ops / elapsed) : 0.0;
    res->read_xor_64 = read_xor;
    res->ipc_xor_64 = ipc_xor;
    res->recovered_xor_64 = rec_xor;
    res->retained_bytes = retained_b;
    res->written_bytes = written_b;
    res->ipc_payload_copied_bytes = 0ULL;
    res->pages_promoted_exec = prom_ex;
    res->pages_promoted_rec = prom_rec;
    res->ckpt_alloc_calls = ckpt_allocs;
    res->rec_pass0_skips = pass0_skips;
    res->filter_ipc_chunks_skipped = ipc_skips;
    res->filter_rec_probes_skipped = rec_skips;
    res->slot_direct_undos = slot_undos;
    res->sparse_resets = sparse_resets_after - sparse_resets_before;
    res->gen_wraps = wraps_after - wraps_before;
    res->bucket_overflows = overflows_after - overflows_before;
    res->adaptive_quad_selected = adapt_quad;
    res->ipc_msgs_committed = ipc_comm;
    res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_faults;
    res->compactions = compactions;
    res->fault_cnt = faults;
    res->committed_writes = comm_w;
    res->aborted_writes = abort_w;
}

int gno_v74_run_kv16s16_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                           uint32_t seed, const GnoV74Config *cfg, GnoV74BenchResult *out) {
    V74Workload w;
    build_workload_v74(&w, n_ops, regime, seed);
    if (mode == GNO_V74_MODE_POSIX) {
        run_posix_v74(&w, out);
    } else {
        run_v74_kernel(&w, cfg, mode, workers, out);
    }
    free_workload_v74(&w);
    return 0;
}
