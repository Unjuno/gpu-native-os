
static __attribute__((noinline)) void exec_p1_ipc_w8(V73Shared *sh, uint32_t a)  { exec_phase1_ipc_impl(sh, a, 0); }
static __attribute__((noinline)) void exec_p1_ipc_w16(V73Shared *sh, uint32_t a) { exec_phase1_ipc_impl(sh, a, 1); }

static inline int decide_p1_pf4(const V73Shared *sh, const PackedArena73 *pa,
                                const PackedArena73 *parent_pa, uint32_t use_quad, int p_quad) {
    if (use_quad && p_quad) return 0;
    if (sh->adapt_pf_mode == GNO_COMMUTE16_PF_OFF)     return 0;
    if (sh->adapt_pf_mode == GNO_COMMUTE16_PF_ALWAYS4) return 1;
    uint32_t parent_sparse_pages = (parent_pa->active_pages > parent_pa->dense_cnt)
        ? (parent_pa->active_pages - parent_pa->dense_cnt) : 0u;
    size_t tbl_bytes = pa73_bucket_table_bytes(pa);
    return (parent_sparse_pages >= GNO_COMMUTE16_PF_P1_PARENT_SPARSE_THRESH) &&
           (tbl_bytes >= GNO_COMMUTE16_PF_P1_TABLE_BYTES_THRESH);
}

static void exec_phase1_v73(V73Shared *sh, uint32_t a, PackedArena73 *pa) {
    const V73Workload *w = sh->w;
    uint32_t parent_idx = (a >= GNO_COMMUTE16_GEN1_END) ? (1u + (a - GNO_COMMUTE16_GEN1_END) / 2u) : a;
    const PackedArena73 *parent_pa = sh->gen1_pa[parent_idx];
    int p_quad = parent_pa->use_quad ? 1 : 0;

    if (a >= GNO_COMMUTE16_GEN1_END) {
        if (sh->is_w16) exec_p1_ipc_w16(sh, a);
        else            exec_p1_ipc_w8(sh, a);
    }

    uint32_t expected = predict_recs_v73(sh, a);
    uint32_t safe_exp = expected * 2u;
    uint32_t cap_writes = (w->p1_len[a] * 60u) / 100u + 64u;
    if (safe_exp > cap_writes) safe_exp = cap_writes;
    uint32_t use_quad = resolve_quad_v73(sh);
    if (sh->cfg.probe_step_mode == GNO_COMMUTE16_PROBE_ADAPTIVE && use_quad) sh->asid_adaptive_quad[a]++;
    uint32_t p1_chain = (sh->opt_promo_dense_mode == GNO_COMMUTE16_PROMO_DENSE_AND_CHAIN &&
                         atomic_load_explicit(&sh->p0_promoted_sum, memory_order_acquire) > 0ULL) ? 1u : 0u;
    if (p1_chain) sh->asid_p1_slot_chain[a] = 1u;
    uint32_t parent_sparse_pages_pre = (parent_pa->active_pages > parent_pa->dense_cnt)
        ? (parent_pa->active_pages - parent_pa->dense_cnt) : 0u;
    uint32_t p1_promote_thresh = sh->eff_promote_thresh;
    if (sh->telem_adapt_mode != 0u && parent_pa->dense_cnt > 0u &&
        parent_sparse_pages_pre < GNO_COMMUTE16_HOT_SPARSE_THRESH) {
        if (p1_promote_thresh > 8u) p1_promote_thresh = p1_promote_thresh >> 1;
        sh->asid_telem_hot[a] = 1u;
    }
    pa73_reset(pa, sh->cfg.hash_fn, safe_exp, p1_promote_thresh, sh->cfg.skew_mult,
               sh->cfg.load_factor_pct, use_quad, sh->is_w16, sh->opt_promo_dense_mode, p1_chain);
    pa->dense_lazy_meta = (sh->dense_lazy_meta_mode != 0u) ? 1u : 0u;
    pa->epoch_only_bm = (sh->epoch_only_bm_mode != 0u && pa->dense_lazy_meta != 0u) ? 1u : 0u;

    int use_pf4 = decide_p1_pf4(sh, pa, parent_pa, use_quad, p_quad);
    if (use_pf4) sh->asid_pf_enabled_p1[a] = 1u;

    uint32_t parent_sparse_pages = (parent_pa->active_pages > parent_pa->dense_cnt)
        ? (parent_pa->active_pages - parent_pa->dense_cnt) : 0u;
    int use_union = (sh->union_filter_mode == GNO_COMMUTE16_UNION_ALWAYS) ||
                    (sh->union_filter_mode == GNO_COMMUTE16_UNION_ADAPTIVE &&
                     parent_sparse_pages >= GNO_COMMUTE16_UNION_MIN_SPARSE_THRESH);
    pa->union_enabled = (uint32_t)use_union;
    if (use_union) {
        sh->asid_union_enabled_p1[a] = 1u;
        if (sh->filter_gran == GNO_COMMUTE16_FILTER_PAGE) {
            memset(pa->union_sector_bm, 0, sizeof(pa->union_sector_bm));
            for (uint32_t i = 0; i < parent_pa->touched_cnt; i++) {
                pa->union_sector_bm[parent_pa->touched_pages[i]] = ~0ULL;
            }
            for (uint32_t i = 0; i < parent_pa->dense_cnt; i++) {
                pa->union_sector_bm[parent_pa->dense_list[i]] = ~0ULL;
            }
        } else {
            memcpy(pa->union_sector_bm, parent_pa->sector_bm, sizeof(pa->union_sector_bm));
            for (uint32_t i = 0; i < parent_pa->dense_cnt; i++) {
                pa->union_sector_bm[parent_pa->dense_list[i]] = ~0ULL;
            }
        }
    }

    const int vec_rh = (sh->read_hash_mode == GNO_COMMUTE16_RHASH_ALWAYS) ||
                       (sh->read_hash_mode == GNO_COMMUTE16_RHASH_ADAPTIVE_SPEC && use_union) ||
                       (sh->dense_lazy_meta_mode == GNO_COMMUTE16_DENSE_LAZY_VECRH);
    if (vec_rh) sh->asid_vec_rhash_p1[a] = 1u;

    if (sh->is_w16 && !use_quad) {
        if (!use_pf4 && !use_union && !vec_rh) exec_p1_w16_ll_pf0_u0_rh0(sh, a, pa, parent_pa);
        else if (!use_pf4 && !use_union && vec_rh) exec_p1_w16_ll_pf0_u0_rh1(sh, a, pa, parent_pa);
        else if (!use_pf4 && use_union && vec_rh) exec_p1_w16_ll_pf0_u1_rh1(sh, a, pa, parent_pa);
        else if (use_pf4 && use_union && vec_rh) exec_p1_w16_ll_pf4_u1_rh1(sh, a, pa, parent_pa);
        else exec_p1_generic(sh, a, pa, parent_pa, 1, 0, p_quad, use_pf4 ? 4 : 0, use_union ? 1 : 0, vec_rh ? 1 : 0);
    } else {
        exec_p1_generic(sh, a, pa, parent_pa, sh->is_w16 ? 1 : 0, use_quad ? 1 : 0, p_quad, (use_pf4 && !use_quad) ? 4 : 0, use_union ? 1 : 0, vec_rh ? 1 : 0);
    }
}

static void exec_dag_loop_v73(V73Shared *sh, PackedArena73 *pa) {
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
            if (task & 0x100u) exec_phase0_v73(sh, task & 0xFFu);
            else exec_phase1_v73(sh, task, pa);
            atomic_fetch_add_explicit(&sh->dag_done, 1u, memory_order_release);
        }
    }
}


typedef struct {
    uint32_t        rk;
    uint32_t        flags; /* bit0=need_a, bit1=need_p */
    const uint64_t *base_ptr;
} RecProbeItem73;

static inline __attribute__((unused)) uint64_t rec_ver_flush_probes_v73(
    uint32_t a, const PackedArena73 *arena, const PackedArena73 *parent_pa,
    const RecProbeItem73 *q, uint32_t q_cnt,
    const int is_w16, const int is_quad, const int parent_quad, const int use_cmpge,
    uint32_t *rk_buf, uint64_t *v_buf, uint32_t *buf_n_io
) {
    uint64_t rxor = 0ULL;
    uint64_t q_vals[32];
    uint8_t  resolved[32];

    uint8_t  a_idx[32];
    uint32_t a_rk[32]   __attribute__((aligned(64)));
    uint32_t a_bidx[32] __attribute__((aligned(64)));
    uint32_t a_cnt = 0u;

    for (uint32_t i = 0u; i < q_cnt; i++) {
        resolved[i] = 0u;
        if (q[i].flags & 1u) {
            a_idx[a_cnt] = (uint8_t)i;
            a_rk[a_cnt]  = q[i].rk;
            a_cnt++;
        }
    }
    if (a_cnt > 0u) {
        hash_bucket_batch_v73(a_rk, a_cnt, arena->bucket_mask, arena->hfn, is_w16, a_bidx);
        for (uint32_t m = 0u; m < a_cnt; m++) {
            if (m + 4u < a_cnt) {
                uint32_t pb = a_bidx[m + 4u];
                if (is_w16) __builtin_prefetch(&((const Bucket16_73 *)arena->bucket_mem)[pb].key_gen[0], 0, 3);
                else        __builtin_prefetch(&((const Bucket8_73 *)arena->bucket_mem)[pb].key_gen[0], 0, 3);
            }
            uint64_t v = 0;
            if (pa73_sparse_probe_prehashed_impl(arena, a_rk[m], &v, is_w16, is_quad, use_cmpge, a_bidx[m])) {
                uint32_t idx = a_idx[m];
                q_vals[idx] = v;
                resolved[idx] = 1u;
            }
        }
    }

    uint8_t  p_idx[32];
    uint32_t p_rk[32]   __attribute__((aligned(64)));
    uint32_t p_bidx[32] __attribute__((aligned(64)));
    uint32_t p_cnt = 0u;
    for (uint32_t i = 0u; i < q_cnt; i++) {
        if (!resolved[i]) {
            if (q[i].flags & 2u) {
                p_idx[p_cnt] = (uint8_t)i;
                p_rk[p_cnt]  = q[i].rk;
                p_cnt++;
            } else {
                q_vals[i] = q[i].base_ptr[q[i].rk & 511u];
                resolved[i] = 1u;
            }
        }
    }
    if (p_cnt > 0u) {
        hash_bucket_batch_v73(p_rk, p_cnt, parent_pa->bucket_mask, parent_pa->hfn, is_w16, p_bidx);
        for (uint32_t m = 0u; m < p_cnt; m++) {
            if (m + 4u < p_cnt) {
                uint32_t pb = p_bidx[m + 4u];
                if (is_w16) __builtin_prefetch(&((const Bucket16_73 *)parent_pa->bucket_mem)[pb].key_gen[0], 0, 3);
                else        __builtin_prefetch(&((const Bucket8_73 *)parent_pa->bucket_mem)[pb].key_gen[0], 0, 3);
            }
            uint32_t idx = p_idx[m];
            uint64_t v = 0;
            if (pa73_sparse_probe_prehashed_impl(parent_pa, p_rk[m], &v, is_w16, parent_quad, use_cmpge, p_bidx[m])) {
                q_vals[idx] = v;
            } else {
                q_vals[idx] = q[idx].base_ptr[p_rk[m] & 511u];
            }
        }
    }

    uint32_t bn = *buf_n_io;
    for (uint32_t i = 0u; i < q_cnt; i++) {
        rk_buf[bn] = q[i].rk;
        v_buf[bn]  = q_vals[i];
        if (++bn == 8u) {
            rxor ^= rec_hash_buf8_vec(a, rk_buf, v_buf);
            bn = 0u;
        }
    }
    *buf_n_io = bn;
    return rxor;
}


static __attribute__((noinline)) uint64_t rec_commute_flush_parent_v73(
    uint32_t a, const V73Workload *w, const PackedArena73 *parent_pa,
    const uint32_t * __restrict p_rk, uint32_t p_cnt,
    const int is_w16, const int parent_quad, const int use_cmpge,
    uint32_t *rk_buf, uint64_t *v_buf, uint32_t *buf_n_io
) {
    uint64_t rxor = 0ULL;
    uint32_t p_bidx[16] __attribute__((aligned(64)));
    hash_bucket_batch_v73(p_rk, p_cnt, parent_pa->bucket_mask, parent_pa->hfn, is_w16, p_bidx);
    uint32_t bn = *buf_n_io;
    for (uint32_t m = 0u; m < p_cnt; m++) {
        if (m + 4u < p_cnt) {
            uint32_t pb = p_bidx[m + 4u];
            if (is_w16) __builtin_prefetch(&((const Bucket16_73 *)parent_pa->bucket_mem)[pb].key_gen[0], 0, 3);
            else        __builtin_prefetch(&((const Bucket8_73 *)parent_pa->bucket_mem)[pb].key_gen[0], 0, 3);
        }
        uint32_t rk = p_rk[m];
        uint64_t v = 0;
        if (!pa73_sparse_probe_prehashed_impl(parent_pa, rk, &v, is_w16, parent_quad, use_cmpge, p_bidx[m])) {
            v = w->root_flat[rk];
        }
        rk_buf[bn] = rk;
        v_buf[bn]  = v;
        if (++bn == 8u) {
            rxor ^= rec_hash_buf8_vec(a, rk_buf, v_buf);
            bn = 0u;
        }
    }
    *buf_n_io = bn;
    return rxor;
}

static __attribute__((noinline)) uint64_t rec_commute_flush_arena_v73(
    uint32_t a, const V73Workload *w, const PackedArena73 *arena, const PackedArena73 *parent_pa,
    const uint32_t * __restrict a_rk, const uint8_t * __restrict a_pneed, uint32_t a_cnt,
    const int is_w16, const int is_quad, const int parent_quad, const int use_cmpge,
    uint32_t *p_rk, uint32_t *p_cnt_io, uint64_t *p_flushes_io,
    uint32_t *rk_buf, uint64_t *v_buf, uint32_t *buf_n_io
) {
    uint64_t rxor = 0ULL;
    uint32_t a_bidx[16] __attribute__((aligned(64)));
    hash_bucket_batch_v73(a_rk, a_cnt, arena->bucket_mask, arena->hfn, is_w16, a_bidx);
    uint32_t bn = *buf_n_io;
    uint32_t pc = *p_cnt_io;
    for (uint32_t m = 0u; m < a_cnt; m++) {
        if (m + 4u < a_cnt) {
            uint32_t pb = a_bidx[m + 4u];
            if (is_w16) __builtin_prefetch(&((const Bucket16_73 *)arena->bucket_mem)[pb].key_gen[0], 0, 3);
            else        __builtin_prefetch(&((const Bucket8_73 *)arena->bucket_mem)[pb].key_gen[0], 0, 3);
        }
        uint32_t rk = a_rk[m];
        uint64_t v = 0;
        if (pa73_sparse_probe_prehashed_impl(arena, rk, &v, is_w16, is_quad, use_cmpge, a_bidx[m])) {
            rk_buf[bn] = rk;
            v_buf[bn]  = v;
            if (++bn == 8u) {
                rxor ^= rec_hash_buf8_vec(a, rk_buf, v_buf);
                bn = 0u;
            }
        } else if (a_pneed[m]) {
            p_rk[pc++] = rk;
            if (pc == 16u) {
                *buf_n_io = bn;
                rxor ^= rec_commute_flush_parent_v73(a, w, parent_pa, p_rk, 16u, is_w16, parent_quad, use_cmpge, rk_buf, v_buf, buf_n_io);
                bn = *buf_n_io;
                pc = 0u;
                (*p_flushes_io)++;
            }
        } else {
            uint32_t pg = rk >> 9;
            const DensePage73 *pdp = parent_pa->dense_ptrs[pg];
            v = (pdp != NULL) ? pdp->vals[rk & 511u] : w->root_flat[rk];
            rk_buf[bn] = rk;
            v_buf[bn]  = v;
            if (++bn == 8u) {
                rxor ^= rec_hash_buf8_vec(a, rk_buf, v_buf);
                bn = 0u;
            }
        }
    }
    *buf_n_io = bn;
    *p_cnt_io = pc;
    return rxor;
}

static inline __attribute__((always_inline)) void recover_asid_body_impl(
    V73Shared *sh, uint32_t a, PackedArena73 *arena, const PackedArena73 *parent_pa,
    const int is_w16, const int is_quad, const int parent_quad, const int pf_dist
) {
    const V73Workload *w = sh->w;
    const Commute16CkptChain *ch = &sh->chains[a];
    uint32_t fgran = sh->filter_gran;
    uint64_t promoted = 0, pass0_skipped = 0, rec_probes_skipped = 0, ilp2_quads = 0, replay_batches = 0, ver_flushes = 0, rec_dp_hits = 0, rec_chunk_batches = 0, commute_a_flushes = 0, commute_p_flushes = 0;
    const int use_cmpge = (sh->cmpge_probe_mode != 0u) ? 1 : 0;

    uint32_t rec_pth = arena->promote_thresh;
    int can_promote = (sh->cfg.pre_promote_rec && rec_pth < 512u &&
                       should_promote_v73(ch->max_pg_dirty_hint, ch->total_recs, ch->active_pages_hint,
                                          rec_pth, sh->cfg.skew_mult));

    if (!can_promote) {
        pass0_skipped = 1ULL;
    } else {
        uint16_t pg_cnt[GNO_COMMUTE16_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_COMMUTE16_NUM_PAGES];
        uint32_t touched_cnt = 0;
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            /* H2(a): Pass-0 reads only compact 4B/rec keys[] (4x less traffic than 16B AoS) */
            const uint32_t * __restrict keys = ch->slab->keys + ch->segs[s].off_recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t pg = keys[i] >> 9;
                if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                pg_cnt[pg]++;
            }
        }
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (should_promote_v73(pg_cnt[pg], ch->total_recs, touched_cnt, rec_pth, sh->cfg.skew_mult) &&
                arena->dense_cnt < GNO_COMMUTE16_MAX_DENSE_POOL) {
                uint32_t idx = arena->dense_cnt;
                DensePage73 *dp = &arena->dense_pool[idx];
                pa73_copy_parent_page(dp->vals, pg, w, parent_pa, &arena->promo_slot_scans);
                arena->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
                arena->dense_ptrs[pg] = dp;
                arena->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
                arena->dense_list[arena->dense_cnt++] = (uint16_t)pg;
                promoted++;
            }
        }
    }

    if (arena->dense_cnt == 0u) {
        if (__builtin_expect(sh->ipc_rec_batch_mode != 0u, 1)) {
            uint32_t rec_bidx[32] __attribute__((aligned(64)));
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const uint32_t * __restrict keys = ch->slab->keys + ch->segs[s].off_recs;
                const uint64_t * __restrict vals = ch->slab->vals + ch->segs[s].off_recs;
                uint32_t len = ch->segs[s].len;
                for (uint32_t i = 0; i < len; i += 32u) {
                    uint32_t chunk = (len - i >= 32u) ? 32u : (len - i);
                    hash_bucket_batch_v73(keys + i, chunk, arena->bucket_mask, arena->hfn, is_w16, rec_bidx);
                    rec_chunk_batches++;
                    for (uint32_t k = 0; k < chunk; k++) {
                        if (pf_dist > 0 && k + 4u < chunk) {
                            uint32_t pb = rec_bidx[k + 4u];
                            if (is_w16) __builtin_prefetch(&((const Bucket16_73 *)arena->bucket_mem)[pb].key_gen[0], 1, 3);
                            else        __builtin_prefetch(&((const Bucket8_73 *)arena->bucket_mem)[pb].key_gen[0], 1, 3);
                        }
                        pa73_rec_put_prehashed_impl(arena, keys[i + k], vals[i + k], fgran, is_w16, is_quad, use_cmpge, rec_bidx[k]);
                    }
                }
            }
        } else {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const uint32_t * __restrict keys = ch->slab->keys + ch->segs[s].off_recs;
                const uint64_t * __restrict vals = ch->slab->vals + ch->segs[s].off_recs;
                uint32_t len = ch->segs[s].len;
                for (uint32_t i = 0; i < len; i++) {
                    if (pf_dist > 0 && i + (uint32_t)pf_dist < len) {
                        uint32_t b_idx = hash_bucket_v73(keys[i + (uint32_t)pf_dist], arena->bucket_mask, arena->hfn, is_w16);
                        if (is_w16) __builtin_prefetch(&((const Bucket16_73 *)arena->bucket_mem)[b_idx].key_gen[0], 1, 3);
                        else        __builtin_prefetch(&((const Bucket8_73 *)arena->bucket_mem)[b_idx].key_gen[0], 1, 3);
                    }
                    pa73_rec_put_impl(arena, keys[i], vals[i], fgran, is_w16, is_quad, use_cmpge);
                }
            }
        }
    } else {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const uint32_t * __restrict keys = ch->slab->keys + ch->segs[s].off_recs;
            const uint64_t * __restrict vals = ch->slab->vals + ch->segs[s].off_recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                if (pf_dist > 0 && i + (uint32_t)pf_dist < len) {
                    uint32_t prk = keys[i + (uint32_t)pf_dist];
                    if (arena->emeta[prk >> 9].dense_idx_p1 == 0u) {
                        uint32_t b_idx = hash_bucket_v73(prk, arena->bucket_mask, arena->hfn, is_w16);
                        if (is_w16) __builtin_prefetch(&((const Bucket16_73 *)arena->bucket_mem)[b_idx].key_gen[0], 1, 3);
                        else        __builtin_prefetch(&((const Bucket8_73 *)arena->bucket_mem)[b_idx].key_gen[0], 1, 3);
                    }
                }
                uint32_t rk = keys[i];
                if (__builtin_expect(sh->rec_dense_ptr_mode != 0u, 1)) {
                    DensePage73 *dp = arena->dense_ptrs[rk >> 9];
                    if (dp != NULL) { dp->vals[rk & 511u] = vals[i]; rec_dp_hits++; }
                    else pa73_rec_put_impl(arena, rk, vals[i], fgran, is_w16, is_quad, use_cmpge);
                } else {
                    uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                    if (di != 0u) arena->dense_pool[di - 1u].vals[rk & 511u] = vals[i];
                    else pa73_rec_put_impl(arena, rk, vals[i], fgran, is_w16, is_quad, use_cmpge);
                }
            }
        }
    }

    uint64_t rxor = 0, fast_pairs = 0, m4_fast_pages = 0;
    uint32_t shift = (fgran == GNO_COMMUTE16_FILTER_SECTOR64) ? 3u : 4u;
    int use_m4 = (sh->rec_m4 != 0u);
    int pending_p = -1;
    const uint64_t *pending_ptr = NULL;
    uint32_t rk_buf[8] __attribute__((aligned(64)));
    uint64_t v_buf[8]  __attribute__((aligned(64)));
    uint32_t buf_n = 0u;
    RecProbeItem73 pq[32];
    uint32_t pq_cnt = 0u;
    const int use_rec_ver_q = 0;
    const int use_rec_commute = (sh->rec_commute_mode != 0u) ? 1 : 0;
    uint32_t cm_a_rk[16] __attribute__((aligned(64)));
    uint8_t  cm_a_pneed[16];
    uint32_t cm_a_cnt = 0u;
    uint32_t cm_p_rk[16] __attribute__((aligned(64)));
    uint32_t cm_p_cnt = 0u;

    for (uint32_t blk = 0; blk < (GNO_COMMUTE16_NUM_PAGES / 64u); blk++) {
        uint64_t a_dbm = arena->dense_bm[blk];
        uint64_t a_sbm = arena->page_dirty_bm[blk];
        uint64_t p_dbm = parent_pa->dense_bm[blk];
        uint64_t p_sbm = parent_pa->page_dirty_bm[blk];
        uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;
        uint32_t base_p = blk << 6;
        if (any_bm == 0ULL) {
            if (sh->rec_ilp2_mode) {
                for (uint32_t k = 0; k < 64u; k += 4u) {
                    if (k + 4u < 64u) {
                        uint32_t np0 = base_p + k + 4u, np1 = base_p + k + 5u;
                        uint32_t np2 = base_p + k + 6u, np3 = base_p + k + 7u;
                        __builtin_prefetch((w->root_flat + ((size_t)np0 << 9)) + ((np0 * 37u + a * 17u) & 511u), 0, 3);
                        __builtin_prefetch((w->root_flat + ((size_t)np1 << 9)) + ((np1 * 37u + a * 17u) & 511u), 0, 3);
                        __builtin_prefetch((w->root_flat + ((size_t)np2 << 9)) + ((np2 * 37u + a * 17u) & 511u), 0, 3);
                        __builtin_prefetch((w->root_flat + ((size_t)np3 << 9)) + ((np3 * 37u + a * 17u) & 511u), 0, 3);
                    }
                    const uint64_t *rp0 = w->root_flat + ((size_t)(base_p + k + 0u) << 9);
                    const uint64_t *rp1 = w->root_flat + ((size_t)(base_p + k + 1u) << 9);
                    const uint64_t *rp2 = w->root_flat + ((size_t)(base_p + k + 2u) << 9);
                    const uint64_t *rp3 = w->root_flat + ((size_t)(base_p + k + 3u) << 9);
                    rxor ^= rec_verify_page4_x4_ilp2_vec(a, base_p + k + 0u, rp0, base_p + k + 1u, rp1,
                                                         base_p + k + 2u, rp2, base_p + k + 3u, rp3);
                }
                ilp2_quads += 16ULL;
                fast_pairs += 32ULL;
                m4_fast_pages += 64ULL;
            } else {
                for (uint32_t k = 0; k < 64u; k += 2u) {
                    if (k + 4u < 64u) {
                        uint32_t np0 = base_p + k + 4u;
                        uint32_t np1 = base_p + k + 5u;
                        __builtin_prefetch((w->root_flat + ((size_t)np0 << 9)) + ((np0 * 37u + a * 17u) & 511u), 0, 3);
                        __builtin_prefetch((w->root_flat + ((size_t)np1 << 9)) + ((np1 * 37u + a * 17u) & 511u), 0, 3);
                    }
                    rxor ^= rec_verify_page4_x2_vec(a, base_p + k, w->root_flat + ((size_t)(base_p + k) << 9),
                                                    base_p + k + 1u, w->root_flat + ((size_t)(base_p + k + 1u) << 9));
                }
                fast_pairs += 32ULL;
                m4_fast_pages += 64ULL;
            }
            continue;
        }
        if (use_m4) {
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                uint64_t bit = 1ULL << k;
                const uint64_t *fast_ptr = NULL;
                if (!(any_bm & bit)) {
                    fast_ptr = w->root_flat + ((size_t)p << 9);
                } else if (a_dbm & bit) {
                    fast_ptr = arena->dense_pool[arena->emeta[p].dense_idx_p1 - 1u].vals;
                } else {
                    uint32_t o0 = (p * 37u + a * 17u) & 511u;
                    uint32_t o1 = (o0 + 113u) & 511u;
                    uint32_t o2 = (o0 + 226u) & 511u;
                    uint32_t o3 = (o0 + 339u) & 511u;
                    uint64_t m4 = (1ULL << (o0 >> shift)) | (1ULL << (o1 >> shift)) |
                                  (1ULL << (o2 >> shift)) | (1ULL << (o3 >> shift));
                    uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_COMMUTE16_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit) ? 1 : 0;
                    if (p_is_dense) {
                        if ((asbm & m4) == 0ULL) {
                            if (a_sbm & bit) rec_probes_skipped += 4ULL;
                            fast_ptr = parent_pa->dense_pool[parent_pa->emeta[p].dense_idx_p1 - 1u].vals;
                        }
                    } else {
                        uint64_t psbm = (p_sbm & bit) ? ((fgran != GNO_COMMUTE16_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                        if (((asbm | psbm) & m4) == 0ULL) {
                            if (a_sbm & bit) rec_probes_skipped += 4ULL;
                            if (p_sbm & bit) rec_probes_skipped += 4ULL;
                            fast_ptr = w->root_flat + ((size_t)p << 9);
                        }
                    }
                }
                if (__builtin_expect(fast_ptr != NULL, 1)) {
                    if (sh->rec_ver_pf_mode) {
                        uint32_t p_pf = p + GNO_COMMUTE16_REC_PF_DIST;
                        if (p_pf < GNO_COMMUTE16_NUM_PAGES) {
                            uint32_t pf_blk = p_pf >> 6;
                            uint64_t pf_bit = 1ULL << (p_pf & 63u);
                            uint64_t pf_any = arena->dense_bm[pf_blk] | arena->page_dirty_bm[pf_blk] |
                                              parent_pa->dense_bm[pf_blk] | parent_pa->page_dirty_bm[pf_blk];
                            if ((pf_any & pf_bit) == 0ULL) {
                                const uint64_t *pf_base = w->root_flat + ((size_t)p_pf << 9);
                                uint32_t po0 = (p_pf * 37u + a * 17u) & 511u;
                                __builtin_prefetch(pf_base + po0, 0, 0);
                                __builtin_prefetch(pf_base + ((po0 + 113u) & 511u), 0, 0);
                                __builtin_prefetch(pf_base + ((po0 + 226u) & 511u), 0, 0);
                                __builtin_prefetch(pf_base + ((po0 + 339u) & 511u), 0, 0);
                            }
                        }
                    }
                    m4_fast_pages++;
                    if (pending_p < 0) {
                        pending_p = (int)p;
                        pending_ptr = fast_ptr;
                    } else {
                        rxor ^= rec_verify_page4_x2_vec(a, (uint32_t)pending_p, pending_ptr, p, fast_ptr);
                        fast_pairs++;
                        pending_p = -1;
                    }
                } else if (use_rec_ver_q) {
                    uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_COMMUTE16_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_COMMUTE16_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_ptrs[p]->vals : (w->root_flat + ((size_t)p << 9));
                    uint32_t o0 = (p * 37u + a * 17u) & 511u;
                    for (uint32_t s = 0; s < 4u; s++) {
                        uint32_t off = (o0 + s * 113u) & 511u;
                        uint32_t rk = (p << 9) | off;
                        uint64_t sbit = 1ULL << (off >> shift);
                        uint32_t flags = 0u;
                        if (asbm & sbit) flags |= 1u;
                        else if (a_sbm & bit) rec_probes_skipped++;
                        if (!p_is_dense) {
                            if (psbm & sbit) flags |= 2u;
                            else if (p_sbm & bit && !(flags & 1u)) rec_probes_skipped++;
                        }
                        if (flags == 0u) {
                            rk_buf[buf_n] = rk;
                            v_buf[buf_n]  = base_ptr[off];
                            if (++buf_n == 8u) {
                                rxor ^= rec_hash_buf8_vec(a, rk_buf, v_buf);
                                buf_n = 0u;
                            }
                        } else {
                            pq[pq_cnt].rk = rk;
                            pq[pq_cnt].flags = flags;
                            pq[pq_cnt].base_ptr = base_ptr;
                            pq_cnt++;
                        }
                    }
                    if (pq_cnt >= 16u) {
                        rxor ^= rec_ver_flush_probes_v73(a, arena, parent_pa, pq, pq_cnt,
                                                         is_w16, is_quad, parent_quad, use_cmpge,
                                                         rk_buf, v_buf, &buf_n);
                        pq_cnt = 0u;
                        ver_flushes++;
                    }
                } else if (use_rec_commute) {
                    /* v7.3 H2: Commutative Order-Free Flat-SoA 16-Wide Batched Recovery Verifier */
                    uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_COMMUTE16_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_COMMUTE16_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_ptrs[p]->vals : (w->root_flat + ((size_t)p << 9));
                    uint32_t o0 = (p * 37u + a * 17u) & 511u;
                    for (uint32_t s = 0; s < 4u; s++) {
                        uint32_t off = (o0 + s * 113u) & 511u;
                        uint32_t rk = (p << 9) | off;
                        uint64_t sbit = 1ULL << (off >> shift);
                        int need_a = (asbm & sbit) != 0ULL;
                        int need_p = (!p_is_dense && ((psbm & sbit) != 0ULL));
                        if (!need_a) {
                            if (a_sbm & bit) rec_probes_skipped++;
                            if (!need_p) {
                                if (!p_is_dense && (p_sbm & bit)) rec_probes_skipped++;
                                rk_buf[buf_n] = rk;
                                v_buf[buf_n]  = base_ptr[off];
                                if (++buf_n == 8u) {
                                    rxor ^= rec_hash_buf8_vec(a, rk_buf, v_buf);
                                    buf_n = 0u;
                                }
                            } else {
                                cm_p_rk[cm_p_cnt++] = rk;
                                if (cm_p_cnt == 16u) {
                                    rxor ^= rec_commute_flush_parent_v73(a, w, parent_pa, cm_p_rk, 16u, is_w16, parent_quad, use_cmpge, rk_buf, v_buf, &buf_n);
                                    cm_p_cnt = 0u;
                                    commute_p_flushes++;
                                }
                            }
                        } else {
                            cm_a_rk[cm_a_cnt]    = rk;
                            cm_a_pneed[cm_a_cnt] = (uint8_t)need_p;
                            cm_a_cnt++;
                            if (cm_a_cnt == 16u) {
                                rxor ^= rec_commute_flush_arena_v73(a, w, arena, parent_pa, cm_a_rk, cm_a_pneed, 16u, is_w16, is_quad, parent_quad, use_cmpge, cm_p_rk, &cm_p_cnt, &commute_p_flushes, rk_buf, v_buf, &buf_n);
                                cm_a_cnt = 0u;
                                commute_a_flushes++;
                            }
                        }
                    }
                } else {
                    /* H2(c): Buffered 8-wide AVX-512DQ m4-fallback hashing */
                    uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_COMMUTE16_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_COMMUTE16_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p].dense_idx_p1 - 1u].vals : (w->root_flat + ((size_t)p << 9));
                    for (uint32_t s = 0; s < 4u; s++) {
                        uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                        uint32_t rk = (p << 9) | off;
                        uint64_t sbit = 1ULL << (off >> shift);
                        uint64_t v = 0;
                        int found = 0;
                        if (asbm & sbit) found = pa73_sparse_probe_impl(arena, rk, &v, is_w16, is_quad, use_cmpge);
                        else if (a_sbm & bit) rec_probes_skipped++;
                        if (!found) {
                            if (p_is_dense) v = base_ptr[off];
                            else if (psbm & sbit) { if (!pa73_sparse_probe_impl(parent_pa, rk, &v, is_w16, parent_quad, use_cmpge)) v = base_ptr[off]; }
                            else { if (p_sbm & bit) rec_probes_skipped++; v = base_ptr[off]; }
                        }
                        rk_buf[buf_n] = rk;
                        v_buf[buf_n]  = v;
                        buf_n++;
                    }
                    if (buf_n == 8u) {
                        rxor ^= rec_hash_buf8_vec(a, rk_buf, v_buf);
                        buf_n = 0u;
                    }
                }
            }
        } else {
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                uint64_t bit = 1ULL << k;
                if (!(any_bm & bit)) {
                    rxor ^= rec_verify_page4_ilp4(a, p, w->root_flat + ((size_t)p << 9));
                } else if (a_dbm & bit) {
                    rxor ^= rec_verify_page4_ilp4(a, p, arena->dense_pool[arena->emeta[p].dense_idx_p1 - 1u].vals);
                } else {
                    uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_COMMUTE16_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                    int p_is_dense = (p_dbm & bit) ? 1 : 0;
                    uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_COMMUTE16_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                    const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p].dense_idx_p1 - 1u].vals : (w->root_flat + ((size_t)p << 9));
                    uint64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
                    for (uint32_t s = 0; s < 4u; s++) {
                        uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                        uint32_t rk = (p << 9) | off;
                        uint64_t sbit = 1ULL << (off >> shift);
                        uint64_t v = 0;
                        int found = 0;
                        if (asbm & sbit) found = pa73_sparse_probe_impl(arena, rk, &v, is_w16, is_quad, use_cmpge);
                        else if (a_sbm & bit) rec_probes_skipped++;
                        if (!found) {
                            if (p_is_dense) v = base_ptr[off];
                            else if (psbm & sbit) { if (!pa73_sparse_probe_impl(parent_pa, rk, &v, is_w16, parent_quad, use_cmpge)) v = base_ptr[off]; }
                            else { if (p_sbm & bit) rec_probes_skipped++; v = base_ptr[off]; }
                        }
                        uint64_t term = mix64(((uint64_t)a << 32) | rk) ^ v;
                        if (s == 0u) r0 = term; else if (s == 1u) r1 = term; else if (s == 2u) r2 = term; else r3 = term;
                    }
                    rxor ^= (r0 ^ r1) ^ (r2 ^ r3);
                }
            }
        }
    }
    if (pending_p >= 0) {
        rxor ^= rec_verify_page4_ilp4(a, (uint32_t)pending_p, pending_ptr);
    }
    if (pq_cnt > 0u) {
        rxor ^= rec_ver_flush_probes_v73(a, arena, parent_pa, pq, pq_cnt,
                                         is_w16, is_quad, parent_quad, use_cmpge,
                                         rk_buf, v_buf, &buf_n);
        pq_cnt = 0u;
        ver_flushes++;
    }
    if (cm_a_cnt > 0u) {
        rxor ^= rec_commute_flush_arena_v73(a, w, arena, parent_pa, cm_a_rk, cm_a_pneed, cm_a_cnt, is_w16, is_quad, parent_quad, use_cmpge, cm_p_rk, &cm_p_cnt, &commute_p_flushes, rk_buf, v_buf, &buf_n);
        cm_a_cnt = 0u;
        commute_a_flushes++;
    }
    if (cm_p_cnt > 0u) {
        rxor ^= rec_commute_flush_parent_v73(a, w, parent_pa, cm_p_rk, cm_p_cnt, is_w16, parent_quad, use_cmpge, rk_buf, v_buf, &buf_n);
        cm_p_cnt = 0u;
        commute_p_flushes++;
    }
    if (buf_n > 0u) {
        rxor ^= rec_hash_buf_tail(a, rk_buf, v_buf, buf_n);
        buf_n = 0u;
    }

    sh->asid_rec_xor[a] = rxor; sh->asid_rec_promoted[a] = promoted;
    sh->asid_pass0_skips[a] = pass0_skipped; sh->asid_filter_rec_skips[a] = rec_probes_skipped;
    sh->asid_rec_fast_pairs[a] = fast_pairs; sh->asid_rec_m4_fast_pages[a] = m4_fast_pages;
    sh->asid_promo_slot_scans[a] += arena->promo_slot_scans;
    sh->asid_rec_ilp2_quads[a] = ilp2_quads;
    sh->asid_rec_replay_hash_batches[a] = replay_batches;
    sh->asid_rec_ver_probe_flushes[a] = ver_flushes;
    sh->asid_rec_dense_ptr_hits[a] = rec_dp_hits;
    sh->asid_rec_chunk_hash_batches[a] = rec_chunk_batches;
    sh->asid_rec_commute_a_flushes[a] = commute_a_flushes;
    sh->asid_rec_commute_p_flushes[a] = commute_p_flushes;
}

static __attribute__((noinline)) void rec_w16_ll_pf0(V73Shared *sh, uint32_t a, PackedArena73 *ar, const PackedArena73 *p) { recover_asid_body_impl(sh, a, ar, p, 1, 0, 0, 0); }
static __attribute__((noinline)) void rec_w16_ll_pf4(V73Shared *sh, uint32_t a, PackedArena73 *ar, const PackedArena73 *p) { recover_asid_body_impl(sh, a, ar, p, 1, 0, 0, 4); }
static __attribute__((noinline)) void rec_generic(V73Shared *sh, uint32_t a, PackedArena73 *ar, const PackedArena73 *p, int is_w16, int is_quad, int p_quad, int pf_dist) { recover_asid_body_impl(sh, a, ar, p, is_w16, is_quad, p_quad, pf_dist); }

static inline int decide_rec_pf4(const V73Shared *sh, const PackedArena73 *arena, uint32_t use_quad) {
    if (use_quad) return 0;
    if (sh->adapt_pf_mode == GNO_COMMUTE16_PF_OFF)     return 0;
    if (sh->adapt_pf_mode == GNO_COMMUTE16_PF_ALWAYS4) return 1;
    return (pa73_bucket_table_bytes(arena) >= GNO_COMMUTE16_PF_REC_TABLE_BYTES_THRESH);
}

static void recover_asid_v73(V73Shared *sh, uint32_t a, PackedArena73 *arena) {
    uint32_t parent_idx = (a >= GNO_COMMUTE16_GEN1_END) ? (1u + (a - GNO_COMMUTE16_GEN1_END) / 2u) : a;
    const PackedArena73 *parent_pa = sh->gen1_pa[parent_idx];
    uint32_t use_quad = resolve_quad_v73(sh);
    if (sh->cfg.probe_step_mode == GNO_COMMUTE16_PROBE_ADAPTIVE && use_quad) sh->asid_adaptive_quad[a]++;
    pa73_reset(arena, sh->cfg.hash_fn, sh->chains[a].total_recs, sh->eff_promote_thresh,
               sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad, sh->is_w16, sh->opt_promo_dense_mode, 0u);

    int use_pf4 = decide_rec_pf4(sh, arena, use_quad);
    if (use_pf4) sh->asid_pf_enabled_rec[a] = 1u;

    if (sh->is_w16 && !use_quad) {
        if (use_pf4) rec_w16_ll_pf4(sh, a, arena, parent_pa);
        else         rec_w16_ll_pf0(sh, a, arena, parent_pa);
    } else {
        rec_generic(sh, a, arena, parent_pa, sh->is_w16 ? 1 : 0, use_quad ? 1 : 0, parent_pa->use_quad ? 1 : 0, (use_pf4 && !use_quad) ? 4 : 0);
    }
}

typedef struct {
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    pthread_t        threads[GNO_COMMUTE16_MAX_WORKERS];
    PackedArena73    gen1_bank[GNO_COMMUTE16_GEN1_END];
    PackedArena73    worker_arenas[GNO_COMMUTE16_MAX_WORKERS];
    CkptSlab73       ckpt_slabs[GNO_COMMUTE16_NUM_ASIDS];
    Commute16FlatRing   flat_rings[GNO_COMMUTE16_NUM_ASIDS];
    GnoCommute16CapEntry *cap_slabs[GNO_COMMUTE16_GEN1_END];
    uint32_t         cap_slab_cap[GNO_COMMUTE16_GEN1_END];
    uint64_t         cap_malloc_calls[GNO_COMMUTE16_GEN1_END];
    uint32_t         n_spawned;
    int              initialized;
    _Atomic int      shutdown;
    _Atomic uint64_t job_epoch;
    _Atomic uint32_t job_kind;
    _Atomic uint32_t active_workers;
    _Atomic uint32_t workers_done;
    V73Shared       *cur_sh;
} GnoCommute16Pool;

static GnoCommute16Pool g_pool73;

static void *persistent_worker_v73(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint64_t last_epoch = 0;
    while (1) {
        uint64_t ep = atomic_load_explicit(&g_pool73.job_epoch, memory_order_acquire);
        if (ep == last_epoch) {
            for (int spin = 0; spin < 4000; spin++) {
                ep = atomic_load_explicit(&g_pool73.job_epoch, memory_order_acquire);
                if (ep != last_epoch || atomic_load_explicit(&g_pool73.shutdown, memory_order_acquire)) break;
            }
            if (ep == last_epoch) {
                pthread_mutex_lock(&g_pool73.mu);
                while ((ep = atomic_load_explicit(&g_pool73.job_epoch, memory_order_acquire)) == last_epoch &&
                       !atomic_load_explicit(&g_pool73.shutdown, memory_order_acquire)) {
                    pthread_cond_wait(&g_pool73.cv, &g_pool73.mu);
                }
                pthread_mutex_unlock(&g_pool73.mu);
            }
        }
        if (atomic_load_explicit(&g_pool73.shutdown, memory_order_acquire)) break;
        last_epoch = ep;
        uint32_t aw = atomic_load_explicit(&g_pool73.active_workers, memory_order_acquire);
        if (tid < aw) {
            V73Shared *sh = g_pool73.cur_sh;
            uint32_t kind = atomic_load_explicit(&g_pool73.job_kind, memory_order_acquire);
            if (kind == 1u) {
                exec_dag_loop_v73(sh, &g_pool73.worker_arenas[tid]);
            } else if (kind == 2u) {
                while (1) {
                    uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                    if (a >= GNO_COMMUTE16_NUM_ASIDS) break;
                    recover_asid_v73(sh, a, &g_pool73.worker_arenas[tid]);
                }
            }
            atomic_fetch_add_explicit(&g_pool73.workers_done, 1u, memory_order_release);
        }
    }
    return NULL;
}

static void pool73_ensure(uint32_t workers) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_COMMUTE16_MAX_WORKERS) workers = GNO_COMMUTE16_MAX_WORKERS;
    if (!g_pool73.initialized) {
        memset(&g_pool73, 0, sizeof(g_pool73));
        pthread_mutex_init(&g_pool73.mu, NULL);
        pthread_cond_init(&g_pool73.cv, NULL);
        for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) pa73_init(&g_pool73.gen1_bank[a]);
        for (uint32_t a = 1; a < GNO_COMMUTE16_NUM_ASIDS; a++) ckpt_slab73_init(&g_pool73.ckpt_slabs[a], 16384u);
        for (uint32_t c = GNO_COMMUTE16_GEN1_END; c < GNO_COMMUTE16_NUM_ASIDS; c++) commute16_flat_ring_init(&g_pool73.flat_rings[c], GNO_COMMUTE16_IPC_INIT_CAP);
        for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) {
            g_pool73.cap_slab_cap[a] = 4096u;
            g_pool73.cap_slabs[a] = (GnoCommute16CapEntry *)malloc(g_pool73.cap_slab_cap[a] * sizeof(GnoCommute16CapEntry));
            g_pool73.cap_malloc_calls[a] = 0ULL;
        }
        pa73_init(&g_pool73.worker_arenas[0]);
        g_pool73.n_spawned = 1u;
        g_pool73.initialized = 1;
    }
    while (g_pool73.n_spawned < workers) {
        uint32_t tid = g_pool73.n_spawned;
        pa73_init(&g_pool73.worker_arenas[tid]);
        pthread_create(&g_pool73.threads[tid], NULL, persistent_worker_v73, (void *)(uintptr_t)tid);
        g_pool73.n_spawned++;
    }
}

void gno_v73_pool_shutdown(void) {
    if (!g_pool73.initialized) return;
    pthread_mutex_lock(&g_pool73.mu);
    atomic_store_explicit(&g_pool73.shutdown, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool73.cv);
    pthread_mutex_unlock(&g_pool73.mu);
    for (uint32_t t = 1; t < g_pool73.n_spawned; t++) {
        pthread_join(g_pool73.threads[t], NULL);
        pa73_free(&g_pool73.worker_arenas[t]);
    }
    pa73_free(&g_pool73.worker_arenas[0]);
    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) pa73_free(&g_pool73.gen1_bank[a]);
    for (uint32_t a = 1; a < GNO_COMMUTE16_NUM_ASIDS; a++) ckpt_slab73_free(&g_pool73.ckpt_slabs[a]);
    for (uint32_t c = GNO_COMMUTE16_GEN1_END; c < GNO_COMMUTE16_NUM_ASIDS; c++) commute16_flat_ring_free(&g_pool73.flat_rings[c]);
    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) { free(g_pool73.cap_slabs[a]); g_pool73.cap_slabs[a] = NULL; }
    pthread_cond_destroy(&g_pool73.cv);
    pthread_mutex_destroy(&g_pool73.mu);
    g_pool73.initialized = 0;
    g_pool73.n_spawned = 0;
}

static void pool73_dispatch(V73Shared *sh, uint32_t workers, uint32_t kind) {
    if (workers <= 1u) {
        if (kind == 1u) exec_dag_loop_v73(sh, &g_pool73.worker_arenas[0]);
        else {
            while (1) {
                uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                if (a >= GNO_COMMUTE16_NUM_ASIDS) break;
                recover_asid_v73(sh, a, &g_pool73.worker_arenas[0]);
            }
        }
        return;
    }
    g_pool73.cur_sh = sh;
    atomic_store_explicit(&g_pool73.job_kind, kind, memory_order_relaxed);
    atomic_store_explicit(&g_pool73.active_workers, workers, memory_order_relaxed);
    atomic_store_explicit(&g_pool73.workers_done, 0u, memory_order_release);

    pthread_mutex_lock(&g_pool73.mu);
    atomic_fetch_add_explicit(&g_pool73.job_epoch, 1ULL, memory_order_release);
    pthread_cond_broadcast(&g_pool73.cv);
    pthread_mutex_unlock(&g_pool73.mu);

    if (kind == 1u) exec_dag_loop_v73(sh, &g_pool73.worker_arenas[0]);
    else {
        while (1) {
            uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
            if (a >= GNO_COMMUTE16_NUM_ASIDS) break;
            recover_asid_v73(sh, a, &g_pool73.worker_arenas[0]);
        }
    }
    uint32_t need = workers - 1u, spins = 0;
    while (atomic_load_explicit(&g_pool73.workers_done, memory_order_acquire) < need) {
        if (++spins > 2048u) { sched_yield(); spins = 0; }
    }
}

static void run_v73_kernel(const V73Workload *w, const GnoCommute16Config *cfg, uint32_t mode,
                           uint32_t workers, GnoCommute16BenchResult *res) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_COMMUTE16_MAX_WORKERS) workers = GNO_COMMUTE16_MAX_WORKERS;
    pool73_ensure(workers);

    uint32_t is_w16 = (cfg->bucket_way == 16u) ? 1u : 0u;
    uint32_t adapt_pf_mode = (cfg->adapt_pf_mode <= 2u) ? cfg->adapt_pf_mode : GNO_COMMUTE16_PF_ADAPTIVE;
    uint32_t rec_m4 = cfg->rec_m4_mode ? 1u : 0u;
    uint32_t union_filter_mode = (cfg->union_filter_mode <= 2u) ? cfg->union_filter_mode : GNO_COMMUTE16_UNION_ADAPTIVE;
    uint32_t read_hash_mode = (cfg->read_hash_mode <= 2u) ? cfg->read_hash_mode : GNO_COMMUTE16_RHASH_ADAPTIVE_SPEC;
    uint32_t ipc_ring_mode = cfg->ipc_ring_mode ? GNO_COMMUTE16_IPC_FLAT_POOL : GNO_COMMUTE16_IPC_LINKED_MALLOC;
    uint32_t rw_split_mode = (cfg->rw_split_mode <= 2u) ? cfg->rw_split_mode : GNO_COMMUTE16_RWSPLIT_ADAPTIVE;
    uint32_t rec_ver_pf_mode = cfg->rec_ver_pf_mode ? 1u : 0u;
    uint32_t opt_promo_dense_mode = (cfg->opt_promo_dense_mode <= 2u) ? cfg->opt_promo_dense_mode : GNO_COMMUTE16_PROMO_DENSE_AND_CHAIN;
    uint32_t vec_write_hash_mode = cfg->vec_write_hash_mode ? GNO_COMMUTE16_VEC_WHASH_ON : GNO_COMMUTE16_VEC_WHASH_OFF;
    uint32_t cmpge_probe_mode = cfg->cmpge_probe_mode ? GNO_COMMUTE16_CMPGE_ON : GNO_COMMUTE16_CMPGE_OFF;
    uint32_t dense_fast_mode  = (cfg->dense_fast_mode <= 2u) ? cfg->dense_fast_mode : GNO_COMMUTE16_DENSE_FAST_ON;
    uint32_t rec_ilp2_mode        = cfg->rec_ilp2_mode ? GNO_COMMUTE16_REC_ILP2_ON : GNO_COMMUTE16_REC_ILP2_OFF;
    uint32_t stream_rw_mode       = (cfg->stream_rw_mode <= 2u) ? cfg->stream_rw_mode : GNO_COMMUTE16_STREAM_RW_FULL;
    uint32_t dense_lazy_meta_mode = (cfg->dense_lazy_meta_mode <= 2u) ? cfg->dense_lazy_meta_mode : GNO_COMMUTE16_DENSE_LAZY_ON;
    uint32_t rec_stream_mode      = (cfg->rec_stream_mode <= 2u) ? cfg->rec_stream_mode : GNO_COMMUTE16_REC_STREAM_FULL;
    uint32_t simd_rwhaz_mode      = (cfg->simd_rwhaz_mode <= 1u) ? cfg->simd_rwhaz_mode : 1u;
    uint32_t epoch_only_bm_mode   = (cfg->epoch_only_bm_mode <= 1u) ? cfg->epoch_only_bm_mode : 1u;
    uint32_t rec_dense_ptr_mode   = (cfg->rec_dense_ptr_mode <= 1u) ? cfg->rec_dense_ptr_mode : 0u;
    uint32_t p0_simd_rw_mode      = (cfg->p0_simd_rw_mode <= 1u) ? cfg->p0_simd_rw_mode : 1u;
    uint32_t ipc_rec_batch_mode   = (cfg->ipc_rec_batch_mode <= 2u) ? cfg->ipc_rec_batch_mode : 1u;
    uint32_t telem_adapt_mode     = (cfg->telem_adapt_mode <= 1u) ? cfg->telem_adapt_mode : 1u;
    uint32_t mask_rw_mode         = (cfg->mask_rw_mode <= 2u) ? cfg->mask_rw_mode : 0u;
    uint32_t rec_commute_mode     = (cfg->rec_commute_mode <= 1u) ? cfg->rec_commute_mode : 0u;
    uint32_t dense_hot_loop_mode  = (cfg->dense_hot_loop_mode <= 1u) ? cfg->dense_hot_loop_mode : 1u;

    uint64_t sparse_resets_before = 0, wraps_before = 0, overflows_before = 0;
    uint64_t slab_allocs_before = 0, ckpt_mallocs_before = 0, ipc_mallocs_before = 0;
    for (uint32_t a = 1; a < GNO_COMMUTE16_NUM_ASIDS; a++) {
        slab_allocs_before += g_pool73.ckpt_slabs[a].slab_allocs;
        ckpt_mallocs_before += g_pool73.ckpt_slabs[a].malloc_calls;
        g_pool73.ckpt_slabs[a].used_recs = 0u;
    }
    for (uint32_t c = GNO_COMMUTE16_GEN1_END; c < GNO_COMMUTE16_NUM_ASIDS; c++) {
        ipc_mallocs_before += g_pool73.flat_rings[c].malloc_calls;
        g_pool73.flat_rings[c].count = 0u;
    }
    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) {
        ipc_mallocs_before += g_pool73.cap_malloc_calls[a];
    }
    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) {
        sparse_resets_before += g_pool73.gen1_bank[a].sparse_resets;
        wraps_before += g_pool73.gen1_bank[a].gen_wraps;
        overflows_before += g_pool73.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_before += g_pool73.worker_arenas[t].sparse_resets;
        wraps_before += g_pool73.worker_arenas[t].gen_wraps;
        overflows_before += g_pool73.worker_arenas[t].bucket_overflows;
    }

    double t0 = now_us();
    V73Shared *sh = (V73Shared *)calloc(1, sizeof(V73Shared));
    sh->w = w; sh->cfg = *cfg; sh->mode = mode;
    sh->filter_gran = cfg->filter_gran;
    sh->is_w16 = is_w16;
    sh->adapt_pf_mode = adapt_pf_mode;
    sh->rec_m4 = rec_m4;
    sh->union_filter_mode = union_filter_mode;
    sh->read_hash_mode = read_hash_mode;
    sh->ipc_ring_mode = ipc_ring_mode;
    sh->rw_split_mode = rw_split_mode;
    sh->rec_ver_pf_mode = rec_ver_pf_mode;
    sh->opt_promo_dense_mode = opt_promo_dense_mode;
    sh->vec_write_hash_mode = vec_write_hash_mode;
    sh->cmpge_probe_mode = cmpge_probe_mode;
    sh->dense_fast_mode  = dense_fast_mode;
    sh->rec_ilp2_mode        = rec_ilp2_mode;
    sh->stream_rw_mode       = stream_rw_mode;
    sh->dense_lazy_meta_mode = dense_lazy_meta_mode;
    sh->rec_stream_mode      = rec_stream_mode;
    sh->simd_rwhaz_mode      = simd_rwhaz_mode;
    sh->epoch_only_bm_mode   = epoch_only_bm_mode;
    sh->rec_dense_ptr_mode   = rec_dense_ptr_mode;
    sh->p0_simd_rw_mode      = p0_simd_rw_mode;
    sh->ipc_rec_batch_mode   = ipc_rec_batch_mode;
    sh->telem_adapt_mode     = telem_adapt_mode;
    sh->mask_rw_mode         = mask_rw_mode;
    sh->rec_commute_mode     = rec_commute_mode;
    sh->dense_hot_loop_mode  = dense_hot_loop_mode;
    sh->eff_promote_thresh = scale_promote_thresh_v73(cfg->promote_thresh, w->n_ops);
    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) sh->gen1_pa[a] = &g_pool73.gen1_bank[a];
    for (uint32_t a = 1; a < GNO_COMMUTE16_NUM_ASIDS; a++) sh->chains[a].slab = &g_pool73.ckpt_slabs[a];

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_COMMUTE16_TX_BATCH - 1u) / GNO_COMMUTE16_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    uint64_t linked_init_mallocs = 0ULL;
    if (ipc_ring_mode == GNO_COMMUTE16_IPC_FLAT_POOL) {
        for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) {
            if (max_caps > g_pool73.cap_slab_cap[a]) {
                uint32_t nc = g_pool73.cap_slab_cap[a] ? g_pool73.cap_slab_cap[a] : 4096u;
                while (nc < max_caps) nc *= 2u;
                free(g_pool73.cap_slabs[a]);
                g_pool73.cap_slabs[a] = (GnoCommute16CapEntry *)malloc(nc * sizeof(GnoCommute16CapEntry));
                g_pool73.cap_slab_cap[a] = nc;
                g_pool73.cap_malloc_calls[a]++;
            }
            sh->caps[a] = g_pool73.cap_slabs[a];
        }
        for (uint32_t c = GNO_COMMUTE16_GEN1_END; c < GNO_COMMUTE16_NUM_ASIDS; c++) sh->flat_rings[c] = &g_pool73.flat_rings[c];
    } else {
        for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) {
            sh->caps[a] = (GnoCommute16CapEntry *)malloc(max_caps * sizeof(GnoCommute16CapEntry));
            linked_init_mallocs++;
        }
        for (uint32_t c = GNO_COMMUTE16_GEN1_END; c < GNO_COMMUTE16_NUM_ASIDS; c++) {
            commute16_ring_init(&sh->rings[c], cfg->ipc_ring_bits);
            linked_init_mallocs += 2ULL;
        }
    }
    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) dag_enqueue_v73(sh, 0x100u | a);

    pool73_dispatch(sh, workers, 1u);

    double tr0 = now_us();
    atomic_store_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
    pool73_dispatch(sh, workers, 2u);
    double t_rec = now_us() - tr0;

    uint64_t read_xor = 0, ipc_xor = 0, rec_xor = 0, faults = 0, cap_faults = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t prom_ex = 0, prom_rec = 0, pass0_skips = 0, rec_fast_pairs = 0, rec_m4_fast_pages = 0;
    uint64_t ipc_skips = 0, rec_skips = 0, slot_undos = 0, adapt_quad = 0;
    uint64_t retained_b = 0, written_b = 0, compactions = 0;
    uint64_t pf_p0_cnt = 0, pf_p1_cnt = 0, pf_rec_cnt = 0, union_p1_cnt = 0, vec_rhash_p1_cnt = 0, union_hits_tot = 0;
    uint64_t linked_dyn_mallocs = 0;
    uint64_t rw_tot_sum = 0, rw_fast_sum = 0, rw_haz_sum = 0, rw_v8_sum = 0;
    uint64_t promo_scans_sum = 0, p1_chain_sum = 0, vec_wb_sum = 0, vec_wk_sum = 0;
    uint64_t dense_hot_ow_sum = 0, rec_ilp2_quads_sum = 0;
    uint64_t p0_rw_sum = 0, miss_b_sum = 0, miss_k_sum = 0, dsync_sum = 0, rrep_b_sum = 0, rver_f_sum = 0; uint64_t simd_haz_sum = 0, ep_fold_sum = 0, rec_dp_sum = 0, p0_simd_sum = 0, ipc_bsec_sum = 0, rec_cb_sum = 0, telem_hot_sum = 0, mask_tails_sum = 0, cm_a_sum = 0, cm_p_sum = 0, dense_hot_sum = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;

    for (uint32_t a = 1; a < GNO_COMMUTE16_NUM_ASIDS; a++) {
        read_xor ^= sh->asid_read_xor[a]; ipc_xor ^= sh->asid_ipc_xor[a]; rec_xor ^= sh->asid_rec_xor[a];
        faults += sh->asid_faults[a]; cap_faults += sh->asid_cap_faults[a];
        comm_w += sh->asid_comm_w[a]; abort_w += sh->asid_abort_w[a];
        ipc_comm += sh->asid_ipc_comm[a]; ipc_abort += sh->asid_ipc_abort[a];
        prom_ex += sh->asid_exec_promoted[a]; prom_rec += sh->asid_rec_promoted[a];
        pass0_skips += sh->asid_pass0_skips[a]; rec_fast_pairs += sh->asid_rec_fast_pairs[a]; rec_m4_fast_pages += sh->asid_rec_m4_fast_pages[a]; ipc_skips += sh->asid_filter_ipc_skips[a];
        rec_skips += sh->asid_filter_rec_skips[a]; slot_undos += sh->asid_slot_undos[a];
        adapt_quad += sh->asid_adaptive_quad[a];
        retained_b += (uint64_t)sh->chains[a].total_recs * GNO_COMMUTE16_CKPT_REC_BYTES;
        pf_p0_cnt += sh->asid_pf_enabled_p0[a]; pf_p1_cnt += sh->asid_pf_enabled_p1[a]; pf_rec_cnt += sh->asid_pf_enabled_rec[a];
        union_p1_cnt += sh->asid_union_enabled_p1[a]; vec_rhash_p1_cnt += sh->asid_vec_rhash_p1[a];
        union_hits_tot += sh->asid_union_read_hits[a]; linked_dyn_mallocs += sh->asid_ipc_mallocs[a];
        rw_tot_sum += sh->asid_rw_batches_total[a]; rw_fast_sum += sh->asid_rw_batches_fast[a];
        rw_haz_sum += sh->asid_rw_batches_hazard[a]; rw_v8_sum += sh->asid_rw_vec8_reads[a];
        promo_scans_sum += sh->asid_promo_slot_scans[a]; p1_chain_sum += sh->asid_p1_slot_chain[a];
        vec_wb_sum += sh->asid_vec_write_batches[a]; vec_wk_sum += sh->asid_vec_write_keys[a];
        dense_hot_ow_sum += sh->asid_dense_hot_ow[a]; rec_ilp2_quads_sum += sh->asid_rec_ilp2_quads[a];
        p0_rw_sum += sh->asid_p0_rw_split[a]; miss_b_sum += sh->asid_stream_read_miss_batches[a];
        miss_k_sum += sh->asid_stream_read_miss_keys[a]; dsync_sum += sh->asid_dense_meta_syncs[a];
        rrep_b_sum += sh->asid_rec_replay_hash_batches[a]; rver_f_sum += sh->asid_rec_ver_probe_flushes[a];
        simd_haz_sum += sh->asid_simd_rwhaz_batches[a]; ep_fold_sum += sh->asid_epoch_only_bm_folds[a]; rec_dp_sum += sh->asid_rec_dense_ptr_hits[a];
        p0_simd_sum += sh->asid_p0_simd_rw_batches[a]; ipc_bsec_sum += sh->asid_ipc_batch_sectors[a]; rec_cb_sum += sh->asid_rec_chunk_hash_batches[a]; telem_hot_sum += sh->asid_telem_hot[a];
        mask_tails_sum += sh->asid_mask_rw_tails[a]; cm_a_sum += sh->asid_rec_commute_a_flushes[a]; cm_p_sum += sh->asid_rec_commute_p_flushes[a]; dense_hot_sum += sh->asid_dense_hot_fast_ops[a];
        written_b += sh->chains[a].written_bytes; compactions += sh->chains[a].compactions;
        t_ipc += sh->asid_ipc_us[a]; t_ckpt += sh->asid_ckpt_us[a];
        commute16_ckpt_reset(&sh->chains[a]);
    }
    if (ipc_ring_mode == GNO_COMMUTE16_IPC_LINKED_MALLOC) {
        for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) free(sh->caps[a]);
        for (uint32_t c = GNO_COMMUTE16_GEN1_END; c < GNO_COMMUTE16_NUM_ASIDS; c++) commute16_ring_free(&sh->rings[c]);
    }
    free(sh);

    uint64_t sparse_resets_after = 0, wraps_after = 0, overflows_after = 0;
    uint64_t slab_allocs_after = 0, ckpt_mallocs_after = 0, ipc_mallocs_after = 0;
    for (uint32_t a = 1; a < GNO_COMMUTE16_NUM_ASIDS; a++) {
        slab_allocs_after += g_pool73.ckpt_slabs[a].slab_allocs;
        ckpt_mallocs_after += g_pool73.ckpt_slabs[a].malloc_calls;
    }
    for (uint32_t c = GNO_COMMUTE16_GEN1_END; c < GNO_COMMUTE16_NUM_ASIDS; c++) ipc_mallocs_after += g_pool73.flat_rings[c].malloc_calls;
    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) ipc_mallocs_after += g_pool73.cap_malloc_calls[a];
    for (uint32_t a = 1; a < GNO_COMMUTE16_GEN1_END; a++) {
        sparse_resets_after += g_pool73.gen1_bank[a].sparse_resets;
        wraps_after += g_pool73.gen1_bank[a].gen_wraps;
        overflows_after += g_pool73.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_after += g_pool73.worker_arenas[t].sparse_resets;
        wraps_after += g_pool73.worker_arenas[t].gen_wraps;
        overflows_after += g_pool73.worker_arenas[t].bucket_overflows;
    }

    double elapsed = now_us() - t0;
    double ipc_norm = t_ipc / (double)workers;
    double ckpt_norm = t_ckpt / (double)workers;
    double exec_only = elapsed - t_rec - ipc_norm - ckpt_norm;
    if (exec_only < 0.0) exec_only = 0.0;

    memset(res, 0, sizeof(*res));
    res->mode = mode; res->workers_used = workers; res->n_ops = w->n_ops; res->regime = w->regime;
    res->bucket_way_used = is_w16 ? 16u : 8u;
    res->adapt_pf_mode_used = adapt_pf_mode;
    res->rec_m4_used = rec_m4;
    res->union_filter_mode_used = union_filter_mode;
    res->read_hash_mode_used = read_hash_mode;
    res->ipc_ring_mode_used = ipc_ring_mode;
    res->rw_split_mode_used = rw_split_mode;
    res->rec_ver_pf_mode_used = rec_ver_pf_mode;
    res->ckpt_slab_allocs = slab_allocs_after - slab_allocs_before;
    res->ckpt_malloc_calls = ckpt_mallocs_after - ckpt_mallocs_before;
    res->ipc_malloc_calls = (ipc_mallocs_after - ipc_mallocs_before) + linked_init_mallocs + linked_dyn_mallocs;
    res->elapsed_us = elapsed; res->exec_us = exec_only; res->ipc_us = ipc_norm;
    res->ckpt_us = ckpt_norm; res->recover_us = t_rec;
    res->m_ops_per_sec = (elapsed > 0.0) ? ((double)w->n_ops / elapsed) : 0.0;
    res->read_xor_64 = read_xor; res->ipc_xor_64 = ipc_xor; res->recovered_xor_64 = rec_xor;
    res->retained_bytes = retained_b; res->written_bytes = written_b; res->ipc_payload_copied_bytes = 0ULL;
    res->pages_promoted_exec = prom_ex; res->pages_promoted_rec = prom_rec;
    res->rec_pass0_skips = pass0_skips; res->rec_fast_pairs = rec_fast_pairs; res->rec_m4_fast_pages = rec_m4_fast_pages; res->filter_ipc_chunks_skipped = ipc_skips;
    res->filter_rec_probes_skipped = rec_skips; res->slot_direct_undos = slot_undos;
    res->sparse_resets = sparse_resets_after - sparse_resets_before;
    res->gen_wraps = wraps_after - wraps_before;
    res->bucket_overflows = overflows_after - overflows_before;
    res->adaptive_quad_selected = adapt_quad;
    res->ipc_msgs_committed = ipc_comm; res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_faults; res->compactions = compactions; res->fault_cnt = faults;
    res->committed_writes = comm_w; res->aborted_writes = abort_w;
    res->asid_pf_enabled_p0 = pf_p0_cnt; res->asid_pf_enabled_p1 = pf_p1_cnt; res->asid_pf_enabled_rec = pf_rec_cnt;
    res->asid_union_enabled_p1 = union_p1_cnt; res->asid_vec_rhash_p1 = vec_rhash_p1_cnt; res->union_read_fast_hits = union_hits_tot;
    res->rw_split_batches_total = rw_tot_sum; res->rw_split_batches_fast = rw_fast_sum;
    res->rw_split_batches_hazard = rw_haz_sum; res->rw_split_vec8_reads = rw_v8_sum;
    res->opt_promo_dense_mode_used = opt_promo_dense_mode; res->vec_write_hash_mode_used = vec_write_hash_mode;
    res->promo_slot_scans = promo_scans_sum; res->p1_slot_chain_asids = p1_chain_sum;
    res->vec_write_batches = vec_wb_sum; res->vec_write_keys = vec_wk_sum;
    res->cmpge_probe_mode_used = cmpge_probe_mode; res->dense_fast_mode_used = dense_fast_mode;
    res->rec_ilp2_mode_used = rec_ilp2_mode; res->dense_hot_overwrites = dense_hot_ow_sum;
    res->rec_ilp2_quads = rec_ilp2_quads_sum;
    res->stream_rw_mode_used = stream_rw_mode;
    res->dense_lazy_meta_mode_used = dense_lazy_meta_mode;
    res->rec_stream_mode_used = rec_stream_mode;
    res->simd_rwhaz_mode_used = simd_rwhaz_mode;
    res->epoch_only_bm_mode_used = epoch_only_bm_mode;
    res->rec_dense_ptr_mode_used = rec_dense_ptr_mode;
    res->p0_rw_split_asids = p0_rw_sum;
    res->stream_read_miss_batches = miss_b_sum;
    res->stream_read_miss_keys = miss_k_sum;
    res->dense_meta_syncs = dsync_sum;
    res->rec_replay_hash_batches = rrep_b_sum;
    res->rec_ver_probe_flushes = rver_f_sum;
    res->simd_rwhaz_batches = simd_haz_sum;
    res->epoch_only_bm_folds = ep_fold_sum;
    res->rec_dense_ptr_hits = rec_dp_sum;
    res->p0_simd_rw_mode_used = p0_simd_rw_mode;
    res->ipc_rec_batch_mode_used = ipc_rec_batch_mode;
    res->telem_adapt_mode_used = telem_adapt_mode;
    res->p0_simd_rw_batches = p0_simd_sum;
    res->ipc_batch_sectors = ipc_bsec_sum;
    res->rec_chunk_hash_batches = rec_cb_sum;
    res->telem_hot_asids = telem_hot_sum;
    res->mask_rw_mode_used = mask_rw_mode;
    res->rec_commute_mode_used = rec_commute_mode;
    res->dense_hot_loop_mode_used = dense_hot_loop_mode;
    res->mask_rw_tails = mask_tails_sum;
    res->rec_commute_a_flushes = cm_a_sum;
    res->rec_commute_p_flushes = cm_p_sum;
    res->dense_hot_fast_ops = dense_hot_sum;
}

int gno_v73_run_commute16_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                             uint32_t seed, const GnoCommute16Config *cfg, GnoCommute16BenchResult *out) {
    V73Workload w;
    build_workload_v73(&w, n_ops, regime, seed);
    if (mode == GNO_COMMUTE16_MODE_POSIX) run_posix_v73(&w, out);
    else run_v73_kernel(&w, cfg, mode, workers, out);
    free_workload_v73(&w);
    return 0;
}
