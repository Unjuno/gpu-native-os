static void vec_ckpt_emit(CkptSlab64 *c, PackedArena64 *pa, uint32_t rho_thresh_pct) {
    uint32_t k_unique = 0, k_epoch = 0;
    if (pa->dense_cnt == 0u) {
        k_unique = pa->count;
        k_epoch = pa->epoch_cnt;
    } else {
        for (uint32_t i = 0; i < pa->count; i++) {
            uint32_t s = pa->dirty_slots[i];
            if (pa->dense_slot[pa64_slot_rk(pa, s) >> 9] == 0u) k_unique++;
        }
        for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
            uint32_t s = pa->epoch_slots[i];
            if (pa->dense_slot[pa64_slot_rk(pa, s) >> 9] == 0u) k_epoch++;
        }
        for (uint32_t i = 0; i < pa->dense_cnt; i++) {
            DensePage64 *dp = &pa->dense_pool[i];
            k_unique += dp->dirty_cnt;
            k_epoch += dp->epoch_cnt;
        }
    }

    uint32_t prosp = c->total_recs + k_epoch;
    uint32_t rho_pct = (k_unique > 0u) ? (uint32_t)(((uint64_t)prosp * 100ULL) / (uint64_t)k_unique) : 100u;
    int do_compact = (c->total_recs > 0u && rho_pct >= rho_thresh_pct);

    if (do_compact) {
        c->head = 0u;
        c->num_segs = 0u;
        c->total_recs = 0u;
        ckpt64_slab_ensure(c, k_unique + 1u);
        VecCkptRec64 *buf = c->buf;
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            if (pa->bucket_mode == GNO_GT_MODE_GT_B8) {
                for (uint32_t i = 0; i < pa->count; i++) {
                    uint32_t s = pa->dirty_slots[i];
                    const Bucket8_64 *b = &pa->slab->b8[s >> 3u];
                    uint32_t lane = s & 7u;
                    buf[idx].raw_key = b->key_gen[lane] & GNO_GT_KEY_MASK;
                    buf[idx].val = b->val[lane];
                    idx++;
                }
            } else {
                for (uint32_t i = 0; i < pa->count; i++) {
                    uint32_t s = pa->dirty_slots[i];
                    const Bucket4_64 *b = &pa->slab->b4[s >> 2u];
                    uint32_t lane = s & 3u;
                    buf[idx].raw_key = b->key_gen[lane] & GNO_GT_KEY_MASK;
                    buf[idx].val = b->val[lane];
                    idx++;
                }
            }
        } else {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t s = pa->dirty_slots[i];
                uint32_t rk = pa64_slot_rk(pa, s);
                if (pa->dense_slot[rk >> 9] == 0u) {
                    buf[idx].raw_key = rk; buf[idx].val = pa64_slot_val(pa, s); idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage64 *dp = &pa->dense_pool[i];
                for (uint32_t b = 0; b < 8u; b++) {
                    uint64_t m = dp->dirty_bm[b];
                    while (m) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(m);
                        uint32_t off = (b << 6) | bit;
                        buf[idx].raw_key = (pg << 9) | off; buf[idx].val = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->seg_off[0] = 0u;
        c->seg_len[0] = idx;
        c->head = idx;
        c->num_segs = 1u;
        c->total_recs = idx;
        c->max_pg_dirty_hint = pa->max_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->compactions++;
        c->written_bytes += (uint64_t)idx * 16ULL;
    } else {
        uint32_t base_off = c->head;
        ckpt64_slab_ensure(c, base_off + k_epoch + 1u);
        VecCkptRec64 *buf = c->buf + base_off;
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            if (pa->bucket_mode == GNO_GT_MODE_GT_B8) {
                for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                    uint32_t s = pa->epoch_slots[i];
                    const Bucket8_64 *b = &pa->slab->b8[s >> 3u];
                    uint32_t lane = s & 7u;
                    buf[idx].raw_key = b->key_gen[lane] & GNO_GT_KEY_MASK;
                    buf[idx].val = b->val[lane];
                    idx++;
                }
            } else {
                for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                    uint32_t s = pa->epoch_slots[i];
                    const Bucket4_64 *b = &pa->slab->b4[s >> 2u];
                    uint32_t lane = s & 3u;
                    buf[idx].raw_key = b->key_gen[lane] & GNO_GT_KEY_MASK;
                    buf[idx].val = b->val[lane];
                    idx++;
                }
            }
        } else {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t s = pa->epoch_slots[i];
                uint32_t rk = pa64_slot_rk(pa, s);
                if (pa->dense_slot[rk >> 9] == 0u) {
                    buf[idx].raw_key = rk; buf[idx].val = pa64_slot_val(pa, s); idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage64 *dp = &pa->dense_pool[i];
                if (dp->epoch_cnt == 0u) continue;
                for (uint32_t b = 0; b < 8u; b++) {
                    uint64_t m = dp->epoch_bm[b];
                    while (m) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(m);
                        uint32_t off = (b << 6) | bit;
                        buf[idx].raw_key = (pg << 9) | off; buf[idx].val = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->seg_off[c->num_segs] = base_off;
        c->seg_len[c->num_segs] = idx;
        c->num_segs++;
        c->head = base_off + idx;
        c->total_recs += idx;
        c->max_pg_dirty_hint += pa->max_epoch_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->written_bytes += (uint64_t)idx * 16ULL;
    }

    if (pa->epoch_cnt > 0u) {
        pa->epoch_gen++;
        if (__builtin_expect(pa->epoch_gen == 0u, 0)) {
            uint32_t n_bkt = pa->bucket_mask + 1u;
            if (pa->bucket_mode == GNO_GT_MODE_GT_B8) {
                for (uint32_t i = 0; i < n_bkt; i++) {
                    memset(pa->slab->b8[i].epoch_stamp, 0, sizeof(pa->slab->b8[i].epoch_stamp));
                }
            } else {
                for (uint32_t i = 0; i < n_bkt; i++) {
                    memset(pa->slab->b4[i].epoch_stamp, 0, sizeof(pa->slab->b4[i].epoch_stamp));
                }
            }
            pa->epoch_gen = 1u;
        }
        pa->epoch_cnt = 0;
        for (uint32_t i = 0; i < pa->touched_cnt; i++) {
            pa->emeta[pa->touched_pages[i]].epoch_cnt = 0u;
        }
    }
    pa->max_epoch_pg_dirty = 0;
    for (uint32_t i = 0; i < pa->dense_cnt; i++) {
        DensePage64 *dp = &pa->dense_pool[i];
        memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
        dp->epoch_cnt = 0;
    }
}

typedef struct __attribute__((aligned(64))) {
    const V64Workload *w;
    GnoGtConfig        cfg;
    uint32_t           mode;
    uint32_t           filter_gran;
    PackedArena64     *gen1_pa[GNO_GT_GEN1_END];
    CkptSlab64        *chains[GNO_GT_NUM_ASIDS];
    GnoGtCapEntry     *caps[GNO_GT_GEN1_END];
    uint32_t           cap_cnt[GNO_GT_GEN1_END];
    VecRing64          rings[GNO_GT_NUM_ASIDS];

    __attribute__((aligned(64))) _Atomic uint32_t dag_head;
    __attribute__((aligned(64))) _Atomic uint32_t dag_tail;
    __attribute__((aligned(64))) _Atomic uint32_t dag_done;
    __attribute__((aligned(64))) _Atomic uint64_t p0_dirty_sum;
    _Atomic uint64_t   p0_active_pages_sum;
    _Atomic uint64_t   p0_overflows_sum;
    _Atomic uint32_t   p0_done_cnt;
    __attribute__((aligned(64))) _Atomic uint32_t rec_next_asid;
    __attribute__((aligned(64))) uint32_t         dag_q[32];
    __attribute__((aligned(64))) _Atomic uint32_t dag_ready[32];

    __attribute__((aligned(64))) uint64_t asid_rec_xor[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_promoted[GNO_GT_NUM_ASIDS];
    uint64_t           asid_pass0_skips[GNO_GT_NUM_ASIDS];
    uint64_t           asid_filter_ipc_skips[GNO_GT_NUM_ASIDS];
    uint64_t           asid_filter_rec_skips[GNO_GT_NUM_ASIDS];
    uint64_t           asid_slot_undos[GNO_GT_NUM_ASIDS];
    uint64_t           asid_adaptive_quad[GNO_GT_NUM_ASIDS];
    uint64_t           asid_adaptive_b8[GNO_GT_NUM_ASIDS];
    uint64_t           asid_exec_read_vec[GNO_GT_NUM_ASIDS];
    uint64_t           asid_vec_blocks[GNO_GT_NUM_ASIDS];
    uint64_t           asid_pf_gate_enabled[GNO_GT_NUM_ASIDS];
    uint64_t           asid_pf_gate_bypassed[GNO_GT_NUM_ASIDS];
    uint64_t           asid_pf_tx_bypassed[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_pf_batches[GNO_GT_NUM_ASIDS];
    uint64_t           asid_hash_fastpath[GNO_GT_NUM_ASIDS];
    uint64_t           asid_hash_fallback[GNO_GT_NUM_ASIDS];
    uint64_t           asid_ipc_fastpath_slices[GNO_GT_NUM_ASIDS];
    uint64_t           asid_dense_free_tx_batches[GNO_GT_NUM_ASIDS];
    uint64_t           asid_b8_gate_triggered[GNO_GT_NUM_ASIDS];

    uint64_t asid_read_xor[GNO_GT_NUM_ASIDS];
    uint64_t asid_ipc_xor[GNO_GT_NUM_ASIDS];
    uint64_t asid_faults[GNO_GT_NUM_ASIDS];
    uint64_t asid_cap_faults[GNO_GT_NUM_ASIDS];
    uint64_t asid_comm_w[GNO_GT_NUM_ASIDS];
    uint64_t asid_abort_w[GNO_GT_NUM_ASIDS];
    uint64_t asid_ipc_comm[GNO_GT_NUM_ASIDS];
    uint64_t asid_ipc_abort[GNO_GT_NUM_ASIDS];
    uint64_t asid_exec_promoted[GNO_GT_NUM_ASIDS];
    double   asid_ipc_us[GNO_GT_NUM_ASIDS];
    double   asid_ckpt_us[GNO_GT_NUM_ASIDS];
} V64Shared;

static inline uint32_t predict_recs_v64(const V64Shared *sh, uint32_t asid) {
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 2048u;
    double avg_dirty = (double)atomic_load_explicit(&sh->p0_dirty_sum, memory_order_relaxed) / (double)done;
    double ratio = (double)sh->w->p1_len[asid] / (double)(sh->w->p0_len[1] ? sh->w->p0_len[1] : 1u);
    double pred = avg_dirty * pow(ratio > 0.1 ? ratio : 0.1, 0.85) * ((double)sh->cfg.headroom_pct / 100.0);
    return (uint32_t)pred + 64u;
}

static inline uint32_t resolve_quad_v64(const V64Shared *sh) {
    if (sh->cfg.probe_step_mode == GNO_GT_PROBE_LINEAR) return 0u;
    if (sh->cfg.probe_step_mode == GNO_GT_PROBE_QUAD) return 1u;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 0u;
    uint64_t avg_active = atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
    return (avg_active < 640ULL) ? 1u : 0u;
}

static inline uint32_t resolve_bmode_v64(const V64Shared *sh, int is_phase0, int *out_gate_triggered) {
    if (out_gate_triggered) *out_gate_triggered = 0;
    if (sh->mode == GNO_GT_MODE_GT_B4) return GNO_GT_MODE_GT_B4;
    if (sh->mode == GNO_GT_MODE_GT_B8) return GNO_GT_MODE_GT_B8;
    if (sh->cfg.adaptive_b8_mode == 0u) return GNO_GT_MODE_GT_B4;
    if (sh->cfg.adaptive_b8_mode == 1u) return GNO_GT_MODE_GT_B8;
    if (is_phase0) return GNO_GT_MODE_GT_B4;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return GNO_GT_MODE_GT_B4;
    uint64_t avg_ovf = atomic_load_explicit(&sh->p0_overflows_sum, memory_order_relaxed) / (uint64_t)done;
    uint64_t thresh  = (sh->cfg.b8_ovf_thresh != 0u)
                           ? (uint64_t)sh->cfg.b8_ovf_thresh
                           : (uint64_t)GNO_GT_DEFAULT_B8_OVF_THRESH;
    if (avg_ovf >= thresh) {
        if (out_gate_triggered) *out_gate_triggered = 1;
        return GNO_GT_MODE_GT_B8;
    }
    return GNO_GT_MODE_GT_B4;
}

static inline int resolve_pf_v64(const V64Shared *sh, uint32_t *out_tx_gate_pages) {
    *out_tx_gate_pages = 0u;
    if (sh->cfg.prefetch_dist == 0u || sh->cfg.prefetch_mode == GNO_GT_PF_OFF) {
        return 0;
    }
    if (sh->cfg.prefetch_mode == GNO_GT_PF_FORCE) {
        return 1;
    }
    const uint32_t gate = sh->cfg.pf_gate_pages ? sh->cfg.pf_gate_pages : GNO_GT_DEFAULT_PF_GATE;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done > 0u) {
        uint64_t avg_active =
            atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
        if (avg_active < (uint64_t)gate) {
            return 0;
        }
    }
    *out_tx_gate_pages = gate;
    return 1;
}

static inline __attribute__((always_inline)) void flush_exec_read_vec8(
    const uint64_t *keys8, const uint64_t *vals8, uint64_t *rxor, uint64_t *exec_vec_cnt
) {
#if defined(__AVX512DQ__) && defined(__AVX512F__)
    __m512i vk = _mm512_load_si512((const void *)keys8);
    __m512i vv = _mm512_load_si512((const void *)vals8);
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
    (*exec_vec_cnt)++;
}

static inline void dag_enqueue_v64(V64Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

typedef struct {
    uint32_t raw_key;
    uint32_t slot;
    int      existed;
    uint64_t old_val;
} VecUndo64;

static inline __attribute__((always_inline)) uint32_t exec_tx_inner_body_impl(
    const V64Workload *w, const V64Op * restrict ops, const uint8_t * restrict perms,
    uint32_t start, uint32_t end, uint32_t ulen, uint64_t a_hi, uint32_t fgran, uint32_t pf_dist,
    uint32_t b_mask, uint32_t b_shift, uint32_t hfn, PackedArena64 *pa, const PackedArena64 *parent_pa,
    VecUndo64 * restrict undo, uint64_t * restrict rx_k, uint64_t * restrict rx_v,
    uint32_t *rx_n, uint64_t *read_xor, uint64_t *exec_rvec, uint64_t *faults,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int is_b8, const int parent_b8, const int do_pf_tx, const int hfn_c,
    const int assume_no_dense, uint32_t *out_next_i
) {
    const uint32_t pf_limit = (do_pf_tx && end > pf_dist) ? (end - pf_dist) : start;
    uint32_t i = start;
    for (; i < end; i++) {
        if (do_pf_tx && i < pf_limit) {
            pa64_prefetch_op_sparse(pa, &ops[i + pf_dist], b_mask, b_shift, hfn, is_b8, hfn_c);
        }
        const V64Op *op = &ops[i];
        uint32_t pg = op->raw_key >> 9;
        if (op->op == GNO_GT_OP_WRITE) {
            if (__builtin_expect(!(perms[pg] & GNO_GT_PERM_W), 0)) {
                (*faults)++;
            } else {
                int ex = 0; uint64_t ov = 0;
                uint32_t slot = pa64_exec_put_impl(
                    pa, op->raw_key, op->val, w, parent_pa, fgran, hfn,
                    &ex, &ov, is_quad, is_sec64, is_b8, hfn_c, assume_no_dense);
                undo[ulen].raw_key = op->raw_key;
                undo[ulen].slot = slot;
                undo[ulen].existed = ex;
                undo[ulen].old_val = ov;
                ulen++;
                if (assume_no_dense && __builtin_expect(pa->dense_cnt != 0u, 0)) {
                    i++;
                    break;
                }
            }
        } else {
            uint64_t v = pa64_read_with_parent_impl(
                w, pa, parent_pa, op->raw_key, fgran, hfn,
                is_quad, parent_quad, is_sec64, is_b8, parent_b8, hfn_c, assume_no_dense);
            uint32_t rn = *rx_n;
            rx_k[rn] = a_hi | (uint64_t)op->raw_key;
            rx_v[rn] = v;
            if (++rn == 8u) {
                flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
                rn = 0u;
            }
            *rx_n = rn;
        }
    }
    if (out_next_i) *out_next_i = i;
    return ulen;
}

static inline __attribute__((always_inline)) uint32_t exec_tx_inner_impl(
    const V64Workload *w, const V64Op * restrict ops, const uint8_t * restrict perms,
    uint32_t base, uint32_t end, uint64_t a_hi, uint32_t fgran, uint32_t pf_dist,
    uint32_t b_mask, uint32_t b_shift, uint32_t hfn, PackedArena64 *pa, const PackedArena64 *parent_pa,
    VecUndo64 * restrict undo, uint64_t * restrict rx_k, uint64_t * restrict rx_v,
    uint32_t *rx_n, uint64_t *read_xor, uint64_t *exec_rvec, uint64_t *faults,
    uint64_t *dense_free_batches,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int is_b8, const int parent_b8, const int do_pf_tx, const int hfn_c
) {
    if (__builtin_expect(pa->dense_cnt == 0u, 1)) {
        (*dense_free_batches)++;
        uint32_t next_i = base;
        uint32_t ulen = exec_tx_inner_body_impl(
            w, ops, perms, base, end, 0u, a_hi, fgran, pf_dist, b_mask, b_shift, hfn,
            pa, parent_pa, undo, rx_k, rx_v, rx_n, read_xor, exec_rvec, faults,
            is_quad, parent_quad, is_sec64, is_b8, parent_b8, do_pf_tx, hfn_c, 1, &next_i);
        if (__builtin_expect(next_i < end, 0)) {
            ulen = exec_tx_inner_body_impl(
                w, ops, perms, next_i, end, ulen, a_hi, fgran, 0u, b_mask, b_shift, hfn,
                pa, parent_pa, undo, rx_k, rx_v, rx_n, read_xor, exec_rvec, faults,
                is_quad, parent_quad, is_sec64, is_b8, parent_b8, 0, hfn_c, 0, NULL);
        }
        return ulen;
    }
    return exec_tx_inner_body_impl(
        w, ops, perms, base, end, 0u, a_hi, fgran, 0u, b_mask, b_shift, hfn,
        pa, parent_pa, undo, rx_k, rx_v, rx_n, read_xor, exec_rvec, faults,
        is_quad, parent_quad, is_sec64, is_b8, parent_b8, 0, hfn_c, 0, NULL);
}

static inline __attribute__((always_inline)) void exec_phase0_loop_impl(
    V64Shared *sh, uint32_t a, PackedArena64 *pa, uint32_t tx_gate_pages,
    const int is_quad, const int is_sec64, const int is_b8, const int do_pf, const int hfn_c
) {
    const V64Workload *w = sh->w;
    const V64Op * restrict ops = w->p0_ops[a];
    const uint8_t * restrict perms = w->page_perms;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p0_len[a];
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t msg_seq = 0;
    const uint32_t b_mask = pa->bucket_mask;
    const uint32_t b_shift = pa->bucket_shift;
    const uint32_t hfn = pa->hfn;
    const uint32_t pf_dist = sh->cfg.prefetch_dist;

    VecUndo64 undo[GNO_GT_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t slot_undos = 0, exec_rvec = 0, pf_tx_byp = 0, df_batches = 0;
    uint64_t rx_k[8] __attribute__((aligned(64)));
    uint64_t rx_v[8] __attribute__((aligned(64)));
    uint32_t rx_n = 0u;
    uint64_t a_hi = (uint64_t)a << 32;
    double t_ipc = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_GT_TX_BATCH, tx++) {
        uint32_t end = base + GNO_GT_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen;
        if (do_pf && pa->dense_cnt == 0u && pa->active_pages >= tx_gate_pages) {
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, pf_dist, b_mask, b_shift, hfn,
                pa, NULL, undo, rx_k, rx_v, &rx_n, &read_xor, &exec_rvec, &faults, &df_batches,
                is_quad, 0, is_sec64, is_b8, 0, 1, hfn_c);
        } else {
            if (do_pf) pf_tx_byp++;
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, 0u, b_mask, b_shift, hfn,
                pa, NULL, undo, rx_k, rx_v, &rx_n, &read_xor, &exec_rvec, &faults, &df_batches,
                is_quad, 0, is_sec64, is_b8, 0, 0, hfn_c);
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint64_t rv = undo[u].existed ? undo[u].old_val : w->root_pages[pg][off];
                uint16_t di = pa->dense_slot[pg];
                if (di != 0u) {
                    pa->dense_pool[di - 1u].vals[off] = rv;
                } else {
                    uint32_t s = undo[u].slot;
                    if (is_b8) pa->slab->b8[s >> 3u].val[s & 7u] = rv;
                    else       pa->slab->b4[s >> 2u].val[s & 3u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen; ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key64(&ops[base], end - base, m);
                uint32_t cid = sh->cap_cnt[a]++;
                uint16_t cperms = ((msg_seq % 16u) == 11u) ? GNO_GT_CAP_CONSUME : (GNO_GT_CAP_R | GNO_GT_CAP_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a; sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_GT_SLICE_WORDS; sh->caps[a][cid].perms = cperms;
                sh->caps[a][cid].gen_tag = gtag; sh->caps[a][cid].revoked = 0u;

                GnoGtIpcDesc d;
                d.cap_id = cid; d.sender_asid = a; d.base_key = bk;
                d.slice_words = GNO_GT_SLICE_WORDS; d.gen_tag = gtag;
                vec_ring_push(&sh->rings[dst], &d);

                if ((msg_seq % 16u) == 5u) { sh->caps[a][cid].revoked = 1u; sh->caps[a][cid].gen_tag++; }
                ipc_comm++; msg_seq++;
            }
            t_ipc += (now_us() - ti0);
        }
    }

    for (uint32_t t = 0u; t < rx_n; t++) read_xor ^= mix64(rx_k[t]) ^ rx_v[t];
    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_exec_read_vec[a] += exec_rvec;
    sh->asid_pf_tx_bypassed[a] += pf_tx_byp;
    sh->asid_dense_free_tx_batches[a] += df_batches;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_ipc_comm[a] += ipc_comm;
    sh->asid_ipc_abort[a] += ipc_abort;
    sh->asid_ipc_us[a] += t_ipc;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
}

#define DEFINE_P0_S64(suf, HFN_C) \
static __attribute__((noinline)) void exec_p0_b4_lin_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa) { exec_phase0_loop_impl(sh, a, pa, 0u, 0, 1, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p0_b4_quad_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa) { exec_phase0_loop_impl(sh, a, pa, 0u, 1, 1, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p0_b4_lin_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, uint32_t g) { exec_phase0_loop_impl(sh, a, pa, g, 0, 1, 0, 1, (HFN_C)); } \
static __attribute__((noinline)) void exec_p0_b4_quad_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, uint32_t g) { exec_phase0_loop_impl(sh, a, pa, g, 1, 1, 0, 1, (HFN_C)); } \
static __attribute__((noinline)) void exec_p0_b8_lin_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa) { exec_phase0_loop_impl(sh, a, pa, 0u, 0, 1, 1, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p0_b8_quad_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa) { exec_phase0_loop_impl(sh, a, pa, 0u, 1, 1, 1, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p0_b8_lin_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, uint32_t g) { exec_phase0_loop_impl(sh, a, pa, g, 0, 1, 1, 1, (HFN_C)); } \
static __attribute__((noinline)) void exec_p0_b8_quad_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, uint32_t g) { exec_phase0_loop_impl(sh, a, pa, g, 1, 1, 1, 1, (HFN_C)); }

DEFINE_P0_S64(fh, (int)GNO_GT_HASH_FIB_HIGH)
DEFINE_P0_S64(m3, (int)GNO_GT_HASH_MURMUR3)

static __attribute__((noinline)) void exec_p0_b4_gen(V64Shared *sh, uint32_t a, PackedArena64 *pa, uint32_t g, int q, int dp) {
    if (dp) { if (q) exec_phase0_loop_impl(sh, a, pa, g, 1, 0, 0, 1, -1); else exec_phase0_loop_impl(sh, a, pa, g, 0, 0, 0, 1, -1); }
    else    { if (q) exec_phase0_loop_impl(sh, a, pa, 0u, 1, 0, 0, 0, -1); else exec_phase0_loop_impl(sh, a, pa, 0u, 0, 0, 0, 0, -1); }
}
static __attribute__((noinline)) void exec_p0_b8_gen(V64Shared *sh, uint32_t a, PackedArena64 *pa, uint32_t g, int q, int dp) {
    if (dp) { if (q) exec_phase0_loop_impl(sh, a, pa, g, 1, 0, 1, 1, -1); else exec_phase0_loop_impl(sh, a, pa, g, 0, 0, 1, 1, -1); }
    else    { if (q) exec_phase0_loop_impl(sh, a, pa, 0u, 1, 0, 1, 0, -1); else exec_phase0_loop_impl(sh, a, pa, 0u, 0, 0, 1, 0, -1); }
}

static void exec_phase0_v64(V64Shared *sh, uint32_t a) {
    PackedArena64 *pa = sh->gen1_pa[a];
    uint32_t est_w = (sh->w->p0_len[a] * 60u) / 100u + 64u;
    uint32_t p0_quad = (sh->cfg.probe_step_mode == GNO_GT_PROBE_QUAD) ? 1u : 0u;
    uint32_t bmode = resolve_bmode_v64(sh, 1, NULL);
    uint64_t ovf_before = pa->bucket_overflows;
    pa64_reset(pa, sh->cfg.hash_fn, est_w, sh->cfg.promote_thresh, sh->cfg.skew_mult, sh->cfg.load_factor_pct, p0_quad, bmode);

    uint32_t tx_gate = 0u;
    int do_pf = resolve_pf_v64(sh, &tx_gate);
    int is_sec64 = (sh->filter_gran == GNO_GT_FILTER_SECTOR64);
    uint32_t hfn = sh->cfg.hash_fn;
    if (bmode == GNO_GT_MODE_GT_B8) {
        if (is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH) {
            sh->asid_hash_fastpath[a]++;
            if (do_pf) { if (p0_quad) exec_p0_b8_quad_s64_pf1_fh(sh, a, pa, tx_gate); else exec_p0_b8_lin_s64_pf1_fh(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b8_quad_s64_pf0_fh(sh, a, pa); else exec_p0_b8_lin_s64_pf0_fh(sh, a, pa); }
        } else if (is_sec64 && hfn == GNO_GT_HASH_MURMUR3) {
            sh->asid_hash_fastpath[a]++;
            if (do_pf) { if (p0_quad) exec_p0_b8_quad_s64_pf1_m3(sh, a, pa, tx_gate); else exec_p0_b8_lin_s64_pf1_m3(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b8_quad_s64_pf0_m3(sh, a, pa); else exec_p0_b8_lin_s64_pf0_m3(sh, a, pa); }
        } else {
            sh->asid_hash_fallback[a]++;
            exec_p0_b8_gen(sh, a, pa, tx_gate, (int)p0_quad, do_pf);
        }
    } else {
        if (is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH) {
            sh->asid_hash_fastpath[a]++;
            if (do_pf) { if (p0_quad) exec_p0_b4_quad_s64_pf1_fh(sh, a, pa, tx_gate); else exec_p0_b4_lin_s64_pf1_fh(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b4_quad_s64_pf0_fh(sh, a, pa); else exec_p0_b4_lin_s64_pf0_fh(sh, a, pa); }
        } else if (is_sec64 && hfn == GNO_GT_HASH_MURMUR3) {
            sh->asid_hash_fastpath[a]++;
            if (do_pf) { if (p0_quad) exec_p0_b4_quad_s64_pf1_m3(sh, a, pa, tx_gate); else exec_p0_b4_lin_s64_pf1_m3(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b4_quad_s64_pf0_m3(sh, a, pa); else exec_p0_b4_lin_s64_pf0_m3(sh, a, pa); }
        } else {
            sh->asid_hash_fallback[a]++;
            exec_p0_b4_gen(sh, a, pa, tx_gate, (int)p0_quad, do_pf);
        }
    }

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, pa64_total_unique_dirty(pa), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_overflows_sum, pa->bucket_overflows - ovf_before, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    uint32_t c0 = 6u + 2u * (a - 1u);
    dag_enqueue_v64(sh, a);
    dag_enqueue_v64(sh, c0);
    dag_enqueue_v64(sh, c0 + 1u);
}

static inline __attribute__((always_inline)) void exec_phase1_tx_loop_impl(
    V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *parent_pa, uint32_t tx_gate_pages,
    const int is_quad, const int parent_quad, const int is_sec64, const int is_b8, const int parent_b8, const int do_pf, const int hfn_c
) {
    const V64Workload *w = sh->w;
    const V64Op * restrict ops = w->p1_ops[a];
    const uint8_t * restrict perms = w->page_perms;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_GT_NUM_CKPTS;
    if (epoch_len < GNO_GT_TX_BATCH) epoch_len = GNO_GT_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;
    const uint32_t b_mask = pa->bucket_mask;
    const uint32_t b_shift = pa->bucket_shift;
    const uint32_t hfn = pa->hfn;
    const uint32_t pf_dist = sh->cfg.prefetch_dist;

    VecUndo64 undo[GNO_GT_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, slot_undos = 0, exec_rvec = 0, pf_tx_byp = 0, df_batches = 0;
    uint64_t rx_k[8] __attribute__((aligned(64)));
    uint64_t rx_v[8] __attribute__((aligned(64)));
    uint32_t rx_n = 0u;
    uint64_t a_hi = (uint64_t)a << 32;
    double t_ckpt = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_GT_TX_BATCH, tx++) {
        uint32_t end = base + GNO_GT_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen;
        if (do_pf && pa->dense_cnt == 0u && pa->active_pages >= tx_gate_pages) {
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, pf_dist, b_mask, b_shift, hfn,
                pa, parent_pa, undo, rx_k, rx_v, &rx_n, &read_xor, &exec_rvec, &faults, &df_batches,
                is_quad, parent_quad, is_sec64, is_b8, parent_b8, 1, hfn_c);
        } else {
            if (do_pf) pf_tx_byp++;
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, 0u, b_mask, b_shift, hfn,
                pa, parent_pa, undo, rx_k, rx_v, &rx_n, &read_xor, &exec_rvec, &faults, &df_batches,
                is_quad, parent_quad, is_sec64, is_b8, parent_b8, 0, hfn_c);
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint64_t rv = undo[u].existed
                    ? undo[u].old_val
                    : pa64_read_with_parent_impl(w, NULL, parent_pa, rk, fgran, hfn, is_quad, parent_quad, is_sec64, is_b8, parent_b8, hfn_c, 0);
                uint16_t di = pa->dense_slot[pg];
                if (di != 0u) {
                    pa->dense_pool[di - 1u].vals[off] = rv;
                } else {
                    uint32_t s = undo[u].slot;
                    if (is_b8) pa->slab->b8[s >> 3u].val[s & 7u] = rv;
                    else       pa->slab->b4[s >> 2u].val[s & 3u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_GT_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            vec_ckpt_emit(sh->chains[a], pa, sh->cfg.rho_thresh_pct);
            t_ckpt += (now_us() - tc0);
            ckpts_done++; next_ckpt += epoch_len;
        }
    }

    for (uint32_t t = 0u; t < rx_n; t++) read_xor ^= mix64(rx_k[t]) ^ rx_v[t];
    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_exec_read_vec[a] += exec_rvec;
    sh->asid_pf_tx_bypassed[a] += pf_tx_byp;
    sh->asid_dense_free_tx_batches[a] += df_batches;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_ckpt_us[a] += t_ckpt;
}

#define DEFINE_P1_S64(suf, HFN_C) \
static __attribute__((noinline)) void exec_p1_b4_ll_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 0, 0, 1, 0, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b4_ql_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 0, 1, 0, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b4_qq_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 1, 1, 0, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b4_ll_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 0, 0, 1, 0, 0, 1, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b4_ql_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 0, 1, 0, 0, 1, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b4_qq_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 1, 1, 0, 0, 1, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p4_ll_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 0, 0, 1, 1, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p4_ql_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 0, 1, 1, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p4_qq_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 1, 1, 1, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p4_ll_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 0, 0, 1, 1, 0, 1, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p4_ql_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 0, 1, 1, 0, 1, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p4_qq_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 1, 1, 1, 0, 1, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p8_ll_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 0, 0, 1, 1, 1, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p8_ql_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 0, 1, 1, 1, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p8_qq_s64_pf0_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 1, 1, 1, 1, 0, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p8_ll_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 0, 0, 1, 1, 1, 1, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p8_ql_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 0, 1, 1, 1, 1, (HFN_C)); } \
static __attribute__((noinline)) void exec_p1_b8_p8_qq_s64_pf1_##suf(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 1, 1, 1, 1, 1, (HFN_C)); }

DEFINE_P1_S64(fh, (int)GNO_GT_HASH_FIB_HIGH)
DEFINE_P1_S64(m3, (int)GNO_GT_HASH_MURMUR3)

static __attribute__((noinline)) void exec_p1_b4_gen(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p, uint32_t g, int q, int pq, int pb8, int dp) {
    if (dp) {
        if (!q) exec_phase1_tx_loop_impl(sh, a, pa, p, g, 0, 0, 0, 0, pb8, 1, -1);
        else if (!pq) exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 0, 0, 0, pb8, 1, -1);
        else exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 1, 0, 0, pb8, 1, -1);
    } else {
        if (!q) exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 0, 0, 0, 0, pb8, 0, -1);
        else if (!pq) exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 0, 0, 0, pb8, 0, -1);
        else exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 1, 0, 0, pb8, 0, -1);
    }
}
static __attribute__((noinline)) void exec_p1_b8_gen(V64Shared *sh, uint32_t a, PackedArena64 *pa, const PackedArena64 *p, uint32_t g, int q, int pq, int pb8, int dp) {
    if (dp) {
        if (!q) exec_phase1_tx_loop_impl(sh, a, pa, p, g, 0, 0, 0, 1, pb8, 1, -1);
        else if (!pq) exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 0, 0, 1, pb8, 1, -1);
        else exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 1, 0, 1, pb8, 1, -1);
    } else {
        if (!q) exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 0, 0, 0, 1, pb8, 0, -1);
        else if (!pq) exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 0, 0, 1, pb8, 0, -1);
        else exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 1, 0, 1, pb8, 0, -1);
    }
}


static inline __attribute__((always_inline)) uint64_t ipc_consume_sector64_impl(
    const V64Workload *w, const PackedArena64 *spa, uint64_t key_hi,
    uint32_t base_key, uint32_t shfn,
    uint64_t *ipc_chunks_skipped, uint64_t *vec_blocks,
    const int sb8, const int sq, const int hfn_c
) {
    const uint32_t pg  = base_key >> 9;
    const uint32_t off = base_key & 511u;
    const uint64_t *rp = w->root_pages[pg];
    const uint32_t sbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 3)) & 0xFFULL);
    if (sbm == 0u) {
        *ipc_chunks_skipped += 8ULL;
        *vec_blocks += 8ULL;
        return xor_slice64_vec8(key_hi, base_key, &rp[off]);
    }
    uint64_t acc = 0ULL;
    for (uint32_t c = 0u; c < 8u; c++) {
        const uint32_t coff  = off + (c << 3);
        const uint32_t cbase = base_key + (c << 3);
        if (!(sbm & (1u << c))) {
            (*ipc_chunks_skipped)++;
            acc ^= xor_sector8_vec8(key_hi, cbase, &rp[coff]);
        } else {
            uint64_t vbuf[8] __attribute__((aligned(64)));
            for (uint32_t j = 0u; j < 8u; j++) {
                uint64_t v = 0ULL;
                if (!pa64_sparse_probe_impl(spa, cbase + j, &v, shfn, sq, sb8, hfn_c)) v = rp[coff + j];
                vbuf[j] = v;
            }
            acc ^= xor_sector8_vec8(key_hi, cbase, vbuf);
        }
        (*vec_blocks)++;
    }
    return acc;
}

static inline __attribute__((always_inline)) uint64_t ipc_consume_line128_impl(
    const V64Workload *w, const PackedArena64 *spa, uint64_t key_hi,
    uint32_t base_key, uint32_t shfn,
    uint64_t *ipc_chunks_skipped, uint64_t *vec_blocks,
    const int sb8, const int sq, const int hfn_c
) {
    const uint32_t pg  = base_key >> 9;
    const uint32_t off = base_key & 511u;
    const uint64_t *rp = w->root_pages[pg];
    const uint32_t lbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 4)) & 0xFULL);
    if (lbm == 0u) {
        *ipc_chunks_skipped += 4ULL;
        *vec_blocks += 8ULL;
        return xor_slice64_vec8(key_hi, base_key, &rp[off]);
    }
    uint64_t acc = 0ULL;
    for (uint32_t c = 0u; c < 4u; c++) {
        const uint32_t coff  = off + (c << 4);
        const uint32_t cbase = base_key + (c << 4);
        if (!(lbm & (1u << c))) {
            (*ipc_chunks_skipped)++;
            acc ^= xor_sector8_vec8(key_hi, cbase, &rp[coff]);
            acc ^= xor_sector8_vec8(key_hi, cbase + 8u, &rp[coff + 8u]);
        } else {
            uint64_t vbuf[16] __attribute__((aligned(64)));
            for (uint32_t j = 0u; j < 16u; j++) {
                uint64_t v = 0ULL;
                if (!pa64_sparse_probe_impl(spa, cbase + j, &v, shfn, sq, sb8, hfn_c)) v = rp[coff + j];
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
    const V64Shared *sh, uint32_t a,
    uint64_t *out_ipc_xor, uint64_t *out_cap_faults,
    uint64_t *out_chunks_skipped, uint64_t *out_vec_blocks,
    uint64_t *out_fastpath_slices,
    const int fgran_c, const int sb8, const int sq, const int hfn_c
) {
    const V64Workload *w = sh->w;
    uint64_t ipc_xor = 0, cap_faults = 0, skips = 0, vblks = 0, fp_slices = 0;
    for (const VecRingSeg64 *seg = sh->rings[a].head; seg; seg = seg->next) {
        for (uint32_t m = 0; m < seg->count; m++) {
            const GnoGtIpcDesc *d = &seg->descs[m];
            const GnoGtCapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
            if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_GT_CAP_R)) {
                cap_faults++;
                continue;
            }
            const PackedArena64 *spa = sh->gen1_pa[d->sender_asid];
            const uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
            const uint32_t pg  = d->base_key >> 9;
            const uint32_t off = d->base_key & 511u;
            const uint32_t shfn = spa->hfn;
            const int eff_sb8 = (sb8 >= 0) ? sb8 : ((spa->bucket_mode == GNO_GT_MODE_GT_B8) ? 1 : 0);
            const int eff_sq  = (sq >= 0) ? sq : (spa->use_quad ? 1 : 0);
            const uint16_t sdi = (spa->dense_cnt != 0u) ? spa->dense_slot[pg] : 0u;
            uint64_t acc;
            if (__builtin_expect(sdi != 0u, 0)) {
                acc = xor_slice64_vec8(key_hi, d->base_key, &spa->dense_pool[sdi - 1u].vals[off]);
                vblks += 8ULL;
                if (hfn_c >= 0 && fgran_c == (int)GNO_GT_FILTER_SECTOR64) fp_slices++;
            } else if (fgran_c == (int)GNO_GT_FILTER_SECTOR64 || (fgran_c < 0 && sh->filter_gran == GNO_GT_FILTER_SECTOR64)) {
                acc = ipc_consume_sector64_impl(w, spa, key_hi, d->base_key, shfn, &skips, &vblks, eff_sb8, eff_sq, hfn_c);
                if (hfn_c >= 0 && fgran_c == (int)GNO_GT_FILTER_SECTOR64) fp_slices++;
            } else if (fgran_c == (int)GNO_GT_FILTER_LINE128 || (fgran_c < 0 && sh->filter_gran == GNO_GT_FILTER_LINE128)) {
                acc = ipc_consume_line128_impl(w, spa, key_hi, d->base_key, shfn, &skips, &vblks, eff_sb8, eff_sq, hfn_c);
            } else {
                const uint64_t *rp = w->root_pages[pg];
                if (!(spa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                    acc = xor_slice64_vec8(key_hi, d->base_key, &rp[off]);
                } else {
                    uint64_t vbuf[GNO_GT_SLICE_WORDS] __attribute__((aligned(64)));
                    for (uint32_t j = 0u; j < GNO_GT_SLICE_WORDS; j++) {
                        uint64_t v = 0ULL;
                        if (!pa64_sparse_probe_impl(spa, d->base_key + j, &v, shfn, eff_sq, eff_sb8, hfn_c)) v = rp[off + j];
                        vbuf[j] = v;
                    }
                    acc = xor_slice64_vec8(key_hi, d->base_key, vbuf);
                }
                vblks += 8ULL;
            }
            ipc_xor ^= acc;
        }
    }
    *out_ipc_xor ^= ipc_xor;
    *out_cap_faults += cap_faults;
    *out_chunks_skipped += skips;
    *out_vec_blocks += vblks;
    *out_fastpath_slices += fp_slices;
}

#define DEFINE_IPC_S64(suf, HFN_C) \
static __attribute__((noinline)) void ipc_ring_s64_b4_l_##suf(const V64Shared *sh, uint32_t a, uint64_t *ix, uint64_t *cf, uint64_t *sk, uint64_t *vb, uint64_t *fp) { ipc_consume_ring_impl(sh, a, ix, cf, sk, vb, fp, (int)GNO_GT_FILTER_SECTOR64, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void ipc_ring_s64_b4_q_##suf(const V64Shared *sh, uint32_t a, uint64_t *ix, uint64_t *cf, uint64_t *sk, uint64_t *vb, uint64_t *fp) { ipc_consume_ring_impl(sh, a, ix, cf, sk, vb, fp, (int)GNO_GT_FILTER_SECTOR64, 0, 1, (HFN_C)); } \
static __attribute__((noinline)) void ipc_ring_s64_b8_l_##suf(const V64Shared *sh, uint32_t a, uint64_t *ix, uint64_t *cf, uint64_t *sk, uint64_t *vb, uint64_t *fp) { ipc_consume_ring_impl(sh, a, ix, cf, sk, vb, fp, (int)GNO_GT_FILTER_SECTOR64, 1, 0, (HFN_C)); } \
static __attribute__((noinline)) void ipc_ring_s64_b8_q_##suf(const V64Shared *sh, uint32_t a, uint64_t *ix, uint64_t *cf, uint64_t *sk, uint64_t *vb, uint64_t *fp) { ipc_consume_ring_impl(sh, a, ix, cf, sk, vb, fp, (int)GNO_GT_FILTER_SECTOR64, 1, 1, (HFN_C)); }

DEFINE_IPC_S64(fh, (int)GNO_GT_HASH_FIB_HIGH)
DEFINE_IPC_S64(m3, (int)GNO_GT_HASH_MURMUR3)

static __attribute__((noinline)) void ipc_ring_gen(const V64Shared *sh, uint32_t a, uint64_t *ix, uint64_t *cf, uint64_t *sk, uint64_t *vb, uint64_t *fp) {
    ipc_consume_ring_impl(sh, a, ix, cf, sk, vb, fp, -1, -1, -1, -1);
}

static void exec_phase1_v64(V64Shared *sh, uint32_t a, PackedArena64 *pa) {
    const V64Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    int gate_fired = 0;
    uint32_t bmode = resolve_bmode_v64(sh, 0, &gate_fired);
    int is_b8 = (bmode == GNO_GT_MODE_GT_B8);
    if (gate_fired) {
        sh->asid_adaptive_b8[a]++;
        sh->asid_b8_gate_triggered[a]++;
    }
    uint32_t parent_idx = (a >= GNO_GT_GEN1_END) ? (1u + (a - GNO_GT_GEN1_END) / 2u) : a;
    const PackedArena64 *parent_pa = sh->gen1_pa[parent_idx];
    int p_quad = parent_pa->use_quad ? 1 : 0;
    int p_b8 = (parent_pa->bucket_mode == GNO_GT_MODE_GT_B8) ? 1 : 0;
    uint32_t hfn = sh->cfg.hash_fn;

    uint64_t ipc_xor = 0, cap_faults = 0, ipc_chunks_skipped = 0, vec_blocks = 0, ipc_fp_slices = 0;
    double t_ipc = 0.0;

    if (a >= GNO_GT_GEN1_END) {
        double ti0 = now_us();
        if (fgran == GNO_GT_FILTER_SECTOR64 && hfn == GNO_GT_HASH_FIB_HIGH) {
            if (p_b8) {
                if (p_quad) ipc_ring_s64_b8_q_fh(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices);
                else        ipc_ring_s64_b8_l_fh(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices);
            } else {
                if (p_quad) ipc_ring_s64_b4_q_fh(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices);
                else        ipc_ring_s64_b4_l_fh(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices);
            }
        } else if (fgran == GNO_GT_FILTER_SECTOR64 && hfn == GNO_GT_HASH_MURMUR3) {
            if (p_b8) {
                if (p_quad) ipc_ring_s64_b8_q_m3(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices);
                else        ipc_ring_s64_b8_l_m3(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices);
            } else {
                if (p_quad) ipc_ring_s64_b4_q_m3(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices);
                else        ipc_ring_s64_b4_l_m3(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices);
            }
        } else {
            ipc_ring_gen(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices);
        }
        t_ipc = now_us() - ti0;
    }

    uint32_t expected = predict_recs_v64(sh, a);
    uint32_t safe_exp = expected * 2u;
    uint32_t cap_writes = (w->p1_len[a] * 60u) / 100u + 64u;
    if (safe_exp > cap_writes) safe_exp = cap_writes;
    uint32_t use_quad = resolve_quad_v64(sh);
    if (sh->cfg.probe_step_mode == GNO_GT_PROBE_ADAPTIVE && use_quad) {
        sh->asid_adaptive_quad[a]++;
    }
    pa64_reset(pa, sh->cfg.hash_fn, safe_exp, sh->cfg.promote_thresh, sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad, bmode);

    uint32_t tx_gate = 0u;
    int do_pf = resolve_pf_v64(sh, &tx_gate);
    if (do_pf) sh->asid_pf_gate_enabled[a]++;
    else       sh->asid_pf_gate_bypassed[a]++;

    int is_sec64 = (fgran == GNO_GT_FILTER_SECTOR64);
    if (is_b8) {
        if (is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH) {
            sh->asid_hash_fastpath[a]++;
            if (!p_b8) {
                if (do_pf) {
                    if (!use_quad) exec_p1_b8_p4_ll_s64_pf1_fh(sh, a, pa, parent_pa, tx_gate);
                    else if (!p_quad) exec_p1_b8_p4_ql_s64_pf1_fh(sh, a, pa, parent_pa, tx_gate);
                    else exec_p1_b8_p4_qq_s64_pf1_fh(sh, a, pa, parent_pa, tx_gate);
                } else {
                    if (!use_quad) exec_p1_b8_p4_ll_s64_pf0_fh(sh, a, pa, parent_pa);
                    else if (!p_quad) exec_p1_b8_p4_ql_s64_pf0_fh(sh, a, pa, parent_pa);
                    else exec_p1_b8_p4_qq_s64_pf0_fh(sh, a, pa, parent_pa);
                }
            } else {
                if (do_pf) {
                    if (!use_quad) exec_p1_b8_p8_ll_s64_pf1_fh(sh, a, pa, parent_pa, tx_gate);
                    else if (!p_quad) exec_p1_b8_p8_ql_s64_pf1_fh(sh, a, pa, parent_pa, tx_gate);
                    else exec_p1_b8_p8_qq_s64_pf1_fh(sh, a, pa, parent_pa, tx_gate);
                } else {
                    if (!use_quad) exec_p1_b8_p8_ll_s64_pf0_fh(sh, a, pa, parent_pa);
                    else if (!p_quad) exec_p1_b8_p8_ql_s64_pf0_fh(sh, a, pa, parent_pa);
                    else exec_p1_b8_p8_qq_s64_pf0_fh(sh, a, pa, parent_pa);
                }
            }
        } else if (is_sec64 && hfn == GNO_GT_HASH_MURMUR3) {
            sh->asid_hash_fastpath[a]++;
            if (!p_b8) {
                if (do_pf) {
                    if (!use_quad) exec_p1_b8_p4_ll_s64_pf1_m3(sh, a, pa, parent_pa, tx_gate);
                    else if (!p_quad) exec_p1_b8_p4_ql_s64_pf1_m3(sh, a, pa, parent_pa, tx_gate);
                    else exec_p1_b8_p4_qq_s64_pf1_m3(sh, a, pa, parent_pa, tx_gate);
                } else {
                    if (!use_quad) exec_p1_b8_p4_ll_s64_pf0_m3(sh, a, pa, parent_pa);
                    else if (!p_quad) exec_p1_b8_p4_ql_s64_pf0_m3(sh, a, pa, parent_pa);
                    else exec_p1_b8_p4_qq_s64_pf0_m3(sh, a, pa, parent_pa);
                }
            } else {
                if (do_pf) {
                    if (!use_quad) exec_p1_b8_p8_ll_s64_pf1_m3(sh, a, pa, parent_pa, tx_gate);
                    else if (!p_quad) exec_p1_b8_p8_ql_s64_pf1_m3(sh, a, pa, parent_pa, tx_gate);
                    else exec_p1_b8_p8_qq_s64_pf1_m3(sh, a, pa, parent_pa, tx_gate);
                } else {
                    if (!use_quad) exec_p1_b8_p8_ll_s64_pf0_m3(sh, a, pa, parent_pa);
                    else if (!p_quad) exec_p1_b8_p8_ql_s64_pf0_m3(sh, a, pa, parent_pa);
                    else exec_p1_b8_p8_qq_s64_pf0_m3(sh, a, pa, parent_pa);
                }
            }
        } else {
            sh->asid_hash_fallback[a]++;
            exec_p1_b8_gen(sh, a, pa, parent_pa, tx_gate, (int)use_quad, p_quad, p_b8, do_pf);
        }
    } else {
        if (is_sec64 && !p_b8 && hfn == GNO_GT_HASH_FIB_HIGH) {
            sh->asid_hash_fastpath[a]++;
            if (do_pf) {
                if (!use_quad) exec_p1_b4_ll_s64_pf1_fh(sh, a, pa, parent_pa, tx_gate);
                else if (!p_quad) exec_p1_b4_ql_s64_pf1_fh(sh, a, pa, parent_pa, tx_gate);
                else exec_p1_b4_qq_s64_pf1_fh(sh, a, pa, parent_pa, tx_gate);
            } else {
                if (!use_quad) exec_p1_b4_ll_s64_pf0_fh(sh, a, pa, parent_pa);
                else if (!p_quad) exec_p1_b4_ql_s64_pf0_fh(sh, a, pa, parent_pa);
                else exec_p1_b4_qq_s64_pf0_fh(sh, a, pa, parent_pa);
            }
        } else if (is_sec64 && !p_b8 && hfn == GNO_GT_HASH_MURMUR3) {
            sh->asid_hash_fastpath[a]++;
            if (do_pf) {
                if (!use_quad) exec_p1_b4_ll_s64_pf1_m3(sh, a, pa, parent_pa, tx_gate);
                else if (!p_quad) exec_p1_b4_ql_s64_pf1_m3(sh, a, pa, parent_pa, tx_gate);
                else exec_p1_b4_qq_s64_pf1_m3(sh, a, pa, parent_pa, tx_gate);
            } else {
                if (!use_quad) exec_p1_b4_ll_s64_pf0_m3(sh, a, pa, parent_pa);
                else if (!p_quad) exec_p1_b4_ql_s64_pf0_m3(sh, a, pa, parent_pa);
                else exec_p1_b4_qq_s64_pf0_m3(sh, a, pa, parent_pa);
            }
        } else {
            sh->asid_hash_fallback[a]++;
            exec_p1_b4_gen(sh, a, pa, parent_pa, tx_gate, (int)use_quad, p_quad, p_b8, do_pf);
        }
    }

    sh->asid_ipc_xor[a] ^= ipc_xor;
    sh->asid_cap_faults[a] += cap_faults;
    sh->asid_filter_ipc_skips[a] += ipc_chunks_skipped;
    sh->asid_vec_blocks[a] += vec_blocks;
    sh->asid_ipc_fastpath_slices[a] += ipc_fp_slices;
    sh->asid_ipc_us[a] += t_ipc;
}

static void exec_dag_loop_v64(V64Shared *sh, PackedArena64 *pa) {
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
            if (task & 0x100u) exec_phase0_v64(sh, task & 0xFFu);
            else exec_phase1_v64(sh, task, pa);
            atomic_fetch_add_explicit(&sh->dag_done, 1u, memory_order_release);
        }
    }
}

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

static inline __attribute__((always_inline)) void recover_asid_body_impl(
    V64Shared *sh, uint32_t a, PackedArena64 *arena, const PackedArena64 *parent_pa, int do_pf,
    const int is_quad, const int parent_quad, const int is_sec64, const int is_b8, const int parent_b8, const int hfn_c
) {
    const V64Workload *w = sh->w;
    const CkptSlab64 *ch = sh->chains[a];
    uint32_t fgran = sh->filter_gran;
    const uint32_t hfn = arena->hfn;
    const uint32_t phfn = parent_pa->hfn;
    const uint32_t b_mask = arena->bucket_mask;
    const uint32_t b_shift = arena->bucket_shift;
    const uint32_t pf_d = sh->cfg.prefetch_dist;
    uint64_t promoted = 0, pass0_skipped = 0, rec_probes_skipped = 0, vec_blocks = 0, rec_pf_b = 0;

    int can_promote = (sh->cfg.pre_promote_rec && sh->cfg.promote_thresh < 512u &&
                       should_promote_v64(ch->max_pg_dirty_hint, ch->total_recs, ch->active_pages_hint,
                                          sh->cfg.promote_thresh, sh->cfg.skew_mult));

    if (!can_promote) {
        pass0_skipped = 1ULL;
    } else {
        uint16_t pg_cnt[GNO_GT_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_GT_NUM_PAGES];
        uint32_t touched_cnt = 0;
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const VecCkptRec64 *recs = ch->buf + ch->seg_off[s];
            uint32_t len = ch->seg_len[s];
            for (uint32_t i = 0; i < len; i++) {
                uint32_t pg = recs[i].raw_key >> 9;
                if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                pg_cnt[pg]++;
            }
        }
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (should_promote_v64(pg_cnt[pg], ch->total_recs, touched_cnt, sh->cfg.promote_thresh, sh->cfg.skew_mult) &&
                arena->dense_cnt < GNO_GT_MAX_DENSE_POOL) {
                uint32_t idx = arena->dense_cnt;
                DensePage64 *dp = &arena->dense_pool[idx];
                pa64_copy_parent_page(dp->vals, pg, w, parent_pa);
                arena->dense_slot[pg] = (uint16_t)(idx + 1u);
                arena->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
                arena->dense_list[arena->dense_cnt++] = (uint16_t)pg;
                promoted++;
            }
        }
    }

    if (arena->dense_cnt == 0u) {
        if (do_pf && ch->total_recs >= GNO_GT_REC_PF_MIN_RECS) {
            rec_pf_b++;
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const VecCkptRec64 *recs = ch->buf + ch->seg_off[s];
                uint32_t len = ch->seg_len[s];
                uint32_t pf_lim = (len > pf_d) ? (len - pf_d) : 0u;
                for (uint32_t i = 0; i < len; i++) {
                    if (i < pf_lim) {
                        uint32_t prk = recs[i + pf_d].raw_key;
                        if (is_b8) {
                            const uint8_t *p0 = (const uint8_t *)&arena->slab->b8[hash_bucket_v64_c(prk, b_mask, b_shift, hfn, 3u, hfn_c)];
                            __builtin_prefetch(p0, 1, 2);
                            __builtin_prefetch(p0 + 64u, 1, 2);
                        } else {
                            __builtin_prefetch(&arena->slab->b4[hash_bucket_v64_c(prk, b_mask, b_shift, hfn, 2u, hfn_c)], 1, 2);
                        }
                    }
                    pa64_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, is_b8, hfn_c);
                }
            }
        } else {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const VecCkptRec64 *recs = ch->buf + ch->seg_off[s];
                uint32_t len = ch->seg_len[s];
                for (uint32_t i = 0; i < len; i++) {
                    pa64_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, is_b8, hfn_c);
                }
            }
        }
    } else {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const VecCkptRec64 *recs = ch->buf + ch->seg_off[s];
            uint32_t len = ch->seg_len[s];
            for (uint32_t i = 0; i < len; i++) {
                uint32_t rk = recs[i].raw_key;
                uint16_t di = arena->dense_slot[rk >> 9];
                if (di != 0u) arena->dense_pool[di - 1u].vals[rk & 511u] = recs[i].val;
                else pa64_rec_put_impl(arena, rk, recs[i].val, fgran, hfn, is_quad, is_sec64, is_b8, hfn_c);
            }
        }
    }

    uint64_t rxor = 0;
    uint64_t kbuf[8], vbuf[8];
    uint32_t bcnt = 0;
    uint64_t a_hi = (uint64_t)a << 32;
    uint32_t shift = (is_sec64 || fgran == GNO_GT_FILTER_SECTOR64) ? 3u : 4u;

    for (uint32_t blk = 0; blk < (GNO_GT_NUM_PAGES / 64u); blk++) {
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
                const uint64_t *rp0 = w->root_pages[p0];
                const uint64_t *rp1 = w->root_pages[p1];
                uint32_t o00 = (p0 * 37u + 0u * 113u + a * 17u) & 511u;
                uint32_t o01 = (p0 * 37u + 1u * 113u + a * 17u) & 511u;
                uint32_t o02 = (p0 * 37u + 2u * 113u + a * 17u) & 511u;
                uint32_t o03 = (p0 * 37u + 3u * 113u + a * 17u) & 511u;
                uint32_t o10 = (p1 * 37u + 0u * 113u + a * 17u) & 511u;
                uint32_t o11 = (p1 * 37u + 1u * 113u + a * 17u) & 511u;
                uint32_t o12 = (p1 * 37u + 2u * 113u + a * 17u) & 511u;
                uint32_t o13 = (p1 * 37u + 3u * 113u + a * 17u) & 511u;
                uint64_t ks[8] = {
                    a_hi | ((uint64_t)p0 << 9) | o00, a_hi | ((uint64_t)p0 << 9) | o01,
                    a_hi | ((uint64_t)p0 << 9) | o02, a_hi | ((uint64_t)p0 << 9) | o03,
                    a_hi | ((uint64_t)p1 << 9) | o10, a_hi | ((uint64_t)p1 << 9) | o11,
                    a_hi | ((uint64_t)p1 << 9) | o12, a_hi | ((uint64_t)p1 << 9) | o13
                };
                uint64_t vs[8] = {
                    rp0[o00], rp0[o01], rp0[o02], rp0[o03],
                    rp1[o10], rp1[o11], rp1[o12], rp1[o13]
                };
                flush_rec_vec8(ks, vs, &rxor, &vec_blocks);
            }
            continue;
        }
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t p = base_p + k;
            uint64_t bit = 1ULL << k;
            uint32_t o0 = (p * 37u + 0u * 113u + a * 17u) & 511u;
            uint32_t o1 = (p * 37u + 1u * 113u + a * 17u) & 511u;
            uint32_t o2 = (p * 37u + 2u * 113u + a * 17u) & 511u;
            uint32_t o3 = (p * 37u + 3u * 113u + a * 17u) & 511u;
            uint64_t p_hi = a_hi | ((uint64_t)p << 9);
            if (!(any_bm & bit)) {
                const uint64_t *rp = w->root_pages[p];
                kbuf[bcnt] = p_hi | o0; vbuf[bcnt] = rp[o0]; bcnt++;
                kbuf[bcnt] = p_hi | o1; vbuf[bcnt] = rp[o1]; bcnt++;
                kbuf[bcnt] = p_hi | o2; vbuf[bcnt] = rp[o2]; bcnt++;
                kbuf[bcnt] = p_hi | o3; vbuf[bcnt] = rp[o3]; bcnt++;
            } else if (a_dbm & bit) {
                const uint64_t *dpv = arena->dense_pool[arena->dense_slot[p] - 1u].vals;
                kbuf[bcnt] = p_hi | o0; vbuf[bcnt] = dpv[o0]; bcnt++;
                kbuf[bcnt] = p_hi | o1; vbuf[bcnt] = dpv[o1]; bcnt++;
                kbuf[bcnt] = p_hi | o2; vbuf[bcnt] = dpv[o2]; bcnt++;
                kbuf[bcnt] = p_hi | o3; vbuf[bcnt] = dpv[o3]; bcnt++;
            } else {
                uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_GT_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                int p_is_dense = (p_dbm & bit) ? 1 : 0;
                uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_GT_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->dense_slot[p] - 1u].vals : w->root_pages[p];
                uint32_t offs[4] = {o0, o1, o2, o3};
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = offs[s];
                    uint32_t rk = (p << 9) | off;
                    uint64_t sbit = 1ULL << (off >> shift);
                    uint64_t v = 0;
                    int found = 0;
                    if (asbm & sbit) {
                        found = pa64_sparse_probe_impl(arena, rk, &v, hfn, is_quad, is_b8, hfn_c);
                    } else if (a_sbm & bit) {
                        rec_probes_skipped++;
                    }
                    if (!found) {
                        if (p_is_dense) {
                            v = base_ptr[off];
                        } else if (psbm & sbit) {
                            if (!pa64_sparse_probe_impl(parent_pa, rk, &v, phfn, parent_quad, parent_b8, hfn_c)) v = base_ptr[off];
                        } else {
                            if (p_sbm & bit) rec_probes_skipped++;
                            v = base_ptr[off];
                        }
                    }
                    kbuf[bcnt] = p_hi | off; vbuf[bcnt] = v; bcnt++;
                }
            }
            if (bcnt == 8u) {
                flush_rec_vec8(kbuf, vbuf, &rxor, &vec_blocks);
                bcnt = 0u;
            }
        }
    }
    for (uint32_t i = 0; i < bcnt; i++) rxor ^= mix64(kbuf[i]) ^ vbuf[i];

    sh->asid_rec_xor[a] = rxor;
    sh->asid_rec_promoted[a] = promoted;
    sh->asid_pass0_skips[a] = pass0_skipped;
    sh->asid_filter_rec_skips[a] = rec_probes_skipped;
    sh->asid_vec_blocks[a] += vec_blocks;
    sh->asid_rec_pf_batches[a] += rec_pf_b;
}

#define DEFINE_REC_S64(suf, HFN_C) \
static __attribute__((noinline)) void rec_b4_ll_s64_##suf(V64Shared *sh, uint32_t a, PackedArena64 *ar, const PackedArena64 *p, int dp) { recover_asid_body_impl(sh, a, ar, p, dp, 0, 0, 1, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void rec_b4_ql_s64_##suf(V64Shared *sh, uint32_t a, PackedArena64 *ar, const PackedArena64 *p, int dp) { recover_asid_body_impl(sh, a, ar, p, dp, 1, 0, 1, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void rec_b4_qq_s64_##suf(V64Shared *sh, uint32_t a, PackedArena64 *ar, const PackedArena64 *p, int dp) { recover_asid_body_impl(sh, a, ar, p, dp, 1, 1, 1, 0, 0, (HFN_C)); } \
static __attribute__((noinline)) void rec_b8_p4_ll_s64_##suf(V64Shared *sh, uint32_t a, PackedArena64 *ar, const PackedArena64 *p, int dp) { recover_asid_body_impl(sh, a, ar, p, dp, 0, 0, 1, 1, 0, (HFN_C)); } \
static __attribute__((noinline)) void rec_b8_p4_ql_s64_##suf(V64Shared *sh, uint32_t a, PackedArena64 *ar, const PackedArena64 *p, int dp) { recover_asid_body_impl(sh, a, ar, p, dp, 1, 0, 1, 1, 0, (HFN_C)); } \
static __attribute__((noinline)) void rec_b8_p4_qq_s64_##suf(V64Shared *sh, uint32_t a, PackedArena64 *ar, const PackedArena64 *p, int dp) { recover_asid_body_impl(sh, a, ar, p, dp, 1, 1, 1, 1, 0, (HFN_C)); } \
static __attribute__((noinline)) void rec_b8_p8_ll_s64_##suf(V64Shared *sh, uint32_t a, PackedArena64 *ar, const PackedArena64 *p, int dp) { recover_asid_body_impl(sh, a, ar, p, dp, 0, 0, 1, 1, 1, (HFN_C)); } \
static __attribute__((noinline)) void rec_b8_p8_ql_s64_##suf(V64Shared *sh, uint32_t a, PackedArena64 *ar, const PackedArena64 *p, int dp) { recover_asid_body_impl(sh, a, ar, p, dp, 1, 0, 1, 1, 1, (HFN_C)); } \
static __attribute__((noinline)) void rec_b8_p8_qq_s64_##suf(V64Shared *sh, uint32_t a, PackedArena64 *ar, const PackedArena64 *p, int dp) { recover_asid_body_impl(sh, a, ar, p, dp, 1, 1, 1, 1, 1, (HFN_C)); }

DEFINE_REC_S64(fh, (int)GNO_GT_HASH_FIB_HIGH)
DEFINE_REC_S64(m3, (int)GNO_GT_HASH_MURMUR3)

static __attribute__((noinline)) void rec_b4_gen(V64Shared *sh, uint32_t a, PackedArena64 *ar, const PackedArena64 *p, int dp, int q, int pq, int pb8) {
    if (!q) recover_asid_body_impl(sh, a, ar, p, dp, 0, 0, 0, 0, pb8, -1);
    else if (!pq) recover_asid_body_impl(sh, a, ar, p, dp, 1, 0, 0, 0, pb8, -1);
    else recover_asid_body_impl(sh, a, ar, p, dp, 1, 1, 0, 0, pb8, -1);
}
static __attribute__((noinline)) void rec_b8_gen(V64Shared *sh, uint32_t a, PackedArena64 *ar, const PackedArena64 *p, int dp, int q, int pq, int pb8) {
    if (!q) recover_asid_body_impl(sh, a, ar, p, dp, 0, 0, 0, 1, pb8, -1);
    else if (!pq) recover_asid_body_impl(sh, a, ar, p, dp, 1, 0, 0, 1, pb8, -1);
    else recover_asid_body_impl(sh, a, ar, p, dp, 1, 1, 0, 1, pb8, -1);
}

static void recover_asid_v64(V64Shared *sh, uint32_t a, PackedArena64 *arena) {
    uint32_t parent_idx = (a >= GNO_GT_GEN1_END) ? (1u + (a - GNO_GT_GEN1_END) / 2u) : a;
    const PackedArena64 *parent_pa = sh->gen1_pa[parent_idx];
    uint32_t use_quad = resolve_quad_v64(sh);
    int gate_fired = 0;
    uint32_t bmode = resolve_bmode_v64(sh, 0, &gate_fired);
    if (sh->cfg.probe_step_mode == GNO_GT_PROBE_ADAPTIVE && use_quad) {
        sh->asid_adaptive_quad[a]++;
    }
    if (gate_fired) {
        sh->asid_adaptive_b8[a]++;
        sh->asid_b8_gate_triggered[a]++;
    }
    pa64_reset(arena, sh->cfg.hash_fn, sh->chains[a]->total_recs, sh->cfg.promote_thresh,
               sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad, bmode);

    uint32_t dummy_gate = 0u;
    int do_pf = resolve_pf_v64(sh, &dummy_gate);
    int is_sec64 = (sh->filter_gran == GNO_GT_FILTER_SECTOR64);
    int pq = parent_pa->use_quad ? 1 : 0;
    int pb8 = (parent_pa->bucket_mode == GNO_GT_MODE_GT_B8) ? 1 : 0;
    uint32_t hfn = sh->cfg.hash_fn;
    if (bmode == GNO_GT_MODE_GT_B8) {
        if (is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH) {
            sh->asid_hash_fastpath[a]++;
            if (!pb8) {
                if (!use_quad) rec_b8_p4_ll_s64_fh(sh, a, arena, parent_pa, do_pf);
                else if (!pq) rec_b8_p4_ql_s64_fh(sh, a, arena, parent_pa, do_pf);
                else rec_b8_p4_qq_s64_fh(sh, a, arena, parent_pa, do_pf);
            } else {
                if (!use_quad) rec_b8_p8_ll_s64_fh(sh, a, arena, parent_pa, do_pf);
                else if (!pq) rec_b8_p8_ql_s64_fh(sh, a, arena, parent_pa, do_pf);
                else rec_b8_p8_qq_s64_fh(sh, a, arena, parent_pa, do_pf);
            }
        } else if (is_sec64 && hfn == GNO_GT_HASH_MURMUR3) {
            sh->asid_hash_fastpath[a]++;
            if (!pb8) {
                if (!use_quad) rec_b8_p4_ll_s64_m3(sh, a, arena, parent_pa, do_pf);
                else if (!pq) rec_b8_p4_ql_s64_m3(sh, a, arena, parent_pa, do_pf);
                else rec_b8_p4_qq_s64_m3(sh, a, arena, parent_pa, do_pf);
            } else {
                if (!use_quad) rec_b8_p8_ll_s64_m3(sh, a, arena, parent_pa, do_pf);
                else if (!pq) rec_b8_p8_ql_s64_m3(sh, a, arena, parent_pa, do_pf);
                else rec_b8_p8_qq_s64_m3(sh, a, arena, parent_pa, do_pf);
            }
        } else {
            sh->asid_hash_fallback[a]++;
            rec_b8_gen(sh, a, arena, parent_pa, do_pf, (int)use_quad, pq, pb8);
        }
    } else {
        if (is_sec64 && !pb8 && hfn == GNO_GT_HASH_FIB_HIGH) {
            sh->asid_hash_fastpath[a]++;
            if (!use_quad) rec_b4_ll_s64_fh(sh, a, arena, parent_pa, do_pf);
            else if (!pq) rec_b4_ql_s64_fh(sh, a, arena, parent_pa, do_pf);
            else rec_b4_qq_s64_fh(sh, a, arena, parent_pa, do_pf);
        } else if (is_sec64 && !pb8 && hfn == GNO_GT_HASH_MURMUR3) {
            sh->asid_hash_fastpath[a]++;
            if (!use_quad) rec_b4_ll_s64_m3(sh, a, arena, parent_pa, do_pf);
            else if (!pq) rec_b4_ql_s64_m3(sh, a, arena, parent_pa, do_pf);
            else rec_b4_qq_s64_m3(sh, a, arena, parent_pa, do_pf);
        } else {
            sh->asid_hash_fallback[a]++;
            rec_b4_gen(sh, a, arena, parent_pa, do_pf, (int)use_quad, pq, pb8);
        }
    }
}

typedef struct {
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    pthread_t        threads[GNO_GT_MAX_WORKERS];
    PackedArena64    gen1_bank[GNO_GT_GEN1_END];
    PackedArena64    worker_arenas[GNO_GT_MAX_WORKERS];
    CkptSlab64       ckpt_slabs[GNO_GT_NUM_ASIDS];
    uint32_t         n_spawned;
    int              initialized;
    _Atomic int      shutdown;
    _Atomic uint64_t job_epoch;
    _Atomic uint32_t job_kind;
    _Atomic uint32_t active_workers;
    _Atomic uint32_t workers_done;
    V64Shared       *cur_sh;
} GnoGtPool;

static GnoGtPool g_pool64;
