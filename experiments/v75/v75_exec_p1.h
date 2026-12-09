#ifndef GNO_V75_EXEC_P1_H
#define GNO_V75_EXEC_P1_H


static inline __attribute__((always_inline)) void exec_phase1_tx_loop_impl(
    V75Shared *sh, uint32_t a, PackedArena75 *pa, const PackedArena75 *parent_pa, uint32_t tx_gate_pages,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int bmode_c, const int pbmode_c, const int do_pf, const int hfn_c,
    const int assume_parent_no_dense, const int cmpge_c, const int flat_c, const int dense_opt_c,
    const int dense_hot_c, const int dense_ptr_c, const int lazy_bm_c, const int epoch_bm_c,
    const int pred_dense_c
) {
    const V75Workload *w = sh->w;
    const V75Op * restrict ops = w->p1_ops[a];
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
    const uint32_t pipe_mode = sh->cfg.pipe_mode;

    VecUndo75 undo[GNO_GT_TX_BATCH + 1u];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, slot_undos = 0;
    uint64_t exec_rvec = 0, pf_tx_byp = 0, df_batches = 0, dh_batches = 0, dp_batches = 0, pipe_prehash_b = 0;
    uint64_t dh_hits = 0, dh_misses = 0, sparse_writes = 0, pred_ops = 0, pred_batches = 0, pe_ops = 0, comb_sbm_skips = 0;
    const int perm_elide_rt = (sh->cfg.perm_elide_pred_mode != 0u) ? 1 : 0;
    const int exec_opt75 = (sh->cfg.exec_hoist_sbm_mode != 0u) ? 1 : 0;
    uint64_t rx_k[9] __attribute__((aligned(64)));
    uint64_t rx_v[9] __attribute__((aligned(64)));
    uint32_t rx_n = 0u;
#if defined(__AVX512DQ__) && defined(__AVX512F__)
    __m512i v_rxor_asid = _mm512_setzero_si512();
#else
    uint64_t v_rxor_asid = 0ULL;
#endif
    uint64_t a_hi = (uint64_t)a << 32;
    double t_ckpt = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_GT_TX_BATCH, tx++) {
        uint32_t end = base + GNO_GT_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen;
        if (do_pf && pa->dense_cnt == 0u && pa->active_pages >= tx_gate_pages) {
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, pf_dist, pipe_mode, b_mask, b_shift, hfn,
                pa, parent_pa, undo, rx_k, rx_v, &rx_n, &read_xor, &v_rxor_asid, exec_opt75, &exec_rvec, &faults, &df_batches, &dh_batches, &dp_batches, &pipe_prehash_b, &dh_hits, &dh_misses, &sparse_writes, &pred_ops, &pred_batches, &pe_ops, &comb_sbm_skips, perm_elide_rt,
                is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, 1, hfn_c, assume_parent_no_dense, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c);
        } else {
            if (do_pf) pf_tx_byp++;
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, 0u, pipe_mode, b_mask, b_shift, hfn,
                pa, parent_pa, undo, rx_k, rx_v, &rx_n, &read_xor, &v_rxor_asid, exec_opt75, &exec_rvec, &faults, &df_batches, &dh_batches, &dp_batches, &pipe_prehash_b, &dh_hits, &dh_misses, &sparse_writes, &pred_ops, &pred_batches, &pe_ops, &comb_sbm_skips, perm_elide_rt,
                is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, 0, hfn_c, assume_parent_no_dense, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c);
        }
        if ((tx % 10u) == 3u) {
            const int has_dense = (pa->dense_cnt != 0u);
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint32_t sex = undo[u].slot_ex;
                uint64_t rv = (sex & GNO_UNDO_EXISTED_BIT)
                    ? undo[u].old_val
                    : pa75_read_with_parent_impl(w, NULL, parent_pa, rk, fgran, hfn, is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, hfn_c, 0, assume_parent_no_dense, cmpge_c, flat_c, 0, dense_ptr_c);
                if (dense_ptr_c) {
                    DensePage75 *dp = has_dense ? pa->dense_ptr[pg] : NULL;
                    if (__builtin_expect(dp != NULL, 0)) dp->vals[off] = rv;
                    else                                 pa->slab->val[sex & GNO_UNDO_SLOT_MASK] = rv;
                } else {
                    uint16_t di = has_dense ? pa->dense_slot[pg] : 0u;
                    if (__builtin_expect(di != 0u, 0)) pa->dense_pool[di - 1u].vals[off] = rv;
                    else                               pa->slab->val[sex & GNO_UNDO_SLOT_MASK] = rv;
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

#if defined(__AVX512DQ__) && defined(__AVX512F__)
    if (exec_opt75) read_xor ^= hxor_m512i(v_rxor_asid);
#else
    (void)v_rxor_asid;
#endif
    for (uint32_t t = 0u; t < rx_n; t++) read_xor ^= mix64(rx_k[t]) ^ rx_v[t];
    if (dense_ptr_c && dense_opt_c) {
        uint64_t dp_writes = (comm_w + abort_w) - sparse_writes;
        if (lazy_bm_c) {
            pa->dense_epoch_fast_hits += dp_writes;
            sh->asid_dense_lazy_writes[a] += dp_writes;
            sh->asid_dense_ptr_writes[a] += dp_writes;
            sh->asid_dense_ptr_epoch_misses[a] += 0ULL;
        } else {
            pa->dense_epoch_fast_hits += (dp_writes - dh_misses);
            sh->asid_dense_ptr_writes[a] += dp_writes;
            sh->asid_dense_ptr_epoch_misses[a] += dh_misses;
        }
        sh->asid_dense_ptr_spec_batches[a] += dp_batches;
    } else {
        pa->dense_epoch_fast_hits += dh_hits;
    }
    sh->asid_pred_dense_ops[a] += pred_ops;
    sh->asid_pred_dense_batches[a] += pred_batches;
    sh->asid_perm_elide_dense_ops[a] += pe_ops;
    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_exec_read_vec[a] += exec_rvec;
    if (exec_opt75) sh->asid_exec_hoisted_vecs[a] += exec_rvec;
    sh->asid_exec_comb_sbm_skips[a] += comb_sbm_skips;
    if (flat_c) sh->asid_flat_root_reads[a] += (exec_rvec * 8ULL + (uint64_t)rx_n);
    sh->asid_pf_tx_bypassed[a] += pf_tx_byp;
    sh->asid_dense_free_tx_batches[a] += df_batches;
    sh->asid_dense_hot_spec_batches[a] += dh_batches;
    sh->asid_pipe_prehash_batches[a] += pipe_prehash_b;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_ckpt_us[a] += t_ckpt;
}

#define DEFINE_P1_S64_PAIR(name, BM_C, PBM_C, suf, HFN_C, CMPGE_C, FLAT_C, DENSE_OPT_C, DENSE_HOT_C, DENSE_PTR_C, LAZY_BM_C, EPOCH_BM_C, PRED_DENSE_C) \
static __attribute__((noinline)) void exec_p1_##name##_ll_pf0_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa, const PackedArena75 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 0, 0, 1, (BM_C), (PBM_C), 0, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_ql_pf0_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa, const PackedArena75 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 0, 1, (BM_C), (PBM_C), 0, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_qq_pf0_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa, const PackedArena75 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 1, 1, (BM_C), (PBM_C), 0, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_ll_pf1_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa, const PackedArena75 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 0, 0, 1, (BM_C), (PBM_C), 1, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_ql_pf1_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa, const PackedArena75 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 0, 1, (BM_C), (PBM_C), 1, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_qq_pf1_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa, const PackedArena75 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 1, 1, (BM_C), (PBM_C), 1, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); }

/* v6.8-v7.3 parent_dense_free specialized Phase-1 loops for B16+FH+s64+pf0 */
#define DEFINE_P1_S64_PDF(name, BM_C, PBM_C, suf, DENSE_OPT_C, DENSE_HOT_C, DENSE_PTR_C, LAZY_BM_C, EPOCH_BM_C, PRED_DENSE_C) \
static __attribute__((noinline)) void exec_p1_##name##_ll_pf0_fh_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa, const PackedArena75 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 0, 0, 1, (BM_C), (PBM_C), 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_ql_pf0_fh_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa, const PackedArena75 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 0, 1, (BM_C), (PBM_C), 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_qq_pf0_fh_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa, const PackedArena75 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 1, 1, (BM_C), (PBM_C), 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); }

DEFINE_P1_S64_PAIR(b4_p4,   (int)GNO_GT_MODE_GT_B4,  (int)GNO_GT_MODE_GT_B4,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P1_S64_PAIR(b8_p8,   (int)GNO_GT_MODE_GT_B8,  (int)GNO_GT_MODE_GT_B8,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P1_S64_PAIR(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P1_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P1_S64_PAIR(b4_p4,   (int)GNO_GT_MODE_GT_B4,  (int)GNO_GT_MODE_GT_B4,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P1_S64_PAIR(b8_p8,   (int)GNO_GT_MODE_GT_B8,  (int)GNO_GT_MODE_GT_B8,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P1_S64_PAIR(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P1_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1, 1, 1)

DEFINE_P1_S64_PDF(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, pdf,           1, 1, 1, 1, 1, 1)
DEFINE_P1_S64_PDF(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  pdf,           1, 1, 1, 1, 1, 1)

static __attribute__((noinline)) void exec_p1_gen_cf(V75Shared *sh, uint32_t a, PackedArena75 *pa, const PackedArena75 *p, uint32_t g, int q, int pq, int dp, int cmpge, int flat, int dense_opt, int dense_hot, int dense_ptr, int lazy_bm, int epoch_bm, int pred_dense) {
    exec_phase1_tx_loop_impl(sh, a, pa, p, dp ? g : 0u, q, pq, 0, 0, 0, dp, -1, 0, cmpge, flat, dense_opt, dense_hot, dense_ptr, lazy_bm, epoch_bm, pred_dense);
}


#endif /* GNO_V75_EXEC_P1_H */
