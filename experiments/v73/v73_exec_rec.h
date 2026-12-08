/* GPU-Native OS v7.3 (`GNO-SIMT16`): Branchless Lazy Dense Bitmap + 4 KiB L1-Resident Epoch Slot Bitmap
 * building directly on v7.1 (`GNO-DPTR16`): Specialized Exec, IPC, Checkpoint & Recovery
 * with Direct Dense Page Pointer Table (`dense_ptr_mode`), Cold-Outlined Epoch Mark,
 * Decoupled Phase-A Recovery Prefetch (`rec_pf_decoupled_mode`), and m4-First Phase-B Verification */
static void vec_ckpt_emit(CkptSlab73 *c, PackedArena73 *pa, uint32_t rho_thresh_pct) {
    if (pa->dense_cnt != 0u) {
        pa73_sync_dense_meta(pa);
    }
    uint32_t k_unique = 0, k_epoch = 0;
    const uint32_t * restrict kg_arr = pa->slab->key_gen;
    const uint64_t * restrict val_arr = pa->slab->val;

    if (pa->dense_cnt == 0u) {
        k_unique = pa->count;
        k_epoch = pa->epoch_cnt;
    } else {
        for (uint32_t i = 0; i < pa->count; i++) {
            uint32_t s = pa->dirty_slots[i];
            if (pa->dense_slot[(kg_arr[s] & GNO_GT_KEY_MASK) >> 9] == 0u) k_unique++;
        }
        for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
            uint32_t s = pa->epoch_slots[i];
            if (pa->dense_slot[(kg_arr[s] & GNO_GT_KEY_MASK) >> 9] == 0u) k_epoch++;
        }
        for (uint32_t i = 0; i < pa->dense_cnt; i++) {
            DensePage73 *dp = &pa->dense_pool[i];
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
        ckpt73_slab_ensure(c, k_unique + 1u);
        VecCkptRec73 *buf = c->buf;
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t s = pa->dirty_slots[i];
                buf[idx].raw_key = kg_arr[s] & GNO_GT_KEY_MASK;
                buf[idx].val = val_arr[s];
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t s = pa->dirty_slots[i];
                uint32_t rk = kg_arr[s] & GNO_GT_KEY_MASK;
                if (pa->dense_slot[rk >> 9] == 0u) {
                    buf[idx].raw_key = rk; buf[idx].val = val_arr[s]; idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage73 *dp = &pa->dense_pool[i];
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
        ckpt73_slab_ensure(c, base_off + k_epoch + 1u);
        VecCkptRec73 *buf = c->buf + base_off;
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t s = pa->epoch_slots[i];
                buf[idx].raw_key = kg_arr[s] & GNO_GT_KEY_MASK;
                buf[idx].val = val_arr[s];
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t s = pa->epoch_slots[i];
                uint32_t rk = kg_arr[s] & GNO_GT_KEY_MASK;
                if (pa->dense_slot[rk >> 9] == 0u) {
                    buf[idx].raw_key = rk; buf[idx].val = val_arr[s]; idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage73 *dp = &pa->dense_pool[i];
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
        if (pa->use_epoch_bm) {
            if (pa->epoch_cnt < 512u) {
                for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                    uint32_t s = pa->epoch_slots[i];
                    pa->slab->epoch_slot_bm[s >> 6] = 0ULL;
                }
                pa->epoch_bm_sparse_clears++;
            } else {
                memset(pa->slab->epoch_slot_bm, 0, sizeof(pa->slab->epoch_slot_bm));
            }
        } else {
            pa->epoch_gen++;
            if (__builtin_expect(pa->epoch_gen == 0u, 0)) {
                memset(pa->legacy_epoch_stamp, 0, PACKED73_CAP * sizeof(uint32_t));
                pa->epoch_gen = 1u;
            }
        }
        pa->epoch_cnt = 0;
        for (uint32_t i = 0; i < pa->touched_cnt; i++) {
            pa->emeta[pa->touched_pages[i]].epoch_cnt = 0u;
        }
    }
    pa->max_epoch_pg_dirty = 0;
    for (uint32_t i = 0; i < pa->dense_cnt; i++) {
        DensePage73 *dp = &pa->dense_pool[i];
        memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
        dp->epoch_cnt = 0;
    }
}

typedef struct __attribute__((aligned(64))) {
    const V73Workload *w;
    GnoGtConfig        cfg;
    uint32_t           mode;
    uint32_t           filter_gran;
    PackedArena73     *gen1_pa[GNO_GT_GEN1_END];
    CkptSlab73        *chains[GNO_GT_NUM_ASIDS];
    GnoGtCapEntry     *caps[GNO_GT_GEN1_END];
    uint32_t           cap_cnt[GNO_GT_GEN1_END];
    VecRing73          rings[GNO_GT_NUM_ASIDS];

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
    uint64_t           asid_adaptive_b16[GNO_GT_NUM_ASIDS];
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
    uint64_t           asid_b16_gate_triggered[GNO_GT_NUM_ASIDS];
    uint64_t           asid_b16_executed[GNO_GT_NUM_ASIDS];
    /* v6.6 GNO-PIPE16 telemetry */
    uint64_t           asid_pipe_prehash_batches[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_unique_inserts[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_pf_pages[GNO_GT_NUM_ASIDS];
    /* v6.7 GNO-CMPGE16 telemetry */
    uint64_t           asid_cmpge_fastpath[GNO_GT_NUM_ASIDS];
    uint64_t           asid_flat_root_reads[GNO_GT_NUM_ASIDS];
    /* v6.8 GNO-PACK16 telemetry */
    uint64_t           asid_parent_df_spec[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_batch16_multiseg[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_rev_hit_skips[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_ver_m4_fast_skips[GNO_GT_NUM_ASIDS];
    /* v6.9 GNO-DENSE16 telemetry */
    uint64_t           asid_ipc_inc_hash_sectors[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_sr_ver_pages[GNO_GT_NUM_ASIDS];
    /* v7.0 GNO-ROBUST16 telemetry */
    uint64_t           asid_dense_hot_spec_batches[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_branchless_commits[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_dense_rev_skips[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_ver_dense_free_blks[GNO_GT_NUM_ASIDS];
    /* v7.1 GNO-DPTR16 telemetry */
    uint64_t           asid_dense_ptr_spec_batches[GNO_GT_NUM_ASIDS];
    uint64_t           asid_dense_ptr_writes[GNO_GT_NUM_ASIDS];
    uint64_t           asid_dense_ptr_epoch_misses[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_pf_decoupled_batches[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_pf_val_lines[GNO_GT_NUM_ASIDS];
    /* v7.2 GNO-LAZYBM16 telemetry */
    uint64_t           asid_dense_lazy_writes[GNO_GT_NUM_ASIDS];
    /* v7.3 GNO-SIMT16 telemetry */
    uint64_t           asid_pred_dense_ops[GNO_GT_NUM_ASIDS];
    uint64_t           asid_pred_dense_batches[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_pf_older_val_lines[GNO_GT_NUM_ASIDS];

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
} V73Shared;

static inline uint32_t predict_recs_v73(const V73Shared *sh, uint32_t asid) {
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 2048u;
    double avg_dirty = (double)atomic_load_explicit(&sh->p0_dirty_sum, memory_order_relaxed) / (double)done;
    double ratio = (double)sh->w->p1_len[asid] / (double)(sh->w->p0_len[1] ? sh->w->p0_len[1] : 1u);
    double pred = avg_dirty * pow(ratio > 0.1 ? ratio : 0.1, 0.85) * ((double)sh->cfg.headroom_pct / 100.0);
    return (uint32_t)pred + 64u;
}

static inline uint32_t resolve_quad_v73(const V73Shared *sh) {
    if (sh->cfg.probe_step_mode == GNO_GT_PROBE_LINEAR) return 0u;
    if (sh->cfg.probe_step_mode == GNO_GT_PROBE_QUAD) return 1u;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 0u;
    uint64_t avg_active = atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
    return (avg_active < 640ULL) ? 1u : 0u;
}

static inline uint32_t resolve_bmode_v73(const V73Shared *sh, int is_phase0, int *out_gate_triggered) {
    if (out_gate_triggered) *out_gate_triggered = 0;
    if (sh->mode == GNO_GT_MODE_GT_B4)  return GNO_GT_MODE_GT_B4;
    if (sh->mode == GNO_GT_MODE_GT_B8)  return GNO_GT_MODE_GT_B8;
    if (sh->mode == GNO_GT_MODE_GT_B16) return GNO_GT_MODE_GT_B16;
    if (sh->cfg.bucket_policy == GNO_GT_BPOL_FORCE_B4)  return GNO_GT_MODE_GT_B4;
    if (sh->cfg.bucket_policy == GNO_GT_BPOL_FORCE_B8)  return GNO_GT_MODE_GT_B8;
    if (sh->cfg.bucket_policy == GNO_GT_BPOL_FORCE_B16) return GNO_GT_MODE_GT_B16;
    if (is_phase0) return GNO_GT_MODE_GT_B4;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return GNO_GT_MODE_GT_B4;
    uint64_t avg_ovf = atomic_load_explicit(&sh->p0_overflows_sum, memory_order_relaxed) / (uint64_t)done;
    uint64_t thresh  = (sh->cfg.b16_ovf_thresh != 0u)
                           ? (uint64_t)sh->cfg.b16_ovf_thresh
                           : (uint64_t)GNO_GT_DEFAULT_B16_OVF_THRESH;
    if (avg_ovf >= thresh) {
        if (out_gate_triggered) *out_gate_triggered = 1;
        return GNO_GT_MODE_GT_B16;
    }
    return GNO_GT_MODE_GT_B4;
}

static inline int resolve_pf_v73(const V73Shared *sh, uint32_t *out_tx_gate_pages) {
    *out_tx_gate_pages = 0u;
    if (sh->cfg.prefetch_dist == 0u || sh->cfg.prefetch_mode == GNO_GT_PF_OFF) return 0;
    if (sh->cfg.prefetch_mode == GNO_GT_PF_FORCE) return 1;
    const uint32_t gate = sh->cfg.pf_gate_pages ? sh->cfg.pf_gate_pages : GNO_GT_DEFAULT_PF_GATE;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done > 0u) {
        uint64_t avg_active =
            atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
        if (avg_active < (uint64_t)gate) return 0;
    }
    *out_tx_gate_pages = gate;
    return 1;
}

static inline void resolve_rec_pf_v73(const V73Shared *sh, uint32_t total_recs, int exec_do_pf,
                                      int *out_do_pf_a, int *out_do_pf_b) {
    const uint32_t m = sh->cfg.rec_pf_decoupled_mode;
    if (m == GNO_GT_REC_PF_COUPLED) {
        *out_do_pf_a = exec_do_pf;
        *out_do_pf_b = exec_do_pf;
    } else if (m == GNO_GT_REC_PF_PHASE_A) {
        *out_do_pf_a = (total_recs >= GNO_GT_REC_PF_MIN_RECS) ? 1 : 0;
        *out_do_pf_b = 0;
    } else {
        int en = (total_recs >= GNO_GT_REC_PF_MIN_RECS) ? 1 : 0;
        *out_do_pf_a = en;
        *out_do_pf_b = en;
    }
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

static inline void dag_enqueue_v73(V73Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

typedef struct __attribute__((aligned(16))) {
    uint32_t raw_key;
    uint32_t slot_ex;
    uint64_t old_val;
} VecUndo73;
_Static_assert(sizeof(VecUndo73) == 16u, "VecUndo73 must be 16 bytes");

static inline __attribute__((always_inline)) uint32_t exec_tx_inner_body_impl(
    const V73Workload *w, const V73Op * restrict ops, const uint8_t * restrict perms,
    uint32_t start, uint32_t end, uint32_t ulen, uint64_t a_hi, uint32_t fgran, uint32_t pf_dist,
    uint32_t pipe_mode, uint32_t b_mask, uint32_t b_shift, uint32_t hfn,
    PackedArena73 *pa, const PackedArena73 *parent_pa,
    VecUndo73 * restrict undo, uint64_t * restrict rx_k, uint64_t * restrict rx_v,
    uint32_t *rx_n, uint64_t *read_xor, uint64_t *exec_rvec, uint64_t *faults,
    uint64_t *pipe_prehash_batches, uint64_t *dh_hits, uint64_t *dh_misses, uint64_t *sparse_writes,
    uint64_t *pred_dense_ops,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int bmode_c, const int pbmode_c, const int do_pf_tx, const int hfn_c,
    const int assume_no_dense, const int assume_parent_no_dense, const int cmpge_c, const int flat_c,
    const int dense_opt_c, const int dense_hot_c, const int dense_ptr_c,
    const int lazy_bm_c, const int epoch_bm_c, const int pred_dense_c, uint32_t *out_next_i
) {
    /* Optional Zero-Recompute Batch-16 Pre-Hashed Pipeline (CPU default pipe_mode == 0) */
    if (assume_no_dense && hfn_c == (int)GNO_GT_HASH_FIB_HIGH && pipe_mode != GNO_GT_PIPE_OFF) {
        const uint32_t len = end - start;
        uint32_t rk_buf[GNO_GT_TX_BATCH] __attribute__((aligned(64)));
        uint32_t bidx_buf[GNO_GT_TX_BATCH] __attribute__((aligned(64)));
        for (uint32_t k = 0u; k < len; k++) {
            rk_buf[k] = ops[start + k].raw_key;
        }
        uint32_t c = 0u;
        for (; c + 16u <= len; c += 16u) {
            hash_batch16_fib_high_v73(&rk_buf[c], &bidx_buf[c], b_shift);
            (*pipe_prehash_batches)++;
        }
        for (; c < len; c++) {
            bidx_buf[c] = (rk_buf[c] * 2654435761u) >> b_shift;
        }

        const uint32_t bm = (bmode_c > 0) ? (uint32_t)bmode_c : pa->bucket_mode;
        const uint32_t sh_bits = (bm == GNO_GT_MODE_GT_B16) ? 4u : ((bm == GNO_GT_MODE_GT_B8) ? 3u : 2u);
        const uint32_t pf_d = (pipe_mode == GNO_GT_PIPE_PREHASH4) ? 4u : 8u;
        const uint32_t prime = (len < pf_d) ? len : pf_d;
        const uint32_t * restrict kg_base = pa->slab->key_gen;

        for (uint32_t k = 0u; k < prime; k++) {
            const void *p_kg = &kg_base[bidx_buf[k] << sh_bits];
            if (ops[start + k].op == GNO_GT_OP_WRITE) {
                __builtin_prefetch(p_kg, 1, 2);
            } else {
                __builtin_prefetch(p_kg, 0, 2);
                __builtin_prefetch(&pa->sector_bm[rk_buf[k] >> 9], 0, 2);
            }
        }

        for (uint32_t k = 0u; k < len; k++) {
            uint32_t i = start + k;
            if (k + pf_d < len) {
                const uint32_t nk = k + pf_d;
                const void *p_kg = &kg_base[bidx_buf[nk] << sh_bits];
                if (ops[start + nk].op == GNO_GT_OP_WRITE) {
                    __builtin_prefetch(p_kg, 1, 2);
                } else {
                    __builtin_prefetch(p_kg, 0, 2);
                    __builtin_prefetch(&pa->sector_bm[rk_buf[nk] >> 9], 0, 2);
                }
            }
            const V73Op *op = &ops[i];
            uint32_t rk = rk_buf[k];
            uint32_t pg = rk >> 9;
            if (op->op == GNO_GT_OP_WRITE) {
                if (__builtin_expect(!(perms[pg] & GNO_GT_PERM_W), 0)) {
                    (*faults)++;
                } else {
                    uint64_t ov = 0ULL;
                    uint32_t slot_ex = pa73_exec_put_prehashed_impl(
                        pa, rk, op->val, w, parent_pa, fgran,
                        &ov, is_quad, is_sec64, bmode_c, 1, bidx_buf[k], cmpge_c, dense_opt_c, dense_hot_c, dh_hits, epoch_bm_c);
                    undo[ulen].raw_key = rk;
                    undo[ulen].slot_ex = slot_ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                    if (__builtin_expect(pa->dense_cnt != 0u, 0)) {
                        if (out_next_i) *out_next_i = i + 1u;
                        return ulen;
                    }
                }
            } else {
                uint64_t v = pa73_read_with_parent_prehashed_impl(
                    w, pa, parent_pa, rk, bidx_buf[k], fgran,
                    is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, hfn_c, 1, assume_parent_no_dense, cmpge_c, flat_c, dense_hot_c, dense_ptr_c);
                uint32_t rn = *rx_n;
                rx_k[rn] = a_hi | (uint64_t)rk;
                rx_v[rn] = v;
                if (++rn == 8u) {
                    flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
                    rn = 0u;
                }
                *rx_n = rn;
            }
        }
        if (out_next_i) *out_next_i = end;
        return ulen;
    }

    if (!assume_no_dense && dense_ptr_c && dense_opt_c) {
        DensePage73 * const * restrict dptr = pa->dense_ptr;
        if (lazy_bm_c && pred_dense_c) {
            uint64_t dummy_val = 0ULL;
            uint64_t pred_ops_local = 0ULL;
            uint32_t rn = *rx_n;
            for (uint32_t i = start; i < end; i++) {
                const V73Op *op = &ops[i];
                const uint32_t rk = op->raw_key;
                const uint32_t pg = rk >> 9;
                DensePage73 *dp = dptr[pg];
                if (__builtin_expect(dp != NULL && (perms[pg] & GNO_GT_PERM_W), dense_hot_c)) {
                    const uint32_t off = rk & 511u;
                    const uint64_t is_wr = (uint64_t)(op->op == GNO_GT_OP_WRITE);
                    const uint64_t cur = dp->vals[off];
                    uint64_t *dst = is_wr ? &dp->vals[off] : &dummy_val;
                    *dst = op->val;
                    dp->epoch_bm[off >> 6] |= (is_wr << (off & 63u));
                    undo[ulen].raw_key = rk;
                    undo[ulen].slot_ex = UINT32_MAX;
                    undo[ulen].old_val = cur;
                    ulen += (uint32_t)is_wr;
                    rx_k[rn] = a_hi | (uint64_t)rk;
                    rx_v[rn] = cur;
                    rn += (uint32_t)(1u - is_wr);
                    pred_ops_local++;
                    if (__builtin_expect(rn == 8u, 0)) {
                        flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
                        rn = 0u;
                    }
                } else if (op->op == GNO_GT_OP_WRITE) {
                    if (__builtin_expect(!(perms[pg] & GNO_GT_PERM_W), 0)) {
                        (*faults)++;
                    } else {
                        uint64_t ov = 0ULL;
                        (*sparse_writes)++;
                        uint32_t slot_ex = pa73_exec_put_impl(
                            pa, rk, op->val, w, parent_pa, fgran, hfn,
                            &ov, is_quad, is_sec64, bmode_c, hfn_c, 1, cmpge_c, dense_opt_c, dense_hot_c, dh_hits, epoch_bm_c);
                        undo[ulen].raw_key = rk;
                        undo[ulen].slot_ex = slot_ex;
                        undo[ulen].old_val = ov;
                        ulen++;
                    }
                } else {
                    uint64_t v;
                    if (__builtin_expect(dp != NULL, 0)) {
                        v = dp->vals[rk & 511u];
                    } else {
                        v = pa73_read_with_parent_impl(
                            w, pa, parent_pa, rk, fgran, hfn,
                            is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, hfn_c, 1, assume_parent_no_dense, cmpge_c, flat_c, dense_hot_c, dense_ptr_c);
                    }
                    rx_k[rn] = a_hi | (uint64_t)rk;
                    rx_v[rn] = v;
                    if (++rn == 8u) {
                        flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
                        rn = 0u;
                    }
                }
            }
            (void)dummy_val;
            *rx_n = rn;
            *pred_dense_ops += pred_ops_local;
            if (out_next_i) *out_next_i = end;
            return ulen;
        }
        for (uint32_t i = start; i < end; i++) {
            const V73Op *op = &ops[i];
            const uint32_t rk = op->raw_key;
            const uint32_t pg = rk >> 9;
            if (op->op == GNO_GT_OP_WRITE) {
                if (__builtin_expect(!(perms[pg] & GNO_GT_PERM_W), 0)) {
                    (*faults)++;
                } else {
                    uint64_t ov = 0ULL;
                    DensePage73 *dp = dptr[pg];
                    uint32_t slot_ex;
                    if (__builtin_expect(dp != NULL, dense_hot_c)) {
                        slot_ex = pa73_exec_put_dense_ptr(pa, dp, rk & 511u, op->val, &ov, dh_misses, lazy_bm_c);
                    } else {
                        (*sparse_writes)++;
                        slot_ex = pa73_exec_put_impl(
                            pa, rk, op->val, w, parent_pa, fgran, hfn,
                            &ov, is_quad, is_sec64, bmode_c, hfn_c, 1, cmpge_c, dense_opt_c, dense_hot_c, dh_hits, epoch_bm_c);
                    }
                    undo[ulen].raw_key = rk;
                    undo[ulen].slot_ex = slot_ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                DensePage73 *dp = dptr[pg];
                uint64_t v;
                if (__builtin_expect(dp != NULL, dense_hot_c)) {
                    v = dp->vals[rk & 511u];
                } else {
                    v = pa73_read_with_parent_impl(
                        w, pa, parent_pa, rk, fgran, hfn,
                        is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, hfn_c, 1, assume_parent_no_dense, cmpge_c, flat_c, dense_hot_c, dense_ptr_c);
                }
                uint32_t rn = *rx_n;
                rx_k[rn] = a_hi | (uint64_t)rk;
                rx_v[rn] = v;
                if (++rn == 8u) {
                    flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
                    rn = 0u;
                }
                *rx_n = rn;
            }
        }
        if (out_next_i) *out_next_i = end;
        return ulen;
    }

    const uint32_t pf_limit = (do_pf_tx && end > pf_dist) ? (end - pf_dist) : start;
    uint32_t i = start;
    for (; i < end; i++) {
        if (do_pf_tx && i < pf_limit) {
            pa73_prefetch_op_sparse(pa, &ops[i + pf_dist], b_mask, b_shift, hfn, bmode_c, hfn_c);
        }
        const V73Op *op = &ops[i];
        uint32_t pg = op->raw_key >> 9;
        if (op->op == GNO_GT_OP_WRITE) {
            if (__builtin_expect(!(perms[pg] & GNO_GT_PERM_W), 0)) {
                (*faults)++;
            } else {
                uint64_t ov = 0ULL;
                uint32_t slot_ex = pa73_exec_put_impl(
                    pa, op->raw_key, op->val, w, parent_pa, fgran, hfn,
                    &ov, is_quad, is_sec64, bmode_c, hfn_c, assume_no_dense, cmpge_c, dense_opt_c, dense_hot_c, dh_hits, epoch_bm_c);
                undo[ulen].raw_key = op->raw_key;
                undo[ulen].slot_ex = slot_ex;
                undo[ulen].old_val = ov;
                ulen++;
                if (assume_no_dense && __builtin_expect(pa->dense_cnt != 0u, 0)) {
                    i++;
                    break;
                }
            }
        } else {
            uint64_t v = pa73_read_with_parent_impl(
                w, pa, parent_pa, op->raw_key, fgran, hfn,
                is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, hfn_c, assume_no_dense, assume_parent_no_dense, cmpge_c, flat_c, dense_hot_c, dense_ptr_c);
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
    const V73Workload *w, const V73Op * restrict ops, const uint8_t * restrict perms,
    uint32_t base, uint32_t end, uint64_t a_hi, uint32_t fgran, uint32_t pf_dist,
    uint32_t pipe_mode, uint32_t b_mask, uint32_t b_shift, uint32_t hfn,
    PackedArena73 *pa, const PackedArena73 *parent_pa,
    VecUndo73 * restrict undo, uint64_t * restrict rx_k, uint64_t * restrict rx_v,
    uint32_t *rx_n, uint64_t *read_xor, uint64_t *exec_rvec, uint64_t *faults,
    uint64_t *dense_free_batches, uint64_t *dense_hot_batches, uint64_t *dense_ptr_batches,
    uint64_t *pipe_prehash_batches, uint64_t *dh_hits, uint64_t *dh_misses, uint64_t *sparse_writes,
    uint64_t *pred_dense_ops, uint64_t *pred_dense_batches,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int bmode_c, const int pbmode_c, const int do_pf_tx, const int hfn_c,
    const int assume_parent_no_dense, const int cmpge_c, const int flat_c, const int dense_opt_c,
    const int dense_hot_c, const int dense_ptr_c, const int lazy_bm_c, const int epoch_bm_c, const int pred_dense_c
) {
    if (__builtin_expect(pa->dense_cnt == 0u, 1)) {
        (*dense_free_batches)++;
        uint32_t next_i = base;
        uint32_t ulen_pre = exec_tx_inner_body_impl(
            w, ops, perms, base, end, 0u, a_hi, fgran, pf_dist, pipe_mode, b_mask, b_shift, hfn,
            pa, parent_pa, undo, rx_k, rx_v, rx_n, read_xor, exec_rvec, faults, pipe_prehash_batches, dh_hits, dh_misses, sparse_writes, pred_dense_ops,
            is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, do_pf_tx, hfn_c, 1, assume_parent_no_dense, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c, &next_i);
        if (dense_ptr_c && dense_opt_c) *sparse_writes += (uint64_t)ulen_pre;
        uint32_t ulen = ulen_pre;
        if (__builtin_expect(next_i < end, 0)) {
            ulen = exec_tx_inner_body_impl(
                w, ops, perms, next_i, end, ulen_pre, a_hi, fgran, 0u, GNO_GT_PIPE_OFF, b_mask, b_shift, hfn,
                pa, parent_pa, undo, rx_k, rx_v, rx_n, read_xor, exec_rvec, faults, pipe_prehash_batches, dh_hits, dh_misses, sparse_writes, pred_dense_ops,
                is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, 0, hfn_c, 0, assume_parent_no_dense, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c, NULL);
        }
        return ulen;
    }
    if (dense_hot_c) (*dense_hot_batches)++;
    if (dense_ptr_c && dense_opt_c) {
        (*dense_ptr_batches)++;
        if (lazy_bm_c && pred_dense_c) (*pred_dense_batches)++;
    }
    return exec_tx_inner_body_impl(
        w, ops, perms, base, end, 0u, a_hi, fgran, 0u, GNO_GT_PIPE_OFF, b_mask, b_shift, hfn,
        pa, parent_pa, undo, rx_k, rx_v, rx_n, read_xor, exec_rvec, faults, pipe_prehash_batches, dh_hits, dh_misses, sparse_writes, pred_dense_ops,
        is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, 0, hfn_c, 0, assume_parent_no_dense, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c, NULL);
}

static inline __attribute__((always_inline)) void exec_phase0_loop_impl(
    V73Shared *sh, uint32_t a, PackedArena73 *pa, uint32_t tx_gate_pages,
    const int is_quad, const int is_sec64, const int bmode_c, const int do_pf,
    const int hfn_c, const int cmpge_c, const int flat_c, const int dense_opt_c,
    const int dense_hot_c, const int dense_ptr_c, const int lazy_bm_c, const int epoch_bm_c,
    const int pred_dense_c
) {
    const V73Workload *w = sh->w;
    const V73Op * restrict ops = w->p0_ops[a];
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
    const uint32_t pipe_mode = sh->cfg.pipe_mode;

    VecUndo73 undo[GNO_GT_TX_BATCH + 1u];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t slot_undos = 0, exec_rvec = 0, pf_tx_byp = 0, df_batches = 0, dh_batches = 0, dp_batches = 0, pipe_prehash_b = 0;
    uint64_t dh_hits = 0, dh_misses = 0, sparse_writes = 0, pred_ops = 0, pred_batches = 0;
    uint64_t rx_k[9] __attribute__((aligned(64)));
    uint64_t rx_v[9] __attribute__((aligned(64)));
    uint32_t rx_n = 0u;
    uint64_t a_hi = (uint64_t)a << 32;
    double t_ipc = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_GT_TX_BATCH, tx++) {
        uint32_t end = base + GNO_GT_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen;
        if (do_pf && pa->dense_cnt == 0u && pa->active_pages >= tx_gate_pages) {
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, pf_dist, pipe_mode, b_mask, b_shift, hfn,
                pa, NULL, undo, rx_k, rx_v, &rx_n, &read_xor, &exec_rvec, &faults, &df_batches, &dh_batches, &dp_batches, &pipe_prehash_b, &dh_hits, &dh_misses, &sparse_writes, &pred_ops, &pred_batches,
                is_quad, 0, is_sec64, bmode_c, 0, 1, hfn_c, 0, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c);
        } else {
            if (do_pf) pf_tx_byp++;
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, 0u, pipe_mode, b_mask, b_shift, hfn,
                pa, NULL, undo, rx_k, rx_v, &rx_n, &read_xor, &exec_rvec, &faults, &df_batches, &dh_batches, &dp_batches, &pipe_prehash_b, &dh_hits, &dh_misses, &sparse_writes, &pred_ops, &pred_batches,
                is_quad, 0, is_sec64, bmode_c, 0, 0, hfn_c, 0, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c);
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
                    : (flat_c ? w->root_slab[rk] : w->root_pages[pg][off]);
                if (dense_ptr_c) {
                    DensePage73 *dp = has_dense ? pa->dense_ptr[pg] : NULL;
                    if (__builtin_expect(dp != NULL, 0)) dp->vals[off] = rv;
                    else                                 pa->slab->val[sex & GNO_UNDO_SLOT_MASK] = rv;
                } else {
                    uint16_t di = has_dense ? pa->dense_slot[pg] : 0u;
                    if (__builtin_expect(di != 0u, 0)) pa->dense_pool[di - 1u].vals[off] = rv;
                    else                               pa->slab->val[sex & GNO_UNDO_SLOT_MASK] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen; ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key73(&ops[base], end - base, m);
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
    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_exec_read_vec[a] += exec_rvec;
    if (flat_c) sh->asid_flat_root_reads[a] += (exec_rvec * 8ULL + (uint64_t)rx_n);
    sh->asid_pf_tx_bypassed[a] += pf_tx_byp;
    sh->asid_dense_free_tx_batches[a] += df_batches;
    sh->asid_dense_hot_spec_batches[a] += dh_batches;
    sh->asid_pipe_prehash_batches[a] += pipe_prehash_b;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_ipc_comm[a] += ipc_comm;
    sh->asid_ipc_abort[a] += ipc_abort;
    sh->asid_ipc_us[a] += t_ipc;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
}

#define DEFINE_P0_S64_BM(bname, BM_C, suf, HFN_C, CMPGE_C, FLAT_C, DENSE_OPT_C, DENSE_HOT_C, DENSE_PTR_C, LAZY_BM_C, EPOCH_BM_C, PRED_DENSE_C) \
static __attribute__((noinline)) void exec_p0_##bname##_lin_s64_pf0_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa) { exec_phase0_loop_impl(sh, a, pa, 0u, 0, 1, (BM_C), 0, (HFN_C), (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p0_##bname##_quad_s64_pf0_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa) { exec_phase0_loop_impl(sh, a, pa, 0u, 1, 1, (BM_C), 0, (HFN_C), (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p0_##bname##_lin_s64_pf1_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, uint32_t g) { exec_phase0_loop_impl(sh, a, pa, g, 0, 1, (BM_C), 1, (HFN_C), (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p0_##bname##_quad_s64_pf1_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, uint32_t g) { exec_phase0_loop_impl(sh, a, pa, g, 1, 1, (BM_C), 1, (HFN_C), (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); }

DEFINE_P0_S64_BM(b4,  (int)GNO_GT_MODE_GT_B4,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P0_S64_BM(b8,  (int)GNO_GT_MODE_GT_B8,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P0_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P0_S64_BM(b4,  (int)GNO_GT_MODE_GT_B4,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P0_S64_BM(b8,  (int)GNO_GT_MODE_GT_B8,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P0_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1, 1, 1)

/* Specialized B16+FH+pf0 ablation variants (including v7.3 pd0, v7.2 lbm0/ebm0/lbm0_ebm0, and v7.1/v7.0/v6.9 baselines) */
#define DEFINE_P0_B16_ABL(suf, CMPGE_C, FLAT_C, DENSE_OPT_C, DENSE_HOT_C, DENSE_PTR_C, LAZY_BM_C, EPOCH_BM_C, PRED_DENSE_C) \
static __attribute__((noinline)) void exec_p0_b16_lin_s64_pf0_fh_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa) { exec_phase0_loop_impl(sh, a, pa, 0u, 0, 1, (int)GNO_GT_MODE_GT_B16, 0, (int)GNO_GT_HASH_FIB_HIGH, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p0_b16_quad_s64_pf0_fh_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa) { exec_phase0_loop_impl(sh, a, pa, 0u, 1, 1, (int)GNO_GT_MODE_GT_B16, 0, (int)GNO_GT_HASH_FIB_HIGH, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); }

DEFINE_P0_B16_ABL(pd0,       1, 1, 1, 1, 1, 1, 1, 0)
DEFINE_P0_B16_ABL(lbm0,      1, 1, 1, 1, 1, 0, 1, 1)
DEFINE_P0_B16_ABL(ebm0,      1, 1, 1, 1, 1, 1, 0, 1)
DEFINE_P0_B16_ABL(lbm0_ebm0, 1, 1, 1, 1, 1, 0, 0, 1)
DEFINE_P0_B16_ABL(dp0,       1, 1, 1, 1, 0, 1, 1, 1)
DEFINE_P0_B16_ABL(dh0,       1, 1, 1, 0, 1, 1, 1, 1)
DEFINE_P0_B16_ABL(d0,        1, 1, 0, 1, 1, 1, 1, 1)
DEFINE_P0_B16_ABL(c1f0,      1, 0, 1, 1, 1, 1, 1, 1)
DEFINE_P0_B16_ABL(c0f1,      0, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P0_B16_ABL(c0f0,      0, 0, 1, 1, 1, 1, 1, 1)

static __attribute__((noinline)) void exec_p0_b4_lin_s64_pf0_fh_dp0(V73Shared *sh, uint32_t a, PackedArena73 *pa) {
    exec_phase0_loop_impl(sh, a, pa, 0u, 0, 1, (int)GNO_GT_MODE_GT_B4, 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 0, 1, 1, 1);
}
static __attribute__((noinline)) void exec_p0_b4_quad_s64_pf0_fh_dp0(V73Shared *sh, uint32_t a, PackedArena73 *pa) {
    exec_phase0_loop_impl(sh, a, pa, 0u, 1, 1, (int)GNO_GT_MODE_GT_B4, 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 0, 1, 1, 1);
}
static __attribute__((noinline)) void exec_p0_b4_lin_s64_pf0_fh_dh0(V73Shared *sh, uint32_t a, PackedArena73 *pa) {
    exec_phase0_loop_impl(sh, a, pa, 0u, 0, 1, (int)GNO_GT_MODE_GT_B4, 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 0, 1, 1, 1, 1);
}
static __attribute__((noinline)) void exec_p0_b4_quad_s64_pf0_fh_dh0(V73Shared *sh, uint32_t a, PackedArena73 *pa) {
    exec_phase0_loop_impl(sh, a, pa, 0u, 1, 1, (int)GNO_GT_MODE_GT_B4, 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 0, 1, 1, 1, 1);
}
static __attribute__((noinline)) void exec_p0_b4_lin_s64_pf0_fh_d0(V73Shared *sh, uint32_t a, PackedArena73 *pa) {
    exec_phase0_loop_impl(sh, a, pa, 0u, 0, 1, (int)GNO_GT_MODE_GT_B4, 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 0, 1, 1, 1, 1, 1);
}
static __attribute__((noinline)) void exec_p0_b4_quad_s64_pf0_fh_d0(V73Shared *sh, uint32_t a, PackedArena73 *pa) {
    exec_phase0_loop_impl(sh, a, pa, 0u, 1, 1, (int)GNO_GT_MODE_GT_B4, 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 0, 1, 1, 1, 1, 1);
}

static __attribute__((noinline)) void exec_p0_gen_cf(V73Shared *sh, uint32_t a, PackedArena73 *pa, uint32_t g, int q, int dp, int cmpge, int flat, int dense_opt, int dense_hot, int dense_ptr, int lazy_bm, int epoch_bm, int pred_dense) {
    exec_phase0_loop_impl(sh, a, pa, dp ? g : 0u, q, 0, 0, dp, -1, cmpge, flat, dense_opt, dense_hot, dense_ptr, lazy_bm, epoch_bm, pred_dense);
}

static void exec_phase0_v73(V73Shared *sh, uint32_t a) {
    PackedArena73 *pa = sh->gen1_pa[a];
    uint32_t est_w = (sh->w->p0_len[a] * 60u) / 100u + 64u;
    uint32_t p0_quad = (sh->cfg.probe_step_mode == GNO_GT_PROBE_QUAD) ? 1u : 0u;
    uint32_t bmode = resolve_bmode_v73(sh, 1, NULL);
    int cmpge = (sh->cfg.cmpge_live_mode != 0u) ? 1 : 0;
    int flat  = (sh->cfg.flat_root_mode != 0u) ? 1 : 0;
    int dense_opt = (sh->cfg.dense_opt_mode != 0u) ? 1 : 0;
    int dense_hot = (sh->cfg.dense_hot_spec_mode != 0u) ? 1 : 0;
    int dense_ptr = (sh->cfg.dense_ptr_mode != 0u) ? 1 : 0;
    int lazy_bm    = (sh->cfg.lazy_dense_bm_mode != 0u) ? 1 : 0;
    int epoch_bm   = (sh->cfg.epoch_slot_bm_mode != 0u) ? 1 : 0;
    int pred_dense = (sh->cfg.pred_dense_exec_mode != 0u) ? 1 : 0;
    if (bmode == GNO_GT_MODE_GT_B16) sh->asid_b16_executed[a]++;
    if (cmpge) sh->asid_cmpge_fastpath[a]++;
    uint64_t ovf_before = pa->bucket_overflows;
    pa73_reset(pa, sh->cfg.hash_fn, est_w, sh->cfg.promote_thresh, sh->cfg.skew_mult, sh->cfg.load_factor_pct, p0_quad, bmode, (uint32_t)epoch_bm);

    uint32_t tx_gate = 0u;
    int do_pf = resolve_pf_v73(sh, &tx_gate);
    int is_sec64 = (sh->filter_gran == GNO_GT_FILTER_SECTOR64);
    uint32_t hfn = sh->cfg.hash_fn;

    if (pred_dense && lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH) {
        sh->asid_hash_fastpath[a]++;
        if (bmode == GNO_GT_MODE_GT_B16) {
            if (do_pf) { if (p0_quad) exec_p0_b16_quad_s64_pf1_fh(sh, a, pa, tx_gate); else exec_p0_b16_lin_s64_pf1_fh(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b16_quad_s64_pf0_fh(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh(sh, a, pa); }
        } else if (bmode == GNO_GT_MODE_GT_B8) {
            if (do_pf) { if (p0_quad) exec_p0_b8_quad_s64_pf1_fh(sh, a, pa, tx_gate); else exec_p0_b8_lin_s64_pf1_fh(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b8_quad_s64_pf0_fh(sh, a, pa); else exec_p0_b8_lin_s64_pf0_fh(sh, a, pa); }
        } else {
            if (do_pf) { if (p0_quad) exec_p0_b4_quad_s64_pf1_fh(sh, a, pa, tx_gate); else exec_p0_b4_lin_s64_pf1_fh(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b4_quad_s64_pf0_fh(sh, a, pa); else exec_p0_b4_lin_s64_pf0_fh(sh, a, pa); }
        }
    } else if (pred_dense && lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_MURMUR3) {
        sh->asid_hash_fastpath[a]++;
        if (bmode == GNO_GT_MODE_GT_B16) {
            if (do_pf) { if (p0_quad) exec_p0_b16_quad_s64_pf1_m3(sh, a, pa, tx_gate); else exec_p0_b16_lin_s64_pf1_m3(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b16_quad_s64_pf0_m3(sh, a, pa); else exec_p0_b16_lin_s64_pf0_m3(sh, a, pa); }
        } else if (bmode == GNO_GT_MODE_GT_B8) {
            if (do_pf) { if (p0_quad) exec_p0_b8_quad_s64_pf1_m3(sh, a, pa, tx_gate); else exec_p0_b8_lin_s64_pf1_m3(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b8_quad_s64_pf0_m3(sh, a, pa); else exec_p0_b8_lin_s64_pf0_m3(sh, a, pa); }
        } else {
            if (do_pf) { if (p0_quad) exec_p0_b4_quad_s64_pf1_m3(sh, a, pa, tx_gate); else exec_p0_b4_lin_s64_pf1_m3(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b4_quad_s64_pf0_m3(sh, a, pa); else exec_p0_b4_lin_s64_pf0_m3(sh, a, pa); }
        }
    } else if (!pred_dense && lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16) {
        sh->asid_hash_fastpath[a]++;
        if (p0_quad) exec_p0_b16_quad_s64_pf0_fh_pd0(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh_pd0(sh, a, pa);
    } else if (pred_dense && !lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16) {
        sh->asid_hash_fastpath[a]++;
        if (p0_quad) exec_p0_b16_quad_s64_pf0_fh_lbm0(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh_lbm0(sh, a, pa);
    } else if (lazy_bm && !epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16) {
        sh->asid_hash_fastpath[a]++;
        if (p0_quad) exec_p0_b16_quad_s64_pf0_fh_ebm0(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh_ebm0(sh, a, pa);
    } else if (!lazy_bm && !epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16) {
        sh->asid_hash_fastpath[a]++;
        if (p0_quad) exec_p0_b16_quad_s64_pf0_fh_lbm0_ebm0(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh_lbm0_ebm0(sh, a, pa);
    } else if (lazy_bm && epoch_bm && !dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16) {
        sh->asid_hash_fastpath[a]++;
        if (p0_quad) exec_p0_b16_quad_s64_pf0_fh_dp0(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh_dp0(sh, a, pa);
    } else if (lazy_bm && epoch_bm && !dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B4) {
        sh->asid_hash_fastpath[a]++;
        if (p0_quad) exec_p0_b4_quad_s64_pf0_fh_dp0(sh, a, pa); else exec_p0_b4_lin_s64_pf0_fh_dp0(sh, a, pa);
    } else if (lazy_bm && epoch_bm && dense_ptr && !dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16) {
        sh->asid_hash_fastpath[a]++;
        if (p0_quad) exec_p0_b16_quad_s64_pf0_fh_dh0(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh_dh0(sh, a, pa);
    } else if (lazy_bm && epoch_bm && dense_ptr && !dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B4) {
        sh->asid_hash_fastpath[a]++;
        if (p0_quad) exec_p0_b4_quad_s64_pf0_fh_dh0(sh, a, pa); else exec_p0_b4_lin_s64_pf0_fh_dh0(sh, a, pa);
    } else if (lazy_bm && epoch_bm && dense_ptr && dense_hot && !dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16) {
        sh->asid_hash_fastpath[a]++;
        if (p0_quad) exec_p0_b16_quad_s64_pf0_fh_d0(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh_d0(sh, a, pa);
    } else if (lazy_bm && epoch_bm && dense_ptr && dense_hot && !dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B4) {
        sh->asid_hash_fastpath[a]++;
        if (p0_quad) exec_p0_b4_quad_s64_pf0_fh_d0(sh, a, pa); else exec_p0_b4_lin_s64_pf0_fh_d0(sh, a, pa);
    } else if (lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B16 && !do_pf) {
        sh->asid_hash_fastpath[a]++;
        if (cmpge && !flat) {
            if (p0_quad) exec_p0_b16_quad_s64_pf0_fh_c1f0(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh_c1f0(sh, a, pa);
        } else if (!cmpge && flat) {
            if (p0_quad) exec_p0_b16_quad_s64_pf0_fh_c0f1(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh_c0f1(sh, a, pa);
        } else {
            if (p0_quad) exec_p0_b16_quad_s64_pf0_fh_c0f0(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh_c0f0(sh, a, pa);
        }
    } else {
        sh->asid_hash_fallback[a]++;
        exec_p0_gen_cf(sh, a, pa, tx_gate, (int)p0_quad, do_pf, cmpge, flat, dense_opt, dense_hot, dense_ptr, lazy_bm, epoch_bm, pred_dense);
    }

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, pa73_total_unique_dirty(pa), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_overflows_sum, pa->bucket_overflows - ovf_before, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    uint32_t c0 = 6u + 2u * (a - 1u);
    dag_enqueue_v73(sh, a);
    dag_enqueue_v73(sh, c0);
    dag_enqueue_v73(sh, c0 + 1u);
}

static inline __attribute__((always_inline)) void exec_phase1_tx_loop_impl(
    V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *parent_pa, uint32_t tx_gate_pages,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int bmode_c, const int pbmode_c, const int do_pf, const int hfn_c,
    const int assume_parent_no_dense, const int cmpge_c, const int flat_c, const int dense_opt_c,
    const int dense_hot_c, const int dense_ptr_c, const int lazy_bm_c, const int epoch_bm_c,
    const int pred_dense_c
) {
    const V73Workload *w = sh->w;
    const V73Op * restrict ops = w->p1_ops[a];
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

    VecUndo73 undo[GNO_GT_TX_BATCH + 1u];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, slot_undos = 0;
    uint64_t exec_rvec = 0, pf_tx_byp = 0, df_batches = 0, dh_batches = 0, dp_batches = 0, pipe_prehash_b = 0;
    uint64_t dh_hits = 0, dh_misses = 0, sparse_writes = 0, pred_ops = 0, pred_batches = 0;
    uint64_t rx_k[9] __attribute__((aligned(64)));
    uint64_t rx_v[9] __attribute__((aligned(64)));
    uint32_t rx_n = 0u;
    uint64_t a_hi = (uint64_t)a << 32;
    double t_ckpt = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_GT_TX_BATCH, tx++) {
        uint32_t end = base + GNO_GT_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen;
        if (do_pf && pa->dense_cnt == 0u && pa->active_pages >= tx_gate_pages) {
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, pf_dist, pipe_mode, b_mask, b_shift, hfn,
                pa, parent_pa, undo, rx_k, rx_v, &rx_n, &read_xor, &exec_rvec, &faults, &df_batches, &dh_batches, &dp_batches, &pipe_prehash_b, &dh_hits, &dh_misses, &sparse_writes, &pred_ops, &pred_batches,
                is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, 1, hfn_c, assume_parent_no_dense, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c);
        } else {
            if (do_pf) pf_tx_byp++;
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, 0u, pipe_mode, b_mask, b_shift, hfn,
                pa, parent_pa, undo, rx_k, rx_v, &rx_n, &read_xor, &exec_rvec, &faults, &df_batches, &dh_batches, &dp_batches, &pipe_prehash_b, &dh_hits, &dh_misses, &sparse_writes, &pred_ops, &pred_batches,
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
                    : pa73_read_with_parent_impl(w, NULL, parent_pa, rk, fgran, hfn, is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, hfn_c, 0, assume_parent_no_dense, cmpge_c, flat_c, 0, dense_ptr_c);
                if (dense_ptr_c) {
                    DensePage73 *dp = has_dense ? pa->dense_ptr[pg] : NULL;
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
    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_exec_read_vec[a] += exec_rvec;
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
static __attribute__((noinline)) void exec_p1_##name##_ll_pf0_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 0, 0, 1, (BM_C), (PBM_C), 0, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_ql_pf0_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 0, 1, (BM_C), (PBM_C), 0, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_qq_pf0_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 1, 1, (BM_C), (PBM_C), 0, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_ll_pf1_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 0, 0, 1, (BM_C), (PBM_C), 1, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_ql_pf1_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 0, 1, (BM_C), (PBM_C), 1, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_qq_pf1_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p, uint32_t g) { exec_phase1_tx_loop_impl(sh, a, pa, p, g, 1, 1, 1, (BM_C), (PBM_C), 1, (HFN_C), 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); }

/* v6.8-v7.3 parent_dense_free specialized Phase-1 loops for B16+FH+s64+pf0 */
#define DEFINE_P1_S64_PDF(name, BM_C, PBM_C, suf, DENSE_OPT_C, DENSE_HOT_C, DENSE_PTR_C, LAZY_BM_C, EPOCH_BM_C, PRED_DENSE_C) \
static __attribute__((noinline)) void exec_p1_##name##_ll_pf0_fh_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 0, 0, 1, (BM_C), (PBM_C), 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_ql_pf0_fh_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 0, 1, (BM_C), (PBM_C), 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_qq_pf0_fh_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 1, 1, (BM_C), (PBM_C), 0, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); }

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
DEFINE_P1_S64_PDF(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, pdf_pd0,       1, 1, 1, 1, 1, 0)
DEFINE_P1_S64_PDF(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  pdf_pd0,       1, 1, 1, 1, 1, 0)
DEFINE_P1_S64_PDF(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, pdf_lbm0,      1, 1, 1, 0, 1, 1)
DEFINE_P1_S64_PDF(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  pdf_lbm0,      1, 1, 1, 0, 1, 1)
DEFINE_P1_S64_PDF(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, pdf_ebm0,      1, 1, 1, 1, 0, 1)
DEFINE_P1_S64_PDF(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  pdf_ebm0,      1, 1, 1, 1, 0, 1)
DEFINE_P1_S64_PDF(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, pdf_lbm0_ebm0, 1, 1, 1, 0, 0, 1)
DEFINE_P1_S64_PDF(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  pdf_lbm0_ebm0, 1, 1, 1, 0, 0, 1)
DEFINE_P1_S64_PDF(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, pdf_dp0,       1, 1, 0, 1, 1, 1)
DEFINE_P1_S64_PDF(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  pdf_dp0,       1, 1, 0, 1, 1, 1)
DEFINE_P1_S64_PDF(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, pdf_dh0,       1, 0, 1, 1, 1, 1)
DEFINE_P1_S64_PDF(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  pdf_dh0,       1, 0, 1, 1, 1, 1)
DEFINE_P1_S64_PDF(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, pdf_d0,        0, 1, 1, 1, 1, 1)
DEFINE_P1_S64_PDF(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  pdf_d0,        0, 1, 1, 1, 1, 1)

/* Specialized B16/B4+FH+pf0 ablation variants (including v7.3 pd0, v7.2 lbm0/ebm0/lbm0_ebm0, and v7.1/v7.0/v6.9 baselines) */
#define DEFINE_P1_B16_ABL(name, BM_C, PBM_C, suf, CMPGE_C, FLAT_C, DENSE_OPT_C, DENSE_HOT_C, DENSE_PTR_C, LAZY_BM_C, EPOCH_BM_C, PRED_DENSE_C) \
static __attribute__((noinline)) void exec_p1_##name##_ll_pf0_fh_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 0, 0, 1, (BM_C), (PBM_C), 0, (int)GNO_GT_HASH_FIB_HIGH, 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_ql_pf0_fh_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 0, 1, (BM_C), (PBM_C), 0, (int)GNO_GT_HASH_FIB_HIGH, 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p1_##name##_qq_pf0_fh_##suf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0u, 1, 1, 1, (BM_C), (PBM_C), 0, (int)GNO_GT_HASH_FIB_HIGH, 0, (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); }

DEFINE_P1_B16_ABL(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, pd0,       1, 1, 1, 1, 1, 1, 1, 0)
DEFINE_P1_B16_ABL(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  pd0,       1, 1, 1, 1, 1, 1, 1, 0)
DEFINE_P1_B16_ABL(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, lbm0,      1, 1, 1, 1, 1, 0, 1, 1)
DEFINE_P1_B16_ABL(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  lbm0,      1, 1, 1, 1, 1, 0, 1, 1)
DEFINE_P1_B16_ABL(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, ebm0,      1, 1, 1, 1, 1, 1, 0, 1)
DEFINE_P1_B16_ABL(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  ebm0,      1, 1, 1, 1, 1, 1, 0, 1)
DEFINE_P1_B16_ABL(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, lbm0_ebm0, 1, 1, 1, 1, 1, 0, 0, 1)
DEFINE_P1_B16_ABL(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  lbm0_ebm0, 1, 1, 1, 1, 1, 0, 0, 1)
DEFINE_P1_B16_ABL(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, dp0,       1, 1, 1, 1, 0, 1, 1, 1)
DEFINE_P1_B16_ABL(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  dp0,       1, 1, 1, 1, 0, 1, 1, 1)
DEFINE_P1_B16_ABL(b4_p4,   (int)GNO_GT_MODE_GT_B4,  (int)GNO_GT_MODE_GT_B4,  dp0,       1, 1, 1, 1, 0, 1, 1, 1)
DEFINE_P1_B16_ABL(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, dh0,       1, 1, 1, 0, 1, 1, 1, 1)
DEFINE_P1_B16_ABL(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  dh0,       1, 1, 1, 0, 1, 1, 1, 1)
DEFINE_P1_B16_ABL(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, d0,        1, 1, 0, 1, 1, 1, 1, 1)
DEFINE_P1_B16_ABL(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  d0,        1, 1, 0, 1, 1, 1, 1, 1)
DEFINE_P1_B16_ABL(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, c1f0,      1, 0, 1, 1, 1, 1, 1, 1)
DEFINE_P1_B16_ABL(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, c0f1,      0, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P1_B16_ABL(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, c0f0,      0, 0, 1, 1, 1, 1, 1, 1)

static __attribute__((noinline)) void exec_p1_gen_cf(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p, uint32_t g, int q, int pq, int dp, int cmpge, int flat, int dense_opt, int dense_hot, int dense_ptr, int lazy_bm, int epoch_bm, int pred_dense) {
    exec_phase1_tx_loop_impl(sh, a, pa, p, dp ? g : 0u, q, pq, 0, 0, 0, dp, -1, 0, cmpge, flat, dense_opt, dense_hot, dense_ptr, lazy_bm, epoch_bm, pred_dense);
}

static inline __attribute__((always_inline)) uint64_t ipc_consume_sector64_impl(
    const V73Workload *w, const PackedArena73 *spa, uint64_t key_hi,
    uint32_t base_key, uint32_t shfn,
    uint64_t *ipc_chunks_skipped, uint64_t *vec_blocks, uint64_t *ipc_inc_hash_sectors,
    const int sbmode_c, const int sq, const int hfn_c, const int cmpge_c, const int flat_c,
    const int ipc_rec_opt_c
) {
    const uint32_t pg  = base_key >> 9;
    const uint32_t off = base_key & 511u;
    const uint64_t *rp_base = flat_c ? (w->root_slab + base_key) : &w->root_pages[pg][off];
    const uint32_t sbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 3)) & 0xFFULL);
    if (sbm == 0u) {
        *ipc_chunks_skipped += 8ULL;
        *vec_blocks += 8ULL;
        return xor_slice64_vec8(key_hi, base_key, rp_base);
    }
    uint64_t acc = 0ULL;
    const uint32_t b_shift = spa->bucket_shift;
    for (uint32_t c = 0u; c < 8u; c++) {
        const uint32_t coff  = c << 3;
        const uint32_t cbase = base_key + coff;
        if (!(sbm & (1u << c))) {
            (*ipc_chunks_skipped)++;
            acc ^= xor_sector8_vec8(key_hi, cbase, &rp_base[coff]);
        } else {
            uint64_t vbuf[8] __attribute__((aligned(64)));
            if (ipc_rec_opt_c && (hfn_c == (int)GNO_GT_HASH_FIB_HIGH || (hfn_c < 0 && shfn == GNO_GT_HASH_FIB_HIGH))) {
                uint32_t h = cbase * 2654435761u;
                for (uint32_t j = 0u; j < 8u; j++) {
                    uint32_t bi = h >> b_shift;
                    h += 2654435761u;
                    uint64_t v = 0ULL;
                    if (!pa73_sparse_probe_prehashed_impl(spa, cbase + j, &v, sq, sbmode_c, bi, cmpge_c)) v = rp_base[coff + j];
                    vbuf[j] = v;
                }
                (*ipc_inc_hash_sectors)++;
            } else {
                for (uint32_t j = 0u; j < 8u; j++) {
                    uint64_t v = 0ULL;
                    if (!pa73_sparse_probe_impl(spa, cbase + j, &v, shfn, sq, sbmode_c, hfn_c, cmpge_c)) v = rp_base[coff + j];
                    vbuf[j] = v;
                }
            }
            acc ^= xor_sector8_vec8(key_hi, cbase, vbuf);
        }
        (*vec_blocks)++;
    }
    return acc;
}

static inline __attribute__((always_inline)) uint64_t ipc_consume_line128_impl(
    const V73Workload *w, const PackedArena73 *spa, uint64_t key_hi,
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
                if (!pa73_sparse_probe_impl(spa, cbase + j, &v, shfn, sq, sbmode_c, hfn_c, cmpge_c)) v = rp_base[coff + j];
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
    const V73Shared *sh, uint32_t a,
    uint64_t *out_ipc_xor, uint64_t *out_cap_faults,
    uint64_t *out_chunks_skipped, uint64_t *out_vec_blocks,
    uint64_t *out_fastpath_slices, uint64_t *out_flat_reads,
    uint64_t *out_inc_hash_sectors,
    const int fgran_c, const int sbmode_c, const int sq, const int hfn_c,
    const int cmpge_c, const int flat_c, const int ipc_rec_opt_c, const int dense_ptr_c
) {
    const V73Workload *w = sh->w;
    uint64_t ipc_xor = 0, cap_faults = 0, skips = 0, vblks = 0, fp_slices = 0, flat_reads = 0, inc_hash_sec = 0;
    const PackedArena73 *hoisted_spa = (a >= GNO_GT_GEN1_END) ? sh->gen1_pa[1u + (a - GNO_GT_GEN1_END) / 2u] : NULL;
    const int hoisted_spa_has_dense = (hoisted_spa != NULL && hoisted_spa->dense_cnt != 0u) ? 1 : 0;
    for (const VecRingSeg73 *seg = sh->rings[a].head; seg; seg = seg->next) {
        for (uint32_t m = 0; m < seg->count; m++) {
            const GnoGtIpcDesc *d = &seg->descs[m];
            const GnoGtCapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
            if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_GT_CAP_R)) {
                cap_faults++;
                continue;
            }
            const PackedArena73 *spa = sh->gen1_pa[d->sender_asid];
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
                const DensePage73 *sdp = spa_has_dense ? spa->dense_ptr[pg] : NULL;
                if (__builtin_expect(sdp != NULL, 0)) dense_vals_ptr = sdp->vals;
            } else {
                uint16_t sdi = spa_has_dense ? spa->dense_slot[pg] : 0u;
                if (__builtin_expect(sdi != 0u, 0)) dense_vals_ptr = spa->dense_pool[sdi - 1u].vals;
            }
            uint64_t acc;
            if (__builtin_expect(dense_vals_ptr != NULL, 0)) {
                acc = xor_slice64_vec8(key_hi, d->base_key, &dense_vals_ptr[off]);
                vblks += 8ULL;
                if (hfn_c >= 0 && fgran_c == (int)GNO_GT_FILTER_SECTOR64) fp_slices++;
            } else if (fgran_c == (int)GNO_GT_FILTER_SECTOR64 || (fgran_c < 0 && sh->filter_gran == GNO_GT_FILTER_SECTOR64)) {
                acc = ipc_consume_sector64_impl(w, spa, key_hi, d->base_key, shfn, &skips, &vblks, &inc_hash_sec, sbmode_c, eff_sq, hfn_c, cmpge_c, flat_c, ipc_rec_opt_c);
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
                        if (!pa73_sparse_probe_impl(spa, d->base_key + j, &v, shfn, eff_sq, sbmode_c, hfn_c, cmpge_c)) v = rp_base[j];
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
    *out_flat_reads += flat_reads;
    *out_inc_hash_sectors += inc_hash_sec;
}

#define DEFINE_IPC_S64_BM(bname, BM_C, suf, HFN_C, CMPGE_C, FLAT_C, IPC_OPT_C, DENSE_PTR_C) \
static __attribute__((noinline)) void ipc_ring_s64_##bname##_l_##suf(const V73Shared *sh, uint32_t a, uint64_t *ix, uint64_t *cf, uint64_t *sk, uint64_t *vb, uint64_t *fp, uint64_t *fr, uint64_t *ihs) { ipc_consume_ring_impl(sh, a, ix, cf, sk, vb, fp, fr, ihs, (int)GNO_GT_FILTER_SECTOR64, (BM_C), 0, (HFN_C), (CMPGE_C), (FLAT_C), (IPC_OPT_C), (DENSE_PTR_C)); } \
static __attribute__((noinline)) void ipc_ring_s64_##bname##_q_##suf(const V73Shared *sh, uint32_t a, uint64_t *ix, uint64_t *cf, uint64_t *sk, uint64_t *vb, uint64_t *fp, uint64_t *fr, uint64_t *ihs) { ipc_consume_ring_impl(sh, a, ix, cf, sk, vb, fp, fr, ihs, (int)GNO_GT_FILTER_SECTOR64, (BM_C), 1, (HFN_C), (CMPGE_C), (FLAT_C), (IPC_OPT_C), (DENSE_PTR_C)); }

DEFINE_IPC_S64_BM(b4,  (int)GNO_GT_MODE_GT_B4,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1)
DEFINE_IPC_S64_BM(b8,  (int)GNO_GT_MODE_GT_B8,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1)
DEFINE_IPC_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1)
DEFINE_IPC_S64_BM(b4,  (int)GNO_GT_MODE_GT_B4,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1)
DEFINE_IPC_S64_BM(b8,  (int)GNO_GT_MODE_GT_B8,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1)
DEFINE_IPC_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1)

/* Controlled v6.9-v7.1 IPC ablation variants */
DEFINE_IPC_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, fh_dp0,  (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 0)
DEFINE_IPC_S64_BM(b4,  (int)GNO_GT_MODE_GT_B4,  fh_dp0,  (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 0)
DEFINE_IPC_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, fh_i0,   (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 0, 1)
DEFINE_IPC_S64_BM(b4,  (int)GNO_GT_MODE_GT_B4,  fh_i0,   (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 0, 1)
DEFINE_IPC_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, fh_c1f0, (int)GNO_GT_HASH_FIB_HIGH, 1, 0, 1, 1)
DEFINE_IPC_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, fh_c0f1, (int)GNO_GT_HASH_FIB_HIGH, 0, 1, 1, 1)
DEFINE_IPC_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, fh_c0f0, (int)GNO_GT_HASH_FIB_HIGH, 0, 0, 1, 1)

static __attribute__((noinline)) void ipc_ring_gen_cf(const V73Shared *sh, uint32_t a, uint64_t *ix, uint64_t *cf, uint64_t *sk, uint64_t *vb, uint64_t *fp, uint64_t *fr, uint64_t *ihs, int cmpge, int flat, int ipc_opt, int dense_ptr) {
    ipc_consume_ring_impl(sh, a, ix, cf, sk, vb, fp, fr, ihs, -1, 0, -1, -1, cmpge, flat, ipc_opt, dense_ptr);
}

static void exec_phase1_v73(V73Shared *sh, uint32_t a, PackedArena73 *pa) {
    const V73Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    int gate_fired = 0;
    uint32_t bmode = resolve_bmode_v73(sh, 0, &gate_fired);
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
    const PackedArena73 *parent_pa = sh->gen1_pa[parent_idx];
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
        } else if (!dense_ptr && ipc_rec_opt && cmpge && flat && fgran == GNO_GT_FILTER_SECTOR64 && hfn == GNO_GT_HASH_FIB_HIGH && pbmode == GNO_GT_MODE_GT_B16) {
            if (p_quad) ipc_ring_s64_b16_q_fh_dp0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            else        ipc_ring_s64_b16_l_fh_dp0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
        } else if (!dense_ptr && ipc_rec_opt && cmpge && flat && fgran == GNO_GT_FILTER_SECTOR64 && hfn == GNO_GT_HASH_FIB_HIGH && pbmode == GNO_GT_MODE_GT_B4) {
            if (p_quad) ipc_ring_s64_b4_q_fh_dp0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            else        ipc_ring_s64_b4_l_fh_dp0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
        } else if (dense_ptr && !ipc_rec_opt && cmpge && flat && fgran == GNO_GT_FILTER_SECTOR64 && hfn == GNO_GT_HASH_FIB_HIGH && pbmode == GNO_GT_MODE_GT_B16) {
            if (p_quad) ipc_ring_s64_b16_q_fh_i0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            else        ipc_ring_s64_b16_l_fh_i0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
        } else if (dense_ptr && !ipc_rec_opt && cmpge && flat && fgran == GNO_GT_FILTER_SECTOR64 && hfn == GNO_GT_HASH_FIB_HIGH && pbmode == GNO_GT_MODE_GT_B4) {
            if (p_quad) ipc_ring_s64_b4_q_fh_i0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            else        ipc_ring_s64_b4_l_fh_i0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
        } else if (dense_ptr && ipc_rec_opt && fgran == GNO_GT_FILTER_SECTOR64 && hfn == GNO_GT_HASH_FIB_HIGH && pbmode == GNO_GT_MODE_GT_B16) {
            if (cmpge && !flat) {
                if (p_quad) ipc_ring_s64_b16_q_fh_c1f0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
                else        ipc_ring_s64_b16_l_fh_c1f0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            } else if (!cmpge && flat) {
                if (p_quad) ipc_ring_s64_b16_q_fh_c0f1(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
                else        ipc_ring_s64_b16_l_fh_c0f1(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            } else {
                if (p_quad) ipc_ring_s64_b16_q_fh_c0f0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
                else        ipc_ring_s64_b16_l_fh_c0f0(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec);
            }
        } else {
            ipc_ring_gen_cf(sh, a, &ipc_xor, &cap_faults, &ipc_chunks_skipped, &vec_blocks, &ipc_fp_slices, &ipc_flat_reads, &ipc_inc_sec, cmpge, flat, ipc_rec_opt, dense_ptr);
        }
        t_ipc = now_us() - ti0;
    }

    uint32_t expected = predict_recs_v73(sh, a);
    uint32_t safe_exp = expected * 2u;
    uint32_t cap_writes = (w->p1_len[a] * 60u) / 100u + 64u;
    if (safe_exp > cap_writes) safe_exp = cap_writes;
    uint32_t use_quad = resolve_quad_v73(sh);
    if (sh->cfg.probe_step_mode == GNO_GT_PROBE_ADAPTIVE && use_quad) {
        sh->asid_adaptive_quad[a]++;
    }
    pa73_reset(pa, sh->cfg.hash_fn, safe_exp, sh->cfg.promote_thresh, sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad, bmode, (uint32_t)epoch_bm);

    uint32_t tx_gate = 0u;
    int do_pf = resolve_pf_v73(sh, &tx_gate);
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
                else       { if (!use_quad) exec_p1_b16_p4_ll_pf0_m3(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_m3(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_m3(sh, a, pa, parent_pa); }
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
    } else if (!pred_dense && lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_pdf_pd0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_pdf_pd0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_pdf_pd0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_pd0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_pd0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_pd0(sh, a, pa, parent_pa); }
    } else if (!pred_dense && lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_pdf_pd0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_pdf_pd0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_pdf_pd0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_pd0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_pd0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_pd0(sh, a, pa, parent_pa); }
    } else if (pred_dense && !lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_pdf_lbm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_pdf_lbm0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_pdf_lbm0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_lbm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_lbm0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_lbm0(sh, a, pa, parent_pa); }
    } else if (!lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_pdf_lbm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_pdf_lbm0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_pdf_lbm0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_lbm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_lbm0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_lbm0(sh, a, pa, parent_pa); }
    } else if (lazy_bm && !epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_pdf_ebm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_pdf_ebm0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_pdf_ebm0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_ebm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_ebm0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_ebm0(sh, a, pa, parent_pa); }
    } else if (lazy_bm && !epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_pdf_ebm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_pdf_ebm0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_pdf_ebm0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_ebm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_ebm0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_ebm0(sh, a, pa, parent_pa); }
    } else if (!lazy_bm && !epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_pdf_lbm0_ebm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_pdf_lbm0_ebm0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_pdf_lbm0_ebm0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_lbm0_ebm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_lbm0_ebm0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_lbm0_ebm0(sh, a, pa, parent_pa); }
    } else if (!lazy_bm && !epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_pdf_lbm0_ebm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_pdf_lbm0_ebm0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_pdf_lbm0_ebm0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_lbm0_ebm0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_lbm0_ebm0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_lbm0_ebm0(sh, a, pa, parent_pa); }
    } else if (lazy_bm && epoch_bm && !dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_pdf_dp0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_pdf_dp0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_pdf_dp0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_dp0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_dp0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_dp0(sh, a, pa, parent_pa); }
    } else if (lazy_bm && epoch_bm && !dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_pdf_dp0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_pdf_dp0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_pdf_dp0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_dp0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_dp0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_dp0(sh, a, pa, parent_pa); }
    } else if (lazy_bm && epoch_bm && !dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B4 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (!use_quad) exec_p1_b4_p4_ll_pf0_fh_dp0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b4_p4_ql_pf0_fh_dp0(sh, a, pa, parent_pa); else exec_p1_b4_p4_qq_pf0_fh_dp0(sh, a, pa, parent_pa);
    } else if (lazy_bm && epoch_bm && dense_ptr && !dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_pdf_dh0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_pdf_dh0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_pdf_dh0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_dh0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_dh0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_dh0(sh, a, pa, parent_pa); }
    } else if (lazy_bm && epoch_bm && dense_ptr && !dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_pdf_dh0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_pdf_dh0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_pdf_dh0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_dh0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_dh0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_dh0(sh, a, pa, parent_pa); }
    } else if (lazy_bm && epoch_bm && dense_ptr && dense_hot && !dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_pdf_d0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_pdf_d0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_pdf_d0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_d0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_d0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_d0(sh, a, pa, parent_pa); }
    } else if (lazy_bm && epoch_bm && dense_ptr && dense_hot && !dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && !do_pf && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (p_df_spec) { sh->asid_parent_df_spec[a]++; if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_pdf_d0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_pdf_d0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_pdf_d0(sh, a, pa, parent_pa); }
        else           { if (!use_quad) exec_p1_b16_p4_ll_pf0_fh_d0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p4_ql_pf0_fh_d0(sh, a, pa, parent_pa); else exec_p1_b16_p4_qq_pf0_fh_d0(sh, a, pa, parent_pa); }
    } else if (lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16 && !do_pf) {
        dispatched = 1;
        if (cmpge && !flat) {
            if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_c1f0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_c1f0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_c1f0(sh, a, pa, parent_pa);
        } else if (!cmpge && flat) {
            if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_c0f1(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_c0f1(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_c0f1(sh, a, pa, parent_pa);
        } else {
            if (!use_quad) exec_p1_b16_p16_ll_pf0_fh_c0f0(sh, a, pa, parent_pa); else if (!p_quad) exec_p1_b16_p16_ql_pf0_fh_c0f0(sh, a, pa, parent_pa); else exec_p1_b16_p16_qq_pf0_fh_c0f0(sh, a, pa, parent_pa);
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
    sh->asid_ipc_fastpath_slices[a] += ipc_fp_slices;
    sh->asid_flat_root_reads[a] += ipc_flat_reads;
    sh->asid_ipc_inc_hash_sectors[a] += ipc_inc_sec;
    sh->asid_ipc_us[a] += t_ipc;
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
    V73Shared *sh, uint32_t a, PackedArena73 *arena, const PackedArena73 *parent_pa, int do_pf_a, int do_pf_b,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int bmode_c, const int pbmode_c, const int hfn_c,
    const int cmpge_c, const int flat_c, const int ipc_rec_opt_c, const int rec_fast_c, const int dense_ptr_c,
    const int rec_pf_val_all_c
) {
    const V73Workload *w = sh->w;
    const CkptSlab73 *ch = sh->chains[a];
    uint32_t fgran = sh->filter_gran;
    const uint32_t hfn = arena->hfn;
    const uint32_t phfn = parent_pa->hfn;
    const uint32_t b_mask = arena->bucket_mask;
    const uint32_t b_shift = arena->bucket_shift;
    const uint32_t pb_mask = parent_pa->bucket_mask;
    const uint32_t pb_shift = parent_pa->bucket_shift;
    const uint32_t pf_d = sh->cfg.prefetch_dist;
    uint64_t promoted = 0, pass0_skipped = 0, rec_probes_skipped = 0, vec_blocks = 0, rec_pf_b = 0;
    uint64_t pipe_prehash_b = 0, rec_unique_ins = 0, rec_pf_pgs = 0, flat_reads = 0;
    uint64_t rec_b16_ms_b = 0, rec_rev_skips = 0, rec_ver_m4_skips = 0, rec_sr_ver_pages = 0;
    uint64_t rec_bl_commits = 0, rec_dense_rev_skips = 0, rec_ver_df_blks = 0;
    uint64_t rec_pf_dec_batches = 0, rec_pf_val_lines = 0, rec_pf_older_val_lines = 0;
    const int rec_b16 = (sh->cfg.rec_batch16_mode != 0u) ? 1 : 0;

    int can_promote = (sh->cfg.pre_promote_rec && sh->cfg.promote_thresh < 512u &&
                       should_promote_v73(ch->max_pg_dirty_hint, ch->total_recs, ch->active_pages_hint,
                                          sh->cfg.promote_thresh, sh->cfg.skew_mult));

    if (!can_promote) {
        pass0_skipped = 1ULL;
    } else {
        uint16_t pg_cnt[GNO_GT_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_GT_NUM_PAGES];
        uint32_t touched_cnt = 0;
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const VecCkptRec73 *recs = ch->buf + ch->seg_off[s];
            uint32_t len = ch->seg_len[s];
            for (uint32_t i = 0; i < len; i++) {
                uint32_t pg = recs[i].raw_key >> 9;
                if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                pg_cnt[pg]++;
            }
        }
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (should_promote_v73(pg_cnt[pg], ch->total_recs, touched_cnt, sh->cfg.promote_thresh, sh->cfg.skew_mult) &&
                arena->dense_cnt < GNO_GT_MAX_DENSE_POOL) {
                uint32_t idx = arena->dense_cnt;
                DensePage73 *dp = &arena->dense_pool[idx];
                pa73_copy_parent_page(dp->vals, pg, w, parent_pa);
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
    const uint32_t p_bm = (pbmode_c > 0) ? (uint32_t)pbmode_c : parent_pa->bucket_mode;
    const uint32_t p_sh = (p_bm == GNO_GT_MODE_GT_B16) ? 4u : ((p_bm == GNO_GT_MODE_GT_B8) ? 3u : 2u);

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
                    const VecCkptRec73 *recs = ch->buf + ch->seg_off[s];
                    const uint32_t len = ch->seg_len[s];
                    const int is_newest = (s == (int)ch->num_segs - 1);
                    for (uint32_t base = 0u; base < len; base += 64u) {
                        const uint32_t chunk = (len - base < 64u) ? (len - base) : 64u;
                        for (uint32_t k = 0u; k < chunk; k++) rk_buf[k] = recs[base + k].raw_key;
                        uint32_t c = 0u;
                        for (; c + 16u <= chunk; c += 16u) {
                            hash_batch16_fib_high_v73(&rk_buf[c], &bidx_buf[c], b_shift);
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
                                    pa73_rec_put_unique_prehashed_impl(
                                        arena, rk_buf[k], recs[base + k].val, bidx_buf[k],
                                        fgran, is_quad, is_sec64, bmode_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                                }
                                rec_pf_dec_batches++;
                                rec_pf_val_lines += (uint64_t)chunk;
                            } else {
                                for (uint32_t k = 0u; k < chunk; k++) {
                                    pa73_rec_put_unique_prehashed_impl(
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
                                        rec_rev_skips += (uint64_t)pa73_rec_put_if_absent_prehashed_impl(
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
                                        rec_rev_skips += (uint64_t)pa73_rec_put_if_absent_prehashed_impl(
                                            arena, rk_buf[k], recs[base + k].val, bidx_buf[k],
                                            fgran, is_quad, is_sec64, bmode_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                                    }
                                    rec_pf_dec_batches++;
                                }
                            } else {
                                for (uint32_t k = 0u; k < chunk; k++) {
                                    rec_rev_skips += (uint64_t)pa73_rec_put_if_absent_prehashed_impl(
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
                    const VecCkptRec73 *recs = ch->buf + ch->seg_off[s];
                    const uint32_t len = ch->seg_len[s];
                    if (s == (int)ch->num_segs - 1) {
                        for (uint32_t i = 0; i < len; i++) {
                            pa73_rec_put_unique_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                        }
                        rec_unique_ins += (uint64_t)len;
                    } else {
                        for (uint32_t i = 0; i < len; i++) {
                            rec_rev_skips += (uint64_t)pa73_rec_put_if_absent_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                        }
                    }
                }
            }
        } else if (sh->cfg.unique_rec_fastpath != 0u && ch->num_segs == 1u) {
            const VecCkptRec73 *recs = ch->buf + ch->seg_off[0];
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
                        hash_batch16_fib_high_v73(&rk_buf[c], &bidx_buf[c], b_shift);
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
                            pa73_rec_put_unique_prehashed_impl(
                                arena, rk_buf[k], recs[base + k].val, bidx_buf[k],
                                fgran, is_quad, is_sec64, bmode_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                        }
                    } else {
                        for (uint32_t k = 0u; k < chunk; k++) {
                            pa73_rec_put_unique_prehashed_impl(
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
                            uint32_t bi = hash_bucket_v73_c(prk, b_mask, b_shift, hfn, a_sh, hfn_c);
                            __builtin_prefetch(&arena->slab->key_gen[bi << a_sh], 1, 2);
                        }
                        pa73_rec_put_unique_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                    }
                } else {
                    for (uint32_t i = 0; i < len; i++) {
                        pa73_rec_put_unique_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                    }
                }
                rec_unique_ins += (uint64_t)len;
            }
        } else if (do_pf_a && ch->total_recs >= GNO_GT_REC_PF_MIN_RECS) {
            rec_pf_b++;
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const VecCkptRec73 *recs = ch->buf + ch->seg_off[s];
                uint32_t len = ch->seg_len[s];
                uint32_t pf_lim = (len > pf_d) ? (len - pf_d) : 0u;
                for (uint32_t i = 0; i < len; i++) {
                    if (i < pf_lim) {
                        uint32_t prk = recs[i + pf_d].raw_key;
                        uint32_t bi = hash_bucket_v73_c(prk, b_mask, b_shift, hfn, a_sh, hfn_c);
                        __builtin_prefetch(&arena->slab->key_gen[bi << a_sh], 1, 2);
                    }
                    pa73_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                }
            }
        } else {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const VecCkptRec73 *recs = ch->buf + ch->seg_off[s];
                uint32_t len = ch->seg_len[s];
                for (uint32_t i = 0; i < len; i++) {
                    pa73_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                }
            }
        }
    } else {
        if (rec_fast_c && ch->num_segs >= 1u) {
            /* v7.0 Dense-Hybrid Multi-Segment Reverse-Order Skip-on-Hit Replay:
             * Newest segment writes dense vals + sets dp->dirty_bm bit (sparse uses unique insert);
             * older segments skip dense writes if dp->dirty_bm bit is already set (sparse uses if_absent). */
            for (int s = (int)ch->num_segs - 1; s >= 0; s--) {
                const VecCkptRec73 *recs = ch->buf + ch->seg_off[s];
                const uint32_t len = ch->seg_len[s];
                if (s == (int)ch->num_segs - 1) {
                    uint64_t sparse_unique = 0;
                    for (uint32_t i = 0; i < len; i++) {
                        uint32_t rk = recs[i].raw_key;
                        DensePage73 *dp = dense_ptr_c
                            ? arena->dense_ptr[rk >> 9]
                            : (arena->dense_slot[rk >> 9] ? &arena->dense_pool[arena->dense_slot[rk >> 9] - 1u] : NULL);
                        if (dp != NULL) {
                            uint32_t off = rk & 511u;
                            dp->vals[off] = recs[i].val;
                            dp->dirty_bm[off >> 6] |= (1ULL << (off & 63u));
                        } else {
                            pa73_rec_put_unique_impl(arena, rk, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, 1, &rec_bl_commits);
                            sparse_unique++;
                        }
                    }
                    rec_unique_ins += sparse_unique;
                } else {
                    for (uint32_t i = 0; i < len; i++) {
                        uint32_t rk = recs[i].raw_key;
                        DensePage73 *dp = dense_ptr_c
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
                            rec_rev_skips += (uint64_t)pa73_rec_put_if_absent_impl(arena, rk, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, 1, &rec_bl_commits);
                        }
                    }
                }
            }
        } else if (ipc_rec_opt_c && ch->num_segs == 1u) {
            /* v6.9 Dense-Hybrid Single-Segment Unique Replay */
            const VecCkptRec73 *recs = ch->buf + ch->seg_off[0];
            uint32_t len = ch->seg_len[0];
            uint64_t sparse_unique = 0;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t rk = recs[i].raw_key;
                uint16_t di = arena->dense_slot[rk >> 9];
                if (di != 0u) {
                    arena->dense_pool[di - 1u].vals[rk & 511u] = recs[i].val;
                } else {
                    pa73_rec_put_unique_impl(arena, rk, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                    sparse_unique++;
                }
            }
            rec_unique_ins += sparse_unique;
        } else {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const VecCkptRec73 *recs = ch->buf + ch->seg_off[s];
                uint32_t len = ch->seg_len[s];
                for (uint32_t i = 0; i < len; i++) {
                    uint32_t rk = recs[i].raw_key;
                    uint16_t di = arena->dense_slot[rk >> 9];
                    if (di != 0u) arena->dense_pool[di - 1u].vals[rk & 511u] = recs[i].val;
                    else pa73_rec_put_impl(arena, rk, recs[i].val, fgran, hfn, is_quad, is_sec64, bmode_c, hfn_c, cmpge_c, rec_fast_c, &rec_bl_commits);
                }
            }
        }
    }

    uint64_t rxor = 0;
    uint64_t kbuf[8], vbuf[8];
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
                    flush_rec_vec8(ks, vs, &rxor, &vec_blocks);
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
            for (uint32_t k = 0; k < 64u; k += 2u) {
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
                                    a_bi[s] = hash_bucket_v73_c(rks[s], b_mask, b_shift, hfn, a_sh, hfn_c);
                                    __builtin_prefetch(&arena->slab->key_gen[a_bi[s] << a_sh], 0, 2);
                                }
                                p_need[s] = (psbm & sbits[s]) ? 1u : 0u;
                                if (p_need[s]) {
                                    p_bi[s] = hash_bucket_v73_c(rks[s], pb_mask, pb_shift, phfn, p_sh, hfn_c);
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
                                    found = pa73_sparse_probe_prehashed_impl(arena, rk, &v, is_quad, bmode_c, a_bi[s], cmpge_c);
                                } else if (a_sbm & bit) {
                                    rec_probes_skipped++;
                                }
                                if (!found) {
                                    if (p_need[s]) {
                                        if (!pa73_sparse_probe_prehashed_impl(parent_pa, rk, &v, parent_quad, pbmode_c, p_bi[s], cmpge_c)) {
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
                                    found = pa73_sparse_probe_impl(arena, rk, &v, hfn, is_quad, bmode_c, hfn_c, cmpge_c);
                                } else if (a_sbm & bit) {
                                    rec_probes_skipped++;
                                }
                                if (!found) {
                                    if (psbm & sbit) {
                                        if (!pa73_sparse_probe_impl(parent_pa, rk, &v, phfn, parent_quad, pbmode_c, hfn_c, cmpge_c)) {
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
                flush_rec_vec8(ks, vs, &rxor, &vec_blocks);
            }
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
                            a_bi[s] = hash_bucket_v73_c(rks[s], b_mask, b_shift, hfn, a_sh, hfn_c);
                            __builtin_prefetch(&arena->slab->key_gen[a_bi[s] << a_sh], 0, 2);
                        }
                        p_need[s] = (!p_is_dense && (psbm & sbits[s])) ? 1u : 0u;
                        if (p_need[s]) {
                            p_bi[s] = hash_bucket_v73_c(rks[s], pb_mask, pb_shift, phfn, p_sh, hfn_c);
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
                            found = pa73_sparse_probe_prehashed_impl(arena, rk, &v, is_quad, bmode_c, a_bi[s], cmpge_c);
                        } else if (a_sbm & bit) {
                            rec_probes_skipped++;
                        }
                        if (!found) {
                            if (p_is_dense) {
                                v = base_ptr[off];
                            } else if (p_need[s]) {
                                if (!pa73_sparse_probe_prehashed_impl(parent_pa, rk, &v, parent_quad, pbmode_c, p_bi[s], cmpge_c)) {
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
                            found = pa73_sparse_probe_impl(arena, rk, &v, hfn, is_quad, bmode_c, hfn_c, cmpge_c);
                        } else if (a_sbm & bit) {
                            rec_probes_skipped++;
                        }
                        if (!found) {
                            if (p_is_dense) {
                                v = base_ptr[off];
                            } else if (psbm & sbit) {
                                if (!pa73_sparse_probe_impl(parent_pa, rk, &v, phfn, parent_quad, pbmode_c, hfn_c, cmpge_c)) {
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
}

#define DEFINE_REC_S64_PAIR(name, BM_C, PBM_C, suf, HFN_C, CMPGE_C, FLAT_C, IPC_REC_OPT_C, REC_FAST_C, DENSE_PTR_C, REC_PF_VAL_ALL_C) \
static __attribute__((noinline)) void rec_##name##_ll_##suf(V73Shared *sh, uint32_t a, PackedArena73 *ar, const PackedArena73 *p, int dpa, int dpb) { recover_asid_body_impl(sh, a, ar, p, dpa, dpb, 0, 0, 1, (BM_C), (PBM_C), (HFN_C), (CMPGE_C), (FLAT_C), (IPC_REC_OPT_C), (REC_FAST_C), (DENSE_PTR_C), (REC_PF_VAL_ALL_C)); } \
static __attribute__((noinline)) void rec_##name##_ql_##suf(V73Shared *sh, uint32_t a, PackedArena73 *ar, const PackedArena73 *p, int dpa, int dpb) { recover_asid_body_impl(sh, a, ar, p, dpa, dpb, 1, 0, 1, (BM_C), (PBM_C), (HFN_C), (CMPGE_C), (FLAT_C), (IPC_REC_OPT_C), (REC_FAST_C), (DENSE_PTR_C), (REC_PF_VAL_ALL_C)); } \
static __attribute__((noinline)) void rec_##name##_qq_##suf(V73Shared *sh, uint32_t a, PackedArena73 *ar, const PackedArena73 *p, int dpa, int dpb) { recover_asid_body_impl(sh, a, ar, p, dpa, dpb, 1, 1, 1, (BM_C), (PBM_C), (HFN_C), (CMPGE_C), (FLAT_C), (IPC_REC_OPT_C), (REC_FAST_C), (DENSE_PTR_C), (REC_PF_VAL_ALL_C)); }

DEFINE_REC_S64_PAIR(b4_p4,   (int)GNO_GT_MODE_GT_B4,  (int)GNO_GT_MODE_GT_B4,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b8_p8,   (int)GNO_GT_MODE_GT_B8,  (int)GNO_GT_MODE_GT_B8,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b4_p4,   (int)GNO_GT_MODE_GT_B4,  (int)GNO_GT_MODE_GT_B4,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b8_p8,   (int)GNO_GT_MODE_GT_B8,  (int)GNO_GT_MODE_GT_B8,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1)

/* Specialized B16/B4+FH ablation variants for recovery (including v7.3 rv0, v7.1 dp0, v7.0 rf0, and v6.9 i0 baselines) */
DEFINE_REC_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, fh_rv0,  (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 0)
DEFINE_REC_S64_PAIR(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  fh_rv0,  (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 0)
DEFINE_REC_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, fh_dp0,  (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 0, 1)
DEFINE_REC_S64_PAIR(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  fh_dp0,  (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 0, 1)
DEFINE_REC_S64_PAIR(b4_p4,   (int)GNO_GT_MODE_GT_B4,  (int)GNO_GT_MODE_GT_B4,  fh_dp0,  (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 0, 1)
DEFINE_REC_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, fh_rf0,  (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 0, 1, 1)
DEFINE_REC_S64_PAIR(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  fh_rf0,  (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 0, 1, 1)
DEFINE_REC_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, fh_i0,   (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 0, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p4,  (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B4,  fh_i0,   (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 0, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, fh_c1f0, (int)GNO_GT_HASH_FIB_HIGH, 1, 0, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, fh_c0f1, (int)GNO_GT_HASH_FIB_HIGH, 0, 1, 1, 1, 1, 1)
DEFINE_REC_S64_PAIR(b16_p16, (int)GNO_GT_MODE_GT_B16, (int)GNO_GT_MODE_GT_B16, fh_c0f0, (int)GNO_GT_HASH_FIB_HIGH, 0, 0, 1, 1, 1, 1)

static __attribute__((noinline)) void rec_gen_cf(V73Shared *sh, uint32_t a, PackedArena73 *ar, const PackedArena73 *p, int dpa, int dpb, int q, int pq, int cmpge, int flat, int ipc_rec_opt, int rec_fast, int dense_ptr, int rec_pf_val_all) {
    recover_asid_body_impl(sh, a, ar, p, dpa, dpb, q, pq, 0, 0, 0, -1, cmpge, flat, ipc_rec_opt, rec_fast, dense_ptr, rec_pf_val_all);
}

static void recover_asid_v73(V73Shared *sh, uint32_t a, PackedArena73 *arena) {
    uint32_t parent_idx = (a >= GNO_GT_GEN1_END) ? (1u + (a - GNO_GT_GEN1_END) / 2u) : a;
    const PackedArena73 *parent_pa = sh->gen1_pa[parent_idx];
    uint32_t use_quad = resolve_quad_v73(sh);
    int gate_fired = 0;
    uint32_t bmode = resolve_bmode_v73(sh, 0, &gate_fired);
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
    pa73_reset(arena, sh->cfg.hash_fn, sh->chains[a]->total_recs, sh->cfg.promote_thresh,
               sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad, bmode, sh->cfg.epoch_slot_bm_mode);

    uint32_t dummy_gate = 0u;
    int exec_do_pf = resolve_pf_v73(sh, &dummy_gate);
    int do_pf_a = 0, do_pf_b = 0;
    resolve_rec_pf_v73(sh, sh->chains[a]->total_recs, exec_do_pf, &do_pf_a, &do_pf_b);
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
    } else if (!rec_pf_val_all && dense_ptr && rec_fast && ipc_rec_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (!use_quad) rec_b16_p16_ll_fh_rv0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p16_ql_fh_rv0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p16_qq_fh_rv0(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
    } else if (!rec_pf_val_all && dense_ptr && rec_fast && ipc_rec_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (!use_quad) rec_b16_p4_ll_fh_rv0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p4_ql_fh_rv0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p4_qq_fh_rv0(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
    } else if (rec_pf_val_all && !dense_ptr && rec_fast && ipc_rec_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (!use_quad) rec_b16_p16_ll_fh_dp0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p16_ql_fh_dp0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p16_qq_fh_dp0(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
    } else if (!dense_ptr && rec_fast && ipc_rec_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (!use_quad) rec_b16_p4_ll_fh_dp0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p4_ql_fh_dp0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p4_qq_fh_dp0(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
    } else if (!dense_ptr && rec_fast && ipc_rec_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B4 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (!use_quad) rec_b4_p4_ll_fh_dp0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b4_p4_ql_fh_dp0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b4_p4_qq_fh_dp0(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
    } else if (dense_ptr && !rec_fast && ipc_rec_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (!use_quad) rec_b16_p16_ll_fh_rf0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p16_ql_fh_rf0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p16_qq_fh_rf0(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
    } else if (dense_ptr && !rec_fast && ipc_rec_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (!use_quad) rec_b16_p4_ll_fh_rf0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p4_ql_fh_rf0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p4_qq_fh_rf0(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
    } else if (dense_ptr && rec_fast && !ipc_rec_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (!use_quad) rec_b16_p16_ll_fh_i0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p16_ql_fh_i0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p16_qq_fh_i0(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
    } else if (dense_ptr && rec_fast && !ipc_rec_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B4) {
        dispatched = 1;
        if (!use_quad) rec_b16_p4_ll_fh_i0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p4_ql_fh_i0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p4_qq_fh_i0(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
    } else if (dense_ptr && rec_fast && ipc_rec_opt && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH && bmode == GNO_GT_MODE_GT_B16 && pbmode == GNO_GT_MODE_GT_B16) {
        dispatched = 1;
        if (cmpge && !flat) {
            if (!use_quad) rec_b16_p16_ll_fh_c1f0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p16_ql_fh_c1f0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p16_qq_fh_c1f0(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
        } else if (!cmpge && flat) {
            if (!use_quad) rec_b16_p16_ll_fh_c0f1(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p16_ql_fh_c0f1(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p16_qq_fh_c0f1(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
        } else {
            if (!use_quad) rec_b16_p16_ll_fh_c0f0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else if (!pq) rec_b16_p16_ql_fh_c0f0(sh, a, arena, parent_pa, do_pf_a, do_pf_b); else rec_b16_p16_qq_fh_c0f0(sh, a, arena, parent_pa, do_pf_a, do_pf_b);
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
    PackedArena73    gen1_bank[GNO_GT_GEN1_END];
    PackedArena73    worker_arenas[GNO_GT_MAX_WORKERS];
    CkptSlab73       ckpt_slabs[GNO_GT_NUM_ASIDS];
    uint32_t         n_spawned;
    int              initialized;
    _Atomic int      shutdown;
    _Atomic uint64_t job_epoch;
    _Atomic uint32_t job_kind;
    _Atomic uint32_t active_workers;
    _Atomic uint32_t workers_done;
    V73Shared       *cur_sh;
} GnoGtPool73;

static GnoGtPool73 g_pool73;
