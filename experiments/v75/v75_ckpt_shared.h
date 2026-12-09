#ifndef GNO_V75_CKPT_SHARED_H
#define GNO_V75_CKPT_SHARED_H

/* GPU-Native OS v7.3 (`GNO-PHB16`): Branchless Lazy Dense Bitmap + 4 KiB L1-Resident Epoch Slot Bitmap
 * building directly on v7.1 (`GNO-DPTR16`): Specialized Exec, IPC, Checkpoint & Recovery
 * with Direct Dense Page Pointer Table (`dense_ptr_mode`), Cold-Outlined Epoch Mark,
 * Decoupled Phase-A Recovery Prefetch (`rec_pf_decoupled_mode`), and m4-First Phase-B Verification */
static void vec_ckpt_emit(CkptSlab75 *c, PackedArena75 *pa, uint32_t rho_thresh_pct) {
    if (pa->dense_cnt != 0u) {
        pa75_sync_dense_meta(pa);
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
            DensePage75 *dp = &pa->dense_pool[i];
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
        ckpt75_slab_ensure(c, k_unique + 1u);
        VecCkptRec74 *buf = c->buf;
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
                DensePage75 *dp = &pa->dense_pool[i];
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
        ckpt75_slab_ensure(c, base_off + k_epoch + 1u);
        VecCkptRec74 *buf = c->buf + base_off;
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
                DensePage75 *dp = &pa->dense_pool[i];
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
                memset(pa->legacy_epoch_stamp, 0, PACKED75_CAP * sizeof(uint32_t));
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
        DensePage75 *dp = &pa->dense_pool[i];
        memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
        dp->epoch_cnt = 0;
    }
}

typedef struct __attribute__((aligned(64))) {
    const V75Workload *w;
    GnoGtConfig        cfg;
    uint32_t           mode;
    uint32_t           filter_gran;
    PackedArena75     *gen1_pa[GNO_GT_GEN1_END];
    CkptSlab75        *chains[GNO_GT_NUM_ASIDS];
    GnoGtCapEntry     *caps[GNO_GT_GEN1_END];
    uint32_t           cap_cnt[GNO_GT_GEN1_END];
    VecRing74          rings[GNO_GT_NUM_ASIDS];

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
    /* v7.3 GNO-PHB16 telemetry */
    uint64_t           asid_pred_dense_ops[GNO_GT_NUM_ASIDS];
    uint64_t           asid_pred_dense_batches[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_pf_older_val_lines[GNO_GT_NUM_ASIDS];
    uint64_t           asid_perm_elide_dense_ops[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_phb_pf_blks[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_phb_hoisted_vecs[GNO_GT_NUM_ASIDS];
    /* v7.5 GNO-HDPR16 telemetry */
    uint64_t           asid_ipc_hoisted_vecs[GNO_GT_NUM_ASIDS];
    uint64_t           asid_exec_hoisted_vecs[GNO_GT_NUM_ASIDS];
    uint64_t           asid_exec_comb_sbm_skips[GNO_GT_NUM_ASIDS];
    uint64_t           asid_rec_deferred_promos[GNO_GT_NUM_ASIDS];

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
} V75Shared;

static inline uint32_t predict_recs_v75(const V75Shared *sh, uint32_t asid) {
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 2048u;
    double avg_dirty = (double)atomic_load_explicit(&sh->p0_dirty_sum, memory_order_relaxed) / (double)done;
    double ratio = (double)sh->w->p1_len[asid] / (double)(sh->w->p0_len[1] ? sh->w->p0_len[1] : 1u);
    double pred = avg_dirty * pow(ratio > 0.1 ? ratio : 0.1, 0.85) * ((double)sh->cfg.headroom_pct / 100.0);
    return (uint32_t)pred + 64u;
}

static inline uint32_t resolve_quad_v75(const V75Shared *sh) {
    if (sh->cfg.probe_step_mode == GNO_GT_PROBE_LINEAR) return 0u;
    if (sh->cfg.probe_step_mode == GNO_GT_PROBE_QUAD) return 1u;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 0u;
    uint64_t avg_active = atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
    return (avg_active < 640ULL) ? 1u : 0u;
}

static inline uint32_t resolve_bmode_v75(const V75Shared *sh, int is_phase0, int *out_gate_triggered) {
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

static inline int resolve_pf_v75(const V75Shared *sh, uint32_t *out_tx_gate_pages) {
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

static inline void resolve_rec_pf_v75(const V75Shared *sh, uint32_t total_recs, int exec_do_pf,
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

static inline void dag_enqueue_v75(V75Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

typedef struct __attribute__((aligned(16))) {
    uint32_t raw_key;
    uint32_t slot_ex;
    uint64_t old_val;
} VecUndo75;
_Static_assert(sizeof(VecUndo75) == 16u, "VecUndo75 must be 16 bytes");


#endif /* GNO_V75_CKPT_SHARED_H */
