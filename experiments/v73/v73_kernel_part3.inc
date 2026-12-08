
static inline uint32_t pa73_total_unique_dirty(PackedArena73 *pa) {
    if (pa->dense_lazy_meta && pa->dense_cnt > 0u) pa73_sync_dense_counts(pa);
    uint32_t total = 0;
    if (pa->dense_cnt == 0u) return pa->count;
    for (uint32_t i = 0; i < pa->count; i++) {
        uint32_t rk = pa73_slot_key(pa, pa->dirty_slots[i]);
        if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) total++;
    }
    for (uint32_t i = 0; i < pa->dense_cnt; i++) total += pa->dense_pool[i].dirty_cnt;
    return total;
}

static inline size_t pa73_bucket_table_bytes(const PackedArena73 *pa) {
    return (size_t)(pa->bucket_mask + 1u) << (pa->is_w16 ? 8u : 7u);
}

typedef struct Commute16RingSeg {
    GnoCommute16IpcDesc     *descs;
    uint32_t              count;
    struct Commute16RingSeg *next;
} Commute16RingSeg;

typedef struct {
    Commute16RingSeg *head;
    Commute16RingSeg *tail;
    uint32_t       seg_cap;
} Commute16Ring;

static void commute16_ring_init(Commute16Ring *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    Commute16RingSeg *s = (Commute16RingSeg *)calloc(1, sizeof(Commute16RingSeg));
    s->descs = (GnoCommute16IpcDesc *)malloc(r->seg_cap * sizeof(GnoCommute16IpcDesc));
    r->head = r->tail = s;
}

static inline void commute16_ring_push(Commute16Ring *r, const GnoCommute16IpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        Commute16RingSeg *ns = (Commute16RingSeg *)calloc(1, sizeof(Commute16RingSeg));
        ns->descs = (GnoCommute16IpcDesc *)malloc(r->seg_cap * sizeof(GnoCommute16IpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}

static void commute16_ring_free(Commute16Ring *r) {
    Commute16RingSeg *s = r->head;
    while (s) { Commute16RingSeg *nx = s->next; free(s->descs); free(s); s = nx; }
}

typedef struct __attribute__((aligned(64))) {
    GnoCommute16IpcDesc *descs;
    uint32_t          cap;
    uint32_t          count;
    uint64_t          malloc_calls;
} Commute16FlatRing;

static void commute16_flat_ring_init(Commute16FlatRing *r, uint32_t init_cap) {
    memset(r, 0, sizeof(*r));
    void *mem = NULL;
    if (posix_memalign(&mem, 64u, (size_t)init_cap * sizeof(GnoCommute16IpcDesc)) != 0 || !mem) abort();
    r->descs = (GnoCommute16IpcDesc *)mem;
    r->cap = init_cap;
    r->count = 0u;
    r->malloc_calls = 0ULL;
}

static inline void commute16_flat_ring_push(Commute16FlatRing *r, const GnoCommute16IpcDesc *d) {
    if (__builtin_expect(r->count >= r->cap, 0)) {
        uint32_t new_cap = r->cap ? (r->cap * 2u) : GNO_COMMUTE16_IPC_INIT_CAP;
        void *nmem = NULL;
        if (posix_memalign(&nmem, 64u, (size_t)new_cap * sizeof(GnoCommute16IpcDesc)) != 0 || !nmem) abort();
        if (r->count > 0u) memcpy(nmem, r->descs, (size_t)r->count * sizeof(GnoCommute16IpcDesc));
        free(r->descs);
        r->descs = (GnoCommute16IpcDesc *)nmem;
        r->cap = new_cap;
        r->malloc_calls++;
    }
    r->descs[r->count++] = *d;
}

static void commute16_flat_ring_free(Commute16FlatRing *r) {
    free(r->descs);
    memset(r, 0, sizeof(*r));
}

typedef struct {
    uint32_t off_recs; /* multiple of 16 -> 64B aligned in keys[], 128B aligned in vals[] */
    uint32_t len;
} Commute16CkptSeg;

typedef struct __attribute__((aligned(64))) {
    uint32_t *keys;         /* 64B-aligned, cap_recs + 16 elements (4 B/rec) */
    uint64_t *vals;         /* 64B-aligned, cap_recs + 16 elements (8 B/rec) */
    uint32_t  cap_recs;
    uint32_t  used_recs;
    uint64_t  slab_allocs;
    uint64_t  malloc_calls;
} CkptSlab73;

static void ckpt_slab73_init(CkptSlab73 *s, uint32_t init_recs) {
    memset(s, 0, sizeof(*s));
    void *km = NULL, *vm = NULL;
    size_t kbytes = (size_t)(init_recs + GNO_COMMUTE16_CKPT_TAIL_PAD) * sizeof(uint32_t);
    size_t vbytes = (size_t)(init_recs + GNO_COMMUTE16_CKPT_TAIL_PAD) * sizeof(uint64_t);
    if (posix_memalign(&km, 64u, kbytes) != 0 || km == NULL) abort();
    if (posix_memalign(&vm, 64u, vbytes) != 0 || vm == NULL) abort();
    memset((uint32_t *)km + init_recs, 0, GNO_COMMUTE16_CKPT_TAIL_PAD * sizeof(uint32_t));
    memset((uint64_t *)vm + init_recs, 0, GNO_COMMUTE16_CKPT_TAIL_PAD * sizeof(uint64_t));
    s->keys = (uint32_t *)km;
    s->vals = (uint64_t *)vm;
    s->cap_recs = init_recs;
    s->used_recs = 0u;
}

static void ckpt_slab73_free(CkptSlab73 *s) {
    free(s->keys);
    free(s->vals);
    memset(s, 0, sizeof(*s));
}

static inline uint32_t ckpt_slab73_alloc(CkptSlab73 *s, uint32_t n_recs) {
    uint32_t need    = (n_recs ? n_recs : 1u);
    uint32_t aligned = (need + 15u) & ~15u; /* 16-rec alignment: 64B in keys[], 128B in vals[] */
    if (__builtin_expect(s->used_recs + aligned > s->cap_recs, 0)) {
        uint32_t new_cap = s->cap_recs ? (s->cap_recs * 2u) : GNO_COMMUTE16_CKPT_INIT_RECS;
        while (new_cap < s->used_recs + aligned) new_cap *= 2u;
        void *nk = NULL, *nv = NULL;
        if (posix_memalign(&nk, 64u, (size_t)(new_cap + GNO_COMMUTE16_CKPT_TAIL_PAD) * sizeof(uint32_t)) != 0 || !nk) abort();
        if (posix_memalign(&nv, 64u, (size_t)(new_cap + GNO_COMMUTE16_CKPT_TAIL_PAD) * sizeof(uint64_t)) != 0 || !nv) abort();
        if (s->used_recs > 0u) {
            memcpy(nk, s->keys, (size_t)s->used_recs * sizeof(uint32_t));
            memcpy(nv, s->vals, (size_t)s->used_recs * sizeof(uint64_t));
        }
        memset((uint32_t *)nk + new_cap, 0, GNO_COMMUTE16_CKPT_TAIL_PAD * sizeof(uint32_t));
        memset((uint64_t *)nv + new_cap, 0, GNO_COMMUTE16_CKPT_TAIL_PAD * sizeof(uint64_t));
        free(s->keys);
        free(s->vals);
        s->keys = (uint32_t *)nk;
        s->vals = (uint64_t *)nv;
        s->cap_recs = new_cap;
        s->malloc_calls++;
    }
    uint32_t off = s->used_recs;
    s->used_recs += aligned;
    s->slab_allocs++;
    return off;
}

typedef struct {
    CkptSlab73     *slab;
    Commute16CkptSeg  segs[GNO_COMMUTE16_NUM_CKPTS + 1u];
    uint32_t        num_segs;
    uint32_t        total_recs;
    uint32_t        max_pg_dirty_hint;
    uint32_t        active_pages_hint;
    uint64_t        compactions;
    uint64_t        written_bytes;
} Commute16CkptChain;

static void commute16_ckpt_reset(Commute16CkptChain *c) {
    if (c->slab) c->slab->used_recs = 0u;
    c->num_segs = 0; c->total_recs = 0; c->max_pg_dirty_hint = 0; c->active_pages_hint = 0;
}

static void commute16_ckpt_emit(Commute16CkptChain *c, PackedArena73 *pa, uint32_t rho_thresh_pct) {
    if (pa->dense_lazy_meta && pa->dense_cnt > 0u) pa73_sync_dense_counts(pa);
    uint32_t k_unique = 0, k_epoch = 0;
    if (pa->dense_cnt == 0u) {
        k_unique = pa->count;
        k_epoch = pa->epoch_cnt;
    } else {
        for (uint32_t i = 0; i < pa->count; i++) {
            uint32_t rk = pa73_slot_key(pa, pa->dirty_slots[i]);
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_unique++;
        }
        for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
            uint32_t rk = pa73_slot_key(pa, pa->epoch_slots[i]);
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_epoch++;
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
        c->slab->used_recs = 0u;
        c->num_segs = 0; c->total_recs = 0;
        uint32_t off_recs = ckpt_slab73_alloc(c->slab, k_unique);
        uint32_t * __restrict kbuf = c->slab->keys + off_recs;
        uint64_t * __restrict vbuf = c->slab->vals + off_recs;
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t sl = pa->dirty_slots[i];
                kbuf[idx] = pa73_slot_key(pa, sl);
                vbuf[idx] = pa73_slot_val(pa, sl);
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t sl = pa->dirty_slots[i];
                uint32_t rk = pa73_slot_key(pa, sl);
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    kbuf[idx] = rk; vbuf[idx] = pa73_slot_val(pa, sl); idx++;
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
                        kbuf[idx] = (pg << 9) | off; vbuf[idx] = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->segs[0].off_recs = off_recs; c->segs[0].len = idx; c->num_segs = 1u; c->total_recs = idx;
        c->max_pg_dirty_hint = pa->max_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->compactions++;
        c->written_bytes += (uint64_t)idx * GNO_COMMUTE16_CKPT_REC_BYTES;
    } else {
        uint32_t off_recs = ckpt_slab73_alloc(c->slab, k_epoch);
        uint32_t * __restrict kbuf = c->slab->keys + off_recs;
        uint64_t * __restrict vbuf = c->slab->vals + off_recs;
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t sl = pa->epoch_slots[i];
                kbuf[idx] = pa73_slot_key(pa, sl);
                vbuf[idx] = pa73_slot_val(pa, sl);
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t sl = pa->epoch_slots[i];
                uint32_t rk = pa73_slot_key(pa, sl);
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    kbuf[idx] = rk; vbuf[idx] = pa73_slot_val(pa, sl); idx++;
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
                        kbuf[idx] = (pg << 9) | off; vbuf[idx] = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->segs[c->num_segs].off_recs = off_recs; c->segs[c->num_segs].len = idx; c->num_segs++;
        c->total_recs += idx;
        c->max_pg_dirty_hint += pa->max_epoch_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->written_bytes += (uint64_t)idx * GNO_COMMUTE16_CKPT_REC_BYTES;
    }

    if (pa->epoch_cnt > 0u) {
        pa->epoch_gen++;
        if (pa->epoch_gen == 0u) {
            if (pa->is_w16) {
                Bucket16_73 *b16 = (Bucket16_73 *)pa->bucket_mem;
                for (uint32_t i = 0; i < PACKED70_NUM_BUCKETS16; i++) memset(b16[i].epoch_stamp, 0, sizeof(b16[i].epoch_stamp));
            } else {
                Bucket8_73 *b8 = (Bucket8_73 *)pa->bucket_mem;
                for (uint32_t i = 0; i < PACKED70_NUM_BUCKETS8; i++) memset(b8[i].epoch_stamp, 0, sizeof(b8[i].epoch_stamp));
            }
            pa->epoch_gen = 1u;
        }
        pa->epoch_cnt = 0;
        for (uint32_t i = 0; i < pa->touched_cnt; i++) pa->emeta[pa->touched_pages[i]].epoch_cnt = 0u;
    }
    pa->max_epoch_pg_dirty = 0;
    for (uint32_t i = 0; i < pa->dense_cnt; i++) {
        DensePage73 *dp = &pa->dense_pool[i];
        memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
        dp->epoch_cnt = 0;
    }
}

typedef struct {
    const V73Workload *w;
    GnoCommute16Config    cfg;
    uint32_t           mode;
    uint32_t           filter_gran;
    uint32_t           is_w16;
    uint32_t           adapt_pf_mode;
    uint32_t           rec_m4;
    uint32_t           union_filter_mode;
    uint32_t           read_hash_mode;
    uint32_t           ipc_ring_mode;
    uint32_t           rw_split_mode;
    uint32_t           rec_ver_pf_mode;
    uint32_t           opt_promo_dense_mode;
    uint32_t           vec_write_hash_mode;
    uint32_t           cmpge_probe_mode;
    uint32_t           dense_fast_mode;
    uint32_t           rec_ilp2_mode;
    uint32_t           stream_rw_mode;
    uint32_t           dense_lazy_meta_mode;
    uint32_t           rec_stream_mode;
    uint32_t simd_rwhaz_mode;
    uint32_t epoch_only_bm_mode;
    uint32_t rec_dense_ptr_mode;
    uint32_t p0_simd_rw_mode;
    uint32_t ipc_rec_batch_mode;
    uint32_t telem_adapt_mode;
    uint32_t mask_rw_mode;
    uint32_t rec_commute_mode;
    uint32_t dense_hot_loop_mode;
    uint32_t           eff_promote_thresh;
    PackedArena73     *gen1_pa[GNO_COMMUTE16_GEN1_END];
    GnoCommute16CapEntry *caps[GNO_COMMUTE16_GEN1_END];
    uint32_t           cap_cnt[GNO_COMMUTE16_GEN1_END];
    Commute16Ring         rings[GNO_COMMUTE16_NUM_ASIDS];
    Commute16FlatRing    *flat_rings[GNO_COMMUTE16_NUM_ASIDS];
    Commute16CkptChain    chains[GNO_COMMUTE16_NUM_ASIDS];

    uint32_t           dag_q[32];
    _Atomic uint32_t   dag_ready[32];
    _Atomic uint32_t   dag_head;
    _Atomic uint32_t   dag_tail;
    _Atomic uint32_t   dag_done;
    _Atomic uint64_t   p0_dirty_sum;
    _Atomic uint64_t   p0_active_pages_sum;
    _Atomic uint64_t   p0_promoted_sum;
    _Atomic uint32_t   p0_done_cnt;

    _Atomic uint32_t   rec_next_asid;
    uint64_t           asid_rec_xor[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t           asid_rec_promoted[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t           asid_pass0_skips[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t           asid_rec_fast_pairs[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t           asid_rec_m4_fast_pages[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t           asid_filter_ipc_skips[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t           asid_filter_rec_skips[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t           asid_slot_undos[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t           asid_adaptive_quad[GNO_COMMUTE16_NUM_ASIDS];

    uint64_t asid_read_xor[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_ipc_xor[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_faults[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_cap_faults[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_comm_w[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_abort_w[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_ipc_comm[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_ipc_abort[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_exec_promoted[GNO_COMMUTE16_NUM_ASIDS];
    double   asid_ipc_us[GNO_COMMUTE16_NUM_ASIDS];
    double   asid_ckpt_us[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_pf_enabled_p0[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_pf_enabled_p1[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_pf_enabled_rec[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_union_enabled_p1[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_vec_rhash_p1[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_union_read_hits[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_ipc_mallocs[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_rw_batches_total[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_rw_batches_fast[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_rw_batches_hazard[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_rw_vec8_reads[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_promo_slot_scans[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_p1_slot_chain[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_vec_write_batches[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_vec_write_keys[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_dense_hot_ow[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_rec_ilp2_quads[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_p0_rw_split[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_stream_read_miss_batches[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_stream_read_miss_keys[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_dense_meta_syncs[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_rec_replay_hash_batches[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_rec_ver_probe_flushes[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_simd_rwhaz_batches[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_epoch_only_bm_folds[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_rec_dense_ptr_hits[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_p0_simd_rw_batches[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_ipc_batch_sectors[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_rec_chunk_hash_batches[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_telem_hot[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_mask_rw_tails[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_rec_commute_a_flushes[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_rec_commute_p_flushes[GNO_COMMUTE16_NUM_ASIDS];
    uint64_t asid_dense_hot_fast_ops[GNO_COMMUTE16_NUM_ASIDS];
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
    if (sh->cfg.probe_step_mode == GNO_COMMUTE16_PROBE_LINEAR) return 0u;
    if (sh->cfg.probe_step_mode == GNO_COMMUTE16_PROBE_QUAD) return 1u;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 0u;
    uint64_t avg_active = atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
    return (avg_active < 640ULL) ? 1u : 0u;
}

static inline void dag_enqueue_v73(V73Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

typedef struct {
    uint32_t raw_key;
    uint32_t slot_existed; /* bit31=existed, bits30..0=slot or GNO_COMMUTE16_UNDO_DENSE_SLOT */
    uint64_t old_val;
} Commute16Undo;
_Static_assert(sizeof(Commute16Undo) == 16u, "Commute16Undo must be 16 bytes");

static inline void bf256_insert_73(uint64_t bf[4], uint32_t rk) {
    const uint32_t h1 = rk & 255u;
    const uint32_t h2 = ((rk >> 8) ^ (rk >> 16)) & 255u;
    bf[h1 >> 6] |= (1ULL << (h1 & 63u));
    bf[h2 >> 6] |= (1ULL << (h2 & 63u));
}

static inline int bf256_may_contain_73(const uint64_t bf[4], uint32_t rk) {
    const uint32_t h1 = rk & 255u;
    const uint32_t h2 = ((rk >> 8) ^ (rk >> 16)) & 255u;
    const uint64_t m1 = bf[h1 >> 6] & (1ULL << (h1 & 63u));
    const uint64_t m2 = bf[h2 >> 6] & (1ULL << (h2 & 63u));
    return (m1 != 0ULL) & (m2 != 0ULL);
}

static inline int exact_key_in_writes_73(const uint32_t *w_keys, uint32_t w_cnt, uint32_t rk) {
    uint32_t i = 0u;
#if defined(__AVX512F__)
    const __m512i v_rk = _mm512_set1_epi32((int32_t)rk);
    for (; i + 16u <= w_cnt; i += 16u) {
        __m512i vw = _mm512_loadu_si512((const void *)(w_keys + i));
        if (_mm512_cmpeq_epi32_mask(vw, v_rk) != 0) return 1;
    }
#elif defined(__AVX2__)
    const __m256i v_rk = _mm256_set1_epi32((int32_t)rk);
    for (; i + 8u <= w_cnt; i += 8u) {
        __m256i vw = _mm256_loadu_si256((const __m256i *)(w_keys + i));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vw, v_rk)) != 0) return 1;
    }
#endif
    for (; i < w_cnt; ++i) {
        if (w_keys[i] == rk) return 1;
    }
    return 0;
}


static inline __attribute__((unused)) uint64_t stream_rw_reads_v73(
    uint32_t a, const V73Workload *w, const PackedArena73 *pa, const PackedArena73 *parent_pa,
    const uint32_t * __restrict r_keys, uint32_t r_cnt,
    const int is_w16, const int is_quad, const int parent_quad,
    const int use_union, const int use_cmpge,
    uint64_t *union_hits_io, uint64_t *miss_batches_io, uint64_t *miss_keys_io
) {
    if (r_cnt == 0u) return 0ULL;
    uint64_t rvals[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
    uint8_t  miss_pos[GNO_COMMUTE16_TX_BATCH];
    uint32_t miss_rk[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
    uint32_t miss_cnt = 0u;
    const uint64_t * __restrict filter_bm = use_union ? pa->union_sector_bm : pa->sector_bm;
    uint64_t clean_hits = 0ULL;

    /* Stage 1: Full-batch vectorized filter + root gather (zero scalar tail on AVX-512) */
    uint32_t j = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
    const __m256i v_sec_mask = _mm256_set1_epi32(63);
    const __m512i v_one64    = _mm512_set1_epi64(1LL);
    const __m512i v_zero64   = _mm512_setzero_si512();
    const __m512i v_allones  = _mm512_set1_epi64(-1LL);
    for (; j < r_cnt; j += 8u) {
        uint32_t rem = r_cnt - j;
        __mmask8 lm = (rem >= 8u) ? (__mmask8)0xFFu : (__mmask8)((1u << rem) - 1u);
        __m256i v_rk  = _mm256_maskz_loadu_epi32(lm, (const void *)(r_keys + j));
        __m256i v_pg  = _mm256_srli_epi32(v_rk, 9);
        __m256i v_sec = _mm256_and_si256(_mm256_srli_epi32(v_rk, 3), v_sec_mask);
        __m512i v_bm  = _mm512_mask_i32gather_epi64(v_allones, lm, v_pg, (const long long *)filter_bm, 8);
        __m512i v_sb  = _mm512_sllv_epi64(v_one64, _mm512_cvtepu32_epi64(v_sec));
        __mmask8 fm   = _mm512_mask_testn_epi64_mask(lm, v_bm, v_sb);
        __m512i v_val = _mm512_mask_i32gather_epi64(v_zero64, fm, v_rk, (const long long *)w->root_flat, 8);
        _mm512_mask_storeu_epi64((void *)(rvals + j), fm, v_val);
        clean_hits += (uint64_t)__builtin_popcount((unsigned)fm);
        uint32_t mm = (uint32_t)(lm & (__mmask8)(~fm));
        while (mm) {
            uint32_t lane = (uint32_t)__builtin_ctz(mm);
            mm &= (mm - 1u);
            miss_pos[miss_cnt] = (uint8_t)(j + lane);
            miss_rk[miss_cnt]  = r_keys[j + lane];
            miss_cnt++;
        }
    }
#elif defined(__AVX2__)
    const __m128i v_sec_mask = _mm_set1_epi32(63);
    const __m256i v_one64    = _mm256_set1_epi64x(1LL);
    const __m256i v_zero64   = _mm256_setzero_si256();
    for (; j + 4u <= r_cnt; j += 4u) {
        __m128i v_rk  = _mm_loadu_si128((const __m128i *)(r_keys + j));
        __m128i v_pg  = _mm_srli_epi32(v_rk, 9);
        __m128i v_sec = _mm_and_si128(_mm_srli_epi32(v_rk, 3), v_sec_mask);
        __m256i v_bm  = _mm256_i32gather_epi64((const long long *)filter_bm, v_pg, 8);
        __m256i v_sb  = _mm256_sllv_epi64(v_one64, _mm256_cvtepu32_epi64(v_sec));
        __m256i v_hit = _mm256_cmpeq_epi64(_mm256_and_si256(v_bm, v_sb), v_zero64);
        int fm        = _mm256_movemask_pd(_mm256_castsi256_pd(v_hit));
        __m256i v_val = _mm256_mask_i32gather_epi64(v_zero64, (const long long *)w->root_flat, v_rk, v_hit, 8);
        _mm256_storeu_si256((__m256i *)(rvals + j), v_val);
        clean_hits += (uint64_t)__builtin_popcount((unsigned)fm);
        uint32_t mm = (uint32_t)(~fm) & 0xFu;
        while (mm) {
            uint32_t lane = (uint32_t)__builtin_ctz(mm);
            mm &= (mm - 1u);
            miss_pos[miss_cnt] = (uint8_t)(j + lane);
            miss_rk[miss_cnt]  = r_keys[j + lane];
            miss_cnt++;
        }
    }
    for (; j < r_cnt; j++) {
        uint32_t rk = r_keys[j];
        uint64_t sb = 1ULL << ((rk & 511u) >> 3);
        if ((filter_bm[rk >> 9] & sb) == 0ULL) {
            rvals[j] = w->root_flat[rk];
            clean_hits++;
        } else {
            miss_pos[miss_cnt] = (uint8_t)j;
            miss_rk[miss_cnt]  = rk;
            miss_cnt++;
        }
    }
#else
    for (; j < r_cnt; j++) {
        uint32_t rk = r_keys[j];
        uint64_t sb = 1ULL << ((rk & 511u) >> 3);
        if ((filter_bm[rk >> 9] & sb) == 0ULL) {
            rvals[j] = w->root_flat[rk];
            clean_hits++;
        } else {
            miss_pos[miss_cnt] = (uint8_t)j;
            miss_rk[miss_cnt]  = rk;
            miss_cnt++;
        }
    }
#endif
    if (use_union && union_hits_io) *union_hits_io += clean_hits;

    /* Stage 2: Batched hash + 4-ahead prefetched probe of misses */
    if (__builtin_expect(miss_cnt > 0u, 0)) {
        if (miss_batches_io) (*miss_batches_io)++;
        if (miss_keys_io) (*miss_keys_io) += (uint64_t)miss_cnt;

        uint8_t  pa_pos[GNO_COMMUTE16_TX_BATCH];
        uint32_t pa_rk[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
        uint32_t pa_bidx[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
        uint32_t pa_cnt = 0u;

        uint8_t  p2_pos[GNO_COMMUTE16_TX_BATCH];
        uint32_t p2_rk[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
        uint32_t p2_cnt = 0u;

        for (uint32_t m = 0u; m < miss_cnt; m++) {
            uint32_t rk = miss_rk[m];
            uint32_t pg = rk >> 9;
            const DensePage73 *dp_a = pa->dense_ptrs[pg];
            if (dp_a != NULL) {
                rvals[miss_pos[m]] = dp_a->vals[rk & 511u];
            } else if ((pa->sector_bm[pg] & (1ULL << ((rk & 511u) >> 3))) != 0ULL) {
                pa_pos[pa_cnt] = miss_pos[m];
                pa_rk[pa_cnt]  = rk;
                pa_cnt++;
            } else {
                p2_pos[p2_cnt] = miss_pos[m];
                p2_rk[p2_cnt]  = rk;
                p2_cnt++;
            }
        }
        if (pa_cnt > 0u) {
            hash_bucket_batch_v73(pa_rk, pa_cnt, pa->bucket_mask, pa->hfn, is_w16, pa_bidx);
            for (uint32_t m = 0u; m < pa_cnt; m++) {
                if (m + 4u < pa_cnt) {
                    uint32_t pb = pa_bidx[m + 4u];
                    if (is_w16) __builtin_prefetch(&((const Bucket16_73 *)pa->bucket_mem)[pb].key_gen[0], 0, 3);
                    else        __builtin_prefetch(&((const Bucket8_73 *)pa->bucket_mem)[pb].key_gen[0], 0, 3);
                }
                uint64_t v = 0;
                if (pa73_sparse_probe_prehashed_impl(pa, pa_rk[m], &v, is_w16, is_quad, use_cmpge, pa_bidx[m])) {
                    rvals[pa_pos[m]] = v;
                } else {
                    p2_pos[p2_cnt] = pa_pos[m];
                    p2_rk[p2_cnt]  = pa_rk[m];
                    p2_cnt++;
                }
            }
        }
        if (p2_cnt > 0u) {
            if (parent_pa == NULL) {
                for (uint32_t m = 0u; m < p2_cnt; m++) {
                    rvals[p2_pos[m]] = w->root_flat[p2_rk[m]];
                }
            } else {
                uint8_t  par_pos[GNO_COMMUTE16_TX_BATCH];
                uint32_t par_rk[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
                uint32_t par_bidx[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
                uint32_t par_cnt = 0u;
                for (uint32_t m = 0u; m < p2_cnt; m++) {
                    uint32_t rk = p2_rk[m];
                    uint32_t pg = rk >> 9;
                    const DensePage73 *dp_p = parent_pa->dense_ptrs[pg];
                    if (dp_p != NULL) {
                        rvals[p2_pos[m]] = dp_p->vals[rk & 511u];
                    } else if ((parent_pa->sector_bm[pg] & (1ULL << ((rk & 511u) >> 3))) != 0ULL) {
                        par_pos[par_cnt] = p2_pos[m];
                        par_rk[par_cnt]  = rk;
                        par_cnt++;
                    } else {
                        rvals[p2_pos[m]] = w->root_flat[rk];
                    }
                }
                if (par_cnt > 0u) {
                    hash_bucket_batch_v73(par_rk, par_cnt, parent_pa->bucket_mask, parent_pa->hfn, is_w16, par_bidx);
                    for (uint32_t m = 0u; m < par_cnt; m++) {
                        if (m + 4u < par_cnt) {
                            uint32_t pb = par_bidx[m + 4u];
                            if (is_w16) __builtin_prefetch(&((const Bucket16_73 *)parent_pa->bucket_mem)[pb].key_gen[0], 0, 3);
                            else        __builtin_prefetch(&((const Bucket8_73 *)parent_pa->bucket_mem)[pb].key_gen[0], 0, 3);
                        }
                        uint64_t v = 0;
                        if (pa73_sparse_probe_prehashed_impl(parent_pa, par_rk[m], &v, is_w16, parent_quad, use_cmpge, par_bidx[m])) {
                            rvals[par_pos[m]] = v;
                        } else {
                            rvals[par_pos[m]] = w->root_flat[par_rk[m]];
                        }
                    }
                }
            }
        }
    }

    /* Stage 3: Contiguous 8-wide AVX-512DQ/AVX2 mix64 reduction */
    uint64_t rxor = 0ULL;
    uint32_t k = 0u;
    for (; k + 8u <= r_cnt; k += 8u) {
        rxor ^= rec_hash_buf8_vec(a, r_keys + k, rvals + k);
    }
    if (k < r_cnt) {
        rxor ^= rec_hash_buf_tail(a, r_keys + k, rvals + k, r_cnt - k);
    }
    return rxor;
}

typedef struct {
    uint32_t tx;
    uint32_t p0_stream_rw;
    uint64_t miss_batches;
    uint64_t miss_keys;
    uint64_t p0_simd_rw_batches;
    uint64_t mask_rw_tails;
    uint64_t dense_hot_fast_ops;
    uint32_t msg_seq;
    uint64_t read_xor;
    uint64_t faults;
    uint64_t comm_w;
    uint64_t abort_w;
    uint64_t ipc_comm;
    uint64_t ipc_abort;
    uint64_t slot_undos;
    uint64_t hot_ow;
    double   t_ipc;
} V73Phase0State;



static inline __attribute__((always_inline)) int simd_rwhaz_partition16_v73(
    const uint32_t * __restrict key_op,
    uint32_t * __restrict r_keys,
    uint32_t * __restrict w_keys,
    uint32_t * __restrict w_idx,
    uint32_t * __restrict out_r_cnt,
    uint32_t * __restrict out_w_cnt
) {
#if defined(__AVX512F__)
    const __m512i v_zero  = _mm512_setzero_si512();
    const __m512i v_kmask = _mm512_set1_epi32((int)GNO_COMMUTE16_KEY_MASK);
    const __m512i v_iota  = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    __m512i v_ko = _mm512_loadu_si512((const void *)key_op);
    __mmask16 wm = _mm512_cmplt_epi32_mask(v_ko, v_zero);
    __mmask16 rm = (__mmask16)((~wm) & 0xFFFFu);
    __m512i v_rk = _mm512_and_si512(v_ko, v_kmask);
    uint32_t r_cnt = (uint32_t)__builtin_popcount((unsigned)rm);
    uint32_t w_cnt = (uint32_t)__builtin_popcount((unsigned)wm);
    _mm512_mask_compressstoreu_epi32(r_keys, rm, v_rk);
    if (wm) {
        _mm512_mask_compressstoreu_epi32(w_keys, wm, v_rk);
        _mm512_mask_compressstoreu_epi32(w_idx,  wm, v_iota);
    }
    *out_r_cnt = r_cnt;
    *out_w_cnt = w_cnt;
    if (w_cnt == 0u || r_cnt == 0u) return 0;
    const uint32_t *small_arr = (w_cnt <= r_cnt) ? w_keys : r_keys;
    uint32_t        small_n   = (w_cnt <= r_cnt) ? w_cnt  : r_cnt;
    uint32_t       *big_arr   = (w_cnt <= r_cnt) ? r_keys : w_keys;
    uint32_t        big_n     = (w_cnt <= r_cnt) ? r_cnt  : w_cnt;
    __mmask16 bmask = (__mmask16)((1u << big_n) - 1u);
    __m512i vb = _mm512_mask_loadu_epi32(_mm512_set1_epi32(-1), bmask, (const void *)big_arr);
    for (uint32_t k = 0u; k < small_n; k++) {
        if (__builtin_expect(_mm512_cmpeq_epi32_mask(vb, _mm512_set1_epi32((int)small_arr[k])) != 0u, 0)) return 1;
    }
    return 0;
#elif defined(__AVX2__)
    uint32_t r_cnt = 0u, w_cnt = 0u;
    for (uint32_t c = 0u; c < 16u; c += 8u) {
        __m256i v_ko = _mm256_loadu_si256((const __m256i *)(key_op + c));
        uint32_t wm = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(v_ko));
        uint32_t rm = (~wm) & 0xFFu;
        while (rm) { uint32_t l = (uint32_t)__builtin_ctz(rm); rm &= rm - 1u; r_keys[r_cnt++] = key_op[c + l] & GNO_COMMUTE16_KEY_MASK; }
        while (wm) { uint32_t l = (uint32_t)__builtin_ctz(wm); wm &= wm - 1u; w_idx[w_cnt] = c + l; w_keys[w_cnt++] = key_op[c + l] & GNO_COMMUTE16_KEY_MASK; }
    }
    *out_r_cnt = r_cnt;
    *out_w_cnt = w_cnt;
    if (w_cnt == 0u || r_cnt == 0u) return 0;
    for (uint32_t i = 0u; i < r_cnt; i++) {
        uint32_t rk = r_keys[i];
        for (uint32_t j = 0u; j < w_cnt; j++) if (w_keys[j] == rk) return 1;
    }
    return 0;
#else
    uint32_t r_cnt = 0u, w_cnt = 0u;
    for (uint32_t i = 0u; i < 16u; i++) {
        int32_t ko = (int32_t)key_op[i];
        uint32_t rk = (uint32_t)ko & GNO_COMMUTE16_KEY_MASK;
        if (ko < 0) { w_idx[w_cnt] = i; w_keys[w_cnt++] = rk; }
        else        { r_keys[r_cnt++] = rk; }
    }
    *out_r_cnt = r_cnt;
    *out_w_cnt = w_cnt;
    if (w_cnt == 0u || r_cnt == 0u) return 0;
    for (uint32_t i = 0u; i < r_cnt; i++) {
        uint32_t rk = r_keys[i];
        for (uint32_t j = 0u; j < w_cnt; j++) if (w_keys[j] == rk) return 1;
    }
    return 0;
#endif
}

static inline __attribute__((always_inline)) int simd_rwhaz_partition64_v73(
    const uint32_t * __restrict key_op,
    uint32_t * __restrict r_keys,
    uint32_t * __restrict w_keys,
    uint8_t  * __restrict w_idx,
    uint32_t * __restrict out_r_cnt,
    uint32_t * __restrict out_w_cnt
) {
    uint32_t r_cnt = 0u, w_cnt = 0u;
#if defined(__AVX512F__)
    uint32_t w_idx32[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
    const __m512i v_zero  = _mm512_setzero_si512();
    const __m512i v_kmask = _mm512_set1_epi32((int)GNO_COMMUTE16_KEY_MASK);
    const __m512i v_iota0 = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    for (uint32_t c = 0u; c < 64u; c += 16u) {
        __m512i v_ko = _mm512_loadu_si512((const void *)(key_op + c));
        __mmask16 wm = _mm512_cmplt_epi32_mask(v_ko, v_zero);
        __mmask16 rm = (__mmask16)((~wm) & 0xFFFFu);
        __m512i v_rk = _mm512_and_si512(v_ko, v_kmask);
        _mm512_mask_compressstoreu_epi32(r_keys + r_cnt, rm, v_rk);
        r_cnt += (uint32_t)__builtin_popcount((unsigned)rm);
        if (wm) {
            _mm512_mask_compressstoreu_epi32(w_keys + w_cnt, wm, v_rk);
            _mm512_mask_compressstoreu_epi32(w_idx32 + w_cnt, wm, _mm512_add_epi32(v_iota0, _mm512_set1_epi32((int)c)));
            w_cnt += (uint32_t)__builtin_popcount((unsigned)wm);
        }
    }
    for (uint32_t k = 0u; k < w_cnt; k++) w_idx[k] = (uint8_t)w_idx32[k];
    *out_r_cnt = r_cnt;
    *out_w_cnt = w_cnt;
    if (w_cnt == 0u || r_cnt == 0u) return 0;
    const uint32_t *small_arr = (w_cnt <= r_cnt) ? w_keys : r_keys;
    uint32_t        small_n   = (w_cnt <= r_cnt) ? w_cnt  : r_cnt;
    uint32_t       *big_arr   = (w_cnt <= r_cnt) ? r_keys : w_keys;
    uint32_t        big_n     = (w_cnt <= r_cnt) ? r_cnt  : w_cnt;
    uint32_t big_pad = (big_n + 15u) & ~15u;
    for (uint32_t p = big_n; p < big_pad; p++) big_arr[p] = 0xFFFFFFFFu;
    uint32_t nb = big_pad >> 4;
    __m512i vb0 = _mm512_load_si512((const void *)(big_arr + 0));
    __m512i vb1 = (nb > 1u) ? _mm512_load_si512((const void *)(big_arr + 16)) : _mm512_set1_epi32(-1);
    __m512i vb2 = (nb > 2u) ? _mm512_load_si512((const void *)(big_arr + 32)) : _mm512_set1_epi32(-1);
    __m512i vb3 = (nb > 3u) ? _mm512_load_si512((const void *)(big_arr + 48)) : _mm512_set1_epi32(-1);
    for (uint32_t k = 0u; k < small_n; k++) {
        __m512i vs = _mm512_set1_epi32((int)small_arr[k]);
        __mmask16 m = _mm512_cmpeq_epi32_mask(vb0, vs);
        if (nb > 1u) m |= _mm512_cmpeq_epi32_mask(vb1, vs);
        if (nb > 2u) m |= _mm512_cmpeq_epi32_mask(vb2, vs);
        if (nb > 3u) m |= _mm512_cmpeq_epi32_mask(vb3, vs);
        if (__builtin_expect(m != 0u, 0)) return 1;
    }
    return 0;
#elif defined(__AVX2__)
    for (uint32_t c = 0u; c < 64u; c += 8u) {
        __m256i v_ko = _mm256_loadu_si256((const __m256i *)(key_op + c));
        uint32_t wm = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(v_ko));
        uint32_t rm = (~wm) & 0xFFu;
        while (rm) {
            uint32_t lane = (uint32_t)__builtin_ctz(rm);
            rm &= (rm - 1u);
            r_keys[r_cnt++] = key_op[c + lane] & GNO_COMMUTE16_KEY_MASK;
        }
        while (wm) {
            uint32_t lane = (uint32_t)__builtin_ctz(wm);
            wm &= (wm - 1u);
            w_idx[w_cnt] = (uint8_t)(c + lane);
            w_keys[w_cnt++] = key_op[c + lane] & GNO_COMMUTE16_KEY_MASK;
        }
    }
    *out_r_cnt = r_cnt;
    *out_w_cnt = w_cnt;
    if (w_cnt == 0u || r_cnt == 0u) return 0;
    const uint32_t *small_arr = (w_cnt <= r_cnt) ? w_keys : r_keys;
    uint32_t        small_n   = (w_cnt <= r_cnt) ? w_cnt  : r_cnt;
    uint32_t       *big_arr   = (w_cnt <= r_cnt) ? r_keys : w_keys;
    uint32_t        big_n     = (w_cnt <= r_cnt) ? r_cnt  : w_cnt;
    uint32_t big_pad = (big_n + 7u) & ~7u;
    for (uint32_t p = big_n; p < big_pad; p++) big_arr[p] = 0xFFFFFFFFu;
    for (uint32_t k = 0u; k < small_n; k++) {
        __m256i vs = _mm256_set1_epi32((int)small_arr[k]);
        __m256i acc = _mm256_setzero_si256();
        for (uint32_t p = 0u; p < big_pad; p += 8u) {
            acc = _mm256_or_si256(acc, _mm256_cmpeq_epi32(_mm256_load_si256((const __m256i *)(big_arr + p)), vs));
        }
        if (__builtin_expect(!_mm256_testz_si256(acc, acc), 0)) return 1;
    }
    return 0;
#else
    uint64_t bf[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    for (uint32_t bi = 0u; bi < 64u; bi++) {
        int32_t ko = (int32_t)key_op[bi];
        uint32_t rk = (uint32_t)ko & GNO_COMMUTE16_KEY_MASK;
        if (ko < 0) { w_idx[w_cnt] = (uint8_t)bi; w_keys[w_cnt++] = rk; bf256_insert_73(bf, rk); }
        else        { r_keys[r_cnt++] = rk; }
    }
    *out_r_cnt = r_cnt;
    *out_w_cnt = w_cnt;
    if (w_cnt > 0u && r_cnt > 0u) {
        for (uint32_t j = 0u; j < r_cnt; j++) {
            uint32_t rk = r_keys[j];
            if (__builtin_expect(bf256_may_contain_73(bf, rk), 0)) {
                if (exact_key_in_writes_73(w_keys, w_cnt, rk)) return 1;
            }
        }
    }
    return 0;
#endif
}

static inline __attribute__((always_inline)) void exec_phase0_loop_range_impl(
    V73Shared *sh, uint32_t a, PackedArena73 *pa, V73Phase0State *st,
    uint32_t start_base, uint32_t limit_n,
    const int is_w16, const int is_quad, const int pf_dist, const int vec_rhash
) {
    const V73Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t tx = st->tx;
    uint32_t msg_seq = st->msg_seq;

    Commute16Undo undo[GNO_COMMUTE16_TX_BATCH];
    uint64_t read_xor = st->read_xor, faults = st->faults, comm_w = st->comm_w;
    uint64_t abort_w = st->abort_w, ipc_comm = st->ipc_comm, ipc_abort = st->ipc_abort;
    uint64_t slot_undos = st->slot_undos, hot_ow = st->hot_ow;
    double t_ipc = st->t_ipc;
    const int use_cmpge  = (sh->cmpge_probe_mode != 0u) ? 1 : 0;
    const int dense_fast = (int)sh->dense_fast_mode;
    uint32_t rk_rbuf[8] __attribute__((aligned(64)));
    uint64_t v_rbuf[8]  __attribute__((aligned(64)));
    uint32_t rbuf_n = 0u;
    (void)rk_rbuf; (void)v_rbuf; (void)rbuf_n;

    for (uint32_t base = start_base; base < limit_n; base += GNO_COMMUTE16_TX_BATCH, tx++) {
        uint32_t end = base + GNO_COMMUTE16_TX_BATCH;
        if (end > limit_n) end = limit_n;
        uint32_t ulen = 0;
        const uint32_t * __restrict key_op = w->p0_key_op[a];
        const uint64_t * __restrict vals   = w->p0_vals[a];
        int p0_do_seq = 1;
        if (st->p0_stream_rw && fgran == GNO_COMMUTE16_FILTER_SECTOR64 && (end - base) == GNO_COMMUTE16_TX_BATCH) {
            uint8_t  w_idx[GNO_COMMUTE16_TX_BATCH];
            uint32_t w_keys[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
            uint32_t r_keys[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
            uint32_t w_cnt = 0u, r_cnt = 0u;
            int hazard = simd_rwhaz_partition64_v73(key_op + base, r_keys, w_keys, w_idx, &r_cnt, &w_cnt);
            st->p0_simd_rw_batches++;
            if (!hazard) {
                p0_do_seq = 0;
                uint32_t j = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
                if (pa->dense_cnt == 0u) {
                    const __m256i v_sec_mask = _mm256_set1_epi32(63);
                    const __m512i v_one64    = _mm512_set1_epi64(1LL);
                    const __m512i v_zero64   = _mm512_setzero_si512();
                    const __m512i v_allones  = _mm512_set1_epi64(-1LL);
                    if (sh->mask_rw_mode >= 1u) {
                        for (; j < r_cnt; j += 8u) {
                            uint32_t rem = r_cnt - j;
                            uint64_t rvals[8] __attribute__((aligned(64)));
                            __mmask8 lm   = (rem >= 8u) ? (__mmask8)0xFFu : (__mmask8)((1u << rem) - 1u);
                            __m256i v_rk  = _mm256_maskz_loadu_epi32(lm, (const void *)(r_keys + j));
                            __m256i v_pg  = _mm256_srli_epi32(v_rk, 9);
                            __m256i v_sec = _mm256_and_si256(_mm256_srli_epi32(v_rk, 3), v_sec_mask);
                            __m512i v_bm  = _mm512_mask_i32gather_epi64(v_allones, lm, v_pg, (const long long *)pa->sector_bm, 8);
                            __m512i v_sb  = _mm512_sllv_epi64(v_one64, _mm512_cvtepu32_epi64(v_sec));
                            __mmask8 fm   = _mm512_mask_testn_epi64_mask(lm, v_bm, v_sb);
                            __m512i v_val = _mm512_mask_i32gather_epi64(v_zero64, fm, v_rk, (const long long *)w->root_flat, 8);
                            _mm512_store_si512((void *)rvals, v_val);
                            uint32_t mm = (uint32_t)(lm & (__mmask8)(~fm));
                            while (mm) {
                                uint32_t lane = (uint32_t)__builtin_ctz(mm);
                                mm &= (mm - 1u);
                                rvals[lane] = pa73_read_with_parent_impl(w, pa, NULL, r_keys[j + lane], fgran, is_w16, is_quad, 0, 0, NULL, use_cmpge, dense_fast);
                            }
                            if (__builtin_expect(rem >= 8u, 1)) {
                                read_xor ^= rec_hash_buf8_vec(a, r_keys + j, rvals);
                            } else {
                                read_xor ^= rec_hash_buf_tail(a, r_keys + j, rvals, rem);
                                st->mask_rw_tails++;
                            }
                        }
                    } else {
                        for (; j + 8u <= r_cnt; j += 8u) {
                            uint64_t rvals[8] __attribute__((aligned(64)));
                            __m256i v_rk  = _mm256_loadu_si256((const __m256i *)(r_keys + j));
                            __m256i v_pg  = _mm256_srli_epi32(v_rk, 9);
                            __m256i v_sec = _mm256_and_si256(_mm256_srli_epi32(v_rk, 3), v_sec_mask);
                            __m512i v_bm  = _mm512_i32gather_epi64(v_pg, (const long long *)pa->sector_bm, 8);
                            __m512i v_sb  = _mm512_sllv_epi64(v_one64, _mm512_cvtepu32_epi64(v_sec));
                            __mmask8 fm   = _mm512_testn_epi64_mask(v_bm, v_sb);
                            __m512i v_val = _mm512_mask_i32gather_epi64(v_zero64, fm, v_rk, (const long long *)w->root_flat, 8);
                            _mm512_store_si512((void *)rvals, v_val);
                            uint32_t mm = (uint32_t)(~fm) & 0xFFu;
                            while (mm) {
                                uint32_t lane = (uint32_t)__builtin_ctz(mm);
                                mm &= (mm - 1u);
                                rvals[lane] = pa73_read_with_parent_impl(w, pa, NULL, r_keys[j + lane], fgran, is_w16, is_quad, 0, 0, NULL, use_cmpge, dense_fast);
                            }
                            read_xor ^= rec_hash_buf8_vec(a, r_keys + j, rvals);
                        }
                    }
                }
#elif defined(__AVX2__)
                if (pa->dense_cnt == 0u) {
                    const __m128i v_sec_mask = _mm_set1_epi32(63);
                    const __m256i v_one64    = _mm256_set1_epi64x(1LL);
                    const __m256i v_zero64   = _mm256_setzero_si256();
                    for (; j + 8u <= r_cnt; j += 8u) {
                        uint64_t rvals[8] __attribute__((aligned(32)));
                        for (uint32_t half = 0u; half < 2u; half++) {
                            uint32_t off = j + (half << 2);
                            __m128i v_rk  = _mm_loadu_si128((const __m128i *)(r_keys + off));
                            __m128i v_pg  = _mm_srli_epi32(v_rk, 9);
                            __m128i v_sec = _mm_and_si128(_mm_srli_epi32(v_rk, 3), v_sec_mask);
                            __m256i v_bm  = _mm256_i32gather_epi64((const long long *)pa->sector_bm, v_pg, 8);
                            __m256i v_sb  = _mm256_sllv_epi64(v_one64, _mm256_cvtepu32_epi64(v_sec));
                            __m256i v_hit = _mm256_cmpeq_epi64(_mm256_and_si256(v_bm, v_sb), v_zero64);
                            int fm        = _mm256_movemask_pd(_mm256_castsi256_pd(v_hit));
                            __m256i v_val = _mm256_mask_i32gather_epi64(v_zero64, (const long long *)w->root_flat, v_rk, v_hit, 8);
                            _mm256_store_si256((__m256i *)(rvals + (half << 2)), v_val);
                            uint32_t mm = (uint32_t)(~fm) & 0xFu;
                            while (mm) {
                                uint32_t lane = (uint32_t)__builtin_ctz(mm);
                                mm &= (mm - 1u);
                                rvals[(half << 2) + lane] = pa73_read_with_parent_impl(w, pa, NULL, r_keys[off + lane], fgran, is_w16, is_quad, 0, 0, NULL, use_cmpge, dense_fast);
                            }
                        }
                        read_xor ^= rec_hash_buf8_vec(a, r_keys + j, rvals);
                    }
                }
#endif
                for (; j < r_cnt; j++) {
                    uint32_t rk = r_keys[j];
                    uint64_t v = pa73_read_with_parent_impl(w, pa, NULL, rk, fgran, is_w16, is_quad, 0, 0, NULL, use_cmpge, dense_fast);
                    read_xor ^= mix64(((uint64_t)a << 32) | rk) ^ v;
                }
                if (w_cnt > 0u) {
                    uint32_t w_bidx[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
                    hash_bucket_batch_v73(w_keys, w_cnt, pa->bucket_mask, pa->hfn, is_w16, w_bidx);
                    for (uint32_t k = 0u; k < w_cnt; k++) {
                        if (pf_dist > 0 && k + (uint32_t)pf_dist < w_cnt) {
                            uint32_t pf_pg = w_keys[k + (uint32_t)pf_dist] >> 9;
                            if (pa->dense_cnt == 0u || pa->dense_ptrs[pf_pg] == NULL) {
                                uint32_t pb = w_bidx[k + (uint32_t)pf_dist];
                                if (is_w16) __builtin_prefetch(&((const Bucket16_73 *)pa->bucket_mem)[pb].key_gen[0], 1, 3);
                                else        __builtin_prefetch(&((const Bucket8_73 *)pa->bucket_mem)[pb].key_gen[0], 1, 3);
                            }
                        }
                        uint32_t rk = w_keys[k];
                        uint32_t pg = rk >> 9;
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_COMMUTE16_PERM_W), 0)) {
                            faults++;
                        } else {
                            uint64_t ov = 0;
                            uint32_t op_i = base + (uint32_t)w_idx[k];
                            uint32_t se = pa73_exec_put_prehashed_impl(pa, rk, vals[op_i], w, NULL, fgran, &ov, &hot_ow, is_w16, is_quad, use_cmpge, dense_fast, w_bidx[k]);
                            undo[ulen].raw_key = rk; undo[ulen].slot_existed = se;
                            undo[ulen].old_val = ov; ulen++;
                        }
                    }
                }
            }
        }
        if (p0_do_seq) {
            if (sh->dense_hot_loop_mode != 0u && pa->dense_cnt > 0u &&
                pa->dense_lazy_meta != 0u && pa->epoch_only_bm != 0u &&
                (end - base) == GNO_COMMUTE16_TX_BATCH) {
                for (uint32_t sub = base; sub < end; sub += 16u) {
                    uint32_t r_keys16[16] __attribute__((aligned(64)));
                    uint32_t w_keys16[16] __attribute__((aligned(64)));
                    uint32_t w_idx16[16]  __attribute__((aligned(64)));
                    uint32_t rc16 = 0u, wc16 = 0u;
                    int haz16 = simd_rwhaz_partition16_v73(key_op + sub, r_keys16, w_keys16, w_idx16, &rc16, &wc16);
                    if (__builtin_expect(!haz16, 1)) {
                        for (uint32_t j = 0u; j < rc16; j++) {
                            uint32_t rk = r_keys16[j];
                            const DensePage73 *dp = pa->dense_ptrs[rk >> 9];
                            uint64_t v = __builtin_expect(dp != NULL, 1)
                                ? dp->vals[rk & 511u]
                                : pa73_read_with_parent_impl(w, pa, NULL, rk, fgran, is_w16, is_quad, 0, 0, NULL, use_cmpge, dense_fast);
                            rk_rbuf[rbuf_n] = rk;
                            v_rbuf[rbuf_n]  = v;
                            if (++rbuf_n == 8u) {
                                read_xor ^= rec_hash_buf8_vec(a, rk_rbuf, v_rbuf);
                                rbuf_n = 0u;
                            }
                        }
                        for (uint32_t k = 0u; k < wc16; k++) {
                            uint32_t rk = w_keys16[k];
                            uint32_t pg = rk >> 9;
                            if (__builtin_expect(!(w->page_perms[pg] & GNO_COMMUTE16_PERM_W), 0)) {
                                faults++;
                            } else {
                                DensePage73 *dp = pa->dense_ptrs[pg];
                                uint64_t val = vals[sub + w_idx16[k]];
                                if (__builtin_expect(dp != NULL, 1)) {
                                    uint32_t off = rk & 511u;
                                    undo[ulen].raw_key = rk;
                                    undo[ulen].slot_existed = GNO_COMMUTE16_UNDO_DENSE_SLOT | GNO_COMMUTE16_UNDO_EXISTED_BIT;
                                    undo[ulen].old_val = dp->vals[off];
                                    ulen++;
                                    dp->vals[off] = val;
                                    dp->epoch_bm[off >> 6] |= (1ULL << (off & 63u));
                                } else {
                                    uint64_t ov = 0;
                                    uint32_t se = pa73_exec_put_impl(pa, rk, val, w, NULL, fgran, &ov, &hot_ow, is_w16, is_quad, use_cmpge, dense_fast);
                                    undo[ulen].raw_key = rk; undo[ulen].slot_existed = se;
                                    undo[ulen].old_val = ov; ulen++;
                                }
                            }
                        }
                        st->dense_hot_fast_ops += 16ULL;
                    } else {
                        for (uint32_t i = sub; i < sub + 16u; i++) {
                            int32_t  ko = (int32_t)key_op[i];
                            uint32_t rk = (uint32_t)ko & GNO_COMMUTE16_KEY_MASK;
                            uint32_t pg = rk >> 9;
                            if (ko < 0) {
                                if (__builtin_expect(!(w->page_perms[pg] & GNO_COMMUTE16_PERM_W), 0)) {
                                    faults++;
                                } else {
                                    uint64_t ov = 0;
                                    uint32_t se = pa73_exec_put_impl(pa, rk, vals[i], w, NULL, fgran, &ov, &hot_ow, is_w16, is_quad, use_cmpge, dense_fast);
                                    undo[ulen].raw_key = rk; undo[ulen].slot_existed = se;
                                    undo[ulen].old_val = ov; ulen++;
                                }
                            } else {
                                uint64_t v = pa73_read_with_parent_impl(w, pa, NULL, rk, fgran, is_w16, is_quad, 0, 0, NULL, use_cmpge, dense_fast);
                                rk_rbuf[rbuf_n] = rk;
                                v_rbuf[rbuf_n]  = v;
                                if (++rbuf_n == 8u) {
                                    read_xor ^= rec_hash_buf8_vec(a, rk_rbuf, v_rbuf);
                                    rbuf_n = 0u;
                                }
                            }
                        }
                    }
                }
            } else for (uint32_t i = base; i < end; i++) {
            if (pf_dist > 0) {
                pa73_prefetch_op(w, pa, NULL, key_op[i + (uint32_t)pf_dist], fgran, is_w16, 0, dense_fast);
            }
            int32_t  ko = (int32_t)key_op[i];
            uint32_t rk = (uint32_t)ko & GNO_COMMUTE16_KEY_MASK;
            uint32_t pg = rk >> 9;
            if (ko < 0) {
                if (__builtin_expect(!(w->page_perms[pg] & GNO_COMMUTE16_PERM_W), 0)) {
                    faults++;
                } else {
                    uint64_t ov = 0;
                    uint32_t se = pa73_exec_put_impl(pa, rk, vals[i], w, NULL, fgran, &ov, &hot_ow, is_w16, is_quad, use_cmpge, dense_fast);
                    undo[ulen].raw_key = rk; undo[ulen].slot_existed = se;
                    undo[ulen].old_val = ov; ulen++;
                }
            } else {
                uint64_t v = pa73_read_with_parent_impl(w, pa, NULL, rk, fgran, is_w16, is_quad, 0, 0, NULL, use_cmpge, dense_fast);
                if (vec_rhash) {
                    rk_rbuf[rbuf_n] = rk;
                    v_rbuf[rbuf_n]  = v;
                    if (++rbuf_n == 8u) {
                        read_xor ^= rec_hash_buf8_vec(a, rk_rbuf, v_rbuf);
                        rbuf_n = 0u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | rk) ^ v;
                }
            }
        }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t se = undo[u].slot_existed;
                uint32_t pg = rk >> 9, off = rk & 511u;
                uint64_t rv = (se & GNO_COMMUTE16_UNDO_EXISTED_BIT) ? undo[u].old_val : w->root_flat[rk];
                DensePage73 *dp_u = dense_fast ? pa->dense_ptrs[pg] : pa73_get_dense(pa, pg);
                if (dp_u != NULL) dp_u->vals[off] = rv;
                else {
                    uint32_t sl = se & GNO_COMMUTE16_UNDO_SLOT_MASK;
                    if (is_w16) ((Bucket16_73 *)pa->bucket_mem)[sl >> 4u].val[sl & 15u] = rv;
                    else        ((Bucket8_73 *)pa->bucket_mem)[sl >> 3u].val[sl & 7u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen; ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key73(&w->p0_key_op[a][base], end - base, m);
                uint32_t cid = sh->cap_cnt[a]++;
                uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_COMMUTE16_CAP_CONSUME : (GNO_COMMUTE16_CAP_R | GNO_COMMUTE16_CAP_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a; sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_COMMUTE16_SLICE_WORDS; sh->caps[a][cid].perms = perms;
                sh->caps[a][cid].gen_tag = gtag; sh->caps[a][cid].revoked = 0u;
                GnoCommute16IpcDesc d = { cid, a, bk, GNO_COMMUTE16_SLICE_WORDS, gtag, 0u };
                if (__builtin_expect(sh->ipc_ring_mode == GNO_COMMUTE16_IPC_FLAT_POOL, 1)) {
                    commute16_flat_ring_push(sh->flat_rings[dst], &d);
                } else {
                    if (sh->rings[dst].tail->count >= sh->rings[dst].seg_cap) sh->asid_ipc_mallocs[a] += 2ULL;
                    commute16_ring_push(&sh->rings[dst], &d);
                }
                if ((msg_seq % 16u) == 5u) { sh->caps[a][cid].revoked = 1u; sh->caps[a][cid].gen_tag++; }
                ipc_comm++; msg_seq++;
            }
            t_ipc += (now_us() - ti0);
        }
    }

    if (rbuf_n > 0u) {
        read_xor ^= rec_hash_buf_tail(a, rk_rbuf, v_rbuf, rbuf_n);
    }
    st->tx = tx; st->msg_seq = msg_seq;
    st->read_xor = read_xor; st->faults = faults; st->comm_w = comm_w;
    st->abort_w = abort_w; st->ipc_comm = ipc_comm; st->ipc_abort = ipc_abort;
    st->slot_undos = slot_undos; st->hot_ow = hot_ow; st->t_ipc = t_ipc;
}

static __attribute__((noinline)) void exec_p0_w16_lin_pf0_rh0(V73Shared *sh, uint32_t a, PackedArena73 *pa, V73Phase0State *st, uint32_t s, uint32_t e) { exec_phase0_loop_range_impl(sh, a, pa, st, s, e, 1, 0, 0, 0); }
static __attribute__((noinline)) void exec_p0_w16_lin_pf4_rh0(V73Shared *sh, uint32_t a, PackedArena73 *pa, V73Phase0State *st, uint32_t s, uint32_t e) { exec_phase0_loop_range_impl(sh, a, pa, st, s, e, 1, 0, 4, 0); }
static __attribute__((noinline)) void exec_p0_generic(V73Shared *sh, uint32_t a, PackedArena73 *pa, V73Phase0State *st, uint32_t s, uint32_t e, int is_w16, int is_quad, int pf_dist, int vec_rh) { exec_phase0_loop_range_impl(sh, a, pa, st, s, e, is_w16, is_quad, pf_dist, vec_rh); }

static inline void dispatch_p0_v73(V73Shared *sh, uint32_t a, PackedArena73 *pa, V73Phase0State *st,
                                   uint32_t s, uint32_t e, uint32_t use_quad, int use_pf4, int vec_rh) {
    if (sh->is_w16 && !use_quad && !vec_rh) {
        if (use_pf4) exec_p0_w16_lin_pf4_rh0(sh, a, pa, st, s, e);
        else         exec_p0_w16_lin_pf0_rh0(sh, a, pa, st, s, e);
    } else {
        exec_p0_generic(sh, a, pa, st, s, e, sh->is_w16 ? 1 : 0, use_quad ? 1 : 0, (use_pf4 && !use_quad) ? 4 : 0, vec_rh ? 1 : 0);
    }
}

static void exec_phase0_v73(V73Shared *sh, uint32_t a) {
    PackedArena73 *pa = sh->gen1_pa[a];
    uint32_t n = sh->w->p0_len[a];
    uint32_t est_w = (n * 60u) / 100u + 64u;
    uint32_t p0_quad = (sh->cfg.probe_step_mode == GNO_COMMUTE16_PROBE_QUAD) ? 1u : 0u;
    uint32_t p0_chain = (sh->opt_promo_dense_mode == GNO_COMMUTE16_PROMO_DENSE_AND_CHAIN) ? 1u : 0u;
    pa73_reset(pa, sh->cfg.hash_fn, est_w, sh->eff_promote_thresh, sh->cfg.skew_mult,
               sh->cfg.load_factor_pct, p0_quad, sh->is_w16, sh->opt_promo_dense_mode, p0_chain);
    pa->dense_lazy_meta = (sh->dense_lazy_meta_mode != 0u) ? 1u : 0u;
    pa->epoch_only_bm = (sh->epoch_only_bm_mode != 0u && pa->dense_lazy_meta != 0u) ? 1u : 0u;

    V73Phase0State st;
    memset(&st, 0, sizeof(st));

    const int p0_vec_rh = (sh->read_hash_mode == GNO_COMMUTE16_RHASH_ALWAYS) ? 1 : 0;
    if (p0_quad || sh->adapt_pf_mode == GNO_COMMUTE16_PF_OFF) {
        dispatch_p0_v73(sh, a, pa, &st, 0u, n, (int)p0_quad, 0, p0_vec_rh);
    } else if (sh->adapt_pf_mode == GNO_COMMUTE16_PF_ALWAYS4) {
        sh->asid_pf_enabled_p0[a] = 1u;
        dispatch_p0_v73(sh, a, pa, &st, 0u, n, 0, 1, p0_vec_rh);
    } else {
        uint32_t w_end = (n < GNO_COMMUTE16_PF_P0_WARMUP_OPS) ? n : GNO_COMMUTE16_PF_P0_WARMUP_OPS;
        dispatch_p0_v73(sh, a, pa, &st, 0u, w_end, 0, 0, p0_vec_rh);
        if (w_end < n) {
            int use_pf4 = (pa->active_pages >= GNO_COMMUTE16_PF_P0_ACTIVE_THRESH) &&
                          (pa73_bucket_table_bytes(pa) >= GNO_COMMUTE16_PF_P0_TABLE_BYTES_THRESH);
            if (use_pf4) sh->asid_pf_enabled_p0[a] = 1u;
            if ((sh->p0_simd_rw_mode != 0u || sh->stream_rw_mode == GNO_COMMUTE16_STREAM_RW_FULL) &&
                pa->active_pages >= GNO_COMMUTE16_PF_P0_ACTIVE_THRESH) {
                st.p0_stream_rw = 1u;
                sh->asid_p0_rw_split[a] = 1u;
            }
            dispatch_p0_v73(sh, a, pa, &st, w_end, n, 0, use_pf4, p0_vec_rh);
        }
    }

    sh->asid_read_xor[a] ^= st.read_xor; sh->asid_faults[a] += st.faults;
    sh->asid_comm_w[a] += st.comm_w; sh->asid_abort_w[a] += st.abort_w;
    sh->asid_slot_undos[a] += st.slot_undos; sh->asid_ipc_comm[a] += st.ipc_comm;
    sh->asid_ipc_abort[a] += st.ipc_abort; sh->asid_ipc_us[a] += st.t_ipc;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_promo_slot_scans[a] += pa->promo_slot_scans;
    sh->asid_dense_hot_ow[a] += st.hot_ow;
    sh->asid_stream_read_miss_batches[a] += st.miss_batches;
    sh->asid_stream_read_miss_keys[a] += st.miss_keys;
    sh->asid_dense_meta_syncs[a] += pa->dense_meta_syncs;
    sh->asid_epoch_only_bm_folds[a] += pa->epoch_only_bm_folds;
    sh->asid_p0_simd_rw_batches[a] += st.p0_simd_rw_batches;
    sh->asid_mask_rw_tails[a] += st.mask_rw_tails;
    sh->asid_dense_hot_fast_ops[a] += st.dense_hot_fast_ops;
    atomic_fetch_add_explicit(&sh->p0_promoted_sum, pa->pages_promoted, memory_order_relaxed);

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, pa73_total_unique_dirty(pa), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    uint32_t c0 = 6u + 2u * (a - 1u);
    dag_enqueue_v73(sh, a);
    dag_enqueue_v73(sh, c0);
    dag_enqueue_v73(sh, c0 + 1u);
}


static inline __attribute__((always_inline)) void exec_phase1_tx_loop_impl(
    V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *parent_pa,
    const int is_w16, const int is_quad, const int parent_quad, const int pf_dist,
    const int use_union, const int vec_rhash
) {
    const V73Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_COMMUTE16_NUM_CKPTS;
    if (epoch_len < GNO_COMMUTE16_TX_BATCH) epoch_len = GNO_COMMUTE16_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;

    Commute16Undo undo[GNO_COMMUTE16_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, slot_undos = 0, union_hits = 0;
    uint64_t rw_tot = 0, rw_fast = 0, rw_haz = 0, rw_v8 = 0, simd_haz_b = 0;
    uint64_t vec_w_batches = 0, vec_w_keys = 0, hot_ow = 0, miss_batches = 0, miss_keys = 0;
    uint64_t mask_tails = 0, dense_hot_ops = 0;
    double t_ckpt = 0.0;
    const int use_cmpge  = (sh->cmpge_probe_mode != 0u) ? 1 : 0;
    const int dense_fast = (int)sh->dense_fast_mode;
    uint32_t rk_rbuf[8] __attribute__((aligned(64)));
    uint64_t v_rbuf[8]  __attribute__((aligned(64)));
    uint32_t rbuf_n = 0u;
    (void)rk_rbuf; (void)v_rbuf; (void)rbuf_n;
    const int rw_split_active = (sh->rw_split_mode == GNO_COMMUTE16_RWSPLIT_ALWAYS) ||
                                (sh->rw_split_mode == GNO_COMMUTE16_RWSPLIT_ADAPTIVE && use_union);

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_COMMUTE16_TX_BATCH, tx++) {
        uint32_t end = base + GNO_COMMUTE16_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        const uint32_t * __restrict key_op = w->p1_key_op[a];
        const uint64_t * __restrict vals   = w->p1_vals[a];
        int do_seq = 1;
        if (rw_split_active) {
            rw_tot++;
            uint8_t  w_idx[GNO_COMMUTE16_TX_BATCH];
            uint32_t w_keys[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
            uint32_t r_keys[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
            uint32_t w_cnt = 0u, r_cnt = 0u;
            const uint32_t b_len = end - base;
            int hazard = 0;
            if (__builtin_expect(sh->simd_rwhaz_mode != 0u && b_len == GNO_COMMUTE16_TX_BATCH, 1)) {
                hazard = simd_rwhaz_partition64_v73(key_op + base, r_keys, w_keys, w_idx, &r_cnt, &w_cnt);
                simd_haz_b++;
            } else {
                uint64_t bf[4] = {0ULL, 0ULL, 0ULL, 0ULL};
                for (uint32_t bi = 0u; bi < b_len; bi++) {
                    int32_t ko = (int32_t)key_op[base + bi];
                    uint32_t rk = (uint32_t)ko & GNO_COMMUTE16_KEY_MASK;
                    if (ko < 0) {
                        w_idx[w_cnt]  = (uint8_t)bi;
                        w_keys[w_cnt] = rk;
                        w_cnt++;
                        bf256_insert_73(bf, rk);
                    } else {
                        r_keys[r_cnt++] = rk;
                    }
                }
                if (w_cnt > 0u && r_cnt > 0u) {
                    for (uint32_t j = 0u; j < r_cnt; j++) {
                        uint32_t rk = r_keys[j];
                        if (__builtin_expect(bf256_may_contain_73(bf, rk), 0)) {
                            if (exact_key_in_writes_73(w_keys, w_cnt, rk)) {
                                hazard = 1;
                                break;
                            }
                        }
                    }
                }
            }
            if (!hazard) {
                do_seq = 0;
                rw_fast++;
                uint32_t j = 0u;
                if (use_union && vec_rhash && fgran == GNO_COMMUTE16_FILTER_SECTOR64) {
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
                    const __m256i v_sec_mask = _mm256_set1_epi32(63);
                    const __m512i v_one64    = _mm512_set1_epi64(1LL);
                    const __m512i v_zero64   = _mm512_setzero_si512();
                    const __m512i v_allones  = _mm512_set1_epi64(-1LL);
                    if (sh->mask_rw_mode >= 1u) {
                        for (; j < r_cnt; j += 8u) {
                            uint32_t rem = r_cnt - j;
                            uint64_t rvals[8] __attribute__((aligned(64)));
                            __mmask8 lm   = (rem >= 8u) ? (__mmask8)0xFFu : (__mmask8)((1u << rem) - 1u);
                            __m256i v_rk  = _mm256_maskz_loadu_epi32(lm, (const void *)(r_keys + j));
                            __m256i v_pg  = _mm256_srli_epi32(v_rk, 9);
                            __m256i v_sec = _mm256_and_si256(_mm256_srli_epi32(v_rk, 3), v_sec_mask);
                            __m512i v_bm  = _mm512_mask_i32gather_epi64(v_allones, lm, v_pg, (const long long *)pa->union_sector_bm, 8);
                            __m512i v_sb  = _mm512_sllv_epi64(v_one64, _mm512_cvtepu32_epi64(v_sec));
                            __mmask8 fm   = _mm512_mask_testn_epi64_mask(lm, v_bm, v_sb);
                            __m512i v_val = _mm512_mask_i32gather_epi64(v_zero64, fm, v_rk, (const long long *)w->root_flat, 8);
                            _mm512_store_si512((void *)rvals, v_val);
                            union_hits += (uint64_t)__builtin_popcount((unsigned)fm);
                            uint32_t mm = (uint32_t)(lm & (__mmask8)(~fm));
                            while (mm) {
                                uint32_t lane = (uint32_t)__builtin_ctz(mm);
                                mm &= (mm - 1u);
                                rvals[lane] = pa73_read_with_parent_impl(w, pa, parent_pa, r_keys[j + lane], fgran, is_w16, is_quad, parent_quad, 0, NULL, use_cmpge, dense_fast);
                            }
                            if (__builtin_expect(rem >= 8u, 1)) {
                                read_xor ^= rec_hash_buf8_vec(a, r_keys + j, rvals);
                                rw_v8 += 8ULL;
                            } else {
                                read_xor ^= rec_hash_buf_tail(a, r_keys + j, rvals, rem);
                                mask_tails++;
                            }
                        }
                    } else {
                        for (; j + 8u <= r_cnt; j += 8u) {
                            uint64_t rvals[8] __attribute__((aligned(64)));
                            __m256i v_rk  = _mm256_loadu_si256((const __m256i *)(r_keys + j));
                            __m256i v_pg  = _mm256_srli_epi32(v_rk, 9);
                            __m256i v_sec = _mm256_and_si256(_mm256_srli_epi32(v_rk, 3), v_sec_mask);
                            __m512i v_bm  = _mm512_i32gather_epi64(v_pg, (const long long *)pa->union_sector_bm, 8);
                            __m512i v_sb  = _mm512_sllv_epi64(v_one64, _mm512_cvtepu32_epi64(v_sec));
                            __mmask8 fm   = _mm512_testn_epi64_mask(v_bm, v_sb);
                            __m512i v_val = _mm512_mask_i32gather_epi64(v_zero64, fm, v_rk, (const long long *)w->root_flat, 8);
                            _mm512_store_si512((void *)rvals, v_val);
                            union_hits += (uint64_t)__builtin_popcount((unsigned)fm);
                            uint32_t mm = (uint32_t)(~fm) & 0xFFu;
                            while (mm) {
                                uint32_t lane = (uint32_t)__builtin_ctz(mm);
                                mm &= (mm - 1u);
                                rvals[lane] = pa73_read_with_parent_impl(w, pa, parent_pa, r_keys[j + lane], fgran, is_w16, is_quad, parent_quad, 0, NULL, use_cmpge, dense_fast);
                            }
                            read_xor ^= rec_hash_buf8_vec(a, r_keys + j, rvals);
                            rw_v8 += 8ULL;
                        }
                    }
#elif defined(__AVX2__)
                    const __m128i v_sec_mask = _mm_set1_epi32(63);
                    const __m256i v_one64    = _mm256_set1_epi64x(1LL);
                    const __m256i v_zero64   = _mm256_setzero_si256();
                    for (; j + 8u <= r_cnt; j += 8u) {
                        uint64_t rvals[8] __attribute__((aligned(32)));
                        for (uint32_t half = 0u; half < 2u; half++) {
                            uint32_t off = j + (half << 2);
                            __m128i v_rk  = _mm_loadu_si128((const __m128i *)(r_keys + off));
                            __m128i v_pg  = _mm_srli_epi32(v_rk, 9);
                            __m128i v_sec = _mm_and_si128(_mm_srli_epi32(v_rk, 3), v_sec_mask);
                            __m256i v_bm  = _mm256_i32gather_epi64((const long long *)pa->union_sector_bm, v_pg, 8);
                            __m256i v_sb  = _mm256_sllv_epi64(v_one64, _mm256_cvtepu32_epi64(v_sec));
                            __m256i v_hit = _mm256_cmpeq_epi64(_mm256_and_si256(v_bm, v_sb), v_zero64);
                            int fm        = _mm256_movemask_pd(_mm256_castsi256_pd(v_hit));
                            __m256i v_val = _mm256_mask_i32gather_epi64(v_zero64, (const long long *)w->root_flat, v_rk, v_hit, 8);
                            _mm256_store_si256((__m256i *)(rvals + (half << 2)), v_val);
                            union_hits += (uint64_t)__builtin_popcount((unsigned)fm);
                            uint32_t mm = (uint32_t)(~fm) & 0xFu;
                            while (mm) {
                                uint32_t lane = (uint32_t)__builtin_ctz(mm);
                                mm &= (mm - 1u);
                                rvals[(half << 2) + lane] = pa73_read_with_parent_impl(w, pa, parent_pa, r_keys[off + lane], fgran, is_w16, is_quad, parent_quad, 0, NULL, use_cmpge, dense_fast);
                            }
                        }
                        read_xor ^= rec_hash_buf8_vec(a, r_keys + j, rvals);
                        rw_v8 += 8ULL;
                    }
#endif
                }
                for (; j < r_cnt; j++) {
                    if (pf_dist > 0 && j + (uint32_t)pf_dist < r_cnt) {
                        pa73_prefetch_op(w, pa, parent_pa, r_keys[j + (uint32_t)pf_dist], fgran, is_w16, use_union, dense_fast);
                    }
                    uint32_t rk = r_keys[j];
                    uint64_t v = pa73_read_with_parent_impl(w, pa, parent_pa, rk, fgran, is_w16, is_quad, parent_quad, use_union, &union_hits, use_cmpge, dense_fast);
                    if (vec_rhash) {
                        rk_rbuf[rbuf_n] = rk;
                        v_rbuf[rbuf_n]  = v;
                        if (++rbuf_n == 8u) {
                            read_xor ^= rec_hash_buf8_vec(a, rk_rbuf, v_rbuf);
                            rbuf_n = 0u;
                        }
                    } else {
                        read_xor ^= mix64(((uint64_t)a << 32) | rk) ^ v;
                    }
                }
                if ((sh->vec_write_hash_mode == GNO_COMMUTE16_VEC_WHASH_ON || sh->mask_rw_mode >= 2u) && w_cnt > 0u) {
                    uint32_t w_bidx[GNO_COMMUTE16_TX_BATCH] __attribute__((aligned(64)));
                    hash_bucket_batch_v73(w_keys, w_cnt, pa->bucket_mask, pa->hfn, is_w16, w_bidx);
                    vec_w_batches++;
                    vec_w_keys += (uint64_t)w_cnt;
                    for (uint32_t k = 0u; k < w_cnt; k++) {
                        if (pf_dist > 0 && k + (uint32_t)pf_dist < w_cnt) {
                            uint32_t pf_pg = w_keys[k + (uint32_t)pf_dist] >> 9;
                            if (pa->dense_cnt == 0u || pa->dense_ptrs[pf_pg] == NULL) {
                                uint32_t pb = w_bidx[k + (uint32_t)pf_dist];
                                if (is_w16) __builtin_prefetch(&((const Bucket16_73 *)pa->bucket_mem)[pb].key_gen[0], 1, 3);
                                else        __builtin_prefetch(&((const Bucket8_73 *)pa->bucket_mem)[pb].key_gen[0], 1, 3);
                            }
                        }
                        uint32_t rk = w_keys[k];
                        uint32_t pg = rk >> 9;
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_COMMUTE16_PERM_W), 0)) {
                            faults++;
                        } else {
                            uint64_t ov = 0;
                            uint32_t op_i = base + (uint32_t)w_idx[k];
                            uint32_t se = pa73_exec_put_prehashed_impl(pa, rk, vals[op_i], w, parent_pa, fgran, &ov, &hot_ow, is_w16, is_quad, use_cmpge, dense_fast, w_bidx[k]);
                            undo[ulen].raw_key = rk; undo[ulen].slot_existed = se;
                            undo[ulen].old_val = ov; ulen++;
                        }
                    }
                } else {
                    for (uint32_t k = 0u; k < w_cnt; k++) {
                        if (pf_dist > 0 && k + (uint32_t)pf_dist < w_cnt) {
                            pa73_prefetch_op(w, pa, parent_pa, GNO_COMMUTE16_OP_WRITE_BIT | w_keys[k + (uint32_t)pf_dist], fgran, is_w16, use_union, dense_fast);
                        }
                        uint32_t rk = w_keys[k];
                        uint32_t pg = rk >> 9;
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_COMMUTE16_PERM_W), 0)) {
                            faults++;
                        } else {
                            uint64_t ov = 0;
                            uint32_t op_i = base + (uint32_t)w_idx[k];
                            uint32_t se = pa73_exec_put_impl(pa, rk, vals[op_i], w, parent_pa, fgran, &ov, &hot_ow, is_w16, is_quad, use_cmpge, dense_fast);
                            undo[ulen].raw_key = rk; undo[ulen].slot_existed = se;
                            undo[ulen].old_val = ov; ulen++;
                        }
                    }
                }
            } else {
                rw_haz++;
            }
        }
        if (do_seq) {
            if (sh->dense_hot_loop_mode != 0u &&
                pa->dense_cnt > 0u && pa->dense_lazy_meta != 0u && pa->epoch_only_bm != 0u &&
                (end - base) == GNO_COMMUTE16_TX_BATCH) {
                for (uint32_t sub = base; sub < end; sub += 16u) {
                    uint32_t r_keys16[16] __attribute__((aligned(64)));
                    uint32_t w_keys16[16] __attribute__((aligned(64)));
                    uint32_t w_idx16[16]  __attribute__((aligned(64)));
                    uint32_t rc16 = 0u, wc16 = 0u;
                    int haz16 = simd_rwhaz_partition16_v73(key_op + sub, r_keys16, w_keys16, w_idx16, &rc16, &wc16);
                    if (__builtin_expect(!haz16, 1)) {
                        for (uint32_t j = 0u; j < rc16; j++) {
                            uint32_t rk = r_keys16[j];
                            const DensePage73 *dp = pa->dense_ptrs[rk >> 9];
                            uint64_t v = __builtin_expect(dp != NULL, 1)
                                ? dp->vals[rk & 511u]
                                : pa73_read_with_parent_impl(w, pa, parent_pa, rk, fgran, is_w16, is_quad, parent_quad, use_union, &union_hits, use_cmpge, dense_fast);
                            rk_rbuf[rbuf_n] = rk;
                            v_rbuf[rbuf_n]  = v;
                            if (++rbuf_n == 8u) {
                                read_xor ^= rec_hash_buf8_vec(a, rk_rbuf, v_rbuf);
                                rbuf_n = 0u;
                            }
                        }
                        for (uint32_t k = 0u; k < wc16; k++) {
                            uint32_t rk = w_keys16[k];
                            uint32_t pg = rk >> 9;
                            if (__builtin_expect(!(w->page_perms[pg] & GNO_COMMUTE16_PERM_W), 0)) {
                                faults++;
                            } else {
                                DensePage73 *dp = pa->dense_ptrs[pg];
                                uint64_t val = vals[sub + w_idx16[k]];
                                if (__builtin_expect(dp != NULL, 1)) {
                                    uint32_t off = rk & 511u;
                                    undo[ulen].raw_key = rk;
                                    undo[ulen].slot_existed = GNO_COMMUTE16_UNDO_DENSE_SLOT | GNO_COMMUTE16_UNDO_EXISTED_BIT;
                                    undo[ulen].old_val = dp->vals[off];
                                    ulen++;
                                    dp->vals[off] = val;
                                    dp->epoch_bm[off >> 6] |= (1ULL << (off & 63u));
                                } else {
                                    uint64_t ov = 0;
                                    uint32_t se = pa73_exec_put_impl(pa, rk, val, w, parent_pa, fgran, &ov, &hot_ow, is_w16, is_quad, use_cmpge, dense_fast);
                                    undo[ulen].raw_key = rk; undo[ulen].slot_existed = se;
                                    undo[ulen].old_val = ov; ulen++;
                                }
                            }
                        }
                        dense_hot_ops += 16ULL;
                    } else {
                        for (uint32_t i = sub; i < sub + 16u; i++) {
                            int32_t  ko = (int32_t)key_op[i];
                            uint32_t rk = (uint32_t)ko & GNO_COMMUTE16_KEY_MASK;
                            uint32_t pg = rk >> 9;
                            if (ko < 0) {
                                if (__builtin_expect(!(w->page_perms[pg] & GNO_COMMUTE16_PERM_W), 0)) {
                                    faults++;
                                } else {
                                    uint64_t ov = 0;
                                    uint32_t se = pa73_exec_put_impl(pa, rk, vals[i], w, parent_pa, fgran, &ov, &hot_ow, is_w16, is_quad, use_cmpge, dense_fast);
                                    undo[ulen].raw_key = rk; undo[ulen].slot_existed = se;
                                    undo[ulen].old_val = ov; ulen++;
                                }
                            } else {
                                uint64_t v = pa73_read_with_parent_impl(w, pa, parent_pa, rk, fgran, is_w16, is_quad, parent_quad, use_union, &union_hits, use_cmpge, dense_fast);
                                rk_rbuf[rbuf_n] = rk;
                                v_rbuf[rbuf_n]  = v;
                                if (++rbuf_n == 8u) {
                                    read_xor ^= rec_hash_buf8_vec(a, rk_rbuf, v_rbuf);
                                    rbuf_n = 0u;
                                }
                            }
                        }
                    }
                }
            } else for (uint32_t i = base; i < end; i++) {
                if (pf_dist > 0) {
                    pa73_prefetch_op(w, pa, parent_pa, key_op[i + (uint32_t)pf_dist], fgran, is_w16, use_union, dense_fast);
                }
                int32_t  ko = (int32_t)key_op[i];
                uint32_t rk = (uint32_t)ko & GNO_COMMUTE16_KEY_MASK;
                uint32_t pg = rk >> 9;
                if (ko < 0) {
                    if (__builtin_expect(!(w->page_perms[pg] & GNO_COMMUTE16_PERM_W), 0)) {
                        faults++;
                    } else {
                        uint64_t ov = 0;
                        uint32_t se = pa73_exec_put_impl(pa, rk, vals[i], w, parent_pa, fgran, &ov, &hot_ow, is_w16, is_quad, use_cmpge, dense_fast);
                        undo[ulen].raw_key = rk; undo[ulen].slot_existed = se;
                        undo[ulen].old_val = ov; ulen++;
                    }
                } else {
                    uint64_t v = pa73_read_with_parent_impl(w, pa, parent_pa, rk, fgran, is_w16, is_quad, parent_quad, use_union, &union_hits, use_cmpge, dense_fast);
                    if (vec_rhash) {
                        rk_rbuf[rbuf_n] = rk;
                        v_rbuf[rbuf_n]  = v;
                        if (++rbuf_n == 8u) {
                            read_xor ^= rec_hash_buf8_vec(a, rk_rbuf, v_rbuf);
                            rbuf_n = 0u;
                        }
                    } else {
                        read_xor ^= mix64(((uint64_t)a << 32) | rk) ^ v;
                    }
                }
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t se = undo[u].slot_existed;
                uint32_t pg = rk >> 9, off = rk & 511u;
                uint64_t rv = (se & GNO_COMMUTE16_UNDO_EXISTED_BIT)
                    ? undo[u].old_val
                    : pa73_read_with_parent_impl(w, NULL, parent_pa, rk, fgran, is_w16, is_quad, parent_quad, 0, NULL, use_cmpge, dense_fast);
                DensePage73 *dp_u = dense_fast ? pa->dense_ptrs[pg] : pa73_get_dense(pa, pg);
                if (dp_u != NULL) dp_u->vals[off] = rv;
                else {
                    uint32_t s = se & GNO_COMMUTE16_UNDO_SLOT_MASK;
                    if (is_w16) ((Bucket16_73 *)pa->bucket_mem)[s >> 4u].val[s & 15u] = rv;
                    else        ((Bucket8_73 *)pa->bucket_mem)[s >> 3u].val[s & 7u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_COMMUTE16_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            commute16_ckpt_emit(&sh->chains[a], pa, sh->cfg.rho_thresh_pct);
            t_ckpt += (now_us() - tc0);
            ckpts_done++; next_ckpt += epoch_len;
        }
    }

    if (rbuf_n > 0u) {
        read_xor ^= rec_hash_buf_tail(a, rk_rbuf, v_rbuf, rbuf_n);
    }
    sh->asid_read_xor[a] ^= read_xor; sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w; sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos; sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_ckpt_us[a] += t_ckpt;
    sh->asid_union_read_hits[a] += union_hits;
    sh->asid_rw_batches_total[a] += rw_tot;
    sh->asid_rw_batches_fast[a] += rw_fast;
    sh->asid_rw_batches_hazard[a] += rw_haz;
    sh->asid_rw_vec8_reads[a] += rw_v8;
    sh->asid_simd_rwhaz_batches[a] += simd_haz_b;
    sh->asid_promo_slot_scans[a] += pa->promo_slot_scans;
    sh->asid_vec_write_batches[a] += vec_w_batches;
    sh->asid_vec_write_keys[a] += vec_w_keys;
    sh->asid_dense_hot_ow[a] += hot_ow;
    sh->asid_stream_read_miss_batches[a] += miss_batches;
    sh->asid_stream_read_miss_keys[a] += miss_keys;
    sh->asid_dense_meta_syncs[a] += pa->dense_meta_syncs;
    sh->asid_epoch_only_bm_folds[a] += pa->epoch_only_bm_folds;
    sh->asid_mask_rw_tails[a] += mask_tails;
    sh->asid_dense_hot_fast_ops[a] += dense_hot_ops;
}

static __attribute__((noinline)) void exec_p1_w16_ll_pf0_u0_rh0(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf0_u0_rh1(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf0_u1_rh1(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 0, 1, 1); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf4_u1_rh1(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 4, 1, 1); }
static __attribute__((noinline)) void exec_p1_generic(V73Shared *sh, uint32_t a, PackedArena73 *pa, const PackedArena73 *p, int is_w16, int is_quad, int p_quad, int pf_dist, int use_union, int vec_rh) { exec_phase1_tx_loop_impl(sh, a, pa, p, is_w16, is_quad, p_quad, pf_dist, use_union, vec_rh); }

static inline __attribute__((always_inline)) void exec_phase1_ipc_impl(
    V73Shared *sh, uint32_t a, const int is_w16
) {
    const V73Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint64_t ipc_xor = 0, cap_faults = 0, ipc_chunks_skipped = 0, ipc_batch_sec = 0;
    const int use_cmpge = (sh->cmpge_probe_mode != 0u) ? 1 : 0;
    const int dense_fast = (int)sh->dense_fast_mode;
    double ti0 = now_us();

    Commute16RingSeg flat_as_seg;
    Commute16RingSeg *first_seg = sh->rings[a].head;
    if (__builtin_expect(sh->ipc_ring_mode == GNO_COMMUTE16_IPC_FLAT_POOL, 1)) {
        flat_as_seg.descs = sh->flat_rings[a]->descs;
        flat_as_seg.count = sh->flat_rings[a]->count;
        flat_as_seg.next  = NULL;
        first_seg = &flat_as_seg;
    }
    for (Commute16RingSeg *seg = first_seg; seg; seg = seg->next) {
        for (uint32_t m = 0; m < seg->count; m++) {
            /* H2(b): 2-ahead IPC descriptor prefetch */
            if (m + 2u < seg->count) {
                const GnoCommute16IpcDesc *nd = &seg->descs[m + 2u];
                __builtin_prefetch(&sh->caps[nd->sender_asid][nd->cap_id], 0, 3);
                const PackedArena73 *nspa = sh->gen1_pa[nd->sender_asid];
                uint32_t npg = nd->base_key >> 9;
                __builtin_prefetch(&nspa->sector_bm[npg], 0, 3);
                __builtin_prefetch(&w->root_flat[nd->base_key], 0, 3);
            }
            const GnoCommute16IpcDesc *d = &seg->descs[m];
            const GnoCommute16CapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
            if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_COMMUTE16_CAP_R)) {
                cap_faults++; continue;
            }
            uint64_t acc = 0;
            uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
            uint32_t pg = d->base_key >> 9;
            uint32_t off = d->base_key & 511u;
            const PackedArena73 *spa = sh->gen1_pa[d->sender_asid];
            int sq = spa->use_quad ? 1 : 0;
            if ((spa->dense_bm[pg >> 6] & (1ULL << (pg & 63u))) != 0ULL) {
                uint32_t sdi = spa->emeta[pg].dense_idx_p1;
                acc = xor_slice64_ilp4(key_hi, d->base_key, &spa->dense_pool[sdi - 1u].vals[off]);
            } else if (fgran == GNO_COMMUTE16_FILTER_SECTOR64) {
                uint32_t sbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 3)) & 0xFFULL);
                const uint64_t *rp = (w->root_flat + ((size_t)pg << 9));
                if (sbm == 0u) {
                    ipc_chunks_skipped += 8ULL;
                    acc = xor_slice64_ilp4(key_hi, d->base_key, &rp[off]);
                } else {
                    for (uint32_t c = 0; c < 8u; c++) {
                        uint32_t coff = off + (c << 3);
                        uint32_t cbase = d->base_key + (c << 3);
                        if (!(sbm & (1u << c))) {
                            ipc_chunks_skipped++;
                            acc ^= xor_sector8_vec(key_hi, cbase, &rp[coff]);
                        } else {
                            uint64_t tmp[8] __attribute__((aligned(64)));
                            if (__builtin_expect(sh->ipc_rec_batch_mode == 2u, 0)) {
                                uint32_t sk[8] __attribute__((aligned(32)));
                                uint32_t sb[8] __attribute__((aligned(32)));
                                for (uint32_t j = 0; j < 8u; j++) sk[j] = cbase + j;
                                hash_bucket_batch_v73(sk, 8u, spa->bucket_mask, spa->hfn, is_w16, sb);
                                if (is_w16) {
                                    const Bucket16_73 *bm = (const Bucket16_73 *)spa->bucket_mem;
                                    for (uint32_t j = 0; j < 8u; j++) __builtin_prefetch(&bm[sb[j]].key_gen[0], 0, 3);
                                } else {
                                    const Bucket8_73 *bm = (const Bucket8_73 *)spa->bucket_mem;
                                    for (uint32_t j = 0; j < 8u; j++) __builtin_prefetch(&bm[sb[j]].key_gen[0], 0, 3);
                                }
                                if (sq) {
                                    for (uint32_t j = 0; j < 8u; j++) {
                                        uint64_t v = 0;
                                        if (!pa73_sparse_probe_prehashed_impl(spa, sk[j], &v, is_w16, 1, use_cmpge, sb[j])) v = rp[coff + j];
                                        tmp[j] = v;
                                    }
                                } else {
                                    for (uint32_t j = 0; j < 8u; j++) {
                                        uint64_t v = 0;
                                        if (!pa73_sparse_probe_prehashed_impl(spa, sk[j], &v, is_w16, 0, use_cmpge, sb[j])) v = rp[coff + j];
                                        tmp[j] = v;
                                    }
                                }
                                ipc_batch_sec++;
                            } else if (sq) {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa73_sparse_probe_impl(spa, cbase + j, &v, is_w16, 1, use_cmpge)) v = rp[coff + j];
                                    tmp[j] = v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa73_sparse_probe_impl(spa, cbase + j, &v, is_w16, 0, use_cmpge)) v = rp[coff + j];
                                    tmp[j] = v;
                                }
                            }
                            acc ^= xor_sector8_vec(key_hi, cbase, tmp);
                        }
                    }
                }
            } else if (fgran == GNO_COMMUTE16_FILTER_LINE128) {
                uint32_t lbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 4)) & 0xFULL);
                const uint64_t *rp = (w->root_flat + ((size_t)pg << 9));
                if (lbm == 0u) {
                    ipc_chunks_skipped += 4ULL;
                    acc = xor_slice64_ilp4(key_hi, d->base_key, &rp[off]);
                } else {
                    for (uint32_t c = 0; c < 4u; c++) {
                        uint32_t coff = off + (c << 4);
                        uint32_t cbase = d->base_key + (c << 4);
                        if (!(lbm & (1u << c))) {
                            ipc_chunks_skipped++;
                            acc ^= xor_sector16_vec(key_hi, cbase, &rp[coff]);
                        } else {
                            uint64_t tmp[16] __attribute__((aligned(64)));
                            if (sq) {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa73_sparse_probe_impl(spa, cbase + j, &v, is_w16, 1, use_cmpge)) v = rp[coff + j];
                                    tmp[j] = v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa73_sparse_probe_impl(spa, cbase + j, &v, is_w16, 0, use_cmpge)) v = rp[coff + j];
                                    tmp[j] = v;
                                }
                            }
                            acc ^= xor_sector16_vec(key_hi, cbase, tmp);
                        }
                    }
                }
            } else if (!(spa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                acc = xor_slice64_ilp4(key_hi, d->base_key, &w->root_flat[d->base_key]);
            } else {
                uint64_t tmp[GNO_COMMUTE16_SLICE_WORDS] __attribute__((aligned(64)));
                if (sq) {
                    for (uint32_t j = 0; j < GNO_COMMUTE16_SLICE_WORDS; j++) {
                        tmp[j] = pa73_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_COMMUTE16_FILTER_PAGE, is_w16, 0, 1, 0, NULL, use_cmpge, dense_fast);
                    }
                } else {
                    for (uint32_t j = 0; j < GNO_COMMUTE16_SLICE_WORDS; j++) {
                        tmp[j] = pa73_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_COMMUTE16_FILTER_PAGE, is_w16, 0, 0, 0, NULL, use_cmpge, dense_fast);
                    }
                }
                acc = xor_slice64_ilp4(key_hi, d->base_key, tmp);
            }
            ipc_xor ^= acc;
        }
    }
    sh->asid_ipc_xor[a] ^= ipc_xor; sh->asid_cap_faults[a] += cap_faults;
    sh->asid_filter_ipc_skips[a] += ipc_chunks_skipped; sh->asid_ipc_batch_sectors[a] += ipc_batch_sec; sh->asid_ipc_us[a] += (now_us() - ti0);
}
