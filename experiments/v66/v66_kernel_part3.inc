
static inline uint32_t pa66_total_unique_dirty(const PackedArena66 *pa) {
    uint32_t total = 0;
    if (pa->dense_cnt == 0u) return pa->count;
    for (uint32_t i = 0; i < pa->count; i++) {
        uint32_t rk = pa66_slot_key(pa, pa->dirty_slots[i]);
        if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) total++;
    }
    for (uint32_t i = 0; i < pa->dense_cnt; i++) total += pa->dense_pool[i].dirty_cnt;
    return total;
}

static inline size_t pa66_bucket_table_bytes(const PackedArena66 *pa) {
    return (size_t)(pa->bucket_mask + 1u) << (pa->is_w16 ? 8u : 7u);
}

typedef struct Spec16RingSeg {
    GnoSpec16IpcDesc     *descs;
    uint32_t              count;
    struct Spec16RingSeg *next;
} Spec16RingSeg;

typedef struct {
    Spec16RingSeg *head;
    Spec16RingSeg *tail;
    uint32_t       seg_cap;
} Spec16Ring;

static void spec16_ring_init(Spec16Ring *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    Spec16RingSeg *s = (Spec16RingSeg *)calloc(1, sizeof(Spec16RingSeg));
    s->descs = (GnoSpec16IpcDesc *)malloc(r->seg_cap * sizeof(GnoSpec16IpcDesc));
    r->head = r->tail = s;
}

static inline void spec16_ring_push(Spec16Ring *r, const GnoSpec16IpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        Spec16RingSeg *ns = (Spec16RingSeg *)calloc(1, sizeof(Spec16RingSeg));
        ns->descs = (GnoSpec16IpcDesc *)malloc(r->seg_cap * sizeof(GnoSpec16IpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}

static void spec16_ring_free(Spec16Ring *r) {
    Spec16RingSeg *s = r->head;
    while (s) { Spec16RingSeg *nx = s->next; free(s->descs); free(s); s = nx; }
}

typedef struct __attribute__((aligned(64))) {
    GnoSpec16IpcDesc *descs;
    uint32_t          cap;
    uint32_t          count;
    uint64_t          malloc_calls;
} Spec16FlatRing;

static void spec16_flat_ring_init(Spec16FlatRing *r, uint32_t init_cap) {
    memset(r, 0, sizeof(*r));
    void *mem = NULL;
    if (posix_memalign(&mem, 64u, (size_t)init_cap * sizeof(GnoSpec16IpcDesc)) != 0 || !mem) abort();
    r->descs = (GnoSpec16IpcDesc *)mem;
    r->cap = init_cap;
    r->count = 0u;
    r->malloc_calls = 0ULL;
}

static inline void spec16_flat_ring_push(Spec16FlatRing *r, const GnoSpec16IpcDesc *d) {
    if (__builtin_expect(r->count >= r->cap, 0)) {
        uint32_t new_cap = r->cap ? (r->cap * 2u) : GNO_SPEC16_IPC_INIT_CAP;
        void *nmem = NULL;
        if (posix_memalign(&nmem, 64u, (size_t)new_cap * sizeof(GnoSpec16IpcDesc)) != 0 || !nmem) abort();
        if (r->count > 0u) memcpy(nmem, r->descs, (size_t)r->count * sizeof(GnoSpec16IpcDesc));
        free(r->descs);
        r->descs = (GnoSpec16IpcDesc *)nmem;
        r->cap = new_cap;
        r->malloc_calls++;
    }
    r->descs[r->count++] = *d;
}

static void spec16_flat_ring_free(Spec16FlatRing *r) {
    free(r->descs);
    memset(r, 0, sizeof(*r));
}

typedef struct {
    uint32_t off_recs; /* multiple of 16 -> 64B aligned in keys[], 128B aligned in vals[] */
    uint32_t len;
} Spec16CkptSeg;

typedef struct __attribute__((aligned(64))) {
    uint32_t *keys;         /* 64B-aligned, cap_recs + 16 elements (4 B/rec) */
    uint64_t *vals;         /* 64B-aligned, cap_recs + 16 elements (8 B/rec) */
    uint32_t  cap_recs;
    uint32_t  used_recs;
    uint64_t  slab_allocs;
    uint64_t  malloc_calls;
} CkptSlab66;

static void ckpt_slab66_init(CkptSlab66 *s, uint32_t init_recs) {
    memset(s, 0, sizeof(*s));
    void *km = NULL, *vm = NULL;
    size_t kbytes = (size_t)(init_recs + GNO_SPEC16_CKPT_TAIL_PAD) * sizeof(uint32_t);
    size_t vbytes = (size_t)(init_recs + GNO_SPEC16_CKPT_TAIL_PAD) * sizeof(uint64_t);
    if (posix_memalign(&km, 64u, kbytes) != 0 || km == NULL) abort();
    if (posix_memalign(&vm, 64u, vbytes) != 0 || vm == NULL) abort();
    memset((uint32_t *)km + init_recs, 0, GNO_SPEC16_CKPT_TAIL_PAD * sizeof(uint32_t));
    memset((uint64_t *)vm + init_recs, 0, GNO_SPEC16_CKPT_TAIL_PAD * sizeof(uint64_t));
    s->keys = (uint32_t *)km;
    s->vals = (uint64_t *)vm;
    s->cap_recs = init_recs;
    s->used_recs = 0u;
}

static void ckpt_slab66_free(CkptSlab66 *s) {
    free(s->keys);
    free(s->vals);
    memset(s, 0, sizeof(*s));
}

static inline uint32_t ckpt_slab66_alloc(CkptSlab66 *s, uint32_t n_recs) {
    uint32_t need    = (n_recs ? n_recs : 1u);
    uint32_t aligned = (need + 15u) & ~15u; /* 16-rec alignment: 64B in keys[], 128B in vals[] */
    if (__builtin_expect(s->used_recs + aligned > s->cap_recs, 0)) {
        uint32_t new_cap = s->cap_recs ? (s->cap_recs * 2u) : GNO_SPEC16_CKPT_INIT_RECS;
        while (new_cap < s->used_recs + aligned) new_cap *= 2u;
        void *nk = NULL, *nv = NULL;
        if (posix_memalign(&nk, 64u, (size_t)(new_cap + GNO_SPEC16_CKPT_TAIL_PAD) * sizeof(uint32_t)) != 0 || !nk) abort();
        if (posix_memalign(&nv, 64u, (size_t)(new_cap + GNO_SPEC16_CKPT_TAIL_PAD) * sizeof(uint64_t)) != 0 || !nv) abort();
        if (s->used_recs > 0u) {
            memcpy(nk, s->keys, (size_t)s->used_recs * sizeof(uint32_t));
            memcpy(nv, s->vals, (size_t)s->used_recs * sizeof(uint64_t));
        }
        memset((uint32_t *)nk + new_cap, 0, GNO_SPEC16_CKPT_TAIL_PAD * sizeof(uint32_t));
        memset((uint64_t *)nv + new_cap, 0, GNO_SPEC16_CKPT_TAIL_PAD * sizeof(uint64_t));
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
    CkptSlab66     *slab;
    Spec16CkptSeg  segs[GNO_SPEC16_NUM_CKPTS + 1u];
    uint32_t        num_segs;
    uint32_t        total_recs;
    uint32_t        max_pg_dirty_hint;
    uint32_t        active_pages_hint;
    uint64_t        compactions;
    uint64_t        written_bytes;
} Spec16CkptChain;

static void spec16_ckpt_reset(Spec16CkptChain *c) {
    if (c->slab) c->slab->used_recs = 0u;
    c->num_segs = 0; c->total_recs = 0; c->max_pg_dirty_hint = 0; c->active_pages_hint = 0;
}

static void spec16_ckpt_emit(Spec16CkptChain *c, PackedArena66 *pa, uint32_t rho_thresh_pct) {
    uint32_t k_unique = 0, k_epoch = 0;
    if (pa->dense_cnt == 0u) {
        k_unique = pa->count;
        k_epoch = pa->epoch_cnt;
    } else {
        for (uint32_t i = 0; i < pa->count; i++) {
            uint32_t rk = pa66_slot_key(pa, pa->dirty_slots[i]);
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_unique++;
        }
        for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
            uint32_t rk = pa66_slot_key(pa, pa->epoch_slots[i]);
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_epoch++;
        }
        for (uint32_t i = 0; i < pa->dense_cnt; i++) {
            DensePage66 *dp = &pa->dense_pool[i];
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
        uint32_t off_recs = ckpt_slab66_alloc(c->slab, k_unique);
        uint32_t * __restrict kbuf = c->slab->keys + off_recs;
        uint64_t * __restrict vbuf = c->slab->vals + off_recs;
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t sl = pa->dirty_slots[i];
                kbuf[idx] = pa66_slot_key(pa, sl);
                vbuf[idx] = pa66_slot_val(pa, sl);
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t sl = pa->dirty_slots[i];
                uint32_t rk = pa66_slot_key(pa, sl);
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    kbuf[idx] = rk; vbuf[idx] = pa66_slot_val(pa, sl); idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage66 *dp = &pa->dense_pool[i];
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
        c->written_bytes += (uint64_t)idx * GNO_SPEC16_CKPT_REC_BYTES;
    } else {
        uint32_t off_recs = ckpt_slab66_alloc(c->slab, k_epoch);
        uint32_t * __restrict kbuf = c->slab->keys + off_recs;
        uint64_t * __restrict vbuf = c->slab->vals + off_recs;
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t sl = pa->epoch_slots[i];
                kbuf[idx] = pa66_slot_key(pa, sl);
                vbuf[idx] = pa66_slot_val(pa, sl);
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t sl = pa->epoch_slots[i];
                uint32_t rk = pa66_slot_key(pa, sl);
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    kbuf[idx] = rk; vbuf[idx] = pa66_slot_val(pa, sl); idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage66 *dp = &pa->dense_pool[i];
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
        c->written_bytes += (uint64_t)idx * GNO_SPEC16_CKPT_REC_BYTES;
    }

    if (pa->epoch_cnt > 0u) {
        pa->epoch_gen++;
        if (pa->epoch_gen == 0u) {
            if (pa->is_w16) {
                Bucket16_66 *b16 = (Bucket16_66 *)pa->bucket_mem;
                for (uint32_t i = 0; i < PACKED66_NUM_BUCKETS16; i++) memset(b16[i].epoch_stamp, 0, sizeof(b16[i].epoch_stamp));
            } else {
                Bucket8_66 *b8 = (Bucket8_66 *)pa->bucket_mem;
                for (uint32_t i = 0; i < PACKED66_NUM_BUCKETS8; i++) memset(b8[i].epoch_stamp, 0, sizeof(b8[i].epoch_stamp));
            }
            pa->epoch_gen = 1u;
        }
        pa->epoch_cnt = 0;
        for (uint32_t i = 0; i < pa->touched_cnt; i++) pa->emeta[pa->touched_pages[i]].epoch_cnt = 0u;
    }
    pa->max_epoch_pg_dirty = 0;
    for (uint32_t i = 0; i < pa->dense_cnt; i++) {
        DensePage66 *dp = &pa->dense_pool[i];
        memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
        dp->epoch_cnt = 0;
    }
}

typedef struct {
    const V66Workload *w;
    GnoSpec16Config    cfg;
    uint32_t           mode;
    uint32_t           filter_gran;
    uint32_t           is_w16;
    uint32_t           adapt_pf_mode;
    uint32_t           rec_m4;
    uint32_t           union_filter_mode;
    uint32_t           read_hash_mode;
    uint32_t           ipc_ring_mode;
    uint32_t           eff_promote_thresh;
    PackedArena66     *gen1_pa[GNO_SPEC16_GEN1_END];
    GnoSpec16CapEntry *caps[GNO_SPEC16_GEN1_END];
    uint32_t           cap_cnt[GNO_SPEC16_GEN1_END];
    Spec16Ring         rings[GNO_SPEC16_NUM_ASIDS];
    Spec16FlatRing    *flat_rings[GNO_SPEC16_NUM_ASIDS];
    Spec16CkptChain    chains[GNO_SPEC16_NUM_ASIDS];

    uint32_t           dag_q[32];
    _Atomic uint32_t   dag_ready[32];
    _Atomic uint32_t   dag_head;
    _Atomic uint32_t   dag_tail;
    _Atomic uint32_t   dag_done;
    _Atomic uint64_t   p0_dirty_sum;
    _Atomic uint64_t   p0_active_pages_sum;
    _Atomic uint32_t   p0_done_cnt;

    _Atomic uint32_t   rec_next_asid;
    uint64_t           asid_rec_xor[GNO_SPEC16_NUM_ASIDS];
    uint64_t           asid_rec_promoted[GNO_SPEC16_NUM_ASIDS];
    uint64_t           asid_pass0_skips[GNO_SPEC16_NUM_ASIDS];
    uint64_t           asid_rec_fast_pairs[GNO_SPEC16_NUM_ASIDS];
    uint64_t           asid_rec_m4_fast_pages[GNO_SPEC16_NUM_ASIDS];
    uint64_t           asid_filter_ipc_skips[GNO_SPEC16_NUM_ASIDS];
    uint64_t           asid_filter_rec_skips[GNO_SPEC16_NUM_ASIDS];
    uint64_t           asid_slot_undos[GNO_SPEC16_NUM_ASIDS];
    uint64_t           asid_adaptive_quad[GNO_SPEC16_NUM_ASIDS];

    uint64_t asid_read_xor[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_ipc_xor[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_faults[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_cap_faults[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_comm_w[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_abort_w[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_ipc_comm[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_ipc_abort[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_exec_promoted[GNO_SPEC16_NUM_ASIDS];
    double   asid_ipc_us[GNO_SPEC16_NUM_ASIDS];
    double   asid_ckpt_us[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_pf_enabled_p0[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_pf_enabled_p1[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_pf_enabled_rec[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_union_enabled_p1[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_vec_rhash_p1[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_union_read_hits[GNO_SPEC16_NUM_ASIDS];
    uint64_t asid_ipc_mallocs[GNO_SPEC16_NUM_ASIDS];
} V66Shared;

static inline uint32_t predict_recs_v66(const V66Shared *sh, uint32_t asid) {
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 2048u;
    double avg_dirty = (double)atomic_load_explicit(&sh->p0_dirty_sum, memory_order_relaxed) / (double)done;
    double ratio = (double)sh->w->p1_len[asid] / (double)(sh->w->p0_len[1] ? sh->w->p0_len[1] : 1u);
    double pred = avg_dirty * pow(ratio > 0.1 ? ratio : 0.1, 0.85) * ((double)sh->cfg.headroom_pct / 100.0);
    return (uint32_t)pred + 64u;
}

static inline uint32_t resolve_quad_v66(const V66Shared *sh) {
    if (sh->cfg.probe_step_mode == GNO_SPEC16_PROBE_LINEAR) return 0u;
    if (sh->cfg.probe_step_mode == GNO_SPEC16_PROBE_QUAD) return 1u;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 0u;
    uint64_t avg_active = atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
    return (avg_active < 640ULL) ? 1u : 0u;
}

static inline void dag_enqueue_v66(V66Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

typedef struct { uint32_t raw_key; uint32_t slot; int existed; uint64_t old_val; } Spec16Undo;

typedef struct {
    uint32_t tx;
    uint32_t msg_seq;
    uint64_t read_xor;
    uint64_t faults;
    uint64_t comm_w;
    uint64_t abort_w;
    uint64_t ipc_comm;
    uint64_t ipc_abort;
    uint64_t slot_undos;
    double   t_ipc;
} V66Phase0State;

static inline __attribute__((always_inline)) void exec_phase0_loop_range_impl(
    V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st,
    uint32_t start_base, uint32_t limit_n,
    const int is_w16, const int is_quad, const int pf_dist, const int vec_rhash
) {
    const V66Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t tx = st->tx;
    uint32_t msg_seq = st->msg_seq;

    Spec16Undo undo[GNO_SPEC16_TX_BATCH];
    uint64_t read_xor = st->read_xor, faults = st->faults, comm_w = st->comm_w;
    uint64_t abort_w = st->abort_w, ipc_comm = st->ipc_comm, ipc_abort = st->ipc_abort;
    uint64_t slot_undos = st->slot_undos;
    double t_ipc = st->t_ipc;
    uint32_t rk_rbuf[8] __attribute__((aligned(64)));
    uint64_t v_rbuf[8]  __attribute__((aligned(64)));
    uint32_t rbuf_n = 0u;
    (void)rk_rbuf; (void)v_rbuf; (void)rbuf_n;

    for (uint32_t base = start_base; base < limit_n; base += GNO_SPEC16_TX_BATCH, tx++) {
        uint32_t end = base + GNO_SPEC16_TX_BATCH;
        if (end > limit_n) end = limit_n;
        uint32_t ulen = 0;
        const uint32_t * __restrict key_op = w->p0_key_op[a];
        const uint64_t * __restrict vals   = w->p0_vals[a];
        for (uint32_t i = base; i < end; i++) {
            if (pf_dist > 0) {
                pa66_prefetch_op(w, pa, NULL, key_op[i + (uint32_t)pf_dist], fgran, is_w16, 0);
            }
            int32_t  ko = (int32_t)key_op[i];
            uint32_t rk = (uint32_t)ko & GNO_SPEC16_KEY_MASK;
            uint32_t pg = rk >> 9;
            if (ko < 0) {
                if (__builtin_expect(!(w->page_perms[pg] & GNO_SPEC16_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa66_exec_put_impl(pa, rk, vals[i], w, NULL, fgran, &ex, &ov, is_w16, is_quad);
                    undo[ulen].raw_key = rk; undo[ulen].slot = slot;
                    undo[ulen].existed = ex; undo[ulen].old_val = ov; ulen++;
                }
            } else {
                uint64_t v = pa66_read_with_parent_impl(w, pa, NULL, rk, fgran, is_w16, is_quad, 0, 0, NULL);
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
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9, off = rk & 511u;
                uint64_t rv = undo[u].existed ? undo[u].old_val : w->root_flat[rk];
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) pa->dense_pool[di - 1u].vals[off] = rv;
                else {
                    uint32_t sl = undo[u].slot;
                    if (is_w16) ((Bucket16_66 *)pa->bucket_mem)[sl >> 4u].val[sl & 15u] = rv;
                    else        ((Bucket8_66 *)pa->bucket_mem)[sl >> 3u].val[sl & 7u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen; ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key66(&w->p0_key_op[a][base], end - base, m);
                uint32_t cid = sh->cap_cnt[a]++;
                uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_SPEC16_CAP_CONSUME : (GNO_SPEC16_CAP_R | GNO_SPEC16_CAP_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a; sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_SPEC16_SLICE_WORDS; sh->caps[a][cid].perms = perms;
                sh->caps[a][cid].gen_tag = gtag; sh->caps[a][cid].revoked = 0u;
                GnoSpec16IpcDesc d = { cid, a, bk, GNO_SPEC16_SLICE_WORDS, gtag, 0u };
                if (__builtin_expect(sh->ipc_ring_mode == GNO_SPEC16_IPC_FLAT_POOL, 1)) {
                    spec16_flat_ring_push(sh->flat_rings[dst], &d);
                } else {
                    if (sh->rings[dst].tail->count >= sh->rings[dst].seg_cap) sh->asid_ipc_mallocs[a] += 2ULL;
                    spec16_ring_push(&sh->rings[dst], &d);
                }
                if ((msg_seq % 16u) == 5u) { sh->caps[a][cid].revoked = 1u; sh->caps[a][cid].gen_tag++; }
                ipc_comm++; msg_seq++;
            }
            t_ipc += (now_us() - ti0);
        }
    }

    if (vec_rhash && rbuf_n > 0u) {
        read_xor ^= rec_hash_buf_tail(a, rk_rbuf, v_rbuf, rbuf_n);
    }
    st->tx = tx; st->msg_seq = msg_seq;
    st->read_xor = read_xor; st->faults = faults; st->comm_w = comm_w;
    st->abort_w = abort_w; st->ipc_comm = ipc_comm; st->ipc_abort = ipc_abort;
    st->slot_undos = slot_undos; st->t_ipc = t_ipc;
}

static __attribute__((noinline)) void exec_p0_w8_lin_pf0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim)  { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 0, 0, 0, 0); }
static __attribute__((noinline)) void exec_p0_w8_lin_pf4_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim)  { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 0, 0, 4, 0); }
static __attribute__((noinline)) void exec_p0_w8_quad_pf0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim) { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 0, 1, 0, 0); }
static __attribute__((noinline)) void exec_p0_w16_lin_pf0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim) { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 1, 0, 0, 0); }
static __attribute__((noinline)) void exec_p0_w16_lin_pf4_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim) { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 1, 0, 4, 0); }
static __attribute__((noinline)) void exec_p0_w16_quad_pf0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim){ exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 1, 1, 0, 0); }
static __attribute__((noinline)) void exec_p0_w8_lin_pf0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim)  { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 0, 0, 0, 1); }
static __attribute__((noinline)) void exec_p0_w8_lin_pf4_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim)  { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 0, 0, 4, 1); }
static __attribute__((noinline)) void exec_p0_w8_quad_pf0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim) { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 0, 1, 0, 1); }
static __attribute__((noinline)) void exec_p0_w16_lin_pf0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim) { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 1, 0, 0, 1); }
static __attribute__((noinline)) void exec_p0_w16_lin_pf4_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim) { exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 1, 0, 4, 1); }
static __attribute__((noinline)) void exec_p0_w16_quad_pf0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st, uint32_t sb, uint32_t lim){ exec_phase0_loop_range_impl(sh, a, pa, st, sb, lim, 1, 1, 0, 1); }

static inline void dispatch_p0_v66(V66Shared *sh, uint32_t a, PackedArena66 *pa, V66Phase0State *st,
                                   uint32_t sb, uint32_t lim, int is_quad, int pf4, int vec_rh) {
    if (sh->is_w16) {
        if (is_quad) { if (vec_rh) exec_p0_w16_quad_pf0_rh1(sh, a, pa, st, sb, lim); else exec_p0_w16_quad_pf0_rh0(sh, a, pa, st, sb, lim); }
        else if (pf4){ if (vec_rh) exec_p0_w16_lin_pf4_rh1(sh, a, pa, st, sb, lim);  else exec_p0_w16_lin_pf4_rh0(sh, a, pa, st, sb, lim); }
        else         { if (vec_rh) exec_p0_w16_lin_pf0_rh1(sh, a, pa, st, sb, lim);  else exec_p0_w16_lin_pf0_rh0(sh, a, pa, st, sb, lim); }
    } else {
        if (is_quad) { if (vec_rh) exec_p0_w8_quad_pf0_rh1(sh, a, pa, st, sb, lim);  else exec_p0_w8_quad_pf0_rh0(sh, a, pa, st, sb, lim); }
        else if (pf4){ if (vec_rh) exec_p0_w8_lin_pf4_rh1(sh, a, pa, st, sb, lim);   else exec_p0_w8_lin_pf4_rh0(sh, a, pa, st, sb, lim); }
        else         { if (vec_rh) exec_p0_w8_lin_pf0_rh1(sh, a, pa, st, sb, lim);   else exec_p0_w8_lin_pf0_rh0(sh, a, pa, st, sb, lim); }
    }
}

static void exec_phase0_v66(V66Shared *sh, uint32_t a) {
    PackedArena66 *pa = sh->gen1_pa[a];
    uint32_t n = sh->w->p0_len[a];
    uint32_t est_w = (n * 60u) / 100u + 64u;
    uint32_t p0_quad = (sh->cfg.probe_step_mode == GNO_SPEC16_PROBE_QUAD) ? 1u : 0u;
    pa66_reset(pa, sh->cfg.hash_fn, est_w, sh->eff_promote_thresh, sh->cfg.skew_mult,
               sh->cfg.load_factor_pct, p0_quad, sh->is_w16);

    V66Phase0State st;
    memset(&st, 0, sizeof(st));

    const int p0_vec_rh = (sh->read_hash_mode == GNO_SPEC16_RHASH_ALWAYS) ? 1 : 0;
    if (p0_quad || sh->adapt_pf_mode == GNO_SPEC16_PF_OFF) {
        dispatch_p0_v66(sh, a, pa, &st, 0u, n, (int)p0_quad, 0, p0_vec_rh);
    } else if (sh->adapt_pf_mode == GNO_SPEC16_PF_ALWAYS4) {
        sh->asid_pf_enabled_p0[a] = 1u;
        dispatch_p0_v66(sh, a, pa, &st, 0u, n, 0, 1, p0_vec_rh);
    } else {
        uint32_t w_end = (n < GNO_SPEC16_PF_P0_WARMUP_OPS) ? n : GNO_SPEC16_PF_P0_WARMUP_OPS;
        dispatch_p0_v66(sh, a, pa, &st, 0u, w_end, 0, 0, p0_vec_rh);
        if (w_end < n) {
            int use_pf4 = (pa->active_pages >= GNO_SPEC16_PF_P0_ACTIVE_THRESH) &&
                          (pa66_bucket_table_bytes(pa) >= GNO_SPEC16_PF_P0_TABLE_BYTES_THRESH);
            if (use_pf4) sh->asid_pf_enabled_p0[a] = 1u;
            dispatch_p0_v66(sh, a, pa, &st, w_end, n, 0, use_pf4, p0_vec_rh);
        }
    }

    sh->asid_read_xor[a] ^= st.read_xor; sh->asid_faults[a] += st.faults;
    sh->asid_comm_w[a] += st.comm_w; sh->asid_abort_w[a] += st.abort_w;
    sh->asid_slot_undos[a] += st.slot_undos; sh->asid_ipc_comm[a] += st.ipc_comm;
    sh->asid_ipc_abort[a] += st.ipc_abort; sh->asid_ipc_us[a] += st.t_ipc;
    sh->asid_exec_promoted[a] += pa->pages_promoted;

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, pa66_total_unique_dirty(pa), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    uint32_t c0 = 6u + 2u * (a - 1u);
    dag_enqueue_v66(sh, a);
    dag_enqueue_v66(sh, c0);
    dag_enqueue_v66(sh, c0 + 1u);
}

static inline __attribute__((always_inline)) void exec_phase1_tx_loop_impl(
    V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *parent_pa,
    const int is_w16, const int is_quad, const int parent_quad, const int pf_dist,
    const int use_union, const int vec_rhash
) {
    const V66Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_SPEC16_NUM_CKPTS;
    if (epoch_len < GNO_SPEC16_TX_BATCH) epoch_len = GNO_SPEC16_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;

    Spec16Undo undo[GNO_SPEC16_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, slot_undos = 0, union_hits = 0;
    double t_ckpt = 0.0;
    uint32_t rk_rbuf[8] __attribute__((aligned(64)));
    uint64_t v_rbuf[8]  __attribute__((aligned(64)));
    uint32_t rbuf_n = 0u;
    (void)rk_rbuf; (void)v_rbuf; (void)rbuf_n;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_SPEC16_TX_BATCH, tx++) {
        uint32_t end = base + GNO_SPEC16_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        const uint32_t * __restrict key_op = w->p1_key_op[a];
        const uint64_t * __restrict vals   = w->p1_vals[a];
        for (uint32_t i = base; i < end; i++) {
            if (pf_dist > 0) {
                pa66_prefetch_op(w, pa, parent_pa, key_op[i + (uint32_t)pf_dist], fgran, is_w16, use_union);
            }
            int32_t  ko = (int32_t)key_op[i];
            uint32_t rk = (uint32_t)ko & GNO_SPEC16_KEY_MASK;
            uint32_t pg = rk >> 9;
            if (ko < 0) {
                if (__builtin_expect(!(w->page_perms[pg] & GNO_SPEC16_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa66_exec_put_impl(pa, rk, vals[i], w, parent_pa, fgran, &ex, &ov, is_w16, is_quad);
                    undo[ulen].raw_key = rk; undo[ulen].slot = slot;
                    undo[ulen].existed = ex; undo[ulen].old_val = ov; ulen++;
                }
            } else {
                uint64_t v = pa66_read_with_parent_impl(w, pa, parent_pa, rk, fgran, is_w16, is_quad, parent_quad, use_union, &union_hits);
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
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9, off = rk & 511u;
                uint64_t rv = undo[u].existed
                    ? undo[u].old_val
                    : pa66_read_with_parent_impl(w, NULL, parent_pa, rk, fgran, is_w16, is_quad, parent_quad, 0, NULL);
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) pa->dense_pool[di - 1u].vals[off] = rv;
                else {
                    uint32_t s = undo[u].slot;
                    if (is_w16) ((Bucket16_66 *)pa->bucket_mem)[s >> 4u].val[s & 15u] = rv;
                    else        ((Bucket8_66 *)pa->bucket_mem)[s >> 3u].val[s & 7u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_SPEC16_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            spec16_ckpt_emit(&sh->chains[a], pa, sh->cfg.rho_thresh_pct);
            t_ckpt += (now_us() - tc0);
            ckpts_done++; next_ckpt += epoch_len;
        }
    }

    if (vec_rhash && rbuf_n > 0u) {
        read_xor ^= rec_hash_buf_tail(a, rk_rbuf, v_rbuf, rbuf_n);
    }
    sh->asid_read_xor[a] ^= read_xor; sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w; sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos; sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_ckpt_us[a] += t_ckpt;
    sh->asid_union_read_hits[a] += union_hits;
}

static __attribute__((noinline)) void exec_p1_w8_ll_pf0_u0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf0_u0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf0_u1_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 0, 1, 0); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf0_u1_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 0, 1, 1); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf4_u0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 4, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf4_u0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 4, 0, 1); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf4_u1_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 4, 1, 0); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf4_u1_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 4, 1, 1); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf0_u0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf0_u0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf0_u1_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 0, 1, 0); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf0_u1_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 0, 1, 1); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf4_u0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 4, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf4_u0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 4, 0, 1); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf4_u1_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 4, 1, 0); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf4_u1_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 4, 1, 1); }
static __attribute__((noinline)) void exec_p1_w8_qq_pf0_u0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 1, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_qq_pf0_u0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 1, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w8_qq_pf0_u1_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 1, 0, 1, 0); }
static __attribute__((noinline)) void exec_p1_w8_qq_pf0_u1_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 1, 0, 1, 1); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf0_u0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf0_u0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf0_u1_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 0, 1, 0); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf0_u1_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 0, 1, 1); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf4_u0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 4, 0, 0); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf4_u0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 4, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf4_u1_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 4, 1, 0); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf4_u1_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 4, 1, 1); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf0_u0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf0_u0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf0_u1_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 0, 1, 0); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf0_u1_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 0, 1, 1); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf4_u0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 4, 0, 0); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf4_u0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 4, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf4_u1_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 4, 1, 0); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf4_u1_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 4, 1, 1); }
static __attribute__((noinline)) void exec_p1_w16_qq_pf0_u0_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 1, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w16_qq_pf0_u0_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 1, 0, 0, 1); }
static __attribute__((noinline)) void exec_p1_w16_qq_pf0_u1_rh0(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 1, 0, 1, 0); }
static __attribute__((noinline)) void exec_p1_w16_qq_pf0_u1_rh1(V66Shared *sh, uint32_t a, PackedArena66 *pa, const PackedArena66 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 1, 0, 1, 1); }

static inline __attribute__((always_inline)) void exec_phase1_ipc_impl(
    V66Shared *sh, uint32_t a, const int is_w16
) {
    const V66Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint64_t ipc_xor = 0, cap_faults = 0, ipc_chunks_skipped = 0;
    double ti0 = now_us();

    Spec16RingSeg flat_as_seg;
    Spec16RingSeg *first_seg = sh->rings[a].head;
    if (__builtin_expect(sh->ipc_ring_mode == GNO_SPEC16_IPC_FLAT_POOL, 1)) {
        flat_as_seg.descs = sh->flat_rings[a]->descs;
        flat_as_seg.count = sh->flat_rings[a]->count;
        flat_as_seg.next  = NULL;
        first_seg = &flat_as_seg;
    }
    for (Spec16RingSeg *seg = first_seg; seg; seg = seg->next) {
        for (uint32_t m = 0; m < seg->count; m++) {
            /* H2(b): 2-ahead IPC descriptor prefetch */
            if (m + 2u < seg->count) {
                const GnoSpec16IpcDesc *nd = &seg->descs[m + 2u];
                __builtin_prefetch(&sh->caps[nd->sender_asid][nd->cap_id], 0, 3);
                const PackedArena66 *nspa = sh->gen1_pa[nd->sender_asid];
                uint32_t npg = nd->base_key >> 9;
                __builtin_prefetch(&nspa->sector_bm[npg], 0, 3);
                __builtin_prefetch(&w->root_flat[nd->base_key], 0, 3);
            }
            const GnoSpec16IpcDesc *d = &seg->descs[m];
            const GnoSpec16CapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
            if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_SPEC16_CAP_R)) {
                cap_faults++; continue;
            }
            uint64_t acc = 0;
            uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
            uint32_t pg = d->base_key >> 9;
            uint32_t off = d->base_key & 511u;
            const PackedArena66 *spa = sh->gen1_pa[d->sender_asid];
            int sq = spa->use_quad ? 1 : 0;
            if ((spa->dense_bm[pg >> 6] & (1ULL << (pg & 63u))) != 0ULL) {
                uint32_t sdi = spa->emeta[pg].dense_idx_p1;
                acc = xor_slice64_ilp4(key_hi, d->base_key, &spa->dense_pool[sdi - 1u].vals[off]);
            } else if (fgran == GNO_SPEC16_FILTER_SECTOR64) {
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
                            /* H2(b): 100%-vectorized dirty-sector IPC hashing */
                            uint64_t tmp[8] __attribute__((aligned(64)));
                            if (sq) {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa66_sparse_probe_impl(spa, cbase + j, &v, is_w16, 1)) v = rp[coff + j];
                                    tmp[j] = v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa66_sparse_probe_impl(spa, cbase + j, &v, is_w16, 0)) v = rp[coff + j];
                                    tmp[j] = v;
                                }
                            }
                            acc ^= xor_sector8_vec(key_hi, cbase, tmp);
                        }
                    }
                }
            } else if (fgran == GNO_SPEC16_FILTER_LINE128) {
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
                                    if (!pa66_sparse_probe_impl(spa, cbase + j, &v, is_w16, 1)) v = rp[coff + j];
                                    tmp[j] = v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa66_sparse_probe_impl(spa, cbase + j, &v, is_w16, 0)) v = rp[coff + j];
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
                uint64_t tmp[GNO_SPEC16_SLICE_WORDS] __attribute__((aligned(64)));
                if (sq) {
                    for (uint32_t j = 0; j < GNO_SPEC16_SLICE_WORDS; j++) {
                        tmp[j] = pa66_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_SPEC16_FILTER_PAGE, is_w16, 0, 1, 0, NULL);
                    }
                } else {
                    for (uint32_t j = 0; j < GNO_SPEC16_SLICE_WORDS; j++) {
                        tmp[j] = pa66_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_SPEC16_FILTER_PAGE, is_w16, 0, 0, 0, NULL);
                    }
                }
                acc = xor_slice64_ilp4(key_hi, d->base_key, tmp);
            }
            ipc_xor ^= acc;
        }
    }
    sh->asid_ipc_xor[a] ^= ipc_xor; sh->asid_cap_faults[a] += cap_faults;
    sh->asid_filter_ipc_skips[a] += ipc_chunks_skipped; sh->asid_ipc_us[a] += (now_us() - ti0);
}
