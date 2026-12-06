"""Deterministic C source builder for GPU-Native OS v6.6 (`GNO-FUSE`).
Generates `experiments/v66/kernel_abi_v66.h` and `experiments/v66/v66_kernel.c` from `v6.5`
so the PR diff stays concise and auditable while CI compiles full native C11+AVX-512 code.
"""
import os

V66_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(V66_DIR))


def ensure_v66_sources(force: bool = False) -> None:
    hdr = os.path.join(V66_DIR, "kernel_abi_v66.h")
    src_c = os.path.join(V66_DIR, "v66_kernel.c")
    v65_c = os.path.join(REPO, "experiments/v65/v65_kernel.c")
    this_py = os.path.abspath(__file__)
    if not force and os.path.exists(hdr) and os.path.exists(src_c):
        m_out = min(os.path.getmtime(hdr), os.path.getmtime(src_c))
        if m_out >= max(os.path.getmtime(v65_c), os.path.getmtime(this_py)):
            return

    # 1. Generate kernel_abi_v66.h
    with open(os.path.join(REPO, "experiments/v65/kernel_abi_v65.h"), "r", encoding="utf-8") as f:
        h = f.read()

    h = h.replace("GNO_KERNEL_ABI_V65_H", "GNO_KERNEL_ABI_V66_H")
    h = h.replace("GNO_ADAPT65_MODE_ADAPT", "GNO_FUSE66_MODE_FUSE")
    h = h.replace("GNO_ADAPT65_", "GNO_FUSE66_")
    h = h.replace("GnoAdapt65", "GnoFuse66")
    h = h.replace("gno_v65_run_adapt_bench", "gno_v66_run_fuse_bench")
    h = h.replace("gno_v65_pool_shutdown", "gno_v66_pool_shutdown")

    old_cfg_tail = """    uint32_t wave_read_batch; /* 1 = 8-wide AVX-512DQ micro-batched exec read mix64/XOR wavefront, 0 = scalar */
} GnoFuse66Config;"""

    new_cfg_tail = """    uint32_t wave_read_batch; /* 1 = 8-wide AVX-512DQ micro-batched exec read mix64/XOR wavefront, 0 = scalar */
    uint32_t flat_ring;       /* 1 = pre-allocated zero-malloc flat IPC ring & cap arena, 0 = linked malloc */
    uint32_t rec_fused_unique;/* 1 = flat SoA recovery sweep + unique-key skip-dup insert on compacted segs */
    uint32_t rec_pf;          /* 1 = dist=4 hash-bucket prefetch in recovery insert loop, 0 = off */
} GnoFuse66Config;"""
    assert old_cfg_tail in h, "old_cfg_tail not found"
    h = h.replace(old_cfg_tail, new_cfg_tail, 1)

    old_res_field = "    uint64_t wave_read_flushes;\n"
    new_res_field = """    uint64_t wave_read_flushes;
    uint64_t ipc_alloc_calls;
    uint64_t rec_unique_inserts;
"""
    assert old_res_field in h, "old_res_field not found"
    h = h.replace(old_res_field, new_res_field, 1)

    with open(os.path.join(REPO, "experiments/v66/kernel_abi_v66.h"), "w", encoding="utf-8") as f:
        f.write(h)

    # 2. Generate v66_kernel.c from v65_kernel.c
    with open(os.path.join(REPO, "experiments/v65/v65_kernel.c"), "r", encoding="utf-8") as f:
        c = f.read()

    c = c.replace("v6.5 Kernel (`GNO-ADAPT`)", "v6.6 Kernel (`GNO-FUSE`)")
    c = c.replace("kernel_abi_v65.h", "kernel_abi_v66.h")
    c = c.replace("GNO_ADAPT65_MODE_ADAPT", "GNO_FUSE66_MODE_FUSE")
    c = c.replace("GNO_ADAPT65_", "GNO_FUSE66_")
    c = c.replace("GnoAdapt65", "GnoFuse66")
    c = c.replace("gno_v65_run_adapt_bench", "gno_v66_run_fuse_bench")
    c = c.replace("gno_v65_pool_shutdown", "gno_v66_pool_shutdown")
    c = c.replace("V65Workload", "V66Workload")
    c = c.replace("V65Shared", "V66Shared")
    c = c.replace("PackedArena65", "PackedArena66")
    c = c.replace("PACKED65_", "PACKED66_")
    c = c.replace("KeyBucket8_65", "KeyBucket8_66")
    c = c.replace("ValBucket8_65", "ValBucket8_66")
    c = c.replace("DenseBm65", "DenseBm66")
    c = c.replace("ExecMeta65", "ExecMeta66")
    c = c.replace("Adapt65", "Fuse66")
    c = c.replace("adapt65_", "fuse66_")
    c = c.replace("PosixMsg65", "PosixMsg66")
    c = c.replace("pa65_", "pa66_")
    c = c.replace("pool65_", "pool66_")
    c = c.replace("g_pool65", "g_pool66")
    c = c.replace("_v65", "_v66")
    c = c.replace("derive_ipc_base_key65", "derive_ipc_base_key66")

    # Add pa66_rec_put_unique_impl right after pa66_rec_put_impl (skips duplicate cmpeq on guaranteed-unique seg0)
    marker_rec_put_end = "static inline uint32_t pa66_total_unique_dirty("
    idx_rpe = c.index(marker_rec_put_end)

    unique_put_fn = """static inline __attribute__((always_inline)) void pa66_rec_put_unique_impl(
    PackedArena66 *a, uint32_t rk, uint64_t val, uint32_t filter_gran, const int is_quad, const int is_sec64
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v66(rk, b_mask, a->hfn);
    uint32_t step = 1u;
    KeyBucket8_66 *kbs = a->key_buckets;
    ValBucket8_66 *vbs = a->val_buckets;
#if defined(__AVX2__)
    const __m256i v_gmask = _mm256_set1_epi32((int)(~GNO_FUSE66_KEY_MASK));
    const __m256i v_ghi   = _mm256_set1_epi32((int)g_hi);
    while (1) {
        KeyBucket8_66 *kb = &kbs[b_idx];
        __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
        int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xFF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
            kb->key_gen[lane] = target;
            vbs[b_idx].val[lane] = val;
            uint32_t pg = rk >> 9;
            uint64_t pbit = 1ULL << (pg & 63u);
            if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                a->page_dirty_bm[pg >> 6] |= pbit;
                a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
            }
            if (is_sec64) {
                a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
            } else if (filter_gran == GNO_FUSE66_FILTER_LINE128) {
                a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
            }
            return;
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    pa66_rec_put_impl(a, rk, val, filter_gran, is_quad, is_sec64);
#endif
}

"""
    c = c[:idx_rpe] + unique_put_fn + c[idx_rpe:]

    # Add alloc_calls tracking to Fuse66Ring (linked mode) and flat ring struct
    old_ring = """typedef struct {
    Fuse66RingSeg *head;
    Fuse66RingSeg *tail;
    uint32_t      seg_cap;
} Fuse66Ring;

static void fuse66_ring_init(Fuse66Ring *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    Fuse66RingSeg *s = (Fuse66RingSeg *)calloc(1, sizeof(Fuse66RingSeg));
    s->descs = (GnoFuse66IpcDesc *)malloc(r->seg_cap * sizeof(GnoFuse66IpcDesc));
    r->head = r->tail = s;
}

static inline void fuse66_ring_push(Fuse66Ring *r, const GnoFuse66IpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        Fuse66RingSeg *ns = (Fuse66RingSeg *)calloc(1, sizeof(Fuse66RingSeg));
        ns->descs = (GnoFuse66IpcDesc *)malloc(r->seg_cap * sizeof(GnoFuse66IpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}"""

    new_ring = """typedef struct {
    Fuse66RingSeg *head;
    Fuse66RingSeg *tail;
    uint32_t       seg_cap;
    uint64_t       alloc_calls;
} Fuse66Ring;

typedef struct {
    GnoFuse66IpcDesc *descs;
    uint32_t          cap;
} Fuse66FlatRingArena;

typedef struct {
    GnoFuse66CapEntry *caps;
    uint32_t           cap;
} Fuse66CapArena;

static void fuse66_flat_ring_ensure(Fuse66FlatRingArena *fr, uint32_t need) {
    if (need <= fr->cap) return;
    uint32_t ncap = fr->cap ? fr->cap : 4096u;
    while (ncap < need) ncap <<= 1;
    void *p = NULL;
    if (posix_memalign(&p, 64u, (size_t)ncap * sizeof(GnoFuse66IpcDesc)) != 0 || !p) abort();
    if (fr->descs) {
        memcpy(p, fr->descs, (size_t)fr->cap * sizeof(GnoFuse66IpcDesc));
        free(fr->descs);
    }
    fr->descs = (GnoFuse66IpcDesc *)p;
    fr->cap = ncap;
}

static void fuse66_cap_arena_ensure(Fuse66CapArena *ca, uint32_t need) {
    if (need <= ca->cap) return;
    uint32_t ncap = ca->cap ? ca->cap : 8192u;
    while (ncap < need) ncap <<= 1;
    void *p = NULL;
    if (posix_memalign(&p, 64u, (size_t)ncap * sizeof(GnoFuse66CapEntry)) != 0 || !p) abort();
    if (ca->caps) {
        memcpy(p, ca->caps, (size_t)ca->cap * sizeof(GnoFuse66CapEntry));
        free(ca->caps);
    }
    ca->caps = (GnoFuse66CapEntry *)p;
    ca->cap = ncap;
}

static void fuse66_ring_init(Fuse66Ring *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    Fuse66RingSeg *s = (Fuse66RingSeg *)calloc(1, sizeof(Fuse66RingSeg));
    s->descs = (GnoFuse66IpcDesc *)malloc(r->seg_cap * sizeof(GnoFuse66IpcDesc));
    r->head = r->tail = s;
    r->alloc_calls = 2ULL;
}

static inline void fuse66_ring_push(Fuse66Ring *r, const GnoFuse66IpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        Fuse66RingSeg *ns = (Fuse66RingSeg *)calloc(1, sizeof(Fuse66RingSeg));
        ns->descs = (GnoFuse66IpcDesc *)malloc(r->seg_cap * sizeof(GnoFuse66IpcDesc));
        r->tail->next = ns;
        r->tail = ns;
        r->alloc_calls += 2ULL;
    }
    r->tail->descs[r->tail->count++] = *d;
}"""
    assert old_ring in c, "old_ring not found"
    c = c.replace(old_ring, new_ring, 1)

    # Add flat ring pointers/lengths and rec_unique_inserts to V66Shared
    old_sh = """    Fuse66Ring          rings[GNO_FUSE66_NUM_ASIDS];
    Fuse66CkptChain     chains[GNO_FUSE66_NUM_ASIDS];"""

    new_sh = """    Fuse66Ring          rings[GNO_FUSE66_NUM_ASIDS];
    GnoFuse66IpcDesc   *flat_rings[GNO_FUSE66_NUM_ASIDS];
    uint32_t            flat_ring_len[GNO_FUSE66_NUM_ASIDS];
    uint32_t            flat_ring_mode;
    uint64_t            ipc_alloc_calls;
    Fuse66CkptChain     chains[GNO_FUSE66_NUM_ASIDS];"""
    assert old_sh in c, "old_sh not found"
    c = c.replace(old_sh, new_sh, 1)

    old_sh_arr = "    uint64_t           asid_wave_read_flushes[GNO_FUSE66_NUM_ASIDS];\n"
    new_sh_arr = """    uint64_t           asid_wave_read_flushes[GNO_FUSE66_NUM_ASIDS];
    uint64_t           asid_rec_unique_inserts[GNO_FUSE66_NUM_ASIDS];
"""
    assert old_sh_arr in c
    c = c.replace(old_sh_arr, new_sh_arr, 1)

    # Update Phase-0 IPC push to use flat_rings when flat_ring_mode == 1
    old_p0_push = "                fuse66_ring_push(&sh->rings[dst], &d);"
    new_p0_push = """                if (sh->flat_ring_mode) {
                    sh->flat_rings[dst][sh->flat_ring_len[dst]++] = d;
                } else {
                    fuse66_ring_push(&sh->rings[dst], &d);
                }"""
    assert old_p0_push in c
    c = c.replace(old_p0_push, new_p0_push, 1)

    # Update Phase-1 IPC consume to iterate flat_rings contiguously when flat_ring_mode == 1
    old_p1_ipc_loop = """        for (Fuse66RingSeg *seg = sh->rings[a].head; seg; seg = seg->next) {
            for (uint32_t m = 0; m < seg->count; m++) {
                const GnoFuse66IpcDesc *d = &seg->descs[m];"""

    new_p1_ipc_loop = """        Fuse66RingSeg flat_seg;
        Fuse66RingSeg *head_seg;
        if (sh->flat_ring_mode) {
            flat_seg.descs = sh->flat_rings[a];
            flat_seg.count = sh->flat_ring_len[a];
            flat_seg.next = NULL;
            head_seg = &flat_seg;
        } else {
            head_seg = sh->rings[a].head;
        }
        for (Fuse66RingSeg *seg = head_seg; seg; seg = seg->next) {
            for (uint32_t m = 0; m < seg->count; m++) {
                const GnoFuse66IpcDesc *d = &seg->descs[m];"""
    assert old_p1_ipc_loop in c
    c = c.replace(old_p1_ipc_loop, new_p1_ipc_loop, 1)

    # Update recover_asid_body_impl to support H2 (rec_fused_unique + rec_pf)
    old_rec_vars = "    uint64_t promoted = 0, pass0_skipped = 0, rec_probes_skipped = 0, m4_fast_hits = 0;"
    new_rec_vars = """    uint64_t promoted = 0, pass0_skipped = 0, rec_probes_skipped = 0, m4_fast_hits = 0, unique_inserts = 0;
    const int use_fused = (sh->cfg.rec_fused_unique != 0u);
    const int use_rec_pf = (sh->cfg.rec_pf != 0u);"""
    assert old_rec_vars in c
    c = c.replace(old_rec_vars, new_rec_vars, 1)

    old_rec_soa = """    if (ch->soa_mode) {
        const uint32_t *akeys = ch->arena->keys;
        const uint64_t *avals = ch->arena->vals;
        if (arena->dense_cnt == 0u) {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const uint32_t *ks = &akeys[ch->segs[s].off];
                const uint64_t *vs = &avals[ch->segs[s].off];
                uint32_t len = ch->segs[s].len;
                for (uint32_t i = 0; i < len; i++) {
                    pa66_rec_put_impl(arena, ks[i], vs[i], fgran, is_quad, is_sec64);
                }
            }
        } else {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const uint32_t *ks = &akeys[ch->segs[s].off];
                const uint64_t *vs = &avals[ch->segs[s].off];
                uint32_t len = ch->segs[s].len;
                for (uint32_t i = 0; i < len; i++) {
                    uint32_t rk = ks[i];
                    uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                    if (di != 0u) arena->dense_vals[((size_t)(di - 1u) << 9) | (rk & 511u)] = vs[i];
                    else pa66_rec_put_impl(arena, rk, vs[i], fgran, is_quad, is_sec64);
                }
            }
        }"""

    new_rec_soa = """    if (ch->soa_mode) {
        const uint32_t *akeys = ch->arena->keys;
        const uint64_t *avals = ch->arena->vals;
        if (use_fused) {
            uint32_t total = ch->bump_pos;
            uint32_t seg0_len = (ch->num_segs > 0u) ? ch->segs[0].len : 0u;
            if (seg0_len > total) seg0_len = total;
            const uint32_t b_mask = arena->bucket_mask;
            const uint32_t hfn = arena->hfn;
            if (arena->dense_cnt == 0u) {
                for (uint32_t i = 0; i < seg0_len; i++) {
                    if (use_rec_pf && (i + 4u) < seg0_len) {
                        uint32_t pb = hash_bucket_v66(akeys[i + 4u], b_mask, hfn);
                        __builtin_prefetch(&arena->key_buckets[pb], 1, 1);
                    }
                    pa66_rec_put_unique_impl(arena, akeys[i], avals[i], fgran, is_quad, is_sec64);
                }
                unique_inserts += seg0_len;
                for (uint32_t i = seg0_len; i < total; i++) {
                    if (use_rec_pf && (i + 4u) < total) {
                        uint32_t pb = hash_bucket_v66(akeys[i + 4u], b_mask, hfn);
                        __builtin_prefetch(&arena->key_buckets[pb], 1, 1);
                    }
                    pa66_rec_put_impl(arena, akeys[i], avals[i], fgran, is_quad, is_sec64);
                }
            } else {
                for (uint32_t i = 0; i < seg0_len; i++) {
                    uint32_t rk = akeys[i];
                    uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                    if (di != 0u) arena->dense_vals[((size_t)(di - 1u) << 9) | (rk & 511u)] = avals[i];
                    else {
                        pa66_rec_put_unique_impl(arena, rk, avals[i], fgran, is_quad, is_sec64);
                        unique_inserts++;
                    }
                }
                for (uint32_t i = seg0_len; i < total; i++) {
                    uint32_t rk = akeys[i];
                    uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                    if (di != 0u) arena->dense_vals[((size_t)(di - 1u) << 9) | (rk & 511u)] = avals[i];
                    else pa66_rec_put_impl(arena, rk, avals[i], fgran, is_quad, is_sec64);
                }
            }
        } else if (arena->dense_cnt == 0u) {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const uint32_t *ks = &akeys[ch->segs[s].off];
                const uint64_t *vs = &avals[ch->segs[s].off];
                uint32_t len = ch->segs[s].len;
                for (uint32_t i = 0; i < len; i++) {
                    pa66_rec_put_impl(arena, ks[i], vs[i], fgran, is_quad, is_sec64);
                }
            }
        } else {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const uint32_t *ks = &akeys[ch->segs[s].off];
                const uint64_t *vs = &avals[ch->segs[s].off];
                uint32_t len = ch->segs[s].len;
                for (uint32_t i = 0; i < len; i++) {
                    uint32_t rk = ks[i];
                    uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                    if (di != 0u) arena->dense_vals[((size_t)(di - 1u) << 9) | (rk & 511u)] = vs[i];
                    else pa66_rec_put_impl(arena, rk, vs[i], fgran, is_quad, is_sec64);
                }
            }
        }"""
    assert old_rec_soa in c, "old_rec_soa not found"
    c = c.replace(old_rec_soa, new_rec_soa, 1)

    old_rec_store = "    sh->asid_rec_m4_hits[a] = m4_fast_hits;\n"
    new_rec_store = """    sh->asid_rec_m4_hits[a] = m4_fast_hits;
    sh->asid_rec_unique_inserts[a] = unique_inserts;
"""
    assert old_rec_store in c
    c = c.replace(old_rec_store, new_rec_store, 1)

    # Add flat_ring_arenas and cap_arenas to GnoFuse66Pool
    old_pool_struct = "    Fuse66CkptArena  ckpt_arenas[GNO_FUSE66_NUM_ASIDS];\n"
    new_pool_struct = """    Fuse66CkptArena     ckpt_arenas[GNO_FUSE66_NUM_ASIDS];
    Fuse66FlatRingArena flat_ring_arenas[GNO_FUSE66_NUM_ASIDS];
    Fuse66CapArena      cap_arenas[GNO_FUSE66_GEN1_END];
"""
    assert old_pool_struct in c
    c = c.replace(old_pool_struct, new_pool_struct, 1)

    old_pool_init = "        for (uint32_t a = 1; a < GNO_FUSE66_NUM_ASIDS; a++) fuse66_ckpt_arena_init(&g_pool66.ckpt_arenas[a], 32768u);\n"
    new_pool_init = """        for (uint32_t a = 1; a < GNO_FUSE66_NUM_ASIDS; a++) fuse66_ckpt_arena_init(&g_pool66.ckpt_arenas[a], 32768u);
        for (uint32_t c_idx = GNO_FUSE66_GEN1_END; c_idx < GNO_FUSE66_NUM_ASIDS; c_idx++) fuse66_flat_ring_ensure(&g_pool66.flat_ring_arenas[c_idx], 4096u);
        for (uint32_t a = 1; a < GNO_FUSE66_GEN1_END; a++) fuse66_cap_arena_ensure(&g_pool66.cap_arenas[a], 8192u);
"""
    assert old_pool_init in c
    c = c.replace(old_pool_init, new_pool_init, 1)

    old_pool_shut = "    for (uint32_t a = 1; a < GNO_FUSE66_NUM_ASIDS; a++) fuse66_ckpt_arena_free(&g_pool66.ckpt_arenas[a]);\n"
    new_pool_shut = """    for (uint32_t a = 1; a < GNO_FUSE66_NUM_ASIDS; a++) fuse66_ckpt_arena_free(&g_pool66.ckpt_arenas[a]);
    for (uint32_t c_idx = GNO_FUSE66_GEN1_END; c_idx < GNO_FUSE66_NUM_ASIDS; c_idx++) free(g_pool66.flat_ring_arenas[c_idx].descs);
    for (uint32_t a = 1; a < GNO_FUSE66_GEN1_END; a++) free(g_pool66.cap_arenas[a].caps);
"""
    assert old_pool_shut in c
    c = c.replace(old_pool_shut, new_pool_shut, 1)

    # Update run_v66_kernel IPC setup & teardown to use flat_ring_arenas/cap_arenas when flat_ring == 1
    old_run_ipc_init = """    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_FUSE66_TX_BATCH - 1u) / GNO_FUSE66_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    for (uint32_t a = 1; a < GNO_FUSE66_GEN1_END; a++) {
        sh->caps[a] = (GnoFuse66CapEntry *)malloc(max_caps * sizeof(GnoFuse66CapEntry));
    }
    for (uint32_t c = GNO_FUSE66_GEN1_END; c < GNO_FUSE66_NUM_ASIDS; c++) {
        fuse66_ring_init(&sh->rings[c], cfg->ipc_ring_bits);
    }"""

    new_run_ipc_init = """    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_FUSE66_TX_BATCH - 1u) / GNO_FUSE66_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    uint32_t max_msgs_child = max_tx_p0 * 2u + 16u;
    sh->flat_ring_mode = (cfg->flat_ring != 0u) ? 1u : 0u;
    if (sh->flat_ring_mode) {
        for (uint32_t a = 1; a < GNO_FUSE66_GEN1_END; a++) {
            if (max_caps > g_pool66.cap_arenas[a].cap) {
                fuse66_cap_arena_ensure(&g_pool66.cap_arenas[a], max_caps);
                sh->ipc_alloc_calls++;
            }
            sh->caps[a] = g_pool66.cap_arenas[a].caps;
        }
        for (uint32_t c_idx = GNO_FUSE66_GEN1_END; c_idx < GNO_FUSE66_NUM_ASIDS; c_idx++) {
            if (max_msgs_child > g_pool66.flat_ring_arenas[c_idx].cap) {
                fuse66_flat_ring_ensure(&g_pool66.flat_ring_arenas[c_idx], max_msgs_child);
                sh->ipc_alloc_calls++;
            }
            sh->flat_rings[c_idx] = g_pool66.flat_ring_arenas[c_idx].descs;
            sh->flat_ring_len[c_idx] = 0u;
        }
    } else {
        for (uint32_t a = 1; a < GNO_FUSE66_GEN1_END; a++) {
            sh->caps[a] = (GnoFuse66CapEntry *)malloc(max_caps * sizeof(GnoFuse66CapEntry));
            sh->ipc_alloc_calls++;
        }
        for (uint32_t c_idx = GNO_FUSE66_GEN1_END; c_idx < GNO_FUSE66_NUM_ASIDS; c_idx++) {
            fuse66_ring_init(&sh->rings[c_idx], cfg->ipc_ring_bits);
        }
    }"""
    assert old_run_ipc_init in c, "old_run_ipc_init not found"
    c = c.replace(old_run_ipc_init, new_run_ipc_init, 1)

    old_run_ipc_free = """    for (uint32_t a = 1; a < GNO_FUSE66_GEN1_END; a++) free(sh->caps[a]);
    for (uint32_t c = GNO_FUSE66_GEN1_END; c < GNO_FUSE66_NUM_ASIDS; c++) fuse66_ring_free(&sh->rings[c]);"""

    new_run_ipc_free = """    uint64_t ipc_allocs = sh->ipc_alloc_calls;
    if (!sh->flat_ring_mode) {
        for (uint32_t a = 1; a < GNO_FUSE66_GEN1_END; a++) free(sh->caps[a]);
        for (uint32_t c_idx = GNO_FUSE66_GEN1_END; c_idx < GNO_FUSE66_NUM_ASIDS; c_idx++) {
            ipc_allocs += sh->rings[c_idx].alloc_calls;
            fuse66_ring_free(&sh->rings[c_idx]);
        }
    }"""
    assert old_run_ipc_free in c, "old_run_ipc_free not found"
    c = c.replace(old_run_ipc_free, new_run_ipc_free, 1)

    old_agg_init = "    uint64_t retained_b = 0, written_b = 0, compactions = 0, ckpt_allocs = 0, union_hits = 0, union_gated = 0, wr_flushes = 0;\n"
    new_agg_init = "    uint64_t retained_b = 0, written_b = 0, compactions = 0, ckpt_allocs = 0, union_hits = 0, union_gated = 0, wr_flushes = 0, rec_uniq = 0;\n"
    assert old_agg_init in c
    c = c.replace(old_agg_init, new_agg_init, 1)

    old_agg_loop = "        wr_flushes += sh->asid_wave_read_flushes[a];\n"
    new_agg_loop = """        wr_flushes += sh->asid_wave_read_flushes[a];
        rec_uniq += sh->asid_rec_unique_inserts[a];
"""
    assert old_agg_loop in c
    c = c.replace(old_agg_loop, new_agg_loop, 1)

    old_res_set = "    res->wave_read_flushes = wr_flushes;\n"
    new_res_set = """    res->wave_read_flushes = wr_flushes;
    res->ipc_alloc_calls = ipc_allocs;
    res->rec_unique_inserts = rec_uniq;
"""
    assert old_res_set in c
    c = c.replace(old_res_set, new_res_set, 1)

    with open(os.path.join(REPO, "experiments/v66/v66_kernel.c"), "w", encoding="utf-8") as f:
        f.write(c)


if __name__ == "__main__":
    ensure_v66_sources(force=True)
    print("BUILD_V66_OK")
