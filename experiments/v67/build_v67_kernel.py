"""Deterministic C source builder for GPU-Native OS v6.7 (`GNO-INDEX`).
Generates `experiments/v67/kernel_abi_v67.h` and `experiments/v67/v67_kernel.c` from `v6.6`
(calling `ensure_v66_sources()` first so cold-boot CI builds are 100% self-contained).
"""
import os

V67_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(V67_DIR))


def ensure_v67_sources(force: bool = False) -> None:
    from experiments.v66.build_v66_kernel import ensure_v66_sources
    ensure_v66_sources(force=force)

    hdr = os.path.join(V67_DIR, "kernel_abi_v67.h")
    src_c = os.path.join(V67_DIR, "v67_kernel.c")
    v66_c = os.path.join(REPO, "experiments/v66/v66_kernel.c")
    this_py = os.path.abspath(__file__)
    if not force and os.path.exists(hdr) and os.path.exists(src_c):
        m_out = min(os.path.getmtime(hdr), os.path.getmtime(src_c))
        if m_out >= max(os.path.getmtime(v66_c), os.path.getmtime(this_py)):
            return

    # 1. Generate kernel_abi_v67.h
    with open(os.path.join(REPO, "experiments/v66/kernel_abi_v66.h"), "r", encoding="utf-8") as f:
        h = f.read()

    h = h.replace("GNO_KERNEL_ABI_V66_H", "GNO_KERNEL_ABI_V67_H")
    h = h.replace("GNO_FUSE66_MODE_FUSE", "GNO_INDEX67_MODE_INDEX")
    h = h.replace("GNO_FUSE66_", "GNO_INDEX67_")
    h = h.replace("GnoFuse66", "GnoIndex67")
    h = h.replace("gno_v66_run_fuse_bench", "gno_v67_run_index_bench")
    h = h.replace("gno_v66_pool_shutdown", "gno_v67_pool_shutdown")

    old_cfg_tail = """    uint32_t rec_pf;          /* 1 = dist=4 hash-bucket prefetch in recovery insert loop, 0 = off */
} GnoIndex67Config;"""
    new_cfg_tail = """    uint32_t rec_pf;          /* 1 = dist=4 hash-bucket prefetch in recovery insert loop, 0 = off */
    uint32_t pg_slot_idx;     /* 1 = per-page intrusive slot chain O(dirty_on_pg) for promote/copy, 0 = O(count) scan */
} GnoIndex67Config;"""
    assert old_cfg_tail in h, "old_cfg_tail not found"
    h = h.replace(old_cfg_tail, new_cfg_tail, 1)

    old_res_field = "    uint64_t rec_unique_inserts;\n"
    new_res_field = """    uint64_t rec_unique_inserts;
    uint64_t promo_slots_scanned;
"""
    assert old_res_field in h, "old_res_field not found"
    h = h.replace(old_res_field, new_res_field, 1)

    with open(hdr, "w", encoding="utf-8") as f:
        f.write(h)

    # 2. Generate v67_kernel.c from v66_kernel.c
    with open(v66_c, "r", encoding="utf-8") as f:
        c = f.read()

    c = c.replace("v6.6 Kernel (`GNO-FUSE`)", "v6.7 Kernel (`GNO-INDEX`)")
    c = c.replace("kernel_abi_v66.h", "kernel_abi_v67.h")
    c = c.replace("GNO_FUSE66_MODE_FUSE", "GNO_INDEX67_MODE_INDEX")
    c = c.replace("GNO_FUSE66_", "GNO_INDEX67_")
    c = c.replace("GnoFuse66", "GnoIndex67")
    c = c.replace("gno_v66_run_fuse_bench", "gno_v67_run_index_bench")
    c = c.replace("gno_v66_pool_shutdown", "gno_v67_pool_shutdown")
    c = c.replace("V66Workload", "V67Workload")
    c = c.replace("V66Shared", "V67Shared")
    c = c.replace("PackedArena66", "PackedArena67")
    c = c.replace("PACKED66_", "PACKED67_")
    c = c.replace("KeyBucket8_66", "KeyBucket8_67")
    c = c.replace("ValBucket8_66", "ValBucket8_67")
    c = c.replace("DenseBm66", "DenseBm67")
    c = c.replace("ExecMeta66", "ExecMeta67")
    c = c.replace("Fuse66", "Index67")
    c = c.replace("fuse66_", "index67_")
    c = c.replace("PosixMsg66", "PosixMsg67")
    c = c.replace("pa66_", "pa67_")
    c = c.replace("pool66_", "pool67_")
    c = c.replace("g_pool66", "g_pool67")
    c = c.replace("_v66", "_v67")
    c = c.replace("derive_ipc_base_key66", "derive_ipc_base_key67")

    # Add pg_slot_head[1024], slot_next, use_pg_slot_idx, and promo_slots_scanned to PackedArena67
    old_pa_fields = """    uint32_t      *dirty_slots;
    uint32_t      *epoch_slots;"""
    new_pa_fields = """    uint32_t      *dirty_slots;
    uint32_t      *epoch_slots;
    int32_t       *slot_next;
    int32_t        pg_slot_head[GNO_INDEX67_NUM_PAGES];
    uint32_t       use_pg_slot_idx;
    uint64_t       promo_slots_scanned;"""
    assert old_pa_fields in c, "old_pa_fields not found"
    c = c.replace(old_pa_fields, new_pa_fields, 1)

    # Allocate slot_next and initialize pg_slot_head in pa67_init
    old_pa_init = "    a->epoch_slots = (uint32_t *)malloc(PACKED67_CAP * sizeof(uint32_t));"
    new_pa_init = """    a->epoch_slots = (uint32_t *)malloc(PACKED67_CAP * sizeof(uint32_t));
    a->slot_next = (int32_t *)malloc(PACKED67_CAP * sizeof(int32_t));
    memset(a->pg_slot_head, 0xFF, sizeof(a->pg_slot_head));"""
    assert old_pa_init in c, "old_pa_init not found"
    c = c.replace(old_pa_init, new_pa_init, 1)

    # Free slot_next in pa67_free
    old_pa_free = "    free(a->epoch_slots);"
    new_pa_free = """    free(a->epoch_slots);
    free(a->slot_next);"""
    assert old_pa_free in c, "old_pa_free not found"
    c = c.replace(old_pa_free, new_pa_free, 1)

    # Reset pg_slot_head and promo_slots_scanned in pa67_reset (lazily when touched_cnt < 128)
    old_reset_zero = "    a->pages_promoted = 0;"
    new_reset_zero = """    a->pages_promoted = 0;
    a->promo_slots_scanned = 0ULL;"""
    assert old_reset_zero in c, "old_reset_zero not found"
    c = c.replace(old_reset_zero, new_reset_zero, 1)

    old_reset_sparse = """            a->emeta[pg].dense_idx_p1 = 0u;
        }"""
    new_reset_sparse = """            a->emeta[pg].dense_idx_p1 = 0u;
            a->pg_slot_head[pg] = -1;
        }"""
    assert old_reset_sparse in c, "old_reset_sparse not found"
    c = c.replace(old_reset_sparse, new_reset_sparse, 1)

    old_reset_full = """        memset(a->sector_bm, 0, sizeof(a->sector_bm));
        memset(a->emeta, 0, sizeof(a->emeta));"""
    new_reset_full = """        memset(a->sector_bm, 0, sizeof(a->sector_bm));
        memset(a->emeta, 0, sizeof(a->emeta));
        memset(a->pg_slot_head, 0xFF, sizeof(a->pg_slot_head));"""
    assert old_reset_full in c, "old_reset_full not found"
    c = c.replace(old_reset_full, new_reset_full, 1)

    # Update all 3 dirty_slots insertion sites in pa67_exec_put_impl (AVX2, SSE2, scalar)
    old_ins = "a->dirty_slots[a->count++] = slot;"
    new_ins = "a->dirty_slots[a->count++] = slot; if (a->use_pg_slot_idx) { a->slot_next[slot] = a->pg_slot_head[pg]; a->pg_slot_head[pg] = (int32_t)slot; }"
    assert c.count(old_ins) == 3, f"expected 3 insert sites, got {c.count(old_ins)}"
    c = c.replace(old_ins, new_ins)

    # Replace O(parent_pa->count) scan in pa67_copy_parent_page with O(dirty_on_pg) chain when enabled
    old_copy = """static void pa67_copy_parent_page(uint64_t *dst_vals, uint32_t pg, const V67Workload *w,
                                  const PackedArena67 *parent_pa) {
    if (parent_pa) {
        uint64_t *pdv = (parent_pa->dense_cnt != 0u) ? parent_pa->dense_val_ptr[pg] : NULL;
        if (pdv != NULL) {
            memcpy(dst_vals, pdv, GNO_INDEX67_PAGE_BYTES);
        } else {
            memcpy(dst_vals, &w->root_pages_flat[(size_t)pg << 9], GNO_INDEX67_PAGE_BYTES);
            if (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                for (uint32_t i = 0; i < parent_pa->count; i++) {
                    uint32_t s = parent_pa->dirty_slots[i];
                    uint32_t bi = s >> 3u;
                    uint32_t lane = s & 7u;
                    uint32_t rk = parent_pa->key_buckets[bi].key_gen[lane] & GNO_INDEX67_KEY_MASK;
                    if ((rk >> 9) == pg) dst_vals[rk & 511u] = parent_pa->val_buckets[bi].val[lane];
                }
            }
        }
    } else {
        memcpy(dst_vals, &w->root_pages_flat[(size_t)pg << 9], GNO_INDEX67_PAGE_BYTES);
    }
}"""

    new_copy = """static uint64_t pa67_copy_parent_page(uint64_t *dst_vals, uint32_t pg, const V67Workload *w,
                                      const PackedArena67 *parent_pa) {
    uint64_t scanned = 0ULL;
    if (parent_pa) {
        uint64_t *pdv = (parent_pa->dense_cnt != 0u) ? parent_pa->dense_val_ptr[pg] : NULL;
        if (pdv != NULL) {
            memcpy(dst_vals, pdv, GNO_INDEX67_PAGE_BYTES);
        } else {
            memcpy(dst_vals, &w->root_pages_flat[(size_t)pg << 9], GNO_INDEX67_PAGE_BYTES);
            if (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                if (parent_pa->use_pg_slot_idx) {
                    for (int32_t s = parent_pa->pg_slot_head[pg]; s >= 0; s = parent_pa->slot_next[s]) {
                        uint32_t us = (uint32_t)s;
                        uint32_t bi = us >> 3u;
                        uint32_t lane = us & 7u;
                        uint32_t rk = parent_pa->key_buckets[bi].key_gen[lane] & GNO_INDEX67_KEY_MASK;
                        dst_vals[rk & 511u] = parent_pa->val_buckets[bi].val[lane];
                        scanned++;
                    }
                } else {
                    for (uint32_t i = 0; i < parent_pa->count; i++) {
                        uint32_t s = parent_pa->dirty_slots[i];
                        uint32_t bi = s >> 3u;
                        uint32_t lane = s & 7u;
                        uint32_t rk = parent_pa->key_buckets[bi].key_gen[lane] & GNO_INDEX67_KEY_MASK;
                        if ((rk >> 9) == pg) dst_vals[rk & 511u] = parent_pa->val_buckets[bi].val[lane];
                        scanned++;
                    }
                }
            }
        }
    } else {
        memcpy(dst_vals, &w->root_pages_flat[(size_t)pg << 9], GNO_INDEX67_PAGE_BYTES);
    }
    return scanned;
}"""
    assert old_copy in c, "old_copy not found"
    c = c.replace(old_copy, new_copy, 1)

    # Replace O(a->count) scan in pa67_promote_page with O(dirty_on_pg) chain when enabled
    old_promote = """    pa67_copy_parent_page(dvals, pg, w, parent_pa);

    for (uint32_t i = 0; i < a->count; i++) {
        uint32_t s = a->dirty_slots[i];
        uint32_t bi = s >> 3u;
        uint32_t lane = s & 7u;
        uint32_t rk = a->key_buckets[bi].key_gen[lane] & GNO_INDEX67_KEY_MASK;
        if ((rk >> 9) == pg) {
            uint32_t off = rk & 511u;
            dvals[off] = a->val_buckets[bi].val[lane];
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dbm->dirty_bm[off >> 6] & bit)) { dbm->dirty_bm[off >> 6] |= bit; dcnt++; }
            if ((a->epoch_bm[s >> 6u] & (1ULL << (s & 63u))) && !(dbm->epoch_bm[off >> 6] & bit)) {
                dbm->epoch_bm[off >> 6] |= bit; ecnt++;
            }
        }
    }"""

    new_promote = """    a->promo_slots_scanned += pa67_copy_parent_page(dvals, pg, w, parent_pa);

    if (a->use_pg_slot_idx) {
        for (int32_t si = a->pg_slot_head[pg]; si >= 0; si = a->slot_next[si]) {
            uint32_t s = (uint32_t)si;
            uint32_t bi = s >> 3u;
            uint32_t lane = s & 7u;
            uint32_t rk = a->key_buckets[bi].key_gen[lane] & GNO_INDEX67_KEY_MASK;
            uint32_t off = rk & 511u;
            dvals[off] = a->val_buckets[bi].val[lane];
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dbm->dirty_bm[off >> 6] & bit)) { dbm->dirty_bm[off >> 6] |= bit; dcnt++; }
            if ((a->epoch_bm[s >> 6u] & (1ULL << (s & 63u))) && !(dbm->epoch_bm[off >> 6] & bit)) {
                dbm->epoch_bm[off >> 6] |= bit; ecnt++;
            }
            a->promo_slots_scanned++;
        }
    } else {
        for (uint32_t i = 0; i < a->count; i++) {
            uint32_t s = a->dirty_slots[i];
            uint32_t bi = s >> 3u;
            uint32_t lane = s & 7u;
            uint32_t rk = a->key_buckets[bi].key_gen[lane] & GNO_INDEX67_KEY_MASK;
            if ((rk >> 9) == pg) {
                uint32_t off = rk & 511u;
                dvals[off] = a->val_buckets[bi].val[lane];
                uint64_t bit = 1ULL << (off & 63u);
                if (!(dbm->dirty_bm[off >> 6] & bit)) { dbm->dirty_bm[off >> 6] |= bit; dcnt++; }
                if ((a->epoch_bm[s >> 6u] & (1ULL << (s & 63u))) && !(dbm->epoch_bm[off >> 6] & bit)) {
                    dbm->epoch_bm[off >> 6] |= bit; ecnt++;
                }
            }
            a->promo_slots_scanned++;
        }
    }"""
    assert old_promote in c, "old_promote not found"
    c = c.replace(old_promote, new_promote, 1)

    # Track promo_slots_scanned in recover_asid_body_impl as well
    old_rec_copy = "                pa67_copy_parent_page(dvals, pg, w, parent_pa);"
    new_rec_copy = "                arena->promo_slots_scanned += pa67_copy_parent_page(dvals, pg, w, parent_pa);"
    assert old_rec_copy in c, "old_rec_copy not found"
    c = c.replace(old_rec_copy, new_rec_copy, 1)

    # Set pa->use_pg_slot_idx in exec_phase0_v67 and exec_phase1_v67
    old_p0_reset = "    pa67_reset(pa, sh->cfg.hash_fn, est_w, resolve_promote_thresh_v67(sh, sh->w->p0_len[a]), sh->cfg.skew_mult, sh->cfg.load_factor_pct, p0_quad);"
    new_p0_reset = """    pa67_reset(pa, sh->cfg.hash_fn, est_w, resolve_promote_thresh_v67(sh, sh->w->p0_len[a]), sh->cfg.skew_mult, sh->cfg.load_factor_pct, p0_quad);
    pa->use_pg_slot_idx = (sh->cfg.pg_slot_idx != 0u) ? 1u : 0u;"""
    assert old_p0_reset in c, "old_p0_reset not found"
    c = c.replace(old_p0_reset, new_p0_reset, 1)

    old_p1_reset = "    pa67_reset(pa, sh->cfg.hash_fn, safe_exp, resolve_promote_thresh_v67(sh, w->p1_len[a]), sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad);"
    new_p1_reset = """    pa67_reset(pa, sh->cfg.hash_fn, safe_exp, resolve_promote_thresh_v67(sh, w->p1_len[a]), sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad);
    pa->use_pg_slot_idx = (sh->cfg.pg_slot_idx != 0u) ? 1u : 0u;"""
    assert old_p1_reset in c, "old_p1_reset not found"
    c = c.replace(old_p1_reset, new_p1_reset, 1)

    # Aggregate promo_slots_scanned across exec + recover into V67Shared & GnoIndex67BenchResult
    old_sh_arr = "    uint64_t           asid_rec_unique_inserts[GNO_INDEX67_NUM_ASIDS];\n"
    new_sh_arr = """    uint64_t           asid_rec_unique_inserts[GNO_INDEX67_NUM_ASIDS];
    uint64_t           asid_promo_slots_scanned[GNO_INDEX67_NUM_ASIDS];
"""
    assert old_sh_arr in c
    c = c.replace(old_sh_arr, new_sh_arr, 1)

    old_p0_store = "    sh->asid_exec_promoted[a] += pa->pages_promoted;"
    new_p0_store = """    sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_promo_slots_scanned[a] += pa->promo_slots_scanned;"""
    assert c.count(old_p0_store) == 2, f"expected 2 exec_promoted stores, got {c.count(old_p0_store)}"
    c = c.replace(old_p0_store, new_p0_store)

    old_rec_store = "    sh->asid_rec_unique_inserts[a] = unique_inserts;\n"
    new_rec_store = """    sh->asid_rec_unique_inserts[a] = unique_inserts;
    sh->asid_promo_slots_scanned[a] += arena->promo_slots_scanned;
"""
    assert old_rec_store in c
    c = c.replace(old_rec_store, new_rec_store, 1)

    old_agg_init = "    uint64_t retained_b = 0, written_b = 0, compactions = 0, ckpt_allocs = 0, union_hits = 0, union_gated = 0, wr_flushes = 0, rec_uniq = 0;\n"
    new_agg_init = "    uint64_t retained_b = 0, written_b = 0, compactions = 0, ckpt_allocs = 0, union_hits = 0, union_gated = 0, wr_flushes = 0, rec_uniq = 0, promo_scanned = 0;\n"
    assert old_agg_init in c
    c = c.replace(old_agg_init, new_agg_init, 1)

    old_agg_loop = "        rec_uniq += sh->asid_rec_unique_inserts[a];\n"
    new_agg_loop = """        rec_uniq += sh->asid_rec_unique_inserts[a];
        promo_scanned += sh->asid_promo_slots_scanned[a];
"""
    assert old_agg_loop in c
    c = c.replace(old_agg_loop, new_agg_loop, 1)

    old_res_set = "    res->rec_unique_inserts = rec_uniq;\n"
    new_res_set = """    res->rec_unique_inserts = rec_uniq;
    res->promo_slots_scanned = promo_scanned;
"""
    assert old_res_set in c
    c = c.replace(old_res_set, new_res_set, 1)

    with open(src_c, "w", encoding="utf-8") as f:
        f.write(c)


if __name__ == "__main__":
    ensure_v67_sources(force=True)
    print("BUILD_V67_OK")
