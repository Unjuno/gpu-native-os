"""Deterministic C source builder for GPU-Native OS v7.0 (`GNO-PROVE`).
Generates `experiments/v70/kernel_abi_v70.h` and `experiments/v70/v70_kernel.c` from `v6.9`
(calling `ensure_v69_sources()` first so cold-boot CI builds are 100% self-contained).
"""
import os

V70_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(V70_DIR))


def ensure_v70_sources(force: bool = False) -> None:
    from experiments.v69.build_v69_kernel import ensure_v69_sources
    ensure_v69_sources(force=force)

    hdr = os.path.join(V70_DIR, "kernel_abi_v70.h")
    src_c = os.path.join(V70_DIR, "v70_kernel.c")
    v69_c = os.path.join(REPO, "experiments/v69/v69_kernel.c")
    this_py = os.path.abspath(__file__)
    if not force and os.path.exists(hdr) and os.path.exists(src_c):
        m_out = min(os.path.getmtime(hdr), os.path.getmtime(src_c))
        if m_out >= max(os.path.getmtime(v69_c), os.path.getmtime(this_py)):
            return

    # 1. Generate kernel_abi_v70.h
    with open(os.path.join(REPO, "experiments/v69/kernel_abi_v69.h"), "r", encoding="utf-8") as f:
        h = f.read()

    h = h.replace("GNO_KERNEL_ABI_V69_H", "GNO_KERNEL_ABI_V70_H")
    h = h.replace("GNO_COMPACT69_MODE_COMPACT", "GNO_PROVE70_MODE_PROVE")
    h = h.replace("GNO_COMPACT69_", "GNO_PROVE70_")
    h = h.replace("GnoCompact69", "GnoProve70")
    h = h.replace("gno_v69_run_compact_bench", "gno_v70_run_prove_bench")
    h = h.replace("gno_v69_pool_shutdown", "gno_v70_pool_shutdown")

    old_cfg_tail = """    uint32_t hot_dense_fast;  /* 1 = single-indirection emeta[pg].dense_idx_p1 write path (zero dense_val_ptr load), 0 = ptr table */
} GnoProve70Config;"""
    new_cfg_tail = """    uint32_t hot_dense_fast;      /* 1 = single-indirection emeta[pg].dense_idx_p1 write path, 0 = ptr table */
    uint32_t avx512_cmpge_probe;  /* 1 = AVX-512VL native mask-register monotonic-gen unsigned-compare probe/insert, 0 = AVX2 */
    uint32_t tx_lookahead_pf;     /* 1 = intra-TX-batch D=4 lookahead software prefetch for clean reads & sparse writes, 0 = off */
} GnoProve70Config;"""
    assert old_cfg_tail in h, "old_cfg_tail not found"
    h = h.replace(old_cfg_tail, new_cfg_tail, 1)

    old_res_tail = "    uint64_t rec_wave8_pairs;"
    new_res_tail = """    uint64_t rec_wave8_pairs;
    uint32_t avx512_cmpge_active;"""
    assert old_res_tail in h, "old_res_tail not found"
    h = h.replace(old_res_tail, new_res_tail, 1)

    with open(hdr, "w", encoding="utf-8") as f:
        f.write(h)

    # 2. Generate v70_kernel.c from v69_kernel.c
    with open(v69_c, "r", encoding="utf-8") as f:
        c = f.read()

    c = c.replace("v6.9 Kernel (`GNO-COMPACT`)", "v7.0 Kernel (`GNO-PROVE`)")
    c = c.replace("kernel_abi_v69.h", "kernel_abi_v70.h")
    c = c.replace("GNO_COMPACT69_MODE_COMPACT", "GNO_PROVE70_MODE_PROVE")
    c = c.replace("GNO_COMPACT69_", "GNO_PROVE70_")
    c = c.replace("GnoCompact69", "GnoProve70")
    c = c.replace("gno_v69_run_compact_bench", "gno_v70_run_prove_bench")
    c = c.replace("gno_v69_pool_shutdown", "gno_v70_pool_shutdown")
    c = c.replace("V69Workload", "V70Workload")
    c = c.replace("V69Shared", "V70Shared")
    c = c.replace("PackedArena69", "PackedArena70")
    c = c.replace("PACKED69_", "PACKED70_")
    c = c.replace("KeyBucket8_69", "KeyBucket8_70")
    c = c.replace("ValBucket8_69", "ValBucket8_70")
    c = c.replace("DenseBm69", "DenseBm70")
    c = c.replace("ExecMeta69", "ExecMeta70")
    c = c.replace("Compact69", "Prove70")
    c = c.replace("compact69_", "prove70_")
    c = c.replace("PosixMsg69", "PosixMsg70")
    c = c.replace("pa69_", "pa70_")
    c = c.replace("pool69_", "pool70_")
    c = c.replace("g_pool69", "g_pool70")
    c = c.replace("_v69", "_v70")
    c = c.replace("derive_ipc_base_key69", "derive_ipc_base_key70")

    # Add use_avx512_cmpge flag to PackedArena70
    old_pa_flag = "    uint32_t       use_hot_dense_fast;"
    new_pa_flag = """    uint32_t       use_hot_dense_fast;
    uint32_t       use_avx512_cmpge;"""
    assert old_pa_flag in c, "old_pa_flag not found"
    c = c.replace(old_pa_flag, new_pa_flag, 1)

    # Set use_avx512_cmpge in Phase 0 and Phase 1
    old_p_set = "    pa->use_hot_dense_fast = (sh->cfg.hot_dense_fast != 0u) ? 1u : 0u;"
    new_p_set = """    pa->use_hot_dense_fast = (sh->cfg.hot_dense_fast != 0u) ? 1u : 0u;
    pa->use_avx512_cmpge = (sh->cfg.avx512_cmpge_probe != 0u) ? 1u : 0u;"""
    assert c.count(old_p_set) == 2, f"expected 2 hot_dense_fast sites, got {c.count(old_p_set)}"
    c = c.replace(old_p_set, new_p_set)

    # Set use_avx512_cmpge in recover_asid_v70
    old_rec_reset = """    pa70_reset(arena, sh->cfg.hash_fn, sh->chains[a].total_recs, resolve_promote_thresh_v70(sh, sh->w->p1_len[a]),
               sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad);"""
    new_rec_reset = """    pa70_reset(arena, sh->cfg.hash_fn, sh->chains[a].total_recs, resolve_promote_thresh_v70(sh, sh->w->p1_len[a]),
               sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad);
    arena->use_avx512_cmpge = (sh->cfg.avx512_cmpge_probe != 0u) ? 1u : 0u;"""
    assert old_rec_reset in c, "old_rec_reset not found"
    c = c.replace(old_rec_reset, new_rec_reset, 1)

    # Record avx512_cmpge_active in bench result
    old_wave_active = "    res->avx512_wave_active = 0u;\n#endif"
    new_wave_active = old_wave_active + (
        "\n#if defined(__AVX512F__) && defined(__AVX512VL__)\n"
        "    res->avx512_cmpge_active = (cfg->avx512_cmpge_probe != 0u) ? 1u : 0u;\n"
        "#else\n"
        "    res->avx512_cmpge_active = 0u;\n"
        "#endif"
    )
    assert old_wave_active in c, "avx512_wave_active block not found"
    c = c.replace(old_wave_active, new_wave_active, 1)

    # H1a: pa70_sparse_probe_impl — AVX-512VL native mask-register monotonic-gen unsigned compare
    old_probe = """#if defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PROVE70_KEY_MASK));
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        const KeyBucket8_70 *kb = &kbs[b_idx];
        __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
        int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            *out_val = vbs[b_idx].val[(uint32_t)__builtin_ctz((unsigned)hit)];
            return 1;
        }
        int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xFF, 1)) return 0;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }"""
    new_probe = """#if defined(__AVX512F__) && defined(__AVX512VL__)
    if (a->use_avx512_cmpge) {
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            const KeyBucket8_70 *kb = &kbs[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
            unsigned hit = (unsigned)_mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                *out_val = vbs[b_idx].val[(uint32_t)__builtin_ctz(hit)];
                return 1;
            }
            /* Monotonic-gen invariant (slot_gen <= a->gen): kg < g_hi iff slot is empty/stale */
            unsigned empty = (unsigned)_mm256_cmplt_epu32_mask(v_kg, v_ghi);
            if (__builtin_expect(empty != 0u, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
    }
#endif
""" + old_probe
    assert old_probe in c, "old_probe not found"
    c = c.replace(old_probe, new_probe, 1)

    # H1b: pa70_exec_put_impl — AVX-512VL native mask-register monotonic-gen unsigned compare
    old_exec_put = """#if defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PROVE70_KEY_MASK));
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        KeyBucket8_70 *kb = &kbs[b_idx];
        __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
        int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
            uint32_t slot = (b_idx << 3u) | lane;
            *existed = 1;
            *old_val = vbs[b_idx].val[lane];
            vbs[b_idx].val[lane] = val;
            uint64_t ebit = 1ULL << (slot & 63u);
            if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                a->epoch_bm[slot >> 6u] |= ebit;
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++em->epoch_cnt;
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            }
            return slot;
        }
        int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xFF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));"""
    new_exec_put = """#if defined(__AVX512F__) && defined(__AVX512VL__)
    if (a->use_avx512_cmpge) {
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            KeyBucket8_70 *kb = &kbs[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
            unsigned hit = (unsigned)_mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz(hit);
                uint32_t slot = (b_idx << 3u) | lane;
                *existed = 1;
                *old_val = vbs[b_idx].val[lane];
                vbs[b_idx].val[lane] = val;
                uint64_t ebit = 1ULL << (slot & 63u);
                if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                    a->epoch_bm[slot >> 6u] |= ebit;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            unsigned empty = (unsigned)_mm256_cmplt_epu32_mask(v_kg, v_ghi);
            if (__builtin_expect(empty != 0u, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz(empty);
                uint32_t slot = (b_idx << 3u) | lane;
                kb->key_gen[lane] = target;
                vbs[b_idx].val[lane] = val;
                a->dirty_slots[a->count++] = slot; if (a->use_pg_slot_idx) { a->slot_next[slot] = a->pg_slot_head[pg]; a->pg_slot_head[pg] = (int32_t)slot; }
                a->epoch_bm[slot >> 6u] |= (1ULL << (slot & 63u));
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++em->epoch_cnt;
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (is_sec64) {
                    uint64_t sb = 1ULL << (off >> 3);
                    a->sector_bm[pg] |= sb;
                    a->union_sector_bm[pg] |= sb;
                } else if (filter_gran == GNO_PROVE70_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << (off >> 4));
                }
                uint32_t pd = ++em->dirty_cnt;
                if (pd == 1u) a->active_pages++;
                a->total_dirty_est++;
                if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
                *existed = 0;
                if (__builtin_expect(should_promote_v70(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult), 0)) {
                    pa70_promote_page(a, pg, w, parent_pa);
                }
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
    }
#endif
""" + old_exec_put
    assert old_exec_put in c, "old_exec_put not found"
    c = c.replace(old_exec_put, new_exec_put, 1)

    # H1c: pa70_rec_put_impl — AVX-512VL native mask-register monotonic-gen unsigned compare
    old_rec_put = """#if defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PROVE70_KEY_MASK));
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        KeyBucket8_70 *kb = &kbs[b_idx];
        __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
        int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            vbs[b_idx].val[(uint32_t)__builtin_ctz((unsigned)hit)] = val;
            return;
        }
        int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xFF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));"""
    new_rec_put = """#if defined(__AVX512F__) && defined(__AVX512VL__)
    if (a->use_avx512_cmpge) {
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            KeyBucket8_70 *kb = &kbs[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
            unsigned hit = (unsigned)_mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                vbs[b_idx].val[(uint32_t)__builtin_ctz(hit)] = val;
                return;
            }
            unsigned empty = (unsigned)_mm256_cmplt_epu32_mask(v_kg, v_ghi);
            if (__builtin_expect(empty != 0u, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz(empty);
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
                } else if (filter_gran == GNO_PROVE70_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
    }
#endif
""" + old_rec_put
    assert old_rec_put in c, "old_rec_put not found"
    c = c.replace(old_rec_put, new_rec_put, 1)

    # H1d: pa70_rec_put_unique_impl — AVX-512VL single-instruction empty-lane mask
    old_rec_uniq = """#if defined(__AVX2__)
    const __m256i v_gmask = _mm256_set1_epi32((int)(~GNO_PROVE70_KEY_MASK));
    const __m256i v_ghi   = _mm256_set1_epi32((int)g_hi);
    while (1) {
        KeyBucket8_70 *kb = &kbs[b_idx];
        __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
        int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xFF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));"""
    new_rec_uniq = """#if defined(__AVX512F__) && defined(__AVX512VL__)
    if (a->use_avx512_cmpge) {
        const __m256i v_ghi = _mm256_set1_epi32((int)g_hi);
        while (1) {
            KeyBucket8_70 *kb = &kbs[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
            unsigned empty = (unsigned)_mm256_cmplt_epu32_mask(v_kg, v_ghi);
            if (__builtin_expect(empty != 0u, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz(empty);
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
                } else if (filter_gran == GNO_PROVE70_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
    }
#endif
""" + old_rec_uniq
    assert old_rec_uniq in c, "old_rec_uniq not found"
    c = c.replace(old_rec_uniq, new_rec_uniq, 1)

    # H2: Intra-TX-batch D=4 lookahead software prefetching in exec_phase0_loop_impl and exec_phase1_tx_loop_impl
    old_tx_head = """        const uint8_t  *perms = w->page_perms;
        uint64_t a_hi = (uint64_t)a << 32;
        for (uint32_t i = base; i < end; i++) {
            uint32_t kop = kops[i];"""
    new_tx_head = """        const uint8_t  *perms = w->page_perms;
        const int do_pf = (sh->cfg.tx_lookahead_pf != 0u) ? 1 : 0;
        uint64_t a_hi = (uint64_t)a << 32;
        for (uint32_t i = base; i < end; i++) {
            if (do_pf && i + 4u < end) {
                uint32_t kop_pf = kops[i + 4u];
                uint32_t rk_pf = kop_pf & GNO_PROVE70_KEY_MASK;
                if (kop_pf & GNO_PROVE70_OP_WRITE_BIT) {
                    uint32_t b_pf = hash_bucket_v70(rk_pf, pa->bucket_mask, pa->hfn);
                    __builtin_prefetch(&pa->key_buckets[b_pf], 1, 1);
                } else {
                    __builtin_prefetch(&w->root_pages_flat[rk_pf], 0, 1);
                }
            }
            uint32_t kop = kops[i];"""
    assert c.count(old_tx_head) == 2, f"expected 2 tx loop heads, got {c.count(old_tx_head)}"
    c = c.replace(old_tx_head, new_tx_head)

    with open(src_c, "w", encoding="utf-8") as f:
        f.write(c)


if __name__ == "__main__":
    ensure_v70_sources(force=True)
    print("BUILD_V70_OK")
