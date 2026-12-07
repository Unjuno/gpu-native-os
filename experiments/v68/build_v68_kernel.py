"""Deterministic C source builder for GPU-Native OS v6.8 (`GNO-GATE`).
Generates `experiments/v68/kernel_abi_v68.h` and `experiments/v68/v68_kernel.c` from `v6.7`
(calling `ensure_v67_sources()` first so cold-boot CI builds are 100% self-contained).
"""
import os

V68_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(V68_DIR))


def ensure_v68_sources(force: bool = False) -> None:
    from experiments.v67.build_v67_kernel import ensure_v67_sources
    ensure_v67_sources(force=force)

    hdr = os.path.join(V68_DIR, "kernel_abi_v68.h")
    src_c = os.path.join(V68_DIR, "v68_kernel.c")
    v67_c = os.path.join(REPO, "experiments/v67/v67_kernel.c")
    this_py = os.path.abspath(__file__)
    if not force and os.path.exists(hdr) and os.path.exists(src_c):
        m_out = min(os.path.getmtime(hdr), os.path.getmtime(src_c))
        if m_out >= max(os.path.getmtime(v67_c), os.path.getmtime(this_py)):
            return

    # 1. Generate kernel_abi_v68.h
    with open(os.path.join(REPO, "experiments/v67/kernel_abi_v67.h"), "r", encoding="utf-8") as f:
        h = f.read()

    h = h.replace("GNO_KERNEL_ABI_V67_H", "GNO_KERNEL_ABI_V68_H")
    h = h.replace("GNO_INDEX67_MODE_INDEX", "GNO_GATE68_MODE_GATE")
    h = h.replace("GNO_INDEX67_", "GNO_GATE68_")
    h = h.replace("GnoIndex67", "GnoGate68")
    h = h.replace("gno_v67_run_index_bench", "gno_v68_run_gate_bench")
    h = h.replace("gno_v67_pool_shutdown", "gno_v68_pool_shutdown")

    old_cfg_tail = """    uint32_t pg_slot_idx;     /* 1 = per-page intrusive slot chain O(dirty_on_pg) for promote/copy, 0 = O(count) scan */
} GnoGate68Config;"""
    new_cfg_tail = """    uint32_t pg_slot_idx;     /* 1 = per-page intrusive slot chain O(dirty_on_pg) for promote/copy, 0 = O(count) scan */
    uint32_t adapt_pg_idx;    /* 1 = gate off pg_slot_idx in Phase 1 when p0_promoted_sum == 0, 0 = always on */
    uint32_t rec_wave8;       /* 1 = 8-wide 512-bit AVX-512DQ paired-page recovery wavefront, 0 = 4-wide */
} GnoGate68Config;"""
    assert old_cfg_tail in h, "old_cfg_tail not found"
    h = h.replace(old_cfg_tail, new_cfg_tail, 1)

    old_res_field = "    uint64_t promo_slots_scanned;\n"
    new_res_field = """    uint64_t promo_slots_scanned;
    uint64_t pg_idx_gated_off;
    uint64_t rec_wave8_pairs;
"""
    assert old_res_field in h, "old_res_field not found"
    h = h.replace(old_res_field, new_res_field, 1)

    with open(hdr, "w", encoding="utf-8") as f:
        f.write(h)

    # 2. Generate v68_kernel.c from v67_kernel.c
    with open(v67_c, "r", encoding="utf-8") as f:
        c = f.read()

    c = c.replace("v6.7 Kernel (`GNO-INDEX`)", "v6.8 Kernel (`GNO-GATE`)")
    c = c.replace("kernel_abi_v67.h", "kernel_abi_v68.h")
    c = c.replace("GNO_INDEX67_MODE_INDEX", "GNO_GATE68_MODE_GATE")
    c = c.replace("GNO_INDEX67_", "GNO_GATE68_")
    c = c.replace("GnoIndex67", "GnoGate68")
    c = c.replace("gno_v67_run_index_bench", "gno_v68_run_gate_bench")
    c = c.replace("gno_v67_pool_shutdown", "gno_v68_pool_shutdown")
    c = c.replace("V67Workload", "V68Workload")
    c = c.replace("V67Shared", "V68Shared")
    c = c.replace("PackedArena67", "PackedArena68")
    c = c.replace("PACKED67_", "PACKED68_")
    c = c.replace("KeyBucket8_67", "KeyBucket8_68")
    c = c.replace("ValBucket8_67", "ValBucket8_68")
    c = c.replace("DenseBm67", "DenseBm68")
    c = c.replace("ExecMeta67", "ExecMeta68")
    c = c.replace("Index67", "Gate68")
    c = c.replace("index67_", "gate68_")
    c = c.replace("PosixMsg67", "PosixMsg68")
    c = c.replace("pa67_", "pa68_")
    c = c.replace("pool67_", "pool68_")
    c = c.replace("g_pool67", "g_pool68")
    c = c.replace("_v67", "_v68")
    c = c.replace("derive_ipc_base_key67", "derive_ipc_base_key68")

    # Add 8-wide 512-bit AVX-512DQ paired-page recovery wavefront helper right after xor_chunk8_wave
    old_chunk_end = """static inline uint64_t xor_chunk8_wave(uint64_t key_hi, uint32_t base_key, const uint64_t *vals) {
    const __m512i iota = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    __m512i kvec = _mm512_add_epi64(_mm512_set1_epi64((long long)(key_hi | (uint64_t)base_key)), iota);
    __m512i v = _mm512_loadu_si512((const void *)vals);
    return hxor_m512i(_mm512_xor_si512(mix64_vec8(kvec), v));
}"""

    new_chunk_end = old_chunk_end + """

static inline __m512i rec_page_samples_pair_wave8(
    uint32_t a, uint32_t p0, const uint64_t *v0, uint32_t p1, const uint64_t *v1
) {
    uint32_t o00 = (p0 * 37u + a * 17u) & 511u;
    uint32_t o01 = (o00 + 113u) & 511u;
    uint32_t o02 = (o00 + 226u) & 511u;
    uint32_t o03 = (o00 + 339u) & 511u;
    uint32_t o10 = (p1 * 37u + a * 17u) & 511u;
    uint32_t o11 = (o10 + 113u) & 511u;
    uint32_t o12 = (o10 + 226u) & 511u;
    uint32_t o13 = (o10 + 339u) & 511u;
    uint64_t a_hi = (uint64_t)a << 32;
    uint64_t b0 = a_hi | ((uint64_t)p0 << 9);
    uint64_t b1 = a_hi | ((uint64_t)p1 << 9);
    __m512i kvec = _mm512_set_epi64(
        (long long)(b1 | o13), (long long)(b1 | o12), (long long)(b1 | o11), (long long)(b1 | o10),
        (long long)(b0 | o03), (long long)(b0 | o02), (long long)(b0 | o01), (long long)(b0 | o00));
    __m512i vvec = _mm512_set_epi64(
        (long long)v1[o13], (long long)v1[o12], (long long)v1[o11], (long long)v1[o10],
        (long long)v0[o03], (long long)v0[o02], (long long)v0[o01], (long long)v0[o00]);
    return _mm512_xor_si512(mix64_vec8(kvec), vvec);
}"""
    assert old_chunk_end in c, "old_chunk_end not found"
    c = c.replace(old_chunk_end, new_chunk_end, 1)

    # Track pg_slot_dirty on PackedArena68 so gated-off runs skip 4 KiB pg_slot_head memset completely
    old_pa_idx = "    uint32_t       use_pg_slot_idx;"
    new_pa_idx = """    uint32_t       use_pg_slot_idx;
    uint32_t       pg_slot_dirty;"""
    assert old_pa_idx in c
    c = c.replace(old_pa_idx, new_pa_idx, 1)

    old_reset_sp = """            a->emeta[pg].dense_idx_p1 = 0u;
            a->pg_slot_head[pg] = -1;
        }"""
    new_reset_sp = """            a->emeta[pg].dense_idx_p1 = 0u;
            if (a->pg_slot_dirty) a->pg_slot_head[pg] = -1;
        }
        a->pg_slot_dirty = 0u;"""
    assert old_reset_sp in c
    c = c.replace(old_reset_sp, new_reset_sp, 1)

    old_reset_fl = """        memset(a->sector_bm, 0, sizeof(a->sector_bm));
        memset(a->emeta, 0, sizeof(a->emeta));
        memset(a->pg_slot_head, 0xFF, sizeof(a->pg_slot_head));"""
    new_reset_fl = """        memset(a->sector_bm, 0, sizeof(a->sector_bm));
        memset(a->emeta, 0, sizeof(a->emeta));
        if (a->pg_slot_dirty) {
            memset(a->pg_slot_head, 0xFF, sizeof(a->pg_slot_head));
            a->pg_slot_dirty = 0u;
        }"""
    assert old_reset_fl in c
    c = c.replace(old_reset_fl, new_reset_fl, 1)

    # Add p0_promoted_sum and per-ASID telemetry to V68Shared
    old_p0_sum = "    _Atomic uint64_t   p0_active_pages_sum;"
    new_p0_sum = """    _Atomic uint64_t   p0_active_pages_sum;
    _Atomic uint64_t   p0_promoted_sum;"""
    assert old_p0_sum in c
    c = c.replace(old_p0_sum, new_p0_sum, 1)

    old_sh_arr = "    uint64_t           asid_promo_slots_scanned[GNO_GATE68_NUM_ASIDS];\n"
    new_sh_arr = """    uint64_t           asid_promo_slots_scanned[GNO_GATE68_NUM_ASIDS];
    uint64_t           asid_pg_idx_gated_off[GNO_GATE68_NUM_ASIDS];
    uint64_t           asid_rec_wave8_pairs[GNO_GATE68_NUM_ASIDS];
"""
    assert old_sh_arr in c
    c = c.replace(old_sh_arr, new_sh_arr, 1)

    # Add resolve_pg_idx_v68 right after resolve_union_v68
    old_res_union = """    if (avg_active < 64ULL) {
        *gated_off = 1;
        return 0;
    }
    return 1;
}"""
    new_res_union = old_res_union + """

static inline uint32_t resolve_pg_idx_v68(const V68Shared *sh, int *gated_off) {
    *gated_off = 0;
    if (sh->cfg.pg_slot_idx == 0u) return 0u;
    if (sh->cfg.adapt_pg_idx == 0u) return 1u;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 1u;
    uint64_t p0_prom = atomic_load_explicit(&sh->p0_promoted_sum, memory_order_relaxed);
    if (p0_prom == 0ULL) {
        *gated_off = 1;
        return 0u;
    }
    return 1u;
}"""
    assert old_res_union in c
    c = c.replace(old_res_union, new_res_union, 1)

    # Set pa->pg_slot_dirty = pa->use_pg_slot_idx in Phase 0 and record p0_promoted_sum
    old_p0_idx = "    pa->use_pg_slot_idx = (sh->cfg.pg_slot_idx != 0u) ? 1u : 0u;"
    new_p0_idx = """    pa->use_pg_slot_idx = (sh->cfg.pg_slot_idx != 0u) ? 1u : 0u;
    if (pa->use_pg_slot_idx) pa->pg_slot_dirty = 1u;"""
    assert old_p0_idx in c
    c = c.replace(old_p0_idx, new_p0_idx, 1)

    old_p0_tel = "    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);"
    new_p0_tel = """    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_promoted_sum, pa->pages_promoted, memory_order_relaxed);"""
    assert old_p0_tel in c
    c = c.replace(old_p0_tel, new_p0_tel, 1)

    # Gate Phase-1 pg_slot_idx using resolve_pg_idx_v68
    old_p1_idx = """    pa68_reset(pa, sh->cfg.hash_fn, safe_exp, resolve_promote_thresh_v68(sh, w->p1_len[a]), sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad);
    pa->use_pg_slot_idx = (sh->cfg.pg_slot_idx != 0u) ? 1u : 0u;"""
    new_p1_idx = """    pa68_reset(pa, sh->cfg.hash_fn, safe_exp, resolve_promote_thresh_v68(sh, w->p1_len[a]), sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad);
    int pg_gated = 0;
    pa->use_pg_slot_idx = resolve_pg_idx_v68(sh, &pg_gated);
    if (pa->use_pg_slot_idx) pa->pg_slot_dirty = 1u;
    if (pg_gated) sh->asid_pg_idx_gated_off[a]++;"""
    assert old_p1_idx in c
    c = c.replace(old_p1_idx, new_p1_idx, 1)

    # Upgrade recover_asid_body_impl verification sweep to H2 (8-wide 512-bit paired-page AVX-512DQ wavefront)
    old_rec_loop = """    uint64_t rxor = 0;
    uint32_t shift = is_sec64 ? 3u : 4u;
    for (uint32_t blk = 0; blk < (GNO_GATE68_NUM_PAGES / 64u); blk++) {
        uint64_t a_dbm = arena->dense_bm[blk];
        uint64_t a_sbm = arena->page_dirty_bm[blk];
        uint64_t p_dbm = parent_pa->dense_bm[blk];
        uint64_t p_sbm = parent_pa->page_dirty_bm[blk];
        uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;
        uint32_t base_p = blk << 6;
        if (any_bm == 0ULL) {
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                rxor ^= rec_page_samples_dispatch(a, p, &w->root_pages_flat[(size_t)p << 9], use_wave);
            }
            continue;
        }
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t p = base_p + k;
            uint64_t bit = 1ULL << k;
            if (!(any_bm & bit)) {
                rxor ^= rec_page_samples_dispatch(a, p, &w->root_pages_flat[(size_t)p << 9], use_wave);
            } else if (a_dbm & bit) {
                const uint64_t *dpv = arena->dense_val_ptr[p];
                rxor ^= rec_page_samples_dispatch(a, p, dpv, use_wave);
            } else {
                uint64_t asbm = (a_sbm & bit) ? ((is_sec64 || fgran != GNO_GATE68_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                int p_is_dense = (p_dbm & bit) ? 1 : 0;
                uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((is_sec64 || fgran != GNO_GATE68_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_val_ptr[p] : &w->root_pages_flat[(size_t)p << 9];
                if (use_m4) {
                    uint32_t o0 = (p * 37u + a * 17u) & 511u;
                    uint32_t o1 = (o0 + 113u) & 511u;
                    uint32_t o2 = (o0 + 226u) & 511u;
                    uint32_t o3 = (o0 + 339u) & 511u;
                    uint64_t m4 = (1ULL << (o0 >> shift)) | (1ULL << (o1 >> shift))
                                | (1ULL << (o2 >> shift)) | (1ULL << (o3 >> shift));
                    if (((asbm | psbm) & m4) == 0ULL) {
                        rxor ^= rec_page_samples_dispatch(a, p, base_ptr, use_wave);
                        if (a_sbm & bit) rec_probes_skipped += 4ULL;
                        if (!p_is_dense && (p_sbm & bit)) rec_probes_skipped += 4ULL;
                        m4_fast_hits++;
                        continue;
                    }
                }"""

    new_rec_loop = """    uint64_t rxor = 0, wave8_pairs = 0;
    uint32_t shift = is_sec64 ? 3u : 4u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const int use_wave8 = (use_wave && sh->cfg.rec_wave8 != 0u) ? 1 : 0;
    __m512i v_rxor_w8 = _mm512_setzero_si512();
    int has_pend = 0;
    uint32_t pend_p = 0;
    const uint64_t *pend_ptr = NULL;
#else
    const int use_wave8 = 0;
#endif
    for (uint32_t blk = 0; blk < (GNO_GATE68_NUM_PAGES / 64u); blk++) {
        uint64_t a_dbm = arena->dense_bm[blk];
        uint64_t a_sbm = arena->page_dirty_bm[blk];
        uint64_t p_dbm = parent_pa->dense_bm[blk];
        uint64_t p_sbm = parent_pa->page_dirty_bm[blk];
        uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;
        uint32_t base_p = blk << 6;
        if (any_bm == 0ULL) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            if (use_wave8) {
                for (uint32_t k = 0; k < 64u; k += 2u) {
                    uint32_t p0 = base_p + k;
                    uint32_t p1 = p0 + 1u;
                    v_rxor_w8 = _mm512_xor_si512(
                        v_rxor_w8,
                        rec_page_samples_pair_wave8(a, p0, &w->root_pages_flat[(size_t)p0 << 9],
                                                    p1, &w->root_pages_flat[(size_t)p1 << 9]));
                }
                wave8_pairs += 32ULL;
                continue;
            }
#endif
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                rxor ^= rec_page_samples_dispatch(a, p, &w->root_pages_flat[(size_t)p << 9], use_wave);
            }
            continue;
        }
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t p = base_p + k;
            uint64_t bit = 1ULL << k;
            if (!(any_bm & bit)) {
                const uint64_t *rptr = &w->root_pages_flat[(size_t)p << 9];
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                if (use_wave8) {
                    if (has_pend) {
                        v_rxor_w8 = _mm512_xor_si512(v_rxor_w8, rec_page_samples_pair_wave8(a, pend_p, pend_ptr, p, rptr));
                        has_pend = 0;
                        wave8_pairs++;
                    } else {
                        pend_p = p; pend_ptr = rptr; has_pend = 1;
                    }
                } else
#endif
                { rxor ^= rec_page_samples_dispatch(a, p, rptr, use_wave); }
            } else if (a_dbm & bit) {
                const uint64_t *dpv = arena->dense_val_ptr[p];
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                if (use_wave8) {
                    if (has_pend) {
                        v_rxor_w8 = _mm512_xor_si512(v_rxor_w8, rec_page_samples_pair_wave8(a, pend_p, pend_ptr, p, dpv));
                        has_pend = 0;
                        wave8_pairs++;
                    } else {
                        pend_p = p; pend_ptr = dpv; has_pend = 1;
                    }
                } else
#endif
                { rxor ^= rec_page_samples_dispatch(a, p, dpv, use_wave); }
            } else {
                uint64_t asbm = (a_sbm & bit) ? ((is_sec64 || fgran != GNO_GATE68_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                int p_is_dense = (p_dbm & bit) ? 1 : 0;
                uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((is_sec64 || fgran != GNO_GATE68_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_val_ptr[p] : &w->root_pages_flat[(size_t)p << 9];
                if (use_m4) {
                    uint32_t o0 = (p * 37u + a * 17u) & 511u;
                    uint32_t o1 = (o0 + 113u) & 511u;
                    uint32_t o2 = (o0 + 226u) & 511u;
                    uint32_t o3 = (o0 + 339u) & 511u;
                    uint64_t m4 = (1ULL << (o0 >> shift)) | (1ULL << (o1 >> shift))
                                | (1ULL << (o2 >> shift)) | (1ULL << (o3 >> shift));
                    if (((asbm | psbm) & m4) == 0ULL) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                        if (use_wave8) {
                            if (has_pend) {
                                v_rxor_w8 = _mm512_xor_si512(v_rxor_w8, rec_page_samples_pair_wave8(a, pend_p, pend_ptr, p, base_ptr));
                                has_pend = 0;
                                wave8_pairs++;
                            } else {
                                pend_p = p; pend_ptr = base_ptr; has_pend = 1;
                            }
                        } else
#endif
                        { rxor ^= rec_page_samples_dispatch(a, p, base_ptr, use_wave); }
                        if (a_sbm & bit) rec_probes_skipped += 4ULL;
                        if (!p_is_dense && (p_sbm & bit)) rec_probes_skipped += 4ULL;
                        m4_fast_hits++;
                        continue;
                    }
                }"""
    assert old_rec_loop in c, "old_rec_loop not found"
    c = c.replace(old_rec_loop, new_rec_loop, 1)

    old_rec_end = "    sh->asid_rec_xor[a] = rxor;"
    new_rec_end = """#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (use_wave8) {
        if (has_pend) rxor ^= rec_page_samples_dispatch(a, pend_p, pend_ptr, use_wave);
        rxor ^= hxor_m512i(v_rxor_w8);
    }
#endif
    sh->asid_rec_xor[a] = rxor;
    sh->asid_rec_wave8_pairs[a] = wave8_pairs;"""
    assert old_rec_end in c
    c = c.replace(old_rec_end, new_rec_end, 1)

    # Aggregate pg_idx_gated_off and rec_wave8_pairs in run_v68_kernel
    old_agg_init = "    uint64_t retained_b = 0, written_b = 0, compactions = 0, ckpt_allocs = 0, union_hits = 0, union_gated = 0, wr_flushes = 0, rec_uniq = 0, promo_scanned = 0;\n"
    new_agg_init = "    uint64_t retained_b = 0, written_b = 0, compactions = 0, ckpt_allocs = 0, union_hits = 0, union_gated = 0, wr_flushes = 0, rec_uniq = 0, promo_scanned = 0, pg_gated_cnt = 0, w8_pairs = 0;\n"
    assert old_agg_init in c
    c = c.replace(old_agg_init, new_agg_init, 1)

    old_agg_loop = "        promo_scanned += sh->asid_promo_slots_scanned[a];\n"
    new_agg_loop = """        promo_scanned += sh->asid_promo_slots_scanned[a];
        pg_gated_cnt += sh->asid_pg_idx_gated_off[a];
        w8_pairs += sh->asid_rec_wave8_pairs[a];
"""
    assert old_agg_loop in c
    c = c.replace(old_agg_loop, new_agg_loop, 1)

    old_res_set = "    res->promo_slots_scanned = promo_scanned;\n"
    new_res_set = """    res->promo_slots_scanned = promo_scanned;
    res->pg_idx_gated_off = pg_gated_cnt;
    res->rec_wave8_pairs = w8_pairs;
"""
    assert old_res_set in c
    c = c.replace(old_res_set, new_res_set, 1)

    with open(src_c, "w", encoding="utf-8") as f:
        f.write(c)


if __name__ == "__main__":
    ensure_v68_sources(force=True)
    print("BUILD_V68_OK")
