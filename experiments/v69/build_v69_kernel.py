"""Deterministic C source builder for GPU-Native OS v6.9 (`GNO-COMPACT`).
Generates `experiments/v69/kernel_abi_v69.h` and `experiments/v69/v69_kernel.c` from `v6.8`
(calling `ensure_v68_sources()` first so cold-boot CI builds are 100% self-contained).
"""
import os

V69_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(V69_DIR))


def ensure_v69_sources(force: bool = False) -> None:
    from experiments.v68.build_v68_kernel import ensure_v68_sources
    ensure_v68_sources(force=force)

    hdr = os.path.join(V69_DIR, "kernel_abi_v69.h")
    src_c = os.path.join(V69_DIR, "v69_kernel.c")
    v68_c = os.path.join(REPO, "experiments/v68/v68_kernel.c")
    this_py = os.path.abspath(__file__)
    if not force and os.path.exists(hdr) and os.path.exists(src_c):
        m_out = min(os.path.getmtime(hdr), os.path.getmtime(src_c))
        if m_out >= max(os.path.getmtime(v68_c), os.path.getmtime(this_py)):
            return

    # 1. Generate kernel_abi_v69.h
    with open(os.path.join(REPO, "experiments/v68/kernel_abi_v68.h"), "r", encoding="utf-8") as f:
        h = f.read()

    h = h.replace("GNO_KERNEL_ABI_V68_H", "GNO_KERNEL_ABI_V69_H")
    h = h.replace("GNO_GATE68_MODE_GATE", "GNO_COMPACT69_MODE_COMPACT")
    h = h.replace("GNO_GATE68_", "GNO_COMPACT69_")
    h = h.replace("GnoGate68", "GnoCompact69")
    h = h.replace("gno_v68_run_gate_bench", "gno_v69_run_compact_bench")
    h = h.replace("gno_v68_pool_shutdown", "gno_v69_pool_shutdown")

    old_cfg_tail = """    uint32_t rec_wave8;       /* 1 = 8-wide 512-bit AVX-512DQ paired-page recovery wavefront, 0 = 4-wide */
} GnoCompact69Config;"""
    new_cfg_tail = """    uint32_t rec_wave8;       /* 1 = branchless clean-block-only 8-wide 512-bit AVX-512DQ recovery wavefront, 0 = 4-wide */
    uint32_t hot_dense_fast;  /* 1 = single-indirection emeta[pg].dense_idx_p1 write path (zero dense_val_ptr load), 0 = ptr table */
} GnoCompact69Config;"""
    assert old_cfg_tail in h, "old_cfg_tail not found"
    h = h.replace(old_cfg_tail, new_cfg_tail, 1)

    with open(hdr, "w", encoding="utf-8") as f:
        f.write(h)

    # 2. Generate v69_kernel.c from v68_kernel.c
    with open(v68_c, "r", encoding="utf-8") as f:
        c = f.read()

    c = c.replace("v6.8 Kernel (`GNO-GATE`)", "v6.9 Kernel (`GNO-COMPACT`)")
    c = c.replace("kernel_abi_v68.h", "kernel_abi_v69.h")
    c = c.replace("GNO_GATE68_MODE_GATE", "GNO_COMPACT69_MODE_COMPACT")
    c = c.replace("GNO_GATE68_", "GNO_COMPACT69_")
    c = c.replace("GnoGate68", "GnoCompact69")
    c = c.replace("gno_v68_run_gate_bench", "gno_v69_run_compact_bench")
    c = c.replace("gno_v68_pool_shutdown", "gno_v69_pool_shutdown")
    c = c.replace("V68Workload", "V69Workload")
    c = c.replace("V68Shared", "V69Shared")
    c = c.replace("PackedArena68", "PackedArena69")
    c = c.replace("PACKED68_", "PACKED69_")
    c = c.replace("KeyBucket8_68", "KeyBucket8_69")
    c = c.replace("ValBucket8_68", "ValBucket8_69")
    c = c.replace("DenseBm68", "DenseBm69")
    c = c.replace("ExecMeta68", "ExecMeta69")
    c = c.replace("Gate68", "Compact69")
    c = c.replace("gate68_", "compact69_")
    c = c.replace("PosixMsg68", "PosixMsg69")
    c = c.replace("pa68_", "pa69_")
    c = c.replace("pool68_", "pool69_")
    c = c.replace("g_pool68", "g_pool69")
    c = c.replace("_v68", "_v69")
    c = c.replace("derive_ipc_base_key68", "derive_ipc_base_key69")

    # H2: Add use_hot_dense_fast flag to PackedArena69 and use single-indirection em->dense_idx_p1 in pa69_exec_put_impl
    old_pa_flag = "    uint32_t       pg_slot_dirty;"
    new_pa_flag = """    uint32_t       pg_slot_dirty;
    uint32_t       use_hot_dense_fast;"""
    assert old_pa_flag in c
    c = c.replace(old_pa_flag, new_pa_flag, 1)

    old_dense_put = """    ExecMeta69 *em = &a->emeta[pg];
    if (a->dense_cnt != 0u) {
        uint64_t *dv = a->dense_val_ptr[pg];
        if (dv != NULL) {
            *existed = 1;
            *old_val = dv[off];
            dv[off] = val;
            uint32_t idx = em->dense_idx_p1 - 1u;
            uint32_t w64 = off >> 6;
            uint64_t bit = 1ULL << (off & 63u);
            DenseBm69 *dbm = &a->dense_bms[idx];"""

    new_dense_put = """    ExecMeta69 *em = &a->emeta[pg];
    if (a->use_hot_dense_fast) {
        uint32_t idx_p1 = em->dense_idx_p1;
        if (idx_p1 != 0u) {
            uint32_t idx = idx_p1 - 1u;
            uint64_t *dv = &a->dense_vals[(size_t)idx << 9];
            *existed = 1;
            *old_val = dv[off];
            dv[off] = val;
            uint32_t w64 = off >> 6;
            uint64_t bit = 1ULL << (off & 63u);
            DenseBm69 *dbm = &a->dense_bms[idx];
            if (__builtin_expect((dbm->epoch_bm[w64] & bit) == 0ULL, 0)) {
                dbm->epoch_bm[w64] |= bit;
                uint32_t ec = ++em->epoch_cnt;
                if (ec > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = ec;
                if (!(dbm->dirty_bm[w64] & bit)) {
                    dbm->dirty_bm[w64] |= bit;
                    uint32_t dc = ++em->dirty_cnt;
                    a->total_dirty_est++;
                    if (dc > a->max_pg_dirty) a->max_pg_dirty = dc;
                }
            }
            return UINT32_MAX;
        }
    } else if (a->dense_cnt != 0u) {
        uint64_t *dv = a->dense_val_ptr[pg];
        if (dv != NULL) {
            *existed = 1;
            *old_val = dv[off];
            dv[off] = val;
            uint32_t idx = em->dense_idx_p1 - 1u;
            uint32_t w64 = off >> 6;
            uint64_t bit = 1ULL << (off & 63u);
            DenseBm69 *dbm = &a->dense_bms[idx];"""
    assert old_dense_put in c, "old_dense_put not found"
    c = c.replace(old_dense_put, new_dense_put, 1)

    # Set use_hot_dense_fast in Phase 0 and Phase 1
    old_p0_set = "    if (pa->use_pg_slot_idx) pa->pg_slot_dirty = 1u;"
    new_p0_set = """    if (pa->use_pg_slot_idx) pa->pg_slot_dirty = 1u;
    pa->use_hot_dense_fast = (sh->cfg.hot_dense_fast != 0u) ? 1u : 0u;"""
    assert c.count(old_p0_set) == 2, f"expected 2 pg_slot_dirty sites, got {c.count(old_p0_set)}"
    c = c.replace(old_p0_set, new_p0_set)

    # H1: Convert rec_wave8 in recover_asid_body_impl to BRANCHLESS clean-block-only (any_bm == 0ULL),
    # removing the 50/50 `if (has_pend)` branch from partially-dirty blocks!
    old_rec_w8 = """#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const int use_wave8 = (use_wave && sh->cfg.rec_wave8 != 0u) ? 1 : 0;
    __m512i v_rxor_w8 = _mm512_setzero_si512();
    int has_pend = 0;
    uint32_t pend_p = 0;
    const uint64_t *pend_ptr = NULL;
#else
    const int use_wave8 = 0;
#endif"""
    new_rec_w8 = """#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const int use_wave8 = (use_wave && sh->cfg.rec_wave8 != 0u) ? 1 : 0;
    __m512i v_rxor_w8 = _mm512_setzero_si512();
#else
    const int use_wave8 = 0;
#endif"""
    assert old_rec_w8 in c, "old_rec_w8 not found"
    c = c.replace(old_rec_w8, new_rec_w8, 1)

    # Remove the 3 `has_pend` blocks inside the partially-dirty loop (fall straight back to 4-wide dispatch)
    old_pend_1 = """#if defined(__AVX512F__) && defined(__AVX512DQ__)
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
                { rxor ^= rec_page_samples_dispatch(a, p, rptr, use_wave); }"""
    assert old_pend_1 in c, "old_pend_1 not found"
    c = c.replace(old_pend_1, "                rxor ^= rec_page_samples_dispatch(a, p, rptr, use_wave);", 1)

    old_pend_2 = """#if defined(__AVX512F__) && defined(__AVX512DQ__)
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
                { rxor ^= rec_page_samples_dispatch(a, p, dpv, use_wave); }"""
    assert old_pend_2 in c, "old_pend_2 not found"
    c = c.replace(old_pend_2, "                rxor ^= rec_page_samples_dispatch(a, p, dpv, use_wave);", 1)

    old_pend_3 = """#if defined(__AVX512F__) && defined(__AVX512DQ__)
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
                        { rxor ^= rec_page_samples_dispatch(a, p, base_ptr, use_wave); }"""
    assert old_pend_3 in c, "old_pend_3 not found"
    c = c.replace(old_pend_3, "                        rxor ^= rec_page_samples_dispatch(a, p, base_ptr, use_wave);", 1)

    old_pend_end = """    if (use_wave8) {
        if (has_pend) rxor ^= rec_page_samples_dispatch(a, pend_p, pend_ptr, use_wave);
        rxor ^= hxor_m512i(v_rxor_w8);
    }"""
    new_pend_end = """    if (use_wave8) {
        rxor ^= hxor_m512i(v_rxor_w8);
    }"""
    assert old_pend_end in c, "old_pend_end not found"
    c = c.replace(old_pend_end, new_pend_end, 1)

    with open(src_c, "w", encoding="utf-8") as f:
        f.write(c)


if __name__ == "__main__":
    ensure_v69_sources(force=True)
    print("BUILD_V69_OK")
