"""Deterministic C source builder for GPU-Native OS v7.1 (`GNO-SPLIT`).
Generates `experiments/v71/kernel_abi_v71.h` and `experiments/v71/v71_kernel.c` from `v7.0`
(calling `ensure_v70_sources()` first so cold-boot CI builds are 100% self-contained).
"""
import os

V71_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(V71_DIR))


def ensure_v71_sources(force: bool = False) -> None:
    from experiments.v70.build_v70_kernel import ensure_v70_sources
    ensure_v70_sources(force=force)

    hdr = os.path.join(V71_DIR, "kernel_abi_v71.h")
    src_c = os.path.join(V71_DIR, "v71_kernel.c")
    v70_c = os.path.join(REPO, "experiments/v70/v70_kernel.c")
    this_py = os.path.abspath(__file__)
    if not force and os.path.exists(hdr) and os.path.exists(src_c):
        m_out = min(os.path.getmtime(hdr), os.path.getmtime(src_c))
        if m_out >= max(os.path.getmtime(v70_c), os.path.getmtime(this_py)):
            return

    # 1. Generate kernel_abi_v71.h
    with open(os.path.join(REPO, "experiments/v70/kernel_abi_v70.h"), "r", encoding="utf-8") as f:
        h = f.read()

    h = h.replace("GNO_KERNEL_ABI_V70_H", "GNO_KERNEL_ABI_V71_H")
    h = h.replace("GNO_PROVE70_MODE_PROVE", "GNO_SPLIT71_MODE_SPLIT")
    h = h.replace("GNO_PROVE70_", "GNO_SPLIT71_")
    h = h.replace("GnoProve70", "GnoSplit71")
    h = h.replace("gno_v70_run_prove_bench", "gno_v71_run_split_bench")
    h = h.replace("gno_v70_pool_shutdown", "gno_v71_pool_shutdown")

    old_cfg_tail = """    uint32_t tx_lookahead_pf;     /* 1 = intra-TX-batch D=4 lookahead software prefetch for clean reads & sparse writes, 0 = off */
} GnoSplit71Config;"""
    new_cfg_tail = """    uint32_t tx_lookahead_pf;     /* 1 = legacy unconditional D=4 lookahead prefetch (falsified in v7.0), 0 = off */
    uint32_t ro_sparse_pf;        /* 0 = off, 1 = read-only D=4 pf gated on (use_union && dense_cnt==0), 2 = same + workers>=2 */
    uint32_t rw_batch_split;      /* 1 = adaptive hazard-free intra-TX R/W stream split + 8-wide AVX-512DQ union gather, 0 = off */
} GnoSplit71Config;"""
    assert old_cfg_tail in h, "old_cfg_tail not found"
    h = h.replace(old_cfg_tail, new_cfg_tail, 1)

    old_res_tail = "    uint32_t avx512_cmpge_active;"
    new_res_tail = """    uint32_t avx512_cmpge_active;
    uint64_t rw_split_vec8_reads;"""
    assert old_res_tail in h, "old_res_tail not found"
    h = h.replace(old_res_tail, new_res_tail, 1)

    with open(hdr, "w", encoding="utf-8") as f:
        f.write(h)

    # 2. Generate v71_kernel.c from v70_kernel.c
    with open(v70_c, "r", encoding="utf-8") as f:
        c = f.read()

    c = c.replace("v7.0 Kernel (`GNO-PROVE`)", "v7.1 Kernel (`GNO-SPLIT`)")
    c = c.replace("kernel_abi_v70.h", "kernel_abi_v71.h")
    c = c.replace("GNO_PROVE70_MODE_PROVE", "GNO_SPLIT71_MODE_SPLIT")
    c = c.replace("GNO_PROVE70_", "GNO_SPLIT71_")
    c = c.replace("GnoProve70", "GnoSplit71")
    c = c.replace("gno_v70_run_prove_bench", "gno_v71_run_split_bench")
    c = c.replace("gno_v70_pool_shutdown", "gno_v71_pool_shutdown")
    c = c.replace("V70Workload", "V71Workload")
    c = c.replace("V70Shared", "V71Shared")
    c = c.replace("PackedArena70", "PackedArena71")
    c = c.replace("PACKED70_", "PACKED71_")
    c = c.replace("KeyBucket8_70", "KeyBucket8_71")
    c = c.replace("ValBucket8_70", "ValBucket8_71")
    c = c.replace("DenseBm70", "DenseBm71")
    c = c.replace("ExecMeta70", "ExecMeta71")
    c = c.replace("Prove70", "Split71")
    c = c.replace("prove70_", "split71_")
    c = c.replace("PosixMsg70", "PosixMsg71")
    c = c.replace("pa70_", "pa71_")
    c = c.replace("pool70_", "pool71_")
    c = c.replace("g_pool70", "g_pool71")
    c = c.replace("_v70", "_v71")
    c = c.replace("derive_ipc_base_key70", "derive_ipc_base_key71")

    # Add per-ASID rw_split_vec8_reads telemetry to V71Shared
    old_sh_mode = "    uint32_t           mode;"
    new_sh_mode = """    uint32_t           mode;
    uint32_t           workers;"""
    assert old_sh_mode in c, "old_sh_mode not found"
    c = c.replace(old_sh_mode, new_sh_mode, 1)

    old_set_mode = "    sh->mode = mode;"
    new_set_mode = """    sh->mode = mode;
    sh->workers = workers;"""
    assert old_set_mode in c, "old_set_mode not found"
    c = c.replace(old_set_mode, new_set_mode, 1)

    old_sh_flushes = "    uint64_t           asid_wave_read_flushes[GNO_SPLIT71_NUM_ASIDS];"
    new_sh_flushes = """    uint64_t           asid_wave_read_flushes[GNO_SPLIT71_NUM_ASIDS];
    uint64_t           asid_rw_split_reads[GNO_SPLIT71_NUM_ASIDS];"""
    assert old_sh_flushes in c, "asid_wave_read_flushes not found"
    c = c.replace(old_sh_flushes, new_sh_flushes, 1)

    old_decl = ", wr_flushes = 0,"
    new_decl = ", wr_flushes = 0, rw_split_reads = 0,"
    assert old_decl in c, "wr_flushes decl not found"
    c = c.replace(old_decl, new_decl, 1)

    old_agg = "        wr_flushes += sh->asid_wave_read_flushes[a];"
    new_agg = """        wr_flushes += sh->asid_wave_read_flushes[a];
        rw_split_reads += sh->asid_rw_split_reads[a];"""
    assert old_agg in c, "wave_read_flushes agg not found"
    c = c.replace(old_agg, new_agg, 1)

    old_res_wr = "    res->wave_read_flushes = wr_flushes;"
    new_res_wr = """    res->wave_read_flushes = wr_flushes;
    res->rw_split_vec8_reads = rw_split_reads;"""
    assert old_res_wr in c, "res->wave_read_flushes not found"
    c = c.replace(old_res_wr, new_res_wr, 1)

    # Helper for hazard-free clean-read 8-wide gather + mix64_vec8 right before exec_phase0_loop_impl
    split_helper = r"""
static inline __attribute__((always_inline)) uint64_t eval_clean_reads_vec8_v71(
    const uint64_t * __restrict__ root_pages_flat,
    const uint32_t * __restrict__ cr_rk,
    uint32_t cr_cnt,
    uint64_t a_hi
) {
    uint64_t rx = 0ULL;
    uint32_t j = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (cr_cnt >= 8u) {
        __m512i v_rx = _mm512_setzero_si512();
        const __m512i v_ahi = _mm512_set1_epi64((long long)a_hi);
        for (; j + 8u <= cr_cnt; j += 8u) {
            __m256i v_idx = _mm256_loadu_si256((const __m256i *)&cr_rk[j]);
            __m512i v_val = _mm512_i32gather_epi64(v_idx, (const long long *)root_pages_flat, 8);
            __m512i v_k = _mm512_or_si512(v_ahi, _mm512_cvtepu32_epi64(v_idx));
            v_rx = _mm512_xor_si512(v_rx, _mm512_xor_si512(mix64_vec8(v_k), v_val));
        }
        rx ^= hxor_m512i(v_rx);
    }
#endif
    for (; j < cr_cnt; j++) {
        uint32_t rk = cr_rk[j];
        rx ^= mix64(a_hi | rk) ^ root_pages_flat[rk];
    }
    return rx;
}

"""
    anchor_p0 = "static inline __attribute__((always_inline)) void exec_phase0_loop_impl("
    assert anchor_p0 in c, "exec_phase0_loop_impl not found"
    c = c.replace(anchor_p0, split_helper + anchor_p0, 1)

    old_loc = "    uint64_t local_uf_hits = 0, local_wr_flushes = 0;"
    new_loc = "    uint64_t local_uf_hits = 0, local_wr_flushes = 0, local_rw_split_reads = 0;"
    assert c.count(old_loc) == 2, f"expected 2 local_uf_hits lines, got {c.count(old_loc)}"
    c = c.replace(old_loc, new_loc)

    old_store = "    sh->asid_wave_read_flushes[a] += local_wr_flushes;"
    new_store = """    sh->asid_wave_read_flushes[a] += local_wr_flushes;
    sh->asid_rw_split_reads[a] += local_rw_split_reads;"""
    assert c.count(old_store) == 2, f"expected 2 asid_wave_read_flushes stores, got {c.count(old_store)}"
    c = c.replace(old_store, new_store)

    old_p0_body = """        const uint8_t  *perms = w->page_perms;
        const int do_pf = (sh->cfg.tx_lookahead_pf != 0u) ? 1 : 0;
        uint64_t a_hi = (uint64_t)a << 32;
        for (uint32_t i = base; i < end; i++) {
            if (do_pf && i + 4u < end) {
                uint32_t kop_pf = kops[i + 4u];
                uint32_t rk_pf = kop_pf & GNO_SPLIT71_KEY_MASK;
                if (kop_pf & GNO_SPLIT71_OP_WRITE_BIT) {
                    uint32_t b_pf = hash_bucket_v71(rk_pf, pa->bucket_mask, pa->hfn);
                    __builtin_prefetch(&pa->key_buckets[b_pf], 1, 1);
                } else {
                    __builtin_prefetch(&w->root_pages_flat[rk_pf], 0, 1);
                }
            }
            uint32_t kop = kops[i];
            uint32_t rk = kop & GNO_SPLIT71_KEY_MASK;
            if (kop & GNO_SPLIT71_OP_WRITE_BIT) {
                uint32_t pg = rk >> 9;
                if (__builtin_expect(!(perms[pg] & GNO_SPLIT71_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa71_exec_put_impl(pa, rk, vals[i], w, NULL, fgran, &ex, &ov, is_quad, is_sec64);
                    undo[ulen].raw_key = rk;
                    undo[ulen].slot = slot;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = (use_union && is_sec64)
                    ? pa71_read_union_s64(w, pa, NULL, rk, is_quad, 0, &local_uf_hits)
                    : pa71_read_with_parent_impl(w, pa, NULL, rk, fgran, is_quad, 0, is_sec64);
                if (use_wave_read) {
                    rbuf_k[rcnt] = a_hi | rk;
                    rbuf_v[rcnt] = v;
                    if (++rcnt == 8u) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                        __m512i vk = _mm512_load_si512((const void *)rbuf_k);
                        __m512i vv = _mm512_load_si512((const void *)rbuf_v);
                        v_rxor = _mm512_xor_si512(v_rxor, _mm512_xor_si512(mix64_vec8(vk), vv));
#else
                        read_xor ^= flush_read_buf8_scalar(rbuf_k, rbuf_v);
#endif
                        rcnt = 0;
                        local_wr_flushes++;
                    }
                } else {
                    read_xor ^= mix64(a_hi | rk) ^ v;
                }
            }
        }"""

    def make_tx_body(parent_expr: str, parent_quad_expr: str, is_phase1_expr: str) -> str:
        return f"""        const uint8_t  *perms = w->page_perms;
        const int do_split = (use_union && is_sec64 && sh->cfg.rw_batch_split != 0u) ? 1 : 0;
        const int do_ro_pf = ({is_phase1_expr} && !do_split && use_union &&
                              atomic_load_explicit(&sh->p0_promoted_sum, memory_order_relaxed) == 0ULL &&
                              ((sh->cfg.ro_sparse_pf == 1u) || (sh->cfg.ro_sparse_pf == 2u && sh->workers >= 2u))) ? 1 : 0;
        uint64_t a_hi = (uint64_t)a << 32;
        if (do_split) {{
            uint64_t w_bloom[4] = {{0ULL, 0ULL, 0ULL, 0ULL}};
            uint32_t w_keys[GNO_SPLIT71_TX_BATCH];
            uint32_t cr_rk[GNO_SPLIT71_TX_BATCH];
            uint32_t rem_idx[GNO_SPLIT71_TX_BATCH];
            uint32_t w_cnt = 0u, cr_cnt = 0u, rem_cnt = 0u;
            const uint64_t *ubm = pa->union_sector_bm;
            for (uint32_t i = base; i < end; i++) {{
                uint32_t kop = kops[i];
                uint32_t rk = kop & GNO_SPLIT71_KEY_MASK;
                if (kop & GNO_SPLIT71_OP_WRITE_BIT) {{
                    w_bloom[(rk >> 6u) & 3u] |= (1ULL << (rk & 63u));
                    w_keys[w_cnt++] = rk;
                    rem_idx[rem_cnt++] = i;
                }} else {{
                    int raw_haz = 0;
                    if (w_cnt != 0u && (w_bloom[(rk >> 6u) & 3u] & (1ULL << (rk & 63u)))) {{
                        for (uint32_t wk = 0u; wk < w_cnt; wk++) {{
                            if (w_keys[wk] == rk) {{ raw_haz = 1; break; }}
                        }}
                    }}
                    if (!raw_haz && ((ubm[rk >> 9u] & (1ULL << ((rk & 511u) >> 3u))) == 0ULL)) {{
                        cr_rk[cr_cnt++] = rk;
                    }} else {{
                        rem_idx[rem_cnt++] = i;
                    }}
                }}
            }}
            if (cr_cnt != 0u) {{
                read_xor ^= eval_clean_reads_vec8_v71(w->root_pages_flat, cr_rk, cr_cnt, a_hi);
                local_uf_hits += cr_cnt;
                local_rw_split_reads += cr_cnt;
            }}
            for (uint32_t ri = 0u; ri < rem_cnt; ri++) {{
                uint32_t i = rem_idx[ri];
                uint32_t kop = kops[i];
                uint32_t rk = kop & GNO_SPLIT71_KEY_MASK;
                if (kop & GNO_SPLIT71_OP_WRITE_BIT) {{
                    uint32_t pg = rk >> 9;
                    if (__builtin_expect(!(perms[pg] & GNO_SPLIT71_PERM_W), 0)) {{
                        faults++;
                    }} else {{
                        int ex = 0; uint64_t ov = 0;
                        uint32_t slot = pa71_exec_put_impl(pa, rk, vals[i], w, {parent_expr}, fgran, &ex, &ov, is_quad, is_sec64);
                        undo[ulen].raw_key = rk;
                        undo[ulen].slot = slot;
                        undo[ulen].existed = ex;
                        undo[ulen].old_val = ov;
                        ulen++;
                    }}
                }} else {{
                    uint64_t v = pa71_read_union_s64(w, pa, {parent_expr}, rk, is_quad, {parent_quad_expr}, &local_uf_hits);
                    read_xor ^= mix64(a_hi | rk) ^ v;
                }}
            }}
        }} else {{
            for (uint32_t i = base; i < end; i++) {{
                if (do_ro_pf && i + 4u < end) {{
                    uint32_t kop_pf = kops[i + 4u];
                    if (!(kop_pf & GNO_SPLIT71_OP_WRITE_BIT)) {{
                        __builtin_prefetch(&w->root_pages_flat[kop_pf & GNO_SPLIT71_KEY_MASK], 0, 1);
                    }}
                }}
                uint32_t kop = kops[i];
                uint32_t rk = kop & GNO_SPLIT71_KEY_MASK;
                if (kop & GNO_SPLIT71_OP_WRITE_BIT) {{
                    uint32_t pg = rk >> 9;
                    if (__builtin_expect(!(perms[pg] & GNO_SPLIT71_PERM_W), 0)) {{
                        faults++;
                    }} else {{
                        int ex = 0; uint64_t ov = 0;
                        uint32_t slot = pa71_exec_put_impl(pa, rk, vals[i], w, {parent_expr}, fgran, &ex, &ov, is_quad, is_sec64);
                        undo[ulen].raw_key = rk;
                        undo[ulen].slot = slot;
                        undo[ulen].existed = ex;
                        undo[ulen].old_val = ov;
                        ulen++;
                    }}
                }} else {{
                    uint64_t v = (use_union && is_sec64)
                        ? pa71_read_union_s64(w, pa, {parent_expr}, rk, is_quad, {parent_quad_expr}, &local_uf_hits)
                        : pa71_read_with_parent_impl(w, pa, {parent_expr}, rk, fgran, is_quad, {parent_quad_expr}, is_sec64);
                    if (use_wave_read) {{
                        rbuf_k[rcnt] = a_hi | rk;
                        rbuf_v[rcnt] = v;
                        if (++rcnt == 8u) {{
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                            __m512i vk = _mm512_load_si512((const void *)rbuf_k);
                            __m512i vv = _mm512_load_si512((const void *)rbuf_v);
                            v_rxor = _mm512_xor_si512(v_rxor, _mm512_xor_si512(mix64_vec8(vk), vv));
#else
                            read_xor ^= flush_read_buf8_scalar(rbuf_k, rbuf_v);
#endif
                            rcnt = 0;
                            local_wr_flushes++;
                        }}
                    }} else {{
                        read_xor ^= mix64(a_hi | rk) ^ v;
                    }}
                }}
            }}
        }}"""

    assert old_p0_body in c, "old_p0_body not found"
    c = c.replace(old_p0_body, make_tx_body("NULL", "0", "0"), 1)

    old_p1_body = old_p0_body.replace(
        "pa71_exec_put_impl(pa, rk, vals[i], w, NULL, fgran, &ex, &ov, is_quad, is_sec64)",
        "pa71_exec_put_impl(pa, rk, vals[i], w, parent_pa, fgran, &ex, &ov, is_quad, is_sec64)",
    ).replace(
        "pa71_read_union_s64(w, pa, NULL, rk, is_quad, 0, &local_uf_hits)",
        "pa71_read_union_s64(w, pa, parent_pa, rk, is_quad, parent_quad, &local_uf_hits)",
    ).replace(
        "pa71_read_with_parent_impl(w, pa, NULL, rk, fgran, is_quad, 0, is_sec64)",
        "pa71_read_with_parent_impl(w, pa, parent_pa, rk, fgran, is_quad, parent_quad, is_sec64)",
    )
    assert old_p1_body in c, "old_p1_body not found"
    c = c.replace(old_p1_body, make_tx_body("parent_pa", "parent_quad", "1"), 1)

    with open(src_c, "w", encoding="utf-8") as f:
        f.write(c)


if __name__ == "__main__":
    ensure_v71_sources(force=True)
    print("BUILD_V71_OK")
