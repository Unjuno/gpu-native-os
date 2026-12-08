"""Deterministic C source builder for GPU-Native OS v7.4 (`GNO-REGIME`).
Generates `experiments/v74/kernel_abi_v74.h` and `experiments/v74/v74_kernel.c` from `v7.2`
(calling `ensure_v72_sources()` first so cold-boot CI builds are 100% self-contained).
"""
import os

V74_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(V74_DIR))


def ensure_v74_sources(force: bool = False) -> None:
    from experiments.v72.build_v72_kernel import ensure_v72_sources
    ensure_v72_sources(force=force)

    hdr = os.path.join(V74_DIR, "kernel_abi_v74.h")
    src_c = os.path.join(V74_DIR, "v74_kernel.c")
    v72_c = os.path.join(REPO, "experiments/v72/v72_kernel.c")
    this_py = os.path.abspath(__file__)
    if not force and os.path.exists(hdr) and os.path.exists(src_c):
        m_out = min(os.path.getmtime(hdr), os.path.getmtime(src_c))
        if m_out >= max(os.path.getmtime(v72_c), os.path.getmtime(this_py)):
            return

    with open(os.path.join(REPO, "experiments/v72/kernel_abi_v72.h"), "r", encoding="utf-8") as f:
        h = f.read()

    h = h.replace("GNO_KERNEL_ABI_V72_H", "GNO_KERNEL_ABI_V74_H")
    h = h.replace("GNO_ASPLIT72_MODE_ASPLIT", "GNO_REGIME74_MODE_REGIME")
    h = h.replace("GNO_ASPLIT72_", "GNO_REGIME74_")
    h = h.replace("GnoAsplit72", "GnoRegime74")
    h = h.replace("gno_v72_run_asplit_bench", "gno_v74_run_regime_bench")
    h = h.replace("gno_v72_pool_shutdown", "gno_v74_pool_shutdown")

    old_cfg_tail = """    uint32_t split_pf_gather;     /* 1 = prefetch next 8-wide gather chunk inside eval_clean_reads_vec8, 0 = off */
} GnoRegime74Config;"""
    new_cfg_tail = """    uint32_t split_pf_gather;     /* 1 = prefetch next 8-wide gather chunk inside eval_clean_reads_vec8, 0 = off */
    uint32_t regime_adapt_ctrl;   /* 0 = off, 1 = !uu && p0_promoted>0 -> p1 promote_thresh=8, 2 = same + load_factor_pct=45 */
} GnoRegime74Config;"""
    assert old_cfg_tail in h, "old_cfg_tail not found"
    h = h.replace(old_cfg_tail, new_cfg_tail, 1)

    old_res_tail = "    uint64_t rw_split_vec8_reads;"
    new_res_tail = """    uint64_t rw_split_vec8_reads;
    uint64_t regime_ctrl_triggered;"""
    assert old_res_tail in h, "old_res_tail not found"
    h = h.replace(old_res_tail, new_res_tail, 1)

    with open(hdr, "w", encoding="utf-8") as f:
        f.write(h)

    with open(v72_c, "r", encoding="utf-8") as f:
        c = f.read()

    c = c.replace("v7.2 Kernel (`GNO-ADAPT-SPLIT`)", "v7.4 Kernel (`GNO-REGIME`)")
    c = c.replace("kernel_abi_v72.h", "kernel_abi_v74.h")
    c = c.replace("GNO_ASPLIT72_MODE_ASPLIT", "GNO_REGIME74_MODE_REGIME")
    c = c.replace("GNO_ASPLIT72_", "GNO_REGIME74_")
    c = c.replace("GnoAsplit72", "GnoRegime74")
    c = c.replace("gno_v72_run_asplit_bench", "gno_v74_run_regime_bench")
    c = c.replace("gno_v72_pool_shutdown", "gno_v74_pool_shutdown")
    c = c.replace("V72Workload", "V74Workload")
    c = c.replace("V72Shared", "V74Shared")
    c = c.replace("PackedArena72", "PackedArena74")
    c = c.replace("PACKED72_", "PACKED74_")
    c = c.replace("KeyBucket8_72", "KeyBucket8_74")
    c = c.replace("ValBucket8_72", "ValBucket8_74")
    c = c.replace("DenseBm72", "DenseBm74")
    c = c.replace("ExecMeta72", "ExecMeta74")
    c = c.replace("Asplit72", "Regime74")
    c = c.replace("asplit72_", "regime74_")
    c = c.replace("PosixMsg72", "PosixMsg74")
    c = c.replace("pa72_", "pa74_")
    c = c.replace("pool72_", "pool74_")
    c = c.replace("g_pool72", "g_pool74")
    c = c.replace("_v72", "_v74")
    c = c.replace("derive_ipc_base_key72", "derive_ipc_base_key74")

    old_sh = "    uint64_t           asid_rw_split_reads[GNO_REGIME74_NUM_ASIDS];"
    new_sh = """    uint64_t           asid_rw_split_reads[GNO_REGIME74_NUM_ASIDS];
    uint64_t           asid_regime_ctrl[GNO_REGIME74_NUM_ASIDS];"""
    assert old_sh in c, "asid_rw_split_reads not found"
    c = c.replace(old_sh, new_sh, 1)

    old_decl = ", rw_split_reads = 0,"
    new_decl = ", rw_split_reads = 0, regime_ctrl_cnt = 0,"
    assert old_decl in c, "rw_split_reads decl not found"
    c = c.replace(old_decl, new_decl, 1)

    old_agg = "        rw_split_reads += sh->asid_rw_split_reads[a];"
    new_agg = """        rw_split_reads += sh->asid_rw_split_reads[a];
        regime_ctrl_cnt += sh->asid_regime_ctrl[a];"""
    assert old_agg in c, "rw_split_reads agg not found"
    c = c.replace(old_agg, new_agg, 1)

    old_res = "    res->rw_split_vec8_reads = rw_split_reads;"
    new_res = """    res->rw_split_vec8_reads = rw_split_reads;
    res->regime_ctrl_triggered = regime_ctrl_cnt;"""
    assert old_res in c, "res->rw_split_vec8_reads not found"
    c = c.replace(old_res, new_res, 1)

    old_p1_reset = "    pa74_reset(pa, sh->cfg.hash_fn, safe_exp, resolve_promote_thresh_v74(sh, w->p1_len[a]), sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad);"
    new_p1_reset = """    uint32_t p1_pthresh = resolve_promote_thresh_v74(sh, w->p1_len[a]);
    uint32_t p1_lf = sh->cfg.load_factor_pct;
    if (sh->cfg.regime_adapt_ctrl != 0u && !uu &&
        atomic_load_explicit(&sh->p0_promoted_sum, memory_order_relaxed) > 0ULL) {
        if (p1_pthresh > 8u) p1_pthresh = 8u;
        if (sh->cfg.regime_adapt_ctrl >= 2u && p1_lf > 45u) p1_lf = 45u;
        sh->asid_regime_ctrl[a]++;
    }
    pa74_reset(pa, sh->cfg.hash_fn, safe_exp, p1_pthresh, sh->cfg.skew_mult, p1_lf, use_quad);"""
    assert old_p1_reset in c, "old_p1_reset not found"
    c = c.replace(old_p1_reset, new_p1_reset, 1)

    with open(src_c, "w", encoding="utf-8") as f:
        f.write(c)


if __name__ == "__main__":
    ensure_v74_sources(force=True)
    print("BUILD_V74_OK")
