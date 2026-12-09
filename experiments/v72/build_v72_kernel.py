"""Deterministic C source builder for GPU-Native OS v7.2 (`GNO-ADAPT-SPLIT`).
Generates `experiments/v72/kernel_abi_v72.h` and `experiments/v72/v72_kernel.c` from `v7.1`
(calling `ensure_v71_sources()` first so cold-boot CI builds are 100% self-contained).
"""
import os

V72_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(V72_DIR))


def ensure_v72_sources(force: bool = False) -> None:
    from experiments.v71.build_v71_kernel import ensure_v71_sources
    ensure_v71_sources(force=force)

    hdr = os.path.join(V72_DIR, "kernel_abi_v72.h")
    src_c = os.path.join(V72_DIR, "v72_kernel.c")
    v71_c = os.path.join(REPO, "experiments/v71/v71_kernel.c")
    this_py = os.path.abspath(__file__)
    if not force and os.path.exists(hdr) and os.path.exists(src_c):
        m_out = min(os.path.getmtime(hdr), os.path.getmtime(src_c))
        if m_out >= max(os.path.getmtime(v71_c), os.path.getmtime(this_py)):
            return

    with open(os.path.join(REPO, "experiments/v71/kernel_abi_v71.h"), "r", encoding="utf-8") as f:
        h = f.read()

    h = h.replace("GNO_KERNEL_ABI_V71_H", "GNO_KERNEL_ABI_V72_H")
    h = h.replace("GNO_SPLIT71_MODE_SPLIT", "GNO_ASPLIT72_MODE_ASPLIT")
    h = h.replace("GNO_SPLIT71_", "GNO_ASPLIT72_")
    h = h.replace("GnoSplit71", "GnoAsplit72")
    h = h.replace("gno_v71_run_split_bench", "gno_v72_run_asplit_bench")
    h = h.replace("gno_v71_pool_shutdown", "gno_v72_pool_shutdown")

    old_cfg_tail = """    uint32_t rw_batch_split;      /* 1 = adaptive hazard-free intra-TX R/W stream split + 8-wide AVX-512DQ union gather, 0 = off */
} GnoAsplit72Config;"""
    new_cfg_tail = """    uint32_t rw_batch_split;      /* 1 = ungated R/W split (v7.1 ablation), 2 = adaptive Phase-1 (p0_promoted_sum==0 && workers>=2), 0 = off */
    uint32_t split_pf_gather;     /* 1 = prefetch next 8-wide gather chunk inside eval_clean_reads_vec8, 0 = off */
} GnoAsplit72Config;"""
    assert old_cfg_tail in h, "old_cfg_tail not found"
    h = h.replace(old_cfg_tail, new_cfg_tail, 1)

    with open(hdr, "w", encoding="utf-8") as f:
        f.write(h)

    with open(v71_c, "r", encoding="utf-8") as f:
        c = f.read()

    c = c.replace("v7.1 Kernel (`GNO-SPLIT`)", "v7.2 Kernel (`GNO-ADAPT-SPLIT`)")
    c = c.replace("kernel_abi_v71.h", "kernel_abi_v72.h")
    c = c.replace("GNO_SPLIT71_MODE_SPLIT", "GNO_ASPLIT72_MODE_ASPLIT")
    c = c.replace("GNO_SPLIT71_", "GNO_ASPLIT72_")
    c = c.replace("GnoSplit71", "GnoAsplit72")
    c = c.replace("gno_v71_run_split_bench", "gno_v72_run_asplit_bench")
    c = c.replace("gno_v71_pool_shutdown", "gno_v72_pool_shutdown")
    c = c.replace("V71Workload", "V72Workload")
    c = c.replace("V71Shared", "V72Shared")
    c = c.replace("PackedArena71", "PackedArena72")
    c = c.replace("PACKED71_", "PACKED72_")
    c = c.replace("KeyBucket8_71", "KeyBucket8_72")
    c = c.replace("ValBucket8_71", "ValBucket8_72")
    c = c.replace("DenseBm71", "DenseBm72")
    c = c.replace("ExecMeta71", "ExecMeta72")
    c = c.replace("Split71", "Asplit72")
    c = c.replace("split71_", "asplit72_")
    c = c.replace("PosixMsg71", "PosixMsg72")
    c = c.replace("pa71_", "pa72_")
    c = c.replace("pool71_", "pool72_")
    c = c.replace("g_pool71", "g_pool72")
    c = c.replace("_v71", "_v72")
    c = c.replace("derive_ipc_base_key71", "derive_ipc_base_key72")

    old_eval = """static inline __attribute__((always_inline)) uint64_t eval_clean_reads_vec8_v72(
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
}"""
    new_eval = """static __attribute__((noinline)) uint64_t eval_clean_reads_vec8_v72(
    const uint64_t * __restrict__ root_pages_flat,
    const uint32_t * __restrict__ cr_rk,
    uint32_t cr_cnt,
    uint64_t a_hi,
    int pf_gather
) {
    uint64_t rx = 0ULL;
    uint32_t j = 0u;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (cr_cnt >= 8u) {
        __m512i v_rx = _mm512_setzero_si512();
        const __m512i v_ahi = _mm512_set1_epi64((long long)a_hi);
        if (pf_gather) {
            for (; j + 8u <= cr_cnt; j += 8u) {
                if (j + 16u <= cr_cnt) {
                    __builtin_prefetch(&root_pages_flat[cr_rk[j + 8u]], 0, 1);
                    __builtin_prefetch(&root_pages_flat[cr_rk[j + 9u]], 0, 1);
                    __builtin_prefetch(&root_pages_flat[cr_rk[j + 10u]], 0, 1);
                    __builtin_prefetch(&root_pages_flat[cr_rk[j + 11u]], 0, 1);
                    __builtin_prefetch(&root_pages_flat[cr_rk[j + 12u]], 0, 1);
                    __builtin_prefetch(&root_pages_flat[cr_rk[j + 13u]], 0, 1);
                    __builtin_prefetch(&root_pages_flat[cr_rk[j + 14u]], 0, 1);
                    __builtin_prefetch(&root_pages_flat[cr_rk[j + 15u]], 0, 1);
                }
                __m256i v_idx = _mm256_loadu_si256((const __m256i *)&cr_rk[j]);
                __m512i v_val = _mm512_i32gather_epi64(v_idx, (const long long *)root_pages_flat, 8);
                __m512i v_k = _mm512_or_si512(v_ahi, _mm512_cvtepu32_epi64(v_idx));
                v_rx = _mm512_xor_si512(v_rx, _mm512_xor_si512(mix64_vec8(v_k), v_val));
            }
        } else {
            for (; j + 8u <= cr_cnt; j += 8u) {
                __m256i v_idx = _mm256_loadu_si256((const __m256i *)&cr_rk[j]);
                __m512i v_val = _mm512_i32gather_epi64(v_idx, (const long long *)root_pages_flat, 8);
                __m512i v_k = _mm512_or_si512(v_ahi, _mm512_cvtepu32_epi64(v_idx));
                v_rx = _mm512_xor_si512(v_rx, _mm512_xor_si512(mix64_vec8(v_k), v_val));
            }
        }
        rx ^= hxor_m512i(v_rx);
    }
#else
    (void)pf_gather;
#endif
    for (; j < cr_cnt; j++) {
        uint32_t rk = cr_rk[j];
        rx ^= mix64(a_hi | rk) ^ root_pages_flat[rk];
    }
    return rx;
}"""
    assert old_eval in c, "old_eval not found"
    c = c.replace(old_eval, new_eval, 1)

    old_call = "read_xor ^= eval_clean_reads_vec8_v72(w->root_pages_flat, cr_rk, cr_cnt, a_hi);"
    new_call = "read_xor ^= eval_clean_reads_vec8_v72(w->root_pages_flat, cr_rk, cr_cnt, a_hi, (int)(sh->cfg.split_pf_gather != 0u));"
    assert c.count(old_call) == 2, f"expected 2 eval_clean_reads_vec8_v72 calls, got {c.count(old_call)}"
    c = c.replace(old_call, new_call)

    old_p0_split = """        const int do_split = (use_union && is_sec64 && sh->cfg.rw_batch_split != 0u) ? 1 : 0;
        const int do_ro_pf = (0 && !do_split && use_union &&"""
    new_p0_split = """        const int do_split = (use_union && is_sec64 && sh->cfg.rw_batch_split == 1u) ? 1 : 0;
        const int do_ro_pf = (0 && !do_split && use_union &&"""
    assert old_p0_split in c, "old_p0_split not found"
    c = c.replace(old_p0_split, new_p0_split, 1)

    old_p1_split = """        const int do_split = (use_union && is_sec64 && sh->cfg.rw_batch_split != 0u) ? 1 : 0;
        const int do_ro_pf = (1 && !do_split && use_union &&"""
    new_p1_split = """        const int p0_zero_promo = (atomic_load_explicit(&sh->p0_promoted_sum, memory_order_relaxed) == 0ULL) ? 1 : 0;
        const int do_split = (use_union && is_sec64 &&
                              ((sh->cfg.rw_batch_split == 1u) ||
                               (sh->cfg.rw_batch_split == 2u && p0_zero_promo && sh->workers >= 2u))) ? 1 : 0;
        const int do_ro_pf = (1 && !do_split && use_union &&"""
    assert old_p1_split in c, "old_p1_split not found"
    c = c.replace(old_p1_split, new_p1_split, 1)

    with open(src_c, "w", encoding="utf-8") as f:
        f.write(c)


if __name__ == "__main__":
    ensure_v72_sources(force=True)
    print("BUILD_V72_OK")
