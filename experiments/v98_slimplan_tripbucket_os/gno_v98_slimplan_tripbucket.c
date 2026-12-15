#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
/* Modularized translation unit: SCC kernels & cache/arena/OCC in local .inc files */
#include "gno_v98_scc_kernels.inc"
#include "gno_v98_cache_arena.inc"

/* =========================================================================
 * Scalar & Full AVX-512DQ Vectorized Wave Execution Helpers (v9.7)
 * ========================================================================= */
static void exec_unfused_segment_soa(
    const GnoV98Instr *instrs, uint32_t start, uint32_t count,
    uint64_t *sub_S, uint32_t sub_W, const uint64_t *mem, uint32_t mem_mask,
    TxLog *tx_logs, const uint32_t *idx_map, int use_vec_unfused, int use_full_avx512_unfused
) {
    (void)use_vec_unfused;
    (void)use_full_avx512_unfused;
    for (uint32_t k = 0u; k < count; k++) {
        const GnoV98Instr *ins = &instrs[start + k];
        uint32_t dst = ins->dst, src = ins->src;
        uint64_t imm = ins->imm;
        if (ins->op == GNO_V98_OP_LOAD_IND) {
            if (src < GNO_V98_DIM) {
                const uint64_t *ar = sub_S + (size_t)src * sub_W;
                uint64_t *d = (dst < GNO_V98_CONST_LANE) ? (sub_S + (size_t)dst * sub_W) : NULL;
                for (uint32_t i = 0u; i < sub_W; i++) {
                    uint64_t val = tx_read_word(&tx_logs[idx_map ? idx_map[i] : i], mem, (uint32_t)((ar[i] + imm) & (uint64_t)mem_mask));
                    if (d) d[i] = val;
                }
            }
            continue;
        }
        if (ins->op >= GNO_V98_OP_STORE_IND && ins->op <= GNO_V98_OP_ATOMIC_XOR_IND) {
            if (dst < GNO_V98_DIM && src < GNO_V98_DIM) {
                const uint64_t *ar = sub_S + (size_t)dst * sub_W, *vr = sub_S + (size_t)src * sub_W;
                uint8_t ok = (ins->op == GNO_V98_OP_STORE_IND) ? TX_OP_STORE : (ins->op == GNO_V98_OP_ATOMIC_ADD_IND ? TX_OP_ATOMIC_ADD : TX_OP_ATOMIC_XOR);
                for (uint32_t i = 0u; i < sub_W; i++) {
                    tx_append_op(&tx_logs[idx_map ? idx_map[i] : i], ok, (uint32_t)((ar[i] + imm) & (uint64_t)mem_mask), vr[i]);
                }
            }
            continue;
        }
        if (dst >= GNO_V98_CONST_LANE) continue;
        uint64_t *d = sub_S + (size_t)dst * sub_W;
        const uint64_t *s = (src < GNO_V98_DIM) ? (sub_S + (size_t)src * sub_W) : NULL;
        uint32_t i = 0u;
        switch (ins->op) {
            case GNO_V98_OP_MOV:
                if (s && d != s) memcpy(d, s, (size_t)sub_W * sizeof(uint64_t));
                break;
            case GNO_V98_OP_ADD:
                if (s) {
#if GNO_V98_HAS_AVX512
                    if (use_vec_unfused) {
                        for (; i + 8u <= sub_W; i += 8u) {
                            __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                            __m512i vs = _mm512_loadu_si512((const void *)(s + i));
                            _mm512_storeu_si512((void *)(d + i), _mm512_add_epi64(vd, vs));
                        }
                    }
#endif
                    for (; i < sub_W; i++) d[i] += s[i];
                }
                break;
            case GNO_V98_OP_SUB:
                if (s) {
#if GNO_V98_HAS_AVX512
                    if (use_vec_unfused) {
                        for (; i + 8u <= sub_W; i += 8u) {
                            __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                            __m512i vs = _mm512_loadu_si512((const void *)(s + i));
                            _mm512_storeu_si512((void *)(d + i), _mm512_sub_epi64(vd, vs));
                        }
                    }
#endif
                    for (; i < sub_W; i++) d[i] -= s[i];
                }
                break;
            case GNO_V98_OP_ADDI:
#if GNO_V98_HAS_AVX512
                if (use_vec_unfused) {
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; i + 8u <= sub_W; i += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                        _mm512_storeu_si512((void *)(d + i), _mm512_add_epi64(vd, vi));
                    }
                }
#endif
                for (; i < sub_W; i++) d[i] += imm;
                break;
            case GNO_V98_OP_MULI:
#if GNO_V98_HAS_AVX512
                if (use_vec_unfused) {
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; i + 8u <= sub_W; i += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                        _mm512_storeu_si512((void *)(d + i), _mm512_mullo_epi64(vd, vi));
                    }
                }
#endif
                for (; i < sub_W; i++) d[i] *= imm;
                break;
            case GNO_V98_OP_MAC:
                if (s) vec_fmadd_u64(d, s, imm, sub_W);
                break;
            case GNO_V98_OP_SWAP:
                if (src < GNO_V98_CONST_LANE && src != dst) {
                    uint64_t *sr = sub_S + (size_t)src * sub_W;
#if GNO_V98_HAS_AVX512
                    if (use_full_avx512_unfused) {
                        for (; i + 8u <= sub_W; i += 8u) {
                            __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                            __m512i vs = _mm512_loadu_si512((const void *)(sr + i));
                            _mm512_storeu_si512((void *)(d + i), vs);
                            _mm512_storeu_si512((void *)(sr + i), vd);
                        }
                    }
#endif
                    for (; i < sub_W; i++) { uint64_t t = d[i]; d[i] = sr[i]; sr[i] = t; }
                }
                break;
            case GNO_V98_OP_LOADI:
#if GNO_V98_HAS_AVX512
                if (use_vec_unfused) {
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; i + 8u <= sub_W; i += 8u) {
                        _mm512_storeu_si512((void *)(d + i), vi);
                    }
                }
#endif
                for (; i < sub_W; i++) d[i] = imm;
                break;
            case GNO_V98_OP_XOR:
                if (s) {
#if GNO_V98_HAS_AVX512
                    if (use_vec_unfused) {
                        for (; i + 8u <= sub_W; i += 8u) {
                            __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                            __m512i vs = _mm512_loadu_si512((const void *)(s + i));
                            _mm512_storeu_si512((void *)(d + i), _mm512_xor_si512(vd, vs));
                        }
                    }
#endif
                    for (; i < sub_W; i++) d[i] ^= s[i];
                }
                break;
            case GNO_V98_OP_XORI:
#if GNO_V98_HAS_AVX512
                if (use_vec_unfused) {
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; i + 8u <= sub_W; i += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                        _mm512_storeu_si512((void *)(d + i), _mm512_xor_si512(vd, vi));
                    }
                }
#endif
                for (; i < sub_W; i++) d[i] ^= imm;
                break;
            case GNO_V98_OP_AND:
                if (s) {
#if GNO_V98_HAS_AVX512
                    if (use_vec_unfused) {
                        for (; i + 8u <= sub_W; i += 8u) {
                            __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                            __m512i vs = _mm512_loadu_si512((const void *)(s + i));
                            _mm512_storeu_si512((void *)(d + i), _mm512_and_si512(vd, vs));
                        }
                    }
#endif
                    for (; i < sub_W; i++) d[i] &= s[i];
                }
                break;
            case GNO_V98_OP_ANDI:
#if GNO_V98_HAS_AVX512
                if (use_vec_unfused) {
                    __m512i vi = _mm512_set1_epi64((long long)imm);
                    for (; i + 8u <= sub_W; i += 8u) {
                        __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                        _mm512_storeu_si512((void *)(d + i), _mm512_and_si512(vd, vi));
                    }
                }
#endif
                for (; i < sub_W; i++) d[i] &= imm;
                break;
            case GNO_V98_OP_OR:
                if (s) {
#if GNO_V98_HAS_AVX512
                    if (use_vec_unfused) {
                        for (; i + 8u <= sub_W; i += 8u) {
                            __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                            __m512i vs = _mm512_loadu_si512((const void *)(s + i));
                            _mm512_storeu_si512((void *)(d + i), _mm512_or_si512(vd, vs));
                        }
                    }
#endif
                    for (; i < sub_W; i++) d[i] |= s[i];
                }
                break;
            case GNO_V98_OP_SHLI:
                {
                    uint32_t sh = (uint32_t)(imm & 63ULL);
#if GNO_V98_HAS_AVX512
                    if (use_full_avx512_unfused) {
                        __m128i vsh = _mm_cvtsi32_si128((int)sh);
                        for (; i + 8u <= sub_W; i += 8u) {
                            __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                            _mm512_storeu_si512((void *)(d + i), _mm512_sll_epi64(vd, vsh));
                        }
                    }
#endif
                    for (; i < sub_W; i++) d[i] <<= sh;
                }
                break;
            case GNO_V98_OP_SHRI:
                {
                    uint32_t sh = (uint32_t)(imm & 63ULL);
#if GNO_V98_HAS_AVX512
                    if (use_full_avx512_unfused) {
                        __m128i vsh = _mm_cvtsi32_si128((int)sh);
                        for (; i + 8u <= sub_W; i += 8u) {
                            __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                            _mm512_storeu_si512((void *)(d + i), _mm512_srl_epi64(vd, vsh));
                        }
                    }
#endif
                    for (; i < sub_W; i++) d[i] >>= sh;
                }
                break;
            case GNO_V98_OP_CMOV_LT:
                if (s) {
#if GNO_V98_HAS_AVX512
                    if (use_full_avx512_unfused) {
                        for (; i + 8u <= sub_W; i += 8u) {
                            __m512i vd = _mm512_loadu_si512((const void *)(d + i));
                            __m512i vs = _mm512_loadu_si512((const void *)(s + i));
                            _mm512_storeu_si512((void *)(d + i), _mm512_max_epu64(vd, vs));
                        }
                    }
#endif
                    for (; i < sub_W; i++) if (d[i] < s[i]) d[i] = s[i];
                }
                break;
            default: break;
        }
    }
}

static void exec_compiled_block_on_subbatch(
    const GnoV98Instr *instrs, const CompiledBlock *cb,
    uint64_t *sub_S, uint64_t *sub_tmp, uint32_t sub_W,
    const uint64_t *mem, uint32_t mem_mask, TxLog *tx_logs, const uint32_t *idx_map,
    int use_vec_unfused, int use_full_avx512_unfused,
    int use_inplace_1scc, int use_inplace_2scc, int use_reg4scc,
    uint32_t *scc_fused,
    uint64_t *scc_inplace_1reg_ops, uint64_t *scc_inplace_1reg_fused_ops,
    uint64_t *scc_inplace_2reg_ops, uint64_t *scc_inplace_3reg_ops,
    uint64_t *scc_inplace_4reg_ops, uint64_t *scc_tmp_copyback_saved
) {
    for (uint32_t s = 0u; s < cb->n_segs; s++) {
        const CompiledSeg *seg = &cb->segs[s];
        if (seg->is_fused && seg->has_scc && seg->scc) {
            apply_scc_contiguous(
                seg->scc, sub_S, sub_tmp, sub_W,
                use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                scc_inplace_1reg_ops, scc_inplace_1reg_fused_ops,
                scc_inplace_2reg_ops, scc_inplace_3reg_ops,
                scc_inplace_4reg_ops, scc_tmp_copyback_saved
            );
            (*scc_fused)++;
        } else {
            exec_unfused_segment_soa(
                instrs, seg->start, seg->count, sub_S, sub_W, mem, mem_mask, tx_logs, idx_map,
                use_vec_unfused, use_full_avx512_unfused
            );
        }
    }
}

static void run_cfg_on_wave_tensor(
    const GnoV98Instr *instrs, const GnoV98BlockDesc *blocks, uint32_t n_blocks, CompiledBlock *cblocks,
    uint64_t *Sw, uint64_t *Sw_tmp, uint32_t *pc_w, uint32_t *steps_w, TxLog *tx_w, uint32_t W,
    const uint64_t *mem, uint32_t mem_mask, uint32_t max_steps, const GnoV98Policy *pol,
    int use_wcc_cycle_pow, int stop_at_mem_block, int use_vec_unfused, int use_full_avx512_unfused,
    int use_inplace_1scc, int use_inplace_2scc, int use_reg4scc,
    int use_lazy_cycle_scc, int use_direct_pow, int use_trip_bucket, WaveArena *ws,
    GnoV98StreamResult *out
) {
    for (uint32_t i = 0u; i < W; i++) Sw[(size_t)GNO_V98_CONST_LANE * W + i] = 1ULL;
    for (;;) {
        uint32_t counts[GNO_V98_MAX_BLOCKS], offsets[GNO_V98_MAX_BLOCKS], cur_pos[GNO_V98_MAX_BLOCKS];
        memset(counts, 0, sizeof(uint32_t) * n_blocks);
        uint32_t active_total = 0u;
        for (uint32_t i = 0u; i < W; i++) {
            uint32_t p = pc_w[i];
            if (p < n_blocks && steps_w[i] < max_steps && !(stop_at_mem_block && cblocks[p].has_mem_op)) {
                counts[p]++; active_total++;
            }
        }
        if (active_total == 0u) break;
        uint32_t pos = 0u;
        for (uint32_t k = 0u; k < n_blocks; k++) { offsets[k] = pos; cur_pos[k] = pos; pos += counts[k]; }
        for (uint32_t i = 0u; i < W; i++) {
            uint32_t p = pc_w[i];
            if (p < n_blocks && steps_w[i] < max_steps && !(stop_at_mem_block && cblocks[p].has_mem_op)) {
                ws->sorted_idx[cur_pos[p]++] = i;
            }
        }
        for (uint32_t k = 0u; k < n_blocks; k++) {
            uint32_t sub_W = counts[k];
            if (sub_W == 0u) continue;
            const uint32_t *bidx = ws->sorted_idx + offsets[k];
            const GnoV98BlockDesc *blk = &blocks[k];
            CompiledBlock *cb = &cblocks[k];

            if (cb->is_cycle_entry && cb->M_cycle) {
                uint32_t m = cb->cycle_len, creg = cb->cycle_cond_reg;
                uint32_t min_t = UINT32_MAX, max_t = 0u;
                for (uint32_t i = 0u; i < sub_W; i++) {
                    uint32_t b = bidx[i], max_full = (max_steps - steps_w[b]) / m;
                    uint64_t cval = Sw[(size_t)creg * W + b], want = (cval <= 1ULL) ? 1ULL : cval;
                    uint32_t t = (want > (uint64_t)max_full) ? max_full : (uint32_t)want;
                    if (t > 65535u) t = 65535u;
                    ws->trip_w[i] = t;
                    if (t < min_t) min_t = t;
                    if (t > max_t) max_t = t;
                }
                if (max_t >= pol->min_t_for_dyadic) {
                    uint32_t bits = 0u;
                    while ((1u << bits) <= max_t && bits < GNO_V98_MAX_POWERS) bits++;
                    uint32_t used_bit_mask = 0u;
                    for (uint32_t i = 0u; i < sub_W; i++) used_bit_mask |= ws->trip_w[i];

                    int try_direct = (use_direct_pow && min_t == max_t && min_t > 0u &&
                                      popcnt32(min_t) >= 2u && sub_W >= pol->direct_pow_min_w);

                    /* Innovation B (v9.8): Pre-scan heterogeneous composite trip buckets */
                    uint32_t bkt_t[GNO_V98_MAX_DIRECT_POW];
                    uint32_t bkt_cnt[GNO_V98_MAX_DIRECT_POW];
                    uint32_t n_bkt = 0u;
                    int bkt_overflow = 0;
                    int has_qual_bkt = 0;
                    uint32_t common_and_all = 0xFFFFFFFFu;
                    uint32_t nz_lanes = 0u;
                    if (use_trip_bucket && !try_direct) {
                        for (uint32_t i = 0u; i < sub_W; i++) {
                            uint32_t ti = ws->trip_w[i];
                            if (ti == 0u) continue;
                            nz_lanes++;
                            common_and_all &= ti;
                            if (bkt_overflow || popcnt32(ti) < 2u) continue;
                            uint32_t found = GNO_V98_MAX_DIRECT_POW;
                            for (uint32_t bk = 0u; bk < n_bkt; bk++) {
                                if (bkt_t[bk] == ti) { found = bk; break; }
                            }
                            if (found < GNO_V98_MAX_DIRECT_POW) {
                                bkt_cnt[found]++;
                            } else if (n_bkt < GNO_V98_MAX_DIRECT_POW) {
                                bkt_t[n_bkt] = ti;
                                bkt_cnt[n_bkt] = 1u;
                                n_bkt++;
                            } else {
                                bkt_overflow = 1;
                            }
                        }
                        if (!bkt_overflow) {
                            for (uint32_t bk = 0u; bk < n_bkt; bk++) {
                                if (bkt_cnt[bk] >= pol->trip_bucket_min_w) { has_qual_bkt = 1; break; }
                            }
                        }
                    }
                    int try_common_prefix = (use_trip_bucket && !try_direct && !has_qual_bkt &&
                                             nz_lanes >= pol->direct_pow_min_w && popcnt32(common_and_all) >= 2u);
                    uint32_t init_mask = (try_direct || has_qual_bkt) ? 0u : (try_common_prefix ? (used_bit_mask ^ common_and_all) : used_bit_mask);
                    int powers_just_built = ensure_cycle_powers(
                        cb, bits, init_mask, use_wcc_cycle_pow, use_lazy_cycle_scc, (use_direct_pow || use_trip_bucket),
                        &out->cycle_power_macs_monolithic, &out->cycle_power_macs_wcc,
                        &out->cycle_scc_bits_built, &out->cycle_pow_incremental_exts
                    );
                    if (cb->powers_ready) {
                        int did_direct = 0;
                        if (try_direct) {
                            const SccPlan98 *dplan = get_or_build_direct_pow_scc(
                                cb, min_t, &out->direct_pow_compiles, &out->direct_pow_hits
                            );
                            if (dplan) {
                                if (sub_W == W) {
                                    apply_scc_contiguous(
                                        dplan, Sw, Sw_tmp, W,
                                        use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                                        &out->scc_inplace_1reg_ops, &out->scc_inplace_1reg_fused_ops,
                                        &out->scc_inplace_2reg_ops, &out->scc_inplace_3reg_ops,
                                        &out->scc_inplace_4reg_ops, &out->scc_tmp_copyback_saved
                                    );
                                    out->total_scc_fused++;
                                } else if (dplan->gather_amp_milli <= pol->max_gather_amp_milli) {
                                    apply_scc_indexed_fused(dplan, Sw, W, bidx, sub_W);
                                    out->total_scc_fused++;
                                } else {
                                    apply_scc_staged(
                                        dplan, Sw, W, bidx, sub_W, ws->sub_S, ws->sub_tmp,
                                        use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                                        &out->scc_inplace_1reg_ops, &out->scc_inplace_1reg_fused_ops,
                                        &out->scc_inplace_2reg_ops, &out->scc_inplace_3reg_ops,
                                        &out->scc_inplace_4reg_ops, &out->scc_tmp_copyback_saved
                                    );
                                    out->total_scc_staged++;
                                }
                                out->direct_pow_passes_saved += (popcnt32(min_t) - 1u);
                                did_direct = 1;
                            }
                        }

                        if (!did_direct) {
                            memset(ws->lane_done, 0, (size_t)sub_W * sizeof(uint8_t));
                            uint32_t done_cnt = 0u;
                            if (has_qual_bkt) {
                                for (uint32_t bk = 0u; bk < n_bkt; bk++) {
                                    if (bkt_cnt[bk] < pol->trip_bucket_min_w) continue;
                                    uint32_t tk = bkt_t[bk];
                                    const SccPlan98 *dplan = get_or_build_direct_pow_scc(
                                        cb, tk, &out->direct_pow_compiles, &out->direct_pow_hits
                                    );
                                    if (!dplan) continue;
                                    uint32_t act_W = 0u;
                                    for (uint32_t i = 0u; i < sub_W; i++) {
                                        if (!ws->lane_done[i] && ws->trip_w[i] == tk) {
                                            ws->act_idx[act_W++] = bidx[i];
                                            ws->lane_done[i] = 1u;
                                        }
                                    }
                                    if (act_W == 0u) continue;
                                    done_cnt += act_W;
                                    if (act_W == W) {
                                        apply_scc_contiguous(
                                            dplan, Sw, Sw_tmp, W,
                                            use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                                            &out->scc_inplace_1reg_ops, &out->scc_inplace_1reg_fused_ops,
                                            &out->scc_inplace_2reg_ops, &out->scc_inplace_3reg_ops,
                                            &out->scc_inplace_4reg_ops, &out->scc_tmp_copyback_saved
                                        );
                                        out->total_scc_fused++;
                                    } else if (dplan->gather_amp_milli <= pol->max_gather_amp_milli) {
                                        apply_scc_indexed_fused(dplan, Sw, W, ws->act_idx, act_W);
                                        out->total_scc_fused++;
                                    } else {
                                        apply_scc_staged(
                                            dplan, Sw, W, ws->act_idx, act_W, ws->sub_S, ws->sub_tmp,
                                            use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                                            &out->scc_inplace_1reg_ops, &out->scc_inplace_1reg_fused_ops,
                                            &out->scc_inplace_2reg_ops, &out->scc_inplace_3reg_ops,
                                            &out->scc_inplace_4reg_ops, &out->scc_tmp_copyback_saved
                                        );
                                        out->total_scc_staged++;
                                    }
                                    out->trip_bucket_dispatches++;
                                    out->trip_bucket_passes_saved += (popcnt32(tk) - 1u);
                                }
                            }

                            if (done_cnt < sub_W) {
                                uint32_t rem_or_mask = 0u, rem_and_mask = 0xFFFFFFFFu, rem_nz = 0u;
                                for (uint32_t i = 0u; i < sub_W; i++) {
                                    if (ws->lane_done[i]) continue;
                                    uint32_t ti = ws->trip_w[i];
                                    if (ti == 0u) continue;
                                    rem_or_mask  |= ti;
                                    rem_and_mask &= ti;
                                    rem_nz++;
                                }
                                uint32_t collapsed_common = 0u;
                                if (use_trip_bucket && rem_nz >= pol->direct_pow_min_w && popcnt32(rem_and_mask) >= 2u) {
                                    const SccPlan98 *cplan = get_or_build_direct_pow_scc(
                                        cb, rem_and_mask, &out->direct_pow_compiles, &out->direct_pow_hits
                                    );
                                    if (cplan) {
                                        uint32_t act_W = 0u;
                                        for (uint32_t i = 0u; i < sub_W; i++) {
                                            if (!ws->lane_done[i] && ws->trip_w[i] > 0u) ws->act_idx[act_W++] = bidx[i];
                                        }
                                        if (act_W == W) {
                                            apply_scc_contiguous(
                                                cplan, Sw, Sw_tmp, W,
                                                use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                                                &out->scc_inplace_1reg_ops, &out->scc_inplace_1reg_fused_ops,
                                                &out->scc_inplace_2reg_ops, &out->scc_inplace_3reg_ops,
                                                &out->scc_inplace_4reg_ops, &out->scc_tmp_copyback_saved
                                            );
                                            out->total_scc_fused++;
                                        } else if (cplan->gather_amp_milli <= pol->max_gather_amp_milli) {
                                            apply_scc_indexed_fused(cplan, Sw, W, ws->act_idx, act_W);
                                            out->total_scc_fused++;
                                        } else {
                                            apply_scc_staged(
                                                cplan, Sw, W, ws->act_idx, act_W, ws->sub_S, ws->sub_tmp,
                                                use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                                                &out->scc_inplace_1reg_ops, &out->scc_inplace_1reg_fused_ops,
                                                &out->scc_inplace_2reg_ops, &out->scc_inplace_3reg_ops,
                                                &out->scc_inplace_4reg_ops, &out->scc_tmp_copyback_saved
                                            );
                                            out->total_scc_staged++;
                                        }
                                        collapsed_common = rem_and_mask;
                                        out->common_prefix_collapses++;
                                        out->direct_pow_passes_saved += (popcnt32(rem_and_mask) - 1u);
                                    }
                                }

                                uint32_t eff_or_mask = rem_or_mask ^ collapsed_common;
                                uint32_t avail_bits = (bits <= cb->powers_bits) ? bits : cb->powers_bits;
                                for (uint32_t bit = 0u; bit < avail_bits; bit++) {
                                    uint32_t mask = 1u << bit;
                                    if (!(eff_or_mask & mask)) continue;
                                    if (!(cb->scc_built_mask & mask)) {
                                        if (materialize_lazy_cycle_scc_bit(cb, bit, &out->cycle_scc_bits_built) != 0) continue;
                                    }
                                    uint32_t act_W = 0u;
                                    for (uint32_t i = 0u; i < sub_W; i++) {
                                        if (!ws->lane_done[i] && (ws->trip_w[i] & mask)) ws->act_idx[act_W++] = bidx[i];
                                    }
                                    if (act_W == 0u) continue;
                                    const SccPlan98 *plan = &cb->P_scc[bit];
                                    if (act_W == W) {
                                        apply_scc_contiguous(
                                            plan, Sw, Sw_tmp, W,
                                            use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                                            &out->scc_inplace_1reg_ops, &out->scc_inplace_1reg_fused_ops,
                                            &out->scc_inplace_2reg_ops, &out->scc_inplace_3reg_ops,
                                            &out->scc_inplace_4reg_ops, &out->scc_tmp_copyback_saved
                                        );
                                        out->total_scc_fused++;
                                    } else if (plan->gather_amp_milli <= pol->max_gather_amp_milli) {
                                        apply_scc_indexed_fused(plan, Sw, W, ws->act_idx, act_W);
                                        out->total_scc_fused++;
                                    } else {
                                        apply_scc_staged(
                                            plan, Sw, W, ws->act_idx, act_W, ws->sub_S, ws->sub_tmp,
                                            use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                                            &out->scc_inplace_1reg_ops, &out->scc_inplace_1reg_fused_ops,
                                            &out->scc_inplace_2reg_ops, &out->scc_inplace_3reg_ops,
                                            &out->scc_inplace_4reg_ops, &out->scc_tmp_copyback_saved
                                        );
                                        out->total_scc_staged++;
                                    }
                                }
                            }
                        }

                        if (use_lazy_cycle_scc && powers_just_built) {
                            uint32_t skipped = 0u;
                            for (uint32_t b = 0u; b < cb->powers_bits; b++) {
                                if (!(cb->scc_built_mask & (1u << b))) skipped++;
                            }
                            out->cycle_scc_bits_skipped += skipped;
                        }

                        uint32_t partial_W = 0u;
                        for (uint32_t i = 0u; i < sub_W; i++) {
                            uint32_t b = bidx[i], t = ws->trip_w[i];
                            if (t == 0u) { ws->act_idx[partial_W++] = b; continue; }
                            out->total_instr_execs += (uint64_t)t * cb->cycle_instr_sum;
                            steps_w[b] += t * m;
                            uint64_t cval = Sw[(size_t)creg * W + b];
                            if (cval <= (uint64_t)t) { Sw[(size_t)creg * W + b] = 0ULL; pc_w[b] = cb->cycle_exit_pc; }
                            else                     { Sw[(size_t)creg * W + b] = cval - (uint64_t)t; pc_w[b] = k; }
                        }
                        if (partial_W == 0u) continue;
                        sub_W = partial_W; bidx = ws->act_idx;
                    }
                }
            }

            if (sub_W < W && cb->n_segs == 1u && cb->segs[0].is_fused && cb->segs[0].has_scc && cb->segs[0].scc) {
                const SccPlan98 *plan = cb->segs[0].scc;
                if (plan->gather_amp_milli <= pol->max_gather_amp_milli) {
                    apply_scc_indexed_fused(plan, Sw, W, bidx, sub_W);
                    out->total_scc_fused++;
                } else {
                    apply_scc_staged(
                        plan, Sw, W, bidx, sub_W, ws->sub_S, ws->sub_tmp,
                        use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                        &out->scc_inplace_1reg_ops, &out->scc_inplace_1reg_fused_ops,
                        &out->scc_inplace_2reg_ops, &out->scc_inplace_3reg_ops,
                        &out->scc_inplace_4reg_ops, &out->scc_tmp_copyback_saved
                    );
                    out->total_scc_staged++;
                }
            } else if (sub_W == W) {
                exec_compiled_block_on_subbatch(
                    instrs, cb, Sw, Sw_tmp, W, mem, mem_mask, tx_w, NULL,
                    use_vec_unfused, use_full_avx512_unfused,
                    use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                    &out->total_scc_fused,
                    &out->scc_inplace_1reg_ops, &out->scc_inplace_1reg_fused_ops,
                    &out->scc_inplace_2reg_ops, &out->scc_inplace_3reg_ops,
                    &out->scc_inplace_4reg_ops, &out->scc_tmp_copyback_saved
                );
            } else {
                uint64_t live = (cb->read_mask | cb->dirty_mask) & ~(1ULL << GNO_V98_CONST_LANE);
                uint64_t lm = live;
                while (lm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(lm); lm &= lm - 1ULL;
                    for (uint32_t i = 0u; i < sub_W; i++) ws->sub_S[(size_t)r * sub_W + i] = Sw[(size_t)r * W + bidx[i]];
                }
                for (uint32_t i = 0u; i < sub_W; i++) ws->sub_S[(size_t)GNO_V98_CONST_LANE * sub_W + i] = 1ULL;
                exec_compiled_block_on_subbatch(
                    instrs, cb, ws->sub_S, ws->sub_tmp, sub_W, mem, mem_mask, tx_w, bidx,
                    use_vec_unfused, use_full_avx512_unfused,
                    use_inplace_1scc, use_inplace_2scc, use_reg4scc,
                    &out->total_scc_fused,
                    &out->scc_inplace_1reg_ops, &out->scc_inplace_1reg_fused_ops,
                    &out->scc_inplace_2reg_ops, &out->scc_inplace_3reg_ops,
                    &out->scc_inplace_4reg_ops, &out->scc_tmp_copyback_saved
                );
                uint64_t dm = cb->dirty_mask & ~(1ULL << GNO_V98_CONST_LANE);
                while (dm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(dm); dm &= dm - 1ULL;
                    for (uint32_t i = 0u; i < sub_W; i++) Sw[(size_t)r * W + bidx[i]] = ws->sub_S[(size_t)r * sub_W + i];
                }
            }
            out->total_instr_execs += (uint64_t)sub_W * blk->n_instr;

            uint32_t cr = blk->cond_reg < GNO_V98_DIM ? blk->cond_reg : 0u;
            uint64_t *cr_row = Sw + (size_t)cr * W;
            for (uint32_t i = 0u; i < sub_W; i++) {
                uint32_t b = bidx[i];
                steps_w[b]++;
                switch (blk->term_kind) {
                    case GNO_V98_TERM_HALT:       pc_w[b] = GNO_V98_HALT_PC; break;
                    case GNO_V98_TERM_JUMP:       pc_w[b] = blk->target_true; break;
                    case GNO_V98_TERM_BRANCH_BIT: pc_w[b] = ((cr_row[b] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false; break;
                    case GNO_V98_TERM_BRANCH_LT:  pc_w[b] = (cr_row[b] < blk->cond_imm) ? blk->target_true : blk->target_false; break;
                    case GNO_V98_TERM_LOOP_DEC:
                        if (cr_row[b] > 1ULL) { cr_row[b] -= 1ULL; pc_w[b] = blk->target_true; }
                        else                  { cr_row[b] = 0ULL;  pc_w[b] = blk->target_false; }
                        break;
                    default: pc_w[b] = GNO_V98_HALT_PC; break;
                }
            }
        }
    }
}

/* =========================================================================
 * Main Entry Point: Multi-Program Reg4SCC + DirectPow OS Runtime (v9.7)
 * ========================================================================= */
int gno_v98_run_os_stream(
    const GnoV98Instr *all_instrs,
    uint32_t n_all_instrs,
    const GnoV98BlockDesc *all_blocks,
    uint32_t n_all_blocks,
    const GnoV98ProgramDesc *programs,
    uint32_t n_programs,
    const GnoV98DispatchCmd *cmds,
    uint32_t n_cmds,
    const uint32_t *stream_init_pc,
    const uint32_t *stream_init_lc,
    uint32_t mem_words,
    uint32_t mem_seed,
    uint32_t mode,
    const GnoV98Policy *policy,
    GnoV98StreamResult *out
) {
    if (!all_instrs || !all_blocks || !programs || !cmds || !stream_init_pc || !out || n_programs == 0u || n_cmds == 0u) return -1;
    if (mem_words == 0u || (mem_words & (mem_words - 1u)) != 0u) return -2;
    (void)n_all_instrs; (void)n_all_blocks;

    GnoV98Policy pol;
    if (policy) {
        pol = *policy;
    } else {
        pol.density_thresh_permille      = 350u;
        pol.min_blk_instr_for_fuse       = 8u;
        pol.min_t_for_dyadic             = 2u;
        pol.init_window                  = 128u;
        pol.min_window                   = 16u;
        pol.headroom_permille            = 1500u;
        pol.grow_permille                = 2000u;
        pol.serial_fallback_thresh       = 12u;
        pol.enable_prefix_hoist          = 1u;
        pol.indep_init_window            = 256u;
        pol.indep_shrink_permille        = 400u;
        pol.enable_blind_fastpath        = 1u;
        pol.max_gather_amp_milli         = 2500u;
        pol.l1_cap                       = 4u;
        pol.l2_cap                       = 16u;
        pol.promote_hits                 = 2u;
        pol.cold_scc_batch_thresh        = 512u;
        pol.init_window_permille         = 500u;
        pol.indep_window_permille        = 1000u;
        pol.cold_scc_bk_thresh           = 2048u;
        pol.cold_scc_min_b               = 64u;
        pol.wcc_cost_budget_milli        = 2000u;
        pol.enable_sticky_tier1_hotpatch = 1u;
        pol.wcc_min_depth_milli          = 4000u;
        pol.sticky_min_prev_hits         = 2u;
        pol.churn_epoch_thresh           = 2u;
        pol.churn_cool_hits              = 8u;
        pol.direct_pow_min_w             = 32u;
        pol.enable_zerocopy_blind        = 1u;
        pol.trip_bucket_min_w            = 16u;
        pol.enable_occ_narrow_mask       = 1u;
    }
    if (pol.min_window == 0u) pol.min_window = 8u;
    if (pol.init_window < pol.min_window) pol.init_window = pol.min_window;
    if (pol.indep_init_window < pol.min_window) pol.indep_init_window = pol.min_window;
    if (pol.headroom_permille < 1000u) pol.headroom_permille = 1000u;
    if (pol.grow_permille < 1000u) pol.grow_permille = 1000u;
    if (pol.min_t_for_dyadic < 2u) pol.min_t_for_dyadic = 2u;
    if (pol.init_window_permille == 0u) pol.init_window_permille = 500u;
    if (pol.indep_window_permille == 0u) pol.indep_window_permille = 1000u;
    if (pol.wcc_cost_budget_milli == 0u) pol.wcc_cost_budget_milli = 2000u;
    if (pol.churn_epoch_thresh == 0u) pol.churn_epoch_thresh = 2u;
    if (pol.churn_cool_hits == 0u) pol.churn_cool_hits = 8u;
    if (pol.direct_pow_min_w == 0u) pol.direct_pow_min_w = 16u;
    if (pol.trip_bucket_min_w == 0u) pol.trip_bucket_min_w = 16u;

    memset(out, 0, sizeof(*out));
    out->mode = mode;
    out->n_dispatches = n_cmds;
    out->mem_words = mem_words;
    out->avx512_active = GNO_V98_HAS_AVX512;

    uint64_t *mem = (uint64_t *)malloc((size_t)mem_words * sizeof(uint64_t));
    if (!mem) return -3;
    uint64_t mem_rng = 0x123456789ABCDEF0ULL ^ ((uint64_t)mem_seed * 0x9E3779B97F4A7C15ULL);
    for (uint32_t w = 0u; w < mem_words; w++) mem[w] = splitmix64_next(&mem_rng);
    const uint32_t mem_mask = mem_words - 1u;

    /*
     * Mode feature matrix:
     *   M0: Strict Serial C Scalar Reference
     *   M1: v9.0 Unified OCC+SCC (no persistent arena/cache)
     *   M2: v9.3 CostModel-JIT + Pre-sized Arena + AVX-512 Tier-0
     *   M3: v9.6 Reg2SCC + 2-Bit Churn-Epoch + Lazy Bit-Mask Cycle SCC (exact v9.6 M4)
     *   M4: v9.7 Reg4SCC + Direct Composite-Power Collapse + Zero-Copy Blind + Full AVX-512 Unfused
     */
    int use_cache               = (mode >= GNO_V98_MODE_M2_V93_COSTMODEL_JIT) ? 1 : 0;
    int persistent_ws           = (mode >= GNO_V98_MODE_M2_V93_COSTMODEL_JIT) ? 1 : 0;
    int lazy_mode               = (mode >= GNO_V98_MODE_M2_V93_COSTMODEL_JIT) ? 1 : 0;
    int use_batch_window        = (mode >= GNO_V98_MODE_M2_V93_COSTMODEL_JIT) ? 1 : 0;
    int presize_arena           = (mode >= GNO_V98_MODE_M2_V93_COSTMODEL_JIT) ? 1 : 0;
    int use_vec_unfused         = (mode >= GNO_V98_MODE_M2_V93_COSTMODEL_JIT) ? 1 : 0;
    int use_wcc_fusion          = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT) ? 1 : 0;
    int use_wcc_cycle_pow       = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT) ? 1 : 0;
    int use_sticky_tier1        = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT && pol.enable_sticky_tier1_hotpatch != 0u) ? 1 : 0;
    int use_depth_aware_wcc     = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT) ? 1 : 0;
    int use_hysteresis_sticky   = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT) ? 1 : 0;
    int use_inplace_1scc        = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT) ? 1 : 0;
    int use_inplace_2scc        = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT) ? 1 : 0;
    int use_churn_epoch         = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT) ? 1 : 0;
    int use_lazy_cycle_scc      = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT) ? 1 : 0;
    int use_reg4scc             = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT) ? 1 : 0;
    int use_direct_pow          = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT) ? 1 : 0;
    int use_zerocopy_blind      = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT && pol.enable_zerocopy_blind != 0u) ? 1 : 0;
    int use_full_avx512_unfused = (mode >= GNO_V98_MODE_M3_V97_REG4SCC_DIRECT) ? 1 : 0;
    int use_slim_plan           = (mode == GNO_V98_MODE_M4_V98_SLIMPLAN_BUCKET) ? 1 : 0;
    int use_trip_bucket         = (mode == GNO_V98_MODE_M4_V98_SLIMPLAN_BUCKET) ? 1 : 0;
    int use_occ_narrow_mask     = (mode == GNO_V98_MODE_M4_V98_SLIMPLAN_BUCKET && pol.enable_occ_narrow_mask != 0u) ? 1 : 0;

    PlanCache98 cache;
    if (use_cache) {
        init_plan_cache(&cache, pol.l1_cap, pol.l2_cap, pol.promote_hits);
    }

    WaveArena arena;
    memset(&arena, 0, sizeof(arena));

    uint64_t stream_hash = 0xD1B54A32D192ED03ULL;
    double t_start = now_us();

    if (presize_arena) {
        uint32_t max_B = 0u;
        for (uint32_t ci = 0u; ci < n_cmds; ci++) {
            if (cmds[ci].batch_size > max_B) max_B = cmds[ci].batch_size;
        }
        if (max_B > 0u) {
            if (ensure_wave_arena(&arena, max_B, mem_words, &out->workspace_allocs) != 0) {
                if (use_cache) free_plan_cache(&cache);
                free(mem);
                return -5;
            }
        }
    }

    for (uint32_t ci = 0u; ci < n_cmds; ci++) {
        const GnoV98DispatchCmd *cmd = &cmds[ci];
        if (cmd->catalog_idx >= n_programs || cmd->batch_size == 0u) {
            free_wave_arena(&arena);
            if (use_cache) free_plan_cache(&cache);
            free(mem);
            return -4;
        }
        const GnoV98ProgramDesc *pdesc = &programs[cmd->catalog_idx];
        const GnoV98BlockDesc *blocks = all_blocks + pdesc->block_offset;
        uint32_t n_blocks = pdesc->n_blocks, B = cmd->batch_size, max_steps = pdesc->max_steps;

        if (!persistent_ws) free_wave_arena(&arena);
        if (ensure_wave_arena(&arena, B, mem_words, &out->workspace_allocs) != 0) {
            if (use_cache) free_plan_cache(&cache);
            free(mem);
            return -5;
        }

        uint64_t rng = 0x123456789ABCDEF0ULL ^ ((uint64_t)cmd->seed * 0x9E3779B97F4A7C15ULL);
        for (uint32_t r = 0u; r < GNO_V98_CONST_LANE; r++) {
            uint64_t *row = arena.S + (size_t)r * B;
            for (uint32_t b = 0u; b < B; b++) row[b] = splitmix64_next(&rng);
        }
        for (uint32_t b = 0u; b < B; b++) arena.S[(size_t)GNO_V98_CONST_LANE * B + b] = 1ULL;
        if (stream_init_lc && cmd->init_lc_offset != 0xFFFFFFFFu) {
            const uint32_t *lc = stream_init_lc + cmd->init_lc_offset;
            for (uint32_t b = 0u; b < B; b++) arena.S[b] = (uint64_t)lc[b];
        }
        memcpy(arena.pc, stream_init_pc + cmd->init_pc_offset, (size_t)B * sizeof(uint32_t));
        memset(arena.steps_ckpt, 0, (size_t)B * sizeof(uint32_t));

        if (mode == GNO_V98_MODE_M0_SCALAR_SERIAL) {
            double te0 = now_us();
            for (uint32_t b = 0u; b < B; b++) {
                exec_single_context_direct(all_instrs, blocks, n_blocks, arena.S, arena.pc, b, B, mem, mem_mask, 0u, max_steps, &out->total_instr_execs);
            }
            out->exec_us += (now_us() - te0);
            out->total_waves += B;
        } else {
            CompiledProgramPlan cold_plan;
            CompiledProgramPlan *plan = NULL;
            if (use_cache) {
                plan = cache_lookup_or_compile(
                    &cache, all_instrs, blocks, pdesc, &pol,
                    lazy_mode, use_wcc_fusion, use_depth_aware_wcc,
                    use_sticky_tier1, use_hysteresis_sticky, use_churn_epoch, use_slim_plan, B, out
                );
            } else {
                out->cache_misses++;
                out->tier1_direct_compiles++;
                double tc0 = now_us();
                if (compile_program_plan(
                        all_instrs, blocks, n_blocks, pdesc->prog_id, pdesc->prog_version, &pol,
                        use_wcc_fusion, use_depth_aware_wcc, use_slim_plan, &cold_plan,
                        &out->wcc_relaxed_fusions, &out->wcc_depth_rejected, &out->wcc_cycle_unlocked,
                        &out->slim_plan_bytes_saved) == 0) {
                    plan = &cold_plan;
                }
                out->compile_us += (now_us() - tc0);
            }
            if (!plan) { free_wave_arena(&arena); if (use_cache) free_plan_cache(&cache); free(mem); return -6; }

            if (!plan->has_any_store) {
                double te0 = now_us();
                memset(arena.steps_w, 0, (size_t)B * sizeof(uint32_t));
                for (uint32_t i = 0u; i < B; i++) { arena.tx_w[i].n_reads = 0u; arena.tx_w[i].n_ops = 0u; arena.tx_w[i].read_overflow = 0u; arena.tx_w[i].op_overflow = 0u; }
                run_cfg_on_wave_tensor(
                    all_instrs, blocks, n_blocks, plan->cblocks, arena.S, arena.Sw_tmp, arena.pc, arena.steps_w, arena.tx_w,
                    B, mem, mem_mask, max_steps, &pol, use_wcc_cycle_pow, 0, use_vec_unfused, use_full_avx512_unfused,
                    use_inplace_1scc, use_inplace_2scc, use_reg4scc, use_lazy_cycle_scc, use_direct_pow, use_trip_bucket, &arena, out
                );
                out->exec_us += (now_us() - te0);
                out->total_waves += 1u;
            } else if (!plan->has_any_load && pol.enable_blind_fastpath) {
                if (use_zerocopy_blind && B <= 256u) {
                    /* Innovation C (v9.7): Zero-Copy Blind-Write Direct Execution on arena.S & arena.pc */
                    double te0 = now_us();
                    memset(arena.steps_w, 0, (size_t)B * sizeof(uint32_t));
                    for (uint32_t i = 0u; i < B; i++) { arena.tx_w[i].n_reads = 0u; arena.tx_w[i].n_ops = 0u; arena.tx_w[i].read_overflow = 0u; arena.tx_w[i].op_overflow = 0u; }
                    run_cfg_on_wave_tensor(
                        all_instrs, blocks, n_blocks, plan->cblocks, arena.S, arena.Sw_tmp, arena.pc, arena.steps_w, arena.tx_w,
                        B, mem, mem_mask, max_steps, &pol, use_wcc_cycle_pow, 0, use_vec_unfused, use_full_avx512_unfused,
                        use_inplace_1scc, use_inplace_2scc, use_reg4scc, use_lazy_cycle_scc, use_direct_pow, use_trip_bucket, &arena, out
                    );
                    double te1 = now_us(); out->exec_us += (te1 - te0);
                    for (uint32_t i = 0u; i < B; i++) apply_tx_ops(&arena.tx_w[i], mem, NULL, 0u, NULL);
                    out->commit_us += (now_us() - te1);
                    out->zerocopy_blind_elems_saved += (uint64_t)(popcnt64(plan->global_live_mask) + popcnt64(plan->global_dirty_mask)) * (uint64_t)B;
                } else {
                    const uint32_t tile_cap = (B <= 256u) ? B : 256u;
                    for (uint32_t base = 0u; base < B; base += tile_cap) {
                        uint32_t W = (base + tile_cap <= B) ? tile_cap : (B - base);
                        double te0 = now_us();
                        uint64_t lm = plan->global_live_mask;
                        while (lm) { uint32_t r = (uint32_t)__builtin_ctzll(lm); lm &= lm - 1ULL; memcpy(arena.Sw + (size_t)r * W, arena.S + (size_t)r * B + base, (size_t)W * sizeof(uint64_t)); }
                        memcpy(arena.pc_w, arena.pc + base, (size_t)W * sizeof(uint32_t));
                        memset(arena.steps_w, 0, (size_t)W * sizeof(uint32_t));
                        for (uint32_t i = 0u; i < W; i++) { arena.tx_w[i].n_reads = 0u; arena.tx_w[i].n_ops = 0u; arena.tx_w[i].read_overflow = 0u; arena.tx_w[i].op_overflow = 0u; }
                        run_cfg_on_wave_tensor(
                            all_instrs, blocks, n_blocks, plan->cblocks, arena.Sw, arena.Sw_tmp, arena.pc_w, arena.steps_w, arena.tx_w,
                            W, mem, mem_mask, max_steps, &pol, use_wcc_cycle_pow, 0, use_vec_unfused, use_full_avx512_unfused,
                            use_inplace_1scc, use_inplace_2scc, use_reg4scc, use_lazy_cycle_scc, use_direct_pow, use_trip_bucket, &arena, out
                        );
                        double te1 = now_us(); out->exec_us += (te1 - te0);
                        for (uint32_t i = 0u; i < W; i++) apply_tx_ops(&arena.tx_w[i], mem, NULL, 0u, NULL);
                        uint64_t dm = plan->global_dirty_mask;
                        while (dm) { uint32_t r = (uint32_t)__builtin_ctzll(dm); dm &= dm - 1ULL; memcpy(arena.S + (size_t)r * B + base, arena.Sw + (size_t)r * W, (size_t)W * sizeof(uint64_t)); }
                        memcpy(arena.pc + base, arena.pc_w, (size_t)W * sizeof(uint32_t));
                        out->commit_us += (now_us() - te1);
                    }
                }
                out->total_waves += 1u;
            } else if (!plan->addr_load_tainted) {
                int did_prefix_hoist = 0;
                if (pol.enable_prefix_hoist && plan->has_pure_reg_block) {
                    double tp0 = now_us();
                    run_cfg_on_wave_tensor(
                        all_instrs, blocks, n_blocks, plan->cblocks, arena.S, arena.Sw_tmp, arena.pc, arena.steps_ckpt, arena.tx_w,
                        B, mem, mem_mask, max_steps, &pol, use_wcc_cycle_pow, 1, use_vec_unfused, use_full_avx512_unfused,
                        use_inplace_1scc, use_inplace_2scc, use_reg4scc, use_lazy_cycle_scc, use_direct_pow, use_trip_bucket, &arena, out
                    );
                    out->exec_us += (now_us() - tp0);
                    did_prefix_hoist = 1;
                }
                uint64_t wave_live_mask  = (use_occ_narrow_mask && did_prefix_hoist) ? plan->post_prefix_live_mask  : plan->global_live_mask;
                uint64_t wave_dirty_mask = (use_occ_narrow_mask && did_prefix_hoist) ? plan->post_prefix_dirty_mask : plan->global_dirty_mask;
                uint32_t live_saved_regs  = (uint32_t)(popcnt64(plan->global_live_mask)  - popcnt64(wave_live_mask));
                uint32_t dirty_saved_regs = (uint32_t)(popcnt64(plan->global_dirty_mask) - popcnt64(wave_dirty_mask));
                uint32_t rem = B;
                for (uint32_t i = 0u; i < B; i++) arena.active_ids[i] = i;
                uint32_t mem_cap = (mem_words / 2u);
                if (mem_cap < pol.min_window) mem_cap = pol.min_window;
                uint32_t cap_hi = (B < mem_cap) ? B : mem_cap;
                uint32_t cur_W;
                if (use_batch_window) {
                    uint32_t scaled = (uint32_t)(((uint64_t)B * pol.indep_window_permille) / 1000ULL);
                    cur_W = clamp_u32(scaled, pol.min_window, cap_hi);
                } else {
                    cur_W = pol.indep_init_window;
                    if (cur_W > cap_hi) cur_W = cap_hi;
                }
                uint32_t low_streak = 0u;
                uint32_t eff_fb = pol.serial_fallback_thresh;
                if (plan->has_any_cycle && eff_fb > 4u) eff_fb = 4u;

                while (rem > 0u) {
                    if (eff_fb > 0u && low_streak >= 2u) {
                        double te0 = now_us();
                        for (uint32_t i = 0u; i < rem; i++) {
                            uint32_t b = arena.active_ids[i];
                            exec_single_context_direct(all_instrs, blocks, n_blocks, arena.S, arena.pc, b, B, mem, mem_mask, arena.steps_ckpt[b], max_steps, &out->total_instr_execs);
                        }
                        out->exec_us += (now_us() - te0);
                        out->total_waves += 1u;
                        break;
                    }
                    uint32_t W = (cur_W < rem) ? cur_W : rem;
                    if (W == 0u) W = 1u;
                    out->total_waves++;
                    double te0 = now_us();
                    int is_contig = (use_occ_narrow_mask && W > 0u && (arena.active_ids[W - 1u] - arena.active_ids[0] == W - 1u));
                    if (is_contig) out->occ_contig_waves++;
                    if (live_saved_regs > 0u) out->occ_narrow_elems_saved += (uint64_t)live_saved_regs * (uint64_t)W;
                    uint64_t lm = wave_live_mask;
                    while (lm) {
                        uint32_t r = (uint32_t)__builtin_ctzll(lm); lm &= lm - 1ULL;
                        const uint64_t *src_r = arena.S + (size_t)r * B;
                        uint64_t *dst_r = arena.Sw + (size_t)r * W;
                        if (is_contig) {
                            memcpy(dst_r, src_r + arena.active_ids[0], (size_t)W * sizeof(uint64_t));
                        } else {
                            uint32_t i = 0u;
#if GNO_V98_HAS_AVX512
                            if (use_occ_narrow_mask) {
                                for (; i + 8u <= W; i += 8u) {
                                    __m256i vidx = _mm256_loadu_si256((const __m256i *)(arena.active_ids + i));
                                    _mm512_storeu_si512((void *)(dst_r + i), _mm512_i32gather_epi64(vidx, (const void *)src_r, 8));
                                }
                            }
#endif
                            for (; i < W; i++) dst_r[i] = src_r[arena.active_ids[i]];
                        }
                    }
                    for (uint32_t i = 0u; i < W; i++) {
                        uint32_t b = arena.active_ids[i];
                        arena.pc_w[i] = arena.pc[b]; arena.steps_w[i] = arena.steps_ckpt[b];
                        arena.tx_w[i].n_reads = 0u; arena.tx_w[i].n_ops = 0u; arena.tx_w[i].read_overflow = 0u; arena.tx_w[i].op_overflow = 0u;
                    }
                    run_cfg_on_wave_tensor(
                        all_instrs, blocks, n_blocks, plan->cblocks, arena.Sw, arena.Sw_tmp, arena.pc_w, arena.steps_w, arena.tx_w,
                        W, mem, mem_mask, max_steps, &pol, use_wcc_cycle_pow, 0, use_vec_unfused, use_full_avx512_unfused,
                        use_inplace_1scc, use_inplace_2scc, use_reg4scc, use_lazy_cycle_scc, use_direct_pow, use_trip_bucket, &arena, out
                    );
                    double te1 = now_us(); out->exec_us += (te1 - te0);

                    int first_ovf = 0;
                    uint32_t commit_cnt = validate_and_commit_indep_set(arena.tx_w, W, mem, &arena, mem_words, &first_ovf, &out->total_ooo_commits);
                    if (first_ovf) {
                        uint32_t b0 = arena.active_ids[0];
                        exec_single_context_direct(all_instrs, blocks, n_blocks, arena.S, arena.pc, b0, B, mem, mem_mask, arena.steps_ckpt[b0], max_steps, &out->total_instr_execs);
                        arena.comm_flags[0] = 1u; commit_cnt = 1u;
                    } else if (commit_cnt > 0u) {
                        if (dirty_saved_regs > 0u) out->occ_narrow_elems_saved += (uint64_t)dirty_saved_regs * (uint64_t)commit_cnt;
                        if (is_contig && commit_cnt == W) {
                            uint32_t base_id = arena.active_ids[0];
                            memcpy(arena.pc + base_id, arena.pc_w, (size_t)W * sizeof(uint32_t));
                            uint64_t dm = wave_dirty_mask;
                            while (dm) {
                                uint32_t r = (uint32_t)__builtin_ctzll(dm); dm &= dm - 1ULL;
                                memcpy(arena.S + (size_t)r * B + base_id, arena.Sw + (size_t)r * W, (size_t)W * sizeof(uint64_t));
                            }
                        } else {
                            uint32_t n_c = 0u;
                            for (uint32_t i = 0u; i < W; i++) {
                                if (arena.comm_flags[i]) {
                                    uint32_t b = arena.active_ids[i];
                                    arena.sorted_idx[n_c] = i; arena.act_idx[n_c] = b; arena.pc[b] = arena.pc_w[i]; n_c++;
                                }
                            }
                            uint64_t dm = wave_dirty_mask;
                            while (dm) {
                                uint32_t r = (uint32_t)__builtin_ctzll(dm); dm &= dm - 1ULL;
                                uint64_t *dst_r = arena.S + (size_t)r * B;
                                const uint64_t *src_r = arena.Sw + (size_t)r * W;
                                uint32_t j = 0u;
#if GNO_V98_HAS_AVX512
                                if (use_occ_narrow_mask) {
                                    for (; j + 8u <= n_c; j += 8u) {
                                        __m256i vs = _mm256_loadu_si256((const __m256i *)(arena.sorted_idx + j));
                                        __m256i vd = _mm256_loadu_si256((const __m256i *)(arena.act_idx + j));
                                        __m512i vval = _mm512_i32gather_epi64(vs, (const void *)src_r, 8);
                                        _mm512_i32scatter_epi64((void *)dst_r, vd, vval, 8);
                                    }
                                }
#endif
                                for (; j < n_c; j++) dst_r[arena.act_idx[j]] = src_r[arena.sorted_idx[j]];
                            }
                        }
                    }
                    uint32_t aborts = W - commit_cnt;
                    out->total_aborts += aborts;
                    uint32_t new_rem = 0u;
                    for (uint32_t i = 0u; i < W; i++) if (!arena.comm_flags[i]) arena.active_ids[new_rem++] = arena.active_ids[i];
                    for (uint32_t i = W; i < rem; i++) arena.active_ids[new_rem++] = arena.active_ids[i];
                    rem = new_rem;
                    out->commit_us += (now_us() - te1);

                    if (eff_fb > 0u && commit_cnt < eff_fb && W >= pol.min_window) low_streak++; else low_streak = 0u;
                    if (aborts == 0u) {
                        uint64_t g = ((uint64_t)cur_W * pol.grow_permille) / 1000ULL;
                        if (g < (uint64_t)cur_W + 16ULL) g = (uint64_t)cur_W + 16ULL;
                        cur_W = (g > (uint64_t)B) ? B : (uint32_t)g;
                    } else if ((uint64_t)commit_cnt * 1000ULL < (uint64_t)W * pol.indep_shrink_permille) {
                        uint64_t nw = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                        if (nw < (uint64_t)pol.min_window) nw = (uint64_t)pol.min_window;
                        cur_W = (nw > (uint64_t)B) ? B : (uint32_t)nw;
                    }
                }
            } else {
                int did_prefix_hoist = 0;
                if (pol.enable_prefix_hoist && plan->has_pure_reg_block) {
                    double tp0 = now_us();
                    run_cfg_on_wave_tensor(
                        all_instrs, blocks, n_blocks, plan->cblocks, arena.S, arena.Sw_tmp, arena.pc, arena.steps_ckpt, arena.tx_w,
                        B, mem, mem_mask, max_steps, &pol, use_wcc_cycle_pow, 1, use_vec_unfused, use_full_avx512_unfused,
                        use_inplace_1scc, use_inplace_2scc, use_reg4scc, use_lazy_cycle_scc, use_direct_pow, use_trip_bucket, &arena, out
                    );
                    out->exec_us += (now_us() - tp0);
                    did_prefix_hoist = 1;
                }
                uint64_t wave_live_mask  = (use_occ_narrow_mask && did_prefix_hoist) ? plan->post_prefix_live_mask  : plan->global_live_mask;
                uint64_t wave_dirty_mask = (use_occ_narrow_mask && did_prefix_hoist) ? plan->post_prefix_dirty_mask : plan->global_dirty_mask;
                uint32_t live_saved_regs  = (uint32_t)(popcnt64(plan->global_live_mask)  - popcnt64(wave_live_mask));
                uint32_t dirty_saved_regs = (uint32_t)(popcnt64(plan->global_dirty_mask) - popcnt64(wave_dirty_mask));
                uint32_t committed = 0u, low_streak = 0u, cur_W;
                if (use_batch_window) {
                    uint32_t scaled = (uint32_t)(((uint64_t)B * pol.init_window_permille) / 1000ULL);
                    cur_W = clamp_u32(scaled, pol.min_window, B);
                } else {
                    cur_W = (pol.init_window < B) ? pol.init_window : B;
                }
                while (committed < B) {
                    uint32_t rem = B - committed;
                    if (pol.serial_fallback_thresh > 0u && low_streak >= 2u) {
                        double te0 = now_us();
                        for (uint32_t b = committed; b < B; b++) {
                            exec_single_context_direct(all_instrs, blocks, n_blocks, arena.S, arena.pc, b, B, mem, mem_mask, arena.steps_ckpt[b], max_steps, &out->total_instr_execs);
                        }
                        out->exec_us += (now_us() - te0);
                        out->total_waves += 1u;
                        break;
                    }
                    uint32_t W = (cur_W < rem) ? cur_W : rem;
                    if (W == 0u) W = 1u;
                    out->total_waves++;
                    double te0 = now_us();
                    if (live_saved_regs > 0u) out->occ_narrow_elems_saved += (uint64_t)live_saved_regs * (uint64_t)W;
                    uint64_t lm = wave_live_mask;
                    while (lm) { uint32_t r = (uint32_t)__builtin_ctzll(lm); lm &= lm - 1ULL; memcpy(arena.Sw + (size_t)r * W, arena.S + (size_t)r * B + committed, (size_t)W * sizeof(uint64_t)); }
                    memcpy(arena.pc_w, arena.pc + committed, (size_t)W * sizeof(uint32_t));
                    memcpy(arena.steps_w, arena.steps_ckpt + committed, (size_t)W * sizeof(uint32_t));
                    for (uint32_t i = 0u; i < W; i++) { arena.tx_w[i].n_reads = 0u; arena.tx_w[i].n_ops = 0u; arena.tx_w[i].read_overflow = 0u; arena.tx_w[i].op_overflow = 0u; }
                    run_cfg_on_wave_tensor(
                        all_instrs, blocks, n_blocks, plan->cblocks, arena.Sw, arena.Sw_tmp, arena.pc_w, arena.steps_w, arena.tx_w,
                        W, mem, mem_mask, max_steps, &pol, use_wcc_cycle_pow, 0, use_vec_unfused, use_full_avx512_unfused,
                        use_inplace_1scc, use_inplace_2scc, use_reg4scc, use_lazy_cycle_scc, use_direct_pow, use_trip_bucket, &arena, out
                    );
                    double te1 = now_us(); out->exec_us += (te1 - te0);
                    int first_ovf = 0;
                    uint32_t commit_cnt = validate_and_commit_prefix(arena.tx_w, W, mem, &arena, mem_words, &first_ovf);
                    if (first_ovf) {
                        exec_single_context_direct(all_instrs, blocks, n_blocks, arena.S, arena.pc, committed, B, mem, mem_mask, arena.steps_ckpt[committed], max_steps, &out->total_instr_execs);
                        commit_cnt = 1u;
                    } else if (commit_cnt > 0u) {
                        if (dirty_saved_regs > 0u) out->occ_narrow_elems_saved += (uint64_t)dirty_saved_regs * (uint64_t)commit_cnt;
                        uint64_t dm = wave_dirty_mask;
                        while (dm) { uint32_t r = (uint32_t)__builtin_ctzll(dm); dm &= dm - 1ULL; memcpy(arena.S + (size_t)r * B + committed, arena.Sw + (size_t)r * W, (size_t)commit_cnt * sizeof(uint64_t)); }
                        memcpy(arena.pc + committed, arena.pc_w, (size_t)commit_cnt * sizeof(uint32_t));
                    }
                    out->commit_us += (now_us() - te1);
                    uint32_t aborts = W - commit_cnt;
                    out->total_aborts += aborts;
                    committed += commit_cnt;
                    if (pol.serial_fallback_thresh > 0u && commit_cnt < pol.serial_fallback_thresh && W >= pol.min_window) low_streak++; else low_streak = 0u;
                    if (aborts == 0u) {
                        uint64_t g = ((uint64_t)cur_W * pol.grow_permille) / 1000ULL;
                        if (g < (uint64_t)cur_W + 16ULL) g = (uint64_t)cur_W + 16ULL;
                        cur_W = (g > (uint64_t)B) ? B : (uint32_t)g;
                    } else {
                        uint64_t nw = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                        if (nw < (uint64_t)pol.min_window) nw = (uint64_t)pol.min_window;
                        cur_W = (nw > (uint64_t)B) ? B : (uint32_t)nw;
                    }
                }
            }
            if (!use_cache) free_program_plan(&cold_plan);
        }

        out->total_tx_committed += B;
        uint64_t bh = hash_batch_state(arena.S, arena.pc, B);
        stream_hash ^= bh + 0x9E3779B97F4A7C15ULL * (uint64_t)(ci + 1u);
        stream_hash = (stream_hash << 17) | (stream_hash >> 47);
        stream_hash *= 0xBF58476D1CE4E5B9ULL;
    }

    double total_us = now_us() - t_start;
    if (total_us < 1e-6) total_us = 1e-6;
    out->total_us = total_us;
    out->m_tx_per_sec = (double)out->total_tx_committed / total_us;
    out->final_mem_xor_64 = hash_mem_array(mem, mem_words);
    out->stream_xor_64 = stream_hash ^ out->final_mem_xor_64;

    free_wave_arena(&arena);
    if (use_cache) free_plan_cache(&cache);
    free(mem);
    return 0;
}
