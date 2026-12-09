#ifndef GNO_V75_EXEC_P0_H
#define GNO_V75_EXEC_P0_H

#if defined(__AVX512DQ__) && defined(__AVX512F__)
static inline __attribute__((always_inline)) void flush_exec_read_vec8_v75(
    const uint64_t * restrict rx_k, const uint64_t * restrict rx_v, uint64_t *read_xor, void *v_rxor_ptr, uint64_t *exec_rvec, const int hoist_rt
) {
    __m512i vk = _mm512_loadu_si512((const void *)rx_k);
    __m512i vv = _mm512_loadu_si512((const void *)rx_v);
    __m512i vx = _mm512_xor_si512(mix64_x8(vk), vv);
    if (hoist_rt) {
        *(__m512i *)v_rxor_ptr = _mm512_xor_si512(*(__m512i *)v_rxor_ptr, vx);
    } else {
        *read_xor ^= hxor_m512i(vx);
    }
    (*exec_rvec)++;
}
#endif


static inline __attribute__((always_inline)) uint32_t exec_tx_inner_body_impl(
    const V75Workload *w, const V75Op * restrict ops, const uint8_t * restrict perms,
    uint32_t start, uint32_t end, uint32_t ulen, uint64_t a_hi, uint32_t fgran, uint32_t pf_dist,
    uint32_t pipe_mode, uint32_t b_mask, uint32_t b_shift, uint32_t hfn,
    PackedArena75 *pa, const PackedArena75 *parent_pa,
    VecUndo75 * restrict undo, uint64_t * restrict rx_k, uint64_t * restrict rx_v,
    uint32_t *rx_n, uint64_t *read_xor, void *v_rxor_ptr, const int exec_opt75, uint64_t *exec_rvec, uint64_t *faults,
    uint64_t *pipe_prehash_batches, uint64_t *dh_hits, uint64_t *dh_misses, uint64_t *sparse_writes,
    uint64_t *pred_dense_ops, uint64_t *perm_elide_ops, uint64_t *comb_sbm_skips, const int perm_elide_rt,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int bmode_c, const int pbmode_c, const int do_pf_tx, const int hfn_c,
    const int assume_no_dense, const int assume_parent_no_dense, const int cmpge_c, const int flat_c,
    const int dense_opt_c, const int dense_hot_c, const int dense_ptr_c,
    const int lazy_bm_c, const int epoch_bm_c, const int pred_dense_c, uint32_t *out_next_i
) {
    (void)v_rxor_ptr; (void)exec_opt75;
    /* Optional Zero-Recompute Batch-16 Pre-Hashed Pipeline (CPU default pipe_mode == 0) */
    if (assume_no_dense && hfn_c == (int)GNO_GT_HASH_FIB_HIGH && pipe_mode != GNO_GT_PIPE_OFF) {
        const uint32_t len = end - start;
        uint32_t rk_buf[GNO_GT_TX_BATCH] __attribute__((aligned(64)));
        uint32_t bidx_buf[GNO_GT_TX_BATCH] __attribute__((aligned(64)));
        for (uint32_t k = 0u; k < len; k++) {
            rk_buf[k] = ops[start + k].raw_key;
        }
        uint32_t c = 0u;
        for (; c + 16u <= len; c += 16u) {
            hash_batch16_fib_high_v75(&rk_buf[c], &bidx_buf[c], b_shift);
            (*pipe_prehash_batches)++;
        }
        for (; c < len; c++) {
            bidx_buf[c] = (rk_buf[c] * 2654435761u) >> b_shift;
        }

        const uint32_t bm = (bmode_c > 0) ? (uint32_t)bmode_c : pa->bucket_mode;
        const uint32_t sh_bits = (bm == GNO_GT_MODE_GT_B16) ? 4u : ((bm == GNO_GT_MODE_GT_B8) ? 3u : 2u);
        const uint32_t pf_d = (pipe_mode == GNO_GT_PIPE_PREHASH4) ? 4u : 8u;
        const uint32_t prime = (len < pf_d) ? len : pf_d;
        const uint32_t * restrict kg_base = pa->slab->key_gen;

        for (uint32_t k = 0u; k < prime; k++) {
            const void *p_kg = &kg_base[bidx_buf[k] << sh_bits];
            if (ops[start + k].op == GNO_GT_OP_WRITE) {
                __builtin_prefetch(p_kg, 1, 2);
            } else {
                __builtin_prefetch(p_kg, 0, 2);
                __builtin_prefetch(&pa->sector_bm[rk_buf[k] >> 9], 0, 2);
            }
        }

        for (uint32_t k = 0u; k < len; k++) {
            uint32_t i = start + k;
            if (k + pf_d < len) {
                const uint32_t nk = k + pf_d;
                const void *p_kg = &kg_base[bidx_buf[nk] << sh_bits];
                if (ops[start + nk].op == GNO_GT_OP_WRITE) {
                    __builtin_prefetch(p_kg, 1, 2);
                } else {
                    __builtin_prefetch(p_kg, 0, 2);
                    __builtin_prefetch(&pa->sector_bm[rk_buf[nk] >> 9], 0, 2);
                }
            }
            const V75Op *op = &ops[i];
            uint32_t rk = rk_buf[k];
            uint32_t pg = rk >> 9;
            if (op->op == GNO_GT_OP_WRITE) {
                if (__builtin_expect(!(perms[pg] & GNO_GT_PERM_W), 0)) {
                    (*faults)++;
                } else {
                    uint64_t ov = 0ULL;
                    uint32_t slot_ex = pa75_exec_put_prehashed_impl(
                        pa, rk, op->val, w, parent_pa, fgran,
                        &ov, is_quad, is_sec64, bmode_c, 1, bidx_buf[k], cmpge_c, dense_opt_c, dense_hot_c, dh_hits, epoch_bm_c);
                    undo[ulen].raw_key = rk;
                    undo[ulen].slot_ex = slot_ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                    if (__builtin_expect(pa->dense_cnt != 0u, 0)) {
                        if (out_next_i) *out_next_i = i + 1u;
                        return ulen;
                    }
                }
            } else {
                uint64_t v = pa75_read_with_parent_prehashed_impl(
                    w, pa, parent_pa, rk, bidx_buf[k], fgran,
                    is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, hfn_c, 1, assume_parent_no_dense, cmpge_c, flat_c, dense_hot_c, dense_ptr_c);
                uint32_t rn = *rx_n;
                rx_k[rn] = a_hi | (uint64_t)rk;
                rx_v[rn] = v;
                if (++rn == 8u) {
                    #if defined(__AVX512DQ__) && defined(__AVX512F__)
                    flush_exec_read_vec8_v75(rx_k, rx_v, read_xor, v_rxor_ptr, exec_rvec, exec_opt75);
#else
                    flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
#endif
                    rn = 0u;
                }
                *rx_n = rn;
            }
        }
        if (out_next_i) *out_next_i = end;
        return ulen;
    }

    if (!assume_no_dense && dense_ptr_c && dense_opt_c) {
        DensePage75 * const * restrict dptr = pa->dense_ptr;
        if (lazy_bm_c && pred_dense_c) {
            uint64_t dummy_val = 0ULL;
            uint64_t pred_ops_local = 0ULL;
            uint32_t rn = *rx_n;
            if (perm_elide_rt) {
                /* v7.5 H1: Permission-Elided SIMT-Predicated Dense Execution.
                 * Formal invariant: dp != NULL during execution implies (perms[pg] & GNO_GT_PERM_W) != 0
                 * by construction (only writable pages can accumulate writes and promote to dense). */
                for (uint32_t i = start; i < end; i++) {
                    const V75Op *op = &ops[i];
                    const uint32_t rk = op->raw_key;
                    const uint32_t pg = rk >> 9;
                    DensePage75 *dp = dptr[pg];
                    if (__builtin_expect(dp != NULL, dense_hot_c)) {
                        const uint32_t off = rk & 511u;
                        const uint64_t is_wr = (uint64_t)(op->op == GNO_GT_OP_WRITE);
                        const uint64_t cur = dp->vals[off];
                        uint64_t *dst = is_wr ? &dp->vals[off] : &dummy_val;
                        *dst = op->val;
                        dp->epoch_bm[off >> 6] |= (is_wr << (off & 63u));
                        undo[ulen].raw_key = rk;
                        undo[ulen].slot_ex = UINT32_MAX;
                        undo[ulen].old_val = cur;
                        ulen += (uint32_t)is_wr;
                        rx_k[rn] = a_hi | (uint64_t)rk;
                        rx_v[rn] = cur;
                        rn += (uint32_t)(1u - is_wr);
                        pred_ops_local++;
                        if (__builtin_expect(rn == 8u, 0)) {
                            #if defined(__AVX512DQ__) && defined(__AVX512F__)
                    flush_exec_read_vec8_v75(rx_k, rx_v, read_xor, v_rxor_ptr, exec_rvec, exec_opt75);
#else
                    flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
#endif
                            rn = 0u;
                        }
                    } else if (op->op == GNO_GT_OP_WRITE) {
                        if (__builtin_expect(!(perms[pg] & GNO_GT_PERM_W), 0)) {
                            (*faults)++;
                        } else {
                            uint64_t ov = 0ULL;
                            (*sparse_writes)++;
                            uint32_t slot_ex = pa75_exec_put_impl(
                                pa, rk, op->val, w, parent_pa, fgran, hfn,
                                &ov, is_quad, is_sec64, bmode_c, hfn_c, 1, cmpge_c, dense_opt_c, dense_hot_c, dh_hits, epoch_bm_c);
                            undo[ulen].raw_key = rk;
                            undo[ulen].slot_ex = slot_ex;
                            undo[ulen].old_val = ov;
                            ulen++;
                        }
                    } else {
                        uint64_t v = pa75_read_with_parent_impl(
                            w, pa, parent_pa, rk, fgran, hfn,
                            is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, hfn_c, 1, assume_parent_no_dense, cmpge_c, flat_c, dense_hot_c, dense_ptr_c);
                        rx_k[rn] = a_hi | (uint64_t)rk;
                        rx_v[rn] = v;
                        if (++rn == 8u) {
                            #if defined(__AVX512DQ__) && defined(__AVX512F__)
                    flush_exec_read_vec8_v75(rx_k, rx_v, read_xor, v_rxor_ptr, exec_rvec, exec_opt75);
#else
                    flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
#endif
                            rn = 0u;
                        }
                    }
                }
                (void)dummy_val;
                *rx_n = rn;
                *pred_dense_ops += pred_ops_local;
                *perm_elide_ops += pred_ops_local;
                if (out_next_i) *out_next_i = end;
                return ulen;
            }
            for (uint32_t i = start; i < end; i++) {
                const V75Op *op = &ops[i];
                const uint32_t rk = op->raw_key;
                const uint32_t pg = rk >> 9;
                DensePage75 *dp = dptr[pg];
                if (__builtin_expect(dp != NULL && (perms[pg] & GNO_GT_PERM_W), dense_hot_c)) {
                    const uint32_t off = rk & 511u;
                    const uint64_t is_wr = (uint64_t)(op->op == GNO_GT_OP_WRITE);
                    const uint64_t cur = dp->vals[off];
                    uint64_t *dst = is_wr ? &dp->vals[off] : &dummy_val;
                    *dst = op->val;
                    dp->epoch_bm[off >> 6] |= (is_wr << (off & 63u));
                    undo[ulen].raw_key = rk;
                    undo[ulen].slot_ex = UINT32_MAX;
                    undo[ulen].old_val = cur;
                    ulen += (uint32_t)is_wr;
                    rx_k[rn] = a_hi | (uint64_t)rk;
                    rx_v[rn] = cur;
                    rn += (uint32_t)(1u - is_wr);
                    pred_ops_local++;
                    if (__builtin_expect(rn == 8u, 0)) {
                        #if defined(__AVX512DQ__) && defined(__AVX512F__)
                    flush_exec_read_vec8_v75(rx_k, rx_v, read_xor, v_rxor_ptr, exec_rvec, exec_opt75);
#else
                    flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
#endif
                        rn = 0u;
                    }
                } else if (op->op == GNO_GT_OP_WRITE) {
                    if (__builtin_expect(!(perms[pg] & GNO_GT_PERM_W), 0)) {
                        (*faults)++;
                    } else {
                        uint64_t ov = 0ULL;
                        (*sparse_writes)++;
                        uint32_t slot_ex = pa75_exec_put_impl(
                            pa, rk, op->val, w, parent_pa, fgran, hfn,
                            &ov, is_quad, is_sec64, bmode_c, hfn_c, 1, cmpge_c, dense_opt_c, dense_hot_c, dh_hits, epoch_bm_c);
                        undo[ulen].raw_key = rk;
                        undo[ulen].slot_ex = slot_ex;
                        undo[ulen].old_val = ov;
                        ulen++;
                    }
                } else {
                    uint64_t v;
                    if (__builtin_expect(dp != NULL, 0)) {
                        v = dp->vals[rk & 511u];
                    } else {
                        v = pa75_read_with_parent_impl(
                            w, pa, parent_pa, rk, fgran, hfn,
                            is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, hfn_c, 1, assume_parent_no_dense, cmpge_c, flat_c, dense_hot_c, dense_ptr_c);
                    }
                    rx_k[rn] = a_hi | (uint64_t)rk;
                    rx_v[rn] = v;
                    if (++rn == 8u) {
                        #if defined(__AVX512DQ__) && defined(__AVX512F__)
                    flush_exec_read_vec8_v75(rx_k, rx_v, read_xor, v_rxor_ptr, exec_rvec, exec_opt75);
#else
                    flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
#endif
                        rn = 0u;
                    }
                }
            }
            (void)dummy_val;
            *rx_n = rn;
            *pred_dense_ops += pred_ops_local;
            if (out_next_i) *out_next_i = end;
            return ulen;
        }
        for (uint32_t i = start; i < end; i++) {
            const V75Op *op = &ops[i];
            const uint32_t rk = op->raw_key;
            const uint32_t pg = rk >> 9;
            if (op->op == GNO_GT_OP_WRITE) {
                if (__builtin_expect(!(perms[pg] & GNO_GT_PERM_W), 0)) {
                    (*faults)++;
                } else {
                    uint64_t ov = 0ULL;
                    DensePage75 *dp = dptr[pg];
                    uint32_t slot_ex;
                    if (__builtin_expect(dp != NULL, dense_hot_c)) {
                        slot_ex = pa75_exec_put_dense_ptr(pa, dp, rk & 511u, op->val, &ov, dh_misses, lazy_bm_c);
                    } else {
                        (*sparse_writes)++;
                        slot_ex = pa75_exec_put_impl(
                            pa, rk, op->val, w, parent_pa, fgran, hfn,
                            &ov, is_quad, is_sec64, bmode_c, hfn_c, 1, cmpge_c, dense_opt_c, dense_hot_c, dh_hits, epoch_bm_c);
                    }
                    undo[ulen].raw_key = rk;
                    undo[ulen].slot_ex = slot_ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                DensePage75 *dp = dptr[pg];
                uint64_t v;
                if (__builtin_expect(dp != NULL, dense_hot_c)) {
                    v = dp->vals[rk & 511u];
                } else {
                    v = pa75_read_with_parent_impl(
                        w, pa, parent_pa, rk, fgran, hfn,
                        is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, hfn_c, 1, assume_parent_no_dense, cmpge_c, flat_c, dense_hot_c, dense_ptr_c);
                }
                uint32_t rn = *rx_n;
                rx_k[rn] = a_hi | (uint64_t)rk;
                rx_v[rn] = v;
                if (++rn == 8u) {
                    #if defined(__AVX512DQ__) && defined(__AVX512F__)
                    flush_exec_read_vec8_v75(rx_k, rx_v, read_xor, v_rxor_ptr, exec_rvec, exec_opt75);
#else
                    flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
#endif
                    rn = 0u;
                }
                *rx_n = rn;
            }
        }
        if (out_next_i) *out_next_i = end;
        return ulen;
    }

    const uint32_t pf_limit = (do_pf_tx && end > pf_dist) ? (end - pf_dist) : start;
    uint32_t i = start;
    for (; i < end; i++) {
        if (do_pf_tx && i < pf_limit) {
            pa75_prefetch_op_sparse(pa, &ops[i + pf_dist], b_mask, b_shift, hfn, bmode_c, hfn_c);
        }
        const V75Op *op = &ops[i];
        uint32_t pg = op->raw_key >> 9;
        if (op->op == GNO_GT_OP_WRITE) {
            if (__builtin_expect(!(perms[pg] & GNO_GT_PERM_W), 0)) {
                (*faults)++;
            } else {
                uint64_t ov = 0ULL;
                uint32_t slot_ex = pa75_exec_put_impl(
                    pa, op->raw_key, op->val, w, parent_pa, fgran, hfn,
                    &ov, is_quad, is_sec64, bmode_c, hfn_c, assume_no_dense, cmpge_c, dense_opt_c, dense_hot_c, dh_hits, epoch_bm_c);
                undo[ulen].raw_key = op->raw_key;
                undo[ulen].slot_ex = slot_ex;
                undo[ulen].old_val = ov;
                ulen++;
                if (assume_no_dense && __builtin_expect(pa->dense_cnt != 0u, 0)) {
                    i++;
                    break;
                }
            }
        } else {
            uint64_t v = pa75_read_with_parent_impl_v75(
                w, pa, parent_pa, op->raw_key, fgran, hfn,
                is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, hfn_c, assume_no_dense, assume_parent_no_dense, cmpge_c, flat_c, dense_hot_c, dense_ptr_c, exec_opt75, comb_sbm_skips);
            uint32_t rn = *rx_n;
            rx_k[rn] = a_hi | (uint64_t)op->raw_key;
            rx_v[rn] = v;
            if (++rn == 8u) {
                #if defined(__AVX512DQ__) && defined(__AVX512F__)
                    flush_exec_read_vec8_v75(rx_k, rx_v, read_xor, v_rxor_ptr, exec_rvec, exec_opt75);
#else
                    flush_exec_read_vec8(rx_k, rx_v, read_xor, exec_rvec);
#endif
                rn = 0u;
            }
            *rx_n = rn;
        }
    }
    if (out_next_i) *out_next_i = i;
    return ulen;
}

static inline __attribute__((always_inline)) uint32_t exec_tx_inner_impl(
    const V75Workload *w, const V75Op * restrict ops, const uint8_t * restrict perms,
    uint32_t base, uint32_t end, uint64_t a_hi, uint32_t fgran, uint32_t pf_dist,
    uint32_t pipe_mode, uint32_t b_mask, uint32_t b_shift, uint32_t hfn,
    PackedArena75 *pa, const PackedArena75 *parent_pa,
    VecUndo75 * restrict undo, uint64_t * restrict rx_k, uint64_t * restrict rx_v,
    uint32_t *rx_n, uint64_t *read_xor, void *v_rxor_ptr, const int exec_opt75, uint64_t *exec_rvec, uint64_t *faults,
    uint64_t *dense_free_batches, uint64_t *dense_hot_batches, uint64_t *dense_ptr_batches,
    uint64_t *pipe_prehash_batches, uint64_t *dh_hits, uint64_t *dh_misses, uint64_t *sparse_writes,
    uint64_t *pred_dense_ops, uint64_t *pred_dense_batches, uint64_t *perm_elide_ops, uint64_t *comb_sbm_skips, const int perm_elide_rt,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int bmode_c, const int pbmode_c, const int do_pf_tx, const int hfn_c,
    const int assume_parent_no_dense, const int cmpge_c, const int flat_c, const int dense_opt_c,
    const int dense_hot_c, const int dense_ptr_c, const int lazy_bm_c, const int epoch_bm_c, const int pred_dense_c
) {
    if (__builtin_expect(pa->dense_cnt == 0u, 1)) {
        (*dense_free_batches)++;
        uint32_t next_i = base;
        uint32_t ulen_pre = exec_tx_inner_body_impl(
            w, ops, perms, base, end, 0u, a_hi, fgran, pf_dist, pipe_mode, b_mask, b_shift, hfn,
            pa, parent_pa, undo, rx_k, rx_v, rx_n, read_xor, v_rxor_ptr, exec_opt75, exec_rvec, faults, pipe_prehash_batches, dh_hits, dh_misses, sparse_writes, pred_dense_ops, perm_elide_ops, comb_sbm_skips, perm_elide_rt,
            is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, do_pf_tx, hfn_c, 1, assume_parent_no_dense, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c, &next_i);
        if (dense_ptr_c && dense_opt_c) *sparse_writes += (uint64_t)ulen_pre;
        uint32_t ulen = ulen_pre;
        if (__builtin_expect(next_i < end, 0)) {
            ulen = exec_tx_inner_body_impl(
                w, ops, perms, next_i, end, ulen_pre, a_hi, fgran, 0u, GNO_GT_PIPE_OFF, b_mask, b_shift, hfn,
                pa, parent_pa, undo, rx_k, rx_v, rx_n, read_xor, v_rxor_ptr, exec_opt75, exec_rvec, faults, pipe_prehash_batches, dh_hits, dh_misses, sparse_writes, pred_dense_ops, perm_elide_ops, comb_sbm_skips, perm_elide_rt,
                is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, 0, hfn_c, 0, assume_parent_no_dense, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c, NULL);
        }
        return ulen;
    }
    if (dense_hot_c) (*dense_hot_batches)++;
    if (dense_ptr_c && dense_opt_c) {
        (*dense_ptr_batches)++;
        if (lazy_bm_c && pred_dense_c) (*pred_dense_batches)++;
    }
    return exec_tx_inner_body_impl(
        w, ops, perms, base, end, 0u, a_hi, fgran, 0u, GNO_GT_PIPE_OFF, b_mask, b_shift, hfn,
        pa, parent_pa, undo, rx_k, rx_v, rx_n, read_xor, v_rxor_ptr, exec_opt75, exec_rvec, faults, pipe_prehash_batches, dh_hits, dh_misses, sparse_writes, pred_dense_ops, perm_elide_ops, comb_sbm_skips, perm_elide_rt,
        is_quad, parent_quad, is_sec64, bmode_c, pbmode_c, 0, hfn_c, 0, assume_parent_no_dense, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c, NULL);
}

static inline __attribute__((always_inline)) void exec_phase0_loop_impl(
    V75Shared *sh, uint32_t a, PackedArena75 *pa, uint32_t tx_gate_pages,
    const int is_quad, const int is_sec64, const int bmode_c, const int do_pf,
    const int hfn_c, const int cmpge_c, const int flat_c, const int dense_opt_c,
    const int dense_hot_c, const int dense_ptr_c, const int lazy_bm_c, const int epoch_bm_c,
    const int pred_dense_c
) {
    const V75Workload *w = sh->w;
    const V75Op * restrict ops = w->p0_ops[a];
    const uint8_t * restrict perms = w->page_perms;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p0_len[a];
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t msg_seq = 0;
    const uint32_t b_mask = pa->bucket_mask;
    const uint32_t b_shift = pa->bucket_shift;
    const uint32_t hfn = pa->hfn;
    const uint32_t pf_dist = sh->cfg.prefetch_dist;
    const uint32_t pipe_mode = sh->cfg.pipe_mode;

    VecUndo75 undo[GNO_GT_TX_BATCH + 1u];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t slot_undos = 0, exec_rvec = 0, pf_tx_byp = 0, df_batches = 0, dh_batches = 0, dp_batches = 0, pipe_prehash_b = 0;
    uint64_t dh_hits = 0, dh_misses = 0, sparse_writes = 0, pred_ops = 0, pred_batches = 0, pe_ops = 0, comb_sbm_skips = 0;
    const int perm_elide_rt = (sh->cfg.perm_elide_pred_mode != 0u) ? 1 : 0;
    const int exec_opt75 = (sh->cfg.exec_hoist_sbm_mode != 0u) ? 1 : 0;
    uint64_t rx_k[9] __attribute__((aligned(64)));
    uint64_t rx_v[9] __attribute__((aligned(64)));
    uint32_t rx_n = 0u;
#if defined(__AVX512DQ__) && defined(__AVX512F__)
    __m512i v_rxor_asid = _mm512_setzero_si512();
#else
    uint64_t v_rxor_asid = 0ULL;
#endif
    uint64_t a_hi = (uint64_t)a << 32;
    double t_ipc = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_GT_TX_BATCH, tx++) {
        uint32_t end = base + GNO_GT_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen;
        if (do_pf && pa->dense_cnt == 0u && pa->active_pages >= tx_gate_pages) {
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, pf_dist, pipe_mode, b_mask, b_shift, hfn,
                pa, NULL, undo, rx_k, rx_v, &rx_n, &read_xor, &v_rxor_asid, exec_opt75, &exec_rvec, &faults, &df_batches, &dh_batches, &dp_batches, &pipe_prehash_b, &dh_hits, &dh_misses, &sparse_writes, &pred_ops, &pred_batches, &pe_ops, &comb_sbm_skips, perm_elide_rt,
                is_quad, 0, is_sec64, bmode_c, 0, 1, hfn_c, 0, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c);
        } else {
            if (do_pf) pf_tx_byp++;
            ulen = exec_tx_inner_impl(
                w, ops, perms, base, end, a_hi, fgran, 0u, pipe_mode, b_mask, b_shift, hfn,
                pa, NULL, undo, rx_k, rx_v, &rx_n, &read_xor, &v_rxor_asid, exec_opt75, &exec_rvec, &faults, &df_batches, &dh_batches, &dp_batches, &pipe_prehash_b, &dh_hits, &dh_misses, &sparse_writes, &pred_ops, &pred_batches, &pe_ops, &comb_sbm_skips, perm_elide_rt,
                is_quad, 0, is_sec64, bmode_c, 0, 0, hfn_c, 0, cmpge_c, flat_c, dense_opt_c, dense_hot_c, dense_ptr_c, lazy_bm_c, epoch_bm_c, pred_dense_c);
        }
        if ((tx % 10u) == 3u) {
            const int has_dense = (pa->dense_cnt != 0u);
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint32_t sex = undo[u].slot_ex;
                uint64_t rv = (sex & GNO_UNDO_EXISTED_BIT)
                    ? undo[u].old_val
                    : (flat_c ? w->root_slab[rk] : w->root_pages[pg][off]);
                if (dense_ptr_c) {
                    DensePage75 *dp = has_dense ? pa->dense_ptr[pg] : NULL;
                    if (__builtin_expect(dp != NULL, 0)) dp->vals[off] = rv;
                    else                                 pa->slab->val[sex & GNO_UNDO_SLOT_MASK] = rv;
                } else {
                    uint16_t di = has_dense ? pa->dense_slot[pg] : 0u;
                    if (__builtin_expect(di != 0u, 0)) pa->dense_pool[di - 1u].vals[off] = rv;
                    else                               pa->slab->val[sex & GNO_UNDO_SLOT_MASK] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen; ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key74(&ops[base], end - base, m);
                uint32_t cid = sh->cap_cnt[a]++;
                uint16_t cperms = ((msg_seq % 16u) == 11u) ? GNO_GT_CAP_CONSUME : (GNO_GT_CAP_R | GNO_GT_CAP_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a; sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_GT_SLICE_WORDS; sh->caps[a][cid].perms = cperms;
                sh->caps[a][cid].gen_tag = gtag; sh->caps[a][cid].revoked = 0u;

                GnoGtIpcDesc d;
                d.cap_id = cid; d.sender_asid = a; d.base_key = bk;
                d.slice_words = GNO_GT_SLICE_WORDS; d.gen_tag = gtag;
                vec_ring_push(&sh->rings[dst], &d);

                if ((msg_seq % 16u) == 5u) { sh->caps[a][cid].revoked = 1u; sh->caps[a][cid].gen_tag++; }
                ipc_comm++; msg_seq++;
            }
            t_ipc += (now_us() - ti0);
        }
    }

#if defined(__AVX512DQ__) && defined(__AVX512F__)
    if (exec_opt75) read_xor ^= hxor_m512i(v_rxor_asid);
#else
    (void)v_rxor_asid;
#endif
    for (uint32_t t = 0u; t < rx_n; t++) read_xor ^= mix64(rx_k[t]) ^ rx_v[t];
    if (dense_ptr_c && dense_opt_c) {
        uint64_t dp_writes = (comm_w + abort_w) - sparse_writes;
        if (lazy_bm_c) {
            pa->dense_epoch_fast_hits += dp_writes;
            sh->asid_dense_lazy_writes[a] += dp_writes;
            sh->asid_dense_ptr_writes[a] += dp_writes;
            sh->asid_dense_ptr_epoch_misses[a] += 0ULL;
        } else {
            pa->dense_epoch_fast_hits += (dp_writes - dh_misses);
            sh->asid_dense_ptr_writes[a] += dp_writes;
            sh->asid_dense_ptr_epoch_misses[a] += dh_misses;
        }
        sh->asid_dense_ptr_spec_batches[a] += dp_batches;
    } else {
        pa->dense_epoch_fast_hits += dh_hits;
    }
    sh->asid_pred_dense_ops[a] += pred_ops;
    sh->asid_pred_dense_batches[a] += pred_batches;
    sh->asid_perm_elide_dense_ops[a] += pe_ops;
    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_exec_read_vec[a] += exec_rvec;
    if (exec_opt75) sh->asid_exec_hoisted_vecs[a] += exec_rvec;
    sh->asid_exec_comb_sbm_skips[a] += comb_sbm_skips;
    if (flat_c) sh->asid_flat_root_reads[a] += (exec_rvec * 8ULL + (uint64_t)rx_n);
    sh->asid_pf_tx_bypassed[a] += pf_tx_byp;
    sh->asid_dense_free_tx_batches[a] += df_batches;
    sh->asid_dense_hot_spec_batches[a] += dh_batches;
    sh->asid_pipe_prehash_batches[a] += pipe_prehash_b;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_ipc_comm[a] += ipc_comm;
    sh->asid_ipc_abort[a] += ipc_abort;
    sh->asid_ipc_us[a] += t_ipc;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
}

#define DEFINE_P0_S64_BM(bname, BM_C, suf, HFN_C, CMPGE_C, FLAT_C, DENSE_OPT_C, DENSE_HOT_C, DENSE_PTR_C, LAZY_BM_C, EPOCH_BM_C, PRED_DENSE_C) \
static __attribute__((noinline)) void exec_p0_##bname##_lin_s64_pf0_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa) { exec_phase0_loop_impl(sh, a, pa, 0u, 0, 1, (BM_C), 0, (HFN_C), (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p0_##bname##_quad_s64_pf0_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa) { exec_phase0_loop_impl(sh, a, pa, 0u, 1, 1, (BM_C), 0, (HFN_C), (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p0_##bname##_lin_s64_pf1_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa, uint32_t g) { exec_phase0_loop_impl(sh, a, pa, g, 0, 1, (BM_C), 1, (HFN_C), (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); } \
static __attribute__((noinline)) void exec_p0_##bname##_quad_s64_pf1_##suf(V75Shared *sh, uint32_t a, PackedArena75 *pa, uint32_t g) { exec_phase0_loop_impl(sh, a, pa, g, 1, 1, (BM_C), 1, (HFN_C), (CMPGE_C), (FLAT_C), (DENSE_OPT_C), (DENSE_HOT_C), (DENSE_PTR_C), (LAZY_BM_C), (EPOCH_BM_C), (PRED_DENSE_C)); }

DEFINE_P0_S64_BM(b4,  (int)GNO_GT_MODE_GT_B4,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P0_S64_BM(b8,  (int)GNO_GT_MODE_GT_B8,  fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P0_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, fh, (int)GNO_GT_HASH_FIB_HIGH, 1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P0_S64_BM(b4,  (int)GNO_GT_MODE_GT_B4,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P0_S64_BM(b8,  (int)GNO_GT_MODE_GT_B8,  m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1, 1, 1)
DEFINE_P0_S64_BM(b16, (int)GNO_GT_MODE_GT_B16, m3, (int)GNO_GT_HASH_MURMUR3,  1, 1, 1, 1, 1, 1, 1, 1)

static __attribute__((noinline)) void exec_p0_gen_cf(V75Shared *sh, uint32_t a, PackedArena75 *pa, uint32_t g, int q, int dp, int cmpge, int flat, int dense_opt, int dense_hot, int dense_ptr, int lazy_bm, int epoch_bm, int pred_dense) {
    exec_phase0_loop_impl(sh, a, pa, dp ? g : 0u, q, 0, 0, dp, -1, cmpge, flat, dense_opt, dense_hot, dense_ptr, lazy_bm, epoch_bm, pred_dense);
}

static void exec_phase0_v75(V75Shared *sh, uint32_t a) {
    PackedArena75 *pa = sh->gen1_pa[a];
    uint32_t est_w = (sh->w->p0_len[a] * 60u) / 100u + 64u;
    uint32_t p0_quad = (sh->cfg.probe_step_mode == GNO_GT_PROBE_QUAD) ? 1u : 0u;
    uint32_t bmode = resolve_bmode_v75(sh, 1, NULL);
    int cmpge = (sh->cfg.cmpge_live_mode != 0u) ? 1 : 0;
    int flat  = (sh->cfg.flat_root_mode != 0u) ? 1 : 0;
    int dense_opt = (sh->cfg.dense_opt_mode != 0u) ? 1 : 0;
    int dense_hot = (sh->cfg.dense_hot_spec_mode != 0u) ? 1 : 0;
    int dense_ptr = (sh->cfg.dense_ptr_mode != 0u) ? 1 : 0;
    int lazy_bm    = (sh->cfg.lazy_dense_bm_mode != 0u) ? 1 : 0;
    int epoch_bm   = (sh->cfg.epoch_slot_bm_mode != 0u) ? 1 : 0;
    int pred_dense = (sh->cfg.pred_dense_exec_mode != 0u) ? 1 : 0;
    if (bmode == GNO_GT_MODE_GT_B16) sh->asid_b16_executed[a]++;
    if (cmpge) sh->asid_cmpge_fastpath[a]++;
    uint64_t ovf_before = pa->bucket_overflows;
    pa75_reset(pa, sh->cfg.hash_fn, est_w, sh->cfg.promote_thresh, sh->cfg.skew_mult, sh->cfg.load_factor_pct, p0_quad, bmode, (uint32_t)epoch_bm);

    uint32_t tx_gate = 0u;
    int do_pf = resolve_pf_v75(sh, &tx_gate);
    int is_sec64 = (sh->filter_gran == GNO_GT_FILTER_SECTOR64);
    uint32_t hfn = sh->cfg.hash_fn;

    if (pred_dense && lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_FIB_HIGH) {
        sh->asid_hash_fastpath[a]++;
        if (bmode == GNO_GT_MODE_GT_B16) {
            if (do_pf) { if (p0_quad) exec_p0_b16_quad_s64_pf1_fh(sh, a, pa, tx_gate); else exec_p0_b16_lin_s64_pf1_fh(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b16_quad_s64_pf0_fh(sh, a, pa); else exec_p0_b16_lin_s64_pf0_fh(sh, a, pa); }
        } else if (bmode == GNO_GT_MODE_GT_B8) {
            if (do_pf) { if (p0_quad) exec_p0_b8_quad_s64_pf1_fh(sh, a, pa, tx_gate); else exec_p0_b8_lin_s64_pf1_fh(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b8_quad_s64_pf0_fh(sh, a, pa); else exec_p0_b8_lin_s64_pf0_fh(sh, a, pa); }
        } else {
            if (do_pf) { if (p0_quad) exec_p0_b4_quad_s64_pf1_fh(sh, a, pa, tx_gate); else exec_p0_b4_lin_s64_pf1_fh(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b4_quad_s64_pf0_fh(sh, a, pa); else exec_p0_b4_lin_s64_pf0_fh(sh, a, pa); }
        }
    } else if (pred_dense && lazy_bm && epoch_bm && dense_ptr && dense_hot && dense_opt && cmpge && flat && is_sec64 && hfn == GNO_GT_HASH_MURMUR3) {
        sh->asid_hash_fastpath[a]++;
        if (bmode == GNO_GT_MODE_GT_B16) {
            if (do_pf) { if (p0_quad) exec_p0_b16_quad_s64_pf1_m3(sh, a, pa, tx_gate); else exec_p0_b16_lin_s64_pf1_m3(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b16_quad_s64_pf0_m3(sh, a, pa); else exec_p0_b16_lin_s64_pf0_m3(sh, a, pa); }
        } else if (bmode == GNO_GT_MODE_GT_B8) {
            if (do_pf) { if (p0_quad) exec_p0_b8_quad_s64_pf1_m3(sh, a, pa, tx_gate); else exec_p0_b8_lin_s64_pf1_m3(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b8_quad_s64_pf0_m3(sh, a, pa); else exec_p0_b8_lin_s64_pf0_m3(sh, a, pa); }
        } else {
            if (do_pf) { if (p0_quad) exec_p0_b4_quad_s64_pf1_m3(sh, a, pa, tx_gate); else exec_p0_b4_lin_s64_pf1_m3(sh, a, pa, tx_gate); }
            else       { if (p0_quad) exec_p0_b4_quad_s64_pf0_m3(sh, a, pa); else exec_p0_b4_lin_s64_pf0_m3(sh, a, pa); }
        }
    } else {
        sh->asid_hash_fallback[a]++;
        exec_p0_gen_cf(sh, a, pa, tx_gate, (int)p0_quad, do_pf, cmpge, flat, dense_opt, dense_hot, dense_ptr, lazy_bm, epoch_bm, pred_dense);
    }

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, pa75_total_unique_dirty(pa), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_overflows_sum, pa->bucket_overflows - ovf_before, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    uint32_t c0 = 6u + 2u * (a - 1u);
    dag_enqueue_v75(sh, a);
    dag_enqueue_v75(sh, c0);
    dag_enqueue_v75(sh, c0 + 1u);
}

#endif /* GNO_V75_EXEC_P0_H */
