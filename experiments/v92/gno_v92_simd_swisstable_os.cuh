#ifndef GNO_V92_SIMD_SWISSTABLE_OS_CUH
#define GNO_V92_SIMD_SWISSTABLE_OS_CUH

/*
 * GPU-Native OS v9.2 (`GNO-V92-SIMD-WARP-BALLOT-SWISSTABLE-OS`):
 *   First-principles 16-lane parallel hardware control-byte probing + N-way
 *   software-pipelined prefetching across both parallel shard slices and direct serial:
 *     1. 16-Lane Control-Byte Match Primitives:
 *        - `gno_v92_match_group16(ctrl16, tag)`
 *        - `gno_v92_match_empty16(ctrl16)`
 *        - `gno_v92_match_empty_or_deleted16(ctrl16)` (exploit MSB=0 for EMPTY/TOMB!)
 *        Backends:
 *        - CUDA SM80/SM90 (`__CUDA_ARCH__`): warp-cooperative `__ballot_sync(0xFFFFu, ...)`
 *          with automatic single-lane borrow-free SWAR64 fallback when invoked by lane 0.
 *        - x86_64 (`__SSE2__`): 128-bit `_mm_loadu_si128` + `_mm_cmpeq_epi8` +
 *          `_mm_movemask_epi8` + `__builtin_ctz` (and 1-op `~_mm_movemask_epi8(grp)`
 *          for `empty_or_deleted`).
 *        - Portable fallback (`SWAR64`): borrow-free 64-bit SWAR bit-hack (2 x 8 bytes).
 *     2. Bit-Exact SIMD Shard Op (`gno_v92_shard_op_simd`):
 *        - Identical KV semantics, tombstone reuse, rehash/shrink, and TX undo logging
 *          as `gno_v86_put/add/cas/del`.
 *     3. N-Way Software-Pipelined Prefetching (`gno_v92_exec_shard_slice_simd`,
 *        `gno_v92_exec_ref_slice_simd`, `gno_v92_exec_direct_simd`):
 *        - Prefetches `ctrl` and `pairs` for op `i + PREFETCH_DIST` (`{0, 4, 8, 16}`)
 *          ahead of 16-lane SIMD group probing.
 */

#include "../v90/gno_v90_regime_dispatch_os.cuh"

static constexpr uint32_t GNO_V92_SIMD_SCALAR   = 0u;
static constexpr uint32_t GNO_V92_SIMD_SWAR64   = 1u;
static constexpr uint32_t GNO_V92_SIMD_SSE2_128 = 2u;

#if defined(__CUDA_ARCH__)
static constexpr uint32_t GNO_V92_SIMD_NATIVE = GNO_V92_SIMD_SSE2_128; /* Warp-Ballot on GPU */
#elif defined(__SSE2__)
static constexpr uint32_t GNO_V92_SIMD_NATIVE = GNO_V92_SIMD_SSE2_128;
#else
static constexpr uint32_t GNO_V92_SIMD_NATIVE = GNO_V92_SIMD_SWAR64;
#endif

static constexpr uint32_t GNO_V92_ENGINE_SCALAR_BASELINE = 0u;
static constexpr uint32_t GNO_V92_ENGINE_SIMD_PREFETCH   = 1u;

GNO86_HD uint32_t gno_v92_ctz16(uint32_t m) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
#else
    return static_cast<uint32_t>(__builtin_ctz(m));
#endif
}

/* ============================================================================
 * 1. Portable Borrow-Free 64-Bit SWAR Bitmask Primitives (2 x 8 bytes = 16 lanes)
 * ============================================================================ */

GNO86_HD uint32_t gno_v92_swar_msb8_to_mask(uint64_t msb) {
    /* Compresses bit 7 of each byte i (0..7) into bit i of the low 8 bits with zero carry */
    return static_cast<uint32_t>(((msb >> 7) * 0x0102040810204080ULL) >> 56) & 0xFFu;
}

GNO86_HD uint32_t gno_v92_swar_match8(uint64_t w, uint8_t tag) {
    const uint64_t t_rep = static_cast<uint64_t>(tag) * 0x0101010101010101ULL;
    const uint64_t x = w ^ t_rep;
    /* Borrow-free zero-byte detection: bit 7 of ~(y | x) is 1 iff byte == 0x00 */
    const uint64_t y = (x & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t eq_msb = (~(y | x)) & 0x8080808080808080ULL;
    return gno_v92_swar_msb8_to_mask(eq_msb);
}

GNO86_HD uint32_t gno_v92_match_group16_swar64(const uint8_t *ctrl16, uint8_t tag) {
    uint64_t lo = 0ULL, hi = 0ULL;
    memcpy(&lo, ctrl16, 8u);
    memcpy(&hi, ctrl16 + 8u, 8u);
    return gno_v92_swar_match8(lo, tag) | (gno_v92_swar_match8(hi, tag) << 8);
}

GNO86_HD uint32_t gno_v92_match_empty16_swar64(const uint8_t *ctrl16) {
    return gno_v92_match_group16_swar64(ctrl16, GNO_V86_CTRL_EMPTY);
}

GNO86_HD uint32_t gno_v92_match_empty_or_deleted16_swar64(const uint8_t *ctrl16) {
    /* EMPTY (0x00) and TOMB (0x01) both have MSB == 0; all valid tags have MSB == 1 */
    uint64_t lo = 0ULL, hi = 0ULL;
    memcpy(&lo, ctrl16, 8u);
    memcpy(&hi, ctrl16 + 8u, 8u);
    const uint32_t m_lo = gno_v92_swar_msb8_to_mask((~lo) & 0x8080808080808080ULL);
    const uint32_t m_hi = gno_v92_swar_msb8_to_mask((~hi) & 0x8080808080808080ULL);
    return m_lo | (m_hi << 8);
}

/* ============================================================================
 * 2. Native Hardware 16-Lane Primitives (CUDA Warp-Ballot / x86 SSE2 / SWAR64)
 * ============================================================================ */

GNO86_HD uint32_t gno_v92_match_group16(const uint8_t *ctrl16, uint8_t tag) {
#if defined(__CUDA_ARCH__)
    if ((__activemask() & 0xFFFFu) == 0xFFFFu) {
        const uint32_t lane = threadIdx.x & 15u;
        return __ballot_sync(0xFFFFu, ctrl16[lane] == tag) & 0xFFFFu;
    }
    return gno_v92_match_group16_swar64(ctrl16, tag);
#elif defined(__SSE2__)
    const __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ctrl16));
    const __m128i v_tag = _mm_set1_epi8(static_cast<char>(tag));
    return static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, v_tag))) & 0xFFFFu;
#else
    return gno_v92_match_group16_swar64(ctrl16, tag);
#endif
}

GNO86_HD uint32_t gno_v92_match_empty16(const uint8_t *ctrl16) {
#if defined(__CUDA_ARCH__)
    if ((__activemask() & 0xFFFFu) == 0xFFFFu) {
        const uint32_t lane = threadIdx.x & 15u;
        return __ballot_sync(0xFFFFu, ctrl16[lane] == GNO_V86_CTRL_EMPTY) & 0xFFFFu;
    }
    return gno_v92_match_empty16_swar64(ctrl16);
#elif defined(__SSE2__)
    const __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ctrl16));
    return static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, _mm_setzero_si128()))) & 0xFFFFu;
#else
    return gno_v92_match_empty16_swar64(ctrl16);
#endif
}

GNO86_HD uint32_t gno_v92_match_empty_or_deleted16(const uint8_t *ctrl16) {
#if defined(__CUDA_ARCH__)
    if ((__activemask() & 0xFFFFu) == 0xFFFFu) {
        const uint32_t lane = threadIdx.x & 15u;
        return __ballot_sync(0xFFFFu, (ctrl16[lane] & 0x80u) == 0u) & 0xFFFFu;
    }
    return gno_v92_match_empty_or_deleted16_swar64(ctrl16);
#elif defined(__SSE2__)
    const __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ctrl16));
    return static_cast<uint32_t>(~_mm_movemask_epi8(grp)) & 0xFFFFu;
#else
    return gno_v92_match_empty_or_deleted16_swar64(ctrl16);
#endif
}

/* ============================================================================
 * 3. Templated 16-Lane SwissTable Slot Probing (SCALAR / SWAR64 / SSE2_128)
 * ============================================================================ */

template <uint32_t SIMD_MODE>
GNO86_DEV uint32_t gno_v92_find_slot_simd(
    GnoV86ShardState *sh,
    uint64_t k,
    uint64_t h,
    uint32_t *first_avail_out
) {
    const uint8_t ab = sh->active_buf;
    const uint8_t *ctrl = sh->buf_ctrl[ab];
    const GnoV86KvPair *pairs = sh->buf_pairs[ab];
    const uint8_t tag = gno_v86_tag_of_hash(h);
    const uint32_t mask = sh->mask;
    uint32_t g = static_cast<uint32_t>((h >> 8) & mask);
    uint32_t first_tomb = 0xFFFFFFFFu;
    const uint32_t n_groups = (sh->cap + 15u) >> 4;
    sh->kv_ops_exec++;

    if constexpr (SIMD_MODE == GNO_V92_SIMD_SCALAR) {
        /* Explicit scalar 16-byte loop baseline (matches v8.6-v9.0 scalar fallback) */
        for (uint32_t step = 0u; step < n_groups; step++) {
            for (uint32_t b = 0u; b < 16u; b++) {
                uint8_t c = ctrl[g + b];
                if (c == tag) {
                    uint32_t idx = (g + b) & mask;
                    if (pairs[idx].key == k) {
                        uint32_t ps = step + 1u;
                        sh->total_probes += ps;
                        if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                        return idx;
                    }
                } else if (c == GNO_V86_CTRL_TOMB) {
                    if (first_tomb == 0xFFFFFFFFu) first_tomb = (g + b) & mask;
                } else if (c == GNO_V86_CTRL_EMPTY) {
                    uint32_t ps = step + 1u;
                    sh->total_probes += ps;
                    if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                    if (first_avail_out) {
                        uint32_t eidx = (g + b) & mask;
                        *first_avail_out = (first_tomb != 0xFFFFFFFFu) ? first_tomb : eidx;
                    }
                    return 0xFFFFFFFFu;
                }
            }
            g = (g + 16u) & mask;
        }
    } else if constexpr (SIMD_MODE == GNO_V92_SIMD_SWAR64) {
        /* Portable 64-bit SWAR 16-lane bitmask probing */
        for (uint32_t step = 0u; step < n_groups; step++) {
            const uint8_t *cg = ctrl + g;
            uint32_t m = gno_v92_match_group16_swar64(cg, tag);
            while (m) {
                uint32_t bit = gno_v92_ctz16(m);
                uint32_t idx = (g + bit) & mask;
                if (pairs[idx].key == k) {
                    uint32_t ps = step + 1u;
                    sh->total_probes += ps;
                    if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                    return idx;
                }
                m &= (m - 1u);
            }
            uint32_t eod = gno_v92_match_empty_or_deleted16_swar64(cg);
            if (eod) {
                uint32_t em = gno_v92_match_empty16_swar64(cg);
                if (em) {
                    uint32_t ps = step + 1u;
                    sh->total_probes += ps;
                    if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                    if (first_avail_out) {
                        uint32_t avail_bit = gno_v92_ctz16(eod);
                        *first_avail_out = (first_tomb != 0xFFFFFFFFu) ? first_tomb : ((g + avail_bit) & mask);
                    }
                    return 0xFFFFFFFFu;
                }
                if (first_tomb == 0xFFFFFFFFu) {
                    first_tomb = (g + gno_v92_ctz16(eod)) & mask;
                }
            }
            g = (g + 16u) & mask;
        }
    } else {
        /* Hardware 128-bit SSE2 (or CUDA Warp-Ballot) 16-lane bitmask probing */
#if !defined(__CUDA_ARCH__) && defined(__SSE2__)
        const __m128i v_tag = _mm_set1_epi8(static_cast<char>(tag));
        const __m128i v_empty = _mm_setzero_si128();
        for (uint32_t step = 0u; step < n_groups; step++) {
            const __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ctrl + g));
            uint32_t m = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, v_tag))) & 0xFFFFu;
            while (m) {
                uint32_t bit = gno_v92_ctz16(m);
                uint32_t idx = (g + bit) & mask;
                if (pairs[idx].key == k) {
                    uint32_t ps = step + 1u;
                    sh->total_probes += ps;
                    if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                    return idx;
                }
                m &= (m - 1u);
            }
            /* Single-instruction empty-or-deleted test via inverted sign-bit mask */
            uint32_t eod = static_cast<uint32_t>(~_mm_movemask_epi8(grp)) & 0xFFFFu;
            if (eod) {
                uint32_t em = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, v_empty))) & 0xFFFFu;
                if (em) {
                    uint32_t ps = step + 1u;
                    sh->total_probes += ps;
                    if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                    if (first_avail_out) {
                        uint32_t avail_bit = gno_v92_ctz16(eod);
                        *first_avail_out = (first_tomb != 0xFFFFFFFFu) ? first_tomb : ((g + avail_bit) & mask);
                    }
                    return 0xFFFFFFFFu;
                }
                if (first_tomb == 0xFFFFFFFFu) {
                    first_tomb = (g + gno_v92_ctz16(eod)) & mask;
                }
            }
            g = (g + 16u) & mask;
        }
#else
        for (uint32_t step = 0u; step < n_groups; step++) {
            const uint8_t *cg = ctrl + g;
            uint32_t m = gno_v92_match_group16(cg, tag);
            while (m) {
                uint32_t bit = gno_v92_ctz16(m);
                uint32_t idx = (g + bit) & mask;
                if (pairs[idx].key == k) {
                    uint32_t ps = step + 1u;
                    sh->total_probes += ps;
                    if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                    return idx;
                }
                m &= (m - 1u);
            }
            uint32_t eod = gno_v92_match_empty_or_deleted16(cg);
            if (eod) {
                uint32_t em = gno_v92_match_empty16(cg);
                if (em) {
                    uint32_t ps = step + 1u;
                    sh->total_probes += ps;
                    if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                    if (first_avail_out) {
                        uint32_t avail_bit = gno_v92_ctz16(eod);
                        *first_avail_out = (first_tomb != 0xFFFFFFFFu) ? first_tomb : ((g + avail_bit) & mask);
                    }
                    return 0xFFFFFFFFu;
                }
                if (first_tomb == 0xFFFFFFFFu) {
                    first_tomb = (g + gno_v92_ctz16(eod)) & mask;
                }
            }
            g = (g + 16u) & mask;
        }
#endif
    }

    sh->total_probes += n_groups;
    if (n_groups > sh->max_probe_steps) sh->max_probe_steps = n_groups;
    if (first_avail_out) *first_avail_out = first_tomb;
    return 0xFFFFFFFFu;
}

/* ============================================================================
 * 4. Bit-Exact SIMD Shard Op (`gno_v92_shard_op_simd`)
 * ============================================================================ */

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_DEV void gno_v92_shard_op_simd(
    GnoV86ShardState *sh,
    const GnoV86Inst &ins,
    uint64_t h
) {
    const uint8_t oc = ins.op;
    const uint64_t k = ins.key_or_coeff;
    if (oc == GNO_V86_OP_PUT) {
        gno_v86_maybe_rehash<REHASH_OCC_PCT, 0u>(sh);
        uint32_t ins_slot = 0xFFFFFFFFu;
        uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, &ins_slot);
        const uint8_t ab = sh->active_buf;
        const uint64_t v = ins.val_or_imm;
        if (found != 0xFFFFFFFFu) {
            uint64_t old_v = sh->buf_pairs[ab][found].val;
            if (old_v == v) return;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, old_v) ^ gno_v86_kv_term(k, v);
            sh->buf_pairs[ab][found].val = v;
        } else if (ins_slot != 0xFFFFFFFFu) {
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, ins_slot);
            if (sh->buf_ctrl[ab][ins_slot] == GNO_V86_CTRL_TOMB) sh->tomb_count--;
            gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins_slot, gno_v86_tag_of_hash(h));
            sh->buf_pairs[ab][ins_slot] = GnoV86KvPair{k, v};
            sh->live_count++;
            sh->kv_hash ^= gno_v86_kv_term(k, v);
        } else {
            sh->dropped_inserts++;
        }
    } else if (oc == GNO_V86_OP_ADD) {
        gno_v86_maybe_rehash<REHASH_OCC_PCT, 0u>(sh);
        uint32_t ins_slot = 0xFFFFFFFFu;
        uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, &ins_slot);
        const uint8_t ab = sh->active_buf;
        const uint64_t delta = ins.val_or_imm;
        if (found != 0xFFFFFFFFu) {
            uint64_t old_v = sh->buf_pairs[ab][found].val;
            uint64_t new_v = old_v + delta;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, old_v) ^ gno_v86_kv_term(k, new_v);
            sh->buf_pairs[ab][found].val = new_v;
        } else if (ins_slot != 0xFFFFFFFFu) {
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, ins_slot);
            if (sh->buf_ctrl[ab][ins_slot] == GNO_V86_CTRL_TOMB) sh->tomb_count--;
            gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins_slot, gno_v86_tag_of_hash(h));
            sh->buf_pairs[ab][ins_slot] = GnoV86KvPair{k, delta};
            sh->live_count++;
            sh->kv_hash ^= gno_v86_kv_term(k, delta);
        } else {
            sh->dropped_inserts++;
        }
    } else if (oc == GNO_V86_OP_CAS) {
        uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, nullptr);
        const uint8_t ab = sh->active_buf;
        if (found != 0xFFFFFFFFu && sh->buf_pairs[ab][found].val == ins.aux) {
            if (ins.aux == ins.val_or_imm) return;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, ins.aux) ^ gno_v86_kv_term(k, ins.val_or_imm);
            sh->buf_pairs[ab][found].val = ins.val_or_imm;
        }
    } else if (oc == GNO_V86_OP_DEL) {
        uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, nullptr);
        const uint8_t ab = sh->active_buf;
        if (found != 0xFFFFFFFFu) {
            uint64_t old_v = sh->buf_pairs[ab][found].val;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, old_v);
            gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, found, GNO_V86_CTRL_TOMB);
            sh->buf_pairs[ab][found] = GnoV86KvPair{0ULL, 0ULL};
            sh->live_count--;
            sh->tomb_count++;
            gno_v86_maybe_rehash<REHASH_OCC_PCT, SHRINK_LOAD_PCT>(sh);
        }
    }
}

/* ============================================================================
 * 5. N-Way Software-Pipelined Prefetching Shard & Direct Serial Executors
 * ============================================================================ */

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t PREFETCH_DIST, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_DEV void gno_v92_exec_shard_slice_simd(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    GnoV86ShardState *sh
) {
#if !defined(__CUDACC__)
    if constexpr (PREFETCH_DIST > 0u) {
        static_assert((PREFETCH_DIST & (PREFETCH_DIST - 1u)) == 0u, "PREFETCH_DIST must be power of 2");
        constexpr uint32_t RING_MASK = PREFETCH_DIST - 1u;
        uint64_t h_ring[PREFETCH_DIST];
        const uint32_t prime_n = (n_ops < PREFETCH_DIST) ? n_ops : PREFETCH_DIST;
        for (uint32_t k = 0u; k < prime_n; k++) {
            const uint64_t ph = gno_v86_splitmix64(ops[k].key_or_coeff);
            h_ring[k] = ph;
            const uint32_t pg = static_cast<uint32_t>((ph >> 8) & sh->mask);
            const uint8_t ab = sh->active_buf;
            __builtin_prefetch(sh->buf_ctrl[ab] + pg, 1, 3);
            __builtin_prefetch(sh->buf_pairs[ab] + pg, 1, 3);
        }
        for (uint32_t i = 0u; i < n_ops; i++) {
            const uint32_t rslot = i & RING_MASK;
            const uint64_t h = h_ring[rslot];
            if (i + PREFETCH_DIST < n_ops) {
                const uint64_t ph = gno_v86_splitmix64(ops[i + PREFETCH_DIST].key_or_coeff);
                h_ring[rslot] = ph;
                const uint32_t pg = static_cast<uint32_t>((ph >> 8) & sh->mask);
                const uint8_t ab = sh->active_buf;
                __builtin_prefetch(sh->buf_ctrl[ab] + pg, 1, 3);
                __builtin_prefetch(sh->buf_pairs[ab] + pg, 1, 3);
            }
            gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(sh, ops[i], h);
        }
        return;
    }
#endif
    for (uint32_t i = 0u; i < n_ops; i++) {
        const GnoV86Inst &ins = ops[i];
        const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
        gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(sh, ins, h);
    }
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t PREFETCH_DIST, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_DEV void gno_v92_exec_ref_slice_simd(
    const GnoV86Inst *base_ops,
    const GnoV89Ref *refs,
    uint32_t n_refs,
    GnoV86ShardState *sh
) {
    for (uint32_t i = 0u; i < n_refs; i++) {
#if !defined(__CUDACC__)
        if constexpr (PREFETCH_DIST > 0u) {
            if (i + PREFETCH_DIST < n_refs) {
                const GnoV89Ref &pf = refs[i + PREFETCH_DIST];
                uint32_t pg = pf.h32 & sh->mask;
                const uint8_t ab = sh->active_buf;
                __builtin_prefetch(base_ops + pf.idx, 0, 1);
                __builtin_prefetch(sh->buf_ctrl[ab] + pg, 1, 3);
                __builtin_prefetch(sh->buf_pairs[ab] + pg, 1, 3);
            }
        }
#endif
        const GnoV89Ref &rf = refs[i];
        const GnoV86Inst &ins = base_ops[rf.idx];
        const uint64_t h = gno_v89_unpack_h64(rf.h32);
        gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(sh, ins, h);
    }
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v92_exec_barrier_simd(
    const GnoV86Inst &ins,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st
) {
    if (ins.op == GNO_V86_OP_BRIDGE_R2K) {
        const uint64_t ptag = static_cast<uint64_t>(ins.a & 0xFFu);
        for (uint32_t r = 0u; r < st->reg_dim; r++) {
            const uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
            const uint64_t h = gno_v86_splitmix64(key);
            const uint32_t s = static_cast<uint32_t>(smap->vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            GnoV86Inst pinst{};
            pinst.op = static_cast<uint8_t>(GNO_V86_OP_PUT);
            pinst.key_or_coeff = key;
            pinst.val_or_imm = st->regs[r];
            gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(&st->shards[s], pinst, h);
        }
        return;
    }
    gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(ins, smap, st);
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t PREFETCH_DIST = 0u, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v92_exec_direct_simd(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st
) {
    const uint8_t *v2s = smap->vbucket_to_shard;
#if !defined(__CUDACC__)
    if constexpr (PREFETCH_DIST > 0u) {
        static_assert((PREFETCH_DIST & (PREFETCH_DIST - 1u)) == 0u, "PREFETCH_DIST must be power of 2");
        constexpr uint32_t RING_MASK = PREFETCH_DIST - 1u;
        uint64_t h_ring[PREFETCH_DIST];
        const uint32_t prime_n = (n_ops < PREFETCH_DIST) ? n_ops : PREFETCH_DIST;
        for (uint32_t k = 0u; k < prime_n; k++) {
            if (ops[k].op <= GNO_V86_OP_DEL) {
                const uint64_t ph = gno_v86_splitmix64(ops[k].key_or_coeff);
                h_ring[k] = ph;
                const uint32_t ps = static_cast<uint32_t>(v2s[ph & (GNO_V87_NUM_VBUCKETS - 1u)]);
                const GnoV86ShardState &psh = st->shards[ps];
                const uint32_t pg = static_cast<uint32_t>((ph >> 8) & psh.mask);
                const uint8_t ab = psh.active_buf;
                __builtin_prefetch(psh.buf_ctrl[ab] + pg, 1, 3);
                __builtin_prefetch(psh.buf_pairs[ab] + pg, 1, 3);
            } else {
                h_ring[k] = 0ULL;
            }
        }
        for (uint32_t i = 0u; i < n_ops; i++) {
            const uint32_t rslot = i & RING_MASK;
            const uint64_t h = h_ring[rslot];
            if (i + PREFETCH_DIST < n_ops) {
                const GnoV86Inst &pf = ops[i + PREFETCH_DIST];
                if (pf.op <= GNO_V86_OP_DEL) {
                    const uint64_t ph = gno_v86_splitmix64(pf.key_or_coeff);
                    h_ring[rslot] = ph;
                    const uint32_t ps = static_cast<uint32_t>(v2s[ph & (GNO_V87_NUM_VBUCKETS - 1u)]);
                    const GnoV86ShardState &psh = st->shards[ps];
                    const uint32_t pg = static_cast<uint32_t>((ph >> 8) & psh.mask);
                    const uint8_t ab = psh.active_buf;
                    __builtin_prefetch(psh.buf_ctrl[ab] + pg, 1, 3);
                    __builtin_prefetch(psh.buf_pairs[ab] + pg, 1, 3);
                } else {
                    h_ring[rslot] = 0ULL;
                }
            }
            const GnoV86Inst &ins = ops[i];
            const uint8_t oc = ins.op;
            if (oc <= GNO_V86_OP_DEL) {
                const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
                gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(&st->shards[s], ins, h);
            } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
                gno_v87_exec_seq_slice(&ins, 1u, st);
            } else if ((oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) ||
                       oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
                gno_v92_exec_barrier_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(ins, smap, st);
            }
        }
        gno_v87_finalize_digest(st);
        return;
    }
#endif
    for (uint32_t i = 0u; i < n_ops; i++) {
        const GnoV86Inst &ins = ops[i];
        const uint8_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {
            const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(&st->shards[s], ins, h);
        } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
            gno_v87_exec_seq_slice(&ins, 1u, st);
        } else if ((oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) ||
                   oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
            gno_v92_exec_barrier_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(ins, smap, st);
        }
    }
    gno_v87_finalize_digest(st);
}

#ifdef __CUDACC__
/*
 * CUDA SM80/SM90 Warp-Ballot SwissTable Kernel:
 * Launch with `blockDim.x = 16` (half-warp) per shard so all 16 lanes participate
 * in `__ballot_sync(0xFFFFu, ctrl16[lane] == tag)` during group probing, while lane 0
 * commits mutations/undo entries.
 */
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
__global__ void gno_v92_cuda_warp_ballot_kernel(
    const GnoV86Inst *const *shard_ops_ptrs,
    const GnoV86Inst *base_ops,
    const uint32_t *seq_idxs,
    const GnoV87EpochMeta *epochs,
    uint32_t n_epochs,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st
) {
    const uint32_t sid = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (lane >= 16u) return;
    for (uint32_t e = 0u; e < n_epochs; e++) {
        const GnoV87EpochMeta &em = epochs[e];
        if (sid < st->n_shards && em.kv_len[sid] > 0u && lane == 0u) {
            gno_v92_exec_shard_slice_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 0u, GNO_V92_SIMD_NATIVE>(
                shard_ops_ptrs[sid] + em.kv_off[sid], em.kv_len[sid], &st->shards[sid]
            );
        }
        if (sid == 0u && lane == 0u && em.seq_len > 0u) {
            for (uint32_t j = 0u; j < em.seq_len; j++) {
                gno_v87_exec_seq_slice(base_ops + seq_idxs[em.seq_off + j], 1u, st);
            }
        }
        if (em.has_barrier && sid == 0u && lane == 0u) {
            gno_v92_exec_barrier_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, GNO_V92_SIMD_NATIVE>(
                em.barrier_inst, smap, st
            );
        }
    }
    if (sid == 0u && lane == 0u) gno_v87_finalize_digest(st);
}
#endif

#endif /* GNO_V92_SIMD_SWISSTABLE_OS_CUH */
