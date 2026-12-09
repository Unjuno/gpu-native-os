static inline __attribute__((always_inline)) void pa71_mark_insert_meta(
    PackedArena72 *a, ExecMeta65 *em, uint32_t slot, uint32_t pg, uint32_t off,
    const V76Workload *w, const PackedArena72 *parent_pa, uint32_t filter_gran
) {
    a->dirty_slots[a->count++] = slot;
    a->epoch_bm[slot >> 6u] |= (1ULL << (slot & 63u));
    a->epoch_slots[a->epoch_cnt++] = slot;
    uint32_t pe = ++em->epoch_cnt;
    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
    uint64_t pbit = 1ULL << (pg & 63u);
    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
        a->page_dirty_bm[pg >> 6] |= pbit;
        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
    }
    if (__builtin_expect(filter_gran == GNO_V76_FILTER_SECTOR64, 1)) {
        a->sector_bm[pg] |= (1ULL << (off >> 3));
    } else if (filter_gran == GNO_V76_FILTER_LINE128) {
        a->sector_bm[pg] |= (1ULL << (off >> 4));
    }
    uint32_t pd = ++em->dirty_cnt;
    if (pd == 1u) a->active_pages++;
    a->total_dirty_est++;
    if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
    if (__builtin_expect(should_promote_v76(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult), 0)) {
        pa71_promote_page(a, pg, w, parent_pa);
    }
}

static inline __attribute__((always_inline)) uint32_t pa71_exec_put_impl(
    PackedArena72 *a, uint32_t rk, uint64_t val, const V76Workload *w,
    const PackedArena72 *parent_pa, uint32_t filter_gran,
    int *existed, uint64_t *old_val, const int is_quad, const int ways16
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    ExecMeta65 *em = &a->emeta[pg];
    if (__builtin_expect(a->dense_cnt != 0u, 0)) {
        if (a->dense_write_fast) {
            DensePage65 *dp = (DensePage65 *)a->dense_ptrs[pg];
            if (dp != NULL) {
                *existed = 1;
                *old_val = dp->vals[off];
                dp->vals[off] = val;
                uint32_t w_idx = off >> 6u;
                uint32_t b_sh  = off & 63u;
                uint64_t bit   = 1ULL << b_sh;
                uint64_t old_d = dp->dirty_bm[w_idx];
                uint32_t new_d = (uint32_t)((~old_d >> b_sh) & 1ULL);
                dp->dirty_bm[w_idx] = old_d | bit;
                dp->dirty_cnt += new_d;
                a->total_dirty_est += new_d;
                if (dp->dirty_cnt > a->max_pg_dirty) a->max_pg_dirty = dp->dirty_cnt;
                uint64_t old_e = dp->epoch_bm[w_idx];
                uint32_t new_e = (uint32_t)((~old_e >> b_sh) & 1ULL);
                dp->epoch_bm[w_idx] = old_e | bit;
                dp->epoch_cnt += new_e;
                if (dp->epoch_cnt > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = dp->epoch_cnt;
                return UINT32_MAX;
            }
        } else {
            uint32_t di = em->dense_idx_p1;
            if (di != 0u) {
                DensePage65 *dp = &a->dense_pool[di - 1u];
                *existed = 1;
                *old_val = dp->vals[off];
                dp->vals[off] = val;
                uint64_t bit = 1ULL << (off & 63u);
                if (!(dp->dirty_bm[off >> 6] & bit)) {
                    dp->dirty_bm[off >> 6] |= bit;
                    dp->dirty_cnt++;
                    a->total_dirty_est++;
                    if (dp->dirty_cnt > a->max_pg_dirty) a->max_pg_dirty = dp->dirty_cnt;
                }
                if (!(dp->epoch_bm[off >> 6] & bit)) {
                    dp->epoch_bm[off >> 6] |= bit;
                    dp->epoch_cnt++;
                    if (dp->epoch_cnt > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = dp->epoch_cnt;
                }
                return UINT32_MAX;
            }
        }
    }

    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v76(rk, b_mask, a->hfn, ways16);
    uint32_t step = 1u;
    uint32_t *keys = a->keys;
    uint64_t *vals = a->vals;

    if (ways16) {
#if defined(__AVX512F__)
        if (a->bucket_cnt_fast) {
            const __m512i v_target = _mm512_set1_epi32((int)target);
            while (1) {
                uint32_t base = b_idx << 4u;
                uint8_t cnt = a->bucket_cnt[b_idx];
                if (cnt == 0u) {
                    keys[base] = target;
                    vals[base] = val;
                    a->bucket_cnt[b_idx] = 1u;
                    *existed = 0;
                    pa71_mark_insert_meta(a, em, base, pg, off, w, parent_pa, filter_gran);
                    return base;
                }
                __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
                __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
                if (hit) {
                    uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)hit);
                    *existed = 1;
                    *old_val = vals[slot];
                    vals[slot] = val;
                    uint64_t ebit = 1ULL << (slot & 63u);
                    if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                        a->epoch_bm[slot >> 6u] |= ebit;
                        a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot;
                }
                if (__builtin_expect(cnt < 16u, 1)) {
                    uint32_t slot = base + (uint32_t)cnt;
                    keys[slot] = target;
                    vals[slot] = val;
                    a->bucket_cnt[b_idx] = (uint8_t)(cnt + 1u);
                    *existed = 0;
                    pa71_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                    return slot;
                }
                a->bucket_overflows++;
                a->has_overflow = 1u;
                a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
                if (is_quad) b_idx = (b_idx + step++) & b_mask;
                else         b_idx = (b_idx + 1u) & b_mask;
            }
        }
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_V76_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)hit);
                *existed = 1;
                *old_val = vals[slot];
                vals[slot] = val;
                uint64_t ebit = 1ULL << (slot & 63u);
                if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                    a->epoch_bm[slot >> 6u] |= ebit;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != 0xFFFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
                uint32_t slot = base + lane;
                keys[slot] = target;
                vals[slot] = val;
                *existed = 0;
                pa71_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V76_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m256i v0 = _mm256_load_si256((const __m256i *)(keys + base));
            __m256i v1 = _mm256_load_si256((const __m256i *)(keys + base + 8u));
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            unsigned hit = (unsigned)h0 | ((unsigned)h1 << 8u);
            if (hit) {
                uint32_t slot = base + (uint32_t)__builtin_ctz(hit);
                *existed = 1;
                *old_val = vals[slot];
                vals[slot] = val;
                uint64_t ebit = 1ULL << (slot & 63u);
                if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                    a->epoch_bm[slot >> 6u] |= ebit;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            unsigned l0 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            unsigned l1 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            unsigned live = l0 | (l1 << 8u);
            if (__builtin_expect(live != 0xFFFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((~live) & 0xFFFFu);
                uint32_t slot = base + lane;
                keys[slot] = target;
                vals[slot] = val;
                *existed = 0;
                pa71_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 4u;
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t slot = base + lane;
                uint32_t kg = keys[slot];
                if (kg == target) {
                    *existed = 1;
                    *old_val = vals[slot];
                    vals[slot] = val;
                    uint64_t ebit = 1ULL << (slot & 63u);
                    if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                        a->epoch_bm[slot >> 6u] |= ebit;
                        a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot;
                }
                if ((kg & ~GNO_V76_KEY_MASK) != g_hi) {
                    keys[slot] = target;
                    vals[slot] = val;
                    *existed = 0;
                    pa71_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                    return slot;
                }
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
#if defined(__AVX2__)
        if (a->bucket_cnt_fast) {
            const __m256i v_target = _mm256_set1_epi32((int)target);
            while (1) {
                uint32_t base = b_idx << 3u;
                uint8_t cnt = a->bucket_cnt[b_idx];
                if (cnt == 0u) {
                    keys[base] = target;
                    vals[base] = val;
                    a->bucket_cnt[b_idx] = 1u;
                    *existed = 0;
                    pa71_mark_insert_meta(a, em, base, pg, off, w, parent_pa, filter_gran);
                    return base;
                }
                __m256i v_kg = _mm256_load_si256((const __m256i *)(keys + base));
                int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
                if (hit) {
                    uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)hit);
                    *existed = 1;
                    *old_val = vals[slot];
                    vals[slot] = val;
                    uint64_t ebit = 1ULL << (slot & 63u);
                    if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                        a->epoch_bm[slot >> 6u] |= ebit;
                        a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot;
                }
                if (__builtin_expect(cnt < 8u, 1)) {
                    uint32_t slot = base + (uint32_t)cnt;
                    keys[slot] = target;
                    vals[slot] = val;
                    a->bucket_cnt[b_idx] = (uint8_t)(cnt + 1u);
                    *existed = 0;
                    pa71_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                    return slot;
                }
                a->bucket_overflows++;
                a->has_overflow = 1u;
                a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
                if (is_quad) b_idx = (b_idx + step++) & b_mask;
                else         b_idx = (b_idx + 1u) & b_mask;
            }
        }
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V76_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 3u;
            __m256i v_kg = _mm256_load_si256((const __m256i *)(keys + base));
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)hit);
                *existed = 1;
                *old_val = vals[slot];
                vals[slot] = val;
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
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFu));
                uint32_t slot = base + lane;
                keys[slot] = target;
                vals[slot] = val;
                *existed = 0;
                pa71_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 3u;
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t slot = base + lane;
                uint32_t kg = keys[slot];
                if (kg == target) {
                    *existed = 1;
                    *old_val = vals[slot];
                    vals[slot] = val;
                    uint64_t ebit = 1ULL << (slot & 63u);
                    if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                        a->epoch_bm[slot >> 6u] |= ebit;
                        a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot;
                }
                if ((kg & ~GNO_V76_KEY_MASK) != g_hi) {
                    keys[slot] = target;
                    vals[slot] = val;
                    *existed = 0;
                    pa71_mark_insert_meta(a, em, slot, pg, off, w, parent_pa, filter_gran);
                    return slot;
                }
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

#if defined(__AVX512F__)
static inline __attribute__((always_inline)) uint32_t pa73_exec_put_knuth16_s64_impl(
    PackedArena72 *a, uint32_t rk, uint64_t val, const V76Workload *w,
    const PackedArena72 *parent_pa, int *existed, uint64_t *old_val,
    const int is_quad, const __m512i v_gmask, const __m512i v_ghi
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    ExecMeta65 *em = &a->emeta[pg];
    uint32_t target = a->gen_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = ((rk * 2654435761u) >> 4u) & b_mask;
    uint32_t step = 1u;
    uint32_t *keys = a->keys;
    uint64_t *vals = a->vals;
    const __m512i v_target = _mm512_set1_epi32((int)target);
    while (1) {
        uint32_t base = b_idx << 4u;
        __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
        __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
        if (hit) {
            uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)hit);
            *existed = 1;
            *old_val = vals[slot];
            vals[slot] = val;
            uint64_t ebit = 1ULL << (slot & 63u);
            if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                a->epoch_bm[slot >> 6u] |= ebit;
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++em->epoch_cnt;
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            }
            return slot;
        }
        __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
        if (__builtin_expect(live != 0xFFFFu, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
            uint32_t slot = base + lane;
            keys[slot] = target;
            vals[slot] = val;
            *existed = 0;
            a->dirty_slots[a->count++] = slot;
            a->epoch_bm[slot >> 6u] |= (1ULL << (slot & 63u));
            a->epoch_slots[a->epoch_cnt++] = slot;
            uint32_t pe = ++em->epoch_cnt;
            if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            uint64_t pbit = 1ULL << (pg & 63u);
            if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                a->page_dirty_bm[pg >> 6] |= pbit;
                a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
            }
            a->sector_bm[pg] |= (1ULL << (off >> 3));
            uint32_t pd = ++em->dirty_cnt;
            if (pd == 1u) a->active_pages++;
            a->total_dirty_est++;
            if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
            if (__builtin_expect(should_promote_v76(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult), 0)) {
                pa71_promote_page(a, pg, w, parent_pa);
            }
            return slot;
        }
        a->bucket_overflows++;
        a->has_overflow = 1u;
        a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
}
#endif

static inline __attribute__((always_inline)) void pa71_rec_put_impl(
    PackedArena72 *a, uint32_t rk, uint64_t val, uint32_t filter_gran, const int is_quad, const int ways16
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v76(rk, b_mask, a->hfn, ways16);
    uint32_t step = 1u;
    uint32_t *keys = a->keys;
    uint64_t *vals = a->vals;

    if (a->bucket_cnt_fast) {
        const uint32_t shift_w = ways16 ? 4u : 3u;
        const uint8_t  lim_w   = ways16 ? 16u : 8u;
#if defined(__AVX512F__)
        const __m512i v_t16 = _mm512_set1_epi32((int)target);
#endif
#if defined(__AVX2__)
        const __m256i v_t8  = _mm256_set1_epi32((int)target);
#endif
        while (1) {
            uint32_t base = b_idx << shift_w;
            uint8_t cnt = a->bucket_cnt[b_idx];
            if (cnt > 0u) {
                if (ways16) {
#if defined(__AVX512F__)
                    __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
                    __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_t16);
                    if (hit) { vals[base + (uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
#endif
                } else {
#if defined(__AVX2__)
                    __m256i v_kg = _mm256_load_si256((const __m256i *)(keys + base));
                    int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_t8)));
                    if (hit) { vals[base + (uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
#endif
                }
            }
            if (__builtin_expect(cnt < lim_w, 1)) {
                uint32_t slot = base + (uint32_t)cnt;
                keys[slot] = target;
                vals[slot] = val;
                a->bucket_cnt[b_idx] = (uint8_t)(cnt + 1u);
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (__builtin_expect(filter_gran == GNO_V76_FILTER_SECTOR64, 1)) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_V76_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
    }

    if (ways16) {
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_V76_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                vals[base + (uint32_t)__builtin_ctz((unsigned)hit)] = val;
                return;
            }
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != 0xFFFFu, 1)) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
                keys[slot] = target;
                vals[slot] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (__builtin_expect(filter_gran == GNO_V76_FILTER_SECTOR64, 1)) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_V76_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V76_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m256i v0 = _mm256_load_si256((const __m256i *)(keys + base));
            __m256i v1 = _mm256_load_si256((const __m256i *)(keys + base + 8u));
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            unsigned hit = (unsigned)h0 | ((unsigned)h1 << 8u);
            if (hit) {
                vals[base + (uint32_t)__builtin_ctz(hit)] = val;
                return;
            }
            unsigned l0 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            unsigned l1 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            unsigned live = l0 | (l1 << 8u);
            if (__builtin_expect(live != 0xFFFFu, 1)) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((~live) & 0xFFFFu);
                keys[slot] = target;
                vals[slot] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (__builtin_expect(filter_gran == GNO_V76_FILTER_SECTOR64, 1)) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_V76_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 4u;
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t slot = base + lane;
                uint32_t kg = keys[slot];
                if (kg == target) { vals[slot] = val; return; }
                if ((kg & ~GNO_V76_KEY_MASK) != g_hi) {
                    keys[slot] = target; vals[slot] = val;
                    uint32_t pg = rk >> 9;
                    uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                        a->page_dirty_bm[pg >> 6] |= pbit;
                        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                    }
                    if (filter_gran == GNO_V76_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_V76_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
#if defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V76_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 3u;
            __m256i v_kg = _mm256_load_si256((const __m256i *)(keys + base));
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                vals[base + (uint32_t)__builtin_ctz((unsigned)hit)] = val;
                return;
            }
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFu));
                keys[slot] = target;
                vals[slot] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (__builtin_expect(filter_gran == GNO_V76_FILTER_SECTOR64, 1)) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_V76_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 3u;
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t slot = base + lane;
                uint32_t kg = keys[slot];
                if (kg == target) { vals[slot] = val; return; }
                if ((kg & ~GNO_V76_KEY_MASK) != g_hi) {
                    keys[slot] = target; vals[slot] = val;
                    uint32_t pg = rk >> 9;
                    uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                        a->page_dirty_bm[pg >> 6] |= pbit;
                        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                    }
                    if (filter_gran == GNO_V76_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_V76_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}


static inline __attribute__((always_inline)) void pa71_rec_put_seg0_impl(
    PackedArena72 *a, uint32_t rk, uint64_t val, uint32_t filter_gran, const int is_quad, const int ways16
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v76(rk, b_mask, a->hfn, ways16);
    uint32_t step = 1u;
    uint32_t *keys = a->keys;
    uint64_t *vals = a->vals;

    if (a->bucket_cnt_fast) {
        const uint32_t shift_w = ways16 ? 4u : 3u;
        const uint8_t  lim_w   = ways16 ? 16u : 8u;
        while (1) {
            uint8_t cnt = a->bucket_cnt[b_idx];
            if (__builtin_expect(cnt < lim_w, 1)) {
                uint32_t slot = (b_idx << shift_w) + (uint32_t)cnt;
                keys[slot] = target;
                vals[slot] = val;
                a->bucket_cnt[b_idx] = (uint8_t)(cnt + 1u);
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (__builtin_expect(filter_gran == GNO_V76_FILTER_SECTOR64, 1)) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_V76_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
    }

    if (ways16) {
#if defined(__AVX512F__)
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_V76_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m512i v_kg = _mm512_load_si512((const void *)(keys + base));
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != 0xFFFFu, 1)) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
                keys[slot] = target;
                vals[slot] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (__builtin_expect(filter_gran == GNO_V76_FILTER_SECTOR64, 1)) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_V76_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V76_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m256i v0 = _mm256_load_si256((const __m256i *)(keys + base));
            __m256i v1 = _mm256_load_si256((const __m256i *)(keys + base + 8u));
            unsigned l0 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            unsigned l1 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            unsigned live = l0 | (l1 << 8u);
            if (__builtin_expect(live != 0xFFFFu, 1)) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((~live) & 0xFFFFu);
                keys[slot] = target;
                vals[slot] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (__builtin_expect(filter_gran == GNO_V76_FILTER_SECTOR64, 1)) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_V76_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 4u;
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t slot = base + lane;
                if ((keys[slot] & ~GNO_V76_KEY_MASK) != g_hi) {
                    keys[slot] = target; vals[slot] = val;
                    uint32_t pg = rk >> 9;
                    uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                        a->page_dirty_bm[pg >> 6] |= pbit;
                        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                    }
                    if (filter_gran == GNO_V76_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_V76_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
#if defined(__AVX2__)
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_V76_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 3u;
            __m256i v_kg = _mm256_load_si256((const __m256i *)(keys + base));
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) {
                uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFu));
                keys[slot] = target;
                vals[slot] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (__builtin_expect(filter_gran == GNO_V76_FILTER_SECTOR64, 1)) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_V76_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 3u;
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t slot = base + lane;
                if ((keys[slot] & ~GNO_V76_KEY_MASK) != g_hi) {
                    keys[slot] = target; vals[slot] = val;
                    uint32_t pg = rk >> 9;
                    uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                        a->page_dirty_bm[pg >> 6] |= pbit;
                        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                    }
                    if (filter_gran == GNO_V76_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_V76_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            a->has_overflow = 1u;
            a->overflow_bm[b_idx >> 6u] |= (1ULL << (b_idx & 63u));
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

static inline uint32_t pa71_total_unique_dirty(const PackedArena72 *pa) {
    uint32_t total = 0;
    if (pa->dense_cnt == 0u) return pa->count;
    for (uint32_t i = 0; i < pa->count; i++) {
        uint32_t s = pa->dirty_slots[i];
        uint32_t rk = pa->keys[s] & GNO_V76_KEY_MASK;
        if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) total++;
    }
    for (uint32_t i = 0; i < pa->dense_cnt; i++) total += pa->dense_pool[i].dirty_cnt;
    return total;
}

/* Lock-free segmented IPC descriptor ring */
typedef struct Kv16RingSeg {
    GnoV76IpcDesc      *descs;
    uint32_t            count;
    struct Kv16RingSeg *next;
} Kv16RingSeg;

typedef struct {
    Kv16RingSeg *head;
    Kv16RingSeg *tail;
    uint32_t     seg_cap;
} Kv16Ring;

static void kv16_ring_init(Kv16Ring *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    Kv16RingSeg *s = (Kv16RingSeg *)calloc(1, sizeof(Kv16RingSeg));
    s->descs = (GnoV76IpcDesc *)malloc(r->seg_cap * sizeof(GnoV76IpcDesc));
    r->head = r->tail = s;
}

static inline void kv16_ring_push(Kv16Ring *r, const GnoV76IpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        Kv16RingSeg *ns = (Kv16RingSeg *)calloc(1, sizeof(Kv16RingSeg));
        ns->descs = (GnoV76IpcDesc *)malloc(r->seg_cap * sizeof(GnoV76IpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}

static void kv16_ring_free(Kv16Ring *r) {
    Kv16RingSeg *s = r->head;
    while (s) {
        Kv16RingSeg *nx = s->next;
        free(s->descs); free(s);
        s = nx;
    }
}

/* Zero-Allocation Persistent Checkpoint Slab */
typedef struct {
    uint32_t raw_key;
    uint64_t val;
} Kv16CkptRec;

typedef struct {
    Kv16CkptRec *recs;
    uint32_t     len;
    int          heap_owned;
} Kv16CkptSeg;

typedef struct {
    Kv16CkptSeg  segs[GNO_V76_NUM_CKPTS + 1u];
    uint32_t     num_segs;
    uint32_t     total_recs;
    uint32_t     max_pg_dirty_hint;
    uint32_t     active_pages_hint;
    uint64_t     compactions;
    uint64_t     written_bytes;
    uint64_t     alloc_calls;
    Kv16CkptRec *slab_base;
    uint32_t     slab_cap;
    uint32_t     slab_used;
} Kv16CkptChain;

static void kv16_ckpt_reset_chain(Kv16CkptChain *c) {
    for (uint32_t i = 0; i < c->num_segs; i++) {
        if (c->segs[i].heap_owned) free(c->segs[i].recs);
    }
    c->num_segs = 0;
    c->total_recs = 0;
    c->max_pg_dirty_hint = 0;
    c->active_pages_hint = 0;
    c->slab_used = 0;
}

static inline Kv16CkptRec *kv16_ckpt_alloc(Kv16CkptChain *c, uint32_t count, int *out_heap) {
    uint32_t n = count ? count : 1u;
    if (__builtin_expect(c->slab_base != NULL && (c->slab_used + n) <= c->slab_cap, 1)) {
        Kv16CkptRec *p = c->slab_base + c->slab_used;
        c->slab_used += n;
        *out_heap = 0;
        return p;
    }
    c->alloc_calls++;
    *out_heap = 1;
    return (Kv16CkptRec *)malloc(n * sizeof(Kv16CkptRec));
}

static void kv16_ckpt_emit(Kv16CkptChain *c, PackedArena72 *pa, uint32_t rho_thresh_pct, uint32_t ckpt_pf) {
    uint32_t k_unique = 0, k_epoch = 0;
    if (pa->dense_cnt == 0u) {
        k_unique = pa->count;
        k_epoch = pa->epoch_cnt;
    } else {
        for (uint32_t i = 0; i < pa->count; i++) {
            uint32_t s = pa->dirty_slots[i];
            uint32_t rk = pa->keys[s] & GNO_V76_KEY_MASK;
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_unique++;
        }
        for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
            uint32_t s = pa->epoch_slots[i];
            uint32_t rk = pa->keys[s] & GNO_V76_KEY_MASK;
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_epoch++;
        }
        for (uint32_t i = 0; i < pa->dense_cnt; i++) {
            DensePage65 *dp = &pa->dense_pool[i];
            k_unique += dp->dirty_cnt;
            k_epoch += dp->epoch_cnt;
        }
    }

    uint32_t prosp = c->total_recs + k_epoch;
    uint32_t rho_pct = (k_unique > 0u) ? (uint32_t)(((uint64_t)prosp * 100ULL) / (uint64_t)k_unique) : 100u;
    int do_compact = (c->total_recs > 0u && rho_pct >= rho_thresh_pct);

    if (do_compact) {
        kv16_ckpt_reset_chain(c);
        int heap_owned = 0;
        Kv16CkptRec *buf = kv16_ckpt_alloc(c, k_unique, &heap_owned);
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->count; i++) {
                if (ckpt_pf && (i + 4u) < pa->count) {
                    uint32_t ns = pa->dirty_slots[i + 4u];
                    __builtin_prefetch(&pa->keys[ns], 0, 1);
                    __builtin_prefetch(&pa->vals[ns], 0, 1);
                }
                uint32_t s = pa->dirty_slots[i];
                buf[idx].raw_key = pa->keys[s] & GNO_V76_KEY_MASK;
                buf[idx].val = pa->vals[s];
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t s = pa->dirty_slots[i];
                uint32_t rk = pa->keys[s] & GNO_V76_KEY_MASK;
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    buf[idx].raw_key = rk; buf[idx].val = pa->vals[s]; idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage65 *dp = &pa->dense_pool[i];
                for (uint32_t b = 0; b < 8u; b++) {
                    uint64_t m = dp->dirty_bm[b];
                    while (m) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(m);
                        uint32_t off = (b << 6) | bit;
                        buf[idx].raw_key = (pg << 9) | off; buf[idx].val = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->segs[0].recs = buf; c->segs[0].len = idx; c->segs[0].heap_owned = heap_owned;
        c->num_segs = 1u; c->total_recs = idx;
        c->max_pg_dirty_hint = pa->max_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->compactions++;
        c->written_bytes += (uint64_t)idx * 16ULL;
    } else {
        int heap_owned = 0;
        Kv16CkptRec *buf = kv16_ckpt_alloc(c, k_epoch, &heap_owned);
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                if (ckpt_pf && (i + 4u) < pa->epoch_cnt) {
                    uint32_t ns = pa->epoch_slots[i + 4u];
                    __builtin_prefetch(&pa->keys[ns], 0, 1);
                    __builtin_prefetch(&pa->vals[ns], 0, 1);
                }
                uint32_t s = pa->epoch_slots[i];
                buf[idx].raw_key = pa->keys[s] & GNO_V76_KEY_MASK;
                buf[idx].val = pa->vals[s];
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t s = pa->epoch_slots[i];
                uint32_t rk = pa->keys[s] & GNO_V76_KEY_MASK;
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    buf[idx].raw_key = rk; buf[idx].val = pa->vals[s]; idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage65 *dp = &pa->dense_pool[i];
                if (dp->epoch_cnt == 0u) continue;
                for (uint32_t b = 0; b < 8u; b++) {
                    uint64_t m = dp->epoch_bm[b];
                    while (m) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(m);
                        uint32_t off = (b << 6) | bit;
                        buf[idx].raw_key = (pg << 9) | off; buf[idx].val = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->segs[c->num_segs].recs = buf; c->segs[c->num_segs].len = idx; c->segs[c->num_segs].heap_owned = heap_owned;
        c->num_segs++;
        c->total_recs += idx;
        c->max_pg_dirty_hint += pa->max_epoch_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->written_bytes += (uint64_t)idx * 16ULL;
    }

    if (pa->epoch_cnt > 0u) {
        pa71_clear_epoch_bm(pa);
        for (uint32_t i = 0; i < pa->touched_cnt; i++) {
            pa->emeta[pa->touched_pages[i]].epoch_cnt = 0u;
        }
    }
    pa->max_epoch_pg_dirty = 0;
    for (uint32_t i = 0; i < pa->dense_cnt; i++) {
        DensePage65 *dp = &pa->dense_pool[i];
        memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
        dp->epoch_cnt = 0;
    }
}

typedef struct {
    const V76Workload *w;
    GnoV76Config       cfg;
    uint32_t           mode;
    uint32_t           filter_gran;
    uint32_t           ways16;
    PackedArena72     *gen1_pa[GNO_V76_GEN1_END];
    GnoV76CapEntry    *caps[GNO_V76_GEN1_END];
    uint32_t           cap_cnt[GNO_V76_GEN1_END];
    Kv16Ring           rings[GNO_V76_NUM_ASIDS];
    Kv16CkptChain      chains[GNO_V76_NUM_ASIDS];

    uint32_t           dag_q[32];
    _Atomic uint32_t   dag_ready[32];
    _Atomic uint32_t   dag_head;
    _Atomic uint32_t   dag_tail;
    _Atomic uint32_t   dag_done;
    _Atomic uint64_t   p0_dirty_sum;
    _Atomic uint64_t   p0_active_pages_sum;
    _Atomic uint32_t   p0_done_cnt;

    _Atomic uint32_t   rec_next_asid;
    uint64_t           asid_rec_xor[GNO_V76_NUM_ASIDS];
    uint64_t           asid_rec_promoted[GNO_V76_NUM_ASIDS];
    uint64_t           asid_pass0_skips[GNO_V76_NUM_ASIDS];
    uint64_t           asid_filter_ipc_skips[GNO_V76_NUM_ASIDS];
    uint64_t           asid_filter_rec_skips[GNO_V76_NUM_ASIDS];
    uint64_t           asid_slot_undos[GNO_V76_NUM_ASIDS];
    uint64_t           asid_adaptive_quad[GNO_V76_NUM_ASIDS];

    uint64_t asid_read_xor[GNO_V76_NUM_ASIDS];
    uint64_t asid_ipc_xor[GNO_V76_NUM_ASIDS];
    uint64_t asid_faults[GNO_V76_NUM_ASIDS];
    uint64_t asid_cap_faults[GNO_V76_NUM_ASIDS];
    uint64_t asid_comm_w[GNO_V76_NUM_ASIDS];
    uint64_t asid_abort_w[GNO_V76_NUM_ASIDS];
    uint64_t asid_ipc_comm[GNO_V76_NUM_ASIDS];
    uint64_t asid_ipc_abort[GNO_V76_NUM_ASIDS];
    uint64_t asid_exec_promoted[GNO_V76_NUM_ASIDS];
    double   asid_ipc_us[GNO_V76_NUM_ASIDS];
    double   asid_ckpt_us[GNO_V76_NUM_ASIDS];
} V76Shared;

static inline uint32_t predict_recs_v76(const V76Shared *sh, uint32_t asid) {
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 2048u;
    double avg_dirty = (double)atomic_load_explicit(&sh->p0_dirty_sum, memory_order_relaxed) / (double)done;
    double ratio = (double)sh->w->p1_len[asid] / (double)(sh->w->p0_len[1] ? sh->w->p0_len[1] : 1u);
    double pred = avg_dirty * pow(ratio > 0.1 ? ratio : 0.1, 0.85) * ((double)sh->cfg.headroom_pct / 100.0);
    return (uint32_t)pred + 64u;
}

static inline uint32_t resolve_quad_v76(const V76Shared *sh) {
    if (sh->cfg.probe_step_mode == GNO_V76_PROBE_LINEAR) return 0u;
    if (sh->cfg.probe_step_mode == GNO_V76_PROBE_QUAD) return 1u;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 0u;
    uint64_t avg_active = atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
    return (avg_active < 640ULL) ? 1u : 0u;
}

static inline void dag_enqueue_v76(V76Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

typedef struct {
    uint32_t raw_key;
    uint32_t slot;
    int      existed;
    uint64_t old_val;
} Kv16Undo;

static __attribute__((noinline)) void exec_p0_legacy_batch_v76(
    V76Shared *sh, uint32_t a, PackedArena72 *pa, const V76Workload *w,
    const V76Op *ops_p0, uint32_t base, uint32_t end, uint32_t fgran,
    uint32_t pf_dist, int batch_mix, int dp_fast, int dense_hoist,
    int is_quad, int ways16,
    Kv16Undo *undo, uint32_t *io_ulen, uint32_t *rkeys, uint32_t *io_rcnt,
    uint64_t *io_read_xor, uint64_t *io_faults
) {
    uint32_t ulen = *io_ulen, rcnt = *io_rcnt;
    uint64_t read_xor = *io_read_xor, faults = *io_faults;
        if (sh->cfg.exec_split_pf) {
            if (pf_dist > 0u) {
                uint32_t pf_end = (end > base + pf_dist) ? (end - pf_dist) : base;
                const int pf_bl = (sh->cfg.pf_branchless && !sh->cfg.exec_pf_gate);
                const uint32_t wv_pf = sh->cfg.write_val_pf;
                for (uint32_t i = base; i < pf_end; i++) {
                    const V76Op *pf = &ops_p0[i + pf_dist];
                    uint32_t pf_rk = pf->raw_key;
                    uint32_t pf_pg = pf_rk >> 9;
                    if (pf_bl) {
                        uint32_t pf_b = hash_bucket_v76(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                        __builtin_prefetch(pa->keys + pf_b, 1, 3);
                        __builtin_prefetch(&pa->sector_bm[pf_pg], 1, 3);
                        int pf_is_w = (pf->op == GNO_V76_OP_WRITE);
                        const void *extra_pf = pf_is_w
                            ? (const void *)(wv_pf ? (const void *)(pa->vals + pf_b) : (const void *)(pa->keys + pf_b))
                            : (const void *)&w->root_pages[pf_pg][pf_rk & 511u];
                        __builtin_prefetch(extra_pf, 0, 3);
                        if (sh->cfg.pf_dual_cmov && ways16 && wv_pf) {
                            const void *extra2 = pf_is_w
                                ? (const void *)(pa->vals + pf_b + 8u)
                                : (const void *)&w->root_pages[pf_pg][pf_rk & 511u];
                            __builtin_prefetch(extra2, 0, 3);
                        }
                    } else if (pf->op == GNO_V76_OP_WRITE) {
                        uint32_t pf_b = hash_bucket_v76(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                        __builtin_prefetch(pa->keys + pf_b, 1, 3);
                        if (wv_pf >= 1u) {
                            __builtin_prefetch(pa->vals + pf_b, 1, 3);
                            if (wv_pf >= 2u && ways16) __builtin_prefetch(pa->vals + pf_b + 8u, 1, 3);
                        }
                        __builtin_prefetch(&pa->sector_bm[pf_pg], 1, 3);
                    } else {
                        __builtin_prefetch(&w->root_pages[pf_pg][pf_rk & 511u], 0, 1);
                        if (!sh->cfg.exec_pf_gate || (pa->page_dirty_bm[pf_pg >> 6] & (1ULL << (pf_pg & 63u)))) {
                            uint32_t pf_b = hash_bucket_v76(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                            __builtin_prefetch(pa->keys + pf_b, 0, 3);
                            __builtin_prefetch(&pa->sector_bm[pf_pg], 0, 3);
                        }
                    }
                    const V76Op *op = &ops_p0[i];
                    uint32_t pg = op->raw_key >> 9;
                    if (op->op == GNO_V76_OP_WRITE) {
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                            faults++;
                        } else {
                            int ex = 0; uint64_t ov = 0;
                            uint32_t slot = pa71_exec_put_impl(pa, op->raw_key, op->val, w, NULL, fgran, &ex, &ov, is_quad, ways16);
                            undo[ulen].raw_key = op->raw_key;
                            undo[ulen].slot = slot;
                            undo[ulen].existed = ex;
                            undo[ulen].old_val = ov;
                            ulen++;
                        }
                    } else {
                        if (__builtin_expect(dense_hoist && pa->dense_cnt == 0u, 1)) {
                            uint64_t v = pa71_read_s64_nodense_impl(w, pa, NULL, op->raw_key, is_quad, 0, ways16);
                            rkeys[rcnt++] = op->raw_key;
                            read_xor ^= v;
                        } else {
                            uint64_t v = pa71_read_with_parent_impl(w, pa, NULL, op->raw_key, fgran, is_quad, 0, ways16, dp_fast);
                            if (batch_mix) {
                                rkeys[rcnt++] = op->raw_key;
                                read_xor ^= v;
                            } else {
                                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
                            }
                        }
                    }
                }
                for (uint32_t i = pf_end; i < end; i++) {
                    const V76Op *op = &ops_p0[i];
                    uint32_t pg = op->raw_key >> 9;
                    if (op->op == GNO_V76_OP_WRITE) {
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                            faults++;
                        } else {
                            int ex = 0; uint64_t ov = 0;
                            uint32_t slot = pa71_exec_put_impl(pa, op->raw_key, op->val, w, NULL, fgran, &ex, &ov, is_quad, ways16);
                            undo[ulen].raw_key = op->raw_key;
                            undo[ulen].slot = slot;
                            undo[ulen].existed = ex;
                            undo[ulen].old_val = ov;
                            ulen++;
                        }
                    } else {
                        if (__builtin_expect(dense_hoist && pa->dense_cnt == 0u, 1)) {
                            uint64_t v = pa71_read_s64_nodense_impl(w, pa, NULL, op->raw_key, is_quad, 0, ways16);
                            rkeys[rcnt++] = op->raw_key;
                            read_xor ^= v;
                        } else {
                            uint64_t v = pa71_read_with_parent_impl(w, pa, NULL, op->raw_key, fgran, is_quad, 0, ways16, dp_fast);
                            if (batch_mix) {
                                rkeys[rcnt++] = op->raw_key;
                                read_xor ^= v;
                            } else {
                                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
                            }
                        }
                    }
                }
            } else {
                for (uint32_t i = base; i < end; i++) {
                    const V76Op *op = &ops_p0[i];
                    uint32_t pg = op->raw_key >> 9;
                    if (op->op == GNO_V76_OP_WRITE) {
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                            faults++;
                        } else {
                            int ex = 0; uint64_t ov = 0;
                            uint32_t slot = pa71_exec_put_impl(pa, op->raw_key, op->val, w, NULL, fgran, &ex, &ov, is_quad, ways16);
                            undo[ulen].raw_key = op->raw_key;
                            undo[ulen].slot = slot;
                            undo[ulen].existed = ex;
                            undo[ulen].old_val = ov;
                            ulen++;
                        }
                    } else {
                        if (__builtin_expect(dense_hoist && pa->dense_cnt == 0u, 1)) {
                            uint64_t v = pa71_read_s64_nodense_impl(w, pa, NULL, op->raw_key, is_quad, 0, ways16);
                            rkeys[rcnt++] = op->raw_key;
                            read_xor ^= v;
                        } else {
                            uint64_t v = pa71_read_with_parent_impl(w, pa, NULL, op->raw_key, fgran, is_quad, 0, ways16, dp_fast);
                            if (batch_mix) {
                                rkeys[rcnt++] = op->raw_key;
                                read_xor ^= v;
                            } else {
                                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
                            }
                        }
                    }
                }
            }
        } else {
            for (uint32_t i = base; i < end; i++) {
                if (pf_dist > 0u && (i + pf_dist) < end) {
                    const V76Op *pf = &ops_p0[i + pf_dist];
                    uint32_t pf_rk = pf->raw_key;
                    uint32_t pf_pg = pf_rk >> 9;
                    if (pf->op == GNO_V76_OP_WRITE) {
                        uint32_t pf_b = hash_bucket_v76(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                        __builtin_prefetch(pa->keys + pf_b, 1, 3);
                        if (sh->cfg.write_val_pf >= 1u) {
                            __builtin_prefetch(pa->vals + pf_b, 1, 3);
                            if (sh->cfg.write_val_pf >= 2u && ways16) __builtin_prefetch(pa->vals + pf_b + 8u, 1, 3);
                        }
                        __builtin_prefetch(&pa->sector_bm[pf_pg], 1, 3);
                    } else {
                        __builtin_prefetch(&w->root_pages[pf_pg][pf_rk & 511u], 0, 1);
                        if (!sh->cfg.exec_pf_gate || (pa->page_dirty_bm[pf_pg >> 6] & (1ULL << (pf_pg & 63u)))) {
                            uint32_t pf_b = hash_bucket_v76(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                            __builtin_prefetch(pa->keys + pf_b, 0, 3);
                            __builtin_prefetch(&pa->sector_bm[pf_pg], 0, 3);
                        }
                    }
                }
                const V76Op *op = &ops_p0[i];
                uint32_t pg = op->raw_key >> 9;
                if (op->op == GNO_V76_OP_WRITE) {
                    if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                        faults++;
                    } else {
                        int ex = 0; uint64_t ov = 0;
                        uint32_t slot = pa71_exec_put_impl(pa, op->raw_key, op->val, w, NULL, fgran, &ex, &ov, is_quad, ways16);
                        undo[ulen].raw_key = op->raw_key;
                        undo[ulen].slot = slot;
                        undo[ulen].existed = ex;
                        undo[ulen].old_val = ov;
                        ulen++;
                    }
                } else {
                    uint64_t v = pa71_read_with_parent_impl(w, pa, NULL, op->raw_key, fgran, is_quad, 0, ways16, dp_fast);
                    if (batch_mix) {
                        rkeys[rcnt++] = op->raw_key;
                        read_xor ^= v;
                    } else {
                        read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
                    }
                }
            }
        }
    *io_ulen = ulen; *io_rcnt = rcnt;
    *io_read_xor = read_xor; *io_faults = faults;
}

static inline __attribute__((always_inline)) void exec_phase0_loop_impl71(
    V76Shared *sh, uint32_t a, PackedArena72 *pa, const int is_quad, const int ways16
) {
    const V76Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p0_len[a];
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t msg_seq = 0;

    Kv16Undo undo[GNO_V76_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, slot_undos = 0;
    double t_ipc = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_V76_TX_BATCH, tx++) {
        uint32_t end = base + GNO_V76_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0, rcnt = 0;
        uint32_t rkeys[GNO_V76_TX_BATCH + 8u];
        uint32_t bm_cfg = sh->cfg.batch_read_mix;
        int batch_mix = (bm_cfg == GNO_V76_BATCHMIX_ALWAYS) || (bm_cfg == GNO_V76_BATCHMIX_DUALGATE && pa->dense_cnt == 0u && pa->bucket_mask >= 63u);
        int used_batch_mix = batch_mix;
        int dp_fast = (int)sh->cfg.dense_ptr_fast;
        int dense_hoist = (sh->cfg.exec_dense_hoist && fgran == GNO_V76_FILTER_SECTOR64 && batch_mix && pa->dense_cnt == 0u);
        uint32_t pf_dist = (pa->dense_cnt == 0u && pa->bucket_mask >= 63u) ? sh->cfg.prefetch_dist : 0u;
        const V76Op *ops_p0 = w->p0_ops[a];
        if (sh->cfg.exec_dense_fast && pa->dense_cnt > 0u) {
            used_batch_mix = 1;
#if defined(__AVX512F__)
            if (sh->cfg.exec_hybrid_pf && ways16 && fgran == GNO_V76_FILTER_SECTOR64 &&
                pa->hfn == 0u && !pa->bucket_cnt_fast && pa->probe_ovf_skip) {
                const __m512i v_gmask = _mm512_set1_epi32((int)(~GNO_V76_KEY_MASK));
                const __m512i v_ghi   = _mm512_set1_epi32((int)pa->gen_hi);
                for (uint32_t i = base; i < end; i++) {
                    const V76Op *op = &ops_p0[i];
                    uint32_t rk = op->raw_key;
                    uint32_t pg = rk >> 9;
                    uint32_t off = rk & 511u;
                    if (op->op == GNO_V76_OP_WRITE) {
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                            faults++;
                        } else {
                            DensePage65 *dp = (DensePage65 *)pa->dense_ptrs[pg];
                            if (__builtin_expect(dp != NULL, 1)) {
                                uint64_t ov = dp->vals[off];
                                dp->vals[off] = op->val;
                                uint32_t w_idx = off >> 6u;
                                uint32_t b_sh  = off & 63u;
                                uint64_t bit   = 1ULL << b_sh;
                                uint64_t old_d = dp->dirty_bm[w_idx];
                                uint32_t new_d = (uint32_t)((~old_d >> b_sh) & 1ULL);
                                dp->dirty_bm[w_idx] = old_d | bit;
                                dp->dirty_cnt += new_d;
                                pa->total_dirty_est += new_d;
                                if (dp->dirty_cnt > pa->max_pg_dirty) pa->max_pg_dirty = dp->dirty_cnt;
                                uint64_t old_e = dp->epoch_bm[w_idx];
                                uint32_t new_e = (uint32_t)((~old_e >> b_sh) & 1ULL);
                                dp->epoch_bm[w_idx] = old_e | bit;
                                dp->epoch_cnt += new_e;
                                if (dp->epoch_cnt > pa->max_epoch_pg_dirty) pa->max_epoch_pg_dirty = dp->epoch_cnt;
                                undo[ulen].raw_key = rk;
                                undo[ulen].slot = UINT32_MAX;
                                undo[ulen].existed = 1;
                                undo[ulen].old_val = ov;
                                ulen++;
                            } else {
                                int ex = 0; uint64_t ov = 0;
                                uint32_t slot = pa73_exec_put_knuth16_s64_impl(pa, rk, op->val, w, NULL, &ex, &ov, is_quad, v_gmask, v_ghi);
                                undo[ulen].raw_key = rk;
                                undo[ulen].slot = slot;
                                undo[ulen].existed = ex;
                                undo[ulen].old_val = ov;
                                ulen++;
                            }
                        }
                    } else {
                        const uint64_t *dpv = pa->dense_ptrs[pg];
                        uint64_t v = __builtin_expect(dpv != NULL, 1)
                            ? dpv[off]
                            : pa73_read_s64_knuth16_impl(w, pa, NULL, rk, is_quad, 0);
                        rkeys[rcnt++] = rk;
                        read_xor ^= v;
                    }
                }
            } else
#endif
            for (uint32_t i = base; i < end; i++) {
                const V76Op *op = &ops_p0[i];
                uint32_t rk = op->raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                if (op->op == GNO_V76_OP_WRITE) {
                    if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                        faults++;
                    } else {
                        DensePage65 *dp = (DensePage65 *)pa->dense_ptrs[pg];
                        if (__builtin_expect(dp != NULL, 1)) {
                            uint64_t ov = dp->vals[off];
                            dp->vals[off] = op->val;
                            uint32_t w_idx = off >> 6u;
                            uint32_t b_sh  = off & 63u;
                            uint64_t bit   = 1ULL << b_sh;
                            uint64_t old_d = dp->dirty_bm[w_idx];
                            uint32_t new_d = (uint32_t)((~old_d >> b_sh) & 1ULL);
                            dp->dirty_bm[w_idx] = old_d | bit;
                            dp->dirty_cnt += new_d;
                            pa->total_dirty_est += new_d;
                            if (dp->dirty_cnt > pa->max_pg_dirty) pa->max_pg_dirty = dp->dirty_cnt;
                            uint64_t old_e = dp->epoch_bm[w_idx];
                            uint32_t new_e = (uint32_t)((~old_e >> b_sh) & 1ULL);
                            dp->epoch_bm[w_idx] = old_e | bit;
                            dp->epoch_cnt += new_e;
                            if (dp->epoch_cnt > pa->max_epoch_pg_dirty) pa->max_epoch_pg_dirty = dp->epoch_cnt;
                            undo[ulen].raw_key = rk;
                            undo[ulen].slot = UINT32_MAX;
                            undo[ulen].existed = 1;
                            undo[ulen].old_val = ov;
                            ulen++;
                        } else {
                            int ex = 0; uint64_t ov = 0;
                            uint32_t slot = pa71_exec_put_impl(pa, rk, op->val, w, NULL, fgran, &ex, &ov, is_quad, ways16);
                            undo[ulen].raw_key = rk;
                            undo[ulen].slot = slot;
                            undo[ulen].existed = ex;
                            undo[ulen].old_val = ov;
                            ulen++;
                        }
                    }
                } else {
                    const uint64_t *dpv = pa->dense_ptrs[pg];
                    uint64_t v = __builtin_expect(dpv != NULL, 1)
                        ? dpv[off]
                        : pa71_read_with_parent_impl(w, pa, NULL, rk, fgran, is_quad, 0, ways16, dp_fast);
                    rkeys[rcnt++] = rk;
                    read_xor ^= v;
                }
            }
        } else
#if defined(__AVX512F__)
        if (sh->cfg.exec_knuth_hoist && ways16 && sh->cfg.exec_split_pf && pf_dist > 0u &&
            sh->cfg.pf_branchless && !sh->cfg.exec_pf_gate && !sh->cfg.pf_dual_cmov &&
            dense_hoist && pa->hfn == 0u && !pa->bucket_cnt_fast && pa->probe_ovf_skip) {
            uint32_t pf_end = (end > base + pf_dist) ? (end - pf_dist) : base;
            const uint32_t wv_pf = sh->cfg.write_val_pf;
            const __m512i v_gmask = _mm512_set1_epi32((int)(~GNO_V76_KEY_MASK));
            const __m512i v_ghi   = _mm512_set1_epi32((int)pa->gen_hi);
            const uint32_t pa_bmask = pa->bucket_mask;
            uint32_t i = base;
            for (; i < pf_end; i++) {
                const V76Op *pf = &ops_p0[i + pf_dist];
                uint32_t pf_rk = pf->raw_key;
                uint32_t pf_pg = pf_rk >> 9;
                uint32_t pf_b = (((pf_rk * 2654435761u) >> 4u) & pa_bmask) << 4u;
                __builtin_prefetch(pa->keys + pf_b, 1, 3);
                __builtin_prefetch(&pa->sector_bm[pf_pg], 1, 3);
                const void *extra_pf = (pf->op == GNO_V76_OP_WRITE)
                    ? (const void *)(wv_pf ? (const void *)(pa->vals + pf_b) : (const void *)(pa->keys + pf_b))
                    : (const void *)&w->root_pages[pf_pg][pf_rk & 511u];
                __builtin_prefetch(extra_pf, 0, 3);
                const V76Op *op = &ops_p0[i];
                uint32_t pg = op->raw_key >> 9;
                if (op->op == GNO_V76_OP_WRITE) {
                    if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                        faults++;
                    } else {
                        int ex_f = 0; uint64_t ov = 0;
                        uint32_t slot = pa73_exec_put_knuth16_s64_impl(pa, op->raw_key, op->val, w, NULL, &ex_f, &ov, is_quad, v_gmask, v_ghi);
                        undo[ulen].raw_key = op->raw_key;
                        undo[ulen].slot = slot;
                        undo[ulen].existed = ex_f;
                        undo[ulen].old_val = ov;
                        ulen++;
                        if (__builtin_expect(pa->dense_cnt != 0u, 0)) { i++; break; }
                    }
                } else {
                    uint64_t v = pa73_read_s64_knuth16_impl(w, pa, NULL, op->raw_key, is_quad, 0);
                    rkeys[rcnt++] = op->raw_key;
                    read_xor ^= v;
                }
            }
            if (__builtin_expect(pa->dense_cnt == 0u, 1)) {
                for (; i < end; i++) {
                    const V76Op *op = &ops_p0[i];
                    uint32_t pg = op->raw_key >> 9;
                    if (op->op == GNO_V76_OP_WRITE) {
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                            faults++;
                        } else {
                            int ex_f = 0; uint64_t ov = 0;
                            uint32_t slot = pa73_exec_put_knuth16_s64_impl(pa, op->raw_key, op->val, w, NULL, &ex_f, &ov, is_quad, v_gmask, v_ghi);
                            undo[ulen].raw_key = op->raw_key;
                            undo[ulen].slot = slot;
                            undo[ulen].existed = ex_f;
                            undo[ulen].old_val = ov;
                            ulen++;
                            if (__builtin_expect(pa->dense_cnt != 0u, 0)) { i++; break; }
                        }
                    } else {
                        uint64_t v = pa73_read_s64_knuth16_impl(w, pa, NULL, op->raw_key, is_quad, 0);
                        rkeys[rcnt++] = op->raw_key;
                        read_xor ^= v;
                    }
                }
            }
            for (; i < end; i++) {
                const V76Op *op = &ops_p0[i];
                uint32_t pg = op->raw_key >> 9;
                if (op->op == GNO_V76_OP_WRITE) {
                    if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                        faults++;
                    } else {
                        int ex_f = 0; uint64_t ov = 0;
                        uint32_t slot = pa71_exec_put_impl(pa, op->raw_key, op->val, w, NULL, fgran, &ex_f, &ov, is_quad, ways16);
                        undo[ulen].raw_key = op->raw_key;
                        undo[ulen].slot = slot;
                        undo[ulen].existed = ex_f;
                        undo[ulen].old_val = ov;
                        ulen++;
                    }
                } else {
                    uint64_t v = pa71_read_with_parent_impl(w, pa, NULL, op->raw_key, fgran, is_quad, 0, ways16, dp_fast);
                    rkeys[rcnt++] = op->raw_key;
                    read_xor ^= v;
                }
            }
        } else
#endif
        {
            exec_p0_legacy_batch_v76(
                sh, a, pa, w, ops_p0, base, end, fgran, pf_dist,
                batch_mix, dp_fast, dense_hoist, is_quad, ways16,
                undo, &ulen, rkeys, &rcnt, &read_xor, &faults
            );
        }
        if (used_batch_mix && rcnt > 0u) {
            read_xor ^= xor_read_keys_batch_v76((uint64_t)a << 32, rkeys, rcnt, (int)sh->cfg.use_avx512_mix);
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint64_t rv = undo[u].existed ? undo[u].old_val : w->root_pages[pg][off];
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) {
                    pa->dense_pool[di - 1u].vals[off] = rv;
                } else {
                    pa->vals[undo[u].slot] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen; ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key71(&w->p0_ops[a][base], end - base, m);
                uint32_t cid = sh->cap_cnt[a]++;
                uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_V76_CAP_CONSUME : (GNO_V76_CAP_R | GNO_V76_CAP_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a; sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_V76_SLICE_WORDS; sh->caps[a][cid].perms = perms;
                sh->caps[a][cid].gen_tag = gtag; sh->caps[a][cid].revoked = 0u;

                GnoV76IpcDesc d;
                d.cap_id = cid; d.sender_asid = a; d.base_key = bk;
                d.slice_words = GNO_V76_SLICE_WORDS; d.gen_tag = gtag;
                kv16_ring_push(&sh->rings[dst], &d);

                if ((msg_seq % 16u) == 5u) { sh->caps[a][cid].revoked = 1u; sh->caps[a][cid].gen_tag++; }
                ipc_comm++; msg_seq++;
            }
            t_ipc += (now_us() - ti0);
        }
    }

    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_ipc_comm[a] += ipc_comm;
    sh->asid_ipc_abort[a] += ipc_abort;
    sh->asid_ipc_us[a] += t_ipc;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
}

static __attribute__((noinline)) void exec_p0_w8_lin(V76Shared *sh, uint32_t a, PackedArena72 *pa)  { exec_phase0_loop_impl71(sh, a, pa, 0, 0); }
static __attribute__((noinline)) void exec_p0_w8_quad(V76Shared *sh, uint32_t a, PackedArena72 *pa) { exec_phase0_loop_impl71(sh, a, pa, 1, 0); }
static __attribute__((noinline)) void exec_p0_w16_lin(V76Shared *sh, uint32_t a, PackedArena72 *pa) { exec_phase0_loop_impl71(sh, a, pa, 0, 1); }
static __attribute__((noinline)) void exec_p0_w16_quad(V76Shared *sh, uint32_t a, PackedArena72 *pa){ exec_phase0_loop_impl71(sh, a, pa, 1, 1); }

static void exec_phase0_v76(V76Shared *sh, uint32_t a) {
    PackedArena72 *pa = sh->gen1_pa[a];
    uint32_t est_w = (sh->w->p0_len[a] * 60u) / 100u + 64u;
    uint32_t p0_quad = (sh->cfg.probe_step_mode == GNO_V76_PROBE_QUAD) ? 1u : 0u;
    pa71_reset(pa, sh->cfg.hash_fn, est_w, sh->cfg.promote_thresh, sh->cfg.skew_mult, sh->cfg.load_factor_pct, p0_quad, sh->ways16, sh->cfg.probe_ovf_skip, sh->cfg.bucket_cnt_fast, sh->cfg.dense_write_fast);
    if (sh->ways16) {
        if (p0_quad) exec_p0_w16_quad(sh, a, pa);
        else         exec_p0_w16_lin(sh, a, pa);
    } else {
        if (p0_quad) exec_p0_w8_quad(sh, a, pa);
        else         exec_p0_w8_lin(sh, a, pa);
    }

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, pa71_total_unique_dirty(pa), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    uint32_t c0 = 6u + 2u * (a - 1u);
    dag_enqueue_v76(sh, a);
    dag_enqueue_v76(sh, c0);
    dag_enqueue_v76(sh, c0 + 1u);
}

static __attribute__((noinline)) void exec_p1_legacy_batch_v76(
    V76Shared *sh, uint32_t a, PackedArena72 *pa, const PackedArena72 *parent_pa,
    const V76Workload *w, const V76Op *ops_p1, uint32_t base, uint32_t end,
    uint32_t fgran, uint32_t pf_dist, int batch_mix, int dp_fast, int dense_hoist,
    int p1_ppf, int p_has_hash, int is_quad, int parent_quad, int ways16,
    Kv16Undo *undo, uint32_t *io_ulen, uint32_t *rkeys, uint32_t *io_rcnt,
    uint64_t *io_read_xor, uint64_t *io_faults
) {
    uint32_t ulen = *io_ulen, rcnt = *io_rcnt;
    uint64_t read_xor = *io_read_xor, faults = *io_faults;
        if (sh->cfg.exec_split_pf) {
            if (pf_dist > 0u) {
                uint32_t pf_end = (end > base + pf_dist) ? (end - pf_dist) : base;
                const int pf_bl = (sh->cfg.pf_branchless && !sh->cfg.exec_pf_gate);
                const uint32_t wv_pf = sh->cfg.write_val_pf;
                for (uint32_t i = base; i < pf_end; i++) {
                    const V76Op *pf = &ops_p1[i + pf_dist];
                    uint32_t pf_rk = pf->raw_key;
                    uint32_t pf_pg = pf_rk >> 9;
                    if (pf_bl) {
                        uint32_t pf_b = hash_bucket_v76(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                        __builtin_prefetch(pa->keys + pf_b, 1, 3);
                        __builtin_prefetch(&pa->sector_bm[pf_pg], 1, 3);
                        int pf_is_w = (pf->op == GNO_V76_OP_WRITE);
                        const void *extra_pf = pf_is_w
                            ? (const void *)(wv_pf ? (const void *)(pa->vals + pf_b) : (const void *)(pa->keys + pf_b))
                            : (const void *)&w->root_pages[pf_pg][pf_rk & 511u];
                        __builtin_prefetch(extra_pf, 0, 3);
                        if (p1_ppf) {
                            if (sh->cfg.pf_dual_cmov) {
                                const void *p_sec_or_v1 = pf_is_w
                                    ? (const void *)(pa->vals + pf_b + (ways16 ? 8u : 0u))
                                    : (const void *)&parent_pa->sector_bm[pf_pg];
                                __builtin_prefetch(p_sec_or_v1, 0, 3);
                                if (p_has_hash) {
                                    uint32_t ppf_b = hash_bucket_v76(pf_rk, parent_pa->bucket_mask, parent_pa->hfn, ways16) << (ways16 ? 4u : 3u);
                                    const void *p_key_or_v0 = pf_is_w
                                        ? (const void *)(pa->vals + pf_b)
                                        : (const void *)(parent_pa->keys + ppf_b);
                                    __builtin_prefetch(p_key_or_v0, 0, 3);
                                }
                            } else {
                                __builtin_prefetch(&parent_pa->sector_bm[pf_pg], 0, 3);
                                if (p_has_hash) {
                                    uint32_t ppf_b = hash_bucket_v76(pf_rk, parent_pa->bucket_mask, parent_pa->hfn, ways16) << (ways16 ? 4u : 3u);
                                    __builtin_prefetch(parent_pa->keys + ppf_b, 0, 3);
                                }
                            }
                        }
                    } else if (pf->op == GNO_V76_OP_WRITE) {
                        uint32_t pf_b = hash_bucket_v76(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                        __builtin_prefetch(pa->keys + pf_b, 1, 3);
                        if (wv_pf >= 1u) {
                            __builtin_prefetch(pa->vals + pf_b, 1, 3);
                            if (wv_pf >= 2u && ways16) __builtin_prefetch(pa->vals + pf_b + 8u, 1, 3);
                        }
                        __builtin_prefetch(&pa->sector_bm[pf_pg], 1, 3);
                    } else {
                        __builtin_prefetch(&w->root_pages[pf_pg][pf_rk & 511u], 0, 1);
                        uint64_t pf_bit = 1ULL << (pf_pg & 63u);
                        uint32_t pf_word = pf_pg >> 6;
                        if (!sh->cfg.exec_pf_gate || (pa->page_dirty_bm[pf_word] & pf_bit)) {
                            uint32_t pf_b = hash_bucket_v76(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                            __builtin_prefetch(pa->keys + pf_b, 0, 3);
                            __builtin_prefetch(&pa->sector_bm[pf_pg], 0, 3);
                        }
                        if (p1_ppf && (!sh->cfg.exec_pf_gate || (parent_pa->page_dirty_bm[pf_word] & pf_bit))) {
                            __builtin_prefetch(&parent_pa->sector_bm[pf_pg], 0, 3);
                            if (p_has_hash) {
                                uint32_t ppf_b = hash_bucket_v76(pf_rk, parent_pa->bucket_mask, parent_pa->hfn, ways16) << (ways16 ? 4u : 3u);
                                __builtin_prefetch(parent_pa->keys + ppf_b, 0, 3);
                            }
                        }
                    }
                    const V76Op *op = &ops_p1[i];
                    uint32_t pg = op->raw_key >> 9;
                    if (op->op == GNO_V76_OP_WRITE) {
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                            faults++;
                        } else {
                            int ex = 0; uint64_t ov = 0;
                            uint32_t slot = pa71_exec_put_impl(pa, op->raw_key, op->val, w, parent_pa, fgran, &ex, &ov, is_quad, ways16);
                            undo[ulen].raw_key = op->raw_key;
                            undo[ulen].slot = slot;
                            undo[ulen].existed = ex;
                            undo[ulen].old_val = ov;
                            ulen++;
                        }
                    } else {
                        if (__builtin_expect(dense_hoist && pa->dense_cnt == 0u, 1)) {
                            uint64_t v = pa71_read_s64_nodense_impl(w, pa, parent_pa, op->raw_key, is_quad, parent_quad, ways16);
                            rkeys[rcnt++] = op->raw_key;
                            read_xor ^= v;
                        } else {
                            uint64_t v = pa71_read_with_parent_impl(w, pa, parent_pa, op->raw_key, fgran, is_quad, parent_quad, ways16, dp_fast);
                            if (batch_mix) {
                                rkeys[rcnt++] = op->raw_key;
                                read_xor ^= v;
                            } else {
                                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
                            }
                        }
                    }
                }
                for (uint32_t i = pf_end; i < end; i++) {
                    const V76Op *op = &ops_p1[i];
                    uint32_t pg = op->raw_key >> 9;
                    if (op->op == GNO_V76_OP_WRITE) {
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                            faults++;
                        } else {
                            int ex = 0; uint64_t ov = 0;
                            uint32_t slot = pa71_exec_put_impl(pa, op->raw_key, op->val, w, parent_pa, fgran, &ex, &ov, is_quad, ways16);
                            undo[ulen].raw_key = op->raw_key;
                            undo[ulen].slot = slot;
                            undo[ulen].existed = ex;
                            undo[ulen].old_val = ov;
                            ulen++;
                        }
                    } else {
                        if (__builtin_expect(dense_hoist && pa->dense_cnt == 0u, 1)) {
                            uint64_t v = pa71_read_s64_nodense_impl(w, pa, parent_pa, op->raw_key, is_quad, parent_quad, ways16);
                            rkeys[rcnt++] = op->raw_key;
                            read_xor ^= v;
                        } else {
                            uint64_t v = pa71_read_with_parent_impl(w, pa, parent_pa, op->raw_key, fgran, is_quad, parent_quad, ways16, dp_fast);
                            if (batch_mix) {
                                rkeys[rcnt++] = op->raw_key;
                                read_xor ^= v;
                            } else {
                                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
                            }
                        }
                    }
                }
            } else {
                for (uint32_t i = base; i < end; i++) {
                    const V76Op *op = &ops_p1[i];
                    uint32_t pg = op->raw_key >> 9;
                    if (op->op == GNO_V76_OP_WRITE) {
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                            faults++;
                        } else {
                            int ex = 0; uint64_t ov = 0;
                            uint32_t slot = pa71_exec_put_impl(pa, op->raw_key, op->val, w, parent_pa, fgran, &ex, &ov, is_quad, ways16);
                            undo[ulen].raw_key = op->raw_key;
                            undo[ulen].slot = slot;
                            undo[ulen].existed = ex;
                            undo[ulen].old_val = ov;
                            ulen++;
                        }
                    } else {
                        if (__builtin_expect(dense_hoist && pa->dense_cnt == 0u, 1)) {
                            uint64_t v = pa71_read_s64_nodense_impl(w, pa, parent_pa, op->raw_key, is_quad, parent_quad, ways16);
                            rkeys[rcnt++] = op->raw_key;
                            read_xor ^= v;
                        } else {
                            uint64_t v = pa71_read_with_parent_impl(w, pa, parent_pa, op->raw_key, fgran, is_quad, parent_quad, ways16, dp_fast);
                            if (batch_mix) {
                                rkeys[rcnt++] = op->raw_key;
                                read_xor ^= v;
                            } else {
                                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
                            }
                        }
                    }
                }
            }
        } else {
            for (uint32_t i = base; i < end; i++) {
                if (pf_dist > 0u && (i + pf_dist) < end) {
                    const V76Op *pf = &ops_p1[i + pf_dist];
                    uint32_t pf_rk = pf->raw_key;
                    uint32_t pf_pg = pf_rk >> 9;
                    if (pf->op == GNO_V76_OP_WRITE) {
                        uint32_t pf_b = hash_bucket_v76(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                        __builtin_prefetch(pa->keys + pf_b, 1, 3);
                        if (sh->cfg.write_val_pf >= 1u) {
                            __builtin_prefetch(pa->vals + pf_b, 1, 3);
                            if (sh->cfg.write_val_pf >= 2u && ways16) __builtin_prefetch(pa->vals + pf_b + 8u, 1, 3);
                        }
                        __builtin_prefetch(&pa->sector_bm[pf_pg], 1, 3);
                    } else {
                        __builtin_prefetch(&w->root_pages[pf_pg][pf_rk & 511u], 0, 1);
                        uint64_t pf_bit = 1ULL << (pf_pg & 63u);
                        uint32_t pf_word = pf_pg >> 6;
                        if (!sh->cfg.exec_pf_gate || (pa->page_dirty_bm[pf_word] & pf_bit)) {
                            uint32_t pf_b = hash_bucket_v76(pf_rk, pa->bucket_mask, pa->hfn, ways16) << (ways16 ? 4u : 3u);
                            __builtin_prefetch(pa->keys + pf_b, 0, 3);
                            __builtin_prefetch(&pa->sector_bm[pf_pg], 0, 3);
                        }
                        if (p1_ppf && (!sh->cfg.exec_pf_gate || (parent_pa->page_dirty_bm[pf_word] & pf_bit))) {
                            __builtin_prefetch(&parent_pa->sector_bm[pf_pg], 0, 3);
                            if (p_has_hash) {
                                uint32_t ppf_b = hash_bucket_v76(pf_rk, parent_pa->bucket_mask, parent_pa->hfn, ways16) << (ways16 ? 4u : 3u);
                                __builtin_prefetch(parent_pa->keys + ppf_b, 0, 3);
                            }
                        }
                    }
                }
                const V76Op *op = &ops_p1[i];
                uint32_t pg = op->raw_key >> 9;
                if (op->op == GNO_V76_OP_WRITE) {
                    if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                        faults++;
                    } else {
                        int ex = 0; uint64_t ov = 0;
                        uint32_t slot = pa71_exec_put_impl(pa, op->raw_key, op->val, w, parent_pa, fgran, &ex, &ov, is_quad, ways16);
                        undo[ulen].raw_key = op->raw_key;
                        undo[ulen].slot = slot;
                        undo[ulen].existed = ex;
                        undo[ulen].old_val = ov;
                        ulen++;
                    }
                } else {
                    uint64_t v = pa71_read_with_parent_impl(w, pa, parent_pa, op->raw_key, fgran, is_quad, parent_quad, ways16, dp_fast);
                    if (batch_mix) {
                        rkeys[rcnt++] = op->raw_key;
                        read_xor ^= v;
                    } else {
                        read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
                    }
                }
            }
        }
    *io_ulen = ulen; *io_rcnt = rcnt;
    *io_read_xor = read_xor; *io_faults = faults;
}

static inline __attribute__((always_inline)) void exec_phase1_tx_loop_impl71(
    V76Shared *sh, uint32_t a, PackedArena72 *pa, const PackedArena72 *parent_pa,
    const int is_quad, const int parent_quad, const int ways16
) {
    const V76Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_V76_NUM_CKPTS;
    if (epoch_len < GNO_V76_TX_BATCH) epoch_len = GNO_V76_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;

    Kv16Undo undo[GNO_V76_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, slot_undos = 0;
    double t_ckpt = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_V76_TX_BATCH, tx++) {
        uint32_t end = base + GNO_V76_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0, rcnt = 0;
        uint32_t rkeys[GNO_V76_TX_BATCH + 8u];
        uint32_t bm_cfg = sh->cfg.batch_read_mix;
        int batch_mix = (bm_cfg == GNO_V76_BATCHMIX_ALWAYS) || (bm_cfg == GNO_V76_BATCHMIX_DUALGATE && pa->dense_cnt == 0u && parent_pa->dense_cnt == 0u && pa->bucket_mask >= 63u);
        int used_batch_mix = batch_mix;
        int dp_fast = (int)sh->cfg.dense_ptr_fast;
        int dense_hoist = (sh->cfg.exec_dense_hoist && fgran == GNO_V76_FILTER_SECTOR64 && batch_mix && pa->dense_cnt == 0u && parent_pa->dense_cnt == 0u);
        uint32_t pf_dist = (pa->dense_cnt == 0u && pa->bucket_mask >= 63u) ? sh->cfg.prefetch_dist : 0u;
        const V76Op *ops_p1 = w->p1_ops[a];
        const int p1_ppf = (int)sh->cfg.p1_parent_pf;
        const int p_has_hash = (parent_pa->bucket_mask >= 63u);
        if (sh->cfg.exec_dense_fast && pa->dense_cnt > 0u) {
            used_batch_mix = 1;
#if defined(__AVX512F__)
            if (sh->cfg.exec_hybrid_pf && ways16 && fgran == GNO_V76_FILTER_SECTOR64 &&
                pa->hfn == 0u && parent_pa->hfn == 0u && !pa->bucket_cnt_fast &&
                pa->probe_ovf_skip && parent_pa->probe_ovf_skip) {
                const __m512i v_gmask = _mm512_set1_epi32((int)(~GNO_V76_KEY_MASK));
                const __m512i v_ghi   = _mm512_set1_epi32((int)pa->gen_hi);
                for (uint32_t i = base; i < end; i++) {
                    const V76Op *op = &ops_p1[i];
                    uint32_t rk = op->raw_key;
                    uint32_t pg = rk >> 9;
                    uint32_t off = rk & 511u;
                    if (op->op == GNO_V76_OP_WRITE) {
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                            faults++;
                        } else {
                            DensePage65 *dp = (DensePage65 *)pa->dense_ptrs[pg];
                            if (__builtin_expect(dp != NULL, 1)) {
                                uint64_t ov = dp->vals[off];
                                dp->vals[off] = op->val;
                                uint32_t w_idx = off >> 6u;
                                uint32_t b_sh  = off & 63u;
                                uint64_t bit   = 1ULL << b_sh;
                                uint64_t old_d = dp->dirty_bm[w_idx];
                                uint32_t new_d = (uint32_t)((~old_d >> b_sh) & 1ULL);
                                dp->dirty_bm[w_idx] = old_d | bit;
                                dp->dirty_cnt += new_d;
                                pa->total_dirty_est += new_d;
                                if (dp->dirty_cnt > pa->max_pg_dirty) pa->max_pg_dirty = dp->dirty_cnt;
                                uint64_t old_e = dp->epoch_bm[w_idx];
                                uint32_t new_e = (uint32_t)((~old_e >> b_sh) & 1ULL);
                                dp->epoch_bm[w_idx] = old_e | bit;
                                dp->epoch_cnt += new_e;
                                if (dp->epoch_cnt > pa->max_epoch_pg_dirty) pa->max_epoch_pg_dirty = dp->epoch_cnt;
                                undo[ulen].raw_key = rk;
                                undo[ulen].slot = UINT32_MAX;
                                undo[ulen].existed = 1;
                                undo[ulen].old_val = ov;
                                ulen++;
                            } else {
                                int ex = 0; uint64_t ov = 0;
                                uint32_t slot = pa73_exec_put_knuth16_s64_impl(pa, rk, op->val, w, parent_pa, &ex, &ov, is_quad, v_gmask, v_ghi);
                                undo[ulen].raw_key = rk;
                                undo[ulen].slot = slot;
                                undo[ulen].existed = ex;
                                undo[ulen].old_val = ov;
                                ulen++;
                            }
                        }
                    } else {
                        const uint64_t *dpv = pa->dense_ptrs[pg];
                        uint64_t v;
                        if (__builtin_expect(dpv != NULL, 1)) {
                            v = dpv[off];
                        } else {
                            uint64_t sbit = 1ULL << (off >> 3u);
                            uint32_t kh = (rk * 2654435761u) >> 4u;
                            if ((pa->sector_bm[pg] & sbit) && pa73_sparse_probe_knuth16_impl(pa, rk, kh, &v, is_quad)) {
                                /* hit in child sparse */
                            } else {
                                const uint64_t *p_dpv = parent_pa->dense_ptrs[pg];
                                if (p_dpv != NULL) {
                                    v = p_dpv[off];
                                } else if ((parent_pa->sector_bm[pg] & sbit) && pa73_sparse_probe_knuth16_impl(parent_pa, rk, kh, &v, parent_quad)) {
                                    /* hit in parent sparse */
                                } else {
                                    v = w->root_pages[pg][off];
                                }
                            }
                        }
                        rkeys[rcnt++] = rk;
                        read_xor ^= v;
                    }
                }
            } else
#endif
            for (uint32_t i = base; i < end; i++) {
                const V76Op *op = &ops_p1[i];
                uint32_t rk = op->raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                if (op->op == GNO_V76_OP_WRITE) {
                    if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                        faults++;
                    } else {
                        DensePage65 *dp = (DensePage65 *)pa->dense_ptrs[pg];
                        if (__builtin_expect(dp != NULL, 1)) {
                            uint64_t ov = dp->vals[off];
                            dp->vals[off] = op->val;
                            uint32_t w_idx = off >> 6u;
                            uint32_t b_sh  = off & 63u;
                            uint64_t bit   = 1ULL << b_sh;
                            uint64_t old_d = dp->dirty_bm[w_idx];
                            uint32_t new_d = (uint32_t)((~old_d >> b_sh) & 1ULL);
                            dp->dirty_bm[w_idx] = old_d | bit;
                            dp->dirty_cnt += new_d;
                            pa->total_dirty_est += new_d;
                            if (dp->dirty_cnt > pa->max_pg_dirty) pa->max_pg_dirty = dp->dirty_cnt;
                            uint64_t old_e = dp->epoch_bm[w_idx];
                            uint32_t new_e = (uint32_t)((~old_e >> b_sh) & 1ULL);
                            dp->epoch_bm[w_idx] = old_e | bit;
                            dp->epoch_cnt += new_e;
                            if (dp->epoch_cnt > pa->max_epoch_pg_dirty) pa->max_epoch_pg_dirty = dp->epoch_cnt;
                            undo[ulen].raw_key = rk;
                            undo[ulen].slot = UINT32_MAX;
                            undo[ulen].existed = 1;
                            undo[ulen].old_val = ov;
                            ulen++;
                        } else {
                            int ex = 0; uint64_t ov = 0;
                            uint32_t slot = pa71_exec_put_impl(pa, rk, op->val, w, parent_pa, fgran, &ex, &ov, is_quad, ways16);
                            undo[ulen].raw_key = rk;
                            undo[ulen].slot = slot;
                            undo[ulen].existed = ex;
                            undo[ulen].old_val = ov;
                            ulen++;
                        }
                    }
                } else {
                    const uint64_t *dpv = pa->dense_ptrs[pg];
                    uint64_t v = __builtin_expect(dpv != NULL, 1)
                        ? dpv[off]
                        : pa71_read_with_parent_impl(w, pa, parent_pa, rk, fgran, is_quad, parent_quad, ways16, dp_fast);
                    rkeys[rcnt++] = rk;
                    read_xor ^= v;
                }
            }
        } else
#if defined(__AVX512F__)
        if (sh->cfg.exec_knuth_hoist && ways16 && sh->cfg.exec_split_pf && pf_dist > 0u &&
            sh->cfg.pf_branchless && !sh->cfg.exec_pf_gate && !sh->cfg.pf_dual_cmov &&
            dense_hoist && pa->hfn == 0u && parent_pa->hfn == 0u && !pa->bucket_cnt_fast &&
            pa->probe_ovf_skip && parent_pa->probe_ovf_skip) {
            uint32_t pf_end = (end > base + pf_dist) ? (end - pf_dist) : base;
            const uint32_t wv_pf = sh->cfg.write_val_pf;
            const __m512i v_gmask = _mm512_set1_epi32((int)(~GNO_V76_KEY_MASK));
            const __m512i v_ghi   = _mm512_set1_epi32((int)pa->gen_hi);
            const uint32_t pa_bmask = pa->bucket_mask;
            const uint32_t pp_bmask = parent_pa->bucket_mask;
            uint32_t i = base;
            for (; i < pf_end; i++) {
                const V76Op *pf = &ops_p1[i + pf_dist];
                uint32_t pf_rk = pf->raw_key;
                uint32_t pf_pg = pf_rk >> 9;
                uint32_t pf_h = (pf_rk * 2654435761u) >> 4u;
                uint32_t pf_b = (pf_h & pa_bmask) << 4u;
                __builtin_prefetch(pa->keys + pf_b, 1, 3);
                __builtin_prefetch(&pa->sector_bm[pf_pg], 1, 3);
                const void *extra_pf = (pf->op == GNO_V76_OP_WRITE)
                    ? (const void *)(wv_pf ? (const void *)(pa->vals + pf_b) : (const void *)(pa->keys + pf_b))
                    : (const void *)&w->root_pages[pf_pg][pf_rk & 511u];
                __builtin_prefetch(extra_pf, 0, 3);
                if (p1_ppf) {
                    __builtin_prefetch(&parent_pa->sector_bm[pf_pg], 0, 3);
                    if (p_has_hash) {
                        uint32_t ppf_b = (pf_h & pp_bmask) << 4u;
                        __builtin_prefetch(parent_pa->keys + ppf_b, 0, 3);
                    }
                }
                const V76Op *op = &ops_p1[i];
                uint32_t pg = op->raw_key >> 9;
                if (op->op == GNO_V76_OP_WRITE) {
                    if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                        faults++;
                    } else {
                        int ex_f = 0; uint64_t ov = 0;
                        uint32_t slot = pa73_exec_put_knuth16_s64_impl(pa, op->raw_key, op->val, w, parent_pa, &ex_f, &ov, is_quad, v_gmask, v_ghi);
                        undo[ulen].raw_key = op->raw_key;
                        undo[ulen].slot = slot;
                        undo[ulen].existed = ex_f;
                        undo[ulen].old_val = ov;
                        ulen++;
                        if (__builtin_expect(pa->dense_cnt != 0u, 0)) { i++; break; }
                    }
                } else {
                    uint64_t v = pa73_read_s64_knuth16_impl(w, pa, parent_pa, op->raw_key, is_quad, parent_quad);
                    rkeys[rcnt++] = op->raw_key;
                    read_xor ^= v;
                }
            }
            if (__builtin_expect(pa->dense_cnt == 0u, 1)) {
                for (; i < end; i++) {
                    const V76Op *op = &ops_p1[i];
                    uint32_t pg = op->raw_key >> 9;
                    if (op->op == GNO_V76_OP_WRITE) {
                        if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                            faults++;
                        } else {
                            int ex_f = 0; uint64_t ov = 0;
                            uint32_t slot = pa73_exec_put_knuth16_s64_impl(pa, op->raw_key, op->val, w, parent_pa, &ex_f, &ov, is_quad, v_gmask, v_ghi);
                            undo[ulen].raw_key = op->raw_key;
                            undo[ulen].slot = slot;
                            undo[ulen].existed = ex_f;
                            undo[ulen].old_val = ov;
                            ulen++;
                            if (__builtin_expect(pa->dense_cnt != 0u, 0)) { i++; break; }
                        }
                    } else {
                        uint64_t v = pa73_read_s64_knuth16_impl(w, pa, parent_pa, op->raw_key, is_quad, parent_quad);
                        rkeys[rcnt++] = op->raw_key;
                        read_xor ^= v;
                    }
                }
            }
            for (; i < end; i++) {
                const V76Op *op = &ops_p1[i];
                uint32_t pg = op->raw_key >> 9;
                if (op->op == GNO_V76_OP_WRITE) {
                    if (__builtin_expect(!(w->page_perms[pg] & GNO_V76_PERM_W), 0)) {
                        faults++;
                    } else {
                        int ex_f = 0; uint64_t ov = 0;
                        uint32_t slot = pa71_exec_put_impl(pa, op->raw_key, op->val, w, parent_pa, fgran, &ex_f, &ov, is_quad, ways16);
                        undo[ulen].raw_key = op->raw_key;
                        undo[ulen].slot = slot;
                        undo[ulen].existed = ex_f;
                        undo[ulen].old_val = ov;
                        ulen++;
                    }
                } else {
                    uint64_t v = pa71_read_with_parent_impl(w, pa, parent_pa, op->raw_key, fgran, is_quad, parent_quad, ways16, dp_fast);
                    rkeys[rcnt++] = op->raw_key;
                    read_xor ^= v;
                }
            }
        } else
#endif
        {
            exec_p1_legacy_batch_v76(
                sh, a, pa, parent_pa, w, ops_p1, base, end, fgran, pf_dist,
                batch_mix, dp_fast, dense_hoist, p1_ppf, p_has_hash,
                is_quad, parent_quad, ways16,
                undo, &ulen, rkeys, &rcnt, &read_xor, &faults
            );
        }
        if (used_batch_mix && rcnt > 0u) {
            read_xor ^= xor_read_keys_batch_v76((uint64_t)a << 32, rkeys, rcnt, (int)sh->cfg.use_avx512_mix);
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint64_t rv = undo[u].existed
                    ? undo[u].old_val
                    : pa71_read_with_parent_impl(w, NULL, parent_pa, rk, fgran, is_quad, parent_quad, ways16, dp_fast);
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) {
                    pa->dense_pool[di - 1u].vals[off] = rv;
                } else {
                    pa->vals[undo[u].slot] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_V76_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            kv16_ckpt_emit(&sh->chains[a], pa, sh->cfg.rho_thresh_pct, sh->cfg.ckpt_pf);
            t_ckpt += (now_us() - tc0);
            ckpts_done++; next_ckpt += epoch_len;
        }
    }

    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_ckpt_us[a] += t_ckpt;
}

