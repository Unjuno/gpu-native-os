
static void pa71_free(PackedArena71 *a) {
    free(a->bucket_mem); free(a->dirty_slots);
    free(a->epoch_slots); free(a->dense_pool);
    free(a->pg_slot_head); free(a->slot_next);
    memset(a, 0, sizeof(*a));
}

static inline void pa71_reset(PackedArena71 *a, uint32_t hfn, uint32_t expected_recs,
                              uint32_t promote_thresh, uint32_t skew_mult,
                              uint32_t load_factor_pct, uint32_t use_quad, uint32_t is_w16,
                              uint32_t opt_promo_dense_mode, uint32_t next_use_slot_chain) {
    if (a->is_w16 != is_w16) {
        memset(a->bucket_mem, 0, (size_t)PACKED70_NUM_BUCKETS16 * sizeof(Bucket16_71));
        a->is_w16 = is_w16;
        a->gen = 1u;
        a->epoch_gen = 1u;
    } else {
        a->gen++;
        if (a->gen > GNO_COMPACT16_GEN_MAX) {
            if (is_w16) {
                Bucket16_71 *b16 = (Bucket16_71 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED70_NUM_BUCKETS16; i++) memset(b16[i].key_gen, 0, sizeof(b16[i].key_gen));
            } else {
                Bucket8_71 *b8 = (Bucket8_71 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED70_NUM_BUCKETS8; i++) memset(b8[i].key_gen, 0, sizeof(b8[i].key_gen));
            }
            a->gen = 1u;
            a->gen_wraps++;
        }
        a->epoch_gen++;
        if (a->epoch_gen == 0u) {
            if (is_w16) {
                Bucket16_71 *b16 = (Bucket16_71 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED70_NUM_BUCKETS16; i++) memset(b16[i].epoch_stamp, 0, sizeof(b16[i].epoch_stamp));
            } else {
                Bucket8_71 *b8 = (Bucket8_71 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED70_NUM_BUCKETS8; i++) memset(b8[i].epoch_stamp, 0, sizeof(b8[i].epoch_stamp));
            }
            a->epoch_gen = 1u;
        }
    }
    a->gen_hi = a->gen << GNO_COMPACT16_KEY_BITS;
    a->hfn = hfn;
    a->use_quad = use_quad;
    a->promote_thresh = promote_thresh;
    a->skew_mult = skew_mult;
    a->count = 0;
    a->epoch_cnt = 0;
    a->total_dirty_est = 0;
    a->pages_promoted = 0;
    a->max_pg_dirty = 0;
    a->max_epoch_pg_dirty = 0;
    a->active_pages = 0;

    double lf = (load_factor_pct >= 25u && load_factor_pct <= 85u) ? ((double)load_factor_pct / 100.0) : 0.80;
    uint32_t need = (uint32_t)((double)(expected_recs + 32u) / lf) + 64u;
    uint32_t cap = 256u;
    while (cap < need && cap < PACKED70_CAP) cap <<= 1;
    a->bucket_mask = is_w16 ? ((cap >> 4u) - 1u) : ((cap >> 3u) - 1u);

    memset(a->page_dirty_bm, 0, sizeof(a->page_dirty_bm));
    memset(a->dense_bm, 0, sizeof(a->dense_bm));

    for (uint32_t i = 0; i < a->dense_cnt; i++) {
        uint32_t dpg = a->dense_list[i];
        a->dense_ptrs[dpg] = NULL;
        a->emeta[dpg].dense_idx_p1 = 0u;
        a->sector_bm[dpg] = 0ULL;
    }
    if (a->touched_cnt < 128u) {
        if (a->use_slot_chain) {
            for (uint32_t i = 0; i < a->touched_cnt; i++) {
                uint32_t pg = a->touched_pages[i];
                a->sector_bm[pg] = 0ULL;
                a->emeta[pg].dirty_cnt = 0u;
                a->emeta[pg].epoch_cnt = 0u;
                a->emeta[pg].dense_idx_p1 = 0u;
                a->pg_slot_head[pg] = -1;
            }
        } else {
            for (uint32_t i = 0; i < a->touched_cnt; i++) {
                uint32_t pg = a->touched_pages[i];
                a->sector_bm[pg] = 0ULL;
                a->emeta[pg].dirty_cnt = 0u;
                a->emeta[pg].epoch_cnt = 0u;
                a->emeta[pg].dense_idx_p1 = 0u;
            }
        }
        a->sparse_resets++;
    } else {
        memset(a->sector_bm, 0, sizeof(a->sector_bm));
        memset(a->emeta, 0, sizeof(a->emeta));
        if (a->use_slot_chain) {
            memset(a->pg_slot_head, 0xFF, GNO_COMPACT16_NUM_PAGES * sizeof(int32_t));
        }
    }
    a->dense_cnt = 0;
    a->touched_cnt = 0u;
    a->union_enabled = 0u;
    a->opt_promo_dense_mode = opt_promo_dense_mode;
    a->use_slot_chain = next_use_slot_chain;
    a->promo_slot_scans = 0ULL;
    a->dense_dirty_synced = 0u;
    a->dense_meta_syncs = 0ULL;
    a->epoch_only_bm = 0u;
    a->epoch_only_bm_folds = 0u;
}

static inline uint32_t pa71_slot_key(const PackedArena71 *a, uint32_t s) {
    if (a->is_w16) {
        return ((const Bucket16_71 *)a->bucket_mem)[s >> 4u].key_gen[s & 15u] & GNO_COMPACT16_KEY_MASK;
    } else {
        return ((const Bucket8_71 *)a->bucket_mem)[s >> 3u].key_gen[s & 7u] & GNO_COMPACT16_KEY_MASK;
    }
}

static inline uint64_t pa71_slot_val(const PackedArena71 *a, uint32_t s) {
    if (a->is_w16) return ((const Bucket16_71 *)a->bucket_mem)[s >> 4u].val[s & 15u];
    else           return ((const Bucket8_71 *)a->bucket_mem)[s >> 3u].val[s & 7u];
}

static inline uint32_t pa71_slot_epoch(const PackedArena71 *a, uint32_t s) {
    if (a->is_w16) return ((const Bucket16_71 *)a->bucket_mem)[s >> 4u].epoch_stamp[s & 15u];
    else           return ((const Bucket8_71 *)a->bucket_mem)[s >> 3u].epoch_stamp[s & 7u];
}



static inline void pa71_sync_dense_counts(PackedArena71 *a) {
    if (!a->dense_lazy_meta || a->dense_cnt == 0u) return;
    uint32_t sum_d = 0u;
    for (uint32_t i = 0; i < a->dense_cnt; i++) {
        DensePage71 *dp = &a->dense_pool[i];
        uint32_t dc = 0u, ec = 0u;
        if (a->epoch_only_bm) {
            for (uint32_t b = 0; b < 8u; b++) {
                uint64_t eb = dp->epoch_bm[b];
                uint64_t db = dp->dirty_bm[b] | eb;
                dp->dirty_bm[b] = db;
                dc += (uint32_t)__builtin_popcountll(db);
                ec += (uint32_t)__builtin_popcountll(eb);
            }
        } else {
            for (uint32_t b = 0; b < 8u; b++) {
                dc += (uint32_t)__builtin_popcountll(dp->dirty_bm[b]);
                ec += (uint32_t)__builtin_popcountll(dp->epoch_bm[b]);
            }
        }
        dp->dirty_cnt = dc;
        dp->epoch_cnt = ec;
        sum_d += dc;
        if (dc > a->max_pg_dirty) a->max_pg_dirty = dc;
        if (ec > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = ec;
    }
    a->total_dirty_est += (sum_d - a->dense_dirty_synced);
    a->dense_dirty_synced = sum_d;
    if (a->epoch_only_bm) a->epoch_only_bm_folds++;
    a->dense_meta_syncs++;
}

static inline __attribute__((always_inline)) DensePage71 *pa71_get_dense(const PackedArena71 *a, uint32_t pg) {
    if (__builtin_expect(a->opt_promo_dense_mode >= GNO_COMPACT16_PROMO_DENSE_PTR, 1)) {
        return a->dense_ptrs[pg];
    }
    uint32_t di = a->emeta[pg].dense_idx_p1;
    return di ? &a->dense_pool[di - 1u] : NULL;
}

#if defined(__AVX512F__)
static inline __attribute__((always_inline)) __mmask16
compact16_empty_mask_w16_avx512(__m512i v_kg, __m512i v_ghi, __m512i v_gmask, const int use_cmpge) {
    if (use_cmpge) {
        return _mm512_cmplt_epu32_mask(v_kg, v_ghi);
    }
    __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
    return (__mmask16)((~live) & 0xFFFFu);
}
#endif

#if defined(__AVX512VL__)
static inline __attribute__((always_inline)) __mmask8
compact16_empty_mask_w8_avx512(__m256i v_kg, __m256i v_ghi, __m256i v_gmask, const int use_cmpge) {
    if (use_cmpge) {
        return _mm256_cmplt_epu32_mask(v_kg, v_ghi);
    }
    __mmask8 live = _mm256_cmpeq_epi32_mask(_mm256_and_si256(v_kg, v_gmask), v_ghi);
    return (__mmask8)((~live) & 0xFFu);
}
#endif

#if defined(__AVX2__)
static inline __attribute__((always_inline)) int
compact16_empty_mask_8_avx2(__m256i v_kg, __m256i v_ghi, __m256i v_ghi_bias,
                         __m256i v_sign, __m256i v_gmask, int ghi_nonneg, const int use_cmpge) {
    if (use_cmpge) {
        __m256i cmp = __builtin_expect(ghi_nonneg, 1)
            ? _mm256_cmpgt_epi32(v_ghi, v_kg)
            : _mm256_cmpgt_epi32(v_ghi_bias, _mm256_xor_si256(v_kg, v_sign));
        return _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
    }
    int live = _mm256_movemask_ps(_mm256_castsi256_ps(
        _mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
    return (~live) & 0xFF;
}
#endif


static inline __attribute__((always_inline)) void pa71_prefetch_op(
    const V71Workload *w, const PackedArena71 *pa, const PackedArena71 *parent_pa,
    uint32_t next_ko, uint32_t filter_gran, const int is_w16, const int use_union, const int dense_fast
) {
    uint32_t rk = next_ko & GNO_COMPACT16_KEY_MASK;
    uint32_t pg = rk >> 9;
    /* Adaptive dense-skip: do not waste hash/load-port cycles prefetching sparse buckets for L1-resident dense pages */
    if (pa->dense_cnt != 0u && (dense_fast ? pa->dense_ptrs[pg] : pa71_get_dense(pa, pg)) != NULL) return;
    if ((int32_t)next_ko < 0) {
        uint32_t b_idx = hash_bucket_v71(rk, pa->bucket_mask, pa->hfn, is_w16);
        if (is_w16) __builtin_prefetch(&((const Bucket16_71 *)pa->bucket_mem)[b_idx].key_gen[0], 1, 3);
        else        __builtin_prefetch(&((const Bucket8_71 *)pa->bucket_mem)[b_idx].key_gen[0], 1, 3);
    } else {
        uint64_t sbit = __builtin_expect(filter_gran == GNO_COMPACT16_FILTER_SECTOR64, 1)
            ? (1ULL << ((rk & 511u) >> 3))
            : ((filter_gran == GNO_COMPACT16_FILTER_LINE128) ? (1ULL << ((rk & 511u) >> 4)) : 1ULL);
        if (use_union && ((pa->union_sector_bm[pg] & sbit) == 0ULL)) {
            __builtin_prefetch(&w->root_flat[rk], 0, 3);
            return;
        }
        if ((pa->sector_bm[pg] & sbit) != 0ULL) {
            uint32_t b_idx = hash_bucket_v71(rk, pa->bucket_mask, pa->hfn, is_w16);
            if (is_w16) __builtin_prefetch(&((const Bucket16_71 *)pa->bucket_mem)[b_idx].key_gen[0], 0, 3);
            else        __builtin_prefetch(&((const Bucket8_71 *)pa->bucket_mem)[b_idx].key_gen[0], 0, 3);
        } else if (parent_pa != NULL && parent_pa->dense_cnt != 0u && pa71_get_dense(parent_pa, pg) != NULL) {
            __builtin_prefetch(&pa71_get_dense(parent_pa, pg)->vals[rk & 511u], 0, 3);
        } else if (parent_pa != NULL && (parent_pa->sector_bm[pg] & sbit) != 0ULL) {
            uint32_t pb_idx = hash_bucket_v71(rk, parent_pa->bucket_mask, parent_pa->hfn, is_w16);
            if (is_w16) __builtin_prefetch(&((const Bucket16_71 *)parent_pa->bucket_mem)[pb_idx].key_gen[0], 0, 3);
            else        __builtin_prefetch(&((const Bucket8_71 *)parent_pa->bucket_mem)[pb_idx].key_gen[0], 0, 3);
        } else {
            __builtin_prefetch(&w->root_flat[rk], 0, 3);
        }
    }
}

static inline __attribute__((always_inline)) int pa71_sparse_probe_core_impl(
    const PackedArena71 *a, uint32_t rk, uint64_t *out_val,
    const int is_w16, const int is_quad, const int use_cmpge,
    uint32_t b_idx_in, const int has_prehash
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = has_prehash ? b_idx_in : hash_bucket_v71(rk, b_mask, a->hfn, is_w16);
    uint32_t step = 1u;

    if (is_w16) {
        const Bucket16_71 *buckets = (const Bucket16_71 *)a->bucket_mem;
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        if (__builtin_expect(use_cmpge, 1)) {
            while (1) {
                const Bucket16_71 *b = &buckets[b_idx];
                __m512i v_kg = _mm512_load_si512((const void *)b->key_gen);
                __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
                if (hit) { *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)]; return 1; }
                if (__builtin_expect(_mm512_cmplt_epu32_mask(v_kg, v_ghi) != 0u, 1)) return 0;
                if (is_quad) b_idx = (b_idx + step++) & b_mask;
                else         b_idx = (b_idx + 1u) & b_mask;
            }
        } else {
            const __m512i v_gmask = _mm512_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
            while (1) {
                const Bucket16_71 *b = &buckets[b_idx];
                __m512i v_kg = _mm512_load_si512((const void *)b->key_gen);
                __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
                if (hit) { *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)]; return 1; }
                __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
                if (__builtin_expect(live != (__mmask16)0xFFFFu, 1)) return 0;
                if (is_quad) b_idx = (b_idx + step++) & b_mask;
                else         b_idx = (b_idx + 1u) & b_mask;
            }
        }
#elif defined(__AVX2__)
        const __m256i v_target   = _mm256_set1_epi32((int)target);
        const __m256i v_gmask    = _mm256_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
        const __m256i v_ghi      = _mm256_set1_epi32((int)g_hi);
        const __m256i v_sign     = _mm256_set1_epi32((int)0x80000000u);
        const __m256i v_ghi_bias = _mm256_xor_si256(v_ghi, v_sign);
        const int ghi_nonneg     = ((int32_t)g_hi >= 0);
        while (1) {
            const Bucket16_71 *b = &buckets[b_idx];
            __m256i v0 = _mm256_load_si256((const __m256i *)&b->key_gen[0]);
            __m256i v1 = _mm256_load_si256((const __m256i *)&b->key_gen[8]);
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            int hit = h0 | (h1 << 8);
            if (hit) {
                *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            int e0 = compact16_empty_mask_8_avx2(v0, v_ghi, v_ghi_bias, v_sign, v_gmask, ghi_nonneg, use_cmpge);
            int e1 = compact16_empty_mask_8_avx2(v1, v_ghi, v_ghi_bias, v_sign, v_gmask, ghi_nonneg, use_cmpge);
            if (__builtin_expect((e0 | (e1 << 8)) != 0, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            const Bucket16_71 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { *out_val = b->val[lane]; return 1; }
                int is_empty = use_cmpge ? (kg < g_hi) : ((kg & ~GNO_COMPACT16_KEY_MASK) != g_hi);
                if (is_empty) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
        const Bucket8_71 *buckets = (const Bucket8_71 *)a->bucket_mem;
#if defined(__AVX512VL__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            const Bucket8_71 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            __mmask8 hit = _mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            __mmask8 empty = compact16_empty_mask_w8_avx512(v_kg, v_ghi, v_gmask, use_cmpge);
            if (__builtin_expect(empty != 0u, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target   = _mm256_set1_epi32((int)target);
        const __m256i v_gmask    = _mm256_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
        const __m256i v_ghi      = _mm256_set1_epi32((int)g_hi);
        const __m256i v_sign     = _mm256_set1_epi32((int)0x80000000u);
        const __m256i v_ghi_bias = _mm256_xor_si256(v_ghi, v_sign);
        const int ghi_nonneg     = ((int32_t)g_hi >= 0);
        while (1) {
            const Bucket8_71 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            int empty = compact16_empty_mask_8_avx2(v_kg, v_ghi, v_ghi_bias, v_sign, v_gmask, ghi_nonneg, use_cmpge);
            if (__builtin_expect(empty != 0, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            const Bucket8_71 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { *out_val = b->val[lane]; return 1; }
                int is_empty = use_cmpge ? (kg < g_hi) : ((kg & ~GNO_COMPACT16_KEY_MASK) != g_hi);
                if (is_empty) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}


static inline __attribute__((always_inline)) int pa71_sparse_probe_impl(
    const PackedArena71 *a, uint32_t rk, uint64_t *out_val,
    const int is_w16, const int is_quad, const int use_cmpge
) {
    return pa71_sparse_probe_core_impl(a, rk, out_val, is_w16, is_quad, use_cmpge, 0u, 0);
}

static inline __attribute__((always_inline)) int pa71_sparse_probe_prehashed_impl(
    const PackedArena71 *a, uint32_t rk, uint64_t *out_val,
    const int is_w16, const int is_quad, const int use_cmpge, uint32_t b_idx
) {
    return pa71_sparse_probe_core_impl(a, rk, out_val, is_w16, is_quad, use_cmpge, b_idx, 1);
}

static inline __attribute__((always_inline)) uint64_t pa71_read_with_parent_impl(
    const V71Workload *w, const PackedArena71 *pa, const PackedArena71 *parent_pa,
    uint32_t rk, uint32_t filter_gran, const int is_w16, const int is_quad, const int parent_quad,
    const int use_union, uint64_t *union_hits, const int use_cmpge, const int dense_fast
) {
    const uint32_t pg = rk >> 9;
    const uint32_t off = rk & 511u;
    if (dense_fast && pa != NULL) {
        const DensePage71 *dp_a = pa->dense_ptrs[pg];
        if (dp_a != NULL) return dp_a->vals[off];
    }
    const int is_subpage = __builtin_expect(filter_gran != GNO_COMPACT16_FILTER_PAGE, 1);
    const uint64_t sbit = __builtin_expect(filter_gran == GNO_COMPACT16_FILTER_SECTOR64, 1)
        ? (1ULL << (off >> 3))
        : ((filter_gran == GNO_COMPACT16_FILTER_LINE128) ? (1ULL << (off >> 4)) : 1ULL);
    if (use_union) {
        if (__builtin_expect((pa->union_sector_bm[pg] & sbit) == 0ULL, 1)) {
            (*union_hits)++;
            return w->root_flat[rk];
        }
    }
    const uint64_t pbit = 1ULL << (pg & 63u);
    const uint32_t pword = pg >> 6;
    if (pa) {
        if (!dense_fast) {
            const DensePage71 *dp_a = pa71_get_dense(pa, pg);
            if (dp_a != NULL) return dp_a->vals[off];
        }
        const int may_hit = is_subpage
            ? ((pa->sector_bm[pg] & sbit) != 0ULL)
            : ((pa->page_dirty_bm[pword] & pbit) != 0ULL);
        if (may_hit) {
            uint64_t v = 0;
            if (pa71_sparse_probe_impl(pa, rk, &v, is_w16, is_quad, use_cmpge)) return v;
        }
    }
    if (parent_pa) {
        const DensePage71 *dp_p = dense_fast ? parent_pa->dense_ptrs[pg] : pa71_get_dense(parent_pa, pg);
        if (dp_p != NULL) return dp_p->vals[off];
        const int may_hit = is_subpage
            ? ((parent_pa->sector_bm[pg] & sbit) != 0ULL)
            : ((parent_pa->page_dirty_bm[pword] & pbit) != 0ULL);
        if (may_hit) {
            uint64_t v = 0;
            if (pa71_sparse_probe_impl(parent_pa, rk, &v, is_w16, parent_quad, use_cmpge)) return v;
        }
    }
    return w->root_flat[rk];
}

static void pa71_copy_parent_page(uint64_t *dst_vals, uint32_t pg, const V71Workload *w,
                                  const PackedArena71 *parent_pa, uint64_t *scan_cnt) {
    if (parent_pa) {
        const DensePage71 *pdp = pa71_get_dense(parent_pa, pg);
        if (pdp != NULL) {
            memcpy(dst_vals, pdp->vals, GNO_COMPACT16_PAGE_BYTES);
        } else {
            memcpy(dst_vals, (w->root_flat + ((size_t)pg << 9)), GNO_COMPACT16_PAGE_BYTES);
            if (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                if (parent_pa->use_slot_chain) {
                    for (int32_t idx = parent_pa->pg_slot_head[pg]; idx >= 0; idx = parent_pa->slot_next[idx]) {
                        if (scan_cnt) (*scan_cnt)++;
                        uint32_t s = parent_pa->dirty_slots[idx];
                        uint32_t rk = pa71_slot_key(parent_pa, s);
                        dst_vals[rk & 511u] = pa71_slot_val(parent_pa, s);
                    }
                } else {
                    for (uint32_t i = 0; i < parent_pa->count; i++) {
                        if (scan_cnt) (*scan_cnt)++;
                        uint32_t s = parent_pa->dirty_slots[i];
                        uint32_t rk = pa71_slot_key(parent_pa, s);
                        if ((rk >> 9) == pg) dst_vals[rk & 511u] = pa71_slot_val(parent_pa, s);
                    }
                }
            }
        }
    } else {
        memcpy(dst_vals, (w->root_flat + ((size_t)pg << 9)), GNO_COMPACT16_PAGE_BYTES);
    }
}

static void pa71_promote_page(PackedArena71 *a, uint32_t pg, const V71Workload *w,
                              const PackedArena71 *parent_pa) {
    if (a->dense_cnt >= GNO_COMPACT16_MAX_DENSE_POOL) return;
    uint32_t idx = a->dense_cnt;
    DensePage71 *dp = &a->dense_pool[idx];
    memset(dp->dirty_bm, 0, sizeof(dp->dirty_bm));
    memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
    dp->dirty_cnt = 0;
    dp->epoch_cnt = 0;

    pa71_copy_parent_page(dp->vals, pg, w, parent_pa, &a->promo_slot_scans);

    uint32_t eg = a->epoch_gen;
    if (a->use_slot_chain) {
        for (int32_t si = a->pg_slot_head[pg]; si >= 0; si = a->slot_next[si]) {
            a->promo_slot_scans++;
            uint32_t s = a->dirty_slots[si];
            uint32_t rk = pa71_slot_key(a, s);
            uint32_t off = rk & 511u;
            dp->vals[off] = pa71_slot_val(a, s);
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) { dp->dirty_bm[off >> 6] |= bit; dp->dirty_cnt++; }
            if (pa71_slot_epoch(a, s) == eg && !(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit; dp->epoch_cnt++;
            }
        }
        a->pg_slot_head[pg] = -1;
    } else {
        for (uint32_t i = 0; i < a->count; i++) {
            a->promo_slot_scans++;
            uint32_t s = a->dirty_slots[i];
            uint32_t rk = pa71_slot_key(a, s);
            if ((rk >> 9) == pg) {
                uint32_t off = rk & 511u;
                dp->vals[off] = pa71_slot_val(a, s);
                uint64_t bit = 1ULL << (off & 63u);
                if (!(dp->dirty_bm[off >> 6] & bit)) { dp->dirty_bm[off >> 6] |= bit; dp->dirty_cnt++; }
                if (pa71_slot_epoch(a, s) == eg && !(dp->epoch_bm[off >> 6] & bit)) {
                    dp->epoch_bm[off >> 6] |= bit; dp->epoch_cnt++;
                }
            }
        }
    }
    a->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
    a->dense_ptrs[pg] = dp;
    a->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
    a->dense_list[a->dense_cnt++] = (uint16_t)pg;
    a->sector_bm[pg] = ~0ULL;
    if (a->union_enabled) a->union_sector_bm[pg] = ~0ULL;
    a->dense_dirty_synced += dp->dirty_cnt;
    a->pages_promoted++;
}

static inline __attribute__((always_inline)) void pa71_record_new_slot(
    PackedArena71 *a, uint32_t pg, uint32_t off, uint32_t slot, ExecMeta71 *em,
    const V71Workload *w, const PackedArena71 *parent_pa, uint32_t filter_gran
) {
    uint32_t ds_idx = a->count++;
    a->dirty_slots[ds_idx] = slot;
    if (a->use_slot_chain) {
        a->slot_next[ds_idx] = a->pg_slot_head[pg];
        a->pg_slot_head[pg] = (int32_t)ds_idx;
    }
    a->epoch_slots[a->epoch_cnt++] = slot;
    uint32_t pe = ++em->epoch_cnt;
    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
    uint64_t pbit = 1ULL << (pg & 63u);
    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
        a->page_dirty_bm[pg >> 6] |= pbit;
        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
    }
    if (__builtin_expect(filter_gran == GNO_COMPACT16_FILTER_SECTOR64, 1)) {
        uint64_t sb = 1ULL << (off >> 3);
        a->sector_bm[pg] |= sb;
        if (a->union_enabled) a->union_sector_bm[pg] |= sb;
    } else if (filter_gran == GNO_COMPACT16_FILTER_LINE128) {
        uint64_t sb = 1ULL << (off >> 4);
        a->sector_bm[pg] |= sb;
        if (a->union_enabled) a->union_sector_bm[pg] |= sb;
    } else {
        if (a->union_enabled) a->union_sector_bm[pg] = ~0ULL;
    }
    uint32_t pd = ++em->dirty_cnt;
    if (pd == 1u) a->active_pages++;
    a->total_dirty_est++;
    if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
    if (__builtin_expect(pd >= a->promote_thresh, 0)) {
        if (a->dense_lazy_meta && a->dense_cnt > 0u) pa71_sync_dense_counts(a);
        if (should_promote_v71(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult)) {
            pa71_promote_page(a, pg, w, parent_pa);
        }
    }
}

static inline __attribute__((always_inline)) uint32_t pa71_exec_put_core_impl(
    PackedArena71 *a, uint32_t rk, uint64_t val, const V71Workload *w,
    const PackedArena71 *parent_pa, uint32_t filter_gran,
    uint64_t *old_val, uint64_t *hot_ow_cnt,
    const int is_w16, const int is_quad, const int use_cmpge, const int dense_fast,
    uint32_t b_idx_in, const int has_prehash
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    DensePage71 *dp = dense_fast ? a->dense_ptrs[pg] : pa71_get_dense(a, pg);
    if (dp != NULL) {
        *old_val = dp->vals[off];
        dp->vals[off] = val;
        uint32_t widx = off >> 6;
        uint64_t bit = 1ULL << (off & 63u);
        if (__builtin_expect(a->dense_lazy_meta != 0u, 1)) {
            if (__builtin_expect(a->epoch_only_bm == 0u, 0)) {
                dp->dirty_bm[widx] |= bit;
            }
            dp->epoch_bm[widx] |= bit;
            return GNO_COMPACT16_UNDO_DENSE_SLOT | GNO_COMPACT16_UNDO_EXISTED_BIT;
        }
        if (dense_fast == 2) {
            uint64_t old_eb = dp->epoch_bm[widx];
            if (__builtin_expect((old_eb & bit) == 0ULL, 0)) {
                dp->epoch_bm[widx] = old_eb | bit;
                uint32_t ec = ++dp->epoch_cnt;
                if (ec > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = ec;
                uint64_t old_db = dp->dirty_bm[widx];
                if ((old_db & bit) == 0ULL) {
                    dp->dirty_bm[widx] = old_db | bit;
                    uint32_t dc = ++dp->dirty_cnt;
                    a->total_dirty_est++;
                    if (dc > a->max_pg_dirty) a->max_pg_dirty = dc;
                }
            } else if (hot_ow_cnt) {
                (*hot_ow_cnt)++;
            }
        } else {
            uint64_t old_db = dp->dirty_bm[widx];
            uint64_t old_eb = dp->epoch_bm[widx];
            uint32_t new_d = ((old_db & bit) == 0ULL);
            uint32_t new_e = ((old_eb & bit) == 0ULL);
            dp->dirty_bm[widx] = old_db | bit;
            dp->epoch_bm[widx] = old_eb | bit;
            uint32_t dc = dp->dirty_cnt + new_d;
            uint32_t ec = dp->epoch_cnt + new_e;
            dp->dirty_cnt = dc;
            dp->epoch_cnt = ec;
            a->total_dirty_est += new_d;
            if (dc > a->max_pg_dirty) a->max_pg_dirty = dc;
            if (ec > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = ec;
        }
        return GNO_COMPACT16_UNDO_DENSE_SLOT | GNO_COMPACT16_UNDO_EXISTED_BIT;
    }

    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    ExecMeta71 *em = &a->emeta[pg];
    uint32_t eg = a->epoch_gen;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = has_prehash ? b_idx_in : hash_bucket_v71(rk, b_mask, a->hfn, is_w16);
    uint32_t step = 1u;

    if (is_w16) {
        Bucket16_71 *buckets = (Bucket16_71 *)a->bucket_mem;
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            Bucket16_71 *b = &buckets[b_idx];
            __m512i v_kg = _mm512_load_si512((const void *)b->key_gen);
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 4u) | lane;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot | GNO_COMPACT16_UNDO_EXISTED_BIT;
            }
            __mmask16 empty = compact16_empty_mask_w16_avx512(v_kg, v_ghi, v_gmask, use_cmpge);
            if (__builtin_expect(empty != 0u, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)empty);
                uint32_t slot = (b_idx << 4u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                pa71_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target   = _mm256_set1_epi32((int)target);
        const __m256i v_gmask    = _mm256_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
        const __m256i v_ghi      = _mm256_set1_epi32((int)g_hi);
        const __m256i v_sign     = _mm256_set1_epi32((int)0x80000000u);
        const __m256i v_ghi_bias = _mm256_xor_si256(v_ghi, v_sign);
        const int ghi_nonneg     = ((int32_t)g_hi >= 0);
        while (1) {
            Bucket16_71 *b = &buckets[b_idx];
            __m256i v0 = _mm256_load_si256((const __m256i *)&b->key_gen[0]);
            __m256i v1 = _mm256_load_si256((const __m256i *)&b->key_gen[8]);
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            int hit = h0 | (h1 << 8);
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 4u) | lane;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot | GNO_COMPACT16_UNDO_EXISTED_BIT;
            }
            int e0 = compact16_empty_mask_8_avx2(v0, v_ghi, v_ghi_bias, v_sign, v_gmask, ghi_nonneg, use_cmpge);
            int e1 = compact16_empty_mask_8_avx2(v1, v_ghi, v_ghi_bias, v_sign, v_gmask, ghi_nonneg, use_cmpge);
            int empty = e0 | (e1 << 8);
            if (__builtin_expect(empty != 0, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)empty);
                uint32_t slot = (b_idx << 4u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                pa71_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket16_71 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) {
                    uint32_t slot = (b_idx << 4u) | lane;
                    *old_val = b->val[lane]; b->val[lane] = val;
                    if (b->epoch_stamp[lane] != eg) {
                        b->epoch_stamp[lane] = eg; a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot | GNO_COMPACT16_UNDO_EXISTED_BIT;
                }
                int is_empty = use_cmpge ? (kg < g_hi) : ((kg & ~GNO_COMPACT16_KEY_MASK) != g_hi);
                if (is_empty) {
                    uint32_t slot = (b_idx << 4u) | lane;
                    b->key_gen[lane] = target; b->epoch_stamp[lane] = eg; b->val[lane] = val;
                    pa71_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                    return slot;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
        Bucket8_71 *buckets = (Bucket8_71 *)a->bucket_mem;
#if defined(__AVX512VL__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket8_71 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            __mmask8 hit = _mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 3u) | lane;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot | GNO_COMPACT16_UNDO_EXISTED_BIT;
            }
            __mmask8 empty = compact16_empty_mask_w8_avx512(v_kg, v_ghi, v_gmask, use_cmpge);
            if (__builtin_expect(empty != 0u, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)empty);
                uint32_t slot = (b_idx << 3u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                pa71_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target   = _mm256_set1_epi32((int)target);
        const __m256i v_gmask    = _mm256_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
        const __m256i v_ghi      = _mm256_set1_epi32((int)g_hi);
        const __m256i v_sign     = _mm256_set1_epi32((int)0x80000000u);
        const __m256i v_ghi_bias = _mm256_xor_si256(v_ghi, v_sign);
        const int ghi_nonneg     = ((int32_t)g_hi >= 0);
        while (1) {
            Bucket8_71 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 3u) | lane;
                *old_val = b->val[lane]; b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg; a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot | GNO_COMPACT16_UNDO_EXISTED_BIT;
            }
            int empty = compact16_empty_mask_8_avx2(v_kg, v_ghi, v_ghi_bias, v_sign, v_gmask, ghi_nonneg, use_cmpge);
            if (__builtin_expect(empty != 0, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)empty);
                uint32_t slot = (b_idx << 3u) | lane;
                b->key_gen[lane] = target; b->epoch_stamp[lane] = eg; b->val[lane] = val;
                pa71_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket8_71 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) {
                    uint32_t slot = (b_idx << 3u) | lane;
                    *old_val = b->val[lane]; b->val[lane] = val;
                    if (b->epoch_stamp[lane] != eg) {
                        b->epoch_stamp[lane] = eg; a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot | GNO_COMPACT16_UNDO_EXISTED_BIT;
                }
                int is_empty = use_cmpge ? (kg < g_hi) : ((kg & ~GNO_COMPACT16_KEY_MASK) != g_hi);
                if (is_empty) {
                    uint32_t slot = (b_idx << 3u) | lane;
                    b->key_gen[lane] = target; b->epoch_stamp[lane] = eg; b->val[lane] = val;
                    pa71_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                    return slot;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

static inline __attribute__((always_inline)) uint32_t pa71_exec_put_impl(
    PackedArena71 *a, uint32_t rk, uint64_t val, const V71Workload *w,
    const PackedArena71 *parent_pa, uint32_t filter_gran,
    uint64_t *old_val, uint64_t *hot_ow_cnt,
    const int is_w16, const int is_quad, const int use_cmpge, const int dense_fast
) {
    return pa71_exec_put_core_impl(a, rk, val, w, parent_pa, filter_gran, old_val, hot_ow_cnt, is_w16, is_quad, use_cmpge, dense_fast, 0u, 0);
}

static inline __attribute__((always_inline)) uint32_t pa71_exec_put_prehashed_impl(
    PackedArena71 *a, uint32_t rk, uint64_t val, const V71Workload *w,
    const PackedArena71 *parent_pa, uint32_t filter_gran,
    uint64_t *old_val, uint64_t *hot_ow_cnt,
    const int is_w16, const int is_quad, const int use_cmpge, const int dense_fast, uint32_t b_idx
) {
    return pa71_exec_put_core_impl(a, rk, val, w, parent_pa, filter_gran, old_val, hot_ow_cnt, is_w16, is_quad, use_cmpge, dense_fast, b_idx, 1);
}

static inline __attribute__((always_inline)) void pa71_rec_put_core_impl(
    PackedArena71 *a, uint32_t rk, uint64_t val, uint32_t filter_gran,
    const int is_w16, const int is_quad, const int use_cmpge,
    uint32_t b_idx_in, const int has_prehash
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = has_prehash ? b_idx_in : hash_bucket_v71(rk, b_mask, a->hfn, is_w16);
    uint32_t step = 1u;

    if (is_w16) {
        Bucket16_71 *buckets = (Bucket16_71 *)a->bucket_mem;
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            Bucket16_71 *b = &buckets[b_idx];
            __m512i v_kg = _mm512_load_si512((const void *)b->key_gen);
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            __mmask16 empty = compact16_empty_mask_w16_avx512(v_kg, v_ghi, v_gmask, use_cmpge);
            if (__builtin_expect(empty != 0u, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)empty);
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_COMPACT16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_COMPACT16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target   = _mm256_set1_epi32((int)target);
        const __m256i v_gmask    = _mm256_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
        const __m256i v_ghi      = _mm256_set1_epi32((int)g_hi);
        const __m256i v_sign     = _mm256_set1_epi32((int)0x80000000u);
        const __m256i v_ghi_bias = _mm256_xor_si256(v_ghi, v_sign);
        const int ghi_nonneg     = ((int32_t)g_hi >= 0);
        while (1) {
            Bucket16_71 *b = &buckets[b_idx];
            __m256i v0 = _mm256_load_si256((const __m256i *)&b->key_gen[0]);
            __m256i v1 = _mm256_load_si256((const __m256i *)&b->key_gen[8]);
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            int hit = h0 | (h1 << 8);
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            int e0 = compact16_empty_mask_8_avx2(v0, v_ghi, v_ghi_bias, v_sign, v_gmask, ghi_nonneg, use_cmpge);
            int e1 = compact16_empty_mask_8_avx2(v1, v_ghi, v_ghi_bias, v_sign, v_gmask, ghi_nonneg, use_cmpge);
            int empty = e0 | (e1 << 8);
            if (__builtin_expect(empty != 0, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)empty);
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_COMPACT16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_COMPACT16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket16_71 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { b->val[lane] = val; return; }
                int is_empty = use_cmpge ? (kg < g_hi) : ((kg & ~GNO_COMPACT16_KEY_MASK) != g_hi);
                if (is_empty) {
                    b->key_gen[lane] = target; b->val[lane] = val;
                    uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                    if (filter_gran == GNO_COMPACT16_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_COMPACT16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
        Bucket8_71 *buckets = (Bucket8_71 *)a->bucket_mem;
#if defined(__AVX512VL__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket8_71 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            __mmask8 hit = _mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            __mmask8 empty = compact16_empty_mask_w8_avx512(v_kg, v_ghi, v_gmask, use_cmpge);
            if (__builtin_expect(empty != 0u, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)empty);
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_COMPACT16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_COMPACT16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target   = _mm256_set1_epi32((int)target);
        const __m256i v_gmask    = _mm256_set1_epi32((int)(~GNO_COMPACT16_KEY_MASK));
        const __m256i v_ghi      = _mm256_set1_epi32((int)g_hi);
        const __m256i v_sign     = _mm256_set1_epi32((int)0x80000000u);
        const __m256i v_ghi_bias = _mm256_xor_si256(v_ghi, v_sign);
        const int ghi_nonneg     = ((int32_t)g_hi >= 0);
        while (1) {
            Bucket8_71 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            int empty = compact16_empty_mask_8_avx2(v_kg, v_ghi, v_ghi_bias, v_sign, v_gmask, ghi_nonneg, use_cmpge);
            if (__builtin_expect(empty != 0, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)empty);
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_COMPACT16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_COMPACT16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket8_71 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { b->val[lane] = val; return; }
                int is_empty = use_cmpge ? (kg < g_hi) : ((kg & ~GNO_COMPACT16_KEY_MASK) != g_hi);
                if (is_empty) {
                    b->key_gen[lane] = target; b->val[lane] = val;
                    uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                    if (filter_gran == GNO_COMPACT16_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_COMPACT16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

static inline __attribute__((always_inline)) void pa71_rec_put_impl(
    PackedArena71 *a, uint32_t rk, uint64_t val, uint32_t filter_gran,
    const int is_w16, const int is_quad, const int use_cmpge
) {
    pa71_rec_put_core_impl(a, rk, val, filter_gran, is_w16, is_quad, use_cmpge, 0u, 0);
}

static inline __attribute__((always_inline)) void pa71_rec_put_prehashed_impl(
    PackedArena71 *a, uint32_t rk, uint64_t val, uint32_t filter_gran,
    const int is_w16, const int is_quad, const int use_cmpge, uint32_t b_idx
) {
    pa71_rec_put_core_impl(a, rk, val, filter_gran, is_w16, is_quad, use_cmpge, b_idx, 1);
}
