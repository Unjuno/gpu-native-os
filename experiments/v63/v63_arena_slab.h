#define PACKED63_BITS          15u
#define PACKED63_CAP           (1u << PACKED63_BITS)
#define PACKED63_NUM_BUCKETS4  (PACKED63_CAP >> 2u)
#define PACKED63_NUM_BUCKETS8  (PACKED63_CAP >> 3u)

typedef struct __attribute__((aligned(64))) {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
} Bucket4_63;

typedef struct __attribute__((aligned(128))) {
    uint32_t key_gen[8];
    uint32_t epoch_stamp[8];
    uint64_t val[8];
} Bucket8_63;

typedef union __attribute__((aligned(128))) {
    Bucket4_63 b4[PACKED63_NUM_BUCKETS4];
    Bucket8_63 b8[PACKED63_NUM_BUCKETS8];
} BucketSlab63;

typedef struct {
    BucketSlab63 *slab;
    DensePage63  *dense_pool;
    size_t        slab_hwm_bytes;
    uint64_t      slab_zeroed_bytes;
    uint32_t      gen_hi;
    uint32_t      gen;
    uint32_t      epoch_gen;
    uint32_t      bucket_mask;
    uint32_t      bucket_shift;
    uint32_t      run_bshift_min;
    uint32_t      run_bshift_max;
    uint32_t      hfn;
    uint32_t      use_quad;
    uint32_t      bucket_mode;
    uint32_t      last_bucket_mode;
    uint32_t      dense_cnt;
    uint32_t      count;
    uint32_t      epoch_cnt;
    uint32_t     *dirty_slots;
    uint32_t     *epoch_slots;
    uint32_t      total_dirty_est;
    uint32_t      promote_thresh;
    uint32_t      skew_mult;
    uint32_t      touched_cnt;
    uint64_t      page_dirty_bm[GNO_GT_NUM_PAGES / 64u];
    uint64_t      dense_bm[GNO_GT_NUM_PAGES / 64u];

    uint64_t      pages_promoted;
    uint64_t      sparse_resets;
    uint64_t      gen_wraps;
    uint64_t      bucket_overflows;
    uint32_t      max_pg_dirty;
    uint32_t      max_epoch_pg_dirty;
    uint32_t      active_pages;
    uint64_t      sector_bm[GNO_GT_NUM_PAGES];
    uint16_t      dense_slot[GNO_GT_NUM_PAGES];
    ExecMeta63    emeta[GNO_GT_NUM_PAGES];
    uint16_t      touched_pages[GNO_GT_NUM_PAGES];
    uint16_t      dense_list[GNO_GT_MAX_DENSE_POOL];
} PackedArena63;

static void pa63_init(PackedArena63 *a) {
    memset(a, 0, sizeof(*a));
    void *mem = NULL;
    if (posix_memalign(&mem, 128u, sizeof(BucketSlab63)) != 0 || mem == NULL) abort();
    memset(mem, 0, sizeof(BucketSlab63));
    a->slab = (BucketSlab63 *)mem;
    a->slab_hwm_bytes = 0u;
    a->slab_zeroed_bytes = 0ULL;
    a->dirty_slots = (uint32_t *)malloc(PACKED63_CAP * sizeof(uint32_t));
    a->epoch_slots = (uint32_t *)malloc(PACKED63_CAP * sizeof(uint32_t));
    a->dense_pool = (DensePage63 *)malloc(GNO_GT_MAX_DENSE_POOL * sizeof(DensePage63));
    a->gen = 1u;
    a->gen_hi = 1u << GNO_GT_KEY_BITS;
    a->epoch_gen = 1u;
    a->last_bucket_mode = GNO_GT_MODE_GT_B4;
}

static void pa63_free(PackedArena63 *a) {
    free(a->slab);
    free(a->dirty_slots); free(a->epoch_slots); free(a->dense_pool);
    memset(a, 0, sizeof(*a));
}

static inline void pa63_reset(PackedArena63 *a, uint32_t hfn, uint32_t expected_recs,
                              uint32_t promote_thresh, uint32_t skew_mult,
                              uint32_t load_factor_pct, uint32_t use_quad, uint32_t bucket_mode) {
    uint32_t lf_pct = (load_factor_pct >= 25u && load_factor_pct <= 90u) ? load_factor_pct : 70u;
    uint32_t need = (uint32_t)(((uint64_t)(expected_recs + 32u) * 100ULL) / (uint64_t)lf_pct) + 64u;
    uint32_t cap = 256u;
    while (cap < need && cap < PACKED63_CAP) cap <<= 1;
    const size_t active_bytes = (size_t)cap * 16u; /* exact for both B4 (64B/4) and B8 (128B/8) */

    if (bucket_mode != a->last_bucket_mode) {
        if (a->slab_hwm_bytes > 0u) {
            memset(a->slab, 0, a->slab_hwm_bytes);
            a->slab_zeroed_bytes += (uint64_t)a->slab_hwm_bytes;
        }
        a->last_bucket_mode = bucket_mode;
        a->gen = 1u;
        a->epoch_gen = 1u;
        a->slab_hwm_bytes = active_bytes;
    } else {
        a->gen++;
        a->epoch_gen++;
        if (__builtin_expect(a->gen > GNO_GT_GEN_MAX || a->epoch_gen == 0u, 0)) {
            if (a->slab_hwm_bytes > 0u) {
                memset(a->slab, 0, a->slab_hwm_bytes);
                a->slab_zeroed_bytes += (uint64_t)a->slab_hwm_bytes;
            }
            if (a->gen > GNO_GT_GEN_MAX) a->gen_wraps++;
            a->gen = 1u;
            a->epoch_gen = 1u;
            a->slab_hwm_bytes = active_bytes;
        } else if (active_bytes > a->slab_hwm_bytes) {
            a->slab_hwm_bytes = active_bytes;
        }
    }
    a->gen_hi = a->gen << GNO_GT_KEY_BITS;
    a->hfn = hfn;
    a->use_quad = use_quad;
    a->bucket_mode = bucket_mode;
    a->promote_thresh = promote_thresh;
    a->skew_mult = skew_mult;
    a->count = 0;
    a->epoch_cnt = 0;
    a->total_dirty_est = 0;
    a->pages_promoted = 0;
    a->max_pg_dirty = 0;
    a->max_epoch_pg_dirty = 0;
    a->active_pages = 0;
    uint32_t num_buckets = (bucket_mode == GNO_GT_MODE_GT_B8) ? (cap >> 3u) : (cap >> 2u);
    uint32_t bucket_bits = (uint32_t)__builtin_ctz(num_buckets);
    a->bucket_mask = num_buckets - 1u;
    a->bucket_shift = 32u - bucket_bits;
    if (a->bucket_shift < a->run_bshift_min) a->run_bshift_min = a->bucket_shift;
    if (a->bucket_shift > a->run_bshift_max) a->run_bshift_max = a->bucket_shift;

    memset(a->page_dirty_bm, 0, sizeof(a->page_dirty_bm));
    memset(a->dense_bm, 0, sizeof(a->dense_bm));

    if (a->touched_cnt < 128u) {
        for (uint32_t i = 0; i < a->touched_cnt; i++) {
            uint32_t pg = a->touched_pages[i];
            a->sector_bm[pg] = 0ULL;
            a->dense_slot[pg] = 0u;
            a->emeta[pg].dirty_cnt = 0u;
            a->emeta[pg].epoch_cnt = 0u;
        }
        for (uint32_t i = 0; i < a->dense_cnt; i++) {
            a->dense_slot[a->dense_list[i]] = 0u;
        }
        a->sparse_resets++;
    } else {
        memset(a->sector_bm, 0, sizeof(a->sector_bm));
        memset(a->dense_slot, 0, sizeof(a->dense_slot));
        memset(a->emeta, 0, sizeof(a->emeta));
    }
    a->dense_cnt = 0;
    a->touched_cnt = 0u;
}

static inline __attribute__((always_inline)) int pa63_sparse_probe_b4(
    const PackedArena63 *a, uint32_t rk, uint64_t *out_val, uint32_t hfn, const int is_quad, const int hfn_c
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_shift = a->bucket_shift;
    uint32_t b_idx = hash_bucket_v63_c(rk, b_mask, b_shift, hfn, 2u, hfn_c);
    uint32_t step = 1u;
    const Bucket4_63 *buckets = a->slab->b4;
#if defined(__SSE2__)
    const __m128i v_target = _mm_set1_epi32((int)target);
    const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_GT_KEY_MASK));
    const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
    while (1) {
        const Bucket4_63 *b = &buckets[b_idx];
        __m128i v_kg = _mm_load_si128((const __m128i *)b->key_gen);
        int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
            return 1;
        }
        int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xF, 1)) return 0;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        const Bucket4_63 *b = &buckets[b_idx];
        for (uint32_t lane = 0; lane < 4u; lane++) {
            uint32_t kg = b->key_gen[lane];
            if (kg == target) { *out_val = b->val[lane]; return 1; }
            if ((kg & ~GNO_GT_KEY_MASK) != g_hi) return 0;
        }
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) int pa63_sparse_probe_b8(
    const PackedArena63 *a, uint32_t rk, uint64_t *out_val, uint32_t hfn, const int is_quad, const int hfn_c
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_shift = a->bucket_shift;
    uint32_t b_idx = hash_bucket_v63_c(rk, b_mask, b_shift, hfn, 3u, hfn_c);
    uint32_t step = 1u;
    const Bucket8_63 *buckets = a->slab->b8;
#if defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_GT_KEY_MASK));
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        const Bucket8_63 *b = &buckets[b_idx];
        __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
        int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
            return 1;
        }
        int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xFF, 1)) return 0;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        const Bucket8_63 *b = &buckets[b_idx];
        for (uint32_t lane = 0; lane < 8u; lane++) {
            uint32_t kg = b->key_gen[lane];
            if (kg == target) { *out_val = b->val[lane]; return 1; }
            if ((kg & ~GNO_GT_KEY_MASK) != g_hi) return 0;
        }
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) int pa63_sparse_probe_impl(
    const PackedArena63 *a, uint32_t rk, uint64_t *out_val, uint32_t hfn, const int is_quad, const int is_b8, const int hfn_c
) {
    if (is_b8) return pa63_sparse_probe_b8(a, rk, out_val, hfn, is_quad, hfn_c);
    return pa63_sparse_probe_b4(a, rk, out_val, hfn, is_quad, hfn_c);
}

static inline __attribute__((always_inline)) uint64_t pa63_read_with_parent_impl(
    const V63Workload *w, const PackedArena63 *pa, const PackedArena63 *parent_pa,
    uint32_t rk, uint32_t filter_gran, uint32_t hfn,
    const int is_quad, const int parent_quad, const int is_sec64, const int is_b8, const int parent_b8, const int hfn_c
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (pa) {
        if (pa->dense_cnt != 0u) {
            uint16_t ds = pa->dense_slot[pg];
            if (__builtin_expect(ds != 0u, 0)) {
                return pa->dense_pool[ds - 1u].vals[off];
            }
        }
        int may_hit;
        if (is_sec64 || filter_gran == GNO_GT_FILTER_SECTOR64) {
            may_hit = (pa->sector_bm[pg] & (1ULL << (off >> 3))) != 0ULL;
        } else if (filter_gran == GNO_GT_FILTER_LINE128) {
            may_hit = (pa->sector_bm[pg] & (1ULL << (off >> 4))) != 0ULL;
        } else {
            may_hit = (pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) != 0ULL;
        }
        if (may_hit) {
            uint64_t v = 0;
            if (pa63_sparse_probe_impl(pa, rk, &v, hfn, is_quad, is_b8, hfn_c)) return v;
        }
    }
    if (parent_pa) {
        if (parent_pa->dense_cnt != 0u) {
            uint16_t pds = parent_pa->dense_slot[pg];
            if (__builtin_expect(pds != 0u, 0)) {
                return parent_pa->dense_pool[pds - 1u].vals[off];
            }
        }
        int may_hit;
        if (is_sec64 || filter_gran == GNO_GT_FILTER_SECTOR64) {
            may_hit = (parent_pa->sector_bm[pg] & (1ULL << (off >> 3))) != 0ULL;
        } else if (filter_gran == GNO_GT_FILTER_LINE128) {
            may_hit = (parent_pa->sector_bm[pg] & (1ULL << (off >> 4))) != 0ULL;
        } else {
            may_hit = (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) != 0ULL;
        }
        if (may_hit) {
            uint64_t v = 0;
            if (pa63_sparse_probe_impl(parent_pa, rk, &v, parent_pa->hfn, parent_quad, parent_b8, hfn_c)) return v;
        }
    }
    return w->root_pages[pg][off];
}

static inline uint32_t pa63_slot_rk(const PackedArena63 *a, uint32_t s) {
    if (a->bucket_mode == GNO_GT_MODE_GT_B8) {
        return a->slab->b8[s >> 3u].key_gen[s & 7u] & GNO_GT_KEY_MASK;
    }
    return a->slab->b4[s >> 2u].key_gen[s & 3u] & GNO_GT_KEY_MASK;
}

static inline uint64_t pa63_slot_val(const PackedArena63 *a, uint32_t s) {
    if (a->bucket_mode == GNO_GT_MODE_GT_B8) {
        return a->slab->b8[s >> 3u].val[s & 7u];
    }
    return a->slab->b4[s >> 2u].val[s & 3u];
}

static inline uint32_t pa63_slot_epoch(const PackedArena63 *a, uint32_t s) {
    if (a->bucket_mode == GNO_GT_MODE_GT_B8) {
        return a->slab->b8[s >> 3u].epoch_stamp[s & 7u];
    }
    return a->slab->b4[s >> 2u].epoch_stamp[s & 3u];
}

static void pa63_copy_parent_page(uint64_t *dst_vals, uint32_t pg, const V63Workload *w,
                                  const PackedArena63 *parent_pa) {
    if (parent_pa) {
        uint16_t di = parent_pa->dense_slot[pg];
        if (di != 0u) {
            memcpy(dst_vals, parent_pa->dense_pool[di - 1u].vals, GNO_GT_PAGE_BYTES);
        } else {
            memcpy(dst_vals, w->root_pages[pg], GNO_GT_PAGE_BYTES);
            if (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                for (uint32_t i = 0; i < parent_pa->count; i++) {
                    uint32_t s = parent_pa->dirty_slots[i];
                    uint32_t rk = pa63_slot_rk(parent_pa, s);
                    if ((rk >> 9) == pg) dst_vals[rk & 511u] = pa63_slot_val(parent_pa, s);
                }
            }
        }
    } else {
        memcpy(dst_vals, w->root_pages[pg], GNO_GT_PAGE_BYTES);
    }
}

static void pa63_promote_page(PackedArena63 *a, uint32_t pg, const V63Workload *w,
                              const PackedArena63 *parent_pa) {
    if (a->dense_cnt >= GNO_GT_MAX_DENSE_POOL) return;
    uint32_t idx = a->dense_cnt;
    DensePage63 *dp = &a->dense_pool[idx];
    memset(dp->dirty_bm, 0, sizeof(dp->dirty_bm));
    memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
    dp->dirty_cnt = 0;
    dp->epoch_cnt = 0;

    pa63_copy_parent_page(dp->vals, pg, w, parent_pa);

    uint32_t eg = a->epoch_gen;
    for (uint32_t i = 0; i < a->count; i++) {
        uint32_t s = a->dirty_slots[i];
        uint32_t rk = pa63_slot_rk(a, s);
        if ((rk >> 9) == pg) {
            uint32_t off = rk & 511u;
            dp->vals[off] = pa63_slot_val(a, s);
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) { dp->dirty_bm[off >> 6] |= bit; dp->dirty_cnt++; }
            if (pa63_slot_epoch(a, s) == eg && !(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit; dp->epoch_cnt++;
            }
        }
    }
    a->dense_slot[pg] = (uint16_t)(idx + 1u);
    a->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
    a->dense_list[a->dense_cnt++] = (uint16_t)pg;
    a->pages_promoted++;
}

static inline __attribute__((always_inline)) uint32_t pa63_exec_put_b4(
    PackedArena63 *a, uint32_t rk, uint64_t val, const V63Workload *w,
    const PackedArena63 *parent_pa, uint32_t filter_gran, uint32_t hfn,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64, const int hfn_c
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (a->dense_cnt != 0u) {
        uint16_t di = a->dense_slot[pg];
        if (__builtin_expect(di != 0u, 0)) {
            DensePage63 *dp = &a->dense_pool[di - 1u];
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

    ExecMeta63 *em = &a->emeta[pg];
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t eg = a->epoch_gen;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_shift = a->bucket_shift;
    uint32_t b_idx = hash_bucket_v63_c(rk, b_mask, b_shift, hfn, 2u, hfn_c);
    uint32_t step = 1u;
    Bucket4_63 *buckets = a->slab->b4;
#if defined(__SSE2__)
    const __m128i v_target = _mm_set1_epi32((int)target);
    const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_GT_KEY_MASK));
    const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
    while (1) {
        Bucket4_63 *b = &buckets[b_idx];
        __m128i v_kg = _mm_load_si128((const __m128i *)b->key_gen);
        int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
            uint32_t slot = (b_idx << 2u) | lane;
            *existed = 1;
            *old_val = b->val[lane];
            b->val[lane] = val;
            if (b->epoch_stamp[lane] != eg) {
                b->epoch_stamp[lane] = eg;
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++em->epoch_cnt;
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            }
            return slot;
        }
        int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xF));
            uint32_t slot = (b_idx << 2u) | lane;
            b->key_gen[lane] = target;
            b->epoch_stamp[lane] = eg;
            b->val[lane] = val;
            a->dirty_slots[a->count++] = slot;
            a->epoch_slots[a->epoch_cnt++] = slot;
            uint32_t pe = ++em->epoch_cnt;
            if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            uint64_t pbit = 1ULL << (pg & 63u);
            if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                a->page_dirty_bm[pg >> 6] |= pbit;
                a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
            }
            if (is_sec64 || filter_gran == GNO_GT_FILTER_SECTOR64) {
                a->sector_bm[pg] |= (1ULL << (off >> 3));
            } else if (filter_gran == GNO_GT_FILTER_LINE128) {
                a->sector_bm[pg] |= (1ULL << (off >> 4));
            }
            uint32_t pd = ++em->dirty_cnt;
            if (pd == 1u) a->active_pages++;
            a->total_dirty_est++;
            if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
            *existed = 0;
            if (__builtin_expect(should_promote_v63(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult), 0)) {
                pa63_promote_page(a, pg, w, parent_pa);
            }
            return slot;
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        Bucket4_63 *b = &buckets[b_idx];
        for (uint32_t lane = 0; lane < 4u; lane++) {
            uint32_t kg = b->key_gen[lane];
            if (kg == target) {
                uint32_t slot = (b_idx << 2u) | lane;
                *existed = 1;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            if ((kg & ~GNO_GT_KEY_MASK) != g_hi) {
                uint32_t slot = (b_idx << 2u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                a->dirty_slots[a->count++] = slot;
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++em->epoch_cnt;
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (is_sec64 || filter_gran == GNO_GT_FILTER_SECTOR64) {
                    a->sector_bm[pg] |= (1ULL << (off >> 3));
                } else if (filter_gran == GNO_GT_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << (off >> 4));
                }
                uint32_t pd = ++em->dirty_cnt;
                if (pd == 1u) a->active_pages++;
                a->total_dirty_est++;
                if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
                *existed = 0;
                if (should_promote_v63(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult)) {
                    pa63_promote_page(a, pg, w, parent_pa);
                }
                return slot;
            }
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) uint32_t pa63_exec_put_b8(
    PackedArena63 *a, uint32_t rk, uint64_t val, const V63Workload *w,
    const PackedArena63 *parent_pa, uint32_t filter_gran, uint32_t hfn,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64, const int hfn_c
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (a->dense_cnt != 0u) {
        uint16_t di = a->dense_slot[pg];
        if (__builtin_expect(di != 0u, 0)) {
            DensePage63 *dp = &a->dense_pool[di - 1u];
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

    ExecMeta63 *em = &a->emeta[pg];
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t eg = a->epoch_gen;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_shift = a->bucket_shift;
    uint32_t b_idx = hash_bucket_v63_c(rk, b_mask, b_shift, hfn, 3u, hfn_c);
    uint32_t step = 1u;
    Bucket8_63 *buckets = a->slab->b8;
#if defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_GT_KEY_MASK));
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        Bucket8_63 *b = &buckets[b_idx];
        __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
        int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
            uint32_t slot = (b_idx << 3u) | lane;
            *existed = 1;
            *old_val = b->val[lane];
            b->val[lane] = val;
            if (b->epoch_stamp[lane] != eg) {
                b->epoch_stamp[lane] = eg;
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++em->epoch_cnt;
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            }
            return slot;
        }
        int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xFF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
            uint32_t slot = (b_idx << 3u) | lane;
            b->key_gen[lane] = target;
            b->epoch_stamp[lane] = eg;
            b->val[lane] = val;
            a->dirty_slots[a->count++] = slot;
            a->epoch_slots[a->epoch_cnt++] = slot;
            uint32_t pe = ++em->epoch_cnt;
            if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            uint64_t pbit = 1ULL << (pg & 63u);
            if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                a->page_dirty_bm[pg >> 6] |= pbit;
                a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
            }
            if (is_sec64 || filter_gran == GNO_GT_FILTER_SECTOR64) {
                a->sector_bm[pg] |= (1ULL << (off >> 3));
            } else if (filter_gran == GNO_GT_FILTER_LINE128) {
                a->sector_bm[pg] |= (1ULL << (off >> 4));
            }
            uint32_t pd = ++em->dirty_cnt;
            if (pd == 1u) a->active_pages++;
            a->total_dirty_est++;
            if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
            *existed = 0;
            if (__builtin_expect(should_promote_v63(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult), 0)) {
                pa63_promote_page(a, pg, w, parent_pa);
            }
            return slot;
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        Bucket8_63 *b = &buckets[b_idx];
        for (uint32_t lane = 0; lane < 8u; lane++) {
            uint32_t kg = b->key_gen[lane];
            if (kg == target) {
                uint32_t slot = (b_idx << 3u) | lane;
                *existed = 1;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            if ((kg & ~GNO_GT_KEY_MASK) != g_hi) {
                uint32_t slot = (b_idx << 3u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                a->dirty_slots[a->count++] = slot;
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++em->epoch_cnt;
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (is_sec64 || filter_gran == GNO_GT_FILTER_SECTOR64) {
                    a->sector_bm[pg] |= (1ULL << (off >> 3));
                } else if (filter_gran == GNO_GT_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << (off >> 4));
                }
                uint32_t pd = ++em->dirty_cnt;
                if (pd == 1u) a->active_pages++;
                a->total_dirty_est++;
                if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
                *existed = 0;
                if (should_promote_v63(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult)) {
                    pa63_promote_page(a, pg, w, parent_pa);
                }
                return slot;
            }
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) uint32_t pa63_exec_put_impl(
    PackedArena63 *a, uint32_t rk, uint64_t val, const V63Workload *w,
    const PackedArena63 *parent_pa, uint32_t filter_gran, uint32_t hfn,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64, const int is_b8, const int hfn_c
) {
    if (is_b8) return pa63_exec_put_b8(a, rk, val, w, parent_pa, filter_gran, hfn, existed, old_val, is_quad, is_sec64, hfn_c);
    return pa63_exec_put_b4(a, rk, val, w, parent_pa, filter_gran, hfn, existed, old_val, is_quad, is_sec64, hfn_c);
}

static inline __attribute__((always_inline)) void pa63_rec_put_impl(
    PackedArena63 *a, uint32_t rk, uint64_t val, uint32_t filter_gran, uint32_t hfn,
    const int is_quad, const int is_sec64, const int is_b8, const int hfn_c
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_shift = a->bucket_shift;
    uint32_t step = 1u;
    if (is_b8) {
        uint32_t b_idx = hash_bucket_v63_c(rk, b_mask, b_shift, hfn, 3u, hfn_c);
        Bucket8_63 *buckets = a->slab->b8;
#if defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_GT_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket8_63 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (is_sec64 || filter_gran == GNO_GT_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_GT_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket8_63 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { b->val[lane] = val; return; }
                if ((kg & ~GNO_GT_KEY_MASK) != g_hi) {
                    b->key_gen[lane] = target; b->val[lane] = val;
                    uint32_t pg = rk >> 9;
                    uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                        a->page_dirty_bm[pg >> 6] |= pbit;
                        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                    }
                    if (is_sec64 || filter_gran == GNO_GT_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_GT_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
        uint32_t b_idx = hash_bucket_v63_c(rk, b_mask, b_shift, hfn, 2u, hfn_c);
        Bucket4_63 *buckets = a->slab->b4;
#if defined(__SSE2__)
        const __m128i v_target = _mm_set1_epi32((int)target);
        const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_GT_KEY_MASK));
        const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
        while (1) {
            Bucket4_63 *b = &buckets[b_idx];
            __m128i v_kg = _mm_load_si128((const __m128i *)b->key_gen);
            int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_kg, v_target)));
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xF, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xF));
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (is_sec64 || filter_gran == GNO_GT_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_GT_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket4_63 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 4u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { b->val[lane] = val; return; }
                if ((kg & ~GNO_GT_KEY_MASK) != g_hi) {
                    b->key_gen[lane] = target; b->val[lane] = val;
                    uint32_t pg = rk >> 9;
                    uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                        a->page_dirty_bm[pg >> 6] |= pbit;
                        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                    }
                    if (is_sec64 || filter_gran == GNO_GT_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_GT_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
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

static inline uint32_t pa63_total_unique_dirty(const PackedArena63 *pa) {
    uint32_t total = 0;
    if (pa->dense_cnt == 0u) return pa->count;
    for (uint32_t i = 0; i < pa->count; i++) {
        uint32_t s = pa->dirty_slots[i];
        uint32_t rk = pa63_slot_rk(pa, s);
        if (pa->dense_slot[rk >> 9] == 0u) total++;
    }
    for (uint32_t i = 0; i < pa->dense_cnt; i++) total += pa->dense_pool[i].dirty_cnt;
    return total;
}

typedef struct VecRingSeg63 {
    GnoGtIpcDesc        *descs;
    uint32_t             count;
    struct VecRingSeg63 *next;
} VecRingSeg63;

typedef struct {
    VecRingSeg63 *head;
    VecRingSeg63 *tail;
    uint32_t      seg_cap;
} VecRing63;

static void vec_ring_init(VecRing63 *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    VecRingSeg63 *s = (VecRingSeg63 *)calloc(1, sizeof(VecRingSeg63));
    s->descs = (GnoGtIpcDesc *)malloc(r->seg_cap * sizeof(GnoGtIpcDesc));
    r->head = r->tail = s;
}

static inline void vec_ring_push(VecRing63 *r, const GnoGtIpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        VecRingSeg63 *ns = (VecRingSeg63 *)calloc(1, sizeof(VecRingSeg63));
        ns->descs = (GnoGtIpcDesc *)malloc(r->seg_cap * sizeof(GnoGtIpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}

static void vec_ring_free(VecRing63 *r) {
    VecRingSeg63 *s = r->head;
    while (s) {
        VecRingSeg63 *nx = s->next;
        free(s->descs); free(s);
        s = nx;
    }
}

typedef struct {
    uint32_t raw_key;
    uint64_t val;
} VecCkptRec63;

#define CKPT63_INIT_SLAB_CAP  32768u

typedef struct __attribute__((aligned(64))) {
    VecCkptRec63 *buf;
    uint32_t      cap;
    uint32_t      head;
    uint32_t      seg_off[GNO_GT_NUM_CKPTS + 2u];
    uint32_t      seg_len[GNO_GT_NUM_CKPTS + 2u];
    uint32_t      num_segs;
    uint32_t      total_recs;
    uint32_t      max_pg_dirty_hint;
    uint32_t      active_pages_hint;
    uint64_t      compactions;
    uint64_t      written_bytes;
    uint64_t      alloc_calls;
} CkptSlab63;

static void ckpt63_slab_init(CkptSlab63 *c) {
    memset(c, 0, sizeof(*c));
    void *mem = NULL;
    if (posix_memalign(&mem, 64u, (size_t)CKPT63_INIT_SLAB_CAP * sizeof(VecCkptRec63)) != 0 || mem == NULL) abort();
    c->buf = (VecCkptRec63 *)mem;
    c->cap = CKPT63_INIT_SLAB_CAP;
}

static void ckpt63_slab_free(CkptSlab63 *c) {
    free(c->buf);
    memset(c, 0, sizeof(*c));
}

static inline void ckpt63_slab_reset(CkptSlab63 *c) {
    c->head = 0u;
    c->num_segs = 0u;
    c->total_recs = 0u;
    c->max_pg_dirty_hint = 0u;
    c->active_pages_hint = 0u;
    c->compactions = 0ULL;
    c->written_bytes = 0ULL;
    c->alloc_calls = 0ULL;
}

static void ckpt63_slab_ensure(CkptSlab63 *c, uint32_t need) {
    if (__builtin_expect(need <= c->cap, 1)) return;
    uint32_t ncap = c->cap ? c->cap : CKPT63_INIT_SLAB_CAP;
    while (ncap < need) ncap <<= 1;
    void *nmem = NULL;
    if (posix_memalign(&nmem, 64u, (size_t)ncap * sizeof(VecCkptRec63)) != 0 || nmem == NULL) abort();
    if (c->head > 0u) memcpy(nmem, c->buf, (size_t)c->head * sizeof(VecCkptRec63));
    free(c->buf);
    c->buf = (VecCkptRec63 *)nmem;
    c->cap = ncap;
    c->alloc_calls++;
}

static inline __attribute__((always_inline)) void pa63_prefetch_op_sparse(
    const PackedArena63 *pa, const V63Op *op, uint32_t b_mask, uint32_t b_shift, uint32_t hfn, const int is_b8, const int hfn_c
) {
    uint32_t rk = op->raw_key;
    uint32_t pg = rk >> 9;
    int is_wr = (op->op == GNO_GT_OP_WRITE);
    if (is_b8) {
        uint32_t b_idx = hash_bucket_v63_c(rk, b_mask, b_shift, hfn, 3u, hfn_c);
        const uint8_t *p0 = (const uint8_t *)&pa->slab->b8[b_idx];
        if (is_wr) {
            __builtin_prefetch(p0, 1, 2);
            __builtin_prefetch(p0 + 64u, 1, 2);
        } else {
            __builtin_prefetch(p0, 0, 2);
            __builtin_prefetch(&pa->sector_bm[pg], 0, 2);
        }
    } else {
        uint32_t b_idx = hash_bucket_v63_c(rk, b_mask, b_shift, hfn, 2u, hfn_c);
        const void *p0 = &pa->slab->b4[b_idx];
        if (is_wr) {
            __builtin_prefetch(p0, 1, 2);
        } else {
            __builtin_prefetch(p0, 0, 2);
            __builtin_prefetch(&pa->sector_bm[pg], 0, 2);
        }
    }
}
