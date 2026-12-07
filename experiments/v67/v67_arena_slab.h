/* GPU-Native OS v6.7 (`GNO-CMPGE16`): Split-SoA 4/8/16-Way Bucket Slab,
 * Monotonic-Generation Unsigned-Compare Live Check (`_mm512_cmpge_epu32_mask`),
 * Flat Root Backing Slab (`root_slab[rk]`), Batch-16 Pre-Hashing, and Unique-Key Replay */
#define PACKED67_BITS          15u
#define PACKED67_CAP           (1u << PACKED67_BITS)

/* Split-SoA slab: total 512 KiB, hot probe array `key_gen` is 128 KiB (4x denser than AoS).
 * B4  = 4 x 4B  = 16B/bucket (SSE2 4-wide)
 * B8  = 8 x 4B  = 32B/bucket (AVX2 8-wide)
 * B16 = 16 x 4B = 64B/bucket = 1 exact CPU cache line (AVX-512F 16-wide `_mm512_cmpge_epu32_mask`) */
typedef struct __attribute__((aligned(64))) {
    uint32_t key_gen[PACKED67_CAP];     /* 128 KiB — hot probe array  */
    uint64_t val[PACKED67_CAP];         /* 256 KiB — touched on hit   */
    uint32_t epoch_stamp[PACKED67_CAP]; /* 128 KiB — touched on write */
} SoaSlab67;

typedef struct {
    SoaSlab67    *slab;
    DensePage67  *dense_pool;
    size_t        kg_hwm_bytes;         /* HWM of key_gen[] only (cap * 4B) */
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
    uint32_t      bucket_mode;          /* GNO_GT_MODE_GT_{B4,B8,B16} */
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
    ExecMeta67    emeta[GNO_GT_NUM_PAGES];
    uint16_t      touched_pages[GNO_GT_NUM_PAGES];
    uint16_t      dense_list[GNO_GT_MAX_DENSE_POOL];
} PackedArena67;

/* Batch-16 AVX-512F Fibonacci-High pre-hasher (bit-exact scalar fallback) */
static inline __attribute__((always_inline)) void hash_batch16_fib_high_v67(
    const uint32_t * restrict rks, uint32_t * restrict out_bidx, uint32_t b_shift
) {
#if defined(__AVX512F__)
    const __m512i v_mul   = _mm512_set1_epi32((int)2654435761u);
    const __m128i v_shift = _mm_cvtsi32_si128((int)b_shift);
    __m512i v_rk = _mm512_loadu_si512((const void *)rks);
    __m512i v_h  = _mm512_mullo_epi32(v_rk, v_mul);
    __m512i v_b  = _mm512_srl_epi32(v_h, v_shift);
    _mm512_storeu_si512((void *)out_bidx, v_b);
#else
    for (uint32_t j = 0u; j < 16u; j++) {
        out_bidx[j] = (rks[j] * 2654435761u) >> b_shift;
    }
#endif
}

static void pa67_init(PackedArena67 *a) {
    memset(a, 0, sizeof(*a));
    void *mem = NULL;
    if (posix_memalign(&mem, 64u, sizeof(SoaSlab67)) != 0 || mem == NULL) abort();
    memset(mem, 0, sizeof(SoaSlab67));
    a->slab = (SoaSlab67 *)mem;
    a->kg_hwm_bytes = 0u;
    a->slab_zeroed_bytes = 0ULL;
    a->dirty_slots = (uint32_t *)malloc(PACKED67_CAP * sizeof(uint32_t));
    a->epoch_slots = (uint32_t *)malloc(PACKED67_CAP * sizeof(uint32_t));
    a->dense_pool = (DensePage67 *)malloc(GNO_GT_MAX_DENSE_POOL * sizeof(DensePage67));
    a->gen = 1u;
    a->gen_hi = 1u << GNO_GT_KEY_BITS;
    a->epoch_gen = 1u;
    a->last_bucket_mode = GNO_GT_MODE_GT_B16;
}

static void pa67_free(PackedArena67 *a) {
    free(a->slab);
    free(a->dirty_slots); free(a->epoch_slots); free(a->dense_pool);
    memset(a, 0, sizeof(*a));
}

static inline void pa67_reset(PackedArena67 *a, uint32_t hfn, uint32_t expected_recs,
                              uint32_t promote_thresh, uint32_t skew_mult,
                              uint32_t load_factor_pct, uint32_t use_quad, uint32_t bucket_mode) {
    uint32_t lf_pct = (load_factor_pct >= 25u && load_factor_pct <= 90u) ? load_factor_pct : 70u;
    uint32_t need = (uint32_t)(((uint64_t)(expected_recs + 32u) * 100ULL) / (uint64_t)lf_pct) + 64u;
    uint32_t cap = 256u;
    while (cap < need && cap < PACKED67_CAP) cap <<= 1;
    const size_t active_kg_bytes = (size_t)cap * sizeof(uint32_t);

    if (bucket_mode != a->last_bucket_mode) {
        if (a->kg_hwm_bytes > 0u) {
            memset(a->slab->key_gen, 0, a->kg_hwm_bytes);
            a->slab_zeroed_bytes += (uint64_t)a->kg_hwm_bytes;
        }
        a->last_bucket_mode = bucket_mode;
        a->gen = 1u;
        a->epoch_gen = 1u;
        a->kg_hwm_bytes = active_kg_bytes;
    } else {
        a->gen++;
        a->epoch_gen++;
        if (__builtin_expect(a->gen > GNO_GT_GEN_MAX || a->epoch_gen == 0u, 0)) {
            if (a->kg_hwm_bytes > 0u) {
                memset(a->slab->key_gen, 0, a->kg_hwm_bytes);
                a->slab_zeroed_bytes += (uint64_t)a->kg_hwm_bytes;
                if (a->epoch_gen == 0u) {
                    memset(a->slab->epoch_stamp, 0, a->kg_hwm_bytes);
                }
            }
            if (a->gen > GNO_GT_GEN_MAX) a->gen_wraps++;
            a->gen = 1u;
            a->epoch_gen = 1u;
            a->kg_hwm_bytes = active_kg_bytes;
        } else if (active_kg_bytes > a->kg_hwm_bytes) {
            a->kg_hwm_bytes = active_kg_bytes;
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

    uint32_t mode_shift = (bucket_mode == GNO_GT_MODE_GT_B16) ? 4u :
                          ((bucket_mode == GNO_GT_MODE_GT_B8) ? 3u : 2u);
    uint32_t num_buckets = cap >> mode_shift;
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

/* Pre-hashed Split-SoA sparse probes (v6.7: monotonic-generation unsigned cmpge when cmpge_c == 1) */
static inline __attribute__((always_inline)) int pa67_sparse_probe_prehashed_b4(
    const PackedArena67 *a, uint32_t rk, uint64_t *out_val, uint32_t b_idx,
    const int is_quad, const int cmpge_c
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t step = 1u;
    const uint32_t * restrict kg_arr = a->slab->key_gen;
    const uint64_t * restrict val_arr = a->slab->val;
#if defined(__SSE2__)
    const __m128i v_target = _mm_set1_epi32((int)target);
    const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
    const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_GT_KEY_MASK));
    (void)cmpge_c;
    while (1) {
        uint32_t base = b_idx << 2u;
        __m128i v_kg = _mm_load_si128((const __m128i *)(kg_arr + base));
        int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            *out_val = val_arr[base + (uint32_t)__builtin_ctz((unsigned)hit)];
            return 1;
        }
        int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xF, 1)) return 0;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        uint32_t base = b_idx << 2u;
        for (uint32_t lane = 0; lane < 4u; lane++) {
            uint32_t kg = kg_arr[base + lane];
            if (kg == target) { *out_val = val_arr[base + lane]; return 1; }
            if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi)) return 0;
        }
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) int pa67_sparse_probe_prehashed_b8(
    const PackedArena67 *a, uint32_t rk, uint64_t *out_val, uint32_t b_idx,
    const int is_quad, const int cmpge_c
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t step = 1u;
    const uint32_t * restrict kg_arr = a->slab->key_gen;
    const uint64_t * restrict val_arr = a->slab->val;
#if defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        uint32_t base = b_idx << 3u;
        __m256i v_kg = _mm256_load_si256((const __m256i *)(kg_arr + base));
        int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            *out_val = val_arr[base + (uint32_t)__builtin_ctz((unsigned)hit)];
            return 1;
        }
        int live;
        if (cmpge_c) {
            live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_kg, v_ghi), v_kg)));
        } else {
            const __m256i v_gmask = _mm256_set1_epi32((int)(~GNO_GT_KEY_MASK));
            live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        }
        if (__builtin_expect(live != 0xFF, 1)) return 0;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        uint32_t base = b_idx << 3u;
        for (uint32_t lane = 0; lane < 8u; lane++) {
            uint32_t kg = kg_arr[base + lane];
            if (kg == target) { *out_val = val_arr[base + lane]; return 1; }
            if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi)) return 0;
        }
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) int pa67_sparse_probe_prehashed_b16(
    const PackedArena67 *a, uint32_t rk, uint64_t *out_val, uint32_t b_idx,
    const int is_quad, const int cmpge_c
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t step = 1u;
    const uint32_t * restrict kg_arr = a->slab->key_gen;
    const uint64_t * restrict val_arr = a->slab->val;
#if defined(__AVX512F__)
    const __m512i v_target = _mm512_set1_epi32((int)target);
    const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
    while (1) {
        uint32_t base = b_idx << 4u;
        __m512i v_kg = _mm512_load_si512((const void *)(kg_arr + base));
        __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
        if (hit) {
            *out_val = val_arr[base + (uint32_t)__builtin_ctz((unsigned)hit)];
            return 1;
        }
        __mmask16 live;
        if (cmpge_c) {
            live = _mm512_cmpge_epu32_mask(v_kg, v_ghi);
        } else {
            const __m512i v_gmask = _mm512_set1_epi32((int)(~GNO_GT_KEY_MASK));
            live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
        }
        if (__builtin_expect(live != (__mmask16)0xFFFFu, 1)) return 0;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#elif defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        uint32_t base = b_idx << 4u;
        __m256i v_lo = _mm256_load_si256((const __m256i *)(kg_arr + base));
        __m256i v_hi = _mm256_load_si256((const __m256i *)(kg_arr + base + 8u));
        uint32_t hit = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_lo, v_target)))
                     | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_hi, v_target))) << 8u);
        if (hit) {
            *out_val = val_arr[base + (uint32_t)__builtin_ctz(hit)];
            return 1;
        }
        uint32_t live;
        if (cmpge_c) {
            live = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_lo, v_ghi), v_lo)))
                 | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_hi, v_ghi), v_hi))) << 8u);
        } else {
            const __m256i v_gmask = _mm256_set1_epi32((int)(~GNO_GT_KEY_MASK));
            live = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_lo, v_gmask), v_ghi)))
                 | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_hi, v_gmask), v_ghi))) << 8u);
        }
        if (__builtin_expect(live != 0xFFFFu, 1)) return 0;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        uint32_t base = b_idx << 4u;
        for (uint32_t lane = 0; lane < 16u; lane++) {
            uint32_t kg = kg_arr[base + lane];
            if (kg == target) { *out_val = val_arr[base + lane]; return 1; }
            if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi)) return 0;
        }
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) int pa67_sparse_probe_prehashed_impl(
    const PackedArena67 *a, uint32_t rk, uint64_t *out_val,
    const int is_quad, const int bmode_c, uint32_t b_idx, const int cmpge_c
) {
    const uint32_t bm = (bmode_c > 0) ? (uint32_t)bmode_c : a->bucket_mode;
    if (bm == GNO_GT_MODE_GT_B16) return pa67_sparse_probe_prehashed_b16(a, rk, out_val, b_idx, is_quad, cmpge_c);
    if (bm == GNO_GT_MODE_GT_B8)  return pa67_sparse_probe_prehashed_b8(a, rk, out_val, b_idx, is_quad, cmpge_c);
    return pa67_sparse_probe_prehashed_b4(a, rk, out_val, b_idx, is_quad, cmpge_c);
}

static inline __attribute__((always_inline)) int pa67_sparse_probe_b4(
    const PackedArena67 *a, uint32_t rk, uint64_t *out_val, uint32_t hfn,
    const int is_quad, const int hfn_c, const int cmpge_c
) {
    uint32_t b_idx = hash_bucket_v67_c(rk, a->bucket_mask, a->bucket_shift, hfn, 2u, hfn_c);
    return pa67_sparse_probe_prehashed_b4(a, rk, out_val, b_idx, is_quad, cmpge_c);
}

static inline __attribute__((always_inline)) int pa67_sparse_probe_b8(
    const PackedArena67 *a, uint32_t rk, uint64_t *out_val, uint32_t hfn,
    const int is_quad, const int hfn_c, const int cmpge_c
) {
    uint32_t b_idx = hash_bucket_v67_c(rk, a->bucket_mask, a->bucket_shift, hfn, 3u, hfn_c);
    return pa67_sparse_probe_prehashed_b8(a, rk, out_val, b_idx, is_quad, cmpge_c);
}

static inline __attribute__((always_inline)) int pa67_sparse_probe_b16(
    const PackedArena67 *a, uint32_t rk, uint64_t *out_val, uint32_t hfn,
    const int is_quad, const int hfn_c, const int cmpge_c
) {
    uint32_t b_idx = hash_bucket_v67_c(rk, a->bucket_mask, a->bucket_shift, hfn, 4u, hfn_c);
    return pa67_sparse_probe_prehashed_b16(a, rk, out_val, b_idx, is_quad, cmpge_c);
}

/* bmode_c: 1=B4, 2=B8, 3=B16, 0=runtime from a->bucket_mode */
static inline __attribute__((always_inline)) int pa67_sparse_probe_impl(
    const PackedArena67 *a, uint32_t rk, uint64_t *out_val, uint32_t hfn,
    const int is_quad, const int bmode_c, const int hfn_c, const int cmpge_c
) {
    const uint32_t bm = (bmode_c > 0) ? (uint32_t)bmode_c : a->bucket_mode;
    if (bm == GNO_GT_MODE_GT_B16) return pa67_sparse_probe_b16(a, rk, out_val, hfn, is_quad, hfn_c, cmpge_c);
    if (bm == GNO_GT_MODE_GT_B8)  return pa67_sparse_probe_b8(a, rk, out_val, hfn, is_quad, hfn_c, cmpge_c);
    return pa67_sparse_probe_b4(a, rk, out_val, hfn, is_quad, hfn_c, cmpge_c);
}

static inline __attribute__((always_inline)) uint64_t pa67_read_with_parent_prehashed_impl(
    const V67Workload *w, const PackedArena67 *pa, const PackedArena67 *parent_pa,
    uint32_t rk, uint32_t pa_b_idx, uint32_t filter_gran,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int bmode_c, const int pbmode_c, const int hfn_c,
    const int assume_no_dense, const int cmpge_c, const int flat_c
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (pa) {
        if (!assume_no_dense && pa->dense_cnt != 0u) {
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
            if (pa67_sparse_probe_prehashed_impl(pa, rk, &v, is_quad, bmode_c, pa_b_idx, cmpge_c)) return v;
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
            if (pa67_sparse_probe_impl(parent_pa, rk, &v, parent_pa->hfn, parent_quad, pbmode_c, hfn_c, cmpge_c)) return v;
        }
    }
    return flat_c ? w->root_slab[rk] : w->root_pages[pg][off];
}

static inline __attribute__((always_inline)) uint64_t pa67_read_with_parent_impl(
    const V67Workload *w, const PackedArena67 *pa, const PackedArena67 *parent_pa,
    uint32_t rk, uint32_t filter_gran, uint32_t hfn,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int bmode_c, const int pbmode_c, const int hfn_c,
    const int assume_no_dense, const int cmpge_c, const int flat_c
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (pa) {
        if (!assume_no_dense && pa->dense_cnt != 0u) {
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
            if (pa67_sparse_probe_impl(pa, rk, &v, hfn, is_quad, bmode_c, hfn_c, cmpge_c)) return v;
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
            if (pa67_sparse_probe_impl(parent_pa, rk, &v, parent_pa->hfn, parent_quad, pbmode_c, hfn_c, cmpge_c)) return v;
        }
    }
    return flat_c ? w->root_slab[rk] : w->root_pages[pg][off];
}

/* Branchless Split-SoA flat slot accessors */
static inline uint32_t pa67_slot_rk(const PackedArena67 *a, uint32_t s) {
    return a->slab->key_gen[s] & GNO_GT_KEY_MASK;
}

static inline uint64_t pa67_slot_val(const PackedArena67 *a, uint32_t s) {
    return a->slab->val[s];
}

static inline uint32_t pa67_slot_epoch(const PackedArena67 *a, uint32_t s) {
    return a->slab->epoch_stamp[s];
}

static void pa67_copy_parent_page(uint64_t *dst_vals, uint32_t pg, const V67Workload *w,
                                  const PackedArena67 *parent_pa) {
    const uint64_t *root_pg = w->root_slab + ((size_t)pg << 9);
    if (parent_pa) {
        uint16_t di = parent_pa->dense_slot[pg];
        if (di != 0u) {
            memcpy(dst_vals, parent_pa->dense_pool[di - 1u].vals, GNO_GT_PAGE_BYTES);
        } else {
            memcpy(dst_vals, root_pg, GNO_GT_PAGE_BYTES);
            if (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                const uint32_t * restrict pkg = parent_pa->slab->key_gen;
                const uint64_t * restrict pval = parent_pa->slab->val;
                for (uint32_t i = 0; i < parent_pa->count; i++) {
                    uint32_t s = parent_pa->dirty_slots[i];
                    uint32_t rk = pkg[s] & GNO_GT_KEY_MASK;
                    if ((rk >> 9) == pg) dst_vals[rk & 511u] = pval[s];
                }
            }
        }
    } else {
        memcpy(dst_vals, root_pg, GNO_GT_PAGE_BYTES);
    }
}

static void pa67_promote_page(PackedArena67 *a, uint32_t pg, const V67Workload *w,
                              const PackedArena67 *parent_pa) {
    if (a->dense_cnt >= GNO_GT_MAX_DENSE_POOL) return;
    uint32_t idx = a->dense_cnt;
    DensePage67 *dp = &a->dense_pool[idx];
    memset(dp->dirty_bm, 0, sizeof(dp->dirty_bm));
    memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
    dp->dirty_cnt = 0;
    dp->epoch_cnt = 0;

    pa67_copy_parent_page(dp->vals, pg, w, parent_pa);

    uint32_t eg = a->epoch_gen;
    const uint32_t * restrict kg_arr = a->slab->key_gen;
    const uint64_t * restrict val_arr = a->slab->val;
    const uint32_t * restrict ep_arr = a->slab->epoch_stamp;
    for (uint32_t i = 0; i < a->count; i++) {
        uint32_t s = a->dirty_slots[i];
        uint32_t rk = kg_arr[s] & GNO_GT_KEY_MASK;
        if ((rk >> 9) == pg) {
            uint32_t off = rk & 511u;
            dp->vals[off] = val_arr[s];
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) { dp->dirty_bm[off >> 6] |= bit; dp->dirty_cnt++; }
            if (ep_arr[s] == eg && !(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit; dp->epoch_cnt++;
            }
        }
    }
    a->dense_slot[pg] = (uint16_t)(idx + 1u);
    a->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
    a->dense_list[a->dense_cnt++] = (uint16_t)pg;
    a->pages_promoted++;
}

/* Shared insert-on-slot helper for Split-SoA exec_put */
static inline __attribute__((always_inline)) uint32_t pa67_commit_new_slot(
    PackedArena67 *a, uint32_t slot, uint32_t target, uint32_t eg, uint64_t val,
    uint32_t pg, uint32_t off, ExecMeta67 *em, const V67Workload *w,
    const PackedArena67 *parent_pa, uint32_t filter_gran, const int is_sec64, int *existed
) {
    a->slab->val[slot] = val;
    a->slab->epoch_stamp[slot] = eg;
    a->slab->key_gen[slot] = target;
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
    if (__builtin_expect(should_promote_v67(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult), 0)) {
        pa67_promote_page(a, pg, w, parent_pa);
    }
    return slot;
}

static inline __attribute__((always_inline)) uint32_t pa67_update_hit_slot(
    PackedArena67 *a, uint32_t slot, uint32_t eg, uint64_t val, ExecMeta67 *em,
    int *existed, uint64_t *old_val
) {
    *existed = 1;
    *old_val = a->slab->val[slot];
    a->slab->val[slot] = val;
    if (a->slab->epoch_stamp[slot] != eg) {
        a->slab->epoch_stamp[slot] = eg;
        a->epoch_slots[a->epoch_cnt++] = slot;
        uint32_t pe = ++em->epoch_cnt;
        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
    }
    return slot;
}

/* Pre-hashed Split-SoA exec_put variants (zero hash recomputation + cmpge_c) */
static inline __attribute__((always_inline)) uint32_t pa67_exec_put_prehashed_b4(
    PackedArena67 *a, uint32_t rk, uint64_t val, uint32_t b_idx, const V67Workload *w,
    const PackedArena67 *parent_pa, uint32_t filter_gran,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64,
    const int assume_no_dense, const int cmpge_c
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (!assume_no_dense && a->dense_cnt != 0u) {
        uint16_t di = a->dense_slot[pg];
        if (__builtin_expect(di != 0u, 0)) {
            DensePage67 *dp = &a->dense_pool[di - 1u];
            *existed = 1; *old_val = dp->vals[off]; dp->vals[off] = val;
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) {
                dp->dirty_bm[off >> 6] |= bit; dp->dirty_cnt++; a->total_dirty_est++;
                if (dp->dirty_cnt > a->max_pg_dirty) a->max_pg_dirty = dp->dirty_cnt;
            }
            if (!(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit; dp->epoch_cnt++;
                if (dp->epoch_cnt > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = dp->epoch_cnt;
            }
            return UINT32_MAX;
        }
    }
    ExecMeta67 *em = &a->emeta[pg];
    uint32_t g_hi = a->gen_hi, target = g_hi | rk, eg = a->epoch_gen;
    uint32_t b_mask = a->bucket_mask;
    uint32_t step = 1u;
    uint32_t * restrict kg_arr = a->slab->key_gen;
#if defined(__SSE2__)
    const __m128i v_target = _mm_set1_epi32((int)target);
    const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_GT_KEY_MASK));
    const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
    (void)cmpge_c;
    while (1) {
        uint32_t base = b_idx << 2u;
        __m128i v_kg = _mm_load_si128((const __m128i *)(kg_arr + base));
        int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            return pa67_update_hit_slot(a, base + (uint32_t)__builtin_ctz((unsigned)hit), eg, val, em, existed, old_val);
        }
        int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xF, 1)) {
            uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xF));
            return pa67_commit_new_slot(a, slot, target, eg, val, pg, off, em, w, parent_pa, filter_gran, is_sec64, existed);
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        uint32_t base = b_idx << 2u;
        for (uint32_t lane = 0; lane < 4u; lane++) {
            uint32_t kg = kg_arr[base + lane];
            if (kg == target) return pa67_update_hit_slot(a, base + lane, eg, val, em, existed, old_val);
            if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi))
                return pa67_commit_new_slot(a, base + lane, target, eg, val, pg, off, em, w, parent_pa, filter_gran, is_sec64, existed);
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) uint32_t pa67_exec_put_prehashed_b8(
    PackedArena67 *a, uint32_t rk, uint64_t val, uint32_t b_idx, const V67Workload *w,
    const PackedArena67 *parent_pa, uint32_t filter_gran,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64,
    const int assume_no_dense, const int cmpge_c
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (!assume_no_dense && a->dense_cnt != 0u) {
        uint16_t di = a->dense_slot[pg];
        if (__builtin_expect(di != 0u, 0)) {
            DensePage67 *dp = &a->dense_pool[di - 1u];
            *existed = 1; *old_val = dp->vals[off]; dp->vals[off] = val;
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) {
                dp->dirty_bm[off >> 6] |= bit; dp->dirty_cnt++; a->total_dirty_est++;
                if (dp->dirty_cnt > a->max_pg_dirty) a->max_pg_dirty = dp->dirty_cnt;
            }
            if (!(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit; dp->epoch_cnt++;
                if (dp->epoch_cnt > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = dp->epoch_cnt;
            }
            return UINT32_MAX;
        }
    }
    ExecMeta67 *em = &a->emeta[pg];
    uint32_t g_hi = a->gen_hi, target = g_hi | rk, eg = a->epoch_gen;
    uint32_t b_mask = a->bucket_mask;
    uint32_t step = 1u;
    uint32_t * restrict kg_arr = a->slab->key_gen;
#if defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        uint32_t base = b_idx << 3u;
        __m256i v_kg = _mm256_load_si256((const __m256i *)(kg_arr + base));
        int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            return pa67_update_hit_slot(a, base + (uint32_t)__builtin_ctz((unsigned)hit), eg, val, em, existed, old_val);
        }
        int live;
        if (cmpge_c) {
            live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_kg, v_ghi), v_kg)));
        } else {
            const __m256i v_gmask = _mm256_set1_epi32((int)(~GNO_GT_KEY_MASK));
            live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        }
        if (__builtin_expect(live != 0xFF, 1)) {
            uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
            return pa67_commit_new_slot(a, slot, target, eg, val, pg, off, em, w, parent_pa, filter_gran, is_sec64, existed);
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        uint32_t base = b_idx << 3u;
        for (uint32_t lane = 0; lane < 8u; lane++) {
            uint32_t kg = kg_arr[base + lane];
            if (kg == target) return pa67_update_hit_slot(a, base + lane, eg, val, em, existed, old_val);
            if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi))
                return pa67_commit_new_slot(a, base + lane, target, eg, val, pg, off, em, w, parent_pa, filter_gran, is_sec64, existed);
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) uint32_t pa67_exec_put_prehashed_b16(
    PackedArena67 *a, uint32_t rk, uint64_t val, uint32_t b_idx, const V67Workload *w,
    const PackedArena67 *parent_pa, uint32_t filter_gran,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64,
    const int assume_no_dense, const int cmpge_c
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (!assume_no_dense && a->dense_cnt != 0u) {
        uint16_t di = a->dense_slot[pg];
        if (__builtin_expect(di != 0u, 0)) {
            DensePage67 *dp = &a->dense_pool[di - 1u];
            *existed = 1; *old_val = dp->vals[off]; dp->vals[off] = val;
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) {
                dp->dirty_bm[off >> 6] |= bit; dp->dirty_cnt++; a->total_dirty_est++;
                if (dp->dirty_cnt > a->max_pg_dirty) a->max_pg_dirty = dp->dirty_cnt;
            }
            if (!(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit; dp->epoch_cnt++;
                if (dp->epoch_cnt > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = dp->epoch_cnt;
            }
            return UINT32_MAX;
        }
    }
    ExecMeta67 *em = &a->emeta[pg];
    uint32_t g_hi = a->gen_hi, target = g_hi | rk, eg = a->epoch_gen;
    uint32_t b_mask = a->bucket_mask;
    uint32_t step = 1u;
    uint32_t * restrict kg_arr = a->slab->key_gen;
#if defined(__AVX512F__)
    const __m512i v_target = _mm512_set1_epi32((int)target);
    const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
    while (1) {
        uint32_t base = b_idx << 4u;
        __m512i v_kg = _mm512_load_si512((const void *)(kg_arr + base));
        __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
        if (hit) {
            return pa67_update_hit_slot(a, base + (uint32_t)__builtin_ctz((unsigned)hit), eg, val, em, existed, old_val);
        }
        __mmask16 live;
        if (cmpge_c) {
            live = _mm512_cmpge_epu32_mask(v_kg, v_ghi);
        } else {
            const __m512i v_gmask = _mm512_set1_epi32((int)(~GNO_GT_KEY_MASK));
            live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
        }
        if (__builtin_expect(live != (__mmask16)0xFFFFu, 1)) {
            uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
            return pa67_commit_new_slot(a, slot, target, eg, val, pg, off, em, w, parent_pa, filter_gran, is_sec64, existed);
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#elif defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        uint32_t base = b_idx << 4u;
        __m256i v_lo = _mm256_load_si256((const __m256i *)(kg_arr + base));
        __m256i v_hi = _mm256_load_si256((const __m256i *)(kg_arr + base + 8u));
        uint32_t hit = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_lo, v_target)))
                     | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_hi, v_target))) << 8u);
        if (hit) {
            return pa67_update_hit_slot(a, base + (uint32_t)__builtin_ctz(hit), eg, val, em, existed, old_val);
        }
        uint32_t live;
        if (cmpge_c) {
            live = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_lo, v_ghi), v_lo)))
                 | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_hi, v_ghi), v_hi))) << 8u);
        } else {
            const __m256i v_gmask = _mm256_set1_epi32((int)(~GNO_GT_KEY_MASK));
            live = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_lo, v_gmask), v_ghi)))
                 | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_hi, v_gmask), v_ghi))) << 8u);
        }
        if (__builtin_expect(live != 0xFFFFu, 1)) {
            uint32_t slot = base + (uint32_t)__builtin_ctz((~live) & 0xFFFFu);
            return pa67_commit_new_slot(a, slot, target, eg, val, pg, off, em, w, parent_pa, filter_gran, is_sec64, existed);
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        uint32_t base = b_idx << 4u;
        for (uint32_t lane = 0; lane < 16u; lane++) {
            uint32_t kg = kg_arr[base + lane];
            if (kg == target) return pa67_update_hit_slot(a, base + lane, eg, val, em, existed, old_val);
            if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi))
                return pa67_commit_new_slot(a, base + lane, target, eg, val, pg, off, em, w, parent_pa, filter_gran, is_sec64, existed);
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) uint32_t pa67_exec_put_prehashed_impl(
    PackedArena67 *a, uint32_t rk, uint64_t val, const V67Workload *w,
    const PackedArena67 *parent_pa, uint32_t filter_gran,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64, const int bmode_c,
    const int assume_no_dense, uint32_t b_idx, const int cmpge_c
) {
    const uint32_t bm = (bmode_c > 0) ? (uint32_t)bmode_c : a->bucket_mode;
    if (bm == GNO_GT_MODE_GT_B16) return pa67_exec_put_prehashed_b16(a, rk, val, b_idx, w, parent_pa, filter_gran, existed, old_val, is_quad, is_sec64, assume_no_dense, cmpge_c);
    if (bm == GNO_GT_MODE_GT_B8)  return pa67_exec_put_prehashed_b8(a, rk, val, b_idx, w, parent_pa, filter_gran, existed, old_val, is_quad, is_sec64, assume_no_dense, cmpge_c);
    return pa67_exec_put_prehashed_b4(a, rk, val, b_idx, w, parent_pa, filter_gran, existed, old_val, is_quad, is_sec64, assume_no_dense, cmpge_c);
}

static inline __attribute__((always_inline)) uint32_t pa67_exec_put_b4(
    PackedArena67 *a, uint32_t rk, uint64_t val, const V67Workload *w,
    const PackedArena67 *parent_pa, uint32_t filter_gran, uint32_t hfn,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64, const int hfn_c,
    const int assume_no_dense, const int cmpge_c
) {
    uint32_t b_idx = hash_bucket_v67_c(rk, a->bucket_mask, a->bucket_shift, hfn, 2u, hfn_c);
    return pa67_exec_put_prehashed_b4(a, rk, val, b_idx, w, parent_pa, filter_gran, existed, old_val, is_quad, is_sec64, assume_no_dense, cmpge_c);
}

static inline __attribute__((always_inline)) uint32_t pa67_exec_put_b8(
    PackedArena67 *a, uint32_t rk, uint64_t val, const V67Workload *w,
    const PackedArena67 *parent_pa, uint32_t filter_gran, uint32_t hfn,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64, const int hfn_c,
    const int assume_no_dense, const int cmpge_c
) {
    uint32_t b_idx = hash_bucket_v67_c(rk, a->bucket_mask, a->bucket_shift, hfn, 3u, hfn_c);
    return pa67_exec_put_prehashed_b8(a, rk, val, b_idx, w, parent_pa, filter_gran, existed, old_val, is_quad, is_sec64, assume_no_dense, cmpge_c);
}

static inline __attribute__((always_inline)) uint32_t pa67_exec_put_b16(
    PackedArena67 *a, uint32_t rk, uint64_t val, const V67Workload *w,
    const PackedArena67 *parent_pa, uint32_t filter_gran, uint32_t hfn,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64, const int hfn_c,
    const int assume_no_dense, const int cmpge_c
) {
    uint32_t b_idx = hash_bucket_v67_c(rk, a->bucket_mask, a->bucket_shift, hfn, 4u, hfn_c);
    return pa67_exec_put_prehashed_b16(a, rk, val, b_idx, w, parent_pa, filter_gran, existed, old_val, is_quad, is_sec64, assume_no_dense, cmpge_c);
}

static inline __attribute__((always_inline)) uint32_t pa67_exec_put_impl(
    PackedArena67 *a, uint32_t rk, uint64_t val, const V67Workload *w,
    const PackedArena67 *parent_pa, uint32_t filter_gran, uint32_t hfn,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64, const int bmode_c, const int hfn_c,
    const int assume_no_dense, const int cmpge_c
) {
    const uint32_t bm = (bmode_c > 0) ? (uint32_t)bmode_c : a->bucket_mode;
    if (bm == GNO_GT_MODE_GT_B16) return pa67_exec_put_b16(a, rk, val, w, parent_pa, filter_gran, hfn, existed, old_val, is_quad, is_sec64, hfn_c, assume_no_dense, cmpge_c);
    if (bm == GNO_GT_MODE_GT_B8)  return pa67_exec_put_b8(a, rk, val, w, parent_pa, filter_gran, hfn, existed, old_val, is_quad, is_sec64, hfn_c, assume_no_dense, cmpge_c);
    return pa67_exec_put_b4(a, rk, val, w, parent_pa, filter_gran, hfn, existed, old_val, is_quad, is_sec64, hfn_c, assume_no_dense, cmpge_c);
}

static inline __attribute__((always_inline)) void pa67_rec_commit_slot(
    PackedArena67 *a, uint32_t slot, uint32_t target, uint32_t rk, uint64_t val,
    uint32_t filter_gran, const int is_sec64
) {
    a->slab->val[slot] = val;
    a->slab->key_gen[slot] = target;
    uint32_t pg = rk >> 9;
    uint64_t pbit = 1ULL << (pg & 63u);
    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
        a->page_dirty_bm[pg >> 6] |= pbit;
        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
    }
    if (is_sec64 || filter_gran == GNO_GT_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
    else if (filter_gran == GNO_GT_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
}

/* Unique-Key Compacted Checkpoint Replay (`ch->num_segs == 1 && arena->dense_cnt == 0`)
 * with v6.7 single-instruction `_mm512_cmpge_epu32_mask` when `cmpge_c == 1`. */
static inline __attribute__((always_inline)) void pa67_rec_put_unique_b16(
    PackedArena67 *a, uint32_t rk, uint64_t val, uint32_t b_idx,
    uint32_t filter_gran, const int is_quad, const int is_sec64, const int cmpge_c
) {
    uint32_t g_hi = a->gen_hi, target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask, step = 1u;
    const uint32_t * restrict kg_arr = a->slab->key_gen;
#if defined(__AVX512F__)
    const __m512i v_ghi = _mm512_set1_epi32((int)g_hi);
    while (1) {
        uint32_t base = b_idx << 4u;
        __m512i v_kg = _mm512_load_si512((const void *)(kg_arr + base));
        __mmask16 live;
        if (cmpge_c) {
            live = _mm512_cmpge_epu32_mask(v_kg, v_ghi);
        } else {
            const __m512i v_gmask = _mm512_set1_epi32((int)(~GNO_GT_KEY_MASK));
            live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
        }
        if (__builtin_expect(live != (__mmask16)0xFFFFu, 1)) {
            uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
            pa67_rec_commit_slot(a, slot, target, rk, val, filter_gran, is_sec64);
            return;
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#elif defined(__AVX2__)
    const __m256i v_ghi = _mm256_set1_epi32((int)g_hi);
    while (1) {
        uint32_t base = b_idx << 4u;
        __m256i v_lo = _mm256_load_si256((const __m256i *)(kg_arr + base));
        __m256i v_hi = _mm256_load_si256((const __m256i *)(kg_arr + base + 8u));
        uint32_t live;
        if (cmpge_c) {
            live = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_lo, v_ghi), v_lo)))
                 | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_hi, v_ghi), v_hi))) << 8u);
        } else {
            const __m256i v_gmask = _mm256_set1_epi32((int)(~GNO_GT_KEY_MASK));
            live = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_lo, v_gmask), v_ghi)))
                 | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_hi, v_gmask), v_ghi))) << 8u);
        }
        if (__builtin_expect(live != 0xFFFFu, 1)) {
            uint32_t slot = base + (uint32_t)__builtin_ctz((~live) & 0xFFFFu);
            pa67_rec_commit_slot(a, slot, target, rk, val, filter_gran, is_sec64);
            return;
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        uint32_t base = b_idx << 4u;
        for (uint32_t lane = 0; lane < 16u; lane++) {
            uint32_t kg = kg_arr[base + lane];
            if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi)) {
                pa67_rec_commit_slot(a, base + lane, target, rk, val, filter_gran, is_sec64);
                return;
            }
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) void pa67_rec_put_unique_b8(
    PackedArena67 *a, uint32_t rk, uint64_t val, uint32_t b_idx,
    uint32_t filter_gran, const int is_quad, const int is_sec64, const int cmpge_c
) {
    uint32_t g_hi = a->gen_hi, target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask, step = 1u;
    const uint32_t * restrict kg_arr = a->slab->key_gen;
#if defined(__AVX2__)
    const __m256i v_ghi = _mm256_set1_epi32((int)g_hi);
    while (1) {
        uint32_t base = b_idx << 3u;
        __m256i v_kg = _mm256_load_si256((const __m256i *)(kg_arr + base));
        int live;
        if (cmpge_c) {
            live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_kg, v_ghi), v_kg)));
        } else {
            const __m256i v_gmask = _mm256_set1_epi32((int)(~GNO_GT_KEY_MASK));
            live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        }
        if (__builtin_expect(live != 0xFF, 1)) {
            uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
            pa67_rec_commit_slot(a, slot, target, rk, val, filter_gran, is_sec64);
            return;
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        uint32_t base = b_idx << 3u;
        for (uint32_t lane = 0; lane < 8u; lane++) {
            uint32_t kg = kg_arr[base + lane];
            if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi)) {
                pa67_rec_commit_slot(a, base + lane, target, rk, val, filter_gran, is_sec64);
                return;
            }
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) void pa67_rec_put_unique_b4(
    PackedArena67 *a, uint32_t rk, uint64_t val, uint32_t b_idx,
    uint32_t filter_gran, const int is_quad, const int is_sec64, const int cmpge_c
) {
    uint32_t g_hi = a->gen_hi, target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask, step = 1u;
    const uint32_t * restrict kg_arr = a->slab->key_gen;
#if defined(__SSE2__)
    const __m128i v_gmask = _mm_set1_epi32((int)(~GNO_GT_KEY_MASK));
    const __m128i v_ghi   = _mm_set1_epi32((int)g_hi);
    (void)cmpge_c;
    while (1) {
        uint32_t base = b_idx << 2u;
        __m128i v_kg = _mm_load_si128((const __m128i *)(kg_arr + base));
        int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xF, 1)) {
            uint32_t slot = base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xF));
            pa67_rec_commit_slot(a, slot, target, rk, val, filter_gran, is_sec64);
            return;
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        uint32_t base = b_idx << 2u;
        for (uint32_t lane = 0; lane < 4u; lane++) {
            uint32_t kg = kg_arr[base + lane];
            if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi)) {
                pa67_rec_commit_slot(a, base + lane, target, rk, val, filter_gran, is_sec64);
                return;
            }
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) void pa67_rec_put_unique_prehashed_impl(
    PackedArena67 *a, uint32_t rk, uint64_t val, uint32_t b_idx,
    uint32_t filter_gran, const int is_quad, const int is_sec64, const int bmode_c, const int cmpge_c
) {
    const uint32_t bm = (bmode_c > 0) ? (uint32_t)bmode_c : a->bucket_mode;
    if (bm == GNO_GT_MODE_GT_B16)      pa67_rec_put_unique_b16(a, rk, val, b_idx, filter_gran, is_quad, is_sec64, cmpge_c);
    else if (bm == GNO_GT_MODE_GT_B8)  pa67_rec_put_unique_b8(a, rk, val, b_idx, filter_gran, is_quad, is_sec64, cmpge_c);
    else                               pa67_rec_put_unique_b4(a, rk, val, b_idx, filter_gran, is_quad, is_sec64, cmpge_c);
}

static inline __attribute__((always_inline)) void pa67_rec_put_unique_impl(
    PackedArena67 *a, uint32_t rk, uint64_t val, uint32_t filter_gran, uint32_t hfn,
    const int is_quad, const int is_sec64, const int bmode_c, const int hfn_c, const int cmpge_c
) {
    const uint32_t bm = (bmode_c > 0) ? (uint32_t)bmode_c : a->bucket_mode;
    uint32_t sh_bits = (bm == GNO_GT_MODE_GT_B16) ? 4u : ((bm == GNO_GT_MODE_GT_B8) ? 3u : 2u);
    uint32_t b_idx = hash_bucket_v67_c(rk, a->bucket_mask, a->bucket_shift, hfn, sh_bits, hfn_c);
    pa67_rec_put_unique_prehashed_impl(a, rk, val, b_idx, filter_gran, is_quad, is_sec64, bmode_c, cmpge_c);
}

static inline __attribute__((always_inline)) void pa67_rec_put_impl(
    PackedArena67 *a, uint32_t rk, uint64_t val, uint32_t filter_gran, uint32_t hfn,
    const int is_quad, const int is_sec64, const int bmode_c, const int hfn_c, const int cmpge_c
) {
    const uint32_t bm = (bmode_c > 0) ? (uint32_t)bmode_c : a->bucket_mode;
    uint32_t g_hi = a->gen_hi, target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask, b_shift = a->bucket_shift, step = 1u;
    uint32_t * restrict kg_arr = a->slab->key_gen;
    uint64_t * restrict val_arr = a->slab->val;

    if (bm == GNO_GT_MODE_GT_B16) {
        uint32_t b_idx = hash_bucket_v67_c(rk, b_mask, b_shift, hfn, 4u, hfn_c);
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m512i v_kg = _mm512_load_si512((const void *)(kg_arr + base));
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) { val_arr[base + (uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            __mmask16 live;
            if (cmpge_c) {
                live = _mm512_cmpge_epu32_mask(v_kg, v_ghi);
            } else {
                const __m512i v_gmask = _mm512_set1_epi32((int)(~GNO_GT_KEY_MASK));
                live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            }
            if (__builtin_expect(live != (__mmask16)0xFFFFu, 1)) {
                pa67_rec_commit_slot(a, base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu)), target, rk, val, filter_gran, is_sec64);
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 4u;
            __m256i v_lo = _mm256_load_si256((const __m256i *)(kg_arr + base));
            __m256i v_hi = _mm256_load_si256((const __m256i *)(kg_arr + base + 8u));
            uint32_t hit = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_lo, v_target)))
                         | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_hi, v_target))) << 8u);
            if (hit) { val_arr[base + (uint32_t)__builtin_ctz(hit)] = val; return; }
            uint32_t live;
            if (cmpge_c) {
                live = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_lo, v_ghi), v_lo)))
                     | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_hi, v_ghi), v_hi))) << 8u);
            } else {
                const __m256i v_gmask = _mm256_set1_epi32((int)(~GNO_GT_KEY_MASK));
                live = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_lo, v_gmask), v_ghi)))
                     | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_hi, v_gmask), v_ghi))) << 8u);
            }
            if (__builtin_expect(live != 0xFFFFu, 1)) {
                pa67_rec_commit_slot(a, base + (uint32_t)__builtin_ctz((~live) & 0xFFFFu), target, rk, val, filter_gran, is_sec64);
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 4u;
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t kg = kg_arr[base + lane];
                if (kg == target) { val_arr[base + lane] = val; return; }
                if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi)) {
                    pa67_rec_commit_slot(a, base + lane, target, rk, val, filter_gran, is_sec64);
                    return;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else if (bm == GNO_GT_MODE_GT_B8) {
        uint32_t b_idx = hash_bucket_v67_c(rk, b_mask, b_shift, hfn, 3u, hfn_c);
#if defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            uint32_t base = b_idx << 3u;
            __m256i v_kg = _mm256_load_si256((const __m256i *)(kg_arr + base));
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) { val_arr[base + (uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            int live;
            if (cmpge_c) {
                live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v_kg, v_ghi), v_kg)));
            } else {
                const __m256i v_gmask = _mm256_set1_epi32((int)(~GNO_GT_KEY_MASK));
                live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            }
            if (__builtin_expect(live != 0xFF, 1)) {
                pa67_rec_commit_slot(a, base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF)), target, rk, val, filter_gran, is_sec64);
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 3u;
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = kg_arr[base + lane];
                if (kg == target) { val_arr[base + lane] = val; return; }
                if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi)) {
                    pa67_rec_commit_slot(a, base + lane, target, rk, val, filter_gran, is_sec64);
                    return;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
        uint32_t b_idx = hash_bucket_v67_c(rk, b_mask, b_shift, hfn, 2u, hfn_c);
#if defined(__SSE2__)
        const __m128i v_target = _mm_set1_epi32((int)target);
        const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_GT_KEY_MASK));
        const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
        (void)cmpge_c;
        while (1) {
            uint32_t base = b_idx << 2u;
            __m128i v_kg = _mm_load_si128((const __m128i *)(kg_arr + base));
            int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_kg, v_target)));
            if (hit) { val_arr[base + (uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xF, 1)) {
                pa67_rec_commit_slot(a, base + (uint32_t)__builtin_ctz((unsigned)((~live) & 0xF)), target, rk, val, filter_gran, is_sec64);
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            uint32_t base = b_idx << 2u;
            for (uint32_t lane = 0; lane < 4u; lane++) {
                uint32_t kg = kg_arr[base + lane];
                if (kg == target) { val_arr[base + lane] = val; return; }
                if (cmpge_c ? (kg < g_hi) : ((kg & ~GNO_GT_KEY_MASK) != g_hi)) {
                    pa67_rec_commit_slot(a, base + lane, target, rk, val, filter_gran, is_sec64);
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

static inline uint32_t pa67_total_unique_dirty(const PackedArena67 *pa) {
    uint32_t total = 0;
    if (pa->dense_cnt == 0u) return pa->count;
    const uint32_t * restrict kg_arr = pa->slab->key_gen;
    for (uint32_t i = 0; i < pa->count; i++) {
        uint32_t s = pa->dirty_slots[i];
        uint32_t rk = kg_arr[s] & GNO_GT_KEY_MASK;
        if (pa->dense_slot[rk >> 9] == 0u) total++;
    }
    for (uint32_t i = 0; i < pa->dense_cnt; i++) total += pa->dense_pool[i].dirty_cnt;
    return total;
}

typedef struct VecRingSeg67 {
    GnoGtIpcDesc        *descs;
    uint32_t             count;
    struct VecRingSeg67 *next;
} VecRingSeg67;

typedef struct {
    VecRingSeg67 *head;
    VecRingSeg67 *tail;
    uint32_t      seg_cap;
} VecRing67;

static void vec_ring_init(VecRing67 *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    VecRingSeg67 *s = (VecRingSeg67 *)calloc(1, sizeof(VecRingSeg67));
    s->descs = (GnoGtIpcDesc *)malloc(r->seg_cap * sizeof(GnoGtIpcDesc));
    r->head = r->tail = s;
}

static inline void vec_ring_push(VecRing67 *r, const GnoGtIpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        VecRingSeg67 *ns = (VecRingSeg67 *)calloc(1, sizeof(VecRingSeg67));
        ns->descs = (GnoGtIpcDesc *)malloc(r->seg_cap * sizeof(GnoGtIpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}

static void vec_ring_free(VecRing67 *r) {
    VecRingSeg67 *s = r->head;
    while (s) {
        VecRingSeg67 *nx = s->next;
        free(s->descs); free(s);
        s = nx;
    }
}

typedef struct {
    uint32_t raw_key;
    uint64_t val;
} VecCkptRec67;

#define CKPT67_INIT_SLAB_CAP  32768u

typedef struct __attribute__((aligned(64))) {
    VecCkptRec67 *buf;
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
} CkptSlab67;

static void ckpt67_slab_init(CkptSlab67 *c) {
    memset(c, 0, sizeof(*c));
    void *mem = NULL;
    if (posix_memalign(&mem, 64u, (size_t)CKPT67_INIT_SLAB_CAP * sizeof(VecCkptRec67)) != 0 || mem == NULL) abort();
    c->buf = (VecCkptRec67 *)mem;
    c->cap = CKPT67_INIT_SLAB_CAP;
}

static void ckpt67_slab_free(CkptSlab67 *c) {
    free(c->buf);
    memset(c, 0, sizeof(*c));
}

static inline void ckpt67_slab_reset(CkptSlab67 *c) {
    c->head = 0u; c->num_segs = 0u; c->total_recs = 0u;
    c->max_pg_dirty_hint = 0u; c->active_pages_hint = 0u;
    c->compactions = 0ULL; c->written_bytes = 0ULL; c->alloc_calls = 0ULL;
}

static void ckpt67_slab_ensure(CkptSlab67 *c, uint32_t need) {
    if (__builtin_expect(need <= c->cap, 1)) return;
    uint32_t ncap = c->cap ? c->cap : CKPT67_INIT_SLAB_CAP;
    while (ncap < need) ncap <<= 1;
    void *nmem = NULL;
    if (posix_memalign(&nmem, 64u, (size_t)ncap * sizeof(VecCkptRec67)) != 0 || nmem == NULL) abort();
    if (c->head > 0u) memcpy(nmem, c->buf, (size_t)c->head * sizeof(VecCkptRec67));
    free(c->buf);
    c->buf = (VecCkptRec67 *)nmem;
    c->cap = ncap;
    c->alloc_calls++;
}

static inline __attribute__((always_inline)) void pa67_prefetch_op_sparse(
    const PackedArena67 *pa, const V67Op *op, uint32_t b_mask, uint32_t b_shift, uint32_t hfn,
    const int bmode_c, const int hfn_c
) {
    uint32_t rk = op->raw_key;
    uint32_t pg = rk >> 9;
    int is_wr = (op->op == GNO_GT_OP_WRITE);
    const uint32_t bm = (bmode_c > 0) ? (uint32_t)bmode_c : pa->bucket_mode;
    uint32_t sh_bits = (bm == GNO_GT_MODE_GT_B16) ? 4u : ((bm == GNO_GT_MODE_GT_B8) ? 3u : 2u);
    uint32_t b_idx = hash_bucket_v67_c(rk, b_mask, b_shift, hfn, sh_bits, hfn_c);
    const void *p_kg = &pa->slab->key_gen[b_idx << sh_bits];
    if (is_wr) {
        __builtin_prefetch(p_kg, 1, 2);
    } else {
        __builtin_prefetch(p_kg, 0, 2);
        __builtin_prefetch(&pa->sector_bm[pg], 0, 2);
    }
}
