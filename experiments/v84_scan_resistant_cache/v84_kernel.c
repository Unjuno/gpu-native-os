#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v84.h"

#include <stddef.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V84_HAS_AVX512 1
#else
#define GNO_V84_HAS_AVX512 0
#endif

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t gno_v84_hash_state(const uint64_t *state) {
    uint64_t h = 14695981039346656037ULL;
    const size_t n = (size_t)GNO_V84_ROWS * (size_t)GNO_V84_LANES;
    for (size_t i = 0; i < n; ++i) {
        h ^= state[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void gno_v84_engine_init(GnoV84Engine *eng) {
    if (!eng) return;
    memset(eng, 0, sizeof(*eng));
}

void gno_v84_engine_reset_cache(GnoV84Engine *eng) {
    if (!eng) return;
    eng->access_clock = 0;
    eng->consec_misses = 0;
    for (uint32_t s = 0; s < GNO_V84_CACHE_SLOTS; ++s) {
        eng->slots[s].valid = 0;
        eng->slots[s].prog_id = 0;
        eng->slots[s].prog_version = 0;
        eng->slots[s].last_access_clock = 0;
        eng->slots[s].hit_count = 0;
        eng->slots[s].is_protected = 0;
        eng->slots[s].n_dirty_rows = 0;
    }
}

static void matmul_32x32_mod64(
    uint64_t C[GNO_V84_ROWS][GNO_V84_ROWS],
    const uint64_t A[GNO_V84_ROWS][GNO_V84_ROWS],
    const uint64_t B[GNO_V84_ROWS][GNO_V84_ROWS]
) {
    for (uint32_t i = 0; i < GNO_V84_ROWS; ++i) {
        for (uint32_t j = 0; j < GNO_V84_ROWS; ++j) {
            C[i][j] = 0ULL;
        }
        for (uint32_t k = 0; k < GNO_V84_ROWS; ++k) {
            uint64_t aik = A[i][k];
            if (aik == 0ULL) continue;
            for (uint32_t j = 0; j < GNO_V84_ROWS; ++j) {
                C[i][j] += aik * B[k][j];
            }
        }
    }
}

static void compile_plan_v84(
    CachedPlanV84 *plan,
    uint64_t prog_id,
    uint64_t prog_version,
    uint64_t clock_val,
    const uint64_t *mat_flat
) {
    plan->prog_id = prog_id;
    plan->prog_version = prog_version;
    plan->last_access_clock = clock_val;
    plan->valid = 1;
    plan->hit_count = 0;
    plan->is_protected = 0;

    uint32_t n_dirty = 0;
    for (uint32_t r = 0; r < GNO_V84_ROWS; ++r) {
        int is_ident = 1;
        for (uint32_t c = 0; c < GNO_V84_ROWS; ++c) {
            uint64_t v = mat_flat[r * GNO_V84_ROWS + c];
            plan->pow_mat[0][r][c] = v;
            uint64_t expected = (r == c) ? 1ULL : 0ULL;
            if (v != expected) {
                is_ident = 0;
            }
        }
        if (!is_ident) {
            plan->dirty_rows[n_dirty++] = r;
        }
    }
    plan->n_dirty_rows = n_dirty;

    for (uint32_t p = 1; p < GNO_V84_MAX_POW; ++p) {
        matmul_32x32_mod64(plan->pow_mat[p], plan->pow_mat[p - 1], plan->pow_mat[p - 1]);
    }

    for (uint32_t p = 0; p < GNO_V84_MAX_POW; ++p) {
        for (uint32_t r = 0; r < GNO_V84_ROWS; ++r) {
            uint32_t nnz = 0;
            for (uint32_t c = 0; c < GNO_V84_ROWS; ++c) {
                if (plan->pow_mat[p][r][c] != 0ULL) {
                    plan->pow_row_cols[p][r][nnz++] = c;
                }
            }
            plan->pow_row_nnz[p][r] = nnz;
        }
    }
}

static void apply_dense_scalar_tick(
    uint64_t *dst,
    const uint64_t *src,
    const uint64_t *mat_flat
) {
    for (uint32_t r = 0; r < GNO_V84_ROWS; ++r) {
        uint64_t *dst_row = dst + (size_t)r * GNO_V84_LANES;
        memset(dst_row, 0, sizeof(uint64_t) * GNO_V84_LANES);
        for (uint32_t c = 0; c < GNO_V84_ROWS; ++c) {
            uint64_t a = mat_flat[r * GNO_V84_ROWS + c];
            if (a == 0ULL) continue;
            const uint64_t *src_row = src + (size_t)c * GNO_V84_LANES;
            for (uint32_t l = 0; l < GNO_V84_LANES; ++l) {
                dst_row[l] += a * src_row[l];
            }
        }
    }
}

static uint64_t apply_dyadic_power_inplace(
    uint64_t *state,
    const CachedPlanV84 *plan,
    uint32_t p,
    uint32_t mutant_id
) {
    const uint32_t n_dirty = plan->n_dirty_rows;
    if (n_dirty == 0) return 0ULL;

    uint64_t dirty_tmp[GNO_V84_ROWS][GNO_V84_LANES] __attribute__((aligned(64)));
    const int war_mutant = (mutant_id == GNO_V84_MUTANT_INPLACE_WAR_HAZARD);

    for (uint32_t idx = 0; idx < n_dirty; ++idx) {
        uint32_t r = plan->dirty_rows[idx];
        uint32_t nnz = plan->pow_row_nnz[p][r];
        uint64_t *out_row = war_mutant ? (state + (size_t)r * GNO_V84_LANES) : dirty_tmp[idx];

#if GNO_V84_HAS_AVX512
        __m512i vzero = _mm512_setzero_si512();
        for (uint32_t l = 0; l < GNO_V84_LANES; l += 8) {
            _mm512_storeu_si512((void *)(out_row + l), vzero);
        }
        for (uint32_t k = 0; k < nnz; ++k) {
            uint32_t c = plan->pow_row_cols[p][r][k];
            uint64_t a = plan->pow_mat[p][r][c];
            __m512i va = _mm512_set1_epi64((long long)a);
            const uint64_t *src_row = state + (size_t)c * GNO_V84_LANES;
            for (uint32_t l = 0; l < GNO_V84_LANES; l += 8) {
                __m512i acc = _mm512_loadu_si512((const void *)(out_row + l));
                __m512i vs  = _mm512_loadu_si512((const void *)(src_row + l));
                __m512i prod = _mm512_mullo_epi64(va, vs);
                acc = _mm512_add_epi64(acc, prod);
                _mm512_storeu_si512((void *)(out_row + l), acc);
            }
        }
#else
        memset(out_row, 0, sizeof(uint64_t) * GNO_V84_LANES);
        for (uint32_t k = 0; k < nnz; ++k) {
            uint32_t c = plan->pow_row_cols[p][r][k];
            uint64_t a = plan->pow_mat[p][r][c];
            const uint64_t *src_row = state + (size_t)c * GNO_V84_LANES;
            for (uint32_t l = 0; l < GNO_V84_LANES; ++l) {
                out_row[l] += a * src_row[l];
            }
        }
#endif
    }

    if (!war_mutant) {
        for (uint32_t idx = 0; idx < n_dirty; ++idx) {
            uint32_t r = plan->dirty_rows[idx];
            memcpy(
                state + (size_t)r * GNO_V84_LANES,
                dirty_tmp[idx],
                sizeof(uint64_t) * GNO_V84_LANES
            );
        }
    }
    return (uint64_t)n_dirty;
}

static uint64_t apply_segment_dyadic(
    uint64_t *state,
    const CachedPlanV84 *plan,
    uint32_t seg_ticks,
    uint32_t mutant_id
) {
    uint64_t rows_written = 0ULL;
    uint32_t rem = seg_ticks;
    while (rem > 0) {
        uint32_t p = 0;
        while ((p + 1) < GNO_V84_MAX_POW && (1U << (p + 1)) <= rem) {
            ++p;
        }
        rows_written += apply_dyadic_power_inplace(state, plan, p, mutant_id);
        rem -= (1U << p);
    }
    return rows_written;
}

static void promote_slot_if_eligible(
    GnoV84Engine *eng,
    uint32_t hit_idx,
    uint32_t k_protected,
    uint32_t promote_hits
) {
    if (k_protected == 0) return;
    CachedPlanV84 *slot = &eng->slots[hit_idx];
    if (slot->is_protected) return;
    if (slot->hit_count < promote_hits) return;

    /* Count current protected slots and locate LRU protected slot */
    uint32_t prot_count = 0;
    int32_t lru_prot_idx = -1;
    uint64_t lru_prot_clk = UINT64_MAX;
    for (uint32_t s = 0; s < GNO_V84_CACHE_SLOTS; ++s) {
        if (eng->slots[s].valid && eng->slots[s].is_protected) {
            ++prot_count;
            if (eng->slots[s].last_access_clock < lru_prot_clk) {
                lru_prot_clk = eng->slots[s].last_access_clock;
                lru_prot_idx = (int32_t)s;
            }
        }
    }
    if (prot_count >= k_protected && lru_prot_idx >= 0) {
        eng->slots[lru_prot_idx].is_protected = 0;
        eng->slots[lru_prot_idx].hit_count = 0;
    }
    slot->is_protected = 1;
}

static CachedPlanV84 *lookup_or_compile_plan_v84(
    GnoV84Engine *eng,
    uint64_t prog_id,
    uint64_t prog_version,
    const uint64_t *mat_flat,
    uint32_t mode,
    const CachePolicyV84 *policy,
    uint32_t mutant_id,
    V84RunStats *stats
) {
    eng->access_clock += 1ULL;
    const uint64_t clk = eng->access_clock;

    const int alias_mutant = (mutant_id == GNO_V84_MUTANT_STALE_SLOT_ALIAS);
    const int ver_mutant   = (mutant_id == GNO_V84_MUTANT_STALE_HANDLE_VERSION);

    uint32_t k_protected = 0;
    uint32_t promote_hits = 1;
    uint32_t scan_miss_thresh = 1000000U;
    uint32_t mru_in_protected = 0;

    if (mode == GNO_V84_MODE_M2_V84_MRU_8) {
        scan_miss_thresh = 1;
        mru_in_protected = 1;
    } else if (mode == GNO_V84_MODE_M3_V84_SLRU_8) {
        k_protected = 5;
        promote_hits = 1;
        scan_miss_thresh = 1000000U;
    } else if (mode == GNO_V84_MODE_M4_V84_ADAPTIVE && policy != NULL) {
        k_protected = policy->k_protected;
        if (k_protected >= GNO_V84_CACHE_SLOTS) k_protected = GNO_V84_CACHE_SLOTS - 1;
        promote_hits = (policy->promote_hits == 0) ? 1 : policy->promote_hits;
        scan_miss_thresh = (policy->scan_miss_thresh == 0) ? 1 : policy->scan_miss_thresh;
        mru_in_protected = policy->mru_in_protected ? 1 : 0;
    }

    if (alias_mutant) {
        uint32_t idx = (uint32_t)(prog_id & (GNO_V84_CACHE_SLOTS - 1));
        if (eng->slots[idx].valid) {
            eng->slots[idx].last_access_clock = clk;
            eng->consec_misses = 0;
            stats->cache_hits += 1ULL;
            return &eng->slots[idx];
        }
    }

    int32_t free_idx = -1;
    for (uint32_t s = 0; s < GNO_V84_CACHE_SLOTS; ++s) {
        CachedPlanV84 *slot = &eng->slots[s];
        if (!slot->valid) {
            if (free_idx < 0) free_idx = (int32_t)s;
            continue;
        }
        if (slot->prog_id == prog_id) {
            if (ver_mutant || slot->prog_version == prog_version) {
                slot->last_access_clock = clk;
                if (slot->hit_count < 1000000U) slot->hit_count += 1U;
                eng->consec_misses = 0;
                promote_slot_if_eligible(eng, s, k_protected, promote_hits);
                stats->cache_hits += 1ULL;
                return slot;
            }
            /* Exact version-bump invalidation in place */
            stats->version_invalidations += 1ULL;
            stats->cache_misses += 1ULL;
            eng->consec_misses += 1U;
            compile_plan_v84(slot, prog_id, prog_version, clk, mat_flat);
            return slot;
        }
    }

    /* Cache miss */
    stats->cache_misses += 1ULL;
    eng->consec_misses += 1U;

    if (free_idx >= 0) {
        compile_plan_v84(&eng->slots[free_idx], prog_id, prog_version, clk, mat_flat);
        return &eng->slots[free_idx];
    }

    stats->cache_evictions += 1ULL;
    const int use_mru = (eng->consec_misses >= scan_miss_thresh);

    /* Victim selection: prefer probationary (is_protected == 0) slots first */
    int32_t prob_lru = -1, prob_mru = -1;
    uint64_t prob_min_clk = UINT64_MAX, prob_max_clk = 0;
    int32_t all_lru = 0, all_mru = 0;
    uint64_t all_min_clk = UINT64_MAX, all_max_clk = 0;

    for (uint32_t s = 0; s < GNO_V84_CACHE_SLOTS; ++s) {
        uint64_t sc = eng->slots[s].last_access_clock;
        if (sc < all_min_clk) { all_min_clk = sc; all_lru = (int32_t)s; }
        if (sc >= all_max_clk) { all_max_clk = sc; all_mru = (int32_t)s; }
        if (!eng->slots[s].is_protected) {
            if (sc < prob_min_clk) { prob_min_clk = sc; prob_lru = (int32_t)s; }
            if (sc >= prob_max_clk) { prob_max_clk = sc; prob_mru = (int32_t)s; }
        }
    }

    int32_t victim = all_lru;
    if (prob_lru >= 0) {
        if (use_mru) {
            victim = prob_mru;
            stats->scan_mru_evictions += 1ULL;
        } else {
            victim = prob_lru;
        }
    } else {
        if (use_mru && mru_in_protected) {
            victim = all_mru;
            stats->scan_mru_evictions += 1ULL;
        } else {
            victim = all_lru;
        }
    }

    compile_plan_v84(&eng->slots[victim], prog_id, prog_version, clk, mat_flat);
    return &eng->slots[victim];
}

int gno_v84_run_trace(
    GnoV84Engine *eng,
    uint64_t *state,
    const uint64_t *mat_bank,
    uint32_t n_mats,
    const DispatchStepV84 *steps,
    uint32_t n_steps,
    uint32_t mode,
    const CachePolicyV84 *policy,
    uint32_t mutant_id,
    V84RunStats *out_stats
) {
    if (!eng || !state || !mat_bank || !steps || !out_stats) {
        return -1;
    }
    if (mode > GNO_V84_MODE_M4_V84_ADAPTIVE) {
        return -2;
    }

    memset(out_stats, 0, sizeof(*out_stats));
    uint64_t t_total_start = now_ns();

    uint64_t scratch[GNO_V84_ROWS * GNO_V84_LANES] __attribute__((aligned(64)));
    uint64_t ckpt[GNO_V84_ROWS * GNO_V84_LANES] __attribute__((aligned(64)));

    for (uint32_t s = 0; s < n_steps; ++s) {
        const DispatchStepV84 *st = &steps[s];
        if (st->mat_offset >= n_mats) {
            return -3;
        }
        const uint64_t *mat_flat = mat_bank + (size_t)st->mat_offset * GNO_V84_ROWS * GNO_V84_ROWS;

        if (mode == GNO_V84_MODE_M0_REF_DENSE) {
            uint64_t t_exec_start = now_ns();
            for (uint32_t t = 0; t < st->n_ticks; ++t) {
                int is_fault = ((st->fault_mask >> t) & 1U) != 0;
                if (is_fault) {
                    out_stats->total_faults += 1ULL;
                    memcpy(ckpt, state, sizeof(ckpt));
                    apply_dense_scalar_tick(scratch, state, mat_flat);
                    memcpy(state, scratch, sizeof(scratch));
                    out_stats->total_rows_written += GNO_V84_ROWS;
                    if (mutant_id != GNO_V84_MUTANT_SKIP_FAULT_ROLLBACK) {
                        memcpy(state, ckpt, sizeof(ckpt));
                        out_stats->total_rollbacks += 1ULL;
                        out_stats->total_rows_written += GNO_V84_ROWS;
                    }
                } else {
                    apply_dense_scalar_tick(scratch, state, mat_flat);
                    memcpy(state, scratch, sizeof(scratch));
                    out_stats->total_rows_written += GNO_V84_ROWS;
                }
            }
            out_stats->exec_ns += (now_ns() - t_exec_start);
            continue;
        }

        uint64_t t_plan_start = now_ns();
        CachedPlanV84 *plan = lookup_or_compile_plan_v84(
            eng, st->prog_id, st->prog_version, mat_flat, mode, policy, mutant_id, out_stats
        );
        out_stats->plan_ns += (now_ns() - t_plan_start);

        uint64_t t_exec_start = now_ns();
        uint32_t t = 0;
        while (t < st->n_ticks) {
            uint32_t clean_len = 0;
            while ((t + clean_len) < st->n_ticks && (((st->fault_mask >> (t + clean_len)) & 1U) == 0)) {
                ++clean_len;
            }
            if (clean_len > 0) {
                out_stats->total_rows_written += apply_segment_dyadic(state, plan, clean_len, mutant_id);
                t += clean_len;
            }
            if (t < st->n_ticks && (((st->fault_mask >> t) & 1U) != 0)) {
                out_stats->total_faults += 1ULL;
                uint32_t n_dirty = plan->n_dirty_rows;
                for (uint32_t idx = 0; idx < n_dirty; ++idx) {
                    uint32_t r = plan->dirty_rows[idx];
                    memcpy(
                        ckpt + (size_t)r * GNO_V84_LANES,
                        state + (size_t)r * GNO_V84_LANES,
                        sizeof(uint64_t) * GNO_V84_LANES
                    );
                }
                out_stats->total_rows_written += apply_dyadic_power_inplace(state, plan, 0, mutant_id);
                if (mutant_id != GNO_V84_MUTANT_SKIP_FAULT_ROLLBACK) {
                    for (uint32_t idx = 0; idx < n_dirty; ++idx) {
                        uint32_t r = plan->dirty_rows[idx];
                        memcpy(
                            state + (size_t)r * GNO_V84_LANES,
                            ckpt + (size_t)r * GNO_V84_LANES,
                            sizeof(uint64_t) * GNO_V84_LANES
                        );
                    }
                    out_stats->total_rollbacks += 1ULL;
                    out_stats->total_rows_written += (uint64_t)n_dirty;
                }
                ++t;
            }
        }
        out_stats->exec_ns += (now_ns() - t_exec_start);
    }

    out_stats->total_ns = now_ns() - t_total_start;
    out_stats->final_state_hash = gno_v84_hash_state(state);
    return 0;
}
