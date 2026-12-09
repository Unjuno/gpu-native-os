#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v83.h"

#include <stddef.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V83_HAS_AVX512 1
#else
#define GNO_V83_HAS_AVX512 0
#endif

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t gno_v83_hash_state(const uint64_t *state) {
    /* Deterministic FNV-1a 64-bit hash over 32 * 128 uint64_t elements */
    uint64_t h = 14695981039346656037ULL;
    const size_t n = (size_t)GNO_V83_ROWS * (size_t)GNO_V83_LANES;
    for (size_t i = 0; i < n; ++i) {
        uint64_t v = state[i];
        h ^= v;
        h *= 1099511628211ULL;
    }
    return h;
}

void gno_v83_engine_init(GnoV83Engine *eng) {
    if (!eng) return;
    memset(eng, 0, sizeof(*eng));
}

void gno_v83_engine_reset_cache(GnoV83Engine *eng) {
    if (!eng) return;
    eng->access_clock = 0;
    for (uint32_t s = 0; s < GNO_V83_CACHE_SLOTS; ++s) {
        eng->slots[s].valid = 0;
        eng->slots[s].prog_id = 0;
        eng->slots[s].prog_version = 0;
        eng->slots[s].last_access_clock = 0;
        eng->slots[s].n_dirty_rows = 0;
    }
}

/* 32x32 matrix multiplication over Z_{2^64}: C = A * B */
static void matmul_32x32_mod64(
    uint64_t C[GNO_V83_ROWS][GNO_V83_ROWS],
    const uint64_t A[GNO_V83_ROWS][GNO_V83_ROWS],
    const uint64_t B[GNO_V83_ROWS][GNO_V83_ROWS]
) {
    for (uint32_t i = 0; i < GNO_V83_ROWS; ++i) {
        for (uint32_t j = 0; j < GNO_V83_ROWS; ++j) {
            C[i][j] = 0ULL;
        }
        for (uint32_t k = 0; k < GNO_V83_ROWS; ++k) {
            uint64_t aik = A[i][k];
            if (aik == 0ULL) continue;
            for (uint32_t j = 0; j < GNO_V83_ROWS; ++j) {
                C[i][j] += aik * B[k][j];
            }
        }
    }
}

/* Compile dyadic power table P_0..P_4 and dirty-row index list for a program matrix */
static void compile_plan_v83(
    CachedPlanV83 *plan,
    uint64_t prog_id,
    uint64_t prog_version,
    uint64_t clock_val,
    const uint64_t *mat_flat
) {
    plan->prog_id = prog_id;
    plan->prog_version = prog_version;
    plan->last_access_clock = clock_val;
    plan->valid = 1;

    uint32_t n_dirty = 0;
    for (uint32_t r = 0; r < GNO_V83_ROWS; ++r) {
        int is_ident = 1;
        for (uint32_t c = 0; c < GNO_V83_ROWS; ++c) {
            uint64_t v = mat_flat[r * GNO_V83_ROWS + c];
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

    for (uint32_t p = 1; p < GNO_V83_MAX_POW; ++p) {
        matmul_32x32_mod64(plan->pow_mat[p], plan->pow_mat[p - 1], plan->pow_mat[p - 1]);
    }

    for (uint32_t p = 0; p < GNO_V83_MAX_POW; ++p) {
        for (uint32_t r = 0; r < GNO_V83_ROWS; ++r) {
            uint32_t nnz = 0;
            for (uint32_t c = 0; c < GNO_V83_ROWS; ++c) {
                if (plan->pow_mat[p][r][c] != 0ULL) {
                    plan->pow_row_cols[p][r][nnz++] = c;
                }
            }
            plan->pow_row_nnz[p][r] = nnz;
        }
    }
}

/* Scalar reference single-tick dense update: dst = M * src */
static void apply_dense_scalar_tick(
    uint64_t *dst,
    const uint64_t *src,
    const uint64_t *mat_flat
) {
    for (uint32_t r = 0; r < GNO_V83_ROWS; ++r) {
        uint64_t *dst_row = dst + (size_t)r * GNO_V83_LANES;
        memset(dst_row, 0, sizeof(uint64_t) * GNO_V83_LANES);
        for (uint32_t c = 0; c < GNO_V83_ROWS; ++c) {
            uint64_t a = mat_flat[r * GNO_V83_ROWS + c];
            if (a == 0ULL) continue;
            const uint64_t *src_row = src + (size_t)c * GNO_V83_LANES;
            for (uint32_t l = 0; l < GNO_V83_LANES; ++l) {
                dst_row[l] += a * src_row[l];
            }
        }
    }
}

/* Apply a single dyadic power P_p in-place on `state` using WAR-safe dirty_tmp staging
 * (unless MUTANT_INPLACE_WAR_HAZARD is enabled).
 * Returns number of state rows written.
 */
static uint64_t apply_dyadic_power_inplace(
    uint64_t *state,
    const CachedPlanV83 *plan,
    uint32_t p,
    uint32_t mutant_id
) {
    const uint32_t n_dirty = plan->n_dirty_rows;
    if (n_dirty == 0) {
        return 0ULL;
    }

    uint64_t dirty_tmp[GNO_V83_ROWS][GNO_V83_LANES] __attribute__((aligned(64)));
    const int war_mutant = (mutant_id == GNO_V83_MUTANT_INPLACE_WAR_HAZARD);

    for (uint32_t idx = 0; idx < n_dirty; ++idx) {
        uint32_t r = plan->dirty_rows[idx];
        uint32_t nnz = plan->pow_row_nnz[p][r];
        uint64_t *out_row = war_mutant ? (state + (size_t)r * GNO_V83_LANES) : dirty_tmp[idx];

#if GNO_V83_HAS_AVX512
        __m512i vzero = _mm512_setzero_si512();
        for (uint32_t l = 0; l < GNO_V83_LANES; l += 8) {
            _mm512_storeu_si512((void *)(out_row + l), vzero);
        }
        for (uint32_t k = 0; k < nnz; ++k) {
            uint32_t c = plan->pow_row_cols[p][r][k];
            uint64_t a = plan->pow_mat[p][r][c];
            __m512i va = _mm512_set1_epi64((long long)a);
            const uint64_t *src_row = state + (size_t)c * GNO_V83_LANES;
            for (uint32_t l = 0; l < GNO_V83_LANES; l += 8) {
                __m512i acc = _mm512_loadu_si512((const void *)(out_row + l));
                __m512i vs  = _mm512_loadu_si512((const void *)(src_row + l));
                __m512i prod = _mm512_mullo_epi64(va, vs);
                acc = _mm512_add_epi64(acc, prod);
                _mm512_storeu_si512((void *)(out_row + l), acc);
            }
        }
#else
        memset(out_row, 0, sizeof(uint64_t) * GNO_V83_LANES);
        for (uint32_t k = 0; k < nnz; ++k) {
            uint32_t c = plan->pow_row_cols[p][r][k];
            uint64_t a = plan->pow_mat[p][r][c];
            const uint64_t *src_row = state + (size_t)c * GNO_V83_LANES;
            for (uint32_t l = 0; l < GNO_V83_LANES; ++l) {
                out_row[l] += a * src_row[l];
            }
        }
#endif
    }

    if (!war_mutant) {
        for (uint32_t idx = 0; idx < n_dirty; ++idx) {
            uint32_t r = plan->dirty_rows[idx];
            memcpy(
                state + (size_t)r * GNO_V83_LANES,
                dirty_tmp[idx],
                sizeof(uint64_t) * GNO_V83_LANES
            );
        }
    }
    return (uint64_t)n_dirty;
}

/* Apply a contiguous clean segment of `seg_ticks` using cached dyadic powers P_0..P_4 */
static uint64_t apply_segment_dyadic(
    uint64_t *state,
    const CachedPlanV83 *plan,
    uint32_t seg_ticks,
    uint32_t mutant_id
) {
    uint64_t rows_written = 0ULL;
    uint32_t rem = seg_ticks;
    while (rem > 0) {
        uint32_t p = 0;
        while ((p + 1) < GNO_V83_MAX_POW && (1U << (p + 1)) <= rem) {
            ++p;
        }
        rows_written += apply_dyadic_power_inplace(state, plan, p, mutant_id);
        rem -= (1U << p);
    }
    return rows_written;
}

/* Lookup or compile plan according to cache policy (M1 single-slot, M2 direct-mapped, M3 LRU) */
static CachedPlanV83 *lookup_or_compile_plan(
    GnoV83Engine *eng,
    uint64_t prog_id,
    uint64_t prog_version,
    const uint64_t *mat_flat,
    uint32_t mode,
    uint32_t mutant_id,
    V83RunStats *stats
) {
    eng->access_clock += 1ULL;
    const uint64_t clk = eng->access_clock;

    const int alias_mutant = (mutant_id == GNO_V83_MUTANT_STALE_SLOT_ALIAS);
    const int ver_mutant   = (mutant_id == GNO_V83_MUTANT_STALE_HANDLE_VERSION);

    if (mode == GNO_V83_MODE_M1_V82_SINGLE_SLOT) {
        CachedPlanV83 *slot = &eng->slots[0];
        if (slot->valid && (alias_mutant || slot->prog_id == prog_id)) {
            if (ver_mutant || slot->prog_version == prog_version) {
                slot->last_access_clock = clk;
                stats->cache_hits += 1ULL;
                return slot;
            }
            stats->version_invalidations += 1ULL;
        } else if (slot->valid) {
            stats->cache_evictions += 1ULL;
        }
        stats->cache_misses += 1ULL;
        compile_plan_v83(slot, prog_id, prog_version, clk, mat_flat);
        return slot;
    }

    if (mode == GNO_V83_MODE_M2_DIRECT_MAPPED_8) {
        uint32_t idx = (uint32_t)(prog_id & (GNO_V83_CACHE_SLOTS - 1));
        CachedPlanV83 *slot = &eng->slots[idx];
        if (slot->valid && (alias_mutant || slot->prog_id == prog_id)) {
            if (ver_mutant || slot->prog_version == prog_version) {
                slot->last_access_clock = clk;
                stats->cache_hits += 1ULL;
                return slot;
            }
            stats->version_invalidations += 1ULL;
        } else if (slot->valid) {
            stats->cache_evictions += 1ULL;
        }
        stats->cache_misses += 1ULL;
        compile_plan_v83(slot, prog_id, prog_version, clk, mat_flat);
        return slot;
    }

    /* MODE_M3_LRU_8: 8-slot fully-associative LRU */
    int32_t free_idx = -1;
    int32_t lru_idx = 0;
    uint64_t lru_clock = UINT64_MAX;

    if (alias_mutant) {
        uint32_t idx = (uint32_t)(prog_id & (GNO_V83_CACHE_SLOTS - 1));
        if (eng->slots[idx].valid) {
            eng->slots[idx].last_access_clock = clk;
            stats->cache_hits += 1ULL;
            return &eng->slots[idx];
        }
    }

    for (uint32_t s = 0; s < GNO_V83_CACHE_SLOTS; ++s) {
        CachedPlanV83 *slot = &eng->slots[s];
        if (!slot->valid) {
            if (free_idx < 0) free_idx = (int32_t)s;
            continue;
        }
        if (slot->prog_id == prog_id) {
            if (ver_mutant || slot->prog_version == prog_version) {
                slot->last_access_clock = clk;
                stats->cache_hits += 1ULL;
                return slot;
            }
            stats->version_invalidations += 1ULL;
            stats->cache_misses += 1ULL;
            compile_plan_v83(slot, prog_id, prog_version, clk, mat_flat);
            return slot;
        }
        if (slot->last_access_clock < lru_clock) {
            lru_clock = slot->last_access_clock;
            lru_idx = (int32_t)s;
        }
    }

    stats->cache_misses += 1ULL;
    int32_t target = (free_idx >= 0) ? free_idx : lru_idx;
    if (free_idx < 0) {
        stats->cache_evictions += 1ULL;
    }
    compile_plan_v83(&eng->slots[target], prog_id, prog_version, clk, mat_flat);
    return &eng->slots[target];
}

int gno_v83_run_trace(
    GnoV83Engine *eng,
    uint64_t *state,
    const uint64_t *mat_bank,
    uint32_t n_mats,
    const DispatchStepV83 *steps,
    uint32_t n_steps,
    uint32_t mode,
    uint32_t mutant_id,
    V83RunStats *out_stats
) {
    if (!eng || !state || !mat_bank || !steps || !out_stats) {
        return -1;
    }
    if (mode > GNO_V83_MODE_M3_LRU_8) {
        return -2;
    }

    memset(out_stats, 0, sizeof(*out_stats));
    uint64_t t_total_start = now_ns();

    uint64_t scratch[GNO_V83_ROWS * GNO_V83_LANES] __attribute__((aligned(64)));
    uint64_t ckpt[GNO_V83_ROWS * GNO_V83_LANES] __attribute__((aligned(64)));

    for (uint32_t s = 0; s < n_steps; ++s) {
        const DispatchStepV83 *st = &steps[s];
        if (st->mat_offset >= n_mats) {
            return -3;
        }
        const uint64_t *mat_flat = mat_bank + (size_t)st->mat_offset * GNO_V83_ROWS * GNO_V83_ROWS;

        if (mode == GNO_V83_MODE_M0_REF_DENSE) {
            uint64_t t_exec_start = now_ns();
            for (uint32_t t = 0; t < st->n_ticks; ++t) {
                int is_fault = ((st->fault_mask >> t) & 1U) != 0;
                if (is_fault) {
                    out_stats->total_faults += 1ULL;
                    memcpy(ckpt, state, sizeof(ckpt));
                    apply_dense_scalar_tick(scratch, state, mat_flat);
                    memcpy(state, scratch, sizeof(scratch));
                    out_stats->total_rows_written += GNO_V83_ROWS;
                    if (mutant_id != GNO_V83_MUTANT_SKIP_FAULT_ROLLBACK) {
                        memcpy(state, ckpt, sizeof(ckpt));
                        out_stats->total_rollbacks += 1ULL;
                        out_stats->total_rows_written += GNO_V83_ROWS;
                    }
                } else {
                    apply_dense_scalar_tick(scratch, state, mat_flat);
                    memcpy(state, scratch, sizeof(scratch));
                    out_stats->total_rows_written += GNO_V83_ROWS;
                }
            }
            out_stats->exec_ns += (now_ns() - t_exec_start);
            continue;
        }

        uint64_t t_plan_start = now_ns();
        CachedPlanV83 *plan = lookup_or_compile_plan(
            eng, st->prog_id, st->prog_version, mat_flat, mode, mutant_id, out_stats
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
                        ckpt + (size_t)r * GNO_V83_LANES,
                        state + (size_t)r * GNO_V83_LANES,
                        sizeof(uint64_t) * GNO_V83_LANES
                    );
                }
                out_stats->total_rows_written += apply_dyadic_power_inplace(state, plan, 0, mutant_id);
                if (mutant_id != GNO_V83_MUTANT_SKIP_FAULT_ROLLBACK) {
                    for (uint32_t idx = 0; idx < n_dirty; ++idx) {
                        uint32_t r = plan->dirty_rows[idx];
                        memcpy(
                            state + (size_t)r * GNO_V83_LANES,
                            ckpt + (size_t)r * GNO_V83_LANES,
                            sizeof(uint64_t) * GNO_V83_LANES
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
    out_stats->final_state_hash = gno_v83_hash_state(state);
    return 0;
}
