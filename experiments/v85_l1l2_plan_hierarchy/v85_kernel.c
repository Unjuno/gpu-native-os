#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v85.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V85_HAS_AVX512 1
#else
#define GNO_V85_HAS_AVX512 0
#endif

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t gno_v85_hash_state(const uint64_t *state) {
    uint64_t h = 14695981039346656037ULL;
    const size_t n = (size_t)GNO_V85_ROWS * (size_t)GNO_V85_LANES;
    for (size_t i = 0; i < n; ++i) {
        h ^= state[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t gno_v85_mode_cache_bytes(uint32_t mode) {
    if (mode == GNO_V85_MODE_M0_REF_DENSE) return 0ULL;
    if (mode == GNO_V85_MODE_M1_V84_L1_ONLY_8) return (uint64_t)GNO_V85_L1_SLOTS * sizeof(L1PlanV85);
    if (mode == GNO_V85_MODE_M2_FLAT_L1_32) return (uint64_t)GNO_V85_FLAT_L1_SLOTS * sizeof(L1PlanV85);
    return (uint64_t)GNO_V85_L1_SLOTS * sizeof(L1PlanV85) +
           (uint64_t)GNO_V85_L2_SLOTS * sizeof(L2CompactPlanV85);
}

GnoV85Engine *gno_v85_engine_create(void) {
    GnoV85Engine *eng = (GnoV85Engine *)calloc(1, sizeof(GnoV85Engine));
    return eng;
}

void gno_v85_engine_destroy(GnoV85Engine *eng) {
    free(eng);
}

void gno_v85_engine_init(GnoV85Engine *eng) {
    if (!eng) return;
    memset(eng, 0, sizeof(*eng));
}

void gno_v85_engine_reset_cache(GnoV85Engine *eng) {
    if (!eng) return;
    eng->access_clock = 0;
    eng->l1_consec_misses = 0;
    eng->l2_consec_misses = 0;
    for (uint32_t s = 0; s < GNO_V85_FLAT_L1_SLOTS; ++s) {
        eng->l1_slots[s].valid = 0;
        eng->l1_slots[s].prog_id = 0;
        eng->l1_slots[s].prog_version = 0;
        eng->l1_slots[s].last_access_clock = 0;
    }
    for (uint32_t s = 0; s < GNO_V85_L2_SLOTS; ++s) {
        eng->l2_slots[s].valid = 0;
        eng->l2_slots[s].prog_id = 0;
        eng->l2_slots[s].prog_version = 0;
        eng->l2_slots[s].last_access_clock = 0;
        eng->l2_slots[s].hit_count = 0;
    }
}

static void matmul_32x32_mod64(
    uint64_t C[GNO_V85_ROWS][GNO_V85_ROWS],
    const uint64_t A[GNO_V85_ROWS][GNO_V85_ROWS],
    const uint64_t B[GNO_V85_ROWS][GNO_V85_ROWS]
) {
    for (uint32_t i = 0; i < GNO_V85_ROWS; ++i) {
        for (uint32_t j = 0; j < GNO_V85_ROWS; ++j) {
            C[i][j] = 0ULL;
        }
        for (uint32_t k = 0; k < GNO_V85_ROWS; ++k) {
            uint64_t aik = A[i][k];
            if (aik == 0ULL) continue;
            for (uint32_t j = 0; j < GNO_V85_ROWS; ++j) {
                C[i][j] += aik * B[k][j];
            }
        }
    }
}

static void compile_l1_plan(
    L1PlanV85 *plan,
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
    for (uint32_t r = 0; r < GNO_V85_ROWS; ++r) {
        int is_ident = 1;
        for (uint32_t c = 0; c < GNO_V85_ROWS; ++c) {
            uint64_t v = mat_flat[r * GNO_V85_ROWS + c];
            plan->pow_mat[0][r][c] = v;
            uint64_t expected = (r == c) ? 1ULL : 0ULL;
            if (v != expected) is_ident = 0;
        }
        if (!is_ident) plan->dirty_rows[n_dirty++] = r;
    }
    plan->n_dirty_rows = n_dirty;

    for (uint32_t p = 1; p < GNO_V85_MAX_POW; ++p) {
        matmul_32x32_mod64(plan->pow_mat[p], plan->pow_mat[p - 1], plan->pow_mat[p - 1]);
    }

    for (uint32_t p = 0; p < GNO_V85_MAX_POW; ++p) {
        for (uint32_t r = 0; r < GNO_V85_ROWS; ++r) {
            uint32_t nnz = 0;
            for (uint32_t c = 0; c < GNO_V85_ROWS; ++c) {
                if (plan->pow_mat[p][r][c] != 0ULL) {
                    plan->pow_row_cols[p][r][nnz++] = c;
                }
            }
            plan->pow_row_nnz[p][r] = nnz;
        }
    }
}

static int pack_l1_to_l2(
    L2CompactPlanV85 *dst,
    const L1PlanV85 *src,
    uint64_t clock_val,
    uint32_t mutant_id
) {
    for (uint32_t p = 0; p < GNO_V85_MAX_POW; ++p) {
        uint32_t total_nnz = 0;
        for (uint32_t idx = 0; idx < src->n_dirty_rows; ++idx) {
            uint32_t r = src->dirty_rows[idx];
            total_nnz += src->pow_row_nnz[p][r];
        }
        if (total_nnz > GNO_V85_L2_MAX_NNZ_PER_POW) {
            return 0;
        }
    }

    dst->prog_id = src->prog_id;
    dst->prog_version = src->prog_version;
    dst->last_access_clock = clock_val;
    dst->valid = 1;
    dst->hit_count = 0;
    dst->n_dirty_rows = src->n_dirty_rows;
    for (uint32_t idx = 0; idx < src->n_dirty_rows; ++idx) {
        dst->dirty_rows[idx] = src->dirty_rows[idx];
    }

    for (uint32_t p = 0; p < GNO_V85_MAX_POW; ++p) {
        uint16_t cnt = 0;
        for (uint32_t idx = 0; idx < src->n_dirty_rows; ++idx) {
            uint32_t r = src->dirty_rows[idx];
            uint32_t nnz = src->pow_row_nnz[p][r];
            for (uint32_t k = 0; k < nnz; ++k) {
                uint32_t c = src->pow_row_cols[p][r][k];
                dst->pow_rows[p][cnt] = (uint8_t)idx;
                dst->pow_cols[p][cnt] = (uint8_t)c;
                dst->pow_vals[p][cnt] = src->pow_mat[p][r][c];
                ++cnt;
            }
        }
        if (mutant_id == GNO_V85_MUTANT_L2_TRUNCATE_NNZ && cnt > 1) {
            cnt -= 1;
        }
        dst->pow_nnz[p] = cnt;
    }
    return 1;
}

static void unpack_l2_to_l1(L1PlanV85 *dst, const L2CompactPlanV85 *src, uint64_t clock_val) {
    dst->prog_id = src->prog_id;
    dst->prog_version = src->prog_version;
    dst->last_access_clock = clock_val;
    dst->valid = 1;
    dst->n_dirty_rows = src->n_dirty_rows;
    for (uint32_t idx = 0; idx < src->n_dirty_rows; ++idx) {
        dst->dirty_rows[idx] = src->dirty_rows[idx];
    }
    memset(dst->pow_mat, 0, sizeof(dst->pow_mat));
    memset(dst->pow_row_nnz, 0, sizeof(dst->pow_row_nnz));
    for (uint32_t p = 0; p < GNO_V85_MAX_POW; ++p) {
        for (uint32_t k = 0; k < src->pow_nnz[p]; ++k) {
            uint32_t r = src->dirty_rows[src->pow_rows[p][k]];
            uint32_t c = src->pow_cols[p][k];
            uint64_t v = src->pow_vals[p][k];
            dst->pow_mat[p][r][c] = v;
            uint32_t pos = dst->pow_row_nnz[p][r]++;
            dst->pow_row_cols[p][r][pos] = c;
        }
    }
}

static void apply_dense_scalar_tick(
    uint64_t *dst,
    const uint64_t *src,
    const uint64_t *mat_flat
) {
    for (uint32_t r = 0; r < GNO_V85_ROWS; ++r) {
        uint64_t *dst_row = dst + (size_t)r * GNO_V85_LANES;
        memset(dst_row, 0, sizeof(uint64_t) * GNO_V85_LANES);
        for (uint32_t c = 0; c < GNO_V85_ROWS; ++c) {
            uint64_t a = mat_flat[r * GNO_V85_ROWS + c];
            if (a == 0ULL) continue;
            const uint64_t *src_row = src + (size_t)c * GNO_V85_LANES;
            for (uint32_t l = 0; l < GNO_V85_LANES; ++l) {
                dst_row[l] += a * src_row[l];
            }
        }
    }
}

static inline void vec_fmadd_row(uint64_t *out_row, const uint64_t *src_row, uint64_t a) {
#if GNO_V85_HAS_AVX512
    __m512i va = _mm512_set1_epi64((long long)a);
    for (uint32_t l = 0; l < GNO_V85_LANES; l += 8) {
        __m512i acc = _mm512_loadu_si512((const void *)(out_row + l));
        __m512i vs  = _mm512_loadu_si512((const void *)(src_row + l));
        __m512i prod = _mm512_mullo_epi64(va, vs);
        acc = _mm512_add_epi64(acc, prod);
        _mm512_storeu_si512((void *)(out_row + l), acc);
    }
#else
    for (uint32_t l = 0; l < GNO_V85_LANES; ++l) {
        out_row[l] += a * src_row[l];
    }
#endif
}

static uint64_t apply_l1_power_inplace(
    uint64_t *state,
    const L1PlanV85 *plan,
    uint32_t p,
    uint32_t mutant_id
) {
    const uint32_t n_dirty = plan->n_dirty_rows;
    if (n_dirty == 0) return 0ULL;

    uint64_t dirty_tmp[GNO_V85_ROWS][GNO_V85_LANES] __attribute__((aligned(64)));
    const int war_mutant = (mutant_id == GNO_V85_MUTANT_INPLACE_WAR_HAZARD);

    for (uint32_t idx = 0; idx < n_dirty; ++idx) {
        uint32_t r = plan->dirty_rows[idx];
        uint32_t nnz = plan->pow_row_nnz[p][r];
        uint64_t *out_row = war_mutant ? (state + (size_t)r * GNO_V85_LANES) : dirty_tmp[idx];
        memset(out_row, 0, sizeof(uint64_t) * GNO_V85_LANES);
        for (uint32_t k = 0; k < nnz; ++k) {
            uint32_t c = plan->pow_row_cols[p][r][k];
            vec_fmadd_row(out_row, state + (size_t)c * GNO_V85_LANES, plan->pow_mat[p][r][c]);
        }
    }
    if (!war_mutant) {
        for (uint32_t idx = 0; idx < n_dirty; ++idx) {
            uint32_t r = plan->dirty_rows[idx];
            memcpy(state + (size_t)r * GNO_V85_LANES, dirty_tmp[idx], sizeof(uint64_t) * GNO_V85_LANES);
        }
    }
    return (uint64_t)n_dirty;
}

static uint64_t apply_l2_power_inplace(
    uint64_t *state,
    const L2CompactPlanV85 *plan,
    uint32_t p,
    uint32_t mutant_id
) {
    const uint32_t n_dirty = plan->n_dirty_rows;
    if (n_dirty == 0) return 0ULL;

    uint64_t dirty_tmp[GNO_V85_ROWS][GNO_V85_LANES] __attribute__((aligned(64)));
    const int war_mutant = (mutant_id == GNO_V85_MUTANT_INPLACE_WAR_HAZARD);

    if (war_mutant) {
        for (uint32_t idx = 0; idx < n_dirty; ++idx) {
            memset(state + (size_t)plan->dirty_rows[idx] * GNO_V85_LANES, 0, sizeof(uint64_t) * GNO_V85_LANES);
        }
    } else {
        for (uint32_t idx = 0; idx < n_dirty; ++idx) {
            memset(dirty_tmp[idx], 0, sizeof(uint64_t) * GNO_V85_LANES);
        }
    }

    const uint16_t nnz = plan->pow_nnz[p];
    for (uint16_t k = 0; k < nnz; ++k) {
        uint32_t didx = plan->pow_rows[p][k];
        uint32_t c = plan->pow_cols[p][k];
        uint64_t a = plan->pow_vals[p][k];
        uint64_t *out_row = war_mutant ? (state + (size_t)plan->dirty_rows[didx] * GNO_V85_LANES) : dirty_tmp[didx];
        vec_fmadd_row(out_row, state + (size_t)c * GNO_V85_LANES, a);
    }

    if (!war_mutant) {
        for (uint32_t idx = 0; idx < n_dirty; ++idx) {
            uint32_t r = plan->dirty_rows[idx];
            memcpy(state + (size_t)r * GNO_V85_LANES, dirty_tmp[idx], sizeof(uint64_t) * GNO_V85_LANES);
        }
    }
    return (uint64_t)n_dirty;
}

static uint64_t apply_segment_l1(uint64_t *state, const L1PlanV85 *plan, uint32_t seg_ticks, uint32_t mutant_id) {
    uint64_t rows = 0ULL;
    uint32_t rem = seg_ticks;
    while (rem > 0) {
        uint32_t p = 0;
        while ((p + 1) < GNO_V85_MAX_POW && (1U << (p + 1)) <= rem) ++p;
        rows += apply_l1_power_inplace(state, plan, p, mutant_id);
        rem -= (1U << p);
    }
    return rows;
}

static uint64_t apply_segment_l2(uint64_t *state, const L2CompactPlanV85 *plan, uint32_t seg_ticks, uint32_t mutant_id) {
    uint64_t rows = 0ULL;
    uint32_t rem = seg_ticks;
    while (rem > 0) {
        uint32_t p = 0;
        while ((p + 1) < GNO_V85_MAX_POW && (1U << (p + 1)) <= rem) ++p;
        rows += apply_l2_power_inplace(state, plan, p, mutant_id);
        rem -= (1U << p);
    }
    return rows;
}

static int32_t select_l1_victim(GnoV85Engine *eng, uint32_t l1_cap, uint32_t scan_miss_thresh) {
    int32_t free_idx = -1, lru_idx = 0, mru_idx = 0;
    uint64_t min_clk = UINT64_MAX, max_clk = 0;
    for (uint32_t s = 0; s < l1_cap; ++s) {
        if (!eng->l1_slots[s].valid) {
            if (free_idx < 0) free_idx = (int32_t)s;
            continue;
        }
        uint64_t clk = eng->l1_slots[s].last_access_clock;
        if (clk < min_clk) { min_clk = clk; lru_idx = (int32_t)s; }
        if (clk >= max_clk) { max_clk = clk; mru_idx = (int32_t)s; }
    }
    if (free_idx >= 0) return free_idx;
    return (eng->l1_consec_misses >= scan_miss_thresh) ? mru_idx : lru_idx;
}

static int32_t select_l2_victim(GnoV85Engine *eng, uint32_t use_mru_on_scan, uint32_t scan_miss_thresh) {
    int32_t free_idx = -1, lru_idx = 0, mru_idx = 0;
    uint64_t min_clk = UINT64_MAX, max_clk = 0;
    for (uint32_t s = 0; s < GNO_V85_L2_SLOTS; ++s) {
        if (!eng->l2_slots[s].valid) {
            if (free_idx < 0) free_idx = (int32_t)s;
            continue;
        }
        uint64_t clk = eng->l2_slots[s].last_access_clock;
        if (clk < min_clk) { min_clk = clk; lru_idx = (int32_t)s; }
        if (clk >= max_clk) { max_clk = clk; mru_idx = (int32_t)s; }
    }
    if (free_idx >= 0) return free_idx;
    return (use_mru_on_scan && eng->l2_consec_misses >= scan_miss_thresh) ? mru_idx : lru_idx;
}

static void insert_into_l2(
    GnoV85Engine *eng,
    const L1PlanV85 *l1_plan,
    uint64_t clk,
    uint32_t use_mru_on_scan,
    uint32_t scan_miss_thresh,
    uint32_t mutant_id,
    V85RunStats *stats
) {
    for (uint32_t s = 0; s < GNO_V85_L2_SLOTS; ++s) {
        if (eng->l2_slots[s].valid && eng->l2_slots[s].prog_id == l1_plan->prog_id) {
            if (!pack_l1_to_l2(&eng->l2_slots[s], l1_plan, clk, mutant_id)) {
                eng->l2_slots[s].valid = 0;
                stats->l2_dense_bypasses += 1ULL;
            }
            return;
        }
    }
    int32_t target = select_l2_victim(eng, use_mru_on_scan, scan_miss_thresh);
    if (!pack_l1_to_l2(&eng->l2_slots[target], l1_plan, clk, mutant_id)) {
        stats->l2_dense_bypasses += 1ULL;
    }
}

int gno_v85_run_trace(
    GnoV85Engine *eng,
    uint64_t *state,
    const uint64_t *mat_bank,
    uint32_t n_mats,
    const DispatchStepV85 *steps,
    uint32_t n_steps,
    uint32_t mode,
    const HierarchyPolicyV85 *policy,
    uint32_t mutant_id,
    V85RunStats *out_stats
) {
    if (!eng || !state || !mat_bank || !steps || !out_stats) return -1;
    if (mode > GNO_V85_MODE_M4_L1_8_L2_32_PROMOTE) return -2;

    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->cache_footprint_bytes = gno_v85_mode_cache_bytes(mode);

    const uint32_t scan_thresh = (policy && policy->scan_miss_thresh > 0) ? policy->scan_miss_thresh : 4U;
    const uint32_t prom_thresh = (policy && policy->l2_promote_thresh > 0) ? policy->l2_promote_thresh : 2U;
    const uint32_t l2_mru_scan = (policy) ? policy->l2_use_mru_on_scan : 0U;

    const uint32_t l1_cap = (mode == GNO_V85_MODE_M2_FLAT_L1_32) ? GNO_V85_FLAT_L1_SLOTS : GNO_V85_L1_SLOTS;
    const int use_l2 = (mode == GNO_V85_MODE_M3_L1_8_L2_32_DIRECT || mode == GNO_V85_MODE_M4_L1_8_L2_32_PROMOTE);
    const int allow_promote = (mode == GNO_V85_MODE_M4_L1_8_L2_32_PROMOTE);

    uint64_t t_total_start = now_ns();
    uint64_t scratch[GNO_V85_ROWS * GNO_V85_LANES] __attribute__((aligned(64)));
    uint64_t ckpt[GNO_V85_ROWS * GNO_V85_LANES] __attribute__((aligned(64)));

    for (uint32_t s = 0; s < n_steps; ++s) {
        const DispatchStepV85 *st = &steps[s];
        if (st->mat_offset >= n_mats) return -3;
        const uint64_t *mat_flat = mat_bank + (size_t)st->mat_offset * GNO_V85_ROWS * GNO_V85_ROWS;

        if (mode == GNO_V85_MODE_M0_REF_DENSE) {
            uint64_t t_ex = now_ns();
            for (uint32_t t = 0; t < st->n_ticks; ++t) {
                int is_fault = ((st->fault_mask >> t) & 1U) != 0;
                if (is_fault) {
                    out_stats->total_faults += 1ULL;
                    memcpy(ckpt, state, sizeof(ckpt));
                    apply_dense_scalar_tick(scratch, state, mat_flat);
                    memcpy(state, scratch, sizeof(scratch));
                    out_stats->total_rows_written += GNO_V85_ROWS;
                    if (mutant_id != GNO_V85_MUTANT_SKIP_FAULT_ROLLBACK) {
                        memcpy(state, ckpt, sizeof(ckpt));
                        out_stats->total_rollbacks += 1ULL;
                        out_stats->total_rows_written += GNO_V85_ROWS;
                    }
                } else {
                    apply_dense_scalar_tick(scratch, state, mat_flat);
                    memcpy(state, scratch, sizeof(scratch));
                    out_stats->total_rows_written += GNO_V85_ROWS;
                }
            }
            out_stats->exec_ns += (now_ns() - t_ex);
            continue;
        }

        uint64_t t_plan_start = now_ns();
        eng->access_clock += 1ULL;
        const uint64_t clk = eng->access_clock;

        const L1PlanV85 *active_l1 = NULL;
        const L2CompactPlanV85 *active_l2 = NULL;

        int32_t l1_ver_mismatch = -1;
        for (uint32_t i = 0; i < l1_cap; ++i) {
            L1PlanV85 *slot = &eng->l1_slots[i];
            if (slot->valid && slot->prog_id == st->prog_id) {
                if (slot->prog_version == st->prog_version) {
                    slot->last_access_clock = clk;
                    eng->l1_consec_misses = 0;
                    out_stats->l1_hits += 1ULL;
                    active_l1 = slot;
                } else {
                    l1_ver_mismatch = (int32_t)i;
                }
                break;
            }
        }

        if (!active_l1 && l1_ver_mismatch < 0 && use_l2) {
            eng->l1_consec_misses += 1U;
            for (uint32_t i = 0; i < GNO_V85_L2_SLOTS; ++i) {
                L2CompactPlanV85 *l2 = &eng->l2_slots[i];
                if (l2->valid && l2->prog_id == st->prog_id) {
                    int ver_ok = (mutant_id == GNO_V85_MUTANT_L2_STALE_VERSION) || (l2->prog_version == st->prog_version);
                    if (ver_ok) {
                        l2->last_access_clock = clk;
                        l2->hit_count += 1U;
                        eng->l2_consec_misses = 0;
                        out_stats->l2_hits += 1ULL;
                        if (allow_promote && l2->hit_count >= prom_thresh) {
                            int32_t vic = select_l1_victim(eng, l1_cap, scan_thresh);
                            unpack_l2_to_l1(&eng->l1_slots[vic], l2, clk);
                            out_stats->l2_promotions += 1ULL;
                            active_l1 = &eng->l1_slots[vic];
                        } else {
                            active_l2 = l2;
                        }
                    } else {
                        l2->valid = 0;
                        out_stats->version_invalidations += 1ULL;
                    }
                    break;
                }
            }
        }

        if (!active_l1 && !active_l2) {
            if (l1_ver_mismatch >= 0) {
                out_stats->version_invalidations += 1ULL;
            } else if (!use_l2) {
                eng->l1_consec_misses += 1U;
            }
            eng->l2_consec_misses += 1U;
            out_stats->full_misses += 1ULL;

            int32_t target = (l1_ver_mismatch >= 0) ? l1_ver_mismatch : select_l1_victim(eng, l1_cap, scan_thresh);
            compile_l1_plan(&eng->l1_slots[target], st->prog_id, st->prog_version, clk, mat_flat);
            active_l1 = &eng->l1_slots[target];

            if (use_l2) {
                insert_into_l2(eng, active_l1, clk, l2_mru_scan, scan_thresh, mutant_id, out_stats);
            }
        }
        out_stats->plan_ns += (now_ns() - t_plan_start);

        uint64_t t_ex = now_ns();
        uint32_t t = 0;
        while (t < st->n_ticks) {
            uint32_t clean_len = 0;
            while ((t + clean_len) < st->n_ticks && (((st->fault_mask >> (t + clean_len)) & 1U) == 0)) {
                ++clean_len;
            }
            if (clean_len > 0) {
                out_stats->total_rows_written += active_l1
                    ? apply_segment_l1(state, active_l1, clean_len, mutant_id)
                    : apply_segment_l2(state, active_l2, clean_len, mutant_id);
                t += clean_len;
            }
            if (t < st->n_ticks && (((st->fault_mask >> t) & 1U) != 0)) {
                out_stats->total_faults += 1ULL;
                const uint32_t n_dirty = active_l1 ? active_l1->n_dirty_rows : active_l2->n_dirty_rows;
                const uint32_t *drows = active_l1 ? active_l1->dirty_rows : active_l2->dirty_rows;
                for (uint32_t idx = 0; idx < n_dirty; ++idx) {
                    uint32_t r = drows[idx];
                    memcpy(ckpt + (size_t)r * GNO_V85_LANES, state + (size_t)r * GNO_V85_LANES, sizeof(uint64_t) * GNO_V85_LANES);
                }
                out_stats->total_rows_written += active_l1
                    ? apply_l1_power_inplace(state, active_l1, 0, mutant_id)
                    : apply_l2_power_inplace(state, active_l2, 0, mutant_id);
                if (mutant_id != GNO_V85_MUTANT_SKIP_FAULT_ROLLBACK) {
                    for (uint32_t idx = 0; idx < n_dirty; ++idx) {
                        uint32_t r = drows[idx];
                        memcpy(state + (size_t)r * GNO_V85_LANES, ckpt + (size_t)r * GNO_V85_LANES, sizeof(uint64_t) * GNO_V85_LANES);
                    }
                    out_stats->total_rollbacks += 1ULL;
                    out_stats->total_rows_written += (uint64_t)n_dirty;
                }
                ++t;
            }
        }
        out_stats->exec_ns += (now_ns() - t_ex);
    }

    out_stats->total_ns = now_ns() - t_total_start;
    out_stats->final_state_hash = gno_v85_hash_state(state);
    return 0;
}
