#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v86.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V86_USE_AVX512 1
#else
#define GNO_V86_USE_AVX512 0
#endif

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct {
    uint8_t  valid;
    uint8_t  dirty_count;
    uint16_t _pad0;
    uint32_t prog_id;
    uint32_t prog_version;
    uint64_t last_used;
    uint8_t  dirty_rows[GNO_V86_NROWS];
    uint64_t pow_mat[GNO_V86_MAX_POWS][GNO_V86_NROWS][GNO_V86_NROWS];
} L1PlanV86;

typedef struct {
    uint8_t  valid;
    uint8_t  dirty_count;
    uint16_t hit_count;
    uint32_t prog_id;
    uint32_t prog_version;
    uint64_t last_used;
    uint8_t  dirty_rows[GNO_V86_NROWS];
    uint16_t nnz_per_pow[GNO_V86_MAX_POWS];
    uint8_t  entry_dirty_idx[GNO_V86_MAX_POWS][GNO_V86_L2_MAX_NNZ_PER_POW];
    uint8_t  entry_col[GNO_V86_MAX_POWS][GNO_V86_L2_MAX_NNZ_PER_POW];
    uint64_t entry_val[GNO_V86_MAX_POWS][GNO_V86_L2_MAX_NNZ_PER_POW];
} L2CompactPlanV86;

typedef struct {
    L1PlanV86 l1[GNO_V86_L1_CAP];
    L2CompactPlanV86 l2[GNO_V86_L2_CAP];
    uint64_t clock_tick;
    uint32_t consecutive_misses;
    uint32_t _pad;
    GnoV86Stats stats;
    /* Scratchpads for WAR-safe dirty execution and rollback */
    uint64_t dirty_tmp[GNO_V86_NROWS][GNO_V86_LANES];
    uint64_t rollback_buf[GNO_V86_NROWS][GNO_V86_LANES];
} GnoV86Engine;

void* gno_v86_engine_create(void) {
    GnoV86Engine* eng = (GnoV86Engine*)calloc(1, sizeof(GnoV86Engine));
    return (void*)eng;
}

void gno_v86_engine_destroy(void* engine) {
    free(engine);
}

void gno_v86_engine_reset(void* engine) {
    if (!engine) return;
    memset(engine, 0, sizeof(GnoV86Engine));
}

uint64_t gno_v86_engine_cache_bytes(void) {
    return (uint64_t)(sizeof(L1PlanV86) * GNO_V86_L1_CAP +
                      sizeof(L2CompactPlanV86) * GNO_V86_L2_CAP);
}

uint32_t gno_v86_has_avx512(void) {
    return (uint32_t)GNO_V86_USE_AVX512;
}

void gno_v86_get_stats(const void* engine, GnoV86Stats* out_stats) {
    if (!engine || !out_stats) return;
    const GnoV86Engine* eng = (const GnoV86Engine*)engine;
    *out_stats = eng->stats;
}

uint64_t gno_v86_state_hash(const uint64_t* state) {
    uint64_t h = 14695981039346656037ULL;
    const uint64_t prime = 1099511628211ULL;
    for (int i = 0; i < GNO_V86_NROWS * GNO_V86_LANES; ++i) {
        uint64_t v = state[i];
        h ^= (v & 0xFFULL); h *= prime;
        h ^= ((v >> 8) & 0xFFULL); h *= prime;
        h ^= ((v >> 16) & 0xFFULL); h *= prime;
        h ^= ((v >> 24) & 0xFFULL); h *= prime;
        h ^= ((v >> 32) & 0xFFULL); h *= prime;
        h ^= ((v >> 40) & 0xFFULL); h *= prime;
        h ^= ((v >> 48) & 0xFFULL); h *= prime;
        h ^= ((v >> 56) & 0xFFULL); h *= prime;
    }
    return h;
}

/* Dense 32x32 matrix multiplication over Z_{2^64} */
static void matmul32_mod64(
    const uint64_t A[GNO_V86_NROWS][GNO_V86_NROWS],
    const uint64_t B[GNO_V86_NROWS][GNO_V86_NROWS],
    uint64_t C[GNO_V86_NROWS][GNO_V86_NROWS]
) {
    for (int i = 0; i < GNO_V86_NROWS; ++i) {
        for (int j = 0; j < GNO_V86_NROWS; ++j) {
            C[i][j] = 0ULL;
        }
        for (int k = 0; k < GNO_V86_NROWS; ++k) {
            uint64_t aik = A[i][k];
            if (aik == 0ULL) continue;
            for (int j = 0; j < GNO_V86_NROWS; ++j) {
                C[i][j] += aik * B[k][j];
            }
        }
    }
}

/* Detect rows differing from Identity */
static uint8_t detect_dirty_rows(
    const uint64_t mat[GNO_V86_NROWS][GNO_V86_NROWS],
    uint8_t out_dirty[GNO_V86_NROWS]
) {
    uint8_t cnt = 0;
    for (int r = 0; r < GNO_V86_NROWS; ++r) {
        int is_id = 1;
        for (int c = 0; c < GNO_V86_NROWS; ++c) {
            uint64_t expect = (r == c) ? 1ULL : 0ULL;
            if (mat[r][c] != expect) {
                is_id = 0;
                break;
            }
        }
        if (!is_id) {
            out_dirty[cnt++] = (uint8_t)r;
        }
    }
    return cnt;
}

/* Compress L1Plan into L2CompactPlan if nnz <= cap for every power */
static int compress_l1_to_l2(const L1PlanV86* src, L2CompactPlanV86* dst) {
    dst->dirty_count = src->dirty_count;
    memcpy(dst->dirty_rows, src->dirty_rows, src->dirty_count);
    for (int p = 0; p < GNO_V86_MAX_POWS; ++p) {
        uint16_t nnz = 0;
        for (uint8_t di = 0; di < src->dirty_count; ++di) {
            uint8_t r = src->dirty_rows[di];
            for (uint8_t c = 0; c < GNO_V86_NROWS; ++c) {
                uint64_t val = src->pow_mat[p][r][c];
                if (val != 0ULL) {
                    if (nnz >= GNO_V86_L2_MAX_NNZ_PER_POW) {
                        return 0; /* Dense overflow: bypass L2 */
                    }
                    dst->entry_dirty_idx[p][nnz] = di;
                    dst->entry_col[p][nnz] = c;
                    dst->entry_val[p][nnz] = val;
                    nnz++;
                }
            }
        }
        dst->nnz_per_pow[p] = nnz;
    }
    dst->valid = 1;
    dst->prog_id = src->prog_id;
    dst->prog_version = src->prog_version;
    dst->hit_count = 0;
    return 1;
}

/* Save state rows on warp_mask into rollback_buf */
static void save_warps_to_buf(
    const uint64_t* state,
    uint64_t buf[GNO_V86_NROWS][GNO_V86_LANES],
    uint8_t warp_mask
) {
    for (int w = 0; w < GNO_V86_NUM_WARPS; ++w) {
        if (!(warp_mask & (1U << w))) continue;
        int base = w * GNO_V86_WARP_LANES;
        for (int r = 0; r < GNO_V86_NROWS; ++r) {
            memcpy(&buf[r][base], &state[r * GNO_V86_LANES + base],
                   sizeof(uint64_t) * GNO_V86_WARP_LANES);
        }
    }
}

static void restore_warps_from_buf(
    uint64_t* state,
    const uint64_t buf[GNO_V86_NROWS][GNO_V86_LANES],
    uint8_t warp_mask
) {
    for (int w = 0; w < GNO_V86_NUM_WARPS; ++w) {
        if (!(warp_mask & (1U << w))) continue;
        int base = w * GNO_V86_WARP_LANES;
        for (int r = 0; r < GNO_V86_NROWS; ++r) {
            memcpy(&state[r * GNO_V86_LANES + base], &buf[r][base],
                   sizeof(uint64_t) * GNO_V86_WARP_LANES);
        }
    }
}

/* Apply a single dense matrix step on active warps (M0 reference) */
static void exec_dense_ref_warps(
    GnoV86Engine* eng,
    uint64_t* state,
    const uint64_t* mat_flat,
    uint32_t steps,
    uint8_t warp_mask,
    uint8_t fault_flag
) {
    if (fault_flag) {
        /* Exact rollback semantics: save, execute, rollback => no net change */
        save_warps_to_buf(state, eng->rollback_buf, warp_mask);
    }
    for (uint32_t s = 0; s < steps; ++s) {
        for (int w = 0; w < GNO_V86_NUM_WARPS; ++w) {
            if (!(warp_mask & (1U << w))) continue;
            int base = w * GNO_V86_WARP_LANES;
            for (int r = 0; r < GNO_V86_NROWS; ++r) {
                for (int l = 0; l < GNO_V86_WARP_LANES; ++l) {
                    eng->dirty_tmp[r][base + l] = 0ULL;
                }
                for (int c = 0; c < GNO_V86_NROWS; ++c) {
                    uint64_t a = mat_flat[r * GNO_V86_NROWS + c];
                    if (a == 0ULL) continue;
                    const uint64_t* src_row = &state[c * GNO_V86_LANES + base];
                    uint64_t* dst_row = &eng->dirty_tmp[r][base];
                    for (int l = 0; l < GNO_V86_WARP_LANES; ++l) {
                        dst_row[l] += a * src_row[l];
                    }
                }
            }
            for (int r = 0; r < GNO_V86_NROWS; ++r) {
                memcpy(&state[r * GNO_V86_LANES + base],
                       &eng->dirty_tmp[r][base],
                       sizeof(uint64_t) * GNO_V86_WARP_LANES);
            }
        }
    }
    if (fault_flag) {
        restore_warps_from_buf(state, eng->rollback_buf, warp_mask);
        eng->stats.fault_rollbacks++;
    }
}

/* Vectorized multiply-add helper over 1 warp (32 lanes = 4 x AVX-512 vectors) */
static inline void vec_fmadd_warp(uint64_t* dst, const uint64_t* src, uint64_t coeff) {
#if GNO_V86_USE_AVX512
    __m512i vc = _mm512_set1_epi64((long long)coeff);
    for (int l = 0; l < GNO_V86_WARP_LANES; l += 8) {
        __m512i vd = _mm512_loadu_si512((const void*)(dst + l));
        __m512i vs = _mm512_loadu_si512((const void*)(src + l));
        __m512i vp = _mm512_mullo_epi64(vc, vs);
        _mm512_storeu_si512((void*)(dst + l), _mm512_add_epi64(vd, vp));
    }
#else
    for (int l = 0; l < GNO_V86_WARP_LANES; ++l) {
        dst[l] += coeff * src[l];
    }
#endif
}

static inline void vec_zero_warp(uint64_t* dst) {
#if GNO_V86_USE_AVX512
    __m512i vz = _mm512_setzero_si512();
    for (int l = 0; l < GNO_V86_WARP_LANES; l += 8) {
        _mm512_storeu_si512((void*)(dst + l), vz);
    }
#else
    memset(dst, 0, sizeof(uint64_t) * GNO_V86_WARP_LANES);
#endif
}

/* Execute L1 dyadic plan on warp_mask (WAR-safe dirty_tmp commit) */
static void exec_l1_plan_warps(
    GnoV86Engine* eng,
    uint64_t* state,
    const L1PlanV86* plan,
    uint32_t steps,
    uint8_t warp_mask
) {
    uint8_t dcnt = plan->dirty_count;
    if (dcnt == 0 || steps == 0 || warp_mask == 0) return;

    for (int p = 0; p < GNO_V86_MAX_POWS; ++p) {
        if (!(steps & (1U << p))) continue;
        for (int w = 0; w < GNO_V86_NUM_WARPS; ++w) {
            if (!(warp_mask & (1U << w))) continue;
            int base = w * GNO_V86_WARP_LANES;
            for (uint8_t di = 0; di < dcnt; ++di) {
                uint8_t r = plan->dirty_rows[di];
                uint64_t* dst = &eng->dirty_tmp[di][base];
                vec_zero_warp(dst);
                for (int c = 0; c < GNO_V86_NROWS; ++c) {
                    uint64_t coeff = plan->pow_mat[p][r][c];
                    if (coeff == 0ULL) continue;
                    vec_fmadd_warp(dst, &state[c * GNO_V86_LANES + base], coeff);
                }
            }
            for (uint8_t di = 0; di < dcnt; ++di) {
                uint8_t r = plan->dirty_rows[di];
                memcpy(&state[r * GNO_V86_LANES + base],
                       &eng->dirty_tmp[di][base],
                       sizeof(uint64_t) * GNO_V86_WARP_LANES);
            }
        }
    }
}

/* Execute L2 compact sparse plan directly on warp_mask (zero runtime matmul) */
static void exec_l2_plan_warps(
    GnoV86Engine* eng,
    uint64_t* state,
    const L2CompactPlanV86* plan,
    uint32_t steps,
    uint8_t warp_mask
) {
    uint8_t dcnt = plan->dirty_count;
    if (dcnt == 0 || steps == 0 || warp_mask == 0) return;

    int active_w[GNO_V86_NUM_WARPS];
    int n_aw = 0;
    for (int w = 0; w < GNO_V86_NUM_WARPS; ++w) {
        if (warp_mask & (1U << w)) active_w[n_aw++] = w * GNO_V86_WARP_LANES;
    }
    for (int p = 0; p < GNO_V86_MAX_POWS; ++p) {
        if (!(steps & (1U << p))) continue;
        uint16_t nnz = plan->nnz_per_pow[p];
        for (int aw = 0; aw < n_aw; ++aw) {
            int base = active_w[aw];
            for (uint8_t di = 0; di < dcnt; ++di) {
                vec_zero_warp(&eng->dirty_tmp[di][base]);
            }
        }
        /* Coefficient-outer, warp-inner: reuse matrix entry across all fused warps */
        for (uint16_t k = 0; k < nnz; ++k) {
            uint8_t di = plan->entry_dirty_idx[p][k];
            uint8_t c  = plan->entry_col[p][k];
            uint64_t val = plan->entry_val[p][k];
            const uint64_t* src_row_base = &state[c * GNO_V86_LANES];
            uint64_t* dst_row_base = eng->dirty_tmp[di];
            for (int aw = 0; aw < n_aw; ++aw) {
                int base = active_w[aw];
                vec_fmadd_warp(dst_row_base + base, src_row_base + base, val);
            }
        }
        for (int aw = 0; aw < n_aw; ++aw) {
            int base = active_w[aw];
            for (uint8_t di = 0; di < dcnt; ++di) {
                uint8_t r = plan->dirty_rows[di];
                memcpy(&state[r * GNO_V86_LANES + base],
                       &eng->dirty_tmp[di][base],
                       sizeof(uint64_t) * GNO_V86_WARP_LANES);
            }
        }
    }
}

/* Resolve plan from L1/L2 hierarchy; returns 1 for L1 (idx in *out_idx), 2 for L2 */
static int resolve_plan_l1l2(
    GnoV86Engine* eng,
    uint32_t prog_id,
    uint32_t prog_version,
    const uint64_t* mat_flat,
    const GnoV86Policy* policy,
    int* out_idx
) {
    uint64_t t0 = now_ns();
    eng->clock_tick++;

    /* 1. Search L1 */
    for (int i = 0; i < GNO_V86_L1_CAP; ++i) {
        if (eng->l1[i].valid && eng->l1[i].prog_id == prog_id) {
            if (eng->l1[i].prog_version == prog_version) {
                eng->l1[i].last_used = eng->clock_tick;
                eng->consecutive_misses = 0;
                eng->stats.l1_hits++;
                *out_idx = i;
                eng->stats.plan_ns += (now_ns() - t0);
                return 1;
            } else {
                eng->l1[i].valid = 0;
                eng->stats.version_invalidations++;
            }
        }
    }

    /* 2. Search L2 */
    for (int i = 0; i < GNO_V86_L2_CAP; ++i) {
        if (eng->l2[i].valid && eng->l2[i].prog_id == prog_id) {
            if (eng->l2[i].prog_version == prog_version) {
                eng->l2[i].last_used = eng->clock_tick;
                eng->l2[i].hit_count++;
                eng->consecutive_misses = 0;
                eng->stats.l2_hits++;
                *out_idx = i;
                eng->stats.plan_ns += (now_ns() - t0);
                return 2;
            } else {
                eng->l2[i].valid = 0;
                eng->stats.version_invalidations++;
            }
        }
    }

    /* 3. Full miss: select L1 victim (adaptive LRU/MRU) */
    eng->stats.full_misses++;
    eng->consecutive_misses++;

    int victim = -1;
    for (int i = 0; i < GNO_V86_L1_CAP; ++i) {
        if (!eng->l1[i].valid) {
            victim = i;
            break;
        }
    }
    if (victim < 0) {
        int use_mru = (policy && policy->scan_miss_thresh > 0 &&
                       eng->consecutive_misses >= policy->scan_miss_thresh);
        victim = 0;
        for (int i = 1; i < GNO_V86_L1_CAP; ++i) {
            if (use_mru) {
                if (eng->l1[i].last_used > eng->l1[victim].last_used) victim = i;
            } else {
                if (eng->l1[i].last_used < eng->l1[victim].last_used) victim = i;
            }
        }
        /* Demote evicted L1 slot into L2 if sparse */
        int l2_slot = -1;
        for (int j = 0; j < GNO_V86_L2_CAP; ++j) {
            if (!eng->l2[j].valid) { l2_slot = j; break; }
        }
        if (l2_slot < 0) {
            l2_slot = 0;
            for (int j = 1; j < GNO_V86_L2_CAP; ++j) {
                if (eng->l2[j].last_used < eng->l2[l2_slot].last_used) l2_slot = j;
            }
        }
        if (compress_l1_to_l2(&eng->l1[victim], &eng->l2[l2_slot])) {
            eng->l2[l2_slot].last_used = eng->l1[victim].last_used;
        } else {
            eng->stats.l2_dense_bypasses++;
        }
    }

    /* Build dyadic powers P_0..P_4 in L1[victim] */
    L1PlanV86* dst = &eng->l1[victim];
    dst->valid = 1;
    dst->prog_id = prog_id;
    dst->prog_version = prog_version;
    dst->last_used = eng->clock_tick;
    for (int r = 0; r < GNO_V86_NROWS; ++r) {
        for (int c = 0; c < GNO_V86_NROWS; ++c) {
            dst->pow_mat[0][r][c] = mat_flat[r * GNO_V86_NROWS + c];
        }
    }
    dst->dirty_count = detect_dirty_rows(dst->pow_mat[0], dst->dirty_rows);
    for (int p = 1; p < GNO_V86_MAX_POWS; ++p) {
        matmul32_mod64(dst->pow_mat[p - 1], dst->pow_mat[p - 1], dst->pow_mat[p]);
    }

    *out_idx = victim;
    eng->stats.plan_ns += (now_ns() - t0);
    return 1;
}

/* Execute one task (or fused homogeneous warp_mask) using resolved L1/L2 plan */
static void execute_resolved_plan(
    GnoV86Engine* eng,
    uint64_t* state,
    int level,
    int idx,
    uint32_t steps,
    uint8_t warp_mask,
    uint8_t fault_flag,
    uint32_t mutant_id
) {
    uint64_t t0 = now_ns();
    if (fault_flag) {
        save_warps_to_buf(state, eng->rollback_buf, warp_mask);
    }
    if (level == 1) {
        exec_l1_plan_warps(eng, state, &eng->l1[idx], steps, warp_mask);
    } else {
        exec_l2_plan_warps(eng, state, &eng->l2[idx], steps, warp_mask);
    }
    if (fault_flag) {
        restore_warps_from_buf(state, eng->rollback_buf, warp_mask);
        eng->stats.fault_rollbacks++;
        if (mutant_id == GNO_V86_MUTANT_LEAK_FAULT_NEIGHBOR) {
            /* Mutant: corrupt adjacent warp lane 0 on fault */
            uint8_t neigh = (uint8_t)((warp_mask << 1) & 0x0FU);
            if (neigh == 0) neigh = 0x01U;
            for (int w = 0; w < GNO_V86_NUM_WARPS; ++w) {
                if ((neigh & (1U << w)) && !(warp_mask & (1U << w))) {
                    state[w * GNO_V86_WARP_LANES] ^= 0xDEADBEEFULL;
                    break;
                }
            }
        }
    }
    eng->stats.exec_ns += (now_ns() - t0);
}

int gno_v86_dispatch_single(
    void* engine,
    uint64_t* state,
    const uint64_t* prog_mats,
    uint32_t num_progs,
    const GnoV86Task* task,
    uint32_t mode,
    const GnoV86Policy* policy,
    uint32_t mutant_id
) {
    if (!engine || !state || !prog_mats || !task) return -1;
    if (task->prog_index >= num_progs) return -2;
    GnoV86Engine* eng = (GnoV86Engine*)engine;
    const uint64_t* mat_flat = &prog_mats[(size_t)task->prog_index * GNO_V86_NROWS * GNO_V86_NROWS];

    eng->stats.tasks_executed++;
    eng->stats.waves_executed++;

    if (mode == GNO_V86_MODE_M0_REF_DENSE) {
        uint64_t t0 = now_ns();
        exec_dense_ref_warps(eng, state, mat_flat, task->steps, task->warp_mask, task->fault_flag);
        eng->stats.exec_ns += (now_ns() - t0);
        return 0;
    }

    int idx = 0;
    int level = resolve_plan_l1l2(eng, task->prog_id, task->prog_version, mat_flat, policy, &idx);
    execute_resolved_plan(eng, state, level, idx, task->steps, task->warp_mask, task->fault_flag, mutant_id);
    return 0;
}

int gno_v86_dispatch_batch(
    void* engine,
    uint64_t* state,
    const uint64_t* prog_mats,
    uint32_t num_progs,
    const GnoV86Task* tasks,
    uint32_t num_tasks,
    uint32_t mode,
    const GnoV86Policy* policy,
    uint32_t mutant_id
) {
    if (!engine || !state || !prog_mats || (!tasks && num_tasks > 0)) return -1;
    GnoV86Engine* eng = (GnoV86Engine*)engine;

    if (mode == GNO_V86_MODE_M0_REF_DENSE || mode == GNO_V86_MODE_M1_SERIAL_L1L2) {
        for (uint32_t i = 0; i < num_tasks; ++i) {
            int rc = gno_v86_dispatch_single(engine, state, prog_mats, num_progs,
                                             &tasks[i], mode, policy, mutant_id);
            if (rc != 0) return rc;
        }
        return 0;
    }

    uint32_t max_wave = (policy && policy->max_wave_size >= 1 && policy->max_wave_size <= 8)
                        ? policy->max_wave_size : 4;
    uint32_t enable_homog = (mode == GNO_V86_MODE_M4_ADAPTIVE_FUSED &&
                             (!policy || policy->enable_homog_fusion));

    uint32_t pos = 0;
    while (pos < num_tasks) {
        uint64_t ts0 = now_ns();
        /* Pack a conflict-free spatial wave preserving strict program order */
        uint8_t used_warps = 0;
        uint32_t wave_len = 0;
        uint32_t wave_idx[8];

        while (pos + wave_len < num_tasks && wave_len < max_wave) {
            uint8_t wm = tasks[pos + wave_len].warp_mask;
            if (mutant_id != GNO_V86_MUTANT_IGNORE_WARP_CONFLICT) {
                if ((used_warps & wm) != 0) {
                    break; /* WAW/RAW warp dependency: close wave */
                }
            }
            used_warps |= wm;
            wave_idx[wave_len] = pos + wave_len;
            wave_len++;
        }
        if (wave_len == 0) {
            wave_idx[wave_len++] = pos;
            used_warps = tasks[pos].warp_mask;
        }
        eng->stats.waves_executed++;
        eng->stats.sched_ns += (now_ns() - ts0);

        if (mutant_id == GNO_V86_MUTANT_IGNORE_WARP_CONFLICT && wave_len >= 2) {
            /* Reverse execution order inside wave to expose conflict bug */
            uint32_t tmp = wave_idx[0];
            wave_idx[0] = wave_idx[wave_len - 1];
            wave_idx[wave_len - 1] = tmp;
        }

        if (mode == GNO_V86_MODE_M2_COARSE_BATCH_ABORT) {
            /* Coarse-grained wave rollback: save entire wave's warps */
            uint64_t te0 = now_ns();
            save_warps_to_buf(state, eng->rollback_buf, used_warps);
            eng->stats.exec_ns += (now_ns() - te0);

            int any_fault = 0;
            for (uint32_t k = 0; k < wave_len; ++k) {
                const GnoV86Task* tk = &tasks[wave_idx[k]];
                if (tk->prog_index >= num_progs) return -2;
                const uint64_t* mat_flat = &prog_mats[(size_t)tk->prog_index * GNO_V86_NROWS * GNO_V86_NROWS];
                int idx = 0;
                int level = resolve_plan_l1l2(eng, tk->prog_id, tk->prog_version, mat_flat, policy, &idx);
                execute_resolved_plan(eng, state, level, idx, tk->steps, tk->warp_mask, 0, GNO_V86_MUTANT_NONE);
                eng->stats.tasks_executed++;
                if (tk->fault_flag) any_fault = 1;
            }
            if (any_fault) {
                /* Abort entire wave, restore all warps, then replay healthy tasks serially */
                uint64_t tr0 = now_ns();
                restore_warps_from_buf(state, eng->rollback_buf, used_warps);
                eng->stats.coarse_wave_aborts++;
                eng->stats.fault_rollbacks++;
                eng->stats.exec_ns += (now_ns() - tr0);

                if (mutant_id != GNO_V86_MUTANT_COARSE_SKIP_REPLAY) {
                    for (uint32_t k = 0; k < wave_len; ++k) {
                        const GnoV86Task* tk = &tasks[wave_idx[k]];
                        if (tk->fault_flag) continue;
                        const uint64_t* mat_flat = &prog_mats[(size_t)tk->prog_index * GNO_V86_NROWS * GNO_V86_NROWS];
                        int idx = 0;
                        int level = resolve_plan_l1l2(eng, tk->prog_id, tk->prog_version, mat_flat, policy, &idx);
                        execute_resolved_plan(eng, state, level, idx, tk->steps, tk->warp_mask, 0, GNO_V86_MUTANT_NONE);
                        eng->stats.recomputed_tasks++;
                    }
                }
            }
        } else {
            /* M3 (warp isolated) or M4 (warp isolated + homogeneous plan fusion) */
            uint8_t done[8] = {0};
            for (uint32_t k = 0; k < wave_len; ++k) {
                if (done[k]) continue;
                const GnoV86Task* tk = &tasks[wave_idx[k]];
                if (tk->prog_index >= num_progs) return -2;
                done[k] = 1;
                eng->stats.tasks_executed++;

                uint8_t merged_healthy_mask = tk->fault_flag ? 0 : tk->warp_mask;
                uint8_t merged_fault_mask   = tk->fault_flag ? tk->warp_mask : 0;

                if (enable_homog) {
                    for (uint32_t j = k + 1; j < wave_len; ++j) {
                        if (done[j]) continue;
                        const GnoV86Task* tj = &tasks[wave_idx[j]];
                        int ver_ok = (mutant_id == GNO_V86_MUTANT_HOMOG_IGNORE_VERSION)
                                     ? 1 : (tj->prog_version == tk->prog_version);
                        if (tj->prog_id == tk->prog_id && tj->steps == tk->steps && ver_ok) {
                            done[j] = 1;
                            eng->stats.tasks_executed++;
                            eng->stats.homog_fusions++;
                            if (tj->fault_flag) {
                                merged_fault_mask |= tj->warp_mask;
                            } else {
                                merged_healthy_mask |= tj->warp_mask;
                            }
                        }
                    }
                }

                const uint64_t* mat_flat = &prog_mats[(size_t)tk->prog_index * GNO_V86_NROWS * GNO_V86_NROWS];
                int idx = 0;
                int level = resolve_plan_l1l2(eng, tk->prog_id, tk->prog_version, mat_flat, policy, &idx);

                if (merged_healthy_mask) {
                    execute_resolved_plan(eng, state, level, idx, tk->steps,
                                          merged_healthy_mask, 0, mutant_id);
                }
                if (merged_fault_mask) {
                    execute_resolved_plan(eng, state, level, idx, tk->steps,
                                          merged_fault_mask, 1, mutant_id);
                }
            }
        }

        pos += wave_len;
    }

    return 0;
}
