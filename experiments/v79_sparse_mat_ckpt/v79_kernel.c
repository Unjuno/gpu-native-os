#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v79.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V79_HAS_AVX512DQ 1
#else
#define GNO_V79_HAS_AVX512DQ 0
#endif

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t fnv1a_step(uint64_t h, uint64_t v) {
    return (h ^ v) * 0x100000001b3ULL;
}

typedef struct {
    uint32_t row_off[GNO_V79_DIM + 1U];
    uint16_t col_idx[GNO_V79_DIM * GNO_V79_DIM];
    uint64_t vals[GNO_V79_DIM * GNO_V79_DIM];
    uint32_t nnz;
} CsrMat32;

static void dense_to_csr(const uint64_t *M, CsrMat32 *csr, int32_t mutant_id) {
    uint32_t pos = 0;
    for (uint32_t r = 0; r < GNO_V79_DIM; ++r) {
        csr->row_off[r] = pos;
        const uint64_t *row = M + (size_t)r * GNO_V79_DIM;
        for (uint32_t c = 0; c < GNO_V79_DIM; ++c) {
            if (row[c] != 0ULL) {
                csr->col_idx[pos] = (uint16_t)c;
                csr->vals[pos] = row[c];
                pos++;
            }
        }
    }
    csr->row_off[GNO_V79_DIM] = pos;
    csr->nnz = pos;
    if (mutant_id == GNO_V79_MUTANT_DROP_CSR_NNZ && csr->row_off[1] > csr->row_off[0]) {
        csr->row_off[1]--;
    }
}

/* Exact 64-bit modular affine-matrix composition: (M_next, c_next) o (M_acc, c_acc) */
static void compose_affine_mats(
    const uint64_t *mats, const uint64_t *biases, uint32_t num_steps,
    uint64_t *out_M, uint64_t *out_c, int32_t mutant_id
) {
    memcpy(out_M, mats, (size_t)GNO_V79_DIM * GNO_V79_DIM * sizeof(uint64_t));
    memcpy(out_c, biases, (size_t)GNO_V79_DIM * sizeof(uint64_t));

    uint64_t tmp_M[GNO_V79_DIM * GNO_V79_DIM];
    uint64_t tmp_c[GNO_V79_DIM];

    for (uint32_t s = 1; s < num_steps; ++s) {
        const uint64_t *Mn = mats + (size_t)s * GNO_V79_DIM * GNO_V79_DIM;
        const uint64_t *cn = biases + (size_t)s * GNO_V79_DIM;
        memset(tmp_M, 0, sizeof(tmp_M));
        for (uint32_t i = 0; i < GNO_V79_DIM; ++i) {
            uint64_t acc_c = cn[i];
            for (uint32_t k = 0; k < GNO_V79_DIM; ++k) {
                uint64_t a = (mutant_id == GNO_V79_MUTANT_BAD_MAT_COMPOSE)
                    ? out_M[i * GNO_V79_DIM + k]
                    : Mn[i * GNO_V79_DIM + k];
                if (a == 0ULL) continue;
                acc_c += Mn[i * GNO_V79_DIM + k] * out_c[k];
                const uint64_t *brow = (mutant_id == GNO_V79_MUTANT_BAD_MAT_COMPOSE)
                    ? (Mn + (size_t)k * GNO_V79_DIM)
                    : (out_M + (size_t)k * GNO_V79_DIM);
                uint64_t *drow = tmp_M + (size_t)i * GNO_V79_DIM;
                for (uint32_t j = 0; j < GNO_V79_DIM; ++j) {
                    drow[j] += a * brow[j];
                }
            }
            tmp_c[i] = acc_c;
        }
        memcpy(out_M, tmp_M, sizeof(tmp_M));
        memcpy(out_c, tmp_c, sizeof(tmp_c));
    }
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#endif
static void apply_dense_scalar_soa(
    const uint64_t *src_soa, uint64_t *dst_soa, const uint64_t *M, const uint64_t *c
) {
    for (uint32_t r = 0; r < GNO_V79_DIM; ++r) {
        const uint64_t *mrow = M + (size_t)r * GNO_V79_DIM;
        uint64_t *drow = dst_soa + (size_t)r * GNO_V79_BATCH;
        uint64_t bias = c[r];
        for (uint32_t b = 0; b < GNO_V79_BATCH; ++b) {
            uint64_t acc = bias;
            for (uint32_t k = 0; k < GNO_V79_DIM; ++k) {
                acc += mrow[k] * src_soa[(size_t)k * GNO_V79_BATCH + b];
            }
            drow[b] = acc;
        }
    }
}

static void apply_dense_avx512_soa(
    const uint64_t *src_soa, uint64_t *dst_soa, const uint64_t *M, const uint64_t *c, int32_t mutant_id
) {
#if GNO_V79_HAS_AVX512DQ
    for (uint32_t r = 0; r < GNO_V79_DIM; ++r) {
        const uint64_t *mrow = M + (size_t)r * GNO_V79_DIM;
        uint64_t *drow = dst_soa + (size_t)r * GNO_V79_BATCH;
        __m512i vbias = _mm512_set1_epi64((long long)c[r]);
        for (uint32_t b = 0; b < GNO_V79_BATCH; b += 8U) {
            __m512i acc = vbias;
            for (uint32_t k = 0; k < GNO_V79_DIM; ++k) {
                __m512i vm = _mm512_set1_epi64((long long)mrow[k]);
                __m512i vx = _mm512_loadu_si512((const void *)(src_soa + (size_t)k * GNO_V79_BATCH + b));
                acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vm, vx));
            }
            _mm512_storeu_si512((void *)(drow + b), acc);
        }
    }
#else
    apply_dense_scalar_soa(src_soa, dst_soa, M, c);
#endif
    if (mutant_id == GNO_V79_MUTANT_BAD_SIMD_LANE) dst_soa[7] ^= 1ULL;
}

static void apply_csr_avx512_soa(
    const uint64_t *src_soa, uint64_t *dst_soa, const CsrMat32 *csr, const uint64_t *c, int32_t mutant_id
) {
#if GNO_V79_HAS_AVX512DQ
    for (uint32_t r = 0; r < GNO_V79_DIM; ++r) {
        uint32_t s = csr->row_off[r];
        uint32_t e = csr->row_off[r + 1U];
        uint64_t *drow = dst_soa + (size_t)r * GNO_V79_BATCH;
        __m512i vbias = _mm512_set1_epi64((long long)c[r]);
        for (uint32_t b = 0; b < GNO_V79_BATCH; b += 8U) {
            __m512i acc = vbias;
            for (uint32_t p = s; p < e; ++p) {
                __m512i vm = _mm512_set1_epi64((long long)csr->vals[p]);
                __m512i vx = _mm512_loadu_si512((const void *)(src_soa + (size_t)csr->col_idx[p] * GNO_V79_BATCH + b));
                acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vm, vx));
            }
            _mm512_storeu_si512((void *)(drow + b), acc);
        }
    }
#else
    for (uint32_t r = 0; r < GNO_V79_DIM; ++r) {
        uint32_t s = csr->row_off[r];
        uint32_t e = csr->row_off[r + 1U];
        uint64_t *drow = dst_soa + (size_t)r * GNO_V79_BATCH;
        uint64_t bias = c[r];
        for (uint32_t b = 0; b < GNO_V79_BATCH; ++b) {
            uint64_t acc = bias;
            for (uint32_t p = s; p < e; ++p) {
                acc += csr->vals[p] * src_soa[(size_t)csr->col_idx[p] * GNO_V79_BATCH + b];
            }
            drow[b] = acc;
        }
    }
#endif
    if (mutant_id == GNO_V79_MUTANT_BAD_SIMD_LANE) dst_soa[7] ^= 1ULL;
}

static uint64_t hash_soa(const uint64_t *soa) {
    uint64_t h = 0xcbf29ce484222325ULL;
    uint32_t total = GNO_V79_DIM * GNO_V79_BATCH;
    for (uint32_t i = 0; i < total; ++i) h = fnv1a_step(h, soa[i]);
    return h;
}

int gno_v79_run_mat_ckpt(
    const uint64_t *init_soa,
    const uint64_t *mats,
    const uint64_t *biases,
    uint32_t num_steps,
    const uint8_t *fault_mask,
    int32_t mode,
    int32_t mutant_id,
    GnoV79Stats *out_stats
) {
    if (!init_soa || !mats || !biases || !fault_mask || !out_stats || num_steps == 0U || num_steps > GNO_V79_MAX_STEPS) {
        return -1;
    }
    memset(out_stats, 0, sizeof(*out_stats));

    size_t state_bytes = (size_t)GNO_V79_DIM * GNO_V79_BATCH * sizeof(uint64_t);
    uint64_t *buf_a = (uint64_t *)malloc(state_bytes);
    uint64_t *buf_b = (uint64_t *)malloc(state_bytes);
    if (!buf_a || !buf_b) { free(buf_a); free(buf_b); return -2; }

    /* Planning phase: compose / extract CSR / compute fill-in telemetry */
    double p0 = now_us();
    uint32_t nnz_steps_total = 0;
    CsrMat32 step_csrs[GNO_V79_MAX_STEPS];
    for (uint32_t s = 0; s < num_steps; ++s) {
        dense_to_csr(mats + (size_t)s * GNO_V79_DIM * GNO_V79_DIM, &step_csrs[s],
                     (mode == GNO_V79_MODE_SPARSE_STEP) ? mutant_id : GNO_V79_MUTANT_NONE);
        nnz_steps_total += step_csrs[s].nnz;
    }

    uint64_t comp_M[GNO_V79_DIM * GNO_V79_DIM];
    uint64_t comp_c[GNO_V79_DIM];
    CsrMat32 comp_csr;
    memset(&comp_csr, 0, sizeof(comp_csr));
    uint32_t nnz_comp = 0;

    if (mode == GNO_V79_MODE_DENSE_COMPOSE || mode == GNO_V79_MODE_SPARSE_GATE_DELTA) {
        compose_affine_mats(mats, biases, num_steps, comp_M, comp_c, mutant_id);
        dense_to_csr(comp_M, &comp_csr, (mode == GNO_V79_MODE_SPARSE_GATE_DELTA) ? mutant_id : GNO_V79_MUTANT_NONE);
        nnz_comp = comp_csr.nnz;
    }
    double p1 = now_us();

    /* Execution + Checkpoint + Fault Rollback */
    double e0 = now_us();
    memcpy(buf_a, init_soa, state_bytes);
    uint64_t *live = buf_a;
    uint64_t *alt  = buf_b;
    uint64_t ckpt_bytes = 0;
    uint32_t gate_choice = GNO_V79_GATE_DENSE_STEP;
    uint32_t nnz_exec = 0;
    uint32_t faults_rb = 0;

    if (mode == GNO_V79_MODE_DENSE_STEP) {
        /* Full dense checkpoint = copy entire 32 KiB state */
        uint64_t *dense_ckpt = (uint64_t *)malloc(state_bytes);
        if (!dense_ckpt) { free(buf_a); free(buf_b); return -2; }
        memcpy(dense_ckpt, live, state_bytes);
        ckpt_bytes = state_bytes;
        gate_choice = GNO_V79_GATE_DENSE_STEP;
        nnz_exec = num_steps * GNO_V79_DIM * GNO_V79_DIM;

        for (uint32_t s = 0; s < num_steps; ++s) {
            apply_dense_scalar_soa(live, alt, mats + (size_t)s * GNO_V79_DIM * GNO_V79_DIM, biases + (size_t)s * GNO_V79_DIM);
            uint64_t *sw = live; live = alt; alt = sw;
        }
        for (uint32_t b = 0; b < GNO_V79_BATCH; ++b) {
            if (fault_mask[b]) {
                faults_rb++;
                for (uint32_t r = 0; r < GNO_V79_DIM; ++r) {
                    live[(size_t)r * GNO_V79_BATCH + b] = dense_ckpt[(size_t)r * GNO_V79_BATCH + b];
                }
            }
        }
        free(dense_ckpt);
    } else if (mode == GNO_V79_MODE_DENSE_COMPOSE) {
        uint64_t *dense_ckpt = (uint64_t *)malloc(state_bytes);
        if (!dense_ckpt) { free(buf_a); free(buf_b); return -2; }
        memcpy(dense_ckpt, live, state_bytes);
        ckpt_bytes = state_bytes;
        gate_choice = GNO_V79_GATE_DENSE_COMPOSE;
        nnz_exec = GNO_V79_DIM * GNO_V79_DIM;

        apply_dense_avx512_soa(live, alt, comp_M, comp_c, mutant_id);
        uint64_t *sw = live; live = alt; alt = sw;

        for (uint32_t b = 0; b < GNO_V79_BATCH; ++b) {
            if (fault_mask[b]) {
                faults_rb++;
                for (uint32_t r = 0; r < GNO_V79_DIM; ++r) {
                    live[(size_t)r * GNO_V79_BATCH + b] = dense_ckpt[(size_t)r * GNO_V79_BATCH + b];
                }
            }
        }
        free(dense_ckpt);
    } else if (mode == GNO_V79_MODE_SPARSE_STEP) {
        uint64_t *dense_ckpt = (uint64_t *)malloc(state_bytes);
        if (!dense_ckpt) { free(buf_a); free(buf_b); return -2; }
        memcpy(dense_ckpt, live, state_bytes);
        ckpt_bytes = state_bytes;
        gate_choice = GNO_V79_GATE_SPARSE_STEP;
        nnz_exec = nnz_steps_total;

        for (uint32_t s = 0; s < num_steps; ++s) {
            apply_csr_avx512_soa(live, alt, &step_csrs[s], biases + (size_t)s * GNO_V79_DIM, mutant_id);
            uint64_t *sw = live; live = alt; alt = sw;
        }
        for (uint32_t b = 0; b < GNO_V79_BATCH; ++b) {
            if (fault_mask[b]) {
                faults_rb++;
                for (uint32_t r = 0; r < GNO_V79_DIM; ++r) {
                    live[(size_t)r * GNO_V79_BATCH + b] = dense_ckpt[(size_t)r * GNO_V79_BATCH + b];
                }
            }
        }
        free(dense_ckpt);
    } else {
        /* Mode 3: Fill-In-Gated Sparse Execution + Bitmask-Delta Checkpoint & Exact Rollback */
        /* Identify dirty rows (rows whose composed operator is non-identity) */
        uint32_t dirty_row_mask = 0;
        for (uint32_t r = 0; r < GNO_V79_DIM; ++r) {
            uint32_t s = comp_csr.row_off[r], e = comp_csr.row_off[r + 1U];
            int is_id = (comp_c[r] == 0ULL && (e - s) == 1U && comp_csr.col_idx[s] == r && comp_csr.vals[s] == 1ULL);
            if (!is_id) dirty_row_mask |= (1U << r);
        }

        /* Save ONLY dirty rows into compact delta checkpoint */
        uint32_t dirty_rows[GNO_V79_DIM];
        uint32_t n_dirty = 0;
        for (uint32_t r = 0; r < GNO_V79_DIM; ++r) {
            if ((dirty_row_mask >> r) & 1U) dirty_rows[n_dirty++] = r;
        }
        uint64_t *delta_ckpt = (uint64_t *)malloc((size_t)(n_dirty ? n_dirty : 1U) * GNO_V79_BATCH * sizeof(uint64_t));
        if (!delta_ckpt) { free(buf_a); free(buf_b); return -2; }
        for (uint32_t i = 0; i < n_dirty; ++i) {
            memcpy(delta_ckpt + (size_t)i * GNO_V79_BATCH,
                   live + (size_t)dirty_rows[i] * GNO_V79_BATCH,
                   GNO_V79_BATCH * sizeof(uint64_t));
        }
        ckpt_bytes = sizeof(uint32_t) + (size_t)n_dirty * GNO_V79_BATCH * sizeof(uint64_t);

        /* Fill-in gate: choose best among composed-dense, composed-sparse, and factored-sparse */
        if (nnz_comp >= (GNO_V79_DIM * GNO_V79_DIM * 3U) / 4U && nnz_steps_total >= (GNO_V79_DIM * GNO_V79_DIM * 3U) / 4U) {
            gate_choice = GNO_V79_GATE_DENSE_COMPOSE;
            nnz_exec = GNO_V79_DIM * GNO_V79_DIM;
            apply_dense_avx512_soa(live, alt, comp_M, comp_c, mutant_id);
            uint64_t *sw = live; live = alt; alt = sw;
        } else if (nnz_comp <= nnz_steps_total) {
            gate_choice = GNO_V79_GATE_SPARSE_COMPOSE;
            nnz_exec = nnz_comp;
            apply_csr_avx512_soa(live, alt, &comp_csr, comp_c, mutant_id);
            uint64_t *sw = live; live = alt; alt = sw;
        } else {
            /* Composition caused severe fill-in! Execute factored sparse CSR steps instead */
            gate_choice = GNO_V79_GATE_SPARSE_STEP;
            nnz_exec = nnz_steps_total;
            for (uint32_t s = 0; s < num_steps; ++s) {
                apply_csr_avx512_soa(live, alt, &step_csrs[s], biases + (size_t)s * GNO_V79_DIM, mutant_id);
                uint64_t *sw = live; live = alt; alt = sw;
            }
        }

        /* Exact O(n_dirty * faults) delta rollback */
        for (uint32_t b = 0; b < GNO_V79_BATCH; ++b) {
            if (fault_mask[b]) {
                faults_rb++;
                if (mutant_id != GNO_V79_MUTANT_SKIP_DELTA_ROLLBACK) {
                    for (uint32_t i = 0; i < n_dirty; ++i) {
                        live[(size_t)dirty_rows[i] * GNO_V79_BATCH + b] = delta_ckpt[(size_t)i * GNO_V79_BATCH + b];
                    }
                }
            }
        }
        free(delta_ckpt);
    }

    double e1 = now_us();

    out_stats->plan_us = p1 - p0;
    out_stats->exec_us = e1 - e0;
    out_stats->total_us = out_stats->plan_us + out_stats->exec_us;
    out_stats->ckpt_bytes = ckpt_bytes;
    out_stats->nnz_steps_total = nnz_steps_total;
    out_stats->nnz_composed = nnz_comp;
    out_stats->nnz_executed = nnz_exec;
    out_stats->gate_choice = gate_choice;
    out_stats->faults_rolled_back = faults_rb;
    out_stats->used_avx512 = (mode == GNO_V79_MODE_DENSE_STEP) ? 0U : GNO_V79_HAS_AVX512DQ;
    out_stats->state_hash = hash_soa(live);

    free(buf_a);
    free(buf_b);
    return 0;
}
