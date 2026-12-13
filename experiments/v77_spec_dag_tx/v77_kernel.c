#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v77.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V77_HAS_AVX512DQ 1
#else
#define GNO_V77_HAS_AVX512DQ 0
#endif

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t fnv1a_step(uint64_t h, uint64_t v) {
    return (h ^ v) * 0x100000001b3ULL;
}

static inline uint64_t mix64_scalar(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#if GNO_V77_HAS_AVX512DQ
static inline __m512i mix64_avx512(__m512i z) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xbf58476d1ce4e5b9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94d049bb133111ebULL);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    return _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
}
#endif

#define GNO_V77_TX_ROUNDS 8U

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#endif
static void exec_tx_scalar(const uint64_t *pa, const uint64_t *pb, uint64_t *dst, const GnoV77Tx *tx) {
    if (tx->opcode == GNO_V77_OP_AFFINE_ADD) {
        uint64_t a = tx->a, b = tx->b;
        for (uint32_t w = 0; w < GNO_V77_PAGE_WORDS; ++w) {
            uint64_t x = pa[w] ^ pb[w];
            for (uint32_t r = 0; r < GNO_V77_TX_ROUNDS; ++r) {
                x = x * a + pb[w] + b;
            }
            dst[w] = x;
        }
    } else {
        uint64_t b = tx->b;
        for (uint32_t w = 0; w < GNO_V77_PAGE_WORDS; ++w) {
            uint64_t x = pa[w] ^ pb[w];
            for (uint32_t r = 0; r < GNO_V77_TX_ROUNDS; ++r) {
                x = mix64_scalar(x ^ b);
            }
            dst[w] = x;
        }
    }
}

static inline void exec_tx_simd(const uint64_t *pa, const uint64_t *pb, uint64_t *dst, const GnoV77Tx *tx, int32_t mutant_id) {
#if GNO_V77_HAS_AVX512DQ
    if (tx->opcode == GNO_V77_OP_AFFINE_ADD) {
        __m512i va = _mm512_set1_epi64((long long)tx->a);
        __m512i vb = _mm512_set1_epi64((long long)tx->b);
        for (uint32_t w = 0; w < GNO_V77_PAGE_WORDS; w += 8U) {
            __m512i xa = _mm512_loadu_si512((const void *)(pa + w));
            __m512i xb = _mm512_loadu_si512((const void *)(pb + w));
            __m512i x = _mm512_xor_si512(xa, xb);
            for (uint32_t r = 0; r < GNO_V77_TX_ROUNDS; ++r) {
                x = _mm512_add_epi64(_mm512_add_epi64(_mm512_mullo_epi64(x, va), xb), vb);
            }
            _mm512_storeu_si512((void *)(dst + w), x);
        }
    } else {
        __m512i vb = _mm512_set1_epi64((long long)tx->b);
        for (uint32_t w = 0; w < GNO_V77_PAGE_WORDS; w += 8U) {
            __m512i xa = _mm512_loadu_si512((const void *)(pa + w));
            __m512i xb = _mm512_loadu_si512((const void *)(pb + w));
            __m512i x = _mm512_xor_si512(xa, xb);
            for (uint32_t r = 0; r < GNO_V77_TX_ROUNDS; ++r) {
                x = mix64_avx512(_mm512_xor_si512(x, vb));
            }
            _mm512_storeu_si512((void *)(dst + w), x);
        }
    }
#else
    exec_tx_scalar(pa, pb, dst, tx);
#endif
    if (mutant_id == GNO_V77_MUTANT_BAD_SIMD_LANE) {
        dst[7] ^= 1ULL;
    }
}

static uint64_t hash_mem(const uint64_t *mem) {
    uint64_t h = 0xcbf29ce484222325ULL;
    uint32_t total = GNO_V77_NUM_PAGES * GNO_V77_PAGE_WORDS;
    for (uint32_t i = 0; i < total; ++i) h = fnv1a_step(h, mem[i]);
    return h;
}

int gno_v77_run_dag_tx(
    const uint64_t *init_mem,
    const GnoV77Tx *txs,
    uint32_t num_tx,
    int32_t mode,
    double conflict_gate_thresh,
    int32_t mutant_id,
    GnoV77Stats *out_stats
) {
    if (!init_mem || !txs || !out_stats || num_tx == 0U || num_tx > GNO_V77_MAX_TX) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    size_t mem_bytes = (size_t)GNO_V77_NUM_PAGES * GNO_V77_PAGE_WORDS * sizeof(uint64_t);
    uint64_t *mem = (uint64_t *)malloc(mem_bytes);
    if (!mem) return -2;
    memcpy(mem, init_mem, mem_bytes);

    /* O(N) conflict-density telemetry scan */
    double p0 = now_us();
    uint32_t last_writer[GNO_V77_NUM_PAGES];
    for (uint32_t p = 0; p < GNO_V77_NUM_PAGES; ++p) last_writer[p] = 0xFFFFFFFFU;
    uint32_t conflict_txs = 0;
    for (uint32_t i = 0; i < num_tx; ++i) {
        uint16_t sa = txs[i].src_a & 255U;
        uint16_t sb = txs[i].src_b & 255U;
        uint16_t d  = txs[i].dst   & 255U;
        if (last_writer[sa] != 0xFFFFFFFFU || last_writer[sb] != 0xFFFFFFFFU || last_writer[d] != 0xFFFFFFFFU) {
            conflict_txs++;
        }
        last_writer[d] = i;
    }
    double conflict_pct = 100.0 * (double)conflict_txs / (double)num_tx;

    int32_t eff_mode = mode;
    if (mode == GNO_V77_MODE_AUTO_SPEC_GATE) {
        eff_mode = (conflict_pct < conflict_gate_thresh)
            ? GNO_V77_MODE_SPEC_SELECTIVE
            : GNO_V77_MODE_DAG_WAVEFRONT;
    }
    double p1 = now_us();

    uint32_t reexec = 0;
    uint32_t num_waves = 1;
    double e0 = now_us();

    if (eff_mode == GNO_V77_MODE_SEQ_REF) {
        uint64_t tmp[GNO_V77_PAGE_WORDS];
        for (uint32_t i = 0; i < num_tx; ++i) {
            const uint64_t *pa = mem + (size_t)(txs[i].src_a & 255U) * GNO_V77_PAGE_WORDS;
            const uint64_t *pb = mem + (size_t)(txs[i].src_b & 255U) * GNO_V77_PAGE_WORDS;
            exec_tx_scalar(pa, pb, tmp, &txs[i]);
            memcpy(mem + (size_t)(txs[i].dst & 255U) * GNO_V77_PAGE_WORDS, tmp, sizeof(tmp));
        }
        num_waves = num_tx;
    } else if (eff_mode == GNO_V77_MODE_SPEC_COARSE_ABORT) {
        /* Speculative batch over init_mem snapshot; any RAW/WAW aborts full batch -> scalar fallback */
        uint64_t *spec_out = (uint64_t *)malloc((size_t)num_tx * GNO_V77_PAGE_WORDS * sizeof(uint64_t));
        if (!spec_out) { free(mem); return -2; }

        for (uint32_t i = 0; i < num_tx; ++i) {
            const uint64_t *pa = init_mem + (size_t)(txs[i].src_a & 255U) * GNO_V77_PAGE_WORDS;
            const uint64_t *pb = init_mem + (size_t)(txs[i].src_b & 255U) * GNO_V77_PAGE_WORDS;
            exec_tx_simd(pa, pb, spec_out + (size_t)i * GNO_V77_PAGE_WORDS, &txs[i], mutant_id);
        }

        if (conflict_txs > 0U && mutant_id != GNO_V77_MUTANT_SKIP_RAW_CHECK) {
            /* Coarse abort: discard entire speculative batch and re-execute all N sequentially */
            reexec = num_tx;
            uint64_t tmp[GNO_V77_PAGE_WORDS];
            for (uint32_t i = 0; i < num_tx; ++i) {
                const uint64_t *pa = mem + (size_t)(txs[i].src_a & 255U) * GNO_V77_PAGE_WORDS;
                const uint64_t *pb = mem + (size_t)(txs[i].src_b & 255U) * GNO_V77_PAGE_WORDS;
                exec_tx_simd(pa, pb, tmp, &txs[i], mutant_id);
                memcpy(mem + (size_t)(txs[i].dst & 255U) * GNO_V77_PAGE_WORDS, tmp, sizeof(tmp));
            }
        } else {
            for (uint32_t i = 0; i < num_tx; ++i) {
                memcpy(mem + (size_t)(txs[i].dst & 255U) * GNO_V77_PAGE_WORDS,
                       spec_out + (size_t)i * GNO_V77_PAGE_WORDS,
                       GNO_V77_PAGE_WORDS * sizeof(uint64_t));
            }
        }
        free(spec_out);
    } else if (eff_mode == GNO_V77_MODE_SPEC_SELECTIVE) {
        /* Phase 1: Speculatively execute all N TXs in parallel over tick-start snapshot */
        uint64_t *spec_out = (uint64_t *)malloc((size_t)num_tx * GNO_V77_PAGE_WORDS * sizeof(uint64_t));
        if (!spec_out) { free(mem); return -2; }

        for (uint32_t i = 0; i < num_tx; ++i) {
            const uint64_t *pa = init_mem + (size_t)(txs[i].src_a & 255U) * GNO_V77_PAGE_WORDS;
            const uint64_t *pb = init_mem + (size_t)(txs[i].src_b & 255U) * GNO_V77_PAGE_WORDS;
            exec_tx_simd(pa, pb, spec_out + (size_t)i * GNO_V77_PAGE_WORDS, &txs[i], mutant_id);
        }

        /* Phase 2: Deterministic OCC validation & selective transitive re-execution */
        uint32_t ver[GNO_V77_NUM_PAGES];
        memset(ver, 0, sizeof(ver));
        uint64_t tmp[GNO_V77_PAGE_WORDS];

        for (uint32_t i = 0; i < num_tx; ++i) {
            uint16_t sa = txs[i].src_a & 255U;
            uint16_t sb = txs[i].src_b & 255U;
            uint16_t d  = txs[i].dst   & 255U;

            int raw_conflict = (ver[sa] > 0U || ver[sb] > 0U);
            if (mutant_id == GNO_V77_MUTANT_SKIP_RAW_CHECK) raw_conflict = 0;

            if (raw_conflict) {
                /* Selectively discard stale speculative output and re-execute against committed mem */
                reexec++;
                exec_tx_simd(mem + (size_t)sa * GNO_V77_PAGE_WORDS,
                             mem + (size_t)sb * GNO_V77_PAGE_WORDS,
                             tmp, &txs[i], mutant_id);
                memcpy(mem + (size_t)d * GNO_V77_PAGE_WORDS, tmp, sizeof(tmp));
            } else {
                if (mutant_id == GNO_V77_MUTANT_SKIP_WAW_ORDER && ver[d] > 0U) {
                    /* Buggy mutant: skips commit on WAW */
                } else {
                    memcpy(mem + (size_t)d * GNO_V77_PAGE_WORDS,
                           spec_out + (size_t)i * GNO_V77_PAGE_WORDS,
                           GNO_V77_PAGE_WORDS * sizeof(uint64_t));
                }
            }
            ver[d]++;
        }
        free(spec_out);
    } else {
        /* Mode 3: Static O(N) Wavefront Topological DAG Coloring (0% recomputation!) */
        uint32_t page_ready_wave[GNO_V77_NUM_PAGES];
        uint32_t page_read_wave[GNO_V77_NUM_PAGES];
        memset(page_ready_wave, 0, sizeof(page_ready_wave));
        memset(page_read_wave, 0, sizeof(page_read_wave));

        uint32_t tx_wave[GNO_V77_MAX_TX];
        uint32_t max_wave = 0;
        for (uint32_t i = 0; i < num_tx; ++i) {
            uint16_t sa = txs[i].src_a & 255U;
            uint16_t sb = txs[i].src_b & 255U;
            uint16_t d  = txs[i].dst   & 255U;
            /* Respect RAW (read after write), WAW (write after write), and WAR (write after read) */
            uint32_t w = page_ready_wave[sa];
            if (page_ready_wave[sb] > w) w = page_ready_wave[sb];
            if (page_ready_wave[d] > w)  w = page_ready_wave[d];
            if (page_read_wave[d] > w)   w = page_read_wave[d];
            if (mutant_id == GNO_V77_MUTANT_BAD_WAVE_LEVEL) w = 0U;

            tx_wave[i] = w;
            if (w > max_wave) max_wave = w;
            if (w + 1U > page_read_wave[sa]) page_read_wave[sa] = w + 1U;
            if (w + 1U > page_read_wave[sb]) page_read_wave[sb] = w + 1U;
            page_ready_wave[d] = w + 1U;
        }
        num_waves = max_wave + 1U;

        /* Execute wavefront by wavefront (all TXs in wave w are guaranteed conflict-free) */
        uint64_t *wave_buf = (uint64_t *)malloc((size_t)num_tx * GNO_V77_PAGE_WORDS * sizeof(uint64_t));
        if (!wave_buf) { free(mem); return -2; }

        for (uint32_t w = 0; w < num_waves; ++w) {
            for (uint32_t i = 0; i < num_tx; ++i) {
                if (tx_wave[i] != w) continue;
                const uint64_t *pa = mem + (size_t)(txs[i].src_a & 255U) * GNO_V77_PAGE_WORDS;
                const uint64_t *pb = mem + (size_t)(txs[i].src_b & 255U) * GNO_V77_PAGE_WORDS;
                exec_tx_simd(pa, pb, wave_buf + (size_t)i * GNO_V77_PAGE_WORDS, &txs[i], mutant_id);
            }
            for (uint32_t i = 0; i < num_tx; ++i) {
                if (tx_wave[i] != w) continue;
                memcpy(mem + (size_t)(txs[i].dst & 255U) * GNO_V77_PAGE_WORDS,
                       wave_buf + (size_t)i * GNO_V77_PAGE_WORDS,
                       GNO_V77_PAGE_WORDS * sizeof(uint64_t));
            }
        }
        free(wave_buf);
    }

    double e1 = now_us();

    out_stats->plan_us = p1 - p0;
    out_stats->exec_us = e1 - e0;
    out_stats->total_us = out_stats->plan_us + out_stats->exec_us;
    out_stats->conflict_density_pct = conflict_pct;
    out_stats->recomputation_rate_pct = 100.0 * (double)reexec / (double)num_tx;
    out_stats->total_tx = num_tx;
    out_stats->reexecuted_tx = reexec;
    out_stats->num_wavefronts = num_waves;
    out_stats->selected_mode = (uint32_t)eff_mode;
    out_stats->used_avx512 = (eff_mode == GNO_V77_MODE_SEQ_REF) ? 0U : GNO_V77_HAS_AVX512DQ;
    out_stats->state_hash = hash_mem(mem);

    free(mem);
    return 0;
}
