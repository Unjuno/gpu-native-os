#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v69.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V69_HAS_AVX512DQ 1
#else
#define GNO_V69_HAS_AVX512DQ 0
#endif

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint64_t fnv1a_hash64(const uint64_t *buf, uint32_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < n; ++i) {
        h ^= buf[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static inline uint64_t mix64_scalar(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#if GNO_V69_HAS_AVX512DQ
static inline __m512i mix64_avx512(__m512i z) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xbf58476d1ce4e5b9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94d049bb133111ebULL);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    return _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
}
#endif

static uint32_t collapse_affine_segments(
    const GnoV69Inst *prog, uint32_t prog_len, GnoV69Inst *out_ir, int32_t mutant_id
) {
    uint32_t out_n = 0, i = 0;
    while (i < prog_len) {
        if (prog[i].opcode == GNO_V69_OP_AFFINE) {
            uint64_t A = prog[i].a, B = prog[i].b;
            i++;
            while (i < prog_len) {
                if (prog[i].opcode == GNO_V69_OP_AFFINE) {
                    uint64_t a2 = prog[i].a, b2 = prog[i].b;
                    if (mutant_id == GNO_V69_MUTANT_BAD_SEG_COMPOSE) {
                        B = A * b2 + B;
                        A = a2 * A;
                    } else {
                        B = a2 * B + b2;
                        A = a2 * A;
                    }
                    i++;
                } else if (mutant_id == GNO_V69_MUTANT_FUSE_ACROSS_NL) {
                    i++;
                } else {
                    break;
                }
            }
            out_ir[out_n].opcode = GNO_V69_OP_AFFINE;
            out_ir[out_n].pad = 0;
            out_ir[out_n].a = A;
            out_ir[out_n].b = B;
            out_n++;
        } else {
            out_ir[out_n++] = prog[i++];
        }
    }
    return out_n;
}

static void exec_slice_scalar(
    const GnoV69Inst *ir, uint32_t ir_len,
    const uint64_t *src, uint64_t *dst, uint32_t start, uint32_t end
) {
    for (uint32_t idx = start; idx < end; ++idx) {
        uint64_t x = src[idx];
        for (uint32_t k = 0; k < ir_len; ++k) {
            if (ir[k].opcode == GNO_V69_OP_AFFINE) x = x * ir[k].a + ir[k].b;
            else x = mix64_scalar(x ^ ir[k].b);
        }
        dst[idx] = x;
    }
}

static void exec_slice_simd(
    const GnoV69Inst *ir, uint32_t ir_len,
    const uint64_t *src, uint64_t *dst, uint32_t start, uint32_t end, int32_t mutant_id
) {
    uint32_t idx = start;
#if GNO_V69_HAS_AVX512DQ
    for (; idx + 8U <= end; idx += 8U) {
        __m512i x = _mm512_loadu_si512((const void *)(src + idx));
        for (uint32_t k = 0; k < ir_len; ++k) {
            if (ir[k].opcode == GNO_V69_OP_AFFINE) {
                __m512i va = _mm512_set1_epi64((long long)ir[k].a);
                __m512i vb = _mm512_set1_epi64((long long)ir[k].b);
                x = _mm512_add_epi64(_mm512_mullo_epi64(x, va), vb);
            } else {
                __m512i vb = _mm512_set1_epi64((long long)ir[k].b);
                x = mix64_avx512(_mm512_xor_si512(x, vb));
            }
        }
        _mm512_storeu_si512((void *)(dst + idx), x);
        if (mutant_id == GNO_V69_MUTANT_BAD_SIMD_LANE && idx == start) {
            dst[idx + 7U] ^= 1ULL;
        }
    }
#else
    if (mutant_id == GNO_V69_MUTANT_BAD_SIMD_LANE && start < end) {
        exec_slice_scalar(ir, ir_len, src, dst, start, end);
        dst[start] ^= 1ULL;
        return;
    }
#endif
    if (idx < end) exec_slice_scalar(ir, ir_len, src, dst, idx, end);
}

typedef struct {
    const GnoV69Inst *ir;
    uint32_t ir_len;
    const uint64_t *src;
    uint64_t *dst;
    uint32_t start, end;
    int32_t mutant_id;
} SegJob;

static pthread_t g_bg_thread;
static int g_bg_init = 0;
static atomic_int g_job_ep = 0;
static atomic_int g_done_ep = 0;
static atomic_int g_stop = 0;
static SegJob g_job;

static void *bg_main(void *arg) {
    (void)arg;
    int seen = 0;
    for (;;) {
        int cur = atomic_load_explicit(&g_job_ep, memory_order_acquire);
        if (cur == seen) {
            if (atomic_load_explicit(&g_stop, memory_order_acquire)) break;
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
            continue;
        }
        seen = cur;
        if (atomic_load_explicit(&g_stop, memory_order_acquire)) {
            atomic_store_explicit(&g_done_ep, seen, memory_order_release);
            break;
        }
        exec_slice_simd(g_job.ir, g_job.ir_len, g_job.src, g_job.dst, g_job.start, g_job.end, g_job.mutant_id);
        atomic_store_explicit(&g_done_ep, seen, memory_order_release);
    }
    return NULL;
}

static void ensure_worker(void) {
    if (!g_bg_init) {
        atomic_store(&g_job_ep, 0);
        atomic_store(&g_done_ep, 0);
        atomic_store(&g_stop, 0);
        if (pthread_create(&g_bg_thread, NULL, bg_main, NULL) == 0) {
            g_bg_init = 1;
            atexit(gno_v69_shutdown_pool);
        }
    }
}

void gno_v69_shutdown_pool(void) {
    if (g_bg_init) {
        atomic_store_explicit(&g_stop, 1, memory_order_release);
        int nxt = atomic_load_explicit(&g_job_ep, memory_order_relaxed) + 1;
        atomic_store_explicit(&g_job_ep, nxt, memory_order_release);
        pthread_join(g_bg_thread, NULL);
        g_bg_init = 0;
    }
}

int gno_v69_run_program(
    const GnoV69Inst *prog, uint32_t prog_len,
    const uint64_t *init_state, uint64_t *out_state, uint32_t num_words,
    int32_t backend, uint64_t tau_work, int32_t mutant_id, GnoV69Stats *out_stats
) {
    if (!prog || !init_state || !out_state || !out_stats || prog_len == 0) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    GnoV69Inst *ir_buf = (GnoV69Inst *)malloc((size_t)prog_len * sizeof(GnoV69Inst));
    if (!ir_buf) return -2;

    if (backend == GNO_V69_BACK_COLLAPSE_SIMD) ensure_worker();

    double c0 = now_us();
    const GnoV69Inst *exec_ir = prog;
    uint32_t exec_len = prog_len;
    if (backend == GNO_V69_BACK_COLLAPSE_1T || backend == GNO_V69_BACK_COLLAPSE_SIMD) {
        exec_len = collapse_affine_segments(prog, prog_len, ir_buf, mutant_id);
        exec_ir = ir_buf;
    }
    double c1 = now_us();

    uint32_t used_2t = 0, used_avx = 0;
    double e0 = now_us();

    if (backend == GNO_V69_BACK_SCALAR_REF || backend == GNO_V69_BACK_COLLAPSE_1T) {
        exec_slice_scalar(exec_ir, exec_len, init_state, out_state, 0, num_words);
    } else if (backend == GNO_V69_BACK_SIMD_ONLY) {
        used_avx = GNO_V69_HAS_AVX512DQ;
        exec_slice_simd(exec_ir, exec_len, init_state, out_state, 0, num_words, mutant_id);
    } else if (backend == GNO_V69_BACK_COLLAPSE_SIMD) {
        used_avx = GNO_V69_HAS_AVX512DQ;
        uint64_t eff_work = (uint64_t)num_words * (uint64_t)exec_len;
        if (eff_work >= tau_work && num_words >= 32U && g_bg_init) {
            used_2t = 1;
            uint32_t mid = (num_words / 2U) & ~7U;
            g_job.ir = exec_ir; g_job.ir_len = exec_len;
            g_job.src = init_state; g_job.dst = out_state;
            g_job.start = mid; g_job.end = num_words; g_job.mutant_id = 0;
            int nxt = atomic_load_explicit(&g_job_ep, memory_order_relaxed) + 1;
            atomic_store_explicit(&g_job_ep, nxt, memory_order_release);
            exec_slice_simd(exec_ir, exec_len, init_state, out_state, 0, mid, mutant_id);
            while (atomic_load_explicit(&g_done_ep, memory_order_acquire) < nxt) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
        } else {
            exec_slice_simd(exec_ir, exec_len, init_state, out_state, 0, num_words, mutant_id);
        }
    } else {
        free(ir_buf);
        return -3;
    }

    double e1 = now_us();
    out_stats->compile_us = c1 - c0;
    out_stats->exec_us = e1 - e0;
    out_stats->total_us = out_stats->compile_us + out_stats->exec_us;
    out_stats->orig_insts = prog_len;
    out_stats->collapsed_insts = exec_len;
    out_stats->used_avx512 = used_avx;
    out_stats->used_2t = used_2t;
    out_stats->state_hash = fnv1a_hash64(out_state, num_words);

    free(ir_buf);
    return 0;
}
