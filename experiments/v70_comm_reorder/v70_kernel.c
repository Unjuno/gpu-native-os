#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v70.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V70_HAS_AVX512DQ 1
#else
#define GNO_V70_HAS_AVX512DQ 0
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

#if GNO_V70_HAS_AVX512DQ
static inline __m512i mix64_avx512(__m512i z) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xbf58476d1ce4e5b9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94d049bb133111ebULL);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    return _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
}
#endif

static uint32_t compile_naive_collapse(const GnoV70Inst *prog, uint32_t len, GnoV70Inst *out) {
    uint32_t n = 0, i = 0;
    while (i < len) {
        if (prog[i].opcode == GNO_V70_OP_AFFINE) {
            uint8_t d = prog[i].dst;
            uint64_t A = prog[i].a, B = prog[i].b;
            i++;
            while (i < len && prog[i].opcode == GNO_V70_OP_AFFINE && prog[i].dst == d) {
                B = prog[i].a * B + prog[i].b;
                A = prog[i].a * A;
                i++;
            }
            GnoV70Inst inst = {GNO_V70_OP_AFFINE, d, 0, 0, 0, A, B};
            out[n++] = inst;
        } else {
            out[n++] = prog[i++];
        }
    }
    return n;
}

static inline void flush_reg(
    uint8_t r, int *has_pend, uint64_t *pend_A, uint64_t *pend_B, GnoV70Inst *out, uint32_t *out_n
) {
    if (has_pend[r]) {
        GnoV70Inst inst = {GNO_V70_OP_AFFINE, r, 0, 0, 0, pend_A[r], pend_B[r]};
        out[(*out_n)++] = inst;
        has_pend[r] = 0;
        pend_A[r] = 1ULL;
        pend_B[r] = 0ULL;
    }
}

static uint32_t compile_reorder_collapse(
    const GnoV70Inst *prog, uint32_t len, GnoV70Inst *out, int32_t mutant_id
) {
    int has_pend[GNO_V70_NUM_REGS] = {0, 0, 0, 0};
    uint64_t pend_A[GNO_V70_NUM_REGS] = {1ULL, 1ULL, 1ULL, 1ULL};
    uint64_t pend_B[GNO_V70_NUM_REGS] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint32_t n = 0;

    for (uint32_t i = 0; i < len; ++i) {
        GnoV70Inst inst = prog[i];
        uint8_t d = inst.dst & 3U;
        if (inst.opcode == GNO_V70_OP_AFFINE) {
            if (!has_pend[d]) {
                pend_A[d] = inst.a;
                pend_B[d] = inst.b;
                has_pend[d] = 1;
            } else {
                pend_B[d] = inst.a * pend_B[d] + inst.b;
                pend_A[d] = inst.a * pend_A[d];
            }
        } else if (inst.opcode == GNO_V70_OP_MIX64) {
            flush_reg(d, has_pend, pend_A, pend_B, out, &n);
            if (mutant_id == GNO_V70_MUTANT_DROP_MIX64 && i == len - 1) continue;
            out[n++] = inst;
        } else if (inst.opcode == GNO_V70_OP_ADD_REG) {
            uint8_t s = inst.src & 3U;
            flush_reg(d, has_pend, pend_A, pend_B, out, &n);
            if (s != d && mutant_id != GNO_V70_MUTANT_ILLEGAL_RAW_REORDER) {
                flush_reg(s, has_pend, pend_A, pend_B, out, &n);
            }
            out[n++] = inst;
        }
    }
    for (uint8_t r = 0; r < GNO_V70_NUM_REGS; ++r) {
        flush_reg(r, has_pend, pend_A, pend_B, out, &n);
    }
    return n;
}

static void exec_slice_scalar(
    const GnoV70Inst *ir, uint32_t ir_len,
    const uint64_t *src, uint64_t *dst, uint32_t num_lanes, uint32_t start, uint32_t end
) {
    const uint64_t *s0 = src + 0U * num_lanes, *s1 = src + 1U * num_lanes;
    const uint64_t *s2 = src + 2U * num_lanes, *s3 = src + 3U * num_lanes;
    uint64_t *d0 = dst + 0U * num_lanes, *d1 = dst + 1U * num_lanes;
    uint64_t *d2 = dst + 2U * num_lanes, *d3 = dst + 3U * num_lanes;

    for (uint32_t i = start; i < end; ++i) {
        uint64_t R[4] = {s0[i], s1[i], s2[i], s3[i]};
        for (uint32_t k = 0; k < ir_len; ++k) {
            uint8_t op = ir[k].opcode, rd = ir[k].dst;
            if (op == GNO_V70_OP_AFFINE) R[rd] = R[rd] * ir[k].a + ir[k].b;
            else if (op == GNO_V70_OP_MIX64) R[rd] = mix64_scalar(R[rd] ^ ir[k].b);
            else R[rd] = R[rd] + R[ir[k].src];
        }
        d0[i] = R[0]; d1[i] = R[1]; d2[i] = R[2]; d3[i] = R[3];
    }
}

static void exec_slice_simd(
    const GnoV70Inst *ir, uint32_t ir_len,
    const uint64_t *src, uint64_t *dst, uint32_t num_lanes, uint32_t start, uint32_t end, int32_t mutant_id
) {
    uint32_t i = start;
#if GNO_V70_HAS_AVX512DQ
    const uint64_t *s0 = src + 0U * num_lanes, *s1 = src + 1U * num_lanes;
    const uint64_t *s2 = src + 2U * num_lanes, *s3 = src + 3U * num_lanes;
    uint64_t *d0 = dst + 0U * num_lanes, *d1 = dst + 1U * num_lanes;
    uint64_t *d2 = dst + 2U * num_lanes, *d3 = dst + 3U * num_lanes;

    for (; i + 8U <= end; i += 8U) {
        __m512i R[4];
        R[0] = _mm512_loadu_si512((const void *)(s0 + i));
        R[1] = _mm512_loadu_si512((const void *)(s1 + i));
        R[2] = _mm512_loadu_si512((const void *)(s2 + i));
        R[3] = _mm512_loadu_si512((const void *)(s3 + i));
        for (uint32_t k = 0; k < ir_len; ++k) {
            uint8_t op = ir[k].opcode, rd = ir[k].dst;
            if (op == GNO_V70_OP_AFFINE) {
                __m512i va = _mm512_set1_epi64((long long)ir[k].a);
                __m512i vb = _mm512_set1_epi64((long long)ir[k].b);
                R[rd] = _mm512_add_epi64(_mm512_mullo_epi64(R[rd], va), vb);
            } else if (op == GNO_V70_OP_MIX64) {
                __m512i vb = _mm512_set1_epi64((long long)ir[k].b);
                R[rd] = mix64_avx512(_mm512_xor_si512(R[rd], vb));
            } else {
                R[rd] = _mm512_add_epi64(R[rd], R[ir[k].src]);
            }
        }
        _mm512_storeu_si512((void *)(d0 + i), R[0]);
        _mm512_storeu_si512((void *)(d1 + i), R[1]);
        _mm512_storeu_si512((void *)(d2 + i), R[2]);
        _mm512_storeu_si512((void *)(d3 + i), R[3]);
        if (mutant_id == GNO_V70_MUTANT_BAD_SIMD_REG && i == start) d3[i] ^= 1ULL;
    }
#else
    if (mutant_id == GNO_V70_MUTANT_BAD_SIMD_REG && start < end) {
        exec_slice_scalar(ir, ir_len, src, dst, num_lanes, start, end);
        dst[3U * num_lanes + start] ^= 1ULL;
        return;
    }
#endif
    if (i < end) exec_slice_scalar(ir, ir_len, src, dst, num_lanes, i, end);
}

typedef struct {
    const GnoV70Inst *ir;
    uint32_t ir_len;
    const uint64_t *src;
    uint64_t *dst;
    uint32_t num_lanes, start, end;
} ReorderJob;

static pthread_t g_bg_thread;
static int g_bg_init = 0;
static atomic_int g_job_ep = 0;
static atomic_int g_done_ep = 0;
static atomic_int g_stop = 0;
static ReorderJob g_job;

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
        exec_slice_simd(g_job.ir, g_job.ir_len, g_job.src, g_job.dst, g_job.num_lanes, g_job.start, g_job.end, 0);
        atomic_store_explicit(&g_done_ep, seen, memory_order_release);
    }
    return NULL;
}

static void ensure_worker(void) {
    if (!g_bg_init) {
        atomic_store(&g_job_ep, 0); atomic_store(&g_done_ep, 0); atomic_store(&g_stop, 0);
        if (pthread_create(&g_bg_thread, NULL, bg_main, NULL) == 0) {
            g_bg_init = 1;
            atexit(gno_v70_shutdown_pool);
        }
    }
}

void gno_v70_shutdown_pool(void) {
    if (g_bg_init) {
        atomic_store_explicit(&g_stop, 1, memory_order_release);
        int nxt = atomic_load_explicit(&g_job_ep, memory_order_relaxed) + 1;
        atomic_store_explicit(&g_job_ep, nxt, memory_order_release);
        pthread_join(g_bg_thread, NULL);
        g_bg_init = 0;
    }
}

int gno_v70_run_multireg(
    const GnoV70Inst *prog, uint32_t prog_len,
    const uint64_t *init_state, uint64_t *out_state, uint32_t num_lanes,
    int32_t backend, uint64_t tau_work, int32_t mutant_id, GnoV70Stats *out_stats
) {
    if (!prog || !init_state || !out_state || !out_stats || prog_len == 0) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    GnoV70Inst *ir_buf = (GnoV70Inst *)malloc((size_t)(prog_len + 8U) * sizeof(GnoV70Inst));
    if (!ir_buf) return -2;

    if (backend == GNO_V70_BACK_REORDER_SIMD_CTX) ensure_worker();

    double c0 = now_us();
    const GnoV70Inst *exec_ir = prog;
    uint32_t exec_len = prog_len;
    if (backend == GNO_V70_BACK_NAIVE_COLLAPSE_1T) {
        exec_len = compile_naive_collapse(prog, prog_len, ir_buf);
        exec_ir = ir_buf;
    } else if (backend == GNO_V70_BACK_REORDER_COLLAPSE_1T || backend == GNO_V70_BACK_REORDER_SIMD_CTX) {
        exec_len = compile_reorder_collapse(prog, prog_len, ir_buf, mutant_id);
        exec_ir = ir_buf;
    }
    double c1 = now_us();

    uint32_t used_avx = 0, used_2t = 0;
    double e0 = now_us();

    if (backend == GNO_V70_BACK_REORDER_SIMD_CTX) {
        used_avx = GNO_V70_HAS_AVX512DQ;
        uint64_t work = (uint64_t)num_lanes * (uint64_t)exec_len;
        if (work >= tau_work && num_lanes >= 32U && g_bg_init) {
            used_2t = 1;
            uint32_t mid = (num_lanes / 2U) & ~7U;
            g_job.ir = exec_ir; g_job.ir_len = exec_len;
            g_job.src = init_state; g_job.dst = out_state;
            g_job.num_lanes = num_lanes; g_job.start = mid; g_job.end = num_lanes;
            int nxt = atomic_load_explicit(&g_job_ep, memory_order_relaxed) + 1;
            atomic_store_explicit(&g_job_ep, nxt, memory_order_release);

            exec_slice_simd(exec_ir, exec_len, init_state, out_state, num_lanes, 0, mid, mutant_id);

            while (atomic_load_explicit(&g_done_ep, memory_order_acquire) < nxt) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
        } else {
            exec_slice_simd(exec_ir, exec_len, init_state, out_state, num_lanes, 0, num_lanes, mutant_id);
        }
    } else {
        exec_slice_scalar(exec_ir, exec_len, init_state, out_state, num_lanes, 0, num_lanes);
    }

    double e1 = now_us();
    out_stats->compile_us = c1 - c0;
    out_stats->exec_us = e1 - e0;
    out_stats->total_us = out_stats->compile_us + out_stats->exec_us;
    out_stats->orig_insts = prog_len;
    out_stats->collapsed_insts = exec_len;
    out_stats->used_avx512 = used_avx;
    out_stats->used_2t = used_2t;
    out_stats->state_hash = fnv1a_hash64(out_state, num_lanes * GNO_V70_NUM_REGS);

    free(ir_buf);
    return 0;
}
