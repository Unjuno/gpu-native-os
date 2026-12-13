#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v71.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V71_HAS_AVX512DQ 1
#else
#define GNO_V71_HAS_AVX512DQ 0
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

#if GNO_V71_HAS_AVX512DQ
static inline __m512i mix64_avx512(__m512i z) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xbf58476d1ce4e5b9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94d049bb133111ebULL);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    return _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
}
#endif

static uint32_t compile_per_asid_collapse(const GnoV71Inst *prog, uint32_t len, GnoV71Inst *out) {
    int has_pend[GNO_V71_NUM_ASIDS] = {0, 0, 0, 0};
    uint64_t pA[GNO_V71_NUM_ASIDS] = {1ULL, 1ULL, 1ULL, 1ULL};
    uint64_t pB[GNO_V71_NUM_ASIDS] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint32_t n = 0;
    for (uint32_t i = 0; i < len; ++i) {
        GnoV71Inst inst = prog[i];
        uint8_t a = inst.asid & 3U;
        if (inst.opcode == GNO_V71_OP_AFFINE) {
            if (!has_pend[a]) { pA[a] = inst.a; pB[a] = inst.b; has_pend[a] = 1; }
            else { pB[a] = inst.a * pB[a] + inst.b; pA[a] = inst.a * pA[a]; }
        } else {
            if (has_pend[a]) {
                GnoV71Inst f = {GNO_V71_OP_AFFINE, a, 0, 0, pA[a], pB[a]};
                out[n++] = f;
                has_pend[a] = 0; pA[a] = 1ULL; pB[a] = 0ULL;
            }
            out[n++] = inst;
        }
    }
    for (uint8_t a = 0; a < GNO_V71_NUM_ASIDS; ++a) {
        if (has_pend[a]) {
            GnoV71Inst f = {GNO_V71_OP_AFFINE, a, 0, 0, pA[a], pB[a]};
            out[n++] = f;
        }
    }
    return n;
}

static inline size_t w_varint(uint8_t *dst, uint64_t v) {
    size_t n = 0;
    while (v >= 0x80ULL) { dst[n++] = (uint8_t)((v & 0x7FULL) | 0x80ULL); v >>= 7; }
    dst[n++] = (uint8_t)(v & 0x7FULL);
    return n;
}

static inline int r_varint(const uint8_t *src, size_t len, size_t *pos, uint64_t *out) {
    uint64_t v = 0; unsigned sh = 0;
    while (*pos < len && sh < 64) {
        uint8_t b = src[(*pos)++];
        v |= ((uint64_t)(b & 0x7FU)) << sh;
        if ((b & 0x80U) == 0) { *out = v; return 1; }
        sh += 7;
    }
    return 0;
}

static uint32_t enc_raw(const uint64_t *curr, uint32_t n, uint8_t *buf) {
    uint32_t magic = 0x474E3731U;
    memcpy(buf + 0, &magic, 4);
    buf[4] = 0; buf[5] = 0; buf[6] = 0; buf[7] = 0;
    memcpy(buf + 8, &n, 4);
    memcpy(buf + 12, curr, (size_t)n * 8U);
    return 12U + n * 8U;
}

static uint32_t enc_rle_zero(const uint64_t *prev, const uint64_t *curr, uint32_t n, uint8_t *buf) {
    uint32_t magic = 0x474E3731U;
    memcpy(buf + 0, &magic, 4);
    buf[4] = 2; buf[5] = 0; buf[6] = 0; buf[7] = 0;
    memcpy(buf + 8, &n, 4);
    size_t pos = 12;
    uint32_t i = 0;
    while (i < n) {
        uint32_t cr = 0;
        while (i < n && curr[i] == prev[i]) { cr++; i++; }
        uint32_t ds = i, dr = 0;
        while (i < n && curr[i] != prev[i]) { dr++; i++; }
        pos += w_varint(buf + pos, cr);
        pos += w_varint(buf + pos, dr);
        if (dr > 0) {
            memcpy(buf + pos, curr + ds, (size_t)dr * 8U);
            pos += (size_t)dr * 8U;
        }
    }
    return (uint32_t)pos;
}

static int dec_ckpt(const uint64_t *prev, const uint8_t *buf, uint32_t len, uint64_t *out, uint32_t n, int32_t mutant_id) {
    if (len < 12) return 0;
    uint32_t magic = 0, nw = 0;
    memcpy(&magic, buf + 0, 4);
    memcpy(&nw, buf + 8, 4);
    if (magic != 0x474E3731U || nw != n) return 0;
    uint8_t mode = buf[4];
    if (mode == 0) {
        if (len != 12U + n * 8U) return 0;
        memcpy(out, buf + 12, (size_t)n * 8U);
    } else if (mode == 2) {
        memcpy(out, prev, (size_t)n * 8U);
        size_t pos = 12; uint32_t cur = 0;
        while (pos < len) {
            uint64_t cr = 0, dr = 0;
            if (!r_varint(buf, len, &pos, &cr)) return 0;
            if (!r_varint(buf, len, &pos, &dr)) return 0;
            if ((uint64_t)cur + cr + dr > n) return 0;
            cur += (uint32_t)cr;
            size_t bytes = (size_t)dr * 8U;
            if (pos + bytes > len) return 0;
            if (dr > 0) { memcpy(out + cur, buf + pos, bytes); pos += bytes; cur += (uint32_t)dr; }
        }
        if (cur != n || pos != len) return 0;
    } else {
        return 0;
    }
    if (mutant_id == GNO_V71_MUTANT_BAD_CKPT_RESTORE && n > 0) out[0] ^= 1ULL;
    return 1;
}

static void exec_tick_asids(
    const GnoV71Inst *ir, uint32_t ir_len,
    uint64_t *state, const uint64_t *committed_prev,
    uint32_t words_per_asid, uint32_t active_per_asid,
    int32_t fault_asid, int use_simd, int32_t mutant_id, uint32_t *faults_trapped
) {
    for (uint32_t k = 0; k < ir_len; ++k) {
        uint8_t a = ir[k].asid;
        uint64_t *base = state + (size_t)a * words_per_asid;
        uint32_t n = active_per_asid, i = 0;
#if GNO_V71_HAS_AVX512DQ
        if (use_simd) {
            if (ir[k].opcode == GNO_V71_OP_AFFINE) {
                __m512i va = _mm512_set1_epi64((long long)ir[k].a);
                __m512i vb = _mm512_set1_epi64((long long)ir[k].b);
                for (; i + 8U <= n; i += 8U) {
                    __m512i x = _mm512_loadu_si512((const void *)(base + i));
                    x = _mm512_add_epi64(_mm512_mullo_epi64(x, va), vb);
                    _mm512_storeu_si512((void *)(base + i), x);
                }
            } else {
                __m512i vb = _mm512_set1_epi64((long long)ir[k].b);
                for (; i + 8U <= n; i += 8U) {
                    __m512i x = _mm512_loadu_si512((const void *)(base + i));
                    x = mix64_avx512(_mm512_xor_si512(x, vb));
                    _mm512_storeu_si512((void *)(base + i), x);
                }
            }
        }
#else
        (void)use_simd;
#endif
        for (; i < n; ++i) {
            if (ir[k].opcode == GNO_V71_OP_AFFINE) base[i] = base[i] * ir[k].a + ir[k].b;
            else base[i] = mix64_scalar(base[i] ^ ir[k].b);
        }
    }
    if (fault_asid >= 0 && fault_asid < GNO_V71_NUM_ASIDS) {
        (*faults_trapped)++;
        if (mutant_id == GNO_V71_MUTANT_LEAK_TO_SIBLING) {
            uint8_t sib = (uint8_t)((fault_asid + 1) & 3U);
            state[(size_t)sib * words_per_asid] ^= 0xCAFEBABEULL;
        }
        if (mutant_id != GNO_V71_MUTANT_SKIP_ROLLBACK) {
            size_t off = (size_t)fault_asid * words_per_asid;
            memcpy(state + off, committed_prev + off, (size_t)words_per_asid * sizeof(uint64_t));
        }
    }
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_go, cv_done;
    int             has_job, stop;
    const GnoV71Inst *ir;
    uint32_t ir_len, wpa, apa;
    uint64_t *state;
    const uint64_t *prev;
    int32_t fault_asid, mutant_id;
    uint32_t *faults_trapped;
} HostDispatchCtx;

static void *host_dispatch_worker(void *arg) {
    HostDispatchCtx *ctx = (HostDispatchCtx *)arg;
    pthread_mutex_lock(&ctx->mu);
    for (;;) {
        while (!ctx->has_job && !ctx->stop) pthread_cond_wait(&ctx->cv_go, &ctx->mu);
        if (ctx->stop) break;
        exec_tick_asids(ctx->ir, ctx->ir_len, ctx->state, ctx->prev, ctx->wpa, ctx->apa, ctx->fault_asid, 0, ctx->mutant_id, ctx->faults_trapped);
        ctx->has_job = 0;
        pthread_cond_signal(&ctx->cv_done);
    }
    pthread_mutex_unlock(&ctx->mu);
    return NULL;
}

int gno_v71_run_os_lifecycle(
    const GnoV71OsDesc *desc, const GnoV71Inst *tick_prog, uint32_t prog_len,
    const uint64_t *init_state, uint64_t *out_state,
    int32_t arch_mode, int32_t mutant_id, GnoV71Stats *out_stats
) {
    if (!desc || !tick_prog || !init_state || !out_state || !out_stats || prog_len == 0) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    uint32_t total_words = GNO_V71_NUM_ASIDS * desc->words_per_asid;
    GnoV71Inst *ir_buf = (GnoV71Inst *)malloc((size_t)(prog_len + 8U) * sizeof(GnoV71Inst));
    uint64_t *prev_state = (uint64_t *)malloc((size_t)total_words * sizeof(uint64_t));
    uint64_t *decoded = (uint64_t *)malloc((size_t)total_words * sizeof(uint64_t));
    uint8_t *ckpt_a = (uint8_t *)malloc(32U + (size_t)total_words * 16U);
    uint8_t *ckpt_b = (uint8_t *)malloc(32U + (size_t)total_words * 16U);
    if (!ir_buf || !prev_state || !decoded || !ckpt_a || !ckpt_b) {
        free(ir_buf); free(prev_state); free(decoded); free(ckpt_a); free(ckpt_b);
        return -2;
    }

    memcpy(out_state, init_state, (size_t)total_words * sizeof(uint64_t));

    double c0 = now_us();
    const GnoV71Inst *exec_ir = tick_prog;
    uint32_t exec_len = prog_len;
    if (arch_mode == GNO_V71_ARCH_MIN_CPU_COLLAPSE || arch_mode == GNO_V71_ARCH_GPU_AUTOBOOT) {
        exec_len = compile_per_asid_collapse(tick_prog, prog_len, ir_buf);
        exec_ir = ir_buf;
    }
    double c1 = now_us();

    uint32_t faults_trapped = 0, all_rt_ok = 1, host_roundtrips = 0;
    uint64_t total_ckpt_bytes = 0;
    double exec_accum = 0.0, ckpt_accum = 0.0;

    if (arch_mode == GNO_V71_ARCH_MIN_CPU_HOST || arch_mode == GNO_V71_ARCH_MIN_CPU_COLLAPSE) {
        HostDispatchCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        pthread_mutex_init(&ctx.mu, NULL);
        pthread_cond_init(&ctx.cv_go, NULL);
        pthread_cond_init(&ctx.cv_done, NULL);
        pthread_t th;
        pthread_create(&th, NULL, host_dispatch_worker, &ctx);

        for (uint32_t t = 0; t < desc->num_ticks; ++t) {
            memcpy(prev_state, out_state, (size_t)total_words * sizeof(uint64_t));
            int32_t f_asid = (t == desc->fault_tick_a) ? 1 : ((t == desc->fault_tick_b) ? 3 : -1);

            double e0 = now_us();
            pthread_mutex_lock(&ctx.mu);
            ctx.ir = exec_ir; ctx.ir_len = exec_len;
            ctx.state = out_state; ctx.prev = prev_state;
            ctx.wpa = desc->words_per_asid; ctx.apa = desc->active_per_asid;
            ctx.fault_asid = f_asid; ctx.mutant_id = mutant_id;
            ctx.faults_trapped = &faults_trapped;
            ctx.has_job = 1;
            pthread_cond_signal(&ctx.cv_go);
            while (ctx.has_job) pthread_cond_wait(&ctx.cv_done, &ctx.mu);
            pthread_mutex_unlock(&ctx.mu);
            double e1 = now_us();
            exec_accum += (e1 - e0);
            host_roundtrips++;

            double k0 = now_us();
            uint32_t sz = 0;
            uint8_t *buf_use = ckpt_a;
            if (arch_mode == GNO_V71_ARCH_MIN_CPU_HOST) {
                sz = enc_raw(out_state, total_words, ckpt_a);
            } else {
                uint32_t sr = enc_rle_zero(prev_state, out_state, total_words, ckpt_a);
                uint32_t sraw = 12U + total_words * 8U;
                if (sr <= sraw) { sz = sr; buf_use = ckpt_a; }
                else { sz = enc_raw(out_state, total_words, ckpt_b); buf_use = ckpt_b; }
            }
            double k1 = now_us();
            ckpt_accum += (k1 - k0);
            total_ckpt_bytes += sz;

            if (!dec_ckpt(prev_state, buf_use, sz, decoded, total_words, mutant_id) ||
                memcmp(decoded, out_state, (size_t)total_words * sizeof(uint64_t)) != 0) all_rt_ok = 0;
        }
        pthread_mutex_lock(&ctx.mu); ctx.stop = 1; pthread_cond_signal(&ctx.cv_go); pthread_mutex_unlock(&ctx.mu);
        pthread_join(th, NULL);
        pthread_mutex_destroy(&ctx.mu); pthread_cond_destroy(&ctx.cv_go); pthread_cond_destroy(&ctx.cv_done);
    } else {
        host_roundtrips = 1;
        for (uint32_t t = 0; t < desc->num_ticks; ++t) {
            memcpy(prev_state, out_state, (size_t)total_words * sizeof(uint64_t));
            int32_t f_asid = (t == desc->fault_tick_a) ? 1 : ((t == desc->fault_tick_b) ? 3 : -1);

            double e0 = now_us();
            exec_tick_asids(exec_ir, exec_len, out_state, prev_state, desc->words_per_asid, desc->active_per_asid, f_asid, 1, mutant_id, &faults_trapped);
            double e1 = now_us();
            exec_accum += (e1 - e0);

            double k0 = now_us();
            uint32_t sr = enc_rle_zero(prev_state, out_state, total_words, ckpt_a);
            uint32_t sraw = 12U + total_words * 8U;
            uint32_t sz = sr; uint8_t *buf_use = ckpt_a;
            if (sr > sraw) { sz = enc_raw(out_state, total_words, ckpt_b); buf_use = ckpt_b; }
            double k1 = now_us();
            ckpt_accum += (k1 - k0);
            total_ckpt_bytes += sz;

            if (!dec_ckpt(prev_state, buf_use, sz, decoded, total_words, mutant_id) ||
                memcmp(decoded, out_state, (size_t)total_words * sizeof(uint64_t)) != 0) all_rt_ok = 0;
        }
    }

    out_stats->compile_us = c1 - c0;
    out_stats->exec_us = exec_accum;
    out_stats->ckpt_us = ckpt_accum;
    out_stats->total_us = out_stats->compile_us + out_stats->exec_us + out_stats->ckpt_us;
    out_stats->host_roundtrips = host_roundtrips;
    out_stats->faults_trapped = faults_trapped;
    out_stats->orig_insts = prog_len;
    out_stats->collapsed_insts = exec_len;
    out_stats->total_ckpt_bytes = total_ckpt_bytes;
    out_stats->roundtrip_ok = all_rt_ok;
    out_stats->used_avx512 = (arch_mode == GNO_V71_ARCH_GPU_AUTOBOOT) ? GNO_V71_HAS_AVX512DQ : 0;
    out_stats->state_hash = fnv1a_hash64(out_state, total_words);

    free(ir_buf); free(prev_state); free(decoded); free(ckpt_a); free(ckpt_b);
    return 0;
}
