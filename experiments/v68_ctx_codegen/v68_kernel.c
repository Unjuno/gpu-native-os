#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v68.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static inline void ring_affine_pow(
    uint64_t a, uint64_t b, uint32_t k, int32_t mutant_id,
    uint64_t *out_a, uint64_t *out_b
) {
    uint64_t res_a = 1ULL, res_b = 0ULL;
    uint64_t cur_a = a, cur_b = b;
    uint32_t e = k;
    while (e > 0U) {
        if (e & 1U) {
            res_b = cur_a * res_b + cur_b;
            res_a = cur_a * res_a;
        }
        cur_b = cur_a * cur_b + cur_b;
        cur_a = cur_a * cur_a;
        e >>= 1U;
    }
    if (mutant_id == GNO_V68_MUTANT_BAD_POW_STEP && k > 1U) {
        res_b ^= 1ULL;
    }
    *out_a = res_a;
    *out_b = res_b;
}

static inline void eval_asid_slice(
    const uint64_t *src, uint64_t *dst, const uint32_t *idx_list,
    uint32_t start, uint32_t end,
    uint64_t a, uint64_t b, uint64_t ak, uint64_t bk, uint32_t q, uint32_t r
) {
    for (uint32_t i = start; i < end; ++i) {
        uint32_t slot = idx_list[i];
        uint64_t x = src[slot];
        for (uint32_t j = 0; j < q; ++j) x = x * ak + bk;
        for (uint32_t j = 0; j < r; ++j) x = x * a + b;
        dst[slot] = x;
    }
}

typedef struct {
    const uint64_t *src;
    uint64_t *dst;
    const uint32_t *idx_list;
    uint32_t start, end;
    uint64_t a, b, ak, bk;
    uint32_t q, r;
} CtxJob;

static pthread_t g_bg_thread;
static int g_bg_init = 0;
static atomic_int g_job_ep = 0;
static atomic_int g_done_ep = 0;
static atomic_int g_stop = 0;
static CtxJob g_job;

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
        eval_asid_slice(
            g_job.src, g_job.dst, g_job.idx_list, g_job.start, g_job.end,
            g_job.a, g_job.b, g_job.ak, g_job.bk, g_job.q, g_job.r
        );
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
            atexit(gno_v68_shutdown_pool);
        }
    }
}

void gno_v68_shutdown_pool(void) {
    if (g_bg_init) {
        atomic_store_explicit(&g_stop, 1, memory_order_release);
        int nxt = atomic_load_explicit(&g_job_ep, memory_order_relaxed) + 1;
        atomic_store_explicit(&g_job_ep, nxt, memory_order_release);
        pthread_join(g_bg_thread, NULL);
        g_bg_init = 0;
    }
}

static inline size_t w_varint(uint8_t *dst, uint64_t v) {
    size_t n = 0;
    while (v >= 0x80ULL) { dst[n++] = (uint8_t)((v & 0x7FULL) | 0x80ULL); v >>= 7; }
    dst[n++] = (uint8_t)(v & 0x7FULL);
    return n;
}

static inline int r_varint(const uint8_t *src, size_t len, size_t *pos, uint64_t *out) {
    uint64_t v = 0;
    unsigned sh = 0;
    while (*pos < len && sh < 64) {
        uint8_t b = src[(*pos)++];
        v |= ((uint64_t)(b & 0x7FU)) << sh;
        if ((b & 0x80U) == 0) { *out = v; return 1; }
        sh += 7;
    }
    return 0;
}

static uint32_t enc_raw(const uint64_t *curr, uint32_t n, uint8_t *buf) {
    uint32_t magic = 0x474E3638U;
    memcpy(buf + 0, &magic, 4);
    buf[4] = 0; buf[5] = 0; buf[6] = 0; buf[7] = 0;
    memcpy(buf + 8, &n, 4);
    memcpy(buf + 12, curr, (size_t)n * 8U);
    return 12U + n * 8U;
}

static uint32_t enc_rle_zero(
    const uint64_t *prev, const uint64_t *curr, uint32_t n, uint8_t *buf, int32_t mutant_id
) {
    uint32_t magic = (mutant_id == GNO_V68_MUTANT_BAD_RLE_HDR) ? 0xDEADBEEFU : 0x474E3638U;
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

static int dec_any(const uint64_t *prev, const uint8_t *buf, uint32_t len, uint64_t *out, uint32_t n) {
    if (len < 12) return 0;
    uint32_t magic = 0, nw = 0;
    memcpy(&magic, buf + 0, 4);
    memcpy(&nw, buf + 8, 4);
    if (magic != 0x474E3638U || nw != n) return 0;
    uint8_t mode = buf[4];
    if (mode == 0) {
        if (len != 12U + n * 8U) return 0;
        memcpy(out, buf + 12, (size_t)n * 8U);
        return 1;
    }
    if (mode == 2) {
        memcpy(out, prev, (size_t)n * 8U);
        size_t pos = 12;
        uint32_t cur = 0;
        while (pos < len) {
            uint64_t cr = 0, dr = 0;
            if (!r_varint(buf, len, &pos, &cr)) return 0;
            if (!r_varint(buf, len, &pos, &dr)) return 0;
            if ((uint64_t)cur + cr + dr > n) return 0;
            cur += (uint32_t)cr;
            size_t bytes = (size_t)dr * 8U;
            if (pos + bytes > len) return 0;
            if (dr > 0) {
                memcpy(out + cur, buf + pos, bytes);
                pos += bytes;
                cur += (uint32_t)dr;
            }
        }
        return (cur == n && pos == len) ? 1 : 0;
    }
    return 0;
}

int gno_v68_run_ctx(
    const GnoV68WorkloadDesc *desc,
    const uint64_t *init_state,
    uint64_t *out_state,
    const uint32_t *active_indices,
    const GnoV68Policy *policy,
    GnoV68Stats *out_stats
) {
    if (!desc || !init_state || !out_state || !active_indices || !policy || !out_stats) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    uint32_t total_words = 0;
    uint32_t asid_off[GNO_V68_NUM_ASIDS];
    uint32_t act_off[GNO_V68_NUM_ASIDS];
    uint32_t act_cur = 0;
    for (int a = 0; a < GNO_V68_NUM_ASIDS; ++a) {
        asid_off[a] = total_words;
        total_words += desc->asid_words[a];
        act_off[a] = act_cur;
        act_cur += desc->asid_active[a];
    }

    if (policy->exec_mode == GNO_V68_EXEC_FUSED_2T || policy->exec_mode == GNO_V68_EXEC_CTX_ADAPT) {
        ensure_worker();
    }

    memcpy(out_state, init_state, (size_t)total_words * sizeof(uint64_t));

    uint32_t k_fusion = policy->fusion_k;
    if (policy->exec_mode == GNO_V68_EXEC_SCALAR_1T || k_fusion < 1U) k_fusion = 1U;

    uint32_t par_cnt = 0, inl_cnt = 0;
    double t0 = now_us();

    for (int a = 0; a < GNO_V68_NUM_ASIDS; ++a) {
        uint32_t base = asid_off[a];
        uint32_t n_act = desc->asid_active[a];
        uint32_t steps = desc->asid_steps[a];
        uint64_t mul = desc->asid_mul[a];
        uint64_t add = desc->asid_add[a];
        const uint32_t *idx_list = active_indices + act_off[a];

        uint32_t eff_k = (k_fusion > 1U && steps >= k_fusion) ? k_fusion : 1U;
        uint64_t ak = mul, bk = add;
        if (eff_k > 1U) {
            ring_affine_pow(mul, add, eff_k, policy->mutant_id, &ak, &bk);
        }
        uint32_t q = steps / eff_k;
        uint32_t r = steps % eff_k;

        uint64_t work_vol = (uint64_t)n_act * (uint64_t)steps;
        int use_2t = 0;
        if (policy->exec_mode == GNO_V68_EXEC_FUSED_2T && n_act >= 2 && g_bg_init) {
            use_2t = 1;
        } else if (policy->exec_mode == GNO_V68_EXEC_CTX_ADAPT &&
                   work_vol >= policy->tau_work && n_act >= 4 && g_bg_init) {
            use_2t = 1;
        }

        if (use_2t) {
            par_cnt++;
            uint32_t mid = n_act / 2U;
            g_job.src = init_state + base;
            g_job.dst = out_state + base;
            g_job.idx_list = idx_list;
            g_job.start = mid;
            g_job.end = (policy->mutant_id == GNO_V68_MUTANT_BAD_CTX_SPLIT && n_act > mid) ? (n_act - 1U) : n_act;
            g_job.a = mul; g_job.b = add; g_job.ak = ak; g_job.bk = bk;
            g_job.q = q; g_job.r = r;

            int nxt = atomic_load_explicit(&g_job_ep, memory_order_relaxed) + 1;
            atomic_store_explicit(&g_job_ep, nxt, memory_order_release);

            eval_asid_slice(init_state + base, out_state + base, idx_list, 0, mid, mul, add, ak, bk, q, r);

            while (atomic_load_explicit(&g_done_ep, memory_order_acquire) < nxt) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
        } else {
            inl_cnt++;
            eval_asid_slice(init_state + base, out_state + base, idx_list, 0, n_act, mul, add, ak, bk, q, r);
        }
    }

    double t1 = now_us();

    size_t max_buf = 32U + (size_t)total_words * 16U;
    uint8_t *buf_a = (uint8_t *)malloc(max_buf);
    uint8_t *buf_b = (uint8_t *)malloc(max_buf);
    uint64_t *decoded = (uint64_t *)malloc((size_t)total_words * sizeof(uint64_t));
    if (!buf_a || !buf_b || !decoded) {
        free(buf_a); free(buf_b); free(decoded);
        return -2;
    }

    double c0 = now_us();
    uint32_t ckpt_bytes = 0;
    int32_t chosen = 0;
    uint8_t *final_buf = buf_a;
    if (!policy->use_adaptive_rle) {
        ckpt_bytes = enc_raw(out_state, total_words, buf_a);
        chosen = 0;
    } else {
        uint32_t sz_rle = enc_rle_zero(init_state, out_state, total_words, buf_a, policy->mutant_id);
        uint32_t sz_raw = 12U + total_words * 8U;
        if (sz_rle <= sz_raw) {
            ckpt_bytes = sz_rle;
            chosen = 2;
            final_buf = buf_a;
        } else {
            ckpt_bytes = enc_raw(out_state, total_words, buf_b);
            chosen = 0;
            final_buf = buf_b;
        }
    }
    double c1 = now_us();

    int dec_ok = dec_any(init_state, final_buf, ckpt_bytes, decoded, total_words);
    int rt_ok = (dec_ok && memcmp(decoded, out_state, (size_t)total_words * sizeof(uint64_t)) == 0) ? 1 : 0;

    out_stats->exec_us = t1 - t0;
    out_stats->ckpt_us = c1 - c0;
    out_stats->total_us = out_stats->exec_us + out_stats->ckpt_us;
    out_stats->ckpt_bytes = ckpt_bytes;
    out_stats->parallel_asids = par_cnt;
    out_stats->inline_asids = inl_cnt;
    out_stats->chosen_codec = chosen;
    out_stats->roundtrip_ok = rt_ok;
    out_stats->state_hash = fnv1a_hash64(out_state, total_words);

    free(buf_a);
    free(buf_b);
    free(decoded);
    return 0;
}
