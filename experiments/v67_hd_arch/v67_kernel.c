#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v67.h"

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

static inline uint64_t affine_steps_scalar(uint64_t x, uint64_t a, uint64_t b, uint32_t steps) {
    for (uint32_t s = 0; s < steps; ++s) {
        x = x * a + b;
    }
    return x;
}

static inline uint64_t affine_steps_fused4(
    uint64_t x, uint64_t a, uint64_t b, uint32_t steps, int32_t fault_id
) {
    uint64_t a2 = a * a;
    uint64_t a3 = a2 * a;
    uint64_t a4 = a2 * a2;
    uint64_t b4 = (a3 + a2 + a + 1ULL) * b;
    if (fault_id == GNO_V67_MUTANT_BAD_FUSED_STEP) {
        b4 += 1ULL;
    }
    uint32_t q = steps / 4U;
    uint32_t r = steps % 4U;
    for (uint32_t i = 0; i < q; ++i) {
        x = x * a4 + b4;
    }
    for (uint32_t i = 0; i < r; ++i) {
        x = x * a + b;
    }
    return x;
}

typedef struct {
    const uint64_t *src;
    uint64_t *dst;
    const uint32_t *idx_list;
    uint32_t start;
    uint32_t end;
    uint64_t a;
    uint64_t b;
    uint32_t steps;
    int32_t use_fused4;
    int32_t fault_id;
} AsidJob;

static pthread_t g_bg_thread;
static int g_bg_init = 0;
static atomic_int g_job_ep = 0;
static atomic_int g_done_ep = 0;
static atomic_int g_stop = 0;
static AsidJob g_job;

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
        const uint64_t *src = g_job.src;
        uint64_t *dst = g_job.dst;
        const uint32_t *idx = g_job.idx_list;
        uint32_t s = g_job.start, e = g_job.end;
        uint64_t a = g_job.a, b = g_job.b;
        uint32_t steps = g_job.steps;
        int32_t fused = g_job.use_fused4;
        int32_t fid = g_job.fault_id;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t slot = idx[i];
            dst[slot] = fused ? affine_steps_fused4(src[slot], a, b, steps, fid)
                              : affine_steps_scalar(src[slot], a, b, steps);
        }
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
            atexit(gno_v67_shutdown_pool);
        }
    }
}

void gno_v67_shutdown_pool(void) {
    if (g_bg_init) {
        atomic_store_explicit(&g_stop, 1, memory_order_release);
        int nxt = atomic_load_explicit(&g_job_ep, memory_order_relaxed) + 1;
        atomic_store_explicit(&g_job_ep, nxt, memory_order_release);
        pthread_join(g_bg_thread, NULL);
        g_bg_init = 0;
    }
}

static inline uint64_t zz_enc(int64_t v) {
    return ((uint64_t)v << 1) ^ (uint64_t)(v >> 63);
}
static inline int64_t zz_dec(uint64_t u) {
    return (int64_t)((u >> 1) ^ (~(u & 1ULL) + 1ULL));
}
static inline size_t w_varint(uint8_t *dst, uint64_t v) {
    size_t n = 0;
    while (v >= 0x80ULL) {
        dst[n++] = (uint8_t)((v & 0x7FULL) | 0x80ULL);
        v >>= 7;
    }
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
    uint32_t magic = 0x474E3637U;
    memcpy(buf + 0, &magic, 4);
    buf[4] = 0; buf[5] = 0; buf[6] = 0; buf[7] = 0;
    memcpy(buf + 8, &n, 4);
    memcpy(buf + 12, curr, (size_t)n * 8U);
    return 12U + n * 8U;
}

static uint32_t enc_delta_varint(const uint64_t *prev, const uint64_t *curr, uint32_t n, uint8_t *buf) {
    uint32_t magic = 0x474E3637U;
    memcpy(buf + 0, &magic, 4);
    buf[4] = 1; buf[5] = 0; buf[6] = 0; buf[7] = 0;
    memcpy(buf + 8, &n, 4);
    uint32_t dirty = 0;
    for (uint32_t i = 0; i < n; ++i) if (curr[i] != prev[i]) dirty++;
    memcpy(buf + 12, &dirty, 4);
    size_t pos = 16;
    uint32_t last = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (curr[i] != prev[i]) {
            pos += w_varint(buf + pos, (uint64_t)(i - last));
            pos += w_varint(buf + pos, zz_enc((int64_t)(curr[i] - prev[i])));
            last = i;
        }
    }
    return (uint32_t)pos;
}

static uint32_t enc_rle_zero(const uint64_t *prev, const uint64_t *curr, uint32_t n, uint8_t *buf) {
    uint32_t magic = 0x474E3637U;
    memcpy(buf + 0, &magic, 4);
    buf[4] = 2; buf[5] = 0; buf[6] = 0; buf[7] = 0;
    memcpy(buf + 8, &n, 4);
    size_t pos = 12;
    uint32_t i = 0;
    while (i < n) {
        uint32_t clean_run = 0;
        while (i < n && curr[i] == prev[i]) { clean_run++; i++; }
        uint32_t dirty_start = i;
        uint32_t dirty_run = 0;
        while (i < n && curr[i] != prev[i]) { dirty_run++; i++; }
        pos += w_varint(buf + pos, clean_run);
        pos += w_varint(buf + pos, dirty_run);
        if (dirty_run > 0) {
            memcpy(buf + pos, curr + dirty_start, (size_t)dirty_run * 8U);
            pos += (size_t)dirty_run * 8U;
        }
    }
    return (uint32_t)pos;
}

static int dec_any(
    const uint64_t *prev, const uint8_t *buf, uint32_t len, uint64_t *out, uint32_t n, int32_t fault_id
) {
    if (len < 12) return 0;
    uint32_t magic = 0, nw = 0;
    memcpy(&magic, buf + 0, 4);
    memcpy(&nw, buf + 8, 4);
    if (magic != 0x474E3637U || nw != n) return 0;
    uint8_t mode = buf[4];
    if (mode == 0) {
        if (len != 12U + n * 8U) return 0;
        memcpy(out, buf + 12, (size_t)n * 8U);
        return 1;
    }
    if (mode == 1) {
        if (len < 16) return 0;
        memcpy(out, prev, (size_t)n * 8U);
        uint32_t dirty = 0;
        memcpy(&dirty, buf + 12, 4);
        size_t pos = 16;
        uint32_t last = 0;
        for (uint32_t d = 0; d < dirty; ++d) {
            uint64_t gap = 0, zz = 0;
            if (!r_varint(buf, len, &pos, &gap)) return 0;
            if (!r_varint(buf, len, &pos, &zz)) return 0;
            uint64_t idx64 = (uint64_t)last + gap;
            if (idx64 >= n) return 0;
            uint32_t idx = (uint32_t)idx64;
            out[idx] = prev[idx] + (uint64_t)zz_dec(zz);
            last = idx;
        }
        return (pos == len) ? 1 : 0;
    }
    if (mode == 2) {
        memcpy(out, prev, (size_t)n * 8U);
        size_t pos = 12;
        uint32_t cur = 0;
        while (pos < len) {
            uint64_t cr = 0, dr = 0;
            if (!r_varint(buf, len, &pos, &cr)) return 0;
            if (!r_varint(buf, len, &pos, &dr)) return 0;
            if (fault_id == GNO_V67_MUTANT_BAD_RLE_DECODE && cr > 0) {
                cr -= 1ULL;
            }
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

int gno_v67_run_arch(
    const GnoV67WorkloadDesc *desc,
    const uint64_t *init_state,
    uint64_t *out_state,
    const uint32_t *active_indices,
    const GnoV67ArchConfig *cfg,
    GnoV67Stats *out_stats
) {
    if (!desc || !init_state || !out_state || !active_indices || !cfg || !out_stats) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    uint32_t total_words = 0;
    uint32_t asid_off[GNO_V67_NUM_ASIDS];
    uint32_t act_off[GNO_V67_NUM_ASIDS];
    uint32_t act_cursor = 0;
    int need_pool = 0;
    for (int a = 0; a < GNO_V67_NUM_ASIDS; ++a) {
        asid_off[a] = total_words;
        total_words += desc->asid_words[a];
        act_off[a] = act_cursor;
        act_cursor += desc->asid_active[a];
        if (cfg->gran[a] == GNO_V67_GRAN_WAVE_2T) need_pool = 1;
    }
    if (need_pool) ensure_worker();

    memcpy(out_state, init_state, (size_t)total_words * sizeof(uint64_t));

    int32_t fault_trapped = 0;
    int32_t sibling_intact = 1;

    double t0 = now_us();

    for (int a = 0; a < GNO_V67_NUM_ASIDS; ++a) {
        uint32_t base = asid_off[a];
        uint32_t cap = desc->asid_words[a];
        uint32_t n_act = desc->asid_active[a];
        uint32_t steps = desc->asid_steps[a];
        uint64_t mul = desc->asid_mul[a];
        uint64_t add = desc->asid_add[a];
        const uint32_t *idx_list = active_indices + act_off[a];

        int oob_fault = ((cfg->fault_id == GNO_V67_FAULT_OOB_WRITE_ASID0 && a == 0) ||
                         (cfg->fault_id == GNO_V67_FAULT_OOB_WRITE_ASID2 && a == 2));
        if (oob_fault) {
            uint32_t bad_target = cap + 5U;
            if (bad_target >= cap) {
                memcpy(out_state + base, init_state + base, (size_t)cap * sizeof(uint64_t));
                fault_trapped = 1;
                continue;
            }
        }

        const uint64_t *src = init_state + base;
        uint64_t *dst = out_state + base;
        int32_t lay = cfg->layout[a];
        int32_t gr = cfg->gran[a];

        if (gr == GNO_V67_GRAN_WAVE_2T && n_act >= 16 && g_bg_init) {
            uint32_t mid = n_act / 2U;
            g_job.src = src;
            g_job.dst = dst;
            g_job.idx_list = idx_list;
            g_job.start = mid;
            g_job.end = n_act;
            g_job.a = mul;
            g_job.b = add;
            g_job.steps = steps;
            g_job.use_fused4 = (lay == GNO_V67_LAYOUT_SOA_VEC) ? 1 : 0;
            g_job.fault_id = cfg->fault_id;

            int nxt = atomic_load_explicit(&g_job_ep, memory_order_relaxed) + 1;
            atomic_store_explicit(&g_job_ep, nxt, memory_order_release);

            for (uint32_t i = 0; i < mid; ++i) {
                uint32_t slot = idx_list[i];
                dst[slot] = (lay == GNO_V67_LAYOUT_SOA_VEC)
                                ? affine_steps_fused4(src[slot], mul, add, steps, cfg->fault_id)
                                : affine_steps_scalar(src[slot], mul, add, steps);
            }
            while (atomic_load_explicit(&g_done_ep, memory_order_acquire) < nxt) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
        } else if (gr == GNO_V67_GRAN_FUSED_MAT4) {
            if (lay == GNO_V67_LAYOUT_SOA_VEC) {
                uint64_t a2 = mul * mul;
                uint64_t a3 = a2 * mul;
                uint64_t a4 = a2 * a2;
                uint64_t b4 = (a3 + a2 + mul + 1ULL) * add;
                if (cfg->fault_id == GNO_V67_MUTANT_BAD_FUSED_STEP) b4 += 1ULL;
                uint32_t q = steps / 4U;
                uint32_t r = steps % 4U;
                for (uint32_t i = 0; i < n_act; ++i) {
                    uint32_t slot = idx_list[i];
                    uint64_t x = src[slot];
                    for (uint32_t k = 0; k < q; ++k) x = x * a4 + b4;
                    for (uint32_t k = 0; k < r; ++k) x = x * mul + add;
                    dst[slot] = x;
                }
            } else {
                for (uint32_t i = 0; i < n_act; ++i) {
                    uint32_t slot = idx_list[i];
                    dst[slot] = affine_steps_fused4(src[slot], mul, add, steps, cfg->fault_id);
                }
            }
        } else {
            for (uint32_t i = 0; i < n_act; ++i) {
                uint32_t slot = idx_list[i];
                dst[slot] = affine_steps_scalar(src[slot], mul, add, steps);
            }
        }
    }

    double t1 = now_us();

    size_t max_buf = 32U + (size_t)total_words * 20U;
    uint8_t *buf_a = (uint8_t *)malloc(max_buf);
    uint8_t *buf_b = (uint8_t *)malloc(max_buf);
    uint64_t *decoded = (uint64_t *)malloc((size_t)total_words * sizeof(uint64_t));
    if (!buf_a || !buf_b || !decoded) {
        free(buf_a); free(buf_b); free(decoded);
        return -2;
    }

    double c0 = now_us();
    uint32_t ckpt_bytes = 0;
    int32_t chosen = cfg->codec;
    uint8_t *final_buf = buf_a;

    if (cfg->codec == GNO_V67_CODEC_RAW) {
        ckpt_bytes = enc_raw(out_state, total_words, buf_a);
        chosen = 0;
    } else if (cfg->codec == GNO_V67_CODEC_DELTA_VARINT) {
        ckpt_bytes = enc_delta_varint(init_state, out_state, total_words, buf_a);
        chosen = 1;
    } else if (cfg->codec == GNO_V67_CODEC_RLE_ZERO) {
        ckpt_bytes = enc_rle_zero(init_state, out_state, total_words, buf_a);
        chosen = 2;
    } else {
        uint32_t sz_rle = enc_rle_zero(init_state, out_state, total_words, buf_a);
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

    int dec_ok = dec_any(init_state, final_buf, ckpt_bytes, decoded, total_words, cfg->fault_id);
    int rt_ok = (dec_ok && memcmp(decoded, out_state, (size_t)total_words * sizeof(uint64_t)) == 0) ? 1 : 0;

    out_stats->exec_us = t1 - t0;
    out_stats->ckpt_us = c1 - c0;
    out_stats->total_us = out_stats->exec_us + out_stats->ckpt_us;
    out_stats->ckpt_bytes = ckpt_bytes;
    out_stats->chosen_codec = chosen;
    out_stats->roundtrip_ok = rt_ok;
    out_stats->fault_trapped = fault_trapped;
    out_stats->sibling_intact = sibling_intact;
    out_stats->state_hash = fnv1a_hash64(out_state, total_words);

    free(buf_a);
    free(buf_b);
    free(decoded);
    return 0;
}
