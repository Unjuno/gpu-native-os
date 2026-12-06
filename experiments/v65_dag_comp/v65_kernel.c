/* GPU-Native OS v6.5 Kernel (`GNO-DAG-COMP`):
 * Persistent-Pool DAG Topological Wavefront Scheduler (with Inline Narrow-Wave Fast-Path)
 * vs Optimistic Speculative Rollback + Exact Lossless Delta-Varint Checkpoint Compression.
 */
#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v65.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    sched_yield();
#endif
}

static inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t root_state_word(uint64_t seed, uint32_t w) {
    return mix64(seed ^ ((uint64_t)w * 0x9E3779B97F4A7C15ULL));
}

static inline uint64_t eval_task_exact(const GnoV65Task *t, const uint64_t *task_out, uint64_t base_val) {
    uint64_t acc = base_val ^ t->coeff;
    for (uint32_t d = 0u; d < t->num_deps; d++) {
        acc = mix64(acc + task_out[t->deps[d]]);
    }
    for (uint32_t k = 0u; k < t->work_iters; k++) {
        acc = (acc * 6364136223846793005ULL) + 1442695040888963407ULL;
    }
    return acc;
}

static size_t compress_delta_state(
    const uint64_t *state, uint64_t seed, uint32_t n_words, uint8_t *out_buf
) {
    size_t pos = 0u;
    uint32_t i = 0u;
    while (i < n_words) {
        uint64_t delta = state[i] ^ root_state_word(seed, i);
        if (delta == 0ULL) {
            uint32_t run = 1u;
            while (i + run < n_words && run < 127u &&
                   (state[i + run] ^ root_state_word(seed, i + run)) == 0ULL) {
                run++;
            }
            out_buf[pos++] = (uint8_t)run;
            i += run;
        } else {
            uint32_t nbytes = 8u - ((uint32_t)__builtin_clzll(delta) >> 3u);
            if (nbytes == 0u) nbytes = 1u;
            out_buf[pos++] = (uint8_t)(0x80u | nbytes);
            for (uint32_t b = 0u; b < nbytes; b++) {
                out_buf[pos++] = (uint8_t)((delta >> (b * 8u)) & 0xFFULL);
            }
            i++;
        }
    }
    return pos;
}

static uint32_t decompress_delta_state(
    const uint8_t *in_buf, size_t in_len, uint64_t seed, uint32_t n_words, uint64_t *out_state
) {
    size_t pos = 0u;
    uint32_t i = 0u;
    while (pos < in_len && i < n_words) {
        uint8_t tag = in_buf[pos++];
        if ((tag & 0x80u) == 0u) {
            uint32_t run = (uint32_t)tag;
            for (uint32_t r = 0u; r < run && i < n_words; r++, i++) {
                out_state[i] = root_state_word(seed, i);
            }
        } else {
            uint32_t nbytes = (uint32_t)(tag & 0x0Fu);
            uint64_t delta = 0ULL;
            for (uint32_t b = 0u; b < nbytes && pos < in_len; b++) {
                delta |= ((uint64_t)in_buf[pos++]) << (b * 8u);
            }
            out_state[i] = root_state_word(seed, i) ^ delta;
            i++;
        }
    }
    return i;
}

typedef struct {
    uint32_t          mode;
    const GnoV65Task *tasks;
    uint32_t          num_tasks;
    uint64_t          seed;
    uint32_t          wave_chunk;
    uint64_t         *state;
    uint64_t         *task_out;
    _Atomic uint8_t  *done;
    _Atomic uint32_t  cursor;
    _Atomic uint32_t  recomputations;
    _Atomic uint32_t  retries;
    const uint32_t   *wave_ids;
    uint32_t          wave_len;
} DagExecCtx65;

static void run_opt_spec_loop(DagExecCtx65 *ctx, uint32_t wid) {
    (void)wid;
    while (1) {
        uint32_t tid = atomic_fetch_add_explicit(&ctx->cursor, 1u, memory_order_relaxed);
        if (tid >= ctx->num_tasks) break;
        const GnoV65Task *t = &ctx->tasks[tid];

        int all_ready = 1;
        for (uint32_t d = 0u; d < t->num_deps; d++) {
            if (atomic_load_explicit(&ctx->done[t->deps[d]], memory_order_acquire) == 0u) {
                all_ready = 0;
                break;
            }
        }
        uint64_t base_v = root_state_word(ctx->seed, t->target_word);
        uint64_t val = eval_task_exact(t, ctx->task_out, base_v);

        if (!all_ready) {
            atomic_fetch_add_explicit(&ctx->recomputations, 1u, memory_order_relaxed);
            for (uint32_t d = 0u; d < t->num_deps; d++) {
                while (atomic_load_explicit(&ctx->done[t->deps[d]], memory_order_acquire) == 0u) {
                    atomic_fetch_add_explicit(&ctx->retries, 1u, memory_order_relaxed);
                    cpu_relax();
                }
            }
            val = eval_task_exact(t, ctx->task_out, base_v);
        }
        ctx->task_out[tid] = val;
        ctx->state[t->target_word] = val;
        atomic_store_explicit(&ctx->done[tid], 1u, memory_order_release);
    }
}

static void run_wave_chunk_loop(DagExecCtx65 *ctx) {
    uint32_t ch = ctx->wave_chunk ? ctx->wave_chunk : 8u;
    while (1) {
        uint32_t i0 = atomic_fetch_add_explicit(&ctx->cursor, ch, memory_order_relaxed);
        if (i0 >= ctx->wave_len) break;
        uint32_t i1 = i0 + ch;
        if (i1 > ctx->wave_len) i1 = ctx->wave_len;
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t tid = ctx->wave_ids[i];
            const GnoV65Task *t = &ctx->tasks[tid];
            uint64_t val = eval_task_exact(t, ctx->task_out, root_state_word(ctx->seed, t->target_word));
            ctx->task_out[tid] = val;
            ctx->state[t->target_word] = val;
        }
    }
}

static pthread_t         g_bg_thread;
static int               g_bg_started = 0;
static DagExecCtx65     *g_bg_ctx = NULL;
static _Atomic uint64_t  g_bg_epoch = 0ULL;
static _Atomic uint32_t  g_bg_done = 0u;
static _Atomic uint32_t  g_bg_shutdown = 0u;

static void *bg_worker_main(void *arg) {
    (void)arg;
    uint64_t seen = 0ULL;
    while (1) {
        uint64_t ep = atomic_load_explicit(&g_bg_epoch, memory_order_acquire);
        if (ep == seen) {
            if (atomic_load_explicit(&g_bg_shutdown, memory_order_acquire)) break;
            cpu_relax();
            continue;
        }
        seen = ep;
        if (atomic_load_explicit(&g_bg_shutdown, memory_order_acquire)) break;
        DagExecCtx65 *ctx = g_bg_ctx;
        if (ctx) {
            if (ctx->mode == GNO_V65_SCHED_OPT_SPEC) run_opt_spec_loop(ctx, 1u);
            else run_wave_chunk_loop(ctx);
        }
        atomic_store_explicit(&g_bg_done, 1u, memory_order_release);
    }
    return NULL;
}

static void bg_worker_atexit(void) {
    if (g_bg_started) {
        atomic_store_explicit(&g_bg_shutdown, 1u, memory_order_release);
        atomic_fetch_add_explicit(&g_bg_epoch, 1ULL, memory_order_release);
        pthread_join(g_bg_thread, NULL);
        g_bg_started = 0;
    }
}

static void ensure_bg_worker(void) {
    if (!g_bg_started) {
        atomic_store(&g_bg_epoch, 0ULL);
        atomic_store(&g_bg_done, 0u);
        atomic_store(&g_bg_shutdown, 0u);
        pthread_create(&g_bg_thread, NULL, bg_worker_main, NULL);
        g_bg_started = 1;
        atexit(bg_worker_atexit);
    }
}

static inline void dispatch_bg_and_join(DagExecCtx65 *ctx) {
    g_bg_ctx = ctx;
    atomic_store_explicit(&g_bg_done, 0u, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_bg_epoch, 1ULL, memory_order_release);
    if (ctx->mode == GNO_V65_SCHED_OPT_SPEC) run_opt_spec_loop(ctx, 0u);
    else run_wave_chunk_loop(ctx);
    while (atomic_load_explicit(&g_bg_done, memory_order_acquire) == 0u) cpu_relax();
    g_bg_ctx = NULL;
}

int gno_v65_run_dag_bench(
    const GnoV65Task *tasks,
    uint32_t num_tasks,
    uint64_t seed,
    const GnoV65Config *cfg,
    GnoV65DagResult *out
) {
    if (!tasks || !cfg || !out || num_tasks == 0u || num_tasks > GNO_V65_MAX_TASKS) return -1;
    if (cfg->workers >= 2u && cfg->sched_mode != GNO_V65_SCHED_SEQ_REF) {
        ensure_bg_worker();
    }

    double t_all0 = now_us();
    uint64_t *state = (uint64_t *)malloc(GNO_V65_STATE_WORDS * sizeof(uint64_t));
    uint64_t *restored = (uint64_t *)malloc(GNO_V65_STATE_WORDS * sizeof(uint64_t));
    uint64_t *task_out = (uint64_t *)calloc(num_tasks, sizeof(uint64_t));
    uint8_t  *comp_buf = (uint8_t *)malloc(GNO_V65_STATE_WORDS * 9u + 64u);
    if (!state || !restored || !task_out || !comp_buf) {
        free(state); free(restored); free(task_out); free(comp_buf);
        return -1;
    }
    for (uint32_t w = 0u; w < GNO_V65_STATE_WORDS; w++) state[w] = root_state_word(seed, w);

    double t_sched = 0.0, t_exec = 0.0;
    uint32_t recomp = 0u, retries = 0u, num_waves = 1u;

    if (cfg->sched_mode == GNO_V65_SCHED_SEQ_REF) {
        double te0 = now_us();
        for (uint32_t i = 0u; i < num_tasks; i++) {
            const GnoV65Task *t = &tasks[i];
            uint64_t val = eval_task_exact(t, task_out, root_state_word(seed, t->target_word));
            task_out[i] = val;
            state[t->target_word] = val;
        }
        t_exec = now_us() - te0;
        num_waves = num_tasks;
    } else if (cfg->sched_mode == GNO_V65_SCHED_OPT_SPEC) {
        _Atomic uint8_t *done = (_Atomic uint8_t *)calloc(num_tasks, sizeof(_Atomic uint8_t));
        if (!done) { free(state); free(restored); free(task_out); free(comp_buf); return -1; }
        DagExecCtx65 ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.mode = GNO_V65_SCHED_OPT_SPEC;
        ctx.tasks = tasks; ctx.num_tasks = num_tasks; ctx.seed = seed;
        ctx.state = state; ctx.task_out = task_out; ctx.done = done;
        atomic_store(&ctx.cursor, 0u);
        atomic_store(&ctx.recomputations, 0u);
        atomic_store(&ctx.retries, 0u);

        double te0 = now_us();
        if (cfg->workers >= 2u) dispatch_bg_and_join(&ctx);
        else run_opt_spec_loop(&ctx, 0u);
        t_exec = now_us() - te0;
        recomp = atomic_load(&ctx.recomputations);
        retries = atomic_load(&ctx.retries);
        num_waves = 1u;
        free(done);
    } else {
        double ts0 = now_us();
        uint32_t *levels = (uint32_t *)calloc(num_tasks, sizeof(uint32_t));
        uint32_t *wave_cnt = (uint32_t *)calloc(num_tasks + 1u, sizeof(uint32_t));
        uint32_t *wave_off = (uint32_t *)calloc(num_tasks + 2u, sizeof(uint32_t));
        uint32_t *wave_ids = (uint32_t *)malloc(num_tasks * sizeof(uint32_t));
        if (!levels || !wave_cnt || !wave_off || !wave_ids) {
            free(levels); free(wave_cnt); free(wave_off); free(wave_ids);
            free(state); free(restored); free(task_out); free(comp_buf);
            return -1;
        }
        uint32_t max_lvl = 0u;
        for (uint32_t i = 0u; i < num_tasks; i++) {
            uint32_t lv = 0u;
            for (uint32_t d = 0u; d < tasks[i].num_deps; d++) {
                uint32_t plv = levels[tasks[i].deps[d]] + 1u;
                if (plv > lv) lv = plv;
            }
            levels[i] = lv;
            wave_cnt[lv]++;
            if (lv > max_lvl) max_lvl = lv;
        }
        num_waves = max_lvl + 1u;
        for (uint32_t lv = 0u; lv < num_waves; lv++) wave_off[lv + 1u] = wave_off[lv] + wave_cnt[lv];
        uint32_t *cur_off = (uint32_t *)malloc(num_waves * sizeof(uint32_t));
        memcpy(cur_off, wave_off, num_waves * sizeof(uint32_t));
        for (uint32_t i = 0u; i < num_tasks; i++) wave_ids[cur_off[levels[i]]++] = i;
        free(cur_off);
        t_sched = now_us() - ts0;

        DagExecCtx65 ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.mode = GNO_V65_SCHED_DAG_WAVE;
        ctx.tasks = tasks; ctx.num_tasks = num_tasks; ctx.seed = seed;
        ctx.wave_chunk = cfg->wave_chunk ? cfg->wave_chunk : 8u;
        ctx.state = state; ctx.task_out = task_out;

        double te0 = now_us();
        for (uint32_t lv = 0u; lv < num_waves; lv++) {
            ctx.wave_ids = &wave_ids[wave_off[lv]];
            ctx.wave_len = wave_cnt[lv];
            atomic_store_explicit(&ctx.cursor, 0u, memory_order_relaxed);
            if (cfg->workers >= 2u && ctx.wave_len >= 16u) {
                dispatch_bg_and_join(&ctx);
            } else {
                run_wave_chunk_loop(&ctx);
            }
        }
        t_exec = now_us() - te0;
        free(levels); free(wave_cnt); free(wave_off); free(wave_ids);
    }

    uint64_t raw_bytes = (uint64_t)GNO_V65_STATE_WORDS * sizeof(uint64_t);
    uint64_t comp_bytes = raw_bytes;
    double t_comp = 0.0, t_decomp = 0.0;
    uint32_t rt_ok = 1u;
    if (cfg->enable_compress) {
        double tc0 = now_us();
        comp_bytes = (uint64_t)compress_delta_state(state, seed, GNO_V65_STATE_WORDS, comp_buf);
        t_comp = now_us() - tc0;
        double td0 = now_us();
        uint32_t dec_n = decompress_delta_state(comp_buf, (size_t)comp_bytes, seed, GNO_V65_STATE_WORDS, restored);
        t_decomp = now_us() - td0;
        rt_ok = (dec_n == GNO_V65_STATE_WORDS && memcmp(restored, state, (size_t)raw_bytes) == 0) ? 1u : 0u;
    } else {
        double tc0 = now_us();
        memcpy(restored, state, (size_t)raw_bytes);
        t_comp = now_us() - tc0;
    }

    uint64_t sx = 0ULL, tx = 0ULL;
    for (uint32_t w = 0u; w < GNO_V65_STATE_WORDS; w++) sx ^= mix64(((uint64_t)w << 32) ^ state[w]);
    for (uint32_t i = 0u; i < num_tasks; i++) tx ^= mix64(((uint64_t)i << 32) ^ task_out[i]);

    double elapsed = now_us() - t_all0;
    memset(out, 0, sizeof(*out));
    out->elapsed_us = elapsed;
    out->sched_us = t_sched;
    out->exec_us = t_exec;
    out->compress_us = t_comp;
    out->decompress_us = t_decomp;
    out->m_tasks_per_sec = (double)num_tasks / (elapsed > 1e-6 ? elapsed : 1e-6);
    out->recompute_rate_pct = 100.0 * (double)recomp / (double)num_tasks;
    out->compression_ratio = (double)raw_bytes / (double)(comp_bytes ? comp_bytes : 1u);
    out->tasks_executed = num_tasks;
    out->recomputations = recomp;
    out->atomic_retries = retries;
    out->wavefronts = num_waves;
    out->roundtrip_ok = rt_ok;
    out->raw_ckpt_bytes = raw_bytes;
    out->compressed_ckpt_bytes = comp_bytes;
    out->state_xor_64 = sx;
    out->task_out_xor_64 = tx;

    free(state); free(restored); free(task_out); free(comp_buf);
    return 0;
}
