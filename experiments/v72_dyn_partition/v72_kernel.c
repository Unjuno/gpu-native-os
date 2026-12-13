#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v72.h"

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

static inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t fnv1a_hash64(const uint64_t *buf, uint32_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < n; ++i) {
        h ^= buf[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static inline uint64_t eval_task(uint64_t x, uint32_t idx, uint32_t iters) {
    uint64_t acc = x ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(idx + 1U));
    for (uint32_t k = 0; k < iters; ++k) acc = mix64(acc + (uint64_t)k);
    return acc;
}

typedef struct {
    _Alignas(64) atomic_uint cursor;
    uint32_t end;
} PartitionQueue;

typedef struct {
    const uint64_t *src;
    uint64_t *dst;
    uint32_t total_tasks, split_idx, work_iters, batch_size;
    int32_t sched_mode, mutant_id;
    PartitionQueue q0, q1;
    _Alignas(64) atomic_uint shared_cursor;
    _Alignas(64) uint64_t w0_exec, w0_atomics, w0_stolen;
    _Alignas(64) uint64_t w1_exec, w1_atomics, w1_stolen;
} PartJob;

static pthread_t g_bg_thread;
static int g_bg_init = 0;
static atomic_int g_job_ep = 0;
static atomic_int g_done_ep = 0;
static atomic_int g_stop = 0;
static PartJob g_job;

static void run_worker_body(int wid) {
    const uint64_t *src = g_job.src;
    uint64_t *dst = g_job.dst;
    uint32_t total = g_job.total_tasks, split = g_job.split_idx;
    uint32_t iters = g_job.work_iters, batch = g_job.batch_size;
    int32_t mode = g_job.sched_mode, mut = g_job.mutant_id;
    uint64_t exec_cnt = 0, atom_cnt = 0, steal_cnt = 0;

    if (mode == GNO_V72_SCHED_STATIC_SPATIAL) {
        uint32_t s = (wid == 0) ? 0U : split, e = (wid == 0) ? split : total;
        for (uint32_t i = s; i < e; ++i) { dst[i] = eval_task(src[i], i, iters); exec_cnt++; }
    } else if (mode == GNO_V72_SCHED_ATOMIC_FINE_B1) {
        for (;;) {
            uint32_t idx = atomic_fetch_add_explicit(&g_job.shared_cursor, 1U, memory_order_relaxed);
            atom_cnt++;
            if (idx >= total) break;
            dst[idx] = eval_task(src[idx], idx, iters);
            exec_cnt++;
        }
    } else if (mode == GNO_V72_SCHED_DYN_STEAL) {
        if (batch < 1U) batch = 1U;
        PartitionQueue *mine = (wid == 0) ? &g_job.q0 : &g_job.q1;
        PartitionQueue *other = (wid == 0) ? &g_job.q1 : &g_job.q0;

        for (;;) {
            uint32_t s = atomic_fetch_add_explicit(&mine->cursor, batch, memory_order_relaxed);
            atom_cnt++;
            if (s >= mine->end) break;
            uint32_t e = s + batch;
            if (e > mine->end) e = mine->end;
            if (mut == GNO_V72_MUTANT_DROP_TAIL && wid == 0 && e == mine->end && e > s) e -= 1U;
            for (uint32_t i = s; i < e; ++i) {
                uint32_t src_i = (mut == GNO_V72_MUTANT_BAD_ASID_OFFSET && i == 0) ? (i + 1U) : i;
                dst[i] = eval_task(src[src_i], i, iters);
                exec_cnt++;
            }
        }
        for (;;) {
            uint32_t s = atomic_fetch_add_explicit(&other->cursor, batch, memory_order_relaxed);
            atom_cnt++;
            if (s >= other->end) break;
            uint32_t e = s + batch;
            if (e > other->end) e = other->end;
            for (uint32_t i = s; i < e; ++i) {
                dst[i] = eval_task(src[i], i, iters);
                exec_cnt++; steal_cnt++;
            }
            if (mut == GNO_V72_MUTANT_DOUBLE_STEAL && s < e) {
                dst[s] = eval_task(dst[s], s, 1U);
                exec_cnt++;
            }
        }
    }

    if (wid == 0) { g_job.w0_exec = exec_cnt; g_job.w0_atomics = atom_cnt; g_job.w0_stolen = steal_cnt; }
    else { g_job.w1_exec = exec_cnt; g_job.w1_atomics = atom_cnt; g_job.w1_stolen = steal_cnt; }
}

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
        run_worker_body(1);
        atomic_store_explicit(&g_done_ep, seen, memory_order_release);
    }
    return NULL;
}

static void ensure_worker(void) {
    if (!g_bg_init) {
        atomic_store(&g_job_ep, 0); atomic_store(&g_done_ep, 0); atomic_store(&g_stop, 0);
        if (pthread_create(&g_bg_thread, NULL, bg_main, NULL) == 0) {
            g_bg_init = 1;
            atexit(gno_v72_shutdown_pool);
        }
    }
}

void gno_v72_shutdown_pool(void) {
    if (g_bg_init) {
        atomic_store_explicit(&g_stop, 1, memory_order_release);
        int nxt = atomic_load_explicit(&g_job_ep, memory_order_relaxed) + 1;
        atomic_store_explicit(&g_job_ep, nxt, memory_order_release);
        pthread_join(g_bg_thread, NULL);
        g_bg_init = 0;
    }
}

int gno_v72_run_partition(
    const GnoV72WorkloadDesc *desc, const uint64_t *init_state, uint64_t *out_state,
    int32_t sched_mode, int32_t mutant_id, GnoV72Stats *out_stats
) {
    if (!desc || !init_state || !out_state || !out_stats) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    uint32_t split_idx = 0, total = 0;
    for (int a = 0; a < GNO_V72_NUM_ASIDS; ++a) {
        if (a == 4) split_idx = total;
        total += desc->asid_tasks[a];
    }
    if (total == 0) return -1;
    if (sched_mode != GNO_V72_SCHED_SEQ_1T) ensure_worker();

    double t0 = now_us();
    if (sched_mode == GNO_V72_SCHED_SEQ_1T || !g_bg_init) {
        for (uint32_t i = 0; i < total; ++i) out_state[i] = eval_task(init_state[i], i, desc->work_iters);
        out_stats->worker0_tasks = total; out_stats->total_executed = total;
    } else {
        g_job.src = init_state; g_job.dst = out_state;
        g_job.total_tasks = total; g_job.split_idx = split_idx;
        g_job.work_iters = desc->work_iters; g_job.batch_size = desc->batch_size;
        g_job.sched_mode = sched_mode; g_job.mutant_id = mutant_id;
        atomic_store_explicit(&g_job.q0.cursor, 0U, memory_order_relaxed); g_job.q0.end = split_idx;
        atomic_store_explicit(&g_job.q1.cursor, split_idx, memory_order_relaxed); g_job.q1.end = total;
        atomic_store_explicit(&g_job.shared_cursor, 0U, memory_order_relaxed);

        int nxt = atomic_load_explicit(&g_job_ep, memory_order_relaxed) + 1;
        atomic_store_explicit(&g_job_ep, nxt, memory_order_release);
        run_worker_body(0);
        while (atomic_load_explicit(&g_done_ep, memory_order_acquire) < nxt) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
        out_stats->worker0_tasks = g_job.w0_exec; out_stats->worker1_tasks = g_job.w1_exec;
        out_stats->total_executed = g_job.w0_exec + g_job.w1_exec;
        out_stats->atomic_ops = g_job.w0_atomics + g_job.w1_atomics;
        out_stats->stolen_tasks = g_job.w0_stolen + g_job.w1_stolen;
    }
    double t1 = now_us();
    out_stats->exec_us = t1 - t0;
    out_stats->state_hash = fnv1a_hash64(out_state, total);
    return 0;
}
