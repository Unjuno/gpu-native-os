#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v66.h"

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

static inline uint64_t eval_task_core(
    const GnoV66Task *t,
    const uint64_t *task_out,
    const uint64_t *init_state,
    int32_t mutant_id
) {
    uint64_t pa = (t->parent_a >= 0) ? task_out[t->parent_a] : 0x243f6a8885a308d3ULL;
    uint64_t pb = (t->parent_b >= 0) ? task_out[t->parent_b] : 0x13198a2e03707344ULL;
    uint64_t acc = init_state[t->state_slot] ^ t->seed_salt;
    if (mutant_id == GNO_V66_MUTANT_BAD_PARENT_XOR) {
        acc += pa;
    } else {
        acc += (pa ^ (pb * 0x9e3779b97f4a7c15ULL));
    }
    uint32_t iters = t->work_iters;
    for (uint32_t k = 0; k < iters; ++k) {
        acc = mix64(acc + (uint64_t)k + 0x9e3779b97f4a7c15ULL);
    }
    return acc;
}

typedef struct {
    const GnoV66Task *tasks;
    uint64_t *task_out;
    const uint64_t *init_state;
    uint32_t start_idx;
    uint32_t end_idx;
    int32_t mutant_id;
} WorkerJob;

static pthread_t g_bg_thread;
static int g_bg_initialized = 0;
static atomic_int g_job_epoch = 0;
static atomic_int g_done_epoch = 0;
static atomic_int g_shutdown = 0;
static WorkerJob g_job;

static void *bg_worker_main(void *arg) {
    (void)arg;
    int seen_epoch = 0;
    for (;;) {
        int cur = atomic_load_explicit(&g_job_epoch, memory_order_acquire);
        if (cur == seen_epoch) {
            if (atomic_load_explicit(&g_shutdown, memory_order_acquire)) {
                break;
            }
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
            continue;
        }
        seen_epoch = cur;
        if (atomic_load_explicit(&g_shutdown, memory_order_acquire)) {
            atomic_store_explicit(&g_done_epoch, seen_epoch, memory_order_release);
            break;
        }
        const GnoV66Task *tasks = g_job.tasks;
        uint64_t *task_out = g_job.task_out;
        const uint64_t *init_state = g_job.init_state;
        uint32_t s = g_job.start_idx;
        uint32_t e = g_job.end_idx;
        int32_t mut = g_job.mutant_id;
        for (uint32_t i = s; i < e; ++i) {
            task_out[tasks[i].task_id] = eval_task_core(&tasks[i], task_out, init_state, mut);
        }
        atomic_store_explicit(&g_done_epoch, seen_epoch, memory_order_release);
    }
    return NULL;
}

static void ensure_bg_worker(void) {
    if (!g_bg_initialized) {
        atomic_store(&g_job_epoch, 0);
        atomic_store(&g_done_epoch, 0);
        atomic_store(&g_shutdown, 0);
        if (pthread_create(&g_bg_thread, NULL, bg_worker_main, NULL) == 0) {
            g_bg_initialized = 1;
            atexit(gno_v66_shutdown_pool);
        }
    }
}

void gno_v66_shutdown_pool(void) {
    if (g_bg_initialized) {
        atomic_store_explicit(&g_shutdown, 1, memory_order_release);
        int next = atomic_load_explicit(&g_job_epoch, memory_order_relaxed) + 1;
        atomic_store_explicit(&g_job_epoch, next, memory_order_release);
        pthread_join(g_bg_thread, NULL);
        g_bg_initialized = 0;
    }
}

static inline void dispatch_wave_2t(
    const GnoV66Task *tasks,
    uint64_t *task_out,
    const uint64_t *init_state,
    uint32_t w_start,
    uint32_t w_end,
    int32_t mutant_id
) {
    uint32_t len = w_end - w_start;
    uint32_t mid = w_start + (len / 2);

    g_job.tasks = tasks;
    g_job.task_out = task_out;
    g_job.init_state = init_state;
    g_job.start_idx = mid;
    g_job.end_idx = (mutant_id == GNO_V66_MUTANT_SKIP_LAST_TASK && w_end > mid) ? (w_end - 1) : w_end;
    g_job.mutant_id = mutant_id;

    int next_epoch = atomic_load_explicit(&g_job_epoch, memory_order_relaxed) + 1;
    atomic_store_explicit(&g_job_epoch, next_epoch, memory_order_release);

    for (uint32_t i = w_start; i < mid; ++i) {
        task_out[tasks[i].task_id] = eval_task_core(&tasks[i], task_out, init_state, mutant_id);
    }

    while (atomic_load_explicit(&g_done_epoch, memory_order_acquire) < next_epoch) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }
}

static inline uint64_t zigzag_encode(int64_t v) {
    return ((uint64_t)v << 1) ^ (uint64_t)(v >> 63);
}

static inline int64_t zigzag_decode(uint64_t u) {
    return (int64_t)((u >> 1) ^ (~(u & 1ULL) + 1ULL));
}

static inline size_t write_varint(uint8_t *dst, uint64_t v, int32_t mutant_id) {
    size_t n = 0;
    while (v >= 0x80ULL) {
        uint8_t byte = (uint8_t)((v & 0x7FULL) | 0x80ULL);
        if (mutant_id == GNO_V66_MUTANT_BAD_VARINT && n == 0) {
            byte &= 0x7FU;
        }
        dst[n++] = byte;
        v >>= 7;
    }
    dst[n++] = (uint8_t)(v & 0x7FULL);
    return n;
}

static inline int read_varint(const uint8_t *src, size_t len, size_t *pos, uint64_t *out) {
    uint64_t v = 0;
    unsigned shift = 0;
    while (*pos < len && shift < 64) {
        uint8_t b = src[(*pos)++];
        v |= ((uint64_t)(b & 0x7FU)) << shift;
        if ((b & 0x80U) == 0) {
            *out = v;
            return 1;
        }
        shift += 7;
    }
    return 0;
}

static uint32_t encode_checkpoint(
    const uint64_t *prev,
    const uint64_t *curr,
    uint32_t num_words,
    int use_comp,
    int32_t mutant_id,
    uint8_t *buf,
    uint32_t *out_dirty
) {
    uint32_t dirty = 0;
    for (uint32_t i = 0; i < num_words; ++i) {
        if (curr[i] != prev[i]) dirty++;
    }
    *out_dirty = dirty;

    uint32_t magic = 0x474E3636U;
    memcpy(buf + 0, &magic, 4);
    buf[4] = (uint8_t)(use_comp ? 1 : 0);
    buf[5] = 0; buf[6] = 0; buf[7] = 0;
    memcpy(buf + 8, &num_words, 4);

    if (!use_comp) {
        memcpy(buf + 12, curr, (size_t)num_words * sizeof(uint64_t));
        return 12U + num_words * 8U;
    }

    memcpy(buf + 12, &dirty, 4);
    size_t pos = 16;
    uint32_t last_idx = 0;
    for (uint32_t i = 0; i < num_words; ++i) {
        if (curr[i] != prev[i]) {
            uint64_t gap = (uint64_t)(i - last_idx);
            int64_t delta = (int64_t)(curr[i] - prev[i]);
            pos += write_varint(buf + pos, gap, mutant_id);
            pos += write_varint(buf + pos, zigzag_encode(delta), mutant_id);
            last_idx = i;
        }
    }
    return (uint32_t)pos;
}

static int decode_checkpoint(
    const uint64_t *prev,
    const uint8_t *buf,
    uint32_t buf_len,
    uint64_t *decoded,
    uint32_t num_words
) {
    if (buf_len < 12) return 0;
    uint32_t magic = 0, hdr_words = 0;
    memcpy(&magic, buf + 0, 4);
    memcpy(&hdr_words, buf + 8, 4);
    if (magic != 0x474E3636U || hdr_words != num_words) return 0;

    uint8_t mode = buf[4];
    if (mode == 0) {
        if (buf_len != 12U + num_words * 8U) return 0;
        memcpy(decoded, buf + 12, (size_t)num_words * sizeof(uint64_t));
        return 1;
    }
    if (mode == 1) {
        if (buf_len < 16) return 0;
        memcpy(decoded, prev, (size_t)num_words * sizeof(uint64_t));
        uint32_t dirty = 0;
        memcpy(&dirty, buf + 12, 4);
        size_t pos = 16;
        uint32_t last_idx = 0;
        for (uint32_t d = 0; d < dirty; ++d) {
            uint64_t gap = 0, zz = 0;
            if (!read_varint(buf, buf_len, &pos, &gap)) return 0;
            if (!read_varint(buf, buf_len, &pos, &zz)) return 0;
            uint64_t idx64 = (uint64_t)last_idx + gap;
            if (idx64 >= num_words) return 0;
            uint32_t idx = (uint32_t)idx64;
            int64_t delta = zigzag_decode(zz);
            decoded[idx] = prev[idx] + (uint64_t)delta;
            last_idx = idx;
        }
        return (pos == buf_len) ? 1 : 0;
    }
    return 0;
}

int gno_v66_run_bench(
    const GnoV66Task *tasks,
    uint32_t num_tasks,
    const uint32_t *wave_offsets,
    uint32_t num_waves,
    const uint64_t *init_state,
    uint64_t *out_state,
    uint32_t num_words,
    const GnoV66Policy *policy,
    GnoV66Stats *out_stats
) {
    if (!tasks || !wave_offsets || !init_state || !out_state || !policy || !out_stats) {
        return -1;
    }
    memset(out_stats, 0, sizeof(*out_stats));

    uint64_t *task_out = (uint64_t *)calloc(num_tasks, sizeof(uint64_t));
    if (!task_out) return -2;

    if (policy->exec_mode == GNO_V66_MODE_DAG_WAVE_2T ||
        policy->exec_mode == GNO_V66_MODE_OPT_SPEC_2T ||
        policy->exec_mode == GNO_V66_MODE_HYBRID_ADAPT) {
        ensure_bg_worker();
    }

    uint64_t total_ops = 0;
    uint64_t recomp_tasks = 0;
    uint32_t par_waves = 0;
    uint32_t inl_waves = 0;
    int32_t mut = policy->mutant_id;

    double t0 = now_us();

    if (policy->exec_mode == GNO_V66_MODE_SEQ_REF) {
        for (uint32_t w = 0; w < num_waves; ++w) {
            uint32_t ws = wave_offsets[w];
            uint32_t we = wave_offsets[w + 1];
            inl_waves++;
            for (uint32_t i = ws; i < we; ++i) {
                task_out[tasks[i].task_id] = eval_task_core(&tasks[i], task_out, init_state, mut);
                total_ops++;
            }
        }
    } else if (policy->exec_mode == GNO_V66_MODE_DAG_WAVE_2T) {
        for (uint32_t w = 0; w < num_waves; ++w) {
            uint32_t ws = wave_offsets[w];
            uint32_t we = wave_offsets[w + 1];
            uint32_t len = we - ws;
            if (len >= 2 && g_bg_initialized) {
                par_waves++;
                dispatch_wave_2t(tasks, task_out, init_state, ws, we, mut);
            } else {
                inl_waves++;
                for (uint32_t i = ws; i < we; ++i) {
                    task_out[tasks[i].task_id] = eval_task_core(&tasks[i], task_out, init_state, mut);
                }
            }
            total_ops += len;
        }
    } else if (policy->exec_mode == GNO_V66_MODE_HYBRID_ADAPT) {
        uint32_t tau = policy->tau_wave;
        if (tau < 2) tau = 2;
        for (uint32_t w = 0; w < num_waves; ++w) {
            uint32_t ws = wave_offsets[w];
            uint32_t we = wave_offsets[w + 1];
            uint32_t len = we - ws;
            if (len >= tau && g_bg_initialized) {
                par_waves++;
                dispatch_wave_2t(tasks, task_out, init_state, ws, we, mut);
            } else {
                inl_waves++;
                for (uint32_t i = ws; i < we; ++i) {
                    task_out[tasks[i].task_id] = eval_task_core(&tasks[i], task_out, init_state, mut);
                }
            }
            total_ops += len;
        }
    } else if (policy->exec_mode == GNO_V66_MODE_OPT_SPEC_2T) {
        uint32_t chunk = policy->spec_chunk;
        if (chunk < 8) chunk = 8;
        uint32_t idx = 0;
        while (idx < num_tasks) {
            uint32_t end = idx + chunk;
            if (end > num_tasks) end = num_tasks;
            uint32_t len = end - idx;

            if (len >= 4 && g_bg_initialized) {
                par_waves++;
                dispatch_wave_2t(tasks, task_out, init_state, idx, end, mut);
            } else {
                inl_waves++;
                for (uint32_t i = idx; i < end; ++i) {
                    task_out[tasks[i].task_id] = eval_task_core(&tasks[i], task_out, init_state, mut);
                }
            }
            total_ops += len;

            for (uint32_t i = idx; i < end; ++i) {
                int32_t pa = tasks[i].parent_a;
                int32_t pb = tasks[i].parent_b;
                int hazard = 0;
                if (pa >= (int32_t)idx && pa < (int32_t)end) hazard = 1;
                if (pb >= (int32_t)idx && pb < (int32_t)end) hazard = 1;
                if (hazard) {
                    task_out[tasks[i].task_id] = eval_task_core(&tasks[i], task_out, init_state, mut);
                    total_ops++;
                    recomp_tasks++;
                }
            }
            idx = end;
        }
    } else {
        free(task_out);
        return -3;
    }

    memcpy(out_state, init_state, (size_t)num_words * sizeof(uint64_t));
    for (uint32_t i = 0; i < num_tasks; ++i) {
        uint32_t slot = tasks[i].state_slot;
        out_state[slot] ^= task_out[tasks[i].task_id];
    }

    double t1 = now_us();

    uint32_t dirty_cnt = 0;
    for (uint32_t i = 0; i < num_words; ++i) {
        if (out_state[i] != init_state[i]) dirty_cnt++;
    }
    double dirty_ratio = (num_words > 0) ? ((double)dirty_cnt / (double)num_words) : 0.0;

    int use_comp = 0;
    if (policy->comp_mode == GNO_V66_COMP_DELTA_VARINT) {
        use_comp = 1;
    } else if (policy->comp_mode == GNO_V66_COMP_ADAPTIVE) {
        use_comp = (dirty_ratio <= policy->tau_dirty) ? 1 : 0;
    }

    size_t max_buf = 16U + (size_t)num_words * 20U;
    uint8_t *ckpt_buf = (uint8_t *)malloc(max_buf);
    uint64_t *decoded = (uint64_t *)malloc((size_t)num_words * sizeof(uint64_t));
    if (!ckpt_buf || !decoded) {
        free(ckpt_buf);
        free(decoded);
        free(task_out);
        return -2;
    }

    double c0 = now_us();
    uint32_t dirty_out = 0;
    uint32_t ckpt_bytes = encode_checkpoint(
        init_state, out_state, num_words, use_comp, mut, ckpt_buf, &dirty_out
    );
    double c1 = now_us();

    int dec_ok = decode_checkpoint(init_state, ckpt_buf, ckpt_bytes, decoded, num_words);
    int rt_ok = (dec_ok && memcmp(decoded, out_state, (size_t)num_words * sizeof(uint64_t)) == 0) ? 1 : 0;

    out_stats->exec_us = t1 - t0;
    out_stats->ckpt_us = c1 - c0;
    out_stats->total_us = out_stats->exec_us + out_stats->ckpt_us;
    out_stats->total_exec_ops = total_ops;
    out_stats->recomputed_tasks = recomp_tasks;
    out_stats->parallel_waves = par_waves;
    out_stats->inline_waves = inl_waves;
    out_stats->ckpt_bytes = ckpt_bytes;
    out_stats->dirty_words = dirty_out;
    out_stats->used_compression = use_comp;
    out_stats->roundtrip_ok = rt_ok;
    out_stats->state_hash = fnv1a_hash64(out_state, num_words);

    free(ckpt_buf);
    free(decoded);
    free(task_out);
    return 0;
}
