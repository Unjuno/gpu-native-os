/*
 * GPU-Native OS v8.6 (GNO-DYNAMIC-PTR-COMPACT-TXN)
 * Hierarchical 64-Bit Slab-Bitmap Allocator, Generational 64-Bit Handle Indirection,
 * On-the-Fly Defragmenting Compaction & O(K_dirty) Differential Undo-Log Rollback
 * vs. Real POSIX Reference (malloc/free + pthread_mutex + full-heap snapshot)
 *
 * Compiles with: gcc -O3 -march=native -pthread -shared -fPIC gno_v86_dyn_mem_txn.c -o libgno_v86.so
 *
 * Modes:
 *   0 = posix_malloc_mutex_fullsnap  (Real malloc/free + pthread_mutex + full-heap snapshot rollback)
 *   1 = gno_bitmap_no_compact_fullsnap (64-bit slab bitmap + gen handles + full-slab snapshot, no compaction)
 *   2 = gno_bitmap_compact_undo      (64-bit slab bitmap + gen handles + indirection compaction + O(K_dirty) undo log)
 *   3 = gno_bitmap_no_compact_undo   (64-bit slab bitmap + gen handles + O(K_dirty) undo log, no compaction)
 */
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Each object payload is 8 x uint64_t = 64 bytes (1 exact cache line) */
#define LANE_WORDS 8

/* Event opcodes in deterministic trace */
#define OP_ALLOC     1
#define OP_FREE      2
#define OP_TXN_BEGIN 3
#define OP_WRITE     4
#define OP_TXN_COMMIT 5
#define OP_TXN_ABORT 6
#define OP_UAF_PROBE 7
#define OP_SWEEP     8
#define OP_COMPACT   9

typedef struct {
    int32_t op;
    int32_t arg0;    /* logical slot index in test harness table, or sweep count */
    uint64_t arg1;   /* write delta or seed */
} TraceEvent;

typedef struct {
    double elapsed_us;
    uint64_t final_digest;
    uint64_t sweep_digest;
    uint64_t ckpt_bytes;
    uint64_t gmem_bytes;
    uint32_t malloc_calls;
    uint32_t mutex_ops;
    uint32_t uaf_rejected;
    uint32_t aborts_rolled_back;
    uint32_t compactions_done;
    uint32_t live_peak;
} DynMemTxnResult;

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t make_handle(uint32_t gen, uint32_t idx) {
    return ((uint64_t)gen << 32) | (uint64_t)idx;
}

static inline uint32_t handle_gen(uint64_t h) { return (uint32_t)(h >> 32); }
static inline uint32_t handle_idx(uint64_t h) { return (uint32_t)(h & 0xFFFFFFFFU); }

static inline void mix_payload(uint64_t *dst, uint64_t delta) {
    const uint64_t A = 0x9E3779B97F4A7C15ULL;
    const uint64_t B = 0xBF58476D1CE4E5B9ULL;
    for (int j = 0; j < LANE_WORDS; ++j) {
        dst[j] = ((dst[j] ^ (delta + (uint64_t)j)) * A) + B;
    }
}

static inline uint64_t fnv_mix64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 0x100000001b3ULL;
    return h;
}

/* ============================================================================
 * Mode 0: Real POSIX Reference (malloc/free + pthread_mutex + full snapshot)
 * ============================================================================ */
typedef struct {
    uint64_t words[LANE_WORDS];
} PosixObj;

static int run_posix_ref(
    const TraceEvent *events,
    int32_t num_events,
    int32_t max_slots,
    DynMemTxnResult *out
) {
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    PosixObj **ptrs = (PosixObj **)calloc((size_t)max_slots, sizeof(PosixObj *));
    uint32_t *gens = (uint32_t *)calloc((size_t)max_slots, sizeof(uint32_t));
    uint64_t *saved_handles = (uint64_t *)calloc((size_t)max_slots, sizeof(uint64_t));
    uint64_t *snap_buf = (uint64_t *)malloc((size_t)max_slots * LANE_WORDS * sizeof(uint64_t));
    uint8_t *snap_live = (uint8_t *)malloc((size_t)max_slots);
    if (!ptrs || !gens || !saved_handles || !snap_buf || !snap_live) {
        free(ptrs); free(gens); free(saved_handles); free(snap_buf); free(snap_live);
        return -1;
    }

    uint64_t ckpt_bytes = 0, gmem_bytes = 0;
    uint32_t malloc_calls = 0, mutex_ops = 0, uaf_rejected = 0, aborts = 0, live = 0, live_peak = 0;
    uint64_t sweep_digest = 0xcbf29ce484222325ULL;

    double t0 = now_us();
    for (int32_t e = 0; e < num_events; ++e) {
        int32_t op = events[e].op;
        int32_t s = events[e].arg0;
        uint64_t v = events[e].arg1;

        if (op == OP_ALLOC) {
            pthread_mutex_lock(&mtx);
            mutex_ops++;
            if (ptrs[s]) {
                free(ptrs[s]);
                live--;
            }
            PosixObj *o = (PosixObj *)malloc(sizeof(PosixObj));
            malloc_calls++;
            gens[s]++;
            for (int j = 0; j < LANE_WORDS; ++j) o->words[j] = v + (uint64_t)j * 0x10001ULL;
            ptrs[s] = o;
            saved_handles[s] = make_handle(gens[s], (uint32_t)s);
            live++;
            if (live > live_peak) live_peak = live;
            gmem_bytes += 64;
            pthread_mutex_unlock(&mtx);
        } else if (op == OP_FREE) {
            pthread_mutex_lock(&mtx);
            mutex_ops++;
            if (ptrs[s]) {
                free(ptrs[s]);
                ptrs[s] = NULL;
                gens[s]++; /* invalidate handle */
                live--;
            }
            pthread_mutex_unlock(&mtx);
        } else if (op == OP_TXN_BEGIN) {
            pthread_mutex_lock(&mtx);
            mutex_ops++;
            /* Full-heap snapshot across all slots */
            for (int32_t i = 0; i < max_slots; ++i) {
                if (ptrs[i]) {
                    snap_live[i] = 1;
                    memcpy(snap_buf + (size_t)i * LANE_WORDS, ptrs[i]->words, 64);
                    ckpt_bytes += 64;
                } else {
                    snap_live[i] = 0;
                }
            }
            gmem_bytes += (uint64_t)max_slots * 64ULL;
            pthread_mutex_unlock(&mtx);
        } else if (op == OP_WRITE) {
            pthread_mutex_lock(&mtx);
            mutex_ops++;
            if (ptrs[s]) {
                mix_payload(ptrs[s]->words, v);
                gmem_bytes += 128;
            }
            pthread_mutex_unlock(&mtx);
        } else if (op == OP_TXN_COMMIT) {
            /* Nothing to undo */
        } else if (op == OP_TXN_ABORT) {
            pthread_mutex_lock(&mtx);
            mutex_ops++;
            for (int32_t i = 0; i < max_slots; ++i) {
                if (snap_live[i] && ptrs[i]) {
                    memcpy(ptrs[i]->words, snap_buf + (size_t)i * LANE_WORDS, 64);
                    gmem_bytes += 128;
                }
            }
            aborts++;
            pthread_mutex_unlock(&mtx);
        } else if (op == OP_UAF_PROBE) {
            pthread_mutex_lock(&mtx);
            mutex_ops++;
            uint64_t h = saved_handles[s];
            uint32_t g = handle_gen(h);
            if (!ptrs[s] || gens[s] != g) {
                uaf_rejected++;
            }
            pthread_mutex_unlock(&mtx);
        } else if (op == OP_SWEEP) {
            int32_t sweeps = (s > 0) ? s : 1;
            pthread_mutex_lock(&mtx);
            mutex_ops++;
            for (int32_t rep = 0; rep < sweeps; ++rep) {
                uint64_t acc = 0;
                for (int32_t i = 0; i < max_slots; ++i) {
                    if (ptrs[i]) {
                        const uint64_t *w = ptrs[i]->words;
                        acc += w[0] ^ w[1] ^ w[2] ^ w[3] ^ w[4] ^ w[5] ^ w[6] ^ w[7];
                        gmem_bytes += 64;
                    }
                }
                sweep_digest = fnv_mix64(sweep_digest, acc);
            }
            pthread_mutex_unlock(&mtx);
        } else if (op == OP_COMPACT) {
            /* POSIX malloc/free cannot relocate heap pointers transparently */
        }
    }
    double t1 = now_us();

    uint64_t final_h = 0xcbf29ce484222325ULL;
    for (int32_t i = 0; i < max_slots; ++i) {
        if (ptrs[i]) {
            for (int j = 0; j < LANE_WORDS; ++j) final_h = fnv_mix64(final_h, ptrs[i]->words[j]);
            free(ptrs[i]);
        } else {
            final_h = fnv_mix64(final_h, 0x55AA55AAULL ^ (uint64_t)i);
        }
    }

    pthread_mutex_destroy(&mtx);
    free(ptrs); free(gens); free(saved_handles); free(snap_buf); free(snap_live);

    out->elapsed_us = t1 - t0;
    out->final_digest = final_h;
    out->sweep_digest = sweep_digest;
    out->ckpt_bytes = ckpt_bytes;
    out->gmem_bytes = gmem_bytes;
    out->malloc_calls = malloc_calls;
    out->mutex_ops = mutex_ops;
    out->uaf_rejected = uaf_rejected;
    out->aborts_rolled_back = aborts;
    out->compactions_done = 0;
    out->live_peak = live_peak;
    return 0;
}

/* ============================================================================
 * Modes 1, 2, 3: GPU-Native 64-Bit Slab-Bitmap Allocator + Generational Handle
 * Indirection + Optional On-the-Fly Compaction + O(K_dirty) Differential Undo Log
 * ============================================================================ */
typedef struct {
    int32_t phys_idx;
    uint64_t old_words[LANE_WORDS];
} UndoEntry;

static inline int32_t bitmap_alloc_slot(uint64_t *free_bm, int32_t num_words, int32_t cap) {
    for (int32_t w = 0; w < num_words; ++w) {
        uint64_t mask = free_bm[w];
        if (mask != 0ULL) {
            int bit = __builtin_ctzll(mask);
            int32_t idx = (w << 6) + bit;
            if (idx < cap) {
                free_bm[w] = mask & ~(1ULL << bit);
                return idx;
            }
        }
    }
    return -1;
}

static inline void bitmap_free_slot(uint64_t *free_bm, int32_t phys_idx) {
    free_bm[phys_idx >> 6] |= (1ULL << (phys_idx & 63));
}

static int run_gno_engine(
    const TraceEvent *events,
    int32_t num_events,
    int32_t max_slots,
    int32_t mode, /* 1=no_compact_fullsnap, 2=compact_undo, 3=no_compact_undo */
    DynMemTxnResult *out
) {
    const int use_compact = (mode == 2);
    const int use_undo = (mode == 2 || mode == 3);

    int32_t bm_words = (max_slots + 63) / 64;
    uint64_t *free_bm = (uint64_t *)malloc((size_t)bm_words * sizeof(uint64_t));
    uint64_t *slab = (uint64_t *)aligned_alloc(64, (size_t)max_slots * LANE_WORDS * sizeof(uint64_t));
    int32_t *h2p = (int32_t *)malloc((size_t)max_slots * sizeof(int32_t));      /* handle -> phys */
    int32_t *p2h = (int32_t *)malloc((size_t)max_slots * sizeof(int32_t));      /* phys -> handle */
    uint32_t *gens = (uint32_t *)calloc((size_t)max_slots, sizeof(uint32_t));
    uint64_t *saved_handles = (uint64_t *)calloc((size_t)max_slots, sizeof(uint64_t));

    uint64_t *snap_slab = use_undo ? NULL : (uint64_t *)aligned_alloc(64, (size_t)max_slots * LANE_WORDS * sizeof(uint64_t));
    UndoEntry *undo_log = use_undo ? (UndoEntry *)malloc((size_t)max_slots * sizeof(UndoEntry)) : NULL;
    uint64_t *dirty_bm = use_undo ? (uint64_t *)calloc((size_t)bm_words, sizeof(uint64_t)) : NULL;

    if (!free_bm || !slab || !h2p || !p2h || !gens || !saved_handles ||
        (!use_undo && !snap_slab) || (use_undo && (!undo_log || !dirty_bm))) {
        free(free_bm); free(slab); free(h2p); free(p2h); free(gens); free(saved_handles);
        free(snap_slab); free(undo_log); free(dirty_bm);
        return -1;
    }

    memset(free_bm, 0xFF, (size_t)bm_words * sizeof(uint64_t));
    for (int32_t i = 0; i < max_slots; ++i) {
        h2p[i] = -1;
        p2h[i] = -1;
    }

    uint64_t ckpt_bytes = 0, gmem_bytes = 0;
    uint32_t uaf_rejected = 0, aborts = 0, compactions = 0, live = 0, live_peak = 0;
    int32_t high_water = 0; /* highest allocated physical index + 1 */
    int32_t undo_len = 0;
    uint64_t sweep_digest = 0xcbf29ce484222325ULL;

    double t0 = now_us();
    for (int32_t e = 0; e < num_events; ++e) {
        int32_t op = events[e].op;
        int32_t s = events[e].arg0;
        uint64_t v = events[e].arg1;

        if (op == OP_ALLOC) {
            if (h2p[s] >= 0) {
                int32_t old_p = h2p[s];
                bitmap_free_slot(free_bm, old_p);
                p2h[old_p] = -1;
                h2p[s] = -1;
                live--;
            }
            int32_t p = bitmap_alloc_slot(free_bm, bm_words, max_slots);
            if (p >= 0) {
                h2p[s] = p;
                p2h[p] = s;
                gens[s]++;
                saved_handles[s] = make_handle(gens[s], (uint32_t)s);
                uint64_t *dst = slab + (size_t)p * LANE_WORDS;
                for (int j = 0; j < LANE_WORDS; ++j) dst[j] = v + (uint64_t)j * 0x10001ULL;
                live++;
                if (live > live_peak) live_peak = live;
                if (p + 1 > high_water) high_water = p + 1;
                gmem_bytes += 64;
            }
        } else if (op == OP_FREE) {
            int32_t p = h2p[s];
            if (p >= 0) {
                bitmap_free_slot(free_bm, p);
                p2h[p] = -1;
                h2p[s] = -1;
                gens[s]++; /* bump generation -> invalidates all stale handles */
                live--;
            }
        } else if (op == OP_TXN_BEGIN) {
            if (use_undo) {
                undo_len = 0;
                memset(dirty_bm, 0, (size_t)bm_words * sizeof(uint64_t));
            } else {
                size_t bytes = (size_t)high_water * 64ULL;
                if (bytes > 0) {
                    memcpy(snap_slab, slab, bytes);
                    ckpt_bytes += bytes;
                    gmem_bytes += bytes * 2ULL;
                }
            }
        } else if (op == OP_WRITE) {
            int32_t p = h2p[s];
            if (p >= 0) {
                uint64_t *dst = slab + (size_t)p * LANE_WORDS;
                if (use_undo) {
                    uint64_t bit = 1ULL << (p & 63);
                    if ((dirty_bm[p >> 6] & bit) == 0ULL) {
                        dirty_bm[p >> 6] |= bit;
                        undo_log[undo_len].phys_idx = p;
                        memcpy(undo_log[undo_len].old_words, dst, 64);
                        undo_len++;
                        ckpt_bytes += 64;
                        gmem_bytes += 64;
                    }
                }
                mix_payload(dst, v);
                gmem_bytes += 128;
            }
        } else if (op == OP_TXN_COMMIT) {
            undo_len = 0;
        } else if (op == OP_TXN_ABORT) {
            if (use_undo) {
                for (int32_t k = undo_len - 1; k >= 0; --k) {
                    int32_t p = undo_log[k].phys_idx;
                    memcpy(slab + (size_t)p * LANE_WORDS, undo_log[k].old_words, 64);
                    gmem_bytes += 128;
                }
                undo_len = 0;
            } else {
                size_t bytes = (size_t)high_water * 64ULL;
                if (bytes > 0) {
                    memcpy(slab, snap_slab, bytes);
                    gmem_bytes += bytes * 2ULL;
                }
            }
            aborts++;
        } else if (op == OP_UAF_PROBE) {
            uint64_t h = saved_handles[s];
            uint32_t g = handle_gen(h);
            uint32_t idx = handle_idx(h);
            if (idx >= (uint32_t)max_slots || h2p[idx] < 0 || gens[idx] != g) {
                uaf_rejected++;
            }
        } else if (op == OP_COMPACT) {
            if (use_compact && high_water > (int32_t)live) {
                /* In-place two-pointer defragmenting compaction via handle indirection!
                 * Packs all live payloads tightly into [0, live) while preserving handles. */
                int32_t left = 0;
                int32_t right = high_water - 1;
                while (left < right) {
                    while (left < right && p2h[left] >= 0) left++;
                    while (left < right && p2h[right] < 0) right--;
                    if (left < right) {
                        int32_t h_id = p2h[right];
                        memcpy(slab + (size_t)left * LANE_WORDS, slab + (size_t)right * LANE_WORDS, 64);
                        p2h[left] = h_id;
                        p2h[right] = -1;
                        h2p[h_id] = left;
                        gmem_bytes += 128;
                        left++;
                        right--;
                    }
                }
                /* Rebuild free bitmap in O(bm_words): [0, live) occupied, [live, max_slots) free */
                memset(free_bm, 0xFF, (size_t)bm_words * sizeof(uint64_t));
                int32_t full_w = (int32_t)(live >> 6);
                if (full_w > 0) memset(free_bm, 0, (size_t)full_w * sizeof(uint64_t));
                int rem_bits = (int)(live & 63U);
                if (rem_bits > 0 && full_w < bm_words) {
                    free_bm[full_w] &= ~((1ULL << rem_bits) - 1ULL);
                }
                high_water = (int32_t)live;
                compactions++;
            }
        } else if (op == OP_SWEEP) {
            int32_t sweeps = (s > 0) ? s : 1;
            int32_t scan_lim = high_water;
            for (int32_t rep = 0; rep < sweeps; ++rep) {
                uint64_t acc = 0;
                if (use_compact && high_water == (int32_t)live) {
                    /* Dense branchless cache-line sweep over compacted [0, live)! */
                    for (int32_t p = 0; p < scan_lim; ++p) {
                        const uint64_t *w = slab + (size_t)p * LANE_WORDS;
                        acc += w[0] ^ w[1] ^ w[2] ^ w[3] ^ w[4] ^ w[5] ^ w[6] ^ w[7];
                    }
                    gmem_bytes += (uint64_t)scan_lim * 64ULL;
                } else {
                    /* Sparse scan across fragmented [0, high_water) */
                    for (int32_t p = 0; p < scan_lim; ++p) {
                        if (p2h[p] >= 0) {
                            const uint64_t *w = slab + (size_t)p * LANE_WORDS;
                            acc += w[0] ^ w[1] ^ w[2] ^ w[3] ^ w[4] ^ w[5] ^ w[6] ^ w[7];
                        }
                    }
                    /* Fragmented scan still touches metadata + sparse cache lines across high_water */
                    gmem_bytes += (uint64_t)scan_lim * 64ULL;
                }
                sweep_digest = fnv_mix64(sweep_digest, acc);
            }
        }
    }
    double t1 = now_us();

    /* Canonical logical-slot-ordered digest (invariant to physical relocation!) */
    uint64_t final_h = 0xcbf29ce484222325ULL;
    for (int32_t i = 0; i < max_slots; ++i) {
        int32_t p = h2p[i];
        if (p >= 0) {
            const uint64_t *w = slab + (size_t)p * LANE_WORDS;
            for (int j = 0; j < LANE_WORDS; ++j) final_h = fnv_mix64(final_h, w[j]);
        } else {
            final_h = fnv_mix64(final_h, 0x55AA55AAULL ^ (uint64_t)i);
        }
    }

    free(free_bm); free(slab); free(h2p); free(p2h); free(gens); free(saved_handles);
    free(snap_slab); free(undo_log); free(dirty_bm);

    out->elapsed_us = t1 - t0;
    out->final_digest = final_h;
    out->sweep_digest = sweep_digest;
    out->ckpt_bytes = ckpt_bytes;
    out->gmem_bytes = gmem_bytes;
    out->malloc_calls = 0;
    out->mutex_ops = 0;
    out->uaf_rejected = uaf_rejected;
    out->aborts_rolled_back = aborts;
    out->compactions_done = compactions;
    out->live_peak = live_peak;
    return 0;
}

int gno_v86_run_trace(
    const TraceEvent *events,
    int32_t num_events,
    int32_t max_slots,
    int32_t mode,
    DynMemTxnResult *out
) {
    if (!events || num_events <= 0 || max_slots <= 0 || !out) return -1;
    if (mode == 0) return run_posix_ref(events, num_events, max_slots, out);
    if (mode >= 1 && mode <= 3) return run_gno_engine(events, num_events, max_slots, mode, out);
    return -2;
}
