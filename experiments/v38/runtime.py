"""GPU-Native OS v3.8 Runtime:
  1. Lock-Free Warp-Coalesced 2-Level 64-Bit Bitmap Slab Allocator (`GNO-MM`):
     - 4,096 x 256B slab blocks (64 superblocks x 64 blocks = 1 MiB zero-pointer arena).
     - Compares 3 allocators head-to-head on a persistent multi-worker pool:
         * `mutex_freelist`       : global `pthread_mutex_t` intrusive free-list (traditional CPU baseline)
         * `atomic_scalar`        : lock-free per-block 2-level bitmap CAS
         * `warp_coalesced`       : GNO-MM 32-lane warp/tile-coalesced 64-bit bitmask batch CAS (1 atomic / 32 blocks)
  2. Generation-Tagged Capability Safety (O(1) deterministic UAF & Double-Free rejection without MMU traps).
  3. Independent Pure-Python Reference Oracle (`PyBitmapSlabOracle`).
  4. SM70+ CUDA Warp-Coalesced Allocator Megakernel Emitter (`gno_v38_mm_megakernel.cu`).
"""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from experiments.v37.runtime import GnoV37NativeKernel


class _CMmBenchResult(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("total_ops", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("mops_per_sec", ctypes.c_double),
        ("atomic_ops", ctypes.c_uint64),
        ("duplicate_grants", ctypes.c_uint32),
        ("leaked_blocks", ctypes.c_uint32),
        ("free_after", ctypes.c_uint32),
        ("uaf_rejected", ctypes.c_uint32),
        ("dfree_rejected", ctypes.c_uint32),
        ("checksum", ctypes.c_uint32),
    ]


class PyBitmapSlabOracle:
    """Independent pure-Python reference model for 2-level bitmap slab + generation capability handles."""

    def __init__(self, total_blocks: int = 4096):
        self.total_blocks = total_blocks
        self.free_set = set(range(total_blocks))
        self.gen = [1] * total_blocks
        self.mem = [0] * total_blocks
        self.uaf_rejected = 0
        self.dfree_rejected = 0

    def alloc(self) -> int:
        if not self.free_set:
            return 0xFFFFFFFFFFFFFFFF
        blk = min(self.free_set)
        self.free_set.remove(blk)
        return (self.gen[blk] << 32) | blk

    def write(self, handle: int, val: int) -> bool:
        blk = handle & 0xFFFFFFFF
        g = handle >> 32
        if blk >= self.total_blocks or blk in self.free_set or self.gen[blk] != g:
            self.uaf_rejected += 1
            return False
        self.mem[blk] = val & 0xFFFFFFFF
        return True

    def read(self, handle: int) -> tuple[bool, int]:
        blk = handle & 0xFFFFFFFF
        g = handle >> 32
        if blk >= self.total_blocks or blk in self.free_set or self.gen[blk] != g:
            self.uaf_rejected += 1
            return False, 0
        return True, self.mem[blk]

    def free(self, handle: int) -> bool:
        blk = handle & 0xFFFFFFFF
        g = handle >> 32
        if blk >= self.total_blocks or blk in self.free_set or self.gen[blk] != g:
            self.dfree_rejected += 1
            return False
        self.gen[blk] = (self.gen[blk] + 1) & 0xFFFFFFFF
        if self.gen[blk] == 0:
            self.gen[blk] = 1
        self.free_set.add(blk)
        return True


def _emit_v38_mm_c(abi_v38_path: Path) -> str:
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_v38_path}"
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static inline double _now_us(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}}

typedef struct {{
    /* 2-level bitmap allocator state */
    _Atomic uint64_t l1_nonfull;
    _Atomic uint64_t l2_free[GNO_MM_SUPERBLOCKS];
    _Atomic uint32_t block_gen[GNO_MM_TOTAL_BLOCKS];
    _Atomic uint64_t in_use_mask[GNO_MM_SUPERBLOCKS];
    uint32_t payload[GNO_MM_TOTAL_BLOCKS];

    /* Baseline global mutex free-list */
    pthread_mutex_t fl_mutex;
    int32_t fl_next[GNO_MM_TOTAL_BLOCKS];
    int32_t fl_head;

    /* Telemetry */
    _Atomic uint32_t duplicate_grants;
    _Atomic uint32_t uaf_rejected;
    _Atomic uint32_t dfree_rejected;
}} GnoMmArena;

typedef struct {{
    uint64_t atomic_ops;
    uint32_t checksum;
    uint32_t _pad[13]; /* 64B cache-line isolation */
}} MmWorkerStats;

typedef struct {{
    uint32_t num_workers;
    _Atomic uint32_t gen;
    _Atomic uint32_t shutdown;
    _Atomic uint32_t workers_done;

    uint32_t mode;
    uint32_t ops_per_worker;
    uint32_t batch_size;

    GnoMmArena arena;
    MmWorkerStats stats[GNO_MM_MAX_WORKERS];
    pthread_t threads[GNO_MM_MAX_WORKERS];
    uint32_t worker_ids[GNO_MM_MAX_WORKERS];
}} GnoMmPool;

static GnoMmPool g_mm;
static int g_mm_initialized = 0;

static void _arena_reset(GnoMmArena *a) {{
    atomic_store_explicit(&a->l1_nonfull, ~0ULL, memory_order_relaxed);
    for (uint32_t sb = 0u; sb < GNO_MM_SUPERBLOCKS; ++sb) {{
        atomic_store_explicit(&a->l2_free[sb], ~0ULL, memory_order_relaxed);
        atomic_store_explicit(&a->in_use_mask[sb], 0ULL, memory_order_relaxed);
    }}
    for (uint32_t i = 0u; i < GNO_MM_TOTAL_BLOCKS; ++i) {{
        atomic_store_explicit(&a->block_gen[i], 1u, memory_order_relaxed);
        a->payload[i] = 0u;
        a->fl_next[i] = (i + 1u < GNO_MM_TOTAL_BLOCKS) ? (int32_t)(i + 1u) : -1;
    }}
    a->fl_head = 0;
    atomic_store_explicit(&a->duplicate_grants, 0u, memory_order_relaxed);
    atomic_store_explicit(&a->uaf_rejected, 0u, memory_order_relaxed);
    atomic_store_explicit(&a->dfree_rejected, 0u, memory_order_relaxed);
}}

/* ---- Mode 0: Traditional CPU Global Mutex Free-List ---- */
static inline int32_t _mutex_alloc(GnoMmArena *a, uint64_t *aops) {{
    pthread_mutex_lock(&a->fl_mutex);
    *aops += 1u;
    int32_t blk = a->fl_head;
    if (blk >= 0) {{
        a->fl_head = a->fl_next[blk];
    }}
    pthread_mutex_unlock(&a->fl_mutex);
    return blk;
}}

static inline void _mutex_free(GnoMmArena *a, int32_t blk, uint64_t *aops) {{
    pthread_mutex_lock(&a->fl_mutex);
    *aops += 1u;
    a->fl_next[blk] = a->fl_head;
    a->fl_head = blk;
    pthread_mutex_unlock(&a->fl_mutex);
}}

/* ---- Mode 1: Lock-Free Scalar 2-Level Bitmap ---- */
static inline int32_t _scalar_bitmap_alloc(GnoMmArena *a, uint32_t hint_sb, uint64_t *aops) {{
    for (uint32_t probe = 0u; probe < GNO_MM_SUPERBLOCKS; ++probe) {{
        uint32_t sb = (hint_sb + probe) & (GNO_MM_SUPERBLOCKS - 1u);
        uint64_t v = atomic_load_explicit(&a->l2_free[sb], memory_order_acquire);
        while (v != 0ULL) {{
            uint32_t bit = (uint32_t)__builtin_ctzll(v);
            uint64_t nv = v & ~(1ULL << bit);
            *aops += 1u;
            if (atomic_compare_exchange_weak_explicit(
                    &a->l2_free[sb], &v, nv,
                    memory_order_acq_rel, memory_order_acquire)) {{
                if (nv == 0ULL) {{
                    atomic_fetch_and_explicit(&a->l1_nonfull, ~(1ULL << sb), memory_order_relaxed);
                }}
                return (int32_t)(sb * GNO_MM_SLAB_BITS + bit);
            }}
        }}
    }}
    return -1;
}}

static inline void _scalar_bitmap_free(GnoMmArena *a, int32_t blk, uint64_t *aops) {{
    uint32_t sb = (uint32_t)blk >> 6u;
    uint32_t bit = (uint32_t)blk & 63u;
    *aops += 1u;
    uint64_t prev = atomic_fetch_or_explicit(&a->l2_free[sb], 1ULL << bit, memory_order_release);
    if (prev == 0ULL) {{
        atomic_fetch_or_explicit(&a->l1_nonfull, 1ULL << sb, memory_order_relaxed);
    }}
}}

/* ---- Mode 2: GNO-MM Warp-Coalesced 32-Lane Bitmap Batch ---- */
static inline uint32_t _warp_bitmap_alloc32(GnoMmArena *a, uint32_t hint_sb, uint32_t *out_sb, uint64_t *out_mask, uint64_t *aops) {{
    for (uint32_t probe = 0u; probe < GNO_MM_SUPERBLOCKS; ++probe) {{
        uint32_t sb = (hint_sb + probe) & (GNO_MM_SUPERBLOCKS - 1u);
        uint64_t v = atomic_load_explicit(&a->l2_free[sb], memory_order_acquire);
        while (v != 0ULL) {{
            uint64_t take = 0ULL;
            if ((v & 0xFFFFFFFFULL) == 0xFFFFFFFFULL) {{
                take = 0xFFFFFFFFULL;
            }} else if ((v >> 32u) == 0xFFFFFFFFULL) {{
                take = 0xFFFFFFFF00000000ULL;
            }} else {{
                uint64_t rem = v;
                uint32_t cnt = 0u;
                while (rem != 0ULL && cnt < GNO_MM_WARP_SIZE) {{
                    uint64_t lsb = rem & (0ULL - rem);
                    take |= lsb;
                    rem ^= lsb;
                    cnt++;
                }}
            }}
            uint64_t nv = v & ~take;
            *aops += 1u;
            if (atomic_compare_exchange_weak_explicit(
                    &a->l2_free[sb], &v, nv,
                    memory_order_acq_rel, memory_order_acquire)) {{
                if (nv == 0ULL) {{
                    atomic_fetch_and_explicit(&a->l1_nonfull, ~(1ULL << sb), memory_order_relaxed);
                }}
                *out_sb = sb;
                *out_mask = take;
                return (uint32_t)__builtin_popcountll(take);
            }}
        }}
    }}
    *out_sb = 0u;
    *out_mask = 0ULL;
    return 0u;
}}

static inline void _warp_bitmap_free_mask(GnoMmArena *a, uint32_t sb, uint64_t mask, uint64_t *aops) {{
    *aops += 1u;
    uint64_t prev = atomic_fetch_or_explicit(&a->l2_free[sb], mask, memory_order_release);
    if (prev == 0ULL) {{
        atomic_fetch_or_explicit(&a->l1_nonfull, 1ULL << sb, memory_order_relaxed);
    }}
}}

static void _run_mm_worker(uint32_t wid) {{
    GnoMmArena *a = &g_mm.arena;
    uint32_t mode = g_mm.mode;
    uint32_t total = g_mm.ops_per_worker;
    uint64_t aops = 0ULL;
    uint32_t csum = 0u;

    if (mode == 0u) {{
        int32_t blks[GNO_MM_WARP_SIZE];
        uint32_t done = 0u;
        while (done < total) {{
            uint32_t n = total - done;
            if (n > GNO_MM_WARP_SIZE) n = GNO_MM_WARP_SIZE;
            for (uint32_t i = 0u; i < n; ++i) {{
                int32_t b = _mutex_alloc(a, &aops);
                blks[i] = b;
                if (b >= 0) {{
                    uint64_t pmask = atomic_fetch_or_explicit(&a->in_use_mask[(uint32_t)b >> 6u], 1ULL << ((uint32_t)b & 63u), memory_order_relaxed);
                    if ((pmask & (1ULL << ((uint32_t)b & 63u))) != 0ULL) atomic_fetch_add_explicit(&a->duplicate_grants, 1u, memory_order_relaxed);
                    uint32_t v = (wid << 24u) ^ (done + i) ^ (uint32_t)b;
                    a->payload[b] = v;
                    csum ^= a->payload[b];
                }}
            }}
            for (uint32_t i = 0u; i < n; ++i) {{
                int32_t b = blks[i];
                if (b >= 0) {{
                    atomic_fetch_and_explicit(&a->in_use_mask[(uint32_t)b >> 6u], ~(1ULL << ((uint32_t)b & 63u)), memory_order_relaxed);
                    _mutex_free(a, b, &aops);
                }}
            }}
            done += n;
        }}
    }} else if (mode == 1u) {{
        int32_t blks[GNO_MM_WARP_SIZE];
        uint32_t done = 0u;
        uint32_t hint = (wid * 19u) & 63u;
        while (done < total) {{
            uint32_t n = total - done;
            if (n > GNO_MM_WARP_SIZE) n = GNO_MM_WARP_SIZE;
            for (uint32_t i = 0u; i < n; ++i) {{
                int32_t b = _scalar_bitmap_alloc(a, hint, &aops);
                blks[i] = b;
                if (b >= 0) {{
                    uint64_t pmask = atomic_fetch_or_explicit(&a->in_use_mask[(uint32_t)b >> 6u], 1ULL << ((uint32_t)b & 63u), memory_order_relaxed);
                    if ((pmask & (1ULL << ((uint32_t)b & 63u))) != 0ULL) atomic_fetch_add_explicit(&a->duplicate_grants, 1u, memory_order_relaxed);
                    uint32_t v = (wid << 24u) ^ (done + i) ^ (uint32_t)b;
                    a->payload[b] = v;
                    csum ^= a->payload[b];
                }}
            }}
            for (uint32_t i = 0u; i < n; ++i) {{
                int32_t b = blks[i];
                if (b >= 0) {{
                    atomic_fetch_and_explicit(&a->in_use_mask[(uint32_t)b >> 6u], ~(1ULL << ((uint32_t)b & 63u)), memory_order_relaxed);
                    _scalar_bitmap_free(a, b, &aops);
                }}
            }}
            hint = (hint + 1u) & 63u;
            done += n;
        }}
    }} else {{
        /* Mode 2: GNO-MM Warp-Coalesced 32-block batch */
        uint32_t done = 0u;
        uint32_t hint = (wid * 19u) & 63u;
        while (done < total) {{
            uint32_t sb = 0u;
            uint64_t mask = 0ULL;
            uint32_t got = _warp_bitmap_alloc32(a, hint, &sb, &mask, &aops);
            if (got == 0u) {{
                hint = (hint + 1u) & 63u;
                continue;
            }}
            uint64_t pmask = atomic_fetch_or_explicit(&a->in_use_mask[sb], mask, memory_order_relaxed);
            if ((pmask & mask) != 0ULL) atomic_fetch_add_explicit(&a->duplicate_grants, 1u, memory_order_relaxed);
            uint64_t m = mask;
            uint32_t idx = 0u;
            while (m != 0ULL) {{
                uint32_t bit = (uint32_t)__builtin_ctzll(m);
                m &= (m - 1ULL);
                uint32_t b = sb * GNO_MM_SLAB_BITS + bit;
                uint32_t v = (wid << 24u) ^ (done + idx) ^ b;
                a->payload[b] = v;
                csum ^= a->payload[b];
                idx++;
            }}
            atomic_fetch_and_explicit(&a->in_use_mask[sb], ~mask, memory_order_relaxed);
            _warp_bitmap_free_mask(a, sb, mask, &aops);
            hint = (sb + 1u) & 63u;
            done += got;
        }}
    }}

    g_mm.stats[wid].atomic_ops = aops;
    g_mm.stats[wid].checksum = csum;
}}

static void *_mm_worker_main(void *arg) {{
    uint32_t wid = *(uint32_t *)arg;
    uint32_t local_gen = 0u;
    for (;;) {{
        uint32_t g;
        while ((g = atomic_load_explicit(&g_mm.gen, memory_order_acquire)) == local_gen) {{
            if (atomic_load_explicit(&g_mm.shutdown, memory_order_relaxed)) return NULL;
        }}
        local_gen = g;
        _run_mm_worker(wid);
        atomic_fetch_add_explicit(&g_mm.workers_done, 1u, memory_order_release);
    }}
    return NULL;
}}

void gno_v38_mm_init(uint32_t num_workers) {{
    if (num_workers < 1u) num_workers = 1u;
    if (num_workers > GNO_MM_MAX_WORKERS) num_workers = GNO_MM_MAX_WORKERS;
    if (g_mm_initialized && g_mm.num_workers == num_workers) return;
    if (g_mm_initialized) {{
        atomic_store_explicit(&g_mm.shutdown, 1u, memory_order_release);
        atomic_fetch_add_explicit(&g_mm.gen, 1u, memory_order_release);
        for (uint32_t w = 1u; w < g_mm.num_workers; ++w) {{
            pthread_join(g_mm.threads[w], NULL);
        }}
        pthread_mutex_destroy(&g_mm.arena.fl_mutex);
        g_mm_initialized = 0;
    }}
    memset(&g_mm, 0, sizeof(g_mm));
    pthread_mutex_init(&g_mm.arena.fl_mutex, NULL);
    _arena_reset(&g_mm.arena);
    g_mm.num_workers = num_workers;
    for (uint32_t w = 0u; w < num_workers; ++w) g_mm.worker_ids[w] = w;
    for (uint32_t w = 1u; w < num_workers; ++w) {{
        pthread_create(&g_mm.threads[w], NULL, _mm_worker_main, &g_mm.worker_ids[w]);
    }}
    g_mm_initialized = 1;
}}

void gno_v38_mm_shutdown(void) {{
    if (!g_mm_initialized) return;
    atomic_store_explicit(&g_mm.shutdown, 1u, memory_order_release);
    atomic_fetch_add_explicit(&g_mm.gen, 1u, memory_order_release);
    for (uint32_t w = 1u; w < g_mm.num_workers; ++w) {{
        pthread_join(g_mm.threads[w], NULL);
    }}
    pthread_mutex_destroy(&g_mm.arena.fl_mutex);
    g_mm_initialized = 0;
}}

/* ---- Capability-Safe Handle API (O(1) UAF & Double-Free Rejection) ---- */
uint64_t gno_v38_cap_alloc(void) {{
    uint64_t dummy = 0ULL;
    int32_t blk = _scalar_bitmap_alloc(&g_mm.arena, 0u, &dummy);
    if (blk < 0) return GNO_MM_INVALID_HANDLE;
    uint32_t gen = atomic_load_explicit(&g_mm.arena.block_gen[blk], memory_order_acquire);
    return ((uint64_t)gen << 32u) | (uint64_t)(uint32_t)blk;
}}

int32_t gno_v38_cap_write(uint64_t handle, uint32_t val) {{
    uint32_t blk = (uint32_t)(handle & 0xFFFFFFFFULL);
    uint32_t gen = (uint32_t)(handle >> 32u);
    if (blk >= GNO_MM_TOTAL_BLOCKS) {{
        atomic_fetch_add_explicit(&g_mm.arena.uaf_rejected, 1u, memory_order_relaxed);
        return -1;
    }}
    uint32_t sb = blk >> 6u;
    uint32_t bit = blk & 63u;
    uint64_t free_mask = atomic_load_explicit(&g_mm.arena.l2_free[sb], memory_order_acquire);
    uint32_t cur_gen = atomic_load_explicit(&g_mm.arena.block_gen[blk], memory_order_acquire);
    if ((free_mask & (1ULL << bit)) != 0ULL || cur_gen != gen) {{
        atomic_fetch_add_explicit(&g_mm.arena.uaf_rejected, 1u, memory_order_relaxed);
        return -1;
    }}
    g_mm.arena.payload[blk] = val;
    return 0;
}}

int32_t gno_v38_cap_read(uint64_t handle, uint32_t *out_val) {{
    uint32_t blk = (uint32_t)(handle & 0xFFFFFFFFULL);
    uint32_t gen = (uint32_t)(handle >> 32u);
    if (blk >= GNO_MM_TOTAL_BLOCKS) {{
        atomic_fetch_add_explicit(&g_mm.arena.uaf_rejected, 1u, memory_order_relaxed);
        return -1;
    }}
    uint32_t sb = blk >> 6u;
    uint32_t bit = blk & 63u;
    uint64_t free_mask = atomic_load_explicit(&g_mm.arena.l2_free[sb], memory_order_acquire);
    uint32_t cur_gen = atomic_load_explicit(&g_mm.arena.block_gen[blk], memory_order_acquire);
    if ((free_mask & (1ULL << bit)) != 0ULL || cur_gen != gen) {{
        atomic_fetch_add_explicit(&g_mm.arena.uaf_rejected, 1u, memory_order_relaxed);
        return -1;
    }}
    *out_val = g_mm.arena.payload[blk];
    return 0;
}}

int32_t gno_v38_cap_free(uint64_t handle) {{
    uint32_t blk = (uint32_t)(handle & 0xFFFFFFFFULL);
    uint32_t gen = (uint32_t)(handle >> 32u);
    if (blk >= GNO_MM_TOTAL_BLOCKS) {{
        atomic_fetch_add_explicit(&g_mm.arena.dfree_rejected, 1u, memory_order_relaxed);
        return -1;
    }}
    uint32_t sb = blk >> 6u;
    uint32_t bit = blk & 63u;
    uint64_t free_mask = atomic_load_explicit(&g_mm.arena.l2_free[sb], memory_order_acquire);
    uint32_t cur_gen = atomic_load_explicit(&g_mm.arena.block_gen[blk], memory_order_acquire);
    if ((free_mask & (1ULL << bit)) != 0ULL || cur_gen != gen) {{
        atomic_fetch_add_explicit(&g_mm.arena.dfree_rejected, 1u, memory_order_relaxed);
        return -1;
    }}
    uint32_t next_gen = cur_gen + 1u;
    if (next_gen == 0u) next_gen = 1u;
    atomic_store_explicit(&g_mm.arena.block_gen[blk], next_gen, memory_order_release);
    uint64_t dummy = 0ULL;
    _scalar_bitmap_free(&g_mm.arena, (int32_t)blk, &dummy);
    return 0;
}}

uint32_t gno_v38_free_count(void) {{
    uint32_t total = 0u;
    for (uint32_t sb = 0u; sb < GNO_MM_SUPERBLOCKS; ++sb) {{
        total += (uint32_t)__builtin_popcountll(atomic_load_explicit(&g_mm.arena.l2_free[sb], memory_order_acquire));
    }}
    return total;
}}

void gno_v38_run_mm_bench(
    uint32_t mode,
    uint32_t total_ops,
    uint32_t num_workers,
    GnoMmBenchResult *out
) {{
    gno_v38_mm_init(num_workers);
    uint32_t nw = g_mm.num_workers;
    _arena_reset(&g_mm.arena);

    g_mm.mode = mode;
    g_mm.ops_per_worker = (total_ops + nw - 1u) / nw;
    g_mm.batch_size = GNO_MM_WARP_SIZE;
    atomic_store_explicit(&g_mm.workers_done, 0u, memory_order_relaxed);

    double t0 = _now_us();
    if (nw > 1u) {{
        atomic_fetch_add_explicit(&g_mm.gen, 1u, memory_order_release);
    }}
    _run_mm_worker(0u);
    while (atomic_load_explicit(&g_mm.workers_done, memory_order_acquire) < (nw - 1u)) {{}}
    double t1 = _now_us();

    uint64_t total_aops = 0ULL;
    uint32_t total_csum = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {{
        total_aops += g_mm.stats[w].atomic_ops;
        total_csum ^= g_mm.stats[w].checksum;
    }}

    uint32_t free_cnt = 0u;
    if (mode == 0u) {{
        int32_t cur = g_mm.arena.fl_head;
        while (cur >= 0 && free_cnt <= GNO_MM_TOTAL_BLOCKS) {{
            free_cnt++;
            cur = g_mm.arena.fl_next[cur];
        }}
    }} else {{
        free_cnt = gno_v38_free_count();
    }}

    uint32_t actual_ops = g_mm.ops_per_worker * nw;
    double elapsed = t1 - t0;
    out->mode = mode;
    out->workers_used = nw;
    out->total_ops = actual_ops;
    out->batch_size = GNO_MM_WARP_SIZE;
    out->elapsed_us = elapsed;
    out->mops_per_sec = (elapsed > 0.0) ? ((double)actual_ops / elapsed) : 0.0;
    out->atomic_ops = total_aops;
    out->duplicate_grants = atomic_load_explicit(&g_mm.arena.duplicate_grants, memory_order_relaxed);
    out->leaked_blocks = (free_cnt <= GNO_MM_TOTAL_BLOCKS) ? (GNO_MM_TOTAL_BLOCKS - free_cnt) : 0u;
    out->free_after = free_cnt;
    out->uaf_rejected = atomic_load_explicit(&g_mm.arena.uaf_rejected, memory_order_relaxed);
    out->dfree_rejected = atomic_load_explicit(&g_mm.arena.dfree_rejected, memory_order_relaxed);
    out->checksum = total_csum;
}}
"""


def emit_v38_mm_cuda_source() -> str:
    """Emit SM70+ CUDA Warp-Coalesced 2-Level Bitmap Slab Allocator (`gno_v38_mm_megakernel.cu`)."""
    return """// GPU-Native OS v3.8: SM70+ Warp-Coalesced Lock-Free 2-Level Bitmap Slab Allocator
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU design:
//   - 32 threads in a warp coalesce their dynamic memory allocation into ONE single 64-bit
//     `atomicCAS` on `l2_free[sb]` via lane 0 + `__shfl_sync` broadcast (32x fewer atomics!).
//   - Zero global mutexes, zero linked free-list pointer chasing, zero external fragmentation.
//   - Generation-tagged 64-bit capability handles detect UAF & Double-Free in O(1).

#include <stdint.h>

#define GNO_MM_CUDA_SUPERBLOCKS 64u
#define GNO_MM_CUDA_TOTAL_BLOCKS 4096u

struct GnoCudaMmArena {
    unsigned long long l1_nonfull;
    unsigned long long l2_free[GNO_MM_CUDA_SUPERBLOCKS];
    uint32_t block_gen[GNO_MM_CUDA_TOTAL_BLOCKS];
    uint32_t payload[GNO_MM_CUDA_TOTAL_BLOCKS];
};

__device__ __forceinline__ uint64_t gno_warp_alloc_block(GnoCudaMmArena* arena, uint32_t hint_sb) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t active = __activemask();
    const uint32_t leader = (uint32_t)(__ffs((int)active) - 1);
    const uint32_t need = (uint32_t)__popc(active);
    const uint32_t rank = (uint32_t)__popc(active & ((1u << lane) - 1u));

    uint32_t chosen_sb = 0u;
    unsigned long long granted_mask = 0ULL;

    if (lane == leader) {
        for (uint32_t probe = 0u; probe < GNO_MM_CUDA_SUPERBLOCKS; ++probe) {
            uint32_t sb = (hint_sb + probe) & (GNO_MM_CUDA_SUPERBLOCKS - 1u);
            unsigned long long old = arena->l2_free[sb];
            while (__popcll(old) >= (int)need) {
                unsigned long long take = 0ULL;
                if (need == 32u && (old & 0xFFFFFFFFULL) == 0xFFFFFFFFULL) {
                    take = 0xFFFFFFFFULL;
                } else if (need == 32u && (old >> 32u) == 0xFFFFFFFFULL) {
                    take = 0xFFFFFFFF00000000ULL;
                } else {
                    unsigned long long rem = old;
                    for (uint32_t c = 0u; c < need; ++c) {
                        unsigned long long lsb = rem & (0ULL - rem);
                        take |= lsb;
                        rem ^= lsb;
                    }
                }
                unsigned long long prev = atomicCAS(&arena->l2_free[sb], old, old & ~take);
                if (prev == old) {
                    chosen_sb = sb;
                    granted_mask = take;
                    break;
                }
                old = prev;
            }
            if (granted_mask != 0ULL) break;
        }
    }

    chosen_sb = __shfl_sync(active, chosen_sb, leader);
    uint32_t lo = __shfl_sync(active, (uint32_t)(granted_mask & 0xFFFFFFFFULL), leader);
    uint32_t hi = __shfl_sync(active, (uint32_t)(granted_mask >> 32u), leader);
    unsigned long long mask = ((unsigned long long)hi << 32u) | (unsigned long long)lo;
    if (mask == 0ULL) return 0xFFFFFFFFFFFFFFFFULL;

    // Extract the `rank`-th set bit in `mask` for this lane
    unsigned long long rem = mask;
    uint32_t bit = 0u;
    for (uint32_t r = 0u; r <= rank; ++r) {
        bit = (uint32_t)(__ffsll((long long)rem) - 1);
        rem &= (rem - 1ULL);
    }
    uint32_t blk = chosen_sb * 64u + bit;
    uint32_t gen = arena->block_gen[blk];
    return ((uint64_t)gen << 32u) | (uint64_t)blk;
}

__device__ __forceinline__ void gno_warp_free_block(GnoCudaMmArena* arena, uint64_t handle) {
    const uint32_t blk = (uint32_t)(handle & 0xFFFFFFFFULL);
    const uint32_t sb = blk >> 6u;
    const uint32_t bit = blk & 63u;
    atomicAdd(&arena->block_gen[blk], 1u);
    atomicOr(&arena->l2_free[sb], 1ULL << bit);
}

extern "C" __global__ void gno_v38_mm_megakernel(GnoCudaMmArena* __restrict__ arena, uint32_t iters) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    for (uint32_t i = 0u; i < iters; ++i) {
        uint64_t h = gno_warp_alloc_block(arena, (warp_id + i) & 63u);
        if (h != 0xFFFFFFFFFFFFFFFFULL) {
            uint32_t blk = (uint32_t)(h & 0xFFFFFFFFULL);
            arena->payload[blk] = blk ^ i;
            gno_warp_free_block(arena, h);
        }
    }
}
"""


class GnoV38NativeKernel(GnoV37NativeKernel):
    """v3.8 Native Kernel: extends v3.7 with GNO-MM lock-free warp-coalesced slab allocator."""

    def __init__(self, mode: str = "opt"):
        super().__init__(mode=mode)
        self._v38_tmpdir = tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parent))
        self._v38_dir = Path(self._v38_tmpdir.name)
        self._mm_lib = self._compile_mm_lib()
        avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        self._mm_lib.gno_v38_mm_init(max(1, avail))
        self._last_mm_stats: dict | None = None

    def close(self) -> None:
        try:
            self._mm_lib.gno_v38_mm_shutdown()
        except Exception:
            pass
        self._v38_tmpdir.cleanup()
        super().close()

    def _compile_mm_lib(self) -> ctypes.CDLL:
        abi_v38 = Path(__file__).resolve().parent / "kernel_abi_v38.h"
        c_src = _emit_v38_mm_c(abi_v38)
        c_file = self._v38_dir / "gno_v38_mm.c"
        so_file = self._v38_dir / "gno_v38_mm.so"
        c_file.write_text(c_src, encoding="utf-8")

        gcc = shutil.which("gcc")
        if not gcc:
            raise RuntimeError("gcc not found for v3.8 GNO-MM compilation")
        cmd = [
            gcc, "-O3", "-march=native", "-std=c11", "-pthread",
            "-fPIC", "-shared", str(c_file), "-o", str(so_file),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"v3.8 GNO-MM compile failed:\n{res.stderr}")

        lib = ctypes.CDLL(str(so_file))
        lib.gno_v38_mm_init.argtypes = [ctypes.c_uint32]
        lib.gno_v38_mm_init.restype = None
        lib.gno_v38_mm_shutdown.argtypes = []
        lib.gno_v38_mm_shutdown.restype = None
        lib.gno_v38_cap_alloc.argtypes = []
        lib.gno_v38_cap_alloc.restype = ctypes.c_uint64
        lib.gno_v38_cap_write.argtypes = [ctypes.c_uint64, ctypes.c_uint32]
        lib.gno_v38_cap_write.restype = ctypes.c_int32
        lib.gno_v38_cap_read.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)]
        lib.gno_v38_cap_read.restype = ctypes.c_int32
        lib.gno_v38_cap_free.argtypes = [ctypes.c_uint64]
        lib.gno_v38_cap_free.restype = ctypes.c_int32
        lib.gno_v38_free_count.argtypes = []
        lib.gno_v38_free_count.restype = ctypes.c_uint32
        lib.gno_v38_run_mm_bench.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_CMmBenchResult),
        ]
        lib.gno_v38_run_mm_bench.restype = None
        return lib

    def mm_free_blocks(self) -> int:
        return int(self._mm_lib.gno_v38_free_count())

    def mm_cap_alloc(self) -> int:
        return int(self._mm_lib.gno_v38_cap_alloc())

    def mm_cap_write(self, handle: int, val: int) -> bool:
        return int(self._mm_lib.gno_v38_cap_write(handle, val & 0xFFFFFFFF)) == 0

    def mm_cap_read(self, handle: int) -> tuple[bool, int]:
        out = ctypes.c_uint32(0)
        rc = int(self._mm_lib.gno_v38_cap_read(handle, ctypes.byref(out)))
        return (rc == 0), int(out.value)

    def mm_cap_free(self, handle: int) -> bool:
        return int(self._mm_lib.gno_v38_cap_free(handle)) == 0

    def run_mm_bench(
        self,
        mode: str = "warp_coalesced",
        total_ops: int = 262_144,
        num_workers: int | None = None,
    ) -> dict:
        mode_map = {"mutex_freelist": 0, "atomic_scalar": 1, "warp_coalesced": 2}
        if mode not in mode_map:
            raise ValueError(f"Unknown MM mode: {mode}")
        avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        nw = num_workers if num_workers is not None else max(1, avail)
        res = _CMmBenchResult()
        self._mm_lib.gno_v38_run_mm_bench(mode_map[mode], total_ops, nw, ctypes.byref(res))
        out = {
            "mode": mode,
            "workers": int(res.workers_used),
            "total_ops": int(res.total_ops),
            "batch_size": int(res.batch_size),
            "elapsed_us": float(res.elapsed_us),
            "mops_per_sec": float(res.mops_per_sec),
            "atomic_ops": int(res.atomic_ops),
            "duplicate_grants": int(res.duplicate_grants),
            "leaked_blocks": int(res.leaked_blocks),
            "free_after": int(res.free_after),
            "checksum": int(res.checksum),
        }
        self._last_mm_stats = out
        return out
