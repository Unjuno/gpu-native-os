"""GPU-Native OS v3.6 Runtime:
  1. Persistent Lock-Free Multi-Core / Multi-SM `pthread` Worker Pool (`gno_dag_nstage_mp_jit`):
     - Zero `pthread_create` overhead per dispatch (persistent worker threads synchronized via
       C11 `_Atomic` generation counters, mirroring a persistent GPU SM grid).
     - Disjoint range partitioning across `T` workers with associative merge of 5-way collective
       reductions (`SUM`, `XOR`, `MIN`, `MAX`, `COUNT_NZ`), 0 B DRAM materialization.
     - Automatically scales from 1 core up to `os.cpu_count()` on any contributor machine.
  2. Native C11 Bitmask-Compacted `GNO-FSIMG` (`gno_fsimg_save_sparse_c` / `gno_fsimg_load_sparse_c`):
     - Replaces v3.5's Python struct loop (`165 µs`) with C11 `__builtin_ctzll` compaction &
       restore directly over `GnoVfsState`.
"""
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from experiments.v30.runtime import GnoV30NativeKernel, _CVfsState
from experiments.v32.gnoc_compiler import decode_gnb2
from experiments.v33.runtime import _emit_stage_lines
from experiments.v34.runtime import _CCollectiveResult


def _emit_v36_fsimg_c(abi_v34_path: Path) -> str:
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_v34_path}"
#include <string.h>
#include <time.h>

static inline double _now_us(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}}

typedef struct {{
    uint32_t magic;
    uint32_t epoch;
    uint32_t cwd_inode;
    uint32_t n_inodes;
    uint32_t n_blocks;
}} GnoCImgHeader;

typedef struct {{
    uint16_t idx;
    uint16_t _pad;
    GnoInode ino;
}} GnoCImgInodeRec;

typedef struct {{
    uint16_t blk_id;
    uint8_t  data[GNO_BLOCK_SIZE];
}} __attribute__((packed)) GnoCImgBlockRec;

/* Native C11 Bitmask-Compacted Sparse Image Save (__builtin_ctzll) */
uint32_t gno_fsimg_save_sparse_c(const GnoVfsState * __restrict__ vfs,
                                 uint8_t * __restrict__ out_buf,
                                 uint32_t cap) {{
    if (cap < sizeof(GnoCImgHeader)) return 0u;
    uint32_t off = (uint32_t)sizeof(GnoCImgHeader);
    uint32_t ni = 0, nb = 0;

    for (int w = 0; w < GNO_INODE_MASK_W; w++) {{
        uint64_t m = vfs->inode_alloc_mask[w];
        while (m) {{
            int b = __builtin_ctzll(m);
            m &= m - 1ULL;
            uint16_t idx = (uint16_t)((w << 6) + b);
            if (off + sizeof(GnoCImgInodeRec) > cap) return 0u;
            GnoCImgInodeRec rec;
            rec.idx = idx;
            rec._pad = 0;
            rec.ino = vfs->inodes[idx];
            memcpy(out_buf + off, &rec, sizeof(rec));
            off += (uint32_t)sizeof(rec);
            ni++;
        }}
    }}
    for (int w = 0; w < GNO_BLOCK_MASK_W; w++) {{
        uint64_t m = vfs->block_alloc_mask[w];
        while (m) {{
            int b = __builtin_ctzll(m);
            m &= m - 1ULL;
            uint16_t blk = (uint16_t)((w << 6) + b);
            if (off + sizeof(GnoCImgBlockRec) > cap) return 0u;
            memcpy(out_buf + off, &blk, sizeof(uint16_t));
            memcpy(out_buf + off + 2u, vfs->blocks[blk], GNO_BLOCK_SIZE);
            off += (uint32_t)(2u + GNO_BLOCK_SIZE);
            nb++;
        }}
    }}
    GnoCImgHeader hdr;
    hdr.magic = 0x494F4E47u; /* 'GNOI' */
    hdr.epoch = vfs->epoch;
    hdr.cwd_inode = vfs->cwd_inode;
    hdr.n_inodes = ni;
    hdr.n_blocks = nb;
    memcpy(out_buf, &hdr, sizeof(hdr));
    return off;
}}

/* Native C11 Cold-Boot Sparse Image Load */
int gno_fsimg_load_sparse_c(GnoVfsState * __restrict__ vfs,
                            const uint8_t * __restrict__ in_buf,
                            uint32_t len) {{
    if (len < sizeof(GnoCImgHeader)) return -1;
    GnoCImgHeader hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    if (hdr.magic != 0x494F4E47u) return -2;

    memset(vfs, 0, sizeof(*vfs));
    for (int i = 0; i < GNO_MAX_INODES; i++) {{
        for (int s = 0; s < GNO_DIRECT_BLOCKS; s++) vfs->inodes[i].blocks[s] = 0xFFFFu;
    }}
    uint32_t off = (uint32_t)sizeof(GnoCImgHeader);
    for (uint32_t i = 0; i < hdr.n_inodes; i++) {{
        GnoCImgInodeRec rec;
        memcpy(&rec, in_buf + off, sizeof(rec));
        off += (uint32_t)sizeof(rec);
        vfs->inode_alloc_mask[rec.idx >> 6] |= (1ULL << (rec.idx & 63u));
        vfs->inodes[rec.idx] = rec.ino;
    }}
    for (uint32_t b = 0; b < hdr.n_blocks; b++) {{
        uint16_t blk = 0;
        memcpy(&blk, in_buf + off, sizeof(uint16_t));
        memcpy(vfs->blocks[blk], in_buf + off + 2u, GNO_BLOCK_SIZE);
        off += (uint32_t)(2u + GNO_BLOCK_SIZE);
        vfs->block_alloc_mask[blk >> 6] |= (1ULL << (blk & 63u));
    }}
    vfs->epoch = hdr.epoch;
    vfs->cwd_inode = hdr.cwd_inode;
    vfs->used_inodes = hdr.n_inodes;
    vfs->used_blocks = hdr.n_blocks;
    return 0;
}}

double gno_bench_fsimg_c(const GnoVfsState *src, GnoVfsState *dst, uint8_t *buf, uint32_t cap,
                         int iters, uint32_t *out_bytes) {{
    uint32_t sz = 0;
    double t0 = _now_us();
    for (int it = 0; it < iters; it++) {{
        sz = gno_fsimg_save_sparse_c(src, buf, cap);
        gno_fsimg_load_sparse_c(dst, buf, sz);
    }}
    double dt = _now_us() - t0;
    if (out_bytes) *out_bytes = sz;
    return dt / (double)iters;
}}
"""


def _emit_mp_dag_jit_c(abi_v34_path: Path, stage_insts_list) -> str:
    """Emit a persistent lock-free multi-core (`pthread`) N-Stage Collective DAG JIT library."""
    lines = ['        uint32_t tid = base + i;']
    prev_expr = 'tid'
    for idx, insts in enumerate(stage_insts_list):
        pref = f's{idx}_'
        lines.extend(_emit_stage_lines(insts, pref, prev_expr))
        prev_expr = f'{pref}0'
    lines.append(f'        tile_out[i] = {prev_expr};')
    body = '\n'.join(lines)
    n_stages = len(stage_insts_list)
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_v34_path}"
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

#define MAX_WORKERS 16

static inline double _now_us(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}}

typedef struct {{
    uint32_t sum;
    uint32_t xr;
    uint32_t mn;
    uint32_t mx;
    uint32_t cnz;
    uint32_t _pad[11];
}} __attribute__((aligned(64))) WorkerAcc;

static void _eval_range(uint32_t start, uint32_t end, WorkerAcc * __restrict__ acc) {{
    uint32_t sum = 0, xr = 0, mn = 0xFFFFFFFFu, mx = 0, cnz = 0;
    uint32_t tile_out[GNO_EXEC_TILE] __attribute__((aligned(64)));

    for (uint32_t base = start; base < end; base += GNO_EXEC_TILE) {{
        uint32_t len = end - base;
        if (len > GNO_EXEC_TILE) len = GNO_EXEC_TILE;
        for (uint32_t i = 0; i < len; i++) {{
{body}
        }}
        for (uint32_t i = 0; i < len; i++) {{
            uint32_t v = tile_out[i];
            sum += v;
            xr ^= v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            cnz += (v != 0u);
        }}
    }}
    acc->sum = sum;
    acc->xr = xr;
    acc->mn = (end > start) ? mn : 0xFFFFFFFFu;
    acc->mx = mx;
    acc->cnz = cnz;
}}

static pthread_t       g_threads[MAX_WORKERS];
static int             g_pool_size = 0;
static _Atomic uint32_t g_epoch = 0;
static _Atomic uint32_t g_done_cnt = 0;
static uint32_t        g_active_workers = 1;
static uint32_t        g_total_tasks = 0;
static WorkerAcc       g_accs[MAX_WORKERS];

static void *_worker_loop(void *arg) {{
    uint32_t wid = (uint32_t)(uintptr_t)arg;
    uint32_t seen = 0;
    for (;;) {{
        uint32_t ep;
        while ((ep = atomic_load_explicit(&g_epoch, memory_order_acquire)) == seen) {{
            __builtin_ia32_pause();
        }}
        seen = ep;
        if (wid < g_active_workers) {{
            uint32_t chunk = (g_total_tasks + g_active_workers - 1u) / g_active_workers;
            uint32_t s = wid * chunk;
            uint32_t e = s + chunk;
            if (s > g_total_tasks) s = g_total_tasks;
            if (e > g_total_tasks) e = g_total_tasks;
            _eval_range(s, e, &g_accs[wid]);
            atomic_fetch_add_explicit(&g_done_cnt, 1u, memory_order_release);
        }}
    }}
    return NULL;
}}

static void _ensure_pool(uint32_t n_threads) {{
    if (n_threads > MAX_WORKERS) n_threads = MAX_WORKERS;
    while ((uint32_t)g_pool_size + 1u < n_threads) {{
        uint32_t wid = (uint32_t)g_pool_size + 1u;
        pthread_create(&g_threads[wid], NULL, _worker_loop, (void *)(uintptr_t)wid);
        g_pool_size++;
    }}
}}

void gno_dag_nstage_mp_jit(uint32_t n_tasks, uint32_t n_threads,
                           GnoCollectiveResult * __restrict__ res) {{
    if (n_threads < 1u) n_threads = 1u;
    if (n_threads > MAX_WORKERS) n_threads = MAX_WORKERS;
    if (n_threads > 1u) _ensure_pool(n_threads);

    double t0 = _now_us();
    if (n_threads == 1u) {{
        _eval_range(0u, n_tasks, &g_accs[0]);
    }} else {{
        g_total_tasks = n_tasks;
        g_active_workers = n_threads;
        atomic_store_explicit(&g_done_cnt, 0u, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_epoch, 1u, memory_order_release);

        uint32_t chunk = (n_tasks + n_threads - 1u) / n_threads;
        uint32_t e0 = (chunk < n_tasks) ? chunk : n_tasks;
        _eval_range(0u, e0, &g_accs[0]);

        while (atomic_load_explicit(&g_done_cnt, memory_order_acquire) < (n_threads - 1u)) {{
            __builtin_ia32_pause();
        }}
    }}

    uint32_t sum = 0, xr = 0, mn = 0xFFFFFFFFu, mx = 0, cnz = 0;
    for (uint32_t w = 0; w < n_threads; w++) {{
        sum += g_accs[w].sum;
        xr  ^= g_accs[w].xr;
        if (g_accs[w].mn < mn) mn = g_accs[w].mn;
        if (g_accs[w].mx > mx) mx = g_accs[w].mx;
        cnz += g_accs[w].cnz;
    }}
    double dt = _now_us() - t0;
    res->n_tasks = n_tasks;
    res->n_stages = {n_stages}u;
    res->r0_sum = sum;
    res->r0_xor = xr;
    res->r0_min = n_tasks ? mn : 0u;
    res->r0_max = mx;
    res->r0_count_nz = cnz;
    res->dram_bytes_moved = 0u;
    res->elapsed_us = dt;
}}
"""


_V36_FS_LIB = None
_V36_TMP = None
_V36_MP_CACHE = {}


def _get_v36_fs_lib():
    global _V36_FS_LIB, _V36_TMP
    if _V36_FS_LIB is not None:
        return _V36_FS_LIB
    gcc = shutil.which('gcc')
    if not gcc:
        return None
    abi_h = Path(__file__).resolve().parents[1] / 'v34' / 'kernel_abi_v34.h'
    _V36_TMP = tempfile.TemporaryDirectory(prefix='.gno_v36_build_', dir=str(Path(__file__).resolve().parent))
    c_path = Path(_V36_TMP.name) / 'gno_v36_fsimg.c'
    so_path = Path(_V36_TMP.name) / 'libgno_v36_fsimg.so'
    c_path.write_text(_emit_v36_fsimg_c(abi_h), encoding='utf-8')
    subprocess.run([gcc, '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', str(c_path), '-o', str(so_path)],
                   check=True, capture_output=True)
    lib = ctypes.CDLL(str(so_path))
    lib.gno_fsimg_save_sparse_c.argtypes = [ctypes.POINTER(_CVfsState), ctypes.c_void_p, ctypes.c_uint32]
    lib.gno_fsimg_save_sparse_c.restype = ctypes.c_uint32
    lib.gno_fsimg_load_sparse_c.argtypes = [ctypes.POINTER(_CVfsState), ctypes.c_void_p, ctypes.c_uint32]
    lib.gno_fsimg_load_sparse_c.restype = ctypes.c_int
    lib.gno_bench_fsimg_c.argtypes = [
        ctypes.POINTER(_CVfsState), ctypes.POINTER(_CVfsState), ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.gno_bench_fsimg_c.restype = ctypes.c_double
    _V36_FS_LIB = lib
    return lib


def save_sparse_image_c11(kernel: GnoV30NativeKernel) -> bytes:
    lib = _get_v36_fs_lib()
    buf = (ctypes.c_uint8 * 200000)()
    sz = lib.gno_fsimg_save_sparse_c(ctypes.byref(kernel.vfs), buf, len(buf))
    assert sz > 0, 'C11 sparse image save failed'
    body = bytes(buf[:sz])
    return body + hashlib.sha256(body).digest()


def load_sparse_image_c11(kernel: GnoV30NativeKernel, blob: bytes) -> None:
    if len(blob) < 52:
        raise ValueError('Truncated C11 GNOI image')
    body, dig = blob[:-32], blob[-32:]
    if hashlib.sha256(body).digest() != dig:
        raise ValueError('Corrupted C11 GNOI image: SHA-256 mismatch')
    lib = _get_v36_fs_lib()
    buf = (ctypes.c_uint8 * len(body))(*body)
    rc = lib.gno_fsimg_load_sparse_c(ctypes.byref(kernel.vfs), buf, len(body))
    if rc != 0:
        raise ValueError(f'C11 GNOI load failed (rc={rc})')
    kernel.wal_commit_sparse()


def _get_mp_jit_fn(blobs):
    key = hashlib.sha256(b'|'.join(blobs)).hexdigest()
    if key in _V36_MP_CACHE:
        return _V36_MP_CACHE[key]
    _get_v36_fs_lib()
    gcc = shutil.which('gcc')
    abi_h = Path(__file__).resolve().parents[1] / 'v34' / 'kernel_abi_v34.h'
    c_path = Path(_V36_TMP.name) / f'mp_jit_{key[:12]}.c'
    so_path = Path(_V36_TMP.name) / f'mp_jit_{key[:12]}.so'
    c_path.write_text(_emit_mp_dag_jit_c(abi_h, [decode_gnb2(b) for b in blobs]), encoding='utf-8')
    subprocess.run([gcc, '-O3', '-march=native', '-pthread', '-fPIC', '-shared', '-std=c11', str(c_path), '-o', str(so_path)],
                   check=True, capture_output=True)
    lib = ctypes.CDLL(str(so_path))
    lib.gno_dag_nstage_mp_jit.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(_CCollectiveResult)]
    _V36_MP_CACHE[key] = lib.gno_dag_nstage_mp_jit
    return lib.gno_dag_nstage_mp_jit


def execute_nstage_mp(blobs, n_tasks: int = 1048576, n_threads: int = None):
    if n_threads is None:
        n_threads = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    fn = _get_mp_jit_fn(blobs)
    res = _CCollectiveResult()
    fn(n_tasks, n_threads, ctypes.byref(res))
    return {
        'n_tasks': int(res.n_tasks),
        'n_stages': int(res.n_stages),
        'n_threads': int(n_threads),
        'r0_sum': int(res.r0_sum),
        'r0_xor': int(res.r0_xor),
        'r0_min': int(res.r0_min),
        'r0_max': int(res.r0_max),
        'r0_count_nz': int(res.r0_count_nz),
        'dram_bytes_moved': int(res.dram_bytes_moved),
        'elapsed_us': float(res.elapsed_us),
    }
