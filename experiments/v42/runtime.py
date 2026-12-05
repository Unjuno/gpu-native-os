"""GPU-Native OS v4.2 Runtime: Shootdown-Free Epoch-Tagged Virtual Memory & Warp-TLB (`GNO-VM`).
  - Compares 3 virtual-to-physical translation engines on `1,048,576` lookups (96.9% hot working set):
      * `radix_4lvl_pointer_walk`: CPU-style 4-level pointer-chasing radix page walk (1T)
      * `flat_2lvl_scalar`       : GPU flat 2-level direct-indexed page table without TLB (1T)
      * `warp_tlb_epoch_mp`      : GNO-VM 64-entry epoch-tagged software Warp-TLB + 2T persistent pool
  - Shootdown-free O(1) epoch invalidation (`mprotect` / `munmap` bump `asid_epoch` with zero IPIs).
  - Independent pure-Python oracle (`eval_vm_python_oracle`).
  - SM70+ CUDA Warp-TLB Virtual Memory Megakernel (`gno_v42_vm_megakernel.cu`).
"""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from experiments.v41.runtime import GnoV41NativeKernel


class _CVmBenchResult(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("n_lookups", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("m_trans_per_sec", ctypes.c_double),
        ("ok_cnt", ctypes.c_uint32),
        ("fault_cnt", ctypes.c_uint32),
        ("tlb_hits", ctypes.c_uint32),
        ("phys_xor", ctypes.c_uint32),
    ]


def eval_vm_python_oracle(n_lookups: int = 16_384) -> dict:
    """Independent pure-Python scalar oracle for GNO-VM page table & permission semantics."""
    ok_cnt = 0
    fault_cnt = 0
    phys_xor = 0

    for i in range(n_lookups):
        h = ((i * 2654435761) & 0xFFFFFFFF) ^ (i >> 7)
        vpage = (h & 31) if ((h & 31) != 0) else ((h >> 5) & 4095)
        offset = (h >> 19) & 0xFFF
        req_perm = (8 | 2) if (((h >> 17) & 3) == 0) else (8 | 1)

        if vpage < 2048:
            perm = 8 | 1 | 2
            phys_page = (0x10000 + vpage * 3 + 7) & 0xFFFFF
        elif vpage < 3072:
            perm = 8 | 1
            phys_page = (0x10000 + vpage * 3 + 7) & 0xFFFFF
        else:
            perm = 0
            phys_page = 0

        if (perm & req_perm) == req_perm:
            ok_cnt += 1
            paddr = ((phys_page << 12) | offset) & 0xFFFFFFFF
            phys_xor ^= paddr
        else:
            fault_cnt += 1

    return {
        "n_lookups": n_lookups,
        "ok_cnt": ok_cnt,
        "fault_cnt": fault_cnt,
        "phys_xor": phys_xor & 0xFFFFFFFF,
    }


def _emit_v42_vm_c(abi_v42_path: Path) -> str:
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_v42_path}"
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double _now_us(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}}

/* 4-level x86-64-style pointer-chasing radix tree nodes for Mode 0 baseline */
typedef struct {{ uint64_t pte[64]; }} RadixL4;
typedef struct {{ RadixL4 *l4[64];  }} RadixL3;
typedef struct {{ RadixL3 *l3[1];   }} RadixL2;
typedef struct {{ RadixL2 *l2[1];   }} RadixL1;

typedef struct {{
    uint32_t ok_cnt;
    uint32_t fault_cnt;
    uint32_t tlb_hits;
    uint32_t phys_xor;
    uint32_t _pad[12]; /* 64B cache-line isolation */
}} VmWorkerAcc;

typedef struct {{
    uint32_t tag[GNO_VM_TLB_ENTRIES];
    uint32_t phys[GNO_VM_TLB_ENTRIES];
    uint32_t perm[GNO_VM_TLB_ENTRIES];
    uint32_t epoch[GNO_VM_TLB_ENTRIES];
}} WarpTlb;

typedef struct {{
    uint32_t num_workers;
    _Atomic uint32_t gen;
    _Atomic uint32_t shutdown;
    _Atomic uint32_t workers_done;

    /* Flat 2-level GPU page table */
    uint32_t l1_offset[GNO_VM_L1_ENTRIES];
    uint64_t flat_ptes[GNO_VM_TOTAL_VPAGES];
    _Atomic uint32_t asid_epoch;

    /* Interactive single-translate TLB for vm_test */
    WarpTlb live_tlb;

    /* 4-level radix baseline */
    RadixL1 *radix_root;

    /* Pre-generated trace (SoA) */
    uint32_t cap_lookups;
    uint32_t n_lookups;
    uint32_t mode;
    uint32_t *tr_vpage;
    uint32_t *tr_offset;
    uint32_t *tr_req;

    VmWorkerAcc accs[GNO_VM_MAX_WORKERS];
    pthread_t threads[GNO_VM_MAX_WORKERS];
    uint32_t worker_ids[GNO_VM_MAX_WORKERS];
}} GnoVmPool;

static GnoVmPool g_vm;
static int g_vm_initialized = 0;

static void _init_page_tables(void) {{
    atomic_store_explicit(&g_vm.asid_epoch, 1u, memory_order_relaxed);
    memset(&g_vm.live_tlb, 0, sizeof(WarpTlb));
    for (uint32_t l1 = 0u; l1 < GNO_VM_L1_ENTRIES; ++l1) {{
        g_vm.l1_offset[l1] = l1 * GNO_VM_L2_ENTRIES;
    }}

    if (!g_vm.radix_root) {{
        g_vm.radix_root = (RadixL1 *)calloc(1, sizeof(RadixL1));
        g_vm.radix_root->l2[0] = (RadixL2 *)calloc(1, sizeof(RadixL2));
        g_vm.radix_root->l2[0]->l3[0] = (RadixL3 *)calloc(1, sizeof(RadixL3));
        for (uint32_t l1 = 0u; l1 < GNO_VM_L1_ENTRIES; ++l1) {{
            g_vm.radix_root->l2[0]->l3[0]->l4[l1] = (RadixL4 *)calloc(1, sizeof(RadixL4));
        }}
    }}

    for (uint32_t vp = 0u; vp < GNO_VM_TOTAL_VPAGES; ++vp) {{
        uint64_t pte = 0ULL;
        if (vp < 2048u) {{
            uint32_t phys = (0x10000u + vp * 3u + 7u) & 0xFFFFFu;
            uint32_t perm = GNO_VM_PERM_PRESENT | GNO_VM_PERM_R | GNO_VM_PERM_W;
            pte = ((uint64_t)phys << 32u) | (uint64_t)perm;
        }} else if (vp < 3072u) {{
            uint32_t phys = (0x10000u + vp * 3u + 7u) & 0xFFFFFu;
            uint32_t perm = GNO_VM_PERM_PRESENT | GNO_VM_PERM_R;
            pte = ((uint64_t)phys << 32u) | (uint64_t)perm;
        }}
        g_vm.flat_ptes[vp] = pte;
        g_vm.radix_root->l2[0]->l3[0]->l4[vp >> 6u]->pte[vp & 63u] = pte;
    }}
}}

static void _ensure_trace(uint32_t n) {{
    if (g_vm.cap_lookups >= n) return;
    free(g_vm.tr_vpage);
    free(g_vm.tr_offset);
    free(g_vm.tr_req);
    size_t sz = ((size_t)n * sizeof(uint32_t) + 63u) & ~(size_t)63u;
    g_vm.tr_vpage  = (uint32_t *)aligned_alloc(64u, sz);
    g_vm.tr_offset = (uint32_t *)aligned_alloc(64u, sz);
    g_vm.tr_req    = (uint32_t *)aligned_alloc(64u, sz);
    g_vm.cap_lookups = n;

    for (uint32_t i = 0u; i < n; ++i) {{
        uint32_t h = (i * 2654435761u) ^ (i >> 7u);
        g_vm.tr_vpage[i]  = ((h & 31u) != 0u) ? (h & 31u) : ((h >> 5u) & 4095u);
        g_vm.tr_offset[i] = (h >> 19u) & 0xFFFu;
        g_vm.tr_req[i]    = (((h >> 17u) & 3u) == 0u) ? (GNO_VM_PERM_PRESENT | GNO_VM_PERM_W)
                                                      : (GNO_VM_PERM_PRESENT | GNO_VM_PERM_R);
    }}
}}

/* Mode 0: CPU-style 4-level pointer-chasing radix page walk (no TLB, no vectorization) */
__attribute__((noinline, optimize("no-tree-vectorize")))
static void _exec_radix_4lvl(uint32_t start, uint32_t end, VmWorkerAcc *acc) {{
    uint32_t ok = 0u, flt = 0u, pxor = 0u;
    RadixL1 * volatile root = g_vm.radix_root;
    for (uint32_t i = start; i < end; ++i) {{
        uint32_t vp = g_vm.tr_vpage[i];
        uint32_t off = g_vm.tr_offset[i];
        uint32_t req = g_vm.tr_req[i];

        RadixL2 *l2 = root->l2[0];
        RadixL3 *l3 = l2->l3[0];
        RadixL4 *l4 = l3->l4[vp >> 6u];
        uint64_t pte = l4->pte[vp & 63u];

        uint32_t perm = (uint32_t)(pte & 0xFFu);
        if ((perm & req) == req) {{
            uint32_t phys = (uint32_t)(pte >> 32u);
            ok++;
            pxor ^= ((phys << GNO_VM_PAGE_SHIFT) | off);
        }} else {{
            flt++;
        }}
    }}
    acc->ok_cnt = ok;
    acc->fault_cnt = flt;
    acc->tlb_hits = 0u;
    acc->phys_xor = pxor;
}}

/* Mode 1: Flat 2-level direct-indexed GPU page table (no TLB) */
static void _exec_flat_2lvl(uint32_t start, uint32_t end, VmWorkerAcc *acc) {{
    const uint32_t * __restrict__ vp_p  = g_vm.tr_vpage;
    const uint32_t * __restrict__ off_p = g_vm.tr_offset;
    const uint32_t * __restrict__ req_p = g_vm.tr_req;
    const uint64_t * __restrict__ ptes  = g_vm.flat_ptes;
    const uint32_t * __restrict__ l1o   = g_vm.l1_offset;

    uint32_t ok = 0u, flt = 0u, pxor = 0u;
    for (uint32_t i = start; i < end; ++i) {{
        uint32_t vp = vp_p[i];
        uint32_t off = off_p[i];
        uint32_t req = req_p[i];
        uint64_t pte = ptes[l1o[vp >> 6u] + (vp & 63u)];
        uint32_t perm = (uint32_t)(pte & 0xFFu);
        uint32_t is_ok = ((perm & req) == req);
        uint32_t paddr = (((uint32_t)(pte >> 32u)) << GNO_VM_PAGE_SHIFT) | off;
        ok += is_ok;
        flt += (1u - is_ok);
        pxor ^= (paddr & (0u - is_ok));
    }}
    acc->ok_cnt = ok;
    acc->fault_cnt = flt;
    acc->tlb_hits = 0u;
    acc->phys_xor = pxor;
}}

/* Mode 2: GNO-VM L1d-Resident 64-Entry Epoch-Tagged Software Warp-TLB (2T) */
static void _exec_warp_tlb(uint32_t start, uint32_t end, VmWorkerAcc *acc) {{
    const uint32_t * __restrict__ vp_p  = g_vm.tr_vpage;
    const uint32_t * __restrict__ off_p = g_vm.tr_offset;
    const uint32_t * __restrict__ req_p = g_vm.tr_req;
    const uint64_t * __restrict__ ptes  = g_vm.flat_ptes;
    const uint32_t cur_epoch = atomic_load_explicit(&g_vm.asid_epoch, memory_order_acquire);

    WarpTlb tlb;
    memset(&tlb, 0, sizeof(WarpTlb));

    uint32_t ok = 0u, flt = 0u, hits = 0u, pxor = 0u;
    for (uint32_t i = start; i < end; ++i) {{
        uint32_t vp = vp_p[i];
        uint32_t off = off_p[i];
        uint32_t req = req_p[i];
        uint32_t slot = vp & (GNO_VM_TLB_ENTRIES - 1u);

        uint32_t perm, phys;
        if (__builtin_expect(tlb.epoch[slot] == cur_epoch && tlb.tag[slot] == vp, 1)) {{
            perm = tlb.perm[slot];
            phys = tlb.phys[slot];
            hits++;
        }} else {{
            uint64_t pte = ptes[vp];
            perm = (uint32_t)(pte & 0xFFu);
            phys = (uint32_t)(pte >> 32u);
            tlb.tag[slot] = vp;
            tlb.perm[slot] = perm;
            tlb.phys[slot] = phys;
            tlb.epoch[slot] = cur_epoch;
        }}

        uint32_t is_ok = ((perm & req) == req);
        uint32_t paddr = (phys << GNO_VM_PAGE_SHIFT) | off;
        ok += is_ok;
        flt += (1u - is_ok);
        pxor ^= (paddr & (0u - is_ok));
    }}
    acc->ok_cnt = ok;
    acc->fault_cnt = flt;
    acc->tlb_hits = hits;
    acc->phys_xor = pxor;
}}

static void _run_vm_worker(uint32_t wid) {{
    uint32_t nw = (g_vm.mode == 2u) ? g_vm.num_workers : 1u;
    if (wid >= nw) return;
    uint32_t n = g_vm.n_lookups;
    uint32_t chunk = (n + nw - 1u) / nw;
    uint32_t s = wid * chunk;
    uint32_t e = s + chunk;
    if (s > n) s = n;
    if (e > n) e = n;

    if (g_vm.mode == 0u) {{
        _exec_radix_4lvl(s, e, &g_vm.accs[wid]);
    }} else if (g_vm.mode == 1u) {{
        _exec_flat_2lvl(s, e, &g_vm.accs[wid]);
    }} else {{
        _exec_warp_tlb(s, e, &g_vm.accs[wid]);
    }}
}}

static void *_vm_worker_main(void *arg) {{
    uint32_t wid = *(uint32_t *)arg;
    uint32_t local_gen = 0u;
    for (;;) {{
        uint32_t g;
        while ((g = atomic_load_explicit(&g_vm.gen, memory_order_acquire)) == local_gen) {{
            if (atomic_load_explicit(&g_vm.shutdown, memory_order_relaxed)) return NULL;
        }}
        local_gen = g;
        _run_vm_worker(wid);
        atomic_fetch_add_explicit(&g_vm.workers_done, 1u, memory_order_release);
    }}
    return NULL;
}}

void gno_v42_vm_init(uint32_t num_workers) {{
    if (num_workers < 1u) num_workers = 1u;
    if (num_workers > GNO_VM_MAX_WORKERS) num_workers = GNO_VM_MAX_WORKERS;
    if (g_vm_initialized && g_vm.num_workers == num_workers) return;
    if (g_vm_initialized) {{
        atomic_store_explicit(&g_vm.shutdown, 1u, memory_order_release);
        atomic_fetch_add_explicit(&g_vm.gen, 1u, memory_order_release);
        for (uint32_t w = 1u; w < g_vm.num_workers; ++w) {{
            pthread_join(g_vm.threads[w], NULL);
        }}
        g_vm_initialized = 0;
    }}
    RadixL1 *saved_root = g_vm.radix_root;
    uint32_t *s_vp = g_vm.tr_vpage;
    uint32_t *s_off = g_vm.tr_offset;
    uint32_t *s_req = g_vm.tr_req;
    uint32_t s_cap = g_vm.cap_lookups;
    memset(&g_vm, 0, sizeof(g_vm));
    g_vm.radix_root = saved_root;
    g_vm.tr_vpage = s_vp;
    g_vm.tr_offset = s_off;
    g_vm.tr_req = s_req;
    g_vm.cap_lookups = s_cap;
    _init_page_tables();

    g_vm.num_workers = num_workers;
    for (uint32_t w = 0u; w < num_workers; ++w) g_vm.worker_ids[w] = w;
    for (uint32_t w = 1u; w < num_workers; ++w) {{
        pthread_create(&g_vm.threads[w], NULL, _vm_worker_main, &g_vm.worker_ids[w]);
    }}
    g_vm_initialized = 1;
}}

void gno_v42_vm_shutdown(void) {{
    if (!g_vm_initialized) return;
    atomic_store_explicit(&g_vm.shutdown, 1u, memory_order_release);
    atomic_fetch_add_explicit(&g_vm.gen, 1u, memory_order_release);
    for (uint32_t w = 1u; w < g_vm.num_workers; ++w) {{
        pthread_join(g_vm.threads[w], NULL);
    }}
    free(g_vm.tr_vpage);
    free(g_vm.tr_offset);
    free(g_vm.tr_req);
    g_vm.tr_vpage = NULL;
    g_vm.tr_offset = NULL;
    g_vm.tr_req = NULL;
    g_vm.cap_lookups = 0u;
    g_vm_initialized = 0;
}}

/* Live shootdown-free mprotect / munmap / translate API for vm_test */
uint32_t gno_v42_get_epoch(void) {{
    return atomic_load_explicit(&g_vm.asid_epoch, memory_order_acquire);
}}

void gno_v42_mprotect(uint32_t vpage, uint32_t new_perm) {{
    if (vpage >= GNO_VM_TOTAL_VPAGES) return;
    uint64_t old = g_vm.flat_ptes[vpage];
    uint64_t phys = old >> 32u;
    g_vm.flat_ptes[vpage] = (phys << 32u) | (uint64_t)(new_perm & 0xFFu);
    atomic_fetch_add_explicit(&g_vm.asid_epoch, 1u, memory_order_release);
}}

void gno_v42_munmap(uint32_t vpage) {{
    if (vpage >= GNO_VM_TOTAL_VPAGES) return;
    g_vm.flat_ptes[vpage] = 0ULL;
    atomic_fetch_add_explicit(&g_vm.asid_epoch, 1u, memory_order_release);
}}

int32_t gno_v42_translate_live(uint32_t vpage, uint32_t req_perm, uint32_t *out_phys) {{
    if (vpage >= GNO_VM_TOTAL_VPAGES) return -1;
    uint32_t cur_epoch = atomic_load_explicit(&g_vm.asid_epoch, memory_order_acquire);
    uint32_t slot = vpage & (GNO_VM_TLB_ENTRIES - 1u);
    uint32_t perm, phys;
    if (g_vm.live_tlb.epoch[slot] == cur_epoch && g_vm.live_tlb.tag[slot] == vpage) {{
        perm = g_vm.live_tlb.perm[slot];
        phys = g_vm.live_tlb.phys[slot];
    }} else {{
        uint64_t pte = g_vm.flat_ptes[vpage];
        perm = (uint32_t)(pte & 0xFFu);
        phys = (uint32_t)(pte >> 32u);
        g_vm.live_tlb.tag[slot] = vpage;
        g_vm.live_tlb.perm[slot] = perm;
        g_vm.live_tlb.phys[slot] = phys;
        g_vm.live_tlb.epoch[slot] = cur_epoch;
    }}
    if ((perm & req_perm) == req_perm) {{
        *out_phys = phys;
        return 0;
    }}
    return -1;
}}

void gno_v42_run_vm_bench(
    uint32_t mode,
    uint32_t n_lookups,
    uint32_t num_workers,
    GnoVmBenchResult *out
) {{
    gno_v42_vm_init(num_workers);
    _init_page_tables();
    _ensure_trace(n_lookups);

    uint32_t nw = (mode == 2u) ? g_vm.num_workers : 1u;
    g_vm.mode = mode;
    g_vm.n_lookups = n_lookups;
    for (uint32_t w = 0u; w < g_vm.num_workers; ++w) {{
        memset(&g_vm.accs[w], 0, sizeof(VmWorkerAcc));
    }}
    atomic_store_explicit(&g_vm.workers_done, 0u, memory_order_relaxed);

    double t0 = _now_us();
    if (mode == 2u && g_vm.num_workers > 1u) {{
        atomic_fetch_add_explicit(&g_vm.gen, 1u, memory_order_release);
    }}
    _run_vm_worker(0u);
    if (mode == 2u && g_vm.num_workers > 1u) {{
        while (atomic_load_explicit(&g_vm.workers_done, memory_order_acquire) < (g_vm.num_workers - 1u)) {{}}
    }}
    double t1 = _now_us();

    uint32_t ok = 0u, flt = 0u, hits = 0u, pxor = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {{
        ok   += g_vm.accs[w].ok_cnt;
        flt  += g_vm.accs[w].fault_cnt;
        hits += g_vm.accs[w].tlb_hits;
        pxor ^= g_vm.accs[w].phys_xor;
    }}

    double el = t1 - t0;
    out->mode = mode;
    out->workers_used = nw;
    out->n_lookups = n_lookups;
    out->elapsed_us = el;
    out->m_trans_per_sec = (el > 0.0) ? ((double)n_lookups / el) : 0.0;
    out->ok_cnt = ok;
    out->fault_cnt = flt;
    out->tlb_hits = hits;
    out->phys_xor = pxor;
}}
"""


def emit_v42_vm_cuda_source() -> str:
    """Emit SM70+ CUDA Shootdown-Free Shared-Memory Warp-TLB Megakernel (`gno_v42_vm_megakernel.cu`)."""
    return """// GPU-Native OS v4.2: SM70+ Shootdown-Free Epoch-Tagged Shared-Memory Warp-TLB
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU virtual memory:
//   - `__shared__` 64-entry direct-mapped epoch-tagged TLB per thread block (1 KB SRAM).
//   - Shootdown-free invalidation: bumping global `asid_epoch` invalidates all stale SM TLBs
//     in O(1) without cross-SM IPIs or kernel barriers.
//   - Branchless permission enforcement + `__shfl_down_sync` physical-address telemetry reduction.

#include <stdint.h>

#define GNO_CUDA_VM_TLB_ENTRIES 64u

struct GnoCudaVmStats {
    uint32_t ok_cnt;
    uint32_t fault_cnt;
    uint32_t phys_xor;
};

extern "C" __global__ void gno_v42_vm_megakernel(
    const uint64_t* __restrict__ flat_ptes,
    const uint32_t* __restrict__ asid_epoch_ptr,
    const uint32_t* __restrict__ tr_vpage,
    const uint32_t* __restrict__ tr_offset,
    const uint32_t* __restrict__ tr_req,
    uint32_t n_lookups,
    GnoCudaVmStats* __restrict__ stats
) {
    __shared__ uint32_t s_tag[GNO_CUDA_VM_TLB_ENTRIES];
    __shared__ uint32_t s_phys[GNO_CUDA_VM_TLB_ENTRIES];
    __shared__ uint32_t s_perm[GNO_CUDA_VM_TLB_ENTRIES];
    __shared__ uint32_t s_epoch[GNO_CUDA_VM_TLB_ENTRIES];

    const uint32_t cur_epoch = *asid_epoch_ptr;
    if (threadIdx.x < GNO_CUDA_VM_TLB_ENTRIES) {
        s_epoch[threadIdx.x] = 0u;
    }
    __syncthreads();

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t full_mask = 0xFFFFFFFFu;

    uint32_t ok = 0u, flt = 0u, pxor = 0u;
    for (uint32_t i = tid; i < n_lookups; i += stride) {
        uint32_t vp = tr_vpage[i];
        uint32_t off = tr_offset[i];
        uint32_t req = tr_req[i];
        uint32_t slot = vp & (GNO_CUDA_VM_TLB_ENTRIES - 1u);

        uint32_t perm, phys;
        if (s_epoch[slot] == cur_epoch && s_tag[slot] == vp) {
            perm = s_perm[slot];
            phys = s_phys[slot];
        } else {
            uint64_t pte = flat_ptes[vp];
            perm = (uint32_t)(pte & 0xFFu);
            phys = (uint32_t)(pte >> 32u);
            s_tag[slot] = vp;
            s_perm[slot] = perm;
            s_phys[slot] = phys;
            s_epoch[slot] = cur_epoch;
        }

        uint32_t is_ok = ((perm & req) == req);
        uint32_t paddr = (phys << 12u) | off;
        ok += is_ok;
        flt += (1u - is_ok);
        pxor ^= (paddr & (0u - is_ok));
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ok   += __shfl_down_sync(full_mask, ok, offset);
        flt  += __shfl_down_sync(full_mask, flt, offset);
        pxor ^= __shfl_down_sync(full_mask, pxor, offset);
    }

    if (lane == 0u) {
        atomicAdd(&stats->ok_cnt, ok);
        atomicAdd(&stats->fault_cnt, flt);
        atomicXor(&stats->phys_xor, pxor);
    }
}
"""


class GnoV42NativeKernel(GnoV41NativeKernel):
    """v4.2 Native Kernel: extends v4.1 with shootdown-free GNO-VM & Warp-TLB."""

    def __init__(self, mode: str = "opt"):
        super().__init__(mode=mode)
        self._v42_tmpdir = tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parent))
        self._v42_dir = Path(self._v42_tmpdir.name)
        self._vm_lib = self._compile_vm_lib()
        self._vm_lib.gno_v42_vm_init(1)

    def close(self) -> None:
        try:
            self._vm_lib.gno_v42_vm_shutdown()
        except Exception:
            pass
        self._v42_tmpdir.cleanup()
        super().close()

    def _compile_vm_lib(self) -> ctypes.CDLL:
        abi_v42 = Path(__file__).resolve().parent / "kernel_abi_v42.h"
        c_src = _emit_v42_vm_c(abi_v42)
        c_file = self._v42_dir / "gno_v42_vm.c"
        so_file = self._v42_dir / "gno_v42_vm.so"
        c_file.write_text(c_src, encoding="utf-8")

        gcc = shutil.which("gcc")
        if not gcc:
            raise RuntimeError("gcc not found for v4.2 GNO-VM compilation")
        cmd = [
            gcc, "-O3", "-march=native", "-std=c11", "-pthread",
            "-fPIC", "-shared", str(c_file), "-o", str(so_file),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"v4.2 GNO-VM compile failed:\n{res.stderr}")

        lib = ctypes.CDLL(str(so_file))
        lib.gno_v42_vm_init.argtypes = [ctypes.c_uint32]
        lib.gno_v42_vm_shutdown.argtypes = []
        lib.gno_v42_get_epoch.argtypes = []
        lib.gno_v42_get_epoch.restype = ctypes.c_uint32
        lib.gno_v42_mprotect.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        lib.gno_v42_munmap.argtypes = [ctypes.c_uint32]
        lib.gno_v42_translate_live.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        lib.gno_v42_translate_live.restype = ctypes.c_int32
        lib.gno_v42_run_vm_bench.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_CVmBenchResult),
        ]
        return lib

    def vm_get_epoch(self) -> int:
        return int(self._vm_lib.gno_v42_get_epoch())

    def vm_mprotect(self, vpage: int, new_perm: int) -> None:
        self._vm_lib.gno_v42_mprotect(vpage, new_perm)

    def vm_munmap(self, vpage: int) -> None:
        self._vm_lib.gno_v42_munmap(vpage)

    def vm_translate_live(self, vpage: int, req_perm: int) -> tuple[bool, int]:
        out = ctypes.c_uint32(0)
        rc = int(self._vm_lib.gno_v42_translate_live(vpage, req_perm, ctypes.byref(out)))
        return (rc == 0), int(out.value)

    def run_vm_bench(
        self,
        mode: str = "warp_tlb_epoch_mp",
        n_lookups: int = 1_048_576,
        num_workers: int | None = None,
    ) -> dict:
        mode_map = {"radix_4lvl_pointer_walk": 0, "flat_2lvl_scalar": 1, "warp_tlb_epoch_mp": 2}
        if mode not in mode_map:
            raise ValueError(f"Unknown GNO-VM mode: {mode}")
        avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        nw = num_workers if num_workers is not None else max(1, avail)
        res = _CVmBenchResult()
        self._vm_lib.gno_v42_run_vm_bench(mode_map[mode], n_lookups, nw, ctypes.byref(res))
        return {
            "mode": mode,
            "workers": int(res.workers_used),
            "n_lookups": int(res.n_lookups),
            "elapsed_us": float(res.elapsed_us),
            "m_trans_per_sec": float(res.m_trans_per_sec),
            "ok_cnt": int(res.ok_cnt),
            "fault_cnt": int(res.fault_cnt),
            "tlb_hits": int(res.tlb_hits),
            "phys_xor": int(res.phys_xor),
        }
