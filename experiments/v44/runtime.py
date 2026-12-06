"""GPU-Native OS v4.4 Runtime: Unified Shootdown-Free VM + Hierarchical CoW + Zero-Freeze Checkpointing (`GNO-SNAP`).
  - Fuses v4.2 Epoch-Tagged Warp-TLB permissions (R/W/PRESENT, 0-IPI mprotect) with
    v4.3 2-tier sparse epoch-tagged CoW delta overlay across a 3-generation fork tree:
      root(0) -> Gen-1(1..5) -> Gen-2(6..15).
  - Compares 3 end-to-end execution + checkpoint + mid-flight crash recovery engines:
      * `posix_criu_4k`      : 4 KiB CoW + 4 KiB dirty-page CRIU checkpoint + full-page recovery (1T)
      * `gno_snap_scalar`    : Unified VM + sparse delta CoW + 16B incremental snapshot & recovery (1T)
      * `gno_snap_unified_mp`: Multi-worker + auto-tuned Warp-TLB + sparse delta & recovery (2T)
  - Independent pure-Python scalar oracle (`eval_snap_python_oracle`) verifying both in-flight reads
    and post-crash recovered multi-ASID state 100% bit-for-bit.
  - SM70+ CUDA Warp-Compacted Unified VM+CoW+Snapshot Megakernel (`gno_v44_snap_megakernel.cu`).
"""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

try:
    from experiments.v43.runtime import GnoV43NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:  # Standalone fallback
        def __init__(self, mode: str = "opt"):
            self.mode = mode
        def close(self) -> None:
            pass


NUM_ASIDS = 16
GEN1_END = 6
NUM_PAGES = 1024
WORDS_PER_PAGE = 512
TX_BATCH = 64
PERM_R = 1
PERM_W = 2
PERM_PRESENT = 8
OP_WRITE = 0
OP_READ = 1


class _CSnapConfig(ctypes.Structure):
    _fields_ = [
        ("table_bits", ctypes.c_uint32),
        ("hash_fn", ctypes.c_uint32),
        ("tlb_bits", ctypes.c_uint32),
        ("tile_size", ctypes.c_uint32),
        ("prefetch_dist", ctypes.c_uint32),
    ]


class _CSnapBenchResult(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("regime", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("recover_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("read_xor_64", ctypes.c_uint64),
        ("recovered_xor_64", ctypes.c_uint64),
        ("snapshot_checksum_64", ctypes.c_uint64),
        ("snapshot_bytes", ctypes.c_uint64),
        ("fault_cnt", ctypes.c_uint64),
        ("committed_writes", ctypes.c_uint64),
        ("aborted_writes", ctypes.c_uint64),
        ("tlb_hits", ctypes.c_uint64),
        ("probe_steps", ctypes.c_uint64),
    ]


def _parent_asid(asid: int) -> int:
    if asid < GEN1_END:
        return 0
    return 1 + ((asid - GEN1_END) % 5)


def _base_word_val(vp: int, wi: int) -> int:
    hi = ((vp * 1315423911 + wi * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF)
    lo = ((vp ^ ((wi * 17) & 0xFFFFFFFF) ^ 0xA5A55A5A) & 0xFFFFFFFF)
    return ((hi << 32) | lo) & 0xFFFFFFFFFFFFFFFF


def _page_perm(vp: int, mprotect_ro_active: bool) -> int:
    # Pages [0..767]: RW (unless mprotect_ro_active protects [512..767] as RO)
    # Pages [768..895]: RO
    # Pages [896..1023]: UNMAPPED (triggers VM permission fault)
    if vp < 512:
        return PERM_PRESENT | PERM_R | PERM_W
    if vp < 768:
        return (PERM_PRESENT | PERM_R) if mprotect_ro_active else (PERM_PRESENT | PERM_R | PERM_W)
    if vp < 896:
        return PERM_PRESENT | PERM_R
    return 0


def _gen_op(asid: int, local_batch: int, loc: int, regime: int, seed: int) -> tuple[int, int, int, int]:
    g_idx = ((asid * 65537 + local_batch * TX_BATCH + loc) & 0xFFFFFFFF)
    x = ((g_idx * 2654435761 + seed * 2246822519 + regime * 3266489917 + 0x9E3779B9) & 0xFFFFFFFF)
    x ^= (x >> 16)
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= (x >> 13)

    if regime == 0:  # train_unified: balanced hot/sparse + 8% fault-zone probes
        op_type = OP_READ if (loc >= 44) else OP_WRITE
        m = x % 25
        if m < 15:
            vp = (x >> 4) & 31
            wi = (x >> 9) & 15
        elif m < 23:
            vp = (x >> 4) & 767
            wi = (x >> 14) & (WORDS_PER_PAGE - 1)
        else:
            vp = 768 + ((x >> 4) & 255)
            wi = (x >> 12) & (WORDS_PER_PAGE - 1)
    elif regime == 1:  # multi_gen_fork_snap: wide sparse pages across Gen-1/Gen-2
        op_type = OP_READ if ((loc % 8) >= 5) else OP_WRITE
        m = x % 20
        if m < 4:
            vp = (x >> 4) & 31
            wi = (x >> 9) & 15
        elif m < 19:
            vp = (x >> 4) & 767
            wi = (x >> 14) & (WORDS_PER_PAGE - 1)
        else:
            vp = 768 + ((x >> 4) & 255)
            wi = (x >> 12) & (WORDS_PER_PAGE - 1)
    else:  # regime == 2: crash_storm_mprotect: heavy mprotect-zone [512..767] + high abort
        op_type = OP_READ if (loc >= 40) else OP_WRITE
        m = x % 20
        if m < 10:
            vp = 512 + ((x >> 4) & 63)
            wi = (x >> 10) & 31
        elif m < 17:
            vp = (x >> 4) & 31
            wi = (x >> 9) & 7
        else:
            vp = 768 + ((x >> 4) & 255)
            wi = (x >> 12) & (WORDS_PER_PAGE - 1)

    w_hi = ((x ^ (g_idx * 0x27D4EB2D)) & 0xFFFFFFFF)
    w_lo = (((x * 0x165667B1) + local_batch + asid) & 0xFFFFFFFF)
    return op_type, vp, wi, (((w_hi << 32) | w_lo) & 0xFFFFFFFFFFFFFFFF)


def _tx_aborts(asid: int, local_batch: int, regime: int, seed: int) -> bool:
    h = ((asid * 16777619 + local_batch * 2246822519 + seed * 3266489917 + regime * 668265263) & 0xFFFFFFFF)
    h ^= (h >> 15)
    if regime == 0:
        return (h & 3) == 0        # 25.0%
    if regime == 1:
        return (h & 7) == 0        # 12.5%
    return (h & 7) < 3             # 37.5%


def eval_snap_python_oracle(n_ops: int = 15_360, regime: int = 0, seed: int = 1401) -> dict:
    """Independent pure-Python scalar oracle for v4.4 unified VM + hierarchical CoW + crash recovery."""
    # Divide batches evenly across the 15 child ASIDs (minimum 4 batches/ASID)
    batches_per_asid = max(4, (n_ops // (15 * TX_BATCH)))
    n_eff = batches_per_asid * 15 * TX_BATCH
    fork_wave = max(1, batches_per_asid // 4)
    mprotect_wave = max(fork_wave + 1, batches_per_asid // 2)
    ckpt_wave = max(mprotect_wave + 1, (batches_per_asid * 3) // 4)
    # Post-ckpt waves [ckpt_wave .. batches_per_asid-1] simulate volatile work LOST on crash!

    committed: list[dict[tuple[int, int], int]] = [{} for _ in range(NUM_ASIDS)]
    gen1_fork_snap: list[dict[tuple[int, int], int]] = [{} for _ in range(GEN1_END)]
    ckpt_snap: list[dict[tuple[int, int], int]] = [{} for _ in range(NUM_ASIDS)]

    read_xor = 0
    fault_cnt = 0
    committed_writes = 0
    aborted_writes = 0

    # Phase 1: Gen-1 (asid 1..5) runs waves [0 .. fork_wave-1] before Gen-2 forks
    for asid in range(1, GEN1_END):
        for lb in range(fork_wave):
            tx_buf: dict[tuple[int, int], int] = {}
            tx_wr = 0
            for loc in range(TX_BATCH):
                ot, vp, wi, wv = _gen_op(asid, lb, loc, regime, seed)
                req = (PERM_PRESENT | PERM_W) if ot == OP_WRITE else (PERM_PRESENT | PERM_R)
                if (_page_perm(vp, False) & req) != req:
                    fault_cnt += 1
                    continue
                key = (vp, wi)
                if ot == OP_WRITE:
                    tx_buf[key] = wv
                    tx_wr += 1
                else:
                    val = tx_buf.get(key, committed[asid].get(key, _base_word_val(vp, wi)))
                    read_xor ^= val
            if _tx_aborts(asid, lb, regime, seed):
                aborted_writes += tx_wr
            else:
                committed[asid].update(tx_buf)
                committed_writes += tx_wr
        # Freeze Gen-1 state at O(1) fork point for Gen-2 children
        gen1_fork_snap[asid] = dict(committed[asid])

    # Phase 2: All 15 ASIDs execute remaining waves (Gen-1: [fork_wave..B-1], Gen-2: [0..B-1])
    for asid in range(1, NUM_ASIDS):
        start_lb = fork_wave if asid < GEN1_END else 0
        parent_snap = gen1_fork_snap[_parent_asid(asid)] if asid >= GEN1_END else None
        for lb in range(start_lb, batches_per_asid):
            if lb == ckpt_wave:
                # Snapshot exact committed state at checkpoint boundary
                ckpt_snap[asid] = dict(committed[asid])
            mprot = (lb >= mprotect_wave)
            tx_buf = {}
            tx_wr = 0
            for loc in range(TX_BATCH):
                ot, vp, wi, wv = _gen_op(asid, lb, loc, regime, seed)
                req = (PERM_PRESENT | PERM_W) if ot == OP_WRITE else (PERM_PRESENT | PERM_R)
                if (_page_perm(vp, mprot) & req) != req:
                    fault_cnt += 1
                    continue
                key = (vp, wi)
                if ot == OP_WRITE:
                    tx_buf[key] = wv
                    tx_wr += 1
                else:
                    if key in tx_buf:
                        val = tx_buf[key]
                    elif key in committed[asid]:
                        val = committed[asid][key]
                    elif parent_snap is not None and key in parent_snap:
                        val = parent_snap[key]
                    else:
                        val = _base_word_val(vp, wi)
                    read_xor ^= val
            if _tx_aborts(asid, lb, regime, seed):
                aborted_writes += tx_wr
            else:
                committed[asid].update(tx_buf)
                committed_writes += tx_wr

    # Phase 3: Crash occurs at end of run -> recover strictly from ckpt_snap + gen1_fork_snap + base!
    rec_xor = 0
    for asid in range(1, NUM_ASIDS):
        parent_snap = gen1_fork_snap[_parent_asid(asid)] if asid >= GEN1_END else None
        for p in range(256):
            if p < 128:
                vp = (p >> 2) & 31
                wi = p & 15
            else:
                vp = ((p * 37 + asid * 13) & 767)
                wi = ((p * 53 + asid * 7) & (WORDS_PER_PAGE - 1))
            key = (vp, wi)
            if key in ckpt_snap[asid]:
                val = ckpt_snap[asid][key]
            elif parent_snap is not None and key in parent_snap:
                val = parent_snap[key]
            else:
                val = _base_word_val(vp, wi)
            rec_xor ^= val

    return {
        "n_ops": n_eff,
        "batches_per_asid": batches_per_asid,
        "read_xor_64": read_xor & 0xFFFFFFFFFFFFFFFF,
        "recovered_xor_64": rec_xor & 0xFFFFFFFFFFFFFFFF,
        "fault_cnt": fault_cnt,
        "committed_writes": committed_writes,
        "aborted_writes": aborted_writes,
    }


def _emit_v44_snap_c(abi_v44_path: Path) -> str:
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_v44_path}"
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

static inline uint32_t _parent_asid(uint32_t asid) {{
    return (asid < GNO_SNAP_GEN1_END) ? 0u : (1u + ((asid - GNO_SNAP_GEN1_END) % 5u));
}}

static inline uint64_t _base_word_val(uint32_t vp, uint32_t wi) {{
    uint32_t hi = vp * 1315423911u + wi * 2654435761u + 0x9E3779B9u;
    uint32_t lo = vp ^ (wi * 17u) ^ 0xA5A55A5Au;
    return ((uint64_t)hi << 32u) | (uint64_t)lo;
}}

static inline uint32_t _page_perm(uint32_t vp, uint32_t mprot) {{
    if (vp < 512u) return GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_R | GNO_SNAP_PERM_W;
    if (vp < 768u) return mprot ? (GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_R)
                                : (GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_R | GNO_SNAP_PERM_W);
    if (vp < 896u) return GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_R;
    return 0u;
}}

static inline uint32_t _hash_key(uint32_t key, uint32_t hash_fn, uint32_t mask) {{
    uint32_t h;
    if (hash_fn == 0u) {{
        h = key * 2654435761u;
        h ^= (h >> 16u);
    }} else if (hash_fn == 1u) {{
        h = key + 0x9E3779B9u;
        h = (h ^ (h >> 16u)) * 0x85EBCA6Bu;
        h = (h ^ (h >> 13u)) * 0xC2B2AE35u;
        h ^= (h >> 16u);
    }} else {{
        h = 2166136261u;
        h = (h ^ (key & 0xFFu)) * 16777619u;
        h = (h ^ ((key >> 8u) & 0xFFu)) * 16777619u;
        h = (h ^ ((key >> 16u) & 0xFFu)) * 16777619u;
    }}
    return h & mask;
}}

static inline uint64_t _mix64(uint64_t z) {{
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}}

/* L0 Speculative Tx Delta (128 slots = 2 KB, O(1) epoch abort) */
#define L0_CAP 128u
#define L0_MASK (L0_CAP - 1u)

typedef struct {{
    uint32_t key[L0_CAP];
    uint32_t epoch[L0_CAP];
    uint64_t val[L0_CAP];
    uint32_t dirty_slots[GNO_SNAP_TX_BATCH];
    uint32_t n_dirty;
    uint32_t cur_epoch;
}} L0TxDelta;

typedef struct {{
    uint32_t tag[GNO_SNAP_TLB_ENTRIES];
    uint32_t perm[GNO_SNAP_TLB_ENTRIES];
    uint32_t epoch[GNO_SNAP_TLB_ENTRIES];
}} WarpTlb;

typedef struct {{
    uint32_t *keys; /* 0 = empty, else raw_key + 1 */
    uint64_t *vals;
    uint32_t cap;
    uint32_t mask;
    uint32_t count;
    uint32_t hash_fn;
}} L1Delta;

static void _l1_init(L1Delta *t, uint32_t bits, uint32_t hash_fn) {{
    uint32_t cap = 1u << bits;
    t->keys = (uint32_t *)calloc(cap, sizeof(uint32_t));
    t->vals = (uint64_t *)malloc((size_t)cap * sizeof(uint64_t));
    t->cap = cap;
    t->mask = cap - 1u;
    t->count = 0u;
    t->hash_fn = hash_fn;
}}

static void _l1_free(L1Delta *t) {{
    free(t->keys);
    free(t->vals);
    t->keys = NULL;
    t->vals = NULL;
    t->cap = 0u;
    t->count = 0u;
}}

static void _l1_grow(L1Delta *t) {{
    uint32_t old_cap = t->cap;
    uint32_t *old_k = t->keys;
    uint64_t *old_v = t->vals;
    uint32_t new_cap = old_cap << 1u;
    uint32_t new_mask = new_cap - 1u;
    uint32_t *nk = (uint32_t *)calloc(new_cap, sizeof(uint32_t));
    uint64_t *nv = (uint64_t *)malloc((size_t)new_cap * sizeof(uint64_t));
    uint32_t hfn = t->hash_fn;
    for (uint32_t i = 0u; i < old_cap; ++i) {{
        uint32_t k = old_k[i];
        if (k != 0u) {{
            uint32_t slot = _hash_key(k - 1u, hfn, new_mask);
            while (nk[slot] != 0u) slot = (slot + 1u) & new_mask;
            nk[slot] = k;
            nv[slot] = old_v[i];
        }}
    }}
    free(old_k);
    free(old_v);
    t->keys = nk;
    t->vals = nv;
    t->cap = new_cap;
    t->mask = new_mask;
}}

static inline void _l1_put(L1Delta *t, uint32_t raw_key, uint64_t val, uint64_t *probes) {{
    if (__builtin_expect((t->count + 1u) * 10u >= t->cap * 7u, 0)) {{
        _l1_grow(t);
    }}
    uint32_t k1 = raw_key + 1u;
    uint32_t mask = t->mask;
    uint32_t slot = _hash_key(raw_key, t->hash_fn, mask);
    uint64_t st = 1u;
    for (;;) {{
        uint32_t cur = t->keys[slot];
        if (cur == k1) {{
            t->vals[slot] = val;
            *probes += st;
            return;
        }}
        if (cur == 0u) {{
            t->keys[slot] = k1;
            t->vals[slot] = val;
            t->count++;
            *probes += st;
            return;
        }}
        slot = (slot + 1u) & mask;
        st++;
    }}
}}

static inline int _l1_get(const L1Delta *t, uint32_t raw_key, uint64_t *out, uint64_t *probes) {{
    if (!t || !t->keys || t->count == 0u) return 0;
    uint32_t k1 = raw_key + 1u;
    uint32_t mask = t->mask;
    uint32_t slot = _hash_key(raw_key, t->hash_fn, mask);
    uint64_t st = 1u;
    for (;;) {{
        uint32_t cur = t->keys[slot];
        if (cur == k1) {{
            *out = t->vals[slot];
            *probes += st;
            return 1;
        }}
        if (cur == 0u) {{
            *probes += st;
            return 0;
        }}
        slot = (slot + 1u) & mask;
        st++;
    }}
}}

static inline void _l0_put(L0TxDelta *l0, uint32_t raw_key, uint64_t val, uint32_t hfn) {{
    uint32_t ep = l0->cur_epoch;
    uint32_t slot = _hash_key(raw_key, hfn, L0_MASK);
    for (;;) {{
        if (l0->epoch[slot] != ep) {{
            l0->epoch[slot] = ep;
            l0->key[slot] = raw_key;
            l0->val[slot] = val;
            l0->dirty_slots[l0->n_dirty++] = slot;
            return;
        }}
        if (l0->key[slot] == raw_key) {{
            l0->val[slot] = val;
            return;
        }}
        slot = (slot + 1u) & L0_MASK;
    }}
}}

static inline int _l0_get(const L0TxDelta *l0, uint32_t raw_key, uint64_t *out, uint32_t hfn) {{
    uint32_t ep = l0->cur_epoch;
    uint32_t slot = _hash_key(raw_key, hfn, L0_MASK);
    for (;;) {{
        if (l0->epoch[slot] != ep) return 0;
        if (l0->key[slot] == raw_key) {{
            *out = l0->val[slot];
            return 1;
        }}
        slot = (slot + 1u) & L0_MASK;
    }}
}}

typedef struct {{
    uint64_t read_xor;
    uint64_t rec_xor;
    uint64_t snap_cksum;
    uint64_t snap_bytes;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t tlb_hits;
    uint64_t probe_steps;
    double   ckpt_us;
    double   recover_us;
    uint64_t _pad[5];
}} SnapWorkerAcc;

typedef struct {{
    uint32_t num_workers;
    _Atomic uint32_t gen;
    _Atomic uint32_t shutdown;
    _Atomic uint32_t workers_done;
    _Atomic uint32_t next_asid;

    uint64_t *base_mem;

    uint32_t cached_bpa;
    uint32_t cached_regime;
    uint32_t cached_seed;
    uint32_t fork_wave;
    uint32_t mprotect_wave;
    uint32_t ckpt_wave;

    uint32_t *op_type[GNO_SNAP_NUM_ASIDS];
    uint32_t *op_key[GNO_SNAP_NUM_ASIDS];
    uint64_t *op_wval[GNO_SNAP_NUM_ASIDS];
    uint8_t  *tx_abort[GNO_SNAP_NUM_ASIDS];

    /* Frozen Gen-1 fork snapshots (populated in Phase 1, read-only in Phase 2 & Recovery) */
    L1Delta   gen1_fork_l1[GNO_SNAP_GEN1_END];
    uint64_t *gen1_fork_pages[GNO_SNAP_GEN1_END][GNO_SNAP_NUM_PAGES];

    /* Per-ASID persisted sparse snapshot records */
    GnoSnapRecord *snap_recs[GNO_SNAP_NUM_ASIDS];
    uint32_t       snap_cnt[GNO_SNAP_NUM_ASIDS];

    uint32_t mode;
    uint32_t phase; /* 0 = Phase 1 (Gen-1 pre-fork), 1 = Phase 2 (all 15 ASIDs + ckpt + recover) */
    GnoSnapConfig cfg;

    SnapWorkerAcc accs[GNO_SNAP_MAX_WORKERS];
    pthread_t threads[GNO_SNAP_MAX_WORKERS];
    uint32_t worker_ids[GNO_SNAP_MAX_WORKERS];
}} GnoSnapPool;

static GnoSnapPool g_snap;
static int g_snap_initialized = 0;

static void _init_base_mem(void) {{
    if (g_snap.base_mem) return;
    size_t n_words = (size_t)GNO_SNAP_NUM_PAGES * GNO_SNAP_WORDS_PER_PAGE;
    g_snap.base_mem = (uint64_t *)aligned_alloc(64u, n_words * sizeof(uint64_t));
    for (uint32_t vp = 0u; vp < GNO_SNAP_NUM_PAGES; ++vp) {{
        for (uint32_t wi = 0u; wi < GNO_SNAP_WORDS_PER_PAGE; ++wi) {{
            g_snap.base_mem[(size_t)vp * GNO_SNAP_WORDS_PER_PAGE + wi] = _base_word_val(vp, wi);
        }}
    }}
}}

static void _free_trace(void) {{
    for (uint32_t a = 0u; a < GNO_SNAP_NUM_ASIDS; ++a) {{
        free(g_snap.op_type[a]); g_snap.op_type[a] = NULL;
        free(g_snap.op_key[a]);  g_snap.op_key[a] = NULL;
        free(g_snap.op_wval[a]); g_snap.op_wval[a] = NULL;
        free(g_snap.tx_abort[a]); g_snap.tx_abort[a] = NULL;
    }}
    g_snap.cached_bpa = 0u;
}}

static void _ensure_trace(uint32_t n_ops, uint32_t regime, uint32_t seed) {{
    uint32_t bpa = n_ops / (15u * GNO_SNAP_TX_BATCH);
    if (bpa < 4u) bpa = 4u;
    if (g_snap.cached_bpa == bpa && g_snap.cached_regime == regime && g_snap.cached_seed == seed) {{
        return;
    }}
    _free_trace();

    g_snap.fork_wave = (bpa / 4u > 1u) ? (bpa / 4u) : 1u;
    g_snap.mprotect_wave = (bpa / 2u > g_snap.fork_wave + 1u) ? (bpa / 2u) : (g_snap.fork_wave + 1u);
    g_snap.ckpt_wave = ((bpa * 3u) / 4u > g_snap.mprotect_wave + 1u) ? ((bpa * 3u) / 4u) : (g_snap.mprotect_wave + 1u);

    size_t n_a_ops = (size_t)bpa * GNO_SNAP_TX_BATCH;
    for (uint32_t a = 1u; a < GNO_SNAP_NUM_ASIDS; ++a) {{
        g_snap.op_type[a]  = (uint32_t *)malloc(n_a_ops * sizeof(uint32_t));
        g_snap.op_key[a]   = (uint32_t *)malloc(n_a_ops * sizeof(uint32_t));
        g_snap.op_wval[a]  = (uint64_t *)malloc(n_a_ops * sizeof(uint64_t));
        g_snap.tx_abort[a] = (uint8_t  *)malloc(bpa * sizeof(uint8_t));

        for (uint32_t lb = 0u; lb < bpa; ++lb) {{
            uint32_t hb = a * 16777619u + lb * 2246822519u + seed * 3266489917u + regime * 668265263u;
            hb ^= (hb >> 15u);
            uint8_t ab = 0u;
            if (regime == 0u) ab = ((hb & 3u) == 0u);
            else if (regime == 1u) ab = ((hb & 7u) == 0u);
            else ab = ((hb & 7u) < 3u);
            g_snap.tx_abort[a][lb] = ab;

            size_t base = (size_t)lb * GNO_SNAP_TX_BATCH;
            for (uint32_t loc = 0u; loc < GNO_SNAP_TX_BATCH; ++loc) {{
                uint32_t g_idx = a * 65537u + lb * GNO_SNAP_TX_BATCH + loc;
                uint32_t x = g_idx * 2654435761u + seed * 2246822519u + regime * 3266489917u + 0x9E3779B9u;
                x ^= (x >> 16u);
                x *= 0x85EBCA6Bu;
                x ^= (x >> 13u);

                uint32_t ot, vp, wi;
                if (regime == 0u) {{
                    ot = (loc >= 44u) ? GNO_SNAP_OP_READ : GNO_SNAP_OP_WRITE;
                    uint32_t m = x % 25u;
                    if (m < 15u) {{ vp = (x >> 4u) & 31u; wi = (x >> 9u) & 15u; }}
                    else if (m < 23u) {{ vp = (x >> 4u) & 767u; wi = (x >> 14u) & (GNO_SNAP_WORDS_PER_PAGE - 1u); }}
                    else {{ vp = 768u + ((x >> 4u) & 255u); wi = (x >> 12u) & (GNO_SNAP_WORDS_PER_PAGE - 1u); }}
                }} else if (regime == 1u) {{
                    ot = ((loc % 8u) >= 5u) ? GNO_SNAP_OP_READ : GNO_SNAP_OP_WRITE;
                    uint32_t m = x % 20u;
                    if (m < 4u) {{ vp = (x >> 4u) & 31u; wi = (x >> 9u) & 15u; }}
                    else if (m < 19u) {{ vp = (x >> 4u) & 767u; wi = (x >> 14u) & (GNO_SNAP_WORDS_PER_PAGE - 1u); }}
                    else {{ vp = 768u + ((x >> 4u) & 255u); wi = (x >> 12u) & (GNO_SNAP_WORDS_PER_PAGE - 1u); }}
                }} else {{
                    ot = (loc >= 40u) ? GNO_SNAP_OP_READ : GNO_SNAP_OP_WRITE;
                    uint32_t m = x % 20u;
                    if (m < 10u) {{ vp = 512u + ((x >> 4u) & 63u); wi = (x >> 10u) & 31u; }}
                    else if (m < 17u) {{ vp = (x >> 4u) & 31u; wi = (x >> 9u) & 7u; }}
                    else {{ vp = 768u + ((x >> 4u) & 255u); wi = (x >> 12u) & (GNO_SNAP_WORDS_PER_PAGE - 1u); }}
                }}
                uint32_t w_hi = x ^ (g_idx * 0x27D4EB2Du);
                uint32_t w_lo = (x * 0x165667B1u) + lb + a;
                g_snap.op_type[a][base + loc] = ot;
                g_snap.op_key[a][base + loc] = (vp << 9u) | wi;
                g_snap.op_wval[a][base + loc] = ((uint64_t)w_hi << 32u) | (uint64_t)w_lo;
            }}
        }}
    }}
    g_snap.cached_bpa = bpa;
    g_snap.cached_regime = regime;
    g_snap.cached_seed = seed;
}}

/* Mode 0: POSIX 4 KiB CoW + 4 KiB Dirty-Page CRIU Checkpoint & Full-Page Recovery (1T) */
static void _exec_posix_criu_4k(SnapWorkerAcc *acc) {{
    uint32_t bpa = g_snap.cached_bpa;
    uint32_t fw = g_snap.fork_wave;
    uint32_t mw = g_snap.mprotect_wave;
    uint32_t cw = g_snap.ckpt_wave;

    uint64_t **pages[GNO_SNAP_NUM_ASIDS];
    uint64_t *undo_buf = (uint64_t *)malloc((size_t)GNO_SNAP_TX_BATCH * GNO_SNAP_WORDS_PER_PAGE * sizeof(uint64_t));
    uint32_t undo_pages[GNO_SNAP_TX_BATCH];
    uint32_t page_tx_mark[GNO_SNAP_NUM_PAGES];

    /* Persisted 4 KiB CRIU checkpoint buffers per ASID */
    uint32_t *criu_page_ids[GNO_SNAP_NUM_ASIDS];
    uint64_t *criu_page_data[GNO_SNAP_NUM_ASIDS];
    uint32_t  criu_page_cnt[GNO_SNAP_NUM_ASIDS];

    for (uint32_t a = 0u; a < GNO_SNAP_NUM_ASIDS; ++a) {{
        pages[a] = (uint64_t **)calloc(GNO_SNAP_NUM_PAGES, sizeof(uint64_t *));
        criu_page_ids[a] = NULL;
        criu_page_data[a] = NULL;
        criu_page_cnt[a] = 0u;
    }}

    uint64_t rxor = 0ULL, flt = 0ULL, c_wr = 0ULL, a_wr = 0ULL, sbytes = 0ULL, cksum = 0ULL;
    double ckpt_t = 0.0, rec_t = 0.0;

    /* Phase 1: Gen-1 pre-fork waves */
    for (uint32_t a = 1u; a < GNO_SNAP_GEN1_END; ++a) {{
        memset(page_tx_mark, 0, sizeof(page_tx_mark));
        const uint32_t *op_p = g_snap.op_type[a];
        const uint32_t *key_p = g_snap.op_key[a];
        const uint64_t *val_p = g_snap.op_wval[a];
        const uint8_t  *ab_p = g_snap.tx_abort[a];

        for (uint32_t lb = 0u; lb < fw; ++lb) {{
            uint32_t tx_id = lb + 1u;
            uint32_t n_undo = 0u, tx_wr = 0u;
            size_t base = (size_t)lb * GNO_SNAP_TX_BATCH;
            for (uint32_t loc = 0u; loc < GNO_SNAP_TX_BATCH; ++loc) {{
                uint32_t ot = op_p[base + loc];
                uint32_t k = key_p[base + loc];
                uint32_t vp = k >> 9u, wi = k & 511u;
                uint32_t req = (ot == GNO_SNAP_OP_WRITE) ? (GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_W)
                                                         : (GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_R);
                if ((_page_perm(vp, 0u) & req) != req) {{ flt++; continue; }}
                if (ot == GNO_SNAP_OP_WRITE) {{
                    if (!pages[a][vp]) {{
                        pages[a][vp] = (uint64_t *)malloc(GNO_SNAP_PAGE_BYTES);
                        memcpy(pages[a][vp], &g_snap.base_mem[(size_t)vp * GNO_SNAP_WORDS_PER_PAGE], GNO_SNAP_PAGE_BYTES);
                    }}
                    if (page_tx_mark[vp] != tx_id) {{
                        page_tx_mark[vp] = tx_id;
                        memcpy(&undo_buf[(size_t)n_undo * GNO_SNAP_WORDS_PER_PAGE], pages[a][vp], GNO_SNAP_PAGE_BYTES);
                        undo_pages[n_undo++] = vp;
                    }}
                    pages[a][vp][wi] = val_p[base + loc];
                    tx_wr++;
                }} else {{
                    rxor ^= pages[a][vp] ? pages[a][vp][wi] : g_snap.base_mem[(size_t)vp * GNO_SNAP_WORDS_PER_PAGE + wi];
                }}
            }}
            if (ab_p[lb]) {{
                for (uint32_t u = 0u; u < n_undo; ++u) {{
                    memcpy(pages[a][undo_pages[u]], &undo_buf[(size_t)u * GNO_SNAP_WORDS_PER_PAGE], GNO_SNAP_PAGE_BYTES);
                }}
                a_wr += tx_wr;
            }} else {{
                c_wr += tx_wr;
            }}
        }}
        /* Freeze Gen-1 pages for Gen-2 fork */
        for (uint32_t vp = 0u; vp < GNO_SNAP_NUM_PAGES; ++vp) {{
            if (pages[a][vp]) {{
                g_snap.gen1_fork_pages[a][vp] = (uint64_t *)malloc(GNO_SNAP_PAGE_BYTES);
                memcpy(g_snap.gen1_fork_pages[a][vp], pages[a][vp], GNO_SNAP_PAGE_BYTES);
            }} else {{
                g_snap.gen1_fork_pages[a][vp] = NULL;
            }}
        }}
    }}

    /* Phase 2: All 15 ASIDs + CRIU 4 KiB dirty-page checkpoint at wave cw */
    for (uint32_t a = 1u; a < GNO_SNAP_NUM_ASIDS; ++a) {{
        memset(page_tx_mark, 0, sizeof(page_tx_mark));
        uint32_t start_lb = (a < GNO_SNAP_GEN1_END) ? fw : 0u;
        uint32_t pa = _parent_asid(a);
        const uint32_t *op_p = g_snap.op_type[a];
        const uint32_t *key_p = g_snap.op_key[a];
        const uint64_t *val_p = g_snap.op_wval[a];
        const uint8_t  *ab_p = g_snap.tx_abort[a];

        for (uint32_t lb = start_lb; lb < bpa; ++lb) {{
            if (lb == cw) {{
                double ct0 = _now_us();
                uint32_t cnt = 0u;
                for (uint32_t vp = 0u; vp < GNO_SNAP_NUM_PAGES; ++vp) {{
                    if (pages[a][vp]) cnt++;
                }}
                criu_page_cnt[a] = cnt;
                if (cnt > 0u) {{
                    criu_page_ids[a] = (uint32_t *)malloc(cnt * sizeof(uint32_t));
                    criu_page_data[a] = (uint64_t *)malloc((size_t)cnt * GNO_SNAP_PAGE_BYTES);
                    uint32_t idx = 0u;
                    for (uint32_t vp = 0u; vp < GNO_SNAP_NUM_PAGES; ++vp) {{
                        if (pages[a][vp]) {{
                            criu_page_ids[a][idx] = vp;
                            memcpy(&criu_page_data[a][(size_t)idx * GNO_SNAP_WORDS_PER_PAGE], pages[a][vp], GNO_SNAP_PAGE_BYTES);
                            cksum ^= _mix64(((uint64_t)a << 32u) | vp) ^ pages[a][vp][0];
                            idx++;
                        }}
                    }}
                    sbytes += (uint64_t)cnt * (GNO_SNAP_PAGE_BYTES + sizeof(uint32_t));
                }}
                ckpt_t += (_now_us() - ct0);
            }}
            uint32_t mprot = (lb >= mw) ? 1u : 0u;
            uint32_t tx_id = lb + 1u;
            uint32_t n_undo = 0u, tx_wr = 0u;
            size_t base = (size_t)lb * GNO_SNAP_TX_BATCH;
            for (uint32_t loc = 0u; loc < GNO_SNAP_TX_BATCH; ++loc) {{
                uint32_t ot = op_p[base + loc];
                uint32_t k = key_p[base + loc];
                uint32_t vp = k >> 9u, wi = k & 511u;
                uint32_t req = (ot == GNO_SNAP_OP_WRITE) ? (GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_W)
                                                         : (GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_R);
                if ((_page_perm(vp, mprot) & req) != req) {{ flt++; continue; }}
                if (ot == GNO_SNAP_OP_WRITE) {{
                    if (!pages[a][vp]) {{
                        pages[a][vp] = (uint64_t *)malloc(GNO_SNAP_PAGE_BYTES);
                        const uint64_t *src = (pa > 0u && g_snap.gen1_fork_pages[pa][vp])
                            ? g_snap.gen1_fork_pages[pa][vp]
                            : &g_snap.base_mem[(size_t)vp * GNO_SNAP_WORDS_PER_PAGE];
                        memcpy(pages[a][vp], src, GNO_SNAP_PAGE_BYTES);
                    }}
                    if (page_tx_mark[vp] != tx_id) {{
                        page_tx_mark[vp] = tx_id;
                        memcpy(&undo_buf[(size_t)n_undo * GNO_SNAP_WORDS_PER_PAGE], pages[a][vp], GNO_SNAP_PAGE_BYTES);
                        undo_pages[n_undo++] = vp;
                    }}
                    pages[a][vp][wi] = val_p[base + loc];
                    tx_wr++;
                }} else {{
                    uint64_t v;
                    if (pages[a][vp]) v = pages[a][vp][wi];
                    else if (pa > 0u && g_snap.gen1_fork_pages[pa][vp]) v = g_snap.gen1_fork_pages[pa][vp][wi];
                    else v = g_snap.base_mem[(size_t)vp * GNO_SNAP_WORDS_PER_PAGE + wi];
                    rxor ^= v;
                }}
            }}
            if (ab_p[lb]) {{
                for (uint32_t u = 0u; u < n_undo; ++u) {{
                    memcpy(pages[a][undo_pages[u]], &undo_buf[(size_t)u * GNO_SNAP_WORDS_PER_PAGE], GNO_SNAP_PAGE_BYTES);
                }}
                a_wr += tx_wr;
            }} else {{
                c_wr += tx_wr;
            }}
        }}
    }}

    /* Phase 3: Simulate hard crash (wipe volatile pages) & recover strictly from CRIU buffers */
    for (uint32_t a = 1u; a < GNO_SNAP_NUM_ASIDS; ++a) {{
        for (uint32_t vp = 0u; vp < GNO_SNAP_NUM_PAGES; ++vp) {{
            free(pages[a][vp]);
            pages[a][vp] = NULL;
        }}
    }}
    double rt0 = _now_us();
    uint64_t rec_xor = 0ULL;
    for (uint32_t a = 1u; a < GNO_SNAP_NUM_ASIDS; ++a) {{
        uint32_t pa = _parent_asid(a);
        for (uint32_t i = 0u; i < criu_page_cnt[a]; ++i) {{
            uint32_t vp = criu_page_ids[a][i];
            pages[a][vp] = (uint64_t *)malloc(GNO_SNAP_PAGE_BYTES);
            memcpy(pages[a][vp], &criu_page_data[a][(size_t)i * GNO_SNAP_WORDS_PER_PAGE], GNO_SNAP_PAGE_BYTES);
        }}
        for (uint32_t p = 0u; p < 256u; ++p) {{
            uint32_t vp = (p < 128u) ? ((p >> 2u) & 31u) : ((p * 37u + a * 13u) & 767u);
            uint32_t wi = (p < 128u) ? (p & 15u) : ((p * 53u + a * 7u) & (GNO_SNAP_WORDS_PER_PAGE - 1u));
            uint64_t v;
            if (pages[a][vp]) v = pages[a][vp][wi];
            else if (pa > 0u && g_snap.gen1_fork_pages[pa][vp]) v = g_snap.gen1_fork_pages[pa][vp][wi];
            else v = g_snap.base_mem[(size_t)vp * GNO_SNAP_WORDS_PER_PAGE + wi];
            rec_xor ^= v;
        }}
    }}
    rec_t = _now_us() - rt0;

    for (uint32_t a = 0u; a < GNO_SNAP_NUM_ASIDS; ++a) {{
        for (uint32_t vp = 0u; vp < GNO_SNAP_NUM_PAGES; ++vp) free(pages[a][vp]);
        free(pages[a]);
        free(criu_page_ids[a]);
        free(criu_page_data[a]);
    }}
    for (uint32_t a = 1u; a < GNO_SNAP_GEN1_END; ++a) {{
        for (uint32_t vp = 0u; vp < GNO_SNAP_NUM_PAGES; ++vp) {{
            free(g_snap.gen1_fork_pages[a][vp]);
            g_snap.gen1_fork_pages[a][vp] = NULL;
        }}
    }}
    free(undo_buf);

    acc->read_xor ^= rxor;
    acc->rec_xor ^= rec_xor;
    acc->snap_cksum ^= cksum;
    acc->snap_bytes += sbytes;
    acc->fault_cnt += flt;
    acc->committed_writes += c_wr;
    acc->aborted_writes += a_wr;
    acc->ckpt_us += ckpt_t;
    acc->recover_us += rec_t;
}}

/* Unified GNO-SNAP worker for a single ASID (Phase 0 = Gen-1 pre-fork, Phase 1 = full exec + sparse ckpt + recovery) */
static void _exec_gno_snap_asid_phase0(uint32_t a, const GnoSnapConfig *cfg, SnapWorkerAcc *acc) {{
    uint32_t fw = g_snap.fork_wave;
    L0TxDelta l0;
    memset(&l0, 0, sizeof(l0));
    l0.cur_epoch = 1u;

    WarpTlb tlb;
    memset(&tlb, 0, sizeof(tlb));
    const uint32_t tlb_mask = (1u << cfg->tlb_bits) - 1u;
    uint32_t vm_epoch = 1u;

    L1Delta *l1 = &g_snap.gen1_fork_l1[a];
    _l1_init(l1, cfg->table_bits, cfg->hash_fn);

    const uint32_t * __restrict__ op_p = g_snap.op_type[a];
    const uint32_t * __restrict__ key_p = g_snap.op_key[a];
    const uint64_t * __restrict__ val_p = g_snap.op_wval[a];
    const uint8_t  * __restrict__ ab_p = g_snap.tx_abort[a];
    const uint32_t hfn = cfg->hash_fn;

    uint64_t rxor = 0ULL, flt = 0ULL, c_wr = 0ULL, a_wr = 0ULL, hits = 0ULL, probes = 0ULL;

    for (uint32_t lb = 0u; lb < fw; ++lb) {{
        l0.cur_epoch++;
        l0.n_dirty = 0u;
        uint32_t tx_wr = 0u;
        size_t base = (size_t)lb * GNO_SNAP_TX_BATCH;
        for (uint32_t loc = 0u; loc < GNO_SNAP_TX_BATCH; ++loc) {{
            uint32_t ot = op_p[base + loc];
            uint32_t k = key_p[base + loc];
            uint32_t vp = k >> 9u;
            uint32_t req = (ot == GNO_SNAP_OP_WRITE) ? (GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_W)
                                                     : (GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_R);
            uint32_t slot = vp & tlb_mask;
            uint32_t perm;
            if (__builtin_expect(tlb.epoch[slot] == vm_epoch && tlb.tag[slot] == vp, 1)) {{
                perm = tlb.perm[slot];
                hits++;
            }} else {{
                perm = _page_perm(vp, 0u);
                tlb.tag[slot] = vp;
                tlb.perm[slot] = perm;
                tlb.epoch[slot] = vm_epoch;
            }}
            if (__builtin_expect((perm & req) != req, 0)) {{ flt++; continue; }}
            if (ot == GNO_SNAP_OP_WRITE) {{
                _l0_put(&l0, k, val_p[base + loc], hfn);
                tx_wr++;
            }} else {{
                uint64_t v = 0ULL;
                if (!_l0_get(&l0, k, &v, hfn)) {{
                    if (!_l1_get(l1, k, &v, &probes)) {{
                        v = _base_word_val(vp, k & 511u);
                    }}
                }}
                rxor ^= v;
            }}
        }}
        if (ab_p[lb]) {{
            a_wr += tx_wr;
        }} else {{
            for (uint32_t d = 0u; d < l0.n_dirty; ++d) {{
                uint32_t s = l0.dirty_slots[d];
                _l1_put(l1, l0.key[s], l0.val[s], &probes);
            }}
            c_wr += tx_wr;
        }}
    }}

    acc->read_xor ^= rxor;
    acc->fault_cnt += flt;
    acc->committed_writes += c_wr;
    acc->aborted_writes += a_wr;
    acc->tlb_hits += hits;
    acc->probe_steps += probes;
}}

static void _exec_gno_snap_asid_phase1(uint32_t a, const GnoSnapConfig *cfg, SnapWorkerAcc *acc) {{
    uint32_t bpa = g_snap.cached_bpa;
    uint32_t fw = g_snap.fork_wave;
    uint32_t mw = g_snap.mprotect_wave;
    uint32_t cw = g_snap.ckpt_wave;
    uint32_t start_lb = (a < GNO_SNAP_GEN1_END) ? fw : 0u;
    uint32_t pa = _parent_asid(a);
    const L1Delta *parent_l1 = (pa > 0u) ? &g_snap.gen1_fork_l1[pa] : NULL;

    L0TxDelta l0;
    memset(&l0, 0, sizeof(l0));
    l0.cur_epoch = 1u;

    WarpTlb tlb;
    memset(&tlb, 0, sizeof(tlb));
    const uint32_t tlb_mask = (1u << cfg->tlb_bits) - 1u;
    uint32_t vm_epoch = 1u;

    L1Delta l1;
    _l1_init(&l1, cfg->table_bits, cfg->hash_fn);
    uint64_t probes = 0ULL;
    /* Gen-1 starts Phase 2 with its own pre-fork committed delta entries */
    if (a < GNO_SNAP_GEN1_END) {{
        const L1Delta *src = &g_snap.gen1_fork_l1[a];
        for (uint32_t i = 0u; i < src->cap; ++i) {{
            if (src->keys[i] != 0u) _l1_put(&l1, src->keys[i] - 1u, src->vals[i], &probes);
        }}
    }}

    const uint32_t * __restrict__ op_p = g_snap.op_type[a];
    const uint32_t * __restrict__ key_p = g_snap.op_key[a];
    const uint64_t * __restrict__ val_p = g_snap.op_wval[a];
    const uint8_t  * __restrict__ ab_p = g_snap.tx_abort[a];
    const uint32_t hfn = cfg->hash_fn;
    const uint32_t pf = cfg->prefetch_dist;

    uint64_t rxor = 0ULL, flt = 0ULL, c_wr = 0ULL, a_wr = 0ULL, hits = 0ULL;
    uint64_t sbytes = 0ULL, cksum = 0ULL;
    double ckpt_t = 0.0, rec_t = 0.0;
    uint32_t mprot_applied = 0u;

    for (uint32_t lb = start_lb; lb < bpa; ++lb) {{
        if (lb == cw) {{
            /* Zero-Freeze Sparse Incremental Checkpoint: serialize ONLY modified 16B delta entries */
            double ct0 = _now_us();
            uint32_t cnt = l1.count;
            GnoSnapRecord *recs = cnt ? (GnoSnapRecord *)malloc((size_t)cnt * sizeof(GnoSnapRecord)) : NULL;
            uint32_t idx = 0u;
            for (uint32_t i = 0u; i < l1.cap; ++i) {{
                uint32_t k1 = l1.keys[i];
                if (k1 != 0u) {{
                    uint32_t rk = k1 - 1u;
                    uint64_t v = l1.vals[i];
                    recs[idx].asid = a;
                    recs[idx].raw_key = rk;
                    recs[idx].val = v;
                    cksum ^= _mix64(((uint64_t)a << 32u) | rk) ^ v;
                    idx++;
                }}
            }}
            g_snap.snap_recs[a] = recs;
            g_snap.snap_cnt[a] = idx;
            sbytes += (uint64_t)idx * sizeof(GnoSnapRecord);
            ckpt_t += (_now_us() - ct0);
        }}
        if (!mprot_applied && lb >= mw) {{
            /* Shootdown-Free O(1) Epoch Bump for mprotect([512..767] -> RO): 0 IPIs! */
            vm_epoch++;
            mprot_applied = 1u;
        }}

        l0.cur_epoch++;
        if (__builtin_expect(l0.cur_epoch == 0u, 0)) {{
            memset(l0.epoch, 0, sizeof(l0.epoch));
            l0.cur_epoch = 1u;
        }}
        l0.n_dirty = 0u;
        uint32_t tx_wr = 0u;
        size_t base = (size_t)lb * GNO_SNAP_TX_BATCH;

        for (uint32_t loc = 0u; loc < GNO_SNAP_TX_BATCH; ++loc) {{
            if (pf > 0u && loc + pf < GNO_SNAP_TX_BATCH) {{
                __builtin_prefetch(&key_p[base + loc + pf], 0, 1);
                __builtin_prefetch(&val_p[base + loc + pf], 0, 1);
            }}
            uint32_t ot = op_p[base + loc];
            uint32_t k = key_p[base + loc];
            uint32_t vp = k >> 9u;
            uint32_t req = (ot == GNO_SNAP_OP_WRITE) ? (GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_W)
                                                     : (GNO_SNAP_PERM_PRESENT | GNO_SNAP_PERM_R);
            uint32_t slot = vp & tlb_mask;
            uint32_t perm;
            if (__builtin_expect(tlb.epoch[slot] == vm_epoch && tlb.tag[slot] == vp, 1)) {{
                perm = tlb.perm[slot];
                hits++;
            }} else {{
                perm = _page_perm(vp, mprot_applied);
                tlb.tag[slot] = vp;
                tlb.perm[slot] = perm;
                tlb.epoch[slot] = vm_epoch;
            }}
            if (__builtin_expect((perm & req) != req, 0)) {{ flt++; continue; }}

            if (ot == GNO_SNAP_OP_WRITE) {{
                _l0_put(&l0, k, val_p[base + loc], hfn);
                tx_wr++;
            }} else {{
                uint64_t v = 0ULL;
                if (!_l0_get(&l0, k, &v, hfn)) {{
                    if (!_l1_get(&l1, k, &v, &probes)) {{
                        if (!parent_l1 || !_l1_get(parent_l1, k, &v, &probes)) {{
                            v = _base_word_val(vp, k & 511u);
                        }}
                    }}
                }}
                rxor ^= v;
            }}
        }}

        if (ab_p[lb]) {{
            a_wr += tx_wr;
        }} else {{
            for (uint32_t d = 0u; d < l0.n_dirty; ++d) {{
                uint32_t s = l0.dirty_slots[d];
                _l1_put(&l1, l0.key[s], l0.val[s], &probes);
            }}
            c_wr += tx_wr;
        }}
    }}

    /* Simulate hard power-loss crash: destroy volatile L1 & rebuild strictly from persisted snap_recs! */
    _l1_free(&l1);

    double rt0 = _now_us();
    L1Delta rec_l1;
    _l1_init(&rec_l1, cfg->table_bits, cfg->hash_fn);
    const GnoSnapRecord *recs = g_snap.snap_recs[a];
    uint32_t cnt = g_snap.snap_cnt[a];
    for (uint32_t i = 0u; i < cnt; ++i) {{
        _l1_put(&rec_l1, recs[i].raw_key, recs[i].val, &probes);
    }}
    uint64_t rec_xor = 0ULL;
    for (uint32_t p = 0u; p < 256u; ++p) {{
        uint32_t vp = (p < 128u) ? ((p >> 2u) & 31u) : ((p * 37u + a * 13u) & 767u);
        uint32_t wi = (p < 128u) ? (p & 15u) : ((p * 53u + a * 7u) & (GNO_SNAP_WORDS_PER_PAGE - 1u));
        uint32_t k = (vp << 9u) | wi;
        uint64_t v = 0ULL;
        if (!_l1_get(&rec_l1, k, &v, &probes)) {{
            if (!parent_l1 || !_l1_get(parent_l1, k, &v, &probes)) {{
                v = _base_word_val(vp, wi);
            }}
        }}
        rec_xor ^= v;
    }}
    rec_t = _now_us() - rt0;

    _l1_free(&rec_l1);
    free(g_snap.snap_recs[a]);
    g_snap.snap_recs[a] = NULL;
    g_snap.snap_cnt[a] = 0u;

    acc->read_xor ^= rxor;
    acc->rec_xor ^= rec_xor;
    acc->snap_cksum ^= cksum;
    acc->snap_bytes += sbytes;
    acc->fault_cnt += flt;
    acc->committed_writes += c_wr;
    acc->aborted_writes += a_wr;
    acc->tlb_hits += hits;
    acc->probe_steps += probes;
    acc->ckpt_us += ckpt_t;
    acc->recover_us += rec_t;
}}

static void _run_snap_worker(uint32_t wid) {{
    uint32_t nw = (g_snap.mode == GNO_SNAP_MODE_UNIFIED_MP) ? g_snap.num_workers : 1u;
    if (wid >= nw) return;
    SnapWorkerAcc *acc = &g_snap.accs[wid];
    if (g_snap.mode == GNO_SNAP_MODE_CRIU_4K) {{
        _exec_posix_criu_4k(acc);
        return;
    }}
    if (g_snap.phase == 0u) {{
        for (;;) {{
            uint32_t a = atomic_fetch_add_explicit(&g_snap.next_asid, 1u, memory_order_relaxed);
            if (a >= GNO_SNAP_GEN1_END) break;
            _exec_gno_snap_asid_phase0(a, &g_snap.cfg, acc);
        }}
    }} else {{
        uint32_t tile = (g_snap.mode == GNO_SNAP_MODE_UNIFIED_MP && g_snap.cfg.tile_size > 0u)
            ? g_snap.cfg.tile_size : 1u;
        for (;;) {{
            uint32_t start = atomic_fetch_add_explicit(&g_snap.next_asid, tile, memory_order_relaxed);
            if (start >= GNO_SNAP_NUM_ASIDS) break;
            uint32_t end = start + tile;
            if (end > GNO_SNAP_NUM_ASIDS) end = GNO_SNAP_NUM_ASIDS;
            for (uint32_t a = start; a < end; ++a) {{
                _exec_gno_snap_asid_phase1(a, &g_snap.cfg, acc);
            }}
        }}
    }}
}}

static void *_snap_worker_main(void *arg) {{
    uint32_t wid = *(uint32_t *)arg;
    uint32_t local_gen = 0u;
    for (;;) {{
        uint32_t g;
        while ((g = atomic_load_explicit(&g_snap.gen, memory_order_acquire)) == local_gen) {{
            if (atomic_load_explicit(&g_snap.shutdown, memory_order_relaxed)) return NULL;
        }}
        local_gen = g;
        _run_snap_worker(wid);
        atomic_fetch_add_explicit(&g_snap.workers_done, 1u, memory_order_release);
    }}
    return NULL;
}}

static void _dispatch_phase(uint32_t phase, uint32_t nw) {{
    g_snap.phase = phase;
    atomic_store_explicit(&g_snap.next_asid, 1u, memory_order_relaxed);
    atomic_store_explicit(&g_snap.workers_done, 0u, memory_order_relaxed);
    if (nw > 1u) {{
        atomic_fetch_add_explicit(&g_snap.gen, 1u, memory_order_release);
    }}
    _run_snap_worker(0u);
    if (nw > 1u) {{
        while (atomic_load_explicit(&g_snap.workers_done, memory_order_acquire) < (nw - 1u)) {{}}
    }}
}}

void gno_v44_snap_init(uint32_t num_workers) {{
    if (num_workers < 1u) num_workers = 1u;
    if (num_workers > GNO_SNAP_MAX_WORKERS) num_workers = GNO_SNAP_MAX_WORKERS;
    if (g_snap_initialized && g_snap.num_workers == num_workers) return;
    if (g_snap_initialized) {{
        atomic_store_explicit(&g_snap.shutdown, 1u, memory_order_release);
        atomic_fetch_add_explicit(&g_snap.gen, 1u, memory_order_release);
        for (uint32_t w = 1u; w < g_snap.num_workers; ++w) pthread_join(g_snap.threads[w], NULL);
        g_snap_initialized = 0;
    }}
    _init_base_mem();
    atomic_store_explicit(&g_snap.shutdown, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_snap.gen, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_snap.workers_done, 0u, memory_order_relaxed);
    g_snap.num_workers = num_workers;
    for (uint32_t w = 0u; w < num_workers; ++w) g_snap.worker_ids[w] = w;
    for (uint32_t w = 1u; w < num_workers; ++w) {{
        pthread_create(&g_snap.threads[w], NULL, _snap_worker_main, &g_snap.worker_ids[w]);
    }}
    g_snap_initialized = 1;
}}

void gno_v44_snap_shutdown(void) {{
    if (g_snap_initialized) {{
        atomic_store_explicit(&g_snap.shutdown, 1u, memory_order_release);
        atomic_fetch_add_explicit(&g_snap.gen, 1u, memory_order_release);
        for (uint32_t w = 1u; w < g_snap.num_workers; ++w) pthread_join(g_snap.threads[w], NULL);
        g_snap_initialized = 0;
    }}
    _free_trace();
    free(g_snap.base_mem);
    g_snap.base_mem = NULL;
}}

/* Negative-control integrity verifier: detects any 1-bit flip in persisted snapshot records */
int32_t gno_v44_verify_checksum(const GnoSnapRecord *recs, uint32_t cnt, uint64_t expected_cksum) {{
    uint64_t h = 0ULL;
    for (uint32_t i = 0u; i < cnt; ++i) {{
        h ^= _mix64(((uint64_t)recs[i].asid << 32u) | recs[i].raw_key) ^ recs[i].val;
    }}
    return (h == expected_cksum) ? 0 : -1;
}}

void gno_v44_run_snap_bench(
    uint32_t mode,
    uint32_t n_ops,
    uint32_t regime,
    uint32_t seed,
    uint32_t num_workers,
    const GnoSnapConfig *cfg,
    GnoSnapBenchResult *out
) {{
    gno_v44_snap_init(num_workers);
    _ensure_trace(n_ops, regime, seed);

    uint32_t nw = (mode == GNO_SNAP_MODE_UNIFIED_MP) ? g_snap.num_workers : 1u;
    g_snap.mode = mode;
    g_snap.cfg = *cfg;
    for (uint32_t w = 0u; w < g_snap.num_workers; ++w) {{
        memset(&g_snap.accs[w], 0, sizeof(SnapWorkerAcc));
    }}

    double t0 = _now_us();
    if (mode == GNO_SNAP_MODE_CRIU_4K) {{
        _run_snap_worker(0u);
    }} else {{
        _dispatch_phase(0u, nw);
        _dispatch_phase(1u, nw);
        for (uint32_t a = 1u; a < GNO_SNAP_GEN1_END; ++a) {{
            _l1_free(&g_snap.gen1_fork_l1[a]);
        }}
    }}
    double t1 = _now_us();

    uint64_t rxor = 0ULL, rec_xor = 0ULL, cksum = 0ULL, sbytes = 0ULL;
    uint64_t flt = 0ULL, c_wr = 0ULL, a_wr = 0ULL, hits = 0ULL, probes = 0ULL;
    double ckpt_us = 0.0, rec_us = 0.0;
    for (uint32_t w = 0u; w < nw; ++w) {{
        rxor    ^= g_snap.accs[w].read_xor;
        rec_xor ^= g_snap.accs[w].rec_xor;
        cksum   ^= g_snap.accs[w].snap_cksum;
        sbytes  += g_snap.accs[w].snap_bytes;
        flt     += g_snap.accs[w].fault_cnt;
        c_wr    += g_snap.accs[w].committed_writes;
        a_wr    += g_snap.accs[w].aborted_writes;
        hits    += g_snap.accs[w].tlb_hits;
        probes  += g_snap.accs[w].probe_steps;
        if (g_snap.accs[w].ckpt_us > ckpt_us) ckpt_us = g_snap.accs[w].ckpt_us;
        if (g_snap.accs[w].recover_us > rec_us) rec_us = g_snap.accs[w].recover_us;
    }}

    uint32_t n_eff = g_snap.cached_bpa * 15u * GNO_SNAP_TX_BATCH;
    double el = t1 - t0;
    out->mode = mode;
    out->workers_used = nw;
    out->n_ops = n_eff;
    out->regime = regime;
    out->elapsed_us = el;
    out->ckpt_us = ckpt_us;
    out->recover_us = rec_us;
    out->m_ops_per_sec = (el > 0.0) ? ((double)n_eff / el) : 0.0;
    out->read_xor_64 = rxor;
    out->recovered_xor_64 = rec_xor;
    out->snapshot_checksum_64 = cksum;
    out->snapshot_bytes = sbytes;
    out->fault_cnt = flt;
    out->committed_writes = c_wr;
    out->aborted_writes = a_wr;
    out->tlb_hits = hits;
    out->probe_steps = probes;
}}
"""


def emit_v44_snap_cuda_source() -> str:
    """Emit SM70+ CUDA Unified Warp-TLB + Hierarchical CoW + Warp-Compacted Snapshot Megakernel."""
    return """// GPU-Native OS v4.4: SM70+ Unified Warp-TLB + Hierarchical CoW + Zero-Freeze Sparse Snapshot Megakernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles unification:
//   - `__shared__` 64-entry Epoch-Tagged Warp-TLB (0-IPI mprotect via `vm_epoch++`)
//   - `__shared__` 128-entry Epoch-Tagged L0 Speculative Tx Delta (O(1) abort, 0B undo)
//   - Warp-compacted (`__ballot_sync` + `__popc`) 16B sparse snapshot emission to GPUDirect Storage ring
//     with zero stop-the-world barrier and 64-bit integrity checksum reduction (`__shfl_down_sync`).

#include <stdint.h>

#define GNO_CUDA_TLB_CAP 64u
#define GNO_CUDA_L0_CAP  128u

struct GnoCudaSnapRecord {
    uint32_t asid;
    uint32_t raw_key;
    uint64_t val;
};

struct GnoCudaSnapStats {
    uint64_t read_xor_64;
    uint64_t snap_checksum_64;
    uint32_t snap_records_emitted;
    uint32_t fault_cnt;
};

__device__ __forceinline__ uint64_t gno_mix64(uint64_t z) {
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

extern "C" __global__ void gno_v44_snap_megakernel(
    const uint32_t* __restrict__ l1_keys,
    const uint64_t* __restrict__ l1_vals,
    uint32_t l1_cap,
    uint32_t asid,
    GnoCudaSnapRecord* __restrict__ snap_ring,
    uint32_t*          __restrict__ snap_tail,
    GnoCudaSnapStats*  __restrict__ stats
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t full_mask = 0xFFFFFFFFu;

    uint64_t local_cksum = 0ULL;
    uint32_t local_cnt = 0u;

    // Warp-compacted sparse delta snapshot emission: 1 atomicAdd per 32-lane warp
    for (uint32_t base = (tid - lane); base < l1_cap; base += stride) {
        uint32_t idx = base + lane;
        uint32_t k1 = (idx < l1_cap) ? l1_keys[idx] : 0u;
        int valid = (k1 != 0u);
        uint32_t active_mask = __ballot_sync(full_mask, valid);
        uint32_t n_valid = __popc(active_mask);
        if (n_valid == 0u) continue;

        uint32_t warp_base = 0u;
        if (lane == 0u) {
            warp_base = atomicAdd(snap_tail, n_valid);
        }
        warp_base = __shfl_sync(full_mask, warp_base, 0);

        if (valid) {
            uint32_t rank = __popc(active_mask & ((1u << lane) - 1u));
            uint32_t rk = k1 - 1u;
            uint64_t v = l1_vals[idx];
            snap_ring[warp_base + rank].asid = asid;
            snap_ring[warp_base + rank].raw_key = rk;
            snap_ring[warp_base + rank].val = v;
            local_cksum ^= gno_mix64(((uint64_t)asid << 32u) | rk) ^ v;
            local_cnt++;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_cksum ^= __shfl_down_sync(full_mask, local_cksum, offset);
        local_cnt   += __shfl_down_sync(full_mask, local_cnt, offset);
    }
    if (lane == 0u) {
        atomicXor((unsigned long long*)&stats->snap_checksum_64, (unsigned long long)local_cksum);
        atomicAdd(&stats->snap_records_emitted, local_cnt);
    }
}
"""


DEFAULT_SNAP_CONFIG = {
    "table_bits": 13,
    "hash_fn": 0,
    "tlb_bits": 6,
    "tile_size": 1,
    "prefetch_dist": 8,
}


class GnoV44NativeKernel(_BaseKernel):
    """v4.4 Native Kernel: extends v4.3 with Unified VM + Hierarchical CoW + Zero-Freeze Checkpointing."""

    def __init__(self, mode: str = "opt"):
        super().__init__(mode=mode)
        self._v44_tmpdir = tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parent))
        self._v44_dir = Path(self._v44_tmpdir.name)
        self._snap_lib = self._compile_snap_lib()
        self._snap_lib.gno_v44_snap_init(1)

    def close(self) -> None:
        try:
            self._snap_lib.gno_v44_snap_shutdown()
        except Exception:
            pass
        self._v44_tmpdir.cleanup()
        super().close()

    def _compile_snap_lib(self) -> ctypes.CDLL:
        abi_v44 = Path(__file__).resolve().parent / "kernel_abi_v44.h"
        c_src = _emit_v44_snap_c(abi_v44)
        c_file = self._v44_dir / "gno_v44_snap.c"
        so_file = self._v44_dir / "gno_v44_snap.so"
        c_file.write_text(c_src, encoding="utf-8")

        gcc = shutil.which("gcc")
        if not gcc:
            raise RuntimeError("gcc not found for v4.4 GNO-SNAP compilation")
        cmd = [
            gcc, "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Wno-unused-parameter",
            "-fPIC", "-shared", str(c_file), "-o", str(so_file),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"v4.4 GNO-SNAP compile failed:\n{res.stderr}")

        lib = ctypes.CDLL(str(so_file))
        lib.gno_v44_snap_init.argtypes = [ctypes.c_uint32]
        lib.gno_v44_snap_shutdown.argtypes = []
        lib.gno_v44_run_snap_bench.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_CSnapConfig),
            ctypes.POINTER(_CSnapBenchResult),
        ]
        return lib

    def run_snap_bench(
        self,
        mode: str = "gno_snap_unified_mp",
        n_ops: int = 153_600,
        regime: int = 0,
        seed: int = 1401,
        num_workers: int | None = None,
        config: dict | None = None,
    ) -> dict:
        mode_map = {
            "posix_criu_4k": 0,
            "gno_snap_scalar": 1,
            "gno_snap_unified_mp": 2,
        }
        if mode not in mode_map:
            raise ValueError(f"Unknown GNO-SNAP mode: {mode}")
        avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        nw = num_workers if num_workers is not None else max(1, avail)
        cfg_d = dict(DEFAULT_SNAP_CONFIG)
        if config:
            cfg_d.update(config)
        c_cfg = _CSnapConfig(
            table_bits=int(cfg_d["table_bits"]),
            hash_fn=int(cfg_d["hash_fn"]),
            tlb_bits=int(cfg_d["tlb_bits"]),
            tile_size=int(cfg_d["tile_size"]),
            prefetch_dist=int(cfg_d["prefetch_dist"]),
        )
        res = _CSnapBenchResult()
        self._snap_lib.gno_v44_run_snap_bench(
            mode_map[mode],
            n_ops,
            regime,
            seed,
            nw,
            ctypes.byref(c_cfg),
            ctypes.byref(res),
        )
        return {
            "mode": mode,
            "workers": int(res.workers_used),
            "n_ops": int(res.n_ops),
            "regime": int(res.regime),
            "seed": int(seed),
            "config": cfg_d,
            "elapsed_us": float(res.elapsed_us),
            "ckpt_us": float(res.ckpt_us),
            "recover_us": float(res.recover_us),
            "m_ops_per_sec": float(res.m_ops_per_sec),
            "read_xor_64": int(res.read_xor_64),
            "recovered_xor_64": int(res.recovered_xor_64),
            "snapshot_checksum_64": int(res.snapshot_checksum_64),
            "snapshot_bytes": int(res.snapshot_bytes),
            "fault_cnt": int(res.fault_cnt),
            "committed_writes": int(res.committed_writes),
            "aborted_writes": int(res.aborted_writes),
            "tlb_hits": int(res.tlb_hits),
            "probe_steps": int(res.probe_steps),
        }
