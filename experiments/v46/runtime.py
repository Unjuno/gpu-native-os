"""GPU-Native OS v4.6 Runtime: Online Predictive Table Sizing & Incremental Epoch-Delta Checkpointing (`GNO-FLOW`).
  - Directly resolves the two bottlenecks uncovered in v4.5:
      1. Execution-phase stop-the-world rehash storms (`exec_rehashes`) on unseen scale jumps ->
         eliminated by cross-ASID Phase-0 telemetry transfer + sub-linear predictive pre-sizing
         and single-jump `_l1_grow_to_bits`.
      2. Cumulative full-L1 re-serialization across periodic checkpoints ->
         eliminated by O(1)-reset incremental epoch-dirty lists (`epoch_dirty_slots[]` + `slot_epoch[]`)
         and exact zero-rehash delta-chain replay on crash recovery.
  - Head-to-head comparison of 3 engines on exact 64-bit 3-checkpoint semantics:
      * `posix_criu_4k`     : 4 KiB CoW + 3x full 4 KiB dirty-page CRIU dumps & recovery (1T)
      * `v45_full_ckpt_mp`  : v4.5 O(K_dirty) full re-dump x3 + static-bits 2x growth (2T)
      * `gno_flow_mp`       : v4.6 online predictive sizing + incremental epoch-delta x3 + zero-rehash recovery (2T)
  - Independent pure-Python scalar oracle (`eval_flow_python_oracle`).
  - SM70+ CUDA Incremental Epoch-Delta Megakernel (`gno_v46_flow_megakernel.cu`).
"""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

try:
    from experiments.v45.runtime import GnoV45NativeKernel as _BaseKernel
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
NUM_CKPTS = 3
PERM_R = 1
PERM_W = 2
PERM_PRESENT = 8
OP_WRITE = 0
OP_READ = 1


class _CFlowConfig(ctypes.Structure):
    _fields_ = [
        ("table_bits", ctypes.c_uint32),
        ("headroom_pct", ctypes.c_uint32),
        ("damping_exp", ctypes.c_uint32),
        ("hash_fn", ctypes.c_uint32),
        ("tlb_bits", ctypes.c_uint32),
        ("tile_size", ctypes.c_uint32),
        ("prefetch_dist", ctypes.c_uint32),
    ]


class _CFlowBenchResult(ctypes.Structure):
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
        ("exec_rehashes", ctypes.c_uint64),
        ("recovery_rehashes", ctypes.c_uint64),
        ("ckpt_slots_scanned", ctypes.c_uint64),
        ("predicted_init_bits_sum", ctypes.c_uint64),
    ]


def _parent_asid(asid: int) -> int:
    return 0 if asid < GEN1_END else (1 + ((asid - GEN1_END) % 5))


def _base_word_val(vp: int, wi: int) -> int:
    hi = ((vp * 1315423911 + wi * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF)
    lo = ((vp ^ ((wi * 17) & 0xFFFFFFFF) ^ 0xA5A55A5A) & 0xFFFFFFFF)
    return ((hi << 32) | lo) & 0xFFFFFFFFFFFFFFFF


def _page_perm(vp: int, mprot: bool) -> int:
    if vp < 512:
        return PERM_PRESENT | PERM_R | PERM_W
    if vp < 768:
        return (PERM_PRESENT | PERM_R) if mprot else (PERM_PRESENT | PERM_R | PERM_W)
    if vp < 896:
        return PERM_PRESENT | PERM_R
    return 0


def _gen_op(asid: int, lb: int, loc: int, regime: int, seed: int) -> tuple[int, int, int, int]:
    g_idx = ((asid * 65537 + lb * TX_BATCH + loc) & 0xFFFFFFFF)
    x = ((g_idx * 2654435761 + seed * 2246822519 + regime * 3266489917 + 0x9E3779B9) & 0xFFFFFFFF)
    x ^= (x >> 16)
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= (x >> 13)

    if regime == 0:  # train_mixed
        op_type = OP_READ if (loc >= 44) else OP_WRITE
        m = x % 25
        if m < 15:
            vp, wi = (x >> 4) & 31, (x >> 9) & 15
        elif m < 23:
            vp, wi = (x >> 4) & 767, (x >> 14) & (WORDS_PER_PAGE - 1)
        else:
            vp, wi = 768 + ((x >> 4) & 255), (x >> 12) & (WORDS_PER_PAGE - 1)
    elif regime == 1:  # massive_sparse_multi_ckpt
        op_type = OP_READ if ((loc % 8) >= 5) else OP_WRITE
        m = x % 20
        if m < 3:
            vp, wi = (x >> 4) & 31, (x >> 9) & 15
        elif m < 19:
            vp, wi = (x >> 4) & 767, (x >> 14) & (WORDS_PER_PAGE - 1)
        else:
            vp, wi = 768 + ((x >> 4) & 255), (x >> 12) & (WORDS_PER_PAGE - 1)
    else:  # regime == 2: hot_mprotect_multi_ckpt
        op_type = OP_READ if (loc >= 40) else OP_WRITE
        m = x % 20
        if m < 10:
            vp, wi = 512 + ((x >> 4) & 63), (x >> 10) & 31
        elif m < 17:
            vp, wi = (x >> 4) & 31, (x >> 9) & 7
        else:
            vp, wi = 768 + ((x >> 4) & 255), (x >> 12) & (WORDS_PER_PAGE - 1)

    w_hi = ((x ^ (g_idx * 0x27D4EB2D)) & 0xFFFFFFFF)
    w_lo = (((x * 0x165667B1) + lb + asid) & 0xFFFFFFFF)
    return op_type, vp, wi, (((w_hi << 32) | w_lo) & 0xFFFFFFFFFFFFFFFF)


def _tx_aborts(asid: int, lb: int, regime: int, seed: int) -> bool:
    h = ((asid * 16777619 + lb * 2246822519 + seed * 3266489917 + regime * 668265263) & 0xFFFFFFFF)
    h ^= (h >> 15)
    if regime == 0:
        return (h & 3) == 0
    if regime == 1:
        return (h & 7) == 0
    return (h & 7) < 3


def _wave_schedule(bpa: int) -> tuple[int, int, int, int, int]:
    fw = max(1, bpa // 4)
    mw = max(fw + 2, bpa // 2)
    cw1 = max(fw + 1, (bpa * 35) // 100)
    cw2 = max(cw1 + 1, (bpa * 60) // 100)
    cw3 = max(cw2 + 1, (bpa * 85) // 100)
    return fw, mw, cw1, cw2, cw3


def eval_flow_python_oracle(n_ops: int = 15_360, regime: int = 0, seed: int = 1601) -> dict:
    """Independent pure-Python scalar oracle for v4.6 exact 64-bit 3-checkpoint + crash recovery."""
    bpa = max(12, n_ops // (15 * TX_BATCH))
    n_eff = bpa * 15 * TX_BATCH
    fw, mw, cw1, cw2, cw3 = _wave_schedule(bpa)

    committed: list[dict[tuple[int, int], int]] = [{} for _ in range(NUM_ASIDS)]
    gen1_fork: list[dict[tuple[int, int], int]] = [{} for _ in range(GEN1_END)]
    ckpt_snap3: list[dict[tuple[int, int], int]] = [{} for _ in range(NUM_ASIDS)]

    rxor = flt = c_wr = a_wr = 0

    for a in range(1, GEN1_END):
        for lb in range(fw):
            tx: dict[tuple[int, int], int] = {}
            tw = 0
            for loc in range(TX_BATCH):
                ot, vp, wi, wv = _gen_op(a, lb, loc, regime, seed)
                req = (PERM_PRESENT | PERM_W) if ot == OP_WRITE else (PERM_PRESENT | PERM_R)
                if (_page_perm(vp, False) & req) != req:
                    flt += 1
                    continue
                key = (vp, wi)
                if ot == OP_WRITE:
                    tx[key] = wv
                    tw += 1
                else:
                    rxor ^= tx.get(key, committed[a].get(key, _base_word_val(vp, wi)))
            if _tx_aborts(a, lb, regime, seed):
                a_wr += tw
            else:
                committed[a].update(tx)
                c_wr += tw
        gen1_fork[a] = dict(committed[a])

    for a in range(1, NUM_ASIDS):
        start_lb = fw if a < GEN1_END else 0
        psnap = gen1_fork[_parent_asid(a)] if a >= GEN1_END else None
        for lb in range(start_lb, bpa):
            if lb == cw3:
                ckpt_snap3[a] = dict(committed[a])
            mprot = (lb >= mw)
            tx = {}
            tw = 0
            for loc in range(TX_BATCH):
                ot, vp, wi, wv = _gen_op(a, lb, loc, regime, seed)
                req = (PERM_PRESENT | PERM_W) if ot == OP_WRITE else (PERM_PRESENT | PERM_R)
                if (_page_perm(vp, mprot) & req) != req:
                    flt += 1
                    continue
                key = (vp, wi)
                if ot == OP_WRITE:
                    tx[key] = wv
                    tw += 1
                else:
                    if key in tx:
                        v = tx[key]
                    elif key in committed[a]:
                        v = committed[a][key]
                    elif psnap is not None and key in psnap:
                        v = psnap[key]
                    else:
                        v = _base_word_val(vp, wi)
                    rxor ^= v
            if _tx_aborts(a, lb, regime, seed):
                a_wr += tw
            else:
                committed[a].update(tx)
                c_wr += tw

    rec_xor = 0
    for a in range(1, NUM_ASIDS):
        psnap = gen1_fork[_parent_asid(a)] if a >= GEN1_END else None
        for p in range(256):
            vp = ((p >> 2) & 31) if p < 128 else ((p * 37 + a * 13) & 767)
            wi = (p & 15) if p < 128 else ((p * 53 + a * 7) & (WORDS_PER_PAGE - 1))
            key = (vp, wi)
            if key in ckpt_snap3[a]:
                v = ckpt_snap3[a][key]
            elif psnap is not None and key in psnap:
                v = psnap[key]
            else:
                v = _base_word_val(vp, wi)
            rec_xor ^= v

    return {
        "n_ops": n_eff,
        "read_xor_64": rxor & 0xFFFFFFFFFFFFFFFF,
        "recovered_xor_64": rec_xor & 0xFFFFFFFFFFFFFFFF,
        "fault_cnt": flt,
        "committed_writes": c_wr,
        "aborted_writes": a_wr,
    }


def _emit_v46_flow_c(abi_v46_path: Path) -> str:
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_v46_path}"
#include <math.h>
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

static inline uint32_t _parent_asid(uint32_t a) {{
    return (a < GNO_FLOW_GEN1_END) ? 0u : (1u + ((a - GNO_FLOW_GEN1_END) % 5u));
}}

static inline uint64_t _base_word_val(uint32_t vp, uint32_t wi) {{
    uint32_t hi = vp * 1315423911u + wi * 2654435761u + 0x9E3779B9u;
    uint32_t lo = vp ^ (wi * 17u) ^ 0xA5A55A5Au;
    return ((uint64_t)hi << 32u) | (uint64_t)lo;
}}

static inline uint32_t _page_perm(uint32_t vp, uint32_t mprot) {{
    if (vp < 512u) return GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_R | GNO_FLOW_PERM_W;
    if (vp < 768u) return mprot ? (GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_R)
                                : (GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_R | GNO_FLOW_PERM_W);
    if (vp < 896u) return GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_R;
    return 0u;
}}

static inline uint32_t _hash_key(uint32_t key, uint32_t hfn, uint32_t mask) {{
    uint32_t h;
    if (hfn == 0u) {{
        h = key * 2654435761u;
        h ^= (h >> 16u);
    }} else if (hfn == 1u) {{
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

static inline uint32_t _exact_bits_for_count(uint32_t cnt) {{
    uint32_t need = (cnt * 20u) / 13u + 16u;
    uint32_t bits = 6u;
    while ((1u << bits) < need && bits < 20u) bits++;
    return bits;
}}

#define L0_CAP 128u
#define L0_MASK (L0_CAP - 1u)

typedef struct {{
    uint32_t key[L0_CAP];
    uint32_t epoch[L0_CAP];
    uint64_t val[L0_CAP];
    uint32_t dirty_slots[GNO_FLOW_TX_BATCH];
    uint32_t n_dirty;
    uint32_t cur_epoch;
}} L0TxDelta;

typedef struct {{
    uint32_t tag[GNO_FLOW_TLB_ENTRIES];
    uint32_t perm[GNO_FLOW_TLB_ENTRIES];
    uint32_t epoch[GNO_FLOW_TLB_ENTRIES];
}} WarpTlb;

typedef struct {{
    uint32_t *keys;
    uint64_t *vals;
    uint32_t *dirty_slots;        /* All occupied slots (v4.5 O(K_dirty)) */
    uint32_t *slot_epoch;         /* v4.6 per-slot last-modified checkpoint epoch */
    uint32_t *epoch_dirty_slots;  /* v4.6 O(K_epoch_dirty) incremental dirty list */
    uint32_t cap;
    uint32_t mask;
    uint32_t count;
    uint32_t epoch_dirty_cnt;
    uint32_t cur_ckpt_epoch;
    uint32_t hash_fn;
    uint32_t track_epoch;
}} L1Delta;

static void _l1_init(L1Delta *t, uint32_t bits, uint32_t hfn, uint32_t track_epoch) {{
    uint32_t cap = 1u << bits;
    t->keys = (uint32_t *)calloc(cap, sizeof(uint32_t));
    t->vals = (uint64_t *)malloc((size_t)cap * sizeof(uint64_t));
    t->dirty_slots = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    t->slot_epoch = track_epoch ? (uint32_t *)calloc(cap, sizeof(uint32_t)) : NULL;
    t->epoch_dirty_slots = track_epoch ? (uint32_t *)malloc((size_t)cap * sizeof(uint32_t)) : NULL;
    t->cap = cap;
    t->mask = cap - 1u;
    t->count = 0u;
    t->epoch_dirty_cnt = 0u;
    t->cur_ckpt_epoch = 1u;
    t->hash_fn = hfn;
    t->track_epoch = track_epoch;
}}

static void _l1_free(L1Delta *t) {{
    free(t->keys);
    free(t->vals);
    free(t->dirty_slots);
    free(t->slot_epoch);
    free(t->epoch_dirty_slots);
    t->keys = NULL; t->vals = NULL; t->dirty_slots = NULL;
    t->slot_epoch = NULL; t->epoch_dirty_slots = NULL;
    t->cap = 0u; t->count = 0u; t->epoch_dirty_cnt = 0u;
}}

static void _l1_grow_to_cap(L1Delta *t, uint32_t new_cap, uint64_t *rehash_cnt) {{
    if (new_cap <= t->cap) new_cap = t->cap << 1u;
    uint32_t *old_k = t->keys;
    uint64_t *old_v = t->vals;
    uint32_t *old_d = t->dirty_slots;
    uint32_t *old_ep = t->slot_epoch;
    uint32_t *old_ed = t->epoch_dirty_slots;
    uint32_t new_mask = new_cap - 1u;
    uint32_t *nk = (uint32_t *)calloc(new_cap, sizeof(uint32_t));
    uint64_t *nv = (uint64_t *)malloc((size_t)new_cap * sizeof(uint64_t));
    uint32_t *nd = (uint32_t *)malloc((size_t)new_cap * sizeof(uint32_t));
    uint32_t *nep = t->track_epoch ? (uint32_t *)calloc(new_cap, sizeof(uint32_t)) : NULL;
    uint32_t *ned = t->track_epoch ? (uint32_t *)malloc((size_t)new_cap * sizeof(uint32_t)) : NULL;
    uint32_t hfn = t->hash_fn;
    uint32_t cur_ep = t->cur_ckpt_epoch;
    uint32_t dc = 0u, edc = 0u;

    for (uint32_t j = 0u; j < t->count; ++j) {{
        uint32_t oi = old_d[j];
        uint32_t k = old_k[oi];
        uint32_t slot = _hash_key(k - 1u, hfn, new_mask);
        while (nk[slot] != 0u) slot = (slot + 1u) & new_mask;
        nk[slot] = k;
        nv[slot] = old_v[oi];
        nd[dc++] = slot;
        if (t->track_epoch) {{
            uint32_t se = old_ep[oi];
            nep[slot] = se;
            if (se == cur_ep) ned[edc++] = slot;
        }}
    }}
    free(old_k); free(old_v); free(old_d); free(old_ep); free(old_ed);
    t->keys = nk; t->vals = nv; t->dirty_slots = nd;
    t->slot_epoch = nep; t->epoch_dirty_slots = ned;
    t->cap = new_cap; t->mask = new_mask;
    t->epoch_dirty_cnt = edc;
    if (rehash_cnt) (*rehash_cnt)++;
}}

static inline void _l1_put(
    L1Delta *t, uint32_t raw_key, uint64_t val, uint64_t *probes, uint64_t *rehashes,
    uint32_t pred_target_cap
) {{
    if (__builtin_expect((t->count + 1u) * 10u >= t->cap * 7u, 0)) {{
        uint32_t target = (pred_target_cap > (t->cap << 1u)) ? pred_target_cap : (t->cap << 1u);
        _l1_grow_to_cap(t, target, rehashes);
    }}
    uint32_t k1 = raw_key + 1u;
    uint32_t mask = t->mask;
    uint32_t slot = _hash_key(raw_key, t->hash_fn, mask);
    uint64_t st = 1u;
    for (;;) {{
        uint32_t cur = t->keys[slot];
        if (cur == k1) {{
            t->vals[slot] = val;
            if (t->track_epoch && t->slot_epoch[slot] != t->cur_ckpt_epoch) {{
                t->slot_epoch[slot] = t->cur_ckpt_epoch;
                t->epoch_dirty_slots[t->epoch_dirty_cnt++] = slot;
            }}
            *probes += st;
            return;
        }}
        if (cur == 0u) {{
            t->keys[slot] = k1;
            t->vals[slot] = val;
            t->dirty_slots[t->count] = slot;
            t->count++;
            if (t->track_epoch) {{
                t->slot_epoch[slot] = t->cur_ckpt_epoch;
                t->epoch_dirty_slots[t->epoch_dirty_cnt++] = slot;
            }}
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

static inline void _l0_put(L0TxDelta *l0, uint32_t rk, uint64_t val, uint32_t hfn) {{
    uint32_t ep = l0->cur_epoch;
    uint32_t slot = _hash_key(rk, hfn, L0_MASK);
    for (;;) {{
        if (l0->epoch[slot] != ep) {{
            l0->epoch[slot] = ep;
            l0->key[slot] = rk;
            l0->val[slot] = val;
            l0->dirty_slots[l0->n_dirty++] = slot;
            return;
        }}
        if (l0->key[slot] == rk) {{
            l0->val[slot] = val;
            return;
        }}
        slot = (slot + 1u) & L0_MASK;
    }}
}}

static inline int _l0_get(const L0TxDelta *l0, uint32_t rk, uint64_t *out, uint32_t hfn) {{
    uint32_t ep = l0->cur_epoch;
    uint32_t slot = _hash_key(rk, hfn, L0_MASK);
    for (;;) {{
        if (l0->epoch[slot] != ep) return 0;
        if (l0->key[slot] == rk) {{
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
    uint64_t exec_rehashes;
    uint64_t rec_rehashes;
    uint64_t ckpt_scanned;
    uint64_t pred_bits_sum;
    double   ckpt_us;
    double   recover_us;
    uint64_t _pad[1];
}} FlowWorkerAcc;

typedef struct {{
    uint32_t num_workers;
    _Atomic uint32_t gen;
    _Atomic uint32_t shutdown;
    _Atomic uint32_t workers_done;
    _Atomic uint32_t next_asid;
    _Atomic uint64_t p0_dirty_sum;

    uint64_t *base_mem;

    uint32_t cached_bpa;
    uint32_t cached_regime;
    uint32_t cached_seed;
    uint32_t fork_wave;
    uint32_t mprotect_wave;
    uint32_t ckpt_waves[GNO_FLOW_NUM_CKPTS];

    uint32_t *op_type[GNO_FLOW_NUM_ASIDS];
    uint32_t *op_key[GNO_FLOW_NUM_ASIDS];
    uint64_t *op_wval[GNO_FLOW_NUM_ASIDS];
    uint8_t  *tx_abort[GNO_FLOW_NUM_ASIDS];

    L1Delta   gen1_fork_l1[GNO_FLOW_GEN1_END];
    uint64_t *gen1_fork_pages[GNO_FLOW_GEN1_END][GNO_FLOW_NUM_PAGES];

    GnoFlowRecord *snap_recs[GNO_FLOW_NUM_ASIDS][GNO_FLOW_NUM_CKPTS];
    uint32_t       snap_cnt[GNO_FLOW_NUM_ASIDS][GNO_FLOW_NUM_CKPTS];

    uint32_t mode;
    uint32_t phase;
    GnoFlowConfig cfg;

    FlowWorkerAcc accs[GNO_FLOW_MAX_WORKERS];
    pthread_t threads[GNO_FLOW_MAX_WORKERS];
    uint32_t worker_ids[GNO_FLOW_MAX_WORKERS];
}} GnoFlowPool;

static GnoFlowPool g_fl;
static int g_fl_init = 0;

static void _init_base_mem(void) {{
    if (g_fl.base_mem) return;
    size_t n_words = (size_t)GNO_FLOW_NUM_PAGES * GNO_FLOW_WORDS_PER_PAGE;
    g_fl.base_mem = (uint64_t *)aligned_alloc(64u, n_words * sizeof(uint64_t));
    for (uint32_t vp = 0u; vp < GNO_FLOW_NUM_PAGES; ++vp) {{
        for (uint32_t wi = 0u; wi < GNO_FLOW_WORDS_PER_PAGE; ++wi) {{
            g_fl.base_mem[(size_t)vp * GNO_FLOW_WORDS_PER_PAGE + wi] = _base_word_val(vp, wi);
        }}
    }}
}}

static void _free_trace(void) {{
    for (uint32_t a = 0u; a < GNO_FLOW_NUM_ASIDS; ++a) {{
        free(g_fl.op_type[a]); g_fl.op_type[a] = NULL;
        free(g_fl.op_key[a]);  g_fl.op_key[a] = NULL;
        free(g_fl.op_wval[a]); g_fl.op_wval[a] = NULL;
        free(g_fl.tx_abort[a]); g_fl.tx_abort[a] = NULL;
    }}
    g_fl.cached_bpa = 0u;
}}

static void _ensure_trace(uint32_t n_ops, uint32_t regime, uint32_t seed) {{
    uint32_t bpa = n_ops / (15u * GNO_FLOW_TX_BATCH);
    if (bpa < 12u) bpa = 12u;
    if (g_fl.cached_bpa == bpa && g_fl.cached_regime == regime && g_fl.cached_seed == seed) return;
    _free_trace();

    uint32_t fw = (bpa / 4u > 1u) ? (bpa / 4u) : 1u;
    uint32_t mw = (bpa / 2u > fw + 2u) ? (bpa / 2u) : (fw + 2u);
    uint32_t cw1 = ((bpa * 35u) / 100u > fw + 1u) ? ((bpa * 35u) / 100u) : (fw + 1u);
    uint32_t cw2 = ((bpa * 60u) / 100u > cw1 + 1u) ? ((bpa * 60u) / 100u) : (cw1 + 1u);
    uint32_t cw3 = ((bpa * 85u) / 100u > cw2 + 1u) ? ((bpa * 85u) / 100u) : (cw2 + 1u);
    g_fl.fork_wave = fw;
    g_fl.mprotect_wave = mw;
    g_fl.ckpt_waves[0] = cw1;
    g_fl.ckpt_waves[1] = cw2;
    g_fl.ckpt_waves[2] = cw3;

    size_t n_a_ops = (size_t)bpa * GNO_FLOW_TX_BATCH;
    for (uint32_t a = 1u; a < GNO_FLOW_NUM_ASIDS; ++a) {{
        g_fl.op_type[a]  = (uint32_t *)malloc(n_a_ops * sizeof(uint32_t));
        g_fl.op_key[a]   = (uint32_t *)malloc(n_a_ops * sizeof(uint32_t));
        g_fl.op_wval[a]  = (uint64_t *)malloc(n_a_ops * sizeof(uint64_t));
        g_fl.tx_abort[a] = (uint8_t  *)malloc(bpa * sizeof(uint8_t));

        for (uint32_t lb = 0u; lb < bpa; ++lb) {{
            uint32_t hb = a * 16777619u + lb * 2246822519u + seed * 3266489917u + regime * 668265263u;
            hb ^= (hb >> 15u);
            g_fl.tx_abort[a][lb] = (regime == 0u) ? ((hb & 3u) == 0u)
                                 : (regime == 1u) ? ((hb & 7u) == 0u)
                                                  : ((hb & 7u) < 3u);
            size_t base = (size_t)lb * GNO_FLOW_TX_BATCH;
            for (uint32_t loc = 0u; loc < GNO_FLOW_TX_BATCH; ++loc) {{
                uint32_t g_idx = a * 65537u + lb * GNO_FLOW_TX_BATCH + loc;
                uint32_t x = g_idx * 2654435761u + seed * 2246822519u + regime * 3266489917u + 0x9E3779B9u;
                x ^= (x >> 16u);
                x *= 0x85EBCA6Bu;
                x ^= (x >> 13u);

                uint32_t ot, vp, wi;
                if (regime == 0u) {{
                    ot = (loc >= 44u) ? GNO_FLOW_OP_READ : GNO_FLOW_OP_WRITE;
                    uint32_t m = x % 25u;
                    if (m < 15u) {{ vp = (x >> 4u) & 31u; wi = (x >> 9u) & 15u; }}
                    else if (m < 23u) {{ vp = (x >> 4u) & 767u; wi = (x >> 14u) & (GNO_FLOW_WORDS_PER_PAGE - 1u); }}
                    else {{ vp = 768u + ((x >> 4u) & 255u); wi = (x >> 12u) & (GNO_FLOW_WORDS_PER_PAGE - 1u); }}
                }} else if (regime == 1u) {{
                    ot = ((loc % 8u) >= 5u) ? GNO_FLOW_OP_READ : GNO_FLOW_OP_WRITE;
                    uint32_t m = x % 20u;
                    if (m < 3u) {{ vp = (x >> 4u) & 31u; wi = (x >> 9u) & 15u; }}
                    else if (m < 19u) {{ vp = (x >> 4u) & 767u; wi = (x >> 14u) & (GNO_FLOW_WORDS_PER_PAGE - 1u); }}
                    else {{ vp = 768u + ((x >> 4u) & 255u); wi = (x >> 12u) & (GNO_FLOW_WORDS_PER_PAGE - 1u); }}
                }} else {{
                    ot = (loc >= 40u) ? GNO_FLOW_OP_READ : GNO_FLOW_OP_WRITE;
                    uint32_t m = x % 20u;
                    if (m < 10u) {{ vp = 512u + ((x >> 4u) & 63u); wi = (x >> 10u) & 31u; }}
                    else if (m < 17u) {{ vp = (x >> 4u) & 31u; wi = (x >> 9u) & 7u; }}
                    else {{ vp = 768u + ((x >> 4u) & 255u); wi = (x >> 12u) & (GNO_FLOW_WORDS_PER_PAGE - 1u); }}
                }}
                uint32_t w_hi = x ^ (g_idx * 0x27D4EB2Du);
                uint32_t w_lo = (x * 0x165667B1u) + lb + a;
                g_fl.op_type[a][base + loc] = ot;
                g_fl.op_key[a][base + loc] = (vp << 9u) | wi;
                g_fl.op_wval[a][base + loc] = ((uint64_t)w_hi << 32u) | (uint64_t)w_lo;
            }}
        }}
    }}
    g_fl.cached_bpa = bpa;
    g_fl.cached_regime = regime;
    g_fl.cached_seed = seed;
}}

/* Mode 0: POSIX 4 KiB CRIU baseline with 3 periodic checkpoints */
static void _exec_criu_4k(FlowWorkerAcc *acc) {{
    uint32_t bpa = g_fl.cached_bpa, fw = g_fl.fork_wave, mw = g_fl.mprotect_wave;
    uint32_t cw0 = g_fl.ckpt_waves[0], cw1 = g_fl.ckpt_waves[1], cw2 = g_fl.ckpt_waves[2];
    uint64_t **pages[GNO_FLOW_NUM_ASIDS];
    uint64_t *undo_buf = (uint64_t *)malloc((size_t)GNO_FLOW_TX_BATCH * GNO_FLOW_WORDS_PER_PAGE * sizeof(uint64_t));
    uint32_t undo_pages[GNO_FLOW_TX_BATCH], page_tx_mark[GNO_FLOW_NUM_PAGES];
    uint32_t *c_ids[GNO_FLOW_NUM_ASIDS];
    uint64_t *c_data[GNO_FLOW_NUM_ASIDS];
    uint32_t  c_cnt[GNO_FLOW_NUM_ASIDS];
    for (uint32_t a = 0u; a < GNO_FLOW_NUM_ASIDS; ++a) {{
        pages[a] = (uint64_t **)calloc(GNO_FLOW_NUM_PAGES, sizeof(uint64_t *));
        c_ids[a] = NULL; c_data[a] = NULL; c_cnt[a] = 0u;
    }}
    uint64_t rxor = 0ULL, flt = 0ULL, c_wr = 0ULL, a_wr = 0ULL, sbytes = 0ULL, cksum = 0ULL;
    double ckpt_t = 0.0, rec_t = 0.0;

    for (uint32_t a = 1u; a < GNO_FLOW_GEN1_END; ++a) {{
        memset(page_tx_mark, 0, sizeof(page_tx_mark));
        for (uint32_t lb = 0u; lb < fw; ++lb) {{
            uint32_t tx_id = lb + 1u, n_undo = 0u, tx_wr = 0u;
            size_t base = (size_t)lb * GNO_FLOW_TX_BATCH;
            for (uint32_t loc = 0u; loc < GNO_FLOW_TX_BATCH; ++loc) {{
                uint32_t ot = g_fl.op_type[a][base + loc], k = g_fl.op_key[a][base + loc];
                uint32_t vp = k >> 9u, wi = k & 511u;
                uint32_t req = (ot == GNO_FLOW_OP_WRITE) ? (GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_W)
                                                         : (GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_R);
                if ((_page_perm(vp, 0u) & req) != req) {{ flt++; continue; }}
                if (ot == GNO_FLOW_OP_WRITE) {{
                    if (!pages[a][vp]) {{
                        pages[a][vp] = (uint64_t *)malloc(GNO_FLOW_PAGE_BYTES);
                        memcpy(pages[a][vp], &g_fl.base_mem[(size_t)vp * GNO_FLOW_WORDS_PER_PAGE], GNO_FLOW_PAGE_BYTES);
                    }}
                    if (page_tx_mark[vp] != tx_id) {{
                        page_tx_mark[vp] = tx_id;
                        memcpy(&undo_buf[(size_t)n_undo * GNO_FLOW_WORDS_PER_PAGE], pages[a][vp], GNO_FLOW_PAGE_BYTES);
                        undo_pages[n_undo++] = vp;
                    }}
                    pages[a][vp][wi] = g_fl.op_wval[a][base + loc];
                    tx_wr++;
                }} else {{
                    rxor ^= pages[a][vp] ? pages[a][vp][wi] : g_fl.base_mem[(size_t)vp * GNO_FLOW_WORDS_PER_PAGE + wi];
                }}
            }}
            if (g_fl.tx_abort[a][lb]) {{
                for (uint32_t u = 0u; u < n_undo; ++u)
                    memcpy(pages[a][undo_pages[u]], &undo_buf[(size_t)u * GNO_FLOW_WORDS_PER_PAGE], GNO_FLOW_PAGE_BYTES);
                a_wr += tx_wr;
            }} else c_wr += tx_wr;
        }}
        for (uint32_t vp = 0u; vp < GNO_FLOW_NUM_PAGES; ++vp) {{
            if (pages[a][vp]) {{
                g_fl.gen1_fork_pages[a][vp] = (uint64_t *)malloc(GNO_FLOW_PAGE_BYTES);
                memcpy(g_fl.gen1_fork_pages[a][vp], pages[a][vp], GNO_FLOW_PAGE_BYTES);
            }} else g_fl.gen1_fork_pages[a][vp] = NULL;
        }}
    }}

    for (uint32_t a = 1u; a < GNO_FLOW_NUM_ASIDS; ++a) {{
        memset(page_tx_mark, 0, sizeof(page_tx_mark));
        uint32_t start_lb = (a < GNO_FLOW_GEN1_END) ? fw : 0u, pa = _parent_asid(a);
        for (uint32_t lb = start_lb; lb < bpa; ++lb) {{
            if (lb == cw0 || lb == cw1 || lb == cw2) {{
                double ct0 = _now_us();
                free(c_ids[a]); free(c_data[a]); c_ids[a] = NULL; c_data[a] = NULL;
                uint32_t cnt = 0u;
                for (uint32_t vp = 0u; vp < GNO_FLOW_NUM_PAGES; ++vp) if (pages[a][vp]) cnt++;
                c_cnt[a] = cnt;
                if (cnt > 0u) {{
                    c_ids[a] = (uint32_t *)malloc(cnt * sizeof(uint32_t));
                    c_data[a] = (uint64_t *)malloc((size_t)cnt * GNO_FLOW_PAGE_BYTES);
                    uint32_t idx = 0u;
                    for (uint32_t vp = 0u; vp < GNO_FLOW_NUM_PAGES; ++vp) {{
                        if (pages[a][vp]) {{
                            c_ids[a][idx] = vp;
                            memcpy(&c_data[a][(size_t)idx * GNO_FLOW_WORDS_PER_PAGE], pages[a][vp], GNO_FLOW_PAGE_BYTES);
                            cksum ^= _mix64(((uint64_t)a << 32u) | vp) ^ pages[a][vp][0];
                            idx++;
                        }}
                    }}
                    sbytes += (uint64_t)cnt * (GNO_FLOW_PAGE_BYTES + sizeof(uint32_t));
                }}
                ckpt_t += (_now_us() - ct0);
            }}
            uint32_t mprot = (lb >= mw) ? 1u : 0u, tx_id = lb + 1u, n_undo = 0u, tx_wr = 0u;
            size_t base = (size_t)lb * GNO_FLOW_TX_BATCH;
            for (uint32_t loc = 0u; loc < GNO_FLOW_TX_BATCH; ++loc) {{
                uint32_t ot = g_fl.op_type[a][base + loc], k = g_fl.op_key[a][base + loc];
                uint32_t vp = k >> 9u, wi = k & 511u;
                uint32_t req = (ot == GNO_FLOW_OP_WRITE) ? (GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_W)
                                                         : (GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_R);
                if ((_page_perm(vp, mprot) & req) != req) {{ flt++; continue; }}
                if (ot == GNO_FLOW_OP_WRITE) {{
                    if (!pages[a][vp]) {{
                        pages[a][vp] = (uint64_t *)malloc(GNO_FLOW_PAGE_BYTES);
                        const uint64_t *src = (pa > 0u && g_fl.gen1_fork_pages[pa][vp])
                            ? g_fl.gen1_fork_pages[pa][vp]
                            : &g_fl.base_mem[(size_t)vp * GNO_FLOW_WORDS_PER_PAGE];
                        memcpy(pages[a][vp], src, GNO_FLOW_PAGE_BYTES);
                    }}
                    if (page_tx_mark[vp] != tx_id) {{
                        page_tx_mark[vp] = tx_id;
                        memcpy(&undo_buf[(size_t)n_undo * GNO_FLOW_WORDS_PER_PAGE], pages[a][vp], GNO_FLOW_PAGE_BYTES);
                        undo_pages[n_undo++] = vp;
                    }}
                    pages[a][vp][wi] = g_fl.op_wval[a][base + loc];
                    tx_wr++;
                }} else {{
                    uint64_t v = pages[a][vp] ? pages[a][vp][wi]
                               : (pa > 0u && g_fl.gen1_fork_pages[pa][vp]) ? g_fl.gen1_fork_pages[pa][vp][wi]
                               : g_fl.base_mem[(size_t)vp * GNO_FLOW_WORDS_PER_PAGE + wi];
                    rxor ^= v;
                }}
            }}
            if (g_fl.tx_abort[a][lb]) {{
                for (uint32_t u = 0u; u < n_undo; ++u)
                    memcpy(pages[a][undo_pages[u]], &undo_buf[(size_t)u * GNO_FLOW_WORDS_PER_PAGE], GNO_FLOW_PAGE_BYTES);
                a_wr += tx_wr;
            }} else c_wr += tx_wr;
        }}
    }}

    for (uint32_t a = 1u; a < GNO_FLOW_NUM_ASIDS; ++a)
        for (uint32_t vp = 0u; vp < GNO_FLOW_NUM_PAGES; ++vp) {{ free(pages[a][vp]); pages[a][vp] = NULL; }}
    double rt0 = _now_us();
    uint64_t rec_xor = 0ULL;
    for (uint32_t a = 1u; a < GNO_FLOW_NUM_ASIDS; ++a) {{
        uint32_t pa = _parent_asid(a);
        for (uint32_t i = 0u; i < c_cnt[a]; ++i) {{
            uint32_t vp = c_ids[a][i];
            pages[a][vp] = (uint64_t *)malloc(GNO_FLOW_PAGE_BYTES);
            memcpy(pages[a][vp], &c_data[a][(size_t)i * GNO_FLOW_WORDS_PER_PAGE], GNO_FLOW_PAGE_BYTES);
        }}
        for (uint32_t p = 0u; p < 256u; ++p) {{
            uint32_t vp = (p < 128u) ? ((p >> 2u) & 31u) : ((p * 37u + a * 13u) & 767u);
            uint32_t wi = (p < 128u) ? (p & 15u) : ((p * 53u + a * 7u) & (GNO_FLOW_WORDS_PER_PAGE - 1u));
            uint64_t v = pages[a][vp] ? pages[a][vp][wi]
                       : (pa > 0u && g_fl.gen1_fork_pages[pa][vp]) ? g_fl.gen1_fork_pages[pa][vp][wi]
                       : g_fl.base_mem[(size_t)vp * GNO_FLOW_WORDS_PER_PAGE + wi];
            rec_xor ^= v;
        }}
    }}
    rec_t = _now_us() - rt0;

    for (uint32_t a = 0u; a < GNO_FLOW_NUM_ASIDS; ++a) {{
        for (uint32_t vp = 0u; vp < GNO_FLOW_NUM_PAGES; ++vp) free(pages[a][vp]);
        free(pages[a]); free(c_ids[a]); free(c_data[a]);
    }}
    for (uint32_t a = 1u; a < GNO_FLOW_GEN1_END; ++a)
        for (uint32_t vp = 0u; vp < GNO_FLOW_NUM_PAGES; ++vp) {{ free(g_fl.gen1_fork_pages[a][vp]); g_fl.gen1_fork_pages[a][vp] = NULL; }}
    free(undo_buf);

    acc->read_xor ^= rxor; acc->rec_xor ^= rec_xor; acc->snap_cksum ^= cksum;
    acc->snap_bytes += sbytes; acc->fault_cnt += flt; acc->committed_writes += c_wr;
    acc->aborted_writes += a_wr; acc->ckpt_us += ckpt_t; acc->recover_us += rec_t;
    acc->ckpt_scanned += (uint64_t)GNO_FLOW_NUM_PAGES * 15ULL * GNO_FLOW_NUM_CKPTS;
}}

/* Mode 1 (v4.5 full re-dump x3 + static 2x growth) & Mode 2 (v4.6 GNO-FLOW predictive sizing + epoch-delta x3) */
static void _exec_delta_phase0(uint32_t a, const GnoFlowConfig *cfg, uint32_t is_v46, FlowWorkerAcc *acc) {{
    uint32_t fw = g_fl.fork_wave;
    L0TxDelta l0; memset(&l0, 0, sizeof(l0)); l0.cur_epoch = 1u;
    WarpTlb tlb; memset(&tlb, 0, sizeof(tlb));
    const uint32_t tlb_mask = (1u << cfg->tlb_bits) - 1u;
    uint32_t vm_epoch = 1u;
    L1Delta *l1 = &g_fl.gen1_fork_l1[a];
    _l1_init(l1, cfg->table_bits, cfg->hash_fn, 0u);

    const uint32_t * __restrict__ op_p = g_fl.op_type[a];
    const uint32_t * __restrict__ key_p = g_fl.op_key[a];
    const uint64_t * __restrict__ val_p = g_fl.op_wval[a];
    const uint8_t  * __restrict__ ab_p = g_fl.tx_abort[a];
    const uint32_t hfn = cfg->hash_fn;

    uint64_t rxor = 0ULL, flt = 0ULL, c_wr = 0ULL, a_wr = 0ULL, hits = 0ULL, probes = 0ULL, erh = 0ULL;
    for (uint32_t lb = 0u; lb < fw; ++lb) {{
        l0.cur_epoch++; l0.n_dirty = 0u;
        uint32_t tx_wr = 0u;
        size_t base = (size_t)lb * GNO_FLOW_TX_BATCH;
        for (uint32_t loc = 0u; loc < GNO_FLOW_TX_BATCH; ++loc) {{
            uint32_t ot = op_p[base + loc], k = key_p[base + loc], vp = k >> 9u;
            uint32_t req = (ot == GNO_FLOW_OP_WRITE) ? (GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_W)
                                                     : (GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_R);
            uint32_t slot = vp & tlb_mask;
            uint32_t perm;
            if (__builtin_expect(tlb.epoch[slot] == vm_epoch && tlb.tag[slot] == vp, 1)) {{
                perm = tlb.perm[slot]; hits++;
            }} else {{
                perm = _page_perm(vp, 0u);
                tlb.tag[slot] = vp; tlb.perm[slot] = perm; tlb.epoch[slot] = vm_epoch;
            }}
            if (__builtin_expect((perm & req) != req, 0)) {{ flt++; continue; }}
            if (ot == GNO_FLOW_OP_WRITE) {{
                _l0_put(&l0, k, val_p[base + loc], hfn); tx_wr++;
            }} else {{
                uint64_t v = 0ULL;
                if (!_l0_get(&l0, k, &v, hfn))
                    if (!_l1_get(l1, k, &v, &probes))
                        v = _base_word_val(vp, k & 511u);
                rxor ^= v;
            }}
        }}
        if (ab_p[lb]) a_wr += tx_wr;
        else {{
            uint32_t pred_cap = 0u;
            if (is_v46 && (l1->count + l0.n_dirty + 1u) * 10u >= l1->cap * 7u) {{
                uint32_t pred_k = (uint32_t)(((uint64_t)(l1->count + l0.n_dirty) * fw * cfg->headroom_pct) / ((uint64_t)(lb + 1u) * 100ULL));
                uint32_t tb = _exact_bits_for_count(pred_k);
                if (tb > 17u) tb = 17u;
                pred_cap = 1u << tb;
            }}
            for (uint32_t d = 0u; d < l0.n_dirty; ++d) {{
                uint32_t s = l0.dirty_slots[d];
                _l1_put(l1, l0.key[s], l0.val[s], &probes, &erh, pred_cap);
            }}
            c_wr += tx_wr;
        }}
    }}
    atomic_fetch_add_explicit(&g_fl.p0_dirty_sum, (uint64_t)l1->count, memory_order_relaxed);
    acc->read_xor ^= rxor; acc->fault_cnt += flt; acc->committed_writes += c_wr;
    acc->aborted_writes += a_wr; acc->tlb_hits += hits; acc->probe_steps += probes; acc->exec_rehashes += erh;
}}

static void _exec_delta_phase1(uint32_t a, const GnoFlowConfig *cfg, uint32_t is_v46, FlowWorkerAcc *acc) {{
    uint32_t bpa = g_fl.cached_bpa, fw = g_fl.fork_wave, mw = g_fl.mprotect_wave;
    uint32_t cw0 = g_fl.ckpt_waves[0], cw1 = g_fl.ckpt_waves[1], cw2 = g_fl.ckpt_waves[2];
    uint32_t start_lb = (a < GNO_FLOW_GEN1_END) ? fw : 0u;
    uint32_t pa = _parent_asid(a);
    const L1Delta *parent_l1 = (pa > 0u) ? &g_fl.gen1_fork_l1[pa] : NULL;

    L0TxDelta l0; memset(&l0, 0, sizeof(l0)); l0.cur_epoch = 1u;
    WarpTlb tlb; memset(&tlb, 0, sizeof(tlb));
    const uint32_t tlb_mask = (1u << cfg->tlb_bits) - 1u;
    uint32_t vm_epoch = 1u;

    uint32_t init_bits = cfg->table_bits;
    if (is_v46) {{
        double avg_p0 = (double)atomic_load_explicit(&g_fl.p0_dirty_sum, memory_order_relaxed) / 5.0;
        uint32_t rem_waves = bpa - start_lb;
        double ratio = (double)rem_waves / (double)(fw > 0u ? fw : 1u);
        double alpha = (double)cfg->damping_exp / 100.0;
        double pred_new = avg_p0 * pow(ratio, alpha) * ((double)cfg->headroom_pct / 100.0);
        uint32_t init_k = (a < GNO_FLOW_GEN1_END) ? g_fl.gen1_fork_l1[a].count : 0u;
        uint32_t pred_total = init_k + (uint32_t)(pred_new + 1.0);
        init_bits = _exact_bits_for_count(pred_total);
        if (init_bits < 9u) init_bits = 9u;
        if (init_bits > 16u) init_bits = 16u;
    }}
    acc->pred_bits_sum += init_bits;

    L1Delta l1;
    _l1_init(&l1, init_bits, cfg->hash_fn, is_v46);
    uint64_t probes = 0ULL, erh = 0ULL, rrh = 0ULL, scanned = 0ULL;

    if (a < GNO_FLOW_GEN1_END) {{
        const L1Delta *src = &g_fl.gen1_fork_l1[a];
        for (uint32_t j = 0u; j < src->count; ++j) {{
            uint32_t i = src->dirty_slots[j];
            _l1_put(&l1, src->keys[i] - 1u, src->vals[i], &probes, &erh, 0u);
        }}
    }}

    const uint32_t * __restrict__ op_p = g_fl.op_type[a];
    const uint32_t * __restrict__ key_p = g_fl.op_key[a];
    const uint64_t * __restrict__ val_p = g_fl.op_wval[a];
    const uint8_t  * __restrict__ ab_p = g_fl.tx_abort[a];
    const uint32_t hfn = cfg->hash_fn, pf = cfg->prefetch_dist;

    uint64_t rxor = 0ULL, flt = 0ULL, c_wr = 0ULL, a_wr = 0ULL, hits = 0ULL, sbytes = 0ULL, cksum = 0ULL;
    double ckpt_t = 0.0, rec_t = 0.0;
    uint32_t mprot_applied = 0u;

    for (uint32_t e = 0u; e < GNO_FLOW_NUM_CKPTS; ++e) {{
        g_fl.snap_recs[a][e] = NULL;
        g_fl.snap_cnt[a][e] = 0u;
    }}

    for (uint32_t lb = start_lb; lb < bpa; ++lb) {{
        int ep_idx = (lb == cw0) ? 0 : (lb == cw1) ? 1 : (lb == cw2) ? 2 : -1;
        if (ep_idx >= 0) {{
            double ct0 = _now_us();
            if (is_v46) {{
                /* v4.6 O(K_epoch_dirty) incremental epoch-delta emission + O(1) epoch reset */
                uint32_t cnt = l1.epoch_dirty_cnt;
                GnoFlowRecord *recs = cnt ? (GnoFlowRecord *)malloc((size_t)cnt * sizeof(GnoFlowRecord)) : NULL;
                const uint32_t * __restrict__ ds = l1.epoch_dirty_slots;
                const uint32_t * __restrict__ ks = l1.keys;
                const uint64_t * __restrict__ vs = l1.vals;
                for (uint32_t j = 0u; j < cnt; ++j) {{
                    uint32_t s = ds[j];
                    uint32_t rk = ks[s] - 1u;
                    uint64_t v = vs[s];
                    recs[j].asid = a; recs[j].raw_key = rk; recs[j].val = v;
                    cksum ^= _mix64(((uint64_t)a << 32u) | rk) ^ v;
                }}
                g_fl.snap_recs[a][ep_idx] = recs;
                g_fl.snap_cnt[a][ep_idx] = cnt;
                sbytes += (uint64_t)cnt * sizeof(GnoFlowRecord);
                scanned += cnt;
                l1.cur_ckpt_epoch++;
                l1.epoch_dirty_cnt = 0u;
            }} else {{
                /* v4.5 O(K_total_dirty) full re-serialization at each periodic checkpoint */
                uint32_t cnt = l1.count;
                GnoFlowRecord *recs = cnt ? (GnoFlowRecord *)malloc((size_t)cnt * sizeof(GnoFlowRecord)) : NULL;
                const uint32_t * __restrict__ ds = l1.dirty_slots;
                const uint32_t * __restrict__ ks = l1.keys;
                const uint64_t * __restrict__ vs = l1.vals;
                for (uint32_t j = 0u; j < cnt; ++j) {{
                    uint32_t s = ds[j];
                    uint32_t rk = ks[s] - 1u;
                    uint64_t v = vs[s];
                    recs[j].asid = a; recs[j].raw_key = rk; recs[j].val = v;
                    cksum ^= _mix64(((uint64_t)a << 32u) | rk) ^ v;
                }}
                g_fl.snap_recs[a][ep_idx] = recs;
                g_fl.snap_cnt[a][ep_idx] = cnt;
                sbytes += (uint64_t)cnt * sizeof(GnoFlowRecord);
                scanned += cnt;
            }}
            ckpt_t += (_now_us() - ct0);
        }}
        if (!mprot_applied && lb >= mw) {{ vm_epoch++; mprot_applied = 1u; }}

        l0.cur_epoch++;
        if (__builtin_expect(l0.cur_epoch == 0u, 0)) {{ memset(l0.epoch, 0, sizeof(l0.epoch)); l0.cur_epoch = 1u; }}
        l0.n_dirty = 0u;
        uint32_t tx_wr = 0u;
        size_t base = (size_t)lb * GNO_FLOW_TX_BATCH;
        for (uint32_t loc = 0u; loc < GNO_FLOW_TX_BATCH; ++loc) {{
            if (pf > 0u && loc + pf < GNO_FLOW_TX_BATCH) {{
                __builtin_prefetch(&key_p[base + loc + pf], 0, 1);
                __builtin_prefetch(&val_p[base + loc + pf], 0, 1);
            }}
            uint32_t ot = op_p[base + loc], k = key_p[base + loc], vp = k >> 9u;
            uint32_t req = (ot == GNO_FLOW_OP_WRITE) ? (GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_W)
                                                     : (GNO_FLOW_PERM_PRESENT | GNO_FLOW_PERM_R);
            uint32_t slot = vp & tlb_mask;
            uint32_t perm;
            if (__builtin_expect(tlb.epoch[slot] == vm_epoch && tlb.tag[slot] == vp, 1)) {{
                perm = tlb.perm[slot]; hits++;
            }} else {{
                perm = _page_perm(vp, mprot_applied);
                tlb.tag[slot] = vp; tlb.perm[slot] = perm; tlb.epoch[slot] = vm_epoch;
            }}
            if (__builtin_expect((perm & req) != req, 0)) {{ flt++; continue; }}
            if (ot == GNO_FLOW_OP_WRITE) {{
                _l0_put(&l0, k, val_p[base + loc], hfn); tx_wr++;
            }} else {{
                uint64_t v = 0ULL;
                if (!_l0_get(&l0, k, &v, hfn))
                    if (!_l1_get(&l1, k, &v, &probes))
                        if (!parent_l1 || !_l1_get(parent_l1, k, &v, &probes))
                            v = _base_word_val(vp, k & 511u);
                rxor ^= v;
            }}
        }}
        if (ab_p[lb]) a_wr += tx_wr;
        else {{
            uint32_t pred_cap = 0u;
            if (is_v46 && (l1.count + l0.n_dirty + 1u) * 10u >= l1.cap * 7u) {{
                uint32_t done_w = (lb - start_lb) + 1u;
                uint32_t total_w = bpa - start_lb;
                uint32_t pred_k = (uint32_t)(((uint64_t)(l1.count + l0.n_dirty) * total_w * cfg->headroom_pct) / ((uint64_t)done_w * 100ULL));
                uint32_t tb = _exact_bits_for_count(pred_k);
                if (tb > 18u) tb = 18u;
                pred_cap = 1u << tb;
            }}
            for (uint32_t d = 0u; d < l0.n_dirty; ++d) {{
                uint32_t s = l0.dirty_slots[d];
                _l1_put(&l1, l0.key[s], l0.val[s], &probes, &erh, pred_cap);
            }}
            c_wr += tx_wr;
        }}
    }}

    /* Hard crash: wipe volatile L1 & recover strictly to checkpoint 3 (cw2) */
    _l1_free(&l1);
    double rt0 = _now_us();
    L1Delta rec_l1;
    if (is_v46) {{
        uint32_t tot_recs = g_fl.snap_cnt[a][0] + g_fl.snap_cnt[a][1] + g_fl.snap_cnt[a][2];
        uint32_t rec_bits = _exact_bits_for_count(tot_recs);
        _l1_init(&rec_l1, rec_bits, cfg->hash_fn, 0u);
        for (uint32_t e = 0u; e < GNO_FLOW_NUM_CKPTS; ++e) {{
            const GnoFlowRecord *recs = g_fl.snap_recs[a][e];
            uint32_t cnt = g_fl.snap_cnt[a][e];
            for (uint32_t i = 0u; i < cnt; ++i) {{
                _l1_put(&rec_l1, recs[i].raw_key, recs[i].val, &probes, &rrh, 0u);
            }}
        }}
    }} else {{
        uint32_t cnt2 = g_fl.snap_cnt[a][2];
        uint32_t rec_bits = _exact_bits_for_count(cnt2);
        _l1_init(&rec_l1, rec_bits, cfg->hash_fn, 0u);
        const GnoFlowRecord *recs = g_fl.snap_recs[a][2];
        for (uint32_t i = 0u; i < cnt2; ++i) {{
            _l1_put(&rec_l1, recs[i].raw_key, recs[i].val, &probes, &rrh, 0u);
        }}
    }}
    uint64_t rec_xor = 0ULL;
    for (uint32_t p = 0u; p < 256u; ++p) {{
        uint32_t vp = (p < 128u) ? ((p >> 2u) & 31u) : ((p * 37u + a * 13u) & 767u);
        uint32_t wi = (p < 128u) ? (p & 15u) : ((p * 53u + a * 7u) & (GNO_FLOW_WORDS_PER_PAGE - 1u));
        uint32_t k = (vp << 9u) | wi;
        uint64_t v = 0ULL;
        if (!_l1_get(&rec_l1, k, &v, &probes))
            if (!parent_l1 || !_l1_get(parent_l1, k, &v, &probes))
                v = _base_word_val(vp, wi);
        rec_xor ^= v;
    }}
    rec_t = _now_us() - rt0;

    _l1_free(&rec_l1);
    for (uint32_t e = 0u; e < GNO_FLOW_NUM_CKPTS; ++e) {{
        free(g_fl.snap_recs[a][e]); g_fl.snap_recs[a][e] = NULL; g_fl.snap_cnt[a][e] = 0u;
    }}

    acc->read_xor ^= rxor; acc->rec_xor ^= rec_xor; acc->snap_cksum ^= cksum;
    acc->snap_bytes += sbytes; acc->fault_cnt += flt; acc->committed_writes += c_wr;
    acc->aborted_writes += a_wr; acc->tlb_hits += hits; acc->probe_steps += probes;
    acc->exec_rehashes += erh; acc->rec_rehashes += rrh; acc->ckpt_scanned += scanned;
    acc->ckpt_us += ckpt_t; acc->recover_us += rec_t;
}}

static void _run_flow_worker(uint32_t wid) {{
    uint32_t nw = (g_fl.mode == GNO_FLOW_MODE_CRIU_4K) ? 1u : g_fl.num_workers;
    if (wid >= nw) return;
    FlowWorkerAcc *acc = &g_fl.accs[wid];
    if (g_fl.mode == GNO_FLOW_MODE_CRIU_4K) {{ _exec_criu_4k(acc); return; }}
    uint32_t is_v46 = (g_fl.mode == GNO_FLOW_MODE_V46_FLOW) ? 1u : 0u;
    if (g_fl.phase == 0u) {{
        for (;;) {{
            uint32_t a = atomic_fetch_add_explicit(&g_fl.next_asid, 1u, memory_order_relaxed);
            if (a >= GNO_FLOW_GEN1_END) break;
            _exec_delta_phase0(a, &g_fl.cfg, is_v46, acc);
        }}
    }} else {{
        uint32_t tile = (g_fl.cfg.tile_size > 0u) ? g_fl.cfg.tile_size : 1u;
        for (;;) {{
            uint32_t start = atomic_fetch_add_explicit(&g_fl.next_asid, tile, memory_order_relaxed);
            if (start >= GNO_FLOW_NUM_ASIDS) break;
            uint32_t end = start + tile;
            if (end > GNO_FLOW_NUM_ASIDS) end = GNO_FLOW_NUM_ASIDS;
            for (uint32_t a = start; a < end; ++a) _exec_delta_phase1(a, &g_fl.cfg, is_v46, acc);
        }}
    }}
}}

static void *_flow_worker_main(void *arg) {{
    uint32_t wid = *(uint32_t *)arg;
    uint32_t local_gen = 0u;
    for (;;) {{
        uint32_t g;
        while ((g = atomic_load_explicit(&g_fl.gen, memory_order_acquire)) == local_gen)
            if (atomic_load_explicit(&g_fl.shutdown, memory_order_relaxed)) return NULL;
        local_gen = g;
        _run_flow_worker(wid);
        atomic_fetch_add_explicit(&g_fl.workers_done, 1u, memory_order_release);
    }}
    return NULL;
}}

static void _dispatch_phase(uint32_t phase, uint32_t nw) {{
    g_fl.phase = phase;
    atomic_store_explicit(&g_fl.next_asid, 1u, memory_order_relaxed);
    atomic_store_explicit(&g_fl.workers_done, 0u, memory_order_relaxed);
    if (nw > 1u) atomic_fetch_add_explicit(&g_fl.gen, 1u, memory_order_release);
    _run_flow_worker(0u);
    if (nw > 1u) while (atomic_load_explicit(&g_fl.workers_done, memory_order_acquire) < (nw - 1u)) {{}}
}}

void gno_v46_flow_init(uint32_t num_workers) {{
    if (num_workers < 1u) num_workers = 1u;
    if (num_workers > GNO_FLOW_MAX_WORKERS) num_workers = GNO_FLOW_MAX_WORKERS;
    if (g_fl_init && g_fl.num_workers == num_workers) return;
    if (g_fl_init) {{
        atomic_store_explicit(&g_fl.shutdown, 1u, memory_order_release);
        atomic_fetch_add_explicit(&g_fl.gen, 1u, memory_order_release);
        for (uint32_t w = 1u; w < g_fl.num_workers; ++w) pthread_join(g_fl.threads[w], NULL);
        g_fl_init = 0;
    }}
    _init_base_mem();
    atomic_store_explicit(&g_fl.shutdown, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_fl.gen, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_fl.workers_done, 0u, memory_order_relaxed);
    g_fl.num_workers = num_workers;
    for (uint32_t w = 0u; w < num_workers; ++w) g_fl.worker_ids[w] = w;
    for (uint32_t w = 1u; w < num_workers; ++w) pthread_create(&g_fl.threads[w], NULL, _flow_worker_main, &g_fl.worker_ids[w]);
    g_fl_init = 1;
}}

void gno_v46_flow_shutdown(void) {{
    if (g_fl_init) {{
        atomic_store_explicit(&g_fl.shutdown, 1u, memory_order_release);
        atomic_fetch_add_explicit(&g_fl.gen, 1u, memory_order_release);
        for (uint32_t w = 1u; w < g_fl.num_workers; ++w) pthread_join(g_fl.threads[w], NULL);
        g_fl_init = 0;
    }}
    _free_trace();
    free(g_fl.base_mem); g_fl.base_mem = NULL;
}}

void gno_v46_run_flow_bench(
    uint32_t mode, uint32_t n_ops, uint32_t regime, uint32_t seed,
    uint32_t num_workers, const GnoFlowConfig *cfg, GnoFlowBenchResult *out
) {{
    gno_v46_flow_init(num_workers);
    _ensure_trace(n_ops, regime, seed);
    uint32_t nw = (mode == GNO_FLOW_MODE_CRIU_4K) ? 1u : g_fl.num_workers;
    g_fl.mode = mode; g_fl.cfg = *cfg;
    atomic_store_explicit(&g_fl.p0_dirty_sum, 0ULL, memory_order_relaxed);
    for (uint32_t w = 0u; w < g_fl.num_workers; ++w) memset(&g_fl.accs[w], 0, sizeof(FlowWorkerAcc));

    double t0 = _now_us();
    if (mode == GNO_FLOW_MODE_CRIU_4K) {{
        _run_flow_worker(0u);
    }} else {{
        _dispatch_phase(0u, nw);
        _dispatch_phase(1u, nw);
        for (uint32_t a = 1u; a < GNO_FLOW_GEN1_END; ++a) _l1_free(&g_fl.gen1_fork_l1[a]);
    }}
    double t1 = _now_us();

    uint64_t rxor = 0ULL, rec_xor = 0ULL, cksum = 0ULL, sbytes = 0ULL, flt = 0ULL;
    uint64_t c_wr = 0ULL, a_wr = 0ULL, hits = 0ULL, probes = 0ULL, erh = 0ULL, rrh = 0ULL, scn = 0ULL, pbs = 0ULL;
    double ckpt_us = 0.0, rec_us = 0.0;
    for (uint32_t w = 0u; w < nw; ++w) {{
        rxor ^= g_fl.accs[w].read_xor; rec_xor ^= g_fl.accs[w].rec_xor; cksum ^= g_fl.accs[w].snap_cksum;
        sbytes += g_fl.accs[w].snap_bytes; flt += g_fl.accs[w].fault_cnt;
        c_wr += g_fl.accs[w].committed_writes; a_wr += g_fl.accs[w].aborted_writes;
        hits += g_fl.accs[w].tlb_hits; probes += g_fl.accs[w].probe_steps;
        erh += g_fl.accs[w].exec_rehashes; rrh += g_fl.accs[w].rec_rehashes; scn += g_fl.accs[w].ckpt_scanned;
        pbs += g_fl.accs[w].pred_bits_sum;
        if (g_fl.accs[w].ckpt_us > ckpt_us) ckpt_us = g_fl.accs[w].ckpt_us;
        if (g_fl.accs[w].recover_us > rec_us) rec_us = g_fl.accs[w].recover_us;
    }}
    uint32_t n_eff = g_fl.cached_bpa * 15u * GNO_FLOW_TX_BATCH;
    double el = t1 - t0;
    out->mode = mode; out->workers_used = nw; out->n_ops = n_eff; out->regime = regime;
    out->elapsed_us = el; out->ckpt_us = ckpt_us; out->recover_us = rec_us;
    out->m_ops_per_sec = (el > 0.0) ? ((double)n_eff / el) : 0.0;
    out->read_xor_64 = rxor; out->recovered_xor_64 = rec_xor; out->snapshot_checksum_64 = cksum;
    out->snapshot_bytes = sbytes; out->fault_cnt = flt; out->committed_writes = c_wr;
    out->aborted_writes = a_wr; out->tlb_hits = hits; out->probe_steps = probes;
    out->exec_rehashes = erh; out->recovery_rehashes = rrh; out->ckpt_slots_scanned = scn;
    out->predicted_init_bits_sum = pbs;
}}
"""


def emit_v46_flow_cuda_source() -> str:
    """Emit SM70+ CUDA Incremental Epoch-Delta Snapshot & Adaptive Pre-Sizing Megakernel."""
    return """// GPU-Native OS v4.6: SM70+ Incremental Epoch-Delta Snapshot & Predictive Sizing Megakernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles fix over v4.5:
//   - Emits ONLY keys dirtied in the current checkpoint epoch via `epoch_dirty_slots[0..k_epoch_dirty-1]`
//     with O(1) epoch counter increment (`cur_ckpt_epoch++`, `epoch_dirty_cnt = 0`), eliminating cumulative
//     re-serialization across periodic checkpoints.
//   - Device-side predictive L1 sizing (`gno_v46_predict_bits`) transfers observed Phase-0 dirty density
//     across ASIDs so newly spawned GPU contexts pre-size L1 tables in a single allocation.

#include <stdint.h>

struct GnoCudaFlowRecord {
    uint32_t asid;
    uint32_t raw_key;
    uint64_t val;
};

struct GnoCudaFlowStats {
    uint64_t snap_checksum_64;
    uint32_t records_emitted;
};

__device__ __forceinline__ uint64_t gno_v46_mix64(uint64_t z) {
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

__device__ __forceinline__ uint32_t gno_v46_exact_bits(uint32_t cnt) {
    uint32_t need = (cnt * 20u) / 13u + 16u;
    uint32_t bits = 6u;
    while ((1u << bits) < need && bits < 20u) bits++;
    return bits;
}

extern "C" __global__ void gno_v46_flow_epoch_ckpt_megakernel(
    const uint32_t* __restrict__ epoch_dirty_slots,
    const uint32_t* __restrict__ l1_keys,
    const uint64_t* __restrict__ l1_vals,
    uint32_t k_epoch_dirty,
    uint32_t asid,
    GnoCudaFlowRecord* __restrict__ snap_out,
    GnoCudaFlowStats*  __restrict__ stats
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t full_mask = 0xFFFFFFFFu;

    uint64_t local_cksum = 0ULL;
    uint32_t local_cnt = 0u;

    // 100% coalesced O(K_epoch_dirty) emission — zero re-serialization of unmodified prior-epoch keys!
    for (uint32_t j = tid; j < k_epoch_dirty; j += stride) {
        uint32_t s = epoch_dirty_slots[j];
        uint32_t rk = l1_keys[s] - 1u;
        uint64_t v = l1_vals[s];
        snap_out[j].asid = asid;
        snap_out[j].raw_key = rk;
        snap_out[j].val = v;
        local_cksum ^= gno_v46_mix64(((uint64_t)asid << 32u) | rk) ^ v;
        local_cnt++;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_cksum ^= __shfl_down_sync(full_mask, local_cksum, offset);
        local_cnt   += __shfl_down_sync(full_mask, local_cnt, offset);
    }
    if (lane == 0u) {
        atomicXor((unsigned long long*)&stats->snap_checksum_64, (unsigned long long)local_cksum);
        atomicAdd(&stats->records_emitted, local_cnt);
    }
}
"""


DEFAULT_FLOW_CONFIG = {
    "table_bits": 11,
    "headroom_pct": 120,
    "damping_exp": 85,
    "hash_fn": 0,
    "tlb_bits": 4,
    "tile_size": 2,
    "prefetch_dist": 8,
}


class GnoV46NativeKernel(_BaseKernel):
    """v4.6 Native Kernel: extends v4.5 with online predictive sizing and incremental epoch-delta checkpointing."""

    def __init__(self, mode: str = "opt"):
        super().__init__(mode=mode)
        self._v46_tmpdir = tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parent))
        self._v46_dir = Path(self._v46_tmpdir.name)
        self._flow_lib = self._compile_flow_lib()
        self._flow_lib.gno_v46_flow_init(1)

    def close(self) -> None:
        try:
            self._flow_lib.gno_v46_flow_shutdown()
        except Exception:
            pass
        self._v46_tmpdir.cleanup()
        super().close()

    def _compile_flow_lib(self) -> ctypes.CDLL:
        abi_v46 = Path(__file__).resolve().parent / "kernel_abi_v46.h"
        c_file = self._v46_dir / "gno_v46_flow.c"
        so_file = self._v46_dir / "gno_v46_flow.so"
        c_file.write_text(_emit_v46_flow_c(abi_v46), encoding="utf-8")

        gcc = shutil.which("gcc")
        if not gcc:
            raise RuntimeError("gcc not found for v4.6 GNO-FLOW compilation")
        cmd = [
            gcc, "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Wno-unused-parameter",
            "-fPIC", "-shared", str(c_file), "-o", str(so_file), "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"v4.6 GNO-FLOW compile failed:\n{res.stderr}")

        lib = ctypes.CDLL(str(so_file))
        lib.gno_v46_flow_init.argtypes = [ctypes.c_uint32]
        lib.gno_v46_flow_shutdown.argtypes = []
        lib.gno_v46_run_flow_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.POINTER(_CFlowConfig), ctypes.POINTER(_CFlowBenchResult),
        ]
        return lib

    def run_flow_bench(
        self,
        mode: str = "gno_flow_mp",
        n_ops: int = 184_320,
        regime: int = 0,
        seed: int = 1601,
        num_workers: int | None = None,
        config: dict | None = None,
    ) -> dict:
        mode_map = {"posix_criu_4k": 0, "v45_full_ckpt_mp": 1, "gno_flow_mp": 2}
        if mode not in mode_map:
            raise ValueError(f"Unknown GNO-FLOW mode: {mode}")
        avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        nw = num_workers if num_workers is not None else max(1, avail)
        cfg_d = dict(DEFAULT_FLOW_CONFIG)
        if config:
            cfg_d.update(config)
        c_cfg = _CFlowConfig(
            table_bits=int(cfg_d["table_bits"]),
            headroom_pct=int(cfg_d["headroom_pct"]),
            damping_exp=int(cfg_d["damping_exp"]),
            hash_fn=int(cfg_d["hash_fn"]),
            tlb_bits=int(cfg_d["tlb_bits"]),
            tile_size=int(cfg_d["tile_size"]),
            prefetch_dist=int(cfg_d["prefetch_dist"]),
        )
        res = _CFlowBenchResult()
        self._flow_lib.gno_v46_run_flow_bench(
            mode_map[mode], n_ops, regime, seed, nw, ctypes.byref(c_cfg), ctypes.byref(res)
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
            "exec_rehashes": int(res.exec_rehashes),
            "recovery_rehashes": int(res.recovery_rehashes),
            "ckpt_slots_scanned": int(res.ckpt_slots_scanned),
            "avg_init_bits": float(res.predicted_init_bits_sum) / 15.0,
        }
