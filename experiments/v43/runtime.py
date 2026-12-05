"""GPU-Native OS v4.3 Runtime: Trap-Free Copy-on-Write & Speculative Transactional Delta Overlay (`GNO-COW`).
  - Compares 3 Copy-on-Write + Transactional Rollback engines on exact 64-bit semantics:
      * `posix_cow_copy4k`      : Traditional 4 KiB page-copy CoW + 4 KiB undo-copy rollback (1T)
      * `flat_delta_scalar`     : GNO-COW sparse epoch-tagged delta overlay + O(1) abort (1T)
      * `warp_coalesced_cow_mp` : GNO-COW warp-coalesced + auto-tuned parameterized MP (2T)
  - Independent pure-Python scalar oracle (`eval_cow_python_oracle`).
  - Parameterized C11 architectural knobs (`table_bits`, `hash_fn`, `coalesce_width`,
    `tile_size`, `prefetch_dist`) for 3-way automated search (`random` vs `evolution` vs `ucb_surrogate`).
  - SM70+ CUDA `__match_any_sync` Warp-Coalesced CoW Megakernel (`gno_v43_cow_megakernel.cu`).
"""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

try:
    from experiments.v42.runtime import GnoV42NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:  # Standalone fallback when tested outside full repo tree
        def __init__(self, mode: str = "opt"):
            self.mode = mode
        def close(self) -> None:
            pass


NUM_ASIDS = 16
NUM_PAGES = 1024
WORDS_PER_PAGE = 512
TX_BATCH = 64
OP_WRITE = 0
OP_READ = 1


class _CCowConfig(ctypes.Structure):
    _fields_ = [
        ("table_bits", ctypes.c_uint32),
        ("hash_fn", ctypes.c_uint32),
        ("coalesce_width", ctypes.c_uint32),
        ("tile_size", ctypes.c_uint32),
        ("prefetch_dist", ctypes.c_uint32),
    ]


class _CCowBenchResult(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("regime", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("read_xor_64", ctypes.c_uint64),
        ("final_state_xor_64", ctypes.c_uint64),
        ("committed_writes", ctypes.c_uint64),
        ("aborted_writes", ctypes.c_uint64),
        ("bytes_copied", ctypes.c_uint64),
        ("global_atomics", ctypes.c_uint64),
        ("coalesced_writes", ctypes.c_uint64),
        ("probe_steps", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
    ]


def _base_word_val(vpage: int, word_idx: int) -> int:
    hi = ((vpage * 1315423911 + word_idx * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF)
    lo = ((vpage ^ ((word_idx * 17) & 0xFFFFFFFF) ^ 0xA5A55A5A) & 0xFFFFFFFF)
    return ((hi << 32) | lo) & 0xFFFFFFFFFFFFFFFF


def _gen_op_params(batch_idx: int, local_op: int, regime: int, seed: int) -> tuple[int, int, int, int]:
    """Deterministic operation generator matching C11 trace generation bit-for-bit."""
    g_idx = batch_idx * TX_BATCH + local_op
    x = ((g_idx * 2654435761 + seed * 2246822519 + regime * 3266489917 + 0x9E3779B9) & 0xFFFFFFFF)
    x ^= (x >> 16)
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= (x >> 13)

    if regime == 0:  # train_mixed: 60% hot bursts, 40% sparse, ~75% write (bursts before reads)
        op_type = OP_READ if (local_op >= 48) else OP_WRITE
        if (x % 10) < 6:
            vpage = (x >> 4) & 15
            word_idx = (x >> 8) & 7
        else:
            vpage = (x >> 4) & (NUM_PAGES - 1)
            word_idx = (x >> 14) & (WORDS_PER_PAGE - 1)
    elif regime == 1:  # sparse_fork_storm: 90% wide sparse pages, 70% write
        op_type = OP_READ if ((local_op % 10) >= 7) else OP_WRITE
        if (x % 10) < 1:
            vpage = (x >> 4) & 15
            word_idx = (x >> 8) & 15
        else:
            vpage = (x >> 4) & (NUM_PAGES - 1)
            word_idx = (x >> 14) & (WORDS_PER_PAGE - 1)
    else:  # regime == 2: hot_warp_tx_abort: 85% hot-key bursts, 75% write
        op_type = OP_READ if (local_op >= 48) else OP_WRITE
        if (x % 20) < 17:
            vpage = (x >> 4) & 7
            word_idx = (x >> 7) & 3
        else:
            vpage = (x >> 4) & (NUM_PAGES - 1)
            word_idx = (x >> 14) & (WORDS_PER_PAGE - 1)

    w_hi = ((x ^ (g_idx * 0x27D4EB2D)) & 0xFFFFFFFF)
    w_lo = (((x * 0x165667B1) + batch_idx) & 0xFFFFFFFF)
    write_val = ((w_hi << 32) | w_lo) & 0xFFFFFFFFFFFFFFFF
    return op_type, vpage, word_idx, write_val


def _batch_aborts(batch_idx: int, regime: int, seed: int) -> bool:
    h = ((batch_idx * 2246822519 + seed * 3266489917 + regime * 668265263) & 0xFFFFFFFF)
    h ^= (h >> 15)
    if regime == 0:
        return (h & 3) == 0        # 25.0% abort rate
    if regime == 1:
        return (h & 7) == 0        # 12.5% abort rate
    return (h & 7) < 3             # 37.5% abort rate


def eval_cow_python_oracle(n_ops: int = 8192, regime: int = 0, seed: int = 1301) -> dict:
    """Independent pure-Python scalar oracle for exact 64-bit CoW fork & transactional semantics."""
    n_batches = n_ops // TX_BATCH
    n_eff = n_batches * TX_BATCH

    # Per-ASID committed sparse map: asid -> {(vpage, word_idx): uint64}
    committed: list[dict[tuple[int, int], int]] = [{} for _ in range(NUM_ASIDS)]
    read_xor = 0
    committed_writes = 0
    aborted_writes = 0

    for b in range(n_batches):
        asid = 1 + (b % (NUM_ASIDS - 1))
        tx_buf: dict[tuple[int, int], int] = {}
        tx_write_ops = 0

        for loc in range(TX_BATCH):
            op_type, vp, wi, wval = _gen_op_params(b, loc, regime, seed)
            key = (vp, wi)
            if op_type == OP_WRITE:
                tx_buf[key] = wval
                tx_write_ops += 1
            else:
                if key in tx_buf:
                    val = tx_buf[key]
                elif key in committed[asid]:
                    val = committed[asid][key]
                else:
                    val = _base_word_val(vp, wi)
                read_xor ^= val

        if _batch_aborts(b, regime, seed):
            aborted_writes += tx_write_ops
        else:
            committed[asid].update(tx_buf)
            committed_writes += tx_write_ops

    # Deterministic final state probe across all 15 child ASIDs (256 probes/ASID)
    final_xor = 0
    for asid in range(1, NUM_ASIDS):
        for p in range(256):
            if p < 128:
                vp = (p >> 3) & 15
                wi = p & 7
            else:
                vp = ((p * 37 + asid * 13) & (NUM_PAGES - 1))
                wi = ((p * 53 + asid * 7) & (WORDS_PER_PAGE - 1))
            key = (vp, wi)
            val = committed[asid].get(key, _base_word_val(vp, wi))
            final_xor ^= val

    return {
        "n_ops": n_eff,
        "regime": regime,
        "seed": seed,
        "read_xor_64": read_xor & 0xFFFFFFFFFFFFFFFF,
        "final_state_xor_64": final_xor & 0xFFFFFFFFFFFFFFFF,
        "committed_writes": committed_writes,
        "aborted_writes": aborted_writes,
    }


def _emit_v43_cow_c(abi_v43_path: Path) -> str:
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_v43_path}"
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

static inline uint64_t _base_word_val(uint32_t vp, uint32_t wi) {{
    uint32_t hi = vp * 1315423911u + wi * 2654435761u + 0x9E3779B9u;
    uint32_t lo = vp ^ (wi * 17u) ^ 0xA5A55A5Au;
    return ((uint64_t)hi << 32u) | (uint64_t)lo;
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

/* L0 per-transaction epoch-tagged table (128 slots = 2 KB, L1d-resident) */
#define L0_CAP 128u
#define L0_MASK (L0_CAP - 1u)

typedef struct {{
    uint32_t key[L0_CAP];   /* (vpage << 9) | word_idx */
    uint32_t epoch[L0_CAP];
    uint64_t val[L0_CAP];
    uint32_t dirty_slots[GNO_COW_TX_BATCH];
    uint32_t n_dirty;
    uint32_t cur_epoch;
}} L0TxDelta;

typedef struct {{
    uint32_t *keys;         /* 0 = empty, else ((vpage << 9) | word_idx) + 1 */
    uint64_t *vals;
    uint32_t cap;
    uint32_t mask;
    uint32_t count;
    uint32_t hash_fn;
}} L1CommittedDelta;

static void _l1_init(L1CommittedDelta *t, uint32_t bits, uint32_t hash_fn) {{
    uint32_t cap = 1u << bits;
    t->keys = (uint32_t *)calloc(cap, sizeof(uint32_t));
    t->vals = (uint64_t *)malloc((size_t)cap * sizeof(uint64_t));
    t->cap = cap;
    t->mask = cap - 1u;
    t->count = 0u;
    t->hash_fn = hash_fn;
}}

static void _l1_free(L1CommittedDelta *t) {{
    free(t->keys);
    free(t->vals);
    t->keys = NULL;
    t->vals = NULL;
    t->cap = 0u;
    t->count = 0u;
}}

static void _l1_grow(L1CommittedDelta *t) {{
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

static inline void _l1_put(L1CommittedDelta *t, uint32_t raw_key, uint64_t val, uint64_t *probes) {{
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

static inline int _l1_get(const L1CommittedDelta *t, uint32_t raw_key, uint64_t *out, uint64_t *probes) {{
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

static inline void _l0_put(L0TxDelta *l0, uint32_t raw_key, uint64_t val, uint32_t hash_fn) {{
    uint32_t ep = l0->cur_epoch;
    uint32_t slot = _hash_key(raw_key, hash_fn, L0_MASK);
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

static inline int _l0_get(const L0TxDelta *l0, uint32_t raw_key, uint64_t *out, uint32_t hash_fn) {{
    uint32_t ep = l0->cur_epoch;
    uint32_t slot = _hash_key(raw_key, hash_fn, L0_MASK);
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
    uint64_t final_xor;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t bytes_copied;
    uint64_t global_atomics;
    uint64_t coalesced_writes;
    uint64_t probe_steps;
    uint64_t cow_faults;
    uint64_t _pad[7]; /* 128B cache-line isolation */
}} CowWorkerAcc;

typedef struct {{
    uint32_t num_workers;
    _Atomic uint32_t gen;
    _Atomic uint32_t shutdown;
    _Atomic uint32_t workers_done;
    _Atomic uint32_t next_asid;

    /* Immutable parent image (4 MiB = 1,024 x 4 KiB) */
    uint64_t *parent_mem;

    /* Pre-generated SoA trace partitioned per child ASID (1..15) for cache locality */
    uint32_t cached_n_ops;
    uint32_t cached_regime;
    uint32_t cached_seed;

    uint32_t asid_batch_cnt[GNO_COW_NUM_ASIDS];
    uint32_t *asid_op_type[GNO_COW_NUM_ASIDS];
    uint32_t *asid_key[GNO_COW_NUM_ASIDS];
    uint64_t *asid_wval[GNO_COW_NUM_ASIDS];
    uint8_t  *asid_abort[GNO_COW_NUM_ASIDS];

    /* Runtime job parameters */
    uint32_t mode;
    uint32_t n_ops;
    uint32_t regime;
    GnoCowConfig cfg;

    CowWorkerAcc accs[GNO_COW_MAX_WORKERS];
    pthread_t threads[GNO_COW_MAX_WORKERS];
    uint32_t worker_ids[GNO_COW_MAX_WORKERS];

    /* Interactive live state for cow_test */
    L0TxDelta live_l0[GNO_COW_NUM_ASIDS];
    L1CommittedDelta live_l1[GNO_COW_NUM_ASIDS];
    int live_ready;
}} GnoCowPool;

static GnoCowPool g_cow;
static int g_cow_initialized = 0;

static void _init_parent_mem(void) {{
    if (g_cow.parent_mem) return;
    size_t n_words = (size_t)GNO_COW_NUM_PAGES * GNO_COW_WORDS_PER_PAGE;
    g_cow.parent_mem = (uint64_t *)aligned_alloc(64u, n_words * sizeof(uint64_t));
    for (uint32_t vp = 0u; vp < GNO_COW_NUM_PAGES; ++vp) {{
        for (uint32_t wi = 0u; wi < GNO_COW_WORDS_PER_PAGE; ++wi) {{
            g_cow.parent_mem[(size_t)vp * GNO_COW_WORDS_PER_PAGE + wi] = _base_word_val(vp, wi);
        }}
    }}
}}

static void _free_trace(void) {{
    for (uint32_t a = 0u; a < GNO_COW_NUM_ASIDS; ++a) {{
        free(g_cow.asid_op_type[a]); g_cow.asid_op_type[a] = NULL;
        free(g_cow.asid_key[a]);     g_cow.asid_key[a] = NULL;
        free(g_cow.asid_wval[a]);    g_cow.asid_wval[a] = NULL;
        free(g_cow.asid_abort[a]);   g_cow.asid_abort[a] = NULL;
        g_cow.asid_batch_cnt[a] = 0u;
    }}
    g_cow.cached_n_ops = 0u;
}}

static void _ensure_trace(uint32_t n_ops, uint32_t regime, uint32_t seed) {{
    uint32_t n_batches = n_ops / GNO_COW_TX_BATCH;
    uint32_t n_eff = n_batches * GNO_COW_TX_BATCH;
    if (g_cow.cached_n_ops == n_eff && g_cow.cached_regime == regime && g_cow.cached_seed == seed) {{
        return;
    }}
    _free_trace();

    uint32_t counts[GNO_COW_NUM_ASIDS];
    memset(counts, 0, sizeof(counts));
    for (uint32_t b = 0u; b < n_batches; ++b) {{
        uint32_t a = 1u + (b % (GNO_COW_NUM_ASIDS - 1u));
        counts[a]++;
    }}
    for (uint32_t a = 1u; a < GNO_COW_NUM_ASIDS; ++a) {{
        uint32_t bc = counts[a];
        g_cow.asid_batch_cnt[a] = bc;
        size_t n_a_ops = (size_t)bc * GNO_COW_TX_BATCH;
        if (n_a_ops == 0u) continue;
        g_cow.asid_op_type[a] = (uint32_t *)malloc(n_a_ops * sizeof(uint32_t));
        g_cow.asid_key[a]     = (uint32_t *)malloc(n_a_ops * sizeof(uint32_t));
        g_cow.asid_wval[a]    = (uint64_t *)malloc(n_a_ops * sizeof(uint64_t));
        g_cow.asid_abort[a]   = (uint8_t  *)malloc(bc * sizeof(uint8_t));
    }}

    uint32_t cur_b[GNO_COW_NUM_ASIDS];
    memset(cur_b, 0, sizeof(cur_b));
    for (uint32_t b = 0u; b < n_batches; ++b) {{
        uint32_t a = 1u + (b % (GNO_COW_NUM_ASIDS - 1u));
        uint32_t lb = cur_b[a]++;
        uint32_t hb = b * 2246822519u + seed * 3266489917u + regime * 668265263u;
        hb ^= (hb >> 15u);
        uint8_t ab = 0u;
        if (regime == 0u) ab = ((hb & 3u) == 0u);
        else if (regime == 1u) ab = ((hb & 7u) == 0u);
        else ab = ((hb & 7u) < 3u);
        g_cow.asid_abort[a][lb] = ab;

        size_t base_off = (size_t)lb * GNO_COW_TX_BATCH;
        for (uint32_t loc = 0u; loc < GNO_COW_TX_BATCH; ++loc) {{
            uint32_t g_idx = b * GNO_COW_TX_BATCH + loc;
            uint32_t x = g_idx * 2654435761u + seed * 2246822519u + regime * 3266489917u + 0x9E3779B9u;
            x ^= (x >> 16u);
            x *= 0x85EBCA6Bu;
            x ^= (x >> 13u);

            uint32_t op_type, vp, wi;
            if (regime == 0u) {{
                op_type = (loc >= 48u) ? GNO_COW_OP_READ : GNO_COW_OP_WRITE;
                if ((x % 10u) < 6u) {{
                    vp = (x >> 4u) & 15u;
                    wi = (x >> 8u) & 7u;
                }} else {{
                    vp = (x >> 4u) & (GNO_COW_NUM_PAGES - 1u);
                    wi = (x >> 14u) & (GNO_COW_WORDS_PER_PAGE - 1u);
                }}
            }} else if (regime == 1u) {{
                op_type = ((loc % 10u) >= 7u) ? GNO_COW_OP_READ : GNO_COW_OP_WRITE;
                if ((x % 10u) < 1u) {{
                    vp = (x >> 4u) & 15u;
                    wi = (x >> 8u) & 15u;
                }} else {{
                    vp = (x >> 4u) & (GNO_COW_NUM_PAGES - 1u);
                    wi = (x >> 14u) & (GNO_COW_WORDS_PER_PAGE - 1u);
                }}
            }} else {{
                op_type = (loc >= 48u) ? GNO_COW_OP_READ : GNO_COW_OP_WRITE;
                if ((x % 20u) < 17u) {{
                    vp = (x >> 4u) & 7u;
                    wi = (x >> 7u) & 3u;
                }} else {{
                    vp = (x >> 4u) & (GNO_COW_NUM_PAGES - 1u);
                    wi = (x >> 14u) & (GNO_COW_WORDS_PER_PAGE - 1u);
                }}
            }}
            uint32_t w_hi = x ^ (g_idx * 0x27D4EB2Du);
            uint32_t w_lo = (x * 0x165667B1u) + b;
            g_cow.asid_op_type[a][base_off + loc] = op_type;
            g_cow.asid_key[a][base_off + loc] = (vp << 9u) | wi;
            g_cow.asid_wval[a][base_off + loc] = ((uint64_t)w_hi << 32u) | (uint64_t)w_lo;
        }}
    }}
    g_cow.cached_n_ops = n_eff;
    g_cow.cached_regime = regime;
    g_cow.cached_seed = seed;
}}

/* Mode 0: POSIX 4 KiB CoW Copy-on-Write + 4 KiB Undo-Copy Rollback (1T) */
static void _exec_posix_4k_asid(uint32_t a, CowWorkerAcc *acc) {{
    uint32_t bc = g_cow.asid_batch_cnt[a];
    if (bc == 0u) return;

    uint64_t **pages = (uint64_t **)calloc(GNO_COW_NUM_PAGES, sizeof(uint64_t *));
    uint64_t *undo_buf = (uint64_t *)malloc((size_t)GNO_COW_TX_BATCH * GNO_COW_WORDS_PER_PAGE * sizeof(uint64_t));
    uint32_t undo_pages[GNO_COW_TX_BATCH];
    uint32_t page_tx_mark[GNO_COW_NUM_PAGES];
    memset(page_tx_mark, 0, sizeof(page_tx_mark));

    const uint32_t *op_p = g_cow.asid_op_type[a];
    const uint32_t *key_p = g_cow.asid_key[a];
    const uint64_t *val_p = g_cow.asid_wval[a];
    const uint8_t  *ab_p = g_cow.asid_abort[a];

    uint64_t rxor = 0ULL, c_wr = 0ULL, a_wr = 0ULL, bcop = 0ULL, atoms = 0ULL, faults = 0ULL;

    for (uint32_t lb = 0u; lb < bc; ++lb) {{
        uint32_t tx_id = lb + 1u;
        uint32_t n_undo = 0u;
        uint32_t tx_wr = 0u;
        size_t base = (size_t)lb * GNO_COW_TX_BATCH;

        for (uint32_t loc = 0u; loc < GNO_COW_TX_BATCH; ++loc) {{
            uint32_t k = key_p[base + loc];
            uint32_t vp = k >> 9u;
            uint32_t wi = k & 511u;
            if (op_p[base + loc] == GNO_COW_OP_WRITE) {{
                if (!pages[vp]) {{
                    /* POSIX CoW fault: allocate + memcpy 4,096 B from parent */
                    pages[vp] = (uint64_t *)malloc(GNO_COW_PAGE_BYTES);
                    memcpy(pages[vp], &g_cow.parent_mem[(size_t)vp * GNO_COW_WORDS_PER_PAGE], GNO_COW_PAGE_BYTES);
                    bcop += GNO_COW_PAGE_BYTES;
                    faults++;
                }}
                if (page_tx_mark[vp] != tx_id) {{
                    /* Save 4 KiB undo snapshot before mutating page in tx */
                    page_tx_mark[vp] = tx_id;
                    memcpy(&undo_buf[(size_t)n_undo * GNO_COW_WORDS_PER_PAGE], pages[vp], GNO_COW_PAGE_BYTES);
                    undo_pages[n_undo++] = vp;
                    bcop += GNO_COW_PAGE_BYTES;
                }}
                pages[vp][wi] = val_p[base + loc];
                tx_wr++;
                atoms++;
            }} else {{
                uint64_t v = pages[vp] ? pages[vp][wi] : g_cow.parent_mem[(size_t)vp * GNO_COW_WORDS_PER_PAGE + wi];
                rxor ^= v;
            }}
        }}

        if (ab_p[lb]) {{
            /* Restore all 4 KiB undo snapshots on abort */
            for (uint32_t u = 0u; u < n_undo; ++u) {{
                uint32_t vp = undo_pages[u];
                memcpy(pages[vp], &undo_buf[(size_t)u * GNO_COW_WORDS_PER_PAGE], GNO_COW_PAGE_BYTES);
                bcop += GNO_COW_PAGE_BYTES;
            }}
            a_wr += tx_wr;
        }} else {{
            c_wr += tx_wr;
        }}
    }}

    uint64_t fxor = 0ULL;
    for (uint32_t p = 0u; p < 256u; ++p) {{
        uint32_t vp = (p < 128u) ? ((p >> 3u) & 15u) : ((p * 37u + a * 13u) & (GNO_COW_NUM_PAGES - 1u));
        uint32_t wi = (p < 128u) ? (p & 7u) : ((p * 53u + a * 7u) & (GNO_COW_WORDS_PER_PAGE - 1u));
        uint64_t v = pages[vp] ? pages[vp][wi] : g_cow.parent_mem[(size_t)vp * GNO_COW_WORDS_PER_PAGE + wi];
        fxor ^= v;
    }}

    for (uint32_t vp = 0u; vp < GNO_COW_NUM_PAGES; ++vp) free(pages[vp]);
    free(pages);
    free(undo_buf);

    acc->read_xor ^= rxor;
    acc->final_xor ^= fxor;
    acc->committed_writes += c_wr;
    acc->aborted_writes += a_wr;
    acc->bytes_copied += bcop;
    acc->global_atomics += atoms;
    acc->cow_faults += faults;
}}

/* Mode 1 (1T uncoalesced) & Mode 2 (MP warp-coalesced + auto-tuned) GNO-COW */
static void _exec_gno_cow_asid(uint32_t a, const GnoCowConfig *cfg, uint32_t use_coalesce, CowWorkerAcc *acc) {{
    uint32_t bc = g_cow.asid_batch_cnt[a];
    if (bc == 0u) return;

    L0TxDelta l0;
    memset(&l0, 0, sizeof(l0));
    l0.cur_epoch = 1u;

    L1CommittedDelta l1;
    _l1_init(&l1, cfg->table_bits, cfg->hash_fn);

    const uint32_t * __restrict__ op_p = g_cow.asid_op_type[a];
    const uint32_t * __restrict__ key_p = g_cow.asid_key[a];
    const uint64_t * __restrict__ val_p = g_cow.asid_wval[a];
    const uint8_t  * __restrict__ ab_p = g_cow.asid_abort[a];
    const uint32_t hfn = cfg->hash_fn;
    const uint32_t cw = (use_coalesce && cfg->coalesce_width > 1u) ? cfg->coalesce_width : 1u;
    const uint32_t pf = cfg->prefetch_dist;

    uint64_t rxor = 0ULL, c_wr = 0ULL, a_wr = 0ULL, bcop = 0ULL, atoms = 0ULL, coal = 0ULL, probes = 0ULL;

    for (uint32_t lb = 0u; lb < bc; ++lb) {{
        l0.cur_epoch++;
        if (__builtin_expect(l0.cur_epoch == 0u, 0)) {{
            memset(l0.epoch, 0, sizeof(l0.epoch));
            l0.cur_epoch = 1u;
        }}
        l0.n_dirty = 0u;
        uint32_t tx_wr = 0u;
        size_t base = (size_t)lb * GNO_COW_TX_BATCH;

        uint32_t loc = 0u;
        while (loc < GNO_COW_TX_BATCH) {{
            if (pf > 0u && loc + pf < GNO_COW_TX_BATCH) {{
                __builtin_prefetch(&key_p[base + loc + pf], 0, 1);
                __builtin_prefetch(&val_p[base + loc + pf], 0, 1);
            }}
            if (op_p[base + loc] == GNO_COW_OP_WRITE) {{
                if (cw > 1u) {{
                    /* Warp-coalesced write burst: elect last writer per key within <= cw lanes */
                    uint32_t end_w = loc + cw;
                    if (end_w > GNO_COW_TX_BATCH) end_w = GNO_COW_TX_BATCH;
                    uint32_t run_end = loc;
                    while (run_end < end_w && op_p[base + run_end] == GNO_COW_OP_WRITE) {{
                        run_end++;
                    }}
                    uint32_t len = run_end - loc;
                    tx_wr += len;
                    if (len == 1u) {{
                        _l0_put(&l0, key_p[base + loc], val_p[base + loc], hfn);
                        atoms++;
                    }} else {{
                        /* Exact last-writer-wins deduplication across warp lanes */
                        for (uint32_t j = 0u; j < len; ++j) {{
                            uint32_t kj = key_p[base + loc + j];
                            int shadowed = 0;
                            for (uint32_t r = j + 1u; r < len; ++r) {{
                                if (key_p[base + loc + r] == kj) {{
                                    shadowed = 1;
                                    break;
                                }}
                            }}
                            if (!shadowed) {{
                                _l0_put(&l0, kj, val_p[base + loc + j], hfn);
                                atoms++;
                            }} else {{
                                coal++;
                            }}
                        }}
                    }}
                    loc = run_end;
                }} else {{
                    _l0_put(&l0, key_p[base + loc], val_p[base + loc], hfn);
                    tx_wr++;
                    atoms++;
                    loc++;
                }}
            }} else {{
                uint32_t k = key_p[base + loc];
                uint64_t v = 0ULL;
                if (!_l0_get(&l0, k, &v, hfn)) {{
                    if (!_l1_get(&l1, k, &v, &probes)) {{
                        v = _base_word_val(k >> 9u, k & 511u);
                    }}
                }}
                rxor ^= v;
                loc++;
            }}
        }}

        if (ab_p[lb]) {{
            /* O(1) Speculative Abort: zero bytes copied, zero undo replay! */
            a_wr += tx_wr;
        }} else {{
            /* Commit only sparse unique dirty delta entries (16B each) */
            for (uint32_t d = 0u; d < l0.n_dirty; ++d) {{
                uint32_t s = l0.dirty_slots[d];
                _l1_put(&l1, l0.key[s], l0.val[s], &probes);
            }}
            bcop += (uint64_t)l0.n_dirty * 16ULL;
            c_wr += tx_wr;
        }}
    }}

    uint64_t fxor = 0ULL;
    for (uint32_t p = 0u; p < 256u; ++p) {{
        uint32_t vp = (p < 128u) ? ((p >> 3u) & 15u) : ((p * 37u + a * 13u) & (GNO_COW_NUM_PAGES - 1u));
        uint32_t wi = (p < 128u) ? (p & 7u) : ((p * 53u + a * 7u) & (GNO_COW_WORDS_PER_PAGE - 1u));
        uint32_t k = (vp << 9u) | wi;
        uint64_t v = 0ULL;
        if (!_l1_get(&l1, k, &v, &probes)) {{
            v = _base_word_val(vp, wi);
        }}
        fxor ^= v;
    }}

    _l1_free(&l1);

    acc->read_xor ^= rxor;
    acc->final_xor ^= fxor;
    acc->committed_writes += c_wr;
    acc->aborted_writes += a_wr;
    acc->bytes_copied += bcop;
    acc->global_atomics += atoms;
    acc->coalesced_writes += coal;
    acc->probe_steps += probes;
}}

static void _run_cow_worker(uint32_t wid) {{
    uint32_t nw = (g_cow.mode == GNO_COW_MODE_WARP_MP) ? g_cow.num_workers : 1u;
    if (wid >= nw) return;
    CowWorkerAcc *acc = &g_cow.accs[wid];
    if (g_cow.mode == GNO_COW_MODE_POSIX_4K) {{
        for (uint32_t a = 1u; a < GNO_COW_NUM_ASIDS; ++a) {{
            _exec_posix_4k_asid(a, acc);
        }}
    }} else if (g_cow.mode == GNO_COW_MODE_DELTA_1T) {{
        for (uint32_t a = 1u; a < GNO_COW_NUM_ASIDS; ++a) {{
            _exec_gno_cow_asid(a, &g_cow.cfg, 0u, acc);
        }}
    }} else {{
        uint32_t tile = g_cow.cfg.tile_size;
        if (tile < 1u) tile = 1u;
        for (;;) {{
            uint32_t start = atomic_fetch_add_explicit(&g_cow.next_asid, tile, memory_order_relaxed);
            if (start >= GNO_COW_NUM_ASIDS) break;
            uint32_t end = start + tile;
            if (end > GNO_COW_NUM_ASIDS) end = GNO_COW_NUM_ASIDS;
            for (uint32_t a = start; a < end; ++a) {{
                _exec_gno_cow_asid(a, &g_cow.cfg, 1u, acc);
            }}
        }}
    }}
}}

static void *_cow_worker_main(void *arg) {{
    uint32_t wid = *(uint32_t *)arg;
    uint32_t local_gen = 0u;
    for (;;) {{
        uint32_t g;
        while ((g = atomic_load_explicit(&g_cow.gen, memory_order_acquire)) == local_gen) {{
            if (atomic_load_explicit(&g_cow.shutdown, memory_order_relaxed)) return NULL;
        }}
        local_gen = g;
        _run_cow_worker(wid);
        atomic_fetch_add_explicit(&g_cow.workers_done, 1u, memory_order_release);
    }}
    return NULL;
}}

void gno_v43_cow_init(uint32_t num_workers) {{
    if (num_workers < 1u) num_workers = 1u;
    if (num_workers > GNO_COW_MAX_WORKERS) num_workers = GNO_COW_MAX_WORKERS;
    if (g_cow_initialized && g_cow.num_workers == num_workers) return;
    if (g_cow_initialized) {{
        atomic_store_explicit(&g_cow.shutdown, 1u, memory_order_release);
        atomic_fetch_add_explicit(&g_cow.gen, 1u, memory_order_release);
        for (uint32_t w = 1u; w < g_cow.num_workers; ++w) {{
            pthread_join(g_cow.threads[w], NULL);
        }}
        g_cow_initialized = 0;
    }}
    _init_parent_mem();
    atomic_store_explicit(&g_cow.shutdown, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_cow.gen, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_cow.workers_done, 0u, memory_order_relaxed);
    g_cow.num_workers = num_workers;
    for (uint32_t w = 0u; w < num_workers; ++w) g_cow.worker_ids[w] = w;
    for (uint32_t w = 1u; w < num_workers; ++w) {{
        pthread_create(&g_cow.threads[w], NULL, _cow_worker_main, &g_cow.worker_ids[w]);
    }}
    g_cow_initialized = 1;
}}

void gno_v43_cow_shutdown(void) {{
    if (g_cow_initialized) {{
        atomic_store_explicit(&g_cow.shutdown, 1u, memory_order_release);
        atomic_fetch_add_explicit(&g_cow.gen, 1u, memory_order_release);
        for (uint32_t w = 1u; w < g_cow.num_workers; ++w) {{
            pthread_join(g_cow.threads[w], NULL);
        }}
        g_cow_initialized = 0;
    }}
    _free_trace();
    if (g_cow.live_ready) {{
        for (uint32_t a = 0u; a < GNO_COW_NUM_ASIDS; ++a) _l1_free(&g_cow.live_l1[a]);
        g_cow.live_ready = 0;
    }}
    free(g_cow.parent_mem);
    g_cow.parent_mem = NULL;
}}

/* Interactive Live CoW + Speculative Transaction API for cow_test */
void gno_v43_live_reset(void) {{
    _init_parent_mem();
    if (g_cow.live_ready) {{
        for (uint32_t a = 0u; a < GNO_COW_NUM_ASIDS; ++a) _l1_free(&g_cow.live_l1[a]);
    }}
    for (uint32_t a = 0u; a < GNO_COW_NUM_ASIDS; ++a) {{
        memset(&g_cow.live_l0[a], 0, sizeof(L0TxDelta));
        g_cow.live_l0[a].cur_epoch = 1u;
        _l1_init(&g_cow.live_l1[a], 10u, 0u);
    }}
    g_cow.live_ready = 1;
}}

void gno_v43_live_tx_begin(uint32_t asid) {{
    if (!g_cow.live_ready || asid >= GNO_COW_NUM_ASIDS) return;
    g_cow.live_l0[asid].cur_epoch++;
    g_cow.live_l0[asid].n_dirty = 0u;
}}

void gno_v43_live_write(uint32_t asid, uint32_t vpage, uint32_t word_idx, uint64_t val) {{
    if (!g_cow.live_ready || asid == 0u || asid >= GNO_COW_NUM_ASIDS) return;
    if (vpage >= GNO_COW_NUM_PAGES || word_idx >= GNO_COW_WORDS_PER_PAGE) return;
    _l0_put(&g_cow.live_l0[asid], (vpage << 9u) | word_idx, val, 0u);
}}

uint64_t gno_v43_live_read(uint32_t asid, uint32_t vpage, uint32_t word_idx) {{
    if (vpage >= GNO_COW_NUM_PAGES || word_idx >= GNO_COW_WORDS_PER_PAGE) return 0ULL;
    if (!g_cow.live_ready || asid == 0u || asid >= GNO_COW_NUM_ASIDS) {{
        return _base_word_val(vpage, word_idx);
    }}
    uint32_t k = (vpage << 9u) | word_idx;
    uint64_t v = 0ULL, dummy = 0ULL;
    if (_l0_get(&g_cow.live_l0[asid], k, &v, 0u)) return v;
    if (_l1_get(&g_cow.live_l1[asid], k, &v, &dummy)) return v;
    return _base_word_val(vpage, word_idx);
}}

void gno_v43_live_tx_commit(uint32_t asid) {{
    if (!g_cow.live_ready || asid == 0u || asid >= GNO_COW_NUM_ASIDS) return;
    L0TxDelta *l0 = &g_cow.live_l0[asid];
    uint64_t dummy = 0ULL;
    for (uint32_t d = 0u; d < l0->n_dirty; ++d) {{
        uint32_t s = l0->dirty_slots[d];
        _l1_put(&g_cow.live_l1[asid], l0->key[s], l0->val[s], &dummy);
    }}
    l0->cur_epoch++;
    l0->n_dirty = 0u;
}}

void gno_v43_live_tx_abort(uint32_t asid) {{
    if (!g_cow.live_ready || asid == 0u || asid >= GNO_COW_NUM_ASIDS) return;
    g_cow.live_l0[asid].cur_epoch++;
    g_cow.live_l0[asid].n_dirty = 0u;
}}

uint32_t gno_v43_live_get_epoch(uint32_t asid) {{
    if (!g_cow.live_ready || asid >= GNO_COW_NUM_ASIDS) return 0u;
    return g_cow.live_l0[asid].cur_epoch;
}}

void gno_v43_run_cow_bench(
    uint32_t mode,
    uint32_t n_ops,
    uint32_t regime,
    uint32_t seed,
    uint32_t num_workers,
    const GnoCowConfig *cfg,
    GnoCowBenchResult *out
) {{
    gno_v43_cow_init(num_workers);
    _ensure_trace(n_ops, regime, seed);

    uint32_t nw = (mode == GNO_COW_MODE_WARP_MP) ? g_cow.num_workers : 1u;
    g_cow.mode = mode;
    g_cow.n_ops = g_cow.cached_n_ops;
    g_cow.regime = regime;
    g_cow.cfg = *cfg;

    for (uint32_t w = 0u; w < g_cow.num_workers; ++w) {{
        memset(&g_cow.accs[w], 0, sizeof(CowWorkerAcc));
    }}
    atomic_store_explicit(&g_cow.workers_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_cow.next_asid, 1u, memory_order_relaxed);

    double t0 = _now_us();
    if (mode == GNO_COW_MODE_WARP_MP && g_cow.num_workers > 1u) {{
        atomic_fetch_add_explicit(&g_cow.gen, 1u, memory_order_release);
    }}
    _run_cow_worker(0u);
    if (mode == GNO_COW_MODE_WARP_MP && g_cow.num_workers > 1u) {{
        while (atomic_load_explicit(&g_cow.workers_done, memory_order_acquire) < (g_cow.num_workers - 1u)) {{}}
    }}
    double t1 = _now_us();

    uint64_t rxor = 0ULL, fxor = 0ULL, c_wr = 0ULL, a_wr = 0ULL;
    uint64_t bcop = 0ULL, atoms = 0ULL, coal = 0ULL, probes = 0ULL, faults = 0ULL;
    for (uint32_t w = 0u; w < nw; ++w) {{
        rxor   ^= g_cow.accs[w].read_xor;
        fxor   ^= g_cow.accs[w].final_xor;
        c_wr   += g_cow.accs[w].committed_writes;
        a_wr   += g_cow.accs[w].aborted_writes;
        bcop   += g_cow.accs[w].bytes_copied;
        atoms  += g_cow.accs[w].global_atomics;
        coal   += g_cow.accs[w].coalesced_writes;
        probes += g_cow.accs[w].probe_steps;
        faults += g_cow.accs[w].cow_faults;
    }}

    double el = t1 - t0;
    out->mode = mode;
    out->workers_used = nw;
    out->n_ops = g_cow.cached_n_ops;
    out->regime = regime;
    out->elapsed_us = el;
    out->m_ops_per_sec = (el > 0.0) ? ((double)g_cow.cached_n_ops / el) : 0.0;
    out->read_xor_64 = rxor;
    out->final_state_xor_64 = fxor;
    out->committed_writes = c_wr;
    out->aborted_writes = a_wr;
    out->bytes_copied = bcop;
    out->global_atomics = atoms;
    out->coalesced_writes = coal;
    out->probe_steps = probes;
    out->cow_faults = faults;
}}
"""


def emit_v43_cow_cuda_source() -> str:
    """Emit SM70+ CUDA Warp-Coalesced Trap-Free CoW & Epoch-Abort Megakernel (`gno_v43_cow_megakernel.cu`)."""
    return """// GPU-Native OS v4.3: SM70+ Trap-Free Copy-on-Write & Speculative Transactional Delta Megakernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU virtual memory & transactional state:
//   - Zero Ring-0 page-fault traps, zero TLB shootdown IPIs, zero 4 KiB CoW page copies.
//   - `__shared__` 128-entry epoch-tagged L0 speculative delta overlay per thread block (2 KB SRAM).
//   - SM70+ `__match_any_sync` warp-level write coalescing elects the highest lane per key so
//     duplicate writes within a 32-lane warp issue 1 delta write instead of up to 32.
//   - O(1) speculative transaction abort via `tx_epoch++` (0 bytes copied, 0 undo-log replay).

#include <stdint.h>

#define GNO_CUDA_L0_CAP  128u
#define GNO_CUDA_L0_MASK (GNO_CUDA_L0_CAP - 1u)

struct GnoCudaCowStats {
    uint64_t read_xor_64;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t coalesced_writes;
};

__device__ __forceinline__ uint64_t gno_base_val(uint32_t vp, uint32_t wi) {
    uint32_t hi = vp * 1315423911u + wi * 2654435761u + 0x9E3779B9u;
    uint32_t lo = vp ^ (wi * 17u) ^ 0xA5A55A5Au;
    return ((uint64_t)hi << 32u) | (uint64_t)lo;
}

extern "C" __global__ void gno_v43_cow_megakernel(
    const uint32_t* __restrict__ op_type,
    const uint32_t* __restrict__ op_key,
    const uint64_t* __restrict__ op_wval,
    const uint8_t*  __restrict__ batch_abort,
    uint32_t*       __restrict__ l1_keys,
    uint64_t*       __restrict__ l1_vals,
    uint32_t l1_mask,
    uint32_t n_batches_per_asid,
    GnoCudaCowStats* __restrict__ stats
) {
    // 1 warp per child ASID (blockIdx.x = child_asid - 1)
    __shared__ uint32_t s_key[GNO_CUDA_L0_CAP];
    __shared__ uint32_t s_epoch[GNO_CUDA_L0_CAP];
    __shared__ uint64_t s_val[GNO_CUDA_L0_CAP];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t full_mask = 0xFFFFFFFFu;
    for (uint32_t i = lane; i < GNO_CUDA_L0_CAP; i += 32u) {
        s_epoch[i] = 0u;
    }
    __syncwarp(full_mask);

    uint32_t cur_epoch = 1u;
    uint64_t rxor = 0ULL, c_wr = 0ULL, a_wr = 0ULL, coal = 0ULL;
    const size_t asid_l1_off = (size_t)blockIdx.x * (size_t)(l1_mask + 1u);
    const size_t asid_op_off = (size_t)blockIdx.x * (size_t)n_batches_per_asid * 64u;

    for (uint32_t b = 0u; b < n_batches_per_asid; ++b) {
        cur_epoch++;
        size_t base = asid_op_off + (size_t)b * 64u;

        // Process 64 ops in two 32-lane warp halves
        for (uint32_t half = 0u; half < 2u; ++half) {
            uint32_t idx = (uint32_t)(base + half * 32u + lane);
            uint32_t ot = op_type[idx];
            uint32_t k  = op_key[idx];
            uint64_t wv = op_wval[idx];

            if (ot == 0u) {
                // SM70+ warp-level write coalescing: elect highest lane per key
                uint32_t write_mask = __ballot_sync(full_mask, ot == 0u);
                uint32_t peers = __match_any_sync(write_mask, k);
                uint32_t leader = 31u - __clz(peers);
                if (lane == leader) {
                    uint32_t slot = ((k * 2654435761u) ^ ((k * 2654435761u) >> 16u)) & GNO_CUDA_L0_MASK;
                    while (s_epoch[slot] == cur_epoch && s_key[slot] != k) {
                        slot = (slot + 1u) & GNO_CUDA_L0_MASK;
                    }
                    s_epoch[slot] = cur_epoch;
                    s_key[slot] = k;
                    s_val[slot] = wv;
                } else {
                    coal++;
                }
            }
            __syncwarp(full_mask);

            if (ot == 1u) {
                uint32_t slot = ((k * 2654435761u) ^ ((k * 2654435761u) >> 16u)) & GNO_CUDA_L0_MASK;
                int found = 0;
                uint64_t v = 0ULL;
                while (s_epoch[slot] == cur_epoch) {
                    if (s_key[slot] == k) { v = s_val[slot]; found = 1; break; }
                    slot = (slot + 1u) & GNO_CUDA_L0_MASK;
                }
                if (!found) {
                    uint32_t k1 = k + 1u;
                    uint32_t l1s = ((k * 2654435761u) ^ ((k * 2654435761u) >> 16u)) & l1_mask;
                    while (l1_keys[asid_l1_off + l1s] != 0u) {
                        if (l1_keys[asid_l1_off + l1s] == k1) { v = l1_vals[asid_l1_off + l1s]; found = 1; break; }
                        l1s = (l1s + 1u) & l1_mask;
                    }
                }
                if (!found) v = gno_base_val(k >> 9u, k & 511u);
                rxor ^= v;
            }
        }

        uint8_t ab = batch_abort[(size_t)blockIdx.x * n_batches_per_asid + b];
        if (!ab) {
            // Commit dirty L0 entries into L1 sparse delta table
            for (uint32_t s = lane; s < GNO_CUDA_L0_CAP; s += 32u) {
                if (s_epoch[s] == cur_epoch) {
                    uint32_t k = s_key[s];
                    uint32_t k1 = k + 1u;
                    uint64_t wv = s_val[s];
                    uint32_t l1s = ((k * 2654435761u) ^ ((k * 2654435761u) >> 16u)) & l1_mask;
                    for (;;) {
                        uint32_t prev = atomicCAS(&l1_keys[asid_l1_off + l1s], 0u, k1);
                        if (prev == 0u || prev == k1) {
                            l1_vals[asid_l1_off + l1s] = wv;
                            break;
                        }
                        l1s = (l1s + 1u) & l1_mask;
                    }
                    c_wr++;
                }
            }
        } else {
            // O(1) Abort: next iteration increments cur_epoch (0 bytes copied!)
            if (lane == 0u) a_wr++;
        }
        __syncwarp(full_mask);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        rxor ^= __shfl_down_sync(full_mask, rxor, offset);
        c_wr += __shfl_down_sync(full_mask, c_wr, offset);
        a_wr += __shfl_down_sync(full_mask, a_wr, offset);
        coal += __shfl_down_sync(full_mask, coal, offset);
    }
    if (lane == 0u) {
        atomicXor((unsigned long long*)&stats->read_xor_64, (unsigned long long)rxor);
        atomicAdd((unsigned long long*)&stats->committed_writes, (unsigned long long)c_wr);
        atomicAdd((unsigned long long*)&stats->aborted_writes, (unsigned long long)a_wr);
        atomicAdd((unsigned long long*)&stats->coalesced_writes, (unsigned long long)coal);
    }
}
"""


DEFAULT_COW_CONFIG = {
    "table_bits": 13,
    "hash_fn": 0,
    "coalesce_width": 32,
    "tile_size": 1,
    "prefetch_dist": 8,
}


class GnoV43NativeKernel(_BaseKernel):
    """v4.3 Native Kernel: extends v4.2 with Trap-Free Copy-on-Write & Speculative Delta Versioning (`GNO-COW`)."""

    def __init__(self, mode: str = "opt"):
        super().__init__(mode=mode)
        self._v43_tmpdir = tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parent))
        self._v43_dir = Path(self._v43_tmpdir.name)
        self._cow_lib = self._compile_cow_lib()
        self._cow_lib.gno_v43_cow_init(1)
        self._cow_lib.gno_v43_live_reset()

    def close(self) -> None:
        try:
            self._cow_lib.gno_v43_cow_shutdown()
        except Exception:
            pass
        self._v43_tmpdir.cleanup()
        super().close()

    def _compile_cow_lib(self) -> ctypes.CDLL:
        abi_v43 = Path(__file__).resolve().parent / "kernel_abi_v43.h"
        c_src = _emit_v43_cow_c(abi_v43)
        c_file = self._v43_dir / "gno_v43_cow.c"
        so_file = self._v43_dir / "gno_v43_cow.so"
        c_file.write_text(c_src, encoding="utf-8")

        gcc = shutil.which("gcc")
        if not gcc:
            raise RuntimeError("gcc not found for v4.3 GNO-COW compilation")
        cmd = [
            gcc, "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Wno-unused-parameter",
            "-fPIC", "-shared", str(c_file), "-o", str(so_file),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"v4.3 GNO-COW compile failed:\n{res.stderr}")

        lib = ctypes.CDLL(str(so_file))
        lib.gno_v43_cow_init.argtypes = [ctypes.c_uint32]
        lib.gno_v43_cow_shutdown.argtypes = []
        lib.gno_v43_live_reset.argtypes = []
        lib.gno_v43_live_tx_begin.argtypes = [ctypes.c_uint32]
        lib.gno_v43_live_write.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64]
        lib.gno_v43_live_read.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        lib.gno_v43_live_read.restype = ctypes.c_uint64
        lib.gno_v43_live_tx_commit.argtypes = [ctypes.c_uint32]
        lib.gno_v43_live_tx_abort.argtypes = [ctypes.c_uint32]
        lib.gno_v43_live_get_epoch.argtypes = [ctypes.c_uint32]
        lib.gno_v43_live_get_epoch.restype = ctypes.c_uint32
        lib.gno_v43_run_cow_bench.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_CCowConfig),
            ctypes.POINTER(_CCowBenchResult),
        ]
        return lib

    def cow_live_reset(self) -> None:
        self._cow_lib.gno_v43_live_reset()

    def cow_live_tx_begin(self, asid: int) -> None:
        self._cow_lib.gno_v43_live_tx_begin(asid)

    def cow_live_write(self, asid: int, vpage: int, word_idx: int, val: int) -> None:
        self._cow_lib.gno_v43_live_write(asid, vpage, word_idx, val & 0xFFFFFFFFFFFFFFFF)

    def cow_live_read(self, asid: int, vpage: int, word_idx: int) -> int:
        return int(self._cow_lib.gno_v43_live_read(asid, vpage, word_idx))

    def cow_live_tx_commit(self, asid: int) -> None:
        self._cow_lib.gno_v43_live_tx_commit(asid)

    def cow_live_tx_abort(self, asid: int) -> None:
        self._cow_lib.gno_v43_live_tx_abort(asid)

    def cow_live_get_epoch(self, asid: int) -> int:
        return int(self._cow_lib.gno_v43_live_get_epoch(asid))

    def run_cow_bench(
        self,
        mode: str = "warp_coalesced_cow_mp",
        n_ops: int = 262_144,
        regime: int = 0,
        seed: int = 1301,
        num_workers: int | None = None,
        config: dict | None = None,
    ) -> dict:
        mode_map = {
            "posix_cow_copy4k": 0,
            "flat_delta_scalar": 1,
            "warp_coalesced_cow_mp": 2,
        }
        if mode not in mode_map:
            raise ValueError(f"Unknown GNO-COW mode: {mode}")
        avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        nw = num_workers if num_workers is not None else max(1, avail)
        cfg_d = dict(DEFAULT_COW_CONFIG)
        if config:
            cfg_d.update(config)
        c_cfg = _CCowConfig(
            table_bits=int(cfg_d["table_bits"]),
            hash_fn=int(cfg_d["hash_fn"]),
            coalesce_width=int(cfg_d["coalesce_width"]),
            tile_size=int(cfg_d["tile_size"]),
            prefetch_dist=int(cfg_d["prefetch_dist"]),
        )
        res = _CCowBenchResult()
        self._cow_lib.gno_v43_run_cow_bench(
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
            "m_ops_per_sec": float(res.m_ops_per_sec),
            "read_xor_64": int(res.read_xor_64),
            "final_state_xor_64": int(res.final_state_xor_64),
            "committed_writes": int(res.committed_writes),
            "aborted_writes": int(res.aborted_writes),
            "bytes_copied": int(res.bytes_copied),
            "global_atomics": int(res.global_atomics),
            "coalesced_writes": int(res.coalesced_writes),
            "probe_steps": int(res.probe_steps),
            "cow_faults": int(res.cow_faults),
        }
