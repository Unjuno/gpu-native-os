/* GPU-Native OS v7.2 Kernel (`GNO-LAZYBM16`):
 *   0. Branchless Lazy Dense Bitmap (`lazy_dense_bm_mode` in {0, 1}) with lazy 8-word POPCNT
 *      checkpoint/promotion sync + 4 KiB L1-resident Sparse Epoch Slot Bitmap (`epoch_slot_bm_mode`).
 *   Built directly on v7.1 (`GNO-DPTR16`):
 *   1. Direct Dense Page Pointer Table (`dense_ptr_mode` in {0, 1}): replaces
 *      `dense_slot[pg] + imul` with direct `DensePage72 *dense_ptr[1024]`, 64B-aligned
 *      `DensePage72` pool, cold-outlined `pa72_dense_mark_epoch_cold` (zero `else` branch
 *      on epoch hit), and bit-exact `dense_epoch_fast_hits` accounting via `dp_writes - dh_misses`.
 *   2. Decoupled Recovery Prefetch (`rec_pf_decoupled_mode` in {0, 1, 2}): decouples
 *      Phase-A recovery prefetch (prefetching both `key_gen` and `val` lines for newest
 *      segment, `key_gen` read-only for older segments) from execution prefetch and
 *      evaluates `m4` fast-skip BEFORE `do_pf_b` in Phase-B verification.
 *   3. Preserves v7.0 Split-SoA (`key_gen`, `val`, `epoch_stamp`), Dense-Hot Specialization,
 *      Branchless Recovery Commit, Dense-Hybrid Multi-Segment Reverse Skip, Hoisted Dense-Free
 *      Phase-B Verification, Incremental Fib-High IPC, and zero-malloc ckpt slabs.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#include "kernel_abi_v72.h"

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

#if defined(__AVX512DQ__) && defined(__AVX512F__)
static inline __m512i mix64_x8(__m512i x) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xBF58476D1CE4E5B9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94D049BB133111EBULL);
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 30));
    x = _mm512_mullo_epi64(x, c1);
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 27));
    x = _mm512_mullo_epi64(x, c2);
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 31));
    return x;
}

static inline uint64_t hxor_m512i(__m512i v) {
    __m256i lo = _mm512_castsi512_si256(v);
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m256i x4 = _mm256_xor_si256(lo, hi);
    __m128i lo2 = _mm256_castsi256_si128(x4);
    __m128i hi2 = _mm256_extracti128_si256(x4, 1);
    __m128i x2 = _mm_xor_si128(lo2, hi2);
    uint64_t a = (uint64_t)_mm_cvtsi128_si64(x2);
    uint64_t b = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(x2, 8));
    return a ^ b;
}

static inline uint64_t xor_sector8_vec8(uint64_t key_hi, uint32_t cbase, const uint64_t *vals) {
    const __m512i v_ramp = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    __m512i v_keys = _mm512_or_si512(
        _mm512_set1_epi64((long long)key_hi),
        _mm512_add_epi64(_mm512_set1_epi64((long long)(uint64_t)cbase), v_ramp)
    );
    __m512i v_vals = _mm512_loadu_si512((const void *)vals);
    __m512i v_res = _mm512_xor_si512(mix64_x8(v_keys), v_vals);
    return hxor_m512i(v_res);
}

static inline uint64_t xor_slice64_vec8(uint64_t key_hi, uint32_t base_key, const uint64_t *vals) {
    const __m512i v_ramp = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i v_step = _mm512_set1_epi64(8);
    const __m512i v_khi  = _mm512_set1_epi64((long long)key_hi);
    __m512i v_idx = _mm512_add_epi64(_mm512_set1_epi64((long long)(uint64_t)base_key), v_ramp);
    __m512i acc = _mm512_setzero_si512();
    for (uint32_t j = 0; j < GNO_GT_SLICE_WORDS; j += 8u) {
        __m512i v_keys = _mm512_or_si512(v_khi, v_idx);
        __m512i v_vals = _mm512_loadu_si512((const void *)(vals + j));
        acc = _mm512_xor_si512(acc, _mm512_xor_si512(mix64_x8(v_keys), v_vals));
        v_idx = _mm512_add_epi64(v_idx, v_step);
    }
    return hxor_m512i(acc);
}
#else
static inline uint64_t xor_sector8_vec8(uint64_t key_hi, uint32_t cbase, const uint64_t *vals) {
    uint64_t a0 = mix64(key_hi | (uint64_t)(cbase + 0u)) ^ vals[0];
    uint64_t a1 = mix64(key_hi | (uint64_t)(cbase + 1u)) ^ vals[1];
    uint64_t a2 = mix64(key_hi | (uint64_t)(cbase + 2u)) ^ vals[2];
    uint64_t a3 = mix64(key_hi | (uint64_t)(cbase + 3u)) ^ vals[3];
    a0 ^= mix64(key_hi | (uint64_t)(cbase + 4u)) ^ vals[4];
    a1 ^= mix64(key_hi | (uint64_t)(cbase + 5u)) ^ vals[5];
    a2 ^= mix64(key_hi | (uint64_t)(cbase + 6u)) ^ vals[6];
    a3 ^= mix64(key_hi | (uint64_t)(cbase + 7u)) ^ vals[7];
    return (a0 ^ a1) ^ (a2 ^ a3);
}

static inline uint64_t xor_slice64_vec8(uint64_t key_hi, uint32_t base_key, const uint64_t *vals) {
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint32_t j = 0; j < GNO_GT_SLICE_WORDS; j += 4u) {
        a0 ^= mix64(key_hi | (uint64_t)(base_key + j))      ^ vals[j];
        a1 ^= mix64(key_hi | (uint64_t)(base_key + j + 1u)) ^ vals[j + 1u];
        a2 ^= mix64(key_hi | (uint64_t)(base_key + j + 2u)) ^ vals[j + 2u];
        a3 ^= mix64(key_hi | (uint64_t)(base_key + j + 3u)) ^ vals[j + 3u];
    }
    return (a0 ^ a1) ^ (a2 ^ a3);
}
#endif

static inline __attribute__((always_inline)) uint32_t hash_bucket_v72_c(
    uint32_t k, uint32_t b_mask, uint32_t bucket_shift, uint32_t hfn, uint32_t shift_bits, const int hfn_c
) {
    const uint32_t eff = (hfn_c >= 0) ? (uint32_t)hfn_c : hfn;
    if (eff == GNO_GT_HASH_FIB_HIGH) {
        return (k * 2654435761u) >> bucket_shift;
    } else if (eff == GNO_GT_HASH_MURMUR3) {
        uint32_t x = k;
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = (x >> 16) ^ x;
        return x & b_mask;
    } else if (eff == GNO_GT_HASH_FIB_LOW) {
        return ((k * 2654435761u) >> shift_bits) & b_mask;
    } else {
        uint32_t h = 2166136261u ^ k;
        h *= 16777619u;
        h ^= (h >> 13);
        return h & b_mask;
    }
}

static inline int should_promote_v72(uint32_t pg_dirty, uint32_t total_dirty,
                                     uint32_t active_pages, uint32_t d_min, uint32_t skew_mult) {
    if (pg_dirty < d_min) return 0;
    if (skew_mult == 0u) return 1;
    uint64_t eff_dirty = total_dirty;
    uint64_t active_floor = (uint64_t)active_pages * 4ULL;
    if (active_floor > eff_dirty) eff_dirty = active_floor;
    if (eff_dirty == 0ULL) eff_dirty = 1ULL;
    uint64_t lhs = (uint64_t)pg_dirty * (uint64_t)GNO_GT_NUM_PAGES;
    uint64_t rhs = (uint64_t)skew_mult * eff_dirty;
    return lhs >= rhs;
}

typedef struct {
    uint32_t asid;
    uint32_t op;
    uint32_t raw_key;
    uint64_t val;
} V72Op;

typedef struct {
    V72Op    *p0_ops[GNO_GT_GEN1_END];
    uint32_t  p0_len[GNO_GT_GEN1_END];
    V72Op    *p1_ops[GNO_GT_NUM_ASIDS];
    uint32_t  p1_len[GNO_GT_NUM_ASIDS];
    uint64_t *root_slab;                        /* 64B-aligned contiguous 4 MiB backing slab */
    uint64_t *root_pages[GNO_GT_NUM_PAGES];     /* Views into root_slab (shared fairly with POSIX) */
    uint8_t   page_perms[GNO_GT_NUM_PAGES];
    uint32_t  n_ops;
    uint32_t  regime;
    uint32_t  seed;
} V72Workload;

static void build_workload_v72(V72Workload *w, uint32_t n_ops, uint32_t regime, uint32_t seed) {
    memset(w, 0, sizeof(*w));
    if (n_ops < 960u) n_ops = 960u;
    n_ops = (n_ops / 960u) * 960u;
    w->n_ops = n_ops;
    w->regime = regime;
    w->seed = seed;

    uint64_t rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)regime << 32) ^ 0xA5A5A5A5ULL;
    void *slab_mem = NULL;
    const size_t slab_bytes = (size_t)GNO_GT_NUM_PAGES * (size_t)GNO_GT_WORDS_PER_PAGE * sizeof(uint64_t);
    if (posix_memalign(&slab_mem, 64u, slab_bytes) != 0 || slab_mem == NULL) abort();
    w->root_slab = (uint64_t *)slab_mem;

    for (uint32_t p = 0; p < GNO_GT_NUM_PAGES; p++) {
        w->root_pages[p] = w->root_slab + (size_t)p * (size_t)GNO_GT_WORDS_PER_PAGE;
        uint8_t perm = (uint8_t)(GNO_GT_PERM_PRESENT | GNO_GT_PERM_R | GNO_GT_PERM_W);
        if ((p & 31u) == 31u) perm = (uint8_t)(GNO_GT_PERM_PRESENT | GNO_GT_PERM_R);
        w->page_perms[p] = perm;
        for (uint32_t j = 0; j < GNO_GT_WORDS_PER_PAGE; j++) {
            w->root_pages[p][j] = mix64((((uint64_t)p << 16) | j) ^ (uint64_t)seed);
        }
    }

    uint32_t p0_total = n_ops / 3u;
    uint32_t p1_total = n_ops - p0_total;
    uint32_t p0_per = p0_total / 5u;
    uint32_t p1_per = p1_total / 15u;

    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) {
        w->p0_len[a] = p0_per;
        w->p0_ops[a] = (V72Op *)malloc(p0_per * sizeof(V72Op));
        for (uint32_t i = 0; i < p0_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_GT_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_GT_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 16u) % (GNO_GT_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 12u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 512u : 24u;
                uint32_t base_pg = (a * 37u) % (GNO_GT_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_GT_WORDS_PER_PAGE : 96u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p0_ops[a][i].asid = a;
            w->p0_ops[a][i].op = is_write ? GNO_GT_OP_WRITE : GNO_GT_OP_READ;
            w->p0_ops[a][i].raw_key = (pg << 9) | off;
            w->p0_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ i);
        }
    }

    for (uint32_t a = 1; a < GNO_GT_NUM_ASIDS; a++) {
        w->p1_len[a] = p1_per;
        w->p1_ops[a] = (V72Op *)malloc(p1_per * sizeof(V72Op));
        for (uint32_t i = 0; i < p1_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_GT_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_GT_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 19u) % (GNO_GT_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 8u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 400u : 16u;
                uint32_t base_pg = (a * 29u) % (GNO_GT_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_GT_WORDS_PER_PAGE : 80u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p1_ops[a][i].asid = a;
            w->p1_ops[a][i].op = is_write ? GNO_GT_OP_WRITE : GNO_GT_OP_READ;
            w->p1_ops[a][i].raw_key = (pg << 9) | off;
            w->p1_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ (i + 0x10000u));
        }
    }
}

static void free_workload_v72(V72Workload *w) {
    free(w->root_slab);
    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) free(w->p0_ops[a]);
    for (uint32_t a = 1; a < GNO_GT_NUM_ASIDS; a++) free(w->p1_ops[a]);
}

static inline uint32_t derive_ipc_base_key72(const V72Op *tx_ops, uint32_t tx_len, uint32_t msg_k) {
    uint32_t rk = tx_ops[(msg_k * 13u) % tx_len].raw_key;
    uint32_t pg = rk >> 9;
    uint32_t off = (rk & 511u) & ~(GNO_GT_SLICE_WORDS - 1u);
    return (pg << 9) | off;
}

typedef struct {
    GnoGtIpcDesc desc;
    uint64_t     payload[GNO_GT_SLICE_WORDS];
} PosixMsg72;

static void run_posix_v72(const V72Workload *w, GnoGtBenchResult *res) {
    double t0 = now_us();
    double t_ipc = 0.0, t_ckpt = 0.0, t_rec = 0.0;

    uint64_t *asid_pages[GNO_GT_NUM_ASIDS][GNO_GT_NUM_PAGES];
    uint64_t *gen1_fork_pages[GNO_GT_GEN1_END][GNO_GT_NUM_PAGES];
    uint8_t   asid_owned[GNO_GT_NUM_ASIDS][GNO_GT_NUM_PAGES];
    uint8_t   asid_dirty_pg[GNO_GT_NUM_ASIDS][GNO_GT_NUM_PAGES];
    uint64_t **alloc_pages = (uint64_t **)malloc((GNO_GT_NUM_ASIDS * GNO_GT_NUM_PAGES * 2u) * sizeof(uint64_t *));
    uint32_t   alloc_cnt = 0;
    memset(asid_pages, 0, sizeof(asid_pages));
    memset(gen1_fork_pages, 0, sizeof(gen1_fork_pages));
    memset(asid_owned, 0, sizeof(asid_owned));
    memset(asid_dirty_pg, 0, sizeof(asid_dirty_pg));

    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) {
        for (uint32_t p = 0; p < GNO_GT_NUM_PAGES; p++) asid_pages[a][p] = w->root_pages[p];
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_GT_TX_BATCH - 1u) / GNO_GT_TX_BATCH;
    uint32_t max_msgs_per_child = max_tx_p0 * 2u + 8u;
    PosixMsg72 *pipe_buf[GNO_GT_NUM_ASIDS];
    uint32_t    pipe_cnt[GNO_GT_NUM_ASIDS];
    memset(pipe_buf, 0, sizeof(pipe_buf));
    memset(pipe_cnt, 0, sizeof(pipe_cnt));
    for (uint32_t c = GNO_GT_GEN1_END; c < GNO_GT_NUM_ASIDS; c++) {
        pipe_buf[c] = (PosixMsg72 *)malloc(max_msgs_per_child * sizeof(PosixMsg72));
    }

    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    GnoGtCapEntry *caps[GNO_GT_GEN1_END];
    uint32_t       cap_cnt[GNO_GT_GEN1_END];
    memset(caps, 0, sizeof(caps));
    memset(cap_cnt, 0, sizeof(cap_cnt));
    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) {
        caps[a] = (GnoGtCapEntry *)malloc(max_caps * sizeof(GnoGtCapEntry));
    }

    uint64_t read_xor = 0, ipc_xor = 0, fault_cnt = 0, cap_fault_cnt = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, ipc_copied = 0;

    typedef struct { uint32_t pg; uint32_t off; uint64_t old_v; } UndoRec;
    UndoRec undo[GNO_GT_TX_BATCH];

    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) {
        uint32_t n = w->p0_len[a];
        uint32_t c0 = 6u + 2u * (a - 1u);
        uint32_t c1 = c0 + 1u;
        uint32_t msg_seq = 0;
        for (uint32_t base = 0, tx = 0; base < n; base += GNO_GT_TX_BATCH, tx++) {
            uint32_t end = base + GNO_GT_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V72Op *op = &w->p0_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_GT_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_GT_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_GT_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_GT_PAGE_BYTES);
                            asid_pages[a][pg] = np;
                            asid_owned[a][pg] = 1u;
                        }
                        undo[ulen].pg = pg; undo[ulen].off = off; undo[ulen].old_v = asid_pages[a][pg][off];
                        ulen++;
                        asid_pages[a][pg][off] = op->val;
                        asid_dirty_pg[a][pg] = 1u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ asid_pages[a][pg][off];
                }
            }
            if ((tx % 10u) == 3u) {
                for (int u = (int)ulen - 1; u >= 0; u--) asid_pages[a][undo[u].pg][undo[u].off] = undo[u].old_v;
                abort_w += ulen; ipc_abort += 4u;
            } else {
                comm_w += ulen;
                double ti0 = now_us();
                for (uint32_t m = 0; m < 4u; m++) {
                    uint32_t dst = (m & 1u) ? c1 : c0;
                    uint32_t bk = derive_ipc_base_key72(&w->p0_ops[a][base], end - base, m);
                    uint32_t cid = cap_cnt[a]++;
                    uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_GT_CAP_CONSUME : (GNO_GT_CAP_R | GNO_GT_CAP_CONSUME);
                    uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                    caps[a][cid].owner_asid = a; caps[a][cid].base_key = bk;
                    caps[a][cid].slice_words = GNO_GT_SLICE_WORDS; caps[a][cid].perms = perms;
                    caps[a][cid].gen_tag = gtag; caps[a][cid].revoked = 0u;

                    PosixMsg72 *pm = &pipe_buf[dst][pipe_cnt[dst]++];
                    pm->desc.cap_id = cid; pm->desc.sender_asid = a; pm->desc.base_key = bk;
                    pm->desc.slice_words = GNO_GT_SLICE_WORDS; pm->desc.gen_tag = gtag;

                    if ((msg_seq % 16u) == 5u) { caps[a][cid].revoked = 1u; caps[a][cid].gen_tag++; }
                    ipc_comm++; msg_seq++;
                }
                t_ipc += (now_us() - ti0);
            }
        }
        {
            double ti0 = now_us();
            for (uint32_t ci = 0; ci < 2u; ci++) {
                uint32_t dst = (ci == 0u) ? c0 : c1;
                for (uint32_t m = 0; m < pipe_cnt[dst]; m++) {
                    PosixMsg72 *pm = &pipe_buf[dst][m];
                    uint32_t pg = pm->desc.base_key >> 9;
                    uint32_t off = pm->desc.base_key & 511u;
                    memcpy(pm->payload, &asid_pages[a][pg][off], GNO_GT_SLICE_WORDS * sizeof(uint64_t));
                    ipc_copied += GNO_GT_SLICE_WORDS * sizeof(uint64_t);
                }
            }
            t_ipc += (now_us() - ti0);
        }
        for (uint32_t p = 0; p < GNO_GT_NUM_PAGES; p++) {
            gen1_fork_pages[a][p] = asid_pages[a][p];
            asid_pages[c0][p] = asid_pages[a][p];
            asid_pages[c1][p] = asid_pages[a][p];
            asid_owned[a][p] = 0u; asid_dirty_pg[a][p] = 0u;
        }
    }

    uint64_t *ckpt_img[GNO_GT_NUM_ASIDS][GNO_GT_NUM_PAGES];
    memset(ckpt_img, 0, sizeof(ckpt_img));
    uint64_t retained_b = 0, written_b = 0;

    for (uint32_t a = 1; a < GNO_GT_NUM_ASIDS; a++) {
        if (a >= GNO_GT_GEN1_END) {
            double ti0 = now_us();
            uint64_t user_rx_buf[GNO_GT_SLICE_WORDS];
            for (uint32_t m = 0; m < pipe_cnt[a]; m++) {
                const PosixMsg72 *pm = &pipe_buf[a][m];
                const GnoGtCapEntry *ce = &caps[pm->desc.sender_asid][pm->desc.cap_id];
                memcpy(user_rx_buf, pm->payload, GNO_GT_SLICE_WORDS * sizeof(uint64_t));
                ipc_copied += GNO_GT_SLICE_WORDS * sizeof(uint64_t);
                if (ce->revoked || ce->gen_tag != pm->desc.gen_tag || !(ce->perms & GNO_GT_CAP_R)) {
                    cap_fault_cnt++;
                } else {
                    uint64_t acc = 0;
                    for (uint32_t j = 0; j < GNO_GT_SLICE_WORDS; j++) {
                        acc ^= mix64(((uint64_t)a << 48) | ((uint64_t)pm->desc.cap_id << 32) | (uint64_t)(pm->desc.base_key + j)) ^ user_rx_buf[j];
                    }
                    ipc_xor ^= acc;
                }
            }
            t_ipc += (now_us() - ti0);
        }

        uint32_t n = w->p1_len[a];
        uint32_t epoch_len = n / GNO_GT_NUM_CKPTS;
        if (epoch_len < GNO_GT_TX_BATCH) epoch_len = GNO_GT_TX_BATCH;
        uint32_t next_ckpt = epoch_len;
        uint32_t ckpts_done = 0;

        for (uint32_t base = 0, tx = 0; base < n; base += GNO_GT_TX_BATCH, tx++) {
            uint32_t end = base + GNO_GT_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V72Op *op = &w->p1_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_GT_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_GT_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_GT_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_GT_PAGE_BYTES);
                            asid_pages[a][pg] = np;
                            asid_owned[a][pg] = 1u;
                        }
                        undo[ulen].pg = pg; undo[ulen].off = off; undo[ulen].old_v = asid_pages[a][pg][off];
                        ulen++;
                        asid_pages[a][pg][off] = op->val;
                        asid_dirty_pg[a][pg] = 1u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ asid_pages[a][pg][off];
                }
            }
            if ((tx % 10u) == 3u) {
                for (int u = (int)ulen - 1; u >= 0; u--) asid_pages[a][undo[u].pg][undo[u].off] = undo[u].old_v;
                abort_w += ulen;
            } else {
                comm_w += ulen;
            }
            if (ckpts_done < GNO_GT_NUM_CKPTS && (end >= next_ckpt || end == n)) {
                double tc0 = now_us();
                for (uint32_t p = 0; p < GNO_GT_NUM_PAGES; p++) {
                    if (asid_dirty_pg[a][p] || (a >= GNO_GT_GEN1_END && asid_owned[a][p])) {
                        if (!ckpt_img[a][p]) ckpt_img[a][p] = (uint64_t *)malloc(GNO_GT_PAGE_BYTES);
                        memcpy(ckpt_img[a][p], asid_pages[a][p], GNO_GT_PAGE_BYTES);
                        written_b += GNO_GT_PAGE_BYTES;
                    }
                }
                t_ckpt += (now_us() - tc0);
                ckpts_done++; next_ckpt += epoch_len;
            }
        }
    }

    double tr0 = now_us();
    uint64_t rec_xor = 0;
    for (uint32_t a = 1; a < GNO_GT_NUM_ASIDS; a++) {
        uint32_t parent = (a >= GNO_GT_GEN1_END) ? (1u + (a - GNO_GT_GEN1_END) / 2u) : a;
        for (uint32_t p = 0; p < GNO_GT_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) retained_b += GNO_GT_PAGE_BYTES;
            const uint64_t *src = ckpt_img[a][p] ? ckpt_img[a][p] : gen1_fork_pages[parent][p];
            for (uint32_t s = 0; s < 4u; s++) {
                uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                uint32_t rk = (p << 9) | off;
                rec_xor ^= mix64(((uint64_t)a << 32) | rk) ^ src[off];
            }
        }
    }
    t_rec = now_us() - tr0;

    for (uint32_t i = 0; i < alloc_cnt; i++) free(alloc_pages[i]);
    free(alloc_pages);
    for (uint32_t a = 1; a < GNO_GT_NUM_ASIDS; a++) {
        for (uint32_t p = 0; p < GNO_GT_NUM_PAGES; p++) if (ckpt_img[a][p]) free(ckpt_img[a][p]);
    }
    for (uint32_t c = GNO_GT_GEN1_END; c < GNO_GT_NUM_ASIDS; c++) free(pipe_buf[c]);
    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) free(caps[a]);

    double elapsed = now_us() - t0;
    double exec_only = elapsed - t_rec - t_ipc - t_ckpt;
    if (exec_only < 0.0) exec_only = 0.0;
    memset(res, 0, sizeof(*res));
    res->mode = GNO_GT_MODE_POSIX;
    res->workers_used = 1u;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->elapsed_us = elapsed;
    res->exec_us = exec_only;
    res->ipc_us = t_ipc;
    res->ckpt_us = t_ckpt;
    res->recover_us = t_rec;
    res->m_ops_per_sec = (elapsed > 0.0) ? ((double)w->n_ops / elapsed) : 0.0;
    res->read_xor_64 = read_xor;
    res->ipc_xor_64 = ipc_xor;
    res->recovered_xor_64 = rec_xor;
    res->retained_bytes = retained_b;
    res->written_bytes = written_b;
    res->ipc_payload_copied_bytes = ipc_copied;
    res->ipc_msgs_committed = ipc_comm;
    res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_fault_cnt;
    res->fault_cnt = fault_cnt;
    res->committed_writes = comm_w;
    res->aborted_writes = abort_w;
}

typedef struct __attribute__((aligned(64))) {
    uint64_t vals[GNO_GT_WORDS_PER_PAGE];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
    uint32_t _pad[14];
} DensePage72;
_Static_assert(sizeof(DensePage72) % 64u == 0u, "DensePage72 must be 64-byte aligned");

typedef struct {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
} ExecMeta72;
