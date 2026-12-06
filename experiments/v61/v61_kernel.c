/* GPU-Native OS v6.1 Kernel (`GNO-PIPE16`):
 *   - 256B Cache-Line-Aligned 16-Way SIMD16 Bucket (`Bucket16_61`, AVX-512F `_mm512_cmpeq_epi32_mask`,
 *     key_gen[16] = 64B = 1 x86 cache line = 2 GPU L2 sectors) + 128B 8-Way (`Bucket8_61`,
 *     AVX-512VL `_mm256_cmpeq_epi32_mask`, key_gen[8] = 32B = 1 GPU L2 sector) for controlled
 *     in-binary ablation (`bucket_way in {8, 16}`) in the exact same 512 KiB arena footprint.
 *   - Software-Pipelined Prefetch (`prefetch_dist in {0, 4, 8}`) across Phase 0, Phase 1, and
 *     Recovery replay loops (loop-hoisted; zero overhead when prefetch_dist == 0), with adaptive
 *     dense-skip gating (`emeta[rk >> 9].dense_idx_p1 != 0`).
 *   - Branchless Dense-Page Fast-Path eliminating hot-overwrite cold-branch hints & bitmap branches.
 *   - Square-Root Scale-Invariant Effective Promotion Threshold (`tau_eff = clamp(tau0 * sqrt(N/N_ref), 4, 32)`).
 *   - 4x ILP Unrolled Recovery Verification (`rec_verify_page4_ilp4`).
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
#if defined(__AVX512F__) || defined(__AVX512VL__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
#include "kernel_abi_v61.h"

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

static inline uint64_t xor_slice64_ilp4(uint64_t key_hi, uint32_t base_key, const uint64_t *vals) {
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint32_t j = 0; j < GNO_PIPE16_SLICE_WORDS; j += 4u) {
        a0 ^= mix64(key_hi | (uint64_t)(base_key + j))      ^ vals[j];
        a1 ^= mix64(key_hi | (uint64_t)(base_key + j + 1u)) ^ vals[j + 1u];
        a2 ^= mix64(key_hi | (uint64_t)(base_key + j + 2u)) ^ vals[j + 2u];
        a3 ^= mix64(key_hi | (uint64_t)(base_key + j + 3u)) ^ vals[j + 3u];
    }
    return (a0 ^ a1) ^ (a2 ^ a3);
}

static inline uint64_t rec_verify_page4_ilp4(uint32_t a, uint32_t p, const uint64_t *vals) {
    uint64_t base_k = ((uint64_t)a << 32) | ((uint64_t)p << 9);
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (o0 + 113u) & 511u;
    uint32_t o2 = (o0 + 226u) & 511u;
    uint32_t o3 = (o0 + 339u) & 511u;
    uint64_t r0 = mix64(base_k | o0) ^ vals[o0];
    uint64_t r1 = mix64(base_k | o1) ^ vals[o1];
    uint64_t r2 = mix64(base_k | o2) ^ vals[o2];
    uint64_t r3 = mix64(base_k | o3) ^ vals[o3];
    return (r0 ^ r1) ^ (r2 ^ r3);
}

static inline uint32_t hash_bucket_v61(uint32_t k, uint32_t b_mask, uint32_t hfn, const int is_w16) {
    uint32_t x = k;
    if (__builtin_expect(hfn == 0u, 1)) {
        return ((x * 2654435761u) >> (is_w16 ? 4u : 3u)) & b_mask;
    } else if (hfn == 1u) {
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = (x >> 16) ^ x;
        return x & b_mask;
    } else {
        uint32_t h = 2166136261u ^ x;
        h *= 16777619u;
        h ^= (h >> 13);
        return h & b_mask;
    }
}

static inline uint32_t scale_promote_thresh_v61(uint32_t tau0, uint32_t n_ops) {
    if (tau0 > 32u || n_ops >= 184320u) return tau0;
    uint32_t eff = (uint32_t)((double)tau0 * sqrt((double)n_ops / 184320.0));
    if (eff < 4u) eff = 4u;
    if (eff > 32u) eff = 32u;
    return eff;
}

static inline int should_promote_v61(uint32_t pg_dirty, uint32_t total_dirty,
                                     uint32_t active_pages, uint32_t d_min, uint32_t skew_mult) {
    if (pg_dirty < d_min) return 0;
    if (skew_mult == 0u) return 1;
    uint64_t eff_dirty = total_dirty;
    uint64_t active_floor = (uint64_t)active_pages * 4ULL;
    if (active_floor > eff_dirty) eff_dirty = active_floor;
    if (eff_dirty == 0ULL) eff_dirty = 1ULL;
    uint64_t lhs = (uint64_t)pg_dirty * (uint64_t)GNO_PIPE16_NUM_PAGES;
    uint64_t rhs = (uint64_t)skew_mult * eff_dirty;
    return lhs >= rhs;
}

typedef struct {
    uint32_t asid;
    uint32_t op;
    uint32_t raw_key;
    uint64_t val;
} V61Op;

typedef struct {
    V61Op    *p0_ops[GNO_PIPE16_GEN1_END];
    uint32_t  p0_len[GNO_PIPE16_GEN1_END];
    V61Op    *p1_ops[GNO_PIPE16_NUM_ASIDS];
    uint32_t  p1_len[GNO_PIPE16_NUM_ASIDS];
    uint64_t *root_pages[GNO_PIPE16_NUM_PAGES];
    uint8_t   page_perms[GNO_PIPE16_NUM_PAGES];
    uint32_t  n_ops;
    uint32_t  regime;
    uint32_t  seed;
} V61Workload;

static void build_workload_v61(V61Workload *w, uint32_t n_ops, uint32_t regime, uint32_t seed) {
    memset(w, 0, sizeof(*w));
    if (n_ops < 960u) n_ops = 960u;
    n_ops = (n_ops / 960u) * 960u;
    w->n_ops = n_ops;
    w->regime = regime;
    w->seed = seed;

    uint64_t rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)regime << 32) ^ 0xA5A5A5A5ULL;
    for (uint32_t p = 0; p < GNO_PIPE16_NUM_PAGES; p++) {
        w->root_pages[p] = (uint64_t *)malloc(GNO_PIPE16_WORDS_PER_PAGE * sizeof(uint64_t));
        uint8_t perm = (uint8_t)(GNO_PIPE16_PERM_PRESENT | GNO_PIPE16_PERM_R | GNO_PIPE16_PERM_W);
        if ((p & 31u) == 31u) perm = (uint8_t)(GNO_PIPE16_PERM_PRESENT | GNO_PIPE16_PERM_R);
        w->page_perms[p] = perm;
        for (uint32_t j = 0; j < GNO_PIPE16_WORDS_PER_PAGE; j++) {
            w->root_pages[p][j] = mix64((((uint64_t)p << 16) | j) ^ (uint64_t)seed);
        }
    }

    uint32_t p0_total = n_ops / 3u;
    uint32_t p1_total = n_ops - p0_total;
    uint32_t p0_per = p0_total / 5u;
    uint32_t p1_per = p1_total / 15u;

    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) {
        w->p0_len[a] = p0_per;
        w->p0_ops[a] = (V61Op *)malloc(p0_per * sizeof(V61Op));
        for (uint32_t i = 0; i < p0_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_PIPE16_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_PIPE16_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 16u) % (GNO_PIPE16_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 12u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 512u : 24u;
                uint32_t base_pg = (a * 37u) % (GNO_PIPE16_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_PIPE16_WORDS_PER_PAGE : 96u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p0_ops[a][i].asid = a;
            w->p0_ops[a][i].op = is_write ? GNO_PIPE16_OP_WRITE : GNO_PIPE16_OP_READ;
            w->p0_ops[a][i].raw_key = (pg << 9) | off;
            w->p0_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ i);
        }
    }

    for (uint32_t a = 1; a < GNO_PIPE16_NUM_ASIDS; a++) {
        w->p1_len[a] = p1_per;
        w->p1_ops[a] = (V61Op *)malloc(p1_per * sizeof(V61Op));
        for (uint32_t i = 0; i < p1_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_PIPE16_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_PIPE16_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 19u) % (GNO_PIPE16_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 8u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 400u : 16u;
                uint32_t base_pg = (a * 29u) % (GNO_PIPE16_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_PIPE16_WORDS_PER_PAGE : 80u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p1_ops[a][i].asid = a;
            w->p1_ops[a][i].op = is_write ? GNO_PIPE16_OP_WRITE : GNO_PIPE16_OP_READ;
            w->p1_ops[a][i].raw_key = (pg << 9) | off;
            w->p1_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ (i + 0x10000u));
        }
    }
}

static void free_workload_v61(V61Workload *w) {
    for (uint32_t p = 0; p < GNO_PIPE16_NUM_PAGES; p++) free(w->root_pages[p]);
    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) free(w->p0_ops[a]);
    for (uint32_t a = 1; a < GNO_PIPE16_NUM_ASIDS; a++) free(w->p1_ops[a]);
}

static inline uint32_t derive_ipc_base_key61(const V61Op *tx_ops, uint32_t tx_len, uint32_t msg_k) {
    uint32_t rk = tx_ops[(msg_k * 13u) % tx_len].raw_key;
    uint32_t pg = rk >> 9;
    uint32_t off = (rk & 511u) & ~(GNO_PIPE16_SLICE_WORDS - 1u);
    return (pg << 9) | off;
}

typedef struct {
    GnoPipe16IpcDesc desc;
    uint64_t         payload[GNO_PIPE16_SLICE_WORDS];
} PosixMsg61;

static void run_posix_v61(const V61Workload *w, GnoPipe16BenchResult *res) {
    double t0 = now_us();
    double t_ipc = 0.0, t_ckpt = 0.0, t_rec = 0.0;

    uint64_t *asid_pages[GNO_PIPE16_NUM_ASIDS][GNO_PIPE16_NUM_PAGES];
    uint64_t *gen1_fork_pages[GNO_PIPE16_GEN1_END][GNO_PIPE16_NUM_PAGES];
    uint8_t   asid_owned[GNO_PIPE16_NUM_ASIDS][GNO_PIPE16_NUM_PAGES];
    uint8_t   asid_dirty_pg[GNO_PIPE16_NUM_ASIDS][GNO_PIPE16_NUM_PAGES];
    uint64_t **alloc_pages = (uint64_t **)malloc((GNO_PIPE16_NUM_ASIDS * GNO_PIPE16_NUM_PAGES * 2u) * sizeof(uint64_t *));
    uint32_t   alloc_cnt = 0;
    memset(asid_pages, 0, sizeof(asid_pages));
    memset(gen1_fork_pages, 0, sizeof(gen1_fork_pages));
    memset(asid_owned, 0, sizeof(asid_owned));
    memset(asid_dirty_pg, 0, sizeof(asid_dirty_pg));

    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) {
        for (uint32_t p = 0; p < GNO_PIPE16_NUM_PAGES; p++) asid_pages[a][p] = w->root_pages[p];
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_PIPE16_TX_BATCH - 1u) / GNO_PIPE16_TX_BATCH;
    uint32_t max_msgs_per_child = max_tx_p0 * 2u + 8u;
    PosixMsg61 *pipe_buf[GNO_PIPE16_NUM_ASIDS];
    uint32_t    pipe_cnt[GNO_PIPE16_NUM_ASIDS];
    memset(pipe_buf, 0, sizeof(pipe_buf));
    memset(pipe_cnt, 0, sizeof(pipe_cnt));
    for (uint32_t c = GNO_PIPE16_GEN1_END; c < GNO_PIPE16_NUM_ASIDS; c++) {
        pipe_buf[c] = (PosixMsg61 *)malloc(max_msgs_per_child * sizeof(PosixMsg61));
    }

    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    GnoPipe16CapEntry *caps[GNO_PIPE16_GEN1_END];
    uint32_t           cap_cnt[GNO_PIPE16_GEN1_END];
    memset(caps, 0, sizeof(caps));
    memset(cap_cnt, 0, sizeof(cap_cnt));
    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) {
        caps[a] = (GnoPipe16CapEntry *)malloc(max_caps * sizeof(GnoPipe16CapEntry));
    }

    uint64_t read_xor = 0, ipc_xor = 0, fault_cnt = 0, cap_fault_cnt = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, ipc_copied = 0;

    typedef struct { uint32_t pg; uint32_t off; uint64_t old_v; } UndoRec;
    UndoRec undo[GNO_PIPE16_TX_BATCH];

    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) {
        uint32_t n = w->p0_len[a];
        uint32_t c0 = 6u + 2u * (a - 1u);
        uint32_t c1 = c0 + 1u;
        uint32_t msg_seq = 0;
        for (uint32_t base = 0, tx = 0; base < n; base += GNO_PIPE16_TX_BATCH, tx++) {
            uint32_t end = base + GNO_PIPE16_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V61Op *op = &w->p0_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_PIPE16_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_PIPE16_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_PIPE16_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_PIPE16_PAGE_BYTES);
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
                    uint32_t bk = derive_ipc_base_key61(&w->p0_ops[a][base], end - base, m);
                    uint32_t cid = cap_cnt[a]++;
                    uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_PIPE16_CAP_CONSUME : (GNO_PIPE16_CAP_R | GNO_PIPE16_CAP_CONSUME);
                    uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                    caps[a][cid].owner_asid = a; caps[a][cid].base_key = bk;
                    caps[a][cid].slice_words = GNO_PIPE16_SLICE_WORDS; caps[a][cid].perms = perms;
                    caps[a][cid].gen_tag = gtag; caps[a][cid].revoked = 0u;

                    PosixMsg61 *pm = &pipe_buf[dst][pipe_cnt[dst]++];
                    pm->desc.cap_id = cid; pm->desc.sender_asid = a; pm->desc.base_key = bk;
                    pm->desc.slice_words = GNO_PIPE16_SLICE_WORDS; pm->desc.gen_tag = gtag;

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
                    PosixMsg61 *pm = &pipe_buf[dst][m];
                    uint32_t pg = pm->desc.base_key >> 9;
                    uint32_t off = pm->desc.base_key & 511u;
                    memcpy(pm->payload, &asid_pages[a][pg][off], GNO_PIPE16_SLICE_WORDS * sizeof(uint64_t));
                    ipc_copied += GNO_PIPE16_SLICE_WORDS * sizeof(uint64_t);
                }
            }
            t_ipc += (now_us() - ti0);
        }
        for (uint32_t p = 0; p < GNO_PIPE16_NUM_PAGES; p++) {
            gen1_fork_pages[a][p] = asid_pages[a][p];
            asid_pages[c0][p] = asid_pages[a][p];
            asid_pages[c1][p] = asid_pages[a][p];
            asid_owned[a][p] = 0u; asid_dirty_pg[a][p] = 0u;
        }
    }

    uint64_t *ckpt_img[GNO_PIPE16_NUM_ASIDS][GNO_PIPE16_NUM_PAGES];
    memset(ckpt_img, 0, sizeof(ckpt_img));
    uint64_t retained_b = 0, written_b = 0;

    for (uint32_t a = 1; a < GNO_PIPE16_NUM_ASIDS; a++) {
        if (a >= GNO_PIPE16_GEN1_END) {
            double ti0 = now_us();
            uint64_t user_rx_buf[GNO_PIPE16_SLICE_WORDS];
            for (uint32_t m = 0; m < pipe_cnt[a]; m++) {
                const PosixMsg61 *pm = &pipe_buf[a][m];
                const GnoPipe16CapEntry *ce = &caps[pm->desc.sender_asid][pm->desc.cap_id];
                memcpy(user_rx_buf, pm->payload, GNO_PIPE16_SLICE_WORDS * sizeof(uint64_t));
                ipc_copied += GNO_PIPE16_SLICE_WORDS * sizeof(uint64_t);
                if (ce->revoked || ce->gen_tag != pm->desc.gen_tag || !(ce->perms & GNO_PIPE16_CAP_R)) {
                    cap_fault_cnt++;
                } else {
                    uint64_t acc = 0;
                    for (uint32_t j = 0; j < GNO_PIPE16_SLICE_WORDS; j++) {
                        acc ^= mix64(((uint64_t)a << 48) | ((uint64_t)pm->desc.cap_id << 32) | (uint64_t)(pm->desc.base_key + j)) ^ user_rx_buf[j];
                    }
                    ipc_xor ^= acc;
                }
            }
            t_ipc += (now_us() - ti0);
        }

        uint32_t n = w->p1_len[a];
        uint32_t epoch_len = n / GNO_PIPE16_NUM_CKPTS;
        if (epoch_len < GNO_PIPE16_TX_BATCH) epoch_len = GNO_PIPE16_TX_BATCH;
        uint32_t next_ckpt = epoch_len;
        uint32_t ckpts_done = 0;

        for (uint32_t base = 0, tx = 0; base < n; base += GNO_PIPE16_TX_BATCH, tx++) {
            uint32_t end = base + GNO_PIPE16_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V61Op *op = &w->p1_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_PIPE16_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_PIPE16_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_PIPE16_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_PIPE16_PAGE_BYTES);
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
            if (ckpts_done < GNO_PIPE16_NUM_CKPTS && (end >= next_ckpt || end == n)) {
                double tc0 = now_us();
                for (uint32_t p = 0; p < GNO_PIPE16_NUM_PAGES; p++) {
                    if (asid_dirty_pg[a][p] || (a >= GNO_PIPE16_GEN1_END && asid_owned[a][p])) {
                        if (!ckpt_img[a][p]) ckpt_img[a][p] = (uint64_t *)malloc(GNO_PIPE16_PAGE_BYTES);
                        memcpy(ckpt_img[a][p], asid_pages[a][p], GNO_PIPE16_PAGE_BYTES);
                        written_b += GNO_PIPE16_PAGE_BYTES;
                    }
                }
                t_ckpt += (now_us() - tc0);
                ckpts_done++; next_ckpt += epoch_len;
            }
        }
    }

    double tr0 = now_us();
    uint64_t rec_xor = 0;
    for (uint32_t a = 1; a < GNO_PIPE16_NUM_ASIDS; a++) {
        uint32_t parent = (a >= GNO_PIPE16_GEN1_END) ? (1u + (a - GNO_PIPE16_GEN1_END) / 2u) : a;
        for (uint32_t p = 0; p < GNO_PIPE16_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) retained_b += GNO_PIPE16_PAGE_BYTES;
            const uint64_t *src = ckpt_img[a][p] ? ckpt_img[a][p] : gen1_fork_pages[parent][p];
            rec_xor ^= rec_verify_page4_ilp4(a, p, src);
        }
    }
    t_rec = now_us() - tr0;

    for (uint32_t i = 0; i < alloc_cnt; i++) free(alloc_pages[i]);
    free(alloc_pages);
    for (uint32_t a = 1; a < GNO_PIPE16_NUM_ASIDS; a++) {
        for (uint32_t p = 0; p < GNO_PIPE16_NUM_PAGES; p++) if (ckpt_img[a][p]) free(ckpt_img[a][p]);
    }
    for (uint32_t c = GNO_PIPE16_GEN1_END; c < GNO_PIPE16_NUM_ASIDS; c++) free(pipe_buf[c]);
    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) free(caps[a]);

    double elapsed = now_us() - t0;
    double exec_only = elapsed - t_rec - t_ipc - t_ckpt;
    if (exec_only < 0.0) exec_only = 0.0;
    memset(res, 0, sizeof(*res));
    res->mode = GNO_PIPE16_MODE_POSIX;
    res->workers_used = 1u;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->bucket_way_used = 0u;
    res->prefetch_dist_used = 0u;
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

typedef struct {
    uint64_t vals[GNO_PIPE16_WORDS_PER_PAGE];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
} DensePage61;

typedef struct {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
} ExecMeta61;

#define PACKED61_BITS           15u
#define PACKED61_CAP            (1u << PACKED61_BITS)
#define PACKED61_NUM_BUCKETS8   (PACKED61_CAP >> 3u)
#define PACKED61_NUM_BUCKETS16  (PACKED61_CAP >> 4u)

typedef struct __attribute__((aligned(128))) {
    uint32_t key_gen[8];
    uint32_t epoch_stamp[8];
    uint64_t val[8];
} Bucket8_61;

typedef struct __attribute__((aligned(128))) {
    uint32_t key_gen[16];     /* 64 B = 1 x86 cache line = 2 GPU L2 sectors */
    uint32_t epoch_stamp[16]; /* 64 B = completes 1st 128B L1 line */
    uint64_t val[16];         /* 128 B = dedicated 2nd 128B L1 line */
} Bucket16_61;

_Static_assert(sizeof(Bucket8_61)  == 128u, "Bucket8_61 must be 128 bytes");
_Static_assert(sizeof(Bucket16_61) == 256u, "Bucket16_61 must be 256 bytes");

typedef struct {
    void        *bucket_mem;  /* 512 KiB 128B-aligned: Bucket8_61* or Bucket16_61* */
    DensePage61 *dense_pool;
    uint32_t     gen_hi;
    uint32_t     gen;
    uint32_t     epoch_gen;
    uint32_t     bucket_mask;
    uint32_t     hfn;
    uint32_t     use_quad;
    uint32_t     is_w16;      /* 0 = 8-way (128B), 1 = 16-way (256B) */
    uint32_t     dense_cnt;
    uint32_t     count;
    uint32_t     epoch_cnt;
    uint32_t    *dirty_slots;
    uint32_t    *epoch_slots;
    uint32_t     total_dirty_est;
    uint32_t     promote_thresh;
    uint32_t     skew_mult;
    uint32_t     touched_cnt;
    uint64_t     page_dirty_bm[GNO_PIPE16_NUM_PAGES / 64u];
    uint64_t     dense_bm[GNO_PIPE16_NUM_PAGES / 64u];

    uint64_t     pages_promoted;
    uint64_t     sparse_resets;
    uint64_t     gen_wraps;
    uint64_t     bucket_overflows;
    uint32_t     max_pg_dirty;
    uint32_t     max_epoch_pg_dirty;
    uint32_t     active_pages;
    uint64_t     sector_bm[GNO_PIPE16_NUM_PAGES];
    ExecMeta61   emeta[GNO_PIPE16_NUM_PAGES];
    uint16_t     touched_pages[GNO_PIPE16_NUM_PAGES];
    uint16_t     dense_list[GNO_PIPE16_MAX_DENSE_POOL];
} PackedArena61;

static void pa61_init(PackedArena61 *a) {
    memset(a, 0, sizeof(*a));
    void *mem = NULL;
    size_t bbytes = (size_t)PACKED61_NUM_BUCKETS16 * sizeof(Bucket16_61);
    if (posix_memalign(&mem, 128u, bbytes) != 0 || mem == NULL) abort();
    memset(mem, 0, bbytes);
    a->bucket_mem = mem;
    a->dirty_slots = (uint32_t *)malloc(PACKED61_CAP * sizeof(uint32_t));
    a->epoch_slots = (uint32_t *)malloc(PACKED61_CAP * sizeof(uint32_t));
    a->dense_pool = (DensePage61 *)malloc(GNO_PIPE16_MAX_DENSE_POOL * sizeof(DensePage61));
    a->gen = 1u;
    a->gen_hi = 1u << GNO_PIPE16_KEY_BITS;
    a->epoch_gen = 1u;
}

static void pa61_free(PackedArena61 *a) {
    free(a->bucket_mem); free(a->dirty_slots);
    free(a->epoch_slots); free(a->dense_pool);
    memset(a, 0, sizeof(*a));
}

static inline void pa61_reset(PackedArena61 *a, uint32_t hfn, uint32_t expected_recs,
                              uint32_t promote_thresh, uint32_t skew_mult,
                              uint32_t load_factor_pct, uint32_t use_quad, uint32_t is_w16) {
    if (a->is_w16 != is_w16) {
        memset(a->bucket_mem, 0, (size_t)PACKED61_NUM_BUCKETS16 * sizeof(Bucket16_61));
        a->is_w16 = is_w16;
        a->gen = 1u;
        a->epoch_gen = 1u;
    } else {
        a->gen++;
        if (a->gen > GNO_PIPE16_GEN_MAX) {
            if (is_w16) {
                Bucket16_61 *b16 = (Bucket16_61 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED61_NUM_BUCKETS16; i++) memset(b16[i].key_gen, 0, sizeof(b16[i].key_gen));
            } else {
                Bucket8_61 *b8 = (Bucket8_61 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED61_NUM_BUCKETS8; i++) memset(b8[i].key_gen, 0, sizeof(b8[i].key_gen));
            }
            a->gen = 1u;
            a->gen_wraps++;
        }
        a->epoch_gen++;
        if (a->epoch_gen == 0u) {
            if (is_w16) {
                Bucket16_61 *b16 = (Bucket16_61 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED61_NUM_BUCKETS16; i++) memset(b16[i].epoch_stamp, 0, sizeof(b16[i].epoch_stamp));
            } else {
                Bucket8_61 *b8 = (Bucket8_61 *)a->bucket_mem;
                for (uint32_t i = 0; i < PACKED61_NUM_BUCKETS8; i++) memset(b8[i].epoch_stamp, 0, sizeof(b8[i].epoch_stamp));
            }
            a->epoch_gen = 1u;
        }
    }
    a->gen_hi = a->gen << GNO_PIPE16_KEY_BITS;
    a->hfn = hfn;
    a->use_quad = use_quad;
    a->promote_thresh = promote_thresh;
    a->skew_mult = skew_mult;
    a->count = 0;
    a->epoch_cnt = 0;
    a->total_dirty_est = 0;
    a->pages_promoted = 0;
    a->max_pg_dirty = 0;
    a->max_epoch_pg_dirty = 0;
    a->active_pages = 0;

    double lf = (load_factor_pct >= 25u && load_factor_pct <= 85u) ? ((double)load_factor_pct / 100.0) : 0.80;
    uint32_t need = (uint32_t)((double)(expected_recs + 32u) / lf) + 64u;
    uint32_t cap = 256u;
    while (cap < need && cap < PACKED61_CAP) cap <<= 1;
    a->bucket_mask = is_w16 ? ((cap >> 4u) - 1u) : ((cap >> 3u) - 1u);

    memset(a->page_dirty_bm, 0, sizeof(a->page_dirty_bm));
    memset(a->dense_bm, 0, sizeof(a->dense_bm));

    if (a->touched_cnt < 128u) {
        for (uint32_t i = 0; i < a->touched_cnt; i++) {
            uint32_t pg = a->touched_pages[i];
            a->sector_bm[pg] = 0ULL;
            a->emeta[pg].dirty_cnt = 0u;
            a->emeta[pg].epoch_cnt = 0u;
            a->emeta[pg].dense_idx_p1 = 0u;
        }
        for (uint32_t i = 0; i < a->dense_cnt; i++) {
            a->emeta[a->dense_list[i]].dense_idx_p1 = 0u;
        }
        a->sparse_resets++;
    } else {
        memset(a->sector_bm, 0, sizeof(a->sector_bm));
        memset(a->emeta, 0, sizeof(a->emeta));
    }
    a->dense_cnt = 0;
    a->touched_cnt = 0u;
}

static inline uint32_t pa61_slot_key(const PackedArena61 *a, uint32_t s) {
    if (a->is_w16) {
        return ((const Bucket16_61 *)a->bucket_mem)[s >> 4u].key_gen[s & 15u] & GNO_PIPE16_KEY_MASK;
    } else {
        return ((const Bucket8_61 *)a->bucket_mem)[s >> 3u].key_gen[s & 7u] & GNO_PIPE16_KEY_MASK;
    }
}

static inline uint64_t pa61_slot_val(const PackedArena61 *a, uint32_t s) {
    if (a->is_w16) return ((const Bucket16_61 *)a->bucket_mem)[s >> 4u].val[s & 15u];
    else           return ((const Bucket8_61 *)a->bucket_mem)[s >> 3u].val[s & 7u];
}

static inline uint32_t pa61_slot_epoch(const PackedArena61 *a, uint32_t s) {
    if (a->is_w16) return ((const Bucket16_61 *)a->bucket_mem)[s >> 4u].epoch_stamp[s & 15u];
    else           return ((const Bucket8_61 *)a->bucket_mem)[s >> 3u].epoch_stamp[s & 7u];
}

static inline __attribute__((always_inline)) void pa61_prefetch_op(
    const V61Workload *w, const PackedArena61 *pa, const V61Op *op, const int is_w16
) {
    uint32_t rk = op->raw_key;
    /* Adaptive dense-skip: do not waste hash/load-port cycles prefetching sparse buckets for L1-resident dense pages */
    if (pa->dense_cnt != 0u && pa->emeta[rk >> 9].dense_idx_p1 != 0u) return;
    uint32_t b_idx = hash_bucket_v61(rk, pa->bucket_mask, pa->hfn, is_w16);
    if (op->op == GNO_PIPE16_OP_WRITE) {
        if (is_w16) __builtin_prefetch(&((const Bucket16_61 *)pa->bucket_mem)[b_idx].key_gen[0], 1, 3);
        else        __builtin_prefetch(&((const Bucket8_61 *)pa->bucket_mem)[b_idx].key_gen[0], 1, 3);
    } else {
        if (is_w16) __builtin_prefetch(&((const Bucket16_61 *)pa->bucket_mem)[b_idx].key_gen[0], 0, 3);
        else        __builtin_prefetch(&((const Bucket8_61 *)pa->bucket_mem)[b_idx].key_gen[0], 0, 3);
        __builtin_prefetch(&w->root_pages[rk >> 9][rk & 511u], 0, 3);
    }
}

static inline __attribute__((always_inline)) int pa61_sparse_probe_impl(
    const PackedArena61 *a, uint32_t rk, uint64_t *out_val, const int is_w16, const int is_quad
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v61(rk, b_mask, a->hfn, is_w16);
    uint32_t step = 1u;

    if (is_w16) {
        const Bucket16_61 *buckets = (const Bucket16_61 *)a->bucket_mem;
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            const Bucket16_61 *b = &buckets[b_idx];
            __m512i v_kg = _mm512_load_si512((const void *)b->key_gen);
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask16)0xFFFFu, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            const Bucket16_61 *b = &buckets[b_idx];
            __m256i v0 = _mm256_load_si256((const __m256i *)&b->key_gen[0]);
            __m256i v1 = _mm256_load_si256((const __m256i *)&b->key_gen[8]);
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            int hit = h0 | (h1 << 8);
            if (hit) {
                *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            int l0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            int l1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            if (__builtin_expect((l0 | (l1 << 8)) != 0xFFFF, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            const Bucket16_61 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { *out_val = b->val[lane]; return 1; }
                if ((kg & ~GNO_PIPE16_KEY_MASK) != g_hi) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
        const Bucket8_61 *buckets = (const Bucket8_61 *)a->bucket_mem;
#if defined(__AVX512VL__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            const Bucket8_61 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            __mmask8 hit = _mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            __mmask8 live = _mm256_cmpeq_epi32_mask(_mm256_and_si256(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask8)0xFFu, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            const Bucket8_61 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
                return 1;
            }
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) return 0;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            const Bucket8_61 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { *out_val = b->val[lane]; return 1; }
                if ((kg & ~GNO_PIPE16_KEY_MASK) != g_hi) return 0;
            }
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

static inline __attribute__((always_inline)) uint64_t pa61_read_with_parent_impl(
    const V61Workload *w, const PackedArena61 *pa, const PackedArena61 *parent_pa,
    uint32_t rk, uint32_t filter_gran, const int is_w16, const int is_quad, const int parent_quad
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    uint64_t pbit = 1ULL << (pg & 63u);
    uint32_t pword = pg >> 6;
    if (pa) {
        if ((pa->dense_bm[pword] & pbit) != 0ULL) {
            return pa->dense_pool[pa->emeta[pg].dense_idx_p1 - 1u].vals[off];
        }
        int may_hit;
        if (__builtin_expect(filter_gran == GNO_PIPE16_FILTER_SECTOR64, 1)) {
            may_hit = (pa->sector_bm[pg] & (1ULL << (off >> 3))) != 0ULL;
        } else if (filter_gran == GNO_PIPE16_FILTER_LINE128) {
            may_hit = (pa->sector_bm[pg] & (1ULL << (off >> 4))) != 0ULL;
        } else {
            may_hit = (pa->page_dirty_bm[pword] & pbit) != 0ULL;
        }
        if (may_hit) {
            uint64_t v = 0;
            if (pa61_sparse_probe_impl(pa, rk, &v, is_w16, is_quad)) return v;
        }
    }
    if (parent_pa) {
        if ((parent_pa->dense_bm[pword] & pbit) != 0ULL) {
            return parent_pa->dense_pool[parent_pa->emeta[pg].dense_idx_p1 - 1u].vals[off];
        }
        int may_hit;
        if (__builtin_expect(filter_gran == GNO_PIPE16_FILTER_SECTOR64, 1)) {
            may_hit = (parent_pa->sector_bm[pg] & (1ULL << (off >> 3))) != 0ULL;
        } else if (filter_gran == GNO_PIPE16_FILTER_LINE128) {
            may_hit = (parent_pa->sector_bm[pg] & (1ULL << (off >> 4))) != 0ULL;
        } else {
            may_hit = (parent_pa->page_dirty_bm[pword] & pbit) != 0ULL;
        }
        if (may_hit) {
            uint64_t v = 0;
            if (pa61_sparse_probe_impl(parent_pa, rk, &v, is_w16, parent_quad)) return v;
        }
    }
    return w->root_pages[pg][off];
}

static void pa61_copy_parent_page(uint64_t *dst_vals, uint32_t pg, const V61Workload *w,
                                  const PackedArena61 *parent_pa) {
    if (parent_pa) {
        uint32_t di = parent_pa->emeta[pg].dense_idx_p1;
        if (di != 0u) {
            memcpy(dst_vals, parent_pa->dense_pool[di - 1u].vals, GNO_PIPE16_PAGE_BYTES);
        } else {
            memcpy(dst_vals, w->root_pages[pg], GNO_PIPE16_PAGE_BYTES);
            if (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                for (uint32_t i = 0; i < parent_pa->count; i++) {
                    uint32_t s = parent_pa->dirty_slots[i];
                    uint32_t rk = pa61_slot_key(parent_pa, s);
                    if ((rk >> 9) == pg) dst_vals[rk & 511u] = pa61_slot_val(parent_pa, s);
                }
            }
        }
    } else {
        memcpy(dst_vals, w->root_pages[pg], GNO_PIPE16_PAGE_BYTES);
    }
}

static void pa61_promote_page(PackedArena61 *a, uint32_t pg, const V61Workload *w,
                              const PackedArena61 *parent_pa) {
    if (a->dense_cnt >= GNO_PIPE16_MAX_DENSE_POOL) return;
    uint32_t idx = a->dense_cnt;
    DensePage61 *dp = &a->dense_pool[idx];
    memset(dp->dirty_bm, 0, sizeof(dp->dirty_bm));
    memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
    dp->dirty_cnt = 0;
    dp->epoch_cnt = 0;

    pa61_copy_parent_page(dp->vals, pg, w, parent_pa);

    uint32_t eg = a->epoch_gen;
    for (uint32_t i = 0; i < a->count; i++) {
        uint32_t s = a->dirty_slots[i];
        uint32_t rk = pa61_slot_key(a, s);
        if ((rk >> 9) == pg) {
            uint32_t off = rk & 511u;
            dp->vals[off] = pa61_slot_val(a, s);
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) { dp->dirty_bm[off >> 6] |= bit; dp->dirty_cnt++; }
            if (pa61_slot_epoch(a, s) == eg && !(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit; dp->epoch_cnt++;
            }
        }
    }
    a->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
    a->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
    a->dense_list[a->dense_cnt++] = (uint16_t)pg;
    a->pages_promoted++;
}

static inline __attribute__((always_inline)) void pa61_record_new_slot(
    PackedArena61 *a, uint32_t pg, uint32_t off, uint32_t slot, ExecMeta61 *em,
    const V61Workload *w, const PackedArena61 *parent_pa, uint32_t filter_gran
) {
    a->dirty_slots[a->count++] = slot;
    a->epoch_slots[a->epoch_cnt++] = slot;
    uint32_t pe = ++em->epoch_cnt;
    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
    uint64_t pbit = 1ULL << (pg & 63u);
    if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
        a->page_dirty_bm[pg >> 6] |= pbit;
        a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
    }
    if (__builtin_expect(filter_gran == GNO_PIPE16_FILTER_SECTOR64, 1)) {
        a->sector_bm[pg] |= (1ULL << (off >> 3));
    } else if (filter_gran == GNO_PIPE16_FILTER_LINE128) {
        a->sector_bm[pg] |= (1ULL << (off >> 4));
    }
    uint32_t pd = ++em->dirty_cnt;
    if (pd == 1u) a->active_pages++;
    a->total_dirty_est++;
    if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
    if (__builtin_expect(should_promote_v61(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult), 0)) {
        pa61_promote_page(a, pg, w, parent_pa);
    }
}

static inline __attribute__((always_inline)) uint32_t pa61_exec_put_impl(
    PackedArena61 *a, uint32_t rk, uint64_t val, const V61Workload *w,
    const PackedArena61 *parent_pa, uint32_t filter_gran,
    int *existed, uint64_t *old_val, const int is_w16, const int is_quad
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    ExecMeta61 *em = &a->emeta[pg];
    uint32_t di = em->dense_idx_p1;
    if (di != 0u) {
        /* Branchless dense-page dirty & epoch bitmask update */
        DensePage61 *dp = &a->dense_pool[di - 1u];
        *existed = 1;
        *old_val = dp->vals[off];
        dp->vals[off] = val;
        uint32_t widx = off >> 6;
        uint64_t bit = 1ULL << (off & 63u);
        uint64_t old_db = dp->dirty_bm[widx];
        uint64_t old_eb = dp->epoch_bm[widx];
        uint32_t new_d = ((old_db & bit) == 0ULL);
        uint32_t new_e = ((old_eb & bit) == 0ULL);
        dp->dirty_bm[widx] = old_db | bit;
        dp->epoch_bm[widx] = old_eb | bit;
        uint32_t dc = dp->dirty_cnt + new_d;
        uint32_t ec = dp->epoch_cnt + new_e;
        dp->dirty_cnt = dc;
        dp->epoch_cnt = ec;
        a->total_dirty_est += new_d;
        if (dc > a->max_pg_dirty) a->max_pg_dirty = dc;
        if (ec > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = ec;
        return UINT32_MAX;
    }

    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t eg = a->epoch_gen;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v61(rk, b_mask, a->hfn, is_w16);
    uint32_t step = 1u;

    if (is_w16) {
        Bucket16_61 *buckets = (Bucket16_61 *)a->bucket_mem;
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            Bucket16_61 *b = &buckets[b_idx];
            __m512i v_kg = _mm512_load_si512((const void *)b->key_gen);
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 4u) | lane;
                *existed = 1;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask16)0xFFFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
                uint32_t slot = (b_idx << 4u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                *existed = 0;
                pa61_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket16_61 *b = &buckets[b_idx];
            __m256i v0 = _mm256_load_si256((const __m256i *)&b->key_gen[0]);
            __m256i v1 = _mm256_load_si256((const __m256i *)&b->key_gen[8]);
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            int hit = h0 | (h1 << 8);
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 4u) | lane;
                *existed = 1;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            int l0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            int l1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            int live = l0 | (l1 << 8);
            if (__builtin_expect(live != 0xFFFF, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFF));
                uint32_t slot = (b_idx << 4u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                *existed = 0;
                pa61_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket16_61 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) {
                    uint32_t slot = (b_idx << 4u) | lane;
                    *existed = 1; *old_val = b->val[lane]; b->val[lane] = val;
                    if (b->epoch_stamp[lane] != eg) {
                        b->epoch_stamp[lane] = eg; a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot;
                }
                if ((kg & ~GNO_PIPE16_KEY_MASK) != g_hi) {
                    uint32_t slot = (b_idx << 4u) | lane;
                    b->key_gen[lane] = target; b->epoch_stamp[lane] = eg; b->val[lane] = val;
                    *existed = 0;
                    pa61_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                    return slot;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
        Bucket8_61 *buckets = (Bucket8_61 *)a->bucket_mem;
#if defined(__AVX512VL__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket8_61 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            __mmask8 hit = _mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 3u) | lane;
                *existed = 1;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            __mmask8 live = _mm256_cmpeq_epi32_mask(_mm256_and_si256(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask8)0xFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFu));
                uint32_t slot = (b_idx << 3u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                *existed = 0;
                pa61_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket8_61 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
                uint32_t slot = (b_idx << 3u) | lane;
                *existed = 1; *old_val = b->val[lane]; b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg; a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
                uint32_t slot = (b_idx << 3u) | lane;
                b->key_gen[lane] = target; b->epoch_stamp[lane] = eg; b->val[lane] = val;
                *existed = 0;
                pa61_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                return slot;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket8_61 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) {
                    uint32_t slot = (b_idx << 3u) | lane;
                    *existed = 1; *old_val = b->val[lane]; b->val[lane] = val;
                    if (b->epoch_stamp[lane] != eg) {
                        b->epoch_stamp[lane] = eg; a->epoch_slots[a->epoch_cnt++] = slot;
                        uint32_t pe = ++em->epoch_cnt;
                        if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                    }
                    return slot;
                }
                if ((kg & ~GNO_PIPE16_KEY_MASK) != g_hi) {
                    uint32_t slot = (b_idx << 3u) | lane;
                    b->key_gen[lane] = target; b->epoch_stamp[lane] = eg; b->val[lane] = val;
                    *existed = 0;
                    pa61_record_new_slot(a, pg, off, slot, em, w, parent_pa, filter_gran);
                    return slot;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

static inline __attribute__((always_inline)) void pa61_rec_put_impl(
    PackedArena61 *a, uint32_t rk, uint64_t val, uint32_t filter_gran, const int is_w16, const int is_quad
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v61(rk, b_mask, a->hfn, is_w16);
    uint32_t step = 1u;

    if (is_w16) {
        Bucket16_61 *buckets = (Bucket16_61 *)a->bucket_mem;
#if defined(__AVX512F__)
        const __m512i v_target = _mm512_set1_epi32((int)target);
        const __m512i v_gmask  = _mm512_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m512i v_ghi    = _mm512_set1_epi32((int)g_hi);
        while (1) {
            Bucket16_61 *b = &buckets[b_idx];
            __m512i v_kg = _mm512_load_si512((const void *)b->key_gen);
            __mmask16 hit = _mm512_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            __mmask16 live = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask16)0xFFFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFFu));
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_PIPE16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_PIPE16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket16_61 *b = &buckets[b_idx];
            __m256i v0 = _mm256_load_si256((const __m256i *)&b->key_gen[0]);
            __m256i v1 = _mm256_load_si256((const __m256i *)&b->key_gen[8]);
            int h0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, v_target)));
            int h1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, v_target)));
            int hit = h0 | (h1 << 8);
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            int l0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v0, v_gmask), v_ghi)));
            int l1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v1, v_gmask), v_ghi)));
            int live = l0 | (l1 << 8);
            if (__builtin_expect(live != 0xFFFF, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFFF));
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_PIPE16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_PIPE16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket16_61 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 16u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { b->val[lane] = val; return; }
                if ((kg & ~GNO_PIPE16_KEY_MASK) != g_hi) {
                    b->key_gen[lane] = target; b->val[lane] = val;
                    uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                    if (filter_gran == GNO_PIPE16_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_PIPE16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    } else {
        Bucket8_61 *buckets = (Bucket8_61 *)a->bucket_mem;
#if defined(__AVX512VL__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket8_61 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            __mmask8 hit = _mm256_cmpeq_epi32_mask(v_kg, v_target);
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            __mmask8 live = _mm256_cmpeq_epi32_mask(_mm256_and_si256(v_kg, v_gmask), v_ghi);
            if (__builtin_expect(live != (__mmask8)0xFFu, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFFu));
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_PIPE16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_PIPE16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#elif defined(__AVX2__)
        const __m256i v_target = _mm256_set1_epi32((int)target);
        const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_PIPE16_KEY_MASK));
        const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
        while (1) {
            Bucket8_61 *b = &buckets[b_idx];
            __m256i v_kg = _mm256_load_si256((const __m256i *)b->key_gen);
            int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
            if (hit) { b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val; return; }
            int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
            if (__builtin_expect(live != 0xFF, 1)) {
                uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
                b->key_gen[lane] = target; b->val[lane] = val;
                uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                if (__builtin_expect(filter_gran == GNO_PIPE16_FILTER_SECTOR64, 1)) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                else if (filter_gran == GNO_PIPE16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                return;
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#else
        while (1) {
            Bucket8_61 *b = &buckets[b_idx];
            for (uint32_t lane = 0; lane < 8u; lane++) {
                uint32_t kg = b->key_gen[lane];
                if (kg == target) { b->val[lane] = val; return; }
                if ((kg & ~GNO_PIPE16_KEY_MASK) != g_hi) {
                    b->key_gen[lane] = target; b->val[lane] = val;
                    uint32_t pg = rk >> 9; uint64_t pbit = 1ULL << (pg & 63u);
                    if (!(a->page_dirty_bm[pg >> 6] & pbit)) { a->page_dirty_bm[pg >> 6] |= pbit; a->touched_pages[a->touched_cnt++] = (uint16_t)pg; }
                    if (filter_gran == GNO_PIPE16_FILTER_SECTOR64) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                    else if (filter_gran == GNO_PIPE16_FILTER_LINE128) a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                    return;
                }
            }
            a->bucket_overflows++;
            if (is_quad) b_idx = (b_idx + step++) & b_mask;
            else         b_idx = (b_idx + 1u) & b_mask;
        }
#endif
    }
}

static inline uint32_t pa61_total_unique_dirty(const PackedArena61 *pa) {
    uint32_t total = 0;
    if (pa->dense_cnt == 0u) return pa->count;
    for (uint32_t i = 0; i < pa->count; i++) {
        uint32_t rk = pa61_slot_key(pa, pa->dirty_slots[i]);
        if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) total++;
    }
    for (uint32_t i = 0; i < pa->dense_cnt; i++) total += pa->dense_pool[i].dirty_cnt;
    return total;
}

typedef struct Pipe16RingSeg {
    GnoPipe16IpcDesc     *descs;
    uint32_t              count;
    struct Pipe16RingSeg *next;
} Pipe16RingSeg;

typedef struct {
    Pipe16RingSeg *head;
    Pipe16RingSeg *tail;
    uint32_t       seg_cap;
} Pipe16Ring;

static void pipe16_ring_init(Pipe16Ring *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    Pipe16RingSeg *s = (Pipe16RingSeg *)calloc(1, sizeof(Pipe16RingSeg));
    s->descs = (GnoPipe16IpcDesc *)malloc(r->seg_cap * sizeof(GnoPipe16IpcDesc));
    r->head = r->tail = s;
}

static inline void pipe16_ring_push(Pipe16Ring *r, const GnoPipe16IpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        Pipe16RingSeg *ns = (Pipe16RingSeg *)calloc(1, sizeof(Pipe16RingSeg));
        ns->descs = (GnoPipe16IpcDesc *)malloc(r->seg_cap * sizeof(GnoPipe16IpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}

static void pipe16_ring_free(Pipe16Ring *r) {
    Pipe16RingSeg *s = r->head;
    while (s) { Pipe16RingSeg *nx = s->next; free(s->descs); free(s); s = nx; }
}

typedef struct { uint32_t raw_key; uint64_t val; } Pipe16CkptRec;
typedef struct { Pipe16CkptRec *recs; uint32_t len; } Pipe16CkptSeg;

typedef struct {
    Pipe16CkptSeg segs[GNO_PIPE16_NUM_CKPTS + 1u];
    uint32_t      num_segs;
    uint32_t      total_recs;
    uint32_t      max_pg_dirty_hint;
    uint32_t      active_pages_hint;
    uint64_t      compactions;
    uint64_t      written_bytes;
} Pipe16CkptChain;

static void pipe16_ckpt_free(Pipe16CkptChain *c) {
    for (uint32_t i = 0; i < c->num_segs; i++) free(c->segs[i].recs);
    c->num_segs = 0; c->total_recs = 0; c->max_pg_dirty_hint = 0; c->active_pages_hint = 0;
}

static void pipe16_ckpt_emit(Pipe16CkptChain *c, PackedArena61 *pa, uint32_t rho_thresh_pct) {
    uint32_t k_unique = 0, k_epoch = 0;
    if (pa->dense_cnt == 0u) {
        k_unique = pa->count;
        k_epoch = pa->epoch_cnt;
    } else {
        for (uint32_t i = 0; i < pa->count; i++) {
            uint32_t rk = pa61_slot_key(pa, pa->dirty_slots[i]);
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_unique++;
        }
        for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
            uint32_t rk = pa61_slot_key(pa, pa->epoch_slots[i]);
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_epoch++;
        }
        for (uint32_t i = 0; i < pa->dense_cnt; i++) {
            DensePage61 *dp = &pa->dense_pool[i];
            k_unique += dp->dirty_cnt;
            k_epoch += dp->epoch_cnt;
        }
    }

    uint32_t prosp = c->total_recs + k_epoch;
    uint32_t rho_pct = (k_unique > 0u) ? (uint32_t)(((uint64_t)prosp * 100ULL) / (uint64_t)k_unique) : 100u;
    int do_compact = (c->total_recs > 0u && rho_pct >= rho_thresh_pct);

    if (do_compact) {
        for (uint32_t i = 0; i < c->num_segs; i++) free(c->segs[i].recs);
        c->num_segs = 0; c->total_recs = 0;
        Pipe16CkptRec *buf = (Pipe16CkptRec *)malloc((k_unique ? k_unique : 1u) * sizeof(Pipe16CkptRec));
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t s = pa->dirty_slots[i];
                buf[idx].raw_key = pa61_slot_key(pa, s);
                buf[idx].val = pa61_slot_val(pa, s);
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t s = pa->dirty_slots[i];
                uint32_t rk = pa61_slot_key(pa, s);
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    buf[idx].raw_key = rk; buf[idx].val = pa61_slot_val(pa, s); idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage61 *dp = &pa->dense_pool[i];
                for (uint32_t b = 0; b < 8u; b++) {
                    uint64_t m = dp->dirty_bm[b];
                    while (m) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(m);
                        uint32_t off = (b << 6) | bit;
                        buf[idx].raw_key = (pg << 9) | off; buf[idx].val = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->segs[0].recs = buf; c->segs[0].len = idx; c->num_segs = 1u; c->total_recs = idx;
        c->max_pg_dirty_hint = pa->max_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->compactions++;
        c->written_bytes += (uint64_t)idx * 16ULL;
    } else {
        Pipe16CkptRec *buf = (Pipe16CkptRec *)malloc((k_epoch ? k_epoch : 1u) * sizeof(Pipe16CkptRec));
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t s = pa->epoch_slots[i];
                buf[idx].raw_key = pa61_slot_key(pa, s);
                buf[idx].val = pa61_slot_val(pa, s);
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t s = pa->epoch_slots[i];
                uint32_t rk = pa61_slot_key(pa, s);
                if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                    buf[idx].raw_key = rk; buf[idx].val = pa61_slot_val(pa, s); idx++;
                }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage61 *dp = &pa->dense_pool[i];
                if (dp->epoch_cnt == 0u) continue;
                for (uint32_t b = 0; b < 8u; b++) {
                    uint64_t m = dp->epoch_bm[b];
                    while (m) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(m);
                        uint32_t off = (b << 6) | bit;
                        buf[idx].raw_key = (pg << 9) | off; buf[idx].val = dp->vals[off]; idx++;
                        m &= (m - 1ULL);
                    }
                }
            }
        }
        c->segs[c->num_segs].recs = buf; c->segs[c->num_segs].len = idx; c->num_segs++;
        c->total_recs += idx;
        c->max_pg_dirty_hint += pa->max_epoch_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->written_bytes += (uint64_t)idx * 16ULL;
    }

    if (pa->epoch_cnt > 0u) {
        pa->epoch_gen++;
        if (pa->epoch_gen == 0u) {
            if (pa->is_w16) {
                Bucket16_61 *b16 = (Bucket16_61 *)pa->bucket_mem;
                for (uint32_t i = 0; i < PACKED61_NUM_BUCKETS16; i++) memset(b16[i].epoch_stamp, 0, sizeof(b16[i].epoch_stamp));
            } else {
                Bucket8_61 *b8 = (Bucket8_61 *)pa->bucket_mem;
                for (uint32_t i = 0; i < PACKED61_NUM_BUCKETS8; i++) memset(b8[i].epoch_stamp, 0, sizeof(b8[i].epoch_stamp));
            }
            pa->epoch_gen = 1u;
        }
        pa->epoch_cnt = 0;
        for (uint32_t i = 0; i < pa->touched_cnt; i++) pa->emeta[pa->touched_pages[i]].epoch_cnt = 0u;
    }
    pa->max_epoch_pg_dirty = 0;
    for (uint32_t i = 0; i < pa->dense_cnt; i++) {
        DensePage61 *dp = &pa->dense_pool[i];
        memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
        dp->epoch_cnt = 0;
    }
}

typedef struct {
    const V61Workload *w;
    GnoPipe16Config    cfg;
    uint32_t           mode;
    uint32_t           filter_gran;
    uint32_t           is_w16;
    uint32_t           pf_dist;
    uint32_t           eff_promote_thresh;
    PackedArena61     *gen1_pa[GNO_PIPE16_GEN1_END];
    GnoPipe16CapEntry *caps[GNO_PIPE16_GEN1_END];
    uint32_t           cap_cnt[GNO_PIPE16_GEN1_END];
    Pipe16Ring         rings[GNO_PIPE16_NUM_ASIDS];
    Pipe16CkptChain    chains[GNO_PIPE16_NUM_ASIDS];

    uint32_t           dag_q[32];
    _Atomic uint32_t   dag_ready[32];
    _Atomic uint32_t   dag_head;
    _Atomic uint32_t   dag_tail;
    _Atomic uint32_t   dag_done;
    _Atomic uint64_t   p0_dirty_sum;
    _Atomic uint64_t   p0_active_pages_sum;
    _Atomic uint32_t   p0_done_cnt;

    _Atomic uint32_t   rec_next_asid;
    uint64_t           asid_rec_xor[GNO_PIPE16_NUM_ASIDS];
    uint64_t           asid_rec_promoted[GNO_PIPE16_NUM_ASIDS];
    uint64_t           asid_pass0_skips[GNO_PIPE16_NUM_ASIDS];
    uint64_t           asid_filter_ipc_skips[GNO_PIPE16_NUM_ASIDS];
    uint64_t           asid_filter_rec_skips[GNO_PIPE16_NUM_ASIDS];
    uint64_t           asid_slot_undos[GNO_PIPE16_NUM_ASIDS];
    uint64_t           asid_adaptive_quad[GNO_PIPE16_NUM_ASIDS];

    uint64_t asid_read_xor[GNO_PIPE16_NUM_ASIDS];
    uint64_t asid_ipc_xor[GNO_PIPE16_NUM_ASIDS];
    uint64_t asid_faults[GNO_PIPE16_NUM_ASIDS];
    uint64_t asid_cap_faults[GNO_PIPE16_NUM_ASIDS];
    uint64_t asid_comm_w[GNO_PIPE16_NUM_ASIDS];
    uint64_t asid_abort_w[GNO_PIPE16_NUM_ASIDS];
    uint64_t asid_ipc_comm[GNO_PIPE16_NUM_ASIDS];
    uint64_t asid_ipc_abort[GNO_PIPE16_NUM_ASIDS];
    uint64_t asid_exec_promoted[GNO_PIPE16_NUM_ASIDS];
    double   asid_ipc_us[GNO_PIPE16_NUM_ASIDS];
    double   asid_ckpt_us[GNO_PIPE16_NUM_ASIDS];
} V61Shared;

static inline uint32_t predict_recs_v61(const V61Shared *sh, uint32_t asid) {
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 2048u;
    double avg_dirty = (double)atomic_load_explicit(&sh->p0_dirty_sum, memory_order_relaxed) / (double)done;
    double ratio = (double)sh->w->p1_len[asid] / (double)(sh->w->p0_len[1] ? sh->w->p0_len[1] : 1u);
    double pred = avg_dirty * pow(ratio > 0.1 ? ratio : 0.1, 0.85) * ((double)sh->cfg.headroom_pct / 100.0);
    return (uint32_t)pred + 64u;
}

static inline uint32_t resolve_quad_v61(const V61Shared *sh) {
    if (sh->cfg.probe_step_mode == GNO_PIPE16_PROBE_LINEAR) return 0u;
    if (sh->cfg.probe_step_mode == GNO_PIPE16_PROBE_QUAD) return 1u;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 0u;
    uint64_t avg_active = atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
    return (avg_active < 640ULL) ? 1u : 0u;
}

static inline void dag_enqueue_v61(V61Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

typedef struct { uint32_t raw_key; uint32_t slot; int existed; uint64_t old_val; } Pipe16Undo;

static inline __attribute__((always_inline)) void exec_phase0_loop_impl(
    V61Shared *sh, uint32_t a, PackedArena61 *pa, const int is_w16, const int is_quad, const int pf_dist
) {
    const V61Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p0_len[a];
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t msg_seq = 0;

    Pipe16Undo undo[GNO_PIPE16_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, slot_undos = 0;
    double t_ipc = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_PIPE16_TX_BATCH, tx++) {
        uint32_t end = base + GNO_PIPE16_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        for (uint32_t i = base; i < end; i++) {
            if (pf_dist > 0 && i + (uint32_t)pf_dist < end) {
                pa61_prefetch_op(w, pa, &w->p0_ops[a][i + (uint32_t)pf_dist], is_w16);
            }
            const V61Op *op = &w->p0_ops[a][i];
            uint32_t pg = op->raw_key >> 9;
            if (op->op == GNO_PIPE16_OP_WRITE) {
                if (__builtin_expect(!(w->page_perms[pg] & GNO_PIPE16_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa61_exec_put_impl(pa, op->raw_key, op->val, w, NULL, fgran, &ex, &ov, is_w16, is_quad);
                    undo[ulen].raw_key = op->raw_key; undo[ulen].slot = slot;
                    undo[ulen].existed = ex; undo[ulen].old_val = ov; ulen++;
                }
            } else {
                uint64_t v = pa61_read_with_parent_impl(w, pa, NULL, op->raw_key, fgran, is_w16, is_quad, 0);
                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9, off = rk & 511u;
                uint64_t rv = undo[u].existed ? undo[u].old_val : w->root_pages[pg][off];
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) pa->dense_pool[di - 1u].vals[off] = rv;
                else {
                    uint32_t s = undo[u].slot;
                    if (is_w16) ((Bucket16_61 *)pa->bucket_mem)[s >> 4u].val[s & 15u] = rv;
                    else        ((Bucket8_61 *)pa->bucket_mem)[s >> 3u].val[s & 7u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen; ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key61(&w->p0_ops[a][base], end - base, m);
                uint32_t cid = sh->cap_cnt[a]++;
                uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_PIPE16_CAP_CONSUME : (GNO_PIPE16_CAP_R | GNO_PIPE16_CAP_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a; sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_PIPE16_SLICE_WORDS; sh->caps[a][cid].perms = perms;
                sh->caps[a][cid].gen_tag = gtag; sh->caps[a][cid].revoked = 0u;
                GnoPipe16IpcDesc d = { cid, a, bk, GNO_PIPE16_SLICE_WORDS, gtag };
                pipe16_ring_push(&sh->rings[dst], &d);
                if ((msg_seq % 16u) == 5u) { sh->caps[a][cid].revoked = 1u; sh->caps[a][cid].gen_tag++; }
                ipc_comm++; msg_seq++;
            }
            t_ipc += (now_us() - ti0);
        }
    }

    sh->asid_read_xor[a] ^= read_xor; sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w; sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos; sh->asid_ipc_comm[a] += ipc_comm;
    sh->asid_ipc_abort[a] += ipc_abort; sh->asid_ipc_us[a] += t_ipc;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
}

static __attribute__((noinline)) void exec_p0_w8_lin_pf0(V61Shared *sh, uint32_t a, PackedArena61 *pa)  { exec_phase0_loop_impl(sh, a, pa, 0, 0, 0); }
static __attribute__((noinline)) void exec_p0_w8_lin_pf4(V61Shared *sh, uint32_t a, PackedArena61 *pa)  { exec_phase0_loop_impl(sh, a, pa, 0, 0, 4); }
static __attribute__((noinline)) void exec_p0_w8_lin_pf8(V61Shared *sh, uint32_t a, PackedArena61 *pa)  { exec_phase0_loop_impl(sh, a, pa, 0, 0, 8); }
static __attribute__((noinline)) void exec_p0_w8_quad_pf0(V61Shared *sh, uint32_t a, PackedArena61 *pa) { exec_phase0_loop_impl(sh, a, pa, 0, 1, 0); }
static __attribute__((noinline)) void exec_p0_w16_lin_pf0(V61Shared *sh, uint32_t a, PackedArena61 *pa) { exec_phase0_loop_impl(sh, a, pa, 1, 0, 0); }
static __attribute__((noinline)) void exec_p0_w16_lin_pf4(V61Shared *sh, uint32_t a, PackedArena61 *pa) { exec_phase0_loop_impl(sh, a, pa, 1, 0, 4); }
static __attribute__((noinline)) void exec_p0_w16_lin_pf8(V61Shared *sh, uint32_t a, PackedArena61 *pa) { exec_phase0_loop_impl(sh, a, pa, 1, 0, 8); }
static __attribute__((noinline)) void exec_p0_w16_quad_pf0(V61Shared *sh, uint32_t a, PackedArena61 *pa){ exec_phase0_loop_impl(sh, a, pa, 1, 1, 0); }

static void exec_phase0_v61(V61Shared *sh, uint32_t a) {
    PackedArena61 *pa = sh->gen1_pa[a];
    uint32_t est_w = (sh->w->p0_len[a] * 60u) / 100u + 64u;
    uint32_t p0_quad = (sh->cfg.probe_step_mode == GNO_PIPE16_PROBE_QUAD) ? 1u : 0u;
    pa61_reset(pa, sh->cfg.hash_fn, est_w, sh->eff_promote_thresh, sh->cfg.skew_mult,
               sh->cfg.load_factor_pct, p0_quad, sh->is_w16);
    if (sh->is_w16) {
        if (p0_quad) exec_p0_w16_quad_pf0(sh, a, pa);
        else if (sh->pf_dist == 4u) exec_p0_w16_lin_pf4(sh, a, pa);
        else if (sh->pf_dist == 8u) exec_p0_w16_lin_pf8(sh, a, pa);
        else exec_p0_w16_lin_pf0(sh, a, pa);
    } else {
        if (p0_quad) exec_p0_w8_quad_pf0(sh, a, pa);
        else if (sh->pf_dist == 4u) exec_p0_w8_lin_pf4(sh, a, pa);
        else if (sh->pf_dist == 8u) exec_p0_w8_lin_pf8(sh, a, pa);
        else exec_p0_w8_lin_pf0(sh, a, pa);
    }

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, pa61_total_unique_dirty(pa), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    uint32_t c0 = 6u + 2u * (a - 1u);
    dag_enqueue_v61(sh, a);
    dag_enqueue_v61(sh, c0);
    dag_enqueue_v61(sh, c0 + 1u);
}

static inline __attribute__((always_inline)) void exec_phase1_tx_loop_impl(
    V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *parent_pa,
    const int is_w16, const int is_quad, const int parent_quad, const int pf_dist
) {
    const V61Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_PIPE16_NUM_CKPTS;
    if (epoch_len < GNO_PIPE16_TX_BATCH) epoch_len = GNO_PIPE16_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;

    Pipe16Undo undo[GNO_PIPE16_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, slot_undos = 0;
    double t_ckpt = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_PIPE16_TX_BATCH, tx++) {
        uint32_t end = base + GNO_PIPE16_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        for (uint32_t i = base; i < end; i++) {
            if (pf_dist > 0 && i + (uint32_t)pf_dist < end) {
                pa61_prefetch_op(w, pa, &w->p1_ops[a][i + (uint32_t)pf_dist], is_w16);
            }
            const V61Op *op = &w->p1_ops[a][i];
            uint32_t pg = op->raw_key >> 9;
            if (op->op == GNO_PIPE16_OP_WRITE) {
                if (__builtin_expect(!(w->page_perms[pg] & GNO_PIPE16_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa61_exec_put_impl(pa, op->raw_key, op->val, w, parent_pa, fgran, &ex, &ov, is_w16, is_quad);
                    undo[ulen].raw_key = op->raw_key; undo[ulen].slot = slot;
                    undo[ulen].existed = ex; undo[ulen].old_val = ov; ulen++;
                }
            } else {
                uint64_t v = pa61_read_with_parent_impl(w, pa, parent_pa, op->raw_key, fgran, is_w16, is_quad, parent_quad);
                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9, off = rk & 511u;
                uint64_t rv = undo[u].existed
                    ? undo[u].old_val
                    : pa61_read_with_parent_impl(w, NULL, parent_pa, rk, fgran, is_w16, is_quad, parent_quad);
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) pa->dense_pool[di - 1u].vals[off] = rv;
                else {
                    uint32_t s = undo[u].slot;
                    if (is_w16) ((Bucket16_61 *)pa->bucket_mem)[s >> 4u].val[s & 15u] = rv;
                    else        ((Bucket8_61 *)pa->bucket_mem)[s >> 3u].val[s & 7u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_PIPE16_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            pipe16_ckpt_emit(&sh->chains[a], pa, sh->cfg.rho_thresh_pct);
            t_ckpt += (now_us() - tc0);
            ckpts_done++; next_ckpt += epoch_len;
        }
    }

    sh->asid_read_xor[a] ^= read_xor; sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w; sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos; sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_ckpt_us[a] += t_ckpt;
}

static __attribute__((noinline)) void exec_p1_w8_ll_pf0(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf4(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 4); }
static __attribute__((noinline)) void exec_p1_w8_ll_pf8(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 8); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf0(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 0); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf4(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 4); }
static __attribute__((noinline)) void exec_p1_w8_ql_pf8(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 0, 8); }
static __attribute__((noinline)) void exec_p1_w8_qq_pf0(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p)  { exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 1, 1, 0); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf0(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 0); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf4(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 4); }
static __attribute__((noinline)) void exec_p1_w16_ll_pf8(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 8); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf0(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 0); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf4(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 4); }
static __attribute__((noinline)) void exec_p1_w16_ql_pf8(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 8); }
static __attribute__((noinline)) void exec_p1_w16_qq_pf0(V61Shared *sh, uint32_t a, PackedArena61 *pa, const PackedArena61 *p) { exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 1, 0); }

static inline __attribute__((always_inline)) void exec_phase1_ipc_impl(
    V61Shared *sh, uint32_t a, const int is_w16
) {
    const V61Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint64_t ipc_xor = 0, cap_faults = 0, ipc_chunks_skipped = 0;
    double ti0 = now_us();

    for (Pipe16RingSeg *seg = sh->rings[a].head; seg; seg = seg->next) {
        for (uint32_t m = 0; m < seg->count; m++) {
            const GnoPipe16IpcDesc *d = &seg->descs[m];
            const GnoPipe16CapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
            if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_PIPE16_CAP_R)) {
                cap_faults++; continue;
            }
            uint64_t acc = 0;
            uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
            uint32_t pg = d->base_key >> 9;
            uint32_t off = d->base_key & 511u;
            const PackedArena61 *spa = sh->gen1_pa[d->sender_asid];
            int sq = spa->use_quad ? 1 : 0;
            if ((spa->dense_bm[pg >> 6] & (1ULL << (pg & 63u))) != 0ULL) {
                uint32_t sdi = spa->emeta[pg].dense_idx_p1;
                acc = xor_slice64_ilp4(key_hi, d->base_key, &spa->dense_pool[sdi - 1u].vals[off]);
            } else if (fgran == GNO_PIPE16_FILTER_SECTOR64) {
                uint32_t sbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 3)) & 0xFFULL);
                const uint64_t *rp = w->root_pages[pg];
                if (sbm == 0u) {
                    ipc_chunks_skipped += 8ULL;
                    acc = xor_slice64_ilp4(key_hi, d->base_key, &rp[off]);
                } else {
                    for (uint32_t c = 0; c < 8u; c++) {
                        uint32_t coff = off + (c << 3);
                        uint32_t cbase = d->base_key + (c << 3);
                        if (!(sbm & (1u << c))) {
                            ipc_chunks_skipped++;
                            uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                            a0 ^= mix64(key_hi | (uint64_t)(cbase + 0u)) ^ rp[coff + 0u];
                            a1 ^= mix64(key_hi | (uint64_t)(cbase + 1u)) ^ rp[coff + 1u];
                            a2 ^= mix64(key_hi | (uint64_t)(cbase + 2u)) ^ rp[coff + 2u];
                            a3 ^= mix64(key_hi | (uint64_t)(cbase + 3u)) ^ rp[coff + 3u];
                            a0 ^= mix64(key_hi | (uint64_t)(cbase + 4u)) ^ rp[coff + 4u];
                            a1 ^= mix64(key_hi | (uint64_t)(cbase + 5u)) ^ rp[coff + 5u];
                            a2 ^= mix64(key_hi | (uint64_t)(cbase + 6u)) ^ rp[coff + 6u];
                            a3 ^= mix64(key_hi | (uint64_t)(cbase + 7u)) ^ rp[coff + 7u];
                            acc ^= (a0 ^ a1) ^ (a2 ^ a3);
                        } else if (sq) {
                            for (uint32_t j = 0; j < 8u; j++) {
                                uint64_t v = 0;
                                if (!pa61_sparse_probe_impl(spa, cbase + j, &v, is_w16, 1)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        } else {
                            for (uint32_t j = 0; j < 8u; j++) {
                                uint64_t v = 0;
                                if (!pa61_sparse_probe_impl(spa, cbase + j, &v, is_w16, 0)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        }
                    }
                }
            } else if (fgran == GNO_PIPE16_FILTER_LINE128) {
                uint32_t lbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 4)) & 0xFULL);
                const uint64_t *rp = w->root_pages[pg];
                if (lbm == 0u) {
                    ipc_chunks_skipped += 4ULL;
                    acc = xor_slice64_ilp4(key_hi, d->base_key, &rp[off]);
                } else {
                    for (uint32_t c = 0; c < 4u; c++) {
                        uint32_t coff = off + (c << 4);
                        uint32_t cbase = d->base_key + (c << 4);
                        if (!(lbm & (1u << c))) {
                            ipc_chunks_skipped++;
                            for (uint32_t j = 0; j < 16u; j++) acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ rp[coff + j];
                        } else if (sq) {
                            for (uint32_t j = 0; j < 16u; j++) {
                                uint64_t v = 0;
                                if (!pa61_sparse_probe_impl(spa, cbase + j, &v, is_w16, 1)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        } else {
                            for (uint32_t j = 0; j < 16u; j++) {
                                uint64_t v = 0;
                                if (!pa61_sparse_probe_impl(spa, cbase + j, &v, is_w16, 0)) v = rp[coff + j];
                                acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                            }
                        }
                    }
                }
            } else if (!(spa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                acc = xor_slice64_ilp4(key_hi, d->base_key, &w->root_pages[pg][off]);
            } else {
                for (uint32_t j = 0; j < GNO_PIPE16_SLICE_WORDS; j++) {
                    uint64_t v = sq
                        ? pa61_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_PIPE16_FILTER_PAGE, is_w16, 0, 1)
                        : pa61_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_PIPE16_FILTER_PAGE, is_w16, 0, 0);
                    acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ v;
                }
            }
            ipc_xor ^= acc;
        }
    }
    sh->asid_ipc_xor[a] ^= ipc_xor; sh->asid_cap_faults[a] += cap_faults;
    sh->asid_filter_ipc_skips[a] += ipc_chunks_skipped; sh->asid_ipc_us[a] += (now_us() - ti0);
}

static __attribute__((noinline)) void exec_p1_ipc_w8(V61Shared *sh, uint32_t a)  { exec_phase1_ipc_impl(sh, a, 0); }
static __attribute__((noinline)) void exec_p1_ipc_w16(V61Shared *sh, uint32_t a) { exec_phase1_ipc_impl(sh, a, 1); }

static void exec_phase1_v61(V61Shared *sh, uint32_t a, PackedArena61 *pa) {
    const V61Workload *w = sh->w;
    uint32_t parent_idx = (a >= GNO_PIPE16_GEN1_END) ? (1u + (a - GNO_PIPE16_GEN1_END) / 2u) : a;
    const PackedArena61 *parent_pa = sh->gen1_pa[parent_idx];
    int p_quad = parent_pa->use_quad ? 1 : 0;

    if (a >= GNO_PIPE16_GEN1_END) {
        if (sh->is_w16) exec_p1_ipc_w16(sh, a);
        else            exec_p1_ipc_w8(sh, a);
    }

    uint32_t expected = predict_recs_v61(sh, a);
    uint32_t safe_exp = expected * 2u;
    uint32_t cap_writes = (w->p1_len[a] * 60u) / 100u + 64u;
    if (safe_exp > cap_writes) safe_exp = cap_writes;
    uint32_t use_quad = resolve_quad_v61(sh);
    if (sh->cfg.probe_step_mode == GNO_PIPE16_PROBE_ADAPTIVE && use_quad) sh->asid_adaptive_quad[a]++;
    pa61_reset(pa, sh->cfg.hash_fn, safe_exp, sh->eff_promote_thresh, sh->cfg.skew_mult,
               sh->cfg.load_factor_pct, use_quad, sh->is_w16);

    if (sh->is_w16) {
        if (!use_quad) {
            if (sh->pf_dist == 4u) exec_p1_w16_ll_pf4(sh, a, pa, parent_pa);
            else if (sh->pf_dist == 8u) exec_p1_w16_ll_pf8(sh, a, pa, parent_pa);
            else exec_p1_w16_ll_pf0(sh, a, pa, parent_pa);
        } else if (!p_quad) {
            if (sh->pf_dist == 4u) exec_p1_w16_ql_pf4(sh, a, pa, parent_pa);
            else if (sh->pf_dist == 8u) exec_p1_w16_ql_pf8(sh, a, pa, parent_pa);
            else exec_p1_w16_ql_pf0(sh, a, pa, parent_pa);
        } else {
            exec_p1_w16_qq_pf0(sh, a, pa, parent_pa);
        }
    } else {
        if (!use_quad) {
            if (sh->pf_dist == 4u) exec_p1_w8_ll_pf4(sh, a, pa, parent_pa);
            else if (sh->pf_dist == 8u) exec_p1_w8_ll_pf8(sh, a, pa, parent_pa);
            else exec_p1_w8_ll_pf0(sh, a, pa, parent_pa);
        } else if (!p_quad) {
            if (sh->pf_dist == 4u) exec_p1_w8_ql_pf4(sh, a, pa, parent_pa);
            else if (sh->pf_dist == 8u) exec_p1_w8_ql_pf8(sh, a, pa, parent_pa);
            else exec_p1_w8_ql_pf0(sh, a, pa, parent_pa);
        } else {
            exec_p1_w8_qq_pf0(sh, a, pa, parent_pa);
        }
    }
}

static void exec_dag_loop_v61(V61Shared *sh, PackedArena61 *pa) {
    const uint32_t total_tasks = 20u;
    while (1) {
        if (atomic_load_explicit(&sh->dag_done, memory_order_acquire) >= total_tasks) break;
        uint32_t head = atomic_load_explicit(&sh->dag_head, memory_order_acquire);
        uint32_t tail = atomic_load_explicit(&sh->dag_tail, memory_order_acquire);
        if (head >= tail) { sched_yield(); continue; }
        if (atomic_compare_exchange_weak_explicit(&sh->dag_head, &head, head + 1u,
                                                  memory_order_acq_rel, memory_order_relaxed)) {
            while (!atomic_load_explicit(&sh->dag_ready[head], memory_order_acquire)) {}
            uint32_t task = sh->dag_q[head];
            if (task & 0x100u) exec_phase0_v61(sh, task & 0xFFu);
            else exec_phase1_v61(sh, task, pa);
            atomic_fetch_add_explicit(&sh->dag_done, 1u, memory_order_release);
        }
    }
}

static inline __attribute__((always_inline)) void recover_asid_body_impl(
    V61Shared *sh, uint32_t a, PackedArena61 *arena, const PackedArena61 *parent_pa,
    const int is_w16, const int is_quad, const int parent_quad, const int pf_dist
) {
    const V61Workload *w = sh->w;
    const Pipe16CkptChain *ch = &sh->chains[a];
    uint32_t fgran = sh->filter_gran;
    uint64_t promoted = 0, pass0_skipped = 0, rec_probes_skipped = 0;

    int can_promote = (sh->cfg.pre_promote_rec && sh->eff_promote_thresh < 512u &&
                       should_promote_v61(ch->max_pg_dirty_hint, ch->total_recs, ch->active_pages_hint,
                                          sh->eff_promote_thresh, sh->cfg.skew_mult));

    if (!can_promote) {
        pass0_skipped = 1ULL;
    } else {
        uint16_t pg_cnt[GNO_PIPE16_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_PIPE16_NUM_PAGES];
        uint32_t touched_cnt = 0;
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Pipe16CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t pg = recs[i].raw_key >> 9;
                if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                pg_cnt[pg]++;
            }
        }
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (should_promote_v61(pg_cnt[pg], ch->total_recs, touched_cnt, sh->eff_promote_thresh, sh->cfg.skew_mult) &&
                arena->dense_cnt < GNO_PIPE16_MAX_DENSE_POOL) {
                uint32_t idx = arena->dense_cnt;
                DensePage61 *dp = &arena->dense_pool[idx];
                pa61_copy_parent_page(dp->vals, pg, w, parent_pa);
                arena->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
                arena->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
                arena->dense_list[arena->dense_cnt++] = (uint16_t)pg;
                promoted++;
            }
        }
    }

    if (arena->dense_cnt == 0u) {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Pipe16CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                if (pf_dist > 0 && i + (uint32_t)pf_dist < len) {
                    uint32_t b_idx = hash_bucket_v61(recs[i + (uint32_t)pf_dist].raw_key, arena->bucket_mask, arena->hfn, is_w16);
                    if (is_w16) __builtin_prefetch(&((const Bucket16_61 *)arena->bucket_mem)[b_idx].key_gen[0], 1, 3);
                    else        __builtin_prefetch(&((const Bucket8_61 *)arena->bucket_mem)[b_idx].key_gen[0], 1, 3);
                }
                pa61_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, is_w16, is_quad);
            }
        }
    } else {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Pipe16CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t rk = recs[i].raw_key;
                uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                if (di != 0u) arena->dense_pool[di - 1u].vals[rk & 511u] = recs[i].val;
                else pa61_rec_put_impl(arena, rk, recs[i].val, fgran, is_w16, is_quad);
            }
        }
    }

    uint64_t rxor = 0;
    uint32_t shift = (fgran == GNO_PIPE16_FILTER_SECTOR64) ? 3u : 4u;
    for (uint32_t blk = 0; blk < (GNO_PIPE16_NUM_PAGES / 64u); blk++) {
        uint64_t a_dbm = arena->dense_bm[blk];
        uint64_t a_sbm = arena->page_dirty_bm[blk];
        uint64_t p_dbm = parent_pa->dense_bm[blk];
        uint64_t p_sbm = parent_pa->page_dirty_bm[blk];
        uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;
        uint32_t base_p = blk << 6;
        if (any_bm == 0ULL) {
            for (uint32_t k = 0; k < 64u; k++) rxor ^= rec_verify_page4_ilp4(a, base_p + k, w->root_pages[base_p + k]);
            continue;
        }
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t p = base_p + k;
            uint64_t bit = 1ULL << k;
            if (!(any_bm & bit)) {
                rxor ^= rec_verify_page4_ilp4(a, p, w->root_pages[p]);
            } else if (a_dbm & bit) {
                rxor ^= rec_verify_page4_ilp4(a, p, arena->dense_pool[arena->emeta[p].dense_idx_p1 - 1u].vals);
            } else {
                uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_PIPE16_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                int p_is_dense = (p_dbm & bit) ? 1 : 0;
                uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_PIPE16_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_pool[parent_pa->emeta[p].dense_idx_p1 - 1u].vals : w->root_pages[p];
                uint64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    uint32_t rk = (p << 9) | off;
                    uint64_t sbit = 1ULL << (off >> shift);
                    uint64_t v = 0;
                    int found = 0;
                    if (asbm & sbit) found = pa61_sparse_probe_impl(arena, rk, &v, is_w16, is_quad);
                    else if (a_sbm & bit) rec_probes_skipped++;
                    if (!found) {
                        if (p_is_dense) v = base_ptr[off];
                        else if (psbm & sbit) { if (!pa61_sparse_probe_impl(parent_pa, rk, &v, is_w16, parent_quad)) v = base_ptr[off]; }
                        else { if (p_sbm & bit) rec_probes_skipped++; v = base_ptr[off]; }
                    }
                    uint64_t term = mix64(((uint64_t)a << 32) | rk) ^ v;
                    if (s == 0u) r0 = term; else if (s == 1u) r1 = term; else if (s == 2u) r2 = term; else r3 = term;
                }
                rxor ^= (r0 ^ r1) ^ (r2 ^ r3);
            }
        }
    }

    sh->asid_rec_xor[a] = rxor; sh->asid_rec_promoted[a] = promoted;
    sh->asid_pass0_skips[a] = pass0_skipped; sh->asid_filter_rec_skips[a] = rec_probes_skipped;
}

static __attribute__((noinline)) void rec_w8_ll_pf0(V61Shared *sh, uint32_t a, PackedArena61 *ar, const PackedArena61 *p)  { recover_asid_body_impl(sh, a, ar, p, 0, 0, 0, 0); }
static __attribute__((noinline)) void rec_w8_ll_pf4(V61Shared *sh, uint32_t a, PackedArena61 *ar, const PackedArena61 *p)  { recover_asid_body_impl(sh, a, ar, p, 0, 0, 0, 4); }
static __attribute__((noinline)) void rec_w8_ql_pf0(V61Shared *sh, uint32_t a, PackedArena61 *ar, const PackedArena61 *p)  { recover_asid_body_impl(sh, a, ar, p, 0, 1, 0, 0); }
static __attribute__((noinline)) void rec_w8_qq_pf0(V61Shared *sh, uint32_t a, PackedArena61 *ar, const PackedArena61 *p)  { recover_asid_body_impl(sh, a, ar, p, 0, 1, 1, 0); }
static __attribute__((noinline)) void rec_w16_ll_pf0(V61Shared *sh, uint32_t a, PackedArena61 *ar, const PackedArena61 *p) { recover_asid_body_impl(sh, a, ar, p, 1, 0, 0, 0); }
static __attribute__((noinline)) void rec_w16_ll_pf4(V61Shared *sh, uint32_t a, PackedArena61 *ar, const PackedArena61 *p) { recover_asid_body_impl(sh, a, ar, p, 1, 0, 0, 4); }
static __attribute__((noinline)) void rec_w16_ql_pf0(V61Shared *sh, uint32_t a, PackedArena61 *ar, const PackedArena61 *p) { recover_asid_body_impl(sh, a, ar, p, 1, 1, 0, 0); }
static __attribute__((noinline)) void rec_w16_qq_pf0(V61Shared *sh, uint32_t a, PackedArena61 *ar, const PackedArena61 *p) { recover_asid_body_impl(sh, a, ar, p, 1, 1, 1, 0); }

static void recover_asid_v61(V61Shared *sh, uint32_t a, PackedArena61 *arena) {
    uint32_t parent_idx = (a >= GNO_PIPE16_GEN1_END) ? (1u + (a - GNO_PIPE16_GEN1_END) / 2u) : a;
    const PackedArena61 *parent_pa = sh->gen1_pa[parent_idx];
    uint32_t use_quad = resolve_quad_v61(sh);
    if (sh->cfg.probe_step_mode == GNO_PIPE16_PROBE_ADAPTIVE && use_quad) sh->asid_adaptive_quad[a]++;
    pa61_reset(arena, sh->cfg.hash_fn, sh->chains[a].total_recs, sh->eff_promote_thresh,
               sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad, sh->is_w16);

    if (sh->is_w16) {
        if (!use_quad) {
            if (sh->pf_dist > 0u) rec_w16_ll_pf4(sh, a, arena, parent_pa);
            else                  rec_w16_ll_pf0(sh, a, arena, parent_pa);
        } else if (!parent_pa->use_quad) rec_w16_ql_pf0(sh, a, arena, parent_pa);
        else                             rec_w16_qq_pf0(sh, a, arena, parent_pa);
    } else {
        if (!use_quad) {
            if (sh->pf_dist > 0u) rec_w8_ll_pf4(sh, a, arena, parent_pa);
            else                  rec_w8_ll_pf0(sh, a, arena, parent_pa);
        } else if (!parent_pa->use_quad) rec_w8_ql_pf0(sh, a, arena, parent_pa);
        else                             rec_w8_qq_pf0(sh, a, arena, parent_pa);
    }
}

typedef struct {
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    pthread_t        threads[GNO_PIPE16_MAX_WORKERS];
    PackedArena61    gen1_bank[GNO_PIPE16_GEN1_END];
    PackedArena61    worker_arenas[GNO_PIPE16_MAX_WORKERS];
    uint32_t         n_spawned;
    int              initialized;
    _Atomic int      shutdown;
    _Atomic uint64_t job_epoch;
    _Atomic uint32_t job_kind;
    _Atomic uint32_t active_workers;
    _Atomic uint32_t workers_done;
    V61Shared       *cur_sh;
} GnoPipe16Pool;

static GnoPipe16Pool g_pool61;

static void *persistent_worker_v61(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint64_t last_epoch = 0;
    while (1) {
        uint64_t ep = atomic_load_explicit(&g_pool61.job_epoch, memory_order_acquire);
        if (ep == last_epoch) {
            for (int spin = 0; spin < 4000; spin++) {
                ep = atomic_load_explicit(&g_pool61.job_epoch, memory_order_acquire);
                if (ep != last_epoch || atomic_load_explicit(&g_pool61.shutdown, memory_order_acquire)) break;
            }
            if (ep == last_epoch) {
                pthread_mutex_lock(&g_pool61.mu);
                while ((ep = atomic_load_explicit(&g_pool61.job_epoch, memory_order_acquire)) == last_epoch &&
                       !atomic_load_explicit(&g_pool61.shutdown, memory_order_acquire)) {
                    pthread_cond_wait(&g_pool61.cv, &g_pool61.mu);
                }
                pthread_mutex_unlock(&g_pool61.mu);
            }
        }
        if (atomic_load_explicit(&g_pool61.shutdown, memory_order_acquire)) break;
        last_epoch = ep;
        uint32_t aw = atomic_load_explicit(&g_pool61.active_workers, memory_order_acquire);
        if (tid < aw) {
            V61Shared *sh = g_pool61.cur_sh;
            uint32_t kind = atomic_load_explicit(&g_pool61.job_kind, memory_order_acquire);
            if (kind == 1u) {
                exec_dag_loop_v61(sh, &g_pool61.worker_arenas[tid]);
            } else if (kind == 2u) {
                while (1) {
                    uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                    if (a >= GNO_PIPE16_NUM_ASIDS) break;
                    recover_asid_v61(sh, a, &g_pool61.worker_arenas[tid]);
                }
            }
            atomic_fetch_add_explicit(&g_pool61.workers_done, 1u, memory_order_release);
        }
    }
    return NULL;
}

static void pool61_ensure(uint32_t workers) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_PIPE16_MAX_WORKERS) workers = GNO_PIPE16_MAX_WORKERS;
    if (!g_pool61.initialized) {
        memset(&g_pool61, 0, sizeof(g_pool61));
        pthread_mutex_init(&g_pool61.mu, NULL);
        pthread_cond_init(&g_pool61.cv, NULL);
        for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) pa61_init(&g_pool61.gen1_bank[a]);
        pa61_init(&g_pool61.worker_arenas[0]);
        g_pool61.n_spawned = 1u;
        g_pool61.initialized = 1;
    }
    while (g_pool61.n_spawned < workers) {
        uint32_t tid = g_pool61.n_spawned;
        pa61_init(&g_pool61.worker_arenas[tid]);
        pthread_create(&g_pool61.threads[tid], NULL, persistent_worker_v61, (void *)(uintptr_t)tid);
        g_pool61.n_spawned++;
    }
}

void gno_v61_pool_shutdown(void) {
    if (!g_pool61.initialized) return;
    pthread_mutex_lock(&g_pool61.mu);
    atomic_store_explicit(&g_pool61.shutdown, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool61.cv);
    pthread_mutex_unlock(&g_pool61.mu);
    for (uint32_t t = 1; t < g_pool61.n_spawned; t++) {
        pthread_join(g_pool61.threads[t], NULL);
        pa61_free(&g_pool61.worker_arenas[t]);
    }
    pa61_free(&g_pool61.worker_arenas[0]);
    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) pa61_free(&g_pool61.gen1_bank[a]);
    pthread_cond_destroy(&g_pool61.cv);
    pthread_mutex_destroy(&g_pool61.mu);
    g_pool61.initialized = 0;
    g_pool61.n_spawned = 0;
}

static void pool61_dispatch(V61Shared *sh, uint32_t workers, uint32_t kind) {
    if (workers <= 1u) {
        if (kind == 1u) exec_dag_loop_v61(sh, &g_pool61.worker_arenas[0]);
        else {
            while (1) {
                uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                if (a >= GNO_PIPE16_NUM_ASIDS) break;
                recover_asid_v61(sh, a, &g_pool61.worker_arenas[0]);
            }
        }
        return;
    }
    g_pool61.cur_sh = sh;
    atomic_store_explicit(&g_pool61.job_kind, kind, memory_order_relaxed);
    atomic_store_explicit(&g_pool61.active_workers, workers, memory_order_relaxed);
    atomic_store_explicit(&g_pool61.workers_done, 0u, memory_order_release);

    pthread_mutex_lock(&g_pool61.mu);
    atomic_fetch_add_explicit(&g_pool61.job_epoch, 1ULL, memory_order_release);
    pthread_cond_broadcast(&g_pool61.cv);
    pthread_mutex_unlock(&g_pool61.mu);

    if (kind == 1u) exec_dag_loop_v61(sh, &g_pool61.worker_arenas[0]);
    else {
        while (1) {
            uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
            if (a >= GNO_PIPE16_NUM_ASIDS) break;
            recover_asid_v61(sh, a, &g_pool61.worker_arenas[0]);
        }
    }
    uint32_t need = workers - 1u, spins = 0;
    while (atomic_load_explicit(&g_pool61.workers_done, memory_order_acquire) < need) {
        if (++spins > 2048u) { sched_yield(); spins = 0; }
    }
}

static void run_v61_kernel(const V61Workload *w, const GnoPipe16Config *cfg, uint32_t mode,
                           uint32_t workers, GnoPipe16BenchResult *res) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_PIPE16_MAX_WORKERS) workers = GNO_PIPE16_MAX_WORKERS;
    pool61_ensure(workers);

    uint32_t is_w16 = (cfg->bucket_way == 16u) ? 1u : 0u;
    uint32_t pf_dist = (cfg->prefetch_dist == 8u) ? 8u : ((cfg->prefetch_dist == 4u) ? 4u : 0u);

    uint64_t sparse_resets_before = 0, wraps_before = 0, overflows_before = 0;
    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) {
        sparse_resets_before += g_pool61.gen1_bank[a].sparse_resets;
        wraps_before += g_pool61.gen1_bank[a].gen_wraps;
        overflows_before += g_pool61.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_before += g_pool61.worker_arenas[t].sparse_resets;
        wraps_before += g_pool61.worker_arenas[t].gen_wraps;
        overflows_before += g_pool61.worker_arenas[t].bucket_overflows;
    }

    double t0 = now_us();
    V61Shared *sh = (V61Shared *)calloc(1, sizeof(V61Shared));
    sh->w = w; sh->cfg = *cfg; sh->mode = mode;
    sh->filter_gran = cfg->filter_gran;
    sh->is_w16 = is_w16;
    sh->pf_dist = pf_dist;
    sh->eff_promote_thresh = scale_promote_thresh_v61(cfg->promote_thresh, w->n_ops);
    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) sh->gen1_pa[a] = &g_pool61.gen1_bank[a];

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_PIPE16_TX_BATCH - 1u) / GNO_PIPE16_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) sh->caps[a] = (GnoPipe16CapEntry *)malloc(max_caps * sizeof(GnoPipe16CapEntry));
    for (uint32_t c = GNO_PIPE16_GEN1_END; c < GNO_PIPE16_NUM_ASIDS; c++) pipe16_ring_init(&sh->rings[c], cfg->ipc_ring_bits);
    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) dag_enqueue_v61(sh, 0x100u | a);

    pool61_dispatch(sh, workers, 1u);

    double tr0 = now_us();
    atomic_store_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
    pool61_dispatch(sh, workers, 2u);
    double t_rec = now_us() - tr0;

    uint64_t read_xor = 0, ipc_xor = 0, rec_xor = 0, faults = 0, cap_faults = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t prom_ex = 0, prom_rec = 0, pass0_skips = 0;
    uint64_t ipc_skips = 0, rec_skips = 0, slot_undos = 0, adapt_quad = 0;
    uint64_t retained_b = 0, written_b = 0, compactions = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;

    for (uint32_t a = 1; a < GNO_PIPE16_NUM_ASIDS; a++) {
        read_xor ^= sh->asid_read_xor[a]; ipc_xor ^= sh->asid_ipc_xor[a]; rec_xor ^= sh->asid_rec_xor[a];
        faults += sh->asid_faults[a]; cap_faults += sh->asid_cap_faults[a];
        comm_w += sh->asid_comm_w[a]; abort_w += sh->asid_abort_w[a];
        ipc_comm += sh->asid_ipc_comm[a]; ipc_abort += sh->asid_ipc_abort[a];
        prom_ex += sh->asid_exec_promoted[a]; prom_rec += sh->asid_rec_promoted[a];
        pass0_skips += sh->asid_pass0_skips[a]; ipc_skips += sh->asid_filter_ipc_skips[a];
        rec_skips += sh->asid_filter_rec_skips[a]; slot_undos += sh->asid_slot_undos[a];
        adapt_quad += sh->asid_adaptive_quad[a];
        retained_b += (uint64_t)sh->chains[a].total_recs * 16ULL;
        written_b += sh->chains[a].written_bytes; compactions += sh->chains[a].compactions;
        t_ipc += sh->asid_ipc_us[a]; t_ckpt += sh->asid_ckpt_us[a];
        pipe16_ckpt_free(&sh->chains[a]);
    }
    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) free(sh->caps[a]);
    for (uint32_t c = GNO_PIPE16_GEN1_END; c < GNO_PIPE16_NUM_ASIDS; c++) pipe16_ring_free(&sh->rings[c]);
    free(sh);

    uint64_t sparse_resets_after = 0, wraps_after = 0, overflows_after = 0;
    for (uint32_t a = 1; a < GNO_PIPE16_GEN1_END; a++) {
        sparse_resets_after += g_pool61.gen1_bank[a].sparse_resets;
        wraps_after += g_pool61.gen1_bank[a].gen_wraps;
        overflows_after += g_pool61.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_after += g_pool61.worker_arenas[t].sparse_resets;
        wraps_after += g_pool61.worker_arenas[t].gen_wraps;
        overflows_after += g_pool61.worker_arenas[t].bucket_overflows;
    }

    double elapsed = now_us() - t0;
    double ipc_norm = t_ipc / (double)workers;
    double ckpt_norm = t_ckpt / (double)workers;
    double exec_only = elapsed - t_rec - ipc_norm - ckpt_norm;
    if (exec_only < 0.0) exec_only = 0.0;

    memset(res, 0, sizeof(*res));
    res->mode = mode; res->workers_used = workers; res->n_ops = w->n_ops; res->regime = w->regime;
    res->bucket_way_used = is_w16 ? 16u : 8u;
    res->prefetch_dist_used = pf_dist;
    res->elapsed_us = elapsed; res->exec_us = exec_only; res->ipc_us = ipc_norm;
    res->ckpt_us = ckpt_norm; res->recover_us = t_rec;
    res->m_ops_per_sec = (elapsed > 0.0) ? ((double)w->n_ops / elapsed) : 0.0;
    res->read_xor_64 = read_xor; res->ipc_xor_64 = ipc_xor; res->recovered_xor_64 = rec_xor;
    res->retained_bytes = retained_b; res->written_bytes = written_b; res->ipc_payload_copied_bytes = 0ULL;
    res->pages_promoted_exec = prom_ex; res->pages_promoted_rec = prom_rec;
    res->rec_pass0_skips = pass0_skips; res->filter_ipc_chunks_skipped = ipc_skips;
    res->filter_rec_probes_skipped = rec_skips; res->slot_direct_undos = slot_undos;
    res->sparse_resets = sparse_resets_after - sparse_resets_before;
    res->gen_wraps = wraps_after - wraps_before;
    res->bucket_overflows = overflows_after - overflows_before;
    res->adaptive_quad_selected = adapt_quad;
    res->ipc_msgs_committed = ipc_comm; res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_faults; res->compactions = compactions; res->fault_cnt = faults;
    res->committed_writes = comm_w; res->aborted_writes = abort_w;
}

int gno_v61_run_pipe16_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                             uint32_t seed, const GnoPipe16Config *cfg, GnoPipe16BenchResult *out) {
    V61Workload w;
    build_workload_v61(&w, n_ops, regime, seed);
    if (mode == GNO_PIPE16_MODE_POSIX) run_posix_v61(&w, out);
    else run_v61_kernel(&w, cfg, mode, workers, out);
    free_workload_v61(&w);
    return 0;
}
