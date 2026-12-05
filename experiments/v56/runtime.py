"""GPU-Native OS v5.6 Runtime (`GNO-SIMD4`): 64B Cache-Line-Aligned 4-Way SIMD Bucketed Arena & Branchless Fast Path."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

try:
    from experiments.v55.runtime import GnoV55NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass


_V56_C_SOURCE = r'''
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
#include "kernel_abi_v56.h"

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

static inline uint32_t hash_bucket_v56(uint32_t k, uint32_t b_mask, uint32_t hfn) {
    uint32_t x = k;
    if (__builtin_expect(hfn == 0u, 1)) {
        return ((x * 2654435761u) >> 2u) & b_mask;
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

static inline int should_promote_v56(uint32_t pg_dirty, uint32_t total_dirty,
                                     uint32_t active_pages, uint32_t d_min, uint32_t skew_mult) {
    if (pg_dirty < d_min) return 0;
    if (skew_mult == 0u) return 1;
    uint64_t eff_dirty = total_dirty;
    uint64_t active_floor = (uint64_t)active_pages * 4ULL;
    if (active_floor > eff_dirty) eff_dirty = active_floor;
    if (eff_dirty == 0ULL) eff_dirty = 1ULL;
    uint64_t lhs = (uint64_t)pg_dirty * (uint64_t)GNO_SIMD4_NUM_PAGES;
    uint64_t rhs = (uint64_t)skew_mult * eff_dirty;
    return lhs >= rhs;
}

typedef struct {
    uint32_t asid;
    uint32_t op;
    uint32_t raw_key;
    uint64_t val;
} V56Op;

typedef struct {
    V56Op    *p0_ops[GNO_SIMD4_GEN1_END];
    uint32_t  p0_len[GNO_SIMD4_GEN1_END];
    V56Op    *p1_ops[GNO_SIMD4_NUM_ASIDS];
    uint32_t  p1_len[GNO_SIMD4_NUM_ASIDS];
    uint64_t *root_pages[GNO_SIMD4_NUM_PAGES];
    uint8_t   page_perms[GNO_SIMD4_NUM_PAGES];
    uint32_t  n_ops;
    uint32_t  regime;
    uint32_t  seed;
} V56Workload;

static void build_workload_v56(V56Workload *w, uint32_t n_ops, uint32_t regime, uint32_t seed) {
    memset(w, 0, sizeof(*w));
    if (n_ops < 960u) n_ops = 960u;
    n_ops = (n_ops / 960u) * 960u;
    w->n_ops = n_ops;
    w->regime = regime;
    w->seed = seed;

    uint64_t rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)regime << 32) ^ 0xA5A5A5A5ULL;
    for (uint32_t p = 0; p < GNO_SIMD4_NUM_PAGES; p++) {
        w->root_pages[p] = (uint64_t *)malloc(GNO_SIMD4_WORDS_PER_PAGE * sizeof(uint64_t));
        uint8_t perm = (uint8_t)(GNO_SIMD4_PERM_PRESENT | GNO_SIMD4_PERM_R | GNO_SIMD4_PERM_W);
        if ((p & 31u) == 31u) perm = (uint8_t)(GNO_SIMD4_PERM_PRESENT | GNO_SIMD4_PERM_R);
        w->page_perms[p] = perm;
        for (uint32_t j = 0; j < GNO_SIMD4_WORDS_PER_PAGE; j++) {
            w->root_pages[p][j] = mix64((((uint64_t)p << 16) | j) ^ (uint64_t)seed);
        }
    }

    uint32_t p0_total = n_ops / 3u;
    uint32_t p1_total = n_ops - p0_total;
    uint32_t p0_per = p0_total / 5u;
    uint32_t p1_per = p1_total / 15u;

    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) {
        w->p0_len[a] = p0_per;
        w->p0_ops[a] = (V56Op *)malloc(p0_per * sizeof(V56Op));
        for (uint32_t i = 0; i < p0_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_SIMD4_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_SIMD4_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 16u) % (GNO_SIMD4_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 12u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 512u : 24u;
                uint32_t base_pg = (a * 37u) % (GNO_SIMD4_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_SIMD4_WORDS_PER_PAGE : 96u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p0_ops[a][i].asid = a;
            w->p0_ops[a][i].op = is_write ? GNO_SIMD4_OP_WRITE : GNO_SIMD4_OP_READ;
            w->p0_ops[a][i].raw_key = (pg << 9) | off;
            w->p0_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ i);
        }
    }

    for (uint32_t a = 1; a < GNO_SIMD4_NUM_ASIDS; a++) {
        w->p1_len[a] = p1_per;
        w->p1_ops[a] = (V56Op *)malloc(p1_per * sizeof(V56Op));
        for (uint32_t i = 0; i < p1_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_SIMD4_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_SIMD4_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 19u) % (GNO_SIMD4_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 8u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 400u : 16u;
                uint32_t base_pg = (a * 29u) % (GNO_SIMD4_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_SIMD4_WORDS_PER_PAGE : 80u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p1_ops[a][i].asid = a;
            w->p1_ops[a][i].op = is_write ? GNO_SIMD4_OP_WRITE : GNO_SIMD4_OP_READ;
            w->p1_ops[a][i].raw_key = (pg << 9) | off;
            w->p1_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ (i + 0x10000u));
        }
    }
}

static void free_workload_v56(V56Workload *w) {
    for (uint32_t p = 0; p < GNO_SIMD4_NUM_PAGES; p++) free(w->root_pages[p]);
    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) free(w->p0_ops[a]);
    for (uint32_t a = 1; a < GNO_SIMD4_NUM_ASIDS; a++) free(w->p1_ops[a]);
}

static inline uint32_t derive_ipc_base_key56(const V56Op *tx_ops, uint32_t tx_len, uint32_t msg_k) {
    uint32_t rk = tx_ops[(msg_k * 13u) % tx_len].raw_key;
    uint32_t pg = rk >> 9;
    uint32_t off = (rk & 511u) & ~(GNO_SIMD4_SLICE_WORDS - 1u);
    return (pg << 9) | off;
}

/* ============================================================================
 * Mode 0: POSIX 4 KiB CoW + CRIU + Double-Copy Pipe IPC (1T)
 * ============================================================================ */
typedef struct {
    GnoSimd4IpcDesc desc;
    uint64_t        payload[GNO_SIMD4_SLICE_WORDS];
} PosixMsg56;

static void run_posix_v56(const V56Workload *w, GnoSimd4BenchResult *res) {
    double t0 = now_us();
    double t_ipc = 0.0, t_ckpt = 0.0, t_rec = 0.0;

    uint64_t *asid_pages[GNO_SIMD4_NUM_ASIDS][GNO_SIMD4_NUM_PAGES];
    uint64_t *gen1_fork_pages[GNO_SIMD4_GEN1_END][GNO_SIMD4_NUM_PAGES];
    uint8_t   asid_owned[GNO_SIMD4_NUM_ASIDS][GNO_SIMD4_NUM_PAGES];
    uint8_t   asid_dirty_pg[GNO_SIMD4_NUM_ASIDS][GNO_SIMD4_NUM_PAGES];
    uint64_t **alloc_pages = (uint64_t **)malloc((GNO_SIMD4_NUM_ASIDS * GNO_SIMD4_NUM_PAGES * 2u) * sizeof(uint64_t *));
    uint32_t   alloc_cnt = 0;
    memset(asid_pages, 0, sizeof(asid_pages));
    memset(gen1_fork_pages, 0, sizeof(gen1_fork_pages));
    memset(asid_owned, 0, sizeof(asid_owned));
    memset(asid_dirty_pg, 0, sizeof(asid_dirty_pg));

    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) {
        for (uint32_t p = 0; p < GNO_SIMD4_NUM_PAGES; p++) asid_pages[a][p] = w->root_pages[p];
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_SIMD4_TX_BATCH - 1u) / GNO_SIMD4_TX_BATCH;
    uint32_t max_msgs_per_child = max_tx_p0 * 2u + 8u;
    PosixMsg56 *pipe_buf[GNO_SIMD4_NUM_ASIDS];
    uint32_t    pipe_cnt[GNO_SIMD4_NUM_ASIDS];
    memset(pipe_buf, 0, sizeof(pipe_buf));
    memset(pipe_cnt, 0, sizeof(pipe_cnt));
    for (uint32_t c = GNO_SIMD4_GEN1_END; c < GNO_SIMD4_NUM_ASIDS; c++) {
        pipe_buf[c] = (PosixMsg56 *)malloc(max_msgs_per_child * sizeof(PosixMsg56));
    }

    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    GnoSimd4CapEntry *caps[GNO_SIMD4_GEN1_END];
    uint32_t          cap_cnt[GNO_SIMD4_GEN1_END];
    memset(caps, 0, sizeof(caps));
    memset(cap_cnt, 0, sizeof(cap_cnt));
    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) {
        caps[a] = (GnoSimd4CapEntry *)malloc(max_caps * sizeof(GnoSimd4CapEntry));
    }

    uint64_t read_xor = 0, ipc_xor = 0, fault_cnt = 0, cap_fault_cnt = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, ipc_copied = 0;

    typedef struct { uint32_t pg; uint32_t off; uint64_t old_v; } UndoRec;
    UndoRec undo[GNO_SIMD4_TX_BATCH];

    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) {
        uint32_t n = w->p0_len[a];
        uint32_t c0 = 6u + 2u * (a - 1u);
        uint32_t c1 = c0 + 1u;
        uint32_t msg_seq = 0;
        for (uint32_t base = 0, tx = 0; base < n; base += GNO_SIMD4_TX_BATCH, tx++) {
            uint32_t end = base + GNO_SIMD4_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V56Op *op = &w->p0_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_SIMD4_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_SIMD4_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_SIMD4_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_SIMD4_PAGE_BYTES);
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
                    uint32_t bk = derive_ipc_base_key56(&w->p0_ops[a][base], end - base, m);
                    uint32_t cid = cap_cnt[a]++;
                    uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_SIMD4_CAP_CONSUME : (GNO_SIMD4_CAP_R | GNO_SIMD4_CAP_CONSUME);
                    uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                    caps[a][cid].owner_asid = a; caps[a][cid].base_key = bk;
                    caps[a][cid].slice_words = GNO_SIMD4_SLICE_WORDS; caps[a][cid].perms = perms;
                    caps[a][cid].gen_tag = gtag; caps[a][cid].revoked = 0u;

                    PosixMsg56 *pm = &pipe_buf[dst][pipe_cnt[dst]++];
                    pm->desc.cap_id = cid; pm->desc.sender_asid = a; pm->desc.base_key = bk;
                    pm->desc.slice_words = GNO_SIMD4_SLICE_WORDS; pm->desc.gen_tag = gtag;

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
                    PosixMsg56 *pm = &pipe_buf[dst][m];
                    uint32_t pg = pm->desc.base_key >> 9;
                    uint32_t off = pm->desc.base_key & 511u;
                    memcpy(pm->payload, &asid_pages[a][pg][off], GNO_SIMD4_SLICE_WORDS * sizeof(uint64_t));
                    ipc_copied += GNO_SIMD4_SLICE_WORDS * sizeof(uint64_t);
                }
            }
            t_ipc += (now_us() - ti0);
        }
        for (uint32_t p = 0; p < GNO_SIMD4_NUM_PAGES; p++) {
            gen1_fork_pages[a][p] = asid_pages[a][p];
            asid_pages[c0][p] = asid_pages[a][p];
            asid_pages[c1][p] = asid_pages[a][p];
            asid_owned[a][p] = 0u; asid_dirty_pg[a][p] = 0u;
        }
    }

    uint64_t *ckpt_img[GNO_SIMD4_NUM_ASIDS][GNO_SIMD4_NUM_PAGES];
    memset(ckpt_img, 0, sizeof(ckpt_img));
    uint64_t retained_b = 0, written_b = 0;

    for (uint32_t a = 1; a < GNO_SIMD4_NUM_ASIDS; a++) {
        if (a >= GNO_SIMD4_GEN1_END) {
            double ti0 = now_us();
            uint64_t user_rx_buf[GNO_SIMD4_SLICE_WORDS];
            for (uint32_t m = 0; m < pipe_cnt[a]; m++) {
                const PosixMsg56 *pm = &pipe_buf[a][m];
                const GnoSimd4CapEntry *ce = &caps[pm->desc.sender_asid][pm->desc.cap_id];
                memcpy(user_rx_buf, pm->payload, GNO_SIMD4_SLICE_WORDS * sizeof(uint64_t));
                ipc_copied += GNO_SIMD4_SLICE_WORDS * sizeof(uint64_t);
                if (ce->revoked || ce->gen_tag != pm->desc.gen_tag || !(ce->perms & GNO_SIMD4_CAP_R)) {
                    cap_fault_cnt++;
                } else {
                    uint64_t acc = 0;
                    for (uint32_t j = 0; j < GNO_SIMD4_SLICE_WORDS; j++) {
                        acc ^= mix64(((uint64_t)a << 48) | ((uint64_t)pm->desc.cap_id << 32) | (uint64_t)(pm->desc.base_key + j)) ^ user_rx_buf[j];
                    }
                    ipc_xor ^= acc;
                }
            }
            t_ipc += (now_us() - ti0);
        }

        uint32_t n = w->p1_len[a];
        uint32_t epoch_len = n / GNO_SIMD4_NUM_CKPTS;
        if (epoch_len < GNO_SIMD4_TX_BATCH) epoch_len = GNO_SIMD4_TX_BATCH;
        uint32_t next_ckpt = epoch_len;
        uint32_t ckpts_done = 0;

        for (uint32_t base = 0, tx = 0; base < n; base += GNO_SIMD4_TX_BATCH, tx++) {
            uint32_t end = base + GNO_SIMD4_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V56Op *op = &w->p1_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_SIMD4_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_SIMD4_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_SIMD4_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_SIMD4_PAGE_BYTES);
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
            if (ckpts_done < GNO_SIMD4_NUM_CKPTS && (end >= next_ckpt || end == n)) {
                double tc0 = now_us();
                for (uint32_t p = 0; p < GNO_SIMD4_NUM_PAGES; p++) {
                    if (asid_dirty_pg[a][p] || (a >= GNO_SIMD4_GEN1_END && asid_owned[a][p])) {
                        if (!ckpt_img[a][p]) ckpt_img[a][p] = (uint64_t *)malloc(GNO_SIMD4_PAGE_BYTES);
                        memcpy(ckpt_img[a][p], asid_pages[a][p], GNO_SIMD4_PAGE_BYTES);
                        written_b += GNO_SIMD4_PAGE_BYTES;
                    }
                }
                t_ckpt += (now_us() - tc0);
                ckpts_done++; next_ckpt += epoch_len;
            }
        }
    }

    double tr0 = now_us();
    uint64_t rec_xor = 0;
    for (uint32_t a = 1; a < GNO_SIMD4_NUM_ASIDS; a++) {
        uint32_t parent = (a >= GNO_SIMD4_GEN1_END) ? (1u + (a - GNO_SIMD4_GEN1_END) / 2u) : a;
        for (uint32_t p = 0; p < GNO_SIMD4_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) retained_b += GNO_SIMD4_PAGE_BYTES;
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
    for (uint32_t a = 1; a < GNO_SIMD4_NUM_ASIDS; a++) {
        for (uint32_t p = 0; p < GNO_SIMD4_NUM_PAGES; p++) if (ckpt_img[a][p]) free(ckpt_img[a][p]);
    }
    for (uint32_t c = GNO_SIMD4_GEN1_END; c < GNO_SIMD4_NUM_ASIDS; c++) free(pipe_buf[c]);
    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) free(caps[a]);

    double elapsed = now_us() - t0;
    double exec_only = elapsed - t_rec - t_ipc - t_ckpt;
    if (exec_only < 0.0) exec_only = 0.0;
    memset(res, 0, sizeof(*res));
    res->mode = GNO_SIMD4_MODE_POSIX;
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

/* ============================================================================
 * DensePage56 + 64B Cache-Line-Aligned 4-Way SIMD Bucketed Arena (`Bucket4_56`)
 * ============================================================================ */
typedef struct {
    uint64_t vals[GNO_SIMD4_WORDS_PER_PAGE];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
} DensePage56;

#define PACKED56_BITS         15u
#define PACKED56_CAP          (1u << PACKED56_BITS)
#define PACKED56_NUM_BUCKETS  (PACKED56_CAP >> 2u)

/* Exact 64B cache-line-aligned 4-way SIMD bucket:
 *   key_gen[4]     : bytes  0..15 (1x 128-bit aligned SSE2 load)
 *   epoch_stamp[4] : bytes 16..31
 *   val[4]         : bytes 32..63
 */
typedef struct __attribute__((aligned(64))) {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
} Bucket4_56;

typedef struct {
    /* --- Hot Header (first 5 cache lines: 320 B) --- */
    Bucket4_56  *buckets;
    uint32_t     gen_hi;       /* gen << 19 */
    uint32_t     gen;          /* 1 .. 8191 */
    uint32_t     epoch_gen;
    uint32_t     bucket_mask;  /* (active_buckets) - 1 */
    uint32_t     hfn;
    uint32_t     dense_cnt;
    uint32_t     count;
    uint32_t     epoch_cnt;
    uint32_t    *dirty_slots;  /* encoded as (b_idx << 2) | lane */
    uint32_t    *epoch_slots;
    uint32_t     total_dirty_est;
    uint32_t     promote_thresh;
    uint32_t     skew_mult;
    uint32_t     touched_cnt;
    uint64_t     page_dirty_bm[GNO_SIMD4_NUM_PAGES / 64u];
    uint64_t     dense_bm[GNO_SIMD4_NUM_PAGES / 64u];

    /* --- Cold/Bulk Metadata --- */
    uint64_t     pages_promoted;
    uint64_t     sparse_resets;
    uint64_t     gen_wraps;
    uint64_t     bucket_overflows;
    uint32_t     max_pg_dirty;
    uint32_t     max_epoch_pg_dirty;
    uint32_t     active_pages;
    uint64_t     sector_dirty_bm[GNO_SIMD4_NUM_PAGES];
    uint16_t     page_dirty_cnt[GNO_SIMD4_NUM_PAGES];
    uint16_t     page_epoch_cnt[GNO_SIMD4_NUM_PAGES];
    uint16_t     touched_pages[GNO_SIMD4_NUM_PAGES];
    DensePage56 *dense_pool;
    DensePage56 *dense[GNO_SIMD4_NUM_PAGES];
    uint16_t     dense_list[GNO_SIMD4_MAX_DENSE_POOL];
} PackedArena56;

static void pa56_init(PackedArena56 *a) {
    memset(a, 0, sizeof(*a));
    void *mem = NULL;
    size_t bbytes = (size_t)PACKED56_NUM_BUCKETS * sizeof(Bucket4_56);
    if (posix_memalign(&mem, 64u, bbytes) != 0 || mem == NULL) {
        abort();
    }
    memset(mem, 0, bbytes);
    a->buckets = (Bucket4_56 *)mem;
    a->dirty_slots = (uint32_t *)malloc(PACKED56_CAP * sizeof(uint32_t));
    a->epoch_slots = (uint32_t *)malloc(PACKED56_CAP * sizeof(uint32_t));
    a->dense_pool = (DensePage56 *)malloc(GNO_SIMD4_MAX_DENSE_POOL * sizeof(DensePage56));
    a->gen = 1u;
    a->gen_hi = 1u << GNO_SIMD4_KEY_BITS;
    a->epoch_gen = 1u;
}

static void pa56_free(PackedArena56 *a) {
    free(a->buckets); free(a->dirty_slots);
    free(a->epoch_slots); free(a->dense_pool);
    memset(a, 0, sizeof(*a));
}

static inline void pa56_reset(PackedArena56 *a, uint32_t hfn, uint32_t expected_recs,
                              uint32_t promote_thresh, uint32_t skew_mult,
                              uint32_t load_factor_pct, uint32_t filter_gran) {
    a->gen++;
    if (a->gen > GNO_SIMD4_GEN_MAX) {
        for (uint32_t i = 0; i < PACKED56_NUM_BUCKETS; i++) {
            a->buckets[i].key_gen[0] = 0u;
            a->buckets[i].key_gen[1] = 0u;
            a->buckets[i].key_gen[2] = 0u;
            a->buckets[i].key_gen[3] = 0u;
        }
        a->gen = 1u;
        a->gen_wraps++;
    }
    a->gen_hi = a->gen << GNO_SIMD4_KEY_BITS;
    a->epoch_gen++;
    if (a->epoch_gen == 0u) {
        for (uint32_t i = 0; i < PACKED56_NUM_BUCKETS; i++) {
            a->buckets[i].epoch_stamp[0] = 0u;
            a->buckets[i].epoch_stamp[1] = 0u;
            a->buckets[i].epoch_stamp[2] = 0u;
            a->buckets[i].epoch_stamp[3] = 0u;
        }
        a->epoch_gen = 1u;
    }
    a->hfn = hfn;
    a->promote_thresh = promote_thresh;
    a->skew_mult = skew_mult;
    a->count = 0;
    a->epoch_cnt = 0;
    a->total_dirty_est = 0;
    a->pages_promoted = 0;
    a->max_pg_dirty = 0;
    a->max_epoch_pg_dirty = 0;
    a->active_pages = 0;

    double lf = (load_factor_pct >= 25u && load_factor_pct <= 80u) ? ((double)load_factor_pct / 100.0) : 0.55;
    uint32_t need = (uint32_t)((double)(expected_recs + 32u) / lf) + 64u;
    uint32_t cap = 256u;
    while (cap < need && cap < PACKED56_CAP) cap <<= 1;
    a->bucket_mask = (cap >> 2u) - 1u;

    for (uint32_t i = 0; i < a->dense_cnt; i++) a->dense[a->dense_list[i]] = NULL;
    a->dense_cnt = 0;
    memset(a->page_dirty_bm, 0, sizeof(a->page_dirty_bm));
    memset(a->dense_bm, 0, sizeof(a->dense_bm));

    if (a->touched_cnt < 128u) {
        for (uint32_t i = 0; i < a->touched_cnt; i++) {
            uint32_t pg = a->touched_pages[i];
            a->sector_dirty_bm[pg] = 0ULL;
            a->page_dirty_cnt[pg] = 0u;
            a->page_epoch_cnt[pg] = 0u;
        }
        a->sparse_resets++;
    } else {
        if (filter_gran != GNO_SIMD4_FILTER_PAGE) {
            memset(a->sector_dirty_bm, 0, sizeof(a->sector_dirty_bm));
        }
        memset(a->page_dirty_cnt, 0, sizeof(a->page_dirty_cnt));
        memset(a->page_epoch_cnt, 0, sizeof(a->page_epoch_cnt));
    }
    a->touched_cnt = 0u;
}

static inline int pa56_sparse_probe_direct(const PackedArena56 *a, uint32_t rk, uint64_t *out_val) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v56(rk, b_mask, a->hfn);
    const Bucket4_56 *buckets = a->buckets;
#if defined(__SSE2__)
    const __m128i v_target = _mm_set1_epi32((int)target);
    const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_SIMD4_KEY_MASK));
    const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
    while (1) {
        const Bucket4_56 *b = &buckets[b_idx];
        __m128i v_kg = _mm_load_si128((const __m128i *)b->key_gen);
        int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            *out_val = b->val[(uint32_t)__builtin_ctz((unsigned)hit)];
            return 1;
        }
        int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xF, 1)) return 0;
        b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        const Bucket4_56 *b = &buckets[b_idx];
        for (uint32_t lane = 0; lane < 4u; lane++) {
            uint32_t kg = b->key_gen[lane];
            if (kg == target) { *out_val = b->val[lane]; return 1; }
            if ((kg & ~GNO_SIMD4_KEY_MASK) != g_hi) return 0;
        }
        b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline int pa56_sparse_lookup(const PackedArena56 *a, uint32_t rk, uint64_t *out_val, uint32_t filter_gran) {
    uint32_t pg = rk >> 9;
    if (__builtin_expect(filter_gran == GNO_SIMD4_FILTER_SECTOR64, 1)) {
        if (!(a->sector_dirty_bm[pg] & (1ULL << ((rk & 511u) >> 3)))) return 0;
    } else if (filter_gran == GNO_SIMD4_FILTER_LINE128) {
        if (!(a->sector_dirty_bm[pg] & (1ULL << ((rk & 511u) >> 4)))) return 0;
    } else {
        if (!(a->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) return 0;
    }
    return pa56_sparse_probe_direct(a, rk, out_val);
}

static inline uint64_t pa56_read_with_parent(const V56Workload *w, const PackedArena56 *pa,
                                             const PackedArena56 *parent_pa, uint32_t rk, uint32_t filter_gran) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (pa) {
        if (__builtin_expect(pa->dense_cnt != 0u, 0)) {
            DensePage56 *dp = pa->dense[pg];
            if (dp) return dp->vals[off];
        }
        uint64_t v = 0;
        if (pa56_sparse_lookup(pa, rk, &v, filter_gran)) return v;
    }
    if (parent_pa) {
        if (__builtin_expect(parent_pa->dense_cnt != 0u, 0)) {
            DensePage56 *dp = parent_pa->dense[pg];
            if (dp) return dp->vals[off];
        }
        uint64_t v = 0;
        if (pa56_sparse_lookup(parent_pa, rk, &v, filter_gran)) return v;
    }
    return w->root_pages[pg][off];
}

static void pa56_copy_parent_page(uint64_t *dst_vals, uint32_t pg, const V56Workload *w,
                                  const PackedArena56 *parent_pa) {
    if (parent_pa) {
        if (parent_pa->dense_cnt != 0u && parent_pa->dense[pg]) {
            memcpy(dst_vals, parent_pa->dense[pg]->vals, GNO_SIMD4_PAGE_BYTES);
        } else {
            memcpy(dst_vals, w->root_pages[pg], GNO_SIMD4_PAGE_BYTES);
            if (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                for (uint32_t i = 0; i < parent_pa->count; i++) {
                    uint32_t s = parent_pa->dirty_slots[i];
                    const Bucket4_56 *b = &parent_pa->buckets[s >> 2u];
                    uint32_t lane = s & 3u;
                    uint32_t rk = b->key_gen[lane] & GNO_SIMD4_KEY_MASK;
                    if ((rk >> 9) == pg) dst_vals[rk & 511u] = b->val[lane];
                }
            }
        }
    } else {
        memcpy(dst_vals, w->root_pages[pg], GNO_SIMD4_PAGE_BYTES);
    }
}

static void pa56_promote_page(PackedArena56 *a, uint32_t pg, const V56Workload *w,
                              const PackedArena56 *parent_pa) {
    if (a->dense_cnt >= GNO_SIMD4_MAX_DENSE_POOL) return;
    DensePage56 *dp = &a->dense_pool[a->dense_cnt];
    memset(dp->dirty_bm, 0, sizeof(dp->dirty_bm));
    memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
    dp->dirty_cnt = 0;
    dp->epoch_cnt = 0;

    pa56_copy_parent_page(dp->vals, pg, w, parent_pa);

    uint32_t eg = a->epoch_gen;
    for (uint32_t i = 0; i < a->count; i++) {
        uint32_t s = a->dirty_slots[i];
        const Bucket4_56 *b = &a->buckets[s >> 2u];
        uint32_t lane = s & 3u;
        uint32_t rk = b->key_gen[lane] & GNO_SIMD4_KEY_MASK;
        if ((rk >> 9) == pg) {
            uint32_t off = rk & 511u;
            dp->vals[off] = b->val[lane];
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) { dp->dirty_bm[off >> 6] |= bit; dp->dirty_cnt++; }
            if (b->epoch_stamp[lane] == eg && !(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit; dp->epoch_cnt++;
            }
        }
    }
    a->dense[pg] = dp;
    a->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
    a->dense_list[a->dense_cnt++] = (uint16_t)pg;
    a->pages_promoted++;
}

static inline uint32_t pa56_exec_put(PackedArena56 *a, uint32_t rk, uint64_t val, const V56Workload *w,
                                     const PackedArena56 *parent_pa, uint32_t filter_gran,
                                     int *existed, uint64_t *old_val) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (__builtin_expect(a->dense_cnt != 0u, 0)) {
        DensePage56 *dp = a->dense[pg];
        if (dp) {
            *existed = 1;
            *old_val = dp->vals[off];
            dp->vals[off] = val;
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) {
                dp->dirty_bm[off >> 6] |= bit;
                dp->dirty_cnt++;
                a->total_dirty_est++;
                if (dp->dirty_cnt > a->max_pg_dirty) a->max_pg_dirty = dp->dirty_cnt;
            }
            if (!(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit;
                dp->epoch_cnt++;
                if (dp->epoch_cnt > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = dp->epoch_cnt;
            }
            return UINT32_MAX;
        }
    }

    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t eg = a->epoch_gen;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v56(rk, b_mask, a->hfn);
    Bucket4_56 *buckets = a->buckets;
#if defined(__SSE2__)
    const __m128i v_target = _mm_set1_epi32((int)target);
    const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_SIMD4_KEY_MASK));
    const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
    while (1) {
        Bucket4_56 *b = &buckets[b_idx];
        __m128i v_kg = _mm_load_si128((const __m128i *)b->key_gen);
        int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
            uint32_t slot = (b_idx << 2u) | lane;
            *existed = 1;
            *old_val = b->val[lane];
            b->val[lane] = val;
            if (b->epoch_stamp[lane] != eg) {
                b->epoch_stamp[lane] = eg;
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++a->page_epoch_cnt[pg];
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            }
            return slot;
        }
        int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xF));
            uint32_t slot = (b_idx << 2u) | lane;
            b->key_gen[lane] = target;
            b->epoch_stamp[lane] = eg;
            b->val[lane] = val;
            a->dirty_slots[a->count++] = slot;
            a->epoch_slots[a->epoch_cnt++] = slot;
            uint32_t pe = ++a->page_epoch_cnt[pg];
            if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            uint64_t pbit = 1ULL << (pg & 63u);
            if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                a->page_dirty_bm[pg >> 6] |= pbit;
                a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
            }
            if (__builtin_expect(filter_gran == GNO_SIMD4_FILTER_SECTOR64, 1)) {
                a->sector_dirty_bm[pg] |= (1ULL << (off >> 3));
            } else if (filter_gran == GNO_SIMD4_FILTER_LINE128) {
                a->sector_dirty_bm[pg] |= (1ULL << (off >> 4));
            }
            uint32_t pd = ++a->page_dirty_cnt[pg];
            if (pd == 1u) a->active_pages++;
            a->total_dirty_est++;
            if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
            *existed = 0;
            if (__builtin_expect(should_promote_v56(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult), 0)) {
                pa56_promote_page(a, pg, w, parent_pa);
            }
            return slot;
        }
        a->bucket_overflows++;
        b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        Bucket4_56 *b = &buckets[b_idx];
        for (uint32_t lane = 0; lane < 4u; lane++) {
            uint32_t kg = b->key_gen[lane];
            if (kg == target) {
                uint32_t slot = (b_idx << 2u) | lane;
                *existed = 1;
                *old_val = b->val[lane];
                b->val[lane] = val;
                if (b->epoch_stamp[lane] != eg) {
                    b->epoch_stamp[lane] = eg;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++a->page_epoch_cnt[pg];
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            if ((kg & ~GNO_SIMD4_KEY_MASK) != g_hi) {
                uint32_t slot = (b_idx << 2u) | lane;
                b->key_gen[lane] = target;
                b->epoch_stamp[lane] = eg;
                b->val[lane] = val;
                a->dirty_slots[a->count++] = slot;
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++a->page_epoch_cnt[pg];
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (filter_gran == GNO_SIMD4_FILTER_SECTOR64) {
                    a->sector_dirty_bm[pg] |= (1ULL << (off >> 3));
                } else if (filter_gran == GNO_SIMD4_FILTER_LINE128) {
                    a->sector_dirty_bm[pg] |= (1ULL << (off >> 4));
                }
                uint32_t pd = ++a->page_dirty_cnt[pg];
                if (pd == 1u) a->active_pages++;
                a->total_dirty_est++;
                if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
                *existed = 0;
                if (should_promote_v56(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult)) {
                    pa56_promote_page(a, pg, w, parent_pa);
                }
                return slot;
            }
        }
        a->bucket_overflows++;
        b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline void pa56_rec_put(PackedArena56 *a, uint32_t rk, uint64_t val, uint32_t filter_gran) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v56(rk, b_mask, a->hfn);
    Bucket4_56 *buckets = a->buckets;
#if defined(__SSE2__)
    const __m128i v_target = _mm_set1_epi32((int)target);
    const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_SIMD4_KEY_MASK));
    const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
    while (1) {
        Bucket4_56 *b = &buckets[b_idx];
        __m128i v_kg = _mm_load_si128((const __m128i *)b->key_gen);
        int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            b->val[(uint32_t)__builtin_ctz((unsigned)hit)] = val;
            return;
        }
        int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xF));
            b->key_gen[lane] = target;
            b->val[lane] = val;
            uint32_t pg = rk >> 9;
            uint64_t pbit = 1ULL << (pg & 63u);
            if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                a->page_dirty_bm[pg >> 6] |= pbit;
                a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
            }
            if (__builtin_expect(filter_gran == GNO_SIMD4_FILTER_SECTOR64, 1)) {
                a->sector_dirty_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
            } else if (filter_gran == GNO_SIMD4_FILTER_LINE128) {
                a->sector_dirty_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
            }
            return;
        }
        a->bucket_overflows++;
        b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        Bucket4_56 *b = &buckets[b_idx];
        for (uint32_t lane = 0; lane < 4u; lane++) {
            uint32_t kg = b->key_gen[lane];
            if (kg == target) {
                b->val[lane] = val;
                return;
            }
            if ((kg & ~GNO_SIMD4_KEY_MASK) != g_hi) {
                b->key_gen[lane] = target;
                b->val[lane] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (filter_gran == GNO_SIMD4_FILTER_SECTOR64) {
                    a->sector_dirty_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_SIMD4_FILTER_LINE128) {
                    a->sector_dirty_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
        }
        a->bucket_overflows++;
        b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline uint32_t pa56_total_unique_dirty(const PackedArena56 *pa) {
    uint32_t total = 0;
    if (pa->dense_cnt == 0u) return pa->count;
    for (uint32_t i = 0; i < pa->count; i++) {
        uint32_t s = pa->dirty_slots[i];
        uint32_t rk = pa->buckets[s >> 2u].key_gen[s & 3u] & GNO_SIMD4_KEY_MASK;
        if (!pa->dense[rk >> 9]) total++;
    }
    for (uint32_t i = 0; i < pa->dense_cnt; i++) total += pa->dense[pa->dense_list[i]]->dirty_cnt;
    return total;
}

typedef struct Simd4RingSeg {
    GnoSimd4IpcDesc     *descs;
    uint32_t             count;
    struct Simd4RingSeg *next;
} Simd4RingSeg;

typedef struct {
    Simd4RingSeg *head;
    Simd4RingSeg *tail;
    uint32_t      seg_cap;
} Simd4Ring;

static void simd4_ring_init(Simd4Ring *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    Simd4RingSeg *s = (Simd4RingSeg *)calloc(1, sizeof(Simd4RingSeg));
    s->descs = (GnoSimd4IpcDesc *)malloc(r->seg_cap * sizeof(GnoSimd4IpcDesc));
    r->head = r->tail = s;
}

static inline void simd4_ring_push(Simd4Ring *r, const GnoSimd4IpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        Simd4RingSeg *ns = (Simd4RingSeg *)calloc(1, sizeof(Simd4RingSeg));
        ns->descs = (GnoSimd4IpcDesc *)malloc(r->seg_cap * sizeof(GnoSimd4IpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}

static void simd4_ring_free(Simd4Ring *r) {
    Simd4RingSeg *s = r->head;
    while (s) {
        Simd4RingSeg *nx = s->next;
        free(s->descs); free(s);
        s = nx;
    }
}

typedef struct {
    uint32_t raw_key;
    uint64_t val;
} Simd4CkptRec;

typedef struct {
    Simd4CkptRec *recs;
    uint32_t      len;
} Simd4CkptSeg;

typedef struct {
    Simd4CkptSeg segs[GNO_SIMD4_NUM_CKPTS + 1u];
    uint32_t     num_segs;
    uint32_t     total_recs;
    uint32_t     max_pg_dirty_hint;
    uint32_t     active_pages_hint;
    uint64_t     compactions;
    uint64_t     written_bytes;
} Simd4CkptChain;

static void simd4_ckpt_free(Simd4CkptChain *c) {
    for (uint32_t i = 0; i < c->num_segs; i++) free(c->segs[i].recs);
    c->num_segs = 0; c->total_recs = 0; c->max_pg_dirty_hint = 0; c->active_pages_hint = 0;
}

static void simd4_ckpt_emit(Simd4CkptChain *c, PackedArena56 *pa, uint32_t rho_thresh_pct) {
    uint32_t k_unique = 0, k_epoch = 0;
    if (pa->dense_cnt == 0u) {
        k_unique = pa->count;
        k_epoch = pa->epoch_cnt;
    } else {
        for (uint32_t i = 0; i < pa->count; i++) {
            uint32_t s = pa->dirty_slots[i];
            uint32_t rk = pa->buckets[s >> 2u].key_gen[s & 3u] & GNO_SIMD4_KEY_MASK;
            if (!pa->dense[rk >> 9]) k_unique++;
        }
        for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
            uint32_t s = pa->epoch_slots[i];
            uint32_t rk = pa->buckets[s >> 2u].key_gen[s & 3u] & GNO_SIMD4_KEY_MASK;
            if (!pa->dense[rk >> 9]) k_epoch++;
        }
        for (uint32_t i = 0; i < pa->dense_cnt; i++) {
            DensePage56 *dp = pa->dense[pa->dense_list[i]];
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
        Simd4CkptRec *buf = (Simd4CkptRec *)malloc((k_unique ? k_unique : 1u) * sizeof(Simd4CkptRec));
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t s = pa->dirty_slots[i];
                const Bucket4_56 *b = &pa->buckets[s >> 2u];
                uint32_t lane = s & 3u;
                buf[idx].raw_key = b->key_gen[lane] & GNO_SIMD4_KEY_MASK;
                buf[idx].val = b->val[lane];
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->count; i++) {
                uint32_t s = pa->dirty_slots[i];
                const Bucket4_56 *b = &pa->buckets[s >> 2u];
                uint32_t lane = s & 3u;
                uint32_t rk = b->key_gen[lane] & GNO_SIMD4_KEY_MASK;
                if (!pa->dense[rk >> 9]) { buf[idx].raw_key = rk; buf[idx].val = b->val[lane]; idx++; }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage56 *dp = pa->dense[pg];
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
        Simd4CkptRec *buf = (Simd4CkptRec *)malloc((k_epoch ? k_epoch : 1u) * sizeof(Simd4CkptRec));
        uint32_t idx = 0;
        if (pa->dense_cnt == 0u) {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t s = pa->epoch_slots[i];
                const Bucket4_56 *b = &pa->buckets[s >> 2u];
                uint32_t lane = s & 3u;
                buf[idx].raw_key = b->key_gen[lane] & GNO_SIMD4_KEY_MASK;
                buf[idx].val = b->val[lane];
                idx++;
            }
        } else {
            for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                uint32_t s = pa->epoch_slots[i];
                const Bucket4_56 *b = &pa->buckets[s >> 2u];
                uint32_t lane = s & 3u;
                uint32_t rk = b->key_gen[lane] & GNO_SIMD4_KEY_MASK;
                if (!pa->dense[rk >> 9]) { buf[idx].raw_key = rk; buf[idx].val = b->val[lane]; idx++; }
            }
            for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                uint32_t pg = pa->dense_list[i];
                DensePage56 *dp = pa->dense[pg];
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
            for (uint32_t i = 0; i < PACKED56_NUM_BUCKETS; i++) {
                pa->buckets[i].epoch_stamp[0] = 0u;
                pa->buckets[i].epoch_stamp[1] = 0u;
                pa->buckets[i].epoch_stamp[2] = 0u;
                pa->buckets[i].epoch_stamp[3] = 0u;
            }
            pa->epoch_gen = 1u;
        }
        pa->epoch_cnt = 0;
        if (pa->touched_cnt < 128u) {
            for (uint32_t i = 0; i < pa->touched_cnt; i++) pa->page_epoch_cnt[pa->touched_pages[i]] = 0u;
        } else {
            memset(pa->page_epoch_cnt, 0, sizeof(pa->page_epoch_cnt));
        }
    }
    pa->max_epoch_pg_dirty = 0;
    for (uint32_t i = 0; i < pa->dense_cnt; i++) {
        DensePage56 *dp = pa->dense[pa->dense_list[i]];
        memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
        dp->epoch_cnt = 0;
    }
}

typedef struct {
    const V56Workload *w;
    GnoSimd4Config     cfg;
    uint32_t           mode;
    uint32_t           filter_gran;
    PackedArena56     *gen1_pa[GNO_SIMD4_GEN1_END];
    GnoSimd4CapEntry  *caps[GNO_SIMD4_GEN1_END];
    uint32_t           cap_cnt[GNO_SIMD4_GEN1_END];
    Simd4Ring          rings[GNO_SIMD4_NUM_ASIDS];
    Simd4CkptChain     chains[GNO_SIMD4_NUM_ASIDS];

    uint32_t           dag_q[32];
    _Atomic uint32_t   dag_ready[32];
    _Atomic uint32_t   dag_head;
    _Atomic uint32_t   dag_tail;
    _Atomic uint32_t   dag_done;
    _Atomic uint64_t   p0_dirty_sum;
    _Atomic uint32_t   p0_done_cnt;

    _Atomic uint32_t   rec_next_asid;
    uint64_t           asid_rec_xor[GNO_SIMD4_NUM_ASIDS];
    uint64_t           asid_rec_promoted[GNO_SIMD4_NUM_ASIDS];
    uint64_t           asid_pass0_skips[GNO_SIMD4_NUM_ASIDS];
    uint64_t           asid_filter_ipc_skips[GNO_SIMD4_NUM_ASIDS];
    uint64_t           asid_filter_rec_skips[GNO_SIMD4_NUM_ASIDS];
    uint64_t           asid_slot_undos[GNO_SIMD4_NUM_ASIDS];

    uint64_t asid_read_xor[GNO_SIMD4_NUM_ASIDS];
    uint64_t asid_ipc_xor[GNO_SIMD4_NUM_ASIDS];
    uint64_t asid_faults[GNO_SIMD4_NUM_ASIDS];
    uint64_t asid_cap_faults[GNO_SIMD4_NUM_ASIDS];
    uint64_t asid_comm_w[GNO_SIMD4_NUM_ASIDS];
    uint64_t asid_abort_w[GNO_SIMD4_NUM_ASIDS];
    uint64_t asid_ipc_comm[GNO_SIMD4_NUM_ASIDS];
    uint64_t asid_ipc_abort[GNO_SIMD4_NUM_ASIDS];
    uint64_t asid_exec_promoted[GNO_SIMD4_NUM_ASIDS];
    double   asid_ipc_us[GNO_SIMD4_NUM_ASIDS];
    double   asid_ckpt_us[GNO_SIMD4_NUM_ASIDS];
} V56Shared;

static inline uint32_t predict_recs_v56(const V56Shared *sh, uint32_t asid) {
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 2048u;
    double avg_dirty = (double)atomic_load_explicit(&sh->p0_dirty_sum, memory_order_relaxed) / (double)done;
    double ratio = (double)sh->w->p1_len[asid] / (double)(sh->w->p0_len[1] ? sh->w->p0_len[1] : 1u);
    double pred = avg_dirty * pow(ratio > 0.1 ? ratio : 0.1, 0.85) * ((double)sh->cfg.headroom_pct / 100.0);
    return (uint32_t)pred + 64u;
}

static inline void dag_enqueue_v56(V56Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

typedef struct {
    uint32_t raw_key;
    uint32_t slot;
    int      existed;
    uint64_t old_val;
} Simd4Undo;

static void exec_phase0_v56(V56Shared *sh, uint32_t a) {
    const V56Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    PackedArena56 *pa = sh->gen1_pa[a];
    uint32_t est_w = (w->p0_len[a] * 60u) / 100u + 64u;
    pa56_reset(pa, sh->cfg.hash_fn, est_w, sh->cfg.promote_thresh, sh->cfg.skew_mult, sh->cfg.load_factor_pct, fgran);

    uint32_t n = w->p0_len[a];
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t msg_seq = 0;

    Simd4Undo undo[GNO_SIMD4_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, slot_undos = 0;
    double t_ipc = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_SIMD4_TX_BATCH, tx++) {
        uint32_t end = base + GNO_SIMD4_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        for (uint32_t i = base; i < end; i++) {
            const V56Op *op = &w->p0_ops[a][i];
            uint32_t pg = op->raw_key >> 9;
            if (op->op == GNO_SIMD4_OP_WRITE) {
                if (__builtin_expect(!(w->page_perms[pg] & GNO_SIMD4_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa56_exec_put(pa, op->raw_key, op->val, w, NULL, fgran, &ex, &ov);
                    undo[ulen].raw_key = op->raw_key;
                    undo[ulen].slot = slot;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = pa56_read_with_parent(w, pa, NULL, op->raw_key, fgran);
                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint64_t rv = undo[u].existed ? undo[u].old_val : w->root_pages[pg][off];
                DensePage56 *dp = (pa->dense_cnt != 0u) ? pa->dense[pg] : NULL;
                if (dp) {
                    dp->vals[off] = rv;
                } else {
                    uint32_t s = undo[u].slot;
                    pa->buckets[s >> 2u].val[s & 3u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen; ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key56(&w->p0_ops[a][base], end - base, m);
                uint32_t cid = sh->cap_cnt[a]++;
                uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_SIMD4_CAP_CONSUME : (GNO_SIMD4_CAP_R | GNO_SIMD4_CAP_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a; sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_SIMD4_SLICE_WORDS; sh->caps[a][cid].perms = perms;
                sh->caps[a][cid].gen_tag = gtag; sh->caps[a][cid].revoked = 0u;

                GnoSimd4IpcDesc d;
                d.cap_id = cid; d.sender_asid = a; d.base_key = bk;
                d.slice_words = GNO_SIMD4_SLICE_WORDS; d.gen_tag = gtag;
                simd4_ring_push(&sh->rings[dst], &d);

                if ((msg_seq % 16u) == 5u) { sh->caps[a][cid].revoked = 1u; sh->caps[a][cid].gen_tag++; }
                ipc_comm++; msg_seq++;
            }
            t_ipc += (now_us() - ti0);
        }
    }

    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_ipc_comm[a] += ipc_comm;
    sh->asid_ipc_abort[a] += ipc_abort;
    sh->asid_ipc_us[a] += t_ipc;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
    atomic_fetch_add_explicit(&sh->p0_dirty_sum, pa56_total_unique_dirty(pa), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    dag_enqueue_v56(sh, a);
    dag_enqueue_v56(sh, c0);
    dag_enqueue_v56(sh, c1);
}

static void exec_phase1_v56(V56Shared *sh, uint32_t a, PackedArena56 *pa) {
    const V56Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t parent_idx = (a >= GNO_SIMD4_GEN1_END) ? (1u + (a - GNO_SIMD4_GEN1_END) / 2u) : a;
    const PackedArena56 *parent_pa = sh->gen1_pa[parent_idx];

    uint64_t ipc_xor = 0, cap_faults = 0, ipc_chunks_skipped = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;

    if (a >= GNO_SIMD4_GEN1_END) {
        double ti0 = now_us();
        for (Simd4RingSeg *seg = sh->rings[a].head; seg; seg = seg->next) {
            for (uint32_t m = 0; m < seg->count; m++) {
                const GnoSimd4IpcDesc *d = &seg->descs[m];
                const GnoSimd4CapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
                if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_SIMD4_CAP_R)) {
                    cap_faults++;
                    continue;
                }
                uint64_t acc = 0;
                uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
                uint32_t pg = d->base_key >> 9;
                uint32_t off = d->base_key & 511u;
                const PackedArena56 *spa = sh->gen1_pa[d->sender_asid];
                if (spa->dense_cnt != 0u && spa->dense[pg]) {
                    const uint64_t *dp = &spa->dense[pg]->vals[off];
                    for (uint32_t j = 0; j < GNO_SIMD4_SLICE_WORDS; j++)
                        acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ dp[j];
                } else if (fgran == GNO_SIMD4_FILTER_SECTOR64) {
                    uint32_t sbm = (uint32_t)((spa->sector_dirty_bm[pg] >> (off >> 3)) & 0xFFULL);
                    const uint64_t *rp = w->root_pages[pg];
                    if (sbm == 0u) {
                        ipc_chunks_skipped += 8ULL;
                        for (uint32_t j = 0; j < GNO_SIMD4_SLICE_WORDS; j++)
                            acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ rp[off + j];
                    } else {
                        for (uint32_t c = 0; c < 8u; c++) {
                            uint32_t coff = off + (c << 3);
                            uint32_t cbase = d->base_key + (c << 3);
                            if (!(sbm & (1u << c))) {
                                ipc_chunks_skipped++;
                                for (uint32_t j = 0; j < 8u; j++)
                                    acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ rp[coff + j];
                            } else {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa56_sparse_probe_direct(spa, cbase + j, &v)) v = rp[coff + j];
                                    acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                                }
                            }
                        }
                    }
                } else if (fgran == GNO_SIMD4_FILTER_LINE128) {
                    uint32_t lbm = (uint32_t)((spa->sector_dirty_bm[pg] >> (off >> 4)) & 0xFULL);
                    const uint64_t *rp = w->root_pages[pg];
                    if (lbm == 0u) {
                        ipc_chunks_skipped += 4ULL;
                        for (uint32_t j = 0; j < GNO_SIMD4_SLICE_WORDS; j++)
                            acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ rp[off + j];
                    } else {
                        for (uint32_t c = 0; c < 4u; c++) {
                            uint32_t coff = off + (c << 4);
                            uint32_t cbase = d->base_key + (c << 4);
                            if (!(lbm & (1u << c))) {
                                ipc_chunks_skipped++;
                                for (uint32_t j = 0; j < 16u; j++)
                                    acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ rp[coff + j];
                            } else {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa56_sparse_probe_direct(spa, cbase + j, &v)) v = rp[coff + j];
                                    acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                                }
                            }
                        }
                    }
                } else if (!(spa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                    const uint64_t *rp = &w->root_pages[pg][off];
                    for (uint32_t j = 0; j < GNO_SIMD4_SLICE_WORDS; j++)
                        acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ rp[j];
                } else {
                    for (uint32_t j = 0; j < GNO_SIMD4_SLICE_WORDS; j++) {
                        uint64_t v = pa56_read_with_parent(w, NULL, spa, d->base_key + j, GNO_SIMD4_FILTER_PAGE);
                        acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ v;
                    }
                }
                ipc_xor ^= acc;
            }
        }
        t_ipc = now_us() - ti0;
    }

    uint32_t expected = predict_recs_v56(sh, a);
    uint32_t safe_exp = expected * 2u;
    uint32_t cap_writes = (w->p1_len[a] * 60u) / 100u + 64u;
    if (safe_exp > cap_writes) safe_exp = cap_writes;
    pa56_reset(pa, sh->cfg.hash_fn, safe_exp, sh->cfg.promote_thresh, sh->cfg.skew_mult, sh->cfg.load_factor_pct, fgran);

    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_SIMD4_NUM_CKPTS;
    if (epoch_len < GNO_SIMD4_TX_BATCH) epoch_len = GNO_SIMD4_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;

    Simd4Undo undo[GNO_SIMD4_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, slot_undos = 0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_SIMD4_TX_BATCH, tx++) {
        uint32_t end = base + GNO_SIMD4_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        for (uint32_t i = base; i < end; i++) {
            const V56Op *op = &w->p1_ops[a][i];
            uint32_t pg = op->raw_key >> 9;
            if (op->op == GNO_SIMD4_OP_WRITE) {
                if (__builtin_expect(!(w->page_perms[pg] & GNO_SIMD4_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa56_exec_put(pa, op->raw_key, op->val, w, parent_pa, fgran, &ex, &ov);
                    undo[ulen].raw_key = op->raw_key;
                    undo[ulen].slot = slot;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = pa56_read_with_parent(w, pa, parent_pa, op->raw_key, fgran);
                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint64_t rv = undo[u].existed
                    ? undo[u].old_val
                    : pa56_read_with_parent(w, NULL, parent_pa, rk, fgran);
                DensePage56 *dp = (pa->dense_cnt != 0u) ? pa->dense[pg] : NULL;
                if (dp) {
                    dp->vals[off] = rv;
                } else {
                    uint32_t s = undo[u].slot;
                    pa->buckets[s >> 2u].val[s & 3u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_SIMD4_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            simd4_ckpt_emit(&sh->chains[a], pa, sh->cfg.rho_thresh_pct);
            t_ckpt += (now_us() - tc0);
            ckpts_done++; next_ckpt += epoch_len;
        }
    }

    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_ipc_xor[a] ^= ipc_xor;
    sh->asid_faults[a] += faults;
    sh->asid_cap_faults[a] += cap_faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_filter_ipc_skips[a] += ipc_chunks_skipped;
    sh->asid_ipc_us[a] += t_ipc;
    sh->asid_ckpt_us[a] += t_ckpt;
}

static void exec_dag_loop_v56(V56Shared *sh, PackedArena56 *pa) {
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
            if (task & 0x100u) exec_phase0_v56(sh, task & 0xFFu);
            else exec_phase1_v56(sh, task, pa);
            atomic_fetch_add_explicit(&sh->dag_done, 1u, memory_order_release);
        }
    }
}

static void recover_asid_v56(V56Shared *sh, uint32_t a, PackedArena56 *arena) {
    const V56Workload *w = sh->w;
    const Simd4CkptChain *ch = &sh->chains[a];
    uint32_t fgran = sh->filter_gran;
    uint32_t parent_idx = (a >= GNO_SIMD4_GEN1_END) ? (1u + (a - GNO_SIMD4_GEN1_END) / 2u) : a;
    const PackedArena56 *parent_pa = sh->gen1_pa[parent_idx];

    pa56_reset(arena, sh->cfg.hash_fn, ch->total_recs, sh->cfg.promote_thresh, sh->cfg.skew_mult, sh->cfg.load_factor_pct, fgran);
    uint64_t promoted = 0, pass0_skipped = 0, rec_probes_skipped = 0;

    int can_promote = (sh->cfg.pre_promote_rec && sh->cfg.promote_thresh < 512u &&
                       should_promote_v56(ch->max_pg_dirty_hint, ch->total_recs, ch->active_pages_hint,
                                          sh->cfg.promote_thresh, sh->cfg.skew_mult));

    if (!can_promote) {
        pass0_skipped = 1ULL;
    } else {
        uint16_t pg_cnt[GNO_SIMD4_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_SIMD4_NUM_PAGES];
        uint32_t touched_cnt = 0;
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Simd4CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t pg = recs[i].raw_key >> 9;
                if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                pg_cnt[pg]++;
            }
        }
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (should_promote_v56(pg_cnt[pg], ch->total_recs, touched_cnt, sh->cfg.promote_thresh, sh->cfg.skew_mult) &&
                arena->dense_cnt < GNO_SIMD4_MAX_DENSE_POOL) {
                DensePage56 *dp = &arena->dense_pool[arena->dense_cnt];
                pa56_copy_parent_page(dp->vals, pg, w, parent_pa);
                arena->dense[pg] = dp;
                arena->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
                arena->dense_list[arena->dense_cnt++] = (uint16_t)pg;
                promoted++;
            }
        }
    }

    if (arena->dense_cnt == 0u) {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Simd4CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                pa56_rec_put(arena, recs[i].raw_key, recs[i].val, fgran);
            }
        }
    } else {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Simd4CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t rk = recs[i].raw_key;
                DensePage56 *dp = arena->dense[rk >> 9];
                if (dp) dp->vals[rk & 511u] = recs[i].val;
                else pa56_rec_put(arena, rk, recs[i].val, fgran);
            }
        }
    }

    uint64_t rxor = 0;
    uint32_t shift = (fgran == GNO_SIMD4_FILTER_SECTOR64) ? 3u : 4u;
    for (uint32_t blk = 0; blk < (GNO_SIMD4_NUM_PAGES / 64u); blk++) {
        uint64_t a_dbm = arena->dense_bm[blk];
        uint64_t a_sbm = arena->page_dirty_bm[blk];
        uint64_t p_dbm = parent_pa->dense_bm[blk];
        uint64_t p_sbm = parent_pa->page_dirty_bm[blk];
        uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;
        uint32_t base_p = blk << 6;
        if (any_bm == 0ULL) {
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                const uint64_t *rp = w->root_pages[p];
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    rxor ^= mix64(((uint64_t)a << 32) | ((p << 9) | off)) ^ rp[off];
                }
            }
            continue;
        }
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t p = base_p + k;
            uint64_t bit = 1ULL << k;
            if (!(any_bm & bit)) {
                const uint64_t *rp = w->root_pages[p];
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    rxor ^= mix64(((uint64_t)a << 32) | ((p << 9) | off)) ^ rp[off];
                }
            } else if (a_dbm & bit) {
                const uint64_t *dp = arena->dense[p]->vals;
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    rxor ^= mix64(((uint64_t)a << 32) | ((p << 9) | off)) ^ dp[off];
                }
            } else {
                uint64_t asbm = (a_sbm & bit) ? ((fgran != GNO_SIMD4_FILTER_PAGE) ? arena->sector_dirty_bm[p] : ~0ULL) : 0ULL;
                int p_is_dense = (p_dbm & bit) ? 1 : 0;
                uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((fgran != GNO_SIMD4_FILTER_PAGE) ? parent_pa->sector_dirty_bm[p] : ~0ULL) : 0ULL;
                const uint64_t *base_ptr = p_is_dense ? parent_pa->dense[p]->vals : w->root_pages[p];
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    uint32_t rk = (p << 9) | off;
                    uint64_t sbit = 1ULL << (off >> shift);
                    uint64_t v = 0;
                    int found = 0;
                    if (asbm & sbit) {
                        found = pa56_sparse_probe_direct(arena, rk, &v);
                    } else if (a_sbm & bit) {
                        rec_probes_skipped++;
                    }
                    if (!found) {
                        if (p_is_dense) {
                            v = base_ptr[off];
                        } else if (psbm & sbit) {
                            if (!pa56_sparse_probe_direct(parent_pa, rk, &v)) v = base_ptr[off];
                        } else {
                            if (p_sbm & bit) rec_probes_skipped++;
                            v = base_ptr[off];
                        }
                    }
                    rxor ^= mix64(((uint64_t)a << 32) | rk) ^ v;
                }
            }
        }
    }

    sh->asid_rec_xor[a] = rxor;
    sh->asid_rec_promoted[a] = promoted;
    sh->asid_pass0_skips[a] = pass0_skipped;
    sh->asid_filter_rec_skips[a] = rec_probes_skipped;
}

typedef struct {
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    pthread_t        threads[GNO_SIMD4_MAX_WORKERS];
    PackedArena56    gen1_bank[GNO_SIMD4_GEN1_END];
    PackedArena56    worker_arenas[GNO_SIMD4_MAX_WORKERS];
    uint32_t         n_spawned;
    int              initialized;
    _Atomic int      shutdown;
    _Atomic uint64_t job_epoch;
    _Atomic uint32_t job_kind;
    _Atomic uint32_t active_workers;
    _Atomic uint32_t workers_done;
    V56Shared       *cur_sh;
} GnoSimd4Pool;

static GnoSimd4Pool g_pool56;

static void *persistent_worker_v56(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint64_t last_epoch = 0;
    while (1) {
        uint64_t ep = atomic_load_explicit(&g_pool56.job_epoch, memory_order_acquire);
        if (ep == last_epoch) {
            for (int spin = 0; spin < 4000; spin++) {
                ep = atomic_load_explicit(&g_pool56.job_epoch, memory_order_acquire);
                if (ep != last_epoch || atomic_load_explicit(&g_pool56.shutdown, memory_order_acquire)) break;
            }
            if (ep == last_epoch) {
                pthread_mutex_lock(&g_pool56.mu);
                while ((ep = atomic_load_explicit(&g_pool56.job_epoch, memory_order_acquire)) == last_epoch &&
                       !atomic_load_explicit(&g_pool56.shutdown, memory_order_acquire)) {
                    pthread_cond_wait(&g_pool56.cv, &g_pool56.mu);
                }
                pthread_mutex_unlock(&g_pool56.mu);
            }
        }
        if (atomic_load_explicit(&g_pool56.shutdown, memory_order_acquire)) break;
        last_epoch = ep;

        uint32_t aw = atomic_load_explicit(&g_pool56.active_workers, memory_order_acquire);
        if (tid < aw) {
            V56Shared *sh = g_pool56.cur_sh;
            uint32_t kind = atomic_load_explicit(&g_pool56.job_kind, memory_order_acquire);
            if (kind == 1u) {
                exec_dag_loop_v56(sh, &g_pool56.worker_arenas[tid]);
            } else if (kind == 2u) {
                while (1) {
                    uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                    if (a >= GNO_SIMD4_NUM_ASIDS) break;
                    recover_asid_v56(sh, a, &g_pool56.worker_arenas[tid]);
                }
            }
            atomic_fetch_add_explicit(&g_pool56.workers_done, 1u, memory_order_release);
        }
    }
    return NULL;
}

static void pool56_ensure(uint32_t workers) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_SIMD4_MAX_WORKERS) workers = GNO_SIMD4_MAX_WORKERS;
    if (!g_pool56.initialized) {
        memset(&g_pool56, 0, sizeof(g_pool56));
        pthread_mutex_init(&g_pool56.mu, NULL);
        pthread_cond_init(&g_pool56.cv, NULL);
        for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) pa56_init(&g_pool56.gen1_bank[a]);
        pa56_init(&g_pool56.worker_arenas[0]);
        g_pool56.n_spawned = 1u;
        g_pool56.initialized = 1;
    }
    while (g_pool56.n_spawned < workers) {
        uint32_t tid = g_pool56.n_spawned;
        pa56_init(&g_pool56.worker_arenas[tid]);
        pthread_create(&g_pool56.threads[tid], NULL, persistent_worker_v56, (void *)(uintptr_t)tid);
        g_pool56.n_spawned++;
    }
}

void gno_v56_pool_shutdown(void) {
    if (!g_pool56.initialized) return;
    pthread_mutex_lock(&g_pool56.mu);
    atomic_store_explicit(&g_pool56.shutdown, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool56.cv);
    pthread_mutex_unlock(&g_pool56.mu);
    for (uint32_t t = 1; t < g_pool56.n_spawned; t++) {
        pthread_join(g_pool56.threads[t], NULL);
        pa56_free(&g_pool56.worker_arenas[t]);
    }
    pa56_free(&g_pool56.worker_arenas[0]);
    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) pa56_free(&g_pool56.gen1_bank[a]);
    pthread_cond_destroy(&g_pool56.cv);
    pthread_mutex_destroy(&g_pool56.mu);
    g_pool56.initialized = 0;
    g_pool56.n_spawned = 0;
}

static void pool56_dispatch(V56Shared *sh, uint32_t workers, uint32_t kind) {
    if (workers <= 1u) {
        if (kind == 1u) {
            exec_dag_loop_v56(sh, &g_pool56.worker_arenas[0]);
        } else {
            while (1) {
                uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                if (a >= GNO_SIMD4_NUM_ASIDS) break;
                recover_asid_v56(sh, a, &g_pool56.worker_arenas[0]);
            }
        }
        return;
    }
    g_pool56.cur_sh = sh;
    atomic_store_explicit(&g_pool56.job_kind, kind, memory_order_relaxed);
    atomic_store_explicit(&g_pool56.active_workers, workers, memory_order_relaxed);
    atomic_store_explicit(&g_pool56.workers_done, 0u, memory_order_release);

    pthread_mutex_lock(&g_pool56.mu);
    atomic_fetch_add_explicit(&g_pool56.job_epoch, 1ULL, memory_order_release);
    pthread_cond_broadcast(&g_pool56.cv);
    pthread_mutex_unlock(&g_pool56.mu);

    if (kind == 1u) {
        exec_dag_loop_v56(sh, &g_pool56.worker_arenas[0]);
    } else {
        while (1) {
            uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
            if (a >= GNO_SIMD4_NUM_ASIDS) break;
            recover_asid_v56(sh, a, &g_pool56.worker_arenas[0]);
        }
    }
    uint32_t need = workers - 1u;
    uint32_t spins = 0;
    while (atomic_load_explicit(&g_pool56.workers_done, memory_order_acquire) < need) {
        if (++spins > 2048u) { sched_yield(); spins = 0; }
    }
}

static void run_v56_kernel(const V56Workload *w, const GnoSimd4Config *cfg, uint32_t mode,
                           uint32_t workers, GnoSimd4BenchResult *res) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_SIMD4_MAX_WORKERS) workers = GNO_SIMD4_MAX_WORKERS;
    pool56_ensure(workers);

    uint64_t sparse_resets_before = 0, wraps_before = 0, overflows_before = 0;
    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) {
        sparse_resets_before += g_pool56.gen1_bank[a].sparse_resets;
        wraps_before += g_pool56.gen1_bank[a].gen_wraps;
        overflows_before += g_pool56.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_before += g_pool56.worker_arenas[t].sparse_resets;
        wraps_before += g_pool56.worker_arenas[t].gen_wraps;
        overflows_before += g_pool56.worker_arenas[t].bucket_overflows;
    }

    double t0 = now_us();
    V56Shared *sh = (V56Shared *)calloc(1, sizeof(V56Shared));
    sh->w = w;
    sh->cfg = *cfg;
    sh->mode = mode;
    sh->filter_gran = cfg->filter_gran;
    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) sh->gen1_pa[a] = &g_pool56.gen1_bank[a];

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_SIMD4_TX_BATCH - 1u) / GNO_SIMD4_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) {
        sh->caps[a] = (GnoSimd4CapEntry *)malloc(max_caps * sizeof(GnoSimd4CapEntry));
    }
    for (uint32_t c = GNO_SIMD4_GEN1_END; c < GNO_SIMD4_NUM_ASIDS; c++) {
        simd4_ring_init(&sh->rings[c], cfg->ipc_ring_bits);
    }
    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) {
        dag_enqueue_v56(sh, 0x100u | a);
    }

    pool56_dispatch(sh, workers, 1u);

    double tr0 = now_us();
    atomic_store_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
    pool56_dispatch(sh, workers, 2u);
    double t_rec = now_us() - tr0;

    uint64_t read_xor = 0, ipc_xor = 0, rec_xor = 0, faults = 0, cap_faults = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t prom_ex = 0, prom_rec = 0, pass0_skips = 0;
    uint64_t ipc_skips = 0, rec_skips = 0, slot_undos = 0;
    uint64_t retained_b = 0, written_b = 0, compactions = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;

    for (uint32_t a = 1; a < GNO_SIMD4_NUM_ASIDS; a++) {
        read_xor ^= sh->asid_read_xor[a];
        ipc_xor ^= sh->asid_ipc_xor[a];
        rec_xor ^= sh->asid_rec_xor[a];
        faults += sh->asid_faults[a];
        cap_faults += sh->asid_cap_faults[a];
        comm_w += sh->asid_comm_w[a];
        abort_w += sh->asid_abort_w[a];
        ipc_comm += sh->asid_ipc_comm[a];
        ipc_abort += sh->asid_ipc_abort[a];
        prom_ex += sh->asid_exec_promoted[a];
        prom_rec += sh->asid_rec_promoted[a];
        pass0_skips += sh->asid_pass0_skips[a];
        ipc_skips += sh->asid_filter_ipc_skips[a];
        rec_skips += sh->asid_filter_rec_skips[a];
        slot_undos += sh->asid_slot_undos[a];
        retained_b += (uint64_t)sh->chains[a].total_recs * 16ULL;
        written_b += sh->chains[a].written_bytes;
        compactions += sh->chains[a].compactions;
        t_ipc += sh->asid_ipc_us[a];
        t_ckpt += sh->asid_ckpt_us[a];
        simd4_ckpt_free(&sh->chains[a]);
    }
    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) free(sh->caps[a]);
    for (uint32_t c = GNO_SIMD4_GEN1_END; c < GNO_SIMD4_NUM_ASIDS; c++) simd4_ring_free(&sh->rings[c]);
    free(sh);

    uint64_t sparse_resets_after = 0, wraps_after = 0, overflows_after = 0;
    for (uint32_t a = 1; a < GNO_SIMD4_GEN1_END; a++) {
        sparse_resets_after += g_pool56.gen1_bank[a].sparse_resets;
        wraps_after += g_pool56.gen1_bank[a].gen_wraps;
        overflows_after += g_pool56.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_after += g_pool56.worker_arenas[t].sparse_resets;
        wraps_after += g_pool56.worker_arenas[t].gen_wraps;
        overflows_after += g_pool56.worker_arenas[t].bucket_overflows;
    }

    double elapsed = now_us() - t0;
    double ipc_norm = t_ipc / (double)workers;
    double ckpt_norm = t_ckpt / (double)workers;
    double exec_only = elapsed - t_rec - ipc_norm - ckpt_norm;
    if (exec_only < 0.0) exec_only = 0.0;

    memset(res, 0, sizeof(*res));
    res->mode = mode;
    res->workers_used = workers;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->elapsed_us = elapsed;
    res->exec_us = exec_only;
    res->ipc_us = ipc_norm;
    res->ckpt_us = ckpt_norm;
    res->recover_us = t_rec;
    res->m_ops_per_sec = (elapsed > 0.0) ? ((double)w->n_ops / elapsed) : 0.0;
    res->read_xor_64 = read_xor;
    res->ipc_xor_64 = ipc_xor;
    res->recovered_xor_64 = rec_xor;
    res->retained_bytes = retained_b;
    res->written_bytes = written_b;
    res->ipc_payload_copied_bytes = 0ULL;
    res->pages_promoted_exec = prom_ex;
    res->pages_promoted_rec = prom_rec;
    res->rec_pass0_skips = pass0_skips;
    res->filter_ipc_chunks_skipped = ipc_skips;
    res->filter_rec_probes_skipped = rec_skips;
    res->slot_direct_undos = slot_undos;
    res->sparse_resets = sparse_resets_after - sparse_resets_before;
    res->gen_wraps = wraps_after - wraps_before;
    res->bucket_overflows = overflows_after - overflows_before;
    res->ipc_msgs_committed = ipc_comm;
    res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_faults;
    res->compactions = compactions;
    res->fault_cnt = faults;
    res->committed_writes = comm_w;
    res->aborted_writes = abort_w;
}

int gno_v56_run_simd4_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                            uint32_t seed, const GnoSimd4Config *cfg, GnoSimd4BenchResult *out) {
    V56Workload w;
    build_workload_v56(&w, n_ops, regime, seed);
    if (mode == GNO_SIMD4_MODE_POSIX) {
        run_posix_v56(&w, out);
    } else {
        run_v56_kernel(&w, cfg, mode, workers, out);
    }
    free_workload_v56(&w);
    return 0;
}
'''


class _GnoSimd4ConfigC(ctypes.Structure):
    _fields_ = [
        ("rho_thresh_pct", ctypes.c_uint32),
        ("promote_thresh", ctypes.c_uint32),
        ("skew_mult", ctypes.c_uint32),
        ("pre_promote_rec", ctypes.c_uint32),
        ("headroom_pct", ctypes.c_uint32),
        ("hash_fn", ctypes.c_uint32),
        ("ipc_ring_bits", ctypes.c_uint32),
        ("filter_gran", ctypes.c_uint32),
        ("load_factor_pct", ctypes.c_uint32),
    ]


class _GnoSimd4BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("regime", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("ipc_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("recover_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("read_xor_64", ctypes.c_uint64),
        ("ipc_xor_64", ctypes.c_uint64),
        ("recovered_xor_64", ctypes.c_uint64),
        ("retained_bytes", ctypes.c_uint64),
        ("written_bytes", ctypes.c_uint64),
        ("ipc_payload_copied_bytes", ctypes.c_uint64),
        ("pages_promoted_exec", ctypes.c_uint64),
        ("pages_promoted_rec", ctypes.c_uint64),
        ("exec_p0_alloc_calls", ctypes.c_uint64),
        ("exec_p1_alloc_calls", ctypes.c_uint64),
        ("recovery_alloc_calls", ctypes.c_uint64),
        ("rec_pass0_skips", ctypes.c_uint64),
        ("filter_ipc_chunks_skipped", ctypes.c_uint64),
        ("filter_rec_probes_skipped", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("sparse_resets", ctypes.c_uint64),
        ("gen_wraps", ctypes.c_uint64),
        ("bucket_overflows", ctypes.c_uint64),
        ("ipc_msgs_committed", ctypes.c_uint64),
        ("ipc_msgs_aborted", ctypes.c_uint64),
        ("cap_fault_cnt", ctypes.c_uint64),
        ("compactions", ctypes.c_uint64),
        ("fault_cnt", ctypes.c_uint64),
        ("committed_writes", ctypes.c_uint64),
        ("aborted_writes", ctypes.c_uint64),
        ("exec_rehashes", ctypes.c_uint64),
        ("recovery_rehashes", ctypes.c_uint64),
    ]


_LIB56_CACHE = None
_BUILD56_DIR = None


def _shutdown_v56_pool() -> None:
    if _LIB56_CACHE is not None:
        try:
            _LIB56_CACHE.gno_v56_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v56_pool)


def _load_v56_lib() -> ctypes.CDLL:
    global _LIB56_CACHE, _BUILD56_DIR
    if _LIB56_CACHE is not None:
        return _LIB56_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    if _BUILD56_DIR is None:
        _BUILD56_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    key = hashlib.sha256(_V56_C_SOURCE.encode("utf-8")).hexdigest()[:12]
    so_path = os.path.join(_BUILD56_DIR.name, f"libgno_v56_{key}.so")
    if not os.path.exists(so_path):
        c_path = os.path.join(_BUILD56_DIR.name, f"gno_v56_{key}.c")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(_V56_C_SOURCE)
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_path, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v56_run_simd4_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoSimd4ConfigC), ctypes.POINTER(_GnoSimd4BenchResultC),
    ]
    lib.gno_v56_run_simd4_bench.restype = ctypes.c_int
    lib.gno_v56_pool_shutdown.argtypes = []
    lib.gno_v56_pool_shutdown.restype = None
    _LIB56_CACHE = lib
    return lib


from experiments.v48.runtime import eval_ipc_python_oracle as eval_simd4_python_oracle

_MODE56_MAP = {
    "posix_pipe_criu": 0,
    "v56_simd4_bucket": 1,
}


class GnoV56NativeKernel(_BaseKernel):
    """v5.6 Kernel exposing 64B cache-line-aligned 4-way SIMD bucketed arena & branchless fast path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v56_lib = _load_v56_lib()

    def run_simd4_bench(
        self,
        mode: str = "v56_simd4_bucket",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 2601,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE56_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoSimd4ConfigC(
            rho_thresh_pct=int(c.get("rho_thresh_pct", 150)),
            promote_thresh=int(c.get("promote_thresh", 16)),
            skew_mult=int(c.get("skew_mult", 12)),
            pre_promote_rec=int(c.get("pre_promote_rec", 1)),
            headroom_pct=int(c.get("headroom_pct", 120)),
            hash_fn=int(c.get("hash_fn", 0)),
            ipc_ring_bits=int(c.get("ipc_ring_bits", 8)),
            filter_gran=int(c.get("filter_gran", 2)),
            load_factor_pct=int(c.get("load_factor_pct", 55)),
        )
        out = _GnoSimd4BenchResultC()
        self._v56_lib.gno_v56_run_simd4_bench(
            mode_id, int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg), ctypes.byref(out),
        )
        return {
            "mode": mode,
            "workers_used": int(out.workers_used),
            "n_ops": int(out.n_ops),
            "regime": int(out.regime),
            "elapsed_us": float(out.elapsed_us),
            "exec_us": float(out.exec_us),
            "ipc_us": float(out.ipc_us),
            "ckpt_us": float(out.ckpt_us),
            "recover_us": float(out.recover_us),
            "m_ops_per_sec": float(out.m_ops_per_sec),
            "read_xor_64": int(out.read_xor_64),
            "ipc_xor_64": int(out.ipc_xor_64),
            "recovered_xor_64": int(out.recovered_xor_64),
            "retained_bytes": int(out.retained_bytes),
            "written_bytes": int(out.written_bytes),
            "ipc_payload_copied_bytes": int(out.ipc_payload_copied_bytes),
            "pages_promoted_exec": int(out.pages_promoted_exec),
            "pages_promoted_rec": int(out.pages_promoted_rec),
            "exec_p0_alloc_calls": int(out.exec_p0_alloc_calls),
            "exec_p1_alloc_calls": int(out.exec_p1_alloc_calls),
            "recovery_alloc_calls": int(out.recovery_alloc_calls),
            "rec_pass0_skips": int(out.rec_pass0_skips),
            "filter_ipc_chunks_skipped": int(out.filter_ipc_chunks_skipped),
            "filter_rec_probes_skipped": int(out.filter_rec_probes_skipped),
            "slot_direct_undos": int(out.slot_direct_undos),
            "sparse_resets": int(out.sparse_resets),
            "gen_wraps": int(out.gen_wraps),
            "bucket_overflows": int(out.bucket_overflows),
            "ipc_msgs_committed": int(out.ipc_msgs_committed),
            "ipc_msgs_aborted": int(out.ipc_msgs_aborted),
            "cap_fault_cnt": int(out.cap_fault_cnt),
            "compactions": int(out.compactions),
            "fault_cnt": int(out.fault_cnt),
            "committed_writes": int(out.committed_writes),
            "aborted_writes": int(out.aborted_writes),
            "exec_rehashes": int(out.exec_rehashes),
            "recovery_rehashes": int(out.recovery_rehashes),
        }


_V56_CUDA_SOURCE = r'''// GPU-Native OS v5.6 (`GNO-SIMD4`): SM70+ 64B-Aligned 4-Way Sub-Warp Cooperative Bucket IPC Kernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles advance over v5.5:
//   - Reorganizes `PackedKV55` into 64B-aligned `Bucket4_56` (`{key_gen[4], epoch_stamp[4], val[4]}`),
//     allowing a 4-thread sub-warp (or single thread loading uint4) to check all 4 keys in 1 coalesced
//     128-bit `LDG.E.128` transaction with zero cache-line crossings for up to 4 collisions.

#include <stdint.h>

#define GNO_V56_KEY_BITS 19u
#define GNO_V56_KEY_MASK ((1u << GNO_V56_KEY_BITS) - 1u)

struct __align__(64) Bucket4_56 {
    uint32_t key_gen[4];
    uint32_t epoch_stamp[4];
    uint64_t val[4];
};

__device__ __forceinline__ uint64_t gno_v56_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

extern "C" __global__ void gno_v56_simd4_sector_ipc_kernel(
    uint32_t consumer_asid,
    uint32_t cap_id,
    uint32_t base_key,
    const uint64_t*     __restrict__ sender_sector_dirty_bm,
    const Bucket4_56*   __restrict__ sender_buckets,
    uint32_t sender_gen_hi,
    uint32_t sender_bucket_mask,
    const uint64_t*     __restrict__ root_pages_flat,
    uint64_t*           __restrict__ out_lane_xor
) {
    uint32_t j = threadIdx.x;
    if (j >= 64u) return;
    uint32_t rk = base_key + j;
    uint32_t pg = rk >> 9u;
    uint32_t off = rk & 511u;
    uint64_t sector_bit = 1ULL << (off >> 3u);

    uint64_t val = __ldg(&root_pages_flat[rk]);
    if (sender_sector_dirty_bm[pg] & sector_bit) {
        uint32_t target = sender_gen_hi | rk;
        uint32_t b_idx = ((rk * 2654435761u) >> 2u) & sender_bucket_mask;
        while (true) {
            const Bucket4_56* b = &sender_buckets[b_idx];
            uint4 kvec = *reinterpret_cast<const uint4*>(b->key_gen);
            if (kvec.x == target) { val = b->val[0]; break; }
            if (kvec.y == target) { val = b->val[1]; break; }
            if (kvec.z == target) { val = b->val[2]; break; }
            if (kvec.w == target) { val = b->val[3]; break; }
            bool any_empty =
                ((kvec.x & ~GNO_V56_KEY_MASK) != sender_gen_hi) ||
                ((kvec.y & ~GNO_V56_KEY_MASK) != sender_gen_hi) ||
                ((kvec.z & ~GNO_V56_KEY_MASK) != sender_gen_hi) ||
                ((kvec.w & ~GNO_V56_KEY_MASK) != sender_gen_hi);
            if (any_empty) break;
            b_idx = (b_idx + 1u) & sender_bucket_mask;
        }
    }
    uint64_t key_hi = ((uint64_t)consumer_asid << 48) | ((uint64_t)cap_id << 32);
    out_lane_xor[j] = gno_v56_mix64(key_hi | (uint64_t)rk) ^ val;
}
'''


def emit_v56_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V56_CUDA_SOURCE)
    return hashlib.sha256(_V56_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
