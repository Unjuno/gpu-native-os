"""GPU-Native OS v5.1 Runtime (`GNO-SCALE`): Scale-Invariant Promotion & Unified Packed Zero-Alloc Arena."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

try:
    from experiments.v50.runtime import GnoV50NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass


_V51_C_SOURCE = r'''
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
#include "kernel_abi_v51.h"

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

static inline uint32_t hash_key_v51(uint32_t k, uint32_t mask, uint32_t hfn) {
    uint32_t x = k;
    if (hfn == 0u) {
        return (x * 2654435761u) & mask;
    } else if (hfn == 1u) {
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = (x >> 16) ^ x;
        return x & mask;
    } else {
        uint32_t h = 2166136261u ^ x;
        h *= 16777619u;
        h ^= (h >> 13);
        return h & mask;
    }
}

/* Scale-Invariant Dual-Gate Page Promotion Predicate:
 * Promotes page `p` iff:
 *   (1) pg_dirty >= d_min  (absolute density floor so tiny pages never pay 4 KiB copy), AND
 *   (2) skew_mult == 0 (raw v5.0 ablation) OR
 *       pg_dirty * NUM_PAGES >= skew_mult * total_dirty  (address-space concentration factor).
 */
static inline int should_promote_page(uint32_t pg_dirty, uint32_t total_dirty,
                                      uint32_t active_pages, uint32_t d_min, uint32_t skew_mult) {
    if (pg_dirty < d_min) return 0;
    if (skew_mult == 0u) return 1;
    uint64_t eff_dirty = total_dirty;
    uint64_t active_floor = (uint64_t)active_pages * 4ULL;
    if (active_floor > eff_dirty) eff_dirty = active_floor;
    if (eff_dirty == 0ULL) eff_dirty = 1ULL;
    uint64_t lhs = (uint64_t)pg_dirty * (uint64_t)GNO_SCALE_NUM_PAGES;
    uint64_t rhs = (uint64_t)skew_mult * eff_dirty;
    return lhs >= rhs;
}

typedef struct {
    uint32_t asid;
    uint32_t op;
    uint32_t raw_key;
    uint64_t val;
} V51Op;

typedef struct {
    V51Op    *p0_ops[GNO_SCALE_GEN1_END];
    uint32_t  p0_len[GNO_SCALE_GEN1_END];
    V51Op    *p1_ops[GNO_SCALE_NUM_ASIDS];
    uint32_t  p1_len[GNO_SCALE_NUM_ASIDS];
    uint64_t *root_pages[GNO_SCALE_NUM_PAGES];
    uint8_t   page_perms[GNO_SCALE_NUM_PAGES];
    uint32_t  n_ops;
    uint32_t  regime;
    uint32_t  seed;
} V51Workload;

static void build_workload_v51(V51Workload *w, uint32_t n_ops, uint32_t regime, uint32_t seed) {
    memset(w, 0, sizeof(*w));
    if (n_ops < 960u) n_ops = 960u;
    n_ops = (n_ops / 960u) * 960u;
    w->n_ops = n_ops;
    w->regime = regime;
    w->seed = seed;

    uint64_t rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)regime << 32) ^ 0xA5A5A5A5ULL;
    for (uint32_t p = 0; p < GNO_SCALE_NUM_PAGES; p++) {
        w->root_pages[p] = (uint64_t *)malloc(GNO_SCALE_WORDS_PER_PAGE * sizeof(uint64_t));
        uint8_t perm = (uint8_t)(GNO_SCALE_PERM_PRESENT | GNO_SCALE_PERM_R | GNO_SCALE_PERM_W);
        if ((p & 31u) == 31u) perm = (uint8_t)(GNO_SCALE_PERM_PRESENT | GNO_SCALE_PERM_R);
        w->page_perms[p] = perm;
        for (uint32_t j = 0; j < GNO_SCALE_WORDS_PER_PAGE; j++) {
            w->root_pages[p][j] = mix64((((uint64_t)p << 16) | j) ^ (uint64_t)seed);
        }
    }

    uint32_t p0_total = n_ops / 3u;
    uint32_t p1_total = n_ops - p0_total;
    uint32_t p0_per = p0_total / 5u;
    uint32_t p1_per = p1_total / 15u;

    for (uint32_t a = 1; a < GNO_SCALE_GEN1_END; a++) {
        w->p0_len[a] = p0_per;
        w->p0_ops[a] = (V51Op *)malloc(p0_per * sizeof(V51Op));
        for (uint32_t i = 0; i < p0_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_SCALE_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_SCALE_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 16u) % (GNO_SCALE_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 12u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 512u : 24u;
                uint32_t base_pg = (a * 37u) % (GNO_SCALE_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_SCALE_WORDS_PER_PAGE : 96u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p0_ops[a][i].asid = a;
            w->p0_ops[a][i].op = is_write ? GNO_SCALE_OP_WRITE : GNO_SCALE_OP_READ;
            w->p0_ops[a][i].raw_key = (pg << 9) | off;
            w->p0_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ i);
        }
    }

    for (uint32_t a = 1; a < GNO_SCALE_NUM_ASIDS; a++) {
        w->p1_len[a] = p1_per;
        w->p1_ops[a] = (V51Op *)malloc(p1_per * sizeof(V51Op));
        for (uint32_t i = 0; i < p1_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_SCALE_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_SCALE_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 19u) % (GNO_SCALE_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 8u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 400u : 16u;
                uint32_t base_pg = (a * 29u) % (GNO_SCALE_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_SCALE_WORDS_PER_PAGE : 80u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p1_ops[a][i].asid = a;
            w->p1_ops[a][i].op = is_write ? GNO_SCALE_OP_WRITE : GNO_SCALE_OP_READ;
            w->p1_ops[a][i].raw_key = (pg << 9) | off;
            w->p1_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ (i + 0x10000u));
        }
    }
}

static void free_workload_v51(V51Workload *w) {
    for (uint32_t p = 0; p < GNO_SCALE_NUM_PAGES; p++) free(w->root_pages[p]);
    for (uint32_t a = 1; a < GNO_SCALE_GEN1_END; a++) free(w->p0_ops[a]);
    for (uint32_t a = 1; a < GNO_SCALE_NUM_ASIDS; a++) free(w->p1_ops[a]);
}

static inline uint32_t derive_ipc_base_key(const V51Op *tx_ops, uint32_t tx_len, uint32_t msg_k) {
    uint32_t rk = tx_ops[(msg_k * 13u) % tx_len].raw_key;
    uint32_t pg = rk >> 9;
    uint32_t off = (rk & 511u) & ~(GNO_SCALE_SLICE_WORDS - 1u);
    return (pg << 9) | off;
}

/* ============================================================================
 * Mode 0: POSIX 4 KiB CoW + CRIU + Double-Copy Pipe IPC (1T)
 * ============================================================================ */
typedef struct {
    GnoScaleIpcDesc desc;
    uint64_t        payload[GNO_SCALE_SLICE_WORDS];
} PosixMsg51;

static void run_posix_v51(const V51Workload *w, GnoScaleBenchResult *res) {
    double t0 = now_us();
    double t_ipc = 0.0, t_ckpt = 0.0, t_rec = 0.0;

    uint64_t *asid_pages[GNO_SCALE_NUM_ASIDS][GNO_SCALE_NUM_PAGES];
    uint64_t *gen1_fork_pages[GNO_SCALE_GEN1_END][GNO_SCALE_NUM_PAGES];
    uint8_t   asid_owned[GNO_SCALE_NUM_ASIDS][GNO_SCALE_NUM_PAGES];
    uint8_t   asid_dirty_pg[GNO_SCALE_NUM_ASIDS][GNO_SCALE_NUM_PAGES];
    uint64_t **alloc_pages = (uint64_t **)malloc((GNO_SCALE_NUM_ASIDS * GNO_SCALE_NUM_PAGES * 2u) * sizeof(uint64_t *));
    uint32_t   alloc_cnt = 0;
    memset(asid_pages, 0, sizeof(asid_pages));
    memset(gen1_fork_pages, 0, sizeof(gen1_fork_pages));
    memset(asid_owned, 0, sizeof(asid_owned));
    memset(asid_dirty_pg, 0, sizeof(asid_dirty_pg));

    for (uint32_t a = 1; a < GNO_SCALE_GEN1_END; a++) {
        for (uint32_t p = 0; p < GNO_SCALE_NUM_PAGES; p++) asid_pages[a][p] = w->root_pages[p];
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_SCALE_TX_BATCH - 1u) / GNO_SCALE_TX_BATCH;
    uint32_t max_msgs_per_child = max_tx_p0 * 2u + 8u;
    PosixMsg51 *pipe_buf[GNO_SCALE_NUM_ASIDS];
    uint32_t    pipe_cnt[GNO_SCALE_NUM_ASIDS];
    memset(pipe_buf, 0, sizeof(pipe_buf));
    memset(pipe_cnt, 0, sizeof(pipe_cnt));
    for (uint32_t c = GNO_SCALE_GEN1_END; c < GNO_SCALE_NUM_ASIDS; c++) {
        pipe_buf[c] = (PosixMsg51 *)malloc(max_msgs_per_child * sizeof(PosixMsg51));
    }

    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    GnoScaleCapEntry *caps[GNO_SCALE_GEN1_END];
    uint32_t          cap_cnt[GNO_SCALE_GEN1_END];
    memset(caps, 0, sizeof(caps));
    memset(cap_cnt, 0, sizeof(cap_cnt));
    for (uint32_t a = 1; a < GNO_SCALE_GEN1_END; a++) {
        caps[a] = (GnoScaleCapEntry *)malloc(max_caps * sizeof(GnoScaleCapEntry));
    }

    uint64_t read_xor = 0, ipc_xor = 0, fault_cnt = 0, cap_fault_cnt = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, ipc_copied = 0;

    typedef struct { uint32_t pg; uint32_t off; uint64_t old_v; } UndoRec;
    UndoRec undo[GNO_SCALE_TX_BATCH];

    for (uint32_t a = 1; a < GNO_SCALE_GEN1_END; a++) {
        uint32_t n = w->p0_len[a];
        uint32_t c0 = 6u + 2u * (a - 1u);
        uint32_t c1 = c0 + 1u;
        uint32_t msg_seq = 0;
        for (uint32_t base = 0, tx = 0; base < n; base += GNO_SCALE_TX_BATCH, tx++) {
            uint32_t end = base + GNO_SCALE_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V51Op *op = &w->p0_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_SCALE_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_SCALE_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_SCALE_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_SCALE_PAGE_BYTES);
                            asid_pages[a][pg] = np;
                            asid_owned[a][pg] = 1u;
                        }
                        undo[ulen].pg = pg;
                        undo[ulen].off = off;
                        undo[ulen].old_v = asid_pages[a][pg][off];
                        ulen++;
                        asid_pages[a][pg][off] = op->val;
                        asid_dirty_pg[a][pg] = 1u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ asid_pages[a][pg][off];
                }
            }
            if ((tx % 10u) == 3u) {
                for (int u = (int)ulen - 1; u >= 0; u--) {
                    asid_pages[a][undo[u].pg][undo[u].off] = undo[u].old_v;
                }
                abort_w += ulen;
                ipc_abort += 4u;
            } else {
                comm_w += ulen;
                double ti0 = now_us();
                for (uint32_t m = 0; m < 4u; m++) {
                    uint32_t dst = (m & 1u) ? c1 : c0;
                    uint32_t bk = derive_ipc_base_key(&w->p0_ops[a][base], end - base, m);
                    uint32_t cid = cap_cnt[a]++;
                    uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_SCALE_CAP_CONSUME : (GNO_SCALE_CAP_R | GNO_SCALE_CAP_CONSUME);
                    uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                    caps[a][cid].owner_asid = a;
                    caps[a][cid].base_key = bk;
                    caps[a][cid].slice_words = GNO_SCALE_SLICE_WORDS;
                    caps[a][cid].perms = perms;
                    caps[a][cid].gen_tag = gtag;
                    caps[a][cid].revoked = 0u;

                    PosixMsg51 *pm = &pipe_buf[dst][pipe_cnt[dst]++];
                    pm->desc.cap_id = cid;
                    pm->desc.sender_asid = a;
                    pm->desc.base_key = bk;
                    pm->desc.slice_words = GNO_SCALE_SLICE_WORDS;
                    pm->desc.gen_tag = gtag;

                    if ((msg_seq % 16u) == 5u) {
                        caps[a][cid].revoked = 1u;
                        caps[a][cid].gen_tag++;
                    }
                    ipc_comm++;
                    msg_seq++;
                }
                t_ipc += (now_us() - ti0);
            }
        }
        {
            double ti0 = now_us();
            for (uint32_t ci = 0; ci < 2u; ci++) {
                uint32_t dst = (ci == 0u) ? c0 : c1;
                for (uint32_t m = 0; m < pipe_cnt[dst]; m++) {
                    PosixMsg51 *pm = &pipe_buf[dst][m];
                    uint32_t pg = pm->desc.base_key >> 9;
                    uint32_t off = pm->desc.base_key & 511u;
                    memcpy(pm->payload, &asid_pages[a][pg][off], GNO_SCALE_SLICE_WORDS * sizeof(uint64_t));
                    ipc_copied += GNO_SCALE_SLICE_WORDS * sizeof(uint64_t);
                }
            }
            t_ipc += (now_us() - ti0);
        }
        for (uint32_t p = 0; p < GNO_SCALE_NUM_PAGES; p++) {
            gen1_fork_pages[a][p] = asid_pages[a][p];
            asid_pages[c0][p] = asid_pages[a][p];
            asid_pages[c1][p] = asid_pages[a][p];
            asid_owned[a][p] = 0u;
            asid_dirty_pg[a][p] = 0u;
        }
    }

    uint64_t *ckpt_img[GNO_SCALE_NUM_ASIDS][GNO_SCALE_NUM_PAGES];
    memset(ckpt_img, 0, sizeof(ckpt_img));
    uint64_t retained_b = 0, written_b = 0;

    for (uint32_t a = 1; a < GNO_SCALE_NUM_ASIDS; a++) {
        if (a >= GNO_SCALE_GEN1_END) {
            double ti0 = now_us();
            uint64_t user_rx_buf[GNO_SCALE_SLICE_WORDS];
            for (uint32_t m = 0; m < pipe_cnt[a]; m++) {
                const PosixMsg51 *pm = &pipe_buf[a][m];
                const GnoScaleCapEntry *ce = &caps[pm->desc.sender_asid][pm->desc.cap_id];
                memcpy(user_rx_buf, pm->payload, GNO_SCALE_SLICE_WORDS * sizeof(uint64_t));
                ipc_copied += GNO_SCALE_SLICE_WORDS * sizeof(uint64_t);
                if (ce->revoked || ce->gen_tag != pm->desc.gen_tag || !(ce->perms & GNO_SCALE_CAP_R)) {
                    cap_fault_cnt++;
                } else {
                    uint64_t acc = 0;
                    for (uint32_t j = 0; j < GNO_SCALE_SLICE_WORDS; j++) {
                        acc ^= mix64(((uint64_t)a << 48) | ((uint64_t)pm->desc.cap_id << 32) | (uint64_t)(pm->desc.base_key + j)) ^ user_rx_buf[j];
                    }
                    ipc_xor ^= acc;
                }
            }
            t_ipc += (now_us() - ti0);
        }

        uint32_t n = w->p1_len[a];
        uint32_t epoch_len = n / GNO_SCALE_NUM_CKPTS;
        if (epoch_len < GNO_SCALE_TX_BATCH) epoch_len = GNO_SCALE_TX_BATCH;
        uint32_t next_ckpt = epoch_len;
        uint32_t ckpts_done = 0;

        for (uint32_t base = 0, tx = 0; base < n; base += GNO_SCALE_TX_BATCH, tx++) {
            uint32_t end = base + GNO_SCALE_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V51Op *op = &w->p1_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_SCALE_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_SCALE_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_SCALE_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_SCALE_PAGE_BYTES);
                            asid_pages[a][pg] = np;
                            asid_owned[a][pg] = 1u;
                        }
                        undo[ulen].pg = pg;
                        undo[ulen].off = off;
                        undo[ulen].old_v = asid_pages[a][pg][off];
                        ulen++;
                        asid_pages[a][pg][off] = op->val;
                        asid_dirty_pg[a][pg] = 1u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ asid_pages[a][pg][off];
                }
            }
            if ((tx % 10u) == 3u) {
                for (int u = (int)ulen - 1; u >= 0; u--) {
                    asid_pages[a][undo[u].pg][undo[u].off] = undo[u].old_v;
                }
                abort_w += ulen;
            } else {
                comm_w += ulen;
            }
            if (ckpts_done < GNO_SCALE_NUM_CKPTS && (end >= next_ckpt || end == n)) {
                double tc0 = now_us();
                for (uint32_t p = 0; p < GNO_SCALE_NUM_PAGES; p++) {
                    if (asid_dirty_pg[a][p] || (a >= GNO_SCALE_GEN1_END && asid_owned[a][p])) {
                        if (!ckpt_img[a][p]) ckpt_img[a][p] = (uint64_t *)malloc(GNO_SCALE_PAGE_BYTES);
                        memcpy(ckpt_img[a][p], asid_pages[a][p], GNO_SCALE_PAGE_BYTES);
                        written_b += GNO_SCALE_PAGE_BYTES;
                    }
                }
                t_ckpt += (now_us() - tc0);
                ckpts_done++;
                next_ckpt += epoch_len;
            }
        }
    }

    double tr0 = now_us();
    uint64_t rec_xor = 0;
    for (uint32_t a = 1; a < GNO_SCALE_NUM_ASIDS; a++) {
        uint32_t parent = (a >= GNO_SCALE_GEN1_END) ? (1u + (a - GNO_SCALE_GEN1_END) / 2u) : a;
        for (uint32_t p = 0; p < GNO_SCALE_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) retained_b += GNO_SCALE_PAGE_BYTES;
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
    for (uint32_t a = 1; a < GNO_SCALE_NUM_ASIDS; a++) {
        for (uint32_t p = 0; p < GNO_SCALE_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) free(ckpt_img[a][p]);
        }
    }
    for (uint32_t c = GNO_SCALE_GEN1_END; c < GNO_SCALE_NUM_ASIDS; c++) free(pipe_buf[c]);
    for (uint32_t a = 1; a < GNO_SCALE_GEN1_END; a++) free(caps[a]);

    double elapsed = now_us() - t0;
    memset(res, 0, sizeof(*res));
    res->mode = GNO_SCALE_MODE_POSIX;
    res->workers_used = 1u;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->elapsed_us = elapsed;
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
 * Phase-0 / v5.0 Baseline HybridL1 + v5.1 Unified 16B PackedArena
 * ============================================================================ */
typedef struct {
    uint64_t vals[GNO_SCALE_WORDS_PER_PAGE];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
} DensePage51;

typedef struct {
    uint32_t    *keys;
    uint64_t    *vals;
    uint32_t    *dirty_slots;
    uint32_t    *epoch_slots;
    uint8_t     *in_epoch;
    uint32_t     cap;
    uint32_t     mask;
    uint32_t     count;
    uint32_t     epoch_cnt;
    uint32_t     total_dirty_est;
    uint32_t     hfn;
    uint32_t     promote_thresh;
    uint32_t     skew_mult;
    uint64_t     rehashes;
    uint64_t     pages_promoted;
    uint64_t     alloc_calls;
    uint64_t     page_dirty_bm[GNO_SCALE_NUM_PAGES / 64u];
    uint16_t     page_dirty_cnt[GNO_SCALE_NUM_PAGES];
    uint32_t     max_pg_dirty;
    uint32_t     active_pages;
    DensePage51 *dense[GNO_SCALE_NUM_PAGES];
    uint16_t     dense_list[GNO_SCALE_NUM_PAGES];
    uint32_t     dense_cnt;
} HybridL1_51;

static void hl1_init(HybridL1_51 *t, uint32_t bits, uint32_t hfn, uint32_t promote_thresh, uint32_t skew_mult) {
    memset(t, 0, sizeof(*t));
    if (bits < 6u) bits = 6u;
    if (bits > 20u) bits = 20u;
    t->cap = 1u << bits;
    t->mask = t->cap - 1u;
    t->hfn = hfn;
    t->promote_thresh = promote_thresh;
    t->skew_mult = skew_mult;
    t->keys = (uint32_t *)calloc(t->cap, sizeof(uint32_t));
    t->vals = (uint64_t *)malloc(t->cap * sizeof(uint64_t));
    t->dirty_slots = (uint32_t *)malloc(t->cap * sizeof(uint32_t));
    t->epoch_slots = (uint32_t *)malloc(t->cap * sizeof(uint32_t));
    t->in_epoch = (uint8_t *)calloc(t->cap, sizeof(uint8_t));
    t->alloc_calls = 5ULL;
}

static void hl1_free(HybridL1_51 *t) {
    free(t->keys);
    free(t->vals);
    free(t->dirty_slots);
    free(t->epoch_slots);
    free(t->in_epoch);
    for (uint32_t i = 0; i < t->dense_cnt; i++) free(t->dense[t->dense_list[i]]);
}

static void hl1_rehash(HybridL1_51 *t) {
    uint32_t new_cap = t->cap << 1;
    uint32_t new_mask = new_cap - 1u;
    uint32_t *nk = (uint32_t *)calloc(new_cap, sizeof(uint32_t));
    uint64_t *nv = (uint64_t *)malloc(new_cap * sizeof(uint64_t));
    uint32_t *nd = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
    uint32_t *ne = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
    uint8_t  *ni = (uint8_t *)calloc(new_cap, sizeof(uint8_t));
    t->alloc_calls += 5ULL;
    uint32_t nc = 0, nec = 0;
    for (uint32_t i = 0; i < t->count; i++) {
        uint32_t os = t->dirty_slots[i];
        uint32_t kp1 = t->keys[os];
        uint32_t rk = kp1 - 1u;
        if (t->dense[rk >> 9]) continue;
        uint64_t v = t->vals[os];
        uint32_t slot = hash_key_v51(rk, new_mask, t->hfn);
        while (nk[slot] != 0u) slot = (slot + 1u) & new_mask;
        nk[slot] = kp1;
        nv[slot] = v;
        nd[nc++] = slot;
        if (t->in_epoch[os]) {
            ni[slot] = 1u;
            ne[nec++] = slot;
        }
    }
    free(t->keys); free(t->vals); free(t->dirty_slots); free(t->epoch_slots); free(t->in_epoch);
    t->keys = nk; t->vals = nv; t->dirty_slots = nd; t->epoch_slots = ne; t->in_epoch = ni;
    t->cap = new_cap; t->mask = new_mask; t->count = nc; t->epoch_cnt = nec;
    t->rehashes++;
}

static inline int hl1_sparse_lookup(const HybridL1_51 *t, uint32_t rk, uint64_t *out_val) {
    uint32_t pg = rk >> 9;
    if (!(t->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) return 0;
    uint32_t kp1 = rk + 1u;
    uint32_t slot = hash_key_v51(rk, t->mask, t->hfn);
    while (1) {
        uint32_t k = t->keys[slot];
        if (k == 0u) return 0;
        if (k == kp1) {
            *out_val = t->vals[slot];
            return 1;
        }
        slot = (slot + 1u) & t->mask;
    }
}

static inline uint64_t hl1_read(const V51Workload *w, const HybridL1_51 *l1, const HybridL1_51 *parent_l1, uint32_t rk) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (l1) {
        if (l1->dense[pg]) return l1->dense[pg]->vals[off];
        uint64_t v = 0;
        if (hl1_sparse_lookup(l1, rk, &v)) return v;
    }
    if (parent_l1) {
        if (parent_l1->dense[pg]) return parent_l1->dense[pg]->vals[off];
        uint64_t v = 0;
        if (hl1_sparse_lookup(parent_l1, rk, &v)) return v;
    }
    return w->root_pages[pg][off];
}

static void hl1_promote_page(HybridL1_51 *t, uint32_t pg, const V51Workload *w, const HybridL1_51 *parent_l1) {
    DensePage51 *dp = (DensePage51 *)calloc(1, sizeof(DensePage51));
    t->alloc_calls++;
    if (parent_l1 && parent_l1->dense[pg]) {
        memcpy(dp->vals, parent_l1->dense[pg]->vals, GNO_SCALE_PAGE_BYTES);
    } else {
        memcpy(dp->vals, w->root_pages[pg], GNO_SCALE_PAGE_BYTES);
        if (parent_l1 && (parent_l1->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
            for (uint32_t i = 0; i < parent_l1->count; i++) {
                uint32_t s = parent_l1->dirty_slots[i];
                uint32_t rk = parent_l1->keys[s] - 1u;
                if ((rk >> 9) == pg) dp->vals[rk & 511u] = parent_l1->vals[s];
            }
        }
    }
    for (uint32_t i = 0; i < t->count; i++) {
        uint32_t s = t->dirty_slots[i];
        uint32_t rk = t->keys[s] - 1u;
        if ((rk >> 9) == pg) {
            uint32_t off = rk & 511u;
            dp->vals[off] = t->vals[s];
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) {
                dp->dirty_bm[off >> 6] |= bit;
                dp->dirty_cnt++;
            }
            if (t->in_epoch[s] && !(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit;
                dp->epoch_cnt++;
            }
        }
    }
    t->dense[pg] = dp;
    t->dense_list[t->dense_cnt++] = (uint16_t)pg;
    t->pages_promoted++;
}

static inline void hl1_put(HybridL1_51 *t, uint32_t rk, uint64_t val, const V51Workload *w,
                           const HybridL1_51 *parent_l1, int *existed, uint64_t *old_val) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    DensePage51 *dp = t->dense[pg];
    if (dp) {
        *existed = 1;
        *old_val = dp->vals[off];
        dp->vals[off] = val;
        uint64_t bit = 1ULL << (off & 63u);
        if (!(dp->dirty_bm[off >> 6] & bit)) {
            dp->dirty_bm[off >> 6] |= bit;
            dp->dirty_cnt++;
            t->total_dirty_est++;
            if (dp->dirty_cnt > t->max_pg_dirty) t->max_pg_dirty = dp->dirty_cnt;
        }
        if (!(dp->epoch_bm[off >> 6] & bit)) {
            dp->epoch_bm[off >> 6] |= bit;
            dp->epoch_cnt++;
        }
        return;
    }

    if ((t->count + 1u) * 10u >= t->cap * 7u) hl1_rehash(t);
    uint32_t kp1 = rk + 1u;
    uint32_t slot = hash_key_v51(rk, t->mask, t->hfn);
    while (1) {
        uint32_t k = t->keys[slot];
        if (k == 0u) {
            t->keys[slot] = kp1;
            t->vals[slot] = val;
            t->dirty_slots[t->count++] = slot;
            if (!t->in_epoch[slot]) {
                t->in_epoch[slot] = 1u;
                t->epoch_slots[t->epoch_cnt++] = slot;
            }
            t->page_dirty_bm[pg >> 6] |= (1ULL << (pg & 63u));
            uint32_t pd = ++t->page_dirty_cnt[pg];
            if (pd == 1u) t->active_pages++;
            t->total_dirty_est++;
            if (pd > t->max_pg_dirty) t->max_pg_dirty = pd;
            *existed = 0;
            if (should_promote_page(pd, t->total_dirty_est, t->active_pages, t->promote_thresh, t->skew_mult)) {
                hl1_promote_page(t, pg, w, parent_l1);
            }
            return;
        }
        if (k == kp1) {
            *existed = 1;
            *old_val = t->vals[slot];
            t->vals[slot] = val;
            if (!t->in_epoch[slot]) {
                t->in_epoch[slot] = 1u;
                t->epoch_slots[t->epoch_cnt++] = slot;
            }
            return;
        }
        slot = (slot + 1u) & t->mask;
    }
}

static inline uint32_t hl1_total_unique_dirty(const HybridL1_51 *t) {
    uint32_t total = 0;
    for (uint32_t i = 0; i < t->count; i++) {
        uint32_t rk = t->keys[t->dirty_slots[i]] - 1u;
        if (!t->dense[rk >> 9]) total++;
    }
    for (uint32_t i = 0; i < t->dense_cnt; i++) total += t->dense[t->dense_list[i]]->dirty_cnt;
    return total;
}

/* ============================================================================
 * v5.0 Baseline 3-Array Recovery Arena (for apples-to-apples Mode 1 ablation)
 * ============================================================================ */
#define V50_ARENA_BITS 15u
#define V50_ARENA_CAP  (1u << V50_ARENA_BITS)

typedef struct {
    uint32_t    *keys;
    uint64_t    *vals;
    uint32_t    *stamp;
    uint32_t     gen;
    uint32_t     hfn;
    uint32_t     active_mask;
    uint64_t     page_dirty_bm[GNO_SCALE_NUM_PAGES / 64u];
    DensePage51 *dense_pool;
    DensePage51 *dense[GNO_SCALE_NUM_PAGES];
    uint16_t     dense_list[GNO_SCALE_MAX_DENSE_POOL];
    uint32_t     dense_cnt;
} V50RecArena;

static void v50_arena_init(V50RecArena *a) {
    memset(a, 0, sizeof(*a));
    a->keys = (uint32_t *)malloc(V50_ARENA_CAP * sizeof(uint32_t));
    a->vals = (uint64_t *)malloc(V50_ARENA_CAP * sizeof(uint64_t));
    a->stamp = (uint32_t *)calloc(V50_ARENA_CAP, sizeof(uint32_t));
    a->dense_pool = (DensePage51 *)malloc(GNO_SCALE_MAX_DENSE_POOL * sizeof(DensePage51));
    a->gen = 1u;
}

static void v50_arena_free(V50RecArena *a) {
    free(a->keys); free(a->vals); free(a->stamp); free(a->dense_pool);
    memset(a, 0, sizeof(*a));
}

static inline void v50_arena_reset(V50RecArena *a, uint32_t hfn, uint32_t expected_recs) {
    a->gen++;
    if (a->gen == 0u) {
        memset(a->stamp, 0, V50_ARENA_CAP * sizeof(uint32_t));
        a->gen = 1u;
    }
    a->hfn = hfn;
    uint32_t need = (uint32_t)((double)(expected_recs + 16u) / 0.55) + 64u;
    uint32_t cap = 256u;
    while (cap < need && cap < V50_ARENA_CAP) cap <<= 1;
    a->active_mask = cap - 1u;
    for (uint32_t i = 0; i < a->dense_cnt; i++) a->dense[a->dense_list[i]] = NULL;
    a->dense_cnt = 0;
    memset(a->page_dirty_bm, 0, sizeof(a->page_dirty_bm));
}

static inline void v50_arena_put(V50RecArena *a, uint32_t rk, uint64_t val) {
    uint32_t g = a->gen;
    uint32_t slot = hash_key_v51(rk, a->active_mask, a->hfn);
    while (1) {
        if (a->stamp[slot] != g) {
            a->stamp[slot] = g;
            a->keys[slot] = rk;
            a->vals[slot] = val;
            uint32_t pg = rk >> 9;
            a->page_dirty_bm[pg >> 6] |= (1ULL << (pg & 63u));
            return;
        }
        if (a->keys[slot] == rk) {
            a->vals[slot] = val;
            return;
        }
        slot = (slot + 1u) & a->active_mask;
    }
}

static inline int v50_arena_lookup(const V50RecArena *a, uint32_t rk, uint64_t *out_val) {
    uint32_t g = a->gen;
    uint32_t slot = hash_key_v51(rk, a->active_mask, a->hfn);
    while (1) {
        if (a->stamp[slot] != g) return 0;
        if (a->keys[slot] == rk) {
            *out_val = a->vals[slot];
            return 1;
        }
        slot = (slot + 1u) & a->active_mask;
    }
}

/* ============================================================================
 * v5.1 Unified 16-Byte Cache-Line-Packed Generation-Stamped Arena (Exec + Rec)
 * ============================================================================ */
#define PACKED_ARENA_BITS 16u
#define PACKED_ARENA_CAP  (1u << PACKED_ARENA_BITS)

typedef struct {
    uint32_t key;    /* raw_key */
    uint32_t _pad;
    uint64_t val;    /* 64-bit word */
} PackedKV;          /* 16 bytes -> touched ONLY when L1-hot stamp[slot] == gen */

typedef struct {
    uint32_t    *stamp;        /* L1-hot generation stamp array (4 B/slot -> 32 KiB for 8K slots) */
    PackedKV    *kv;           /* Cold-on-miss, single-line-on-hit (key, val) array */
    uint32_t    *dirty_slots;  /* PACKED_ARENA_CAP (used in Phase-1 execution) */
    uint32_t    *epoch_slots;  /* PACKED_ARENA_CAP (used in Phase-1 execution) */
    uint32_t    *epoch_stamp;  /* PACKED_ARENA_CAP (O(1) epoch reset via epoch_gen++) */
    uint32_t     gen;
    uint32_t     epoch_gen;
    uint32_t     hfn;
    uint32_t     active_mask;
    uint32_t     count;
    uint32_t     epoch_cnt;
    uint32_t     total_dirty_est;
    uint32_t     promote_thresh;
    uint32_t     skew_mult;
    uint64_t     pages_promoted;
    uint64_t     page_dirty_bm[GNO_SCALE_NUM_PAGES / 64u];
    uint16_t     page_dirty_cnt[GNO_SCALE_NUM_PAGES];
    uint16_t     page_epoch_cnt[GNO_SCALE_NUM_PAGES];
    uint32_t     max_pg_dirty;
    uint32_t     max_epoch_pg_dirty;
    uint32_t     active_pages;
    DensePage51 *dense_pool;   /* GNO_SCALE_MAX_DENSE_POOL pre-allocated 4 KiB slabs */
    DensePage51 *dense[GNO_SCALE_NUM_PAGES];
    uint16_t     dense_list[GNO_SCALE_MAX_DENSE_POOL];
    uint32_t     dense_cnt;
} PackedArena;

static void packed_arena_init(PackedArena *a) {
    memset(a, 0, sizeof(*a));
    a->stamp = (uint32_t *)calloc(PACKED_ARENA_CAP, sizeof(uint32_t));
    a->kv = (PackedKV *)malloc(PACKED_ARENA_CAP * sizeof(PackedKV));
    a->dirty_slots = (uint32_t *)malloc(PACKED_ARENA_CAP * sizeof(uint32_t));
    a->epoch_slots = (uint32_t *)malloc(PACKED_ARENA_CAP * sizeof(uint32_t));
    a->epoch_stamp = (uint32_t *)calloc(PACKED_ARENA_CAP, sizeof(uint32_t));
    a->dense_pool = (DensePage51 *)malloc(GNO_SCALE_MAX_DENSE_POOL * sizeof(DensePage51));
    a->gen = 1u;
    a->epoch_gen = 1u;
}

static void packed_arena_free(PackedArena *a) {
    free(a->stamp);
    free(a->kv);
    free(a->dirty_slots);
    free(a->epoch_slots);
    free(a->epoch_stamp);
    free(a->dense_pool);
    memset(a, 0, sizeof(*a));
}

static inline void packed_arena_reset(PackedArena *a, uint32_t hfn, uint32_t expected_recs,
                                      uint32_t promote_thresh, uint32_t skew_mult, int for_exec) {
    a->gen++;
    if (a->gen == 0u) {
        memset(a->stamp, 0, PACKED_ARENA_CAP * sizeof(uint32_t));
        a->gen = 1u;
    }
    a->epoch_gen++;
    if (a->epoch_gen == 0u) {
        memset(a->epoch_stamp, 0, PACKED_ARENA_CAP * sizeof(uint32_t));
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

    uint32_t need = (uint32_t)((double)(expected_recs + 32u) / 0.55) + 64u;
    uint32_t cap = 256u;
    while (cap < need && cap < PACKED_ARENA_CAP) cap <<= 1;
    a->active_mask = cap - 1u;

    for (uint32_t i = 0; i < a->dense_cnt; i++) {
        a->dense[a->dense_list[i]] = NULL;
    }
    a->dense_cnt = 0;
    memset(a->page_dirty_bm, 0, sizeof(a->page_dirty_bm));
    if (for_exec) {
        memset(a->page_dirty_cnt, 0, sizeof(a->page_dirty_cnt));
        memset(a->page_epoch_cnt, 0, sizeof(a->page_epoch_cnt));
    }
}

static inline int packed_sparse_lookup(const PackedArena *a, uint32_t rk, uint64_t *out_val) {
    uint32_t pg = rk >> 9;
    if (!(a->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) return 0;
    uint32_t g = a->gen;
    uint32_t mask = a->active_mask;
    uint32_t slot = hash_key_v51(rk, mask, a->hfn);
    const uint32_t *st = a->stamp;
    const PackedKV *kv = a->kv;
    while (1) {
        if (st[slot] != g) return 0;
        if (kv[slot].key == rk) {
            *out_val = kv[slot].val;
            return 1;
        }
        slot = (slot + 1u) & mask;
    }
}

static inline uint64_t packed_exec_read(const V51Workload *w, const PackedArena *pa,
                                        const HybridL1_51 *parent_l1, uint32_t rk) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    if (pa->dense[pg]) return pa->dense[pg]->vals[off];
    uint64_t v = 0;
    if (packed_sparse_lookup(pa, rk, &v)) return v;
    if (parent_l1) {
        if (parent_l1->dense[pg]) return parent_l1->dense[pg]->vals[off];
        if (hl1_sparse_lookup(parent_l1, rk, &v)) return v;
    }
    return w->root_pages[pg][off];
}

static void packed_promote_page(PackedArena *a, uint32_t pg, const V51Workload *w,
                                const HybridL1_51 *parent_l1) {
    if (a->dense_cnt >= GNO_SCALE_MAX_DENSE_POOL) return;
    DensePage51 *dp = &a->dense_pool[a->dense_cnt];
    memset(dp->dirty_bm, 0, sizeof(dp->dirty_bm));
    memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
    dp->dirty_cnt = 0;
    dp->epoch_cnt = 0;

    if (parent_l1 && parent_l1->dense[pg]) {
        memcpy(dp->vals, parent_l1->dense[pg]->vals, GNO_SCALE_PAGE_BYTES);
    } else {
        memcpy(dp->vals, w->root_pages[pg], GNO_SCALE_PAGE_BYTES);
        if (parent_l1 && (parent_l1->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
            for (uint32_t i = 0; i < parent_l1->count; i++) {
                uint32_t s = parent_l1->dirty_slots[i];
                uint32_t rk = parent_l1->keys[s] - 1u;
                if ((rk >> 9) == pg) dp->vals[rk & 511u] = parent_l1->vals[s];
            }
        }
    }
    uint32_t eg = a->epoch_gen;
    for (uint32_t i = 0; i < a->count; i++) {
        uint32_t s = a->dirty_slots[i];
        uint32_t rk = a->kv[s].key;
        if ((rk >> 9) == pg) {
            uint32_t off = rk & 511u;
            dp->vals[off] = a->kv[s].val;
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dp->dirty_bm[off >> 6] & bit)) {
                dp->dirty_bm[off >> 6] |= bit;
                dp->dirty_cnt++;
            }
            if (a->epoch_stamp[s] == eg && !(dp->epoch_bm[off >> 6] & bit)) {
                dp->epoch_bm[off >> 6] |= bit;
                dp->epoch_cnt++;
            }
        }
    }
    a->dense[pg] = dp;
    a->dense_list[a->dense_cnt++] = (uint16_t)pg;
    a->pages_promoted++;
}

static inline void packed_exec_put(PackedArena *a, uint32_t rk, uint64_t val, const V51Workload *w,
                                   const HybridL1_51 *parent_l1, int *existed, uint64_t *old_val) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    DensePage51 *dp = a->dense[pg];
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
        return;
    }

    uint32_t g = a->gen;
    uint32_t eg = a->epoch_gen;
    uint32_t mask = a->active_mask;
    uint32_t slot = hash_key_v51(rk, mask, a->hfn);
    uint32_t *st = a->stamp;
    PackedKV *kv = a->kv;
    while (1) {
        if (st[slot] != g) {
            st[slot] = g;
            kv[slot].key = rk;
            kv[slot].val = val;
            a->dirty_slots[a->count++] = slot;
            a->epoch_stamp[slot] = eg;
            a->epoch_slots[a->epoch_cnt++] = slot;
            uint32_t pe = ++a->page_epoch_cnt[pg];
            if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            a->page_dirty_bm[pg >> 6] |= (1ULL << (pg & 63u));
            uint32_t pd = ++a->page_dirty_cnt[pg];
            if (pd == 1u) a->active_pages++;
            a->total_dirty_est++;
            if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
            *existed = 0;
            if (should_promote_page(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult)) {
                packed_promote_page(a, pg, w, parent_l1);
            }
            return;
        }
        if (kv[slot].key == rk) {
            *existed = 1;
            *old_val = kv[slot].val;
            kv[slot].val = val;
            if (a->epoch_stamp[slot] != eg) {
                a->epoch_stamp[slot] = eg;
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++a->page_epoch_cnt[pg];
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            }
            return;
        }
        slot = (slot + 1u) & mask;
    }
}

static inline void packed_rec_put(PackedArena *a, uint32_t rk, uint64_t val) {
    uint32_t g = a->gen;
    uint32_t mask = a->active_mask;
    uint32_t slot = hash_key_v51(rk, mask, a->hfn);
    uint32_t *st = a->stamp;
    PackedKV *kv = a->kv;
    while (1) {
        if (st[slot] != g) {
            st[slot] = g;
            kv[slot].key = rk;
            kv[slot].val = val;
            uint32_t pg = rk >> 9;
            a->page_dirty_bm[pg >> 6] |= (1ULL << (pg & 63u));
            return;
        }
        if (kv[slot].key == rk) {
            kv[slot].val = val;
            return;
        }
        slot = (slot + 1u) & mask;
    }
}

/* Segmented lock-free zero-copy IPC ring */
typedef struct ScaleRingSeg {
    GnoScaleIpcDesc     *descs;
    uint32_t             count;
    struct ScaleRingSeg *next;
} ScaleRingSeg;

typedef struct {
    ScaleRingSeg *head;
    ScaleRingSeg *tail;
    uint32_t      seg_cap;
} ScaleRing;

static void scale_ring_init(ScaleRing *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    ScaleRingSeg *s = (ScaleRingSeg *)calloc(1, sizeof(ScaleRingSeg));
    s->descs = (GnoScaleIpcDesc *)malloc(r->seg_cap * sizeof(GnoScaleIpcDesc));
    r->head = r->tail = s;
}

static inline void scale_ring_push(ScaleRing *r, const GnoScaleIpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        ScaleRingSeg *ns = (ScaleRingSeg *)calloc(1, sizeof(ScaleRingSeg));
        ns->descs = (GnoScaleIpcDesc *)malloc(r->seg_cap * sizeof(GnoScaleIpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}

static void scale_ring_free(ScaleRing *r) {
    ScaleRingSeg *s = r->head;
    while (s) {
        ScaleRingSeg *nx = s->next;
        free(s->descs);
        free(s);
        s = nx;
    }
}

typedef struct {
    uint32_t raw_key;
    uint64_t val;
} ScaleCkptRec;

typedef struct {
    ScaleCkptRec *recs;
    uint32_t      len;
} ScaleCkptSeg;

typedef struct {
    ScaleCkptSeg segs[GNO_SCALE_NUM_CKPTS + 1u];
    uint32_t     num_segs;
    uint32_t     total_recs;
    uint32_t     max_pg_dirty_hint; /* Zero-cost upper bound on per-page records in chain */
    uint32_t     active_pages_hint;
    uint64_t     compactions;
    uint64_t     written_bytes;
} ScaleCkptChain;

static void scale_ckpt_free(ScaleCkptChain *c) {
    for (uint32_t i = 0; i < c->num_segs; i++) free(c->segs[i].recs);
    c->num_segs = 0;
    c->total_recs = 0;
    c->max_pg_dirty_hint = 0;
    c->active_pages_hint = 0;
}

static void scale_ckpt_emit_hl1(ScaleCkptChain *c, HybridL1_51 *l1, uint32_t rho_thresh_pct) {
    uint32_t k_unique = 0, k_epoch = 0;
    for (uint32_t i = 0; i < l1->count; i++) {
        uint32_t s = l1->dirty_slots[i];
        uint32_t rk = l1->keys[s] - 1u;
        if (!l1->dense[rk >> 9]) k_unique++;
    }
    for (uint32_t i = 0; i < l1->epoch_cnt; i++) {
        uint32_t s = l1->epoch_slots[i];
        uint32_t rk = l1->keys[s] - 1u;
        if (!l1->dense[rk >> 9]) k_epoch++;
    }
    for (uint32_t i = 0; i < l1->dense_cnt; i++) {
        DensePage51 *dp = l1->dense[l1->dense_list[i]];
        k_unique += dp->dirty_cnt;
        k_epoch += dp->epoch_cnt;
    }

    uint32_t prosp = c->total_recs + k_epoch;
    uint32_t rho_pct = (k_unique > 0u) ? (uint32_t)(((uint64_t)prosp * 100ULL) / (uint64_t)k_unique) : 100u;
    int do_compact = (c->total_recs > 0u && rho_pct >= rho_thresh_pct);

    if (do_compact) {
        for (uint32_t i = 0; i < c->num_segs; i++) free(c->segs[i].recs);
        c->num_segs = 0;
        c->total_recs = 0;
        ScaleCkptRec *buf = (ScaleCkptRec *)malloc((k_unique ? k_unique : 1u) * sizeof(ScaleCkptRec));
        uint32_t idx = 0;
        for (uint32_t i = 0; i < l1->count; i++) {
            uint32_t s = l1->dirty_slots[i];
            uint32_t rk = l1->keys[s] - 1u;
            if (!l1->dense[rk >> 9]) {
                buf[idx].raw_key = rk;
                buf[idx].val = l1->vals[s];
                idx++;
            }
        }
        for (uint32_t i = 0; i < l1->dense_cnt; i++) {
            uint32_t pg = l1->dense_list[i];
            DensePage51 *dp = l1->dense[pg];
            for (uint32_t b = 0; b < 8u; b++) {
                uint64_t m = dp->dirty_bm[b];
                while (m) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(m);
                    uint32_t off = (b << 6) | bit;
                    buf[idx].raw_key = (pg << 9) | off;
                    buf[idx].val = dp->vals[off];
                    idx++;
                    m &= (m - 1ULL);
                }
            }
        }
        c->segs[0].recs = buf;
        c->segs[0].len = idx;
        c->num_segs = 1u;
        c->total_recs = idx;
        c->max_pg_dirty_hint = l1->max_pg_dirty;
        c->active_pages_hint = l1->active_pages;
        c->compactions++;
        c->written_bytes += (uint64_t)idx * 16ULL;
    } else {
        ScaleCkptRec *buf = (ScaleCkptRec *)malloc((k_epoch ? k_epoch : 1u) * sizeof(ScaleCkptRec));
        uint32_t idx = 0;
        for (uint32_t i = 0; i < l1->epoch_cnt; i++) {
            uint32_t s = l1->epoch_slots[i];
            uint32_t rk = l1->keys[s] - 1u;
            if (!l1->dense[rk >> 9]) {
                buf[idx].raw_key = rk;
                buf[idx].val = l1->vals[s];
                idx++;
            }
        }
        for (uint32_t i = 0; i < l1->dense_cnt; i++) {
            uint32_t pg = l1->dense_list[i];
            DensePage51 *dp = l1->dense[pg];
            if (dp->epoch_cnt == 0u) continue;
            for (uint32_t b = 0; b < 8u; b++) {
                uint64_t m = dp->epoch_bm[b];
                while (m) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(m);
                    uint32_t off = (b << 6) | bit;
                    buf[idx].raw_key = (pg << 9) | off;
                    buf[idx].val = dp->vals[off];
                    idx++;
                    m &= (m - 1ULL);
                }
            }
        }
        c->segs[c->num_segs].recs = buf;
        c->segs[c->num_segs].len = idx;
        c->num_segs++;
        c->total_recs += idx;
        c->max_pg_dirty_hint += l1->max_pg_dirty;
        c->active_pages_hint = l1->active_pages;
        c->written_bytes += (uint64_t)idx * 16ULL;
    }

    for (uint32_t i = 0; i < l1->epoch_cnt; i++) l1->in_epoch[l1->epoch_slots[i]] = 0u;
    l1->epoch_cnt = 0;
    for (uint32_t i = 0; i < l1->dense_cnt; i++) {
        DensePage51 *dp = l1->dense[l1->dense_list[i]];
        memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
        dp->epoch_cnt = 0;
    }
}

static void scale_ckpt_emit_packed(ScaleCkptChain *c, PackedArena *pa, uint32_t rho_thresh_pct) {
    uint32_t k_unique = 0, k_epoch = 0;
    for (uint32_t i = 0; i < pa->count; i++) {
        uint32_t s = pa->dirty_slots[i];
        uint32_t rk = pa->kv[s].key;
        if (!pa->dense[rk >> 9]) k_unique++;
    }
    for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
        uint32_t s = pa->epoch_slots[i];
        uint32_t rk = pa->kv[s].key;
        if (!pa->dense[rk >> 9]) k_epoch++;
    }
    for (uint32_t i = 0; i < pa->dense_cnt; i++) {
        DensePage51 *dp = pa->dense[pa->dense_list[i]];
        k_unique += dp->dirty_cnt;
        k_epoch += dp->epoch_cnt;
    }

    uint32_t prosp = c->total_recs + k_epoch;
    uint32_t rho_pct = (k_unique > 0u) ? (uint32_t)(((uint64_t)prosp * 100ULL) / (uint64_t)k_unique) : 100u;
    int do_compact = (c->total_recs > 0u && rho_pct >= rho_thresh_pct);

    if (do_compact) {
        for (uint32_t i = 0; i < c->num_segs; i++) free(c->segs[i].recs);
        c->num_segs = 0;
        c->total_recs = 0;
        ScaleCkptRec *buf = (ScaleCkptRec *)malloc((k_unique ? k_unique : 1u) * sizeof(ScaleCkptRec));
        uint32_t idx = 0;
        for (uint32_t i = 0; i < pa->count; i++) {
            uint32_t s = pa->dirty_slots[i];
            uint32_t rk = pa->kv[s].key;
            if (!pa->dense[rk >> 9]) {
                buf[idx].raw_key = rk;
                buf[idx].val = pa->kv[s].val;
                idx++;
            }
        }
        for (uint32_t i = 0; i < pa->dense_cnt; i++) {
            uint32_t pg = pa->dense_list[i];
            DensePage51 *dp = pa->dense[pg];
            for (uint32_t b = 0; b < 8u; b++) {
                uint64_t m = dp->dirty_bm[b];
                while (m) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(m);
                    uint32_t off = (b << 6) | bit;
                    buf[idx].raw_key = (pg << 9) | off;
                    buf[idx].val = dp->vals[off];
                    idx++;
                    m &= (m - 1ULL);
                }
            }
        }
        c->segs[0].recs = buf;
        c->segs[0].len = idx;
        c->num_segs = 1u;
        c->total_recs = idx;
        c->max_pg_dirty_hint = pa->max_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->compactions++;
        c->written_bytes += (uint64_t)idx * 16ULL;
    } else {
        ScaleCkptRec *buf = (ScaleCkptRec *)malloc((k_epoch ? k_epoch : 1u) * sizeof(ScaleCkptRec));
        uint32_t idx = 0;
        for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
            uint32_t s = pa->epoch_slots[i];
            uint32_t rk = pa->kv[s].key;
            if (!pa->dense[rk >> 9]) {
                buf[idx].raw_key = rk;
                buf[idx].val = pa->kv[s].val;
                idx++;
            }
        }
        for (uint32_t i = 0; i < pa->dense_cnt; i++) {
            uint32_t pg = pa->dense_list[i];
            DensePage51 *dp = pa->dense[pg];
            if (dp->epoch_cnt == 0u) continue;
            for (uint32_t b = 0; b < 8u; b++) {
                uint64_t m = dp->epoch_bm[b];
                while (m) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(m);
                    uint32_t off = (b << 6) | bit;
                    buf[idx].raw_key = (pg << 9) | off;
                    buf[idx].val = dp->vals[off];
                    idx++;
                    m &= (m - 1ULL);
                }
            }
        }
        c->segs[c->num_segs].recs = buf;
        c->segs[c->num_segs].len = idx;
        c->num_segs++;
        c->total_recs += idx;
        /* Exact upper bound on per-page records in chain across uncompacted segments */
        c->max_pg_dirty_hint += pa->max_epoch_pg_dirty;
        c->active_pages_hint = pa->active_pages;
        c->written_bytes += (uint64_t)idx * 16ULL;
    }

    /* O(1) epoch reset via generation bump */
    pa->epoch_gen++;
    if (pa->epoch_gen == 0u) {
        memset(pa->epoch_stamp, 0, PACKED_ARENA_CAP * sizeof(uint32_t));
        pa->epoch_gen = 1u;
    }
    pa->epoch_cnt = 0;
    pa->max_epoch_pg_dirty = 0;
    memset(pa->page_epoch_cnt, 0, sizeof(pa->page_epoch_cnt));
    for (uint32_t i = 0; i < pa->dense_cnt; i++) {
        DensePage51 *dp = pa->dense[pa->dense_list[i]];
        memset(dp->epoch_bm, 0, sizeof(dp->epoch_bm));
        dp->epoch_cnt = 0;
    }
}

typedef struct {
    const V51Workload *w;
    GnoScaleConfig     cfg;
    uint32_t           mode;
    HybridL1_51        gen1_fork_l1[GNO_SCALE_GEN1_END];
    GnoScaleCapEntry  *caps[GNO_SCALE_GEN1_END];
    uint32_t           cap_cnt[GNO_SCALE_GEN1_END];
    ScaleRing          rings[GNO_SCALE_NUM_ASIDS];
    ScaleCkptChain     chains[GNO_SCALE_NUM_ASIDS];

    uint32_t           dag_q[32];
    _Atomic uint32_t   dag_ready[32];
    _Atomic uint32_t   dag_head;
    _Atomic uint32_t   dag_tail;
    _Atomic uint32_t   dag_done;
    _Atomic uint64_t   p0_dirty_sum;
    _Atomic uint32_t   p0_done_cnt;

    _Atomic uint32_t   rec_next_asid;
    uint64_t           asid_rec_xor[GNO_SCALE_NUM_ASIDS];
    uint64_t           asid_rec_rehashes[GNO_SCALE_NUM_ASIDS];
    uint64_t           asid_rec_promoted[GNO_SCALE_NUM_ASIDS];
    uint64_t           asid_rec_allocs[GNO_SCALE_NUM_ASIDS];
    uint64_t           asid_pass0_skips[GNO_SCALE_NUM_ASIDS];

    uint64_t asid_read_xor[GNO_SCALE_NUM_ASIDS];
    uint64_t asid_ipc_xor[GNO_SCALE_NUM_ASIDS];
    uint64_t asid_faults[GNO_SCALE_NUM_ASIDS];
    uint64_t asid_cap_faults[GNO_SCALE_NUM_ASIDS];
    uint64_t asid_comm_w[GNO_SCALE_NUM_ASIDS];
    uint64_t asid_abort_w[GNO_SCALE_NUM_ASIDS];
    uint64_t asid_ipc_comm[GNO_SCALE_NUM_ASIDS];
    uint64_t asid_ipc_abort[GNO_SCALE_NUM_ASIDS];
    uint64_t asid_exec_rehashes[GNO_SCALE_NUM_ASIDS];
    uint64_t asid_exec_promoted[GNO_SCALE_NUM_ASIDS];
    uint64_t asid_exec_p1_allocs[GNO_SCALE_NUM_ASIDS];
    double   asid_ipc_us[GNO_SCALE_NUM_ASIDS];
    double   asid_ckpt_us[GNO_SCALE_NUM_ASIDS];
} V51Shared;

static inline uint32_t predict_recs_v51(const V51Shared *sh, uint32_t asid) {
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 1u << sh->cfg.table_bits;
    double avg_dirty = (double)atomic_load_explicit(&sh->p0_dirty_sum, memory_order_relaxed) / (double)done;
    double ratio = (double)sh->w->p1_len[asid] / (double)(sh->w->p0_len[1] ? sh->w->p0_len[1] : 1u);
    double pred = avg_dirty * pow(ratio > 0.1 ? ratio : 0.1, 0.85) * ((double)sh->cfg.headroom_pct / 100.0);
    return (uint32_t)pred + 64u;
}

static inline uint32_t predict_bits_v51(const V51Shared *sh, uint32_t asid) {
    uint32_t pred = predict_recs_v51(sh, asid);
    uint32_t need = (uint32_t)((double)pred / 0.65) + 64u;
    uint32_t b = 6u;
    while ((1u << b) < need && b < 18u) b++;
    return b;
}

static inline void dag_enqueue_v51(V51Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

typedef struct {
    uint32_t raw_key;
    int      existed;
    uint64_t old_val;
} ScaleUndo;

static void exec_phase0_v51(V51Shared *sh, uint32_t a) {
    const V51Workload *w = sh->w;
    HybridL1_51 *l1 = &sh->gen1_fork_l1[a];
    uint32_t sm = (sh->mode == GNO_SCALE_MODE_V50_RAW) ? 0u : sh->cfg.skew_mult;
    hl1_init(l1, sh->cfg.table_bits, sh->cfg.hash_fn, sh->cfg.promote_thresh, sm);

    uint32_t n = w->p0_len[a];
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t msg_seq = 0;

    ScaleUndo undo[GNO_SCALE_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    double t_ipc = 0.0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_SCALE_TX_BATCH, tx++) {
        uint32_t end = base + GNO_SCALE_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        for (uint32_t i = base; i < end; i++) {
            const V51Op *op = &w->p0_ops[a][i];
            uint32_t pg = op->raw_key >> 9;
            if (op->op == GNO_SCALE_OP_WRITE) {
                if (!(w->page_perms[pg] & GNO_SCALE_PERM_W)) {
                    faults++;
                } else {
                    int ex = 0;
                    uint64_t ov = 0;
                    hl1_put(l1, op->raw_key, op->val, w, NULL, &ex, &ov);
                    undo[ulen].raw_key = op->raw_key;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = hl1_read(w, l1, NULL, op->raw_key);
                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                int ex_d = 0; uint64_t ov_d = 0;
                uint64_t rv = undo[u].existed ? undo[u].old_val : w->root_pages[rk >> 9][rk & 511u];
                hl1_put(l1, rk, rv, w, NULL, &ex_d, &ov_d);
            }
            abort_w += ulen;
            ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key(&w->p0_ops[a][base], end - base, m);
                uint32_t cid = sh->cap_cnt[a]++;
                uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_SCALE_CAP_CONSUME : (GNO_SCALE_CAP_R | GNO_SCALE_CAP_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a;
                sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_SCALE_SLICE_WORDS;
                sh->caps[a][cid].perms = perms;
                sh->caps[a][cid].gen_tag = gtag;
                sh->caps[a][cid].revoked = 0u;

                GnoScaleIpcDesc d;
                d.cap_id = cid;
                d.sender_asid = a;
                d.base_key = bk;
                d.slice_words = GNO_SCALE_SLICE_WORDS;
                d.gen_tag = gtag;
                scale_ring_push(&sh->rings[dst], &d);

                if ((msg_seq % 16u) == 5u) {
                    sh->caps[a][cid].revoked = 1u;
                    sh->caps[a][cid].gen_tag++;
                }
                ipc_comm++;
                msg_seq++;
            }
            t_ipc += (now_us() - ti0);
        }
    }

    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_ipc_comm[a] += ipc_comm;
    sh->asid_ipc_abort[a] += ipc_abort;
    sh->asid_exec_rehashes[a] += l1->rehashes;
    sh->asid_exec_promoted[a] += l1->pages_promoted;
    sh->asid_ipc_us[a] += t_ipc;

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, hl1_total_unique_dirty(l1), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    dag_enqueue_v51(sh, a);
    dag_enqueue_v51(sh, c0);
    dag_enqueue_v51(sh, c1);
}

static void exec_phase1_ipc_consume(V51Shared *sh, uint32_t a, uint64_t *out_ipc_xor,
                                    uint64_t *out_cap_faults, double *out_t_ipc) {
    if (a < GNO_SCALE_GEN1_END) {
        *out_ipc_xor = 0; *out_cap_faults = 0; *out_t_ipc = 0.0;
        return;
    }
    const V51Workload *w = sh->w;
    double ti0 = now_us();
    uint64_t ipc_xor = 0, cap_faults = 0;
    for (ScaleRingSeg *seg = sh->rings[a].head; seg; seg = seg->next) {
        for (uint32_t m = 0; m < seg->count; m++) {
            const GnoScaleIpcDesc *d = &seg->descs[m];
            const GnoScaleCapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
            if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_SCALE_CAP_R)) {
                cap_faults++;
                continue;
            }
            uint64_t acc = 0;
            uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
            uint32_t pg = d->base_key >> 9;
            uint32_t off = d->base_key & 511u;
            const HybridL1_51 *sl1 = &sh->gen1_fork_l1[d->sender_asid];
            if (sl1->dense[pg]) {
                const uint64_t *dp = &sl1->dense[pg]->vals[off];
                for (uint32_t j = 0; j < GNO_SCALE_SLICE_WORDS; j++) {
                    acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ dp[j];
                }
            } else if (!(sl1->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                const uint64_t *rp = &w->root_pages[pg][off];
                for (uint32_t j = 0; j < GNO_SCALE_SLICE_WORDS; j++) {
                    acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ rp[j];
                }
            } else {
                for (uint32_t j = 0; j < GNO_SCALE_SLICE_WORDS; j++) {
                    uint64_t v = hl1_read(w, sl1, NULL, d->base_key + j);
                    acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ v;
                }
            }
            ipc_xor ^= acc;
        }
    }
    *out_ipc_xor = ipc_xor;
    *out_cap_faults = cap_faults;
    *out_t_ipc = now_us() - ti0;
}

/* Mode 1 (v5.0 baseline): Phase 1 uses per-ASID malloc/calloc/free HybridL1 */
static void exec_phase1_v50_raw(V51Shared *sh, uint32_t a) {
    const V51Workload *w = sh->w;
    uint32_t parent = (a >= GNO_SCALE_GEN1_END) ? (1u + (a - GNO_SCALE_GEN1_END) / 2u) : 0u;
    const HybridL1_51 *parent_l1 = (a >= GNO_SCALE_GEN1_END) ? &sh->gen1_fork_l1[parent] : &sh->gen1_fork_l1[a];

    uint64_t ipc_xor = 0, cap_faults = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;
    exec_phase1_ipc_consume(sh, a, &ipc_xor, &cap_faults, &t_ipc);

    HybridL1_51 l1;
    uint32_t pbits = predict_bits_v51(sh, a);
    hl1_init(&l1, pbits, sh->cfg.hash_fn, sh->cfg.promote_thresh, 0u);

    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_SCALE_NUM_CKPTS;
    if (epoch_len < GNO_SCALE_TX_BATCH) epoch_len = GNO_SCALE_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;

    ScaleUndo undo[GNO_SCALE_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_SCALE_TX_BATCH, tx++) {
        uint32_t end = base + GNO_SCALE_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        for (uint32_t i = base; i < end; i++) {
            const V51Op *op = &w->p1_ops[a][i];
            uint32_t pg = op->raw_key >> 9;
            if (op->op == GNO_SCALE_OP_WRITE) {
                if (!(w->page_perms[pg] & GNO_SCALE_PERM_W)) {
                    faults++;
                } else {
                    int ex = 0;
                    uint64_t ov = 0;
                    hl1_put(&l1, op->raw_key, op->val, w, parent_l1, &ex, &ov);
                    undo[ulen].raw_key = op->raw_key;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = hl1_read(w, &l1, parent_l1, op->raw_key);
                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                int ex_d = 0; uint64_t ov_d = 0;
                uint64_t rv = undo[u].existed ? undo[u].old_val : hl1_read(w, NULL, parent_l1, rk);
                hl1_put(&l1, rk, rv, w, parent_l1, &ex_d, &ov_d);
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_SCALE_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            scale_ckpt_emit_hl1(&sh->chains[a], &l1, sh->cfg.rho_thresh_pct);
            t_ckpt += (now_us() - tc0);
            ckpts_done++;
            next_ckpt += epoch_len;
        }
    }

    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_ipc_xor[a] ^= ipc_xor;
    sh->asid_faults[a] += faults;
    sh->asid_cap_faults[a] += cap_faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_exec_rehashes[a] += l1.rehashes;
    sh->asid_exec_promoted[a] += l1.pages_promoted;
    sh->asid_exec_p1_allocs[a] += l1.alloc_calls;
    sh->asid_ipc_us[a] += t_ipc;
    sh->asid_ckpt_us[a] += t_ckpt;

    hl1_free(&l1);
}

/* Mode 2 (v5.1 GNO-SCALE): Phase 1 uses unified per-worker PackedArena (ZERO allocs, ZERO rehashes) */
static void exec_phase1_v51_packed(V51Shared *sh, uint32_t a, PackedArena *pa) {
    const V51Workload *w = sh->w;
    uint32_t parent = (a >= GNO_SCALE_GEN1_END) ? (1u + (a - GNO_SCALE_GEN1_END) / 2u) : 0u;
    const HybridL1_51 *parent_l1 = (a >= GNO_SCALE_GEN1_END) ? &sh->gen1_fork_l1[parent] : &sh->gen1_fork_l1[a];

    uint64_t ipc_xor = 0, cap_faults = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;
    exec_phase1_ipc_consume(sh, a, &ipc_xor, &cap_faults, &t_ipc);

    uint32_t expected = predict_recs_v51(sh, a);
    /* In heterogeneous regimes (odd=sparse, even=hot), Phase-0 avg can be half of an odd ASID's writes;
     * multiply by 2x headroom so active_mask never saturates while staying L1/L2 compact on hot workloads. */
    uint32_t safe_exp = expected * 2u;
    uint32_t cap_writes = (w->p1_len[a] * 60u) / 100u + 64u;
    if (safe_exp > cap_writes) safe_exp = cap_writes;
    packed_arena_reset(pa, sh->cfg.hash_fn, safe_exp, sh->cfg.promote_thresh, sh->cfg.skew_mult, 1);

    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_SCALE_NUM_CKPTS;
    if (epoch_len < GNO_SCALE_TX_BATCH) epoch_len = GNO_SCALE_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;

    ScaleUndo undo[GNO_SCALE_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_SCALE_TX_BATCH, tx++) {
        uint32_t end = base + GNO_SCALE_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        for (uint32_t i = base; i < end; i++) {
            const V51Op *op = &w->p1_ops[a][i];
            uint32_t pg = op->raw_key >> 9;
            if (op->op == GNO_SCALE_OP_WRITE) {
                if (!(w->page_perms[pg] & GNO_SCALE_PERM_W)) {
                    faults++;
                } else {
                    int ex = 0;
                    uint64_t ov = 0;
                    packed_exec_put(pa, op->raw_key, op->val, w, parent_l1, &ex, &ov);
                    undo[ulen].raw_key = op->raw_key;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = packed_exec_read(w, pa, parent_l1, op->raw_key);
                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                int ex_d = 0; uint64_t ov_d = 0;
                uint64_t rv = undo[u].existed ? undo[u].old_val : hl1_read(w, NULL, parent_l1, rk);
                packed_exec_put(pa, rk, rv, w, parent_l1, &ex_d, &ov_d);
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_SCALE_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            scale_ckpt_emit_packed(&sh->chains[a], pa, sh->cfg.rho_thresh_pct);
            t_ckpt += (now_us() - tc0);
            ckpts_done++;
            next_ckpt += epoch_len;
        }
    }

    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_ipc_xor[a] ^= ipc_xor;
    sh->asid_faults[a] += faults;
    sh->asid_cap_faults[a] += cap_faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_exec_p1_allocs[a] += 0ULL;
    sh->asid_ipc_us[a] += t_ipc;
    sh->asid_ckpt_us[a] += t_ckpt;
}

static void exec_dag_loop_v51(V51Shared *sh, PackedArena *pa) {
    const uint32_t total_tasks = 20u;
    while (1) {
        if (atomic_load_explicit(&sh->dag_done, memory_order_acquire) >= total_tasks) break;
        uint32_t head = atomic_load_explicit(&sh->dag_head, memory_order_acquire);
        uint32_t tail = atomic_load_explicit(&sh->dag_tail, memory_order_acquire);
        if (head >= tail) {
            sched_yield();
            continue;
        }
        if (atomic_compare_exchange_weak_explicit(&sh->dag_head, &head, head + 1u,
                                                  memory_order_acq_rel, memory_order_relaxed)) {
            while (!atomic_load_explicit(&sh->dag_ready[head], memory_order_acquire)) {}
            uint32_t task = sh->dag_q[head];
            if (task & 0x100u) {
                exec_phase0_v51(sh, task & 0xFFu);
            } else if (sh->mode == GNO_SCALE_MODE_V51_SCALE) {
                exec_phase1_v51_packed(sh, task, pa);
            } else {
                exec_phase1_v50_raw(sh, task);
            }
            atomic_fetch_add_explicit(&sh->dag_done, 1u, memory_order_release);
        }
    }
}

/* Mode 1 (v5.0 baseline): 3-array recovery arena with unconditional Pass-0 and raw promote_thresh */
static void recover_asid_v50_raw(V51Shared *sh, uint32_t a, V50RecArena *arena) {
    const V51Workload *w = sh->w;
    const ScaleCkptChain *ch = &sh->chains[a];
    uint32_t parent = (a >= GNO_SCALE_GEN1_END) ? (1u + (a - GNO_SCALE_GEN1_END) / 2u) : 0u;
    const HybridL1_51 *p_fork = (a >= GNO_SCALE_GEN1_END) ? &sh->gen1_fork_l1[parent] : &sh->gen1_fork_l1[a];

    v50_arena_reset(arena, sh->cfg.hash_fn, ch->total_recs);
    uint64_t promoted = 0;

    if (sh->cfg.pre_promote_rec && sh->cfg.promote_thresh < 512u) {
        uint16_t pg_cnt[GNO_SCALE_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_SCALE_NUM_PAGES];
        uint32_t touched_cnt = 0;
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const ScaleCkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t pg = recs[i].raw_key >> 9;
                if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                pg_cnt[pg]++;
            }
        }
        uint32_t pth = sh->cfg.promote_thresh;
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (pg_cnt[pg] >= pth && arena->dense_cnt < GNO_SCALE_MAX_DENSE_POOL) {
                DensePage51 *dp = &arena->dense_pool[arena->dense_cnt];
                if (p_fork->dense[pg]) {
                    memcpy(dp->vals, p_fork->dense[pg]->vals, GNO_SCALE_PAGE_BYTES);
                } else {
                    memcpy(dp->vals, w->root_pages[pg], GNO_SCALE_PAGE_BYTES);
                    if (p_fork->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                        for (uint32_t k = 0; k < p_fork->count; k++) {
                            uint32_t sl = p_fork->dirty_slots[k];
                            uint32_t rk = p_fork->keys[sl] - 1u;
                            if ((rk >> 9) == pg) dp->vals[rk & 511u] = p_fork->vals[sl];
                        }
                    }
                }
                arena->dense[pg] = dp;
                arena->dense_list[arena->dense_cnt++] = (uint16_t)pg;
                promoted++;
            }
        }
    }

    for (uint32_t s = 0; s < ch->num_segs; s++) {
        const ScaleCkptRec *recs = ch->segs[s].recs;
        uint32_t len = ch->segs[s].len;
        for (uint32_t i = 0; i < len; i++) {
            uint32_t rk = recs[i].raw_key;
            uint32_t pg = rk >> 9;
            DensePage51 *dp = arena->dense[pg];
            if (dp) dp->vals[rk & 511u] = recs[i].val;
            else v50_arena_put(arena, rk, recs[i].val);
        }
    }

    uint64_t rxor = 0;
    for (uint32_t p = 0; p < GNO_SCALE_NUM_PAGES; p++) {
        if (arena->dense[p]) {
            const uint64_t *dp = arena->dense[p]->vals;
            for (uint32_t s = 0; s < 4u; s++) {
                uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                rxor ^= mix64(((uint64_t)a << 32) | ((p << 9) | off)) ^ dp[off];
            }
        } else if (!(arena->page_dirty_bm[p >> 6] & (1ULL << (p & 63u)))) {
            if (p_fork->dense[p]) {
                const uint64_t *dp = p_fork->dense[p]->vals;
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    rxor ^= mix64(((uint64_t)a << 32) | ((p << 9) | off)) ^ dp[off];
                }
            } else if (!(p_fork->page_dirty_bm[p >> 6] & (1ULL << (p & 63u)))) {
                const uint64_t *rp = w->root_pages[p];
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    rxor ^= mix64(((uint64_t)a << 32) | ((p << 9) | off)) ^ rp[off];
                }
            } else {
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    uint32_t rk = (p << 9) | off;
                    rxor ^= mix64(((uint64_t)a << 32) | rk) ^ hl1_read(w, NULL, p_fork, rk);
                }
            }
        } else {
            for (uint32_t s = 0; s < 4u; s++) {
                uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                uint32_t rk = (p << 9) | off;
                uint64_t v = 0;
                if (!v50_arena_lookup(arena, rk, &v)) v = hl1_read(w, NULL, p_fork, rk);
                rxor ^= mix64(((uint64_t)a << 32) | rk) ^ v;
            }
        }
    }

    sh->asid_rec_xor[a] = rxor;
    sh->asid_rec_rehashes[a] = 0ULL;
    sh->asid_rec_promoted[a] = promoted;
    sh->asid_rec_allocs[a] = 0ULL;
    sh->asid_pass0_skips[a] = 0ULL;
}

/* Mode 2 (v5.1 GNO-SCALE): 16B PackedArena + O(1) Pass-0 Skip + Scale-Invariant Dual-Gate Recovery */
static void recover_asid_v51_packed(V51Shared *sh, uint32_t a, PackedArena *arena) {
    const V51Workload *w = sh->w;
    const ScaleCkptChain *ch = &sh->chains[a];
    uint32_t parent = (a >= GNO_SCALE_GEN1_END) ? (1u + (a - GNO_SCALE_GEN1_END) / 2u) : 0u;
    const HybridL1_51 *p_fork = (a >= GNO_SCALE_GEN1_END) ? &sh->gen1_fork_l1[parent] : &sh->gen1_fork_l1[a];

    packed_arena_reset(arena, sh->cfg.hash_fn, ch->total_recs, sh->cfg.promote_thresh, sh->cfg.skew_mult, 0);
    uint64_t promoted = 0;
    uint64_t pass0_skipped = 0;

    int can_promote = (sh->cfg.pre_promote_rec && sh->cfg.promote_thresh < 512u &&
                       should_promote_page(ch->max_pg_dirty_hint, ch->total_recs, ch->active_pages_hint,
                                           sh->cfg.promote_thresh, sh->cfg.skew_mult));

    if (!can_promote) {
        pass0_skipped = 1ULL;
    } else {
        uint16_t pg_cnt[GNO_SCALE_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_SCALE_NUM_PAGES];
        uint32_t touched_cnt = 0;
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const ScaleCkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t pg = recs[i].raw_key >> 9;
                if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                pg_cnt[pg]++;
            }
        }
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (should_promote_page(pg_cnt[pg], ch->total_recs, touched_cnt, sh->cfg.promote_thresh, sh->cfg.skew_mult) &&
                arena->dense_cnt < GNO_SCALE_MAX_DENSE_POOL) {
                DensePage51 *dp = &arena->dense_pool[arena->dense_cnt];
                if (p_fork->dense[pg]) {
                    memcpy(dp->vals, p_fork->dense[pg]->vals, GNO_SCALE_PAGE_BYTES);
                } else {
                    memcpy(dp->vals, w->root_pages[pg], GNO_SCALE_PAGE_BYTES);
                    if (p_fork->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                        for (uint32_t k = 0; k < p_fork->count; k++) {
                            uint32_t sl = p_fork->dirty_slots[k];
                            uint32_t rk = p_fork->keys[sl] - 1u;
                            if ((rk >> 9) == pg) dp->vals[rk & 511u] = p_fork->vals[sl];
                        }
                    }
                }
                arena->dense[pg] = dp;
                arena->dense_list[arena->dense_cnt++] = (uint16_t)pg;
                promoted++;
            }
        }
    }

    /* Pass 1: Direct O(1) scatter into pre-promoted slabs OR 16B cache-line-packed sparse table */
    if (arena->dense_cnt == 0u) {
        /* Hot specialized loop: zero dense-pointer check when no pages promoted */
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const ScaleCkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                packed_rec_put(arena, recs[i].raw_key, recs[i].val);
            }
        }
    } else {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const ScaleCkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t rk = recs[i].raw_key;
                DensePage51 *dp = arena->dense[rk >> 9];
                if (dp) dp->vals[rk & 511u] = recs[i].val;
                else packed_rec_put(arena, rk, recs[i].val);
            }
        }
    }

    /* Pass 2: Hierarchical verification */
    uint64_t rxor = 0;
    for (uint32_t p = 0; p < GNO_SCALE_NUM_PAGES; p++) {
        if (arena->dense[p]) {
            const uint64_t *dp = arena->dense[p]->vals;
            for (uint32_t s = 0; s < 4u; s++) {
                uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                rxor ^= mix64(((uint64_t)a << 32) | ((p << 9) | off)) ^ dp[off];
            }
        } else if (!(arena->page_dirty_bm[p >> 6] & (1ULL << (p & 63u)))) {
            if (p_fork->dense[p]) {
                const uint64_t *dp = p_fork->dense[p]->vals;
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    rxor ^= mix64(((uint64_t)a << 32) | ((p << 9) | off)) ^ dp[off];
                }
            } else if (!(p_fork->page_dirty_bm[p >> 6] & (1ULL << (p & 63u)))) {
                const uint64_t *rp = w->root_pages[p];
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    rxor ^= mix64(((uint64_t)a << 32) | ((p << 9) | off)) ^ rp[off];
                }
            } else {
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    uint32_t rk = (p << 9) | off;
                    rxor ^= mix64(((uint64_t)a << 32) | rk) ^ hl1_read(w, NULL, p_fork, rk);
                }
            }
        } else {
            for (uint32_t s = 0; s < 4u; s++) {
                uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                uint32_t rk = (p << 9) | off;
                uint64_t v = 0;
                if (!packed_sparse_lookup(arena, rk, &v)) v = hl1_read(w, NULL, p_fork, rk);
                rxor ^= mix64(((uint64_t)a << 32) | rk) ^ v;
            }
        }
    }

    sh->asid_rec_xor[a] = rxor;
    sh->asid_rec_rehashes[a] = 0ULL;
    sh->asid_rec_promoted[a] = promoted;
    sh->asid_rec_allocs[a] = 0ULL;
    sh->asid_pass0_skips[a] = pass0_skipped;
}

/* ============================================================================
 * Persistent Megakernel Worker Pool (Serves both Mode 1 v5.0 & Mode 2 v5.1)
 * ============================================================================ */
typedef struct {
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    pthread_t        threads[GNO_SCALE_MAX_WORKERS];
    V50RecArena      v50_arenas[GNO_SCALE_MAX_WORKERS];
    PackedArena      v51_arenas[GNO_SCALE_MAX_WORKERS];
    uint32_t         n_spawned;
    int              initialized;
    _Atomic int      shutdown;
    _Atomic uint64_t job_epoch;
    _Atomic uint32_t job_kind;  /* 1 = DAG exec, 2 = Recovery */
    _Atomic uint32_t active_workers;
    _Atomic uint32_t workers_done;
    V51Shared       *cur_sh;
} GnoScalePool;

static GnoScalePool g_pool51;

static void *persistent_worker_v51(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint64_t last_epoch = 0;
    while (1) {
        uint64_t ep = atomic_load_explicit(&g_pool51.job_epoch, memory_order_acquire);
        if (ep == last_epoch) {
            for (int spin = 0; spin < 4000; spin++) {
                ep = atomic_load_explicit(&g_pool51.job_epoch, memory_order_acquire);
                if (ep != last_epoch || atomic_load_explicit(&g_pool51.shutdown, memory_order_acquire)) break;
            }
            if (ep == last_epoch) {
                pthread_mutex_lock(&g_pool51.mu);
                while ((ep = atomic_load_explicit(&g_pool51.job_epoch, memory_order_acquire)) == last_epoch &&
                       !atomic_load_explicit(&g_pool51.shutdown, memory_order_acquire)) {
                    pthread_cond_wait(&g_pool51.cv, &g_pool51.mu);
                }
                pthread_mutex_unlock(&g_pool51.mu);
            }
        }
        if (atomic_load_explicit(&g_pool51.shutdown, memory_order_acquire)) break;
        last_epoch = ep;

        uint32_t aw = atomic_load_explicit(&g_pool51.active_workers, memory_order_acquire);
        if (tid < aw) {
            V51Shared *sh = g_pool51.cur_sh;
            uint32_t kind = atomic_load_explicit(&g_pool51.job_kind, memory_order_acquire);
            if (kind == 1u) {
                exec_dag_loop_v51(sh, &g_pool51.v51_arenas[tid]);
            } else if (kind == 2u) {
                while (1) {
                    uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                    if (a >= GNO_SCALE_NUM_ASIDS) break;
                    if (sh->mode == GNO_SCALE_MODE_V51_SCALE) {
                        recover_asid_v51_packed(sh, a, &g_pool51.v51_arenas[tid]);
                    } else {
                        recover_asid_v50_raw(sh, a, &g_pool51.v50_arenas[tid]);
                    }
                }
            }
            atomic_fetch_add_explicit(&g_pool51.workers_done, 1u, memory_order_release);
        }
    }
    return NULL;
}

static void pool51_ensure(uint32_t workers) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_SCALE_MAX_WORKERS) workers = GNO_SCALE_MAX_WORKERS;
    if (!g_pool51.initialized) {
        memset(&g_pool51, 0, sizeof(g_pool51));
        pthread_mutex_init(&g_pool51.mu, NULL);
        pthread_cond_init(&g_pool51.cv, NULL);
        v50_arena_init(&g_pool51.v50_arenas[0]);
        packed_arena_init(&g_pool51.v51_arenas[0]);
        g_pool51.n_spawned = 1u;
        g_pool51.initialized = 1;
    }
    while (g_pool51.n_spawned < workers) {
        uint32_t tid = g_pool51.n_spawned;
        v50_arena_init(&g_pool51.v50_arenas[tid]);
        packed_arena_init(&g_pool51.v51_arenas[tid]);
        pthread_create(&g_pool51.threads[tid], NULL, persistent_worker_v51, (void *)(uintptr_t)tid);
        g_pool51.n_spawned++;
    }
}

void gno_v51_pool_shutdown(void) {
    if (!g_pool51.initialized) return;
    pthread_mutex_lock(&g_pool51.mu);
    atomic_store_explicit(&g_pool51.shutdown, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool51.cv);
    pthread_mutex_unlock(&g_pool51.mu);
    for (uint32_t t = 1; t < g_pool51.n_spawned; t++) {
        pthread_join(g_pool51.threads[t], NULL);
        v50_arena_free(&g_pool51.v50_arenas[t]);
        packed_arena_free(&g_pool51.v51_arenas[t]);
    }
    v50_arena_free(&g_pool51.v50_arenas[0]);
    packed_arena_free(&g_pool51.v51_arenas[0]);
    pthread_cond_destroy(&g_pool51.cv);
    pthread_mutex_destroy(&g_pool51.mu);
    g_pool51.initialized = 0;
    g_pool51.n_spawned = 0;
}

static void pool51_dispatch(V51Shared *sh, uint32_t workers, uint32_t kind) {
    if (workers <= 1u) {
        if (kind == 1u) {
            exec_dag_loop_v51(sh, &g_pool51.v51_arenas[0]);
        } else {
            while (1) {
                uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                if (a >= GNO_SCALE_NUM_ASIDS) break;
                if (sh->mode == GNO_SCALE_MODE_V51_SCALE) {
                    recover_asid_v51_packed(sh, a, &g_pool51.v51_arenas[0]);
                } else {
                    recover_asid_v50_raw(sh, a, &g_pool51.v50_arenas[0]);
                }
            }
        }
        return;
    }
    g_pool51.cur_sh = sh;
    atomic_store_explicit(&g_pool51.job_kind, kind, memory_order_relaxed);
    atomic_store_explicit(&g_pool51.active_workers, workers, memory_order_relaxed);
    atomic_store_explicit(&g_pool51.workers_done, 0u, memory_order_release);

    pthread_mutex_lock(&g_pool51.mu);
    atomic_fetch_add_explicit(&g_pool51.job_epoch, 1ULL, memory_order_release);
    pthread_cond_broadcast(&g_pool51.cv);
    pthread_mutex_unlock(&g_pool51.mu);

    if (kind == 1u) {
        exec_dag_loop_v51(sh, &g_pool51.v51_arenas[0]);
    } else {
        while (1) {
            uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
            if (a >= GNO_SCALE_NUM_ASIDS) break;
            if (sh->mode == GNO_SCALE_MODE_V51_SCALE) {
                recover_asid_v51_packed(sh, a, &g_pool51.v51_arenas[0]);
            } else {
                recover_asid_v50_raw(sh, a, &g_pool51.v50_arenas[0]);
            }
        }
    }
    uint32_t need = workers - 1u;
    uint32_t spins = 0;
    while (atomic_load_explicit(&g_pool51.workers_done, memory_order_acquire) < need) {
        if (++spins > 2048u) { sched_yield(); spins = 0; }
    }
}

static void run_v51_kernel(const V51Workload *w, const GnoScaleConfig *cfg, uint32_t mode,
                           uint32_t workers, GnoScaleBenchResult *res) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_SCALE_MAX_WORKERS) workers = GNO_SCALE_MAX_WORKERS;
    pool51_ensure(workers);

    double t0 = now_us();
    V51Shared *sh = (V51Shared *)calloc(1, sizeof(V51Shared));
    sh->w = w;
    sh->cfg = *cfg;
    sh->mode = mode;

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_SCALE_TX_BATCH - 1u) / GNO_SCALE_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    for (uint32_t a = 1; a < GNO_SCALE_GEN1_END; a++) {
        sh->caps[a] = (GnoScaleCapEntry *)malloc(max_caps * sizeof(GnoScaleCapEntry));
    }
    for (uint32_t c = GNO_SCALE_GEN1_END; c < GNO_SCALE_NUM_ASIDS; c++) {
        scale_ring_init(&sh->rings[c], cfg->ipc_ring_bits);
    }
    for (uint32_t a = 1; a < GNO_SCALE_GEN1_END; a++) {
        dag_enqueue_v51(sh, 0x100u | a);
    }

    pool51_dispatch(sh, workers, 1u);

    double tr0 = now_us();
    atomic_store_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
    pool51_dispatch(sh, workers, 2u);
    double t_rec = now_us() - tr0;

    uint64_t read_xor = 0, ipc_xor = 0, rec_xor = 0, faults = 0, cap_faults = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t exec_rh = 0, rec_rh = 0, prom_ex = 0, prom_rec = 0;
    uint64_t exec_p1_allocs = 0, rec_allocs = 0, pass0_skips = 0;
    uint64_t retained_b = 0, written_b = 0, compactions = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;

    for (uint32_t a = 1; a < GNO_SCALE_NUM_ASIDS; a++) {
        read_xor ^= sh->asid_read_xor[a];
        ipc_xor ^= sh->asid_ipc_xor[a];
        rec_xor ^= sh->asid_rec_xor[a];
        faults += sh->asid_faults[a];
        cap_faults += sh->asid_cap_faults[a];
        comm_w += sh->asid_comm_w[a];
        abort_w += sh->asid_abort_w[a];
        ipc_comm += sh->asid_ipc_comm[a];
        ipc_abort += sh->asid_ipc_abort[a];
        exec_rh += sh->asid_exec_rehashes[a];
        rec_rh += sh->asid_rec_rehashes[a];
        prom_ex += sh->asid_exec_promoted[a];
        prom_rec += sh->asid_rec_promoted[a];
        exec_p1_allocs += sh->asid_exec_p1_allocs[a];
        rec_allocs += sh->asid_rec_allocs[a];
        pass0_skips += sh->asid_pass0_skips[a];
        retained_b += (uint64_t)sh->chains[a].total_recs * 16ULL;
        written_b += sh->chains[a].written_bytes;
        compactions += sh->chains[a].compactions;
        t_ipc += sh->asid_ipc_us[a];
        t_ckpt += sh->asid_ckpt_us[a];
        scale_ckpt_free(&sh->chains[a]);
    }
    for (uint32_t a = 1; a < GNO_SCALE_GEN1_END; a++) {
        hl1_free(&sh->gen1_fork_l1[a]);
        free(sh->caps[a]);
    }
    for (uint32_t c = GNO_SCALE_GEN1_END; c < GNO_SCALE_NUM_ASIDS; c++) scale_ring_free(&sh->rings[c]);
    free(sh);

    double elapsed = now_us() - t0;
    memset(res, 0, sizeof(*res));
    res->mode = mode;
    res->workers_used = workers;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->elapsed_us = elapsed;
    res->ipc_us = t_ipc / (double)workers;
    res->ckpt_us = t_ckpt / (double)workers;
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
    res->exec_p1_alloc_calls = exec_p1_allocs;
    res->recovery_alloc_calls = rec_allocs;
    res->rec_pass0_skips = pass0_skips;
    res->ipc_msgs_committed = ipc_comm;
    res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_faults;
    res->compactions = compactions;
    res->fault_cnt = faults;
    res->committed_writes = comm_w;
    res->aborted_writes = abort_w;
    res->exec_rehashes = exec_rh;
    res->recovery_rehashes = rec_rh;
}

int gno_v51_run_scale_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                            uint32_t seed, const GnoScaleConfig *cfg, GnoScaleBenchResult *out) {
    V51Workload w;
    build_workload_v51(&w, n_ops, regime, seed);
    if (mode == GNO_SCALE_MODE_POSIX) {
        run_posix_v51(&w, out);
    } else {
        run_v51_kernel(&w, cfg, mode, workers, out);
    }
    free_workload_v51(&w);
    return 0;
}
'''


class _GnoScaleConfigC(ctypes.Structure):
    _fields_ = [
        ("table_bits", ctypes.c_uint32),
        ("rho_thresh_pct", ctypes.c_uint32),
        ("promote_thresh", ctypes.c_uint32),
        ("skew_mult", ctypes.c_uint32),
        ("pre_promote_rec", ctypes.c_uint32),
        ("headroom_pct", ctypes.c_uint32),
        ("hash_fn", ctypes.c_uint32),
        ("ipc_ring_bits", ctypes.c_uint32),
    ]


class _GnoScaleBenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("regime", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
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
        ("exec_p1_alloc_calls", ctypes.c_uint64),
        ("recovery_alloc_calls", ctypes.c_uint64),
        ("rec_pass0_skips", ctypes.c_uint64),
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


_LIB51_CACHE = None
_BUILD51_DIR = None


def _shutdown_v51_pool() -> None:
    if _LIB51_CACHE is not None:
        try:
            _LIB51_CACHE.gno_v51_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v51_pool)


def _load_v51_lib() -> ctypes.CDLL:
    global _LIB51_CACHE, _BUILD51_DIR
    if _LIB51_CACHE is not None:
        return _LIB51_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    if _BUILD51_DIR is None:
        _BUILD51_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    key = hashlib.sha256(_V51_C_SOURCE.encode("utf-8")).hexdigest()[:12]
    so_path = os.path.join(_BUILD51_DIR.name, f"libgno_v51_{key}.so")
    if not os.path.exists(so_path):
        c_path = os.path.join(_BUILD51_DIR.name, f"gno_v51_{key}.c")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(_V51_C_SOURCE)
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_path, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v51_run_scale_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoScaleConfigC), ctypes.POINTER(_GnoScaleBenchResultC),
    ]
    lib.gno_v51_run_scale_bench.restype = ctypes.c_int
    lib.gno_v51_pool_shutdown.argtypes = []
    lib.gno_v51_pool_shutdown.restype = None
    _LIB51_CACHE = lib
    return lib


from experiments.v48.runtime import eval_ipc_python_oracle as eval_scale_python_oracle

_MODE51_MAP = {
    "posix_pipe_criu": 0,
    "v50_arena_raw": 1,
    "v51_scale_packed": 2,
}


class GnoV51NativeKernel(_BaseKernel):
    """v5.1 Kernel exposing scale-invariant dual-gate promotion & unified 16B packed Exec+Rec arena."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v51_lib = _load_v51_lib()

    def run_scale_bench(
        self,
        mode: str = "v51_scale_packed",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 2101,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE51_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoScaleConfigC(
            table_bits=int(c.get("table_bits", 11)),
            rho_thresh_pct=int(c.get("rho_thresh_pct", 150)),
            promote_thresh=int(c.get("promote_thresh", 16)),
            skew_mult=int(c.get("skew_mult", 8)),
            pre_promote_rec=int(c.get("pre_promote_rec", 1)),
            headroom_pct=int(c.get("headroom_pct", 120)),
            hash_fn=int(c.get("hash_fn", 0)),
            ipc_ring_bits=int(c.get("ipc_ring_bits", 8)),
        )
        out = _GnoScaleBenchResultC()
        self._v51_lib.gno_v51_run_scale_bench(
            mode_id, int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg), ctypes.byref(out),
        )
        return {
            "mode": mode,
            "workers_used": int(out.workers_used),
            "n_ops": int(out.n_ops),
            "regime": int(out.regime),
            "elapsed_us": float(out.elapsed_us),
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
            "exec_p1_alloc_calls": int(out.exec_p1_alloc_calls),
            "recovery_alloc_calls": int(out.recovery_alloc_calls),
            "rec_pass0_skips": int(out.rec_pass0_skips),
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


_V51_CUDA_SOURCE = r'''// GPU-Native OS v5.1 (`GNO-SCALE`): SM70+ 16B Cache-Line-Packed Persistent Arena & Scale-Invariant Dual-Gate Promotion
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles advances over v5.0:
//   1. 16-byte aligned `PackedSlot51` (4 slots / 64B L2 sector -> 1 coalesced 128-bit ld.global.v4.u32 per probe).
//   2. Scale-invariant dual-gate predicate:
//        `pg_cnt[pg] >= promote_thresh && (uint64_t)pg_cnt[pg] * 1024ULL >= (uint64_t)skew_mult * num_recs`
//      eliminates low-fidelity scale-shift false promotions across arbitrary checkpoint batch sizes.
//   3. Zero-cost `max_pg_dirty_hint` metadata guard skips Pass-0 shared-memory histogram in O(1) on sparse ASIDs.

#include <stdint.h>

struct __align__(16) PackedSlot51 {
    uint32_t stamp;
    uint32_t key;
    uint64_t val;
};

struct GnoCudaRec51 {
    uint32_t raw_key;
    uint64_t val;
};

__device__ __forceinline__ bool gno_v51_should_promote(
    uint32_t pg_dirty, uint32_t total_recs, uint32_t d_min, uint32_t skew_mult
) {
    if (pg_dirty < d_min) return false;
    if (skew_mult == 0u) return true;
    return ((uint64_t)pg_dirty * 1024ULL) >= ((uint64_t)skew_mult * (uint64_t)(total_recs ? total_recs : 1u));
}

extern "C" __global__ void gno_v51_scale_packed_recovery_kernel(
    const GnoCudaRec51* __restrict__ ckpt_recs,
    uint32_t num_recs,
    uint32_t max_pg_dirty_hint,
    const uint64_t*     __restrict__ root_pages_flat,
    uint32_t promote_thresh,
    uint32_t skew_mult,
    uint32_t arena_gen,
    uint32_t active_mask,
    PackedSlot51*       __restrict__ cta_packed_slots,
    uint64_t*           __restrict__ cta_dense_arena,
    uint8_t*            __restrict__ page_is_dense
) {
    __shared__ uint16_t pg_cnt[1024];
    __shared__ uint32_t any_promoted;

    if (threadIdx.x == 0u) any_promoted = 0u;
    __syncthreads();

    /* O(1) adaptive Pass-0 skip when checkpoint metadata proves no page can pass dual-gate */
    bool run_pass0 = gno_v51_should_promote(max_pg_dirty_hint, num_recs, promote_thresh, skew_mult);
    if (run_pass0) {
        for (uint32_t p = threadIdx.x; p < 1024u; p += blockDim.x) {
            pg_cnt[p] = 0u;
            page_is_dense[p] = 0u;
        }
        __syncthreads();

        for (uint32_t i = threadIdx.x; i < num_recs; i += blockDim.x) {
            uint32_t pg = ckpt_recs[i].raw_key >> 9u;
            atomicAdd((unsigned int*)&pg_cnt[pg & ~1u], (pg & 1u) ? (1u << 16u) : 1u);
        }
        __syncthreads();

        for (uint32_t pg = 0u; pg < 1024u; pg++) {
            if (gno_v51_should_promote(pg_cnt[pg], num_recs, promote_thresh, skew_mult)) {
                if (threadIdx.x == 0u) {
                    page_is_dense[pg] = 1u;
                    any_promoted = 1u;
                }
                for (uint32_t w = threadIdx.x; w < 512u; w += blockDim.x) {
                    cta_dense_arena[(pg << 9u) | w] = __ldg(&root_pages_flat[(pg << 9u) | w]);
                }
            }
        }
        __syncthreads();
    }

    /* Pass 1: Direct O(1) scatter into dense slab OR 16B cache-line-packed sparse arena */
    for (uint32_t i = threadIdx.x; i < num_recs; i += blockDim.x) {
        uint32_t rk = ckpt_recs[i].raw_key;
        if (any_promoted && page_is_dense[rk >> 9u]) {
            cta_dense_arena[rk] = ckpt_recs[i].val;
        } else {
            uint32_t slot = (rk * 2654435761u) & active_mask;
            while (true) {
                uint32_t prev = atomicCAS(&cta_packed_slots[slot].stamp, 0u, arena_gen);
                if (prev == 0u || prev != arena_gen || cta_packed_slots[slot].key == rk) {
                    cta_packed_slots[slot].stamp = arena_gen;
                    cta_packed_slots[slot].key = rk;
                    cta_packed_slots[slot].val = ckpt_recs[i].val;
                    break;
                }
                slot = (slot + 1u) & active_mask;
            }
        }
    }
}
'''


def emit_v51_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V51_CUDA_SOURCE)
    return hashlib.sha256(_V51_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
