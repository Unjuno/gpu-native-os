"""GPU-Native OS v4.8 Runtime (`GNO-IPC`): Zero-Copy Capability IPC & Pareto Compaction."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

try:
    from experiments.v47.runtime import GnoV47NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass


_V48_C_SOURCE = r'''
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#include "kernel_abi_v48.h"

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

static inline uint32_t hash_key_v48(uint32_t k, uint32_t mask, uint32_t hfn) {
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

typedef struct {
    uint32_t asid;
    uint32_t op;
    uint32_t raw_key;
    uint64_t val;
    uint32_t flags; /* bit 0 = ipc_base_hint */
} V48Op;

typedef struct {
    V48Op   *p0_ops[GNO_IPC_GEN1_END];
    uint32_t p0_len[GNO_IPC_GEN1_END];
    V48Op   *p1_ops[GNO_IPC_NUM_ASIDS];
    uint32_t p1_len[GNO_IPC_NUM_ASIDS];
    uint64_t *root_pages[GNO_IPC_NUM_PAGES];
    uint8_t   page_perms[GNO_IPC_NUM_PAGES];
    uint32_t  n_ops;
    uint32_t  regime;
    uint32_t  seed;
} V48Workload;

static void build_workload_v48(V48Workload *w, uint32_t n_ops, uint32_t regime, uint32_t seed) {
    memset(w, 0, sizeof(*w));
    if (n_ops < 960u) n_ops = 960u;
    n_ops = (n_ops / 960u) * 960u;
    w->n_ops = n_ops;
    w->regime = regime;
    w->seed = seed;

    uint64_t rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)regime << 32) ^ 0xA5A5A5A5ULL;
    for (uint32_t p = 0; p < GNO_IPC_NUM_PAGES; p++) {
        w->root_pages[p] = (uint64_t *)malloc(GNO_IPC_WORDS_PER_PAGE * sizeof(uint64_t));
        uint8_t perm = (uint8_t)(GNO_IPC_PERM_PRESENT | GNO_IPC_PERM_R | GNO_IPC_PERM_W);
        if ((p & 31u) == 31u) perm = (uint8_t)(GNO_IPC_PERM_PRESENT | GNO_IPC_PERM_R); /* 1/32 read-only */
        w->page_perms[p] = perm;
        for (uint32_t j = 0; j < GNO_IPC_WORDS_PER_PAGE; j++) {
            w->root_pages[p][j] = mix64((((uint64_t)p << 16) | j) ^ (uint64_t)seed);
        }
    }

    uint32_t p0_total = n_ops / 3u;
    uint32_t p1_total = n_ops - p0_total;
    uint32_t p0_per = p0_total / 5u;
    uint32_t p1_per = p1_total / 15u;

    /* Page ranges & locality by regime:
     *   0 = train_mixed_ipc (balanced sparse + hot)
     *   1 = massive_sparse_ipc_8ckpt (wide sparse working set, low write amp)
     *   2 = hot_overwrite_ipc_8ckpt (narrow hot set, high write amp)
     */
    for (uint32_t a = 1; a < GNO_IPC_GEN1_END; a++) {
        w->p0_len[a] = p0_per;
        w->p0_ops[a] = (V48Op *)malloc(p0_per * sizeof(V48Op));
        for (uint32_t i = 0; i < p0_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_IPC_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_IPC_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 16u) % (GNO_IPC_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 12u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 512u : 24u;
                uint32_t base_pg = (a * 37u) % (GNO_IPC_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_IPC_WORDS_PER_PAGE : 96u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p0_ops[a][i].asid = a;
            w->p0_ops[a][i].op = is_write ? GNO_IPC_OP_WRITE : GNO_IPC_OP_READ;
            w->p0_ops[a][i].raw_key = (pg << 9) | off;
            w->p0_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ i);
            w->p0_ops[a][i].flags = 0u;
        }
    }

    for (uint32_t a = 1; a < GNO_IPC_NUM_ASIDS; a++) {
        w->p1_len[a] = p1_per;
        w->p1_ops[a] = (V48Op *)malloc(p1_per * sizeof(V48Op));
        for (uint32_t i = 0; i < p1_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_IPC_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_IPC_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = ((a * 19u) % (GNO_IPC_NUM_PAGES - 32u));
                pg = base_pg + (uint32_t)(r % 8u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 400u : 16u;
                uint32_t base_pg = (a * 29u) % (GNO_IPC_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_IPC_WORDS_PER_PAGE : 80u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? 1u : 0u;
            w->p1_ops[a][i].asid = a;
            w->p1_ops[a][i].op = is_write ? GNO_IPC_OP_WRITE : GNO_IPC_OP_READ;
            w->p1_ops[a][i].raw_key = (pg << 9) | off;
            w->p1_ops[a][i].val = mix64(r ^ ((uint64_t)a << 40) ^ (i + 0x10000u));
            w->p1_ops[a][i].flags = 0u;
        }
    }
}

static void free_workload_v48(V48Workload *w) {
    for (uint32_t p = 0; p < GNO_IPC_NUM_PAGES; p++) free(w->root_pages[p]);
    for (uint32_t a = 1; a < GNO_IPC_GEN1_END; a++) free(w->p0_ops[a]);
    for (uint32_t a = 1; a < GNO_IPC_NUM_ASIDS; a++) free(w->p1_ops[a]);
}

/* Deterministic IPC slice key derivation from TX index and slot */
static inline uint32_t derive_ipc_base_key(const V48Op *tx_ops, uint32_t tx_len, uint32_t msg_k) {
    uint32_t rk = tx_ops[(msg_k * 13u) % tx_len].raw_key;
    uint32_t pg = rk >> 9;
    uint32_t off = (rk & 511u) & ~(GNO_IPC_SLICE_WORDS - 1u); /* align to 64 words */
    return (pg << 9) | off;
}

/* ============================================================================
 * Mode 0: POSIX 4 KiB CoW + CRIU Full-Page Dumps + Double-Copy Pipe IPC (1T)
 * ============================================================================ */
typedef struct {
    GnoIpcDesc desc;
    uint64_t   payload[GNO_IPC_SLICE_WORDS];
} PosixPipeMsg;

static void run_posix_pipe_criu(const V48Workload *w, GnoIpcBenchResult *res) {
    double t0 = now_us();
    double t_ipc = 0.0, t_ckpt = 0.0, t_rec = 0.0;

    uint64_t *asid_pages[GNO_IPC_NUM_ASIDS][GNO_IPC_NUM_PAGES];
    uint64_t *gen1_fork_pages[GNO_IPC_GEN1_END][GNO_IPC_NUM_PAGES];
    uint8_t   asid_owned[GNO_IPC_NUM_ASIDS][GNO_IPC_NUM_PAGES];
    uint8_t   asid_dirty_pg[GNO_IPC_NUM_ASIDS][GNO_IPC_NUM_PAGES];
    uint64_t **alloc_pages = (uint64_t **)malloc((GNO_IPC_NUM_ASIDS * GNO_IPC_NUM_PAGES * 2u) * sizeof(uint64_t *));
    uint32_t   alloc_cnt = 0;
    memset(asid_pages, 0, sizeof(asid_pages));
    memset(gen1_fork_pages, 0, sizeof(gen1_fork_pages));
    memset(asid_owned, 0, sizeof(asid_owned));
    memset(asid_dirty_pg, 0, sizeof(asid_dirty_pg));

    for (uint32_t a = 1; a < GNO_IPC_GEN1_END; a++) {
        for (uint32_t p = 0; p < GNO_IPC_NUM_PAGES; p++) asid_pages[a][p] = w->root_pages[p];
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_IPC_TX_BATCH - 1u) / GNO_IPC_TX_BATCH;
    uint32_t max_msgs_per_child = max_tx_p0 * 2u + 8u;
    PosixPipeMsg *pipe_buf[GNO_IPC_NUM_ASIDS];
    uint32_t      pipe_cnt[GNO_IPC_NUM_ASIDS];
    memset(pipe_buf, 0, sizeof(pipe_buf));
    memset(pipe_cnt, 0, sizeof(pipe_cnt));
    for (uint32_t c = GNO_IPC_GEN1_END; c < GNO_IPC_NUM_ASIDS; c++) {
        pipe_buf[c] = (PosixPipeMsg *)malloc(max_msgs_per_child * sizeof(PosixPipeMsg));
    }

    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    GnoCapEntry *caps[GNO_IPC_GEN1_END];
    uint32_t     cap_cnt[GNO_IPC_GEN1_END];
    memset(caps, 0, sizeof(caps));
    memset(cap_cnt, 0, sizeof(cap_cnt));
    for (uint32_t a = 1; a < GNO_IPC_GEN1_END; a++) {
        caps[a] = (GnoCapEntry *)malloc(max_caps * sizeof(GnoCapEntry));
    }

    uint64_t read_xor = 0, ipc_xor = 0, fault_cnt = 0, cap_fault_cnt = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, ipc_copied = 0;

    typedef struct { uint32_t pg; uint32_t off; uint64_t old_v; } UndoRec;
    UndoRec undo[GNO_IPC_TX_BATCH];

    /* Phase 0: Gen-1 ASIDs 1..5 + POSIX pipe send (kernel copy #1) */
    for (uint32_t a = 1; a < GNO_IPC_GEN1_END; a++) {
        uint32_t n = w->p0_len[a];
        uint32_t c0 = 6u + 2u * (a - 1u);
        uint32_t c1 = c0 + 1u;
        uint32_t msg_seq = 0;
        for (uint32_t base = 0, tx = 0; base < n; base += GNO_IPC_TX_BATCH, tx++) {
            uint32_t end = base + GNO_IPC_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            uint64_t tx_rxor = 0;
            uint32_t tx_faults = 0;
            for (uint32_t i = base; i < end; i++) {
                const V48Op *op = &w->p0_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_IPC_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_IPC_PERM_W)) {
                        tx_faults++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_IPC_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_IPC_PAGE_BYTES);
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
                    tx_rxor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ asid_pages[a][pg][off];
                }
            }
            fault_cnt += tx_faults;
            read_xor ^= tx_rxor;

            if ((tx % 10u) == 3u) {
                for (int u = (int)ulen - 1; u >= 0; u--) {
                    asid_pages[a][undo[u].pg][undo[u].off] = undo[u].old_v;
                }
                abort_w += ulen;
                ipc_abort += 4u;
            } else {
                comm_w += ulen;
                double ti0 = now_us();
                /* Emit 4 IPC messages (2 to c0, 2 to c1) via POSIX pipe write copy */
                for (uint32_t m = 0; m < 4u; m++) {
                    uint32_t dst = (m & 1u) ? c1 : c0;
                    uint32_t bk = derive_ipc_base_key(&w->p0_ops[a][base], end - base, m);
                    uint32_t cid = cap_cnt[a]++;
                    uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_CAP_PERM_CONSUME : (GNO_CAP_PERM_R | GNO_CAP_PERM_CONSUME);
                    uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                    caps[a][cid].owner_asid = a;
                    caps[a][cid].base_key = bk;
                    caps[a][cid].slice_words = GNO_IPC_SLICE_WORDS;
                    caps[a][cid].perms = perms;
                    caps[a][cid].gen_tag = gtag;
                    caps[a][cid].revoked = 0u;

                    PosixPipeMsg *pm = &pipe_buf[dst][pipe_cnt[dst]++];
                    pm->desc.cap_id = cid;
                    pm->desc.sender_asid = a;
                    pm->desc.base_key = bk;
                    pm->desc.slice_words = GNO_IPC_SLICE_WORDS;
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
        /* Flush POSIX pipe payload copies at Phase-0 fork fence & freeze fork pages */
        {
            double ti0 = now_us();
            for (uint32_t ci = 0; ci < 2u; ci++) {
                uint32_t dst = (ci == 0u) ? c0 : c1;
                for (uint32_t m = 0; m < pipe_cnt[dst]; m++) {
                    PosixPipeMsg *pm = &pipe_buf[dst][m];
                    uint32_t pg = pm->desc.base_key >> 9;
                    uint32_t off = pm->desc.base_key & 511u;
                    memcpy(pm->payload, &asid_pages[a][pg][off], GNO_IPC_SLICE_WORDS * sizeof(uint64_t));
                    ipc_copied += GNO_IPC_SLICE_WORDS * sizeof(uint64_t);
                }
            }
            t_ipc += (now_us() - ti0);
        }
        /* Fork to Gen-2 children c0, c1 with true CoW (clear parent ownership + reset dirty) */
        for (uint32_t p = 0; p < GNO_IPC_NUM_PAGES; p++) {
            gen1_fork_pages[a][p] = asid_pages[a][p];
            asid_pages[c0][p] = asid_pages[a][p];
            asid_pages[c1][p] = asid_pages[a][p];
            asid_owned[a][p] = 0u;
            asid_dirty_pg[a][p] = 0u;
        }
    }

    /* Phase 1: Gen-2 consumes POSIX pipe (kernel->user copy #2), then all 1..15 run E=8 checkpoints */
    uint64_t *ckpt_img[GNO_IPC_NUM_ASIDS][GNO_IPC_NUM_PAGES];
    memset(ckpt_img, 0, sizeof(ckpt_img));
    uint64_t retained_b = 0, written_b = 0;

    for (uint32_t a = 1; a < GNO_IPC_NUM_ASIDS; a++) {
        if (a >= GNO_IPC_GEN1_END) {
            double ti0 = now_us();
            uint64_t user_rx_buf[GNO_IPC_SLICE_WORDS];
            for (uint32_t m = 0; m < pipe_cnt[a]; m++) {
                const PosixPipeMsg *pm = &pipe_buf[a][m];
                const GnoCapEntry *ce = &caps[pm->desc.sender_asid][pm->desc.cap_id];
                /* POSIX pipe still copies payload out of kernel pipe before user checks */
                memcpy(user_rx_buf, pm->payload, GNO_IPC_SLICE_WORDS * sizeof(uint64_t));
                ipc_copied += GNO_IPC_SLICE_WORDS * sizeof(uint64_t);
                if (ce->revoked || ce->gen_tag != pm->desc.gen_tag || !(ce->perms & GNO_CAP_PERM_R)) {
                    cap_fault_cnt++;
                } else {
                    uint64_t acc = 0;
                    for (uint32_t j = 0; j < GNO_IPC_SLICE_WORDS; j++) {
                        acc ^= mix64(((uint64_t)a << 48) | ((uint64_t)pm->desc.cap_id << 32) | (uint64_t)(pm->desc.base_key + j)) ^ user_rx_buf[j];
                    }
                    ipc_xor ^= acc;
                }
            }
            t_ipc += (now_us() - ti0);
        }

        uint32_t n = w->p1_len[a];
        uint32_t epoch_len = n / GNO_IPC_NUM_CKPTS;
        if (epoch_len < GNO_IPC_TX_BATCH) epoch_len = GNO_IPC_TX_BATCH;
        uint32_t next_ckpt = epoch_len;
        uint32_t ckpts_done = 0;

        for (uint32_t base = 0, tx = 0; base < n; base += GNO_IPC_TX_BATCH, tx++) {
            uint32_t end = base + GNO_IPC_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                const V48Op *op = &w->p1_ops[a][i];
                uint32_t pg = op->raw_key >> 9;
                uint32_t off = op->raw_key & 511u;
                if (op->op == GNO_IPC_OP_WRITE) {
                    if (!(w->page_perms[pg] & GNO_IPC_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_IPC_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_IPC_PAGE_BYTES);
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
            if (ckpts_done < GNO_IPC_NUM_CKPTS && (end >= next_ckpt || end == n)) {
                double tc0 = now_us();
                for (uint32_t p = 0; p < GNO_IPC_NUM_PAGES; p++) {
                    if (asid_dirty_pg[a][p] || (a >= GNO_IPC_GEN1_END && asid_owned[a][p])) {
                        if (!ckpt_img[a][p]) {
                            ckpt_img[a][p] = (uint64_t *)malloc(GNO_IPC_PAGE_BYTES);
                        }
                        memcpy(ckpt_img[a][p], asid_pages[a][p], GNO_IPC_PAGE_BYTES);
                        written_b += GNO_IPC_PAGE_BYTES;
                    }
                }
                t_ckpt += (now_us() - tc0);
                ckpts_done++;
                next_ckpt += epoch_len;
            }
        }
    }

    /* Hard-crash recovery to Checkpoint 8 */
    double tr0 = now_us();
    uint64_t rec_xor = 0;
    for (uint32_t a = 1; a < GNO_IPC_NUM_ASIDS; a++) {
        uint32_t parent = (a >= GNO_IPC_GEN1_END) ? (1u + (a - GNO_IPC_GEN1_END) / 2u) : a;
        for (uint32_t p = 0; p < GNO_IPC_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) retained_b += GNO_IPC_PAGE_BYTES;
            const uint64_t *src = ckpt_img[a][p] ? ckpt_img[a][p] : gen1_fork_pages[parent][p];
            /* Verify sample keys matching all modes */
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
    for (uint32_t a = 1; a < GNO_IPC_NUM_ASIDS; a++) {
        for (uint32_t p = 0; p < GNO_IPC_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) free(ckpt_img[a][p]);
        }
    }
    for (uint32_t c = GNO_IPC_GEN1_END; c < GNO_IPC_NUM_ASIDS; c++) free(pipe_buf[c]);
    for (uint32_t a = 1; a < GNO_IPC_GEN1_END; a++) free(caps[a]);

    double elapsed = now_us() - t0;
    memset(res, 0, sizeof(*res));
    res->mode = GNO_IPC_MODE_POSIX_PIPE;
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
 * Sparse L1 Table + Adaptive Compaction + Zero-Copy / Copy IPC (Modes 1 & 2)
 * ============================================================================ */
typedef struct {
    uint32_t *keys;        /* 0 = empty, else raw_key + 1 */
    uint64_t *vals;
    uint32_t *dirty_slots;
    uint32_t *epoch_slots;
    uint8_t  *in_epoch;
    uint32_t  cap;
    uint32_t  mask;
    uint32_t  count;
    uint32_t  epoch_cnt;
    uint32_t  hfn;
    uint64_t  rehashes;
    uint64_t  page_dirty_bm[GNO_IPC_NUM_PAGES / 64u]; /* 1024-bit page dirty bitmask */
} SparseL1;

static void l1_init(SparseL1 *t, uint32_t bits, uint32_t hfn) {
    if (bits < 6u) bits = 6u;
    if (bits > 20u) bits = 20u;
    t->cap = 1u << bits;
    t->mask = t->cap - 1u;
    t->count = 0;
    t->epoch_cnt = 0;
    t->hfn = hfn;
    t->rehashes = 0;
    t->keys = (uint32_t *)calloc(t->cap, sizeof(uint32_t));
    t->vals = (uint64_t *)malloc(t->cap * sizeof(uint64_t));
    t->dirty_slots = (uint32_t *)malloc(t->cap * sizeof(uint32_t));
    t->epoch_slots = (uint32_t *)malloc(t->cap * sizeof(uint32_t));
    t->in_epoch = (uint8_t *)calloc(t->cap, sizeof(uint8_t));
    memset(t->page_dirty_bm, 0, sizeof(t->page_dirty_bm));
}

static void l1_free(SparseL1 *t) {
    free(t->keys);
    free(t->vals);
    free(t->dirty_slots);
    free(t->epoch_slots);
    free(t->in_epoch);
}

static void l1_rehash(SparseL1 *t) {
    uint32_t new_cap = t->cap << 1;
    uint32_t new_mask = new_cap - 1u;
    uint32_t *nk = (uint32_t *)calloc(new_cap, sizeof(uint32_t));
    uint64_t *nv = (uint64_t *)malloc(new_cap * sizeof(uint64_t));
    uint32_t *nd = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
    uint32_t *ne = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
    uint8_t  *ni = (uint8_t *)calloc(new_cap, sizeof(uint8_t));
    uint32_t nc = 0, nec = 0;

    for (uint32_t i = 0; i < t->count; i++) {
        uint32_t os = t->dirty_slots[i];
        uint32_t kp1 = t->keys[os];
        uint64_t v = t->vals[os];
        uint32_t slot = hash_key_v48(kp1 - 1u, new_mask, t->hfn);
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

static inline int l1_lookup(const SparseL1 *t, uint32_t rk, uint64_t *out_val) {
    uint32_t pg = rk >> 9;
    if (!(t->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) return 0;
    uint32_t kp1 = rk + 1u;
    uint32_t slot = hash_key_v48(rk, t->mask, t->hfn);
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

static inline void l1_put(SparseL1 *t, uint32_t rk, uint64_t val, int *existed, uint64_t *old_val) {
    if ((t->count + 1u) * 10u >= t->cap * 7u) l1_rehash(t);
    uint32_t kp1 = rk + 1u;
    uint32_t slot = hash_key_v48(rk, t->mask, t->hfn);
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
            uint32_t pg = rk >> 9;
            t->page_dirty_bm[pg >> 6] |= (1ULL << (pg & 63u));
            *existed = 0;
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

/* Segmented lock-free IPC ring (supports both 16B zero-copy descriptors and 512B copy payloads) */
typedef struct IpcRingSeg {
    GnoIpcDesc        *descs;
    uint64_t          *payloads; /* NULL in zero-copy mode */
    uint32_t           count;
    struct IpcRingSeg *next;
} IpcRingSeg;

typedef struct {
    IpcRingSeg *head;
    IpcRingSeg *tail;
    uint32_t    seg_cap;
    uint32_t    total_msgs;
    int         copy_payload;
} IpcRing;

static void ipc_ring_init(IpcRing *r, uint32_t ring_bits, int copy_payload) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    r->total_msgs = 0;
    r->copy_payload = copy_payload;
    IpcRingSeg *s = (IpcRingSeg *)calloc(1, sizeof(IpcRingSeg));
    s->descs = (GnoIpcDesc *)malloc(r->seg_cap * sizeof(GnoIpcDesc));
    s->payloads = copy_payload ? (uint64_t *)malloc(r->seg_cap * GNO_IPC_SLICE_WORDS * sizeof(uint64_t)) : NULL;
    r->head = r->tail = s;
}

static inline void ipc_ring_push(IpcRing *r, const GnoIpcDesc *d, const uint64_t *payload_opt) {
    if (r->tail->count >= r->seg_cap) {
        IpcRingSeg *ns = (IpcRingSeg *)calloc(1, sizeof(IpcRingSeg));
        ns->descs = (GnoIpcDesc *)malloc(r->seg_cap * sizeof(GnoIpcDesc));
        ns->payloads = r->copy_payload ? (uint64_t *)malloc(r->seg_cap * GNO_IPC_SLICE_WORDS * sizeof(uint64_t)) : NULL;
        r->tail->next = ns;
        r->tail = ns;
    }
    uint32_t idx = r->tail->count++;
    r->tail->descs[idx] = *d;
    if (r->copy_payload && payload_opt) {
        memcpy(&r->tail->payloads[idx * GNO_IPC_SLICE_WORDS], payload_opt, GNO_IPC_SLICE_WORDS * sizeof(uint64_t));
    }
    r->total_msgs++;
}

static void ipc_ring_free(IpcRing *r) {
    IpcRingSeg *s = r->head;
    while (s) {
        IpcRingSeg *nx = s->next;
        free(s->descs);
        free(s->payloads);
        free(s);
        s = nx;
    }
}

typedef struct {
    uint32_t raw_key;
    uint64_t val;
} CkptRec;

typedef struct {
    CkptRec *recs;
    uint32_t len;
} CkptSeg;

typedef struct {
    CkptSeg  segs[GNO_IPC_NUM_CKPTS + 1u];
    uint32_t num_segs;
    uint32_t total_recs;
    uint64_t compactions;
    uint64_t written_bytes;
} CkptChain;

static void ckpt_chain_free(CkptChain *c) {
    for (uint32_t i = 0; i < c->num_segs; i++) free(c->segs[i].recs);
    c->num_segs = 0;
    c->total_recs = 0;
}

static void ckpt_emit(CkptChain *c, SparseL1 *l1, uint32_t rho_thresh_pct) {
    uint32_t k_unique = l1->count;
    uint32_t k_epoch = l1->epoch_cnt;
    uint32_t prosp = c->total_recs + k_epoch;
    uint32_t rho_pct = (k_unique > 0u) ? (uint32_t)(((uint64_t)prosp * 100ULL) / (uint64_t)k_unique) : 100u;
    int do_compact = (c->total_recs > 0u && rho_pct >= rho_thresh_pct);

    if (do_compact) {
        for (uint32_t i = 0; i < c->num_segs; i++) free(c->segs[i].recs);
        c->num_segs = 0;
        c->total_recs = 0;
        CkptRec *buf = (CkptRec *)malloc((k_unique ? k_unique : 1u) * sizeof(CkptRec));
        for (uint32_t i = 0; i < k_unique; i++) {
            uint32_t s = l1->dirty_slots[i];
            buf[i].raw_key = l1->keys[s] - 1u;
            buf[i].val = l1->vals[s];
        }
        c->segs[0].recs = buf;
        c->segs[0].len = k_unique;
        c->num_segs = 1u;
        c->total_recs = k_unique;
        c->compactions++;
        c->written_bytes += (uint64_t)k_unique * 16ULL;
    } else {
        CkptRec *buf = (CkptRec *)malloc((k_epoch ? k_epoch : 1u) * sizeof(CkptRec));
        for (uint32_t i = 0; i < k_epoch; i++) {
            uint32_t s = l1->epoch_slots[i];
            buf[i].raw_key = l1->keys[s] - 1u;
            buf[i].val = l1->vals[s];
        }
        c->segs[c->num_segs].recs = buf;
        c->segs[c->num_segs].len = k_epoch;
        c->num_segs++;
        c->total_recs += k_epoch;
        c->written_bytes += (uint64_t)k_epoch * 16ULL;
    }
    for (uint32_t i = 0; i < k_epoch; i++) l1->in_epoch[l1->epoch_slots[i]] = 0u;
    l1->epoch_cnt = 0;
}

typedef struct {
    const V48Workload *w;
    GnoIpcConfig       cfg;
    uint32_t           mode;
    SparseL1           gen1_fork_l1[GNO_IPC_GEN1_END];
    GnoCapEntry       *caps[GNO_IPC_GEN1_END];
    uint32_t           cap_cnt[GNO_IPC_GEN1_END];
    IpcRing            rings[GNO_IPC_NUM_ASIDS];
    CkptChain          chains[GNO_IPC_NUM_ASIDS];

    /* Lock-free Fork-Tree DAG Ready Queue */
    uint32_t           dag_q[32]; /* high bit 0x100 = phase 0, else phase 1 */
    _Atomic uint32_t   dag_ready[32];
    _Atomic uint32_t   dag_head;
    _Atomic uint32_t   dag_tail;
    _Atomic uint32_t   dag_done;
    _Atomic uint64_t   p0_dirty_sum;
    _Atomic uint32_t   p0_done_cnt;

    /* Per-ASID output accumulators (zero contention) */
    uint64_t asid_read_xor[GNO_IPC_NUM_ASIDS];
    uint64_t asid_ipc_xor[GNO_IPC_NUM_ASIDS];
    uint64_t asid_faults[GNO_IPC_NUM_ASIDS];
    uint64_t asid_cap_faults[GNO_IPC_NUM_ASIDS];
    uint64_t asid_comm_w[GNO_IPC_NUM_ASIDS];
    uint64_t asid_abort_w[GNO_IPC_NUM_ASIDS];
    uint64_t asid_ipc_comm[GNO_IPC_NUM_ASIDS];
    uint64_t asid_ipc_abort[GNO_IPC_NUM_ASIDS];
    uint64_t asid_ipc_copied[GNO_IPC_NUM_ASIDS];
    uint64_t asid_exec_rehashes[GNO_IPC_NUM_ASIDS];
    double   asid_ipc_us[GNO_IPC_NUM_ASIDS];
    double   asid_ckpt_us[GNO_IPC_NUM_ASIDS];
} V48Shared;

static inline uint32_t predict_bits(const V48Shared *sh, uint32_t asid) {
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return sh->cfg.table_bits;
    double avg_dirty = (double)atomic_load_explicit(&sh->p0_dirty_sum, memory_order_relaxed) / (double)done;
    double ratio = (double)sh->w->p1_len[asid] / (double)(sh->w->p0_len[1] ? sh->w->p0_len[1] : 1u);
    double damp = (double)sh->cfg.damping_exp / 100.0;
    double pred = avg_dirty * pow(ratio > 0.1 ? ratio : 0.1, damp) * ((double)sh->cfg.headroom_pct / 100.0);
    uint32_t need = (uint32_t)(pred / 0.65) + 64u;
    uint32_t b = 6u;
    while ((1u << b) < need && b < 18u) b++;
    return b;
}

static inline void dag_enqueue(V48Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

static inline uint64_t read_word_asid(const V48Workload *w, const SparseL1 *l1, const SparseL1 *parent_l1, uint32_t rk) {
    uint64_t v = 0;
    if (l1 && l1_lookup(l1, rk, &v)) return v;
    if (parent_l1 && l1_lookup(parent_l1, rk, &v)) return v;
    return w->root_pages[rk >> 9][rk & 511u];
}

typedef struct {
    uint32_t raw_key;
    int      existed;
    uint64_t old_val;
} SparseUndo;

static void exec_phase0(V48Shared *sh, uint32_t a) {
    const V48Workload *w = sh->w;
    SparseL1 *l1 = &sh->gen1_fork_l1[a];
    l1_init(l1, sh->cfg.table_bits, sh->cfg.hash_fn);

    uint32_t n = w->p0_len[a];
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t msg_seq = 0;

    SparseUndo undo[GNO_IPC_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0;
    uint64_t ipc_comm = 0, ipc_abort = 0, ipc_copied = 0;
    double t_ipc = 0.0;
    int copy_mode = (sh->mode == GNO_IPC_MODE_V47_COPY);

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_IPC_TX_BATCH, tx++) {
        uint32_t end = base + GNO_IPC_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        for (uint32_t i = base; i < end; i++) {
            const V48Op *op = &w->p0_ops[a][i];
            uint32_t pg = op->raw_key >> 9;
            if (op->op == GNO_IPC_OP_WRITE) {
                if (!(w->page_perms[pg] & GNO_IPC_PERM_W)) {
                    faults++;
                } else {
                    int ex = 0;
                    uint64_t ov = 0;
                    l1_put(l1, op->raw_key, op->val, &ex, &ov);
                    undo[ulen].raw_key = op->raw_key;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = read_word_asid(w, l1, NULL, op->raw_key);
                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
            }
        }
        if ((tx % 10u) == 3u) {
            /* Rollback L1 writes + O(1) transactional IPC outbox discard */
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                int ex_dummy = 0; uint64_t ov_dummy = 0;
                if (undo[u].existed) {
                    l1_put(l1, rk, undo[u].old_val, &ex_dummy, &ov_dummy);
                } else {
                    l1_put(l1, rk, w->root_pages[rk >> 9][rk & 511u], &ex_dummy, &ov_dummy);
                }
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
                uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_CAP_PERM_CONSUME : (GNO_CAP_PERM_R | GNO_CAP_PERM_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a;
                sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_IPC_SLICE_WORDS;
                sh->caps[a][cid].perms = perms;
                sh->caps[a][cid].gen_tag = gtag;
                sh->caps[a][cid].revoked = 0u;

                GnoIpcDesc d;
                d.cap_id = cid;
                d.sender_asid = a;
                d.base_key = bk;
                d.slice_words = GNO_IPC_SLICE_WORDS;
                d.gen_tag = gtag;

                /* Stage 16B descriptor into ring (payload copied at fork fence in copy_mode) */
                ipc_ring_push(&sh->rings[dst], &d, NULL);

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

    if (copy_mode) {
        double ti0 = now_us();
        for (uint32_t ci = 0; ci < 2u; ci++) {
            uint32_t dst = (ci == 0u) ? c0 : c1;
            for (IpcRingSeg *seg = sh->rings[dst].head; seg; seg = seg->next) {
                for (uint32_t m = 0; m < seg->count; m++) {
                    uint32_t bk = seg->descs[m].base_key;
                    uint32_t pg = bk >> 9;
                    uint32_t off = bk & 511u;
                    uint64_t *dst_p = &seg->payloads[m * GNO_IPC_SLICE_WORDS];
                    if (!(l1->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                        memcpy(dst_p, &w->root_pages[pg][off], GNO_IPC_SLICE_WORDS * sizeof(uint64_t));
                    } else {
                        for (uint32_t j = 0; j < GNO_IPC_SLICE_WORDS; j++) {
                            dst_p[j] = read_word_asid(w, l1, NULL, bk + j);
                        }
                    }
                    ipc_copied += GNO_IPC_SLICE_WORDS * sizeof(uint64_t);
                }
            }
        }
        t_ipc += (now_us() - ti0);
    }

    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_ipc_comm[a] += ipc_comm;
    sh->asid_ipc_abort[a] += ipc_abort;
    sh->asid_ipc_copied[a] += ipc_copied;
    sh->asid_exec_rehashes[a] += l1->rehashes;
    sh->asid_ipc_us[a] += t_ipc;

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, l1->count, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    /* Immediately unlock Phase-1 for self and both Gen-2 children (zero global barrier) */
    dag_enqueue(sh, a);
    dag_enqueue(sh, c0);
    dag_enqueue(sh, c1);
}

static void exec_phase1(V48Shared *sh, uint32_t a) {
    const V48Workload *w = sh->w;
    uint32_t parent = (a >= GNO_IPC_GEN1_END) ? (1u + (a - GNO_IPC_GEN1_END) / 2u) : 0u;
    const SparseL1 *parent_l1 = (a >= GNO_IPC_GEN1_END) ? &sh->gen1_fork_l1[parent] : &sh->gen1_fork_l1[a];

    double t_ipc = 0.0, t_ckpt = 0.0;
    uint64_t ipc_xor = 0, cap_faults = 0;

    /* Gen-2 children consume cross-ASID IPC ring */
    if (a >= GNO_IPC_GEN1_END) {
        double ti0 = now_us();
        int copy_mode = (sh->mode == GNO_IPC_MODE_V47_COPY);
        for (IpcRingSeg *seg = sh->rings[a].head; seg; seg = seg->next) {
            for (uint32_t m = 0; m < seg->count; m++) {
                const GnoIpcDesc *d = &seg->descs[m];
                const GnoCapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
                if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_CAP_PERM_R)) {
                    cap_faults++;
                    continue;
                }
                uint64_t acc = 0;
                uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
                if (copy_mode) {
                    const uint64_t *pbuf = &seg->payloads[m * GNO_IPC_SLICE_WORDS];
                    for (uint32_t j = 0; j < GNO_IPC_SLICE_WORDS; j++) {
                        acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ pbuf[j];
                    }
                } else {
                    /* Zero-Copy Direct Dereference into sender's immutable fork state! */
                    uint32_t pg = d->base_key >> 9;
                    uint32_t off = d->base_key & 511u;
                    const SparseL1 *sl1 = &sh->gen1_fork_l1[d->sender_asid];
                    if (!(sl1->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                        const uint64_t *rp = &w->root_pages[pg][off];
                        for (uint32_t j = 0; j < GNO_IPC_SLICE_WORDS; j++) {
                            acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ rp[j];
                        }
                    } else {
                        for (uint32_t j = 0; j < GNO_IPC_SLICE_WORDS; j++) {
                            uint64_t v = read_word_asid(w, sl1, NULL, d->base_key + j);
                            acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ v;
                        }
                    }
                }
                ipc_xor ^= acc;
            }
        }
        t_ipc = now_us() - ti0;
    }

    SparseL1 l1;
    uint32_t pbits = predict_bits(sh, a);
    l1_init(&l1, pbits, sh->cfg.hash_fn);

    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_IPC_NUM_CKPTS;
    if (epoch_len < GNO_IPC_TX_BATCH) epoch_len = GNO_IPC_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;

    SparseUndo undo[GNO_IPC_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_IPC_TX_BATCH, tx++) {
        uint32_t end = base + GNO_IPC_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        for (uint32_t i = base; i < end; i++) {
            const V48Op *op = &w->p1_ops[a][i];
            uint32_t pg = op->raw_key >> 9;
            if (op->op == GNO_IPC_OP_WRITE) {
                if (!(w->page_perms[pg] & GNO_IPC_PERM_W)) {
                    faults++;
                } else {
                    int ex = 0;
                    uint64_t ov = 0;
                    l1_put(&l1, op->raw_key, op->val, &ex, &ov);
                    undo[ulen].raw_key = op->raw_key;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = read_word_asid(w, &l1, parent_l1, op->raw_key);
                read_xor ^= mix64(((uint64_t)a << 32) | op->raw_key) ^ v;
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                int ex_dummy = 0; uint64_t ov_dummy = 0;
                if (undo[u].existed) {
                    l1_put(&l1, rk, undo[u].old_val, &ex_dummy, &ov_dummy);
                } else {
                    uint64_t pv = read_word_asid(w, NULL, parent_l1, rk);
                    l1_put(&l1, rk, pv, &ex_dummy, &ov_dummy);
                }
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_IPC_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            ckpt_emit(&sh->chains[a], &l1, sh->cfg.rho_thresh_pct);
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
    sh->asid_ipc_us[a] += t_ipc;
    sh->asid_ckpt_us[a] += t_ckpt;

    l1_free(&l1);
}

static void *v48_worker_fn(void *arg) {
    V48Shared *sh = (V48Shared *)arg;
    const uint32_t total_tasks = 20u; /* 5 Phase-0 + 15 Phase-1 */
    while (1) {
        if (atomic_load_explicit(&sh->dag_done, memory_order_acquire) >= total_tasks) break;
        uint32_t head = atomic_load_explicit(&sh->dag_head, memory_order_acquire);
        uint32_t tail = atomic_load_explicit(&sh->dag_tail, memory_order_acquire);
        if (head >= tail) {
            struct timespec ts = {0, 200};
            nanosleep(&ts, NULL);
            continue;
        }
        if (atomic_compare_exchange_weak_explicit(&sh->dag_head, &head, head + 1u,
                                                  memory_order_acq_rel, memory_order_relaxed)) {
            while (!atomic_load_explicit(&sh->dag_ready[head], memory_order_acquire)) {
                /* spin until publisher finishes writing dag_q[head] */
            }
            uint32_t task = sh->dag_q[head];
            if (task & 0x100u) {
                exec_phase0(sh, task & 0xFFu);
            } else {
                exec_phase1(sh, task);
            }
            atomic_fetch_add_explicit(&sh->dag_done, 1u, memory_order_release);
        }
    }
    return NULL;
}

static void run_v48_dag(const V48Workload *w, const GnoIpcConfig *cfg, uint32_t mode,
                        uint32_t workers, GnoIpcBenchResult *res) {
    double t0 = now_us();
    V48Shared *sh = (V48Shared *)calloc(1, sizeof(V48Shared));
    sh->w = w;
    sh->cfg = *cfg;
    sh->mode = mode;

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_IPC_TX_BATCH - 1u) / GNO_IPC_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    for (uint32_t a = 1; a < GNO_IPC_GEN1_END; a++) {
        sh->caps[a] = (GnoCapEntry *)malloc(max_caps * sizeof(GnoCapEntry));
    }
    int copy_mode = (mode == GNO_IPC_MODE_V47_COPY);
    for (uint32_t c = GNO_IPC_GEN1_END; c < GNO_IPC_NUM_ASIDS; c++) {
        ipc_ring_init(&sh->rings[c], cfg->ipc_ring_bits, copy_mode);
    }

    for (uint32_t a = 1; a < GNO_IPC_GEN1_END; a++) {
        dag_enqueue(sh, 0x100u | a);
    }

    if (workers < 1u) workers = 1u;
    if (workers > GNO_IPC_MAX_WORKERS) workers = GNO_IPC_MAX_WORKERS;
    pthread_t th[GNO_IPC_MAX_WORKERS];
    for (uint32_t t = 1; t < workers; t++) pthread_create(&th[t], NULL, v48_worker_fn, sh);
    v48_worker_fn(sh);
    for (uint32_t t = 1; t < workers; t++) pthread_join(th[t], NULL);

    /* Hard-crash recovery strictly to Checkpoint 8 with Zero-Rehash pre-sizing */
    double tr0 = now_us();
    uint64_t rec_xor = 0, rec_rehashes = 0, retained_b = 0, written_b = 0, compactions = 0;
    SparseL1 rec_l1[GNO_IPC_NUM_ASIDS];
    memset(rec_l1, 0, sizeof(rec_l1));

    for (uint32_t a = 1; a < GNO_IPC_NUM_ASIDS; a++) {
        CkptChain *ch = &sh->chains[a];
        retained_b += (uint64_t)ch->total_recs * 16ULL;
        written_b += ch->written_bytes;
        compactions += ch->compactions;

        uint32_t need = (uint32_t)((double)(ch->total_recs + 16u) / 0.60) + 64u;
        uint32_t rbits = 6u;
        while ((1u << rbits) < need && rbits < 19u) rbits++;
        l1_init(&rec_l1[a], rbits, cfg->hash_fn);
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                int ex = 0; uint64_t ov = 0;
                l1_put(&rec_l1[a], recs[i].raw_key, recs[i].val, &ex, &ov);
            }
        }
        rec_rehashes += rec_l1[a].rehashes;

        uint32_t parent = (a >= GNO_IPC_GEN1_END) ? (1u + (a - GNO_IPC_GEN1_END) / 2u) : 0u;
        const SparseL1 *p_fork = (a >= GNO_IPC_GEN1_END) ? &sh->gen1_fork_l1[parent] : &sh->gen1_fork_l1[a];
        for (uint32_t p = 0; p < GNO_IPC_NUM_PAGES; p++) {
            for (uint32_t s = 0; s < 4u; s++) {
                uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                uint32_t rk = (p << 9) | off;
                uint64_t v = 0;
                if (l1_lookup(&rec_l1[a], rk, &v)) {
                    /* hit in Checkpoint 8 */
                } else if (l1_lookup(p_fork, rk, &v)) {
                    /* hit in Gen-1 fork state */
                } else {
                    v = w->root_pages[p][off];
                }
                rec_xor ^= mix64(((uint64_t)a << 32) | rk) ^ v;
            }
        }
    }
    double t_rec = now_us() - tr0;

    uint64_t read_xor = 0, ipc_xor = 0, faults = 0, cap_faults = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, ipc_copied = 0, exec_rh = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;
    for (uint32_t a = 1; a < GNO_IPC_NUM_ASIDS; a++) {
        read_xor ^= sh->asid_read_xor[a];
        ipc_xor ^= sh->asid_ipc_xor[a];
        faults += sh->asid_faults[a];
        cap_faults += sh->asid_cap_faults[a];
        comm_w += sh->asid_comm_w[a];
        abort_w += sh->asid_abort_w[a];
        ipc_comm += sh->asid_ipc_comm[a];
        ipc_abort += sh->asid_ipc_abort[a];
        ipc_copied += sh->asid_ipc_copied[a];
        exec_rh += sh->asid_exec_rehashes[a];
        t_ipc += sh->asid_ipc_us[a];
        t_ckpt += sh->asid_ckpt_us[a];
        l1_free(&rec_l1[a]);
        ckpt_chain_free(&sh->chains[a]);
    }
    for (uint32_t a = 1; a < GNO_IPC_GEN1_END; a++) {
        l1_free(&sh->gen1_fork_l1[a]);
        free(sh->caps[a]);
    }
    for (uint32_t c = GNO_IPC_GEN1_END; c < GNO_IPC_NUM_ASIDS; c++) ipc_ring_free(&sh->rings[c]);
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
    res->ipc_payload_copied_bytes = ipc_copied;
    res->ipc_msgs_committed = ipc_comm;
    res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_faults;
    res->compactions = compactions;
    res->fault_cnt = faults;
    res->committed_writes = comm_w;
    res->aborted_writes = abort_w;
    res->exec_rehashes = exec_rh;
    res->recovery_rehashes = rec_rehashes;
}

int gno_v48_run_ipc_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                          uint32_t seed, const GnoIpcConfig *cfg, GnoIpcBenchResult *out) {
    V48Workload w;
    build_workload_v48(&w, n_ops, regime, seed);
    if (mode == GNO_IPC_MODE_POSIX_PIPE) {
        run_posix_pipe_criu(&w, out);
    } else {
        run_v48_dag(&w, cfg, mode, workers, out);
    }
    free_workload_v48(&w);
    return 0;
}
'''


class _GnoIpcConfigC(ctypes.Structure):
    _fields_ = [
        ("table_bits", ctypes.c_uint32),
        ("rho_thresh_pct", ctypes.c_uint32),
        ("headroom_pct", ctypes.c_uint32),
        ("damping_exp", ctypes.c_uint32),
        ("hash_fn", ctypes.c_uint32),
        ("tlb_bits", ctypes.c_uint32),
        ("ipc_ring_bits", ctypes.c_uint32),
    ]


class _GnoIpcBenchResultC(ctypes.Structure):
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
        ("snapshot_checksum_64", ctypes.c_uint64),
        ("retained_bytes", ctypes.c_uint64),
        ("written_bytes", ctypes.c_uint64),
        ("ipc_payload_copied_bytes", ctypes.c_uint64),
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


_LIB_CACHE = None
_BUILD_DIR = None


def _load_v48_lib() -> ctypes.CDLL:
    global _LIB_CACHE, _BUILD_DIR
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    if _BUILD_DIR is None:
        _BUILD_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    key = hashlib.sha256(_V48_C_SOURCE.encode("utf-8")).hexdigest()[:12]
    so_path = os.path.join(_BUILD_DIR.name, f"libgno_v48_{key}.so")
    if not os.path.exists(so_path):
        c_path = os.path.join(_BUILD_DIR.name, f"gno_v48_{key}.c")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(_V48_C_SOURCE)
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_path, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v48_run_ipc_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoIpcConfigC), ctypes.POINTER(_GnoIpcBenchResultC),
    ]
    lib.gno_v48_run_ipc_bench.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


# =============================================================================
# Independent Pure-Python Scalar Reference Oracle (`eval_ipc_python_oracle`)
# =============================================================================
_M64 = 0xFFFFFFFFFFFFFFFF


def _py_xorshift64(x: int) -> int:
    x = (x ^ ((x << 13) & _M64)) & _M64
    x = (x ^ (x >> 7)) & _M64
    x = (x ^ ((x << 17) & _M64)) & _M64
    return x


def _py_mix64(z: int) -> int:
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return (z ^ (z >> 31)) & _M64


def eval_ipc_python_oracle(n_ops: int = 46_080, regime: int = 2, seed: int = 1801) -> Dict[str, Any]:
    """Independent pure-Python scalar oracle for exact 64-bit verification of v4.8 IPC + Ckpt."""
    if n_ops < 960:
        n_ops = 960
    n_ops = (n_ops // 960) * 960

    rng = ((seed * 0x9E3779B97F4A7C15) & _M64) ^ ((regime << 32) & _M64) ^ 0xA5A5A5A5
    page_perms = [((1 | 2 | 8) if (p & 31) != 31 else (1 | 8)) for p in range(1024)]

    def root_val(rk: int) -> int:
        p = rk >> 9
        j = rk & 511
        return _py_mix64(((p << 16) | j) ^ seed)

    p0_total = n_ops // 3
    p1_total = n_ops - p0_total
    p0_per = p0_total // 5
    p1_per = p1_total // 15

    p0_ops = {}
    for a in range(1, 6):
        arr = []
        for i in range(p0_per):
            rng = _py_xorshift64(rng)
            r = rng
            if regime == 1:
                pg = r % 1024
                off = (r >> 16) % 512
            elif regime == 2:
                base_pg = (a * 16) % (1024 - 32)
                pg = base_pg + (r % 12)
                off = (r >> 16) % 64
            else:
                span = 512 if (a & 1) else 24
                base_pg = (a * 37) % (1024 - span)
                pg = base_pg + (r % span)
                off = (r >> 16) % (512 if (a & 1) else 96)
            op = 0 if ((r >> 32) % 100) < 55 else 1
            rk = (pg << 9) | off
            val = _py_mix64(r ^ (a << 40) ^ i)
            arr.append((op, rk, val))
        p0_ops[a] = arr

    p1_ops = {}
    for a in range(1, 16):
        arr = []
        for i in range(p1_per):
            rng = _py_xorshift64(rng)
            r = rng
            if regime == 1:
                pg = r % 1024
                off = (r >> 16) % 512
            elif regime == 2:
                base_pg = (a * 19) % (1024 - 32)
                pg = base_pg + (r % 8)
                off = (r >> 16) % 64
            else:
                span = 400 if (a & 1) else 16
                base_pg = (a * 29) % (1024 - span)
                pg = base_pg + (r % span)
                off = (r >> 16) % (512 if (a & 1) else 80)
            op = 0 if ((r >> 32) % 100) < 55 else 1
            rk = (pg << 9) | off
            val = _py_mix64(r ^ (a << 40) ^ (i + 0x10000))
            arr.append((op, rk, val))
        p1_ops[a] = arr

    gen1_state = {a: {} for a in range(1, 6)}
    caps = {a: [] for a in range(1, 6)}
    rings = {c: [] for c in range(6, 16)}

    read_xor = 0
    ipc_xor = 0
    fault_cnt = 0
    cap_fault_cnt = 0
    comm_w = 0
    abort_w = 0
    ipc_comm = 0
    ipc_abort = 0

    for a in range(1, 6):
        arr = p0_ops[a]
        st = gen1_state[a]
        c0 = 6 + 2 * (a - 1)
        c1 = c0 + 1
        msg_seq = 0
        for tx, base in enumerate(range(0, len(arr), 64)):
            batch = arr[base : base + 64]
            undo = []
            for op, rk, val in batch:
                if op == 0:
                    if not (page_perms[rk >> 9] & 2):
                        fault_cnt += 1
                    else:
                        if rk in st:
                            undo.append((rk, True, st[rk]))
                        else:
                            undo.append((rk, False, 0))
                        st[rk] = val
                else:
                    v = st.get(rk, root_val(rk))
                    read_xor ^= _py_mix64((a << 32) | rk) ^ v
            if (tx % 10) == 3:
                for rk, ex, ov in reversed(undo):
                    if ex:
                        st[rk] = ov
                    else:
                        st.pop(rk, None)
                abort_w += len(undo)
                ipc_abort += 4
            else:
                comm_w += len(undo)
                for m in range(4):
                    dst = c1 if (m & 1) else c0
                    rk0 = batch[(m * 13) % len(batch)][1]
                    bk = ((rk0 >> 9) << 9) | ((rk0 & 511) & ~63)
                    cid = len(caps[a])
                    perms = 4 if (msg_seq % 16) == 11 else (1 | 4)
                    gtag = (cid & 0xFF) + 1
                    cap = {"perms": perms, "gen_tag": gtag, "revoked": False}
                    caps[a].append(cap)
                    rings[dst].append((cid, a, bk, gtag))
                    if (msg_seq % 16) == 5:
                        cap["revoked"] = True
                        cap["gen_tag"] += 1
                    ipc_comm += 1
                    msg_seq += 1

    rec_xor = 0
    for a in range(1, 16):
        parent = (1 + (a - 6) // 2) if a >= 6 else a
        p_st = gen1_state[parent]
        if a >= 6:
            for cid, sa, bk, gtag in rings[a]:
                ce = caps[sa][cid]
                if ce["revoked"] or ce["gen_tag"] != gtag or not (ce["perms"] & 1):
                    cap_fault_cnt += 1
                else:
                    acc = 0
                    key_hi = (a << 48) | (cid << 32)
                    for j in range(64):
                        v = gen1_state[sa].get(bk + j, root_val(bk + j))
                        acc ^= _py_mix64(key_hi | (bk + j)) ^ v
                    ipc_xor ^= acc

        st = {}
        arr = p1_ops[a]
        n = len(arr)
        epoch_len = max(64, n // 8)
        next_ckpt = epoch_len
        ckpts_done = 0
        ckpt8 = {}
        for tx, base in enumerate(range(0, n, 64)):
            batch = arr[base : base + 64]
            end = base + len(batch)
            undo = []
            for op, rk, val in batch:
                if op == 0:
                    if not (page_perms[rk >> 9] & 2):
                        fault_cnt += 1
                    else:
                        if rk in st:
                            undo.append((rk, True, st[rk]))
                        else:
                            undo.append((rk, False, 0))
                        st[rk] = val
                else:
                    v = st.get(rk, p_st.get(rk, root_val(rk)))
                    read_xor ^= _py_mix64((a << 32) | rk) ^ v
            if (tx % 10) == 3:
                for rk, ex, ov in reversed(undo):
                    if ex:
                        st[rk] = ov
                    else:
                        st.pop(rk, None)
                abort_w += len(undo)
            else:
                comm_w += len(undo)
            if ckpts_done < 8 and (end >= next_ckpt or end == n):
                ckpt8 = dict(st)
                ckpts_done += 1
                next_ckpt += epoch_len

        for p in range(1024):
            for s in range(4):
                off = (p * 37 + s * 113 + a * 17) & 511
                rk = (p << 9) | off
                if rk in ckpt8:
                    v = ckpt8[rk]
                elif rk in p_st:
                    v = p_st[rk]
                else:
                    v = root_val(rk)
                rec_xor ^= _py_mix64((a << 32) | rk) ^ v

    return {
        "n_ops": n_ops,
        "read_xor_64": read_xor & _M64,
        "ipc_xor_64": ipc_xor & _M64,
        "recovered_xor_64": rec_xor & _M64,
        "fault_cnt": fault_cnt,
        "cap_fault_cnt": cap_fault_cnt,
        "committed_writes": comm_w,
        "aborted_writes": abort_w,
        "ipc_msgs_committed": ipc_comm,
        "ipc_msgs_aborted": ipc_abort,
    }


_MODE_MAP = {
    "posix_pipe_criu": 0,
    "v47_copy_ipc_mp": 1,
    "gno_v48_zerocopy_mp": 2,
}


class GnoV48NativeKernel(_BaseKernel):
    """v4.8 Kernel exposing zero-copy capability IPC + adaptive compaction benchmarks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v48_lib = _load_v48_lib()

    def run_ipc_bench(
        self,
        mode: str = "gno_v48_zerocopy_mp",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 2,
        seed: int = 1801,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoIpcConfigC(
            table_bits=int(c.get("table_bits", 11)),
            rho_thresh_pct=int(c.get("rho_thresh_pct", 150)),
            headroom_pct=int(c.get("headroom_pct", 120)),
            damping_exp=int(c.get("damping_exp", 85)),
            hash_fn=int(c.get("hash_fn", 0)),
            tlb_bits=int(c.get("tlb_bits", 4)),
            ipc_ring_bits=int(c.get("ipc_ring_bits", 8)),
        )
        out = _GnoIpcBenchResultC()
        self._v48_lib.gno_v48_run_ipc_bench(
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


_V48_CUDA_SOURCE = r'''// GPU-Native OS v4.8: SM70+ Zero-Copy Capability IPC & Adaptive Compaction Megakernel
// NOTE: Compiled & validated on physical SM70+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles advance over v4.7:
//   - Replaces host-mediated / double-copy IPC with 16-byte capability-gated descriptors
//     in device-side lock-free rings (`GnoCudaIpcDesc`).
//   - Receiver warps validate `(cap.gen_tag == desc.gen_tag && !cap.revoked && (cap.perms & CAP_R))`
//     in O(1), then dereference the sender's immutable fork-point HBM slice directly via `__ldg`
//     with zero `cudaMemcpy` or payload copies.

#include <stdint.h>

struct GnoCudaIpcDesc {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
};

struct GnoCudaCapEntry {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
};

struct GnoCudaIpcStats {
    uint64_t ipc_xor_64;
    uint32_t cap_fault_cnt;
    uint32_t msgs_consumed;
};

__device__ __forceinline__ uint64_t gno_v48_mix64(uint64_t z) {
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

extern "C" __global__ void gno_v48_zerocopy_ipc_consumer_kernel(
    const GnoCudaIpcDesc*  __restrict__ ring_descs,
    const GnoCudaCapEntry* __restrict__ cap_table,
    const uint64_t*        __restrict__ sender_flat_hbm,
    uint32_t num_msgs,
    uint32_t receiver_asid,
    GnoCudaIpcStats*       __restrict__ stats
) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n_warps = (gridDim.x * blockDim.x) >> 5u;
    const uint32_t full_mask = 0xFFFFFFFFu;

    uint64_t local_xor = 0ULL;
    uint32_t local_faults = 0u;
    uint32_t local_ok = 0u;

    for (uint32_t m = warp_id; m < num_msgs; m += n_warps) {
        GnoCudaIpcDesc d = ring_descs[m];
        GnoCudaCapEntry ce = cap_table[d.cap_id];
        bool valid = (!ce.revoked) && (ce.gen_tag == d.gen_tag) && ((ce.perms & 1u) != 0u);
        if (!valid) {
            if (lane == 0u) local_faults++;
            continue;
        }
        uint64_t key_hi = ((uint64_t)receiver_asid << 48u) | ((uint64_t)d.cap_id << 32u);
        uint64_t acc = 0ULL;
        for (uint32_t j = lane; j < d.slice_words; j += 32u) {
            uint64_t v = __ldg(&sender_flat_hbm[d.base_key + j]);
            acc ^= gno_v48_mix64(key_hi | (uint64_t)(d.base_key + j)) ^ v;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc ^= __shfl_down_sync(full_mask, acc, offset);
        }
        if (lane == 0u) {
            local_xor ^= acc;
            local_ok++;
        }
    }

    if (lane == 0u) {
        atomicXor((unsigned long long*)&stats->ipc_xor_64, (unsigned long long)local_xor);
        atomicAdd(&stats->cap_fault_cnt, local_faults);
        atomicAdd(&stats->msgs_consumed, local_ok);
    }
}
'''


def emit_v48_cuda_megakernel(out_path: str) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_V48_CUDA_SOURCE)
    return hashlib.sha256(_V48_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
