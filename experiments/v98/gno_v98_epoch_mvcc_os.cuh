#ifndef GNO_V98_EPOCH_MVCC_OS_CUH
#define GNO_V98_EPOCH_MVCC_OS_CUH

/*
 * GPU-Native OS v9.8 (`GNO-V98-EPOCH-MVCC-SNAPSHOT-OS`):
 *   Zero-Copy Epoch-Based MVCC (Multi-Version Concurrency Control) Snapshot Isolation
 *   Engine with Epoch-Based Reclamation (EBR) and Fast-Path No-Reader Bypass,
 *   built cleanly on top of v9.2's 16-lane hardware SIMD SwissTable:
 *     1. Pre-Allocated Zero-Malloc MVCC Version Slab (`GnoV98MvccSlab`):
 *        - Fixed-capacity `GnoV98VersionNode` pool + power-of-2 lock-free free-list ring.
 *        - Pre-allocated open-chained Key-Head index (`GnoV98KeyHead`) with compact
 *          `active_heads[]` list for O(active_heads) EBR reclamation.
 *        - Zero heap allocations during execution (`heap_allocs_during_exec == 0`).
 *     2. Fast-Path Bypass (`fastpath_bypass_when_no_readers`):
 *        - When `active_readers == 0` and `used_heads == 0`, writes update the live
 *          v9.2 SIMD SwissTable directly without touching the MVCC slab.
 *     3. Zero-Copy O(1) Point-in-Time Snapshots (`gno_v98_mvcc_snap_begin/end`,
 *        `gno_v98_mvcc_read_at_epoch`):
 *        - Pinning a snapshot is O(1) (`snap_epoch = current_epoch++`), vs O(N) table copy.
 *        - Full TX/Abort/Crash isolation: uncommitted writes carry `tx_tentative = 1`
 *          (invisible to all snapshot readers) and are unlinked & freed on TX_ABORT.
 *     4. Epoch-Based Garbage Collection (`gno_v98_ebr_reclaim`):
 *        - Computes `min_active_epoch` across pinned readers and reclaims all superseded
 *          nodes strictly older than the newest committed node `<= min_active_epoch`.
 *     5. Dual-Target CUDA SM80/SM90 + Host C++17 (`-Wall -Wextra -Werror`).
 */

#include "../v92/gno_v92_simd_swisstable_os.cuh"

static constexpr uint32_t GNO_V98_NONE = 0xFFFFFFFFu;
static constexpr uint32_t GNO_V98_MAX_SNAPSHOTS = 128u;

static constexpr uint32_t GNO_V98_MODE_STW_FULL_COPY        = 0u;
static constexpr uint32_t GNO_V98_MODE_MVCC_NO_GC           = 1u;
static constexpr uint32_t GNO_V98_MODE_MVCC_EBR_GC          = 2u;
static constexpr uint32_t GNO_V98_MODE_MVCC_EBR_GC_FASTPATH = 3u;

static constexpr uint32_t GNO_V98_EV_SNAP_BEGIN = 0u;
static constexpr uint32_t GNO_V98_EV_SNAP_READ  = 1u;
static constexpr uint32_t GNO_V98_EV_SNAP_END   = 2u;

struct GnoV98VersionNode {
    uint64_t key;
    uint64_t val;
    uint64_t write_epoch;
    uint32_t prev_idx;
    uint8_t  present;
    uint8_t  tx_tentative;
    uint16_t pad;
};

struct GnoV98KeyHead {
    uint64_t key;
    uint32_t head_node;
    uint32_t next_in_bucket;
    uint32_t bucket_idx;
    uint32_t active_pos;
};

struct GnoV98TxUndoRec {
    uint32_t head_idx;
    uint32_t node_idx;
    uint32_t prev_head_node;
    uint32_t pad;
};

struct GnoV98FreeRing {
    uint32_t *slots;
    uint32_t  cap;   /* Power of 2 >= node_cap */
    uint32_t  mask;  /* cap - 1 */
    uint32_t  head;  /* Pop cursor */
    uint32_t  tail;  /* Push cursor */
};

struct GnoV98MvccEvent {
    uint32_t at_op;
    uint32_t ev_type;
    uint32_t snap_id;
    uint32_t read_idx;
    uint64_t key;
};

struct GnoV98ReadOut {
    uint64_t val;
    uint32_t present;
    uint32_t chain_steps;
};

struct GnoV98MvccSlab {
    /* Pre-allocated version node pool */
    GnoV98VersionNode *nodes;
    uint32_t           node_cap;
    uint32_t           node_bump;
    GnoV98FreeRing     node_free_ring;

    /* Pre-allocated key -> version-chain-head index */
    uint32_t          *head_buckets;
    uint32_t           bucket_cap;  /* Power of 2 */
    uint32_t           bucket_mask; /* bucket_cap - 1 */
    GnoV98KeyHead     *heads;
    uint32_t           head_cap;
    uint32_t           head_bump;
    GnoV98FreeRing     head_free_ring;
    uint32_t          *active_heads;
    uint32_t           used_heads;

    /* Pre-allocated TX tentative node undo stack */
    GnoV98TxUndoRec   *tx_undo;
    uint32_t           tx_undo_cap;
    uint32_t           tx_undo_len;

    /* Pre-allocated key log since last OP_SNAPSHOT for CRASH_RECOVER */
    uint64_t          *since_snap_keys;
    uint32_t           since_snap_cap;
    uint32_t           since_snap_len;
    uint8_t            track_crash_keys;
    uint8_t            pad0[3];

    /* Epoch & Active Snapshot Reader Pin Table */
    uint64_t           current_epoch;
    uint64_t           last_reclaimed_min_epoch;
    uint64_t           reader_epochs[GNO_V98_MAX_SNAPSHOTS];
    uint8_t            reader_active[GNO_V98_MAX_SNAPSHOTS];
    uint32_t           active_readers;
    uint32_t           peak_active_readers;

    /* Policy configuration */
    uint32_t           mvcc_mode;
    uint32_t           gc_interval_ops;
    uint8_t            fastpath_bypass;
    uint8_t            ebr_enabled;
    uint16_t           pad1;

    /* Telemetry counters */
    uint64_t           writes_since_gc;
    uint64_t           live_version_nodes;
    uint64_t           peak_version_nodes;
    uint64_t           total_nodes_allocated;
    uint64_t           total_nodes_reclaimed;
    uint64_t           ebr_runs;
    uint64_t           fastpath_writes;
    uint64_t           mvcc_logged_writes;
    uint64_t           slab_overflows;
    uint64_t           snapshots_taken;
    uint64_t           snapshot_reads;
    uint64_t           total_chain_steps;
    uint32_t           max_chain_steps;
    uint32_t           pad2;
};

/* ============================================================================
 * 1. Lock-Free Power-of-2 Free-List Ring & Slab Init / Reset (Zero Malloc)
 * ============================================================================ */

GNO86_HD void gno_v98_free_ring_reset(GnoV98FreeRing *r) {
    r->head = 0u;
    r->tail = 0u;
}

GNO86_HD void gno_v98_free_ring_push(GnoV98FreeRing *r, uint32_t idx) {
    r->slots[r->tail & r->mask] = idx;
    r->tail++;
}

GNO86_HD uint32_t gno_v98_free_ring_pop(GnoV98FreeRing *r) {
    if (r->head == r->tail) return GNO_V98_NONE;
    const uint32_t idx = r->slots[r->head & r->mask];
    r->head++;
    return idx;
}

GNO86_HD uint32_t gno_v98_alloc_node(GnoV98MvccSlab *sl) {
    uint32_t idx = gno_v98_free_ring_pop(&sl->node_free_ring);
    if (idx == GNO_V98_NONE) {
        if (sl->node_bump < sl->node_cap) {
            idx = sl->node_bump++;
        } else {
            sl->slab_overflows++;
            return GNO_V98_NONE;
        }
    }
    sl->live_version_nodes++;
    if (sl->live_version_nodes > sl->peak_version_nodes) {
        sl->peak_version_nodes = sl->live_version_nodes;
    }
    sl->total_nodes_allocated++;
    return idx;
}

GNO86_HD void gno_v98_free_node(GnoV98MvccSlab *sl, uint32_t idx) {
    if (idx == GNO_V98_NONE) return;
    gno_v98_free_ring_push(&sl->node_free_ring, idx);
    if (sl->live_version_nodes > 0ULL) sl->live_version_nodes--;
    sl->total_nodes_reclaimed++;
}

GNO86_HD uint32_t gno_v98_alloc_head(GnoV98MvccSlab *sl) {
    uint32_t idx = gno_v98_free_ring_pop(&sl->head_free_ring);
    if (idx == GNO_V98_NONE) {
        if (sl->head_bump < sl->head_cap) {
            idx = sl->head_bump++;
        } else {
            sl->slab_overflows++;
            return GNO_V98_NONE;
        }
    }
    return idx;
}

GNO86_HD void gno_v98_free_head(GnoV98MvccSlab *sl, uint32_t idx) {
    if (idx == GNO_V98_NONE) return;
    gno_v98_free_ring_push(&sl->head_free_ring, idx);
}

GNO86_HD void gno_v98_slab_reset(
    GnoV98MvccSlab *sl,
    uint32_t mvcc_mode,
    uint32_t gc_interval_ops,
    uint8_t fastpath_bypass,
    uint8_t track_crash_keys
) {
    /* Clear only buckets touched by active heads if resetting after a prior run */
    if (sl->used_heads > 0u) {
        for (uint32_t i = 0u; i < sl->used_heads; i++) {
            const uint32_t h_idx = sl->active_heads[i];
            sl->head_buckets[sl->heads[h_idx].bucket_idx] = GNO_V98_NONE;
        }
    }
    sl->node_bump = 0u;
    gno_v98_free_ring_reset(&sl->node_free_ring);
    sl->head_bump = 0u;
    gno_v98_free_ring_reset(&sl->head_free_ring);
    sl->used_heads = 0u;
    sl->tx_undo_len = 0u;
    sl->since_snap_len = 0u;
    sl->track_crash_keys = track_crash_keys;

    sl->current_epoch = 1ULL;
    sl->last_reclaimed_min_epoch = 0ULL;
    for (uint32_t i = 0u; i < GNO_V98_MAX_SNAPSHOTS; i++) {
        sl->reader_epochs[i] = 0ULL;
        sl->reader_active[i] = 0u;
    }
    sl->active_readers = 0u;
    sl->peak_active_readers = 0u;

    sl->mvcc_mode = mvcc_mode;
    sl->gc_interval_ops = gc_interval_ops;
    sl->fastpath_bypass = fastpath_bypass;
    sl->ebr_enabled = (mvcc_mode == GNO_V98_MODE_MVCC_EBR_GC ||
                       mvcc_mode == GNO_V98_MODE_MVCC_EBR_GC_FASTPATH) ? 1u : 0u;

    sl->writes_since_gc = 0ULL;
    sl->live_version_nodes = 0ULL;
    sl->peak_version_nodes = 0ULL;
    sl->total_nodes_allocated = 0ULL;
    sl->total_nodes_reclaimed = 0ULL;
    sl->ebr_runs = 0ULL;
    sl->fastpath_writes = 0ULL;
    sl->mvcc_logged_writes = 0ULL;
    sl->slab_overflows = 0ULL;
    sl->snapshots_taken = 0ULL;
    sl->snapshot_reads = 0ULL;
    sl->total_chain_steps = 0ULL;
    sl->max_chain_steps = 0u;
}

/* ============================================================================
 * 2. Key-Head Lookup / Insertion & Version Chain Push
 * ============================================================================ */

GNO86_HD uint32_t gno_v98_find_head(const GnoV98MvccSlab *sl, uint64_t key, uint64_t h) {
    const uint32_t b = static_cast<uint32_t>(h & sl->bucket_mask);
    uint32_t cur = sl->head_buckets[b];
    while (cur != GNO_V98_NONE) {
        if (sl->heads[cur].key == key) return cur;
        cur = sl->heads[cur].next_in_bucket;
    }
    return GNO_V98_NONE;
}

GNO86_HD uint32_t gno_v98_find_or_create_head(GnoV98MvccSlab *sl, uint64_t key, uint64_t h, bool *created_out) {
    const uint32_t b = static_cast<uint32_t>(h & sl->bucket_mask);
    uint32_t cur = sl->head_buckets[b];
    while (cur != GNO_V98_NONE) {
        if (sl->heads[cur].key == key) {
            if (created_out) *created_out = false;
            return cur;
        }
        cur = sl->heads[cur].next_in_bucket;
    }
    const uint32_t h_idx = gno_v98_alloc_head(sl);
    if (h_idx == GNO_V98_NONE) {
        if (created_out) *created_out = false;
        return GNO_V98_NONE;
    }
    GnoV98KeyHead &kh = sl->heads[h_idx];
    kh.key = key;
    kh.head_node = GNO_V98_NONE;
    kh.next_in_bucket = sl->head_buckets[b];
    kh.bucket_idx = b;
    kh.active_pos = sl->used_heads;
    sl->active_heads[sl->used_heads++] = h_idx;
    sl->head_buckets[b] = h_idx;
    if (created_out) *created_out = true;
    return h_idx;
}

GNO86_HD void gno_v98_record_version_write(
    GnoV98MvccSlab *sl,
    uint64_t key,
    uint64_t h,
    uint8_t old_present,
    uint64_t old_val,
    uint8_t new_present,
    uint64_t new_val,
    uint8_t in_tx
) {
    bool created = false;
    const uint32_t h_idx = gno_v98_find_or_create_head(sl, key, h, &created);
    if (h_idx == GNO_V98_NONE) return;

    GnoV98KeyHead &kh = sl->heads[h_idx];
    /* If this key was not yet tracked in MVCC and existed in live state before,
       seed a committed base version at epoch 0 so any already-pinned snapshots see old_val. */
    if (created && old_present) {
        const uint32_t base_idx = gno_v98_alloc_node(sl);
        if (base_idx != GNO_V98_NONE) {
            GnoV98VersionNode &bn = sl->nodes[base_idx];
            bn.key = key;
            bn.val = old_val;
            bn.write_epoch = 0ULL;
            bn.prev_idx = GNO_V98_NONE;
            bn.present = 1u;
            bn.tx_tentative = 0u;
            bn.pad = 0u;
            kh.head_node = base_idx;
        }
    }

    /* Same-epoch in-place coalesce for committed non-TX writes: no snapshot can
       pin `current_epoch` without incrementing it first, so overwriting an existing
       committed node at `current_epoch` is 100% snapshot-invisible and avoids waste. */
    if (!in_tx && kh.head_node != GNO_V98_NONE) {
        GnoV98VersionNode &hn = sl->nodes[kh.head_node];
        if (!hn.tx_tentative && hn.write_epoch == sl->current_epoch) {
            hn.val = new_val;
            hn.present = new_present;
            sl->mvcc_logged_writes++;
            return;
        }
    }

    const uint32_t n_idx = gno_v98_alloc_node(sl);
    if (n_idx == GNO_V98_NONE) return;

    const uint32_t prev_head = kh.head_node;
    GnoV98VersionNode &nn = sl->nodes[n_idx];
    nn.key = key;
    nn.val = new_val;
    nn.write_epoch = sl->current_epoch;
    nn.prev_idx = prev_head;
    nn.present = new_present;
    nn.tx_tentative = in_tx ? 1u : 0u;
    nn.pad = 0u;

    kh.head_node = n_idx;
    if (in_tx && sl->tx_undo_len < sl->tx_undo_cap) {
        sl->tx_undo[sl->tx_undo_len++] = GnoV98TxUndoRec{h_idx, n_idx, prev_head, 0u};
    }
    sl->mvcc_logged_writes++;
}

/* ============================================================================
 * 3. Epoch-Based Garbage Collection (EBR / `gno_v98_ebr_reclaim`)
 * ============================================================================ */

GNO86_HD uint64_t gno_v98_ebr_reclaim(GnoV98MvccSlab *sl, uint8_t in_tx) {
    if (sl->used_heads == 0u) return 0ULL;
    sl->ebr_runs++;
    uint64_t reclaimed = 0ULL;

    /* Fast full drain when no readers are active and no TX is open */
    if (sl->active_readers == 0u) {
        if (in_tx) return 0ULL;
        for (uint32_t i = 0u; i < sl->used_heads; i++) {
            const uint32_t h_idx = sl->active_heads[i];
            GnoV98KeyHead &kh = sl->heads[h_idx];
            uint32_t cur = kh.head_node;
            while (cur != GNO_V98_NONE) {
                const uint32_t prev = sl->nodes[cur].prev_idx;
                gno_v98_free_node(sl, cur);
                reclaimed++;
                cur = prev;
            }
            sl->head_buckets[kh.bucket_idx] = GNO_V98_NONE;
            kh.head_node = GNO_V98_NONE;
            gno_v98_free_head(sl, h_idx);
        }
        sl->used_heads = 0u;
        sl->last_reclaimed_min_epoch = sl->current_epoch;
        return reclaimed;
    }

    /* Compute min_active_epoch across all currently pinned snapshot readers */
    uint64_t min_active_epoch = 0xFFFFFFFFFFFFFFFFULL;
    for (uint32_t s = 0u; s < GNO_V98_MAX_SNAPSHOTS; s++) {
        if (sl->reader_active[s] && sl->reader_epochs[s] < min_active_epoch) {
            min_active_epoch = sl->reader_epochs[s];
        }
    }

    /* O(1) Epoch-Advance Gate: if min_active_epoch has not strictly advanced since
       the last reclamation pass, no newly written node (> min_active_epoch) can be
       reclaimed yet — skip the O(used_heads) scan completely! */
    if (min_active_epoch <= sl->last_reclaimed_min_epoch) {
        return 0ULL;
    }
    sl->last_reclaimed_min_epoch = min_active_epoch;

    /* For each active key head, keep the newest committed node <= min_active_epoch
       and reclaim everything strictly older behind it. */
    for (uint32_t i = 0u; i < sl->used_heads; i++) {
        const uint32_t h_idx = sl->active_heads[i];
        uint32_t cur = sl->heads[h_idx].head_node;
        if (cur == GNO_V98_NONE || sl->nodes[cur].prev_idx == GNO_V98_NONE) continue;
        while (cur != GNO_V98_NONE) {
            GnoV98VersionNode &nd = sl->nodes[cur];
            if (!nd.tx_tentative && nd.write_epoch <= min_active_epoch) {
                uint32_t old = nd.prev_idx;
                nd.prev_idx = GNO_V98_NONE;
                while (old != GNO_V98_NONE) {
                    const uint32_t prev = sl->nodes[old].prev_idx;
                    gno_v98_free_node(sl, old);
                    reclaimed++;
                    old = prev;
                }
                break;
            }
            cur = nd.prev_idx;
        }
    }
    return reclaimed;
}

/* ============================================================================
 * 4. O(1) Zero-Copy Snapshot Pin/Unpin & Point-in-Time MVCC Read
 * ============================================================================ */

GNO86_HD uint64_t gno_v98_mvcc_snap_begin(GnoV98MvccSlab *sl, uint32_t snap_id) {
    if (snap_id >= GNO_V98_MAX_SNAPSHOTS) return 0ULL;
    const uint64_t snap_ep = sl->current_epoch++;
    if (!sl->reader_active[snap_id]) {
        sl->reader_active[snap_id] = 1u;
        sl->active_readers++;
        if (sl->active_readers > sl->peak_active_readers) {
            sl->peak_active_readers = sl->active_readers;
        }
    }
    sl->reader_epochs[snap_id] = snap_ep;
    sl->snapshots_taken++;
    return snap_ep;
}

GNO86_HD void gno_v98_mvcc_snap_end(GnoV98MvccSlab *sl, uint32_t snap_id, uint8_t in_tx) {
    if (snap_id >= GNO_V98_MAX_SNAPSHOTS) return;
    if (sl->reader_active[snap_id]) {
        sl->reader_active[snap_id] = 0u;
        sl->reader_epochs[snap_id] = 0ULL;
        if (sl->active_readers > 0u) sl->active_readers--;
    }
    if (sl->ebr_enabled && sl->active_readers == 0u && !in_tx && sl->used_heads > 0u) {
        gno_v98_ebr_reclaim(sl, 0u);
    }
}

template <uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v98_mvcc_read_at_epoch(
    const GnoV98MvccSlab *sl,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    uint64_t snap_epoch,
    uint64_t key,
    uint32_t *present_out,
    uint64_t *val_out,
    uint32_t *chain_steps_out
) {
    const uint64_t h = gno_v86_splitmix64(key);
    const uint32_t h_idx = gno_v98_find_head(sl, key, h);
    if (h_idx != GNO_V98_NONE) {
        uint32_t cur = sl->heads[h_idx].head_node;
        uint32_t steps = 0u;
        while (cur != GNO_V98_NONE) {
            steps++;
            const GnoV98VersionNode &nd = sl->nodes[cur];
            if (!nd.tx_tentative && nd.write_epoch <= snap_epoch) {
                *present_out = nd.present ? 1u : 0u;
                *val_out = nd.present ? nd.val : 0ULL;
                *chain_steps_out = steps;
                return;
            }
            cur = nd.prev_idx;
        }
        *present_out = 0u;
        *val_out = 0ULL;
        *chain_steps_out = steps;
        return;
    }

    /* Key has never been mutated while any active reader existed -> live v9.2 table
       holds the exact committed state for snap_epoch! */
    const uint32_t s = static_cast<uint32_t>(smap->vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
    GnoV86ShardState *sh = &st->shards[s];
    const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, key, h, nullptr);
    if (found != 0xFFFFFFFFu) {
        *present_out = 1u;
        *val_out = sh->buf_pairs[sh->active_buf][found].val;
    } else {
        *present_out = 0u;
        *val_out = 0ULL;
    }
    *chain_steps_out = 0u;
}

/* ============================================================================
 * 5. MVCC-Aware v9.2 16-Lane SIMD Shard Op & Barrier Executor
 * ============================================================================ */

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v98_shard_op_mvcc(
    GnoV86ShardState *sh,
    GnoV98MvccSlab *sl,
    const GnoV86Inst &ins,
    uint64_t h,
    uint8_t in_tx
) {
    const uint8_t oc = ins.op;
    if (oc == GNO_V86_OP_GET) {
        (void)gno_v92_find_slot_simd<SIMD_MODE>(sh, ins.key_or_coeff, h, nullptr);
        return;
    }

    /* Fast-path bypass: when no readers are active and no active MVCC chains exist,
       skip MVCC version logging completely and execute directly on v9.2 SIMD SwissTable! */
    const bool bypass = (sl->mvcc_mode == GNO_V98_MODE_STW_FULL_COPY) ||
                        (sl->fastpath_bypass && sl->active_readers == 0u && sl->used_heads == 0u && !in_tx);
    if (bypass) {
        if (sl->track_crash_keys && sl->since_snap_len < sl->since_snap_cap) {
            sl->since_snap_keys[sl->since_snap_len++] = ins.key_or_coeff;
        }
        gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(sh, ins, h);
        sl->fastpath_writes++;
        return;
    }

    const uint64_t k = ins.key_or_coeff;
    if (sl->track_crash_keys && sl->since_snap_len < sl->since_snap_cap) {
        sl->since_snap_keys[sl->since_snap_len++] = k;
    }

    if (oc == GNO_V86_OP_PUT) {
        gno_v86_maybe_rehash<REHASH_OCC_PCT, 0u>(sh);
        uint32_t ins_slot = 0xFFFFFFFFu;
        const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, &ins_slot);
        const uint8_t ab = sh->active_buf;
        const uint64_t v = ins.val_or_imm;
        if (found != 0xFFFFFFFFu) {
            const uint64_t old_v = sh->buf_pairs[ab][found].val;
            if (old_v == v) return;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, old_v) ^ gno_v86_kv_term(k, v);
            sh->buf_pairs[ab][found].val = v;
            gno_v98_record_version_write(sl, k, h, 1u, old_v, 1u, v, in_tx);
        } else if (ins_slot != 0xFFFFFFFFu) {
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, ins_slot);
            if (sh->buf_ctrl[ab][ins_slot] == GNO_V86_CTRL_TOMB) sh->tomb_count--;
            gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins_slot, gno_v86_tag_of_hash(h));
            sh->buf_pairs[ab][ins_slot] = GnoV86KvPair{k, v};
            sh->live_count++;
            sh->kv_hash ^= gno_v86_kv_term(k, v);
            gno_v98_record_version_write(sl, k, h, 0u, 0ULL, 1u, v, in_tx);
        } else {
            sh->dropped_inserts++;
            return;
        }
    } else if (oc == GNO_V86_OP_ADD) {
        gno_v86_maybe_rehash<REHASH_OCC_PCT, 0u>(sh);
        uint32_t ins_slot = 0xFFFFFFFFu;
        const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, &ins_slot);
        const uint8_t ab = sh->active_buf;
        const uint64_t delta = ins.val_or_imm;
        if (found != 0xFFFFFFFFu) {
            const uint64_t old_v = sh->buf_pairs[ab][found].val;
            const uint64_t new_v = old_v + delta;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, old_v) ^ gno_v86_kv_term(k, new_v);
            sh->buf_pairs[ab][found].val = new_v;
            gno_v98_record_version_write(sl, k, h, 1u, old_v, 1u, new_v, in_tx);
        } else if (ins_slot != 0xFFFFFFFFu) {
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, ins_slot);
            if (sh->buf_ctrl[ab][ins_slot] == GNO_V86_CTRL_TOMB) sh->tomb_count--;
            gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins_slot, gno_v86_tag_of_hash(h));
            sh->buf_pairs[ab][ins_slot] = GnoV86KvPair{k, delta};
            sh->live_count++;
            sh->kv_hash ^= gno_v86_kv_term(k, delta);
            gno_v98_record_version_write(sl, k, h, 0u, 0ULL, 1u, delta, in_tx);
        } else {
            sh->dropped_inserts++;
            return;
        }
    } else if (oc == GNO_V86_OP_CAS) {
        const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, nullptr);
        const uint8_t ab = sh->active_buf;
        if (found != 0xFFFFFFFFu && sh->buf_pairs[ab][found].val == ins.aux) {
            if (ins.aux == ins.val_or_imm) return;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, ins.aux) ^ gno_v86_kv_term(k, ins.val_or_imm);
            sh->buf_pairs[ab][found].val = ins.val_or_imm;
            gno_v98_record_version_write(sl, k, h, 1u, ins.aux, 1u, ins.val_or_imm, in_tx);
        } else {
            return;
        }
    } else if (oc == GNO_V86_OP_DEL) {
        const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, nullptr);
        const uint8_t ab = sh->active_buf;
        if (found != 0xFFFFFFFFu) {
            const uint64_t old_v = sh->buf_pairs[ab][found].val;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, old_v);
            gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, found, GNO_V86_CTRL_TOMB);
            sh->buf_pairs[ab][found] = GnoV86KvPair{0ULL, 0ULL};
            sh->live_count--;
            sh->tomb_count++;
            gno_v86_maybe_rehash<REHASH_OCC_PCT, SHRINK_LOAD_PCT>(sh);
            gno_v98_record_version_write(sl, k, h, 1u, old_v, 0u, 0ULL, in_tx);
        } else {
            return;
        }
    }

    if (sl->ebr_enabled && sl->gc_interval_ops > 0u) {
        sl->writes_since_gc++;
        if (sl->writes_since_gc >= static_cast<uint64_t>(sl->gc_interval_ops)) {
            sl->writes_since_gc = 0ULL;
            gno_v98_ebr_reclaim(sl, in_tx);
        }
    }
}

GNO86_HD void gno_v98_mvcc_tx_commit(GnoV98MvccSlab *sl) {
    const uint64_t commit_ep = sl->current_epoch;
    for (uint32_t i = 0u; i < sl->tx_undo_len; i++) {
        const uint32_t n_idx = sl->tx_undo[i].node_idx;
        sl->nodes[n_idx].tx_tentative = 0u;
        sl->nodes[n_idx].write_epoch = commit_ep;
    }
    sl->tx_undo_len = 0u;
    if (sl->ebr_enabled && sl->active_readers == 0u && sl->used_heads > 0u) {
        gno_v98_ebr_reclaim(sl, 0u);
    }
}

GNO86_HD void gno_v98_mvcc_tx_abort(GnoV98MvccSlab *sl) {
    while (sl->tx_undo_len > 0u) {
        const GnoV98TxUndoRec &rec = sl->tx_undo[--sl->tx_undo_len];
        sl->heads[rec.head_idx].head_node = rec.prev_head_node;
        gno_v98_free_node(sl, rec.node_idx);
    }
    if (sl->ebr_enabled && sl->active_readers == 0u && sl->used_heads > 0u) {
        gno_v98_ebr_reclaim(sl, 0u);
    }
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v98_exec_barrier_mvcc(
    const GnoV86Inst &ins,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    GnoV98MvccSlab *sl
) {
    const uint8_t oc = ins.op;
    if (oc == GNO_V86_OP_BRIDGE_R2K) {
        const uint64_t ptag = static_cast<uint64_t>(ins.a & 0xFFu);
        for (uint32_t r = 0u; r < st->reg_dim; r++) {
            const uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
            const uint64_t h = gno_v86_splitmix64(key);
            const uint32_t s = static_cast<uint32_t>(smap->vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            GnoV86Inst pinst{};
            pinst.op = static_cast<uint8_t>(GNO_V86_OP_PUT);
            pinst.key_or_coeff = key;
            pinst.val_or_imm = st->regs[r];
            gno_v98_shard_op_mvcc<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                &st->shards[s], sl, pinst, h, st->in_tx
            );
        }
        return;
    }

    if (oc == GNO_V86_OP_TX_COMMIT && st->in_tx) {
        gno_v98_mvcc_tx_commit(sl);
    } else if (oc == GNO_V86_OP_TX_ABORT && st->in_tx) {
        gno_v98_mvcc_tx_abort(sl);
    } else if (oc == GNO_V86_OP_SNAPSHOT) {
        if (st->in_tx) gno_v98_mvcc_tx_abort(sl);
        sl->since_snap_len = 0u;
    } else if (oc == GNO_V86_OP_CRASH_RECOVER) {
        if (st->in_tx) gno_v98_mvcc_tx_abort(sl);
        /* If readers are active or MVCC logging is on, seed pre-crash live values for any
           key written since OP_SNAPSHOT before restoring live state, then record restored state. */
        const bool need_mvcc_fixup = (sl->mvcc_mode != GNO_V98_MODE_STW_FULL_COPY) &&
                                     (!sl->fastpath_bypass || sl->active_readers > 0u || sl->used_heads > 0u);
        if (need_mvcc_fixup) {
            for (uint32_t i = 0u; i < sl->since_snap_len; i++) {
                const uint64_t k = sl->since_snap_keys[i];
                const uint64_t h = gno_v86_splitmix64(k);
                if (gno_v98_find_head(sl, k, h) == GNO_V98_NONE) {
                    const uint32_t s = static_cast<uint32_t>(smap->vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
                    GnoV86ShardState *sh = &st->shards[s];
                    const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, nullptr);
                    if (found != 0xFFFFFFFFu) {
                        bool cr = false;
                        const uint32_t h_idx = gno_v98_find_or_create_head(sl, k, h, &cr);
                        if (h_idx != GNO_V98_NONE && cr) {
                            const uint32_t b_idx = gno_v98_alloc_node(sl);
                            if (b_idx != GNO_V98_NONE) {
                                GnoV98VersionNode &bn = sl->nodes[b_idx];
                                bn.key = k;
                                bn.val = sh->buf_pairs[sh->active_buf][found].val;
                                bn.write_epoch = 0ULL;
                                bn.prev_idx = GNO_V98_NONE;
                                bn.present = 1u;
                                bn.tx_tentative = 0u;
                                bn.pad = 0u;
                                sl->heads[h_idx].head_node = b_idx;
                            }
                        }
                    }
                }
            }
        }
        gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(ins, smap, st);
        if (need_mvcc_fixup) {
            for (uint32_t i = 0u; i < sl->since_snap_len; i++) {
                const uint64_t k = sl->since_snap_keys[i];
                const uint64_t h = gno_v86_splitmix64(k);
                const uint32_t s = static_cast<uint32_t>(smap->vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
                GnoV86ShardState *sh = &st->shards[s];
                const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, nullptr);
                const uint8_t pres = (found != 0xFFFFFFFFu) ? 1u : 0u;
                const uint64_t val = pres ? sh->buf_pairs[sh->active_buf][found].val : 0ULL;
                gno_v98_record_version_write(sl, k, h, 0u, 0ULL, pres, val, 0u);
            }
        }
        sl->since_snap_len = 0u;
        return;
    }

    gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(ins, smap, st);
}

/* ============================================================================
 * 6. Dual-Target CUDA SM80/SM90 MVCC Snapshot Reader & Writer Kernels
 * ============================================================================ */

#ifdef __CUDACC__
template <uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
__global__ void gno_v98_cuda_mvcc_snapshot_reader_kernel(
    const GnoV98MvccSlab *sl,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    const uint64_t *read_keys,
    const uint64_t *read_epochs,
    uint32_t n_reads,
    GnoV98ReadOut *outs
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_reads) return;
    uint32_t pres = 0u;
    uint64_t val = 0ULL;
    uint32_t steps = 0u;
    gno_v98_mvcc_read_at_epoch<SIMD_MODE>(sl, smap, st, read_epochs[tid], read_keys[tid], &pres, &val, &steps);
    outs[tid] = GnoV98ReadOut{val, pres, steps};
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
__global__ void gno_v98_cuda_mvcc_writer_kernel(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    const GnoV98MvccEvent *events,
    uint32_t n_events,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    GnoV98MvccSlab *sl,
    GnoV98ReadOut *read_outs
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const uint8_t *v2s = smap->vbucket_to_shard;
    uint32_t ev_i = 0u;
    for (uint32_t i = 0u; i <= n_ops; i++) {
        while (ev_i < n_events && events[ev_i].at_op == i) {
            const GnoV98MvccEvent &ev = events[ev_i++];
            if (ev.ev_type == GNO_V98_EV_SNAP_BEGIN) {
                gno_v98_mvcc_snap_begin(sl, ev.snap_id);
            } else if (ev.ev_type == GNO_V98_EV_SNAP_END) {
                gno_v98_mvcc_snap_end(sl, ev.snap_id, st->in_tx);
            } else if (ev.ev_type == GNO_V98_EV_SNAP_READ) {
                uint32_t pres = 0u;
                uint64_t val = 0ULL;
                uint32_t steps = 0u;
                const uint64_t sep = sl->reader_epochs[ev.snap_id];
                gno_v98_mvcc_read_at_epoch<SIMD_MODE>(sl, smap, st, sep, ev.key, &pres, &val, &steps);
                read_outs[ev.read_idx] = GnoV98ReadOut{val, pres, steps};
                sl->snapshot_reads++;
                sl->total_chain_steps += steps;
                if (steps > sl->max_chain_steps) sl->max_chain_steps = steps;
            }
        }
        if (i == n_ops) break;
        const GnoV86Inst &ins = ops[i];
        const uint8_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {
            const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            gno_v98_shard_op_mvcc<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                &st->shards[s], sl, ins, h, st->in_tx
            );
        } else if (oc == GNO_V86_OP_IPC_PUSH) {
            GnoV86Inst ipc_ins = ins;
            ipc_ins.c = i;
            gno_v87_exec_seq_slice(&ipc_ins, 1u, st);
        } else if (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END) {
            gno_v87_exec_seq_slice(&ins, 1u, st);
        } else if ((oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) ||
                   oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
            gno_v98_exec_barrier_mvcc<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                ins, smap, st, sl
            );
        }
    }
    gno_v87_finalize_digest(st);
}
#endif

#endif /* GNO_V98_EPOCH_MVCC_OS_CUH */
