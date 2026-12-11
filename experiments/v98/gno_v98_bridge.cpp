/*
 * GPU-Native OS v9.8 (`GNO-V98-EPOCH-MVCC-SNAPSHOT-OS`):
 * C ABI Bridge for ctypes Runtime, STW Full-Copy Baseline vs Zero-Copy Epoch MVCC
 * (No-GC / EBR-GC / EBR-GC + Fast-Path Bypass), Zero-Malloc Verification (`mallinfo2`),
 * and EBR/Dirty-Read/Wrap-Around Primitive Self-Test.
 */

#include "gno_v98_epoch_mvcc_os.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <malloc.h>
#include <vector>

struct GnoV98RunResultC {
    uint64_t kv_hash;
    uint64_t reg_hash;
    uint64_t vm_digest;
    uint64_t ipc_xor;
    uint32_t tx_commits;
    uint32_t tx_aborts;
    uint32_t mvcc_mode;
    uint32_t gc_interval_ops;
    uint32_t fastpath_bypass;
    uint32_t simd_mode_used;
    uint32_t heap_allocs_during_exec;
    uint32_t dropped_inserts;
    uint32_t grow_count;
    uint32_t shrink_count;
    uint32_t max_probe_steps;
    uint32_t max_chain_steps;
    uint32_t peak_active_readers;
    uint32_t pad0;
    uint64_t total_probes;
    uint64_t kv_ops_exec;
    uint64_t live_version_nodes_end;
    uint64_t peak_version_nodes;
    uint64_t total_nodes_allocated;
    uint64_t total_nodes_reclaimed;
    uint64_t ebr_runs;
    uint64_t fastpath_writes;
    uint64_t mvcc_logged_writes;
    uint64_t slab_overflows;
    uint64_t snapshots_taken;
    uint64_t snapshot_reads;
    uint64_t total_chain_steps;
    double   exec_p50_us;
    double   exec_p95_us;
    double   exec_p99_us;
    double   snap_begin_us;
    double   snap_read_us;
    double   throughput_mops;
    char     simd_backend_name[16];
};

static uint32_t next_pow2_u32(uint32_t v) {
    uint32_t p = 1u;
    while (p < v && p < (1u << 30)) p <<= 1u;
    return p;
}

static double percentile_sorted(const std::vector<double> &sorted, double p) {
    if (sorted.empty()) return 0.0;
    const double idx = p * static_cast<double>(sorted.size() - 1u);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = (lo + 1u < sorted.size()) ? (lo + 1u) : lo;
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

struct StwSnapArena {
    uint32_t n_snaps = 0u;
    uint32_t n_shards = 0u;
    uint32_t max_sc = 0u;
    size_t   ctrl_stride = 0u;
    std::vector<uint8_t> ctrl;
    std::vector<GnoV86KvPair> pairs;
    std::vector<uint32_t> caps;

    void init(uint32_t max_snap_slots, uint32_t n_sh, uint32_t msc) {
        n_snaps = max_snap_slots;
        n_shards = n_sh;
        max_sc = msc;
        ctrl_stride = static_cast<size_t>(msc) + 16u;
        ctrl.assign(static_cast<size_t>(n_snaps) * n_shards * ctrl_stride, 0u);
        pairs.assign(static_cast<size_t>(n_snaps) * n_shards * max_sc, GnoV86KvPair{0ULL, 0ULL});
        caps.assign(static_cast<size_t>(n_snaps) * n_shards, 0u);
    }

    uint8_t *ctrl_ptr(uint32_t sid, uint32_t sh) {
        return ctrl.data() + (static_cast<size_t>(sid) * n_shards + sh) * ctrl_stride;
    }
    GnoV86KvPair *pairs_ptr(uint32_t sid, uint32_t sh) {
        return pairs.data() + (static_cast<size_t>(sid) * n_shards + sh) * max_sc;
    }
    uint32_t &cap_ref(uint32_t sid, uint32_t sh) {
        return caps[static_cast<size_t>(sid) * n_shards + sh];
    }
};

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE>
static void run_single_trial(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    const GnoV98MvccEvent *events,
    uint32_t n_events,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    GnoV98MvccSlab *sl,
    StwSnapArena *stw,
    GnoV98ReadOut *read_outs,
    double *snap_begin_us_out,
    double *snap_read_us_out
) {
    const uint8_t *v2s = smap->vbucket_to_shard;
    uint32_t ev_i = 0u;
    double snap_begin_ns = 0.0;
    double snap_read_ns = 0.0;
    const bool is_stw = (sl->mvcc_mode == GNO_V98_MODE_STW_FULL_COPY);

    for (uint32_t i = 0u; i <= n_ops; i++) {
        while (ev_i < n_events && events[ev_i].at_op == i) {
            const GnoV98MvccEvent &ev = events[ev_i++];
            if (ev.ev_type == GNO_V98_EV_SNAP_BEGIN) {
                const auto t0 = std::chrono::steady_clock::now();
                if (is_stw) {
                    const uint32_t sid = ev.snap_id;
                    for (uint32_t s = 0u; s < st->n_shards; s++) {
                        const GnoV86ShardState &sh = st->shards[s];
                        const uint8_t ab = sh.active_buf;
                        const uint32_t cap = sh.cap;
                        uint8_t *dst_ctrl = stw->ctrl_ptr(sid, s);
                        GnoV86KvPair *dst_pairs = stw->pairs_ptr(sid, s);
                        memcpy(dst_ctrl, sh.buf_ctrl[ab], static_cast<size_t>(cap) + 16u);
                        memcpy(dst_pairs, sh.buf_pairs[ab], static_cast<size_t>(cap) * sizeof(GnoV86KvPair));
                        if (sh.in_tx) {
                            for (uint32_t u = sh.undo_len; u > sh.tx_undo_mark; u--) {
                                const GnoV86Undo &e = sh.undo[u - 1u];
                                gno_v86_set_ctrl(dst_ctrl, cap, e.slot, e.prev_ctrl);
                                dst_pairs[e.slot] = GnoV86KvPair{e.prev_key, e.prev_val};
                            }
                        }
                        stw->cap_ref(sid, s) = cap;
                    }
                    sl->snapshots_taken++;
                    if (!sl->reader_active[sid]) {
                        sl->reader_active[sid] = 1u;
                        sl->active_readers++;
                        if (sl->active_readers > sl->peak_active_readers) {
                            sl->peak_active_readers = sl->active_readers;
                        }
                    }
                } else {
                    gno_v98_mvcc_snap_begin(sl, ev.snap_id);
                }
                const auto t1 = std::chrono::steady_clock::now();
                snap_begin_ns += std::chrono::duration<double, std::nano>(t1 - t0).count();
            } else if (ev.ev_type == GNO_V98_EV_SNAP_END) {
                if (is_stw) {
                    const uint32_t sid = ev.snap_id;
                    if (sid < GNO_V98_MAX_SNAPSHOTS && sl->reader_active[sid]) {
                        sl->reader_active[sid] = 0u;
                        if (sl->active_readers > 0u) sl->active_readers--;
                    }
                } else {
                    gno_v98_mvcc_snap_end(sl, ev.snap_id, st->in_tx);
                }
            } else if (ev.ev_type == GNO_V98_EV_SNAP_READ) {
                const auto t0 = std::chrono::steady_clock::now();
                uint32_t pres = 0u;
                uint64_t val = 0ULL;
                uint32_t steps = 0u;
                if (is_stw) {
                    const uint64_t h = gno_v86_splitmix64(ev.key);
                    const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
                    GnoV86ShardState tmp{};
                    const uint32_t cap = stw->cap_ref(ev.snap_id, s);
                    tmp.buf_ctrl[0] = stw->ctrl_ptr(ev.snap_id, s);
                    tmp.buf_pairs[0] = stw->pairs_ptr(ev.snap_id, s);
                    tmp.cap = cap;
                    tmp.mask = cap - 1u;
                    tmp.active_buf = 0u;
                    const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(&tmp, ev.key, h, nullptr);
                    if (found != 0xFFFFFFFFu) {
                        pres = 1u;
                        val = tmp.buf_pairs[0][found].val;
                    }
                } else {
                    const uint64_t sep = sl->reader_epochs[ev.snap_id];
                    gno_v98_mvcc_read_at_epoch<SIMD_MODE>(sl, smap, st, sep, ev.key, &pres, &val, &steps);
                }
                if (read_outs) {
                    read_outs[ev.read_idx] = GnoV98ReadOut{val, pres, steps};
                }
                sl->snapshot_reads++;
                sl->total_chain_steps += steps;
                if (steps > sl->max_chain_steps) sl->max_chain_steps = steps;
                const auto t1 = std::chrono::steady_clock::now();
                snap_read_ns += std::chrono::duration<double, std::nano>(t1 - t0).count();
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
    *snap_begin_us_out = snap_begin_ns / 1000.0;
    *snap_read_us_out = snap_read_ns / 1000.0;
}

template <uint32_t SIMD_MODE>
static void dispatch_undo(
    bool needs_undo,
    const GnoV86Inst *ops,
    uint32_t n_ops,
    const GnoV98MvccEvent *events,
    uint32_t n_events,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    GnoV98MvccSlab *sl,
    StwSnapArena *stw,
    GnoV98ReadOut *read_outs,
    double *snap_begin_us_out,
    double *snap_read_us_out
) {
    if (needs_undo) {
        run_single_trial<80u, 12u, true, SIMD_MODE>(
            ops, n_ops, events, n_events, smap, st, sl, stw, read_outs, snap_begin_us_out, snap_read_us_out
        );
    } else {
        run_single_trial<80u, 12u, false, SIMD_MODE>(
            ops, n_ops, events, n_events, smap, st, sl, stw, read_outs, snap_begin_us_out, snap_read_us_out
        );
    }
}

extern "C" {

uint32_t gno_v98_test_ebr_primitives(uint32_t *passed_out) {
    if (!passed_out) return 1u;
    *passed_out = 0u;

    /* 1. Test free-list ring wrap-around (16-slot ring, 100x full wrap = 1600 alloc/free cycles) */
    const uint32_t cap = 16u;
    std::vector<GnoV98VersionNode> nodes(cap);
    std::vector<uint32_t> nfree(cap, 0u);
    std::vector<uint32_t> buckets(64u, GNO_V98_NONE);
    std::vector<GnoV98KeyHead> heads(64u);
    std::vector<uint32_t> hfree(64u, 0u);
    std::vector<uint32_t> act_heads(64u, 0u);
    std::vector<GnoV98TxUndoRec> tx_undo(64u);

    GnoV98MvccSlab sl{};
    sl.nodes = nodes.data();
    sl.node_cap = cap;
    sl.node_free_ring = GnoV98FreeRing{nfree.data(), cap, cap - 1u, 0u, 0u};
    sl.head_buckets = buckets.data();
    sl.bucket_cap = 64u;
    sl.bucket_mask = 63u;
    sl.heads = heads.data();
    sl.head_cap = 64u;
    sl.head_free_ring = GnoV98FreeRing{hfree.data(), 64u, 63u, 0u, 0u};
    sl.active_heads = act_heads.data();
    sl.tx_undo = tx_undo.data();
    sl.tx_undo_cap = 64u;
    gno_v98_slab_reset(&sl, GNO_V98_MODE_MVCC_EBR_GC, 0u, 0u, 0u);

    for (uint32_t round = 0u; round < 100u; round++) {
        uint32_t got[16];
        uint32_t seen_mask = 0u;
        for (uint32_t i = 0u; i < cap; i++) {
            got[i] = gno_v98_alloc_node(&sl);
            if (got[i] >= cap) return 2u;
            if (seen_mask & (1u << got[i])) return 3u;
            seen_mask |= (1u << got[i]);
        }
        if (sl.live_version_nodes != cap) return 4u;
        for (uint32_t i = 0u; i < cap; i++) {
            gno_v98_free_node(&sl, got[i]);
        }
        if (sl.live_version_nodes != 0ULL) return 5u;
    }
    if (sl.peak_version_nodes != cap || sl.slab_overflows != 0ULL ||
        sl.total_nodes_allocated != 1600ULL || sl.total_nodes_reclaimed != 1600ULL) {
        return 6u;
    }

    /* 2. Test zero dirty-read leak + TX abort rollback + EBR reclamation */
    const uint32_t big_cap = 256u;
    std::vector<GnoV98VersionNode> bnodes(big_cap);
    std::vector<uint32_t> bnfree(big_cap, 0u);
    sl.nodes = bnodes.data();
    sl.node_cap = big_cap;
    sl.node_free_ring = GnoV98FreeRing{bnfree.data(), big_cap, big_cap - 1u, 0u, 0u};
    gno_v98_slab_reset(&sl, GNO_V98_MODE_MVCC_EBR_GC, 0u, 0u, 0u);

    /* Create a minimal 1-shard live table for fallback testing */
    std::vector<uint8_t> ctrl(256u + 16u, 0u);
    std::vector<GnoV86KvPair> pairs(256u);
    GnoV86GlobalState st{};
    st.n_shards = 1u;
    st.reg_dim = 8u;
    st.shards[0].buf_ctrl[0] = ctrl.data();
    st.shards[0].buf_pairs[0] = pairs.data();
    st.shards[0].cap = 256u;
    st.shards[0].mask = 255u;
    st.shards[0].min_cap = 256u;
    st.shards[0].max_cap = 256u;
    GnoV87ShardMap smap{};
    for (uint32_t i = 0u; i < GNO_V87_NUM_VBUCKETS; i++) smap.vbucket_to_shard[i] = 0u;

    /* Base committed write k=42 -> 100 at epoch 1 */
    const uint64_t k42 = 42ULL;
    const uint64_t h42 = gno_v86_splitmix64(k42);
    gno_v98_record_version_write(&sl, k42, h42, 0u, 0ULL, 1u, 100ULL, 0u);
    /* Tentative TX write k=42 -> 999 */
    gno_v98_record_version_write(&sl, k42, h42, 1u, 100ULL, 1u, 999ULL, 1u);
    /* Pin snapshot mid-TX -> must see 100, NOT 999! */
    const uint64_t s1 = gno_v98_mvcc_snap_begin(&sl, 0u);
    uint32_t pres = 0u, steps = 0u;
    uint64_t val = 0ULL;
    gno_v98_mvcc_read_at_epoch<GNO_V92_SIMD_NATIVE>(&sl, &smap, &st, s1, k42, &pres, &val, &steps);
    if (pres != 1u || val != 100ULL) return 7u;
    /* Abort TX -> tentative node freed */
    gno_v98_mvcc_tx_abort(&sl);
    gno_v98_mvcc_snap_end(&sl, 0u, 0u);
    if (sl.live_version_nodes != 0ULL || sl.used_heads != 0u) return 8u;

    /* 3. EBR reclamation across 10 epochs for k=77 */
    const uint64_t k77 = 77ULL;
    const uint64_t h77 = gno_v86_splitmix64(k77);
    uint64_t snap_ep6 = 0ULL;
    for (uint32_t ep = 1u; ep <= 10u; ep++) {
        gno_v98_record_version_write(&sl, k77, h77, (ep > 1u) ? 1u : 0u, (ep - 1u) * 10ULL, 1u, ep * 10ULL, 0u);
        if (ep == 6u) {
            snap_ep6 = gno_v98_mvcc_snap_begin(&sl, 1u);
        } else {
            sl.current_epoch++;
        }
    }
    const uint64_t before_gc = sl.live_version_nodes;
    const uint64_t reclaimed = gno_v98_ebr_reclaim(&sl, 0u);
    if (before_gc < 10ULL || reclaimed != 5ULL || sl.live_version_nodes != 5ULL) return 9u;
    gno_v98_mvcc_read_at_epoch<GNO_V92_SIMD_NATIVE>(&sl, &smap, &st, snap_ep6, k77, &pres, &val, &steps);
    if (pres != 1u || val != 60ULL) return 10u;
    gno_v98_mvcc_snap_end(&sl, 1u, 0u);
    if (sl.live_version_nodes != 0ULL || sl.used_heads != 0u) return 11u;

    *passed_out = 1u;
    return 0u;
}

int gno_v98_run_benchmark(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    const GnoV98MvccEvent *events,
    uint32_t n_events,
    uint32_t n_reads,
    uint32_t reg_dim,
    uint32_t n_shards,
    uint32_t init_total_cap,
    uint32_t max_total_cap,
    uint32_t mvcc_mode,
    uint32_t gc_interval_ops,
    uint32_t fastpath_bypass,
    uint32_t simd_mode,
    uint32_t n_exec_trials,
    GnoV98ReadOut *read_outs_out,
    GnoV98RunResultC *res_out
) {
    if (!ops || !res_out || n_shards == 0u || n_shards > GNO_V86_MAX_SHARDS) return -1;
    if (n_exec_trials == 0u) n_exec_trials = 1u;

    bool has_tx = false;
    bool has_crash = false;
    for (uint32_t i = 0u; i < n_ops; i++) {
        const uint8_t oc = ops[i].op;
        if (oc == GNO_V86_OP_TX_BEGIN || oc == GNO_V86_OP_TX_ABORT) has_tx = true;
        if (oc == GNO_V86_OP_CRASH_RECOVER) has_crash = true;
    }
    const bool needs_undo = has_tx || has_crash;

    uint32_t max_snap_id = 0u;
    for (uint32_t i = 0u; i < n_events; i++) {
        if (events[i].snap_id + 1u > max_snap_id) max_snap_id = events[i].snap_id + 1u;
    }
    if (max_snap_id > GNO_V98_MAX_SNAPSHOTS) return -2;

    uint32_t init_sc = init_total_cap / n_shards;
    if (init_sc < 256u) init_sc = 256u;
    init_sc = next_pow2_u32(init_sc);
    uint32_t max_sc = max_total_cap / n_shards;
    if (max_sc < init_sc) max_sc = init_sc;
    max_sc = next_pow2_u32(max_sc);

    GnoV90ProbeFeatures feat{};
    GnoV87ShardMap smap{};
    gno_v90_probe_and_build_map(ops, n_ops, n_shards, GNO_V87_REMAP_LPT64, &feat, &smap);

    /* Pre-allocate all SwissTable + MVCC Slab + optional STW snapshot buffers ONCE */
    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = needs_undo ? (n_ops + reg_dim + 256u) : 16u;
    std::vector<uint8_t> ctrl_buf(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs_buf(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo_buf(static_cast<size_t>(n_shards) * undo_cap);

    const uint32_t node_cap = next_pow2_u32(std::max<uint32_t>(4096u, n_ops * 2u + reg_dim * 4u + 512u));
    const uint32_t head_cap = next_pow2_u32(std::max<uint32_t>(2048u, n_ops + reg_dim * 4u + 512u));
    const uint32_t bucket_cap = head_cap;

    std::vector<GnoV98VersionNode> nodes_buf;
    std::vector<uint32_t> node_free_buf;
    std::vector<uint32_t> head_buckets_buf;
    std::vector<GnoV98KeyHead> heads_buf;
    std::vector<uint32_t> head_free_buf;
    std::vector<uint32_t> active_heads_buf;
    std::vector<GnoV98TxUndoRec> tx_undo_buf;
    std::vector<uint64_t> since_snap_buf;

    if (mvcc_mode != GNO_V98_MODE_STW_FULL_COPY) {
        nodes_buf.resize(node_cap);
        node_free_buf.assign(node_cap, 0u);
        head_buckets_buf.assign(bucket_cap, GNO_V98_NONE);
        heads_buf.resize(head_cap);
        head_free_buf.assign(head_cap, 0u);
        active_heads_buf.assign(head_cap, 0u);
        tx_undo_buf.resize(has_tx ? (n_ops + 256u) : 16u);
        since_snap_buf.resize(has_crash ? (n_ops + reg_dim + 256u) : 16u);
    }

    StwSnapArena stw_arena;
    if (mvcc_mode == GNO_V98_MODE_STW_FULL_COPY && max_snap_id > 0u) {
        stw_arena.init(max_snap_id, n_shards, max_sc);
    }

    std::vector<GnoV98ReadOut> trial_reads(std::max<uint32_t>(1u, n_reads));
    std::vector<double> trial_exec_us;
    std::vector<double> trial_snap_begin_us;
    std::vector<double> trial_snap_read_us;
    trial_exec_us.reserve(n_exec_trials);
    trial_snap_begin_us.reserve(n_exec_trials);
    trial_snap_read_us.reserve(n_exec_trials);

    GnoV86GlobalState last_st{};
    GnoV98MvccSlab sl{};
    if (mvcc_mode != GNO_V98_MODE_STW_FULL_COPY) {
        sl.nodes = nodes_buf.data();
        sl.node_cap = node_cap;
        sl.node_free_ring = GnoV98FreeRing{node_free_buf.data(), node_cap, node_cap - 1u, 0u, 0u};
        sl.head_buckets = head_buckets_buf.data();
        sl.bucket_cap = bucket_cap;
        sl.bucket_mask = bucket_cap - 1u;
        sl.heads = heads_buf.data();
        sl.head_cap = head_cap;
        sl.head_free_ring = GnoV98FreeRing{head_free_buf.data(), head_cap, head_cap - 1u, 0u, 0u};
        sl.active_heads = active_heads_buf.data();
        sl.tx_undo = tx_undo_buf.data();
        sl.tx_undo_cap = static_cast<uint32_t>(tx_undo_buf.size());
        sl.since_snap_keys = since_snap_buf.data();
        sl.since_snap_cap = static_cast<uint32_t>(since_snap_buf.size());
    }

    uint32_t heap_allocs_total = 0u;
    GnoV98MvccSlab last_sl{};

    const uint32_t warmup = (n_exec_trials >= 3u) ? 1u : 0u;
    for (uint32_t t = 0u; t < n_exec_trials + warmup; t++) {
        /* Reset SwissTable buffers in-place (zero malloc) */
        for (uint32_t s = 0u; s < n_shards; s++) {
            uint8_t *c0 = ctrl_buf.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
            uint8_t *c1 = ctrl_buf.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
            memset(c0, 0, static_cast<size_t>(init_sc) + 16u);
            memset(c1, 0, static_cast<size_t>(init_sc) + 16u);
        }

        GnoV86GlobalState st{};
        st.n_shards = n_shards;
        st.reg_dim = reg_dim;
        for (uint32_t s = 0u; s < n_shards; s++) {
            st.shards[s].buf_ctrl[0] = ctrl_buf.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
            st.shards[s].buf_ctrl[1] = ctrl_buf.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
            st.shards[s].buf_pairs[0] = pairs_buf.data() + static_cast<size_t>(s * 2u) * max_sc;
            st.shards[s].buf_pairs[1] = pairs_buf.data() + static_cast<size_t>(s * 2u + 1u) * max_sc;
            st.shards[s].cap = init_sc;
            st.shards[s].mask = init_sc - 1u;
            st.shards[s].min_cap = init_sc;
            st.shards[s].max_cap = max_sc;
            st.shards[s].peak_cap = init_sc;
            st.shards[s].undo = undo_buf.data() + static_cast<size_t>(s) * undo_cap;
            st.shards[s].undo_cap = undo_cap;
        }

        gno_v98_slab_reset(
            &sl,
            mvcc_mode,
            gc_interval_ops,
            static_cast<uint8_t>(fastpath_bypass ? 1u : 0u),
            static_cast<uint8_t>(has_crash ? 1u : 0u)
        );

        GnoV98ReadOut *rptr = (n_reads > 0u) ? trial_reads.data() : nullptr;
        double sb_us = 0.0, sr_us = 0.0;

        const struct mallinfo2 mi_before = mallinfo2();
        const auto t0 = std::chrono::steady_clock::now();

        if (simd_mode == GNO_V92_SIMD_SCALAR) {
            dispatch_undo<GNO_V92_SIMD_SCALAR>(
                needs_undo, ops, n_ops, events, n_events, &smap, &st, &sl, &stw_arena, rptr, &sb_us, &sr_us
            );
        } else if (simd_mode == GNO_V92_SIMD_SWAR64) {
            dispatch_undo<GNO_V92_SIMD_SWAR64>(
                needs_undo, ops, n_ops, events, n_events, &smap, &st, &sl, &stw_arena, rptr, &sb_us, &sr_us
            );
        } else {
            dispatch_undo<GNO_V92_SIMD_NATIVE>(
                needs_undo, ops, n_ops, events, n_events, &smap, &st, &sl, &stw_arena, rptr, &sb_us, &sr_us
            );
        }

        const auto t1 = std::chrono::steady_clock::now();
        const struct mallinfo2 mi_after = mallinfo2();
        if (mi_after.uordblks > mi_before.uordblks) {
            heap_allocs_total += static_cast<uint32_t>(mi_after.uordblks - mi_before.uordblks);
        }

        const double exec_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (t >= warmup) {
            trial_exec_us.push_back(exec_us);
            trial_snap_begin_us.push_back(sb_us);
            trial_snap_read_us.push_back(sr_us);
        }

        if (t == 0u && read_outs_out && n_reads > 0u) {
            memcpy(read_outs_out, trial_reads.data(), static_cast<size_t>(n_reads) * sizeof(GnoV98ReadOut));
        }
        last_st = st;
        last_sl = sl;
    }

    /* Cleanly reset slab buckets so destructor doesn't leave anything dirty */
    gno_v98_slab_reset(&sl, mvcc_mode, gc_interval_ops, 0u, 0u);

    std::sort(trial_exec_us.begin(), trial_exec_us.end());
    std::sort(trial_snap_begin_us.begin(), trial_snap_begin_us.end());
    std::sort(trial_snap_read_us.begin(), trial_snap_read_us.end());

    uint32_t dropped = 0u, grows = 0u, shrinks = 0u, max_probes = 0u;
    uint64_t tot_probes = 0ULL, kv_ops = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        dropped += last_st.shards[s].dropped_inserts;
        grows += last_st.shards[s].grow_count;
        shrinks += last_st.shards[s].shrink_count;
        if (last_st.shards[s].max_probe_steps > max_probes) max_probes = last_st.shards[s].max_probe_steps;
        tot_probes += last_st.shards[s].total_probes;
        kv_ops += last_st.shards[s].kv_ops_exec;
    }

    const double p50 = percentile_sorted(trial_exec_us, 0.50);
    const double p95 = percentile_sorted(trial_exec_us, 0.95);
    const double p99 = percentile_sorted(trial_exec_us, 0.99);
    const double total_work = static_cast<double>(n_ops) + static_cast<double>(n_reads);

    memset(res_out, 0, sizeof(GnoV98RunResultC));
    res_out->kv_hash = last_st.final_kv_hash;
    res_out->reg_hash = last_st.final_reg_hash;
    res_out->vm_digest = last_st.final_vm_digest;
    res_out->ipc_xor = last_st.final_ipc_xor;
    res_out->tx_commits = last_st.tx_commits;
    res_out->tx_aborts = last_st.tx_aborts;
    res_out->mvcc_mode = mvcc_mode;
    res_out->gc_interval_ops = gc_interval_ops;
    res_out->fastpath_bypass = fastpath_bypass ? 1u : 0u;
    res_out->simd_mode_used = simd_mode;
    res_out->heap_allocs_during_exec = heap_allocs_total;
    res_out->dropped_inserts = dropped;
    res_out->grow_count = grows;
    res_out->shrink_count = shrinks;
    res_out->max_probe_steps = max_probes;
    res_out->max_chain_steps = last_sl.max_chain_steps;
    res_out->peak_active_readers = last_sl.peak_active_readers;
    res_out->total_probes = tot_probes;
    res_out->kv_ops_exec = kv_ops;
    res_out->live_version_nodes_end = last_sl.live_version_nodes;
    res_out->peak_version_nodes = last_sl.peak_version_nodes;
    res_out->total_nodes_allocated = last_sl.total_nodes_allocated;
    res_out->total_nodes_reclaimed = last_sl.total_nodes_reclaimed;
    res_out->ebr_runs = last_sl.ebr_runs;
    res_out->fastpath_writes = last_sl.fastpath_writes;
    res_out->mvcc_logged_writes = last_sl.mvcc_logged_writes;
    res_out->slab_overflows = last_sl.slab_overflows;
    res_out->snapshots_taken = last_sl.snapshots_taken;
    res_out->snapshot_reads = last_sl.snapshot_reads;
    res_out->total_chain_steps = last_sl.total_chain_steps;
    res_out->exec_p50_us = p50;
    res_out->exec_p95_us = p95;
    res_out->exec_p99_us = p99;
    res_out->snap_begin_us = percentile_sorted(trial_snap_begin_us, 0.50);
    res_out->snap_read_us = percentile_sorted(trial_snap_read_us, 0.50);
    res_out->throughput_mops = (p50 > 0.0) ? (total_work / p50) : 0.0;

    const char *bname = "SCALAR";
    if (simd_mode == GNO_V92_SIMD_SWAR64) {
        bname = "SWAR64";
    } else if (simd_mode != GNO_V92_SIMD_SCALAR) {
#if defined(__SSE2__)
        bname = "SSE2_128";
#else
        bname = "SWAR64";
#endif
    }
    snprintf(res_out->simd_backend_name, sizeof(res_out->simd_backend_name), "%s", bname);
    return 0;
}

} /* extern "C" */
