/*
 * GPU-Native OS v10.0 (`GNO-V100-PERSISTENT-WAL-CHECKPOINT-OS`):
 * C ABI Bridge for ctypes Runtime, Unlogged Baseline vs Sync-K1 WAL vs
 * Group-Commit K=16 WAL vs Group-Commit K=64 + Incremental Checkpoint/Truncation,
 * Fault Injection + Deterministic ARIES Redo Recovery, CLOCK_THREAD_CPUTIME_ID
 * Timing, Zero-Malloc Verification (`mallinfo2`), and WAL Primitive Self-Tests.
 */

#include "gno_v100_wal_checkpoint_os.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <malloc.h>
#include <time.h>
#include <vector>

struct GnoV100RunResultC {
    /* Live state at end of execution */
    uint64_t live_kv_hash;
    uint64_t live_reg_hash;
    uint64_t live_vm_digest;
    uint64_t live_ipc_xor;
    uint32_t tx_commits;
    uint32_t tx_aborts;

    /* Recovered state after simulated crash + WAL/checkpoint replay */
    uint64_t rec_kv_hash;
    uint64_t rec_reg_hash;
    uint64_t rec_vm_digest;
    uint64_t rec_ipc_xor;

    /* Policy & telemetry */
    uint32_t wal_mode;
    uint32_t group_commit_k;
    uint32_t ckpt_interval_tx;
    uint32_t simd_mode_used;
    uint32_t heap_allocs_during_exec;
    uint32_t dropped_inserts;
    uint32_t fault_injected;
    uint32_t corruption_detected;
    uint32_t torn_frames_detected;
    uint32_t crc_or_magic_errors;
    uint32_t uncommitted_tails_detected;
    uint32_t pad0;

    uint64_t frames_written;
    uint64_t records_logged;
    uint64_t total_wal_bytes_written;
    uint64_t peak_wal_bytes;
    uint64_t wal_bytes_at_crash;
    uint64_t fence_count;
    uint64_t truncations;
    uint64_t bytes_truncated;
    uint64_t checkpoints_taken;
    uint64_t ckpt_kv_restored;
    uint64_t frames_recovered;
    uint64_t records_replayed;
    uint64_t last_valid_lsn;
    uint64_t wal_overflows;

    /* Timing (CLOCK_THREAD_CPUTIME_ID) */
    double   exec_p50_us;
    double   exec_p95_us;
    double   exec_p99_us;
    double   recovery_p50_us;
    double   recovery_p95_us;
    double   throughput_mops;
    double   tx_commit_latency_us;
    char     simd_backend_name[16];
};

static inline uint64_t gno_v100_thread_cpu_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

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

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE>
static void run_single_exec(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    GnoV100WalArena *wal,
    GnoV100CheckpointArena *ckpt
) {
    const uint8_t *v2s = smap->vbucket_to_shard;
    for (uint32_t i = 0u; i < n_ops; i++) {
        const GnoV86Inst &ins = ops[i];
        const uint8_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {
            const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(&st->shards[s], ins, h);
            gno_v100_wal_log_op(wal, ckpt, st, ins, i);
        } else if (oc == GNO_V86_OP_IPC_PUSH) {
            GnoV86Inst ipc_ins = ins;
            ipc_ins.c = i;
            gno_v87_exec_seq_slice(&ipc_ins, 1u, st);
            gno_v100_wal_log_op(wal, ckpt, st, ins, i);
        } else if (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END) {
            gno_v87_exec_seq_slice(&ins, 1u, st);
            gno_v100_wal_log_op(wal, ckpt, st, ins, i);
        } else if (oc == GNO_V86_OP_TX_BEGIN) {
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(ins, smap, st);
        } else if (oc == GNO_V86_OP_TX_COMMIT) {
            const bool was_in_tx = (st->in_tx != 0u);
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(ins, smap, st);
            if (was_in_tx) {
                gno_v100_wal_on_tx_commit(wal, ckpt, st);
            }
        } else if (oc == GNO_V86_OP_TX_ABORT) {
            const bool was_in_tx = (st->in_tx != 0u);
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(ins, smap, st);
            if (was_in_tx) {
                gno_v100_wal_on_tx_abort(wal);
            }
        } else if (oc == GNO_V86_OP_SNAPSHOT) {
            if (st->in_tx != 0u) {
                gno_v100_wal_on_tx_abort(wal);
            }
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(ins, smap, st);
            gno_v100_take_checkpoint(wal, ckpt, st);
        } else if (oc == GNO_V86_OP_CRASH_RECOVER) {
            gno_v100_wal_on_tx_abort(wal);
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(ins, smap, st);
        } else if (oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(ins, smap, st);
            gno_v100_wal_log_op(wal, ckpt, st, ins, i);
        }
    }
    /* Flush any remaining committed group-commit batch (never flushes uncommitted tx_stage!) */
    gno_v100_wal_flush_group(wal);
    gno_v87_finalize_digest(st);
}

static void reset_global_state(
    GnoV86GlobalState *st,
    uint32_t n_shards,
    uint32_t reg_dim,
    uint32_t init_sc,
    uint32_t max_sc,
    size_t ctrl_stride,
    uint32_t undo_cap,
    uint8_t *ctrl_buf,
    GnoV86KvPair *pairs_buf,
    GnoV86Undo *undo_buf
) {
    memset(st, 0, sizeof(GnoV86GlobalState));
    st->n_shards = n_shards;
    st->reg_dim = reg_dim;
    for (uint32_t s = 0u; s < n_shards; s++) {
        uint8_t *c0 = ctrl_buf + static_cast<size_t>(s * 2u) * ctrl_stride;
        uint8_t *c1 = ctrl_buf + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
        memset(c0, 0, static_cast<size_t>(init_sc) + 16u);
        memset(c1, 0, static_cast<size_t>(init_sc) + 16u);
        st->shards[s].buf_ctrl[0] = c0;
        st->shards[s].buf_ctrl[1] = c1;
        st->shards[s].buf_pairs[0] = pairs_buf + static_cast<size_t>(s * 2u) * max_sc;
        st->shards[s].buf_pairs[1] = pairs_buf + static_cast<size_t>(s * 2u + 1u) * max_sc;
        st->shards[s].cap = init_sc;
        st->shards[s].mask = init_sc - 1u;
        st->shards[s].min_cap = init_sc;
        st->shards[s].max_cap = max_sc;
        st->shards[s].peak_cap = init_sc;
        st->shards[s].undo = undo_buf + static_cast<size_t>(s) * undo_cap;
        st->shards[s].undo_cap = undo_cap;
    }
}

extern "C" {

uint32_t gno_v100_test_wal_primitives(uint32_t *passed_out) {
    if (!passed_out) return 1u;
    *passed_out = 0u;

    /* 1. CRC64-ECMA-182 standard test vector: "123456789" -> 0x995DC9BBDF1939FAULL */
    const uint8_t tv[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    const uint64_t got_tv = gno_v100_crc64_ecma(tv, 9u);
    if (got_tv != 0x995DC9BBDF1939FAULL) return 2u;

    /* 2. CRC64-ECMA 1-bit avalanche check across 64 bytes (512 single-bit flips) */
    uint8_t buf64[64];
    for (uint32_t i = 0u; i < 64u; i++) buf64[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    const uint64_t base_crc = gno_v100_crc64_ecma(buf64, 64u);
    uint64_t total_hamming = 0ULL;
    for (uint32_t byte_i = 0u; byte_i < 64u; byte_i++) {
        for (uint32_t bit_i = 0u; bit_i < 8u; bit_i++) {
            buf64[byte_i] ^= static_cast<uint8_t>(1u << bit_i);
            const uint64_t flipped = gno_v100_crc64_ecma(buf64, 64u);
            buf64[byte_i] ^= static_cast<uint8_t>(1u << bit_i);
            if (flipped == base_crc) return 3u;
            total_hamming += static_cast<uint64_t>(__builtin_popcountll(flipped ^ base_crc));
        }
    }
    /* Expect mean Hamming distance ~32 bits (>24 bits safely) */
    if (total_hamming < 512ULL * 24ULL) return 4u;

    /* Set up small 4-shard SwissTable + WAL + Checkpoint for fault/truncation tests */
    const uint32_t n_shards = 4u;
    const uint32_t reg_dim = 16u;
    const uint32_t sc = 256u;
    const size_t ctrl_stride = static_cast<size_t>(sc) + 16u;
    const uint32_t undo_cap = 512u;

    std::vector<uint8_t> ctrl0(n_shards * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs0(n_shards * 2u * sc);
    std::vector<GnoV86Undo> undo0(n_shards * undo_cap);
    std::vector<uint8_t> ctrl1(n_shards * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs1(n_shards * 2u * sc);
    std::vector<GnoV86Undo> undo1(n_shards * undo_cap);

    std::vector<uint8_t> wal_mem(65536u, 0u);
    std::vector<GnoV100WalRecord> tx_stage(256u);
    std::vector<GnoV100WalRecord> gc_stage(256u);
    std::vector<GnoV86KvPair> ckpt_kv(1024u);

    GnoV87ShardMap smap{};
    for (uint32_t vb = 0u; vb < GNO_V87_NUM_VBUCKETS; vb++) {
        smap.vbucket_to_shard[vb] = static_cast<uint8_t>(vb % n_shards);
    }

    /* Build 3 committed TXs (each 4 PUTs) + 1 aborted TX */
    std::vector<GnoV86Inst> ops;
    for (uint32_t tx = 0u; tx < 3u; tx++) {
        ops.push_back(GnoV86Inst{GNO_V86_OP_TX_BEGIN, 0, 0, 0, 0, 0, 0});
        for (uint32_t j = 0u; j < 4u; j++) {
            ops.push_back(GnoV86Inst{GNO_V86_OP_PUT, 0, 0, 0, 100ULL + tx * 10ULL + j, 1000ULL + tx * 100ULL + j, 0});
        }
        ops.push_back(GnoV86Inst{GNO_V86_OP_TX_COMMIT, 0, 0, 0, 0, 0, 0});
    }
    /* Aborted TX that must NEVER appear in WAL */
    ops.push_back(GnoV86Inst{GNO_V86_OP_TX_BEGIN, 0, 0, 0, 0, 0, 0});
    ops.push_back(GnoV86Inst{GNO_V86_OP_PUT, 0, 0, 0, 9999ULL, 424242ULL, 0});
    ops.push_back(GnoV86Inst{GNO_V86_OP_TX_ABORT, 0, 0, 0, 0, 0, 0});

    GnoV86GlobalState st{};
    reset_global_state(&st, n_shards, reg_dim, sc, sc, ctrl_stride, undo_cap, ctrl0.data(), pairs0.data(), undo0.data());

    GnoV100WalArena wal{};
    wal.buf = wal_mem.data();
    wal.buf_cap = wal_mem.size();
    wal.tx_stage = tx_stage.data();
    wal.tx_stage_cap = static_cast<uint32_t>(tx_stage.size());
    wal.gc_stage = gc_stage.data();
    wal.gc_stage_cap = static_cast<uint32_t>(gc_stage.size());
    gno_v100_wal_reset(&wal, GNO_V100_MODE_WAL_SYNC_K1, 1u, 1u << 20, 0u, 0u);

    GnoV100CheckpointArena ckpt{};
    ckpt.kv_entries = ckpt_kv.data();
    ckpt.kv_cap = static_cast<uint32_t>(ckpt_kv.size());
    gno_v100_ckpt_reset(&ckpt, reg_dim);

    run_single_exec<80u, 12u, true, GNO_V92_SIMD_NATIVE>(ops.data(), static_cast<uint32_t>(ops.size()), &smap, &st, &wal, &ckpt);
    if (wal.frames_written != 3ULL || wal.records_logged != 12ULL) return 5u;

    /* Clean recovery must match live digest exactly */
    GnoV86GlobalState st_rec{};
    reset_global_state(&st_rec, n_shards, reg_dim, sc, sc, ctrl_stride, undo_cap, ctrl1.data(), pairs1.data(), undo1.data());
    GnoV100RecoveryStats rstat{};
    gno_v100_wal_recover_and_replay<GNO_V92_SIMD_NATIVE>(&wal, &ckpt, &smap, &st_rec, &rstat);
    if (rstat.corruption_detected != 0u || rstat.frames_recovered != 3ULL || rstat.records_replayed != 12ULL) return 6u;
    if (st_rec.final_kv_hash != st.final_kv_hash || st_rec.final_vm_digest != st.final_vm_digest) return 7u;

    /* 3. Torn-write detection across every cut point inside frame 2 */
    const size_t full_wal_len = wal.write_pos;
    const size_t frame_sz = sizeof(GnoV100WalFrameHeader) + 4u * sizeof(GnoV100WalRecord);
    for (size_t cut = 2u * frame_sz + 1u; cut < 3u * frame_sz; cut++) {
        GnoV100WalArena torn = wal;
        torn.write_pos = cut;
        reset_global_state(&st_rec, n_shards, reg_dim, sc, sc, ctrl_stride, undo_cap, ctrl1.data(), pairs1.data(), undo1.data());
        gno_v100_wal_recover_and_replay<GNO_V92_SIMD_NATIVE>(&torn, &ckpt, &smap, &st_rec, &rstat);
        if (rstat.corruption_detected != 1u || rstat.torn_frames_detected != 1u || rstat.frames_recovered != 2ULL) return 8u;
    }

    /* 4. Silent 1-bit flip rejection in EVERY byte of frame 1 (header + payload) */
    for (size_t b = 0u; b < frame_sz; b++) {
        const size_t pos = frame_sz + b;
        wal_mem[pos] ^= 0x04u;
        reset_global_state(&st_rec, n_shards, reg_dim, sc, sc, ctrl_stride, undo_cap, ctrl1.data(), pairs1.data(), undo1.data());
        gno_v100_wal_recover_and_replay<GNO_V92_SIMD_NATIVE>(&wal, &ckpt, &smap, &st_rec, &rstat);
        wal_mem[pos] ^= 0x04u;
        if (rstat.corruption_detected != 1u || rstat.frames_recovered != 1ULL) return 9u;
    }

    /* 5. Uncommitted TX tail rejection */
    wal.write_pos = full_wal_len;
    if (gno_v100_inject_wal_fault(&wal, GNO_V100_FAULT_UNCOMMITTED_TAIL, 0u, 0u, 0u) != 1u) return 10u;
    reset_global_state(&st_rec, n_shards, reg_dim, sc, sc, ctrl_stride, undo_cap, ctrl1.data(), pairs1.data(), undo1.data());
    gno_v100_wal_recover_and_replay<GNO_V92_SIMD_NATIVE>(&wal, &ckpt, &smap, &st_rec, &rstat);
    if (rstat.corruption_detected != 1u || rstat.uncommitted_tails_detected != 1u ||
        rstat.frames_recovered != 3ULL || st_rec.final_kv_hash != st.final_kv_hash) {
        return 11u;
    }

    /* 6. Checkpoint + WAL truncation + post-checkpoint writes */
    reset_global_state(&st, n_shards, reg_dim, sc, sc, ctrl_stride, undo_cap, ctrl0.data(), pairs0.data(), undo0.data());
    gno_v100_wal_reset(&wal, GNO_V100_MODE_WAL_GC_K64_CKPT, 1u, 1u << 20, 2u, 0u);
    gno_v100_ckpt_reset(&ckpt, reg_dim);
    run_single_exec<80u, 12u, true, GNO_V92_SIMD_NATIVE>(ops.data(), static_cast<uint32_t>(ops.size()), &smap, &st, &wal, &ckpt);
    /* 3 committed TXs with ckpt_interval_tx=2 -> 1 checkpoint after TX 2, only TX 3 (4 records) left in WAL! */
    if (wal.checkpoints_taken != 1ULL || wal.truncations != 1ULL || wal.write_pos != frame_sz) return 12u;
    reset_global_state(&st_rec, n_shards, reg_dim, sc, sc, ctrl_stride, undo_cap, ctrl1.data(), pairs1.data(), undo1.data());
    gno_v100_wal_recover_and_replay<GNO_V92_SIMD_NATIVE>(&wal, &ckpt, &smap, &st_rec, &rstat);
    if (rstat.corruption_detected != 0u || rstat.ckpt_kv_restored != 8ULL ||
        rstat.records_replayed != 4ULL || st_rec.final_kv_hash != st.final_kv_hash) {
        return 13u;
    }

    *passed_out = 1u;
    return 0u;
}

int gno_v100_run_benchmark(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t reg_dim,
    uint32_t n_shards,
    uint32_t init_total_cap,
    uint32_t max_total_cap,
    uint32_t wal_mode,
    uint32_t group_commit_k,
    uint32_t flush_bytes,
    uint32_t ckpt_interval_tx,
    uint32_t commit_fence_cycles,
    uint32_t simd_mode,
    uint32_t simulate_crash,
    uint32_t fault_mode,
    uint32_t fault_frame_idx,
    uint32_t fault_byte_offset,
    uint32_t fault_bit_mask,
    uint32_t n_exec_trials,
    GnoV100RunResultC *res_out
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

    uint32_t init_sc = init_total_cap / n_shards;
    if (init_sc < 256u) init_sc = 256u;
    init_sc = next_pow2_u32(init_sc);
    uint32_t max_sc = max_total_cap / n_shards;
    if (max_sc < init_sc) max_sc = init_sc;
    max_sc = next_pow2_u32(max_sc);

    GnoV90ProbeFeatures feat{};
    GnoV87ShardMap smap{};
    gno_v90_probe_and_build_map(ops, n_ops, n_shards, GNO_V87_REMAP_LPT64, &feat, &smap);

    /* Pre-allocate ALL SwissTable, WAL, Checkpoint, and Recovery buffers ONCE */
    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = needs_undo ? (n_ops + reg_dim + 256u) : 16u;
    std::vector<uint8_t> ctrl_buf(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs_buf(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo_buf(static_cast<size_t>(n_shards) * undo_cap);

    std::vector<uint8_t> rec_ctrl_buf;
    std::vector<GnoV86KvPair> rec_pairs_buf;
    std::vector<GnoV86Undo> rec_undo_buf;
    if (simulate_crash != 0u && wal_mode != GNO_V100_MODE_UNLOGGED) {
        rec_ctrl_buf.assign(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
        rec_pairs_buf.resize(static_cast<size_t>(n_shards) * 2u * max_sc);
        rec_undo_buf.resize(static_cast<size_t>(n_shards) * 16u);
    }

    const size_t wal_buf_cap = static_cast<size_t>(n_ops) * (sizeof(GnoV100WalFrameHeader) + sizeof(GnoV100WalRecord)) + 65536u;
    std::vector<uint8_t> wal_buf(wal_mode == GNO_V100_MODE_UNLOGGED ? 64u : wal_buf_cap, 0u);
    const uint32_t stage_cap = std::max<uint32_t>(4096u, n_ops + 256u);
    std::vector<GnoV100WalRecord> tx_stage_buf(wal_mode == GNO_V100_MODE_UNLOGGED ? 16u : stage_cap);
    std::vector<GnoV100WalRecord> gc_stage_buf(wal_mode == GNO_V100_MODE_UNLOGGED ? 16u : stage_cap);
    const uint32_t ckpt_kv_cap = std::max<uint32_t>(1024u, n_shards * max_sc);
    std::vector<GnoV86KvPair> ckpt_kv_buf(wal_mode == GNO_V100_MODE_UNLOGGED ? 16u : ckpt_kv_cap);

    GnoV100WalArena wal{};
    wal.buf = wal_buf.data();
    wal.buf_cap = wal_buf.size();
    wal.tx_stage = tx_stage_buf.data();
    wal.tx_stage_cap = static_cast<uint32_t>(tx_stage_buf.size());
    wal.gc_stage = gc_stage_buf.data();
    wal.gc_stage_cap = static_cast<uint32_t>(gc_stage_buf.size());

    GnoV100CheckpointArena ckpt{};
    ckpt.kv_entries = ckpt_kv_buf.data();
    ckpt.kv_cap = static_cast<uint32_t>(ckpt_kv_buf.size());

    std::vector<double> trial_exec_us;
    std::vector<double> trial_rec_us;
    trial_exec_us.reserve(n_exec_trials);
    trial_rec_us.reserve(n_exec_trials);

    GnoV86GlobalState last_st{};
    GnoV86GlobalState last_rec_st{};
    GnoV100WalArena last_wal{};
    GnoV100RecoveryStats last_rstat{};
    uint32_t last_fault_injected = 0u;
    uint64_t last_wal_bytes_at_crash = 0ULL;
    uint32_t heap_allocs_total = 0u;

    const uint32_t warmup = (n_exec_trials >= 3u) ? 1u : 0u;
    for (uint32_t t = 0u; t < n_exec_trials + warmup; t++) {
        GnoV86GlobalState st{};
        reset_global_state(&st, n_shards, reg_dim, init_sc, max_sc, ctrl_stride, undo_cap, ctrl_buf.data(), pairs_buf.data(), undo_buf.data());
        gno_v100_wal_reset(&wal, wal_mode, group_commit_k, flush_bytes, ckpt_interval_tx, commit_fence_cycles);
        gno_v100_ckpt_reset(&ckpt, reg_dim);

        const struct mallinfo2 mi_before = mallinfo2();
        const uint64_t t0 = gno_v100_thread_cpu_ns();

        if (needs_undo) {
            if (simd_mode == GNO_V92_SIMD_SCALAR) {
                run_single_exec<80u, 12u, true, GNO_V92_SIMD_SCALAR>(ops, n_ops, &smap, &st, &wal, &ckpt);
            } else if (simd_mode == GNO_V92_SIMD_SWAR64) {
                run_single_exec<80u, 12u, true, GNO_V92_SIMD_SWAR64>(ops, n_ops, &smap, &st, &wal, &ckpt);
            } else {
                run_single_exec<80u, 12u, true, GNO_V92_SIMD_NATIVE>(ops, n_ops, &smap, &st, &wal, &ckpt);
            }
        } else {
            if (simd_mode == GNO_V92_SIMD_SCALAR) {
                run_single_exec<80u, 12u, false, GNO_V92_SIMD_SCALAR>(ops, n_ops, &smap, &st, &wal, &ckpt);
            } else if (simd_mode == GNO_V92_SIMD_SWAR64) {
                run_single_exec<80u, 12u, false, GNO_V92_SIMD_SWAR64>(ops, n_ops, &smap, &st, &wal, &ckpt);
            } else {
                run_single_exec<80u, 12u, false, GNO_V92_SIMD_NATIVE>(ops, n_ops, &smap, &st, &wal, &ckpt);
            }
        }

        const uint64_t t1 = gno_v100_thread_cpu_ns();
        const struct mallinfo2 mi_after = mallinfo2();
        if (mi_after.uordblks > mi_before.uordblks) {
            heap_allocs_total++;
        }

        double rec_us = 0.0;
        GnoV86GlobalState st_rec{};
        GnoV100RecoveryStats rstat{};
        uint32_t f_inj = 0u;
        uint64_t w_at_crash = static_cast<uint64_t>(wal.write_pos);

        if (simulate_crash != 0u && wal_mode != GNO_V100_MODE_UNLOGGED) {
            f_inj = gno_v100_inject_wal_fault(&wal, fault_mode, fault_frame_idx, fault_byte_offset, fault_bit_mask);
            w_at_crash = static_cast<uint64_t>(wal.write_pos);
            reset_global_state(&st_rec, n_shards, reg_dim, init_sc, max_sc, ctrl_stride, 16u, rec_ctrl_buf.data(), rec_pairs_buf.data(), rec_undo_buf.data());

            const struct mallinfo2 mi_r0 = mallinfo2();
            const uint64_t r0 = gno_v100_thread_cpu_ns();
            if (simd_mode == GNO_V92_SIMD_SCALAR) {
                gno_v100_wal_recover_and_replay<GNO_V92_SIMD_SCALAR>(&wal, &ckpt, &smap, &st_rec, &rstat);
            } else if (simd_mode == GNO_V92_SIMD_SWAR64) {
                gno_v100_wal_recover_and_replay<GNO_V92_SIMD_SWAR64>(&wal, &ckpt, &smap, &st_rec, &rstat);
            } else {
                gno_v100_wal_recover_and_replay<GNO_V92_SIMD_NATIVE>(&wal, &ckpt, &smap, &st_rec, &rstat);
            }
            const uint64_t r1 = gno_v100_thread_cpu_ns();
            const struct mallinfo2 mi_r1 = mallinfo2();
            if (mi_r1.uordblks > mi_r0.uordblks) {
                heap_allocs_total++;
            }
            rec_us = static_cast<double>(r1 - r0) / 1000.0;
        } else {
            st_rec = st;
        }

        if (t >= warmup) {
            trial_exec_us.push_back(static_cast<double>(t1 - t0) / 1000.0);
            trial_rec_us.push_back(rec_us);
        }
        last_st = st;
        last_rec_st = st_rec;
        last_wal = wal;
        last_rstat = rstat;
        last_fault_injected = f_inj;
        last_wal_bytes_at_crash = w_at_crash;
    }

    std::sort(trial_exec_us.begin(), trial_exec_us.end());
    std::sort(trial_rec_us.begin(), trial_rec_us.end());

    memset(res_out, 0, sizeof(GnoV100RunResultC));
    res_out->live_kv_hash = last_st.final_kv_hash;
    res_out->live_reg_hash = last_st.final_reg_hash;
    res_out->live_vm_digest = last_st.final_vm_digest;
    res_out->live_ipc_xor = last_st.ipc_xor;
    res_out->tx_commits = last_st.tx_commits;
    res_out->tx_aborts = last_st.tx_aborts;

    res_out->rec_kv_hash = last_rec_st.final_kv_hash;
    res_out->rec_reg_hash = last_rec_st.final_reg_hash;
    res_out->rec_vm_digest = last_rec_st.final_vm_digest;
    res_out->rec_ipc_xor = last_rec_st.ipc_xor;

    res_out->wal_mode = wal_mode;
    res_out->group_commit_k = (group_commit_k == 0u) ? 1u : group_commit_k;
    res_out->ckpt_interval_tx = ckpt_interval_tx;
    res_out->simd_mode_used = simd_mode;
    res_out->heap_allocs_during_exec = heap_allocs_total;
    uint32_t dropped = 0u;
    for (uint32_t s = 0u; s < n_shards; s++) dropped += last_st.shards[s].dropped_inserts;
    res_out->dropped_inserts = dropped;
    res_out->fault_injected = last_fault_injected;
    res_out->corruption_detected = last_rstat.corruption_detected;
    res_out->torn_frames_detected = last_rstat.torn_frames_detected;
    res_out->crc_or_magic_errors = last_rstat.crc_or_magic_errors;
    res_out->uncommitted_tails_detected = last_rstat.uncommitted_tails_detected;

    res_out->frames_written = last_wal.frames_written;
    res_out->records_logged = last_wal.records_logged;
    res_out->total_wal_bytes_written = last_wal.total_wal_bytes_written;
    res_out->peak_wal_bytes = last_wal.peak_wal_bytes;
    res_out->wal_bytes_at_crash = last_wal_bytes_at_crash;
    res_out->fence_count = last_wal.fence_count;
    res_out->truncations = last_wal.truncations;
    res_out->bytes_truncated = last_wal.bytes_truncated;
    res_out->checkpoints_taken = last_wal.checkpoints_taken;
    res_out->ckpt_kv_restored = last_rstat.ckpt_kv_restored;
    res_out->frames_recovered = last_rstat.frames_recovered;
    res_out->records_replayed = last_rstat.records_replayed;
    res_out->last_valid_lsn = last_rstat.last_valid_lsn;
    res_out->wal_overflows = last_wal.wal_overflows;

    res_out->exec_p50_us = percentile_sorted(trial_exec_us, 0.50);
    res_out->exec_p95_us = percentile_sorted(trial_exec_us, 0.95);
    res_out->exec_p99_us = percentile_sorted(trial_exec_us, 0.99);
    res_out->recovery_p50_us = percentile_sorted(trial_rec_us, 0.50);
    res_out->recovery_p95_us = percentile_sorted(trial_rec_us, 0.95);
    res_out->throughput_mops = (res_out->exec_p50_us > 0.0)
        ? (static_cast<double>(n_ops) / res_out->exec_p50_us)
        : 0.0;
    const uint64_t denom_tx = (last_st.tx_commits > 0u) ? static_cast<uint64_t>(last_st.tx_commits)
                                                        : std::max<uint64_t>(1ULL, last_wal.tx_seq);
    res_out->tx_commit_latency_us = res_out->exec_p50_us / static_cast<double>(denom_tx);

    const char *bname = "SCALAR";
    if (simd_mode == GNO_V92_SIMD_SWAR64) {
        bname = "SWAR64";
    } else if (simd_mode == GNO_V92_SIMD_SSE2_128) {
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
