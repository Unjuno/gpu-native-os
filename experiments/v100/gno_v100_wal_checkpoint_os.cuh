#ifndef GNO_V100_WAL_CHECKPOINT_OS_CUH
#define GNO_V100_WAL_CHECKPOINT_OS_CUH

/*
 * GPU-Native OS v10.0 (`GNO-V100-PERSISTENT-WAL-CHECKPOINT-OS`):
 *   Zero-Malloc Binary Write-Ahead Log (WAL) & Checkpoint Durability Engine
 *   cleanly layered on top of v9.2's 16-lane hardware SIMD SwissTable:
 *     1. Pre-Allocated Zero-Malloc Binary WAL Arena (`GnoV100WalArena`) +
 *        CRC64-ECMA-182 Integrity (reflected polynomial `0xC96C5795D7870F42ULL`,
 *        standard check value for "123456789" == `0x995DC9BBDF1939FAULL`).
 *     2. Group-Commit Batching (`group_commit_k`, `flush_bytes`) amortizing
 *        frame header + CRC64 + durability fence across K committed transactions.
 *     3. Incremental Checkpoint (`GnoV100CheckpointArena`) + WAL Truncation
 *        bounding active WAL bytes and reducing crash recovery to O(ops_since_ckpt).
 *     4. Deterministic Crash, Torn-Write, Silent Bit-Flip, and Uncommitted-TX-Tail
 *        Fault Injection + ARIES-Style Redo Recovery (`gno_v100_wal_recover_and_replay`).
 *     5. Dual-Target CUDA SM80/SM90 CRC64 Frame Verification & Parallel WAL Staging
 *        Kernels (`#ifdef __CUDACC__`) + Host C++17 (`-Wall -Wextra -Werror`).
 */

#include "../v92/gno_v92_simd_swisstable_os.cuh"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

static constexpr uint32_t GNO_V100_MODE_UNLOGGED        = 0u;
static constexpr uint32_t GNO_V100_MODE_WAL_SYNC_K1     = 1u;
static constexpr uint32_t GNO_V100_MODE_WAL_GC_K16      = 2u;
static constexpr uint32_t GNO_V100_MODE_WAL_GC_K64_CKPT = 3u;

static constexpr uint32_t GNO_V100_WAL_MAGIC             = 0x31574E47u; /* "GNW1" */
static constexpr uint32_t GNO_V100_WAL_MAGIC_UNCOMMITTED = 0x55574E47u; /* "GNWU" */

static constexpr uint32_t GNO_V100_FAULT_NONE             = 0u;
static constexpr uint32_t GNO_V100_FAULT_TORN_WRITE       = 1u;
static constexpr uint32_t GNO_V100_FAULT_BITFLIP_HEADER   = 2u;
static constexpr uint32_t GNO_V100_FAULT_BITFLIP_PAYLOAD  = 3u;
static constexpr uint32_t GNO_V100_FAULT_UNCOMMITTED_TAIL = 4u;

static constexpr uint64_t GNO_V100_CRC64_ECMA_POLY_REF = 0xC96C5795D7870F42ULL;

/* ============================================================================
 * 1. CRC64-ECMA-182 (Reflected, 0xC96C5795D7870F42ULL, Init=~0, XorOut=~0)
 * ============================================================================ */

struct GnoV100Crc64Table {
    uint64_t t[8][256];
    constexpr GnoV100Crc64Table() : t{} {
        for (uint32_t i = 0u; i < 256u; i++) {
            uint64_t c = static_cast<uint64_t>(i);
            for (uint32_t b = 0u; b < 8u; b++) {
                if (c & 1ULL) {
                    c = (c >> 1) ^ GNO_V100_CRC64_ECMA_POLY_REF;
                } else {
                    c >>= 1;
                }
            }
            t[0][i] = c;
        }
        for (uint32_t s = 1u; s < 8u; s++) {
            for (uint32_t i = 0u; i < 256u; i++) {
                const uint64_t prev = t[s - 1u][i];
                t[s][i] = t[0][prev & 0xFFULL] ^ (prev >> 8);
            }
        }
    }
};

static constexpr GnoV100Crc64Table GNO_V100_CRC64_LUT{};

GNO86_HD uint64_t gno_v100_crc64_update(uint64_t crc, const uint8_t *data, size_t len) {
#if defined(__CUDA_ARCH__)
    for (size_t i = 0u; i < len; i++) {
        crc ^= static_cast<uint64_t>(data[i]);
        for (uint32_t b = 0u; b < 8u; b++) {
            const uint64_t mask = -(crc & 1ULL);
            crc = (crc >> 1) ^ (GNO_V100_CRC64_ECMA_POLY_REF & mask);
        }
    }
    return crc;
#else
    size_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        memcpy(&w, data + i, 8u);
        crc ^= w;
        crc = GNO_V100_CRC64_LUT.t[7][crc & 0xFFULL] ^
              GNO_V100_CRC64_LUT.t[6][(crc >> 8) & 0xFFULL] ^
              GNO_V100_CRC64_LUT.t[5][(crc >> 16) & 0xFFULL] ^
              GNO_V100_CRC64_LUT.t[4][(crc >> 24) & 0xFFULL] ^
              GNO_V100_CRC64_LUT.t[3][(crc >> 32) & 0xFFULL] ^
              GNO_V100_CRC64_LUT.t[2][(crc >> 40) & 0xFFULL] ^
              GNO_V100_CRC64_LUT.t[1][(crc >> 48) & 0xFFULL] ^
              GNO_V100_CRC64_LUT.t[0][(crc >> 56) & 0xFFULL];
        i += 8u;
    }
    while (i < len) {
        const uint8_t idx = static_cast<uint8_t>((crc ^ static_cast<uint64_t>(data[i])) & 0xFFULL);
        crc = GNO_V100_CRC64_LUT.t[0][idx] ^ (crc >> 8);
        i++;
    }
    return crc;
#endif
}

GNO86_HD uint64_t gno_v100_crc64_ecma(const uint8_t *data, size_t len) {
    return ~gno_v100_crc64_update(~0ULL, data, len);
}

/* ============================================================================
 * 2. Compact Binary WAL Frame Header (48 B) & Record (32 B)
 * ============================================================================ */

struct GnoV100WalFrameHeader {
    uint32_t magic;          /* GNO_V100_WAL_MAGIC */
    uint32_t n_records;      /* Number of GnoV100WalRecord entries */
    uint64_t lsn_start;      /* First LSN in this frame (1-based) */
    uint64_t lsn_end;        /* Last LSN in this frame (inclusive) */
    uint32_t payload_bytes;  /* n_records * sizeof(GnoV100WalRecord) */
    uint32_t epoch;          /* Monotonic checkpoint epoch */
    uint64_t tx_id_end;      /* Last committed tx_seq in this frame */
    uint64_t crc64;          /* CRC64-ECMA over header[0..40) + payload[0..payload_bytes) */
};

struct GnoV100WalRecord {
    uint8_t  op;
    uint8_t  a;
    uint8_t  b;
    uint8_t  flags;
    uint32_t c;
    uint64_t key;
    uint64_t val;
    uint64_t aux;
};

static_assert(sizeof(GnoV100WalFrameHeader) == 48u, "GnoV100WalFrameHeader must be 48 bytes");
static_assert(offsetof(GnoV100WalFrameHeader, crc64) == 40u, "crc64 must be at offset 40");
static_assert(sizeof(GnoV100WalRecord) == 32u, "GnoV100WalRecord must be 32 bytes");

GNO86_HD uint64_t gno_v100_frame_crc64(const GnoV100WalFrameHeader &hdr, const uint8_t *payload) {
    uint64_t crc = ~0ULL;
    crc = gno_v100_crc64_update(crc, reinterpret_cast<const uint8_t *>(&hdr), offsetof(GnoV100WalFrameHeader, crc64));
    if (hdr.payload_bytes > 0u && payload != nullptr) {
        crc = gno_v100_crc64_update(crc, payload, static_cast<size_t>(hdr.payload_bytes));
    }
    return ~crc;
}

/* ============================================================================
 * 3. Pre-Allocated Zero-Malloc WAL & Checkpoint Arenas
 * ============================================================================ */

struct GnoV100WalArena {
    uint8_t          *buf;
    size_t            buf_cap;
    size_t            write_pos;

    GnoV100WalRecord *tx_stage;
    uint32_t          tx_stage_cap;
    uint32_t          tx_stage_len;

    GnoV100WalRecord *gc_stage;
    uint32_t          gc_stage_cap;
    uint32_t          gc_stage_len;
    uint32_t          gc_tx_count;

    /* Policy / Config */
    uint32_t          wal_mode;
    uint32_t          group_commit_k;
    uint32_t          flush_bytes;
    uint32_t          ckpt_interval_tx;
    uint32_t          commit_fence_cycles;

    /* Monotonic LSN / Epoch / Telemetry */
    uint64_t          next_lsn;
    uint64_t          committed_lsn;
    uint64_t          tx_seq;
    uint32_t          epoch;
    uint32_t          tx_since_ckpt;

    uint64_t          frames_written;
    uint64_t          records_logged;
    uint64_t          total_wal_bytes_written;
    uint64_t          peak_wal_bytes;
    uint64_t          fence_count;
    uint64_t          truncations;
    uint64_t          bytes_truncated;
    uint64_t          wal_overflows;
    uint64_t          checkpoints_taken;
    uint64_t          ckpt_kv_entries_written;
};

struct GnoV100CheckpointArena {
    GnoV86KvPair *kv_entries;
    uint32_t      kv_cap;
    uint32_t      kv_count;
    uint32_t      reg_dim;
    uint32_t      ckpt_epoch;
    uint32_t      valid;
    uint32_t      ckpt_overflows;
    uint64_t      regs[GNO_V86_MAX_REG_DIM];
    uint64_t      ipc_xor;
    uint64_t      ckpt_lsn;
};

struct GnoV100RecoveryStats {
    uint64_t frames_recovered;
    uint64_t records_replayed;
    uint64_t ckpt_kv_restored;
    uint64_t last_valid_lsn;
    uint32_t corruption_detected;
    uint32_t torn_frames_detected;
    uint32_t crc_or_magic_errors;
    uint32_t uncommitted_tails_detected;
};

static inline void gno_v100_wal_reset(
    GnoV100WalArena *wal,
    uint32_t wal_mode,
    uint32_t group_commit_k,
    uint32_t flush_bytes,
    uint32_t ckpt_interval_tx,
    uint32_t commit_fence_cycles
) {
    wal->write_pos = 0u;
    wal->tx_stage_len = 0u;
    wal->gc_stage_len = 0u;
    wal->gc_tx_count = 0u;
    wal->wal_mode = wal_mode;
    wal->group_commit_k = (group_commit_k == 0u) ? 1u : group_commit_k;
    wal->flush_bytes = (flush_bytes == 0u) ? (1u << 20) : flush_bytes;
    wal->ckpt_interval_tx = ckpt_interval_tx;
    wal->commit_fence_cycles = commit_fence_cycles;
    wal->next_lsn = 1ULL;
    wal->committed_lsn = 0ULL;
    wal->tx_seq = 0ULL;
    wal->epoch = 1u;
    wal->tx_since_ckpt = 0u;
    wal->frames_written = 0ULL;
    wal->records_logged = 0ULL;
    wal->total_wal_bytes_written = 0ULL;
    wal->peak_wal_bytes = 0ULL;
    wal->fence_count = 0ULL;
    wal->truncations = 0ULL;
    wal->bytes_truncated = 0ULL;
    wal->wal_overflows = 0ULL;
    wal->checkpoints_taken = 0ULL;
    wal->ckpt_kv_entries_written = 0ULL;
}

static inline void gno_v100_ckpt_reset(GnoV100CheckpointArena *ckpt, uint32_t reg_dim) {
    ckpt->kv_count = 0u;
    ckpt->reg_dim = reg_dim;
    ckpt->ckpt_epoch = 0u;
    ckpt->valid = 0u;
    ckpt->ckpt_overflows = 0u;
    memset(ckpt->regs, 0, sizeof(ckpt->regs));
    ckpt->ipc_xor = 0ULL;
    ckpt->ckpt_lsn = 0ULL;
}

/* ============================================================================
 * 4. Simulated Durability Fence & Group-Commit Frame Flushing
 * ============================================================================ */

GNO86_HD void gno_v100_durability_fence(uint32_t fence_cycles) {
#if defined(__CUDA_ARCH__)
    __threadfence_system();
    (void)fence_cycles;
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (fence_cycles > 0u) {
        volatile uint64_t sink = 0x9E3779B97F4A7C15ULL;
        for (uint32_t i = 0u; i < fence_cycles; i++) {
            sink = (sink * 6364136223846793005ULL) + 1442695040888963407ULL;
        }
        (void)sink;
    }
#endif
}

static inline void gno_v100_wal_flush_group(GnoV100WalArena *wal) {
    if (wal->wal_mode == GNO_V100_MODE_UNLOGGED || wal->gc_stage_len == 0u) {
        return;
    }
    const uint32_t n_rec = wal->gc_stage_len;
    const uint32_t payload_bytes = n_rec * static_cast<uint32_t>(sizeof(GnoV100WalRecord));
    const size_t frame_bytes = sizeof(GnoV100WalFrameHeader) + static_cast<size_t>(payload_bytes);

    if (wal->write_pos + frame_bytes > wal->buf_cap) {
        wal->wal_overflows++;
        wal->gc_stage_len = 0u;
        wal->gc_tx_count = 0u;
        return;
    }

    GnoV100WalFrameHeader hdr{};
    hdr.magic = GNO_V100_WAL_MAGIC;
    hdr.n_records = n_rec;
    hdr.lsn_start = wal->next_lsn;
    hdr.lsn_end = wal->next_lsn + static_cast<uint64_t>(n_rec) - 1ULL;
    hdr.payload_bytes = payload_bytes;
    hdr.epoch = wal->epoch;
    hdr.tx_id_end = wal->tx_seq;
    hdr.crc64 = gno_v100_frame_crc64(hdr, reinterpret_cast<const uint8_t *>(wal->gc_stage));

    uint8_t *dst = wal->buf + wal->write_pos;
    memcpy(dst, &hdr, sizeof(GnoV100WalFrameHeader));
    memcpy(dst + sizeof(GnoV100WalFrameHeader), wal->gc_stage, static_cast<size_t>(payload_bytes));

    wal->write_pos += frame_bytes;
    wal->next_lsn += static_cast<uint64_t>(n_rec);
    wal->committed_lsn = hdr.lsn_end;
    wal->frames_written++;
    wal->records_logged += static_cast<uint64_t>(n_rec);
    wal->total_wal_bytes_written += static_cast<uint64_t>(frame_bytes);
    if (static_cast<uint64_t>(wal->write_pos) > wal->peak_wal_bytes) {
        wal->peak_wal_bytes = static_cast<uint64_t>(wal->write_pos);
    }

    wal->gc_stage_len = 0u;
    wal->gc_tx_count = 0u;

    gno_v100_durability_fence(wal->commit_fence_cycles);
    wal->fence_count++;
}

/* ============================================================================
 * 5. Incremental Checkpoint Snapshot + WAL Truncation
 * ============================================================================ */

static inline void gno_v100_take_checkpoint(
    GnoV100WalArena *wal,
    GnoV100CheckpointArena *ckpt,
    const GnoV86GlobalState *st
) {
    if (!ckpt || wal->wal_mode == GNO_V100_MODE_UNLOGGED || st->in_tx) {
        return;
    }
    /* Ensure all committed records up to this point are flushed first */
    gno_v100_wal_flush_group(wal);

    uint32_t cnt = 0u;
    for (uint32_t s = 0u; s < st->n_shards; s++) {
        const GnoV86ShardState &sh = st->shards[s];
        const uint8_t ab = sh.active_buf;
        const uint8_t *ctrl = sh.buf_ctrl[ab];
        const GnoV86KvPair *pairs = sh.buf_pairs[ab];
        for (uint32_t idx = 0u; idx < sh.cap; idx++) {
            if ((ctrl[idx] & 0x80u) != 0u) {
                if (cnt < ckpt->kv_cap) {
                    ckpt->kv_entries[cnt++] = pairs[idx];
                } else {
                    ckpt->ckpt_overflows++;
                }
            }
        }
    }
    ckpt->kv_count = cnt;
    ckpt->reg_dim = st->reg_dim;
    for (uint32_t r = 0u; r < st->reg_dim && r < GNO_V86_MAX_REG_DIM; r++) {
        ckpt->regs[r] = st->regs[r];
    }
    ckpt->ipc_xor = st->ipc_xor;
    ckpt->ckpt_lsn = wal->committed_lsn;
    ckpt->ckpt_epoch = wal->epoch;
    ckpt->valid = 1u;

    /* Truncate active WAL ring now that live state is durably checkpointed */
    wal->bytes_truncated += static_cast<uint64_t>(wal->write_pos);
    wal->write_pos = 0u;
    wal->truncations++;
    wal->epoch++;
    wal->tx_since_ckpt = 0u;
    wal->checkpoints_taken++;
    wal->ckpt_kv_entries_written += static_cast<uint64_t>(cnt);
}

/* ============================================================================
 * 6. WAL Record Logging Hooks (TX Staging + Group-Commit + Checkpoint)
 * ============================================================================ */

static inline bool gno_v100_is_mutating_op(uint8_t oc) {
    return (oc == GNO_V86_OP_PUT ||
            oc == GNO_V86_OP_ADD ||
            oc == GNO_V86_OP_CAS ||
            oc == GNO_V86_OP_DEL ||
            oc == GNO_V86_OP_IPC_PUSH ||
            (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END) ||
            oc == GNO_V86_OP_BRIDGE_H2R ||
            oc == GNO_V86_OP_BRIDGE_R2K);
}

static inline GnoV100WalRecord gno_v100_make_record(const GnoV86Inst &ins, uint32_t op_idx) {
    GnoV100WalRecord rec{};
    rec.op = ins.op;
    rec.a = ins.a;
    rec.b = ins.b;
    rec.flags = 0u;
    rec.c = (ins.op == GNO_V86_OP_IPC_PUSH) ? op_idx : ins.c;
    rec.key = ins.key_or_coeff;
    rec.val = ins.val_or_imm;
    rec.aux = ins.aux;
    return rec;
}

static inline void gno_v100_wal_log_op(
    GnoV100WalArena *wal,
    GnoV100CheckpointArena *ckpt,
    const GnoV86GlobalState *st,
    const GnoV86Inst &ins,
    uint32_t op_idx
) {
    if (wal->wal_mode == GNO_V100_MODE_UNLOGGED) return;
    if (!gno_v100_is_mutating_op(ins.op)) return;

    const GnoV100WalRecord rec = gno_v100_make_record(ins, op_idx);
    if (st->in_tx) {
        if (wal->tx_stage_len < wal->tx_stage_cap) {
            wal->tx_stage[wal->tx_stage_len++] = rec;
        } else {
            wal->wal_overflows++;
        }
        return;
    }

    /* Auto-commit operation outside TX */
    if (wal->gc_stage_len + 1u > wal->gc_stage_cap) {
        gno_v100_wal_flush_group(wal);
    }
    if (wal->gc_stage_len < wal->gc_stage_cap) {
        wal->gc_stage[wal->gc_stage_len++] = rec;
    } else {
        wal->wal_overflows++;
    }
    wal->gc_tx_count++;
    wal->tx_seq++;
    wal->tx_since_ckpt++;

    if (wal->gc_tx_count >= wal->group_commit_k ||
        wal->gc_stage_len * static_cast<uint32_t>(sizeof(GnoV100WalRecord)) >= wal->flush_bytes) {
        gno_v100_wal_flush_group(wal);
    }
    if (ckpt && wal->ckpt_interval_tx > 0u && wal->tx_since_ckpt >= wal->ckpt_interval_tx) {
        gno_v100_take_checkpoint(wal, ckpt, st);
    }
}

static inline void gno_v100_wal_on_tx_commit(
    GnoV100WalArena *wal,
    GnoV100CheckpointArena *ckpt,
    const GnoV86GlobalState *st
) {
    if (wal->wal_mode == GNO_V100_MODE_UNLOGGED) return;

    wal->tx_seq++;
    wal->tx_since_ckpt++;

    const uint32_t n_tx = wal->tx_stage_len;
    if (n_tx > 0u) {
        if (wal->gc_stage_len + n_tx > wal->gc_stage_cap) {
            gno_v100_wal_flush_group(wal);
        }
        if (n_tx <= wal->gc_stage_cap) {
            memcpy(wal->gc_stage + wal->gc_stage_len, wal->tx_stage, static_cast<size_t>(n_tx) * sizeof(GnoV100WalRecord));
            wal->gc_stage_len += n_tx;
            wal->gc_tx_count++;
        } else {
            /* Single TX larger than gc_stage_cap: flush in chunks */
            uint32_t off = 0u;
            while (off < n_tx) {
                uint32_t chunk = (n_tx - off < wal->gc_stage_cap) ? (n_tx - off) : wal->gc_stage_cap;
                memcpy(wal->gc_stage, wal->tx_stage + off, static_cast<size_t>(chunk) * sizeof(GnoV100WalRecord));
                wal->gc_stage_len = chunk;
                wal->gc_tx_count = 1u;
                gno_v100_wal_flush_group(wal);
                off += chunk;
            }
        }
        wal->tx_stage_len = 0u;

        if (wal->gc_stage_len > 0u &&
            (wal->gc_tx_count >= wal->group_commit_k ||
             wal->gc_stage_len * static_cast<uint32_t>(sizeof(GnoV100WalRecord)) >= wal->flush_bytes)) {
            gno_v100_wal_flush_group(wal);
        }
    }

    if (ckpt && wal->ckpt_interval_tx > 0u && wal->tx_since_ckpt >= wal->ckpt_interval_tx) {
        gno_v100_take_checkpoint(wal, ckpt, st);
    }
}

static inline void gno_v100_wal_on_tx_abort(GnoV100WalArena *wal) {
    /* Discard staged uncommitted records cleanly — never enters durable WAL */
    wal->tx_stage_len = 0u;
}

/* ============================================================================
 * 7. Deterministic Crash / Torn-Write / Silent Bit-Flip Fault Injection
 * ============================================================================ */

static inline uint32_t gno_v100_inject_wal_fault(
    GnoV100WalArena *wal,
    uint32_t fault_mode,
    uint32_t fault_frame_idx,
    uint32_t fault_byte_offset,
    uint32_t fault_bit_mask
) {
    if (fault_mode == GNO_V100_FAULT_NONE) return 0u;

    if (fault_mode == GNO_V100_FAULT_UNCOMMITTED_TAIL) {
        const size_t tail_bytes = sizeof(GnoV100WalFrameHeader) + sizeof(GnoV100WalRecord);
        if (wal->write_pos + tail_bytes > wal->buf_cap) return 0u;
        GnoV100WalFrameHeader hdr{};
        hdr.magic = GNO_V100_WAL_MAGIC_UNCOMMITTED;
        hdr.n_records = 1u;
        hdr.lsn_start = wal->next_lsn;
        hdr.lsn_end = wal->next_lsn;
        hdr.payload_bytes = static_cast<uint32_t>(sizeof(GnoV100WalRecord));
        hdr.epoch = wal->epoch;
        hdr.tx_id_end = wal->tx_seq + 1ULL;
        GnoV100WalRecord dummy{};
        dummy.op = GNO_V86_OP_PUT;
        dummy.key = 0xDEADBEEFULL;
        dummy.val = 0xBAD0C0DEULL;
        hdr.crc64 = gno_v100_frame_crc64(hdr, reinterpret_cast<const uint8_t *>(&dummy));
        memcpy(wal->buf + wal->write_pos, &hdr, sizeof(GnoV100WalFrameHeader));
        memcpy(wal->buf + wal->write_pos + sizeof(GnoV100WalFrameHeader), &dummy, sizeof(GnoV100WalRecord));
        wal->write_pos += tail_bytes;
        return 1u;
    }

    /* Walk existing valid frames to locate target frame */
    uint32_t n_frames = 0u;
    size_t target_off = 0u;
    size_t target_total = 0u;
    uint32_t target_payload = 0u;
    bool found_exact = false;

    size_t pos = 0u;
    while (pos + sizeof(GnoV100WalFrameHeader) <= wal->write_pos) {
        GnoV100WalFrameHeader hdr{};
        memcpy(&hdr, wal->buf + pos, sizeof(GnoV100WalFrameHeader));
        const size_t flen = sizeof(GnoV100WalFrameHeader) + static_cast<size_t>(hdr.payload_bytes);
        if (hdr.magic != GNO_V100_WAL_MAGIC || pos + flen > wal->write_pos) break;
        if (!found_exact) {
            target_off = pos;
            target_total = flen;
            target_payload = hdr.payload_bytes;
            if (n_frames == fault_frame_idx) found_exact = true;
        }
        n_frames++;
        pos += flen;
    }
    if (n_frames == 0u || target_total <= 1u) return 0u;

    const uint8_t mask = static_cast<uint8_t>((fault_bit_mask & 0xFFu) ? (fault_bit_mask & 0xFFu) : 0x01u);

    if (fault_mode == GNO_V100_FAULT_TORN_WRITE) {
        const size_t cut = target_off + 1u + (static_cast<size_t>(fault_byte_offset) % (target_total - 1u));
        wal->write_pos = cut;
        return 1u;
    }
    if (fault_mode == GNO_V100_FAULT_BITFLIP_HEADER) {
        const size_t bpos = target_off + (static_cast<size_t>(fault_byte_offset) % sizeof(GnoV100WalFrameHeader));
        wal->buf[bpos] ^= mask;
        return 1u;
    }
    if (fault_mode == GNO_V100_FAULT_BITFLIP_PAYLOAD) {
        if (target_payload == 0u) {
            const size_t bpos = target_off + (static_cast<size_t>(fault_byte_offset) % sizeof(GnoV100WalFrameHeader));
            wal->buf[bpos] ^= mask;
        } else {
            const size_t bpos = target_off + sizeof(GnoV100WalFrameHeader) +
                                (static_cast<size_t>(fault_byte_offset) % static_cast<size_t>(target_payload));
            wal->buf[bpos] ^= mask;
        }
        return 1u;
    }
    return 0u;
}

/* ============================================================================
 * 8. Deterministic ARIES-Style Redo Recovery (`gno_v100_wal_recover_and_replay`)
 * ============================================================================ */

template <uint32_t SIMD_MODE>
static inline void gno_v100_replay_record(
    const GnoV100WalRecord &rec,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st
) {
    GnoV86Inst ins{};
    ins.op = rec.op;
    ins.a = rec.a;
    ins.b = rec.b;
    ins.c = rec.c;
    ins.key_or_coeff = rec.key;
    ins.val_or_imm = rec.val;
    ins.aux = rec.aux;

    const uint8_t oc = ins.op;
    if (oc <= GNO_V86_OP_DEL) {
        const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
        const uint32_t s = static_cast<uint32_t>(smap->vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
        gno_v92_shard_op_simd<80u, 12u, false, SIMD_MODE>(&st->shards[s], ins, h);
    } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
        gno_v87_exec_seq_slice(&ins, 1u, st);
    } else if (oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
        gno_v87_exec_barrier<80u, 12u, false>(ins, smap, st);
    }
}

template <uint32_t SIMD_MODE>
static inline void gno_v100_wal_recover_and_replay(
    const GnoV100WalArena *wal,
    const GnoV100CheckpointArena *ckpt,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st_rec,
    GnoV100RecoveryStats *stats_out
) {
    GnoV100RecoveryStats stats{};

    /* Step 1: Restore latest consistent checkpoint (if present) */
    uint64_t min_replay_lsn = 0ULL;
    if (ckpt && ckpt->valid) {
        st_rec->reg_dim = ckpt->reg_dim;
        for (uint32_t r = 0u; r < ckpt->reg_dim && r < GNO_V86_MAX_REG_DIM; r++) {
            st_rec->regs[r] = ckpt->regs[r];
        }
        st_rec->ipc_xor = ckpt->ipc_xor;
        for (uint32_t i = 0u; i < ckpt->kv_count; i++) {
            GnoV86Inst put_ins{};
            put_ins.op = GNO_V86_OP_PUT;
            put_ins.key_or_coeff = ckpt->kv_entries[i].key;
            put_ins.val_or_imm = ckpt->kv_entries[i].val;
            const uint64_t h = gno_v86_splitmix64(put_ins.key_or_coeff);
            const uint32_t s = static_cast<uint32_t>(smap->vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            gno_v92_shard_op_simd<80u, 12u, false, SIMD_MODE>(&st_rec->shards[s], put_ins, h);
        }
        stats.ckpt_kv_restored = static_cast<uint64_t>(ckpt->kv_count);
        stats.last_valid_lsn = ckpt->ckpt_lsn;
        min_replay_lsn = ckpt->ckpt_lsn;
    }

    /* Step 2: Scan WAL frames, verify magic + bounds + CRC64-ECMA, and redo */
    size_t pos = 0u;
    while (pos < wal->write_pos) {
        if (wal->write_pos - pos < sizeof(GnoV100WalFrameHeader)) {
            stats.corruption_detected = 1u;
            stats.torn_frames_detected++;
            break;
        }
        GnoV100WalFrameHeader hdr{};
        memcpy(&hdr, wal->buf + pos, sizeof(GnoV100WalFrameHeader));

        if (hdr.magic == GNO_V100_WAL_MAGIC_UNCOMMITTED) {
            stats.corruption_detected = 1u;
            stats.uncommitted_tails_detected++;
            break;
        }
        if (hdr.magic != GNO_V100_WAL_MAGIC) {
            stats.corruption_detected = 1u;
            stats.crc_or_magic_errors++;
            break;
        }
        const uint64_t expected_payload = static_cast<uint64_t>(hdr.n_records) * sizeof(GnoV100WalRecord);
        if (expected_payload != static_cast<uint64_t>(hdr.payload_bytes)) {
            stats.corruption_detected = 1u;
            stats.crc_or_magic_errors++;
            break;
        }
        const size_t frame_bytes = sizeof(GnoV100WalFrameHeader) + static_cast<size_t>(hdr.payload_bytes);
        if (frame_bytes > wal->write_pos - pos) {
            stats.corruption_detected = 1u;
            stats.torn_frames_detected++;
            break;
        }

        const uint8_t *payload = wal->buf + pos + sizeof(GnoV100WalFrameHeader);
        const uint64_t calc_crc = gno_v100_frame_crc64(hdr, payload);
        if (calc_crc != hdr.crc64) {
            stats.corruption_detected = 1u;
            stats.crc_or_magic_errors++;
            break;
        }

        /* Verified frame: apply ARIES idempotent redo for LSN > ckpt_lsn */
        for (uint32_t j = 0u; j < hdr.n_records; j++) {
            const uint64_t lsn = hdr.lsn_start + static_cast<uint64_t>(j);
            if (lsn <= min_replay_lsn) continue;
            GnoV100WalRecord rec{};
            memcpy(&rec, payload + static_cast<size_t>(j) * sizeof(GnoV100WalRecord), sizeof(GnoV100WalRecord));
            gno_v100_replay_record<SIMD_MODE>(rec, smap, st_rec);
            stats.records_replayed++;
        }

        stats.frames_recovered++;
        stats.last_valid_lsn = hdr.lsn_end;
        pos += frame_bytes;
    }

    gno_v87_finalize_digest(st_rec);
    if (stats_out) *stats_out = stats;
}

/* ============================================================================
 * 9. Dual-Target CUDA SM80/SM90 CRC64 Frame Verification & WAL Staging Kernels
 * ============================================================================ */

#ifdef __CUDACC__
__global__ void gno_v100_cuda_verify_frames_kernel(
    const uint8_t *__restrict__ wal_buf,
    size_t wal_len,
    const uint64_t *__restrict__ frame_offsets,
    uint32_t n_frames,
    uint32_t *__restrict__ valid_out
) {
    const uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= n_frames) return;
    const size_t off = static_cast<size_t>(frame_offsets[fid]);
    if (off + sizeof(GnoV100WalFrameHeader) > wal_len) {
        valid_out[fid] = 0u;
        return;
    }
    GnoV100WalFrameHeader hdr{};
    memcpy(&hdr, wal_buf + off, sizeof(GnoV100WalFrameHeader));
    if (hdr.magic != GNO_V100_WAL_MAGIC) {
        valid_out[fid] = 0u;
        return;
    }
    const size_t fbytes = sizeof(GnoV100WalFrameHeader) + static_cast<size_t>(hdr.payload_bytes);
    if (static_cast<uint64_t>(hdr.n_records) * sizeof(GnoV100WalRecord) != hdr.payload_bytes ||
        fbytes > wal_len - off) {
        valid_out[fid] = 0u;
        return;
    }
    const uint64_t crc = gno_v100_frame_crc64(hdr, wal_buf + off + sizeof(GnoV100WalFrameHeader));
    valid_out[fid] = (crc == hdr.crc64) ? 1u : 0u;
}

__global__ void gno_v100_cuda_stage_wal_records_kernel(
    const GnoV86Inst *__restrict__ ops,
    uint32_t n_ops,
    GnoV100WalRecord *__restrict__ out_recs
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ops) return;
    const GnoV86Inst ins = ops[idx];
    GnoV100WalRecord rec{};
    rec.op = ins.op;
    rec.a = ins.a;
    rec.b = ins.b;
    rec.flags = 0u;
    rec.c = (ins.op == GNO_V86_OP_IPC_PUSH) ? idx : ins.c;
    rec.key = ins.key_or_coeff;
    rec.val = ins.val_or_imm;
    rec.aux = ins.aux;
    out_recs[idx] = rec;
}
#endif

#endif /* GNO_V100_WAL_CHECKPOINT_OS_CUH */
