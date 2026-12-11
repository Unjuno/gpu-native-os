#ifndef GNO_V89_ZEROCOPY_OS_CUH
#define GNO_V89_ZEROCOPY_OS_CUH

/*
 * GPU-Native OS v8.9 (`GNO-V89-ZERO-COPY-HASH-CACHED-PARTITION-OS`):
 *   1. Zero-Copy 8-Byte Hash-Cached Reference (`GnoV89Ref { uint32_t idx; uint32_t h32; }`):
 *      - Replaces v8.8's 32-byte `GnoV86Inst` per-shard copy (2.00 MiB on 65k ops) with an
 *        8-byte compact index + pre-hashed SwissTable descriptor (512 KiB on 65k ops = 4.0x
 *        lower scatter write bandwidth, fits inside L2 cache!).
 *      - Packs BOTH the exact 7-bit SwissTable control tag (`(h >> 57) & 0x7F` in bits [31:25])
 *        and the exact 25-bit group index (`(h >> 8) & 0x01FFFFFF` in bits [24:0], supporting
 *        up to 33.5M slots/shard) into `h32`.
 *      - Eliminates `splitmix64(k)` completely from the execution lookup AND software-prefetch
 *        hot loops (`0` key hashes during lookup/prefetch vs `2` in v8.8!).
 *   2. Honest Zero-Plan Direct Serial Baseline (`GNO_V89_MODE_DIRECT_SERIAL`):
 *      - Executes directly over `in_insts` with `0 us` planning overhead so 1-shot E2E gains
 *        of partitioned parallel execution are measured honestly against the strongest possible
 *        1-shot serial baseline (no strawman!).
 *   3. Preserves v8.8's O(1) strided skew pre-probe, v8.7's LPT-64 shard map + TX-boundary
 *      deferred rehash, and v8.6's checkpoint-gated coalescer + zero-malloc ping-pong slab arena.
 */

#include "../v88/gno_v88_single_pass_os.cuh"

static constexpr uint32_t GNO_V89_MODE_V88_COPY40_PAR  = 0u;
static constexpr uint32_t GNO_V89_MODE_REF8_STRIDE_PAR = 1u;
static constexpr uint32_t GNO_V89_MODE_REF8_EXACT_PAR  = 2u;
static constexpr uint32_t GNO_V89_MODE_DIRECT_SERIAL   = 3u;

struct GnoV89Ref {
    uint32_t idx; /* Index into original post-coalesce `ops[]` array */
    uint32_t h32; /* [31:25] = (h >> 57) & 0x7F; [24:0] = (h >> 8) & 0x01FFFFFF */
};

static_assert(sizeof(GnoV89Ref) == 8u, "GnoV89Ref must be exactly 8 bytes");

GNO86_HD uint32_t gno_v89_pack_h32(uint64_t h) {
    return (static_cast<uint32_t>((h >> 57) & 0x7Fu) << 25) | static_cast<uint32_t>((h >> 8) & 0x01FFFFFFu);
}

GNO86_HD uint64_t gno_v89_unpack_h64(uint32_t h32) {
    return (static_cast<uint64_t>(h32 >> 25) << 57) | (static_cast<uint64_t>(h32 & 0x01FFFFFFu) << 8);
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
GNO86_DEV void gno_v89_put_h(GnoV86ShardState *sh, uint64_t k, uint64_t v, uint64_t h) {
    gno_v86_maybe_rehash<REHASH_OCC_PCT, 0u>(sh);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v86_find_slot(sh, k, h, &ins);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->buf_pairs[ab][found].val;
        if (old_v == v) return;
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
        sh->kv_hash ^= gno_v86_kv_term(k, old_v) ^ gno_v86_kv_term(k, v);
        sh->buf_pairs[ab][found].val = v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, ins);
        if (sh->buf_ctrl[ab][ins] == GNO_V86_CTRL_TOMB) sh->tomb_count--;
        gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins, gno_v86_tag_of_hash(h));
        sh->buf_pairs[ab][ins] = GnoV86KvPair{k, v};
        sh->live_count++;
        sh->kv_hash ^= gno_v86_kv_term(k, v);
    } else {
        sh->dropped_inserts++;
    }
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
GNO86_DEV void gno_v89_add_h(GnoV86ShardState *sh, uint64_t k, uint64_t delta, uint64_t h) {
    gno_v86_maybe_rehash<REHASH_OCC_PCT, 0u>(sh);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v86_find_slot(sh, k, h, &ins);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->buf_pairs[ab][found].val;
        uint64_t new_v = old_v + delta;
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
        sh->kv_hash ^= gno_v86_kv_term(k, old_v) ^ gno_v86_kv_term(k, new_v);
        sh->buf_pairs[ab][found].val = new_v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, ins);
        if (sh->buf_ctrl[ab][ins] == GNO_V86_CTRL_TOMB) sh->tomb_count--;
        gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins, gno_v86_tag_of_hash(h));
        sh->buf_pairs[ab][ins] = GnoV86KvPair{k, delta};
        sh->live_count++;
        sh->kv_hash ^= gno_v86_kv_term(k, delta);
    } else {
        sh->dropped_inserts++;
    }
}

template <bool NEEDS_UNDO>
GNO86_DEV void gno_v89_cas_h(GnoV86ShardState *sh, uint64_t k, uint64_t expected, uint64_t desired, uint64_t h) {
    uint32_t found = gno_v86_find_slot(sh, k, h, nullptr);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu && sh->buf_pairs[ab][found].val == expected) {
        if (expected == desired) return;
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
        sh->kv_hash ^= gno_v86_kv_term(k, expected) ^ gno_v86_kv_term(k, desired);
        sh->buf_pairs[ab][found].val = desired;
    }
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
GNO86_DEV void gno_v89_del_h(GnoV86ShardState *sh, uint64_t k, uint64_t h) {
    uint32_t found = gno_v86_find_slot(sh, k, h, nullptr);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->buf_pairs[ab][found].val;
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
        sh->kv_hash ^= gno_v86_kv_term(k, old_v);
        gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, found, GNO_V86_CTRL_TOMB);
        sh->buf_pairs[ab][found] = GnoV86KvPair{0ULL, 0ULL};
        sh->live_count--;
        sh->tomb_count++;
        gno_v86_maybe_rehash<REHASH_OCC_PCT, SHRINK_LOAD_PCT>(sh);
    }
}

/*
 * Zero-Copy Hash-Cached Per-Shard Slice Executor:
 * Reads 8-byte `GnoV89Ref {idx, h32}` sequentially; ZERO `splitmix64(k)` calls in lookup or prefetch!
 */
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t PF_DIST>
GNO86_DEV void gno_v89_exec_ref_slice(
    const GnoV86Inst *base_ops,
    const GnoV89Ref *refs,
    uint32_t n_refs,
    GnoV86ShardState *sh
) {
    for (uint32_t j = 0u; j < n_refs; j++) {
#if !defined(__CUDACC__)
        if constexpr (PF_DIST > 0u) {
            if (j + PF_DIST < n_refs) {
                const GnoV89Ref &pf = refs[j + PF_DIST];
                uint32_t pg = pf.h32 & sh->mask;
                const uint8_t ab = sh->active_buf;
                __builtin_prefetch(base_ops + pf.idx, 0, 1);
                __builtin_prefetch(sh->buf_ctrl[ab] + pg, 1, 3);
                __builtin_prefetch(sh->buf_pairs[ab] + pg, 1, 3);
            }
        }
#endif
        const GnoV89Ref &rf = refs[j];
        const GnoV86Inst &ins = base_ops[rf.idx];
        const uint64_t h = gno_v89_unpack_h64(rf.h32);
        switch (ins.op) {
            case GNO_V86_OP_PUT: gno_v89_put_h<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm, h); break;
            case GNO_V86_OP_ADD: gno_v89_add_h<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm, h); break;
            case GNO_V86_OP_CAS: gno_v89_cas_h<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.aux, ins.val_or_imm, h); break;
            case GNO_V86_OP_DEL: gno_v89_del_h<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, h); break;
            default: break;
        }
    }
}

/*
 * Honest Zero-Plan Direct Serial Executor (0 us planning overhead, 1 hash/op):
 */
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
GNO86_HD void gno_v89_exec_direct_serial(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st
) {
    const uint8_t *v2s = smap->vbucket_to_shard;
    for (uint32_t i = 0u; i < n_ops; i++) {
        const GnoV86Inst &ins = ops[i];
        const uint8_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {
            uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            GnoV86ShardState *sh = &st->shards[s];
            switch (oc) {
                case GNO_V86_OP_PUT: gno_v89_put_h<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm, h); break;
                case GNO_V86_OP_ADD: gno_v89_add_h<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm, h); break;
                case GNO_V86_OP_CAS: gno_v89_cas_h<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.aux, ins.val_or_imm, h); break;
                case GNO_V86_OP_DEL: gno_v89_del_h<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, h); break;
                default: break;
            }
        } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
            gno_v87_exec_seq_slice(&ins, 1u, st);
        } else if ((oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) ||
                   oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(ins, smap, st);
        }
    }
    gno_v87_finalize_digest(st);
}

#ifdef __CUDACC__
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
__global__ void gno_v89_cuda_zerocopy_kernel(
    const GnoV86Inst *base_ops,
    const GnoV89Ref *const *shard_ref_ptrs,
    const uint32_t *seq_idxs,
    const GnoV87EpochMeta *epochs,
    uint32_t n_epochs,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st
) {
    const uint32_t sid = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (lane != 0u) return;
    for (uint32_t e = 0u; e < n_epochs; e++) {
        const GnoV87EpochMeta &em = epochs[e];
        if (sid < st->n_shards && em.kv_len[sid] > 0u) {
            gno_v89_exec_ref_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 0u>(
                base_ops, shard_ref_ptrs[sid] + em.kv_off[sid], em.kv_len[sid], &st->shards[sid]
            );
        }
        if (sid == 0u && em.seq_len > 0u) {
            for (uint32_t j = 0u; j < em.seq_len; j++) {
                gno_v87_exec_seq_slice(base_ops + seq_idxs[em.seq_off + j], 1u, st);
            }
        }
        if (em.has_barrier && sid == 0u) {
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(em.barrier_inst, smap, st);
        }
    }
    if (sid == 0u) gno_v87_finalize_digest(st);
}
#endif

#endif /* GNO_V89_ZEROCOPY_OS_CUH */
