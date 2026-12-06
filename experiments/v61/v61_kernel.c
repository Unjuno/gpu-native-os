/* GPU-Native OS v6.1 Native C11/AVX-512/AVX2 Kernel (`GNO-UNI`)
 *
 * Implements:
 *   - Mode 0 (`POSIX_EMU`): Traditional copy-based POSIX/CRIU/pipe/host-staging baseline
 *   - Mode 1 (`UNI_SCALAR`): Unified Capability Arena Fabric (scalar 16-way probe)
 *   - Mode 2 (`UNI_SIMD16`): Unified Capability Arena Fabric (AVX-512 / AVX2 16-way SIMD probe)
 *
 * All 3 modes execute the EXACT same GNO-ISA v2 64-bit bytecode program and produce
 * bit-identical state hashes verified against an independent pure-Python scalar oracle.
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v61.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint32_t next_pow2_clamped(uint32_t v, uint32_t lo, uint32_t hi) {
    if (v <= lo) return lo;
    if (v >= hi) return hi;
    uint32_t p = 1u;
    while (p < v && p < hi) p <<= 1u;
    return p;
}

static inline uint32_t normalize_key(uint64_t raw) {
    uint32_t k = (uint32_t)(raw & 0x7FFFFFFFu);
    return (k == 0u) ? 1u : k;
}

/* ============================================================================
 * Decoupled 64B KeyBlock16 + 128B ValBlock16 Arena + 1-Bit Epoch Dirty Bitmap
 * ============================================================================ */
typedef struct __attribute__((aligned(64))) {
    uint32_t keys[GNO_V61_BUCKET_WAYS];
} KeyBlock16;

typedef struct __attribute__((aligned(64))) {
    uint64_t vals[GNO_V61_BUCKET_WAYS];
} ValBlock16;

typedef struct {
    uint32_t cap_id;
    uint32_t perms;
    uint32_t gen_tag;
    uint32_t revoked;
} CapEntry61;

typedef struct {
    uint32_t cap_id;
    uint32_t gen_tag;
    uint32_t base_key;
    uint32_t slice_len;
    uint64_t *copied_buf; /* NULL in GNO-UNI (zero-copy); non-NULL in POSIX_EMU */
} IpcMsg61;

typedef struct {
    uint32_t slot_idx;
    uint32_t old_key;
    uint64_t old_val;
    uint8_t  old_dirty_bit;
    uint8_t  existed;
} UndoRec61;

typedef struct {
    uint32_t key;
    uint32_t pad;
    uint64_t val;
} CkptRec61;

#define GNO_V61_MAX_UNDO   4096u
#define GNO_V61_IPC_RING   4096u
#define GNO_V61_CKPT_SLAB  (GNO_V61_MAX_SLOTS * 4u)
#define GNO_V61_BM_WORDS   (GNO_V61_MAX_SLOTS / 64u)

typedef struct {
    KeyBlock16 key_blocks[GNO_V61_MAX_BUCKETS];
    ValBlock16 val_blocks[GNO_V61_MAX_BUCKETS];
    uint64_t   dirty_bm[GNO_V61_BM_WORDS];
    uint64_t   live_bm[GNO_V61_BM_WORDS];
    uint32_t   fb[GNO_V61_FB_PIXELS];
    uint64_t   tensor_a[GNO_V61_TENSOR_LEN];
    uint64_t   tensor_b[GNO_V61_TENSOR_LEN];
    CapEntry61 caps[GNO_V61_MAX_CAPS];
    IpcMsg61   ipc_ring[GNO_V61_IPC_RING];
    UndoRec61  undo_log[GNO_V61_MAX_UNDO];
    CkptRec61  ckpt_slab[GNO_V61_CKPT_SLAB];
    /* Pre-allocated recovery arena (zero-alloc recovery) */
    KeyBlock16 rec_keys[GNO_V61_MAX_BUCKETS];
    ValBlock16 rec_vals[GNO_V61_MAX_BUCKETS];
} UniPersistentSlab;

/* Persistent zero-alloc slab reused across benchmark runs */
static UniPersistentSlab *g_slab = NULL;

static UniPersistentSlab *acquire_slab(void) {
    if (!g_slab) {
        void *ptr = NULL;
        if (posix_memalign(&ptr, 64, sizeof(UniPersistentSlab)) != 0 || !ptr) {
            return NULL;
        }
        g_slab = (UniPersistentSlab *)ptr;
    }
    return g_slab;
}

static inline uint32_t detect_simd_bits(uint32_t mode) {
    if (mode != GNO_V61_MODE_UNI_SIMD16) return 64u;
#if defined(__AVX512F__)
    return 512u;
#elif defined(__AVX2__)
    return 256u;
#elif defined(__SSE2__)
    return 128u;
#else
    return 64u;
#endif
}

/* ============================================================================
 * 16-Way KeyBlock Probing: Scalar vs AVX-512 / AVX2 / SSE2
 * ============================================================================ */
static inline int probe_bucket_scalar(
    const KeyBlock16 *kb, uint32_t key, int *out_empty_slot
) {
    int empty = -1;
    for (int i = 0; i < (int)GNO_V61_BUCKET_WAYS; i++) {
        uint32_t k = kb->keys[i];
        if (k == key) return i;
        if (k == 0u && empty < 0) empty = i;
    }
    if (out_empty_slot) *out_empty_slot = empty;
    return -1;
}

static inline int probe_bucket_simd16(
    const KeyBlock16 *kb, uint32_t key, int *out_empty_slot
) {
#if defined(__AVX512F__)
    __m512i kv = _mm512_load_si512((const void *)kb->keys);
    __mmask16 hit_mask = _mm512_cmpeq_epi32_mask(kv, _mm512_set1_epi32((int)key));
    if (hit_mask != 0) {
        return __builtin_ctz((unsigned int)hit_mask);
    }
    if (out_empty_slot) {
        __mmask16 emp_mask = _mm512_cmpeq_epi32_mask(kv, _mm512_setzero_si512());
        *out_empty_slot = (emp_mask != 0) ? __builtin_ctz((unsigned int)emp_mask) : -1;
    }
    return -1;
#elif defined(__AVX2__)
    __m256i target = _mm256_set1_epi32((int)key);
    __m256i v0 = _mm256_load_si256((const __m256i *)&kb->keys[0]);
    int m0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, target)));
    if (m0 != 0) return __builtin_ctz((unsigned int)m0);
    __m256i v1 = _mm256_load_si256((const __m256i *)&kb->keys[8]);
    int m1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, target)));
    if (m1 != 0) return 8 + __builtin_ctz((unsigned int)m1);
    if (out_empty_slot) {
        __m256i z = _mm256_setzero_si256();
        int e0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v0, z)));
        if (e0 != 0) { *out_empty_slot = __builtin_ctz((unsigned int)e0); return -1; }
        int e1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v1, z)));
        *out_empty_slot = (e1 != 0) ? (8 + __builtin_ctz((unsigned int)e1)) : -1;
    }
    return -1;
#else
    return probe_bucket_scalar(kb, key, out_empty_slot);
#endif
}

static inline int kv_get_impl(
    const KeyBlock16 *kblocks,
    const ValBlock16 *vblocks,
    uint32_t b_mask,
    uint32_t key,
    uint64_t *out_val,
    int use_simd,
    int use_quad
) {
    uint32_t b = ((key * 2654435761u) >> 4) & b_mask;
    uint32_t step = 1u;
    for (uint32_t p = 0u; p <= b_mask; p++) {
        int empty = -1;
        int slot = use_simd
            ? probe_bucket_simd16(&kblocks[b], key, &empty)
            : probe_bucket_scalar(&kblocks[b], key, &empty);
        if (slot >= 0) {
            *out_val = vblocks[b].vals[slot];
            return 1;
        }
        if (empty >= 0) return 0;
        b = (b + (use_quad ? step++ : 1u)) & b_mask;
    }
    return 0;
}

static inline uint32_t kv_put_impl(
    KeyBlock16 *kblocks,
    ValBlock16 *vblocks,
    uint64_t *dirty_bm,
    uint64_t *live_bm,
    uint32_t b_mask,
    uint32_t key,
    uint64_t val,
    int use_simd,
    int use_quad,
    UndoRec61 *undo_out,
    uint64_t *overflows
) {
    uint32_t b = ((key * 2654435761u) >> 4) & b_mask;
    uint32_t step = 1u;
    for (uint32_t p = 0u; p <= b_mask; p++) {
        int empty = -1;
        int slot = use_simd
            ? probe_bucket_simd16(&kblocks[b], key, &empty)
            : probe_bucket_scalar(&kblocks[b], key, &empty);
        if (slot >= 0) {
            uint32_t flat = (b << 4) | (uint32_t)slot;
            if (undo_out) {
                undo_out->slot_idx = flat;
                undo_out->old_key = kblocks[b].keys[slot];
                undo_out->old_val = vblocks[b].vals[slot];
                undo_out->old_dirty_bit = (uint8_t)((dirty_bm[flat >> 6] >> (flat & 63u)) & 1ULL);
                undo_out->existed = 1u;
            }
            vblocks[b].vals[slot] = val;
            dirty_bm[flat >> 6] |= (1ULL << (flat & 63u));
            live_bm[flat >> 6]  |= (1ULL << (flat & 63u));
            return flat;
        }
        if (empty >= 0) {
            uint32_t flat = (b << 4) | (uint32_t)empty;
            if (undo_out) {
                undo_out->slot_idx = flat;
                undo_out->old_key = 0u;
                undo_out->old_val = 0ULL;
                undo_out->old_dirty_bit = (uint8_t)((dirty_bm[flat >> 6] >> (flat & 63u)) & 1ULL);
                undo_out->existed = 0u;
            }
            kblocks[b].keys[empty] = key;
            vblocks[b].vals[empty] = val;
            dirty_bm[flat >> 6] |= (1ULL << (flat & 63u));
            live_bm[flat >> 6]  |= (1ULL << (flat & 63u));
            return flat;
        }
        if (overflows) (*overflows)++;
        b = (b + (use_quad ? step++ : 1u)) & b_mask;
    }
    return 0xFFFFFFFFu;
}

/* ============================================================================
 * Core GNO-ISA v2 Bytecode Execution Engine (Shared across all 3 modes)
 * ============================================================================ */
static int exec_program_internal(
    uint32_t mode,
    uint32_t workload_tag,
    const uint64_t *insns,
    uint32_t n_insns,
    uint32_t seed,
    const GnoV61Config *cfg_in,
    GnoV61BenchResult *out
) {
    UniPersistentSlab *s = acquire_slab();
    if (!s || !insns || !out) return -1;

    GnoV61Config cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        cfg.num_actors = 16u;
        cfg.num_buckets = 1024u;
        cfg.probe_quad = 0u;
        cfg.num_epochs = 8u;
        cfg.workers = 1u;
    }
    uint32_t n_buckets = next_pow2_clamped(cfg.num_buckets, 64u, GNO_V61_MAX_BUCKETS);
    uint32_t b_mask = n_buckets - 1u;
    uint32_t bm_words = (n_buckets * GNO_V61_BUCKET_WAYS) / 64u;
    int use_simd = (mode == GNO_V61_MODE_UNI_SIMD16) ? 1 : 0;
    int use_quad = (cfg.probe_quad != 0u) ? 1 : 0;
    int is_posix = (mode == GNO_V61_MODE_POSIX_EMU) ? 1 : 0;

    memset(out, 0, sizeof(*out));
    out->mode = mode;
    out->workload = workload_tag;
    out->num_actors = cfg.num_actors;
    out->n_insns = n_insns;
    out->simd_width_bits = detect_simd_bits(mode);

    /* Reset active portion of persistent slab (zero malloc in hot path) */
    memset(s->key_blocks, 0, (size_t)n_buckets * sizeof(KeyBlock16));
    memset(s->dirty_bm, 0, (size_t)bm_words * sizeof(uint64_t));
    memset(s->live_bm, 0, (size_t)bm_words * sizeof(uint64_t));
    memset(s->fb, 0, sizeof(s->fb));

    /* Deterministic initial tensors in unified arena */
    for (uint32_t i = 0u; i < GNO_V61_TENSOR_LEN; i++) {
        s->tensor_a[i] = splitmix64(((uint64_t)seed << 32) | (uint64_t)i);
        s->tensor_b[i] = splitmix64(((uint64_t)seed << 32) | (uint64_t)(i + 0x10000u));
    }

    /* Initialize capability table */
    for (uint32_t c = 0u; c < GNO_V61_MAX_CAPS; c++) {
        s->caps[c].cap_id = c;
        s->caps[c].perms = GNO_V61_CAP_READ | GNO_V61_CAP_WRITE | GNO_V61_CAP_IPC
                         | GNO_V61_CAP_FB | GNO_V61_CAP_TENSOR | GNO_V61_CAP_GRANT;
        s->caps[c].gen_tag = 1u;
        s->caps[c].revoked = 0u;
    }

    uint64_t regs[GNO_V61_NUM_REGS];
    memset(regs, 0, sizeof(regs));

    uint32_t ipc_head = 0u, ipc_tail = 0u;
    uint32_t undo_len = 0u;
    int in_tx = 0;
    uint32_t ckpt_len = 0u;

    /* For POSIX CRIU full snapshot */
    CkptRec61 *posix_full_snap = NULL;
    uint32_t posix_full_snap_len = 0u;

    uint64_t kv_xor = 0ULL;
    uint64_t ipc_xor = 0ULL;
    uint64_t tensor_xor = 0ULL;

    double t_exec_start = now_us();
    double t_ipc_total = 0.0;
    double t_ckpt_total = 0.0;

    for (uint32_t pc = 0u; pc < n_insns; pc++) {
        uint64_t insn = insns[pc];
        uint8_t  op     = (uint8_t)(insn >> 56);
        uint8_t  rd     = (uint8_t)((insn >> 52) & 0xFu);
        uint8_t  rs1    = (uint8_t)((insn >> 48) & 0xFu);
        uint8_t  rs2    = (uint8_t)((insn >> 44) & 0xFu);
        uint16_t cap_id = (uint16_t)((insn >> 32) & 0xFFFu);
        uint32_t imm32  = (uint32_t)(insn & 0xFFFFFFFFu);

        switch (op) {
        case GNO_OP_NOP:
            break;
        case GNO_OP_MOVI:
            regs[rd] = (uint64_t)imm32;
            break;
        case GNO_OP_ADD:
            regs[rd] = regs[rs1] + regs[rs2];
            break;
        case GNO_OP_SUB:
            regs[rd] = regs[rs1] - regs[rs2];
            break;
        case GNO_OP_MUL:
            regs[rd] = regs[rs1] * regs[rs2];
            break;
        case GNO_OP_XOR:
            regs[rd] = regs[rs1] ^ regs[rs2];
            break;
        case GNO_OP_SHL:
            regs[rd] = regs[rs1] << (imm32 & 63u);
            break;
        case GNO_OP_SHR:
            regs[rd] = regs[rs1] >> (imm32 & 63u);
            break;
        case GNO_OP_MIX64:
            regs[rd] = splitmix64(regs[rs1] ^ (uint64_t)imm32);
            break;

        case GNO_OP_TX_BEGIN:
            in_tx = 1;
            undo_len = 0u;
            break;

        case GNO_OP_TX_COMMIT:
            if (in_tx) {
                out->committed_tx++;
                out->committed_writes += (uint64_t)undo_len;
                undo_len = 0u;
                in_tx = 0;
            }
            break;

        case GNO_OP_TX_ABORT:
            if (in_tx) {
                for (int u = (int)undo_len - 1; u >= 0; u--) {
                    UndoRec61 *ur = &s->undo_log[u];
                    uint32_t b = ur->slot_idx >> 4;
                    uint32_t sl = ur->slot_idx & 15u;
                    if (ur->existed) {
                        s->key_blocks[b].keys[sl] = ur->old_key;
                        s->val_blocks[b].vals[sl] = ur->old_val;
                    } else {
                        s->key_blocks[b].keys[sl] = 0u;
                        s->val_blocks[b].vals[sl] = 0ULL;
                        s->live_bm[ur->slot_idx >> 6] &= ~(1ULL << (ur->slot_idx & 63u));
                    }
                    if (!ur->old_dirty_bit) {
                        s->dirty_bm[ur->slot_idx >> 6] &= ~(1ULL << (ur->slot_idx & 63u));
                    }
                    out->slot_direct_undos++;
                }
                out->aborted_tx++;
                undo_len = 0u;
                in_tx = 0;
            }
            break;

        case GNO_OP_KV_PUT: {
            if (cap_id >= GNO_V61_MAX_CAPS || s->caps[cap_id].revoked ||
                !(s->caps[cap_id].perms & GNO_V61_CAP_WRITE)) {
                out->cap_faults++;
                break;
            }
            uint32_t key = normalize_key(regs[rs1]);
            uint64_t val = regs[rs2];
            UndoRec61 *ur = (in_tx && undo_len < GNO_V61_MAX_UNDO) ? &s->undo_log[undo_len] : NULL;
            uint32_t flat = kv_put_impl(
                s->key_blocks, s->val_blocks, s->dirty_bm, s->live_bm,
                b_mask, key, val, use_simd, use_quad, ur, &out->bucket_overflows
            );
            if (flat != 0xFFFFFFFFu) {
                if (in_tx && ur) undo_len++;
                else out->committed_writes++;
            }
            break;
        }

        case GNO_OP_KV_GET: {
            if (cap_id >= GNO_V61_MAX_CAPS || s->caps[cap_id].revoked ||
                !(s->caps[cap_id].perms & GNO_V61_CAP_READ)) {
                out->cap_faults++;
                regs[rd] = 0ULL;
                break;
            }
            uint32_t key = normalize_key(regs[rs1]);
            uint64_t v = 0ULL;
            if (!kv_get_impl(s->key_blocks, s->val_blocks, b_mask, key, &v, use_simd, use_quad)) {
                v = splitmix64((uint64_t)key);
            }
            regs[rd] = v;
            kv_xor ^= splitmix64(((uint64_t)key << 32) ^ v);
            break;
        }

        case GNO_OP_IPC_SEND: {
            double ti0 = now_us();
            if (cap_id >= GNO_V61_MAX_CAPS || s->caps[cap_id].revoked ||
                !(s->caps[cap_id].perms & GNO_V61_CAP_IPC)) {
                out->cap_faults++;
                t_ipc_total += (now_us() - ti0);
                break;
            }
            uint32_t base_key = normalize_key(regs[rs1]);
            uint32_t slen = (imm32 == 0u) ? 1u : imm32;
            uint32_t idx = ipc_tail & (GNO_V61_IPC_RING - 1u);
            s->ipc_ring[idx].cap_id = cap_id;
            s->ipc_ring[idx].gen_tag = s->caps[cap_id].gen_tag;
            s->ipc_ring[idx].base_key = base_key;
            s->ipc_ring[idx].slice_len = slen;
            if (is_posix) {
                uint64_t *buf = (uint64_t *)malloc((size_t)slen * sizeof(uint64_t));
                out->hot_alloc_calls++;
                if (buf) {
                    for (uint32_t j = 0u; j < slen; j++) {
                        uint32_t k = normalize_key((uint64_t)base_key + (uint64_t)j);
                        uint64_t v = 0ULL;
                        if (!kv_get_impl(s->key_blocks, s->val_blocks, b_mask, k, &v, 0, 0)) {
                            v = splitmix64((uint64_t)k);
                        }
                        buf[j] = v;
                    }
                    out->ipc_payload_copied_bytes += (uint64_t)slen * 8ULL;
                }
                s->ipc_ring[idx].copied_buf = buf;
            } else {
                /* True zero-copy capability descriptor handoff */
                s->ipc_ring[idx].copied_buf = NULL;
            }
            ipc_tail++;
            t_ipc_total += (now_us() - ti0);
            break;
        }

        case GNO_OP_IPC_RECV: {
            double ti0 = now_us();
            if (ipc_head == ipc_tail) {
                regs[rd] = 0ULL;
                t_ipc_total += (now_us() - ti0);
                break;
            }
            uint32_t idx = ipc_head & (GNO_V61_IPC_RING - 1u);
            IpcMsg61 msg = s->ipc_ring[idx];
            ipc_head++;

            /* Capability validation at receive time (revocation enforced) */
            if (msg.cap_id >= GNO_V61_MAX_CAPS || s->caps[msg.cap_id].revoked ||
                s->caps[msg.cap_id].gen_tag != msg.gen_tag ||
                !(s->caps[msg.cap_id].perms & GNO_V61_CAP_READ)) {
                out->cap_faults++;
                if (msg.copied_buf) free(msg.copied_buf);
                regs[rd] = 0ULL;
                t_ipc_total += (now_us() - ti0);
                break;
            }

            uint64_t acc = 0ULL;
            if (is_posix && msg.copied_buf) {
                for (uint32_t j = 0u; j < msg.slice_len; j++) {
                    uint32_t k = normalize_key((uint64_t)msg.base_key + (uint64_t)j);
                    acc ^= splitmix64(((uint64_t)msg.cap_id << 40) | (uint64_t)k) ^ msg.copied_buf[j];
                }
                free(msg.copied_buf);
            } else {
                for (uint32_t j = 0u; j < msg.slice_len; j++) {
                    uint32_t k = normalize_key((uint64_t)msg.base_key + (uint64_t)j);
                    uint64_t v = 0ULL;
                    if (!kv_get_impl(s->key_blocks, s->val_blocks, b_mask, k, &v, use_simd, use_quad)) {
                        v = splitmix64((uint64_t)k);
                    }
                    acc ^= splitmix64(((uint64_t)msg.cap_id << 40) | (uint64_t)k) ^ v;
                }
            }
            regs[rd] = acc;
            ipc_xor ^= acc;
            out->ipc_msgs_delivered++;
            t_ipc_total += (now_us() - ti0);
            break;
        }

        case GNO_OP_CAP_REVOKE:
            if (cap_id < GNO_V61_MAX_CAPS) {
                s->caps[cap_id].revoked = 1u;
                s->caps[cap_id].gen_tag++;
            }
            break;

        case GNO_OP_FB_PLOT: {
            if (cap_id >= GNO_V61_MAX_CAPS || s->caps[cap_id].revoked ||
                !(s->caps[cap_id].perms & GNO_V61_CAP_FB)) {
                out->cap_faults++;
                break;
            }
            uint32_t pix_idx = (uint32_t)(regs[rs1] & (GNO_V61_FB_PIXELS - 1u));
            uint32_t rgba = (uint32_t)(regs[rs2] & 0xFFFFFFFFu);
            if (is_posix) {
                /* Model POSIX host-staging + copy */
                uint32_t *tmp = (uint32_t *)malloc(sizeof(uint32_t));
                out->hot_alloc_calls++;
                if (tmp) {
                    *tmp = rgba;
                    s->fb[pix_idx] = *tmp;
                    free(tmp);
                }
            } else {
                s->fb[pix_idx] = rgba;
            }
            out->fb_pixels_written++;
            break;
        }

        case GNO_OP_TENSOR_MAC: {
            if (cap_id >= GNO_V61_MAX_CAPS || s->caps[cap_id].revoked ||
                !(s->caps[cap_id].perms & GNO_V61_CAP_TENSOR)) {
                out->cap_faults++;
                break;
            }
            uint32_t base_i = (uint32_t)(regs[rs1] & (GNO_V61_TENSOR_LEN - 1u));
            uint32_t len = (imm32 == 0u) ? 1u : imm32;
            uint64_t acc = regs[rd];
            uint64_t bias = regs[rs2];
            if (is_posix) {
                /* Model CPU-GPU serialization boundary: copy tile to scratch buffer */
                uint64_t *ta = (uint64_t *)malloc((size_t)len * sizeof(uint64_t));
                uint64_t *tb = (uint64_t *)malloc((size_t)len * sizeof(uint64_t));
                out->hot_alloc_calls += 2ULL;
                if (ta && tb) {
                    for (uint32_t j = 0u; j < len; j++) {
                        uint32_t idx = (base_i + j) & (GNO_V61_TENSOR_LEN - 1u);
                        ta[j] = s->tensor_a[idx];
                        tb[j] = s->tensor_b[idx];
                    }
                    for (uint32_t j = 0u; j < len; j++) {
                        acc += ta[j] * tb[j] + bias;
                    }
                }
                free(ta);
                free(tb);
            } else {
                /* Direct zero-copy compute on Unified Capability Arena */
                for (uint32_t j = 0u; j < len; j++) {
                    uint32_t idx = (base_i + j) & (GNO_V61_TENSOR_LEN - 1u);
                    acc += s->tensor_a[idx] * s->tensor_b[idx] + bias;
                }
            }
            regs[rd] = acc;
            tensor_xor ^= splitmix64(acc ^ (uint64_t)base_i);
            out->tensor_macs += (uint64_t)len;
            break;
        }

        case GNO_OP_EPOCH_SNAP: {
            double tc0 = now_us();
            if (is_posix) {
                /* CRIU-style full-state snapshot */
                uint32_t total_slots = n_buckets * GNO_V61_BUCKET_WAYS;
                CkptRec61 *snap = (CkptRec61 *)malloc((size_t)total_slots * sizeof(CkptRec61));
                out->hot_alloc_calls++;
                uint32_t cnt = 0u;
                if (snap) {
                    for (uint32_t b = 0u; b < n_buckets; b++) {
                        for (uint32_t sl = 0u; sl < GNO_V61_BUCKET_WAYS; sl++) {
                            uint32_t k = s->key_blocks[b].keys[sl];
                            if (k != 0u) {
                                snap[cnt].key = k;
                                snap[cnt].pad = 0u;
                                snap[cnt].val = s->val_blocks[b].vals[sl];
                                cnt++;
                            }
                        }
                    }
                    free(posix_full_snap);
                    posix_full_snap = snap;
                    posix_full_snap_len = cnt;
                    out->ckpt_bytes_written += (uint64_t)total_slots * (uint64_t)sizeof(CkptRec61);
                }
            } else {
                /* O(K_dirty) 1-bit epoch bitmap incremental checkpoint into zero-alloc slab */
                uint32_t written = 0u;
                for (uint32_t w = 0u; w < bm_words; w++) {
                    uint64_t word = s->dirty_bm[w];
                    if (word == 0ULL) continue;
                    s->dirty_bm[w] = 0ULL;
                    while (word != 0ULL) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(word);
                        word &= (word - 1ULL);
                        uint32_t flat = (w << 6) | bit;
                        uint32_t b = flat >> 4;
                        uint32_t sl = flat & 15u;
                        uint32_t k = s->key_blocks[b].keys[sl];
                        if (k != 0u && ckpt_len < GNO_V61_CKPT_SLAB) {
                            s->ckpt_slab[ckpt_len].key = k;
                            s->ckpt_slab[ckpt_len].pad = 0u;
                            s->ckpt_slab[ckpt_len].val = s->val_blocks[b].vals[sl];
                            ckpt_len++;
                            written++;
                        }
                    }
                }
                out->ckpt_bytes_written += (uint64_t)written * (uint64_t)sizeof(CkptRec61);
            }
            t_ckpt_total += (now_us() - tc0);
            break;
        }

        case GNO_OP_HALT:
            pc = n_insns;
            break;

        default:
            break;
        }
    }

    /* Clean up any unconsumed POSIX IPC buffers */
    while (ipc_head != ipc_tail) {
        uint32_t idx = ipc_head & (GNO_V61_IPC_RING - 1u);
        if (s->ipc_ring[idx].copied_buf) {
            free(s->ipc_ring[idx].copied_buf);
            s->ipc_ring[idx].copied_buf = NULL;
        }
        ipc_head++;
    }

    double t_exec_end = now_us();

    /* Deterministic framebuffer hash */
    uint64_t fb_xor = 0ULL;
    for (uint32_t i = 0u; i < GNO_V61_FB_PIXELS; i++) {
        if (s->fb[i] != 0u) {
            fb_xor ^= splitmix64(((uint64_t)i << 32) | (uint64_t)s->fb[i]);
        }
    }

    /* Crash Recovery Phase: replay checkpoints into clean recovery arena and compute exact XOR */
    double t_rec_start = now_us();
    memset(s->rec_keys, 0, (size_t)n_buckets * sizeof(KeyBlock16));
    uint64_t dummy_bm[GNO_V61_BM_WORDS];
    memset(dummy_bm, 0, (size_t)bm_words * sizeof(uint64_t));

    if (is_posix) {
        if (posix_full_snap) {
            for (uint32_t i = 0u; i < posix_full_snap_len; i++) {
                kv_put_impl(
                    s->rec_keys, s->rec_vals, dummy_bm, dummy_bm,
                    b_mask, posix_full_snap[i].key, posix_full_snap[i].val,
                    0, 0, NULL, NULL
                );
            }
            free(posix_full_snap);
            posix_full_snap = NULL;
        }
    } else {
        for (uint32_t i = 0u; i < ckpt_len; i++) {
            kv_put_impl(
                s->rec_keys, s->rec_vals, dummy_bm, dummy_bm,
                b_mask, s->ckpt_slab[i].key, s->ckpt_slab[i].val,
                use_simd, use_quad, NULL, NULL
            );
        }
    }

    uint64_t rec_xor = 0ULL;
    for (uint32_t b = 0u; b < n_buckets; b++) {
        for (uint32_t sl = 0u; sl < GNO_V61_BUCKET_WAYS; sl++) {
            uint32_t k = s->rec_keys[b].keys[sl];
            if (k != 0u) {
                rec_xor ^= splitmix64(((uint64_t)k << 32) ^ s->rec_vals[b].vals[sl]);
            }
        }
    }
    double t_rec_end = now_us();

    double total_exec_wall = t_exec_end - t_exec_start;
    double pure_exec = total_exec_wall - t_ipc_total - t_ckpt_total;
    if (pure_exec < 0.0) pure_exec = 0.0;
    double rec_us = t_rec_end - t_rec_start;
    double total_us = total_exec_wall + rec_us;

    out->exec_us = pure_exec;
    out->ipc_us = t_ipc_total;
    out->ckpt_us = t_ckpt_total;
    out->recover_us = rec_us;
    out->elapsed_us = total_us;
    out->m_insns_per_sec = (total_us > 0.0) ? ((double)n_insns / total_us) : 0.0;
    out->kv_xor_64 = kv_xor;
    out->ipc_xor_64 = ipc_xor;
    out->fb_xor_64 = fb_xor;
    out->tensor_xor_64 = tensor_xor;
    out->recovered_xor_64 = rec_xor;

    return 0;
}

/* ============================================================================
 * Deterministic GNO-ISA v2 Workload Program Compiler (4 Services + Mixed OS)
 * ============================================================================ */
static uint64_t *compile_workload_program(
    uint32_t workload, uint32_t n_ops, uint32_t seed, uint32_t num_epochs, uint32_t *out_len
) {
    /* Upper bound on emitted instructions */
    uint32_t cap = n_ops * 8u + 128u;
    uint64_t *prog = (uint64_t *)malloc((size_t)cap * sizeof(uint64_t));
    if (!prog) return NULL;
    uint32_t pc = 0u;
    uint64_t rng = splitmix64(((uint64_t)seed << 32) ^ (uint64_t)workload ^ 0xA5A5A5A5ULL);
    uint32_t epoch_stride = (num_epochs > 0u && n_ops >= num_epochs) ? (n_ops / num_epochs) : n_ops;
    if (epoch_stride == 0u) epoch_stride = 1u;

    for (uint32_t i = 0u; i < n_ops; i++) {
        rng = splitmix64(rng + (uint64_t)i);
        uint32_t sub = workload;
        if (workload == GNO_V61_WL_MIXED_OS) {
            sub = i & 3u;
        }

        if (sub == GNO_V61_WL_TX_KV) {
            uint32_t key = (uint32_t)(rng & 0x1FFFu) + 1u;
            uint32_t val_lo = (uint32_t)(rng >> 32);
            if ((i & 7u) == 0u) {
                prog[pc++] = gno_v61_pack_insn(GNO_OP_TX_BEGIN, 0, 0, 0, 0, 0);
            }
            prog[pc++] = gno_v61_pack_insn(GNO_OP_MOVI, 1, 0, 0, 0, key);
            prog[pc++] = gno_v61_pack_insn(GNO_OP_MOVI, 2, 0, 0, 0, val_lo);
            prog[pc++] = gno_v61_pack_insn(GNO_OP_MIX64, 2, 2, 0, 0, key);
            if ((i & 3u) != 3u) {
                prog[pc++] = gno_v61_pack_insn(GNO_OP_KV_PUT, 0, 1, 2, 1, 0);
            } else {
                prog[pc++] = gno_v61_pack_insn(GNO_OP_KV_GET, 3, 1, 0, 1, 0);
            }
            if ((i & 7u) == 7u) {
                if ((i & 31u) == 31u) {
                    prog[pc++] = gno_v61_pack_insn(GNO_OP_TX_ABORT, 0, 0, 0, 0, 0);
                } else {
                    prog[pc++] = gno_v61_pack_insn(GNO_OP_TX_COMMIT, 0, 0, 0, 0, 0);
                }
            }
        } else if (sub == GNO_V61_WL_IPC_PIPE) {
            uint32_t base_k = (uint32_t)(rng & 0x0FFFu) + 1u;
            uint32_t val_lo = (uint32_t)(rng >> 32);
            uint16_t cap_id = (uint16_t)(2u + (i & 7u));
            prog[pc++] = gno_v61_pack_insn(GNO_OP_MOVI, 1, 0, 0, 0, base_k);
            prog[pc++] = gno_v61_pack_insn(GNO_OP_MOVI, 2, 0, 0, 0, val_lo);
            prog[pc++] = gno_v61_pack_insn(GNO_OP_KV_PUT, 0, 1, 2, 1, 0);
            prog[pc++] = gno_v61_pack_insn(GNO_OP_IPC_SEND, 0, 1, 0, cap_id, 16u);
            if (i == n_ops / 2u) {
                /* Exercise live capability revocation & fault isolation */
                prog[pc++] = gno_v61_pack_insn(GNO_OP_CAP_REVOKE, 0, 0, 0, 3u, 0);
            }
            prog[pc++] = gno_v61_pack_insn(GNO_OP_IPC_RECV, 4, 0, 0, 0, 0);
        } else if (sub == GNO_V61_WL_FB_RENDER) {
            uint32_t pix = (uint32_t)(rng & (GNO_V61_FB_PIXELS - 1u));
            uint32_t rgba = (uint32_t)(rng >> 32) | 0xFF000000u;
            prog[pc++] = gno_v61_pack_insn(GNO_OP_MOVI, 1, 0, 0, 0, pix);
            prog[pc++] = gno_v61_pack_insn(GNO_OP_MOVI, 2, 0, 0, 0, rgba);
            prog[pc++] = gno_v61_pack_insn(GNO_OP_FB_PLOT, 0, 1, 2, 10u, 0);
        } else { /* GNO_V61_WL_TENSOR_SVC */
            uint32_t base_i = (uint32_t)(rng & (GNO_V61_TENSOR_LEN - 1u));
            uint32_t bias = (uint32_t)(rng >> 32);
            prog[pc++] = gno_v61_pack_insn(GNO_OP_MOVI, 1, 0, 0, 0, base_i);
            prog[pc++] = gno_v61_pack_insn(GNO_OP_MOVI, 2, 0, 0, 0, bias);
            prog[pc++] = gno_v61_pack_insn(GNO_OP_TENSOR_MAC, 5, 1, 2, 11u, 32u);
        }

        if (((i + 1u) % epoch_stride) == 0u) {
            /* Commit any open tx before epoch snapshot for clean boundary */
            prog[pc++] = gno_v61_pack_insn(GNO_OP_TX_COMMIT, 0, 0, 0, 0, 0);
            prog[pc++] = gno_v61_pack_insn(GNO_OP_EPOCH_SNAP, 0, 0, 0, 0, 0);
        }
    }

    prog[pc++] = gno_v61_pack_insn(GNO_OP_TX_COMMIT, 0, 0, 0, 0, 0);
    prog[pc++] = gno_v61_pack_insn(GNO_OP_EPOCH_SNAP, 0, 0, 0, 0, 0);
    prog[pc++] = gno_v61_pack_insn(GNO_OP_HALT, 0, 0, 0, 0, 0);

    *out_len = pc;
    return prog;
}

int gno_v61_run_bench(
    uint32_t mode,
    uint32_t workload,
    uint32_t n_ops,
    uint32_t seed,
    const GnoV61Config *cfg,
    GnoV61BenchResult *out
) {
    uint32_t num_epochs = (cfg && cfg->num_epochs > 0u) ? cfg->num_epochs : 8u;
    uint32_t n_insns = 0u;
    uint64_t *prog = compile_workload_program(workload, n_ops, seed, num_epochs, &n_insns);
    if (!prog) return -1;
    int rc = exec_program_internal(mode, workload, prog, n_insns, seed, cfg, out);
    free(prog);
    return rc;
}

int gno_v61_exec_program(
    uint32_t mode,
    const uint64_t *insns,
    uint32_t n_insns,
    uint32_t seed,
    const GnoV61Config *cfg,
    GnoV61BenchResult *out
) {
    return exec_program_internal(mode, 99u, insns, n_insns, seed, cfg, out);
}
