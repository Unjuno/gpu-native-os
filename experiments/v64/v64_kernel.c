/* GPU-Native OS v6.4 Native C11/AVX-512DQ Kernel (`GNO-UNI-LAZY-POOL`)
 *
 * Fixes both negative findings from v6.3:
 *   1. Lazy-Miss-Gated AVX-512DQ 8-Wide `splitmix64` in `IPC_RECV`:
 *      Computes `vmac` unconditionally across 8 lanes, probes present lanes, and ONLY
 *      executes `splitmix64_avx512(vk)` when `miss_mask != 0` (zero wasted work on
 *      dense hits + zero stack reloads of keys).
 *   2. Pattern-5 `GNO_SOP_IPC_PUT_SEND_RECV` Superinstruction Fusion:
 *      Fuses `MOVI rA,k + MOVI rB,v + KV_PUT + IPC_SEND + IPC_RECV` (5 insns -> 1)
 *      when no intervening revocation exists, eliminating ring roundtrips & 80% of
 *      IPC dispatches while preserving 100% exact register/capability semantics.
 *   3. Persistent Spin-Wait `pthread` Worker Pool + Pre-Compiled Zero-Malloc Actor
 *      Programs: Zero `pthread_create` and zero `malloc`/`free` inside timed execution.
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v64.h"

#include <pthread.h>
#include <stdatomic.h>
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

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline __m512i splitmix64_avx512(__m512i x) {
    const __m512i c0 = _mm512_set1_epi64((long long)0x9E3779B97F4A7C15ULL);
    const __m512i c1 = _mm512_set1_epi64((long long)0xBF58476D1CE4E5B9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94D049BB133111EBULL);
    x = _mm512_add_epi64(x, c0);
    x = _mm512_mullo_epi64(_mm512_xor_si512(x, _mm512_srli_epi64(x, 30)), c1);
    x = _mm512_mullo_epi64(_mm512_xor_si512(x, _mm512_srli_epi64(x, 27)), c2);
    return _mm512_xor_si512(x, _mm512_srli_epi64(x, 31));
}
#endif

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

typedef struct __attribute__((aligned(64))) {
    uint32_t keys[GNO_V64_BUCKET_WAYS];
} KeyBlock16;

typedef struct __attribute__((aligned(64))) {
    uint64_t vals[GNO_V64_BUCKET_WAYS];
} ValBlock16;

typedef struct {
    uint32_t cap_id;
    uint32_t perms;
    uint32_t gen_tag;
    uint32_t revoked;
} CapEntry64;

typedef struct {
    uint32_t cap_id;
    uint32_t gen_tag;
    uint32_t base_key;
    uint32_t slice_len;
    uint64_t *copied_buf;
} IpcMsg64;

typedef struct {
    uint32_t slot_idx;
    uint32_t old_key;
    uint64_t old_val;
    uint8_t  old_dirty_bit;
    uint8_t  existed;
} UndoRec64;

typedef struct {
    uint32_t key;
    uint32_t flat_slot;
    uint64_t val;
} CkptRec64;

typedef struct {
    uint8_t  op;
    uint8_t  rd;
    uint8_t  rs1;
    uint8_t  rs2;
    uint16_t cap_id;
    uint16_t aux;     /* For IPC_PUT_SEND_RECV: low 8b = ipc_cap_id, high 8b = slen */
    uint32_t imm1;
    uint32_t imm2;
} FusedInsn64;

#define GNO_V64_MAX_UNDO    4096u
#define GNO_V64_IPC_RING    4096u
#define GNO_V64_CKPT_SLAB   (GNO_V64_MAX_SLOTS * 4u)
#define GNO_V64_BM_WORDS    (GNO_V64_MAX_SLOTS / 64u)
#define GNO_V64_KF_WORDS    (GNO_V64_KEY_FILTER_BITS / 64u)

typedef struct {
    KeyBlock16 key_blocks[GNO_V64_MAX_BUCKETS];
    ValBlock16 val_blocks[GNO_V64_MAX_BUCKETS];
    uint64_t   dirty_bm[GNO_V64_BM_WORDS];
    uint64_t   key_present_bm[GNO_V64_KF_WORDS];
    uint32_t   fb[GNO_V64_FB_PIXELS];
    uint64_t   tensor_a[GNO_V64_TENSOR_LEN];
    uint64_t   tensor_b[GNO_V64_TENSOR_LEN];
    CapEntry64 caps[GNO_V64_MAX_CAPS];
    IpcMsg64   ipc_ring[GNO_V64_IPC_RING];
    UndoRec64  undo_log[GNO_V64_MAX_UNDO];
    CkptRec64  ckpt_slab[GNO_V64_CKPT_SLAB];
    KeyBlock16 rec_keys[GNO_V64_MAX_BUCKETS];
    ValBlock16 rec_vals[GNO_V64_MAX_BUCKETS];
} UniSlab64;

static UniSlab64 *g_slabs64[GNO_V64_MAX_WORKERS] = { NULL, NULL, NULL, NULL };

static UniSlab64 *acquire_slab64(uint32_t wid) {
    wid &= (GNO_V64_MAX_WORKERS - 1u);
    if (!g_slabs64[wid]) {
        void *ptr = NULL;
        if (posix_memalign(&ptr, 64, sizeof(UniSlab64)) != 0 || !ptr) return NULL;
        g_slabs64[wid] = (UniSlab64 *)ptr;
    }
    return g_slabs64[wid];
}

static inline uint32_t detect_simd_bits64(uint32_t mode) {
    if (mode == GNO_V64_MODE_POSIX_EMU) return 64u;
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

static inline int probe_bucket_scalar64(const KeyBlock16 *kb, uint32_t key, int *out_empty) {
    int empty = -1;
    for (int i = 0; i < (int)GNO_V64_BUCKET_WAYS; i++) {
        uint32_t k = kb->keys[i];
        if (k == key) return i;
        if (k == 0u && empty < 0) empty = i;
    }
    if (out_empty) *out_empty = empty;
    return -1;
}

static inline int probe_bucket_simd16_64(const KeyBlock16 *kb, uint32_t key, int *out_empty) {
#if defined(__AVX512F__)
    __m512i kv = _mm512_load_si512((const void *)kb->keys);
    __mmask16 hm = _mm512_cmpeq_epi32_mask(kv, _mm512_set1_epi32((int)key));
    if (hm != 0) return __builtin_ctz((unsigned int)hm);
    if (out_empty) {
        __mmask16 em = _mm512_cmpeq_epi32_mask(kv, _mm512_setzero_si512());
        *out_empty = (em != 0) ? __builtin_ctz((unsigned int)em) : -1;
    }
    return -1;
#else
    return probe_bucket_scalar64(kb, key, out_empty);
#endif
}

static inline int kv_get64(
    const KeyBlock16 *kblocks, const ValBlock16 *vblocks,
    uint32_t b_mask, uint32_t key, uint64_t *out_val, int use_simd, int use_quad
) {
    uint32_t b = ((key * 2654435761u) >> 4) & b_mask;
    uint32_t step = 1u;
    for (uint32_t p = 0u; p <= b_mask; p++) {
        int empty = -1;
        int sl = use_simd
            ? probe_bucket_simd16_64(&kblocks[b], key, &empty)
            : probe_bucket_scalar64(&kblocks[b], key, &empty);
        if (sl >= 0) {
            *out_val = vblocks[b].vals[sl];
            return 1;
        }
        if (empty >= 0) return 0;
        b = (b + (use_quad ? step++ : 1u)) & b_mask;
    }
    return 0;
}

static inline uint32_t kv_put64(
    KeyBlock16 *kblocks, ValBlock16 *vblocks, uint64_t *dirty_bm,
    uint64_t *key_present_bm, uint32_t b_mask, uint32_t key, uint64_t val,
    int use_simd, int use_quad, UndoRec64 *undo_out, uint64_t *overflows
) {
    if (key_present_bm) {
        uint32_t kf = key & (GNO_V64_KEY_FILTER_BITS - 1u);
        key_present_bm[kf >> 6] |= (1ULL << (kf & 63u));
    }
    uint32_t b = ((key * 2654435761u) >> 4) & b_mask;
    uint32_t step = 1u;
    for (uint32_t p = 0u; p <= b_mask; p++) {
        int empty = -1;
        int sl = use_simd
            ? probe_bucket_simd16_64(&kblocks[b], key, &empty)
            : probe_bucket_scalar64(&kblocks[b], key, &empty);
        if (sl >= 0) {
            uint32_t flat = (b << 4) | (uint32_t)sl;
            if (undo_out) {
                undo_out->slot_idx = flat;
                undo_out->old_key = kblocks[b].keys[sl];
                undo_out->old_val = vblocks[b].vals[sl];
                undo_out->old_dirty_bit = (uint8_t)((dirty_bm[flat >> 6] >> (flat & 63u)) & 1ULL);
                undo_out->existed = 1u;
            }
            vblocks[b].vals[sl] = val;
            dirty_bm[flat >> 6] |= (1ULL << (flat & 63u));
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
            return flat;
        }
        if (overflows) (*overflows)++;
        b = (b + (use_quad ? step++ : 1u)) & b_mask;
    }
    return 0xFFFFFFFFu;
}

static inline uint64_t tensor_mac_vec64_64(
    const uint64_t *ta, const uint64_t *tb, uint32_t base_i, uint32_t len, uint64_t acc, uint64_t bias
) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (len >= 8u && (base_i + len) <= GNO_V64_TENSOR_LEN) {
        __m512i vbias = _mm512_set1_epi64((long long)bias);
        __m512i vacc = _mm512_setzero_si512();
        uint32_t j = 0u;
        for (; j + 8u <= len; j += 8u) {
            __m512i va = _mm512_loadu_si512((const void *)&ta[base_i + j]);
            __m512i vb = _mm512_loadu_si512((const void *)&tb[base_i + j]);
            __m512i vp = _mm512_mullo_epi64(va, vb);
            vacc = _mm512_add_epi64(vacc, _mm512_add_epi64(vp, vbias));
        }
        acc += (uint64_t)_mm512_reduce_add_epi64(vacc);
        for (; j < len; j++) acc += ta[base_i + j] * tb[base_i + j] + bias;
        return acc;
    }
#endif
    for (uint32_t j = 0u; j < len; j++) {
        uint32_t idx = (base_i + j) & (GNO_V64_TENSOR_LEN - 1u);
        acc += ta[idx] * tb[idx] + bias;
    }
    return acc;
}

/* ============================================================================
 * Peephole Superinstruction Fusion (Patterns 1..5, including IPC_PUT_SEND_RECV)
 * ============================================================================ */
static uint32_t lower_to_fused64(
    const uint64_t *insns, uint32_t n_insns, int enable_fusion, int enable_ipc_fusion,
    FusedInsn64 *out_buf, uint64_t *out_fused_cnt
) {
    uint32_t out_n = 0u;
    uint64_t fused = 0ULL;
    uint32_t i = 0u;
    while (i < n_insns) {
        uint64_t w0 = insns[i];
        uint8_t op0 = (uint8_t)(w0 >> 56);
        uint8_t rd0 = (uint8_t)((w0 >> 52) & 0xFu);
        uint32_t imm0 = (uint32_t)(w0 & 0xFFFFFFFFu);

        if (enable_fusion && op0 == GNO_OP_MOVI && (i + 2u) < n_insns) {
            uint64_t w1 = insns[i + 1u];
            uint8_t op1 = (uint8_t)(w1 >> 56);
            uint8_t rd1 = (uint8_t)((w1 >> 52) & 0xFu);
            uint32_t imm1 = (uint32_t)(w1 & 0xFFFFFFFFu);

            if (op1 == GNO_OP_MOVI && rd0 != rd1) {
                uint64_t w2 = insns[i + 2u];
                uint8_t op2 = (uint8_t)(w2 >> 56);
                uint8_t rd2 = (uint8_t)((w2 >> 52) & 0xFu);
                uint8_t rs1_2 = (uint8_t)((w2 >> 48) & 0xFu);
                uint8_t rs2_2 = (uint8_t)((w2 >> 44) & 0xFu);
                uint16_t cap2 = (uint16_t)((w2 >> 32) & 0xFFFu);
                uint32_t imm2 = (uint32_t)(w2 & 0xFFFFFFFFu);

                /* Pattern 5: MOVI rA,k + MOVI rB,v + KV_PUT rA,rB,c1 + IPC_SEND rA,c2,slen + IPC_RECV rd */
                if (enable_ipc_fusion && op2 == GNO_OP_KV_PUT && rs1_2 == rd0 && rs2_2 == rd1 && (i + 4u) < n_insns) {
                    uint64_t w3 = insns[i + 3u];
                    uint64_t w4 = insns[i + 4u];
                    uint8_t op3 = (uint8_t)(w3 >> 56);
                    uint8_t rs1_3 = (uint8_t)((w3 >> 48) & 0xFu);
                    uint16_t cap3 = (uint16_t)((w3 >> 32) & 0xFFFu);
                    uint32_t imm3 = (uint32_t)(w3 & 0xFFFFFFFFu);
                    uint8_t op4 = (uint8_t)(w4 >> 56);
                    uint8_t rd4 = (uint8_t)((w4 >> 52) & 0xFu);
                    if (op3 == GNO_OP_IPC_SEND && rs1_3 == rd0 && op4 == GNO_OP_IPC_RECV &&
                        rd4 != rd0 && rd4 != rd1 && cap3 < 256u && imm3 <= 255u) {
                        out_buf[out_n].op = GNO_SOP_IPC_PUT_SEND_RECV;
                        out_buf[out_n].rd = rd4;
                        out_buf[out_n].rs1 = rd0;
                        out_buf[out_n].rs2 = rd1;
                        out_buf[out_n].cap_id = cap2;
                        out_buf[out_n].aux = (uint16_t)((imm3 << 8) | (cap3 & 0xFFu));
                        out_buf[out_n].imm1 = imm0;
                        out_buf[out_n].imm2 = imm1;
                        out_n++;
                        fused++;
                        i += 5u;
                        continue;
                    }
                }

                if (op2 == GNO_OP_MIX64 && rd2 == rd1 && rs1_2 == rd1 && imm2 == imm0 && (i + 3u) < n_insns) {
                    uint64_t w3 = insns[i + 3u];
                    uint8_t op3 = (uint8_t)(w3 >> 56);
                    uint8_t rd3 = (uint8_t)((w3 >> 52) & 0xFu);
                    uint8_t rs1_3 = (uint8_t)((w3 >> 48) & 0xFu);
                    uint8_t rs2_3 = (uint8_t)((w3 >> 44) & 0xFu);
                    uint16_t cap3 = (uint16_t)((w3 >> 32) & 0xFFFu);
                    if (op3 == GNO_OP_KV_PUT && rs1_3 == rd0 && rs2_3 == rd1) {
                        out_buf[out_n].op = GNO_SOP_KV_PUT_MIX;
                        out_buf[out_n].rd = 0u;
                        out_buf[out_n].rs1 = rd0;
                        out_buf[out_n].rs2 = rd1;
                        out_buf[out_n].cap_id = cap3;
                        out_buf[out_n].aux = 0u;
                        out_buf[out_n].imm1 = imm0;
                        out_buf[out_n].imm2 = imm1;
                        out_n++;
                        fused++;
                        i += 4u;
                        continue;
                    }
                    if (op3 == GNO_OP_KV_GET && rs1_3 == rd0 && rd3 != rd0 && rd3 != rd1) {
                        out_buf[out_n].op = GNO_SOP_KV_GET_MIX;
                        out_buf[out_n].rd = rd3;
                        out_buf[out_n].rs1 = rd0;
                        out_buf[out_n].rs2 = rd1;
                        out_buf[out_n].cap_id = cap3;
                        out_buf[out_n].aux = 0u;
                        out_buf[out_n].imm1 = imm0;
                        out_buf[out_n].imm2 = imm1;
                        out_n++;
                        fused++;
                        i += 4u;
                        continue;
                    }
                }
                if (op2 == GNO_OP_FB_PLOT && rs1_2 == rd0 && rs2_2 == rd1) {
                    out_buf[out_n].op = GNO_SOP_FB_PLOT_IMM;
                    out_buf[out_n].rd = 0u;
                    out_buf[out_n].rs1 = rd0;
                    out_buf[out_n].rs2 = rd1;
                    out_buf[out_n].cap_id = cap2;
                    out_buf[out_n].aux = 0u;
                    out_buf[out_n].imm1 = imm0;
                    out_buf[out_n].imm2 = imm1;
                    out_n++;
                    fused++;
                    i += 3u;
                    continue;
                }
                if (op2 == GNO_OP_TENSOR_MAC && rs1_2 == rd0 && rs2_2 == rd1 && rd2 != rd0 && rd2 != rd1 && imm2 <= 65535u) {
                    out_buf[out_n].op = GNO_SOP_TENSOR_MAC_IMM;
                    out_buf[out_n].rd = rd2;
                    out_buf[out_n].rs1 = rd0;
                    out_buf[out_n].rs2 = rd1;
                    out_buf[out_n].cap_id = cap2;
                    out_buf[out_n].aux = (uint16_t)imm2;
                    out_buf[out_n].imm1 = imm0;
                    out_buf[out_n].imm2 = imm1;
                    out_n++;
                    fused++;
                    i += 3u;
                    continue;
                }
            }
        }

        out_buf[out_n].op = op0;
        out_buf[out_n].rd = rd0;
        out_buf[out_n].rs1 = (uint8_t)((w0 >> 48) & 0xFu);
        out_buf[out_n].rs2 = (uint8_t)((w0 >> 44) & 0xFu);
        out_buf[out_n].cap_id = (uint16_t)((w0 >> 32) & 0xFFFu);
        out_buf[out_n].aux = 0u;
        out_buf[out_n].imm1 = imm0;
        out_buf[out_n].imm2 = 0u;
        out_n++;
        i++;
    }
    *out_fused_cnt = fused;
    return out_n;
}

typedef struct {
    UniSlab64 *s;
    const FusedInsn64 *insns;
    uint32_t n_insns;
    uint32_t n_buckets;
    uint32_t b_mask;
    uint32_t bm_words;
    int is_posix;
    int use_simd;
    int use_quad;
    int use_lazy_vec_ipc;
    CkptRec64 *posix_full_snap;
    uint32_t posix_full_snap_len;
    uint32_t ckpt_len;
    double t_ipc_total;
    double t_ckpt_total;
    uint64_t kv_xor;
    uint64_t ipc_xor;
    uint64_t tensor_xor;
    GnoV64BenchResult *out;
} ExecCtx64;

static inline void exec_kv_put64(
    ExecCtx64 *ctx, uint64_t raw_k, uint64_t val, uint16_t cap_id, int in_tx, uint32_t *undo_len
) {
    UniSlab64 *s = ctx->s;
    if (cap_id >= GNO_V64_MAX_CAPS || s->caps[cap_id].revoked ||
        !(s->caps[cap_id].perms & GNO_V64_CAP_WRITE)) {
        ctx->out->cap_faults++;
        return;
    }
    uint32_t key = normalize_key(raw_k);
    UndoRec64 *ur = (in_tx && *undo_len < GNO_V64_MAX_UNDO) ? &s->undo_log[*undo_len] : NULL;
    uint64_t *kfbm = ctx->is_posix ? NULL : s->key_present_bm;
    uint32_t flat = kv_put64(
        s->key_blocks, s->val_blocks, s->dirty_bm, kfbm,
        ctx->b_mask, key, val, ctx->use_simd, ctx->use_quad, ur, &ctx->out->bucket_overflows
    );
    if (flat != 0xFFFFFFFFu) {
        if (in_tx && ur) (*undo_len)++;
        else ctx->out->committed_writes++;
    }
}

static inline uint64_t exec_kv_get64(ExecCtx64 *ctx, uint64_t raw_k, uint16_t cap_id) {
    UniSlab64 *s = ctx->s;
    if (cap_id >= GNO_V64_MAX_CAPS || s->caps[cap_id].revoked ||
        !(s->caps[cap_id].perms & GNO_V64_CAP_READ)) {
        ctx->out->cap_faults++;
        return 0ULL;
    }
    uint32_t key = normalize_key(raw_k);
    uint64_t v = 0ULL;
    int may_exist = 1;
    if (!ctx->is_posix) {
        uint32_t kf = key & (GNO_V64_KEY_FILTER_BITS - 1u);
        if ((s->key_present_bm[kf >> 6] & (1ULL << (kf & 63u))) == 0ULL) may_exist = 0;
    }
    if (!may_exist || !kv_get64(s->key_blocks, s->val_blocks, ctx->b_mask, key, &v, ctx->use_simd, ctx->use_quad)) {
        v = splitmix64((uint64_t)key);
    }
    ctx->kv_xor ^= splitmix64(((uint64_t)key << 32) ^ v);
    return v;
}

/* Lazy-Miss-Gated AVX-512DQ 8-Wide IPC Slice Read (zero wasted vdef work on dense hits!) */
static inline uint64_t ipc_slice_read_lazy_avx512(
    ExecCtx64 *ctx, uint32_t cap_id, uint32_t base_key, uint32_t slice_len
) {
    UniSlab64 *s = ctx->s;
    const uint64_t *kfbm = s->key_present_bm;
    uint64_t cid_hi = (uint64_t)cap_id << 40;
    uint64_t acc = 0ULL;
    uint32_t j = 0u;

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (ctx->use_lazy_vec_ipc) {
        const __m512i vcid = _mm512_set1_epi64((long long)cid_hi);
        const __m512i voff = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
        const __m512i vmask31 = _mm512_set1_epi64(0x7FFFFFFFLL);
        __m512i vacc = _mm512_setzero_si512();
        uint64_t skipped_vdef = 0ULL;

        for (; j + 8u <= slice_len; j += 8u) {
            uint64_t bk = (uint64_t)base_key + (uint64_t)j;
            __m512i vk = _mm512_and_si512(_mm512_add_epi64(_mm512_set1_epi64((long long)bk), voff), vmask31);
            int safe_lin = (bk >= 1ULL && (bk + 7ULL) <= 0x7FFFFFFFULL);
            if (__builtin_expect(!safe_lin, 0)) {
                __mmask8 zm = _mm512_cmpeq_epi64_mask(vk, _mm512_setzero_si512());
                vk = _mm512_mask_mov_epi64(vk, zm, _mm512_set1_epi64(1));
            }
            /* vmac is ALWAYS needed across all 8 lanes */
            __m512i vmac = splitmix64_avx512(_mm512_or_si512(vcid, vk));

            uint64_t vals[8] __attribute__((aligned(64)));
            unsigned int miss_mask = 0u;
            for (uint32_t l = 0u; l < 8u; l++) {
                uint32_t k = safe_lin ? (uint32_t)(bk + l) : normalize_key(bk + l);
                uint32_t kf = k & (GNO_V64_KEY_FILTER_BITS - 1u);
                if ((kfbm[kf >> 6] & (1ULL << (kf & 63u))) == 0ULL) {
                    miss_mask |= (1u << l);
                    vals[l] = 0ULL;
                } else {
                    uint64_t v = 0ULL;
                    if (kv_get64(s->key_blocks, s->val_blocks, ctx->b_mask, k, &v, 1, ctx->use_quad)) {
                        vals[l] = v;
                    } else {
                        miss_mask |= (1u << l);
                        vals[l] = 0ULL;
                    }
                }
            }
            __m512i vval = _mm512_load_si512((const void *)vals);
            if (miss_mask == 0u) {
                skipped_vdef++;
            } else {
                /* Lazy vdef: only computed when at least 1 lane missed! */
                __m512i vdef = splitmix64_avx512(vk);
                vval = _mm512_mask_mov_epi64(vval, (__mmask8)miss_mask, vdef);
            }
            vacc = _mm512_xor_si512(vacc, _mm512_xor_si512(vmac, vval));
        }
        ctx->out->lazy_vdef_skipped += skipped_vdef;
        uint64_t red[8] __attribute__((aligned(64)));
        _mm512_store_si512((void *)red, vacc);
        acc ^= (red[0] ^ red[1] ^ red[2] ^ red[3] ^ red[4] ^ red[5] ^ red[6] ^ red[7]);
    }
#endif
    for (; j < slice_len; j++) {
        uint32_t k = normalize_key((uint64_t)base_key + (uint64_t)j);
        uint32_t kf = k & (GNO_V64_KEY_FILTER_BITS - 1u);
        uint64_t v = 0ULL;
        if ((kfbm[kf >> 6] & (1ULL << (kf & 63u))) == 0ULL ||
            !kv_get64(s->key_blocks, s->val_blocks, ctx->b_mask, k, &v, ctx->use_simd, ctx->use_quad)) {
            v = splitmix64((uint64_t)k);
        }
        acc ^= splitmix64(cid_hi | (uint64_t)k) ^ v;
    }
    return acc;
}

static inline void exec_ipc_send64(
    ExecCtx64 *ctx, uint64_t raw_base, uint16_t cap_id, uint32_t slen_in, uint32_t *ipc_tail
) {
    double ti0 = now_us();
    UniSlab64 *s = ctx->s;
    if (cap_id >= GNO_V64_MAX_CAPS || s->caps[cap_id].revoked ||
        !(s->caps[cap_id].perms & GNO_V64_CAP_IPC)) {
        ctx->out->cap_faults++;
        ctx->t_ipc_total += (now_us() - ti0);
        return;
    }
    uint32_t base_key = normalize_key(raw_base);
    uint32_t slen = (slen_in == 0u) ? 1u : slen_in;
    uint32_t idx = (*ipc_tail) & (GNO_V64_IPC_RING - 1u);
    s->ipc_ring[idx].cap_id = cap_id;
    s->ipc_ring[idx].gen_tag = s->caps[cap_id].gen_tag;
    s->ipc_ring[idx].base_key = base_key;
    s->ipc_ring[idx].slice_len = slen;
    if (ctx->is_posix) {
        uint64_t *buf = (uint64_t *)malloc((size_t)slen * sizeof(uint64_t));
        ctx->out->hot_alloc_calls++;
        if (buf) {
            for (uint32_t j = 0u; j < slen; j++) {
                uint32_t k = normalize_key((uint64_t)base_key + (uint64_t)j);
                uint64_t v = 0ULL;
                if (!kv_get64(s->key_blocks, s->val_blocks, ctx->b_mask, k, &v, 0, 0)) v = splitmix64((uint64_t)k);
                buf[j] = v;
            }
            ctx->out->ipc_payload_copied_bytes += (uint64_t)slen * 8ULL;
        }
        s->ipc_ring[idx].copied_buf = buf;
    } else {
        s->ipc_ring[idx].copied_buf = NULL;
    }
    (*ipc_tail)++;
    ctx->t_ipc_total += (now_us() - ti0);
}

static inline uint64_t exec_ipc_recv64(ExecCtx64 *ctx, uint32_t *ipc_head, uint32_t ipc_tail) {
    double ti0 = now_us();
    UniSlab64 *s = ctx->s;
    if (*ipc_head == ipc_tail) {
        ctx->t_ipc_total += (now_us() - ti0);
        return 0ULL;
    }
    uint32_t idx = (*ipc_head) & (GNO_V64_IPC_RING - 1u);
    IpcMsg64 msg = s->ipc_ring[idx];
    (*ipc_head)++;

    if (msg.cap_id >= GNO_V64_MAX_CAPS || s->caps[msg.cap_id].revoked ||
        s->caps[msg.cap_id].gen_tag != msg.gen_tag ||
        !(s->caps[msg.cap_id].perms & GNO_V64_CAP_READ)) {
        ctx->out->cap_faults++;
        if (msg.copied_buf) free(msg.copied_buf);
        ctx->t_ipc_total += (now_us() - ti0);
        return 0ULL;
    }

    uint64_t acc = 0ULL;
    if (ctx->is_posix && msg.copied_buf) {
        uint64_t cid_hi = (uint64_t)msg.cap_id << 40;
        for (uint32_t j = 0u; j < msg.slice_len; j++) {
            uint32_t k = normalize_key((uint64_t)msg.base_key + (uint64_t)j);
            acc ^= splitmix64(cid_hi | (uint64_t)k) ^ msg.copied_buf[j];
        }
        free(msg.copied_buf);
    } else {
        acc = ipc_slice_read_lazy_avx512(ctx, msg.cap_id, msg.base_key, msg.slice_len);
    }
    ctx->ipc_xor ^= acc;
    ctx->out->ipc_msgs_delivered++;
    ctx->t_ipc_total += (now_us() - ti0);
    return acc;
}

static inline void exec_epoch_snap64(ExecCtx64 *ctx) {
    double tc0 = now_us();
    UniSlab64 *s = ctx->s;
    if (ctx->is_posix) {
        uint32_t total_slots = ctx->n_buckets * GNO_V64_BUCKET_WAYS;
        CkptRec64 *snap = (CkptRec64 *)malloc((size_t)total_slots * sizeof(CkptRec64));
        ctx->out->hot_alloc_calls++;
        uint32_t cnt = 0u;
        if (snap) {
            for (uint32_t b = 0u; b < ctx->n_buckets; b++) {
                for (uint32_t sl = 0u; sl < GNO_V64_BUCKET_WAYS; sl++) {
                    uint32_t k = s->key_blocks[b].keys[sl];
                    if (k != 0u) {
                        snap[cnt].key = k;
                        snap[cnt].flat_slot = (b << 4) | sl;
                        snap[cnt].val = s->val_blocks[b].vals[sl];
                        cnt++;
                    }
                }
            }
            free(ctx->posix_full_snap);
            ctx->posix_full_snap = snap;
            ctx->posix_full_snap_len = cnt;
            ctx->out->ckpt_bytes_written += (uint64_t)total_slots * (uint64_t)sizeof(CkptRec64);
        }
    } else {
        uint32_t written = 0u;
        for (uint32_t w = 0u; w < ctx->bm_words; w++) {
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
                if (k != 0u && ctx->ckpt_len < GNO_V64_CKPT_SLAB) {
                    s->ckpt_slab[ctx->ckpt_len].key = k;
                    s->ckpt_slab[ctx->ckpt_len].flat_slot = flat;
                    s->ckpt_slab[ctx->ckpt_len].val = s->val_blocks[b].vals[sl];
                    ctx->ckpt_len++;
                    written++;
                }
            }
        }
        ctx->out->ckpt_bytes_written += (uint64_t)written * (uint64_t)sizeof(CkptRec64);
    }
    ctx->t_ckpt_total += (now_us() - tc0);
}

static inline void exec_fb_plot64(ExecCtx64 *ctx, uint64_t raw_pix, uint64_t raw_rgba, uint16_t cap_id) {
    UniSlab64 *s = ctx->s;
    if (cap_id >= GNO_V64_MAX_CAPS || s->caps[cap_id].revoked ||
        !(s->caps[cap_id].perms & GNO_V64_CAP_FB)) {
        ctx->out->cap_faults++;
        return;
    }
    uint32_t pix = (uint32_t)(raw_pix & (GNO_V64_FB_PIXELS - 1u));
    uint32_t rgba = (uint32_t)(raw_rgba & 0xFFFFFFFFu);
    if (ctx->is_posix) {
        uint32_t *tmp = (uint32_t *)malloc(sizeof(uint32_t));
        ctx->out->hot_alloc_calls++;
        if (tmp) { *tmp = rgba; s->fb[pix] = *tmp; free(tmp); }
    } else {
        s->fb[pix] = rgba;
    }
    ctx->out->fb_pixels_written++;
}

static inline void exec_tensor_mac64(
    ExecCtx64 *ctx, uint64_t *regs, uint8_t rd, uint64_t raw_base, uint64_t bias, uint16_t cap_id, uint32_t len_in
) {
    UniSlab64 *s = ctx->s;
    if (cap_id >= GNO_V64_MAX_CAPS || s->caps[cap_id].revoked ||
        !(s->caps[cap_id].perms & GNO_V64_CAP_TENSOR)) {
        ctx->out->cap_faults++;
        return;
    }
    uint32_t base_i = (uint32_t)(raw_base & (GNO_V64_TENSOR_LEN - 1u));
    uint32_t len = (len_in == 0u) ? 1u : len_in;
    uint64_t acc = regs[rd];
    if (ctx->is_posix) {
        uint64_t *ta = (uint64_t *)malloc((size_t)len * sizeof(uint64_t));
        uint64_t *tb = (uint64_t *)malloc((size_t)len * sizeof(uint64_t));
        ctx->out->hot_alloc_calls += 2ULL;
        if (ta && tb) {
            for (uint32_t j = 0u; j < len; j++) {
                uint32_t idx = (base_i + j) & (GNO_V64_TENSOR_LEN - 1u);
                ta[j] = s->tensor_a[idx];
                tb[j] = s->tensor_b[idx];
            }
            for (uint32_t j = 0u; j < len; j++) acc += ta[j] * tb[j] + bias;
        }
        free(ta);
        free(tb);
    } else {
        acc = tensor_mac_vec64_64(s->tensor_a, s->tensor_b, base_i, len, acc, bias);
    }
    regs[rd] = acc;
    ctx->tensor_xor ^= splitmix64(acc ^ (uint64_t)base_i);
    ctx->out->tensor_macs += (uint64_t)len;
}

static __attribute__((noinline)) void run_fused_loop64(ExecCtx64 *ctx) {
    static const void *tbl[256];
    static int tbl_init = 0;
    if (!tbl_init) {
        for (int i = 0; i < 256; i++) tbl[i] = &&L_NOP;
        tbl[GNO_OP_MOVI]               = &&L_MOVI;
        tbl[GNO_OP_ADD]                = &&L_ADD;
        tbl[GNO_OP_SUB]                = &&L_SUB;
        tbl[GNO_OP_MUL]                = &&L_MUL;
        tbl[GNO_OP_XOR]                = &&L_XOR;
        tbl[GNO_OP_SHL]                = &&L_SHL;
        tbl[GNO_OP_SHR]                = &&L_SHR;
        tbl[GNO_OP_MIX64]              = &&L_MIX64;
        tbl[GNO_OP_TX_BEGIN]           = &&L_TX_BEGIN;
        tbl[GNO_OP_TX_COMMIT]          = &&L_TX_COMMIT;
        tbl[GNO_OP_TX_ABORT]           = &&L_TX_ABORT;
        tbl[GNO_OP_KV_PUT]             = &&L_KV_PUT;
        tbl[GNO_OP_KV_GET]             = &&L_KV_GET;
        tbl[GNO_OP_IPC_SEND]           = &&L_IPC_SEND;
        tbl[GNO_OP_IPC_RECV]           = &&L_IPC_RECV;
        tbl[GNO_OP_CAP_REVOKE]         = &&L_CAP_REVOKE;
        tbl[GNO_OP_FB_PLOT]            = &&L_FB_PLOT;
        tbl[GNO_OP_TENSOR_MAC]         = &&L_TENSOR_MAC;
        tbl[GNO_OP_EPOCH_SNAP]         = &&L_EPOCH_SNAP;
        tbl[GNO_SOP_KV_PUT_MIX]        = &&L_SOP_KV_PUT_MIX;
        tbl[GNO_SOP_KV_GET_MIX]        = &&L_SOP_KV_GET_MIX;
        tbl[GNO_SOP_FB_PLOT_IMM]       = &&L_SOP_FB_PLOT_IMM;
        tbl[GNO_SOP_TENSOR_MAC_IMM]    = &&L_SOP_TENSOR_MAC_IMM;
        tbl[GNO_SOP_IPC_PUT_SEND_RECV] = &&L_SOP_IPC_PUT_SEND_RECV;
        tbl[GNO_OP_HALT]               = &&L_HALT;
        tbl_init = 1;
    }

    uint64_t regs[GNO_V64_NUM_REGS];
    memset(regs, 0, sizeof(regs));
    uint32_t ipc_head = 0u, ipc_tail = 0u, undo_len = 0u;
    int in_tx = 0;

    const FusedInsn64 *insns = ctx->insns;
    uint32_t n = ctx->n_insns;
    uint32_t pc = 0u;
    FusedInsn64 f;
    memset(&f, 0, sizeof(f));

#define DISPATCH_F() do { \
    if (pc >= n) goto L_HALT; \
    f = insns[pc++]; \
    goto *tbl[f.op]; \
} while (0)

    DISPATCH_F();

L_NOP:   DISPATCH_F();
L_MOVI:  regs[f.rd] = (uint64_t)f.imm1; DISPATCH_F();
L_ADD:   regs[f.rd] = regs[f.rs1] + regs[f.rs2]; DISPATCH_F();
L_SUB:   regs[f.rd] = regs[f.rs1] - regs[f.rs2]; DISPATCH_F();
L_MUL:   regs[f.rd] = regs[f.rs1] * regs[f.rs2]; DISPATCH_F();
L_XOR:   regs[f.rd] = regs[f.rs1] ^ regs[f.rs2]; DISPATCH_F();
L_SHL:   regs[f.rd] = regs[f.rs1] << (f.imm1 & 63u); DISPATCH_F();
L_SHR:   regs[f.rd] = regs[f.rs1] >> (f.imm1 & 63u); DISPATCH_F();
L_MIX64: regs[f.rd] = splitmix64(regs[f.rs1] ^ (uint64_t)f.imm1); DISPATCH_F();
L_TX_BEGIN: in_tx = 1; undo_len = 0u; DISPATCH_F();
L_TX_COMMIT:
    if (in_tx) { ctx->out->committed_tx++; ctx->out->committed_writes += undo_len; undo_len = 0u; in_tx = 0; }
    DISPATCH_F();
L_TX_ABORT:
    if (in_tx) {
        for (int u = (int)undo_len - 1; u >= 0; u--) {
            UndoRec64 *ur = &ctx->s->undo_log[u];
            uint32_t b = ur->slot_idx >> 4;
            uint32_t sl = ur->slot_idx & 15u;
            if (ur->existed) {
                ctx->s->key_blocks[b].keys[sl] = ur->old_key;
                ctx->s->val_blocks[b].vals[sl] = ur->old_val;
            } else {
                ctx->s->key_blocks[b].keys[sl] = 0u;
                ctx->s->val_blocks[b].vals[sl] = 0ULL;
            }
            if (!ur->old_dirty_bit) ctx->s->dirty_bm[ur->slot_idx >> 6] &= ~(1ULL << (ur->slot_idx & 63u));
            ctx->out->slot_direct_undos++;
        }
        ctx->out->aborted_tx++;
        undo_len = 0u;
        in_tx = 0;
    }
    DISPATCH_F();
L_KV_PUT: exec_kv_put64(ctx, regs[f.rs1], regs[f.rs2], f.cap_id, in_tx, &undo_len); DISPATCH_F();
L_KV_GET: regs[f.rd] = exec_kv_get64(ctx, regs[f.rs1], f.cap_id); DISPATCH_F();
L_IPC_SEND: exec_ipc_send64(ctx, regs[f.rs1], f.cap_id, f.imm1, &ipc_tail); DISPATCH_F();
L_IPC_RECV: regs[f.rd] = exec_ipc_recv64(ctx, &ipc_head, ipc_tail); DISPATCH_F();
L_CAP_REVOKE:
    if (f.cap_id < GNO_V64_MAX_CAPS) { ctx->s->caps[f.cap_id].revoked = 1u; ctx->s->caps[f.cap_id].gen_tag++; }
    DISPATCH_F();
L_FB_PLOT: exec_fb_plot64(ctx, regs[f.rs1], regs[f.rs2], f.cap_id); DISPATCH_F();
L_TENSOR_MAC: exec_tensor_mac64(ctx, regs, f.rd, regs[f.rs1], regs[f.rs2], f.cap_id, f.imm1); DISPATCH_F();
L_EPOCH_SNAP: exec_epoch_snap64(ctx); DISPATCH_F();

L_SOP_KV_PUT_MIX: {
    uint64_t k = (uint64_t)f.imm1;
    uint64_t v = splitmix64((uint64_t)f.imm2 ^ k);
    regs[f.rs1] = k;
    regs[f.rs2] = v;
    exec_kv_put64(ctx, k, v, f.cap_id, in_tx, &undo_len);
    DISPATCH_F();
}
L_SOP_KV_GET_MIX: {
    uint64_t k = (uint64_t)f.imm1;
    uint64_t v = splitmix64((uint64_t)f.imm2 ^ k);
    regs[f.rs1] = k;
    regs[f.rs2] = v;
    regs[f.rd] = exec_kv_get64(ctx, k, f.cap_id);
    DISPATCH_F();
}
L_SOP_FB_PLOT_IMM: {
    regs[f.rs1] = (uint64_t)f.imm1;
    regs[f.rs2] = (uint64_t)f.imm2;
    exec_fb_plot64(ctx, (uint64_t)f.imm1, (uint64_t)f.imm2, f.cap_id);
    DISPATCH_F();
}
L_SOP_TENSOR_MAC_IMM: {
    regs[f.rs1] = (uint64_t)f.imm1;
    regs[f.rs2] = (uint64_t)f.imm2;
    exec_tensor_mac64(ctx, regs, f.rd, (uint64_t)f.imm1, (uint64_t)f.imm2, f.cap_id, (uint32_t)f.aux);
    DISPATCH_F();
}
L_SOP_IPC_PUT_SEND_RECV: {
    uint64_t k = (uint64_t)f.imm1;
    uint64_t v = (uint64_t)f.imm2;
    regs[f.rs1] = k;
    regs[f.rs2] = v;
    exec_kv_put64(ctx, k, v, f.cap_id, in_tx, &undo_len);
    uint16_t ipc_cid = f.aux & 0xFFu;
    uint32_t slen = (uint32_t)(f.aux >> 8);
    if (slen == 0u) slen = 1u;
    if (ipc_head == ipc_tail && !ctx->is_posix) {
        /* Direct zero-ring-overhead fast path when IPC ring is empty */
        double ti0 = now_us();
        UniSlab64 *s = ctx->s;
        if (ipc_cid >= GNO_V64_MAX_CAPS || s->caps[ipc_cid].revoked ||
            !(s->caps[ipc_cid].perms & GNO_V64_CAP_IPC) ||
            !(s->caps[ipc_cid].perms & GNO_V64_CAP_READ)) {
            ctx->out->cap_faults++;
            regs[f.rd] = 0ULL;
        } else {
            uint64_t acc = ipc_slice_read_lazy_avx512(ctx, ipc_cid, normalize_key(k), slen);
            regs[f.rd] = acc;
            ctx->ipc_xor ^= acc;
            ctx->out->ipc_msgs_delivered++;
        }
        ctx->t_ipc_total += (now_us() - ti0);
    } else {
        exec_ipc_send64(ctx, k, ipc_cid, slen, &ipc_tail);
        regs[f.rd] = exec_ipc_recv64(ctx, &ipc_head, ipc_tail);
    }
    DISPATCH_F();
}

L_HALT:
#undef DISPATCH_F
    while (ipc_head != ipc_tail) {
        uint32_t idx = ipc_head & (GNO_V64_IPC_RING - 1u);
        if (ctx->s->ipc_ring[idx].copied_buf) {
            free(ctx->s->ipc_ring[idx].copied_buf);
            ctx->s->ipc_ring[idx].copied_buf = NULL;
        }
        ipc_head++;
    }
}

static int run_precompiled_actor64(
    uint32_t wid, uint32_t mode, uint32_t workload_tag,
    const FusedInsn64 *fbuf, uint32_t n_fused, uint32_t n_orig, uint64_t fused_cnt,
    uint32_t seed, const GnoV64Config *cfg, GnoV64BenchResult *out
) {
    UniSlab64 *s = acquire_slab64(wid);
    if (!s || !fbuf || !out) return -1;

    uint32_t n_buckets = next_pow2_clamped(cfg->num_buckets, 64u, GNO_V64_MAX_BUCKETS);
    uint32_t b_mask = n_buckets - 1u;
    uint32_t bm_words = (n_buckets * GNO_V64_BUCKET_WAYS) / 64u;
    int is_posix = (mode == GNO_V64_MODE_POSIX_EMU) ? 1 : 0;

    memset(out, 0, sizeof(*out));
    out->mode = mode;
    out->workload = workload_tag;
    out->num_actors = 1u;
    out->workers_used = 1u;
    out->n_insns_orig = n_orig;
    out->n_insns_fused = n_fused;
    out->superinsns_fused = fused_cnt;
    out->simd_width_bits = detect_simd_bits64(mode);

    memset(s->key_blocks, 0, (size_t)n_buckets * sizeof(KeyBlock16));
    memset(s->dirty_bm, 0, (size_t)bm_words * sizeof(uint64_t));
    if (!is_posix) memset(s->key_present_bm, 0, sizeof(s->key_present_bm));
    memset(s->fb, 0, sizeof(s->fb));

    for (uint32_t i = 0u; i < GNO_V64_TENSOR_LEN; i++) {
        s->tensor_a[i] = splitmix64(((uint64_t)seed << 32) | (uint64_t)i);
        s->tensor_b[i] = splitmix64(((uint64_t)seed << 32) | (uint64_t)(i + 0x10000u));
    }
    for (uint32_t c = 0u; c < GNO_V64_MAX_CAPS; c++) {
        s->caps[c].cap_id = c;
        s->caps[c].perms = 0x3Fu;
        s->caps[c].gen_tag = 1u;
        s->caps[c].revoked = 0u;
    }

    ExecCtx64 ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.s = s;
    ctx.insns = fbuf;
    ctx.n_insns = n_fused;
    ctx.n_buckets = n_buckets;
    ctx.b_mask = b_mask;
    ctx.bm_words = bm_words;
    ctx.is_posix = is_posix;
    ctx.use_simd = is_posix ? 0 : 1;
    ctx.use_quad = (cfg->probe_quad != 0u) ? 1 : 0;
    ctx.use_lazy_vec_ipc = (!is_posix && cfg->use_lazy_vec_ipc != 0u) ? 1 : 0;
    ctx.out = out;

    double t0 = now_us();
    run_fused_loop64(&ctx);
    double t1 = now_us();

    uint64_t fb_xor = 0ULL;
    for (uint32_t i = 0u; i < GNO_V64_FB_PIXELS; i++) {
        if (s->fb[i] != 0u) fb_xor ^= splitmix64(((uint64_t)i << 32) | (uint64_t)s->fb[i]);
    }

    double tr0 = now_us();
    memset(s->rec_keys, 0, (size_t)n_buckets * sizeof(KeyBlock16));
    uint64_t dummy_bm[GNO_V64_BM_WORDS];
    memset(dummy_bm, 0, (size_t)bm_words * sizeof(uint64_t));

    if (is_posix) {
        if (ctx.posix_full_snap) {
            for (uint32_t i = 0u; i < ctx.posix_full_snap_len; i++) {
                kv_put64(s->rec_keys, s->rec_vals, dummy_bm, NULL, b_mask,
                         ctx.posix_full_snap[i].key, ctx.posix_full_snap[i].val, 0, 0, NULL, NULL);
            }
            free(ctx.posix_full_snap);
            ctx.posix_full_snap = NULL;
        }
    } else {
        uint32_t max_flat = n_buckets * GNO_V64_BUCKET_WAYS;
        for (int i = (int)ctx.ckpt_len - 1; i >= 0; i--) {
            uint32_t flat = s->ckpt_slab[i].flat_slot;
            if (flat < max_flat) {
                uint32_t b = flat >> 4;
                uint32_t sl = flat & 15u;
                if (s->rec_keys[b].keys[sl] == 0u) {
                    s->rec_keys[b].keys[sl] = s->ckpt_slab[i].key;
                    s->rec_vals[b].vals[sl] = s->ckpt_slab[i].val;
                }
            }
        }
    }

    uint64_t rx0 = 0ULL, rx1 = 0ULL, rx2 = 0ULL, rx3 = 0ULL;
    for (uint32_t b = 0u; b < n_buckets; b++) {
        const uint32_t *ks = s->rec_keys[b].keys;
        const uint64_t *vs = s->rec_vals[b].vals;
        for (uint32_t sl = 0u; sl < GNO_V64_BUCKET_WAYS; sl += 4u) {
            if (ks[sl + 0u] != 0u) rx0 ^= splitmix64(((uint64_t)ks[sl + 0u] << 32) ^ vs[sl + 0u]);
            if (ks[sl + 1u] != 0u) rx1 ^= splitmix64(((uint64_t)ks[sl + 1u] << 32) ^ vs[sl + 1u]);
            if (ks[sl + 2u] != 0u) rx2 ^= splitmix64(((uint64_t)ks[sl + 2u] << 32) ^ vs[sl + 2u]);
            if (ks[sl + 3u] != 0u) rx3 ^= splitmix64(((uint64_t)ks[sl + 3u] << 32) ^ vs[sl + 3u]);
        }
    }
    uint64_t rec_xor = rx0 ^ rx1 ^ rx2 ^ rx3;
    double tr1 = now_us();

    double wall = t1 - t0;
    double pure_ex = wall - ctx.t_ipc_total - ctx.t_ckpt_total;
    if (pure_ex < 0.0) pure_ex = 0.0;
    double rec_us = tr1 - tr0;
    double tot_us = wall + rec_us;

    out->exec_us = pure_ex;
    out->ipc_us = ctx.t_ipc_total;
    out->ckpt_us = ctx.t_ckpt_total;
    out->recover_us = rec_us;
    out->elapsed_us = tot_us;
    out->m_insns_per_sec = (tot_us > 0.0) ? ((double)n_orig / tot_us) : 0.0;
    out->kv_xor_64 = ctx.kv_xor;
    out->ipc_xor_64 = ctx.ipc_xor;
    out->fb_xor_64 = fb_xor;
    out->tensor_xor_64 = ctx.tensor_xor;
    out->recovered_xor_64 = rec_xor;
    return 0;
}

static uint64_t *compile_workload_program64(
    uint32_t workload, uint32_t n_ops, uint32_t seed, uint32_t num_epochs, uint32_t *out_len
) {
    uint32_t cap = n_ops * 8u + 128u;
    uint64_t *prog = (uint64_t *)malloc((size_t)cap * sizeof(uint64_t));
    if (!prog) return NULL;
    uint32_t pc = 0u;
    uint64_t rng = splitmix64(((uint64_t)seed << 32) ^ (uint64_t)workload ^ 0xA5A5A5A5ULL);
    uint32_t epoch_stride = (num_epochs > 0u && n_ops >= num_epochs) ? (n_ops / num_epochs) : n_ops;
    if (epoch_stride == 0u) epoch_stride = 1u;

    for (uint32_t i = 0u; i < n_ops; i++) {
        rng = splitmix64(rng + (uint64_t)i);
        uint32_t sub = (workload == GNO_V64_WL_MIXED_OS) ? (i & 3u) : workload;

        if (sub == GNO_V64_WL_TX_KV) {
            uint32_t key = (uint32_t)(rng & 0x1FFFu) + 1u;
            uint32_t val_lo = (uint32_t)(rng >> 32);
            if ((i & 7u) == 0u) prog[pc++] = gno_v64_pack_insn(GNO_OP_TX_BEGIN, 0, 0, 0, 0, 0);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_MOVI, 1, 0, 0, 0, key);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_MOVI, 2, 0, 0, 0, val_lo);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_MIX64, 2, 2, 0, 0, key);
            if ((i & 3u) != 3u) prog[pc++] = gno_v64_pack_insn(GNO_OP_KV_PUT, 0, 1, 2, 1, 0);
            else                prog[pc++] = gno_v64_pack_insn(GNO_OP_KV_GET, 3, 1, 0, 1, 0);
            if ((i & 7u) == 7u) {
                if ((i & 31u) == 31u) prog[pc++] = gno_v64_pack_insn(GNO_OP_TX_ABORT, 0, 0, 0, 0, 0);
                else                  prog[pc++] = gno_v64_pack_insn(GNO_OP_TX_COMMIT, 0, 0, 0, 0, 0);
            }
        } else if (sub == GNO_V64_WL_IPC_PIPE) {
            uint32_t base_k = (uint32_t)(rng & 0x0FFFu) + 1u;
            uint32_t val_lo = (uint32_t)(rng >> 32);
            uint16_t cap_id = (uint16_t)(2u + (i & 7u));
            prog[pc++] = gno_v64_pack_insn(GNO_OP_MOVI, 1, 0, 0, 0, base_k);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_MOVI, 2, 0, 0, 0, val_lo);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_KV_PUT, 0, 1, 2, 1, 0);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_IPC_SEND, 0, 1, 0, cap_id, 16u);
            if (i == n_ops / 2u) prog[pc++] = gno_v64_pack_insn(GNO_OP_CAP_REVOKE, 0, 0, 0, 3u, 0);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_IPC_RECV, 4, 0, 0, 0, 0);
        } else if (sub == GNO_V64_WL_FB_RENDER) {
            uint32_t pix = (uint32_t)(rng & (GNO_V64_FB_PIXELS - 1u));
            uint32_t rgba = (uint32_t)(rng >> 32) | 0xFF000000u;
            prog[pc++] = gno_v64_pack_insn(GNO_OP_MOVI, 1, 0, 0, 0, pix);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_MOVI, 2, 0, 0, 0, rgba);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_FB_PLOT, 0, 1, 2, 10u, 0);
        } else {
            uint32_t base_i = (uint32_t)(rng & (GNO_V64_TENSOR_LEN - 1u));
            uint32_t bias = (uint32_t)(rng >> 32);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_MOVI, 1, 0, 0, 0, base_i);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_MOVI, 2, 0, 0, 0, bias);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_TENSOR_MAC, 5, 1, 2, 11u, 32u);
        }

        if (((i + 1u) % epoch_stride) == 0u) {
            prog[pc++] = gno_v64_pack_insn(GNO_OP_TX_COMMIT, 0, 0, 0, 0, 0);
            prog[pc++] = gno_v64_pack_insn(GNO_OP_EPOCH_SNAP, 0, 0, 0, 0, 0);
        }
    }

    prog[pc++] = gno_v64_pack_insn(GNO_OP_TX_COMMIT, 0, 0, 0, 0, 0);
    prog[pc++] = gno_v64_pack_insn(GNO_OP_EPOCH_SNAP, 0, 0, 0, 0, 0);
    prog[pc++] = gno_v64_pack_insn(GNO_OP_HALT, 0, 0, 0, 0, 0);
    *out_len = pc;
    return prog;
}

/* ============================================================================
 * Persistent Spin-Wait Worker Pool (Zero pthread_create / Zero malloc in hot path)
 * ============================================================================ */
typedef struct {
    FusedInsn64 *fbuf;
    uint32_t n_fused;
    uint32_t n_orig;
    uint64_t fused_cnt;
    uint32_t seed;
} PrecompiledActor64;

typedef struct {
    PrecompiledActor64 *actors;
    uint32_t a_start;
    uint32_t a_end;
    uint32_t mode;
    uint32_t workload;
    GnoV64Config cfg;
    GnoV64BenchResult acc;
    int rc;
} PoolJob64;

static void acc_res64(GnoV64BenchResult *dst, const GnoV64BenchResult *src) {
    dst->n_insns_orig             += src->n_insns_orig;
    dst->n_insns_fused            += src->n_insns_fused;
    dst->kv_xor_64                ^= src->kv_xor_64;
    dst->ipc_xor_64               ^= src->ipc_xor_64;
    dst->fb_xor_64                ^= src->fb_xor_64;
    dst->tensor_xor_64            ^= src->tensor_xor_64;
    dst->recovered_xor_64         ^= src->recovered_xor_64;
    dst->committed_tx             += src->committed_tx;
    dst->aborted_tx               += src->aborted_tx;
    dst->committed_writes         += src->committed_writes;
    dst->slot_direct_undos        += src->slot_direct_undos;
    dst->ipc_msgs_delivered       += src->ipc_msgs_delivered;
    dst->ipc_payload_copied_bytes += src->ipc_payload_copied_bytes;
    dst->cap_faults               += src->cap_faults;
    dst->fb_pixels_written        += src->fb_pixels_written;
    dst->tensor_macs              += src->tensor_macs;
    dst->ckpt_bytes_written       += src->ckpt_bytes_written;
    dst->hot_alloc_calls          += src->hot_alloc_calls;
    dst->lazy_vdef_skipped        += src->lazy_vdef_skipped;
    dst->superinsns_fused         += src->superinsns_fused;
    dst->bucket_overflows         += src->bucket_overflows;
    dst->exec_us                  += src->exec_us;
    dst->ipc_us                   += src->ipc_us;
    dst->ckpt_us                  += src->ckpt_us;
    dst->recover_us               += src->recover_us;
}

static void exec_pool_job64(uint32_t wid, PoolJob64 *job) {
    memset(&job->acc, 0, sizeof(job->acc));
    job->rc = 0;
    for (uint32_t a = job->a_start; a < job->a_end; a++) {
        GnoV64BenchResult tmp;
        PrecompiledActor64 *pa = &job->actors[a];
        int rc = run_precompiled_actor64(
            wid, job->mode, job->workload, pa->fbuf, pa->n_fused, pa->n_orig, pa->fused_cnt,
            pa->seed, &job->cfg, &tmp
        );
        if (rc != 0) { job->rc = rc; return; }
        acc_res64(&job->acc, &tmp);
    }
}

typedef struct {
    pthread_t tid;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint32_t wid;
    uint64_t gen_req;
    uint64_t gen_done;
    int stop;
    PoolJob64 job;
} PersistentWorker64;

static PersistentWorker64 g_pool64[GNO_V64_MAX_WORKERS];
static int g_pool64_init = 0;

static void *persistent_worker_main64(void *arg) {
    PersistentWorker64 *pw = (PersistentWorker64 *)arg;
    pthread_mutex_lock(&pw->mu);
    while (!pw->stop) {
        while (!pw->stop && pw->gen_done == pw->gen_req) {
            pthread_cond_wait(&pw->cv, &pw->mu);
        }
        if (pw->stop) break;
        pthread_mutex_unlock(&pw->mu);
        exec_pool_job64(pw->wid, &pw->job);
        pthread_mutex_lock(&pw->mu);
        pw->gen_done = pw->gen_req;
        pthread_cond_signal(&pw->cv);
    }
    pthread_mutex_unlock(&pw->mu);
    return NULL;
}

static void ensure_pool64(void) {
    if (g_pool64_init) return;
    for (uint32_t w = 1u; w < GNO_V64_MAX_WORKERS; w++) {
        memset(&g_pool64[w], 0, sizeof(g_pool64[w]));
        g_pool64[w].wid = w;
        pthread_mutex_init(&g_pool64[w].mu, NULL);
        pthread_cond_init(&g_pool64[w].cv, NULL);
        pthread_create(&g_pool64[w].tid, NULL, persistent_worker_main64, &g_pool64[w]);
    }
    g_pool64_init = 1;
}

void gno_v64_pool_shutdown(void) {
    if (!g_pool64_init) return;
    for (uint32_t w = 1u; w < GNO_V64_MAX_WORKERS; w++) {
        pthread_mutex_lock(&g_pool64[w].mu);
        g_pool64[w].stop = 1;
        pthread_cond_signal(&g_pool64[w].cv);
        pthread_mutex_unlock(&g_pool64[w].mu);
        pthread_join(g_pool64[w].tid, NULL);
        pthread_mutex_destroy(&g_pool64[w].mu);
        pthread_cond_destroy(&g_pool64[w].cv);
    }
    g_pool64_init = 0;
}

int gno_v64_run_bench(
    uint32_t mode, uint32_t workload, uint32_t n_ops, uint32_t seed,
    const GnoV64Config *cfg_in, GnoV64BenchResult *out
) {
    GnoV64Config cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        cfg.num_buckets = 512u;
        cfg.probe_quad = 1u;
        cfg.use_lazy_vec_ipc = 1u;
        cfg.use_ipc_fusion = 1u;
        cfg.num_actors = 1u;
        cfg.workers = 1u;
        cfg.num_epochs = 8u;
    }
    if (mode == GNO_V64_MODE_POSIX_EMU) {
        cfg.use_lazy_vec_ipc = 0u;
        cfg.use_ipc_fusion = 0u;
    } else if (mode == GNO_V64_MODE_V63_BASE) {
        cfg.use_lazy_vec_ipc = 0u;
        cfg.use_ipc_fusion = 0u;
    }
    if (cfg.num_epochs == 0u) cfg.num_epochs = 8u;
    uint32_t actors = (cfg.num_actors == 0u) ? 1u : cfg.num_actors;
    if (actors > GNO_V64_MAX_ACTORS) actors = GNO_V64_MAX_ACTORS;
    uint32_t workers = (cfg.workers == 0u) ? 1u : cfg.workers;
    if (workers > GNO_V64_MAX_WORKERS) workers = GNO_V64_MAX_WORKERS;
    if (workers > actors) workers = actors;

    uint32_t ops_per_actor = n_ops / actors;
    if (ops_per_actor == 0u) ops_per_actor = 1u;

    /* Pre-compile & fuse all actor programs BEFORE timed execution (zero malloc in hot window) */
    PrecompiledActor64 pactors[GNO_V64_MAX_ACTORS];
    memset(pactors, 0, sizeof(pactors));
    int do_fuse = (mode != GNO_V64_MODE_POSIX_EMU) ? 1 : 0;
    int do_ipc_fuse = (mode == GNO_V64_MODE_V64_OPT && cfg.use_ipc_fusion != 0u) ? 1 : 0;

    for (uint32_t a = 0u; a < actors; a++) {
        uint32_t n_orig = 0u;
        uint64_t *prog = compile_workload_program64(workload, ops_per_actor, seed + a, cfg.num_epochs, &n_orig);
        if (!prog) return -1;
        FusedInsn64 *fbuf = (FusedInsn64 *)malloc((size_t)n_orig * sizeof(FusedInsn64));
        if (!fbuf) { free(prog); return -1; }
        uint64_t fcnt = 0ULL;
        uint32_t nf = lower_to_fused64(prog, n_orig, do_fuse, do_ipc_fuse, fbuf, &fcnt);
        free(prog);
        pactors[a].fbuf = fbuf;
        pactors[a].n_fused = nf;
        pactors[a].n_orig = n_orig;
        pactors[a].fused_cnt = fcnt;
        pactors[a].seed = seed + a;
    }

    for (uint32_t w = 0u; w < workers; w++) {
        if (!acquire_slab64(w)) return -1;
    }

    int rc = 0;
    if (actors == 1u) {
        rc = run_precompiled_actor64(
            0u, mode, workload, pactors[0].fbuf, pactors[0].n_fused, pactors[0].n_orig,
            pactors[0].fused_cnt, pactors[0].seed, &cfg, out
        );
    } else {
        if (workers > 1u) ensure_pool64();
        PoolJob64 job0;
        uint32_t base_a = actors / workers;
        uint32_t rem_a = actors % workers;
        uint32_t cur = 0u;

        uint32_t c0 = base_a + (0u < rem_a ? 1u : 0u);
        job0.actors = pactors; job0.a_start = cur; job0.a_end = cur + c0;
        job0.mode = mode; job0.workload = workload; job0.cfg = cfg;
        cur += c0;

        for (uint32_t w = 1u; w < workers; w++) {
            uint32_t cw = base_a + (w < rem_a ? 1u : 0u);
            pthread_mutex_lock(&g_pool64[w].mu);
            g_pool64[w].job.actors = pactors;
            g_pool64[w].job.a_start = cur;
            g_pool64[w].job.a_end = cur + cw;
            g_pool64[w].job.mode = mode;
            g_pool64[w].job.workload = workload;
            g_pool64[w].job.cfg = cfg;
            cur += cw;
            pthread_mutex_unlock(&g_pool64[w].mu);
        }

        double t0 = now_us();
        for (uint32_t w = 1u; w < workers; w++) {
            pthread_mutex_lock(&g_pool64[w].mu);
            g_pool64[w].gen_req++;
            pthread_cond_signal(&g_pool64[w].cv);
            pthread_mutex_unlock(&g_pool64[w].mu);
        }
        exec_pool_job64(0u, &job0);
        for (uint32_t w = 1u; w < workers; w++) {
            pthread_mutex_lock(&g_pool64[w].mu);
            while (g_pool64[w].gen_done != g_pool64[w].gen_req) {
                pthread_cond_wait(&g_pool64[w].cv, &g_pool64[w].mu);
            }
            pthread_mutex_unlock(&g_pool64[w].mu);
        }
        double t1 = now_us();

        memset(out, 0, sizeof(*out));
        out->mode = mode;
        out->workload = workload;
        out->num_actors = actors;
        out->workers_used = workers;
        out->simd_width_bits = detect_simd_bits64(mode);
        acc_res64(out, &job0.acc);
        if (job0.rc != 0) rc = job0.rc;
        for (uint32_t w = 1u; w < workers; w++) {
            acc_res64(out, &g_pool64[w].job.acc);
            if (g_pool64[w].job.rc != 0) rc = g_pool64[w].job.rc;
        }
        out->exec_us /= (double)workers;
        out->ipc_us /= (double)workers;
        out->ckpt_us /= (double)workers;
        out->recover_us /= (double)workers;
        out->elapsed_us = t1 - t0;
        out->m_insns_per_sec = (out->elapsed_us > 0.0) ? ((double)out->n_insns_orig / out->elapsed_us) : 0.0;
    }

    for (uint32_t a = 0u; a < actors; a++) free(pactors[a].fbuf);
    return rc;
}

int gno_v64_exec_program(
    uint32_t mode, const uint64_t *insns, uint32_t n_insns, uint32_t seed,
    const GnoV64Config *cfg_in, GnoV64BenchResult *out
) {
    GnoV64Config cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        cfg.num_buckets = 512u;
        cfg.probe_quad = 1u;
        cfg.use_lazy_vec_ipc = 1u;
        cfg.use_ipc_fusion = 1u;
        cfg.num_actors = 1u;
        cfg.workers = 1u;
        cfg.num_epochs = 8u;
    }
    FusedInsn64 *fbuf = (FusedInsn64 *)malloc((size_t)n_insns * sizeof(FusedInsn64));
    if (!fbuf) return -1;
    uint64_t fcnt = 0ULL;
    int do_fuse = (mode != GNO_V64_MODE_POSIX_EMU) ? 1 : 0;
    int do_ipc_fuse = (mode == GNO_V64_MODE_V64_OPT && cfg.use_ipc_fusion != 0u) ? 1 : 0;
    uint32_t nf = lower_to_fused64(insns, n_insns, do_fuse, do_ipc_fuse, fbuf, &fcnt);
    int rc = run_precompiled_actor64(0u, mode, 99u, fbuf, nf, n_insns, fcnt, seed, &cfg, out);
    free(fbuf);
    return rc;
}
