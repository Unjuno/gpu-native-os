/* GPU-Native OS v6.2 Kernel (`GNO-MULTI-WARP`):
 * 32-ASID Persistent Warp Scheduler (32 MiB Virtual Memory > 2 MiB L2 Cache) +
 * Decoupled 16-Way SoA KeyBlock16 (64B = 1 Cache Line) with AVX-512 / AVX2 / SSE2 / Scalar Probing +
 * Zero-Oracle Closed-Loop Per-ASID Autopilot + Multi-ASID 32/64-bit Deterministic ISA.
 */
#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v62.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#define GNO_V62_KEY_MASK       (GNO_V62_KEYS_PER_ASID - 1u)
#define GNO_V62_GEN_SHIFT      18u
#define GNO_V62_KEY_BITS_MASK  ((1u << GNO_V62_GEN_SHIFT) - 1u)
#define GNO_V62_TX_BATCH       32u
#define GNO_V62_SLICE_WORDS    64u
#define GNO_V62_MAX_DENSE      32u
#define GNO_V62_IPC_CAP        256u

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint32_t hash_key32(uint32_t k) {
    return (k * 2654435761u) >> 4u;
}

static inline uint64_t root_val_asid(uint64_t seed, uint32_t asid, uint32_t rk) {
    return mix64(seed ^ (((uint64_t)asid << 40) | (uint64_t)rk) * 0x9E3779B97F4A7C15ULL);
}

typedef struct __attribute__((aligned(64))) {
    uint32_t key_gen[16];
} KeyBlock16_62;

typedef struct __attribute__((aligned(64))) {
    uint64_t val[16];
} ValBlock16_62;

_Static_assert(sizeof(KeyBlock16_62) == 64, "KeyBlock16_62 must be exactly 1 cache line (64B)");
_Static_assert(sizeof(ValBlock16_62) == 128, "ValBlock16_62 must be exactly 2 cache lines (128B)");

typedef struct {
    uint64_t vals[GNO_V62_WORDS_PER_PAGE];
    uint32_t page_id;
    uint32_t pad;
} DensePage62;

typedef struct {
    uint16_t dense_idx_p1;
    uint16_t sparse_cnt;
    uint32_t pad;
} ExecMeta62;

typedef struct {
    uint32_t raw_key;
    uint32_t slot_enc;
    uint64_t old_val;
} UndoRec62;

typedef struct {
    KeyBlock16_62 *kblocks;
    ValBlock16_62 *vblocks;
    uint32_t       bcap;
    uint32_t       bmask;
    uint32_t       gen;
    uint32_t       simd_tier;
    uint32_t       promote_thresh;
    uint32_t       sparse_count;
    uint32_t       active_pages;
    uint32_t       dense_used;
    uint64_t       bucket_overflows;
    uint64_t       pages_promoted;

    uint64_t       dense_bm[GNO_V62_NUM_PAGES / 64u];
    uint64_t       page_dirty_bm[GNO_V62_NUM_PAGES / 64u];
    uint64_t       sector_bm[GNO_V62_NUM_PAGES];
    ExecMeta62     emeta[GNO_V62_NUM_PAGES];
    DensePage62   *dense_pool;

    uint32_t      *dirty_keys;
    uint32_t       dirty_keys_len;
    uint32_t       dirty_keys_cap;
} Arena62;

static uint32_t next_pow2_u32(uint32_t v) {
    if (v < 32u) return 32u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static int arena62_init(Arena62 *a, uint32_t est_keys, uint32_t lf_pct, uint32_t simd_tier, uint32_t pt) {
    memset(a, 0, sizeof(*a));
    if (lf_pct < 30u) lf_pct = 30u;
    if (lf_pct > 85u) lf_pct = 85u;
    uint32_t slots = (est_keys * 100u) / lf_pct + 128u;
    uint32_t bcap = next_pow2_u32((slots + 15u) / 16u);
    if (bcap < 64u) bcap = 64u;
    if (posix_memalign((void **)&a->kblocks, 64, (size_t)bcap * sizeof(KeyBlock16_62)) != 0) return -1;
    if (posix_memalign((void **)&a->vblocks, 64, (size_t)bcap * sizeof(ValBlock16_62)) != 0) {
        free(a->kblocks);
        return -1;
    }
    memset(a->kblocks, 0, (size_t)bcap * sizeof(KeyBlock16_62));
    a->bcap = bcap;
    a->bmask = bcap - 1u;
    a->gen = 1u;
    a->simd_tier = simd_tier;
    a->promote_thresh = pt;
    a->dense_pool = (DensePage62 *)calloc(GNO_V62_MAX_DENSE, sizeof(DensePage62));
    a->dirty_keys_cap = bcap * 16u;
    a->dirty_keys = (uint32_t *)malloc((size_t)a->dirty_keys_cap * sizeof(uint32_t));
    if (!a->dense_pool || !a->dirty_keys) {
        free(a->kblocks); free(a->vblocks); free(a->dense_pool); free(a->dirty_keys);
        return -1;
    }
    return 0;
}

static void arena62_free(Arena62 *a) {
    free(a->kblocks);
    free(a->vblocks);
    free(a->dense_pool);
    free(a->dirty_keys);
    memset(a, 0, sizeof(*a));
}

static inline __attribute__((always_inline)) int probe_keyblock16(
    const KeyBlock16_62 *kb, uint32_t target, uint32_t gen_hi, const int tier, int *out_empty
) {
#if defined(__AVX512F__)
    if (tier == (int)GNO_V62_SIMD_AVX512_16) {
        __m512i kv = _mm512_load_si512((const void *)kb->key_gen);
        __mmask16 eq = _mm512_cmpeq_epi32_mask(kv, _mm512_set1_epi32((int)target));
        if (eq) return __builtin_ctz((unsigned)eq);
        __m512i gmask = _mm512_set1_epi32((int)(~GNO_V62_KEY_BITS_MASK));
        __mmask16 valid = _mm512_cmpeq_epi32_mask(_mm512_and_si512(kv, gmask), _mm512_set1_epi32((int)gen_hi));
        unsigned empty = (~(unsigned)valid) & 0xFFFFu;
        *out_empty = empty ? __builtin_ctz(empty) : -1;
        return -1;
    }
#endif
#if defined(__AVX2__)
    if (tier == (int)GNO_V62_SIMD_AVX2_8 || tier == (int)GNO_V62_SIMD_AVX512_16) {
        __m256i tv = _mm256_set1_epi32((int)target);
        __m256i kv0 = _mm256_load_si256((const __m256i *)&kb->key_gen[0]);
        int eq0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(kv0, tv)));
        if (eq0) return __builtin_ctz((unsigned)eq0);
        __m256i kv1 = _mm256_load_si256((const __m256i *)&kb->key_gen[8]);
        int eq1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(kv1, tv)));
        if (eq1) return 8 + __builtin_ctz((unsigned)eq1);

        __m256i gmask = _mm256_set1_epi32((int)(~GNO_V62_KEY_BITS_MASK));
        __m256i gv = _mm256_set1_epi32((int)gen_hi);
        int v0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(kv0, gmask), gv)));
        unsigned e0 = (~(unsigned)v0) & 0xFFu;
        if (e0) { *out_empty = __builtin_ctz(e0); return -1; }
        int v1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(kv1, gmask), gv)));
        unsigned e1 = (~(unsigned)v1) & 0xFFu;
        *out_empty = e1 ? (8 + __builtin_ctz(e1)) : -1;
        return -1;
    }
#endif
#if defined(__SSE2__) || defined(__x86_64__)
    if (tier >= (int)GNO_V62_SIMD_SSE2_4) {
        __m128i tv = _mm_set1_epi32((int)target);
        __m128i gmask = _mm_set1_epi32((int)(~GNO_V62_KEY_BITS_MASK));
        __m128i gv = _mm_set1_epi32((int)gen_hi);
        int first_empty = -1;
        for (int g = 0; g < 16; g += 4) {
            __m128i kv = _mm_load_si128((const __m128i *)&kb->key_gen[g]);
            int eq = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(kv, tv)));
            if (eq) return g + __builtin_ctz((unsigned)eq);
            if (first_empty < 0) {
                int v = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(kv, gmask), gv)));
                unsigned e = (~(unsigned)v) & 0xFu;
                if (e) first_empty = g + __builtin_ctz(e);
            }
        }
        *out_empty = first_empty;
        return -1;
    }
#endif
    (void)tier;
    int first_empty = -1;
    for (int i = 0; i < 16; i++) {
        uint32_t kg = kb->key_gen[i];
        if (kg == target) return i;
        if (first_empty < 0 && (kg & ~GNO_V62_KEY_BITS_MASK) != gen_hi) {
            first_empty = i;
        }
    }
    *out_empty = first_empty;
    return -1;
}

static inline __attribute__((always_inline)) int arena62_sparse_get(
    const Arena62 *a, uint32_t rk, uint64_t *out_val, const int tier
) {
    uint32_t gen_hi = a->gen << GNO_V62_GEN_SHIFT;
    uint32_t target = gen_hi | rk;
    uint32_t b_idx = hash_key32(rk) & a->bmask;
    for (uint32_t p = 0u; p < a->bcap; p++) {
        int empty_lane = -1;
        int hit = probe_keyblock16(&a->kblocks[b_idx], target, gen_hi, tier, &empty_lane);
        if (hit >= 0) {
            *out_val = a->vblocks[b_idx].val[hit];
            return 1;
        }
        if (empty_lane >= 0) return 0;
        b_idx = (b_idx + 1u) & a->bmask;
    }
    return 0;
}

static inline __attribute__((always_inline)) uint64_t arena62_read(
    const Arena62 *a, uint64_t seed, uint32_t asid, uint32_t rk, const int tier
) {
    uint32_t pg = rk >> 9u;
    uint32_t off = rk & 511u;
    uint32_t pw = pg >> 6u;
    uint64_t pbit = 1ULL << (pg & 63u);

    if (__builtin_expect((a->dense_bm[pw] & pbit) != 0ULL, 0)) {
        return a->dense_pool[a->emeta[pg].dense_idx_p1 - 1u].vals[off];
    }
    if ((a->sector_bm[pg] & (1ULL << (off >> 3u))) != 0ULL) {
        uint64_t v = 0;
        if (arena62_sparse_get(a, rk, &v, tier)) return v;
    }
    return root_val_asid(seed, asid, rk);
}

static void arena62_promote_page(Arena62 *a, uint64_t seed, uint32_t asid, uint32_t pg, const int tier) {
    if (a->dense_used >= GNO_V62_MAX_DENSE || a->emeta[pg].dense_idx_p1 != 0u) return;
    uint32_t idx = a->dense_used++;
    DensePage62 *dp = &a->dense_pool[idx];
    dp->page_id = pg;
    uint32_t base_k = pg << 9u;
    for (uint32_t off = 0u; off < GNO_V62_WORDS_PER_PAGE; off++) {
        uint64_t v = 0;
        if (arena62_sparse_get(a, base_k + off, &v, tier)) dp->vals[off] = v;
        else dp->vals[off] = root_val_asid(seed, asid, base_k + off);
    }
    a->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
    a->dense_bm[pg >> 6u] |= (1ULL << (pg & 63u));
    a->pages_promoted++;
}

static inline __attribute__((always_inline)) uint32_t arena62_put(
    Arena62 *a, uint64_t seed, uint32_t asid, uint32_t rk, uint64_t val,
    uint64_t *out_old_val, const int tier
) {
    uint32_t pg = rk >> 9u;
    uint32_t off = rk & 511u;
    uint32_t pw = pg >> 6u;
    uint64_t pbit = 1ULL << (pg & 63u);

    if (__builtin_expect((a->dense_bm[pw] & pbit) != 0ULL, 0)) {
        uint32_t di = a->emeta[pg].dense_idx_p1 - 1u;
        *out_old_val = a->dense_pool[di].vals[off];
        a->dense_pool[di].vals[off] = val;
        return 0x80000000u | (di << 9u) | off;
    }

    if (!(a->page_dirty_bm[pw] & pbit)) {
        a->page_dirty_bm[pw] |= pbit;
        a->active_pages++;
    }
    a->sector_bm[pg] |= (1ULL << (off >> 3u));

    uint32_t gen_hi = a->gen << GNO_V62_GEN_SHIFT;
    uint32_t target = gen_hi | rk;
    uint32_t b_idx = hash_key32(rk) & a->bmask;
    for (uint32_t p = 0u; p < a->bcap; p++) {
        int empty_lane = -1;
        int hit = probe_keyblock16(&a->kblocks[b_idx], target, gen_hi, tier, &empty_lane);
        if (hit >= 0) {
            *out_old_val = a->vblocks[b_idx].val[hit];
            a->vblocks[b_idx].val[hit] = val;
            return (b_idx << 4u) | (uint32_t)hit;
        }
        if (empty_lane >= 0) {
            *out_old_val = root_val_asid(seed, asid, rk);
            a->kblocks[b_idx].key_gen[empty_lane] = target;
            a->vblocks[b_idx].val[empty_lane] = val;
            a->sparse_count++;
            a->emeta[pg].sparse_cnt++;
            if (a->dirty_keys_len < a->dirty_keys_cap) {
                a->dirty_keys[a->dirty_keys_len++] = rk;
            }
            if (a->promote_thresh < 512u && a->emeta[pg].sparse_cnt >= a->promote_thresh) {
                arena62_promote_page(a, seed, asid, pg, tier);
            }
            return (b_idx << 4u) | (uint32_t)empty_lane;
        }
        a->bucket_overflows++;
        b_idx = (b_idx + 1u) & a->bmask;
    }
    *out_old_val = root_val_asid(seed, asid, rk);
    return 0xFFFFFFFFu;
}

static inline void arena62_undo(Arena62 *a, const UndoRec62 *u) {
    if (u->slot_enc == 0xFFFFFFFFu) return;
    if (u->slot_enc & 0x80000000u) {
        uint32_t di = (u->slot_enc >> 9u) & 0x3Fu;
        a->dense_pool[di].vals[u->slot_enc & 511u] = u->old_val;
    } else {
        uint32_t pg = u->raw_key >> 9u;
        uint32_t di_p1 = a->emeta[pg].dense_idx_p1;
        if (di_p1 != 0u) a->dense_pool[di_p1 - 1u].vals[u->raw_key & 511u] = u->old_val;
        else a->vblocks[u->slot_enc >> 4u].val[u->slot_enc & 15u] = u->old_val;
    }
}

int gno_v62_run_multi_asid_isa(
    const GnoV62Insn *prog,
    uint32_t prog_len,
    uint32_t num_asids,
    uint32_t max_steps,
    uint32_t cap_perms,
    uint64_t seed,
    const GnoV62Config *cfg,
    GnoV62MultiIsaResult *out
) {
    if (!prog || !cfg || !out || num_asids == 0u || num_asids > GNO_V62_NUM_ASIDS) return -1;
    uint64_t ipc_rings[GNO_V62_NUM_ASIDS][GNO_V62_IPC_CAP];
    uint32_t ipc_head[GNO_V62_NUM_ASIDS];
    uint32_t ipc_tail[GNO_V62_NUM_ASIDS];
    memset(ipc_head, 0, sizeof(ipc_head));
    memset(ipc_tail, 0, sizeof(ipc_tail));
    uint32_t fb[GNO_V62_FB_PIXELS];
    memset(fb, 0, sizeof(fb));

    uint64_t reg_xor_all = 0ULL, mem_xor_all = 0ULL, ipc_xor_all = 0ULL;
    uint32_t completed = 0u, total_steps = 0u, total_ipc = 0u, total_aborts = 0u, total_faults = 0u;

    for (uint32_t a = 0u; a < num_asids; a++) {
        Arena62 arena;
        if (arena62_init(&arena, 2048u, cfg->load_factor_pct, cfg->simd_tier, cfg->promote_thresh) != 0) return -1;
        uint64_t regs[GNO_V62_MAX_REGS];
        memset(regs, 0, sizeof(regs));
        regs[0] = (uint64_t)a;

        UndoRec62 undo[128];
        uint32_t ulen = 0u;
        int in_tx = 0;
        uint32_t pc = 0u, steps = 0u;

        while (steps < max_steps && pc < prog_len) {
            GnoV62Insn ins = prog[pc];
            uint32_t rd = ins.rd & 15u, rs1 = ins.rs1 & 15u, rs2 = ins.rs2 & 15u;
            uint32_t next_pc = pc + 1u;
            steps++;
            switch (ins.op) {
                case GNO62_OP_NOP: break;
                case GNO62_OP_MOVI: regs[rd] = (uint64_t)(int64_t)ins.imm; break;
                case GNO62_OP_ADD64: regs[rd] = regs[rs1] + regs[rs2]; break;
                case GNO62_OP_SUB64: regs[rd] = regs[rs1] - regs[rs2]; break;
                case GNO62_OP_MUL64: regs[rd] = regs[rs1] * regs[rs2]; break;
                case GNO62_OP_ADD32: regs[rd] = (uint64_t)(uint32_t)((uint32_t)regs[rs1] + (uint32_t)regs[rs2]); break;
                case GNO62_OP_SUB32: regs[rd] = (uint64_t)(uint32_t)((uint32_t)regs[rs1] - (uint32_t)regs[rs2]); break;
                case GNO62_OP_XOR64: regs[rd] = regs[rs1] ^ regs[rs2]; break;
                case GNO62_OP_SHL64: regs[rd] = regs[rs1] << (regs[rs2] & 63u); break;
                case GNO62_OP_SHR64: regs[rd] = regs[rs1] >> (regs[rs2] & 63u); break;
                case GNO62_OP_SAR64: {
                    uint32_t sh = (uint32_t)(regs[rs2] & 63u);
                    uint64_t v = regs[rs1];
                    regs[rd] = (sh == 0u) ? v : ((v & (1ULL << 63)) ? ((v >> sh) | (~0ULL << (64u - sh))) : (v >> sh));
                    break;
                }
                case GNO62_OP_BLT: if (regs[rs1] < regs[rs2]) next_pc = (uint32_t)ins.imm; break;
                case GNO62_OP_BEQ: if (regs[rs1] == regs[rs2]) next_pc = (uint32_t)ins.imm; break;
                case GNO62_OP_JMP: next_pc = (uint32_t)ins.imm; break;
                case GNO62_OP_LD64: {
                    if (!(cap_perms & GNO_V62_CAP_READ)) { total_faults++; goto asid_done; }
                    uint32_t rk = (uint32_t)((regs[rs1] + (uint64_t)(int64_t)ins.imm) & GNO_V62_KEY_MASK);
                    regs[rd] = arena62_read(&arena, seed, a, rk, (int)cfg->simd_tier);
                    break;
                }
                case GNO62_OP_ST64: {
                    if (!(cap_perms & GNO_V62_CAP_WRITE)) { total_faults++; goto asid_done; }
                    uint32_t rk = (uint32_t)((regs[rs1] + (uint64_t)(int64_t)ins.imm) & GNO_V62_KEY_MASK);
                    uint64_t ov = 0;
                    uint32_t sl = arena62_put(&arena, seed, a, rk, regs[rs2], &ov, (int)cfg->simd_tier);
                    if (in_tx && ulen < 128u) {
                        undo[ulen].raw_key = rk; undo[ulen].slot_enc = sl; undo[ulen].old_val = ov; ulen++;
                    }
                    break;
                }
                case GNO62_OP_TX_BEGIN: in_tx = 1; ulen = 0u; break;
                case GNO62_OP_TX_COMMIT: in_tx = 0; ulen = 0u; break;
                case GNO62_OP_TX_ABORT:
                    while (ulen > 0u) { ulen--; arena62_undo(&arena, &undo[ulen]); }
                    in_tx = 0; total_aborts++;
                    break;
                case GNO62_OP_IPC_SEND: {
                    if (!(cap_perms & GNO_V62_CAP_IPC)) { total_faults++; goto asid_done; }
                    uint32_t dst = (uint32_t)(regs[rs1] % num_asids);
                    if ((ipc_tail[dst] - ipc_head[dst]) < GNO_V62_IPC_CAP) {
                        uint64_t msg = mix64(((uint64_t)a << 48) ^ regs[rs2]);
                        ipc_rings[dst][ipc_tail[dst] & (GNO_V62_IPC_CAP - 1u)] = msg;
                        ipc_tail[dst]++;
                        ipc_xor_all ^= msg;
                        total_ipc++;
                    }
                    break;
                }
                case GNO62_OP_IPC_RECV:
                    if (!(cap_perms & GNO_V62_CAP_IPC)) { total_faults++; goto asid_done; }
                    if (ipc_head[a] < ipc_tail[a]) {
                        regs[rd] = ipc_rings[a][ipc_head[a] & (GNO_V62_IPC_CAP - 1u)];
                        ipc_head[a]++;
                    } else {
                        regs[rd] = 0ULL;
                    }
                    break;
                case GNO62_OP_FB_PLOT:
                    if (!(cap_perms & GNO_V62_CAP_FB)) { total_faults++; goto asid_done; }
                    fb[(uint32_t)(regs[rs1] & (GNO_V62_FB_PIXELS - 1u))] = (uint32_t)regs[rs2];
                    break;
                case GNO62_OP_HALT:
                    goto asid_done;
                default:
                    goto asid_done;
            }
            pc = next_pc;
        }
    asid_done:
        completed++;
        total_steps += steps;
        for (uint32_t r = 0u; r < GNO_V62_MAX_REGS; r++) {
            reg_xor_all ^= mix64(((uint64_t)a << 48) ^ ((uint64_t)r << 40) ^ regs[r]);
        }
        for (uint32_t k = 0u; k < 512u; k++) {
            uint64_t v = arena62_read(&arena, seed, a, k, (int)cfg->simd_tier);
            if (v != root_val_asid(seed, a, k)) {
                mem_xor_all ^= mix64(((uint64_t)a << 48) ^ ((uint64_t)k << 32) ^ v);
            }
        }
        arena62_free(&arena);
    }

    uint64_t fb_xor = 0ULL;
    for (uint32_t p = 0u; p < GNO_V62_FB_PIXELS; p++) {
        if (fb[p] != 0u) fb_xor ^= mix64(((uint64_t)p << 32) ^ (uint64_t)fb[p]);
    }
    out->asids_completed = completed;
    out->total_steps = total_steps;
    out->total_ipc_msgs = total_ipc;
    out->total_tx_aborts = total_aborts;
    out->total_cap_faults = total_faults;
    out->reg_xor_64 = reg_xor_all;
    out->mem_xor_64 = mem_xor_all;
    out->ipc_xor_64 = ipc_xor_all;
    out->fb_xor_64 = fb_xor;
    return 0;
}

typedef struct {
    uint32_t raw_key;
    uint8_t  is_write;
    uint8_t  abort_tx;
    uint8_t  is_ipc;
    uint8_t  is_fb;
    uint64_t val;
} V62Op;

typedef struct {
    uint32_t raw_key;
    uint64_t val;
} CkptRec62;

static V62Op *gen_asid_ops(uint32_t asid, uint32_t n_ops, uint32_t regime, uint64_t seed) {
    V62Op *ops = (V62Op *)malloc((size_t)n_ops * sizeof(V62Op));
    if (!ops) return NULL;
    uint64_t st = seed ^ ((uint64_t)(asid + 1u) * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(regime + 1u) * 0xD1B54A32D192ED03ULL);
    for (uint32_t i = 0u; i < n_ops; i++) {
        st = mix64(st + 0x9E3779B97F4A7C15ULL);
        uint32_t r1 = (uint32_t)(st & 0xFFFFFFFFu);
        uint32_t r2 = (uint32_t)(st >> 32u);
        uint32_t rk;
        if (regime == 1u) {
            rk = r1 & GNO_V62_KEY_MASK;
        } else if (regime == 2u) {
            rk = r1 & 2047u;
        } else {
            if ((asid & 1u) == 0u) {
                rk = ((r2 & 3u) != 0u) ? (r1 & 2047u) : (r1 & GNO_V62_KEY_MASK);
            } else {
                rk = r1 & GNO_V62_KEY_MASK;
            }
        }
        ops[i].raw_key = rk;
        ops[i].is_write = (uint8_t)((r2 % 100u) < 40u);
        ops[i].abort_tx = (uint8_t)(((i & (GNO_V62_TX_BATCH - 1u)) == (GNO_V62_TX_BATCH - 1u)) && ((r2 & 7u) == 0u));
        ops[i].is_ipc = (uint8_t)((i & 63u) == 0u);
        ops[i].is_fb = (uint8_t)((regime == 2u) ? ((i & 7u) == 0u) : ((i & 31u) == 0u));
        ops[i].val = mix64(st ^ ((uint64_t)asid << 32) ^ (uint64_t)rk);
    }
    return ops;
}

typedef struct {
    uint32_t mode;
    uint32_t num_asids;
    uint32_t n_ops_per_asid;
    uint32_t regime;
    uint64_t seed;
    GnoV62Config cfg;
    V62Op   *ops[GNO_V62_NUM_ASIDS];
    _Atomic uint32_t next_asid;

    double   exec_us[GNO_V62_NUM_ASIDS];
    double   ipc_us[GNO_V62_NUM_ASIDS];
    double   ckpt_us[GNO_V62_NUM_ASIDS];
    double   rec_us[GNO_V62_NUM_ASIDS];
    uint64_t retained_b[GNO_V62_NUM_ASIDS];
    uint64_t written_b[GNO_V62_NUM_ASIDS];
    uint64_t overflows[GNO_V62_NUM_ASIDS];
    uint64_t promoted[GNO_V62_NUM_ASIDS];
    uint64_t autopilot_sw[GNO_V62_NUM_ASIDS];
    uint64_t slot_undos[GNO_V62_NUM_ASIDS];
    uint64_t read_xor[GNO_V62_NUM_ASIDS];
    uint64_t ipc_xor[GNO_V62_NUM_ASIDS];
    uint64_t rec_xor[GNO_V62_NUM_ASIDS];
    uint64_t fb_xor[GNO_V62_NUM_ASIDS];
} MultiBenchShared;

static void run_single_asid_posix(MultiBenchShared *sh, uint32_t a) {
    const V62Op *ops = sh->ops[a];
    uint32_t n = sh->n_ops_per_asid;
    uint64_t seed = sh->seed;
    uint64_t *mem = (uint64_t *)malloc((size_t)GNO_V62_KEYS_PER_ASID * sizeof(uint64_t));
    uint64_t *ckpt = (uint64_t *)malloc((size_t)GNO_V62_KEYS_PER_ASID * sizeof(uint64_t));
    uint32_t fb[GNO_V62_FB_PIXELS];
    memset(fb, 0, sizeof(fb));
    if (!mem || !ckpt) { free(mem); free(ckpt); return; }

    for (uint32_t k = 0u; k < GNO_V62_KEYS_PER_ASID; k++) mem[k] = root_val_asid(seed, a, k);

    UndoRec62 undo[GNO_V62_TX_BATCH];
    uint32_t ulen = 0u;
    uint32_t epoch_len = n / GNO_V62_MAX_CKPTS;
    if (epoch_len < GNO_V62_TX_BATCH) epoch_len = GNO_V62_TX_BATCH;

    uint64_t rx = 0ULL, ix = 0ULL, wb = 0ULL;
    double t_ipc = 0.0, t_ckpt = 0.0;
    double t0 = now_us();

    for (uint32_t i = 0u; i < n; i++) {
        const V62Op *op = &ops[i];
        if (op->is_write) {
            if (ulen < GNO_V62_TX_BATCH) {
                undo[ulen].raw_key = op->raw_key;
                undo[ulen].old_val = mem[op->raw_key];
                ulen++;
            }
            mem[op->raw_key] = op->val;
        } else {
            rx ^= mix64(((uint64_t)a << 40) ^ (uint64_t)op->raw_key ^ mem[op->raw_key]);
        }
        if (op->is_fb) fb[op->raw_key & (GNO_V62_FB_PIXELS - 1u)] = (uint32_t)op->val;
        if (op->is_ipc) {
            double ti0 = now_us();
            uint32_t base = op->raw_key & ~(GNO_V62_SLICE_WORDS - 1u);
            uint64_t tmp[GNO_V62_SLICE_WORDS];
            memcpy(tmp, &mem[base], sizeof(tmp));
            for (uint32_t j = 0u; j < GNO_V62_SLICE_WORDS; j++) {
                ix ^= mix64(((uint64_t)a << 40) ^ (uint64_t)(base + j) ^ tmp[j]);
            }
            t_ipc += (now_us() - ti0);
        }
        if ((i & (GNO_V62_TX_BATCH - 1u)) == (GNO_V62_TX_BATCH - 1u)) {
            if (op->abort_tx) {
                while (ulen > 0u) { ulen--; mem[undo[ulen].raw_key] = undo[ulen].old_val; }
            } else {
                ulen = 0u;
            }
        }
        if (((i + 1u) % epoch_len) == 0u) {
            double tc0 = now_us();
            memcpy(ckpt, mem, (size_t)GNO_V62_KEYS_PER_ASID * sizeof(uint64_t));
            wb += (uint64_t)GNO_V62_KEYS_PER_ASID * sizeof(uint64_t);
            t_ckpt += (now_us() - tc0);
        }
    }
    double t_exec = (now_us() - t0) - t_ipc - t_ckpt;

    double tr0 = now_us();
    uint64_t recx = 0ULL;
    for (uint32_t k = 0u; k < GNO_V62_KEYS_PER_ASID; k++) {
        uint64_t v = mem[k];
        if (v != root_val_asid(seed, a, k)) recx ^= mix64(((uint64_t)a << 40) ^ ((uint64_t)k << 20) ^ v);
    }
    double t_rec = now_us() - tr0;

    uint64_t fbx = 0ULL;
    for (uint32_t p = 0u; p < GNO_V62_FB_PIXELS; p++) {
        if (fb[p] != 0u) fbx ^= mix64(((uint64_t)a << 40) ^ ((uint64_t)p << 20) ^ (uint64_t)fb[p]);
    }
    sh->exec_us[a] = t_exec;
    sh->ipc_us[a] = t_ipc;
    sh->ckpt_us[a] = t_ckpt;
    sh->rec_us[a] = t_rec;
    sh->retained_b[a] = (uint64_t)GNO_V62_KEYS_PER_ASID * sizeof(uint64_t);
    sh->written_b[a] = wb;
    sh->read_xor[a] = rx;
    sh->ipc_xor[a] = ix;
    sh->rec_xor[a] = recx;
    sh->fb_xor[a] = fbx;
    free(mem);
    free(ckpt);
}

static inline __attribute__((always_inline)) void run_single_asid_simd16_impl(
    MultiBenchShared *sh, uint32_t a, const int tier
) {
    const V62Op *ops = sh->ops[a];
    uint32_t n = sh->n_ops_per_asid;
    uint64_t seed = sh->seed;
    uint32_t est = (n * 45u) / 100u + 128u;
    if (est > GNO_V62_KEYS_PER_ASID) est = GNO_V62_KEYS_PER_ASID;

    Arena62 arena;
    uint32_t init_pt = sh->cfg.autopilot ? 32u : sh->cfg.promote_thresh;
    if (arena62_init(&arena, est, sh->cfg.load_factor_pct, (uint32_t)tier, init_pt) != 0) return;

    uint32_t fb[GNO_V62_FB_PIXELS];
    memset(fb, 0, sizeof(fb));
    uint32_t ckpt_cap = est + 1024u;
    CkptRec62 *ckpt = (CkptRec62 *)malloc((size_t)ckpt_cap * sizeof(CkptRec62));
    if (!ckpt) { arena62_free(&arena); return; }

    UndoRec62 undo[GNO_V62_TX_BATCH];
    uint32_t ulen = 0u;
    uint32_t epoch_len = n / GNO_V62_MAX_CKPTS;
    if (epoch_len < GNO_V62_TX_BATCH) epoch_len = GNO_V62_TX_BATCH;
    uint32_t ckpt_len = 0u, ckpt_cur = 0u;
    uint64_t rx = 0ULL, ix = 0ULL, wb = 0ULL, sundos = 0ULL, ap_sw = 0ULL;
    double t_ipc = 0.0, t_ckpt = 0.0;
    double t0 = now_us();

    for (uint32_t i = 0u; i < n; i++) {
        const V62Op *op = &ops[i];
        if (op->is_write) {
            uint64_t ov = 0;
            uint32_t sl = arena62_put(&arena, seed, a, op->raw_key, op->val, &ov, tier);
            if (ulen < GNO_V62_TX_BATCH) {
                undo[ulen].raw_key = op->raw_key;
                undo[ulen].slot_enc = sl;
                undo[ulen].old_val = ov;
                ulen++;
            }
        } else {
            uint64_t v = arena62_read(&arena, seed, a, op->raw_key, tier);
            rx ^= mix64(((uint64_t)a << 40) ^ (uint64_t)op->raw_key ^ v);
        }
        if (op->is_fb) fb[op->raw_key & (GNO_V62_FB_PIXELS - 1u)] = (uint32_t)op->val;
        if (op->is_ipc) {
            double ti0 = now_us();
            uint32_t base = op->raw_key & ~(GNO_V62_SLICE_WORDS - 1u);
            uint32_t pg = base >> 9u;
            uint32_t off = base & 511u;
            if (__builtin_expect((arena.dense_bm[pg >> 6u] & (1ULL << (pg & 63u))) != 0ULL, 0)) {
                const uint64_t *dpv = &arena.dense_pool[arena.emeta[pg].dense_idx_p1 - 1u].vals[off];
                for (uint32_t j = 0u; j < GNO_V62_SLICE_WORDS; j++) {
                    ix ^= mix64(((uint64_t)a << 40) ^ (uint64_t)(base + j) ^ dpv[j]);
                }
            } else {
                uint32_t sbm = (uint32_t)((arena.sector_bm[pg] >> (off >> 3u)) & 0xFFULL);
                if (sbm == 0u) {
                    for (uint32_t j = 0u; j < GNO_V62_SLICE_WORDS; j++) {
                        ix ^= mix64(((uint64_t)a << 40) ^ (uint64_t)(base + j) ^ root_val_asid(seed, a, base + j));
                    }
                } else {
                    for (uint32_t c = 0u; c < 8u; c++) {
                        uint32_t cbase = base + (c << 3u);
                        if (!(sbm & (1u << c))) {
                            for (uint32_t j = 0u; j < 8u; j++) {
                                ix ^= mix64(((uint64_t)a << 40) ^ (uint64_t)(cbase + j) ^ root_val_asid(seed, a, cbase + j));
                            }
                        } else {
                            for (uint32_t j = 0u; j < 8u; j++) {
                                uint64_t v = 0;
                                if (!arena62_sparse_get(&arena, cbase + j, &v, tier)) v = root_val_asid(seed, a, cbase + j);
                                ix ^= mix64(((uint64_t)a << 40) ^ (uint64_t)(cbase + j) ^ v);
                            }
                        }
                    }
                }
            }
            t_ipc += (now_us() - ti0);
        }
        if ((i & (GNO_V62_TX_BATCH - 1u)) == (GNO_V62_TX_BATCH - 1u)) {
            if (op->abort_tx) {
                while (ulen > 0u) { ulen--; arena62_undo(&arena, &undo[ulen]); sundos++; }
            } else {
                ulen = 0u;
            }
        }
        if (((i + 1u) % epoch_len) == 0u) {
            double tc0 = now_us();
            uint32_t cur = ckpt_len;
            for (uint32_t d = ckpt_cur; d < arena.dirty_keys_len && cur < ckpt_cap; d++) {
                uint32_t rk = arena.dirty_keys[d];
                ckpt[cur].raw_key = rk;
                ckpt[cur].val = arena62_read(&arena, seed, a, rk, tier);
                cur++;
            }
            wb += (uint64_t)(cur - ckpt_len) * sizeof(CkptRec62);
            ckpt_len = cur;
            ckpt_cur = arena.dirty_keys_len;
            t_ckpt += (now_us() - tc0);

            if (sh->cfg.autopilot && (i + 1u) == epoch_len && arena.active_pages > 0u) {
                uint32_t density = arena.sparse_count / arena.active_pages;
                if (density >= 8u && arena.promote_thresh != 8u) {
                    arena.promote_thresh = 8u;
                    ap_sw++;
                } else if (arena.active_pages >= 64u && density < 4u && arena.promote_thresh != 512u) {
                    arena.promote_thresh = 512u;
                    ap_sw++;
                }
            }
        }
    }
    double t_exec = (now_us() - t0) - t_ipc - t_ckpt;

    double tr0 = now_us();
    uint64_t recx = 0ULL;
    for (uint32_t pw = 0u; pw < GNO_V62_NUM_PAGES / 64u; pw++) {
        uint64_t pbm = arena.page_dirty_bm[pw];
        while (pbm) {
            uint32_t bit = (uint32_t)__builtin_ctzll(pbm);
            pbm &= (pbm - 1ULL);
            uint32_t pg = (pw << 6u) | bit;
            uint32_t base_k = pg << 9u;
            if (arena.dense_bm[pw] & (1ULL << bit)) {
                const DensePage62 *dp = &arena.dense_pool[arena.emeta[pg].dense_idx_p1 - 1u];
                for (uint32_t off = 0u; off < GNO_V62_WORDS_PER_PAGE; off++) {
                    uint64_t v = dp->vals[off];
                    if (v != root_val_asid(seed, a, base_k + off)) {
                        recx ^= mix64(((uint64_t)a << 40) ^ ((uint64_t)(base_k + off) << 20) ^ v);
                    }
                }
            } else {
                uint64_t sbm = arena.sector_bm[pg];
                while (sbm) {
                    uint32_t sb = (uint32_t)__builtin_ctzll(sbm);
                    sbm &= (sbm - 1ULL);
                    uint32_t off0 = sb << 3u;
                    for (uint32_t j = 0u; j < 8u; j++) {
                        uint32_t rk = base_k + off0 + j;
                        uint64_t v = 0;
                        if (arena62_sparse_get(&arena, rk, &v, tier) && v != root_val_asid(seed, a, rk)) {
                            recx ^= mix64(((uint64_t)a << 40) ^ ((uint64_t)rk << 20) ^ v);
                        }
                    }
                }
            }
        }
    }
    double t_rec = now_us() - tr0;

    uint64_t fbx = 0ULL;
    for (uint32_t p = 0u; p < GNO_V62_FB_PIXELS; p++) {
        if (fb[p] != 0u) fbx ^= mix64(((uint64_t)a << 40) ^ ((uint64_t)p << 20) ^ (uint64_t)fb[p]);
    }
    sh->exec_us[a] = t_exec;
    sh->ipc_us[a] = t_ipc;
    sh->ckpt_us[a] = t_ckpt;
    sh->rec_us[a] = t_rec;
    sh->retained_b[a] = (uint64_t)arena.bcap * (sizeof(KeyBlock16_62) + sizeof(ValBlock16_62))
                      + (uint64_t)arena.dense_used * sizeof(DensePage62);
    sh->written_b[a] = wb;
    sh->overflows[a] = arena.bucket_overflows;
    sh->promoted[a] = arena.pages_promoted;
    sh->autopilot_sw[a] = ap_sw;
    sh->slot_undos[a] = sundos;
    sh->read_xor[a] = rx;
    sh->ipc_xor[a] = ix;
    sh->rec_xor[a] = recx;
    sh->fb_xor[a] = fbx;
    free(ckpt);
    arena62_free(&arena);
}

static __attribute__((noinline)) void run_asid_scalar(MultiBenchShared *sh, uint32_t a) { run_single_asid_simd16_impl(sh, a, GNO_V62_SIMD_SCALAR); }
static __attribute__((noinline)) void run_asid_sse2(MultiBenchShared *sh, uint32_t a)   { run_single_asid_simd16_impl(sh, a, GNO_V62_SIMD_SSE2_4); }
static __attribute__((noinline)) void run_asid_avx2(MultiBenchShared *sh, uint32_t a)   { run_single_asid_simd16_impl(sh, a, GNO_V62_SIMD_AVX2_8); }
static __attribute__((noinline)) void run_asid_avx512(MultiBenchShared *sh, uint32_t a) { run_single_asid_simd16_impl(sh, a, GNO_V62_SIMD_AVX512_16); }

static void *warp_worker_fn(void *arg) {
    MultiBenchShared *sh = (MultiBenchShared *)arg;
    while (1) {
        uint32_t a = atomic_fetch_add_explicit(&sh->next_asid, 1u, memory_order_relaxed);
        if (a >= sh->num_asids) break;
        if (sh->mode == 0u) {
            run_single_asid_posix(sh, a);
        } else {
            uint32_t t = sh->cfg.simd_tier;
            if (t == GNO_V62_SIMD_AVX512_16) run_asid_avx512(sh, a);
            else if (t == GNO_V62_SIMD_AVX2_8) run_asid_avx2(sh, a);
            else if (t == GNO_V62_SIMD_SSE2_4) run_asid_sse2(sh, a);
            else run_asid_scalar(sh, a);
        }
    }
    return NULL;
}

int gno_v62_run_multi_bench(
    uint32_t mode,
    uint32_t n_ops_per_asid,
    uint32_t regime,
    uint64_t seed,
    const GnoV62Config *cfg,
    GnoV62BenchResult *out
) {
    if (!cfg || !out || n_ops_per_asid < GNO_V62_TX_BATCH) return -1;
    uint32_t num_asids = cfg->num_asids;
    if (num_asids == 0u || num_asids > GNO_V62_NUM_ASIDS) num_asids = GNO_V62_NUM_ASIDS;
    uint32_t workers = cfg->workers;
    if (workers == 0u) workers = 1u;
    if (workers > 4u) workers = 4u;

    MultiBenchShared *sh = (MultiBenchShared *)calloc(1, sizeof(MultiBenchShared));
    if (!sh) return -1;
    sh->mode = mode;
    sh->num_asids = num_asids;
    sh->n_ops_per_asid = n_ops_per_asid;
    sh->regime = regime;
    sh->seed = seed;
    sh->cfg = *cfg;
    atomic_store(&sh->next_asid, 0u);

    for (uint32_t a = 0u; a < num_asids; a++) {
        sh->ops[a] = gen_asid_ops(a, n_ops_per_asid, regime, seed);
        if (!sh->ops[a]) {
            for (uint32_t j = 0u; j < a; j++) free(sh->ops[j]);
            free(sh);
            return -1;
        }
    }

    double t_all0 = now_us();
    pthread_t th[4];
    for (uint32_t w = 1u; w < workers; w++) pthread_create(&th[w], NULL, warp_worker_fn, sh);
    warp_worker_fn(sh);
    for (uint32_t w = 1u; w < workers; w++) pthread_join(th[w], NULL);
    double elapsed = now_us() - t_all0;

    memset(out, 0, sizeof(*out));
    double sum_ex = 0.0, sum_ip = 0.0, sum_ck = 0.0, sum_rc = 0.0;
    for (uint32_t a = 0u; a < num_asids; a++) {
        sum_ex += sh->exec_us[a];
        sum_ip += sh->ipc_us[a];
        sum_ck += sh->ckpt_us[a];
        sum_rc += sh->rec_us[a];
        out->retained_bytes += sh->retained_b[a];
        out->written_bytes += sh->written_b[a];
        out->bucket_overflows += sh->overflows[a];
        out->pages_promoted += sh->promoted[a];
        out->autopilot_switches += sh->autopilot_sw[a];
        out->slot_direct_undos += sh->slot_undos[a];
        out->read_xor_64 ^= sh->read_xor[a];
        out->ipc_xor_64 ^= sh->ipc_xor[a];
        out->recovered_xor_64 ^= sh->rec_xor[a];
        out->fb_xor_64 ^= sh->fb_xor[a];
        free(sh->ops[a]);
    }
    free(sh);

    out->elapsed_us = elapsed;
    out->exec_us = sum_ex / (double)workers;
    out->ipc_us = sum_ip / (double)workers;
    out->ckpt_us = sum_ck / (double)workers;
    out->recover_us = sum_rc / (double)workers;
    out->workers_used = workers;
    out->num_asids = num_asids;
    out->n_ops_total = num_asids * n_ops_per_asid;
    out->simd_tier_used = cfg->simd_tier;
    out->m_ops_per_sec = (double)out->n_ops_total / (elapsed > 1e-6 ? elapsed : 1e-6);
    return 0;
}
