/* GPU-Native OS v6.0 Kernel (`GNO-OMNI`):
 * First-Principles General-Purpose 32/64-bit Deterministic ISA +
 * Unified 64B-Aligned SIMD4 Bucketed Transactional Arena +
 * Loop-Hoisted Branchless Probing + Direct Framebuffer Tile I/O.
 */
#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v60.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define GNO_V60_HAS_SSE2 1
#else
#define GNO_V60_HAS_SSE2 0
#endif

#define GNO_V60_KEY_MASK       (GNO_V60_TOTAL_KEYS - 1u)
#define GNO_V60_GEN_SHIFT      18u
#define GNO_V60_KEY_BITS_MASK  ((1u << GNO_V60_GEN_SHIFT) - 1u)
#define GNO_V60_TX_BATCH       32u
#define GNO_V60_SLICE_WORDS    64u
#define GNO_V60_MAX_DENSE      64u
#define GNO_V60_IPC_CAP        256u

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

static inline uint32_t hash_key32(uint32_t k, uint32_t hash_fn) {
    if (hash_fn == 0u) {
        return (k * 2654435761u) >> 2u;
    } else if (hash_fn == 1u) {
        uint32_t x = k ^ (k >> 16);
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        return x;
    } else {
        uint32_t x = k + 0x9E3779B9u;
        x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
        x = (x ^ (x >> 13)) * 0xC2B2AE35u;
        return x ^ (x >> 16);
    }
}

static inline uint64_t root_val_of(uint64_t seed, uint32_t rk) {
    return mix64(seed ^ ((uint64_t)rk * 0x9E3779B97F4A7C15ULL));
}

/* ============================================================================
 * 64B Cache-Line-Aligned 4-Way SIMD Bucketed Arena (`Bucket4_60`)
 * ============================================================================ */
typedef struct __attribute__((aligned(64))) {
    uint32_t key_gen[4];
    uint64_t val[4];
    uint64_t pad[2];
} Bucket4_60;

_Static_assert(sizeof(Bucket4_60) == 64, "Bucket4_60 must be exactly 1 cache line (64B)");

typedef struct {
    uint64_t vals[GNO_V60_WORDS_PER_PAGE];
    uint64_t dirty_bm[8]; /* 512 bits */
    uint32_t page_id;
    uint32_t pad;
} DensePage60;

typedef struct {
    uint16_t dense_idx_p1;
    uint16_t sparse_cnt;
    uint32_t pad;
} ExecMeta60;

typedef struct {
    uint32_t raw_key;
    uint32_t slot_enc; /* bit 31 = dense, else bucket_idx*4 + lane */
    uint64_t old_val;
    uint8_t  existed;
    uint8_t  pad[7];
} UndoRec60;

typedef struct {
    Bucket4_60  *buckets;
    uint32_t     bucket_cap;
    uint32_t     bucket_mask;
    uint32_t     gen;
    uint32_t     hash_fn;
    uint32_t     promote_thresh;
    uint32_t     load_factor_pct;
    uint32_t     use_quad;
    uint32_t     use_simd;
    uint32_t     sparse_count;
    uint32_t     active_pages;
    uint32_t     dense_used;
    uint64_t     bucket_overflows;
    uint64_t     pages_promoted;

    uint64_t     dense_bm[GNO_V60_NUM_PAGES / 64u];
    uint64_t     page_dirty_bm[GNO_V60_NUM_PAGES / 64u];
    uint64_t     sector_bm[GNO_V60_NUM_PAGES];
    ExecMeta60   emeta[GNO_V60_NUM_PAGES];
    DensePage60 *dense_pool;

    uint32_t    *dirty_keys;
    uint32_t     dirty_keys_len;
    uint32_t     dirty_keys_cap;
} Arena60;

static uint32_t next_pow2_u32(uint32_t v) {
    if (v < 64u) return 64u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static int arena60_init(Arena60 *a, uint32_t est_keys, uint32_t lf_pct) {
    memset(a, 0, sizeof(*a));
    if (lf_pct < 30u) lf_pct = 30u;
    if (lf_pct > 85u) lf_pct = 85u;
    uint32_t slots_needed = (est_keys * 100u) / lf_pct + 256u;
    uint32_t bcap = next_pow2_u32((slots_needed + 3u) / 4u);
    if (bcap < 256u) bcap = 256u;
    if (posix_memalign((void **)&a->buckets, 64, (size_t)bcap * sizeof(Bucket4_60)) != 0) {
        return -1;
    }
    memset(a->buckets, 0, (size_t)bcap * sizeof(Bucket4_60));
    a->bucket_cap = bcap;
    a->bucket_mask = bcap - 1u;
    a->gen = 1u;
    a->dense_pool = (DensePage60 *)calloc(GNO_V60_MAX_DENSE, sizeof(DensePage60));
    a->dirty_keys_cap = bcap * 4u;
    a->dirty_keys = (uint32_t *)malloc((size_t)a->dirty_keys_cap * sizeof(uint32_t));
    if (!a->dense_pool || !a->dirty_keys) {
        free(a->buckets);
        free(a->dense_pool);
        free(a->dirty_keys);
        return -1;
    }
    return 0;
}

static void arena60_free(Arena60 *a) {
    free(a->buckets);
    free(a->dense_pool);
    free(a->dirty_keys);
    memset(a, 0, sizeof(*a));
}

static void arena60_reset(Arena60 *a, const GnoV60Config *cfg, uint32_t use_quad) {
    a->gen++;
    if (a->gen >= 16000u) {
        memset(a->buckets, 0, (size_t)a->bucket_cap * sizeof(Bucket4_60));
        a->gen = 1u;
    }
    a->hash_fn = cfg->hash_fn;
    a->promote_thresh = cfg->promote_thresh;
    a->load_factor_pct = cfg->load_factor_pct;
    a->use_quad = use_quad;
    a->use_simd = cfg->use_avx2_probe;
    a->sparse_count = 0u;
    a->active_pages = 0u;
    a->dense_used = 0u;
    a->bucket_overflows = 0u;
    a->pages_promoted = 0u;
    a->dirty_keys_len = 0u;
    memset(a->dense_bm, 0, sizeof(a->dense_bm));
    memset(a->page_dirty_bm, 0, sizeof(a->page_dirty_bm));
    memset(a->sector_bm, 0, sizeof(a->sector_bm));
    memset(a->emeta, 0, sizeof(a->emeta));
}

static inline __attribute__((always_inline)) int arena60_probe_bucket_simd(
    const Bucket4_60 *b, uint32_t target, uint32_t gen_hi, int use_simd, int *out_empty_lane
) {
#if GNO_V60_HAS_SSE2
    if (use_simd) {
        __m128i kv = _mm_load_si128((const __m128i *)b->key_gen);
        __m128i tv = _mm_set1_epi32((int)target);
        int eq_mask = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(kv, tv)));
        if (eq_mask) {
            return __builtin_ctz((unsigned)eq_mask);
        }
        __m128i gmask = _mm_set1_epi32((int)(~GNO_V60_KEY_BITS_MASK));
        __m128i gv = _mm_set1_epi32((int)gen_hi);
        int valid_mask = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(kv, gmask), gv)));
        int empty_mask = (~valid_mask) & 0xF;
        if (empty_mask) {
            *out_empty_lane = __builtin_ctz((unsigned)empty_mask);
        } else {
            *out_empty_lane = -1;
        }
        return -1;
    }
#else
    (void)use_simd;
#endif
    int empty_lane = -1;
    for (int i = 0; i < 4; i++) {
        uint32_t kg = b->key_gen[i];
        if (kg == target) return i;
        if (empty_lane < 0 && (kg & ~GNO_V60_KEY_BITS_MASK) != gen_hi) {
            empty_lane = i;
        }
    }
    *out_empty_lane = empty_lane;
    return -1;
}

static inline __attribute__((always_inline)) int arena60_sparse_get_impl(
    const Arena60 *a, uint32_t rk, uint64_t *out_val, const int is_quad
) {
    uint32_t gen_hi = a->gen << GNO_V60_GEN_SHIFT;
    uint32_t target = gen_hi | rk;
    uint32_t b_idx = hash_key32(rk, a->hash_fn) & a->bucket_mask;
    uint32_t step = 1u;
    uint32_t probes = 0u;
    while (probes < a->bucket_cap) {
        const Bucket4_60 *b = &a->buckets[b_idx];
        int empty_lane = -1;
        int hit = arena60_probe_bucket_simd(b, target, gen_hi, (int)a->use_simd, &empty_lane);
        if (hit >= 0) {
            *out_val = b->val[hit];
            return 1;
        }
        if (empty_lane >= 0) {
            return 0;
        }
        b_idx = (b_idx + (is_quad ? step++ : 1u)) & a->bucket_mask;
        probes++;
    }
    return 0;
}

static inline __attribute__((always_inline)) uint64_t arena60_read_impl(
    const Arena60 *a, uint64_t seed, uint32_t rk, uint32_t fgran, const int is_quad
) {
    uint32_t pg = rk >> 9u;
    uint32_t off = rk & 511u;
    uint32_t pword = pg >> 6u;
    uint64_t pbit = 1ULL << (pg & 63u);

    if (__builtin_expect((a->dense_bm[pword] & pbit) != 0ULL, 0)) {
        uint32_t di = a->emeta[pg].dense_idx_p1;
        return a->dense_pool[di - 1u].vals[off];
    }
    int may_hit;
    if (__builtin_expect(fgran == GNO_V60_FILTER_SECTOR64, 1)) {
        may_hit = (a->sector_bm[pg] & (1ULL << (off >> 3u))) != 0ULL;
    } else if (fgran == GNO_V60_FILTER_LINE128) {
        may_hit = (a->sector_bm[pg] & (1ULL << (off >> 4u))) != 0ULL;
    } else {
        may_hit = (a->page_dirty_bm[pword] & pbit) != 0ULL;
    }
    if (may_hit) {
        uint64_t v = 0;
        if (arena60_sparse_get_impl(a, rk, &v, is_quad)) return v;
    }
    return root_val_of(seed, rk);
}

static void arena60_promote_page(Arena60 *a, uint64_t seed, uint32_t pg, const int is_quad) {
    if (a->dense_used >= GNO_V60_MAX_DENSE) return;
    if (a->emeta[pg].dense_idx_p1 != 0u) return;

    uint32_t idx = a->dense_used++;
    DensePage60 *dp = &a->dense_pool[idx];
    dp->page_id = pg;
    memset(dp->dirty_bm, 0, sizeof(dp->dirty_bm));

    uint32_t base_k = pg << 9u;
    for (uint32_t off = 0u; off < GNO_V60_WORDS_PER_PAGE; off++) {
        uint64_t v = 0;
        if (arena60_sparse_get_impl(a, base_k + off, &v, is_quad)) {
            dp->vals[off] = v;
            dp->dirty_bm[off >> 6u] |= (1ULL << (off & 63u));
        } else {
            dp->vals[off] = root_val_of(seed, base_k + off);
        }
    }
    a->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
    a->dense_bm[pg >> 6u] |= (1ULL << (pg & 63u));
    a->pages_promoted++;
}

static inline __attribute__((always_inline)) uint32_t arena60_put_impl(
    Arena60 *a, uint64_t seed, uint32_t rk, uint64_t val, uint32_t fgran,
    int *out_existed, uint64_t *out_old_val, const int is_quad
) {
    uint32_t pg = rk >> 9u;
    uint32_t off = rk & 511u;
    uint32_t pword = pg >> 6u;
    uint64_t pbit = 1ULL << (pg & 63u);

    if (__builtin_expect((a->dense_bm[pword] & pbit) != 0ULL, 0)) {
        uint32_t di = a->emeta[pg].dense_idx_p1 - 1u;
        DensePage60 *dp = &a->dense_pool[di];
        *out_existed = 1;
        *out_old_val = dp->vals[off];
        dp->vals[off] = val;
        dp->dirty_bm[off >> 6u] |= (1ULL << (off & 63u));
        return 0x80000000u | (di << 9u) | off;
    }

    if (!(a->page_dirty_bm[pword] & pbit)) {
        a->page_dirty_bm[pword] |= pbit;
        a->active_pages++;
    }
    if (fgran == GNO_V60_FILTER_SECTOR64) {
        a->sector_bm[pg] |= (1ULL << (off >> 3u));
    } else if (fgran == GNO_V60_FILTER_LINE128) {
        a->sector_bm[pg] |= (1ULL << (off >> 4u));
    }

    uint32_t gen_hi = a->gen << GNO_V60_GEN_SHIFT;
    uint32_t target = gen_hi | rk;
    uint32_t b_idx = hash_key32(rk, a->hash_fn) & a->bucket_mask;
    uint32_t step = 1u;
    uint32_t probes = 0u;
    while (probes < a->bucket_cap) {
        Bucket4_60 *b = &a->buckets[b_idx];
        int empty_lane = -1;
        int hit = arena60_probe_bucket_simd(b, target, gen_hi, (int)a->use_simd, &empty_lane);
        if (hit >= 0) {
            *out_existed = 1;
            *out_old_val = b->val[hit];
            b->val[hit] = val;
            return (b_idx << 2u) | (uint32_t)hit;
        }
        if (empty_lane >= 0) {
            *out_existed = 0;
            *out_old_val = root_val_of(seed, rk);
            b->key_gen[empty_lane] = target;
            b->val[empty_lane] = val;
            a->sparse_count++;
            a->emeta[pg].sparse_cnt++;
            if (a->dirty_keys_len < a->dirty_keys_cap) {
                a->dirty_keys[a->dirty_keys_len++] = rk;
            }
            if (a->promote_thresh < 512u && a->emeta[pg].sparse_cnt >= a->promote_thresh) {
                arena60_promote_page(a, seed, pg, is_quad);
            }
            return (b_idx << 2u) | (uint32_t)empty_lane;
        }
        a->bucket_overflows++;
        b_idx = (b_idx + (is_quad ? step++ : 1u)) & a->bucket_mask;
        probes++;
    }
    *out_existed = 0;
    *out_old_val = root_val_of(seed, rk);
    return 0xFFFFFFFFu;
}

static inline void arena60_undo_slot(Arena60 *a, const UndoRec60 *u) {
    if (u->slot_enc == 0xFFFFFFFFu) return;
    if (u->slot_enc & 0x80000000u) {
        uint32_t di = (u->slot_enc >> 9u) & 0x3Fu;
        uint32_t off = u->slot_enc & 511u;
        a->dense_pool[di].vals[off] = u->old_val;
    } else {
        uint32_t pg = u->raw_key >> 9u;
        uint32_t di_p1 = a->emeta[pg].dense_idx_p1;
        if (di_p1 != 0u) {
            a->dense_pool[di_p1 - 1u].vals[u->raw_key & 511u] = u->old_val;
        } else {
            uint32_t b_idx = u->slot_enc >> 2u;
            uint32_t lane = u->slot_enc & 3u;
            a->buckets[b_idx].val[lane] = u->old_val;
        }
    }
}

/* ============================================================================
 * General-Purpose GNO-OMNI ISA v1 Executor (Exact 32/64-bit Semantics)
 * ============================================================================ */
static int run_isa_internal(
    Arena60 *arena,
    const GnoV60Insn *prog,
    uint32_t prog_len,
    uint32_t max_steps,
    uint32_t cap_perms,
    uint32_t key_limit,
    uint64_t seed,
    uint32_t fgran,
    const int is_quad,
    GnoV60IsaResult *out
) {
    uint64_t regs[GNO_V60_MAX_REGS];
    memset(regs, 0, sizeof(regs));
    uint32_t fb[GNO_V60_FB_PIXELS];
    memset(fb, 0, sizeof(fb));
    uint64_t ipc_ring[GNO_V60_IPC_CAP];
    uint32_t ipc_head = 0u, ipc_tail = 0u;

    UndoRec60 undo_buf[256];
    uint32_t undo_len = 0u;
    int in_tx = 0;

    uint32_t pc = 0u;
    uint32_t steps = 0u;
    uint32_t trap = GNO_V60_TRAP_NONE;
    uint32_t tx_commits = 0u, tx_aborts = 0u, cap_faults = 0u, fb_writes = 0u;
    uint64_t ipc_xor = 0ULL;

    if (key_limit == 0u || key_limit > GNO_V60_TOTAL_KEYS) {
        key_limit = GNO_V60_TOTAL_KEYS;
    }

    while (steps < max_steps) {
        if (pc >= prog_len) {
            trap = GNO_V60_TRAP_HALT;
            break;
        }
        GnoV60Insn ins = prog[pc];
        uint32_t rd = ins.rd & 15u;
        uint32_t rs1 = ins.rs1 & 15u;
        uint32_t rs2 = ins.rs2 & 15u;
        uint32_t next_pc = pc + 1u;
        steps++;

        switch (ins.op) {
            case GNO_OP_NOP:
                break;
            case GNO_OP_MOVI:
                regs[rd] = (uint64_t)(int64_t)ins.imm;
                break;
            case GNO_OP_ADD64:
                regs[rd] = regs[rs1] + regs[rs2];
                break;
            case GNO_OP_SUB64:
                regs[rd] = regs[rs1] - regs[rs2];
                break;
            case GNO_OP_MUL64:
                regs[rd] = regs[rs1] * regs[rs2];
                break;
            case GNO_OP_ADD32:
                regs[rd] = (uint64_t)(uint32_t)((uint32_t)regs[rs1] + (uint32_t)regs[rs2]);
                break;
            case GNO_OP_SUB32:
                regs[rd] = (uint64_t)(uint32_t)((uint32_t)regs[rs1] - (uint32_t)regs[rs2]);
                break;
            case GNO_OP_XOR64:
                regs[rd] = regs[rs1] ^ regs[rs2];
                break;
            case GNO_OP_AND64:
                regs[rd] = regs[rs1] & regs[rs2];
                break;
            case GNO_OP_OR64:
                regs[rd] = regs[rs1] | regs[rs2];
                break;
            case GNO_OP_SHL64:
                regs[rd] = regs[rs1] << (regs[rs2] & 63u);
                break;
            case GNO_OP_SHR64:
                regs[rd] = regs[rs1] >> (regs[rs2] & 63u);
                break;
            case GNO_OP_SAR64: {
                uint32_t sh = (uint32_t)(regs[rs2] & 63u);
                uint64_t v = regs[rs1];
                if (sh == 0u) {
                    regs[rd] = v;
                } else if (v & (1ULL << 63)) {
                    regs[rd] = (v >> sh) | (~0ULL << (64u - sh));
                } else {
                    regs[rd] = v >> sh;
                }
                break;
            }
            case GNO_OP_ADDI64:
                regs[rd] = regs[rs1] + (uint64_t)(int64_t)ins.imm;
                break;
            case GNO_OP_BEQ:
                if (regs[rs1] == regs[rs2]) next_pc = (uint32_t)ins.imm;
                break;
            case GNO_OP_BNE:
                if (regs[rs1] != regs[rs2]) next_pc = (uint32_t)ins.imm;
                break;
            case GNO_OP_BLT:
                if (regs[rs1] < regs[rs2]) next_pc = (uint32_t)ins.imm;
                break;
            case GNO_OP_JMP:
                next_pc = (uint32_t)ins.imm;
                break;
            case GNO_OP_LD64: {
                if (!(cap_perms & GNO_V60_CAP_READ)) {
                    cap_faults++;
                    trap = GNO_V60_TRAP_CAP_FAULT;
                    goto done;
                }
                uint64_t addr = regs[rs1] + (uint64_t)(int64_t)ins.imm;
                if (addr >= (uint64_t)key_limit) {
                    cap_faults++;
                    trap = GNO_V60_TRAP_CAP_FAULT;
                    goto done;
                }
                regs[rd] = arena60_read_impl(arena, seed, (uint32_t)addr, fgran, is_quad);
                break;
            }
            case GNO_OP_ST64: {
                if (!(cap_perms & GNO_V60_CAP_WRITE)) {
                    cap_faults++;
                    trap = GNO_V60_TRAP_CAP_FAULT;
                    goto done;
                }
                uint64_t addr = regs[rs1] + (uint64_t)(int64_t)ins.imm;
                if (addr >= (uint64_t)key_limit) {
                    cap_faults++;
                    trap = GNO_V60_TRAP_CAP_FAULT;
                    goto done;
                }
                int ex = 0;
                uint64_t ov = 0;
                uint32_t slot = arena60_put_impl(arena, seed, (uint32_t)addr, regs[rs2], fgran, &ex, &ov, is_quad);
                if (in_tx && undo_len < 256u) {
                    undo_buf[undo_len].raw_key = (uint32_t)addr;
                    undo_buf[undo_len].slot_enc = slot;
                    undo_buf[undo_len].old_val = ov;
                    undo_buf[undo_len].existed = (uint8_t)ex;
                    undo_len++;
                }
                break;
            }
            case GNO_OP_TX_BEGIN:
                in_tx = 1;
                undo_len = 0u;
                break;
            case GNO_OP_TX_COMMIT:
                in_tx = 0;
                undo_len = 0u;
                tx_commits++;
                break;
            case GNO_OP_TX_ABORT:
                while (undo_len > 0u) {
                    undo_len--;
                    arena60_undo_slot(arena, &undo_buf[undo_len]);
                }
                in_tx = 0;
                tx_aborts++;
                break;
            case GNO_OP_IPC_SEND:
                if (!(cap_perms & GNO_V60_CAP_IPC)) {
                    cap_faults++;
                    trap = GNO_V60_TRAP_CAP_FAULT;
                    goto done;
                }
                if ((ipc_tail - ipc_head) < GNO_V60_IPC_CAP) {
                    uint64_t payload = mix64(regs[rs1] ^ regs[rs2]);
                    ipc_ring[ipc_tail & (GNO_V60_IPC_CAP - 1u)] = payload;
                    ipc_tail++;
                    ipc_xor ^= payload;
                }
                break;
            case GNO_OP_IPC_RECV:
                if (!(cap_perms & GNO_V60_CAP_IPC)) {
                    cap_faults++;
                    trap = GNO_V60_TRAP_CAP_FAULT;
                    goto done;
                }
                if (ipc_head < ipc_tail) {
                    regs[rd] = ipc_ring[ipc_head & (GNO_V60_IPC_CAP - 1u)];
                    ipc_head++;
                } else {
                    regs[rd] = 0ULL;
                }
                break;
            case GNO_OP_FB_PLOT: {
                if (!(cap_perms & GNO_V60_CAP_FB)) {
                    cap_faults++;
                    trap = GNO_V60_TRAP_CAP_FAULT;
                    goto done;
                }
                uint32_t pix = (uint32_t)(regs[rs1] & (GNO_V60_FB_PIXELS - 1u));
                fb[pix] = (uint32_t)regs[rs2];
                fb_writes++;
                break;
            }
            case GNO_OP_HALT:
                trap = GNO_V60_TRAP_HALT;
                goto done;
            default:
                trap = GNO_V60_TRAP_BAD_OP;
                goto done;
        }
        pc = next_pc;
    }
    if (trap == GNO_V60_TRAP_NONE && steps >= max_steps) {
        trap = GNO_V60_TRAP_BUDGET;
    }

done:;
    uint64_t reg_xor = 0ULL;
    for (uint32_t i = 0u; i < GNO_V60_MAX_REGS; i++) {
        out->regs[i] = regs[i];
        reg_xor ^= mix64(((uint64_t)i << 56) ^ regs[i]);
    }
    uint64_t mem_xor = 0ULL;
    uint32_t check_lim = key_limit < 4096u ? key_limit : 4096u;
    for (uint32_t k = 0u; k < check_lim; k++) {
        uint64_t v = arena60_read_impl(arena, seed, k, fgran, is_quad);
        if (v != root_val_of(seed, k)) {
            mem_xor ^= mix64(((uint64_t)k << 32) ^ v);
        }
    }
    uint64_t fb_xor = 0ULL;
    for (uint32_t p = 0u; p < GNO_V60_FB_PIXELS; p++) {
        if (fb[p] != 0u) {
            fb_xor ^= mix64(((uint64_t)p << 32) ^ (uint64_t)fb[p]);
        }
    }
    out->trap_code = trap;
    out->steps_executed = steps;
    out->tx_commits = tx_commits;
    out->tx_aborts = tx_aborts;
    out->cap_faults = cap_faults;
    out->fb_writes = fb_writes;
    out->reg_xor_64 = reg_xor;
    out->mem_xor_64 = mem_xor;
    out->ipc_xor_64 = ipc_xor;
    out->fb_xor_64 = fb_xor;
    return 0;
}

int gno_v60_run_isa_program(
    const GnoV60Insn *prog,
    uint32_t prog_len,
    uint32_t max_steps,
    uint32_t cap_perms,
    uint32_t key_limit,
    uint64_t seed,
    const GnoV60Config *cfg,
    GnoV60IsaResult *out
) {
    if (!prog || !cfg || !out) return -1;
    Arena60 arena;
    if (arena60_init(&arena, 4096u, cfg->load_factor_pct) != 0) return -1;
    uint32_t use_quad = (cfg->probe_step_mode == GNO_V60_PROBE_QUAD) ? 1u : 0u;
    arena60_reset(&arena, cfg, use_quad);
    int rc = use_quad
        ? run_isa_internal(&arena, prog, prog_len, max_steps, cap_perms, key_limit, seed, cfg->filter_gran, 1, out)
        : run_isa_internal(&arena, prog, prog_len, max_steps, cap_perms, key_limit, seed, cfg->filter_gran, 0, out);
    arena60_free(&arena);
    return rc;
}

/* ============================================================================
 * Multi-Regime OS Benchmark Workload Generator (Deterministic across modes)
 * ============================================================================ */
typedef struct {
    uint32_t raw_key;
    uint8_t  is_write;
    uint8_t  abort_tx;
    uint8_t  is_ipc;
    uint8_t  is_fb;
    uint64_t val;
} V60Op;

typedef struct {
    uint32_t raw_key;
    uint64_t val;
} CkptRec60;

static V60Op *gen_workload_v60(uint32_t n_ops, uint32_t regime, uint64_t seed) {
    V60Op *ops = (V60Op *)malloc((size_t)n_ops * sizeof(V60Op));
    if (!ops) return NULL;
    uint64_t st = seed ^ ((uint64_t)(regime + 1u) * 0xD1B54A32D192ED03ULL);
    for (uint32_t i = 0u; i < n_ops; i++) {
        st = mix64(st + 0x9E3779B97F4A7C15ULL);
        uint32_t r1 = (uint32_t)(st & 0xFFFFFFFFu);
        uint32_t r2 = (uint32_t)(st >> 32u);
        uint32_t rk;
        if (regime == 1u) {
            rk = r1 & GNO_V60_KEY_MASK;
        } else if (regime == 2u) {
            rk = r1 & 2047u;
        } else if (regime == 3u) {
            rk = r1 & 16383u;
        } else {
            rk = ((r2 & 3u) != 0u) ? (r1 & 4095u) : (r1 & GNO_V60_KEY_MASK);
        }
        ops[i].raw_key = rk;
        ops[i].is_write = (uint8_t)((r2 % 100u) < 42u);
        ops[i].abort_tx = (uint8_t)(((i & (GNO_V60_TX_BATCH - 1u)) == (GNO_V60_TX_BATCH - 1u)) && ((r2 & 7u) == 0u));
        ops[i].is_ipc = (uint8_t)((i & 63u) == 0u);
        ops[i].is_fb = (uint8_t)((regime == 2u) ? ((i & 7u) == 0u) : ((i & 31u) == 0u));
        ops[i].val = mix64(st ^ (uint64_t)rk);
    }
    return ops;
}

static uint32_t build_builtin_isa_prog(GnoV60Insn *p, uint32_t iters) {
    uint32_t n = 0u;
    p[n++] = (GnoV60Insn){GNO_OP_MOVI, 1, 0, 0, (int32_t)iters};
    p[n++] = (GnoV60Insn){GNO_OP_MOVI, 2, 0, 0, 0};
    p[n++] = (GnoV60Insn){GNO_OP_MOVI, 3, 0, 0, 1};
    p[n++] = (GnoV60Insn){GNO_OP_MOVI, 4, 0, 0, 0x12345};
    p[n++] = (GnoV60Insn){GNO_OP_MOVI, 5, 0, 0, 0x7FFFFF00};
    p[n++] = (GnoV60Insn){GNO_OP_TX_BEGIN, 0, 0, 0, 0};
    p[n++] = (GnoV60Insn){GNO_OP_LD64, 6, 2, 0, 0};
    p[n++] = (GnoV60Insn){GNO_OP_ADD64, 4, 4, 6, 0};
    p[n++] = (GnoV60Insn){GNO_OP_ADD32, 5, 5, 6, 0};
    p[n++] = (GnoV60Insn){GNO_OP_XOR64, 7, 4, 5, 0};
    p[n++] = (GnoV60Insn){GNO_OP_ST64, 0, 2, 7, 64};
    p[n++] = (GnoV60Insn){GNO_OP_FB_PLOT, 0, 2, 7, 0};
    p[n++] = (GnoV60Insn){GNO_OP_TX_COMMIT, 0, 0, 0, 0};
    p[n++] = (GnoV60Insn){GNO_OP_IPC_SEND, 0, 2, 7, 0};
    p[n++] = (GnoV60Insn){GNO_OP_IPC_RECV, 8, 0, 0, 0};
    p[n++] = (GnoV60Insn){GNO_OP_XOR64, 4, 4, 8, 0};
    p[n++] = (GnoV60Insn){GNO_OP_ADD64, 2, 2, 3, 0};
    p[n++] = (GnoV60Insn){GNO_OP_BLT, 0, 2, 1, 5};
    p[n++] = (GnoV60Insn){GNO_OP_TX_BEGIN, 0, 0, 0, 0};
    p[n++] = (GnoV60Insn){GNO_OP_MOVI, 9, 0, 0, 0x55AA};
    p[n++] = (GnoV60Insn){GNO_OP_ST64, 0, 3, 9, 64};
    p[n++] = (GnoV60Insn){GNO_OP_TX_ABORT, 0, 0, 0, 0};
    p[n++] = (GnoV60Insn){GNO_OP_LD64, 10, 3, 0, 64};
    p[n++] = (GnoV60Insn){GNO_OP_HALT, 0, 0, 0, 0};
    return n;
}

static int run_posix_baseline_v60(
    const V60Op *ops, uint32_t n_ops, uint64_t seed, GnoV60BenchResult *res
) {
    double t_all0 = now_us();
    uint64_t *mem = (uint64_t *)malloc((size_t)GNO_V60_TOTAL_KEYS * sizeof(uint64_t));
    uint64_t *ckpt_img = (uint64_t *)malloc((size_t)GNO_V60_TOTAL_KEYS * sizeof(uint64_t));
    uint32_t *fb = (uint32_t *)calloc(GNO_V60_FB_PIXELS, sizeof(uint32_t));
    if (!mem || !ckpt_img || !fb) {
        free(mem); free(ckpt_img); free(fb);
        return -1;
    }
    for (uint32_t k = 0u; k < GNO_V60_TOTAL_KEYS; k++) {
        mem[k] = root_val_of(seed, k);
    }

    UndoRec60 undo[GNO_V60_TX_BATCH];
    uint32_t ulen = 0u;
    uint32_t epoch_len = n_ops / GNO_V60_MAX_CKPTS;
    if (epoch_len < GNO_V60_TX_BATCH) epoch_len = GNO_V60_TX_BATCH;

    uint64_t read_xor = 0ULL, ipc_xor = 0ULL, fb_xor = 0ULL, written_bytes = 0ULL;
    double t_ipc = 0.0, t_ckpt = 0.0;
    double t_exec0 = now_us();

    for (uint32_t i = 0u; i < n_ops; i++) {
        const V60Op *op = &ops[i];
        if (op->is_write) {
            if (ulen < GNO_V60_TX_BATCH) {
                undo[ulen].raw_key = op->raw_key;
                undo[ulen].old_val = mem[op->raw_key];
                ulen++;
            }
            mem[op->raw_key] = op->val;
        } else {
            uint64_t v = mem[op->raw_key];
            read_xor ^= mix64((uint64_t)op->raw_key ^ v);
        }
        if (op->is_fb) {
            uint32_t pix = op->raw_key & (GNO_V60_FB_PIXELS - 1u);
            fb[pix] = (uint32_t)op->val;
        }
        if (op->is_ipc) {
            double ti0 = now_us();
            uint32_t base = op->raw_key & ~(GNO_V60_SLICE_WORDS - 1u);
            uint64_t copy_buf[GNO_V60_SLICE_WORDS];
            memcpy(copy_buf, &mem[base], sizeof(copy_buf));
            for (uint32_t j = 0u; j < GNO_V60_SLICE_WORDS; j++) {
                ipc_xor ^= mix64((uint64_t)(base + j) ^ copy_buf[j]);
            }
            t_ipc += (now_us() - ti0);
        }
        if ((i & (GNO_V60_TX_BATCH - 1u)) == (GNO_V60_TX_BATCH - 1u)) {
            if (op->abort_tx) {
                while (ulen > 0u) {
                    ulen--;
                    mem[undo[ulen].raw_key] = undo[ulen].old_val;
                }
            } else {
                ulen = 0u;
            }
        }
        if (((i + 1u) % epoch_len) == 0u) {
            double tc0 = now_us();
            memcpy(ckpt_img, mem, (size_t)GNO_V60_TOTAL_KEYS * sizeof(uint64_t));
            written_bytes += (uint64_t)GNO_V60_TOTAL_KEYS * sizeof(uint64_t);
            t_ckpt += (now_us() - tc0);
        }
    }
    double t_exec = (now_us() - t_exec0) - t_ipc - t_ckpt;

    double t_rec0 = now_us();
    uint64_t rec_xor = 0ULL;
    for (uint32_t k = 0u; k < GNO_V60_TOTAL_KEYS; k++) {
        uint64_t v = mem[k];
        if (v != root_val_of(seed, k)) {
            rec_xor ^= mix64(((uint64_t)k << 32) ^ v);
        }
    }
    double t_rec = now_us() - t_rec0;

    for (uint32_t p = 0u; p < GNO_V60_FB_PIXELS; p++) {
        if (fb[p] != 0u) fb_xor ^= mix64(((uint64_t)p << 32) ^ (uint64_t)fb[p]);
    }

    GnoV60Insn prog[32];
    uint32_t plen = build_builtin_isa_prog(prog, 64u);
    GnoV60Config def_cfg = {70u, 0u, 2u, 16u, 12u, 0u, 1u, 1u};
    GnoV60IsaResult isa_res;
    gno_v60_run_isa_program(prog, plen, 4096u, 15u, GNO_V60_TOTAL_KEYS, seed, &def_cfg, &isa_res);

    double elapsed = now_us() - t_all0;
    memset(res, 0, sizeof(*res));
    res->elapsed_us = elapsed;
    res->exec_us = t_exec;
    res->ipc_us = t_ipc;
    res->ckpt_us = t_ckpt;
    res->recover_us = t_rec;
    res->m_ops_per_sec = (double)n_ops / (elapsed > 1e-6 ? elapsed : 1e-6);
    res->workers_used = 1u;
    res->n_ops = n_ops;
    res->retained_bytes = (uint64_t)GNO_V60_TOTAL_KEYS * sizeof(uint64_t);
    res->written_bytes = written_bytes;
    res->read_xor_64 = read_xor;
    res->ipc_xor_64 = ipc_xor;
    res->recovered_xor_64 = rec_xor;
    res->fb_xor_64 = fb_xor;
    res->isa_reg_xor_64 = isa_res.reg_xor_64;

    free(mem);
    free(ckpt_img);
    free(fb);
    return 0;
}

static inline __attribute__((always_inline)) void exec_omni_loop_impl(
    Arena60 *a,
    const V60Op *ops,
    uint32_t start_i,
    uint32_t end_i,
    uint32_t epoch_len,
    uint64_t seed,
    uint32_t fgran,
    uint32_t *fb,
    CkptRec60 *ckpt_buf,
    uint32_t ckpt_cap,
    uint32_t *ckpt_len,
    uint64_t *io_read_xor,
    uint64_t *io_ipc_xor,
    uint64_t *io_written_bytes,
    uint64_t *io_slot_undos,
    double   *io_ipc_us,
    double   *io_ckpt_us,
    const int is_quad
) {
    UndoRec60 undo[GNO_V60_TX_BATCH];
    uint32_t ulen = 0u;
    uint64_t read_xor = *io_read_xor;
    uint64_t ipc_xor = *io_ipc_xor;
    uint64_t written_bytes = *io_written_bytes;
    uint64_t slot_undos = *io_slot_undos;
    double t_ipc = *io_ipc_us;
    double t_ckpt = *io_ckpt_us;
    uint32_t ckpt_cursor = 0u;

    for (uint32_t i = start_i; i < end_i; i++) {
        const V60Op *op = &ops[i];
        if (op->is_write) {
            int ex = 0;
            uint64_t ov = 0;
            uint32_t slot = arena60_put_impl(a, seed, op->raw_key, op->val, fgran, &ex, &ov, is_quad);
            if (ulen < GNO_V60_TX_BATCH) {
                undo[ulen].raw_key = op->raw_key;
                undo[ulen].slot_enc = slot;
                undo[ulen].old_val = ov;
                undo[ulen].existed = (uint8_t)ex;
                ulen++;
            }
        } else {
            uint64_t v = arena60_read_impl(a, seed, op->raw_key, fgran, is_quad);
            read_xor ^= mix64((uint64_t)op->raw_key ^ v);
        }
        if (op->is_fb) {
            uint32_t pix = op->raw_key & (GNO_V60_FB_PIXELS - 1u);
            fb[pix] = (uint32_t)op->val;
        }
        if (op->is_ipc) {
            double ti0 = now_us();
            uint32_t base = op->raw_key & ~(GNO_V60_SLICE_WORDS - 1u);
            uint32_t pg = base >> 9u;
            uint32_t off = base & 511u;
            if (__builtin_expect((a->dense_bm[pg >> 6u] & (1ULL << (pg & 63u))) != 0ULL, 0)) {
                const uint64_t *dpv = &a->dense_pool[a->emeta[pg].dense_idx_p1 - 1u].vals[off];
                for (uint32_t j = 0u; j < GNO_V60_SLICE_WORDS; j++) {
                    ipc_xor ^= mix64((uint64_t)(base + j) ^ dpv[j]);
                }
            } else if (fgran == GNO_V60_FILTER_SECTOR64) {
                uint32_t sbm = (uint32_t)((a->sector_bm[pg] >> (off >> 3u)) & 0xFFULL);
                if (sbm == 0u) {
                    for (uint32_t j = 0u; j < GNO_V60_SLICE_WORDS; j++) {
                        ipc_xor ^= mix64((uint64_t)(base + j) ^ root_val_of(seed, base + j));
                    }
                } else {
                    for (uint32_t c = 0u; c < 8u; c++) {
                        uint32_t cbase = base + (c << 3u);
                        if (!(sbm & (1u << c))) {
                            for (uint32_t j = 0u; j < 8u; j++) {
                                ipc_xor ^= mix64((uint64_t)(cbase + j) ^ root_val_of(seed, cbase + j));
                            }
                        } else {
                            for (uint32_t j = 0u; j < 8u; j++) {
                                uint64_t v = 0;
                                if (!arena60_sparse_get_impl(a, cbase + j, &v, is_quad)) {
                                    v = root_val_of(seed, cbase + j);
                                }
                                ipc_xor ^= mix64((uint64_t)(cbase + j) ^ v);
                            }
                        }
                    }
                }
            } else {
                for (uint32_t j = 0u; j < GNO_V60_SLICE_WORDS; j++) {
                    uint64_t v = arena60_read_impl(a, seed, base + j, fgran, is_quad);
                    ipc_xor ^= mix64((uint64_t)(base + j) ^ v);
                }
            }
            t_ipc += (now_us() - ti0);
        }
        if ((i & (GNO_V60_TX_BATCH - 1u)) == (GNO_V60_TX_BATCH - 1u)) {
            if (op->abort_tx) {
                while (ulen > 0u) {
                    ulen--;
                    arena60_undo_slot(a, &undo[ulen]);
                    slot_undos++;
                }
            } else {
                ulen = 0u;
            }
        }
        if (((i + 1u) % epoch_len) == 0u) {
            double tc0 = now_us();
            uint32_t cur = *ckpt_len;
            for (uint32_t d = ckpt_cursor; d < a->dirty_keys_len && cur < ckpt_cap; d++) {
                uint32_t rk = a->dirty_keys[d];
                ckpt_buf[cur].raw_key = rk;
                ckpt_buf[cur].val = arena60_read_impl(a, seed, rk, fgran, is_quad);
                cur++;
            }
            written_bytes += (uint64_t)(cur - *ckpt_len) * sizeof(CkptRec60);
            *ckpt_len = cur;
            ckpt_cursor = a->dirty_keys_len;
            t_ckpt += (now_us() - tc0);
        }
    }

    *io_read_xor = read_xor;
    *io_ipc_xor = ipc_xor;
    *io_written_bytes = written_bytes;
    *io_slot_undos = slot_undos;
    *io_ipc_us = t_ipc;
    *io_ckpt_us = t_ckpt;
}

static __attribute__((noinline)) void exec_omni_loop_lin(
    Arena60 *a, const V60Op *ops, uint32_t s, uint32_t e, uint32_t ep, uint64_t seed,
    uint32_t fg, uint32_t *fb, CkptRec60 *cb, uint32_t cc, uint32_t *cl,
    uint64_t *rx, uint64_t *ix, uint64_t *wb, uint64_t *su, double *ti, double *tc
) {
    exec_omni_loop_impl(a, ops, s, e, ep, seed, fg, fb, cb, cc, cl, rx, ix, wb, su, ti, tc, 0);
}

static __attribute__((noinline)) void exec_omni_loop_quad(
    Arena60 *a, const V60Op *ops, uint32_t s, uint32_t e, uint32_t ep, uint64_t seed,
    uint32_t fg, uint32_t *fb, CkptRec60 *cb, uint32_t cc, uint32_t *cl,
    uint64_t *rx, uint64_t *ix, uint64_t *wb, uint64_t *su, double *ti, double *tc
) {
    exec_omni_loop_impl(a, ops, s, e, ep, seed, fg, fb, cb, cc, cl, rx, ix, wb, su, ti, tc, 1);
}

static __attribute__((noinline)) uint64_t recover_omni_verify(
    const Arena60 *a, uint64_t seed, uint32_t fgran, const int is_quad
) {
    uint64_t rec_xor = 0ULL;
    for (uint32_t pw = 0u; pw < GNO_V60_NUM_PAGES / 64u; pw++) {
        uint64_t pbm = a->page_dirty_bm[pw];
        while (pbm) {
            uint32_t bit = (uint32_t)__builtin_ctzll(pbm);
            pbm &= (pbm - 1ULL);
            uint32_t pg = (pw << 6u) | bit;
            uint32_t base_k = pg << 9u;
            if (a->dense_bm[pw] & (1ULL << bit)) {
                const DensePage60 *dp = &a->dense_pool[a->emeta[pg].dense_idx_p1 - 1u];
                for (uint32_t off = 0u; off < GNO_V60_WORDS_PER_PAGE; off++) {
                    uint64_t v = dp->vals[off];
                    if (v != root_val_of(seed, base_k + off)) {
                        rec_xor ^= mix64(((uint64_t)(base_k + off) << 32) ^ v);
                    }
                }
            } else if (fgran == GNO_V60_FILTER_SECTOR64) {
                uint64_t sbm = a->sector_bm[pg];
                while (sbm) {
                    uint32_t sb = (uint32_t)__builtin_ctzll(sbm);
                    sbm &= (sbm - 1ULL);
                    uint32_t off0 = sb << 3u;
                    for (uint32_t j = 0u; j < 8u; j++) {
                        uint32_t rk = base_k + off0 + j;
                        uint64_t v = 0;
                        if (arena60_sparse_get_impl(a, rk, &v, is_quad)) {
                            if (v != root_val_of(seed, rk)) {
                                rec_xor ^= mix64(((uint64_t)rk << 32) ^ v);
                            }
                        }
                    }
                }
            } else {
                for (uint32_t off = 0u; off < GNO_V60_WORDS_PER_PAGE; off++) {
                    uint32_t rk = base_k + off;
                    uint64_t v = 0;
                    if (arena60_sparse_get_impl(a, rk, &v, is_quad)) {
                        if (v != root_val_of(seed, rk)) {
                            rec_xor ^= mix64(((uint64_t)rk << 32) ^ v);
                        }
                    }
                }
            }
        }
    }
    return rec_xor;
}

static int run_omni_simd4_v60(
    const V60Op *ops, uint32_t n_ops, uint64_t seed, const GnoV60Config *cfg, GnoV60BenchResult *res
) {
    double t_all0 = now_us();
    Arena60 arena;
    uint32_t est_keys = (n_ops * 45u) / 100u + 256u;
    if (est_keys > GNO_V60_TOTAL_KEYS) est_keys = GNO_V60_TOTAL_KEYS;
    if (arena60_init(&arena, est_keys, cfg->load_factor_pct) != 0) return -1;

    uint32_t *fb = (uint32_t *)calloc(GNO_V60_FB_PIXELS, sizeof(uint32_t));
    uint32_t ckpt_cap = est_keys + 4096u;
    CkptRec60 *ckpt_buf = (CkptRec60 *)malloc((size_t)ckpt_cap * sizeof(CkptRec60));
    if (!fb || !ckpt_buf) {
        free(fb); free(ckpt_buf); arena60_free(&arena);
        return -1;
    }

    uint32_t epoch_len = n_ops / GNO_V60_MAX_CKPTS;
    if (epoch_len < GNO_V60_TX_BATCH) epoch_len = GNO_V60_TX_BATCH;
    uint32_t p0_end = (n_ops / 8u) & ~(GNO_V60_TX_BATCH - 1u);
    if (p0_end < GNO_V60_TX_BATCH) p0_end = GNO_V60_TX_BATCH;

    uint32_t p0_quad = (cfg->probe_step_mode == GNO_V60_PROBE_QUAD) ? 1u : 0u;
    arena60_reset(&arena, cfg, p0_quad);

    uint32_t ckpt_len = 0u;
    uint64_t read_xor = 0ULL, ipc_xor = 0ULL, written_bytes = 0ULL, slot_undos = 0ULL;
    double t_ipc = 0.0, t_ckpt = 0.0;
    double t_exec0 = now_us();

    if (p0_quad) {
        exec_omni_loop_quad(&arena, ops, 0u, p0_end, epoch_len, seed, cfg->filter_gran,
                            fb, ckpt_buf, ckpt_cap, &ckpt_len, &read_xor, &ipc_xor,
                            &written_bytes, &slot_undos, &t_ipc, &t_ckpt);
    } else {
        exec_omni_loop_lin(&arena, ops, 0u, p0_end, epoch_len, seed, cfg->filter_gran,
                           fb, ckpt_buf, ckpt_cap, &ckpt_len, &read_xor, &ipc_xor,
                           &written_bytes, &slot_undos, &t_ipc, &t_ckpt);
    }

    uint32_t p1_quad = p0_quad;
    uint64_t adapt_quad = 0ULL;
    if (cfg->probe_step_mode == GNO_V60_PROBE_ADAPTIVE) {
        if (arena.active_pages >= 64u && cfg->load_factor_pct >= 70u) {
            p1_quad = 1u;
            adapt_quad = 1ULL;
        } else {
            p1_quad = 0u;
        }
    }

    uint32_t eff_quad = p0_quad;
    if (p1_quad != p0_quad) {
        uint32_t n_dk = arena.dirty_keys_len;
        CkptRec60 *tmp = (CkptRec60 *)malloc((size_t)(n_dk + 1u) * sizeof(CkptRec60));
        if (tmp) {
            uint32_t kept = 0u;
            for (uint32_t d = 0u; d < n_dk; d++) {
                uint32_t rk = arena.dirty_keys[d];
                if (!(arena.dense_bm[rk >> 15u] & (1ULL << ((rk >> 9u) & 63u)))) {
                    uint64_t v = 0;
                    if (arena60_sparse_get_impl(&arena, rk, &v, (int)p0_quad)) {
                        tmp[kept].raw_key = rk;
                        tmp[kept].val = v;
                        kept++;
                    }
                }
            }
            arena.gen++;
            if (arena.gen >= 16000u) {
                memset(arena.buckets, 0, (size_t)arena.bucket_cap * sizeof(Bucket4_60));
                arena.gen = 1u;
            }
            arena.use_quad = p1_quad;
            eff_quad = p1_quad;
            for (uint32_t d = 0u; d < kept; d++) {
                int ex = 0; uint64_t ov = 0;
                arena60_put_impl(&arena, seed, tmp[d].raw_key, tmp[d].val, cfg->filter_gran, &ex, &ov, (int)p1_quad);
            }
            free(tmp);
        }
    }

    if (eff_quad) {
        exec_omni_loop_quad(&arena, ops, p0_end, n_ops, epoch_len, seed, cfg->filter_gran,
                            fb, ckpt_buf, ckpt_cap, &ckpt_len, &read_xor, &ipc_xor,
                            &written_bytes, &slot_undos, &t_ipc, &t_ckpt);
    } else {
        exec_omni_loop_lin(&arena, ops, p0_end, n_ops, epoch_len, seed, cfg->filter_gran,
                           fb, ckpt_buf, ckpt_cap, &ckpt_len, &read_xor, &ipc_xor,
                           &written_bytes, &slot_undos, &t_ipc, &t_ckpt);
    }
    double t_exec = (now_us() - t_exec0) - t_ipc - t_ckpt;

    double t_rec0 = now_us();
    uint64_t rec_xor = recover_omni_verify(&arena, seed, cfg->filter_gran, (int)eff_quad);
    double t_rec = now_us() - t_rec0;

    uint64_t fb_xor = 0ULL;
    for (uint32_t p = 0u; p < GNO_V60_FB_PIXELS; p++) {
        if (fb[p] != 0u) fb_xor ^= mix64(((uint64_t)p << 32) ^ (uint64_t)fb[p]);
    }

    GnoV60Insn prog[32];
    uint32_t plen = build_builtin_isa_prog(prog, 64u);
    GnoV60IsaResult isa_res;
    gno_v60_run_isa_program(prog, plen, 4096u, 15u, GNO_V60_TOTAL_KEYS, seed, cfg, &isa_res);

    double elapsed = now_us() - t_all0;
    memset(res, 0, sizeof(*res));
    res->elapsed_us = elapsed;
    res->exec_us = t_exec;
    res->ipc_us = t_ipc;
    res->ckpt_us = t_ckpt;
    res->recover_us = t_rec;
    res->m_ops_per_sec = (double)n_ops / (elapsed > 1e-6 ? elapsed : 1e-6);
    res->workers_used = 1u;
    res->n_ops = n_ops;
    res->retained_bytes = (uint64_t)arena.bucket_cap * sizeof(Bucket4_60)
                        + (uint64_t)arena.dense_used * sizeof(DensePage60);
    res->written_bytes = written_bytes;
    res->bucket_overflows = arena.bucket_overflows;
    res->adaptive_quad_selected = adapt_quad;
    res->pages_promoted = arena.pages_promoted;
    res->slot_direct_undos = slot_undos;
    res->read_xor_64 = read_xor;
    res->ipc_xor_64 = ipc_xor;
    res->recovered_xor_64 = rec_xor;
    res->fb_xor_64 = fb_xor;
    res->isa_reg_xor_64 = isa_res.reg_xor_64;

    free(fb);
    free(ckpt_buf);
    arena60_free(&arena);
    return 0;
}

int gno_v60_run_bench(
    uint32_t mode,
    uint32_t workers,
    uint32_t n_ops,
    uint32_t regime,
    uint64_t seed,
    const GnoV60Config *cfg,
    GnoV60BenchResult *out
) {
    (void)workers;
    if (!cfg || !out || n_ops < GNO_V60_TX_BATCH) return -1;
    V60Op *ops = gen_workload_v60(n_ops, regime, seed);
    if (!ops) return -1;
    int rc = (mode == 0u)
        ? run_posix_baseline_v60(ops, n_ops, seed, out)
        : run_omni_simd4_v60(ops, n_ops, seed, cfg, out);
    free(ops);
    return rc;
}
