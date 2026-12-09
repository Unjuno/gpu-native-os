/* GPU-Native OS v6.5 Kernel (`GNO-ADAPT`):
 * SoA 8-Way AVX2 SIMD Probing (`KeyBucket8_65` 32B + `ValBucket8_65` 64B) +
 * 4 KiB L1D-Resident 1-Bit `epoch_bm` + Hoisted Filter/Probe Loops + ILP4 Recovery/IPC.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
#include "kernel_abi_v65.h"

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

static inline uint64_t xor_slice64_ilp4(uint64_t key_hi, uint32_t base_key, const uint64_t *vals) {
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint32_t j = 0; j < GNO_ADAPT65_SLICE_WORDS; j += 4u) {
        a0 ^= mix64(key_hi | (uint64_t)(base_key + j))      ^ vals[j];
        a1 ^= mix64(key_hi | (uint64_t)(base_key + j + 1u)) ^ vals[j + 1u];
        a2 ^= mix64(key_hi | (uint64_t)(base_key + j + 2u)) ^ vals[j + 2u];
        a3 ^= mix64(key_hi | (uint64_t)(base_key + j + 3u)) ^ vals[j + 3u];
    }
    return (a0 ^ a1) ^ (a2 ^ a3);
}

static inline uint64_t xor_chunk8_ilp4(uint64_t key_hi, uint32_t base_key, const uint64_t *vals) {
    uint64_t a0 = mix64(key_hi | (uint64_t)(base_key + 0u)) ^ vals[0];
    uint64_t a1 = mix64(key_hi | (uint64_t)(base_key + 1u)) ^ vals[1];
    uint64_t a2 = mix64(key_hi | (uint64_t)(base_key + 2u)) ^ vals[2];
    uint64_t a3 = mix64(key_hi | (uint64_t)(base_key + 3u)) ^ vals[3];
    a0 ^= mix64(key_hi | (uint64_t)(base_key + 4u)) ^ vals[4];
    a1 ^= mix64(key_hi | (uint64_t)(base_key + 5u)) ^ vals[5];
    a2 ^= mix64(key_hi | (uint64_t)(base_key + 6u)) ^ vals[6];
    a3 ^= mix64(key_hi | (uint64_t)(base_key + 7u)) ^ vals[7];
    return (a0 ^ a1) ^ (a2 ^ a3);
}

static inline uint64_t rec_page_samples_ilp4(uint32_t a, uint32_t p, const uint64_t *vals) {
    uint64_t hi = ((uint64_t)a << 32) | ((uint64_t)p << 9);
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (o0 + 113u) & 511u;
    uint32_t o2 = (o0 + 226u) & 511u;
    uint32_t o3 = (o0 + 339u) & 511u;
    uint64_t r0 = mix64(hi | o0) ^ vals[o0];
    uint64_t r1 = mix64(hi | o1) ^ vals[o1];
    uint64_t r2 = mix64(hi | o2) ^ vals[o2];
    uint64_t r3 = mix64(hi | o3) ^ vals[o3];
    return (r0 ^ r1) ^ (r2 ^ r3);
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline __m512i mix64_vec8(__m512i z) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xBF58476D1CE4E5B9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94D049BB133111EBULL);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    return _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
}

static inline uint64_t hxor_m512i(__m512i v) {
    __m256i lo = _mm512_castsi512_si256(v);
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m256i x4 = _mm256_xor_si256(lo, hi);
    __m128i x2 = _mm_xor_si128(_mm256_castsi256_si128(x4), _mm256_extracti128_si256(x4, 1));
    return (uint64_t)_mm_cvtsi128_si64(x2) ^ (uint64_t)_mm_extract_epi64(x2, 1);
}

static inline uint64_t xor_slice64_wave(uint64_t key_hi, uint32_t base_key, const uint64_t *vals) {
    const __m512i iota = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    const __m512i step8 = _mm512_set1_epi64(8);
    __m512i kvec = _mm512_add_epi64(_mm512_set1_epi64((long long)(key_hi | (uint64_t)base_key)), iota);
    __m512i acc = _mm512_setzero_si512();
    for (uint32_t j = 0; j < GNO_ADAPT65_SLICE_WORDS; j += 8u) {
        __m512i v = _mm512_loadu_si512((const void *)&vals[j]);
        acc = _mm512_xor_si512(acc, _mm512_xor_si512(mix64_vec8(kvec), v));
        kvec = _mm512_add_epi64(kvec, step8);
    }
    return hxor_m512i(acc);
}

static inline uint64_t xor_chunk8_wave(uint64_t key_hi, uint32_t base_key, const uint64_t *vals) {
    const __m512i iota = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    __m512i kvec = _mm512_add_epi64(_mm512_set1_epi64((long long)(key_hi | (uint64_t)base_key)), iota);
    __m512i v = _mm512_loadu_si512((const void *)vals);
    return hxor_m512i(_mm512_xor_si512(mix64_vec8(kvec), v));
}
#endif

#if defined(__AVX512VL__) && defined(__AVX512DQ__)
static inline __m256i mix64_vec4(__m256i z) {
    const __m256i c1 = _mm256_set1_epi64x((long long)0xBF58476D1CE4E5B9ULL);
    const __m256i c2 = _mm256_set1_epi64x((long long)0x94D049BB133111EBULL);
    z = _mm256_mullo_epi64(_mm256_xor_si256(z, _mm256_srli_epi64(z, 30)), c1);
    z = _mm256_mullo_epi64(_mm256_xor_si256(z, _mm256_srli_epi64(z, 27)), c2);
    return _mm256_xor_si256(z, _mm256_srli_epi64(z, 31));
}

static inline uint64_t rec_page_samples_wave(uint32_t a, uint32_t p, const uint64_t *vals) {
    uint64_t hi = ((uint64_t)a << 32) | ((uint64_t)p << 9);
    uint32_t o0 = (p * 37u + a * 17u) & 511u;
    uint32_t o1 = (o0 + 113u) & 511u;
    uint32_t o2 = (o0 + 226u) & 511u;
    uint32_t o3 = (o0 + 339u) & 511u;
    __m256i kvec = _mm256_set_epi64x((long long)(hi | o3), (long long)(hi | o2),
                                     (long long)(hi | o1), (long long)(hi | o0));
    __m256i vvec = _mm256_set_epi64x((long long)vals[o3], (long long)vals[o2],
                                     (long long)vals[o1], (long long)vals[o0]);
    __m256i x4 = _mm256_xor_si256(mix64_vec4(kvec), vvec);
    __m128i x2 = _mm_xor_si128(_mm256_castsi256_si128(x4), _mm256_extracti128_si256(x4, 1));
    return (uint64_t)_mm_cvtsi128_si64(x2) ^ (uint64_t)_mm_extract_epi64(x2, 1);
}
#endif

static inline uint64_t xor_slice64_dispatch(uint64_t key_hi, uint32_t base_key, const uint64_t *vals, int use_wave) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (use_wave) return xor_slice64_wave(key_hi, base_key, vals);
#else
    (void)use_wave;
#endif
    return xor_slice64_ilp4(key_hi, base_key, vals);
}

static inline uint64_t xor_chunk8_dispatch(uint64_t key_hi, uint32_t base_key, const uint64_t *vals, int use_wave) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (use_wave) return xor_chunk8_wave(key_hi, base_key, vals);
#else
    (void)use_wave;
#endif
    return xor_chunk8_ilp4(key_hi, base_key, vals);
}

static inline uint64_t rec_page_samples_dispatch(uint32_t a, uint32_t p, const uint64_t *vals, int use_wave) {
#if defined(__AVX512VL__) && defined(__AVX512DQ__)
    if (use_wave) return rec_page_samples_wave(a, p, vals);
#else
    (void)use_wave;
#endif
    return rec_page_samples_ilp4(a, p, vals);
}

static inline __attribute__((always_inline)) uint32_t hash_bucket_v65(uint32_t k, uint32_t b_mask, uint32_t hfn) {
    uint32_t x = k;
    if (__builtin_expect(hfn == 0u, 1)) {
        return ((x * 2654435761u) >> 3u) & b_mask;
    } else if (hfn == 1u) {
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = (x >> 16) ^ x;
        return x & b_mask;
    } else {
        uint32_t h = 2166136261u ^ x;
        h *= 16777619u;
        h ^= (h >> 13);
        return h & b_mask;
    }
}

static inline int should_promote_v65(uint32_t pg_dirty, uint32_t total_dirty,
                                     uint32_t active_pages, uint32_t d_min, uint32_t skew_mult) {
    if (pg_dirty < d_min) return 0;
    if (skew_mult == 0u) return 1;
    uint64_t eff_dirty = total_dirty;
    uint64_t active_floor = (uint64_t)active_pages * 4ULL;
    if (active_floor > eff_dirty) eff_dirty = active_floor;
    if (eff_dirty == 0ULL) eff_dirty = 1ULL;
    uint64_t lhs = (uint64_t)pg_dirty * (uint64_t)GNO_ADAPT65_NUM_PAGES;
    uint64_t rhs = (uint64_t)skew_mult * eff_dirty;
    return lhs >= rhs;
}

typedef struct {
    uint32_t *p0_key_op[GNO_ADAPT65_GEN1_END]; /* SoA: bit31=is_write, bits[18:0]=raw_key (4B/op) */
    uint64_t *p0_val[GNO_ADAPT65_GEN1_END];    /* SoA: value (8B/op, untouched on reads) */
    uint32_t  p0_len[GNO_ADAPT65_GEN1_END];
    uint32_t *p1_key_op[GNO_ADAPT65_NUM_ASIDS];
    uint64_t *p1_val[GNO_ADAPT65_NUM_ASIDS];
    uint32_t  p1_len[GNO_ADAPT65_NUM_ASIDS];
    uint64_t *root_pages_flat;               /* Single contiguous 4 MiB flat array (zero pointer chase) */
    uint64_t *root_pages[GNO_ADAPT65_NUM_PAGES]; /* Aliases into root_pages_flat for POSIX baseline */
    uint8_t   page_perms[GNO_ADAPT65_NUM_PAGES];
    uint32_t  n_ops;
    uint32_t  regime;
    uint32_t  seed;
} V65Workload;

static void build_workload_v65(V65Workload *w, uint32_t n_ops, uint32_t regime, uint32_t seed) {
    memset(w, 0, sizeof(*w));
    if (n_ops < 960u) n_ops = 960u;
    n_ops = (n_ops / 960u) * 960u;
    w->n_ops = n_ops;
    w->regime = regime;
    w->seed = seed;

    void *rflat = NULL;
    size_t rbytes = (size_t)GNO_ADAPT65_TOTAL_WORDS * sizeof(uint64_t);
    if (posix_memalign(&rflat, 4096u, rbytes) != 0 || rflat == NULL) abort();
    w->root_pages_flat = (uint64_t *)rflat;

    uint64_t rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)regime << 32) ^ 0xA5A5A5A5ULL;
    for (uint32_t p = 0; p < GNO_ADAPT65_NUM_PAGES; p++) {
        uint64_t *rp = &w->root_pages_flat[(size_t)p << 9];
        w->root_pages[p] = rp;
        uint8_t perm = (uint8_t)(GNO_ADAPT65_PERM_PRESENT | GNO_ADAPT65_PERM_R | GNO_ADAPT65_PERM_W);
        if ((p & 31u) == 31u) perm = (uint8_t)(GNO_ADAPT65_PERM_PRESENT | GNO_ADAPT65_PERM_R);
        w->page_perms[p] = perm;
        for (uint32_t j = 0; j < GNO_ADAPT65_WORDS_PER_PAGE; j++) {
            rp[j] = mix64((((uint64_t)p << 16) | j) ^ (uint64_t)seed);
        }
    }

    uint32_t p0_total = n_ops / 3u;
    uint32_t p1_total = n_ops - p0_total;
    uint32_t p0_per = p0_total / 5u;
    uint32_t p1_per = p1_total / 15u;

    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) {
        w->p0_len[a] = p0_per;
        w->p0_key_op[a] = (uint32_t *)malloc(p0_per * sizeof(uint32_t));
        w->p0_val[a]    = (uint64_t *)malloc(p0_per * sizeof(uint64_t));
        for (uint32_t i = 0; i < p0_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_ADAPT65_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_ADAPT65_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 16u) % (GNO_ADAPT65_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 12u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 512u : 24u;
                uint32_t base_pg = (a * 37u) % (GNO_ADAPT65_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_ADAPT65_WORDS_PER_PAGE : 96u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? GNO_ADAPT65_OP_WRITE_BIT : 0u;
            w->p0_key_op[a][i] = is_write | ((pg << 9) | off);
            w->p0_val[a][i]    = mix64(r ^ ((uint64_t)a << 40) ^ i);
        }
    }

    for (uint32_t a = 1; a < GNO_ADAPT65_NUM_ASIDS; a++) {
        w->p1_len[a] = p1_per;
        w->p1_key_op[a] = (uint32_t *)malloc(p1_per * sizeof(uint32_t));
        w->p1_val[a]    = (uint64_t *)malloc(p1_per * sizeof(uint64_t));
        for (uint32_t i = 0; i < p1_per; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t pg, off;
            if (regime == 1u) {
                pg = (uint32_t)(r % GNO_ADAPT65_NUM_PAGES);
                off = (uint32_t)((r >> 16) % GNO_ADAPT65_WORDS_PER_PAGE);
            } else if (regime == 2u) {
                uint32_t base_pg = (a * 19u) % (GNO_ADAPT65_NUM_PAGES - 32u);
                pg = base_pg + (uint32_t)(r % 8u);
                off = (uint32_t)((r >> 16) % 64u);
            } else {
                uint32_t span = (a & 1u) ? 400u : 16u;
                uint32_t base_pg = (a * 29u) % (GNO_ADAPT65_NUM_PAGES - span);
                pg = base_pg + (uint32_t)(r % span);
                off = (uint32_t)((r >> 16) % ((a & 1u) ? GNO_ADAPT65_WORDS_PER_PAGE : 80u));
            }
            uint32_t is_write = ((r >> 32) % 100u) < 55u ? GNO_ADAPT65_OP_WRITE_BIT : 0u;
            w->p1_key_op[a][i] = is_write | ((pg << 9) | off);
            w->p1_val[a][i]    = mix64(r ^ ((uint64_t)a << 40) ^ (i + 0x10000u));
        }
    }
}

static void free_workload_v65(V65Workload *w) {
    free(w->root_pages_flat);
    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) { free(w->p0_key_op[a]); free(w->p0_val[a]); }
    for (uint32_t a = 1; a < GNO_ADAPT65_NUM_ASIDS; a++) { free(w->p1_key_op[a]); free(w->p1_val[a]); }
}

static inline uint32_t derive_ipc_base_key65(const uint32_t *tx_key_op, uint32_t tx_len, uint32_t msg_k) {
    uint32_t rk = tx_key_op[(msg_k * 13u) % tx_len] & GNO_ADAPT65_KEY_MASK;
    uint32_t pg = rk >> 9;
    uint32_t off = (rk & 511u) & ~(GNO_ADAPT65_SLICE_WORDS - 1u);
    return (pg << 9) | off;
}

typedef struct {
    GnoAdapt65IpcDesc desc;
    uint64_t        payload[GNO_ADAPT65_SLICE_WORDS];
} PosixMsg65;

static void run_posix_v65(const V65Workload *w, GnoAdapt65BenchResult *res) {
    double t0 = now_us();
    double t_ipc = 0.0, t_ckpt = 0.0, t_rec = 0.0;

    uint64_t *asid_pages[GNO_ADAPT65_NUM_ASIDS][GNO_ADAPT65_NUM_PAGES];
    uint64_t *gen1_fork_pages[GNO_ADAPT65_GEN1_END][GNO_ADAPT65_NUM_PAGES];
    uint8_t   asid_owned[GNO_ADAPT65_NUM_ASIDS][GNO_ADAPT65_NUM_PAGES];
    uint8_t   asid_dirty_pg[GNO_ADAPT65_NUM_ASIDS][GNO_ADAPT65_NUM_PAGES];
    uint64_t **alloc_pages = (uint64_t **)malloc((GNO_ADAPT65_NUM_ASIDS * GNO_ADAPT65_NUM_PAGES * 2u) * sizeof(uint64_t *));
    uint32_t   alloc_cnt = 0;
    memset(asid_pages, 0, sizeof(asid_pages));
    memset(gen1_fork_pages, 0, sizeof(gen1_fork_pages));
    memset(asid_owned, 0, sizeof(asid_owned));
    memset(asid_dirty_pg, 0, sizeof(asid_dirty_pg));

    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) {
        for (uint32_t p = 0; p < GNO_ADAPT65_NUM_PAGES; p++) asid_pages[a][p] = &w->root_pages_flat[(size_t)p << 9];
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_ADAPT65_TX_BATCH - 1u) / GNO_ADAPT65_TX_BATCH;
    uint32_t max_msgs_per_child = max_tx_p0 * 2u + 8u;
    PosixMsg65 *pipe_buf[GNO_ADAPT65_NUM_ASIDS];
    uint32_t    pipe_cnt[GNO_ADAPT65_NUM_ASIDS];
    memset(pipe_buf, 0, sizeof(pipe_buf));
    memset(pipe_cnt, 0, sizeof(pipe_cnt));
    for (uint32_t c = GNO_ADAPT65_GEN1_END; c < GNO_ADAPT65_NUM_ASIDS; c++) {
        pipe_buf[c] = (PosixMsg65 *)malloc(max_msgs_per_child * sizeof(PosixMsg65));
    }

    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    GnoAdapt65CapEntry *caps[GNO_ADAPT65_GEN1_END];
    uint32_t          cap_cnt[GNO_ADAPT65_GEN1_END];
    memset(caps, 0, sizeof(caps));
    memset(cap_cnt, 0, sizeof(cap_cnt));
    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) {
        caps[a] = (GnoAdapt65CapEntry *)malloc(max_caps * sizeof(GnoAdapt65CapEntry));
    }

    uint64_t read_xor = 0, ipc_xor = 0, fault_cnt = 0, cap_fault_cnt = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, ipc_copied = 0;

    typedef struct { uint32_t pg; uint32_t off; uint64_t old_v; } UndoRec;
    UndoRec undo[GNO_ADAPT65_TX_BATCH];

    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) {
        uint32_t n = w->p0_len[a];
        uint32_t c0 = 6u + 2u * (a - 1u);
        uint32_t c1 = c0 + 1u;
        uint32_t msg_seq = 0;
        for (uint32_t base = 0, tx = 0; base < n; base += GNO_ADAPT65_TX_BATCH, tx++) {
            uint32_t end = base + GNO_ADAPT65_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                uint32_t kop = w->p0_key_op[a][i];
                uint32_t rk = kop & GNO_ADAPT65_KEY_MASK;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                if (kop & GNO_ADAPT65_OP_WRITE_BIT) {
                    if (!(w->page_perms[pg] & GNO_ADAPT65_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_ADAPT65_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_ADAPT65_PAGE_BYTES);
                            asid_pages[a][pg] = np;
                            asid_owned[a][pg] = 1u;
                        }
                        undo[ulen].pg = pg; undo[ulen].off = off; undo[ulen].old_v = asid_pages[a][pg][off];
                        ulen++;
                        asid_pages[a][pg][off] = w->p0_val[a][i];
                        asid_dirty_pg[a][pg] = 1u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | rk) ^ asid_pages[a][pg][off];
                }
            }
            if ((tx % 10u) == 3u) {
                for (int u = (int)ulen - 1; u >= 0; u--) asid_pages[a][undo[u].pg][undo[u].off] = undo[u].old_v;
                abort_w += ulen; ipc_abort += 4u;
            } else {
                comm_w += ulen;
                double ti0 = now_us();
                for (uint32_t m = 0; m < 4u; m++) {
                    uint32_t dst = (m & 1u) ? c1 : c0;
                    uint32_t bk = derive_ipc_base_key65(&w->p0_key_op[a][base], end - base, m);
                    uint32_t cid = cap_cnt[a]++;
                    uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_ADAPT65_CAP_CONSUME : (GNO_ADAPT65_CAP_R | GNO_ADAPT65_CAP_CONSUME);
                    uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                    caps[a][cid].owner_asid = a; caps[a][cid].base_key = bk;
                    caps[a][cid].slice_words = GNO_ADAPT65_SLICE_WORDS; caps[a][cid].perms = perms;
                    caps[a][cid].gen_tag = gtag; caps[a][cid].revoked = 0u;

                    PosixMsg65 *pm = &pipe_buf[dst][pipe_cnt[dst]++];
                    pm->desc.cap_id = cid; pm->desc.sender_asid = a; pm->desc.base_key = bk;
                    pm->desc.slice_words = GNO_ADAPT65_SLICE_WORDS; pm->desc.gen_tag = gtag;

                    if ((msg_seq % 16u) == 5u) { caps[a][cid].revoked = 1u; caps[a][cid].gen_tag++; }
                    ipc_comm++; msg_seq++;
                }
                t_ipc += (now_us() - ti0);
            }
        }
        {
            double ti0 = now_us();
            for (uint32_t ci = 0; ci < 2u; ci++) {
                uint32_t dst = (ci == 0u) ? c0 : c1;
                for (uint32_t m = 0; m < pipe_cnt[dst]; m++) {
                    PosixMsg65 *pm = &pipe_buf[dst][m];
                    uint32_t pg = pm->desc.base_key >> 9;
                    uint32_t off = pm->desc.base_key & 511u;
                    memcpy(pm->payload, &asid_pages[a][pg][off], GNO_ADAPT65_SLICE_WORDS * sizeof(uint64_t));
                    ipc_copied += GNO_ADAPT65_SLICE_WORDS * sizeof(uint64_t);
                }
            }
            t_ipc += (now_us() - ti0);
        }
        for (uint32_t p = 0; p < GNO_ADAPT65_NUM_PAGES; p++) {
            gen1_fork_pages[a][p] = asid_pages[a][p];
            asid_pages[c0][p] = asid_pages[a][p];
            asid_pages[c1][p] = asid_pages[a][p];
            asid_owned[a][p] = 0u; asid_dirty_pg[a][p] = 0u;
        }
    }

    uint64_t *ckpt_img[GNO_ADAPT65_NUM_ASIDS][GNO_ADAPT65_NUM_PAGES];
    memset(ckpt_img, 0, sizeof(ckpt_img));
    uint64_t retained_b = 0, written_b = 0;

    for (uint32_t a = 1; a < GNO_ADAPT65_NUM_ASIDS; a++) {
        if (a >= GNO_ADAPT65_GEN1_END) {
            double ti0 = now_us();
            uint64_t user_rx_buf[GNO_ADAPT65_SLICE_WORDS];
            for (uint32_t m = 0; m < pipe_cnt[a]; m++) {
                const PosixMsg65 *pm = &pipe_buf[a][m];
                const GnoAdapt65CapEntry *ce = &caps[pm->desc.sender_asid][pm->desc.cap_id];
                memcpy(user_rx_buf, pm->payload, GNO_ADAPT65_SLICE_WORDS * sizeof(uint64_t));
                ipc_copied += GNO_ADAPT65_SLICE_WORDS * sizeof(uint64_t);
                if (ce->revoked || ce->gen_tag != pm->desc.gen_tag || !(ce->perms & GNO_ADAPT65_CAP_R)) {
                    cap_fault_cnt++;
                } else {
                    uint64_t acc = 0;
                    for (uint32_t j = 0; j < GNO_ADAPT65_SLICE_WORDS; j++) {
                        acc ^= mix64(((uint64_t)a << 48) | ((uint64_t)pm->desc.cap_id << 32) | (uint64_t)(pm->desc.base_key + j)) ^ user_rx_buf[j];
                    }
                    ipc_xor ^= acc;
                }
            }
            t_ipc += (now_us() - ti0);
        }

        uint32_t n = w->p1_len[a];
        uint32_t epoch_len = n / GNO_ADAPT65_NUM_CKPTS;
        if (epoch_len < GNO_ADAPT65_TX_BATCH) epoch_len = GNO_ADAPT65_TX_BATCH;
        uint32_t next_ckpt = epoch_len;
        uint32_t ckpts_done = 0;

        for (uint32_t base = 0, tx = 0; base < n; base += GNO_ADAPT65_TX_BATCH, tx++) {
            uint32_t end = base + GNO_ADAPT65_TX_BATCH;
            if (end > n) end = n;
            uint32_t ulen = 0;
            for (uint32_t i = base; i < end; i++) {
                uint32_t kop = w->p1_key_op[a][i];
                uint32_t rk = kop & GNO_ADAPT65_KEY_MASK;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                if (kop & GNO_ADAPT65_OP_WRITE_BIT) {
                    if (!(w->page_perms[pg] & GNO_ADAPT65_PERM_W)) {
                        fault_cnt++;
                    } else {
                        if (!asid_owned[a][pg]) {
                            uint64_t *np = (uint64_t *)malloc(GNO_ADAPT65_PAGE_BYTES);
                            alloc_pages[alloc_cnt++] = np;
                            memcpy(np, asid_pages[a][pg], GNO_ADAPT65_PAGE_BYTES);
                            asid_pages[a][pg] = np;
                            asid_owned[a][pg] = 1u;
                        }
                        undo[ulen].pg = pg; undo[ulen].off = off; undo[ulen].old_v = asid_pages[a][pg][off];
                        ulen++;
                        asid_pages[a][pg][off] = w->p1_val[a][i];
                        asid_dirty_pg[a][pg] = 1u;
                    }
                } else {
                    read_xor ^= mix64(((uint64_t)a << 32) | rk) ^ asid_pages[a][pg][off];
                }
            }
            if ((tx % 10u) == 3u) {
                for (int u = (int)ulen - 1; u >= 0; u--) asid_pages[a][undo[u].pg][undo[u].off] = undo[u].old_v;
                abort_w += ulen;
            } else {
                comm_w += ulen;
            }
            if (ckpts_done < GNO_ADAPT65_NUM_CKPTS && (end >= next_ckpt || end == n)) {
                double tc0 = now_us();
                for (uint32_t p = 0; p < GNO_ADAPT65_NUM_PAGES; p++) {
                    if (asid_dirty_pg[a][p] || (a >= GNO_ADAPT65_GEN1_END && asid_owned[a][p])) {
                        if (!ckpt_img[a][p]) ckpt_img[a][p] = (uint64_t *)malloc(GNO_ADAPT65_PAGE_BYTES);
                        memcpy(ckpt_img[a][p], asid_pages[a][p], GNO_ADAPT65_PAGE_BYTES);
                        written_b += GNO_ADAPT65_PAGE_BYTES;
                    }
                }
                t_ckpt += (now_us() - tc0);
                ckpts_done++; next_ckpt += epoch_len;
            }
        }
    }

    double tr0 = now_us();
    uint64_t rec_xor = 0;
    for (uint32_t a = 1; a < GNO_ADAPT65_NUM_ASIDS; a++) {
        uint32_t parent = (a >= GNO_ADAPT65_GEN1_END) ? (1u + (a - GNO_ADAPT65_GEN1_END) / 2u) : a;
        for (uint32_t p = 0; p < GNO_ADAPT65_NUM_PAGES; p++) {
            if (ckpt_img[a][p]) retained_b += GNO_ADAPT65_PAGE_BYTES;
            const uint64_t *src = ckpt_img[a][p] ? ckpt_img[a][p] : gen1_fork_pages[parent][p];
            rec_xor ^= rec_page_samples_ilp4(a, p, src);
        }
    }
    t_rec = now_us() - tr0;

    for (uint32_t i = 0; i < alloc_cnt; i++) free(alloc_pages[i]);
    free(alloc_pages);
    for (uint32_t a = 1; a < GNO_ADAPT65_NUM_ASIDS; a++) {
        for (uint32_t p = 0; p < GNO_ADAPT65_NUM_PAGES; p++) if (ckpt_img[a][p]) free(ckpt_img[a][p]);
    }
    for (uint32_t c = GNO_ADAPT65_GEN1_END; c < GNO_ADAPT65_NUM_ASIDS; c++) free(pipe_buf[c]);
    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) free(caps[a]);

    double elapsed = now_us() - t0;
    double exec_only = elapsed - t_rec - t_ipc - t_ckpt;
    if (exec_only < 0.0) exec_only = 0.0;
    memset(res, 0, sizeof(*res));
    res->mode = GNO_ADAPT65_MODE_POSIX;
    res->workers_used = 1u;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->elapsed_us = elapsed;
    res->exec_us = exec_only;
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

/* Exact 128B (2 cache lines, idx << 7, zero imul) */
typedef struct __attribute__((aligned(64))) {
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
} DenseBm65;

typedef struct {
    uint16_t dirty_cnt;
    uint16_t epoch_cnt;
    uint16_t dense_idx_p1;
    uint16_t _pad;
} ExecMeta65;

#define PACKED65_BITS         15u
#define PACKED65_CAP          (1u << PACKED65_BITS)
#define PACKED65_NUM_BUCKETS  (PACKED65_CAP >> 3u)
#define PACKED65_BM_WORDS     (PACKED65_CAP >> 6u)

/* 32B aligned: 2 KeyBucket8_65 per 64B x86 CL; 1 exact 32B GPU L2 sector */
typedef struct __attribute__((aligned(32))) {
    uint32_t key_gen[8];
} KeyBucket8_65;

/* 64B aligned: 1 ValBucket8_65 per 64B x86 CL; untouched on probe misses */
typedef struct __attribute__((aligned(64))) {
    uint64_t val[8];
} ValBucket8_65;

typedef struct {
    KeyBucket8_65 *key_buckets;
    ValBucket8_65 *val_buckets;
    uint64_t      *dense_vals;  /* 4096B-aligned [MAX_DENSE * 512], idx << 9, zero imul */
    DenseBm65     *dense_bms;   /* 64B-aligned [MAX_DENSE], exact 128B each, zero imul */
    uint64_t      *dense_val_ptr[GNO_ADAPT65_NUM_PAGES]; /* Direct pointer table, guarded by dense_cnt */
    uint32_t       gen_hi;
    uint32_t       gen;
    uint32_t       bucket_mask;
    uint32_t       hfn;
    uint32_t       use_quad;
    uint32_t       dense_cnt;
    uint32_t       count;
    uint32_t       epoch_cnt;
    uint32_t      *dirty_slots;
    uint32_t      *epoch_slots;
    uint32_t       total_dirty_est;
    uint32_t       promote_thresh;
    uint32_t       skew_mult;
    uint32_t       touched_cnt;
    uint64_t       page_dirty_bm[GNO_ADAPT65_NUM_PAGES / 64u];
    uint64_t       dense_bm[GNO_ADAPT65_NUM_PAGES / 64u];

    uint64_t       pages_promoted;
    uint64_t       sparse_resets;
    uint64_t       gen_wraps;
    uint64_t       bucket_overflows;
    uint32_t       max_pg_dirty;
    uint32_t       max_epoch_pg_dirty;
    uint32_t       active_pages;
    uint64_t       sector_bm[GNO_ADAPT65_NUM_PAGES];
    uint64_t       union_sector_bm[GNO_ADAPT65_NUM_PAGES] __attribute__((aligned(64)));
    uint64_t       union_fast_hits;
    ExecMeta65     emeta[GNO_ADAPT65_NUM_PAGES];
    uint16_t       touched_pages[GNO_ADAPT65_NUM_PAGES];
    uint16_t       dense_list[GNO_ADAPT65_MAX_DENSE_POOL];
    uint64_t       epoch_bm[PACKED65_BM_WORDS] __attribute__((aligned(64))); /* 4 KiB L1D-resident */
} PackedArena65;

static void pa65_init(PackedArena65 *a) {
    memset(a, 0, sizeof(*a));
    void *mem_k = NULL, *mem_v = NULL;
    size_t kbytes = (size_t)PACKED65_NUM_BUCKETS * sizeof(KeyBucket8_65);
    size_t vbytes = (size_t)PACKED65_NUM_BUCKETS * sizeof(ValBucket8_65);
    if (posix_memalign(&mem_k, 64u, kbytes) != 0 || mem_k == NULL) abort();
    if (posix_memalign(&mem_v, 64u, vbytes) != 0 || mem_v == NULL) abort();
    memset(mem_k, 0, kbytes);
    memset(mem_v, 0, vbytes);
    a->key_buckets = (KeyBucket8_65 *)mem_k;
    a->val_buckets = (ValBucket8_65 *)mem_v;
    a->dirty_slots = (uint32_t *)malloc(PACKED65_CAP * sizeof(uint32_t));
    a->epoch_slots = (uint32_t *)malloc(PACKED65_CAP * sizeof(uint32_t));
    void *mem_dv = NULL, *mem_db = NULL;
    size_t dvbytes = (size_t)GNO_ADAPT65_MAX_DENSE_POOL * GNO_ADAPT65_WORDS_PER_PAGE * sizeof(uint64_t);
    size_t dbbytes = (size_t)GNO_ADAPT65_MAX_DENSE_POOL * sizeof(DenseBm65);
    if (posix_memalign(&mem_dv, 4096u, dvbytes) != 0 || mem_dv == NULL) abort();
    if (posix_memalign(&mem_db, 64u, dbbytes) != 0 || mem_db == NULL) abort();
    memset(mem_dv, 0, dvbytes);
    memset(mem_db, 0, dbbytes);
    a->dense_vals = (uint64_t *)mem_dv;
    a->dense_bms  = (DenseBm65 *)mem_db;
    a->gen = 1u;
    a->gen_hi = 1u << GNO_ADAPT65_KEY_BITS;
}

static void pa65_free(PackedArena65 *a) {
    free(a->key_buckets);
    free(a->val_buckets);
    free(a->dirty_slots);
    free(a->epoch_slots);
    free(a->dense_vals);
    free(a->dense_bms);
    memset(a, 0, sizeof(*a));
}

static inline void pa65_clear_epoch_bm(PackedArena65 *a) {
    if (a->epoch_cnt == 0u) return;
    if (a->epoch_cnt < 512u) {
        for (uint32_t i = 0; i < a->epoch_cnt; i++) {
            uint32_t s = a->epoch_slots[i];
            a->epoch_bm[s >> 6u] &= ~(1ULL << (s & 63u));
        }
    } else {
        memset(a->epoch_bm, 0, sizeof(a->epoch_bm));
    }
    a->epoch_cnt = 0u;
}

static inline void pa65_reset(PackedArena65 *a, uint32_t hfn, uint32_t expected_recs,
                              uint32_t promote_thresh, uint32_t skew_mult,
                              uint32_t load_factor_pct, uint32_t use_quad) {
    a->gen++;
    if (a->gen > GNO_ADAPT65_GEN_MAX) {
        memset(a->key_buckets, 0, (size_t)PACKED65_NUM_BUCKETS * sizeof(KeyBucket8_65));
        a->gen = 1u;
        a->gen_wraps++;
    }
    a->gen_hi = a->gen << GNO_ADAPT65_KEY_BITS;
    pa65_clear_epoch_bm(a);

    a->hfn = hfn;
    a->use_quad = use_quad;
    a->promote_thresh = promote_thresh;
    a->skew_mult = skew_mult;
    a->count = 0;
    a->total_dirty_est = 0;
    a->pages_promoted = 0;
    a->max_pg_dirty = 0;
    a->max_epoch_pg_dirty = 0;
    a->active_pages = 0;

    double lf = (load_factor_pct >= 25u && load_factor_pct <= 85u) ? ((double)load_factor_pct / 100.0) : 0.75;
    uint32_t need = (uint32_t)((double)(expected_recs + 32u) / lf) + 64u;
    uint32_t cap = 256u;
    while (cap < need && cap < PACKED65_CAP) cap <<= 1;
    a->bucket_mask = (cap >> 3u) - 1u;

    memset(a->page_dirty_bm, 0, sizeof(a->page_dirty_bm));
    memset(a->dense_bm, 0, sizeof(a->dense_bm));

    if (a->touched_cnt < 128u) {
        for (uint32_t i = 0; i < a->touched_cnt; i++) {
            uint32_t pg = a->touched_pages[i];
            a->sector_bm[pg] = 0ULL;
            a->emeta[pg].dirty_cnt = 0u;
            a->emeta[pg].epoch_cnt = 0u;
            a->emeta[pg].dense_idx_p1 = 0u;
        }
        for (uint32_t i = 0; i < a->dense_cnt; i++) {
            uint32_t dpg = a->dense_list[i];
            a->emeta[dpg].dense_idx_p1 = 0u;
            a->dense_val_ptr[dpg] = NULL;
        }
        a->sparse_resets++;
    } else {
        for (uint32_t i = 0; i < a->dense_cnt; i++) {
            a->dense_val_ptr[a->dense_list[i]] = NULL;
        }
        memset(a->sector_bm, 0, sizeof(a->sector_bm));
        memset(a->emeta, 0, sizeof(a->emeta));
    }
    a->dense_cnt = 0;
    a->touched_cnt = 0u;
}

static inline void pa65_init_union_bm(PackedArena65 *a, const PackedArena65 *parent_pa) {
    a->union_fast_hits = 0ULL;
    if (parent_pa) {
        memcpy(a->union_sector_bm, parent_pa->sector_bm, sizeof(a->union_sector_bm));
        for (uint32_t i = 0; i < parent_pa->dense_cnt; i++) {
            a->union_sector_bm[parent_pa->dense_list[i]] = ~0ULL;
        }
    } else {
        memset(a->union_sector_bm, 0, sizeof(a->union_sector_bm));
    }
}

static inline __attribute__((always_inline)) int pa65_sparse_probe_impl(
    const PackedArena65 *a, uint32_t rk, uint64_t *out_val, const int is_quad
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v65(rk, b_mask, a->hfn);
    uint32_t step = 1u;
    const KeyBucket8_65 *kbs = a->key_buckets;
    const ValBucket8_65 *vbs = a->val_buckets;
#if defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_ADAPT65_KEY_MASK));
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        const KeyBucket8_65 *kb = &kbs[b_idx];
        __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
        int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            *out_val = vbs[b_idx].val[(uint32_t)__builtin_ctz((unsigned)hit)];
            return 1;
        }
        int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xFF, 1)) return 0;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#elif defined(__SSE2__)
    const __m128i v_target = _mm_set1_epi32((int)target);
    const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_ADAPT65_KEY_MASK));
    const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
    while (1) {
        const KeyBucket8_65 *kb = &kbs[b_idx];
        __m128i v_lo = _mm_load_si128((const __m128i *)&kb->key_gen[0]);
        __m128i v_hi = _mm_load_si128((const __m128i *)&kb->key_gen[4]);
        int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_lo, v_target))) |
                 (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_hi, v_target))) << 4);
        if (hit) {
            *out_val = vbs[b_idx].val[(uint32_t)__builtin_ctz((unsigned)hit)];
            return 1;
        }
        int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_lo, v_gmask), v_ghi))) |
                  (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_hi, v_gmask), v_ghi))) << 4);
        if (__builtin_expect(live != 0xFF, 1)) return 0;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        const KeyBucket8_65 *kb = &kbs[b_idx];
        for (uint32_t lane = 0; lane < 8u; lane++) {
            uint32_t kg = kb->key_gen[lane];
            if (kg == target) { *out_val = vbs[b_idx].val[lane]; return 1; }
            if ((kg & ~GNO_ADAPT65_KEY_MASK) != g_hi) return 0;
        }
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) int pa65_filter_hit_impl(
    const PackedArena65 *a, uint32_t pg, uint32_t off, uint32_t pword, uint64_t pbit,
    uint32_t filter_gran, const int is_sec64
) {
    if (is_sec64) {
        return (a->sector_bm[pg] & (1ULL << (off >> 3))) != 0ULL;
    }
    if (filter_gran == GNO_ADAPT65_FILTER_LINE128) {
        return (a->sector_bm[pg] & (1ULL << (off >> 4))) != 0ULL;
    }
    return (a->page_dirty_bm[pword] & pbit) != 0ULL;
}

static inline __attribute__((always_inline)) uint64_t pa65_read_with_parent_impl(
    const V65Workload *w, const PackedArena65 *pa, const PackedArena65 *parent_pa,
    uint32_t rk, uint32_t filter_gran, const int is_quad, const int parent_quad, const int is_sec64
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    uint64_t pbit = 1ULL << (pg & 63u);
    uint32_t pword = pg >> 6;
    if (pa) {
        if (pa->dense_cnt != 0u) {
            uint64_t *dv = pa->dense_val_ptr[pg];
            if (dv != NULL) return dv[off];
        }
        if (pa65_filter_hit_impl(pa, pg, off, pword, pbit, filter_gran, is_sec64)) {
            uint64_t v = 0;
            if (pa65_sparse_probe_impl(pa, rk, &v, is_quad)) return v;
        }
    }
    if (parent_pa) {
        if (parent_pa->dense_cnt != 0u) {
            uint64_t *dv = parent_pa->dense_val_ptr[pg];
            if (dv != NULL) return dv[off];
        }
        if (pa65_filter_hit_impl(parent_pa, pg, off, pword, pbit, filter_gran, is_sec64)) {
            uint64_t v = 0;
            if (pa65_sparse_probe_impl(parent_pa, rk, &v, parent_quad)) return v;
        }
    }
    return w->root_pages_flat[rk];
}

static inline __attribute__((always_inline)) uint64_t pa65_read_union_s64(
    const V65Workload *w, const PackedArena65 *pa, const PackedArena65 *parent_pa,
    uint32_t rk, const int is_quad, const int parent_quad, uint64_t *local_hits
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    uint64_t sbit = 1ULL << (off >> 3);
    /* Single 8 KiB L1d-resident bitmap test covering pa (dense|sparse) AND parent_pa (dense|sparse) */
    if (__builtin_expect((pa->union_sector_bm[pg] & sbit) == 0ULL, 1)) {
        (*local_hits)++;
        return w->root_pages_flat[rk];
    }
    if (pa->dense_cnt != 0u) {
        uint64_t *dv = pa->dense_val_ptr[pg];
        if (dv != NULL) return dv[off];
    }
    if (pa->sector_bm[pg] & sbit) {
        uint64_t v = 0;
        if (pa65_sparse_probe_impl(pa, rk, &v, is_quad)) return v;
    }
    if (parent_pa) {
        if (parent_pa->dense_cnt != 0u) {
            uint64_t *dv = parent_pa->dense_val_ptr[pg];
            if (dv != NULL) return dv[off];
        }
        if (parent_pa->sector_bm[pg] & sbit) {
            uint64_t v = 0;
            if (pa65_sparse_probe_impl(parent_pa, rk, &v, parent_quad)) return v;
        }
    }
    return w->root_pages_flat[rk];
}

static void pa65_copy_parent_page(uint64_t *dst_vals, uint32_t pg, const V65Workload *w,
                                  const PackedArena65 *parent_pa) {
    if (parent_pa) {
        uint64_t *pdv = (parent_pa->dense_cnt != 0u) ? parent_pa->dense_val_ptr[pg] : NULL;
        if (pdv != NULL) {
            memcpy(dst_vals, pdv, GNO_ADAPT65_PAGE_BYTES);
        } else {
            memcpy(dst_vals, &w->root_pages_flat[(size_t)pg << 9], GNO_ADAPT65_PAGE_BYTES);
            if (parent_pa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u))) {
                for (uint32_t i = 0; i < parent_pa->count; i++) {
                    uint32_t s = parent_pa->dirty_slots[i];
                    uint32_t bi = s >> 3u;
                    uint32_t lane = s & 7u;
                    uint32_t rk = parent_pa->key_buckets[bi].key_gen[lane] & GNO_ADAPT65_KEY_MASK;
                    if ((rk >> 9) == pg) dst_vals[rk & 511u] = parent_pa->val_buckets[bi].val[lane];
                }
            }
        }
    } else {
        memcpy(dst_vals, &w->root_pages_flat[(size_t)pg << 9], GNO_ADAPT65_PAGE_BYTES);
    }
}

static void pa65_promote_page(PackedArena65 *a, uint32_t pg, const V65Workload *w,
                              const PackedArena65 *parent_pa) {
    if (a->dense_cnt >= GNO_ADAPT65_MAX_DENSE_POOL) return;
    uint32_t idx = a->dense_cnt;
    uint64_t *dvals = &a->dense_vals[(size_t)idx << 9];
    DenseBm65 *dbm = &a->dense_bms[idx];
    memset(dbm, 0, sizeof(*dbm));
    uint16_t dcnt = 0u, ecnt = 0u;

    pa65_copy_parent_page(dvals, pg, w, parent_pa);

    for (uint32_t i = 0; i < a->count; i++) {
        uint32_t s = a->dirty_slots[i];
        uint32_t bi = s >> 3u;
        uint32_t lane = s & 7u;
        uint32_t rk = a->key_buckets[bi].key_gen[lane] & GNO_ADAPT65_KEY_MASK;
        if ((rk >> 9) == pg) {
            uint32_t off = rk & 511u;
            dvals[off] = a->val_buckets[bi].val[lane];
            uint64_t bit = 1ULL << (off & 63u);
            if (!(dbm->dirty_bm[off >> 6] & bit)) { dbm->dirty_bm[off >> 6] |= bit; dcnt++; }
            if ((a->epoch_bm[s >> 6u] & (1ULL << (s & 63u))) && !(dbm->epoch_bm[off >> 6] & bit)) {
                dbm->epoch_bm[off >> 6] |= bit; ecnt++;
            }
        }
    }
    a->emeta[pg].dirty_cnt = dcnt;
    a->emeta[pg].epoch_cnt = ecnt;
    a->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
    a->dense_val_ptr[pg] = dvals;
    a->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
    a->union_sector_bm[pg] = ~0ULL;
    a->dense_list[a->dense_cnt++] = (uint16_t)pg;
    a->pages_promoted++;
}

static inline __attribute__((always_inline)) uint32_t pa65_exec_put_impl(
    PackedArena65 *a, uint32_t rk, uint64_t val, const V65Workload *w,
    const PackedArena65 *parent_pa, uint32_t filter_gran,
    int *existed, uint64_t *old_val, const int is_quad, const int is_sec64
) {
    uint32_t pg = rk >> 9;
    uint32_t off = rk & 511u;
    ExecMeta65 *em = &a->emeta[pg];
    if (a->dense_cnt != 0u) {
        uint64_t *dv = a->dense_val_ptr[pg];
        if (dv != NULL) {
            *existed = 1;
            *old_val = dv[off];
            dv[off] = val;
            uint32_t idx = em->dense_idx_p1 - 1u;
            uint32_t w64 = off >> 6;
            uint64_t bit = 1ULL << (off & 63u);
            DenseBm65 *dbm = &a->dense_bms[idx];
            /* Exact invariant: epoch_bm ⊆ dirty_bm -> skip both updates on repeated hot overwrites */
            if (__builtin_expect((dbm->epoch_bm[w64] & bit) == 0ULL, 0)) {
                dbm->epoch_bm[w64] |= bit;
                uint32_t ec = ++em->epoch_cnt;
                if (ec > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = ec;
                if (!(dbm->dirty_bm[w64] & bit)) {
                    dbm->dirty_bm[w64] |= bit;
                    uint32_t dc = ++em->dirty_cnt;
                    a->total_dirty_est++;
                    if (dc > a->max_pg_dirty) a->max_pg_dirty = dc;
                }
            }
            return UINT32_MAX;
        }
    }

    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v65(rk, b_mask, a->hfn);
    uint32_t step = 1u;
    KeyBucket8_65 *kbs = a->key_buckets;
    ValBucket8_65 *vbs = a->val_buckets;
#if defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_ADAPT65_KEY_MASK));
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        KeyBucket8_65 *kb = &kbs[b_idx];
        __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
        int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
            uint32_t slot = (b_idx << 3u) | lane;
            *existed = 1;
            *old_val = vbs[b_idx].val[lane];
            vbs[b_idx].val[lane] = val;
            uint64_t ebit = 1ULL << (slot & 63u);
            if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                a->epoch_bm[slot >> 6u] |= ebit;
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++em->epoch_cnt;
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            }
            return slot;
        }
        int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xFF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
            uint32_t slot = (b_idx << 3u) | lane;
            kb->key_gen[lane] = target;
            vbs[b_idx].val[lane] = val;
            a->dirty_slots[a->count++] = slot;
            a->epoch_bm[slot >> 6u] |= (1ULL << (slot & 63u));
            a->epoch_slots[a->epoch_cnt++] = slot;
            uint32_t pe = ++em->epoch_cnt;
            if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            uint64_t pbit = 1ULL << (pg & 63u);
            if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                a->page_dirty_bm[pg >> 6] |= pbit;
                a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
            }
            if (is_sec64) {
                uint64_t sb = 1ULL << (off >> 3);
                a->sector_bm[pg] |= sb;
                a->union_sector_bm[pg] |= sb;
            } else if (filter_gran == GNO_ADAPT65_FILTER_LINE128) {
                a->sector_bm[pg] |= (1ULL << (off >> 4));
            }
            uint32_t pd = ++em->dirty_cnt;
            if (pd == 1u) a->active_pages++;
            a->total_dirty_est++;
            if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
            *existed = 0;
            if (__builtin_expect(should_promote_v65(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult), 0)) {
                pa65_promote_page(a, pg, w, parent_pa);
            }
            return slot;
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#elif defined(__SSE2__)
    const __m128i v_target = _mm_set1_epi32((int)target);
    const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_ADAPT65_KEY_MASK));
    const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
    while (1) {
        KeyBucket8_65 *kb = &kbs[b_idx];
        __m128i v_lo = _mm_load_si128((const __m128i *)&kb->key_gen[0]);
        __m128i v_hi = _mm_load_si128((const __m128i *)&kb->key_gen[4]);
        int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_lo, v_target))) |
                 (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_hi, v_target))) << 4);
        if (hit) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)hit);
            uint32_t slot = (b_idx << 3u) | lane;
            *existed = 1;
            *old_val = vbs[b_idx].val[lane];
            vbs[b_idx].val[lane] = val;
            uint64_t ebit = 1ULL << (slot & 63u);
            if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                a->epoch_bm[slot >> 6u] |= ebit;
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++em->epoch_cnt;
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            }
            return slot;
        }
        int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_lo, v_gmask), v_ghi))) |
                  (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_hi, v_gmask), v_ghi))) << 4);
        if (__builtin_expect(live != 0xFF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
            uint32_t slot = (b_idx << 3u) | lane;
            kb->key_gen[lane] = target;
            vbs[b_idx].val[lane] = val;
            a->dirty_slots[a->count++] = slot;
            a->epoch_bm[slot >> 6u] |= (1ULL << (slot & 63u));
            a->epoch_slots[a->epoch_cnt++] = slot;
            uint32_t pe = ++em->epoch_cnt;
            if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
            uint64_t pbit = 1ULL << (pg & 63u);
            if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                a->page_dirty_bm[pg >> 6] |= pbit;
                a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
            }
            if (is_sec64) {
                uint64_t sb = 1ULL << (off >> 3);
                a->sector_bm[pg] |= sb;
                a->union_sector_bm[pg] |= sb;
            } else if (filter_gran == GNO_ADAPT65_FILTER_LINE128) {
                a->sector_bm[pg] |= (1ULL << (off >> 4));
            }
            uint32_t pd = ++em->dirty_cnt;
            if (pd == 1u) a->active_pages++;
            a->total_dirty_est++;
            if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
            *existed = 0;
            if (__builtin_expect(should_promote_v65(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult), 0)) {
                pa65_promote_page(a, pg, w, parent_pa);
            }
            return slot;
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        KeyBucket8_65 *kb = &kbs[b_idx];
        for (uint32_t lane = 0; lane < 8u; lane++) {
            uint32_t kg = kb->key_gen[lane];
            if (kg == target) {
                uint32_t slot = (b_idx << 3u) | lane;
                *existed = 1;
                *old_val = vbs[b_idx].val[lane];
                vbs[b_idx].val[lane] = val;
                uint64_t ebit = 1ULL << (slot & 63u);
                if (!(a->epoch_bm[slot >> 6u] & ebit)) {
                    a->epoch_bm[slot >> 6u] |= ebit;
                    a->epoch_slots[a->epoch_cnt++] = slot;
                    uint32_t pe = ++em->epoch_cnt;
                    if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                }
                return slot;
            }
            if ((kg & ~GNO_ADAPT65_KEY_MASK) != g_hi) {
                uint32_t slot = (b_idx << 3u) | lane;
                kb->key_gen[lane] = target;
                vbs[b_idx].val[lane] = val;
                a->dirty_slots[a->count++] = slot;
                a->epoch_bm[slot >> 6u] |= (1ULL << (slot & 63u));
                a->epoch_slots[a->epoch_cnt++] = slot;
                uint32_t pe = ++em->epoch_cnt;
                if (pe > a->max_epoch_pg_dirty) a->max_epoch_pg_dirty = pe;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (is_sec64) {
                    uint64_t sb = 1ULL << (off >> 3);
                    a->sector_bm[pg] |= sb;
                    a->union_sector_bm[pg] |= sb;
                } else if (filter_gran == GNO_ADAPT65_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << (off >> 4));
                }
                uint32_t pd = ++em->dirty_cnt;
                if (pd == 1u) a->active_pages++;
                a->total_dirty_est++;
                if (pd > a->max_pg_dirty) a->max_pg_dirty = pd;
                *existed = 0;
                if (should_promote_v65(pd, a->total_dirty_est, a->active_pages, a->promote_thresh, a->skew_mult)) {
                    pa65_promote_page(a, pg, w, parent_pa);
                }
                return slot;
            }
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline __attribute__((always_inline)) void pa65_rec_put_impl(
    PackedArena65 *a, uint32_t rk, uint64_t val, uint32_t filter_gran, const int is_quad, const int is_sec64
) {
    uint32_t g_hi = a->gen_hi;
    uint32_t target = g_hi | rk;
    uint32_t b_mask = a->bucket_mask;
    uint32_t b_idx = hash_bucket_v65(rk, b_mask, a->hfn);
    uint32_t step = 1u;
    KeyBucket8_65 *kbs = a->key_buckets;
    ValBucket8_65 *vbs = a->val_buckets;
#if defined(__AVX2__)
    const __m256i v_target = _mm256_set1_epi32((int)target);
    const __m256i v_gmask  = _mm256_set1_epi32((int)(~GNO_ADAPT65_KEY_MASK));
    const __m256i v_ghi    = _mm256_set1_epi32((int)g_hi);
    while (1) {
        KeyBucket8_65 *kb = &kbs[b_idx];
        __m256i v_kg = _mm256_load_si256((const __m256i *)kb->key_gen);
        int hit = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_kg, v_target)));
        if (hit) {
            vbs[b_idx].val[(uint32_t)__builtin_ctz((unsigned)hit)] = val;
            return;
        }
        int live = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v_kg, v_gmask), v_ghi)));
        if (__builtin_expect(live != 0xFF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
            kb->key_gen[lane] = target;
            vbs[b_idx].val[lane] = val;
            uint32_t pg = rk >> 9;
            uint64_t pbit = 1ULL << (pg & 63u);
            if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                a->page_dirty_bm[pg >> 6] |= pbit;
                a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
            }
            if (is_sec64) {
                a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
            } else if (filter_gran == GNO_ADAPT65_FILTER_LINE128) {
                a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
            }
            return;
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#elif defined(__SSE2__)
    const __m128i v_target = _mm_set1_epi32((int)target);
    const __m128i v_gmask  = _mm_set1_epi32((int)(~GNO_ADAPT65_KEY_MASK));
    const __m128i v_ghi    = _mm_set1_epi32((int)g_hi);
    while (1) {
        KeyBucket8_65 *kb = &kbs[b_idx];
        __m128i v_lo = _mm_load_si128((const __m128i *)&kb->key_gen[0]);
        __m128i v_hi = _mm_load_si128((const __m128i *)&kb->key_gen[4]);
        int hit = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_lo, v_target))) |
                 (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v_hi, v_target))) << 4);
        if (hit) {
            vbs[b_idx].val[(uint32_t)__builtin_ctz((unsigned)hit)] = val;
            return;
        }
        int live = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_lo, v_gmask), v_ghi))) |
                  (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v_hi, v_gmask), v_ghi))) << 4);
        if (__builtin_expect(live != 0xFF, 1)) {
            uint32_t lane = (uint32_t)__builtin_ctz((unsigned)((~live) & 0xFF));
            kb->key_gen[lane] = target;
            vbs[b_idx].val[lane] = val;
            uint32_t pg = rk >> 9;
            uint64_t pbit = 1ULL << (pg & 63u);
            if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                a->page_dirty_bm[pg >> 6] |= pbit;
                a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
            }
            if (is_sec64) {
                a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
            } else if (filter_gran == GNO_ADAPT65_FILTER_LINE128) {
                a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
            }
            return;
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#else
    while (1) {
        KeyBucket8_65 *kb = &kbs[b_idx];
        for (uint32_t lane = 0; lane < 8u; lane++) {
            uint32_t kg = kb->key_gen[lane];
            if (kg == target) {
                vbs[b_idx].val[lane] = val;
                return;
            }
            if ((kg & ~GNO_ADAPT65_KEY_MASK) != g_hi) {
                kb->key_gen[lane] = target;
                vbs[b_idx].val[lane] = val;
                uint32_t pg = rk >> 9;
                uint64_t pbit = 1ULL << (pg & 63u);
                if (!(a->page_dirty_bm[pg >> 6] & pbit)) {
                    a->page_dirty_bm[pg >> 6] |= pbit;
                    a->touched_pages[a->touched_cnt++] = (uint16_t)pg;
                }
                if (is_sec64) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 3));
                } else if (filter_gran == GNO_ADAPT65_FILTER_LINE128) {
                    a->sector_bm[pg] |= (1ULL << ((rk & 511u) >> 4));
                }
                return;
            }
        }
        a->bucket_overflows++;
        if (is_quad) b_idx = (b_idx + step++) & b_mask;
        else         b_idx = (b_idx + 1u) & b_mask;
    }
#endif
}

static inline uint32_t pa65_total_unique_dirty(const PackedArena65 *pa) {
    uint32_t total = 0;
    if (pa->dense_cnt == 0u) return pa->count;
    for (uint32_t i = 0; i < pa->count; i++) {
        uint32_t s = pa->dirty_slots[i];
        uint32_t rk = pa->key_buckets[s >> 3u].key_gen[s & 7u] & GNO_ADAPT65_KEY_MASK;
        if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) total++;
    }
    for (uint32_t i = 0; i < pa->dense_cnt; i++) total += pa->emeta[pa->dense_list[i]].dirty_cnt;
    return total;
}

typedef struct Adapt65RingSeg {
    GnoAdapt65IpcDesc     *descs;
    uint32_t             count;
    struct Adapt65RingSeg *next;
} Adapt65RingSeg;

typedef struct {
    Adapt65RingSeg *head;
    Adapt65RingSeg *tail;
    uint32_t      seg_cap;
} Adapt65Ring;

static void adapt65_ring_init(Adapt65Ring *r, uint32_t ring_bits) {
    if (ring_bits < 4u) ring_bits = 4u;
    if (ring_bits > 12u) ring_bits = 12u;
    r->seg_cap = 1u << ring_bits;
    Adapt65RingSeg *s = (Adapt65RingSeg *)calloc(1, sizeof(Adapt65RingSeg));
    s->descs = (GnoAdapt65IpcDesc *)malloc(r->seg_cap * sizeof(GnoAdapt65IpcDesc));
    r->head = r->tail = s;
}

static inline void adapt65_ring_push(Adapt65Ring *r, const GnoAdapt65IpcDesc *d) {
    if (r->tail->count >= r->seg_cap) {
        Adapt65RingSeg *ns = (Adapt65RingSeg *)calloc(1, sizeof(Adapt65RingSeg));
        ns->descs = (GnoAdapt65IpcDesc *)malloc(r->seg_cap * sizeof(GnoAdapt65IpcDesc));
        r->tail->next = ns;
        r->tail = ns;
    }
    r->tail->descs[r->tail->count++] = *d;
}

static void adapt65_ring_free(Adapt65Ring *r) {
    Adapt65RingSeg *s = r->head;
    while (s) {
        Adapt65RingSeg *nx = s->next;
        free(s->descs); free(s);
        s = nx;
    }
}

typedef struct {
    uint32_t raw_key;
    uint64_t val;
} Adapt65CkptRec;

typedef struct {
    Adapt65CkptRec *recs;   /* AoS mode (soa_ckpt == 0) */
    uint32_t       off;    /* SoA arena offset (soa_ckpt == 1) */
    uint32_t       len;
} Adapt65CkptSeg;

typedef struct {
    uint32_t *keys;
    uint64_t *vals;
    uint32_t  cap;
} Adapt65CkptArena;

static void adapt65_ckpt_arena_init(Adapt65CkptArena *ca, uint32_t init_cap) {
    ca->cap = init_cap;
    void *pk = NULL, *pv = NULL;
    if (posix_memalign(&pk, 64u, (size_t)init_cap * sizeof(uint32_t)) != 0 || !pk) abort();
    if (posix_memalign(&pv, 64u, (size_t)init_cap * sizeof(uint64_t)) != 0 || !pv) abort();
    ca->keys = (uint32_t *)pk;
    ca->vals = (uint64_t *)pv;
}

static void adapt65_ckpt_arena_ensure(Adapt65CkptArena *ca, uint32_t need) {
    if (need <= ca->cap) return;
    uint32_t ncap = ca->cap ? ca->cap : 16384u;
    while (ncap < need) ncap <<= 1;
    void *pk = NULL, *pv = NULL;
    if (posix_memalign(&pk, 64u, (size_t)ncap * sizeof(uint32_t)) != 0 || !pk) abort();
    if (posix_memalign(&pv, 64u, (size_t)ncap * sizeof(uint64_t)) != 0 || !pv) abort();
    if (ca->keys) {
        memcpy(pk, ca->keys, (size_t)ca->cap * sizeof(uint32_t));
        free(ca->keys);
    }
    if (ca->vals) {
        memcpy(pv, ca->vals, (size_t)ca->cap * sizeof(uint64_t));
        free(ca->vals);
    }
    ca->keys = (uint32_t *)pk;
    ca->vals = (uint64_t *)pv;
    ca->cap = ncap;
}

static void adapt65_ckpt_arena_free(Adapt65CkptArena *ca) {
    free(ca->keys);
    free(ca->vals);
    ca->keys = NULL;
    ca->vals = NULL;
    ca->cap = 0;
}

typedef struct {
    Adapt65CkptSeg    segs[GNO_ADAPT65_NUM_CKPTS + 1u];
    Adapt65CkptArena *arena;      /* Non-null when soa_ckpt == 1 */
    uint32_t         bump_pos;
    uint32_t         soa_mode;
    uint32_t         num_segs;
    uint32_t         total_recs;
    uint32_t         max_pg_dirty_hint;
    uint32_t         active_pages_hint;
    uint64_t         compactions;
    uint64_t         written_bytes;
    uint64_t         alloc_calls;
} Adapt65CkptChain;

static void adapt65_ckpt_free(Adapt65CkptChain *c) {
    if (!c->soa_mode) {
        for (uint32_t i = 0; i < c->num_segs; i++) free(c->segs[i].recs);
    }
    c->num_segs = 0; c->total_recs = 0; c->bump_pos = 0;
    c->max_pg_dirty_hint = 0; c->active_pages_hint = 0;
}

static void adapt65_ckpt_emit(Adapt65CkptChain *c, PackedArena65 *pa, uint32_t rho_thresh_pct) {
    uint32_t k_unique = 0, k_epoch = 0;
    if (pa->dense_cnt == 0u) {
        k_unique = pa->count;
        k_epoch = pa->epoch_cnt;
    } else {
        for (uint32_t i = 0; i < pa->count; i++) {
            uint32_t s = pa->dirty_slots[i];
            uint32_t rk = pa->key_buckets[s >> 3u].key_gen[s & 7u] & GNO_ADAPT65_KEY_MASK;
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_unique++;
        }
        for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
            uint32_t s = pa->epoch_slots[i];
            uint32_t rk = pa->key_buckets[s >> 3u].key_gen[s & 7u] & GNO_ADAPT65_KEY_MASK;
            if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) k_epoch++;
        }
        for (uint32_t i = 0; i < pa->dense_cnt; i++) {
            uint32_t dpg = pa->dense_list[i];
            k_unique += pa->emeta[dpg].dirty_cnt;
            k_epoch += pa->emeta[dpg].epoch_cnt;
        }
    }

    uint32_t prosp = c->total_recs + k_epoch;
    uint32_t rho_pct = (k_unique > 0u) ? (uint32_t)(((uint64_t)prosp * 100ULL) / (uint64_t)k_unique) : 100u;
    int do_compact = (c->total_recs > 0u && rho_pct >= rho_thresh_pct);

    if (c->soa_mode) {
        Adapt65CkptArena *ca = c->arena;
        if (do_compact) {
            c->num_segs = 0; c->total_recs = 0; c->bump_pos = 0;
            uint32_t need = k_unique ? k_unique : 1u;
            if (need > ca->cap) { adapt65_ckpt_arena_ensure(ca, need); c->alloc_calls++; }
            uint32_t *dk = ca->keys;
            uint64_t *dv = ca->vals;
            uint32_t idx = 0;
            if (pa->dense_cnt == 0u) {
                for (uint32_t i = 0; i < pa->count; i++) {
                    uint32_t s = pa->dirty_slots[i];
                    uint32_t bi = s >> 3u;
                    uint32_t lane = s & 7u;
                    dk[idx] = pa->key_buckets[bi].key_gen[lane] & GNO_ADAPT65_KEY_MASK;
                    dv[idx] = pa->val_buckets[bi].val[lane];
                    idx++;
                }
            } else {
                for (uint32_t i = 0; i < pa->count; i++) {
                    uint32_t s = pa->dirty_slots[i];
                    uint32_t bi = s >> 3u;
                    uint32_t lane = s & 7u;
                    uint32_t rk = pa->key_buckets[bi].key_gen[lane] & GNO_ADAPT65_KEY_MASK;
                    if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                        dk[idx] = rk;
                        dv[idx] = pa->val_buckets[bi].val[lane];
                        idx++;
                    }
                }
                for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                    uint32_t pg = pa->dense_list[i];
                    const uint64_t *dvals = &pa->dense_vals[(size_t)i << 9];
                    const DenseBm65 *dbm = &pa->dense_bms[i];
                    for (uint32_t b = 0; b < 8u; b++) {
                        uint64_t m = dbm->dirty_bm[b];
                        while (m) {
                            uint32_t bit = (uint32_t)__builtin_ctzll(m);
                            uint32_t off = (b << 6) | bit;
                            dk[idx] = (pg << 9) | off; dv[idx] = dvals[off]; idx++;
                            m &= (m - 1ULL);
                        }
                    }
                }
            }
            c->segs[0].recs = NULL; c->segs[0].off = 0u; c->segs[0].len = idx;
            c->num_segs = 1u; c->total_recs = idx; c->bump_pos = idx;
            c->max_pg_dirty_hint = pa->max_pg_dirty;
            c->active_pages_hint = pa->active_pages;
            c->compactions++;
            c->written_bytes += (uint64_t)idx * 12ULL;
        } else {
            uint32_t base_off = c->bump_pos;
            uint32_t need = base_off + (k_epoch ? k_epoch : 1u);
            if (need > ca->cap) { adapt65_ckpt_arena_ensure(ca, need); c->alloc_calls++; }
            uint32_t *dk = &ca->keys[base_off];
            uint64_t *dv = &ca->vals[base_off];
            uint32_t idx = 0;
            if (pa->dense_cnt == 0u) {
                for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                    uint32_t s = pa->epoch_slots[i];
                    uint32_t bi = s >> 3u;
                    uint32_t lane = s & 7u;
                    dk[idx] = pa->key_buckets[bi].key_gen[lane] & GNO_ADAPT65_KEY_MASK;
                    dv[idx] = pa->val_buckets[bi].val[lane];
                    idx++;
                }
            } else {
                for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                    uint32_t s = pa->epoch_slots[i];
                    uint32_t bi = s >> 3u;
                    uint32_t lane = s & 7u;
                    uint32_t rk = pa->key_buckets[bi].key_gen[lane] & GNO_ADAPT65_KEY_MASK;
                    if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                        dk[idx] = rk;
                        dv[idx] = pa->val_buckets[bi].val[lane];
                        idx++;
                    }
                }
                for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                    uint32_t pg = pa->dense_list[i];
                    if (pa->emeta[pg].epoch_cnt == 0u) continue;
                    const uint64_t *dvals = &pa->dense_vals[(size_t)i << 9];
                    const DenseBm65 *dbm = &pa->dense_bms[i];
                    for (uint32_t b = 0; b < 8u; b++) {
                        uint64_t m = dbm->epoch_bm[b];
                        while (m) {
                            uint32_t bit = (uint32_t)__builtin_ctzll(m);
                            uint32_t off = (b << 6) | bit;
                            dk[idx] = (pg << 9) | off; dv[idx] = dvals[off]; idx++;
                            m &= (m - 1ULL);
                        }
                    }
                }
            }
            c->segs[c->num_segs].recs = NULL;
            c->segs[c->num_segs].off = base_off;
            c->segs[c->num_segs].len = idx;
            c->num_segs++;
            c->total_recs += idx;
            c->bump_pos = base_off + idx;
            c->max_pg_dirty_hint += pa->max_epoch_pg_dirty;
            c->active_pages_hint = pa->active_pages;
            c->written_bytes += (uint64_t)idx * 12ULL;
        }
    } else {
        if (do_compact) {
            for (uint32_t i = 0; i < c->num_segs; i++) free(c->segs[i].recs);
            c->num_segs = 0; c->total_recs = 0;
            Adapt65CkptRec *buf = (Adapt65CkptRec *)malloc((k_unique ? k_unique : 1u) * sizeof(Adapt65CkptRec));
            c->alloc_calls++;
            uint32_t idx = 0;
            if (pa->dense_cnt == 0u) {
                for (uint32_t i = 0; i < pa->count; i++) {
                    uint32_t s = pa->dirty_slots[i];
                    uint32_t bi = s >> 3u;
                    uint32_t lane = s & 7u;
                    buf[idx].raw_key = pa->key_buckets[bi].key_gen[lane] & GNO_ADAPT65_KEY_MASK;
                    buf[idx].val = pa->val_buckets[bi].val[lane];
                    idx++;
                }
            } else {
                for (uint32_t i = 0; i < pa->count; i++) {
                    uint32_t s = pa->dirty_slots[i];
                    uint32_t bi = s >> 3u;
                    uint32_t lane = s & 7u;
                    uint32_t rk = pa->key_buckets[bi].key_gen[lane] & GNO_ADAPT65_KEY_MASK;
                    if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                        buf[idx].raw_key = rk;
                        buf[idx].val = pa->val_buckets[bi].val[lane];
                        idx++;
                    }
                }
                for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                    uint32_t pg = pa->dense_list[i];
                    const uint64_t *dvals = &pa->dense_vals[(size_t)i << 9];
                    const DenseBm65 *dbm = &pa->dense_bms[i];
                    for (uint32_t b = 0; b < 8u; b++) {
                        uint64_t m = dbm->dirty_bm[b];
                        while (m) {
                            uint32_t bit = (uint32_t)__builtin_ctzll(m);
                            uint32_t off = (b << 6) | bit;
                            buf[idx].raw_key = (pg << 9) | off; buf[idx].val = dvals[off]; idx++;
                            m &= (m - 1ULL);
                        }
                    }
                }
            }
            c->segs[0].recs = buf; c->segs[0].off = 0u; c->segs[0].len = idx; c->num_segs = 1u; c->total_recs = idx;
            c->max_pg_dirty_hint = pa->max_pg_dirty;
            c->active_pages_hint = pa->active_pages;
            c->compactions++;
            c->written_bytes += (uint64_t)idx * 16ULL;
        } else {
            Adapt65CkptRec *buf = (Adapt65CkptRec *)malloc((k_epoch ? k_epoch : 1u) * sizeof(Adapt65CkptRec));
            c->alloc_calls++;
            uint32_t idx = 0;
            if (pa->dense_cnt == 0u) {
                for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                    uint32_t s = pa->epoch_slots[i];
                    uint32_t bi = s >> 3u;
                    uint32_t lane = s & 7u;
                    buf[idx].raw_key = pa->key_buckets[bi].key_gen[lane] & GNO_ADAPT65_KEY_MASK;
                    buf[idx].val = pa->val_buckets[bi].val[lane];
                    idx++;
                }
            } else {
                for (uint32_t i = 0; i < pa->epoch_cnt; i++) {
                    uint32_t s = pa->epoch_slots[i];
                    uint32_t bi = s >> 3u;
                    uint32_t lane = s & 7u;
                    uint32_t rk = pa->key_buckets[bi].key_gen[lane] & GNO_ADAPT65_KEY_MASK;
                    if (pa->emeta[rk >> 9].dense_idx_p1 == 0u) {
                        buf[idx].raw_key = rk;
                        buf[idx].val = pa->val_buckets[bi].val[lane];
                        idx++;
                    }
                }
                for (uint32_t i = 0; i < pa->dense_cnt; i++) {
                    uint32_t pg = pa->dense_list[i];
                    if (pa->emeta[pg].epoch_cnt == 0u) continue;
                    const uint64_t *dvals = &pa->dense_vals[(size_t)i << 9];
                    const DenseBm65 *dbm = &pa->dense_bms[i];
                    for (uint32_t b = 0; b < 8u; b++) {
                        uint64_t m = dbm->epoch_bm[b];
                        while (m) {
                            uint32_t bit = (uint32_t)__builtin_ctzll(m);
                            uint32_t off = (b << 6) | bit;
                            buf[idx].raw_key = (pg << 9) | off; buf[idx].val = dvals[off]; idx++;
                            m &= (m - 1ULL);
                        }
                    }
                }
            }
            c->segs[c->num_segs].recs = buf; c->segs[c->num_segs].off = 0u; c->segs[c->num_segs].len = idx; c->num_segs++;
            c->total_recs += idx;
            c->max_pg_dirty_hint += pa->max_epoch_pg_dirty;
            c->active_pages_hint = pa->active_pages;
            c->written_bytes += (uint64_t)idx * 16ULL;
        }
    }

    if (pa->epoch_cnt > 0u) {
        pa65_clear_epoch_bm(pa);
        for (uint32_t i = 0; i < pa->touched_cnt; i++) {
            pa->emeta[pa->touched_pages[i]].epoch_cnt = 0u;
        }
    }
    pa->max_epoch_pg_dirty = 0;
    for (uint32_t i = 0; i < pa->dense_cnt; i++) {
        uint32_t pg = pa->dense_list[i];
        memset(pa->dense_bms[i].epoch_bm, 0, sizeof(pa->dense_bms[i].epoch_bm));
        pa->emeta[pg].epoch_cnt = 0u;
    }
}

typedef struct {
    const V65Workload *w;
    GnoAdapt65Config     cfg;
    uint32_t           mode;
    uint32_t           filter_gran;
    PackedArena65     *gen1_pa[GNO_ADAPT65_GEN1_END];
    GnoAdapt65CapEntry  *caps[GNO_ADAPT65_GEN1_END];
    uint32_t           cap_cnt[GNO_ADAPT65_GEN1_END];
    Adapt65Ring          rings[GNO_ADAPT65_NUM_ASIDS];
    Adapt65CkptChain     chains[GNO_ADAPT65_NUM_ASIDS];

    uint32_t           dag_q[32];
    _Atomic uint32_t   dag_ready[32];
    _Atomic uint32_t   dag_head;
    _Atomic uint32_t   dag_tail;
    _Atomic uint32_t   dag_done;
    _Atomic uint64_t   p0_dirty_sum;
    _Atomic uint64_t   p0_active_pages_sum;
    _Atomic uint32_t   p0_done_cnt;

    _Atomic uint32_t   rec_next_asid;
    uint64_t           asid_rec_xor[GNO_ADAPT65_NUM_ASIDS];
    uint64_t           asid_rec_promoted[GNO_ADAPT65_NUM_ASIDS];
    uint64_t           asid_pass0_skips[GNO_ADAPT65_NUM_ASIDS];
    uint64_t           asid_filter_ipc_skips[GNO_ADAPT65_NUM_ASIDS];
    uint64_t           asid_filter_rec_skips[GNO_ADAPT65_NUM_ASIDS];
    uint64_t           asid_rec_m4_hits[GNO_ADAPT65_NUM_ASIDS];
    uint64_t           asid_slot_undos[GNO_ADAPT65_NUM_ASIDS];
    uint64_t           asid_adaptive_quad[GNO_ADAPT65_NUM_ASIDS];
    uint64_t           asid_union_fast_hits[GNO_ADAPT65_NUM_ASIDS];
    uint64_t           asid_union_gated_off[GNO_ADAPT65_NUM_ASIDS];
    uint64_t           asid_wave_read_flushes[GNO_ADAPT65_NUM_ASIDS];

    uint64_t asid_read_xor[GNO_ADAPT65_NUM_ASIDS];
    uint64_t asid_ipc_xor[GNO_ADAPT65_NUM_ASIDS];
    uint64_t asid_faults[GNO_ADAPT65_NUM_ASIDS];
    uint64_t asid_cap_faults[GNO_ADAPT65_NUM_ASIDS];
    uint64_t asid_comm_w[GNO_ADAPT65_NUM_ASIDS];
    uint64_t asid_abort_w[GNO_ADAPT65_NUM_ASIDS];
    uint64_t asid_ipc_comm[GNO_ADAPT65_NUM_ASIDS];
    uint64_t asid_ipc_abort[GNO_ADAPT65_NUM_ASIDS];
    uint64_t asid_exec_promoted[GNO_ADAPT65_NUM_ASIDS];
    double   asid_ipc_us[GNO_ADAPT65_NUM_ASIDS];
    double   asid_ckpt_us[GNO_ADAPT65_NUM_ASIDS];
} V65Shared;

static inline uint32_t predict_recs_v65(const V65Shared *sh, uint32_t asid) {
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 2048u;
    double avg_dirty = (double)atomic_load_explicit(&sh->p0_dirty_sum, memory_order_relaxed) / (double)done;
    double ratio = (double)sh->w->p1_len[asid] / (double)(sh->w->p0_len[1] ? sh->w->p0_len[1] : 1u);
    double pred = avg_dirty * pow(ratio > 0.1 ? ratio : 0.1, 0.85) * ((double)sh->cfg.headroom_pct / 100.0);
    return (uint32_t)pred + 64u;
}

static inline uint32_t resolve_promote_thresh_v65(const V65Shared *sh, uint32_t asid_ops) {
    uint32_t pt = sh->cfg.promote_thresh;
    if (!sh->cfg.scale_promote || asid_ops >= 8192u) return pt;
    double scaled = (double)pt * ((double)asid_ops / 8192.0);
    uint32_t eff = (uint32_t)(scaled + 0.5);
    return (eff < 4u) ? 4u : eff;
}

static inline uint32_t resolve_quad_v65(const V65Shared *sh) {
    if (sh->cfg.probe_step_mode == GNO_ADAPT65_PROBE_LINEAR) return 0u;
    if (sh->cfg.probe_step_mode == GNO_ADAPT65_PROBE_QUAD) return 1u;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 0u;
    uint64_t avg_active = atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
    return (avg_active < 640ULL) ? 1u : 0u;
}

static inline int resolve_union_v65(const V65Shared *sh, int *gated_off) {
    *gated_off = 0;
    if (sh->cfg.union_filter == 0u) return 0;
    if (sh->cfg.adapt_union == 0u) return 1;
    uint32_t done = atomic_load_explicit(&sh->p0_done_cnt, memory_order_acquire);
    if (done == 0u) return 1;
    uint64_t avg_active = atomic_load_explicit(&sh->p0_active_pages_sum, memory_order_relaxed) / (uint64_t)done;
    if (avg_active < 64ULL) {
        *gated_off = 1;
        return 0;
    }
    return 1;
}

static inline void dag_enqueue_v65(V65Shared *sh, uint32_t task) {
    uint32_t slot = atomic_fetch_add_explicit(&sh->dag_tail, 1u, memory_order_acq_rel);
    sh->dag_q[slot] = task;
    atomic_store_explicit(&sh->dag_ready[slot], 1u, memory_order_release);
}

typedef struct {
    uint32_t raw_key;
    uint32_t slot;
    int      existed;
    uint64_t old_val;
} Adapt65Undo;

static inline __attribute__((always_inline)) uint64_t flush_read_buf8_scalar(
    const uint64_t *rbuf_k, const uint64_t *rbuf_v
) {
    uint64_t x0 = mix64(rbuf_k[0]) ^ rbuf_v[0];
    uint64_t x1 = mix64(rbuf_k[1]) ^ rbuf_v[1];
    uint64_t x2 = mix64(rbuf_k[2]) ^ rbuf_v[2];
    uint64_t x3 = mix64(rbuf_k[3]) ^ rbuf_v[3];
    x0 ^= mix64(rbuf_k[4]) ^ rbuf_v[4];
    x1 ^= mix64(rbuf_k[5]) ^ rbuf_v[5];
    x2 ^= mix64(rbuf_k[6]) ^ rbuf_v[6];
    x3 ^= mix64(rbuf_k[7]) ^ rbuf_v[7];
    return (x0 ^ x1) ^ (x2 ^ x3);
}

static inline __attribute__((always_inline)) void exec_phase0_loop_impl(
    V65Shared *sh, uint32_t a, PackedArena65 *pa, const int is_quad, const int is_sec64,
    const int use_union, const int use_wave_read
) {
    const V65Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p0_len[a];
    uint32_t c0 = 6u + 2u * (a - 1u);
    uint32_t c1 = c0 + 1u;
    uint32_t msg_seq = 0;

    Adapt65Undo undo[GNO_ADAPT65_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0, slot_undos = 0;
    uint64_t local_uf_hits = 0, local_wr_flushes = 0;
    double t_ipc = 0.0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    __m512i v_rxor = _mm512_setzero_si512();
#endif
    uint64_t rbuf_k[8] __attribute__((aligned(64)));
    uint64_t rbuf_v[8] __attribute__((aligned(64)));
    uint32_t rcnt = 0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_ADAPT65_TX_BATCH, tx++) {
        uint32_t end = base + GNO_ADAPT65_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        const uint32_t *kops = w->p0_key_op[a];
        const uint64_t *vals = w->p0_val[a];
        const uint8_t  *perms = w->page_perms;
        uint64_t a_hi = (uint64_t)a << 32;
        for (uint32_t i = base; i < end; i++) {
            uint32_t kop = kops[i];
            uint32_t rk = kop & GNO_ADAPT65_KEY_MASK;
            if (kop & GNO_ADAPT65_OP_WRITE_BIT) {
                uint32_t pg = rk >> 9;
                if (__builtin_expect(!(perms[pg] & GNO_ADAPT65_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa65_exec_put_impl(pa, rk, vals[i], w, NULL, fgran, &ex, &ov, is_quad, is_sec64);
                    undo[ulen].raw_key = rk;
                    undo[ulen].slot = slot;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = (use_union && is_sec64)
                    ? pa65_read_union_s64(w, pa, NULL, rk, is_quad, 0, &local_uf_hits)
                    : pa65_read_with_parent_impl(w, pa, NULL, rk, fgran, is_quad, 0, is_sec64);
                if (use_wave_read) {
                    rbuf_k[rcnt] = a_hi | rk;
                    rbuf_v[rcnt] = v;
                    if (++rcnt == 8u) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                        __m512i vk = _mm512_load_si512((const void *)rbuf_k);
                        __m512i vv = _mm512_load_si512((const void *)rbuf_v);
                        v_rxor = _mm512_xor_si512(v_rxor, _mm512_xor_si512(mix64_vec8(vk), vv));
#else
                        read_xor ^= flush_read_buf8_scalar(rbuf_k, rbuf_v);
#endif
                        rcnt = 0;
                        local_wr_flushes++;
                    }
                } else {
                    read_xor ^= mix64(a_hi | rk) ^ v;
                }
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint64_t rv = undo[u].existed ? undo[u].old_val : w->root_pages_flat[(pg << 9) | off];
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) {
                    pa->dense_val_ptr[pg][off] = rv;
                } else {
                    uint32_t s = undo[u].slot;
                    pa->val_buckets[s >> 3u].val[s & 7u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen; ipc_abort += 4u;
        } else {
            comm_w += ulen;
            double ti0 = now_us();
            for (uint32_t m = 0; m < 4u; m++) {
                uint32_t dst = (m & 1u) ? c1 : c0;
                uint32_t bk = derive_ipc_base_key65(&w->p0_key_op[a][base], end - base, m);
                uint32_t cid = sh->cap_cnt[a]++;
                uint16_t perms = ((msg_seq % 16u) == 11u) ? GNO_ADAPT65_CAP_CONSUME : (GNO_ADAPT65_CAP_R | GNO_ADAPT65_CAP_CONSUME);
                uint16_t gtag = (uint16_t)((cid & 0xFFu) + 1u);
                sh->caps[a][cid].owner_asid = a; sh->caps[a][cid].base_key = bk;
                sh->caps[a][cid].slice_words = GNO_ADAPT65_SLICE_WORDS; sh->caps[a][cid].perms = perms;
                sh->caps[a][cid].gen_tag = gtag; sh->caps[a][cid].revoked = 0u;

                GnoAdapt65IpcDesc d;
                d.cap_id = cid; d.sender_asid = a; d.base_key = bk;
                d.slice_words = GNO_ADAPT65_SLICE_WORDS; d.gen_tag = gtag;
                adapt65_ring_push(&sh->rings[dst], &d);

                if ((msg_seq % 16u) == 5u) { sh->caps[a][cid].revoked = 1u; sh->caps[a][cid].gen_tag++; }
                ipc_comm++; msg_seq++;
            }
            t_ipc += (now_us() - ti0);
        }
    }
    if (use_wave_read) {
        for (uint32_t r = 0; r < rcnt; r++) read_xor ^= mix64(rbuf_k[r]) ^ rbuf_v[r];
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        read_xor ^= hxor_m512i(v_rxor);
#endif
    }

    pa->union_fast_hits += local_uf_hits;
    sh->asid_wave_read_flushes[a] += local_wr_flushes;
    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_ipc_comm[a] += ipc_comm;
    sh->asid_ipc_abort[a] += ipc_abort;
    sh->asid_ipc_us[a] += t_ipc;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
}

static __attribute__((noinline)) void exec_phase0_lin_s64_u0w0(V65Shared *sh, uint32_t a, PackedArena65 *pa) {
    exec_phase0_loop_impl(sh, a, pa, 0, 1, 0, 0);
}
static __attribute__((noinline)) void exec_phase0_lin_s64_u1w0(V65Shared *sh, uint32_t a, PackedArena65 *pa) {
    exec_phase0_loop_impl(sh, a, pa, 0, 1, 1, 0);
}
static __attribute__((noinline)) void exec_phase0_lin_s64_u0w1(V65Shared *sh, uint32_t a, PackedArena65 *pa) {
    exec_phase0_loop_impl(sh, a, pa, 0, 1, 0, 1);
}
static __attribute__((noinline)) void exec_phase0_lin_s64_u1w1(V65Shared *sh, uint32_t a, PackedArena65 *pa) {
    exec_phase0_loop_impl(sh, a, pa, 0, 1, 1, 1);
}
static __attribute__((noinline)) void exec_phase0_quad_s64(V65Shared *sh, uint32_t a, PackedArena65 *pa, int u, int wr) {
    if (u && wr) exec_phase0_loop_impl(sh, a, pa, 1, 1, 1, 1);
    else if (u)  exec_phase0_loop_impl(sh, a, pa, 1, 1, 1, 0);
    else if (wr) exec_phase0_loop_impl(sh, a, pa, 1, 1, 0, 1);
    else         exec_phase0_loop_impl(sh, a, pa, 1, 1, 0, 0);
}
static __attribute__((noinline)) void exec_phase0_gen(V65Shared *sh, uint32_t a, PackedArena65 *pa, int q, int wr) {
    if (q) exec_phase0_loop_impl(sh, a, pa, 1, 0, 0, wr);
    else   exec_phase0_loop_impl(sh, a, pa, 0, 0, 0, wr);
}

static void exec_phase0_v65(V65Shared *sh, uint32_t a) {
    PackedArena65 *pa = sh->gen1_pa[a];
    uint32_t est_w = (sh->w->p0_len[a] * 60u) / 100u + 64u;
    uint32_t p0_quad = (sh->cfg.probe_step_mode == GNO_ADAPT65_PROBE_QUAD) ? 1u : 0u;
    int uu = (sh->cfg.union_filter != 0u) ? 1 : 0;
    int wr = (sh->cfg.wave_read_batch != 0u) ? 1 : 0;
    pa65_reset(pa, sh->cfg.hash_fn, est_w, resolve_promote_thresh_v65(sh, sh->w->p0_len[a]), sh->cfg.skew_mult, sh->cfg.load_factor_pct, p0_quad);
    if (uu && sh->filter_gran == GNO_ADAPT65_FILTER_SECTOR64) pa65_init_union_bm(pa, NULL);
    else pa->union_fast_hits = 0ULL;
    if (__builtin_expect(sh->filter_gran == GNO_ADAPT65_FILTER_SECTOR64, 1)) {
        if (p0_quad) exec_phase0_quad_s64(sh, a, pa, uu, wr);
        else if (uu && wr) exec_phase0_lin_s64_u1w1(sh, a, pa);
        else if (uu)       exec_phase0_lin_s64_u1w0(sh, a, pa);
        else if (wr)       exec_phase0_lin_s64_u0w1(sh, a, pa);
        else               exec_phase0_lin_s64_u0w0(sh, a, pa);
    } else {
        exec_phase0_gen(sh, a, pa, (int)p0_quad, wr);
    }
    sh->asid_union_fast_hits[a] += pa->union_fast_hits;

    atomic_fetch_add_explicit(&sh->p0_dirty_sum, pa65_total_unique_dirty(pa), memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_active_pages_sum, (uint64_t)pa->active_pages, memory_order_relaxed);
    atomic_fetch_add_explicit(&sh->p0_done_cnt, 1u, memory_order_release);

    uint32_t c0 = 6u + 2u * (a - 1u);
    dag_enqueue_v65(sh, a);
    dag_enqueue_v65(sh, c0);
    dag_enqueue_v65(sh, c0 + 1u);
}

static inline __attribute__((always_inline)) void exec_phase1_tx_loop_impl(
    V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *parent_pa,
    const int is_quad, const int parent_quad, const int is_sec64,
    const int use_union, const int use_wave_read
) {
    const V65Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t n = w->p1_len[a];
    uint32_t epoch_len = n / GNO_ADAPT65_NUM_CKPTS;
    if (epoch_len < GNO_ADAPT65_TX_BATCH) epoch_len = GNO_ADAPT65_TX_BATCH;
    uint32_t next_ckpt = epoch_len;
    uint32_t ckpts_done = 0;

    Adapt65Undo undo[GNO_ADAPT65_TX_BATCH];
    uint64_t read_xor = 0, faults = 0, comm_w = 0, abort_w = 0, slot_undos = 0;
    uint64_t local_uf_hits = 0, local_wr_flushes = 0;
    double t_ckpt = 0.0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    __m512i v_rxor = _mm512_setzero_si512();
#endif
    uint64_t rbuf_k[8] __attribute__((aligned(64)));
    uint64_t rbuf_v[8] __attribute__((aligned(64)));
    uint32_t rcnt = 0;

    for (uint32_t base = 0, tx = 0; base < n; base += GNO_ADAPT65_TX_BATCH, tx++) {
        uint32_t end = base + GNO_ADAPT65_TX_BATCH;
        if (end > n) end = n;
        uint32_t ulen = 0;
        const uint32_t *kops = w->p1_key_op[a];
        const uint64_t *vals = w->p1_val[a];
        const uint8_t  *perms = w->page_perms;
        uint64_t a_hi = (uint64_t)a << 32;
        for (uint32_t i = base; i < end; i++) {
            uint32_t kop = kops[i];
            uint32_t rk = kop & GNO_ADAPT65_KEY_MASK;
            if (kop & GNO_ADAPT65_OP_WRITE_BIT) {
                uint32_t pg = rk >> 9;
                if (__builtin_expect(!(perms[pg] & GNO_ADAPT65_PERM_W), 0)) {
                    faults++;
                } else {
                    int ex = 0; uint64_t ov = 0;
                    uint32_t slot = pa65_exec_put_impl(pa, rk, vals[i], w, parent_pa, fgran, &ex, &ov, is_quad, is_sec64);
                    undo[ulen].raw_key = rk;
                    undo[ulen].slot = slot;
                    undo[ulen].existed = ex;
                    undo[ulen].old_val = ov;
                    ulen++;
                }
            } else {
                uint64_t v = (use_union && is_sec64)
                    ? pa65_read_union_s64(w, pa, parent_pa, rk, is_quad, parent_quad, &local_uf_hits)
                    : pa65_read_with_parent_impl(w, pa, parent_pa, rk, fgran, is_quad, parent_quad, is_sec64);
                if (use_wave_read) {
                    rbuf_k[rcnt] = a_hi | rk;
                    rbuf_v[rcnt] = v;
                    if (++rcnt == 8u) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                        __m512i vk = _mm512_load_si512((const void *)rbuf_k);
                        __m512i vv = _mm512_load_si512((const void *)rbuf_v);
                        v_rxor = _mm512_xor_si512(v_rxor, _mm512_xor_si512(mix64_vec8(vk), vv));
#else
                        read_xor ^= flush_read_buf8_scalar(rbuf_k, rbuf_v);
#endif
                        rcnt = 0;
                        local_wr_flushes++;
                    }
                } else {
                    read_xor ^= mix64(a_hi | rk) ^ v;
                }
            }
        }
        if ((tx % 10u) == 3u) {
            for (int u = (int)ulen - 1; u >= 0; u--) {
                uint32_t rk = undo[u].raw_key;
                uint32_t pg = rk >> 9;
                uint32_t off = rk & 511u;
                uint64_t rv = undo[u].existed
                    ? undo[u].old_val
                    : pa65_read_with_parent_impl(w, NULL, parent_pa, rk, fgran, is_quad, parent_quad, is_sec64);
                uint32_t di = pa->emeta[pg].dense_idx_p1;
                if (di != 0u) {
                    pa->dense_val_ptr[pg][off] = rv;
                } else {
                    uint32_t s = undo[u].slot;
                    pa->val_buckets[s >> 3u].val[s & 7u] = rv;
                }
                slot_undos++;
            }
            abort_w += ulen;
        } else {
            comm_w += ulen;
        }
        if (ckpts_done < GNO_ADAPT65_NUM_CKPTS && (end >= next_ckpt || end == n)) {
            double tc0 = now_us();
            adapt65_ckpt_emit(&sh->chains[a], pa, sh->cfg.rho_thresh_pct);
            t_ckpt += (now_us() - tc0);
            ckpts_done++; next_ckpt += epoch_len;
        }
    }
    if (use_wave_read) {
        for (uint32_t r = 0; r < rcnt; r++) read_xor ^= mix64(rbuf_k[r]) ^ rbuf_v[r];
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        read_xor ^= hxor_m512i(v_rxor);
#endif
    }

    pa->union_fast_hits += local_uf_hits;
    sh->asid_wave_read_flushes[a] += local_wr_flushes;
    sh->asid_read_xor[a] ^= read_xor;
    sh->asid_faults[a] += faults;
    sh->asid_comm_w[a] += comm_w;
    sh->asid_abort_w[a] += abort_w;
    sh->asid_slot_undos[a] += slot_undos;
    sh->asid_exec_promoted[a] += pa->pages_promoted;
    sh->asid_ckpt_us[a] += t_ckpt;
}

static __attribute__((noinline)) void exec_phase1_ll_s64_u0w0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) {
    exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 1, 0, 0);
}
static __attribute__((noinline)) void exec_phase1_ll_s64_u1w0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) {
    exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 1, 1, 0);
}
static __attribute__((noinline)) void exec_phase1_ll_s64_u0w1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) {
    exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 1, 0, 1);
}
static __attribute__((noinline)) void exec_phase1_ll_s64_u1w1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) {
    exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 1, 1, 1);
}
static __attribute__((noinline)) void exec_phase1_ql_s64_u0w0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) {
    exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 1, 0, 0);
}
static __attribute__((noinline)) void exec_phase1_ql_s64_u1w0(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) {
    exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 1, 1, 0);
}
static __attribute__((noinline)) void exec_phase1_ql_s64_u0w1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) {
    exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 1, 0, 1);
}
static __attribute__((noinline)) void exec_phase1_ql_s64_u1w1(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p) {
    exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 1, 1, 1);
}
static __attribute__((noinline)) void exec_phase1_qq_s64(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p, int u, int wr) {
    if (u && wr) exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 1, 1, 1);
    else if (u)  exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 1, 1, 0);
    else if (wr) exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 1, 0, 1);
    else         exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 1, 0, 0);
}
static __attribute__((noinline)) void exec_phase1_gen(V65Shared *sh, uint32_t a, PackedArena65 *pa, const PackedArena65 *p, int q, int pq, int wr) {
    if (!q) exec_phase1_tx_loop_impl(sh, a, pa, p, 0, 0, 0, 0, wr);
    else if (!pq) exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 0, 0, 0, wr);
    else exec_phase1_tx_loop_impl(sh, a, pa, p, 1, 1, 0, 0, wr);
}

static void exec_phase1_v65(V65Shared *sh, uint32_t a, PackedArena65 *pa) {
    const V65Workload *w = sh->w;
    uint32_t fgran = sh->filter_gran;
    uint32_t parent_idx = (a >= GNO_ADAPT65_GEN1_END) ? (1u + (a - GNO_ADAPT65_GEN1_END) / 2u) : a;
    const PackedArena65 *parent_pa = sh->gen1_pa[parent_idx];
    int p_quad = parent_pa->use_quad ? 1 : 0;

    uint64_t ipc_xor = 0, cap_faults = 0, ipc_chunks_skipped = 0;
    const int use_wave = (sh->cfg.wave_simd != 0u);
    double t_ipc = 0.0;

    if (a >= GNO_ADAPT65_GEN1_END) {
        double ti0 = now_us();
        for (Adapt65RingSeg *seg = sh->rings[a].head; seg; seg = seg->next) {
            for (uint32_t m = 0; m < seg->count; m++) {
                const GnoAdapt65IpcDesc *d = &seg->descs[m];
                const GnoAdapt65CapEntry *ce = &sh->caps[d->sender_asid][d->cap_id];
                if (ce->revoked || ce->gen_tag != d->gen_tag || !(ce->perms & GNO_ADAPT65_CAP_R)) {
                    cap_faults++;
                    continue;
                }
                uint64_t acc = 0;
                uint64_t key_hi = ((uint64_t)a << 48) | ((uint64_t)d->cap_id << 32);
                uint32_t pg = d->base_key >> 9;
                uint32_t off = d->base_key & 511u;
                const PackedArena65 *spa = sh->gen1_pa[d->sender_asid];
                int sq = spa->use_quad ? 1 : 0;
                uint64_t *sdv = (spa->dense_cnt != 0u) ? spa->dense_val_ptr[pg] : NULL;
                if (sdv != NULL) {
                    acc = xor_slice64_dispatch(key_hi, d->base_key, &sdv[off], use_wave);
                } else if (__builtin_expect(fgran == GNO_ADAPT65_FILTER_SECTOR64, 1)) {
                    uint32_t sbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 3)) & 0xFFULL);
                    const uint64_t *rp = &w->root_pages_flat[(size_t)pg << 9];
                    if (sbm == 0u) {
                        ipc_chunks_skipped += 8ULL;
                        acc = xor_slice64_dispatch(key_hi, d->base_key, &rp[off], use_wave);
                    } else {
                        for (uint32_t c = 0; c < 8u; c++) {
                            uint32_t coff = off + (c << 3);
                            uint32_t cbase = d->base_key + (c << 3);
                            if (!(sbm & (1u << c))) {
                                ipc_chunks_skipped++;
                                acc ^= xor_chunk8_dispatch(key_hi, cbase, &rp[coff], use_wave);
                            } else if (sq) {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 1)) v = rp[coff + j];
                                    acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 8u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 0)) v = rp[coff + j];
                                    acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                                }
                            }
                        }
                    }
                } else if (fgran == GNO_ADAPT65_FILTER_LINE128) {
                    uint32_t lbm = (uint32_t)((spa->sector_bm[pg] >> (off >> 4)) & 0xFULL);
                    const uint64_t *rp = &w->root_pages_flat[(size_t)pg << 9];
                    if (lbm == 0u) {
                        ipc_chunks_skipped += 4ULL;
                        acc = xor_slice64_dispatch(key_hi, d->base_key, &rp[off], use_wave);
                    } else {
                        for (uint32_t c = 0; c < 4u; c++) {
                            uint32_t coff = off + (c << 4);
                            uint32_t cbase = d->base_key + (c << 4);
                            if (!(lbm & (1u << c))) {
                                ipc_chunks_skipped++;
                                acc ^= xor_chunk8_dispatch(key_hi, cbase, &rp[coff], use_wave);
                                acc ^= xor_chunk8_dispatch(key_hi, cbase + 8u, &rp[coff + 8u], use_wave);
                            } else if (sq) {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 1)) v = rp[coff + j];
                                    acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                                }
                            } else {
                                for (uint32_t j = 0; j < 16u; j++) {
                                    uint64_t v = 0;
                                    if (!pa65_sparse_probe_impl(spa, cbase + j, &v, 0)) v = rp[coff + j];
                                    acc ^= mix64(key_hi | (uint64_t)(cbase + j)) ^ v;
                                }
                            }
                        }
                    }
                } else if (!(spa->page_dirty_bm[pg >> 6] & (1ULL << (pg & 63u)))) {
                    acc = xor_slice64_dispatch(key_hi, d->base_key, &w->root_pages_flat[(pg << 9) | off], use_wave);
                } else {
                    for (uint32_t j = 0; j < GNO_ADAPT65_SLICE_WORDS; j++) {
                        uint64_t v = sq
                            ? pa65_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_ADAPT65_FILTER_PAGE, 0, 1, 0)
                            : pa65_read_with_parent_impl(w, NULL, spa, d->base_key + j, GNO_ADAPT65_FILTER_PAGE, 0, 0, 0);
                        acc ^= mix64(key_hi | (uint64_t)(d->base_key + j)) ^ v;
                    }
                }
                ipc_xor ^= acc;
            }
        }
        t_ipc = now_us() - ti0;
    }

    uint32_t expected = predict_recs_v65(sh, a);
    uint32_t safe_exp = expected * 2u;
    uint32_t cap_writes = (w->p1_len[a] * 60u) / 100u + 64u;
    if (safe_exp > cap_writes) safe_exp = cap_writes;
    uint32_t use_quad = resolve_quad_v65(sh);
    if (sh->cfg.probe_step_mode == GNO_ADAPT65_PROBE_ADAPTIVE && use_quad) {
        sh->asid_adaptive_quad[a]++;
    }
    int gated_off = 0;
    int uu = resolve_union_v65(sh, &gated_off);
    if (gated_off) sh->asid_union_gated_off[a]++;
    int wr = (sh->cfg.wave_read_batch != 0u) ? 1 : 0;
    pa65_reset(pa, sh->cfg.hash_fn, safe_exp, resolve_promote_thresh_v65(sh, w->p1_len[a]), sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad);
    if (uu && fgran == GNO_ADAPT65_FILTER_SECTOR64) pa65_init_union_bm(pa, parent_pa);
    else pa->union_fast_hits = 0ULL;

    if (__builtin_expect(fgran == GNO_ADAPT65_FILTER_SECTOR64, 1)) {
        if (!use_quad) {
            if (uu && wr) exec_phase1_ll_s64_u1w1(sh, a, pa, parent_pa);
            else if (uu)  exec_phase1_ll_s64_u1w0(sh, a, pa, parent_pa);
            else if (wr)  exec_phase1_ll_s64_u0w1(sh, a, pa, parent_pa);
            else          exec_phase1_ll_s64_u0w0(sh, a, pa, parent_pa);
        } else if (!p_quad) {
            if (uu && wr) exec_phase1_ql_s64_u1w1(sh, a, pa, parent_pa);
            else if (uu)  exec_phase1_ql_s64_u1w0(sh, a, pa, parent_pa);
            else if (wr)  exec_phase1_ql_s64_u0w1(sh, a, pa, parent_pa);
            else          exec_phase1_ql_s64_u0w0(sh, a, pa, parent_pa);
        } else {
            exec_phase1_qq_s64(sh, a, pa, parent_pa, uu, wr);
        }
    } else {
        exec_phase1_gen(sh, a, pa, parent_pa, (int)use_quad, p_quad, wr);
    }
    sh->asid_union_fast_hits[a] += pa->union_fast_hits;

    sh->asid_ipc_xor[a] ^= ipc_xor;
    sh->asid_cap_faults[a] += cap_faults;
    sh->asid_filter_ipc_skips[a] += ipc_chunks_skipped;
    sh->asid_ipc_us[a] += t_ipc;
}

static void exec_dag_loop_v65(V65Shared *sh, PackedArena65 *pa) {
    const uint32_t total_tasks = 20u;
    while (1) {
        if (atomic_load_explicit(&sh->dag_done, memory_order_acquire) >= total_tasks) break;
        uint32_t head = atomic_load_explicit(&sh->dag_head, memory_order_acquire);
        uint32_t tail = atomic_load_explicit(&sh->dag_tail, memory_order_acquire);
        if (head >= tail) { sched_yield(); continue; }
        if (atomic_compare_exchange_weak_explicit(&sh->dag_head, &head, head + 1u,
                                                  memory_order_acq_rel, memory_order_relaxed)) {
            while (!atomic_load_explicit(&sh->dag_ready[head], memory_order_acquire)) {}
            uint32_t task = sh->dag_q[head];
            if (task & 0x100u) exec_phase0_v65(sh, task & 0xFFu);
            else exec_phase1_v65(sh, task, pa);
            atomic_fetch_add_explicit(&sh->dag_done, 1u, memory_order_release);
        }
    }
}

static inline __attribute__((always_inline)) void recover_asid_body_impl(
    V65Shared *sh, uint32_t a, PackedArena65 *arena, const PackedArena65 *parent_pa,
    const int is_quad, const int parent_quad, const int is_sec64
) {
    const V65Workload *w = sh->w;
    const Adapt65CkptChain *ch = &sh->chains[a];
    uint32_t fgran = sh->filter_gran;
    uint64_t promoted = 0, pass0_skipped = 0, rec_probes_skipped = 0, m4_fast_hits = 0;
    const int use_m4 = (sh->cfg.rec_m4_fast != 0u);
    const int use_wave = (sh->cfg.wave_simd != 0u);

    uint32_t rec_pt = arena->promote_thresh;
    int can_promote = (sh->cfg.pre_promote_rec && rec_pt < 512u &&
                       should_promote_v65(ch->max_pg_dirty_hint, ch->total_recs, ch->active_pages_hint,
                                          rec_pt, sh->cfg.skew_mult));

    if (!can_promote) {
        pass0_skipped = 1ULL;
    } else {
        uint16_t pg_cnt[GNO_ADAPT65_NUM_PAGES];
        memset(pg_cnt, 0, sizeof(pg_cnt));
        uint16_t touched_pgs[GNO_ADAPT65_NUM_PAGES];
        uint32_t touched_cnt = 0;
        if (ch->soa_mode) {
            const uint32_t *akeys = ch->arena->keys;
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const uint32_t *ks = &akeys[ch->segs[s].off];
                uint32_t len = ch->segs[s].len;
                for (uint32_t i = 0; i < len; i++) {
                    uint32_t pg = ks[i] >> 9;
                    if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                    pg_cnt[pg]++;
                }
            }
        } else {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const Adapt65CkptRec *recs = ch->segs[s].recs;
                uint32_t len = ch->segs[s].len;
                for (uint32_t i = 0; i < len; i++) {
                    uint32_t pg = recs[i].raw_key >> 9;
                    if (pg_cnt[pg] == 0u) touched_pgs[touched_cnt++] = (uint16_t)pg;
                    pg_cnt[pg]++;
                }
            }
        }
        for (uint32_t i = 0; i < touched_cnt; i++) {
            uint32_t pg = touched_pgs[i];
            if (should_promote_v65(pg_cnt[pg], ch->total_recs, touched_cnt, rec_pt, sh->cfg.skew_mult) &&
                arena->dense_cnt < GNO_ADAPT65_MAX_DENSE_POOL) {
                uint32_t idx = arena->dense_cnt;
                uint64_t *dvals = &arena->dense_vals[(size_t)idx << 9];
                pa65_copy_parent_page(dvals, pg, w, parent_pa);
                arena->emeta[pg].dense_idx_p1 = (uint16_t)(idx + 1u);
                arena->dense_val_ptr[pg] = dvals;
                arena->dense_bm[pg >> 6] |= (1ULL << (pg & 63u));
                arena->dense_list[arena->dense_cnt++] = (uint16_t)pg;
                promoted++;
            }
        }
    }

    if (ch->soa_mode) {
        const uint32_t *akeys = ch->arena->keys;
        const uint64_t *avals = ch->arena->vals;
        if (arena->dense_cnt == 0u) {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const uint32_t *ks = &akeys[ch->segs[s].off];
                const uint64_t *vs = &avals[ch->segs[s].off];
                uint32_t len = ch->segs[s].len;
                for (uint32_t i = 0; i < len; i++) {
                    pa65_rec_put_impl(arena, ks[i], vs[i], fgran, is_quad, is_sec64);
                }
            }
        } else {
            for (uint32_t s = 0; s < ch->num_segs; s++) {
                const uint32_t *ks = &akeys[ch->segs[s].off];
                const uint64_t *vs = &avals[ch->segs[s].off];
                uint32_t len = ch->segs[s].len;
                for (uint32_t i = 0; i < len; i++) {
                    uint32_t rk = ks[i];
                    uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                    if (di != 0u) arena->dense_vals[((size_t)(di - 1u) << 9) | (rk & 511u)] = vs[i];
                    else pa65_rec_put_impl(arena, rk, vs[i], fgran, is_quad, is_sec64);
                }
            }
        }
    } else if (arena->dense_cnt == 0u) {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Adapt65CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                pa65_rec_put_impl(arena, recs[i].raw_key, recs[i].val, fgran, is_quad, is_sec64);
            }
        }
    } else {
        for (uint32_t s = 0; s < ch->num_segs; s++) {
            const Adapt65CkptRec *recs = ch->segs[s].recs;
            uint32_t len = ch->segs[s].len;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t rk = recs[i].raw_key;
                uint32_t di = arena->emeta[rk >> 9].dense_idx_p1;
                if (di != 0u) arena->dense_vals[((size_t)(di - 1u) << 9) | (rk & 511u)] = recs[i].val;
                else pa65_rec_put_impl(arena, rk, recs[i].val, fgran, is_quad, is_sec64);
            }
        }
    }

    uint64_t rxor = 0;
    uint32_t shift = is_sec64 ? 3u : 4u;
    for (uint32_t blk = 0; blk < (GNO_ADAPT65_NUM_PAGES / 64u); blk++) {
        uint64_t a_dbm = arena->dense_bm[blk];
        uint64_t a_sbm = arena->page_dirty_bm[blk];
        uint64_t p_dbm = parent_pa->dense_bm[blk];
        uint64_t p_sbm = parent_pa->page_dirty_bm[blk];
        uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;
        uint32_t base_p = blk << 6;
        if (any_bm == 0ULL) {
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t p = base_p + k;
                rxor ^= rec_page_samples_dispatch(a, p, &w->root_pages_flat[(size_t)p << 9], use_wave);
            }
            continue;
        }
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t p = base_p + k;
            uint64_t bit = 1ULL << k;
            if (!(any_bm & bit)) {
                rxor ^= rec_page_samples_dispatch(a, p, &w->root_pages_flat[(size_t)p << 9], use_wave);
            } else if (a_dbm & bit) {
                const uint64_t *dpv = arena->dense_val_ptr[p];
                rxor ^= rec_page_samples_dispatch(a, p, dpv, use_wave);
            } else {
                uint64_t asbm = (a_sbm & bit) ? ((is_sec64 || fgran != GNO_ADAPT65_FILTER_PAGE) ? arena->sector_bm[p] : ~0ULL) : 0ULL;
                int p_is_dense = (p_dbm & bit) ? 1 : 0;
                uint64_t psbm = (!p_is_dense && (p_sbm & bit)) ? ((is_sec64 || fgran != GNO_ADAPT65_FILTER_PAGE) ? parent_pa->sector_bm[p] : ~0ULL) : 0ULL;
                const uint64_t *base_ptr = p_is_dense ? parent_pa->dense_val_ptr[p] : &w->root_pages_flat[(size_t)p << 9];
                if (use_m4) {
                    uint32_t o0 = (p * 37u + a * 17u) & 511u;
                    uint32_t o1 = (o0 + 113u) & 511u;
                    uint32_t o2 = (o0 + 226u) & 511u;
                    uint32_t o3 = (o0 + 339u) & 511u;
                    uint64_t m4 = (1ULL << (o0 >> shift)) | (1ULL << (o1 >> shift))
                                | (1ULL << (o2 >> shift)) | (1ULL << (o3 >> shift));
                    if (((asbm | psbm) & m4) == 0ULL) {
                        rxor ^= rec_page_samples_dispatch(a, p, base_ptr, use_wave);
                        if (a_sbm & bit) rec_probes_skipped += 4ULL;
                        if (!p_is_dense && (p_sbm & bit)) rec_probes_skipped += 4ULL;
                        m4_fast_hits++;
                        continue;
                    }
                }
                for (uint32_t s = 0; s < 4u; s++) {
                    uint32_t off = (p * 37u + s * 113u + a * 17u) & 511u;
                    uint32_t rk = (p << 9) | off;
                    uint64_t sbit = 1ULL << (off >> shift);
                    uint64_t v = 0;
                    int found = 0;
                    if (asbm & sbit) {
                        found = pa65_sparse_probe_impl(arena, rk, &v, is_quad);
                    } else if (a_sbm & bit) {
                        rec_probes_skipped++;
                    }
                    if (!found) {
                        if (p_is_dense) {
                            v = base_ptr[off];
                        } else if (psbm & sbit) {
                            if (!pa65_sparse_probe_impl(parent_pa, rk, &v, parent_quad)) v = base_ptr[off];
                        } else {
                            if (p_sbm & bit) rec_probes_skipped++;
                            v = base_ptr[off];
                        }
                    }
                    rxor ^= mix64(((uint64_t)a << 32) | rk) ^ v;
                }
            }
        }
    }

    sh->asid_rec_xor[a] = rxor;
    sh->asid_rec_promoted[a] = promoted;
    sh->asid_pass0_skips[a] = pass0_skipped;
    sh->asid_filter_rec_skips[a] = rec_probes_skipped;
    sh->asid_rec_m4_hits[a] = m4_fast_hits;
}

static __attribute__((noinline)) void recover_asid_ll_s64(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p) {
    recover_asid_body_impl(sh, a, ar, p, 0, 0, 1);
}
static __attribute__((noinline)) void recover_asid_ql_s64(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p) {
    recover_asid_body_impl(sh, a, ar, p, 1, 0, 1);
}
static __attribute__((noinline)) void recover_asid_qq_s64(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p) {
    recover_asid_body_impl(sh, a, ar, p, 1, 1, 1);
}
static __attribute__((noinline)) void recover_asid_gen(V65Shared *sh, uint32_t a, PackedArena65 *ar, const PackedArena65 *p, int q, int pq) {
    if (!q) recover_asid_body_impl(sh, a, ar, p, 0, 0, 0);
    else if (!pq) recover_asid_body_impl(sh, a, ar, p, 1, 0, 0);
    else recover_asid_body_impl(sh, a, ar, p, 1, 1, 0);
}

static void recover_asid_v65(V65Shared *sh, uint32_t a, PackedArena65 *arena) {
    uint32_t parent_idx = (a >= GNO_ADAPT65_GEN1_END) ? (1u + (a - GNO_ADAPT65_GEN1_END) / 2u) : a;
    const PackedArena65 *parent_pa = sh->gen1_pa[parent_idx];
    uint32_t use_quad = resolve_quad_v65(sh);
    if (sh->cfg.probe_step_mode == GNO_ADAPT65_PROBE_ADAPTIVE && use_quad) {
        sh->asid_adaptive_quad[a]++;
    }
    pa65_reset(arena, sh->cfg.hash_fn, sh->chains[a].total_recs, resolve_promote_thresh_v65(sh, sh->w->p1_len[a]),
               sh->cfg.skew_mult, sh->cfg.load_factor_pct, use_quad);

    if (__builtin_expect(sh->filter_gran == GNO_ADAPT65_FILTER_SECTOR64, 1)) {
        if (!use_quad) recover_asid_ll_s64(sh, a, arena, parent_pa);
        else if (!parent_pa->use_quad) recover_asid_ql_s64(sh, a, arena, parent_pa);
        else recover_asid_qq_s64(sh, a, arena, parent_pa);
    } else {
        recover_asid_gen(sh, a, arena, parent_pa, (int)use_quad, parent_pa->use_quad ? 1 : 0);
    }
}

typedef struct {
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    pthread_t        threads[GNO_ADAPT65_MAX_WORKERS];
    PackedArena65    gen1_bank[GNO_ADAPT65_GEN1_END];
    PackedArena65    worker_arenas[GNO_ADAPT65_MAX_WORKERS];
    Adapt65CkptArena  ckpt_arenas[GNO_ADAPT65_NUM_ASIDS];
    uint32_t         n_spawned;
    int              initialized;
    _Atomic int      shutdown;
    _Atomic uint64_t job_epoch;
    _Atomic uint32_t job_kind;
    _Atomic uint32_t active_workers;
    _Atomic uint32_t workers_done;
    V65Shared       *cur_sh;
} GnoAdapt65Pool;

static GnoAdapt65Pool g_pool65;

static void *persistent_worker_v65(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint64_t last_epoch = 0;
    while (1) {
        uint64_t ep = atomic_load_explicit(&g_pool65.job_epoch, memory_order_acquire);
        if (ep == last_epoch) {
            for (int spin = 0; spin < 4000; spin++) {
                ep = atomic_load_explicit(&g_pool65.job_epoch, memory_order_acquire);
                if (ep != last_epoch || atomic_load_explicit(&g_pool65.shutdown, memory_order_acquire)) break;
            }
            if (ep == last_epoch) {
                pthread_mutex_lock(&g_pool65.mu);
                while ((ep = atomic_load_explicit(&g_pool65.job_epoch, memory_order_acquire)) == last_epoch &&
                       !atomic_load_explicit(&g_pool65.shutdown, memory_order_acquire)) {
                    pthread_cond_wait(&g_pool65.cv, &g_pool65.mu);
                }
                pthread_mutex_unlock(&g_pool65.mu);
            }
        }
        if (atomic_load_explicit(&g_pool65.shutdown, memory_order_acquire)) break;
        last_epoch = ep;

        uint32_t aw = atomic_load_explicit(&g_pool65.active_workers, memory_order_acquire);
        if (tid < aw) {
            V65Shared *sh = g_pool65.cur_sh;
            uint32_t kind = atomic_load_explicit(&g_pool65.job_kind, memory_order_acquire);
            if (kind == 1u) {
                exec_dag_loop_v65(sh, &g_pool65.worker_arenas[tid]);
            } else if (kind == 2u) {
                while (1) {
                    uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                    if (a >= GNO_ADAPT65_NUM_ASIDS) break;
                    recover_asid_v65(sh, a, &g_pool65.worker_arenas[tid]);
                }
            }
            atomic_fetch_add_explicit(&g_pool65.workers_done, 1u, memory_order_release);
        }
    }
    return NULL;
}

static void pool65_ensure(uint32_t workers) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_ADAPT65_MAX_WORKERS) workers = GNO_ADAPT65_MAX_WORKERS;
    if (!g_pool65.initialized) {
        memset(&g_pool65, 0, sizeof(g_pool65));
        pthread_mutex_init(&g_pool65.mu, NULL);
        pthread_cond_init(&g_pool65.cv, NULL);
        for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) pa65_init(&g_pool65.gen1_bank[a]);
        for (uint32_t a = 1; a < GNO_ADAPT65_NUM_ASIDS; a++) adapt65_ckpt_arena_init(&g_pool65.ckpt_arenas[a], 32768u);
        pa65_init(&g_pool65.worker_arenas[0]);
        g_pool65.n_spawned = 1u;
        g_pool65.initialized = 1;
    }
    while (g_pool65.n_spawned < workers) {
        uint32_t tid = g_pool65.n_spawned;
        pa65_init(&g_pool65.worker_arenas[tid]);
        pthread_create(&g_pool65.threads[tid], NULL, persistent_worker_v65, (void *)(uintptr_t)tid);
        g_pool65.n_spawned++;
    }
}

void gno_v65_pool_shutdown(void) {
    if (!g_pool65.initialized) return;
    pthread_mutex_lock(&g_pool65.mu);
    atomic_store_explicit(&g_pool65.shutdown, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool65.cv);
    pthread_mutex_unlock(&g_pool65.mu);
    for (uint32_t t = 1; t < g_pool65.n_spawned; t++) {
        pthread_join(g_pool65.threads[t], NULL);
        pa65_free(&g_pool65.worker_arenas[t]);
    }
    pa65_free(&g_pool65.worker_arenas[0]);
    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) pa65_free(&g_pool65.gen1_bank[a]);
    for (uint32_t a = 1; a < GNO_ADAPT65_NUM_ASIDS; a++) adapt65_ckpt_arena_free(&g_pool65.ckpt_arenas[a]);
    pthread_cond_destroy(&g_pool65.cv);
    pthread_mutex_destroy(&g_pool65.mu);
    g_pool65.initialized = 0;
    g_pool65.n_spawned = 0;
}

static void pool65_dispatch(V65Shared *sh, uint32_t workers, uint32_t kind) {
    if (workers <= 1u) {
        if (kind == 1u) {
            exec_dag_loop_v65(sh, &g_pool65.worker_arenas[0]);
        } else {
            while (1) {
                uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                if (a >= GNO_ADAPT65_NUM_ASIDS) break;
                recover_asid_v65(sh, a, &g_pool65.worker_arenas[0]);
            }
        }
        return;
    }
    g_pool65.cur_sh = sh;
    atomic_store_explicit(&g_pool65.job_kind, kind, memory_order_relaxed);
    atomic_store_explicit(&g_pool65.active_workers, workers, memory_order_relaxed);
    atomic_store_explicit(&g_pool65.workers_done, 0u, memory_order_release);

    pthread_mutex_lock(&g_pool65.mu);
    atomic_fetch_add_explicit(&g_pool65.job_epoch, 1ULL, memory_order_release);
    pthread_cond_broadcast(&g_pool65.cv);
    pthread_mutex_unlock(&g_pool65.mu);

    if (kind == 1u) {
        exec_dag_loop_v65(sh, &g_pool65.worker_arenas[0]);
    } else {
        while (1) {
            uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
            if (a >= GNO_ADAPT65_NUM_ASIDS) break;
            recover_asid_v65(sh, a, &g_pool65.worker_arenas[0]);
        }
    }
    uint32_t need = workers - 1u;
    uint32_t spins = 0;
    while (atomic_load_explicit(&g_pool65.workers_done, memory_order_acquire) < need) {
        if (++spins > 2048u) { sched_yield(); spins = 0; }
    }
}

static void run_v65_kernel(const V65Workload *w, const GnoAdapt65Config *cfg, uint32_t mode,
                           uint32_t workers, GnoAdapt65BenchResult *res) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_ADAPT65_MAX_WORKERS) workers = GNO_ADAPT65_MAX_WORKERS;
    pool65_ensure(workers);

    uint64_t sparse_resets_before = 0, wraps_before = 0, overflows_before = 0;
    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) {
        sparse_resets_before += g_pool65.gen1_bank[a].sparse_resets;
        wraps_before += g_pool65.gen1_bank[a].gen_wraps;
        overflows_before += g_pool65.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_before += g_pool65.worker_arenas[t].sparse_resets;
        wraps_before += g_pool65.worker_arenas[t].gen_wraps;
        overflows_before += g_pool65.worker_arenas[t].bucket_overflows;
    }

    double t0 = now_us();
    V65Shared *sh = (V65Shared *)calloc(1, sizeof(V65Shared));
    sh->w = w;
    sh->cfg = *cfg;
    sh->mode = mode;
    sh->filter_gran = cfg->filter_gran;
    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) sh->gen1_pa[a] = &g_pool65.gen1_bank[a];
    for (uint32_t a = 1; a < GNO_ADAPT65_NUM_ASIDS; a++) {
        sh->chains[a].soa_mode = (cfg->soa_ckpt != 0u) ? 1u : 0u;
        sh->chains[a].arena = (cfg->soa_ckpt != 0u) ? &g_pool65.ckpt_arenas[a] : NULL;
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_ADAPT65_TX_BATCH - 1u) / GNO_ADAPT65_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) {
        sh->caps[a] = (GnoAdapt65CapEntry *)malloc(max_caps * sizeof(GnoAdapt65CapEntry));
    }
    for (uint32_t c = GNO_ADAPT65_GEN1_END; c < GNO_ADAPT65_NUM_ASIDS; c++) {
        adapt65_ring_init(&sh->rings[c], cfg->ipc_ring_bits);
    }
    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) {
        dag_enqueue_v65(sh, 0x100u | a);
    }

    pool65_dispatch(sh, workers, 1u);

    double tr0 = now_us();
    atomic_store_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
    pool65_dispatch(sh, workers, 2u);
    double t_rec = now_us() - tr0;

    uint64_t read_xor = 0, ipc_xor = 0, rec_xor = 0, faults = 0, cap_faults = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t prom_ex = 0, prom_rec = 0, pass0_skips = 0;
    uint64_t ipc_skips = 0, rec_skips = 0, m4_hits = 0, slot_undos = 0, adapt_quad = 0;
    uint64_t retained_b = 0, written_b = 0, compactions = 0, ckpt_allocs = 0, union_hits = 0, union_gated = 0, wr_flushes = 0;
    uint64_t rec_stride_b = (cfg->soa_ckpt != 0u) ? 12ULL : 16ULL;
    double t_ipc = 0.0, t_ckpt = 0.0;

    for (uint32_t a = 1; a < GNO_ADAPT65_NUM_ASIDS; a++) {
        read_xor ^= sh->asid_read_xor[a];
        ipc_xor ^= sh->asid_ipc_xor[a];
        rec_xor ^= sh->asid_rec_xor[a];
        faults += sh->asid_faults[a];
        cap_faults += sh->asid_cap_faults[a];
        comm_w += sh->asid_comm_w[a];
        abort_w += sh->asid_abort_w[a];
        ipc_comm += sh->asid_ipc_comm[a];
        ipc_abort += sh->asid_ipc_abort[a];
        prom_ex += sh->asid_exec_promoted[a];
        prom_rec += sh->asid_rec_promoted[a];
        pass0_skips += sh->asid_pass0_skips[a];
        ipc_skips += sh->asid_filter_ipc_skips[a];
        rec_skips += sh->asid_filter_rec_skips[a];
        m4_hits += sh->asid_rec_m4_hits[a];
        slot_undos += sh->asid_slot_undos[a];
        adapt_quad += sh->asid_adaptive_quad[a];
        union_hits += sh->asid_union_fast_hits[a];
        union_gated += sh->asid_union_gated_off[a];
        wr_flushes += sh->asid_wave_read_flushes[a];
        retained_b += (uint64_t)sh->chains[a].total_recs * rec_stride_b;
        ckpt_allocs += sh->chains[a].alloc_calls;
        written_b += sh->chains[a].written_bytes;
        compactions += sh->chains[a].compactions;
        t_ipc += sh->asid_ipc_us[a];
        t_ckpt += sh->asid_ckpt_us[a];
        adapt65_ckpt_free(&sh->chains[a]);
    }
    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) free(sh->caps[a]);
    for (uint32_t c = GNO_ADAPT65_GEN1_END; c < GNO_ADAPT65_NUM_ASIDS; c++) adapt65_ring_free(&sh->rings[c]);
    free(sh);

    uint64_t sparse_resets_after = 0, wraps_after = 0, overflows_after = 0;
    for (uint32_t a = 1; a < GNO_ADAPT65_GEN1_END; a++) {
        sparse_resets_after += g_pool65.gen1_bank[a].sparse_resets;
        wraps_after += g_pool65.gen1_bank[a].gen_wraps;
        overflows_after += g_pool65.gen1_bank[a].bucket_overflows;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_after += g_pool65.worker_arenas[t].sparse_resets;
        wraps_after += g_pool65.worker_arenas[t].gen_wraps;
        overflows_after += g_pool65.worker_arenas[t].bucket_overflows;
    }

    double elapsed = now_us() - t0;
    double ipc_norm = t_ipc / (double)workers;
    double ckpt_norm = t_ckpt / (double)workers;
    double exec_only = elapsed - t_rec - ipc_norm - ckpt_norm;
    if (exec_only < 0.0) exec_only = 0.0;

    memset(res, 0, sizeof(*res));
    res->mode = mode;
    res->workers_used = workers;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->elapsed_us = elapsed;
    res->exec_us = exec_only;
    res->ipc_us = ipc_norm;
    res->ckpt_us = ckpt_norm;
    res->recover_us = t_rec;
    res->m_ops_per_sec = (elapsed > 0.0) ? ((double)w->n_ops / elapsed) : 0.0;
    res->read_xor_64 = read_xor;
    res->ipc_xor_64 = ipc_xor;
    res->recovered_xor_64 = rec_xor;
    res->retained_bytes = retained_b;
    res->written_bytes = written_b;
    res->ipc_payload_copied_bytes = 0ULL;
    res->pages_promoted_exec = prom_ex;
    res->pages_promoted_rec = prom_rec;
    res->rec_pass0_skips = pass0_skips;
    res->filter_ipc_chunks_skipped = ipc_skips;
    res->filter_rec_probes_skipped = rec_skips;
    res->rec_m4_fast_hits = m4_hits;
    res->slot_direct_undos = slot_undos;
    res->sparse_resets = sparse_resets_after - sparse_resets_before;
    res->gen_wraps = wraps_after - wraps_before;
    res->bucket_overflows = overflows_after - overflows_before;
    res->adaptive_quad_selected = adapt_quad;
    res->ipc_msgs_committed = ipc_comm;
    res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_faults;
    res->compactions = compactions;
    res->ckpt_alloc_calls = ckpt_allocs;
    res->union_read_fast_hits = union_hits;
    res->union_gated_off = union_gated;
    res->wave_read_flushes = wr_flushes;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    res->avx512_wave_active = (cfg->wave_simd != 0u) ? 1u : 0u;
#else
    res->avx512_wave_active = 0u;
#endif
    res->fault_cnt = faults;
    res->committed_writes = comm_w;
    res->aborted_writes = abort_w;
}

int gno_v65_run_adapt_bench(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                            uint32_t seed, const GnoAdapt65Config *cfg, GnoAdapt65BenchResult *out) {
    V65Workload w;
    build_workload_v65(&w, n_ops, regime, seed);
    if (mode == GNO_ADAPT65_MODE_POSIX) {
        run_posix_v65(&w, out);
    } else {
        run_v65_kernel(&w, cfg, mode, workers, out);
    }
    free_workload_v65(&w);
    return 0;
}
