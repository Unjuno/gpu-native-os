#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v74.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_V74_HAS_AVX512DQ 1
#else
#define GNO_V74_HAS_AVX512DQ 0
#endif

#define UNMAPPED_F 0xFFFFFFFFU

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t fnv1a_step(uint64_t h, uint64_t v) {
    return (h ^ v) * 0x100000001b3ULL;
}

static inline uint64_t mix64_scalar(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#if GNO_V74_HAS_AVX512DQ
static inline __m512i mix64_avx512(__m512i z) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xbf58476d1ce4e5b9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94d049bb133111ebULL);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    return _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
}
#endif

/* -------------------------------------------------------------------------
 * Per-ASID Commutative Reordering + Maximal GL_2(Z/2^64Z) Affine Collapse
 * ------------------------------------------------------------------------- */
static uint32_t compile_per_asid_collapse(
    const GnoV74Inst *prog, uint32_t len, GnoV74Inst *out, int32_t mutant_id
) {
    int has_p[GNO_V74_NUM_ASIDS] = {0, 0, 0, 0};
    uint64_t pA[GNO_V74_NUM_ASIDS] = {1ULL, 1ULL, 1ULL, 1ULL};
    uint64_t pB[GNO_V74_NUM_ASIDS] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint32_t n = 0;

    for (uint32_t i = 0; i < len; ++i) {
        GnoV74Inst inst = prog[i];
        uint8_t a = inst.asid & 3U;
        if (inst.opcode == GNO_V74_OP_AFFINE) {
            if (!has_p[a]) {
                pA[a] = inst.a; pB[a] = inst.b; has_p[a] = 1;
            } else {
                if (mutant_id == GNO_V74_MUTANT_BAD_AFFINE_COMPOSE) {
                    pB[a] = pA[a] * inst.b + pB[a]; /* wrong order */
                } else {
                    pB[a] = inst.a * pB[a] + inst.b;
                }
                pA[a] = inst.a * pA[a];
            }
        } else {
            if (has_p[a]) {
                GnoV74Inst f = {GNO_V74_OP_AFFINE, a, 0, 0, pA[a], pB[a]};
                out[n++] = f;
                has_p[a] = 0; pA[a] = 1ULL; pB[a] = 0ULL;
            }
            out[n++] = inst;
        }
    }
    for (uint8_t a = 0; a < GNO_V74_NUM_ASIDS; ++a) {
        if (has_p[a]) {
            GnoV74Inst f = {GNO_V74_OP_AFFINE, a, 0, 0, pA[a], pB[a]};
            out[n++] = f;
        }
    }
    return n;
}

static inline void apply_page_ops(
    uint64_t *page, const GnoV74Inst *ir, uint32_t ir_len, uint8_t asid, int use_simd, int32_t mutant_id
) {
    uint32_t i = 0;
#if GNO_V74_HAS_AVX512DQ
    if (use_simd) {
        for (; i + 8U <= GNO_V74_PAGE_WORDS; i += 8U) {
            __m512i x = _mm512_loadu_si512((const void *)(page + i));
            for (uint32_t k = 0; k < ir_len; ++k) {
                if (ir[k].asid != asid) continue;
                if (ir[k].opcode == GNO_V74_OP_AFFINE) {
                    __m512i va = _mm512_set1_epi64((long long)ir[k].a);
                    __m512i vb = _mm512_set1_epi64((long long)ir[k].b);
                    x = _mm512_add_epi64(_mm512_mullo_epi64(x, va), vb);
                } else {
                    __m512i vb = _mm512_set1_epi64((long long)ir[k].b);
                    x = mix64_avx512(_mm512_xor_si512(x, vb));
                }
            }
            _mm512_storeu_si512((void *)(page + i), x);
        }
        if (mutant_id == GNO_V74_MUTANT_BAD_SIMD_LANE) page[7] ^= 1ULL;
        return;
    }
#else
    if (use_simd && mutant_id == GNO_V74_MUTANT_BAD_SIMD_LANE) {
        page[7] ^= 1ULL;
    }
#endif
    for (; i < GNO_V74_PAGE_WORDS; ++i) {
        uint64_t x = page[i];
        for (uint32_t k = 0; k < ir_len; ++k) {
            if (ir[k].asid != asid) continue;
            if (ir[k].opcode == GNO_V74_OP_AFFINE) x = x * ir[k].a + ir[k].b;
            else x = mix64_scalar(x ^ ir[k].b);
        }
        page[i] = x;
    }
}

/* -------------------------------------------------------------------------
 * Sparse CoW Page-Table Tick Executor vs Flat Dense Tick Executor
 * ------------------------------------------------------------------------- */
typedef struct {
    int use_sparse;
    int use_simd;
    int32_t mutant_id;
    uint32_t ap_per_asid;
    const uint32_t *active_pages;
    const GnoV74Inst *ir;
    uint32_t ir_len;

    /* Flat VM buffers */
    uint64_t *flat_live;
    uint64_t *flat_snap;

    /* Sparse CoW VM buffers */
    uint32_t live_dir[GNO_V74_TOTAL_PAGES];
    uint32_t snap_dir[GNO_V74_TOTAL_PAGES];
    uint8_t  cow_flag[GNO_V74_TOTAL_PAGES];
    uint64_t *slab;
    uint32_t slab_top;
    uint32_t slab_cap;
    uint32_t peak_frames;
    uint32_t faults_trapped;
} UnifiedVmState;

static void exec_one_tick(UnifiedVmState *vm, int32_t fault_asid) {
    if (!vm->use_sparse) {
        /* Dense flat: snapshot full 512 KiB every tick */
        memcpy(vm->flat_snap, vm->flat_live, (size_t)GNO_V74_TOTAL_WORDS * sizeof(uint64_t));
        for (uint32_t a = 0; a < GNO_V74_NUM_ASIDS; ++a) {
            const uint32_t *ap = vm->active_pages + (size_t)a * vm->ap_per_asid;
            for (uint32_t j = 0; j < vm->ap_per_asid; ++j) {
                uint32_t gp = a * GNO_V74_PAGES_PER_ASID + ap[j];
                uint64_t *page = vm->flat_live + (size_t)gp * GNO_V74_PAGE_WORDS;
                apply_page_ops(page, vm->ir, vm->ir_len, (uint8_t)a, vm->use_simd, vm->mutant_id);
            }
        }
        if (fault_asid >= 0) {
            vm->faults_trapped++;
            size_t off = (size_t)fault_asid * GNO_V74_WORDS_PER_ASID;
            memcpy(vm->flat_live + off, vm->flat_snap + off, (size_t)GNO_V74_WORDS_PER_ASID * sizeof(uint64_t));
        }
        return;
    }

    /* Sparse CoW VM: Zero-copy 4 KiB pointer snapshot */
    memcpy(vm->snap_dir, vm->live_dir, sizeof(vm->live_dir));
    uint32_t saved_top = vm->slab_top;
    for (uint32_t p = 0; p < GNO_V74_TOTAL_PAGES; ++p) {
        vm->cow_flag[p] = (vm->live_dir[p] != UNMAPPED_F) ? 1U : 0U;
    }

    for (uint32_t a = 0; a < GNO_V74_NUM_ASIDS; ++a) {
        const uint32_t *ap = vm->active_pages + (size_t)a * vm->ap_per_asid;
        for (uint32_t j = 0; j < vm->ap_per_asid; ++j) {
            uint32_t gp = a * GNO_V74_PAGES_PER_ASID + ap[j];
            uint32_t f = vm->live_dir[gp];
            uint64_t *page = NULL;
            if (f == UNMAPPED_F) {
                f = vm->slab_top++;
                page = vm->slab + (size_t)f * GNO_V74_PAGE_WORDS;
                memset(page, 0, GNO_V74_PAGE_WORDS * sizeof(uint64_t));
                vm->live_dir[gp] = f;
                vm->cow_flag[gp] = 0;
            } else if (vm->cow_flag[gp] && vm->mutant_id != GNO_V74_MUTANT_COW_LEAK) {
                uint32_t nf = vm->slab_top++;
                page = vm->slab + (size_t)nf * GNO_V74_PAGE_WORDS;
                memcpy(page, vm->slab + (size_t)f * GNO_V74_PAGE_WORDS, GNO_V74_PAGE_WORDS * sizeof(uint64_t));
                vm->live_dir[gp] = nf;
                vm->cow_flag[gp] = 0;
            } else {
                page = vm->slab + (size_t)f * GNO_V74_PAGE_WORDS;
            }
            apply_page_ops(page, vm->ir, vm->ir_len, (uint8_t)a, vm->use_simd, vm->mutant_id);
        }
    }

    if (vm->slab_top > vm->peak_frames) vm->peak_frames = vm->slab_top;

    if (fault_asid >= 0) {
        vm->faults_trapped++;
        if (vm->mutant_id != GNO_V74_MUTANT_SKIP_TX_ROLLBACK) {
            /* O(1)-data pointer rollback for faulting ASID only! */
            uint32_t p0 = (uint32_t)fault_asid * GNO_V74_PAGES_PER_ASID;
            memcpy(vm->live_dir + p0, vm->snap_dir + p0, GNO_V74_PAGES_PER_ASID * sizeof(uint32_t));
        }
    }

    /* Permutation-safe in-place compaction at tick commit boundary so slab stays O(active_pages) */
    uint32_t owner[GNO_V74_TOTAL_PAGES * 2U];
    for (uint32_t i = 0; i < vm->slab_top; ++i) owner[i] = UNMAPPED_F;
    for (uint32_t p = 0; p < GNO_V74_TOTAL_PAGES; ++p) {
        uint32_t f = vm->live_dir[p];
        if (f != UNMAPPED_F) owner[f] = p;
    }
    uint64_t tmp_page[GNO_V74_PAGE_WORDS];
    uint32_t new_top = 0;
    for (uint32_t p = 0; p < GNO_V74_TOTAL_PAGES; ++p) {
        uint32_t f = vm->live_dir[p];
        if (f != UNMAPPED_F) {
            if (f != new_top) {
                uint32_t occ = owner[new_top];
                if (occ != UNMAPPED_F) {
                    memcpy(tmp_page, vm->slab + (size_t)new_top * GNO_V74_PAGE_WORDS,
                           GNO_V74_PAGE_WORDS * sizeof(uint64_t));
                    memcpy(vm->slab + (size_t)new_top * GNO_V74_PAGE_WORDS,
                           vm->slab + (size_t)f * GNO_V74_PAGE_WORDS,
                           GNO_V74_PAGE_WORDS * sizeof(uint64_t));
                    memcpy(vm->slab + (size_t)f * GNO_V74_PAGE_WORDS, tmp_page,
                           GNO_V74_PAGE_WORDS * sizeof(uint64_t));
                    vm->live_dir[occ] = f;
                    owner[f] = occ;
                } else {
                    memcpy(vm->slab + (size_t)new_top * GNO_V74_PAGE_WORDS,
                           vm->slab + (size_t)f * GNO_V74_PAGE_WORDS,
                           GNO_V74_PAGE_WORDS * sizeof(uint64_t));
                    owner[f] = UNMAPPED_F;
                }
                vm->live_dir[p] = new_top;
                owner[new_top] = p;
            }
            new_top++;
        }
    }
    (void)saved_top;
    vm->slab_top = new_top;
}

/* Host-device dispatch thread for minimal-CPU stages (S0, S1, S2) */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_go, cv_done;
    int has_job, stop;
    UnifiedVmState *vm;
    int32_t fault_asid;
} HostLoopCtx;

static void *host_worker_fn(void *arg) {
    HostLoopCtx *c = (HostLoopCtx *)arg;
    pthread_mutex_lock(&c->mu);
    for (;;) {
        while (!c->has_job && !c->stop) pthread_cond_wait(&c->cv_go, &c->mu);
        if (c->stop) break;
        exec_one_tick(c->vm, c->fault_asid);
        c->has_job = 0;
        pthread_cond_signal(&c->cv_done);
    }
    pthread_mutex_unlock(&c->mu);
    return NULL;
}

static uint64_t hash_vm(const UnifiedVmState *vm) {
    uint64_t h = 0xcbf29ce484222325ULL;
    if (!vm->use_sparse) {
        for (uint32_t i = 0; i < GNO_V74_TOTAL_WORDS; ++i) h = fnv1a_step(h, vm->flat_live[i]);
        return h;
    }
    for (uint32_t p = 0; p < GNO_V74_TOTAL_PAGES; ++p) {
        uint32_t f = vm->live_dir[p];
        if (f == UNMAPPED_F) {
            for (uint32_t o = 0; o < GNO_V74_PAGE_WORDS; ++o) h = fnv1a_step(h, 0ULL);
        } else {
            const uint64_t *fr = vm->slab + (size_t)f * GNO_V74_PAGE_WORDS;
            for (uint32_t o = 0; o < GNO_V74_PAGE_WORDS; ++o) h = fnv1a_step(h, fr[o]);
        }
    }
    return h;
}

int gno_v74_run_unified_os(
    const GnoV74OsDesc *desc,
    const GnoV74Inst *tick_prog,
    uint32_t prog_len,
    const uint32_t *active_pages,
    int32_t stage,
    int32_t mutant_id,
    GnoV74Stats *out_stats
) {
    if (!desc || !tick_prog || !active_pages || !out_stats || prog_len == 0) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    UnifiedVmState vm;
    memset(&vm, 0, sizeof(vm));
    vm.use_sparse = (stage >= GNO_V74_STAGE_S1_SPARSE_COW) ? 1 : 0;
    vm.use_simd = (stage >= GNO_V74_STAGE_S4_UNIFIED_AVX512) ? 1 : 0;
    vm.mutant_id = mutant_id;
    vm.ap_per_asid = desc->active_pages_per_asid;
    vm.active_pages = active_pages;

    GnoV74Inst *ir_buf = (GnoV74Inst *)malloc((size_t)(prog_len + 8U) * sizeof(GnoV74Inst));
    if (!ir_buf) return -2;

    if (!vm.use_sparse) {
        vm.flat_live = (uint64_t *)calloc(GNO_V74_TOTAL_WORDS, sizeof(uint64_t));
        vm.flat_snap = (uint64_t *)malloc((size_t)GNO_V74_TOTAL_WORDS * sizeof(uint64_t));
        if (!vm.flat_live || !vm.flat_snap) { free(ir_buf); free(vm.flat_live); free(vm.flat_snap); return -2; }
    } else {
        vm.slab_cap = 2U * GNO_V74_TOTAL_PAGES;
        vm.slab = (uint64_t *)malloc((size_t)vm.slab_cap * GNO_V74_PAGE_WORDS * sizeof(uint64_t));
        if (!vm.slab) { free(ir_buf); return -2; }
        for (uint32_t p = 0; p < GNO_V74_TOTAL_PAGES; ++p) vm.live_dir[p] = UNMAPPED_F;
    }

    double c0 = now_us();
    if (stage >= GNO_V74_STAGE_S2_COMM_COLLAPSE) {
        vm.ir_len = compile_per_asid_collapse(tick_prog, prog_len, ir_buf, mutant_id);
        vm.ir = ir_buf;
    } else {
        vm.ir_len = prog_len;
        vm.ir = tick_prog;
    }
    double c1 = now_us();

    uint32_t host_rt = 0;
    double e0 = now_us();

    if (stage < GNO_V74_STAGE_S3_AUTOBOOT_LOOP) {
        HostLoopCtx hctx;
        memset(&hctx, 0, sizeof(hctx));
        pthread_mutex_init(&hctx.mu, NULL);
        pthread_cond_init(&hctx.cv_go, NULL);
        pthread_cond_init(&hctx.cv_done, NULL);
        pthread_t th;
        pthread_create(&th, NULL, host_worker_fn, &hctx);

        for (uint32_t t = 0; t < desc->num_ticks; ++t) {
            int32_t f_asid = (t == desc->fault_tick_a) ? 1 : ((t == desc->fault_tick_b) ? 3 : -1);
            pthread_mutex_lock(&hctx.mu);
            hctx.vm = &vm;
            hctx.fault_asid = f_asid;
            hctx.has_job = 1;
            pthread_cond_signal(&hctx.cv_go);
            while (hctx.has_job) pthread_cond_wait(&hctx.cv_done, &hctx.mu);
            pthread_mutex_unlock(&hctx.mu);
            host_rt++;
        }

        pthread_mutex_lock(&hctx.mu);
        hctx.stop = 1;
        pthread_cond_signal(&hctx.cv_go);
        pthread_mutex_unlock(&hctx.mu);
        pthread_join(th, NULL);
        pthread_mutex_destroy(&hctx.mu);
        pthread_cond_destroy(&hctx.cv_go);
        pthread_cond_destroy(&hctx.cv_done);
    } else {
        /* Persistent Autonomous OS Loop: 1 boot, 0 per-tick host roundtrips */
        host_rt = 1;
        for (uint32_t t = 0; t < desc->num_ticks; ++t) {
            int32_t f_asid = (t == desc->fault_tick_a) ? 1 : ((t == desc->fault_tick_b) ? 3 : -1);
            exec_one_tick(&vm, f_asid);
        }
    }

    double e1 = now_us();

    out_stats->compile_us = c1 - c0;
    out_stats->exec_us = e1 - e0;
    out_stats->total_us = out_stats->compile_us + out_stats->exec_us;
    out_stats->phys_bytes_peak = (!vm.use_sparse)
        ? (2ULL * (uint64_t)GNO_V74_TOTAL_WORDS * sizeof(uint64_t))
        : (2ULL * sizeof(vm.live_dir) + (uint64_t)vm.peak_frames * GNO_V74_PAGE_WORDS * sizeof(uint64_t));
    out_stats->host_roundtrips = host_rt;
    out_stats->faults_trapped = vm.faults_trapped;
    out_stats->orig_insts = prog_len;
    out_stats->collapsed_insts = vm.ir_len;
    out_stats->used_avx512 = vm.use_simd ? GNO_V74_HAS_AVX512DQ : 0;
    out_stats->state_hash = hash_vm(&vm);

    free(ir_buf);
    free(vm.flat_live);
    free(vm.flat_snap);
    free(vm.slab);
    return 0;
}
