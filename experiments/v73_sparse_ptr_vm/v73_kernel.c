#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v73.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#define UNMAPPED_FRAME 0xFFFFFFFFU

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint64_t fnv1a_update(uint64_t h, uint64_t v) {
    h ^= v;
    return h * 0x100000001b3ULL;
}

static uint64_t hash_dense(const uint64_t *mem) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < GNO_V73_VIRT_WORDS; ++i) h = fnv1a_update(h, mem[i]);
    return h;
}

static uint64_t hash_sparse(const uint32_t *dir, const uint64_t *slab) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t p = 0; p < GNO_V73_NUM_PAGES; ++p) {
        uint32_t f = dir[p];
        if (f == UNMAPPED_FRAME) {
            for (uint32_t o = 0; o < GNO_V73_PAGE_WORDS; ++o) h = fnv1a_update(h, 0ULL);
        } else {
            const uint64_t *frame = slab + (size_t)f * GNO_V73_PAGE_WORDS;
            for (uint32_t o = 0; o < GNO_V73_PAGE_WORDS; ++o) h = fnv1a_update(h, frame[o]);
        }
    }
    return h;
}

static int run_dense_flat(
    const GnoV73MemOp *pre_ops, uint32_t num_pre,
    const GnoV73MemOp *child_ops, uint32_t num_child,
    const GnoV73MemOp *abort_ops, uint32_t num_abort, GnoV73Stats *st
) {
    double t0 = now_us();
    uint64_t *parent = (uint64_t *)calloc(GNO_V73_VIRT_WORDS, sizeof(uint64_t));
    uint64_t *child  = (uint64_t *)malloc((size_t)GNO_V73_VIRT_WORDS * sizeof(uint64_t));
    if (!parent || !child) { free(parent); free(child); return -2; }

    for (uint32_t i = 0; i < num_pre; ++i) {
        if (pre_ops[i].is_write) parent[pre_ops[i].vaddr] = parent[pre_ops[i].vaddr] * pre_ops[i].a + pre_ops[i].b;
    }
    memcpy(child, parent, (size_t)GNO_V73_VIRT_WORDS * sizeof(uint64_t));
    double t1 = now_us();

    uint64_t read_h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < num_child; ++i) {
        uint32_t addr = child_ops[i].vaddr;
        if (child_ops[i].is_write) child[addr] = child[addr] * child_ops[i].a + child_ops[i].b;
        else read_h = fnv1a_update(read_h, child[addr]);
    }
    double t2 = now_us();
    uint64_t child_h = hash_dense(child);

    double r0 = now_us();
    for (uint32_t i = 0; i < num_abort; ++i) {
        if (abort_ops[i].is_write) child[abort_ops[i].vaddr] = child[abort_ops[i].vaddr] * abort_ops[i].a + abort_ops[i].b;
    }
    memcpy(child, parent, (size_t)GNO_V73_VIRT_WORDS * sizeof(uint64_t));
    double r1 = now_us();

    uint64_t parent_h = hash_dense(parent);
    if (hash_dense(child) != parent_h) { free(parent); free(child); return -4; }

    st->init_fork_us = t1 - t0; st->ops_us = t2 - t1; st->rollback_us = r1 - r0;
    st->total_us = st->init_fork_us + st->ops_us + st->rollback_us;
    st->phys_bytes_used = 2ULL * (uint64_t)GNO_V73_VIRT_WORDS * sizeof(uint64_t);
    st->cow_copies = 0; st->alloc_frames = 2U * GNO_V73_NUM_PAGES;
    st->parent_hash = parent_h; st->child_hash = child_h; st->read_acc_hash = read_h;
    free(parent); free(child);
    return 0;
}

static inline uint64_t *sparse_write_ptr(
    uint32_t *dir, uint8_t *cow_flags, uint64_t *slab, uint32_t *slab_top,
    uint32_t max_frames, uint32_t vp, uint32_t *cow_copies, int32_t mutant_id
) {
    uint32_t f = dir[vp];
    if (f == UNMAPPED_FRAME) {
        if (*slab_top >= max_frames) return NULL;
        f = (*slab_top)++;
        uint64_t *frame = slab + (size_t)f * GNO_V73_PAGE_WORDS;
        memset(frame, 0, GNO_V73_PAGE_WORDS * sizeof(uint64_t));
        dir[vp] = f; cow_flags[vp] = 0;
        return frame;
    }
    if (cow_flags[vp] && mutant_id != GNO_V73_MUTANT_COW_ALIAS_LEAK) {
        if (*slab_top >= max_frames) return NULL;
        uint32_t nf = (*slab_top)++;
        uint64_t *dst = slab + (size_t)nf * GNO_V73_PAGE_WORDS;
        memcpy(dst, slab + (size_t)f * GNO_V73_PAGE_WORDS, GNO_V73_PAGE_WORDS * sizeof(uint64_t));
        dir[vp] = nf; cow_flags[vp] = 0; (*cow_copies)++;
        return dst;
    }
    return slab + (size_t)f * GNO_V73_PAGE_WORDS;
}

static int run_sparse_cow(
    const GnoV73MemOp *pre_ops, uint32_t num_pre,
    const GnoV73MemOp *child_ops, uint32_t num_child,
    const GnoV73MemOp *abort_ops, uint32_t num_abort, int32_t mutant_id, GnoV73Stats *st
) {
    uint32_t max_frames = 3U * GNO_V73_NUM_PAGES;
    uint64_t *slab = (uint64_t *)malloc((size_t)max_frames * GNO_V73_PAGE_WORDS * sizeof(uint64_t));
    uint32_t parent_dir[GNO_V73_NUM_PAGES], child_dir[GNO_V73_NUM_PAGES];
    uint8_t cow_flags[GNO_V73_NUM_PAGES];
    if (!slab) return -2;

    double t0 = now_us();
    for (uint32_t p = 0; p < GNO_V73_NUM_PAGES; ++p) { parent_dir[p] = UNMAPPED_FRAME; cow_flags[p] = 0; }
    uint32_t slab_top = 0, cow_copies = 0;

    for (uint32_t i = 0; i < num_pre; ++i) {
        uint32_t addr = pre_ops[i].vaddr, vp = addr >> GNO_V73_PAGE_SHIFT, off = addr & (GNO_V73_PAGE_WORDS - 1U);
        if (pre_ops[i].is_write) {
            uint64_t *fr = sparse_write_ptr(parent_dir, cow_flags, slab, &slab_top, max_frames, vp, &cow_copies, 0);
            if (!fr) { free(slab); return -3; }
            fr[off] = fr[off] * pre_ops[i].a + pre_ops[i].b;
        }
    }
    memcpy(child_dir, parent_dir, sizeof(parent_dir));
    for (uint32_t p = 0; p < GNO_V73_NUM_PAGES; ++p) cow_flags[p] = (child_dir[p] != UNMAPPED_FRAME) ? 1U : 0U;
    uint32_t saved_slab_top = slab_top;
    double t1 = now_us();

    uint64_t read_h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < num_child; ++i) {
        uint32_t addr = child_ops[i].vaddr, vp = addr >> GNO_V73_PAGE_SHIFT;
        uint32_t off = (mutant_id == GNO_V73_MUTANT_BAD_ADDR_DECOMP) ? (addr & (GNO_V73_PAGE_WORDS - 2U)) : (addr & (GNO_V73_PAGE_WORDS - 1U));
        if (child_ops[i].is_write) {
            uint64_t *fr = sparse_write_ptr(child_dir, cow_flags, slab, &slab_top, max_frames, vp, &cow_copies, mutant_id);
            if (!fr) { free(slab); return -3; }
            fr[off] = fr[off] * child_ops[i].a + child_ops[i].b;
        } else {
            uint32_t f = child_dir[vp];
            read_h = fnv1a_update(read_h, (f == UNMAPPED_FRAME) ? 0ULL : slab[(size_t)f * GNO_V73_PAGE_WORDS + off]);
        }
    }
    double t2 = now_us();
    uint32_t peak_frames = slab_top;
    uint64_t child_h = hash_sparse(child_dir, slab);

    double r0 = now_us();
    for (uint32_t i = 0; i < num_abort; ++i) {
        uint32_t addr = abort_ops[i].vaddr, vp = addr >> GNO_V73_PAGE_SHIFT, off = addr & (GNO_V73_PAGE_WORDS - 1U);
        if (abort_ops[i].is_write) {
            uint64_t *fr = sparse_write_ptr(child_dir, cow_flags, slab, &slab_top, max_frames, vp, &cow_copies, mutant_id);
            if (!fr) { free(slab); return -3; }
            fr[off] = fr[off] * abort_ops[i].a + abort_ops[i].b;
        }
    }
    if (mutant_id != GNO_V73_MUTANT_ROLLBACK_STALE_PTR) {
        memcpy(child_dir, parent_dir, sizeof(parent_dir));
        slab_top = saved_slab_top;
    }
    double r1 = now_us();

    uint64_t parent_h = hash_sparse(parent_dir, slab);
    if (hash_sparse(child_dir, slab) != parent_h) parent_h ^= 0xDEADBEEF12345678ULL;

    st->init_fork_us = t1 - t0; st->ops_us = t2 - t1; st->rollback_us = r1 - r0;
    st->total_us = st->init_fork_us + st->ops_us + st->rollback_us;
    st->phys_bytes_used = 2ULL * sizeof(parent_dir) + (uint64_t)peak_frames * GNO_V73_PAGE_WORDS * sizeof(uint64_t);
    st->cow_copies = cow_copies; st->alloc_frames = peak_frames;
    st->parent_hash = parent_h; st->child_hash = child_h; st->read_acc_hash = read_h;
    free(slab);
    return 0;
}

int gno_v73_run_vm_bench(
    const GnoV73MemOp *pre_ops, uint32_t num_pre,
    const GnoV73MemOp *child_ops, uint32_t num_child,
    const GnoV73MemOp *abort_ops, uint32_t num_abort,
    int32_t vm_mode, int32_t mutant_id, GnoV73Stats *out_stats
) {
    if (!out_stats) return -1;
    memset(out_stats, 0, sizeof(*out_stats));
    if (vm_mode == GNO_V73_VM_DENSE_FLAT) return run_dense_flat(pre_ops, num_pre, child_ops, num_child, abort_ops, num_abort, out_stats);
    if (vm_mode == GNO_V73_VM_SPARSE_COW_PTR) return run_sparse_cow(pre_ops, num_pre, child_ops, num_child, abort_ops, num_abort, mutant_id, out_stats);
    return -1;
}
