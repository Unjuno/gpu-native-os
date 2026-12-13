#ifndef GNO_KERNEL_ABI_V75_H
#define GNO_KERNEL_ABI_V75_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V75_NUM_ASIDS      4U
#define GNO_V75_PAGE_WORDS     64U
#define GNO_V75_PAGES_PER_ASID 256U
#define GNO_V75_TOTAL_PAGES    (GNO_V75_NUM_ASIDS * GNO_V75_PAGES_PER_ASID) /* 1,024 pages */

#define GNO_V75_OP_AFFINE 0
#define GNO_V75_OP_MIX64  1

/* Execution modes for v7.5 ablation */
#define GNO_V75_MODE_V74_COMPACT_1T    0 /* v7.4 baseline: sparse CoW + per-tick slab compaction, 1T */
#define GNO_V75_MODE_EPOCH_ZEROCOPY_1T 1 /* Dual-generation zero-copy slab (0 CoW/compaction memcpy), 1T */
#define GNO_V75_MODE_STATIC_ASID_MT    2 /* Dual-generation zero-copy slab + static per-ASID partitioning, MT */
#define GNO_V75_MODE_STEAL_MT          3 /* Dual-generation zero-copy slab + lock-free page-tile work-stealing, MT */

/* 4-Mutant Kill Suite */
#define GNO_V75_MUTANT_NONE                0
#define GNO_V75_MUTANT_GEN_CORRUPT         1 /* writes into live generation instead of alternate */
#define GNO_V75_MUTANT_SKIP_FAULT_ROLLBACK 2 /* commits faulting ASID generation flips */
#define GNO_V75_MUTANT_BAD_AFFINE_COMPOSE  3 /* wrong non-commutative affine composition order */
#define GNO_V75_MUTANT_BAD_SIMD_LANE       4 /* corrupts lane 7 of SIMD output */

typedef struct {
    uint8_t  opcode;
    uint8_t  asid;
    uint16_t pad;
    uint32_t pad2;
    uint64_t a;
    uint64_t b;
} GnoV75Inst;

typedef struct {
    uint32_t num_ticks;
    uint32_t ap_counts[GNO_V75_NUM_ASIDS];   /* active page count per ASID (<= 256, allows heavy skew) */
    uint32_t ap_offsets[GNO_V75_NUM_ASIDS];  /* offset into flat active_pages array */
    uint32_t fault_tick_a;                   /* tick injecting fault on ASID 1 (UINT32_MAX = none) */
    uint32_t fault_tick_b;                   /* tick injecting fault on ASID 3 (UINT32_MAX = none) */
    uint32_t num_threads;                    /* worker count for MT modes (>= 1) */
    uint32_t steal_batch;                    /* work-stealing tile batch size (1, 4, 16, 64) */
    uint32_t use_avx512;                     /* 1 = AVX-512DQ (if available), 0 = scalar */
} GnoV75OsDesc;

typedef struct {
    double   compile_us;
    double   exec_us;
    double   total_us;
    uint64_t phys_bytes_peak;
    uint64_t memcpy_bytes_total;
    uint64_t atomic_steal_ops;
    uint32_t faults_trapped;
    uint32_t orig_insts;
    uint32_t collapsed_insts;
    uint32_t used_avx512;
    uint64_t state_hash;
} GnoV75Stats;

int gno_v75_run_epoch_steal_os(
    const GnoV75OsDesc *desc,
    const GnoV75Inst *tick_prog,
    uint32_t prog_len,
    const uint32_t *active_pages,
    int32_t mode,
    int32_t mutant_id,
    GnoV75Stats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V75_H */
