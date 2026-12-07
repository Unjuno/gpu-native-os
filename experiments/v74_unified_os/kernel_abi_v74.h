#ifndef GNO_KERNEL_ABI_V74_H
#define GNO_KERNEL_ABI_V74_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V74_NUM_ASIDS     4U
#define GNO_V74_PAGE_SHIFT    6U
#define GNO_V74_PAGE_WORDS    64U
#define GNO_V74_PAGES_PER_ASID 256U
#define GNO_V74_TOTAL_PAGES   (GNO_V74_NUM_ASIDS * GNO_V74_PAGES_PER_ASID) /* 1,024 pages */
#define GNO_V74_WORDS_PER_ASID (GNO_V74_PAGES_PER_ASID * GNO_V74_PAGE_WORDS) /* 16,384 words = 128 KiB */
#define GNO_V74_TOTAL_WORDS   (GNO_V74_NUM_ASIDS * GNO_V74_WORDS_PER_ASID) /* 65,536 words = 512 KiB */

#define GNO_V74_OP_AFFINE 0
#define GNO_V74_OP_MIX64  1

/* 5-Stage Cumulative Ablation Ladder */
#define GNO_V74_STAGE_S0_REF_FLAT       0  /* min-CPU host loop + flat 512 KiB + uncollapsed scalar */
#define GNO_V74_STAGE_S1_SPARSE_COW     1  /* + Sparse Dynamic-Pointer CoW VM */
#define GNO_V74_STAGE_S2_COMM_COLLAPSE  2  /* + Per-ASID Commutative Affine Collapse */
#define GNO_V74_STAGE_S3_AUTOBOOT_LOOP  3  /* + Single-Boot Persistent Autonomous Loop (0 per-tick host RT) */
#define GNO_V74_STAGE_S4_UNIFIED_AVX512 4  /* + AVX-512DQ 8-Wide SIMD Full Unified Micro-OS */

/* 4-Mutant Kill Suite IDs */
#define GNO_V74_MUTANT_NONE               0
#define GNO_V74_MUTANT_COW_LEAK           1
#define GNO_V74_MUTANT_SKIP_TX_ROLLBACK   2
#define GNO_V74_MUTANT_BAD_AFFINE_COMPOSE 3
#define GNO_V74_MUTANT_BAD_SIMD_LANE      4

typedef struct {
    uint8_t  opcode;
    uint8_t  asid;     /* 0..3 */
    uint16_t pad;
    uint32_t pad2;
    uint64_t a;
    uint64_t b;
} GnoV74Inst;

typedef struct {
    uint32_t num_ticks;
    uint32_t active_pages_per_asid; /* <= 256 */
    uint32_t fault_tick_a;          /* tick to inject OOB fault on ASID 1 (UINT32_MAX = none) */
    uint32_t fault_tick_b;          /* tick to inject OOB fault on ASID 3 (UINT32_MAX = none) */
} GnoV74OsDesc;

typedef struct {
    double   compile_us;
    double   exec_us;
    double   total_us;
    uint64_t phys_bytes_peak;
    uint32_t host_roundtrips;
    uint32_t faults_trapped;
    uint32_t orig_insts;
    uint32_t collapsed_insts;
    uint32_t used_avx512;
    uint64_t state_hash;
} GnoV74Stats;

int gno_v74_run_unified_os(
    const GnoV74OsDesc *desc,
    const GnoV74Inst *tick_prog,
    uint32_t prog_len,
    const uint32_t *active_pages, /* 4 * active_pages_per_asid page indices in [0, 256) */
    int32_t stage,
    int32_t mutant_id,
    GnoV74Stats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V74_H */
