#ifndef GNO_KERNEL_ABI_V78_H
#define GNO_KERNEL_ABI_V78_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V78_NUM_PAGES  256U
#define GNO_V78_PAGE_WORDS 64U
#define GNO_V78_MAX_TX     512U

#define GNO_V78_OP_AFFINE_ADD 0
#define GNO_V78_OP_MIX64_XOR  1

/* Execution modes */
#define GNO_V78_MODE_SEQ_REF           0 /* Conservative non-vectorized scalar sequential reference */
#define GNO_V78_MODE_V77_STAGING_WAVE  1 /* v7.7 baseline: per-call malloc + 64 KiB staging memcpy + O(W*N) scan */
#define GNO_V78_MODE_CSR_DIRECT_1T     2 /* Zero-alloc CSR arena + proven direct-write in-place wavefronts, 1T */
#define GNO_V78_MODE_CSR_DIRECT_MT     3 /* Zero-alloc CSR arena + gated persistent-pool parallel wavefronts */

/* 4-Mutant Kill Suite */
#define GNO_V78_MUTANT_NONE            0
#define GNO_V78_MUTANT_SKIP_WAR_CHECK  1 /* omits WAR check in wavefront coloring */
#define GNO_V78_MUTANT_UNSAFE_SELFLOOP 2 /* skips tmp guard when dst == src_a or src_b */
#define GNO_V78_MUTANT_BAD_CSR_OFFSET  3 /* drops last TX from wave 0 CSR bucket */
#define GNO_V78_MUTANT_BAD_SIMD_LANE   4 /* flips bit 0 of lane 7 in SIMD path */

typedef struct {
    uint16_t src_a;
    uint16_t src_b;
    uint16_t dst;
    uint8_t  opcode;
    uint8_t  pad;
    uint64_t a;
    uint64_t b;
} GnoV78Tx;

typedef struct {
    double   plan_us;
    double   exec_us;
    double   total_us;
    uint64_t staging_memcpy_bytes;
    uint32_t heap_allocs;
    uint32_t num_wavefronts;
    uint32_t parallel_waves;
    uint32_t used_avx512;
    uint64_t state_hash;
} GnoV78Stats;

typedef struct GnoV78Arena GnoV78Arena;

GnoV78Arena *gno_v78_arena_create(uint32_t num_threads);
void         gno_v78_arena_destroy(GnoV78Arena *arena);

int gno_v78_run_wave_dag(
    GnoV78Arena *arena,
    const uint64_t *init_mem,
    const GnoV78Tx *txs,
    uint32_t num_tx,
    uint32_t rounds,
    int32_t mode,
    uint32_t mt_work_gate, /* min (wave_width * rounds) to wake MT pool */
    int32_t mutant_id,
    GnoV78Stats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V78_H */
