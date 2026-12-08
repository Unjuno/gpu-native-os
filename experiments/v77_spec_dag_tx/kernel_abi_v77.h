#ifndef GNO_KERNEL_ABI_V77_H
#define GNO_KERNEL_ABI_V77_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V77_NUM_PAGES  256U
#define GNO_V77_PAGE_WORDS 64U
#define GNO_V77_MAX_TX     512U

#define GNO_V77_OP_AFFINE_ADD 0 /* dst[w] = src_a[w] * a + src_b[w] + b */
#define GNO_V77_OP_MIX64_XOR  1 /* dst[w] = mix64(src_a[w] ^ src_b[w] ^ b) */

/* Execution modes */
#define GNO_V77_MODE_SEQ_REF           0 /* Conservative scalar sequential reference (0% recomp) */
#define GNO_V77_MODE_SPEC_COARSE_ABORT 1 /* Speculative AVX-512; any conflict aborts entire batch -> seq */
#define GNO_V77_MODE_SPEC_SELECTIVE    2 /* Speculative AVX-512 OCC + selective transitive re-execution */
#define GNO_V77_MODE_DAG_WAVEFRONT     3 /* Static O(N) wavefront topological DAG + AVX-512 (0% recomp) */
#define GNO_V77_MODE_AUTO_SPEC_GATE    4 /* Conflict-rate telemetry gate: selective OCC vs wavefront DAG */

/* 4-Mutant Kill Suite */
#define GNO_V77_MUTANT_NONE           0
#define GNO_V77_MUTANT_SKIP_RAW_CHECK 1 /* ignores RAW version mismatch during OCC commit */
#define GNO_V77_MUTANT_SKIP_WAW_ORDER 2 /* overwrites newer dst with stale speculative write */
#define GNO_V77_MUTANT_BAD_WAVE_LEVEL 3 /* collapses all DAG nodes into level 0 */
#define GNO_V77_MUTANT_BAD_SIMD_LANE  4 /* flips bit 0 of lane 7 in SIMD path */

typedef struct {
    uint16_t src_a;   /* input page A in [0, 256) */
    uint16_t src_b;   /* input page B in [0, 256) */
    uint16_t dst;     /* output page in [0, 256) */
    uint8_t  opcode;  /* 0 = AFFINE_ADD, 1 = MIX64_XOR */
    uint8_t  pad;
    uint64_t a;
    uint64_t b;
} GnoV77Tx;

typedef struct {
    double   plan_us;
    double   exec_us;
    double   total_us;
    double   conflict_density_pct;
    double   recomputation_rate_pct;
    uint32_t total_tx;
    uint32_t reexecuted_tx;
    uint32_t num_wavefronts;
    uint32_t selected_mode;
    uint32_t used_avx512;
    uint64_t state_hash;
} GnoV77Stats;

int gno_v77_run_dag_tx(
    const uint64_t *init_mem, /* GNO_V77_NUM_PAGES * GNO_V77_PAGE_WORDS */
    const GnoV77Tx *txs,
    uint32_t num_tx,
    int32_t mode,
    double conflict_gate_thresh, /* switch selective OCC -> wavefront DAG */
    int32_t mutant_id,
    GnoV77Stats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V77_H */
