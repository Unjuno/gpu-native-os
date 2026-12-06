/* GPU-Native OS v6.5 ABI (`GNO-DAG-COMP`):
 * Dependency-Graph (DAG) Wavefront Scheduler vs Optimistic Speculative Rollback +
 * Lossless 64-bit Delta-Bitpack Checkpoint Compression + Contention & Recomputation Telemetry.
 */
#ifndef GNO_KERNEL_ABI_V65_H
#define GNO_KERNEL_ABI_V65_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V65_MAX_TASKS     2048u
#define GNO_V65_MAX_DEPS      4u
#define GNO_V65_STATE_WORDS   4096u

#define GNO_V65_SCHED_SEQ_REF     0u
#define GNO_V65_SCHED_OPT_SPEC    1u
#define GNO_V65_SCHED_DAG_WAVE    2u

typedef struct {
    uint32_t task_id;
    uint32_t num_deps;
    uint32_t deps[GNO_V65_MAX_DEPS];
    uint32_t target_word;
    uint32_t work_iters;
    uint64_t coeff;
} GnoV65Task;

typedef struct {
    uint32_t sched_mode;
    uint32_t workers;
    uint32_t wave_chunk;
    uint32_t enable_compress;
} GnoV65Config;

typedef struct {
    double   elapsed_us;
    double   sched_us;
    double   exec_us;
    double   compress_us;
    double   decompress_us;
    double   m_tasks_per_sec;
    double   recompute_rate_pct;
    double   compression_ratio;
    uint32_t tasks_executed;
    uint32_t recomputations;
    uint32_t atomic_retries;
    uint32_t wavefronts;
    uint32_t roundtrip_ok;
    uint64_t raw_ckpt_bytes;
    uint64_t compressed_ckpt_bytes;
    uint64_t state_xor_64;
    uint64_t task_out_xor_64;
} GnoV65DagResult;

int gno_v65_run_dag_bench(
    const GnoV65Task *tasks,
    uint32_t num_tasks,
    uint64_t seed,
    const GnoV65Config *cfg,
    GnoV65DagResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V65_H */
