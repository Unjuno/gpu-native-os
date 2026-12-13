#ifndef GNO_KERNEL_ABI_V66_H
#define GNO_KERNEL_ABI_V66_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Execution modes */
#define GNO_V66_MODE_SEQ_REF      0
#define GNO_V66_MODE_DAG_WAVE_2T  1
#define GNO_V66_MODE_OPT_SPEC_2T  2
#define GNO_V66_MODE_HYBRID_ADAPT 3

/* Compression modes */
#define GNO_V66_COMP_RAW          0
#define GNO_V66_COMP_DELTA_VARINT 1
#define GNO_V66_COMP_ADAPTIVE     2

/* Mutant IDs for mutation testing (0 = clean) */
#define GNO_V66_MUTANT_NONE           0
#define GNO_V66_MUTANT_SKIP_LAST_TASK 1
#define GNO_V66_MUTANT_BAD_VARINT     2
#define GNO_V66_MUTANT_BAD_PARENT_XOR 3

typedef struct {
    uint32_t task_id;
    uint32_t wave_id;
    int32_t  parent_a;       /* -1 if none */
    int32_t  parent_b;       /* -1 if none */
    uint32_t state_slot;     /* index in [0, num_words) */
    uint32_t work_iters;     /* exact 64-bit integer iterations */
    uint64_t seed_salt;
} GnoV66Task;

typedef struct {
    int32_t  exec_mode;      /* GNO_V66_MODE_* */
    int32_t  comp_mode;      /* GNO_V66_COMP_* */
    uint32_t tau_wave;       /* hybrid threshold: wave_len >= tau_wave -> 2T parallel */
    double   tau_dirty;      /* adaptive comp threshold: dirty_ratio <= tau_dirty -> varint */
    uint32_t spec_chunk;     /* speculative chunk size for OPT_SPEC_2T */
    int32_t  mutant_id;      /* 0 for clean, 1..3 for mutation testing */
} GnoV66Policy;

typedef struct {
    double   exec_us;            /* pure DAG execution latency (us) */
    double   ckpt_us;            /* checkpoint encode latency (us) */
    double   total_us;           /* exec_us + ckpt_us */
    uint64_t total_exec_ops;     /* total task executions (incl. rollbacks) */
    uint64_t recomputed_tasks;   /* number of rolled-back / re-executed tasks */
    uint32_t parallel_waves;     /* waves dispatched to 2T pool */
    uint32_t inline_waves;       /* waves executed inline */
    uint32_t ckpt_bytes;         /* encoded checkpoint size in bytes */
    uint32_t dirty_words;        /* number of words modified vs prev state */
    int32_t  used_compression;   /* 1 if delta-varint used, 0 if raw */
    int32_t  roundtrip_ok;       /* 1 if decoded state == live state bit-for-bit */
    uint64_t state_hash;         /* FNV-1a 64-bit hash of final state */
} GnoV66Stats;

int gno_v66_run_bench(
    const GnoV66Task *tasks,
    uint32_t num_tasks,
    const uint32_t *wave_offsets,
    uint32_t num_waves,
    const uint64_t *init_state,
    uint64_t *out_state,
    uint32_t num_words,
    const GnoV66Policy *policy,
    GnoV66Stats *out_stats
);

void gno_v66_shutdown_pool(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V66_H */
