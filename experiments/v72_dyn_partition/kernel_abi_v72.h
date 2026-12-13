#ifndef GNO_KERNEL_ABI_V72_H
#define GNO_KERNEL_ABI_V72_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V72_NUM_ASIDS 8

#define GNO_V72_SCHED_SEQ_1T          0
#define GNO_V72_SCHED_STATIC_SPATIAL  1
#define GNO_V72_SCHED_ATOMIC_FINE_B1  2
#define GNO_V72_SCHED_DYN_STEAL       3

#define GNO_V72_MUTANT_NONE            0
#define GNO_V72_MUTANT_DOUBLE_STEAL    1
#define GNO_V72_MUTANT_DROP_TAIL       2
#define GNO_V72_MUTANT_BAD_ASID_OFFSET 3

typedef struct {
    uint32_t asid_tasks[GNO_V72_NUM_ASIDS];
    uint32_t work_iters;
    uint32_t batch_size;
} GnoV72WorkloadDesc;

typedef struct {
    double   exec_us;
    uint64_t atomic_ops;
    uint64_t stolen_tasks;
    uint64_t worker0_tasks;
    uint64_t worker1_tasks;
    uint64_t total_executed;
    uint64_t state_hash;
} GnoV72Stats;

int gno_v72_run_partition(
    const GnoV72WorkloadDesc *desc,
    const uint64_t *init_state,
    uint64_t *out_state,
    int32_t sched_mode,
    int32_t mutant_id,
    GnoV72Stats *out_stats
);

void gno_v72_shutdown_pool(void);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V72_H */
