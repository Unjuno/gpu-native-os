/* GPU-Native OS v3.7 ABI: Lock-Free Preemptive Priority Scheduler (GNO-SCHED) & Shared Memory (GNO-SHM)
 *
 * Design principles:
 *   1. 32-bit `ready_mask` encodes 4 priority bands x 8 job slots:
 *        bits  0.. 7 -> Priority 0 (RT / Interactive)
 *        bits  8..15 -> Priority 1 (High)
 *        bits 16..23 -> Priority 2 (Normal)
 *        bits 24..31 -> Priority 3 (Background)
 *      A single `__builtin_ctz(ready_mask)` (or CUDA `__ffs(ready_mask) - 1`) selects the
 *      highest-priority ready job in O(1) (~1 ns).
 *   2. Zero-register-spill preemption:
 *      Every data-parallel job is decomposed into L1d-resident tiles of `quantum` tasks
 *      (e.g. 4,096 or 8,192). Workers check `ready_mask` at every tile boundary; when a
 *      higher-priority job arrives, workers pivot immediately without saving registers and
 *      resume lower-priority jobs seamlessly via their atomic `next_tile` cursor.
 *   3. Zero-copy shared memory (`GnoShmTable`):
 *      Completed jobs publish their 5-way collective reductions and telemetry directly into
 *      64-byte cache-line-aligned slots readable by other services or GNO-Shell without VFS I/O.
 */
#ifndef GNO_KERNEL_ABI_V37_H
#define GNO_KERNEL_ABI_V37_H

#include <stdint.h>

#define GNO_SCHED_MAX_SLOTS   32u
#define GNO_SCHED_PRIO_LEVELS 4u
#define GNO_SCHED_SLOTS_PER_P 8u
#define GNO_SCHED_MAX_WORKERS 64u
#define GNO_SHM_MAX_CHANNELS  32u
#define GNO_SHM_NAME_LEN      24u

typedef struct {
    uint32_t sum;
    uint32_t xor_v;
    uint32_t min_v;
    uint32_t max_v;
    uint32_t count_nz;
    uint32_t tiles_executed;
    uint32_t preemptions;
    uint32_t _pad[9]; /* 64-byte cache-line isolation */
} GnoSchedWorkerAcc;

typedef struct {
    char     name[GNO_SHM_NAME_LEN];
    uint32_t active;
    uint32_t job_id;
    uint32_t prio;
    uint32_t n_tasks;
    uint32_t sum;
    uint32_t xor_v;
    uint32_t min_v;
    uint32_t max_v;
    uint32_t count_nz;
    uint32_t preemptions;
    double   turnaround_us;
    uint32_t seq_gen;
    uint32_t _pad;
} GnoShmSlot;

typedef struct {
    GnoShmSlot slots[GNO_SHM_MAX_CHANNELS];
    uint32_t   count;
    uint32_t   _pad;
} GnoShmTable;

typedef struct {
    /* P0 (RT/Interactive) metrics */
    uint32_t p0_sum;
    uint32_t p0_xor;
    uint32_t p0_min;
    uint32_t p0_max;
    uint32_t p0_count_nz;
    double   p0_turnaround_us;
    double   p0_wait_us;

    /* P3 (Background) metrics */
    uint32_t p3_sum;
    uint32_t p3_xor;
    uint32_t p3_min;
    uint32_t p3_max;
    uint32_t p3_count_nz;
    double   p3_turnaround_us;

    /* Scheduler telemetry */
    double   makespan_us;
    uint32_t p3_preemptions;
    uint32_t p0_tiles;
    uint32_t p3_tiles;
    uint32_t workers_used;
} GnoSchedBenchResult;

#endif /* GNO_KERNEL_ABI_V37_H */
