/* GPU-Native OS v6.8 ABI (`GNO-DET-OCC`):
 *   Contended Shared-Key Transactional Concurrency Control:
 *     - MODE 0 (`posix_2pl_2w`)    : 2-worker Pessimistic 2PL (sorted per-key `pthread_mutex_t`)
 *     - MODE 1 (`gno_occ_cas_2w`)  : 2-worker Lock-Free Versioned OCC (atomic seq-lock + retry)
 *     - MODE 2 (`gno_det_wave_1w`) : 1-worker Deterministic Wavefront OCC (0 locks, 0 aborts, bit-exact)
 *     - MODE 3 (`gno_det_wave_2w`) : 2-worker Parallel Deterministic Wavefront OCC (bit-exact serializable!)
 *
 * Workloads (non-commutative overdraft-guarded 64-bit transfers: `if acct[src] >= delta: transfer`):
 *     - WL 0 (`uniform_low`)     : Uniform across 4,096 shared keys (low contention)
 *     - WL 1 (`zipf_med`)        : 80% traffic on 64 hot keys, 20% on 4,096 keys (medium contention)
 *     - WL 2 (`hotspot_extreme`) : 90% traffic on 8 extreme hot keys (extreme contention)
 */
#ifndef GNO_KERNEL_ABI_V68_H
#define GNO_KERNEL_ABI_V68_H

#include <stdint.h>

#define GNO_V68_NUM_KEYS        4096u
#define GNO_V68_INIT_BAL        1000000ULL

#define GNO_V68_MODE_POSIX_2PL_2W   0u
#define GNO_V68_MODE_OCC_CAS_2W     1u
#define GNO_V68_MODE_DET_WAVE_1W    2u
#define GNO_V68_MODE_DET_WAVE_2W    3u

#define GNO_V68_WL_UNIFORM_LOW      0u
#define GNO_V68_WL_ZIPF_MED         1u
#define GNO_V68_WL_HOTSPOT_EXTREME  2u

typedef struct {
    uint32_t wave_size;    /* wavefront batch size for det_wave (default 256) */
    uint32_t work_iters;   /* exact 64-bit MAC/hash compute steps per TX (default 8) */
} GnoV68Config;

typedef struct {
    uint32_t mode;
    uint32_t workload;
    uint32_t wave_size;
    uint32_t workers_used;
    double   elapsed_us;
    double   m_tx_per_sec;
    uint64_t state_xor_64;
    uint64_t total_sum_64;
    uint64_t expected_sum_64;
    uint64_t tx_total;
    uint64_t tx_committed;
    uint64_t tx_overdraft_rejected;
    uint64_t occ_aborts;          /* recomputations/retries due to contention */
    uint64_t conflict_deferred;   /* wave conflicts resolved deterministically */
    uint64_t mutex_acquires;
    uint64_t hot_alloc_calls;
} GnoV68BenchResult;

int gno_v68_run_bench(
    uint32_t mode,
    uint32_t workload,
    uint32_t n_tx,
    uint32_t seed,
    const GnoV68Config *cfg,
    GnoV68BenchResult *out
);

void gno_v68_pool_shutdown(void);

#endif /* GNO_KERNEL_ABI_V68_H */
