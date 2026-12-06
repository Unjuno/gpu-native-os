/* GPU-Native OS v6.9 ABI (`GNO-ADAPT-WAVE`):
 *   1. AVX-512DQ 8-Wide SIMT Speculative Phase-1 Compute for Deterministic Wavefront OCC
 *      (decoupled from locks -> executes 8 TXs per instruction, bit-exact 64-bit integer semantics)
 *   2. Compute-Cost-Aware Adaptive 1W/2W Dispatcher (`total_work >= threshold -> 2W, else 1W`)
 *      calibrated on mini-train and validated across `work_iters in {4, 16, 64, 256}` on
 *      unseen contended holdouts (`zipf_med`, `hotspot_extreme`).
 */
#ifndef GNO_KERNEL_ABI_V69_H
#define GNO_KERNEL_ABI_V69_H

#include <stdint.h>

#define GNO_V69_NUM_KEYS        4096u
#define GNO_V69_INIT_BAL        1000000ULL

#define GNO_V69_MODE_POSIX_2PL_2W     0u
#define GNO_V69_MODE_SCALAR_WAVE_1W   1u  /* v6.8 baseline */
#define GNO_V69_MODE_VEC_WAVE_1W      2u  /* AVX-512DQ 8-wide Phase 1, 1 worker */
#define GNO_V69_MODE_VEC_WAVE_2W      3u  /* AVX-512DQ 8-wide Phase 1, 2 workers */
#define GNO_V69_MODE_ADAPT_WAVE       4u  /* Adaptive 1W/2W via `work_threshold` */

#define GNO_V69_WL_UNIFORM_LOW        0u
#define GNO_V69_WL_ZIPF_MED           1u
#define GNO_V69_WL_HOTSPOT_EXTREME    2u

typedef struct {
    uint32_t wave_size;       /* default 256 */
    uint32_t work_iters;      /* exact 64-bit compute steps per TX: 4, 16, 64, 256 */
    uint64_t work_threshold;  /* adaptive dispatcher threshold on (n_tx * work_iters) */
} GnoV69Config;

typedef struct {
    uint32_t mode;
    uint32_t workload;
    uint32_t work_iters;
    uint32_t workers_used;
    uint32_t simd_width_bits;
    double   elapsed_us;
    double   phase1_us;
    double   phase2_us;
    double   m_tx_per_sec;
    uint64_t state_xor_64;
    uint64_t total_sum_64;
    uint64_t expected_sum_64;
    uint64_t tx_total;
    uint64_t tx_committed;
    uint64_t tx_overdraft_rejected;
    uint64_t mutex_acquires;
} GnoV69BenchResult;

int gno_v69_run_bench(
    uint32_t mode,
    uint32_t workload,
    uint32_t n_tx,
    uint32_t seed,
    const GnoV69Config *cfg,
    GnoV69BenchResult *out
);

void gno_v69_pool_shutdown(void);

#endif /* GNO_KERNEL_ABI_V69_H */
