/* GPU-Native OS v6.6 ABI (`GNO-XACTOR-MPMC-REG`):
 *   1. Hybrid Spin-Then-Yield Backoff (`yield_after_spins`) for P99 Tail Latency Control
 *   2. 4-Producer -> 1-Consumer Capability Service Mesh (`MPSC`):
 *        - MODE 0 (`posix_mpsc_mutex`) : Shared `pthread_mutex_t` + `malloc`/`memcpy`/`free`
 *        - MODE 1 (`gno_mpsc_cas`)     : Single shared lock-free MPSC CAS ring (`0 B` copy)
 *        - MODE 2 (`gno_mpsc_sharded`) : 4x 64B-padded lock-free SPSC arena mesh (zero CAS, `0 B` copy)
 *   3. Also supports SPSC / Bidir RPC (`num_producers = 1`) for H1 P99 & H3 search validation.
 */
#ifndef GNO_KERNEL_ABI_V66_H
#define GNO_KERNEL_ABI_V66_H

#include <stdint.h>

#define GNO_V66_MAX_PRODUCERS   8u
#define GNO_V66_MAX_CAPS        64u
#define GNO_V66_MAX_SLICE_LEN   32u
#define GNO_V66_MAX_RING_SIZE   4096u

#define GNO_V66_MODE_POSIX_MUTEX   0u
#define GNO_V66_MODE_GNO_CAS       1u
#define GNO_V66_MODE_GNO_SHARDED   2u

#define GNO_V66_WL_EPOCH_REVOKE    0u  /* 1P->1C epoch revocation (P99 tail test) */
#define GNO_V66_WL_BIDIR_RPC       1u  /* 1P<->1C bidirectional RPC (P99 & H3 holdout) */
#define GNO_V66_WL_MPSC_MESH       2u  /* 4P->1C capability-routed service mesh */

typedef struct {
    uint32_t num_producers;     /* 1 for SPSC/RPC, 4 for MPSC mesh */
    uint32_t ring_size;         /* power-of-2 in [64, 4096], default 1024 */
    uint32_t batch_size;        /* atomic fence amortization batch in [1, 128], default 64 */
    uint32_t slice_len;         /* uint64 words per message in [8, 32], default 16 */
    uint32_t num_epochs;        /* default 8 */
    uint32_t yield_after_spins; /* 0 = pure spin, >0 = sched_yield() after K spin iters */
    uint32_t use_simd_payload;  /* 1 = AVX-512DQ 8-wide exact 64-bit payload/MAC */
} GnoV66Config;

typedef struct {
    uint32_t mode;
    uint32_t workload;
    uint32_t num_producers;
    uint32_t ring_size;
    uint32_t batch_size;
    uint32_t slice_len;
    uint32_t yield_after_spins;
    uint32_t simd_width_bits;
    double   elapsed_us;
    double   msgs_per_sec;
    double   effective_gb_per_sec;
    uint64_t ipc_xor_64;
    uint64_t rpc_xor_64;
    uint64_t epoch_xor_64;
    uint64_t msgs_sent;
    uint64_t msgs_delivered;
    uint64_t cap_faults;
    uint64_t epochs_synced;
    uint64_t payload_copied_bytes;
    uint64_t atomic_pubs;
    uint64_t cas_retries;
    uint64_t hot_alloc_calls;
    uint64_t yields_issued;
} GnoV66BenchResult;

int gno_v66_run_bench(
    uint32_t mode,
    uint32_t workload,
    uint32_t n_msgs,
    uint32_t seed,
    const GnoV66Config *cfg,
    GnoV66BenchResult *out
);

#endif /* GNO_KERNEL_ABI_V66_H */
