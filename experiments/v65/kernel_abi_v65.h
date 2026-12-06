/* GPU-Native OS v6.5 ABI (`GNO-XACTOR-IPC`):
 *   Lock-Free Cross-Actor Capability-Checked Zero-Copy IPC Ring,
 *   In-Band Epoch Revocation Barriers, and Adaptive Batch-Amortized Acquisition.
 *
 * Compares 3 real cross-thread IPC architectures under bit-exact 64-bit semantics:
 *   - MODE 0 (`posix_pipe`)  : Real Linux `pipe()` syscalls (`write`/`read`) + kernel copies
 *   - MODE 1 (`posix_mutex`) : `pthread_mutex_t`/`pthread_cond_t` + `malloc`/`memcpy`/`free`
 *   - MODE 2 (`gno_lf_ring`) : 64B-padded C11 `_Atomic` lock-free capability arena ring
 *                              (`0 B` payload copied, `0` hot allocs, `0` syscalls, batched fences)
 */
#ifndef GNO_KERNEL_ABI_V65_H
#define GNO_KERNEL_ABI_V65_H

#include <stdint.h>

#define GNO_V65_MAX_CAPS        64u
#define GNO_V65_MAX_SLICE_LEN   32u
#define GNO_V65_MAX_RING_SIZE   4096u

#define GNO_V65_MODE_POSIX_PIPE  0u
#define GNO_V65_MODE_POSIX_MUTEX 1u
#define GNO_V65_MODE_GNO_LF_RING 2u

#define GNO_V65_WL_SPSC_PIPE     0u
#define GNO_V65_WL_EPOCH_REVOKE  1u
#define GNO_V65_WL_BIDIR_RPC     2u

typedef struct {
    uint32_t ring_size;        /* power-of-2 in [64, 4096], default 1024 */
    uint32_t batch_size;       /* atomic fence amortization batch in [1, 128], default 16 */
    uint32_t slice_len;        /* uint64 words per message in [8, 32], default 16 (128 B) */
    uint32_t num_epochs;       /* default 8 */
    uint32_t spin_pause;       /* 0 = tight spin, 1 = _mm_pause() backoff */
    uint32_t use_simd_payload; /* 1 = AVX-512DQ 8-wide exact 64-bit payload/MAC */
} GnoV65Config;

typedef struct {
    uint32_t mode;
    uint32_t workload;
    uint32_t ring_size;
    uint32_t batch_size;
    uint32_t slice_len;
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
    uint64_t syscalls_issued;
    uint64_t atomic_pubs;
    uint64_t hot_alloc_calls;
    uint64_t spin_waits;
} GnoV65BenchResult;

int gno_v65_run_bench(
    uint32_t mode,
    uint32_t workload,
    uint32_t n_msgs,
    uint32_t seed,
    const GnoV65Config *cfg,
    GnoV65BenchResult *out
);

#endif /* GNO_KERNEL_ABI_V65_H */
