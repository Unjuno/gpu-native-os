/* GPU-Native OS v6.7 ABI (`GNO-MICROKERNEL-E2E`):
 *   Unified End-to-End Multi-Service GPU-Native Microkernel combining:
 *     - 3 concurrent Client Actor threads -> 1 Kernel Service Router thread
 *       over v6.6's 64B-padded lock-free Sharded-SPSC MPSC capability mesh
 *     - Live multi-service dispatch: Transactional KV (with O(1) slot-direct undo),
 *       Direct 64x64 Framebuffer Blit, AVX-512DQ 8-Wide Exact 64-Bit Tensor MAC,
 *       In-Band Per-Client CAP_REVOKE Epoch Barriers, O(K_dirty) 1-Bit Snapshots,
 *       and O(1) Slot-Direct Reverse Crash Recovery
 *   Benchmarked bit-exact against a real multi-threaded POSIX Microkernel baseline
 *   (`pthread_mutex` + `malloc`/`memcpy` IPC + full-table CRIU snapshot).
 */
#ifndef GNO_KERNEL_ABI_V67_H
#define GNO_KERNEL_ABI_V67_H

#include <stdint.h>

#define GNO_V67_NUM_CLIENTS     3u
#define GNO_V67_MAX_CAPS        64u
#define GNO_V67_SLICE_WORDS     16u
#define GNO_V67_RING_SIZE       1024u
#define GNO_V67_BUCKETS         1024u
#define GNO_V67_BUCKET_WAYS     16u
#define GNO_V67_MAX_SLOTS       (GNO_V67_BUCKETS * GNO_V67_BUCKET_WAYS)
#define GNO_V67_FB_PIXELS       4096u
#define GNO_V67_TENSOR_LEN      4096u

#define GNO_V67_MODE_POSIX_UKERNEL  0u
#define GNO_V67_MODE_GNO_BASE       1u
#define GNO_V67_MODE_GNO_OPT        2u

#define GNO_V67_WL_MIXED_MICROKERNEL 0u  /* KV TX + FB Blit + Tensor MAC + Epoch Revoke */
#define GNO_V67_WL_TX_HEAVY          1u  /* 75% Transactional KV (25% abort) + 25% Tensor/FB */
#define GNO_V67_WL_AI_DISPLAY        2u  /* 50% Tensor MAC + 50% Framebuffer Blit */

typedef struct {
    uint32_t batch_size;        /* atomic fence amortization batch (1 for base, 64 for opt) */
    uint32_t yield_after_spins; /* 0 = pure spin, 256 = hybrid spin-yield */
    uint32_t use_simd;          /* 1 = AVX-512 16-way KV + AVX-512DQ 8-wide Tensor/Payload */
    uint32_t num_epochs;        /* default 8 */
} GnoV67Config;

typedef struct {
    uint32_t mode;
    uint32_t workload;
    uint32_t num_clients;
    uint32_t simd_width_bits;
    double   elapsed_us;
    double   service_us;
    double   ckpt_us;
    double   recover_us;
    double   reqs_per_sec;
    uint64_t kv_xor_64;
    uint64_t fb_xor_64;
    uint64_t tensor_xor_64;
    uint64_t epoch_xor_64;
    uint64_t recovered_xor_64;
    uint64_t reqs_sent;
    uint64_t reqs_served;
    uint64_t committed_tx;
    uint64_t aborted_tx;
    uint64_t slot_direct_undos;
    uint64_t fb_pixels_blitted;
    uint64_t tensor_macs;
    uint64_t cap_faults;
    uint64_t epochs_synced;
    uint64_t ckpt_bytes_written;
    uint64_t ipc_copied_bytes;
    uint64_t hot_alloc_calls;
    uint64_t atomic_pubs;
    uint64_t yields_issued;
} GnoV67BenchResult;

int gno_v67_run_bench(
    uint32_t mode,
    uint32_t workload,
    uint32_t n_reqs,
    uint32_t seed,
    const GnoV67Config *cfg,
    GnoV67BenchResult *out
);

#endif /* GNO_KERNEL_ABI_V67_H */
