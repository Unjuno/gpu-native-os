/* GPU-Native OS v6.4 ABI (`GNO-UNI-LAZY-POOL`):
 *   1. Lazy-Miss-Gated AVX-512DQ 8-Wide `splitmix64` in `IPC_RECV` (fixes v6.3 dense ipc_pipe regression)
 *   2. Pattern-5 `GNO_SOP_IPC_PUT_SEND_RECV` Superinstruction Fusion (5 insns -> 1, -80% IPC dispatches)
 *   3. Persistent Spin-Wait `pthread` Worker Pool + Pre-Compiled Zero-Malloc Actor Programs
 *      (fixes v6.3 per-call pthread_create / glibc malloc contention)
 */
#ifndef GNO_KERNEL_ABI_V64_H
#define GNO_KERNEL_ABI_V64_H

#include <stdint.h>

#define GNO_V64_MAX_WORKERS     4u
#define GNO_V64_MAX_ACTORS      64u
#define GNO_V64_MAX_CAPS        256u
#define GNO_V64_MAX_BUCKETS     4096u
#define GNO_V64_BUCKET_WAYS     16u
#define GNO_V64_MAX_SLOTS       (GNO_V64_MAX_BUCKETS * GNO_V64_BUCKET_WAYS)
#define GNO_V64_NUM_REGS        16u
#define GNO_V64_FB_PIXELS       4096u
#define GNO_V64_TENSOR_LEN      4096u
#define GNO_V64_KEY_FILTER_BITS 32768u

#define GNO_V64_CAP_READ        (1u << 0)
#define GNO_V64_CAP_WRITE       (1u << 1)
#define GNO_V64_CAP_IPC         (1u << 2)
#define GNO_V64_CAP_FB          (1u << 3)
#define GNO_V64_CAP_TENSOR      (1u << 4)
#define GNO_V64_CAP_GRANT       (1u << 5)

#define GNO_V64_MODE_POSIX_EMU  0u
#define GNO_V64_MODE_V63_BASE   1u
#define GNO_V64_MODE_V64_OPT    2u

#define GNO_V64_WL_TX_KV        0u
#define GNO_V64_WL_IPC_PIPE     1u
#define GNO_V64_WL_FB_RENDER    2u
#define GNO_V64_WL_TENSOR_SVC   3u
#define GNO_V64_WL_MIXED_OS     4u

/* Standard GNO-ISA v2 Opcodes */
#define GNO_OP_NOP          0x00u
#define GNO_OP_MOVI         0x01u
#define GNO_OP_ADD          0x02u
#define GNO_OP_SUB          0x03u
#define GNO_OP_MUL          0x04u
#define GNO_OP_XOR          0x05u
#define GNO_OP_SHL          0x06u
#define GNO_OP_SHR          0x07u
#define GNO_OP_MIX64        0x08u
#define GNO_OP_TX_BEGIN     0x10u
#define GNO_OP_TX_COMMIT    0x11u
#define GNO_OP_TX_ABORT     0x12u
#define GNO_OP_KV_PUT       0x20u
#define GNO_OP_KV_GET       0x21u
#define GNO_OP_IPC_SEND     0x30u
#define GNO_OP_IPC_RECV     0x31u
#define GNO_OP_CAP_REVOKE   0x32u
#define GNO_OP_FB_PLOT      0x40u
#define GNO_OP_TENSOR_MAC   0x50u
#define GNO_OP_EPOCH_SNAP   0x60u
#define GNO_OP_HALT         0xFFu

/* Fused Superinstructions */
#define GNO_SOP_KV_PUT_MIX        0x80u
#define GNO_SOP_KV_GET_MIX        0x81u
#define GNO_SOP_FB_PLOT_IMM       0x82u
#define GNO_SOP_TENSOR_MAC_IMM    0x83u
#define GNO_SOP_IPC_PUT_SEND_RECV 0x84u

static inline uint64_t gno_v64_pack_insn(
    uint8_t op, uint8_t rd, uint8_t rs1, uint8_t rs2, uint16_t cap_id, uint32_t imm32
) {
    return ((uint64_t)op << 56)
         | ((uint64_t)(rd & 0xFu) << 52)
         | ((uint64_t)(rs1 & 0xFu) << 48)
         | ((uint64_t)(rs2 & 0xFu) << 44)
         | ((uint64_t)(cap_id & 0xFFFu) << 32)
         | (uint64_t)imm32;
}

typedef struct {
    uint32_t num_buckets;
    uint32_t probe_quad;
    uint32_t use_lazy_vec_ipc;  /* 1 = lazy miss-gated AVX-512DQ splitmix64 */
    uint32_t use_ipc_fusion;    /* 1 = enable Pattern-5 IPC_PUT_SEND_RECV fusion */
    uint32_t num_actors;
    uint32_t workers;           /* 1..4 via persistent spin-wait pool */
    uint32_t num_epochs;
} GnoV64Config;

typedef struct {
    uint32_t mode;
    uint32_t workload;
    uint32_t num_actors;
    uint32_t workers_used;
    uint32_t n_insns_orig;
    uint32_t n_insns_fused;
    uint32_t simd_width_bits;
    double   elapsed_us;
    double   exec_us;
    double   ipc_us;
    double   ckpt_us;
    double   recover_us;
    double   m_insns_per_sec;
    uint64_t kv_xor_64;
    uint64_t ipc_xor_64;
    uint64_t fb_xor_64;
    uint64_t tensor_xor_64;
    uint64_t recovered_xor_64;
    uint64_t committed_tx;
    uint64_t aborted_tx;
    uint64_t committed_writes;
    uint64_t slot_direct_undos;
    uint64_t ipc_msgs_delivered;
    uint64_t ipc_payload_copied_bytes;
    uint64_t cap_faults;
    uint64_t fb_pixels_written;
    uint64_t tensor_macs;
    uint64_t ckpt_bytes_written;
    uint64_t hot_alloc_calls;
    uint64_t lazy_vdef_skipped;
    uint64_t superinsns_fused;
    uint64_t bucket_overflows;
} GnoV64BenchResult;

int gno_v64_run_bench(
    uint32_t mode,
    uint32_t workload,
    uint32_t n_ops,
    uint32_t seed,
    const GnoV64Config *cfg,
    GnoV64BenchResult *out
);

int gno_v64_exec_program(
    uint32_t mode,
    const uint64_t *insns,
    uint32_t n_insns,
    uint32_t seed,
    const GnoV64Config *cfg,
    GnoV64BenchResult *out
);

void gno_v64_pool_shutdown(void);

#endif /* GNO_KERNEL_ABI_V64_H */
