/* GPU-Native OS v6.2 ABI (`GNO-UNI-OPT`):
 * First-Principles Optimization of Universal GNO-ISA v2 Bytecode OS:
 *   1. L1-Resident 4 KiB 1-Bit Conservative Key-Presence Filter (skips absent IPC/KV probes)
 *   2. Reverse-Order Epoch Recovery + 1-Bit Exact Dedup + Insert-Only AVX-512 Replay
 *   3. AVX-512 8-Wide 64-Bit Integer Vectorized Tensor MAC (`_mm512_mullo_epi64`)
 *   4. Computed-Goto Direct-Threaded Bytecode Dispatch + Hoisted `noinline` Mode Loops
 *   5. Configurable Optimization Flags for Equal-Budget Policy Search
 *      (Compact Ordinal NIG-TS vs Evolutionary Strategy vs Random Search)
 */
#ifndef GNO_KERNEL_ABI_V62_H
#define GNO_KERNEL_ABI_V62_H

#include <stdint.h>

#define GNO_V62_MAX_ACTORS      64u
#define GNO_V62_MAX_CAPS        256u
#define GNO_V62_MAX_BUCKETS     4096u
#define GNO_V62_BUCKET_WAYS     16u
#define GNO_V62_MAX_SLOTS       (GNO_V62_MAX_BUCKETS * GNO_V62_BUCKET_WAYS)
#define GNO_V62_NUM_REGS        16u
#define GNO_V62_FB_PIXELS       4096u
#define GNO_V62_TENSOR_LEN      4096u
#define GNO_V62_KEY_FILTER_BITS 32768u  /* 4 KiB L1-resident bitmap */

/* Capability permission bits */
#define GNO_V62_CAP_READ        (1u << 0)
#define GNO_V62_CAP_WRITE       (1u << 1)
#define GNO_V62_CAP_IPC         (1u << 2)
#define GNO_V62_CAP_FB          (1u << 3)
#define GNO_V62_CAP_TENSOR      (1u << 4)
#define GNO_V62_CAP_GRANT       (1u << 5)

/* Execution modes */
#define GNO_V62_MODE_POSIX_EMU  0u
#define GNO_V62_MODE_V61_BASE   1u  /* v6.1 baseline (AVX-512 KV only, no filter/rev-rec/vec-tensor/threaded) */
#define GNO_V62_MODE_V62_OPT    2u  /* v6.2 configurable optimized engine */

/* Workloads */
#define GNO_V62_WL_TX_KV        0u
#define GNO_V62_WL_IPC_PIPE     1u
#define GNO_V62_WL_FB_RENDER    2u
#define GNO_V62_WL_TENSOR_SVC   3u
#define GNO_V62_WL_MIXED_OS     4u

/* GNO-ISA v2 Opcodes (100% ABI-compatible with v6.1) */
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

static inline uint64_t gno_v62_pack_insn(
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
    uint32_t num_buckets;       /* Power of 2: 256, 512, 1024, 2048 */
    uint32_t probe_quad;        /* 0 = linear, 1 = quadratic */
    uint32_t use_key_filter;    /* 0 = off, 1 = 4 KiB L1 1-bit key-presence filter */
    uint32_t use_rev_rec;       /* 0 = forward replay, 1 = reverse-order dedup insert-only replay */
    uint32_t use_vec_tensor;    /* 0 = scalar MAC, 1 = AVX-512/AVX2 vectorized 64-bit MAC */
    uint32_t use_threaded;      /* 0 = switch loop, 1 = computed-goto direct-threaded dispatch */
    uint32_t num_epochs;        /* Epoch checkpoints per run */
} GnoV62Config;

typedef struct {
    uint32_t mode;
    uint32_t workload;
    uint32_t n_insns;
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
    uint64_t filter_probes_skipped;
    uint64_t rev_rec_dups_skipped;
    uint64_t bucket_overflows;
} GnoV62BenchResult;

int gno_v62_run_bench(
    uint32_t mode,
    uint32_t workload,
    uint32_t n_ops,
    uint32_t seed,
    const GnoV62Config *cfg,
    GnoV62BenchResult *out
);

int gno_v62_exec_program(
    uint32_t mode,
    const uint64_t *insns,
    uint32_t n_insns,
    uint32_t seed,
    const GnoV62Config *cfg,
    GnoV62BenchResult *out
);

#endif /* GNO_KERNEL_ABI_V62_H */
