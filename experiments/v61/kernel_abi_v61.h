/* GPU-Native OS v6.1 ABI (`GNO-UNI`):
 * First-Principles Universal GPU-Native OS Kernel
 *   - Warp-Cooperative 64-bit Bytecode VM (GNO-ISA v2)
 *   - Unified Capability-Addressed Arena Fabric (KV + Zero-Copy IPC + Direct Framebuffer + Tensor Compute)
 *   - Decoupled 64B KeyBlock16 / 128B ValBlock16 AVX-512/AVX2/SSE2 Arena
 *   - Zero-Alloc All-Phase Execution & O(K_dirty) 1-Bit Epoch Snapshot/Recovery
 *   - Portable Multi-Backend Spec: C11 SIMD, CUDA SM70+/SM90+, WebGPU WGSL
 */
#ifndef GNO_KERNEL_ABI_V61_H
#define GNO_KERNEL_ABI_V61_H

#include <stdint.h>

/* Architectural limits (dynamic per-run sizing up to these ceilings) */
#define GNO_V61_MAX_ACTORS      64u
#define GNO_V61_MAX_CAPS        256u
#define GNO_V61_MAX_BUCKETS     4096u
#define GNO_V61_BUCKET_WAYS     16u
#define GNO_V61_MAX_SLOTS       (GNO_V61_MAX_BUCKETS * GNO_V61_BUCKET_WAYS)
#define GNO_V61_NUM_REGS        16u
#define GNO_V61_FB_PIXELS       4096u   /* 64x64 RGBA32 direct framebuffer */
#define GNO_V61_TENSOR_LEN      4096u   /* 4096 int64 elements in unified arena */

/* Capability permission bits */
#define GNO_V61_CAP_READ        (1u << 0)
#define GNO_V61_CAP_WRITE       (1u << 1)
#define GNO_V61_CAP_IPC         (1u << 2)
#define GNO_V61_CAP_FB          (1u << 3)
#define GNO_V61_CAP_TENSOR      (1u << 4)
#define GNO_V61_CAP_GRANT       (1u << 5)

/* Execution modes */
#define GNO_V61_MODE_POSIX_EMU  0u  /* Traditional copy-based POSIX/CRIU baseline */
#define GNO_V61_MODE_UNI_SCALAR 1u  /* GNO-UNI Unified Fabric (scalar probe) */
#define GNO_V61_MODE_UNI_SIMD16 2u  /* GNO-UNI Unified Fabric (AVX-512/AVX2 16-way SIMD) */

/* Workloads */
#define GNO_V61_WL_TX_KV        0u  /* Transactional KV store + epoch crash recovery */
#define GNO_V61_WL_IPC_PIPE     1u  /* Zero-copy capability IPC pipeline + revocation */
#define GNO_V61_WL_FB_RENDER    2u  /* Direct GPU framebuffer compositor */
#define GNO_V61_WL_TENSOR_SVC   3u  /* Unified-arena tensor dot/saxpy compute service */
#define GNO_V61_WL_MIXED_OS     4u  /* All 4 heterogeneous OS services concurrently */

/* GNO-ISA v2 Bytecode Opcodes (64-bit fixed-width instruction word)
 * Encoding:
 *   bits [63:56] opcode (8 bits)
 *   bits [55:52] rd     (4 bits)
 *   bits [51:48] rs1    (4 bits)
 *   bits [47:44] rs2    (4 bits)
 *   bits [43:32] cap_id (12 bits)
 *   bits [31:0]  imm32  (32 bits, unsigned)
 */
#define GNO_OP_NOP          0x00u
#define GNO_OP_MOVI         0x01u  /* r[rd] = imm32 */
#define GNO_OP_ADD          0x02u  /* r[rd] = r[rs1] + r[rs2] (mod 2^64) */
#define GNO_OP_SUB          0x03u  /* r[rd] = r[rs1] - r[rs2] (mod 2^64) */
#define GNO_OP_MUL          0x04u  /* r[rd] = r[rs1] * r[rs2] (mod 2^64) */
#define GNO_OP_XOR          0x05u  /* r[rd] = r[rs1] ^ r[rs2] */
#define GNO_OP_SHL          0x06u  /* r[rd] = r[rs1] << (imm32 & 63) */
#define GNO_OP_SHR          0x07u  /* r[rd] = r[rs1] >> (imm32 & 63) */
#define GNO_OP_MIX64        0x08u  /* r[rd] = splitmix64(r[rs1] ^ imm32) */
#define GNO_OP_TX_BEGIN     0x10u  /* Begin ACID transaction */
#define GNO_OP_TX_COMMIT    0x11u  /* Commit ACID transaction */
#define GNO_OP_TX_ABORT     0x12u  /* Abort & O(1) slot-direct rollback */
#define GNO_OP_KV_PUT       0x20u  /* Arena[cap_id].put(key=r[rs1], val=r[rs2]) */
#define GNO_OP_KV_GET       0x21u  /* r[rd] = Arena[cap_id].get(key=r[rs1]) */
#define GNO_OP_IPC_SEND     0x30u  /* Zero-copy cap handle send: base=r[rs1], len=imm32 */
#define GNO_OP_IPC_RECV     0x31u  /* Zero-copy cap read & hash into r[rd] */
#define GNO_OP_CAP_REVOKE   0x32u  /* Revoke cap_id (subsequent accesses fault) */
#define GNO_OP_FB_PLOT      0x40u  /* Framebuffer[r[rs1] & 4095] = (uint32_t)r[rs2] */
#define GNO_OP_TENSOR_MAC   0x50u  /* r[rd] += TensorA[idx] * TensorB[idx] + r[rs2] */
#define GNO_OP_EPOCH_SNAP   0x60u  /* Trigger O(K_dirty) incremental epoch checkpoint */
#define GNO_OP_HALT         0xFFu

static inline uint64_t gno_v61_pack_insn(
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
    uint32_t num_actors;        /* Dynamic actor count (1..64) */
    uint32_t num_buckets;       /* Power of 2 (64..4096), 16 slots/bucket */
    uint32_t probe_quad;        /* 0 = linear, 1 = quadratic */
    uint32_t num_epochs;        /* Epoch checkpoints per run */
    uint32_t workers;           /* Worker threads (CPU emulation) */
} GnoV61Config;

typedef struct {
    uint32_t mode;
    uint32_t workload;
    uint32_t num_actors;
    uint32_t n_insns;
    uint32_t simd_width_bits;   /* 512 (AVX-512), 256 (AVX2), 128 (SSE2), 64 (scalar) */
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
    uint64_t bucket_overflows;
} GnoV61BenchResult;

int gno_v61_run_bench(
    uint32_t mode,
    uint32_t workload,
    uint32_t n_ops,
    uint32_t seed,
    const GnoV61Config *cfg,
    GnoV61BenchResult *out
);

int gno_v61_exec_program(
    uint32_t mode,
    const uint64_t *insns,
    uint32_t n_insns,
    uint32_t seed,
    const GnoV61Config *cfg,
    GnoV61BenchResult *out
);

#endif /* GNO_KERNEL_ABI_V61_H */
