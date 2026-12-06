/* GPU-Native OS v6.2 ABI (`GNO-MULTI-WARP`):
 * Multi-ASID (32 Concurrent Processes) Persistent Warp Scheduler +
 * Decoupled 16-Way AVX-512 / 8-Way AVX2 / 4-Way SSE2 SoA Key-Block Arena +
 * Zero-Oracle Closed-Loop In-Kernel Auto-Adaptation + General-Purpose 32/64-bit ISA.
 */
#ifndef GNO_KERNEL_ABI_V62_H
#define GNO_KERNEL_ABI_V62_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V62_NUM_ASIDS         32u
#define GNO_V62_NUM_PAGES         256u
#define GNO_V62_WORDS_PER_PAGE    512u
#define GNO_V62_KEYS_PER_ASID     (GNO_V62_NUM_PAGES * GNO_V62_WORDS_PER_PAGE)
#define GNO_V62_FB_PIXELS         4096u
#define GNO_V62_MAX_REGS          16u
#define GNO_V62_MAX_CKPTS         8u

#define GNO_V62_SIMD_SCALAR       0u
#define GNO_V62_SIMD_SSE2_4       1u
#define GNO_V62_SIMD_AVX2_8       2u
#define GNO_V62_SIMD_AVX512_16    3u

#define GNO_V62_CAP_READ          1u
#define GNO_V62_CAP_WRITE         2u
#define GNO_V62_CAP_IPC           4u
#define GNO_V62_CAP_FB            8u

#define GNO_V62_TRAP_NONE         0u
#define GNO_V62_TRAP_HALT         1u
#define GNO_V62_TRAP_BUDGET       2u
#define GNO_V62_TRAP_CAP_FAULT    3u
#define GNO_V62_TRAP_BAD_OP       4u

enum GnoV62Opcode {
    GNO62_OP_NOP       = 0,
    GNO62_OP_MOVI      = 1,
    GNO62_OP_ADD64     = 2,
    GNO62_OP_SUB64     = 3,
    GNO62_OP_MUL64     = 4,
    GNO62_OP_ADD32     = 5,
    GNO62_OP_SUB32     = 6,
    GNO62_OP_XOR64     = 7,
    GNO62_OP_SHL64     = 8,
    GNO62_OP_SHR64     = 9,
    GNO62_OP_SAR64     = 10,
    GNO62_OP_BLT       = 11,
    GNO62_OP_BEQ       = 12,
    GNO62_OP_JMP       = 13,
    GNO62_OP_LD64      = 14,
    GNO62_OP_ST64      = 15,
    GNO62_OP_TX_BEGIN  = 16,
    GNO62_OP_TX_COMMIT = 17,
    GNO62_OP_TX_ABORT  = 18,
    GNO62_OP_IPC_SEND  = 19,
    GNO62_OP_IPC_RECV  = 20,
    GNO62_OP_FB_PLOT   = 21,
    GNO62_OP_HALT      = 22
};

typedef struct {
    uint8_t  op;
    uint8_t  rd;
    uint8_t  rs1;
    uint8_t  rs2;
    int32_t  imm;
} GnoV62Insn;

typedef struct {
    uint32_t simd_tier;
    uint32_t load_factor_pct;
    uint32_t promote_thresh;
    uint32_t autopilot;
    uint32_t num_asids;
    uint32_t workers;
} GnoV62Config;

typedef struct {
    uint32_t asids_completed;
    uint32_t total_steps;
    uint32_t total_ipc_msgs;
    uint32_t total_tx_aborts;
    uint32_t total_cap_faults;
    uint64_t reg_xor_64;
    uint64_t mem_xor_64;
    uint64_t ipc_xor_64;
    uint64_t fb_xor_64;
} GnoV62MultiIsaResult;

typedef struct {
    double   elapsed_us;
    double   exec_us;
    double   ipc_us;
    double   ckpt_us;
    double   recover_us;
    double   m_ops_per_sec;
    uint32_t workers_used;
    uint32_t num_asids;
    uint32_t n_ops_total;
    uint32_t simd_tier_used;
    uint64_t retained_bytes;
    uint64_t written_bytes;
    uint64_t bucket_overflows;
    uint64_t pages_promoted;
    uint64_t autopilot_switches;
    uint64_t slot_direct_undos;
    uint64_t read_xor_64;
    uint64_t ipc_xor_64;
    uint64_t recovered_xor_64;
    uint64_t fb_xor_64;
    uint64_t isa_reg_xor_64;
} GnoV62BenchResult;

int gno_v62_run_multi_asid_isa(
    const GnoV62Insn *prog,
    uint32_t prog_len,
    uint32_t num_asids,
    uint32_t max_steps,
    uint32_t cap_perms,
    uint64_t seed,
    const GnoV62Config *cfg,
    GnoV62MultiIsaResult *out
);

int gno_v62_run_multi_bench(
    uint32_t mode,
    uint32_t n_ops_per_asid,
    uint32_t regime,
    uint64_t seed,
    const GnoV62Config *cfg,
    GnoV62BenchResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V62_H */
