/* GPU-Native OS v6.0 ABI (`GNO-OMNI`):
 * First-Principles General-Purpose 32/64-bit Deterministic ISA +
 * Unified 64B-Aligned SIMD4 Bucketed Transactional Arena +
 * Zero-Oracle Adaptive Loop-Hoisted Probing + Direct Framebuffer Tile I/O.
 */
#ifndef GNO_KERNEL_ABI_V60_H
#define GNO_KERNEL_ABI_V60_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V60_MAX_REGS          16u
#define GNO_V60_NUM_PAGES         256u
#define GNO_V60_WORDS_PER_PAGE    512u
#define GNO_V60_TOTAL_KEYS        (GNO_V60_NUM_PAGES * GNO_V60_WORDS_PER_PAGE) /* 131,072 words (1 MiB) */
#define GNO_V60_FB_WIDTH          64u
#define GNO_V60_FB_HEIGHT         64u
#define GNO_V60_FB_PIXELS         (GNO_V60_FB_WIDTH * GNO_V60_FB_HEIGHT)
#define GNO_V60_MAX_PROCS         16u
#define GNO_V60_MAX_PROG_LEN      1024u
#define GNO_V60_MAX_CKPTS         8u

/* Probe step modes */
#define GNO_V60_PROBE_LINEAR      0u
#define GNO_V60_PROBE_QUAD        1u
#define GNO_V60_PROBE_ADAPTIVE    2u

/* Filter granularities */
#define GNO_V60_FILTER_PAGE       0u
#define GNO_V60_FILTER_LINE128    1u
#define GNO_V60_FILTER_SECTOR64   2u

/* Capability permission bits */
#define GNO_V60_CAP_READ          1u
#define GNO_V60_CAP_WRITE         2u
#define GNO_V60_CAP_IPC           4u
#define GNO_V60_CAP_FB            8u

/* Deterministic trap codes */
#define GNO_V60_TRAP_NONE         0u
#define GNO_V60_TRAP_HALT         1u
#define GNO_V60_TRAP_BUDGET       2u
#define GNO_V60_TRAP_CAP_FAULT    3u
#define GNO_V60_TRAP_BAD_OP       4u
#define GNO_V60_TRAP_TX_ABORT     5u

/* GNO-OMNI ISA v1 Opcodes (64-bit fixed-width instruction word):
 * Layout: [op:8][rd:4][rs1:4][rs2:4][flags:4][imm:40 (signed/unsigned)]
 * Stored in a clean struct for ABI clarity across C, CUDA, WGSL, and Python oracle.
 */
enum GnoV60Opcode {
    GNO_OP_NOP        = 0,
    GNO_OP_MOVI       = 1,   /* r[rd] = (uint64_t)imm */
    GNO_OP_ADD64      = 2,   /* r[rd] = r[rs1] + r[rs2] (mod 2^64) */
    GNO_OP_SUB64      = 3,   /* r[rd] = r[rs1] - r[rs2] (mod 2^64) */
    GNO_OP_MUL64      = 4,   /* r[rd] = r[rs1] * r[rs2] (mod 2^64) */
    GNO_OP_ADD32      = 5,   /* r[rd] = (uint32_t)(r[rs1] + r[rs2]) (zero-extended) */
    GNO_OP_SUB32      = 6,   /* r[rd] = (uint32_t)(r[rs1] - r[rs2]) (zero-extended) */
    GNO_OP_XOR64      = 7,   /* r[rd] = r[rs1] ^ r[rs2] */
    GNO_OP_AND64      = 8,   /* r[rd] = r[rs1] & r[rs2] */
    GNO_OP_OR64       = 9,   /* r[rd] = r[rs1] | r[rs2] */
    GNO_OP_SHL64      = 10,  /* r[rd] = r[rs1] << (r[rs2] & 63) */
    GNO_OP_SHR64      = 11,  /* r[rd] = r[rs1] >> (r[rs2] & 63) (logical) */
    GNO_OP_SAR64      = 12,  /* r[rd] = (uint64_t)((int64_t)r[rs1] >> (r[rs2] & 63)) */
    GNO_OP_ADDI64     = 13,  /* r[rd] = r[rs1] + (uint64_t)imm */
    GNO_OP_BEQ        = 14,  /* if (r[rs1] == r[rs2]) pc = (uint32_t)imm */
    GNO_OP_BNE        = 15,  /* if (r[rs1] != r[rs2]) pc = (uint32_t)imm */
    GNO_OP_BLT        = 16,  /* if (r[rs1] <  r[rs2]) pc = (uint32_t)imm (unsigned) */
    GNO_OP_JMP        = 17,  /* pc = (uint32_t)imm */
    GNO_OP_LD64       = 18,  /* r[rd] = arena_read((r[rs1] + imm) & KEY_MASK) */
    GNO_OP_ST64       = 19,  /* arena_write((r[rs1] + imm) & KEY_MASK, r[rs2]) */
    GNO_OP_TX_BEGIN   = 20,  /* begin atomic transaction */
    GNO_OP_TX_COMMIT  = 21,  /* commit transaction (discard undo log) */
    GNO_OP_TX_ABORT   = 22,  /* rollback transaction via O(1) slot-direct undo */
    GNO_OP_IPC_SEND   = 23,  /* send capability-checked word r[rs2] to proc r[rs1] */
    GNO_OP_IPC_RECV   = 24,  /* r[rd] = recv from proc's IPC ring (or 0 if empty) */
    GNO_OP_FB_PLOT    = 25,  /* plot pixel fb[(r[rs1] & 4095)] = (uint32_t)r[rs2] */
    GNO_OP_HALT       = 26   /* clean deterministic halt */
};

typedef struct {
    uint8_t  op;
    uint8_t  rd;
    uint8_t  rs1;
    uint8_t  rs2;
    int32_t  imm;
} GnoV60Insn;

typedef struct {
    uint32_t load_factor_pct;   /* 55, 70, 80 */
    uint32_t probe_step_mode;   /* 0=linear, 1=quad, 2=adaptive */
    uint32_t filter_gran;       /* 0=page, 1=line128, 2=sector64 */
    uint32_t promote_thresh;    /* 8, 16, 32, 64 */
    uint32_t skew_mult;         /* 8, 12, 16, 24 */
    uint32_t hash_fn;           /* 0=mul32, 1=xorshift, 2=splitmix32 */
    uint32_t pre_promote_rec;   /* 0, 1 */
    uint32_t use_avx2_probe;    /* 0=SSE2/scalar, 1=SIMD4/AVX2 */
} GnoV60Config;

typedef struct {
    uint32_t trap_code;
    uint32_t steps_executed;
    uint32_t tx_commits;
    uint32_t tx_aborts;
    uint32_t cap_faults;
    uint32_t fb_writes;
    uint64_t reg_xor_64;
    uint64_t mem_xor_64;
    uint64_t ipc_xor_64;
    uint64_t fb_xor_64;
    uint64_t regs[GNO_V60_MAX_REGS];
} GnoV60IsaResult;

typedef struct {
    double   elapsed_us;
    double   exec_us;
    double   ipc_us;
    double   ckpt_us;
    double   recover_us;
    double   m_ops_per_sec;
    uint32_t workers_used;
    uint32_t n_ops;
    uint64_t retained_bytes;
    uint64_t written_bytes;
    uint64_t bucket_overflows;
    uint64_t adaptive_quad_selected;
    uint64_t pages_promoted;
    uint64_t slot_direct_undos;
    uint64_t read_xor_64;
    uint64_t ipc_xor_64;
    uint64_t recovered_xor_64;
    uint64_t fb_xor_64;
    uint64_t isa_reg_xor_64;
} GnoV60BenchResult;

/* Execute a general-purpose GNO-OMNI ISA v1 program on the unified Bucket4_60 arena */
int gno_v60_run_isa_program(
    const GnoV60Insn *prog,
    uint32_t prog_len,
    uint32_t max_steps,
    uint32_t cap_perms,
    uint32_t key_limit,
    uint64_t seed,
    const GnoV60Config *cfg,
    GnoV60IsaResult *out
);

/* Run full multi-regime OS benchmark (mode: 0=scalar/POSIX-style baseline, 1=v60_omni_simd4) */
int gno_v60_run_bench(
    uint32_t mode,
    uint32_t workers,
    uint32_t n_ops,
    uint32_t regime,
    uint64_t seed,
    const GnoV60Config *cfg,
    GnoV60BenchResult *out
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V60_H */
