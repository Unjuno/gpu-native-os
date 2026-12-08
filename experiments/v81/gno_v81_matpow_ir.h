#ifndef GNO_V81_MATPOW_IR_H
#define GNO_V81_MATPOW_IR_H

#include <stdint.h>

#define GNO_V81_DIM        64u
#define GNO_V81_CONST_LANE 63u

#define GNO_V81_OP_MOV     0u
#define GNO_V81_OP_ADD     1u
#define GNO_V81_OP_SUB     2u
#define GNO_V81_OP_ADDI    3u
#define GNO_V81_OP_MULI    4u
#define GNO_V81_OP_MAC     5u
#define GNO_V81_OP_SWAP    6u
#define GNO_V81_OP_LOADI   7u

#define GNO_V81_OP_XOR     8u
#define GNO_V81_OP_SHR     9u
#define GNO_V81_OP_ANDI    10u
#define GNO_V81_OP_CMOV_NZ 11u

#define GNO_V81_MODE_DIRECT  0u
#define GNO_V81_MODE_MATPOW  1u
#define GNO_V81_MODE_AUTO    2u

typedef struct {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
} GnoV81Instr;

typedef struct {
    uint32_t mode_requested;
    uint32_t mode_selected;
    uint32_t n_instr;
    uint32_t iters;
    uint32_t batch_size;
    uint32_t n_segments;
    uint32_t n_fused_segments;
    uint32_t nnz_final;
    double   compile_us;
    double   exec_us;
    double   total_us;
    double   g_eff_ops_per_sec;
    uint64_t state_xor_64;
    uint32_t avx512_active;
} GnoV81BenchResult;

int gno_v81_run_loop_bench(
    const GnoV81Instr *body,
    uint32_t n_instr,
    uint32_t iters,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV81BenchResult *out
);

int gno_v81_run_mixed_ir_bench(
    const GnoV81Instr *prog,
    uint32_t n_instr,
    uint32_t batch_size,
    uint32_t mode,
    uint32_t tx_abort_every,
    uint32_t seed,
    GnoV81BenchResult *out
);

#endif
