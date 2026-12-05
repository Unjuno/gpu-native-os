/* GPU-Native OS v3.1 Unified Kernel ABI (C11 & SM70+ CUDA)
 *
 * Extends v3.0's flat GPU-resident GNO-VFS / GNO-TTY / GNO-GFX ABI with:
 *  - GNOB binary instruction struct (`GnoInst`) for zero-copy execution straight from VFS
 *  - Kernel Process Table (`GnoProcTable`) tracking real executed GPU-native processes
 */
#ifndef GNO_V31_KERNEL_ABI_H
#define GNO_V31_KERNEL_ABI_H

#include "../v30/kernel_abi.h"

#define GNO_OP_HALT  0
#define GNO_OP_MOVI  1
#define GNO_OP_ADD   2
#define GNO_OP_SUB   3
#define GNO_OP_MUL   4
#define GNO_OP_XOR   5
#define GNO_OP_TID   6
#define GNO_OP_SHL   7
#define GNO_OP_SHR   8

#define GNO_MAX_INSTS     64
#define GNO_MAX_PROCS     32
#define GNO_EXEC_TILE     256   /* 256 * 4B = 1 KB/reg -> 8 KB/tile, 100% L1d-resident */

typedef struct {
    uint8_t  op;
    uint8_t  rd;
    uint8_t  ra;
    uint8_t  rb;
    uint32_t imm;
} GnoInst;

typedef struct {
    uint32_t n_tasks;
    uint32_t r0_sum;
    uint32_t r0_xor;
    uint32_t sample_r0[4];
    double   elapsed_us;
} GnoExecResult;

typedef struct {
    uint32_t pid;
    uint8_t  prio;        /* 0=RT, 1=INT, 2=BATCH */
    uint8_t  state;       /* 0=FREE, 1=RUNNING, 2=DONE */
    uint8_t  backend;     /* 0=INTERP, 1=SOA_SIMD, 2=JIT */
    uint8_t  _pad;
    uint32_t n_tasks;
    uint32_t r0_sum;
    uint32_t r0_xor;
    double   elapsed_us;
    char     name[GNO_NAME_MAX];
} GnoProcEntry;

typedef struct {
    uint32_t     next_pid;
    uint32_t     count;
    GnoProcEntry entries[GNO_MAX_PROCS];
} GnoProcTable;

#endif /* GNO_V31_KERNEL_ABI_H */
