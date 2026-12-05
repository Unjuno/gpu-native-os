/* GPU-Native OS v3.3 IPC & Multi-Process DAG Kernel ABI (C11 & SM70+ CUDA)
 *
 * Extends v3.2 GNO-C predicated ISA with:
 *  - GNO_OP_IN0: reads the incoming stream word `in0[tid]` from an upstream IPC pipe
 *  - GnoIpcChannel: lock-free GPU-resident ring/pipe descriptor (zero host copies)
 */
#ifndef GNO_V33_KERNEL_ABI_H
#define GNO_V33_KERNEL_ABI_H

#include "../v32/kernel_abi_v32.h"

#define GNO_OP_IN0   14   /* rd = in0[tid] (upstream IPC pipe word, or tid if root) */

typedef struct {
    volatile uint32_t head;
    volatile uint32_t tail;
    uint32_t          capacity;
    uint32_t          bytes_transferred;
} GnoIpcChannel;

typedef struct {
    uint32_t n_tasks;
    uint32_t r0_sum;
    uint32_t r0_xor;
    uint32_t sample_r0[4];
    uint32_t ipc_bytes_moved;
    double   elapsed_us;
} GnoDagResult;

#endif /* GNO_V33_KERNEL_ABI_H */
