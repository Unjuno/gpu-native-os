/* GPU-Native OS v3.2 Extended Kernel ABI (C11 & SM70+ CUDA)
 *
 * Extends v3.1 GNOB ISA with warp-divergence-free predicated instructions:
 *  - GNO_OP_AND, GNO_OP_OR, GNO_OP_CMPLT, GNO_OP_CMPEQ, GNO_OP_SEL (predicated select)
 *  - Expands register file to 16 32-bit virtual registers (r0..r15) for high-level GNO-C.
 */
#ifndef GNO_V32_KERNEL_ABI_H
#define GNO_V32_KERNEL_ABI_H

#include "../v31/kernel_abi_v31.h"

#define GNO_OP_AND    9   /* rd = ra & rb */
#define GNO_OP_OR    10   /* rd = ra | rb */
#define GNO_OP_CMPLT 11   /* rd = (ra < rb) ? 1u : 0u */
#define GNO_OP_CMPEQ 12   /* rd = (ra == rb) ? 1u : 0u */
#define GNO_OP_SEL   13   /* rd = (imm_pred_reg ? ra : rb) where imm = pred_reg */

#define GNO_V32_REGS      16
#define GNO_V32_MAX_INSTS 256

#endif /* GNO_V32_KERNEL_ABI_H */
