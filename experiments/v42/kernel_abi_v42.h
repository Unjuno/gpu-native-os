/* GPU-Native OS v4.2 ABI: Shootdown-Free Epoch-Tagged Virtual Memory & Warp-TLB (GNO-VM)
 *
 * First-principles design:
 *   - Replaces x86-64 4-level pointer-chasing radix page tables and cross-core IPI TLB shootdowns.
 *   - 2-level flat GPU page table (64 L1 x 64 L2 = 4,096 virtual pages per ASID, 4 KiB pages).
 *   - Packed 64-bit PTE: (phys_page << 32) | (epoch << 8) | perm_bits (R=1, W=2, X=4, PRESENT=8).
 *   - Shootdown-free invalidation: bumping atomic `asid_epoch` invalidates all stale software
 *     Warp-TLB entries in O(1) (~1 ns) with ZERO cross-core IPIs.
 */
#ifndef GNO_KERNEL_ABI_V42_H
#define GNO_KERNEL_ABI_V42_H

#include <stdint.h>

#define GNO_VM_MAX_WORKERS   64u
#define GNO_VM_L1_ENTRIES    64u
#define GNO_VM_L2_ENTRIES    64u
#define GNO_VM_TOTAL_VPAGES  (GNO_VM_L1_ENTRIES * GNO_VM_L2_ENTRIES) /* 4,096 pages */
#define GNO_VM_TLB_ENTRIES   64u
#define GNO_VM_PAGE_SHIFT    12u /* 4 KiB pages */

#define GNO_VM_PERM_R        1u
#define GNO_VM_PERM_W        2u
#define GNO_VM_PERM_X        4u
#define GNO_VM_PERM_PRESENT  8u

typedef struct {
    uint32_t mode;          /* 0 = radix_4lvl_walk, 1 = flat_2lvl_scalar, 2 = warp_tlb_epoch_mp */
    uint32_t workers_used;
    uint32_t n_lookups;
    double   elapsed_us;
    double   m_trans_per_sec;
    uint32_t ok_cnt;
    uint32_t fault_cnt;
    uint32_t tlb_hits;
    uint32_t phys_xor;
} GnoVmBenchResult;

#endif /* GNO_KERNEL_ABI_V42_H */
