/* GPU-Native OS v3.8 ABI: Lock-Free Warp-Coalesced 2-Level Bitmap Slab Allocator (GNO-MM)
 *
 * First-principles design:
 *   - 4,096 fixed-size 256B slab blocks organized as 64 superblocks x 64 blocks (1 MiB arena).
 *   - Level 1 (`l1_nonfull`): 64-bit mask where bit `sb` is 1 iff superblock `sb` has free blocks.
 *   - Level 2 (`l2_free[64]`): 64-bit atomic mask per superblock where bit `b` is 1 iff block
 *     `(sb * 64 + b)` is free.
 *   - Warp/Tile-Coalesced Allocation: 32 threads (or a 32-lane SIMD tile) claim 32 blocks in
 *     a SINGLE 64-bit atomic CAS on `l2_free[sb]` (32x fewer atomics than scalar lock-free,
 *     zero global mutexes, zero pointer chasing, zero external fragmentation).
 *   - Generation-Tagged Capability Handles:
 *       handle = ((uint64_t)gen << 32) | (uint64_t)block_idx
 *     O(1) deterministic Use-After-Free (UAF) & Double-Free rejection without hardware MMU traps.
 */
#ifndef GNO_KERNEL_ABI_V38_H
#define GNO_KERNEL_ABI_V38_H

#include <stdint.h>

#define GNO_MM_SUPERBLOCKS  64u
#define GNO_MM_SLAB_BITS    64u
#define GNO_MM_TOTAL_BLOCKS (GNO_MM_SUPERBLOCKS * GNO_MM_SLAB_BITS) /* 4,096 blocks */
#define GNO_MM_BLOCK_BYTES  256u
#define GNO_MM_MAX_WORKERS  64u
#define GNO_MM_WARP_SIZE    32u

#define GNO_MM_INVALID_HANDLE 0xFFFFFFFFFFFFFFFFULL

typedef struct {
    uint32_t mode;            /* 0 = mutex_freelist, 1 = atomic_scalar, 2 = warp_coalesced */
    uint32_t workers_used;
    uint32_t total_ops;       /* total alloc+free pairs executed */
    uint32_t batch_size;
    double   elapsed_us;
    double   mops_per_sec;
    uint64_t atomic_ops;      /* exact count of synchronization/atomic ops */
    uint32_t duplicate_grants;/* must be 0 */
    uint32_t leaked_blocks;   /* must be 0 */
    uint32_t free_after;      /* must be GNO_MM_TOTAL_BLOCKS (4096) */
    uint32_t uaf_rejected;    /* capability UAF checks rejected */
    uint32_t dfree_rejected;  /* capability double-free checks rejected */
    uint32_t checksum;        /* XOR checksum of written/read payload words */
} GnoMmBenchResult;

#endif /* GNO_KERNEL_ABI_V38_H */
