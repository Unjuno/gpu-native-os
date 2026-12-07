#ifndef GNO_KERNEL_ABI_V73_H
#define GNO_KERNEL_ABI_V73_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GNO_V73_PAGE_SHIFT 6U
#define GNO_V73_PAGE_WORDS (1U << GNO_V73_PAGE_SHIFT)
#define GNO_V73_NUM_PAGES  1024U
#define GNO_V73_VIRT_WORDS (GNO_V73_NUM_PAGES * GNO_V73_PAGE_WORDS)

#define GNO_V73_VM_DENSE_FLAT      0
#define GNO_V73_VM_SPARSE_COW_PTR  1

#define GNO_V73_MUTANT_NONE               0
#define GNO_V73_MUTANT_COW_ALIAS_LEAK     1
#define GNO_V73_MUTANT_ROLLBACK_STALE_PTR 2
#define GNO_V73_MUTANT_BAD_ADDR_DECOMP    3

typedef struct {
    uint32_t vaddr;
    uint32_t is_write;
    uint64_t a;
    uint64_t b;
} GnoV73MemOp;

typedef struct {
    double   init_fork_us;
    double   ops_us;
    double   rollback_us;
    double   total_us;
    uint64_t phys_bytes_used;
    uint32_t cow_copies;
    uint32_t alloc_frames;
    uint64_t parent_hash;
    uint64_t child_hash;
    uint64_t read_acc_hash;
} GnoV73Stats;

int gno_v73_run_vm_bench(
    const GnoV73MemOp *pre_ops, uint32_t num_pre,
    const GnoV73MemOp *child_ops, uint32_t num_child,
    const GnoV73MemOp *abort_ops, uint32_t num_abort,
    int32_t vm_mode, int32_t mutant_id, GnoV73Stats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* GNO_KERNEL_ABI_V73_H */
