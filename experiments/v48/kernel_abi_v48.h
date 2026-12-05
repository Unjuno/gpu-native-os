/* GPU-Native OS v4.8 ABI: Zero-Copy Capability-Gated Cross-ASID IPC & Pareto Compaction (GNO-IPC)
 *
 * First-principles advances over v4.7:
 *   1. Zero-Copy Cross-ASID Capability IPC (`GnoCapEntry`, `GnoIpcDesc`, `GnoIpcRing`):
 *        - Replaces POSIX-style double-copy pipes (user->kernel->user memcpy) with 16-byte
 *          capability-gated descriptors published via lock-free atomic rings.
 *        - Transactional Outbox: IPC sends inside aborted TXs are discarded in O(1) on TX_ABORT
 *          and never become visible to receiver ASIDs.
 *        - Generation-stamped Capability Revocation: revoking a capability bumps `gen_tag`;
 *          stale or unauthorized dereferences deterministically raise `cap_fault_cnt`.
 *   2. Multi-Objective Pareto Policy Search (`latency_us`, `retained_bytes`, `written_bytes`):
 *        - Resolves v4.7's single-objective bias (where latency-only UCB picked `rho=999` on
 *          Seed 1701) via Multi-Objective Thompson Sampling & NSGA-II Non-Dominated Evolution.
 *   3. Compares head-to-head on E = 8 periodic checkpoint + cross-ASID IPC + crash recovery:
 *        - Mode 0: `posix_pipe_criu`      (4 KiB CoW + CRIU dumps + double-copy POSIX pipe IPC, 1T)
 *        - Mode 1: `v47_copy_ipc_mp`      (v4.7 adaptive compaction + DAG + copy-based IPC, 2T)
 *        - Mode 2: `gno_v48_zerocopy_mp`  (v4.8 zero-copy capability IPC + adaptive compaction + DAG, 2T)
 */
#ifndef GNO_KERNEL_ABI_V48_H
#define GNO_KERNEL_ABI_V48_H

#include <stdint.h>

#define GNO_IPC_MAX_WORKERS     64u
#define GNO_IPC_NUM_ASIDS       16u    /* 0=root, 1..5=Gen-1, 6..15=Gen-2 */
#define GNO_IPC_GEN1_END        6u
#define GNO_IPC_NUM_PAGES       1024u
#define GNO_IPC_WORDS_PER_PAGE  512u
#define GNO_IPC_PAGE_BYTES      4096u
#define GNO_IPC_TX_BATCH        64u
#define GNO_IPC_TLB_ENTRIES     64u
#define GNO_IPC_NUM_CKPTS       8u
#define GNO_IPC_SLICE_WORDS     64u    /* 64 x 8B = 512B tensor slice per IPC message */
#define GNO_IPC_MAX_CAPS        256u

#define GNO_IPC_PERM_R          1u
#define GNO_IPC_PERM_W          2u
#define GNO_IPC_PERM_PRESENT    8u

#define GNO_CAP_PERM_R          1u
#define GNO_CAP_PERM_W          2u
#define GNO_CAP_PERM_CONSUME    4u

#define GNO_IPC_OP_WRITE        0u
#define GNO_IPC_OP_READ         1u

#define GNO_IPC_MODE_POSIX_PIPE 0u
#define GNO_IPC_MODE_V47_COPY   1u
#define GNO_IPC_MODE_V48_ZCOPY  2u

typedef struct {
    uint32_t cap_id;
    uint32_t sender_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t gen_tag;
} GnoIpcDesc; /* 16 bytes exact */

typedef struct {
    uint32_t owner_asid;
    uint32_t base_key;
    uint16_t slice_words;
    uint16_t perms;
    uint16_t gen_tag;
    uint16_t revoked;
} GnoCapEntry; /* 16 bytes exact */

typedef struct {
    uint32_t table_bits;      /* Initial/fallback L1 log2(cap): 10..15 */
    uint32_t rho_thresh_pct;  /* Adaptive compaction trigger %: 100, 125, 150, 200, 999 */
    uint32_t headroom_pct;    /* Scale-invariant predictive headroom %: 105, 120, 140 */
    uint32_t damping_exp;     /* Sub-linear scaling exponent x100: 75, 85, 100 */
    uint32_t hash_fn;         /* 0 = fib_mult, 1 = splitmix32, 2 = fnv1a_mix */
    uint32_t tlb_bits;        /* 4, 5, 6 */
    uint32_t ipc_ring_bits;   /* 6 (64), 8 (256), 10 (1024) */
} GnoIpcConfig;

typedef struct {
    uint32_t mode;
    uint32_t workers_used;
    uint32_t n_ops;
    uint32_t regime;
    double   elapsed_us;
    double   ipc_us;
    double   ckpt_us;
    double   recover_us;
    double   m_ops_per_sec;
    uint64_t read_xor_64;
    uint64_t ipc_xor_64;
    uint64_t recovered_xor_64;
    uint64_t snapshot_checksum_64;
    uint64_t retained_bytes;
    uint64_t written_bytes;
    uint64_t ipc_payload_copied_bytes;
    uint64_t ipc_msgs_committed;
    uint64_t ipc_msgs_aborted;
    uint64_t cap_fault_cnt;
    uint64_t compactions;
    uint64_t fault_cnt;
    uint64_t committed_writes;
    uint64_t aborted_writes;
    uint64_t exec_rehashes;
    uint64_t recovery_rehashes;
} GnoIpcBenchResult;

#endif /* GNO_KERNEL_ABI_V48_H */
