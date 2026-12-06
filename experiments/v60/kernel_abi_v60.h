/* GPU-Native OS v6.0 ABI (`GNO-UNI / GNO-PIPE`):
 *   1. Universal 6-Primitive Micro-ISA (`OP_PUT`, `OP_GET`, `OP_ADD`, `OP_CAS`,
 *      `OP_DEL`, `OP_IPC_PUSH`) + transactional `TX_BEGIN/COMMIT/ABORT` +
 *      `SNAPSHOT` / `CRASH_RECOVER`.
 *   2. K-Way Pipelined Software Prefetch (`GNO-PIPE`, K in {1, 4, 8, 16}) with
 *      exact intra-batch RAW/WAW/WAR hazard detection and residency gating.
 *   3. 2-Level Hierarchical Dirty Bitmap (`dirty_l0`, `dirty_l1`) for O(K_dirty)
 *      incremental checkpointing and zero-rehash crash recovery.
 *   4. Fair POSIX Baseline (`posix_pipe_criu`) executing the identical 32B Op60
 *      binary trace with non-blocking POSIX pipes and 4 KiB page-granular CRIU
 *      snapshot/recovery, verified bit-for-bit against the Pure-Python oracle.
 */
#ifndef GNO_KERNEL_ABI_V60_H
#define GNO_KERNEL_ABI_V60_H

#include <stdint.h>

#define GNO_V60_MAX_ASIDS       64u
#define GNO_V60_IPC_CAP         1024u

/* Universal OS Micro-ISA opcodes */
#define GNO_OP_PUT              0u
#define GNO_OP_GET              1u
#define GNO_OP_ADD              2u
#define GNO_OP_CAS              3u
#define GNO_OP_DEL              4u
#define GNO_OP_IPC_PUSH         5u
#define GNO_OP_TX_BEGIN         6u
#define GNO_OP_TX_COMMIT        7u
#define GNO_OP_TX_ABORT         8u
#define GNO_OP_SNAPSHOT         9u
#define GNO_OP_CRASH_RECOVER    10u

/* Slot states */
#define GNO_SLOT_EMPTY          0u
#define GNO_SLOT_LIVE           1u
#define GNO_SLOT_TOMB           2u

/* Execution modes */
#define GNO_V60_MODE_POSIX      0u
#define GNO_V60_MODE_GNO_PIPE   1u

/* Probe modes */
#define GNO_V60_PROBE_LINEAR    0u
#define GNO_V60_PROBE_QUAD      1u
#define GNO_V60_PROBE_ADAPT     2u

/* 32-byte packed Micro-ISA instruction shared by Python oracle, GNO-PIPE, and POSIX */
typedef struct {
    uint8_t  opcode;    /* GNO_OP_* */
    uint8_t  asid;      /* Source address space ID (0..63) */
    uint16_t flags;     /* For IPC_PUSH: dst_asid (low 6 bits); reserved otherwise */
    uint32_t tx_id;     /* Monotonic TX identifier (0 if non-transactional) */
    uint64_t key;       /* Composite (asid << 48) | local_key_48 (non-zero for KV ops) */
    uint64_t val;       /* PUT val, ADD delta, CAS new_val, or IPC payload */
    uint64_t aux;       /* CAS expected_val, or SNAPSHOT/CRASH epoch tag */
} GnoOp60;

_Static_assert(sizeof(GnoOp60) == 32, "GnoOp60 must be exactly 32 bytes");

/* Runtime configuration (tuned by MM-NIG-TS-v2) */
typedef struct {
    uint32_t probe_mode;       /* 0=lin, 1=quad, 2=adapt */
    uint32_t load_factor_pct;  /* 50..85 */
    uint32_t promote_thresh;   /* 1..64 (overflow promotion / adaptive threshold) */
    uint32_t prefetch_k;       /* 1, 4, 8, 16 */
    uint32_t tx_tile;          /* 32, 64, 128, 256, 512 */
    uint32_t l2_gate_kb;       /* Residency gate for prefetch (0 = always enable if K>1) */
    uint32_t table_buckets;    /* Power-of-2 bucket count (0 = auto from n_unique & lf) */
} GnoV60Config;

/* Benchmark & verification output */
typedef struct {
    uint32_t mode;
    uint32_t n_ops;
    uint32_t table_buckets;
    uint32_t prefetch_k_used;
    double   elapsed_us;
    double   exec_us;
    double   ckpt_us;
    double   recover_us;
    double   m_ops_per_sec;
    double   ns_per_op;
    uint64_t kv_hash;
    uint64_t ipc_hash;
    uint64_t out_hash;
    uint64_t final_hash;
    uint64_t dirty_slots_flushed;
    uint64_t last_ckpt_dirty_slots;
    uint64_t tombstones_reclaimed;
    uint64_t cas_ok;
    uint64_t cas_fail;
    uint64_t tx_commits;
    uint64_t tx_aborts;
    uint64_t ipc_pushed;
    uint64_t ipc_dropped;
    uint64_t hazard_reprobes;
    uint64_t prefetch_batches;
    uint64_t snapshots_taken;
    uint64_t recoveries_done;
    uint64_t overflow_probes;
    uint64_t posix_pages_flushed;
} GnoV60Result;

int gno_v60_run_trace(
    uint32_t mode,
    const GnoOp60 *ops,
    uint32_t n_ops,
    uint32_t est_unique_keys,
    const GnoV60Config *cfg,
    GnoV60Result *out
);

#endif /* GNO_KERNEL_ABI_V60_H */
