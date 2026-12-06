/* GPU-Native OS v4.1 ABI: In-Kernel Self-Hosting Shell & Syscall Dispatch Ring (GNO-SELF)
 *
 * First-principles design:
 *   - Eliminates host Python lexing/parsing and per-command FFI round-trips.
 *   - Flat fixed-stride command ring (`GnoCmdRing`, up to 4,096 commands x 64B each) resides
 *     directly in kernel/GPU memory with zero host pointers.
 *   - Commands are tokenized in-place in C11/CUDA and dispatched via O(1) 32-bit FNV-1a
 *     opcode hashing directly against a flat GPU-resident KV-VFS + TTY ring.
 */
#ifndef GNO_KERNEL_ABI_V41_H
#define GNO_KERNEL_ABI_V41_H

#include <stdint.h>

#define GNO_SELF_MAX_CMDS      4096u
#define GNO_SELF_CMD_STRIDE    64u
#define GNO_SELF_MAX_FILES     64u
#define GNO_SELF_NAME_LEN      24u
#define GNO_SELF_DATA_LEN      40u

typedef struct {
    char     lines[GNO_SELF_MAX_CMDS][GNO_SELF_CMD_STRIDE];
    uint32_t count;
    uint32_t _pad;
} GnoCmdRing;

typedef struct {
    char     name[GNO_SELF_NAME_LEN];
    char     data[GNO_SELF_DATA_LEN];
    uint32_t data_len;
    uint32_t active;
} GnoSelfFile;

typedef struct {
    GnoSelfFile files[GNO_SELF_MAX_FILES];
    uint64_t    dirty_mask;
    uint32_t    file_count;
    uint32_t    sync_count;
    uint32_t    cmds_executed;
    uint32_t    out_hash;     /* FNV-1a checksum of all command outputs */
} GnoSelfState;

typedef struct {
    uint32_t cmds_executed;
    uint32_t file_count;
    uint32_t sync_count;
    uint32_t out_hash;
    double   elapsed_us;
    double   us_per_cmd;
    double   m_cmds_per_sec;
} GnoSelfBenchResult;

#endif /* GNO_KERNEL_ABI_V41_H */
