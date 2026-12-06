/* GPU-Native OS v3.0 Shared Kernel ABI (C11 & SM70+ CUDA)
 *
 * Design principles:
 *  - Zero host dynamic allocation inside kernel state (100% flat GPU-resident arrays).
 *  - Fixed-size 64-bit bitmasks for dirty tracking (VFS inodes, VFS blocks, TTY cells).
 *  - Identical struct layout across CPU reference C11 and NVIDIA SM70+ CUDA kernels so
 *    contributors can benchmark and optimize individual subsystems independently.
 */
#ifndef GNO_V30_KERNEL_ABI_H
#define GNO_V30_KERNEL_ABI_H

#include <stdint.h>

#define GNO_MAX_INODES      256
#define GNO_INODE_MASK_W    4     /* 4 * 64 = 256 bits */
#define GNO_MAX_BLOCKS      512
#define GNO_BLOCK_MASK_W    8     /* 8 * 64 = 512 bits */
#define GNO_BLOCK_SIZE      256   /* 512 * 256 = 131,072 bytes (128 KB VFS pool) */
#define GNO_DIRECT_BLOCKS   8     /* Max 2,048 bytes per regular file in v3.0 */
#define GNO_NAME_MAX        28

#define GNO_INODE_FREE      0
#define GNO_INODE_FILE      1
#define GNO_INODE_DIR       2

#define GNO_TTY_COLS        80
#define GNO_TTY_ROWS        25
#define GNO_TTY_CELLS       (GNO_TTY_COLS * GNO_TTY_ROWS) /* 2000 cells */
#define GNO_TTY_MASK_W      32    /* 32 * 64 = 2048 bits >= 2000 cells */

#define GNO_GLYPH_W         8
#define GNO_GLYPH_H         8
#define GNO_FB_W            (GNO_TTY_COLS * GNO_GLYPH_W)  /* 640 */
#define GNO_FB_H            (GNO_TTY_ROWS * GNO_GLYPH_H)  /* 200 */
#define GNO_FB_PIXELS       (GNO_FB_W * GNO_FB_H)         /* 128,000 pixels */

typedef struct {
    uint8_t  type;                      /* 0=FREE, 1=FILE, 2=DIR */
    uint8_t  flags;                     /* bit0=executable */
    uint16_t parent_id;                 /* parent directory inode */
    uint32_t size;                      /* byte length (FILE) or child count (DIR) */
    uint32_t mtime_epoch;               /* logical kernel epoch */
    uint16_t blocks[GNO_DIRECT_BLOCKS]; /* block indices (0xFFFF = unallocated) */
    char     name[GNO_NAME_MAX];        /* NUL-terminated component name */
} GnoInode;

typedef struct {
    uint32_t epoch;
    uint32_t cwd_inode;
    uint32_t used_inodes;
    uint32_t used_blocks;
    uint64_t inode_alloc_mask[GNO_INODE_MASK_W];
    uint64_t block_alloc_mask[GNO_BLOCK_MASK_W];
    uint64_t dirty_inodes[GNO_INODE_MASK_W];
    uint64_t dirty_blocks[GNO_BLOCK_MASK_W];
    GnoInode inodes[GNO_MAX_INODES];
    uint8_t  blocks[GNO_MAX_BLOCKS][GNO_BLOCK_SIZE];
} GnoVfsState;

typedef struct {
    uint32_t wal_epoch;
    uint32_t committed_inode_count;
    uint32_t committed_block_count;
    uint32_t wal_bytes_written;
    uint64_t inode_alloc_mask[GNO_INODE_MASK_W];
    uint64_t block_alloc_mask[GNO_BLOCK_MASK_W];
    GnoInode inodes[GNO_MAX_INODES];
    uint8_t  blocks[GNO_MAX_BLOCKS][GNO_BLOCK_SIZE];
} GnoVfsWalSnapshot;

typedef struct {
    uint8_t ch;    /* ASCII 0..127 */
    uint8_t fg;    /* palette 0..15 */
    uint8_t bg;    /* palette 0..15 */
    uint8_t attr;  /* bit0=bold/cursor */
} GnoTtyCell;

typedef struct {
    uint32_t   cursor_x;
    uint32_t   cursor_y;
    uint8_t    cur_fg;
    uint8_t    cur_bg;
    uint8_t    _pad[2];
    uint32_t   scroll_count;
    uint64_t   dirty_cells[GNO_TTY_MASK_W];
    GnoTtyCell cells[GNO_TTY_CELLS];
} GnoTtyState;

#endif /* GNO_V30_KERNEL_ABI_H */
