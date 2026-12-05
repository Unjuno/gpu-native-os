"""GPU-Native OS v3.0 Runtime:
  1. Independent Scalar Python Reference Oracle (`V30ReferenceOS`)
  2. Compiled C11 Native Kernel (`GnoV30NativeKernel`) with:
     - `gno_v30_scalar`: Baseline full-frame scalar rasterizer + full-snapshot VFS WAL
     - `gno_v30_opt`:    64-bit dirty-cell bitmask rasterizer (`__builtin_ctzll`) +
                         adaptive SIMD 8-pixel row blits + 64-bit sparse dirty-block VFS WAL
  3. SM70+ CUDA Megakernel Emitter (`emit_v30_cuda_kernel`) sharing `kernel_abi.h`
"""
import ctypes
import hashlib
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import numpy as np

from experiments.v30.font8x8 import FONT8X8_ROM, PALETTE_U32, font_rom_bytes

GNO_MAX_INODES = 256
GNO_MAX_BLOCKS = 512
GNO_BLOCK_SIZE = 256
GNO_DIRECT_BLOCKS = 8
GNO_NAME_MAX = 28
GNO_INODE_FREE = 0
GNO_INODE_FILE = 1
GNO_INODE_DIR = 2

GNO_TTY_COLS = 80
GNO_TTY_ROWS = 25
GNO_TTY_CELLS = GNO_TTY_COLS * GNO_TTY_ROWS  # 2000
GNO_FB_W = 640
GNO_FB_H = 200
GNO_FB_PIXELS = GNO_FB_W * GNO_FB_H  # 128000


# ============================================================================
# 1. INDEPENDENT SCALAR PYTHON REFERENCE ORACLE (zero shared code with C11)
# ============================================================================

class _RefInode:
    __slots__ = ('type', 'flags', 'parent_id', 'size', 'mtime_epoch', 'blocks', 'name')

    def __init__(self, itype=0, flags=0, parent_id=0, size=0, mtime_epoch=0, blocks=None, name=''):
        self.type = itype
        self.flags = flags
        self.parent_id = parent_id
        self.size = size
        self.mtime_epoch = mtime_epoch
        self.blocks = list(blocks) if blocks is not None else [0xFFFF] * GNO_DIRECT_BLOCKS
        self.name = name

    def clone(self):
        return _RefInode(self.type, self.flags, self.parent_id, self.size,
                         self.mtime_epoch, list(self.blocks), self.name)


class V30ReferenceOS:
    """Pure-Python scalar reference oracle for GNO-VFS, GNO-TTY, GNO-GFX, and Sparse WAL."""

    def __init__(self):
        self.epoch = 1
        self.cwd_inode = 0
        self.inodes = [_RefInode() for _ in range(GNO_MAX_INODES)]
        self.blocks = [bytearray(GNO_BLOCK_SIZE) for _ in range(GNO_MAX_BLOCKS)]
        self.inode_used = [False] * GNO_MAX_INODES
        self.block_used = [False] * GNO_MAX_BLOCKS
        self.dirty_inodes = set()
        self.dirty_blocks = set()

        # Root directory inode 0
        self.inode_used[0] = True
        self.inodes[0] = _RefInode(GNO_INODE_DIR, 0, 0, 0, 1, None, '/')
        self.dirty_inodes.add(0)

        # WAL shadow snapshot (stores committed state)
        self.wal_epoch = 0
        self.wal_inodes = [_RefInode() for _ in range(GNO_MAX_INODES)]
        self.wal_blocks = [bytearray(GNO_BLOCK_SIZE) for _ in range(GNO_MAX_BLOCKS)]
        self.wal_inode_used = [False] * GNO_MAX_INODES
        self.wal_block_used = [False] * GNO_MAX_BLOCKS
        self.wal_bytes_written = 0
        self.wal_dirty_inodes_last = 0
        self.wal_dirty_blocks_last = 0

        # TTY state
        self.cursor_x = 0
        self.cursor_y = 0
        self.cur_fg = 7
        self.cur_bg = 0
        self.scroll_count = 0
        self.cells = [[32, 7, 0, 0] for _ in range(GNO_TTY_CELLS)]
        self.dirty_cells = set(range(GNO_TTY_CELLS))

        # Framebuffer (640x200 uint32 RGBA)
        self.fb = [PALETTE_U32[0]] * GNO_FB_PIXELS

    def _alloc_inode(self) -> int:
        for i in range(GNO_MAX_INODES):
            if not self.inode_used[i]:
                self.inode_used[i] = True
                self.dirty_inodes.add(i)
                return i
        return -1

    def _alloc_block(self) -> int:
        for b in range(GNO_MAX_BLOCKS):
            if not self.block_used[b]:
                self.block_used[b] = True
                self.blocks[b][:] = b'\x00' * GNO_BLOCK_SIZE
                self.dirty_blocks.add(b)
                return b
        return -1

    def _find_child(self, dir_id: int, name: str) -> int:
        for i in range(1, GNO_MAX_INODES):
            if self.inode_used[i] and self.inodes[i].parent_id == dir_id and self.inodes[i].name == name:
                return i
        return -1

    def resolve_path(self, path: str) -> int:
        if not path:
            return self.cwd_inode
        cur = 0 if path.startswith('/') else self.cwd_inode
        for part in path.split('/'):
            if not part or part == '.':
                continue
            if part == '..':
                cur = self.inodes[cur].parent_id
                continue
            if self.inodes[cur].type != GNO_INODE_DIR:
                return -1
            nxt = self._find_child(cur, part[:GNO_NAME_MAX - 1])
            if nxt < 0:
                return -1
            cur = nxt
        return cur

    def _resolve_parent(self, path: str):
        path = path.rstrip('/')
        if not path:
            return 0, ''
        if '/' not in path:
            return self.cwd_inode, path[:GNO_NAME_MAX - 1]
        parent_path, base = path.rsplit('/', 1)
        if not parent_path:
            parent_path = '/'
        pid = self.resolve_path(parent_path)
        if pid < 0 or self.inodes[pid].type != GNO_INODE_DIR:
            return -1, ''
        return pid, base[:GNO_NAME_MAX - 1]

    def mkdir(self, path: str) -> int:
        pid, name = self._resolve_parent(path)
        if pid < 0 or not name:
            return -1
        existing = self._find_child(pid, name)
        if existing >= 0:
            return existing if self.inodes[existing].type == GNO_INODE_DIR else -2
        nid = self._alloc_inode()
        if nid < 0:
            return -3
        self.epoch += 1
        self.inodes[nid] = _RefInode(GNO_INODE_DIR, 0, pid, 0, self.epoch, None, name)
        self.inodes[pid].size += 1
        self.inodes[pid].mtime_epoch = self.epoch
        self.dirty_inodes.add(pid)
        self.dirty_inodes.add(nid)
        return nid

    def write_file(self, path: str, data: bytes, append: bool = False, flags: int = 0) -> int:
        pid, name = self._resolve_parent(path)
        if pid < 0 or not name:
            return -1
        existing = self._find_child(pid, name)
        if existing >= 0:
            if self.inodes[existing].type != GNO_INODE_FILE:
                return -2
            fid = existing
            if append:
                old = self.read_file(path) or b''
                data = old + data
            # Free old blocks
            for slot in range(GNO_DIRECT_BLOCKS):
                blk = self.inodes[fid].blocks[slot]
                if blk != 0xFFFF:
                    self.block_used[blk] = False
                    self.blocks[blk][:] = b'\x00' * GNO_BLOCK_SIZE
                    self.dirty_blocks.add(blk)
                    self.inodes[fid].blocks[slot] = 0xFFFF
        else:
            fid = self._alloc_inode()
            if fid < 0:
                return -3
            self.inodes[fid] = _RefInode(GNO_INODE_FILE, flags, pid, 0, self.epoch, None, name)
            self.inodes[pid].size += 1
            self.dirty_inodes.add(pid)

        max_bytes = GNO_DIRECT_BLOCKS * GNO_BLOCK_SIZE
        if len(data) > max_bytes:
            data = data[:max_bytes]
        n_blocks = (len(data) + GNO_BLOCK_SIZE - 1) // GNO_BLOCK_SIZE if data else 0
        for s in range(n_blocks):
            blk = self._alloc_block()
            if blk < 0:
                return -4
            self.inodes[fid].blocks[s] = blk
            chunk = data[s * GNO_BLOCK_SIZE:(s + 1) * GNO_BLOCK_SIZE]
            self.blocks[blk][:len(chunk)] = chunk
            self.dirty_blocks.add(blk)

        self.epoch += 1
        self.inodes[fid].size = len(data)
        self.inodes[fid].flags = flags
        self.inodes[fid].mtime_epoch = self.epoch
        self.dirty_inodes.add(fid)
        return len(data)

    def read_file(self, path: str):
        fid = self.resolve_path(path)
        if fid < 0 or self.inodes[fid].type != GNO_INODE_FILE:
            return None
        ino = self.inodes[fid]
        rem = ino.size
        out = bytearray()
        for s in range(GNO_DIRECT_BLOCKS):
            if rem <= 0:
                break
            blk = ino.blocks[s]
            if blk == 0xFFFF:
                break
            take = min(rem, GNO_BLOCK_SIZE)
            out.extend(self.blocks[blk][:take])
            rem -= take
        return bytes(out)

    def unlink(self, path: str) -> int:
        fid = self.resolve_path(path)
        if fid <= 0:
            return -1
        ino = self.inodes[fid]
        if ino.type == GNO_INODE_DIR and ino.size > 0:
            return -2  # non-empty dir
        pid = ino.parent_id
        if ino.type == GNO_INODE_FILE:
            for s in range(GNO_DIRECT_BLOCKS):
                blk = ino.blocks[s]
                if blk != 0xFFFF:
                    self.block_used[blk] = False
                    self.blocks[blk][:] = b'\x00' * GNO_BLOCK_SIZE
                    self.dirty_blocks.add(blk)
        self.inode_used[fid] = False
        self.inodes[fid] = _RefInode()
        self.dirty_inodes.add(fid)
        if self.inodes[pid].size > 0:
            self.inodes[pid].size -= 1
        self.epoch += 1
        self.inodes[pid].mtime_epoch = self.epoch
        self.dirty_inodes.add(pid)
        return 0

    def list_dir(self, path: str = ''):
        did = self.resolve_path(path) if path else self.cwd_inode
        if did < 0 or self.inodes[did].type != GNO_INODE_DIR:
            return None
        entries = []
        for i in range(1, GNO_MAX_INODES):
            if self.inode_used[i] and self.inodes[i].parent_id == did:
                ino = self.inodes[i]
                entries.append((i, ino.type, ino.size, ino.flags, ino.name))
        return entries

    def pwd(self) -> str:
        if self.cwd_inode == 0:
            return '/'
        parts = []
        cur = self.cwd_inode
        while cur != 0:
            parts.append(self.inodes[cur].name)
            cur = self.inodes[cur].parent_id
        return '/' + '/'.join(reversed(parts))

    def wal_commit_sparse(self) -> int:
        """Commit only dirty inodes & dirty blocks into WAL snapshot."""
        self.wal_epoch = self.epoch
        self.wal_inode_used = list(self.inode_used)
        self.wal_block_used = list(self.block_used)
        n_ino = len(self.dirty_inodes)
        n_blk = len(self.dirty_blocks)
        for i in self.dirty_inodes:
            self.wal_inodes[i] = self.inodes[i].clone()
        for b in self.dirty_blocks:
            self.wal_blocks[b][:] = self.blocks[b]
        self.dirty_inodes.clear()
        self.dirty_blocks.clear()
        # Metadata (96B bitmasks) + 56B/inode + 256B/block
        written = 96 + n_ino * 56 + n_blk * GNO_BLOCK_SIZE
        self.wal_bytes_written = written
        self.wal_dirty_inodes_last = n_ino
        self.wal_dirty_blocks_last = n_blk
        return written

    def simulate_crash_and_recover(self):
        """Corrupt live VFS memory and recover exact committed state from WAL."""
        for i in range(1, GNO_MAX_INODES):
            self.inode_used[i] = False
            self.inodes[i] = _RefInode()
        for b in range(GNO_MAX_BLOCKS):
            self.block_used[b] = False
            self.blocks[b][:] = b'\xAA' * GNO_BLOCK_SIZE
        # Replay from committed WAL snapshot
        self.epoch = self.wal_epoch
        self.inode_used = list(self.wal_inode_used)
        self.block_used = list(self.wal_block_used)
        for i in range(GNO_MAX_INODES):
            self.inodes[i] = self.wal_inodes[i].clone()
        for b in range(GNO_MAX_BLOCKS):
            self.blocks[b][:] = self.wal_blocks[b]
        self.dirty_inodes.clear()
        self.dirty_blocks.clear()
        if not self.inode_used[self.cwd_inode]:
            self.cwd_inode = 0

    # --- TTY & GFX ---

    def tty_clear(self):
        self.cursor_x = 0
        self.cursor_y = 0
        for idx in range(GNO_TTY_CELLS):
            self.cells[idx] = [32, self.cur_fg, self.cur_bg, 0]
        self.dirty_cells = set(range(GNO_TTY_CELLS))

    def _tty_scroll(self):
        for y in range(GNO_TTY_ROWS - 1):
            src = (y + 1) * GNO_TTY_COLS
            dst = y * GNO_TTY_COLS
            for x in range(GNO_TTY_COLS):
                self.cells[dst + x] = list(self.cells[src + x])
        last = (GNO_TTY_ROWS - 1) * GNO_TTY_COLS
        for x in range(GNO_TTY_COLS):
            self.cells[last + x] = [32, self.cur_fg, self.cur_bg, 0]
        self.scroll_count += 1
        self.dirty_cells = set(range(GNO_TTY_CELLS))

    def tty_write(self, text: str, fg: int = 7, bg: int = 0):
        self.cur_fg = fg & 0x0F
        self.cur_bg = bg & 0x0F
        for b in text.encode('ascii', errors='replace'):
            if b == 10:  # '\n'
                self.cursor_x = 0
                self.cursor_y += 1
                if self.cursor_y >= GNO_TTY_ROWS:
                    self._tty_scroll()
                    self.cursor_y = GNO_TTY_ROWS - 1
            elif b == 13:  # '\r'
                self.cursor_x = 0
            elif b == 9:  # '\t'
                spaces = 4 - (self.cursor_x % 4)
                for _ in range(spaces):
                    self.tty_write(' ', fg, bg)
            elif 32 <= b < 127:
                idx = self.cursor_y * GNO_TTY_COLS + self.cursor_x
                self.cells[idx] = [b, self.cur_fg, self.cur_bg, 0]
                self.dirty_cells.add(idx)
                self.cursor_x += 1
                if self.cursor_x >= GNO_TTY_COLS:
                    self.cursor_x = 0
                    self.cursor_y += 1
                    if self.cursor_y >= GNO_TTY_ROWS:
                        self._tty_scroll()
                        self.cursor_y = GNO_TTY_ROWS - 1

    def gfx_rasterize(self, dirty_only: bool = False):
        targets = sorted(self.dirty_cells) if dirty_only else range(GNO_TTY_CELLS)
        for idx in targets:
            cy, cx = divmod(idx, GNO_TTY_COLS)
            ch, fg, bg, _ = self.cells[idx]
            glyph = FONT8X8_ROM[ch & 0x7F]
            fg_px = PALETTE_U32[fg & 0x0F]
            bg_px = PALETTE_U32[bg & 0x0F]
            base_y = cy * 8
            base_x = cx * 8
            for gy in range(8):
                bits = glyph[gy]
                row_off = (base_y + gy) * GNO_FB_W + base_x
                for gx in range(8):
                    self.fb[row_off + gx] = fg_px if (bits & (0x80 >> gx)) else bg_px
        self.dirty_cells.clear()

    def vfs_sha256(self) -> str:
        h = hashlib.sha256()
        for i in range(GNO_MAX_INODES):
            if self.inode_used[i]:
                ino = self.inodes[i]
                h.update(struct.pack('<HBBHI', i, ino.type, ino.flags, ino.parent_id, ino.size))
                h.update(ino.name.encode('ascii'))
                h.update(b'\x00')
                if ino.type == GNO_INODE_FILE:
                    rem = ino.size
                    for s in range(GNO_DIRECT_BLOCKS):
                        if rem <= 0:
                            break
                        blk = ino.blocks[s]
                        take = min(rem, GNO_BLOCK_SIZE)
                        h.update(self.blocks[blk][:take])
                        rem -= take
        return h.hexdigest()

    def tty_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(struct.pack('<III', self.cursor_x, self.cursor_y, self.scroll_count))
        buf = bytearray(GNO_TTY_CELLS * 4)
        for i, c in enumerate(self.cells):
            buf[i * 4:i * 4 + 4] = bytes(c)
        h.update(buf)
        return h.hexdigest()

    def fb_sha256(self) -> str:
        arr = np.array(self.fb, dtype=np.uint32)
        return hashlib.sha256(arr.tobytes()).hexdigest()


# ============================================================================
# 2. C11 NATIVE KERNEL (gno_v30_scalar & gno_v30_opt)
# ============================================================================

def _emit_v30_c_source(abi_header_path: Path) -> str:
    rom_vals = ', '.join(str(b) for b in font_rom_bytes())
    pal_vals = ', '.join(f'0x{v:08X}u' for v in PALETTE_U32)
    return f"""
#define _POSIX_C_SOURCE 200809L
#include "{abi_header_path}"
#include <string.h>
#include <time.h>

static const uint8_t GNO_FONT8X8[128 * 8] = {{ {rom_vals} }};
static const uint32_t GNO_PALETTE[16] = {{ {pal_vals} }};

static inline double _now_us(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}}

static inline void _set_bit(uint64_t *mask, uint32_t idx) {{
    mask[idx >> 6] |= (1ULL << (idx & 63u));
}}
static inline void _clr_bit(uint64_t *mask, uint32_t idx) {{
    mask[idx >> 6] &= ~(1ULL << (idx & 63u));
}}
static inline int _test_bit(const uint64_t *mask, uint32_t idx) {{
    return (int)((mask[idx >> 6] >> (idx & 63u)) & 1ULL);
}}

static int _alloc_bit(uint64_t *mask, int words, int limit) {{
    for (int w = 0; w < words; w++) {{
        uint64_t inv = ~mask[w];
        if (inv) {{
            int bit = __builtin_ctzll(inv);
            int idx = (w << 6) + bit;
            if (idx < limit) {{
                mask[w] |= (1ULL << bit);
                return idx;
            }}
        }}
    }}
    return -1;
}}

/* ---- VFS ---- */
void gno_vfs_init(GnoVfsState *vfs) {{
    memset(vfs, 0, sizeof(*vfs));
    for (int i = 0; i < GNO_MAX_INODES; i++) {{
        for (int s = 0; s < GNO_DIRECT_BLOCKS; s++) vfs->inodes[i].blocks[s] = 0xFFFFu;
    }}
    vfs->epoch = 1;
    vfs->cwd_inode = 0;
    vfs->used_inodes = 1;
    _set_bit(vfs->inode_alloc_mask, 0);
    _set_bit(vfs->dirty_inodes, 0);
    vfs->inodes[0].type = GNO_INODE_DIR;
    vfs->inodes[0].parent_id = 0;
    vfs->inodes[0].mtime_epoch = 1;
    vfs->inodes[0].name[0] = '/';
    vfs->inodes[0].name[1] = '\\0';
}}

static int _find_child(const GnoVfsState *vfs, uint32_t dir_id, const char *name) {{
    for (int i = 1; i < GNO_MAX_INODES; i++) {{
        if (_test_bit(vfs->inode_alloc_mask, (uint32_t)i) &&
            vfs->inodes[i].parent_id == dir_id &&
            strncmp(vfs->inodes[i].name, name, GNO_NAME_MAX) == 0) {{
            return i;
        }}
    }}
    return -1;
}}

int gno_vfs_resolve(const GnoVfsState *vfs, const char *path) {{
    if (!path || !path[0]) return (int)vfs->cwd_inode;
    uint32_t cur = (path[0] == '/') ? 0u : vfs->cwd_inode;
    const char *p = path;
    while (*p) {{
        while (*p == '/') p++;
        if (!*p) break;
        char part[GNO_NAME_MAX];
        int len = 0;
        while (*p && *p != '/') {{
            if (len < GNO_NAME_MAX - 1) part[len++] = *p;
            p++;
        }}
        part[len] = '\\0';
        if (strcmp(part, ".") == 0) continue;
        if (strcmp(part, "..") == 0) {{
            cur = vfs->inodes[cur].parent_id;
            continue;
        }}
        if (vfs->inodes[cur].type != GNO_INODE_DIR) return -1;
        int nxt = _find_child(vfs, cur, part);
        if (nxt < 0) return -1;
        cur = (uint32_t)nxt;
    }}
    return (int)cur;
}}

static int _resolve_parent(const GnoVfsState *vfs, const char *path, char out_name[GNO_NAME_MAX]) {{
    char buf[256];
    size_t n = strlen(path);
    if (n >= sizeof(buf)) n = sizeof(buf) - 1;
    memcpy(buf, path, n);
    buf[n] = '\\0';
    while (n > 0 && buf[n - 1] == '/') buf[--n] = '\\0';
    if (n == 0) {{ out_name[0] = '\\0'; return 0; }}
    char *slash = strrchr(buf, '/');
    int pid;
    const char *base;
    if (!slash) {{
        pid = (int)vfs->cwd_inode;
        base = buf;
    }} else {{
        base = slash + 1;
        if (slash == buf) {{
            pid = 0;
        }} else {{
            *slash = '\\0';
            pid = gno_vfs_resolve(vfs, buf);
        }}
    }}
    if (pid < 0 || vfs->inodes[pid].type != GNO_INODE_DIR) return -1;
    size_t blen = strlen(base);
    if (blen >= GNO_NAME_MAX) blen = GNO_NAME_MAX - 1;
    memcpy(out_name, base, blen);
    out_name[blen] = '\\0';
    return pid;
}}

int gno_vfs_mkdir(GnoVfsState *vfs, const char *path) {{
    char name[GNO_NAME_MAX];
    int pid = _resolve_parent(vfs, path, name);
    if (pid < 0 || !name[0]) return -1;
    int ex = _find_child(vfs, (uint32_t)pid, name);
    if (ex >= 0) return (vfs->inodes[ex].type == GNO_INODE_DIR) ? ex : -2;
    int nid = _alloc_bit(vfs->inode_alloc_mask, GNO_INODE_MASK_W, GNO_MAX_INODES);
    if (nid < 0) return -3;
    vfs->used_inodes++;
    vfs->epoch++;
    GnoInode *ino = &vfs->inodes[nid];
    memset(ino, 0, sizeof(*ino));
    for (int s = 0; s < GNO_DIRECT_BLOCKS; s++) ino->blocks[s] = 0xFFFFu;
    ino->type = GNO_INODE_DIR;
    ino->parent_id = (uint16_t)pid;
    ino->mtime_epoch = vfs->epoch;
    strncpy(ino->name, name, GNO_NAME_MAX - 1);
    vfs->inodes[pid].size++;
    vfs->inodes[pid].mtime_epoch = vfs->epoch;
    _set_bit(vfs->dirty_inodes, (uint32_t)pid);
    _set_bit(vfs->dirty_inodes, (uint32_t)nid);
    return nid;
}}

int gno_vfs_read_file(const GnoVfsState *vfs, const char *path, uint8_t *out_buf, uint32_t max_len) {{
    int fid = gno_vfs_resolve(vfs, path);
    if (fid < 0 || vfs->inodes[fid].type != GNO_INODE_FILE) return -1;
    const GnoInode *ino = &vfs->inodes[fid];
    uint32_t rem = ino->size;
    if (rem > max_len) rem = max_len;
    uint32_t copied = 0;
    for (int s = 0; s < GNO_DIRECT_BLOCKS && rem > 0; s++) {{
        uint16_t blk = ino->blocks[s];
        if (blk == 0xFFFFu) break;
        uint32_t take = (rem < GNO_BLOCK_SIZE) ? rem : GNO_BLOCK_SIZE;
        memcpy(out_buf + copied, vfs->blocks[blk], take);
        copied += take;
        rem -= take;
    }}
    return (int)copied;
}}

int gno_vfs_write_file(GnoVfsState *vfs, const char *path, const uint8_t *data, uint32_t len, int append, uint8_t flags) {{
    char name[GNO_NAME_MAX];
    int pid = _resolve_parent(vfs, path, name);
    if (pid < 0 || !name[0]) return -1;
    uint8_t combined[GNO_DIRECT_BLOCKS * GNO_BLOCK_SIZE];
    uint32_t total_len = len;
    int ex = _find_child(vfs, (uint32_t)pid, name);
    int fid;
    if (ex >= 0) {{
        if (vfs->inodes[ex].type != GNO_INODE_FILE) return -2;
        fid = ex;
        if (append) {{
            int old_len = gno_vfs_read_file(vfs, path, combined, sizeof(combined));
            if (old_len < 0) old_len = 0;
            uint32_t avail = (uint32_t)sizeof(combined) - (uint32_t)old_len;
            uint32_t add = (len < avail) ? len : avail;
            memcpy(combined + old_len, data, add);
            total_len = (uint32_t)old_len + add;
        }} else {{
            if (total_len > sizeof(combined)) total_len = (uint32_t)sizeof(combined);
            memcpy(combined, data, total_len);
        }}
        for (int s = 0; s < GNO_DIRECT_BLOCKS; s++) {{
            uint16_t blk = vfs->inodes[fid].blocks[s];
            if (blk != 0xFFFFu) {{
                _clr_bit(vfs->block_alloc_mask, blk);
                memset(vfs->blocks[blk], 0, GNO_BLOCK_SIZE);
                _set_bit(vfs->dirty_blocks, blk);
                vfs->inodes[fid].blocks[s] = 0xFFFFu;
                if (vfs->used_blocks > 0) vfs->used_blocks--;
            }}
        }}
    }} else {{
        fid = _alloc_bit(vfs->inode_alloc_mask, GNO_INODE_MASK_W, GNO_MAX_INODES);
        if (fid < 0) return -3;
        vfs->used_inodes++;
        GnoInode *ino = &vfs->inodes[fid];
        memset(ino, 0, sizeof(*ino));
        for (int s = 0; s < GNO_DIRECT_BLOCKS; s++) ino->blocks[s] = 0xFFFFu;
        ino->type = GNO_INODE_FILE;
        ino->parent_id = (uint16_t)pid;
        strncpy(ino->name, name, GNO_NAME_MAX - 1);
        vfs->inodes[pid].size++;
        _set_bit(vfs->dirty_inodes, (uint32_t)pid);
        if (total_len > sizeof(combined)) total_len = (uint32_t)sizeof(combined);
        memcpy(combined, data, total_len);
    }}
    uint32_t n_blocks = total_len ? ((total_len + GNO_BLOCK_SIZE - 1u) / GNO_BLOCK_SIZE) : 0u;
    for (uint32_t s = 0; s < n_blocks; s++) {{
        int blk = _alloc_bit(vfs->block_alloc_mask, GNO_BLOCK_MASK_W, GNO_MAX_BLOCKS);
        if (blk < 0) return -4;
        vfs->used_blocks++;
        vfs->inodes[fid].blocks[s] = (uint16_t)blk;
        memset(vfs->blocks[blk], 0, GNO_BLOCK_SIZE);
        uint32_t off = s * GNO_BLOCK_SIZE;
        uint32_t chunk = (total_len - off < GNO_BLOCK_SIZE) ? (total_len - off) : GNO_BLOCK_SIZE;
        memcpy(vfs->blocks[blk], combined + off, chunk);
        _set_bit(vfs->dirty_blocks, (uint32_t)blk);
    }}
    vfs->epoch++;
    vfs->inodes[fid].size = total_len;
    vfs->inodes[fid].flags = flags;
    vfs->inodes[fid].mtime_epoch = vfs->epoch;
    _set_bit(vfs->dirty_inodes, (uint32_t)fid);
    return (int)total_len;
}}

int gno_vfs_unlink(GnoVfsState *vfs, const char *path) {{
    int fid = gno_vfs_resolve(vfs, path);
    if (fid <= 0) return -1;
    GnoInode *ino = &vfs->inodes[fid];
    if (ino->type == GNO_INODE_DIR && ino->size > 0) return -2;
    uint16_t pid = ino->parent_id;
    if (ino->type == GNO_INODE_FILE) {{
        for (int s = 0; s < GNO_DIRECT_BLOCKS; s++) {{
            uint16_t blk = ino->blocks[s];
            if (blk != 0xFFFFu) {{
                _clr_bit(vfs->block_alloc_mask, blk);
                memset(vfs->blocks[blk], 0, GNO_BLOCK_SIZE);
                _set_bit(vfs->dirty_blocks, blk);
                if (vfs->used_blocks > 0) vfs->used_blocks--;
            }}
        }}
    }}
    _clr_bit(vfs->inode_alloc_mask, (uint32_t)fid);
    memset(ino, 0, sizeof(*ino));
    for (int s = 0; s < GNO_DIRECT_BLOCKS; s++) ino->blocks[s] = 0xFFFFu;
    if (vfs->used_inodes > 0) vfs->used_inodes--;
    _set_bit(vfs->dirty_inodes, (uint32_t)fid);
    if (vfs->inodes[pid].size > 0) vfs->inodes[pid].size--;
    vfs->epoch++;
    vfs->inodes[pid].mtime_epoch = vfs->epoch;
    _set_bit(vfs->dirty_inodes, (uint32_t)pid);
    return 0;
}}

/* Baseline full-snapshot WAL commit */
uint32_t gno_vfs_wal_commit_full(GnoVfsState *vfs, GnoVfsWalSnapshot *wal) {{
    wal->wal_epoch = vfs->epoch;
    memcpy(wal->inode_alloc_mask, vfs->inode_alloc_mask, sizeof(wal->inode_alloc_mask));
    memcpy(wal->block_alloc_mask, vfs->block_alloc_mask, sizeof(wal->block_alloc_mask));
    memcpy(wal->inodes, vfs->inodes, sizeof(wal->inodes));
    memcpy(wal->blocks, vfs->blocks, sizeof(wal->blocks));
    memset(vfs->dirty_inodes, 0, sizeof(vfs->dirty_inodes));
    memset(vfs->dirty_blocks, 0, sizeof(vfs->dirty_blocks));
    wal->committed_inode_count = GNO_MAX_INODES;
    wal->committed_block_count = GNO_MAX_BLOCKS;
    wal->wal_bytes_written = (uint32_t)(sizeof(wal->inode_alloc_mask) + sizeof(wal->block_alloc_mask) +
                                        sizeof(wal->inodes) + sizeof(wal->blocks));
    return wal->wal_bytes_written;
}}

/* Optimized 64-bit sparse dirty-bitmask WAL commit */
uint32_t gno_vfs_wal_commit_sparse(GnoVfsState *vfs, GnoVfsWalSnapshot *wal) {{
    wal->wal_epoch = vfs->epoch;
    memcpy(wal->inode_alloc_mask, vfs->inode_alloc_mask, sizeof(wal->inode_alloc_mask));
    memcpy(wal->block_alloc_mask, vfs->block_alloc_mask, sizeof(wal->block_alloc_mask));
    uint32_t n_ino = 0, n_blk = 0;
    for (int w = 0; w < GNO_INODE_MASK_W; w++) {{
        uint64_t m = vfs->dirty_inodes[w];
        vfs->dirty_inodes[w] = 0;
        while (m) {{
            int b = __builtin_ctzll(m);
            m &= m - 1ULL;
            int idx = (w << 6) + b;
            wal->inodes[idx] = vfs->inodes[idx];
            n_ino++;
        }}
    }}
    for (int w = 0; w < GNO_BLOCK_MASK_W; w++) {{
        uint64_t m = vfs->dirty_blocks[w];
        vfs->dirty_blocks[w] = 0;
        while (m) {{
            int b = __builtin_ctzll(m);
            m &= m - 1ULL;
            int idx = (w << 6) + b;
            memcpy(wal->blocks[idx], vfs->blocks[idx], GNO_BLOCK_SIZE);
            n_blk++;
        }}
    }}
    wal->committed_inode_count = n_ino;
    wal->committed_block_count = n_blk;
    wal->wal_bytes_written = 96u + n_ino * 56u + n_blk * GNO_BLOCK_SIZE;
    return wal->wal_bytes_written;
}}

void gno_vfs_simulate_crash_and_recover(GnoVfsState *vfs, const GnoVfsWalSnapshot *wal) {{
    /* Corrupt live VFS memory */
    memset(vfs->inodes + 1, 0, sizeof(GnoInode) * (GNO_MAX_INODES - 1));
    memset(vfs->blocks, 0xAA, sizeof(vfs->blocks));
    memset(vfs->inode_alloc_mask, 0, sizeof(vfs->inode_alloc_mask));
    memset(vfs->block_alloc_mask, 0, sizeof(vfs->block_alloc_mask));
    /* Recover committed snapshot */
    vfs->epoch = wal->wal_epoch;
    memcpy(vfs->inode_alloc_mask, wal->inode_alloc_mask, sizeof(wal->inode_alloc_mask));
    memcpy(vfs->block_alloc_mask, wal->block_alloc_mask, sizeof(wal->block_alloc_mask));
    memcpy(vfs->inodes, wal->inodes, sizeof(wal->inodes));
    memcpy(vfs->blocks, wal->blocks, sizeof(wal->blocks));
    memset(vfs->dirty_inodes, 0, sizeof(vfs->dirty_inodes));
    memset(vfs->dirty_blocks, 0, sizeof(vfs->dirty_blocks));
    uint32_t ui = 0, ub = 0;
    for (int w = 0; w < GNO_INODE_MASK_W; w++) ui += (uint32_t)__builtin_popcountll(vfs->inode_alloc_mask[w]);
    for (int w = 0; w < GNO_BLOCK_MASK_W; w++) ub += (uint32_t)__builtin_popcountll(vfs->block_alloc_mask[w]);
    vfs->used_inodes = ui;
    vfs->used_blocks = ub;
    if (!_test_bit(vfs->inode_alloc_mask, vfs->cwd_inode)) vfs->cwd_inode = 0;
}}

/* ---- TTY ---- */
static void _tty_mark_all_dirty(GnoTtyState *tty) {{
    for (int w = 0; w < 31; w++) tty->dirty_cells[w] = ~0ULL;
    tty->dirty_cells[31] = (1ULL << (GNO_TTY_CELLS - 31 * 64)) - 1ULL;
}}

void gno_tty_init(GnoTtyState *tty) {{
    memset(tty, 0, sizeof(*tty));
    tty->cur_fg = 7;
    tty->cur_bg = 0;
    for (int i = 0; i < GNO_TTY_CELLS; i++) {{
        tty->cells[i].ch = 32;
        tty->cells[i].fg = 7;
        tty->cells[i].bg = 0;
        tty->cells[i].attr = 0;
    }}
    _tty_mark_all_dirty(tty);
}}

void gno_tty_clear(GnoTtyState *tty) {{
    tty->cursor_x = 0;
    tty->cursor_y = 0;
    for (int i = 0; i < GNO_TTY_CELLS; i++) {{
        tty->cells[i].ch = 32;
        tty->cells[i].fg = tty->cur_fg;
        tty->cells[i].bg = tty->cur_bg;
        tty->cells[i].attr = 0;
    }}
    _tty_mark_all_dirty(tty);
}}

static void _tty_scroll(GnoTtyState *tty) {{
    memmove(tty->cells, tty->cells + GNO_TTY_COLS,
            sizeof(GnoTtyCell) * GNO_TTY_COLS * (GNO_TTY_ROWS - 1));
    int last = (GNO_TTY_ROWS - 1) * GNO_TTY_COLS;
    for (int x = 0; x < GNO_TTY_COLS; x++) {{
        tty->cells[last + x].ch = 32;
        tty->cells[last + x].fg = tty->cur_fg;
        tty->cells[last + x].bg = tty->cur_bg;
        tty->cells[last + x].attr = 0;
    }}
    tty->scroll_count++;
    _tty_mark_all_dirty(tty);
}}

void gno_tty_write(GnoTtyState *tty, const uint8_t *data, uint32_t len, uint8_t fg, uint8_t bg) {{
    tty->cur_fg = fg & 0x0Fu;
    tty->cur_bg = bg & 0x0Fu;
    for (uint32_t i = 0; i < len; i++) {{
        uint8_t b = data[i];
        if (b == '\\n') {{
            tty->cursor_x = 0;
            tty->cursor_y++;
            if (tty->cursor_y >= GNO_TTY_ROWS) {{
                _tty_scroll(tty);
                tty->cursor_y = GNO_TTY_ROWS - 1;
            }}
        }} else if (b == '\\r') {{
            tty->cursor_x = 0;
        }} else if (b == '\\t') {{
            uint32_t sp = 4u - (tty->cursor_x & 3u);
            uint8_t spaces[4] = {{32, 32, 32, 32}};
            gno_tty_write(tty, spaces, sp, fg, bg);
        }} else if (b >= 32 && b < 127) {{
            uint32_t idx = tty->cursor_y * GNO_TTY_COLS + tty->cursor_x;
            tty->cells[idx].ch = b;
            tty->cells[idx].fg = tty->cur_fg;
            tty->cells[idx].bg = tty->cur_bg;
            tty->cells[idx].attr = 0;
            _set_bit(tty->dirty_cells, idx);
            tty->cursor_x++;
            if (tty->cursor_x >= GNO_TTY_COLS) {{
                tty->cursor_x = 0;
                tty->cursor_y++;
                if (tty->cursor_y >= GNO_TTY_ROWS) {{
                    _tty_scroll(tty);
                    tty->cursor_y = GNO_TTY_ROWS - 1;
                }}
            }}
        }}
    }}
}}

/* ---- GFX RASTERIZERS ---- */

/* Baseline scalar full-frame rasterizer */
void gno_gfx_rasterize_scalar(GnoTtyState *tty, uint32_t *fb) {{
    for (int cy = 0; cy < GNO_TTY_ROWS; cy++) {{
        for (int cx = 0; cx < GNO_TTY_COLS; cx++) {{
            const GnoTtyCell cell = tty->cells[cy * GNO_TTY_COLS + cx];
            const uint8_t *glyph = GNO_FONT8X8 + ((cell.ch & 0x7Fu) << 3);
            const uint32_t fg = GNO_PALETTE[cell.fg & 0x0Fu];
            const uint32_t bg = GNO_PALETTE[cell.bg & 0x0Fu];
            for (int gy = 0; gy < 8; gy++) {{
                uint8_t bits = glyph[gy];
                uint32_t *row = fb + (cy * 8 + gy) * GNO_FB_W + cx * 8;
                for (int gx = 0; gx < 8; gx++) {{
                    row[gx] = (bits & (0x80u >> gx)) ? fg : bg;
                }}
            }}
        }}
    }}
    memset(tty->dirty_cells, 0, sizeof(tty->dirty_cells));
}}

static inline void _blit_glyph_simd(const uint8_t * __restrict__ glyph,
                                    uint32_t fg, uint32_t bg,
                                    uint32_t * __restrict__ base_row) {{
    for (int gy = 0; gy < 8; gy++) {{
        uint8_t bits = glyph[gy];
        uint32_t *row = base_row + gy * GNO_FB_W;
        for (int gx = 0; gx < 8; gx++) {{
            row[gx] = (bits & (0x80u >> gx)) ? fg : bg;
        }}
    }}
}}

/* Optimized full-frame SIMD-vectorized rasterizer (fast-path blank space fill) */
void gno_gfx_rasterize_full_opt(GnoTtyState * __restrict__ tty, uint32_t * __restrict__ fb) {{
    for (int cy = 0; cy < GNO_TTY_ROWS; cy++) {{
        const GnoTtyCell *crow = tty->cells + cy * GNO_TTY_COLS;
        uint32_t *fb_y = fb + (cy * 8) * GNO_FB_W;
        for (int cx = 0; cx < GNO_TTY_COLS; cx++) {{
            const GnoTtyCell cell = crow[cx];
            const uint32_t bg = GNO_PALETTE[cell.bg & 0x0Fu];
            uint32_t *dst = fb_y + cx * 8;
            if (cell.ch == 32u) {{
                for (int gy = 0; gy < 8; gy++) {{
                    uint32_t *row = dst + gy * GNO_FB_W;
                    for (int gx = 0; gx < 8; gx++) row[gx] = bg;
                }}
            }} else {{
                _blit_glyph_simd(
                    GNO_FONT8X8 + ((cell.ch & 0x7Fu) << 3),
                    GNO_PALETTE[cell.fg & 0x0Fu],
                    bg, dst);
            }}
        }}
    }}
    memset(tty->dirty_cells, 0, sizeof(tty->dirty_cells));
}}

/* Adaptive 64-bit dirty-cell bitmask rasterizer:
 * - Counts dirty cells in 32 popcnt instructions (~5 ns).
 * - If >= 1024 cells are dirty (e.g. clear/scroll), uses linear full_opt scan (zero div/ctzll).
 * - Otherwise iterates only dirty cells via __builtin_ctzll + SIMD 8-pixel row blits.
 */
uint32_t gno_gfx_rasterize_dirty_opt(GnoTtyState * __restrict__ tty, uint32_t * __restrict__ fb) {{
    uint32_t dirty_cnt = 0;
    for (int w = 0; w < GNO_TTY_MASK_W; w++) {{
        dirty_cnt += (uint32_t)__builtin_popcountll(tty->dirty_cells[w]);
    }}
    if (dirty_cnt == 0u) return 0u;
    if (dirty_cnt >= 1024u) {{
        gno_gfx_rasterize_full_opt(tty, fb);
        return GNO_TTY_CELLS;
    }}
    uint32_t rendered = 0;
    for (int w = 0; w < GNO_TTY_MASK_W; w++) {{
        uint64_t m = tty->dirty_cells[w];
        tty->dirty_cells[w] = 0;
        while (m) {{
            int b = __builtin_ctzll(m);
            m &= m - 1ULL;
            uint32_t idx = (uint32_t)((w << 6) + b);
            if (idx >= GNO_TTY_CELLS) continue;
            uint32_t cy = idx / GNO_TTY_COLS;
            uint32_t cx = idx - cy * GNO_TTY_COLS;
            const GnoTtyCell cell = tty->cells[idx];
            const uint32_t bg = GNO_PALETTE[cell.bg & 0x0Fu];
            uint32_t *dst = fb + (cy * 8) * GNO_FB_W + cx * 8;
            if (cell.ch == 32u) {{
                for (int gy = 0; gy < 8; gy++) {{
                    uint32_t *row = dst + gy * GNO_FB_W;
                    for (int gx = 0; gx < 8; gx++) row[gx] = bg;
                }}
            }} else {{
                _blit_glyph_simd(
                    GNO_FONT8X8 + ((cell.ch & 0x7Fu) << 3),
                    GNO_PALETTE[cell.fg & 0x0Fu],
                    bg, dst);
            }}
            rendered++;
        }}
    }}
    return rendered;
}}

/* Tight C-side benchmark harnesses (returns elapsed microseconds for `iters` iterations) */
double gno_bench_gfx_mode(GnoTtyState *tty, uint32_t *fb, int mode, int dirty_cells_count, int iters) {{
    uint64_t saved_mask[GNO_TTY_MASK_W];
    memset(saved_mask, 0, sizeof(saved_mask));
    for (int i = 0; i < dirty_cells_count && i < GNO_TTY_CELLS; i++) _set_bit(saved_mask, (uint32_t)i);
    double t0 = _now_us();
    for (int it = 0; it < iters; it++) {{
        memcpy(tty->dirty_cells, saved_mask, sizeof(saved_mask));
        if (mode == 0) gno_gfx_rasterize_scalar(tty, fb);
        else if (mode == 1) gno_gfx_rasterize_full_opt(tty, fb);
        else gno_gfx_rasterize_dirty_opt(tty, fb);
    }}
    return _now_us() - t0;
}}

double gno_bench_wal_mode(GnoVfsState *vfs, GnoVfsWalSnapshot *wal, int sparse, int dirty_files, int iters, uint32_t *out_bytes) {{
    uint64_t saved_i[GNO_INODE_MASK_W];
    uint64_t saved_b[GNO_BLOCK_MASK_W];
    memset(saved_i, 0, sizeof(saved_i));
    memset(saved_b, 0, sizeof(saved_b));
    for (int i = 0; i < dirty_files && i < GNO_MAX_INODES; i++) _set_bit(saved_i, (uint32_t)i);
    for (int b = 0; b < dirty_files * 2 && b < GNO_MAX_BLOCKS; b++) _set_bit(saved_b, (uint32_t)b);
    uint32_t last_bytes = 0;
    double t0 = _now_us();
    for (int it = 0; it < iters; it++) {{
        memcpy(vfs->dirty_inodes, saved_i, sizeof(saved_i));
        memcpy(vfs->dirty_blocks, saved_b, sizeof(saved_b));
        if (sparse) last_bytes = gno_vfs_wal_commit_sparse(vfs, wal);
        else last_bytes = gno_vfs_wal_commit_full(vfs, wal);
    }}
    double dt = _now_us() - t0;
    if (out_bytes) *out_bytes = last_bytes;
    return dt;
}}
"""


class _CInode(ctypes.Structure):
    _fields_ = [
        ('type', ctypes.c_uint8),
        ('flags', ctypes.c_uint8),
        ('parent_id', ctypes.c_uint16),
        ('size', ctypes.c_uint32),
        ('mtime_epoch', ctypes.c_uint32),
        ('blocks', ctypes.c_uint16 * GNO_DIRECT_BLOCKS),
        ('name', ctypes.c_char * GNO_NAME_MAX),
    ]


class _CVfsState(ctypes.Structure):
    _fields_ = [
        ('epoch', ctypes.c_uint32),
        ('cwd_inode', ctypes.c_uint32),
        ('used_inodes', ctypes.c_uint32),
        ('used_blocks', ctypes.c_uint32),
        ('inode_alloc_mask', ctypes.c_uint64 * 4),
        ('block_alloc_mask', ctypes.c_uint64 * 8),
        ('dirty_inodes', ctypes.c_uint64 * 4),
        ('dirty_blocks', ctypes.c_uint64 * 8),
        ('inodes', _CInode * GNO_MAX_INODES),
        ('blocks', (ctypes.c_uint8 * GNO_BLOCK_SIZE) * GNO_MAX_BLOCKS),
    ]


class _CVfsWalSnapshot(ctypes.Structure):
    _fields_ = [
        ('wal_epoch', ctypes.c_uint32),
        ('committed_inode_count', ctypes.c_uint32),
        ('committed_block_count', ctypes.c_uint32),
        ('wal_bytes_written', ctypes.c_uint32),
        ('inode_alloc_mask', ctypes.c_uint64 * 4),
        ('block_alloc_mask', ctypes.c_uint64 * 8),
        ('inodes', _CInode * GNO_MAX_INODES),
        ('blocks', (ctypes.c_uint8 * GNO_BLOCK_SIZE) * GNO_MAX_BLOCKS),
    ]


class _CTtyCell(ctypes.Structure):
    _fields_ = [
        ('ch', ctypes.c_uint8),
        ('fg', ctypes.c_uint8),
        ('bg', ctypes.c_uint8),
        ('attr', ctypes.c_uint8),
    ]


class _CTtyState(ctypes.Structure):
    _fields_ = [
        ('cursor_x', ctypes.c_uint32),
        ('cursor_y', ctypes.c_uint32),
        ('cur_fg', ctypes.c_uint8),
        ('cur_bg', ctypes.c_uint8),
        ('_pad', ctypes.c_uint8 * 2),
        ('scroll_count', ctypes.c_uint32),
        ('dirty_cells', ctypes.c_uint64 * 32),
        ('cells', _CTtyCell * GNO_TTY_CELLS),
    ]


_COMPILED_LIB = None
_TMP_DIR = None


def _get_v30_lib():
    global _COMPILED_LIB, _TMP_DIR
    if _COMPILED_LIB is not None:
        return _COMPILED_LIB
    gcc = shutil.which('gcc')
    if not gcc:
        return None
    abi_h = Path(__file__).resolve().parent / 'kernel_abi.h'
    _TMP_DIR = tempfile.TemporaryDirectory(prefix='.gno_v30_build_', dir=str(Path(__file__).resolve().parent))
    c_path = Path(_TMP_DIR.name) / 'gno_v30_kernel.c'
    so_path = Path(_TMP_DIR.name) / 'libgno_v30.so'
    c_path.write_text(_emit_v30_c_source(abi_h), encoding='utf-8')
    cmd = [gcc, '-O3', '-march=native', '-fPIC', '-shared', '-std=c11', str(c_path), '-o', str(so_path)]
    subprocess.run(cmd, check=True, capture_output=True)
    lib = ctypes.CDLL(str(so_path))
    lib.gno_vfs_init.argtypes = [ctypes.POINTER(_CVfsState)]
    lib.gno_vfs_resolve.argtypes = [ctypes.POINTER(_CVfsState), ctypes.c_char_p]
    lib.gno_vfs_resolve.restype = ctypes.c_int
    lib.gno_vfs_mkdir.argtypes = [ctypes.POINTER(_CVfsState), ctypes.c_char_p]
    lib.gno_vfs_mkdir.restype = ctypes.c_int
    lib.gno_vfs_read_file.argtypes = [ctypes.POINTER(_CVfsState), ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32]
    lib.gno_vfs_read_file.restype = ctypes.c_int
    lib.gno_vfs_write_file.argtypes = [ctypes.POINTER(_CVfsState), ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint8]
    lib.gno_vfs_write_file.restype = ctypes.c_int
    lib.gno_vfs_unlink.argtypes = [ctypes.POINTER(_CVfsState), ctypes.c_char_p]
    lib.gno_vfs_unlink.restype = ctypes.c_int
    lib.gno_vfs_wal_commit_full.argtypes = [ctypes.POINTER(_CVfsState), ctypes.POINTER(_CVfsWalSnapshot)]
    lib.gno_vfs_wal_commit_full.restype = ctypes.c_uint32
    lib.gno_vfs_wal_commit_sparse.argtypes = [ctypes.POINTER(_CVfsState), ctypes.POINTER(_CVfsWalSnapshot)]
    lib.gno_vfs_wal_commit_sparse.restype = ctypes.c_uint32
    lib.gno_vfs_simulate_crash_and_recover.argtypes = [ctypes.POINTER(_CVfsState), ctypes.POINTER(_CVfsWalSnapshot)]
    lib.gno_tty_init.argtypes = [ctypes.POINTER(_CTtyState)]
    lib.gno_tty_clear.argtypes = [ctypes.POINTER(_CTtyState)]
    lib.gno_tty_write.argtypes = [ctypes.POINTER(_CTtyState), ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8]
    lib.gno_gfx_rasterize_scalar.argtypes = [ctypes.POINTER(_CTtyState), ctypes.c_void_p]
    lib.gno_gfx_rasterize_full_opt.argtypes = [ctypes.POINTER(_CTtyState), ctypes.c_void_p]
    lib.gno_gfx_rasterize_dirty_opt.argtypes = [ctypes.POINTER(_CTtyState), ctypes.c_void_p]
    lib.gno_gfx_rasterize_dirty_opt.restype = ctypes.c_uint32
    lib.gno_bench_gfx_mode.argtypes = [ctypes.POINTER(_CTtyState), ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.gno_bench_gfx_mode.restype = ctypes.c_double
    lib.gno_bench_wal_mode.argtypes = [ctypes.POINTER(_CVfsState), ctypes.POINTER(_CVfsWalSnapshot), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32)]
    lib.gno_bench_wal_mode.restype = ctypes.c_double
    _COMPILED_LIB = lib
    return lib


class GnoV30NativeKernel:
    """Wrapper around compiled C11 v3.0 kernel (`mode='scalar'` or `mode='opt'`)."""

    def __init__(self, mode: str = 'opt'):
        self.lib = _get_v30_lib()
        if self.lib is None:
            raise RuntimeError('gcc is required to compile GnoV30NativeKernel')
        self.mode = mode
        self.vfs = _CVfsState()
        self.wal = _CVfsWalSnapshot()
        self.tty = _CTtyState()
        self.fb = np.zeros(GNO_FB_PIXELS, dtype=np.uint32)
        self.lib.gno_vfs_init(ctypes.byref(self.vfs))
        self.lib.gno_tty_init(ctypes.byref(self.tty))
        self.gfx_rasterize()

    def mkdir(self, path: str) -> int:
        return self.lib.gno_vfs_mkdir(ctypes.byref(self.vfs), path.encode('ascii'))

    def write_file(self, path: str, data: bytes, append: bool = False, flags: int = 0) -> int:
        buf = (ctypes.c_uint8 * max(1, len(data)))(*data) if data else (ctypes.c_uint8 * 1)(0)
        return self.lib.gno_vfs_write_file(
            ctypes.byref(self.vfs), path.encode('ascii'), buf, len(data), 1 if append else 0, flags)

    def read_file(self, path: str):
        buf = (ctypes.c_uint8 * (GNO_DIRECT_BLOCKS * GNO_BLOCK_SIZE))()
        n = self.lib.gno_vfs_read_file(ctypes.byref(self.vfs), path.encode('ascii'), buf, len(buf))
        if n < 0:
            return None
        return bytes(buf[:n])

    def unlink(self, path: str) -> int:
        return self.lib.gno_vfs_unlink(ctypes.byref(self.vfs), path.encode('ascii'))

    def resolve_path(self, path: str) -> int:
        return self.lib.gno_vfs_resolve(ctypes.byref(self.vfs), path.encode('ascii'))

    @property
    def cwd_inode(self) -> int:
        return int(self.vfs.cwd_inode)

    @cwd_inode.setter
    def cwd_inode(self, val: int):
        self.vfs.cwd_inode = int(val)

    def pwd(self) -> str:
        cur = int(self.vfs.cwd_inode)
        if cur == 0:
            return '/'
        parts = []
        while cur != 0:
            parts.append(self.vfs.inodes[cur].name.decode('ascii'))
            cur = int(self.vfs.inodes[cur].parent_id)
        return '/' + '/'.join(reversed(parts))

    def list_dir(self, path: str = ''):
        did = self.resolve_path(path) if path else int(self.vfs.cwd_inode)
        if did < 0 or self.vfs.inodes[did].type != GNO_INODE_DIR:
            return None
        entries = []
        for i in range(1, GNO_MAX_INODES):
            if (self.vfs.inode_alloc_mask[i >> 6] >> (i & 63)) & 1:
                ino = self.vfs.inodes[i]
                if ino.parent_id == did:
                    entries.append((i, int(ino.type), int(ino.size), int(ino.flags), ino.name.decode('ascii')))
        return entries

    def wal_commit_sparse(self) -> int:
        return int(self.lib.gno_vfs_wal_commit_sparse(ctypes.byref(self.vfs), ctypes.byref(self.wal)))

    def wal_commit_full(self) -> int:
        return int(self.lib.gno_vfs_wal_commit_full(ctypes.byref(self.vfs), ctypes.byref(self.wal)))

    def simulate_crash_and_recover(self):
        self.lib.gno_vfs_simulate_crash_and_recover(ctypes.byref(self.vfs), ctypes.byref(self.wal))

    def tty_clear(self):
        self.lib.gno_tty_clear(ctypes.byref(self.tty))

    def tty_write(self, text: str, fg: int = 7, bg: int = 0):
        raw = text.encode('ascii', errors='replace')
        if not raw:
            return
        buf = (ctypes.c_uint8 * len(raw))(*raw)
        self.lib.gno_tty_write(ctypes.byref(self.tty), buf, len(raw), fg & 0x0F, bg & 0x0F)

    def gfx_rasterize(self, dirty_only: bool = True):
        if self.mode == 'scalar':
            self.lib.gno_gfx_rasterize_scalar(ctypes.byref(self.tty), self.fb.ctypes.data)
        elif dirty_only:
            self.lib.gno_gfx_rasterize_dirty_opt(ctypes.byref(self.tty), self.fb.ctypes.data)
        else:
            self.lib.gno_gfx_rasterize_full_opt(ctypes.byref(self.tty), self.fb.ctypes.data)

    def vfs_sha256(self) -> str:
        h = hashlib.sha256()
        for i in range(GNO_MAX_INODES):
            if (self.vfs.inode_alloc_mask[i >> 6] >> (i & 63)) & 1:
                ino = self.vfs.inodes[i]
                h.update(struct.pack('<HBBHI', i, ino.type, ino.flags, ino.parent_id, ino.size))
                h.update(ino.name)
                h.update(b'\x00')
                if ino.type == GNO_INODE_FILE:
                    rem = int(ino.size)
                    for s in range(GNO_DIRECT_BLOCKS):
                        if rem <= 0:
                            break
                        blk = int(ino.blocks[s])
                        take = min(rem, GNO_BLOCK_SIZE)
                        h.update(bytes(self.vfs.blocks[blk][:take]))
                        rem -= take
        return h.hexdigest()

    def tty_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(struct.pack('<III', self.tty.cursor_x, self.tty.cursor_y, self.tty.scroll_count))
        h.update(ctypes.string_at(ctypes.byref(self.tty.cells), GNO_TTY_CELLS * 4))
        return h.hexdigest()

    def fb_sha256(self) -> str:
        return hashlib.sha256(self.fb.tobytes()).hexdigest()

    def save_png(self, out_path: str, scale: int = 2):
        """Export the live 640x200 GPU RGBA32 framebuffer as a crisp nearest-neighbor PNG."""
        from PIL import Image
        rgba = self.fb.view(np.uint8).reshape((GNO_FB_H, GNO_FB_W, 4))
        img = Image.fromarray(rgba, mode='RGBA')
        if scale > 1:
            img = img.resize((GNO_FB_W * scale, GNO_FB_H * scale), Image.NEAREST)
        img.save(out_path)


# ============================================================================
# 3. SM70+ CUDA MEGAKERNEL EMITTER (`gno_v30_kernel.cu`)
# ============================================================================

def emit_v30_cuda_kernel() -> str:
    """Emit a standalone SM70+ CUDA kernel for GNO-GFX, GNO-TTY, and GNO-VFS Sparse WAL."""
    rom_vals = ', '.join(str(b) for b in font_rom_bytes())
    pal_vals = ', '.join(f'0x{v:08X}u' for v in PALETTE_U32)
    return f"""/* GPU-Native OS v3.0 — SM70+ CUDA Kernel (GNO-GFX + GNO-TTY + GNO-VFS Sparse WAL)
 *
 * Compile on a physical NVIDIA GPU (Volta/Turing/Ampere/Hopper/Blackwell):
 *   nvcc -O3 -arch=sm_70 -c experiments/v30/gno_v30_kernel.cu -o gno_v30_kernel.o
 *
 * Architecture:
 *  - d_font8x8[1024] & d_palette[16] reside in __constant__ memory (broadcast cache).
 *  - gno_gfx_rasterize_full_cuda:  Grid(80, 25) x Block(8, 8) = 128,000 threads (1 thread/pixel).
 *  - gno_gfx_rasterize_dirty_cuda: Warp-cooperative dirty-cell bitmask compaction using
 *    __ballot_sync + __ffsll so unchanged terminal cells consume zero framebuffer bandwidth.
 *  - gno_vfs_sparse_wal_commit_cuda: Parallel dirty-inode & dirty-block WAL commit.
 *  - gno_persistent_cli_megakernel: Persistent GPU command-ring dispatcher uniting CLI, VFS & GFX.
 */
#include "kernel_abi.h"
#include <cuda_runtime.h>

__constant__ uint8_t  d_font8x8[128 * 8] = {{ {rom_vals} }};
__constant__ uint32_t d_palette[16]      = {{ {pal_vals} }};

/* 1. Pixel-Parallel Full-Frame Glyph Rasterizer (1 thread per pixel, 128,000 threads) */
extern "C" __global__ void gno_gfx_rasterize_full_cuda(
    const GnoTtyState* __restrict__ tty,
    uint32_t*          __restrict__ fb)
{{
    const uint32_t cx = blockIdx.x;   /* 0..79 */
    const uint32_t cy = blockIdx.y;   /* 0..24 */
    const uint32_t gx = threadIdx.x;  /* 0..7  */
    const uint32_t gy = threadIdx.y;  /* 0..7  */
    if (cx >= GNO_TTY_COLS || cy >= GNO_TTY_ROWS) return;

    const GnoTtyCell cell = tty->cells[cy * GNO_TTY_COLS + cx];
    const uint8_t bits    = d_font8x8[((cell.ch & 0x7Fu) << 3) + gy];
    const uint32_t fg     = d_palette[cell.fg & 0x0Fu];
    const uint32_t bg     = d_palette[cell.bg & 0x0Fu];
    const uint32_t px     = ((bits >> (7u - gx)) & 1u) ? fg : bg;

    fb[(cy * 8u + gy) * GNO_FB_W + (cx * 8u + gx)] = px;
}}

/* 2. Warp-Cooperative Dirty-Cell Bitmask Rasterizer (32 blocks x 64 threads) */
extern "C" __global__ void gno_gfx_rasterize_dirty_cuda(
    GnoTtyState* __restrict__ tty,
    uint32_t*    __restrict__ fb)
{{
    const uint32_t word_idx = blockIdx.x;  /* 0..31 (one 64-cell bitmask word per CTA) */
    const uint32_t tid      = threadIdx.x; /* 0..63 (one pixel of an 8x8 glyph) */
    if (word_idx >= GNO_TTY_MASK_W) return;

    uint64_t mask = tty->dirty_cells[word_idx];
    const uint32_t lane = tid & 31u;
    const uint32_t gx   = tid & 7u;
    const uint32_t gy   = tid >> 3;

    /* Warp-uniform check: exit immediately if this 64-cell chunk is clean */
    if (__ballot_sync(0xFFFFFFFFu, mask != 0ULL) == 0u) return;

    while (mask) {{
        int bit = __ffsll((long long)mask) - 1;
        mask &= mask - 1ULL;
        uint32_t cell_idx = (word_idx << 6) + (uint32_t)bit;
        if (cell_idx >= GNO_TTY_CELLS) continue;

        uint32_t cy = cell_idx / GNO_TTY_COLS;
        uint32_t cx = cell_idx - cy * GNO_TTY_COLS;
        const GnoTtyCell cell = tty->cells[cell_idx];
        const uint8_t bits    = d_font8x8[((cell.ch & 0x7Fu) << 3) + gy];
        const uint32_t px     = ((bits >> (7u - gx)) & 1u)
                              ? d_palette[cell.fg & 0x0Fu]
                              : d_palette[cell.bg & 0x0Fu];
        fb[(cy * 8u + gy) * GNO_FB_W + (cx * 8u + gx)] = px;
    }}
    if (tid == 0) tty->dirty_cells[word_idx] = 0ULL;
    (void)lane;
}}

/* 3. Parallel Sparse Dirty-Block VFS WAL Commit (blockIdx.x = dirty block ID) */
extern "C" __global__ void gno_vfs_sparse_wal_commit_cuda(
    GnoVfsState*       __restrict__ vfs,
    GnoVfsWalSnapshot* __restrict__ wal)
{{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < GNO_INODE_MASK_W) wal->inode_alloc_mask[tid] = vfs->inode_alloc_mask[tid];
    if (tid < GNO_BLOCK_MASK_W) wal->block_alloc_mask[tid] = vfs->block_alloc_mask[tid];
    if (tid < GNO_MAX_INODES) {{
        if ((vfs->dirty_inodes[tid >> 6] >> (tid & 63u)) & 1ULL) {{
            wal->inodes[tid] = vfs->inodes[tid];
        }}
    }}
    /* 1 thread copies 4 bytes (uint32_t) of each dirty 256-byte VFS block */
    const uint32_t blk = blockIdx.x;
    if (blk < GNO_MAX_BLOCKS && threadIdx.x < (GNO_BLOCK_SIZE / 4u)) {{
        if ((vfs->dirty_blocks[blk >> 6] >> (blk & 63u)) & 1ULL) {{
            const uint32_t* src = reinterpret_cast<const uint32_t*>(vfs->blocks[blk]);
            uint32_t*       dst = reinterpret_cast<uint32_t*>(wal->blocks[blk]);
            dst[threadIdx.x] = src[threadIdx.x];
        }}
    }}
}}

/* 4. Persistent CLI Command Ring Megakernel Stub (Device-Resident Event Loop) */
typedef struct {{
    volatile uint32_t head;
    volatile uint32_t tail;
    volatile uint32_t shutdown;
    uint32_t          cmd_opcode[64];
}} GnoCliCommandRing;

extern "C" __global__ void gno_persistent_cli_megakernel(
    GnoCliCommandRing* ring,
    GnoVfsState*       vfs,
    GnoTtyState*       tty,
    uint32_t*          fb)
{{
    if (blockIdx.x == 0 && threadIdx.x == 0) {{
        while (!ring->shutdown) {{
            uint32_t h = ring->head;
            if (h != ring->tail) {{
                uint32_t op = ring->cmd_opcode[h & 63u];
                if (op == 1u) vfs->epoch++;
                __threadfence_system();
                ring->head = h + 1u;
            }}
        }}
    }}
    (void)tty;
    (void)fb;
}}
"""
